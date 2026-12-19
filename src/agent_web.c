// agent_web.c — native web page fetching and readable-text extraction.
//
// The network transport is delegated to the `curl` command-line helper (the
// engine links no TLS library), invoked directly with argv and no shell.
// Everything else is local and native: URL parsing, private/local address
// blocking (including DNS results and every redirect hop), redirect following,
// content-type checks and HTML-to-text extraction. The body is capped at
// 2 MiB and redirects at 5 hops so a page cannot pin memory or loop forever.
#include "agent_tools_internal.h"
#include "clocksub.h"
#include "kl_util.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define WEB_MAX_URL       2048
#define WEB_MAX_BODY      (2 * 1024 * 1024)
#define WEB_MAX_REDIRECTS 5
#define WEB_RUN_TIMEOUT   20000
#define WEB_DEFAULT_CHARS 8000
#define WEB_MAX_CHARS     48000
#define WEB_HTML_RAW_MAX  (256 * 1024)

typedef struct {
    char url[4096];
    char host[256];
    char ip[64];
    int port;
    int tls;
    int is_ip;
} WebUrl;

// ---- bounded growable buffer ----------------------------------------------

typedef struct {
    char *p;
    size_t n, cap;
} WBuf;

static int wb_add(WBuf *b, const void *data, size_t n) {
    if (n == 0) return 0;
    if (b->n + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 256;
        while (nc < b->n + n + 1) nc *= 2;
        char *np = realloc(b->p, nc);
        if (!np) return -1;
        b->p = np;
        b->cap = nc;
    }
    memcpy(b->p + b->n, data, n);
    b->n += n;
    b->p[b->n] = 0;
    return 0;
}

static int wb_s(WBuf *b, const char *s) {
    return wb_add(b, s, s ? strlen(s) : 0);
}

static int wb_c(WBuf *b, char c) {
    return wb_add(b, &c, 1);
}

static int wb_addf(WBuf *b, const char *fmt, ...) {
    va_list ap, cp;
    va_start(ap, fmt);
    va_copy(cp, ap);
    int n = vsnprintf(NULL, 0, fmt, cp);
    va_end(cp);
    if (n < 0) { va_end(ap); return -1; }
    char *tmp = malloc((size_t)n + 1);
    if (!tmp) { va_end(ap); return -1; }
    vsnprintf(tmp, (size_t)n + 1, fmt, ap);
    va_end(ap);
    int rc = wb_add(b, tmp, (size_t)n);
    free(tmp);
    return rc;
}

static void wb_free(WBuf *b) {
    free(b->p);
    b->p = NULL;
    b->n = b->cap = 0;
}

static char *wb_take(WBuf *b) {
    if (!b->p) return strdup("");
    char *s = b->p;
    b->p = NULL;
    b->n = b->cap = 0;
    return s;
}

// ---- URL parsing and SSRF guards ------------------------------------------

static int ends_with_ci(const char *s, const char *suffix) {
    size_t n = strlen(s), m = strlen(suffix);
    return n >= m && !strcasecmp(s + n - m, suffix);
}

static int ipv4_is_public(const unsigned char *b) {
    unsigned v = ((unsigned)b[0] << 24) | ((unsigned)b[1] << 16) |
                 ((unsigned)b[2] << 8) | (unsigned)b[3];
    if ((v & 0xFF000000u) == 0x00000000u) return 0;  // 0.0.0.0/8
    if ((v & 0xFF000000u) == 0x0A000000u) return 0;  // 10.0.0.0/8
    if ((v & 0xFFC00000u) == 0x64400000u) return 0;  // 100.64.0.0/10
    if ((v & 0xFF000000u) == 0x7F000000u) return 0;  // 127.0.0.0/8
    if ((v & 0xFFFF0000u) == 0xA9FE0000u) return 0;  // 169.254.0.0/16
    if ((v & 0xFFF00000u) == 0xAC100000u) return 0;  // 172.16.0.0/12
    if ((v & 0xFFFFFF00u) == 0xC0000000u) return 0;  // 192.0.0.0/24
    if ((v & 0xFFFFFF00u) == 0xC0000200u) return 0;  // 192.0.2.0/24
    if ((v & 0xFFFF0000u) == 0xC0A80000u) return 0;  // 192.168.0.0/16
    if ((v & 0xFFFE0000u) == 0xC6120000u) return 0;  // 198.18.0.0/15
    if ((v & 0xFFFFFF00u) == 0xC6336400u) return 0;  // 198.51.100.0/24
    if ((v & 0xFFFFFF00u) == 0xCB007100u) return 0;  // 203.0.113.0/24
    if ((v & 0xF0000000u) == 0xE0000000u) return 0;  // multicast 224/4
    if ((v & 0xF0000000u) == 0xF0000000u) return 0;  // reserved 240/4
    return 1;
}

static int ipv6_is_public(const unsigned char *b) {
    int first12_zero = 1;
    for (int i = 0; i < 12; i++) if (b[i]) { first12_zero = 0; break; }
    if (first12_zero) {
        // ::, ::1, IPv4-compatible addresses.
        if (!b[12] && !b[13] && !b[14] && !b[15]) return 0;
        return 0;
    }
    // ::ffff:a.b.c.d
    int mapped = 1;
    for (int i = 0; i < 10; i++) if (b[i]) { mapped = 0; break; }
    if (mapped && b[10] == 0xff && b[11] == 0xff)
        return ipv4_is_public(b + 12);
    if ((b[0] & 0xfe) == 0xfc) return 0;              // fc00::/7 unique local
    if (b[0] == 0xfe && (b[1] & 0xc0) == 0x80) return 0;  // fe80::/10 link-local
    if (b[0] == 0xfe && (b[1] & 0xc0) == 0xc0) return 0;  // fec0::/10 site-local
    if (b[0] == 0xff) return 0;                        // multicast
    if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x0d && b[3] == 0xb8)
        return 0;                                      // 2001:db8::/32
    if (b[0] == 0x01 && b[1] == 0x00 && !b[2] && !b[3]) return 0; // 100::/64
    return 1;
}

static int parse_port(const char *s, size_t n, int *out) {
    if (n == 0 || n > 5) return -1;
    long v = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isdigit((unsigned char)s[i])) return -1;
        v = v * 10 + (s[i] - '0');
    }
    if (v < 1 || v > 65535) return -1;
    *out = (int)v;
    return 0;
}

// Parse and normalize an http/https URL, rejecting credentials, passwords,
// control characters and non-HTTP schemes before any network work happens.
static int web_parse_url(const char *in, WebUrl *u, char **err) {
    memset(u, 0, sizeof *u);
    if (err) *err = NULL;
    if (!in || !*in) {
        if (err) *err = strdup("ERROR: fetch_url needs a non-empty \"url\".");
        return -1;
    }
    const char *p = in;
    while (*p && isspace((unsigned char)*p)) p++;
    size_t n = strlen(p);
    while (n && isspace((unsigned char)p[n - 1])) n--;
    if (n == 0 || n >= WEB_MAX_URL) {
        if (err) *err = kl_asprintf("ERROR: fetch_url: URL is empty or longer than %d bytes.",
                                    WEB_MAX_URL - 1);
        return -1;
    }
    char raw[WEB_MAX_URL];
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)p[i];
        if (c <= 0x20 || c == 0x7f) {
            if (err) *err = strdup("ERROR: fetch_url: URL contains whitespace or control characters.");
            return -1;
        }
        if (c == '\\') {
            if (err) *err = strdup("ERROR: fetch_url: URL must not contain backslashes.");
            return -1;
        }
        raw[i] = (char)c;
    }
    raw[n] = 0;

    int tls;
    const char *rest;
    if (!strncasecmp(raw, "http://", 7)) {
        tls = 0;
        rest = raw + 7;
    } else if (!strncasecmp(raw, "https://", 8)) {
        tls = 1;
        rest = raw + 8;
    } else {
        if (err) *err = strdup("ERROR: fetch_url only supports http:// and https:// URLs.");
        return -1;
    }

    const char *ae = rest;
    while (*ae && *ae != '/' && *ae != '?' && *ae != '#') ae++;
    size_t alen = (size_t)(ae - rest);
    if (alen == 0) {
        if (err) *err = strdup("ERROR: fetch_url: URL has no host.");
        return -1;
    }
    if (memchr(rest, '@', alen)) {
        if (err) *err = strdup("ERROR: fetch_url does not allow credentials in URLs.");
        return -1;
    }

    char host[300];
    memset(host, 0, sizeof host);
    int port = tls ? 443 : 80;
    int bracketed = 0;

    if (*rest == '[') {
        const char *rb = memchr(rest, ']', alen);
        if (!rb) {
            if (err) *err = strdup("ERROR: fetch_url: URL has an unterminated IPv6 address.");
            return -1;
        }
        size_t hl = (size_t)(rb - (rest + 1));
        if (hl == 0 || hl >= sizeof host) {
            if (err) *err = strdup("ERROR: fetch_url: invalid IPv6 address in URL.");
            return -1;
        }
        memcpy(host, rest + 1, hl);
        bracketed = 1;
        const char *after = rb + 1;
        if (after < ae) {
            if (*after != ':' || parse_port(after + 1, (size_t)(ae - after - 1), &port) != 0) {
                if (err) *err = strdup("ERROR: fetch_url: invalid port in URL.");
                return -1;
            }
        }
        unsigned char tmp[16];
        if (inet_pton(AF_INET6, host, tmp) != 1) {
            if (err) *err = strdup("ERROR: fetch_url: invalid IPv6 address in URL.");
            return -1;
        }
    } else {
        const char *colon = memchr(rest, ':', alen);
        size_t hl;
        if (colon) {
            const char *second = memchr(colon + 1, ':', (size_t)(ae - colon - 1));
            if (second) {
                if (err) *err = strdup("ERROR: fetch_url: IPv6 addresses must be in brackets.");
                return -1;
            }
            hl = (size_t)(colon - rest);
            if (parse_port(colon + 1, (size_t)(ae - colon - 1), &port) != 0) {
                if (err) *err = strdup("ERROR: fetch_url: invalid port in URL.");
                return -1;
            }
        } else {
            hl = alen;
        }
        if (hl == 0 || hl >= sizeof host) {
            if (err) *err = strdup("ERROR: fetch_url: URL has an invalid host.");
            return -1;
        }
        for (size_t i = 0; i < hl; i++) {
            unsigned char c = (unsigned char)rest[i];
            if (c >= 0x80) {
                if (err) *err = strdup("ERROR: fetch_url: non-ASCII host names are not supported (use punycode).");
                return -1;
            }
            host[i] = (char)tolower(c);
        }
        if (host[0] == '.') {
            if (err) *err = strdup("ERROR: fetch_url: URL has an invalid host.");
            return -1;
        }
        for (size_t i = 0; host[i]; i++) {
            unsigned char c = (unsigned char)host[i];
            if (!(isalnum(c) || c == '-' || c == '.' || c == '_')) {
                if (err) *err = strdup("ERROR: fetch_url: URL has an invalid host.");
                return -1;
            }
        }
        size_t hl2 = strlen(host);
        while (hl2 > 1 && host[hl2 - 1] == '.') host[--hl2] = 0;
        if (host[0] == '.' || strstr(host, "..") || strlen(host) > 253) {
            if (err) *err = strdup("ERROR: fetch_url: URL has an invalid host.");
            return -1;
        }
    }

    size_t rest_len = 0;
    const char *hash = strchr(ae, '#');
    if (hash) rest_len = (size_t)(hash - ae);
    else rest_len = strlen(ae);
    if (rest_len + 1 >= WEB_MAX_URL) {
        if (err) *err = strdup("ERROR: fetch_url: URL is too long.");
        return -1;
    }
    char tail[WEB_MAX_URL];
    if (rest_len == 0) {
        strcpy(tail, "/");
    } else {
        memcpy(tail, ae, rest_len);
        tail[rest_len] = 0;
    }

    char host_url[320];
    if (bracketed || strchr(host, ':'))
        snprintf(host_url, sizeof host_url, "[%s]", host);
    else
        snprintf(host_url, sizeof host_url, "%s", host);
    char portbuf[16] = "";
    if (port != (tls ? 443 : 80))
        snprintf(portbuf, sizeof portbuf, ":%d", port);
    int need = snprintf(u->url, sizeof u->url, "%s://%s%s%s",
                        tls ? "https" : "http", host_url, portbuf, tail);
    if (need < 0 || need >= (int)sizeof u->url) {
        if (err) *err = strdup("ERROR: fetch_url: URL is too long.");
        return -1;
    }
    snprintf(u->host, sizeof u->host, "%s", host);
    u->port = port;
    u->tls = tls;
    return 0;
}

static int host_literal_ip(const char *host, char *txt, size_t cap, int *out_family) {
    unsigned char buf[16];
    if (inet_pton(AF_INET, host, buf) == 1) {
        if (inet_ntop(AF_INET, buf, txt, (socklen_t)cap)) *out_family = AF_INET;
        return ipv4_is_public(buf) ? 1 : 0;
    }
    if (inet_pton(AF_INET6, host, buf) == 1) {
        if (inet_ntop(AF_INET6, buf, txt, (socklen_t)cap)) *out_family = AF_INET6;
        return ipv6_is_public(buf) ? 1 : 0;
    }
    return -1;
}

// Resolve a URL host and pin a public numeric address for curl. Every address
// returned by DNS is checked, so a host that includes a private address is
// rejected rather than raced. Literal IPs are checked directly.
static int web_resolve_host(WebUrl *u, char **err) {
    if (err) *err = NULL;
    const char *h = u->host;
    if (!strcmp(h, "localhost") || ends_with_ci(h, ".localhost") ||
        ends_with_ci(h, ".local") || ends_with_ci(h, ".internal") ||
        ends_with_ci(h, ".localdomain") || ends_with_ci(h, ".home.arpa")) {
        if (err) *err = kl_asprintf("ERROR: fetch_url blocked host \"%s\": local/private addresses are not allowed.", h);
        return -1;
    }
    char ip[64];
    int fam = 0;
    int lit = host_literal_ip(h, ip, sizeof ip, &fam);
    if (lit >= 0) {
        u->is_ip = 1;
        if (!lit) {
            if (err) *err = kl_asprintf("ERROR: fetch_url blocked private/local address %s.", h);
            return -1;
        }
        snprintf(u->ip, sizeof u->ip, "%s", ip);
        return 0;
    }

    struct addrinfo hints;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *res = NULL;
    int g = getaddrinfo(h, NULL, &hints, &res);
    if (g != 0) {
        if (err) *err = kl_asprintf("ERROR: fetch_url cannot resolve host \"%s\": %s", h, gai_strerror(g));
        return -1;
    }
    int bad = 0, found4 = 0, found6 = 0;
    char ip4[64] = "", ip6[64] = "";
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        if (ai->ai_family == AF_INET && ai->ai_addrlen >= sizeof(struct sockaddr_in)) {
            const struct sockaddr_in *sin = (const struct sockaddr_in *)ai->ai_addr;
            unsigned char b[4];
            memcpy(b, &sin->sin_addr.s_addr, 4);
            if (!ipv4_is_public(b)) bad = 1;
            else if (!found4) {
                inet_ntop(AF_INET, b, ip4, sizeof ip4);
                found4 = 1;
            }
        } else if (ai->ai_family == AF_INET6 && ai->ai_addrlen >= sizeof(struct sockaddr_in6)) {
            const struct sockaddr_in6 *sin6 = (const struct sockaddr_in6 *)ai->ai_addr;
            const unsigned char *b = sin6->sin6_addr.s6_addr;
            if (!ipv6_is_public(b)) bad = 1;
            else if (!found6) {
                inet_ntop(AF_INET6, b, ip6, sizeof ip6);
                found6 = 1;
            }
        }
    }
    freeaddrinfo(res);
    if (bad) {
        if (err) *err = kl_asprintf("ERROR: fetch_url blocked host \"%s\": resolves to a private/local address.", h);
        return -1;
    }
    if (!found4 && !found6) {
        if (err) *err = kl_asprintf("ERROR: fetch_url cannot resolve host \"%s\" to a public address.", h);
        return -1;
    }
    u->is_ip = 0;
    snprintf(u->ip, sizeof u->ip, "%s", found4 ? ip4 : ip6);
    return 0;
}

// Resolve a Location header (absolute, protocol-relative, root-relative or
// path-relative) against the current URL.
static char *web_resolve_redirect(const char *base, const char *loc) {
    if (!base || !loc) return NULL;
    while (*loc && isspace((unsigned char)*loc)) loc++;
    size_t n = strlen(loc);
    while (n && isspace((unsigned char)loc[n - 1])) n--;
    if (n == 0) return NULL;
    if (n >= 8 && (!strncasecmp(loc, "http://", 7) || !strncasecmp(loc, "https://", 8)))
        return kl_strndup(loc, n);
    const char *colon = strchr(base, ':');
    if (!colon) return NULL;
    if (n >= 2 && loc[0] == '/' && loc[1] == '/')
        return kl_asprintf("%.*s:%.*s", (int)(colon - base), base, (int)n, loc);
    const char *auth = strstr(base, "://");
    if (!auth) return NULL;
    auth += 3;
    const char *slash = strchr(auth, '/');
    const char *q = strchr(auth, '?');
    if (slash && q && q < slash) slash = NULL;
    if (!slash) {
        if (n && loc[0] == '/')
            return kl_asprintf("%s%.*s", base, (int)n, loc);
        if (loc[0] == '?')
            return kl_asprintf("%s%.*s", base, (int)n, loc);
        return kl_asprintf("%s/%.*s", base, (int)n, loc);
    }
    if (n && loc[0] == '/')
        return kl_asprintf("%.*s%.*s", (int)(slash - base), base, (int)n, loc);
    const char *last = slash;
    const char *qend = strpbrk(slash, "?#");
    const char *bend = qend ? qend : base + strlen(base);
    for (const char *p = slash; p < bend; p++)
        if (*p == '/') last = p;
    return kl_asprintf("%.*s/%.*s", (int)(last - base), base, (int)n, loc);
}

// ---- curl child process ----------------------------------------------------

// Run argv with stdout and stderr captured, a hard deadline and no shell.
// Returns 0 if the child exited 0, -1 otherwise; *code gets the exit status
// (-2 timeout, -3 interrupted). *out is always allocated when requested.
static int web_run(char *const argv[], int timeout_ms, char **out, int *code) {
    if (out) *out = NULL;
    if (code) *code = -1;
    // Flush stdio before fork: a failed exec must not let the child inherit
    // and flush the parent's buffered output into the capture pipe.
    fflush(NULL);
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -1;
    }
    if (pid == 0) {
        setpgid(0, 0);
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        if (pfd[1] > STDERR_FILENO) close(pfd[1]);
        execvp(argv[0], argv);
        _exit(127);
    }
    setpgid(pid, pid);
    close(pfd[1]);
    fcntl(pfd[0], F_SETFL, O_NONBLOCK);
    WBuf b = {0};
    long long deadline = kllm_mono_ms() + timeout_ms;
    int status = 0, exited = 0, timed = 0, intr = 0, rfd = pfd[0];
    volatile sig_atomic_t *flag = agent_tools_interrupt_flag();
    while (!exited || rfd >= 0) {
        if (!exited) {
            pid_t wr = waitpid(pid, &status, WNOHANG);
            if (wr == pid) exited = 1;
        }
        if (flag && *flag) { intr = 1; break; }
        long long left = deadline - kllm_mono_ms();
        if (left <= 0) { timed = 1; break; }
        if (rfd >= 0) {
            struct pollfd pf = { rfd, POLLIN, 0 };
            int pr = poll(&pf, 1, left > 50 ? 50 : (int)left);
            if (pr < 0 && errno != EINTR) break;
            if (pr > 0 && (pf.revents & (POLLIN | POLLHUP | POLLERR))) {
                for (;;) {
                    char tmp[4096];
                    ssize_t r = read(rfd, tmp, sizeof tmp);
                    if (r > 0) {
                        if (b.n < 16384) {
                            size_t take = (size_t)r;
                            if (take > 16384 - b.n) take = 16384 - b.n;
                            wb_add(&b, tmp, take);
                        }
                        continue;
                    }
                    if (r == 0) {
                        close(rfd);
                        rfd = -1;
                        break;
                    }
                    if (errno == EINTR) continue;
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    close(rfd);
                    rfd = -1;
                    break;
                }
            }
        } else if (!exited) {
            usleep(5 * 1000);
        }
    }
    if (rfd >= 0) {
        for (;;) {
            char tmp[4096];
            ssize_t r = read(rfd, tmp, sizeof tmp);
            if (r > 0) {
                if (b.n < 16384) {
                    size_t take = (size_t)r;
                    if (take > 16384 - b.n) take = 16384 - b.n;
                    wb_add(&b, tmp, take);
                }
                continue;
            }
            if (r < 0 && errno == EINTR) continue;
            break;
        }
        close(rfd);
    }
    if (timed || intr) {
        kill(-pid, SIGKILL);
        waitpid(pid, &status, 0);
        exited = 1;
    } else if (!exited) {
        pid_t wr = waitpid(pid, &status, 0);
        if (wr == pid) exited = 1;
    }
    if (out) *out = wb_take(&b);
    else wb_free(&b);
    if (timed) {
        if (code) *code = -2;
        return -1;
    }
    if (intr) {
        if (code) *code = -3;
        return -1;
    }
    if (!exited) return -1;
    int ec = -1;
    if (WIFEXITED(status)) ec = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) ec = 128 + WTERMSIG(status);
    if (code) *code = ec;
    return ec == 0 ? 0 : -1;
}

static void trim_tail(char *s) {
    if (!s) return;
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' ||
                 s[n - 1] == ' ' || s[n - 1] == '\t'))
        s[--n] = 0;
}

static char *trim_dup(const char *s, size_t n) {
    while (n && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) { s++; n--; }
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' ||
                 s[n - 1] == '\r' || s[n - 1] == '\n')) n--;
    return kl_strndup(s, n);
}

// Parse curl's -w trailer: status, content-type, redirect URL, tab-separated.
static int parse_meta(const char *out, int *status, char **ctype, char **redir) {
    *status = 0;
    *ctype = NULL;
    *redir = NULL;
    if (!out) return -1;
    const char *end = out + strlen(out);
    while (end > out && (end[-1] == '\n' || end[-1] == '\r')) end--;
    const char *start = end;
    while (start > out && start[-1] != '\n') start--;
    const char *t1 = memchr(start, '\t', (size_t)(end - start));
    if (!t1) return -1;
    const char *t2 = memchr(t1 + 1, '\t', (size_t)(end - (t1 + 1)));
    if (!t2) return -1;
    if (t1 == start) return -1;
    int code = 0;
    for (const char *p = start; p < t1; p++) {
        if (!isdigit((unsigned char)*p)) return -1;
        code = code * 10 + (*p - '0');
    }
    if (code < 100 || code > 599) return -1;
    *status = code;
    *ctype = trim_dup(t1 + 1, (size_t)(t2 - t1 - 1));
    *redir = trim_dup(t2 + 1, (size_t)(end - t2 - 1));
    return 0;
}

static void collapse_error_text(char *s) {
    if (!s) return;
    for (char *p = s; *p; p++) {
        if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
    }
    /* trim leading and trailing spaces */
    char *p = s;
    while (*p == ' ') p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
    trim_tail(s);
    if (strlen(s) > 300) s[300] = 0;
}

static int read_body_file(const char *path, char **body, size_t *blen,
                          char **err) {
    *body = NULL;
    *blen = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (err) *err = kl_asprintf("ERROR: fetch_url cannot read response body: %s",
                                    strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        if (err) *err = kl_asprintf("ERROR: fetch_url cannot stat response body: %s",
                                    strerror(errno));
        close(fd);
        return -1;
    }
    if (st.st_size > WEB_MAX_BODY) {
        if (err) *err = strdup("ERROR: fetch_url: page is larger than 2 MiB.");
        close(fd);
        return -1;
    }
    size_t size = st.st_size > 0 ? (size_t)st.st_size : 0;
    char *buf = malloc(size + 1);
    if (!buf) {
        if (err) *err = strdup("ERROR: out of memory");
        close(fd);
        return -1;
    }
    size_t got = 0;
    while (got < size) {
        ssize_t r = read(fd, buf + got, size - got);
        if (r > 0) got += (size_t)r;
        else if (r < 0 && errno == EINTR) continue;
        else break;
    }
    close(fd);
    if (got != size) {
        if (err) *err = strdup("ERROR: fetch_url: short read of response body.");
        free(buf);
        return -1;
    }
    buf[size] = 0;
    *body = buf;
    *blen = size;
    return 0;
}

// Perform one HTTP request (no redirect following in curl itself) and return
// the status, content type, redirect target and body file contents.
static int fetch_once(const WebUrl *u, const char *body_path, int *status,
                      char **ctype, char **redir, char **body, size_t *blen,
                      char **err) {
    *status = 0;
    *ctype = *redir = *body = NULL;
    *blen = 0;
    if (err) *err = NULL;
    const char *ver = getenv("KEPLER_VERSION");
    char ua[96];
    snprintf(ua, sizeof ua, "kepler-llm/%s", ver && *ver ? ver : "0");
    char resolve[512];
    const char *resolve_arg = NULL;
    if (!u->is_ip) {
        if (strchr(u->ip, ':'))
            snprintf(resolve, sizeof resolve, "%s:%d:[%s]", u->host, u->port, u->ip);
        else
            snprintf(resolve, sizeof resolve, "%s:%d:%s", u->host, u->port, u->ip);
        resolve_arg = resolve;
    }
    char *av[40];
    int n = 0;
    av[n++] = "curl";
    av[n++] = "-sS";
    av[n++] = "--proto";
    av[n++] = "=http,https";
    av[n++] = "--connect-timeout";
    av[n++] = "5";
    av[n++] = "--max-time";
    av[n++] = "15";
    av[n++] = "--max-redirs";
    av[n++] = "0";
    av[n++] = "--max-filesize";
    av[n++] = "2097152";
    av[n++] = "--compressed";
    av[n++] = "--user-agent";
    av[n++] = ua;
    av[n++] = "--header";
    av[n++] = "Accept: text/html,application/xhtml+xml,text/plain;q=0.9,application/json;q=0.8,*/*;q=0.5";
    if (resolve_arg) {
        av[n++] = "--resolve";
        av[n++] = resolve;
    }
    av[n++] = "--output";
    av[n++] = (char *)body_path;
    av[n++] = "--write-out";
    av[n++] = "%{http_code}\t%{content_type}\t%{redirect_url}\n";
    av[n++] = "--url";
    av[n++] = (char *)u->url;
    av[n] = NULL;
    char *raw = NULL;
    int code = -1;
    int rc = web_run(av, WEB_RUN_TIMEOUT, &raw, &code);
    if (rc != 0) {
        if (code == -2) {
            if (err) *err = strdup("ERROR: fetch_url timed out after 15s.");
        } else if (code == -3) {
            if (err) *err = strdup("ERROR: fetch_url interrupted.");
        } else if (raw && strstr(raw, "Maximum file size exceeded")) {
            if (err) *err = strdup("ERROR: fetch_url: page is larger than 2 MiB.");
        } else if (code == 63) {
            if (err) *err = strdup("ERROR: fetch_url: page is larger than 2 MiB.");
        } else {
            char *msg = raw ? strdup(raw) : strdup("");
            if (msg) collapse_error_text(msg);
            if (code == 127 && (!msg || !*msg)) {
                if (err) *err = strdup("ERROR: fetch_url requires curl (not installed or not in PATH).");
            } else if (msg && *msg) {
                if (err) *err = kl_asprintf("ERROR: fetch_url: %s", msg);
            } else {
                if (err) *err = kl_asprintf("ERROR: fetch_url: curl exited with code %d.", code);
            }
            free(msg);
        }
        free(raw);
        return -1;
    }
    int rc_meta = parse_meta(raw, status, ctype, redir);
    free(raw);
    if (rc_meta != 0) {
        if (err) *err = strdup("ERROR: fetch_url: malformed HTTP response metadata.");
        return -1;
    }
    if (*status >= 300 && *status < 400 && *redir && **redir &&
        *status != 304) {
        return 0;   // redirect: caller resolves and validates the target
    }
    if (read_body_file(body_path, body, blen, err) != 0) {
        free(*ctype);
        free(*redir);
        *ctype = *redir = NULL;
        return -1;
    }
    return 0;
}

// ---- HTML to readable text ------------------------------------------------

typedef struct {
    const char *name;
    const char *utf8;
} HtmlEnt;

static const HtmlEnt g_ents[] = {
    { "amp", "&" }, { "lt", "<" }, { "gt", ">" }, { "quot", "\"" },
    { "apos", "'" }, { "nbsp", " " }, { "mdash", "\xE2\x80\x94" },
    { "ndash", "\xE2\x80\x93" }, { "hellip", "\xE2\x80\xA6" },
    { "laquo", "\xC2\xAB" }, { "raquo", "\xC2\xBB" },
    { "lsquo", "\xE2\x80\x98" }, { "rsquo", "\xE2\x80\x99" },
    { "ldquo", "\xE2\x80\x9C" }, { "rdquo", "\xE2\x80\x9D" },
    { "copy", "\xC2\xA9" }, { "reg", "\xC2\xAE" },
    { "trade", "\xE2\x84\xA2" }, { "middot", "\xC2\xB7" },
    { "bull", "\xE2\x80\xA2" }, { "times", "\xC3\x97" },
    { "divide", "\xC3\xB7" }, { "deg", "\xC2\xB0" },
    { "euro", "\xE2\x82\xAC" }, { "pound", "\xC2\xA3" },
    { "yen", "\xC2\xA5" }, { "sect", "\xC2\xA7" },
    { "para", "\xC2\xB6" }, { "plusmn", "\xC2\xB1" },
    { "frac12", "\xC2\xBD" }, { "frac14", "\xC2\xBC" },
    { "frac34", "\xC2\xBE" }, { "ensp", " " }, { "emsp", " " },
    { "thinsp", " " }, { "zwnj", "" }, { "zwj", "" }, { "shy", "" },
};

// Decode one &...; entity into out. Returns bytes consumed from s (>=1).
static size_t html_entity(const char *s, size_t n, WBuf *out) {
    if (n == 0 || *s != '&') return 0;
    size_t lim = n < 24 ? n : 24;
    const char *semi = memchr(s, ';', lim);
    if (!semi) return 1;
    size_t around = (size_t)(semi - s + 1);
    size_t len = (size_t)(semi - s - 1);
    const char *name = s + 1;
    if (len == 0) return 1;
    if (name[0] == '#') {
        unsigned cp = 0;
        int ok = 1;
        if (len >= 2 && (name[1] == 'x' || name[1] == 'X')) {
            if (len < 3) ok = 0;
            for (size_t i = 2; i < len && ok; i++) {
                int d;
                unsigned char c = (unsigned char)name[i];
                if (c >= '0' && c <= '9') d = c - '0';
                else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
                else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
                else { ok = 0; break; }
                cp = cp * 16 + (unsigned)d;
                if (cp > 0x10FFFF) ok = 0;
            }
        } else {
            for (size_t i = 1; i < len && ok; i++) {
                unsigned char c = (unsigned char)name[i];
                if (!isdigit(c)) { ok = 0; break; }
                cp = cp * 10 + (unsigned)(c - '0');
                if (cp > 0x10FFFF) ok = 0;
            }
        }
        if (ok && cp != 0) {
            char tmp[4];
            size_t k = kl_utf8_put(tmp, cp);
            wb_add(out, tmp, k);
            return around;
        }
        return 1;
    }
    for (size_t i = 0; i < sizeof g_ents / sizeof g_ents[0]; i++) {
        size_t el = strlen(g_ents[i].name);
        if (el == len && !memcmp(g_ents[i].name, name, len)) {
            wb_s(out, g_ents[i].utf8);
            return around;
        }
    }
    return 1;
}

static int ci_eq(const char *a, size_t n, const char *b) {
    size_t bl = strlen(b);
    return n == bl && !strncasecmp(a, b, bl);
}

static int is_block_tag(const char *n, size_t nl) {
    static const char *tags[] = {
        "p", "div", "section", "article", "header", "footer", "nav", "main",
        "aside", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "dl",
        "dt", "dd", "blockquote", "pre", "table", "form", "fieldset",
        "figure", "figcaption", "address", "details", "summary", "hr",
        NULL
    };
    for (int i = 0; tags[i]; i++) if (ci_eq(n, nl, tags[i])) return 1;
    return 0;
}

static void raw_newlines(WBuf *b, int want) {
    if (b->n >= WEB_HTML_RAW_MAX) return;
    if (b->n == 0) return;
    if (b->p[b->n - 1] != '\n') {
        wb_c(b, '\n');
        if (want > 1) {
            if (b->n < WEB_HTML_RAW_MAX) wb_c(b, '\n');
        }
    } else if (want > 1) {
        if (b->n < 2 || b->p[b->n - 2] != '\n') {
            if (b->n < WEB_HTML_RAW_MAX) wb_c(b, '\n');
        }
    }
}

// Find a case-insensitive closing tag such as "</script" and return the
// pointer after its '>' (or end when there is no closing tag).
static const char *skip_raw_element(const char *from, const char *end,
                                    const char *name, size_t nl) {
    char needle[40];
    if (nl + 3 >= sizeof needle) return end;
    needle[0] = '<';
    needle[1] = '/';
    for (size_t i = 0; i < nl; i++) needle[2 + i] = name[i];
    needle[2 + nl] = 0;
    size_t nlen = nl + 2;
    for (const char *s = from; s + nlen <= end; s++) {
        if (*s != '<') continue;
        if (strncasecmp(s, needle, nlen) != 0) continue;
        const char *after = s + nlen;
        if (after < end && *after != '>' && *after != '/' &&
            !isspace((unsigned char)*after))
            continue;
        const char *gt = memchr(s, '>', (size_t)(end - s));
        return gt ? gt + 1 : end;
    }
    return end;
}

static int html_to_text(const char *html, size_t len, char **title_out,
                        char **text_out) {
    *title_out = NULL;
    *text_out = NULL;
    WBuf title = {0}, raw = {0};
    const char *p = html, *end = html + len;
    int in_head = 0, in_title = 0;
    while (p < end) {
        if (*p == '<') {
            if (end - p >= 4 && !memcmp(p, "<!--", 4)) {
                const char *q = p + 4;
                while (q + 2 < end && memcmp(q, "-->", 3) != 0) q++;
                p = q + 2 < end ? q + 3 : end;
                continue;
            }
            if (end - p >= 2 && (p[1] == '!' || p[1] == '?')) {
                const char *q = memchr(p + 2, '>', (size_t)(end - p - 2));
                p = q ? q + 1 : end;
                continue;
            }
            const char *t = p + 1;
            int closing = 0;
            if (t < end && *t == '/') { closing = 1; t++; }
            const char *name = t;
            while (t < end && (isalnum((unsigned char)*t) || *t == '-' || *t == ':'))
                t++;
            size_t nl = (size_t)(t - name);
            const char *q = t;
            int quote = 0;
            while (q < end) {
                char c = *q;
                if (quote) {
                    if (c == quote) quote = 0;
                } else if (c == '"' || c == '\'') {
                    quote = c;
                } else if (c == '>') {
                    q++;
                    break;
                }
                q++;
            }
            if (q > end) q = end;
            int self_close = q >= p + 2 && q[-2] == '/';
            if (nl) {
                if (!closing && ci_eq(name, nl, "title")) {
                    in_title = 1;
                    if (title.n == 0) { /* keep first title */ }
                } else if (closing && ci_eq(name, nl, "title")) {
                    in_title = 0;
                } else if (!closing && ci_eq(name, nl, "head")) {
                    in_head = 1;
                } else if (closing && ci_eq(name, nl, "head")) {
                    in_head = 0;
                } else if (!closing && !self_close &&
                           (ci_eq(name, nl, "script") || ci_eq(name, nl, "style") ||
                            ci_eq(name, nl, "noscript") || ci_eq(name, nl, "svg") ||
                            ci_eq(name, nl, "template"))) {
                    p = skip_raw_element(q, end, name, nl);
                    continue;
                } else if (closing) {
                    if (ci_eq(name, nl, "li") || ci_eq(name, nl, "tr")) {
                        raw_newlines(&raw, 1);
                    } else if (ci_eq(name, nl, "td") || ci_eq(name, nl, "th")) {
                        wb_s(&raw, " | ");
                    } else if (is_block_tag(name, nl)) {
                        raw_newlines(&raw, 2);
                    }
                } else {
                    if (ci_eq(name, nl, "br")) {
                        raw_newlines(&raw, 1);
                    } else if (ci_eq(name, nl, "hr")) {
                        raw_newlines(&raw, 2);
                    } else if (ci_eq(name, nl, "li") || ci_eq(name, nl, "tr")) {
                        raw_newlines(&raw, 1);
                    } else if (is_block_tag(name, nl)) {
                        raw_newlines(&raw, 2);
                    }
                }
            }
            p = q;
            continue;
        }
        if (in_title) {
            if (*p == '&') {
                size_t used = html_entity(p, (size_t)(end - p), &title);
                p += used ? used : 1;
            } else {
                unsigned char c = (unsigned char)*p++;
                if (title.n < 512)
                    wb_c(&title, (c == '\n' || c == '\r' || c == '\t' || c == ' ') ? ' ' : (char)c);
            }
            continue;
        }
        if (in_head) {
            p++;
            continue;
        }
        if (*p == '&') {
            size_t used = html_entity(p, (size_t)(end - p), &raw);
            p += used ? used : 1;
            continue;
        }
        unsigned char c = (unsigned char)*p++;
        if (raw.n >= WEB_HTML_RAW_MAX) continue;
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') wb_c(&raw, ' ');
        else if (c >= 0x20 && c != 0x7f) wb_c(&raw, (char)c);
    }

    // Normalize line whitespace and collapse blank lines to one.
    WBuf clean = {0};
    if (raw.p) {
        char *line = raw.p;
        char *rend = raw.p + raw.n;
        while (line < rend) {
            char *nl = memchr(line, '\n', (size_t)(rend - line));
            size_t ll = nl ? (size_t)(nl - line) : (size_t)(rend - line);
            while (ll && (line[0] == ' ' || line[0] == '\t')) { line++; ll--; }
            while (ll && (line[ll - 1] == ' ' || line[ll - 1] == '\t')) ll--;
            if (ll == 0) {
                if (clean.n > 0 &&
                    !(clean.n >= 2 && clean.p[clean.n - 1] == '\n' &&
                      clean.p[clean.n - 2] == '\n'))
                    wb_c(&clean, '\n');
            } else {
                if (clean.n > 0 && clean.p[clean.n - 1] != '\n')
                    wb_c(&clean, '\n');
                int space = 0;
                for (size_t i = 0; i < ll; i++) {
                    char c = line[i];
                    if (c == ' ' || c == '\t') {
                        if (clean.n > 0) space = 1;
                        continue;
                    }
                    if (space && clean.n > 0 && clean.p[clean.n - 1] != '\n')
                        wb_c(&clean, ' ');
                    space = 0;
                    wb_c(&clean, c);
                }
                wb_c(&clean, '\n');
            }
            if (!nl) break;
            line = nl + 1;
        }
    }
    while (clean.n && clean.p[clean.n - 1] == '\n') clean.p[--clean.n] = 0;

    // Collapse and trim the title.
    WBuf tclean = {0};
    int space = 0;
    if (title.p) {
        for (size_t i = 0; i < title.n; i++) {
            char c = title.p[i];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { space = 1; continue; }
            if (space && tclean.n) wb_c(&tclean, ' ');
            space = 0;
            wb_c(&tclean, c);
        }
    }
    *title_out = wb_take(&tclean);
    *text_out = wb_take(&clean);
    wb_free(&title);
    wb_free(&raw);
    return (*title_out && *text_out) ? 0 : -1;
}

static int ci_contains(const char *hay, size_t n, const char *needle) {
    size_t m = strlen(needle);
    if (m == 0) return 1;
    for (size_t i = 0; i + m <= n; i++) {
        size_t j = 0;
        while (j < m && tolower((unsigned char)hay[i + j]) ==
                        tolower((unsigned char)needle[j])) j++;
        if (j == m) return 1;
    }
    return 0;
}

// Sanitize plain text: normalize CRLF, control bytes and trailing spaces,
// collapse runs of blank lines to one.
static char *clean_plain(const char *body, size_t len) {
    WBuf out = {0};
    int newlines = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)body[i];
        if (c == '\r') {
            if (i + 1 < len && body[i + 1] == '\n') continue;
            c = '\n';
        }
        if (c == '\t') c = ' ';
        if (c == '\n') {
            if (out.n == 0) continue;
            if (out.p[out.n - 1] == ' ') out.p[--out.n] = 0;
            newlines++;
            if (newlines <= 2) wb_c(&out, '\n');
            continue;
        }
        if (c < 0x20 || c == 0x7f) continue;
        newlines = 0;
        wb_c(&out, (char)c);
    }
    while (out.n && (out.p[out.n - 1] == '\n' || out.p[out.n - 1] == ' '))
        out.p[--out.n] = 0;
    return wb_take(&out);
}

static size_t utf8_cut(const char *s, size_t len, int max_chars) {
    if (max_chars <= 0) return 0;
    size_t i = 0;
    int chars = 0;
    while (i < len && chars < max_chars) {
        unsigned char c = (unsigned char)s[i];
        size_t step = 1;
        if ((c & 0xE0) == 0xC0) step = 2;
        else if ((c & 0xF0) == 0xE0) step = 3;
        else if ((c & 0xF8) == 0xF0) step = 4;
        if (i + step > len) step = len - i;
        i += step;
        chars++;
    }
    return i;
}

// Turn a fetched response into the final tool output.
static int render_response(const char *url, const char *ctype_in,
                           const char *body, size_t blen, int max_chars,
                           char **out, char **err) {
    *out = NULL;
    if (err) *err = NULL;
    if (blen && memchr(body, 0, blen)) {
        if (err) *err = strdup("ERROR: fetch_url: response looks binary (NUL byte); only HTML/text pages are supported.");
        return -1;
    }
    char ct[128] = "";
    if (ctype_in && *ctype_in) {
        const char *cs = ctype_in;
        while (*cs == ' ' || *cs == '\t') cs++;
        const char *semi = strchr(cs, ';');
        size_t cn = semi ? (size_t)(semi - cs) : strlen(cs);
        while (cn && (cs[cn - 1] == ' ' || cs[cn - 1] == '\t')) cn--;
        if (cn >= sizeof ct) cn = sizeof ct - 1;
        for (size_t i = 0; i < cn; i++) ct[i] = (char)tolower((unsigned char)cs[i]);
        ct[cn] = 0;
    }
    int is_html = 0;
    if (ct[0]) {
        if (!strcmp(ct, "text/html") || !strcmp(ct, "application/xhtml+xml")) {
            is_html = 1;
        } else if (!strncmp(ct, "text/", 5) || !strcmp(ct, "application/json") ||
                   !strcmp(ct, "application/xml") || strstr(ct, "+json") ||
                   strstr(ct, "+xml")) {
            is_html = 0;
        } else {
            if (err) *err = kl_asprintf("ERROR: fetch_url: unsupported content type \"%s\" (only HTML and text pages are supported).", ct);
            return -1;
        }
    } else {
        if (ci_contains(body, blen, "<html") || ci_contains(body, blen, "<!doctype html") ||
            ci_contains(body, blen, "<head") || ci_contains(body, blen, "<body") ||
            ci_contains(body, blen, "<title"))
            is_html = 1;
        snprintf(ct, sizeof ct, "%s", is_html ? "text/html" : "text/plain");
    }

    char *title = NULL, *text = NULL;
    if (is_html) {
        if (html_to_text(body, blen, &title, &text) != 0) {
            free(title);
            free(text);
            if (err) *err = strdup("ERROR: out of memory");
            return -1;
        }
    } else {
        title = strdup("");
        text = clean_plain(body, blen);
        if (!title || !text) {
            free(title);
            free(text);
            if (err) *err = strdup("ERROR: out of memory");
            return -1;
        }
    }

    size_t tlen = strlen(text);
    size_t cut = utf8_cut(text, tlen, max_chars);
    int truncated = 0;
    if (cut < tlen) {
        text[cut] = 0;
        truncated = 1;
    }
    // Trim title whitespace and cap it.
    if (title) {
        char *t = title;
        while (*t == ' ') t++;
        size_t tn = strlen(t);
        while (tn && t[tn - 1] == ' ') t[--tn] = 0;
        if (tn > 300) t[300] = 0;
        if (t != title) memmove(title, t, strlen(t) + 1);
    }

    WBuf b = {0};
    if (title && *title) wb_addf(&b, "title: %s\n", title);
    wb_addf(&b, "url: %s\n", url);
    wb_addf(&b, "content-type: %s\n---\n", ct);
    if (*text) wb_s(&b, text);
    else wb_s(&b, is_html ? "(no readable text extracted; the page may require JavaScript or a browser)" : "(empty response)");
    if (truncated) wb_s(&b, "\n[truncated]");
    free(title);
    free(text);
    if (!b.p) {
        if (err) *err = strdup("ERROR: out of memory");
        return -1;
    }
    *out = wb_take(&b);
    return 0;
}

// ---- public entry ----------------------------------------------------------

// Canonicalize an http/https URL the same way the fetcher will, without
// resolving DNS. Used for policy resources so whitespace, case, fragments and
// default ports cannot dodge a deny rule. Returns 0 on success.
int agent_web_canonical_url(const char *in, char **out) {
    if (!out) return -1;
    *out = NULL;
    WebUrl u;
    char *err = NULL;
    if (web_parse_url(in, &u, &err) != 0) {
        free(err);
        return -1;
    }
    free(err);
    *out = strdup(u.url);
    return *out ? 0 : -1;
}

int agent_web_fetch(const char *raw_url, int max_chars, char **out) {
    if (out) *out = NULL;
    if (!out) return -1;
    if (!raw_url || !*raw_url) {
        *out = strdup("ERROR: fetch_url needs a non-empty \"url\".");
        return -1;
    }
    if (max_chars <= 0) max_chars = WEB_DEFAULT_CHARS;
    if (max_chars > WEB_MAX_CHARS) max_chars = WEB_MAX_CHARS;

    char tmpl[] = "/tmp/kepler-web-XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        *out = kl_asprintf("ERROR: fetch_url cannot create a temporary file: %s",
                           strerror(errno));
        return -1;
    }
    close(fd);

    char *cur = strdup(raw_url);
    if (!cur) {
        unlink(tmpl);
        *out = strdup("ERROR: out of memory");
        return -1;
    }
    char *errmsg = NULL;
    int rc = -1;
    for (int hop = 0; ; hop++) {
        WebUrl u;
        if (web_parse_url(cur, &u, &errmsg) != 0) break;
        if (web_resolve_host(&u, &errmsg) != 0) break;
        int status = 0;
        char *ctype = NULL, *redir = NULL, *body = NULL;
        size_t blen = 0;
        if (fetch_once(&u, tmpl, &status, &ctype, &redir, &body, &blen, &errmsg) != 0) {
            free(ctype); free(redir); free(body);
            break;
        }
        int is_redirect = status >= 300 && status < 400 && status != 304;
        if (is_redirect && redir && *redir) {
            if (hop >= WEB_MAX_REDIRECTS) {
                errmsg = strdup("ERROR: fetch_url: too many redirects (max 5).");
                free(ctype); free(redir); free(body);
                break;
            }
            char *next = web_resolve_redirect(u.url, redir);
            free(ctype);
            free(redir);
            free(body);
            if (!next || !*next) {
                free(next);
                errmsg = strdup("ERROR: fetch_url: invalid redirect target.");
                break;
            }
            free(cur);
            cur = next;
            continue;
        }
        if (status >= 400) {
            errmsg = kl_asprintf("ERROR: fetch_url: HTTP %d for %s", status, u.url);
            free(ctype); free(redir); free(body);
            break;
        }
        if (status < 200 || status >= 300) {
            errmsg = kl_asprintf("ERROR: fetch_url: HTTP %d with no redirect target for %s",
                                 status, u.url);
            free(ctype); free(redir); free(body);
            break;
        }
        char *render_err = NULL;
        rc = render_response(u.url, ctype, body ? body : "", blen,
                             max_chars, out, &render_err);
        free(ctype);
        free(redir);
        free(body);
        if (rc != 0) errmsg = render_err;
        break;
    }
    unlink(tmpl);
    free(cur);
    if (rc != 0) {
        *out = errmsg ? errmsg : strdup("ERROR: fetch_url failed.");
        return -1;
    }
    free(errmsg);
    return 0;
}
