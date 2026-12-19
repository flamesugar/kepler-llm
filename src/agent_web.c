// agent_web.c — native web page fetching, search and readable-text extraction.
//
// The network transport is delegated to the `curl` command-line helper (the
// engine links no TLS library), invoked directly with argv and no shell.
// Everything else is local and native: URL parsing, private/local address
// blocking (including DNS results and every redirect hop), redirect following,
// content-type checks, HTML-to-text extraction, search-result parsing
// (DuckDuckGo HTML and JSON/SearXNG). Bodies are capped at 2 MiB,
// redirects at 5 hops and queries at 512 bytes. Successfully extracted pages
// are cached under $XDG_CACHE_HOME/kepler/web (private, atomically written,
// bounded by entries and bytes) for offline fetch_url and local cache search
// through web_search offline=true; KEPLER_WEB_CACHE=0 disables caching.
#include "agent_tools_internal.h"
#include "clocksub.h"
#include "kl_util.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define WEB_MAX_URL       2048
#define WEB_MAX_BODY      (2 * 1024 * 1024)
#define WEB_MAX_REDIRECTS 5
#define WEB_RUN_TIMEOUT   20000
#define WEB_DEFAULT_CHARS 8000
#define WEB_MAX_CHARS     48000
#define WEB_HTML_RAW_MAX  (256 * 1024)
#define WEB_SEARCH_DEFAULT_LIMIT 5
#define WEB_SEARCH_MAX_LIMIT     10
#define WEB_SEARCH_MAX_RESULTS   40
#define WEB_SEARCH_QUERY_MAX     512
#define WEB_SEARCH_DEFAULT_URL   "https://lite.duckduckgo.com/lite/?q={query}"
#define WEB_CACHE_MAX_ENTRIES    200
#define WEB_CACHE_MAX_BYTES      (32 * 1024 * 1024)
#define WEB_CACHE_MAX_FILE       (WEB_MAX_BODY + 8192)
#define WEB_CACHE_MAX_TERMS      16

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
static int host_is_local_name(const char *h) {
    return !strcmp(h, "localhost") || ends_with_ci(h, ".localhost") ||
           ends_with_ci(h, ".local") || ends_with_ci(h, ".internal") ||
           ends_with_ci(h, ".localdomain") || ends_with_ci(h, ".home.arpa");
}

// Syntactic check used for URLs extracted from search results: reject local
// names and literal private/local IPs without performing DNS.
static int host_is_blocked_syntactic(const char *h) {
    if (host_is_local_name(h)) return 1;
    char ip[64];
    int fam = 0;
    return host_literal_ip(h, ip, sizeof ip, &fam) == 0;
}

static int web_resolve_host(WebUrl *u, char **err) {
    if (err) *err = NULL;
    const char *h = u->host;
    if (host_is_local_name(h)) {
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

// Lowercase the media type without parameters ("text/html; charset=...").
static void web_ctype_base(const char *in, char *ct, size_t cap) {
    if (!ct || cap == 0) return;
    ct[0] = 0;
    if (!in) return;
    const char *cs = in;
    while (*cs == ' ' || *cs == '\t') cs++;
    const char *semi = strchr(cs, ';');
    size_t cn = semi ? (size_t)(semi - cs) : strlen(cs);
    while (cn && (cs[cn - 1] == ' ' || cs[cn - 1] == '\t')) cn--;
    if (cn >= cap) cn = cap - 1;
    for (size_t i = 0; i < cn; i++) ct[i] = (char)tolower((unsigned char)cs[i]);
    ct[cn] = 0;
}

// Extract readable document fields from one fetched response.
typedef struct {
    char *title;
    char *text;
    char ctype[128];
    int is_html;
} WebExtract;

static void web_extract_free(WebExtract *e) {
    if (!e) return;
    free(e->title);
    free(e->text);
    memset(e, 0, sizeof *e);
}

static int extract_response(const char *ctype_in, const char *body, size_t blen,
                            WebExtract *e, char **err) {
    memset(e, 0, sizeof *e);
    if (err) *err = NULL;
    if (blen && memchr(body, 0, blen)) {
        if (err) *err = strdup("ERROR: fetch_url: response looks binary (NUL byte); only HTML/text pages are supported.");
        return -1;
    }
    char ct[128];
    web_ctype_base(ctype_in, ct, sizeof ct);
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
    // Trim title whitespace and cap it.
    if (title) {
        char *t = title;
        while (*t == ' ') t++;
        size_t tn = strlen(t);
        while (tn && t[tn - 1] == ' ') t[--tn] = 0;
        if (tn > 300) t[300] = 0;
        if (t != title) memmove(title, t, strlen(t) + 1);
    }
    e->title = title;
    e->text = text;
    e->is_html = is_html;
    snprintf(e->ctype, sizeof e->ctype, "%s", ct);
    return 0;
}

// Format one document as the final tool output. `cache_note` is non-NULL
// when the text came from the local offline cache.
static int format_page(const char *url, const char *title, const char *ctype,
                       int is_html, const char *text, int max_chars,
                       const char *cache_note, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (!text) text = "";
    size_t tlen = strlen(text);
    size_t cut = utf8_cut(text, tlen, max_chars);
    int truncated = cut < tlen;

    WBuf b = {0};
    int bad = 0;
    if (title && *title) bad |= (wb_addf(&b, "title: %s\n", title) != 0);
    bad |= (wb_addf(&b, "url: %s\n", url) != 0);
    bad |= (wb_addf(&b, "content-type: %s\n", ctype) != 0);
    if (cache_note && *cache_note)
        bad |= (wb_addf(&b, "cache: %s\n", cache_note) != 0);
    bad |= (wb_s(&b, "---\n") != 0);
    if (cut) {
        bad |= (wb_add(&b, text, cut) != 0);
    } else {
        bad |= (wb_s(&b, is_html ? "(no readable text extracted; the page may require JavaScript or a browser)"
                                 : "(empty response)") != 0);
    }
    if (truncated) bad |= (wb_s(&b, "\n[truncated]") != 0);
    if (bad || !b.p) {
        wb_free(&b);
        if (err) *err = strdup("ERROR: out of memory");
        return -1;
    }
    if (out) *out = wb_take(&b);
    else wb_free(&b);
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

static int canonical_query_ex(const char *in, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (!in || !*in) {
        if (err) *err = strdup("ERROR: web_search needs a non-empty \"query\".");
        return -1;
    }
    const unsigned char *p = (const unsigned char *)in;
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' ||
                   *p == '\v' || *p == '\f'))
        p++;
    const unsigned char *e = p + strlen((const char *)p);
    while (e > p && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\n' ||
                     e[-1] == '\r' || e[-1] == '\v' || e[-1] == '\f'))
        e--;
    if (e == p) {
        if (err) *err = strdup("ERROR: web_search needs a non-empty \"query\".");
        return -1;
    }
    WBuf b = {0};
    int pending_space = 0;
    for (const unsigned char *q = p; q < e; q++) {
        unsigned char c = *q;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
            c == '\v' || c == '\f') {
            if (b.n) pending_space = 1;
            continue;
        }
        if (c < 0x20 || c == 0x7f) {
            wb_free(&b);
            if (err) *err = strdup("ERROR: web_search: query contains control characters.");
            return -1;
        }
        if (pending_space) {
            if (b.n >= WEB_SEARCH_QUERY_MAX) {
                wb_free(&b);
                if (err) *err = kl_asprintf("ERROR: web_search: query is longer than %d bytes.",
                                            WEB_SEARCH_QUERY_MAX);
                return -1;
            }
            if (wb_c(&b, ' ') != 0) {
                wb_free(&b);
                if (err) *err = strdup("ERROR: out of memory");
                return -1;
            }
            pending_space = 0;
        }
        if (b.n >= WEB_SEARCH_QUERY_MAX) {
            wb_free(&b);
            if (err) *err = kl_asprintf("ERROR: web_search: query is longer than %d bytes.",
                                        WEB_SEARCH_QUERY_MAX);
            return -1;
        }
        if (wb_c(&b, (char)c) != 0) {
            wb_free(&b);
            if (err) *err = strdup("ERROR: out of memory");
            return -1;
        }
    }
    if (!b.n) {
        wb_free(&b);
        if (err) *err = strdup("ERROR: web_search needs a non-empty \"query\".");
        return -1;
    }
    if (out) *out = wb_take(&b);
    else wb_free(&b);
    return 0;
}

// Collapse whitespace and validate a search query (max 512 bytes). Used for
// policy resources and tool summaries as well as the search itself.
int agent_web_canonical_query(const char *in, char **out) {
    return canonical_query_ex(in, out, NULL);
}

// ---- shared fetch pipeline -------------------------------------------------

typedef struct {
    char *url;
    char *ctype;
    char *body;
    size_t blen;
    int status;
} WebResponse;

static void web_response_free(WebResponse *r) {
    if (!r) return;
    free(r->url);
    free(r->ctype);
    free(r->body);
    memset(r, 0, sizeof *r);
}

// Fetch a URL, following up to five validated redirects. Every hop goes
// through URL parsing, DNS checks and the public-IP pin in fetch_once().
static int fetch_response(const char *raw_url, WebResponse *r, char **errmsg) {
    memset(r, 0, sizeof *r);
    if (errmsg) *errmsg = NULL;
    char tmpl[] = "/tmp/kepler-web-XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        if (errmsg) *errmsg = kl_asprintf("ERROR: fetch_url cannot create a temporary file: %s",
                                          strerror(errno));
        return -1;
    }
    close(fd);

    char *cur = strdup(raw_url);
    if (!cur) {
        unlink(tmpl);
        if (errmsg) *errmsg = strdup("ERROR: out of memory");
        return -1;
    }
    int rc = -1;
    for (int hop = 0; ; hop++) {
        WebUrl u;
        if (web_parse_url(cur, &u, errmsg) != 0) break;
        if (web_resolve_host(&u, errmsg) != 0) break;
        int status = 0;
        char *ctype = NULL, *redir = NULL, *body = NULL;
        size_t blen = 0;
        if (fetch_once(&u, tmpl, &status, &ctype, &redir, &body, &blen, errmsg) != 0) {
            free(ctype); free(redir); free(body);
            break;
        }
        int is_redirect = status >= 300 && status < 400 && status != 304;
        if (is_redirect && redir && *redir) {
            if (hop >= WEB_MAX_REDIRECTS) {
                if (errmsg) *errmsg = strdup("ERROR: fetch_url: too many redirects (max 5).");
                free(ctype); free(redir); free(body);
                break;
            }
            char *next = web_resolve_redirect(u.url, redir);
            free(ctype); free(redir); free(body);
            if (!next || !*next) {
                free(next);
                if (errmsg) *errmsg = strdup("ERROR: fetch_url: invalid redirect target.");
                break;
            }
            free(cur);
            cur = next;
            continue;
        }
        if (status >= 400) {
            if (errmsg) *errmsg = kl_asprintf("ERROR: fetch_url: HTTP %d for %s", status, u.url);
            free(ctype); free(redir); free(body);
            break;
        }
        if (status < 200 || status >= 300) {
            if (errmsg) *errmsg = kl_asprintf("ERROR: fetch_url: HTTP %d with no redirect target for %s",
                                              status, u.url);
            free(ctype); free(redir); free(body);
            break;
        }
        r->url = strdup(u.url);
        if (!r->url) {
            free(ctype); free(redir); free(body);
            if (errmsg) *errmsg = strdup("ERROR: out of memory");
            break;
        }
        r->ctype = ctype;
        r->body = body;
        r->blen = blen;
        r->status = status;
        free(redir);
        rc = 0;
        break;
    }
    unlink(tmpl);
    free(cur);
    if (rc == 0 && errmsg) *errmsg = NULL;
    return rc;
}

// Replace a shared fetch-pipeline error prefix for another web tool.
static char *relabel_fetch_error(char *msg, const char *tool) {
    if (!msg || !tool) return msg;
    static const char needle[] = "fetch_url";
    const size_t nlen = sizeof needle - 1, rlen = strlen(tool);
    size_t total = 0;
    for (const char *p = msg; *p; ) {
        if (!strncmp(p, needle, nlen)) { total += rlen; p += nlen; }
        else { total++; p++; }
    }
    char *res = malloc(total + 1);
    if (!res) return msg;
    char *d = res;
    for (const char *p = msg; *p; ) {
        if (!strncmp(p, needle, nlen)) { memcpy(d, tool, rlen); d += rlen; p += nlen; }
        else *d++ = *p++;
    }
    *d = 0;
    free(msg);
    return res;
}

// ---- search query encoding -------------------------------------------------

static int is_url_unreserved(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') || c == '-' || c == '.' ||
           c == '_' || c == '~';
}

static int append_percent_encoded(WBuf *b, const char *s) {
    static const char hex[] = "0123456789ABCDEF";
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (is_url_unreserved(*p)) {
            if (wb_c(b, (char)*p) != 0) return -1;
        } else {
            char t[3] = { '%', hex[*p >> 4], hex[*p & 15] };
            if (wb_add(b, t, 3) != 0) return -1;
        }
    }
    return 0;
}

// Expand a search URL template. `{query}` is replaced by the percent-encoded
// query everywhere; a template without the placeholder gets `?q=`/`&q=`.
static int build_search_url(const char *tmpl, const char *query,
                            char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (!tmpl || !*tmpl) {
        if (err) *err = strdup("ERROR: web_search: empty search URL template.");
        return -1;
    }
    WBuf enc = {0};
    if (append_percent_encoded(&enc, query) != 0 || !enc.p) {
        wb_free(&enc);
        if (err) *err = strdup("ERROR: out of memory");
        return -1;
    }
    WBuf b = {0};
    int replaced = 0;
    const char *end = tmpl + strlen(tmpl);
    for (const char *q = tmpl; q < end; ) {
        if (q + 7 <= end && !memcmp(q, "{query}", 7)) {
            if (wb_add(&b, enc.p, enc.n) != 0) goto oom;
            replaced = 1;
            q += 7;
            continue;
        }
        if (wb_c(&b, *q++) != 0) goto oom;
    }
    if (!replaced) {
        char sep = strchr(tmpl, '?') ? '&' : '?';
        if (wb_c(&b, sep) != 0 || wb_add(&b, "q=", 2) != 0 ||
            wb_add(&b, enc.p, enc.n) != 0)
            goto oom;
    }
    wb_free(&enc);
    if (!b.p) {
        if (err) *err = strdup("ERROR: out of memory");
        return -1;
    }
    if (!out) { wb_free(&b); return 0; }
    *out = wb_take(&b);
    return 0;
oom:
    wb_free(&b);
    wb_free(&enc);
    if (err) *err = strdup("ERROR: out of memory");
    return -1;
}

// ---- normalized search results --------------------------------------------

typedef struct {
    char *title;
    char *url;
    char *snippet;
} WebResult;

typedef struct {
    WebResult *v;
    int n, cap;
} WebResults;

static void web_results_free(WebResults *rs) {
    if (!rs) return;
    for (int i = 0; i < rs->n; i++) {
        free(rs->v[i].title);
        free(rs->v[i].url);
        free(rs->v[i].snippet);
    }
    free(rs->v);
    rs->v = NULL;
    rs->n = rs->cap = 0;
}

// Takes ownership of title, url and snippet (freed on error or when the
// internal hard cap is reached).
static int web_results_push(WebResults *rs, char *title, char *url, char *snippet) {
    if (rs->n >= WEB_SEARCH_MAX_RESULTS) {
        free(title); free(url); free(snippet);
        return 0;
    }
    if (rs->n == rs->cap) {
        int nc = rs->cap ? rs->cap * 2 : 8;
        if (nc > WEB_SEARCH_MAX_RESULTS) nc = WEB_SEARCH_MAX_RESULTS;
        WebResult *nv = realloc(rs->v, (size_t)nc * sizeof *nv);
        if (!nv) { free(title); free(url); free(snippet); return -1; }
        rs->v = nv;
        rs->cap = nc;
    }
    if (!title) title = strdup("");
    if (!url) { free(title); free(snippet); return -1; }
    if (!title) { free(url); free(snippet); return -1; }
    rs->v[rs->n].title = title;
    rs->v[rs->n].url = url;
    rs->v[rs->n].snippet = snippet;
    rs->n++;
    return 0;
}

// Collapse whitespace, drop control characters and cap at max_chars UTF-8
// characters. Returns an allocated string or NULL on allocation failure.
static char *normalize_text_cap(const char *s, size_t n, int max_chars) {
    WBuf b = {0};
    int space = 0;
    if (s) {
        for (size_t i = 0; i < n; i++) {
            unsigned char c = (unsigned char)s[i];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
                c == '\v' || c == '\f') {
                if (b.n) space = 1;
                continue;
            }
            if (c < 0x20 || c == 0x7f) continue;
            if (space) {
                if (wb_c(&b, ' ') != 0) { wb_free(&b); return NULL; }
                space = 0;
            }
            if (wb_c(&b, (char)c) != 0) { wb_free(&b); return NULL; }
        }
    }
    if (!b.p) return strdup("");
    size_t cut = utf8_cut(b.p, b.n, max_chars);
    b.p[cut] = 0;
    b.n = cut;
    while (b.n && b.p[b.n - 1] == ' ') b.p[--b.n] = 0;
    return wb_take(&b);
}

// ---- HTML search result extraction ----------------------------------------

static int inline_append_byte(WBuf *b, int *space, unsigned char c) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
        c == '\v' || c == '\f') {
        if (b->n) *space = 1;
        return 0;
    }
    if (c < 0x20 || c == 0x7f) return 0;
    if (*space) {
        if (wb_c(b, ' ') != 0) return -1;
        *space = 0;
    }
    return wb_c(b, (char)c);
}

// Extract visible text from an HTML fragment: strip tags, decode entities,
// collapse whitespace and cap length.
static char *html_inline_text(const char *s, size_t n, int max_chars) {
    WBuf b = {0}, ent = {0};
    const char *p = s, *end = s + n;
    int space = 0;
    while (p < end) {
        unsigned char c = (unsigned char)*p;
        if (c == '<') {
            const char *q = p + 1;
            int quote = 0;
            while (q < end) {
                if (quote) { if (*q == quote) quote = 0; }
                else if (*q == '"' || *q == '\'') quote = *q;
                else if (*q == '>') { q++; break; }
                q++;
            }
            p = q;
            if (b.n) space = 1;
            continue;
        }
        if (c == '&') {
            ent.n = 0;
            if (ent.p) ent.p[0] = 0;
            size_t used = html_entity(p, (size_t)(end - p), &ent);
            if (used > 1) {
                for (size_t i = 0; i < ent.n; i++)
                    if (inline_append_byte(&b, &space, (unsigned char)ent.p[i]) != 0)
                        goto oom;
                p += used;
                continue;
            }
        }
        if (inline_append_byte(&b, &space, c) != 0) goto oom;
        p++;
    }
    wb_free(&ent);
    if (!b.p) return strdup("");
    size_t cut = utf8_cut(b.p, b.n, max_chars);
    b.p[cut] = 0;
    b.n = cut;
    while (b.n && b.p[b.n - 1] == ' ') b.p[--b.n] = 0;
    return wb_take(&b);
oom:
    wb_free(&ent);
    wb_free(&b);
    return NULL;
}

static char *html_decode_attr(const char *s, size_t n) {
    WBuf b = {0}, ent = {0};
    const char *p = s, *end = s + n;
    while (p < end) {
        if (*p == '&') {
            ent.n = 0;
            if (ent.p) ent.p[0] = 0;
            size_t used = html_entity(p, (size_t)(end - p), &ent);
            if (used > 1) {
                if (ent.n && wb_add(&b, ent.p, ent.n) != 0) goto oom;
                p += used;
                continue;
            }
        }
        if (wb_c(&b, *p) != 0) goto oom;
        p++;
    }
    wb_free(&ent);
    if (!b.p) return strdup("");
    return wb_take(&b);
oom:
    wb_free(&ent);
    wb_free(&b);
    return NULL;
}

// Read an attribute value from a start tag (`tag` points at '<', `tag_len`
// spans through '>'). Returns 1 when found (and stores an allocated value in
// *out when out != NULL), 0 when absent. Handles quoted and unquoted values.
static int html_attr(const char *tag, size_t tag_len, const char *name, char **out) {
    if (out) *out = NULL;
    const char *p = tag, *end = tag + tag_len;
    if (p >= end || *p != '<') return 0;
    p++;
    while (p < end && (isalnum((unsigned char)*p) || *p == '-' ||
                       *p == ':' || *p == '_'))
        p++;
    size_t nlen = strlen(name);
    while (p < end) {
        while (p < end && (isspace((unsigned char)*p) || *p == '/')) p++;
        if (p >= end || *p == '>') break;
        const char *ns = p;
        while (p < end && !isspace((unsigned char)*p) &&
               *p != '=' && *p != '>' && *p != '/')
            p++;
        size_t al = (size_t)(p - ns);
        if (al == 0) { p++; continue; }
        while (p < end && isspace((unsigned char)*p)) p++;
        const char *vs = NULL;
        size_t vl = 0;
        if (p < end && *p == '=') {
            p++;
            while (p < end && isspace((unsigned char)*p)) p++;
            if (p < end && (*p == '"' || *p == '\'')) {
                char quote = *p++;
                vs = p;
                while (p < end && *p != quote) p++;
                vl = (size_t)(p - vs);
                if (p < end) p++;
            } else {
                vs = p;
                while (p < end && !isspace((unsigned char)*p) && *p != '>') p++;
                vl = (size_t)(p - vs);
            }
        }
        if (al == nlen && !strncasecmp(ns, name, nlen)) {
            if (!out) return 1;
            *out = vs ? html_decode_attr(vs, vl) : strdup("");
            return 1;
        }
    }
    return 0;
}

static const char *scan_tag_end(const char *p, const char *end) {
    int quote = 0;
    for (const char *q = p + 1; q < end; q++) {
        char c = *q;
        if (quote) { if (c == quote) quote = 0; }
        else if (c == '"' || c == '\'') quote = c;
        else if (c == '>') return q + 1;
    }
    return end;
}

// Find the next result link (<a class="result-link"> or "result__a">) and
// return its raw href, extracted title and positions for snippet pairing.
// Returns 1 on a result, 0 at the end, -1 on allocation failure.
static int html_next_result(const char *from, const char *end,
                            const char **link_start, const char **after_link,
                            char **href_out, char **title_out) {
    if (href_out) *href_out = NULL;
    if (title_out) *title_out = NULL;
    if (link_start) *link_start = NULL;
    if (after_link) *after_link = NULL;
    const char *p = from;
    while (p < end) {
        const char *lt = memchr(p, '<', (size_t)(end - p));
        if (!lt) break;
        if (lt + 2 < end && (lt[1] == 'a' || lt[1] == 'A') &&
            (isspace((unsigned char)lt[2]) || lt[2] == '>' || lt[2] == '/')) {
            const char *tag_end = scan_tag_end(lt, end);
            size_t tlen = (size_t)(tag_end - lt);
            char *cls = NULL;
            if (html_attr(lt, tlen, "class", &cls) == 1 && cls &&
                (ci_contains(cls, strlen(cls), "result-link") ||
                 ci_contains(cls, strlen(cls), "result__a"))) {
                char *href = NULL;
                if (html_attr(lt, tlen, "href", &href) == 1 && href && *href) {
                    const char *q = tag_end;
                    const char *inner_end = end, *after = end;
                    while (q < end) {
                        const char *c = memchr(q, '<', (size_t)(end - q));
                        if (!c) break;
                        if (c + 2 < end && c[1] == '/' &&
                            (c[2] == 'a' || c[2] == 'A')) {
                            const char *af = c + 3;
                            if (af >= end || isspace((unsigned char)*af) || *af == '>') {
                                const char *gt = memchr(af, '>', (size_t)(end - af));
                                inner_end = c;
                                after = gt ? gt + 1 : end;
                                break;
                            }
                        }
                        q = c + 1;
                    }
                    char *title = html_inline_text(tag_end, (size_t)(inner_end - tag_end), 300);
                    if (title) {
                        if (link_start) *link_start = lt;
                        if (after_link) *after_link = after;
                        if (href_out) *href_out = href; else free(href);
                        if (title_out) *title_out = title; else free(title);
                        free(cls);
                        return 1;
                    }
                    free(href);
                    free(cls);
                    return -1;
                }
                free(href);
            }
            free(cls);
            p = tag_end > lt ? tag_end : lt + 1;
            continue;
        }
        p = lt + 1;
    }
    return 0;
}

static const char *html_closing_tag(const char *from, const char *end,
                                    const char *name, size_t nl) {
    const char *p = from;
    while (p < end) {
        const char *lt = memchr(p, '<', (size_t)(end - p));
        if (!lt) break;
        if (lt + 2 + nl <= end && lt[1] == '/' &&
            !strncasecmp(lt + 2, name, nl)) {
            const char *af = lt + 2 + nl;
            if (af >= end || isspace((unsigned char)*af) || *af == '>')
                return lt;
        }
        p = lt + 1;
    }
    return end;
}

static char *find_snippet_in_range(const char *from, const char *end) {
    const char *p = from;
    while (p < end) {
        const char *lt = memchr(p, '<', (size_t)(end - p));
        if (!lt) break;
        if (lt + 2 < end) {
            const char *ns = lt + 1;
            if (*ns != '/') {
                const char *n = ns;
                while (n < end && (isalnum((unsigned char)*n) || *n == '-') &&
                       (size_t)(n - ns) < 12)
                    n++;
                size_t nl = (size_t)(n - ns);
                if (nl > 0 && (n >= end || isspace((unsigned char)*n) ||
                               *n == '>' || *n == '/')) {
                    const char *tag_end = scan_tag_end(lt, end);
                    size_t tlen = (size_t)(tag_end - lt);
                    char *cls = NULL;
                    if (html_attr(lt, tlen, "class", &cls) == 1 && cls &&
                        (ci_contains(cls, strlen(cls), "result-snippet") ||
                         ci_contains(cls, strlen(cls), "result__snippet"))) {
                        char lname[16];
                        if (nl < sizeof lname) {
                            memcpy(lname, ns, nl);
                            lname[nl] = 0;
                            const char *close = html_closing_tag(tag_end, end, lname, nl);
                            char *txt = html_inline_text(tag_end,
                                                         (size_t)(close - tag_end), 500);
                            free(cls);
                            return txt;
                        }
                    }
                    free(cls);
                    p = tag_end > lt ? tag_end : lt + 1;
                    continue;
                }
            }
        }
        p = lt + 1;
    }
    return NULL;
}

static int hex_digit_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static char *percent_decode(const char *s, size_t n) {
    WBuf b = {0};
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '+') {
            if (wb_c(&b, ' ') != 0) goto oom;
        } else if (c == '%' && i + 2 < n &&
                   hex_digit_val(s[i + 1]) >= 0 && hex_digit_val(s[i + 2]) >= 0) {
            unsigned char v = (unsigned char)((hex_digit_val(s[i + 1]) << 4) |
                                              hex_digit_val(s[i + 2]));
            if (v && wb_c(&b, (char)v) != 0) goto oom;
            i += 2;
        } else if (c && wb_c(&b, (char)c) != 0) {
            goto oom;
        }
    }
    return b.p ? wb_take(&b) : strdup("");
oom:
    wb_free(&b);
    return NULL;
}

// DuckDuckGo HTML endpoints wrap result URLs in /l/?uddg=<encoded-url>.
static char *decode_ddg_redirect(const char *href) {
    if (!href || !*href) return NULL;
    const char *path = NULL;
    if (!strncmp(href, "/l/", 3)) {
        path = href;
    } else {
        const char *auth = NULL;
        if (!strncasecmp(href, "http://", 7)) auth = href + 7;
        else if (!strncasecmp(href, "https://", 8)) auth = href + 8;
        else if (href[0] == '/' && href[1] == '/') auth = href + 2;
        if (!auth) return NULL;
        const char *slash = strchr(auth, '/');
        if (!slash) return NULL;
        const char *colon = memchr(auth, ':', (size_t)(slash - auth));
        size_t hn = colon ? (size_t)(colon - auth) : (size_t)(slash - auth);
        static const char dom[] = "duckduckgo.com";
        static const char suf[] = ".duckduckgo.com";
        size_t dl = sizeof dom - 1, sl = sizeof suf - 1;
        int ok = (hn == dl && !strncasecmp(auth, dom, dl)) ||
                 (hn > sl && !strncasecmp(auth + hn - sl, suf, sl));
        if (!ok || strncmp(slash, "/l/", 3) != 0) return NULL;
        path = slash;
    }
    const char *q = strchr(path, '?');
    if (!q) return NULL;
    const char *u = q + 1;
    while (u && *u) {
        if (!strncmp(u, "uddg=", 5))
            return percent_decode(u + 5, strcspn(u + 5, "&#"));
        const char *amp = strchr(u, '&');
        if (!amp) break;
        u = amp + 1;
    }
    return NULL;
}

static char *search_result_url(const char *base, const char *href) {
    if (!href || !*href) return NULL;
    char *dec = decode_ddg_redirect(href);
    const char *src = dec ? dec : href;
    char *abs = web_resolve_redirect(base, src);
    free(dec);
    if (!abs || !*abs) { free(abs); return NULL; }
    WebUrl u;
    char *err = NULL;
    if (web_parse_url(abs, &u, &err) != 0) {
        free(err);
        free(abs);
        return NULL;
    }
    free(err);
    free(abs);
    if (host_is_blocked_syntactic(u.host)) return NULL;
    return strdup(u.url);
}

typedef struct {
    const char *start;
    const char *after;
    char *href;
    char *title;
} RawLink;

static void raw_links_free(RawLink *links, int n) {
    if (!links) return;
    for (int i = 0; i < n; i++) {
        free(links[i].href);
        free(links[i].title);
    }
    free(links);
}

static int html_parse_search(const char *base_url, const char *html, size_t len,
                             int want, WebResults *out, char **err) {
    if (err) *err = NULL;
    const char *end = html + len;
    RawLink *links = calloc(WEB_SEARCH_MAX_RESULTS, sizeof *links);
    if (!links) {
        if (err) *err = strdup("ERROR: out of memory");
        return -1;
    }
    int nlinks = 0;
    const char *p = html;
    while (nlinks < WEB_SEARCH_MAX_RESULTS && out->n < want && p < end) {
        const char *start = NULL, *after = NULL;
        char *href = NULL, *title = NULL;
        int found = html_next_result(p, end, &start, &after, &href, &title);
        if (found < 0) {
            raw_links_free(links, nlinks);
            if (err) *err = strdup("ERROR: out of memory");
            return -1;
        }
        if (!found) break;
        links[nlinks].start = start;
        links[nlinks].after = after;
        links[nlinks].href = href;
        links[nlinks].title = title;
        nlinks++;
        if (after <= p) break;
        p = after;
    }
    for (int i = 0; i < nlinks && out->n < want; i++) {
        char *url = search_result_url(base_url, links[i].href);
        if (!url) continue;
        const char *range_end = (i + 1 < nlinks) ? links[i + 1].start : end;
        char *snippet = find_snippet_in_range(links[i].after, range_end);
        char *title = links[i].title;
        links[i].title = NULL;
        if (!title || !*title) {
            free(title);
            title = strdup(url);
        }
        if (snippet && !*snippet) { free(snippet); snippet = NULL; }
        if (!title) {
            free(url);
            free(snippet);
            raw_links_free(links, nlinks);
            if (err) *err = strdup("ERROR: out of memory");
            return -1;
        }
        if (web_results_push(out, title, url, snippet) != 0) {
            raw_links_free(links, nlinks);
            if (err) *err = strdup("ERROR: out of memory");
            return -1;
        }
    }
    raw_links_free(links, nlinks);
    return 0;
}

// ---- JSON search result extraction ----------------------------------------

static const char *json_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
        p++;
    return p;
}

static int utf8_append_cp(WBuf *b, unsigned cp) {
    if (cp == 0) return 0;
    char tmp[4];
    size_t n = kl_utf8_put(tmp, cp);
    return wb_add(b, tmp, n);
}

// Parse a JSON string at p (which points at '"') into out when non-NULL.
static int json_parse_string(const char *p, const char *end, WBuf *out,
                             const char **next) {
    if (p >= end || *p != '"') return -1;
    p++;
    while (p < end) {
        unsigned char c = (unsigned char)*p++;
        if (c == '"') { *next = p; return 0; }
        if (c < 0x20) return -1;
        if (c != '\\') {
            if (out && wb_c(out, (char)c) != 0) return -1;
            continue;
        }
        if (p >= end) return -1;
        c = (unsigned char)*p++;
        char esc = 0;
        switch (c) {
        case '"': esc = '"'; break;
        case '\\': esc = '\\'; break;
        case '/': esc = '/'; break;
        case 'b': esc = '\b'; break;
        case 'f': esc = '\f'; break;
        case 'n': esc = '\n'; break;
        case 'r': esc = '\r'; break;
        case 't': esc = '\t'; break;
        case 'u': {
            if (p + 4 > end) return -1;
            unsigned cp = 0;
            for (int i = 0; i < 4; i++) {
                int hv = hex_digit_val(p[i]);
                if (hv < 0) return -1;
                cp = (cp << 4) | (unsigned)hv;
            }
            p += 4;
            if (cp >= 0xD800 && cp <= 0xDBFF) {
                if (p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    unsigned lo = 0;
                    int ok = 1;
                    for (int i = 0; i < 4; i++) {
                        int hv = hex_digit_val(p[2 + i]);
                        if (hv < 0) { ok = 0; break; }
                        lo = (lo << 4) | (unsigned)hv;
                    }
                    if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        p += 6;
                    } else {
                        cp = 0xFFFD;
                    }
                } else {
                    cp = 0xFFFD;
                }
            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                cp = 0xFFFD;
            }
            if (out && utf8_append_cp(out, cp) != 0) return -1;
            continue;
        }
        default: return -1;
        }
        if (out && wb_c(out, esc) != 0) return -1;
    }
    return -1;
}

static int json_skip_value(const char *p, const char *end, const char **next,
                           int depth) {
    if (depth > 64) return -1;
    p = json_skip_ws(p, end);
    if (p >= end) return -1;
    if (*p == '"') return json_parse_string(p, end, NULL, next);
    if (*p == '{' || *p == '[') {
        char close = (*p == '{') ? '}' : ']';
        int object = (*p == '{');
        p = json_skip_ws(p + 1, end);
        if (p < end && *p == close) { *next = p + 1; return 0; }
        for (;;) {
            if (object) {
                p = json_skip_ws(p, end);
                if (json_parse_string(p, end, NULL, &p) != 0) return -1;
                p = json_skip_ws(p, end);
                if (p >= end || *p != ':') return -1;
                p++;
            }
            if (json_skip_value(p, end, &p, depth + 1) != 0) return -1;
            p = json_skip_ws(p, end);
            if (p >= end) return -1;
            if (*p == ',') { p++; continue; }
            if (*p == close) { *next = p + 1; return 0; }
            return -1;
        }
    }
    if (*p == 't' && end - p >= 4 && !memcmp(p, "true", 4)) { *next = p + 4; return 0; }
    if (*p == 'f' && end - p >= 5 && !memcmp(p, "false", 5)) { *next = p + 5; return 0; }
    if (*p == 'n' && end - p >= 4 && !memcmp(p, "null", 4)) { *next = p + 4; return 0; }
    if (*p == '-' || (*p >= '0' && *p <= '9')) {
        int digits = 0;
        if (*p == '-') p++;
        while (p < end && *p >= '0' && *p <= '9') { p++; digits++; }
        if (p < end && *p == '.') {
            p++;
            while (p < end && *p >= '0' && *p <= '9') { p++; digits++; }
        }
        if (!digits) return -1;
        if (p < end && (*p == 'e' || *p == 'E')) {
            p++;
            if (p < end && (*p == '+' || *p == '-')) p++;
            int ed = 0;
            while (p < end && *p >= '0' && *p <= '9') { p++; ed++; }
            if (!ed) return -1;
        }
        *next = p;
        return 0;
    }
    return -1;
}

static int json_parse_result_object(const char *p, const char *end,
                                    WebResult *r, const char **next) {
    memset(r, 0, sizeof *r);
    if (p >= end || *p != '{') return -1;
    p = json_skip_ws(p + 1, end);
    if (p < end && *p == '}') { *next = p + 1; return 0; }
    for (;;) {
        p = json_skip_ws(p, end);
        WBuf key = {0};
        if (json_parse_string(p, end, &key, &p) != 0) { wb_free(&key); goto fail; }
        p = json_skip_ws(p, end);
        if (p >= end || *p != ':') { wb_free(&key); goto fail; }
        p = json_skip_ws(p + 1, end);
        if (p >= end) { wb_free(&key); goto fail; }
        const char *k = key.p ? key.p : "";
        int known = !strcmp(k, "title") || !strcmp(k, "url") ||
                    !strcmp(k, "content") || !strcmp(k, "snippet") ||
                    !strcmp(k, "description");
        if (known && *p == '"') {
            WBuf val = {0};
            if (json_parse_string(p, end, &val, &p) != 0) {
                wb_free(&val);
                wb_free(&key);
                goto fail;
            }
            char *s = wb_take(&val);
            if (!strcmp(k, "title")) { free(r->title); r->title = s; }
            else if (!strcmp(k, "url")) { free(r->url); r->url = s; }
            else {
                if (!r->snippet) r->snippet = s;
                else free(s);
            }
        } else {
            if (json_skip_value(p, end, &p, 1) != 0) {
                wb_free(&key);
                goto fail;
            }
        }
        wb_free(&key);
        p = json_skip_ws(p, end);
        if (p >= end) goto fail;
        if (*p == ',') { p++; continue; }
        if (*p == '}') { *next = p + 1; return 0; }
        goto fail;
    }
fail:
    free(r->title); free(r->url); free(r->snippet);
    memset(r, 0, sizeof *r);
    return -1;
}

static int json_parse_results_array(const char *p, const char *end,
                                    WebResults *out, int want,
                                    const char **next) {
    if (p >= end || *p != '[') return -1;
    p = json_skip_ws(p + 1, end);
    if (p < end && *p == ']') { *next = p + 1; return 0; }
    for (;;) {
        p = json_skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == '{') {
            WebResult r;
            if (json_parse_result_object(p, end, &r, &p) != 0) return -1;
            char *raw_url = r.url;
            r.url = NULL;
            char *norm = NULL;
            if (raw_url && *raw_url) {
                WebUrl u;
                char *uerr = NULL;
                if (web_parse_url(raw_url, &u, &uerr) == 0 &&
                    !host_is_blocked_syntactic(u.host))
                    norm = strdup(u.url);
                free(uerr);
            }
            free(raw_url);
            if (norm) {
                char *title = normalize_text_cap(r.title ? r.title : "",
                                                 r.title ? strlen(r.title) : 0, 300);
                char *snippet = NULL;
                if (r.snippet && *r.snippet)
                    snippet = normalize_text_cap(r.snippet, strlen(r.snippet), 500);
                if (!title || !*title) {
                    free(title);
                    title = strdup(norm);
                }
                if (!snippet && r.snippet && *r.snippet) {
                    free(norm); free(title); free(r.title); free(r.snippet);
                    return -1;
                }
                if (!title) {
                    free(norm); free(snippet); free(r.title); free(r.snippet);
                    return -1;
                }
                free(r.title); free(r.snippet);
                if (web_results_push(out, title, norm, snippet) != 0) return -1;
            } else {
                free(r.title); free(r.snippet);
            }
            if (out->n >= want) return 0;
        } else {
            if (json_skip_value(p, end, &p, 1) != 0) return -1;
        }
        p = json_skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == ',') { p++; continue; }
        if (*p == ']') { *next = p + 1; return 0; }
        return -1;
    }
}

static int json_parse_search(const char *body, size_t len, int want,
                             WebResults *out) {
    const char *p = body, *end = body + len;
    p = json_skip_ws(p, end);
    if (p >= end) return -1;
    if (*p == '[') return json_parse_results_array(p, end, out, want, &p);
    if (*p != '{') return -1;
    p = json_skip_ws(p + 1, end);
    if (p < end && *p == '}') return 0;
    for (;;) {
        p = json_skip_ws(p, end);
        WBuf key = {0};
        if (json_parse_string(p, end, &key, &p) != 0) { wb_free(&key); return -1; }
        const char *k = key.p ? key.p : "";
        p = json_skip_ws(p, end);
        if (p >= end || *p != ':') { wb_free(&key); return -1; }
        p = json_skip_ws(p + 1, end);
        if (!strcmp(k, "results") && p < end && *p == '[') {
            int rc = json_parse_results_array(p, end, out, want, &p);
            wb_free(&key);
            return rc;
        }
        if (json_skip_value(p, end, &p, 1) != 0) { wb_free(&key); return -1; }
        wb_free(&key);
        p = json_skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == ',') { p++; continue; }
        if (*p == '}') return 0;
        return -1;
    }
}

// ---- public entry ----------------------------------------------------------

static int render_search_results(const char *query, const WebResults *rs,
                                 int cached, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    WBuf b = {0};
    int bad = 0;
    bad |= (wb_addf(&b, "search: %d %sresult%s for \"%s\"", rs->n,
                    cached ? "cached " : "", rs->n == 1 ? "" : "s",
                    query) != 0);
    for (int i = 0; i < rs->n; i++) {
        bad |= (wb_addf(&b, "\n[%d] %s\n    %s", i + 1, rs->v[i].title,
                        rs->v[i].url) != 0);
        if (rs->v[i].snippet && *rs->v[i].snippet)
            bad |= (wb_addf(&b, "\n    %s", rs->v[i].snippet) != 0);
    }
    if (bad || !b.p) {
        wb_free(&b);
        if (err) *err = strdup("ERROR: out of memory");
        return -1;
    }
    *out = wb_take(&b);
    return 0;
}

// ---- disk page cache and offline search ------------------------------------

typedef struct {
    char *request;
    char *url;
    char *title;
    char *ctype;
    char *text;
    long long fetched;
} WebCacheEntry;

static void web_cache_entry_free(WebCacheEntry *e) {
    if (!e) return;
    free(e->request);
    free(e->url);
    free(e->title);
    free(e->ctype);
    free(e->text);
    memset(e, 0, sizeof *e);
}

static int web_cache_disabled(void) {
    const char *v = getenv("KEPLER_WEB_CACHE");
    if (!v || !*v) return 0;
    return !strcmp(v, "0") || !strcasecmp(v, "false") ||
           !strcasecmp(v, "off") || !strcasecmp(v, "no");
}

// $XDG_CACHE_HOME/kepler/web, falling back to $HOME/.cache/kepler/web.
static char *web_cache_dir(void) {
    if (web_cache_disabled()) return NULL;
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0] == '/') {
        size_t n = strlen(xdg);
        while (n > 1 && xdg[n - 1] == '/') n--;
        return kl_asprintf("%.*s/kepler/web", (int)n, xdg);
    }
    const char *home = getenv("HOME");
    if (!home || home[0] != '/') return NULL;
    size_t n = strlen(home);
    while (n > 1 && home[n - 1] == '/') n--;
    return kl_asprintf("%.*s/.cache/kepler/web", (int)n, home);
}

static int web_cache_mkdir_p(const char *dir) {
    if (!dir || !*dir || strlen(dir) >= PATH_MAX) return -1;
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    struct stat st;
    if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) return -1;
    return 0;
}

static uint64_t web_cache_hash(const char *s) {
    uint64_t h = UINT64_C(14695981039346656037);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)*p;
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static char *web_cache_path(const char *dir, const char *request) {
    return kl_asprintf("%s/%016llx.page", dir,
                       (unsigned long long)web_cache_hash(request));
}

static int cache_next_line(char **pp, const char **line, size_t *len) {
    char *p = *pp;
    if (!p || !*p) return -1;
    char *nl = strchr(p, '\n');
    if (!nl) return -1;
    *line = p;
    *len = (size_t)(nl - p);
    *pp = nl + 1;
    return 0;
}

static int cache_field(const char *line, size_t len, const char *prefix,
                       char **out) {
    size_t pl = strlen(prefix);
    if (len < pl || memcmp(line, prefix, pl) != 0) return -1;
    char *s = kl_strndup(line + pl, len - pl);
    if (!s) return -1;
    *out = s;
    return 0;
}

// Read and validate one cache entry. Regular files only, no symlink follow,
// canonical public http/https URLs only.
static int web_cache_read(const char *path, WebCacheEntry *e) {
    memset(e, 0, sizeof *e);
    struct stat lst;
    if (lstat(path, &lst) != 0 || !S_ISREG(lst.st_mode) ||
        lst.st_size < 0 || lst.st_size > WEB_CACHE_MAX_FILE)
        return -1;
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < 0 || st.st_size > WEB_CACHE_MAX_FILE) {
        close(fd);
        return -1;
    }
    size_t size = (size_t)st.st_size;
    char *buf = malloc(size + 1);
    if (!buf) { close(fd); return -1; }
    size_t got = 0;
    while (got < size) {
        ssize_t r = read(fd, buf + got, size - got);
        if (r > 0) got += (size_t)r;
        else if (r < 0 && errno == EINTR) continue;
        else break;
    }
    close(fd);
    if (got != size || memchr(buf, 0, size)) { free(buf); return -1; }
    buf[size] = 0;

    char *p = buf;
    const char *line = NULL;
    size_t ll = 0;
    char *req = NULL, *url = NULL, *title_raw = NULL, *ct_raw = NULL,
         *fetched_s = NULL;
    char *title = NULL, *ctype = NULL, *text = NULL;
    if (cache_next_line(&p, &line, &ll) != 0 || ll != 18 ||
        memcmp(line, "KEPLER-WEB-CACHE-1", 18) != 0) goto fail;
    if (cache_next_line(&p, &line, &ll) != 0 ||
        cache_field(line, ll, "request: ", &req) != 0) goto fail;
    if (cache_next_line(&p, &line, &ll) != 0 ||
        cache_field(line, ll, "url: ", &url) != 0) goto fail;
    if (cache_next_line(&p, &line, &ll) != 0 ||
        cache_field(line, ll, "title: ", &title_raw) != 0) goto fail;
    if (cache_next_line(&p, &line, &ll) != 0 ||
        cache_field(line, ll, "content-type: ", &ct_raw) != 0) goto fail;
    if (cache_next_line(&p, &line, &ll) != 0 ||
        cache_field(line, ll, "fetched: ", &fetched_s) != 0) goto fail;
    if (cache_next_line(&p, &line, &ll) != 0 || ll != 3 ||
        memcmp(line, "---", 3) != 0) goto fail;

    char *endp = NULL;
    errno = 0;
    long long fetched = strtoll(fetched_s, &endp, 10);
    if (errno || !endp || *endp || fetched < 0) goto fail;
    title = normalize_text_cap(title_raw, strlen(title_raw), 300);
    if (!title) goto fail;
    char ctbuf[128];
    web_ctype_base(ct_raw, ctbuf, sizeof ctbuf);
    if (!ctbuf[0]) goto fail;
    for (char *q = ctbuf; *q; q++)
        if ((unsigned char)*q < 0x20 || *q == 0x7f) *q = ' ';
    ctype = strdup(ctbuf);
    if (!ctype) goto fail;

    WebUrl u;
    char *uerr = NULL;
    if (web_parse_url(req, &u, &uerr) != 0 || strcmp(u.url, req) != 0 ||
        host_is_blocked_syntactic(u.host)) {
        free(uerr);
        goto fail;
    }
    free(uerr);
    uerr = NULL;
    if (web_parse_url(url, &u, &uerr) != 0 || strcmp(u.url, url) != 0 ||
        host_is_blocked_syntactic(u.host)) {
        free(uerr);
        goto fail;
    }
    free(uerr);
    text = strdup(p);
    if (!text) goto fail;

    e->request = req; req = NULL;
    e->url = url; url = NULL;
    e->title = title; title = NULL;
    e->ctype = ctype; ctype = NULL;
    e->fetched = fetched;
    e->text = text; text = NULL;
    free(title_raw); free(ct_raw); free(fetched_s); free(buf);
    return 0;
fail:
    free(req); free(url); free(title_raw); free(ct_raw); free(fetched_s);
    free(title); free(ctype); free(text); free(buf);
    return -1;
}

typedef struct {
    char name[256];
    time_t sec;
    long nsec;
    off_t size;
} CacheFile;

static int cache_file_cmp(const void *a, const void *b) {
    const CacheFile *x = a, *y = b;
    if (x->sec != y->sec) return x->sec < y->sec ? -1 : 1;
    if (x->nsec != y->nsec) return x->nsec < y->nsec ? -1 : 1;
    return strcmp(x->name, y->name);
}

static void web_cache_prune(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return;
    CacheFile *files = NULL;
    int n = 0, cap = 0;
    long long total = 0;
    struct dirent *de;
    while ((de = readdir(d))) {
        size_t nl = strlen(de->d_name);
        if (nl <= 5 || strcmp(de->d_name + nl - 5, ".page") != 0) continue;
        if (n >= 4096) break;
        char path[PATH_MAX];
        if (snprintf(path, sizeof path, "%s/%s", dir, de->d_name) >=
            (int)sizeof path)
            continue;
        struct stat st;
        if (lstat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (n == cap) {
            int nc = cap ? cap * 2 : 64;
            CacheFile *nf = realloc(files, (size_t)nc * sizeof *nf);
            if (!nf) break;
            files = nf;
            cap = nc;
        }
        CacheFile *cf = &files[n++];
        snprintf(cf->name, sizeof cf->name, "%s", de->d_name);
        cf->sec = st.st_mtim.tv_sec;
        cf->nsec = st.st_mtim.tv_nsec;
        cf->size = st.st_size;
        total += (long long)st.st_size;
    }
    closedir(d);
    if (n > WEB_CACHE_MAX_ENTRIES || total > WEB_CACHE_MAX_BYTES) {
        qsort(files, (size_t)n, sizeof *files, cache_file_cmp);
        int extra = n > WEB_CACHE_MAX_ENTRIES ? n - WEB_CACHE_MAX_ENTRIES : 0;
        for (int i = 0; i < n && (i < extra || total > WEB_CACHE_MAX_BYTES); i++) {
            char path[PATH_MAX];
            if (snprintf(path, sizeof path, "%s/%s", dir, files[i].name) >=
                (int)sizeof path)
                continue;
            struct stat st;
            if (lstat(path, &st) == 0 && S_ISREG(st.st_mode) &&
                unlink(path) == 0)
                total -= (long long)st.st_size;
        }
    }
    free(files);
}

// Best-effort atomic cache write; file is 0600, directory 0700.
static void web_cache_store(const char *request, const char *url,
                            const char *title, const char *ctype,
                            const char *text) {
    if (!request || !*request || !url || !*url || !text) return;
    if (web_cache_disabled()) return;
    char *dir = web_cache_dir();
    if (!dir) return;
    if (web_cache_mkdir_p(dir) != 0) { free(dir); return; }

    char *norm_title = normalize_text_cap(title ? title : "",
                                          title ? strlen(title) : 0, 300);
    if (!norm_title) { free(dir); return; }
    char ctbuf[128];
    web_ctype_base(ctype ? ctype : "", ctbuf, sizeof ctbuf);
    if (!ctbuf[0]) snprintf(ctbuf, sizeof ctbuf, "text/plain");
    for (char *q = ctbuf; *q; q++)
        if ((unsigned char)*q < 0x20 || *q == 0x7f) *q = ' ';
    WBuf b = {0};
    int bad = 0;
    bad |= (wb_addf(&b, "KEPLER-WEB-CACHE-1\nrequest: %s\nurl: %s\n"
                        "title: %s\ncontent-type: %s\nfetched: %lld\n---\n",
                    request, url, norm_title, ctbuf,
                    (long long)time(NULL)) != 0);
    if (!bad) bad |= (wb_s(&b, text) != 0);
    free(norm_title);
    if (bad || !b.p || b.n > WEB_CACHE_MAX_FILE) {
        wb_free(&b);
        free(dir);
        return;
    }
    char *path = web_cache_path(dir, request);
    char tmpl[PATH_MAX];
    if (path && snprintf(tmpl, sizeof tmpl, "%s/.tmp-XXXXXX", dir) <
                    (int)sizeof tmpl) {
        int fd = mkstemp(tmpl);
        if (fd >= 0) {
            fchmod(fd, 0600);
            size_t off = 0;
            int wr_ok = 1;
            while (off < b.n) {
                ssize_t w = write(fd, b.p + off, b.n - off);
                if (w > 0) off += (size_t)w;
                else if (w < 0 && errno == EINTR) continue;
                else { wr_ok = 0; break; }
            }
            if (close(fd) != 0) wr_ok = 0;
            if (wr_ok && rename(tmpl, path) == 0) {
                web_cache_prune(dir);
            } else {
                unlink(tmpl);
            }
        }
    }
    free(path);
    wb_free(&b);
    free(dir);
}

// Returns 0 on hit, -1 on miss, -2 when disabled, -3 when no cache location.
static int web_cache_lookup(const char *canon_request, WebCacheEntry *e) {
    memset(e, 0, sizeof *e);
    if (web_cache_disabled()) return -2;
    char *dir = web_cache_dir();
    if (!dir) return -3;
    char *path = web_cache_path(dir, canon_request);
    free(dir);
    if (!path) return -1;
    int rc = web_cache_read(path, e);
    free(path);
    if (rc != 0) return -1;
    if (strcmp(e->request, canon_request) != 0) {
        web_cache_entry_free(e);
        return -1;
    }
    return 0;
}

static char *web_cache_note(long long fetched) {
    time_t t = (time_t)fetched;
    struct tm tmv;
    char buf[64] = "";
    if (gmtime_r(&t, &tmv))
        strftime(buf, sizeof buf, "%Y-%m-%d %H:%M:%S UTC", &tmv);
    if (buf[0]) return kl_asprintf("hit (fetched %s)", buf);
    return kl_asprintf("hit (fetched epoch %lld)", fetched);
}

// Lowercase ASCII and Cyrillic (same folding as agent_search.c) so offline
// cache matches ignore case in both languages.
static char *cache_fold_dup(const char *s) {
    size_t n = strlen(s);
    char *out = malloc(n + 1);
    if (!out) return NULL;
    const unsigned char *p = (const unsigned char *)s;
    size_t o = 0;
    while (*p) {
        unsigned char c = *p;
        if (c < 0x80) {
            out[o++] = (char)tolower(c);
            p++;
            continue;
        }
        if (c == 0xd0 && p[1] >= 0x80 && p[1] <= 0xbf) {
            unsigned cp = 0x400u + (unsigned)(p[1] - 0x80);
            if (cp == 0x401u) cp = 0x451u;
            else if (cp >= 0x410u && cp <= 0x42fu) cp += 0x20;
            else if (cp >= 0x400u && cp <= 0x40fu) cp += 0x50;
            if (cp >= 0x80u) {
                out[o++] = (char)(0xc0u | (cp >> 6));
                out[o++] = (char)(0x80u | (cp & 0x3fu));
            } else {
                out[o++] = (char)cp;
            }
            p += 2;
            continue;
        }
        out[o++] = (char)c;
        p++;
    }
    out[o] = 0;
    return out;
}

static void cache_needles_free(char **needles, int n) {
    if (!needles) return;
    for (int i = 0; i < n; i++) free(needles[i]);
    free(needles);
}

static int cache_split_query(const char *query, char ***out, int *out_n) {
    *out = NULL;
    *out_n = 0;
    char **needles = NULL;
    int n = 0, cap = 0;
    const char *p = query;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *s = p;
        while (*p && *p != ' ') p++;
        size_t len = (size_t)(p - s);
        if (n >= WEB_CACHE_MAX_TERMS) {
            cache_needles_free(needles, n);
            return -2;
        }
        char *tok = kl_strndup(s, len);
        if (!tok) { cache_needles_free(needles, n); return -1; }
        char *fold = cache_fold_dup(tok);
        free(tok);
        if (!fold) { cache_needles_free(needles, n); return -1; }
        if (n == cap) {
            int nc = cap ? cap * 2 : 8;
            char **nn = realloc(needles, (size_t)nc * sizeof *nn);
            if (!nn) { free(fold); cache_needles_free(needles, n); return -1; }
            needles = nn;
            cap = nc;
        }
        needles[n++] = fold;
    }
    if (n == 0) { free(needles); return -1; }
    *out = needles;
    *out_n = n;
    return 0;
}

static char *cache_make_snippet(const char *text, const char *folded,
                                char **needles, int n) {
    if (!text || !*text) return strdup("");
    size_t len = strlen(text);
    size_t pos = 0;
    int found = 0;
    for (int i = 0; i < n; i++) {
        const char *hit = strstr(folded, needles[i]);
        if (hit) {
            pos = (size_t)(hit - folded);
            found = 1;
            break;
        }
    }
    size_t start = found && pos > 100 ? pos - 100 : 0;
    while (start > 0 && ((unsigned char)text[start] & 0xC0) == 0x80) start--;
    size_t end = pos + 280;
    if (!found || end > len) end = len;
    if (end > start && end < len)
        while (end > start && ((unsigned char)text[end] & 0xC0) == 0x80) end--;
    char *clean = normalize_text_cap(text + start, end - start, 240);
    if (!clean) return NULL;
    if (!*clean) {
        free(clean);
        clean = normalize_text_cap(text, len, 200);
        if (!clean) return NULL;
    }
    char *res = kl_asprintf("%s%s%s", start > 0 ? "... " : "", clean,
                            end < len ? " ..." : "");
    free(clean);
    return res;
}

typedef struct {
    char *title;
    char *url;
    char *snippet;
    int score;
    long long fetched;
} CacheHit;

static int cache_hit_cmp(const void *a, const void *b) {
    const CacheHit *x = a, *y = b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    if (x->fetched != y->fetched) return x->fetched > y->fetched ? -1 : 1;
    return strcmp(x->url, y->url);
}

static int web_cache_search(const char *query, int limit, char **out) {
    if (out) *out = NULL;
    if (!out) return -1;
    char **needles = NULL;
    int ntok = 0;
    int sr = cache_split_query(query, &needles, &ntok);
    if (sr == -2) {
        *out = kl_asprintf("ERROR: web_search: query has too many terms for "
                           "offline cache search (max %d).",
                           WEB_CACHE_MAX_TERMS);
        return -1;
    }
    if (sr != 0) {
        *out = strdup("ERROR: out of memory");
        return -1;
    }
    if (web_cache_disabled()) {
        cache_needles_free(needles, ntok);
        *out = strdup("ERROR: web_search: offline cache is disabled.");
        return -1;
    }
    char *dir = web_cache_dir();
    if (!dir) {
        cache_needles_free(needles, ntok);
        *out = strdup("ERROR: web_search: cannot locate cache directory "
                      "(set HOME or XDG_CACHE_HOME).");
        return -1;
    }
    DIR *d = opendir(dir);
    if (!d) {
        int e = errno;
        free(dir);
        cache_needles_free(needles, ntok);
        WebResults empty = {0};
        if (e == ENOENT) {
            char *err = NULL;
            int rc = render_search_results(query, &empty, 1, out, &err);
            if (rc != 0) *out = err ? err : strdup("ERROR: out of memory");
            return rc;
        }
        *out = kl_asprintf("ERROR: web_search: cannot read cache directory: %s",
                           strerror(e));
        return -1;
    }

    CacheHit *hits = NULL;
    int nh = 0, cap = 0, oom = 0;
    struct dirent *de;
    while ((de = readdir(d))) {
        size_t nl = strlen(de->d_name);
        if (nl <= 5 || strcmp(de->d_name + nl - 5, ".page") != 0) continue;
        char path[PATH_MAX];
        if (snprintf(path, sizeof path, "%s/%s", dir, de->d_name) >=
            (int)sizeof path)
            continue;
        WebCacheEntry e;
        if (web_cache_read(path, &e) != 0) continue;
        char *ft = cache_fold_dup(e.title ? e.title : "");
        char *fu = cache_fold_dup(e.url ? e.url : "");
        char *fx = cache_fold_dup(e.text ? e.text : "");
        if (!ft || !fu || !fx) {
            oom = 1;
        } else {
            int all = 1, score = 0;
            for (int i = 0; i < ntok; i++) {
                int m = 0;
                if (strstr(ft, needles[i])) { score += 10; m = 1; }
                if (strstr(fu, needles[i])) { score += 5; m = 1; }
                if (strstr(fx, needles[i])) { score += 1; m = 1; }
                if (!m) { all = 0; break; }
            }
            if (all) {
                char *snippet = cache_make_snippet(e.text ? e.text : "",
                                                   fx, needles, ntok);
                if (!snippet) {
                    oom = 1;
                } else {
                    if (nh == cap) {
                        int nc = cap ? cap * 2 : 16;
                        CacheHit *nhi = realloc(hits, (size_t)nc * sizeof *nhi);
                        if (!nhi) {
                            free(snippet);
                            oom = 1;
                        } else {
                            hits = nhi;
                            cap = nc;
                        }
                    }
                    if (!oom) {
                        CacheHit *h = &hits[nh++];
                        h->title = e.title; e.title = NULL;
                        h->url = e.url; e.url = NULL;
                        h->snippet = snippet;
                        h->score = score;
                        h->fetched = e.fetched;
                    }
                }
            }
        }
        free(ft);
        free(fu);
        free(fx);
        web_cache_entry_free(&e);
        if (oom) break;
    }
    closedir(d);
    free(dir);
    cache_needles_free(needles, ntok);

    if (oom) {
        for (int i = 0; i < nh; i++) {
            free(hits[i].title);
            free(hits[i].url);
            free(hits[i].snippet);
        }
        free(hits);
        *out = strdup("ERROR: out of memory");
        return -1;
    }
    if (nh > 1) qsort(hits, (size_t)nh, sizeof *hits, cache_hit_cmp);
    WebResults rs = {0};
    int want = limit < nh ? limit : nh;
    for (int i = 0; i < want; i++) {
        char *t = hits[i].title; hits[i].title = NULL;
        char *u = hits[i].url; hits[i].url = NULL;
        char *s = hits[i].snippet; hits[i].snippet = NULL;
        if (web_results_push(&rs, t, u, s) != 0) {
            oom = 1;
            break;
        }
    }
    for (int i = 0; i < nh; i++) {
        free(hits[i].title);
        free(hits[i].url);
        free(hits[i].snippet);
    }
    free(hits);
    if (oom) {
        web_results_free(&rs);
        *out = strdup("ERROR: out of memory");
        return -1;
    }
    char *err = NULL;
    int rc = render_search_results(query, &rs, 1, out, &err);
    if (rc != 0) *out = err ? err : strdup("ERROR: out of memory");
    web_results_free(&rs);
    return rc;
}

int agent_web_fetch(const char *raw_url, int max_chars, int offline,
                    char **out) {
    if (out) *out = NULL;
    if (!out) return -1;
    if (!raw_url || !*raw_url) {
        *out = strdup("ERROR: fetch_url needs a non-empty \"url\".");
        return -1;
    }
    if (max_chars <= 0) max_chars = WEB_DEFAULT_CHARS;
    if (max_chars > WEB_MAX_CHARS) max_chars = WEB_MAX_CHARS;

    if (offline) {
        WebUrl u;
        char *perr = NULL;
        if (web_parse_url(raw_url, &u, &perr) != 0) {
            *out = perr ? perr : strdup("ERROR: fetch_url: invalid URL.");
            return -1;
        }
        free(perr);
        WebCacheEntry e;
        int lr = web_cache_lookup(u.url, &e);
        if (lr == -2) {
            *out = strdup("ERROR: fetch_url: offline cache is disabled.");
            return -1;
        }
        if (lr == -3) {
            *out = strdup("ERROR: fetch_url: cannot locate cache directory "
                          "(set HOME or XDG_CACHE_HOME).");
            return -1;
        }
        if (lr != 0) {
            *out = kl_asprintf("ERROR: fetch_url: no cached copy of %s (offline).",
                               u.url);
            return -1;
        }
        char *note = web_cache_note(e.fetched);
        char *err = NULL;
        int is_html = !strcmp(e.ctype, "text/html") ||
                      !strcmp(e.ctype, "application/xhtml+xml");
        int rc = format_page(e.url, e.title, e.ctype, is_html, e.text,
                             max_chars, note, out, &err);
        free(note);
        web_cache_entry_free(&e);
        if (rc != 0) {
            *out = err ? err : strdup("ERROR: fetch_url failed.");
            return -1;
        }
        return 0;
    }

    WebResponse r;
    char *err = NULL;
    if (fetch_response(raw_url, &r, &err) != 0) {
        *out = err ? err : strdup("ERROR: fetch_url failed.");
        return -1;
    }
    WebExtract doc;
    char *xerr = NULL;
    if (extract_response(r.ctype, r.body ? r.body : "", r.blen, &doc,
                         &xerr) != 0) {
        web_response_free(&r);
        *out = xerr ? xerr : strdup("ERROR: fetch_url failed.");
        return -1;
    }
    char *req = NULL;
    agent_web_canonical_url(raw_url, &req);
    char *render_err = NULL;
    int rc = format_page(r.url, doc.title, doc.ctype, doc.is_html, doc.text,
                         max_chars, NULL, out, &render_err);
    if (rc == 0 && req)
        web_cache_store(req, r.url, doc.title, doc.ctype, doc.text);
    if (rc != 0)
        *out = render_err ? render_err : strdup("ERROR: fetch_url failed.");
    free(req);
    web_extract_free(&doc);
    web_response_free(&r);
    return rc;
}

int agent_web_search(const char *raw_query, int limit, int offline,
                     char **out) {
    if (out) *out = NULL;
    if (!out) return -1;
    if (limit <= 0) limit = WEB_SEARCH_DEFAULT_LIMIT;
    if (limit > WEB_SEARCH_MAX_LIMIT) limit = WEB_SEARCH_MAX_LIMIT;

    char *query = NULL, *qerr = NULL;
    if (canonical_query_ex(raw_query, &query, &qerr) != 0) {
        *out = qerr ? qerr : strdup("ERROR: web_search: invalid query.");
        return -1;
    }
    if (offline) {
        int rc = web_cache_search(query, limit, out);
        free(query);
        return rc;
    }
    const char *tmpl = getenv("KEPLER_WEB_SEARCH_URL");
    if (!tmpl || !*tmpl) tmpl = WEB_SEARCH_DEFAULT_URL;
    char *url = NULL, *err = NULL;
    if (build_search_url(tmpl, query, &url, &err) != 0) {
        free(query);
        *out = err ? err : strdup("ERROR: web_search failed.");
        return -1;
    }
    WebResponse r;
    if (fetch_response(url, &r, &err) != 0) {
        free(url);
        free(query);
        *out = relabel_fetch_error(err, "web_search");
        if (!*out) *out = strdup("ERROR: web_search failed.");
        return -1;
    }
    free(url);
    if (r.blen && memchr(r.body, 0, r.blen)) {
        web_response_free(&r);
        free(query);
        *out = strdup("ERROR: web_search: response looks binary (NUL byte).");
        return -1;
    }
    char ct[128];
    web_ctype_base(r.ctype, ct, sizeof ct);
    int is_json = strstr(ct, "json") != NULL;
    if (ct[0] && !is_json &&
        strcmp(ct, "text/html") && strcmp(ct, "application/xhtml+xml") &&
        strncmp(ct, "text/", 5)) {
        web_response_free(&r);
        *out = kl_asprintf("ERROR: web_search: unsupported content type \"%s\" "
                           "(only HTML and JSON search pages are supported).", ct);
        free(query);
        return -1;
    }
    if (!is_json && r.blen) {
        const char *s = r.body;
        size_t n = r.blen;
        while (n && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r')) {
            s++;
            n--;
        }
        if (n && (*s == '{' || *s == '[')) is_json = 1;
    }

    WebResults rs = {0};
    char *perr = NULL;
    int prc;
    if (is_json) {
        prc = json_parse_search(r.body ? r.body : "", r.blen, limit, &rs);
        if (prc != 0) perr = strdup("ERROR: web_search: malformed JSON search response.");
    } else {
        prc = html_parse_search(r.url, r.body ? r.body : "", r.blen,
                                limit, &rs, &perr);
    }
    web_response_free(&r);
    if (prc != 0) {
        web_results_free(&rs);
        free(query);
        *out = perr ? perr : strdup("ERROR: web_search: cannot parse search results.");
        return -1;
    }
    free(perr);
    err = NULL;
    int rc = render_search_results(query, &rs, 0, out, &err);
    if (rc != 0)
        *out = err ? err : strdup("ERROR: web_search: cannot format results.");
    web_results_free(&rs);
    free(query);
    return rc;
}
