// agent_browser.c — native Chrome DevTools Protocol reader for read_page.
//
// Talks to a loopback browser debugging endpoint (KEPLER_CDP_URL, default
// http://127.0.0.1:9222): GET /json/list to enumerate page tabs, then a
// minimal RFC 6455 WebSocket client (SHA-1 accept check, masked frames) to
// run one Runtime.evaluate that extracts title, visible text and http(s)
// links. No shell, no external helper and no remote endpoints: both the HTTP
// endpoint and every webSocketDebuggerUrl must be loopback and the websocket
// must stay on the configured debug port under /devtools/.
#include "agent_tools_internal.h"
#include "clocksub.h"
#include "kl_json.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <unistd.h>

#define CDP_DEFAULT_URL          "http://127.0.0.1:9222"
#define CDP_TIMEOUT_MS           8000
#define CDP_MAX_HEADER           65536
#define CDP_MAX_LIST_BODY        (1024 * 1024)
#define CDP_MAX_WS_MESSAGE       (4 * 1024 * 1024)
#define CDP_MAX_TABS             64
#define CDP_MAX_WS_PATH          512
#define CDP_DEFAULT_CHARS        8000
#define CDP_MAX_CHARS            48000
#define CDP_DEFAULT_LINKS        20
#define CDP_MAX_LINKS            100
#define CDP_WS_GUID              "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

static int set_err(char **err, const char *fmt, ...) {
    if (err) {
        va_list ap;
        va_start(ap, fmt);
        char *msg = kl_vasprintf(fmt, ap);
        va_end(ap);
        *err = msg ? msg : strdup("ERROR: read_page: out of memory");
    }
    return -1;
}

static int random_bytes(unsigned char *out, size_t n) {
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return -1;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, out + got, n - got);
        if (r > 0) { got += (size_t)r; continue; }
        if (r < 0 && errno == EINTR) continue;
        close(fd);
        return -1;
    }
    close(fd);
    return 0;
}

static size_t b64_encode(const unsigned char *in, size_t n, char *out) {
    static const char tbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t o = 0;
    for (size_t i = 0; i < n; i += 3) {
        unsigned v = (unsigned)in[i] << 16;
        if (i + 1 < n) v |= (unsigned)in[i + 1] << 8;
        if (i + 2 < n) v |= (unsigned)in[i + 2];
        out[o++] = tbl[(v >> 18) & 63];
        out[o++] = tbl[(v >> 12) & 63];
        out[o++] = (i + 1 < n) ? tbl[(v >> 6) & 63] : '=';
        out[o++] = (i + 2 < n) ? tbl[v & 63] : '=';
    }
    out[o] = 0;
    return o;
}

// ---- SHA-1 (for Sec-WebSocket-Accept) --------------------------------------

typedef struct {
    uint32_t h[5];
    uint64_t len;
    unsigned char block[64];
    size_t used;
} Sha1;

static uint32_t rol32(uint32_t v, int n) {
    return (v << n) | (v >> (32 - n));
}

static void sha1_block(Sha1 *s, const unsigned char *p) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
               ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
    for (int i = 16; i < 80; i++)
        w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3], e = s->h[4];
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
        else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1u; }
        else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
        else { f = b ^ c ^ d; k = 0xCA62C1D6u; }
        uint32_t t = rol32(a, 5) + f + e + k + w[i];
        e = d; d = c; c = rol32(b, 30); b = a; a = t;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d; s->h[4] += e;
}

static void sha1_init(Sha1 *s) {
    s->h[0] = 0x67452301u;
    s->h[1] = 0xEFCDAB89u;
    s->h[2] = 0x98BADCFEu;
    s->h[3] = 0x10325476u;
    s->h[4] = 0xC3D2E1F0u;
    s->len = 0;
    s->used = 0;
}

static void sha1_update(Sha1 *s, const void *data, size_t n) {
    const unsigned char *p = data;
    s->len += n;
    while (n) {
        size_t take = 64 - s->used;
        if (take > n) take = n;
        memcpy(s->block + s->used, p, take);
        s->used += take;
        p += take;
        n -= take;
        if (s->used == 64) {
            sha1_block(s, s->block);
            s->used = 0;
        }
    }
}

static void sha1_final(Sha1 *s, unsigned char out[20]) {
    uint64_t bits = s->len * 8;
    unsigned char pad = 0x80;
    sha1_update(s, &pad, 1);
    unsigned char zero = 0;
    while (s->used != 56) sha1_update(s, &zero, 1);
    unsigned char lenbuf[8];
    for (int i = 0; i < 8; i++)
        lenbuf[i] = (unsigned char)(bits >> ((7 - i) * 8));
    sha1_update(s, lenbuf, 8);
    for (int i = 0; i < 5; i++) {
        out[i * 4] = (unsigned char)(s->h[i] >> 24);
        out[i * 4 + 1] = (unsigned char)(s->h[i] >> 16);
        out[i * 4 + 2] = (unsigned char)(s->h[i] >> 8);
        out[i * 4 + 3] = (unsigned char)s->h[i];
    }
}

// ---- endpoint parsing ------------------------------------------------------

typedef struct {
    char host[64];
    char port[8];
    char base[256];
} CdpEndpoint;

// Parse a host[:port] restricted to loopback names/literals.
static int parse_loopback_hostport(const char *s, size_t n, int default_port,
                                   char *host, size_t hcap, char *port,
                                   size_t pcap) {
    if (n == 0 || n >= 200) return -1;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c <= 0x20 || c == 0x7f) return -1;
    }
    char tmp[256];
    memcpy(tmp, s, n);
    tmp[n] = 0;
    const char *hp;
    const char *portp = NULL;
    if (tmp[0] == '[') {
        char *close = strchr(tmp, ']');
        if (!close) return -1;
        *close = 0;
        hp = tmp + 1;
        if (strcmp(hp, "::1") != 0) return -1;
        if (close[1] == ':') {
            portp = close + 2;
            if (!*portp) return -1;
        } else if (close[1] != 0) {
            return -1;
        }
    } else {
        char *colon = strchr(tmp, ':');
        if (colon) {
            if (strchr(colon + 1, ':')) return -1;
            *colon = 0;
            portp = colon + 1;
            if (!*portp) return -1;
        }
        hp = tmp;
        if (strcmp(hp, "127.0.0.1") != 0 && strcasecmp(hp, "localhost") != 0)
            return -1;
    }
    int pnum = default_port;
    if (portp) {
        if (strlen(portp) > 5) return -1;
        for (const char *p = portp; *p; p++)
            if (!isdigit((unsigned char)*p)) return -1;
        long v = strtol(portp, NULL, 10);
        if (v < 1 || v > 65535) return -1;
        pnum = (int)v;
    }
    if (pnum < 1 || pnum > 65535) return -1;
    if (strlen(hp) + 1 > hcap) return -1;
    snprintf(host, hcap, "%s", hp);
    if (snprintf(port, pcap, "%d", pnum) >= (int)pcap) return -1;
    return 0;
}

static int parse_cdp_base(const char *in, CdpEndpoint *ep, char **err) {
    if (!in || !*in) in = CDP_DEFAULT_URL;
    size_t len = strlen(in);
    if (len > 240) goto bad;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)in[i];
        if (c < 0x20 || c == 0x7f || c == ' ' || c == '\\' || c == '@' ||
            c == '?' || c == '#')
            goto bad;
    }
    if (strncasecmp(in, "http://", 7) != 0) goto bad;
    const char *rest = in + 7;
    const char *slash = strchr(rest, '/');
    size_t hp_len;
    if (slash) {
        if (strcmp(slash, "/") != 0) goto bad;
        hp_len = (size_t)(slash - rest);
    } else {
        hp_len = strlen(rest);
    }
    if (parse_loopback_hostport(rest, hp_len, 9222, ep->host, sizeof ep->host,
                                ep->port, sizeof ep->port) != 0)
        goto bad;
    snprintf(ep->base, sizeof ep->base, "%s", in);
    return 0;
bad:
    return set_err(err, "ERROR: read_page: invalid KEPLER_CDP_URL (must be "
                        "http://127.0.0.1:<port>, http://localhost:<port> or "
                        "http://[::1]:<port>)");
}

typedef struct {
    char host[64];
    char port[8];
    char path[CDP_MAX_WS_PATH];
} CdpWsUrl;

static int parse_ws_url(const char *in, const CdpEndpoint *ep, CdpWsUrl *ws,
                        char **err) {
    if (!in || !*in)
        return set_err(err, "ERROR: read_page: tab has no webSocketDebuggerUrl "
                            "(is another debugger attached?)");
    size_t len = strlen(in);
    if (len > 800) goto bad;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)in[i];
        if (c <= 0x20 || c == 0x7f || c == '\\' || c == '@' || c == '?' ||
            c == '#')
            goto bad;
    }
    if (strncasecmp(in, "ws://", 5) != 0) goto bad;
    const char *rest = in + 5;
    const char *slash = strchr(rest, '/');
    if (!slash) goto bad;
    size_t hp_len = (size_t)(slash - rest);
    if (parse_loopback_hostport(rest, hp_len, 80, ws->host, sizeof ws->host,
                                ws->port, sizeof ws->port) != 0)
        return set_err(err, "ERROR: read_page: refusing non-loopback CDP "
                            "websocket URL");
    if (strcmp(ws->port, ep->port) != 0)
        return set_err(err, "ERROR: read_page: refusing CDP websocket on a "
                            "different port");
    if (strncmp(slash, "/devtools/", 10) != 0 ||
        strlen(slash) >= sizeof ws->path)
        goto bad;
    snprintf(ws->path, sizeof ws->path, "%s", slash);
    return 0;
bad:
    return set_err(err, "ERROR: read_page: invalid CDP websocket URL");
}

static void host_header(const char *host, const char *port, char *out,
                        size_t cap) {
    if (strchr(host, ':'))
        snprintf(out, cap, "[%s]:%s", host, port);
    else
        snprintf(out, cap, "%s:%s", host, port);
}

// ---- sockets ---------------------------------------------------------------

typedef struct {
    int fd;
    long long deadline;
    unsigned char buf[8192];
    size_t pos, n;
    int eof;
} Sock;

static void sock_init(Sock *s, int fd, long long deadline) {
    memset(s, 0, sizeof *s);
    s->fd = fd;
    s->deadline = deadline;
}

static int sock_fill(Sock *s) {
    if (s->pos < s->n) return 0;
    if (s->eof) return -1;
    s->pos = s->n = 0;
    for (;;) {
        long long left = s->deadline - kllm_mono_ms();
        if (left <= 0) return -1;
        struct pollfd p = { s->fd, POLLIN, 0 };
        int pr = poll(&p, 1, left > 250 ? 250 : (int)left);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) continue;
        if (p.revents & (POLLIN | POLLHUP | POLLERR)) {
            ssize_t r = read(s->fd, s->buf, sizeof s->buf);
            if (r > 0) {
                s->n = (size_t)r;
                s->pos = 0;
                return 0;
            }
            if (r == 0) {
                s->eof = 1;
                return -1;
            }
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            return -1;
        }
        return -1;
    }
}

static int sock_read_n(Sock *s, void *out, size_t n) {
    unsigned char *o = out;
    while (n) {
        if (s->pos >= s->n && sock_fill(s)) return -1;
        size_t take = s->n - s->pos;
        if (take > n) take = n;
        memcpy(o, s->buf + s->pos, take);
        s->pos += take;
        o += take;
        n -= take;
    }
    return 0;
}

static int sock_getline(Sock *s, char *out, size_t cap) {
    size_t k = 0;
    for (;;) {
        if (s->pos >= s->n && sock_fill(s)) return -1;
        char c = (char)s->buf[s->pos++];
        if (c == '\n') {
            if (k && out[k - 1] == '\r') k--;
            out[k] = 0;
            return 0;
        }
        if (c == 0 || k + 1 >= cap) return -1;
        out[k++] = c;
    }
}

static int sock_write_all(int fd, const void *buf, size_t n,
                          long long deadline) {
    const unsigned char *p = buf;
    while (n) {
        long long left = deadline - kllm_mono_ms();
        if (left <= 0) return -1;
        struct pollfd pf = { fd, POLLOUT, 0 };
        int pr = poll(&pf, 1, left > 250 ? 250 : (int)left);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) continue;
        if (!(pf.revents & POLLOUT)) {
            if (pf.revents & (POLLERR | POLLHUP | POLLNVAL)) return -1;
            continue;
        }
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w > 0) {
            p += w;
            n -= (size_t)w;
            continue;
        }
        if (w < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK))
            continue;
        return -1;
    }
    return 0;
}

static int connect_one(const struct addrinfo *a, long long deadline,
                       int *err_out) {
    int s = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (s < 0) {
        *err_out = errno;
        return -1;
    }
    int fl = fcntl(s, F_GETFL, 0);
    if (fl < 0 || fcntl(s, F_SETFL, fl | O_NONBLOCK) < 0) {
        *err_out = errno;
        close(s);
        return -1;
    }
    int rc = connect(s, a->ai_addr, a->ai_addrlen);
    if (rc < 0 && errno == EINPROGRESS) {
        for (;;) {
            long long left = deadline - kllm_mono_ms();
            if (left <= 0) {
                *err_out = ETIMEDOUT;
                close(s);
                return -1;
            }
            struct pollfd p = { s, POLLOUT, 0 };
            int pr = poll(&p, 1, left > 250 ? 250 : (int)left);
            if (pr < 0) {
                if (errno == EINTR) continue;
                *err_out = errno;
                close(s);
                return -1;
            }
            if (pr == 0) continue;
            int so = 0;
            socklen_t sl = sizeof so;
            if (getsockopt(s, SOL_SOCKET, SO_ERROR, &so, &sl) < 0) {
                *err_out = errno;
                close(s);
                return -1;
            }
            if (so) {
                *err_out = so;
                close(s);
                return -1;
            }
            rc = 0;
            break;
        }
    } else if (rc < 0) {
        *err_out = errno;
        close(s);
        return -1;
    }
    return s;
}

static int tcp_connect(const char *host, const char *port, long long deadline,
                       const char *what, char **err) {
    struct addrinfo hints;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *ai = NULL;
    int g = getaddrinfo(host, port, &hints, &ai);
    if (g != 0) {
        return set_err(err, "ERROR: read_page: cannot resolve %s %s:%s: %s",
                       what, host, port, gai_strerror(g));
    }
    int fd = -1;
    int last_errno = 0;
    for (struct addrinfo *a = ai; a; a = a->ai_next) {
        int e = 0;
        int s = connect_one(a, deadline, &e);
        if (s >= 0) { fd = s; break; }
        last_errno = e;
    }
    freeaddrinfo(ai);
    if (fd < 0) {
        return set_err(err,
                       "ERROR: read_page: cannot connect to %s %s:%s: %s "
                       "(start Chromium/Chrome with --remote-debugging-port="
                       "%s or set KEPLER_CDP_URL)",
                       what, host, port,
                       strerror(last_errno ? last_errno : ECONNREFUSED),
                       port);
    }
    return fd;
}

// ---- HTTP response reading -------------------------------------------------

typedef struct {
    int status;
    long long content_length;
    int chunked;
    char accept[128];
} HttpHead;

static int http_head_read(Sock *s, HttpHead *h, int want_status,
                          const char *what, char **err) {
    memset(h, 0, sizeof *h);
    h->content_length = -1;
    char line[4096];
    if (sock_getline(s, line, sizeof line) != 0 ||
        strncmp(line, "HTTP/", 5) != 0)
        return set_err(err, "ERROR: read_page: malformed HTTP response from %s",
                       what);
    const char *sp = strchr(line, ' ');
    if (!sp || !isdigit((unsigned char)sp[1]) ||
        !isdigit((unsigned char)sp[2]) || !isdigit((unsigned char)sp[3]))
        return set_err(err, "ERROR: read_page: malformed HTTP status from %s",
                       what);
    h->status = (sp[1] - '0') * 100 + (sp[2] - '0') * 10 + (sp[3] - '0');
    size_t total = strlen(line) + 2;
    for (;;) {
        if (sock_getline(s, line, sizeof line) != 0)
            return set_err(err, "ERROR: read_page: incomplete HTTP response "
                                "from %s", what);
        total += strlen(line) + 2;
        if (total > CDP_MAX_HEADER)
            return set_err(err, "ERROR: read_page: HTTP headers from %s are "
                                "too large", what);
        if (!line[0]) break;
        char *colon = strchr(line, ':');
        if (!colon) continue;
        *colon = 0;
        char *key = line;
        size_t kl = strlen(key);
        while (kl && (key[kl - 1] == ' ' || key[kl - 1] == '\t'))
            key[--kl] = 0;
        char *val = colon + 1;
        while (*val == ' ' || *val == '\t') val++;
        size_t vl = strlen(val);
        while (vl && (val[vl - 1] == ' ' || val[vl - 1] == '\t'))
            val[--vl] = 0;
        if (!strcasecmp(key, "content-length")) {
            if (!*val)
                return set_err(err, "ERROR: read_page: malformed "
                                    "Content-Length from %s", what);
            char *end = NULL;
            errno = 0;
            long long n = strtoll(val, &end, 10);
            if (errno || !end || *end || n < 0)
                return set_err(err, "ERROR: read_page: malformed "
                                    "Content-Length from %s", what);
            if (h->content_length >= 0 && h->content_length != n)
                return set_err(err, "ERROR: read_page: conflicting "
                                    "Content-Length from %s", what);
            h->content_length = n;
        } else if (!strcasecmp(key, "transfer-encoding")) {
            if (kl_ci_contains(val, "chunked")) h->chunked = 1;
        } else if (!strcasecmp(key, "sec-websocket-accept")) {
            if (strlen(val) >= sizeof h->accept)
                return set_err(err, "ERROR: read_page: malformed websocket "
                                    "accept header");
            snprintf(h->accept, sizeof h->accept, "%s", val);
        }
    }
    if (h->status != want_status)
        return set_err(err, "ERROR: read_page: %s returned HTTP %d", what,
                       h->status);
    return 0;
}

static int http_read_body(Sock *s, const HttpHead *h, size_t max,
                          char **body, size_t *blen, const char *what,
                          char **err) {
    *body = NULL;
    *blen = 0;
    KlBuf b = {0};
#define BODY_ERR(...) do { kl_buf_free(&b); return set_err(err, __VA_ARGS__); } while (0)
    if (h->chunked) {
        for (;;) {
            char line[256];
            if (sock_getline(s, line, sizeof line) != 0)
                BODY_ERR("ERROR: read_page: truncated chunked body "
                                    "from %s", what);
            char *semi = strchr(line, ';');
            if (semi) *semi = 0;
            char *p = line;
            while (*p == ' ' || *p == '\t') p++;
            if (!isxdigit((unsigned char)*p))
                BODY_ERR("ERROR: read_page: malformed chunk size "
                                    "from %s", what);
            char *end = NULL;
            errno = 0;
            unsigned long long sz = strtoull(p, &end, 16);
            if (errno || !end) BODY_ERR("ERROR: read_page: malformed "
                                                   "chunk size from %s", what);
            while (*end == ' ' || *end == '\t') end++;
            if (*end) BODY_ERR("ERROR: read_page: malformed chunk "
                                          "size from %s", what);
            if (sz == 0) {
                for (;;) {
                    if (sock_getline(s, line, sizeof line) != 0 || !line[0])
                        break;
                }
                break;
            }
            if (sz > max || b.n + sz > max)
                BODY_ERR("ERROR: read_page: %s response is too "
                                    "large", what);
            if (kl_buf_reserve(&b, (size_t)sz))
                BODY_ERR("ERROR: read_page: out of memory");
            if (sock_read_n(s, b.p + b.n, (size_t)sz) != 0)
                BODY_ERR("ERROR: read_page: truncated chunked body "
                                    "from %s", what);
            b.n += (size_t)sz;
            b.p[b.n] = 0;
            unsigned char crlf[2];
            if (sock_read_n(s, crlf, 2) != 0 || crlf[0] != '\r' ||
                crlf[1] != '\n')
                BODY_ERR("ERROR: read_page: malformed chunk "
                                    "terminator from %s", what);
        }
    } else if (h->content_length >= 0) {
        if ((unsigned long long)h->content_length > max)
            BODY_ERR("ERROR: read_page: %s response is too large",
                           what);
        size_t n = (size_t)h->content_length;
        if (kl_buf_reserve(&b, n))
            BODY_ERR("ERROR: read_page: out of memory");
        if (n && sock_read_n(s, b.p, n) != 0)
            BODY_ERR("ERROR: read_page: truncated HTTP body from %s",
                           what);
        b.n = n;
        if (b.p) b.p[n] = 0;
    } else {
        for (;;) {
            if (s->pos >= s->n) {
                if (s->eof) break;
                if (sock_fill(s)) {
                    if (s->eof) break;
                    BODY_ERR("ERROR: read_page: timed out reading %s",
                                   what);
                }
            }
            size_t take = s->n - s->pos;
            if (take > max || b.n + take > max)
                BODY_ERR("ERROR: read_page: %s response is too "
                                    "large", what);
            if (kl_buf_add(&b, s->buf + s->pos, take))
                BODY_ERR("ERROR: read_page: out of memory");
            s->pos += take;
        }
    }
    if (b.n && memchr(b.p, 0, b.n))
        BODY_ERR("ERROR: read_page: NUL byte in %s response", what);
    if (!b.p && kl_buf_s(&b, ""))
        BODY_ERR("ERROR: read_page: out of memory");
    *body = b.p;
    *blen = b.n;
    return 0;
#undef BODY_ERR
}

static int cdp_http_get(const CdpEndpoint *ep, const char *path, size_t max,
                        char **body, size_t *blen, char **err) {
    long long deadline = kllm_mono_ms() + CDP_TIMEOUT_MS;
    int fd = tcp_connect(ep->host, ep->port, deadline, "CDP endpoint", err);
    if (fd < 0) return -1;
    Sock s;
    sock_init(&s, fd, deadline);
    char hh[128], req[512];
    host_header(ep->host, ep->port, hh, sizeof hh);
    int rn = snprintf(req, sizeof req,
                      "GET %s HTTP/1.1\r\nHost: %s\r\nAccept: application/json\r\n"
                      "Connection: close\r\n\r\n", path, hh);
    if (rn <= 0 || rn >= (int)sizeof req ||
        sock_write_all(fd, req, (size_t)rn, deadline) != 0) {
        close(fd);
        return set_err(err, "ERROR: read_page: cannot send request to CDP "
                            "endpoint %s", ep->base);
    }
    HttpHead h;
    if (http_head_read(&s, &h, 200, "CDP endpoint", err) != 0) {
        close(fd);
        return -1;
    }
    int rc = http_read_body(&s, &h, max, body, blen, "CDP endpoint", err);
    close(fd);
    return rc;
}

// ---- WebSocket client ------------------------------------------------------

static int ws_send_frame(int fd, int opcode, const unsigned char *payload,
                         size_t len, long long deadline) {
    unsigned char hdr[14];
    size_t hn = 0;
    hdr[hn++] = (unsigned char)(0x80 | (opcode & 0x0f));
    if (len <= 125) {
        hdr[hn++] = (unsigned char)(0x80 | len);
    } else if (len <= 65535) {
        hdr[hn++] = (unsigned char)(0x80 | 126);
        hdr[hn++] = (unsigned char)(len >> 8);
        hdr[hn++] = (unsigned char)len;
    } else {
        hdr[hn++] = (unsigned char)(0x80 | 127);
        for (int i = 7; i >= 0; i--)
            hdr[hn++] = (unsigned char)((uint64_t)len >> (i * 8));
    }
    unsigned char mask[4];
    if (random_bytes(mask, 4) != 0) return -1;
    memcpy(hdr + hn, mask, 4);
    hn += 4;
    if (sock_write_all(fd, hdr, hn, deadline) != 0) return -1;
    if (!len) return 0;
    unsigned char *tmp = malloc(len);
    if (!tmp) return -1;
    for (size_t i = 0; i < len; i++) tmp[i] = payload[i] ^ mask[i & 3];
    int rc = sock_write_all(fd, tmp, len, deadline);
    free(tmp);
    return rc;
}

static int ws_open(const CdpEndpoint *ep, const char *ws_url, Sock *s,
                   char **err) {
    CdpWsUrl ws;
    if (parse_ws_url(ws_url, ep, &ws, err) != 0) return -1;
    long long deadline = kllm_mono_ms() + CDP_TIMEOUT_MS;
    int fd = tcp_connect(ws.host, ws.port, deadline, "CDP websocket", err);
    if (fd < 0) return -1;
    sock_init(s, fd, deadline);

    unsigned char raw[16];
    if (random_bytes(raw, sizeof raw) != 0) {
        close(fd);
        return set_err(err, "ERROR: read_page: cannot read /dev/urandom");
    }
    char key[32], accept[64];
    b64_encode(raw, sizeof raw, key);
    Sha1 sha;
    sha1_init(&sha);
    sha1_update(&sha, key, strlen(key));
    sha1_update(&sha, CDP_WS_GUID, strlen(CDP_WS_GUID));
    unsigned char digest[20];
    sha1_final(&sha, digest);
    b64_encode(digest, sizeof digest, accept);

    char hh[128], req[1024];
    host_header(ws.host, ws.port, hh, sizeof hh);
    int rn = snprintf(req, sizeof req,
                      "GET %s HTTP/1.1\r\nHost: %s\r\nUpgrade: websocket\r\n"
                      "Connection: Upgrade\r\nSec-WebSocket-Key: %s\r\n"
                      "Sec-WebSocket-Version: 13\r\n\r\n",
                      ws.path, hh, key);
    if (rn <= 0 || rn >= (int)sizeof req ||
        sock_write_all(fd, req, (size_t)rn, deadline) != 0) {
        close(fd);
        return set_err(err, "ERROR: read_page: cannot send websocket handshake");
    }
    HttpHead h;
    if (http_head_read(s, &h, 101, "CDP websocket handshake", err) != 0) {
        close(fd);
        return -1;
    }
    if (!h.accept[0] || strcmp(h.accept, accept) != 0) {
        close(fd);
        return set_err(err, "ERROR: read_page: browser websocket handshake "
                            "returned an invalid Sec-WebSocket-Accept");
    }
    return 0;
}

static int ws_read_message(Sock *s, char **out, size_t *outn, char **err) {
    KlBuf msg = {0};
    int frag = 0;
    for (int frames = 0; frames < 256; frames++) {
        unsigned char h[2];
        if (sock_read_n(s, h, 2) != 0)
            goto disconnected;
        int fin = (h[0] & 0x80) != 0;
        int op = h[0] & 0x0f;
        int masked = (h[1] & 0x80) != 0;
        uint64_t len = h[1] & 0x7f;
        if (h[0] & 0x70) goto malformed;
        if (len == 126) {
            unsigned char b[2];
            if (sock_read_n(s, b, 2) != 0) goto disconnected;
            len = ((uint64_t)b[0] << 8) | b[1];
        } else if (len == 127) {
            unsigned char b[8];
            if (sock_read_n(s, b, 8) != 0) goto disconnected;
            if (b[0] & 0x80) goto malformed;
            len = 0;
            for (int i = 0; i < 8; i++) len = (len << 8) | b[i];
        }
        if (len > CDP_MAX_WS_MESSAGE || msg.n + len > CDP_MAX_WS_MESSAGE)
            goto malformed;
        if (op >= 8 && (!fin || len > 125)) goto malformed;
        unsigned char mask[4] = { 0, 0, 0, 0 };
        if (masked && sock_read_n(s, mask, 4) != 0) goto disconnected;

        if (op >= 8) {
            unsigned char ctrl[125];
            if (len && sock_read_n(s, ctrl, (size_t)len) != 0)
                goto disconnected;
            if (masked)
                for (uint64_t i = 0; i < len; i++) ctrl[i] ^= mask[i & 3];
            if (op == 8) goto closed;
            if (op == 9) {
                if (ws_send_frame(s->fd, 10, ctrl, (size_t)len, s->deadline))
                    goto malformed;
            }
            continue;
        }
        if (op == 1 || op == 2) {
            if (frag) goto malformed;
            if (!fin) frag = 1;
        } else if (op == 0) {
            if (!frag) goto malformed;
            if (fin) frag = 0;
        } else {
            goto malformed;
        }
        if (kl_buf_reserve(&msg, (size_t)len)) goto malformed;
        if (len && sock_read_n(s, msg.p + msg.n, (size_t)len) != 0)
            goto disconnected;
        if (masked)
            for (uint64_t i = 0; i < len; i++)
                msg.p[msg.n + i] ^= mask[i & 3];
        msg.n += (size_t)len;
        msg.p[msg.n] = 0;
        if (fin) {
            *out = msg.p;
            *outn = msg.n;
            return 0;
        }
    }
malformed:
    kl_buf_free(&msg);
    return set_err(err, "ERROR: read_page: malformed websocket frame from "
                        "browser");
disconnected:
    kl_buf_free(&msg);
    return set_err(err, "ERROR: read_page: timed out or disconnected while "
                        "reading browser response");
closed:
    kl_buf_free(&msg);
    return set_err(err, "ERROR: read_page: browser closed the debugger "
                        "connection");
}

static char *build_eval_expr(int max_chars, int max_links) {
    return kl_asprintf(
        "(() => {"
        "const L=%d,K=%d;"
        "const clean=(s)=>(s||'').replace(/\\r/g,'')"
        ".replace(/[ \\t]+\\n/g,'\\n').replace(/\\n{3,}/g,'\\n\\n').trim();"
        "const title=String(document.title||'').slice(0,300);"
        "const url=String(location.href||'').slice(0,2048);"
        "const root=document.body||document.documentElement;"
        "let text=root?(root.innerText||root.textContent||''):'';"
        "text=clean(text);"
        "const trunc=text.length>L;"
        "if(trunc) text=text.slice(0,L);"
        "const as=document.querySelectorAll('a[href]');"
        "let total=0;const links=[];"
        "for(let i=0;i<as.length;i++){"
        "const a=as[i];let h='';"
        "try{h=a.href||a.getAttribute('href')||'';}catch(e){h='';}"
        "const hl=h.toLowerCase();"
        "if(hl.slice(0,7)!=='http://'&&hl.slice(0,8)!=='https://') continue;"
        "total++;"
        "if(links.length<K){"
        "let label=(a.innerText||a.textContent||'').replace(/\\s+/g,' ').trim();"
        "if(label.length>120) label=label.slice(0,120);"
        "links.push({text:label,url:h.slice(0,1024)});"
        "}}"
        "return JSON.stringify({title:title,url:url,text:text,truncated:trunc,"
        "links:links,links_total:total});"
        "})()", max_chars, max_links);
}

static char *json_member_dup(KlJsonCur obj, const char *key) {
    KlJsonCur v;
    if (!kl_json_member(obj, key, &v)) return NULL;
    kl_json_ws(&v);
    if (v.p >= v.e || *v.p != '"') return NULL;
    return kl_json_str(&v);
}

static int cdp_eval(const CdpEndpoint *ep, const char *ws_url,
                    const char *expr, char **value_out, char **err) {
    Sock s;
    if (ws_open(ep, ws_url, &s, err) != 0) return -1;
    KlBuf req = {0};
    int bad = kl_buf_s(&req, "{\"id\":1,\"method\":\"Runtime.evaluate\","
                             "\"params\":{\"expression\":\"") ||
              kl_json_escape(&req, expr) ||
              kl_buf_s(&req, "\",\"returnByValue\":true}}");
    if (bad || ws_send_frame(s.fd, 1, (const unsigned char *)req.p, req.n,
                             s.deadline) != 0) {
        kl_buf_free(&req);
        close(s.fd);
        return set_err(err, "ERROR: read_page: cannot send Runtime.evaluate");
    }
    kl_buf_free(&req);

    for (int tries = 0; tries < 32; tries++) {
        char *msg = NULL;
        size_t mn = 0;
        if (ws_read_message(&s, &msg, &mn, err) != 0) {
            close(s.fd);
            return -1;
        }
        KlJsonCur root = { msg, msg + mn };
        kl_json_ws(&root);
        if (root.p >= root.e || *root.p != '{') {
            free(msg);
            close(s.fd);
            return set_err(err, "ERROR: read_page: malformed CDP response");
        }
        KlJsonCur idv;
        long long id = -1;
        if (kl_json_member(root, "id", &idv)) id = kl_json_ll(idv);
        if (id != 1) {
            free(msg);
            continue;
        }
        KlJsonCur ev;
        if (kl_json_member(root, "error", &ev)) {
            char *emsg = json_member_dup(ev, "message");
            int rc = set_err(err, "ERROR: read_page: browser error: %s",
                             emsg ? emsg : "CDP request failed");
            free(emsg);
            free(msg);
            close(s.fd);
            return rc;
        }
        KlJsonCur resv, inner, valv;
        if (!kl_json_member(root, "result", &resv)) {
            free(msg);
            close(s.fd);
            return set_err(err, "ERROR: read_page: incomplete CDP response");
        }
        if (kl_json_member(resv, "exceptionDetails", &inner)) {
            free(msg);
            close(s.fd);
            return set_err(err, "ERROR: read_page: page script threw an "
                                "exception");
        }
        if (!kl_json_member(resv, "result", &inner) ||
            !kl_json_member(inner, "value", &valv)) {
            free(msg);
            close(s.fd);
            return set_err(err, "ERROR: read_page: page returned no text "
                                "value");
        }
        KlJsonCur vs = valv;
        kl_json_ws(&vs);
        char *value = (vs.p < vs.e && *vs.p == '"') ? kl_json_str(&vs) : NULL;
        free(msg);
        close(s.fd);
        if (!value)
            return set_err(err, "ERROR: read_page: malformed page evaluation "
                                "result");
        *value_out = value;
        return 0;
    }
    close(s.fd);
    return set_err(err, "ERROR: read_page: no response to Runtime.evaluate");
}

// ---- tab list / formatting -------------------------------------------------

typedef struct {
    char *title;
    char *url;
    char *ws;
} CdpTab;

typedef struct {
    char *text;
    char *url;
} CdpLink;

static void tabs_free(CdpTab *tabs, int n) {
    if (!tabs) return;
    for (int i = 0; i < n; i++) {
        free(tabs[i].title);
        free(tabs[i].url);
        free(tabs[i].ws);
    }
    free(tabs);
}

static int cdp_list_tabs(const CdpEndpoint *ep, CdpTab **tabs_out,
                         int *ntabs_out, int *total_out, char **err) {
    char *body = NULL;
    size_t blen = 0;
    if (cdp_http_get(ep, "/json/list", CDP_MAX_LIST_BODY, &body, &blen,
                     err) != 0)
        return -1;
    KlJsonCur root = { body, body + blen };
    kl_json_ws(&root);
    if (root.p >= root.e || *root.p != '[') {
        free(body);
        return set_err(err, "ERROR: read_page: malformed /json/list response "
                            "from CDP endpoint %s", ep->base);
    }
    CdpTab *tabs = NULL;
    int n = 0, cap = 0, total = 0;
    KlJsonCur arr = root, elem;
    for (;;) {
        int r = kl_json_arr_next(&arr, &elem);
        if (r == 0) break;
        if (r < 0) goto malformed;
        char *type = json_member_dup(elem, "type");
        int is_page = type && !strcmp(type, "page");
        free(type);
        if (!is_page) continue;
        char *title = json_member_dup(elem, "title");
        char *url = json_member_dup(elem, "url");
        char *ws = json_member_dup(elem, "webSocketDebuggerUrl");
        if (!title) title = strdup("");
        if (!url) url = strdup("");
        if (!ws) ws = strdup("");
        if (!title || !url || !ws) {
            free(title); free(url); free(ws);
            goto oom;
        }
        total++;
        if (n < CDP_MAX_TABS) {
            if (n == cap) {
                int nc = cap ? cap * 2 : 8;
                if (nc > CDP_MAX_TABS) nc = CDP_MAX_TABS;
                CdpTab *nt = realloc(tabs, sizeof *nt * (size_t)nc);
                if (!nt) {
                    free(title); free(url); free(ws);
                    goto oom;
                }
                tabs = nt;
                cap = nc;
            }
            tabs[n].title = title;
            tabs[n].url = url;
            tabs[n].ws = ws;
            n++;
        } else {
            free(title); free(url); free(ws);
        }
    }
    free(body);
    *tabs_out = tabs;
    *ntabs_out = n;
    *total_out = total;
    return 0;
malformed:
    free(body);
    tabs_free(tabs, n);
    return set_err(err, "ERROR: read_page: malformed /json/list response from "
                        "CDP endpoint %s", ep->base);
oom:
    free(body);
    tabs_free(tabs, n);
    return set_err(err, "ERROR: read_page: out of memory");
}

static void append_single_line(KlBuf *b, const char *s, size_t max_bytes) {
    if (!s) return;
    size_t len = strlen(s);
    size_t n = len;
    if (n > max_bytes) n = kl_utf8_floor(s, max_bytes);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        else if (c < 0x20 || c == 0x7f) c = ' ';
        kl_buf_c(b, (char)c);
    }
}

static int append_page_text(KlBuf *b, const char *s, int max_chars,
                            int *truncated) {
    if (!s) s = "";
    size_t len = strlen(s);
    size_t i = 0;
    int chars = 0;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        size_t step = 1;
        if ((c & 0xE0) == 0xC0) step = 2;
        else if ((c & 0xF0) == 0xE0) step = 3;
        else if ((c & 0xF8) == 0xF0) step = 4;
        if (i + step > len) step = 1;
        if (chars >= max_chars) {
            *truncated = 1;
            break;
        }
        if (step == 1) {
            if (c == '\r') { i++; continue; }
            if (c == 0 || (c < 0x20 && c != '\n' && c != '\t') || c == 0x7f)
                c = ' ';
        }
        if (step == 1) {
            if (kl_buf_c(b, (char)c)) return -1;
        } else if (kl_buf_add(b, s + i, step)) {
            return -1;
        }
        i += step;
        chars++;
    }
    if (i < len) *truncated = 1;
    return 0;
}

static int render_page(const CdpTab *tabs, int ntabs, int total, int want,
                       const char *json, int max_chars, int max_links,
                       char **out, char **err) {
    KlJsonCur val = { json, json + strlen(json) };
    kl_json_ws(&val);
    if (val.p >= val.e || *val.p != '{')
        return set_err(err, "ERROR: read_page: malformed page evaluation "
                            "result");
    char *title = json_member_dup(val, "title");
    char *url = json_member_dup(val, "url");
    char *text = json_member_dup(val, "text");
    int truncated = 0;
    KlJsonCur tv;
    if (kl_json_member(val, "truncated", &tv)) truncated = kl_json_bool(tv);
    long long links_total = 0;
    KlJsonCur ltv;
    if (kl_json_member(val, "links_total", &ltv)) {
        long long n = kl_json_ll(ltv);
        if (n > 0) links_total = n;
    }
    CdpLink *links = NULL;
    int nlinks = 0, lcap = 0, rc = -1;
    KlJsonCur lv;
    if (kl_json_member(val, "links", &lv)) {
        kl_json_ws(&lv);
        if (lv.p >= lv.e || *lv.p != '[') goto malformed;
        KlJsonCur arr = lv, elem;
        for (;;) {
            int r = kl_json_arr_next(&arr, &elem);
            if (r == 0) break;
            if (r < 0) goto malformed;
            if (nlinks >= 500) continue;
            char *lt = json_member_dup(elem, "text");
            char *lu = json_member_dup(elem, "url");
            if (!lu) {
                free(lt);
                continue;
            }
            if (!lt) lt = strdup("");
            if (!lt) { free(lu); goto oom; }
            if (nlinks == lcap) {
                int nc = lcap ? lcap * 2 : 8;
                if (nc > 500) nc = 500;
                CdpLink *nl = realloc(links, sizeof *nl * (size_t)nc);
                if (!nl) {
                    free(lt); free(lu);
                    goto oom;
                }
                links = nl;
                lcap = nc;
            }
            links[nlinks].text = lt;
            links[nlinks].url = lu;
            nlinks++;
        }
    }
    if (!title) title = strdup("");
    if (!url) url = strdup("");
    if (!text) text = strdup("");
    if (!title || !url || !text) goto oom;

    const char *shown_title = title[0] ? title : tabs[want - 1].title;
    const char *shown_url = url[0] ? url : tabs[want - 1].url;
    if (!shown_title) shown_title = "";
    if (!shown_url) shown_url = "";

    KlBuf o = {0}, bodyb = {0};
    int bad = 0;
    bad |= kl_buf_addf(&o, "tabs: %d\n", total) != 0;
    for (int i = 0; i < ntabs; i++) {
        bad |= kl_buf_addf(&o, "[%d]%s ", i + 1, (i + 1 == want) ? " *" : "") != 0;
        if (tabs[i].title && tabs[i].title[0])
            append_single_line(&o, tabs[i].title, 200);
        else
            bad |= kl_buf_s(&o, "(untitled)") != 0;
        bad |= kl_buf_s(&o, " - ") != 0;
        append_single_line(&o, tabs[i].url ? tabs[i].url : "", 500);
        bad |= kl_buf_c(&o, '\n') != 0;
    }
    if (total > ntabs)
        bad |= kl_buf_addf(&o, "... %d more tabs\n", total - ntabs) != 0;
    bad |= kl_buf_addf(&o, "tab: %d/%d\n", want, total) != 0;
    if (shown_title[0]) {
        bad |= kl_buf_s(&o, "title: ") != 0;
        append_single_line(&o, shown_title, 300);
        bad |= kl_buf_c(&o, '\n') != 0;
    }
    bad |= kl_buf_s(&o, "url: ") != 0;
    if (shown_url[0])
        append_single_line(&o, shown_url, 2048);
    else
        bad |= kl_buf_s(&o, "(unknown)") != 0;
    bad |= kl_buf_s(&o, "\ntext:\n") != 0;
    if (bad || append_page_text(&bodyb, text, max_chars, &truncated) != 0)
        goto oom_out;
    if (bodyb.n)
        bad |= kl_buf_add(&o, bodyb.p, bodyb.n) != 0;
    else
        bad |= kl_buf_s(&o, "(empty page text)") != 0;
    if (truncated) bad |= kl_buf_s(&o, "\n[truncated]") != 0;
    bad |= kl_buf_c(&o, '\n') != 0;

    int shown = nlinks;
    if (shown > max_links) shown = max_links;
    long long total_links = links_total;
    if (total_links < nlinks) total_links = nlinks;
    if (total_links == 0) {
        bad |= kl_buf_s(&o, "links: 0\n") != 0;
    } else if (max_links == 0) {
        bad |= kl_buf_addf(&o, "links: %lld (not shown)\n", total_links) != 0;
    } else {
        bad |= kl_buf_addf(&o, "links: %lld (showing %d)\n", total_links,
                           shown) != 0;
        for (int i = 0; i < shown; i++) {
            bad |= kl_buf_addf(&o, "[%d] ", i + 1) != 0;
            if (links[i].text && links[i].text[0])
                append_single_line(&o, links[i].text, 120);
            else
                bad |= kl_buf_s(&o, "(no text)") != 0;
            bad |= kl_buf_s(&o, " - ") != 0;
            append_single_line(&o, links[i].url ? links[i].url : "", 1024);
            bad |= kl_buf_c(&o, '\n') != 0;
        }
    }
    if (bad) goto oom_out;
    *out = o.p;
    kl_buf_free(&bodyb);
    for (int i = 0; i < nlinks; i++) {
        free(links[i].text);
        free(links[i].url);
    }
    free(links);
    free(title); free(url); free(text);
    return 0;

oom_out:
    kl_buf_free(&o);
    kl_buf_free(&bodyb);
    rc = set_err(err, "ERROR: read_page: out of memory");
    goto cleanup;
malformed:
    rc = set_err(err, "ERROR: read_page: malformed page evaluation result");
    goto cleanup;
oom:
    rc = set_err(err, "ERROR: read_page: out of memory");
cleanup:
    for (int i = 0; i < nlinks; i++) {
        free(links[i].text);
        free(links[i].url);
    }
    free(links);
    free(title); free(url); free(text);
    return rc;
}

// ---- public entry ----------------------------------------------------------

int agent_browser_read_page(int tab, int max_chars, int max_links,
                            char **out) {
    if (out) *out = NULL;
    if (!out) return -1;
    if (max_chars <= 0) max_chars = CDP_DEFAULT_CHARS;
    if (max_chars > CDP_MAX_CHARS) max_chars = CDP_MAX_CHARS;
    if (max_links < 0) max_links = 0;
    if (max_links > CDP_MAX_LINKS) max_links = CDP_MAX_LINKS;

    char *err = NULL;
    CdpEndpoint ep;
    if (parse_cdp_base(getenv("KEPLER_CDP_URL"), &ep, &err) != 0) {
        *out = err ? err : strdup("ERROR: read_page failed.");
        return -1;
    }
    CdpTab *tabs = NULL;
    int ntabs = 0, total = 0;
    if (cdp_list_tabs(&ep, &tabs, &ntabs, &total, &err) != 0) {
        *out = err ? err : strdup("ERROR: read_page failed.");
        return -1;
    }
    int want = tab > 0 ? tab : 1;
    if (total <= 0) {
        tabs_free(tabs, ntabs);
        *out = kl_asprintf("ERROR: read_page: no open browser page tabs at %s "
                           "(start Chromium/Chrome with "
                           "--remote-debugging-port=%s)", ep.base, ep.port);
        return -1;
    }
    if (want > total) {
        tabs_free(tabs, ntabs);
        *out = kl_asprintf("ERROR: read_page: tab %d is out of range (1..%d)",
                           want, total);
        return -1;
    }
    if (want > ntabs) {
        tabs_free(tabs, ntabs);
        *out = kl_asprintf("ERROR: read_page: tab %d is beyond the %d-tab "
                           "listing limit", want, ntabs);
        return -1;
    }
    char *expr = build_eval_expr(max_chars, max_links);
    if (!expr) {
        tabs_free(tabs, ntabs);
        *out = strdup("ERROR: read_page: out of memory");
        return -1;
    }
    char *value = NULL;
    if (cdp_eval(&ep, tabs[want - 1].ws, expr, &value, &err) != 0) {
        free(expr);
        tabs_free(tabs, ntabs);
        *out = err ? err : strdup("ERROR: read_page failed.");
        return -1;
    }
    free(expr);
    int rc = render_page(tabs, ntabs, total, want, value, max_chars, max_links,
                         out, &err);
    free(value);
    tabs_free(tabs, ntabs);
    if (rc != 0)
        *out = err ? err : strdup("ERROR: read_page failed.");
    return rc;
}
