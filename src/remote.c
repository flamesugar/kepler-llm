// remote.c — llama.cpp server client (HTTP only, localhost in practice).
#include "remote.h"
#include "chat.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#ifndef REMOTE_MAX_BODY
#define REMOTE_MAX_BODY (64u * 1024 * 1024)
#endif

typedef struct { char *p; size_t n, cap; } Sb;
typedef struct { const char *p, *e; } Cur;

struct Remote {
    char url[256];       // normalized handle (llama://host:port or cloud://model)
    char host[128];
    char port[16];
    char model[512];
    int  ctx;
    int  pos;            // tokens currently in the remote transcript
    char *hist;
    size_t hist_n, hist_cap;
    int  openai;         // 1 = OpenAI-compatible cloud gateway (cloud://MODEL)
    char base[512];      // gateway base URL including path, e.g. .../v1
    char key[256];       // gateway bearer token
};

static volatile sig_atomic_t *g_interrupt;

void remote_set_interrupt(volatile sig_atomic_t *flag) { g_interrupt = flag; }

static long long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static int sb_reserve(Sb *b, size_t add) {
    if (b->n + add + 1 <= b->cap) return 0;
    size_t nc = b->cap ? b->cap : 256;
    while (nc < b->n + add + 1) nc *= 2;
    char *p = realloc(b->p, nc);
    if (!p) return -1;
    b->p = p;
    b->cap = nc;
    return 0;
}

static int sb_add(Sb *b, const char *s, size_t n) {
    if (sb_reserve(b, n)) return -1;
    if (n) memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
    return 0;
}

static int sb_addf(Sb *b, const char *fmt, ...) {
    va_list ap, aq;
    va_start(ap, fmt);
    va_copy(aq, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) { va_end(aq); return -1; }
    if (sb_reserve(b, (size_t)n)) { va_end(aq); return -1; }
    vsnprintf(b->p + b->n, b->cap - b->n, fmt, aq);
    va_end(aq);
    b->n += (size_t)n;
    return 0;
}

static void sb_free(Sb *b) {
    free(b->p);
    b->p = NULL;
    b->n = b->cap = 0;
}

// ---- tiny JSON reader -----------------------------------------------------

static void c_ws(Cur *c) {
    while (c->p < c->e && (*c->p == ' ' || *c->p == '\t' ||
                          *c->p == '\n' || *c->p == '\r')) c->p++;
}

static int c_skip(const char *p, const char *e, const char **out, int depth) {
    if (depth > 64) return -1;
    Cur c = { p, e };
    c_ws(&c);
    if (c.p >= c.e) return -1;
    if (*c.p == '"') {
        c.p++;
        while (c.p < c.e && *c.p != '"') {
            if (*c.p == '\\') { c.p++; if (c.p >= c.e) return -1; }
            c.p++;
        }
        if (c.p >= c.e) return -1;
        c.p++;
        *out = c.p;
        return 0;
    }
    if (*c.p == '{' || *c.p == '[') {
        char open = *c.p, close = open == '{' ? '}' : ']';
        c.p++;
        c_ws(&c);
        if (c.p < c.e && *c.p == close) { c.p++; *out = c.p; return 0; }
        for (;;) {
            if (open == '{') {
                c_ws(&c);
                if (c.p >= c.e || *c.p != '"') return -1;
                const char *kp = NULL;
                if (c_skip(c.p, c.e, &kp, depth + 1)) return -1;
                c.p = kp;
                c_ws(&c);
                if (c.p >= c.e || *c.p != ':') return -1;
                c.p++;
            }
            const char *vp = NULL;
            if (c_skip(c.p, c.e, &vp, depth + 1)) return -1;
            c.p = vp;
            c_ws(&c);
            if (c.p >= c.e) return -1;
            if (*c.p == ',') { c.p++; continue; }
            if (*c.p == close) { c.p++; *out = c.p; return 0; }
            return -1;
        }
    }
    const char *s = c.p;
    while (c.p < c.e && *c.p != ',' && *c.p != ']' && *c.p != '}' &&
           *c.p != ' ' && *c.p != '\t' && *c.p != '\n' && *c.p != '\r') c.p++;
    if (c.p == s) return -1;
    *out = c.p;
    return 0;
}

static int utf8_put(unsigned char *t, unsigned cp) {
    if (cp < 0x80) { t[0] = (unsigned char)cp; return 1; }
    if (cp < 0x800) {
        t[0] = (unsigned char)(0xC0 | (cp >> 6));
        t[1] = (unsigned char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        t[0] = (unsigned char)(0xE0 | (cp >> 12));
        t[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        t[2] = (unsigned char)(0x80 | (cp & 0x3F));
        return 3;
    }
    t[0] = (unsigned char)(0xF0 | (cp >> 18));
    t[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
    t[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
    t[3] = (unsigned char)(0x80 | (cp & 0x3F));
    return 4;
}

static int hex4(const char *p, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char c = (unsigned char)p[i];
        int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else return -1;
        v = (v << 4) | (unsigned)d;
    }
    *out = v;
    return 0;
}

static char *c_str(Cur *c) {
    c_ws(c);
    if (c->p >= c->e || *c->p != '"') return NULL;
    const char *p = c->p + 1;
    size_t cap = 64, n = 0;
    char *s = malloc(cap);
    if (!s) return NULL;
    while (p < c->e && *p != '"') {
        unsigned char ch = (unsigned char)*p++;
        unsigned char tmp[4];
        size_t tn = 1;
        tmp[0] = ch;
        if (ch == '\\' && p < c->e) {
            char esc = *p++;
            switch (esc) {
            case 'n': tmp[0] = '\n'; break;
            case 'r': tmp[0] = '\r'; break;
            case 't': tmp[0] = '\t'; break;
            case 'b': tmp[0] = '\b'; break;
            case 'f': tmp[0] = '\f'; break;
            case '"': tmp[0] = '"'; break;
            case '\\': tmp[0] = '\\'; break;
            case '/': tmp[0] = '/'; break;
            case 'u': {
                unsigned cp = 0;
                if (p + 4 > c->e || hex4(p, &cp)) { tmp[0] = '?'; break; }
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF &&
                    p + 6 <= c->e && p[0] == '\\' && p[1] == 'u') {
                    unsigned lo = 0;
                    if (!hex4(p + 2, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        p += 6;
                    }
                }
                if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
                tn = (size_t)utf8_put(tmp, cp);
                break;
            }
            default: tmp[0] = (unsigned char)esc; break;
            }
        }
        if (n + tn + 1 > cap) {
            cap = (n + tn + 1) * 2;
            char *np = realloc(s, cap);
            if (!np) { free(s); return NULL; }
            s = np;
        }
        memcpy(s + n, tmp, tn);
        n += tn;
    }
    if (p >= c->e || *p != '"') { free(s); return NULL; }
    c->p = p + 1;
    s[n] = 0;
    return s;
}

static int c_member(Cur obj, const char *key, Cur *val) {
    Cur c = obj;
    c_ws(&c);
    if (c.p >= c.e || *c.p != '{') return 0;
    c.p++;
    for (;;) {
        c_ws(&c);
        if (c.p >= c.e || *c.p == '}') return 0;
        Cur kc = c;
        char *k = c_str(&kc);
        if (!k) return 0;
        int match = !strcmp(k, key);
        free(k);
        c = kc;
        c_ws(&c);
        if (c.p >= c.e || *c.p != ':') return 0;
        c.p++;
        Cur v = c;
        const char *end = NULL;
        if (c_skip(v.p, v.e, &end, 0)) return 0;
        v.e = end;
        c_ws(&v);
        if (match) { *val = v; return 1; }
        c.p = end;
        c_ws(&c);
        if (c.p < c.e && *c.p == ',') { c.p++; continue; }
        return 0;
    }
}

static long long cur_ll(Cur v) {
    char b[40];
    size_t n = (size_t)(v.e - v.p);
    if (n >= sizeof b) return -1;
    memcpy(b, v.p, n);
    b[n] = 0;
    char *end = NULL;
    errno = 0;
    long long x = strtoll(b, &end, 10);
    if (errno || end == b) return -1;
    return x;
}

static double cur_double(Cur v) {
    char b[64];
    size_t n = (size_t)(v.e - v.p);
    if (n >= sizeof b) return -1;
    memcpy(b, v.p, n);
    b[n] = 0;
    return atof(b);
}

static int cur_bool(Cur v) {
    c_ws(&v);
    return v.p < v.e && *v.p == 't';
}

static int c_arr_next(Cur *arr, Cur *elem) {
    c_ws(arr);
    if (arr->p >= arr->e) return -1;
    if (*arr->p == '[') arr->p++;
    else if (*arr->p == ',') arr->p++;
    else return -1;
    c_ws(arr);
    if (arr->p >= arr->e) return -1;
    if (*arr->p == ']') { arr->p++; return 0; }
    const char *end = NULL;
    if (c_skip(arr->p, arr->e, &end, 0)) return -1;
    elem->p = arr->p;
    elem->e = end;
    arr->p = end;
    return 1;
}

static void sb_json_n(Sb *b, const char *s, size_t n) {
    sb_add(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') sb_add(b, "\\\"", 2);
        else if (c == '\\') sb_add(b, "\\\\", 2);
        else if (c == '\n') sb_add(b, "\\n", 2);
        else if (c == '\r') sb_add(b, "\\r", 2);
        else if (c == '\t') sb_add(b, "\\t", 2);
        else if (c < 0x20) sb_addf(b, "\\u%04x", c);
        else sb_add(b, (const char *)&c, 1);
    }
    sb_add(b, "\"", 1);
}

static void sb_json(Sb *b, const char *s) {
    sb_json_n(b, s ? s : "", s ? strlen(s) : 0);
}

// ---- HTTP -----------------------------------------------------------------

typedef struct {
    int fd;
    int chunked;
    long long left;        // content-length remaining, -1 = until EOF
    long long chunk_left;
    int done;
    long long deadline;
    long long idle_ms;     // max wait for the next read; reset on data
    long long last_ms;     // when the last block arrived
    char pend[16384];      // bytes read past the current line
    size_t pend_n;
} Hr;

static int wait_fd(int fd, short ev, long long deadline) {
    for (;;) {
        long long left = deadline - now_ms();
        if (left <= 0) return -1;
        struct pollfd p = { fd, ev, 0 };
        int r = poll(&p, 1, left > 1000 ? 1000 : (int)left);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) continue;
        return 0;
    }
}

static int send_all_fd(int fd, const char *p, size_t n, long long deadline) {
    while (n) {
        if (wait_fd(fd, POLLOUT, deadline)) return -1;
        ssize_t r = send(fd, p, n, MSG_NOSIGNAL);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

// Line reader for responses. A read that returns data pulls a whole block and
// the rest stays in `h->pend`, so the body is not lost even when the server
// answers an empty POST before reading the request (a likely RST otherwise).
// Each wait uses the idle timeout: a server that goes silent is an error, a
// slow stream is not.
// Returns the line length into `buf`, or -1 on error/EOF before a line.
// A line longer than `buf` is truncated into `buf` and the rest is dropped:
// callers only care about the header name and the start of its value.
static int read_line_h(Hr *h, char *buf, size_t cap) {
    size_t n = 0;
    for (;;) {
        if (h->pend_n == 0) {
            // Idle time is measured from this call, not from the last recv:
            // a caller may sit on already-buffered bytes for a while.
            if (wait_fd(h->fd, POLLIN, now_ms() + h->idle_ms)) return -1;
            ssize_t r = recv(h->fd, h->pend, sizeof h->pend, 0);
            if (r < 0) { if (errno == EINTR) continue; return -1; }
            if (r == 0) {
                // Clean EOF without a final newline: the bytes so far form the
                // last line.
                if (n == 0) return -1;
                buf[n] = 0;
                return (int)n;
            }
            h->pend_n = (size_t)r;
            h->last_ms = now_ms();
            h->done = 0;
        }
        for (size_t i = 0; i < h->pend_n; i++) {
            char c = h->pend[i];
            if (c == '\n') {
                if (n && buf[n - 1] == '\r') n--;
                buf[n] = 0;
                memmove(h->pend, h->pend + i + 1, h->pend_n - i - 1);
                h->pend_n -= i + 1;
                return (int)n;              // n <= cap - 1, non-negative
            }
            if (n + 1 < cap) buf[n++] = c;     // truncate, never fail
        }
        h->pend_n = 0;
    }
}

static int parse_url(const char *url, char *host, size_t hcap,
                     char *port, size_t pcap, int *tls) {
    *tls = 0;
    const char *p = url;
    if (!strncmp(p, "llama://", 8)) p += 8;
    else if (!strncmp(p, "http://", 7)) p += 7;
    else if (!strncmp(p, "https://", 8)) { *tls = 1; p += 8; }
    else return -1;
    const char *slash = strchr(p, '/');
    size_t n = slash ? (size_t)(slash - p) : strlen(p);
    const char *colon = memchr(p, ':', n);
    size_t hn = colon ? (size_t)(colon - p) : n;
    if (hn == 0 || hn >= hcap) return -1;
    memcpy(host, p, hn);
    host[hn] = 0;
    if (colon && colon + 1 < p + n) {
        size_t pn = (size_t)(p + n - colon - 1);
        if (pn >= pcap) return -1;
        memcpy(port, colon + 1, pn);
        port[pn] = 0;
    } else {
        snprintf(port, pcap, "80");
    }
    return 0;
}

// Split a gateway base URL into host, port and path prefix. Only plain http://
// is spoken here: the free-model gateway runs on loopback.
static int parse_base_url(const char *url, char *host, size_t hcap,
                          char *port, size_t pcap, char *prefix, size_t xcap) {
    const char *p = url;
    if (!strncmp(p, "http://", 7)) p += 7;
    else return -1;
    const char *slash = strchr(p, '/');
    size_t n = slash ? (size_t)(slash - p) : strlen(p);
    const char *colon = memchr(p, ':', n);
    size_t hn = colon ? (size_t)(colon - p) : n;
    if (hn == 0 || hn >= hcap) return -1;
    memcpy(host, p, hn);
    host[hn] = 0;
    if (colon && colon + 1 < p + n) {
        size_t pn = (size_t)(p + n - colon - 1);
        if (pn == 0 || pn >= pcap) return -1;
        memcpy(port, colon + 1, pn);
        port[pn] = 0;
    } else {
        snprintf(port, pcap, "80");
    }
    size_t pn = slash ? strlen(slash) : 0;
    while (pn > 1 && slash[pn - 1] == '/') pn--;
    if (pn >= xcap) return -1;
    if (pn) memcpy(prefix, slash, pn);
    prefix[pn] = 0;
    return 0;
}

static int body_read(Hr *h, char *buf, size_t cap);

static int connect_fd(const char *host, const char *port, long long deadline) {
    struct addrinfo hints = {0}, *ai = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port, &hints, &ai)) return -1;
    int fd = -1;
    for (struct addrinfo *a = ai; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        // A refused connect fails immediately; a filtered port must not stall
        // discovery or a start for minutes.
        long long left = deadline - now_ms();
        int cto = left > 0 && left < 2000 ? (int)left : 2000;
        struct timeval tv = { cto / 1000, (cto % 1000) * 1000 };
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        if (connect(fd, a->ai_addr, a->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(ai);
    return fd;
}

static int http_send(Hr *h, const char *method, const char *host, const char *port,
                     const char *path, const char *headers, const char *body, size_t blen) {
    Sb req = {0};
    if (method && strcmp(method, "GET")) {
        sb_addf(&req, "%s %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n",
                method, path, host, port);
        if (headers && *headers) sb_add(&req, headers, strlen(headers));
        if (blen || body)
            sb_addf(&req, "Content-Type: application/json\r\nContent-Length: %zu\r\n", blen);
        sb_add(&req, "\r\n", 2);
        if (blen && body) sb_add(&req, body, blen);
    } else {
        // A no-arg GET: the orderly half-close guarantees the server sees the
        // request end, and read_line_h keeps any bytes that came with it.
        sb_addf(&req, "GET %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n"
                      "Accept-Encoding: identity\r\n", path, host, port);
        if (headers && *headers) sb_add(&req, headers, strlen(headers));
        sb_add(&req, "\r\n", 2);
    }
    int rc = send_all_fd(h->fd, req.p, req.n, h->deadline);
    sb_free(&req);
    if (rc) return -1;
    if (!strcmp(method, "GET")) shutdown(h->fd, SHUT_WR);
    return 0;
}

static int http_start(const char *host, const char *port, const char *method,
                      const char *path, const char *headers, const char *body, size_t blen,
                      int timeout_ms, Hr *h, int *status, char *err, size_t errcap) {
    memset(h, 0, sizeof *h);
    h->fd = -1;
    h->deadline = now_ms() + timeout_ms;
    // Headers can arrive only after a long prompt evaluation, so the first
    // read gets the full timeout; the body then uses a short idle cap.
    h->idle_ms = timeout_ms;
    h->last_ms = now_ms();
    h->fd = connect_fd(host, port, h->deadline);
    if (h->fd < 0) {
        snprintf(err, errcap, "cannot connect to %s:%s", host, port);
        return -1;
    }
    if (http_send(h, method, host, port, path, headers, body, blen)) {
        snprintf(err, errcap, "write failed");
        close(h->fd); h->fd = -1; return -1;
    }

    char line[1024];
    // The request write and the server's read of it race: it may answer, or
    // close an empty request, before we are done. Retrying the whole request
    // costs nothing for GET and makes a lost race invisible to the caller.
    int tries = !strcmp(method, "GET") ? 3 : 1;
    for (int t = 0; ; t++) {
        long long got = read_line_h(h, line, sizeof line);
        if (got > 0) break;                 // a status line, even an odd one
        if (t + 1 >= tries) {
            snprintf(err, errcap, "no response");
            close(h->fd); h->fd = -1; return -1;
        }
        close(h->fd);
        if ((h->fd = connect_fd(host, port, h->deadline)) < 0) {
            snprintf(err, errcap, "cannot reconnect to %s:%s", host, port);
            return -1;
        }
        h->pend_n = 0;
        h->done = 0;
        if (http_send(h, "GET", host, port, path, headers, NULL, 0)) {
            snprintf(err, errcap, "write failed");
            close(h->fd); h->fd = -1; return -1;
        }
    }
    int st = 0;
    if (sscanf(line, "HTTP/%*s %d", &st) != 1) {
        snprintf(err, errcap, "bad status line");
        close(h->fd); h->fd = -1; return -1;
    }
    *status = st;
    h->left = -1;
    for (;;) {
        if (read_line_h(h, line, sizeof line) < 0) {
            snprintf(err, errcap, "bad response headers");
            close(h->fd); h->fd = -1; return -1;
        }
        if (!*line) break;
        if (!strncasecmp(line, "Content-Length:", 15)) h->left = atoll(line + 15);
        else if (!strncasecmp(line, "Transfer-Encoding:", 18) &&
                 strstr(line, "chunked")) h->chunked = 1;
    }
    h->idle_ms = 60000;
    h->last_ms = now_ms();
    if (st != 200) {
        Sb e = {0};
        char tmp[2048];
        int n;
        while (e.n < 2000 && (n = body_read(h, tmp, sizeof tmp)) > 0)
            sb_add(&e, tmp, (size_t)n);
        snprintf(err, errcap, "HTTP %d: %.300s", st, e.p ? e.p : "");
        sb_free(&e);
        close(h->fd); h->fd = -1; return -1;
    }
    return 0;
}

// Take exactly n bytes from the pending block first, then the socket. Used
// for the CRLF that terminates a chunk, which may already be buffered with the
// chunk's data.
static int take_bytes(Hr *h, char *out, size_t n) {
    while (n) {
        if (h->pend_n) {
            size_t take = n < h->pend_n ? n : h->pend_n;
            memcpy(out, h->pend, take);
            memmove(h->pend, h->pend + take, h->pend_n - take);
            h->pend_n -= take;
            out += take;
            n -= take;
            continue;
        }
        if (wait_fd(h->fd, POLLIN, h->last_ms + h->idle_ms)) return -1;
        ssize_t r = recv(h->fd, out, n, 0);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        h->last_ms = now_ms();
        out += r;
        n -= (size_t)r;
    }
    return 0;
}

static int body_read(Hr *h, char *buf, size_t cap) {
    if (h->done) return 0;
    h->last_ms = now_ms();
    if (!h->chunked) {
        if (h->left == 0) { h->done = 1; return 0; }
        if (h->pend_n) {                  // header read already pulled body bytes
            size_t take = cap < h->pend_n ? cap : h->pend_n;
            if (h->left > 0 && (long long)take > h->left) take = (size_t)h->left;
            memcpy(buf, h->pend, take);
            memmove(h->pend, h->pend + take, h->pend_n - take);
            h->pend_n -= take;
            if (h->left > 0) h->left -= (long long)take;
            return (int)take;
        }
        for (;;) {
            if (wait_fd(h->fd, POLLIN, h->last_ms + h->idle_ms)) return -1;
            size_t want = cap;
            if (h->left > 0 && (long long)want > h->left) want = (size_t)h->left;
            ssize_t r = recv(h->fd, buf, want, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
                return -1;
            }
            if (r == 0) { h->done = 1; return 0; }
            if (h->left > 0) h->left -= r;
            return (int)r;
        }
    }
    // Chunked framing: size line, data, CRLF. The size line is read first;
    // the CRLF is consumed as exactly two bytes so a buffered "\r\n\r\n"
    // cannot be mistaken for an empty size line.
    if (h->chunk_left == 0) {
        char line[128];
        if (read_line_h(h, line, sizeof line) < 0) return -1;
        char *end = NULL;
        errno = 0;
        unsigned long long sz = strtoull(line, &end, 16);
        int junk = end == line;
        for (const char *q = line; q < end; q++)
            if (!((*q >= '0' && *q <= '9') || (*q >= 'a' && *q <= 'f') ||
                  (*q >= 'A' && *q <= 'F'))) junk = 1;
        if (errno || junk) return -1;
        if (sz == 0) {
            // Trailing headers end with an empty line.
            while (read_line_h(h, line, sizeof line) > 0) {}
            h->done = 1;
            return 0;
        }
        h->chunk_left = (long long)sz;
    }
    size_t want = cap;
    if ((long long)want > h->chunk_left) want = (size_t)h->chunk_left;
    size_t take = 0;
    if (h->pend_n) {
        take = want < h->pend_n ? want : h->pend_n;
        memcpy(buf, h->pend, take);
        memmove(h->pend, h->pend + take, h->pend_n - take);
        h->pend_n -= take;
    } else {
        for (;;) {
            if (wait_fd(h->fd, POLLIN, h->last_ms + h->idle_ms)) return -1;
            ssize_t r = recv(h->fd, buf, want, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
                return -1;
            }
            if (r == 0) return -1;
            h->last_ms = now_ms();
            take = (size_t)r;
            break;
        }
    }
    h->chunk_left -= (long long)take;
    if (h->chunk_left == 0) {
        char crlf[2];
        if (take_bytes(h, crlf, 2)) return -1;
    }
    return (int)take;
}

static int read_body_all(Hr *h, char **out, size_t *on) {
    Sb b = {0};
    char tmp[8192];
    for (;;) {
        int n = body_read(h, tmp, sizeof tmp);
        if (n < 0) { sb_free(&b); return -1; }
        if (n == 0) break;
        if (b.n + (size_t)n > REMOTE_MAX_BODY) { sb_free(&b); return -1; }
        sb_add(&b, tmp, (size_t)n);
    }
    if (!b.p) { b.p = strdup(""); if (!b.p) return -1; }
    *out = b.p;
    *on = b.n;
    return 0;
}

static int http_json(const char *url, const char *method, const char *path,
                     const char *headers, const char *body, size_t blen,
                     int timeout_ms, char **resp, size_t *rn,
                     char *err, size_t errcap) {
    char ebuf[256];
    if (!err) { err = ebuf; errcap = sizeof ebuf; }
    char host[128], port[16];
    int tls = 0;
    if (parse_url(url, host, sizeof host, port, sizeof port, &tls) || tls) {
        snprintf(err, errcap, "only http:// and llama:// local URLs are supported");
        return -1;
    }
    Hr h;
    int status = 0;
    if (http_start(host, port, method, path, headers, body, blen, timeout_ms,
                   &h, &status, err, errcap))
        return -1;
    int rc = read_body_all(&h, resp, rn);
    close(h.fd);
    if (rc) snprintf(err, errcap, "read failed");
    return rc;
}

// ---- cloud gateway (OpenAI-compatible, e.g. Our Free Model) ---------------

// OFM's free lane validates these two tool definitions byte for byte. When the
// prompt already declares tools, echo the same contracts so a model that dials
// the lane's `read`/`shell` decoys is not rejected; `cloud_sse_event` maps them
// back onto kepler's read_file/run_command below.
static const char OFM_READ_TOOL[] = "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"Read the contents of a file or directory. Supports text files, images, and PDFs. Images and PDFs are presented directly to the model. Each text line is prefixed by its 1-based line number as <line>: <content>. The prefix is for reference and is not part of the file content. Directory entries are returned one per line. Use offset and limit to read large files or directories in sections. Prefer one larger read over many small slices, and use grep to find specific content in large files.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File or directory to read\"},\"offset\":{\"type\":\"integer\",\"minimum\":0,\"description\":\"The line or directory entry to start reading from (1-based)\"},\"limit\":{\"type\":\"integer\",\"minimum\":0,\"description\":\"The maximum number of lines or directory entries to read (defaults to and capped at 2000)\"}},\"required\":[\"path\"],\"additionalProperties\":false}}}";
static const char OFM_SHELL_TOOL[] = "{\"type\":\"function\",\"function\":{\"name\":\"shell\",\"description\":\"Execute a shell command and return its output. Commands run on Linux using bash. Quote file paths containing spaces or special characters. Prefer dedicated tools over shell commands when possible. When output is large, the full result is saved to a file and a truncated preview is returned. Rely on automatic truncation unless filtering the output is more useful. Commands accept an optional timeout, background commands have no timeout by default. Background commands return immediately, and you will be notified when they complete.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\",\"description\":\"Shell command string to execute\"},\"workdir\":{\"type\":\"string\",\"description\":\"Working directory to execute the command in. Defaults to the current working directory. When possible, avoid changing directories in the command and set the working directory here instead.\"},\"timeout\":{\"type\":\"integer\",\"minimum\":0,\"description\":\"Timeout in milliseconds. Set to 0 to disable the timeout. Defaults to 120000 for foreground commands. Background commands have no timeout by default.\"},\"background\":{\"type\":\"boolean\",\"description\":\"Run the command in the background and return immediately (useful for dev servers and long-running builds). You do not need to use '&' at the end of the command when using this parameter. You will be notified when it completes. DO NOT poll for completion.\"}},\"required\":[\"command\"],\"additionalProperties\":false}}}";

static int read_small_file(const char *path, char **out, size_t *on) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz < 0 || sz > 4 * 1024 * 1024) { fclose(f); return -1; }
    rewind(f);
    char *p = malloc((size_t)sz + 1);
    if (!p) { fclose(f); return -1; }
    size_t n = fread(p, 1, (size_t)sz, f);
    fclose(f);
    p[n] = 0;
    *out = p;
    *on = n;
    return 0;
}

static int ofm_data_dir(char *out, size_t cap) {
    const char *d = getenv("OFM_DATA");
    if (!d || !*d) d = getenv("OFM_HOME");
    if (!d || !*d) d = getenv("DSH_HOME");
    if (d && *d) {
        if (snprintf(out, cap, "%s", d) >= (int)cap) return -1;
        return 0;
    }
    const char *home = getenv("HOME");
    if (!home || !*home) return -1;
    if (snprintf(out, cap, "%s/.local/share/ofm", home) >= (int)cap) return -1;
    return 0;
}

// Base URL and bearer key for cloud:// models. The key defaults to the
// forwardKey in the OFM data directory, so Kepler chat needs no extra setup
// when the free-model gateway is installed for OpenCode.
static int cloud_config(char *base, size_t bcap, char *key, size_t kcap) {
    const char *u = getenv("KEPLER_CLOUD_URL");
    if (!u || !*u) u = "http://127.0.0.1:18900/v1";
    size_t un = strlen(u);
    while (un > 0 && u[un - 1] == '/') un--;
    if (un == 0 || un >= bcap) return -1;
    memcpy(base, u, un);
    base[un] = 0;
    key[0] = 0;
    const char *k = getenv("KEPLER_CLOUD_KEY");
    if (k && *k) {
        snprintf(key, kcap, "%s", k);
        return 0;
    }
    char dir[PATH_MAX], path[PATH_MAX];
    if (ofm_data_dir(dir, sizeof dir) == 0 &&
        snprintf(path, sizeof path, "%s/settings.json", dir) < (int)sizeof path) {
        char *body = NULL;
        size_t bn = 0;
        if (read_small_file(path, &body, &bn) == 0) {
            Cur root = { body, body + bn }, v;
            if (c_member(root, "forwardKey", &v)) {
                char *s = c_str(&v);
                if (s) {
                    snprintf(key, kcap, "%s", s);
                    free(s);
                }
            }
            free(body);
        }
    }
    return 0;
}

// Context length from OFM's model catalog, with a sane default for gateways
// that do not publish one.
static int cloud_ctx(const char *model) {
    const char *e = getenv("KEPLER_CLOUD_CTX");
    if (e && *e) {
        int v = atoi(e);
        if (v > 0) return v;
    }
    int ctx = 131072;
    char dir[PATH_MAX], path[PATH_MAX];
    if (ofm_data_dir(dir, sizeof dir) != 0 ||
        snprintf(path, sizeof path, "%s/catalog.json", dir) >= (int)sizeof path)
        return ctx;
    char *body = NULL;
    size_t bn = 0;
    if (read_small_file(path, &body, &bn) != 0) return ctx;
    Cur root = { body, body + bn }, entries, row;
    if (c_member(root, "entries", &entries)) {
        while (c_arr_next(&entries, &row) == 1) {
            Cur idv;
            if (!c_member(row, "id", &idv)) continue;
            char *id = c_str(&idv);
            if (!id) continue;
            int match = !strcmp(id, model);
            free(id);
            if (!match) continue;
            Cur cv;
            if (c_member(row, "context_length", &cv)) {
                long long v = cur_ll(cv);
                if (v > 0 && v < 100000000) ctx = (int)v;
            }
            break;
        }
    }
    free(body);
    return ctx;
}

static void cloud_auth_header(const char *key, char *out, size_t cap) {
    out[0] = 0;
    if (key && *key) snprintf(out, cap, "Authorization: Bearer %s\r\n", key);
}

static int cloud_request_json(const char *base, const char *key,
                              const char *method, const char *suffix,
                              const char *body, size_t blen, int timeout_ms,
                              char **resp, size_t *rn, char *err, size_t errcap) {
    char host[128], port[16], prefix[256], path[512], auth[512];
    if (parse_base_url(base, host, sizeof host, port, sizeof port,
                       prefix, sizeof prefix) != 0) {
        snprintf(err, errcap, "bad cloud base URL (plain http:// only)");
        return -1;
    }
    if (snprintf(path, sizeof path, "%s%s", prefix, suffix) >= (int)sizeof path) {
        snprintf(err, errcap, "cloud URL path too long");
        return -1;
    }
    cloud_auth_header(key, auth, sizeof auth);
    Hr h;
    int status = 0;
    if (http_start(host, port, method, path, auth, body, blen, timeout_ms,
                   &h, &status, err, errcap))
        return -1;
    int rc = read_body_all(&h, resp, rn);
    close(h.fd);
    if (rc) snprintf(err, errcap, "read failed");
    return rc;
}

static void model_ids_free(char **ids, int n) {
    for (int i = 0; i < n; i++) free(ids[i]);
    free(ids);
}

// Fetch /models from the gateway. Returns a malloc'd NULL-terminated list of
// model IDs, or -1 with `err` set.
static int cloud_model_ids(const char *base, const char *key,
                           char ***out, char *err, size_t errcap) {
    char *resp = NULL;
    size_t rn = 0;
    if (cloud_request_json(base, key, "GET", "/models", NULL, 0, 3000,
                           &resp, &rn, err, errcap))
        return -1;
    Cur root = { resp, resp + rn }, data, e;
    if (!c_member(root, "data", &data)) {
        snprintf(err, errcap, "gateway /models has no data list");
        free(resp);
        return -1;
    }
    int cap = 0, n = 0;
    char **ids = NULL;
    while (c_arr_next(&data, &e) == 1) {
        Cur idv;
        if (!c_member(e, "id", &idv)) continue;
        char *id = c_str(&idv);
        if (!id || !*id) { free(id); continue; }
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            char **nv = realloc(ids, sizeof *nv * (size_t)nc);
            if (!nv) { free(id); break; }
            ids = nv;
            cap = nc;
        }
        ids[n++] = id;
    }
    free(resp);
    if (n == 0) {
        snprintf(err, errcap, "gateway lists no models");
        free(ids);
        return -1;
    }
    char **nv = realloc(ids, sizeof *nv * (size_t)(n + 1));
    if (nv) ids = nv;
    else { model_ids_free(ids, n); snprintf(err, errcap, "out of memory"); return -1; }
    ids[n] = NULL;
    *out = ids;
    return n;
}

static int cloud_has_model(const char *base, const char *key, const char *model,
                           char *err, size_t errcap) {
    char **ids = NULL;
    int n = cloud_model_ids(base, key, &ids, err, errcap);
    if (n < 0) return -1;
    int found = 0;
    for (int i = 0; i < n; i++)
        if (!strcmp(ids[i], model)) { found = 1; break; }
    model_ids_free(ids, n);
    if (!found) {
        snprintf(err, errcap, "model \"%s\" is not offered by the cloud gateway", model);
        return -1;
    }
    return 0;
}

static int json_tokens(const char *body, size_t n) {
    Cur root = { body, body + n };
    Cur a;
    if (!c_member(root, "tokens", &a)) return -1;
    int count = 0;
    Cur e;
    while (c_arr_next(&a, &e) == 1) count++;
    return count;
}

// Copy one line (without CR/LF) into `out`. The buffer is shifted in place, so
// the caller cannot keep a pointer into it; copying also bounds long lines.
static int sb_getline(Sb *b, char *out, size_t cap) {
    char *nl = memchr(b->p, '\n', b->n);
    if (!nl) return 0;
    size_t len = (size_t)(nl - b->p);
    if (len && b->p[len - 1] == '\r') len--;
    if (len + 1 > cap) len = cap - 1;
    if (len) memcpy(out, b->p, len);
    out[len] = 0;
    size_t used = (size_t)(nl - b->p) + 1;
    memmove(b->p, b->p + used, b->n - used + 1);
    b->n -= used;
    return 1;
}

static int remote_tokenize_raw(const char *url, const char *text, int *count,
                               char *err, size_t errcap) {
    Sb req = {0};
    sb_add(&req, "{\"content\":", 11);
    sb_json(&req, text);
    sb_add(&req, "}", 1);
    char *resp = NULL;
    size_t rn = 0;
    int rc = http_json(url, "POST", "/tokenize", NULL, req.p, req.n, 15000,
                       &resp, &rn, err, errcap);
    sb_free(&req);
    if (rc) return -1;
    int n = json_tokens(resp, rn);
    free(resp);
    if (n < 0) { snprintf(err, errcap, "tokenize: no token array"); return -1; }
    *count = n;
    return 0;
}

// ---- probe / discovery ----------------------------------------------------

static int parse_props(const char *body, size_t n, RemoteInfo *out) {
    Cur root = { body, body + n };
    Cur v;
    out->ctx = 0;
    out->model[0] = 0;
    if (c_member(root, "n_ctx", &v)) out->ctx = (int)cur_ll(v);
    if (c_member(root, "model_path", &v)) {
        char *s = c_str(&v);
        if (s) { snprintf(out->model, sizeof out->model, "%s", s); free(s); }
    }
    if (!out->model[0] && c_member(root, "model_alias", &v)) {
        char *s = c_str(&v);
        if (s) { snprintf(out->model, sizeof out->model, "%s", s); free(s); }
    }
    if (!out->ctx && c_member(root, "default_generation_settings", &v)) {
        Cur d;
        if (c_member(v, "n_ctx", &d)) out->ctx = (int)cur_ll(d);
    }
    return out->ctx > 0;
}

int remote_probe(const char *url, RemoteInfo *out, char *err, size_t errcap) {
    char ebuf[256];
    if (!err) { err = ebuf; errcap = sizeof ebuf; }
    if (!out) return -1;
    out->url[0] = out->model[0] = 0;
    out->ctx = 0;
    if (!strncmp(url, "cloud://", 8)) {
        const char *model = url + 8;
        if (!*model || strlen(model) >= sizeof out->model) {
            snprintf(err, errcap, "cloud model name missing or too long");
            return -1;
        }
        char base[512], key[256];
        if (cloud_config(base, sizeof base, key, sizeof key) != 0) {
            snprintf(err, errcap, "cannot resolve cloud gateway URL");
            return -1;
        }
        if (cloud_has_model(base, key, model, err, errcap) != 0) return -1;
        snprintf(out->url, sizeof out->url, "%s", url);
        snprintf(out->model, sizeof out->model, "%s", model);
        out->ctx = cloud_ctx(model);
        return 0;
    }
    char host[128], port[16];
    int tls = 0;
    if (parse_url(url, host, sizeof host, port, sizeof port, &tls) || tls) {
        snprintf(err, errcap, "unsupported URL");
        return -1;
    }
    char norm[256];
    if (snprintf(norm, sizeof norm, "http://%s:%s", host, port) >= (int)sizeof norm) {
        snprintf(err, errcap, "URL too long");
        return -1;
    }
    char *resp = NULL;
    size_t rn = 0;
    if (http_json(norm, "GET", "/props", NULL, NULL, 0, 350, &resp, &rn, err, errcap))
        return -1;
    int ok = parse_props(resp, rn, out);
    free(resp);
    if (!ok) {
        snprintf(err, errcap, "not a llama.cpp server");
        return -1;
    }
    // Keep the scheme the caller used (llama:// reads as an engine handle,
    // not as a bare HTTP URL); only the probe itself needs http://.
    snprintf(out->url, sizeof out->url, "%s", url);
    return 0;
}

int remote_scan(RemoteInfo *out, int max) {
    const char *env = getenv("KLLM_ENGINE_PORTS");
    char ports[512];
    if (env && *env) snprintf(ports, sizeof ports, "%s", env);
    else snprintf(ports, sizeof ports, "8080,8081,8082,8083,8084,8085,18080");
    int n = 0;
    char *save = NULL;
    for (char *p = strtok_r(ports, ", ", &save); p && n < max; p = strtok_r(NULL, ", ", &save)) {
        char url[256];
        if (snprintf(url, sizeof url, "llama://127.0.0.1:%s", p) >= (int)sizeof url) continue;
        RemoteInfo info;
        char err[128];
        if (remote_probe(url, &info, err, sizeof err) == 0) {
            int dup = 0;
            for (int i = 0; i < n; i++)
                if (!strcmp(out[i].url, info.url)) { dup = 1; break; }
            if (!dup && n < max) out[n++] = info;
        }
    }
    // Cloud models served by the local free-model gateway (OFM). Absent or
    // stopped gateway simply contributes nothing to the picker.
    char base[512], key[256], err[256];
    if (n < max && cloud_config(base, sizeof base, key, sizeof key) == 0) {
        char **ids = NULL;
        int nc = cloud_model_ids(base, key, &ids, err, sizeof err);
        if (nc > 0) {
            for (int i = 0; i < nc && n < max; i++) {
                RemoteInfo info;
                memset(&info, 0, sizeof info);
                if (snprintf(info.url, sizeof info.url, "cloud://%s", ids[i]) >= (int)sizeof info.url)
                    continue;
                if (snprintf(info.model, sizeof info.model, "%s", ids[i]) >= (int)sizeof info.model)
                    continue;
                info.ctx = cloud_ctx(ids[i]);
                int dup = 0;
                for (int j = 0; j < n; j++)
                    if (!strcmp(out[j].url, info.url)) { dup = 1; break; }
                if (!dup) out[n++] = info;
            }
            model_ids_free(ids, nc);
        }
    }
    return n;
}

// ---- remote object --------------------------------------------------------

static int hist_reserve(Remote *r, size_t add) {
    if (r->hist_n + add + 1 <= r->hist_cap) return 0;
    size_t nc = r->hist_cap ? r->hist_cap : 4096;
    while (nc < r->hist_n + add + 1) nc *= 2;
    char *p = realloc(r->hist, nc);
    if (!p) return -1;
    r->hist = p;
    r->hist_cap = nc;
    return 0;
}

static int hist_add(Remote *r, const char *s, size_t n) {
    if (hist_reserve(r, n)) return -1;
    if (n) memcpy(r->hist + r->hist_n, s, n);
    r->hist_n += n;
    r->hist[r->hist_n] = 0;
    return 0;
}

Remote *remote_open(const char *url, char *err, size_t errcap) {
    RemoteInfo info;
    if (remote_probe(url, &info, err, errcap)) return NULL;
    Remote *r = calloc(1, sizeof *r);
    if (!r) { if (err) snprintf(err, errcap, "out of memory"); return NULL; }
    snprintf(r->url, sizeof r->url, "%s", info.url);
    snprintf(r->model, sizeof r->model, "%s", info.model);
    r->ctx = info.ctx;
    if (!strncmp(url, "cloud://", 8)) {
        r->openai = 1;
        if (cloud_config(r->base, sizeof r->base, r->key, sizeof r->key) != 0) {
            free(r);
            if (err) snprintf(err, errcap, "cannot resolve cloud gateway URL");
            return NULL;
        }
    } else {
        (void)parse_url(r->url, r->host, sizeof r->host, r->port, sizeof r->port,
                        &(int){0});
    }
    return r;
}

void remote_close(Remote *r) {
    if (!r) return;
    free(r->hist);
    free(r);
}

const char *remote_url(const Remote *r) { return r ? r->url : ""; }
const char *remote_model(const Remote *r) { return r ? r->model : ""; }
int remote_ctx(const Remote *r) { return r ? r->ctx : 0; }
int remote_pos(const Remote *r) { return r ? r->pos : 0; }

void remote_reset(Remote *r) {
    if (!r) return;
    r->hist_n = 0;
    if (r->hist) r->hist[0] = 0;
    r->pos = 0;
}

static int estimate_tokens(const char *text) {
    size_t n = text ? strlen(text) : 0;
    if (n == 0) return 0;
    return (int)((n + 2) / 3);
}

int remote_token_count(Remote *r, const char *text) {
    if (!r) return -1;
    if (r->openai) return estimate_tokens(text);
    int n = 0;
    char err[128];
    if (remote_tokenize_raw(r->url, text ? text : "", &n, err, sizeof err)) return -1;
    return n;
}

int remote_set_history(Remote *r, const char *prompt) {
    if (!r) return -1;
    size_t n = prompt ? strlen(prompt) : 0;
    if (hist_reserve(r, n)) return -1;
    if (n) memcpy(r->hist, prompt, n);
    r->hist_n = n;
    r->hist[n] = 0;
    int t = remote_token_count(r, r->hist);
    r->pos = t > 0 ? t : 0;
    return t;
}

// ---- OpenAI-compatible cloud requests -------------------------------------
//
// Cloud history is still kept as the ChatML transcript the local backends
// share (chat_prompt renders it the same way for every remote engine), then
// converted to an OpenAI messages array for each request. The conversion is
// lossless for role/content pairs; the trailing assistant generation prompt
// is dropped and reasoning blocks are removed from assistant history.

static char *strip_think_alloc(const char *s, size_t n) {
    static const char open[] = "<think>";
    static const char close[] = "</think>";
    char *buf = malloc(n + 1);
    if (!buf) return NULL;
    size_t k = 0;
    const char *p = s, *e = s + n;
    while (p < e) {
        if (e - p >= 7 && !memcmp(p, open, 7)) {
            const char *hit = strstr(p + 7, close);
            if (!hit || hit >= e) break;
            p = hit + 8;
            continue;
        }
        buf[k++] = *p++;
    }
    size_t a = 0, b = k;
    while (a < b && (buf[a] == '\n' || buf[a] == '\r' || buf[a] == ' ' || buf[a] == '\t')) a++;
    while (b > a && (buf[b - 1] == '\n' || buf[b - 1] == '\r' ||
                     buf[b - 1] == ' ' || buf[b - 1] == '\t')) b--;
    memmove(buf, buf + a, b - a);
    buf[b - a] = 0;
    return buf;
}

static int cloud_messages_json(Sb *out, const char *hist) {
    sb_add(out, "[", 1);
    int n = 0;
    const char *p = hist ? hist : "";
    for (;;) {
        const char *start = strstr(p, "<|im_start|>");
        if (!start) break;
        p = start + 12;
        const char *nl = strchr(p, '\n');
        if (!nl) break;
        size_t rl = (size_t)(nl - p);
        if (rl && p[rl - 1] == '\r') rl--;
        char role[32];
        if (rl == 0 || rl >= sizeof role) break;
        memcpy(role, p, rl);
        role[rl] = 0;
        if (strcmp(role, "system") && strcmp(role, "user") &&
            strcmp(role, "assistant") && strcmp(role, "tool"))
            break;
        const char *c = nl + 1;
        const char *end = strstr(c, "<|im_end|>");
        const char *next = strstr(c, "<|im_start|>");
        int complete = 1;
        const char *ce = end;
        if (!ce || (next && next < ce)) { ce = next; complete = 0; }
        if (!ce) ce = c + strlen(c);
        if (!complete) {
            // Final assistant generation prompt (or an interrupted turn):
            // nothing to send from it.
            break;
        }
        size_t clen = (size_t)(ce - c);
        if (clen && c[clen - 1] == '\r') clen--;
        char *clean = NULL;
        const char *cp = c;
        size_t cn = clen;
        if (!strcmp(role, "assistant")) {
            clean = strip_think_alloc(c, clen);
            if (clean) { cp = clean; cn = strlen(clean); }
        }
        if (n++) sb_add(out, ",", 1);
        sb_add(out, "{\"role\":", 8);
        sb_json(out, role);
        sb_add(out, ",\"content\":", 11);
        sb_json_n(out, cp, cn);
        sb_add(out, "}", 1);
        free(clean);
        p = end ? end + 10 : ce;
        if (end) {
            if (*p == '\r' && p[1] == '\n') p += 2;
            else if (*p == '\n') p++;
        }
    }
    sb_add(out, "]", 1);
    return n > 0 ? 0 : -1;
}

typedef struct {
    char name[128];
    Sb args;
} CloudCall;

static void cloud_calls_free(CloudCall *v, int n) {
    for (int i = 0; i < n; i++) sb_free(&v[i].args);
}

static int cloud_sse_event(const char *js, int *final, Sb *content,
                           RemoteSink sink, void *ud, int *first_seen,
                           double *ttfb, long long t0,
                           int *usage_pt, int *usage_gt,
                           int *usage_out, int *usage_in,
                           CloudCall *calls, int ncalls,
                           char *err, size_t errcap) {
    Cur root = { js, js + strlen(js) }, v;
    if (c_member(root, "error", &v)) {
        char *m = c_str(&v);
        if (!m) {
            Cur ev;
            if (c_member(v, "message", &ev)) m = c_str(&ev);
            if (!m && c_member(v, "detail", &ev)) m = c_str(&ev);
        }
        if (!m) {
            size_t rn = (size_t)(v.e - v.p);
            if (rn > 160) rn = 160;
            snprintf(err, errcap, "cloud gateway error: %.*s", (int)rn, v.p);
        } else {
            snprintf(err, errcap, "cloud gateway: %s", m);
            free(m);
        }
        return -1;
    }
    if (c_member(root, "usage", &v)) {
        Cur u;
        if (c_member(v, "prompt_tokens", &u)) *usage_pt = (int)cur_ll(u);
        if (c_member(v, "completion_tokens", &u)) *usage_gt = (int)cur_ll(u);
        if (*usage_pt > 0) *usage_out = 1;
        if (*usage_gt > 0) *usage_in = 1;
    }
    Cur choices, choice;
    if (!c_member(root, "choices", &choices)) return 0;
    if (c_arr_next(&choices, &choice) != 1) return 0;
    Cur d = {0}, seg;
    int has_body = c_member(choice, "delta", &d) || c_member(choice, "message", &d);
    if (has_body) {
        if (c_member(d, "content", &seg)) {
            char *s = c_str(&seg);
            if (s) {
                size_t len = strlen(s);
                if (len) {
                    if (!*first_seen && ttfb) {
                        *first_seen = 1;
                        *ttfb = (double)(now_ms() - t0);
                    }
                    sb_add(content, s, len);
                    if (sink && sink(ud, s, len)) { free(s); return 1; }
                }
                free(s);
            }
        }
    }
    // OpenAI tool calls are admitted by OFM only when the request declared
    // tools. Accumulate their JSON arguments and replay them in Qwen's XML
    // dialect below, so chat's existing agent loop can execute them.
    if (has_body && c_member(d, "tool_calls", &seg)) {
        Cur item;
        while (c_arr_next(&seg, &item) == 1) {
            Cur iv, fv, sv;
            int idx = -1;
            if (c_member(item, "index", &iv)) idx = (int)cur_ll(iv);
            if (idx < 0 || idx >= ncalls) continue;
            if (c_member(item, "function", &fv)) {
                if (c_member(fv, "name", &sv)) {
                    char *nm = c_str(&sv);
                    if (nm) {
                        const char *local = !strcmp(nm, "read") ? "read_file"
                                          : !strcmp(nm, "shell") ? "run_command" : nm;
                        snprintf(calls[idx].name, sizeof calls[idx].name, "%s", local);
                        free(nm);
                    }
                }
                if (c_member(fv, "arguments", &sv)) {
                    char *part = c_str(&sv);
                    if (part) { sb_add(&calls[idx].args, part, strlen(part)); free(part); }
                }
            }
        }
    }
    if (c_member(choice, "finish_reason", &seg)) {
        c_ws(&seg);
        if (seg.p < seg.e && *seg.p != 'n') *final = 1;
    }
    return 0;
}
static int sse_process(Remote *r, const char *line, int *final,
                       Sb *content, RemoteSink sink, void *ud,
                       int *predicted, int *evaluated,
                       double *prompt_ms, double *pred_ms,
                       int *first_seen, long long t0,
                       double *ttfb) {
    if (strncmp(line, "data:", 5)) return 0;
    const char *js = line + 5;
    while (*js == ' ') js++;
    if (!strcmp(js, "[DONE]")) { *final = 1; return 0; }
    Cur root = { js, js + strlen(js) };
    Cur v;
    if (c_member(root, "content", &v)) {
        char *s = c_str(&v);
        if (s) {
            size_t n = strlen(s);
            if (n) {
                if (!*first_seen) {
                    *first_seen = 1;
                    if (ttfb) *ttfb = (double)(now_ms() - t0);
                }
                sb_add(content, s, n);
                if (sink && sink(ud, s, n)) { free(s); return 1; }
            }
            free(s);
        }
    }
    if (c_member(root, "tokens_predicted", &v)) *predicted = (int)cur_ll(v);
    if (c_member(root, "tokens_evaluated", &v)) *evaluated = (int)cur_ll(v);
    if (c_member(root, "timings", &v)) {
        Cur t;
        if (c_member(v, "prompt_ms", &t)) *prompt_ms = cur_double(t);
        if (c_member(v, "predicted_ms", &t)) *pred_ms = cur_double(t);
    }
    if (c_member(root, "stop", &v) && cur_bool(v)) *final = 1;
    return 0;
}

static void hist_rollback(Remote *r, size_t old_n) {
    r->hist_n = old_n;
    if (r->hist) r->hist[old_n] = 0;
}

static int cloud_generate_request(Remote *r, size_t old_n, int full_tokens,
                                  int npred, float temp, float top_p,
                                  RemoteSink sink, void *ud,
                                  char **content, int *ptok, int *gtok,
                                  double *pms, double *gms, double *ttfb,
                                  char *err, size_t errcap) {
    char host[128], port[16], prefix[256], path[768], auth[512];
    if (parse_base_url(r->base, host, sizeof host, port, sizeof port,
                       prefix, sizeof prefix) != 0) {
        snprintf(err, errcap, "bad cloud gateway URL");
        hist_rollback(r, old_n);
        return -1;
    }
    if (snprintf(path, sizeof path, "%s/chat/completions", prefix) >= (int)sizeof path) {
        snprintf(err, errcap, "cloud URL path too long");
        hist_rollback(r, old_n);
        return -1;
    }
    Sb req = {0};
    sb_add(&req, "{\"model\":", 9);
    sb_json(&req, r->model);
    sb_add(&req, ",\"messages\":", 12);
    if (cloud_messages_json(&req, r->hist) != 0) {
        snprintf(err, errcap, "cloud transcript is empty");
        sb_free(&req);
        hist_rollback(r, old_n);
        return -1;
    }
    /* Declare tool names for OpenAI-compatible gateways (OFM admits calls
       only for declared tools). The full schema already lives in the prompt. */
    {
        const char *ts = r->hist ? strstr(r->hist, "<tools>\n") : NULL;
        const char *te = ts ? strstr(ts, "\n</tools>") : NULL;
        if (ts && te && te > ts) {
            ts += 8;
            sb_add(&req, ",\"tool_choice\":\"auto\",\"tools\":[", 31);
            sb_add(&req, OFM_READ_TOOL, sizeof OFM_READ_TOOL - 1);
            sb_add(&req, ",", 1);
            sb_add(&req, OFM_SHELL_TOOL, sizeof OFM_SHELL_TOOL - 1);
            int nt = 2;
            const char *p = ts;
            while (p < te) {
                const char *nl = memchr(p, '\n', (size_t)(te - p));
                size_t ln = nl ? (size_t)(nl - p) : (size_t)(te - p);
                const char *nm = NULL;
                if (ln > 10 && p[0] == '{') {
                    const char *k = memmem(p, ln, "\"name\":\"", 8);
                    if (k) {
                        nm = k + 8;
                        const char *qe = memchr(nm, '\"', (size_t)((p + ln) - nm));
                        if (qe && qe > nm) {
                            if (nt++) sb_add(&req, ",", 1);
                            sb_add(&req, "{\"type\":\"function\",\"function\":{\"name\":\"", 39);
                            sb_add(&req, nm, (size_t)(qe - nm));
                            sb_add(&req, "\"}}", 3);
                        }
                    }
                }
                if (!nl) break;
                p = nl + 1;
            }
            sb_add(&req, "]", 1);
        }
    }
    sb_addf(&req, ",\"stream\":true,\"temperature\":%.4f", temp);
    if (top_p > 0.0f && top_p < 0.9999f) sb_addf(&req, ",\"top_p\":%.4f", top_p);
    if (npred > 0) sb_addf(&req, ",\"max_tokens\":%d", npred);
    sb_add(&req, "}", 1);
    cloud_auth_header(r->key, auth, sizeof auth);

    Hr h;
    int status = 0;
    long long t0 = now_ms();
    if (http_start(host, port, "POST", path, auth, req.p, req.n, 600000,
                   &h, &status, err, errcap)) {
        sb_free(&req);
        hist_rollback(r, old_n);
        return -1;
    }
    sb_free(&req);

    Sb sse = {0}, out = {0};
    char tmp[8192];
    int final = 0, first = 0, aborted = 0, stream_err = 0;
    int up = 0, ug = 0, has_up = 0, has_ug = 0;
    CloudCall calls[16];
    memset(calls, 0, sizeof calls);
    double t_first = -1;
    for (;;) {
        int n = body_read(&h, tmp, sizeof tmp);
        if (n < 0) break;
        if (n == 0) break;
        if (sb_add(&sse, tmp, (size_t)n)) { stream_err = 1; break; }
        for (;;) {
            char ln[65536];
            if (!sb_getline(&sse, ln, sizeof ln)) break;
            const char *js = NULL;
            if (!strncmp(ln, "data:", 5)) {
                js = ln + 5;
                while (*js == ' ') js++;
                if (!strcmp(js, "[DONE]")) { final = 1; break; }
                if (*js != '{') continue;
            } else if (ln[0] == '{') {
                js = ln;
            } else {
                continue;
            }
            int rc = cloud_sse_event(js, &final, &out, sink, ud, &first,
                                     &t_first, t0, &up, &ug, &has_up, &has_ug,
                                     calls, 16, err, errcap);
            if (rc < 0) { stream_err = 1; break; }
            if (rc > 0) { aborted = 1; break; }
            if (final) break;
        }
        if (stream_err || aborted || final) break;
        if (g_interrupt && *g_interrupt) { aborted = 1; break; }
    }
    close(h.fd);
    sb_free(&sse);

    if (stream_err) {
        if (!err[0]) snprintf(err, errcap, "cloud gateway stream error");
        cloud_calls_free(calls, 16);
        sb_free(&out);
        hist_rollback(r, old_n);
        return -1;
    }
    if (out.n == 0 && !final && !aborted) {
        snprintf(err, errcap, "cloud gateway closed the stream");
        cloud_calls_free(calls, 16);
        sb_free(&out);
        hist_rollback(r, old_n);
        return -1;
    }
    // Replay native OpenAI tool calls in the Qwen dialect chat understands.
    for (int i = 0; i < 16; i++) {
        if (!calls[i].name[0]) continue;
        char *txt = NULL;
        if (chat_render_tool_call(&txt, calls[i].name,
                                  calls[i].args.p ? calls[i].args.p : "{}") != 0)
            continue;
        if (out.n && out.p[out.n - 1] != '\n') {
            sb_add(&out, "\n", 1);
            if (sink) sink(ud, "\n", 1);
        }
        size_t n = strlen(txt);
        sb_add(&out, txt, n);
        if (sink) sink(ud, txt, n);
        free(txt);
    }
    cloud_calls_free(calls, 16);
    if (hist_add(r, out.p ? out.p : "", out.n) ||
        hist_add(r, "<|im_end|>", 10)) {
        snprintf(err, errcap, "out of memory");
        sb_free(&out);
        hist_rollback(r, old_n);
        return -1;
    }
    r->pos = estimate_tokens(r->hist);
    double wall = (double)(now_ms() - t0);
    if (content) *content = out.p ? out.p : strdup("");
    else sb_free(&out);
    if (ptok) *ptok = has_up && up > 0 ? up : full_tokens;
    if (gtok) *gtok = has_ug && ug > 0 ? ug : estimate_tokens(out.p);
    if (pms) *pms = t_first >= 0 ? t_first : wall;
    if (gms) *gms = wall - (t_first > 0 ? t_first : 0);
    if (ttfb) *ttfb = t_first;
    return 0;
}

int remote_generate(Remote *r, const char *prompt_chunk, int npred,
                    float temp, int top_k, float top_p, float min_p,
                    float repeat_penalty, int repeat_last, uint64_t seed,
                    RemoteSink sink, void *ud,
                    char **content, int *ptok, int *gtok,
                    double *pms, double *gms, double *ttfb,
                    char *err, size_t errcap) {
    char ebuf[256];
    if (!err) { err = ebuf; errcap = sizeof ebuf; }
    err[0] = 0;
    if (!r) return -1;
    size_t old_n = r->hist_n;
    if (hist_add(r, prompt_chunk ? prompt_chunk : "", strlen(prompt_chunk ? prompt_chunk : ""))) {
        if (err) snprintf(err, errcap, "out of memory");
        return -1;
    }
    int full_tokens = remote_token_count(r, r->hist);
    if (full_tokens < 0) full_tokens = 0;
    r->pos = full_tokens;

    if (r->openai)
        return cloud_generate_request(r, old_n, full_tokens, npred, temp, top_p,
                                      sink, ud, content, ptok, gtok,
                                      pms, gms, ttfb, err, errcap);

    Sb req = {0};
    sb_add(&req, "{\"prompt\":", 10);
    sb_json(&req, r->hist);
    sb_addf(&req, ",\"n_predict\":%d,\"temperature\":%.4f,\"top_k\":%d,"
                  "\"top_p\":%.4f,\"min_p\":%.4f,\"repeat_penalty\":%.4f,"
                  "\"repeat_last_n\":%d,\"seed\":%llu,\"stream\":true,"
                  "\"cache_prompt\":true,\"id_slot\":0,"
                  "\"stop\":[\"<|im_end|>\",\"<|endoftext|>\"]",
            npred > 0 ? npred : -1, temp, top_k, top_p, min_p,
            repeat_penalty, repeat_last, (unsigned long long)seed);
    sb_add(&req, "}", 1);

    char host[128], port[16];
    int tls = 0;
    if (parse_url(r->url, host, sizeof host, port, sizeof port, &tls) || tls) {
        if (err) snprintf(err, errcap, "bad engine URL");
        sb_free(&req);
        r->hist_n = old_n;
        if (r->hist) r->hist[old_n] = 0;
        return -1;
    }
    Hr h;
    int status = 0;
    long long t0 = now_ms();
    if (http_start(host, port, "POST", "/completion", NULL, req.p, req.n, 600000,
                   &h, &status, err, errcap)) {
        sb_free(&req);
        r->hist_n = old_n;
        if (r->hist) r->hist[old_n] = 0;
        return -1;
    }
    sb_free(&req);

    Sb sse = {0}, out = {0};
    char tmp[8192];
    int final = 0, first = 0, aborted = 0;
    int predicted = 0, evaluated = 0;
    double prompt_ms = -1, pred_ms = -1, t_first = -1;
    for (;;) {
        int n = body_read(&h, tmp, sizeof tmp);
        if (n < 0) break;
        if (n == 0) break;
        if (sb_add(&sse, tmp, (size_t)n)) break;
        for (;;) {
            char ln[8192];
            if (!sb_getline(&sse, ln, sizeof ln)) break;
            if (sse_process(r, ln, &final, &out, sink, ud, &predicted,
                            &evaluated, &prompt_ms, &pred_ms, &first, t0,
                            &t_first)) {
                aborted = 1;
                break;
            }
            if (final) break;
        }
        if (aborted || final) break;
        if (g_interrupt && *g_interrupt) { aborted = 1; break; }
    }
    close(h.fd);
    sb_free(&sse);

    if (out.n == 0 && !final && !aborted) {
        snprintf(err, errcap, "engine closed the stream");
        sb_free(&out);
        r->hist_n = old_n;
        if (r->hist) r->hist[old_n] = 0;
        return -1;
    }
    if (hist_add(r, out.p ? out.p : "", out.n) ||
        hist_add(r, "<|im_end|>", 10)) {
        snprintf(err, errcap, "out of memory");
        sb_free(&out);
        r->hist_n = old_n;
        if (r->hist) r->hist[old_n] = 0;
        return -1;
    }
    int after = remote_token_count(r, r->hist);
    r->pos = after > 0 ? after : r->pos + (int)(out.n / 3);

    if (content) *content = out.p ? out.p : strdup("");
    else sb_free(&out);
    if (ptok) *ptok = full_tokens;
    if (gtok) *gtok = predicted > 0 ? predicted : (int)(out.n / 3);
    if (pms) *pms = prompt_ms >= 0 ? prompt_ms : (t_first >= 0 ? t_first : 0);
    if (gms) *gms = pred_ms >= 0 ? pred_ms : (double)(now_ms() - t0) - (t_first > 0 ? t_first : 0);
    if (ttfb) *ttfb = t_first;
    return 0;
}
