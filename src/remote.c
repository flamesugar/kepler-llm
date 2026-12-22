// remote.c — llama.cpp server client (HTTP only, localhost in practice).
#include "remote.h"
#include "chat.h"
#include "clocksub.h"
#include "kl_util.h"
#include "kl_json.h"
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
#include "remote_internal.h"

volatile sig_atomic_t *rm_interrupt;

void remote_set_interrupt(volatile sig_atomic_t *flag) { rm_interrupt = flag; }

// ---- HTTP -----------------------------------------------------------------

static int wait_fd(int fd, short ev, long long deadline) {
    for (;;) {
        // Ctrl+C / Esc / spoken stop sets the shared interrupt flag while the
        // HTTP read may be blocked for a long prefill. Wake up regularly and
        // close the socket so the server can abort the request too.
        if (rm_interrupt && *rm_interrupt) return -1;
        long long left = deadline - kllm_mono_ms();
        if (left <= 0) return -1;
        struct pollfd p = { fd, ev, 0 };
        int step = left > 200 ? 200 : (int)left;
        int r = poll(&p, 1, step);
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
            if (wait_fd(h->fd, POLLIN, kllm_mono_ms() + h->idle_ms)) return -1;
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
            h->last_ms = kllm_mono_ms();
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
int rm_parse_base_url(const char *url, char *host, size_t hcap,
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
        long long left = deadline - kllm_mono_ms();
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
        kl_buf_addf(&req, "%s %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n",
                method, path, host, port);
        if (headers && *headers) kl_buf_add(&req, headers, strlen(headers));
        if (blen || body)
            kl_buf_addf(&req, "Content-Type: application/json\r\nContent-Length: %zu\r\n", blen);
        kl_buf_add(&req, "\r\n", 2);
        if (blen && body) kl_buf_add(&req, body, blen);
    } else {
        // A no-arg GET: the orderly half-close guarantees the server sees the
        // request end, and read_line_h keeps any bytes that came with it.
        kl_buf_addf(&req, "GET %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n"
                      "Accept-Encoding: identity\r\n", path, host, port);
        if (headers && *headers) kl_buf_add(&req, headers, strlen(headers));
        kl_buf_add(&req, "\r\n", 2);
    }
    int rc = send_all_fd(h->fd, req.p, req.n, h->deadline);
    kl_buf_free(&req);
    if (rc) return -1;
    if (!strcmp(method, "GET")) shutdown(h->fd, SHUT_WR);
    return 0;
}

int rm_http_start(const char *host, const char *port, const char *method,
                      const char *path, const char *headers, const char *body, size_t blen,
                      int timeout_ms, Hr *h, int *status, char *err, size_t errcap) {
    memset(h, 0, sizeof *h);
    h->fd = -1;
    h->deadline = kllm_mono_ms() + timeout_ms;
    // Headers can arrive only after a long prompt evaluation, so the first
    // read gets the full timeout; the body then uses a short idle cap.
    h->idle_ms = timeout_ms;
    h->last_ms = kllm_mono_ms();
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
    h->last_ms = kllm_mono_ms();
    if (st != 200) {
        Sb e = {0};
        char tmp[2048];
        int n;
        while (e.n < 2000 && (n = rm_body_read(h, tmp, sizeof tmp)) > 0)
            kl_buf_add(&e, tmp, (size_t)n);
        snprintf(err, errcap, "HTTP %d: %.300s", st, e.p ? e.p : "");
        kl_buf_free(&e);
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
        h->last_ms = kllm_mono_ms();
        out += r;
        n -= (size_t)r;
    }
    return 0;
}

int rm_body_read(Hr *h, char *buf, size_t cap) {
    if (h->done) return 0;
    h->last_ms = kllm_mono_ms();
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
            h->last_ms = kllm_mono_ms();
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

int rm_read_body_all(Hr *h, char **out, size_t *on) {
    Sb b = {0};
    char tmp[8192];
    for (;;) {
        int n = rm_body_read(h, tmp, sizeof tmp);
        if (n < 0) { kl_buf_free(&b); return -1; }
        if (n == 0) break;
        if (b.n + (size_t)n > REMOTE_MAX_BODY) { kl_buf_free(&b); return -1; }
        kl_buf_add(&b, tmp, (size_t)n);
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
    if (rm_http_start(host, port, method, path, headers, body, blen, timeout_ms,
                   &h, &status, err, errcap))
        return -1;
    int rc = rm_read_body_all(&h, resp, rn);
    close(h.fd);
    if (rc) snprintf(err, errcap, "read failed");
    return rc;
}

int remote_tokenize(Remote *r, const char *text, int **ids_out, int *n_out) {
    if (ids_out) *ids_out = NULL;
    if (n_out) *n_out = 0;
    if (!r || !ids_out || !n_out || r->openai) return -1;
    Sb req = {0};
    kl_buf_add(&req, "{\"content\":", 11);
    rm_sb_json(&req, text ? text : "");
    if (r->model[0]) {
        kl_buf_add(&req, ",\"model\":", 9);
        rm_sb_json(&req, r->model);
    }
    kl_buf_add(&req, "}", 1);
    char host[128], port[16];
    int tls = 0;
    if (parse_url(r->url, host, sizeof host, port, sizeof port, &tls) || tls) {
        kl_buf_free(&req);
        return -1;
    }
    Hr h;
    int status = 0;
    char err[256];
    if (rm_http_start(host, port, "POST", "/tokenize", NULL, req.p, req.n, 15000,
                      &h, &status, err, sizeof err)) {
        kl_buf_free(&req);
        return -1;
    }
    kl_buf_free(&req);
    char *resp = NULL;
    size_t rn = 0;
    int rc = rm_read_body_all(&h, &resp, &rn);
    close(h.fd);
    if (rc) return -1;
    KlJsonCur root = { resp, resp + rn };
    KlJsonCur v, e;
    if (kl_json_member(root, "eos_token_id", &v))
        r->eos = (int)kl_json_ll(v);
    if (!kl_json_member(root, "tokens", &v)) { free(resp); return -1; }
    int cap = 64, n = 0;
    int *ids = malloc(sizeof(int) * (size_t)cap);
    if (!ids) { free(resp); return -1; }
    while (kl_json_arr_next(&v, &e) == 1) {
        if (n == cap) {
            cap *= 2;
            int *ni = realloc(ids, sizeof(int) * (size_t)cap);
            if (!ni) { free(ids); free(resp); return -1; }
            ids = ni;
        }
        ids[n++] = (int)kl_json_ll(e);
    }
    free(resp);
    *ids_out = ids;
    *n_out = n;
    return 0;
}

int remote_eos(const Remote *r) { return r ? r->eos : -1; }

int remote_tokenize_raw(const char *url, const char *text, int *count,
                        char *err, size_t errcap) {
    Sb req = {0};
    kl_buf_add(&req, "{\"content\":", 11);
    rm_sb_json(&req, text);
    kl_buf_add(&req, "}", 1);
    char *resp = NULL;
    size_t rn = 0;
    int rc = http_json(url, "POST", "/tokenize", NULL, req.p, req.n, 15000,
                       &resp, &rn, err, errcap);
    kl_buf_free(&req);
    if (rc) return -1;
    KlJsonCur root = { resp, resp + rn };
    KlJsonCur v, e;
    if (!kl_json_member(root, "tokens", &v)) {
        free(resp);
        snprintf(err, errcap, "tokenize: no token array");
        return -1;
    }
    int n = 0;
    while (kl_json_arr_next(&v, &e) == 1) n++;
    free(resp);
    *count = n;
    return 0;
}

// ---- probe / discovery ----------------------------------------------------

static int parse_props(const char *body, size_t n, RemoteInfo *out) {
    KlJsonCur root = { body, body + n };
    KlJsonCur v;
    out->ctx = 0;
    out->model[0] = 0;
    if (kl_json_member(root, "n_ctx", &v)) out->ctx = (int)kl_json_ll(v);
    if (kl_json_member(root, "model_path", &v)) {
        char *s = kl_json_str(&v);
        if (s) { snprintf(out->model, sizeof out->model, "%s", s); free(s); }
    }
    if (!out->model[0] && kl_json_member(root, "model_alias", &v)) {
        char *s = kl_json_str(&v);
        if (s) { snprintf(out->model, sizeof out->model, "%s", s); free(s); }
    }
    if (!out->ctx && kl_json_member(root, "default_generation_settings", &v)) {
        KlJsonCur d;
        if (kl_json_member(v, "n_ctx", &d)) out->ctx = (int)kl_json_ll(d);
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
        if (rm_cloud_config(base, sizeof base, key, sizeof key) != 0) {
            snprintf(err, errcap, "cannot resolve cloud gateway URL");
            return -1;
        }
        if (rm_cloud_has_model(base, key, model, err, errcap) != 0) return -1;
        snprintf(out->url, sizeof out->url, "%s", url);
        snprintf(out->model, sizeof out->model, "%s", model);
        out->ctx = rm_cloud_ctx(model);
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
    if (n < max && rm_cloud_config(base, sizeof base, key, sizeof key) == 0) {
        char **ids = NULL;
        int nc = rm_cloud_model_ids(base, key, &ids, err, sizeof err);
        if (nc > 0) {
            for (int i = 0; i < nc && n < max; i++) {
                RemoteInfo info;
                memset(&info, 0, sizeof info);
                if (snprintf(info.url, sizeof info.url, "cloud://%s", ids[i]) >= (int)sizeof info.url)
                    continue;
                if (snprintf(info.model, sizeof info.model, "%s", ids[i]) >= (int)sizeof info.model)
                    continue;
                info.ctx = rm_cloud_ctx(ids[i]);
                int dup = 0;
                for (int j = 0; j < n; j++)
                    if (!strcmp(out[j].url, info.url)) { dup = 1; break; }
                if (!dup) out[n++] = info;
            }
            rm_model_ids_free(ids, nc);
        }
    }
    return n;
}

// ---- remote object --------------------------------------------------------

Remote *remote_open(const char *url, char *err, size_t errcap) {
    RemoteInfo info;
    if (remote_probe(url, &info, err, errcap)) return NULL;
    Remote *r = calloc(1, sizeof *r);
    if (!r) { if (err) snprintf(err, errcap, "out of memory"); return NULL; }
    snprintf(r->url, sizeof r->url, "%s", info.url);
    snprintf(r->model, sizeof r->model, "%s", info.model);
    r->ctx = info.ctx;
    r->eos = -1;
    if (!strncmp(url, "cloud://", 8)) {
        r->openai = 1;
        if (rm_cloud_config(r->base, sizeof r->base, r->key, sizeof r->key) != 0) {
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

int remote_token_count(Remote *r, const char *text) {
    if (!r) return -1;
    if (r->openai) return rm_estimate_tokens(text);
    int *ids = NULL, n = 0;
    if (remote_tokenize(r, text, &ids, &n)) return -1;
    free(ids);
    return n;
}

int remote_set_history(Remote *r, const char *prompt) {
    if (!r) return -1;
    size_t n = prompt ? strlen(prompt) : 0;
    if (rm_hist_reserve(r, n)) return -1;
    if (n) memcpy(r->hist, prompt, n);
    r->hist_n = n;
    r->hist[n] = 0;
    int t = remote_token_count(r, r->hist);
    r->pos = t > 0 ? t : 0;
    return t;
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
    KlJsonCur root = { js, js + strlen(js) };
    KlJsonCur v;
    if (kl_json_member(root, "content", &v)) {
        char *s = kl_json_str(&v);
        if (s) {
            size_t n = strlen(s);
            if (n) {
                if (!*first_seen) {
                    *first_seen = 1;
                    if (ttfb) *ttfb = (double)(kllm_mono_ms() - t0);
                }
                kl_buf_add(content, s, n);
                if (sink && sink(ud, s, n)) { free(s); return 1; }
            }
            free(s);
        }
    }
    if (kl_json_member(root, "tokens_predicted", &v)) *predicted = (int)kl_json_ll(v);
    if (kl_json_member(root, "tokens_evaluated", &v)) *evaluated = (int)kl_json_ll(v);
    if (kl_json_member(root, "timings", &v)) {
        KlJsonCur t;
        if (kl_json_member(v, "prompt_ms", &t)) *prompt_ms = kl_json_double(t);
        if (kl_json_member(v, "predicted_ms", &t)) *pred_ms = kl_json_double(t);
    }
    if (kl_json_member(root, "stop", &v) && kl_json_bool(v)) *final = 1;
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
    if (rm_hist_add(r, prompt_chunk ? prompt_chunk : "", strlen(prompt_chunk ? prompt_chunk : ""))) {
        if (err) snprintf(err, errcap, "out of memory");
        return -1;
    }
    int full_tokens = remote_token_count(r, r->hist);
    if (full_tokens < 0) full_tokens = 0;
    r->pos = full_tokens;

    if (r->openai)
        return rm_cloud_generate_request(r, old_n, full_tokens, npred, temp, top_p,
                                      sink, ud, content, ptok, gtok,
                                      pms, gms, ttfb, err, errcap);

    Sb req = {0};
    kl_buf_add(&req, "{\"prompt\":", 10);
    rm_sb_json(&req, r->hist);
    if (r->model[0]) {
        kl_buf_add(&req, ",\"model\":", 9);
        rm_sb_json(&req, r->model);
    }
    kl_buf_addf(&req, ",\"n_predict\":%d,\"temperature\":%.4f,\"top_k\":%d,"
                  "\"top_p\":%.4f,\"min_p\":%.4f,\"repeat_penalty\":%.4f,"
                  "\"repeat_last_n\":%d,\"seed\":%llu,\"stream\":true,"
                  "\"cache_prompt\":true,\"id_slot\":0,"
                  "\"stop\":[\"<|im_end|>\",\"<|endoftext|>\"]",
            npred > 0 ? npred : -1, temp, top_k, top_p, min_p,
            repeat_penalty, repeat_last, (unsigned long long)seed);
    kl_buf_add(&req, "}", 1);

    char host[128], port[16];
    int tls = 0;
    if (parse_url(r->url, host, sizeof host, port, sizeof port, &tls) || tls) {
        if (err) snprintf(err, errcap, "bad engine URL");
        kl_buf_free(&req);
        rm_hist_rollback(r, old_n);
        return -1;
    }
    Hr h;
    int status = 0;
    long long t0 = kllm_mono_ms();
    if (rm_http_start(host, port, "POST", "/completion", NULL, req.p, req.n,
                   120000, &h, &status, err, errcap)) {
        kl_buf_free(&req);
        rm_hist_rollback(r, old_n);
        return -1;
    }
    kl_buf_free(&req);

    Sb sse = {0}, out = {0};
    char tmp[8192];
    int final = 0, first = 0, aborted = 0;
    int predicted = 0, evaluated = 0;
    double prompt_ms = -1, pred_ms = -1, t_first = -1;
    for (;;) {
        int n = rm_body_read(&h, tmp, sizeof tmp);
        if (n < 0) break;
        if (n == 0) break;
        if (kl_buf_add(&sse, tmp, (size_t)n)) break;
        for (;;) {
            char ln[8192];
            if (!rm_sb_getline(&sse, ln, sizeof ln)) break;
            if (sse_process(r, ln, &final, &out, sink, ud, &predicted,
                            &evaluated, &prompt_ms, &pred_ms, &first, t0,
                            &t_first)) {
                aborted = 1;
                break;
            }
            if (final) break;
        }
        if (aborted || final) break;
        if (rm_interrupt && *rm_interrupt) { aborted = 1; break; }
    }
    close(h.fd);
    kl_buf_free(&sse);

    if (out.n == 0 && !final && !aborted) {
        snprintf(err, errcap, "engine closed the stream");
        kl_buf_free(&out);
        rm_hist_rollback(r, old_n);
        return -1;
    }
    if (rm_hist_add(r, out.p ? out.p : "", out.n) ||
        rm_hist_add(r, "<|im_end|>", 10)) {
        snprintf(err, errcap, "out of memory");
        kl_buf_free(&out);
        rm_hist_rollback(r, old_n);
        return -1;
    }
    int after = remote_token_count(r, r->hist);
    r->pos = after > 0 ? after : r->pos + (int)(out.n / 3);

    if (content) *content = out.p ? out.p : strdup("");
    else kl_buf_free(&out);
    if (ptok) *ptok = full_tokens;
    if (gtok) *gtok = predicted > 0 ? predicted : (int)(out.n / 3);
    if (pms) *pms = prompt_ms >= 0 ? prompt_ms : (t_first >= 0 ? t_first : 0);
    if (gms) *gms = pred_ms >= 0 ? pred_ms : (double)(kllm_mono_ms() - t0) - (t_first > 0 ? t_first : 0);
    if (ttfb) *ttfb = t_first;
    return 0;
}

// ---- KV snapshots over the engine API -------------------------------------

static int snap_mode_name(Remote *r, const char *path, char *err, size_t errcap) {
    if (r->openai) {
        snprintf(err, errcap, "snapshot: not supported by cloud models");
        return -1;
    }
    if (!path || !*path) {
        snprintf(err, errcap, "snapshot: missing path");
        return -1;
    }
    (void)r;
    return 0;
}

int remote_snapshot_save(Remote *r, const char *path, int *tokens,
                         char *err, size_t errcap) {
    char ebuf[256];
    if (!err) { err = ebuf; errcap = sizeof ebuf; }
    if (tokens) *tokens = 0;
    if (!r || snap_mode_name(r, path, err, errcap)) return -1;
    Sb req = {0};
    kl_buf_add(&req, "{\"path\":", 8);
    rm_sb_json(&req, path);
    if (r->model[0]) {
        kl_buf_add(&req, ",\"model\":", 9);
        rm_sb_json(&req, r->model);
    }
    kl_buf_add(&req, "}", 1);
    Hr h;
    int status = 0;
    if (rm_http_start(r->host, r->port, "POST", "/api/kepler/snapshot/save", NULL,
                      req.p, req.n, 120000, &h, &status, err, errcap)) {
        kl_buf_free(&req);
        return -1;
    }
    kl_buf_free(&req);
    char *resp = NULL;
    size_t rn = 0;
    int rc = rm_read_body_all(&h, &resp, &rn);
    close(h.fd);
    if (rc) {
        free(resp);
        snprintf(err, errcap, "snapshot save: read failed");
        return -1;
    }
    if (tokens && resp && rn) {
        KlJsonCur root = { resp, resp + rn };
        KlJsonCur tv;
        if (kl_json_member(root, "tokens", &tv)) *tokens = (int)kl_json_ll(tv);
    }
    free(resp);
    return 0;
}

int remote_snapshot_load(Remote *r, const char *path, const int *ids, int nids,
                         int *snap_tokens, char *err, size_t errcap) {
    char ebuf[256];
    if (!err) { err = ebuf; errcap = sizeof ebuf; }
    if (snap_tokens) *snap_tokens = 0;
    if (!r || nids < 0 || (nids > 0 && !ids) ||
        snap_mode_name(r, path, err, errcap)) {
        if (r && !err[0] && nids < 0) snprintf(err, errcap, "snapshot: bad token list");
        return -1;
    }
    Sb req = {0};
    kl_buf_add(&req, "{\"path\":", 8);
    rm_sb_json(&req, path);
    if (r->model[0]) {
        kl_buf_add(&req, ",\"model\":", 9);
        rm_sb_json(&req, r->model);
    }
    kl_buf_s(&req, ",\"ids\":[");
    for (int i = 0; i < nids; i++)
        kl_buf_addf(&req, i ? ",%d" : "%d", ids[i]);
    kl_buf_add(&req, "]}", 2);
    Hr h;
    int status = 0;
    int rc = rm_http_start(r->host, r->port, "POST", "/api/kepler/snapshot/load", NULL,
                           req.p, req.n, 120000, &h, &status, err, errcap);
    kl_buf_free(&req);
    if (rc) return -1;
    char *resp = NULL;
    size_t rn = 0;
    rc = rm_read_body_all(&h, &resp, &rn);
    close(h.fd);
    if (rc) {
        free(resp);
        snprintf(err, errcap, "snapshot load: read failed");
        return -1;
    }
    if (snap_tokens && resp && rn) {
        KlJsonCur root = { resp, resp + rn };
        KlJsonCur tv;
        if (kl_json_member(root, "snapshot_tokens", &tv))
            *snap_tokens = (int)kl_json_ll(tv);
    }
    free(resp);
    return 0;
}
