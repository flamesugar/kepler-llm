// mcp_http.c — Streamable HTTP transport for the MCP client.
#include "mcp_internal.h"
#include "clocksub.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

// ---- streamable HTTP -------------------------------------------------------
// One request per TCP connection (Connection: close). A reply is either a
// plain JSON body or a text/event-stream whose `data:` lines carry JSON-RPC
// messages; both forms are accepted. TLS is deliberately not linked in: a
// local HTTP endpoint (or a local proxy) is the supported setup.

typedef struct {
    int fd;
    char *buf;
    size_t n, pos, cap;
    long deadline;
    int eof;
} Hr;

static int poll_until(int fd, short ev, long deadline) {
    for (;;) {
        long left = deadline - kllm_mono_ms();
        if (left <= 0) return -1;
        struct pollfd p = { fd, ev, 0 };
        int pr = poll(&p, 1, left > 500 ? 500 : (int)left);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) continue;
        if (p.revents & (ev | POLLERR | POLLHUP)) return 0;
        return -1;
    }
}

// Make at least one byte available. Returns 0, or -1 on EOF/error/timeout
// (r->eof is set when the peer closed cleanly).
static int hr_fill(Hr *r) {
    if (r->pos < r->n) return 0;
    if (r->eof) return -1;
    if (r->pos) {
        memmove(r->buf, r->buf + r->pos, r->n - r->pos);
        r->n -= r->pos;
        r->pos = 0;
    }
    for (;;) {
        if (poll_until(r->fd, POLLIN, r->deadline)) return -1;
        if (r->n + 8192 > r->cap) {
            size_t c = (r->n + 8192) * 2;
            char *nb = realloc(r->buf, c);
            if (!nb) return -1;
            r->buf = nb;
            r->cap = c;
        }
        ssize_t got = read(r->fd, r->buf + r->n, r->cap - r->n);
        if (got > 0) { r->n += (size_t)got; return 0; }
        if (got == 0) { r->eof = 1; return -1; }
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        return -1;
    }
}

static int hr_line(Hr *r, char *out, size_t cap) {
    size_t k = 0;
    for (;;) {
        if (r->pos >= r->n && hr_fill(r)) return -1;
        char c = r->buf[r->pos++];
        if (c == '\n') {
            if (k && out[k - 1] == '\r') k--;
            out[k] = 0;
            return 0;
        }
        if (k + 1 < cap) out[k++] = c;
        else return -1;   // a header line this long is not ours
    }
}

static int hr_read_n(Hr *r, char *out, size_t n) {
    size_t done = 0;
    while (done < n) {
        if (r->pos >= r->n && hr_fill(r)) return -1;
        size_t take = r->n - r->pos;
        if (take > n - done) take = n - done;
        memcpy(out + done, r->buf + r->pos, take);
        r->pos += take;
        done += take;
    }
    return 0;
}

static int body_add(char **b, size_t *n, size_t *cap, const char *p, size_t k) {
    if (k > MCP_HTTP_MAX || *n + k > MCP_HTTP_MAX) return -1;
    if (*n + k + 1 > *cap) {
        size_t c = (*n + k + 1) * 2;
        char *nb = realloc(*b, c);
        if (!nb) return -1;
        *b = nb;
        *cap = c;
    }
    memcpy(*b + *n, p, k);
    *n += k;
    (*b)[*n] = 0;
    return 0;
}

static int http_read_body(Hr *r, const char *te, long long clen,
                          char **out, size_t *outn) {
    size_t cap = 4096;
    char *b = malloc(cap);
    *out = NULL;
    *outn = 0;
    if (!b) return -1;
    b[0] = 0;

    if (clen >= 0) {
        if (clen > (long long)MCP_HTTP_MAX) goto fail;
        while (clen > 0) {
            if (r->pos >= r->n && hr_fill(r)) goto fail;
            size_t take = r->n - r->pos;
            if ((long long)take > clen) take = (size_t)clen;
            if (body_add(&b, outn, &cap, r->buf + r->pos, take)) goto fail;
            r->pos += take;
            clen -= (long long)take;
        }
    } else if (te && strcasestr(te, "chunked")) {
        for (;;) {
            char line[128];
            if (hr_line(r, line, sizeof line)) goto fail;
            char *semi = strchr(line, ';');
            if (semi) *semi = 0;
            char *end = NULL;
            unsigned long long sz = strtoull(line, &end, 16);
            if (end == line || sz > MCP_HTTP_MAX) goto fail;
            if (sz == 0) {
                // Trailers, terminated by an empty line.
                while (hr_line(r, line, sizeof line) == 0 && line[0]) {}
                break;
            }
            char *tmp = malloc((size_t)sz);
            if (!tmp) goto fail;
            if (hr_read_n(r, tmp, (size_t)sz)) { free(tmp); goto fail; }
            int bad = body_add(&b, outn, &cap, tmp, (size_t)sz);
            free(tmp);
            if (bad) goto fail;
            char crlf[2];
            if (hr_read_n(r, crlf, 2)) goto fail;
            if (crlf[0] != '\r' || crlf[1] != '\n') goto fail;
        }
    } else {
        // No framing: the body ends when the connection closes.
        for (;;) {
            if (r->pos >= r->n) {
                if (r->eof) break;
                if (hr_fill(r)) {
                    if (r->eof) break;
                    goto fail;
                }
            }
            if (body_add(&b, outn, &cap, r->buf + r->pos, r->n - r->pos)) goto fail;
            r->pos = r->n;
        }
    }
    *out = b;
    return 0;
 fail:
    free(b);
    return -1;
}

typedef struct {
    int status;
    char *ctype;
    char *session;
    char *body;
    size_t blen;
    long long clen;
    char *te;
} HttpReply;

static void http_reply_free(HttpReply *p) {
    free(p->ctype);
    free(p->session);
    free(p->body);
    free(p->te);
    memset(p, 0, sizeof *p);
}

// Read a response. `need_body` skips the body when the server sent no framing
// (a notification normally gets 202 with an empty body and a live socket).
static int http_read_response(Hr *r, int need_body, HttpReply *p, char **err) {
    char line[1024];
    memset(p, 0, sizeof *p);
    p->clen = -1;
    if (hr_line(r, line, sizeof line)) { *err = strdup("no HTTP response"); return -1; }
    if (sscanf(line, "HTTP/%*s %d", &p->status) != 1) {
        *err = kl_asprintf("bad HTTP status line: %.80s", line);
        return -1;
    }
    for (;;) {
        if (hr_line(r, line, sizeof line)) { *err = strdup("HTTP headers ended early"); goto fail; }
        if (!line[0]) break;
        char *colon = strchr(line, ':');
        if (!colon) continue;
        *colon = 0;
        char *v = colon + 1;
        while (*v == ' ' || *v == '\t') v++;
        if (!strcasecmp(line, "content-type")) {
            free(p->ctype); p->ctype = strdup(v);
        } else if (!strcasecmp(line, "content-length")) {
            p->clen = strtoll(v, NULL, 10);
        } else if (!strcasecmp(line, "transfer-encoding")) {
            free(p->te); p->te = strdup(v);
        } else if (!strcasecmp(line, "mcp-session-id")) {
            free(p->session); p->session = strdup(v);
        }
    }
    int framed = p->clen >= 0 || (p->te && strcasestr(p->te, "chunked"));
    if (p->status == 204 || (p->status == 202 && !framed)) need_body = 0;
    if (need_body && framed) {
        if (http_read_body(r, p->te, p->clen, &p->body, &p->blen)) {
            *err = strdup("HTTP body was truncated");
            goto fail;
        }
    }
    return 0;
 fail:
    http_reply_free(p);
    return -1;
}

static int http_connect(Server *s, long deadline, char **err) {
    struct addrinfo hints, *ai = NULL, *a;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    int g = getaddrinfo(s->host, s->port, &hints, &ai);
    if (g) {
        *err = kl_asprintf("cannot resolve %s: %s", s->host, gai_strerror(g));
        return -1;
    }
    int fd = -1;
    for (a = ai; a; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        int fl = fcntl(fd, F_GETFL, 0);
        if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        int rc = connect(fd, a->ai_addr, a->ai_addrlen);
        if (rc < 0 && errno == EINPROGRESS) {
            if (poll_until(fd, POLLOUT, deadline) == 0) {
                int so = 0;
                socklen_t sl = sizeof so;
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so, &sl) == 0 && so == 0)
                    rc = 0;
                else
                    errno = so;
            }
        }
        if (rc == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(ai);
    if (fd < 0) {
        *err = kl_asprintf("cannot connect to %s:%s", s->host, s->port);
        return -1;
    }
    return fd;
}

static int http_send_all(int fd, const char *p, size_t n, long deadline) {
    while (n) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (poll_until(fd, POLLOUT, deadline)) return -1;
                continue;
            }
            return -1;
        }
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

// Parse one SSE event buffer. Returns 0 when it is not our reply, 1 on a
// result and -1 on a JSON-RPC error.
static int sse_event(const char *ev, long long id, char **result) {
    return mcp_rpc_reply(ev, id, result);
}

static int http_reply_message(const HttpReply *p, long long id,
                              int want_reply, char **result) {
    if (!want_reply) return 0;
    const char *body = p->body ? p->body : "";
    size_t n = p->blen;
    int sse = p->ctype && strcasestr(p->ctype, "text/event-stream");
    if (sse) {
        const char *q = body, *e = body + n;
        char *ev = NULL;
        size_t en = 0, ecap = 0;
        while (q < e) {
            const char *nl = memchr(q, '\n', (size_t)(e - q));
            size_t len = nl ? (size_t)(nl - q) : (size_t)(e - q);
            size_t l = len;
            if (l && q[l - 1] == '\r') l--;
            if (l == 0) {
                if (en) {
                    int rc = sse_event(ev, id, result);
                    en = 0;
                    if (rc) { free(ev); return rc; }
                }
            } else if (l >= 5 && !memcmp(q, "data:", 5)) {
                const char *d = q + 5;
                size_t dn = l - 5;
                if (dn && *d == ' ') { d++; dn--; }
                if (en && body_add(&ev, &en, &ecap, "\n", 1)) { free(ev); return 0; }
                if (body_add(&ev, &en, &ecap, d, dn)) { free(ev); return 0; }
            }
            if (!nl) break;
            q = nl + 1;
        }
        if (en) {
            int rc = sse_event(ev, id, result);
            free(ev);
            return rc;
        }
        free(ev);
        return 0;
    }
    // A plain JSON body, or newline-delimited JSON.
    int rc = mcp_rpc_reply(body, id, result);
    if (rc) return rc;
    const char *q = body, *e = body + n;
    while (q < e) {
        const char *nl = memchr(q, '\n', (size_t)(e - q));
        size_t len = nl ? (size_t)(nl - q) : (size_t)(e - q);
        char *line = malloc(len + 1);
        if (!line) return 0;
        memcpy(line, q, len);
        line[len] = 0;
        rc = mcp_rpc_reply(line, id, result);
        free(line);
        if (rc) return rc;
        if (!nl) break;
        q = nl + 1;
    }
    return 0;
}

static char *http_host_header(const Server *s) {
    int defport = !strcmp(s->port, "80");
    if (strchr(s->host, ':'))
        return kl_asprintf("[%s]%s%s", s->host,
                         defport ? "" : ":", defport ? "" : s->port);
    return kl_asprintf("%s%s%s", s->host,
                     defport ? "" : ":", defport ? "" : s->port);
}

int mcp_http_rpc(Server *s, const char *method, const char *params,
                    int timeout_ms, int want_reply, char **result) {
    if (result) *result = NULL;
    long deadline = kllm_mono_ms() + timeout_ms;
    long long id = want_reply ? ++s->next_id : 0;
    char *msg = want_reply
        ? kl_asprintf("{\"jsonrpc\":\"2.0\",\"id\":%lld,\"method\":\"%s\",\"params\":%s}",
                    id, method, params ? params : "{}")
        : kl_asprintf("{\"jsonrpc\":\"2.0\",\"method\":\"%s\"%s%s}", method,
                    params ? ",\"params\":" : "", params ? params : "");
    if (!msg) return -1;

    char *hosthdr = http_host_header(s);
    char *sess = s->session ? kl_asprintf("Mcp-Session-Id: %s\r\n", s->session) : strdup("");
    char *proto = s->proto ? kl_asprintf("MCP-Protocol-Version: %s\r\n", s->proto) : strdup("");
    if (!hosthdr || !sess || !proto) {
        free(msg); free(hosthdr); free(sess); free(proto);
        return -1;
    }
    char *req = kl_asprintf(
        "POST %s HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n"
        "Accept: application/json, text/event-stream\r\nContent-Length: %zu\r\n"
        "Connection: close\r\n%s%s\r\n%s",
        s->path, hosthdr, strlen(msg), sess, proto, msg);
    free(msg); free(hosthdr); free(sess); free(proto);
    if (!req) return -1;

    char *ce = NULL;
    int fd = http_connect(s, deadline, &ce);
    if (fd < 0) {
        free(req);
        if (!s->err) s->err = ce ? strdup(ce) : strdup("cannot connect");
        if (result) *result = ce;
        else free(ce);
        return -1;
    }
    if (http_send_all(fd, req, strlen(req), deadline)) {
        free(req);
        close(fd);
        if (!s->err) s->err = strdup("HTTP send failed");
        if (result) *result = strdup("HTTP send failed");
        return -1;
    }
    free(req);

    Hr r;
    memset(&r, 0, sizeof r);
    r.fd = fd;
    r.deadline = deadline;
    r.cap = 8192;
    r.buf = malloc(r.cap);
    if (!r.buf) {
        close(fd);
        if (result) *result = strdup("out of memory");
        return -1;
    }

    HttpReply rep;
    char *e = NULL;
    int br = http_read_response(&r, want_reply, &rep, &e);
    close(fd);
    free(r.buf);
    if (br) {
        if (result) *result = e ? e : strdup("HTTP response failed");
        else free(e);
        return -1;
    }
    if (rep.session) {
        free(s->session);
        s->session = rep.session;
        rep.session = NULL;
    }
    if (rep.status < 200 || rep.status >= 300) {
        if (result) {
            if (rep.body && rep.blen)
                *result = kl_asprintf("HTTP %d from %s: %.200s",
                                    rep.status, s->name, rep.body);
            else
                *result = kl_asprintf("HTTP %d from %s", rep.status, s->name);
        }
        http_reply_free(&rep);
        return -1;
    }
    int rc = http_reply_message(&rep, id, want_reply, result);
    http_reply_free(&rep);
    if (rc < 0) return -1;
    if (rc == 0 && want_reply) {
        if (result)
            *result = kl_asprintf("no reply to %s from %s", method, s->name);
        return -1;
    }
    return 0;
}

// Best-effort session teardown. The MCP Streamable HTTP spec says a client
// SHOULD send DELETE when it no longer needs the session; it is optional and
// must never delay exit, so failures are ignored and the wait is short.
void mcp_http_delete(Server *s) {
    if (!s->http || !s->session) return;
    long deadline = kllm_mono_ms() + mcp_env_ms("KLLM_MCP_DELETE_MS", 500);
    char *ce = NULL;
    int fd = http_connect(s, deadline, &ce);
    free(ce);
    if (fd < 0) return;
    char *host = http_host_header(s);
    char *req = host ? kl_asprintf(
        "DELETE %s HTTP/1.1\r\nHost: %s\r\nMcp-Session-Id: %s\r\n"
        "MCP-Protocol-Version: %s\r\nContent-Length: 0\r\n"
        "Connection: close\r\n\r\n",
        s->path, host, s->session,
        s->proto ? s->proto : "2025-03-26") : NULL;
    free(host);
    if (req) {
        http_send_all(fd, req, strlen(req), deadline);
        free(req);
    }
    close(fd);
}

// http://host[:port][/path][?query]
int mcp_parse_http_url(Server *s, const char *url) {
    if (strncasecmp(url, "https://", 8) == 0) {
        s->err = strdup("https is not supported; use a local http:// endpoint");
        return -1;
    }
    if (strncasecmp(url, "http://", 7) != 0) {
        s->err = strdup("not an http:// URL");
        return -1;
    }
    const char *a = url + 7;
    if (!*a) { s->err = strdup("empty URL"); return -1; }
    const char *slash = strchr(a, '/');
    size_t alen = slash ? (size_t)(slash - a) : strlen(a);
    if (alen == 0 || alen > 1024) { s->err = strdup("bad URL host"); return -1; }
    char auth[1025];
    memcpy(auth, a, alen);
    auth[alen] = 0;
    if (strchr(auth, '@')) { s->err = strdup("userinfo in the URL is not supported"); return -1; }

    char *host = NULL, *port = NULL;
    if (auth[0] == '[') {
        char *rb = strchr(auth, ']');
        if (!rb) { s->err = strdup("bad IPv6 URL"); return -1; }
        *rb = 0;
        host = strdup(auth + 1);
        if (rb[1] == ':') port = strdup(rb + 2);
        else if (rb[1]) { s->err = strdup("bad IPv6 URL"); free(host); return -1; }
    } else {
        char *colon = strrchr(auth, ':');
        if (colon) {
            if (strchr(auth, ':') != colon) { s->err = strdup("bad URL host"); return -1; }
            *colon = 0;
            port = strdup(colon + 1);
        }
        host = strdup(auth);
    }
    if (!port) port = strdup("80");
    if (!host || !port || !host[0]) {
        s->err = strdup("bad URL host");
        free(host); free(port);
        return -1;
    }
    char *end = NULL;
    long pn = strtol(port, &end, 10);
    if (end == port || *end || pn <= 0 || pn > 65535) {
        s->err = strdup("bad URL port");
        free(host); free(port);
        return -1;
    }
    s->host = host;
    s->port = port;
    s->path = strdup(slash ? slash : "/");
    if (!s->path) { s->err = strdup("out of memory"); return -1; }
    return 0;
}

int mcp_http_start(Server *s) {
    if (!s->host || !s->path) return -1;   // parse_http_url already set s->err
    char *res = NULL;
    const char *init =
        "{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},"
        "\"clientInfo\":{\"name\":\"kepler-chat\",\"version\":\"0.1\"}}";
    if (mcp_http_rpc(s, "initialize", init,
                 mcp_env_ms("KLLM_MCP_INIT_MS", MCP_INIT_MS), 1, &res)) {
        if (!s->err) s->err = res ? res : strdup("initialize failed");
        else free(res);
        return -1;
    }
    KlJsonCur r = { res, res + strlen(res) };
    char *pv = mcp_member_str(r, "protocolVersion");
    if (pv) { free(s->proto); s->proto = pv; }
    else if (!s->proto) s->proto = strdup("2025-03-26");
    free(res);

    if (mcp_http_rpc(s, "notifications/initialized", NULL,
                 mcp_env_ms("KLLM_MCP_INIT_MS", MCP_INIT_MS), 0, NULL)) {
        if (!s->err) s->err = strdup("server closed after initialize");
        return -1;
    }

    char *cursor = NULL;
    for (int page = 0; page < 64; page++) {
        char *params = cursor && *cursor
            ? kl_asprintf("{\"cursor\":\"%s\"}", cursor) : strdup("{}");
        free(cursor);
        cursor = NULL;
        if (!params) { s->err = strdup("out of memory"); return -1; }
        res = NULL;
        int rc = mcp_http_rpc(s, "tools/list", params,
                          mcp_env_ms("KLLM_MCP_LIST_MS", MCP_LIST_MS), 1, &res);
        free(params);
        if (rc) {
            if (!s->err) s->err = res ? res : strdup("tools/list failed");
            else free(res);
            return -1;
        }
        mcp_parse_tool_list(s, res, res + strlen(res), &cursor);
        free(res);
        if (!cursor || !*cursor) break;
    }
    free(cursor);
    s->ok = 1;
    return 0;
}

