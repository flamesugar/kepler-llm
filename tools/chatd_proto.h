// chatd_proto.h — tiny newline-delimited JSON protocol shared by tools/chat
// (the persistent chatd daemon) and the kepler CLI client.
//
// Header-only on purpose: tools/kepler links its own object set and must not
// pull in chat frontend modules just to talk to the daemon. Every request and
// response is one JSON object on one line over an AF_UNIX SOCK_STREAM socket.
#ifndef KLLM_CHATD_PROTO_H
#define KLLM_CHATD_PROTO_H

#include "kl_util.h"
#include "../src/kl_json.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#define CHATD_PROTO_VERSION 1
#define CHATD_LINE_MAX (1024 * 1024)

// Resolve the control socket: explicit --socket, KEPLER_CHATD_SOCKET,
// $XDG_RUNTIME_DIR/kepler/chatd.sock, then /tmp/kepler-chatd-<uid>.sock.
// Returns 0 when the path fits, -1 when it does not.
static inline int chatd_default_socket(const char *explicit_path,
                                       char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    const char *p = explicit_path && *explicit_path ? explicit_path : NULL;
    if (!p) {
        const char *env = getenv("KEPLER_CHATD_SOCKET");
        if (env && *env) p = env;
    }
    int n;
    if (p) {
        n = snprintf(out, cap, "%s", p);
    } else {
        const char *rt = getenv("XDG_RUNTIME_DIR");
        if (rt && *rt)
            n = snprintf(out, cap, "%s/kepler/chatd.sock", rt);
        else
            n = snprintf(out, cap, "/tmp/kepler-chatd-%lu.sock",
                         (unsigned long)getuid());
    }
    return n > 0 && (size_t)n < cap ? 0 : -1;
}

// ---- requests -------------------------------------------------------------

static inline char *chatd_req_simple(const char *op) {
    KlBuf b = {0};
    if (kl_buf_s(&b, "{\"op\":") || kl_json_quote(&b, op) ||
        kl_buf_s(&b, "}\n")) {
        kl_buf_free(&b);
        return NULL;
    }
    return b.p;
}

static inline char *chatd_req_ask(const char *text, const char *mode,
                                  int max_steps, int speak) {
    KlBuf b = {0};
    if (kl_buf_s(&b, "{\"op\":\"ask\",\"text\":") ||
        kl_json_quote(&b, text ? text : ""))
        goto fail;
    if (mode && *mode) {
        if (kl_buf_s(&b, ",\"mode\":") || kl_json_quote(&b, mode)) goto fail;
    }
    if (max_steps >= 0) {
        if (kl_buf_addf(&b, ",\"max_steps\":%d", max_steps)) goto fail;
    }
    if (speak >= 0) {
        if (kl_buf_s(&b, speak ? ",\"speak\":true" : ",\"speak\":false"))
            goto fail;
    }
    if (kl_buf_s(&b, "}\n")) goto fail;
    return b.p;
fail:
    kl_buf_free(&b);
    return NULL;
}

static inline char *chatd_req_speak(const char *text) {
    KlBuf b = {0};
    if (kl_buf_s(&b, "{\"op\":\"speak\",\"text\":") ||
        kl_json_quote(&b, text ? text : "") ||
        kl_buf_s(&b, "}\n")) {
        kl_buf_free(&b);
        return NULL;
    }
    return b.p;
}

static inline char *chatd_req_voice(int enable, const char *wake_word) {
    KlBuf b = {0};
    if (kl_buf_s(&b, "{\"op\":\"voice\",\"enable\":") ||
        kl_buf_s(&b, enable ? "true" : "false"))
        goto fail;
    if (wake_word && *wake_word) {
        if (kl_buf_s(&b, ",\"wake_word\":") || kl_json_quote(&b, wake_word))
            goto fail;
    }
    if (kl_buf_s(&b, "}\n")) goto fail;
    return b.p;
fail:
    kl_buf_free(&b);
    return NULL;
}

// ---- response field access ------------------------------------------------

static inline int chatd_reply_get(const char *json, const char *key,
                                  KlJsonCur *out) {
    if (!json || !key) return 0;
    KlJsonCur root = { json, json + strlen(json) };
    return kl_json_member(root, key, out);
}

static inline char *chatd_reply_str(const char *json, const char *key) {
    KlJsonCur v;
    if (!chatd_reply_get(json, key, &v)) return NULL;
    return kl_json_str(&v);
}

static inline int chatd_reply_bool(const char *json, const char *key,
                                   int def) {
    KlJsonCur v;
    if (!chatd_reply_get(json, key, &v)) return def;
    return kl_json_bool(v);
}

static inline long long chatd_reply_ll(const char *json, const char *key,
                                       long long def) {
    KlJsonCur v;
    if (!chatd_reply_get(json, key, &v)) return def;
    kl_json_ws(&v);
    long long got = kl_json_ll(v);
    return got == -1 ? def : got;
}

static inline double chatd_reply_double(const char *json, const char *key,
                                        double def) {
    KlJsonCur v;
    if (!chatd_reply_get(json, key, &v)) return def;
    kl_json_ws(&v);
    return kl_json_double(v);
}

// ---- socket I/O -----------------------------------------------------------

static inline int chatd_send_all(int fd, const char *buf, size_t n) {
    while (n) {
        ssize_t w = send(fd, buf, n, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        buf += w;
        n -= (size_t)w;
    }
    return 0;
}

// Buffered newline reader for persistent connections. The buffer keeps the
// bytes after the first line so one connection can send several requests.
typedef struct {
    char *buf;
    size_t n, cap;
} ChatdLineReader;

static inline void chatd_reader_init(ChatdLineReader *r) {
    r->buf = NULL;
    r->n = r->cap = 0;
}

static inline void chatd_reader_free(ChatdLineReader *r) {
    free(r->buf);
    r->buf = NULL;
    r->n = r->cap = 0;
}

// 1 = line (malloc'd, no CR/LF), 0 = EOF, -1 = error, -2 = line too long,
// -3 = timeout. `timeout_ms` < 0 waits forever.
static inline int chatd_read_line(int fd, ChatdLineReader *r, char **out,
                                  int timeout_ms, char *err, size_t errcap) {
    if (out) *out = NULL;
    for (;;) {
        char *nl = r->n ? memchr(r->buf, '\n', r->n) : NULL;
        if (nl) {
            size_t len = (size_t)(nl - r->buf);
            size_t copy = len;
            if (copy && r->buf[copy - 1] == '\r') copy--;
            char *line = malloc(copy + 1);
            if (!line) {
                if (err && errcap)
                    snprintf(err, errcap, "out of memory");
                return -1;
            }
            if (copy) memcpy(line, r->buf, copy);
            line[copy] = 0;
            size_t rest = r->n - (len + 1);
            if (rest) memmove(r->buf, r->buf + len + 1, rest);
            r->n = rest;
            if (out) *out = line;
            else free(line);
            return 1;
        }
        if (r->n >= CHATD_LINE_MAX) {
            if (err && errcap) snprintf(err, errcap, "line too long");
            return -2;
        }
        struct pollfd pfd = { fd, POLLIN, 0 };
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            if (err && errcap)
                snprintf(err, errcap, "poll: %s", strerror(errno));
            return -1;
        }
        if (pr == 0) return -3;
        if (pfd.revents & (POLLERR | POLLNVAL)) {
            if (err && errcap) snprintf(err, errcap, "socket error");
            return -1;
        }
        char chunk[4096];
        ssize_t got = recv(fd, chunk, sizeof chunk, 0);
        if (got < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            if (err && errcap)
                snprintf(err, errcap, "recv: %s", strerror(errno));
            return -1;
        }
        if (got == 0) {
            if (r->n == 0) return 0;
            if (err && errcap)
                snprintf(err, errcap, "connection closed mid-line");
            return -1;
        }
        if (r->n + (size_t)got > r->cap) {
            size_t nc = r->cap ? r->cap : 4096;
            while (nc < r->n + (size_t)got) nc *= 2;
            char *p = realloc(r->buf, nc);
            if (!p) {
                if (err && errcap) snprintf(err, errcap, "out of memory");
                return -1;
            }
            r->buf = p;
            r->cap = nc;
        }
        memcpy(r->buf + r->n, chunk, (size_t)got);
        r->n += (size_t)got;
        if (r->n > CHATD_LINE_MAX) {
            if (err && errcap) snprintf(err, errcap, "line too long");
            return -2;
        }
    }
}

static inline int chatd_connect_unix(const char *socket_path, int timeout_ms,
                                     char *err, size_t errcap) {
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    if (!socket_path || !*socket_path ||
        strlen(socket_path) >= sizeof sa.sun_path) {
        if (err && errcap)
            snprintf(err, errcap, "socket path too long (max %zu)",
                     sizeof sa.sun_path - 1);
        return -1;
    }
    snprintf(sa.sun_path, sizeof sa.sun_path, "%s", socket_path);
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        if (err && errcap)
            snprintf(err, errcap, "socket: %s", strerror(errno));
        return -1;
    }
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    int rc = connect(fd, (struct sockaddr *)&sa, sizeof sa);
    if (rc != 0 && errno == EINPROGRESS) {
        struct pollfd pfd = { fd, POLLOUT, 0 };
        int pr = poll(&pfd, 1, timeout_ms < 0 ? -1 : timeout_ms);
        if (pr > 0) {
            int soerr = 0;
            socklen_t sl = sizeof soerr;
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) == 0 &&
                soerr == 0)
                rc = 0;
            else {
                errno = soerr ? soerr : ECONNREFUSED;
                rc = -1;
            }
        } else {
            if (pr == 0) errno = ETIMEDOUT;
            rc = -1;
        }
    }
    if (rc != 0) {
        if (err && errcap)
            snprintf(err, errcap, "connect %s: %s", socket_path,
                     strerror(errno));
        close(fd);
        return -1;
    }
    if (flags >= 0) fcntl(fd, F_SETFL, flags);
    return fd;
}

// One request -> one response line. `req_line` should include its newline or
// will get one appended here. Returns 0 on success storing the malloc'd line
// without newline; -1 on connection/timeout/protocol failure writing `err`.
static inline int chatd_client_call(const char *socket_path,
                                    const char *req_line, int timeout_ms,
                                    char **reply, char *err, size_t errcap) {
    if (reply) *reply = NULL;
    if (err && errcap) err[0] = 0;
    int fd = chatd_connect_unix(socket_path, timeout_ms, err, errcap);
    if (fd < 0) return -1;
    size_t rn = req_line ? strlen(req_line) : 0;
    int need_nl = rn == 0 || req_line[rn - 1] != '\n';
    if (chatd_send_all(fd, req_line ? req_line : "", rn) != 0 ||
        (need_nl && chatd_send_all(fd, "\n", 1) != 0)) {
        if (err && errcap)
            snprintf(err, errcap, "send: %s", strerror(errno));
        close(fd);
        return -1;
    }
    ChatdLineReader r;
    chatd_reader_init(&r);
    char *line = NULL;
    int rr = chatd_read_line(fd, &r, &line, timeout_ms, err, errcap);
    chatd_reader_free(&r);
    close(fd);
    if (rr == 1) {
        if (reply) *reply = line;
        else free(line);
        return 0;
    }
    if (rr == -3 && err && errcap)
        snprintf(err, errcap, "timed out waiting for chatd");
    else if (rr == 0 && err && errcap)
        snprintf(err, errcap, "chatd closed the connection");
    else if (rr < 0 && err && errcap && !*err)
        snprintf(err, errcap, "chatd response unreadable");
    return -1;
}

#endif // KLLM_CHATD_PROTO_H
