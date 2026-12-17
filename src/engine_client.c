// engine_client.c — synchronous request/reply client for engine_rpc frames.
#include "engine_client.h"
#include "engine_rpc.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

struct EngineClient {
    int fd;
    uint32_t next_id;
};

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}

EngineClient *engine_client_new(int fd) {
    if (fd < 0) return NULL;
    EngineClient *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->fd = fd;
    c->next_id = 1;
    return c;
}

EngineClient *engine_client_connect(const char *path, int timeout_ms,
                                    char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (!path || !*path) {
        set_err(err, errcap, "engine_client: socket path is empty");
        return NULL;
    }
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof sa.sun_path) {
        set_err(err, errcap, "engine_client: socket path too long");
        return NULL;
    }
    snprintf(sa.sun_path, sizeof sa.sun_path, "%s", path);

    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    int waited = 0;
    for (;;) {
        int fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) {
            if (err && errcap)
                snprintf(err, errcap, "engine_client: socket failed: %s",
                         strerror(errno));
            return NULL;
        }
        if (connect(fd, (struct sockaddr *)&sa, sizeof sa) == 0) {
            EngineClient *c = engine_client_new(fd);
            if (!c) close(fd);
            return c;
        }
        int e = errno;
        close(fd);
        clock_gettime(CLOCK_MONOTONIC, &now);
        long elapsed = (now.tv_sec - start.tv_sec) * 1000L +
                       (now.tv_nsec - start.tv_nsec) / 1000000L;
        if (elapsed >= timeout_ms || waited >= timeout_ms) {
            if (err && errcap)
                snprintf(err, errcap, "engine_client: connect %s: %s", path,
                         strerror(e));
            return NULL;
        }
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 20 * 1000 * 1000 };
        nanosleep(&ts, NULL);
        waited += 20;
    }
}

void engine_client_close(EngineClient *c) {
    if (!c) return;
    if (c->fd >= 0) close(c->fd);
    free(c);
}

int engine_client_fd(const EngineClient *c) { return c ? c->fd : -1; }

// Send one request and read its single reply frame. `payload`/`len` may be
// NULL/0. On success *reply is malloc'ed (NULL when the reply is empty) and
// the caller frees it. On a server error the error text is copied into `err`
// and the function returns -1 while keeping the stream synchronized.
static int ec_call(EngineClient *c, uint16_t type, const void *payload,
                   uint32_t len, uint16_t want_type, unsigned char **reply,
                   uint32_t *reply_len, char *err, size_t errcap) {
    if (reply) *reply = NULL;
    if (reply_len) *reply_len = 0;
    if (err && errcap) err[0] = 0;
    if (!c || c->fd < 0) {
        set_err(err, errcap, "engine_client: connection is closed");
        return -1;
    }
    uint32_t req = c->next_id++;
    if (c->next_id == 0) c->next_id = 1;
    if (erpc_write_frame(c->fd, type, 0, req, payload, len, err, errcap))
        return -1;

    ErpcHeader h;
    void *body = NULL;
    int rr = erpc_read_frame(c->fd, &h, &body, err, errcap);
    if (rr == 0) {
        set_err(err, errcap, "engine_client: worker closed the connection");
        return -1;
    }
    if (rr < 0) return -1;
    if (h.request_id != req || !(h.flags & ERPC_F_REPLY)) {
        if (err && errcap)
            snprintf(err, errcap,
                     "engine_client: unexpected frame type %u req %u flags %u",
                     h.type, h.request_id, h.flags);
        free(body);
        return -1;
    }
    if (h.flags & ERPC_F_ERROR) {
        size_t n = h.payload_len;
        if (err && errcap) {
            size_t copy = n < errcap - 1 ? n : errcap - 1;
            if (copy && body) memcpy(err, body, copy);
            err[copy] = 0;
            if (copy == 0) snprintf(err, errcap, "worker reported an error");
        }
        free(body);
        return -1;
    }
    if (want_type && h.type != want_type) {
        if (err && errcap)
            snprintf(err, errcap,
                     "engine_client: wanted reply type %u, got %u",
                     want_type, h.type);
        free(body);
        return -1;
    }
    if (reply) *reply = body;
    else free(body);
    if (reply_len) *reply_len = h.payload_len;
    return 0;
}

static int ec_str_call(EngineClient *c, uint16_t type, const char *s,
                       char *err, size_t errcap) {
    size_t n = s ? strlen(s) : 0;
    unsigned char *buf = malloc(4 + n);
    if (!buf) {
        set_err(err, errcap, "engine_client: out of memory");
        return -1;
    }
    ErpcWriter w;
    erpc_writer_init(&w, buf, 4 + n);
    erpc_writer_str(&w, s);
    int rc = w.err ? -1 : ec_call(c, type, buf, (uint32_t)w.len, ERPC_OK,
                                  NULL, NULL, err, errcap);
    if (w.err) set_err(err, errcap, "engine_client: request is too large");
    free(buf);
    return rc;
}

int engine_client_ping(EngineClient *c, char *err, size_t errcap) {
    return ec_call(c, ERPC_PING, NULL, 0, ERPC_OK, NULL, NULL, err, errcap);
}

int engine_client_load(EngineClient *c, const char *path, int n_ctx,
                       uint64_t seed, EcLoaded *info, char *err, size_t errcap) {
    size_t n = path ? strlen(path) : 0;
    unsigned char *buf = malloc(4 + n + 4 + 8);
    if (!buf) {
        set_err(err, errcap, "engine_client: out of memory");
        return -1;
    }
    ErpcWriter w;
    erpc_writer_init(&w, buf, 4 + n + 4 + 8);
    erpc_writer_str(&w, path);
    erpc_writer_u32(&w, n_ctx < 0 ? 0u : (uint32_t)n_ctx);
    erpc_writer_u64(&w, seed);
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    int rc = w.err ? -1 : ec_call(c, ERPC_LOAD, buf, (uint32_t)w.len,
                                  ERPC_LOADED, &rep, &rlen, err, errcap);
    if (w.err) set_err(err, errcap, "engine_client: LOAD request overflow");
    free(buf);
    if (rc) return -1;
    ErpcReader r;
    erpc_reader_init(&r, rep, rlen);
    EcLoaded tmp;
    memset(&tmp, 0, sizeof tmp);
    tmp.n_ctx = (int)erpc_reader_u32(&r);
    tmp.n_vocab = (int)erpc_reader_u32(&r);
    tmp.gemma4 = (int)erpc_reader_u32(&r);
    int ok = erpc_reader_str(&r, tmp.backend, sizeof tmp.backend) &&
             !r.err && r.off == r.len;
    free(rep);
    if (!ok) {
        set_err(err, errcap, "engine_client: malformed LOADED reply");
        return -1;
    }
    if (info) *info = tmp;
    return 0;
}

int engine_client_free(EngineClient *c, char *err, size_t errcap) {
    return ec_call(c, ERPC_FREE, NULL, 0, ERPC_FREED, NULL, NULL, err, errcap);
}

int engine_client_reset(EngineClient *c, char *err, size_t errcap) {
    return ec_call(c, ERPC_RESET, NULL, 0, ERPC_OK, NULL, NULL, err, errcap);
}

int engine_client_encode(EngineClient *c, const char *text, int **ids, int *n,
                         char *err, size_t errcap) {
    if (ids) *ids = NULL;
    if (n) *n = 0;
    if (!ids || !n) {
        set_err(err, errcap, "engine_client: output pointers are required");
        return -1;
    }
    size_t tn = text ? strlen(text) : 0;
    // ENCODE may return up to n_ctx ids; the reply can be larger than the
    // request, so the response is not sized from the request.
    unsigned char *buf = malloc(4 + tn);
    if (!buf) {
        set_err(err, errcap, "engine_client: out of memory");
        return -1;
    }
    ErpcWriter w;
    erpc_writer_init(&w, buf, 4 + tn);
    erpc_writer_str(&w, text);
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    int rc = w.err ? -1 : ec_call(c, ERPC_ENCODE, buf, (uint32_t)w.len,
                                  ERPC_IDS, &rep, &rlen, err, errcap);
    if (w.err) set_err(err, errcap, "engine_client: ENCODE request overflow");
    free(buf);
    if (rc) return -1;
    ErpcReader r;
    erpc_reader_init(&r, rep, rlen);
    uint32_t cnt = erpc_reader_u32(&r);
    // Each token is 4 bytes; reject a count that cannot fit the frame before
    // allocating, so a malformed reply cannot trigger a huge malloc.
    if (r.err || (r.len - r.off) / 4 != cnt) {
        free(rep);
        set_err(err, errcap, "engine_client: malformed IDS reply");
        return -1;
    }
    int *out = cnt ? malloc((size_t)cnt * sizeof *out) : NULL;
    if (cnt && !out) {
        free(rep);
        set_err(err, errcap, "engine_client: out of memory for ids");
        return -1;
    }
    for (uint32_t i = 0; i < cnt; i++) out[i] = (int)erpc_reader_i32(&r);
    free(rep);
    *ids = out;
    *n = (int)cnt;
    return 0;
}

int engine_client_prefill(EngineClient *c, const int *ids, int n,
                          char *err, size_t errcap) {
    if (n < 0 || (n > 0 && !ids)) {
        set_err(err, errcap, "engine_client: invalid PREFILL token list");
        return -1;
    }
    size_t blen = 4 + (size_t)n * 4;
    unsigned char *buf = malloc(blen ? blen : 1);
    if (!buf) {
        set_err(err, errcap, "engine_client: out of memory");
        return -1;
    }
    ErpcWriter w;
    erpc_writer_init(&w, buf, blen);
    erpc_writer_tokens(&w, ids, (uint32_t)n);
    int rc = w.err ? -1 : ec_call(c, ERPC_PREFILL, buf, (uint32_t)w.len,
                                  ERPC_OK, NULL, NULL, err, errcap);
    if (w.err) set_err(err, errcap, "engine_client: PREFILL request overflow");
    free(buf);
    return rc;
}

int engine_client_prefill_auto(EngineClient *c, const int *ids, int n,
                               int *cached, int *pos,
                               char *err, size_t errcap) {
    if (cached) *cached = 0;
    if (pos) *pos = 0;
    if (n < 0 || (n > 0 && !ids)) {
        set_err(err, errcap, "engine_client: invalid PREFILL_AUTO token list");
        return -1;
    }
    size_t blen = 4 + (size_t)n * 4;
    unsigned char *buf = malloc(blen ? blen : 1);
    if (!buf) {
        set_err(err, errcap, "engine_client: out of memory");
        return -1;
    }
    ErpcWriter w;
    erpc_writer_init(&w, buf, blen);
    erpc_writer_tokens(&w, ids, (uint32_t)n);
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    int rc = w.err ? -1 : ec_call(c, ERPC_PREFILL_AUTO, buf, (uint32_t)w.len,
                                  ERPC_STATUS, &rep, &rlen, err, errcap);
    if (w.err) set_err(err, errcap, "engine_client: PREFILL_AUTO request overflow");
    free(buf);
    if (rc) return -1;
    if (rlen != 8) {
        free(rep);
        set_err(err, errcap, "engine_client: malformed PREFILL_AUTO reply");
        return -1;
    }
    if (cached) *cached = (int)erpc_get_u32(rep);
    if (pos) *pos = (int)erpc_get_u32(rep + 4);
    free(rep);
    return 0;
}

int engine_client_feed(EngineClient *c, int id, char *err, size_t errcap) {
    unsigned char buf[4];
    erpc_put_u32(buf, (uint32_t)id);
    return ec_call(c, ERPC_FEED, buf, sizeof buf, ERPC_OK, NULL, NULL,
                   err, errcap);
}

int engine_client_greedy(EngineClient *c, int *tok, char *err, size_t errcap) {
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    if (ec_call(c, ERPC_GREEDY, NULL, 0, ERPC_TOKEN, &rep, &rlen,
                err, errcap))
        return -1;
    if (rlen != 4) {
        free(rep);
        set_err(err, errcap, "engine_client: malformed TOKEN reply");
        return -1;
    }
    if (tok) *tok = (int)erpc_get_u32(rep);
    free(rep);
    return 0;
}

int engine_client_sample(EngineClient *c, const SampleParams *p, int *tok,
                         char *err, size_t errcap) {
    if (!p) {
        set_err(err, errcap, "engine_client: missing sample parameters");
        return -1;
    }
    int nb = p->n_bias > 0 ? p->n_bias : 0;
    size_t cap = 64 + (size_t)nb * 8;
    unsigned char *buf = malloc(cap);
    if (!buf) {
        set_err(err, errcap, "engine_client: out of memory");
        return -1;
    }
    ErpcWriter w;
    erpc_writer_init(&w, buf, cap);
    int ok = erpc_writer_sample(&w, p) == 0;
    if (!ok) {
        free(buf);
        set_err(err, errcap, "engine_client: SAMPLE request overflow");
        return -1;
    }
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    int rc = ec_call(c, ERPC_SAMPLE, buf, (uint32_t)w.len, ERPC_TOKEN,
                     &rep, &rlen, err, errcap);
    free(buf);
    if (rc) return -1;
    if (rlen != 4) {
        free(rep);
        set_err(err, errcap, "engine_client: malformed TOKEN reply");
        return -1;
    }
    if (tok) *tok = (int)erpc_get_u32(rep);
    free(rep);
    return 0;
}

int engine_client_piece(EngineClient *c, int id, char *buf, size_t cap,
                        char *err, size_t errcap) {
    unsigned char req[4];
    erpc_put_u32(req, (uint32_t)id);
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    if (ec_call(c, ERPC_PIECE, req, sizeof req, ERPC_TEXT, &rep, &rlen,
                err, errcap))
        return -1;
    if (buf && cap) {
        size_t copy = rlen < cap - 1 ? rlen : cap - 1;
        if (copy && rep) memcpy(buf, rep, copy);
        buf[copy] = 0;
    }
    int n = (int)rlen;
    free(rep);
    return n;
}

int engine_client_pos(EngineClient *c, int *pos, int *n_ctx,
                      char *err, size_t errcap) {
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    if (ec_call(c, ERPC_POS, NULL, 0, ERPC_STATUS, &rep, &rlen, err, errcap))
        return -1;
    if (rlen != 8) {
        free(rep);
        set_err(err, errcap, "engine_client: malformed STATUS reply");
        return -1;
    }
    if (pos) *pos = (int)erpc_get_u32(rep);
    if (n_ctx) *n_ctx = (int)erpc_get_u32(rep + 4);
    free(rep);
    return 0;
}

int engine_client_is_eog(EngineClient *c, int id, int *is_eog,
                         char *err, size_t errcap) {
    unsigned char req[4];
    erpc_put_u32(req, (uint32_t)id);
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    if (ec_call(c, ERPC_IS_EOG, req, sizeof req, ERPC_BOOL, &rep, &rlen,
                err, errcap))
        return -1;
    if (rlen != 4) {
        free(rep);
        set_err(err, errcap, "engine_client: malformed BOOL reply");
        return -1;
    }
    if (is_eog) *is_eog = erpc_get_u32(rep) ? 1 : 0;
    free(rep);
    return 0;
}

int engine_client_session_new(EngineClient *c, int n_ctx, uint64_t seed,
                              int *sid, int *out_ctx,
                              char *err, size_t errcap) {
    if (sid) *sid = 0;
    if (out_ctx) *out_ctx = 0;
    unsigned char req[12];
    erpc_put_u32(req, n_ctx < 0 ? 0u : (uint32_t)n_ctx);
    for (int i = 0; i < 8; i++) req[4 + i] = (unsigned char)(seed >> (8 * i));
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    if (ec_call(c, ERPC_SESSION_NEW, req, sizeof req, ERPC_STATUS, &rep, &rlen,
                err, errcap))
        return -1;
    if (rlen != 8) {
        free(rep);
        set_err(err, errcap, "engine_client: malformed SESSION_NEW reply");
        return -1;
    }
    if (sid) *sid = (int)erpc_get_u32(rep);
    if (out_ctx) *out_ctx = (int)erpc_get_u32(rep + 4);
    free(rep);
    return 0;
}

int engine_client_session_use(EngineClient *c, int sid, int *pos, int *out_ctx,
                              char *err, size_t errcap) {
    if (pos) *pos = 0;
    if (out_ctx) *out_ctx = 0;
    unsigned char req[4];
    erpc_put_u32(req, (uint32_t)sid);
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    if (ec_call(c, ERPC_SESSION_USE, req, sizeof req, ERPC_STATUS, &rep, &rlen,
                err, errcap))
        return -1;
    if (rlen != 8) {
        free(rep);
        set_err(err, errcap, "engine_client: malformed SESSION_USE reply");
        return -1;
    }
    if (pos) *pos = (int)erpc_get_u32(rep);
    if (out_ctx) *out_ctx = (int)erpc_get_u32(rep + 4);
    free(rep);
    return 0;
}

int engine_client_session_free(EngineClient *c, int sid,
                               char *err, size_t errcap) {
    unsigned char req[4];
    erpc_put_u32(req, (uint32_t)sid);
    return ec_call(c, ERPC_SESSION_FREE, req, sizeof req, ERPC_OK, NULL, NULL,
                   err, errcap);
}

int engine_client_park(EngineClient *c, const char *name,
                       char *err, size_t errcap) {
    return ec_str_call(c, ERPC_PARK, name, err, errcap);
}

int engine_client_resume(EngineClient *c, const char *name, int *pos,
                         int *out_ctx, char *err, size_t errcap) {
    if (pos) *pos = 0;
    if (out_ctx) *out_ctx = 0;
    size_t n = name ? strlen(name) : 0;
    unsigned char *buf = malloc(4 + n);
    if (!buf) {
        set_err(err, errcap, "engine_client: out of memory");
        return -1;
    }
    ErpcWriter w;
    erpc_writer_init(&w, buf, 4 + n);
    erpc_writer_str(&w, name);
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    int rc = w.err ? -1 : ec_call(c, ERPC_RESUME, buf, (uint32_t)w.len,
                                  ERPC_STATUS, &rep, &rlen, err, errcap);
    if (w.err) set_err(err, errcap, "engine_client: RESUME request overflow");
    free(buf);
    if (rc) return -1;
    if (rlen != 8) {
        free(rep);
        set_err(err, errcap, "engine_client: malformed RESUME reply");
        return -1;
    }
    if (pos) *pos = (int)erpc_get_u32(rep);
    if (out_ctx) *out_ctx = (int)erpc_get_u32(rep + 4);
    free(rep);
    return 0;
}

int engine_client_snapshot_save(EngineClient *c, const char *path,
                                char *err, size_t errcap) {
    return ec_str_call(c, ERPC_SNAP_SAVE, path, err, errcap);
}

int engine_client_snapshot_load(EngineClient *c, const char *path, int *pos,
                                char *err, size_t errcap) {
    size_t n = path ? strlen(path) : 0;
    unsigned char *buf = malloc(4 + n);
    if (!buf) {
        set_err(err, errcap, "engine_client: out of memory");
        return -1;
    }
    ErpcWriter w;
    erpc_writer_init(&w, buf, 4 + n);
    erpc_writer_str(&w, path);
    unsigned char *rep = NULL;
    uint32_t rlen = 0;
    int rc = w.err ? -1 : ec_call(c, ERPC_SNAP_LOAD, buf, (uint32_t)w.len,
                                  ERPC_STATUS, &rep, &rlen, err, errcap);
    if (w.err) set_err(err, errcap, "engine_client: SNAP_LOAD request overflow");
    free(buf);
    if (rc) return -1;
    if (rlen != 8) {
        free(rep);
        set_err(err, errcap, "engine_client: malformed SNAP_LOAD reply");
        return -1;
    }
    if (pos) *pos = (int)erpc_get_u32(rep);
    free(rep);
    return 0;
}

int engine_client_generate(EngineClient *c, const SampleParams *p, int max_new,
                           int stop_on_eog, EcTokenFn on_token, void *ud,
                           int *generated, int *cancelled,
                           char *err, size_t errcap) {
    if (generated) *generated = 0;
    if (cancelled) *cancelled = 0;
    if (err && errcap) err[0] = 0;
    if (!c || c->fd < 0) {
        set_err(err, errcap, "engine_client: connection is closed");
        return -1;
    }
    if (!p || max_new <= 0) {
        set_err(err, errcap, "engine_client: invalid GENERATE arguments");
        return -1;
    }
    int nb = p->n_bias > 0 ? p->n_bias : 0;
    size_t cap = 8 + 64 + (size_t)nb * 8;
    unsigned char *buf = malloc(cap);
    if (!buf) {
        set_err(err, errcap, "engine_client: out of memory");
        return -1;
    }
    ErpcWriter w;
    erpc_writer_init(&w, buf, cap);
    erpc_writer_u32(&w, (uint32_t)max_new);
    erpc_writer_u32(&w, stop_on_eog ? 1u : 0u);
    if (erpc_writer_sample(&w, p) != 0) w.err = 1;
    if (w.err) {
        free(buf);
        set_err(err, errcap, "engine_client: GENERATE request overflow");
        return -1;
    }
    uint32_t req = c->next_id++;
    if (c->next_id == 0) c->next_id = 1;
    if (erpc_write_frame(c->fd, ERPC_GENERATE, 0, req, buf, (uint32_t)w.len,
                         err, errcap)) {
        free(buf);
        return -1;
    }
    free(buf);

    int count = 0, cancel_sent = 0;
    for (;;) {
        ErpcHeader h;
        void *body = NULL;
        int rr = erpc_read_frame(c->fd, &h, &body, err, errcap);
        if (rr == 0) {
            set_err(err, errcap, "engine_client: worker closed the connection");
            return -1;
        }
        if (rr < 0) return -1;
        if (h.request_id != req || !(h.flags & ERPC_F_REPLY)) {
            if (err && errcap)
                snprintf(err, errcap,
                         "engine_client: unexpected frame type %u req %u flags %u",
                         h.type, h.request_id, h.flags);
            free(body);
            return -1;
        }
        if (h.flags & ERPC_F_ERROR) {
            size_t n = h.payload_len;
            if (err && errcap) {
                size_t copy = n < errcap - 1 ? n : errcap - 1;
                if (copy && body) memcpy(err, body, copy);
                err[copy] = 0;
                if (copy == 0) snprintf(err, errcap, "worker reported an error");
            }
            free(body);
            return -1;
        }
        int more = (h.flags & ERPC_F_MORE) != 0;
        if (h.type == ERPC_TOKEN && more) {
            if (h.payload_len != 4) {
                free(body);
                set_err(err, errcap, "engine_client: malformed TOKEN frame");
                return -1;
            }
            int tok = (int)erpc_get_u32(body);
            free(body);
            count++;
            if (on_token && on_token(tok, ud) && !cancel_sent) {
                // A CANCEL frame carries the target request id and has no
                // reply of its own; the terminal CANCELLED frame answers the
                // GENERATE request.
                if (erpc_write_frame(c->fd, ERPC_CANCEL, 0, req, NULL, 0,
                                     err, errcap))
                    return -1;
                cancel_sent = 1;
            }
            continue;
        }
        free(body);
        if (!more && h.type == ERPC_OK) {
            if (generated) *generated = count;
            if (cancelled) *cancelled = 0;
            return 0;
        }
        if (!more && h.type == ERPC_CANCELLED) {
            if (generated) *generated = count;
            if (cancelled) *cancelled = 1;
            return 0;
        }
        if (err && errcap)
            snprintf(err, errcap,
                     "engine_client: unexpected stream frame type %u flags %u",
                     h.type, h.flags);
        return -1;
    }
}
