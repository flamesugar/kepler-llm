// engine_worker.c — executes the framed engine protocol against a Runtime.
//
// This is the process side of the worker seam: no tensors cross the socket,
// only commands, token ids, text pieces and statistics. The same serve loop is
// used by tools/engine_worker (Unix socket) and by tests (socketpair).
#include "engine_worker.h"
#include "engine_rpc.h"
#include "runtime.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int fd;
    Runtime *rt;
} Worker;

static int reply(Worker *w, uint32_t req, uint16_t type, int is_error,
                 const void *payload, uint32_t len, char *err, size_t errcap) {
    uint32_t flags = ERPC_F_REPLY | (is_error ? ERPC_F_ERROR : 0);
    return erpc_write_frame(w->fd, type, flags, req, payload, len, err, errcap);
}

static int fail(Worker *w, uint32_t req, const char *msg, char *err, size_t errcap) {
    const char *text = msg && *msg ? msg : "engine worker error";
    // Transport errors from the reply are returned to the serve loop; command
    // errors themselves do not tear the session down.
    return reply(w, req, ERPC_ERROR, 1, text, (uint32_t)strlen(text), err, errcap);
}

static int no_runtime(Worker *w, uint32_t req, char *err, size_t errcap) {
    return fail(w, req, "no model is loaded", err, errcap);
}

// Borrow a length-prefixed byte range and make a NUL-terminated copy. Returns
// NULL (with *bad set) when the field is truncated, contains an embedded NUL,
// or is too large for a C string.
static char *read_text(ErpcReader *r, int *bad) {
    uint32_t n = erpc_reader_u32(r);
    if (r->err) { *bad = 1; return NULL; }
    const unsigned char *p = erpc_reader_bytes(r, n);
    if (!p || memchr(p, 0, n)) { *bad = 1; return NULL; }
    char *s = malloc((size_t)n + 1);
    if (!s) { *bad = 1; return NULL; }
    if (n) memcpy(s, p, n);
    s[n] = 0;
    return s;
}

static int handle_load(Worker *w, const ErpcHeader *h, ErpcReader *r,
                       char *err, size_t errcap) {
    int bad = 0;
    char *path = read_text(r, &bad);
    uint32_t n_ctx = erpc_reader_u32(r);
    uint64_t seed = erpc_reader_u64(r);
    if (bad || r->err || !path || !*path) {
        free(path);
        return fail(w, h->request_id, "LOAD needs a non-empty model path", err, errcap);
    }
    if (n_ctx > (uint32_t)INT_MAX) {
        free(path);
        return fail(w, h->request_id, "LOAD context is too large", err, errcap);
    }
    Runtime *nrt = rt_new(path, (int)n_ctx);
    free(path);
    if (!nrt) {
        const char *why = rt_last_error();
        char msg[512];
        snprintf(msg, sizeof msg, "cannot load model: %s",
                 why && *why ? why : "unknown error");
        return fail(w, h->request_id, msg, err, errcap);
    }
    if (w->rt) rt_free(w->rt);
    w->rt = nrt;
    rt_seed(w->rt, seed);

    unsigned char buf[512];
    ErpcWriter out;
    erpc_writer_init(&out, buf, sizeof buf);
    erpc_writer_u32(&out, (uint32_t)rt_n_ctx(w->rt));
    erpc_writer_u32(&out, (uint32_t)rt_n_vocab(w->rt));
    erpc_writer_u32(&out, (uint32_t)rt_is_gemma4(w->rt));
    erpc_writer_str(&out, rt_backend_name(w->rt));
    if (out.err)
        return fail(w, h->request_id, "LOADED reply overflow", err, errcap);
    return reply(w, h->request_id, ERPC_LOADED, 0, buf, (uint32_t)out.len, err, errcap);
}

static int handle_encode(Worker *w, const ErpcHeader *h, ErpcReader *r,
                         char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    int bad = 0;
    char *text = read_text(r, &bad);
    if (bad || r->err) {
        free(text);
        return fail(w, h->request_id, "ENCODE payload is malformed", err, errcap);
    }
    int cap = rt_n_ctx(w->rt);
    if (cap <= 0) cap = 1;
    int *ids = malloc((size_t)cap * sizeof *ids);
    if (!ids) {
        free(text);
        return fail(w, h->request_id, "out of memory for token ids", err, errcap);
    }
    int n = rt_encode(w->rt, text, ids, cap);
    free(text);
    if (n < 0) {
        free(ids);
        return fail(w, h->request_id, "ENCODE failed", err, errcap);
    }
    uint32_t len = 4 + (uint32_t)n * 4;
    unsigned char *buf = malloc(len ? len : 1);
    if (!buf) {
        free(ids);
        return fail(w, h->request_id, "out of memory for IDS reply", err, errcap);
    }
    ErpcWriter out;
    erpc_writer_init(&out, buf, len);
    erpc_writer_tokens(&out, ids, (uint32_t)n);
    free(ids);
    int rc = out.err ? fail(w, h->request_id, "IDS reply overflow", err, errcap)
                     : reply(w, h->request_id, ERPC_IDS, 0, buf, (uint32_t)out.len,
                             err, errcap);
    free(buf);
    return rc;
}

static int handle_prefill(Worker *w, const ErpcHeader *h, ErpcReader *r,
                          char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    uint32_t n = erpc_reader_u32(r);
    if (r->err || n > (uint32_t)rt_n_ctx(w->rt)) {
        return fail(w, h->request_id, "PREFILL token count is invalid", err, errcap);
    }
    int *ids = n ? malloc((size_t)n * sizeof *ids) : NULL;
    if (n && !ids)
        return fail(w, h->request_id, "out of memory for PREFILL", err, errcap);
    for (uint32_t i = 0; i < n; i++) ids[i] = (int)erpc_reader_i32(r);
    int rc;
    if (r->err || rt_prefill(w->rt, ids, (int)n)) {
        rc = fail(w, h->request_id, "PREFILL failed", err, errcap);
    } else {
        rc = reply(w, h->request_id, ERPC_OK, 0, NULL, 0, err, errcap);
    }
    free(ids);
    return rc;
}

static int handle_feed(Worker *w, const ErpcHeader *h, ErpcReader *r,
                       char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    int id = erpc_reader_i32(r);
    if (r->err) return fail(w, h->request_id, "FEED payload is malformed", err, errcap);
    if (rt_feed(w->rt, id))
        return fail(w, h->request_id, "FEED failed", err, errcap);
    return reply(w, h->request_id, ERPC_OK, 0, NULL, 0, err, errcap);
}

static int handle_sample(Worker *w, const ErpcHeader *h, ErpcReader *r,
                         char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    SampleParams p;
    int ok = erpc_reader_sample(r, &p);
    if (!ok || r->err) {
        erpc_sample_free(&p);
        return fail(w, h->request_id, "SAMPLE parameters are malformed", err, errcap);
    }
    int tok = rt_sample(w->rt, &p);
    erpc_sample_free(&p);
    if (tok < 0) return fail(w, h->request_id, "SAMPLE failed", err, errcap);
    unsigned char buf[4];
    erpc_put_u32(buf, (uint32_t)tok);
    return reply(w, h->request_id, ERPC_TOKEN, 0, buf, sizeof buf, err, errcap);
}

static int handle_greedy(Worker *w, const ErpcHeader *h, ErpcReader *r,
                         char *err, size_t errcap) {
    (void)r;
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    int tok = rt_greedy(w->rt);
    if (tok < 0) return fail(w, h->request_id, "GREEDY failed", err, errcap);
    unsigned char buf[4];
    erpc_put_u32(buf, (uint32_t)tok);
    return reply(w, h->request_id, ERPC_TOKEN, 0, buf, sizeof buf, err, errcap);
}

static int handle_piece(Worker *w, const ErpcHeader *h, ErpcReader *r,
                        char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    int id = erpc_reader_i32(r);
    if (r->err) return fail(w, h->request_id, "PIECE payload is malformed", err, errcap);
    char piece[8192];
    int n = rt_piece(w->rt, id, piece, (int)sizeof piece);
    if (n < 0) return fail(w, h->request_id, "PIECE failed", err, errcap);
    if (n > (int)sizeof piece) n = (int)sizeof piece;
    unsigned char buf[4 + sizeof piece];
    ErpcWriter out;
    erpc_writer_init(&out, buf, sizeof buf);
    erpc_writer_bytes(&out, piece, (uint32_t)n);
    if (out.err) return fail(w, h->request_id, "piece is too large", err, errcap);
    return reply(w, h->request_id, ERPC_TEXT, 0, buf, (uint32_t)out.len, err, errcap);
}

static int handle_pos(Worker *w, const ErpcHeader *h, ErpcReader *r,
                      char *err, size_t errcap) {
    (void)r;
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    unsigned char buf[8];
    ErpcWriter out;
    erpc_writer_init(&out, buf, sizeof buf);
    erpc_writer_u32(&out, (uint32_t)rt_pos(w->rt));
    erpc_writer_u32(&out, (uint32_t)rt_n_ctx(w->rt));
    return reply(w, h->request_id, ERPC_STATUS, 0, buf, (uint32_t)out.len,
                 err, errcap);
}

static int handle_is_eog(Worker *w, const ErpcHeader *h, ErpcReader *r,
                         char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    int id = erpc_reader_i32(r);
    if (r->err) return fail(w, h->request_id, "IS_EOG payload is malformed", err, errcap);
    unsigned char buf[4];
    erpc_put_u32(buf, rt_is_eog(w->rt, id) ? 1u : 0u);
    return reply(w, h->request_id, ERPC_BOOL, 0, buf, sizeof buf, err, errcap);
}

static int handle_snap_save(Worker *w, const ErpcHeader *h, ErpcReader *r,
                            char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    int bad = 0;
    char *path = read_text(r, &bad);
    if (bad || r->err || !path || !*path) {
        free(path);
        return fail(w, h->request_id, "SNAP_SAVE needs a non-empty path", err, errcap);
    }
    RtSnap *s = rt_snapshot(w->rt);
    int rc = s ? rt_snapshot_save(s, path) : -1;
    rt_snapshot_free(s);
    free(path);
    if (rc) return fail(w, h->request_id, "SNAP_SAVE failed", err, errcap);
    return reply(w, h->request_id, ERPC_OK, 0, NULL, 0, err, errcap);
}

static int handle_snap_load(Worker *w, const ErpcHeader *h, ErpcReader *r,
                            char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    int bad = 0;
    char *path = read_text(r, &bad);
    if (bad || r->err || !path || !*path) {
        free(path);
        return fail(w, h->request_id, "SNAP_LOAD needs a non-empty path", err, errcap);
    }
    RtSnap *s = rt_snapshot_load(w->rt, path);
    free(path);
    int rc = s ? rt_restore(w->rt, s) : -1;
    rt_snapshot_free(s);
    if (rc) return fail(w, h->request_id, "SNAP_LOAD failed", err, errcap);
    unsigned char buf[8];
    ErpcWriter out;
    erpc_writer_init(&out, buf, sizeof buf);
    erpc_writer_u32(&out, (uint32_t)rt_pos(w->rt));
    erpc_writer_u32(&out, (uint32_t)rt_n_ctx(w->rt));
    return reply(w, h->request_id, ERPC_STATUS, 0, buf, (uint32_t)out.len,
                 err, errcap);
}

static int handle(Worker *w, const ErpcHeader *h, ErpcReader *r,
                  char *err, size_t errcap) {
    switch (h->type) {
    case ERPC_LOAD:    return handle_load(w, h, r, err, errcap);
    case ERPC_FREE:
        if (w->rt) { rt_free(w->rt); w->rt = NULL; }
        return reply(w, h->request_id, ERPC_FREED, 0, NULL, 0, err, errcap);
    case ERPC_RESET:
        if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
        rt_reset(w->rt);
        return reply(w, h->request_id, ERPC_OK, 0, NULL, 0, err, errcap);
    case ERPC_ENCODE:  return handle_encode(w, h, r, err, errcap);
    case ERPC_PREFILL: return handle_prefill(w, h, r, err, errcap);
    case ERPC_FEED:    return handle_feed(w, h, r, err, errcap);
    case ERPC_SAMPLE:  return handle_sample(w, h, r, err, errcap);
    case ERPC_GREEDY:  return handle_greedy(w, h, r, err, errcap);
    case ERPC_PIECE:   return handle_piece(w, h, r, err, errcap);
    case ERPC_POS:     return handle_pos(w, h, r, err, errcap);
    case ERPC_IS_EOG:  return handle_is_eog(w, h, r, err, errcap);
    case ERPC_PING:
        return reply(w, h->request_id, ERPC_OK, 0, NULL, 0, err, errcap);
    case ERPC_SNAP_SAVE: return handle_snap_save(w, h, r, err, errcap);
    case ERPC_SNAP_LOAD: return handle_snap_load(w, h, r, err, errcap);
    default:
        return fail(w, h->request_id, "unknown engine command", err, errcap);
    }
}

int engine_worker_serve(int fd, char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (fd < 0) {
        if (err && errcap) snprintf(err, errcap, "engine_worker: bad fd");
        return -1;
    }
    Worker w = { .fd = fd, .rt = NULL };
    int rc = 0;
    for (;;) {
        ErpcHeader h;
        void *payload = NULL;
        int rr = erpc_read_frame(fd, &h, &payload, err, errcap);
        if (rr == 0) break;
        if (rr < 0) { rc = -1; break; }
        ErpcReader r;
        erpc_reader_init(&r, payload, h.payload_len);
        if (handle(&w, &h, &r, err, errcap)) {
            free(payload);
            rc = -1;
            break;
        }
        free(payload);
        if (r.err) {
            // A command with trailing garbage is still answered above; an
            // unread field is a protocol error only for the handler that
            // needed it. Keep the session alive for the next frame.
        }
    }
    if (w.rt) rt_free(w.rt);
    return rc;
}
