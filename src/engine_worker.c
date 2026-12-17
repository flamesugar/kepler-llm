// engine_worker.c — executes the framed engine protocol against a Runtime.
//
// This is the process side of the worker seam: no tensors cross the socket,
// only commands, token ids, text pieces and statistics. The same serve loop is
// used by tools/engine_worker (Unix socket) and by tests (socketpair).
#include "engine_worker.h"
#include "engine_rpc.h"
#include "runtime.h"

#include <limits.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int      id;
    Runtime *rt;
} WSession;

// One model, possibly several sessions. Every command except LOAD/FREE and
// the SESSION_* family operates on the current session (`rt`). Sessions share
// the weights and tokenizer through `model`; KV/recurrent state/history stay
// per session.
typedef struct {
    char   *name;
    RtSnap *snap;
    size_t  bytes;
    unsigned long used;   // LRU stamp
} WParked;

typedef struct {
    int      fd;
    RtModel *model;
    Runtime *rt;          // current session, NULL when none
    WSession *sess;
    int      n_sess, cap_sess;
    int      next_sid;
    WParked *parked;      // named in-RAM snapshots, LRU by `used`
    int      n_parked, cap_parked;
    size_t   parked_bytes, parked_cap;
    unsigned long park_clock;
} Worker;

static int reply_flags(Worker *w, uint32_t req, uint16_t type, uint32_t flags,
                       const void *payload, uint32_t len,
                       char *err, size_t errcap) {
    return erpc_write_frame(w->fd, type, flags, req, payload, len, err, errcap);
}

static int reply(Worker *w, uint32_t req, uint16_t type, int is_error,
                 const void *payload, uint32_t len, char *err, size_t errcap) {
    uint32_t flags = ERPC_F_REPLY | (is_error ? ERPC_F_ERROR : 0);
    return reply_flags(w, req, type, flags, payload, len, err, errcap);
}

static int fail(Worker *w, uint32_t req, const char *msg, char *err, size_t errcap) {
    const char *text = msg && *msg ? msg : "engine worker error";
    // Transport errors from the reply are returned to the serve loop; command
    // errors themselves do not tear the session down.
    return reply(w, req, ERPC_ERROR, 1, text, (uint32_t)strlen(text), err, errcap);
}

static int no_runtime(Worker *w, uint32_t req, char *err, size_t errcap) {
    return fail(w, req, w->model ? "no active session" : "no model is loaded",
                err, errcap);
}

static int find_session(const Worker *w, int sid) {
    for (int i = 0; i < w->n_sess; i++)
        if (w->sess[i].id == sid) return i;
    return -1;
}

static int add_session(Worker *w, int sid, Runtime *rt) {
    if (w->n_sess == w->cap_sess) {
        int ncap = w->cap_sess ? w->cap_sess * 2 : 4;
        WSession *ns = realloc(w->sess, (size_t)ncap * sizeof *ns);
        if (!ns) return -1;
        w->sess = ns;
        w->cap_sess = ncap;
    }
    w->sess[w->n_sess].id = sid;
    w->sess[w->n_sess].rt = rt;
    w->n_sess++;
    return 0;
}

static void worker_clear_parked(Worker *w) {
    for (int i = 0; i < w->n_parked; i++) {
        free(w->parked[i].name);
        rt_snapshot_free(w->parked[i].snap);
    }
    free(w->parked);
    w->parked = NULL;
    w->n_parked = w->cap_parked = 0;
    w->parked_bytes = 0;
    w->park_clock = 0;
}

// Drop every session, its parked snapshots and the model. Sessions borrow the
// model, so they go first; the model is freed last.
static void worker_clear(Worker *w) {
    for (int i = 0; i < w->n_sess; i++) rt_session_free(w->sess[i].rt);
    free(w->sess);
    w->sess = NULL;
    w->n_sess = w->cap_sess = 0;
    w->rt = NULL;
    worker_clear_parked(w);
    if (w->model) rt_model_free(w->model);
    w->model = NULL;
    w->next_sid = (int)ERPC_DEFAULT_SESSION + 1;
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
    RtModel *nm = rt_model_load(path, (int)n_ctx);
    free(path);
    if (!nm) {
        const char *why = rt_last_error();
        char msg[512];
        snprintf(msg, sizeof msg, "cannot load model: %s",
                 why && *why ? why : "unknown error");
        return fail(w, h->request_id, msg, err, errcap);
    }
    Runtime *nrt = rt_session_new(nm);
    if (!nrt) {
        const char *why = rt_last_error();
        rt_model_free(nm);
        char msg[512];
        snprintf(msg, sizeof msg, "cannot create session: %s",
                 why && *why ? why : "unknown error");
        return fail(w, h->request_id, msg, err, errcap);
    }
    rt_seed(nrt, seed);
    worker_clear(w);
    w->model = nm;
    if (add_session(w, (int)ERPC_DEFAULT_SESSION, nrt)) {
        rt_session_free(nrt);
        rt_model_free(nm);
        w->model = NULL;
        return fail(w, h->request_id, "out of memory for session table", err, errcap);
    }
    w->rt = nrt;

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

static int handle_prefill_auto(Worker *w, const ErpcHeader *h, ErpcReader *r,
                               char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    uint32_t n = erpc_reader_u32(r);
    if (r->err || n > (uint32_t)rt_n_ctx(w->rt))
        return fail(w, h->request_id, "PREFILL_AUTO token count is invalid",
                    err, errcap);
    int *ids = n ? malloc((size_t)n * sizeof *ids) : NULL;
    if (n && !ids)
        return fail(w, h->request_id, "out of memory for PREFILL_AUTO", err, errcap);
    for (uint32_t i = 0; i < n; i++) ids[i] = (int)erpc_reader_i32(r);
    if (r->err) {
        free(ids);
        return fail(w, h->request_id, "PREFILL_AUTO payload is malformed",
                    err, errcap);
    }
    int ni = (int)n;
    int best = rt_reusable_prefix(w->rt, ids, ni);
    int best_i = -1;
    for (int i = 0; i < w->n_parked; i++) {
        int m = rt_snapshot_match(w->parked[i].snap, ids, ni);
        if (m > best) { best = m; best_i = i; }
    }
    int rc = 0;
    if (best_i >= 0) {
        if (rt_restore(w->rt, w->parked[best_i].snap)) {
            free(ids);
            return fail(w, h->request_id, "PREFILL_AUTO: restore failed",
                        err, errcap);
        }
        w->parked[best_i].used = ++w->park_clock;
    }
    if (best < ni && rt_prefill(w->rt, ids + best, ni - best)) {
        free(ids);
        return fail(w, h->request_id, "PREFILL_AUTO failed", err, errcap);
    }
    free(ids);
    unsigned char buf[8];
    ErpcWriter out;
    erpc_writer_init(&out, buf, sizeof buf);
    erpc_writer_u32(&out, (uint32_t)best);
    erpc_writer_u32(&out, (uint32_t)rt_pos(w->rt));
    if (out.err)
        return fail(w, h->request_id, "PREFILL_AUTO reply overflow", err, errcap);
    return reply(w, h->request_id, ERPC_STATUS, 0, buf, (uint32_t)out.len,
                 err, errcap);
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

// Poll the connection between tokens for a CANCEL aimed at `req`. Returns 1
// when cancelled, 0 otherwise, and -1 on a transport/protocol error. A frame
// that is not CANCEL during GENERATE is a protocol error: the client must not
// have another request outstanding while consuming a token stream.
static int poll_cancel(Worker *w, uint32_t req, char *err, size_t errcap) {
    struct pollfd pfd = { .fd = w->fd, .events = POLLIN };
    int pr = poll(&pfd, 1, 0);
    if (pr <= 0) return 0;
    if (!(pfd.revents & POLLIN)) {
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            snprintf(err, errcap, "connection closed during GENERATE");
            return -1;
        }
        return 0;
    }
    ErpcHeader h;
    void *body = NULL;
    int rr = erpc_read_frame(w->fd, &h, &body, err, errcap);
    if (rr <= 0) {
        if (rr == 0) snprintf(err, errcap, "connection closed during GENERATE");
        return -1;
    }
    free(body);
    if (h.type == ERPC_CANCEL && h.request_id == req) return 1;
    snprintf(err, errcap, "unexpected frame type %u during GENERATE", h.type);
    return -1;
}

static int handle_generate(Worker *w, const ErpcHeader *h, ErpcReader *r,
                           char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    uint32_t max_new = erpc_reader_u32(r);
    int stop_eog = erpc_reader_u32(r) ? 1 : 0;
    SampleParams p;
    int ok = erpc_reader_sample(r, &p);
    if (!ok || r->err) {
        erpc_sample_free(&p);
        return fail(w, h->request_id, "GENERATE parameters are malformed",
                    err, errcap);
    }
    if (max_new > (uint32_t)INT_MAX) {
        erpc_sample_free(&p);
        return fail(w, h->request_id, "GENERATE length is too large", err, errcap);
    }
    int rc = 0;
    unsigned emitted = 0;
    for (uint32_t i = 0; i < max_new; i++) {
        int pc = poll_cancel(w, h->request_id, err, errcap);
        if (pc < 0) { rc = -1; break; }
        if (pc > 0) {
            rc = reply(w, h->request_id, ERPC_CANCELLED, 0, NULL, 0,
                       err, errcap);
            erpc_sample_free(&p);
            return rc;
        }
        int tok = rt_sample(w->rt, &p);
        if (tok < 0) {
            rc = fail(w, h->request_id, "GENERATE sampling failed", err, errcap);
            break;
        }
        unsigned char tb[4];
        erpc_put_u32(tb, (uint32_t)tok);
        if (reply_flags(w, h->request_id, ERPC_TOKEN,
                        ERPC_F_REPLY | ERPC_F_MORE, tb, sizeof tb,
                        err, errcap)) {
            rc = -1;
            break;
        }
        emitted++;
        if (rt_feed(w->rt, tok)) {
            rc = fail(w, h->request_id, "GENERATE feed failed", err, errcap);
            break;
        }
        if (stop_eog && rt_is_eog(w->rt, tok)) break;
    }
    erpc_sample_free(&p);
    if (rc) return rc;
    (void)emitted;
    return reply(w, h->request_id, ERPC_OK, 0, NULL, 0, err, errcap);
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

static int handle_session_new(Worker *w, const ErpcHeader *h, ErpcReader *r,
                              char *err, size_t errcap) {
    if (!w->model) return no_runtime(w, h->request_id, err, errcap);
    uint32_t n_ctx = erpc_reader_u32(r);
    uint64_t seed = erpc_reader_u64(r);
    if (r->err || n_ctx > (uint32_t)INT_MAX)
        return fail(w, h->request_id, "SESSION_NEW payload is malformed", err, errcap);
    if (w->next_sid <= 0 || w->next_sid == INT_MAX)
        return fail(w, h->request_id, "session id space is exhausted", err, errcap);
    Runtime *nrt = rt_session_new_ctx(w->model, (int)n_ctx);
    if (!nrt) {
        const char *why = rt_last_error();
        char msg[512];
        snprintf(msg, sizeof msg, "cannot create session: %s",
                 why && *why ? why : "unknown error");
        return fail(w, h->request_id, msg, err, errcap);
    }
    rt_seed(nrt, seed);
    int sid = w->next_sid;
    if (add_session(w, sid, nrt)) {
        rt_session_free(nrt);
        return fail(w, h->request_id, "out of memory for session table", err, errcap);
    }
    w->next_sid++;
    unsigned char buf[8];
    ErpcWriter out;
    erpc_writer_init(&out, buf, sizeof buf);
    erpc_writer_u32(&out, (uint32_t)sid);
    erpc_writer_u32(&out, (uint32_t)rt_n_ctx(nrt));
    return reply(w, h->request_id, ERPC_STATUS, 0, buf, (uint32_t)out.len,
                 err, errcap);
}

static int handle_session_use(Worker *w, const ErpcHeader *h, ErpcReader *r,
                              char *err, size_t errcap) {
    uint32_t sid = erpc_reader_u32(r);
    if (r->err) return fail(w, h->request_id, "SESSION_USE payload is malformed",
                            err, errcap);
    int i = find_session(w, (int)sid);
    if (i < 0) return fail(w, h->request_id, "unknown session id", err, errcap);
    w->rt = w->sess[i].rt;
    unsigned char buf[8];
    ErpcWriter out;
    erpc_writer_init(&out, buf, sizeof buf);
    erpc_writer_u32(&out, (uint32_t)rt_pos(w->rt));
    erpc_writer_u32(&out, (uint32_t)rt_n_ctx(w->rt));
    return reply(w, h->request_id, ERPC_STATUS, 0, buf, (uint32_t)out.len,
                 err, errcap);
}

static int handle_session_free(Worker *w, const ErpcHeader *h, ErpcReader *r,
                               char *err, size_t errcap) {
    uint32_t sid = erpc_reader_u32(r);
    if (r->err) return fail(w, h->request_id, "SESSION_FREE payload is malformed",
                            err, errcap);
    int i = find_session(w, (int)sid);
    if (i < 0) return fail(w, h->request_id, "unknown session id", err, errcap);
    int was_current = w->rt == w->sess[i].rt;
    rt_session_free(w->sess[i].rt);
    for (int j = i + 1; j < w->n_sess; j++) w->sess[j - 1] = w->sess[j];
    w->n_sess--;
    if (was_current) w->rt = w->n_sess > 0 ? w->sess[0].rt : NULL;
    return reply(w, h->request_id, ERPC_OK, 0, NULL, 0, err, errcap);
}

static int find_parked(const Worker *w, const char *name) {
    for (int i = 0; i < w->n_parked; i++)
        if (!strcmp(w->parked[i].name, name)) return i;
    return -1;
}

static void drop_parked(Worker *w, int i) {
    free(w->parked[i].name);
    rt_snapshot_free(w->parked[i].snap);
    w->parked_bytes -= w->parked[i].bytes;
    for (int j = i + 1; j < w->n_parked; j++) w->parked[j - 1] = w->parked[j];
    w->n_parked--;
}

static int handle_park(Worker *w, const ErpcHeader *h, ErpcReader *r,
                       char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    int bad = 0;
    char *name = read_text(r, &bad);
    if (bad || r->err || !name || !*name) {
        free(name);
        return fail(w, h->request_id, "PARK needs a non-empty name", err, errcap);
    }
    RtSnap *s = rt_snapshot(w->rt);
    if (!s) {
        free(name);
        return fail(w, h->request_id, "PARK: session is empty or not snapshotable",
                    err, errcap);
    }
    size_t bytes = rt_snapshot_bytes(s);
    if (bytes > w->parked_cap) {
        free(name);
        rt_snapshot_free(s);
        return fail(w, h->request_id, "PARK: snapshot exceeds the park budget",
                    err, errcap);
    }
    int i = find_parked(w, name);
    if (i >= 0) drop_parked(w, i);
    while (w->parked_bytes + bytes > w->parked_cap && w->n_parked > 0) {
        int lru = 0;
        for (int j = 1; j < w->n_parked; j++)
            if (w->parked[j].used < w->parked[lru].used) lru = j;
        drop_parked(w, lru);
    }
    if (w->n_parked == w->cap_parked) {
        int ncap = w->cap_parked ? w->cap_parked * 2 : 4;
        WParked *np = realloc(w->parked, (size_t)ncap * sizeof *np);
        if (!np) {
            free(name);
            rt_snapshot_free(s);
            return fail(w, h->request_id, "out of memory for parked snapshots",
                        err, errcap);
        }
        w->parked = np;
        w->cap_parked = ncap;
    }
    w->parked[w->n_parked].name = name;
    w->parked[w->n_parked].snap = s;
    w->parked[w->n_parked].bytes = bytes;
    w->parked[w->n_parked].used = ++w->park_clock;
    w->n_parked++;
    w->parked_bytes += bytes;
    return reply(w, h->request_id, ERPC_OK, 0, NULL, 0, err, errcap);
}

static int handle_resume(Worker *w, const ErpcHeader *h, ErpcReader *r,
                         char *err, size_t errcap) {
    if (!w->rt) return no_runtime(w, h->request_id, err, errcap);
    int bad = 0;
    char *name = read_text(r, &bad);
    if (bad || r->err || !name || !*name) {
        free(name);
        return fail(w, h->request_id, "RESUME needs a non-empty name", err, errcap);
    }
    int i = find_parked(w, name);
    if (i < 0) {
        free(name);
        return fail(w, h->request_id, "RESUME: no such parked snapshot", err, errcap);
    }
    int rc = rt_restore(w->rt, w->parked[i].snap);
    if (rc) {
        free(name);
        return fail(w, h->request_id, "RESUME failed", err, errcap);
    }
    w->parked[i].used = ++w->park_clock;
    free(name);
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
        worker_clear(w);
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
    case ERPC_SESSION_NEW: return handle_session_new(w, h, r, err, errcap);
    case ERPC_SESSION_USE: return handle_session_use(w, h, r, err, errcap);
    case ERPC_SESSION_FREE: return handle_session_free(w, h, r, err, errcap);
    case ERPC_PARK:    return handle_park(w, h, r, err, errcap);
    case ERPC_RESUME:  return handle_resume(w, h, r, err, errcap);
    case ERPC_PREFILL_AUTO: return handle_prefill_auto(w, h, r, err, errcap);
    case ERPC_GENERATE: return handle_generate(w, h, r, err, errcap);
    case ERPC_CANCEL:
        // A cancel frame has no reply of its own; it is only interpreted while
        // a GENERATE is polling the socket between tokens. Idle: consume it.
        return 0;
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
    Worker w = { .fd = fd, .rt = NULL, .parked_cap = 256u << 20 };
    const char *cap_mb = getenv("KLLM_SNAP_CACHE_MB");
    if (cap_mb && *cap_mb) {
        long mb = strtol(cap_mb, NULL, 10);
        if (mb < 0) mb = 0;
        w.parked_cap = (size_t)mb << 20;
    }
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
    worker_clear(&w);
    return rc;
}
