// kepler.c — public API of libkepler.
//
// Thin, typed wrapper over runtime.c: it adds status codes, an error buffer,
// a reference-counted model and a session handle. The engine itself
// (model loader, tokenizer, GPU forward) lives in the other sources; keeping
// this file small makes the ABI easy to review.
#include "kepler.h"
#include "runtime.h"
#include "gpu.h"
#include "kl_queue.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>

#ifndef KEPLER_VERSION
#define KEPLER_VERSION "0.2.0"
#endif

const char *kepler_version(void) { return KEPLER_VERSION; }

int kepler_api_version(void) { return KEPLER_API_VERSION; }

struct kl_model {
    RtModel *r;
    int      refs;
    KlQueue *queue;   // one device: serialise kv_generate-driven forwards
};

struct kl_session {
    Runtime  *rt;
    kl_model *m;      // holds one reference for the session's lifetime
    _Atomic int cancel;
    int timeout_ms;
};

static long long mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

void kl_error_init(kl_error *err) {
    if (!err) return;
    err->code = KL_OK;
    err->msg[0] = '\0';
}

void kl_model_opts_default(kl_model_opts *o) {
    if (!o) return;
    o->struct_size = sizeof *o;
    o->use_gpu = 1;
    o->n_gpu_layers = -1;
    o->n_ctx = 0;
}

void kl_session_opts_default(kl_session_opts *o) {
    if (!o) return;
    o->struct_size = sizeof *o;
    o->n_ctx = 0;
    o->n_threads = 0;
    o->kv_k = 0;
    o->kv_v = 0;
}

// Copy a caller's option struct into a default-filled one, honouring
// struct_size so a future/growing struct (or an API 1 caller that only has
// the three ints) is read for the bytes it actually has. A zero size means
// the documented zero-initialised struct, i.e. the API 1 layout.
static void model_opts_copy(kl_model_opts *dst, const kl_model_opts *src) {
    kl_model_opts_default(dst);
    if (!src) return;
    size_t n = src->struct_size;
    if (n == 0) n = 3 * sizeof(int);          // API 1: use_gpu, layers, ctx
    if (n > sizeof *dst) n = sizeof *dst;
    memcpy(dst, src, n);
    dst->struct_size = sizeof *dst;
}

static void session_opts_copy(kl_session_opts *dst, const kl_session_opts *src) {
    kl_session_opts_default(dst);
    if (!src) return;
    size_t n = src->struct_size;
    if (n == 0) n = 4 * sizeof(int);          // API 1: n_ctx, threads, kv_k/v
    if (n > sizeof *dst) n = sizeof *dst;
    memcpy(dst, src, n);
    dst->struct_size = sizeof *dst;
}

static kl_status fail(kl_error *err, kl_status code, const char *fmt, ...) {
    if (err) {
        err->code = code;
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err->msg, sizeof err->msg, fmt, ap);
        va_end(ap);
    }
    return code;
}

static kl_status ok(kl_error *err) {
    if (err) { err->code = KL_OK; err->msg[0] = '\0'; }
    return KL_OK;
}

// The engine reads its split policy from the environment. Set it for the
// duration of the load, then restore, so several options can coexist in one
// process (a sequential operation; do not load models concurrently).
typedef struct { char *cpu, *layers; } SavedEnv;

static void env_save(SavedEnv *s) {
    const char *a = getenv("KLLM_CPU"), *b = getenv("KLLM_GPU_LAYERS");
    s->cpu = a ? strdup(a) : NULL;
    s->layers = b ? strdup(b) : NULL;
}
static void env_restore(SavedEnv *s) {
    if (s->cpu) setenv("KLLM_CPU", s->cpu, 1); else unsetenv("KLLM_CPU");
    if (s->layers) setenv("KLLM_GPU_LAYERS", s->layers, 1); else unsetenv("KLLM_GPU_LAYERS");
    free(s->cpu); free(s->layers);
}

// ---- device ---------------------------------------------------------------

int kl_device_count(void) { return gpu_device_count(); }

kl_status kl_device_query(int index, kl_device_info *out, kl_error *err) {
    if (!out) return fail(err, KL_EINVAL, "out is required");
    memset(out, 0, sizeof *out);
    if (index < 0) return fail(err, KL_EINVAL, "device index must be >= 0");
    if (!gpu_device_count())
        return fail(err, KL_EGPU, "no CUDA device: %s",
                    gpu_last_error()[0] ? gpu_last_error() : "libcuda not found");
    if (gpu_query_device(index, out->name, (int)sizeof out->name,
                         &out->sm, &out->n_sm, &out->vram_total))
        return fail(err, KL_ENOENT, "%s", gpu_last_error());
    out->index = index;
    // Free VRAM and graph capture are per process context: only the device
    // this process drives can report them. Other cards still enumerate.
    int active = gpu_device_index();
    if (index == active) {
        gpu_mem_info(&out->vram_free, &out->vram_total);
        out->has_graphs = gpu_graph_supported();
    }
    return ok(err);
}

kl_status kl_device_caps(int index, kl_caps *out, kl_error *err) {
    if (!out) return fail(err, KL_EINVAL, "out is required");
    memset(out, 0, sizeof *out);
    if (index < 0) return fail(err, KL_EINVAL, "device index must be >= 0");
    if (!gpu_device_count())
        return fail(err, KL_EGPU, "no CUDA device: %s",
                    gpu_last_error()[0] ? gpu_last_error() : "libcuda not found");
    GpuCaps c;
    if (gpu_query_caps(index, &c))
        return fail(err, KL_ENOENT, "%s", gpu_last_error());
    out->index = c.index;
    out->sm = c.sm;
    out->n_sm = c.n_sm;
    out->has_graph = c.has_graph;
    out->has_fp16 = c.has_fp16;
    out->has_dp4a = c.has_dp4a;
    out->unified_addr = c.unified_addr;
    out->max_threads = c.max_threads;
    out->shared_mem = c.shared_mem;
    out->driver_version = c.driver_version;
    out->vram_total = c.vram_total;
    out->vram_free = c.vram_free;
    out->bandwidth = c.bandwidth;
    snprintf(out->name, sizeof out->name, "%s", c.name);
    return ok(err);
}

// ---- model ----------------------------------------------------------------

// The engine still takes use_gpu/n_gpu_layers through environment variables,
// so two concurrent loads could otherwise see each other's values. Model loads
// are heavy and share the process-wide GPU context anyway; serialise them and
// leave the documented "kl_model is thread-safe after load" contract intact.
static pthread_mutex_t g_load_mtx = PTHREAD_MUTEX_INITIALIZER;

static kl_status model_load_impl(const char *path, const kl_model_opts *opt,
                                 kl_model **out, kl_error *err) {
    if (!path || !out) return fail(err, KL_EINVAL, "path and out are required");
    *out = NULL;
    if (access(path, R_OK) != 0)
        return fail(err, KL_ENOENT, "cannot open %s", path);
    kl_model_opts def;
    model_opts_copy(&def, opt);
    opt = &def;

    SavedEnv se;
    env_save(&se);
    if (opt->use_gpu == 0) setenv("KLLM_CPU", "1", 1);
    else unsetenv("KLLM_CPU");
    if (opt->n_gpu_layers >= 0) {
        char buf[24];
        snprintf(buf, sizeof buf, "%d", opt->n_gpu_layers);
        setenv("KLLM_GPU_LAYERS", buf, 1);
    } else {
        unsetenv("KLLM_GPU_LAYERS");
    }

    RtModel *r = rt_model_load(path, opt->n_ctx);
    env_restore(&se);

    if (!r) {
        const char *why = rt_last_error();
        return fail(err, KL_EIO, "cannot load %s: %s", path,
                    why && *why ? why : "engine refused the model (see stderr)");
    }
    kl_model *m = calloc(1, sizeof *m);
    if (!m) { rt_model_free(r); return fail(err, KL_ENOMEM, "out of memory"); }
    m->queue = kl_queue_new();
    if (!m->queue) {
        rt_model_free(r);
        free(m);
        return fail(err, KL_ENOMEM, "out of memory");
    }
    m->r = r;
    m->refs = 1;
    *out = m;
    return ok(err);
}

kl_status kl_model_load(const char *path, const kl_model_opts *opt,
                        kl_model **out, kl_error *err) {
    pthread_mutex_lock(&g_load_mtx);
    kl_status st = model_load_impl(path, opt, out, err);
    pthread_mutex_unlock(&g_load_mtx);
    return st;
}

void kl_model_ref(kl_model *m) {
    if (m) m->refs++;
}

static void model_release(kl_model *m) {
    if (!m || m->refs <= 0) return;
    if (--m->refs > 0) return;
    kl_queue_free(m->queue);
    rt_model_free(m->r);
    free(m);
}

void kl_model_unref(kl_model *m) { model_release(m); }

int kl_model_n_layer(const kl_model *m) { return m ? rt_model_n_layer(m->r) : 0; }
int kl_model_n_ctx(const kl_model *m)   { return m ? rt_model_n_ctx(m->r) : 0; }
int kl_model_n_vocab(const kl_model *m) { return m ? rt_model_n_vocab(m->r) : 0; }
int kl_model_on_gpu(const kl_model *m)  { return m ? rt_model_gpu_active(m->r) : 0; }
size_t kl_model_state_bytes(const kl_model *m, const kl_session_opts *o) {
    if (!m) return 0;
    kl_session_opts def;
    session_opts_copy(&def, o);
    return rt_model_state_bytes(m->r, def.n_ctx);
}

// ---- session --------------------------------------------------------------

kl_status kl_session_new(kl_model *m, const kl_session_opts *opt,
                         kl_session **out, kl_error *err) {
    if (!m || !out) return fail(err, KL_EINVAL, "model and out are required");
    *out = NULL;
    kl_session_opts def;
    session_opts_copy(&def, opt);
    opt = &def;
    int want_ctx = opt->n_ctx;
    int model_ctx = rt_model_n_ctx(m->r);
    if (want_ctx > model_ctx)
        return fail(err, KL_ECTX,
                    "session ctx %d exceeds model context %d", want_ctx, model_ctx);

    Runtime *rt = rt_session_new_ctx(m->r, want_ctx);
    if (!rt) {
        const char *why = rt_last_error();
        return fail(err, KL_ENOMEM, "%s", why && *why ? why : "cannot allocate session state");
    }

    kl_session *s = calloc(1, sizeof *s);
    if (!s) { rt_session_free(rt); return fail(err, KL_ENOMEM, "out of memory"); }
    s->rt = rt;
    s->m = m;
    m->refs++;              // keep the model alive behind the session
    *out = s;
    return ok(err);
}

void kl_session_free(kl_session *s) {
    if (!s) return;
    kl_model *m = s->m;
    rt_session_free(s->rt);
    free(s);
    model_release(m);
}

kl_status kl_session_reset(kl_session *s) {
    if (!s) return KL_EINVAL;
    atomic_store(&s->cancel, 0);
    rt_reset(s->rt);
    return KL_OK;
}

void kl_session_cancel(kl_session *s) {
    if (!s) return;
    atomic_store(&s->cancel, 1);
    // A cancelled session may be waiting in the device queue; wake it now
    // instead of letting it sit until the next slice.
    kl_queue_wake(s->m->queue);
}

void kl_session_set_timeout(kl_session *s, int timeout_ms) {
    if (s) s->timeout_ms = timeout_ms > 0 ? timeout_ms : 0;
}

int kl_session_n_ctx(const kl_session *s) { return s ? rt_n_ctx(s->rt) : 0; }
int kl_session_pos(const kl_session *s)   { return s ? rt_pos(s->rt) : 0; }
const char *kl_session_backend(const kl_session *s) {
    return s ? rt_backend_name(s->rt) : "none";
}
int kl_session_eos(const kl_session *s)   { return s ? rt_eos(s->rt) : -1; }
int kl_session_is_eog(const kl_session *s, int id) {
    return s ? rt_is_eog(s->rt, id) : 0;
}

kl_status kl_encode(kl_session *s, const char *text, int *ids, int cap, int *n) {
    if (!s || !text || !ids || cap <= 0) return KL_EINVAL;
    int got = rt_encode(s->rt, text, ids, cap);
    if (got < 0) return KL_EINVAL;
    if (n) *n = got;
    return KL_OK;
}

kl_status kl_prefill(kl_session *s, const int *ids, int n) {
    if (!s || !ids || n <= 0) return KL_EINVAL;
    return rt_prefill(s->rt, ids, n) == 0 ? KL_OK : KL_EINVAL;
}

kl_status kl_feed(kl_session *s, int token) {
    if (!s) return KL_EINVAL;
    return rt_feed(s->rt, token) == 0 ? KL_OK : KL_EINVAL;
}

kl_status kl_sample(kl_session *s, const SampleParams *p, int *token) {
    if (!s || !token) return KL_EINVAL;
    SampleParams def;
    if (!p) { sp_defaults(&def); p = &def; }
    int t = rt_sample(s->rt, p);
    if (t < 0) return KL_EINVAL;
    *token = t;
    return KL_OK;
}

const float *kl_logits(kl_session *s) { return s ? rt_logits(s->rt) : NULL; }

kl_status kl_generate(kl_session *s, const int *prompt, int n,
                      const SampleParams *p, kl_token_fn fn, void *ud) {
    if (!s || !prompt || n <= 0) return KL_EINVAL;
    atomic_store(&s->cancel, 0);
    long long deadline = s->timeout_ms > 0 ? mono_ms() + s->timeout_ms : 0;

    // One device per model, one forward pass at a time. Sessions queue in
    // arrival order; the wait honours the same cancellation flag and timeout
    // as the token loop, so a busy device yields KL_ECANCELED/KL_ETIMEDOUT
    // instead of blocking a caller forever.
    KlQueueNode node;
    int qrc = kl_queue_acquire(s->m->queue, &node, deadline, &s->cancel);
    if (qrc == KLQ_CANCELED) return KL_ECANCELED;
    if (qrc == KLQ_TIMEOUT)  return KL_ETIMEDOUT;
    if (qrc != KLQ_OK)       return KL_EIO;

    kl_status st = KL_OK;
    if (rt_prefill(s->rt, prompt, n) != 0) { st = KL_EINVAL; goto done; }

    SampleParams def;
    if (!p) { sp_defaults(&def); p = &def; }

    for (;;) {
        if (atomic_load(&s->cancel)) { st = KL_ECANCELED; break; }
        if (deadline && mono_ms() >= deadline) { st = KL_ETIMEDOUT; break; }
        int id = rt_sample(s->rt, p);
        if (id < 0) { st = KL_EIO; break; }
        const unsigned char *bytes = NULL;
        int len = rt_token_bytes(s->rt, id, &bytes);
        char *piece = NULL;
        if (len > 0 && bytes) {
            piece = malloc((size_t)len + 1);
            if (!piece) { st = KL_ENOMEM; break; }
            memcpy(piece, bytes, (size_t)len);
            piece[len] = '\0';
        }
        int stop = rt_is_eog(s->rt, id);
        int rc = fn ? fn(ud, id, piece ? piece : "", stop) : 0;
        free(piece);
        if (rc || stop) break;
        if (atomic_load(&s->cancel)) { st = KL_ECANCELED; break; }
        if (deadline && mono_ms() >= deadline) { st = KL_ETIMEDOUT; break; }
        if (rt_feed(s->rt, id) != 0) { st = KL_ECTX; break; }
    }

done:
    kl_queue_release(s->m->queue);
    return st;
}
