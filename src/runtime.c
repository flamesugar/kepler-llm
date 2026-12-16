// runtime.c — glue: GGUF + tokenizer + weights + KV/recurrent state.
#include "runtime.h"
#include "chat.h"
#include "think.h"
#include "model.h"
#include "forward.h"
#include "gpu_model.h"
#include "gpu.h"
#include "kv_fmt.h"
#include "qfmt.h"
#include "tokenizer.h"
#include "config.h"
#include "clocksub.h"
#include "slots.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdarg.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>

// Last load/session failure, for callers that do not read stderr (libkepler).
static char g_rt_error[256];
static const char *rt_set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_rt_error, sizeof g_rt_error, fmt, ap);
    va_end(ap);
    return g_rt_error;
}
const char *rt_last_error(void) { return g_rt_error; }

// RtModel is the shared part: weights, tokenizer, the GPU weight upload and
// the context length. A Runtime is one session that borrows it. Stage 0's
// rt_new() still creates both and frees both, so existing callers are source
// compatible; rt_model_load()/rt_session_new() expose the split.
typedef struct RtModel RtModel;
struct RtModel {
    QwModel    m;
    QwGpu     *g;       // weight tensors; state lives in each session
    QwGpu     *g2;      // optional stage-1 weights on a second GPU (KLLM_DEVICES)
    Tokenizer *tok;
    char      *path;    // model file, for the snapshot fingerprint
    int        n_ctx;
    int        n_sessions;
    char       slot_id[SLOT_ID_MAX];   // registry entry while loaded
    long long  slot_ram_mb;            // cost reported to the slot pool
    long long  slot_vram_mb;
    int        il0;                    // first layer on the GPU (suffix plan)
    int        split_layer;            // stage-0/stage-1 layer boundary when g2 != NULL
    int        gpu_partial;            // core plan left some FFN on the CPU
    unsigned char *ffn_gpu;            // core plan mask, for the reported VRAM
};

struct Runtime {
    RtModel    *mdl;    // borrowed
    QwState    *st;
    QwGpu      *g;      // this session's GPU state (NULL on the CPU path)
    QwGpu      *g2;     // optional stage-1 GPU state on the second GPU
    int         n_ctx, pos;
    int        *hist, n_hist;
    float      *logits;
    uint64_t    rng;
    int         il0;      // first layer on the GPU (0 = fully on GPU)
    float      *hx;       // CPU->GPU hidden-state handoff for partial offload
    float      *hx_pipe;  // GPU0->GPU1 hidden-state handoff for 2-GPU split
    int         hx_pipe_pinned;
    int         owns_model;
};

static int parse_dual_devices(int devs[2]) {
    const char *env = getenv("KLLM_DEVICES");
    if (!env || !*env) return 0;
    int a = -1, b = -1;
    if (sscanf(env, "%d,%d", &a, &b) == 2 && a >= 0 && b >= 0 && a != b) {
        devs[0] = a; devs[1] = b;
        return 1;
    }
    return 0;
}

// Fill the planner's KV format from the environment (0=f16, 1=q8, 2=q4, 3=q6).
static void plan_cfg_kv(KeplerConfig *kc) {
    const char *ek = getenv("KLLM_KV_K"), *ev = getenv("KLLM_KV_V");
    if (ek) { int k = atoi(ek);
              snprintf(kc->kv_k, sizeof kc->kv_k, "%s",
                       k == 0 ? "f16" : k == 3 ? "q6_0" : "q8_0"); }
    if (ev) { int v = atoi(ev);
              snprintf(kc->kv_v, sizeof kc->kv_v, "%s",
                       v == 0 ? "f16" : v == 2 ? "q4_0" : v == 3 ? "q6_0" : "q8_0"); }
}

// Pick the smallest GPU-resident suffix (largest il0) that fits free VRAM.
// Layer weights are taken as layer_bytes/n_layer and KV/state per layer from
// the planner, so the estimate stays within a few MB of the real allocation.
static int pick_il0(RtModel *r, const char *path, int ctx, int *out,
                    unsigned long long free_b, unsigned long long total_b) {
    KeplerConfig kc;
    kc_defaults(&kc);
    kc.ctx = ctx;
    plan_cfg_kv(&kc);
    KcPlan pl;
    if (kc_plan_budget(path, &kc, &pl, free_b, total_b) ||
        !pl.budget_bytes || pl.n_layer <= 0) return -1;
    unsigned long long cap = pl.free_bytes ? pl.free_bytes : pl.budget_bytes;
    // Keep a small safety margin only. The full-model planner budgets 256 MB
    // "reserve" for the driver; for a partial suffix the exact per-layer and
    // scratch bytes are accounted below, and over-reserving costs whole layers
    // (measured on a 2.2 GB f32 model: 256 MB -> 16 GPU layers at 5.4 tok/s,
    // 48 MB -> 20 layers at 6.9 tok/s).
    unsigned long long reserve = pl.reserve_bytes;
    if (reserve > (48ULL << 20)) reserve = 48ULL << 20;
    int n = r->m.hp.n_layer;
    // Plan from the bytes the upload really allocates, layer by layer. The
    // GGUF average is ~20% low here: Q6_K is expanded to one byte per weight
    // and Q4_K/Q5_K get a packed scale+min word, so the average predicted
    // 20/32 layers where only 15 fit and the auto split then fell back to CPU.
    unsigned long long fixed = qw_gpu_shared_bytes(&r->m, ctx) + reserve;
    unsigned long long layer[QW_MAX_LAYER];
    unsigned long long suffix = 0;
    for (int il = 0; il < n; il++) {
        layer[il] = qw_gpu_layer_bytes(&r->m, il, ctx);
        suffix += layer[il];
    }
    for (int il0 = 0; il0 < n; il0++) {
        unsigned long long need = fixed + suffix;
        if (getenv("KLLM_DBG_PLAN"))
            fprintf(stderr, "[plan] il0=%d need=%llu MB cap=%llu MB layers=%d\n",
                    il0, need >> 20, cap >> 20, n - il0);
        if (need <= cap) { *out = il0; return 0; }
        suffix -= layer[il0];
    }
    return -1;
}

// Priority split: the attention/GDN part of every layer is what has to stay
// together (KV/state, the scan, the norms), while the FFN is an independent
// matmul that can run on the host. If all cores fit, spend the rest of VRAM on
// as many FFNs as possible instead of dropping whole layers. Returns 1 and
// fills ffn_gpu[] when a plan exists, 0 when even the cores do not fit.
static int pick_core_plan(RtModel *r, const char *path, int ctx, unsigned char *ffn_gpu,
                          unsigned long long *cpu_bytes,
                          unsigned long long free_b, unsigned long long total_b) {
    KeplerConfig kc;
    kc_defaults(&kc);
    kc.ctx = ctx;
    plan_cfg_kv(&kc);
    KcPlan pl;
    if (kc_plan_budget(path, &kc, &pl, free_b, total_b) ||
        !pl.budget_bytes || pl.n_layer <= 0) return 0;
    unsigned long long cap = pl.free_bytes ? pl.free_bytes : pl.budget_bytes;
    unsigned long long reserve = pl.reserve_bytes;
    // The last few MB matter here (the 4B model is within ~10 MB of fitting
    // all cores), and the exact per-layer accounting below already covers the
    // scratch, so keep only a driver-sized margin.
    if (reserve > (24ULL << 20)) reserve = 24ULL << 20;
    int n = r->m.hp.n_layer;
    unsigned long long fixed = qw_gpu_shared_bytes(&r->m, ctx) + reserve;
    unsigned long long *core = malloc((size_t)n * sizeof *core);
    unsigned long long *fb = malloc((size_t)n * sizeof *fb);
    if (!core || !fb) { free(core); free(fb); return 0; }
    unsigned long long cores = 0;
    for (int il = 0; il < n; il++) {
        core[il] = qw_gpu_layer_core_bytes(&r->m, il, ctx);
        fb[il] = qw_gpu_layer_ffn_bytes(&r->m, il, ctx);
        cores += core[il];
    }
    if (getenv("KLLM_DBG_PLAN"))
        fprintf(stderr, "[plan] core: fixed=%llu MB cores=%llu MB cap=%llu MB\n",
                fixed >> 20, cores >> 20, cap >> 20);
    if (fixed + cores > cap) { free(core); free(fb); return 0; }

    unsigned long long left = cap - fixed - cores;
    memset(ffn_gpu, 0, (size_t)n);
    for (;;) {
        int best = -1;
        for (int il = 0; il < n; il++)
            if (!ffn_gpu[il] && fb[il] <= left && (best < 0 || fb[il] < fb[best])) best = il;
        if (best < 0) break;
        ffn_gpu[best] = 1;
        left -= fb[best];
    }
    // Host work left over: the FFN of every layer that did not fit.
    unsigned long long cpu = 0;
    for (int il = 0; il < n; il++) if (!ffn_gpu[il]) cpu += fb[il];
    if (cpu_bytes) *cpu_bytes = cpu;
    free(core); free(fb);
    return 1;
}

// Load the shared part once. The GPU handle this returns is a weights-only
// template: its temporary session state is dropped before returning, and each
// rt_session_new() clones fresh state. Keeps the planning logic that used to
// live in rt_new().
// Device bytes the weights actually occupy, by the same accounting the
// planner uses for the upload (shared tensors + the layers that went to GPU).
static unsigned long long rt_gpu_weight_bytes(const RtModel *r) {
    if (!r->g) return 0;
    unsigned long long b = qw_gpu_shared_bytes(&r->m, r->n_ctx);
    int n = r->m.hp.n_layer;
    if (r->ffn_gpu) {
        for (int il = 0; il < n; il++) {
            b += qw_gpu_layer_core_bytes(&r->m, il, r->n_ctx);
            if (r->ffn_gpu[il]) b += qw_gpu_layer_ffn_bytes(&r->m, il, r->n_ctx);
        }
    } else {
        for (int il = r->il0; il < n; il++)
            b += qw_gpu_layer_bytes(&r->m, il, r->n_ctx);
    }
    return b;
}

static void rt_slot_register(RtModel *r, double t0) {
    Slot s;
    memset(&s, 0, sizeof s);
    snprintf(s.modality, sizeof s.modality, "llm");
    snprintf(s.file, sizeof s.file, "%s", r->path ? r->path : "");
    snprintf(s.caps, sizeof s.caps, "chat,embed");
    if (!r->g) snprintf(s.backend, sizeof s.backend, "cpu");
    else if (r->il0 > 0 || r->gpu_partial) snprintf(s.backend, sizeof s.backend, "hybrid");
    else snprintf(s.backend, sizeof s.backend, "gpu");
    s.weights_mb = slot_file_mb(r->path);
    s.ram_mb = s.weights_mb;
    s.vram_mb = (long long)((rt_gpu_weight_bytes(r) + ((1ull << 20) - 1)) >> 20);
    s.load_ms = (long long)(kllm_dt_ms(t0) + 0.5);
    r->slot_ram_mb = s.ram_mb;
    r->slot_vram_mb = s.vram_mb;
    char err[128];
    if (slot_register(&s, err, sizeof err) == 0)
        snprintf(r->slot_id, sizeof r->slot_id, "%s", s.id);
}

RtModel *rt_model_load(const char *path, int n_ctx) {
    if (!path) return NULL;
    double t_load0 = kllm_now_ms();
    if (n_ctx <= 1) {
        // --ctx auto / ctx = auto: size the context from live free VRAM.
        KeplerConfig kc;
        kc_defaults(&kc);
        kc.ctx = 0;
        const char *gl = getenv("KLLM_GPU_LAYERS");
        if (gl && *gl) kc.n_gpu_layers = atoi(gl);
        plan_cfg_kv(&kc);
        kc_ctx_auto(path, &kc);
        n_ctx = kc.ctx;
    }
    RtModel *r = calloc(1, sizeof *r);
    if (!r) { rt_set_error("out of memory for the model handle"); return NULL; }
    r->n_ctx = n_ctx > 1 ? n_ctx : 8192;

    // Tokenizer first: load it, then release the file copy before weights land.
    GgufFile gf;
    if (gguf_open(&gf, path)) {
        fprintf(stderr, "runtime: %s: %s\n", path, gguf_error(&gf));
        rt_set_error("%s: %s", path, gguf_error(&gf));
        free(r); return NULL;
    }
    r->tok = tok_load(&gf);
    gguf_close(&gf);
    if (!r->tok) {
        fprintf(stderr, "runtime: tokenizer failed\n");
        rt_set_error("%s: tokenizer metadata is missing or unreadable", path);
        free(r); return NULL;
    }

    if (qw_load(&r->m, path)) {
        rt_set_error("%s: unsupported or corrupt GGUF (details above)", path);
        tok_free(r->tok); free(r); return NULL;
    }
    if (r->m.hp.ctx_train > 0 && r->n_ctx > r->m.hp.ctx_train) {
        fprintf(stderr, "runtime: requested ctx %d > model context_length %d; clamping\n",
                r->n_ctx, r->m.hp.ctx_train);
        r->n_ctx = r->m.hp.ctx_train;
    }

    int want = -1;
    {
        const char *ge = getenv("KLLM_GPU_LAYERS");
        if (ge && *ge) want = atoi(ge);
        if (want > r->m.hp.n_layer) want = r->m.hp.n_layer;
    }
    int n_layer = r->m.hp.n_layer;
    int il0 = 0;
    int dual_devs[2] = {0, 0};
    if (!getenv("KLLM_CPU") && want != 0 &&
        parse_dual_devices(dual_devs) && n_layer >= 2 && gpu_device_count() >= 2) {
        int split = n_layer / 2;
        const char *se = getenv("KLLM_SPLIT");
        if (se && *se) {
            int v = atoi(se);
            if (v >= 1 && v < n_layer) split = v;
        }
        if (gpu_init_slot(0, dual_devs[0]) == 0 && gpu_init_slot(1, dual_devs[1]) == 0) {
            r->g  = qw_gpu_new_range(&r->m, r->n_ctx, 0, split, 0, 0);
            r->g2 = r->g ? qw_gpu_new_range(&r->m, r->n_ctx, split, n_layer, 1, 1) : NULL;
            gpu_select_slot(0);
            if (r->g && r->g2) {
                r->split_layer = split;
                il0 = 0;
                fprintf(stderr, "[dual-gpu] dev%d layers [0..%d) | dev%d layers [%d..%d) (ctx %d)\n",
                        dual_devs[0], split, dual_devs[1], split, n_layer, r->n_ctx);
            } else {
                qw_gpu_free(r->g2); r->g2 = NULL;
                qw_gpu_free(r->g);  r->g  = NULL;
                gpu_select_slot(0);
            }
        }
    }
    if (!r->g && !getenv("KLLM_CPU") && want != 0) {
        int gin = gpu_init() == 0;
        if (!gin) fprintf(stderr, "runtime: gpu_init failed: %s\n", gpu_last_error());
        unsigned long long dev_free = 0, dev_total = 0;
        if (gin && gpu_mem_info(&dev_free, &dev_total)) dev_free = dev_total = 0;
        if (gin) {
            int gl = want < 0 ? n_layer : want;      // layers wanted on the GPU
            il0 = n_layer - gl;
            r->g = qw_gpu_new_layers(&r->m, r->n_ctx, il0);
            if (!r->g) il0 = 0;
        }
        if (gin && !r->g && want < 0 && !getenv("KLLM_GPU_CORE_OFF")) {
            // Full layers do not fit. Compare two plans before allocating:
            //  - contiguous suffix of whole layers (the proven path);
            //  - priority plan: attention/GDN of every layer on the device,
            //    FFNs while VRAM lasts, the rest of the FFNs on the CPU.
            // The second one wins only when it leaves less weight bytes on the
            // host; on the 4B model the 682 MB embedding leaves too little for
            // the cores, so the suffix stays the better trade there.
            unsigned char *ffn_gpu = calloc((size_t)n_layer, 1);
            unsigned long long core_cpu = 0, suffix_cpu = 0;
            int core_ok = ffn_gpu && pick_core_plan(r, path, r->n_ctx, ffn_gpu, &core_cpu,
                                                dev_free, dev_total);
            int il0s = -1;
            int suffix_ok = pick_il0(r, path, r->n_ctx, &il0s, dev_free, dev_total) == 0;
            if (suffix_ok)
                for (int il = 0; il < il0s; il++)
                    suffix_cpu += qw_gpu_layer_bytes(&r->m, il, r->n_ctx);
            if (getenv("KLLM_DBG_PLAN"))
                fprintf(stderr, "[plan] core cpu=%llu MB (ok=%d) suffix cpu=%llu MB (ok=%d, il0=%d)\n",
                        core_cpu >> 20, core_ok, suffix_cpu >> 20, suffix_ok, il0s);
            if (core_ok && (!suffix_ok || core_cpu * 100 < suffix_cpu * 90)) {
                r->g = qw_gpu_new_core(&r->m, r->n_ctx, ffn_gpu);
                if (r->g) {
                    int k = 0;
                    for (int il = 0; il < n_layer; il++) k += ffn_gpu[il] != 0;
                    il0 = 0;
                    r->gpu_partial = k < n_layer;
                    r->ffn_gpu = malloc((size_t)n_layer);
                    if (r->ffn_gpu) memcpy(r->ffn_gpu, ffn_gpu, (size_t)n_layer);
                    fprintf(stderr, "runtime: priority offload: all %d layers' attention on GPU, "
                                    "%d/%d FFN on GPU, %d FFN on CPU (ctx %d)\n",
                            n_layer, k, n_layer, n_layer - k, r->n_ctx);
                }
            }
            free(ffn_gpu);
        }
        if (gin && !r->g && (want < 0 || want >= n_layer)) {
            // The requested ctx may simply be too large for the card. Rather
            // than dropping to a single-threaded CPU fallback, find the
            // largest ctx that fits and retry on the GPU. The whole point of
            // the q8 KV is that context is cheap; this keeps it on the GPU.
            KeplerConfig kc;
            kc_defaults(&kc);
            kc.ctx = r->n_ctx;
            plan_cfg_kv(&kc);
            KcPlan pl;
            if (kc_plan(path, &kc, &pl) == 0 && pl.ctx_max_fit > 0 &&
                pl.ctx_max_fit < r->n_ctx) {
                int fit = pl.ctx_max_fit;
                // The plan can be slightly optimistic (fragmentation); walk it
                // down a few times rather than giving up after one failure.
                for (int attempt = 0; attempt < 5 && fit >= 512; attempt++) {
                    int cand = fit > 512 ? fit - fit / 20 : fit;   // 5% margin
                    r->g = qw_gpu_new_layers(&r->m, cand, 0);
                    if (r->g) {
                        fprintf(stderr, "runtime: ctx %d does not fit VRAM; using %d on GPU instead\n",
                                r->n_ctx, cand);
                        r->n_ctx = cand;
                        il0 = 0;
                        break;
                    }
                    fit = fit * 3 / 4;
                }
            }
        }
        if (gin && !r->g && (want < 0)) {
            // Still no room: keep a suffix of layers on the GPU instead of
            // giving the whole model to the CPU.
            if (pick_il0(r, path, r->n_ctx, &il0, dev_free, dev_total) == 0) {
                for (int attempt = 0; attempt < 6 && il0 < n_layer; attempt++) {
                    r->g = qw_gpu_new_layers(&r->m, r->n_ctx, il0);
                    if (r->g) {
                        fprintf(stderr, "runtime: partial offload: %d layers on GPU, %d on CPU "
                                        "(ctx %d)\n", n_layer - il0, il0, r->n_ctx);
                        break;
                    }
                    il0 += 1;
                }
            }
        }
        if (!r->g)
            fprintf(stderr, "runtime: GPU path unavailable at ctx %d; FALLING BACK TO CPU "
                            "(single-threaded, ~1 tok/s). Lower --ctx / [model] ctx to fit VRAM "
                            "or set KLLM_GPU_LAYERS.\n", r->n_ctx);
    } else if (!r->g) {
        fprintf(stderr, "runtime: KLLM_CPU=1, using CPU (single-threaded)\n");
    }

    // Turn the fully loaded handle into a weights-only template. Each session
    // then pays for exactly one set of KV/recurrent/scratch buffers.
    if (r->g)  qw_gpu_drop_state(r->g);
    if (r->g2) qw_gpu_drop_state(r->g2);
    if (r->g)  gpu_select_slot(0);
    r->path = strdup(path);
    r->il0 = il0;
    rt_slot_register(r, t_load0);
    return r;
}

void rt_model_free(RtModel *r) {
    if (!r) return;
    slot_unregister(r->slot_id);
    free(r->ffn_gpu);
    qw_gpu_free(r->g2);
    qw_gpu_free(r->g);
    qw_free(&r->m);
    tok_free(r->tok);
    free(r->path);
    free(r);
}

// Allocate one session on `r`. `owns` memories the model so rt_free() of a
// standalone rt_new() session tears everything down. n_ctx <= 0 or larger
// than the model clamps to the model's context; a smaller value gives this
// session its own shorter KV cache.
static Runtime *session_new(RtModel *r, int owns, int n_ctx) {
    if (!r) return NULL;
    Runtime *rt = calloc(1, sizeof *rt);
    if (!rt) { if (owns) rt_model_free(r); return NULL; }
    const char *why = "session";
    rt->mdl = r;
    rt->n_ctx = (n_ctx > 0 && n_ctx < r->n_ctx) ? n_ctx : r->n_ctx;
    rt->rng = 0x9E3779B97F4A7C15ull;
    rt->owns_model = owns;

    rt->logits = malloc((size_t)r->m.hp.n_vocab * 4);
    rt->hist = malloc((size_t)r->n_ctx * sizeof(int));
    if (!rt->logits || !rt->hist) { why = "host logits/history buffer"; goto fail; }

    if (r->g) {
        rt->g = qw_gpu_clone_state(&r->m, r->g, rt->n_ctx);
        if (!rt->g) { why = "device KV/recurrent/scratch state"; goto fail; }
        rt->il0 = r->g->il0;
    }
    if (r->g2) {
        rt->g2 = qw_gpu_clone_state(&r->m, r->g2, rt->n_ctx);
        if (!rt->g2) { why = "second GPU KV/recurrent/scratch state"; goto fail; }
        size_t pbytes = (size_t)r->m.hp.n_embd * 4;
        gpu_select_slot(0);
        if (gpu_host_alloc(pbytes, (void **)&rt->hx_pipe) == 0) rt->hx_pipe_pinned = 1;
        else rt->hx_pipe = malloc(pbytes);
        if (!rt->hx_pipe) { why = "dual-GPU handoff buffer"; goto fail; }
    }
    if (!rt->g || rt->il0 > 0) {
        // CPU KV/state is only useful when the GPU path is not in use: at a
        // 40k context it is ~1 GiB of host RAM that the GPU path never touches.
        rt->st = qw_state_new(&r->m, rt->n_ctx);
        if (!rt->st) { why = "host KV state"; goto fail; }
        // Room for one CPU prefill chunk: the CPU fills B hidden states, then
        // either the GPU suffix or the LM head consumes them.
        rt->hx = malloc((size_t)r->m.hp.n_embd * QF_PREFILL_CHUNK * 4);
        if (!rt->hx) { why = "host prefill handoff buffer"; goto fail; }
    }

    // Each session owns its graph set (QwGpu.graphs), so several sessions
    // keep the captured decode path instead of falling back to eager launches.
    r->n_sessions++;
    return rt;

fail:
    {
        unsigned long long fr = 0, tot = 0;
        gpu_mem_info(&fr, &tot);
        fprintf(stderr, "runtime: session alloc failed at %s (ctx %d)\n",
                why, rt->n_ctx);
        if (tot)
            fprintf(stderr, "runtime:   GPU %llu MB free of %llu MB\n",
                    fr >> 20, tot >> 20);
        if (r->g)
            fprintf(stderr, "runtime:   one session needs about %zu MB at ctx %d\n",
                    qw_gpu_state_bytes(&r->m, rt->n_ctx) >> 20, rt->n_ctx);
        fprintf(stderr, "runtime: lower --ctx or the number of sessions\n");
        if (tot)
            rt_set_error("cannot allocate %s at ctx %d: GPU is using %llu of %llu MB; "
                         "lower --ctx or close another session", why, rt->n_ctx,
                         (tot - fr) >> 20, tot >> 20);
        else
            rt_set_error("cannot allocate %s at ctx %d", why, rt->n_ctx);
    }
    if (rt->g2) qw_gpu_free(rt->g2);
    if (rt->g) qw_gpu_free(rt->g);
    if (rt->st) qw_state_free(rt->st, &r->m);
    if (rt->hx_pipe) { if (rt->hx_pipe_pinned) gpu_host_free(rt->hx_pipe); else free(rt->hx_pipe); }
    free(rt->hx); free(rt->hist); free(rt->logits);
    free(rt);
    if (owns) rt_model_free(r);
    return NULL;
}

Runtime *rt_session_new(RtModel *r) { return session_new(r, 0, 0); }
Runtime *rt_session_new_ctx(RtModel *r, int n_ctx) { return session_new(r, 0, n_ctx); }

Runtime *rt_new(const char *path, int n_ctx) {
    RtModel *r = rt_model_load(path, n_ctx);
    if (!r) return NULL;
    return session_new(r, 1, 0);
}

void rt_session_free(Runtime *rt) {
    if (!rt) return;
    RtModel *r = rt->mdl;
    if (rt->g2) qw_gpu_free(rt->g2);
    if (rt->g) qw_gpu_free(rt->g);
    if (rt->st) qw_state_free(rt->st, &r->m);
    if (rt->hx_pipe) { if (rt->hx_pipe_pinned) gpu_host_free(rt->hx_pipe); else free(rt->hx_pipe); }
    free(rt->hx);
    free(rt->hist);
    free(rt->logits);
    int owns = rt->owns_model;
    if (r) {
        if (r->n_sessions > 0) r->n_sessions--;
    }
    free(rt);
    if (owns) rt_model_free(r);
}

void rt_free(Runtime *rt) { rt_session_free(rt); }

int rt_n_ctx(Runtime *rt)     { return rt ? rt->n_ctx : 0; }
int rt_n_vocab(Runtime *rt)   { return rt ? rt->mdl->m.hp.n_vocab : 0; }
int rt_n_embd(Runtime *rt)    { return rt ? rt->mdl->m.hp.n_embd : 0; }
int rt_model_n_layer(RtModel *m) { return m ? m->m.hp.n_layer : 0; }
int rt_model_n_ctx(RtModel *m)   { return m ? m->n_ctx : 0; }
int rt_model_n_vocab(RtModel *m) { return m ? m->m.hp.n_vocab : 0; }
int rt_model_gpu_active(RtModel *m) { return m && m->g; }
long long rt_model_ram_mb(const RtModel *m) { return m ? m->slot_ram_mb : 0; }
long long rt_model_vram_mb(const RtModel *m) { return m ? m->slot_vram_mb : 0; }
long long rt_ram_mb(const Runtime *rt) { return rt && rt->mdl ? rt->mdl->slot_ram_mb : 0; }
long long rt_vram_mb(const Runtime *rt) { return rt && rt->mdl ? rt->mdl->slot_vram_mb : 0; }
size_t rt_model_state_bytes(RtModel *m, int n_ctx) {
    if (!m || !m->g) return 0;
    if (n_ctx <= 0 || n_ctx > m->n_ctx) n_ctx = m->n_ctx;
    return qw_gpu_state_bytes(&m->m, n_ctx);
}
int rt_pos(Runtime *rt)       { return rt ? rt->pos : 0; }

const int *rt_hist(const Runtime *rt, int *n) {
    if (n) *n = rt ? rt->n_hist : 0;
    return rt ? rt->hist : NULL;
}

// K+V bytes occupied by one token in all full-attention layers.
size_t rt_kv_bytes_per_token(Runtime *rt) {
    if (!rt) return 0;
    const QwHparams *h = &rt->mdl->m.hp;
    // Match the formats gpu_model actually allocates (KLLM_KV_K/V), instead
    // of assuming f16: q8 halves this and q6/q4 shrink it further.
    int kk = getenv("KLLM_KV_K") ? atoi(getenv("KLLM_KV_K")) : KV_Q8;
    int vv = getenv("KLLM_KV_V") ? atoi(getenv("KLLM_KV_V")) : kk;
    kv_normalize(&kk, &vv, (size_t)h->head_dim);
    size_t hd = (size_t)h->head_dim;
    size_t per_row = kv_row_bytes(kk, hd) + kv_row_bytes(vv, hd) +
                     kv_scale_bytes(kk, hd) + kv_scale_bytes(vv, hd);
    int full = 0;
    for (int il = 0; il < h->n_layer; il++) if (!rt->mdl->m.layers[il].is_recr) full++;
    return per_row * (size_t)h->n_head_kv * (size_t)full;
}
int rt_gpu_active(Runtime *rt){ return rt && rt->g; }
int rt_eos(Runtime *rt)       { return rt ? tok_eos(rt->mdl->tok) : -1; }
int rt_is_eog(Runtime *rt, int id) { return rt ? tok_is_eog(rt->mdl->tok, id) : 0; }

int rt_encode(Runtime *rt, const char *text, int *ids, int max_ids) {
    if (!rt || !text) return -1;
    return tok_encode(rt->mdl->tok, text, ids, max_ids, 1);
}

int rt_piece(Runtime *rt, int id, char *buf, int cap) {
    if (!rt) return -1;
    return tok_piece(rt->mdl->tok, id, buf, cap);
}

void rt_reset(Runtime *rt) {
    if (!rt) return;
    qw_state_reset(rt->st, &rt->mdl->m);
    qw_gpu_reset(rt->g, &rt->mdl->m);
    qw_gpu_reset(rt->g2, &rt->mdl->m);
    if (rt->g) gpu_select_slot(0);
    rt->pos = rt->n_hist = 0;
}

void rt_seed(Runtime *rt, uint64_t seed) {
    if (rt) rt->rng = seed ? seed : 0x9E3779B97F4A7C15ull;
}

int rt_reusable_prefix(Runtime *rt, const int *ids, int n) {
    if (!rt || !ids || n <= 0) return 0;
    if (rt->pos <= 0 || rt->pos > n) return 0;
    if (memcmp(rt->hist, ids, (size_t)rt->pos * sizeof(int))) return 0;
    return rt->pos;
}

int rt_lcp(Runtime *rt, const int *ids, int n) {
    if (!rt || !ids || n <= 0) return 0;
    int lim = rt->pos < n ? rt->pos : n;
    int i = 0;
    while (i < lim && rt->hist[i] == ids[i]) i++;
    return i;
}

// ---- prefix snapshots (GPU path) -------------------------------------------
// The reconstructible state at position P is: KV rows [0,P) for every full
// attention layer (token-major, so a byte prefix of each buffer), plus the
// conv ring and delta-net matrix of every recurrent layer, plus the history.
struct RtSnap {
    int n;
    int il0;
    uint64_t fp;                                // model/plan fingerprint
    int kv_ktype, kv_vtype;
    int n_vocab, n_embd, n_layer, n_ctx;        // checked on load
    int *hist;
    unsigned char *rec;  size_t rec_bytes;      // GPU suffix recurrent state
    unsigned char *kv;   size_t kv_bytes;       // GPU suffix KV cache
    unsigned char *crec; size_t crec_bytes;     // CPU prefix recurrent state
    unsigned char *ckv;  size_t ckv_bytes;      // CPU prefix KV cache
    float *logits;       size_t logits_bytes;   // logits of the last prompt token
};

// Fingerprint ties a snapshot to one model file and one execution plan. It is
// cheap (stat + a few header fields) and is checked on both save and restore,
// so mixing snapshots between models of the same shape cannot silently corrupt
// the cache.
static uint64_t snap_hash(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

static uint64_t snap_fingerprint(const Runtime *rt) {
    const QwModel *m = &rt->mdl->m;
    const char *path = rt->mdl->path ? rt->mdl->path : "";
    uint64_t h = 0xcbf29ce484222325ull;
    h = snap_hash(h, path, strlen(path));
    struct stat st;
    if (stat(path, &st) == 0) {
        uint64_t meta[2] = { (uint64_t)st.st_size, (uint64_t)st.st_mtime };
        h = snap_hash(h, meta, sizeof meta);
    }
    int vals[] = {
        m->hp.n_layer, m->hp.n_embd, m->hp.n_head, m->hp.n_head_kv,
        m->hp.head_dim, m->hp.n_vocab, rt->g ? rt->g->il0 : rt->il0,
        rt->g ? rt->g->kv_ktype : 0, rt->g ? rt->g->kv_vtype : 0,
    };
    return snap_hash(h, vals, sizeof vals);
}

static void snap_layer_sizes(const QwModel *m, size_t *sbytes, size_t *cbytes) {
    const QwHparams *h = &m->hp;
    size_t KD = (size_t)h->ssm_d_state, VH = (size_t)h->ssm_dt_rank;
    size_t CD = KD * (size_t)h->ssm_n_group * 2 + (size_t)h->ssm_d_inner;
    *sbytes = VH * KD * KD * 4;
    *cbytes = (size_t)(h->ssm_conv_kernel - 1) * CD * 4;
}

static void snap_kv_parts(const QwModel *m, const QwGpu *g, int n, size_t p[4]) {
    const QwHparams *h = &m->hp;
    size_t rows = (size_t)n * (size_t)h->n_head_kv;
    size_t hd = (size_t)h->head_dim;
    p[0] = rows * kv_row_bytes(g->kv_ktype, hd);
    p[1] = rows * kv_row_bytes(g->kv_vtype, hd);
    p[2] = rows * kv_scale_bytes(g->kv_ktype, hd);
    p[3] = rows * kv_scale_bytes(g->kv_vtype, hd);
}

static size_t snap_kv_layer_bytes(const QwModel *m, const QwGpu *g, int n, size_t p[4]) {
    snap_kv_parts(m, g, n, p);
    return p[0] + p[1] + p[2] + p[3];
}

// Exact host-buffer sizes for a snapshot at position n. Save/load and the
// in-memory snapshot must agree byte for byte; keeping one function avoids
// the cache silently drifting when a layer layout changes.
static void snap_sizes(const Runtime *rt, int n, size_t *rec, size_t *kv,
                       size_t *crec, size_t *ckv) {
    const QwModel *m = &rt->mdl->m;
    const QwGpu *g = rt->g;
    size_t sb, cb;
    snap_layer_sizes(m, &sb, &cb);
    *rec = *kv = *crec = *ckv = 0;
    if (!g) {
        // Pure CPU: every layer lives in QwState, so all of it is "CPU
        // prefix" state from the snapshot's point of view.
        for (int il = 0; il < m->hp.n_layer; il++) {
            size_t cr, ck;
            *crec += qw_state_layer_bytes(m, il, n, &cr, &ck);
            *ckv += ck;
        }
        return;
    }
    for (int il = g->il0; il < m->hp.n_layer && il < g->n_layer; il++) {
        if (m->layers[il].is_recr) *rec += sb + cb;
        else {
            size_t pp[4];
            *kv += snap_kv_layer_bytes(m, g, n, pp);
        }
    }
    for (int il = 0; il < g->il0 && il < m->hp.n_layer; il++) {
        size_t cr, ck;
        *crec += qw_state_layer_bytes(m, il, n, &cr, &ck);
        *ckv += ck;
    }
}

void rt_snapshot_free(RtSnap *s) {
    if (!s) return;
    free(s->hist); free(s->rec); free(s->kv);
    free(s->crec); free(s->ckv); free(s->logits); free(s);
}

int rt_snapshot_len(const RtSnap *s) { return s ? s->n : 0; }

size_t rt_snapshot_bytes(const RtSnap *s) {
    if (!s) return 0;
    return sizeof *s + (size_t)s->n * sizeof(int) + s->rec_bytes + s->kv_bytes +
           s->crec_bytes + s->ckv_bytes + s->logits_bytes;
}

int rt_snapshot_match(const RtSnap *s, const int *ids, int n) {
    if (!s || !ids || s->n <= 0 || s->n > n) return 0;
    return memcmp(s->hist, ids, (size_t)s->n * sizeof(int)) == 0 ? s->n : 0;
}

// On-disk snapshot: fixed header, then the buffers in a fixed order. The
// payload checksum catches truncation and torn writes; the fingerprint and
// plan fields reject a file from another model, KV format or layer split.
#define SNAP_MAGIC "KLSNAP1\0"
#define SNAP_VERSION 1u

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t hdr_bytes;
    uint64_t fp;
    int32_t  n, il0;
    int32_t  kv_ktype, kv_vtype;
    int32_t  n_vocab, n_embd, n_layer, n_ctx;
    uint64_t hist_bytes, logits_bytes;
    uint64_t rec_bytes, kv_bytes, crec_bytes, ckv_bytes;
    uint64_t payload_sum;
} SnapHdr;

static int snap_put(FILE *f, const void *p, size_t n, uint64_t *sum) {
    if (!n) return 0;
    if (fwrite(p, 1, n, f) != n) return -1;
    *sum = snap_hash(*sum, p, n);
    return 0;
}

static int snap_get(FILE *f, void *p, size_t n, uint64_t *sum) {
    if (!n) return 0;
    if (fread(p, 1, n, f) != n) return -1;
    *sum = snap_hash(*sum, p, n);
    return 0;
}

int rt_snapshot_save(const RtSnap *s, const char *path) {
    if (!s || !path || !*path || s->n <= 0) return -1;
    SnapHdr h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, SNAP_MAGIC, 8);
    h.version = SNAP_VERSION;
    h.hdr_bytes = sizeof h;
    h.fp = s->fp;
    h.n = s->n;
    h.il0 = s->il0;
    h.kv_ktype = s->kv_ktype;
    h.kv_vtype = s->kv_vtype;
    h.n_vocab = s->n_vocab;
    h.n_embd = s->n_embd;
    h.n_layer = s->n_layer;
    h.n_ctx = s->n_ctx;
    h.hist_bytes = (uint64_t)s->n * sizeof(int);
    h.logits_bytes = s->logits_bytes;
    h.rec_bytes = s->rec_bytes;
    h.kv_bytes = s->kv_bytes;
    h.crec_bytes = s->crec_bytes;
    h.ckv_bytes = s->ckv_bytes;
    // Write to a per-process temp file and rename it into place. A crash in the
    // middle of a save then leaves the previous cache intact; only a full,
    // fsynced file ever replaces it. The checksum still guards torn writes on
    // filesystems that do not honour rename+fsync.
    size_t plen = strlen(path);
    char *tmp = malloc(plen + 32);
    if (!tmp) return -1;
    snprintf(tmp, plen + 32, "%s.tmp.%ld", path, (long)getpid());
    // 0600 up front: a snapshot carries the token history of the conversation.
    // mkstemp-style permissions matter here, so do not rely on the umask.
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) { free(tmp); return -1; }
    (void)fchmod(fd, 0600);
    FILE *f = fdopen(fd, "wb");
    if (!f) { close(fd); remove(tmp); free(tmp); return -1; }
    if (fwrite(&h, sizeof h, 1, f) != 1) goto fail;
    uint64_t sum = 0xcbf29ce484222325ull;
    if (snap_put(f, s->hist, (size_t)s->n * sizeof(int), &sum) ||
        snap_put(f, s->logits, s->logits_bytes, &sum) ||
        snap_put(f, s->rec, s->rec_bytes, &sum) ||
        snap_put(f, s->kv, s->kv_bytes, &sum) ||
        snap_put(f, s->crec, s->crec_bytes, &sum) ||
        snap_put(f, s->ckv, s->ckv_bytes, &sum)) goto fail;
    h.payload_sum = sum;
    if (fseek(f, 0, SEEK_SET) != 0 || fwrite(&h, sizeof h, 1, f) != 1) goto fail;
    if (fflush(f) != 0 || fsync(fileno(f)) != 0) goto fail;
    if (fclose(f) != 0) { f = NULL; goto fail; }
    f = NULL;
    if (rename(tmp, path) != 0) goto fail;
    free(tmp);
    return 0;
fail:
    if (f) fclose(f);
    remove(tmp);
    free(tmp);
    return -1;
}

RtSnap *rt_snapshot_load(const Runtime *rt, const char *path) {
    if (!rt || !path) return NULL;
    if (rt->g2) return NULL; /* prefix snapshots are single-GPU only */
    if (rt->g && !rt->g->full_ready) return NULL;
    if (!rt->g && !rt->st) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    SnapHdr h;
    if (fread(&h, sizeof h, 1, f) != 1) { fclose(f); return NULL; }
    const QwModel *m = &rt->mdl->m;
    const int plan_il0 = rt->g ? rt->g->il0 : -1;
    const int plan_k = rt->g ? rt->g->kv_ktype : 0;
    const int plan_v = rt->g ? rt->g->kv_vtype : 0;
    size_t rec = 0, kv = 0, crec = 0, ckv = 0;
    int ok = memcmp(h.magic, SNAP_MAGIC, 8) == 0 &&
             h.version == SNAP_VERSION && h.hdr_bytes == sizeof h &&
             h.fp == snap_fingerprint(rt) &&
             h.il0 == plan_il0 &&
             h.kv_ktype == plan_k && h.kv_vtype == plan_v &&
             h.n > 0 && h.n <= rt->n_ctx &&
             h.n_vocab == m->hp.n_vocab && h.n_embd == m->hp.n_embd &&
             h.n_layer == m->hp.n_layer &&
             h.hist_bytes == (uint64_t)h.n * sizeof(int) &&
             h.logits_bytes == (uint64_t)m->hp.n_vocab * 4;
    if (ok) {
        snap_sizes(rt, h.n, &rec, &kv, &crec, &ckv);
        ok = h.rec_bytes == rec && h.kv_bytes == kv &&
             h.crec_bytes == crec && h.ckv_bytes == ckv;
    }
    if (!ok) {
        if (getenv("KLLM_DBG_SNAP"))
            fprintf(stderr, "[snap] reject n=%d il0=%d/%d kv=%d/%d fp=%llx/%llx "
                            "sizes %llu/%llu %llu/%llu %llu/%llu %llu/%llu\n",
                    h.n, h.il0, rt->g->il0, h.kv_ktype, rt->g->kv_ktype,
                    (unsigned long long)h.fp, (unsigned long long)snap_fingerprint(rt),
                    (unsigned long long)h.rec_bytes, (unsigned long long)rec,
                    (unsigned long long)h.kv_bytes, (unsigned long long)kv,
                    (unsigned long long)h.crec_bytes, (unsigned long long)crec,
                    (unsigned long long)h.ckv_bytes, (unsigned long long)ckv);
        fclose(f);
        return NULL;
    }

    RtSnap *s = calloc(1, sizeof *s);
    if (!s) { fclose(f); return NULL; }
    s->n = h.n;
    s->il0 = h.il0;
    s->fp = h.fp;
    s->kv_ktype = h.kv_ktype;
    s->kv_vtype = h.kv_vtype;
    s->logits_bytes = (size_t)h.logits_bytes;
    s->rec_bytes = (size_t)h.rec_bytes;
    s->kv_bytes = (size_t)h.kv_bytes;
    s->crec_bytes = (size_t)h.crec_bytes;
    s->ckv_bytes = (size_t)h.ckv_bytes;
    s->hist = malloc((size_t)s->n * sizeof(int));
    s->logits = malloc(s->logits_bytes);
    s->rec = s->rec_bytes ? malloc(s->rec_bytes) : NULL;
    s->kv = s->kv_bytes ? malloc(s->kv_bytes) : NULL;
    s->crec = s->crec_bytes ? malloc(s->crec_bytes) : NULL;
    s->ckv = s->ckv_bytes ? malloc(s->ckv_bytes) : NULL;
    if (!s->hist || !s->logits || (s->rec_bytes && !s->rec) ||
        (s->kv_bytes && !s->kv) || (s->crec_bytes && !s->crec) ||
        (s->ckv_bytes && !s->ckv)) {
        fclose(f);
        rt_snapshot_free(s);
        return NULL;
    }
    uint64_t sum = 0xcbf29ce484222325ull;
    if (snap_get(f, s->hist, (size_t)s->n * sizeof(int), &sum) ||
        snap_get(f, s->logits, s->logits_bytes, &sum) ||
        snap_get(f, s->rec, s->rec_bytes, &sum) ||
        snap_get(f, s->kv, s->kv_bytes, &sum) ||
        snap_get(f, s->crec, s->crec_bytes, &sum) ||
        snap_get(f, s->ckv, s->ckv_bytes, &sum) ||
        sum != h.payload_sum) {
        fclose(f);
        rt_snapshot_free(s);
        return NULL;
    }
    fclose(f);
    return s;
}

RtSnap *rt_snapshot(Runtime *rt) {
    if (!rt || rt->pos <= 0) return NULL;
    if (rt->g2) return NULL; /* prefix snapshots are single-GPU only */
    if (rt->g && !rt->g->full_ready) return NULL;
    if (!rt->g && !rt->st) return NULL;
    QwModel *m = &rt->mdl->m;
    QwGpu *g = rt->g;
    RtSnap *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = rt->pos;
    // il0 == -1 marks a pure-CPU snapshot; GPU snapshots always have il0 >= 0,
    // so the two formats can never be restored into the wrong plan.
    s->il0 = g ? g->il0 : -1;
    s->fp = snap_fingerprint(rt);
    s->kv_ktype = g ? g->kv_ktype : 0;
    s->kv_vtype = g ? g->kv_vtype : 0;
    s->n_vocab = m->hp.n_vocab;
    s->n_embd = m->hp.n_embd;
    s->n_layer = m->hp.n_layer;
    s->n_ctx = rt->n_ctx;
    s->hist = malloc((size_t)s->n * sizeof(int));
    size_t sb, cb; snap_layer_sizes(m, &sb, &cb);
    snap_sizes(rt, s->n, &s->rec_bytes, &s->kv_bytes, &s->crec_bytes, &s->ckv_bytes);
    size_t pp[4];
    s->rec = s->rec_bytes ? malloc(s->rec_bytes) : NULL;
    s->kv = s->kv_bytes ? malloc(s->kv_bytes) : NULL;
    s->crec = s->crec_bytes ? malloc(s->crec_bytes) : NULL;
    s->ckv = s->ckv_bytes ? malloc(s->ckv_bytes) : NULL;
    // The logits of the last prompt token are part of the restorable state:
    // skipping the prefill after a restore is only correct if they come back.
    s->logits_bytes = (size_t)m->hp.n_vocab * 4;
    s->logits = malloc(s->logits_bytes);
    if (!s->hist || (s->rec_bytes && !s->rec) || (s->kv_bytes && !s->kv) ||
        (s->crec_bytes && !s->crec) || (s->ckv_bytes && !s->ckv) || !s->logits) {
        rt_snapshot_free(s);
        return NULL;
    }
    memcpy(s->hist, rt->hist, (size_t)s->n * sizeof(int));

    if (!g) {
        memcpy(s->logits, rt->logits, s->logits_bytes);
        unsigned char *p = s->crec, *q = s->ckv;
        for (int il = 0; il < m->hp.n_layer; il++) {
            size_t cr, ck;
            qw_state_layer_bytes(m, il, s->n, &cr, &ck);
            qw_state_copy_out(rt->st, m, il, s->n, cr ? p : NULL, ck ? q : NULL);
            p += cr; q += ck;
        }
        return s;
    }

    int bad = 0;
    bad |= gpu_mem_d2h(s->logits, g->d_logits, s->logits_bytes);
    unsigned char *p = s->rec;
    for (int il = g->il0; il < m->hp.n_layer && il < g->n_layer && !bad; il++) {
        if (!m->layers[il].is_recr) continue;
        bad |= gpu_mem_d2h(p, (unsigned long long)(uintptr_t)g->gdn_state[il], sb);
        p += sb;
        bad |= gpu_mem_d2h(p, g->layers[il].d_conv_state, cb);
        p += cb;
    }
    p = s->kv;
    for (int il = g->il0; il < m->hp.n_layer && il < g->n_layer && !bad; il++) {
        if (m->layers[il].is_recr) continue;
        snap_kv_layer_bytes(m, g, s->n, pp);
        unsigned long long dst[4] = { g->d_kcache[il], g->d_vcache[il],
                                      g->d_kscale[il], g->d_vscale[il] };
        for (int k = 0; k < 4; k++) {
            if (!pp[k]) continue;
            bad |= gpu_mem_d2h(p, dst[k], pp[k]);
            p += pp[k];
        }
    }
    if (g->il0 > 0 && rt->st) {
        p = s->crec;
        unsigned char *q = s->ckv;
        for (int il = 0; il < g->il0 && il < m->hp.n_layer && !bad; il++) {
            size_t cr, ck;
            qw_state_layer_bytes(m, il, s->n, &cr, &ck);
            qw_state_copy_out(rt->st, m, il, s->n, cr ? p : NULL, ck ? q : NULL);
            p += cr; q += ck;
        }
    }
    if (bad) { rt_snapshot_free(s); return NULL; }
    return s;
}

int rt_restore(Runtime *rt, const RtSnap *s) {
    if (!rt || !s || s->n <= 0 || s->n > rt->n_ctx) return -1;
    if (rt->g2) return -1; /* prefix snapshots are single-GPU only */
    if (rt->g && !rt->g->full_ready) return -1;
    if (!rt->g && !rt->st) return -1;
    QwModel *m = &rt->mdl->m;
    QwGpu *g = rt->g;
    const int plan_il0 = g ? g->il0 : -1;
    if (s->il0 != plan_il0) return -1;
    if (s->kv_ktype != (g ? g->kv_ktype : 0) ||
        s->kv_vtype != (g ? g->kv_vtype : 0)) return -1;
    if (s->fp != snap_fingerprint(rt)) return -1;
    if (!s->logits || s->logits_bytes != (size_t)m->hp.n_vocab * 4) return -1;
    if (!g) {
        memcpy(rt->logits, s->logits, s->logits_bytes);
        const unsigned char *p = s->crec;
        const unsigned char *q = s->ckv;
        for (int il = 0; il < m->hp.n_layer; il++) {
            size_t cr, ck;
            qw_state_layer_bytes(m, il, s->n, &cr, &ck);
            qw_state_copy_in(rt->st, m, il, s->n, cr ? p : NULL, ck ? q : NULL);
            p += cr; q += ck;
        }
        rt->pos = rt->n_hist = s->n;
        memcpy(rt->hist, s->hist, (size_t)s->n * sizeof(int));
        return 0;
    }
    size_t sb, cb; snap_layer_sizes(m, &sb, &cb);
    int bad = 0;
    bad |= gpu_mem_h2d(g->d_logits, s->logits, s->logits_bytes);
    // Sampling reads the host mirror, not the device buffer; restore both or
    // the first token after a snapshot comes from the previous reply.
    memcpy(rt->logits, s->logits, s->logits_bytes);
    const unsigned char *p = s->rec;
    for (int il = g->il0; il < m->hp.n_layer && il < g->n_layer && !bad; il++) {
        if (!m->layers[il].is_recr) continue;
        bad |= gpu_mem_h2d((unsigned long long)(uintptr_t)g->gdn_state[il], p, sb);
        p += sb;
        bad |= gpu_mem_h2d(g->layers[il].d_conv_state, p, cb);
        p += cb;
    }
    p = s->kv;
    size_t pp[4];
    for (int il = g->il0; il < m->hp.n_layer && il < g->n_layer && !bad; il++) {
        if (m->layers[il].is_recr) continue;
        snap_kv_layer_bytes(m, g, s->n, pp);
        unsigned long long dst[4] = { g->d_kcache[il], g->d_vcache[il],
                                      g->d_kscale[il], g->d_vscale[il] };
        for (int k = 0; k < 4; k++) {
            if (!pp[k]) continue;
            bad |= gpu_mem_h2d(dst[k], p, pp[k]);
            p += pp[k];
        }
    }
    if (g->il0 > 0 && rt->st) {
        p = s->crec;
        const unsigned char *q = s->ckv;
        for (int il = 0; il < g->il0 && il < m->hp.n_layer && !bad; il++) {
            size_t cr, ck;
            qw_state_layer_bytes(m, il, s->n, &cr, &ck);
            qw_state_copy_in(rt->st, m, il, s->n, cr ? p : NULL, ck ? q : NULL);
            p += cr; q += ck;
        }
    }
    if (bad) return -1;
    rt->pos = rt->n_hist = s->n;
    memcpy(rt->hist, s->hist, (size_t)s->n * sizeof(int));
    return 0;
}

// Feed one image embedding at `pos`: same graph as rt_feed, but the token row
// is supplied and the rope positions are (t, h, w) instead of the text index.
// Vision runs on the CPU path only, so this refuses a GPU session.
static int rt_feed_embd_impl(Runtime *rt, int token, const float *embd,
                             const int mpos[3], int with_head) {
    if (!rt || !embd) return -1;
    if (rt->g) {
        rt_set_error("image input needs the CPU path (set KLLM_CPU=1)");
        return -1;
    }
    if (token < 0 || token >= rt->mdl->m.hp.n_vocab) return -1;
    if (rt->pos >= rt->n_ctx) return -1;
    if (with_head)
        qw_forward_embd(&rt->mdl->m, rt->st, embd, rt->pos, mpos, rt->logits);
    else
        qw_forward_embd(&rt->mdl->m, rt->st, embd, rt->pos, mpos, NULL);
    rt->hist[rt->n_hist++] = token;
    rt->pos++;
    return 0;
}

int rt_feed_embd(Runtime *rt, int token, const float *embd, const int mpos[3]) {
    return rt_feed_embd_impl(rt, token, embd, mpos, 1);
}

int rt_feed_prefill_embd(Runtime *rt, int token, const float *embd, const int mpos[3]) {
    return rt_feed_embd_impl(rt, token, embd, mpos, 0);
}

int rt_feed(Runtime *rt, int token) {
    if (!rt || token < 0 || token >= rt->mdl->m.hp.n_vocab) return -1;
    if (rt->pos >= rt->n_ctx) return -1;
    if (rt->g && rt->g2) {
        if (qw_forward_gpu_stage0(&rt->mdl->m, rt->g, token, rt->pos, rt->hx_pipe)) return -1;
        qw_forward_gpu_suffix(&rt->mdl->m, rt->g2, rt->hx_pipe, rt->pos, rt->logits);
    } else if (rt->g && rt->il0 == 0) {
        qw_forward_gpu(&rt->mdl->m, rt->st, rt->g, token, rt->pos, rt->logits);
    } else if (rt->g) {
        qw_forward_cpu_part(&rt->mdl->m, rt->st, token, rt->pos, rt->hx, rt->il0);
        qw_forward_gpu_suffix(&rt->mdl->m, rt->g, rt->hx, rt->pos, rt->logits);
    } else {
        qw_forward(&rt->mdl->m, rt->st, token, rt->pos, rt->logits);
    }
    rt->hist[rt->n_hist++] = token;
    rt->pos++;
    return 0;
}

int rt_feed_prefill(Runtime *rt, int token) {
    if (!rt || token < 0 || token >= rt->mdl->m.hp.n_vocab) return -1;
    if (rt->pos >= rt->n_ctx) return -1;
    if (rt->g && rt->g2) {
        if (qw_forward_gpu_stage0(&rt->mdl->m, rt->g, token, rt->pos, rt->hx_pipe)) return -1;
        qw_forward_gpu_suffix_prefill(&rt->mdl->m, rt->g2, rt->hx_pipe, rt->pos);
    } else if (rt->g && rt->il0 == 0) {
        qw_forward_gpu_prefill(&rt->mdl->m, rt->st, rt->g, token, rt->pos);
    } else if (rt->g) {
        qw_forward_cpu_part(&rt->mdl->m, rt->st, token, rt->pos, rt->hx, rt->il0);
        qw_forward_gpu_suffix_prefill(&rt->mdl->m, rt->g, rt->hx, rt->pos);
    } else {
        qw_forward(&rt->mdl->m, rt->st, token, rt->pos, rt->logits);
    }
    rt->hist[rt->n_hist++] = token;
    rt->pos++;
    return 0;
}

int rt_prefill(Runtime *rt, const int *ids, int n) {
    if (!rt || !ids || n <= 0) return -1;
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= rt->mdl->m.hp.n_vocab) return -1;
    if (rt->pos + n > rt->n_ctx) return -1;
    int m = n - 1;
    if (m > 0 && rt->g && rt->g2) {
        qw_forward_gpu_prefill_pipeline(&rt->mdl->m, rt->g, rt->g2, ids, m, rt->pos);
        for (int i = 0; i < m; i++) rt->hist[rt->n_hist++] = ids[i];
        rt->pos += m;
    } else if (m > 0 && rt->g && rt->il0 == 0) {
        qw_forward_gpu_prefill_batch(&rt->mdl->m, rt->st, rt->g, ids, m, rt->pos);
        for (int i = 0; i < m; i++) rt->hist[rt->n_hist++] = ids[i];
        rt->pos += m;
    } else if (m > 0 && rt->g) {
        // Hybrid: the CPU prefix is token-sequential (conv/GDN), the GPU suffix
        // is batched. Overlapping the two measured slower on this Ivy Bridge +
        // GT 740M pair (host DRAM and GPU both bandwidth-bound), so keep the
        // simple serial chunks: CPU produces B hidden states, GPU runs them in
        // one weight pass. B=8 amortises the CPU prefix state work and matches
        // the widest shared-memory batching kernel; narrower chunks (the old
        // default of 2) left the GPU suffix doing 4x the arithmetic per row and
        // made 4B hybrid prefill 6x slower than per-token. KLLM_PREFILL_B
        // overrides it for measurements.
        int pb = 8;
        { const char *e = getenv("KLLM_PREFILL_B");
          if (e) { int v = atoi(e); if (v >= 1 && v <= QF_PREFILL_CHUNK) pb = v; } }
        int done = 0;
        while (done < m) {
            int nb = m - done; if (nb > pb) nb = pb;
            qw_forward_cpu_part_batch(&rt->mdl->m, rt->st, ids + done, nb,
                                      rt->pos + done, rt->hx, rt->il0);
            qw_forward_gpu_suffix_prefill_batch(&rt->mdl->m, rt->g, rt->hx,
                                                rt->pos + done, nb);
            for (int j = 0; j < nb; j++) rt->hist[rt->n_hist++] = ids[done + j];
            done += nb;
        }
        rt->pos += m;
    } else if (m > 0) {
        // Pure CPU: no GPU suffix to overlap, so use the widest layer chunk.
        // A QF_PREFILL_CHUNK-wide chunk amortises attention KV reads, GDN state
        // and conv over more tokens; the projections inside still run at
        // QF_GEMV_MAXB rows (see gemv_b), so B=16 does not spill registers.
        int pb = QF_PREFILL_CHUNK;
        { const char *e = getenv("KLLM_PREFILL_B");
          if (e) { int v = atoi(e); if (v >= 1 && v <= QF_PREFILL_CHUNK) pb = v; } }
        int done = 0;
        while (done < m) {
            int nb = m - done; if (nb > pb) nb = pb;
            qw_forward_cpu_part_batch(&rt->mdl->m, rt->st, ids + done, nb,
                                      rt->pos + done, rt->hx, rt->mdl->m.hp.n_layer);
            for (int j = 0; j < nb; j++) rt->hist[rt->n_hist++] = ids[done + j];
            done += nb;
        }
        rt->pos += m;
    }
    return rt_feed(rt, ids[n - 1]);
}

// Encode one special token like "<|image_pad|>" by itself.
static int rt_special_id(Runtime *rt, const char *s) {
    int id = -1;
    return tok_encode(rt->mdl->tok, s, &id, 1, 1) == 1 ? id : -1;
}

// Feed one image file: <|vision_start|>, one embedding per merged patch with
// (t, row, col) mrope positions, then <|vision_end|>. p0 is the position of the
// first pad, matching llama.cpp's mtmd_helper.
static int rt_feed_image(Runtime *rt, const VisionEngine *vis, const char *path,
                         int tok_start, int tok_pad, int tok_end, int with_head) {
    unsigned char *rgb = NULL;
    int w = 0, h = 0;
    if (vision_image_load(path, &rgb, &w, &h)) {
        rt_set_error("cannot read image %s: %s", path, vision_error());
        return -1;
    }
    float *pix = NULL;
    int tw = 0, th = 0;
    if (vision_preprocess(vis, rgb, w, h, &pix, &tw, &th)) {
        free(rgb); rt_set_error("image preprocess failed: %s", vision_error());
        return -1;
    }
    free(rgb);
    float *emb = NULL;
    int nt = 0;
    if (vision_encode(vis, pix, tw, th, &emb, &nt)) {
        free(pix); rt_set_error("image encode failed: %s", vision_error());
        return -1;
    }
    free(pix);
    const int patch = vision_patch_size(vis), merge = vision_merge(vis);
    const int gw = patch > 0 && merge > 0 ? tw / patch / merge : 0;
    const int E = rt->mdl->m.hp.n_embd;
    if (gw <= 0 || gw > nt || E != vision_text_dim(vis)) {
        free(emb); rt_set_error("image grid or embedding width mismatch");
        return -1;
    }
    int rc = 0;
    if (rt_feed_prefill(rt, tok_start)) rc = -1;
    const int p0 = rt->pos;
    for (int j = 0; j < nt && !rc; j++) {
        int mp[3] = { p0, p0 + j / gw, p0 + j % gw };
        if (rt_feed_prefill_embd(rt, tok_pad, emb + (size_t)j * E, mp)) rc = -1;
    }
    free(emb);
    if (!rc) {
        if (with_head) rc = rt_feed(rt, tok_end) ? -1 : 0;
        else           rc = rt_feed_prefill(rt, tok_end) ? -1 : 0;
    }
    return rc;
}

int rt_feed_vision(Runtime *rt, const VisionEngine *vis, const char *text) {
    if (!rt || !vis || !text) return -1;
    if (rt->g) {
        rt_set_error("image input needs the CPU path (set KLLM_CPU=1)");
        return -1;
    }
    const int vs = rt_special_id(rt, "<|vision_start|>");
    const int vp = rt_special_id(rt, "<|image_pad|>");
    const int ve = rt_special_id(rt, "<|vision_end|>");
    if (vs < 0 || vp < 0 || ve < 0) {
        rt_set_error("tokenizer has no <|vision_*|> tokens; not a VL vocabulary");
        return -1;
    }
    char *buf = strdup(text);
    int *ids = malloc(sizeof(int) * (size_t)rt->n_ctx);
    if (!buf || !ids) { free(buf); free(ids); return -1; }
    int rc = 0;
    char *p = buf;
    while (rc == 0) {
        char *m = strstr(p, RT_IMG_OPEN);
        char *img = NULL;
        if (m) {
            *m = 0;
            img = m + strlen(RT_IMG_OPEN);
            char *c = strchr(img, RT_IMG_CLOSE[0]);
            if (!c) { m = NULL; img = NULL; }   // malformed: keep as text
            else *c = 0;
        }
        if (*p) {
            int n = rt_encode(rt, p, ids, rt->n_ctx);
            if (n <= 0 || rt_prefill(rt, ids, n)) { rc = -1; break; }
        }
        if (!m) break;
        // An image followed by more text must not end on the LM head yet.
        char *after = img + strlen(img) + 1;
        int last = (*after == 0);
        if (rt_feed_image(rt, vis, img, vs, vp, ve, last)) { rc = -1; break; }
        if (last) break;
        p = after;
    }
    free(buf);
    free(ids);
    return rc;
}

const float *rt_logits(Runtime *rt) { return rt ? rt->logits : NULL; }

int rt_sample(Runtime *rt, const SampleParams *p) {
    if (!rt || !p) return -1;
    return sp_sample(rt->logits, rt->mdl->m.hp.n_vocab, rt->hist, rt->n_hist, p, &rt->rng);
}

int rt_sample_allow(Runtime *rt, const SampleParams *p, const unsigned char *allow) {
    if (!rt || !p) return -1;
    return sp_sample_allow(rt->logits, rt->mdl->m.hp.n_vocab, rt->hist, rt->n_hist,
                           p, &rt->rng, allow);
}

int rt_token_bytes(Runtime *rt, int id, const unsigned char **out) {
    if (!rt) return -1;
    return tok_token_bytes(rt->mdl->tok, id, out);
}

int rt_greedy(Runtime *rt) {
    if (!rt) return -1;
    int bi = 0;
    for (int i = 1; i < rt->mdl->m.hp.n_vocab; i++)
        if (rt->logits[i] > rt->logits[bi]) bi = i;
    return bi;
}

int rt_embed(Runtime *rt, const int *ids, int n, float *out, int cap) {
    if (!rt || !ids || n <= 0 || !out) return -1;
    const int E = rt->mdl->m.hp.n_embd;
    if (cap < E) return -1;
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= rt->mdl->m.hp.n_vocab) return -1;
    if (n > rt->n_ctx) n = rt->n_ctx;
    if (n > 4096) n = 4096;            // bound the hidden-state buffer
    rt_reset(rt);

    float *hx = malloc((size_t)n * E * 4);
    if (!hx) return -1;
    int ok = 0;
    if (rt->g && rt->g2) {
        if (qw_forward_gpu_hidden_batch(&rt->mdl->m, rt->g, ids, n, 0, hx) == 0)
            ok = qw_forward_gpu_suffix_hidden_batch(&rt->mdl->m, rt->g2, hx, 0, n, hx) == 0;
        gpu_select_slot(0);
    } else if (rt->g && rt->il0 == 0) {
        ok = qw_forward_gpu_hidden_batch(&rt->mdl->m, rt->g, ids, n, 0, hx) == 0;
    } else if (rt->g) {
        // Prefix on CPU in small chunks, suffix on GPU; the same buffer holds
        // the prefix output, then the suffix overwrites it chunk by chunk.
        for (int i = 0; i < n; i += 4) {
            int nb = n - i < 4 ? n - i : 4;
            qw_forward_cpu_part_batch(&rt->mdl->m, rt->st, ids + i, nb, i,
                                      hx + (size_t)i * E, rt->il0);
        }
        ok = qw_forward_gpu_suffix_hidden_batch(&rt->mdl->m, rt->g, hx, 0, n, hx) == 0;
    } else {
        for (int i = 0; i < n; i += 4) {
            int nb = n - i < 4 ? n - i : 4;
            qw_forward_cpu_part_batch(&rt->mdl->m, rt->st, ids + i, nb, i,
                                      hx + (size_t)i * E, rt->mdl->m.hp.n_layer);
        }
        ok = 1;
    }
    if (!ok) { free(hx); return -1; }

    // Final norm, mean pool over tokens, then L2 normalise.
    const float eps = rt->mdl->m.hp.eps;
    double *acc = calloc((size_t)E, sizeof(double));
    if (!acc) { free(hx); return -1; }
    for (int t = 0; t < n; t++) {
        const float *x = hx + (size_t)t * E;
        double ss = 0;
        for (int i = 0; i < E; i++) ss += (double)x[i] * x[i];
        float inv = 1.0f / sqrtf((float)(ss / E) + eps);
        for (int i = 0; i < E; i++) {
            float v = x[i] * inv * (rt->mdl->m.output_norm ? rt->mdl->m.output_norm[i] : 1.0f);
            acc[i] += v;
        }
    }
    double nrm = 0;
    for (int i = 0; i < E; i++) { acc[i] /= n; nrm += acc[i] * acc[i]; }
    nrm = nrm > 0 ? 1.0 / sqrt(nrm) : 0;
    for (int i = 0; i < E; i++) out[i] = (float)(acc[i] * nrm);
    free(acc);
    free(hx);
    return E;
}

// Chat rendering lives in chat.c: tools and tool results follow the model's
// own Qwen ChatML dialect. The CLI keeps the no-tools form.
int rt_chat_prompt(Runtime *rt, const ChatMsg *msgs, int n,
                   char *out, size_t cap, int think) {
    (void)rt;
    return chat_prompt_mode(msgs, n, NULL, 0, CHAT_MODE_QWEN, think, out, cap);
}

// Number of tokens in the rendered prompt that every later turn will share.
// The renderer ends with a generation prompt ("<|im_start|>assistant\n" plus
// the empty thinking block), which the next request replaces with the reply
// content, so a snapshot taken there never matches the follow-up. Cutting the
// suffix gives a prefix that the next turn keeps; its few tokens are cheap to
// prefill again. The result is accepted only if tokenizing the cut text
// reproduces the same ids, so a tokenizer boundary can never desync it.
int rt_stable_prompt_tokens(Runtime *rt, const char *text, const int *ids, int n) {
    if (!rt || !text || !ids || n <= 0) return n;
    const char *tail[3] = {
        "<|im_start|>assistant\n",
        "<|im_start|>assistant\n" THINK_OPEN "\n",
        "<|im_start|>assistant\n" THINK_OPEN "\n\n" THINK_CLOSE "\n\n",
    };
    size_t tl = strlen(text), cut = 0;
    for (int i = 0; i < 3; i++) {
        size_t s = strlen(tail[i]);
        if (tl >= s && memcmp(text + tl - s, tail[i], s) == 0) { cut = tl - s; break; }
    }
    if (cut == 0 || cut >= tl) return n;
    char *pre = malloc(cut + 1);
    int *sids = malloc(sizeof(int) * (size_t)n);
    if (!pre || !sids) { free(pre); free(sids); return n; }
    memcpy(pre, text, cut);
    pre[cut] = 0;
    int sn = rt_encode(rt, pre, sids, n);
    int ok = sn > 0 && sn <= n && !memcmp(sids, ids, (size_t)sn * sizeof(int));
    free(pre);
    free(sids);
    return ok ? sn : n;
}

