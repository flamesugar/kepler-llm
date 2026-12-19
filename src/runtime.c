// runtime.c — glue: GGUF + tokenizer + weights + KV/recurrent state.
#include "runtime.h"
#include "kl_backend.h"
#include "chat.h"
#include "think.h"
#include "model.h"
#include "gemma4.h"
#include "forward.h"
#include "gpu_model.h"
#include "gpu_split.h"
#include "gpu_batch.h"
#include "gpu.h"
#include "kv_fmt.h"
#include "qfmt.h"
#include "tokenizer.h"
#include "config.h"
#include "host_budget.h"
#include "clocksub.h"
#include "slots.h"
#include "ngram.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdarg.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>

// Per-session compute backend (CPU / full GPU / hybrid / layer split).
struct KlBackend {
    const char *name;
    void (*feed)(Runtime *rt, int token, int with_head);
    void (*prefill)(Runtime *rt, const int *ids, int n);
    int  (*feed_embd)(Runtime *rt, int token, const float *embd,
                      const int mpos[3], int with_head);
};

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
enum { RT_ARCH_QWEN = 0, RT_ARCH_GEMMA4 = 1 };

struct RtModel {
    QwModel    m;
    Gm4Model   gm4;    // only for RT_ARCH_GEMMA4; `m` is empty then
    int        arch;
    QwGpu     *g;       // stage 0 weights (single-device handle)
    QwGpu     *sg[GPU_MAX_SLOTS];  // layer-split stages; sg[0] == g
    int        n_stages;           // 1 = single device / hybrid / CPU
    int        stage_il0[GPU_MAX_SLOTS], stage_il1[GPU_MAX_SLOTS];
    Tokenizer *tok;
    char      *path;    // model file, for the snapshot fingerprint
    int        n_ctx;
    int        n_sessions;
    char       slot_id[SLOT_ID_MAX];   // registry entry while loaded
    long long  slot_ram_mb;            // cost reported to the slot pool
    long long  slot_vram_mb;
    int        il0;                    // first layer on the GPU (suffix plan)
    int        gpu_partial;            // core plan left some FFN on the CPU
    unsigned char *ffn_gpu;            // core plan mask, for the reported VRAM
    int        streamed;               // layers streamed from host RAM
    int        stream_from;            // first streamed layer (KLLM_STREAM)
    QwGpuPagedShare *paged_share;      // shared paged KV arena for forks/batches
};

struct Runtime {
    RtModel    *mdl;    // borrowed
    QwState    *st;
    Gm4State   *st4;    // RT_ARCH_GEMMA4 session state
    QwGpuState *gs;     // stage 0 state (NULL on the CPU path)
    QwGpuState *sgs[GPU_MAX_SLOTS]; // layer-split states; sgs[0] == gs
    GpuSplit   *split;  // non-NULL when the model is split across devices
    int         n_ctx, pos;
    int        *hist, n_hist;
    float      *logits;
    uint64_t    rng;
    int         il0;      // first layer on the GPU (0 = fully on GPU)
    float      *hx;       // CPU->GPU hidden-state handoff for partial offload
    int         owns_model;
    const KlBackend *be;  // selected once: cpu / cuda / hybrid

    // ---- greedy speculative decoding with n-gram drafts (KLLM_SPEC) -------
    // The n-gram index proposes up to spec_k continuations of the history
    // suffix; rt_verify_draft() checks them in one batched forward and commits
    // the accepted prefix to the state/history. rt_greedy() returns those
    // committed tokens one at a time and the matching rt_feed() calls become
    // no-ops. The pre-verification snapshot stays alive while the batch is not
    // fully confirmed: if the caller stops early (EOS, stop string, length,
    // cancel, or feeds a different token) the unconfirmed suffix is rolled
    // back lazily, so state/pos/history match the non-speculative run exactly.
    NgramIndex *spec_ix;       // NULL when off
    int         spec_ctx;      // n-gram context length
    int         spec_k;        // draft length per verification
    int         spec_ready;    // logits are valid for a fresh greedy step
    int         spec_learned;  // history prefix already added to spec_ix
    int         spec_pending[64];
    int         spec_n_pending;
    int         spec_confirmed;   // pending tokens whose rt_feed() ran
    RtSnap     *spec_snap;     // state before the pending batch
    unsigned long long spec_steps, spec_drafted, spec_accepted, spec_disabled;
};

// Position that excludes unconfirmed speculative tokens (what rt_pos and the
// public history view report while a draft batch is being consumed).
static int rt_eff_pos(const Runtime *rt) {
    int pos = rt ? rt->pos : 0;
    if (rt && rt->spec_n_pending > rt->spec_confirmed)
        pos -= rt->spec_n_pending - rt->spec_confirmed;
    return pos;
}

static const KlBackend g_be_split;

static void spec_pending_discard(Runtime *rt) {
    if (!rt) return;
    if (rt->spec_snap) { rt_snapshot_free(rt->spec_snap); rt->spec_snap = NULL; }
    rt->spec_n_pending = rt->spec_confirmed = 0;
}

static void spec_discard(Runtime *rt) {
    if (!rt) return;
    spec_pending_discard(rt);
}

static void spec_disable(Runtime *rt) {
    if (!rt) return;
    spec_pending_discard(rt);
    if (rt->spec_ix) { ngram_free(rt->spec_ix); rt->spec_ix = NULL; }
    rt->spec_ready = 0;
}

// Add transitions for history tokens not learned yet. The index is only a
// draft heuristic: stale entries affect hit rate, never correctness.
static void spec_learn(Runtime *rt) {
    if (!rt || !rt->spec_ix) return;
    if (rt->spec_learned > rt->n_hist) rt->spec_learned = rt->n_hist;
    if (rt->n_hist <= rt->spec_ctx) return;
    if (rt->spec_learned < rt->spec_ctx) rt->spec_learned = rt->spec_ctx;
    for (int i = rt->spec_learned; i < rt->n_hist; i++)
        ngram_add(rt->spec_ix, rt->hist + i - rt->spec_ctx, rt->hist[i]);
    rt->spec_learned = rt->n_hist;
}

static int spec_argmax(const float *v, int n);
static int rt_verify_draft_snap(Runtime *rt, const int *draft, int k,
                                int *bonus, RtSnap *snap);

// Roll back unconfirmed accepted draft tokens, keeping the ones whose
// rt_feed() was called. No-op when nothing is pending/unconfirmed.
static int spec_settle(Runtime *rt) {
    if (!rt || rt->spec_n_pending <= rt->spec_confirmed) {
        if (rt && rt->spec_n_pending) spec_pending_discard(rt);
        return 0;
    }
    int keep = rt->spec_confirmed;
    int keep_tok[64];
    if (keep > 0) memcpy(keep_tok, rt->spec_pending, (size_t)keep * sizeof(int));
    RtSnap *snap = rt->spec_snap;
    rt->spec_snap = NULL;
    rt->spec_n_pending = rt->spec_confirmed = 0;
    if (!snap) {
        rt_set_error("speculative state has no rollback snapshot");
        return -1;
    }
    if (rt_restore(rt, snap)) {
        rt_snapshot_free(snap);
        rt_set_error("cannot roll back unconfirmed draft tokens");
        return -1;
    }
    rt_snapshot_free(snap);
    if (keep > 0 && rt_prefill(rt, keep_tok, keep)) {
        rt_set_error("cannot replay confirmed draft tokens");
        return -1;
    }
    return 0;
}

// Architecture-neutral accessors. Gemma 4 keeps its hparams in Gm4Model and
// has no GPU path yet; the Qwen3.5 fields stay untouched.
static int rt_m_vocab(const RtModel *m) {
    return m->arch == RT_ARCH_GEMMA4 ? m->gm4.hp.n_vocab : m->m.hp.n_vocab;
}
static int rt_m_embd(const RtModel *m) {
    return m->arch == RT_ARCH_GEMMA4 ? m->gm4.hp.n_embd : m->m.hp.n_embd;
}
static int rt_m_layer(const RtModel *m) {
    return m->arch == RT_ARCH_GEMMA4 ? m->gm4.hp.n_layer : m->m.hp.n_layer;
}
static int rt_is_g4(const Runtime *rt) {
    return rt && rt->mdl && rt->mdl->arch == RT_ARCH_GEMMA4;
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
    if (r->n_stages > 1) {
        unsigned long long b = 0;
        for (int i = 0; i < r->n_stages; i++) {
            int last = i == r->n_stages - 1;
            b += qw_gpu_stage_shared_bytes(&r->m, r->n_ctx, last);
            for (int il = r->stage_il0[i]; il < r->stage_il1[i]; il++)
                b += qw_gpu_layer_bytes(&r->m, il, r->n_ctx);
        }
        return b;
    }
    unsigned long long b = qw_gpu_shared_bytes(&r->m, r->n_ctx);
    int n = r->m.hp.n_layer;
    if (r->streamed) {
        for (int il = 0; il < r->stream_from && il < n; il++)
            b += qw_gpu_layer_bytes(&r->m, il, r->n_ctx);
        b += (unsigned long long)QW_STREAM_SLOTS * r->g->stream_slot_bytes;
        return b;
    }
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

// A weights handle is accepted only if one session's state also fits at the
// requested context. The probe state is freed right away; each session then
// allocates its own via qw_gpu_state_new().
static QwGpu *rt_gpu_new_layers(QwModel *m, int max_t, int il0) {
    QwGpu *g = qw_gpu_new_layers(m, max_t, il0);
    if (!g) return NULL;
    QwGpuState *s = qw_gpu_state_new(m, g, max_t);
    if (!s) { qw_gpu_free(g); return NULL; }
    qw_gpu_state_free(s);
    return g;
}

static QwGpu *rt_gpu_new_core(QwModel *m, int max_t, const unsigned char *ffn_gpu) {
    QwGpu *g = qw_gpu_new_core(m, max_t, ffn_gpu);
    if (!g) return NULL;
    QwGpuState *s = qw_gpu_state_new(m, g, max_t);
    if (!s) { qw_gpu_free(g); return NULL; }
    qw_gpu_state_free(s);
    return g;
}

static QwGpu *rt_gpu_new_stream(QwModel *m, int max_t, int resident_layers) {
    QwGpu *g = qw_gpu_new_stream(m, max_t, resident_layers);
    if (!g) return NULL;
    QwGpuState *s = qw_gpu_state_new(m, g, max_t);
    if (!s) { qw_gpu_free(g); return NULL; }
    qw_gpu_state_free(s);
    return g;
}

// Automatic host-RAM streaming: full residency did not fit, but the host may
// have room to pin the non-resident layers. Pick the largest resident prefix
// that fits both the device and the host budget, then let the caller fall back
// to a CPU/GPU split if the allocation still fails. Explicit KLLM_STREAM wins
// over this path and KLLM_NO_STREAM=1 disables it.
static QwGpu *rt_try_auto_stream(RtModel *r, const char *path,
                                 unsigned long long dev_free,
                                 unsigned long long dev_total,
                                 int *resident_out,
                                 unsigned long long *host_out) {
    if (!r || !resident_out) return NULL;
    const char *ns = getenv("KLLM_NO_STREAM");
    if (ns && *ns && *ns != '0') return NULL;
    const char *es = getenv("KLLM_STREAM");
    if (es && *es) return NULL;             // explicit override wins
    const int n = r->m.hp.n_layer;
    if (n <= 0 || !dev_free) return NULL;

    KeplerConfig kc;
    kc_defaults(&kc);
    kc.ctx = r->n_ctx;
    plan_cfg_kv(&kc);
    KcPlan pl;
    if (kc_plan_budget(path, &kc, &pl, dev_free, dev_total) || !pl.budget_bytes)
        return NULL;
    unsigned long long cap = pl.free_bytes ? pl.free_bytes : pl.budget_bytes;
    unsigned long long reserve = pl.reserve_bytes;
    // The per-layer numbers below already include KV/state and scratch; keep
    // only a driver-sized margin so one big FFN does not cost a whole layer.
    if (reserve > (24ULL << 20)) reserve = 24ULL << 20;

    unsigned long long *vram = malloc((size_t)n * sizeof *vram);
    unsigned long long *host = malloc((size_t)n * sizeof *host);
    unsigned long long *host_suffix = calloc((size_t)n + 1, sizeof *host_suffix);
    if (!vram || !host || !host_suffix) {
        free(vram); free(host); free(host_suffix);
        return NULL;
    }
    int streamable = 1;
    for (int il = 0; il < n; il++) {
        vram[il] = qw_gpu_layer_bytes(&r->m, il, r->n_ctx);
        host[il] = qw_gpu_stream_layer_bytes(&r->m, il);
        if (!host[il]) streamable = 0;
    }
    if (streamable)
        for (int il = n - 1; il >= 0; il--)
            host_suffix[il] = host_suffix[il + 1] + host[il];

    HostBudget hb;
    if (host_budget_from_system(&hb)) host_budget_init(&hb, 0, -1, 0);
    unsigned long long host_b = 0, vram_b = 0;
    int k = streamable
        ? host_budget_stream_plan(&hb, vram, host, n,
                                  qw_gpu_shared_bytes(&r->m, r->n_ctx),
                                  cap, reserve, QW_STREAM_SLOTS,
                                  &host_b, &vram_b)
        : -1;
    if (getenv("KLLM_DBG_PLAN")) {
        unsigned long long sum_v = 0, sum_h = 0, max_h = 0;
        for (int il = 0; il < n; il++) {
            sum_v += vram[il]; sum_h += host[il];
            if (host[il] > max_h) max_h = host[il];
        }
        fprintf(stderr, "[plan] stream: streamable=%d resident=%d host=%llu MB "
                        "vram=%llu MB cap=%llu MB host_free=%lld MB sums: vram=%llu "
                        "host=%llu slot=%llu shared=%llu\n",
                streamable, k, host_b >> 20, vram_b >> 20, cap >> 20,
                host_budget_free_mb(&hb), sum_v >> 20, sum_h >> 20, max_h >> 20,
                (unsigned long long)qw_gpu_shared_bytes(&r->m, r->n_ctx) >> 20);
    }
    // k == n would mean the resident plan fits; the caller already tried it.
    if (k < 0 || k >= n) { free(vram); free(host); free(host_suffix); return NULL; }

    QwGpu *g = NULL;
    int resident = k;
    // A failed allocation is usually fragmentation at the margin. Move one
    // layer from the resident prefix into the streamed set while the bigger
    // pinned total still fits the host budget, but do not thrash forever.
    for (int attempt = 0; attempt < 4 && resident >= 0; attempt++) {
        unsigned long long need = host_suffix[resident];
        long long need_mb = (long long)((need + ((1ULL << 20) - 1)) >> 20);
        if (!host_budget_can_pin(&hb, need_mb)) break;
        g = rt_gpu_new_stream(&r->m, r->n_ctx, resident);
        if (g) {
            *resident_out = resident;
            if (host_out) *host_out = need;
            break;
        }
        if (resident == 0) break;
        resident--;
    }
    free(vram); free(host); free(host_suffix);
    return g;
}

// ---- layer split across device slots (KLLM_DEVICES) ------------------------
// Internal experiment switch: KLLM_DEVICES="0,1" assigns contiguous layer
// ranges to one CUDA context per listed device (the same index may repeat:
// "0,0" creates two virtual GPU slots on one card for testing). KLLM_SPLIT,
// when set, gives explicit layer boundaries ("8,16" = 3 stages).
static int split_parse_devices(const char *env, int *devs, int max) {
    if (!env || !*env) return 0;
    int n = 0;
    const char *p = env;
    while (*p && n < max) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p || v < 0 || v > 1000) return -1;
        devs[n++] = (int)v;
        if (*end == ',') p = end + 1;
        else if (*end == 0) break;
        else return -1;
    }
    return n;
}

static int split_parse_bounds(const char *env, int n_layer, int *cuts, int max) {
    if (!env || !*env) return -1;
    int n = 0;
    const char *p = env;
    while (*p && n < max - 1) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p || v <= 0 || v >= n_layer) return -1;
        if (n > 0 && v <= cuts[n - 1]) return -1;
        cuts[n++] = (int)v;
        if (*end == ',') p = end + 1;
        else if (*end == 0) break;
        else return -1;
    }
    return n;
}

// Create stage contexts and pick layer boundaries for `devs[0..nd-1]`.
static int rt_gpu_new_split(RtModel *r, const char *dev_env) {
    const QwModel *m = &r->m;
    const QwHparams *h = &m->hp;
    const int n = h->n_layer;
    int devs[GPU_MAX_SLOTS];
    int nd = split_parse_devices(dev_env, devs, GPU_MAX_SLOTS);
    if (nd < 2) {
        fprintf(stderr, "runtime: KLLM_DEVICES needs at least two devices (got %d)\n", nd);
        return -1;
    }
    int cuts[GPU_MAX_SLOTS];
    int ncut = 0;
    const char *se = getenv("KLLM_SPLIT");
    if (se && *se) {
        ncut = split_parse_bounds(se, n, cuts, GPU_MAX_SLOTS);
        if (ncut <= 0 || ncut != nd - 1) {
            fprintf(stderr, "runtime: KLLM_SPLIT=%s does not match %d device(s) for %d layers\n",
                    se, nd, n);
            return -1;
        }
    }
    // Initialise one slot per stage and record each slot's available VRAM.
    unsigned long long free_b[GPU_MAX_SLOTS], total_b[GPU_MAX_SLOTS];
    int dup[GPU_MAX_SLOTS];
    for (int i = 0; i < nd; i++) {
        if (gpu_slot_init(i, devs[i])) {
            fprintf(stderr, "runtime: GPU slot %d (device %d): %s\n", i, devs[i],
                    gpu_last_error());
            return -1;
        }
        dup[i] = 0;
        for (int j = 0; j < i; j++) if (devs[j] == devs[i]) dup[i]++;
        for (int j = i + 1; j < nd; j++) if (devs[j] == devs[i]) dup[i]++;
        if (gpu_slot_select(i)) return -1;
        free_b[i] = total_b[i] = 0;
        if (gpu_mem_info(&free_b[i], &total_b[i])) {
            fprintf(stderr, "runtime: GPU slot %d memory query failed: %s\n", i,
                    gpu_last_error());
            return -1;
        }
        // Several slots on one physical device share its free memory; give
        // each a fair share when planning.
        if (dup[i] > 0) free_b[i] /= (unsigned long long)(dup[i] + 1);
    }
    // Per-layer device bytes (weights + KV/recurrent state) and per-stage
    // fixed bytes (shared tensors, scratch, head, driver margin).
    unsigned long long eff[QW_MAX_LAYER];
    unsigned long long total_eff = 0;
    for (int il = 0; il < n; il++) {
        unsigned long long lb = qw_gpu_layer_bytes(m, il, r->n_ctx);
        unsigned long long s0 = qw_gpu_state_range_bytes(m, 0, 0, r->n_ctx);
        unsigned long long s1 = qw_gpu_state_range_bytes(m, il, il + 1, r->n_ctx);
        eff[il] = lb + (s1 > s0 ? s1 - s0 : 0);
        total_eff += eff[il];
    }
    unsigned long long usable[GPU_MAX_SLOTS], fixed[GPU_MAX_SLOTS];
    unsigned long long reserve = 64ULL << 20;
    unsigned long long capsum = 0;
    for (int i = 0; i < nd; i++) {
        int last = i == nd - 1;
        fixed[i] = qw_gpu_stage_shared_bytes(m, r->n_ctx, last) + reserve;
        usable[i] = free_b[i] > fixed[i] ? free_b[i] - fixed[i] : 0;
        capsum += usable[i];
        if (getenv("KLLM_DBG_PLAN"))
            fprintf(stderr, "[plan] stage %d dev=%d: free=%llu MB fixed=%llu MB "
                            "cap=%llu MB\n", i, devs[i], free_b[i] >> 20,
                    fixed[i] >> 20, usable[i] >> 20);
    }
    int il0[GPU_MAX_SLOTS], il1[GPU_MAX_SLOTS];
    if (ncut > 0) {
        il0[0] = 0;
        for (int i = 0; i < nd; i++) {
            il1[i] = i < ncut ? cuts[i] : n;
            il0[i + 1] = il1[i];
        }
    } else {
        if (!capsum) {
            fprintf(stderr, "runtime: layer split: no usable VRAM across %d slots\n", nd);
            return -1;
        }
        // Allocate layer weight roughly in proportion to each slot's capacity.
        int il = 0;
        unsigned long long acc_cap = 0, acc_eff = 0;
        for (int i = 0; i < nd; i++) {
            il0[i] = il;
            if (i == nd - 1) { il1[i] = n; il = n; break; }
            acc_cap += usable[i];
            unsigned long long target = (unsigned long long)
                ((long double)total_eff * (long double)acc_cap / (long double)capsum);
            int max_end = n - (nd - 1 - i);   // leave one layer per later stage
            int end = i == 0 ? 0 : il;
            while (end < max_end) {
                unsigned long long next = acc_eff + eff[end];
                if (end >= il + 1 && next > target + (eff[end] / 2)) break;
                acc_eff = next;
                end++;
            }
            if (end <= il) end = il + 1;
            if (end > max_end) end = max_end;
            il1[i] = end;
            il = end;
        }
    }
    // Validate the plan against each slot's usable capacity.
    int bad = 0;
    for (int i = 0; i < nd; i++) {
        unsigned long long need = 0;
        int a = il0[i], b = il1[i];
        if (b <= a || a < 0 || b > n) { bad = 1; break; }
        for (int il = a; il < b; il++) need += eff[il];
        if (getenv("KLLM_DBG_PLAN"))
            fprintf(stderr, "[plan] stage %d layers [%d,%d): need=%llu MB "
                            "(weights+state), cap=%llu MB\n", i, a, b,
                    need >> 20, usable[i] >> 20);
        if (need > usable[i]) bad = 1;
    }
    if (bad) {
        fprintf(stderr, "runtime: layer split plan does not fit the selected devices\n");
        return -1;
    }
    // Upload one QwGpu per stage. Only the last stage owns the LM head.
    r->n_stages = nd;
    for (int i = 0; i < nd; i++) {
        r->stage_il0[i] = il0[i];
        r->stage_il1[i] = il1[i];
        r->sg[i] = qw_gpu_new_range(&r->m, r->n_ctx, il0[i], il1[i], i, i == nd - 1);
        if (!r->sg[i]) {
            fprintf(stderr, "runtime: GPU stage %d (layers [%d,%d)) upload failed: %s\n",
                    i, il0[i], il1[i], gpu_last_error());
            for (int j = 0; j < i; j++) {
                qw_gpu_free(r->sg[j]);
                r->sg[j] = NULL;
            }
            r->n_stages = 0;
            return -1;
        }
        if (getenv("KLLM_DBG_PLAN"))
            fprintf(stderr, "runtime: layer split stage %d on device %d: layers [%d,%d)\n",
                    i, devs[i], il0[i], il1[i]);
    }
    r->g = r->sg[0];
    // Leave the calling thread on stage 0; per-call entry points switch slots.
    if (gpu_slot_select(r->sg[0]->dev_slot)) return -1;
    return 0;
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

    r->arch = gemma4_is_model(path) == 1 ? RT_ARCH_GEMMA4 : RT_ARCH_QWEN;
    if (r->arch == RT_ARCH_GEMMA4) {
        if (gemma4_load(&r->gm4, path)) {
            rt_set_error("%s: unsupported or corrupt Gemma 4 GGUF (details above)", path);
            tok_free(r->tok); free(r); return NULL;
        }
        if (r->gm4.hp.ctx_train > 0 && r->n_ctx > r->gm4.hp.ctx_train) {
            fprintf(stderr, "runtime: requested ctx %d > model context_length %d; clamping\n",
                    r->n_ctx, r->gm4.hp.ctx_train);
            r->n_ctx = r->gm4.hp.ctx_train;
        }
        r->path = strdup(path);
        r->il0 = 0;
        rt_slot_register(r, t_load0);
        return r;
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
    if (!getenv("KLLM_CPU") && want != 0) {
      const char *dev_env = getenv("KLLM_DEVICES");
      if (dev_env && *dev_env && r->arch == RT_ARCH_QWEN) {
        if (rt_gpu_new_split(r, dev_env)) {
            rt_set_error("layer split across KLLM_DEVICES=%s failed", dev_env);
            qw_free(&r->m);
            tok_free(r->tok);
            free(r);
            return NULL;
        }
        il0 = 0;
      } else {
        int gin = gpu_init() == 0;
        if (!gin) fprintf(stderr, "runtime: gpu_init failed: %s\n", gpu_last_error());
        unsigned long long dev_free = 0, dev_total = 0;
        if (gin && gpu_mem_info(&dev_free, &dev_total)) dev_free = dev_total = 0;
        if (gin) {
            // Opt-in host-RAM streaming (KLLM_STREAM=resident layer count):
            // all layers run on the GPU, the non-resident ones are prefetched
            // layer by layer from pinned host slabs into two VRAM slots.
            const char *se = getenv("KLLM_STREAM");
            if (se && *se && !getenv("KLLM_CPU")) {
                int resident = atoi(se);
                if (resident < 0) resident = 0;
                if (resident > n_layer) resident = n_layer;
                r->g = rt_gpu_new_stream(&r->m, r->n_ctx, resident);
                if (r->g) {
                    il0 = 0;
                    r->streamed = 1;
                    r->stream_from = resident;
                    if (resident < n_layer)
                        fprintf(stderr, "runtime: host-RAM streaming: %d layers resident on GPU, "
                                        "%d streamed from host RAM (slot %.1f MB)\n",
                                resident, n_layer - resident,
                                r->g->stream_slot_bytes / 1048576.0);
                } else {
                    fprintf(stderr, "runtime: KLLM_STREAM=%s failed (%s); using the normal plan\n",
                            se, gpu_last_error());
                }
            }
            if (!r->g) {
                int gl = want < 0 ? n_layer : want;      // layers wanted on the GPU
                il0 = n_layer - gl;
                r->g = rt_gpu_new_layers(&r->m, r->n_ctx, il0);
                if (!r->g) il0 = 0;
            }
            if (gin && !r->g && want < 0) {
                // The model does not fit fully. Before dropping layers to the
                // CPU, try keeping every layer on the GPU with the overflow in
                // pinned host RAM: streaming was measured slightly faster than
                // a CPU FFN split on the 4B model and keeps the same tokens.
                int resident = 0;
                unsigned long long host_need = 0;
                r->g = rt_try_auto_stream(r, path, dev_free, dev_total,
                                          &resident, &host_need);
                if (r->g) {
                    il0 = 0;
                    r->streamed = 1;
                    r->stream_from = resident;
                    fprintf(stderr, "runtime: auto host-RAM streaming: %d layers resident "
                                    "on GPU, %d streamed from host RAM (slot %.1f MB, "
                                    "%.1f GB pinned; KLLM_NO_STREAM=1 disables)\n",
                            resident, n_layer - resident,
                            r->g->stream_slot_bytes / 1048576.0,
                            host_need / 1073741824.0);
                } else if (getenv("KLLM_DBG_PLAN")) {
                    fprintf(stderr, "[plan] auto streaming not used\n");
                }
            }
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
                r->g = rt_gpu_new_core(&r->m, r->n_ctx, ffn_gpu);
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
                    r->g = rt_gpu_new_layers(&r->m, cand, 0);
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
                    r->g = rt_gpu_new_layers(&r->m, r->n_ctx, il0);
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
      }
    } else {
        fprintf(stderr, "runtime: KLLM_CPU=1, using CPU (single-threaded)\n");
    }

    // The handle holds weights only; each session allocates its own KV,
    // recurrent and scratch buffers in session_new().
    r->path = strdup(path);
    r->il0 = il0;
    rt_slot_register(r, t_load0);
    return r;
}

void rt_model_free(RtModel *r) {
    if (!r) return;
    if (r->paged_share) {
        if (r->g && gpu_slot_select(r->g->dev_slot) == 0)
            qw_gpu_paged_share_free(r->paged_share);
        r->paged_share = NULL;
    }
    slot_unregister(r->slot_id);
    free(r->ffn_gpu);
    if (r->n_stages > 1) {
        for (int i = 0; i < r->n_stages; i++) qw_gpu_free(r->sg[i]);
    } else {
        qw_gpu_free(r->g);
    }
    if (r->arch == RT_ARCH_GEMMA4) gemma4_free(&r->gm4);
    else qw_free(&r->m);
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

    rt->logits = malloc((size_t)rt_m_vocab(r) * 4);
    rt->hist = malloc((size_t)r->n_ctx * sizeof(int));
    if (!rt->logits || !rt->hist) { why = "host logits/history buffer"; goto fail; }

    if (r->arch == RT_ARCH_GEMMA4) {
        rt->st4 = gemma4_state_new(&r->gm4, rt->n_ctx);
        if (!rt->st4) { why = "Gemma 4 KV/scratch state"; goto fail; }
        rt->be = kl_backend_for(0, rt_m_layer(r));
        r->n_sessions++;
        return rt;
    }

    if (r->n_stages > 1) {
        rt->il0 = 0;
        for (int i = 0; i < r->n_stages; i++) {
            rt->sgs[i] = qw_gpu_state_new(&r->m, r->sg[i], rt->n_ctx);
            if (!rt->sgs[i]) { why = "split-stage KV/recurrent/scratch state"; goto fail; }
        }
        rt->gs = rt->sgs[0];
        rt->split = gpu_split_new(&r->m, r->n_stages, r->sg, rt->sgs);
        if (!rt->split) { why = "split-stage handoff buffers"; goto fail; }
    } else if (r->g) {
        int pkind = -1;
        if (r->g->il0 == 0 && qw_gpu_paged_kind(&r->m, r->g, &pkind)) {
            if (!r->paged_share) {
                int maxb = (r->n_ctx + 63) / 64;
                r->paged_share = qw_gpu_paged_share_new(&r->m, r->g, maxb, &pkind);
            }
            if (r->paged_share)
                rt->gs = qw_gpu_state_new_shared(&r->m, r->g, rt->n_ctx,
                                                 r->paged_share);
        }
        if (!rt->gs) {
            rt->gs = qw_gpu_state_new(&r->m, r->g, rt->n_ctx);
        }
        if (!rt->gs) { why = "device KV/recurrent/scratch state"; goto fail; }
        rt->il0 = r->g->il0;
    }
    if (!rt->split && (!rt->gs || rt->il0 > 0)) {
        // CPU KV/state is only useful when the GPU path is not in use: at a
        // 40k context it is ~1 GiB of host RAM that the GPU path never touches.
        rt->st = qw_state_new(&r->m, rt->n_ctx);
        if (!rt->st) { why = "host KV state"; goto fail; }
        // Room for one CPU prefill chunk: the CPU fills B hidden states, then
        // either the GPU suffix or the LM head consumes them.
        rt->hx = malloc((size_t)r->m.hp.n_embd * QF_PREFILL_CHUNK * 4);
        if (!rt->hx) { why = "host prefill handoff buffer"; goto fail; }
    }

    rt->be = rt->split ? &g_be_split : kl_backend_for(rt->gs != NULL, rt->il0);
    // Optional greedy speculative decoding with n-gram drafts. Drafts only
    // change the verification schedule, never the emitted tokens, so it is
    // safe to enable behind an internal env switch (KLLM_SPEC=ngram / 1).
    {
        const char *sp = getenv("KLLM_SPEC");
        int paged = rt->gs && rt->gs->paged;
        if (paged && sp && *sp && strcmp(sp, "0") && strcmp(sp, "off"))
            fprintf(stderr, "[paged] KLLM_SPEC ignored: speculative rollback "
                            "uses dense KV snapshots\n");
        if (!paged && sp && *sp && strcmp(sp, "0") && strcmp(sp, "off")) {
            int ctx = 4, k = 8;
            const char *sc = getenv("KLLM_SPEC_CTX");
            const char *sk = getenv("KLLM_SPEC_K");
            if (sc) { int v = atoi(sc); if (v >= 2 && v <= NGRAM_MAX_CTX) ctx = v; }
            if (sk) { int v = atoi(sk); if (v >= 1 && v <= 32) k = v; }
            rt->spec_ix = ngram_new(ctx, (size_t)1 << 15);
            if (rt->spec_ix) {
                rt->spec_ctx = ctx;
                rt->spec_k = k;
            }
        }
    }
    // Each session owns its graph set (QwGpuState.graphs), so several sessions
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
                    rt_model_state_bytes(r, rt->n_ctx) >> 20, rt->n_ctx);
        fprintf(stderr, "runtime: lower --ctx or the number of sessions\n");
        if (tot)
            rt_set_error("cannot allocate %s at ctx %d: GPU is using %llu of %llu MB; "
                         "lower --ctx or close another session", why, rt->n_ctx,
                         (tot - fr) >> 20, tot >> 20);
        else
            rt_set_error("cannot allocate %s at ctx %d", why, rt->n_ctx);
    }
    if (rt->split) gpu_split_free(rt->split);
    if (r->n_stages > 1) {
        for (int i = 0; i < r->n_stages; i++) qw_gpu_state_free(rt->sgs[i]);
    } else {
        qw_gpu_state_free(rt->gs);
    }
    if (rt->st) qw_state_free(rt->st, &r->m);
    gemma4_state_free(rt->st4);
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
    spec_disable(rt);
    if (rt->split) gpu_split_free(rt->split);
    if (r && r->n_stages > 1) {
        for (int i = 0; i < r->n_stages; i++) qw_gpu_state_free(rt->sgs[i]);
    } else {
        qw_gpu_state_free(rt->gs);
    }
    if (rt->st) qw_state_free(rt->st, &r->m);
    gemma4_state_free(rt->st4);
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

Runtime *rt_session_fork(Runtime *src) {
    if (!src || !src->mdl || !src->gs || !src->gs->paged ||
        !src->gs->paged_share || src->mdl->n_stages > 1 || src->split ||
        src->mdl->arch == RT_ARCH_GEMMA4 || !src->mdl->paged_share ||
        src->gs->paged_share != src->mdl->paged_share) {
        rt_set_error("fork requires a paged single-device GPU session");
        return NULL;
    }
    if (src->spec_n_pending > src->spec_confirmed) {
        rt_set_error("cannot fork with unconfirmed speculative tokens");
        return NULL;
    }
    Runtime *dst = session_new(src->mdl, 0, src->n_ctx);
    if (!dst) return NULL;
    if (src->pos < 0 || src->pos > src->n_ctx ||
        src->n_hist < 0 || src->n_hist > src->n_ctx ||
        qw_gpu_state_clone_prefix(dst->gs, src->gs, &src->mdl->m)) {
        rt_set_error("paged prefix fork failed");
        rt_session_free(dst);
        return NULL;
    }
    if (src->n_hist > 0)
        memcpy(dst->hist, src->hist, (size_t)src->n_hist * sizeof *dst->hist);
    const int V = rt_m_vocab(src->mdl);
    if (src->logits && dst->logits)
        memcpy(dst->logits, src->logits, (size_t)V * sizeof *dst->logits);
    dst->pos = src->pos;
    dst->n_hist = src->n_hist;
    dst->rng = src->rng;
    dst->spec_ready = 0;
    return dst;
}

struct RtBatch {
    RtModel *mdl;
    GpuPagedBatch *gb;
    Runtime **rts;
    int B;
};

RtBatch *rt_batch_new(Runtime *const *rts, int B) {
    if (!rts || B <= 0 || B > GPU_PAGED_BATCH_MAX) return NULL;
    RtModel *mdl = rts[0] ? rts[0]->mdl : NULL;
    if (!mdl || !mdl->g || mdl->n_stages > 1 || mdl->arch == RT_ARCH_GEMMA4 ||
        !mdl->paged_share) return NULL;
    QwGpuState *S[GPU_PAGED_BATCH_MAX];
    int cols = rts[0]->n_ctx;
    for (int j = 0; j < B; j++) {
        Runtime *rt = rts[j];
        if (!rt || rt->mdl != mdl || !rt->gs || !rt->gs->paged ||
            rt->gs->paged_share != mdl->paged_share ||
            rt->n_ctx != cols || rt->gs->max_t != rts[0]->gs->max_t ||
            rt->gs->paged_kind != rts[0]->gs->paged_kind ||
            rt->gs->paged_bpb != rts[0]->gs->paged_bpb)
            return NULL;
        S[j] = rt->gs;
    }
    RtBatch *b = calloc(1, sizeof *b);
    if (!b) return NULL;
    b->rts = malloc((size_t)B * sizeof *b->rts);
    if (!b->rts) { free(b); return NULL; }
    for (int j = 0; j < B; j++) b->rts[j] = rts[j];
    b->mdl = mdl;
    b->B = B;
    b->gb = gpu_paged_batch_new(&mdl->m, mdl->g, S, B,
                                mdl->paged_share->max_blocks);
    if (!b->gb) { free(b->rts); free(b); return NULL; }
    return b;
}

void rt_batch_free(RtBatch *b) {
    if (!b) return;
    gpu_paged_batch_free(b->gb);
    free(b->rts);
    free(b);
}

int rt_batch_size(const RtBatch *b) { return b ? b->B : 0; }

int rt_batch_feed(RtBatch *b, const int *tokens, int with_head,
                  float *logits, int *argmax) {
    if (!b || !tokens || (with_head && !logits && !argmax)) return -1;
    const int V = rt_m_vocab(b->mdl);
    QwGpuState *S[GPU_PAGED_BATCH_MAX];
    int pos[GPU_PAGED_BATCH_MAX];
    for (int j = 0; j < b->B; j++) {
        Runtime *rt = b->rts[j];
        if (!rt || rt->pos < 0 || rt->pos >= rt->n_ctx ||
            rt->pos != rt->n_hist || rt->spec_n_pending > rt->spec_confirmed ||
            tokens[j] < 0 || tokens[j] >= V)
            return -1;
        pos[j] = rt->pos;
        S[j] = rt->gs;
    }
    if (gpu_paged_batch_step(b->gb, &b->mdl->m, b->mdl->g, S, tokens, pos,
                             b->B, with_head, logits, argmax)) {
        rt_set_error("paged batch step failed: %s", gpu_last_error());
        return -1;
    }
    for (int j = 0; j < b->B; j++) {
        Runtime *rt = b->rts[j];
        rt->hist[rt->n_hist++] = tokens[j];
        rt->pos++;
        if (with_head && logits)
            memcpy(rt->logits, logits + (size_t)j * V, (size_t)V * 4);
        rt->spec_ready = 0;
    }
    return 0;
}

int rt_n_ctx(Runtime *rt)     { return rt ? rt->n_ctx : 0; }
int rt_n_vocab(Runtime *rt)   { return rt ? rt_m_vocab(rt->mdl) : 0; }
int rt_n_embd(Runtime *rt)    { return rt ? rt_m_embd(rt->mdl) : 0; }
int rt_is_gemma4(const Runtime *rt) { return rt_is_g4(rt); }
int rt_model_n_layer(RtModel *m) { return m ? rt_m_layer(m) : 0; }
int rt_model_n_ctx(RtModel *m)   { return m ? m->n_ctx : 0; }
int rt_model_n_vocab(RtModel *m) { return m ? rt_m_vocab(m) : 0; }
int rt_model_gpu_active(RtModel *m) { return m && m->g; }
long long rt_model_ram_mb(const RtModel *m) { return m ? m->slot_ram_mb : 0; }
long long rt_model_vram_mb(const RtModel *m) { return m ? m->slot_vram_mb : 0; }
long long rt_ram_mb(const Runtime *rt) { return rt && rt->mdl ? rt->mdl->slot_ram_mb : 0; }
long long rt_vram_mb(const Runtime *rt) { return rt && rt->mdl ? rt->mdl->slot_vram_mb : 0; }
size_t rt_model_state_bytes(RtModel *m, int n_ctx) {
    if (!m || !m->g) return 0;
    if (n_ctx <= 0 || n_ctx > m->n_ctx) n_ctx = m->n_ctx;
    if (m->n_stages > 1) {
        size_t total = 0;
        for (int i = 0; i < m->n_stages; i++)
            total += qw_gpu_state_plan_bytes(&m->m, m->sg[i],
                                             m->stage_il0[i],
                                             m->stage_il1[i], n_ctx);
        return total;
    }
    return qw_gpu_state_plan_bytes(&m->m, m->g, 0, m->m.hp.n_layer, n_ctx);
}
int rt_pos(Runtime *rt)       { return rt_eff_pos(rt); }

const int *rt_hist(const Runtime *rt, int *n) {
    if (n) *n = rt_eff_pos(rt);
    return rt ? rt->hist : NULL;
}

// K+V bytes occupied by one token in all full-attention layers.
size_t rt_kv_bytes_per_token(Runtime *rt) {
    if (!rt) return 0;
    if (rt->mdl->arch == RT_ARCH_GEMMA4) {
        const Gm4Hparams *h = &rt->mdl->gm4.hp;
        size_t per = 0;
        for (int il = 0; il < h->n_layer; il++) {
            const Gm4Layer *L = &rt->mdl->gm4.layers[il];
            if (L->has_kv)
                per += (size_t)2 * h->n_head_kv * (size_t)L->head_dim * sizeof(float);
        }
        return per;
    }
    const QwHparams *h = &rt->mdl->m.hp;
    // Match the formats gpu_model actually allocates (KLLM_KV_K/V), instead
    // of assuming f16: q8 halves this and q6/q4 shrink it further.
    int kk = getenv("KLLM_KV_K") ? atoi(getenv("KLLM_KV_K")) : KV_Q8;
    int vv = getenv("KLLM_KV_V") ? atoi(getenv("KLLM_KV_V")) : kk;
    kv_normalize(&kk, &vv, (size_t)h->head_dim);
    size_t hd = (size_t)h->head_dim;
    int full = 0;
    for (int il = 0; il < h->n_layer; il++) if (!rt->mdl->m.layers[il].is_recr) full++;
    if (rt->gs && rt->gs->paged) {
        size_t nkv = (size_t)h->n_head_kv;
        size_t row = rt->gs->paged_kind == 0
                   ? nkv * hd * 4
                   : ((nkv * 4 + nkv * hd + 3) & ~(size_t)3);
        return 2 * row * (size_t)full;
    }
    size_t per_row = kv_row_bytes(kk, hd) + kv_row_bytes(vv, hd) +
                     kv_scale_bytes(kk, hd) + kv_scale_bytes(vv, hd);
    return per_row * (size_t)h->n_head_kv * (size_t)full;
}
int rt_gpu_active(Runtime *rt){ return rt && rt->gs; }
int rt_paged_active(const Runtime *rt) {
    return rt && rt->gs && rt->gs->paged;
}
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
    spec_discard(rt);
    if (rt->mdl->arch == RT_ARCH_GEMMA4) {
        gemma4_state_reset(rt->st4);
    } else if (rt->split) {
        for (int i = 0; i < rt->mdl->n_stages; i++)
            qw_gpu_state_reset(rt->sgs[i], &rt->mdl->m);
    } else {
        qw_state_reset(rt->st, &rt->mdl->m);
        qw_gpu_state_reset(rt->gs, &rt->mdl->m);
    }
    rt->pos = rt->n_hist = 0;
    rt->spec_learned = 0;
    rt->spec_ready = 0;
    if (rt->spec_ix) ngram_clear(rt->spec_ix);
}

void rt_seed(Runtime *rt, uint64_t seed) {
    if (rt) rt->rng = seed ? seed : 0x9E3779B97F4A7C15ull;
}

int rt_reusable_prefix(Runtime *rt, const int *ids, int n) {
    if (!rt || !ids || n <= 0) return 0;
    int pos = rt_eff_pos(rt);
    if (pos <= 0 || pos > n) return 0;
    if (memcmp(rt->hist, ids, (size_t)pos * sizeof(int))) return 0;
    return pos;
}

int rt_lcp(Runtime *rt, const int *ids, int n) {
    if (!rt || !ids || n <= 0) return 0;
    int pos = rt_eff_pos(rt);
    int lim = pos < n ? pos : n;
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
    // Layer-split snapshots keep one KV/recurrent slice per stage; the single
    // plan leaves n_stages 0 and uses rec/kv above.
    int n_stages;
    int stage_il0[GPU_MAX_SLOTS], stage_il1[GPU_MAX_SLOTS];
    unsigned char *srec[GPU_MAX_SLOTS]; size_t srec_bytes[GPU_MAX_SLOTS];
    unsigned char *skv[GPU_MAX_SLOTS];  size_t skv_bytes[GPU_MAX_SLOTS];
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
    const QwGpu *w = rt->mdl->g;
    int vals[] = {
        m->hp.n_layer, m->hp.n_embd, m->hp.n_head, m->hp.n_head_kv,
        m->hp.head_dim, m->hp.n_vocab, w ? w->il0 : rt->il0,
        w ? w->kv_ktype : 0, w ? w->kv_vtype : 0,
    };
    h = snap_hash(h, vals, sizeof vals);
    int ns = rt->split ? rt->mdl->n_stages : 0;
    if (ns > 1) {
        int info[1 + 3 * GPU_MAX_SLOTS];
        info[0] = ns;
        for (int i = 0; i < ns; i++) {
            info[1 + 3 * i] = rt->mdl->stage_il0[i];
            info[2 + 3 * i] = rt->mdl->stage_il1[i];
            info[3 + 3 * i] = gpu_slot_device_index(rt->mdl->sg[i]->dev_slot);
        }
        h = snap_hash(h, info, (size_t)(1 + 3 * ns) * sizeof(int));
    }
    return h;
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
    const QwGpu *w = rt->mdl->g;
    const QwGpuState *s = rt->gs;
    size_t sb, cb;
    snap_layer_sizes(m, &sb, &cb);
    *rec = *kv = *crec = *ckv = 0;
    if (!s) {
        // Pure CPU: every layer lives in QwState, so all of it is "CPU
        // prefix" state from the snapshot's point of view.
        for (int il = 0; il < m->hp.n_layer; il++) {
            size_t cr, ck;
            *crec += qw_state_layer_bytes(m, il, n, &cr, &ck);
            *ckv += ck;
        }
        return;
    }
    for (int il = w->il0; il < m->hp.n_layer && il < w->n_layer; il++) {
        if (m->layers[il].is_recr) *rec += sb + cb;
        else {
            size_t pp[4];
            *kv += snap_kv_layer_bytes(m, w, n, pp);
        }
    }
    for (int il = 0; il < w->il0 && il < m->hp.n_layer; il++) {
        size_t cr, ck;
        *crec += qw_state_layer_bytes(m, il, n, &cr, &ck);
        *ckv += ck;
    }
}

// Sizes of one layer-split stage's snapshot slice.
static void snap_split_sizes(const Runtime *rt, int n, int stage,
                             size_t *rec, size_t *kv) {
    const QwModel *m = &rt->mdl->m;
    const QwGpu *g = rt->mdl->sg[stage];
    size_t sb, cb, pp[4];
    snap_layer_sizes(m, &sb, &cb);
    *rec = *kv = 0;
    int il0 = rt->mdl->stage_il0[stage];
    int il1 = rt->mdl->stage_il1[stage];
    for (int il = il0; il < il1 && il < m->hp.n_layer; il++) {
        if (m->layers[il].is_recr) *rec += sb + cb;
        else *kv += snap_kv_layer_bytes(m, g, n, pp);
    }
}

void rt_snapshot_free(RtSnap *s) {
    if (!s) return;
    free(s->hist); free(s->rec); free(s->kv);
    free(s->crec); free(s->ckv); free(s->logits);
    for (int i = 0; i < GPU_MAX_SLOTS; i++) {
        free(s->srec[i]); free(s->skv[i]);
    }
    free(s);
}

int rt_snapshot_len(const RtSnap *s) { return s ? s->n : 0; }

size_t rt_snapshot_bytes(const RtSnap *s) {
    if (!s) return 0;
    size_t b = sizeof *s + (size_t)s->n * sizeof(int) + s->rec_bytes + s->kv_bytes +
               s->crec_bytes + s->ckv_bytes + s->logits_bytes;
    for (int i = 0; i < s->n_stages && i < GPU_MAX_SLOTS; i++)
        b += s->srec_bytes[i] + s->skv_bytes[i];
    return b;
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

// Version 2: layer-split snapshots (one KV/recurrent slice per stage). Single
// device and CPU snapshots keep writing v1 so existing caches remain readable.
#define SNAP_VERSION2 2u
typedef struct {
    uint64_t rec_bytes, kv_bytes;
    int32_t  il0, il1;
    int32_t  kv_ktype, kv_vtype;
    int32_t  pad[2];
} SnapStageHdr;

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t hdr_bytes;
    uint64_t fp;
    int32_t  n, n_stages;
    int32_t  n_vocab, n_embd, n_layer, n_ctx;
    int32_t  kv_ktype, kv_vtype;
    int32_t  pad[2];
    uint64_t hist_bytes, logits_bytes;
    uint64_t payload_sum;
    SnapStageHdr st[GPU_MAX_SLOTS];
} SnapHdrV2;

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
    int v2 = s->n_stages >= 2;
    SnapHdr h;
    SnapHdrV2 h2;
    memset(&h, 0, sizeof h);
    memset(&h2, 0, sizeof h2);
    if (!v2) {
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
    } else {
        memcpy(h2.magic, SNAP_MAGIC, 8);
        h2.version = SNAP_VERSION2;
        h2.hdr_bytes = sizeof h2;
        h2.fp = s->fp;
        h2.n = s->n;
        h2.n_stages = s->n_stages;
        h2.n_vocab = s->n_vocab;
        h2.n_embd = s->n_embd;
        h2.n_layer = s->n_layer;
        h2.n_ctx = s->n_ctx;
        h2.kv_ktype = s->kv_ktype;
        h2.kv_vtype = s->kv_vtype;
        h2.hist_bytes = (uint64_t)s->n * sizeof(int);
        h2.logits_bytes = s->logits_bytes;
        for (int i = 0; i < s->n_stages && i < GPU_MAX_SLOTS; i++) {
            h2.st[i].rec_bytes = s->srec_bytes[i];
            h2.st[i].kv_bytes = s->skv_bytes[i];
            h2.st[i].il0 = s->stage_il0[i];
            h2.st[i].il1 = s->stage_il1[i];
            h2.st[i].kv_ktype = s->kv_ktype;
            h2.st[i].kv_vtype = s->kv_vtype;
        }
    }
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
    if (!v2) {
        if (fwrite(&h, sizeof h, 1, f) != 1) goto fail;
    } else {
        if (fwrite(&h2, sizeof h2, 1, f) != 1) goto fail;
    }
    uint64_t sum = 0xcbf29ce484222325ull;
    if (!v2) {
        if (snap_put(f, s->hist, (size_t)s->n * sizeof(int), &sum) ||
            snap_put(f, s->logits, s->logits_bytes, &sum) ||
            snap_put(f, s->rec, s->rec_bytes, &sum) ||
            snap_put(f, s->kv, s->kv_bytes, &sum) ||
            snap_put(f, s->crec, s->crec_bytes, &sum) ||
            snap_put(f, s->ckv, s->ckv_bytes, &sum)) goto fail;
        h.payload_sum = sum;
        if (fseek(f, 0, SEEK_SET) != 0 || fwrite(&h, sizeof h, 1, f) != 1) goto fail;
    } else {
        if (snap_put(f, s->hist, (size_t)s->n * sizeof(int), &sum) ||
            snap_put(f, s->logits, s->logits_bytes, &sum)) goto fail;
        for (int i = 0; i < s->n_stages && i < GPU_MAX_SLOTS; i++) {
            if (snap_put(f, s->srec[i], s->srec_bytes[i], &sum) ||
                snap_put(f, s->skv[i], s->skv_bytes[i], &sum)) goto fail;
        }
        h2.payload_sum = sum;
        if (fseek(f, 0, SEEK_SET) != 0 || fwrite(&h2, sizeof h2, 1, f) != 1) goto fail;
    }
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
    int rt_split = rt->split && rt->mdl->n_stages > 1;
    if (!rt_split && rt->gs && !rt->mdl->g->full_ready) return NULL;
    if (!rt->gs && !rt->st) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char magic[8];
    uint32_t ver = 0, hb = 0;
    if (fread(magic, 1, 8, f) != 8 || fread(&ver, 4, 1, f) != 1 ||
        fread(&hb, 4, 1, f) != 1 || memcmp(magic, SNAP_MAGIC, 8) != 0) {
        fclose(f);
        return NULL;
    }
    const QwModel *m = &rt->mdl->m;

    if (ver == SNAP_VERSION2) {
        SnapHdrV2 h;
        memset(&h, 0, sizeof h);
        memcpy(h.magic, magic, 8);
        h.version = ver;
        h.hdr_bytes = hb;
        if (hb != sizeof h ||
            fread((char *)&h + 16, 1, sizeof h - 16, f) != sizeof h - 16) {
            fclose(f);
            return NULL;
        }
        int ok = rt_split && h.n_stages >= 2 && h.n_stages <= GPU_MAX_SLOTS &&
                 h.n_stages == rt->mdl->n_stages &&
                 h.fp == snap_fingerprint(rt) &&
                 h.kv_ktype == (rt->mdl->sg[0] ? rt->mdl->sg[0]->kv_ktype : 0) &&
                 h.kv_vtype == (rt->mdl->sg[0] ? rt->mdl->sg[0]->kv_vtype : 0) &&
                 h.n > 0 && h.n <= rt->n_ctx &&
                 h.n_vocab == m->hp.n_vocab && h.n_embd == m->hp.n_embd &&
                 h.n_layer == m->hp.n_layer &&
                 h.hist_bytes == (uint64_t)h.n * sizeof(int) &&
                 h.logits_bytes == (uint64_t)m->hp.n_vocab * 4;
        if (ok) {
            for (int i = 0; i < h.n_stages; i++) {
                size_t rec = 0, kv = 0;
                snap_split_sizes(rt, h.n, i, &rec, &kv);
                if (h.st[i].rec_bytes != rec || h.st[i].kv_bytes != kv ||
                    h.st[i].il0 != rt->mdl->stage_il0[i] ||
                    h.st[i].il1 != rt->mdl->stage_il1[i] ||
                    h.st[i].kv_ktype != h.kv_ktype ||
                    h.st[i].kv_vtype != h.kv_vtype) {
                    ok = 0;
                    break;
                }
            }
        }
        if (!ok) {
            if (getenv("KLLM_DBG_SNAP"))
                fprintf(stderr, "[snap] reject v2 n=%d stages=%d/%d fp=%llx/%llx\n",
                        h.n, h.n_stages, rt->mdl->n_stages,
                        (unsigned long long)h.fp,
                        (unsigned long long)snap_fingerprint(rt));
            fclose(f);
            return NULL;
        }
        RtSnap *s = calloc(1, sizeof *s);
        if (!s) { fclose(f); return NULL; }
        s->n = h.n;
        s->n_stages = h.n_stages;
        s->il0 = 0;
        s->fp = h.fp;
        s->kv_ktype = h.kv_ktype;
        s->kv_vtype = h.kv_vtype;
        s->logits_bytes = (size_t)h.logits_bytes;
        s->hist = malloc((size_t)s->n * sizeof(int));
        s->logits = malloc(s->logits_bytes);
        int alloc_ok = s->hist && s->logits;
        for (int i = 0; i < s->n_stages && alloc_ok; i++) {
            s->stage_il0[i] = rt->mdl->stage_il0[i];
            s->stage_il1[i] = rt->mdl->stage_il1[i];
            s->srec_bytes[i] = (size_t)h.st[i].rec_bytes;
            s->skv_bytes[i] = (size_t)h.st[i].kv_bytes;
            s->srec[i] = s->srec_bytes[i] ? malloc(s->srec_bytes[i]) : NULL;
            s->skv[i] = s->skv_bytes[i] ? malloc(s->skv_bytes[i]) : NULL;
            if ((s->srec_bytes[i] && !s->srec[i]) ||
                (s->skv_bytes[i] && !s->skv[i])) alloc_ok = 0;
        }
        if (!alloc_ok) { fclose(f); rt_snapshot_free(s); return NULL; }
        uint64_t sum = 0xcbf29ce484222325ull;
        int bad = snap_get(f, s->hist, (size_t)s->n * sizeof(int), &sum) ||
                  snap_get(f, s->logits, s->logits_bytes, &sum);
        for (int i = 0; i < s->n_stages && !bad; i++) {
            bad = snap_get(f, s->srec[i], s->srec_bytes[i], &sum) ||
                  snap_get(f, s->skv[i], s->skv_bytes[i], &sum);
        }
        fclose(f);
        if (bad || sum != h.payload_sum) {
            rt_snapshot_free(s);
            return NULL;
        }
        return s;
    }

    if (ver != SNAP_VERSION) { fclose(f); return NULL; }
    SnapHdr h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, magic, 8);
    h.version = ver;
    h.hdr_bytes = hb;
    if (hb != sizeof h ||
        fread((char *)&h + 16, 1, sizeof h - 16, f) != sizeof h - 16) {
        fclose(f);
        return NULL;
    }
    const QwGpu *w = rt->mdl->g;
    const int plan_il0 = w ? w->il0 : -1;
    const int plan_k = w ? w->kv_ktype : 0;
    const int plan_v = w ? w->kv_vtype : 0;
    size_t rec = 0, kv = 0, crec = 0, ckv = 0;
    int ok = !rt_split &&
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
                    h.n, h.il0, plan_il0, h.kv_ktype, plan_k,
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
    if (spec_settle(rt)) return NULL;
    if (rt->pos <= 0) return NULL;
    int is_split = rt->split && rt->mdl->n_stages > 1;
    // Phase 1 paged KV uses fixed page pools without a host-page snapshot
    // format; snapshots/prefix caches simply stay unavailable in this mode.
    if (!is_split && rt->gs && rt->gs->paged) return NULL;
    if (is_split) {
        for (int i = 0; i < rt->mdl->n_stages; i++)
            if (!rt->mdl->sg[i] || !rt->mdl->sg[i]->full_ready) return NULL;
    } else {
        if (rt->gs && !rt->mdl->g->full_ready) return NULL;
        if (!rt->gs && !rt->st) return NULL;
    }
    QwModel *m = &rt->mdl->m;
    QwGpu *w = rt->mdl->g;
    QwGpuState *gs = rt->gs;
    RtSnap *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = rt->pos;
    s->n_stages = is_split ? rt->mdl->n_stages : 0;
    // il0 == -1 marks a pure-CPU snapshot; GPU snapshots always have il0 >= 0,
    // so the two formats can never be restored into the wrong plan.
    s->il0 = is_split ? 0 : (w ? w->il0 : -1);
    s->fp = snap_fingerprint(rt);
    s->kv_ktype = w ? w->kv_ktype : 0;
    s->kv_vtype = w ? w->kv_vtype : 0;
    s->n_vocab = m->hp.n_vocab;
    s->n_embd = m->hp.n_embd;
    s->n_layer = m->hp.n_layer;
    s->n_ctx = rt->n_ctx;
    s->hist = malloc((size_t)s->n * sizeof(int));
    s->logits_bytes = (size_t)m->hp.n_vocab * 4;
    s->logits = malloc(s->logits_bytes);
    if (!s->hist || !s->logits) { rt_snapshot_free(s); return NULL; }
    memcpy(s->hist, rt->hist, (size_t)s->n * sizeof(int));

    if (is_split) {
        size_t sb, cb, pp[4];
        snap_layer_sizes(m, &sb, &cb);
        for (int i = 0; i < s->n_stages; i++) {
            s->stage_il0[i] = rt->mdl->stage_il0[i];
            s->stage_il1[i] = rt->mdl->stage_il1[i];
            snap_split_sizes(rt, s->n, i, &s->srec_bytes[i], &s->skv_bytes[i]);
            s->srec[i] = s->srec_bytes[i] ? malloc(s->srec_bytes[i]) : NULL;
            s->skv[i] = s->skv_bytes[i] ? malloc(s->skv_bytes[i]) : NULL;
            if ((s->srec_bytes[i] && !s->srec[i]) ||
                (s->skv_bytes[i] && !s->skv[i])) {
                rt_snapshot_free(s);
                return NULL;
            }
        }
        int bad = 0;
        for (int i = 0; i < s->n_stages && !bad; i++) {
            const QwGpu *g = rt->mdl->sg[i];
            QwGpuState *sg = rt->sgs[i];
            if (gpu_slot_select(sg->dev_slot)) { bad = 1; break; }
            unsigned char *p = s->srec[i];
            int a = rt->mdl->stage_il0[i], b = rt->mdl->stage_il1[i];
            for (int il = a; il < b && il < m->hp.n_layer && !bad; il++) {
                if (!m->layers[il].is_recr) continue;
                bad |= gpu_mem_d2h(p, (unsigned long long)(uintptr_t)sg->gdn_state[il], sb);
                p += sb;
                bad |= gpu_mem_d2h(p, sg->d_conv_state[il], cb);
                p += cb;
            }
            p = s->skv[i];
            for (int il = a; il < b && il < m->hp.n_layer && !bad; il++) {
                if (m->layers[il].is_recr) continue;
                snap_kv_layer_bytes(m, g, s->n, pp);
                unsigned long long src[4] = { sg->d_kcache[il], sg->d_vcache[il],
                                              sg->d_kscale[il], sg->d_vscale[il] };
                for (int k = 0; k < 4; k++) {
                    if (!pp[k]) continue;
                    bad |= gpu_mem_d2h(p, src[k], pp[k]);
                    p += pp[k];
                }
            }
        }
        QwGpuState *last = rt->sgs[s->n_stages - 1];
        if (!bad && gpu_slot_select(last->dev_slot) == 0)
            bad |= gpu_mem_d2h(s->logits, last->d_logits, s->logits_bytes);
        else
            bad = 1;
        if (bad) { rt_snapshot_free(s); return NULL; }
        return s;
    }

    size_t sb, cb; snap_layer_sizes(m, &sb, &cb);
    snap_sizes(rt, s->n, &s->rec_bytes, &s->kv_bytes, &s->crec_bytes, &s->ckv_bytes);
    size_t pp[4];
    s->rec = s->rec_bytes ? malloc(s->rec_bytes) : NULL;
    s->kv = s->kv_bytes ? malloc(s->kv_bytes) : NULL;
    s->crec = s->crec_bytes ? malloc(s->crec_bytes) : NULL;
    s->ckv = s->ckv_bytes ? malloc(s->ckv_bytes) : NULL;
    if ((s->rec_bytes && !s->rec) || (s->kv_bytes && !s->kv) ||
        (s->crec_bytes && !s->crec) || (s->ckv_bytes && !s->ckv)) {
        rt_snapshot_free(s);
        return NULL;
    }

    if (!gs) {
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

    if (gpu_slot_select(gs->dev_slot)) { rt_snapshot_free(s); return NULL; }
    int bad = 0;
    bad |= gpu_mem_d2h(s->logits, gs->d_logits, s->logits_bytes);
    unsigned char *p = s->rec;
    for (int il = w->il0; il < gs->n_layer && !bad; il++) {
        if (!m->layers[il].is_recr) continue;
        bad |= gpu_mem_d2h(p, (unsigned long long)(uintptr_t)gs->gdn_state[il], sb);
        p += sb;
        bad |= gpu_mem_d2h(p, gs->d_conv_state[il], cb);
        p += cb;
    }
    p = s->kv;
    for (int il = w->il0; il < gs->n_layer && !bad; il++) {
        if (m->layers[il].is_recr) continue;
        snap_kv_layer_bytes(m, w, s->n, pp);
        unsigned long long dst[4] = { gs->d_kcache[il], gs->d_vcache[il],
                                      gs->d_kscale[il], gs->d_vscale[il] };
        for (int k = 0; k < 4; k++) {
            if (!pp[k]) continue;
            bad |= gpu_mem_d2h(p, dst[k], pp[k]);
            p += pp[k];
        }
    }
    if (w->il0 > 0 && rt->st) {
        p = s->crec;
        unsigned char *q = s->ckv;
        for (int il = 0; il < w->il0 && il < m->hp.n_layer && !bad; il++) {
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
    int rt_split = rt->split && rt->mdl->n_stages > 1;
    int s_split = s->n_stages >= 2;
    if (rt_split != s_split) return -1;
    if (!rt_split && rt->gs && rt->gs->paged) return -1;
    if (!rt_split) {
        if (rt->gs && !rt->mdl->g->full_ready) return -1;
        if (!rt->gs && !rt->st) return -1;
    }
    QwModel *m = &rt->mdl->m;

    if (rt_split) {
        const int ns = rt->mdl->n_stages;
        QwGpu *w = rt->mdl->g;
        if (s->il0 != 0 || s->n_stages != ns) return -1;
        if (s->kv_ktype != (w ? w->kv_ktype : 0) ||
            s->kv_vtype != (w ? w->kv_vtype : 0)) return -1;
        if (s->fp != snap_fingerprint(rt)) return -1;
        if (!s->logits || s->logits_bytes != (size_t)m->hp.n_vocab * 4) return -1;
        size_t sb, cb, pp[4];
        snap_layer_sizes(m, &sb, &cb);
        for (int i = 0; i < ns; i++) {
            size_t rec = 0, kv = 0;
            snap_split_sizes(rt, s->n, i, &rec, &kv);
            if (s->srec_bytes[i] != rec || s->skv_bytes[i] != kv ||
                (rec && !s->srec[i]) || (kv && !s->skv[i])) return -1;
        }
        spec_discard(rt);
        int bad = 0;
        for (int i = 0; i < ns && !bad; i++) {
            const QwGpu *g = rt->mdl->sg[i];
            QwGpuState *sg = rt->sgs[i];
            if (gpu_slot_select(sg->dev_slot)) { bad = 1; break; }
            const unsigned char *p = s->srec[i];
            int a = rt->mdl->stage_il0[i], b = rt->mdl->stage_il1[i];
            for (int il = a; il < b && il < m->hp.n_layer && !bad; il++) {
                if (!m->layers[il].is_recr) continue;
                bad |= gpu_mem_h2d((unsigned long long)(uintptr_t)sg->gdn_state[il], p, sb);
                p += sb;
                bad |= gpu_mem_h2d(sg->d_conv_state[il], p, cb);
                p += cb;
            }
            p = s->skv[i];
            for (int il = a; il < b && il < m->hp.n_layer && !bad; il++) {
                if (m->layers[il].is_recr) continue;
                snap_kv_layer_bytes(m, g, s->n, pp);
                unsigned long long dst[4] = { sg->d_kcache[il], sg->d_vcache[il],
                                              sg->d_kscale[il], sg->d_vscale[il] };
                for (int k = 0; k < 4; k++) {
                    if (!pp[k]) continue;
                    bad |= gpu_mem_h2d(dst[k], p, pp[k]);
                    p += pp[k];
                }
            }
        }
        if (bad) return -1;
        QwGpuState *last = rt->sgs[ns - 1];
        if (gpu_slot_select(last->dev_slot) ||
            gpu_mem_h2d(last->d_logits, s->logits, s->logits_bytes)) return -1;
        memcpy(rt->logits, s->logits, s->logits_bytes);
        if (rt->mdl->sg[0]) gpu_slot_select(rt->mdl->sg[0]->dev_slot);
        rt->pos = rt->n_hist = s->n;
        memcpy(rt->hist, s->hist, (size_t)s->n * sizeof(int));
        if (rt->spec_learned > rt->n_hist) rt->spec_learned = rt->n_hist;
        rt->spec_ready = 1;
        return 0;
    }

    QwGpu *w = rt->mdl->g;
    QwGpuState *gs = rt->gs;
    const int plan_il0 = w ? w->il0 : -1;
    if (s->il0 != plan_il0) return -1;
    if (s->kv_ktype != (w ? w->kv_ktype : 0) ||
        s->kv_vtype != (w ? w->kv_vtype : 0)) return -1;
    if (s->fp != snap_fingerprint(rt)) return -1;
    if (!s->logits || s->logits_bytes != (size_t)m->hp.n_vocab * 4) return -1;
    spec_discard(rt);
    if (!gs) {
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
        if (rt->spec_learned > rt->n_hist) rt->spec_learned = rt->n_hist;
        rt->spec_ready = 1;
        return 0;
    }
    // The restore can run before any forward on this thread (first request
    // after a restart, snapshot loaded from disk), so bind the device here.
    if (gpu_slot_select(gs->dev_slot)) return -1;
    size_t sb, cb; snap_layer_sizes(m, &sb, &cb);
    int bad = 0;
    bad |= gpu_mem_h2d(gs->d_logits, s->logits, s->logits_bytes);
    // Sampling reads the host mirror, not the device buffer; restore both or
    // the first token after a snapshot comes from the previous reply.
    memcpy(rt->logits, s->logits, s->logits_bytes);
    const unsigned char *p = s->rec;
    for (int il = w->il0; il < gs->n_layer && !bad; il++) {
        if (!m->layers[il].is_recr) continue;
        bad |= gpu_mem_h2d((unsigned long long)(uintptr_t)gs->gdn_state[il], p, sb);
        p += sb;
        bad |= gpu_mem_h2d(gs->d_conv_state[il], p, cb);
        p += cb;
    }
    p = s->kv;
    size_t pp[4];
    for (int il = w->il0; il < gs->n_layer && !bad; il++) {
        if (m->layers[il].is_recr) continue;
        snap_kv_layer_bytes(m, w, s->n, pp);
        unsigned long long dst[4] = { gs->d_kcache[il], gs->d_vcache[il],
                                      gs->d_kscale[il], gs->d_vscale[il] };
        for (int k = 0; k < 4; k++) {
            if (!pp[k]) continue;
            bad |= gpu_mem_h2d(dst[k], p, pp[k]);
            p += pp[k];
        }
    }
    if (w->il0 > 0 && rt->st) {
        p = s->crec;
        const unsigned char *q = s->ckv;
        for (int il = 0; il < w->il0 && il < m->hp.n_layer && !bad; il++) {
            size_t cr, ck;
            qw_state_layer_bytes(m, il, s->n, &cr, &ck);
            qw_state_copy_in(rt->st, m, il, s->n, cr ? p : NULL, ck ? q : NULL);
            p += cr; q += ck;
        }
    }
    if (bad) return -1;
    rt->pos = rt->n_hist = s->n;
    memcpy(rt->hist, s->hist, (size_t)s->n * sizeof(int));
    if (rt->spec_learned > rt->n_hist) rt->spec_learned = rt->n_hist;
    rt->spec_ready = 1;
    return 0;
}

// ---- compute backends -----------------------------------------------------
//
// The forward path is selected once per session. Keeping it in a table means
// the rest of the runtime does not branch on GPU/partial/CPU per token, and a
// future backend (another API, a reference implementation) plugs in here.

static int prefill_chunk(int def) {
    const char *e = getenv("KLLM_PREFILL_B");
    if (e) { int v = atoi(e); if (v >= 1 && v <= QF_PREFILL_CHUNK) return v; }
    return def;
}

static void cpu_feed(Runtime *rt, int token, int with_head) {
    (void)with_head;   // the CPU path always fills logits for compatibility
    qw_forward(&rt->mdl->m, rt->st, token, rt->pos, rt->logits);
}

static void cpu_prefill(Runtime *rt, const int *ids, int n) {
    // A QF_PREFILL_CHUNK-wide chunk amortises attention KV reads, GDN state
    // and conv over more tokens; projections inside still run at
    // QF_GEMV_MAXB rows, so a wide chunk does not spill registers.
    int pb = prefill_chunk(QF_PREFILL_CHUNK);
    for (int done = 0; done < n; ) {
        int nb = n - done; if (nb > pb) nb = pb;
        qw_forward_cpu_part_batch(&rt->mdl->m, rt->st, ids + done, nb,
                                  rt->pos + done, rt->hx,
                                  rt->mdl->m.hp.n_layer);
        done += nb;
    }
}

static int cpu_feed_embd(Runtime *rt, int token, const float *embd,
                         const int mpos[3], int with_head) {
    (void)token;
    qw_forward_embd(&rt->mdl->m, rt->st, embd, rt->pos, mpos,
                    with_head ? rt->logits : NULL);
    return 0;
}

static void gpu_feed(Runtime *rt, int token, int with_head) {
    if (with_head)
        qw_forward_gpu(&rt->mdl->m, rt->st, rt->mdl->g, rt->gs, token, rt->pos, rt->logits);
    else
        qw_forward_gpu_prefill(&rt->mdl->m, rt->st, rt->mdl->g, rt->gs, token, rt->pos);
}

static void gpu_prefill(Runtime *rt, const int *ids, int n) {
    qw_forward_gpu_prefill_batch(&rt->mdl->m, rt->st, rt->mdl->g, rt->gs, ids, n, rt->pos);
}

static int gpu_feed_embd(Runtime *rt, int token, const float *embd,
                         const int mpos[3], int with_head) {
    (void)token;
    if (with_head)
        qw_forward_gpu_embd(&rt->mdl->m, rt->mdl->g, rt->gs, embd, rt->pos, mpos,
                            rt->logits);
    else
        qw_forward_gpu_embd_prefill(&rt->mdl->m, rt->mdl->g, rt->gs, embd,
                                    rt->pos, mpos);
    return 0;
}

static void hybrid_feed(Runtime *rt, int token, int with_head) {
    qw_forward_cpu_part(&rt->mdl->m, rt->st, token, rt->pos, rt->hx, rt->il0);
    if (with_head)
        qw_forward_gpu_suffix(&rt->mdl->m, rt->mdl->g, rt->gs, rt->hx, rt->pos, rt->logits);
    else
        qw_forward_gpu_suffix_prefill(&rt->mdl->m, rt->mdl->g, rt->gs, rt->hx, rt->pos);
}

static void hybrid_prefill(Runtime *rt, const int *ids, int n) {
    // The CPU prefix is token-sequential (conv/GDN), the GPU suffix is
    // batched. Overlapping the two measured slower on this Ivy Bridge +
    // GT 740M pair (both bandwidth-bound), so keep serial chunks. B=8
    // amortises CPU prefix state and matches the widest shared-memory batch;
    // narrower chunks made 4B hybrid prefill 6x slower than per-token.
    int pb = prefill_chunk(8);
    for (int done = 0; done < n; ) {
        int nb = n - done; if (nb > pb) nb = pb;
        qw_forward_cpu_part_batch(&rt->mdl->m, rt->st, ids + done, nb,
                                  rt->pos + done, rt->hx, rt->il0);
        qw_forward_gpu_suffix_prefill_batch(&rt->mdl->m, rt->mdl->g, rt->gs, rt->hx,
                                            rt->pos + done, nb);
        done += nb;
    }
}

static const KlBackend g_be_cpu = {
    "cpu", cpu_feed, cpu_prefill, cpu_feed_embd
};
static const KlBackend g_be_cuda = {
    "cuda", gpu_feed, gpu_prefill, gpu_feed_embd
};
static int hybrid_feed_embd(Runtime *rt, int token, const float *embd,
                            const int mpos[3], int with_head) {
    (void)token;
    qw_forward_cpu_part_embd(&rt->mdl->m, rt->st, embd, mpos, rt->pos,
                             rt->hx, rt->il0);
    if (with_head)
        qw_forward_gpu_suffix_mrope(&rt->mdl->m, rt->mdl->g, rt->gs, rt->hx,
                                    rt->pos, mpos, rt->logits);
    else
        qw_forward_gpu_suffix_mrope_prefill(&rt->mdl->m, rt->mdl->g, rt->gs,
                                            rt->hx, rt->pos, mpos);
    return 0;
}

static const KlBackend g_be_hybrid = {
    "hybrid", hybrid_feed, hybrid_prefill, hybrid_feed_embd
};

static void split_feed(Runtime *rt, int token, int with_head) {
    if (gpu_split_step(rt->split, token, rt->pos, rt->logits, with_head) && with_head)
        rt_set_error("layer-split forward failed");
}

static void split_prefill(Runtime *rt, const int *ids, int n) {
    if (gpu_split_prefill(rt->split, ids, n, rt->pos))
        rt_set_error("layer-split prefill failed");
}

static int split_feed_embd(Runtime *rt, int token, const float *embd,
                           const int mpos[3], int with_head) {
    (void)token;
    if (gpu_split_step_embd(rt->split, embd, rt->pos, mpos, rt->logits, with_head)) {
        rt_set_error("layer-split embedding forward failed");
        return -1;
    }
    return 0;
}

static const KlBackend g_be_split = {
    "split", split_feed, split_prefill, split_feed_embd
};

const KlBackend *kl_backend_for(int has_gpu, int il0) {
    if (!has_gpu) return &g_be_cpu;
    return il0 > 0 ? &g_be_hybrid : &g_be_cuda;
}

const char *kl_backend_name(const KlBackend *b) {
    return b && b->name ? b->name : "none";
}

const char *rt_backend_name(const Runtime *rt) {
    return rt ? kl_backend_name(rt->be) : "none";
}

// Feed one image embedding at `pos`: same graph as rt_feed, but the token row
// is supplied and the rope positions are (t, h, w) instead of the text index.
// Every Qwen backend (CPU, GPU, hybrid, split) routes this through the
// session's feed_embd hook; Gemma 4 embeddings remain CPU-only.
static int rt_feed_embd_impl(Runtime *rt, int token, const float *embd,
                             const int mpos[3], int with_head) {
    if (!rt || !embd) return -1;
    if (spec_settle(rt)) return -1;
    if (token < 0 || token >= rt_m_vocab(rt->mdl)) return -1;
    if (rt->pos >= rt->n_ctx) return -1;
    if (rt_is_g4(rt)) {
        if (rt->gs || rt->be->feed_embd != cpu_feed_embd) {
            rt_set_error("Gemma 4 multimodal input needs the CPU backend");
            return -1;
        }
        if (gemma4_forward_embd(&rt->mdl->gm4, rt->st4, embd, rt->pos,
                                with_head ? rt->logits : NULL)) {
            rt_set_error("Gemma 4 embedding forward failed at position %d", rt->pos);
            return -1;
        }
    } else if (rt->be->feed_embd(rt, token, embd, mpos, with_head) != 0) {
        return -1;
    }
    rt->hist[rt->n_hist++] = token;
    rt->pos++;
    rt->spec_ready = with_head ? 1 : 0;
    return 0;
}

int rt_feed_embd(Runtime *rt, int token, const float *embd, const int mpos[3]) {
    return rt_feed_embd_impl(rt, token, embd, mpos, 1);
}

int rt_feed_prefill_embd(Runtime *rt, int token, const float *embd, const int mpos[3]) {
    return rt_feed_embd_impl(rt, token, embd, mpos, 0);
}

int rt_feed(Runtime *rt, int token) {
    if (!rt || token < 0 || token >= rt_m_vocab(rt->mdl)) return -1;
    if (rt->spec_n_pending > rt->spec_confirmed) {
        if (token == rt->spec_pending[rt->spec_confirmed]) {
            rt->spec_confirmed++;
            if (rt->spec_confirmed >= rt->spec_n_pending) {
                // Every accepted draft token is confirmed: the state/history
                // already ends after them and the logits hold the next step.
                spec_pending_discard(rt);
                rt->spec_ready = 1;
            }
            return 0;
        }
        // A token other than the committed draft continuation: roll the
        // unconfirmed suffix back so the caller's token applies to the right
        // position.
        if (spec_settle(rt)) return -1;
    }
    if (rt->pos >= rt->n_ctx) return -1;
    if (rt_is_g4(rt)) {
        if (gemma4_forward(&rt->mdl->gm4, rt->st4, token, rt->pos, rt->logits)) {
            rt_set_error("Gemma 4 forward failed at position %d", rt->pos);
            return -1;
        }
    } else {
        rt->be->feed(rt, token, 1);
    }
    rt->hist[rt->n_hist++] = token;
    rt->pos++;
    rt->spec_ready = 1;
    return 0;
}

int rt_feed_prefill(Runtime *rt, int token) {
    if (!rt || token < 0 || token >= rt_m_vocab(rt->mdl)) return -1;
    if (spec_settle(rt)) return -1;
    if (rt->pos >= rt->n_ctx) return -1;
    if (rt_is_g4(rt)) {
        if (gemma4_forward(&rt->mdl->gm4, rt->st4, token, rt->pos, NULL)) {
            rt_set_error("Gemma 4 forward failed at position %d", rt->pos);
            return -1;
        }
    } else {
        rt->be->feed(rt, token, 0);
    }
    rt->hist[rt->n_hist++] = token;
    rt->pos++;
    rt->spec_ready = 0;   // no LM-head logits for this token
    return 0;
}

int rt_prefill(Runtime *rt, const int *ids, int n) {
    if (!rt || !ids || n <= 0) return -1;
    if (spec_settle(rt)) return -1;
    const int vocab = rt_m_vocab(rt->mdl);
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= vocab) return -1;
    if (rt->pos + n > rt->n_ctx) return -1;
    if (rt_is_g4(rt)) {
        for (int i = 0; i + 1 < n; i++)
            if (rt_feed_prefill(rt, ids[i])) return -1;
        return rt_feed(rt, ids[n - 1]);
    }
    int m = n - 1;
    if (m > 0) {
        rt->spec_ready = 0;
        rt->be->prefill(rt, ids, m);
        for (int i = 0; i < m; i++) rt->hist[rt->n_hist++] = ids[i];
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
    const int E = rt_m_embd(rt->mdl);
    if (gw <= 0 || gw > nt || E != vision_text_dim(vis)) {
        free(emb); rt_set_error("image grid or embedding width mismatch");
        return -1;
    }
    int rc = 0;
    if (rt_feed_prefill(rt, tok_start)) rc = -1;
    const int p0 = rt->pos;
    for (int j = 0; j < nt && !rc; j++) {
        // Gemma 4 has no image-pad token: its image embeddings sit directly
        // between <|image> and <image|>, so record token 0 in the history.
        int hist_tok = rt_is_g4(rt) ? 0 : tok_pad;
        int mp[3] = { p0, p0 + j / gw, p0 + j % gw };
        if (rt_feed_prefill_embd(rt, hist_tok, emb + (size_t)j * E, mp)) rc = -1;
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
    const int g4 = rt_is_g4(rt);
    if (g4 != (vision_arch(vis) == VISION_ARCH_GEMMA4V)) {
        rt_set_error(g4 ? "Gemma 4 model needs a gemma4v vision projector"
                        : "Qwen3.5-VL model needs a qwen3vl_merger vision projector");
        return -1;
    }
    int vs, vp, ve;
    if (g4) {
        // Gemma 4: <|image> <image embeddings...> <image|>; there is no pad
        // token between the embeddings.
        vs = rt_special_id(rt, "<|image>");
        vp = 0;
        ve = rt_special_id(rt, "<image|>");
        if (vs < 0 || ve < 0) {
            rt_set_error("tokenizer has no <|image>/<image|> tokens; not a Gemma 4 VL vocabulary");
            return -1;
        }
    } else {
        vs = rt_special_id(rt, "<|vision_start|>");
        vp = rt_special_id(rt, "<|image_pad|>");
        ve = rt_special_id(rt, "<|vision_end|>");
        if (vs < 0 || vp < 0 || ve < 0) {
            rt_set_error("tokenizer has no <|vision_*|> tokens; not a VL vocabulary");
            return -1;
        }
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

// Feed one audio file: <|audio>, one embedding per encoder token in the
// text model's embedding space (sequential positions), then <audio|>.
static int rt_feed_audio_file(Runtime *rt, const AudioEngine *aud, const char *path,
                              int tok_start, int tok_end, int with_head) {
    float *samples = NULL;
    size_t ns = 0;
    int rate = 0;
    if (audio_wav_load(path, &samples, &ns, &rate)) {
        rt_set_error("cannot read audio %s: %s", path, audio_last_error());
        return -1;
    }
    if (rate != audio_sample_rate(aud)) {
        free(samples);
        rt_set_error("audio %s is %d Hz, need %d Hz", path, rate,
                     audio_sample_rate(aud));
        return -1;
    }
    float *emb = NULL;
    int nt = 0;
    if (audio_encode(aud, samples, ns, &emb, &nt)) {
        free(samples);
        rt_set_error("audio encode failed: %s", audio_last_error());
        return -1;
    }
    free(samples);
    const int E = rt_m_embd(rt->mdl);
    if (nt <= 0 || E != audio_text_dim(aud)) {
        free(emb);
        rt_set_error("audio embedding width mismatch (model %d, projector %d)",
                     E, audio_text_dim(aud));
        return -1;
    }
    int rc = 0;
    if (rt_feed_prefill(rt, tok_start)) rc = -1;
    for (int j = 0; j < nt && !rc; j++) {
        // Gemma 4 has no audio-pad token between the embeddings; record 0 in
        // the history and feed each row at its own sequential position.
        if (rt_feed_prefill_embd(rt, 0, emb + (size_t)j * E, NULL)) rc = -1;
    }
    free(emb);
    if (!rc) {
        if (with_head) rc = rt_feed(rt, tok_end) ? -1 : 0;
        else           rc = rt_feed_prefill(rt, tok_end) ? -1 : 0;
    }
    return rc;
}

int rt_feed_audio(Runtime *rt, const AudioEngine *aud, const char *text) {
    if (!rt || !aud || !text) return -1;
    if (rt->gs) {
        rt_set_error("audio input needs the CPU path (set KLLM_CPU=1)");
        return -1;
    }
    if (!rt_is_g4(rt) || audio_arch(aud) != AUDIO_ARCH_GEMMA4A) {
        rt_set_error("audio input currently supports Gemma 4 with a gemma4a projector");
        return -1;
    }
    const int as = rt_special_id(rt, "<|audio>");
    const int ae = rt_special_id(rt, "<audio|>");
    if (as < 0 || ae < 0) {
        rt_set_error("tokenizer has no <|audio>/<audio|> tokens; not an audio-capable Gemma 4 vocabulary");
        return -1;
    }
    char *buf = strdup(text);
    int *ids = malloc(sizeof(int) * (size_t)rt->n_ctx);
    if (!buf || !ids) {
        free(buf); free(ids);
        rt_set_error("out of memory");
        return -1;
    }
    int rc = 0;
    char *p = buf;
    while (rc == 0) {
        char *m = strstr(p, RT_AUD_OPEN);
        char *apath = NULL;
        if (m) {
            *m = 0;
            apath = m + strlen(RT_AUD_OPEN);
            char *c = strchr(apath, RT_AUD_CLOSE[0]);
            if (!c) { m = NULL; apath = NULL; }   // malformed: keep as text
            else *c = 0;
        }
        if (*p) {
            int n = rt_encode(rt, p, ids, rt->n_ctx);
            if (n <= 0 || rt_prefill(rt, ids, n)) { rc = -1; break; }
        }
        if (!m) break;
        // Audio followed by more text must not end on the LM head yet.
        char *after = apath + strlen(apath) + 1;
        int last = (*after == 0);
        if (rt_feed_audio_file(rt, aud, apath, as, ae, last)) { rc = -1; break; }
        if (last) break;
        p = after;
    }
    free(buf);
    free(ids);
    return rc;
}

const float *rt_logits(Runtime *rt) {
    if (!rt) return NULL;
    if (spec_settle(rt)) return NULL;
    return rt->logits;
}

// True when sp_sample() would be an exact plain argmax (no temperature, no
// penalties or biasing), i.e. the case rt_greedy()/speculation implements.
static int sample_is_greedy(const SampleParams *p) {
    if (!p || p->temp > 0.0f) return 0;
    if (p->n_bias > 0) return 0;
    if (p->repeat_penalty > 1.0f && p->repeat_last > 0) return 0;
    return 1;
}

int rt_sample(Runtime *rt, const SampleParams *p) {
    if (!rt || !p) return -1;
    if (sample_is_greedy(p)) return rt_greedy(rt);
    if (spec_settle(rt)) return -1;
    return sp_sample(rt->logits, rt_m_vocab(rt->mdl), rt->hist, rt->n_hist, p, &rt->rng);
}

int rt_sample_allow(Runtime *rt, const SampleParams *p, const unsigned char *allow) {
    if (!rt || !p) return -1;
    if (spec_settle(rt)) return -1;
    return sp_sample_allow(rt->logits, rt_m_vocab(rt->mdl), rt->hist, rt->n_hist,
                           p, &rt->rng, allow);
}

int rt_token_bytes(Runtime *rt, int id, const unsigned char **out) {
    if (!rt) return -1;
    return tok_token_bytes(rt->mdl->tok, id, out);
}

// Propose an n-gram draft after the current history and verify it in one
// batched forward. On acceptance the state/history are committed past the
// accepted draft prefix, the pre-verification snapshot is kept for a possible
// early stop, and the first draft token is returned (the rest wait in the
// pending queue). Returns -1 when speculation is off, has no proposal, the
// first proposed token is not the model's greedy choice, or verification
// failed (the caller then takes the ordinary argmax path).
static int spec_try(Runtime *rt) {
    if (!rt || !rt->spec_ix || !rt->spec_ready) return -1;
    if (rt->pos <= 0 || rt->pos + 1 >= rt->n_ctx ||
        rt->n_hist < rt->spec_ctx) return -1;
    spec_learn(rt);
    int maxk = rt->n_ctx - rt->pos - 1;   // leave room for the bonus token
    int k = rt->spec_k < maxk ? rt->spec_k : maxk;
    if (k > 64) k = 64;
    if (k < 1) return -1;
    int draft[64];
    int got = ngram_propose(rt->spec_ix, rt->hist + rt->n_hist - rt->spec_ctx,
                            k, draft);
    for (int i = 0; i < got; i++) {
        if (rt_is_eog(rt, draft[i])) { got = i; break; }
    }
    if (got <= 0) return -1;
    // Cheap pre-check: if the draft does not even start with the model's
    // current argmax, verification would accept nothing and needs no
    // snapshot or batched forward.
    int first = spec_argmax(rt->logits, rt_m_vocab(rt->mdl));
    if (draft[0] != first) return -1;
    RtSnap *snap = rt_snapshot(rt);
    if (!snap) return -1;
    int bonus = -1;
    int acc = rt_verify_draft_snap(rt, draft, got, &bonus, snap);
    rt->spec_steps++;
    rt->spec_drafted += (unsigned long long)got;
    if (acc < 0) {
        rt_snapshot_free(snap);
        rt->spec_disabled++;
        spec_disable(rt);
        return -1;
    }
    if (acc <= 0) { rt_snapshot_free(snap); return -1; }
    rt->spec_accepted += (unsigned long long)acc;
    rt->spec_snap = snap;
    memcpy(rt->spec_pending, draft, (size_t)acc * sizeof(int));
    rt->spec_n_pending = acc;
    rt->spec_confirmed = 0;
    return rt->spec_pending[0];
}

int rt_greedy(Runtime *rt) {
    if (!rt) return -1;
    if (rt->spec_n_pending > rt->spec_confirmed)
        return rt->spec_pending[rt->spec_confirmed];
    if (rt->spec_n_pending) spec_pending_discard(rt);
    if (rt->spec_ix && rt->spec_ready) {
        int tok = spec_try(rt);
        rt->spec_ready = 0;
        if (tok >= 0) return tok;
    }
    rt->spec_ready = 0;
    return spec_argmax(rt->logits, rt_m_vocab(rt->mdl));
}

// ---- speculative draft verification -------------------------------------
static int spec_argmax(const float *v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}

// Final norm + LM head for `k` hidden rows. Norms are computed on the host,
// rows go through batched head GEMV in blocks of up to 8 (the largest batch
// the shipped q4k/q5k/q6k SMEM kernels cover) so one weight pass over the
// vocabulary serves a block instead of one row at a time; logits are packed on
// the host as [k][V]. Device rows of the
// head are strided by padded K/M, so each row is placed/copied at its stride.
static int spec_logits_rows(Runtime *rt, const float *hx, int k, float *xn,
                            unsigned long long d_xn, unsigned long long d_lg,
                            float *logits) {
    const QwModel *m = &rt->mdl->m;
    const int E = m->hp.n_embd, V = m->hp.n_vocab;
    for (int r = 0; r < k; r++) {
        const float *x = hx + (size_t)r * E;
        float *o = xn + (size_t)r * E;
        double ss = 0;
        for (int i = 0; i < E; i++) ss += (double)x[i] * x[i];
        float inv = 1.0f / sqrtf((float)(ss / E) + m->hp.eps);
        for (int i = 0; i < E; i++)
            o[i] = x[i] * inv * (m->output_norm ? m->output_norm[i] : 1.0f);
    }
    QwGpu *G = rt->mdl->g;
    GpuTensor *head = G->has_output ? &G->out_head : &G->tok_embd;
    const int HK = head->K, HM = head->M;
    for (int done = 0; done < k; ) {
        int B = k - done;
        if (B > 8) B = 8;
        for (int b = 0; b < B; b++) {
            unsigned long long sp = d_xn + (unsigned long long)b * HK * 4;
            if (gpu_mem_h2d(sp, xn + (size_t)(done + b) * E, (size_t)E * 4))
                return -1;
            if (HK > E) {   // padded columns of the quantized matrix are zero
                static const float zero[512];
                for (int off = E; off < HK; off += 512) {
                    int n = HK - off < 512 ? HK - off : 512;
                    if (gpu_mem_h2d(sp + (unsigned long long)off * 4, zero,
                                    (size_t)n * 4)) return -1;
                }
            }
        }
        int rc = B == 1 ? gpu_gemv_dev(head, d_xn, d_lg)
                        : gpu_gemv_b_dev(head, d_xn, d_lg, B);
        if (rc) return -1;
        for (int b = 0; b < B; b++) {
            unsigned long long sp = d_lg + (unsigned long long)b * HM * 4;
            if (gpu_mem_d2h(logits + (size_t)(done + b) * V, sp,
                            (size_t)V * 4)) return -1;
        }
        done += B;
    }
    return 0;
}

static int rt_verify_draft_snap(Runtime *rt, const int *draft, int k,
                                int *bonus, RtSnap *snap) {
    if (!rt || !draft || k <= 0 || k > 64 || !bonus) return -1;
    if (rt->gs && rt->gs->paged) {
        rt_set_error("paged KV cache does not support draft verification");
        return -1;
    }
    const int V = rt_m_vocab(rt->mdl);
    for (int i = 0; i < k; i++)
        if (draft[i] < 0 || draft[i] >= V) {
            rt_set_error("draft token out of range");
            return -1;
        }
    if (rt->n_hist <= 0 || rt->pos <= 0 || !rt->logits) {
        rt_set_error("draft verification needs a non-empty history");
        return -1;
    }
    if (rt->pos + k > rt->n_ctx) {
        rt_set_error("draft does not fit in the context window");
        return -1;
    }
    int first = spec_argmax(rt->logits, V);
    if (draft[0] != first) {
        // Nothing was fed; the state is already at the right position.
        *bonus = first;
        return 0;
    }
    int own_snap = 0;
    if (!snap) {
        snap = rt_snapshot(rt);
        if (!snap) {
            rt_set_error("cannot snapshot state for draft verification");
            return -1;
        }
        own_snap = 1;
    }

    int accepted = 1, mismatch = 0, bonus_full = -1, rc = -1;
    int use_batch = !rt_is_g4(rt) && rt->gs && rt->mdl->g && !rt->split &&
                    rt->mdl->g->full_ready && rt->il0 == 0;
    if (use_batch) {
        const QwModel *m = &rt->mdl->m;
        const int E = m->hp.n_embd;
        QwGpu *G = rt->mdl->g;
        GpuTensor *head = G->has_output ? &G->out_head : &G->tok_embd;
        const int blk = k < 8 ? k : 8;
        float *hx = malloc((size_t)k * E * 4);
        float *xn = malloc((size_t)k * E * 4);
        float *lg = malloc((size_t)k * V * 4);
        unsigned long long d_xn = 0, d_lg = 0;
        if (!hx || !xn || !lg ||
            gpu_mem_alloc((size_t)blk * head->K * 4, &d_xn) ||
            gpu_mem_alloc((size_t)blk * head->M * 4, &d_lg)) {
            if (d_xn) gpu_mem_free(d_xn);
            free(hx); free(xn); free(lg);
            rt_set_error("out of memory for draft verification");
            goto done;
        }
        if (qw_forward_gpu_hidden_batch(&rt->mdl->m, rt->mdl->g, rt->gs,
                                        draft, k, rt->pos, hx)) {
            gpu_mem_free(d_xn); gpu_mem_free(d_lg);
            free(hx); free(xn); free(lg);
            rt_set_error("batched draft forward failed");
            rt_restore(rt, snap);
            goto done;
        }
        if (spec_logits_rows(rt, hx, k, xn, d_xn, d_lg, lg)) {
            gpu_mem_free(d_xn); gpu_mem_free(d_lg);
            free(hx); free(xn); free(lg);
            rt_set_error("draft logits failed");
            rt_restore(rt, snap);
            goto done;
        }
        for (int i = 0; i < k; i++) {
            const float *row = lg + (size_t)i * V;
            int pred = spec_argmax(row, V);
            if (i == k - 1) {
                bonus_full = pred;
                if (accepted == k)
                    memcpy(rt->logits, row, (size_t)V * 4);
            } else if (accepted == i + 1 && pred == draft[i + 1]) {
                accepted++;
            } else if (accepted == i + 1) {
                mismatch = 1;
                break;
            }
        }
        gpu_mem_free(d_xn); gpu_mem_free(d_lg);
        free(hx); free(xn); free(lg);
        if (accepted == k) {
            for (int i = 0; i < k; i++) rt->hist[rt->n_hist++] = draft[i];
            rt->pos += k;
            *bonus = bonus_full;
            rc = k;
            goto done;
        }
    } else {
        for (int i = 0; i < k; i++) {
            if (rt_feed(rt, draft[i])) {
                rt_set_error("draft feed failed");
                rt_restore(rt, snap);
                goto done;
            }
            int pred = spec_argmax(rt->logits, V);
            if (i == k - 1) bonus_full = pred;
            else if (pred == draft[i + 1]) accepted++;
            else { mismatch = 1; break; }
        }
        if (accepted == k) {
            *bonus = bonus_full;
            rc = k;
            goto done;
        }
        (void)mismatch;
    }

    // Partial acceptance: roll back the speculative tail and replay only the
    // accepted prefix (batched, head on the last token). This is exact even
    // for hybrid/recurrent state where the KV cache alone is not enough.
    if (rt_restore(rt, snap)) {
        rt_set_error("cannot restore state after draft mismatch");
        goto done;
    }
    if (rt_prefill(rt, draft, accepted)) {
        rt_set_error("cannot replay the accepted draft prefix");
        goto done;
    }
    *bonus = spec_argmax(rt->logits, V);
    rc = accepted;

done:
    if (own_snap) rt_snapshot_free(snap);
    return rc;
}

int rt_verify_draft(Runtime *rt, const int *draft, int k, int *bonus) {
    if (!rt) return -1;
    if (spec_settle(rt)) return -1;
    int rc = rt_verify_draft_snap(rt, draft, k, bonus, NULL);
    if (rc >= 0) rt->spec_ready = 0;  // bonus still has to be emitted and fed
    return rc;
}

void rt_spec_stats(const Runtime *rt, unsigned long long *steps,
                   unsigned long long *drafted,
                   unsigned long long *accepted) {
    if (steps) *steps = rt ? rt->spec_steps : 0;
    if (drafted) *drafted = rt ? rt->spec_drafted : 0;
    if (accepted) *accepted = rt ? rt->spec_accepted : 0;
}

int rt_spec_active(const Runtime *rt) { return rt && rt->spec_ix != NULL; }

int rt_embed(Runtime *rt, const int *ids, int n, float *out, int cap) {
    if (!rt || !ids || n <= 0 || !out) return -1;
    if (rt_is_g4(rt)) {
        rt_set_error("embeddings are not supported for this architecture");
        return -1;
    }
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
    if (rt->split) {
        ok = gpu_split_embed(rt->split, ids, n, 0, hx) == 0;
    } else if (rt->gs && rt->il0 == 0) {
        ok = qw_forward_gpu_hidden_batch(&rt->mdl->m, rt->mdl->g, rt->gs, ids, n, 0, hx) == 0;
    } else if (rt->gs) {
        // Prefix on CPU in small chunks, suffix on GPU; the same buffer holds
        // the prefix output, then the suffix overwrites it chunk by chunk.
        for (int i = 0; i < n; i += 4) {
            int nb = n - i < 4 ? n - i : 4;
            qw_forward_cpu_part_batch(&rt->mdl->m, rt->st, ids + i, nb, i,
                                      hx + (size_t)i * E, rt->il0);
        }
        ok = qw_forward_gpu_suffix_hidden_batch(&rt->mdl->m, rt->mdl->g, rt->gs, hx, 0, n, hx) == 0;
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

// Text-only Gemma 4 turn template: <bos>, an optional system turn, one
// <|turn>role\n...<turn|>\n block per message, then the model generation
// prompt. Tool declarations and the reasoning channel are a later step (T4.6);
// this covers plain conversation so the model is usable end to end.
static int g4_cat(char *out, size_t cap, size_t *at, const char *s) {
    size_t n = strlen(s);
    if (*at + n + 1 > cap) return -1;
    memcpy(out + *at, s, n);
    *at += n;
    out[*at] = 0;
    return 0;
}
static int g4_catf(char *out, size_t cap, size_t *at, const char *fmt, const char *a) {
    int n = snprintf(out + *at, cap - *at, fmt, a);
    if (n < 0 || (size_t)n >= cap - *at) return -1;
    *at += (size_t)n;
    return 0;
}
static int gemma4_chat_prompt(const ChatMsg *msgs, int n,
                              char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    size_t at = 0;
    out[0] = 0;
    if (g4_cat(out, cap, &at, "<bos>")) return -1;
    int first = 0;
    if (n > 0 && msgs[0].role &&
        (!strcmp(msgs[0].role, "system") || !strcmp(msgs[0].role, "developer"))) {
        if (g4_cat(out, cap, &at, "<|turn>system\n")) return -1;
        if (msgs[0].content && g4_cat(out, cap, &at, msgs[0].content)) return -1;
        if (g4_cat(out, cap, &at, "<turn|>\n")) return -1;
        first = 1;
    }
    for (int i = first; i < n; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        if (!strcmp(role, "assistant")) role = "model";
        if (!strcmp(role, "tool")) continue;   // tool results are T4.6
        if (g4_catf(out, cap, &at, "<|turn>%s\n", role)) return -1;
        if (msgs[i].content && g4_cat(out, cap, &at, msgs[i].content)) return -1;
        if (g4_cat(out, cap, &at, "<turn|>\n")) return -1;
    }
    if (g4_cat(out, cap, &at, "<|turn>model\n")) return -1;
    return (int)at;
}

// Chat rendering lives in chat.c: tools and tool results follow the model's
// own Qwen ChatML dialect. The CLI keeps the no-tools form.
int rt_chat_prompt(Runtime *rt, const ChatMsg *msgs, int n,
                   char *out, size_t cap, int think) {
    (void)think;
    if (rt_is_g4(rt))
        return gemma4_chat_prompt(msgs, n, out, cap);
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

