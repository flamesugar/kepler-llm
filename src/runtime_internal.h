// runtime_internal.h — private Runtime/RtModel/RtSnap state shared by the
// runtime translation units. Not part of the public libkepler API.
#ifndef KLLM_RUNTIME_INTERNAL_H
#define KLLM_RUNTIME_INTERNAL_H
#include "runtime.h"
#include "kl_backend.h"
#include "model.h"
#include "gemma4.h"
#include "forward.h"
#include "gpu_model.h"
#include "gpu_split.h"
#include "ngram.h"
#include "tokenizer.h"
#include "slots.h"
#include "config.h"
#include <stdint.h>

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

const char *rt_set_error(const char *fmt, ...);

// GPU planning and weight upload (runtime_gpu.c).
void rt_plan_cfg_kv(KeplerConfig *kc);
int  rt_pick_il0(RtModel *r, const char *path, int ctx, int *out,
                 unsigned long long free_b, unsigned long long total_b);
int  rt_pick_core_plan(RtModel *r, const char *path, int ctx, unsigned char *ffn_gpu,
                       unsigned long long *cpu_bytes,
                       unsigned long long free_b, unsigned long long total_b);
void rt_slot_register(RtModel *r, double t0);
QwGpu *rt_gpu_new_layers(QwModel *m, int max_t, int il0);
QwGpu *rt_gpu_new_core(QwModel *m, int max_t, const unsigned char *ffn_gpu);
QwGpu *rt_gpu_new_stream(QwModel *m, int max_t, int resident_layers);
QwGpu *rt_try_auto_stream(RtModel *r, const char *path,
                          unsigned long long dev_free, unsigned long long dev_total,
                          int *resident_out, unsigned long long *host_out);
int  rt_gpu_new_split(RtModel *r, const char *dev_env);


// Architecture-neutral accessors. Gemma 4 keeps its hparams in Gm4Model and
// has no GPU path yet; the Qwen3.5 fields stay untouched.
static inline int rt_m_vocab(const RtModel *m) {
    return m->arch == RT_ARCH_GEMMA4 ? m->gm4.hp.n_vocab : m->m.hp.n_vocab;
}
static inline int rt_m_embd(const RtModel *m) {
    return m->arch == RT_ARCH_GEMMA4 ? m->gm4.hp.n_embd : m->m.hp.n_embd;
}
static inline int rt_m_layer(const RtModel *m) {
    return m->arch == RT_ARCH_GEMMA4 ? m->gm4.hp.n_layer : m->m.hp.n_layer;
}
static inline int rt_is_g4(const Runtime *rt) {
    return rt && rt->mdl && rt->mdl->arch == RT_ARCH_GEMMA4;
}

// Speculative decoding (runtime_spec.c); snapshots and feeds use these.
void rt_spec_discard(Runtime *rt);
int  rt_spec_settle(Runtime *rt);
void rt_spec_pending_discard(Runtime *rt);
void rt_spec_disable(Runtime *rt);
int  rt_spec_try(Runtime *rt);
int  rt_spec_argmax(const float *v, int n);

#endif // KLLM_RUNTIME_INTERNAL_H
