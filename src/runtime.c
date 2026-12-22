// runtime.c — glue: GGUF + tokenizer + weights + KV/recurrent state.
#include "runtime.h"
#include "kl_backend.h"
#include "kl_math.h"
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
#include "runtime_internal.h"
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
    int  (*prefill_embd)(Runtime *rt, const float *embd, const int *mpos,
                         int n);
};

// Last load/session failure, for callers that do not read stderr (libkepler).
static char g_rt_error[256];
const char *rt_set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_rt_error, sizeof g_rt_error, fmt, ap);
    va_end(ap);
    return g_rt_error;
}
const char *rt_last_error(void) { return g_rt_error; }

// Position that excludes unconfirmed speculative tokens (what rt_pos and the
// public history view report while a draft batch is being consumed).
static int rt_eff_pos(const Runtime *rt) {
    int pos = rt ? rt->pos : 0;
    if (rt && rt->spec_n_pending > rt->spec_confirmed)
        pos -= rt->spec_n_pending - rt->spec_confirmed;
    return pos;
}

static const KlBackend g_be_split;


static void rt_clamp_ctx(RtModel *r, int ctx_train) {
    if (ctx_train > 0 && r->n_ctx > ctx_train) {
        fprintf(stderr, "runtime: requested ctx %d > model context_length %d; clamping\n",
                r->n_ctx, ctx_train);
        r->n_ctx = ctx_train;
    }
}

static RtModel *rt_load_done(RtModel *r, const char *path, int il0, double t0) {
    r->path = strdup(path);
    r->il0 = il0;
    rt_slot_register(r, t0);
    return r;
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
        rt_plan_cfg_kv(&kc);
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
        rt_clamp_ctx(r, r->gm4.hp.ctx_train);
        return rt_load_done(r, path, 0, t_load0);
    }

    if (qw_load(&r->m, path)) {
        rt_set_error("%s: unsupported or corrupt GGUF (details above)", path);
        tok_free(r->tok); free(r); return NULL;
    }
    rt_clamp_ctx(r, r->m.hp.ctx_train);

    int n_layer = r->m.hp.n_layer;
    int want = -1;
    {
        const char *ge = getenv("KLLM_GPU_LAYERS");
        if (ge && *ge) want = atoi(ge);
        if (want > n_layer) want = n_layer;
    }
    HostPlanChoice hp;
    host_plan_from_env(r->arch == RT_ARCH_QWEN, n_layer, &hp);
    int il0 = 0;
    if (hp.kind != HOST_PLAN_CPU) {
      const char *dev_env = getenv("KLLM_DEVICES");
      if (hp.kind == HOST_PLAN_SPLIT) {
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
            // layer by layer from the model's host weights into two VRAM slots.
            if (hp.kind == HOST_PLAN_STREAM) {
                const char *se = getenv("KLLM_STREAM");
                int resident = hp.layers;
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
                            se ? se : "", gpu_last_error());
                }
            }
            if (!r->g) {
                int gl = want < 0 ? n_layer : want;      // layers wanted on the GPU
                il0 = n_layer - gl;
                r->g = rt_gpu_new_layers(&r->m, r->n_ctx, il0);
                if (!r->g) il0 = 0;
            }
            if (gin && !r->g && want < 0 && hp.kind == HOST_PLAN_AUTO &&
                hp.auto_stream) {
                // The model does not fit fully. When most layers fit, keep
                // every layer on the GPU and stream the small overflow from
                // its existing host weights; if too little fits, the PCIe
                // traffic loses to CPU FFNs, so the planner rejects it.
                int resident = 0;
                unsigned long long host_need = 0;
                r->g = rt_try_auto_stream(r, path, dev_free, dev_total,
                                          &resident, &host_need);
                if (r->g) {
                    il0 = 0;
                    r->streamed = 1;
                    r->stream_from = resident;
                    fprintf(stderr, "runtime: auto host-RAM streaming: %d layers resident "
                                    "on GPU, %d streamed from host weights (slot %.1f MB, "
                                    "%.1f GB reused; KLLM_NO_STREAM=1 disables)\n",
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
            int core_ok = ffn_gpu && rt_pick_core_plan(r, path, r->n_ctx, ffn_gpu, &core_cpu,
                                                dev_free, dev_total);
            int il0s = -1;
            int suffix_ok = rt_pick_il0(r, path, r->n_ctx, &il0s, dev_free, dev_total) == 0;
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
            rt_plan_cfg_kv(&kc);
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
            if (rt_pick_il0(r, path, r->n_ctx, &il0, dev_free, dev_total) == 0) {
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
    return rt_load_done(r, path, il0, t_load0);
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
    rt_spec_disable(rt);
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
int rt_model_stream_from(const RtModel *m) {
    return m && m->streamed ? m->stream_from : -1;
}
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
    rt_spec_discard(rt);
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

// Batched embedding prefill: image pads carry per-token (t,h,w) mrope
// positions, so feeding them through the one-row hooks paid the full
// projection pass per patch. Each backend feeds a chunk in one go; runtimes
// without a batch hook (layer split, Gemma 4) keep the per-row fallback.
static int cpu_prefill_embd(Runtime *rt, const float *embd, const int *mpos,
                            int n) {
    const int E = rt_m_embd(rt->mdl);
    for (int done = 0; done < n; ) {
        int nb = n - done; if (nb > QF_PREFILL_CHUNK) nb = QF_PREFILL_CHUNK;
        qw_forward_cpu_part_batch_embd(&rt->mdl->m, rt->st,
                                       embd + (size_t)done * E,
                                       mpos ? mpos + (size_t)done * 3 : NULL,
                                       nb, rt->pos + done, rt->hx,
                                       rt->mdl->m.hp.n_layer);
        done += nb;
    }
    return 0;
}

static int gpu_prefill_embd(Runtime *rt, const float *embd, const int *mpos,
                            int n) {
    qw_forward_gpu_embd_prefill_batch(&rt->mdl->m, rt->mdl->g, rt->gs, embd,
                                      mpos, rt->pos, n);
    return 0;
}

static const KlBackend g_be_cpu = {
    "cpu", cpu_feed, cpu_prefill, cpu_feed_embd, cpu_prefill_embd
};
static const KlBackend g_be_cuda = {
    "cuda", gpu_feed, gpu_prefill, gpu_feed_embd, gpu_prefill_embd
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

static int hybrid_prefill_embd(Runtime *rt, const float *embd, const int *mpos,
                               int n) {
    const int E = rt_m_embd(rt->mdl);
    int pb = prefill_chunk(8);
    for (int done = 0; done < n; ) {
        int nb = n - done; if (nb > pb) nb = pb;
        const int *mp = mpos ? mpos + (size_t)done * 3 : NULL;
        qw_forward_cpu_part_batch_embd(&rt->mdl->m, rt->st,
                                       embd + (size_t)done * E, mp, nb,
                                       rt->pos + done, rt->hx, rt->il0);
        qw_forward_gpu_suffix_mrope_prefill_batch(&rt->mdl->m, rt->mdl->g,
                                                  rt->gs, rt->hx, mp,
                                                  rt->pos + done, nb);
        done += nb;
    }
    return 0;
}

static const KlBackend g_be_hybrid = {
    "hybrid", hybrid_feed, hybrid_prefill, hybrid_feed_embd, hybrid_prefill_embd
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
    "split", split_feed, split_prefill, split_feed_embd, NULL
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
    if (rt_spec_settle(rt)) return -1;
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

// Prefill n supplied embedding rows (image pads) in one batched call with
// their per-token (t,h,w) mrope positions; hist records `token` for each.
int rt_feed_prefill_embd_batch(Runtime *rt, int token, const float *embd,
                               const int *mpos, int n) {
    if (!rt || !embd || n <= 0) return -1;
    if (rt_spec_settle(rt)) return -1;
    if (token < 0 || token >= rt_m_vocab(rt->mdl)) return -1;
    if (rt->pos < 0 || rt->pos + n > rt->n_ctx) return -1;
    const int E = rt_m_embd(rt->mdl);
    if (rt_is_g4(rt) || !rt->be->prefill_embd) {
        for (int j = 0; j < n; j++)
            if (rt_feed_prefill_embd(rt, token, embd + (size_t)j * E,
                                     mpos ? mpos + (size_t)j * 3 : NULL))
                return -1;
        return 0;
    }
    if (rt->be->prefill_embd(rt, embd, mpos, n)) return -1;
    for (int j = 0; j < n; j++) rt->hist[rt->n_hist++] = token;
    rt->pos += n;
    rt->spec_ready = 0;
    return 0;
}

int rt_feed(Runtime *rt, int token) {
    if (!rt || token < 0 || token >= rt_m_vocab(rt->mdl)) return -1;
    if (rt->spec_n_pending > rt->spec_confirmed) {
        if (token == rt->spec_pending[rt->spec_confirmed]) {
            rt->spec_confirmed++;
            if (rt->spec_confirmed >= rt->spec_n_pending) {
                // Every accepted draft token is confirmed: the state/history
                // already ends after them and the logits hold the next step.
                rt_spec_pending_discard(rt);
                rt->spec_ready = 1;
            }
            return 0;
        }
        // A token other than the committed draft continuation: roll the
        // unconfirmed suffix back so the caller's token applies to the right
        // position.
        if (rt_spec_settle(rt)) return -1;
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
    if (rt_spec_settle(rt)) return -1;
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
    if (rt_spec_settle(rt)) return -1;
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

const float *rt_logits(Runtime *rt) {
    if (!rt) return NULL;
    if (rt_spec_settle(rt)) return NULL;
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
    if (rt_spec_settle(rt)) return -1;
    return sp_sample(rt->logits, rt_m_vocab(rt->mdl), rt->hist, rt->n_hist, p, &rt->rng);
}

int rt_sample_allow(Runtime *rt, const SampleParams *p, const unsigned char *allow) {
    if (!rt || !p) return -1;
    if (rt_spec_settle(rt)) return -1;
    return sp_sample_allow(rt->logits, rt_m_vocab(rt->mdl), rt->hist, rt->n_hist,
                           p, &rt->rng, allow);
}

int rt_token_bytes(Runtime *rt, int id, const unsigned char **out) {
    if (!rt) return -1;
    return tok_token_bytes(rt->mdl->tok, id, out);
}

int rt_greedy(Runtime *rt) {
    if (!rt) return -1;
    if (rt->spec_n_pending > rt->spec_confirmed)
        return rt->spec_pending[rt->spec_confirmed];
    if (rt->spec_n_pending) rt_spec_pending_discard(rt);
    if (rt->spec_ix && rt->spec_ready) {
        int tok = rt_spec_try(rt);
        rt->spec_ready = 0;
        if (tok >= 0) return tok;
    }
    rt->spec_ready = 0;
    return rt_spec_argmax(rt->logits, rt_m_vocab(rt->mdl));
}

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
        float *x = hx + (size_t)t * E;
        kl_rmsnorm_row(x, rt->mdl->m.output_norm, E, eps, x);
        for (int i = 0; i < E; i++) acc[i] += x[i];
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
// prompt. Tool declarations and the reasoning channel are not part of this
// fallback template; it covers plain conversation end to end.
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
        if (!strcmp(role, "tool")) continue;   // tool results not rendered here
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

