// gpu_split.c — sequential stage handoff for layer-split models.
//
// Each stage is a full QwGpu/QwGpuState pair on its own device slot. The only
// data that crosses a stage boundary is the hidden state block (float32,
// n_embd per row). Buffers are reused across calls; chunk size matches the
// batched prefill scratch so a stage never needs more rows than it allocates.
#include "gpu_split.h"
#include "forward.h"
#include "gpu.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPLIT_CHUNK 256
static int split_chunk(void) {
    static int c = -1;
    if (c < 0) {
        const char *v = getenv("KLLM_SPLIT_CHUNK");
        int n = v ? atoi(v) : 0;
        c = (n >= 16 && n <= SPLIT_CHUNK) ? n : 64;
    }
    return c;
}

struct GpuSplit {
    const QwModel *m;
    int n_stages;
    int n_embd;
    QwGpu *g[GPU_MAX_SLOTS];
    QwGpuState *s[GPU_MAX_SLOTS];
    float *hbuf[2];
    size_t hcap;          // rows each hbuf holds
};

GpuSplit *gpu_split_new(const QwModel *m, int n_stages, QwGpu **stages,
                        QwGpuState **states) {
    if (!m || n_stages < 2 || n_stages > GPU_MAX_SLOTS || !stages || !states)
        return NULL;
    GpuSplit *sp = calloc(1, sizeof *sp);
    if (!sp) return NULL;
    sp->m = m;
    sp->n_stages = n_stages;
    sp->n_embd = m->hp.n_embd;
    for (int i = 0; i < n_stages; i++) {
        if (!stages[i] || !states[i]) { gpu_split_free(sp); return NULL; }
        sp->g[i] = stages[i];
        sp->s[i] = states[i];
    }
    sp->hcap = SPLIT_CHUNK;
    size_t bytes = sp->hcap * (size_t)sp->n_embd * sizeof(float);
    sp->hbuf[0] = malloc(bytes);
    sp->hbuf[1] = malloc(bytes);
    if (!sp->hbuf[0] || !sp->hbuf[1]) { gpu_split_free(sp); return NULL; }
    return sp;
}

void gpu_split_free(GpuSplit *sp) {
    if (!sp) return;
    free(sp->hbuf[0]);
    free(sp->hbuf[1]);
    free(sp);
}

static int copy_hidden(QwGpu *g, QwGpuState *s, float *out, int rows, int E) {
    if (qw_gpu_select(g)) return -1;
    return gpu_mem_d2h(out, s->d_x, (size_t)rows * (size_t)E * 4);
}

int gpu_split_step(GpuSplit *sp, int token, int pos, float *logits, int with_head) {
    if (!sp || sp->n_stages < 2) return -1;
    const int E = sp->n_embd;
    float *cur = sp->hbuf[0], *nxt = sp->hbuf[1];

    // First stage: token -> hidden state in d_x.
    if (qw_gpu_select(sp->g[0])) return -1;
    qw_forward_gpu_prefill((QwModel *)sp->m, NULL, sp->g[0], sp->s[0], token, pos);
    if (copy_hidden(sp->g[0], sp->s[0], cur, 1, E)) return -1;

    for (int i = 1; i < sp->n_stages; i++) {
        int last = i == sp->n_stages - 1;
        if (last) {
            if (with_head)
                qw_forward_gpu_suffix((QwModel *)sp->m, sp->g[i], sp->s[i],
                                      cur, pos, logits);
            else
                qw_forward_gpu_suffix_prefill((QwModel *)sp->m, sp->g[i],
                                              sp->s[i], cur, pos);
        } else {
            qw_forward_gpu_suffix_prefill((QwModel *)sp->m, sp->g[i],
                                          sp->s[i], cur, pos);
            if (copy_hidden(sp->g[i], sp->s[i], nxt, 1, E)) return -1;
            float *t = cur; cur = nxt; nxt = t;
        }
    }
    return 0;
}

int gpu_split_step_embd(GpuSplit *sp, const float *embd, int pos,
                        const int mpos[3], float *logits, int with_head) {
    if (!sp || sp->n_stages < 2 || !embd) return -1;
    const int E = sp->n_embd;
    float *cur = sp->hbuf[0], *nxt = sp->hbuf[1];

    if (qw_gpu_select(sp->g[0])) return -1;
    qw_forward_gpu_embd_prefill((QwModel *)sp->m, sp->g[0], sp->s[0],
                                embd, pos, mpos);
    if (copy_hidden(sp->g[0], sp->s[0], cur, 1, E)) return -1;

    for (int i = 1; i < sp->n_stages; i++) {
        int last = i == sp->n_stages - 1;
        if (last) {
            if (with_head)
                qw_forward_gpu_suffix_mrope((QwModel *)sp->m, sp->g[i], sp->s[i],
                                            cur, pos, mpos, logits);
            else
                qw_forward_gpu_suffix_mrope_prefill((QwModel *)sp->m, sp->g[i],
                                                    sp->s[i], cur, pos, mpos);
        } else {
            qw_forward_gpu_suffix_mrope_prefill((QwModel *)sp->m, sp->g[i],
                                                sp->s[i], cur, pos, mpos);
            if (copy_hidden(sp->g[i], sp->s[i], nxt, 1, E)) return -1;
            float *t = cur; cur = nxt; nxt = t;
        }
    }
    return 0;
}

// ---- pipelined prefill ----------------------------------------------------
// Adapted from flamesugar's dual-GPU layer-split prefill (PR #7): stage 0
// produces hidden-state chunks while the remaining stages consume them in
// worker threads, exchanging chunks through two pinned host ring slots per
// boundary. Generalised here to any number of stages and reworked onto the
// per-slot QwGpu/QwGpuState split (each worker binds its stage's context).
//
// KLLM_NOPIPE=1 disables the worker pipeline and keeps the sequential batched
// path (useful for A/B timing and as a fallback).
typedef struct {
    float *buf[2];
    int pinned[2];
    int ready[2];       // 1 = producer filled this slot, 0 = free to write
    int count[2];       // rows in the chunk
    int cpos[2];        // starting position of the chunk
} PipeRing;

typedef struct {
    const QwModel *m;
    GpuSplit *sp;
    int n, pos0;
    int err;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    PipeRing ring[GPU_MAX_SLOTS];   // ring[i] carries stage i -> stage i+1
} SplitPipe;

typedef struct {
    SplitPipe *P;
    int stage;
} PipeWorkerArg;

static void pipe_fail(SplitPipe *P) {
    pthread_mutex_lock(&P->mu);
    P->err = 1;
    pthread_cond_broadcast(&P->cv);
    pthread_mutex_unlock(&P->mu);
}

static void *pipe_worker(void *arg) {
    PipeWorkerArg *a = arg;
    SplitPipe *P = a->P;
    GpuSplit *sp = P->sp;
    int st = a->stage;
    if (qw_gpu_select(sp->g[st])) { pipe_fail(P); return NULL; }
    int ch = split_chunk();
    int nchunks = (P->n + ch - 1) / ch;
    int last = st == sp->n_stages - 1;
    for (int c = 0; c < nchunks; c++) {
        int s = c & 1;
        PipeRing *in = &P->ring[st - 1];
        int nb, p0;
        pthread_mutex_lock(&P->mu);
        while (!P->err && !in->ready[s])
            pthread_cond_wait(&P->cv, &P->mu);
        if (P->err) { pthread_mutex_unlock(&P->mu); break; }
        nb = in->count[s];
        p0 = in->cpos[s];
        pthread_mutex_unlock(&P->mu);

        if (last) {
            qw_forward_gpu_suffix_prefill_batch((QwModel *)P->m, sp->g[st],
                                                sp->s[st], in->buf[s], p0, nb);
            // The batch suffix uploads rows asynchronously from the ring
            // buffer; finish those copies before telling the producer this
            // slot is free to overwrite.
            gpu_stream_sync();
        } else {
            PipeRing *out = &P->ring[st];
            pthread_mutex_lock(&P->mu);
            while (!P->err && out->ready[s])
                pthread_cond_wait(&P->cv, &P->mu);
            if (P->err) { pthread_mutex_unlock(&P->mu); break; }
            pthread_mutex_unlock(&P->mu);
            if (qw_forward_gpu_suffix_hidden_batch((QwModel *)P->m, sp->g[st],
                                                   sp->s[st], in->buf[s], p0, nb,
                                                   out->buf[s])) {
                pipe_fail(P);
                break;
            }
        }
        pthread_mutex_lock(&P->mu);
        in->ready[s] = 0;
        if (!last) {
            PipeRing *out = &P->ring[st];
            out->count[s] = nb;
            out->cpos[s] = p0;
            out->ready[s] = 1;
        }
        pthread_cond_broadcast(&P->cv);
        pthread_mutex_unlock(&P->mu);
    }
    gpu_stream_sync();
    return NULL;
}

static int gpu_split_prefill_pipe(GpuSplit *sp, const int *tokens, int n, int pos0) {
    const QwModel *m = sp->m;
    const int E = sp->n_embd;
    const int ns = sp->n_stages;
    SplitPipe P;
    memset(&P, 0, sizeof P);
    P.m = m; P.sp = sp; P.n = n; P.pos0 = pos0;
    pthread_mutex_init(&P.mu, NULL);
    pthread_cond_init(&P.cv, NULL);

    // Pinned host rings make the stage-to-stage DMA cheap; fall back to plain
    // heap buffers when page-locked allocation is unavailable.
    size_t slot_bytes = (size_t)split_chunk() * (size_t)E * sizeof(float);
    if (qw_gpu_select(sp->g[0])) { P.err = 1; goto fail; }
    for (int i = 0; i < ns - 1; i++) {
        for (int s = 0; s < 2; s++) {
            P.ring[i].buf[s] = NULL;
            P.ring[i].pinned[s] = 0;
            if (gpu_host_alloc(slot_bytes, (void **)&P.ring[i].buf[s]) == 0) {
                P.ring[i].pinned[s] = 1;
            } else {
                P.ring[i].buf[s] = malloc(slot_bytes);
                if (!P.ring[i].buf[s]) {
                    fprintf(stderr, "runtime: split pipeline out of host memory\n");
                    P.err = 1;
                    goto fail;
                }
            }
        }
    }

    pthread_t th[GPU_MAX_SLOTS];
    PipeWorkerArg args[GPU_MAX_SLOTS];
    int created[GPU_MAX_SLOTS] = {0};
    for (int st = 1; st < ns; st++) {
        args[st].P = &P;
        args[st].stage = st;
        if (pthread_create(&th[st], NULL, pipe_worker, &args[st])) {
            pipe_fail(&P);
            break;
        }
        created[st] = 1;
    }
    if (P.err) {
        for (int st = 1; st < ns; st++) if (created[st]) pthread_join(th[st], NULL);
        goto fail;
    }

    // Stage 0 runs on the caller's thread; each chunk goes straight into the
    // next boundary ring.
    int done = 0, chunk = 0;
    while (done < n) {
        int nb = n - done;
        if (nb > split_chunk()) nb = split_chunk();
        int s = chunk & 1;
        PipeRing *out = &P.ring[0];
        pthread_mutex_lock(&P.mu);
        while (!P.err && out->ready[s])
            pthread_cond_wait(&P.cv, &P.mu);
        if (P.err) { pthread_mutex_unlock(&P.mu); break; }
        pthread_mutex_unlock(&P.mu);

        if (qw_forward_gpu_hidden_batch((QwModel *)m, sp->g[0], sp->s[0],
                                        tokens + done, nb, pos0 + done,
                                        out->buf[s])) {
            pipe_fail(&P);
            break;
        }
        pthread_mutex_lock(&P.mu);
        out->count[s] = nb;
        out->cpos[s] = pos0 + done;
        out->ready[s] = 1;
        pthread_cond_broadcast(&P.cv);
        pthread_mutex_unlock(&P.mu);
        done += nb;
        chunk++;
    }
    if (done < n && !P.err) pipe_fail(&P);
    for (int st = 1; st < ns; st++) if (created[st]) pthread_join(th[st], NULL);
    if (qw_gpu_select(sp->g[0])) P.err = 1;

fail:
    for (int i = 0; i < ns - 1; i++) {
        for (int s = 0; s < 2; s++) {
            if (!P.ring[i].buf[s]) continue;
            if (P.ring[i].pinned[s]) gpu_host_free(P.ring[i].buf[s]);
            else free(P.ring[i].buf[s]);
        }
    }
    pthread_mutex_destroy(&P.mu);
    pthread_cond_destroy(&P.cv);
    return P.err ? -1 : 0;
}

static int gpu_split_prefill_seq(GpuSplit *sp, const int *tokens, int n, int pos0) {
    const QwModel *m = sp->m;
    for (int done = 0; done < n; ) {
        int nb = n - done; if (nb > split_chunk()) nb = split_chunk();
        float *cur = sp->hbuf[0], *nxt = sp->hbuf[1];
        if (qw_forward_gpu_hidden_batch((QwModel *)m, sp->g[0], sp->s[0],
                                        tokens + done, nb, pos0 + done, cur))
            return -1;
        for (int i = 1; i < sp->n_stages; i++) {
            int last = i == sp->n_stages - 1;
            if (last) {
                qw_forward_gpu_suffix_prefill_batch((QwModel *)m, sp->g[i],
                                                    sp->s[i], cur,
                                                    pos0 + done, nb);
                // Last stage reads `cur` asynchronously; sync before the next
                // chunk lets stage 0 reuse the handoff buffer.
                gpu_stream_sync();
            } else {
                if (qw_forward_gpu_suffix_hidden_batch((QwModel *)m, sp->g[i],
                                                       sp->s[i], cur,
                                                       pos0 + done, nb, nxt))
                    return -1;
                float *t = cur; cur = nxt; nxt = t;
            }
        }
        done += nb;
    }
    return 0;
}

int gpu_split_prefill(GpuSplit *sp, const int *tokens, int n, int pos0) {
    if (!sp || !tokens || n <= 0) return -1;
    const char *np = getenv("KLLM_NOPIPE");
    // Pipeline workers run the batched suffix path; a stage that would fall
    // back to per-token steps (or a debug KLLM_PREFILL_NOBATCH run) keeps the
    // sequential handoff so nothing silently changes the arithmetic.
    int pipe_ok = sp->n_stages > 1 && n > split_chunk() &&
                  !(np && *np && atoi(np)) &&
                  !getenv("KLLM_PREFILL_NOBATCH");
    for (int i = 0; i < sp->n_stages && pipe_ok; i++)
        if (!sp->g[i]->full_ready || !sp->g[i]->ffn_all) pipe_ok = 0;
    if (pipe_ok) {
        if (getenv("KLLM_DBG_PIPE"))
            fprintf(stderr, "[split] pipelined prefill: %d tokens across %d stages\n",
                    n, sp->n_stages);
        int rc = gpu_split_prefill_pipe(sp, tokens, n, pos0);
        if (rc == 0) return 0;
        // A worker/pipeline failure should not poison the session state, but
        // the sequential fallback would run after partial KV updates, so
        // report the error instead of silently continuing.
        return -1;
    }
    return gpu_split_prefill_seq(sp, tokens, n, pos0);
}

int gpu_split_embed(GpuSplit *sp, const int *tokens, int n, int pos0, float *out) {
    if (!sp || !tokens || !out || n <= 0) return -1;
    const int E = sp->n_embd;
    const QwModel *m = sp->m;
    for (int done = 0; done < n; ) {
        int nb = n - done; if (nb > split_chunk()) nb = split_chunk();
        float *cur = sp->hbuf[0], *nxt = sp->hbuf[1];
        if (qw_forward_gpu_hidden_batch((QwModel *)m, sp->g[0], sp->s[0],
                                        tokens + done, nb, pos0 + done, cur))
            return -1;
        for (int i = 1; i < sp->n_stages; i++) {
            int last = i == sp->n_stages - 1;
            if (last) {
                if (qw_forward_gpu_suffix_hidden_batch((QwModel *)m, sp->g[i],
                                                       sp->s[i], cur,
                                                       pos0 + done, nb,
                                                       out + (size_t)done * E))
                    return -1;
            } else {
                if (qw_forward_gpu_suffix_hidden_batch((QwModel *)m, sp->g[i],
                                                       sp->s[i], cur,
                                                       pos0 + done, nb, nxt))
                    return -1;
                float *t = cur; cur = nxt; nxt = t;
            }
        }
        done += nb;
    }
    return 0;
}
