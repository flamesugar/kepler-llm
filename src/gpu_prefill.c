// gpu_prefill.c — batched prompt prefill.
//
// B tokens at a time so one weight pass serves B rows: the quantized
// projections consume [B][K] and produce [B][M]. Everything inherently
// sequential per token (conv ring, GDN scan, KV append + attention) still runs
// token by token, in order, so the recurrent state stays exact.
#include "forward_gpu_internal.h"
#include <pthread.h>

// Formats with a tiled GEMM (kernels/gemm_tile) run a full 64-token block;
// formats without one still use the shared-memory GEMV, whose sweet spot on the
// 63-register Kepler cap is 7. The chunking loop below keeps both correct: it
// just slices at BB_CAP.
#define BB_CAP 64
BatchBuf gpu_bb_slots[GPU_MAX_DEVS];

// Runtime batch width for A/B measurements; defaults to the compiled cap.
static int bb_cap(void) {
    static int c = -1;
    if (c < 0) {
        const char *v = getenv("KLLM_GBATCH_B");
        int n = v ? atoi(v) : 0;
        c = (n >= 1 && n <= BB_CAP) ? n : BB_CAP;
    }
    return c;
}

static void bb_release(void) {
    gpu_ops_free(gpu_bb.x); gpu_ops_free(gpu_bb.xn); gpu_ops_free(gpu_bb.attn);
    gpu_ops_free(gpu_bb.qkv_raw); gpu_ops_free(gpu_bb.qkv); gpu_ops_free(gpu_bb.z);
    gpu_ops_free(gpu_bb.out); gpu_ops_free(gpu_bb.fg); gpu_ops_free(gpu_bb.fu);
    gpu_ops_free(gpu_bb.decay); gpu_ops_free(gpu_bb.bt);
    gpu_ops_free(gpu_bb.q); gpu_ops_free(gpu_bb.k); gpu_ops_free(gpu_bb.v);
    memset(&gpu_bb, 0, sizeof gpu_bb);
}

static int bb_ensure(const QwHparams *h) {
    BatchBuf *B = &gpu_bb;
    const int E = h->n_embd, F = h->n_ff;
    const int H = h->n_head, KVH = h->n_head_kv, D = h->head_dim;
    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int KEYD = KD * h->ssm_n_group;
    const int CD = KEYD * 2 + h->ssm_d_inner;
    // GDN writes one vector per value head (ssm_d_inner); attention writes
    // n_embd. 4B has 4096 vs 2560, so KEYD (grouped q/k) is too small.
    size_t dx = E, dxn = E, dattn = E, dqr = CD, dq = CD, dz = h->ssm_d_inner,
           dout = E > h->ssm_d_inner ? E : h->ssm_d_inner,
           dfg = F, dfu = F, ddec = VH, dbt = VH,
           dqq = (size_t)H * D * 2, dkk = (size_t)KVH * D, dvv = (size_t)KVH * D;
    if (B->cap == BB_CAP && B->dx == dx && B->dz == dz && B->dqq == dqq &&
        B->dkk == dkk && B->dvv == dvv && B->dout == dout && B->dfg == dfg) return 0;
    bb_release();
    if (gpu_ops_alloc(dx * 4 * BB_CAP, &B->x) ||
        gpu_ops_alloc(dxn * 4 * BB_CAP, &B->xn) ||
        gpu_ops_alloc(dattn * 4 * BB_CAP, &B->attn) ||
        gpu_ops_alloc(dqr * 4 * BB_CAP, &B->qkv_raw) ||
        gpu_ops_alloc(dq * 4 * BB_CAP, &B->qkv) ||
        gpu_ops_alloc(dz * 4 * BB_CAP, &B->z) ||
        gpu_ops_alloc(dout * 4 * BB_CAP, &B->out) ||
        gpu_ops_alloc(dfg * 4 * BB_CAP, &B->fg) ||
        gpu_ops_alloc(dfu * 4 * BB_CAP, &B->fu) ||
        gpu_ops_alloc(ddec * 4 * BB_CAP, &B->decay) ||
        gpu_ops_alloc(dbt * 4 * BB_CAP, &B->bt) ||
        gpu_ops_alloc(dqq * 4 * BB_CAP, &B->q) ||
        gpu_ops_alloc(dkk * 4 * BB_CAP, &B->k) ||
        gpu_ops_alloc(dvv * 4 * BB_CAP, &B->v)) {
        bb_release();
        return -1;
    }
    B->cap = BB_CAP;
    B->dx = dx; B->dxn = dxn; B->dattn = dattn; B->dqr = dqr; B->dq = dq;
    B->dz = dz; B->dout = dout; B->dfg = dfg; B->dfu = dfu;
    B->ddec = ddec; B->dbt = dbt; B->dqq = dqq; B->dkk = dkk; B->dvv = dvv;
    return 0;
}

// Prefill GEMV dispatch. A full 64-row chunk uses the tiled GEMM. Narrow
// chunks (hybrid prefill, <=QF_PREFILL_CHUNK) use the shared-memory B kernels,
// because a 64-row tile on 2-16 rows wastes most of the arithmetic. Formats
// without a narrow kernel keep the tile; a missing .ptx would turn into B
// single-row launches, which is worse than 64 rows. Formats without a tile at
// all keep the shared-memory GEMV, sliced into its sweet-spot width.
// Narrow-chunk batch width: Q4_K/Q5_K/Q6_K have a shared-memory B=8 kernel;
// Q4_0 only ships B=2/B=4.
static int prefill_narrow_b(qfmt_t f) {
    switch (f) {
    case QF_Q4K:
    case QF_Q5K:
    case QF_Q6K: return 8;
    case QF_Q4:  return 4;
    default:     return 0;
    }
}

int gpu_prefill_gemv(GpuTensor *t, unsigned long long x, unsigned long long y, int nb) {
    if (gpu_tile_available(t->fmt)) {
        int cap = prefill_narrow_b(t->fmt);
        if (cap && nb <= QF_PREFILL_CHUNK) {
            for (int done = 0; done < nb; done += cap) {
                int c = nb - done; if (c > cap) c = cap;
                if (gpu_gemv_b_dev(t, x + (unsigned long long)done * t->K * 4,
                                   y + (unsigned long long)done * t->M * 4, c)) return -1;
            }
            return 0;
        }
        return gpu_gemv_b_dev(t, x, y, BB_CAP);
    }
    const int cap = 7;   // BB_CAP=7 was the old shared-memory optimum
    for (int done = 0; done < nb; done += cap) {
        int c = nb - done; if (c > cap) c = cap;
        if (gpu_gemv_b_dev(t, x + (unsigned long long)done * t->K * 4,
                           y + (unsigned long long)done * t->M * 4, c)) return -1;
    }
    return 0;
}

// Run layers [il_start, il_end) over `nb` rows already staged in gpu_bb.x.
// This is the single batched body shared by full-GPU prefill (il_start=0),
// hybrid prefill (il_start=g->il0) and dual-GPU stage prefill [il0, il1).
static void prefill_batch_rows(QwModel *m, QwGpu *G, int il_start, int il_end, int nb, int pos0) {
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;
    BatchBuf *B = &gpu_bb;

    for (int il = il_start; il < il_end; il++) {
        QwLayer *L = &m->layers[il];
        QwGpuLayer *GL = &G->layers[il];

        for (int j = 0; j < nb; j++)
            gpu_ops_rmsnorm(B->x + (size_t)j * B->dx * 4, GL->d_attn_norm,
                            B->xn + (size_t)j * B->dxn * 4, E, h->eps);

        if (L->is_recr) {
            gpu_prefill_gemv(&GL->wqkv, B->xn, B->qkv_raw, nb);
            gpu_prefill_gemv(&GL->wgate, B->xn, B->z, nb);
            PMARK(P_GGEMV);
            gpu_gdn_prefill_rows(m, G, il, nb);
        } else {
            gpu_prefill_gemv(&GL->wq, B->xn, B->q, nb);
            gpu_prefill_gemv(&GL->wk, B->xn, B->k, nb);
            gpu_prefill_gemv(&GL->wv, B->xn, B->v, nb);
            PMARK(P_GGEMV);
            gpu_attn_prefill_rows(m, G, il, nb, pos0);
            gpu_prefill_gemv(&GL->wo, B->out, B->attn, nb);
            PMARK(P_GGEMV);
        }
        for (int j = 0; j < nb; j++)
            gpu_ops_add(B->x + (size_t)j * B->dx * 4, B->x + (size_t)j * B->dx * 4,
                        B->attn + (size_t)j * B->dattn * 4, E);
        PMARK(P_ATTN);

        for (int j = 0; j < nb; j++)
            gpu_ops_rmsnorm(B->x + (size_t)j * B->dx * 4, GL->d_post_norm,
                            B->xn + (size_t)j * B->dxn * 4, E, h->eps);
        PMARK(P_NORM);
        gpu_prefill_gemv(&GL->w_ffn_gate, B->xn, B->fg, nb);
        gpu_prefill_gemv(&GL->w_ffn_up, B->xn, B->fu, nb);
        PMARK(P_GGEMV);
        for (int j = 0; j < nb; j++)
            gpu_ops_silu_mul(B->fg + (size_t)j * B->dfg * 4,
                             B->fu + (size_t)j * B->dfu * 4, F);
        gpu_prefill_gemv(&GL->w_ffn_down, B->fg, B->attn, nb);
        PMARK(P_FFN);
        for (int j = 0; j < nb; j++)
            gpu_ops_add(B->x + (size_t)j * B->dx * 4, B->x + (size_t)j * B->dx * 4,
                        B->attn + (size_t)j * B->dattn * 4, E);
    }

    if (prof_on) {
        double tot = 0;
        for (int i = 0; i < P_N; i++) tot += prof_ms[i];
        fprintf(stderr, "[prefill] %d tok il0=%d |", nb, il_start);
        for (int i = 0; i < P_N; i++) {
            fprintf(stderr, " %s=%.2f(%.0f%%)", pname[i], prof_ms[i], 100.0 * prof_ms[i] / tot);
            prof_ms[i] = 0;
        }
        fprintf(stderr, "\n");
    }
}

// Q8's single-row kernel already uses R=8; a second row folds the accumulator
// plan (B*R=16) and measured slower on v64, while Q4/Q5/Q6 (R=4) gain from
// sharing one weight pass. Decide from the dominant FFN format.
static int gpu_batch_profitable(const QwModel *m) {
    const char *e = getenv("KLLM_GBATCH");
    if (e) return atoi(e) != 0;
    int n = 0, q8 = 0;
    for (int il = 0; il < m->hp.n_layer; il++) {
        const QTensor *t = &m->layers[il].w_ffn_gate;
        if (t->M <= 0) continue;
        n++;
        if (t->fmt == QF_Q8) q8++;
    }
    return !(n && q8 * 2 >= n);
}

void qw_forward_gpu_prefill_batch(QwModel *m, QwState *st, QwGpu *G,
                                  const int *tokens, int n, int pos0) {
    const QwHparams *h = &m->hp;
    const int E = h->n_embd;
    if (n <= 0) return;
    if (getenv("KLLM_PREFILL_NOBATCH") || !gpu_batch_profitable(m) ||
        (G && !G->ffn_all)) {      // A/B and last-resort fallback
        for (int i = 0; i < n; i++) qw_forward_gpu_prefill(m, st, G, tokens[i], pos0 + i);
        return;
    }
    if (!G || !G->full_ready) {
        static float *tmp; static int cap;
        if (!st) return;
        if (cap < h->n_vocab) { free(tmp); tmp = malloc((size_t)h->n_vocab * 4); cap = h->n_vocab; }
        for (int i = 0; i < n; i++) qw_forward(m, st, tokens[i], pos0 + i, tmp);
        return;
    }
    if (gpu_select_slot(G->dev_slot)) return;
    if (bb_ensure(h)) {                 // no scratch: keep the old path working
        for (int i = 0; i < n; i++) qw_forward_gpu_prefill(m, st, G, tokens[i], pos0 + i);
        return;
    }

    static _Thread_local float *xh; static _Thread_local int xcap;
    if (xcap < E) { free(xh); xh = malloc((size_t)E * 4); xcap = E; }
    { const char *pv = getenv("KLLM_PROF");
      if (pv && atoi(pv) >= 2) { prof_on = 1; gpu_stream_sync(); _pt = kllm_now_ms(); } }

    BatchBuf *B = &gpu_bb;
    int done = 0;
    while (done < n) {
        int nb = n - done; if (nb > bb_cap()) nb = bb_cap();
        // A remainder of 3 is split as 2+1: the batch kernels for B=3 exist
        // only for q4k/q5k/q6k, and a 2+1 tail is never worse than a fallback.
        if (nb == 3) nb = 2;
        for (int j = 0; j < nb; j++) {
            qw_embed_row(m, tokens[done + j], xh);
            gpu_mem_h2d_async(B->x + (size_t)j * B->dx * 4, xh, (size_t)E * 4);
        }
        prefill_batch_rows(m, G, G->il0, G->il1, nb, pos0 + done);
        done += nb;
    }
}

typedef struct {
    QwModel *m;
    QwGpu *G1;
    int n, pos0, cap;
    float *ring[2];
    int state[2];   // 0=free for GPU0, 1=ready for GPU1
    int count[2];
    int cpos[2];
    int err;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} PipeCtx;

static void *pipe_stage1_worker(void *arg) {
    PipeCtx *P = arg;
    if (gpu_select_slot(P->G1->dev_slot)) {
        pthread_mutex_lock(&P->mu);
        P->err = 1;
        pthread_cond_broadcast(&P->cv);
        pthread_mutex_unlock(&P->mu);
        return NULL;
    }
    const int E = P->m->hp.n_embd;
    BatchBuf *B1 = &gpu_bb;
    int done = 0, chunk = 0;
    while (done < P->n) {
        int s = chunk & 1;
        pthread_mutex_lock(&P->mu);
        while (P->state[s] != 1 && !P->err)
            pthread_cond_wait(&P->cv, &P->mu);
        if (P->err) { pthread_mutex_unlock(&P->mu); break; }
        int nb = P->count[s];
        int p0 = P->cpos[s];
        pthread_mutex_unlock(&P->mu);

        if (gpu_mem_h2d_async(B1->x, P->ring[s], (size_t)nb * E * 4) || gpu_stream_sync()) {
            pthread_mutex_lock(&P->mu);
            P->err = 1;
            pthread_cond_broadcast(&P->cv);
            pthread_mutex_unlock(&P->mu);
            break;
        }
        pthread_mutex_lock(&P->mu);
        P->state[s] = 0;
        pthread_cond_broadcast(&P->cv);
        pthread_mutex_unlock(&P->mu);

        prefill_batch_rows(P->m, P->G1, P->G1->il0, P->G1->il1, nb, p0);
        done += nb;
        chunk++;
    }
    gpu_stream_sync();
    return NULL;
}

void qw_forward_gpu_prefill_pipeline(QwModel *m, QwGpu *G0, QwGpu *G1,
                                     const int *tokens, int n, int pos0) {
    if (!m || !G0 || !G1 || n <= 0) return;
    const int E = m->hp.n_embd;
    int cap = bb_cap();
    if (getenv("KLLM_PREFILL_NOBATCH") || !gpu_batch_profitable(m) ||
        !G0->ffn_all || !G1->ffn_all) {
        float *xmid = malloc((size_t)E * 4);
        if (!xmid) return;
        for (int i = 0; i < n; i++) {
            if (qw_forward_gpu_stage0(m, G0, tokens[i], pos0 + i, xmid) == 0)
                qw_forward_gpu_suffix_prefill(m, G1, xmid, pos0 + i);
        }
        free(xmid);
        return;
    }

    if (gpu_select_slot(G1->dev_slot) || bb_ensure(&m->hp) ||
        gpu_select_slot(G0->dev_slot) || bb_ensure(&m->hp)) {
        float *xmid = malloc((size_t)E * 4);
        if (xmid) {
            for (int i = 0; i < n; i++) {
                if (qw_forward_gpu_stage0(m, G0, tokens[i], pos0 + i, xmid) == 0)
                    qw_forward_gpu_suffix_prefill(m, G1, xmid, pos0 + i);
            }
            free(xmid);
        }
        return;
    }

    size_t slot_bytes = (size_t)cap * E * 4;
    PipeCtx P;
    memset(&P, 0, sizeof P);
    P.m = m; P.G1 = G1; P.n = n; P.pos0 = pos0; P.cap = cap;
    int pinned[2] = {0, 0};
    for (int i = 0; i < 2; i++) {
        if (gpu_host_alloc(slot_bytes, (void **)&P.ring[i]) == 0) pinned[i] = 1;
        else P.ring[i] = malloc(slot_bytes);
        if (!P.ring[i]) {
            for (int j = 0; j < i; j++) {
                if (pinned[j]) gpu_host_free(P.ring[j]); else free(P.ring[j]);
            }
            return;
        }
    }
    pthread_mutex_init(&P.mu, NULL);
    pthread_cond_init(&P.cv, NULL);

    static _Thread_local float *xh; static _Thread_local int xcap;
    if (xcap < E) { free(xh); xh = malloc((size_t)E * 4); xcap = E; }

    pthread_t th;
    if (pthread_create(&th, NULL, pipe_stage1_worker, &P)) {
        for (int i = 0; i < 2; i++) {
            if (pinned[i]) gpu_host_free(P.ring[i]); else free(P.ring[i]);
        }
        pthread_mutex_destroy(&P.mu);
        pthread_cond_destroy(&P.cv);
        return;
    }

    BatchBuf *B0 = &gpu_bb;
    int done = 0, chunk = 0;
    while (done < n) {
        int nb = n - done; if (nb > cap) nb = cap;
        if (nb == 3) nb = 2;
        for (int j = 0; j < nb; j++) {
            qw_embed_row(m, tokens[done + j], xh);
            gpu_mem_h2d_async(B0->x + (size_t)j * B0->dx * 4, xh, (size_t)E * 4);
        }
        prefill_batch_rows(m, G0, G0->il0, G0->il1, nb, pos0 + done);

        int s = chunk & 1;
        pthread_mutex_lock(&P.mu);
        while (P.state[s] != 0 && !P.err)
            pthread_cond_wait(&P.cv, &P.mu);
        if (P.err) { pthread_mutex_unlock(&P.mu); break; }
        pthread_mutex_unlock(&P.mu);

        if (gpu_mem_d2h_async(P.ring[s], B0->x, (size_t)nb * E * 4) || gpu_stream_sync()) {
            pthread_mutex_lock(&P.mu);
            P.err = 1;
            pthread_cond_broadcast(&P.cv);
            pthread_mutex_unlock(&P.mu);
            break;
        }
        pthread_mutex_lock(&P.mu);
        P.count[s] = nb;
        P.cpos[s] = pos0 + done;
        P.state[s] = 1;
        pthread_cond_broadcast(&P.cv);
        pthread_mutex_unlock(&P.mu);

        done += nb;
        chunk++;
    }
    pthread_join(th, NULL);
    pthread_mutex_destroy(&P.mu);
    pthread_cond_destroy(&P.cv);
    for (int i = 0; i < 2; i++) {
        if (pinned[i]) gpu_host_free(P.ring[i]); else free(P.ring[i]);
    }
    gpu_select_slot(G0->dev_slot);
}

// Hybrid prefill: the CPU prefix already produced `n` hidden states packed as
// hx[j*n_embd ..]. Upload them together and run the GPU suffix batched. This is
// the same arithmetic as the per-token suffix path, only one weight pass per B.
void qw_forward_gpu_suffix_prefill_batch(QwModel *m, QwGpu *G,
                                         const float *hx, int pos0, int n) {
    const int E = m->hp.n_embd;
    if (!G || !G->full_ready || n <= 0) return;
    if (gpu_select_slot(G->dev_slot)) return;
    if (getenv("KLLM_PREFILL_NOBATCH") || !G->ffn_all || bb_ensure(&m->hp)) {
        for (int i = 0; i < n; i++)
            qw_forward_gpu_suffix_prefill(m, G, hx + (size_t)i * E, pos0 + i);
        return;
    }
    BatchBuf *B = &gpu_bb;
    int done = 0;
    while (done < n) {
        int nb = n - done; if (nb > bb_cap()) nb = bb_cap();
        if (nb == 3) nb = 2;
        for (int j = 0; j < nb; j++)
            gpu_mem_h2d_async(B->x + (size_t)j * B->dx * 4,
                              hx + (size_t)(done + j) * E, (size_t)E * 4);
        prefill_batch_rows(m, G, G->il0, G->il1, nb, pos0 + done);
        done += nb;
    }
}

// Embeddings: run the same prefill body but hand the unnormalised last hidden
// state of every token back to the host. `tokens` is used when il0==0 (full
// GPU); `hx` is the CPU-prefix output when the model is split.
static void gpu_hidden_chunks(QwModel *m, QwGpu *G, int il_start,
                              const int *tokens, const float *hx,
                              int pos0, int n, float *hout) {
    const int E = m->hp.n_embd;
    BatchBuf *B = &gpu_bb;
    int done = 0;
    while (done < n) {
        int nb = n - done; if (nb > bb_cap()) nb = bb_cap();
        if (nb == 3) nb = 2;
        for (int j = 0; j < nb; j++) {
            if (tokens) {
                static _Thread_local float *xh; static _Thread_local int xcap;
                if (xcap < E) { free(xh); xh = malloc((size_t)E * 4); xcap = E; }
                qw_embed_row(m, tokens[done + j], xh);
                gpu_mem_h2d_async(B->x + (size_t)j * B->dx * 4, xh, (size_t)E * 4);
            } else {
                gpu_mem_h2d_async(B->x + (size_t)j * B->dx * 4,
                                  hx + (size_t)(done + j) * E, (size_t)E * 4);
            }
        }
        prefill_batch_rows(m, G, il_start, G->il1, nb, pos0 + done);
        if (gpu_mem_d2h(hout + (size_t)done * E, B->x, (size_t)nb * B->dx * 4))
            return;
        done += nb;
    }
}

int qw_forward_gpu_hidden_batch(QwModel *m, QwGpu *G, const int *tokens,
                                int n, int pos0, float *hout) {
    if (!G || !G->full_ready || n <= 0) return -1;
    if (gpu_select_slot(G->dev_slot)) return -1;
    if (!G->ffn_all) {
        const int E = m->hp.n_embd;
        for (int i = 0; i < n; i++) {
            gpu_run_step_x(m, G, tokens[i], NULL, pos0 + i, NULL, NULL, NULL, 0);
            if (gpu_mem_d2h(hout + (size_t)i * E, G->d_x, (size_t)E * 4)) return -1;
        }
        return 0;
    }
    if (bb_ensure(&m->hp)) return -1;
    gpu_hidden_chunks(m, G, 0, tokens, NULL, pos0, n, hout);
    return 0;
}

int qw_forward_gpu_suffix_hidden_batch(QwModel *m, QwGpu *G, const float *hx,
                                       int pos0, int n, float *hout) {
    if (!G || !G->full_ready || n <= 0) return -1;
    if (gpu_select_slot(G->dev_slot)) return -1;
    if (!G->ffn_all) {
        const int E = m->hp.n_embd;
        for (int i = 0; i < n; i++) {
            gpu_run_step_x(m, G, 0, hx + (size_t)i * E, pos0 + i, NULL, NULL, NULL, 0);
            if (gpu_mem_d2h(hout + (size_t)i * E, G->d_x, (size_t)E * 4)) return -1;
        }
        return 0;
    }
    if (bb_ensure(&m->hp)) return -1;
    gpu_hidden_chunks(m, G, G->il0, NULL, hx, pos0, n, hout);
    return 0;
}
