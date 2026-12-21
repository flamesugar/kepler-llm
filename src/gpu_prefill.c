// gpu_prefill.c — batched prompt prefill.
//
// B tokens at a time so one weight pass serves B rows: the quantized
// projections consume [B][K] and produce [B][M]. Everything inherently
// sequential per token (conv ring, GDN scan, KV append + attention) still runs
// token by token, in order, so the recurrent state stays exact.
#include "forward_gpu_internal.h"

// Formats with a tiled GEMM (kernels/gemm_tile) run a full 64-token block;
// formats without one still use the shared-memory GEMV, whose sweet spot on the
// 63-register Kepler cap is 7. The chunking loop below keeps both correct: it
// just slices at BB_CAP.
#define BB_CAP 64
// One scratch set per device slot: two slots may run stages in different
// host threads (pipelined split), and each needs its own batch buffers.
static BatchBuf gpu_bb_slots[GPU_MAX_SLOTS];
BatchBuf *gpu_bb_slot(void) {
    int sl = gpu_slot_current();
    if (sl < 0 || sl >= GPU_MAX_SLOTS) sl = 0;
    return &gpu_bb_slots[sl];
}

// Per-slot host staging buffers: prefill can run on pipeline worker threads,
// so these live by device slot rather than as thread-local heap allocations.
static float *host_x_slots[GPU_MAX_SLOTS];
static int host_x_cap[GPU_MAX_SLOTS];
static float *host_vocab_slots[GPU_MAX_SLOTS];
static int host_vocab_cap[GPU_MAX_SLOTS];

static int slot_now(void) {
    int sl = gpu_slot_current();
    return (sl >= 0 && sl < GPU_MAX_SLOTS) ? sl : 0;
}

static float *host_x_row(int E) {
    int sl = slot_now();
    if (host_x_cap[sl] < E) {
        free(host_x_slots[sl]);
        host_x_slots[sl] = malloc((size_t)E * 4);
        host_x_cap[sl] = host_x_slots[sl] ? E : 0;
    }
    return host_x_slots[sl];
}

static float *host_vocab_row(int V) {
    int sl = slot_now();
    if (host_vocab_cap[sl] < V) {
        free(host_vocab_slots[sl]);
        host_vocab_slots[sl] = malloc((size_t)V * 4);
        host_vocab_cap[sl] = host_vocab_slots[sl] ? V : 0;
    }
    return host_vocab_slots[sl];
}

// Runtime batch width for A/B measurements; defaults to the compiled cap.
static int bb_cap(void) {
    static _Thread_local int c = -1;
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
    if (gpu_tile_available(t->fmt, t->soa)) {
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

int gpu_bb_ensure(const QwHparams *h) { return bb_ensure(h); }

// Run layers [il_start, n_layer) over `nb` rows already staged in gpu_bb.x.
// This is the single batched body shared by full-GPU prefill (il_start=0) and
// hybrid prefill (il_start=g->il0, rows uploaded from the CPU hidden state).
static void prefill_batch_rows(QwModel *m, QwGpu *G, QwGpuState *S, int il_start,
                               int nb, int pos0, const int *mpos) {
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;
    BatchBuf *B = &gpu_bb;

    if (S->paged && qw_gpu_state_reserve(S, pos0 + nb)) return;
    qw_gpu_stream_pass_begin(G);
    for (int il = il_start; il < G->il1; il++) {
        QwLayer *L = &m->layers[il];
        QwGpuLayer *GL = &G->layers[il];
        qw_gpu_stream_layer_begin(G, il);

        for (int j = 0; j < nb; j++)
            gpu_ops_rmsnorm(B->x + (size_t)j * B->dx * 4, GL->d_attn_norm,
                            B->xn + (size_t)j * B->dxn * 4, E, h->eps);

        if (L->is_recr) {
            gpu_prefill_gemv(&GL->wqkv, B->xn, B->qkv_raw, nb);
            gpu_prefill_gemv(&GL->wgate, B->xn, B->z, nb);
            PMARK(P_GGEMV);
            gpu_gdn_prefill_rows(m, G, S, il, nb);
        } else {
            gpu_prefill_gemv(&GL->wq, B->xn, B->q, nb);
            gpu_prefill_gemv(&GL->wk, B->xn, B->k, nb);
            gpu_prefill_gemv(&GL->wv, B->xn, B->v, nb);
            PMARK(P_GGEMV);
            gpu_attn_prefill_rows(m, G, S, il, nb, pos0, mpos);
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
        qw_gpu_stream_layer_end(G, il);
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
// sharing one weight pass. The answer is fixed at upload time from the source
// formats (host tensors may already have been dropped).
static int gpu_batch_profitable(const QwGpu *G) {
    const char *e = getenv("KLLM_GBATCH");
    if (e) return atoi(e) != 0;
    return G ? G->ffn_batch_ok : 1;
}

void qw_forward_gpu_prefill_batch(QwModel *m, QwState *st, QwGpu *G, QwGpuState *S,
                                  const int *tokens, int n, int pos0) {
    if (G && S && qw_gpu_select(G)) return;
    const QwHparams *h = &m->hp;
    const int E = h->n_embd;
    if (n <= 0) return;
    if (getenv("KLLM_PREFILL_NOBATCH") || !gpu_batch_profitable(G) ||
        (G && S && !G->ffn_all)) {      // A/B and last-resort fallback
        for (int i = 0; i < n; i++) qw_forward_gpu_prefill(m, st, G, S, tokens[i], pos0 + i);
        return;
    }
    if (!G || !S || !G->full_ready) {
        if (!st) return;
        float *tmp = host_vocab_row(h->n_vocab);
        if (!tmp) return;
        for (int i = 0; i < n; i++) qw_forward(m, st, tokens[i], pos0 + i, tmp);
        return;
    }
    if (bb_ensure(h)) {                 // no scratch: keep the old path working
        for (int i = 0; i < n; i++) qw_forward_gpu_prefill(m, st, G, S, tokens[i], pos0 + i);
        return;
    }

    float *xh = host_x_row(E);
    if (!xh) return;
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
        prefill_batch_rows(m, G, S, 0, nb, pos0 + done, NULL);
        done += nb;
    }
}

// Full-GPU prefill of supplied embedding rows with per-token mrope triples
// (vision pads). Batch width and fallback match the token prefill above.
void qw_forward_gpu_embd_prefill_batch(QwModel *m, QwGpu *G, QwGpuState *S,
                                       const float *embd, const int *mpos,
                                       int pos0, int n) {
    if (!m || !embd || n <= 0) return;
    if (G && S && qw_gpu_select(G)) return;
    const int E = m->hp.n_embd;
    if (!G || !S || !G->full_ready) return;
    if (getenv("KLLM_PREFILL_NOBATCH") || !G->ffn_all || bb_ensure(&m->hp)) {
        for (int i = 0; i < n; i++)
            qw_forward_gpu_embd_prefill(m, G, S, embd + (size_t)i * E,
                                        pos0 + i,
                                        mpos ? mpos + (size_t)i * 3 : NULL);
        return;
    }
    BatchBuf *B = &gpu_bb;
    int done = 0;
    while (done < n) {
        int nb = n - done; if (nb > bb_cap()) nb = bb_cap();
        if (nb == 3) nb = 2;
        for (int j = 0; j < nb; j++)
            gpu_mem_h2d_async(B->x + (size_t)j * B->dx * 4,
                              embd + (size_t)(done + j) * E, (size_t)E * 4);
        prefill_batch_rows(m, G, S, 0, nb, pos0 + done,
                           mpos ? mpos + (size_t)done * 3 : NULL);
        done += nb;
    }
}

// Hybrid prefill: the CPU prefix already produced `n` hidden states packed as
// hx[j*n_embd ..]. Upload them together and run the GPU suffix batched. This is
// the same arithmetic as the per-token suffix path, only one weight pass per B.
void qw_forward_gpu_suffix_prefill_batch(QwModel *m, QwGpu *G, QwGpuState *S,
                                         const float *hx, int pos0, int n) {
    if (G && S && qw_gpu_select(G)) return;
    const int E = m->hp.n_embd;
    if (!G || !S || !G->full_ready || n <= 0) return;
    if (getenv("KLLM_PREFILL_NOBATCH") || !G->ffn_all || bb_ensure(&m->hp)) {
        for (int i = 0; i < n; i++)
            qw_forward_gpu_suffix_prefill(m, G, S, hx + (size_t)i * E, pos0 + i);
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
        prefill_batch_rows(m, G, S, G->il0, nb, pos0 + done, NULL);
        done += nb;
    }
}

// Hybrid suffix prefill for supplied embedding rows with per-token (t,h,w)
// mrope positions: hx carries the CPU-prefix hidden states for n rows.
void qw_forward_gpu_suffix_mrope_prefill_batch(QwModel *m, QwGpu *G,
                                               QwGpuState *S, const float *hx,
                                               const int *mpos, int pos0, int n) {
    if (G && S && qw_gpu_select(G)) return;
    const int E = m->hp.n_embd;
    if (!G || !S || !G->full_ready || n <= 0) return;
    if (getenv("KLLM_PREFILL_NOBATCH") || !G->ffn_all || bb_ensure(&m->hp)) {
        for (int i = 0; i < n; i++)
            qw_forward_gpu_suffix_mrope_prefill(m, G, S, hx + (size_t)i * E,
                                                pos0 + i,
                                                mpos ? mpos + (size_t)i * 3 : NULL);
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
        prefill_batch_rows(m, G, S, G->il0, nb, pos0 + done,
                           mpos ? mpos + (size_t)done * 3 : NULL);
        done += nb;
    }
}

// Embeddings: run the same prefill body but hand the unnormalised last hidden
// state of every token back to the host. `tokens` is used when il0==0 (full
// GPU); `hx` is the CPU-prefix output when the model is split.
static void gpu_hidden_chunks(QwModel *m, QwGpu *G, QwGpuState *S, int il_start,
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
                float *xh = host_x_row(E);
                if (!xh) return;
                qw_embed_row(m, tokens[done + j], xh);
                gpu_mem_h2d_async(B->x + (size_t)j * B->dx * 4, xh, (size_t)E * 4);
            } else {
                gpu_mem_h2d_async(B->x + (size_t)j * B->dx * 4,
                                  hx + (size_t)(done + j) * E, (size_t)E * 4);
            }
        }
        prefill_batch_rows(m, G, S, il_start, nb, pos0 + done, NULL);
        if (gpu_mem_d2h(hout + (size_t)done * E, B->x, (size_t)nb * B->dx * 4))
            return;
        done += nb;
    }
}

int qw_forward_gpu_hidden_batch(QwModel *m, QwGpu *G, QwGpuState *S,
                                const int *tokens, int n, int pos0, float *hout) {
    if (!G || !S || !G->full_ready || n <= 0) return -1;
    if (qw_gpu_select(G)) return -1;
    if (!G->ffn_all) {
        const int E = m->hp.n_embd;
        for (int i = 0; i < n; i++) {
            gpu_run_step_x(m, G, S, tokens[i], NULL, pos0 + i, NULL, NULL, NULL, 0);
            if (gpu_mem_d2h(hout + (size_t)i * E, S->d_x, (size_t)E * 4)) return -1;
        }
        return 0;
    }
    if (bb_ensure(&m->hp)) return -1;
    gpu_hidden_chunks(m, G, S, 0, tokens, NULL, pos0, n, hout);
    return 0;
}

int qw_forward_gpu_suffix_hidden_batch(QwModel *m, QwGpu *G, QwGpuState *S,
                                       const float *hx, int pos0, int n, float *hout) {
    if (!G || !S || !G->full_ready || n <= 0) return -1;
    if (qw_gpu_select(G)) return -1;
    if (!G->ffn_all) {
        const int E = m->hp.n_embd;
        for (int i = 0; i < n; i++) {
            gpu_run_step_x(m, G, S, 0, hx + (size_t)i * E, pos0 + i, NULL, NULL, NULL, 0);
            if (gpu_mem_d2h(hout + (size_t)i * E, S->d_x, (size_t)E * 4)) return -1;
        }
        return 0;
    }
    if (bb_ensure(&m->hp)) return -1;
    gpu_hidden_chunks(m, G, S, G->il0, NULL, hx, pos0, n, hout);
    return 0;
}
