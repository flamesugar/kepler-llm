// gpu_batch.c — B>1 paged forward/decode across independent sequences.
//
// Host staging/transfers live in gpu_batch_stage.c; the per-layer loop here
// projects every row, runs each row's own recurrent state, and uses the shared
// paged prep/read launch helpers (paged_ops_internal.h) over each row's page
// table and shared KV arena.
#include "gpu_batch_internal.h"
#include "paged_ops_internal.h"
#include "forward.h"
#include "gpu_ops.h"

GpuPagedBatch *gpu_paged_batch_new(QwModel *m, QwGpu *G,
                                   QwGpuState *const *S, int B,
                                   int max_blocks) {
    if (!m || !G || !S || B <= 0 || B > GPU_PAGED_BATCH_MAX ||
        max_blocks <= 0 || m->hp.n_layer <= 0)
        return NULL;
    if (qw_gpu_select(G)) return NULL;
    QwGpuPagedShare *share = S[0] ? S[0]->paged_share : NULL;
    if (!share || share->max_blocks != max_blocks) return NULL;
    const int n_layer = m->hp.n_layer;
    for (int j = 0; j < B; j++) {
        if (!S[j] || !S[j]->paged || !S[j]->paged_share ||
            S[j]->paged_share != share ||
            S[j]->max_t != S[0]->max_t ||
            S[j]->paged_kind != share->kind ||
            S[j]->paged_bpb != share->bpb ||
            S[j]->paged_max_blocks > max_blocks)
            return NULL;
    }
    GpuPagedBatch *b = calloc(1, sizeof *b);
    if (!b) return NULL;
    b->m = m;
    b->G = G;
    b->share = share;
    b->B = B;
    b->max_blocks = max_blocks;
    b->n_layer = n_layer;
    const size_t V = (size_t)m->hp.n_vocab;
    GpuTensor *head = G->has_output ? &G->out_head : &G->tok_embd;
    b->head_stride = (G->has_head && head->M >= (int)V) ? head->M : (int)V;
    const size_t tbl = (size_t)n_layer * B * max_blocks;
    b->hx = calloc((size_t)B * m->hp.n_embd, sizeof(float));
    b->hkt = calloc(tbl, sizeof *b->hkt);
    b->hvt = calloc(tbl, sizeof *b->hvt);
    if (!b->hx || !b->hkt || !b->hvt ||
        gpu_ops_alloc((size_t)B * 4, &b->d_bpos) ||
        gpu_ops_alloc((size_t)B * 12, &b->d_bmpos) ||
        gpu_ops_alloc((size_t)B * max_blocks * 4, &b->d_bktbl) ||
        gpu_ops_alloc((size_t)B * max_blocks * 4, &b->d_bvtbl) ||
        gpu_ops_alloc((size_t)B * (size_t)b->head_stride * 4, &b->d_blogits) ||
        gpu_ops_alloc((size_t)B * 4, &b->d_barg_val) ||
        gpu_ops_alloc((size_t)B * 4, &b->d_barg_idx) ||
        gpu_ops_alloc((size_t)B * m->hp.n_head * (size_t)S[0]->max_t * 4,
                      &b->d_scores)) {
        gpu_paged_batch_free(b);
        return NULL;
    }
    return b;
}

void gpu_paged_batch_free(GpuPagedBatch *b) {
    if (!b) return;
    if (!b->G || qw_gpu_select(b->G) == 0) {
        gpu_ops_free(b->d_bpos); gpu_ops_free(b->d_bmpos);
        gpu_ops_free(b->d_bktbl); gpu_ops_free(b->d_bvtbl);
        gpu_ops_free(b->d_blogits);
        gpu_ops_free(b->d_barg_val); gpu_ops_free(b->d_barg_idx);
        gpu_ops_free(b->d_scores);
    }
    free(b->hx); free(b->hkt); free(b->hvt);
    free(b);
}

int gpu_paged_batch_step(GpuPagedBatch *b, QwModel *m, QwGpu *G,
                         QwGpuState *const *S, const int *tokens,
                         const int *pos, int B, int with_head,
                         float *logits, int *argmax) {
    if (!b || !m || !G || G != b->G || m != b->m || !S ||
        !tokens || !pos || B != b->B || B <= 0 ||
        B > GPU_PAGED_BATCH_MAX)
        return -1;
    if (qw_gpu_select(G)) return -1;
    for (int j = 0; j < B; j++) {
        if (!S[j] || !S[j]->paged || !S[j]->paged_share ||
            S[j]->paged_share != b->share ||
            S[j]->paged_share != S[0]->paged_share ||
            S[j]->max_t != S[0]->max_t ||
            S[j]->paged_kind != b->share->kind ||
            S[j]->paged_bpb != b->share->bpb ||
            S[j]->paged_max_blocks > b->max_blocks ||
            pos[j] < 0 || pos[j] >= S[j]->max_t ||
            tokens[j] < 0 || tokens[j] >= m->hp.n_vocab ||
            qw_gpu_state_reserve(S[j], pos[j] + 1))
            return -1;
    }
    if (gpu_bb_ensure(&m->hp)) return -1;
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;
    BatchBuf *BB = &gpu_bb;
    int rc = 0;

    if (gpu_paged_batch_stage_inputs(b, m, tokens, pos, B)) return -1;

    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int KEYD = KD * h->ssm_n_group;
    const int CD = KEYD * 2 + h->ssm_d_inner;
    qw_gpu_stream_pass_begin(G);
    for (int il = G->il0; il < G->il1; il++) {
        QwLayer *L = &m->layers[il];
        QwGpuLayer *GL = &G->layers[il];
        qw_gpu_stream_layer_begin(G, il);

        for (int j = 0; j < B; j++)
            if (gpu_ops_rmsnorm(BB->x + (size_t)j * BB->dx * 4,
                               GL->d_attn_norm,
                               BB->xn + (size_t)j * BB->dxn * 4, E, h->eps)) {
                rc = -1; goto layer_done;
            }
        if (L->is_recr) {
            if (gpu_prefill_gemv(&GL->wqkv, BB->xn, BB->qkv_raw, B) ||
                gpu_prefill_gemv(&GL->wgate, BB->xn, BB->z, B)) {
                rc = -1; goto layer_done;
            }
            for (int j = 0; j < B; j++) {
                unsigned long long qkv = BB->qkv + (size_t)j * BB->dq * 4;
                unsigned long long raw = BB->qkv_raw + (size_t)j * BB->dqr * 4;
                unsigned long long z = BB->z + (size_t)j * BB->dz * 4;
                unsigned long long out = BB->out + (size_t)j * BB->dout * 4;
                unsigned long long dec = BB->decay + (size_t)j * BB->ddec * 4;
                unsigned long long bt = BB->bt + (size_t)j * BB->dbt * 4;
                if (gpu_ops_conv_silu(qkv, raw, GL->d_conv1d,
                                      S[j]->d_conv_state[il], CD) ||
                    gpu_ops_gdn_prep(GL->d_w_alpha, GL->d_w_beta,
                                     BB->xn + (size_t)j * BB->dxn * 4,
                                     GL->d_dt, GL->d_ssm_a, dec, bt, VH, E) ||
                    gpu_ops_l2norm(qkv, KD, h->ssm_n_group, h->eps) ||
                    gpu_ops_l2norm(qkv + (unsigned long long)KEYD * 4, KD,
                                   h->ssm_n_group, h->eps) ||
                    gpu_ops_gdn_dev((unsigned long long)(uintptr_t)
                                        S[j]->gdn_state[il],
                                    qkv, qkv + (unsigned long long)KEYD * 4,
                                    qkv + (unsigned long long)2 * KEYD * 4,
                                    dec, bt, KD, VH, h->ssm_n_group, out) ||
                    gpu_ops_gated_rmsnorm(out, z, GL->d_ssm_norm, VH, KD,
                                          h->eps)) {
                    rc = -1; goto layer_done;
                }
            }
            if (gpu_prefill_gemv(&GL->w_ssm_out, BB->out, BB->attn, B)) {
                rc = -1; goto layer_done;
            }
        } else {
            if (gpu_prefill_gemv(&GL->wq, BB->xn, BB->q, B) ||
                gpu_prefill_gemv(&GL->wk, BB->xn, BB->k, B) ||
                gpu_prefill_gemv(&GL->wv, BB->xn, BB->v, B)) {
                rc = -1; goto layer_done;
            }
            if (gpu_paged_batch_stage_tables(b, S, il)) {
                rc = -1; goto layer_done;
            }
            // Each full-attention layer has its own shared-arena pools; a
            // shared state may leave kpool[] NULL and resolve through the share.
            KvPool *kp = S[0]->kpool[il] ? S[0]->kpool[il] : b->share->kpool[il];
            KvPool *vp = S[0]->vpool[il] ? S[0]->vpool[il] : b->share->vpool[il];
            if (!kp || !vp) { rc = -1; goto layer_done; }
            PagedPrepArgs pa;
            paged_prep_fill(&pa, m, G, il, S[0]->paged_kind, B,
                            b->max_blocks, S[0]->paged_bpb, kp, vp,
                            BB->q, BB->k, BB->v, b->d_bktbl, b->d_bvtbl,
                            b->d_bpos, h->imrope ? b->d_bmpos : 0,
                            (unsigned long long)BB->dqq * 4,
                            (unsigned long long)BB->dkk * 4,
                            (unsigned long long)BB->dvv * 4);
            if (paged_prep_launch(&pa)) { rc = -1; goto layer_done; }
            PagedReadArgs ra;
            paged_read_fill(&ra, m, S[0]->paged_kind, kp, vp, B,
                            b->max_blocks, S[0]->paged_bpb, S[0]->max_t,
                            b->d_bktbl, b->d_bvtbl,
                            BB->q, BB->out, b->d_scores, b->d_bpos,
                            (unsigned long long)BB->dout * 4);
            if (paged_read_launch(&ra)) { rc = -1; goto layer_done; }
            if (gpu_prefill_gemv(&GL->wo, BB->out, BB->attn, B)) {
                rc = -1; goto layer_done;
            }
        }
        for (int j = 0; j < B; j++)
            if (gpu_ops_add(BB->x + (size_t)j * BB->dx * 4,
                            BB->x + (size_t)j * BB->dx * 4,
                            BB->attn + (size_t)j * BB->dattn * 4, E)) {
                rc = -1; goto layer_done;
            }
        for (int j = 0; j < B; j++)
            if (gpu_ops_rmsnorm(BB->x + (size_t)j * BB->dx * 4,
                               GL->d_post_norm,
                               BB->xn + (size_t)j * BB->dxn * 4, E, h->eps)) {
                rc = -1; goto layer_done;
            }
        if (gpu_prefill_gemv(&GL->w_ffn_gate, BB->xn, BB->fg, B) ||
            gpu_prefill_gemv(&GL->w_ffn_up, BB->xn, BB->fu, B)) {
            rc = -1; goto layer_done;
        }
        for (int j = 0; j < B; j++)
            if (gpu_ops_silu_mul(BB->fg + (size_t)j * BB->dfg * 4,
                                 BB->fu + (size_t)j * BB->dfu * 4, F)) {
                rc = -1; goto layer_done;
            }
        if (gpu_prefill_gemv(&GL->w_ffn_down, BB->fg, BB->attn, B)) {
            rc = -1; goto layer_done;
        }
        for (int j = 0; j < B; j++)
            if (gpu_ops_add(BB->x + (size_t)j * BB->dx * 4,
                            BB->x + (size_t)j * BB->dx * 4,
                            BB->attn + (size_t)j * BB->dattn * 4, E)) {
                rc = -1; goto layer_done;
            }
layer_done:
        if (rc) break;
        qw_gpu_stream_layer_end(G, il);
    }

    if (!rc && gpu_paged_batch_read_head(b, m, G, with_head, logits, argmax))
        rc = -1;
    if (gpu_stream_sync()) rc = -1;
    return rc;
}
