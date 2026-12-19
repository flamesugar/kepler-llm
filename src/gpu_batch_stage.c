// gpu_batch_stage.c — host staging and device transfers for GpuPagedBatch.
//
// Kept separate from the forward loop in gpu_batch.c: input/position upload,
// per-layer page-table packing/upload, and LM-head output read-back.
#include "gpu_batch_internal.h"
#include "gpu_ops.h"

int gpu_paged_batch_stage_inputs(GpuPagedBatch *b, QwModel *m,
                                 const int *tokens, const int *pos, int B) {
    const int E = m->hp.n_embd;
    BatchBuf *BB = &gpu_bb;
    for (int j = 0; j < B; j++)
        qw_embed_row(m, tokens[j], b->hx + (size_t)j * E);
    for (int j = 0; j < B; j++)
        if (gpu_mem_h2d_async(BB->x + (size_t)j * BB->dx * 4,
                              b->hx + (size_t)j * E, (size_t)E * 4))
            return -1;
    unsigned hpos[GPU_PAGED_BATCH_MAX][3];
    unsigned upos[GPU_PAGED_BATCH_MAX];
    for (int j = 0; j < B; j++) {
        upos[j] = (unsigned)pos[j];
        hpos[j][0] = hpos[j][1] = hpos[j][2] = (unsigned)pos[j];
    }
    if (gpu_mem_h2d_async(b->d_bpos, upos, (size_t)B * 4) ||
        gpu_mem_h2d_async(b->d_bmpos, hpos, (size_t)B * 12))
        return -1;
    return 0;
}

int gpu_paged_batch_stage_tables(GpuPagedBatch *b, QwGpuState *const *S,
                                 int il) {
    const size_t layer_off = (size_t)il * b->B * b->max_blocks;
    for (int j = 0; j < b->B; j++) {
        unsigned *kd = b->hkt + layer_off + (size_t)j * b->max_blocks;
        unsigned *vd = b->hvt + layer_off + (size_t)j * b->max_blocks;
        int kb = kv_seq_n_blocks(S[j]->kseq[il]);
        int vb = kv_seq_n_blocks(S[j]->vseq[il]);
        const int *ks = kv_seq_blocks(S[j]->kseq[il]);
        const int *vs = kv_seq_blocks(S[j]->vseq[il]);
        for (int i = 0; i < kb && i < b->max_blocks; i++) kd[i] = (unsigned)ks[i];
        for (int i = 0; i < vb && i < b->max_blocks; i++) vd[i] = (unsigned)vs[i];
    }
    if (gpu_mem_h2d_async(b->d_bktbl, b->hkt + layer_off,
                          (size_t)b->B * b->max_blocks * 4) ||
        gpu_mem_h2d_async(b->d_bvtbl, b->hvt + layer_off,
                          (size_t)b->B * b->max_blocks * 4))
        return -1;
    return 0;
}

int gpu_paged_batch_read_head(GpuPagedBatch *b, QwModel *m, QwGpu *G,
                              int with_head, float *logits, int *argmax) {
    if (!with_head || !G->has_head) return 0;
    if (!logits && !argmax) return -1;
    const QwHparams *h = &m->hp;
    const int E = h->n_embd;
    BatchBuf *BB = &gpu_bb;
    for (int j = 0; j < b->B; j++)
        if (gpu_ops_rmsnorm(BB->x + (size_t)j * BB->dx * 4,
                           G->d_output_norm,
                           BB->xn + (size_t)j * BB->dxn * 4, E, h->eps))
            return -1;
    GpuTensor *head = G->has_output ? &G->out_head : &G->tok_embd;
    if (gpu_gemv_b_dev(head, BB->xn, b->d_blogits, b->B))
        return -1;
    if (argmax) {
        for (int j = 0; j < b->B; j++)
            if (gpu_ops_argmax(b->d_blogits +
                                   (size_t)j * (size_t)b->head_stride * 4,
                               b->d_barg_val + (size_t)j * 4,
                               b->d_barg_idx + (size_t)j * 4,
                               h->n_vocab))
                return -1;
    }
    if (logits) {
        for (int j = 0; j < b->B; j++)
            if (gpu_mem_d2h_async(logits + (size_t)j * h->n_vocab,
                                  b->d_blogits +
                                      (size_t)j * (size_t)b->head_stride * 4,
                                  (size_t)h->n_vocab * 4))
                return -1;
    }
    if (argmax && gpu_mem_d2h_async(argmax, b->d_barg_idx,
                                    (size_t)b->B * 4))
        return -1;
    return 0;
}
