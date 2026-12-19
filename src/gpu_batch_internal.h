// gpu_batch_internal.h — shared layout/staging contract of GpuPagedBatch.
#ifndef KLLM_GPU_BATCH_INTERNAL_H
#define KLLM_GPU_BATCH_INTERNAL_H

#include "gpu_batch.h"
#include "forward_gpu_internal.h"

struct GpuPagedBatch {
    QwModel *m;
    QwGpu *G;
    QwGpuPagedShare *share;
    int B, max_blocks, n_layer, head_stride;
    unsigned long long d_bpos, d_bmpos;
    unsigned long long d_bktbl, d_bvtbl;
    unsigned long long d_blogits, d_barg_val, d_barg_idx, d_scores;
    float *hx;                 // [B][n_embd] upload staging
    // Per-layer host page-table staging [n_layer][B][max_blocks]: each
    // layer's async H2D must read its own slice until the step's final sync.
    unsigned *hkt, *hvt;
};

// Staging helpers (gpu_batch_stage.c).
int gpu_paged_batch_stage_inputs(GpuPagedBatch *b, QwModel *m,
                                 const int *tokens, const int *pos, int B);
// Pack row page tables and upload them for layer `il`.
int gpu_paged_batch_stage_tables(GpuPagedBatch *b, QwGpuState *const *S,
                                 int il);
// Final output norm, LM head, argmax and logits read-back. Does not sync.
int gpu_paged_batch_read_head(GpuPagedBatch *b, QwModel *m, QwGpu *G,
                              int with_head, float *logits, int *argmax);

#endif
