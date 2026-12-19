// gpu_batch.h — B-sequence paged GPU batch forward (one token per sequence).
//
// Each sequence owns its QwGpuState (page tables, recurrent/conv state,
// history) and all of them borrow one QwGpuPagedShare arena. Projections and
// the paged attention prep/read run batched across the rows; the recurrent
// GDN/conv steps use each row's own device state so sequences stay isolated.
#ifndef KLLM_GPU_BATCH_H
#define KLLM_GPU_BATCH_H

#include "gpu_model.h"

#define GPU_PAGED_BATCH_MAX 8

typedef struct GpuPagedBatch GpuPagedBatch;

GpuPagedBatch *gpu_paged_batch_new(QwModel *m, QwGpu *G,
                                   QwGpuState *const *S, int B,
                                   int max_blocks);
void gpu_paged_batch_free(GpuPagedBatch *b);
// Feed tokens[j] at pos[j] for every sequence. Requires B <= GPU_PAGED_BATCH_MAX
// and all states in the same paged-share arenas; each state's KV must already
// cover [0, pos[j]) (batch/step appends at pos[j]). `logits` is row-major
// [B][n_vocab] when with_head; `argmax` receives B token ids when non-NULL.
int gpu_paged_batch_step(GpuPagedBatch *b, QwModel *m, QwGpu *G,
                         QwGpuState *const *S, const int *tokens,
                         const int *pos, int B, int with_head,
                         float *logits, int *argmax);

#endif
