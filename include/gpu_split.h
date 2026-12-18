// gpu_split.h — layer-split (pipeline-parallel) forward across device slots.
//
// The model's layers are partitioned into contiguous ranges, one QwGpu per
// stage, each living in its own CUDA context (device slot). Stages exchange
// only the hidden state of the token batch. Decode runs one token through the
// stages in order; prefill batches rows and hands the hidden block from stage
// to stage. The LM head and the final logits live on the last stage only.
#ifndef KLLM_GPU_SPLIT_H
#define KLLM_GPU_SPLIT_H

#include "gpu_model.h"

typedef struct GpuSplit GpuSplit;

// Borrows the stage weight handles and session states; the caller owns those.
// `stages[0..n-1]` and `states[0..n-1]` must cover contiguous layer ranges in
// order, with `stages[i]->dev_slot` distinct per concurrently running stage.
GpuSplit *gpu_split_new(const QwModel *m, int n_stages, QwGpu **stages,
                        QwGpuState **states);
void gpu_split_free(GpuSplit *s);

// One token through all stages. With `with_head` the last stage also runs the
// LM head and fills `logits`; without it only the session state advances.
int gpu_split_step(GpuSplit *s, int token, int pos, float *logits, int with_head);
// Same handoff with a supplied embedding row and explicit (t,h,w) mrope
// positions at the first stage (vision pads).
int gpu_split_step_embd(GpuSplit *s, const float *embd, int pos,
                        const int mpos[3], float *logits, int with_head);

// Prompt prefill without the LM head: tokens [0, n) at positions pos0.. .
int gpu_split_prefill(GpuSplit *s, const int *tokens, int n, int pos0);

// Embedding helper: last hidden state of every token (before the final norm),
// written as n rows of n_embd floats to `out`.
int gpu_split_embed(GpuSplit *s, const int *tokens, int n, int pos0, float *out);

#endif
