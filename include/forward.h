#ifndef KLLM_FORWARD_H
#define KLLM_FORWARD_H
#include "model.h"
#include "gpu_model.h"

typedef struct QwState QwState;
QwState *qw_state_new(const QwModel *m, int max_t);
void     qw_state_free(QwState *s, const QwModel *m);
void     qw_forward(QwModel *m, QwState *st, int token, int pos, float *logits);
// Same graph, but all quantized matmuls run on the GPU when `g` is non-NULL.
// `g` holds the shared weights; `s` is this session's device state.
void     qw_forward_gpu(QwModel *m, QwState *st, QwGpu *g, QwGpuState *s,
                        int token, int pos, float *logits);
// Prefill step: identical to qw_forward_gpu but skips the LM head (no logits).
void     qw_forward_gpu_prefill(QwModel *m, QwState *st, QwGpu *g, QwGpuState *s,
                                int token, int pos);
// Chunked prefill: feeds `n` tokens at [pos0, pos0+n), batching the quantized
// projections over up to 4 tokens. Sequential state (conv/GDN/attention) is
// still applied in order, so the result matches the per-token path.
void     qw_forward_gpu_prefill_batch(QwModel *m, QwState *st, QwGpu *g, QwGpuState *s,
                                      const int *tokens, int n, int pos0);
// Greedy decode step: the argmax runs on the device, only 4 bytes come back.
int      qw_forward_gpu_greedy(QwModel *m, QwState *st, QwGpu *g, QwGpuState *s,
                               int token, int pos);

// Partial offload: the CPU has already produced the hidden state after layer
// g->il0-1. These upload `x` and run the resident suffix plus the LM head.
void     qw_forward_gpu_suffix(QwModel *m, QwGpu *g, QwGpuState *s,
                               const float *x, int pos, float *logits);
void     qw_forward_gpu_suffix_prefill(QwModel *m, QwGpu *g, QwGpuState *s,
                                       const float *x, int pos);
// Same suffix handoff for an image-pad row: layers with imrope read the
// explicit (t,h,w) positions instead of the scalar text position.
void     qw_forward_gpu_suffix_mrope(QwModel *m, QwGpu *g, QwGpuState *s,
                                     const float *x, int pos, const int mpos[3],
                                     float *logits);
void     qw_forward_gpu_suffix_mrope_prefill(QwModel *m, QwGpu *g, QwGpuState *s,
                                             const float *x, int pos,
                                             const int mpos[3]);
// Batched hybrid prefill: `n` CPU-prefix hidden states (row-major, n_embd each)
// are uploaded together and the resident GPU suffix runs them B at a time.
void     qw_forward_gpu_suffix_prefill_batch(QwModel *m, QwGpu *g, QwGpuState *s,
                                             const float *hx, int pos0, int n);
// Same batched suffix handoff for supplied image embeddings carrying per-token
// (t,h,w) mrope positions (mpos is n rows of 3 ints; NULL uses text positions).
void     qw_forward_gpu_suffix_mrope_prefill_batch(QwModel *m, QwGpu *g,
                                                   QwGpuState *s, const float *hx,
                                                   const int *mpos, int pos0, int n);
// Batched full-GPU prefill of supplied embedding rows with mrope positions.
void     qw_forward_gpu_embd_prefill_batch(QwModel *m, QwGpu *g, QwGpuState *s,
                                           const float *embd, const int *mpos,
                                           int pos0, int n);
// Embedding helpers: run the whole stack and copy the unnormalised last hidden
// state of every token to hout (n rows of n_embd). Return 0 on success.
int      qw_forward_gpu_hidden_batch(QwModel *m, QwGpu *g, QwGpuState *s,
                                     const int *tokens, int n, int pos0, float *hout);
int      qw_forward_gpu_suffix_hidden_batch(QwModel *m, QwGpu *g, QwGpuState *s,
                                            const float *hx, int pos0, int n,
                                            float *hout);
int      qw_forward_gpu_suffix_greedy(QwModel *m, QwGpu *g, QwGpuState *s,
                                      const float *x, int pos);

// Run layers [0, il_end) on the CPU and copy the resulting hidden state to
// out_x (before the final norm). Used by the CPU/GPU split forward.
size_t   qw_state_layer_bytes(const QwModel *m, int il, int n, size_t *rec, size_t *kv);
void     qw_state_copy_out(QwState *st, const QwModel *m, int il, int n,
                           unsigned char *rec, unsigned char *kv);
void     qw_state_copy_in(QwState *st, const QwModel *m, int il, int n,
                          const unsigned char *rec, const unsigned char *kv);
void     qw_forward_cpu_part(QwModel *m, QwState *st, int token, int pos,
                             float *out_x, int il_end);
// Same CPU prefix for a supplied embedding row (hybrid vision input).
void     qw_forward_cpu_part_embd(QwModel *m, QwState *st, const float *embd,
                                  const int *mpos, int pos, float *out_x, int il_end);
// Batched prefix for hybrid prefill: B tokens at pos0..pos0+B-1, hidden states
// written to out_x (B rows). Projections share one weight pass.
void     qw_forward_cpu_part_batch(QwModel *m, QwState *st, const int *tokens,
                                   int B, int pos0, float *out_x, int il_end);
// Same batched CPU prefix for supplied embedding rows with per-token (t,h,w)
// mrope positions (mpos may be NULL for plain positions).
void     qw_forward_cpu_part_batch_embd(QwModel *m, QwState *st,
                                        const float *embd, const int *mpos,
                                        int B, int pos0, float *out_x,
                                        int il_end);
// Result of qw_forward_cpu_part2: the merged hidden state (the row copied to
// out_x) and the attention/GDN branch output added into it.
typedef struct { float *x, *attn; } QwPart2Out;
// Same graph as qw_forward_cpu_part, but also hands back `attn` (tthe
// attention or linear-attention output of the last layer) so a test can tell
// which branch diverged first.
void     qw_forward_cpu_part2(QwModel *m, QwState *st, int token, int pos,
                              float *out_x, int il_end, QwPart2Out *o2);
void     qw_forward_cpu_part_batch2(QwModel *m, QwState *st, const int *tokens,
                                    int B, int pos0, float *out_x, int il_end,
                                    QwPart2Out *o2);

// Feed a precomputed embedding at `pos` instead of the token embedding. `mpos`
// is the (t, h, w) mrope position triple, or NULL for (pos, pos, pos). Used by
// the vision path: image tokens carry patch positions.
void     qw_forward_embd(QwModel *m, QwState *st, const float *embd, int pos,
                         const int *mpos, float *logits);
// Device counterpart: feed one supplied embedding row at (t,h,w) mrope
// positions through the layers of `g` ([il0, il1), or the suffix of a hybrid
// model). `prefill` skips the LM head.
void     qw_forward_gpu_embd(QwModel *m, QwGpu *g, QwGpuState *s, const float *embd,
                             int pos, const int mpos[3], float *logits);
void     qw_forward_gpu_embd_prefill(QwModel *m, QwGpu *g, QwGpuState *s,
                                     const float *embd, int pos, const int mpos[3]);
// Clear the recurrent state (conv ring + delta-net state) for a fresh sequence.
void     qw_state_reset(QwState *s, const QwModel *m);

// One decode step of a full-attention layer (norm+rope+softmax+gating), given
// the already-projected q/k/v. Writes n_head*head_dim values to `out`.
void     qw_attn_decode(QwModel *m, QwState *st, int il, int pos,
                        const float *qg, const float *kk, const float *vv, float *out);

#endif
