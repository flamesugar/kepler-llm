// gpu_model.h — resident GPU copy of the weights and the per-session state.
#ifndef KLLM_GPU_MODEL_H
#define KLLM_GPU_MODEL_H

#include "model.h"
#include "gpu.h"

// Per-layer weights kept on the device. Per-sequence buffers live in
// QwGpuState, so one weights handle can be shared by every session.
typedef struct {
    GpuTensor wqkv, wgate, w_ssm_out;
    GpuTensor wq, wk, wv, wo;
    GpuTensor w_ffn_gate, w_ffn_up, w_ffn_down;

    // small F32 weights kept on the device for the fused forward
    unsigned long long d_attn_norm, d_post_norm;
    unsigned long long d_ssm_norm, d_conv1d, d_w_alpha, d_w_beta, d_dt, d_ssm_a;
    unsigned long long d_q_norm, d_k_norm;
    int ready;                          // attention/GDN part is resident
    int ffn_ready;                      // FFN matrices are resident too
} QwGpuLayer;

// Uploaded once per model and shared by every session. Holds no per-sequence
// KV/GDN/conv state, scratch, position or CUDA graphs.
typedef struct {
    GpuTensor tok_embd;
    GpuTensor out_head;                 // untied LM head, only if m->has_output
    int has_output;
    QwGpuLayer layers[QW_MAX_LAYER];
    unsigned long long d_output_norm;
    unsigned long long d_rope;                  // [max_t][n_rot] cos|sin table
    int kv_ktype, kv_vtype;                      // 0=f16, 1=q8, 2=q4 V, 3=q6 K+V

    int max_t;                          // rope table rows (model context)
    int n_layer;
    int il0;                           // first layer resident on the GPU (0 = all)
    int core_mode;                     // attention/GDN of every layer resident,
                                       // FFN only where ffn_ready is set
    int ffn_all;                       // every layer's FFN resident (graphs usable)
    int max_m, max_k;
    int full_ready;                    // set when the whole chain is resident
} QwGpu;

// One session's device state: KV caches, recurrent/conv state, position,
// split-K scratch, the per-token scratch and this session's captured graphs.
typedef struct {
    void   *gdn_state[QW_MAX_LAYER];   // resident delta-net state per recurrent layer
    unsigned long long d_conv_state[QW_MAX_LAYER]; // conv ring per recurrent layer
    unsigned long long d_kcache[QW_MAX_LAYER];
    unsigned long long d_vcache[QW_MAX_LAYER];
    unsigned long long d_kscale[QW_MAX_LAYER];   // f32 per (token,kv head[,block])
    unsigned long long d_vscale[QW_MAX_LAYER];   // f32 per (token,kv head[,block])
    unsigned long long d_apart[QW_MAX_LAYER];    // split-K partial outputs
    unsigned long long d_aml[QW_MAX_LAYER];      // split-K partial (m, l)
    unsigned long long d_scores;                // batched decode score stage (attn_ng*n_head*max_t)
    unsigned long long d_pos;                   // current position (device scalar)
    int max_t;
    int attn_ng;                                 // query rows the score scratch can hold
    int kv_chunk;                                // keys per split-K block
    int kv_nchunk;                               // chunks per head at max_t

    // per-token scratch (persistent, reused every layer)
    unsigned long long d_x, d_xn, d_attn, d_qkv_raw, d_qkv, d_z, d_out;
    unsigned long long d_k, d_v;              // attention K/V projections (n_head_kv*head_dim)
    unsigned long long d_fg, d_fu, d_decay, d_bt, d_logits;
    unsigned long long d_arg_val, d_arg_idx;   // LM-head argmax on device

    int n_layer;
    GpuGraphSet graphs;                // captured decode/prefill nodes for this state
} QwGpuState;

// Upload every quantized weight. Returns NULL on failure (gpu_last_error()).
QwGpu *qw_gpu_new(QwModel *m, int max_t);
// Partial offload: keep only layers [il0, n_layer) resident on the GPU. The
// LM head and the token embedding still live on the device, so the suffix can
// finish a token without another host round trip.
QwGpu *qw_gpu_new_layers(QwModel *m, int max_t, int il0);
// Priority offload: keep the attention/GDN/norm part of every layer resident
// and put each layer's FFN on the device only when ffn_gpu[il] is non-zero.
// The forward runs the FFN of the remaining layers on the CPU, so the model
// can use VRAM for the parts that need to stay together instead of losing a
// whole suffix of layers to one oversized FFN.
QwGpu *qw_gpu_new_core(QwModel *m, int max_t, const unsigned char *ffn_gpu);
// Exact device bytes for the resident shared buffers and for one layer, using
// the same layout gpu_upload() allocates. The loader plans the CPU/GPU split
// from these instead of averaging GGUF file bytes (see gpu_model.c).
size_t qw_gpu_shared_bytes(const QwModel *m, int max_t);
size_t qw_gpu_layer_bytes(const QwModel *m, int il, int max_t);
size_t qw_gpu_layer_core_bytes(const QwModel *m, int il, int max_t);
size_t qw_gpu_layer_ffn_bytes(const QwModel *m, int il, int max_t);
// Device bytes one session's state costs after the weights are resident: KV
// caches, GDN/conv state, scores, position and the per-token scratch. Assumes
// every layer is resident (the full-offload case); a partial split is smaller.
size_t qw_gpu_state_bytes(const QwModel *m, int max_t);
void   qw_gpu_free(QwGpu *g);

// Allocate one session's state against a weights handle. max_t == 0 or larger
// than the weights' context uses the weights' rope/context bound; a smaller
// value gives the session its own shorter KV cache and score scratch (the
// RoPE table is shared and sized for the model, which covers any smaller
// context). Each live session needs its own state; the weights stay shared.
QwGpuState *qw_gpu_state_new(const QwModel *m, const QwGpu *w, int max_t);
void        qw_gpu_state_free(QwGpuState *s);

// Zero the recurrent state (conv ring + delta-net state) for a new sequence.
void   qw_gpu_state_reset(QwGpuState *s, const QwModel *m);

// y = W x on the GPU (falls back to the CPU path if W is F32/not resident).
void   qw_gemv_gpu(QwGpu *g, GpuTensor *t, const float *x, float *y);

#endif
