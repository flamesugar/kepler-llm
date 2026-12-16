// gpu_model.h — resident GPU copy of the weights and the per-token buffers.
#ifndef KLLM_GPU_MODEL_H
#define KLLM_GPU_MODEL_H

#include "model.h"
#include "gpu.h"

typedef struct {
    GpuTensor wqkv, wgate, w_ssm_out;
    GpuTensor wq, wk, wv, wo;
    GpuTensor w_ffn_gate, w_ffn_up, w_ffn_down;

    // small F32 weights kept on the device for the fused forward
    unsigned long long d_attn_norm, d_post_norm;
    unsigned long long d_ssm_norm, d_conv1d, d_w_alpha, d_w_beta, d_dt, d_ssm_a;
    unsigned long long d_q_norm, d_k_norm;
    unsigned long long d_conv_state;   // ring of (kernel-1) tokens
    int ready;                          // attention/GDN part is resident
    int ffn_ready;                      // FFN matrices are resident too
} QwGpuLayer;

typedef struct {
    GpuTensor tok_embd;
    GpuTensor out_head;                 // untied LM head, only if m->has_output
    int has_output;
    QwGpuLayer layers[QW_MAX_LAYER];
    void   *gdn_state[QW_MAX_LAYER];   // resident delta-net state per recurrent layer
    unsigned long long d_output_norm;
    unsigned long long d_rope;                  // [max_t][n_rot] cos|sin table
    unsigned long long d_kcache[QW_MAX_LAYER];
    unsigned long long d_vcache[QW_MAX_LAYER];
    unsigned long long d_kscale[QW_MAX_LAYER];   // f32 per (token,kv head[,block])
    unsigned long long d_vscale[QW_MAX_LAYER];   // f32 per (token,kv head[,block])
    unsigned long long d_apart[QW_MAX_LAYER];    // split-K partial outputs
    unsigned long long d_aml[QW_MAX_LAYER];      // split-K partial (m, l)
    int kv_ktype, kv_vtype;                      // 0=f16, 1=q8, 2=q4 V, 3=q6 K+V
    int kv_chunk;                                // keys per split-K block
    int kv_nchunk;                               // chunks per head at max_t
    unsigned long long d_scores;                // batched decode score stage (attn_ng*n_head*max_t)
    unsigned long long d_pos;                   // current position (device scalar)
    int max_t;
    int attn_ng;                                 // query rows the score scratch can hold

    // per-token scratch (persistent, reused every layer)
    unsigned long long d_x, d_xn, d_attn, d_qkv_raw, d_qkv, d_z, d_out;
    unsigned long long d_k, d_v;              // attention K/V projections (n_head_kv*head_dim)
    unsigned long long d_fg, d_fu, d_decay, d_bt, d_logits;
    unsigned long long d_arg_val, d_arg_idx;   // LM-head argmax on device

    int n_layer;
    int il0;                           // first layer resident on the GPU (0 = all)
    int il1;                           // exclusive upper bound of layers on this GPU
    int dev_slot;                      // CUDA context slot (0..GPU_MAX_DEVS-1)
    int has_head;                      // 1 if LM head + output_norm live on this GPU
    int core_mode;                     // attention/GDN of every layer resident,
                                       // FFN only where ffn_ready is set
    int ffn_all;                       // every layer's FFN resident (graphs usable)
    int max_m, max_k;
    int full_ready;                    // set when the whole chain is resident
    int owns_weights;                  // 1 = this handle owns the weight tensors
    GpuGraphSet graphs;                // captured decode/prefill nodes for this state
} QwGpu;

// Upload every quantized weight. Returns NULL on failure (gpu_last_error()).
QwGpu *qw_gpu_new(QwModel *m, int max_t);
// Partial offload: keep only layers [il0, n_layer) resident on the GPU. The
// LM head and the token embedding still live on the device, so the suffix can
// finish a token without another host round trip.
QwGpu *qw_gpu_new_layers(QwModel *m, int max_t, int il0);
// Layer-range offload onto a specific CUDA device slot: layers [il0, il1).
// When has_head == 0, LM head and output norm are skipped on this device.
QwGpu *qw_gpu_new_range(QwModel *m, int max_t, int il0, int il1, int dev_slot, int has_head);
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

// Stage 1 split: the handle returned by qw_gpu_new* owns both the weight
// tensors and one session's state. Drop that state to turn it into a
// weights-only template; each live session then gets its own state with
// qw_gpu_clone_state(). A clone shares the weight tensors (same device
// pointers) but allocates KV, recurrent state, scratch and the position
// scalar itself. Free a clone with qw_gpu_free(); it will not touch weights.
void   qw_gpu_drop_state(QwGpu *g);
// max_t == 0 uses the template's context; a smaller value gives the session
// its own shorter KV cache and score scratch (the RoPE table is shared and
// sized for the model, which covers any smaller context).
QwGpu *qw_gpu_clone_state(const QwModel *m, const QwGpu *t, int max_t);

// Zero the recurrent state (conv ring + delta-net state) for a new sequence.
void   qw_gpu_reset(QwGpu *g, const QwModel *m);

// y = W x on the GPU (falls back to the CPU path if W is F32/not resident).
void   qw_gemv_gpu(QwGpu *g, GpuTensor *t, const float *x, float *y);

#endif
