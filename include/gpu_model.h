// gpu_model.h — resident GPU copy of the weights and the per-session state.
#ifndef KLLM_GPU_MODEL_H
#define KLLM_GPU_MODEL_H

#include "model.h"
#include "gpu.h"
#include "kv_pool.h"

#define QW_STREAM_SLOTS 2
#define QW_STREAM_MAX_ITEMS 8

// One big matrix of a streamed layer: host pointers refer to the model's
// existing weight buffers (plus a small packed-scales buffer for (scale,min)
// formats), and are copied into [soff, soff+sbytes) + [qoff, qoff+qbytes) of
// whichever VRAM slot is active for the layer.
typedef struct {
    GpuTensor *t;
    const void *s_host;
    const void *q_host;
    void *owned_s;                 // packed (scale,min) pairs, or NULL
    unsigned char s_pinned;
    size_t soff, qoff;
    size_t sbytes, qbytes;
    int has_s;
} QwStreamItem;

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
    int streamed;                       // matrices live in host weights + VRAM slot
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
    int il1;                           // one past the last resident layer
    int dev_slot;                      // logical device slot owning this upload
    int has_head;                      // LM head / output norm uploaded here
    int ffn_batch_ok;                  // narrow batch width is profitable
    int core_mode;                     // attention/GDN of every layer resident,
                                       // FFN only where ffn_ready is set
    int ffn_all;                       // every layer's FFN resident (graphs usable)
    int max_m, max_k;
    int full_ready;                    // set when the whole chain is resident

    // ---- host-RAM layer streaming (qw_gpu_new_stream) ---------------------
    // Layers [stream_from, n_layer) keep their big matrices in the model's
    // host weight buffers and copy them from there into one of
    // QW_STREAM_SLOTS VRAM slots before use; norms and other small f32
    // vectors stay resident. One forward pass at a time may use a weights
    // handle (all sessions are serialized by the process), so the
    // double-buffer state lives here.
    int stream_from;                   // == n_layer when nothing is streamed
    int streamed;                      // 1 when at least one layer is streamed
    size_t stream_slot_bytes;          // largest layer pack copied into a slot
    unsigned long long d_stream_slot[QW_STREAM_SLOTS];
    size_t stream_host_bytes[QW_MAX_LAYER];   // logical slot bytes per layer
    int stream_items_n[QW_MAX_LAYER];
    QwStreamItem stream_items[QW_MAX_LAYER][QW_STREAM_MAX_ITEMS];
    void *stream_copy;                 // non-blocking H2D prefetch stream
    void *stream_ready[QW_STREAM_SLOTS];   // copy -> compute: slot filled
    void *stream_used[QW_STREAM_SLOTS];    // compute -> copy: slot free
    int stream_used_valid[QW_STREAM_SLOTS];
    int stream_prefetch_il;            // layer already prefetched, or -1
    int stream_prefetch_slot;
    unsigned long long stream_bytes_moved;
    unsigned long long stream_copies;
} QwGpu;

// Shared pool arena for several paged sequences (batch/fork). Each full
// attention layer has one K/V device pool; per-sequence page tables live in
// the owning QwGpuState. Pages are reference counted by KvPool, so forked
// sequences share full pages and copy-on-write their partial tail.
// Arena capacity covers up to QW_PAGED_SHARE_SEQS concurrent sequences (batch
// rows or forks), each bounded by the per-sequence page-table limit max_blocks.
#define QW_PAGED_SHARE_SEQS 8
typedef struct QwGpuPagedShare {
    int n_layer;
    int bpb, max_blocks, kind;
    int pool_blocks;            // total pages in each arena (>= max_blocks)
    size_t row_bytes;
    KvPool *kpool[QW_MAX_LAYER];
    KvPool *vpool[QW_MAX_LAYER];
} QwGpuPagedShare;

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
    // Paged KV cache (opt-in KLLM_PAGED=1): per full-attention layer one GPU
    // page pool per K/V plus the sequence table and its device copy. When
    // `paged` is set the dense KV buffers above stay zero.
    int paged;
    int paged_kind;                              // 0 = f32 rows, 1 = packed q8
    int paged_bpb;                               // tokens per page
    int paged_max_blocks;
    int paged_len;                               // live tokens reserved in KvSeq
    KvPool *kpool[QW_MAX_LAYER];
    KvPool *vpool[QW_MAX_LAYER];
    KvSeq  *kseq[QW_MAX_LAYER];
    KvSeq  *vseq[QW_MAX_LAYER];
    unsigned long long d_ktbl[QW_MAX_LAYER];
    unsigned long long d_vtbl[QW_MAX_LAYER];
    QwGpuPagedShare *paged_share;              // borrowed pools (batch/fork)
    unsigned long long d_scores;                // batched decode score stage (attn_ng*n_head*max_t)
    unsigned long long d_pos;                   // current position (device scalar)
    unsigned long long d_mpos;                  // (t, h, w) mrope positions on device
    int max_t;
    int attn_ng;                                 // query rows the score scratch can hold
    int kv_chunk;                                // keys per split-K block (prefill)
    int kv_nchunk;                               // chunks per head at max_t (prefill)
    int kv_dchunk;                               // keys per split-K block (decode)
    int kv_ndchunk;                              // chunks per head at max_t (decode)

    // per-token scratch (persistent, reused every layer)
    unsigned long long d_x, d_xn, d_attn, d_qkv_raw, d_qkv, d_z, d_out;
    unsigned long long d_k, d_v;              // attention K/V projections (n_head_kv*head_dim)
    unsigned long long d_fg, d_fu, d_decay, d_bt, d_logits;
    unsigned long long d_arg_val, d_arg_idx;   // LM-head argmax on device

    int n_layer;
    int dev_slot;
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
// Host-RAM streaming: layers [0, resident_layers) live fully in VRAM, layers
// [resident_layers, n_layer) run on the GPU too but their big matrices stay in
// the model's host weight buffers and are prefetched layer-by-layer into two
// VRAM slots (double buffering: the next layer copies while the current one
// computes). resident_layers >= n_layer is equivalent to qw_gpu_new().
QwGpu *qw_gpu_new_stream(QwModel *m, int max_t, int resident_layers);
// Release the host copies of layers whose weights now live only on the GPU
// (all resident layers; streamed layers keep their host source). Call after
// the state probe succeeds so a failed GPU plan can still fall back to CPU.
void qw_gpu_release_host(QwModel *m, const QwGpu *g);
// Layer split: layers [il0, il1) live on device slot `dev_slot`. Only the
// stage that owns the LM head uploads token_embd/output/output_norm; every
// stage uploads its own layer weights, norms and the RoPE table.
QwGpu *qw_gpu_new_range(QwModel *m, int max_t, int il0, int il1,
                        int dev_slot, int has_head);
// Select a weights handle's device slot/context on the calling thread.
int    qw_gpu_select(const QwGpu *g);
// Streaming hooks used by the decode/prefill layer loops (no-ops when no
// layers are streamed): pass_begin before the layer loop, layer_begin before
// a layer's kernels, layer_end after they are enqueued.
void   qw_gpu_stream_pass_begin(QwGpu *g);
void   qw_gpu_stream_layer_begin(QwGpu *g, int il);
void   qw_gpu_stream_layer_end(QwGpu *g, int il);
int    qw_gpu_stream_pack_layer(QwGpu *g, int il, GpuTensor **mats,
                                QTensor **srcs, const char **names, int n);
// Exact slot bytes a streamed layer needs (the packed big matrices, without
// KV/state/norms). Mirrors qw_gpu_stream_pack_layer() so the planner sizes
// the VRAM slots from the same layout.
size_t qw_gpu_stream_layer_bytes(const QwModel *m, int il);
int    qw_gpu_stream_init(QwGpu *g);
void   qw_gpu_stream_free(QwGpu *g);
// Exact device bytes for the resident shared buffers and for one layer, using
// the same layout gpu_upload() allocates. The loader plans the CPU/GPU split
// from these instead of averaging GGUF file bytes (see gpu_model.c).
size_t qw_gpu_shared_bytes(const QwModel *m, int max_t);
// Shared bytes one split stage needs: `has_head` false leaves out the LM head
// / output norm, which only the last stage uploads.
size_t qw_gpu_stage_shared_bytes(const QwModel *m, int max_t, int has_head);
size_t qw_gpu_layer_bytes(const QwModel *m, int il, int max_t);
size_t qw_gpu_layer_core_bytes(const QwModel *m, int il, int max_t);
size_t qw_gpu_layer_ffn_bytes(const QwModel *m, int il, int max_t);
// Device bytes one session's state costs after the weights are resident: KV
// caches, GDN/conv state, scores, position and the per-token scratch. Assumes
// every layer is resident (the full-offload case); a partial split is smaller.
size_t qw_gpu_state_bytes(const QwModel *m, int max_t);
// State bytes for a contiguous layer range [il0, il1); a split stage owns
// only its layers' KV/recurrent buffers plus the common scratch. This is the
// planning form: it assumes a full resident plan and decides paged vs dense
// from the environment alone.
size_t qw_gpu_state_range_bytes(const QwModel *m, int il0, int il1, int max_t);
// The same accounting for an already uploaded weights handle. Pass the real
// QwGpu so a streamed/partial plan that falls back to the dense KV cache is
// not charged the paged pool size.
size_t qw_gpu_state_plan_bytes(const QwModel *m, const QwGpu *w,
                               int il0, int il1, int max_t);
void   qw_gpu_free(QwGpu *g);

// Allocate one session's state against a weights handle. max_t == 0 or larger
// than the weights' context uses the weights' rope/context bound; a smaller
// value gives the session its own shorter KV cache and score scratch (the
// RoPE table is shared and sized for the model, which covers any smaller
// context). Each live session needs its own state; the weights stay shared.
QwGpuState *qw_gpu_state_new(const QwModel *m, const QwGpu *w, int max_t);
// Shared-pool paged state: all sequences in a batch/fork borrow the same
// device page arenas (QwGpuPagedShare) and start with empty page tables.
int  qw_gpu_paged_kind(const QwModel *m, const QwGpu *w, int *kind_out);
QwGpuPagedShare *qw_gpu_paged_share_new(const QwModel *m, const QwGpu *w,
                                        int max_blocks, int *kind_out);
void             qw_gpu_paged_share_free(QwGpuPagedShare *sh);
QwGpuState *qw_gpu_state_new_shared(const QwModel *m, const QwGpu *w,
                                    int max_t, QwGpuPagedShare *sh);
void        qw_gpu_state_sync_tables(QwGpuState *s);
int         qw_gpu_state_reserve(QwGpuState *s, int n_tokens);
int         qw_gpu_state_clone_prefix(QwGpuState *dst, const QwGpuState *src,
                                      const QwModel *m);
void        qw_gpu_state_free(QwGpuState *s);

// Zero the recurrent state (conv ring + delta-net state) for a new sequence.
void   qw_gpu_state_reset(QwGpuState *s, const QwModel *m);

// y = W x on the GPU (falls back to the CPU path if W is F32/not resident).
void   qw_gemv_gpu(QwGpu *g, GpuTensor *t, const float *x, float *y);

#endif
