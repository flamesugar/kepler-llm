// model.h — qwen35 model description and loader (architecture-agnostic pieces
// live in qfmt/gguf; this file knows Qwen3.5's tensor naming and GDN layout).
#ifndef KLLM_MODEL_H
#define KLLM_MODEL_H

#include "gguf.h"
#include "qfmt.h"

#define QW_MAX_LAYER 80

// Attention output gate activation: Qwen3.5 uses sigmoid, Qwen3.8-27B uses
// swish (x * sigmoid(x)). The value comes from <arch>.output_gate_type.
enum { QW_GATE_SIGMOID = 0, QW_GATE_SWISH = 1 };

typedef struct {
    int n_embd, n_layer, n_layer_all, n_ff;
    int n_head, n_head_kv, head_dim;      // full attention
    int n_rot, rope_sections[4];
    int imrope;           // interleaved mrope: sections split n_rot/2 into t/h/w
    int output_gate_type; // QW_GATE_SIGMOID or QW_GATE_SWISH
    float freq_base, eps;
    int n_vocab;
    int ctx_train;        // model's context_length (0 = unknown)

    // gated delta net
    int ssm_conv_kernel;   // 4
    int ssm_d_inner;       // 2048
    int ssm_d_state;       // 128
    int ssm_dt_rank;       // 16
    int ssm_n_group;       // 16
    int full_attn_interval; // 4
} QwHparams;

typedef struct {
    int is_recr;                 // 1 = gated delta net, 0 = full attention

    float *attn_norm;            // [n_embd]
    float *post_attention_norm;  // [n_embd]

    // gated delta net
    QTensor wqkv;                // [n_embd, 6144]
    QTensor wgate;               // [n_embd, 2048]
    float  *conv1d;              // [4][6144]
    float  *conv1d_t;            // [4][6144] transposed: [k][c], vector-friendly
    float  *ssm_dt, *ssm_a;      // [16]
    // ssm_alpha/ssm_beta are stored fused and adjacent, so a single 2*rank
    // wide tensor can address both.
    QTensor w_ba;                // [n_embd, 2*rank]
    float  *ssm_norm;            // [128]
    QTensor w_ssm_out;           // [2048, n_embd]

    // full attention
    QTensor wq, wk, wv, wo;      // [n_embd,4096] q rows then gate rows,
                                 //   [n_embd,512]x2, [2048,n_embd]
    float *q_norm, *k_norm;      // [256]

    // ffn
    QTensor w_ffn_gate, w_ffn_up, w_ffn_down;
} QwLayer;

// QwModel.gq_wq[il] is one array of QW_OWN_SLOTS QTensor slots per layer and is
// the *only* owner of the layer's heap-backed tensors: QwLayer keeps shallow
// copies (alias) so the forward path can write L->wqkv, and qw_free() releases
// the slots exactly once.  This keeps a tensor's buffers alive until the layer
// that uses them is freed, no matter what the loader repacks next.
enum {
    QW_OWN_Q = 0, QW_OWN_K, QW_OWN_V, QW_OWN_O,        // full attention
    QW_OWN_QKV, QW_OWN_GATE, QW_OWN_BA, QW_OWN_SSM_OUT, // gated delta net
    QW_OWN_FFN_GATE, QW_OWN_FFN_UP, QW_OWN_FFN_DOWN,
    QW_OWN_SLOTS
};

typedef struct {
    QwHparams hp;
    float  *tok_embd_f32;   // dequantized row cache is expensive; keep tensor
    QTensor **gq_wq;         // [n_layer] x QW_OWN_SLOTS owned matrices
    // Loader slot for one repacked tensor. Ownership moves out of it into a
    // destination in the same call and the slot is cleared; keeping it in the
    // model (rather than a file-static) makes its lifetime explicit and lets
    // qw_free() release a partial load.
    QTensor scratch;
    QTensor tok_embd;       // [n_embd, n_vocab] (Q6_K usually)
    QTensor output;         // untied LM head [n_embd, n_vocab], optional
    int     has_output;     // 1 when output.weight is present and distinct
    float  *output_norm;    // [n_embd]
    QwLayer layers[QW_MAX_LAYER];
    GgufFile gguf;          // owns the mmap'd file data
} QwModel;

// Load hparams + repack all weights into internal layouts. Returns 0 on success.
int qw_load(QwModel *m, const char *path);
void qw_free(QwModel *m);
void qw_dump_wq_rows(QwModel *m, int il);   // KLLM_DUMP_WQ diagnostics

// Release the host copy of every matrix weight of layer `il` once the layer
// lives on the GPU. Format/shape metadata stays, so planning and the batch
// heuristic still see the same values; the pointer fields become NULL and
// qw_free() turns into a no-op for these tensors.
void qw_layer_drop_host(QwModel *m, int il);

// Read one (dequantized) row of the token embedding into out[n_embd].
void qw_embed_row(const QwModel *m, int token, float *out);

// Matrix used for the LM head: output.weight when untied, else token_embd.
const QTensor *qw_head_matrix(const QwModel *m);

#endif
