// gemma4.h — Gemma 4 (gemma4) text backbone description and GGUF loader.
//
// Gemma 4 mixes sliding-window and full attention layers, shares K/V between
// late layers, and adds a per-layer embedding (PLE) branch.  This module owns
// the architecture-specific tensor layout; forward/state code lives in
// forward_gemma4.c so the Qwen3.5 path stays untouched.
#ifndef KLLM_GEMMA4_H
#define KLLM_GEMMA4_H

#include "gguf.h"
#include "qfmt.h"

#define GM4_MAX_LAYER 64

typedef struct {
    int n_embd, n_layer, n_vocab;
    int n_head, n_head_kv;
    int head_dim_full, head_dim_swa;
    int n_rot_full, n_rot_swa;
    int n_ff_default;
    int n_swa;                 // sliding-window width (tokens)
    int n_embd_per_layer;      // PLE width
    int n_kv_shared;           // trailing layers that reuse earlier K/V
    int n_kv_from_start;       // layers [0,n_kv_from_start) own K/V
    int ctx_train;
    float eps;
    float freq_base_full, freq_base_swa;
    float final_logit_softcapping;
} Gm4Hparams;

typedef struct {
    int is_swa;                // 1 = sliding window, 0 = full attention
    int has_kv;                // 1 = this layer writes its own K/V
    int kv_source;             // for a shared layer: producer layer index
    int n_ff;
    int head_dim, n_rot;

    QTensor wq, wk, wv, wo;
    float *attn_norm;
    float *attn_post_norm;
    float *q_norm, *k_norm;

    QTensor ffn_gate, ffn_up, ffn_down;
    float *ffn_norm, *ffn_post_norm;

    QTensor ple_inp_gate, ple_proj;
    float *ple_post_norm;

    float out_scale;           // layer_output_scale (1.0 when absent)
    int has_out_scale;
} Gm4Layer;

typedef struct {
    Gm4Hparams hp;
    QTensor tok_embd;          // [n_embd, n_vocab], also the tied LM head
    QTensor ple_tok_embd;      // [n_embd_per_layer*n_layer, n_vocab]
    QTensor ple_model_proj;    // [n_embd, n_embd_per_layer*n_layer]
    float *ple_proj_norm;      // [n_embd_per_layer]
    float *output_norm;        // [n_embd]
    float *rope_freqs;         // [head_dim_full/2] proportional-RoPE clamp table
    Gm4Layer layers[GM4_MAX_LAYER];
    QTensor scratch;           // loader scratch, released after load
    GgufFile gguf;             // owns the mmap'd file data
} Gm4Model;

// 0 on success. Rejects any file whose general.architecture is not "gemma4".
int  gemma4_load(Gm4Model *m, const char *path);
void gemma4_free(Gm4Model *m);

// True when `path` names a gemma4 GGUF (reads only the header). Returns 1/0;
// -1 when the file cannot be opened.
int  gemma4_is_model(const char *path);

// Dequantize one token row of the base / per-layer embedding table.
void gemma4_embed_row(const Gm4Model *m, int token, float *out);
void gemma4_ple_row(const Gm4Model *m, int token, float *out);

// ---- CPU inference -------------------------------------------------------
typedef struct Gm4State Gm4State;

// Per-session KV cache and scratch buffers. `max_t` is the number of tokens
// the cache holds (1 <= max_t).
Gm4State *gemma4_state_new(const Gm4Model *m, int max_t);
void      gemma4_state_free(Gm4State *s);
void      gemma4_state_reset(Gm4State *s);

// Run one token at position `pos` (0-based). K/V for owner layers is written
// at `pos`; shared layers read their source layer's cache. When `logits` is
// non-NULL the final norm, tied LM head and softcap are applied and
// n_vocab floats are written. Returns 0 on success.
int gemma4_forward(const Gm4Model *m, Gm4State *s, int token, int pos, float *logits);
// Run one supplied embedding row (n_embd floats) at `pos`, unscaled, with the
// token-0 per-layer embedding and sequential positions. Returns 0 on success.
int gemma4_forward_embd(const Gm4Model *m, Gm4State *s, const float *embd,
                        int pos, float *logits);

#endif
