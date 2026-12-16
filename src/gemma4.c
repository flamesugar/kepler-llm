// gemma4.c — load a Gemma 4 GGUF text backbone.
#include "gemma4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int fail(const char *fmt, const char *a, const char *b) {
    fprintf(stderr, "gemma4: ");
    fprintf(stderr, fmt, a, b);
    fprintf(stderr, "\n");
    return -1;
}

static int need_u32(GgufFile *g, const char *key, uint32_t *out, int required) {
    if (gguf_u32(g, key, out) == 0) return 0;
    if (!required) { *out = 0; return 0; }
    return fail("missing metadata %s%s", key, "");
}

static int need_f32(GgufFile *g, const char *key, float *out, int required) {
    if (gguf_f32(g, key, out) == 0) return 0;
    if (!required) { *out = 0; return 0; }
    return fail("missing metadata %s%s", key, "");
}

static float *load_f32(Gm4Model *m, const char *name, size_t n) {
    GgufTensor *t = gguf_find(&m->gguf, name);
    if (!t) { fprintf(stderr, "gemma4: missing tensor %s\n", name); return NULL; }
    if (t->type != GG_F32) {
        fprintf(stderr, "gemma4: %s is not F32 (%u)\n", name, t->type);
        return NULL;
    }
    size_t have = 1;
    for (uint32_t i = 0; i < t->nd; i++) have *= (size_t)t->dims[i];
    if (have < n) {
        fprintf(stderr, "gemma4: %s has %zu values, need %zu\n", name, have, n);
        return NULL;
    }
    float *p = malloc(n * sizeof *p);
    if (!p) return NULL;
    memcpy(p, gguf_tensor_data(&m->gguf, t), n * sizeof *p);
    return p;
}

// Repack a matrix stored as dims [K, M] (GGML order) into a QTensor of M rows
// and K columns. Ownership moves from `m->scratch` into `dst`.
static int need_mat(Gm4Model *m, const char *name, QTensor *dst, int expM, int expK) {
    GgufTensor *t = gguf_find(&m->gguf, name);
    if (!t) return fail("missing tensor %s%s", name, "");
    if (t->nd < 2) return fail("tensor %s is not a matrix%s", name, "");
    int K = (int)t->dims[0];
    int M = (int)t->dims[1];
    if ((expM > 0 && M != expM) || (expK > 0 && K != expK))
        return fail("tensor %s has unexpected shape%s", name, "");
    qf_free(&m->scratch);
    if (qf_repack(&m->scratch, t->type, gguf_tensor_data(&m->gguf, t), M, K)) {
        fprintf(stderr, "gemma4: cannot repack %s [%d,%d]\n", name, M, K);
        return -1;
    }
    *dst = m->scratch;
    memset(&m->scratch, 0, sizeof m->scratch);
    return 0;
}

static int load_impl(Gm4Model *m, const char *path) {
    memset(m, 0, sizeof *m);
    if (gguf_open(&m->gguf, path)) {
        fprintf(stderr, "gemma4: %s: %s\n", path, gguf_error(&m->gguf));
        return -1;
    }
    GgufFile *g = &m->gguf;
    const char *arch = gguf_str(g, "general.architecture");
    if (!arch || strcmp(arch, "gemma4")) {
        fprintf(stderr, "gemma4: unsupported architecture %s\n", arch ? arch : "(none)");
        return -1;
    }

    Gm4Hparams *h = &m->hp;
    uint32_t u = 0;
    if (need_u32(g, "gemma4.embedding_length", &u, 1)) return -1;
    h->n_embd = (int)u;
    if (need_u32(g, "gemma4.block_count", &u, 1)) return -1;
    h->n_layer = (int)u;
    if (need_u32(g, "gemma4.attention.head_count", &u, 1)) return -1;
    h->n_head = (int)u;
    if (need_u32(g, "gemma4.attention.head_count_kv", &u, 0)) return -1;
    h->n_head_kv = (int)u;
    if (h->n_head_kv <= 0) h->n_head_kv = 1;
    if (need_u32(g, "gemma4.attention.key_length", &u, 0)) return -1;
    h->head_dim_full = (int)u;
    if (need_u32(g, "gemma4.attention.key_length_swa", &u, 0)) return -1;
    h->head_dim_swa = (int)u ? (int)u : h->head_dim_full;
    if (need_u32(g, "gemma4.rope.dimension_count", &u, 0)) return -1;
    h->n_rot_full = (int)u ? (int)u : h->head_dim_full;
    if (need_u32(g, "gemma4.rope.dimension_count_swa", &u, 0)) return -1;
    h->n_rot_swa = (int)u ? (int)u : h->head_dim_swa;
    if (need_u32(g, "gemma4.attention.sliding_window", &u, 0)) return -1;
    h->n_swa = (int)u;
    if (need_u32(g, "gemma4.embedding_length_per_layer_input", &u, 0)) return -1;
    h->n_embd_per_layer = (int)u;
    if (need_u32(g, "gemma4.attention.shared_kv_layers", &u, 0)) return -1;
    h->n_kv_shared = (int)u;
    if (need_u32(g, "gemma4.context_length", &u, 0)) return -1;
    h->ctx_train = (int)u;
    float f = 0;
    if (need_f32(g, "gemma4.attention.layer_norm_rms_epsilon", &f, 1)) return -1;
    h->eps = f;
    if (need_f32(g, "gemma4.rope.freq_base", &f, 0)) return -1;
    h->freq_base_full = f > 0 ? f : 10000.0f;
    if (need_f32(g, "gemma4.rope.freq_base_swa", &f, 0)) return -1;
    h->freq_base_swa = f > 0 ? f : 10000.0f;
    if (need_f32(g, "gemma4.final_logit_softcapping", &f, 0)) return -1;
    h->final_logit_softcapping = f;

    if (h->n_layer <= 0 || h->n_layer > GM4_MAX_LAYER)
        return fail("unsupported layer count %s%s", "", "");
    if (h->n_embd <= 0 || h->n_head <= 0 || h->head_dim_full <= 0)
        return fail("invalid hparams%s%s", "", "");

    // FFN widths: one value per layer (Gemma 4 doubles the tail layers).
    uint64_t n_ff_arr = 0;
    uint32_t *ff_arr = gguf_arr_u32(g, "gemma4.feed_forward_length", &n_ff_arr);
    if (!ff_arr || (int)n_ff_arr < h->n_layer) {
        if (need_u32(g, "gemma4.feed_forward_length", &u, 1)) return -1;
        h->n_ff_default = (int)u;
    } else {
        h->n_ff_default = (int)ff_arr[0];
    }

    // Sliding/full pattern. Missing metadata is an error: the K/V-sharing
    // source rule depends on the pattern, so guessing would corrupt attention.
    uint64_t n_pat = 0;
    uint32_t *pat = gguf_arr_u32(g, "gemma4.attention.sliding_window_pattern", &n_pat);
    if (!pat || (int)n_pat < h->n_layer)
        return fail("missing or short sliding_window_pattern%s%s", "", "");

    uint64_t n_vocab = 0;
    GgufKV *kt = gguf_kv(g, "tokenizer.ggml.tokens");
    if (kt && kt->type == 9) n_vocab = kt->arr_n;
    if (n_vocab == 0) return fail("missing tokenizer vocabulary%s%s", "", "");
    h->n_vocab = (int)n_vocab;

    if (h->n_kv_shared < 0 || h->n_kv_shared >= h->n_layer)
        return fail("invalid shared_kv_layers%s%s", "", "");
    h->n_kv_from_start = h->n_layer - h->n_kv_shared;

    // Fixed tensors.
    if (need_mat(m, "token_embd.weight", &m->tok_embd, h->n_vocab, h->n_embd)) return -1;
    m->output_norm = load_f32(m, "output_norm.weight", (size_t)h->n_embd);
    if (!m->output_norm) return -1;
    if (h->n_embd_per_layer > 0) {
        int pleK = h->n_embd_per_layer * h->n_layer;
        if (need_mat(m, "per_layer_token_embd.weight", &m->ple_tok_embd, h->n_vocab, pleK)) return -1;
        if (need_mat(m, "per_layer_model_proj.weight", &m->ple_model_proj, pleK, h->n_embd)) return -1;
        m->ple_proj_norm = load_f32(m, "per_layer_proj_norm.weight", (size_t)h->n_embd_per_layer);
        if (!m->ple_proj_norm) return -1;
    }
    // Full-attention layers use this clamp table for proportional RoPE.
    if (h->head_dim_full > 0) {
        m->rope_freqs = load_f32(m, "rope_freqs.weight", (size_t)(h->head_dim_full / 2));
        if (!m->rope_freqs) return -1;
    }

    for (int il = 0; il < h->n_layer; il++) {
        Gm4Layer *L = &m->layers[il];
        L->is_swa = pat[il] ? 1 : 0;
        L->has_kv = il < h->n_kv_from_start;
        L->kv_source = -1;
        if (!L->has_kv) {
            // Mirrors llama.cpp: shared layers read the last own-K/V layer of
            // the same attention type (two back for SWA, one for full).
            L->kv_source = h->n_kv_from_start - (L->is_swa ? 2 : 1);
            if (L->kv_source < 0) return fail("invalid K/V sharing source%s%s", "", "");
        }
        L->head_dim = L->is_swa ? h->head_dim_swa : h->head_dim_full;
        L->n_rot = L->is_swa ? h->n_rot_swa : h->n_rot_full;
        L->n_ff = ff_arr && (int)n_ff_arr > il ? (int)ff_arr[il] : h->n_ff_default;

        char name[96];
        int qdim = h->n_head * L->head_dim;
        int kdim = h->n_head_kv * L->head_dim;

#define T(namefmt, dst, M, K) do { \
            snprintf(name, sizeof name, namefmt, il); \
            if (need_mat(m, name, dst, M, K)) return -1; \
        } while (0)
        T("blk.%d.attn_q.weight", &L->wq, qdim, h->n_embd);
        if (L->has_kv) {
            T("blk.%d.attn_k.weight", &L->wk, kdim, h->n_embd);
            T("blk.%d.attn_v.weight", &L->wv, kdim, h->n_embd);
        }
        T("blk.%d.attn_output.weight", &L->wo, h->n_embd, qdim);
        T("blk.%d.ffn_gate.weight", &L->ffn_gate, L->n_ff, h->n_embd);
        T("blk.%d.ffn_up.weight", &L->ffn_up, L->n_ff, h->n_embd);
        T("blk.%d.ffn_down.weight", &L->ffn_down, h->n_embd, L->n_ff);
#undef T

        snprintf(name, sizeof name, "blk.%d.attn_norm.weight", il);
        L->attn_norm = load_f32(m, name, (size_t)h->n_embd);
        snprintf(name, sizeof name, "blk.%d.post_attention_norm.weight", il);
        L->attn_post_norm = load_f32(m, name, (size_t)h->n_embd);
        snprintf(name, sizeof name, "blk.%d.attn_q_norm.weight", il);
        L->q_norm = load_f32(m, name, (size_t)L->head_dim);
        if (L->has_kv) {
            snprintf(name, sizeof name, "blk.%d.attn_k_norm.weight", il);
            L->k_norm = load_f32(m, name, (size_t)L->head_dim);
        }
        snprintf(name, sizeof name, "blk.%d.ffn_norm.weight", il);
        L->ffn_norm = load_f32(m, name, (size_t)h->n_embd);
        snprintf(name, sizeof name, "blk.%d.post_ffw_norm.weight", il);
        L->ffn_post_norm = load_f32(m, name, (size_t)h->n_embd);
        if (!L->attn_norm || !L->attn_post_norm || !L->q_norm ||
            !L->ffn_norm || !L->ffn_post_norm) return -1;
        if (L->has_kv && !L->k_norm) return -1;

        if (h->n_embd_per_layer > 0) {
            snprintf(name, sizeof name, "blk.%d.inp_gate.weight", il);
            if (need_mat(m, name, &L->ple_inp_gate, h->n_embd_per_layer, h->n_embd)) return -1;
            snprintf(name, sizeof name, "blk.%d.proj.weight", il);
            if (need_mat(m, name, &L->ple_proj, h->n_embd, h->n_embd_per_layer)) return -1;
            snprintf(name, sizeof name, "blk.%d.post_norm.weight", il);
            L->ple_post_norm = load_f32(m, name, (size_t)h->n_embd);
            if (!L->ple_post_norm) return -1;
        }

        snprintf(name, sizeof name, "blk.%d.layer_output_scale.weight", il);
        GgufTensor *os = gguf_find(g, name);
        if (os) {
            float v = 0;
            if (os->type == GG_F32) memcpy(&v, gguf_tensor_data(g, os), sizeof v);
            else if (os->type == GG_F16) {
                uint16_t hv; memcpy(&hv, gguf_tensor_data(g, os), sizeof hv);
                v = qf_half2float(hv);
            }
            L->out_scale = v;
            L->has_out_scale = 1;
        }
    }

    return 0;
}

int gemma4_load(Gm4Model *m, const char *path) {
    if (!m || !path) return -1;
    if (load_impl(m, path) == 0) return 0;
    gemma4_free(m);
    return -1;
}

void gemma4_free(Gm4Model *m) {
    if (!m) return;
    int n = m->hp.n_layer;
    if (n < 0) n = 0;
    if (n > GM4_MAX_LAYER) n = GM4_MAX_LAYER;
    qf_free(&m->scratch);
    qf_free(&m->tok_embd);
    qf_free(&m->ple_tok_embd);
    qf_free(&m->ple_model_proj);
    free(m->ple_proj_norm);
    free(m->output_norm);
    free(m->rope_freqs);
    for (int il = 0; il < n; il++) {
        Gm4Layer *L = &m->layers[il];
        qf_free(&L->wq); qf_free(&L->wk); qf_free(&L->wv); qf_free(&L->wo);
        qf_free(&L->ffn_gate); qf_free(&L->ffn_up); qf_free(&L->ffn_down);
        qf_free(&L->ple_inp_gate); qf_free(&L->ple_proj);
        free(L->attn_norm); free(L->attn_post_norm);
        free(L->q_norm); free(L->k_norm);
        free(L->ffn_norm); free(L->ffn_post_norm);
        free(L->ple_post_norm);
        memset(L, 0, sizeof *L);
    }
    gguf_close(&m->gguf);
    memset(m, 0, sizeof *m);
}

int gemma4_is_model(const char *path) {
    if (!path) return 0;
    GgufFile g;
    if (gguf_open(&g, path)) return -1;
    const char *arch = gguf_str(&g, "general.architecture");
    int ok = arch && !strcmp(arch, "gemma4");
    gguf_close(&g);
    return ok ? 1 : 0;
}

void gemma4_embed_row(const Gm4Model *m, int token, float *out) {
    qf_row_f32(&m->tok_embd, token, out);
}

void gemma4_ple_row(const Gm4Model *m, int token, float *out) {
    qf_row_f32(&m->ple_tok_embd, token, out);
}
