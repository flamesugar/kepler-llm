// forward_gemma4.c — scalar CPU reference for the Gemma 4 text backbone.
//
// One token at a time: per-head RMSNorm on Q/K, RMSNorm on V, NEOX RoPE with
// the proportional-RoPE clamp table on full-attention layers, sliding-window
// or full causal attention, GELU-tanh FFN and the per-layer embedding (PLE)
// branch. K/V of trailing shared layers is not written; those layers read the
// cache of their source layer. This path is the correctness reference; it is
// not wired into Runtime yet (see PLAN-DRAFT §P4 / T4.3).
#include "gemma4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct Gm4State {
    int max_t, n_layer;
    float **kcache;    // [n_layer] -> [max_t][n_head_kv*head_dim] for owner layers
    float **vcache;
    float *x;          // [n_embd] residual stream
    float *xn;         // [n_embd] normalised copy
    float *q;          // [n_head*head_dim_full]
    float *k;          // [n_head_kv*head_dim_full]
    float *v;          // [n_head_kv*head_dim_full]
    float *attn;       // [n_head*head_dim_full]
    float *ao;         // [n_embd]
    float *ff;         // [max_n_ff]
    float *ff2;        // [max_n_ff]
    float *sd;         // [max_n_ff] down projection
    float *scores;     // [max_t]
    float *ple_tok;    // [n_embd_per_layer*n_layer]
    float *ple_proj;   // [n_embd_per_layer*n_layer]
    float *ple_l;      // [n_embd_per_layer]
    float *logits;     // [n_vocab]
};

static void rmsnorm(const float *x, const float *w, int n, float eps, float *out) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    if (w) for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
    else   for (int i = 0; i < n; i++) out[i] = x[i] * inv;
}

static float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

// NEOX RoPE. When `factors` is set (full-attention layers) it divides the
// frequency; the GGUF clamp table has 1e30 past the rotating band, which makes
// those pairs stand still.
static void rope_neox(float *x, int n_dims, int pos, float freq_base, const float *factors) {
    int half = n_dims / 2;
    for (int i = 0; i < half; i++) {
        float theta = powf(freq_base, -2.0f * i / n_dims);
        if (factors) theta /= factors[i];
        float ang = (float)pos * theta;
        float c = cosf(ang), s = sinf(ang);
        float a = x[i], b = x[i + half];
        x[i]        = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

Gm4State *gemma4_state_new(const Gm4Model *m, int max_t) {
    if (!m || max_t < 1) return NULL;
    const Gm4Hparams *h = &m->hp;
    Gm4State *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->max_t = max_t;
    s->n_layer = h->n_layer;
    s->kcache = calloc((size_t)h->n_layer, sizeof(float *));
    s->vcache = calloc((size_t)h->n_layer, sizeof(float *));
    if (!s->kcache || !s->vcache) goto fail;
    for (int il = 0; il < h->n_layer; il++) {
        const Gm4Layer *L = &m->layers[il];
        if (!L->has_kv) continue;
        size_t n = (size_t)max_t * h->n_head_kv * L->head_dim;
        s->kcache[il] = calloc(n, sizeof(float));
        s->vcache[il] = calloc(n, sizeof(float));
        if (!s->kcache[il] || !s->vcache[il]) goto fail;
    }
    int max_ff = h->n_ff_default;
    for (int il = 0; il < h->n_layer; il++)
        if (m->layers[il].n_ff > max_ff) max_ff = m->layers[il].n_ff;
    if (max_ff < h->n_embd) max_ff = h->n_embd;
    if (max_ff < h->n_embd_per_layer) max_ff = h->n_embd_per_layer;
    int qdim = h->n_head * h->head_dim_full;
    int kdim = h->n_head_kv * h->head_dim_full;
    int ple = h->n_embd_per_layer > 0 ? h->n_embd_per_layer * h->n_layer : 0;
    s->x       = calloc((size_t)h->n_embd, sizeof(float));
    s->xn      = calloc((size_t)h->n_embd, sizeof(float));
    s->q       = calloc((size_t)qdim, sizeof(float));
    s->k       = calloc((size_t)kdim, sizeof(float));
    s->v       = calloc((size_t)kdim, sizeof(float));
    s->attn    = calloc((size_t)qdim, sizeof(float));
    s->ao      = calloc((size_t)h->n_embd, sizeof(float));
    s->ff      = calloc((size_t)max_ff, sizeof(float));
    s->ff2     = calloc((size_t)max_ff, sizeof(float));
    s->sd      = calloc((size_t)max_ff, sizeof(float));
    s->scores  = calloc((size_t)max_t, sizeof(float));
    s->ple_tok = calloc((size_t)(ple ? ple : 1), sizeof(float));
    s->ple_proj= calloc((size_t)(ple ? ple : 1), sizeof(float));
    s->ple_l   = calloc((size_t)(ple ? h->n_embd_per_layer : 1), sizeof(float));
    s->logits  = calloc((size_t)h->n_vocab, sizeof(float));
    if (!s->x || !s->xn || !s->q || !s->k || !s->v || !s->attn || !s->ao ||
        !s->ff || !s->ff2 || !s->sd || !s->scores ||
        !s->ple_tok || !s->ple_proj || !s->ple_l || !s->logits) goto fail;
    return s;
fail:
    gemma4_state_free(s);
    return NULL;
}

void gemma4_state_free(Gm4State *s) {
    if (!s) return;
    if (s->kcache) for (int il = 0; il < s->n_layer; il++) free(s->kcache[il]);
    if (s->vcache) for (int il = 0; il < s->n_layer; il++) free(s->vcache[il]);
    free(s->x); free(s->xn); free(s->q); free(s->k); free(s->v);
    free(s->attn); free(s->ao); free(s->ff); free(s->ff2); free(s->sd);
    free(s->scores); free(s->ple_tok); free(s->ple_proj); free(s->ple_l);
    free(s->logits);
    free(s->kcache); free(s->vcache);
    free(s);
}

void gemma4_state_reset(Gm4State *s) {
    if (!s) return;
    // K/V rows below the next position are ignored, so only the write cursor
    // matters; forward takes `pos` explicitly, so there is nothing to clear.
}

// Project the PLE branch for one token: normalised model projection plus the
// token's per-layer embedding, one row of n_embd_per_layer per layer.
static void project_ple(const Gm4Model *m, Gm4State *s, const float *inp) {
    const Gm4Hparams *h = &m->hp;
    const int P = h->n_embd_per_layer;
    if (P <= 0) return;
    qf_gemv_cpu(&m->ple_model_proj, inp, s->ple_proj);
    float tok_scale = sqrtf((float)P) / sqrtf(2.0f);
    for (int i = 0; i < P * h->n_layer; i++) s->ple_tok[i] *= tok_scale;
    float norm_scale = 1.0f / sqrtf(2.0f);
    float eps = h->eps * (float)h->n_embd;
    for (int il = 0; il < h->n_layer; il++) {
        float *row = s->ple_proj + (size_t)il * P;
        double ss = 0;
        for (int i = 0; i < P; i++) ss += (double)row[i] * row[i];
        float inv = 1.0f / sqrtf((float)(ss / P) + eps);
        for (int i = 0; i < P; i++)
            s->ple_proj[(size_t)il * P + i] =
                row[i] * inv * m->ple_proj_norm[i] * norm_scale;
        for (int i = 0; i < P; i++)
            s->ple_proj[(size_t)il * P + i] += s->ple_tok[(size_t)il * P + i];
    }
}

// Shared layer loop, starting from the embedding already in s->x and the
// per-layer projection already folded into s->ple_proj.
static int gemma4_run_layers(const Gm4Model *m, Gm4State *s, int pos, float *logits) {
    if (!m || !s || pos < 0 || pos >= s->max_t) return -1;
    const Gm4Hparams *h = &m->hp;

    for (int il = 0; il < h->n_layer; il++) {
        const Gm4Layer *L = &m->layers[il];
        const int D = L->head_dim;
        const int nq = h->n_head, nkv = h->n_head_kv;
        const int kdim = nkv * D;

        rmsnorm(s->x, L->attn_norm, h->n_embd, h->eps, s->xn);

        qf_gemv_cpu(&L->wq, s->xn, s->q);
        if (L->has_kv) {
            qf_gemv_cpu(&L->wk, s->xn, s->k);
            qf_gemv_cpu(&L->wv, s->xn, s->v);
        }

        // Per-head normalisation and RoPE for Q; same for K/V of owner layers.
        for (int hd = 0; hd < nq; hd++)
            rmsnorm(s->q + (size_t)hd * D, L->q_norm, D, h->eps, s->q + (size_t)hd * D);
        if (L->has_kv) {
            for (int hd = 0; hd < nkv; hd++) {
                rmsnorm(s->k + (size_t)hd * D, L->k_norm, D, h->eps, s->k + (size_t)hd * D);
                rmsnorm(s->v + (size_t)hd * D, NULL, D, h->eps, s->v + (size_t)hd * D);
            }
        }
        const float *factors = L->is_swa ? NULL : m->rope_freqs;
        const float base = L->is_swa ? h->freq_base_swa : h->freq_base_full;
        for (int hd = 0; hd < nq; hd++)
            rope_neox(s->q + (size_t)hd * D, L->n_rot, pos, base, factors);
        if (L->has_kv) {
            for (int hd = 0; hd < nkv; hd++) {
                rope_neox(s->k + (size_t)hd * D, L->n_rot, pos, base, factors);
                // Cache the rotated K and the normalised V at this position.
                memcpy(s->kcache[il] + (size_t)pos * kdim + (size_t)hd * D,
                       s->k + (size_t)hd * D, (size_t)D * sizeof(float));
                memcpy(s->vcache[il] + (size_t)pos * kdim + (size_t)hd * D,
                       s->v + (size_t)hd * D, (size_t)D * sizeof(float));
            }
        }

        const int src = L->has_kv ? il : L->kv_source;
        const float *kc = s->kcache[src], *vc = s->vcache[src];
        if (!kc || !vc) return -1;

        int start = 0;
        if (L->is_swa && h->n_swa > 0 && pos - h->n_swa + 1 > 0)
            start = pos - h->n_swa + 1;
        int n_att = pos - start + 1;

        for (int hd = 0; hd < nq; hd++) {
            const int kvh = (int)((long)hd * nkv / nq);
            const float *qh = s->q + (size_t)hd * D;
            const float *kch = kc + (size_t)kvh * D;
            const float *vch = vc + (size_t)kvh * D;
            float maxs = -INFINITY;
            for (int t = 0; t < n_att; t++) {
                const float *kt = kch + (size_t)(start + t) * kdim;
                float sc = 0;
                for (int d = 0; d < D; d++) sc += qh[d] * kt[d];
                s->scores[t] = sc;
                if (sc > maxs) maxs = sc;
            }
            double sum = 0;
            for (int t = 0; t < n_att; t++) {
                float e = expf(s->scores[t] - maxs);
                s->scores[t] = e;
                sum += e;
            }
            float inv = (float)(1.0 / sum);
            float *out = s->attn + (size_t)hd * D;
            memset(out, 0, (size_t)D * sizeof(float));
            for (int t = 0; t < n_att; t++) {
                float p = s->scores[t] * inv;
                const float *vt = vch + (size_t)(start + t) * kdim;
                for (int d = 0; d < D; d++) out[d] += p * vt[d];
            }
        }

        qf_gemv_cpu(&L->wo, s->attn, s->ao);
        rmsnorm(s->ao, L->attn_post_norm, h->n_embd, h->eps, s->ao);
        for (int i = 0; i < h->n_embd; i++) s->x[i] += s->ao[i];

        // Gated GELU-tanh FFN.
        rmsnorm(s->x, L->ffn_norm, h->n_embd, h->eps, s->xn);
        qf_gemv_cpu(&L->ffn_gate, s->xn, s->ff);
        qf_gemv_cpu(&L->ffn_up, s->xn, s->ff2);
        for (int i = 0; i < L->n_ff; i++) s->ff[i] = gelu_tanh(s->ff[i]) * s->ff2[i];
        qf_gemv_cpu(&L->ffn_down, s->ff, s->sd);
        rmsnorm(s->sd, L->ffn_post_norm, h->n_embd, h->eps, s->sd);
        for (int i = 0; i < h->n_embd; i++) s->x[i] += s->sd[i];

        if (h->n_embd_per_layer > 0) {
            const int P = h->n_embd_per_layer;
            qf_gemv_cpu(&L->ple_inp_gate, s->x, s->ff);
            for (int i = 0; i < P; i++) s->ff[i] = gelu_tanh(s->ff[i]);
            for (int i = 0; i < P; i++)
                s->ff[i] *= s->ple_proj[(size_t)il * P + i];
            qf_gemv_cpu(&L->ple_proj, s->ff, s->sd);
            rmsnorm(s->sd, L->ple_post_norm, h->n_embd, h->eps, s->sd);
            for (int i = 0; i < h->n_embd; i++) s->x[i] += s->sd[i];
        }

        if (L->has_out_scale)
            for (int i = 0; i < h->n_embd; i++) s->x[i] *= L->out_scale;
    }

    if (!logits) return 0;
    rmsnorm(s->x, m->output_norm, h->n_embd, h->eps, s->xn);
    qf_gemv_cpu(&m->tok_embd, s->xn, s->logits);
    float cap = h->final_logit_softcapping;
    if (cap > 1.0f) {
        for (int i = 0; i < h->n_vocab; i++)
            logits[i] = tanhf(s->logits[i] / cap) * cap;
    } else {
        memcpy(logits, s->logits, (size_t)h->n_vocab * sizeof(float));
    }
    return 0;
}

int gemma4_forward(const Gm4Model *m, Gm4State *s, int token, int pos, float *logits) {
    if (!m || !s || token < 0 || token >= m->hp.n_vocab) return -1;
    if (pos < 0 || pos >= s->max_t) return -1;
    const Gm4Hparams *h = &m->hp;

    // Token embedding, scaled by sqrt(n_embd); PLE tables for this token.
    gemma4_embed_row(m, token, s->x);
    float emb_scale = sqrtf((float)h->n_embd);
    for (int i = 0; i < h->n_embd; i++) s->x[i] *= emb_scale;
    if (h->n_embd_per_layer > 0) {
        gemma4_ple_row(m, token, s->ple_tok);
        project_ple(m, s, s->x);
    }
    return gemma4_run_layers(m, s, pos, logits);
}

// Forward supplied raw embeddings (one vector of n_embd floats) at `pos`.
// Unlike token rows, raw inputs are not scaled by sqrt(n_embd). In the
// multimodal graph (llama.cpp src/models/gemma4.cpp) per-layer embeddings for
// such rows come from the token-0 table row.
int gemma4_forward_embd(const Gm4Model *m, Gm4State *s, const float *embd,
                        int pos, float *logits) {
    if (!m || !s || !embd) return -1;
    if (pos < 0 || pos >= s->max_t) return -1;
    const Gm4Hparams *h = &m->hp;
    memcpy(s->x, embd, (size_t)h->n_embd * sizeof(float));
    if (h->n_embd_per_layer > 0) {
        gemma4_ple_row(m, 0, s->ple_tok);
        project_ple(m, s, s->x);
    }
    return gemma4_run_layers(m, s, pos, logits);
}
