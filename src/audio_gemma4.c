// audio_gemma4.c — Gemma 4 audio Conformer encoder (projector "gemma4a").
//
// Reference implementation: llama.cpp tools/mtmd/models/gemma4a.cpp for the
// Conformer graph, mtmd-audio.cpp (mtmd_audio_preprocessor_gemma4a) for the
// log-mel frontend and mtmd-subcontext.cpp for the blocked local-attention
// mask and sinusoidal relative position encoding. Everything runs on the host
// CPU; streaming state slots are the cold-start (zero) state for a chunk.
#include "audio.h"
#include "audio_internal.h"
#include "backend_ops.h"
#include "gguf.h"
#include "qfmt.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float in_min, in_max, out_min, out_max;
} AClamp;

typedef struct {
    float *w;       // [out][in] row-major
    float *b;       // optional [out]
    AClamp cl;
} ALinear;

typedef struct {
    float *ffn_norm_w;            // [C]
    float *ffn_post_norm_w;       // [C] optional
    ALinear ffn_up;               // [F, C]
    ALinear ffn_down;             // [C, F]
    float *ffn_norm_1_w;          // [C]
    float *ffn_post_norm_1_w;     // [C] optional
    ALinear ffn_up_1;
    ALinear ffn_down_1;

    float *attn_pre_norm_w;       // [C] optional
    ALinear attn_q, attn_k, attn_v, attn_out;
    float *per_dim_scale;         // [D] optional
    float *per_dim_k_scale;       // [D] optional
    float *attn_k_rel;            // [C][C] optional, F16/F32 row-major
    float *attn_post_norm_w;      // [C] optional

    float *conv_pre_norm_w;       // [C] (file name conv_norm.weight)
    ALinear conv_pw1;             // [2*C, C]
    float *conv_dw_w;             // [C][5] F32
    float *conv_dw_b;             // [C] optional
    float *conv_post_norm_w;      // [C] optional (file name norm_conv.weight)
    ALinear conv_pw2;             // [C, C]

    float *ln2_w;                 // [C] optional
} ALayer;

struct AudioGemma4 {
    float *sscp_w[2];             // conv2d weights [oc][ic][kh][kw]
    float *sscp_b[2];             // optional [oc]
    float *sscp_norm_w[2];        // optional [oc]
    int    sscp_ic[2];
    int    sscp_oc[2];
    ALinear inp_proj;             // a.input_projection [C, C]
    ALinear out_proj;             // a.pre_encode.out [out_dim, C] optional
    float *soft_emb_norm_w;       // [out_dim] optional
    ALinear mm_proj;              // mm.a.input_projection [out_dim, out_dim] optional
    ALayer *layers;               // [L]
    int    sscp_f0;               // freq dims after the two stride-2 convs
};

// ---- clamp + tensor helpers ------------------------------------------------

static void aclamp_unbounded(AClamp *c) {
    c->in_min = -FLT_MAX; c->in_max = FLT_MAX;
    c->out_min = -FLT_MAX; c->out_max = FLT_MAX;
}

static int a_scalar(GgufFile *g, const char *name, float *out) {
    GgufTensor *t = gguf_find(g, name);
    if (!t) return 0;
    size_t n = 1;
    for (uint32_t i = 0; i < t->nd; i++) n *= (size_t)t->dims[i];
    if (t->type != GG_F32 || n != 1) {
        audio_set_error("bad clamp tensor", name);
        return -1;
    }
    memcpy(out, gguf_tensor_data(g, t), sizeof *out);
    return 1;
}

static int a_load_clamp(GgufFile *g, const char *weight_name, AClamp *c) {
    char base[160], name[176];
    size_t len = strlen(weight_name);
    aclamp_unbounded(c);
    if (len >= sizeof base || len < 7 || strcmp(weight_name + len - 7, ".weight"))
        return 0;
    memcpy(base, weight_name, len - 7);
    base[len - 7] = 0;
    struct { const char *suffix; float *dst; } f[] = {
        {".input_min", &c->in_min}, {".input_max", &c->in_max},
        {".output_min", &c->out_min}, {".output_max", &c->out_max},
    };
    for (size_t i = 0; i < sizeof f / sizeof f[0]; i++) {
        snprintf(name, sizeof name, "%s%s", base, f[i].suffix);
        if (a_scalar(g, name, f[i].dst) < 0) return -1;
    }
    return 0;
}

static int a_linear_load(GgufFile *g, const char *fmt, int il, const char *suffix,
                         int rows, int cols, ALinear *l, int required) {
    char base[160];
    if (il >= 0) snprintf(base, sizeof base, fmt, il, suffix);
    else snprintf(base, sizeof base, "%s", suffix);
    l->b = NULL;
    if (required || gguf_find(g, base)) {
        l->w = audio_load_mat(g, base, rows, cols);
        if (!l->w) return -1;
    } else {
        l->w = NULL;
    }
    if (a_load_clamp(g, base, &l->cl)) return -1;
    // optional bias: replace ".weight" with ".bias"
    size_t len = strlen(base);
    if (len >= 7 && !strcmp(base + len - 7, ".weight")) {
        char bn[192];
        if (snprintf(bn, sizeof bn, "%.*s.bias", (int)(len - 7), base) < (int)sizeof bn) {
            if (gguf_find(g, bn)) {
                l->b = audio_load_f32(g, bn, (size_t)rows);
                if (!l->b) return -1;
            }
        }
    }
    return 0;
}

static void a_linear_free(ALinear *l) { free(l->w); free(l->b); l->w = l->b = NULL; }

// C[N][M] = clamp_out(clamp_in(X[N][K]) * W[M][K]^T) + optional bias.
static int a_linear(const BackendOps *bo, const ALinear *l, int M, int K,
                    const float *X, int N, float *out, float *scratch) {
    const float *xin = X;
    if (l->cl.in_min > -FLT_MAX || l->cl.in_max < FLT_MAX) {
        const size_t n = (size_t)N * (size_t)K;
        for (size_t i = 0; i < n; i++) {
            float v = X[i];
            if (v < l->cl.in_min) v = l->cl.in_min;
            if (v > l->cl.in_max) v = l->cl.in_max;
            scratch[i] = v;
        }
        xin = scratch;
    }
    if (bo->matmul_nt(l->w, M, K, xin, N, out, l->b)) return -1;
    if (l->cl.out_min > -FLT_MAX || l->cl.out_max < FLT_MAX) {
        const size_t n = (size_t)N * (size_t)M;
        for (size_t i = 0; i < n; i++) {
            float v = out[i];
            if (v < l->cl.out_min) v = l->cl.out_min;
            if (v > l->cl.out_max) v = l->cl.out_max;
            out[i] = v;
        }
    }
    return 0;
}

// ---- loader -----------------------------------------------------------------

void audio_gemma4_free(AudioEngine *a) {
    if (!a || !a->g4) return;
    AudioGemma4 *g = a->g4;
    for (int i = 0; i < 2; i++) {
        free(g->sscp_w[i]); free(g->sscp_b[i]); free(g->sscp_norm_w[i]);
    }
    a_linear_free(&g->inp_proj);
    a_linear_free(&g->out_proj);
    free(g->soft_emb_norm_w);
    a_linear_free(&g->mm_proj);
    if (g->layers) {
        for (int i = 0; i < a->L; i++) {
            ALayer *l = &g->layers[i];
            free(l->ffn_norm_w); free(l->ffn_post_norm_w);
            a_linear_free(&l->ffn_up); a_linear_free(&l->ffn_down);
            free(l->ffn_norm_1_w); free(l->ffn_post_norm_1_w);
            a_linear_free(&l->ffn_up_1); a_linear_free(&l->ffn_down_1);
            free(l->attn_pre_norm_w);
            a_linear_free(&l->attn_q); a_linear_free(&l->attn_k);
            a_linear_free(&l->attn_v); a_linear_free(&l->attn_out);
            free(l->per_dim_scale); free(l->per_dim_k_scale);
            free(l->attn_k_rel); free(l->attn_post_norm_w);
            free(l->conv_pre_norm_w); a_linear_free(&l->conv_pw1);
            free(l->conv_dw_w); free(l->conv_dw_b);
            free(l->conv_post_norm_w); a_linear_free(&l->conv_pw2);
            free(l->ln2_w);
        }
    }
    free(g->layers);
    free(g);
    a->g4 = NULL;
}

int audio_gemma4_load(AudioEngine *a, GgufFile *g) {
    uint32_t u;
    const struct { int *dst; const char *key; } u32s[] = {
        {&a->embd,   "clip.audio.embedding_length"},
        {&a->ffn,    "clip.audio.feed_forward_length"},
        {&a->L,      "clip.audio.block_count"},
        {&a->H,      "clip.audio.attention.head_count"},
        {&a->n_mel,  "clip.audio.num_mel_bins"},
        {&a->out_dim,"clip.audio.projection_dim"},
    };
    for (size_t i = 0; i < sizeof u32s / sizeof u32s[0]; i++) {
        if (gguf_u32(g, u32s[i].key, &u)) {
            audio_set_error("missing metadata", u32s[i].key);
            return -1;
        }
        *u32s[i].dst = (int)u;
    }
    if (a->embd <= 0 || a->ffn <= 0 || a->L <= 0 || a->H <= 0 ||
        a->n_mel <= 0 || a->out_dim <= 0 || a->embd % a->H) {
        audio_set_error("bad audio hyperparameters", NULL);
        return -1;
    }
    a->D = a->embd / a->H;
    if (a->D <= 0) {
        audio_set_error("bad audio head dimension", NULL);
        return -1;
    }
    // llama.cpp hardcodes 1e-6 for gemma4a instead of trusting the converted
    // attention.layer_norm_epsilon metadata value.
    a->eps = 1e-6f;
    a->sample_rate = 16000;
    a->arch = AUDIO_ARCH_GEMMA4A;

    const int C = a->embd, F = a->ffn, L = a->L, D = a->D;
    AudioGemma4 *g4 = calloc(1, sizeof *g4);
    if (!g4) { audio_set_error("out of memory", NULL); return -1; }
    a->g4 = g4;
    aclamp_unbounded(&g4->inp_proj.cl);
    aclamp_unbounded(&g4->out_proj.cl);
    aclamp_unbounded(&g4->mm_proj.cl);

    // subsampling conv blocks
    const int oc[2] = { 128, 32 };
    const int ic[2] = { 1, 128 };
    // Derive output channels from the tensors' ne3 when present (avoid a
    // hard-coded layout for larger checkpoints); otherwise use 128/32.
    for (int i = 0; i < 2; i++) {
        char wn[64], nn[64], bn[64];
        snprintf(wn, sizeof wn, "a.conv1d.%d.weight", i);
        GgufTensor *t = gguf_find(g, wn);
        if (!t || t->nd != 4 || t->type != GG_F32) {
            audio_set_error("missing tensor", wn);
            goto fail;
        }
        if ((int)t->dims[0] != 3 || (int)t->dims[1] != 3) {
            audio_set_error("unexpected conv kernel", wn);
            goto fail;
        }
        int tic = (int)t->dims[2], toc = (int)t->dims[3];
        if (i == 0 && tic != 1) { audio_set_error("unexpected conv1d.0 shape", wn); goto fail; }
        if (i == 1 && tic != 128) { audio_set_error("unexpected conv1d.1 shape", wn); goto fail; }
        g4->sscp_ic[i] = tic;
        g4->sscp_oc[i] = toc;
        (void)oc; (void)ic;
        g4->sscp_w[i] = audio_load_f32(g, wn, (size_t)toc * tic * 9);
        if (!g4->sscp_w[i]) goto fail;
        snprintf(bn, sizeof bn, "a.conv1d.%d.bias", i);
        if (gguf_find(g, bn)) {
            g4->sscp_b[i] = audio_load_f32(g, bn, (size_t)toc);
            if (!g4->sscp_b[i]) goto fail;
        }
        snprintf(nn, sizeof nn, "a.conv1d.%d.norm.weight", i);
        if (gguf_find(g, nn)) {
            g4->sscp_norm_w[i] = audio_load_f32(g, nn, (size_t)toc);
            if (!g4->sscp_norm_w[i]) goto fail;
        }
    }
    g4->sscp_f0 = ((a->n_mel - 1) / 2 + 1 - 1) / 2 + 1;

    if (a_linear_load(g, NULL, -1, "a.input_projection.weight", C, C,
                      &g4->inp_proj, 1)) goto fail;

    // optional audio pre-encoder output projection
    const int pre_dim = gguf_find(g, "a.pre_encode.out.weight") ? a->out_dim : C;
    if (gguf_find(g, "a.pre_encode.out.weight")) {
        if (a_linear_load(g, NULL, -1, "a.pre_encode.out.weight",
                          a->out_dim, C, &g4->out_proj, 1)) goto fail;
    }
    if (gguf_find(g, "mm.a.soft_emb_norm.weight")) {
        g4->soft_emb_norm_w = audio_load_f32(g, "mm.a.soft_emb_norm.weight",
                                             (size_t)pre_dim);
        if (!g4->soft_emb_norm_w) goto fail;
    }
    if (gguf_find(g, "mm.a.input_projection.weight")) {
        if (a_linear_load(g, NULL, -1, "mm.a.input_projection.weight",
                          a->out_dim, pre_dim, &g4->mm_proj, 1)) goto fail;
    }

    g4->layers = calloc((size_t)L, sizeof *g4->layers);
    if (!g4->layers) { audio_set_error("out of memory", NULL); goto fail; }
    for (int i = 0; i < L; i++) {
        ALayer *l = &g4->layers[i];
        char name[160];
#define REQ(vec, suffix, n) do { \
        snprintf(name, sizeof name, "a.blk.%d.%s", i, suffix); \
        vec = audio_load_f32(g, name, (size_t)(n)); \
        if (!vec) goto fail; \
    } while (0)
#define OPT(vec, suffix, n) do { \
        snprintf(name, sizeof name, "a.blk.%d.%s", i, suffix); \
        if (gguf_find(g, name)) { \
            vec = audio_load_f32(g, name, (size_t)(n)); \
            if (!vec) goto fail; \
        } \
    } while (0)
#define LIN(lv, suffix, rows, cols, req) do { \
        char wname[160]; \
        snprintf(wname, sizeof wname, "a.blk.%d.%s.weight", i, suffix); \
        if (a_linear_load(g, NULL, -1, wname, rows, cols, &lv, req)) goto fail; \
    } while (0)
        REQ(l->ffn_norm_w, "ffn_norm.weight", C);
        OPT(l->ffn_post_norm_w, "ffn_post_norm.weight", C);
        LIN(l->ffn_up, "ffn_up", F, C, 1);
        LIN(l->ffn_down, "ffn_down", C, F, 1);
        REQ(l->ffn_norm_1_w, "ffn_norm_1.weight", C);
        OPT(l->ffn_post_norm_1_w, "ffn_post_norm_1.weight", C);
        LIN(l->ffn_up_1, "ffn_up_1", F, C, 1);
        LIN(l->ffn_down_1, "ffn_down_1", C, F, 1);
        OPT(l->attn_pre_norm_w, "attn_pre_norm.weight", C);
        LIN(l->attn_q, "attn_q", C, C, 1);
        LIN(l->attn_k, "attn_k", C, C, 1);
        LIN(l->attn_v, "attn_v", C, C, 1);
        LIN(l->attn_out, "attn_out", C, C, 1);
        OPT(l->per_dim_scale, "per_dim_scale.weight", D);
        OPT(l->per_dim_k_scale, "per_dim_k_scale.weight", D);
        snprintf(name, sizeof name, "a.blk.%d.attn_k_rel.weight", i);
        if (gguf_find(g, name)) {
            l->attn_k_rel = audio_load_mat(g, name, C, C);
            if (!l->attn_k_rel) goto fail;
        }
        OPT(l->attn_post_norm_w, "attn_post_norm.weight", C);
        // Upstream names are swapped: conv_norm is the input norm and
        // norm_conv holds the weight of the post-conv RMSNorm.
        REQ(l->conv_pre_norm_w, "conv_norm.weight", C);
        LIN(l->conv_pw1, "conv_pw1", 2 * C, C, 1);
        snprintf(name, sizeof name, "a.blk.%d.conv_dw.weight", i);
        l->conv_dw_w = audio_load_f32(g, name, (size_t)C * 5);
        if (!l->conv_dw_w) goto fail;
        OPT(l->conv_dw_b, "conv_dw.bias", C);
        OPT(l->conv_post_norm_w, "norm_conv.weight", C);
        LIN(l->conv_pw2, "conv_pw2", C, C, 1);
        OPT(l->ln2_w, "ln2.weight", C);
#undef REQ
#undef OPT
#undef LIN
    }
    return 0;

fail:
    audio_gemma4_free(a);
    return -1;
}

// ---- math helpers ------------------------------------------------------------

static void rmsnorm_rows(const float *x, const float *w, int rows, int cols,
                         float eps, float *out) {
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * (size_t)cols;
        float *yr = out + (size_t)r * (size_t)cols;
        double ss = 0.0;
        for (int j = 0; j < cols; j++) ss += (double)xr[j] * (double)xr[j];
        float inv = 1.0f / sqrtf((float)(ss / (double)cols) + eps);
        if (w) {
            for (int j = 0; j < cols; j++) yr[j] = xr[j] * inv * w[j];
        } else {
            for (int j = 0; j < cols; j++) yr[j] = xr[j] * inv;
        }
    }
}

static void rmsnorm_rows_inplace(float *x, const float *w, int rows, int cols,
                                 float eps) {
    for (int r = 0; r < rows; r++) {
        float *xr = x + (size_t)r * (size_t)cols;
        double ss = 0.0;
        for (int j = 0; j < cols; j++) ss += (double)xr[j] * (double)xr[j];
        float inv = 1.0f / sqrtf((float)(ss / (double)cols) + eps);
        if (w) {
            for (int j = 0; j < cols; j++) xr[j] = xr[j] * inv * w[j];
        } else {
            for (int j = 0; j < cols; j++) xr[j] *= inv;
        }
    }
}

static float silu_f(float x) { return x / (1.0f + expf(-x)); }
static float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

static int ffn_eval(const BackendOps *bo, const ALinear *up, const ALinear *down,
                    int C, int F, int N, const float *x, float *norm,
                    float *ff, float *scratch, float *out) {
    (void)up;
    // caller has already normalised into `norm`; up runs in `ff`, down in `out`
    if (a_linear(bo, up, F, C, norm, N, ff, scratch)) return -1;
    for (size_t i = 0; i < (size_t)N * (size_t)F; i++) ff[i] = silu_f(ff[i]);
    if (a_linear(bo, down, C, F, ff, N, out, scratch)) return -1;
    return 0;
}

// ---- subsampling conv block --------------------------------------------------

// Convolution + optional bias + channel LayerNorm + ReLU. Kernel dims are
// [kw(freq)][kh(time)] like ggml_conv_2d; input layout [T][F][IC].
static int sscp_conv_full(const float *in, int T_in, int F_in, int IC,
                          const float *w, const float *bias,
                          const float *norm_w, int OC, float eps,
                          float **out, int *T_out, int *F_out) {
    const int Fo = (F_in - 1) / 2 + 1;
    const int To = (T_in - 1) / 2 + 1;
    float *y = malloc((size_t)To * Fo * OC * sizeof *y);
    if (!y) { audio_set_error("out of memory", NULL); return -1; }
    for (int t = 0; t < To; t++) {
        for (int f = 0; f < Fo; f++) {
            float *dst = y + ((size_t)t * Fo + f) * (size_t)OC;
            for (int oc = 0; oc < OC; oc++) {
                const float *wo = w + (size_t)oc * IC * 9;
                float sum = 0.0f;
                for (int ic = 0; ic < IC; ic++) {
                    const float *wi = wo + (size_t)ic * 9;
                    for (int kh = 0; kh < 3; kh++) {
                        int it = 2 * t + kh - 1;
                        if (it < 0 || it >= T_in) continue;
                        for (int kw = 0; kw < 3; kw++) {
                            int ifr = 2 * f + kw - 1;
                            if (ifr < 0 || ifr >= F_in) continue;
                            sum += wi[kh * 3 + kw] *
                                   in[((size_t)it * F_in + ifr) * IC + ic];
                        }
                    }
                }
                dst[oc] = sum + (bias ? bias[oc] : 0.0f);
            }
            if (norm_w) {
                double sd = 0.0;
                for (int oc = 0; oc < OC; oc++) sd += (double)dst[oc];
                float mean = (float)(sd / OC);
                float var = 0.0f;
                for (int oc = 0; oc < OC; oc++) {
                    float d = dst[oc] - mean;
                    var += d * d;
                }
                var /= (float)OC;
                float scale = 1.0f / sqrtf(var + eps);
                for (int oc = 0; oc < OC; oc++)
                    dst[oc] = (dst[oc] - mean) * scale * norm_w[oc];
            }
            for (int oc = 0; oc < OC; oc++)
                if (dst[oc] < 0.0f) dst[oc] = 0.0f;
        }
    }
    *out = y;
    *T_out = To;
    *F_out = Fo;
    return 0;
}

// ---- encoder -----------------------------------------------------------------

int audio_gemma4_encode_mel(const AudioEngine *a, const AudioMelChunk *chunk,
                            float **out, int *n_tokens) {
    if (!a || !a->g4) { audio_set_error("no Gemma 4 audio engine", NULL); return -1; }
    if (!chunk || !chunk->data || chunk->n_frames <= 0 ||
        chunk->n_mel != a->n_mel) {
        audio_set_error("invalid mel chunk", NULL);
        return -1;
    }
    const BackendOps *bo = backend_ops_find("cpu");
    if (!bo) { audio_set_error("backend ops unavailable", "cpu"); return -1; }
    const AudioGemma4 *g4 = a->g4;
    const int C = a->embd, F = a->ffn, L = a->L, H = a->H, D = a->D;
    const int T = chunk->n_frames;

    float *cur = NULL, *tmp = NULL, *norm = NULL, *q = NULL, *k = NULL, *v = NULL;
    float *attn = NULL, *proj = NULL, *ff = NULL, *scratch = NULL;
    float *res = NULL, *pos_emb = NULL, *rpe_proj = NULL, *p3h = NULL;
    float *qh = NULL, *rpe_s = NULL, *emb = NULL;
    int rc = -1;

    // input mel [freq][time] -> [T][n_mel][1]
    cur = malloc((size_t)T * (size_t)a->n_mel * sizeof *cur);
    if (!cur) { audio_set_error("out of memory", NULL); goto done; }
    for (int t = 0; t < T; t++)
        for (int f = 0; f < a->n_mel; f++)
            cur[(size_t)t * a->n_mel + f] = chunk->data[(size_t)f * T + t];

    int Tin = T, Fin = a->n_mel, ICin = 1;
    for (int i = 0; i < 2; i++) {
        float *nx = NULL;
        int To = 0, Fo = 0;
        if (sscp_conv_full(cur, Tin, Fin, ICin, g4->sscp_w[i], g4->sscp_b[i],
                           g4->sscp_norm_w[i], g4->sscp_oc[i], a->eps,
                           &nx, &To, &Fo)) {
            goto done;
        }
        free(cur);
        cur = nx;
        Tin = To; Fin = Fo; ICin = g4->sscp_oc[i];
    }
    // cur layout is [n_pos][freq][oc] with oc fastest; flattened feature row
    // is exactly ggml's [OC*freq] order.
    const int N = Tin;
    if ((size_t)Fin * (size_t)ICin != (size_t)C) {
        audio_set_error("unexpected subsampling width", NULL);
        goto done;
    }

    const int pre_dim = g4->out_proj.w ? a->out_dim : C;
    // activation buffers
    const size_t nC = (size_t)N * (size_t)C;
    const size_t nF = (size_t)N * (size_t)F;
    const size_t nPre = (size_t)N * (size_t)pre_dim;
    size_t scratch_n = nC;
    if (nF > scratch_n) scratch_n = nF;
    if (nPre > scratch_n) scratch_n = nPre;
    if ((size_t)N * 2 * C > scratch_n) scratch_n = (size_t)N * 2 * C;
    size_t ff_n = nF;
    if ((size_t)N * 2 * C > ff_n) ff_n = (size_t)N * 2 * C;
    cur = realloc(cur, nC * sizeof *cur);
    if (!cur) { audio_set_error("out of memory", NULL); goto done; }
    tmp    = malloc(nC * sizeof *tmp);
    norm   = malloc(nC * sizeof *norm);
    q      = malloc(nC * sizeof *q);
    k      = malloc(nC * sizeof *k);
    v      = malloc(nC * sizeof *v);
    attn   = malloc(nC * sizeof *attn);
    proj   = malloc(nC * sizeof *proj);
    ff     = malloc(ff_n * sizeof *ff);
    scratch = malloc(scratch_n * sizeof *scratch);
    if (!tmp || !norm || !q || !k || !v || !attn || !proj || !ff || !scratch) {
        audio_set_error("out of memory", NULL);
        goto done;
    }

    // input projection
    if (a_linear(bo, &g4->inp_proj, C, C, cur, N, tmp, scratch)) {
        audio_set_error("audio input projection failed", NULL); goto done;
    }
    memcpy(cur, tmp, nC * sizeof *cur);

    int any_rel = 0;
    for (int il = 0; il < L; il++)
        if (g4->layers[il].attn_k_rel) any_rel = 1;
    if (any_rel) {
        pos_emb = malloc((size_t)13 * (size_t)C * sizeof *pos_emb);
        rpe_proj = malloc((size_t)13 * (size_t)C * sizeof *rpe_proj);
        p3h = malloc((size_t)13 * (size_t)D * sizeof *p3h);
        qh = malloc((size_t)N * (size_t)D * sizeof *qh);
        rpe_s = malloc((size_t)N * 13 * sizeof *rpe_s);
        if (!pos_emb || !rpe_proj || !p3h || !qh || !rpe_s) {
            audio_set_error("out of memory", NULL); goto done;
        }
        // sinusoidal RPE table [R=13][C], positions 12..0
        const int num_timescales = C / 2;
        const float log_inc = logf(10000.0f) / (num_timescales > 1 ? num_timescales - 1 : 1);
        for (int p = 0; p < 13; p++) {
            float position = (float)(12 - p);
            for (int i = 0; i < num_timescales; i++) {
                float inv_ts = expf(-(float)i * log_inc);
                float scaled = position * inv_ts;
                pos_emb[(size_t)p * C + i] = sinf(scaled);
                pos_emb[(size_t)p * C + i + num_timescales] = cosf(scaled);
            }
        }
    }

    const int chunk_size = 12, max_past = 12, context_size = 24;
    const int S = context_size;
    const int B = (N + chunk_size - 1) / chunk_size;
    const float res_weight = 0.5f;
    const float q_scale = (1.0f / sqrtf((float)D)) / logf(2.0f);
    const float k_scale = logf(1.0f + expf(1.0f)) / logf(2.0f);
    const float softcap = 50.0f;

    for (int il = 0; il < L; il++) {
        const ALayer *l = &g4->layers[il];
        // FFN 1
        rmsnorm_rows(cur, l->ffn_norm_w, N, C, a->eps, norm);
        if (ffn_eval(bo, &l->ffn_up, &l->ffn_down, C, F, N, cur, norm, ff,
                     scratch, tmp)) {
            audio_set_error("audio ffn1 failed", NULL); goto done;
        }
        if (l->ffn_post_norm_w)
            rmsnorm_rows_inplace(tmp, l->ffn_post_norm_w, N, C, a->eps);
        for (size_t i = 0; i < nC; i++) cur[i] += res_weight * tmp[i];

        // Attention
        if (l->attn_pre_norm_w) rmsnorm_rows(cur, l->attn_pre_norm_w, N, C, a->eps, norm);
        else memcpy(norm, cur, nC * sizeof *norm);
        if (a_linear(bo, &l->attn_q, C, C, norm, N, q, scratch) ||
            a_linear(bo, &l->attn_k, C, C, norm, N, k, scratch) ||
            a_linear(bo, &l->attn_v, C, C, norm, N, v, scratch)) {
            audio_set_error("audio attention projection failed", NULL); goto done;
        }
        for (int t = 0; t < N; t++) {
            float *qr = q + (size_t)t * C;
            float *kr = k + (size_t)t * C;
            for (int h = 0; h < H; h++) {
                for (int d = 0; d < D; d++) {
                    float qv = qr[h * D + d] * q_scale;
                    float kv = kr[h * D + d] * k_scale;
                    if (l->per_dim_scale) qv *= l->per_dim_scale[d];
                    if (l->per_dim_k_scale) kv *= l->per_dim_k_scale[d];
                    qr[h * D + d] = qv;
                    kr[h * D + d] = kv;
                }
            }
        }
        if (l->attn_k_rel) {
            // RPE: [C,13] -> [13,C] raw linear (no clamp)
            if (bo->matmul_nt(l->attn_k_rel, C, C, pos_emb, 13, rpe_proj, NULL)) {
                audio_set_error("audio RPE projection failed", NULL); goto done;
            }
        }
        for (int h = 0; h < H; h++) {
            if (l->attn_k_rel) {
                for (int r = 0; r < 13; r++)
                    for (int d = 0; d < D; d++)
                        p3h[(size_t)r * D + d] = rpe_proj[(size_t)r * C + h * D + d];
                for (int t = 0; t < N; t++)
                    memcpy(qh + (size_t)t * D, q + (size_t)t * C + h * D,
                           (size_t)D * sizeof *qh);
                if (bo->matmul_nt(p3h, 13, D, qh, N, rpe_s, NULL)) {
                    audio_set_error("audio RPE score failed", NULL); goto done;
                }
            }
            for (int b = 0; b < B; b++) {
                for (int c = 0; c < chunk_size; c++) {
                    const int gq = b * chunk_size + c;
                    if (gq >= N) continue;
                    float scores[24];
                    const float *qrow = q + (size_t)gq * C + h * D;
                    for (int s = 0; s < S; s++) {
                        const int gk = b * chunk_size + s - max_past;
                        float ac = 0.0f;
                        if (gk >= 0 && gk < N) {
                            const float *krow = k + (size_t)gk * C + h * D;
                            for (int d = 0; d < D; d++) ac += qrow[d] * krow[d];
                        }
                        float bd = 0.0f;
                        if (l->attn_k_rel) {
                            const int r = s - c;
                            if (r >= 0 && r < 13)
                                bd = rpe_s[(size_t)gq * 13 + r];
                        }
                        float sc = ac + bd;
                        sc = tanhf(sc / softcap) * softcap;
                        const int ok = gk >= 0 && gk < N && gk <= gq &&
                                       (gq - gk) < max_past;
                        if (!ok) sc += -1e9f;
                        scores[s] = sc;
                    }
                    float mx = scores[0];
                    for (int s = 1; s < S; s++) if (scores[s] > mx) mx = scores[s];
                    float sum = 0.0f;
                    for (int s = 0; s < S; s++) {
                        float e = expf(scores[s] - mx);
                        scores[s] = e;
                        sum += e;
                    }
                    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                    for (int s = 0; s < S; s++) scores[s] *= inv;
                    float *orow = attn + (size_t)gq * C + h * D;
                    for (int d = 0; d < D; d++) orow[d] = 0.0f;
                    for (int s = 0; s < S; s++) {
                        const int gk = b * chunk_size + s - max_past;
                        if (gk < 0 || gk >= N) continue;
                        const float wgt = scores[s];
                        if (wgt == 0.0f) continue;
                        const float *vrow = v + (size_t)gk * C + h * D;
                        for (int d = 0; d < D; d++) orow[d] += wgt * vrow[d];
                    }
                }
            }
        }
        if (a_linear(bo, &l->attn_out, C, C, attn, N, tmp, scratch)) {
            audio_set_error("audio attention output failed", NULL); goto done;
        }
        if (l->attn_post_norm_w)
            rmsnorm_rows_inplace(tmp, l->attn_post_norm_w, N, C, a->eps);
        for (size_t i = 0; i < nC; i++) cur[i] += tmp[i];

        // Convolution module
        rmsnorm_rows(cur, l->conv_pre_norm_w, N, C, a->eps, norm);
        if (a_linear(bo, &l->conv_pw1, 2 * C, C, norm, N, ff, scratch)) {
            audio_set_error("audio conv pw1 failed", NULL); goto done;
        }
        // GLU: first half * sigmoid(second half)
        for (int t = 0; t < N; t++) {
            const float *xr = ff + (size_t)t * 2 * C;
            float *dst = tmp + (size_t)t * C;
            for (int ch = 0; ch < C; ch++)
                dst[ch] = xr[ch] * sigmoid_f(xr[C + ch]);
        }
        // causal depthwise conv (kernel 5, cold state zeros at time < 0)
        for (int t = 0; t < N; t++) {
            float *dst = proj + (size_t)t * C;
            for (int ch = 0; ch < C; ch++) {
                const float *wch = l->conv_dw_w + (size_t)ch * 5;
                float sum = 0.0f;
                for (int k = 0; k < 5; k++) {
                    const int tt = t + k - 4;
                    if (tt < 0 || tt >= N) continue;
                    sum += wch[k] * tmp[(size_t)tt * C + ch];
                }
                if (l->conv_dw_b) sum += l->conv_dw_b[ch];
                dst[ch] = sum;
            }
        }
        if (l->conv_post_norm_w)
            rmsnorm_rows_inplace(proj, l->conv_post_norm_w, N, C, a->eps);
        for (size_t i = 0; i < nC; i++) proj[i] = silu_f(proj[i]);
        if (a_linear(bo, &l->conv_pw2, C, C, proj, N, tmp, scratch)) {
            audio_set_error("audio conv pw2 failed", NULL); goto done;
        }
        for (size_t i = 0; i < nC; i++) cur[i] += tmp[i];

        // FFN 2
        rmsnorm_rows(cur, l->ffn_norm_1_w, N, C, a->eps, norm);
        if (ffn_eval(bo, &l->ffn_up_1, &l->ffn_down_1, C, F, N, cur, norm, ff,
                     scratch, tmp)) {
            audio_set_error("audio ffn2 failed", NULL); goto done;
        }
        if (l->ffn_post_norm_1_w)
            rmsnorm_rows_inplace(tmp, l->ffn_post_norm_1_w, N, C, a->eps);
        for (size_t i = 0; i < nC; i++) cur[i] += res_weight * tmp[i];

        if (l->ln2_w) rmsnorm_rows_inplace(cur, l->ln2_w, N, C, a->eps);
    }

    // Output projection + audio multimodal embedder
    int out_w = C;
    const float *emb_in = cur;
    if (g4->out_proj.w) {
        emb = malloc(nPre * sizeof *emb);
        if (!emb) { audio_set_error("out of memory", NULL); goto done; }
        if (a_linear(bo, &g4->out_proj, a->out_dim, C, cur, N, emb, scratch)) {
            audio_set_error("audio output projection failed", NULL); goto done;
        }
        emb_in = emb;
        out_w = a->out_dim;
    }
    if (out_w != pre_dim) {
        audio_set_error("audio output width mismatch", NULL); goto done;
    }
    res = malloc((size_t)N * (size_t)out_w * sizeof *res);
    if (!res) { audio_set_error("out of memory", NULL); goto done; }
    rmsnorm_rows(emb_in, g4->soft_emb_norm_w, N, out_w, a->eps, res);
    int final_w = out_w;
    if (g4->mm_proj.w) {
        float *res2 = malloc((size_t)N * (size_t)a->out_dim * sizeof *res2);
        if (!res2) { audio_set_error("out of memory", NULL); goto done; }
        if (a_linear(bo, &g4->mm_proj, a->out_dim, out_w, res, N, res2, scratch)) {
            free(res2); audio_set_error("audio multimodal projection failed", NULL); goto done;
        }
        free(res);
        res = res2;
        final_w = a->out_dim;
    }
    if (final_w != a->out_dim) {
        audio_set_error("audio embedding width mismatch", NULL); goto done;
    }
    *out = res;
    res = NULL;
    if (n_tokens) *n_tokens = N;
    rc = 0;

done:
    free(emb);
    free(cur); free(tmp); free(norm); free(q); free(k); free(v);
    free(attn); free(proj); free(ff); free(scratch);
    free(res); free(pos_emb); free(rpe_proj); free(p3h); free(qh); free(rpe_s);
    return rc;
}

// ---- log-mel preprocessing -----------------------------------------------------

static void fill_sin_cos(int n, float *s, float *c) {
    for (int i = 0; i < n; i++) {
        double theta = (2.0 * M_PI * i) / n;
        s[i] = sinf((float)theta);
        c[i] = cosf((float)theta);
    }
}

static double hz_to_mel_htk(double f) { return 2595.0 * log10(1.0 + f / 700.0); }
static double mel_to_hz_htk(double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); }

static float *build_filterbank(int n_mel, int n_fft, int sample_rate) {
    const int n_bins = n_fft / 2 + 1;
    float *fb = calloc((size_t)n_mel * n_bins, sizeof *fb);
    if (!fb) return NULL;
    const double fmin = 0.0, fmax = sample_rate / 2.0;
    const double m_lo = hz_to_mel_htk(fmin), m_hi = hz_to_mel_htk(fmax);
    double *mpts = malloc((size_t)(n_mel + 2) * sizeof *mpts);
    double *hpts = malloc((size_t)(n_mel + 2) * sizeof *hpts);
    if (!mpts || !hpts) { free(mpts); free(hpts); free(fb); return NULL; }
    for (int i = 0; i < n_mel + 2; i++) {
        mpts[i] = m_lo + (m_hi - m_lo) * ((double)i / (n_mel + 1));
        hpts[i] = mel_to_hz_htk(mpts[i]);
    }
    const double bin_step = (double)sample_rate / (double)n_fft;
    for (int m = 0; m < n_mel; m++) {
        const double fl = hpts[m], fc = hpts[m + 1], fr = hpts[m + 2];
        const double dl = fc - fl > 1e-30 ? fc - fl : 1e-30;
        const double dr = fr - fc > 1e-30 ? fr - fc : 1e-30;
        for (int k = 0; k < n_bins; k++) {
            const double f = k * bin_step;
            double w = 0.0;
            if (f >= fl && f <= fc) w = (f - fl) / dl;
            else if (f > fc && f <= fr) w = (fr - f) / dr;
            fb[(size_t)m * n_bins + k] = (float)w;
        }
    }
    free(mpts); free(hpts);
    return fb;
}

int audio_gemma4_preprocess(const AudioEngine *a, const float *samples,
                            size_t n_samples, AudioMelChunk **chunks,
                            int *n_chunks) {
    if (!a || !samples || n_samples == 0 || !chunks || !n_chunks) {
        audio_set_error("empty or invalid audio", NULL);
        return -1;
    }
    const int n_fft = 512, frame_size = 512, hop = 160, window_len = 320;
    const int pad_left = window_len / 2;
    const int n_mel = a->n_mel;
    const int n_bins = n_fft / 2 + 1;
    const size_t chunk_samples = (size_t)30 * 16000;
    const size_t n_ch = (n_samples + chunk_samples - 1) / chunk_samples;
    if (n_ch > 1000000) { audio_set_error("audio too long", NULL); return -1; }

    float *win = calloc(n_fft, sizeof *win);
    float *sv = malloc(n_fft * sizeof *sv), *cv = malloc(n_fft * sizeof *cv);
    float *fb = build_filterbank(n_mel, n_fft, 16000);
    float *dft = malloc((size_t)2 * n_bins * frame_size * sizeof *dft);
    AudioMelChunk *out = calloc(n_ch, sizeof *out);
    if (!win || !sv || !cv || !fb || !dft || !out) {
        free(win); free(sv); free(cv); free(fb); free(dft); free(out);
        audio_set_error("out of memory", NULL);
        return -1;
    }
    for (int i = 0; i < window_len; i++)
        win[i] = 0.5f - 0.5f * cosf((2.0f * (float)M_PI * i) / (float)window_len);
    fill_sin_cos(n_fft, sv, cv);
    // DFT matrix with the window folded in: [2][n_bins][frame_size]
    for (int k = 0; k < n_bins; k++) {
        for (int j = 0; j < frame_size; j++) {
            int q = (j * k) % frame_size;
            dft[(size_t)k * frame_size + j] = win[j] * cv[q];
            dft[(size_t)(k + n_bins) * frame_size + j] = win[j] * sv[q];
        }
    }

    int rc = -1;
    float *mag = malloc((size_t)n_bins * sizeof *mag);
    if (!mag) { audio_set_error("out of memory", NULL); goto cleanup; }
    for (size_t ci = 0; ci < n_ch; ci++) {
        const size_t off = ci * chunk_samples;
        const size_t clen = n_samples - off < chunk_samples ? n_samples - off : chunk_samples;
        const int ci_len = (int)clen;
        const int n_with_left = ci_len + pad_left;
        int pt_frames = (n_with_left - (window_len + 1)) / hop + 1;
        if (pt_frames < 1) pt_frames = 1;
        const int n_padded_needed = (pt_frames - 1) * hop + n_fft;
        int total_pad = n_padded_needed - ci_len;
        if (total_pad < pad_left) total_pad = pad_left;
        const int total_len = total_pad + ci_len;
        if (total_len < n_padded_needed) {
            audio_set_error("internal mel padding error", NULL);
            free(mag);
            goto cleanup;
        }
        float *padded = calloc((size_t)total_len, sizeof *padded);
        if (!padded) { audio_set_error("out of memory", NULL); free(mag); goto cleanup; }
        memcpy(padded + pad_left, samples + off, clen * sizeof *padded);
        const int n_frames = (total_len - frame_size) / hop + 1;
        if (n_frames < pt_frames) {
            free(padded);
            audio_set_error("internal mel frame count error", NULL);
            free(mag);
            goto cleanup;
        }
        float *mel = malloc((size_t)n_mel * (size_t)pt_frames * sizeof *mel);
        if (!mel) {
            free(padded);
            audio_set_error("out of memory", NULL);
            free(mag);
            goto cleanup;
        }
        for (int f = 0; f < pt_frames; f++) {
            const float *seg = padded + (size_t)f * hop;
            for (int k = 0; k < n_bins; k++) {
                const float *cc = dft + (size_t)k * frame_size;
                const float *ss = dft + (size_t)(k + n_bins) * frame_size;
                float re = 0.0f, im = 0.0f;
                for (int j = 0; j < frame_size; j++) {
                    re += cc[j] * seg[j];
                    im += ss[j] * seg[j];
                }
                mag[k] = sqrtf(re * re + im * im);
            }
            for (int m = 0; m < n_mel; m++) {
                const float *fm = fb + (size_t)m * n_bins;
                float sum = 0.0f;
                for (int k = 0; k < n_bins; k++) sum += mag[k] * fm[k];
                if (sum < 0.001f) sum = 0.001f;
                mel[(size_t)m * pt_frames + f] = logf(sum);
            }
        }
        free(padded);
        out[ci].data = mel;
        out[ci].n_frames = pt_frames;
        out[ci].n_mel = n_mel;
    }
    free(mag);
    *chunks = out;
    *n_chunks = (int)n_ch;
    out = NULL;
    rc = 0;

cleanup:
    if (out) {
        for (size_t i = 0; i < n_ch; i++) free(out[i].data);
        free(out);
    }
    free(win); free(sv); free(cv); free(fb); free(dft);
    return rc;
}
