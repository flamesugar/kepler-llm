// vision_gemma4.c — Gemma 4 vision tower (projector "gemma4v") on the CPU.
//
// Reference implementation: llama.cpp tools/mtmd/models/gemma4v.cpp and the
// shared build_vit() graph in tools/mtmd/mtmd-graph.cpp. The tower is a
// RMSNorm ViT with clipped linear layers, per-head Q/K RMSNorm with weights,
// weightless V RMSNorm, 2D NEOX RoPE over separate x/y position tables, 3x3
// average pooling and a clipped input projection.
#include "vision.h"
#include "vision_internal.h"
#include "backend_ops.h"
#include "gguf.h"
#include "qfmt.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void g4_clamp_unbounded(G4Clamp *c) {
    c->in_min = -FLT_MAX; c->in_max = FLT_MAX;
    c->out_min = -FLT_MAX; c->out_max = FLT_MAX;
}

// Read an optional single-value F32 scalar tensor. Returns 0 when absent,
// 1 when loaded and -1 on a malformed tensor.
static int g4_scalar(GgufFile *g, const char *name, float *out) {
    GgufTensor *t = gguf_find(g, name);
    if (!t) return 0;
    size_t n = 1;
    for (uint32_t i = 0; i < t->nd; i++) n *= (size_t)t->dims[i];
    if (t->type != GG_F32 || n != 1) {
        vision_set_error("bad clamp tensor", name);
        return -1;
    }
    memcpy(out, gguf_tensor_data(g, t), sizeof *out);
    return 1;
}

static int g4_load_clamp(GgufFile *g, const char *weight_name, G4Clamp *c) {
    char base[160], name[176];
    size_t len = strlen(weight_name);
    if (len >= sizeof base || len < 7 || strcmp(weight_name + len - 7, ".weight"))
        return -1;
    memcpy(base, weight_name, len - 7);
    base[len - 7] = 0;
    g4_clamp_unbounded(c);
    struct { const char *suffix; float *dst; } fields[] = {
        {".input_min",  &c->in_min},
        {".input_max",  &c->in_max},
        {".output_min", &c->out_min},
        {".output_max", &c->out_max},
    };
    for (size_t i = 0; i < sizeof fields / sizeof fields[0]; i++) {
        snprintf(name, sizeof name, "%s%s", base, fields[i].suffix);
        if (g4_scalar(g, name, fields[i].dst) < 0) return -1;
    }
    return 0;
}

void vision_gemma4_free(struct VisionEngine *v) {
    VisionGemma4 *g4 = v ? v->g4 : NULL;
    if (!g4) return;
    free(g4->patch_w);
    free(g4->pos_x);
    if (g4->layers) for (int i = 0; i < v->L; i++) {
        G4Layer *l = &g4->layers[i];
        free(l->ln1_w);
        free(l->q_w); free(l->k_w); free(l->v_w); free(l->out_w);
        free(l->q_norm); free(l->k_norm); free(l->attn_post_norm);
        free(l->ln2_w);
        free(l->gate_w); free(l->up_w); free(l->down_w);
        free(l->ffn_post_norm);
    }
    free(g4->layers);
    free(g4->mm_w);
    free(g4);
    v->g4 = NULL;
}

int vision_gemma4_load(struct VisionEngine *v, GgufFile *g) {
    v->arch = VISION_ARCH_GEMMA4V;
    uint32_t u;
    const struct { int *dst; const char *key; } u32s[] = {
        {&v->C,        "clip.vision.embedding_length"},
        {&v->F,        "clip.vision.feed_forward_length"},
        {&v->L,        "clip.vision.block_count"},
        {&v->H,        "clip.vision.attention.head_count"},
        {&v->patch,    "clip.vision.patch_size"},
        {&v->img_size, "clip.vision.image_size"},
        {&v->proj,     "clip.vision.projection_dim"},
    };
    for (size_t i = 0; i < sizeof u32s / sizeof u32s[0]; i++) {
        if (gguf_u32(g, u32s[i].key, &u)) {
            vision_set_error("missing metadata", u32s[i].key);
            return -1;
        }
        *u32s[i].dst = (int)u;
    }
    // Gemma 4's mmproj does not store spatial_merge_size; the converter uses
    // a fixed 3x3 pooling kernel. Accept either key when present.
    v->merge = 3;
    if (!gguf_u32(g, "clip.vision.spatial_merge_size", &u) ||
        !gguf_u32(g, "clip.vision.projector.scale_factor", &u))
        v->merge = (int)u;
    if (v->merge <= 0) {
        vision_set_error("bad spatial_merge_size", NULL);
        return -1;
    }
    if (gguf_f32(g, "clip.vision.attention.layer_norm_epsilon", &v->eps))
        v->eps = 1e-6f;
    for (int i = 0; i < 3; i++) { v->mean[i] = 0.0f; v->std[i] = 1.0f; }
    GgufKV *kv = gguf_kv(g, "clip.vision.image_mean");
    if (kv && kv->type == 9 && kv->arr_f32 && kv->arr_n >= 3)
        for (int i = 0; i < 3; i++) v->mean[i] = kv->arr_f32[i];
    kv = gguf_kv(g, "clip.vision.image_std");
    if (kv && kv->type == 9 && kv->arr_f32 && kv->arr_n >= 3)
        for (int i = 0; i < 3; i++) v->std[i] = kv->arr_f32[i];

    if (v->C <= 0 || v->F <= 0 || v->L <= 0 || v->H <= 0 || v->C % v->H ||
        v->patch <= 0 || v->proj <= 0) {
        vision_set_error("bad vision hyperparameters", NULL);
        return -1;
    }
    v->D = v->C / v->H;
    if (v->D <= 0 || v->D % 4) {
        vision_set_error("bad vision head dimension", NULL);
        return -1;
    }
    const int align = v->patch * v->merge;
    if ((long long)1120 * align * align > 2147483647LL) {
        vision_set_error("bad vision pixel budget", NULL);
        return -1;
    }
    v->min_pixels = 70 * align * align;
    v->max_pixels = 1120 * align * align;

    GgufTensor *pt = gguf_find(g, "v.position_embd.weight");
    if (!pt || pt->nd != 3 || (int)pt->dims[0] != v->C ||
        (int)pt->dims[2] != 2 || pt->dims[1] <= 0 || pt->dims[1] > 1000000) {
        vision_set_error("bad position embedding tensor", "v.position_embd.weight");
        return -1;
    }
    const int pos_n = (int)pt->dims[1];
    v->n_per_side = pos_n;

    VisionGemma4 *g4 = calloc(1, sizeof *g4);
    if (!g4) { vision_set_error("out of memory", NULL); return -1; }
    v->g4 = g4;
    g4->pos_n = pos_n;
    g4_clamp_unbounded(&g4->mm_cl);

    g4->patch_w = vision_load_mat(g, "v.patch_embd.weight", v->C,
                                  3 * v->patch * v->patch);
    if (!g4->patch_w) goto fail;
    const size_t pos_elems = (size_t)2 * (size_t)pos_n * (size_t)v->C;
    float *pos = vision_load_f32(g, "v.position_embd.weight", pos_elems);
    if (!pos) goto fail;
    g4->pos_x = pos;
    g4->pos_y = pos + (size_t)pos_n * (size_t)v->C;

    g4->layers = calloc((size_t)v->L, sizeof *g4->layers);
    if (!g4->layers) { vision_set_error("out of memory", NULL); goto fail; }
    char name[160];
    for (int i = 0; i < v->L; i++) {
        G4Layer *l = &g4->layers[i];
        g4_clamp_unbounded(&l->q_cl); g4_clamp_unbounded(&l->k_cl);
        g4_clamp_unbounded(&l->v_cl); g4_clamp_unbounded(&l->out_cl);
        g4_clamp_unbounded(&l->gate_cl); g4_clamp_unbounded(&l->up_cl);
        g4_clamp_unbounded(&l->down_cl);
#define W(dst, suffix, rows, cols) do { \
        snprintf(name, sizeof name, "v.blk.%d.%s", i, suffix); \
        dst = vision_load_mat(g, name, rows, cols); \
        if (!dst) goto fail; \
    } while (0)
#define B(dst, suffix, n) do { \
        snprintf(name, sizeof name, "v.blk.%d.%s", i, suffix); \
        dst = vision_load_f32(g, name, n); \
        if (!dst) goto fail; \
    } while (0)
#define CL(dst, suffix) do { \
        snprintf(name, sizeof name, "v.blk.%d.%s.weight", i, suffix); \
        if (g4_load_clamp(g, name, &dst)) goto fail; \
    } while (0)
        B(l->ln1_w, "ln1.weight", v->C);
        W(l->q_w, "attn_q.weight", v->C, v->C);
        W(l->k_w, "attn_k.weight", v->C, v->C);
        W(l->v_w, "attn_v.weight", v->C, v->C);
        W(l->out_w, "attn_out.weight", v->C, v->C);
        CL(l->q_cl, "attn_q");
        CL(l->k_cl, "attn_k");
        CL(l->v_cl, "attn_v");
        CL(l->out_cl, "attn_out");
        B(l->q_norm, "attn_q_norm.weight", v->D);
        B(l->k_norm, "attn_k_norm.weight", v->D);
        B(l->attn_post_norm, "attn_post_norm.weight", v->C);
        B(l->ln2_w, "ln2.weight", v->C);
        W(l->gate_w, "ffn_gate.weight", v->F, v->C);
        W(l->up_w, "ffn_up.weight", v->F, v->C);
        W(l->down_w, "ffn_down.weight", v->C, v->F);
        CL(l->gate_cl, "ffn_gate");
        CL(l->up_cl, "ffn_up");
        CL(l->down_cl, "ffn_down");
        B(l->ffn_post_norm, "ffn_post_norm.weight", v->C);
#undef W
#undef B
#undef CL
    }
    g4->mm_w = vision_load_mat(g, "mm.input_projection.weight", v->proj, v->C);
    if (!g4->mm_w) goto fail;
    if (g4_load_clamp(g, "mm.input_projection.weight", &g4->mm_cl)) goto fail;
    return 0;

fail:
    vision_gemma4_free(v);
    return -1;
}

// ---------------------------------------------------------------------------
// encoder

static void g4_rmsnorm_rows(const float *x, const float *w, int rows, int cols,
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

static float g4_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

// C[N][M] = clamp_out(clamp_in(X[N][K]) * W[M][K]^T). `scratch` must hold at
// least N*K floats; it is only touched when the input clamp is bounded.
static int g4_linear(const BackendOps *bo, const float *W, int M, int K,
                     const float *X, int N, float *out, const G4Clamp *c,
                     float *scratch) {
    const float *xin = X;
    if (c->in_min > -FLT_MAX || c->in_max < FLT_MAX) {
        const size_t n = (size_t)N * (size_t)K;
        for (size_t i = 0; i < n; i++) {
            float v = X[i];
            if (v < c->in_min) v = c->in_min;
            if (v > c->in_max) v = c->in_max;
            scratch[i] = v;
        }
        xin = scratch;
    }
    if (bo->matmul_nt(W, M, K, xin, N, out, NULL)) return -1;
    if (c->out_min > -FLT_MAX || c->out_max < FLT_MAX) {
        const size_t n = (size_t)N * (size_t)M;
        for (size_t i = 0; i < n; i++) {
            float v = out[i];
            if (v < c->out_min) v = c->out_min;
            if (v > c->out_max) v = c->out_max;
            out[i] = v;
        }
    }
    return 0;
}

// First half of the head uses pos_x for the pairs (i, i+D/4); the second half
// uses pos_y for the pairs (D/2+i, D/2+i+D/4), mirroring two NEOX RoPE calls
// with n_dims = D/2 and an offset of D/2 on the second call.
static void g4_rope_2d(float *x, int D,
                       const float *cosx, const float *sinx,
                       const float *cosy, const float *siny) {
    const int nd = D / 2;
    const int half = nd / 2;
    for (int i = 0; i < half; i++) {
        float a = x[i], b = x[i + half];
        float c = cosx[i], s = sinx[i];
        x[i]        = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
    for (int i = 0; i < half; i++) {
        float a = x[nd + i], b = x[nd + i + half];
        float c = cosy[i], s = siny[i];
        x[nd + i]        = a * c - b * s;
        x[nd + i + half] = a * s + b * c;
    }
}

#define G4_ATTN_QBLK 64

int vision_gemma4_encode(const struct VisionEngine *v, const float *pix,
                         int tw, int th, float **out, int *n_tokens) {
    const VisionGemma4 *g4 = v ? v->g4 : NULL;
    if (!g4) { vision_set_error("no Gemma 4 vision engine", NULL); return -1; }
    const BackendOps *bo = backend_ops_find("cpu");
    if (!bo) { vision_set_error("backend ops unavailable", "cpu"); return -1; }
    const int C = v->C, F = v->F, L = v->L, H = v->H, D = v->D;
    const int P = v->patch, M = v->merge;
    if (tw <= 0 || th <= 0 || tw % P || th % P) {
        vision_set_error("image size must be a multiple of patch_size", NULL);
        return -1;
    }
    const int Wp = tw / P, Hp = th / P;
    if (Wp <= 0 || Hp <= 0 || Wp % M || Hp % M) {
        vision_set_error("image size must be a multiple of patch_size*merge", NULL);
        return -1;
    }
    if (Wp > g4->pos_n || Hp > g4->pos_n) {
        vision_set_error("image grid exceeds position table", NULL);
        return -1;
    }
    const int n = Wp * Hp;
    const int out_x = Wp / M, out_y = Hp / M;
    const int nt = out_x * out_y;
    const int Kp = 3 * P * P;
    const size_t nc = (size_t)n * (size_t)C;
    const int half = D / 4;
    const int qblk = n < G4_ATTN_QBLK ? n : G4_ATTN_QBLK;

    // GPU tower. KEPLER_VISION_GPU=1 forces the card, =0 forces the CPU, and
    // unset lets the encoder choose; a device failure falls back here. On the
    // GT 740M the per-layer upload cost only pays off from ~16x16 patches,
    // so smaller images stay on the CPU unless the GPU is forced.
    const char *gpu_env = getenv("KEPLER_VISION_GPU");
    int use_gpu = gpu_env ? strcmp(gpu_env, "0") != 0 : n >= 256;
    if (use_gpu) {
        float *gres = NULL;
        int gnt = 0;
        if (vision_gemma4_encode_gpu(v, pix, tw, th, &gres, &gnt) == 0 && gres) {
            *out = gres;
            if (n_tokens) *n_tokens = gnt;
            return 0;
        }
        static int warned;
        if (!warned) {
            warned = 1;
            fprintf(stderr, "[vision] Gemma 4 GPU path unavailable; encoding on the CPU\n");
        }
    }

    float *pf = NULL, *x = NULL, *norm = NULL, *q = NULL, *k = NULL, *vb = NULL;
    float *attn = NULL, *proj = NULL, *ff = NULL, *up = NULL;
    float *kh = NULL, *vh = NULL, *qblk_buf = NULL, *scores = NULL;
    float *ob = NULL, *scratch = NULL, *pooled = NULL, *res = NULL;
    float *cosx = NULL, *sinx = NULL, *cosy = NULL, *siny = NULL;
    int rc = -1;

    size_t scratch_n = nc;
    if ((size_t)n * (size_t)F > scratch_n) scratch_n = (size_t)n * (size_t)F;
    if ((size_t)n * (size_t)Kp > scratch_n) scratch_n = (size_t)n * (size_t)Kp;

    pf       = malloc((size_t)n * (size_t)Kp * sizeof *pf);
    x        = malloc(nc * sizeof *x);
    norm     = malloc(nc * sizeof *norm);
    q        = malloc(nc * sizeof *q);
    k        = malloc(nc * sizeof *k);
    vb       = malloc(nc * sizeof *vb);
    attn     = malloc(nc * sizeof *attn);
    proj     = malloc(nc * sizeof *proj);
    ff       = malloc((size_t)n * (size_t)F * sizeof *ff);
    up       = malloc((size_t)n * (size_t)F * sizeof *up);
    scratch  = malloc(scratch_n * sizeof *scratch);
    kh       = malloc((size_t)n * (size_t)D * sizeof *kh);
    vh       = malloc((size_t)n * (size_t)D * sizeof *vh);
    qblk_buf = malloc((size_t)qblk * (size_t)D * sizeof *qblk_buf);
    scores   = malloc((size_t)qblk * (size_t)n * sizeof *scores);
    ob       = malloc((size_t)qblk * (size_t)D * sizeof *ob);
    pooled   = malloc((size_t)nt * (size_t)C * sizeof *pooled);
    res      = malloc((size_t)nt * (size_t)v->proj * sizeof *res);
    cosx     = malloc((size_t)Wp * (size_t)half * sizeof *cosx);
    sinx     = malloc((size_t)Wp * (size_t)half * sizeof *sinx);
    cosy     = malloc((size_t)Hp * (size_t)half * sizeof *cosy);
    siny     = malloc((size_t)Hp * (size_t)half * sizeof *siny);
    if (!pf || !x || !norm || !q || !k || !vb || !attn || !proj || !ff || !up ||
        !scratch || !kh || !vh || !qblk_buf || !scores || !ob || !pooled ||
        !res || !cosx || !sinx || !cosy || !siny) {
        vision_set_error("out of memory", NULL);
        goto cleanup;
    }

    // Patch features: normalized planar pixels scaled from [0,1] style to
    // [-1,1] by the graph's 2*x-1, laid out as [token][c][ky][kx].
    const size_t pp = (size_t)P * (size_t)P;
    for (int i = 0; i < n; i++) {
        const int py = i / Wp, px = i % Wp;
        float *dst = pf + (size_t)i * (size_t)Kp;
        for (int c = 0; c < 3; c++) {
            const float *plane = pix + (size_t)c * (size_t)tw * (size_t)th;
            float *d = dst + (size_t)c * pp;
            for (int ky = 0; ky < P; ky++) {
                const float *row = plane + (size_t)(py * P + ky) * (size_t)tw +
                                   (size_t)(px * P);
                for (int kx = 0; kx < P; kx++)
                    d[(size_t)ky * (size_t)P + (size_t)kx] = 2.0f * row[kx] - 1.0f;
            }
        }
    }
    if (bo->matmul_nt(g4->patch_w, C, Kp, pf, n, x, NULL)) {
        vision_set_error("patch embedding failed", NULL);
        goto cleanup;
    }
    free(pf); pf = NULL;

    // Learned x/y position tables (no interpolation).
    for (int i = 0; i < n; i++) {
        const int px = i % Wp, py = i / Wp;
        const float *ex = g4->pos_x + (size_t)px * (size_t)C;
        const float *ey = g4->pos_y + (size_t)py * (size_t)C;
        float *dst = x + (size_t)i * (size_t)C;
        for (int c = 0; c < C; c++) dst[c] += ex[c] + ey[c];
    }

    // Precompute the 2D RoPE tables for every grid coordinate.
    for (int i = 0; i < half; i++) {
        const float freq = powf(100.0f, -2.0f * (float)i / (float)(D / 2));
        for (int px = 0; px < Wp; px++) {
            float ang = (float)px * freq;
            cosx[(size_t)px * (size_t)half + (size_t)i] = cosf(ang);
            sinx[(size_t)px * (size_t)half + (size_t)i] = sinf(ang);
        }
        for (int py = 0; py < Hp; py++) {
            float ang = (float)py * freq;
            cosy[(size_t)py * (size_t)half + (size_t)i] = cosf(ang);
            siny[(size_t)py * (size_t)half + (size_t)i] = sinf(ang);
        }
    }

    for (int il = 0; il < L; il++) {
        const G4Layer *l = &g4->layers[il];

        // Attention branch: LN1, Q/K/V projections, per-head norms, RoPE.
        g4_rmsnorm_rows(x, l->ln1_w, n, C, v->eps, norm);
        if (g4_linear(bo, l->q_w, C, C, norm, n, q, &l->q_cl, scratch) ||
            g4_linear(bo, l->k_w, C, C, norm, n, k, &l->k_cl, scratch) ||
            g4_linear(bo, l->v_w, C, C, norm, n, vb, &l->v_cl, scratch)) {
            vision_set_error("attention projection failed", NULL);
            goto cleanup;
        }
        g4_rmsnorm_rows(q, l->q_norm, n * H, D, v->eps, q);
        g4_rmsnorm_rows(k, l->k_norm, n * H, D, v->eps, k);
        g4_rmsnorm_rows(vb, NULL, n * H, D, v->eps, vb);
        for (int tok = 0; tok < n; tok++) {
            const int px = tok % Wp, py = tok / Wp;
            const float *cx = cosx + (size_t)px * (size_t)half;
            const float *sx = sinx + (size_t)px * (size_t)half;
            const float *cy = cosy + (size_t)py * (size_t)half;
            const float *sy = siny + (size_t)py * (size_t)half;
            for (int hd = 0; hd < H; hd++) {
                g4_rope_2d(q + (size_t)tok * (size_t)C + (size_t)hd * (size_t)D,
                           D, cx, sx, cy, sy);
                g4_rope_2d(k + (size_t)tok * (size_t)C + (size_t)hd * (size_t)D,
                           D, cx, sx, cy, sy);
            }
        }

        // Full bidirectional attention per head, scale 1.0. The query block
        // keeps the score matrix bounded for large images.
        for (int hd = 0; hd < H; hd++) {
            for (int tok = 0; tok < n; tok++) {
                memcpy(kh + (size_t)tok * (size_t)D,
                       k + (size_t)tok * (size_t)C + (size_t)hd * (size_t)D,
                       (size_t)D * sizeof(float));
                memcpy(vh + (size_t)tok * (size_t)D,
                       vb + (size_t)tok * (size_t)C + (size_t)hd * (size_t)D,
                       (size_t)D * sizeof(float));
            }
            for (int q0 = 0; q0 < n; q0 += qblk) {
                const int qb = n - q0 < qblk ? n - q0 : qblk;
                for (int r = 0; r < qb; r++)
                    memcpy(qblk_buf + (size_t)r * (size_t)D,
                           q + (size_t)(q0 + r) * (size_t)C + (size_t)hd * (size_t)D,
                           (size_t)D * sizeof(float));
                if (bo->matmul_nt(kh, n, D, qblk_buf, qb, scores, NULL)) {
                    vision_set_error("attention scores failed", NULL);
                    goto cleanup;
                }
                for (int r = 0; r < qb; r++)
                    bo->softmax_f32(scores + (size_t)r * (size_t)n,
                                    scores + (size_t)r * (size_t)n, 1, n);
                if (bo->matmul_nn(scores, qb, n, vh, D, ob, NULL)) {
                    vision_set_error("attention values failed", NULL);
                    goto cleanup;
                }
                for (int r = 0; r < qb; r++)
                    memcpy(attn + (size_t)(q0 + r) * (size_t)C + (size_t)hd * (size_t)D,
                           ob + (size_t)r * (size_t)D,
                           (size_t)D * sizeof(float));
            }
        }

        if (g4_linear(bo, l->out_w, C, C, attn, n, proj, &l->out_cl, scratch)) {
            vision_set_error("attention output projection failed", NULL);
            goto cleanup;
        }
        g4_rmsnorm_rows(proj, l->attn_post_norm, n, C, v->eps, proj);
        for (size_t i = 0; i < nc; i++) x[i] += proj[i];

        // GEGLU (tanh) FFN with post-norm before the residual.
        g4_rmsnorm_rows(x, l->ln2_w, n, C, v->eps, norm);
        if (g4_linear(bo, l->gate_w, F, C, norm, n, ff, &l->gate_cl, scratch) ||
            g4_linear(bo, l->up_w, F, C, norm, n, up, &l->up_cl, scratch)) {
            vision_set_error("ffn projection failed", NULL);
            goto cleanup;
        }
        for (size_t i = 0; i < (size_t)n * (size_t)F; i++)
            ff[i] = g4_gelu_tanh(ff[i]) * up[i];
        if (g4_linear(bo, l->down_w, C, F, ff, n, proj, &l->down_cl, scratch)) {
            vision_set_error("ffn down projection failed", NULL);
            goto cleanup;
        }
        g4_rmsnorm_rows(proj, l->ffn_post_norm, n, C, v->eps, proj);
        for (size_t i = 0; i < nc; i++) x[i] += proj[i];
    }

    // 3x3 average pooling in raster token order, scale by sqrt(C), then the
    // weightless RMSNorm + clipped multimodal input projection.
    const float inv_pool = 1.0f / (float)(M * M);
    const float post_scale = sqrtf((float)C);
    for (int oy = 0; oy < out_y; oy++) {
        for (int ox = 0; ox < out_x; ox++) {
            const int t = oy * out_x + ox;
            float *dst = pooled + (size_t)t * (size_t)C;
            memset(dst, 0, (size_t)C * sizeof *dst);
            for (int dy = 0; dy < M; dy++) {
                for (int dx = 0; dx < M; dx++) {
                    const int tok = (oy * M + dy) * Wp + (ox * M + dx);
                    const float *src = x + (size_t)tok * (size_t)C;
                    for (int c = 0; c < C; c++) dst[c] += src[c];
                }
            }
            for (int c = 0; c < C; c++) dst[c] *= inv_pool;
            for (int c = 0; c < C; c++) dst[c] *= post_scale;
        }
    }
    g4_rmsnorm_rows(pooled, NULL, nt, C, v->eps, pooled);
    if (g4_linear(bo, g4->mm_w, v->proj, C, pooled, nt, res, &g4->mm_cl,
                  scratch)) {
        vision_set_error("multimodal projection failed", NULL);
        goto cleanup;
    }
    *out = res;
    res = NULL;
    if (n_tokens) *n_tokens = nt;
    rc = 0;

cleanup:
    free(pf); free(x); free(norm); free(q); free(k); free(vb);
    free(attn); free(proj); free(ff); free(up);
    free(kh); free(vh); free(qblk_buf); free(scores); free(ob);
    free(scratch); free(pooled); free(res);
    free(cosx); free(sinx); free(cosy); free(siny);
    return rc;
}
