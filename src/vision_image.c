// vision_image.c — image decoding (stb_image), smart resize and RGB
// normalisation for the vision towers (split from vision.c).
#include "vision.h"
#include "vision_internal.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wcast-qual"
#include "../third_party/stb_image.h"
#pragma GCC diagnostic pop


// ---------------------------------------------------------------------------
// preprocessing

// Port of llama.cpp img_tool::calc_size_preserved_ratio (round half even).
static int round_by_factor(float x, int f) {
    float q = x / (float)f;
    return (int)nearbyintf(q) * f;   // nearbyint uses the default round-half-even
}
static int ceil_by_factor(float x, int f) { return (int)ceilf(x / (float)f) * f; }
static int floor_by_factor(float x, int f) { return (int)floorf(x / (float)f) * f; }

// Gemma 4's calc_size_preserved_ratio uses std::round (half away from zero),
// while the Qwen3-VL path matches Python round() (half to even).
static int round_by_factor_away(float x, int f) {
    return (int)roundf(x / (float)f) * f;
}

void vision_target_size(const VisionEngine *v, int w, int h, int *tw, int *th) {
    const int align = v->patch * v->merge;
    const int away = v->arch == VISION_ARCH_GEMMA4V;
    int wb = away ? round_by_factor_away((float)w, align)
                  : round_by_factor((float)w, align);
    int hb = away ? round_by_factor_away((float)h, align)
                  : round_by_factor((float)h, align);
    if (wb < align) wb = align;
    if (hb < align) hb = align;
    if ((int64_t)hb * wb > v->max_pixels) {
        float beta = sqrtf((float)h * w / (float)v->max_pixels);
        hb = floor_by_factor((float)h / beta, align);
        wb = floor_by_factor((float)w / beta, align);
        if (hb < align) hb = align;
        if (wb < align) wb = align;
    } else if ((int64_t)hb * wb < v->min_pixels) {
        float beta = sqrtf((float)v->min_pixels / ((float)h * w));
        hb = ceil_by_factor((float)h * beta, align);
        wb = ceil_by_factor((float)w * beta, align);
    }
    if (tw) *tw = wb;
    if (th) *th = hb;
}

// Pillow-compatible separable bicubic resample of packed RGB8, as used by
// llama.cpp (fixed point, a = -0.5, support 2).
#define RS_PREC 22
static float rs_filter(float x) {
    const float a = -0.5f;
    if (x < 0.0f) x = -x;
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
    return 0.0f;
}

typedef struct {
    int *bounds;      // [out_size][2]: first input index, count
    int32_t *weights; // [out_size][ksize]
    int ksize;
} ResampWeights;

static void resamp_free(ResampWeights *w) { free(w->bounds); free(w->weights); }

static int precompute_weights(int in_size, int out_size, ResampWeights *out) {
    const float support0 = 2.0f;
    float scale = (float)in_size / (float)out_size;
    float filterscale = scale < 1.0f ? 1.0f : scale;
    float support = support0 * filterscale;
    int ksize = (int)ceilf(support) * 2 + 1;
    float *pre = calloc((size_t)out_size * ksize, sizeof *pre);
    int *bounds = malloc((size_t)out_size * 2 * sizeof *bounds);
    int32_t *weights = malloc((size_t)out_size * ksize * sizeof *weights);
    if (!pre || !bounds || !weights) { free(pre); free(bounds); free(weights); return -1; }
    for (int xx = 0; xx < out_size; xx++) {
        float center = ((float)xx + 0.5f) * scale;
        float ss = 1.0f / filterscale;
        int xmin = (int)(center - support + 0.5f);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5f);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        float ww = 0.0f;
        for (int x = 0; x < xmax; x++) {
            float w = rs_filter(((float)x + xmin - center + 0.5f) * ss);
            pre[(size_t)xx * ksize + x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; x++) {
            if (ww != 0.0f) pre[(size_t)xx * ksize + x] /= ww;
        }
        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    const float fxp = ldexpf(1.0f, RS_PREC);
    for (size_t i = 0; i < (size_t)out_size * ksize; i++) {
        float p = pre[i] * fxp;
        weights[i] = (int32_t)(p + (p < 0 ? -0.5f : 0.5f));
    }
    free(pre);
    out->bounds = bounds;
    out->weights = weights;
    out->ksize = ksize;
    return 0;
}

static uint8_t clip8(int v) { return v < 0 ? 0 : (v > 255 ? 255 : (uint8_t)v); }

static int resize_bicubic(const unsigned char *src, int sw, int sh,
                          unsigned char *dst, int dw, int dh) {
    ResampWeights wh = {0}, wv = {0};
    unsigned char *tmp = NULL;
    int32_t *acc = NULL;
    if (dw != sw) {
        int kh;
        if (precompute_weights(sw, dw, &wh)) goto fail;
        kh = wh.ksize;
        tmp = malloc((size_t)dw * sh * 3);
        if (!tmp) goto fail;
        for (int y = 0; y < sh; y++) {
            const unsigned char *row = src + (size_t)y * sw * 3;
            unsigned char *o = tmp + (size_t)y * dw * 3;
            for (int x = 0; x < dw; x++) {
                int xmin = wh.bounds[x * 2], xcnt = wh.bounds[x * 2 + 1];
                const int32_t *k = wh.weights + (size_t)x * kh;
                const unsigned char *p = row + (size_t)xmin * 3;
                int32_t s0 = 1 << (RS_PREC - 1), s1 = s0, s2 = s0;
                for (int i = 0; i < xcnt; i++) {
                    s0 += p[0] * k[i]; s1 += p[1] * k[i]; s2 += p[2] * k[i];
                    p += 3;
                }
                o[x * 3 + 0] = clip8(s0 >> RS_PREC);
                o[x * 3 + 1] = clip8(s1 >> RS_PREC);
                o[x * 3 + 2] = clip8(s2 >> RS_PREC);
            }
        }
        src = tmp; sw = dw;
    }
    if (dh != sh) {
        int kv;
        if (precompute_weights(sh, dh, &wv)) goto fail;
        kv = wv.ksize;
        const size_t row = (size_t)sw * 3;
        acc = malloc(row * sizeof *acc);
        if (!acc) goto fail;
        for (int y = 0; y < dh; y++) {
            int ymin = wv.bounds[y * 2], ycnt = wv.bounds[y * 2 + 1];
            const int32_t *k = wv.weights + (size_t)y * kv;
            for (size_t i = 0; i < row; i++) acc[i] = 1 << (RS_PREC - 1);
            for (int j = 0; j < ycnt; j++) {
                const unsigned char *s = src + (size_t)(ymin + j) * row;
                int32_t w = k[j];
                for (size_t i = 0; i < row; i++) acc[i] += s[i] * w;
            }
            unsigned char *o = dst + (size_t)y * row;
            for (size_t i = 0; i < row; i++) o[i] = clip8(acc[i] >> RS_PREC);
        }
    } else {
        memcpy(dst, src, (size_t)sw * sh * 3);
    }
    free(tmp); free(acc);
    resamp_free(&wh); resamp_free(&wv);
    return 0;
fail:
    free(tmp); free(acc);
    resamp_free(&wh); resamp_free(&wv);
    return -1;
}

int vision_image_load(const char *path, unsigned char **rgb, int *w, int *h) {
    int comp = 0;
    unsigned char *p = stbi_load(path, w, h, &comp, 3);
    if (!p) { vision_set_error("cannot decode image", path); return -1; }
    *rgb = p;
    return 0;
}

int vision_preprocess(const VisionEngine *v, const unsigned char *rgb,
                      int w, int h, float **pix, int *tw, int *th) {
    int dw, dh;
    vision_target_size(v, w, h, &dw, &dh);
    unsigned char *resized = malloc((size_t)dw * dh * 3);
    float *out = malloc((size_t)3 * dw * dh * sizeof *out);
    if (!resized || !out) { free(resized); free(out); vision_set_error("out of memory", NULL); return -1; }
    if (resize_bicubic(rgb, w, h, resized, dw, dh)) {
        free(resized); free(out); vision_set_error("resize failed", NULL); return -1;
    }
    const size_t plane = (size_t)dw * dh;
    for (int y = 0; y < dh; y++) {
        for (int x = 0; x < dw; x++) {
            size_t i = (size_t)y * dw + x;
            for (int c = 0; c < 3; c++) {
                float f = (float)resized[i * 3 + c] / 255.0f;
                out[c * plane + i] = (f - v->mean[c]) / v->std[c];
            }
        }
    }
    free(resized);
    *pix = out;
    if (tw) *tw = dw;
    if (th) *th = dh;
    return 0;
}

