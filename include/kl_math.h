// kl_math.h — small header-only math helpers shared by the CPU backends.
#ifndef KEPLER_KL_MATH_H
#define KEPLER_KL_MATH_H

#include <math.h>
#include <stddef.h>

static inline float kl_silu_f(float x) { return x / (1.0f + expf(-x)); }
static inline float kl_sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

static inline float kl_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

// RMS-normalise one row with an optional per-column weight (out may alias x).
static inline void kl_rmsnorm_row(const float *x, const float *w, int n,
                                  float eps, float *out) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    if (w) for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
    else   for (int i = 0; i < n; i++) out[i] = x[i] * inv;
}

static inline void kl_rmsnorm_rows(const float *x, const float *w, int rows,
                                   int cols, float eps, float *out) {
    for (int r = 0; r < rows; r++)
        kl_rmsnorm_row(x + (size_t)r * (size_t)cols, w, cols, eps,
                       out + (size_t)r * (size_t)cols);
}

// NEOX RoPE. When `factors` is set it divides the frequency per pair.
static inline void kl_rope_neox(float *x, int n_dims, float pos,
                                float freq_base, const float *factors) {
    int half = n_dims / 2;
    for (int i = 0; i < half; i++) {
        float theta = powf(freq_base, -2.0f * i / n_dims);
        if (factors) theta /= factors[i];
        float ang = pos * theta;
        float c = cosf(ang), s = sinf(ang);
        float a = x[i], b = x[i + half];
        x[i]        = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

#endif
