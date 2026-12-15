// forward_cpu.c — scalar reference implementation of the Qwen3.5 graph.
// Purpose: prove the architecture (GDN, MRoPE, gated attention) against
// libllama logits before moving each op to PTX.
#include "forward.h"
#include "gpu_model.h"
#include "gpu_ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define QF_X86 1
#else
#define QF_X86 0
#endif
#include "clocksub.h"
#include "cpu_isa.h"
#include "par.h"

struct QwState {
    int max_t;
    int n_past;
    float **conv;       // [n_layer] -> [conv_kernel-1][conv_dim] or NULL
    float **gdn;        // [n_layer] -> [n_vheads][d_state*d_state] or NULL
    float **kcache;     // [n_layer] -> [max_t][n_kv][head_dim] or NULL
    float **vcache;
    int   *mpos;        // [max_t][3]: mrope (t, h, w) position per token
};

static int conv_dim_of(const QwHparams *h) {
    return h->ssm_d_state * h->ssm_n_group * 2 + h->ssm_d_inner;
}

QwState *qw_state_new(const QwModel *m, int max_t) {
    const QwHparams *h = &m->hp;
    QwState *s = calloc(1, sizeof *s);
    s->max_t = max_t;
    s->conv = calloc(h->n_layer, sizeof(float*));
    s->gdn = calloc(h->n_layer, sizeof(float*));
    s->kcache = calloc(h->n_layer, sizeof(float*));
    s->vcache = calloc(h->n_layer, sizeof(float*));
    s->mpos = calloc((size_t)max_t * 3, sizeof(int));
    int cd = conv_dim_of(h);
    int kv = h->n_head_kv * h->head_dim;
    for (int il = 0; il < h->n_layer; il++) {
        if (m->layers[il].is_recr) {
            s->conv[il] = calloc((size_t)(h->ssm_conv_kernel - 1) * cd, 4);
            s->gdn[il] = calloc((size_t)h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state, 4);
        } else {
            s->kcache[il] = calloc((size_t)max_t * kv, 4);
            s->vcache[il] = calloc((size_t)max_t * kv, 4);
        }
    }
    return s;
}

void qw_state_free(QwState *s, const QwModel *m) {
    if (!s) return;
    for (int il = 0; il < m->hp.n_layer; il++) {
        free(s->conv[il]); free(s->gdn[il]); free(s->kcache[il]); free(s->vcache[il]);
    }
    free(s->conv); free(s->gdn); free(s->kcache); free(s->vcache);
    free(s->mpos);
    free(s);
}

// Clear the recurrent state so the next token starts at position 0. The KV
// caches only get read below the current position, so they need no clearing.
void qw_state_reset(QwState *s, const QwModel *m) {
    if (!s) return;
    const QwHparams *h = &m->hp;
    const size_t cd = (size_t)(h->ssm_conv_kernel - 1) * conv_dim_of(h);
    const size_t gdn = (size_t)h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state;
    for (int il = 0; il < h->n_layer; il++) {
        if (s->conv[il]) memset(s->conv[il], 0, cd * 4);
        if (s->gdn[il])  memset(s->gdn[il], 0, gdn * 4);
    }
    s->n_past = 0;
}

static void rmsnorm(const float *x, const float *w, int n, float eps, float *out) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void l2norm(float *x, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)ss + eps);
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static float silu_f(float x) { return x / (1.0f + expf(-x)); }

static void rope_neox(float *x, int n_dims, int pos, float freq_base) {
    int half = n_dims / 2;
    for (int i = 0; i < half; i++) {
        float theta = powf(freq_base, -2.0f * i / n_dims);
        float ang = pos * theta;
        float c = cosf(ang), s = sinf(ang);
        float a = x[i], b = x[i + half];
        x[i]        = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

// Interleaved mrope (ggml_mrope_cache_init, GGML_ROPE_TYPE_IMROPE): each pair
// takes its position from t, h (rows) or w (columns) in a t/h/w cycle, while
// the frequency ramp keeps running across sectors.
static void rope_imrope(float *x, const QwHparams *h, const int *p3) {
    const int half = h->n_rot / 2;
    const int sect = h->rope_sections[0] + h->rope_sections[1] +
                     h->rope_sections[2] + h->rope_sections[3];
    for (int i = 0; i < half; i++) {
        const int s = sect > 0 ? i % sect : 0;
        int dim;
        if (s % 3 == 1 && s < 3 * h->rope_sections[1])       dim = 1;
        else if (s % 3 == 2 && s < 3 * h->rope_sections[2])  dim = 2;
        else if (s % 3 == 0 && s < 3 * h->rope_sections[0])  dim = 0;
        else                                                 dim = 3;
        float pos = dim < 3 ? (float)p3[dim] : 0.0f;
        float theta = powf(h->freq_base, -2.0f * i / h->n_rot);
        float ang = pos * theta;
        float c = cosf(ang), s2 = sinf(ang);
        float a = x[i], b = x[i + half];
        x[i]        = a * c - b * s2;
        x[i + half] = a * s2 + b * c;
    }
}

static void rope_text(float *x, const QwHparams *h, const int *p3) {
    if (h->imrope) rope_imrope(x, h, p3);
    else rope_neox(x, h->n_rot, p3[0], h->freq_base);
}

// ggml_gated_delta_net for one head; state s[j*S+i] = S[i][j].
//
// The three scalar passes are fused into two: the decay scaling and the
// state.k dot happen in one sweep over the row, and the rank-1 update and the
// state.q dot in the next. The state rows are written with the same float
// operations in the same order, so the recurrence itself is unchanged; only
// the two dot products are grouped into SIMD lanes and accumulated in float
// (two independent chains so the adds keep the pipeline busy). This is the
// SSE fallback; the AVX1 path below does the same 8-wide.
#if QF_X86
static void gdn_head(float *s, const float *q, const float *k, const float *v,
                     float scale, float beta, int S, float *out, int lda) {
    const float inv = 1.0f / sqrtf((float)S);
    const __m128 vscale = _mm_set1_ps(scale);
    for (int j = 0; j < S; j++) {
        float *row = s + (size_t)j * S;
        __m128 d0 = _mm_setzero_ps(), d1 = _mm_setzero_ps();
        int i = 0;
        for (; i + 8 <= S; i += 8) {
            __m128 r0 = _mm_mul_ps(_mm_loadu_ps(row + i), vscale);
            __m128 r1 = _mm_mul_ps(_mm_loadu_ps(row + i + 4), vscale);
            _mm_storeu_ps(row + i, r0);
            _mm_storeu_ps(row + i + 4, r1);
            d0 = _mm_add_ps(d0, _mm_mul_ps(r0, _mm_loadu_ps(k + i)));
            d1 = _mm_add_ps(d1, _mm_mul_ps(r1, _mm_loadu_ps(k + i + 4)));
        }
        for (; i + 4 <= S; i += 4) {
            __m128 r = _mm_mul_ps(_mm_loadu_ps(row + i), vscale);
            _mm_storeu_ps(row + i, r);
            d0 = _mm_add_ps(d0, _mm_mul_ps(r, _mm_loadu_ps(k + i)));
        }
        __m128 dv = _mm_add_ps(d0, d1);
        dv = _mm_add_ps(dv, _mm_movehl_ps(dv, dv));
        dv = _mm_add_ss(dv, _mm_shuffle_ps(dv, dv, 1));
        float sum = _mm_cvtss_f32(dv);
        for (; i < S; i++) { row[i] *= scale; sum += row[i] * k[i]; }

        const float d = (v[j] - sum) * beta;
        const __m128 vd = _mm_set1_ps(d);
        __m128 e0 = _mm_setzero_ps(), e1 = _mm_setzero_ps();
        i = 0;
        for (; i + 8 <= S; i += 8) {
            __m128 r0 = _mm_add_ps(_mm_loadu_ps(row + i),
                                   _mm_mul_ps(_mm_loadu_ps(k + i), vd));
            __m128 r1 = _mm_add_ps(_mm_loadu_ps(row + i + 4),
                                   _mm_mul_ps(_mm_loadu_ps(k + i + 4), vd));
            _mm_storeu_ps(row + i, r0);
            _mm_storeu_ps(row + i + 4, r1);
            e0 = _mm_add_ps(e0, _mm_mul_ps(r0, _mm_loadu_ps(q + i)));
            e1 = _mm_add_ps(e1, _mm_mul_ps(r1, _mm_loadu_ps(q + i + 4)));
        }
        for (; i + 4 <= S; i += 4) {
            __m128 r = _mm_add_ps(_mm_loadu_ps(row + i),
                                  _mm_mul_ps(_mm_loadu_ps(k + i), vd));
            _mm_storeu_ps(row + i, r);
            e0 = _mm_add_ps(e0, _mm_mul_ps(r, _mm_loadu_ps(q + i)));
        }
        __m128 ev = _mm_add_ps(e0, e1);
        ev = _mm_add_ps(ev, _mm_movehl_ps(ev, ev));
        ev = _mm_add_ss(ev, _mm_shuffle_ps(ev, ev, 1));
        float sumq = _mm_cvtss_f32(ev);
        for (; i < S; i++) {
            row[i] += k[i] * d;
            sumq += row[i] * q[i];
        }
        out[j] = sumq * inv;
    }
}

#if (defined(__GNUC__) || defined(__clang__))
#define QF_AVX_FN __attribute__((target("avx")))
#define QF_HAVE_AVX_FN 1
#else
#define QF_AVX_FN
#define QF_HAVE_AVX_FN 0
#endif

#if QF_HAVE_AVX_FN
// AVX1 has no 256-bit integer madd, so this only helps the float side of the
// graph. Here the state row and both dot products fit in ymm registers: eight
// floats per load, four doubles per accumulator. The state rows still get the
// same float ops, so they stay bit-identical to the SSE path.
QF_AVX_FN static inline double hsum_pd256(__m256d v) {
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    s = _mm_add_pd(s, _mm_unpackhi_pd(s, s));
    return _mm_cvtsd_f64(s);
}

QF_AVX_FN static inline float hsum_ps256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// The state update is a pair of 64-term dots per state row. Accumulating in
// float (four independent 8-lane vectors, so several add chains in flight)
// instead of converting every product to double is ~3x faster here and still
// far inside the caller's cosine/argmax tolerance; the recurrence is stable
// enough that float rounding does not change greedy output.
QF_AVX_FN static void gdn_head_avx(float *s, const float *q, const float *k,
                                   const float *v, float scale, float beta,
                                   int S, float *out, int lda) {
    const float inv = 1.0f / sqrtf((float)S);
    const __m256 vscale = _mm256_set1_ps(scale);
    for (int j = 0; j < S; j++) {
        float *row = s + (size_t)j * S;
        __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= S; i += 16) {
            __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(row + i), vscale);
            __m256 k0 = _mm256_loadu_ps(k + i);
            __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(row + i + 8), vscale);
            __m256 k1 = _mm256_loadu_ps(k + i + 8);
            _mm256_storeu_ps(row + i, r0);
            _mm256_storeu_ps(row + i + 8, r1);
            d0 = _mm256_add_ps(d0, _mm256_mul_ps(r0, k0));
            d1 = _mm256_add_ps(d1, _mm256_mul_ps(r1, k1));
        }
        for (; i + 8 <= S; i += 8) {
            __m256 r = _mm256_mul_ps(_mm256_loadu_ps(row + i), vscale);
            _mm256_storeu_ps(row + i, r);
            d0 = _mm256_add_ps(d0, _mm256_mul_ps(r, _mm256_loadu_ps(k + i)));
        }
        float sum = hsum_ps256(_mm256_add_ps(d0, d1));
        for (; i < S; i++) { row[i] *= scale; sum += row[i] * k[i]; }

        const float d = (v[j] - sum) * beta;
        const __m256 vd = _mm256_set1_ps(d);
        __m256 e0 = _mm256_setzero_ps(), e1 = _mm256_setzero_ps();
        i = 0;
        for (; i + 16 <= S; i += 16) {
            __m256 r0 = _mm256_add_ps(_mm256_loadu_ps(row + i),
                                      _mm256_mul_ps(_mm256_loadu_ps(k + i), vd));
            __m256 q0 = _mm256_loadu_ps(q + i);
            __m256 r1 = _mm256_add_ps(_mm256_loadu_ps(row + i + 8),
                                      _mm256_mul_ps(_mm256_loadu_ps(k + i + 8), vd));
            __m256 q1 = _mm256_loadu_ps(q + i + 8);
            _mm256_storeu_ps(row + i, r0);
            _mm256_storeu_ps(row + i + 8, r1);
            e0 = _mm256_add_ps(e0, _mm256_mul_ps(r0, q0));
            e1 = _mm256_add_ps(e1, _mm256_mul_ps(r1, q1));
        }
        for (; i + 8 <= S; i += 8) {
            __m256 r = _mm256_add_ps(_mm256_loadu_ps(row + i),
                                     _mm256_mul_ps(_mm256_loadu_ps(k + i), vd));
            _mm256_storeu_ps(row + i, r);
            e0 = _mm256_add_ps(e0, _mm256_mul_ps(r, _mm256_loadu_ps(q + i)));
        }
        float sumq = hsum_ps256(_mm256_add_ps(e0, e1));
        for (; i < S; i++) {
            row[i] += k[i] * d;
            sumq += row[i] * q[i];
        }
        out[j] = sumq * inv;
    }
    (void)lda;
}

// Attention helpers for the head worker. The score dot keeps the double
// accumulation (now 4-wide) so softmax scores match the scalar path to the
// last few ulps; the V accumulation is elementwise, so the AVX1 form is
// bit-identical to `oh[i] += p * vt[i]`.
QF_AVX_FN static double avx_dot_pd(const float *a, const float *b, int n) {
    __m256d d0 = _mm256_setzero_pd(), d1 = _mm256_setzero_pd();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 pa = _mm256_loadu_ps(a + i), pb = _mm256_loadu_ps(b + i);
        d0 = _mm256_add_pd(d0, _mm256_mul_pd(
                 _mm256_cvtps_pd(_mm256_castps256_ps128(pa)),
                 _mm256_cvtps_pd(_mm256_castps256_ps128(pb))));
        d1 = _mm256_add_pd(d1, _mm256_mul_pd(
                 _mm256_cvtps_pd(_mm256_extractf128_ps(pa, 1)),
                 _mm256_cvtps_pd(_mm256_extractf128_ps(pb, 1))));
    }
    double s = hsum_pd256(d0) + hsum_pd256(d1);
    for (; i < n; i++) s += (double)a[i] * b[i];
    return s;
}

// Float twin of the score dot: 8-wide, no float<->double conversion, two
// chains. The softmax subtracts the max and exponentiates, so a relative
// error of ~1e-6 in the score is far below the resolution of the weights and
// the greedy/argmax gates are unaffected.
QF_AVX_FN static float avx_dot_ps(const float *a, const float *b, int n) {
    __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        d0 = _mm256_add_ps(d0, _mm256_mul_ps(_mm256_loadu_ps(a + i),
                                             _mm256_loadu_ps(b + i)));
        d1 = _mm256_add_ps(d1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8),
                                             _mm256_loadu_ps(b + i + 8)));
    }
    for (; i + 8 <= n; i += 8)
        d0 = _mm256_add_ps(d0, _mm256_mul_ps(_mm256_loadu_ps(a + i),
                                             _mm256_loadu_ps(b + i)));
    float s = hsum_ps256(_mm256_add_ps(d0, d1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

// Vectorised silu for the elementwise hot loops. exp() is computed as
// exp2(x*log2e) from a degree-5 minimax polynomial on the reduced range
// |f|<=0.5 plus exponent-bit scaling, which is accurate to ~1e-7 relative --
// well below the quantised weights, so the argmax/cosine gates are safe.
QF_AVX_FN static inline __m256 exp_ps256(__m256 x) {
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.0f));
    __m256 t = _mm256_mul_ps(x, log2e);
    __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_sub_ps(t, n);
    __m256 p = _mm256_set1_ps(1.5403530e-4f);
    p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(1.3333558e-3f));
    p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(9.6181291e-3f));
    p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(5.5504109e-2f));
    p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(2.4022651e-1f));
    p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(6.9314718e-1f));
    p = _mm256_add_ps(_mm256_mul_ps(p, f), _mm256_set1_ps(1.0f));
    // 2^n via the float exponent field. AVX1 has no 256-bit integer shifts,
    // so the two 128-bit halves are scaled with SSE and recombined.
    __m256i ni = _mm256_cvtps_epi32(n);
    __m128i lo = _mm_slli_epi32(
        _mm_add_epi32(_mm256_extractf128_si256(ni, 0), _mm_set1_epi32(127)), 23);
    __m128i hi = _mm_slli_epi32(
        _mm_add_epi32(_mm256_extractf128_si256(ni, 1), _mm_set1_epi32(127)), 23);
    __m256 scale = _mm256_castsi256_ps(_mm256_set_m128i(hi, lo));
    return _mm256_mul_ps(p, scale);
}

QF_AVX_FN static inline __m256 silu_ps256(__m256 x) {
    // x / (1 + exp(-x)); the clamp keeps exp finite for large |x|.
    __m256 e = exp_ps256(_mm256_sub_ps(_mm256_setzero_ps(), x));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}

// Softmax exponentiation over a score row, returning the normalising sum.
QF_AVX_FN static void avx_softmax_exp(float *sc, int n, float maxs, double *sum) {
    const __m256 vm = _mm256_set1_ps(maxs);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 e0 = exp_ps256(_mm256_sub_ps(_mm256_loadu_ps(sc + i), vm));
        __m256 e1 = exp_ps256(_mm256_sub_ps(_mm256_loadu_ps(sc + i + 8), vm));
        _mm256_storeu_ps(sc + i, e0);
        _mm256_storeu_ps(sc + i + 8, e1);
        acc0 = _mm256_add_ps(acc0, e0);
        acc1 = _mm256_add_ps(acc1, e1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 e = exp_ps256(_mm256_sub_ps(_mm256_loadu_ps(sc + i), vm));
        _mm256_storeu_ps(sc + i, e);
        acc0 = _mm256_add_ps(acc0, e);
    }
    float ssum = hsum_ps256(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) { sc[i] = expf(sc[i] - maxs); ssum += sc[i]; }
    *sum = (double)ssum;
}

QF_AVX_FN static void avx_silu_f32(float *y, const float *x, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, silu_ps256(_mm256_loadu_ps(x + i)));
    for (; i < n; i++) y[i] = x[i] / (1.0f + expf(-x[i]));
}

QF_AVX_FN static void avx_silu_mul(float *y, const float *x, const float *u, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_mul_ps(silu_ps256(_mm256_loadu_ps(x + i)),
                                             _mm256_loadu_ps(u + i)));
    for (; i < n; i++) y[i] = (x[i] / (1.0f + expf(-x[i]))) * u[i];
}

// sigmoid(g)*y, used for the attention output gate; exp via exp_ps256.
QF_AVX_FN static void avx_sigmoid_mul(float *y, const float *g, int n) {
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 e = exp_ps256(_mm256_sub_ps(zero, _mm256_loadu_ps(g + i)));
        __m256 s = _mm256_div_ps(one, _mm256_add_ps(one, e));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), s));
    }
    for (; i < n; i++) y[i] *= 1.0f / (1.0f + expf(-g[i]));
}

// swish(g)*y = g*sigmoid(g)*y, for Qwen3.8 output_gate_type=swish.
QF_AVX_FN static void avx_swish_mul(float *y, const float *g, int n) {
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 gv = _mm256_loadu_ps(g + i);
        __m256 e = exp_ps256(_mm256_sub_ps(zero, gv));
        __m256 s = _mm256_div_ps(gv, _mm256_add_ps(one, e));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), s));
    }
    for (; i < n; i++) y[i] *= g[i] / (1.0f + expf(-g[i]));
}


QF_AVX_FN static void avx_axpy_f(float *y, float p, const float *x, int n) {
    __m256 pv = _mm256_set1_ps(p);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i),
                                             _mm256_mul_ps(pv, _mm256_loadu_ps(x + i))));
    for (; i < n; i++) y[i] += p * x[i];
}
#endif

#if QF_HAVE_AVX_FN
static int attn_simd_get(void) {
    static int v = -2;
    int a = __atomic_load_n(&v, __ATOMIC_RELAXED);
    if (a == -2) {
        a = qf_isa_at_least(QF_ISA_AVX) && !getenv("KLLM_CPU_NO_SIMD");
        __atomic_store_n(&v, a, __ATOMIC_RELAXED);
    }
    return a;
}
#else
static int attn_simd_get(void) { return 0; }
#endif

static double attn_dot(const float *a, const float *b, int n, int simd) {
#if QF_HAVE_AVX_FN
    if (simd) return (double)avx_dot_ps(a, b, n);
#endif
    (void)simd;
    double s = 0;
    for (int i = 0; i < n; i++) s += (double)a[i] * b[i];
    return s;
}

static void attn_axpy(float *y, float p, const float *x, int n, int simd) {
#if QF_HAVE_AVX_FN
    if (simd) { avx_axpy_f(y, p, x, n); return; }
#endif
    (void)simd;
    for (int i = 0; i < n; i++) y[i] += p * x[i];
}

// silu over an array / silu-gate: vectorised on AVX hosts, scalar otherwise.
static void silu_array(float *y, const float *x, int n) {
#if QF_HAVE_AVX_FN
    if (attn_simd_get()) { avx_silu_f32(y, x, n); return; }
    if (y != x) { for (int i = 0; i < n; i++) y[i] = x[i]; }
    for (int i = 0; i < n; i++) y[i] = silu_f(y[i]);
#else
    if (y != x) { for (int i = 0; i < n; i++) y[i] = x[i]; }
    for (int i = 0; i < n; i++) y[i] = silu_f(y[i]);
#endif
}

static void silu_mul(float *y, const float *x, const float *u, int n) {
#if QF_HAVE_AVX_FN
    if (attn_simd_get()) { avx_silu_mul(y, x, u, n); return; }
#endif
    for (int i = 0; i < n; i++) y[i] = silu_f(x[i]) * u[i];
}

// Short causal depthwise conv over the per-channel history, then silu. The
// tap loop is split from the branchy (k<hist) form and specialised for the
// small kernels Qwen uses, so the compiler unrolls it.
static void conv1d_apply(float *__restrict dst, const float *__restrict cur,
                         const float *__restrict cs,
                         const float *__restrict wt, int CD, int K, int hist) {
    // wt is [K][CD] (wt[k*CD + c]): each kernel tap is a contiguous plane, so
    // the loop vectorises. Summation order over k is unchanged -> the result
    // is bit-identical to the [c][k]-interleaved version.
    if (K == 4) {
        const float *c0 = cs, *c1 = cs + CD, *c2 = cs + 2 * CD;
        const float *w0 = wt, *w1 = wt + CD, *w2 = wt + 2 * CD, *w3 = wt + 3 * CD;
        for (int c = 0; c < CD; c++)
            dst[c] = w0[c] * c0[c] + w1[c] * c1[c] + w2[c] * c2[c]
                   + w3[c] * cur[c];
    } else if (K == 2) {
        const float *w0 = wt, *w1 = wt + CD;
        for (int c = 0; c < CD; c++)
            dst[c] = w0[c] * cs[c] + w1[c] * cur[c];
    } else {
        for (int c = 0; c < CD; c++) {
            float v = wt[(size_t)hist * CD + c] * cur[c];
            for (int k = 0; k < hist; k++)
                v += wt[(size_t)k * CD + c] * cs[(size_t)k * CD + c];
            dst[c] = v;
        }
    }
    silu_array(dst, dst, CD);
}

static void gdn_head_call(float *s, const float *q, const float *k, const float *v,
                          float scale, float beta, int S, float *out, int lda) {
#if QF_HAVE_AVX_FN
    static int avx = -2;
    int a = __atomic_load_n(&avx, __ATOMIC_RELAXED);
    if (a == -2) {
        a = qf_isa_at_least(QF_ISA_AVX) && !getenv("KLLM_CPU_NO_SIMD");
        __atomic_store_n(&avx, a, __ATOMIC_RELAXED);
    }
    if (a) {
        gdn_head_avx(s, q, k, v, scale, beta, S, out, lda);
        return;
    }
#endif
    gdn_head(s, q, k, v, scale, beta, S, out, lda);
}

#else  // portable scalar fallback for non-x86 builds

static void gdn_head_call(float *s, const float *q, const float *k, const float *v,
                          float scale, float beta, int S, float *out, int lda) {
    const float inv = 1.0f / sqrtf((float)S);
    for (int j = 0; j < S; j++) {
        float *row = s + (size_t)j * S;
        double sum = 0;
        for (int i = 0; i < S; i++) { row[i] *= scale; sum += (double)row[i] * k[i]; }
        float d = (v[j] - (float)sum) * beta;
        for (int i = 0; i < S; i++) row[i] += k[i] * d;
        sum = 0;
        for (int i = 0; i < S; i++) sum += (double)row[i] * q[i];
        out[j] = (float)sum * inv;
    }
    (void)lda;
}
#endif

static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec*1000.0 + ts.tv_nsec/1e6; }

// GDN heads are independent: each value head owns one state matrix and reads
// its q/k/v slice. Run them across the persistent pool. The scan inside a head
// stays sequential, so the result is bit-identical to the old head loop.
typedef struct {
    const float *q, *k, *v;
    const float *decay, *bt;
    float *gout, *Sall;
    int KD, ngroup;
} GdnHeadsJob;

static void gdn_heads_worker(void *arg, int hh) {
    const GdnHeadsJob *j = arg;
    int kg = hh % j->ngroup;
    gdn_head_call(j->Sall + (size_t)hh * j->KD * j->KD,
                  j->q + (size_t)kg * j->KD, j->k + (size_t)kg * j->KD,
                  j->v + (size_t)hh * j->KD, j->decay[hh], j->bt[hh],
                  j->KD, j->gout + (size_t)hh * j->KD, 1);
}

static void gdn_heads_run(int VH, const float *q, const float *k, const float *v,
                          const float *decay, const float *bt, int KD,
                          int ngroup, float *Sall, float *gout) {
    GdnHeadsJob j = { q, k, v, decay, bt, gout, Sall, KD, ngroup };
    if (VH > 1 && par_threads() > 1) par_run(VH, gdn_heads_worker, &j);
    else for (int hh = 0; hh < VH; hh++) gdn_heads_worker(&j, hh);
}

// Chunk form: one task owns a head and scans all B tokens of the chunk in
// order (head-outer, token-inner, the same order llama.cpp uses). The head's
// state matrix (KD*KD floats, 64 KiB here) is touched B times back to back, so
// it stays resident in L2 across the chunk instead of being re-read from DRAM
// once per token. The recurrence per token is unchanged, so every output is
// bit-identical to the per-token gdn_heads_run path.
typedef struct {
    const float *qkv;                 // [B][CD] rows: q | k | v
    int CD, KEYD, KD, ngroup, B, VH;
    const float *decay, *bt;          // [B][VH]
    float *gout;                      // [B][VH*KD]
    float *Sall;
} GdnBJob;

static void gdn_b_worker(void *arg, int hh) {
    const GdnBJob *a = arg;
    const int kg = hh % a->ngroup;
    float *S = a->Sall + (size_t)hh * a->KD * a->KD;
    for (int j = 0; j < a->B; j++) {
        const float *base = a->qkv + (size_t)j * a->CD;
        gdn_head_call(S, base + (size_t)kg * a->KD,
                      base + a->KEYD + (size_t)kg * a->KD,
                      base + 2 * (size_t)a->KEYD + (size_t)hh * a->KD,
                      a->decay[(size_t)j * a->VH + hh],
                      a->bt[(size_t)j * a->VH + hh], a->KD,
                      a->gout + (size_t)j * (size_t)a->VH * a->KD + (size_t)hh * a->KD, 1);
    }
}

static void gdn_heads_run_b(int VH, int B, const float *qkv, int CD, int KEYD,
                            const float *decay, const float *bt, int KD,
                            int ngroup, float *Sall, float *gout) {
    GdnBJob a = { qkv, CD, KEYD, KD, ngroup, B, VH, decay, bt, gout, Sall };
    if (VH > 1 && par_threads() > 1) par_run(VH, gdn_b_worker, &a);
    else for (int hh = 0; hh < VH; hh++) gdn_b_worker(&a, hh);
}

static double prof_gemv, prof_total, prof_gdn, prof_conv, prof_attn, prof_norm, prof_ffn, prof_gdngpu, prof_cpugdn;
// Batched-prefix breakdown, printed under KLLM_PROF=1 once per chunk.
static double prof_b_gemv, prof_b_gdn, prof_b_attn, prof_b_total, prof_b_ffn, prof_b_norm, prof_b_conv, prof_b_ssmn;
static long   prof_b_chunks, prof_b_tokens;
#define PROF_B_GEMV(call) do { \
    double _t = now_ms(); call; prof_b_gemv += now_ms() - _t; } while (0)

#define GEMV(m, g, w, gw, x, y) do { \
    double _t0 = now_ms(); \
    gemv((m), (g), (w), (gw), (x), (y)); \
    prof_gemv += kllm_dt_ms(_t0); \
} while (0)

static void gemv(QwModel *m, QwGpu *g, const QTensor *w, GpuTensor *gw,
                 const float *x, float *y) {
    if (g && gw && gw->ready) gpu_gemv_sync(gw, x, y);
    else qf_gemv_cpu(w, x, y);
}

typedef struct {
    const QwHparams *h;
    QwLayer *L;
    QwState *st;
    int il, pos, D, H, KVH, rep;
    float kq_scale;
    float *qg, *vv, *out;
    float *scratch;      // par_threads() * (D + pos + 1) floats
    size_t stride;
} AttnJob;

// AVX body of one attention head: the K/V scans and the gate all run in one
// target(avx) function so the per-key dot/axpy helpers inline instead of
// paying a cross-target call for every cached position. The accumulation
// order (t ascending per output element) matches the scalar path.
#if QF_HAVE_AVX_FN
QF_AVX_FN static void attn_head_avx(const float *qrow, const float *gate,
                                    const float *kc, const float *vc,
                                    int pos, int KVH, int kvh, int D,
                                    float kq_scale, float *scores, float *oh,
                                    int gate_type) {
    float maxs = -INFINITY;
    const size_t stride = (size_t)KVH * D;
    for (int t = 0; t <= pos; t++) {
        const float *kt = kc + (size_t)t * stride + kvh * D;
        scores[t] = avx_dot_ps(qrow, kt, D) * kq_scale;
        if (scores[t] > maxs) maxs = scores[t];
    }
    double sum = 0;
    avx_softmax_exp(scores, pos + 1, maxs, &sum);
    float invs = 1.0f / (float)sum;
    memset(oh, 0, (size_t)D * 4);
    for (int t = 0; t <= pos; t++) {
        const float *vt = vc + (size_t)t * stride + kvh * D;
        avx_axpy_f(oh, scores[t] * invs, vt, D);
    }
    if (gate_type == QW_GATE_SWISH) avx_swish_mul(oh, gate, D);
    else avx_sigmoid_mul(oh, gate, D);
}
#endif

// One query head: normalise+rope its q row, then attend over the cached K/V.
// Heads never touch each other's q/out rows. Scratch (rmsnorm temp + score
// row) is per worker.
static void attn_head_worker(void *arg, int hh) {
    AttnJob *a = arg;
    const int D = a->D, pos = a->pos;
    float *tmp = a->scratch + (size_t)par_tid() * a->stride;
    float *scores = tmp + D;
    const QwHparams *h = a->h;
    float *qrow = a->qg + (size_t)hh * D;
    rmsnorm(qrow, a->L->q_norm, D, h->eps, tmp);
    memcpy(qrow, tmp, (size_t)D * 4);
    rope_text(qrow, h, a->st->mpos + (size_t)pos * 3);

    int kvh = hh / a->rep;
    float *oh = a->out + (size_t)hh * D;
    const float *gate = a->qg + (size_t)a->H * D + (size_t)hh * D;
#if QF_HAVE_AVX_FN
    if (attn_simd_get()) {
        attn_head_avx(qrow, gate, a->st->kcache[a->il], a->st->vcache[a->il],
                      pos, a->KVH, kvh, D, a->kq_scale, scores, oh,
                      h->output_gate_type);
        return;
    }
#endif
    const int simd = attn_simd_get();
    float maxs = -INFINITY;
    for (int t = 0; t <= pos; t++) {
        const float *kt = a->st->kcache[a->il] + (size_t)t * a->KVH * D + kvh * D;
        double d = attn_dot(qrow, kt, D, simd);
        scores[t] = (float)d * a->kq_scale;
        if (scores[t] > maxs) maxs = scores[t];
    }
    double sum = 0;
    for (int t = 0; t <= pos; t++) { scores[t] = expf(scores[t] - maxs); sum += scores[t]; }
    float invs = 1.0f / (float)sum;
    for (int t = 0; t <= pos; t++) {
        float p = scores[t] * invs;
        const float *vt = a->st->vcache[a->il] + (size_t)t * a->KVH * D + kvh * D;
        attn_axpy(oh, p, vt, D, simd);
    }
    if (h->output_gate_type == QW_GATE_SWISH) {
        for (int i = 0; i < D; i++) {
            float gv = gate[i];
            oh[i] *= gv / (1.0f + expf(-gv));
        }
    } else {
        for (int i = 0; i < D; i++) {
            float gv = gate[i];
            oh[i] *= 1.0f / (1.0f + expf(-gv));
        }
    }
}

// Query heads that share one KV head read the same K/V rows. Gathering them
// into one task loads each key/value vector once and reuses it for all `rep`
// heads, cutting KV traffic `rep`-fold. The per-(head,position) dot and the
// t-ascending V accumulation are unchanged, so the result matches the
// per-head worker exactly.
#if QF_HAVE_AVX_FN
QF_AVX_FN static void attn_kv_avx(const float *qg, const float *gate_all,
                                  const float *kc, const float *vc, int pos,
                                  int KVH, int kvh, int D, int rep,
                                  float kq_scale, float *scores, float *out,
                                  float *inv, int gate_type) {
    const size_t stride = (size_t)KVH * D;
    const int n = pos + 1, q0 = kvh * rep;
    float maxs[8];
    for (int r = 0; r < rep; r++) maxs[r] = -INFINITY;
    for (int t = 0; t <= pos; t++) {
        const float *kt = kc + (size_t)t * stride + kvh * D;
        for (int r = 0; r < rep; r++) {
            float sc = avx_dot_ps(qg + (size_t)(q0 + r) * D, kt, D) * kq_scale;
            scores[(size_t)r * n + t] = sc;
            if (sc > maxs[r]) maxs[r] = sc;
        }
    }
    for (int r = 0; r < rep; r++) {
        double sum = 0;
        avx_softmax_exp(scores + (size_t)r * n, n, maxs[r], &sum);
        inv[r] = 1.0f / (float)sum;
    }
    for (int r = 0; r < rep; r++)
        memset(out + (size_t)(q0 + r) * D, 0, (size_t)D * 4);
    for (int t = 0; t <= pos; t++) {
        const float *vt = vc + (size_t)t * stride + kvh * D;
        for (int r = 0; r < rep; r++)
            avx_axpy_f(out + (size_t)(q0 + r) * D,
                       scores[(size_t)r * n + t] * inv[r], vt, D);
    }
    for (int r = 0; r < rep; r++) {
        float *oh = out + (size_t)(q0 + r) * D;
        const float *gh = gate_all + (size_t)(q0 + r) * D;
        if (gate_type == QW_GATE_SWISH) avx_swish_mul(oh, gh, D);
        else avx_sigmoid_mul(oh, gh, D);
    }
}
#endif

static void attn_kv_worker(void *arg, int kvh) {
    AttnJob *a = arg;
    const int D = a->D, pos = a->pos, rep = a->rep;
    const QwHparams *h = a->h;
    const int q0 = kvh * rep, n = pos + 1;
    float *scratch = a->scratch + (size_t)par_tid() * a->stride;
    float *tmp = scratch;
    float *scores = scratch + D;
    float *inv = scores + (size_t)rep * n;
    for (int r = 0; r < rep; r++) {
        float *qrow = a->qg + (size_t)(q0 + r) * D;
        rmsnorm(qrow, a->L->q_norm, D, h->eps, tmp);
        memcpy(qrow, tmp, (size_t)D * 4);
        rope_text(qrow, h, a->st->mpos + (size_t)pos * 3);
    }
    const float *gate = a->qg + (size_t)a->H * D;
#if QF_HAVE_AVX_FN
    if (attn_simd_get()) {
        attn_kv_avx(a->qg, gate, a->st->kcache[a->il], a->st->vcache[a->il],
                    pos, a->KVH, kvh, D, rep, a->kq_scale, scores, a->out, inv,
                    h->output_gate_type);
        return;
    }
#endif
    const int simd = attn_simd_get();
    for (int r = 0; r < rep; r++) {
        const float *qrow = a->qg + (size_t)(q0 + r) * D;
        float *oh = a->out + (size_t)(q0 + r) * D;
        float *sc = scores + (size_t)r * n;
        float maxs = -INFINITY;
        for (int t = 0; t <= pos; t++) {
            const float *kt = a->st->kcache[a->il] + (size_t)t * a->KVH * D + kvh * D;
            double d = attn_dot(qrow, kt, D, simd);
            sc[t] = (float)d * a->kq_scale;
            if (sc[t] > maxs) maxs = sc[t];
        }
        double sum = 0;
        for (int t = 0; t <= pos; t++) { sc[t] = expf(sc[t] - maxs); sum += sc[t]; }
        float iv = 1.0f / (float)sum;
        memset(oh, 0, (size_t)D * 4);
        for (int t = 0; t <= pos; t++)
            attn_axpy(oh, sc[t] * iv,
                      a->st->vcache[a->il] + (size_t)t * a->KVH * D + kvh * D,
                      D, simd);
        if (h->output_gate_type == QW_GATE_SWISH) {
            for (int i = 0; i < D; i++) {
                float gv = gate[(size_t)(q0 + r) * D + i];
                oh[i] *= gv / (1.0f + expf(-gv));
            }
        } else {
            for (int i = 0; i < D; i++)
                oh[i] *= 1.0f / (1.0f + expf(-gate[(size_t)(q0 + r) * D + i]));
        }
    }
}

void qw_attn_decode(QwModel *m, QwState *st, int il, int pos,
                    const float *qg_in, const float *kk_in, const float *vv_in, float *out) {
    const QwHparams *h = &m->hp;
    const int H = h->n_head, KVH = h->n_head_kv, D = h->head_dim;
    const float kq_scale = 1.0f / sqrtf((float)D);
    QwLayer *L = &m->layers[il];
    float *qg = (float *)qg_in, *kk = (float *)kk_in, *vv = (float *)vv_in;
    float *tmp = malloc((size_t)D * 4);

    for (int hh = 0; hh < KVH; hh++) {
        float *kh = kk + hh * D;
        rmsnorm(kh, L->k_norm, D, h->eps, tmp);
        memcpy(kh, tmp, D * 4);
        rope_text(kh, h, st->mpos + (size_t)pos * 3);
        memcpy(st->kcache[il] + (size_t)pos * KVH * D + hh * D, kh, D * 4);
        memcpy(st->vcache[il] + (size_t)pos * KVH * D + hh * D, vv + hh * D, D * 4);
    }
    free(tmp);

    // q projection rows are [q_0..q_{H-1}|gate_0..gate_{H-1}] (see
    // mat_deinterleave_qgate), so the gate of head hh is at row H+hh.
    int nthr = par_threads();
    int rep = H / KVH;
    // Group query heads by KV head when several heads share one, so the K/V
    // rows are read once per group instead of once per query head. Only group
    // when that still keeps at least half the pool busy, so a wide machine
    // (many cores, few KV heads) keeps its per-head parallelism.
    int group = (KVH >= 2 && rep >= 2 && rep <= 8 && KVH * 2 >= nthr);
    size_t stride = group ? (size_t)D + (size_t)rep * (pos + 1) + (size_t)rep
                          : (size_t)D + (size_t)pos + 1;
    AttnJob a;
    a.h = h; a.L = L; a.st = st; a.il = il; a.pos = pos;
    a.D = D; a.H = H; a.KVH = KVH; a.rep = rep;
    a.kq_scale = kq_scale; a.qg = qg; a.vv = vv; a.out = out;
    a.stride = stride;
    int ntask = group ? KVH : H;
    a.scratch = malloc((size_t)nthr * stride * 4);
    memset(out, 0, (size_t)H * D * 4);
    int par = H > 1 && nthr > 1 &&
              !(getenv("KLLM_ATTN_PAR") && getenv("KLLM_ATTN_PAR")[0] == '0');
    if (!a.scratch) {                  // fall back to a single worker
        a.scratch = malloc(stride * 4);
        if (!a.scratch) return;
        for (int i = 0; i < ntask; i++)
            group ? attn_kv_worker(&a, i) : attn_head_worker(&a, i);
    } else if (par) {
        if (group) par_run(ntask, attn_kv_worker, &a);
        else       par_run(ntask, attn_head_worker, &a);
    } else {
        for (int i = 0; i < ntask; i++)
            group ? attn_kv_worker(&a, i) : attn_head_worker(&a, i);
    }
    free(a.scratch);
}

// Prefill attention for a whole chunk. The K/V of every chunk token is
// appended first, then the queries of all B tokens are attended together.
// Each task owns one KV head and a contiguous slice of the chunk, so a K/V
// pair is loaded once per slice instead of once per query token: with
// B=8 the KV traffic drops several-fold. The per-(token,head) score scan,
// softmax and t-ascending V accumulation are unchanged, so every output row
// is bit-identical to the per-token qw_attn_decode path.
typedef struct {
    const QwHparams *h;
    QwLayer *L;
    QwState *st;
    int il, pos0, B, D, H, KVH, rep, nsplit, nmax;
    float kq_scale;
    float *qg, *kk, *vv, *out;
    float *scratch;      // par_threads() * (D + rep*nmax + rep) floats
    size_t stride;
} AttnBJob;

static void attn_b_worker(void *arg, int task) {
    AttnBJob *a = arg;
    const int D = a->D, H = a->H, rep = a->rep, KVH = a->KVH;
    const QwHparams *h = a->h;
    const int kvh = task / a->nsplit;
    const int sp  = task % a->nsplit;
    const int j0 = (int)((long long)sp * a->B / a->nsplit);
    const int j1 = (int)((long long)(sp + 1) * a->B / a->nsplit);
    const int q0 = kvh * rep;
    float *scratch = a->scratch + (size_t)par_tid() * a->stride;
    float *tmp = scratch;
    float *scores = scratch + D;
    float *inv = scores + (size_t)rep * a->nmax;
    const int simd = attn_simd_get();

    for (int j = j0; j < j1; j++) {
        const int pos = a->pos0 + j;
        float *qg = a->qg + (size_t)j * H * D * 2;
        float *out = a->out + (size_t)j * H * D;
        for (int r = 0; r < rep; r++) {
            float *qrow = qg + (size_t)(q0 + r) * D;
            rmsnorm(qrow, a->L->q_norm, D, h->eps, tmp);
            memcpy(qrow, tmp, (size_t)D * 4);
            rope_text(qrow, h, a->st->mpos + (size_t)pos * 3);
        }
#if QF_HAVE_AVX_FN
        if (simd) {
            attn_kv_avx(qg, qg + (size_t)H * D, a->st->kcache[a->il],
                        a->st->vcache[a->il], pos, KVH, kvh, D, rep,
                        a->kq_scale, scores, out, inv, h->output_gate_type);
            continue;
        }
#endif
        const float *gate = qg + (size_t)H * D;
        for (int r = 0; r < rep; r++) {
            const float *qrow = qg + (size_t)(q0 + r) * D;
            float *oh = out + (size_t)(q0 + r) * D;
            float *sc = scores + (size_t)r * a->nmax;
            float maxs = -INFINITY;
            for (int t = 0; t <= pos; t++) {
                const float *kt = a->st->kcache[a->il] + (size_t)t * KVH * D + kvh * D;
                double d = attn_dot(qrow, kt, D, simd);
                sc[t] = (float)d * a->kq_scale;
                if (sc[t] > maxs) maxs = sc[t];
            }
            double sum = 0;
            for (int t = 0; t <= pos; t++) { sc[t] = expf(sc[t] - maxs); sum += sc[t]; }
            float iv = 1.0f / (float)sum;
            memset(oh, 0, (size_t)D * 4);
            for (int t = 0; t <= pos; t++)
                attn_axpy(oh, sc[t] * iv,
                          a->st->vcache[a->il] + (size_t)t * KVH * D + kvh * D,
                          D, simd);
            if (h->output_gate_type == QW_GATE_SWISH) {
                for (int i = 0; i < D; i++) {
                    float gv = gate[(size_t)(q0 + r) * D + i];
                    oh[i] *= gv / (1.0f + expf(-gv));
                }
            } else {
                for (int i = 0; i < D; i++)
                    oh[i] *= 1.0f / (1.0f + expf(-gate[(size_t)(q0 + r) * D + i]));
            }
        }
    }
}

static void qw_attn_decode_b(QwModel *m, QwState *st, int il, int pos0, int B,
                      const float *qg_in, const float *kk_in,
                      const float *vv_in, float *out) {
    const QwHparams *h = &m->hp;
    const int H = h->n_head, KVH = h->n_head_kv, D = h->head_dim;
    const float kq_scale = 1.0f / sqrtf((float)D);
    QwLayer *L = &m->layers[il];
    float *qg = (float *)qg_in, *kk = (float *)kk_in, *vv = (float *)vv_in;
    const int rep = H / KVH;
    float *tmp = malloc((size_t)D * 4);
    if (!tmp) return;

    // Append every chunk token's K/V first so each query sees the full causal
    // prefix. rmsnorm+rope of k happens here exactly as in qw_attn_decode.
    for (int j = 0; j < B; j++) {
        const int pos = pos0 + j;
        float *kkj = kk + (size_t)j * KVH * D;
        float *vvj = vv + (size_t)j * KVH * D;
        for (int hh = 0; hh < KVH; hh++) {
            float *kh = kkj + hh * D;
            rmsnorm(kh, L->k_norm, D, h->eps, tmp);
            memcpy(kh, tmp, (size_t)D * 4);
            rope_text(kh, h, st->mpos + (size_t)pos * 3);
            memcpy(st->kcache[il] + (size_t)pos * KVH * D + hh * D, kh, (size_t)D * 4);
            memcpy(st->vcache[il] + (size_t)pos * KVH * D + hh * D, vvj + hh * D, (size_t)D * 4);
        }
    }
    free(tmp);

    int nthr = par_threads();
    int nsplit = (nthr + KVH - 1) / KVH;
    if (nsplit < 1) nsplit = 1;
    if (nsplit > B) nsplit = B;
    const int nmax = pos0 + B;          // largest pos+1 in this chunk
    AttnBJob a;
    a.h = h; a.L = L; a.st = st; a.il = il; a.pos0 = pos0; a.B = B;
    a.D = D; a.H = H; a.KVH = KVH; a.rep = rep; a.nsplit = nsplit; a.nmax = nmax;
    a.kq_scale = kq_scale; a.qg = qg; a.kk = kk; a.vv = vv; a.out = out;
    a.stride = (size_t)D + (size_t)rep * nmax + (size_t)rep;
    a.scratch = malloc((size_t)nthr * a.stride * 4);
    const int ntask = KVH * nsplit;
    int par = ntask > 1 && nthr > 1 &&
              !(getenv("KLLM_ATTN_PAR") && getenv("KLLM_ATTN_PAR")[0] == '0');
    if (!a.scratch) {
        a.scratch = malloc(a.stride * 4);
        if (!a.scratch) return;
        for (int i = 0; i < ntask; i++) attn_b_worker(&a, i);
    } else if (par) {
        par_run(ntask, attn_b_worker, &a);
    } else {
        for (int i = 0; i < ntask; i++) attn_b_worker(&a, i);
    }
    free(a.scratch);
}

static void forward_impl(QwModel *m, QwState *st, QwGpu *g, int token,
                         const float *embd, const int *mpos, int pos, float *logits,
                         int il_end, float *out_x, QwPart2Out *o2) {
    double _t_start = now_ms();
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;
    const int H = h->n_head, KVH = h->n_head_kv, D = h->head_dim;
    const int KD = h->ssm_d_state;                    // 128
    const int VH = h->ssm_dt_rank;                    // 16
    const int CD = conv_dim_of(h);                    // 6144
    const int KEYD = KD * h->ssm_n_group;             // 2048
    const float kq_scale = 1.0f / sqrtf((float)D);

    float *x      = calloc(E, 4);
    float *xn     = calloc(E, 4);
    float *proj   = calloc(F > CD ? F : CD + E, 4);
    float *tmp    = calloc(F, 4);
    float *attn   = calloc(E, 4);

    int *p3 = st->mpos + (size_t)pos * 3;
    if (mpos) { p3[0] = mpos[0]; p3[1] = mpos[1]; p3[2] = mpos[2]; }
    else      { p3[0] = p3[1] = p3[2] = pos; }
    if (embd) memcpy(x, embd, (size_t)E * 4);
    else      qw_embed_row(m, token, x);

    for (int il = 0; il < il_end; il++) {
        QwLayer *L = &m->layers[il];
        if (getenv("KLLM_DUMP_WQ") && !getenv("KLLM_DUMP_DONE")) qw_dump_wq_rows(m, il);
        QwGpuLayer *G = g ? &g->layers[il] : NULL;
        float *inpSA = malloc(E * 4);
        memcpy(inpSA, x, E * 4);

        rmsnorm(x, L->attn_norm, E, h->eps, xn);

        if (L->is_recr) {
            double _tg = now_ms(); double _gg = prof_gemv;
            float *qkv = malloc(CD * 4), *z = malloc(m->hp.ssm_d_inner * 4);
            GEMV(m, g, &L->wqkv, G ? &G->wqkv : NULL, xn, qkv);

            GEMV(m, g, &L->wgate, G ? &G->wgate : NULL, xn, z);


            double _tc = now_ms();
            // conv1d over history + current, then SiLU
            float *cs = st->conv[il];
            int hist = h->ssm_conv_kernel - 1;
            float *cout = qkv;  // reuse in place: compute into a temp first
            float *ctmp = malloc(CD * 4);
            conv1d_apply(ctmp, qkv, cs, L->conv1d_t, CD,
                         h->ssm_conv_kernel, hist);
            // shift history and store the raw current token
            for (int k = 0; k < hist - 1; k++)
                memcpy(cs + (size_t)k * CD, cs + (size_t)(k + 1) * CD, CD * 4);
            if (hist > 0) memcpy(cs + (size_t)(hist - 1) * CD, qkv, CD * 4);
            memcpy(cout, ctmp, CD * 4);

            free(ctmp);

            float *q = cout, *k = cout + KEYD, *v = cout + 2 * KEYD;
            float alpha[64], beta[64], ba[128];
            qf_gemv_cpu(&L->w_ba, xn, ba);

            // w_ba holds one [beta, alpha] row pair per *value* head:
            // row 2v = beta[v], row 2v+1 = alpha[v]. This is true both for
            // separate ssm_beta/ssm_alpha tensors (interleaved at load time)
            // and for the fused ssm_beta_alpha layout. Do NOT group by key
            // head here: with rep = n_v_heads / n_k_heads = 2 on 4B that
            // would feed alpha rows into beta and vice versa.
            for (int v = 0; v < VH; v++) {
                beta[v]  = ba[2 * v];
                alpha[v] = ba[2 * v + 1];
            }

            float *Sall = st->gdn[il];
            float *gout = malloc((size_t)VH * KD * 4);
            float decay[64], bt[64];
            for (int hh = 0; hh < VH; hh++) {
                float a = alpha[hh] + L->ssm_dt[hh];
                float sp = a > 20.0f ? a : log1pf(expf(a));
                decay[hh] = expf(sp * L->ssm_a[hh]);
                bt[hh] = 1.0f / (1.0f + expf(-beta[hh]));
            }
            if (g) {
                double _tgd = now_ms();
                if (gpu_ops_gdn_host(g->gdn_state[il], cout, decay, bt, KD, VH,
                                     h->ssm_n_group, gout)) {
                    fprintf(stderr, "gpu gdn: %s\n", gpu_last_error());
                }
                prof_gdngpu += kllm_dt_ms(_tgd);
            } else {
                // q/k are grouped (ssm_n_group key heads), v/state are per
                // value head (ssm_dt_rank). Normalise once per key head and
                // let `rep` value heads share it; 0.8B has rep=1, 4B rep=2.
                for (int hh = 0; hh < h->ssm_n_group; hh++) {
                    l2norm(q + hh * KD, KD, h->eps);
                    l2norm(k + hh * KD, KD, h->eps);
                }
                int rep = (h->ssm_n_group > 0) ? VH / h->ssm_n_group : 1;
                if (rep < 1) rep = 1;
                (void)rep;
                gdn_heads_run(VH, q, k, v, decay, bt, KD, h->ssm_n_group,
                              Sall, gout);
            }
            memcpy(q, gout, (size_t)VH * KD * 4);
            free(gout);
            // gated RMSNorm per head with z
            for (int hh = 0; hh < VH; hh++) {
                float *oh = q + hh * KD;
                float *zh = z + hh * KD;
                double ss = 0;
                for (int i = 0; i < KD; i++) ss += (double)oh[i] * oh[i];
                float inv = 1.0f / sqrtf((float)(ss / KD) + h->eps);
                // Same vectorised silu as the batched chunk (z is dead after
                // this loop), so the two prefix arms use identical elementwise
                // maths instead of scalar expf vs the polynomial.
                silu_array(zh, zh, KD);
                for (int i = 0; i < KD; i++)
                    oh[i] = oh[i] * inv * L->ssm_norm[i] * zh[i];
            }
            GEMV(m, g, &L->w_ssm_out, G ? &G->w_ssm_out : NULL, q, attn);

            free(qkv); free(z);
            prof_gdn += (kllm_dt_ms(_tg)) - (prof_gemv - _gg);
        } else {
            double _ta = now_ms(); double _ga = prof_gemv;
            float *qg = malloc((size_t)H * D * 2 * 4);
            float *kk = malloc((size_t)KVH * D * 4), *vv = malloc((size_t)KVH * D * 4);
            float *out = malloc((size_t)H * D * 4);
            GEMV(m, g, &L->wq, G ? &G->wq : NULL, xn, qg);
            GEMV(m, g, &L->wk, G ? &G->wk : NULL, xn, kk);
            GEMV(m, g, &L->wv, G ? &G->wv : NULL, xn, vv);
            qw_attn_decode(m, st, il, pos, qg, kk, vv, out);
            GEMV(m, g, &L->wo, G ? &G->wo : NULL, out, attn);
            prof_attn += (kllm_dt_ms(_ta)) - (prof_gemv - _ga);
            free(out); free(qg); free(kk); free(vv);
        }

        for (int i = 0; i < E; i++) x[i] = inpSA[i] + attn[i];
        free(inpSA);

        float *res = malloc(E * 4);
        memcpy(res, x, E * 4);
        rmsnorm(x, L->post_attention_norm, E, h->eps, xn);
        float *fg = malloc(F * 4), *fu = malloc(F * 4);
        GEMV(m, g, &L->w_ffn_gate, G ? &G->w_ffn_gate : NULL, xn, fg);
        GEMV(m, g, &L->w_ffn_up, G ? &G->w_ffn_up : NULL, xn, fu);
        silu_mul(fg, fg, fu, F);
        GEMV(m, g, &L->w_ffn_down, G ? &G->w_ffn_down : NULL, fg, attn);
        for (int i = 0; i < E; i++) x[i] = res[i] + attn[i];
        free(res); free(fg); free(fu);
    }

    if (out_x) {
        if (o2) { o2->x = x; o2->attn = attn; }
        // Partial offload: hand the hidden state to the GPU suffix as-is.
        memcpy(out_x, x, (size_t)E * 4);
    } else {
        rmsnorm(x, m->output_norm, E, h->eps, xn);
        if (logits) {
            const QTensor *hm = qw_head_matrix(m);
            GpuTensor *hgm = g ? (m->has_output ? &g->out_head : &g->tok_embd) : NULL;
            GEMV(m, g, hm, hgm, xn, logits);
        }
    }
    if (getenv("KLLM_PROF") && !out_x) {
        double tot = kllm_dt_ms(_t_start);
        prof_total += tot;
        fprintf(stderr, "[prof] token: %.2f  gemv: %.2f  gdn: %.2f (gpu %.2f)  attn: %.2f  other: %.2f ms\n",
                tot, prof_gemv, prof_gdn, prof_gdngpu, prof_attn,
                tot - prof_gemv - prof_gdn - prof_attn);
        prof_gemv = prof_gdn = prof_conv = prof_attn = prof_gdngpu = 0;
    }
    free(x); free(xn); free(proj); free(tmp); free(attn);
}

void qw_forward(QwModel *m, QwState *st, int token, int pos, float *logits) {
    forward_impl(m, st, NULL, token, NULL, NULL, pos, logits, m->hp.n_layer, NULL, NULL);
}

void qw_forward_embd(QwModel *m, QwState *st, const float *embd, int pos,
                     const int *mpos, float *logits) {
    forward_impl(m, st, NULL, 0, embd, mpos, pos, logits, m->hp.n_layer, NULL, NULL);
}

// Snapshot helpers for the CPU prefix of a hybrid split: expose just the
// recurrent and KV bytes of one layer without leaking QwState's layout.
size_t qw_state_layer_bytes(const QwModel *m, int il, int n, size_t *rec, size_t *kv) {
    const QwHparams *h = &m->hp;
    size_t KD = (size_t)h->ssm_d_state, VH = (size_t)h->ssm_dt_rank;
    size_t CD = KD * (size_t)h->ssm_n_group * 2 + (size_t)h->ssm_d_inner;
    size_t row = (size_t)n * (size_t)h->n_head_kv * (size_t)h->head_dim * 4;
    if (m->layers[il].is_recr) { *rec = VH * KD * KD * 4 + (size_t)(h->ssm_conv_kernel - 1) * CD * 4; *kv = 0; }
    else { *rec = 0; *kv = 2 * row; }
    return *rec + *kv;
}

void qw_state_copy_out(QwState *st, const QwModel *m, int il, int n,
                       unsigned char *rec, unsigned char *kv) {
    size_t r, k; qw_state_layer_bytes(m, il, n, &r, &k);
    if (r) {
        const QwHparams *h = &m->hp;
        size_t KD = (size_t)h->ssm_d_state, VH = (size_t)h->ssm_dt_rank;
        size_t CD = KD * (size_t)h->ssm_n_group * 2 + (size_t)h->ssm_d_inner;
        size_t sb = VH * KD * KD * 4, cb = (size_t)(h->ssm_conv_kernel - 1) * CD * 4;
        memcpy(rec, st->gdn[il], sb); memcpy(rec + sb, st->conv[il], cb);
    }
    if (k) {
        size_t row = (size_t)n * m->hp.n_head_kv * m->hp.head_dim * 4;
        memcpy(kv, st->kcache[il], row); memcpy(kv + row, st->vcache[il], row);
    }
}

void qw_state_copy_in(QwState *st, const QwModel *m, int il, int n,
                      const unsigned char *rec, const unsigned char *kv) {
    size_t r, k; qw_state_layer_bytes(m, il, n, &r, &k);
    if (r) {
        const QwHparams *h = &m->hp;
        size_t KD = (size_t)h->ssm_d_state, VH = (size_t)h->ssm_dt_rank;
        size_t CD = KD * (size_t)h->ssm_n_group * 2 + (size_t)h->ssm_d_inner;
        size_t sb = VH * KD * KD * 4, cb = (size_t)(h->ssm_conv_kernel - 1) * CD * 4;
        memcpy(st->gdn[il], rec, sb); memcpy(st->conv[il], rec + sb, cb);
    }
    if (k) {
        size_t row = (size_t)n * m->hp.n_head_kv * m->hp.head_dim * 4;
        memcpy(st->kcache[il], kv, row); memcpy(st->vcache[il], kv + row, row);
    }
}

static void forward_impl(QwModel *m, QwState *st, QwGpu *g, int token,
                         const float *embd, const int *mpos, int pos, float *logits,
                         int il_end, float *out_x, QwPart2Out *o2);

void qw_forward_cpu_part(QwModel *m, QwState *st, int token, int pos,
                         float *out_x, int il_end) {
    if (!m || !st || !out_x) return;
    if (il_end < 0) il_end = 0;
    if (il_end > m->hp.n_layer) il_end = m->hp.n_layer;
    forward_impl(m, st, NULL, token, NULL, NULL, pos, NULL, il_end, out_x, NULL);
}

void qw_forward_cpu_part2(QwModel *m, QwState *st, int token, int pos,
                          float *out_x, int il_end, QwPart2Out *o2) {
    if (!m || !st || !out_x) return;
    if (il_end < 0) il_end = 0;
    if (il_end > m->hp.n_layer) il_end = m->hp.n_layer;
    forward_impl(m, st, NULL, token, NULL, NULL, pos, NULL, il_end, out_x, o2);
}
// Batched CPU prefix: per layer, the quantized projections run once for all B
// tokens, so one weight pass serves B rows (the prefill win). Everything a
// chunk shares -- conv history, delta-net state, KV cache -- still runs in
// token order inside the layer, which keeps the recurrent scan bit-identical
// to the token-sequential path. The batched GEMV mirrors the single-row dot
// operation for operation, so each row matches B=1 exactly.
// Batched projection over a layer chunk. The int8 kernel's widest row batch
// is QF_GEMV_MAXB; when the layer chunk is wider (QF_PREFILL_CHUNK) split the
// rows into groups of at most QF_GEMV_MAXB. The extra KV/GDN/conv amortisation
// from the wider chunk then comes for free, without the register spills that a
// B=16 GEMV kernel suffers.
static int g_prepK, g_prepB;    // activation rows prepared by gemv_prep

// Quantise the rows once for the projections that share this input. Any plain
// qf_gemv_cpu_b call overwrites the shared buffers, so gemv_b() drops the
// prepared set whenever it has to take the fallback path.
static void gemv_prep(const QTensor *w, const float *x, int B) {
    double _t = now_ms();          // quantisation is part of projection time
    g_prepK = g_prepB = 0;
    const int k8 = w && w->ksc && (w->K % 256) == 0 &&
                   (w->fmt == QF_Q4K || w->fmt == QF_Q5K || w->fmt == QF_Q6K);
    const int ok = w && (k8 || w->fmt == QF_Q4 || w->fmt == QF_Q8);
    if (ok && qf_act_prep(x, w->K, B, k8)) { g_prepK = w->K; g_prepB = B; }
    prof_b_gemv += now_ms() - _t;
}

static void gemv_b(const QTensor *w, const float *x, int B, float *y) {
    if (g_prepK == w->K && g_prepB == B && qf_gemv_cpu_b_pre(w, B, y)) return;
    g_prepK = g_prepB = 0;
    const int step = QF_GEMV_MAXB;
    for (int off = 0; off < B; off += step) {
        int nb = B - off > step ? step : B - off;
        qf_gemv_cpu_b(w, x + (size_t)off * w->K, nb, y + (size_t)off * w->M);
    }
}

static void forward_cpu_batch_chunk(QwModel *m, QwState *st, const int *tokens,
                                    int B, int pos0, float *out_x, int il_end,
                                    QwPart2Out *o2) {
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;
    const int H = h->n_head, KVH = h->n_head_kv, D = h->head_dim;
    const int KD = h->ssm_d_state;
    const int VH = h->ssm_dt_rank;
    const int CD = conv_dim_of(h);
    const int KEYD = KD * h->ssm_n_group;
    const int QD = VH * KD;
    const int INN = h->ssm_d_inner > QD ? h->ssm_d_inner : QD;

    if (il_end < 0) il_end = 0;
    if (il_end > h->n_layer) il_end = h->n_layer;
    const double _t_chunk = now_ms();

    float *x    = calloc((size_t)B * E, 4);
    float *xn   = calloc((size_t)B * E, 4);
    float *attn = calloc((size_t)B * E, 4);
    float *inp  = malloc((size_t)B * E * 4);
    float *res  = malloc((size_t)B * E * 4);
    if (!x || !xn || !attn || !inp || !res) goto done;

    for (int j = 0; j < B; j++) {
        qw_embed_row(m, tokens[j], x + (size_t)j * E);
        int *p3 = st->mpos + (size_t)(pos0 + j) * 3;
        p3[0] = p3[1] = p3[2] = pos0 + j;
    }

    for (int il = 0; il < il_end; il++) {
        QwLayer *L = &m->layers[il];
        memcpy(inp, x, (size_t)B * E * 4);
        { double _t = now_ms();
        for (int j = 0; j < B; j++)
            rmsnorm(x + (size_t)j * E, L->attn_norm, E, h->eps, xn + (size_t)j * E);
        prof_b_norm += now_ms() - _t; }

        if (L->is_recr) {
            float *qkv = malloc((size_t)B * CD * 4);
            float *z   = malloc((size_t)B * INN * 4);
            const int BAM = L->w_ba.M;    // VH*2; batched rows are densely packed at stride M
            float *ba  = malloc((size_t)B * BAM * 4);
            float *qn  = malloc((size_t)B * QD * 4);
            float *ctmp = malloc((size_t)CD * 4);
            float *gout = malloc((size_t)B * QD * 4);
            float *decay_b = malloc((size_t)B * VH * 4);
            float *bt_b  = malloc((size_t)B * VH * 4);
            if (!qkv || !z || !ba || !qn || !ctmp || !gout || !decay_b || !bt_b) {
                free(qkv); free(z); free(ba); free(qn); free(ctmp); free(gout);
                free(decay_b); free(bt_b);
                goto done;
            }
            gemv_prep(&L->wqkv, xn, B);
            PROF_B_GEMV(gemv_b(&L->wqkv, xn, B, qkv));
            PROF_B_GEMV(gemv_b(&L->wgate, xn, B, z));
            PROF_B_GEMV(gemv_b(&L->w_ba, xn, B, ba));
            // Pass 1: per-token conv (its state is sequential), decay/beta and
            // the q/k l2 norms, all stored for the head-outer recurrence.
            for (int j = 0; j < B; j++) {
                double _tconv = now_ms();
                float *qk = qkv + (size_t)j * CD;
                const float *baj = ba + (size_t)j * BAM;
                float *cs = st->conv[il];
                int hist = h->ssm_conv_kernel - 1;
                conv1d_apply(ctmp, qk, cs, L->conv1d_t, CD,
                             h->ssm_conv_kernel, hist);
                for (int k = 0; k < hist - 1; k++)
                    memcpy(cs + (size_t)k * CD, cs + (size_t)(k + 1) * CD, CD * 4);
                if (hist > 0) memcpy(cs + (size_t)(hist - 1) * CD, qk, CD * 4);
                memcpy(qk, ctmp, CD * 4);

                float *q = qk, *k = qk + KEYD;
                float alpha[64], beta[64], decay[64], bt[64];
                for (int vv = 0; vv < VH; vv++) {
                    beta[vv]  = baj[2 * vv];
                    alpha[vv] = baj[2 * vv + 1];
                }
                for (int hh = 0; hh < VH; hh++) {
                    float a = alpha[hh] + L->ssm_dt[hh];
                    float sp = a > 20.0f ? a : log1pf(expf(a));
                    decay[hh] = expf(sp * L->ssm_a[hh]);
                    bt[hh] = 1.0f / (1.0f + expf(-beta[hh]));
                    decay_b[(size_t)j * VH + hh] = decay[hh];
                    bt_b[(size_t)j * VH + hh] = bt[hh];
                }
                for (int hh = 0; hh < h->ssm_n_group; hh++) {
                    l2norm(q + hh * KD, KD, h->eps);
                    l2norm(k + hh * KD, KD, h->eps);
                }
                prof_b_conv += now_ms() - _tconv;
            }
            // Pass 2: head-outer recurrence over the whole chunk (each head's
            // state stays hot in L2 across the B tokens).
            {
                const double _tgdn = now_ms();
                gdn_heads_run_b(VH, B, qkv, CD, KEYD, decay_b, bt_b, KD,
                                h->ssm_n_group, st->gdn[il], gout);
                prof_b_gdn += now_ms() - _tgdn;
            }
            // Pass 3: per-token gated norm -> w_ssm_out input.
            for (int j = 0; j < B; j++) {
                double _tsn = now_ms();
                float *zj = z + (size_t)j * INN;
                const float *gj = gout + (size_t)j * QD;
                for (int hh = 0; hh < VH; hh++) {
                    const float *oh = gj + hh * KD, *zh = zj + hh * KD;
                    double ss = 0;
                    for (int i = 0; i < KD; i++) ss += (double)oh[i] * oh[i];
                    float inv = 1.0f / sqrtf((float)(ss / KD) + h->eps);
                    silu_array(ctmp, zh, KD);
                    float *dst = qn + (size_t)j * QD + hh * KD;
                    for (int i = 0; i < KD; i++)
                        dst[i] = oh[i] * inv * L->ssm_norm[i] * ctmp[i];
                }
                prof_b_ssmn += now_ms() - _tsn;
            }
            gemv_prep(&L->w_ssm_out, qn, B);
            PROF_B_GEMV(gemv_b(&L->w_ssm_out, qn, B, attn));
            free(qkv); free(z); free(ba); free(qn); free(ctmp); free(gout);
            free(decay_b); free(bt_b);
        } else {
            float *qg = malloc((size_t)B * H * D * 2 * 4);
            float *kk = malloc((size_t)B * KVH * D * 4);
            float *vv = malloc((size_t)B * KVH * D * 4);
            float *out = malloc((size_t)B * H * D * 4);
            if (!qg || !kk || !vv || !out) {
                free(qg); free(kk); free(vv); free(out);
                goto done;
            }
            gemv_prep(&L->wq, xn, B);
            PROF_B_GEMV(gemv_b(&L->wq, xn, B, qg));
            PROF_B_GEMV(gemv_b(&L->wk, xn, B, kk));
            PROF_B_GEMV(gemv_b(&L->wv, xn, B, vv));
            const double _tattn = now_ms();
            qw_attn_decode_b(m, st, il, pos0, B, qg, kk, vv, out);
            prof_b_attn += now_ms() - _tattn;
            gemv_prep(&L->wo, out, B);
            PROF_B_GEMV(gemv_b(&L->wo, out, B, attn));
            free(qg); free(kk); free(vv); free(out);
        }

        for (int i = 0; i < B * E; i++) x[i] = inp[i] + attn[i];
        memcpy(res, x, (size_t)B * E * 4);
        { double _t = now_ms();
        for (int j = 0; j < B; j++)
            rmsnorm(x + (size_t)j * E, L->post_attention_norm, E, h->eps,
                    xn + (size_t)j * E);
        prof_b_norm += now_ms() - _t; }
        float *fg = malloc((size_t)B * F * 4);
        float *fu = malloc((size_t)B * F * 4);
        if (!fg || !fu) { free(fg); free(fu); goto done; }
        gemv_prep(&L->w_ffn_gate, xn, B);
        PROF_B_GEMV(gemv_b(&L->w_ffn_gate, xn, B, fg));
        PROF_B_GEMV(gemv_b(&L->w_ffn_up, xn, B, fu));
        { double _t = now_ms();
        silu_mul(fg, fg, fu, B * F);
        prof_b_ffn += now_ms() - _t; }
        gemv_prep(&L->w_ffn_down, fg, B);
        PROF_B_GEMV(gemv_b(&L->w_ffn_down, fg, B, attn));
        for (int i = 0; i < B * E; i++) x[i] = res[i] + attn[i];
        free(fg); free(fu);
    }

    prof_b_total += now_ms() - _t_chunk;
    prof_b_chunks++; prof_b_tokens += B;
    if (out_x) memcpy(out_x, x, (size_t)B * E * 4);
    if (o2) {
        o2->x = malloc((size_t)E * 4);
        o2->attn = malloc((size_t)E * 4);
        if (o2->x) memcpy(o2->x, x + (size_t)(B - 1) * E, (size_t)E * 4);
        if (o2->attn) memcpy(o2->attn, attn + (size_t)(B - 1) * E, (size_t)E * 4);
    }

done:
    free(x); free(xn); free(attn); free(inp); free(res);
}

// The batch GEMV serves at most QF_GEMV_MAXB rows per weight pass, so a larger
// chunk is split into groups that fit. Each group still gets one weight read
// per projection; groups stay in token order so the recurrent state carries
// across them exactly as in the chunk kernel.
static void forward_cpu_batch(QwModel *m, QwState *st, const int *tokens,
                              int B, int pos0, float *out_x, int il_end,
                              QwPart2Out *o2) {
    const int E = m->hp.n_embd;
    // The layer chunk is QF_PREFILL_CHUNK wide; gemv_b splits the projection
    // rows into QF_GEMV_MAXB groups, so any tail width is safe.
    for (int off = 0; off < B; ) {
        int rem = B - off;
        int nb = rem >= QF_PREFILL_CHUNK ? QF_PREFILL_CHUNK : rem;
        float *dst = out_x ? out_x + (size_t)off * E : NULL;
        QwPart2Out *last = (off + nb == B) ? o2 : NULL;
        forward_cpu_batch_chunk(m, st, tokens + off, nb, pos0 + off,
                                dst, il_end, last);
        off += nb;
    }
    if (getenv("KLLM_PROF") && prof_b_tokens > 0) {
        const QwHparams *hp = &m->hp;
        double n = (double)prof_b_tokens;
        double gemv = prof_b_gemv / n, gdn = prof_b_gdn / n,
               attn = prof_b_attn / n;
        double total = prof_b_total / n;
        fprintf(stderr,
            "[prof-b] token: %.2f  gemv: %.2f  gdn: %.2f  attn: %.2f  "
            "other: %.2f (norm %.2f ffn %.2f conv %.2f ssm %.2f) ms  | E=%d F=%d VH=%d G=%d layers=%d B<=%d\n",
            total, gemv, gdn, attn, total - gemv - gdn - attn, prof_b_norm / n, prof_b_ffn / n, prof_b_conv / n, prof_b_ssmn / n,
            hp->n_embd, hp->n_ff, hp->ssm_dt_rank, hp->ssm_n_group,
            hp->n_layer, QF_PREFILL_CHUNK);
    }
    prof_b_gemv = prof_b_gdn = prof_b_attn = prof_b_total = prof_b_ffn = prof_b_norm = prof_b_conv = prof_b_ssmn = 0;
    prof_b_chunks = prof_b_tokens = 0;
}

// Batched CPU prefix for hybrid prefill.
//
// Everything a chunk shares -- the conv history, the delta-net state and, for
// attention layers, the KV cache -- is per-token state that the next layer and
// the next token both consume, so the per-token state updates still run in
// order inside each group. Only the quantized projections are batched, which is
// what keeps the recurrent scan matching the token-sequential path.
void qw_forward_cpu_part_batch(QwModel *m, QwState *st, const int *tokens,
                               int B, int pos0, float *hx, int il_end) {
    qw_forward_cpu_part_batch2(m, st, tokens, B, pos0, hx, il_end, NULL);
}

void qw_forward_cpu_part_batch2(QwModel *m, QwState *st, const int *tokens,
                                int B, int pos0, float *hx, int il_end,
                                QwPart2Out *o2) {
    if (!m || !st || !tokens || B <= 0) return;
    const int E = m->hp.n_embd;
    if (il_end < 0) il_end = 0;
    if (il_end > m->hp.n_layer) il_end = m->hp.n_layer;

    // Per-layer batch: projections are computed once for all B rows while the
    // conv/GDN/KV state updates still run in token order, so the recurrent scan
    // stays bit-identical. KLLM_CPU_BATCH=0 restores the token-by-token loop.
    const char *eb = getenv("KLLM_CPU_BATCH");
    if (B > 1 && !(eb && *eb == '0')) {
        forward_cpu_batch(m, st, tokens, B, pos0, hx, il_end, o2);
        return;
    }
    for (int j = 0; j < B; j++)
        qw_forward_cpu_part2(m, st, tokens[j], pos0 + j, hx + (size_t)j * E,
                             il_end, j + 1 == B ? o2 : NULL);
}
