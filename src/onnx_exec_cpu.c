// onnx_exec_cpu.c — CPU math/data-parallel operator implementations and their
// workers (elementwise, unary, cast, reductions, softmax, matmul, quantize,
// conv/convtranspose, layernorm, random). Shape and data-movement ops live in
// onnx_exec_cpu_shape.c; shared helpers in onnx_exec.c; device ops in
// onnx_exec_gpu.c. See onnx_exec.c for the dispatcher and operator tables.
#include "onnx_exec_internal.h"
#include "backend_ops.h"
#include "gemm_f32.h"
#include "cpu_isa.h"
#include "par.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define EW_SSE2 1
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define KLLM_HAVE_AVX_KERNELS 1
#endif

static const float *fp(const OtTensor *t) { return (const float *)t->data; }
static float *fw(OtTensor *t) { return (float *)t->data; }

// Integer pow (ONNX Pow on shape tensors); a negative exponent has no
// meaningful integer result and is left at zero.
static int64_t i_pow(int64_t b, int64_t e) {
    if (e < 0) return 0;
    int64_t r = 1;
    while (e) {
        if (e & 1) r *= b;
        b *= b;
        e >>= 1;
    }
    return r;
}

// ---- parallel helpers for hot elementwise loops ---------------------------
typedef struct {
    int kind;
    const void *a, *b;
    void *o;
    int nd;
    int64_t od[OX_MAX_DIM];
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM];
    size_t rows, cols;
    int is64;
} EwJob;

// Source offsets of the first element of output row `row` (all dims but the
// last). The last dim is walked with its own stride inside the worker.
static void ew_row_offsets(const EwJob *j, size_t row, size_t *ia, size_t *ib) {
    *ia = *ib = 0;
    for (int d = j->nd - 2; d >= 0; d--) {
        size_t idx = row % (size_t)j->od[d];
        row /= (size_t)j->od[d];
        *ia += idx * j->sa[d];
        *ib += idx * j->sb[d];
    }
}

static void ew_arith_worker(void *arg, int id) {
    const EwJob *j = arg;
    size_t ia, ib;
    ew_row_offsets(j, (size_t)id, &ia, &ib);
    size_t la = j->sa[j->nd - 1], lb = j->sb[j->nd - 1];
    size_t base = (size_t)id * j->cols;
    if (j->is64) {
        const int64_t *va = j->a, *vb = j->b;
        int64_t *vo = j->o;
        for (size_t q = 0; q < j->cols; q++, ia += la, ib += lb) {
            int64_t av = va[ia], bv = vb[ib];
            switch (j->kind) {
            case EW_ADD: vo[base + q] = av + bv; break;
            case EW_SUB: vo[base + q] = av - bv; break;
            case EW_MUL: vo[base + q] = av * bv; break;
            case EW_DIV: vo[base + q] = bv ? av / bv : 0; break;
            case EW_POW: vo[base + q] = i_pow(av, bv); break;
            }
        }
    } else {
        const float *va = j->a, *vb = j->b;
        float *vo = j->o;
        for (size_t q = 0; q < j->cols; q++, ia += la, ib += lb) {
            float av = va[ia], bv = vb[ib];
            switch (j->kind) {
            case EW_ADD: vo[base + q] = av + bv; break;
            case EW_SUB: vo[base + q] = av - bv; break;
            case EW_MUL: vo[base + q] = av * bv; break;
            case EW_DIV: vo[base + q] = av / bv; break;
            }
        }
    }
}

static inline float un_apply(int kind, float v, float p);

#ifdef EW_SSE2
// Vector expf with ~1e-7 relative accuracy (degree-6 polynomial after range
// reduction). Used by Erf/Sigmoid/Tanh, whose scalar libm calls were the last
// large non-GEMM cost in the Silero graphs.
static inline __m128 un_exp_ps(__m128 x) {
    const __m128 hi = _mm_set1_ps(88.0f);
    const __m128 lo = _mm_set1_ps(-87.0f);
    x = _mm_min_ps(_mm_max_ps(x, lo), hi);
    const __m128 log2e = _mm_set1_ps(1.44269504088896341f);
    const __m128 magic = _mm_set1_ps(12582912.0f); // 1.5 * 2^23
    __m128 y = _mm_add_ps(_mm_mul_ps(x, log2e), magic);
    __m128 nf = _mm_sub_ps(y, magic);
    __m128 r = _mm_sub_ps(x, _mm_mul_ps(nf, _mm_set1_ps(0.693145751953125f)));
    r = _mm_sub_ps(r, _mm_mul_ps(nf, _mm_set1_ps(1.428606765330187e-6f)));
    __m128 poly = _mm_set1_ps(1.3888889e-3f);
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(8.3333338e-3f));
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(4.1666668e-2f));
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(1.6666667e-1f));
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(0.5f));
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(1.0f));
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(1.0f));
    __m128i ni = _mm_cvttps_epi32(nf);
    __m128i bits = _mm_slli_epi32(_mm_add_epi32(ni, _mm_set1_epi32(127)), 23);
    return _mm_mul_ps(poly, _mm_castsi128_ps(bits));
}

static inline __m128 un_erf_ps(__m128 x) {
    const __m128 signmask = _mm_set1_ps(-0.0f);
    __m128 sign = _mm_and_ps(x, signmask);
    __m128 ax = _mm_andnot_ps(signmask, x);
    // Abramowitz & Stegun 7.1.26, max absolute error ~1.5e-7.
    __m128 den = _mm_add_ps(_mm_set1_ps(1.0f),
                            _mm_mul_ps(ax, _mm_set1_ps(0.3275911f)));
    __m128 t = _mm_rcp_ps(den);
    t = _mm_mul_ps(t, _mm_sub_ps(_mm_set1_ps(2.0f), _mm_mul_ps(den, t)));
    __m128 poly = _mm_set1_ps(1.061405429f);
    poly = _mm_add_ps(_mm_mul_ps(poly, t), _mm_set1_ps(-1.453152027f));
    poly = _mm_add_ps(_mm_mul_ps(poly, t), _mm_set1_ps(1.421413741f));
    poly = _mm_add_ps(_mm_mul_ps(poly, t), _mm_set1_ps(-0.284496736f));
    poly = _mm_add_ps(_mm_mul_ps(poly, t), _mm_set1_ps(0.254829592f));
    poly = _mm_mul_ps(poly, t);
    __m128 e = un_exp_ps(_mm_mul_ps(_mm_sub_ps(_mm_setzero_ps(), ax), ax));
    __m128 y = _mm_sub_ps(_mm_set1_ps(1.0f), _mm_mul_ps(poly, e));
    return _mm_or_ps(_mm_andnot_ps(signmask, y), sign);
}

static inline __m128 un_sincos_ps(__m128 x, int want_cos);

#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static inline __m256 un_exp_ps_avx(__m256 x) {
    const __m256 hi = _mm256_set1_ps(88.0f);
    const __m256 lo = _mm256_set1_ps(-87.0f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 magic = _mm256_set1_ps(12582912.0f);
    __m256 y = _mm256_add_ps(_mm256_mul_ps(x, log2e), magic);
    __m256 nf = _mm256_sub_ps(y, magic);
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(nf, _mm256_set1_ps(0.693145751953125f)));
    r = _mm256_sub_ps(r, _mm256_mul_ps(nf, _mm256_set1_ps(1.428606765330187e-6f)));
    __m256 poly = _mm256_set1_ps(1.3888889e-3f);
    poly = _mm256_add_ps(_mm256_mul_ps(poly, r), _mm256_set1_ps(8.3333338e-3f));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, r), _mm256_set1_ps(4.1666668e-2f));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, r), _mm256_set1_ps(1.6666667e-1f));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, r), _mm256_set1_ps(0.5f));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, r), _mm256_set1_ps(1.0f));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, r), _mm256_set1_ps(1.0f));
    __m128i ni0 = _mm_cvttps_epi32(_mm256_castps256_ps128(nf));
    __m128i ni1 = _mm_cvttps_epi32(_mm256_extractf128_ps(nf, 1));
    __m128i one = _mm_set1_epi32(127);
    __m128i b0 = _mm_slli_epi32(_mm_add_epi32(ni0, one), 23);
    __m128i b1 = _mm_slli_epi32(_mm_add_epi32(ni1, one), 23);
    __m256i bits = _mm256_insertf128_si256(_mm256_castsi128_si256(b0), b1, 1);
    return _mm256_mul_ps(poly, _mm256_castsi256_ps(bits));
}

__attribute__((target("avx")))
static inline __m256 un_erf_ps_avx(__m256 x) {
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    __m256 sign = _mm256_and_ps(x, signmask);
    __m256 ax = _mm256_andnot_ps(signmask, x);
    __m256 den = _mm256_add_ps(_mm256_set1_ps(1.0f),
                               _mm256_mul_ps(ax, _mm256_set1_ps(0.3275911f)));
    __m256 t = _mm256_rcp_ps(den);
    t = _mm256_mul_ps(t, _mm256_sub_ps(_mm256_set1_ps(2.0f),
                                        _mm256_mul_ps(den, t)));
    __m256 poly = _mm256_set1_ps(1.061405429f);
    poly = _mm256_add_ps(_mm256_mul_ps(poly, t), _mm256_set1_ps(-1.453152027f));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, t), _mm256_set1_ps(1.421413741f));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, t), _mm256_set1_ps(-0.284496736f));
    poly = _mm256_add_ps(_mm256_mul_ps(poly, t), _mm256_set1_ps(0.254829592f));
    poly = _mm256_mul_ps(poly, t);
    __m256 e = un_exp_ps_avx(_mm256_mul_ps(_mm256_sub_ps(_mm256_setzero_ps(), ax), ax));
    __m256 y = _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(poly, e));
    return _mm256_or_ps(_mm256_andnot_ps(signmask, y), sign);
}

__attribute__((target("avx")))
static void un_range_erf_avx(const float *va, float *vo, size_t lo, size_t hi) {
    size_t i = lo;
    for (; i + 8 <= hi; i += 8) {
        __m256 v = _mm256_loadu_ps(va + i);
        _mm256_storeu_ps(vo + i, un_erf_ps_avx(v));
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_NEQ_UQ));
        if (mask)
            for (int k = 0; k < 8; k++)
                if (mask & (1 << k)) vo[i + k] = erff(va[i + k]);
    }
    for (; i + 4 <= hi; i += 4) {
        __m128 v = _mm_loadu_ps(va + i);
        _mm_storeu_ps(vo + i, un_erf_ps(v));
        int mask = _mm_movemask_ps(_mm_cmpneq_ps(v, v));
        if (mask)
            for (int k = 0; k < 4; k++)
                if (mask & (1 << k)) vo[i + k] = erff(va[i + k]);
    }
    for (; i < hi; i++) vo[i] = erff(va[i]);
}

__attribute__((target("avx")))
static inline __m256 un_sincos_ps_avx(__m256 x, int want_cos) {
    const __m256d pio2 = _mm256_set1_pd(1.57079632679489661923);
    const __m256d invpio2 = _mm256_set1_pd(0.63661977236758134308);
    __m256d x0 = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
    __m256d x1 = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
    __m128i q0 = _mm256_cvtpd_epi32(_mm256_mul_pd(x0, invpio2));
    __m128i q1 = _mm256_cvtpd_epi32(_mm256_mul_pd(x1, invpio2));
    __m256d r0 = _mm256_sub_pd(x0, _mm256_mul_pd(_mm256_cvtepi32_pd(q0), pio2));
    __m256d r1 = _mm256_sub_pd(x1, _mm256_mul_pd(_mm256_cvtepi32_pd(q1), pio2));
    __m256 r = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm256_cvtpd_ps(r0)), _mm256_cvtpd_ps(r1), 1);
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 sp = _mm256_add_ps(_mm256_set1_ps(1.0f / 362880.0f),
                  _mm256_mul_ps(r2, _mm256_set1_ps(-1.0f / 5040.0f)));
    sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(1.0f / 120.0f));
    sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(-1.0f / 6.0f));
    sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(1.0f));
    __m256 sv = _mm256_mul_ps(r, sp);
    __m256 cp = _mm256_add_ps(_mm256_set1_ps(1.0f / 40320.0f),
                  _mm256_mul_ps(r2, _mm256_set1_ps(-1.0f / 720.0f)));
    cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(1.0f / 24.0f));
    cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(-0.5f));
    cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(1.0f));
    __m128i one = _mm_set1_epi32(1);
    __m128i two = _mm_set1_epi32(2);
    __m128i swap0 = _mm_cmpeq_epi32(_mm_and_si128(q0, one), one);
    __m128i swap1 = _mm_cmpeq_epi32(_mm_and_si128(q1, one), one);
    __m128i neg0, neg1;
    if (!want_cos) {
        neg0 = _mm_cmpeq_epi32(_mm_and_si128(q0, two), two);
        neg1 = _mm_cmpeq_epi32(_mm_and_si128(q1, two), two);
    } else {
        __m128i qp0 = _mm_add_epi32(q0, one);
        __m128i qp1 = _mm_add_epi32(q1, one);
        neg0 = _mm_cmpeq_epi32(_mm_and_si128(qp0, two), two);
        neg1 = _mm_cmpeq_epi32(_mm_and_si128(qp1, two), two);
    }
    __m256 first = want_cos ? cp : sv;
    __m256 second = want_cos ? sv : cp;
    __m256 swapf = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_castsi128_ps(swap0)),
        _mm_castsi128_ps(swap1), 1);
    __m256 v = _mm256_or_ps(_mm256_and_ps(swapf, second),
                            _mm256_andnot_ps(swapf, first));
    __m256 negf = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_castsi128_ps(neg0)),
        _mm_castsi128_ps(neg1), 1);
    __m256 sign = _mm256_and_ps(negf, _mm256_set1_ps(-0.0f));
    return _mm256_xor_ps(v, sign);
}

__attribute__((target("avx")))
static inline void un_sincos2_ps_avx(__m256 x, __m256 *out_cos, __m256 *out_sin) {
    const __m256d pio2 = _mm256_set1_pd(1.57079632679489661923);
    const __m256d invpio2 = _mm256_set1_pd(0.63661977236758134308);
    __m256d x0 = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
    __m256d x1 = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
    __m128i q0 = _mm256_cvtpd_epi32(_mm256_mul_pd(x0, invpio2));
    __m128i q1 = _mm256_cvtpd_epi32(_mm256_mul_pd(x1, invpio2));
    __m256d r0 = _mm256_sub_pd(x0, _mm256_mul_pd(_mm256_cvtepi32_pd(q0), pio2));
    __m256d r1 = _mm256_sub_pd(x1, _mm256_mul_pd(_mm256_cvtepi32_pd(q1), pio2));
    __m256 r = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm256_cvtpd_ps(r0)), _mm256_cvtpd_ps(r1), 1);
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 sp = _mm256_add_ps(_mm256_set1_ps(1.0f / 362880.0f),
                  _mm256_mul_ps(r2, _mm256_set1_ps(-1.0f / 5040.0f)));
    sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(1.0f / 120.0f));
    sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(-1.0f / 6.0f));
    sp = _mm256_add_ps(_mm256_mul_ps(sp, r2), _mm256_set1_ps(1.0f));
    __m256 sv = _mm256_mul_ps(r, sp);
    __m256 cp = _mm256_add_ps(_mm256_set1_ps(1.0f / 40320.0f),
                  _mm256_mul_ps(r2, _mm256_set1_ps(-1.0f / 720.0f)));
    cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(1.0f / 24.0f));
    cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(-0.5f));
    cp = _mm256_add_ps(_mm256_mul_ps(cp, r2), _mm256_set1_ps(1.0f));
    __m128i one = _mm_set1_epi32(1);
    __m128i two = _mm_set1_epi32(2);
    __m128i swap0 = _mm_cmpeq_epi32(_mm_and_si128(q0, one), one);
    __m128i swap1 = _mm_cmpeq_epi32(_mm_and_si128(q1, one), one);
    __m128i sneg0 = _mm_cmpeq_epi32(_mm_and_si128(q0, two), two);
    __m128i sneg1 = _mm_cmpeq_epi32(_mm_and_si128(q1, two), two);
    __m128i qp0 = _mm_add_epi32(q0, one);
    __m128i qp1 = _mm_add_epi32(q1, one);
    __m128i cneg0 = _mm_cmpeq_epi32(_mm_and_si128(qp0, two), two);
    __m128i cneg1 = _mm_cmpeq_epi32(_mm_and_si128(qp1, two), two);
    __m256 swapf = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_castsi128_ps(swap0)),
        _mm_castsi128_ps(swap1), 1);
    __m256 vsin = _mm256_or_ps(_mm256_and_ps(swapf, cp),
                               _mm256_andnot_ps(swapf, sv));
    __m256 vcos = _mm256_or_ps(_mm256_and_ps(swapf, sv),
                               _mm256_andnot_ps(swapf, cp));
    __m256 snegf = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_castsi128_ps(sneg0)),
        _mm_castsi128_ps(sneg1), 1);
    __m256 cnegf = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_castsi128_ps(cneg0)),
        _mm_castsi128_ps(cneg1), 1);
    *out_sin = _mm256_xor_ps(vsin, _mm256_and_ps(snegf, _mm256_set1_ps(-0.0f)));
    *out_cos = _mm256_xor_ps(vcos, _mm256_and_ps(cnegf, _mm256_set1_ps(-0.0f)));
}

__attribute__((target("avx")))
static void un_range_tr_avx(int kind, const float *va, float *vo,
                            size_t lo, size_t hi) {
    size_t i = lo;
    if (kind == UN_EXP) {
        const __m256 hi_v = _mm256_set1_ps(87.0f);
        for (; i + 8 <= hi; i += 8) {
            __m256 v = _mm256_loadu_ps(va + i);
            __m256 av = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v);
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(av, hi_v, _CMP_GE_OQ)) |
                       _mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_NEQ_UQ));
            if (!mask) {
                _mm256_storeu_ps(vo + i, un_exp_ps_avx(v));
            } else {
                for (int k = 0; k < 8; k++) vo[i + k] = expf(va[i + k]);
            }
        }
        for (; i + 4 <= hi; i += 4) {
            __m128 v = _mm_loadu_ps(va + i);
            __m128 av = _mm_andnot_ps(_mm_set1_ps(-0.0f), v);
            int mask = _mm_movemask_ps(_mm_cmpge_ps(av, _mm_set1_ps(87.0f))) |
                       _mm_movemask_ps(_mm_cmpneq_ps(v, v));
            if (!mask) {
                _mm_storeu_ps(vo + i, un_exp_ps(v));
            } else {
                for (int k = 0; k < 4; k++) vo[i + k] = expf(va[i + k]);
            }
        }
        for (; i < hi; i++) vo[i] = expf(va[i]);
        return;
    }
    if (kind == UN_SIGMOID) {
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 zero = _mm256_setzero_ps();
        for (; i + 8 <= hi; i += 8) {
            __m256 v = _mm256_loadu_ps(va + i);
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_NEQ_UQ));
            if (!mask) {
                __m256 e = un_exp_ps_avx(_mm256_sub_ps(zero, v));
                _mm256_storeu_ps(vo + i, _mm256_div_ps(one, _mm256_add_ps(one, e)));
            } else {
                for (int k = 0; k < 8; k++)
                    vo[i + k] = 1.0f / (1.0f + expf(-va[i + k]));
            }
        }
        for (; i + 4 <= hi; i += 4) {
            __m128 v = _mm_loadu_ps(va + i);
            int mask = _mm_movemask_ps(_mm_cmpneq_ps(v, v));
            if (!mask) {
                __m128 e = un_exp_ps(_mm_sub_ps(_mm_setzero_ps(), v));
                _mm_storeu_ps(vo + i, _mm_div_ps(_mm_set1_ps(1.0f),
                                                 _mm_add_ps(_mm_set1_ps(1.0f), e)));
            } else {
                for (int k = 0; k < 4; k++)
                    vo[i + k] = 1.0f / (1.0f + expf(-va[i + k]));
            }
        }
        for (; i < hi; i++) vo[i] = 1.0f / (1.0f + expf(-va[i]));
        return;
    }
    if (kind == UN_TANH) {
        const __m256 one = _mm256_set1_ps(1.0f);
        for (; i + 8 <= hi; i += 8) {
            __m256 v = _mm256_loadu_ps(va + i);
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_NEQ_UQ));
            if (!mask) {
                __m256 e = un_exp_ps_avx(_mm256_mul_ps(v, _mm256_set1_ps(2.0f)));
                _mm256_storeu_ps(vo + i, _mm256_div_ps(_mm256_sub_ps(e, one),
                                                       _mm256_add_ps(e, one)));
            } else {
                for (int k = 0; k < 8; k++) vo[i + k] = tanhf(va[i + k]);
            }
        }
        for (; i + 4 <= hi; i += 4) {
            __m128 v = _mm_loadu_ps(va + i);
            int mask = _mm_movemask_ps(_mm_cmpneq_ps(v, v));
            if (!mask) {
                __m128 e = un_exp_ps(_mm_mul_ps(v, _mm_set1_ps(2.0f)));
                _mm_storeu_ps(vo + i, _mm_div_ps(_mm_sub_ps(e, _mm_set1_ps(1.0f)),
                                                 _mm_add_ps(e, _mm_set1_ps(1.0f))));
            } else {
                for (int k = 0; k < 4; k++) vo[i + k] = tanhf(va[i + k]);
            }
        }
        for (; i < hi; i++) vo[i] = tanhf(va[i]);
        return;
    }
    int is_cos = kind == UN_COS;
    const __m256 limit = _mm256_set1_ps(100000.0f);
    for (; i + 8 <= hi; i += 8) {
        __m256 v = _mm256_loadu_ps(va + i);
        __m256 av = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(av, limit, _CMP_GT_OQ)) |
                   _mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_NEQ_UQ));
        if (!mask) {
            _mm256_storeu_ps(vo + i, un_sincos_ps_avx(v, is_cos));
        } else {
            for (int k = 0; k < 8; k++)
                vo[i + k] = is_cos ? cosf(va[i + k]) : sinf(va[i + k]);
        }
    }
    {
        const __m128 limit4 = _mm_set1_ps(100000.0f);
        for (; i + 4 <= hi; i += 4) {
            __m128 v = _mm_loadu_ps(va + i);
            __m128 av = _mm_andnot_ps(_mm_set1_ps(-0.0f), v);
            int mask = _mm_movemask_ps(_mm_cmpgt_ps(av, limit4)) |
                       _mm_movemask_ps(_mm_cmpneq_ps(v, v));
            if (!mask) {
                _mm_storeu_ps(vo + i, un_sincos_ps(v, is_cos));
            } else {
                for (int k = 0; k < 4; k++)
                    vo[i + k] = is_cos ? cosf(va[i + k]) : sinf(va[i + k]);
            }
        }
    }
    for (; i < hi; i++) vo[i] = is_cos ? cosf(va[i]) : sinf(va[i]);
}
#endif

// Vector sin/cos: double-precision range reduction by pi/2, then degree-9/8
// float polynomials on [-pi/4, pi/4] with quadrant sign/swap selection.
static inline __m128 un_sincos_ps(__m128 x, int want_cos) {
    const __m128d pio2 = _mm_set1_pd(1.57079632679489661923);
    const __m128d invpio2 = _mm_set1_pd(0.63661977236758134308);
    __m128d x0 = _mm_cvtps_pd(x);
    __m128d x1 = _mm_cvtps_pd(_mm_movehl_ps(x, x));
    __m128i q0 = _mm_cvtpd_epi32(_mm_mul_pd(x0, invpio2));
    __m128i q1 = _mm_cvtpd_epi32(_mm_mul_pd(x1, invpio2));
    __m128d r0 = _mm_sub_pd(x0, _mm_mul_pd(_mm_cvtepi32_pd(q0), pio2));
    __m128d r1 = _mm_sub_pd(x1, _mm_mul_pd(_mm_cvtepi32_pd(q1), pio2));
    __m128 r = _mm_movelh_ps(_mm_cvtpd_ps(r0), _mm_cvtpd_ps(r1));
    __m128i q = _mm_unpacklo_epi64(q0, q1);
    __m128 r2 = _mm_mul_ps(r, r);
    __m128 sp = _mm_add_ps(_mm_set1_ps(1.0f / 362880.0f),
              _mm_mul_ps(r2, _mm_set1_ps(-1.0f / 5040.0f)));
    sp = _mm_add_ps(_mm_mul_ps(sp, r2), _mm_set1_ps(1.0f / 120.0f));
    sp = _mm_add_ps(_mm_mul_ps(sp, r2), _mm_set1_ps(-1.0f / 6.0f));
    sp = _mm_add_ps(_mm_mul_ps(sp, r2), _mm_set1_ps(1.0f));
    __m128 sv = _mm_mul_ps(r, sp);
    __m128 cp = _mm_add_ps(_mm_set1_ps(1.0f / 40320.0f),
              _mm_mul_ps(r2, _mm_set1_ps(-1.0f / 720.0f)));
    cp = _mm_add_ps(_mm_mul_ps(cp, r2), _mm_set1_ps(1.0f / 24.0f));
    cp = _mm_add_ps(_mm_mul_ps(cp, r2), _mm_set1_ps(-0.5f));
    cp = _mm_add_ps(_mm_mul_ps(cp, r2), _mm_set1_ps(1.0f));
    __m128i one = _mm_set1_epi32(1);
    __m128i two = _mm_set1_epi32(2);
    __m128i swap = _mm_cmpeq_epi32(_mm_and_si128(q, one), one);
    __m128i neg;
    if (!want_cos) {
        neg = _mm_cmpeq_epi32(_mm_and_si128(q, two), two);
    } else {
        __m128i qp1 = _mm_add_epi32(q, one);
        neg = _mm_cmpeq_epi32(_mm_and_si128(qp1, two), two);
    }
    __m128 first = want_cos ? cp : sv;
    __m128 second = want_cos ? sv : cp;
    __m128 swapf = _mm_castsi128_ps(swap);
    __m128 v = _mm_or_ps(_mm_and_ps(swapf, second),
                         _mm_andnot_ps(swapf, first));
    __m128 sign = _mm_and_ps(_mm_castsi128_ps(neg),
                             _mm_set1_ps(-0.0f));
    return _mm_xor_ps(v, sign);
}

// Apply a unary op over [lo, hi), with SSE2 fast paths for the transcendental
// kinds that dominate the vocoder/acoustic graphs.
static void un_range(int kind, const float *va, float *vo,
                     size_t lo, size_t hi, float p) {
    size_t i = lo;
#ifdef KLLM_HAVE_AVX_KERNELS
    if (qf_isa_at_least(QF_ISA_AVX) &&
        (kind == UN_EXP || kind == UN_SIGMOID || kind == UN_TANH ||
         kind == UN_SIN || kind == UN_COS)) {
        un_range_tr_avx(kind, va, vo, lo, hi);
        return;
    }
#endif
    switch (kind) {
    case UN_ERF:
#ifdef KLLM_HAVE_AVX_KERNELS
        if (qf_isa_at_least(QF_ISA_AVX)) {
            un_range_erf_avx(va, vo, lo, hi);
            return;
        }
#endif
        for (; i + 4 <= hi; i += 4) {
            __m128 v = _mm_loadu_ps(va + i);
            _mm_storeu_ps(vo + i, un_erf_ps(v));
            // Non-finite inputs fall back to libm for exact NaN/Inf.
            int mask = _mm_movemask_ps(_mm_cmpneq_ps(v, v));
            if (mask)
                for (int k = 0; k < 4; k++)
                    if (mask & (1 << k)) vo[i + k] = erff(va[i + k]);
        }
        for (; i < hi; i++) vo[i] = erff(va[i]);
        return;
    case UN_EXP:
        for (; i + 4 <= hi; i += 4) {
            __m128 v = _mm_loadu_ps(va + i);
            __m128 av = _mm_andnot_ps(_mm_set1_ps(-0.0f), v);
            int mask = _mm_movemask_ps(_mm_cmpge_ps(av, _mm_set1_ps(87.0f))) |
                       _mm_movemask_ps(_mm_cmpneq_ps(v, v));
            if (!mask) {
                _mm_storeu_ps(vo + i, un_exp_ps(v));
            } else {
                for (int k = 0; k < 4; k++) vo[i + k] = expf(va[i + k]);
            }
        }
        for (; i < hi; i++) vo[i] = expf(va[i]);
        return;
    case UN_SIGMOID:
        for (; i + 4 <= hi; i += 4) {
            __m128 v = _mm_loadu_ps(va + i);
            int mask = _mm_movemask_ps(_mm_cmpneq_ps(v, v));
            if (!mask) {
                __m128 e = un_exp_ps(_mm_sub_ps(_mm_setzero_ps(), v));
                _mm_storeu_ps(vo + i,
                              _mm_div_ps(_mm_set1_ps(1.0f),
                                         _mm_add_ps(_mm_set1_ps(1.0f), e)));
            } else {
                for (int k = 0; k < 4; k++)
                    vo[i + k] = 1.0f / (1.0f + expf(-va[i + k]));
            }
        }
        for (; i < hi; i++) vo[i] = 1.0f / (1.0f + expf(-va[i]));
        return;
    case UN_TANH:
        for (; i + 4 <= hi; i += 4) {
            __m128 v = _mm_loadu_ps(va + i);
            int mask = _mm_movemask_ps(_mm_cmpneq_ps(v, v));
            if (!mask) {
                __m128 e = un_exp_ps(_mm_mul_ps(v, _mm_set1_ps(2.0f)));
                _mm_storeu_ps(vo + i,
                              _mm_div_ps(_mm_sub_ps(e, _mm_set1_ps(1.0f)),
                                         _mm_add_ps(e, _mm_set1_ps(1.0f))));
            } else {
                for (int k = 0; k < 4; k++) vo[i + k] = tanhf(va[i + k]);
            }
        }
        for (; i < hi; i++) vo[i] = tanhf(va[i]);
        return;
    case UN_SIN:
    case UN_COS: {
        int is_cos = kind == UN_COS;
        const __m128 limit = _mm_set1_ps(100000.0f);
        for (; i + 4 <= hi; i += 4) {
            __m128 v = _mm_loadu_ps(va + i);
            __m128 av = _mm_andnot_ps(_mm_set1_ps(-0.0f), v);
            int mask = _mm_movemask_ps(_mm_cmpgt_ps(av, limit)) |
                       _mm_movemask_ps(_mm_cmpneq_ps(v, v));
            if (!mask) {
                _mm_storeu_ps(vo + i, un_sincos_ps(v, is_cos));
            } else {
                for (int k = 0; k < 4; k++)
                    vo[i + k] = is_cos ? cosf(va[i + k]) : sinf(va[i + k]);
            }
        }
        for (; i < hi; i++) vo[i] = is_cos ? cosf(va[i]) : sinf(va[i]);
        return;
    }
    default: break;
    }
    for (; i < hi; i++) vo[i] = un_apply(kind, va[i], p);
}
#else
static void un_range(int kind, const float *va, float *vo,
                     size_t lo, size_t hi, float p) {
    for (size_t i = lo; i < hi; i++) vo[i] = un_apply(kind, va[i], p);
}
#endif

static inline float un_apply(int kind, float v, float p) {
    switch (kind) {
    case UN_SQRT: return sqrtf(v);
    case UN_RECIP: return 1.0f / v;
    case UN_SIGMOID: return 1.0f / (1.0f + expf(-v));
    case UN_TANH: return tanhf(v);
    case UN_EXP: return expf(v);
    case UN_NEG: return -v;
    case UN_CEIL: return ceilf(v);
    case UN_FLOOR: return floorf(v);
    case UN_ERF: return erff(v);
    case UN_RELU: return v > 0 ? v : 0;
    case UN_LEAKY: return v > 0 ? v : v * p;
    case UN_SOFTPLUS: return v > 20 ? v : log1pf(expf(v));
    case UN_ABS: return fabsf(v);
    case UN_SIN: return sinf(v);
    case UN_COS: return cosf(v);
    case UN_ROUND: return nearbyintf(v);
    default: return 0;
    }
}

typedef struct {
    int kind;
    const void *a;
    void *o;
    size_t n, chunk;
    float p;               // LeakyRelu slope
} UnJob;

static void un_worker(void *arg, int id) {
    const UnJob *j = arg;
    size_t lo = (size_t)id * j->chunk;
    size_t hi = lo + j->chunk;
    if (hi > j->n) hi = j->n;
    const float *va = j->a;
    float *vo = j->o;
    if (j->kind == UN_ISNAN) {
        for (size_t i = lo; i < hi; i++) ((uint8_t *)j->o)[i] = isnan(va[i]) ? 1 : 0;
        return;
    }
    un_range(j->kind, va, vo, lo, hi, j->p);
}

// ---- cast / dynamic quantize workers --------------------------------------

typedef struct {
    const void *a;
    void *o;
    int from, to;
    size_t n;
} CastJob;

#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static void cast_f32_f64_range_avx(const float *a, double *o, size_t lo, size_t hi) {
    size_t i = lo;
    for (; i + 8 <= hi; i += 8) {
        __m256 v = _mm256_loadu_ps(a + i);
        __m128 lo4 = _mm256_castps256_ps128(v);
        __m128 hi4 = _mm256_extractf128_ps(v, 1);
        _mm256_storeu_pd(o + i, _mm256_cvtps_pd(lo4));
        _mm256_storeu_pd(o + i + 4, _mm256_cvtps_pd(hi4));
    }
    for (; i + 4 <= hi; i += 4) {
        __m128 v = _mm_loadu_ps(a + i);
        _mm_storeu_pd(o + i, _mm_cvtps_pd(v));
        _mm_storeu_pd(o + i + 2, _mm_cvtps_pd(_mm_movehl_ps(v, v)));
    }
    for (; i < hi; i++) o[i] = (double)a[i];
}

__attribute__((target("avx")))
static void cast_f64_f32_range_avx(const double *a, float *o, size_t lo, size_t hi) {
    size_t i = lo;
    for (; i + 8 <= hi; i += 8) {
        __m128 f0 = _mm256_cvtpd_ps(_mm256_loadu_pd(a + i));
        __m128 f1 = _mm256_cvtpd_ps(_mm256_loadu_pd(a + i + 4));
        _mm256_storeu_ps(o + i, _mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1));
    }
    for (; i + 4 <= hi; i += 4) {
        __m128 f0 = _mm_cvtpd_ps(_mm_loadu_pd(a + i));
        __m128 f1 = _mm_cvtpd_ps(_mm_loadu_pd(a + i + 2));
        _mm_storeu_ps(o + i, _mm_movelh_ps(f0, f1));
    }
    for (; i < hi; i++) o[i] = (float)a[i];
}
#endif

static void cast_worker(void *arg, int id) {
    const CastJob *j = arg;
    size_t lo, hi, chunk;
    ox_par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
    if (j->from == ONNX_FLOAT && j->to == ONNX_DOUBLE) {
        const float *a = j->a;
        double *o = j->o;
#ifdef KLLM_HAVE_AVX_KERNELS
        if (qf_isa_at_least(QF_ISA_AVX)) {
            cast_f32_f64_range_avx(a, o, lo, hi);
            return;
        }
#endif
        size_t i = lo;
#ifdef EW_SSE2
        for (; i + 4 <= hi; i += 4) {
            __m128 v = _mm_loadu_ps(a + i);
            _mm_storeu_pd(o + i, _mm_cvtps_pd(v));
            _mm_storeu_pd(o + i + 2, _mm_cvtps_pd(_mm_movehl_ps(v, v)));
        }
#endif
        for (; i < hi; i++) o[i] = (double)a[i];
        return;
    }
    if (j->from == ONNX_DOUBLE && j->to == ONNX_FLOAT) {
        const double *a = j->a;
        float *o = j->o;
#ifdef KLLM_HAVE_AVX_KERNELS
        if (qf_isa_at_least(QF_ISA_AVX)) {
            cast_f64_f32_range_avx(a, o, lo, hi);
            return;
        }
#endif
        size_t i = lo;
#ifdef EW_SSE2
        for (; i + 4 <= hi; i += 4) {
            __m128 f0 = _mm_cvtpd_ps(_mm_loadu_pd(a + i));
            __m128 f1 = _mm_cvtpd_ps(_mm_loadu_pd(a + i + 2));
            _mm_storeu_ps(o + i, _mm_movelh_ps(f0, f1));
        }
#endif
        for (; i < hi; i++) o[i] = (float)a[i];
        return;
    }
    for (size_t i = lo; i < hi; i++) {
        double v;
        switch (j->from) {
        case ONNX_FLOAT: v = ((const float *)j->a)[i]; break;
        case ONNX_DOUBLE: v = ((const double *)j->a)[i]; break;
        case ONNX_INT64: v = (double)((const int64_t *)j->a)[i]; break;
        case ONNX_INT32: v = (double)((const int32_t *)j->a)[i]; break;
        case ONNX_UINT8: v = (double)((const uint8_t *)j->a)[i]; break;
        case ONNX_INT8: v = (double)((const int8_t *)j->a)[i]; break;
        default: v = (double)((const uint8_t *)j->a)[i]; break;
        }
        switch (j->to) {
        case ONNX_FLOAT: ((float *)j->o)[i] = (float)v; break;
        case ONNX_DOUBLE: ((double *)j->o)[i] = v; break;
        case ONNX_INT64: ((int64_t *)j->o)[i] = (int64_t)v; break;
        case ONNX_INT32: ((int32_t *)j->o)[i] = (int32_t)v; break;
        case ONNX_UINT8: ((uint8_t *)j->o)[i] = (uint8_t)v; break;
        case ONNX_INT8: ((int8_t *)j->o)[i] = (int8_t)v; break;
        case ONNX_BOOL: ((uint8_t *)j->o)[i] = v != 0; break;
        }
    }
}

typedef struct {
    const float *a;
    uint8_t *y;
    size_t n;
    float scale, zp;
    float *mn, *mx;      // per-thread partials for the reduction pass
} DqJob;

static void dq_minmax_worker(void *arg, int id) {
    const DqJob *j = arg;
    size_t lo, hi, chunk;
    ox_par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
    float mn = INFINITY, mx = -INFINITY;
    for (size_t i = lo; i < hi; i++) {
        float v = j->a[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    j->mn[id] = mn;
    j->mx[id] = mx;
}

static void dq_quant_worker(void *arg, int id) {
    const DqJob *j = arg;
    size_t lo, hi, chunk;
    ox_par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
    for (size_t i = lo; i < hi; i++) {
        float q = nearbyintf(j->a[i] / j->scale) + j->zp;
        j->y[i] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
    }
}

// ---- elementwise ----------------------------------------------------------

// Dense row-major operand with the same element count as the broadcast
// output: no copy or index odometer is needed.
static int ew_is_full(const OtTensor *t, const int64_t *od, int nd,
                      const size_t *st, size_t outn) {
    if (t->nelem != outn) return 0;
    size_t exp = 1;
    for (int d = nd - 1; d >= 0; d--) {
        if (od[d] != 1 && st[d] != exp) return 0;
        exp *= (size_t)od[d];
    }
    return 1;
}

// Operand whose values form a contiguous trailing block that is repeated over
// the leading output axes: a bias vector, a shared positional table or a
// per-head mask. Returns the block length, or 0 when the operand does not fit.
static size_t ew_periodic_len(const OtTensor *t, const int64_t *od, int nd,
                              const size_t *st, size_t outn) {
    if (t->nelem >= outn) return 0;
    size_t exp = 1;
    int d = nd - 1;
    for (; d >= 0; d--) {
        if (od[d] == 1) continue;
        if (st[d] == exp) { exp *= (size_t)od[d]; continue; }
        if (st[d] == 0) break;
        return 0;
    }
    if (d >= 0) {
        for (; d >= 0; d--)
            if (od[d] != 1 && st[d] != 0) return 0;
    }
    if (exp == outn || t->nelem != exp || exp == 0) return 0;
    return exp;
}

// Operand broadcast over the innermost axis: one scalar per output row, such
// as a per-token normalization scale of shape [..., 1].
static int ew_is_colvec(const OtTensor *t, const int64_t *od, int nd,
                        const size_t *st, size_t cols) {
    if (cols <= 1 || nd < 2) return 0;
    if (st[nd - 1] != 0) return 0;
    size_t exp = 1;
    for (int d = nd - 2; d >= 0; d--) {
        if (od[d] != 1 && st[d] != exp) return 0;
        exp *= (size_t)od[d];
    }
    return t->nelem == exp;
}

#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static void ew_f32_full_avx(int kind, const float *a, const float *b,
                            float *o, size_t n) {
    size_t i = 0;
    switch (kind) {
    case EW_ADD:
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(o + i, _mm256_add_ps(_mm256_loadu_ps(a + i),
                                                   _mm256_loadu_ps(b + i)));
        break;
    case EW_SUB:
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(o + i, _mm256_sub_ps(_mm256_loadu_ps(a + i),
                                                   _mm256_loadu_ps(b + i)));
        break;
    case EW_MUL:
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(a + i),
                                                   _mm256_loadu_ps(b + i)));
        break;
    case EW_DIV:
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(o + i, _mm256_div_ps(_mm256_loadu_ps(a + i),
                                                   _mm256_loadu_ps(b + i)));
        break;
    }
    for (; i < n; i++) {
        switch (kind) {
        case EW_ADD: o[i] = a[i] + b[i]; break;
        case EW_SUB: o[i] = a[i] - b[i]; break;
        case EW_MUL: o[i] = a[i] * b[i]; break;
        case EW_DIV: o[i] = a[i] / b[i]; break;
        case EW_POW: o[i] = powf(a[i], b[i]); break;
        }
    }
}

#define EW_OP_ADD(x, y) _mm256_add_ps(x, y)
#define EW_OP_SUB(x, y) _mm256_sub_ps(x, y)
#define EW_OP_MUL(x, y) _mm256_mul_ps(x, y)
#define EW_OP_DIV(x, y) _mm256_div_ps(x, y)
#define EW_ROW_AVX_LOOP(OP, SCALAR)                                           \
    do {                                                                      \
        for (size_t r = 0; r < rows; r++) {                                   \
            const float *mr = mat + r * cols;                                 \
            float *orow = o + r * cols;                                       \
            size_t j = 0;                                                     \
            for (; j + 8 <= cols; j += 8) {                                   \
                __m256 vm = _mm256_loadu_ps(mr + j);                          \
                __m256 vv = _mm256_loadu_ps(vec + j);                         \
                _mm256_storeu_ps(orow + j, OP(vm, vv));                       \
            }                                                                 \
            for (; j < cols; j++) orow[j] = SCALAR;                           \
        }                                                                     \
    } while (0)
#define EW_ROW_AVX_LOOP_L(OP, SCALAR)                                         \
    do {                                                                      \
        for (size_t r = 0; r < rows; r++) {                                   \
            const float *mr = mat + r * cols;                                 \
            float *orow = o + r * cols;                                       \
            size_t j = 0;                                                     \
            for (; j + 8 <= cols; j += 8) {                                   \
                __m256 vm = _mm256_loadu_ps(mr + j);                          \
                __m256 vv = _mm256_loadu_ps(vec + j);                         \
                _mm256_storeu_ps(orow + j, OP(vv, vm));                       \
            }                                                                 \
            for (; j < cols; j++) orow[j] = SCALAR;                           \
        }                                                                     \
    } while (0)

__attribute__((target("avx")))
static void ew_f32_rowvec_avx(int kind, const float *mat, const float *vec,
                              float *o, size_t rows, size_t cols, int vec_left) {
    if (!vec_left) {
        switch (kind) {
        case EW_ADD: EW_ROW_AVX_LOOP(EW_OP_ADD, mr[j] + vec[j]); break;
        case EW_SUB: EW_ROW_AVX_LOOP(EW_OP_SUB, mr[j] - vec[j]); break;
        case EW_MUL: EW_ROW_AVX_LOOP(EW_OP_MUL, mr[j] * vec[j]); break;
        case EW_DIV: EW_ROW_AVX_LOOP(EW_OP_DIV, mr[j] / vec[j]); break;
        }
    } else {
        switch (kind) {
        case EW_ADD: EW_ROW_AVX_LOOP_L(EW_OP_ADD, vec[j] + mr[j]); break;
        case EW_SUB: EW_ROW_AVX_LOOP_L(EW_OP_SUB, vec[j] - mr[j]); break;
        case EW_MUL: EW_ROW_AVX_LOOP_L(EW_OP_MUL, vec[j] * mr[j]); break;
        case EW_DIV: EW_ROW_AVX_LOOP_L(EW_OP_DIV, vec[j] / mr[j]); break;
        }
    }
}
#undef EW_ROW_AVX_LOOP
#undef EW_ROW_AVX_LOOP_L

#define EW_COL_AVX_LOOP(OP, SCALAR)                                           \
    do {                                                                      \
        for (size_t r = 0; r < rows; r++) {                                   \
            const float *mr = mat + r * cols;                                 \
            float *orow = o + r * cols;                                       \
            float s = vec[r];                                                 \
            __m256 vs = _mm256_set1_ps(s);                                    \
            size_t j = 0;                                                     \
            for (; j + 8 <= cols; j += 8) {                                   \
                __m256 vm = _mm256_loadu_ps(mr + j);                          \
                _mm256_storeu_ps(orow + j, OP(vm, vs));                       \
            }                                                                 \
            for (; j < cols; j++) orow[j] = SCALAR;                           \
        }                                                                     \
    } while (0)
#define EW_COL_AVX_LOOP_L(OP, SCALAR)                                         \
    do {                                                                      \
        for (size_t r = 0; r < rows; r++) {                                   \
            const float *mr = mat + r * cols;                                 \
            float *orow = o + r * cols;                                       \
            float s = vec[r];                                                 \
            __m256 vs = _mm256_set1_ps(s);                                    \
            size_t j = 0;                                                     \
            for (; j + 8 <= cols; j += 8) {                                   \
                __m256 vm = _mm256_loadu_ps(mr + j);                          \
                _mm256_storeu_ps(orow + j, OP(vs, vm));                       \
            }                                                                 \
            for (; j < cols; j++) orow[j] = SCALAR;                           \
        }                                                                     \
    } while (0)

__attribute__((target("avx")))
static void ew_f32_colvec_avx(int kind, const float *mat, const float *vec,
                              float *o, size_t rows, size_t cols, int vec_left) {
    if (vec_left) {
        switch (kind) {
        case EW_ADD: EW_COL_AVX_LOOP_L(EW_OP_ADD, mr[j] + s); break;
        case EW_SUB: EW_COL_AVX_LOOP_L(EW_OP_SUB, s - mr[j]); break;
        case EW_MUL: EW_COL_AVX_LOOP_L(EW_OP_MUL, mr[j] * s); break;
        case EW_DIV: EW_COL_AVX_LOOP_L(EW_OP_DIV, s / mr[j]); break;
        }
    } else {
        switch (kind) {
        case EW_ADD: EW_COL_AVX_LOOP(EW_OP_ADD, mr[j] + s); break;
        case EW_SUB: EW_COL_AVX_LOOP(EW_OP_SUB, mr[j] - s); break;
        case EW_MUL: EW_COL_AVX_LOOP(EW_OP_MUL, mr[j] * s); break;
        case EW_DIV: EW_COL_AVX_LOOP(EW_OP_DIV, mr[j] / s); break;
        }
    }
}
#undef EW_COL_AVX_LOOP
#undef EW_COL_AVX_LOOP_L

__attribute__((target("avx")))
static void ew_f32_scalar_avx(int kind, const float *mat, float s, float *o,
                              size_t n, int scalar_left) {
    size_t i = 0;
    __m256 vs = _mm256_set1_ps(s);
    switch (kind) {
    case EW_ADD:
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(o + i, _mm256_add_ps(_mm256_loadu_ps(mat + i), vs));
        break;
    case EW_SUB:
        if (!scalar_left)
            for (; i + 8 <= n; i += 8)
                _mm256_storeu_ps(o + i, _mm256_sub_ps(_mm256_loadu_ps(mat + i), vs));
        else
            for (; i + 8 <= n; i += 8)
                _mm256_storeu_ps(o + i, _mm256_sub_ps(vs, _mm256_loadu_ps(mat + i)));
        break;
    case EW_MUL:
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(mat + i), vs));
        break;
    case EW_DIV:
        if (!scalar_left)
            for (; i + 8 <= n; i += 8)
                _mm256_storeu_ps(o + i, _mm256_div_ps(_mm256_loadu_ps(mat + i), vs));
        else
            for (; i + 8 <= n; i += 8)
                _mm256_storeu_ps(o + i, _mm256_div_ps(vs, _mm256_loadu_ps(mat + i)));
        break;
    }
    for (; i < n; i++) {
        switch (kind) {
        case EW_ADD: o[i] = mat[i] + s; break;
        case EW_SUB: o[i] = scalar_left ? s - mat[i] : mat[i] - s; break;
        case EW_MUL: o[i] = mat[i] * s; break;
        case EW_DIV: o[i] = scalar_left ? s / mat[i] : mat[i] / s; break;
        }
    }
}
#undef EW_OP_ADD
#undef EW_OP_SUB
#undef EW_OP_MUL
#undef EW_OP_DIV
#endif

#ifdef EW_SSE2
#define EW_FULL_FN(NAME, EXPR, SCAL)                                          \
    static void NAME(const float *a, const float *b, float *o, size_t n) {    \
        size_t i = 0;                                                         \
        for (; i + 4 <= n; i += 4) {                                          \
            __m128 va = _mm_loadu_ps(a + i);                                  \
            __m128 vb = _mm_loadu_ps(b + i);                                  \
            __m128 vr = EXPR;                                                 \
            _mm_storeu_ps(o + i, vr);                                         \
        }                                                                     \
        for (; i < n; i++) {                                                  \
            float av = a[i], bv = b[i];                                       \
            o[i] = SCAL;                                                      \
        }                                                                     \
    }
EW_FULL_FN(ew_full_add, _mm_add_ps(va, vb), av + bv)
EW_FULL_FN(ew_full_sub, _mm_sub_ps(va, vb), av - bv)
EW_FULL_FN(ew_full_mul, _mm_mul_ps(va, vb), av * bv)
EW_FULL_FN(ew_full_div, _mm_div_ps(va, vb), av / bv)
#undef EW_FULL_FN
static void ew_f32_full(int kind, const float *a, const float *b, float *o,
                        size_t n) {
#ifdef KLLM_HAVE_AVX_KERNELS
    if ((unsigned)kind <= EW_DIV && qf_isa_at_least(QF_ISA_AVX)) {
        ew_f32_full_avx(kind, a, b, o, n);
        return;
    }
#endif
    switch (kind) {
    case EW_ADD: ew_full_add(a, b, o, n); break;
    case EW_SUB: ew_full_sub(a, b, o, n); break;
    case EW_MUL: ew_full_mul(a, b, o, n); break;
    case EW_DIV: ew_full_div(a, b, o, n); break;
    case EW_POW:
        for (size_t i = 0; i < n; i++) o[i] = powf(a[i], b[i]);
        break;
    }
}

// One full matrix operand and one vector of `cols` values repeated for each
// row. `vec_left` keeps the original argument order for Sub/Div/Pow.
#define EW_ROW_FN(NAME, INTRIN, SCALAR)                                       \
    static void NAME(const float *m, const float *vec, float *o,              \
                     size_t rows, size_t cols, int vec_left) {                \
        if (!vec_left) {                                                      \
            for (size_t r = 0; r < rows; r++) {                               \
                const float *mr = m + r * cols;                               \
                float *orow = o + r * cols;                                   \
                size_t j = 0;                                                 \
                for (; j + 4 <= cols; j += 4) {                               \
                    __m128 vm = _mm_loadu_ps(mr + j);                         \
                    __m128 vv = _mm_loadu_ps(vec + j);                        \
                    _mm_storeu_ps(orow + j, INTRIN(vm, vv));                  \
                }                                                             \
                for (; j < cols; j++) orow[j] = SCALAR(mr[j], vec[j]);        \
            }                                                                 \
        } else {                                                              \
            for (size_t r = 0; r < rows; r++) {                               \
                const float *mr = m + r * cols;                               \
                float *orow = o + r * cols;                                   \
                size_t j = 0;                                                 \
                for (; j + 4 <= cols; j += 4) {                               \
                    __m128 vm = _mm_loadu_ps(mr + j);                         \
                    __m128 vv = _mm_loadu_ps(vec + j);                        \
                    _mm_storeu_ps(orow + j, INTRIN(vv, vm));                  \
                }                                                             \
                for (; j < cols; j++) orow[j] = SCALAR(vec[j], mr[j]);        \
            }                                                                 \
        }                                                                     \
    }
#define OP_EW_ADD(x, y) ((x) + (y))
#define OP_EW_SUB(x, y) ((x) - (y))
#define OP_EW_MUL(x, y) ((x) * (y))
#define OP_EW_DIV(x, y) ((x) / (y))
EW_ROW_FN(ew_row_add, _mm_add_ps, OP_EW_ADD)
EW_ROW_FN(ew_row_sub, _mm_sub_ps, OP_EW_SUB)
EW_ROW_FN(ew_row_mul, _mm_mul_ps, OP_EW_MUL)
EW_ROW_FN(ew_row_div, _mm_div_ps, OP_EW_DIV)
#undef OP_EW_ADD
#undef OP_EW_SUB
#undef OP_EW_MUL
#undef OP_EW_DIV

static void ew_f32_rowvec(int kind, const float *mat, const float *vec,
                          float *o, size_t rows, size_t cols, int vec_left) {
#ifdef KLLM_HAVE_AVX_KERNELS
    if ((unsigned)kind <= EW_DIV && qf_isa_at_least(QF_ISA_AVX)) {
        ew_f32_rowvec_avx(kind, mat, vec, o, rows, cols, vec_left);
        return;
    }
#endif
    switch (kind) {
    case EW_ADD: ew_row_add(mat, vec, o, rows, cols, vec_left); break;
    case EW_SUB: ew_row_sub(mat, vec, o, rows, cols, vec_left); break;
    case EW_MUL: ew_row_mul(mat, vec, o, rows, cols, vec_left); break;
    case EW_DIV: ew_row_div(mat, vec, o, rows, cols, vec_left); break;
    case EW_POW:
        for (size_t r = 0; r < rows; r++) {
            const float *mr = mat + r * cols;
            float *orow = o + r * cols;
            for (size_t j = 0; j < cols; j++)
                orow[j] = vec_left ? powf(vec[j], mr[j]) : powf(mr[j], vec[j]);
        }
        break;
    }
}

static void ew_f32_colvec(int kind, const float *mat, const float *vec,
                          float *o, size_t rows, size_t cols, int vec_left) {
#ifdef KLLM_HAVE_AVX_KERNELS
    if ((unsigned)kind <= EW_DIV && qf_isa_at_least(QF_ISA_AVX)) {
        ew_f32_colvec_avx(kind, mat, vec, o, rows, cols, vec_left);
        return;
    }
#endif
    for (size_t r = 0; r < rows; r++) {
        const float *m = mat + r * cols;
        float *orow = o + r * cols;
        float s = vec[r];
        size_t j = 0;
        switch (kind) {
        case EW_ADD:
            for (; j + 4 <= cols; j += 4)
                _mm_storeu_ps(orow + j, _mm_add_ps(_mm_loadu_ps(m + j), _mm_set1_ps(s)));
            for (; j < cols; j++) orow[j] = m[j] + s;
            break;
        case EW_SUB:
            if (!vec_left) {
                for (; j + 4 <= cols; j += 4)
                    _mm_storeu_ps(orow + j, _mm_sub_ps(_mm_loadu_ps(m + j), _mm_set1_ps(s)));
                for (; j < cols; j++) orow[j] = m[j] - s;
            } else {
                for (; j + 4 <= cols; j += 4)
                    _mm_storeu_ps(orow + j, _mm_sub_ps(_mm_set1_ps(s), _mm_loadu_ps(m + j)));
                for (; j < cols; j++) orow[j] = s - m[j];
            }
            break;
        case EW_MUL:
            for (; j + 4 <= cols; j += 4)
                _mm_storeu_ps(orow + j, _mm_mul_ps(_mm_loadu_ps(m + j), _mm_set1_ps(s)));
            for (; j < cols; j++) orow[j] = m[j] * s;
            break;
        case EW_DIV:
            if (!vec_left) {
                for (; j + 4 <= cols; j += 4)
                    _mm_storeu_ps(orow + j, _mm_div_ps(_mm_loadu_ps(m + j), _mm_set1_ps(s)));
                for (; j < cols; j++) orow[j] = m[j] / s;
            } else {
                for (; j + 4 <= cols; j += 4)
                    _mm_storeu_ps(orow + j, _mm_div_ps(_mm_set1_ps(s), _mm_loadu_ps(m + j)));
                for (; j < cols; j++) orow[j] = s / m[j];
            }
            break;
        case EW_POW:
            for (; j < cols; j++) orow[j] = vec_left ? powf(s, m[j]) : powf(m[j], s);
            break;
        }
    }
}

static void ew_f32_scalar(int kind, const float *mat, float s, float *o,
                          size_t n, int scalar_left) {
#ifdef KLLM_HAVE_AVX_KERNELS
    if ((unsigned)kind <= EW_DIV && qf_isa_at_least(QF_ISA_AVX)) {
        ew_f32_scalar_avx(kind, mat, s, o, n, scalar_left);
        return;
    }
#endif
    switch (kind) {
    case EW_ADD: {
        __m128 vs = _mm_set1_ps(s); size_t i = 0;
        for (; i + 4 <= n; i += 4)
            _mm_storeu_ps(o + i, _mm_add_ps(_mm_loadu_ps(mat + i), vs));
        for (; i < n; i++) o[i] = mat[i] + s;
        break;
    }
    case EW_SUB: {
        __m128 vs = _mm_set1_ps(s); size_t i = 0;
        if (!scalar_left) {
            for (; i + 4 <= n; i += 4)
                _mm_storeu_ps(o + i, _mm_sub_ps(_mm_loadu_ps(mat + i), vs));
            for (; i < n; i++) o[i] = mat[i] - s;
        } else {
            for (; i + 4 <= n; i += 4)
                _mm_storeu_ps(o + i, _mm_sub_ps(vs, _mm_loadu_ps(mat + i)));
            for (; i < n; i++) o[i] = s - mat[i];
        }
        break;
    }
    case EW_MUL: {
        __m128 vs = _mm_set1_ps(s); size_t i = 0;
        for (; i + 4 <= n; i += 4)
            _mm_storeu_ps(o + i, _mm_mul_ps(_mm_loadu_ps(mat + i), vs));
        for (; i < n; i++) o[i] = mat[i] * s;
        break;
    }
    case EW_DIV: {
        __m128 vs = _mm_set1_ps(s); size_t i = 0;
        if (!scalar_left) {
            for (; i + 4 <= n; i += 4)
                _mm_storeu_ps(o + i, _mm_div_ps(_mm_loadu_ps(mat + i), vs));
            for (; i < n; i++) o[i] = mat[i] / s;
        } else {
            for (; i + 4 <= n; i += 4)
                _mm_storeu_ps(o + i, _mm_div_ps(vs, _mm_loadu_ps(mat + i)));
            for (; i < n; i++) o[i] = s / mat[i];
        }
        break;
    }
    case EW_POW:
        if (!scalar_left && s == 2.0f) {
            size_t i = 0;
            for (; i + 4 <= n; i += 4) {
                __m128 v = _mm_loadu_ps(mat + i);
                _mm_storeu_ps(o + i, _mm_mul_ps(v, v));
            }
            for (; i < n; i++) o[i] = mat[i] * mat[i];
        } else {
            for (size_t i = 0; i < n; i++)
                o[i] = scalar_left ? powf(s, mat[i]) : powf(mat[i], s);
        }
        break;
    }
}
#else
static void ew_f32_full(int kind, const float *a, const float *b, float *o,
                        size_t n) {
    for (size_t i = 0; i < n; i++) {
        switch (kind) {
        case EW_ADD: o[i] = a[i] + b[i]; break;
        case EW_SUB: o[i] = a[i] - b[i]; break;
        case EW_MUL: o[i] = a[i] * b[i]; break;
        case EW_DIV: o[i] = a[i] / b[i]; break;
        case EW_POW: o[i] = powf(a[i], b[i]); break;
        }
    }
}
static void ew_f32_rowvec(int kind, const float *mat, const float *vec,
                          float *o, size_t rows, size_t cols, int vec_left) {
    for (size_t r = 0; r < rows; r++) {
        const float *m = mat + r * cols;
        float *orow = o + r * cols;
        for (size_t j = 0; j < cols; j++) {
            float x = vec_left ? vec[j] : m[j];
            float y = vec_left ? m[j] : vec[j];
            switch (kind) {
            case EW_ADD: orow[j] = x + y; break;
            case EW_SUB: orow[j] = x - y; break;
            case EW_MUL: orow[j] = x * y; break;
            case EW_DIV: orow[j] = x / y; break;
            case EW_POW: orow[j] = powf(x, y); break;
            }
        }
    }
}
static void ew_f32_colvec(int kind, const float *mat, const float *vec,
                          float *o, size_t rows, size_t cols, int vec_left) {
    for (size_t r = 0; r < rows; r++) {
        const float *m = mat + r * cols;
        float *orow = o + r * cols;
        float s = vec[r];
        for (size_t j = 0; j < cols; j++) {
            float x = vec_left ? s : m[j];
            float y = vec_left ? m[j] : s;
            switch (kind) {
            case EW_ADD: orow[j] = x + y; break;
            case EW_SUB: orow[j] = x - y; break;
            case EW_MUL: orow[j] = x * y; break;
            case EW_DIV: orow[j] = x / y; break;
            case EW_POW: orow[j] = powf(x, y); break;
            }
        }
    }
}
static void ew_f32_scalar(int kind, const float *mat, float s, float *o,
                          size_t n, int scalar_left) {
    for (size_t i = 0; i < n; i++) {
        float x = scalar_left ? s : mat[i];
        float y = scalar_left ? mat[i] : s;
        switch (kind) {
        case EW_ADD: o[i] = x + y; break;
        case EW_SUB: o[i] = x - y; break;
        case EW_MUL: o[i] = x * y; break;
        case EW_DIV: o[i] = x / y; break;
        case EW_POW: o[i] = powf(x, y); break;
        }
    }
}
#endif

// Double-precision elementwise fast paths for the f64 iSTFT tail: the
// generic fallback walks an odometer with a per-element dtype switch, which
// dominated these 277x2400 arrays.
#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static void ew_f64_full_avx(int kind, const double *a, const double *b,
                            double *o, size_t n) {
    size_t i = 0;
    switch (kind) {
    case EW_ADD:
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(o + i, _mm256_add_pd(_mm256_loadu_pd(a + i),
                                                   _mm256_loadu_pd(b + i)));
        break;
    case EW_SUB:
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(o + i, _mm256_sub_pd(_mm256_loadu_pd(a + i),
                                                   _mm256_loadu_pd(b + i)));
        break;
    case EW_MUL:
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(o + i, _mm256_mul_pd(_mm256_loadu_pd(a + i),
                                                   _mm256_loadu_pd(b + i)));
        break;
    case EW_DIV:
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(o + i, _mm256_div_pd(_mm256_loadu_pd(a + i),
                                                   _mm256_loadu_pd(b + i)));
        break;
    }
    for (; i + 2 <= n; i += 2) {
        __m128d va = _mm_loadu_pd(a + i), vb = _mm_loadu_pd(b + i), vr;
        switch (kind) {
        case EW_ADD: vr = _mm_add_pd(va, vb); break;
        case EW_SUB: vr = _mm_sub_pd(va, vb); break;
        case EW_MUL: vr = _mm_mul_pd(va, vb); break;
        case EW_DIV: vr = _mm_div_pd(va, vb); break;
        default: vr = _mm_setzero_pd(); break;
        }
        _mm_storeu_pd(o + i, vr);
    }
    for (; i < n; i++) {
        switch (kind) {
        case EW_ADD: o[i] = a[i] + b[i]; break;
        case EW_SUB: o[i] = a[i] - b[i]; break;
        case EW_MUL: o[i] = a[i] * b[i]; break;
        case EW_DIV: o[i] = a[i] / b[i]; break;
        case EW_POW: o[i] = pow(a[i], b[i]); break;
        }
    }
}

__attribute__((target("avx")))
static void ew_f64_scalar_avx(int kind, const double *mat, double s,
                              double *o, size_t n, int scalar_left) {
    size_t i = 0;
    __m256d vs = _mm256_set1_pd(s);
    switch (kind) {
    case EW_ADD:
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(o + i, _mm256_add_pd(_mm256_loadu_pd(mat + i), vs));
        break;
    case EW_SUB:
        if (!scalar_left)
            for (; i + 4 <= n; i += 4)
                _mm256_storeu_pd(o + i, _mm256_sub_pd(_mm256_loadu_pd(mat + i), vs));
        else
            for (; i + 4 <= n; i += 4)
                _mm256_storeu_pd(o + i, _mm256_sub_pd(vs, _mm256_loadu_pd(mat + i)));
        break;
    case EW_MUL:
        for (; i + 4 <= n; i += 4)
            _mm256_storeu_pd(o + i, _mm256_mul_pd(_mm256_loadu_pd(mat + i), vs));
        break;
    case EW_DIV:
        if (!scalar_left)
            for (; i + 4 <= n; i += 4)
                _mm256_storeu_pd(o + i, _mm256_div_pd(_mm256_loadu_pd(mat + i), vs));
        else
            for (; i + 4 <= n; i += 4)
                _mm256_storeu_pd(o + i, _mm256_div_pd(vs, _mm256_loadu_pd(mat + i)));
        break;
    }
    for (; i < n; i++) {
        switch (kind) {
        case EW_ADD: o[i] = mat[i] + s; break;
        case EW_SUB: o[i] = scalar_left ? s - mat[i] : mat[i] - s; break;
        case EW_MUL: o[i] = mat[i] * s; break;
        case EW_DIV: o[i] = scalar_left ? s / mat[i] : mat[i] / s; break;
        case EW_POW: o[i] = scalar_left ? pow(s, mat[i]) : pow(mat[i], s); break;
        }
    }
}
#endif

static void ew_f64_full(int kind, const double *a, const double *b,
                        double *o, size_t n) {
#ifdef KLLM_HAVE_AVX_KERNELS
    if (qf_isa_at_least(QF_ISA_AVX)) {
        ew_f64_full_avx(kind, a, b, o, n);
        return;
    }
#endif
    size_t i = 0;
#ifdef EW_SSE2
    switch (kind) {
    case EW_ADD:
        for (; i + 2 <= n; i += 2)
            _mm_storeu_pd(o + i, _mm_add_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i)));
        break;
    case EW_SUB:
        for (; i + 2 <= n; i += 2)
            _mm_storeu_pd(o + i, _mm_sub_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i)));
        break;
    case EW_MUL:
        for (; i + 2 <= n; i += 2)
            _mm_storeu_pd(o + i, _mm_mul_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i)));
        break;
    case EW_DIV:
        for (; i + 2 <= n; i += 2)
            _mm_storeu_pd(o + i, _mm_div_pd(_mm_loadu_pd(a + i), _mm_loadu_pd(b + i)));
        break;
    }
#endif
    for (; i < n; i++) {
        switch (kind) {
        case EW_ADD: o[i] = a[i] + b[i]; break;
        case EW_SUB: o[i] = a[i] - b[i]; break;
        case EW_MUL: o[i] = a[i] * b[i]; break;
        case EW_DIV: o[i] = a[i] / b[i]; break;
        case EW_POW: o[i] = pow(a[i], b[i]); break;
        }
    }
}

static void ew_f64_scalar(int kind, const double *mat, double s,
                          double *o, size_t n, int scalar_left) {
#ifdef KLLM_HAVE_AVX_KERNELS
    if (qf_isa_at_least(QF_ISA_AVX)) {
        ew_f64_scalar_avx(kind, mat, s, o, n, scalar_left);
        return;
    }
#endif
    size_t i = 0;
#ifdef EW_SSE2
    __m128d vs = _mm_set1_pd(s);
    switch (kind) {
    case EW_ADD:
        for (; i + 2 <= n; i += 2)
            _mm_storeu_pd(o + i, _mm_add_pd(_mm_loadu_pd(mat + i), vs));
        break;
    case EW_SUB:
        if (!scalar_left) {
            for (; i + 2 <= n; i += 2)
                _mm_storeu_pd(o + i, _mm_sub_pd(_mm_loadu_pd(mat + i), vs));
        } else {
            for (; i + 2 <= n; i += 2)
                _mm_storeu_pd(o + i, _mm_sub_pd(vs, _mm_loadu_pd(mat + i)));
        }
        break;
    case EW_MUL:
        for (; i + 2 <= n; i += 2)
            _mm_storeu_pd(o + i, _mm_mul_pd(_mm_loadu_pd(mat + i), vs));
        break;
    case EW_DIV:
        if (!scalar_left) {
            for (; i + 2 <= n; i += 2)
                _mm_storeu_pd(o + i, _mm_div_pd(_mm_loadu_pd(mat + i), vs));
        } else {
            for (; i + 2 <= n; i += 2)
                _mm_storeu_pd(o + i, _mm_div_pd(vs, _mm_loadu_pd(mat + i)));
        }
        break;
    }
#endif
    for (; i < n; i++) {
        switch (kind) {
        case EW_ADD: o[i] = mat[i] + s; break;
        case EW_SUB: o[i] = scalar_left ? s - mat[i] : mat[i] - s; break;
        case EW_MUL: o[i] = mat[i] * s; break;
        case EW_DIV: o[i] = scalar_left ? s / mat[i] : mat[i] / s; break;
        case EW_POW: o[i] = scalar_left ? pow(s, mat[i]) : pow(mat[i], s); break;
        }
    }
}

// Parallel wrappers for the dense SSE2 elementwise paths: the f64 iSTFT
// tail and the large f32 GELU/projection ops are several MB each, and a
// single thread leaves one of the two cores idle.
typedef struct {
    int kind, left;            // left: -1 full, 0 scalar right, 1 scalar left
    const void *a, *b;
    void *o;
    size_t n, chunk;
    int is64;
} ParEwJob;

static void par_ew_worker(void *arg, int id) {
    const ParEwJob *j = arg;
    size_t lo = (size_t)id * j->chunk;
    size_t hi = lo + j->chunk;
    if (hi > j->n) hi = j->n;
    if (lo >= hi) return;
    size_t n = hi - lo;
    if (j->is64) {
        const double *a = (const double *)j->a + lo;
        double *o = (double *)j->o + lo;
        if (j->left < 0) {
            ew_f64_full(j->kind, a, (const double *)j->b + lo, o, n);
        } else {
            double s = j->left ? ((const double *)j->a)[0]
                               : ((const double *)j->b)[0];
            const double *mat = j->left ? (const double *)j->b + lo : a;
            ew_f64_scalar(j->kind, mat, s, o, n, j->left);
        }
    } else {
        const float *a = (const float *)j->a + lo;
        float *o = (float *)j->o + lo;
        if (j->left < 0) {
            ew_f32_full(j->kind, a, (const float *)j->b + lo, o, n);
        } else {
            float s = j->left ? ((const float *)j->a)[0]
                              : ((const float *)j->b)[0];
            const float *mat = j->left ? (const float *)j->b + lo : a;
            ew_f32_scalar(j->kind, mat, s, o, n, j->left);
        }
    }
}

typedef struct {
    int kind, vec_left;
    const float *mat, *vec;
    float *o;
    size_t rows, cols, row_chunk;
} ParEwRowJob;

static void par_ew_row_worker(void *arg, int id) {
    const ParEwRowJob *j = arg;
    size_t lo = (size_t)id * j->row_chunk;
    size_t hi = lo + j->row_chunk;
    if (hi > j->rows) hi = j->rows;
    if (lo >= hi) return;
    ew_f32_rowvec(j->kind, j->mat + lo * j->cols, j->vec,
                  j->o + lo * j->cols, hi - lo, j->cols, j->vec_left);
}

static void run_par_ew(int kind, int left, const void *a, const void *b,
                       void *o, size_t n, int is64) {
    int nt = par_threads();
    if (nt > 1 && n >= 65536) {
        size_t chunk = (n + (size_t)nt - 1) / (size_t)nt;
        ParEwJob j = { .kind = kind, .left = left, .a = a, .b = b, .o = o,
                       .n = n, .chunk = chunk, .is64 = is64 };
        par_run(nt, par_ew_worker, &j);
        return;
    }
    if (is64) {
        const double *da = a, *db = b;
        double *dout = o;
        if (left < 0) ew_f64_full(kind, da, db, dout, n);
        else if (left) ew_f64_scalar(kind, db, da[0], dout, n, 1);
        else ew_f64_scalar(kind, da, db[0], dout, n, 0);
    } else {
        const float *fa = a, *fb = b;
        float *fout = o;
        if (left < 0) ew_f32_full(kind, fa, fb, fout, n);
        else if (left) ew_f32_scalar(kind, fb, fa[0], fout, n, 1);
        else ew_f32_scalar(kind, fa, fb[0], fout, n, 0);
    }
}

int ox_exec_elementwise(OnnxExec *x, const OnnxNode *n, int kind,
                            char *err, size_t cap) {
    const OtTensor *a, *b, *c = NULL;
    if (kind == EW_WHERE) {
        c = ox_map_find(x, n->inputs[0])->t;        // condition
        a = ox_map_find(x, n->inputs[1])->t;        // x
        b = ox_map_find(x, n->inputs[2])->t;        // y
    } else {
        a = ox_map_find(x, n->inputs[0])->t;
        b = ox_map_find(x, n->inputs[1])->t;
    }
    int nd;
    int64_t od[OX_MAX_DIM];
    if (ox_bcast_dims(a, b, od, &nd)) return ox_fail(err, cap, "shape mismatch");
    if (c) {
        if (c->ndim > nd) {
            // Condition is rankier: merge it first, then re-merge x and y.
            int nc = c->ndim;
            int64_t oc[OX_MAX_DIM];
            for (int i = 0; i < nc; i++) oc[i] = c->dim[i];
            if (ox_bcast_dims3(a, oc, nc) || ox_bcast_dims3(b, oc, nc))
                return ox_fail(err, cap, "shape mismatch");
            memcpy(od, oc, sizeof(int64_t) * (size_t)nc);
            nd = nc;
        } else if (ox_bcast_dims3(c, od, nd)) {
            return ox_fail(err, cap, "shape mismatch");
        }
    }
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM], sc[OX_MAX_DIM];
    ox_bcast_strides(a, od, nd, sa);
    ox_bcast_strides(b, od, nd, sb);
    if (c) ox_bcast_strides(c, od, nd, sc);

    size_t outn = 1;
    for (int i = 0; i < nd; i++) outn *= (size_t)od[i];

    int cmp = kind == EW_EQ || kind == EW_LESS || kind == EW_GE ||
              kind == EW_LE || kind == EW_GT;
    int out_dtype = cmp ? ONNX_BOOL : a->dtype;
    OtTensor *o = ox_ot_new_raw(out_dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");

    if (kind == EW_WHERE) {
        const uint8_t *cond = c->data;
        size_t es = ox_dtype_size(a->dtype);
        size_t ia = 0, ib = 0, ic = 0;
        int idx[OX_MAX_DIM] = {0};
        for (size_t k = 0; k < outn; k++) {
            const void *src = cond[ic] ? (const char *)a->data + ia * es
                                       : (const char *)b->data + ib * es;
            memcpy((char *)o->data + k * es, src, es);
            for (int d = nd - 1; d >= 0; d--) {
                if (++idx[d] < od[d]) {
                    ia += sa[d]; ib += sb[d]; ic += sc[d];
                    break;
                }
                idx[d] = 0;
                ia -= sa[d] * (od[d] - 1);
                ib -= sb[d] * (od[d] - 1);
                ic -= sc[d] * (od[d] - 1);
            }
        }
    } else if (cmp) {
        uint8_t *vo = o->data;
        size_t ia = 0, ib = 0;
        int idx[OX_MAX_DIM] = {0};
        int ints = a->dtype == ONNX_INT64 || a->dtype == ONNX_INT32 ||
                   a->dtype == ONNX_INT8 || a->dtype == ONNX_UINT8 ||
                   a->dtype == ONNX_BOOL;
        for (size_t k = 0; k < outn; k++) {
            int res;
            if (ints) {
                int64_t x = ox_i64_at(a, ia), y = ox_i64_at(b, ib);
                res = kind == EW_EQ ? x == y : kind == EW_LESS ? x < y :
                      kind == EW_GE ? x >= y : kind == EW_LE ? x <= y : x > y;
            } else {
                double x = fp(a)[ia], y = fp(b)[ib];
                res = kind == EW_EQ ? x == y : kind == EW_LESS ? x < y :
                      kind == EW_GE ? x >= y : kind == EW_LE ? x <= y : x > y;
            }
            vo[k] = (uint8_t)res;
            for (int d = nd - 1; d >= 0; d--) {
                if (++idx[d] < od[d]) { ia += sa[d]; ib += sb[d]; break; }
                idx[d] = 0;
                ia -= sa[d] * (od[d] - 1);
                ib -= sb[d] * (od[d] - 1);
            }
        }
    } else {
        int ints = a->dtype != ONNX_FLOAT && a->dtype != ONNX_DOUBLE;
        int is64 = a->dtype == ONNX_INT64;
        int isdbl = a->dtype == ONNX_DOUBLE;
        size_t cols = (size_t)od[nd - 1];
        size_t rows = cols ? outn / cols : 0;
        int fast_done = 0;
        if (!ints && !isdbl && outn > 0) {
            const float *va = fp(a), *vb = fp(b);
            float *vo = fw(o);
            int a_full = ew_is_full(a, od, nd, sa, outn);
            int b_full = ew_is_full(b, od, nd, sb, outn);
            size_t a_blk = a_full ? 0 : ew_periodic_len(a, od, nd, sa, outn);
            size_t b_blk = b_full ? 0 : ew_periodic_len(b, od, nd, sb, outn);
            if (a_full && b_full) {
                run_par_ew(kind, -1, va, vb, vo, outn, 0);
                fast_done = 1;
            } else if (a_full && b->nelem == 1) {
                run_par_ew(kind, 0, va, vb, vo, outn, 0);
                fast_done = 1;
            } else if (b_full && a->nelem == 1) {
                run_par_ew(kind, 1, va, vb, vo, outn, 0);
                fast_done = 1;
            } else if (a_full && b_blk) {
                size_t r = outn / b_blk;
                if (r >= 2 && outn >= 65536 && par_threads() > 1) {
                    int nt = par_threads();
                    ParEwRowJob rj = { .kind = kind, .vec_left = 0,
                        .mat = va, .vec = vb, .o = vo, .rows = r, .cols = b_blk,
                        .row_chunk = (r + (size_t)nt - 1) / (size_t)nt };
                    par_run(nt, par_ew_row_worker, &rj);
                } else {
                    ew_f32_rowvec(kind, va, vb, vo, r, b_blk, 0);
                }
                fast_done = 1;
            } else if (b_full && a_blk) {
                size_t r = outn / a_blk;
                if (r >= 2 && outn >= 65536 && par_threads() > 1) {
                    int nt = par_threads();
                    ParEwRowJob rj = { .kind = kind, .vec_left = 1,
                        .mat = vb, .vec = va, .o = vo, .rows = r, .cols = a_blk,
                        .row_chunk = (r + (size_t)nt - 1) / (size_t)nt };
                    par_run(nt, par_ew_row_worker, &rj);
                } else {
                    ew_f32_rowvec(kind, vb, va, vo, r, a_blk, 1);
                }
                fast_done = 1;
            } else if (a_full && ew_is_colvec(b, od, nd, sb, cols)) {
                ew_f32_colvec(kind, va, vb, vo, rows, cols, 0);
                fast_done = 1;
            } else if (b_full && ew_is_colvec(a, od, nd, sa, cols)) {
                ew_f32_colvec(kind, vb, va, vo, rows, cols, 1);
                fast_done = 1;
            }
        } else if (isdbl && outn > 0 &&
                   (kind == EW_ADD || kind == EW_SUB ||
                    kind == EW_MUL || kind == EW_DIV)) {
            const double *va = (const double *)a->data;
            const double *vb = (const double *)b->data;
            double *vo = (double *)o->data;
            int a_full = ew_is_full(a, od, nd, sa, outn);
            int b_full = ew_is_full(b, od, nd, sb, outn);
            if (a_full && b_full) {
                run_par_ew(kind, -1, va, vb, vo, outn, 1);
                fast_done = 1;
            } else if (a_full && b->nelem == 1) {
                run_par_ew(kind, 0, va, vb, vo, outn, 1);
                fast_done = 1;
            } else if (b_full && a->nelem == 1) {
                run_par_ew(kind, 1, va, vb, vo, outn, 1);
                fast_done = 1;
            }
        }
        if (fast_done) {
            // handled by a dense path above
        } else if (!isdbl && rows >= 2 && cols >= 128 && outn >= 65536 &&
                   par_threads() > 1) {
            EwJob j = { .kind = kind, .a = a->data, .b = b->data, .o = o->data,
                        .nd = nd, .rows = rows, .cols = cols, .is64 = is64 };
            memcpy(j.od, od, sizeof(int64_t) * (size_t)nd);
            memcpy(j.sa, sa, sizeof(size_t) * (size_t)nd);
            memcpy(j.sb, sb, sizeof(size_t) * (size_t)nd);
            par_run((int)rows, ew_arith_worker, &j);
        } else {
            const float *va = fp(a), *vb = fp(b);
            float *vo = fw(o);
            size_t ia = 0, ib = 0;
            int idx[OX_MAX_DIM] = {0};
            for (size_t k = 0; k < outn; k++) {
                if (ints) {
                    int64_t av = ox_i64_at(a, ia), bv = ox_i64_at(b, ib);
                    int64_t r = 0;
                    switch (kind) {
                    case EW_ADD: r = av + bv; break;
                    case EW_SUB: r = av - bv; break;
                    case EW_MUL: r = av * bv; break;
                    case EW_DIV: r = bv ? av / bv : 0; break;
                    case EW_POW: r = i_pow(av, bv); break;
                    }
                    ox_i_store(o, k, r);
                } else if (isdbl) {
                    const double *da = (const double *)a->data;
                    const double *db = (const double *)b->data;
                    double *dout = (double *)o->data;
                    double av = da[ia], bv = db[ib];
                    switch (kind) {
                    case EW_ADD: dout[k] = av + bv; break;
                    case EW_SUB: dout[k] = av - bv; break;
                    case EW_MUL: dout[k] = av * bv; break;
                    case EW_DIV: dout[k] = av / bv; break;
                    case EW_POW: dout[k] = pow(av, bv); break;
                    }
                } else {
                    float av = va[ia], bv = vb[ib];
                    switch (kind) {
                    case EW_ADD: vo[k] = av + bv; break;
                    case EW_SUB: vo[k] = av - bv; break;
                    case EW_MUL: vo[k] = av * bv; break;
                    case EW_DIV: vo[k] = av / bv; break;
                    case EW_POW: vo[k] = powf(av, bv); break;
                    }
                }
                for (int d = nd - 1; d >= 0; d--) {
                    if (++idx[d] < od[d]) { ia += sa[d]; ib += sb[d]; break; }
                    idx[d] = 0;
                    ia -= sa[d] * (od[d] - 1);
                    ib -= sb[d] * (od[d] - 1);
                }
            }
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- variable-input Min/Max with numpy broadcasting -----------------------

int ox_exec_minmax(OnnxExec *x, const OnnxNode *n, int is_max,
                   char *err, size_t cap) {
    int nin = n->n_inputs;
    if (nin < 1) return ox_fail(err, cap, "Min/Max: no inputs");
    const OtTensor **ts = calloc((size_t)nin, sizeof *ts);
    if (!ts) return ox_fail(err, cap, "out of memory");
    for (int i = 0; i < nin; i++) {
        ts[i] = ox_map_find(x, n->inputs[i])->t;
        if (!ts[i]) { free(ts); return ox_fail(err, cap, "Min/Max: missing input"); }
    }
    int nd = ts[0]->ndim;
    int64_t od[OX_MAX_DIM];
    for (int d = 0; d < nd; d++) od[d] = ts[0]->dim[d];
    for (int i = 1; i < nin; i++) {
        OtTensor tmp = *ts[0];
        tmp.ndim = nd;
        memcpy(tmp.dim, od, sizeof od);
        int64_t nw[OX_MAX_DIM];
        int nnd = 0;
        if (ox_bcast_dims(&tmp, ts[i], nw, &nnd)) {
            free(ts);
            return ox_fail(err, cap, "Min/Max: shape mismatch");
        }
        nd = nnd;
        memcpy(od, nw, sizeof(int64_t) * (size_t)nd);
    }
    size_t outn = 1;
    for (int d = 0; d < nd; d++) outn *= (size_t)od[d];
    OtTensor *o = ox_ot_new(ts[0]->dtype, nd, od);
    if (!o) { free(ts); return ox_fail(err, cap, "out of memory"); }
    size_t *st = calloc((size_t)nin * OX_MAX_DIM, sizeof *st);
    size_t *off = calloc((size_t)nin, sizeof *off);
    int *idx = calloc((size_t)(nd > 0 ? nd : 1), sizeof *idx);
    if (!st || !off || !idx) {
        free(ts); free(st); free(off); free(idx);
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    for (int i = 0; i < nin; i++)
        ox_bcast_strides(ts[i], od, nd, st + (size_t)i * OX_MAX_DIM);
    int isf = ts[0]->dtype == ONNX_FLOAT || ts[0]->dtype == ONNX_DOUBLE;
    for (size_t k = 0; k < outn; k++) {
        if (isf) {
            float v = (float)((const float *)ts[0]->data)[off[0]];
            for (int i = 1; i < nin; i++) {
                float u = ((const float *)ts[i]->data)[off[i]];
                if (is_max ? u > v : u < v) v = u;
            }
            ((float *)o->data)[k] = v;
        } else {
            int64_t v = ox_i64_at(ts[0], off[0]);
            for (int i = 1; i < nin; i++) {
                int64_t u = ox_i64_at(ts[i], off[i]);
                if (is_max ? u > v : u < v) v = u;
            }
            ox_i_store(o, k, v);
        }
        for (int d = nd - 1; d >= 0; d--) {
            idx[d]++;
            for (int i = 0; i < nin; i++) off[i] += st[(size_t)i * OX_MAX_DIM + (size_t)d];
            if (idx[d] < (int)od[d]) break;
            idx[d] = 0;
            for (int i = 0; i < nin; i++)
                off[i] -= st[(size_t)i * OX_MAX_DIM + (size_t)d] * (size_t)od[d];
        }
    }
    free(ts); free(st); free(off); free(idx);
    if (ox_map_put(x, n->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- Gemm (2-D alpha*A'*B' + beta*C) -------------------------------------

int ox_exec_gemm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *c = n->n_inputs > 2 && n->inputs[2] && n->inputs[2][0]
                           ? ox_map_find(x, n->inputs[2])->t : NULL;
    if (!a || !b) return ox_fail(err, cap, "Gemm: missing input");
    if (a->dtype != ONNX_FLOAT || b->dtype != ONNX_FLOAT)
        return ox_fail(err, cap, "Gemm: only f32 is implemented");
    if (a->ndim != 2 || b->ndim != 2)
        return ox_fail(err, cap, "Gemm: only 2-D matrices are implemented");
    int64_t ta = 0, tb = 0;
    ox_attr_i(n, "transA", &ta);
    ox_attr_i(n, "transB", &tb);
    double alpha = 1.0, beta = 1.0;
    const OnnxAttr *aa = onnx_attr(n, "alpha");
    if (aa) alpha = aa->f;
    const OnnxAttr *ba = onnx_attr(n, "beta");
    if (ba) beta = ba->f;
    int64_t M = ta ? a->dim[1] : a->dim[0];
    int64_t K = ta ? a->dim[0] : a->dim[1];
    int64_t Kb = tb ? b->dim[1] : b->dim[0];
    int64_t N = tb ? b->dim[0] : b->dim[1];
    if (K != Kb) return ox_fail(err, cap, "Gemm: K mismatch %lld vs %lld",
                                (long long)K, (long long)Kb);
    if (M > INT32_MAX || K > INT32_MAX || N > INT32_MAX)
        return ox_fail(err, cap, "Gemm: shape exceeds int32");
    const float *A = (const float *)a->data;
    const float *B = (const float *)b->data;
    float *As = NULL, *Bs = NULL;
    if (ta) {
        As = malloc((size_t)M * (size_t)K * sizeof *As);
        if (!As) return ox_fail(err, cap, "out of memory");
        for (int64_t i = 0; i < M; i++)
            for (int64_t k = 0; k < K; k++)
                As[i * K + k] = A[k * M + i];
        A = As;
    }
    if (tb) {
        Bs = malloc((size_t)K * (size_t)N * sizeof *Bs);
        if (!Bs) { free(As); return ox_fail(err, cap, "out of memory"); }
        for (int64_t k = 0; k < K; k++)
            for (int64_t j = 0; j < N; j++)
                Bs[k * N + j] = B[j * K + k];
        B = Bs;
    }
    int64_t od[2] = { M, N };
    OtTensor *o = ox_ot_new_raw(ONNX_FLOAT, 2, od);
    if (!o) { free(As); free(Bs); return ox_fail(err, cap, "out of memory"); }
    const BackendOps *bo = backend_ops_find("cpu");
    if (bo && (double)M * (double)K * (double)N >= 100000.0) {
        gemm_f32_nn_fast(A, (int)M, (int)K, B, (int)N, (float *)o->data);
    } else if (!bo || bo->matmul_nn(A, (int)M, (int)K, B, (int)N,
                                    (float *)o->data, NULL)) {
        free(As); free(Bs); ox_ot_release(o);
        return ox_fail(err, cap, "Gemm: shared GEMM failed");
    }
    free(As); free(Bs);
    float *O = (float *)o->data;
    size_t mn = (size_t)M * (size_t)N;
    if (alpha != 1.0)
        for (size_t i = 0; i < mn; i++) O[i] = (float)(alpha * O[i]);
    if (c && c->dtype == ONNX_FLOAT) {
        const float *C = (const float *)c->data;
        for (int64_t i = 0; i < M; i++) {
            for (int64_t j = 0; j < N; j++) {
                float cv = 0;
                if (c->nelem == 0) cv = 0;
                else if (c->ndim == 0) cv = C[0];
                else if (c->ndim == 1) {
                    int64_t d0 = c->dim[0];
                    if (d0 == N) cv = C[j];
                    else if (d0 == 1) cv = C[0];
                    else if (d0 == M) cv = C[i];
                    else { ox_ot_release(o); return ox_fail(err, cap, "Gemm: C broadcast mismatch"); }
                } else if (c->ndim == 2) {
                    int64_t r0 = c->dim[0] == 1 ? 0 : i;
                    int64_t c0 = c->dim[1] == 1 ? 0 : j;
                    if (r0 >= c->dim[0] || c0 >= c->dim[1]) {
                        ox_ot_release(o);
                        return ox_fail(err, cap, "Gemm: C broadcast mismatch");
                    }
                    cv = C[r0 * c->dim[1] + c0];
                } else {
                    ox_ot_release(o);
                    return ox_fail(err, cap, "Gemm: C rank > 2 unsupported");
                }
                O[i * N + j] += (float)(beta * cv);
            }
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- AveragePool (1-D, rank-3 input) -------------------------------------

int ox_exec_avgpool(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (!a || a->ndim != 3 || a->dtype != ONNX_FLOAT)
        return ox_fail(err, cap, "AveragePool: only 1-D f32 input is implemented");
    int64_t k = 1, stride = 1, dil = 1, p0 = 0, p1 = 0, ceil_mode = 0, cip = 0;
    const OnnxAttr *at = onnx_attr(n, "kernel_shape");
    if (at && at->n_ints) k = at->ints[0];
    at = onnx_attr(n, "strides");
    if (at && at->n_ints) stride = at->ints[0];
    at = onnx_attr(n, "dilations");
    if (at && at->n_ints) dil = at->ints[0];
    at = onnx_attr(n, "pads");
    if (at && at->n_ints) {
        p0 = at->ints[0];
        p1 = at->n_ints > 1 ? at->ints[1] : p0;
    }
    ox_attr_i(n, "ceil_mode", &ceil_mode);
    ox_attr_i(n, "count_include_pad", &cip);
    int64_t N = a->dim[0], C = a->dim[1], L = a->dim[2];
    int64_t span = L + p0 + p1 - dil * (k - 1) - 1;
    if (span < 0) return ox_fail(err, cap, "AveragePool: empty output");
    int64_t Lout = ceil_mode ? (span + stride - 1) / stride + 1
                             : span / stride + 1;
    if (Lout <= 0) return ox_fail(err, cap, "AveragePool: empty output");
    int64_t od[3] = { N, C, Lout };
    OtTensor *o = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    const float *A = (const float *)a->data;
    float *O = (float *)o->data;
    for (int64_t nn = 0; nn < N; nn++)
        for (int64_t cc = 0; cc < C; cc++) {
            const float *Ai = A + ((size_t)nn * (size_t)C + (size_t)cc) * (size_t)L;
            float *Oi = O + ((size_t)nn * (size_t)C + (size_t)cc) * (size_t)Lout;
            for (int64_t l = 0; l < Lout; l++) {
                int64_t start = l * stride - p0;
                double sum = 0;
                int64_t valid = 0;
                for (int64_t j = 0; j < k; j++) {
                    int64_t pos = start + j * dil;
                    if (pos >= 0 && pos < L) { sum += Ai[pos]; valid++; }
                }
                int64_t denom = cip ? k : valid;
                Oi[l] = denom > 0 ? (float)(sum / (double)denom) : 0.0f;
            }
        }
    if (ox_map_put(x, n->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- fused GELU chain (Div -> Erf -> Add -> Mul -> Mul) --------------------

typedef struct {
    const float *a;
    float *o;
    size_t n, chunk;
    float divv, addv, mulv;
} Gelu5Job;

#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static void gelu5_range_avx(const float *va, float *vo, size_t lo, size_t hi,
                            float divv, float addv, float mulv) {
    size_t i = lo;
    const __m256 vdiv = _mm256_set1_ps(divv);
    const __m256 vadd = _mm256_set1_ps(addv);
    const __m256 vmul = _mm256_set1_ps(mulv);
    for (; i + 16 <= hi; i += 16) {
        __m256 vx0 = _mm256_loadu_ps(va + i);
        __m256 vx1 = _mm256_loadu_ps(va + i + 8);
        __m256 vd0 = _mm256_div_ps(vx0, vdiv);
        __m256 vd1 = _mm256_div_ps(vx1, vdiv);
        __m256 ve0 = un_erf_ps_avx(vd0);
        __m256 ve1 = un_erf_ps_avx(vd1);
        __m256 vt0 = _mm256_mul_ps(vmul, _mm256_add_ps(ve0, vadd));
        __m256 vt1 = _mm256_mul_ps(vmul, _mm256_add_ps(ve1, vadd));
        _mm256_storeu_ps(vo + i, _mm256_mul_ps(vx0, vt0));
        _mm256_storeu_ps(vo + i + 8, _mm256_mul_ps(vx1, vt1));
        int m0 = _mm256_movemask_ps(_mm256_cmp_ps(vd0, vd0, _CMP_NEQ_UQ));
        int m1 = _mm256_movemask_ps(_mm256_cmp_ps(vd1, vd1, _CMP_NEQ_UQ));
        if (m0 | m1) {
            for (int k = 0; k < 8; k++) {
                int bit = 1 << k;
                if (m0 & bit) {
                    float e = erff(va[i + k] / divv);
                    vo[i + k] = va[i + k] * (mulv * (e + addv));
                }
                if (m1 & bit) {
                    float e = erff(va[i + 8 + k] / divv);
                    vo[i + 8 + k] = va[i + 8 + k] * (mulv * (e + addv));
                }
            }
        }
    }
    for (; i + 8 <= hi; i += 8) {
        __m256 vx = _mm256_loadu_ps(va + i);
        __m256 vd = _mm256_div_ps(vx, vdiv);
        __m256 ve = un_erf_ps_avx(vd);
        __m256 vt = _mm256_mul_ps(vmul, _mm256_add_ps(ve, vadd));
        _mm256_storeu_ps(vo + i, _mm256_mul_ps(vx, vt));
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(vd, vd, _CMP_NEQ_UQ));
        if (mask)
            for (int k = 0; k < 8; k++)
                if (mask & (1 << k)) {
                    float e = erff(va[i + k] / divv);
                    vo[i + k] = va[i + k] * (mulv * (e + addv));
                }
    }
#ifdef EW_SSE2
    const __m128 vdiv4 = _mm_set1_ps(divv);
    const __m128 vadd4 = _mm_set1_ps(addv);
    const __m128 vmul4 = _mm_set1_ps(mulv);
    for (; i + 4 <= hi; i += 4) {
        __m128 vx = _mm_loadu_ps(va + i);
        __m128 vd = _mm_div_ps(vx, vdiv4);
        __m128 ve = un_erf_ps(vd);
        __m128 vt = _mm_mul_ps(vmul4, _mm_add_ps(ve, vadd4));
        _mm_storeu_ps(vo + i, _mm_mul_ps(vx, vt));
        int mask = _mm_movemask_ps(_mm_cmpneq_ps(vd, vd));
        if (mask)
            for (int k = 0; k < 4; k++)
                if (mask & (1 << k)) {
                    float e = erff(va[i + k] / divv);
                    vo[i + k] = va[i + k] * (mulv * (e + addv));
                }
    }
#endif
    for (; i < hi; i++) {
        float e = erff(va[i] / divv);
        vo[i] = va[i] * (mulv * (e + addv));
    }
}
#endif

static void gelu5_worker(void *arg, int id) {
    const Gelu5Job *j = arg;
    size_t lo = (size_t)id * j->chunk;
    size_t hi = lo + j->chunk;
    if (hi > j->n) hi = j->n;
#ifdef KLLM_HAVE_AVX_KERNELS
    if (qf_isa_at_least(QF_ISA_AVX)) {
        gelu5_range_avx(j->a, j->o, lo, hi, j->divv, j->addv, j->mulv);
        return;
    }
#endif
    for (size_t i = lo; i < hi; i++) {
        float e = erff(j->a[i] / j->divv);
        j->o[i] = j->a[i] * (j->mulv * (e + j->addv));
    }
}

static int scalar_const_f(const OnnxExec *x, const char *name, float *out) {
    Entry *e = ox_map_find(x, name ? name : "");
    if (!e || !e->t || e->t->dtype != ONNX_FLOAT || !e->t->data ||
        e->t->nelem != 1)
        return 0;
    *out = ((const float *)e->t->data)[0];
    return 1;
}

static const char *other_input(const OnnxNode *n, const char *chain_out) {
    if (n->n_inputs != 2) return NULL;
    if (n->inputs[0] && !strcmp(n->inputs[0], chain_out))
        return n->inputs[1];
    if (n->inputs[1] && !strcmp(n->inputs[1], chain_out))
        return n->inputs[0];
    return NULL;
}

int ox_gelu5_supported(OnnxExec *x, const OnnxNode *n0, const OnnxNode *n1,
                       const OnnxNode *n2, const OnnxNode *n3,
                       const OnnxNode *n4) {
    if (!n0 || !n1 || !n2 || !n3 || !n4) return 0;
    if (!n0->op_type || strcmp(n0->op_type, "Div") ||
        !n1->op_type || strcmp(n1->op_type, "Erf") ||
        !n2->op_type || strcmp(n2->op_type, "Add") ||
        !n3->op_type || strcmp(n3->op_type, "Mul") ||
        !n4->op_type || strcmp(n4->op_type, "Mul"))
        return 0;
    if (n0->n_inputs != 2 || n1->n_inputs != 1 || n2->n_inputs != 2 ||
        n3->n_inputs != 2 || n4->n_inputs != 2)
        return 0;
    if (n0->n_outputs < 1 || n1->n_outputs < 1 || n2->n_outputs < 1 ||
        n3->n_outputs < 1 || n4->n_outputs < 1)
        return 0;
    if (!n0->outputs[0] || !n1->outputs[0] || !n2->outputs[0] ||
        !n3->outputs[0] || !n4->outputs[0])
        return 0;
    if (!n1->inputs[0] || strcmp(n1->inputs[0], n0->outputs[0])) return 0;
    const char *a2 = other_input(n2, n1->outputs[0]);
    const char *a3 = other_input(n3, n2->outputs[0]);
    const char *a4 = other_input(n4, n3->outputs[0]);
    if (!a2 || !a3 || !a4) return 0;
    if (!n0->inputs[0] || !n0->inputs[1] || strcmp(a4, n0->inputs[0]))
        return 0;
    Entry *xe = ox_map_find(x, n0->inputs[0]);
    if (!xe || !xe->t || xe->t->dtype != ONNX_FLOAT || !xe->t->data)
        return 0;
    const char *dconst = other_input(n0, n0->inputs[0]);
    float tmp;
    return dconst && scalar_const_f(x, dconst, &tmp) &&
           scalar_const_f(x, a2, &tmp) &&
           scalar_const_f(x, a3, &tmp);
}

int ox_exec_gelu5(OnnxExec *x, const OnnxNode *n0, const OnnxNode *n2,
                  const OnnxNode *n3, const OnnxNode *n4,
                  char *err, size_t cap) {
    const OtTensor *in = ox_map_find(x, n0->inputs[0])->t;
    /* Recover constants by position: the chain output is whichever Add/Mul
       input is not a scalar constant. */
    const char *c2, *c3;
    Entry *e2 = ox_map_find(x, n2->inputs[0]);
    Entry *e3 = ox_map_find(x, n3->inputs[0]);
    if (e2 && e2->t && e2->t->dtype == ONNX_FLOAT && e2->t->nelem == 1)
        c2 = n2->inputs[0];
    else
        c2 = n2->inputs[1];
    if (e3 && e3->t && e3->t->dtype == ONNX_FLOAT && e3->t->nelem == 1)
        c3 = n3->inputs[0];
    else
        c3 = n3->inputs[1];
    const char *cdiv = NULL;
    Entry *e0a = ox_map_find(x, n0->inputs[0]);
    Entry *e0b = ox_map_find(x, n0->inputs[1]);
    if (e0a && e0a->t && e0a->t->dtype == ONNX_FLOAT && e0a->t->nelem == 1)
        cdiv = n0->inputs[0];
    else if (e0b && e0b->t && e0b->t->dtype == ONNX_FLOAT && e0b->t->nelem == 1)
        cdiv = n0->inputs[1];
    float divv, addv, mulv;
    if (!cdiv || !scalar_const_f(x, cdiv, &divv) ||
        !scalar_const_f(x, c2, &addv) ||
        !scalar_const_f(x, c3, &mulv))
        return ox_fail(err, cap, "gelu5: bad scalar constants");
    OtTensor *o = ox_ot_new_raw(ONNX_FLOAT, in->ndim, in->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    const float *va = (const float *)in->data;
    float *vo = (float *)o->data;
    if (in->nelem >= 65536 && par_threads() > 1) {
        int nt = par_threads();
        size_t chunk = (in->nelem + (size_t)nt - 1) / (size_t)nt;
        Gelu5Job j = { va, vo, in->nelem, chunk, divv, addv, mulv };
        par_run(nt, gelu5_worker, &j);
    } else {
        Gelu5Job j = { va, vo, in->nelem, in->nelem, divv, addv, mulv };
        gelu5_worker(&j, 0);
    }
    if (ox_map_put(x, n4->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- fused RMSNorm chain (9 nodes) -----------------------------------------

typedef struct {
    const float *x, *w, *b;
    float *o;
    int rows, cols, row_chunk;
    float eps;
} Rms9Job;

static double rms9_row_sum(const float *row, size_t cnt, int square,
                           float mean) {
    size_t i = 0;
    double sum;
#ifdef EW_SSE2
    __m128d s0 = _mm_setzero_pd(), s1 = _mm_setzero_pd();
    if (square) {
        const __m128 vm = _mm_set1_ps(mean);
        for (; i + 4 <= cnt; i += 4) {
            __m128 v = _mm_sub_ps(_mm_loadu_ps(row + i), vm);
            v = _mm_mul_ps(v, v);
            s0 = _mm_add_pd(s0, _mm_cvtps_pd(v));
            s1 = _mm_add_pd(s1, _mm_cvtps_pd(_mm_movehl_ps(v, v)));
        }
    } else {
        for (; i + 4 <= cnt; i += 4) {
            __m128 v = _mm_loadu_ps(row + i);
            s0 = _mm_add_pd(s0, _mm_cvtps_pd(v));
            s1 = _mm_add_pd(s1, _mm_cvtps_pd(_mm_movehl_ps(v, v)));
        }
    }
    s0 = _mm_add_pd(s0, s1);
    double lane[2];
    _mm_storeu_pd(lane, s0);
    sum = lane[0] + lane[1];
#else
    sum = 0.0;
#endif
    for (; i < cnt; i++) {
        if (square) {
            float sub = row[i] - mean;
            sum += (double)(sub * sub);
        } else {
            sum += row[i];
        }
    }
    return sum;
}

static void rms9_worker(void *arg, int id) {
    const Rms9Job *j = arg;
    int lo = id * j->row_chunk;
    int hi = lo + j->row_chunk;
    if (hi > j->rows) hi = j->rows;
    size_t cnt = (size_t)j->cols;
    double dcnt = (double)(cnt ? cnt : 1);
    __m128 vw, vb, vden, vmean;
    (void)vw; (void)vb; (void)vden; (void)vmean;
    for (int r = lo; r < hi; r++) {
        const float *row = j->x + (size_t)r * cnt;
        float *dst = j->o + (size_t)r * cnt;
        float mean = (float)(rms9_row_sum(row, cnt, 0, 0.0f) / dcnt);
        float var = (float)(rms9_row_sum(row, cnt, 1, mean) / dcnt);
        float denom = sqrtf(var + j->eps);
        size_t i = 0;
#ifdef EW_SSE2
        vmean = _mm_set1_ps(mean);
        vden = _mm_set1_ps(denom);
        for (; i + 4 <= cnt; i += 4) {
            __m128 v = _mm_sub_ps(_mm_loadu_ps(row + i), vmean);
            v = _mm_div_ps(v, vden);
            vw = _mm_loadu_ps(j->w + i);
            vb = _mm_loadu_ps(j->b + i);
            v = _mm_add_ps(_mm_mul_ps(v, vw), vb);
            _mm_storeu_ps(dst + i, v);
        }
#endif
        for (; i < cnt; i++) {
            float div = (row[i] - mean) / denom;
            dst[i] = (float)((div * j->w[i]) + j->b[i]);
        }
    }
}

static int rms9_axes_last(const OnnxExec *x, const OnnxNode *n, int ndim) {
    if (n->n_inputs < 2 || !n->inputs[1]) return 0;
    Entry *e = ox_map_find(x, n->inputs[1]);
    if (!e || !e->t || !e->t->data || e->t->dtype != ONNX_INT64 ||
        e->t->nelem != 1)
        return 0;
    int64_t ax = ((const int64_t *)e->t->data)[0];
    if (ax < 0) ax += ndim;
    int64_t kd = 1;
    ox_attr_i(n, "keepdims", &kd);
    if (!kd) return 0;
    return ax == ndim - 1;
}

static int rms9_vec_param(const OnnxExec *x, const OnnxNode *n,
                          int input_idx, int cols, const float **out) {
    const char *name = n->inputs[input_idx];
    if (!name) return 0;
    Entry *e = ox_map_find(x, name);
    if (!e || !e->t || !e->t->data || e->t->dtype != ONNX_FLOAT) return 0;
    const OtTensor *t = e->t;
    if (t->nelem != (size_t)cols) return 0;
    if (t->ndim < 1 || t->dim[t->ndim - 1] != cols) return 0;
    for (int i = 0; i < t->ndim - 1; i++)
        if (t->dim[i] != 1) return 0;
    *out = (const float *)t->data;
    return 1;
}

int ox_rmsnorm9_supported(OnnxExec *x, const OnnxNode *const *ns) {
    for (int i = 0; i < 9; i++) {
        if (!ns[i] || !ns[i]->op_type) return 0;
        if (i == 0 && strcmp(ns[i]->op_type, "ReduceMean")) return 0;
        if (i == 1 && strcmp(ns[i]->op_type, "Sub")) return 0;
        if (i == 2 && strcmp(ns[i]->op_type, "Pow")) return 0;
        if (i == 3 && strcmp(ns[i]->op_type, "ReduceMean")) return 0;
        if (i == 4 && strcmp(ns[i]->op_type, "Add")) return 0;
        if (i == 5 && strcmp(ns[i]->op_type, "Sqrt")) return 0;
        if (i == 6 && strcmp(ns[i]->op_type, "Div")) return 0;
        if (i == 7 && strcmp(ns[i]->op_type, "Mul")) return 0;
        if (i == 8 && strcmp(ns[i]->op_type, "Add")) return 0;
        if (ns[i]->n_outputs < 1 || !ns[i]->outputs[0]) return 0;
    }
    const OnnxNode *n0 = ns[0], *n1 = ns[1], *n2 = ns[2], *n3 = ns[3];
    const OnnxNode *n4 = ns[4], *n5 = ns[5], *n6 = ns[6], *n7 = ns[7];
    const OnnxNode *n8 = ns[8];
    if (n0->n_inputs < 1 || !n0->inputs[0] || n1->n_inputs != 2 ||
        n2->n_inputs != 2 || n3->n_inputs < 1 || !n3->inputs[0] ||
        n4->n_inputs != 2 || n5->n_inputs != 1 || n6->n_inputs != 2 ||
        n7->n_inputs != 2 || n8->n_inputs != 2)
        return 0;
    if (!n1->inputs[0] || strcmp(n1->inputs[0], n0->inputs[0]) ||
        !n1->inputs[1] || strcmp(n1->inputs[1], n0->outputs[0]))
        return 0;
    if (!n2->inputs[0] || strcmp(n2->inputs[0], n1->outputs[0]) ||
        !n3->inputs[0] || strcmp(n3->inputs[0], n2->outputs[0]))
        return 0;
    if (!n4->inputs[0] || strcmp(n4->inputs[0], n3->outputs[0]) ||
        !n5->inputs[0] || strcmp(n5->inputs[0], n4->outputs[0]) ||
        !n6->inputs[0] || strcmp(n6->inputs[0], n1->outputs[0]) ||
        !n6->inputs[1] || strcmp(n6->inputs[1], n5->outputs[0]) ||
        !n7->inputs[0] || strcmp(n7->inputs[0], n6->outputs[0]) ||
        !n8->inputs[0] || strcmp(n8->inputs[0], n7->outputs[0]))
        return 0;
    Entry *xe = ox_map_find(x, n0->inputs[0]);
    if (!xe || !xe->t || !xe->t->data || xe->t->dtype != ONNX_FLOAT)
        return 0;
    const OtTensor *xt = xe->t;
    if (xt->ndim != 3 || xt->dim[0] != 1 || xt->dim[1] <= 0 ||
        xt->dim[2] <= 0 || xt->dim[1] > 0x7fffffff ||
        xt->dim[2] > 0x7fffffff)
        return 0;
    int cols = (int)xt->dim[2];
    if (!rms9_axes_last(x, n0, xt->ndim) || !rms9_axes_last(x, n3, xt->ndim))
        return 0;
    float powv;
    if (!scalar_const_f(x, n2->inputs[1], &powv) || powv != 2.0f) return 0;
    float eps;
    if (!scalar_const_f(x, n4->inputs[1], &eps)) return 0;
    const float *w, *b;
    if (!rms9_vec_param(x, n7, 1, cols, &w) ||
        !rms9_vec_param(x, n8, 1, cols, &b))
        return 0;
    return 1;
}

int ox_exec_rmsnorm9(OnnxExec *x, const OnnxNode *const *ns,
                     char *err, size_t cap) {
    const OnnxNode *n0 = ns[0], *n2 = ns[2], *n4 = ns[4], *n7 = ns[7];
    const OnnxNode *n8 = ns[8];
    const OtTensor *xt = ox_map_find(x, n0->inputs[0])->t;
    int rows = (int)xt->dim[1], cols = (int)xt->dim[2];
    float eps;
    const float *w, *b;
    if (!scalar_const_f(x, n4->inputs[1], &eps) ||
        !rms9_vec_param(x, n7, 1, cols, &w) ||
        !rms9_vec_param(x, n8, 1, cols, &b))
        return ox_fail(err, cap, "rmsnorm9: bad parameters");
    (void)n2;
    OtTensor *o = ox_ot_new_raw(ONNX_FLOAT, xt->ndim, xt->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    int nt = ((size_t)rows * (size_t)cols >= 65536 && par_threads() > 1)
                 ? par_threads() : 1;
    Rms9Job j = { .x = (const float *)xt->data, .w = w, .b = b,
                  .o = (float *)o->data, .rows = rows, .cols = cols,
                  .row_chunk = (rows + nt - 1) / nt, .eps = eps };
    par_run(nt, rms9_worker, &j);
    if (ox_map_put(x, n8->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- fused iSTFT complex mirror (9 nodes: 2 Mul, 4 Slice, Neg, 2 Concat) ----

typedef struct {
    const float *c, *co, *si;
    float *re0, *im0, *re1, *im1;
    int rows, cols, out_rows, row_chunk;
} CmplxCatJob;

#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static void cmplxcat_row_avx(const CmplxCatJob *j, int r) {
    const float *cl = j->c + (size_t)r * j->cols;
    const float *co = j->co + (size_t)r * j->cols;
    const float *si = j->si + (size_t)r * j->cols;
    float *re = j->re0 + (size_t)r * j->cols;
    float *im = j->im0 + (size_t)r * j->cols;
    int mirror = r >= 1 && r <= j->rows - 2;
    float *mre = mirror ? j->re1 + (size_t)(j->out_rows - r) * j->cols : NULL;
    float *mim = mirror ? j->im1 + (size_t)(j->out_rows - r) * j->cols : NULL;
    size_t i = 0, n = (size_t)j->cols;
    const __m256 neg = _mm256_set1_ps(-0.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 vc = _mm256_loadu_ps(cl + i);
        __m256 vr = _mm256_mul_ps(vc, _mm256_loadu_ps(co + i));
        __m256 vi = _mm256_mul_ps(vc, _mm256_loadu_ps(si + i));
        _mm256_storeu_ps(re + i, vr);
        _mm256_storeu_ps(im + i, vi);
        if (mirror) {
            _mm256_storeu_ps(mre + i, vr);
            _mm256_storeu_ps(mim + i, _mm256_xor_ps(vi, neg));
        }
    }
    for (; i < n; i++) {
        float vc = cl[i];
        float vr = vc * co[i];
        float vi = vc * si[i];
        re[i] = vr;
        im[i] = vi;
        if (mirror) {
            mre[i] = vr;
            mim[i] = -vi;
        }
    }
}
#endif

static void cmplxcat_row(const CmplxCatJob *j, int r) {
    const float *cl = j->c + (size_t)r * j->cols;
    const float *co = j->co + (size_t)r * j->cols;
    const float *si = j->si + (size_t)r * j->cols;
    float *re = j->re0 + (size_t)r * j->cols;
    float *im = j->im0 + (size_t)r * j->cols;
    int mirror = r >= 1 && r <= j->rows - 2;
    float *mre = mirror ? j->re1 + (size_t)(j->out_rows - r) * j->cols : NULL;
    float *mim = mirror ? j->im1 + (size_t)(j->out_rows - r) * j->cols : NULL;
    size_t i = 0, n = (size_t)j->cols;
#ifdef EW_SSE2
    const __m128 neg4 = _mm_set1_ps(-0.0f);
    for (; i + 4 <= n; i += 4) {
        __m128 vc = _mm_loadu_ps(cl + i);
        __m128 vr = _mm_mul_ps(vc, _mm_loadu_ps(co + i));
        __m128 vi = _mm_mul_ps(vc, _mm_loadu_ps(si + i));
        _mm_storeu_ps(re + i, vr);
        _mm_storeu_ps(im + i, vi);
        if (mirror) {
            _mm_storeu_ps(mre + i, vr);
            _mm_storeu_ps(mim + i, _mm_xor_ps(vi, neg4));
        }
    }
#endif
    for (; i < n; i++) {
        float vc = cl[i];
        float vr = vc * co[i];
        float vi = vc * si[i];
        re[i] = vr;
        im[i] = vi;
        if (mirror) {
            mre[i] = vr;
            mim[i] = -vi;
        }
    }
}

static void cmplxcat_worker(void *arg, int id) {
    const CmplxCatJob *j = arg;
    int lo = id * j->row_chunk;
    int hi = lo + j->row_chunk;
    if (hi > j->rows) hi = j->rows;
#ifdef KLLM_HAVE_AVX_KERNELS
    if (qf_isa_at_least(QF_ISA_AVX)) {
        for (int r = lo; r < hi; r++) cmplxcat_row_avx(j, r);
        return;
    }
#endif
    for (int r = lo; r < hi; r++) cmplxcat_row(j, r);
}

static int slice_i64(const OnnxExec *x, const OnnxNode *n, int arg,
                     int64_t *out) {
    if (arg >= n->n_inputs || !n->inputs[arg] || !n->inputs[arg][0])
        return 0;
    Entry *e = ox_map_find(x, n->inputs[arg]);
    if (!e || !e->t || !e->t->data || e->t->nelem != 1)
        return 0;
    if (e->t->dtype != ONNX_INT64 && e->t->dtype != ONNX_INT32) return 0;
    *out = ox_i64_at(e->t, 0);
    return 1;
}

static int slice_forward1(const OnnxExec *x, const OnnxNode *n) {
    int64_t st, en, ax, step;
    if (n->n_inputs != 5) return 0;
    if (!slice_i64(x, n, 1, &st) || !slice_i64(x, n, 2, &en) ||
        !slice_i64(x, n, 3, &ax) || !slice_i64(x, n, 4, &step))
        return 0;
    return st == 1 && en == -1 && ax == 1 && step == 1;
}

static int slice_reverse1(const OnnxExec *x, const OnnxNode *n) {
    int64_t st, en, ax, step;
    if (n->n_inputs != 5) return 0;
    if (!slice_i64(x, n, 1, &st) || !slice_i64(x, n, 2, &en) ||
        !slice_i64(x, n, 3, &ax) || !slice_i64(x, n, 4, &step))
        return 0;
    return st == -1 && en == INT64_MIN && ax == 1 && step == -1;
}

int ox_cmplxcat_supported(OnnxExec *x, const OnnxNode *const *ns) {
    static const char *const ops[9] = {
        "Mul", "Mul", "Slice", "Slice", "Concat",
        "Slice", "Slice", "Neg", "Concat"
    };
    for (int i = 0; i < 9; i++) {
        if (!ns[i] || !ns[i]->op_type || strcmp(ns[i]->op_type, ops[i]))
            return 0;
        if (ns[i]->n_outputs < 1 || !ns[i]->outputs[0]) return 0;
    }
    const OnnxNode *m0 = ns[0], *m1 = ns[1], *s0 = ns[2], *f0 = ns[3];
    const OnnxNode *c0 = ns[4], *s1 = ns[5], *f1 = ns[6], *ng = ns[7];
    const OnnxNode *c1 = ns[8];
    if (m0->n_inputs != 2 || m1->n_inputs != 2 || s0->n_inputs != 5 ||
        f0->n_inputs != 5 || c0->n_inputs != 2 || s1->n_inputs != 5 ||
        f1->n_inputs != 5 || ng->n_inputs != 1 || c1->n_inputs != 2)
        return 0;
    if (!m0->inputs[0] || !m0->inputs[1] || !m1->inputs[0] ||
        !m1->inputs[1] || strcmp(m0->inputs[0], m1->inputs[0]))
        return 0;
    if (!s0->inputs[0] || strcmp(s0->inputs[0], m0->outputs[0]) ||
        !f0->inputs[0] || strcmp(f0->inputs[0], s0->outputs[0]) ||
        !c0->inputs[0] || strcmp(c0->inputs[0], m0->outputs[0]) ||
        !c0->inputs[1] || strcmp(c0->inputs[1], f0->outputs[0]))
        return 0;
    if (!s1->inputs[0] || strcmp(s1->inputs[0], m1->outputs[0]) ||
        !f1->inputs[0] || strcmp(f1->inputs[0], s1->outputs[0]) ||
        !ng->inputs[0] || strcmp(ng->inputs[0], f1->outputs[0]) ||
        !c1->inputs[0] || strcmp(c1->inputs[0], m1->outputs[0]) ||
        !c1->inputs[1] || strcmp(c1->inputs[1], ng->outputs[0]))
        return 0;
    if (!slice_forward1(x, s0) || !slice_reverse1(x, f0) ||
        !slice_forward1(x, s1) || !slice_reverse1(x, f1))
        return 0;
    int64_t ax0 = 0, ax1 = 0;
    ox_attr_i(c0, "axis", &ax0);
    ox_attr_i(c1, "axis", &ax1);
    if (ax0 != 1 || ax1 != 1) return 0;
    Entry *ec = ox_map_find(x, m0->inputs[0]);
    Entry *eo = ox_map_find(x, m0->inputs[1]);
    Entry *es = ox_map_find(x, m1->inputs[1]);
    if (!ec || !eo || !es || !ec->t || !eo->t || !es->t ||
        !ec->t->data || !eo->t->data || !es->t->data)
        return 0;
    const OtTensor *t0 = ec->t, *t1 = eo->t, *t2 = es->t;
    if (t0->dtype != ONNX_FLOAT || t1->dtype != ONNX_FLOAT ||
        t2->dtype != ONNX_FLOAT)
        return 0;
    if (t0->ndim != 3 || t0->dim[0] != 1 || t1->ndim != 3 ||
        t2->ndim != 3)
        return 0;
    for (int i = 0; i < 3; i++)
        if (t1->dim[i] != t0->dim[i] || t2->dim[i] != t0->dim[i])
            return 0;
    if (t0->dim[1] < 3 || t0->dim[1] > 0x7fffffff ||
        t0->dim[2] <= 0 || t0->dim[2] > 0x7fffffff)
        return 0;
    return 1;
}

int ox_exec_cmplxcat(OnnxExec *x, const OnnxNode *const *ns,
                     char *err, size_t cap) {
    const OnnxNode *m0 = ns[0], *m1 = ns[1], *c0 = ns[4], *c1 = ns[8];
    const OtTensor *cl = ox_map_find(x, m0->inputs[0])->t;
    const OtTensor *co = ox_map_find(x, m0->inputs[1])->t;
    const OtTensor *si = ox_map_find(x, m1->inputs[1])->t;
    int rows = (int)cl->dim[1], cols = (int)cl->dim[2];
    int out_rows = 2 * rows - 2;
    int64_t od[3] = { 1, out_rows, cols };
    (void)c0; (void)c1;
    OtTensor *o0 = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    OtTensor *o1 = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    if (!o0 || !o1) {
        if (o0) ox_ot_release(o0);
        if (o1) ox_ot_release(o1);
        return ox_fail(err, cap, "out of memory");
    }
    int nt = ((size_t)rows * (size_t)cols >= 65536 && par_threads() > 1)
                 ? par_threads() : 1;
    CmplxCatJob j = { .c = (const float *)cl->data,
                      .co = (const float *)co->data,
                      .si = (const float *)si->data,
                      .re0 = (float *)o0->data, .im0 = (float *)o1->data,
                      .re1 = (float *)o0->data, .im1 = (float *)o1->data,
                      .rows = rows, .cols = cols, .out_rows = out_rows,
                      .row_chunk = (rows + nt - 1) / nt };
    par_run(nt, cmplxcat_worker, &j);
    if (ox_map_put(x, c0->outputs[0], o0)) {
        ox_ot_release(o0);
        ox_ot_release(o1);
        return ox_fail(err, cap, "out of memory");
    }
    if (ox_map_put(x, c1->outputs[0], o1)) {
        ox_ot_release(o1);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- unary ----------------------------------------------------------------


int ox_exec_unary(OnnxExec *x, const OnnxNode *n, int kind, float param,
                      char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int dt = kind == UN_NOT || kind == UN_ISNAN ? ONNX_BOOL : a->dtype;
    OtTensor *o = ox_ot_new_raw(dt, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    if (kind == UN_ISNAN) {
        const float *va = fp(a);
        uint8_t *bo = o->data;
        for (size_t i = 0; i < a->nelem; i++) bo[i] = isnan(va[i]) ? 1 : 0;
    } else if (kind != UN_NOT && a->nelem >= 65536 && par_threads() > 1) {
        int nt = par_threads();
        size_t chunk = (a->nelem + (size_t)nt - 1) / (size_t)nt;
        UnJob j = { .kind = kind, .a = a->data, .o = o->data,
                    .n = a->nelem, .chunk = chunk, .p = param };
        par_run(nt, un_worker, &j);
    } else if (kind != UN_NOT) {
        un_range(kind, fp(a), fw(o), 0, a->nelem, param);
    }
    if (kind == UN_NOT) {
        const uint8_t *b = a->data;
        uint8_t *bo = o->data;
        for (size_t i = 0; i < a->nelem; i++) bo[i] = b[i] ? 0 : 1;
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- cast -----------------------------------------------------------------

int ox_exec_cast(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int64_t to = 0;
    if (!ox_attr_i(n, "to", &to)) return ox_fail(err, cap, "Cast without 'to'");
    if (a->dtype == (int)to) {
        // Casting to the same type is a no-op; share the buffer instead of
        // copying multi-megabyte activations.
        OtTensor *alias = ox_ot_alias_view(a->dtype, a->ndim, a->dim, a);
        if (alias) {
            if (ox_map_put(x, n->outputs[0], alias)) {
                ox_ot_release(alias);
                return ox_fail(err, cap, "out of memory");
            }
            return 0;
        }
    }
    OtTensor *o = ox_ot_new_raw((int)to, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "unsupported cast to %s", onnx_dtype_name((int)to));
    if (a->nelem >= 65536 && par_threads() > 1) {
        CastJob j = { a->data, o->data, a->dtype, o->dtype, a->nelem };
        par_run(par_threads(), cast_worker, &j);
    } else {
    for (size_t i = 0; i < a->nelem; i++) {
        double v;
        switch (a->dtype) {
        case ONNX_FLOAT: v = fp(a)[i]; break;
        case ONNX_DOUBLE: v = ((const double *)a->data)[i]; break;
        case ONNX_INT64: v = (double)ox_i64_at(a, i); break;
        case ONNX_INT32: v = (double)((const int32_t *)a->data)[i]; break;
        case ONNX_UINT8: v = (double)((const uint8_t *)a->data)[i]; break;
        case ONNX_INT8: v = (double)((const int8_t *)a->data)[i]; break;
        case ONNX_BOOL: v = (double)((const uint8_t *)a->data)[i]; break;
        default: ox_ot_release(o); return ox_fail(err, cap, "cast from %s", onnx_dtype_name(a->dtype));
        }
        switch (o->dtype) {
        case ONNX_FLOAT: fw(o)[i] = (float)v; break;
        case ONNX_DOUBLE: ((double *)o->data)[i] = v; break;
        case ONNX_INT64: ((int64_t *)o->data)[i] = (int64_t)v; break;
        case ONNX_INT32: ((int32_t *)o->data)[i] = (int32_t)v; break;
        case ONNX_UINT8: ((uint8_t *)o->data)[i] = (uint8_t)v; break;
        case ONNX_INT8: ((int8_t *)o->data)[i] = (int8_t)v; break;
        case ONNX_BOOL: ((uint8_t *)o->data)[i] = v != 0; break;
        }
    }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- reductions -----------------------------------------------------------

// Mixed-radix odometer over the reduced axes only. Advancing every reduced
// axis at every step skipped combinations when dimensions shared a factor, so
// a default all-axes reduction read only a fraction of the tensor.
static void reduce_next(int *ridx, const int *red, const int64_t *dim, int ndim) {
    for (int i = ndim - 1; i >= 0; i--) {
        if (!red[i]) continue;
        if (++ridx[i] < (int)dim[i]) return;
        ridx[i] = 0;
    }
}

int ox_exec_reduce(OnnxExec *x, const OnnxNode *n, int kind,
                       char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *axes = n->n_inputs > 1 && n->inputs[1][0]
                           ? ox_map_find(x, n->inputs[1])->t : NULL;
    int64_t keepdims = 1;
    ox_attr_i(n, "keepdims", &keepdims);
    int64_t noop = 0;
    ox_attr_i(n, "noop_with_empty_axes", &noop);
    int red[OX_MAX_DIM] = {0};
    // Older opsets carry the axes as an attribute; newer ones as a second
    // input. Ignoring the attribute reduced the whole tensor to a scalar and
    // broke every layer norm in graphs exported with the attribute form.
    int have_axes = 0;
    if (axes && axes->nelem) {
        for (size_t i = 0; i < axes->nelem; i++) {
            int64_t ax = ox_i64_at(axes, i);
            if (ax < 0) ax += a->ndim;
            if (ax < 0 || ax >= a->ndim) return ox_fail(err, cap, "reduce axis out of range");
            red[ax] = 1;
            have_axes = 1;
        }
    } else if (axes || onnx_attr(n, "axes")) {
        const OnnxAttr *aa = onnx_attr(n, "axes");
        for (int i = 0; aa && i < (int)aa->n_ints; i++) {
            int64_t ax = aa->ints[i];
            if (ax < 0) ax += a->ndim;
            if (ax < 0 || ax >= a->ndim) return ox_fail(err, cap, "reduce axis out of range");
            red[ax] = 1;
            have_axes = 1;
        }
    }
    if (!have_axes && !(noop && (axes || onnx_attr(n, "axes"))))
        for (int i = 0; i < a->ndim; i++) red[i] = 1;

    int64_t full[OX_MAX_DIM];
    for (int i = 0; i < a->ndim; i++) full[i] = red[i] ? 1 : a->dim[i];
    OtTensor *tmp = ox_ot_new(a->dtype, a->ndim, full);
    if (!tmp) return ox_fail(err, cap, "out of memory");

    size_t os[OX_MAX_DIM];
    ox_strides_of(a->dim, a->ndim, os);   // index the source, not the reduced view
    size_t outn = 1;
    for (int i = 0; i < a->ndim; i++) outn *= (size_t)full[i];

    int idx[OX_MAX_DIM] = {0};
    int only_last = a->ndim >= 1 && red[a->ndim - 1];
    for (int i = 0; only_last && i + 1 < a->ndim; i++)
        if (red[i]) only_last = 0;
    if (only_last && a->dtype == ONNX_FLOAT &&
        (kind == RD_MEAN || kind == RD_SUM)) {
        size_t cnt = (size_t)a->dim[a->ndim - 1];
        size_t outer = cnt ? a->nelem / cnt : 0;
        const float *src = fp(a);
        float *dst = fw(tmp);
        for (size_t r = 0; r < outer; r++) {
            const float *row = src + r * cnt;
            size_t i = 0;
            double sum;
#ifdef EW_SSE2
            __m128d s0 = _mm_setzero_pd(), s1 = _mm_setzero_pd();
            for (; i + 4 <= cnt; i += 4) {
                __m128 v = _mm_loadu_ps(row + i);
                s0 = _mm_add_pd(s0, _mm_cvtps_pd(v));
                s1 = _mm_add_pd(s1, _mm_cvtps_pd(_mm_movehl_ps(v, v)));
            }
            s0 = _mm_add_pd(s0, s1);
            double lane[2];
            _mm_storeu_pd(lane, s0);
            sum = lane[0] + lane[1];
#else
            sum = 0.0;
#endif
            for (; i < cnt; i++) sum += row[i];
            dst[r] = kind == RD_MEAN
                     ? (float)(sum / (double)(cnt ? cnt : 1))
                     : (float)sum;
        }
    } else for (size_t k = 0; k < outn; k++) {
        size_t base = 0;
        size_t cnt = 1;
        for (int i = 0; i < a->ndim; i++) {
            base += (size_t)idx[i] * os[i];
            if (red[i]) cnt *= (size_t)a->dim[i];
        }
        if (kind == RD_MEAN) {
            double acc = 0;
            int ridx[OX_MAX_DIM] = {0};
            for (size_t c = 0; c < cnt; c++) {
                size_t p = base;
                for (int i = 0; i < a->ndim; i++)
                    if (red[i]) p += (size_t)ridx[i] * os[i];
                reduce_next(ridx, red, a->dim, a->ndim);
                acc += fp(a)[p];
            }
            fw(tmp)[k] = (float)(acc / (double)(cnt ? cnt : 1));
        } else if (kind == RD_SUM) {
            if (a->dtype == ONNX_INT64) {
                int64_t acc = 0;
                int ridx[OX_MAX_DIM] = {0};
                for (size_t c = 0; c < cnt; c++) {
                    size_t p = base;
                    for (int i = 0; i < a->ndim; i++)
                        if (red[i]) p += (size_t)ridx[i] * os[i];
                    reduce_next(ridx, red, a->dim, a->ndim);
                    acc += ox_i64_at(a, p);
                }
                ((int64_t *)tmp->data)[k] = acc;
            } else {
                double acc = 0;
                int ridx[OX_MAX_DIM] = {0};
                for (size_t c = 0; c < cnt; c++) {
                    size_t p = base;
                    for (int i = 0; i < a->ndim; i++)
                        if (red[i]) p += (size_t)ridx[i] * os[i];
                    reduce_next(ridx, red, a->dim, a->ndim);
                    acc += fp(a)[p];
                }
                fw(tmp)[k] = (float)acc;
            }
        } else if (kind == RD_L2) {
            double acc = 0;
            int ridx[OX_MAX_DIM] = {0};
            for (size_t c = 0; c < cnt; c++) {
                size_t p = base;
                for (int i = 0; i < a->ndim; i++)
                    if (red[i]) p += (size_t)ridx[i] * os[i];
                reduce_next(ridx, red, a->dim, a->ndim);
                double v = fp(a)[p];
                acc += v * v;
            }
            fw(tmp)[k] = (float)sqrt(acc);
        } else {
            int is_max = kind == RD_MAX;
            int64_t besti = 0;
            double best = is_max ? -INFINITY : INFINITY;
            int ridx[OX_MAX_DIM] = {0};
            for (size_t c = 0; c < cnt; c++) {
                size_t p = base;
                for (int i = 0; i < a->ndim; i++)
                    if (red[i]) p += (size_t)ridx[i] * os[i];
                reduce_next(ridx, red, a->dim, a->ndim);
                double v = a->dtype == ONNX_INT64 ? (double)ox_i64_at(a, p) : (double)fp(a)[p];
                if (is_max ? (v > best) : (v < best)) { best = v; besti = (int64_t)v; }
            }
            if (a->dtype == ONNX_INT64) ((int64_t *)tmp->data)[k] = besti;
            else fw(tmp)[k] = (float)best;
        }
        for (int i = a->ndim - 1; i >= 0; i--) {
            if (++idx[i] < full[i]) break;
            idx[i] = 0;
        }
    }
    (void)idx;

    OtTensor *o = tmp;
    if (!keepdims) {
        int64_t sq[OX_MAX_DIM];
        int nd = 0;
        for (int i = 0; i < a->ndim; i++) if (!red[i]) sq[nd++] = a->dim[i];
        if (nd != a->ndim) {
            o = ox_ot_new(a->dtype, nd, sq);
            if (!o) { ox_ot_release(tmp); return ox_fail(err, cap, "out of memory"); }
            memcpy(o->data, tmp->data, tmp->nelem * ox_dtype_size(a->dtype));
            ox_ot_release(tmp);
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- softmax --------------------------------------------------------------

int ox_exec_softmax(OnnxExec *x, const OnnxNode *n, int kind,
                        char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int64_t axis = -1;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return ox_fail(err, cap, "softmax axis");
    size_t outer = 1, dim = (size_t)a->dim[axis], inner = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    OtTensor *o = ox_ot_new_raw(a->dtype, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    const BackendOps *bo = backend_ops_find("cpu");
    if (!bo) {
        ox_ot_release(o);
        return ox_fail(err, cap, "backend ops 'cpu' unavailable");
    }
    if (bo->softmax_f64(fw(o), fp(a), outer, dim, inner,
                        kind == SM_LOGSOFTMAX) != 0) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int32_t ox_zp_at(const OtTensor *t, size_t i) {
    if (!t || t->nelem <= i) return 0;
    switch (t->dtype) {
    case ONNX_UINT8: return ((const uint8_t *)t->data)[i];
    case ONNX_INT8:  return ((const int8_t *)t->data)[i];
    case ONNX_INT32: return ((const int32_t *)t->data)[i];
    case ONNX_INT64: return (int32_t)((const int64_t *)t->data)[i];
    case ONNX_FLOAT: return (int32_t)fp(t)[i];
    default: return 0;
    }
}

// ---- matmul ---------------------------------------------------------------

// Broadcast the batch dimensions of two >=2-D operands into `od` and report
// the operand batch ranks.
static int bcast_batch_dims(const OtTensor *a, const OtTensor *b,
                            int *abd, int *bbd, int *bd_out, int64_t *od,
                            int max_bd, char *err, size_t cap, const char *op) {
    int ab = a->ndim - 2, bb = b->ndim - 2;
    int bd = ab > bb ? ab : bb;
    *abd = ab; *bbd = bb; *bd_out = bd;
    if (bd > max_bd) return ox_fail(err, cap, "%s rank too large", op);
    for (int i = 0; i < bd; i++) {
        int ia = ab - bd + i, ib = bb - bd + i;
        int64_t da = ia >= 0 ? a->dim[ia] : 1;
        int64_t db = ib >= 0 ? b->dim[ib] : 1;
        if (da != db && da != 1 && db != 1)
            return ox_fail(err, cap, "%s batch mismatch", op);
        od[i] = da > db ? da : db;
    }
    return 0;
}

// Map one output batch index onto the corresponding operand batch offsets.
static void bcast_batch_offsets(size_t bt, int bd, const int64_t *od,
                                const OtTensor *a, int abd,
                                const OtTensor *b, int bbd,
                                size_t *ai, size_t *bi) {
    *ai = *bi = 0;
    if (!bd) return;
    int idx[OX_MAX_DIM] = {0};
    size_t rem = bt;
    for (int i = bd - 1; i >= 0; i--) {
        idx[i] = (int)(rem % (size_t)od[i]);
        rem /= (size_t)od[i];
    }
    size_t astep = 1, bstep = 1;
    for (int i = abd - 1; i >= 0; i--) {
        if (a->dim[i] != 1) *ai += (size_t)idx[bd - abd + i] * astep;
        astep *= (size_t)a->dim[i];
    }
    for (int i = bbd - 1; i >= 0; i--) {
        if (b->dim[i] != 1) *bi += (size_t)idx[bd - bbd + i] * bstep;
        bstep *= (size_t)b->dim[i];
    }
}

// ---- f64 DFT matmul fast path ---------------------------------------------
//
// The Silero vocoder iSTFT tail ends with two dense [F,2400] * [2400,2400]
// f64 MatMuls whose right operands are the cosine and sine transform matrices
// cos(2*pi*k*n/N) and sin(2*pi*k*n/N). Each product is just the real or
// imaginary part of an unnormalised inverse DFT of every row, so a mixed-radix
// FFT (N = 2^a * 3^b * 5^c) replaces ~600 ms of dense double GEMM with a few
// milliseconds of O(N log N) transforms. The matrices are recognized by
// spot-checking row/column samples, so an arbitrary dense matrix keeps the
// regular GEMM path.

typedef struct {
    int N, M, nf, rad[16];
    int *perm;
    double *rc, *rs;
} DftCtx;

// Twiddle tables, permutation and factorization depend only on N, so keep the
// last one per thread. The two iSTFT MatMuls (and repeated TTS calls) then
// skip rebuilding 2*N trig calls and the bit-reversal permutation.
typedef struct {
    int N;
    int *perm;
    double *rc, *rs;
} DftTables;
static _Thread_local DftTables dft_tables;

static void dft_ctx_free(DftCtx *c) {
    c->perm = NULL; c->rc = c->rs = NULL;
}

// 0 = not a DFT matrix; 1 = cos (real part); 2 = sin (imag part).
__attribute__((optimize("no-tree-vectorize")))
static int dft_recognize(const double *B, DftCtx *ctx) {
    int N = ctx->N;
    if (N < 32) return 0;
    int kind = fabs(B[0] - 1.0) <= 1e-9 ? 1 : (fabs(B[0]) <= 1e-9 ? 2 : 0);
    if (!kind) return 0;
    const double *rc = ctx->rc, *rs = ctx->rs;
    double v0 = kind == 1 ? 1.0 : 0.0;
    for (int i = 0; i < N; i++)
        if (fabs(B[i] - v0) > 1e-9) return 0;              // row 0
    int rows[40], nr = 0;
    for (int k = 1; k <= 16 && k < N; k++) rows[nr++] = k;
    for (int k = N / 2 - 4; k <= N / 2 + 4; k++)
        if (k > 0 && k < N) rows[nr++] = k;
    for (int k = N - 8; k < N; k++) if (k > 0) rows[nr++] = k;
    for (int ri = 0; ri < nr; ri++) {
        int k = rows[ri];
        const double *row = B + (size_t)k * N;
        int idx = 0;
        for (int n = 0; n < N; n++) {
            double want = kind == 1 ? rc[idx] : rs[idx];
            if (fabs(row[n] - want) > 1e-9) return 0;
            idx += k;
            if (idx >= N) idx -= N;
        }
    }
    return kind;
}

static int dft_ctx_init(DftCtx *ctx, const double *B, int N) {
    memset(ctx, 0, sizeof *ctx);
    if (N < 32 || (N & 1)) return 0;
    int M = N / 2;
    int rem = M, nf = 0;
    int f[3] = { 2, 3, 5 };
    for (int fi = 0; fi < 3; fi++) {
        while (rem % f[fi] == 0) {
            if (nf >= 16) return 0;
            ctx->rad[nf++] = f[fi];
            rem /= f[fi];
        }
    }
    if (rem != 1 || nf < 1) return 0;
    ctx->N = N;
    ctx->M = M;
    ctx->nf = nf;
    if (dft_tables.N != N) {
        int *perm = malloc((size_t)M * sizeof *perm);
        double *rc = malloc((size_t)N * sizeof *rc);
        double *rs = malloc((size_t)N * sizeof *rs);
        if (!perm || !rc || !rs) {
            free(perm); free(rc); free(rs);
            return 0;
        }
        const double two_pi = 6.283185307179586476925286766559;
        for (int t = 0; t < N; t++) {
            double a = two_pi * (double)t / (double)N;
            rc[t] = cos(a);
            rs[t] = sin(a);
        }
        for (int n = 0; n < M; n++) {
            int pos = 0, r = n, cur = M;
            for (int i = 0; i < nf; i++) {
                int d = r % ctx->rad[i];
                r /= ctx->rad[i];
                cur /= ctx->rad[i];
                pos += d * cur;
            }
            perm[n] = pos;
        }
        free(dft_tables.perm);
        free(dft_tables.rc);
        free(dft_tables.rs);
        dft_tables.N = N;
        dft_tables.perm = perm;
        dft_tables.rc = rc;
        dft_tables.rs = rs;
    }
    ctx->perm = dft_tables.perm;
    ctx->rc = dft_tables.rc;
    ctx->rs = dft_tables.rs;
    int kind = dft_recognize(B, ctx);
    if (!kind) { dft_ctx_free(ctx); return 0; }
    return kind;
}

// Unnormalised DFT (+) of length len using the N-root twiddle table; len
// divides N (here len = N/2, the packed real-input complex transform).
static inline void dft_cmul(double ar, double ai, double br, double bi,
                            double *cr, double *ci) {
    *cr = ar * br - ai * bi;
    *ci = ar * bi + ai * br;
}

static void dft_fft_row(double *re, double *im, int len, const DftCtx *c) {
    const int RN = c->N;
    int m = 1;
    for (int si = c->nf - 1; si >= 0; si--) {
        const int p = c->rad[si];
        const int L = p * m;
        const int step = RN / L;
        const int pstep = RN / p;
        if (p == 2) {
            for (int base = 0; base < len; base += L) {
                long long idx1 = 0;
                for (int j = 0; j < m; j++) {
                    int i0 = base + j, i1 = i0 + m;
                    double tr, ti;
                    dft_cmul(re[i1], im[i1], c->rc[idx1], c->rs[idx1], &tr, &ti);
                    double a0r = re[i0], a0i = im[i0];
                    re[i0] = a0r + tr; im[i0] = a0i + ti;
                    re[i1] = a0r - tr; im[i1] = a0i - ti;
                    idx1 += step;
                    if (idx1 >= RN) idx1 -= RN;
                }
            }
        } else if (p == 3) {
            double w3c = c->rc[pstep], w3s = c->rs[pstep];
            double w3c2 = c->rc[2 * pstep], w3s2 = c->rs[2 * pstep];
            for (int base = 0; base < len; base += L) {
                long long idx1 = 0, idx2 = 0;
                for (int j = 0; j < m; j++) {
                    int i0 = base + j, i1 = i0 + m, i2 = i1 + m;
                    double t1r, t1i, t2r, t2i;
                    dft_cmul(re[i1], im[i1], c->rc[idx1], c->rs[idx1], &t1r, &t1i);
                    dft_cmul(re[i2], im[i2], c->rc[idx2], c->rs[idx2], &t2r, &t2i);
                    double a0r = re[i0], a0i = im[i0];
                    re[i0] = a0r + t1r + t2r; im[i0] = a0i + t1i + t2i;
                    double u1r, u1i, u2r, u2i;
                    dft_cmul(t1r, t1i, w3c, w3s, &u1r, &u1i);
                    dft_cmul(t2r, t2i, w3c2, w3s2, &u2r, &u2i);
                    re[i1] = a0r + u1r + u2r; im[i1] = a0i + u1i + u2i;
                    dft_cmul(t1r, t1i, w3c2, w3s2, &u1r, &u1i);
                    dft_cmul(t2r, t2i, w3c, w3s, &u2r, &u2i);
                    re[i2] = a0r + u1r + u2r; im[i2] = a0i + u1i + u2i;
                    idx1 += step; if (idx1 >= RN) idx1 -= RN;
                    idx2 += 2LL * step; if (idx2 >= RN) idx2 -= RN;
                }
            }
        } else if (p == 5) {
            // Winograd 5-point DFT: 8 real-by-complex products instead of 25
            // complex multiplies (the twiddles are already applied above).
            const double c72 = 0.30901699437494745, s72 = 0.9510565162951535;
            const double c144 = -0.8090169943749473, s144 = 0.5877852522924732;
            for (int base = 0; base < len; base += L) {
                long long idxq[5] = { 0, 0, 0, 0, 0 };
                for (int j = 0; j < m; j++) {
                    double tr[5], ti2[5];
                    for (int q = 0; q < 5; q++) {
                        int idx = base + j + q * m;
                        if (q == 0) { tr[0] = re[idx]; ti2[0] = im[idx]; }
                        else dft_cmul(re[idx], im[idx], c->rc[idxq[q]],
                                      c->rs[idxq[q]], &tr[q], &ti2[q]);
                    }
                    double a1r = tr[1] + tr[4], a1i = ti2[1] + ti2[4];
                    double a2r = tr[2] + tr[3], a2i = ti2[2] + ti2[3];
                    double a3r = tr[1] - tr[4], a3i = ti2[1] - ti2[4];
                    double a4r = tr[2] - tr[3], a4i = ti2[2] - ti2[3];
                    double b1r = tr[0] + c72 * a1r + c144 * a2r;
                    double b1i = ti2[0] + c72 * a1i + c144 * a2i;
                    double b2r = tr[0] + c144 * a1r + c72 * a2r;
                    double b2i = ti2[0] + c144 * a1i + c72 * a2i;
                    double s1r = s72 * a3r + s144 * a4r;
                    double s1i = s72 * a3i + s144 * a4i;
                    double s2r = s144 * a3r - s72 * a4r;
                    double s2i = s144 * a3i - s72 * a4i;
                    int i0 = base + j, i1 = i0 + m, i2 = i1 + m;
                    int i3 = i2 + m, i4 = i3 + m;
                    re[i0] = tr[0] + a1r + a2r; im[i0] = ti2[0] + a1i + a2i;
                    re[i1] = b1r - s1i; im[i1] = b1i + s1r;
                    re[i4] = b1r + s1i; im[i4] = b1i - s1r;
                    re[i2] = b2r - s2i; im[i2] = b2i + s2r;
                    re[i3] = b2r + s2i; im[i3] = b2i - s2r;
                    for (int q = 1; q < 5; q++) {
                        idxq[q] += (long long)q * step;
                        if (idxq[q] >= RN) idxq[q] -= RN;
                    }
                }
            }
        }
        m = L;
    }
}

// Packed real-input DFT of length N: z[r] = x[2r] + i x[2r+1], length-M
// complex DFT, then unpack to X[k] and X[k+M] using the half-size symmetry.
static void dft_real_row(const double *x, double *out, const DftCtx *c,
                         int kind, double *re, double *im) {
    const int M = c->M;
    for (int r = 0; r < M; r++) {
        int pos = c->perm[r];
        re[pos] = x[2 * r];
        im[pos] = x[2 * r + 1];
    }
    dft_fft_row(re, im, M, c);
    for (int k = 0; k < M; k++) {
        int k2 = k ? M - k : 0;
        double zr = re[k], zi = im[k];
        double cr = re[k2], ci = -im[k2];
        double er = 0.5 * (zr + cr), ei = 0.5 * (zi + ci);
        double dr = zr - cr, di = zi - ci;
        // O = -0.5i * D
        double or_ = 0.5 * di, oi = -0.5 * dr;
        double wc = c->rc[k], ws = c->rs[k];
        double wor = or_ * wc - oi * ws;
        double woi = or_ * ws + oi * wc;
        double x0r = er + wor, x0i = ei + woi;
        double x1r = er - wor, x1i = ei - woi;
        out[k] = kind == 1 ? x0r : x0i;
        out[k + M] = kind == 1 ? x1r : x1i;
    }
}

typedef struct {
    const double *A;
    double *O;
    double *scratch;
    int M;
    const DftCtx *ctx;
    int kind;
} DftJob;

static void dft_worker(void *arg, int id) {
    const DftJob *j = arg;
    const DftCtx *c = j->ctx;
    const int N = c->N;
    if (id >= j->M) return;
    size_t stride = 2 * (size_t)c->M;
    double *re = j->scratch + (size_t)par_tid() * stride;
    double *im = re + c->M;
    const double *x = j->A + (size_t)id * N;
    double *out = j->O + (size_t)id * N;
    dft_real_row(x, out, c, j->kind, re, im);
}

static void dft_matmul_rows(const double *A, int M, double *O,
                            const DftCtx *c, int kind) {
    int nt = par_threads();
    double *scratch = malloc((size_t)nt * 2 * (size_t)c->M * sizeof *scratch);
    if (!scratch) return;
    DftJob j = { .A = A, .O = O, .scratch = scratch, .M = M,
                 .ctx = c, .kind = kind };
    par_run(M, dft_worker, &j);
    free(scratch);
}

// ---- fused iSTFT prep (15 nodes) ------------------------------------------
//
// Transpose -> Split -> Exp -> Clip -> Cos/Sin -> complex mirror + concat.
// The source is the f32 [1,F,2H] linear projection; its two halves become
// magnitude (exp/clip) and phase (cos/sin), and the mirrored real/imaginary
// buffers [1,2H-2,F] are written directly without intermediate tensors.

int ox_istft_prep_supported(OnnxExec *x, const OnnxNode *const *ns) {
    static const char *const ops[15] = {
        "Transpose", "Split", "Exp", "Clip", "Cos", "Sin", "Mul", "Mul",
        "Slice", "Slice", "Concat", "Slice", "Slice", "Neg", "Concat"
    };
    for (int i = 0; i < 15; i++) {
        if (!ns[i] || !ns[i]->op_type || strcmp(ns[i]->op_type, ops[i]))
            return 0;
        if (ns[i]->n_outputs < 1 || !ns[i]->outputs[0]) return 0;
    }
    const OnnxNode *tr = ns[0], *sp = ns[1], *ex = ns[2], *cl = ns[3];
    const OnnxNode *co = ns[4], *si = ns[5], *m0 = ns[6], *m1 = ns[7];
    const OnnxNode *s0 = ns[8], *f0 = ns[9], *c0 = ns[10];
    const OnnxNode *s1 = ns[11], *f1 = ns[12], *ng = ns[13], *c1 = ns[14];
    if (tr->n_inputs != 1 || !tr->inputs[0] || !tr->inputs[0][0] ||
        sp->n_inputs != 1 || !sp->inputs[0] || !sp->inputs[1] ||
        sp->n_outputs != 2 || !sp->outputs[0] || !sp->outputs[1] ||
        ex->n_inputs != 1 || !ex->inputs[0] ||
        cl->n_inputs < 2 || !cl->inputs[0] ||
        co->n_inputs != 1 || !co->inputs[0] ||
        si->n_inputs != 1 || !si->inputs[0] ||
        m0->n_inputs != 2 || !m0->inputs[0] || !m0->inputs[1] ||
        m1->n_inputs != 2 || !m1->inputs[0] || !m1->inputs[1] ||
        s0->n_inputs != 5 || f0->n_inputs != 5 || c0->n_inputs != 2 ||
        s1->n_inputs != 5 || f1->n_inputs != 5 || ng->n_inputs != 1 ||
        c1->n_inputs != 2)
        return 0;
    const OnnxAttr *pa = onnx_attr(tr, "perm");
    if (!pa || pa->n_ints != 3 || pa->ints[0] != 0 || pa->ints[1] != 2 ||
        pa->ints[2] != 1)
        return 0;
    int64_t axis = 0;
    if (!ox_attr_i(sp, "axis", &axis) || axis != 1) return 0;
    if (strcmp(sp->inputs[0], tr->outputs[0]) ||
        strcmp(ex->inputs[0], sp->outputs[0]) ||
        strcmp(cl->inputs[0], ex->outputs[0]) ||
        strcmp(co->inputs[0], sp->outputs[1]) ||
        strcmp(si->inputs[0], sp->outputs[1]) ||
        strcmp(m0->inputs[0], cl->outputs[0]) ||
        strcmp(m0->inputs[1], co->outputs[0]) ||
        strcmp(m1->inputs[0], cl->outputs[0]) ||
        strcmp(m1->inputs[1], si->outputs[0]))
        return 0;
    if (!s0->inputs[0] || strcmp(s0->inputs[0], m0->outputs[0]) ||
        !f0->inputs[0] || strcmp(f0->inputs[0], s0->outputs[0]) ||
        !c0->inputs[0] || strcmp(c0->inputs[0], m0->outputs[0]) ||
        !c0->inputs[1] || strcmp(c0->inputs[1], f0->outputs[0]) ||
        !s1->inputs[0] || strcmp(s1->inputs[0], m1->outputs[0]) ||
        !f1->inputs[0] || strcmp(f1->inputs[0], s1->outputs[0]) ||
        !ng->inputs[0] || strcmp(ng->inputs[0], f1->outputs[0]) ||
        !c1->inputs[0] || strcmp(c1->inputs[0], m1->outputs[0]) ||
        !c1->inputs[1] || strcmp(c1->inputs[1], ng->outputs[0]))
        return 0;
    if (!slice_forward1(x, s0) || !slice_reverse1(x, f0) ||
        !slice_forward1(x, s1) || !slice_reverse1(x, f1))
        return 0;
    int64_t ax0 = 0, ax1 = 0;
    ox_attr_i(c0, "axis", &ax0);
    ox_attr_i(c1, "axis", &ax1);
    if (ax0 != 1 || ax1 != 1) return 0;
    if (cl->inputs[1] && cl->inputs[1][0]) return 0; // no min clamp
    const char *himax = cl->n_inputs > 2 ? cl->inputs[2] : NULL;
    if (!himax || !himax[0]) return 0;
    Entry *ae = ox_map_find(x, tr->inputs[0]);
    Entry *he = ox_map_find(x, himax);
    if (!ae || !he || !ae->t || !he->t || !ae->t->data || !he->t->data)
        return 0;
    const OtTensor *a = ae->t, *ht = he->t;
    if (a->dtype != ONNX_FLOAT || a->ndim != 3 || a->dim[0] != 1)
        return 0;
    if (ht->dtype != ONNX_FLOAT || ht->nelem != 1) return 0;
    int64_t F = a->dim[1], K = a->dim[2];
    if (F <= 0 || K < 6 || K > 0x7fffffff || (K & 1)) return 0;
    return 1;
}

typedef struct {
    const float *a;
    float *oa, *ob;
    int F, K, H, out_rows, chunk;
    size_t ntotal;
    float himax;
} IstftPrepJob;

#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static inline void istft_prep_group(__m256 vx0, __m256 vx1, float himax,
                                    __m256 *out_re, __m256 *out_im) {
    const __m256 vhi = _mm256_set1_ps(himax);
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    const __m256 hi87 = _mm256_set1_ps(87.0f);
    const __m256 lim = _mm256_set1_ps(100000.0f);
    __m256 ve;
    __m256 av0 = _mm256_andnot_ps(signmask, vx0);
    int mask0 = _mm256_movemask_ps(_mm256_cmp_ps(av0, hi87, _CMP_GE_OQ)) |
                _mm256_movemask_ps(_mm256_cmp_ps(vx0, vx0, _CMP_NEQ_UQ));
    if (!mask0) {
        ve = un_exp_ps_avx(vx0);
    } else {
        float x0[8], e[8];
        _mm256_storeu_ps(x0, vx0);
        for (int q = 0; q < 8; q++) e[q] = expf(x0[q]);
        ve = _mm256_loadu_ps(e);
    }
    __m256 gt = _mm256_cmp_ps(ve, vhi, _CMP_GT_OQ);
    ve = _mm256_blendv_ps(ve, vhi, gt);
    __m256 vco, vsi;
    __m256 av1 = _mm256_andnot_ps(signmask, vx1);
    int mask1 = _mm256_movemask_ps(_mm256_cmp_ps(av1, lim, _CMP_GT_OQ)) |
                _mm256_movemask_ps(_mm256_cmp_ps(vx1, vx1, _CMP_NEQ_UQ));
    if (!mask1) {
        un_sincos2_ps_avx(vx1, &vco, &vsi);
    } else {
        float x1[8], c[8], sn[8];
        _mm256_storeu_ps(x1, vx1);
        for (int q = 0; q < 8; q++) {
            c[q] = cosf(x1[q]);
            sn[q] = sinf(x1[q]);
        }
        vco = _mm256_loadu_ps(c);
        vsi = _mm256_loadu_ps(sn);
    }
    *out_re = _mm256_mul_ps(ve, vco);
    *out_im = _mm256_mul_ps(ve, vsi);
}

__attribute__((target("avx")))
static inline void istft_prep_store8(float *oa, float *ob,
                                     int F, int H, int out_rows,
                                     size_t idx, __m256 vr, __m256 vi) {
    float re[8], im[8];
    _mm256_storeu_ps(re, vr);
    _mm256_storeu_ps(im, vi);
    int r = (int)(idx / (size_t)F);
    int f = (int)(idx % (size_t)F);
    for (int q = 0; q < 8; q++) {
        while (f >= F) { f -= F; r++; }
        size_t pos = (size_t)r * F + (size_t)f;
        oa[pos] = re[q];
        ob[pos] = im[q];
        if (r >= 1 && r <= H - 2) {
            size_t mpos = (size_t)(out_rows - r) * F + (size_t)f;
            oa[mpos] = re[q];
            ob[mpos] = -im[q];
        }
        f++;
    }
}

__attribute__((target("avx")))
static inline void istft_prep_gather8(const IstftPrepJob *j, int r, int f,
                                      float *x0, float *x1) {
    const int F = j->F, K = j->K, H = j->H;
    int rr = r, ff = f;
    for (int q = 0; q < 8; q++) {
        while (ff >= F) { ff -= F; rr++; }
        const float *row = j->a + (size_t)ff * K;
        x0[q] = row[rr];
        x1[q] = row[H + rr];
        ff++;
    }
}

__attribute__((target("avx")))
static inline void istft_prep_group2(__m256 vx0a, __m256 vx1a,
                                     __m256 vx0b, __m256 vx1b,
                                     float himax,
                                     __m256 *rea, __m256 *ima,
                                     __m256 *reb, __m256 *imb) {
    const __m256 vhi = _mm256_set1_ps(himax);
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    const __m256 hi87 = _mm256_set1_ps(87.0f);
    const __m256 lim = _mm256_set1_ps(100000.0f);
    int m0a = _mm256_movemask_ps(_mm256_cmp_ps(
                  _mm256_andnot_ps(signmask, vx0a), hi87, _CMP_GE_OQ)) |
              _mm256_movemask_ps(_mm256_cmp_ps(vx0a, vx0a, _CMP_NEQ_UQ));
    int m0b = _mm256_movemask_ps(_mm256_cmp_ps(
                  _mm256_andnot_ps(signmask, vx0b), hi87, _CMP_GE_OQ)) |
              _mm256_movemask_ps(_mm256_cmp_ps(vx0b, vx0b, _CMP_NEQ_UQ));
    __m256 vea, veb;
    if (!(m0a | m0b)) {
        vea = un_exp_ps_avx(vx0a);
        veb = un_exp_ps_avx(vx0b);
    } else {
        if (!m0a) {
            vea = un_exp_ps_avx(vx0a);
        } else {
            float x[8], e[8];
            _mm256_storeu_ps(x, vx0a);
            for (int q = 0; q < 8; q++) e[q] = expf(x[q]);
            vea = _mm256_loadu_ps(e);
        }
        if (!m0b) {
            veb = un_exp_ps_avx(vx0b);
        } else {
            float x[8], e[8];
            _mm256_storeu_ps(x, vx0b);
            for (int q = 0; q < 8; q++) e[q] = expf(x[q]);
            veb = _mm256_loadu_ps(e);
        }
    }
    vea = _mm256_blendv_ps(vea, vhi,
                           _mm256_cmp_ps(vea, vhi, _CMP_GT_OQ));
    veb = _mm256_blendv_ps(veb, vhi,
                           _mm256_cmp_ps(veb, vhi, _CMP_GT_OQ));
    int m1a = _mm256_movemask_ps(_mm256_cmp_ps(
                  _mm256_andnot_ps(signmask, vx1a), lim, _CMP_GT_OQ)) |
              _mm256_movemask_ps(_mm256_cmp_ps(vx1a, vx1a, _CMP_NEQ_UQ));
    int m1b = _mm256_movemask_ps(_mm256_cmp_ps(
                  _mm256_andnot_ps(signmask, vx1b), lim, _CMP_GT_OQ)) |
              _mm256_movemask_ps(_mm256_cmp_ps(vx1b, vx1b, _CMP_NEQ_UQ));
    __m256 vcoa, vsia, vcob, vsib;
    if (!(m1a | m1b)) {
        un_sincos2_ps_avx(vx1a, &vcoa, &vsia);
        un_sincos2_ps_avx(vx1b, &vcob, &vsib);
    } else {
        if (!m1a) {
            un_sincos2_ps_avx(vx1a, &vcoa, &vsia);
        } else {
            float x[8], c[8], sn[8];
            _mm256_storeu_ps(x, vx1a);
            for (int q = 0; q < 8; q++) {
                c[q] = cosf(x[q]);
                sn[q] = sinf(x[q]);
            }
            vcoa = _mm256_loadu_ps(c);
            vsia = _mm256_loadu_ps(sn);
        }
        if (!m1b) {
            un_sincos2_ps_avx(vx1b, &vcob, &vsib);
        } else {
            float x[8], c[8], sn[8];
            _mm256_storeu_ps(x, vx1b);
            for (int q = 0; q < 8; q++) {
                c[q] = cosf(x[q]);
                sn[q] = sinf(x[q]);
            }
            vcob = _mm256_loadu_ps(c);
            vsib = _mm256_loadu_ps(sn);
        }
    }
    *rea = _mm256_mul_ps(vea, vcoa);
    *ima = _mm256_mul_ps(vea, vsia);
    *reb = _mm256_mul_ps(veb, vcob);
    *imb = _mm256_mul_ps(veb, vsib);
}

__attribute__((target("avx")))
static inline void istft_prep_store_chunk(const IstftPrepJob *j, int r,
                                          int f, size_t idx,
                                          __m256 vr, __m256 vi) {
    const int F = j->F, H = j->H, out_rows = j->out_rows;
    if (f + 8 <= F) {
        size_t pos = (size_t)r * F + (size_t)f;
        _mm256_storeu_ps(j->oa + pos, vr);
        _mm256_storeu_ps(j->ob + pos, vi);
        if (r >= 1 && r <= H - 2) {
            size_t mpos = (size_t)(out_rows - r) * F + (size_t)f;
            _mm256_storeu_ps(j->oa + mpos, vr);
            _mm256_storeu_ps(j->ob + mpos,
                             _mm256_xor_ps(vi, _mm256_set1_ps(-0.0f)));
        }
    } else {
        istft_prep_store8(j->oa, j->ob, F, H, out_rows, idx, vr, vi);
    }
}

__attribute__((target("avx")))
static inline void istft_prep_chunk_avx(const IstftPrepJob *j,
                                        int r, int f, size_t idx) {
    float x0[8], x1[8];
    istft_prep_gather8(j, r, f, x0, x1);
    __m256 vr, vi;
    istft_prep_group(_mm256_loadu_ps(x0), _mm256_loadu_ps(x1), j->himax,
                     &vr, &vi);
    istft_prep_store_chunk(j, r, f, idx, vr, vi);
}

__attribute__((target("avx")))
static inline void istft_prep_chunk2_avx(const IstftPrepJob *j,
                                         int r, int f, size_t idx) {
    const int F = j->F;
    int r2 = r, f2 = f + 8;
    while (f2 >= F) { f2 -= F; r2++; }
    float x0a[8], x1a[8], x0b[8], x1b[8];
    istft_prep_gather8(j, r, f, x0a, x1a);
    istft_prep_gather8(j, r2, f2, x0b, x1b);
    __m256 rea, ima, reb, imb;
    istft_prep_group2(_mm256_loadu_ps(x0a), _mm256_loadu_ps(x1a),
                      _mm256_loadu_ps(x0b), _mm256_loadu_ps(x1b),
                      j->himax, &rea, &ima, &reb, &imb);
    istft_prep_store_chunk(j, r, f, idx, rea, ima);
    istft_prep_store_chunk(j, r2, f2, idx + 8, reb, imb);
}
#endif

static void istft_prep_worker(void *arg, int task) {
    const IstftPrepJob *j = arg;
    const int F = j->F, K = j->K, H = j->H, out_rows = j->out_rows;
    size_t lo = (size_t)task * (size_t)j->chunk;
    size_t hi = lo + (size_t)j->chunk;
    if (hi > j->ntotal) hi = j->ntotal;
#ifdef KLLM_HAVE_AVX_KERNELS
    if (qf_isa_at_least(QF_ISA_AVX)) {
        int r = (int)(lo / (size_t)F);
        int f = (int)(lo % (size_t)F);
        size_t idx = lo;
        for (; idx + 16 <= hi; idx += 16) {
            istft_prep_chunk2_avx(j, r, f, idx);
            f += 16;
            while (f >= F) { f -= F; r++; }
        }
        for (; idx + 8 <= hi; idx += 8) {
            istft_prep_chunk_avx(j, r, f, idx);
            f += 8;
            while (f >= F) { f -= F; r++; }
        }
        if (idx + 4 <= hi) {
            float x0[4], x1[4];
            int rr = r, ff = f;
            for (int q = 0; q < 4; q++) {
                while (ff >= F) { ff -= F; rr++; }
                const float *row = j->a + (size_t)ff * K;
                x0[q] = row[rr];
                x1[q] = row[H + rr];
                ff++;
            }
            __m128 vx0 = _mm_loadu_ps(x0), vx1 = _mm_loadu_ps(x1);
            const __m128 hi87 = _mm_set1_ps(87.0f);
            const __m128 lim = _mm_set1_ps(100000.0f);
            __m128 av0 = _mm_andnot_ps(_mm_set1_ps(-0.0f), vx0);
            int m0 = _mm_movemask_ps(_mm_cmpge_ps(av0, hi87)) |
                     _mm_movemask_ps(_mm_cmpneq_ps(vx0, vx0));
            __m128 ve = m0 ? _mm_loadu_ps((const float[4]){ expf(x0[0]),
                expf(x0[1]), expf(x0[2]), expf(x0[3]) }) : un_exp_ps(vx0);
            __m128 vhi = _mm_set1_ps(j->himax);
            ve = _mm_blendv_ps(ve, vhi, _mm_cmpgt_ps(ve, vhi));
            __m128 av1 = _mm_andnot_ps(_mm_set1_ps(-0.0f), vx1);
            int m1 = _mm_movemask_ps(_mm_cmpgt_ps(av1, lim)) |
                     _mm_movemask_ps(_mm_cmpneq_ps(vx1, vx1));
            __m128 vco, vsi;
            float c[4], sn[4];
            if (!m1) {
                vco = un_sincos_ps(vx1, 1);
                vsi = un_sincos_ps(vx1, 0);
            } else {
                for (int q = 0; q < 4; q++) {
                    c[q] = cosf(x1[q]);
                    sn[q] = sinf(x1[q]);
                }
                vco = _mm_loadu_ps(c);
                vsi = _mm_loadu_ps(sn);
            }
            float re[4], im[4];
            _mm_storeu_ps(re, _mm_mul_ps(ve, vco));
            _mm_storeu_ps(im, _mm_mul_ps(ve, vsi));
            rr = r; ff = f;
            for (int q = 0; q < 4; q++) {
                while (ff >= F) { ff -= F; rr++; }
                size_t pos = (size_t)rr * F + (size_t)ff;
                j->oa[pos] = re[q];
                j->ob[pos] = im[q];
                if (rr >= 1 && rr <= H - 2) {
                    size_t mpos = (size_t)(out_rows - rr) * F + (size_t)ff;
                    j->oa[mpos] = re[q];
                    j->ob[mpos] = -im[q];
                }
                ff++;
            }
            f += 4;
            while (f >= F) { f -= F; r++; }
            idx += 4;
        }
        for (; idx < hi; idx++) {
            const float *row = j->a + (size_t)f * K;
            float ev = expf(row[r]);
            if (ev > j->himax) ev = j->himax;
            float re = ev * cosf(row[H + r]);
            float im = ev * sinf(row[H + r]);
            size_t pos = (size_t)r * F + (size_t)f;
            j->oa[pos] = re;
            j->ob[pos] = im;
            if (r >= 1 && r <= H - 2) {
                size_t mpos = (size_t)(out_rows - r) * F + (size_t)f;
                j->oa[mpos] = re;
                j->ob[mpos] = -im;
            }
            f++;
            if (f >= F) { f -= F; r++; }
        }
        return;
    }
#endif
    for (size_t i = lo; i < hi; i++) {
        int r = (int)(i / (size_t)F);
        int f = (int)(i % (size_t)F);
        const float *row = j->a + (size_t)f * K;
        float vc = expf(row[r]);
        if (vc > j->himax) vc = j->himax;
        float vr = vc * cosf(row[H + r]);
        float vi = vc * sinf(row[H + r]);
        j->oa[(size_t)r * F + f] = vr;
        j->ob[(size_t)r * F + f] = vi;
        if (r >= 1 && r <= H - 2) {
            j->oa[(size_t)(out_rows - r) * F + f] = vr;
            j->ob[(size_t)(out_rows - r) * F + f] = -vi;
        }
    }
}

int ox_exec_istft_prep(OnnxExec *x, const OnnxNode *const *ns,
                       char *err, size_t cap) {
    const OnnxNode *tr = ns[0], *cl = ns[3], *c0 = ns[10], *c1 = ns[14];
    const OtTensor *a = ox_map_find(x, tr->inputs[0])->t;
    const OtTensor *ht = ox_map_find(x, cl->inputs[2])->t;
    int64_t F = a->dim[1], K = a->dim[2];
    int H = (int)(K / 2);
    int out_rows = 2 * H - 2;
    int64_t od[3] = { 1, out_rows, F };
    OtTensor *oa = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    OtTensor *ob = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    if (!oa || !ob) {
        if (oa) ox_ot_release(oa);
        if (ob) ox_ot_release(ob);
        return ox_fail(err, cap, "out of memory");
    }
    size_t ntotal = (size_t)H * (size_t)F;
    int nt = par_threads();
    if (nt < 1) nt = 1;
    size_t chunk = (ntotal + (size_t)nt - 1) / (size_t)nt;
    int tasks = (int)((ntotal + chunk - 1) / chunk);
    if (tasks < 1) tasks = 1;
    IstftPrepJob j = { .a = (const float *)a->data,
                       .oa = (float *)oa->data, .ob = (float *)ob->data,
                       .F = (int)F, .K = (int)K, .H = H,
                       .out_rows = out_rows,
                       .chunk = (int)chunk, .ntotal = ntotal,
                       .himax = fp(ht)[0] };
    par_run(tasks, istft_prep_worker, &j);
    if (ox_map_put(x, c0->outputs[0], oa)) {
        ox_ot_release(oa);
        ox_ot_release(ob);
        return ox_fail(err, cap, "out of memory");
    }
    if (ox_map_put(x, c1->outputs[0], ob)) {
        ox_map_remove(x, c0->outputs[0]);
        ox_ot_release(oa);
        ox_ot_release(ob);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- fused iSTFT DFT tail (10 nodes) --------------------------------------
//
// Transpose(f32)->Cast(f64)->MatMul(DFT cos/sin)->Sub->Div->Transpose->Cast
// is evaluated directly from the f32 [1,N,F] layouts, four frames at a time
// in AVX double lanes. Each frame keeps the scalar FFT's operation order, so
// the final waveform stays bit-identical.

#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static inline void dft_cmul4(__m256d ar, __m256d ai, double br, double bi,
                             __m256d *cr, __m256d *ci) {
    __m256d vbr = _mm256_set1_pd(br), vbi = _mm256_set1_pd(bi);
    *cr = _mm256_sub_pd(_mm256_mul_pd(ar, vbr), _mm256_mul_pd(ai, vbi));
    *ci = _mm256_add_pd(_mm256_mul_pd(ar, vbi), _mm256_mul_pd(ai, vbr));
}

__attribute__((target("avx")))
static void dft_fft_row4(double *re, double *im, int len, const DftCtx *c) {
    const int RN = c->N;
    int m = 1;
    for (int si = c->nf - 1; si >= 0; si--) {
        const int p = c->rad[si];
        const int L = p * m;
        const int step = RN / L;
        const int pstep = RN / p;
        if (p == 2) {
            for (int base = 0; base < len; base += L) {
                long long idx1 = 0;
                for (int j = 0; j < m; j++) {
                    int i0 = base + j, i1 = i0 + m;
                    __m256d a1r = _mm256_loadu_pd(re + (size_t)i1 * 4);
                    __m256d a1i = _mm256_loadu_pd(im + (size_t)i1 * 4);
                    __m256d tr, ti;
                    dft_cmul4(a1r, a1i, c->rc[idx1], c->rs[idx1], &tr, &ti);
                    __m256d a0r = _mm256_loadu_pd(re + (size_t)i0 * 4);
                    __m256d a0i = _mm256_loadu_pd(im + (size_t)i0 * 4);
                    _mm256_storeu_pd(re + (size_t)i0 * 4, _mm256_add_pd(a0r, tr));
                    _mm256_storeu_pd(im + (size_t)i0 * 4, _mm256_add_pd(a0i, ti));
                    _mm256_storeu_pd(re + (size_t)i1 * 4, _mm256_sub_pd(a0r, tr));
                    _mm256_storeu_pd(im + (size_t)i1 * 4, _mm256_sub_pd(a0i, ti));
                    idx1 += step;
                    if (idx1 >= RN) idx1 -= RN;
                }
            }
        } else if (p == 3) {
            double w3c = c->rc[pstep], w3s = c->rs[pstep];
            double w3c2 = c->rc[2 * pstep], w3s2 = c->rs[2 * pstep];
            for (int base = 0; base < len; base += L) {
                long long idx1 = 0, idx2 = 0;
                for (int j = 0; j < m; j++) {
                    int i0 = base + j, i1 = i0 + m, i2 = i1 + m;
                    __m256d t1r, t1i, t2r, t2i, u1r, u1i, u2r, u2i;
                    dft_cmul4(_mm256_loadu_pd(re + (size_t)i1 * 4),
                              _mm256_loadu_pd(im + (size_t)i1 * 4),
                              c->rc[idx1], c->rs[idx1], &t1r, &t1i);
                    dft_cmul4(_mm256_loadu_pd(re + (size_t)i2 * 4),
                              _mm256_loadu_pd(im + (size_t)i2 * 4),
                              c->rc[idx2], c->rs[idx2], &t2r, &t2i);
                    __m256d a0r = _mm256_loadu_pd(re + (size_t)i0 * 4);
                    __m256d a0i = _mm256_loadu_pd(im + (size_t)i0 * 4);
                    _mm256_storeu_pd(re + (size_t)i0 * 4,
                        _mm256_add_pd(_mm256_add_pd(a0r, t1r), t2r));
                    _mm256_storeu_pd(im + (size_t)i0 * 4,
                        _mm256_add_pd(_mm256_add_pd(a0i, t1i), t2i));
                    dft_cmul4(t1r, t1i, w3c, w3s, &u1r, &u1i);
                    dft_cmul4(t2r, t2i, w3c2, w3s2, &u2r, &u2i);
                    _mm256_storeu_pd(re + (size_t)i1 * 4,
                        _mm256_add_pd(_mm256_add_pd(a0r, u1r), u2r));
                    _mm256_storeu_pd(im + (size_t)i1 * 4,
                        _mm256_add_pd(_mm256_add_pd(a0i, u1i), u2i));
                    dft_cmul4(t1r, t1i, w3c2, w3s2, &u1r, &u1i);
                    dft_cmul4(t2r, t2i, w3c, w3s, &u2r, &u2i);
                    _mm256_storeu_pd(re + (size_t)i2 * 4,
                        _mm256_add_pd(_mm256_add_pd(a0r, u1r), u2r));
                    _mm256_storeu_pd(im + (size_t)i2 * 4,
                        _mm256_add_pd(_mm256_add_pd(a0i, u1i), u2i));
                    idx1 += step; if (idx1 >= RN) idx1 -= RN;
                    idx2 += 2LL * step; if (idx2 >= RN) idx2 -= RN;
                }
            }
        } else if (p == 5) {
            const double c72 = 0.30901699437494745, s72 = 0.9510565162951535;
            const double c144 = -0.8090169943749473, s144 = 0.5877852522924732;
            for (int base = 0; base < len; base += L) {
                long long idxq[5] = { 0, 0, 0, 0, 0 };
                for (int j = 0; j < m; j++) {
                    __m256d tr[5], ti2[5];
                    for (int q = 0; q < 5; q++) {
                        int idx = base + j + q * m;
                        if (q == 0) {
                            tr[0] = _mm256_loadu_pd(re + (size_t)idx * 4);
                            ti2[0] = _mm256_loadu_pd(im + (size_t)idx * 4);
                        } else {
                            dft_cmul4(_mm256_loadu_pd(re + (size_t)idx * 4),
                                      _mm256_loadu_pd(im + (size_t)idx * 4),
                                      c->rc[idxq[q]], c->rs[idxq[q]],
                                      &tr[q], &ti2[q]);
                        }
                    }
                    __m256d a1r = _mm256_add_pd(tr[1], tr[4]);
                    __m256d a1i = _mm256_add_pd(ti2[1], ti2[4]);
                    __m256d a2r = _mm256_add_pd(tr[2], tr[3]);
                    __m256d a2i = _mm256_add_pd(ti2[2], ti2[3]);
                    __m256d a3r = _mm256_sub_pd(tr[1], tr[4]);
                    __m256d a3i = _mm256_sub_pd(ti2[1], ti2[4]);
                    __m256d a4r = _mm256_sub_pd(tr[2], tr[3]);
                    __m256d a4i = _mm256_sub_pd(ti2[2], ti2[3]);
                    __m256d vc72 = _mm256_set1_pd(c72);
                    __m256d vc144 = _mm256_set1_pd(c144);
                    __m256d vs72 = _mm256_set1_pd(s72);
                    __m256d vs144 = _mm256_set1_pd(s144);
                    __m256d b1r = _mm256_add_pd(_mm256_add_pd(tr[0],
                        _mm256_mul_pd(vc72, a1r)), _mm256_mul_pd(vc144, a2r));
                    __m256d b1i = _mm256_add_pd(_mm256_add_pd(ti2[0],
                        _mm256_mul_pd(vc72, a1i)), _mm256_mul_pd(vc144, a2i));
                    __m256d b2r = _mm256_add_pd(_mm256_add_pd(tr[0],
                        _mm256_mul_pd(vc144, a1r)), _mm256_mul_pd(vc72, a2r));
                    __m256d b2i = _mm256_add_pd(_mm256_add_pd(ti2[0],
                        _mm256_mul_pd(vc144, a1i)), _mm256_mul_pd(vc72, a2i));
                    __m256d s1r = _mm256_add_pd(_mm256_mul_pd(vs72, a3r),
                                                _mm256_mul_pd(vs144, a4r));
                    __m256d s1i = _mm256_add_pd(_mm256_mul_pd(vs72, a3i),
                                                _mm256_mul_pd(vs144, a4i));
                    __m256d s2r = _mm256_sub_pd(_mm256_mul_pd(vs144, a3r),
                                                _mm256_mul_pd(vs72, a4r));
                    __m256d s2i = _mm256_sub_pd(_mm256_mul_pd(vs144, a3i),
                                                _mm256_mul_pd(vs72, a4i));
                    int i0 = base + j, i1 = i0 + m, i2 = i1 + m;
                    int i3 = i2 + m, i4 = i3 + m;
                    _mm256_storeu_pd(re + (size_t)i0 * 4,
                        _mm256_add_pd(_mm256_add_pd(tr[0], a1r), a2r));
                    _mm256_storeu_pd(im + (size_t)i0 * 4,
                        _mm256_add_pd(_mm256_add_pd(ti2[0], a1i), a2i));
                    _mm256_storeu_pd(re + (size_t)i1 * 4, _mm256_sub_pd(b1r, s1i));
                    _mm256_storeu_pd(im + (size_t)i1 * 4, _mm256_add_pd(b1i, s1r));
                    _mm256_storeu_pd(re + (size_t)i4 * 4, _mm256_add_pd(b1r, s1i));
                    _mm256_storeu_pd(im + (size_t)i4 * 4, _mm256_sub_pd(b1i, s1r));
                    _mm256_storeu_pd(re + (size_t)i2 * 4, _mm256_sub_pd(b2r, s2i));
                    _mm256_storeu_pd(im + (size_t)i2 * 4, _mm256_add_pd(b2i, s2r));
                    _mm256_storeu_pd(re + (size_t)i3 * 4, _mm256_add_pd(b2r, s2i));
                    _mm256_storeu_pd(im + (size_t)i3 * 4, _mm256_sub_pd(b2i, s2r));
                    for (int q = 1; q < 5; q++) {
                        idxq[q] += (long long)q * step;
                        if (idxq[q] >= RN) idxq[q] -= RN;
                    }
                }
            }
        }
        m = L;
    }
}

__attribute__((target("avx")))
static void dft_fft_unpack4(double *re, double *im, double *out, int M,
                            const DftCtx *c, int kind) {
    dft_fft_row4(re, im, M, c);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d nhalf = _mm256_set1_pd(-0.5);
    const __m256d sign = _mm256_set1_pd(-0.0);
    for (int k = 0; k < M; k++) {
        int k2 = k ? M - k : 0;
        __m256d zr = _mm256_loadu_pd(re + (size_t)k * 4);
        __m256d zi = _mm256_loadu_pd(im + (size_t)k * 4);
        __m256d cr = _mm256_loadu_pd(re + (size_t)k2 * 4);
        __m256d ci = _mm256_xor_pd(_mm256_loadu_pd(im + (size_t)k2 * 4), sign);
        __m256d er = _mm256_mul_pd(half, _mm256_add_pd(zr, cr));
        __m256d ei = _mm256_mul_pd(half, _mm256_add_pd(zi, ci));
        __m256d dr = _mm256_sub_pd(zr, cr);
        __m256d di = _mm256_sub_pd(zi, ci);
        __m256d or_ = _mm256_mul_pd(half, di);
        __m256d oi = _mm256_mul_pd(nhalf, dr);
        __m256d wc = _mm256_set1_pd(c->rc[k]);
        __m256d ws = _mm256_set1_pd(c->rs[k]);
        __m256d wor = _mm256_sub_pd(_mm256_mul_pd(or_, wc),
                                    _mm256_mul_pd(oi, ws));
        __m256d woi = _mm256_add_pd(_mm256_mul_pd(or_, ws),
                                    _mm256_mul_pd(oi, wc));
        __m256d x0r = _mm256_add_pd(er, wor);
        __m256d x0i = _mm256_add_pd(ei, woi);
        __m256d x1r = _mm256_sub_pd(er, wor);
        __m256d x1i = _mm256_sub_pd(ei, woi);
        _mm256_storeu_pd(out + (size_t)k * 4, kind == 1 ? x0r : x0i);
        _mm256_storeu_pd(out + (size_t)(k + M) * 4, kind == 1 ? x1r : x1i);
    }
}

__attribute__((target("avx")))
static void dft_real_row4(const float *src, int F, int f0, double *out,
                          const DftCtx *c, int kind, double *re, double *im) {
    const int M = c->M;
    for (int r = 0; r < M; r++) {
        int pos = c->perm[r];
        __m128 v0 = _mm_loadu_ps(src + (size_t)(2 * r) * F + f0);
        __m128 v1 = _mm_loadu_ps(src + (size_t)(2 * r + 1) * F + f0);
        _mm256_storeu_pd(re + (size_t)pos * 4, _mm256_cvtps_pd(v0));
        _mm256_storeu_pd(im + (size_t)pos * 4, _mm256_cvtps_pd(v1));
    }
    dft_fft_unpack4(re, im, out, M, c, kind);
}

__attribute__((target("avx")))
static void istft_dft_combine4(const double *cos4, const double *sin4,
                               float *out, int F, int f0, int N, double div,
                               const float *win) {
    const __m256d vdiv = _mm256_set1_pd(div);
    for (int k = 0; k < N; k++) {
        __m256d cv = _mm256_loadu_pd(cos4 + (size_t)k * 4);
        __m256d sv = _mm256_loadu_pd(sin4 + (size_t)k * 4);
        __m256d rv = _mm256_div_pd(_mm256_sub_pd(cv, sv), vdiv);
        __m128 fv = _mm256_cvtpd_ps(rv);
        if (win)
            fv = _mm_mul_ps(fv, _mm_set1_ps(win[k]));
        _mm_storeu_ps(out + (size_t)k * F + f0, fv);
    }
}
#endif

static void istft_dft_scalar_frame(const float *a, const float *b, int F,
                                   int f, int N, const DftCtx *c, double div,
                                   const float *win, float *dst, double *x,
                                   double *cosout, double *sinout, double *re,
                                   double *im) {
    for (int k = 0; k < N; k++) x[k] = (double)a[(size_t)k * F + f];
    dft_real_row(x, cosout, c, 1, re, im);
    for (int k = 0; k < N; k++) x[k] = (double)b[(size_t)k * F + f];
    dft_real_row(x, sinout, c, 2, re, im);
    for (int k = 0; k < N; k++) {
        float v = (float)((cosout[k] - sinout[k]) / div);
        if (win) v *= win[k];
        dst[(size_t)k * F + f] = v;
    }
}

typedef struct {
    const float *a, *b, *win;
    float *out;
    double *scratch;
    size_t stride;
    int F, N, M, full_groups, tasks;
    double div;
    const DftCtx *ctx;
} IstftDftJob;

static void istft_dft_worker(void *arg, int task) {
    const IstftDftJob *j = arg;
    double *s = j->scratch + (size_t)par_tid() * j->stride;
    const int M = j->M, N = j->N;
#ifdef KLLM_HAVE_AVX_KERNELS
    double *re4 = s, *im4 = re4 + (size_t)M * 4;
    double *cos4 = im4 + (size_t)M * 4;
    double *sin4 = cos4 + (size_t)N * 4;
    double *x = sin4 + (size_t)N * 4;
#else
    double *x = s;
#endif
    double *cos1 = x + N;
    double *sin1 = cos1 + N;
    double *re1 = sin1 + N;
    double *im1 = re1 + M;
    if (task < j->full_groups) {
#ifdef KLLM_HAVE_AVX_KERNELS
        if (qf_isa_at_least(QF_ISA_AVX)) {
            int f0 = task * 4;
            dft_real_row4(j->a, j->F, f0, cos4, j->ctx, 1, re4, im4);
            dft_real_row4(j->b, j->F, f0, sin4, j->ctx, 2, re4, im4);
            istft_dft_combine4(cos4, sin4, j->out, j->F, f0, N, j->div,
                               j->win);
            return;
        }
#endif
        for (int q = 0; q < 4; q++)
            istft_dft_scalar_frame(j->a, j->b, j->F, task * 4 + q, N,
                                   j->ctx, j->div, j->win, j->out, x, cos1,
                                   sin1, re1, im1);
    } else {
        int f = j->full_groups * 4 + (task - j->full_groups);
        istft_dft_scalar_frame(j->a, j->b, j->F, f, N, j->ctx, j->div,
                               j->win, j->out, x, cos1, sin1, re1, im1);
    }
}

static int istft_dft_nodes_ok(OnnxExec *x, const OnnxNode *const *ns,
                              int64_t N) {
    static const char *const ops[11] = {
        "Transpose", "Cast", "Transpose", "Cast", "MatMul",
        "MatMul", "Sub", "Div", "Transpose", "Cast", "Mul"
    };
    for (int i = 0; i < 11; i++) {
        if (!ns[i] || !ns[i]->op_type || strcmp(ns[i]->op_type, ops[i]))
            return 0;
        if (ns[i]->n_outputs < 1 || !ns[i]->outputs[0]) return 0;
    }
    const OnnxNode *t0 = ns[0], *c0 = ns[1], *t1 = ns[2], *c1 = ns[3];
    const OnnxNode *m0 = ns[4], *m1 = ns[5], *sub = ns[6], *div = ns[7];
    const OnnxNode *t2 = ns[8], *c2 = ns[9], *mul = ns[10];
    if (t0->n_inputs != 1 || c0->n_inputs != 1 || t1->n_inputs != 1 ||
        c1->n_inputs != 1 || m0->n_inputs != 2 || m1->n_inputs != 2 ||
        sub->n_inputs != 2 || div->n_inputs != 2 || t2->n_inputs != 1 ||
        c2->n_inputs != 1 || mul->n_inputs != 2)
        return 0;
    if (!t0->inputs[0] || !t0->inputs[0][0] || !t1->inputs[0] ||
        !t1->inputs[0][0] || !m0->inputs[1] || !m1->inputs[1] ||
        !div->inputs[1] || !mul->inputs[0] || !mul->inputs[1] ||
        !mul->inputs[1][0])
        return 0;
    if (!c0->inputs[0] || strcmp(c0->inputs[0], t0->outputs[0]) ||
        !m0->inputs[0] || strcmp(m0->inputs[0], c0->outputs[0]) ||
        !c1->inputs[0] || strcmp(c1->inputs[0], t1->outputs[0]) ||
        !m1->inputs[0] || strcmp(m1->inputs[0], c1->outputs[0]) ||
        !sub->inputs[0] || strcmp(sub->inputs[0], m0->outputs[0]) ||
        !sub->inputs[1] || strcmp(sub->inputs[1], m1->outputs[0]) ||
        !div->inputs[0] || strcmp(div->inputs[0], sub->outputs[0]) ||
        !t2->inputs[0] || strcmp(t2->inputs[0], div->outputs[0]) ||
        !c2->inputs[0] || strcmp(c2->inputs[0], t2->outputs[0]) ||
        !mul->inputs[1] || strcmp(mul->inputs[0], c2->outputs[0]))
        return 0;
    const OnnxNode *trs[3] = { t0, t1, t2 };
    for (int q = 0; q < 3; q++) {
        const OnnxAttr *pa = onnx_attr(trs[q], "perm");
        if (!pa || pa->n_ints != 3 || pa->ints[0] != 0 ||
            pa->ints[1] != 2 || pa->ints[2] != 1)
            return 0;
    }
    int64_t to0 = 0, to1 = 0, to2 = 0;
    if (!ox_attr_i(c0, "to", &to0) || to0 != ONNX_DOUBLE) return 0;
    if (!ox_attr_i(c1, "to", &to1) || to1 != ONNX_DOUBLE) return 0;
    if (!ox_attr_i(c2, "to", &to2) || to2 != ONNX_FLOAT) return 0;
    Entry *ce = ox_map_find(x, m0->inputs[1]);
    Entry *se = ox_map_find(x, m1->inputs[1]);
    Entry *de = ox_map_find(x, div->inputs[1]);
    Entry *we = ox_map_find(x, mul->inputs[1]);
    if (!ce || !se || !de || !we || !ce->t || !se->t || !de->t || !we->t ||
        !ce->t->data || !se->t->data || !de->t->data || !we->t->data)
        return 0;
    const OtTensor *cm = ce->t, *sm = se->t;
    const OtTensor *dt = de->t, *wt = we->t;
    if (cm->dtype != ONNX_DOUBLE || sm->dtype != ONNX_DOUBLE ||
        cm->ndim != 2 || sm->ndim != 2 || cm->dim[0] != N ||
        cm->dim[1] != N || sm->dim[0] != N || sm->dim[1] != N)
        return 0;
    if (dt->dtype != ONNX_DOUBLE || dt->nelem != 1) return 0;
    if (wt->dtype != ONNX_FLOAT || wt->ndim != 3 || wt->dim[0] != 1 ||
        wt->dim[1] != N || wt->dim[2] != 1)
        return 0;
    DftCtx c1c, c2c;
    memset(&c1c, 0, sizeof c1c);
    memset(&c2c, 0, sizeof c2c);
    c1c.N = (int)N; c2c.N = (int)N;
    if (dft_ctx_init(&c1c, (const double *)cm->data, (int)N) != 1) return 0;
    if (dft_ctx_init(&c2c, (const double *)sm->data, (int)N) != 2) return 0;
    return 1;
}

int ox_istft_dft_supported(OnnxExec *x, const OnnxNode *const *ns) {
    const OnnxNode *t0 = ns[0], *t1 = ns[2];
    if (!t0 || !t1 || t0->n_inputs != 1 || !t0->inputs[0] ||
        !t0->inputs[0][0] || t1->n_inputs != 1 || !t1->inputs[0] ||
        !t1->inputs[0][0])
        return 0;
    Entry *ae = ox_map_find(x, t0->inputs[0]);
    Entry *be = ox_map_find(x, t1->inputs[0]);
    if (!ae || !be || !ae->t || !be->t || !ae->t->data || !be->t->data)
        return 0;
    const OtTensor *a = ae->t, *b = be->t;
    if (a->dtype != ONNX_FLOAT || b->dtype != ONNX_FLOAT ||
        a->ndim != 3 || b->ndim != 3 || a->dim[0] != 1 || b->dim[0] != 1)
        return 0;
    for (int i = 0; i < 3; i++)
        if (a->dim[i] != b->dim[i]) return 0;
    int64_t N = a->dim[1], F = a->dim[2];
    if (N < 32 || N > 8192 || F <= 0 || F > 0x7fffffff || N > 0x7fffffff)
        return 0;
    return istft_dft_nodes_ok(x, ns, N);
}

int ox_exec_istft_dft(OnnxExec *x, const OnnxNode *const *ns,
                      char *err, size_t cap) {
    const OnnxNode *t0 = ns[0], *t1 = ns[2], *m0 = ns[4], *m1 = ns[5];
    const OnnxNode *div = ns[7], *cout = ns[10];
    const OtTensor *a = ox_map_find(x, t0->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, t1->inputs[0])->t;
    const OtTensor *cm = ox_map_find(x, m0->inputs[1])->t;
    const OtTensor *sm = ox_map_find(x, m1->inputs[1])->t;
    const OtTensor *dt = ox_map_find(x, div->inputs[1])->t;
    const OtTensor *wt = ox_map_find(x, ns[10]->inputs[1])->t;
    int N = (int)a->dim[1], F = (int)a->dim[2];
    DftCtx c1c, c2c;
    memset(&c1c, 0, sizeof c1c);
    memset(&c2c, 0, sizeof c2c);
    c1c.N = N; c2c.N = N;
    if (dft_ctx_init(&c1c, (const double *)cm->data, N) != 1 ||
        dft_ctx_init(&c2c, (const double *)sm->data, N) != 2)
        return ox_fail(err, cap, "istft_dft: matrices not recognised");
    int64_t od[3] = { 1, N, F };
    OtTensor *o = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    int full_groups = F / 4;
    int tasks = full_groups + (F % 4);
    int M = N / 2;
    size_t stride = (size_t)10 * (size_t)M + (size_t)11 * (size_t)N;
    if (stride < (size_t)3 * (size_t)N + (size_t)2 * (size_t)M)
        stride = (size_t)3 * (size_t)N + (size_t)2 * (size_t)M;
    int nt = par_threads();
    double *scratch = malloc((size_t)nt * stride * sizeof(double));
    if (!scratch) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    IstftDftJob j = { .a = (const float *)a->data,
                      .b = (const float *)b->data,
                      .win = (const float *)wt->data,
                      .out = (float *)o->data,
                      .scratch = scratch, .stride = stride,
                      .F = F, .N = N, .M = M,
                      .full_groups = full_groups, .tasks = tasks,
                      .div = ((const double *)dt->data)[0],
                      .ctx = &c1c };
    par_run(tasks, istft_dft_worker, &j);
    free(scratch);
    if (ox_map_put(x, cout->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- fused iSTFT prep + DFT tail (26 nodes) -------------------------------
//
// The prep chain writes two [N,F] f32 buffers and the DFT tail immediately
// transposes them into f64, runs two length-N DFTs and windows the result.
// Computing the prep values straight into the DFT input buffers skips both
// ~2.7 MB intermediates and the extra parallel dispatch. The prep values and
// the per-frame FFT operation order are identical, so the waveform stays
// bit-identical.

int ox_istft_prepdft_supported(OnnxExec *x, const OnnxNode *const *ns) {
    if (!ox_istft_prep_supported(x, ns)) return 0;
    const OnnxNode *tr = ns[0], *c0 = ns[10], *c1 = ns[14];
    const OnnxNode *dn[11];
    for (int q = 0; q < 11; q++) dn[q] = ns[15 + q];
    if (!dn[0] || dn[0]->n_inputs != 1 || !dn[0]->inputs[0] ||
        strcmp(dn[0]->inputs[0], c0->outputs[0]) ||
        !dn[2] || dn[2]->n_inputs != 1 || !dn[2]->inputs[0] ||
        strcmp(dn[2]->inputs[0], c1->outputs[0]))
        return 0;
    const OtTensor *a = ox_map_find(x, tr->inputs[0])->t;
    int64_t K = a->dim[2];
    int64_t H = K / 2, N = 2 * H - 2;
    if (N < 32 || N > 8192) return 0;
    return istft_dft_nodes_ok(x, dn, N);
}

typedef struct {
    int r, f;
    unsigned char kind;  // 0 = AVX fast path, 1 = SSE chunk, 2 = scalar tail
} PrepDftFix;

typedef struct {
    const float *prep, *win;
    float *out;
    double *scratch;
    size_t stride;
    int F, K, H, N, M, out_rows, full_groups, tasks;
    float himax;
    double div;
    const DftCtx *ctx;
    const PrepDftFix *fix;
    int nfix;
} IstftPrepDftJob;

#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static inline void prepdft_prep8(__m256 vx0, __m256 vx1, float himax,
                                 __m256 *ore, __m256 *oim) {
    const __m256 vhi = _mm256_set1_ps(himax);
    const __m256 signmask = _mm256_set1_ps(-0.0f);
    const __m256 hi87 = _mm256_set1_ps(87.0f);
    const __m256 lim = _mm256_set1_ps(100000.0f);
    __m256 ve;
    int m0 = _mm256_movemask_ps(_mm256_cmp_ps(
                 _mm256_andnot_ps(signmask, vx0), hi87, _CMP_GE_OQ)) |
             _mm256_movemask_ps(_mm256_cmp_ps(vx0, vx0, _CMP_NEQ_UQ));
    if (!m0) {
        ve = un_exp_ps_avx(vx0);
    } else {
        float x[8], e[8];
        _mm256_storeu_ps(x, vx0);
        for (int q = 0; q < 8; q++) e[q] = expf(x[q]);
        ve = _mm256_loadu_ps(e);
    }
    ve = _mm256_blendv_ps(ve, vhi,
                           _mm256_cmp_ps(ve, vhi, _CMP_GT_OQ));
    __m256 vco, vsi;
    int m1 = _mm256_movemask_ps(_mm256_cmp_ps(
                 _mm256_andnot_ps(signmask, vx1), lim, _CMP_GT_OQ)) |
             _mm256_movemask_ps(_mm256_cmp_ps(vx1, vx1, _CMP_NEQ_UQ));
    if (!m1) {
        un_sincos2_ps_avx(vx1, &vco, &vsi);
    } else {
        float x[8], c[8], sn[8];
        _mm256_storeu_ps(x, vx1);
        for (int q = 0; q < 8; q++) {
            c[q] = cosf(x[q]);
            sn[q] = sinf(x[q]);
        }
        vco = _mm256_loadu_ps(c);
        vsi = _mm256_loadu_ps(sn);
    }
    *ore = _mm256_mul_ps(ve, vco);
    *oim = _mm256_mul_ps(ve, vsi);
}

__attribute__((target("avx")))
static inline void prepdft_put_row4(double *ar, double *ai,
                                    double *br, double *bi,
                                    const int *perm, int R,
                                    __m128 vr, __m128 vi) {
    int pos = perm[R >> 1];
    __m256d dr = _mm256_cvtps_pd(vr);
    __m256d di = _mm256_cvtps_pd(vi);
    if (R & 1) {
        _mm256_storeu_pd(ai + (size_t)pos * 4, dr);
        _mm256_storeu_pd(bi + (size_t)pos * 4, di);
    } else {
        _mm256_storeu_pd(ar + (size_t)pos * 4, dr);
        _mm256_storeu_pd(br + (size_t)pos * 4, di);
    }
}

__attribute__((target("avx")))
static void prepdft_fill4(const IstftPrepDftJob *j, int f0,
                          double *ar, double *ai,
                          double *br, double *bi) {
    const int K = j->K, H = j->H, out_rows = j->out_rows;
    const int *perm = j->ctx->perm;
    const float *prep = j->prep;
    const __m128 sign = _mm_set1_ps(-0.0f);
    for (int rr = 0; rr < H; rr += 2) {
        int rr1 = rr + 1 < H ? rr + 1 : rr;
        float x0[8], x1[8];
        for (int q = 0; q < 4; q++) {
            const float *row = prep + (size_t)(f0 + q) * K;
            x0[q] = row[rr];
            x1[q] = row[H + rr];
            x0[4 + q] = row[rr1];
            x1[4 + q] = row[H + rr1];
        }
        __m256 vr256, vi256;
        prepdft_prep8(_mm256_loadu_ps(x0), _mm256_loadu_ps(x1),
                      j->himax, &vr256, &vi256);
        __m128 vr = _mm256_castps256_ps128(vr256);
        __m128 vi = _mm256_castps256_ps128(vi256);
        prepdft_put_row4(ar, ai, br, bi, perm, rr, vr, vi);
        if (rr >= 1 && rr <= H - 2) {
            int Rm = out_rows - rr;
            prepdft_put_row4(ar, ai, br, bi, perm, Rm, vr,
                             _mm_xor_ps(vi, sign));
        }
        if (rr + 1 < H) {
            int r1 = rr + 1;
            vr = _mm256_extractf128_ps(vr256, 1);
            vi = _mm256_extractf128_ps(vi256, 1);
            prepdft_put_row4(ar, ai, br, bi, perm, r1, vr, vi);
            if (r1 >= 1 && r1 <= H - 2) {
                int Rm = out_rows - r1;
                prepdft_put_row4(ar, ai, br, bi, perm, Rm, vr,
                                 _mm_xor_ps(vi, sign));
            }
        }
    }
}

__attribute__((target("avx")))
static void prepdft_one_avx(const float *row, int H, int rr, float himax,
                            float *vre, float *vim) {
    __m256 vr, vi;
    prepdft_prep8(_mm256_set1_ps(row[rr]),
                  _mm256_set1_ps(row[H + rr]), himax, &vr, &vi);
    *vre = _mm_cvtss_f32(_mm256_castps256_ps128(vr));
    *vim = _mm_cvtss_f32(_mm256_castps256_ps128(vi));
}
#endif

__attribute__((target("avx")))
static void prepdft_one_sse(const float *row, int H, int rr, float himax,
                            float *vre, float *vim) {
    const __m128 signmask = _mm_set1_ps(-0.0f);
    __m128 vx0 = _mm_set1_ps(row[rr]);
    __m128 vx1 = _mm_set1_ps(row[H + rr]);
    int m0 = _mm_movemask_ps(_mm_cmpge_ps(
                 _mm_andnot_ps(signmask, vx0), _mm_set1_ps(87.0f))) |
             _mm_movemask_ps(_mm_cmpneq_ps(vx0, vx0));
    __m128 ve = m0 ? _mm_set1_ps(expf(row[rr])) : un_exp_ps(vx0);
    __m128 vhi = _mm_set1_ps(himax);
    ve = _mm_blendv_ps(ve, vhi, _mm_cmpgt_ps(ve, vhi));
    int m1 = _mm_movemask_ps(_mm_cmpgt_ps(
                 _mm_andnot_ps(signmask, vx1), _mm_set1_ps(100000.0f))) |
             _mm_movemask_ps(_mm_cmpneq_ps(vx1, vx1));
    __m128 vco, vsi;
    if (!m1) {
        vco = un_sincos_ps(vx1, 1);
        vsi = un_sincos_ps(vx1, 0);
    } else {
        vco = _mm_set1_ps(cosf(row[H + rr]));
        vsi = _mm_set1_ps(sinf(row[H + rr]));
    }
    *vre = _mm_cvtss_f32(_mm_mul_ps(ve, vco));
    *vim = _mm_cvtss_f32(_mm_mul_ps(ve, vsi));
}

static void prepdft_one_fix(const IstftPrepDftJob *j, int kind,
                            const float *row, int rr,
                            float *vre, float *vim) {
#ifdef KLLM_HAVE_AVX_KERNELS
    if (kind == 0 && qf_isa_at_least(QF_ISA_AVX)) {
        prepdft_one_avx(row, j->H, rr, j->himax, vre, vim);
        return;
    }
    if (kind == 1 && qf_isa_at_least(QF_ISA_AVX)) {
        prepdft_one_sse(row, j->H, rr, j->himax, vre, vim);
        return;
    }
#endif
    (void)kind;
    float vc = expf(row[rr]);
    if (vc > j->himax) vc = j->himax;
    *vre = vc * cosf(row[j->H + rr]);
    *vim = vc * sinf(row[j->H + rr]);
}

#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static inline void prepdft_put_one(double *ar, double *ai,
                                   double *br, double *bi,
                                   const int *perm, int R, int foff,
                                   float vr, float vi) {
    int pos = perm[R >> 1];
    size_t off = (size_t)pos * 4 + (size_t)foff;
    if (R & 1) {
        ai[off] = (double)vr;
        bi[off] = (double)vi;
    } else {
        ar[off] = (double)vr;
        br[off] = (double)vi;
    }
}

__attribute__((target("avx")))
static void prepdft_correct4(const IstftPrepDftJob *j, int f0,
                             double *ar, double *ai,
                             double *br, double *bi) {
    const int K = j->K, H = j->H, out_rows = j->out_rows;
    const int *perm = j->ctx->perm;
    for (int q = 0; q < j->nfix; q++) {
        int f = j->fix[q].f;
        if (f < f0 || f >= f0 + 4) continue;
        int rr = j->fix[q].r;
        const float *row = j->prep + (size_t)f * K;
        float vr, vi;
        prepdft_one_fix(j, j->fix[q].kind, row, rr, &vr, &vi);
        int foff = f - f0;
        prepdft_put_one(ar, ai, br, bi, perm, rr, foff, vr, vi);
        if (rr >= 1 && rr <= H - 2)
            prepdft_put_one(ar, ai, br, bi, perm, out_rows - rr, foff,
                            vr, -vi);
    }
}
#endif

static void prepdft_scalar_frame(const IstftPrepDftJob *j, int f,
                                 double *x, double *cosout,
                                 double *sinout, double *re, double *im) {
    const int F = j->F, K = j->K, H = j->H, N = j->N;
    const int out_rows = j->out_rows;
    const float *row = j->prep + (size_t)f * K;
    for (int rr = 0; rr < H; rr++) {
        float vr, vi;
        prepdft_one_fix(j, 0, row, rr, &vr, &vi);
        x[rr] = (double)vr;
        sinout[rr] = (double)vi;
        if (rr >= 1 && rr <= H - 2) {
            int Rm = out_rows - rr;
            x[Rm] = (double)vr;
            sinout[Rm] = (double)(-vi);
        }
    }
    for (int q = 0; q < j->nfix; q++) {
        if (j->fix[q].f != f) continue;
        int rr = j->fix[q].r;
        float vr, vi;
        prepdft_one_fix(j, j->fix[q].kind, row, rr, &vr, &vi);
        x[rr] = (double)vr;
        sinout[rr] = (double)vi;
        if (rr >= 1 && rr <= H - 2) {
            int Rm = out_rows - rr;
            x[Rm] = (double)vr;
            sinout[Rm] = (double)(-vi);
        }
    }
    dft_real_row(x, cosout, j->ctx, 1, re, im);
    dft_real_row(sinout, x, j->ctx, 2, re, im);
    for (int k = 0; k < N; k++) {
        float v = (float)((cosout[k] - x[k]) / j->div);
        if (j->win) v *= j->win[k];
        j->out[(size_t)k * F + f] = v;
    }
}

static void istft_prepdft_worker(void *arg, int task) {
    const IstftPrepDftJob *j = arg;
    double *s = j->scratch + (size_t)par_tid() * j->stride;
    const int M = j->M, N = j->N;
#ifdef KLLM_HAVE_AVX_KERNELS
    double *reA = s, *imA = reA + (size_t)M * 4;
    double *reB = imA + (size_t)M * 4, *imB = reB + (size_t)M * 4;
    double *cos4 = imB + (size_t)M * 4;
    double *sin4 = cos4 + (size_t)N * 4;
    double *x = sin4 + (size_t)N * 4;
#else
    double *x = s;
#endif
    double *cos1 = x + N;
    double *sin1 = cos1 + N;
    double *re1 = sin1 + N;
    double *im1 = re1 + M;
    if (task < j->full_groups) {
#ifdef KLLM_HAVE_AVX_KERNELS
        if (qf_isa_at_least(QF_ISA_AVX)) {
            int f0 = task * 4;
            prepdft_fill4(j, f0, reA, imA, reB, imB);
            prepdft_correct4(j, f0, reA, imA, reB, imB);
            dft_fft_unpack4(reA, imA, cos4, M, j->ctx, 1);
            dft_fft_unpack4(reB, imB, sin4, M, j->ctx, 2);
            istft_dft_combine4(cos4, sin4, j->out, j->F, f0, N, j->div,
                               j->win);
            return;
        }
#endif
        for (int q = 0; q < 4; q++)
            prepdft_scalar_frame(j, task * 4 + q, x, cos1, sin1, re1, im1);
    } else {
        int f = j->full_groups * 4 + (task - j->full_groups);
        prepdft_scalar_frame(j, f, x, cos1, sin1, re1, im1);
    }
}

int ox_exec_istft_prepdft(OnnxExec *x, const OnnxNode *const *ns,
                          char *err, size_t cap) {
    const OnnxNode *tr = ns[0], *cl = ns[3];
    const OnnxNode *m0 = ns[19], *m1 = ns[20], *div = ns[22], *cout = ns[25];
    const OtTensor *a = ox_map_find(x, tr->inputs[0])->t;
    const OtTensor *ht = ox_map_find(x, cl->inputs[2])->t;
    const OtTensor *cm = ox_map_find(x, m0->inputs[1])->t;
    const OtTensor *sm = ox_map_find(x, m1->inputs[1])->t;
    const OtTensor *dt = ox_map_find(x, div->inputs[1])->t;
    const OtTensor *wt = ox_map_find(x, ns[25]->inputs[1])->t;
    int F = (int)a->dim[1], K = (int)a->dim[2];
    int H = K / 2, N = 2 * H - 2, M = N / 2;
    DftCtx c1c, c2c;
    memset(&c1c, 0, sizeof c1c);
    memset(&c2c, 0, sizeof c2c);
    c1c.N = N; c2c.N = N;
    if (dft_ctx_init(&c1c, (const double *)cm->data, N) != 1 ||
        dft_ctx_init(&c2c, (const double *)sm->data, N) != 2)
        return ox_fail(err, cap, "istft_prepdft: matrices not recognised");
    int64_t od[3] = { 1, N, F };
    OtTensor *o = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    int full_groups = F / 4;
    int tasks = full_groups + (F % 4);
    size_t stride = (size_t)18 * (size_t)M + (size_t)11 * (size_t)N;
    int nt = par_threads();
    double *scratch = malloc((size_t)nt * stride * sizeof(double));
    if (!scratch) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    // The standalone prep splits its linear row-major range across threads and
    // uses SSE/scalar helpers for each chunk tail; keep those few elements on
    // the same path so the waveform stays bit-identical.
    size_t ntotal = (size_t)H * (size_t)F;
    size_t chunk = (ntotal + (size_t)nt - 1) / (size_t)nt;
    if (chunk < 1) chunk = 1;
    size_t nfix = 0;
    for (size_t lo = 0; lo < ntotal; lo += chunk) {
        size_t hi = lo + chunk;
        if (hi > ntotal) hi = ntotal;
        size_t len = hi - lo;
        nfix += len % 8;
    }
    PrepDftFix *fix = nfix ? malloc(nfix * sizeof *fix) : NULL;
    if (nfix && !fix) {
        free(scratch);
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    size_t fi = 0;
    for (size_t lo = 0; lo < ntotal; lo += chunk) {
        size_t hi = lo + chunk;
        if (hi > ntotal) hi = ntotal;
        size_t len = hi - lo;
        size_t tail = len % 8;
        size_t start = hi - tail;
        for (size_t t = start; t < hi; t++) {
            size_t off = t - start;
            fix[fi].r = (int)(t / (size_t)F);
            fix[fi].f = (int)(t % (size_t)F);
            fix[fi].kind = (tail >= 4 && off < 4) ? 1 : 2;
            fi++;
        }
    }
    IstftPrepDftJob j = { .prep = (const float *)a->data,
                          .win = (const float *)wt->data,
                          .out = (float *)o->data,
                          .scratch = scratch, .stride = stride,
                          .F = F, .K = K, .H = H, .N = N, .M = M,
                          .out_rows = N,
                          .full_groups = full_groups, .tasks = tasks,
                          .himax = fp(ht)[0],
                          .div = ((const double *)dt->data)[0],
                          .ctx = &c1c,
                          .fix = fix, .nfix = (int)nfix };
    par_run(tasks, istft_prepdft_worker, &j);
    free(fix);
    free(scratch);
    if (ox_map_put(x, cout->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

static int matmul_impl(OnnxExec *x, const OnnxNode *n, const OtTensor *bias_t,
                       const char *out_name, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    if (a->ndim < 1 || b->ndim < 1)
        return ox_fail(err, cap, "matmul on a scalar is not defined");
    int isdbl = a->dtype == ONNX_DOUBLE && b->dtype == ONNX_DOUBLE;
    if ((a->dtype != ONNX_FLOAT || b->dtype != ONNX_FLOAT) && !isdbl)
        return ox_fail(err, cap, "matmul: only f32/f64 are implemented");
    // ONNX promotes a 1-D A to [1,K] and a 1-D B to [K,1], then removes the
    // added dimension from the result. Keep stack views so the shared GEMM
    // path below handles every rank combination.
    int a1 = a->ndim == 1, b1 = b->ndim == 1;
    OtTensor av = *a, bv = *b;
    const OtTensor *A = a, *B = b;
    if (a1) { av.ndim = 2; av.dim[0] = 1; av.dim[1] = a->dim[0]; A = &av; }
    if (b1) { bv.ndim = 2; bv.dim[0] = b->dim[0]; bv.dim[1] = 1; B = &bv; }
    int64_t M = A->dim[A->ndim - 2], K = A->dim[A->ndim - 1];
    int64_t K2 = B->dim[B->ndim - 2], N = B->dim[B->ndim - 1];
    if (K != K2) return ox_fail(err, cap, "matmul K mismatch %lld vs %lld",
                             (long long)K, (long long)K2);
    // The shared GEMM takes int dimensions; a tensor this large cannot be
    // allocated anyway, so refuse instead of truncating the shape.
    if (M > INT32_MAX || K > INT32_MAX || N > INT32_MAX)
        return ox_fail(err, cap, "matmul shape exceeds int32");
    const float *bias = NULL;
    if (bias_t) {
        if (isdbl || b1 || bias_t->dtype != ONNX_FLOAT || !bias_t->data)
            return ox_fail(err, cap, "matmul: bad fused bias");
        if (bias_t->ndim == 1 && bias_t->dim[0] == N)
            bias = (const float *)bias_t->data;
        else if (bias_t->ndim == 2 && bias_t->dim[0] == 1 &&
                 bias_t->dim[1] == N)
            bias = (const float *)bias_t->data;
        else
            return ox_fail(err, cap, "matmul: bad fused bias shape");
    }

    int abd, bbd, bd;
    int64_t od[OX_MAX_DIM];
    if (bcast_batch_dims(A, B, &abd, &bbd, &bd, od, OX_MAX_DIM, err, cap, "matmul"))
        return -1;
    int nd = bd;
    if (!a1) od[nd++] = M;
    if (!b1) od[nd++] = N;
    OtTensor *o = ox_ot_new_raw(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");

    size_t batches = 1;
    for (int i = 0; i < bd; i++) batches *= (size_t)od[i];

    DftCtx dft;
    memset(&dft, 0, sizeof dft);
    int dft_kind = 0;
    if (isdbl && K == N && !b1 && N <= 8192) {
        int bfixed = 1;
        for (int i = 0; i < bbd; i++)
            if (B->dim[i] != 1) bfixed = 0;
        if (bfixed) {
            dft.N = (int)N;
            dft_kind = dft_ctx_init(&dft, (const double *)B->data, (int)N);
        }
    }

    // [B..., M, K] * [K, N] with a scalar/broadcast B and a non-broadcast A
    // is one flat [B*M, K] * [K, N] product. The acoustic duration predictor
    // runs this as hundreds of [1,128] * [128,384] batches; flattening lets
    // the tiled GEMM handle it in one call and use both cores.
    if (!isdbl && batches > 1) {
        int aflat = abd == bd, bsame = 1;
        for (int i = 0; i < bd && aflat; i++)
            if (A->dim[i] != od[i]) aflat = 0;
        for (int i = 0; i < bbd; i++)
            if (B->dim[i] != 1) bsame = 0;
        if (aflat && bsame) {
            int64_t Mf = (int64_t)batches * M;
            if (Mf <= INT32_MAX) {
                const float *Ap = fp(A);
                const float *Bp = fp(B);
                float *Op = fw(o);
                if ((double)Mf * K * N >= 100000.0)
                    gemm_f32_nn_fast_bias(Ap, (int)Mf, (int)K, Bp, (int)N,
                                          Op, bias);
                else {
                    gemm_f32_nn(Ap, (int)Mf, (int)K, Bp, (int)N, Op, NULL);
                    if (bias)
                        for (int64_t i = 0; i < Mf; i++)
                            for (int64_t j = 0; j < N; j++)
                                Op[i * N + j] += bias[j];
                }
                if (ox_map_put(x, out_name, o)) {
                    ox_ot_release(o);
                    return ox_fail(err, cap, "out of memory");
                }
                return 0;
            }
        }
    }

    for (size_t bt = 0; bt < batches; bt++) {
        size_t ai, bi;
        bcast_batch_offsets(bt, bd, od, A, abd, B, bbd, &ai, &bi);
        if (isdbl) {
            const double *Ap = (const double *)A->data + ai * (size_t)M * (size_t)K;
            const double *Bp = (const double *)B->data + bi * (size_t)K * (size_t)N;
            double *Op = (double *)o->data + bt * (size_t)M * (size_t)N;
            if (dft_kind) {
                dft_matmul_rows(Ap, (int)M, Op, &dft, dft_kind);
                continue;
            }
            if (M >= 4 && (double)M * (double)K * (double)N >= 100000.0) {
                gemm_f64_nn_fast(Ap, (int)M, (int)K, Bp, (int)N, Op);
                continue;
            }
            for (int64_t i = 0; i < M; i++) {
                double *row = Op + (size_t)i * (size_t)N;
                for (int64_t j = 0; j < N; j++) row[j] = 0;
                for (int64_t k = 0; k < K; k++) {
                    double av = Ap[(size_t)i * (size_t)K + (size_t)k];
                    const double *bp = Bp + (size_t)k * (size_t)N;
                    for (int64_t j = 0; j < N; j++) row[j] += av * bp[j];
                }
            }
            continue;
        }
        const float *Ap = fp(A) + ai * (size_t)M * (size_t)K;
        const float *Bp = fp(B) + bi * (size_t)K * (size_t)N;
        float *Op = fw(o) + bt * (size_t)M * (size_t)N;
        // Large products (the Silero vocoder blocks and iSTFT projections) use
        // the tiled AVX/AVX2 GEMM; small ones keep the reference axpy order.
        if (M >= 4 && (double)M * (double)K * (double)N >= 100000.0) {
            gemm_f32_nn_fast_bias(Ap, (int)M, (int)K, Bp, (int)N, Op, bias);
            continue;
        }
        // Shared fp32 GEMM through the CPU backend record: rows are split
        // across the worker pool and the summation order over k per element
        // is fixed, so results stay bit-identical to the old local loop.
        const BackendOps *bo = backend_ops_find("cpu");
        if (!bo) {
            ox_ot_release(o);
            return ox_fail(err, cap, "backend ops 'cpu' unavailable");
        }
        if (bo->matmul_nn(Ap, (int)M, (int)K, Bp, (int)N, Op, NULL)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "matmul: shared GEMM failed");
        }
        if (bias)
            for (int64_t i = 0; i < M; i++)
                for (int64_t j = 0; j < N; j++)
                    Op[i * N + j] += bias[j];
    }
    if (dft_kind) dft_ctx_free(&dft);
    if (ox_map_put(x, out_name, o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_matmul(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    return matmul_impl(x, n, NULL, n->outputs[0], err, cap);
}

int ox_matmul_add_supported(OnnxExec *x, const OnnxNode *mm,
                            const OnnxNode *add) {
    if (!mm || !add || mm->n_outputs < 1 || !mm->outputs[0] ||
        mm->n_inputs < 2 || add->n_inputs != 2)
        return 0;
    const char *mout = mm->outputs[0];
    const char *bname = NULL;
    if (add->inputs[0] && !strcmp(add->inputs[0], mout))
        bname = add->inputs[1];
    else if (add->inputs[1] && !strcmp(add->inputs[1], mout))
        bname = add->inputs[0];
    if (!bname || !bname[0]) return 0;
    Entry *be = ox_map_find(x, bname);
    if (!be || !be->t) return 0;
    const OtTensor *bt = be->t;
    if (bt->dtype != ONNX_FLOAT || !bt->data) return 0;
    Entry *ae = ox_map_find(x, mm->inputs[0]);
    Entry *ce = ox_map_find(x, mm->inputs[1]);
    if (!ae || !ce || !ae->t || !ce->t) return 0;
    const OtTensor *a = ae->t, *b = ce->t;
    if (a->dtype != ONNX_FLOAT || b->dtype != ONNX_FLOAT) return 0;
    if (b->ndim < 2) return 0;
    int64_t N = b->dim[b->ndim - 1];
    if (N <= 0 || N > INT32_MAX) return 0;
    if (bt->ndim == 1 && bt->dim[0] == N) return 1;
    if (bt->ndim == 2 && bt->dim[0] == 1 && bt->dim[1] == N) return 1;
    return 0;
}

int ox_exec_matmul_fused_add(OnnxExec *x, const OnnxNode *mm,
                             const OnnxNode *add, char *err, size_t cap) {
    const char *mout = mm->outputs[0];
    const char *bname = !strcmp(add->inputs[0], mout) ? add->inputs[1]
                                                     : add->inputs[0];
    Entry *be = ox_map_find(x, bname);
    const OtTensor *bias = be ? be->t : NULL;
    if (!bias) return ox_fail(err, cap, "matmul+add: missing bias");
    return matmul_impl(x, mm, bias, add->outputs[0], err, cap);
}

#ifdef __SSE4_1__
#include <smmintrin.h>
#define MI_SIMD 1
#if defined(__x86_64__) || defined(__i386__)
#define MI_DOT4_ASM 1
#endif
#endif

// Row/column blocking for MatMulInteger; see the comment in ox_exec_matmulinteger.
enum { MI_IB = 6, MI_JB = 384 };

static void mi_accum_multi(const int32_t *av, int ib, const void *row, int b_u,
                           int32_t *acc, int64_t stride, int64_t N);

typedef struct {
    int64_t M, K, N, nblk;
    const uint8_t *Abase_u;
    const int8_t *Abase_s;
    const uint8_t *Bbase_u;
    int a_u, b_u, per_col, per_row;
    const OtTensor *azp;
    int32_t azero, bzero;
    const int32_t *bz;
    int32_t *O;
    size_t batches;
    const size_t *aoff, *boff;
    int32_t *acc;   // nthreads * MI_IB * MI_JB
    int32_t *rs;    // nthreads * MI_IB
} MiJob;

// One (batch, row-block) task: computes MI_IB output rows over all columns,
// reading each B row once for the whole block. Integer dot products are exact,
// so the blocked/threaded order matches the scalar result bit for bit.
static void mi_worker(void *arg, int id) {
    const MiJob *j = arg;
    size_t bt = (size_t)id / (size_t)j->nblk;
    int64_t blk = (int64_t)((size_t)id % (size_t)j->nblk);
    int64_t i0 = blk * MI_IB;
    int ib = (int)(j->M - i0 < MI_IB ? j->M - i0 : MI_IB);
    int64_t M = j->M, K = j->K, N = j->N;

    const uint8_t *Au = j->Abase_u + j->aoff[bt] * (size_t)M * (size_t)K;
    const int8_t  *As = j->Abase_s + j->aoff[bt] * (size_t)M * (size_t)K;
    const void *b_raw = j->Bbase_u + j->boff[bt] * (size_t)K * (size_t)N;
    int32_t *O = j->O + bt * (size_t)M * (size_t)N;

    int32_t *acc = j->acc + (size_t)par_tid() * MI_IB * MI_JB;
    int32_t *rs = j->rs + (size_t)par_tid() * MI_IB;

    for (int r = 0; r < ib; r++) {
        int64_t i = i0 + r;
        int32_t azi = j->per_row ? ox_zp_at(j->azp, (size_t)i) : j->azero;
        int32_t sum = 0;
        if (j->a_u) {
            const uint8_t *arow = Au + (size_t)i * K;
            for (int64_t k = 0; k < K; k++) sum += (int32_t)arow[k] - azi;
        } else {
            const int8_t *arow = As + (size_t)i * K;
            for (int64_t k = 0; k < K; k++) sum += (int32_t)arow[k] - azi;
        }
        rs[r] = sum;
    }

    for (int64_t j0 = 0; j0 < N; j0 += MI_JB) {
        int jb = (int)(N - j0 < MI_JB ? N - j0 : MI_JB);
        memset(acc, 0, (size_t)ib * (size_t)jb * sizeof(int32_t));
        int32_t avs[MI_IB];
        for (int64_t k = 0; k < K; k++) {
            const void *brow = (const uint8_t *)b_raw + (size_t)k * (size_t)N + (size_t)j0;
            for (int r = 0; r < ib; r++) {
                int64_t i = i0 + r;
                int32_t azi = j->per_row ? ox_zp_at(j->azp, (size_t)i) : j->azero;
                avs[r] = j->a_u ? (int32_t)((const uint8_t *)Au)[(size_t)i * K + (size_t)k] - azi
                                : (int32_t)((const int8_t *)As)[(size_t)i * K + (size_t)k] - azi;
            }
            mi_accum_multi(avs, ib, brow, j->b_u, acc, jb, jb);
        }
        for (int r = 0; r < ib; r++) {
            int32_t *arow = acc + (size_t)r * (size_t)jb;
            int32_t sum = rs[r];
            if (j->per_col)
                for (int q = 0; q < jb; q++) arow[q] -= j->bz[j0 + q] * sum;
            else if (j->bzero)
                for (int q = 0; q < jb; q++) arow[q] -= j->bzero * sum;
            memcpy(O + (size_t)(i0 + r) * (size_t)N + (size_t)j0,
                   arow, (size_t)jb * sizeof(int32_t));
        }
    }
}

// acc[j] += av * row[j] for a length-N row of int8 or uint8. Split from the
// zero-point handling: the integer dot product is exact, so subtracting the
// zero point once per row (bz[j] * sum_k av) gives the identical result while
// keeping the hot loop a plain vector multiply-add.
// acc[r*stride + j] += av[r] * row[j] for r < ib: one load of the B row feeds
// every activation row in the block.
static void mi_accum_multi(const int32_t *av, int ib, const void *row, int b_u,
                           int32_t *acc, int64_t stride, int64_t N) {
    int64_t j = 0;
#ifdef MI_SIMD
    __m128i va[8];
    int ibv = ib < 8 ? ib : 8;
    for (int r = 0; r < ibv; r++) va[r] = _mm_set1_epi32(av[r]);
    for (; j + 16 <= N; j += 16) {
        __m128i b = _mm_loadu_si128((const __m128i *)((const int8_t *)row + j));
        __m128i b1 = _mm_srli_si128(b, 4);
        __m128i b2 = _mm_srli_si128(b, 8);
        __m128i b3 = _mm_srli_si128(b, 12);
        __m128i x0 = b_u ? _mm_cvtepu8_epi32(b) : _mm_cvtepi8_epi32(b);
        __m128i x1 = b_u ? _mm_cvtepu8_epi32(b1) : _mm_cvtepi8_epi32(b1);
        __m128i x2 = b_u ? _mm_cvtepu8_epi32(b2) : _mm_cvtepi8_epi32(b2);
        __m128i x3 = b_u ? _mm_cvtepu8_epi32(b3) : _mm_cvtepi8_epi32(b3);
        for (int r = 0; r < ibv; r++) {
            __m128i *op = (__m128i *)(acc + (size_t)r * (size_t)stride + j);
            _mm_storeu_si128(op + 0, _mm_add_epi32(_mm_loadu_si128(op + 0), _mm_mullo_epi32(va[r], x0)));
            _mm_storeu_si128(op + 1, _mm_add_epi32(_mm_loadu_si128(op + 1), _mm_mullo_epi32(va[r], x1)));
            _mm_storeu_si128(op + 2, _mm_add_epi32(_mm_loadu_si128(op + 2), _mm_mullo_epi32(va[r], x2)));
            _mm_storeu_si128(op + 3, _mm_add_epi32(_mm_loadu_si128(op + 3), _mm_mullo_epi32(va[r], x3)));
        }
    }
#endif
    if (b_u) {
        const uint8_t *r = row;
        for (; j < N; j++)
            for (int q = 0; q < ib; q++) acc[(size_t)q * (size_t)stride + j] += av[q] * (int32_t)r[j];
    } else {
        const int8_t *r = row;
        for (; j < N; j++)
            for (int q = 0; q < ib; q++) acc[(size_t)q * (size_t)stride + j] += av[q] * (int32_t)r[j];
    }
}

#ifdef MI_SIMD
// ---- packed int8 MatMulInteger fast path ----------------------------------
//
// GigaAM-v4's streaming step graph quantizes every linear layer to uint8
// activations times int8 weights with scalar zero points. The generic block
// kernel below vectorizes over N with 32-bit multiplies, which is a poor fit
// for small M (8..48). The fast path packs a panel of B columns into
// contiguous K vectors, splits A into 4-bit nibbles, and evaluates exact int8
// dot products with PMADDUBSW. Integer accumulation is exact, so the result is
// bit-identical to the scalar path.
enum { MI_PANEL = 64, MI_KSTEP = 16, MI_FLUSH = 8 };

typedef struct {
    int64_t M, K, N, Kpad, stride, npanels;
    const int8_t *B;
    const uint8_t *Alo, *Ahi;
    const int32_t *sumA;
    int32_t azp, bz;
    int32_t *O;
    const size_t *boff;
    int8_t *scratch;          // nthreads * MI_PANEL * stride
    int32_t *sumBscratch;     // nthreads * MI_PANEL
    const int8_t *packed;     // cached full packed weights, or NULL
    const int32_t *sumBAll;   // cached column sums, or NULL
} MiFastJob;

typedef struct MiCacheEntry {
    const void *key;          // initializer data pointer + shape
    int64_t K, N, Kpad, stride, npanels;
    int8_t *pack;
    int32_t *sumB;
    struct MiCacheEntry *next;
} MiCacheEntry;

typedef struct MiFastCache {
    MiCacheEntry *head;
    size_t bytes;
} MiFastCache;

void ox_mi_cache_free(OnnxExec *x) {
    MiFastCache *c = x ? (MiFastCache *)x->mi_cache : NULL;
    if (!c) return;
    MiCacheEntry *e = c->head;
    while (e) {
        MiCacheEntry *next = e->next;
        free(e->pack);
        free(e->sumB);
        free(e);
        e = next;
    }
    free(c);
    x->mi_cache = NULL;
}

static const int16_t mi_ones_w[8] __attribute__((aligned(16))) = {
    1, 1, 1, 1, 1, 1, 1, 1
};

static inline int32_t mi_hsum_epi32(__m128i v) {
    __m128i s = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

// Dot product of one uint8 activation row with one packed int8 column.
// A is split into low/high nibbles before the loop so the body only loads and
// runs PMADDUBSW. Each pair sum fits in int16 (2*15*128 = 3840), and eight
// such sums fit as well, so the flush interval is exact with no saturation.
static inline int32_t mi_hsum_nibble(__m128i lo, __m128i hi,
                                     __m128i ones) {
    __m128i a = _mm_madd_epi16(lo, ones);
    __m128i b = _mm_madd_epi16(hi, ones);
    return mi_hsum_epi32(_mm_add_epi32(a, _mm_slli_epi32(b, 4)));
}

static inline int32_t mi_dot_nibble(const uint8_t *alo, const uint8_t *ahi,
                                    const int8_t *b, int64_t Kpad) {
    const __m128i ones = _mm_load_si128((const __m128i *)mi_ones_w);
    int32_t total = 0;
    int64_t k = 0;
    while (k < Kpad) {
        int64_t end = k + MI_FLUSH * MI_KSTEP;
        if (end > Kpad) end = Kpad;
        __m128i lo = _mm_setzero_si128();
        __m128i hi = _mm_setzero_si128();
        for (; k < end; k += MI_KSTEP) {
            __m128i bv = _mm_loadu_si128((const __m128i *)(b + k));
            __m128i a0 = _mm_loadu_si128((const __m128i *)(alo + k));
            __m128i a1 = _mm_loadu_si128((const __m128i *)(ahi + k));
            lo = _mm_add_epi16(lo, _mm_maddubs_epi16(a0, bv));
            hi = _mm_add_epi16(hi, _mm_maddubs_epi16(a1, bv));
        }
        total += mi_hsum_nibble(lo, hi, ones);
    }
    return total;
}

// Four activation rows against one packed column: load the weight vector
// once and reuse it across the block. Eight int16 accumulators stay live
// across the inner loop, which allows eight K steps before widening.
static inline void mi_dot4_nibble(const uint8_t *alo0, const uint8_t *ahi0,
                                  const uint8_t *alo1, const uint8_t *ahi1,
                                  const uint8_t *alo2, const uint8_t *ahi2,
                                  const uint8_t *alo3, const uint8_t *ahi3,
                                  const int8_t *b, int64_t Kpad,
                                  int32_t out[4]) {
    const __m128i ones = _mm_load_si128((const __m128i *)mi_ones_w);
    int32_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    int64_t k = 0;
    while (k < Kpad) {
        int64_t end = k + MI_FLUSH * MI_KSTEP;
        if (end > Kpad) end = Kpad;
        __m128i lo0 = _mm_setzero_si128(), hi0 = _mm_setzero_si128();
        __m128i lo1 = _mm_setzero_si128(), hi1 = _mm_setzero_si128();
        __m128i lo2 = _mm_setzero_si128(), hi2 = _mm_setzero_si128();
        __m128i lo3 = _mm_setzero_si128(), hi3 = _mm_setzero_si128();
#ifdef MI_DOT4_ASM
        for (; k < end; k += MI_KSTEP) {
            // Hand-scheduled inner step: 8 accumulators stay live in
            // xmm0-7, the shared weight vector in xmm8 and one activation
            // plane in xmm9. GCC otherwise hoists all eight loads and spills
            // an accumulator to the stack.
            __asm__ volatile(
                "movdqu (%[b],%[k]), %%xmm8\n\t"
                "movdqu (%[a0l],%[k]), %%xmm9\n\t"
                "pmaddubsw %%xmm8, %%xmm9\n\t"
                "paddw %%xmm9, %[lo0]\n\t"
                "movdqu (%[a0h],%[k]), %%xmm9\n\t"
                "pmaddubsw %%xmm8, %%xmm9\n\t"
                "paddw %%xmm9, %[hi0]\n\t"
                "movdqu (%[a1l],%[k]), %%xmm9\n\t"
                "pmaddubsw %%xmm8, %%xmm9\n\t"
                "paddw %%xmm9, %[lo1]\n\t"
                "movdqu (%[a1h],%[k]), %%xmm9\n\t"
                "pmaddubsw %%xmm8, %%xmm9\n\t"
                "paddw %%xmm9, %[hi1]\n\t"
                "movdqu (%[a2l],%[k]), %%xmm9\n\t"
                "pmaddubsw %%xmm8, %%xmm9\n\t"
                "paddw %%xmm9, %[lo2]\n\t"
                "movdqu (%[a2h],%[k]), %%xmm9\n\t"
                "pmaddubsw %%xmm8, %%xmm9\n\t"
                "paddw %%xmm9, %[hi2]\n\t"
                "movdqu (%[a3l],%[k]), %%xmm9\n\t"
                "pmaddubsw %%xmm8, %%xmm9\n\t"
                "paddw %%xmm9, %[lo3]\n\t"
                "movdqu (%[a3h],%[k]), %%xmm9\n\t"
                "pmaddubsw %%xmm8, %%xmm9\n\t"
                "paddw %%xmm9, %[hi3]\n\t"
                : [lo0] "+x"(lo0), [hi0] "+x"(hi0),
                  [lo1] "+x"(lo1), [hi1] "+x"(hi1),
                  [lo2] "+x"(lo2), [hi2] "+x"(hi2),
                  [lo3] "+x"(lo3), [hi3] "+x"(hi3)
                : [b] "r"(b), [k] "r"(k),
                  [a0l] "r"(alo0), [a0h] "r"(ahi0),
                  [a1l] "r"(alo1), [a1h] "r"(ahi1),
                  [a2l] "r"(alo2), [a2h] "r"(ahi2),
                  [a3l] "r"(alo3), [a3h] "r"(ahi3)
                : "xmm8", "xmm9");
        }
#else
        for (; k < end; k += MI_KSTEP) {
            __m128i bv = _mm_loadu_si128((const __m128i *)(b + k));
            __m128i a0 = _mm_loadu_si128((const __m128i *)(alo0 + k));
            __m128i a1 = _mm_loadu_si128((const __m128i *)(ahi0 + k));
            lo0 = _mm_add_epi16(lo0, _mm_maddubs_epi16(a0, bv));
            hi0 = _mm_add_epi16(hi0, _mm_maddubs_epi16(a1, bv));
            a0 = _mm_loadu_si128((const __m128i *)(alo1 + k));
            a1 = _mm_loadu_si128((const __m128i *)(ahi1 + k));
            lo1 = _mm_add_epi16(lo1, _mm_maddubs_epi16(a0, bv));
            hi1 = _mm_add_epi16(hi1, _mm_maddubs_epi16(a1, bv));
            a0 = _mm_loadu_si128((const __m128i *)(alo2 + k));
            a1 = _mm_loadu_si128((const __m128i *)(ahi2 + k));
            lo2 = _mm_add_epi16(lo2, _mm_maddubs_epi16(a0, bv));
            hi2 = _mm_add_epi16(hi2, _mm_maddubs_epi16(a1, bv));
            a0 = _mm_loadu_si128((const __m128i *)(alo3 + k));
            a1 = _mm_loadu_si128((const __m128i *)(ahi3 + k));
            lo3 = _mm_add_epi16(lo3, _mm_maddubs_epi16(a0, bv));
            hi3 = _mm_add_epi16(hi3, _mm_maddubs_epi16(a1, bv));
        }
#endif
        r0 += mi_hsum_nibble(lo0, hi0, ones);
        r1 += mi_hsum_nibble(lo1, hi1, ones);
        r2 += mi_hsum_nibble(lo2, hi2, ones);
        r3 += mi_hsum_nibble(lo3, hi3, ones);
    }
    out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
}

static void mi_pack_panel(const int8_t *B, int64_t K, int64_t N,
                          int64_t Kpad, int64_t stride, int64_t j0, int jb,
                          int8_t *pack, int32_t *sumB) {
    // Transpose B into contiguous per-column K streams in 16x16 byte tiles.
    // A panel is one 64-byte cache row wide and the k loop is outermost, so
    // the 16 source cache lines of a k-tile stay in L1 across the four column
    // tiles and every byte of B is read once.
    int64_t kfast = K & ~(int64_t)15;
    int fullcols = jb & ~15;
    for (int64_t k = 0; k < kfast; k += 16) {
        for (int cblk = 0; cblk < fullcols; cblk += 16) {
            __m128i r[16];
            for (int q = 0; q < 16; q++)
                r[q] = _mm_loadu_si128((const __m128i *)
                    (B + (size_t)(k + q) * (size_t)N + (size_t)j0 +
                     (size_t)cblk));
            __m128i t[16], u[16], v[16], w[16];
            for (int q = 0; q < 8; q++) {
                t[2 * q]     = _mm_unpacklo_epi8(r[2 * q], r[2 * q + 1]);
                t[2 * q + 1] = _mm_unpackhi_epi8(r[2 * q], r[2 * q + 1]);
            }
            for (int q = 0; q < 4; q++) {
                int b = q * 4;
                u[b + 0] = _mm_unpacklo_epi16(t[b + 0], t[b + 2]);
                u[b + 1] = _mm_unpackhi_epi16(t[b + 0], t[b + 2]);
                u[b + 2] = _mm_unpacklo_epi16(t[b + 1], t[b + 3]);
                u[b + 3] = _mm_unpackhi_epi16(t[b + 1], t[b + 3]);
            }
            for (int cg = 0; cg < 4; cg++) {
                v[2 * cg] = _mm_unpacklo_epi32(u[cg], u[4 + cg]);
                v[2 * cg + 1] = _mm_unpackhi_epi32(u[cg], u[4 + cg]);
                v[8 + 2 * cg] = _mm_unpacklo_epi32(u[8 + cg], u[12 + cg]);
                v[8 + 2 * cg + 1] = _mm_unpackhi_epi32(u[8 + cg], u[12 + cg]);
            }
            for (int q = 0; q < 8; q++) {
                w[2 * q] = _mm_unpacklo_epi64(v[q], v[q + 8]);
                w[2 * q + 1] = _mm_unpackhi_epi64(v[q], v[q + 8]);
            }
            for (int c = 0; c < 16; c++)
                _mm_storeu_si128((__m128i *)
                    (pack + (size_t)(cblk + c) * (size_t)stride +
                     (size_t)k), w[c]);
        }
        for (int c = fullcols; c < jb; c++)
            for (int q = 0; q < 16; q++)
                pack[(size_t)c * (size_t)stride + (size_t)(k + q)] =
                    B[(size_t)(k + q) * (size_t)N + (size_t)j0 + (size_t)c];
    }
    for (int64_t k = kfast; k < K; k++)
        for (int c = 0; c < jb; c++)
            pack[(size_t)c * (size_t)stride + (size_t)k] =
                B[(size_t)k * (size_t)N + (size_t)j0 + (size_t)c];
    // Column sums for the scalar int8 zero point. SAD over biased bytes
    // accumulates eight values per lane without widening each byte.
    const __m128i bias = _mm_set1_epi8((char)0x80);
    const __m128i zero = _mm_setzero_si128();
    for (int c = 0; c < jb; c++) {
        const int8_t *col = pack + (size_t)c * (size_t)stride;
        __m128i acc = _mm_setzero_si128();
        int64_t k = 0;
        for (; k + 16 <= K; k += 16) {
            __m128i v = _mm_loadu_si128((const __m128i *)(col + k));
            acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_xor_si128(v, bias), zero));
        }
        int64_t lo = (int64_t)_mm_cvtsi128_si64(acc);
        int64_t hi = (int64_t)_mm_cvtsi128_si64(_mm_srli_si128(acc, 8));
        int64_t sum = lo + hi - 128 * kfast;
        for (; k < K; k++) sum += col[k];
        sumB[c] = (int32_t)sum;
    }

}

typedef struct {
    const int8_t *B;
    int64_t K, N, Kpad, stride, npanels;
    int8_t *pack;
    int32_t *sumB;
} MiPackJob;

static void mi_pack_worker(void *arg, int id) {
    const MiPackJob *j = arg;
    int64_t panel = (int64_t)id;
    int64_t j0 = panel * MI_PANEL;
    int jb = (int)(j->N - j0 < MI_PANEL ? j->N - j0 : MI_PANEL);
    mi_pack_panel(j->B, j->K, j->N, j->Kpad, j->stride, j0, jb,
                  j->pack + (size_t)panel * (size_t)MI_PANEL *
                      (size_t)j->stride,
                  j->sumB + (size_t)panel * (size_t)MI_PANEL);
}

static MiCacheEntry *mi_cache_get(OnnxExec *x, const OnnxTensor *init,
                                  const OtTensor *b, int64_t K, int64_t N,
                                  int64_t Kpad, int64_t stride,
                                  int64_t npanels) {
    const char *off = getenv("KEPLER_MI_CACHE");
    if (off && !strcmp(off, "0")) return NULL;
    MiFastCache *c = (MiFastCache *)x->mi_cache;
    if (!c) {
        c = calloc(1, sizeof *c);
        if (!c) return NULL;
        x->mi_cache = c;
    }
    for (MiCacheEntry *e = c->head; e; e = e->next)
        if (e->key == init->raw && e->K == K && e->N == N)
            return e;
    size_t pack_bytes = (size_t)npanels * (size_t)MI_PANEL * (size_t)stride;
    size_t sum_bytes = (size_t)npanels * (size_t)MI_PANEL * sizeof(int32_t);
    size_t need = pack_bytes + sum_bytes;
    size_t cap_mb = 512;
    const char *cap = getenv("KEPLER_MI_CACHE_MB");
    if (cap && *cap) {
        long v = strtol(cap, NULL, 10);
        if (v >= 0) cap_mb = (size_t)v;
    }
    if (cap_mb && c->bytes + need > cap_mb * 1024 * 1024) return NULL;
    MiCacheEntry *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->key = init->raw;
    e->K = K; e->N = N; e->Kpad = Kpad; e->stride = stride;
    e->npanels = npanels;
    e->pack = malloc(pack_bytes);
    e->sumB = malloc(sum_bytes);
    if (!e->pack || !e->sumB) {
        free(e->pack); free(e->sumB); free(e);
        return NULL;
    }
    MiPackJob pj = {
        .B = (const int8_t *)b->data, .K = K, .N = N, .Kpad = Kpad,
        .stride = stride, .npanels = npanels, .pack = e->pack, .sumB = e->sumB,
    };
    par_run((int)npanels, mi_pack_worker, &pj);
    e->next = c->head;
    c->head = e;
    c->bytes += need;
    return e;
}

static void mi_fast_worker(void *arg, int id) {
    const MiFastJob *j = arg;
    size_t bt = (size_t)id / (size_t)j->npanels;
    int64_t panel = (int64_t)((size_t)id % (size_t)j->npanels);
    int64_t j0 = panel * MI_PANEL;
    int jb = (int)(j->N - j0 < MI_PANEL ? j->N - j0 : MI_PANEL);
    int64_t K = j->K, N = j->N, Kpad = j->Kpad, stride = j->stride;
    const int8_t *B = j->B + j->boff[bt] * (size_t)K * (size_t)N;
    int32_t *O = j->O + bt * (size_t)j->M * (size_t)N;
    int8_t *pack;
    int32_t *sumB;
    if (j->packed) {
        pack = (int8_t *)(j->packed + (size_t)panel * (size_t)MI_PANEL *
                          (size_t)stride);
        sumB = (int32_t *)(j->sumBAll + (size_t)panel * (size_t)MI_PANEL);
    } else {
        pack = j->scratch +
            (size_t)par_tid() * (size_t)MI_PANEL * (size_t)stride;
        sumB = j->sumBscratch + (size_t)par_tid() * MI_PANEL;
        mi_pack_panel(B, K, N, Kpad, stride, j0, jb, pack, sumB);
    }

    const uint8_t *alo_base = j->Alo + bt * (size_t)j->M * (size_t)Kpad;
    const uint8_t *ahi_base = j->Ahi + bt * (size_t)j->M * (size_t)Kpad;
    const int32_t *sumA = j->sumA + bt * (size_t)j->M;
    int64_t M = j->M;
    int64_t azp = j->azp, bz = j->bz;
    int64_t kterm = K * azp * bz;

    for (int64_t i0 = 0; i0 < M; i0 += 4) {
        int ib = (int)(M - i0 < 4 ? M - i0 : 4);
        for (int c = 0; c < jb; c++) {
            const int8_t *bcol = pack + (size_t)c * (size_t)stride;
            int32_t raw[4];
            if (ib == 4) {
                mi_dot4_nibble(
                    alo_base + (size_t)(i0 + 0) * Kpad,
                    ahi_base + (size_t)(i0 + 0) * Kpad,
                    alo_base + (size_t)(i0 + 1) * Kpad,
                    ahi_base + (size_t)(i0 + 1) * Kpad,
                    alo_base + (size_t)(i0 + 2) * Kpad,
                    ahi_base + (size_t)(i0 + 2) * Kpad,
                    alo_base + (size_t)(i0 + 3) * Kpad,
                    ahi_base + (size_t)(i0 + 3) * Kpad,
                    bcol, Kpad, raw);
            } else {
                for (int r = 0; r < ib; r++)
                    raw[r] = mi_dot_nibble(
                        alo_base + (size_t)(i0 + r) * Kpad,
                        ahi_base + (size_t)(i0 + r) * Kpad,
                        bcol, Kpad);
            }
            for (int r = 0; r < ib; r++) {
                int64_t i = i0 + r;
                int64_t v = (int64_t)raw[r] - (int64_t)azp * sumB[c]
                          - (int64_t)bz * sumA[i] + kterm;
                O[(size_t)i * (size_t)N + (size_t)j0 + (size_t)c] = (int32_t)v;
            }
        }
    }
}

// Pack the activation rows into low/high nibble planes once per call.
static int mi_fast_prepare(const uint8_t *A, int64_t M, int64_t K,
                           int64_t Kpad, size_t batches, const size_t *aoff,
                           uint8_t **alo_out, uint8_t **ahi_out,
                           int32_t **suma_out) {
    size_t rows = batches * (size_t)M;
    uint8_t *alo = malloc(rows * (size_t)Kpad + 16);
    uint8_t *ahi = malloc(rows * (size_t)Kpad + 16);
    int32_t *suma = malloc(rows * sizeof(int32_t) + 16);
    if (!alo || !ahi || !suma) {
        free(alo); free(ahi); free(suma);
        return -1;
    }
    const __m128i mask = _mm_set1_epi8(0x0f);
    for (size_t bt = 0; bt < batches; bt++) {
        const uint8_t *src = A + aoff[bt] * (size_t)M * (size_t)K;
        for (int64_t i = 0; i < M; i++) {
            const uint8_t *srow = src + (size_t)i * (size_t)K;
            uint8_t *lrow = alo + (bt * (size_t)M + (size_t)i) * (size_t)Kpad;
            uint8_t *hrow = ahi + (bt * (size_t)M + (size_t)i) * (size_t)Kpad;
            int32_t sum = 0;
            int64_t k = 0;
            for (; k + 16 <= K; k += 16) {
                __m128i v = _mm_loadu_si128((const __m128i *)(srow + k));
                __m128i lo = _mm_and_si128(v, mask);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
                _mm_storeu_si128((__m128i *)(lrow + k), lo);
                _mm_storeu_si128((__m128i *)(hrow + k), hi);
                for (int q = 0; q < 16; q++) sum += srow[k + q];
            }
            for (; k < K; k++) {
                uint8_t v = srow[k];
                lrow[k] = (uint8_t)(v & 0x0f);
                hrow[k] = (uint8_t)(v >> 4);
                sum += v;
            }
            if (K < Kpad) {
                memset(lrow + K, 0, (size_t)(Kpad - K));
                memset(hrow + K, 0, (size_t)(Kpad - K));
            }
            suma[bt * (size_t)M + (size_t)i] = sum;
        }
    }
    *alo_out = alo; *ahi_out = ahi; *suma_out = suma;
    return 0;
}

static int mi_exec_fast(OnnxExec *x, const OnnxTensor *init,
                        const OtTensor *a, const OtTensor *b,
                        const OtTensor *azp, const OtTensor *bzp,
                        int64_t M, int64_t K, int64_t N, size_t batches,
                        const size_t *aoff, const size_t *boff, int32_t *O,
                        char *err, size_t cap) {
    if (a->dtype != ONNX_UINT8 || b->dtype != ONNX_INT8) return 0;
    if ((azp && azp->nelem > 1) || (bzp && bzp->nelem > 1)) return 0;
    int32_t azero = azp && azp->nelem ? ox_zp_at(azp, 0) : 0;
    int32_t bzero = bzp && bzp->nelem ? ox_zp_at(bzp, 0) : 0;
    int64_t Kpad = (K + MI_KSTEP - 1) / MI_KSTEP * MI_KSTEP;
    int64_t stride = Kpad + 16;   // stagger column streams to dodge set conflicts
    int64_t npanels = (N + MI_PANEL - 1) / MI_PANEL;
    int nthr = par_threads();
    uint8_t *alo = NULL, *ahi = NULL;
    int32_t *suma = NULL;
    if (mi_fast_prepare((const uint8_t *)a->data, M, K, Kpad, batches,
                        aoff, &alo, &ahi, &suma)) {
        ox_fail(err, cap, "MatMulInteger: out of memory");
        return -1;
    }
    MiCacheEntry *ce = NULL;
    if (x && init && batches == 1 && boff[0] == 0 && b->ndim == 2)
        ce = mi_cache_get(x, init, b, K, N, Kpad, stride, npanels);
    int8_t *scratch = NULL;
    int32_t *sumB = NULL;
    if (!ce) {
        scratch = malloc((size_t)nthr * MI_PANEL * (size_t)stride + 16);
        sumB = malloc((size_t)nthr * MI_PANEL * sizeof(int32_t) + 16);
        if (!scratch || !sumB) {
            free(alo); free(ahi); free(suma); free(scratch); free(sumB);
            ox_fail(err, cap, "MatMulInteger: out of memory");
            return -1;
        }
    }
    MiFastJob job = {
        .M = M, .K = K, .N = N, .Kpad = Kpad, .stride = stride,
        .npanels = npanels,
        .B = (const int8_t *)b->data, .Alo = alo, .Ahi = ahi,
        .sumA = suma, .azp = azero, .bz = bzero, .O = O, .boff = boff,
        .scratch = scratch, .sumBscratch = sumB,
        .packed = ce ? ce->pack : NULL,
        .sumBAll = ce ? ce->sumB : NULL,
    };
    par_run((int)(batches * (size_t)npanels), mi_fast_worker, &job);
    free(alo); free(ahi); free(suma); free(scratch); free(sumB);
    return 1;
}
#else
void ox_mi_cache_free(OnnxExec *x) { (void)x; }
#endif

int ox_exec_matmulinteger(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *azp = n->n_inputs > 2 && n->inputs[2][0] ? ox_map_find(x, n->inputs[2])->t : NULL;
    const OtTensor *bzp = n->n_inputs > 3 && n->inputs[3][0] ? ox_map_find(x, n->inputs[3])->t : NULL;
    if (a->ndim < 2 || b->ndim < 2) return ox_fail(err, cap, "MatMulInteger rank < 2");
    int64_t M = a->dim[a->ndim - 2], K = a->dim[a->ndim - 1];
    int64_t K2 = b->dim[b->ndim - 2], N = b->dim[b->ndim - 1];
    if (K != K2) return ox_fail(err, cap, "MatMulInteger K mismatch");
    int abd, bbd, bd;
    int64_t od[OX_MAX_DIM];
    if (bcast_batch_dims(a, b, &abd, &bbd, &bd, od, 4, err, cap, "MatMulInteger"))
        return -1;
    od[bd] = M;
    od[bd + 1] = N;
    OtTensor *o = ox_ot_new(ONNX_INT32, bd + 2, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t batches = 1;
    for (int i = 0; i < bd; i++) batches *= (size_t)od[i];

    if (getenv("OX_MI_DEBUG"))
        fprintf(stderr, "[mi] M=%lld K=%lld N=%lld a_u=%d b_u=%d per_col=%d per_row=%d\n",
                (long long)M, (long long)K, (long long)N,
                a->dtype == ONNX_UINT8, b->dtype == ONNX_UINT8,
                bzp && bzp->nelem > 1, azp && azp->nelem > 1);

    const uint8_t *Abase_u = (const uint8_t *)a->data;
    const int8_t  *Abase_s = (const int8_t *)a->data;
    const uint8_t *Bbase_u = (const uint8_t *)b->data;
    int a_u = a->dtype == ONNX_UINT8, b_u = b->dtype == ONNX_UINT8;

    int32_t bzero = 0, azero = 0;
    int per_col = bzp && bzp->nelem > 1;
    int per_row = azp && azp->nelem > 1;
    if (bzp && bzp->nelem) bzero = ox_zp_at(bzp, 0);
    if (azp && azp->nelem) azero = ox_zp_at(azp, 0);
    // Precompute the per-column zero point once; the old inner loop paid a
    // dtype switch per element. Rows are then processed in blocks of MI_IB and
    // columns in blocks of MI_JB, so each B slice is loaded once and reused by
    // MI_IB activation rows instead of being re-streamed per row. Integer dot
    // products are exact, so the blocked order is bit-identical.
    int64_t nblk = (M + MI_IB - 1) / MI_IB;
    int nthreads = par_threads();
    int32_t *acc = malloc((size_t)nthreads * MI_IB * MI_JB * sizeof(int32_t));
    int32_t *rs = malloc((size_t)nthreads * MI_IB * sizeof(int32_t));
    int32_t *bz = NULL;
    size_t *aoff = malloc(batches * sizeof(size_t));
    size_t *boff = malloc(batches * sizeof(size_t));
    if (per_col) {
        bz = malloc((size_t)N * sizeof(int32_t));
        if (bz) for (int64_t j = 0; j < N; j++) bz[j] = ox_zp_at(bzp, (size_t)j);
    }
    if (!acc || !rs || !aoff || !boff || (per_col && !bz)) {
        free(acc); free(rs); free(aoff); free(boff); free(bz); ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }

    for (size_t bt = 0; bt < batches; bt++)
        bcast_batch_offsets(bt, bd, od, a, abd, b, bbd, &aoff[bt], &boff[bt]);

#ifdef MI_SIMD
    const OnnxTensor *binit = (n->n_inputs > 1 && n->inputs[1])
        ? onnx_initializer(x->m, n->inputs[1]) : NULL;
    int fast_rc = mi_exec_fast(x, binit, a, b, azp, bzp, M, K, N, batches,
                               aoff, boff, (int32_t *)o->data, err, cap);
    if (fast_rc < 0) {
        free(acc); free(rs); free(aoff); free(boff); free(bz); ox_ot_release(o);
        return -1;
    }
    if (fast_rc > 0) {
        free(acc); free(rs); free(aoff); free(boff); free(bz);
        if (ox_map_put(x, n->outputs[0], o)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "out of memory");
        }
        return 0;
    }
#endif

    MiJob job = {
        .M = M, .K = K, .N = N,
        .Abase_u = Abase_u, .Abase_s = Abase_s, .Bbase_u = Bbase_u,
        .a_u = a_u, .b_u = b_u, .per_col = per_col, .per_row = per_row,
        .azp = azp, .azero = azero, .bzero = bzero, .bz = bz,
        .O = (int32_t *)o->data, .batches = batches, .nblk = nblk,
        .aoff = aoff, .boff = boff, .acc = acc, .rs = rs,
    };
    par_run((int)(batches * (size_t)nblk), mi_worker, &job);

    free(acc); free(rs); free(aoff); free(boff); free(bz);
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- dynamic quantize -----------------------------------------------------

int ox_exec_dynquant(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->dtype != ONNX_FLOAT) return ox_fail(err, cap, "DynamicQuantizeLinear expects f32");
    float mn = INFINITY, mx = -INFINITY;
    int nt = par_threads();
    int par = a->nelem >= 65536 && nt > 1 && nt <= 8;
    float pmn[8], pmx[8];
    if (par) {
        DqJob j = { .a = fp(a), .n = a->nelem, .mn = pmn, .mx = pmx };
        par_run(nt, dq_minmax_worker, &j);
        for (int t = 0; t < nt; t++) {
            if (pmn[t] < mn) mn = pmn[t];
            if (pmx[t] > mx) mx = pmx[t];
        }
    } else {
        for (size_t i = 0; i < a->nelem; i++) {
            float v = fp(a)[i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
    if (mn > 0) mn = 0;
    if (mx < 0) mx = 0;
    float scale = (mx - mn) / 255.0f;
    float zp = nearbyintf(-mn / scale);
    if (zp < 0) zp = 0;
    if (zp > 255) zp = 255;
    if (!(scale > 0)) scale = 1.0f;       // constant input

    OtTensor *oy = ox_ot_new(ONNX_UINT8, a->ndim, a->dim);
    int64_t one[1] = {1};
    OtTensor *os = ox_ot_new(ONNX_FLOAT, 1, one);
    OtTensor *oz = ox_ot_new(ONNX_UINT8, 1, one);
    if (!oy || !os || !oz) {
        ox_ot_release(oy); ox_ot_release(os); ox_ot_release(oz);
        return ox_fail(err, cap, "out of memory");
    }
    uint8_t *y = oy->data;
    if (par) {
        DqJob j = { .a = fp(a), .y = y, .n = a->nelem,
                    .scale = scale, .zp = zp };
        par_run(nt, dq_quant_worker, &j);
    } else {
        for (size_t i = 0; i < a->nelem; i++) {
            float q = nearbyintf(fp(a)[i] / scale) + zp;  // ties to even, like ORT
            y[i] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
        }
    }
    fw(os)[0] = scale;
    ((uint8_t *)oz->data)[0] = (uint8_t)zp;
    if (ox_map_put(x, n->outputs[0], oy) || ox_map_put(x, n->outputs[1], os) ||
        ox_map_put(x, n->outputs[2], oz)) {
        ox_ot_release(oy); ox_ot_release(os); ox_ot_release(oz);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- DynamicQuantizeLSTM --------------------------------------------------
//
// com.microsoft::DynamicQuantizeLSTM with forward direction. The weights are
// transposed relative to the standard LSTM: W is [1,input,4H], R is
// [1,hidden,4H], both quantized per output column (or per tensor), while the
// activations are dynamically quantized to uint8 per GEMM. Matching that
// arithmetic (including the global per-step hidden-state quantization) is what
// keeps the native decoder within rounding distance of onnxruntime.

typedef struct {
    const OtTensor *scale;
    const OtTensor *zp;
    int64_t ndir, ncol;
    int per_channel;
} DqlQParams;

static int dql_qparams(const OtTensor *scale, const OtTensor *zp,
                       int64_t ndir, int64_t ncol, const char *what,
                       DqlQParams *q, char *err, size_t cap) {
    if (!scale || scale->dtype != ONNX_FLOAT)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: %s scale must be float", what);
    if (!zp || (zp->dtype != ONNX_INT8 && zp->dtype != ONNX_UINT8))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: %s zero point must be int8/uint8", what);
    int per = 0;
    if (scale->ndim == 2) {
        if (scale->dim[0] != ndir || scale->dim[1] != ncol)
            return ox_fail(err, cap, "DynamicQuantizeLSTM: %s scale shape mismatch", what);
        per = 1;
    } else if (scale->ndim == 1) {
        if (scale->dim[0] != ndir)
            return ox_fail(err, cap, "DynamicQuantizeLSTM: %s scale shape mismatch", what);
    } else {
        return ox_fail(err, cap, "DynamicQuantizeLSTM: %s scale rank %d unsupported",
                       what, scale->ndim);
    }
    if (zp->ndim != scale->ndim)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: %s zero point shape mismatch", what);
    for (int i = 0; i < scale->ndim; i++)
        if (zp->dim[i] != scale->dim[i])
            return ox_fail(err, cap, "DynamicQuantizeLSTM: %s zero point shape mismatch", what);
    q->scale = scale;
    q->zp = zp;
    q->ndir = ndir;
    q->ncol = ncol;
    q->per_channel = per;
    return 0;
}

static void dql_params_row(const DqlQParams *q, int64_t dir,
                           float *scale, int32_t *zp, int64_t ncol) {
    const float *sc = q->scale->data;
    for (int64_t j = 0; j < ncol; j++) {
        size_t ix = q->per_channel ? (size_t)(dir * q->ncol + j) : (size_t)dir;
        scale[j] = sc[ix];
        zp[j] = ox_zp_at(q->zp, ix);
    }
}

// Dynamically quantize the activation block to uint8 the way ORT does for a
// quantized GEMM: min/max over the whole block, zero included, round-half-even
// zero point and per-element rounding.
static void dql_quant_u8(const float *a, size_t n, uint8_t *q,
                         float *scale_out, int *zp_out) {
    if (n == 0) { *scale_out = 1.0f; *zp_out = 0; return; }
    float mn = INFINITY, mx = -INFINITY;
    for (size_t i = 0; i < n; i++) {
        float v = a[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (mn > 0) mn = 0;
    if (mx < 0) mx = 0;
    float scale = mx == mn ? 1.0f : (mx - mn) / 255.0f;
    float zf = nearbyintf(-mn / scale);
    if (zf < 0) zf = 0;
    if (zf > 255) zf = 255;
    int zp = (int)zf;
    for (size_t i = 0; i < n; i++) {
        float v = nearbyintf(a[i] / scale) + (float)zp;
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        q[i] = (uint8_t)v;
    }
    *scale_out = scale;
    *zp_out = zp;
}

// out[j] (+)= (sum_k (qa[k]-azp)*(w[k,j]-wzp[j])) * ascale * wscale[j].
// The integer accumulation is exact, matching a quantized GEMM kernel.
static void dql_gemm_row(const uint8_t *qrow, int azp, float ascale,
                         const OtTensor *w, int64_t K, int64_t N,
                         const float *wscale, const int32_t *wzp,
                         int32_t *acc, float *out, int add) {
    memset(acc, 0, (size_t)N * sizeof *acc);
    if (w->dtype == ONNX_INT8) {
        const int8_t *wd = w->data;
        for (int64_t k = 0; k < K; k++) {
            int a = (int)qrow[k] - azp;
            if (!a) continue;
            const int8_t *wr = wd + (size_t)k * (size_t)N;
            for (int64_t j = 0; j < N; j++)
                acc[j] += a * ((int32_t)wr[j] - wzp[j]);
        }
    } else {
        const uint8_t *wd = w->data;
        for (int64_t k = 0; k < K; k++) {
            int a = (int)qrow[k] - azp;
            if (!a) continue;
            const uint8_t *wr = wd + (size_t)k * (size_t)N;
            for (int64_t j = 0; j < N; j++)
                acc[j] += a * ((int32_t)wr[j] - wzp[j]);
        }
    }
    for (int64_t j = 0; j < N; j++) {
        float v = (float)acc[j] * (ascale * wscale[j]);
        out[j] = add ? out[j] + v : v;
    }
}

static const OtTensor *dql_input(OnnxExec *x, const OnnxNode *n, int idx) {
    if (idx < 0 || idx >= n->n_inputs || !n->inputs[idx] || !n->inputs[idx][0])
        return NULL;
    Entry *e = ox_map_find(x, n->inputs[idx]);
    return e ? e->t : NULL;
}

static void dql_emit(OnnxExec *x, const OnnxNode *n, int idx, OtTensor **t,
                     int *failed) {
    const char *name = idx < n->n_outputs ? n->outputs[idx] : NULL;
    if (!name || !*name) { ox_ot_release(*t); *t = NULL; return; }
    if (ox_map_put(x, name, *t)) { ox_ot_release(*t); *t = NULL; *failed = 1; return; }
    *t = NULL;
}

int ox_exec_dynamic_quantize_lstm(OnnxExec *x, const OnnxNode *n,
                                  char *err, size_t cap) {
    const OtTensor *X = dql_input(x, n, 0);
    const OtTensor *W = dql_input(x, n, 1);
    const OtTensor *R = dql_input(x, n, 2);
    const OtTensor *B = dql_input(x, n, 3);
    const OtTensor *lens_t = dql_input(x, n, 4);
    const OtTensor *ih_t = dql_input(x, n, 5);
    const OtTensor *ic_t = dql_input(x, n, 6);
    const OtTensor *P = dql_input(x, n, 7);
    const OtTensor *ws_t = dql_input(x, n, 8);
    const OtTensor *wz_t = dql_input(x, n, 9);
    const OtTensor *rs_t = dql_input(x, n, 10);
    const OtTensor *rz_t = dql_input(x, n, 11);

    if (!X || !W || !R || !ws_t || !wz_t || !rs_t || !rz_t)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: missing required input");
    if (X->dtype != ONNX_FLOAT || X->ndim != 3)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: X must be float32 rank 3");
    if (W->ndim != 3 || R->ndim != 3 ||
        (W->dtype != ONNX_INT8 && W->dtype != ONNX_UINT8) ||
        (R->dtype != ONNX_INT8 && R->dtype != ONNX_UINT8))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: W/R must be quantized rank 3");
    const OnnxAttr *dir = onnx_attr(n, "direction");
    if (dir && dir->s && *dir->s && strcmp(dir->s, "forward"))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: direction '%s' unsupported",
                       dir->s);
    int64_t layout = 0;
    ox_attr_i(n, "layout", &layout);
    if (layout != 0)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: layout %lld unsupported",
                       (long long)layout);
    if (P)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: peephole P unsupported");

    int64_t hidden = 0;
    if (!ox_attr_i(n, "hidden_size", &hidden) || hidden <= 0)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: hidden_size missing");
    int64_t input_forget = 0, clip = 0;
    ox_attr_i(n, "input_forget", &input_forget);
    ox_attr_i(n, "clip", &clip);

    int64_t ndir = W->dim[0];
    int64_t N = 4 * hidden;
    if (ndir != 1 || R->dim[0] != 1)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: only forward single-direction is implemented");
    int64_t seq = X->dim[0], batch = X->dim[1], input = X->dim[2];
    if (W->dim[1] != input || W->dim[2] != N ||
        R->dim[1] != hidden || R->dim[2] != N)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: W/R shape does not match X/hidden_size");
    if (B && (B->dtype != ONNX_FLOAT || B->ndim != 2 ||
              B->dim[0] != ndir || B->dim[1] != 2 * N))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: B must be float32 [1,8H]");
    if (ih_t && (ih_t->dtype != ONNX_FLOAT || ih_t->ndim != 3 ||
                 ih_t->dim[0] != ndir || ih_t->dim[1] != batch ||
                 ih_t->dim[2] != hidden))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: initial_h shape mismatch");
    if (ic_t && (ic_t->dtype != ONNX_FLOAT || ic_t->ndim != 3 ||
                 ic_t->dim[0] != ndir || ic_t->dim[1] != batch ||
                 ic_t->dim[2] != hidden))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: initial_c shape mismatch");

    DqlQParams wp, rp;
    if (dql_qparams(ws_t, wz_t, ndir, N, "W", &wp, err, cap) ||
        dql_qparams(rs_t, rz_t, ndir, N, "R", &rp, err, cap))
        return -1;

    int64_t y4[4] = { seq, 1, batch, hidden };
    int64_t y3[3] = { 1, batch, hidden };
    OtTensor *oy = ox_ot_new(ONNX_FLOAT, 4, y4);
    OtTensor *oh = ox_ot_new(ONNX_FLOAT, 3, y3);
    OtTensor *oc = ox_ot_new(ONNX_FLOAT, 3, y3);
    if (!oy || !oh || !oc) {
        ox_ot_release(oy); ox_ot_release(oh); ox_ot_release(oc);
        return ox_fail(err, cap, "out of memory");
    }

    int *lens = NULL, *maxseq = NULL;
    float *h = NULL, *c = NULL, *fh = NULL, *fc = NULL;
    float *bias = NULL, *wscale = NULL, *rscale = NULL, *pre = NULL;
    int32_t *wzp = NULL, *rzp = NULL, *acc = NULL;
    uint8_t *qa = NULL, *qh = NULL;
    int rc = -1;
    int failed_emit = 0;

    if (batch > 0) {
        lens = malloc((size_t)batch * sizeof *lens);
        h = calloc((size_t)batch * (size_t)hidden, sizeof *h);
        c = calloc((size_t)batch * (size_t)hidden, sizeof *c);
        fh = calloc((size_t)batch * (size_t)hidden, sizeof *fh);
        fc = calloc((size_t)batch * (size_t)hidden, sizeof *fc);
        qh = malloc((size_t)batch * (size_t)hidden);
        if (!lens || !h || !c || !fh || !fc || !qh) goto oom;
        if (ih_t) memcpy(h, ih_t->data, (size_t)batch * (size_t)hidden * sizeof(float));
        if (ic_t) memcpy(c, ic_t->data, (size_t)batch * (size_t)hidden * sizeof(float));
        int64_t max_len = 0;
        for (int64_t b = 0; b < batch; b++) {
            int64_t l = seq;
            if (lens_t) {
                if ((lens_t->dtype != ONNX_INT32 && lens_t->dtype != ONNX_INT64) ||
                    lens_t->ndim != 1 || lens_t->dim[0] != batch) {
                    ox_fail(err, cap, "DynamicQuantizeLSTM: sequence_lens shape mismatch");
                    goto done;
                }
                l = ox_i64_at(lens_t, (size_t)b);
            }
            if (l < 0 || l > seq) {
                ox_fail(err, cap, "DynamicQuantizeLSTM: sequence_lens out of range");
                goto done;
            }
            lens[b] = (int)l;
            if (l > max_len) max_len = l;
        }
        if (max_len == 0) { rc = 0; goto done; }
        maxseq = malloc(sizeof *maxseq);
        if (!maxseq) goto oom;
        *maxseq = (int)max_len;

        bias = calloc((size_t)N, sizeof *bias);
        wscale = malloc((size_t)N * sizeof *wscale);
        rscale = malloc((size_t)N * sizeof *rscale);
        wzp = malloc((size_t)N * sizeof *wzp);
        rzp = malloc((size_t)N * sizeof *rzp);
        pre = malloc((size_t)N * sizeof *pre);
        acc = malloc((size_t)N * sizeof *acc);
        size_t total_rows = (size_t)max_len * (size_t)batch;
        qa = malloc(total_rows * (size_t)input);
        if (!bias || !wscale || !rscale || !wzp || !rzp || !pre || !acc || !qa)
            goto oom;
        if (B) {
            const float *bd = B->data;
            for (int64_t j = 0; j < N; j++) bias[j] = bd[j] + bd[N + j];
        }
        dql_params_row(&wp, 0, wscale, wzp, N);
        dql_params_row(&rp, 0, rscale, rzp, N);

        float xscale;
        int xzp;
        dql_quant_u8(X->data, total_rows * (size_t)input, qa, &xscale, &xzp);

        for (int64_t step = 0; step < max_len; step++) {
            float hscale;
            int hzp;
            dql_quant_u8(h, (size_t)batch * (size_t)hidden, qh, &hscale, &hzp);
            for (int64_t b = 0; b < batch; b++) {
                if (step >= lens[b]) {
                    memset(h + (size_t)b * (size_t)hidden, 0,
                           (size_t)hidden * sizeof(float));
                    continue;
                }
                const uint8_t *qxr = qa + ((size_t)step * (size_t)batch + (size_t)b) *
                                          (size_t)input;
                dql_gemm_row(qxr, xzp, xscale, W, input, N, wscale, wzp,
                             acc, pre, 0);
                dql_gemm_row(qh + (size_t)b * (size_t)hidden, hzp, hscale,
                             R, hidden, N, rscale, rzp, acc, pre, 1);
                for (int64_t j = 0; j < N; j++) pre[j] += bias[j];

                float *cprev = c + (size_t)b * (size_t)hidden;
                float *hrow = h + (size_t)b * (size_t)hidden;
                for (int64_t i = 0; i < hidden; i++) {
                    float pi = pre[i], po = pre[hidden + i];
                    float pf = pre[2 * hidden + i], pc = pre[3 * hidden + i];
                    if (clip > 0) {
                        float cl = (float)clip;
                        if (pi < -cl) pi = -cl; else if (pi > cl) pi = cl;
                        if (po < -cl) po = -cl; else if (po > cl) po = cl;
                        if (pf < -cl) pf = -cl; else if (pf > cl) pf = cl;
                        if (pc < -cl) pc = -cl; else if (pc > cl) pc = cl;
                    }
                    float gi = 1.0f / (1.0f + expf(-pi));
                    float go = 1.0f / (1.0f + expf(-po));
                    float gf = input_forget ? (1.0f - gi)
                                            : 1.0f / (1.0f + expf(-pf));
                    float gg = tanhf(pc);
                    float cv = gf * cprev[i] + gi * gg;
                    float hv = go * tanhf(cv);
                    cprev[i] = cv;
                    hrow[i] = hv;
                }
                float *yrow = (float *)oy->data +
                    (((size_t)step * (size_t)batch + (size_t)b) * (size_t)hidden);
                memcpy(yrow, hrow, (size_t)hidden * sizeof(float));
                if (step + 1 == lens[b]) {
                    memcpy(fh + (size_t)b * (size_t)hidden, hrow,
                           (size_t)hidden * sizeof(float));
                    memcpy(fc + (size_t)b * (size_t)hidden, cprev,
                           (size_t)hidden * sizeof(float));
                }
            }
        }
        memcpy(oh->data, fh, (size_t)batch * (size_t)hidden * sizeof(float));
        memcpy(oc->data, fc, (size_t)batch * (size_t)hidden * sizeof(float));
    }
    rc = 0;

done:
    free(lens); free(maxseq); free(h); free(c); free(fh); free(fc);
    free(bias); free(wscale); free(rscale); free(pre);
    free(wzp); free(rzp); free(acc); free(qa); free(qh);
    if (rc != 0) {
        ox_ot_release(oy); ox_ot_release(oh); ox_ot_release(oc);
        return -1;
    }
    dql_emit(x, n, 0, &oy, &failed_emit);
    dql_emit(x, n, 1, &oh, &failed_emit);
    dql_emit(x, n, 2, &oc, &failed_emit);
    if (failed_emit) return ox_fail(err, cap, "out of memory");
    return 0;
oom:
    ox_fail(err, cap, "out of memory");
    goto done;
}

// ---- LSTM (standard ONNX) -------------------------------------------------
//
// Forward, single-direction, layout 0. The streaming GigaAM decoder uses it
// with one input step and explicit initial h/c carried between calls.
int ox_exec_lstm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *X = dql_input(x, n, 0);
    const OtTensor *W = dql_input(x, n, 1);
    const OtTensor *R = dql_input(x, n, 2);
    const OtTensor *B = dql_input(x, n, 3);
    const OtTensor *lens_t = dql_input(x, n, 4);
    const OtTensor *ih_t = dql_input(x, n, 5);
    const OtTensor *ic_t = dql_input(x, n, 6);
    const OtTensor *P = dql_input(x, n, 7);

    if (!X || !W || !R)
        return ox_fail(err, cap, "LSTM: missing required input");
    if (X->dtype != ONNX_FLOAT || X->ndim != 3)
        return ox_fail(err, cap, "LSTM: X must be float32 rank 3");
    if (W->dtype != ONNX_FLOAT || R->dtype != ONNX_FLOAT ||
        W->ndim != 3 || R->ndim != 3)
        return ox_fail(err, cap, "LSTM: W/R must be float32 rank 3");
    const OnnxAttr *dir = onnx_attr(n, "direction");
    if (dir && dir->s && *dir->s && strcmp(dir->s, "forward"))
        return ox_fail(err, cap, "LSTM: direction '%s' unsupported", dir->s);
    if (onnx_attr(n, "activations"))
        return ox_fail(err, cap, "LSTM: custom activations unsupported");
    int64_t layout = 0;
    ox_attr_i(n, "layout", &layout);
    if (layout != 0)
        return ox_fail(err, cap, "LSTM: layout %lld unsupported", (long long)layout);
    if (P)
        return ox_fail(err, cap, "LSTM: peephole P unsupported");
    int64_t hidden = 0;
    if (!ox_attr_i(n, "hidden_size", &hidden) || hidden <= 0)
        return ox_fail(err, cap, "LSTM: hidden_size missing");
    int64_t clip = 0;
    ox_attr_i(n, "clip", &clip);

    int64_t ndir = W->dim[0];
    int64_t N = 4 * hidden;
    if (ndir != 1 || R->dim[0] != 1)
        return ox_fail(err, cap, "LSTM: only forward single-direction is implemented");
    int64_t seq = X->dim[0], batch = X->dim[1], input = X->dim[2];
    if (seq < 0 || batch < 0 || input < 0)
        return ox_fail(err, cap, "LSTM: negative X dimension");
    if (W->dim[1] != N || W->dim[2] != input ||
        R->dim[1] != N || R->dim[2] != hidden)
        return ox_fail(err, cap, "LSTM: W/R shape does not match X/hidden_size");
    if (B && (B->dtype != ONNX_FLOAT || B->ndim != 2 ||
              B->dim[0] != ndir || B->dim[1] != 2 * N))
        return ox_fail(err, cap, "LSTM: B must be float32 [1,8H]");
    if (lens_t && ((lens_t->dtype != ONNX_INT32 && lens_t->dtype != ONNX_INT64) ||
                   lens_t->ndim != 1 || lens_t->dim[0] != batch))
        return ox_fail(err, cap, "LSTM: sequence_lens shape mismatch");
    if (ih_t && (ih_t->dtype != ONNX_FLOAT || ih_t->ndim != 3 ||
                 ih_t->dim[0] != ndir || ih_t->dim[1] != batch ||
                 ih_t->dim[2] != hidden))
        return ox_fail(err, cap, "LSTM: initial_h shape mismatch");
    if (ic_t && (ic_t->dtype != ONNX_FLOAT || ic_t->ndim != 3 ||
                 ic_t->dim[0] != ndir || ic_t->dim[1] != batch ||
                 ic_t->dim[2] != hidden))
        return ox_fail(err, cap, "LSTM: initial_c shape mismatch");

    int64_t yd[4] = { seq, 1, batch, hidden };
    int64_t hd[3] = { 1, batch, hidden };
    OtTensor *oy = ox_ot_new(ONNX_FLOAT, 4, yd);
    OtTensor *oh = ox_ot_new(ONNX_FLOAT, 3, hd);
    OtTensor *oc = ox_ot_new(ONNX_FLOAT, 3, hd);
    if (!oy || !oh || !oc) {
        ox_ot_release(oy); ox_ot_release(oh); ox_ot_release(oc);
        return ox_fail(err, cap, "out of memory");
    }

    float *h = NULL, *c = NULL;
    const float *wd = W->data, *rd = R->data;
    const float *bd = B ? B->data : NULL;
    int rc = -1, failed_emit = 0;
    if (batch > 0 && hidden > 0) {
        h = calloc((size_t)batch * (size_t)hidden, sizeof *h);
        c = calloc((size_t)batch * (size_t)hidden, sizeof *c);
        float *pre = malloc((size_t)N * sizeof *pre);
        if (!h || !c || !pre) { free(pre); ox_fail(err, cap, "out of memory"); goto done; }
        if (ih_t) memcpy(h, ih_t->data, (size_t)batch * (size_t)hidden * sizeof(float));
        if (ic_t) memcpy(c, ic_t->data, (size_t)batch * (size_t)hidden * sizeof(float));
        for (int64_t step = 0; step < seq; step++) {
            for (int64_t b = 0; b < batch; b++) {
                if (lens_t && (int64_t)ox_i64_at(lens_t, (size_t)b) <= step) {
                    memset(h + (size_t)b * (size_t)hidden, 0,
                           (size_t)hidden * sizeof(float));
                    memset(c + (size_t)b * (size_t)hidden, 0,
                           (size_t)hidden * sizeof(float));
                    continue;
                }
                const float *xr = (const float *)X->data +
                    (((size_t)step * (size_t)batch + (size_t)b) * (size_t)input);
                float *hrow = h + (size_t)b * (size_t)hidden;
                float *crow = c + (size_t)b * (size_t)hidden;
                for (int64_t j = 0; j < N; j++) {
                    float acc = bd ? bd[j] + bd[N + j] : 0.0f;
                    const float *wj = wd + (size_t)j * (size_t)input;
                    for (int64_t k = 0; k < input; k++) acc += xr[k] * wj[k];
                    const float *rj = rd + (size_t)j * (size_t)hidden;
                    for (int64_t k = 0; k < hidden; k++) acc += hrow[k] * rj[k];
                    pre[j] = acc;
                }
                for (int64_t i = 0; i < hidden; i++) {
                    float pi = pre[i], po = pre[hidden + i];
                    float pf = pre[2 * hidden + i], pc = pre[3 * hidden + i];
                    if (clip > 0) {
                        float cl = (float)clip;
                        if (pi < -cl) pi = -cl; else if (pi > cl) pi = cl;
                        if (po < -cl) po = -cl; else if (po > cl) po = cl;
                        if (pf < -cl) pf = -cl; else if (pf > cl) pf = cl;
                        if (pc < -cl) pc = -cl; else if (pc > cl) pc = cl;
                    }
                    float gi = 1.0f / (1.0f + expf(-pi));
                    float go = 1.0f / (1.0f + expf(-po));
                    float gf = 1.0f / (1.0f + expf(-pf));
                    float gg = tanhf(pc);
                    float cv = gf * crow[i] + gi * gg;
                    float hv = go * tanhf(cv);
                    crow[i] = cv;
                    hrow[i] = hv;
                }
                float *yrow = (float *)oy->data +
                    (((size_t)step * (size_t)batch + (size_t)b) * (size_t)hidden);
                memcpy(yrow, hrow, (size_t)hidden * sizeof(float));
            }
        }
        memcpy(oh->data, h, (size_t)batch * (size_t)hidden * sizeof(float));
        memcpy(oc->data, c, (size_t)batch * (size_t)hidden * sizeof(float));
        free(pre);
    }
    rc = 0;

done:
    free(h); free(c);
    if (rc != 0) {
        ox_ot_release(oy); ox_ot_release(oh); ox_ot_release(oc);
        return -1;
    }
    dql_emit(x, n, 0, &oy, &failed_emit);
    dql_emit(x, n, 1, &oh, &failed_emit);
    dql_emit(x, n, 2, &oc, &failed_emit);
    if (failed_emit) return ox_fail(err, cap, "out of memory");
    return 0;
}

// ---- conv -----------------------------------------------------------------

// Shared Conv/ConvTranspose 1-D attributes with their ONNX defaults.
void ox_conv_attrs(const OnnxNode *n, int64_t *group, int64_t *stride,
                       int64_t *dil, int64_t *p0, int64_t *p1) {
    *group = 1; *stride = 1; *dil = 1; *p0 = 0; *p1 = 0;
    ox_attr_i(n, "group", group);
    const OnnxAttr *st = onnx_attr(n, "strides");
    if (st && st->n_ints) *stride = st->ints[0];
    const OnnxAttr *dl = onnx_attr(n, "dilations");
    if (dl && dl->n_ints) *dil = dl->ints[0];
    const OnnxAttr *pd = onnx_attr(n, "pads");
    if (pd && pd->n_ints) {
        *p0 = pd->ints[0];
        *p1 = pd->n_ints > 1 ? pd->ints[1] : *p0;
    }
}

// Vectorised Conv1d for the common stride=1, dilation=1 case. The input is
// copied into a zero-padded [N][C][L + p0 + p1] plane once, so every output
// window is a contiguous load and no boundary branch sits in the inner loop.
// Output positions are processed eight at a time with AVX; each output channel
// is an independent work item for par_run (the output channels of a depthwise
// layer map one-to-one to the input channels).
typedef struct {
    const float *Ap;      // padded input [N][C][Lp]
    const float *W;
    const float *bias;
    float *O;
    int64_t N, C, M, Cg, K, Lout, Lp, mg;
} ConvFastJob;

#ifdef KLLM_HAVE_AVX_KERNELS
__attribute__((target("avx")))
static void conv_avx_channel(const ConvFastJob *j, int64_t nn, int64_t m,
                             int64_t g) {
    const float *Wm = j->W + (size_t)m * (size_t)j->Cg * (size_t)j->K;
    const float *base = j->Ap +
        ((size_t)nn * (size_t)j->C + (size_t)g * (size_t)j->Cg) * (size_t)j->Lp;
    float *Or = j->O + ((size_t)nn * (size_t)j->M + (size_t)m) * (size_t)j->Lout;
    const float bv = j->bias ? j->bias[m] : 0.0f;
    int64_t l = 0;
    for (; l + 7 < j->Lout; l += 8) {
        __m256 acc0 = _mm256_set1_ps(bv);
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (int64_t c = 0; c < j->Cg; c++) {
            const float *Ac = base + (size_t)c * (size_t)j->Lp + (size_t)l;
            const float *Wc = Wm + (size_t)c * (size_t)j->K;
            int64_t k = 0;
            for (; k + 3 < j->K; k += 4) {
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(
                    _mm256_loadu_ps(Ac + k), _mm256_set1_ps(Wc[k])));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(
                    _mm256_loadu_ps(Ac + k + 1), _mm256_set1_ps(Wc[k + 1])));
                acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(
                    _mm256_loadu_ps(Ac + k + 2), _mm256_set1_ps(Wc[k + 2])));
                acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(
                    _mm256_loadu_ps(Ac + k + 3), _mm256_set1_ps(Wc[k + 3])));
            }
            for (; k < j->K; k++) {
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(
                    _mm256_loadu_ps(Ac + k), _mm256_set1_ps(Wc[k])));
            }
        }
        __m256 r = _mm256_add_ps(_mm256_add_ps(acc0, acc1),
                                 _mm256_add_ps(acc2, acc3));
        _mm256_storeu_ps(Or + l, r);
    }
    for (; l < j->Lout; l++) {
        float acc = bv;
        for (int64_t c = 0; c < j->Cg; c++) {
            const float *Ac = base + (size_t)c * (size_t)j->Lp + (size_t)l;
            const float *Wc = Wm + (size_t)c * (size_t)j->K;
            for (int64_t k = 0; k < j->K; k++) acc += Ac[k] * Wc[k];
        }
        Or[l] = acc;
    }
}

static void conv_avx_worker(void *arg, int task) {
    const ConvFastJob *j = arg;
    int64_t m = task;
    int64_t g = m / j->mg;
    for (int64_t nn = 0; nn < j->N; nn++)
        conv_avx_channel(j, nn, m, g);
}
#endif

int ox_exec_conv(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *w = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *bias = n->n_inputs > 2 && n->inputs[2][0]
                           ? ox_map_find(x, n->inputs[2])->t : NULL;
    if (a->ndim != 3) return ox_fail(err, cap, "conv: only Conv1d (rank 3) is implemented");
    int64_t N = a->dim[0], C = a->dim[1], L = a->dim[2];
    int64_t M = w->dim[0], Cg = w->dim[1], K = w->dim[2];
    int64_t group, stride, dil, p0, p1;
    ox_conv_attrs(n, &group, &stride, &dil, &p0, &p1);
    if (C != Cg * group) return ox_fail(err, cap, "conv: C=%lld != %lld*%lld",
                                     (long long)C, (long long)Cg, (long long)group);
    int64_t Lout = (L + p0 + p1 - dil * (K - 1) - 1) / stride + 1;
    if (Lout <= 0) return ox_fail(err, cap, "conv: empty output");
    int64_t od[3] = { N, M, Lout };
    OtTensor *o = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    float *O = o->data;
    const float *A = a->data, *W = w->data;
    int64_t mg = M / group;
    int used_fast = 0;
#ifdef KLLM_HAVE_AVX_KERNELS
    if (stride == 1 && dil == 1 && p0 >= 0 && p1 >= 0 &&
        qf_isa_at_least(QF_ISA_AVX) && N > 0 && C > 0 && M > 0 && Cg > 0 &&
        K > 0 && L > 0) {
        // Dense conv (group=1) is a matrix product over the im2col window:
        // W [M, C*K] * im2col [C*K, Lout]. The window rows are just shifted
        // copies of each input channel, so building them is memset+memcpy and
        // the packed GEMM runs close to AVX peak.
        double work = (double)N * (double)M * (double)Cg * (double)K * (double)Lout;
        if (group == 1 && work >= 200000.0) {
            // Pad the output columns to the GEMM's 16-column panel so the
            // remainder never falls back to the scalar tail kernel.
            int64_t Lpad = (Lout + 15) & ~(int64_t)15;
            size_t CK = (size_t)C * (size_t)K;
            float *Bmat = malloc(CK * (size_t)Lpad * sizeof *Bmat);
            float *Tout = Lpad != Lout ? malloc((size_t)M * (size_t)Lpad * sizeof *Tout) : NULL;
            if (Bmat && (Lpad == Lout || Tout)) {
                for (int64_t nn = 0; nn < N; nn++) {
                    for (int64_t c = 0; c < C; c++) {
                        const float *src = A + ((size_t)nn * (size_t)C +
                                               (size_t)c) * (size_t)L;
                        for (int64_t k = 0; k < K; k++) {
                            float *row = Bmat + ((size_t)c * (size_t)K +
                                                (size_t)k) * (size_t)Lpad;
                            int64_t s = p0 - k;
                            int64_t l0 = s > 0 ? s : 0;
                            int64_t l1 = s + L < Lout ? s + L : Lout;
                            if (l1 <= l0) {
                                memset(row, 0, (size_t)Lpad * sizeof *row);
                            } else {
                                if (l0 > 0)
                                    memset(row, 0, (size_t)l0 * sizeof *row);
                                memcpy(row + l0, src + (l0 - s),
                                       (size_t)(l1 - l0) * sizeof *row);
                                if (l1 < Lpad)
                                    memset(row + l1, 0,
                                           (size_t)(Lpad - l1) * sizeof *row);
                            }
                        }
                    }
                    float *On = O + (size_t)nn * (size_t)M * (size_t)Lout;
                    float *Dst = Lpad != Lout ? Tout : On;
                    gemm_f32_nn_fast(W, (int)M, (int)CK, Bmat, (int)Lpad, Dst);
                    const float *bv = bias ? fp(bias) : NULL;
                    for (int64_t m = 0; m < M; m++) {
                        float *orow = On + (size_t)m * (size_t)Lout;
                        const float *drow = Dst + (size_t)m * (size_t)Lpad;
                        if (Lpad != Lout) memcpy(orow, drow, (size_t)Lout * sizeof *orow);
                        if (bv) {
                            float b = bv[m];
                            for (int64_t l = 0; l < Lout; l++) orow[l] += b;
                        }
                    }
                }
                used_fast = 1;
            }
            free(Bmat);
            free(Tout);
        }
        if (!used_fast) {
            int64_t Lp = L + p0 + p1;
            float *Ap = calloc((size_t)N * (size_t)C * (size_t)Lp, sizeof *Ap);
            if (Ap) {
                for (int64_t nn = 0; nn < N; nn++)
                    for (int64_t c = 0; c < C; c++) {
                        const float *src = A + ((size_t)nn * (size_t)C + (size_t)c) * (size_t)L;
                        float *dst = Ap + (((size_t)nn * (size_t)C + (size_t)c) *
                                           (size_t)Lp + (size_t)p0);
                        memcpy(dst, src, (size_t)L * sizeof *dst);
                    }
                ConvFastJob j = { Ap, W, bias ? fp(bias) : NULL, O,
                                  N, C, M, Cg, K, Lout, Lp, mg };
                if (work >= 200000.0) {
                    par_run((int)M, conv_avx_worker, &j);
                } else {
                    for (int64_t m = 0; m < M; m++) conv_avx_worker(&j, (int)m);
                }
                free(Ap);
                used_fast = 1;
            }
        }
    }
#endif
    if (!used_fast) {
        for (int64_t nn = 0; nn < N; nn++)
            for (int64_t m = 0; m < M; m++) {
                int64_t g = m / mg;
                const float *Wm = W + (size_t)m * (size_t)Cg * (size_t)K;
                for (int64_t l = 0; l < Lout; l++) {
                    float acc = bias ? fp(bias)[m] : 0.0f;
                    for (int64_t c = 0; c < Cg; c++) {
                        const float *Ac = A + ((size_t)nn * (size_t)C +
                                               (size_t)(g * Cg + c)) * (size_t)L;
                        const float *Wc = Wm + (size_t)c * (size_t)K;
                        for (int64_t k = 0; k < K; k++) {
                            int64_t pos = l * stride - p0 + k * dil;
                            if (pos >= 0 && pos < L) acc += Ac[pos] * Wc[k];
                        }
                    }
                    O[((size_t)nn * (size_t)M + (size_t)m) * (size_t)Lout + (size_t)l] = acc;
                }
            }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- convtranspose -------------------------------------------------------

int ox_exec_convt(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *w = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *bias = n->n_inputs > 2 && n->inputs[2][0]
                           ? ox_map_find(x, n->inputs[2])->t : NULL;
    if (a->ndim != 3 || w->ndim != 3)
        return ox_fail(err, cap, "ConvTranspose: only ConvTranspose1d is implemented");
    int64_t N = a->dim[0], Cin = a->dim[1], L = a->dim[2];
    int64_t Cg = w->dim[0], mg = w->dim[1], K = w->dim[2];
    int64_t group, stride, dil, p0, p1, opad = 0;
    ox_conv_attrs(n, &group, &stride, &dil, &p0, &p1);
    const OnnxAttr *op = onnx_attr(n, "output_padding");
    if (op && op->n_ints) opad = op->ints[0];
    if (Cin != Cg * group) return ox_fail(err, cap, "ConvTranspose: C mismatch");
    int64_t M = mg * group;
    int64_t Lout = (L - 1) * stride - p0 - p1 + dil * (K - 1) + opad + 1;
    if (Lout <= 0) return ox_fail(err, cap, "ConvTranspose: empty output");
    int64_t od[3] = { N, M, Lout };
    OtTensor *o = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    float *O = o->data;
    const float *A = a->data, *W = w->data;
    for (int64_t nn = 0; nn < N; nn++)
        for (int64_t m = 0; m < M; m++)
            for (int64_t l = 0; l < Lout; l++)
                O[((size_t)nn * (size_t)M + (size_t)m) * (size_t)Lout + (size_t)l] =
                    bias ? fp(bias)[m] : 0.0f;
    for (int64_t nn = 0; nn < N; nn++)
        for (int64_t ci = 0; ci < Cin; ci++) {
            int64_t g = ci / Cg;
            const float *Ac = A + ((size_t)nn * (size_t)Cin + (size_t)ci) * (size_t)L;
            for (int64_t l = 0; l < L; l++) {
                float av = Ac[l];
                if (!av) continue;
                for (int64_t co = 0; co < mg; co++) {
                    const float *Wc = W + (((size_t)ci * (size_t)mg + (size_t)co) *
                                           (size_t)K);
                    float *Oc = O + ((size_t)nn * (size_t)M +
                                     (size_t)(g * mg + co)) * (size_t)Lout;
                    for (int64_t k = 0; k < K; k++) {
                        int64_t pos = l * stride - p0 + k * dil;
                        if (pos >= 0 && pos < Lout) Oc[pos] += av * Wc[k];
                    }
                }
            }
        }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- layernorm / random --------------------------------------------------

int ox_exec_layer_norm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *g = n->n_inputs > 1 && n->inputs[1][0]
                        ? ox_map_find(x, n->inputs[1])->t : NULL;
    const OtTensor *b = n->n_inputs > 2 && n->inputs[2][0]
                        ? ox_map_find(x, n->inputs[2])->t : NULL;
    int64_t axis = -1;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return ox_fail(err, cap, "LayerNormalization: bad axis");
    double eps = 1e-5;
    const OnnxAttr *ea = onnx_attr(n, "epsilon");
    if (ea) eps = ea->f;
    size_t outer = 1, D = 1;
    for (int i = 0; i < (int)axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis; i < a->ndim; i++) D *= (size_t)a->dim[i];
    OtTensor *o = ox_ot_new(ONNX_FLOAT, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    const BackendOps *bo = backend_ops_find("cpu");
    if (!bo) {
        ox_ot_release(o);
        return ox_fail(err, cap, "backend ops 'cpu' unavailable");
    }
    if (outer > 0x7fffffff || D > 0x7fffffff ||
        bo->layernorm_f64(fw(o), fp(a), g ? fp(g) : NULL, b ? fp(b) : NULL,
                          (int)outer, (int)D, eps,
                          g ? g->nelem : 0, b ? b->nelem : 0) != 0) {
        ox_ot_release(o);
        return ox_fail(err, cap, "layernorm: invalid shape or out of memory");
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// VITS-style sampling. The graph has no seed attribute, so use a fixed local
// stream: the same text produces the same waveform, which is what a dictation
// voice should do anyway. Box-Muller over a xorshift stream.
int ox_exec_random_normal_like(OnnxExec *x, const OnnxNode *n,
                                   char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->ndim > OX_MAX_DIM) return ox_fail(err, cap, "RandomNormalLike: rank too high");
    OtTensor *o = ox_ot_new(ONNX_FLOAT, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    double mean = 0, scale = 1;
    const OnnxAttr *ma = onnx_attr(n, "mean");
    if (ma) mean = ma->f;
    const OnnxAttr *sa = onnx_attr(n, "scale");
    if (sa) scale = sa->f;
    uint64_t st = 0x9E3779B97F4A7C15ull;
    for (const char *p = n->name ? n->name : ""; *p; p++)
        st = st * 1099511628211ull ^ (unsigned char)*p;
    for (size_t i = 0; i < o->nelem; i += 2) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        double u1 = ((st >> 11) + 1) / 9007199254740992.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        double u2 = ((st >> 11) + 1) / 9007199254740992.0;
        double r = sqrt(-2.0 * log(u1));
        fw(o)[i] = (float)(mean + scale * r * cos(2.0 * M_PI * u2));
        if (i + 1 < o->nelem)
            fw(o)[i + 1] = (float)(mean + scale * r * sin(2.0 * M_PI * u2));
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- logical (CPU) --------------------------------------------------------

int ox_exec_logical(OnnxExec *x, const OnnxNode *n, int is_and,
                        char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    int64_t od[OX_MAX_DIM];
    int nd;
    if (ox_bcast_dims(a, b, od, &nd)) return ox_fail(err, cap, "shape mismatch");
    OtTensor *o = ox_ot_new(ONNX_BOOL, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM];
    ox_bcast_strides(a, od, nd, sa);
    ox_bcast_strides(b, od, nd, sb);
    size_t total = 1;
    for (int i = 0; i < nd; i++) total *= (size_t)od[i];
    size_t ia = 0, ib = 0;
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < total; k++) {
        int av = ((const uint8_t *)a->data)[ia] != 0;
        int bv = ((const uint8_t *)b->data)[ib] != 0;
        ((uint8_t *)o->data)[k] = is_and ? (av && bv) : (av || bv);
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < od[d]) { ia += sa[d]; ib += sb[d]; break; }
            idx[d] = 0;
            ia -= sa[d] * (od[d] - 1);
            ib -= sb[d] * (od[d] - 1);
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

