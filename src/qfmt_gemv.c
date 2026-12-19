// qfmt_gemv.c — CPU quantized GEMV: fused dots, int8 x q8_K paths,
// batched prefill and the shared worker pool. Split out of qfmt.c.
#include "qfmt_internal.h"

// ---------------------------------------------------------- thread pool
//
// One shared pool for the CPU path. Every qf_gemv_cpu call splits its output
// rows across the workers (the caller is worker 0), so a 2B model uses all
// cores instead of pinning one.

typedef struct {
    const QTensor *t;
    const float *x;
    float *y;
    const int8_t *X;    // quantised activation rows for the batched kernel
    const float *S;     // per-row int8 scales
    const int32_t *U;   // per-row block sums
    const float *FS;    // per-row float sums
    int nthr;
    int B;              // >1 while a batched GEMV is running
    int isa;            // 0 = SSE, 1 = AVX1 float pairing, 2 = AVX2
    pthread_mutex_t mu;
    pthread_cond_t cv;
    unsigned gen;
    int done;
} GemvPool;

static GemvPool g_pool;
static pthread_t g_workers[8];
static int g_pool_n = 1;        // threads including the caller
static int g_pool_started;

// Fused quantized dot: dequantise a row and multiply by x in one pass, so the
// CPU path never materialises a K-float scratch row per weight row. The CPU
// profile showed gemv at 98% of a token, almost all of it this decode+dot.
//
// On x86 the integer weights are paired with a per-32-block int16 copy of x
// (built once per GEMV, reused by every row) and dotted with SSE4.1
// _mm_madd_epi16: 8 MACs per instruction with negligible precision loss,
// which matters because qf_gemv_cpu is the reference the GPU tests compare to.

#if QF_HAVE_SIMD
QF_SSE41 static int hsum_epi32(__m128i a) {
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1));
    return _mm_cvtsi128_si32(a);
}
// Two accumulators break the 5-cycle pmaddwd latency chain; one accumulator
// serialised every block (4 dependent madds = 20 cycles instead of ~4).
QF_SSE41 static int dot_i8_16(const int8_t *q, const int16_t *xq, int n) {
    __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i q0 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(q + i)));
        __m128i q1 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(q + i + 8)));
        a0 = _mm_add_epi32(a0, _mm_madd_epi16(q0, _mm_loadu_si128((const __m128i *)(xq + i))));
        a1 = _mm_add_epi32(a1, _mm_madd_epi16(q1, _mm_loadu_si128((const __m128i *)(xq + i + 8))));
    }
    for (; i < n; i += 8) {
        __m128i q0 = _mm_cvtepi8_epi16(_mm_loadl_epi64((const __m128i *)(q + i)));
        a0 = _mm_add_epi32(a0, _mm_madd_epi16(q0, _mm_loadu_si128((const __m128i *)(xq + i))));
    }
    return hsum_epi32(_mm_add_epi32(a0, a1));
}
QF_SSE41 static int dot_u8_16(const uint8_t *q, const int16_t *xq, int n) {
    __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i q0 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(q + i)));
        __m128i q1 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(q + i + 8)));
        a0 = _mm_add_epi32(a0, _mm_madd_epi16(q0, _mm_loadu_si128((const __m128i *)(xq + i))));
        a1 = _mm_add_epi32(a1, _mm_madd_epi16(q1, _mm_loadu_si128((const __m128i *)(xq + i + 8))));
    }
    for (; i < n; i += 8) {
        __m128i q0 = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(q + i)));
        a0 = _mm_add_epi32(a0, _mm_madd_epi16(q0, _mm_loadu_si128((const __m128i *)(xq + i))));
    }
    return hsum_epi32(_mm_add_epi32(a0, a1));
}

// Safe dot of a nibble-packed 16-byte block: low nibbles pair with xl[0..15]
// and high nibbles with xh[0..15]. Returns the integer dot; the caller scales
// it (and applies the -8/min correction) in float.
QF_SSE41 static int dot_q4_16(const uint8_t *qb, const int16_t *xl, const int16_t *xh) {
    __m128i q = _mm_loadu_si128((const __m128i *)qb);
    __m128i lo = _mm_and_si128(q, _mm_set1_epi8(0x0f));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0f));
    __m128i a0 = _mm_madd_epi16(_mm_cvtepu8_epi16(lo),
                                _mm_loadu_si128((const __m128i *)xl));
    __m128i a1 = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_unpackhi_epi64(lo, lo)),
                                _mm_loadu_si128((const __m128i *)(xl + 8)));
    __m128i b0 = _mm_madd_epi16(_mm_cvtepu8_epi16(hi),
                                _mm_loadu_si128((const __m128i *)xh));
    __m128i b1 = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_unpackhi_epi64(hi, hi)),
                                _mm_loadu_si128((const __m128i *)(xh + 8)));
    return hsum_epi32(_mm_add_epi32(_mm_add_epi32(a0, a1), _mm_add_epi32(b0, b1)));
}


// --- int8 activation path (maddubs: 16 MAC/instruction) ---------------------
// Weights are unsigned where the format is affine (Q4/Q4_K/Q5_K, 0..15/31).
// Signed formats (Q6_K/Q8_0) use abs/sign so maddubs never overflows int16:
// |abs(q)| <= 128 and |sign(q)*x| <= 127, so a pairwise sum is <= 32512.
// These return a 4-lane i32 vector; the row keeps a float vector accumulator
// and reduces once at the end, instead of horizontally summing every block.
QF_SSE41 static __m128i vq4_16(const uint8_t *qb, const int8_t *xl, const int8_t *xh) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128i q = _mm_loadu_si128((const __m128i *)qb);
    __m128i lo = _mm_and_si128(q, _mm_set1_epi8(0x0f));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0f));
    __m128i p0 = _mm_maddubs_epi16(lo, _mm_loadu_si128((const __m128i *)xl));
    __m128i p1 = _mm_maddubs_epi16(hi, _mm_loadu_si128((const __m128i *)xh));
    return _mm_add_epi32(_mm_madd_epi16(p0, ones), _mm_madd_epi16(p1, ones));
}
QF_SSE41 static __m128i vu8i8_32(const uint8_t *q, const int8_t *x) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128i p0 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i *)q),
                                   _mm_loadu_si128((const __m128i *)x));
    __m128i p1 = _mm_maddubs_epi16(_mm_loadu_si128((const __m128i *)(q + 16)),
                                   _mm_loadu_si128((const __m128i *)(x + 16)));
    return _mm_add_epi32(_mm_madd_epi16(p0, ones), _mm_madd_epi16(p1, ones));
}
QF_SSE41 static __m128i vi8i8_16(const int8_t *q, const int8_t *x) {
    __m128i qv = _mm_loadu_si128((const __m128i *)q);
    __m128i xv = _mm_loadu_si128((const __m128i *)x);
    return _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(qv), _mm_sign_epi8(xv, qv)),
                          _mm_set1_epi16(1));
}
QF_SSE41 static __m128i vi8i8_32(const int8_t *q, const int8_t *x) {
    const __m128i ones = _mm_set1_epi16(1);
    __m128i q0 = _mm_loadu_si128((const __m128i *)q);
    __m128i q1 = _mm_loadu_si128((const __m128i *)(q + 16));
    __m128i p0 = _mm_maddubs_epi16(_mm_abs_epi8(q0),
                                   _mm_sign_epi8(_mm_loadu_si128((const __m128i *)x), q0));
    __m128i p1 = _mm_maddubs_epi16(_mm_abs_epi8(q1),
                                   _mm_sign_epi8(_mm_loadu_si128((const __m128i *)(x + 16)), q1));
    return _mm_add_epi32(_mm_madd_epi16(p0, ones), _mm_madd_epi16(p1, ones));
}
QF_SSE41 static float hsum_ps(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

static int16_t *g_xq;
static float   *g_xs, *g_xsum;
static int      g_xq_cap, g_xs_cap, g_xnb;
static int      g_xq_ok;
static float    g_htbl[65536];
static int      g_htbl_ready;
static int8_t  *g_x8;          // x quantised to int8 per 32-block
static float   *g_x8s;         // its per-block scale
static int32_t *g_x8sum;       // per-16-block int sum (for the affine term)
static int      g_x8_cap, g_x8s_cap, g_x8_ok;
static int      g_use8;        // int8 fast path (0 = exact int16 reference)
// llama-style q8_K activation: one scale per 256 values, int8 quants and the
// per-16 sums the Q4_K/Q5_K min term needs. Accumulated in int32, scaled once
// per 256. Used only for the K-quants, which store a 256-value superblock.
static int8_t  *g_k8;
static float   *g_k8d;
static int16_t *g_k8b32;       // per-32 group sums (Q4_K/Q5_K min term)
static int      g_k8_cap, g_k8d_cap, g_k8b32_cap, g_k8_ok;
static int      g_use_k8;
static int      g_actK, g_actB, g_actK8;   // set by qf_act_prep
// Prepares are only valid until any plain GEMV rewrites the shared buffers.
static unsigned g_actGen, g_actStamp;

// fp16 -> fp32 lookup used on the hot per-block scale path; qf_half2float has
// branches, and a GEMV calls it tens of millions of times per token.
static inline float sc2f(uint16_t h) {
#if QF_HAVE_SIMD
    if (g_htbl_ready) return g_htbl[h];
#endif
    return qf_half2float(h);
}

// Quantise x to int16 per 32-value block, exactly like ggml quantises x to
// int8 for its integer dot, but with 15-bit precision so the reference stays
// accurate. Also keep the block's float sum for the affine (m) term.
static void xq_build(const float *x, int K) {
    int nb = (K + 31) / 32;
    // Pad by 32 int16: the SSE dot loads 8 values at a time, so the final
    // 16-wide block reads a little past K. Zero padding keeps the maths exact.
    if (g_xq_cap < K + 32) {
        int16_t *p = realloc(g_xq, (size_t)(K + 32) * 2);
        if (!p) { g_xq_ok = 0; return; }
        g_xq = p; g_xq_cap = K + 32;
    }
    if (g_xs_cap < nb) {
        float *pa = realloc(g_xs, (size_t)nb * 4);
        if (!pa) { g_xs = NULL; g_xs_cap = 0; g_xq_ok = 0; return; }
        g_xs = pa;
        float *pb = realloc(g_xsum, (size_t)nb * 4);
        if (!pb) { g_xsum = NULL; g_xs_cap = 0; g_xq_ok = 0; return; }
        g_xsum = pb;
        g_xs_cap = nb;
    }
    if (g_x8_cap < K + 16) {
        int8_t *p8 = realloc(g_x8, (size_t)K + 16);
        if (!p8) { g_x8_ok = 0; }
        else { g_x8 = p8; g_x8_cap = K + 16; }
    }
    if (g_x8s_cap < nb) {
        float *p = realloc(g_x8s, (size_t)nb * 4);
        int32_t *q = realloc(g_x8sum, (size_t)nb * 2 * 4);
        if (!p || !q) { free(p); free(q); g_x8s = NULL; g_x8sum = NULL; g_x8s_cap = 0; g_x8_ok = 0; }
        else { g_x8s = p; g_x8sum = q; g_x8s_cap = nb; }
    }
    int can8 = g_x8 && g_x8s && g_x8sum;
    for (int blk = 0; blk < nb; blk++) {
        int i0 = blk * 32, n = K - i0 < 32 ? K - i0 : 32;
        float amax = 0, sum = 0;
        for (int i = 0; i < n; i++) { float v = x[i0 + i]; sum += v; float a = fabsf(v); if (a > amax) amax = a; }
        float d = amax / 32767.0f;
        if (!(d > 0)) d = 1.0f;
        float inv = 1.0f / d;
        float d8 = amax / 127.0f;
        if (!(d8 > 0)) d8 = 1.0f;
        float inv8 = 1.0f / d8;
        int32_t s0 = 0, s1 = 0;
        for (int i = 0; i < n; i++) {
            float t = x[i0 + i] * inv;
            int q = (int)(t + (t >= 0 ? 0.5f : -0.5f));
            if (q > 32767) q = 32767; else if (q < -32768) q = -32768;
            g_xq[i0 + i] = (int16_t)q;

            if (can8) {
                float u = x[i0 + i] * inv8;
                int q8 = (int)(u + (u >= 0 ? 0.5f : -0.5f));
                if (q8 > 127) q8 = 127; else if (q8 < -127) q8 = -127;
                g_x8[i0 + i] = (int8_t)q8;
                if (i < 16) s0 += q8; else s1 += q8;
            }
        }
        if (can8) {
            if (n < 32) { memset(g_x8 + i0, 0, (size_t)(32 - n)); s1 = 0; }
            g_x8s[blk] = d8;
            g_x8sum[2 * blk] = s0; g_x8sum[2 * blk + 1] = s1;
        }
        g_xs[blk] = d; g_xsum[blk] = sum;
    }
    if (can8) { memset(g_x8 + K, 0, 16); g_x8_ok = 1; }
    g_xnb = nb;
    g_xq_ok = 1;
}

// Quantise x to q8_K: one int8 scale per 256-value superblock, plus the sum of
// every 16-value group (bsums). ggml's K-quant dot does exactly this, so the
// integer weight scales can be applied with one madd per block and the float
// scale applied once per 256 instead of once per 32.
static void kq_build(const float *x, int K) {
    const int nsb = K / 256;
    if (nsb <= 0) { g_k8_ok = 0; return; }
    if (g_k8_cap < K + 16) {
        int8_t *p = realloc(g_k8, (size_t)K + 16);
        if (!p) { g_k8_ok = 0; return; }
        g_k8 = p; g_k8_cap = K + 16;
    }
    if (g_k8d_cap < nsb) {
        float *p = realloc(g_k8d, (size_t)nsb * 4);
        if (!p) { g_k8_ok = 0; return; }
        g_k8d = p; g_k8d_cap = nsb;
    }
    if (g_k8b32_cap < nsb * 8) {
        int16_t *p = realloc(g_k8b32, (size_t)nsb * 8 * 2);
        if (!p) { g_k8_ok = 0; return; }
        g_k8b32 = p; g_k8b32_cap = nsb * 8;
    }
    for (int s = 0; s < nsb; s++) {
        const float *xb = x + (size_t)s * 256;
        float amax = 0;
        for (int i = 0; i < 256; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
        float d = amax / 127.0f;
        if (!(d > 0)) d = 1.0f;
        float inv = 1.0f / d;
        int32_t bs[8];
        for (int g = 0; g < 8; g++) bs[g] = 0;
        for (int i = 0; i < 256; i++) {
            float u = xb[i] * inv;
            int q = (int)(u + (u >= 0 ? 0.5f : -0.5f));
            if (q > 127) q = 127; else if (q < -127) q = -127;
            g_k8[(size_t)s * 256 + i] = (int8_t)q;
            bs[i >> 5] += q;
        }
        g_k8d[s] = d;
        for (int b = 0; b < 8; b++) g_k8b32[(size_t)s * 8 + b] = (int16_t)bs[b];
    }
    memset(g_k8 + K, 0, 16);
    g_k8_ok = 1;
}
#else
static int g_xq_ok;
#endif

static float row_dot_fused(const QTensor *t, int row, const float *x) {
    const int K = t->K;
    if (t->fmt == QF_F32) {
        const float *r = t->f32 + (size_t)row * K;
        float a = 0;
        for (int i = 0; i < K; i++) a += r[i] * x[i];
        return a;
    }
    const uint16_t *sh = t->sc + (size_t)row * t->nb;
    const uint16_t *mh = t->mn ? t->mn + (size_t)row * t->nb : NULL;
    float acc = 0;
    if (t->fmt == QF_Q4) {
        const uint8_t *q = t->q + (size_t)row * t->nb * 16;
#if QF_HAVE_SIMD
        if (g_xq_ok) {
            float a = 0;
            for (int b = 0; b < t->nb; b++) {
                int id = dot_q4_16(q + b * 16, g_xq + b * 32, g_xq + b * 32 + 16);
                a += sc2f(sh[b]) * (g_xs[b] * (float)id - 8.0f * g_xsum[b]);
            }
            return a;
        }
#endif
        for (int b = 0; b < t->nb; b++) {
            float s = sc2f(sh[b]);
            const uint8_t *qb = q + b * 16;
            const float *xb = x + b * 32;
            float a = 0;
            for (int i = 0; i < 16; i++) {
                a += (float)((int)(qb[i] & 0xf) - 8) * xb[i];
                a += (float)((int)(qb[i] >> 4) - 8) * xb[i + 16];
            }
            acc += s * a;
        }
    } else if (t->fmt == QF_Q4K) {
        const uint8_t *q = t->q + (size_t)row * t->nb * 16;
#if QF_HAVE_SIMD
        if (g_xq_ok) {
            float a = 0;
            for (int b = 0; b < t->nb; b++) {
                int id = dot_q4_16(q + b * 16, g_xq + b * 32, g_xq + b * 32 + 16);
                a += sc2f(sh[b]) * g_xs[b] * (float)id
                   + sc2f(mh[b]) * g_xsum[b];
            }
            return a;
        }
#endif
        for (int b = 0; b < t->nb; b++) {
            float s = sc2f(sh[b]), m = sc2f(mh[b]);
            const uint8_t *qb = q + b * 16;
            const float *xb = x + b * 32;
            float a = 0, sx = 0;
            for (int i = 0; i < 16; i++) {
                a += (float)(qb[i] & 0xf) * xb[i];
                a += (float)(qb[i] >> 4) * xb[i + 16];
                sx += xb[i] + xb[i + 16];
            }
            acc += s * a + m * sx;
        }
    } else if (t->fmt == QF_Q5K) {
        const uint8_t *q = t->q + (size_t)row * K;
#if QF_HAVE_SIMD
        if (g_xq_ok) {
            float a = 0;
            for (int b = 0; b < t->nb; b++)
                a += sc2f(sh[b]) * g_xs[b] * (float)dot_u8_16(q + b * 32, g_xq + b * 32, 32)
                   + sc2f(mh[b]) * g_xsum[b];
            return a;
        }
#endif
        for (int b = 0; b < t->nb; b++) {
            float s = sc2f(sh[b]), m = sc2f(mh[b]);
            const uint8_t *qb = q + b * 32;
            const float *xb = x + b * 32;
            float a = 0, sx = 0;
            for (int i = 0; i < 32; i++) { a += (float)qb[i] * xb[i]; sx += xb[i]; }
            acc += s * a + m * sx;
        }
    } else if (t->fmt == QF_Q6K) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
#if QF_HAVE_SIMD
        if (g_xq_ok) {
            float a = 0;
            for (int b = 0; b < t->nb; b++)
                a += sc2f(sh[b]) * g_xs[b / 2] * (float)dot_i8_16(q + b * 16, g_xq + b * 16, 16);
            return a;
        }
#endif
        for (int b = 0; b < t->nb; b++) {
            float s = sc2f(sh[b]);
            const int8_t *qb = q + b * 16;
            const float *xb = x + b * 16;
            float a = 0;
            for (int i = 0; i < 16; i++) a += (float)qb[i] * xb[i];
            acc += s * a;
        }
    } else if (t->fmt == QF_Q8) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
#if QF_HAVE_SIMD
        if (g_xq_ok) {
            float a = 0;
            for (int b = 0; b < t->nb; b++)
                a += sc2f(sh[b]) * g_xs[b] * (float)dot_i8_16(q + b * 32, g_xq + b * 32, 32);
            return a;
        }
#endif
        for (int b = 0; b < t->nb; b++) {
            float s = sc2f(sh[b]);
            const int8_t *qb = q + b * 32;
            const float *xb = x + b * 32;
            float a = 0;
            for (int i = 0; i < 32; i++) a += (float)qb[i] * xb[i];
            acc += s * a;
        }
    }
    return acc;
}


// int8-activation fused dot. Same formulas as row_dot_fused, but the 32-value
// blocks go through maddubs (16 MAC/instruction) and the row accumulates in a
// float vector, reducing once per row. Used for generation; the int16 path
// below stays available as qf_gemv_cpu_ref and is what the tests compare to.
QF_SSE41 static float row_dot8(const QTensor *t, int row) {
    const int K = t->K;
    const float *sh = t->scf ? t->scf + (size_t)row * t->nb : NULL;
    const float *mh = t->mnf ? t->mnf + (size_t)row * t->nb : NULL;
    const int8_t *x = g_x8;
    // Two independent vector accumulators: one addps dependency chain made
    // the loop latency-bound on Ivy Bridge (addps latency 3, throughput 1).
    // Alternating blocks lets the scheduler overlap them; the scalar min
    // terms already use two chains for the same reason.
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    float accs0 = 0, accs1 = 0;      // affine/min terms, two chains
    if (t->fmt == QF_Q4) {
        const uint8_t *q = t->q + (size_t)row * t->nb * 16;
        for (int b = 0; b < t->nb; b++) {
            float s = sh[b];
            __m128i v = vq4_16(q + b * 16, x + b * 32, x + b * 32 + 16);
            __m128 tacc = _mm_mul_ps(_mm_cvtepi32_ps(v), _mm_set1_ps(s * g_x8s[b]));
            if (b & 1) acc1 = _mm_add_ps(acc1, tacc);
            else       acc0 = _mm_add_ps(acc0, tacc);
            if (b & 1) accs1 -= 8.0f * s * g_xsum[b];
            else       accs0 -= 8.0f * s * g_xsum[b];
        }
    } else if (t->fmt == QF_Q4K) {
        // One nibble-packed 16-byte block (weights 0..15 lo, 16..31 hi) at
        // scale sh[b]: low nibbles pair with x[0..15], high with x[16..31].
        const uint8_t *q = t->q + (size_t)row * t->nb * 16;
        for (int b = 0; b < t->nb; b++) {
            float s = sh[b];
            __m128i v = vq4_16(q + b * 16, x + b * 32, x + b * 32 + 16);
            __m128 tacc = _mm_mul_ps(_mm_cvtepi32_ps(v), _mm_set1_ps(s * g_x8s[b]));
            if (b & 1) acc1 = _mm_add_ps(acc1, tacc);
            else       acc0 = _mm_add_ps(acc0, tacc);
            float m = mh[b] * g_xsum[b];
            if (b & 1) accs1 += m; else accs0 += m;
        }
    } else if (t->fmt == QF_Q5K) {
        const uint8_t *q = t->q + (size_t)row * K;
        for (int b = 0; b < t->nb; b++) {
            float s = sh[b];
            __m128i v = vu8i8_32(q + b * 32, x + b * 32);
            __m128 tacc = _mm_mul_ps(_mm_cvtepi32_ps(v), _mm_set1_ps(s * g_x8s[b]));
            if (b & 1) acc1 = _mm_add_ps(acc1, tacc);
            else       acc0 = _mm_add_ps(acc0, tacc);
            float m = mh[b] * g_xsum[b];
            if (b & 1) accs1 += m; else accs0 += m;
        }
    } else if (t->fmt == QF_Q6K) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (int b = 0; b < t->nb; b++) {
            __m128i v = vi8i8_16(q + b * 16, x + b * 16);
            __m128 tacc = _mm_mul_ps(_mm_cvtepi32_ps(v),
                                     _mm_set1_ps(sh[b] * g_x8s[b / 2]));
            if (b & 1) acc1 = _mm_add_ps(acc1, tacc);
            else       acc0 = _mm_add_ps(acc0, tacc);
        }
    } else if (t->fmt == QF_Q8) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (int b = 0; b < t->nb; b++) {
            __m128i v = vi8i8_32(q + b * 32, x + b * 32);
            __m128 tacc = _mm_mul_ps(_mm_cvtepi32_ps(v),
                                     _mm_set1_ps(sh[b] * g_x8s[b]));
            if (b & 1) acc1 = _mm_add_ps(acc1, tacc);
            else       acc0 = _mm_add_ps(acc0, tacc);
        }
    }
    return hsum_ps(_mm_add_ps(acc0, acc1)) + accs0 + accs1;
}

// --- integer-scale (q8_K / 256) dot for the K-quants -----------------------
// Identical maths to ggml's vec_dot_q*_K_q8_K: integer MACs accumulate within
// one 256-value superblock, then a single float multiply applies d_w*d_act
// (and -dmin_w*m for the affine min term). The K-quant subscales are applied
// inside madd_epi16, so there is no float work per 32-value block. SSE4.1 is
// the baseline; integer accumulation is exact, so the result is bit-identical
// on every ISA.
QF_SSE41 static float row_dot8k(const QTensor *t, int row) {
    const int K = t->K, nb = t->nb, nsb = K / 256;
    const int8_t *x = g_k8;
    const int8_t *ksc = t->ksc + (size_t)row * nb;
    const int8_t *km  = t->km ? t->km + (size_t)row * nb : NULL;
    const float  *kd  = t->kdf + (size_t)row * nsb;
    const float  *kdm = t->kdmf ? t->kdmf + (size_t)row * nsb : NULL;
    // Four-lane float accumulators: each 256-value superblock converts its
    // integer sum vector to float and applies one scalar scale. No horizontal
    // reduction inside the row, so the only hsum is once per output element.
    __m128 facc = _mm_setzero_ps(), macc = _mm_setzero_ps();
    if (t->fmt == QF_Q6K) {
        const int8_t *q = (const int8_t *)(t->q + (size_t)row * K);
        for (int s = 0; s < nsb; s++) {
            const int8_t *qb = q + (size_t)s * 256, *xb = x + (size_t)s * 256;
            const int8_t *sc = ksc + (size_t)s * 16;
            __m128i ia = _mm_setzero_si128();
            for (int g = 0; g < 16; g++) {
                __m128i qv = _mm_loadu_si128((const __m128i *)(qb + g * 16));
                __m128i xv = _mm_loadu_si128((const __m128i *)(xb + g * 16));
                __m128i p = _mm_maddubs_epi16(_mm_abs_epi8(qv), _mm_sign_epi8(xv, qv));
                ia = _mm_add_epi32(ia, _mm_madd_epi16(p, _mm_set1_epi16(sc[g])));
            }
            facc = _mm_add_ps(facc, _mm_mul_ps(_mm_set1_ps(g_k8d[s] * kd[s]),
                                               _mm_cvtepi32_ps(ia)));
        }
        return hsum_ps(facc);
    }
    // Q4_K and Q5_K: 8 sub-blocks of 32 per 256; the min term is integer too.
    const int isq4 = (t->fmt == QF_Q4K);
    const uint8_t *q = t->q + (size_t)row * (isq4 ? (size_t)nb * 16 : (size_t)K);
    for (int s = 0; s < nsb; s++) {
        const int8_t *xb = x + (size_t)s * 256;
        const int8_t *sc = ksc + (size_t)s * 8;
        const int8_t *mn = km + (size_t)s * 8;
        __m128i ia = _mm_setzero_si128();
        for (int b = 0; b < 8; b++) {
            const int8_t *x32 = xb + b * 32;
            __m128i p;
            if (isq4) {
                __m128i qv = _mm_loadu_si128((const __m128i *)(q + ((size_t)s * 8 + b) * 16));
                __m128i lo = _mm_and_si128(qv, _mm_set1_epi8(0x0f));
                __m128i hi = _mm_and_si128(_mm_srli_epi16(qv, 4), _mm_set1_epi8(0x0f));
                p = _mm_add_epi16(_mm_maddubs_epi16(lo, _mm_loadu_si128((const __m128i *)x32)),
                                  _mm_maddubs_epi16(hi, _mm_loadu_si128((const __m128i *)(x32 + 16))));
            } else {
                const uint8_t *q32 = q + ((size_t)s * 8 + b) * 32;
                p = _mm_add_epi16(_mm_maddubs_epi16(_mm_loadu_si128((const __m128i *)q32),
                                                    _mm_loadu_si128((const __m128i *)x32)),
                                  _mm_maddubs_epi16(_mm_loadu_si128((const __m128i *)(q32 + 16)),
                                                    _mm_loadu_si128((const __m128i *)(x32 + 16))));
            }
            ia = _mm_add_epi32(ia, _mm_madd_epi16(p, _mm_set1_epi16(sc[b])));
        }
        facc = _mm_add_ps(facc, _mm_mul_ps(_mm_set1_ps(g_k8d[s] * kd[s]),
                                           _mm_cvtepi32_ps(ia)));
        __m128i mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(mn)));
        __m128i b32  = _mm_loadu_si128((const __m128i *)(g_k8b32 + (size_t)s * 8));
        __m128i prod = _mm_madd_epi16(mins, b32);
        macc = _mm_add_ps(macc, _mm_mul_ps(_mm_set1_ps(g_k8d[s] * kdm[s]),
                                           _mm_cvtepi32_ps(prod)));
    }
    return hsum_ps(_mm_sub_ps(facc, macc));
}

// Batched twin: decode each weight block once, run the identical per-row
// integer accumulation. Per-row result is bitwise equal to row_dot8k.
QF_SSE41 static inline __attribute__((always_inline))
void row_dot8k_bn(const QTensor *t, int row, const int B,
                  const int8_t *X, const float *KD, const int16_t *B32, float *yrow) {
    const int K = t->K, nb = t->nb, nsb = K / 256, M = t->M;
    const int8_t *ksc = t->ksc + (size_t)row * nb;
    const int8_t *km  = t->km ? t->km + (size_t)row * nb : NULL;
    const float  *kd  = t->kdf + (size_t)row * nsb;
    const float  *kdm = t->kdmf ? t->kdmf + (size_t)row * nsb : NULL;
    const size_t xs = (size_t)K + 16, bs = (size_t)nsb * 8;
    __m128i ia[QF_GEMV_MAXB];
    __m128 facc[QF_GEMV_MAXB], macc[QF_GEMV_MAXB];
    for (int j = 0; j < B; j++) {
        ia[j] = _mm_setzero_si128();
        facc[j] = macc[j] = _mm_setzero_ps();
    }
    if (t->fmt == QF_Q6K) {
        const int8_t *q = (const int8_t *)(t->q + (size_t)row * K);
        for (int s = 0; s < nsb; s++) {
            for (int j = 0; j < B; j++) ia[j] = _mm_setzero_si128();
            const int8_t *qb = q + (size_t)s * 256;
            const int8_t *sc = ksc + (size_t)s * 16;
            for (int g = 0; g < 16; g++) {
                __m128i qv = _mm_loadu_si128((const __m128i *)(qb + g * 16));
                __m128i aqv = _mm_abs_epi8(qv);          // loop-invariant in j
                __m128i isc = _mm_set1_epi16(sc[g]);
                for (int j = 0; j < B; j++) {
                    __m128i xv = _mm_loadu_si128((const __m128i *)(X + (size_t)j * xs + (size_t)s * 256 + g * 16));
                    __m128i p = _mm_maddubs_epi16(aqv, _mm_sign_epi8(xv, qv));
                    ia[j] = _mm_add_epi32(ia[j], _mm_madd_epi16(p, isc));
                }
            }
            for (int j = 0; j < B; j++)
                facc[j] = _mm_add_ps(facc[j], _mm_mul_ps(_mm_set1_ps(KD[(size_t)j * nsb + s] * kd[s]),
                                                         _mm_cvtepi32_ps(ia[j])));
        }
        for (int j = 0; j < B; j++) yrow[(size_t)j * M] = hsum_ps(facc[j]);
        return;
    }
    const int isq4 = (t->fmt == QF_Q4K);
    const uint8_t *q = t->q + (size_t)row * (isq4 ? (size_t)nb * 16 : (size_t)K);
    for (int s = 0; s < nsb; s++) {
        for (int j = 0; j < B; j++) ia[j] = _mm_setzero_si128();
        const int8_t *sc = ksc + (size_t)s * 8;
        const int8_t *mn = km + (size_t)s * 8;
        for (int b = 0; b < 8; b++) {
            __m128i ql, qh;
            if (isq4) {
                __m128i qv = _mm_loadu_si128((const __m128i *)(q + ((size_t)s * 8 + b) * 16));
                ql = _mm_and_si128(qv, _mm_set1_epi8(0x0f));
                qh = _mm_and_si128(_mm_srli_epi16(qv, 4), _mm_set1_epi8(0x0f));
            } else {
                const uint8_t *q32 = q + ((size_t)s * 8 + b) * 32;
                ql = _mm_loadu_si128((const __m128i *)q32);
                qh = _mm_loadu_si128((const __m128i *)(q32 + 16));
            }
            __m128i isc = _mm_set1_epi16(sc[b]);
            for (int j = 0; j < B; j++) {
                const int8_t *x32 = X + (size_t)j * xs + (size_t)s * 256 + b * 32;
                __m128i p = _mm_add_epi16(_mm_maddubs_epi16(ql, _mm_loadu_si128((const __m128i *)x32)),
                                          _mm_maddubs_epi16(qh, _mm_loadu_si128((const __m128i *)(x32 + 16))));
                ia[j] = _mm_add_epi32(ia[j], _mm_madd_epi16(p, isc));
            }
        }
        __m128i mins = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(mn)));
        for (int j = 0; j < B; j++) {
            __m128i b32s = _mm_loadu_si128((const __m128i *)(B32 + (size_t)j * bs + (size_t)s * 8));
            __m128i prod = _mm_madd_epi16(mins, b32s);
            float d8 = KD[(size_t)j * nsb + s];
            facc[j] = _mm_add_ps(facc[j], _mm_mul_ps(_mm_set1_ps(d8 * kd[s]),
                                                     _mm_cvtepi32_ps(ia[j])));
            macc[j] = _mm_add_ps(macc[j], _mm_mul_ps(_mm_set1_ps(d8 * kdm[s]),
                                                     _mm_cvtepi32_ps(prod)));
        }
    }
    for (int j = 0; j < B; j++) yrow[(size_t)j * M] = hsum_ps(_mm_sub_ps(facc[j], macc[j]));
}

#if QF_HAVE_SIMD && QF_HAVE_AVX2_KERNEL
// 256-bit version of the decode kernel. One `vpmaddubsw` handles a full
// 32-value block (two 16-byte nibble planes packed into a ymm), and one
// `vpmaddwd` produces eight int32 lane sums, so each block costs roughly half
// the instructions of the SSE kernel. The lane order differs from SSE but the
// per-block float work is the same shape, which keeps the batched kernel
// bitwise identical to this one for every block.
QF_AVX2 static float hsum_ps256(__m256 v) {
    return hsum_ps(_mm_add_ps(_mm256_castps256_ps128(v),
                              _mm256_extractf128_ps(v, 1)));
}

QF_AVX2 static float row_dot8_avx2(const QTensor *t, int row) {
    const int K = t->K;
    const float *sh = t->scf ? t->scf + (size_t)row * t->nb : NULL;
    const float *mh = t->mnf ? t->mnf + (size_t)row * t->nb : NULL;
    const int8_t *x = g_x8;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float accs0 = 0, accs1 = 0;
    const __m256i ones = _mm256_set1_epi16(1);
    __m128 tail = _mm_setzero_ps();     // odd Q6_K block, if any

    if (t->fmt == QF_Q4 || t->fmt == QF_Q4K) {
        const uint8_t *q = t->q + (size_t)row * t->nb * 16;
        const __m128i nib = _mm_set1_epi8(0x0f);
        for (int b = 0; b < t->nb; b++) {
            float s = sh[b];
            __m128i qb = _mm_loadu_si128((const __m128i *)(q + b * 16));
            __m256i w = _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(qb, 4), nib),
                _mm_and_si128(qb, nib));
            __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * 32));
            __m256i v = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), ones);
            __m256 tacc = _mm256_mul_ps(_mm256_cvtepi32_ps(v),
                                        _mm256_set1_ps(s * g_x8s[b]));
            if (b & 1) acc1 = _mm256_add_ps(acc1, tacc);
            else       acc0 = _mm256_add_ps(acc0, tacc);
            if (t->fmt == QF_Q4) {
                float m = 8.0f * s * g_xsum[b];
                if (b & 1) accs1 -= m; else accs0 -= m;
            } else {
                float m = mh[b] * g_xsum[b];
                if (b & 1) accs1 += m; else accs0 += m;
            }
        }
    } else if (t->fmt == QF_Q5K) {
        const uint8_t *q = t->q + (size_t)row * K;
        for (int b = 0; b < t->nb; b++) {
            __m256i w = _mm256_loadu_si256((const __m256i *)(q + b * 32));
            __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * 32));
            __m256i v = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), ones);
            __m256 tacc = _mm256_mul_ps(_mm256_cvtepi32_ps(v),
                                        _mm256_set1_ps(sh[b] * g_x8s[b]));
            if (b & 1) acc1 = _mm256_add_ps(acc1, tacc);
            else       acc0 = _mm256_add_ps(acc0, tacc);
            float m = mh[b] * g_xsum[b];
            if (b & 1) accs1 += m; else accs0 += m;
        }
    } else if (t->fmt == QF_Q6K) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        int b = 0;
        for (; b + 1 < t->nb; b += 2) {
            __m128i q0 = _mm_loadu_si128((const __m128i *)(q + b * 16));
            __m128i q1 = _mm_loadu_si128((const __m128i *)(q + (b + 1) * 16));
            __m256i w = _mm256_set_m128i(q1, q0);
            __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * 16));
            __m256i v = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(w),
                                     _mm256_sign_epi8(xv, w)), ones);
            // Two 16-value blocks share one 32-value activation scale.
            __m256 sc = _mm256_set_m128(
                _mm_set1_ps(sh[b + 1] * g_x8s[b / 2]),
                _mm_set1_ps(sh[b] * g_x8s[b / 2]));
            __m256 tacc = _mm256_mul_ps(_mm256_cvtepi32_ps(v), sc);
            if (b & 1) acc1 = _mm256_add_ps(acc1, tacc);
            else       acc0 = _mm256_add_ps(acc0, tacc);
        }
        if (b < t->nb) {
            __m128i v = vi8i8_16(q + b * 16, x + b * 16);
            tail = _mm_mul_ps(_mm_cvtepi32_ps(v),
                              _mm_set1_ps(sh[b] * g_x8s[b / 2]));
        }
    } else if (t->fmt == QF_Q8) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (int b = 0; b < t->nb; b++) {
            __m256i w = _mm256_loadu_si256((const __m256i *)(q + b * 32));
            __m256i xv = _mm256_loadu_si256((const __m256i *)(x + b * 32));
            __m256i v = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_abs_epi8(w),
                                     _mm256_sign_epi8(xv, w)), ones);
            __m256 tacc = _mm256_mul_ps(_mm256_cvtepi32_ps(v),
                                        _mm256_set1_ps(sh[b] * g_x8s[b]));
            if (b & 1) acc1 = _mm256_add_ps(acc1, tacc);
            else       acc0 = _mm256_add_ps(acc0, tacc);
        }
    }
    return hsum_ps256(_mm256_add_ps(acc0, acc1)) + hsum_ps(tail)
         + accs0 + accs1;
}
#endif

// --- batched CPU GEMV: B activation rows share each weight block ------------
// A prefill token is bandwidth-bound: every weight row is read once per token.
// Computing B rows inside the same block loop reads the same bytes once for B
// outputs, which is what makes the CPU prefix of a hybrid prefill fast.
#define QF_MAXB QF_GEMV_MAXB
static int8_t  *g_bx;      // [B][K+16]
static float   *g_bsc;     // [B][nb]
static int32_t *g_bis;     // [B][nb*2]
static float   *g_bfs;     // [B][nb]
static int      g_bK, g_bnb, g_bcapB;

static void quant8_row(const float *x, int K, int8_t *out, float *sc,
                       int32_t *isum, float *fsum) {
    int nb = (K + 31) / 32;
    for (int blk = 0; blk < nb; blk++) {
        int i0 = blk * 32, n = K - i0 < 32 ? K - i0 : 32;
        float amax = 0, sum = 0;
        for (int i = 0; i < n; i++) {
            float v = x[i0 + i]; sum += v;
            float a = fabsf(v); if (a > amax) amax = a;
        }
        float d8 = amax / 127.0f;
        if (!(d8 > 0)) d8 = 1.0f;
        float inv8 = 1.0f / d8;
        int32_t s0 = 0, s1 = 0;
        for (int i = 0; i < n; i++) {
            float u = x[i0 + i] * inv8;
            int q8 = (int)(u + (u >= 0 ? 0.5f : -0.5f));
            if (q8 > 127) q8 = 127; else if (q8 < -127) q8 = -127;
            out[i0 + i] = (int8_t)q8;
            if (i < 16) s0 += q8; else s1 += q8;
        }
        if (n < 32) { memset(out + i0, 0, (size_t)(32 - n)); s1 = 0; }
        sc[blk] = d8;
        isum[2 * blk] = s0; isum[2 * blk + 1] = s1;
        fsum[blk] = sum;
    }
    memset(out + K, 0, 16);
}

#if QF_HAVE_SIMD
// Vectorised q8_K quantiser. Every integer it produces is identical to the
// scalar loop below: the same amax, the same round-half-away-from-zero
// (truncation of u +/- 0.5) and the same per-32 sums, so the batched GEMV
// stays bitwise with the B=1 path.
QF_SSE41 static void quant8k_row_sse(const float *x, int K, int8_t *out,
                                     float *d, int16_t *b32) {
    const int nsb = K / 256;
    const __m128 absmask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    const __m128 signmask = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000u));
    const __m128 half = _mm_set1_ps(0.5f);
    const __m128i imax = _mm_set1_epi32(127), imin = _mm_set1_epi32(-127);
    for (int s = 0; s < nsb; s++) {
        const float *xb = x + (size_t)s * 256;
        __m128 am = _mm_setzero_ps();
        for (int i = 0; i < 256; i += 4)
            am = _mm_max_ps(am, _mm_and_ps(_mm_loadu_ps(xb + i), absmask));
        am = _mm_max_ps(am, _mm_movehl_ps(am, am));
        am = _mm_max_ss(am, _mm_shuffle_ps(am, am, 1));
        float amax = _mm_cvtss_f32(am);
        float dd = amax / 127.0f;
        if (!(dd > 0)) dd = 1.0f;
        const __m128 vinv = _mm_set1_ps(1.0f / dd);
        int8_t *o = out + (size_t)s * 256;
        for (int g = 0; g < 8; g++) {
            __m128i q[8];
            for (int t = 0; t < 8; t++) {
                __m128 u = _mm_mul_ps(_mm_loadu_ps(xb + g * 32 + t * 4), vinv);
                // copysign(0.5, u) keeps the scalar rule u>=0 ? +0.5 : -0.5
                // (a -0.0 x still rounds to 0 both ways).
                __m128 h = _mm_or_ps(_mm_and_ps(u, signmask), half);
                __m128i qi = _mm_cvttps_epi32(_mm_add_ps(u, h));
                q[t] = _mm_min_epi32(_mm_max_epi32(qi, imin), imax);
            }
            __m128i sum = _mm_add_epi32(
                _mm_add_epi32(_mm_add_epi32(q[0], q[1]), _mm_add_epi32(q[2], q[3])),
                _mm_add_epi32(_mm_add_epi32(q[4], q[5]), _mm_add_epi32(q[6], q[7])));
            sum = _mm_hadd_epi32(sum, sum);
            sum = _mm_hadd_epi32(sum, sum);
            b32[(size_t)s * 8 + g] = (int16_t)_mm_cvtsi128_si32(sum);
            _mm_storeu_si128((__m128i *)(o + g * 32),
                             _mm_packs_epi16(_mm_packs_epi32(q[0], q[1]),
                                             _mm_packs_epi32(q[2], q[3])));
            _mm_storeu_si128((__m128i *)(o + g * 32 + 16),
                             _mm_packs_epi16(_mm_packs_epi32(q[4], q[5]),
                                             _mm_packs_epi32(q[6], q[7])));
        }
        d[s] = dd;
    }
    memset(out + K, 0, 16);
}
#endif

// Batched counterpart of kq_build: q8_K per row with bsums per 16.
static void quant8k_row(const float *x, int K, int8_t *out, float *d, int16_t *b32) {
    const int nsb = K / 256;
#if QF_HAVE_SIMD
    static int qsimd = -1;
    if (qsimd < 0) { const char *e = getenv("KLLM_CPU_QSIMD"); qsimd = e ? atoi(e) : 1; }
    if (qsimd && qf_host_simd()) { quant8k_row_sse(x, K, out, d, b32); return; }
#endif
    for (int s = 0; s < nsb; s++) {
        const float *xb = x + (size_t)s * 256;
        float amax = 0;
        for (int i = 0; i < 256; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
        float dd = amax / 127.0f;
        if (!(dd > 0)) dd = 1.0f;
        float inv = 1.0f / dd;
        int32_t bs[8];
        for (int g = 0; g < 8; g++) bs[g] = 0;
        for (int i = 0; i < 256; i++) {
            float u = xb[i] * inv;
            int q = (int)(u + (u >= 0 ? 0.5f : -0.5f));
            if (q > 127) q = 127; else if (q < -127) q = -127;
            out[(size_t)s * 256 + i] = (int8_t)q;
            bs[i >> 5] += q;
        }
        d[s] = dd;
        for (int b = 0; b < 8; b++) b32[(size_t)s * 8 + b] = (int16_t)bs[b];
    }
    memset(out + K, 0, 16);
}

static int batch_bufs(int K, int nb, int B);
static void quant8_row(const float *x, int K, int8_t *out, float *sc,
                       int32_t *isum, float *fsum);
static int batch_bufs(int K, int nb, int B) {
    if (g_bK >= K && g_bnb >= nb && g_bcapB >= B) return 0;
    int K2 = K > g_bK ? K : g_bK, nb2 = nb > g_bnb ? nb : g_bnb;
    int B2 = B > g_bcapB ? B : g_bcapB;
    free(g_bx); free(g_bsc); free(g_bis); free(g_bfs);
    g_bx = malloc((size_t)B2 * (K2 + 16));
    g_bsc = malloc((size_t)B2 * nb2 * 4);
    g_bis = malloc((size_t)B2 * nb2 * 2 * 4);
    g_bfs = malloc((size_t)B2 * nb2 * 4);
    if (!g_bx || !g_bsc || !g_bis || !g_bfs) {
        free(g_bx); free(g_bsc); free(g_bis); free(g_bfs);
        g_bx = NULL; g_bsc = NULL; g_bis = NULL; g_bfs = NULL;
        g_bK = g_bnb = g_bcapB = 0;
        return -1;
    }
    g_bK = K2; g_bnb = nb2; g_bcapB = B2;
    return 0;
}

// Mirrors row_dot8 exactly, per row: same helpers, same block order, same two
// accumulator chains. Only the weight block is decoded once for all B rows, so
// each row is bitwise identical to the B=1 GEMV. B is a compile-time constant
// at every call site below, otherwise GCC keeps the accumulators on the stack.
static inline __attribute__((always_inline))
void row_dot8_bn(const QTensor *t, int row, const int B,
                 const int8_t *X, const float *S, const float *FS, float *yrow) {
    const int K = t->K, nb = t->nb, M = t->M;
    const float *sh = t->scf ? t->scf + (size_t)row * nb : NULL;
    const float *mh = t->mnf ? t->mnf + (size_t)row * nb : NULL;
    const size_t xs = (size_t)(K + 16);
    const int nbx = (K + 31) / 32;      // 32-value blocks: S/FS row stride
    if (t->fmt == QF_F32) {
        const float *r = t->f32 + (size_t)row * K;
        for (int j = 0; j < B; j++) yrow[(size_t)j * M] = 0;
        for (int i = 0; i < K; i++) {
            float w = r[i];
            for (int j = 0; j < B; j++) yrow[(size_t)j * M] += w * (float)X[(size_t)j * xs + i];
        }
        return;
    }
    __m128 A0[QF_MAXB], A1[QF_MAXB];
    float C0[QF_MAXB], C1[QF_MAXB];
    for (int j = 0; j < B; j++) { A0[j] = A1[j] = _mm_setzero_ps(); C0[j] = C1[j] = 0; }
    if (t->fmt == QF_Q4 || t->fmt == QF_Q4K) {
        const uint8_t *q = t->q + (size_t)row * nb * 16;
        for (int b = 0; b < nb; b++) {
            float s = sh[b];
            for (int j = 0; j < B; j++) {
                const int8_t *x = X + (size_t)j * xs + b * 32;
                __m128i v = vq4_16(q + b * 16, x, x + 16);
                __m128 tacc = _mm_mul_ps(_mm_cvtepi32_ps(v),
                                         _mm_set1_ps(s * S[(size_t)j * nbx + b]));
                if (b & 1) A1[j] = _mm_add_ps(A1[j], tacc);
                else       A0[j] = _mm_add_ps(A0[j], tacc);
                if (t->fmt == QF_Q4) {
                    if (b & 1) C1[j] -= 8.0f * s * FS[(size_t)j * nbx + b];
                    else       C0[j] -= 8.0f * s * FS[(size_t)j * nbx + b];
                } else {
                    float m = mh[b] * FS[(size_t)j * nbx + b];
                    if (b & 1) C1[j] += m; else C0[j] += m;
                }
            }
        }
    } else if (t->fmt == QF_Q5K) {
        const uint8_t *q = t->q + (size_t)row * K;
        for (int b = 0; b < nb; b++) {
            float s = sh[b];
            for (int j = 0; j < B; j++) {
                const int8_t *x = X + (size_t)j * xs + b * 32;
                __m128i v = vu8i8_32(q + b * 32, x);
                __m128 tacc = _mm_mul_ps(_mm_cvtepi32_ps(v),
                                         _mm_set1_ps(s * S[(size_t)j * nbx + b]));
                if (b & 1) A1[j] = _mm_add_ps(A1[j], tacc);
                else       A0[j] = _mm_add_ps(A0[j], tacc);
                float m = mh[b] * FS[(size_t)j * nbx + b];
                if (b & 1) C1[j] += m; else C0[j] += m;
            }
        }
    } else if (t->fmt == QF_Q6K) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (int b = 0; b < nb; b++) {
            for (int j = 0; j < B; j++) {
                const int8_t *x = X + (size_t)j * xs + b * 16;
                __m128i v = vi8i8_16(q + b * 16, x);
                __m128 tacc = _mm_mul_ps(_mm_cvtepi32_ps(v),
                                         _mm_set1_ps(sh[b] * S[(size_t)j * nbx + b / 2]));
                if (b & 1) A1[j] = _mm_add_ps(A1[j], tacc);
                else       A0[j] = _mm_add_ps(A0[j], tacc);
            }
        }
    } else if (t->fmt == QF_Q8) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (int b = 0; b < nb; b++) {
            float s = sh[b];
            for (int j = 0; j < B; j++) {
                const int8_t *x = X + (size_t)j * xs + b * 32;
                __m128i v = vi8i8_32(q + b * 32, x);
                __m128 tacc = _mm_mul_ps(_mm_cvtepi32_ps(v),
                                         _mm_set1_ps(s * S[(size_t)j * nbx + b]));
                if (b & 1) A1[j] = _mm_add_ps(A1[j], tacc);
                else       A0[j] = _mm_add_ps(A0[j], tacc);
            }
        }
    }
    for (int j = 0; j < B; j++)
        yrow[(size_t)j * M] = hsum_ps(_mm_add_ps(A0[j], A1[j])) + C0[j] + C1[j];
}

#if QF_HAVE_SIMD && QF_HAVE_AVX2_KERNEL
// Batched AVX2 twin of row_dot8_bn. It keeps the block order and lane layout
// of row_dot8_avx2, so a B-row pass stays bitwise identical to B single-row
// passes. The weight block is unpacked once and shared by all B rows.
QF_AVX2 static void row_dot8_bn_avx2(const QTensor *t, int row, const int B,
                                     const int8_t *X, const float *S,
                                     const float *FS, float *yrow) {
    const int K = t->K, nb = t->nb, M = t->M;
    const float *sh = t->scf ? t->scf + (size_t)row * nb : NULL;
    const float *mh = t->mnf ? t->mnf + (size_t)row * nb : NULL;
    const size_t xs = (size_t)(K + 16);
    const int nbx = (K + 31) / 32;
    __m256 A0[QF_MAXB], A1[QF_MAXB];
    float C0[QF_MAXB], C1[QF_MAXB];
    for (int j = 0; j < B; j++) {
        A0[j] = A1[j] = _mm256_setzero_ps();
        C0[j] = C1[j] = 0;
    }
    const __m256i ones = _mm256_set1_epi16(1);

    if (t->fmt == QF_Q4 || t->fmt == QF_Q4K) {
        const uint8_t *q = t->q + (size_t)row * nb * 16;
        const __m128i nib = _mm_set1_epi8(0x0f);
        for (int b = 0; b < nb; b++) {
            float s = sh[b];
            __m128i qb = _mm_loadu_si128((const __m128i *)(q + b * 16));
            __m256i w = _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(qb, 4), nib),
                _mm_and_si128(qb, nib));
            for (int j = 0; j < B; j++) {
                __m256i xv = _mm256_loadu_si256(
                    (const __m256i *)(X + (size_t)j * xs + b * 32));
                __m256i v = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), ones);
                __m256 tacc = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(v),
                    _mm256_set1_ps(s * S[(size_t)j * nbx + b]));
                if (b & 1) A1[j] = _mm256_add_ps(A1[j], tacc);
                else       A0[j] = _mm256_add_ps(A0[j], tacc);
                if (t->fmt == QF_Q4) {
                    float m = 8.0f * s * FS[(size_t)j * nbx + b];
                    if (b & 1) C1[j] -= m; else C0[j] -= m;
                } else {
                    float m = mh[b] * FS[(size_t)j * nbx + b];
                    if (b & 1) C1[j] += m; else C0[j] += m;
                }
            }
        }
    } else if (t->fmt == QF_Q5K) {
        const uint8_t *q = t->q + (size_t)row * K;
        for (int b = 0; b < nb; b++) {
            __m256i w = _mm256_loadu_si256((const __m256i *)(q + b * 32));
            float s = sh[b];
            for (int j = 0; j < B; j++) {
                __m256i xv = _mm256_loadu_si256(
                    (const __m256i *)(X + (size_t)j * xs + b * 32));
                __m256i v = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), ones);
                __m256 tacc = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(v),
                    _mm256_set1_ps(s * S[(size_t)j * nbx + b]));
                if (b & 1) A1[j] = _mm256_add_ps(A1[j], tacc);
                else       A0[j] = _mm256_add_ps(A0[j], tacc);
                float m = mh[b] * FS[(size_t)j * nbx + b];
                if (b & 1) C1[j] += m; else C0[j] += m;
            }
        }
    } else if (t->fmt == QF_Q6K) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (int b = 0; b < nb; b += 2) {
            int odd = b + 1 >= nb;
            __m128i q0 = _mm_loadu_si128((const __m128i *)(q + b * 16));
            __m128i q1 = odd ? _mm_setzero_si128()
                             : _mm_loadu_si128((const __m128i *)(q + (b + 1) * 16));
            __m256i w = _mm256_set_m128i(q1, q0);
            __m256i aw = _mm256_abs_epi8(w);
            float sh1 = odd ? 0.0f : sh[b + 1];
            for (int j = 0; j < B; j++) {
                __m256i xv = _mm256_loadu_si256(
                    (const __m256i *)(X + (size_t)j * xs + b * 16));
                __m256i v = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w)), ones);
                float sx = S[(size_t)j * nbx + b / 2];
                __m256 sc = _mm256_set_m128(
                    _mm_set1_ps(sh1 * sx),
                    _mm_set1_ps(sh[b] * sx));
                __m256 tacc = _mm256_mul_ps(_mm256_cvtepi32_ps(v), sc);
                if (b & 1) A1[j] = _mm256_add_ps(A1[j], tacc);
                else       A0[j] = _mm256_add_ps(A0[j], tacc);
            }
        }
    } else if (t->fmt == QF_Q8) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (int b = 0; b < nb; b++) {
            __m256i w = _mm256_loadu_si256((const __m256i *)(q + b * 32));
            __m256i aw = _mm256_abs_epi8(w);
            float s = sh[b];
            for (int j = 0; j < B; j++) {
                __m256i xv = _mm256_loadu_si256(
                    (const __m256i *)(X + (size_t)j * xs + b * 32));
                __m256i v = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, w)), ones);
                __m256 tacc = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(v),
                    _mm256_set1_ps(s * S[(size_t)j * nbx + b]));
                if (b & 1) A1[j] = _mm256_add_ps(A1[j], tacc);
                else       A0[j] = _mm256_add_ps(A0[j], tacc);
            }
        }
    }
    for (int j = 0; j < B; j++)
        yrow[(size_t)j * M] =
            hsum_ps256(_mm256_add_ps(A0[j], A1[j])) + C0[j] + C1[j];
}
#endif

#if QF_HAVE_SIMD && QF_HAVE_AVX1_KERNEL
// AVX1 has no 256-bit integer madd, but the integer dot already produces int32
// that must be scaled per block anyway. Pairing two blocks in one ymm halves
// the float side of the decode loop while the integer part stays 128-bit. This
// is what AVX1 can add over SSE4.1; on AVX2 hosts the 256-bit integer kernel is
// preferred instead.
QF_AVX1 static float hsum_ps256a(__m256 v) {
    return hsum_ps(_mm_add_ps(_mm256_castps256_ps128(v),
                              _mm256_extractf128_ps(v, 1)));
}

QF_AVX1 static float row_dot8_avx_x(const QTensor *t, int row,
                                    const int8_t *x, const float *sx,
                                    const float *fx) {
    const int nb = t->nb;
    const float *sh = t->scf ? t->scf + (size_t)row * nb : NULL;
    const float *mh = t->mnf ? t->mnf + (size_t)row * nb : NULL;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    float accs0 = 0, accs1 = 0;
    __m128 tail = _mm_setzero_ps();
    int b = 0;

    for (; b + 1 < nb; b += 2) {
        __m128i v0, v1;
        __m256 sc;
        if (t->fmt == QF_Q4 || t->fmt == QF_Q4K) {
            const uint8_t *q = t->q + (size_t)row * nb * 16;
            v0 = vq4_16(q + b * 16, x + b * 32, x + b * 32 + 16);
            v1 = vq4_16(q + (b + 1) * 16, x + (b + 1) * 32, x + (b + 1) * 32 + 16);
            sc = _mm256_set_m128(_mm_set1_ps(sh[b + 1] * sx[b + 1]),
                                 _mm_set1_ps(sh[b] * sx[b]));
        } else if (t->fmt == QF_Q5K) {
            const uint8_t *q = t->q + (size_t)row * t->K;
            v0 = vu8i8_32(q + b * 32, x + b * 32);
            v1 = vu8i8_32(q + (b + 1) * 32, x + (b + 1) * 32);
            sc = _mm256_set_m128(_mm_set1_ps(sh[b + 1] * sx[b + 1]),
                                 _mm_set1_ps(sh[b] * sx[b]));
        } else if (t->fmt == QF_Q6K) {
            const int8_t *q = (const int8_t*)(t->q + (size_t)row * t->K);
            v0 = vi8i8_16(q + b * 16, x + b * 16);
            v1 = vi8i8_16(q + (b + 1) * 16, x + (b + 1) * 16);
            sc = _mm256_set_m128(_mm_set1_ps(sh[b + 1] * sx[b / 2]),
                                 _mm_set1_ps(sh[b] * sx[b / 2]));
        } else { // QF_Q8
            const int8_t *q = (const int8_t*)(t->q + (size_t)row * t->K);
            v0 = vi8i8_32(q + b * 32, x + b * 32);
            v1 = vi8i8_32(q + (b + 1) * 32, x + (b + 1) * 32);
            sc = _mm256_set_m128(_mm_set1_ps(sh[b + 1] * sx[b + 1]),
                                 _mm_set1_ps(sh[b] * sx[b]));
        }
        __m256 tacc = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_set_m128i(v1, v0)), sc);
        if ((b / 2) & 1) acc1 = _mm256_add_ps(acc1, tacc);
        else             acc0 = _mm256_add_ps(acc0, tacc);
        if (t->fmt == QF_Q4)
            accs0 -= 8.0f * sh[b] * fx[b],
            accs1 -= 8.0f * sh[b + 1] * fx[b + 1];
        else if (t->fmt == QF_Q4K || t->fmt == QF_Q5K)
            accs0 += mh[b] * fx[b],
            accs1 += mh[b + 1] * fx[b + 1];
    }
    if (b < nb) {
        __m128i v;
        if (t->fmt == QF_Q4 || t->fmt == QF_Q4K) {
            const uint8_t *q = t->q + (size_t)row * nb * 16;
            v = vq4_16(q + b * 16, x + b * 32, x + b * 32 + 16);
        } else if (t->fmt == QF_Q5K) {
            const uint8_t *q = t->q + (size_t)row * t->K;
            v = vu8i8_32(q + b * 32, x + b * 32);
        } else if (t->fmt == QF_Q6K) {
            const int8_t *q = (const int8_t*)(t->q + (size_t)row * t->K);
            v = vi8i8_16(q + b * 16, x + b * 16);
        } else {
            const int8_t *q = (const int8_t*)(t->q + (size_t)row * t->K);
            v = vi8i8_32(q + b * 32, x + b * 32);
        }
        float s = (t->fmt == QF_Q6K) ? sh[b] * sx[b / 2]
                                     : sh[b] * sx[b];
        tail = _mm_mul_ps(_mm_cvtepi32_ps(v), _mm_set1_ps(s));
        if (t->fmt == QF_Q4)          accs0 -= 8.0f * sh[b] * fx[b];
        else if (t->fmt == QF_Q4K || t->fmt == QF_Q5K)
            accs0 += mh[b] * fx[b];
    }
    return hsum_ps256a(_mm256_add_ps(acc0, acc1)) + hsum_ps(tail)
         + accs0 + accs1;
}

// Batched twin with the same block pairing as the single-row kernel. B is a
// compile-time constant at the wrappers below: a runtime B would index the
// ymm accumulator array dynamically and spill it to the stack, which is
// slower than the SSE batched kernel.
static inline __attribute__((always_inline)) QF_AVX1
void row_dot8_bn_avx_i(const QTensor *t, int row, const int B,
                       const int8_t *X, const float *S, const float *FS,
                       float *yrow) {
    const int K = t->K, nb = t->nb, M = t->M;
    const float *sh = t->scf ? t->scf + (size_t)row * nb : NULL;
    const float *mh = t->mnf ? t->mnf + (size_t)row * nb : NULL;
    const size_t xs = (size_t)(K + 16);
    const int nbx = (K + 31) / 32;
    __m256 A0[QF_MAXB], A1[QF_MAXB];
    __m128 TT[QF_MAXB];
    float C0[QF_MAXB], C1[QF_MAXB];
    for (int j = 0; j < B; j++) {
        A0[j] = A1[j] = _mm256_setzero_ps();
        TT[j] = _mm_setzero_ps();
        C0[j] = C1[j] = 0;
    }
    const __m128i ones = _mm_set1_epi16(1);
    int b = 0;

    if (t->fmt == QF_Q4 || t->fmt == QF_Q4K) {
        const uint8_t *q = t->q + (size_t)row * nb * 16;
        const __m128i nib = _mm_set1_epi8(0x0f);
        for (; b + 1 < nb; b += 2) {
            // Weight nibble planes are row-invariant: unpack once for all B.
            __m128i qa = _mm_loadu_si128((const __m128i *)(q + b * 16));
            __m128i qb = _mm_loadu_si128((const __m128i *)(q + (b + 1) * 16));
            __m128i lo0 = _mm_and_si128(qa, nib);
            __m128i hi0 = _mm_and_si128(_mm_srli_epi16(qa, 4), nib);
            __m128i lo1 = _mm_and_si128(qb, nib);
            __m128i hi1 = _mm_and_si128(_mm_srli_epi16(qb, 4), nib);
            for (int j = 0; j < B; j++) {
                const int8_t *x = X + (size_t)j * xs + b * 32;
                __m128i v0 = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(
                        lo0, _mm_loadu_si128((const __m128i *)x)), ones),
                    _mm_madd_epi16(_mm_maddubs_epi16(
                        hi0, _mm_loadu_si128((const __m128i *)(x + 16))), ones));
                __m128i v1 = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(
                        lo1, _mm_loadu_si128((const __m128i *)(x + 32))), ones),
                    _mm_madd_epi16(_mm_maddubs_epi16(
                        hi1, _mm_loadu_si128((const __m128i *)(x + 48))), ones));
                float r0 = sh[b] * S[(size_t)j * nbx + b];
                float r1 = sh[b + 1] * S[(size_t)j * nbx + b + 1];
                __m256 sc = _mm256_set_m128(_mm_set1_ps(r1),
                                            _mm_set1_ps(r0));
                __m256 tacc = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_set_m128i(v1, v0)), sc);
                if ((b / 2) & 1) A1[j] = _mm256_add_ps(A1[j], tacc);
                else             A0[j] = _mm256_add_ps(A0[j], tacc);
                if (t->fmt == QF_Q4) {
                    C0[j] -= 8.0f * sh[b] * FS[(size_t)j * nbx + b];
                    C1[j] -= 8.0f * sh[b + 1] * FS[(size_t)j * nbx + b + 1];
                } else {
                    C0[j] += mh[b] * FS[(size_t)j * nbx + b];
                    C1[j] += mh[b + 1] * FS[(size_t)j * nbx + b + 1];
                }
            }
        }
    } else if (t->fmt == QF_Q5K) {
        const uint8_t *q = t->q + (size_t)row * K;
        for (; b + 1 < nb; b += 2) {
            __m128i w0 = _mm_loadu_si128((const __m128i *)(q + b * 32));
            __m128i w1 = _mm_loadu_si128((const __m128i *)(q + b * 32 + 16));
            __m128i w2 = _mm_loadu_si128((const __m128i *)(q + (b + 1) * 32));
            __m128i w3 = _mm_loadu_si128((const __m128i *)(q + (b + 1) * 32 + 16));
            for (int j = 0; j < B; j++) {
                const int8_t *x = X + (size_t)j * xs + b * 32;
                __m128i p0 = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(
                        w0, _mm_loadu_si128((const __m128i *)x)), ones),
                    _mm_madd_epi16(_mm_maddubs_epi16(
                        w1, _mm_loadu_si128((const __m128i *)(x + 16))), ones));
                __m128i p1 = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(
                        w2, _mm_loadu_si128((const __m128i *)(x + 32))), ones),
                    _mm_madd_epi16(_mm_maddubs_epi16(
                        w3, _mm_loadu_si128((const __m128i *)(x + 48))), ones));
                float r0 = sh[b] * S[(size_t)j * nbx + b];
                float r1 = sh[b + 1] * S[(size_t)j * nbx + b + 1];
                __m256 sc = _mm256_set_m128(_mm_set1_ps(r1),
                                            _mm_set1_ps(r0));
                __m256 tacc = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_set_m128i(p1, p0)), sc);
                if ((b / 2) & 1) A1[j] = _mm256_add_ps(A1[j], tacc);
                else             A0[j] = _mm256_add_ps(A0[j], tacc);
                C0[j] += mh[b] * FS[(size_t)j * nbx + b];
                C1[j] += mh[b + 1] * FS[(size_t)j * nbx + b + 1];
            }
        }
    } else if (t->fmt == QF_Q6K) {
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (; b + 1 < nb; b += 2) {
            __m128i a0 = _mm_abs_epi8(
                _mm_loadu_si128((const __m128i *)(q + b * 16)));
            __m128i a1 = _mm_abs_epi8(
                _mm_loadu_si128((const __m128i *)(q + (b + 1) * 16)));
            __m128i q0 = _mm_loadu_si128((const __m128i *)(q + b * 16));
            __m128i q1 = _mm_loadu_si128((const __m128i *)(q + (b + 1) * 16));
            for (int j = 0; j < B; j++) {
                const int8_t *x = X + (size_t)j * xs + b * 16;
                __m128i v0 = _mm_madd_epi16(_mm_maddubs_epi16(
                    a0, _mm_sign_epi8(
                        _mm_loadu_si128((const __m128i *)x), q0)), ones);
                __m128i v1 = _mm_madd_epi16(_mm_maddubs_epi16(
                    a1, _mm_sign_epi8(
                        _mm_loadu_si128((const __m128i *)(x + 16)), q1)), ones);
                float sx = S[(size_t)j * nbx + b / 2];
                __m256 sc = _mm256_set_m128(_mm_set1_ps(sh[b + 1] * sx),
                                            _mm_set1_ps(sh[b] * sx));
                __m256 tacc = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_set_m128i(v1, v0)), sc);
                if ((b / 2) & 1) A1[j] = _mm256_add_ps(A1[j], tacc);
                else             A0[j] = _mm256_add_ps(A0[j], tacc);
            }
        }
    } else { // QF_Q8
        const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
        for (; b + 1 < nb; b += 2) {
            __m128i a0 = _mm_abs_epi8(_mm_loadu_si128((const __m128i *)(q + b * 32)));
            __m128i a1 = _mm_abs_epi8(_mm_loadu_si128((const __m128i *)(q + b * 32 + 16)));
            __m128i a2 = _mm_abs_epi8(_mm_loadu_si128((const __m128i *)(q + (b + 1) * 32)));
            __m128i a3 = _mm_abs_epi8(_mm_loadu_si128((const __m128i *)(q + (b + 1) * 32 + 16)));
            __m128i q0 = _mm_loadu_si128((const __m128i *)(q + b * 32));
            __m128i q1 = _mm_loadu_si128((const __m128i *)(q + b * 32 + 16));
            __m128i q2 = _mm_loadu_si128((const __m128i *)(q + (b + 1) * 32));
            __m128i q3 = _mm_loadu_si128((const __m128i *)(q + (b + 1) * 32 + 16));
            for (int j = 0; j < B; j++) {
                const int8_t *x = X + (size_t)j * xs + b * 32;
                __m128i p0 = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(a0, _mm_sign_epi8(
                        _mm_loadu_si128((const __m128i *)x), q0)), ones),
                    _mm_madd_epi16(_mm_maddubs_epi16(a1, _mm_sign_epi8(
                        _mm_loadu_si128((const __m128i *)(x + 16)), q1)), ones));
                __m128i p1 = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(a2, _mm_sign_epi8(
                        _mm_loadu_si128((const __m128i *)(x + 32)), q2)), ones),
                    _mm_madd_epi16(_mm_maddubs_epi16(a3, _mm_sign_epi8(
                        _mm_loadu_si128((const __m128i *)(x + 48)), q3)), ones));
                float r0 = sh[b] * S[(size_t)j * nbx + b];
                float r1 = sh[b + 1] * S[(size_t)j * nbx + b + 1];
                __m256 sc = _mm256_set_m128(_mm_set1_ps(r1),
                                            _mm_set1_ps(r0));
                __m256 tacc = _mm256_mul_ps(
                    _mm256_cvtepi32_ps(_mm256_set_m128i(p1, p0)), sc);
                if ((b / 2) & 1) A1[j] = _mm256_add_ps(A1[j], tacc);
                else             A0[j] = _mm256_add_ps(A0[j], tacc);
            }
        }
    }

    if (b < nb) {   // only for a K that is not a multiple of 64
        for (int j = 0; j < B; j++) {
            const int8_t *x = X + (size_t)j * xs;
            __m128i v;
            float s;
            if (t->fmt == QF_Q4 || t->fmt == QF_Q4K) {
                const uint8_t *q = t->q + (size_t)row * nb * 16;
                v = vq4_16(q + b * 16, x + b * 32, x + b * 32 + 16);
                s = sh[b] * S[(size_t)j * nbx + b];
            } else if (t->fmt == QF_Q5K) {
                const uint8_t *q = t->q + (size_t)row * K;
                v = vu8i8_32(q + b * 32, x + b * 32);
                s = sh[b] * S[(size_t)j * nbx + b];
            } else if (t->fmt == QF_Q6K) {
                const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
                v = vi8i8_16(q + b * 16, x + b * 16);
                s = sh[b] * S[(size_t)j * nbx + b / 2];
            } else {
                const int8_t *q = (const int8_t*)(t->q + (size_t)row * K);
                v = vi8i8_32(q + b * 32, x + b * 32);
                s = sh[b] * S[(size_t)j * nbx + b];
            }
            TT[j] = _mm_mul_ps(_mm_cvtepi32_ps(v), _mm_set1_ps(s));
            if (t->fmt == QF_Q4)
                C0[j] -= 8.0f * sh[b] * FS[(size_t)j * nbx + b];
            else if (t->fmt == QF_Q4K || t->fmt == QF_Q5K)
                C0[j] += mh[b] * FS[(size_t)j * nbx + b];
        }
    }
    for (int j = 0; j < B; j++)
        yrow[(size_t)j * M] =
            hsum_ps256a(_mm256_add_ps(A0[j], A1[j])) + hsum_ps(TT[j])
          + C0[j] + C1[j];
}

QF_AVX1 static void row_dot8_bn_avx(const QTensor *t, int row, const int B,
                                    const int8_t *X, const float *S,
                                    const float *FS, float *yrow) {
    if (B == 2)      row_dot8_bn_avx_i(t, row, 2, X, S, FS, yrow);
    else if (B == 3) row_dot8_bn_avx_i(t, row, 3, X, S, FS, yrow);
    else if (B == 4) row_dot8_bn_avx_i(t, row, 4, X, S, FS, yrow);
    else if (B == 5) row_dot8_bn_avx_i(t, row, 5, X, S, FS, yrow);
    else if (B == 6) row_dot8_bn_avx_i(t, row, 6, X, S, FS, yrow);
    else if (B == 7) row_dot8_bn_avx_i(t, row, 7, X, S, FS, yrow);
    else             row_dot8_bn_avx_i(t, row, 8, X, S, FS, yrow);
}
#endif

QF_SSE41 static void row_dot8_b2(const QTensor *t, int row,
                                 const int8_t *X, const float *S, const float *FS, float *y) {
    row_dot8_bn(t, row, 2, X, S, FS, y);
}
QF_SSE41 static void row_dot8_b3(const QTensor *t, int row,
                                 const int8_t *X, const float *S, const float *FS, float *y) {
    row_dot8_bn(t, row, 3, X, S, FS, y);
}
QF_SSE41 static void row_dot8_b4(const QTensor *t, int row,
                                 const int8_t *X, const float *S, const float *FS, float *y) {
    row_dot8_bn(t, row, 4, X, S, FS, y);
}
QF_SSE41 static void row_dot8_b5(const QTensor *t, int row,
                                 const int8_t *X, const float *S, const float *FS, float *y) {
    row_dot8_bn(t, row, 5, X, S, FS, y);
}
QF_SSE41 static void row_dot8_b6(const QTensor *t, int row,
                                 const int8_t *X, const float *S, const float *FS, float *y) {
    row_dot8_bn(t, row, 6, X, S, FS, y);
}
QF_SSE41 static void row_dot8_b7(const QTensor *t, int row,
                                 const int8_t *X, const float *S, const float *FS, float *y) {
    row_dot8_bn(t, row, 7, X, S, FS, y);
}
QF_SSE41 static void row_dot8_b8(const QTensor *t, int row,
                                 const int8_t *X, const float *S, const float *FS, float *y) {
    row_dot8_bn(t, row, 8, X, S, FS, y);
}


QF_SSE41 static void row_dot8k_b2(const QTensor *t, int row,
                                  const int8_t *X, const float *S, const int16_t *B32, float *y) {
    row_dot8k_bn(t, row, 2, X, S, B32, y);
}
QF_SSE41 static void row_dot8k_b3(const QTensor *t, int row,
                                  const int8_t *X, const float *S, const int16_t *B32, float *y) {
    row_dot8k_bn(t, row, 3, X, S, B32, y);
}
QF_SSE41 static void row_dot8k_b4(const QTensor *t, int row,
                                  const int8_t *X, const float *S, const int16_t *B32, float *y) {
    row_dot8k_bn(t, row, 4, X, S, B32, y);
}
QF_SSE41 static void row_dot8k_b5(const QTensor *t, int row,
                                  const int8_t *X, const float *S, const int16_t *B32, float *y) {
    row_dot8k_bn(t, row, 5, X, S, B32, y);
}
QF_SSE41 static void row_dot8k_b6(const QTensor *t, int row,
                                  const int8_t *X, const float *S, const int16_t *B32, float *y) {
    row_dot8k_bn(t, row, 6, X, S, B32, y);
}
QF_SSE41 static void row_dot8k_b7(const QTensor *t, int row,
                                  const int8_t *X, const float *S, const int16_t *B32, float *y) {
    row_dot8k_bn(t, row, 7, X, S, B32, y);
}
QF_SSE41 static void row_dot8k_b8(const QTensor *t, int row,
                                  const int8_t *X, const float *S, const int16_t *B32, float *y) {
    row_dot8k_bn(t, row, 8, X, S, B32, y);
}


static void gemv_rows_b(const QTensor *t, int id, int nthr, int B,
                        float *y, const int8_t *X, const float *S,
                        const int32_t *U, const float *FS, int isa) {
    (void)U;
    int lo = id * t->Mp / nthr;
    int hi = (id + 1) * t->Mp / nthr;
    if (g_use_k8) {
        const int16_t *b32 = (const int16_t *)U;
        if (B == 2)      { for (int r = lo; r < hi; r++) row_dot8k_b2(t, r, X, S, b32, y + r); }
        else if (B == 3) { for (int r = lo; r < hi; r++) row_dot8k_b3(t, r, X, S, b32, y + r); }
        else if (B == 4) { for (int r = lo; r < hi; r++) row_dot8k_b4(t, r, X, S, b32, y + r); }
        else if (B == 5) { for (int r = lo; r < hi; r++) row_dot8k_b5(t, r, X, S, b32, y + r); }
        else if (B == 6) { for (int r = lo; r < hi; r++) row_dot8k_b6(t, r, X, S, b32, y + r); }
        else if (B == 7) { for (int r = lo; r < hi; r++) row_dot8k_b7(t, r, X, S, b32, y + r); }
        else             { for (int r = lo; r < hi; r++) row_dot8k_b8(t, r, X, S, b32, y + r); }
        return;
    }
#if QF_HAVE_SIMD && QF_HAVE_AVX2_KERNEL
    if (isa == 2) {
        for (int r = lo; r < hi; r++)
            row_dot8_bn_avx2(t, r, B, X, S, FS, y + r);
        return;
    }
#else
    (void)isa;
#endif
#if QF_HAVE_SIMD && QF_HAVE_AVX1_KERNEL
    if (isa == 1) {
        for (int r = lo; r < hi; r++)
            row_dot8_bn_avx(t, r, B, X, S, FS, y + r);
        return;
    }
#endif
    for (int r = lo; r < hi; r++) {
        if (B == 2)      row_dot8_b2(t, r, X, S, FS, y + r);
        else if (B == 3) row_dot8_b3(t, r, X, S, FS, y + r);
        else if (B == 4) row_dot8_b4(t, r, X, S, FS, y + r);
        else if (B == 5) row_dot8_b5(t, r, X, S, FS, y + r);
        else if (B == 6) row_dot8_b6(t, r, X, S, FS, y + r);
        else if (B == 7) row_dot8_b7(t, r, X, S, FS, y + r);
        else             row_dot8_b8(t, r, X, S, FS, y + r);
    }
}

static void gemv_rows(const QTensor *t, const float *x, float *y, int id, int nthr,
                      int isa) {
    int lo = id * t->Mp / nthr;
    int hi = (id + 1) * t->Mp / nthr;
    if (g_use8) {
        if (g_use_k8) {
            for (int r = lo; r < hi; r++) y[r] = row_dot8k(t, r);
            return;
        }
#if QF_HAVE_SIMD && QF_HAVE_AVX2_KERNEL
        if (isa == 2) {
            for (int r = lo; r < hi; r++) y[r] = row_dot8_avx2(t, r);
            return;
        }
#else
        (void)isa;
#endif
#if QF_HAVE_SIMD && QF_HAVE_AVX1_KERNEL
        if (isa == 1) {
            for (int r = lo; r < hi; r++)
                y[r] = row_dot8_avx_x(t, r, g_x8, g_x8s, g_xsum);
            return;
        }
#endif
        for (int r = lo; r < hi; r++) y[r] = row_dot8(t, r);
    } else {
        for (int r = lo; r < hi; r++) y[r] = row_dot_fused(t, r, x);
    }
}

static void *gemv_worker(void *arg) {
    int id = (int)(intptr_t)arg;
    unsigned seen = 0;
    pthread_mutex_lock(&g_pool.mu);
    for (;;) {
        while (g_pool.gen == seen)
            pthread_cond_wait(&g_pool.cv, &g_pool.mu);
        seen = g_pool.gen;
        const QTensor *t = g_pool.t;
        const float *x = g_pool.x;
        float *y = g_pool.y;
        int nthr = g_pool.nthr;
        int B = g_pool.B;
        int isa = g_pool.isa;
        pthread_mutex_unlock(&g_pool.mu);
        if (B > 1) gemv_rows_b(t, id, nthr, B, y, g_pool.X, g_pool.S,
                               g_pool.U, g_pool.FS, isa);
        else gemv_rows(t, x, y, id, nthr, isa);
        pthread_mutex_lock(&g_pool.mu);
        if (++g_pool.done == g_pool.nthr - 1)
            pthread_cond_broadcast(&g_pool.cv);
    }
    pthread_mutex_unlock(&g_pool.mu);
    return NULL;
}

static int cpu_count(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > 8) n = 8;
    return (int)n;
}

void qf_set_threads(int n) {
    if (n <= 0) n = cpu_count();
    if (n > 8) n = 8;
    g_pool_n = n < 1 ? 1 : n;
}

int qf_threads(void) { return g_pool_n; }

static void pool_start(void) {
    if (g_pool_started) return;
    g_pool_started = 1;
    if (!g_htbl_ready) {
        for (int i = 0; i < 65536; i++) g_htbl[i] = qf_half2float((uint16_t)i);
        g_htbl_ready = 1;
    }
    const char *e = getenv("KLLM_THREADS");
    if (e && *e) qf_set_threads(atoi(e));
    else if (g_pool_n <= 1) qf_set_threads(0);
    if (g_pool_n <= 1) return;
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv, NULL);
    g_pool.nthr = g_pool_n;
    for (int i = 1; i < g_pool_n; i++)
        if (pthread_create(&g_workers[i - 1], NULL, gemv_worker, (void *)(intptr_t)i))
            g_pool.nthr = i;
    g_pool_n = g_pool.nthr;
}

// The hot loop would otherwise do two branchy fp16 conversions per 32-weight
// block. Build fp32 copies of the scale arrays once per tensor instead; the
// extra ~0.25 B/weight is far cheaper than the random half-float decode.
// Public so tests can hash/dump dequantised scales safely.
void qf_build_scf(const QTensor *ct) {
    QTensor *t = (QTensor *)ct;
    size_t n = (size_t)t->Mp * t->nb;
    // One block for both arrays; qf_free() releases it through t->scf.
    t->scf = malloc(n * 4 * (t->mn ? 2 : 1));
    if (!t->scf) return;
    for (size_t i = 0; i < n; i++) t->scf[i] = qf_half2float(t->sc[i]);
    if (t->mn) {
        t->mnf = t->scf + n;
        for (size_t i = 0; i < n; i++) t->mnf[i] = qf_half2float(t->mn[i]);
    }
}

static void gemv_run(const QTensor *t, const float *x, float *y, int use8) {
    int isa = 0;
    pool_start();
#if QF_HAVE_SIMD
    // Quantise x once for the whole GEMV; every row (and every worker) reuses
    // it. Workers only read these globals, so no locking is needed here.
    int simd = qf_host_simd();
    const int accurate = getenv("KLLM_CPU_ACCURATE") != NULL;
    const int e8k = getenv("KLLM_CPU_INT8K") ? atoi(getenv("KLLM_CPU_INT8K")) : 1;
    int can_k8 = simd && t->ksc && !accurate && e8k && t->K % 256 == 0 &&
                 (t->fmt == QF_Q4K || t->fmt == QF_Q5K || t->fmt == QF_Q6K);
    if (simd && t->fmt != QF_F32) {
        if (can_k8) { kq_build(x, t->K); g_x8_ok = 0; }
        else { if (!t->scf) qf_build_scf(t); xq_build(x, t->K); }
    } else { g_xq_ok = 0; g_x8_ok = 0; g_k8_ok = 0; can_k8 = 0; }
    // KLLM_CPU_ACCURATE=1 forces the exact int16 reference path.
    g_use_k8 = use8 && can_k8 && g_k8_ok;
    g_use8 = use8 && simd && t->fmt != QF_F32 && !accurate && (g_use_k8 || g_x8_ok);
    if (g_use8) {
        isa = qf_host_avx2() ? 2 : (qf_host_avx1() ? 1 : 0);
    }
#else
    (void)use8;
    g_use8 = 0;
#endif
    // Small matrices (and the single-thread case) stay on the caller.
    if (g_pool_n <= 1 || (long long)t->Mp * t->K < 262144) {
        gemv_rows(t, x, y, 0, 1, isa);
        return;
    }
    pthread_mutex_lock(&g_pool.mu);
    g_pool.t = t; g_pool.x = x; g_pool.y = y; g_pool.nthr = g_pool_n;
    g_pool.B = 1; g_pool.isa = isa; g_pool.done = 0;
    g_pool.gen++;
    pthread_cond_broadcast(&g_pool.cv);
    pthread_mutex_unlock(&g_pool.mu);

    gemv_rows(t, x, y, 0, g_pool_n, isa);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.done < g_pool.nthr - 1)
        pthread_cond_wait(&g_pool.cv, &g_pool.mu);
    pthread_mutex_unlock(&g_pool.mu);
}

// Batched form: x is B contiguous rows of K floats, y is B rows of M floats.
//
// Each row is multiplied with exactly the same code as the single-row GEMV
// (same x quantisation, same accumulators), so a batched prefill gives bitwise
// identical hidden states to a token-by-token one. Only the loop nesting is
// swapped: the accumulators for all B rows live side by side and every weight
// block is decoded once, which is where the prefill win comes from. Rows of
// one output band run in parallel across the worker pool.
// Run the batched row kernel over already-quantised activations. `X/S/U/FS`
// use the layout quant8k_row/quant8_row fill.
// Precondition: B >= 2. The worker pool has workers for the batch kernels
// only; a B==1 job would take the single-row path with the float x, which is
// NULL here. Callers must fold a one-row tail into a 2-row group instead.
static void gemv_b_dispatch(const QTensor *t, int B, float *y,
                            const int8_t *X, const float *S,
                            const int32_t *U, const float *FS, int isa) {
#if QF_HAVE_SIMD
    if (g_pool_n <= 1 || (long long)t->Mp * t->K < 262144) {
        gemv_rows_b(t, 0, 1, B, y, X, S, U, FS, isa);
    } else {
        pthread_mutex_lock(&g_pool.mu);
        g_pool.t = t; g_pool.x = NULL; g_pool.y = y; g_pool.nthr = g_pool_n;
        g_pool.X = X; g_pool.S = S; g_pool.U = U; g_pool.FS = FS;
        g_pool.B = B; g_pool.isa = isa; g_pool.done = 0; g_pool.gen++;
        pthread_cond_broadcast(&g_pool.cv);
        pthread_mutex_unlock(&g_pool.mu);
        gemv_rows_b(t, 0, g_pool_n, B, y, X, S, U, FS, isa);
        pthread_mutex_lock(&g_pool.mu);
        while (g_pool.done < g_pool.nthr - 1)
            pthread_cond_wait(&g_pool.cv, &g_pool.mu);
        pthread_mutex_unlock(&g_pool.mu);
    }
#else
    (void)X; (void)S; (void)U; (void)FS; (void)isa;
    gemv_rows_b(t, 0, 1, B, y, X, S, U, FS, isa);
#endif
}

// Quantise B activation rows once so several projections that read the same
// input (q/k/v, ffn gate/up) can reuse them. Returns 0 when the int8 path is
// unavailable, in which case callers must keep using qf_gemv_cpu_b.
int qf_act_prep(const float *x, int K, int B, int k8) {
    // B==1 has no reuse to amortise and the single-row path already reads the
    // float input directly. Keeping it out of the prepared set also avoids
    // sending B=1 through the batched dispatch, whose worker path expects X.
    if (!x || K <= 0 || B < 2 || B > QF_PREFILL_CHUNK) return 0;
    if (k8 ? ((K % 256) != 0) : ((K % 32) != 0)) return 0;
#if QF_HAVE_SIMD
    if (!qf_host_simd() || getenv("KLLM_CPU_ACCURATE")) return 0;
    if (!(getenv("KLLM_CPU_INT8K") ? atoi(getenv("KLLM_CPU_INT8K")) : 1)) return 0;
    const int nbx = K / 32, nsb = K / 256;
    if (batch_bufs(K, nbx, B) != 0) return 0;
    for (int j = 0; j < B; j++) {
        if (k8)
            quant8k_row(x + (size_t)j * K, K,
                        g_bx + (size_t)j * (K + 16),
                        g_bsc + (size_t)j * nsb,
                        (int16_t *)g_bis + (size_t)j * nbx);
        else
            quant8_row(x + (size_t)j * K, K,
                       g_bx + (size_t)j * (K + 16),
                       g_bsc + (size_t)j * nbx,
                       g_bis + (size_t)j * nbx * 2,
                       g_bfs + (size_t)j * nbx);
    }
    g_actK = K; g_actB = B; g_actK8 = k8;
    g_actStamp = ++g_actGen;
    return 1;
#else
    (void)x; (void)K; (void)B; (void)k8;
    return 0;
#endif
}

// Batched GEMV over the rows prepared by qf_act_prep. Returns 0 (and writes
// nothing) when `t` cannot use the prepared int8 activations.
int qf_gemv_cpu_b_pre(const QTensor *t, int B, float *y) {
    if (!t || !y || B < 2 || B > QF_PREFILL_CHUNK) return 0;
    if (g_actStamp != g_actGen) return 0;
    if (g_actK != t->K || g_actB != B) return 0;
    // The prepared rows are either the q8_K (int8/256) or the per-32 layout,
    // and a projection can only use the one that matches its own kernel.
    const int is_k8 = t->ksc && (t->K % 256) == 0 &&
                      (t->fmt == QF_Q4K || t->fmt == QF_Q5K || t->fmt == QF_Q6K);
    if (g_actK8 != is_k8) return 0;
    if (!is_k8 && t->fmt != QF_Q4 && t->fmt != QF_Q8) return 0;
    if (!is_k8 && !t->scf) qf_build_scf(t);
    const int nbx = t->K / 32, nsb = t->K / 256;
    g_use_k8 = is_k8;
    pool_start();
    const int isa = qf_host_avx2() ? 2 : (qf_host_avx1() ? 1 : 0);
    for (int off = 0; off < B; ) {
        int nb = B - off > QF_GEMV_MAXB ? QF_GEMV_MAXB : B - off;
        if (nb == 1) {
            // The worker kernels have no B=1 form: gemv_b_dispatch passes
            // x == NULL and the batch path expects X. B >= 2 is checked
            // above, so only a tail can be 1; borrow one row from the
            // previous group (it is recomputed with the same input) and
            // emit a 2-row tail instead.
            off--;
            nb = 2;
        }
        // U is int32_t* for the per-32 layout but int16_t* for q8_K (one
        // integer sum per 32 values), so the per-row stride differs.
        const int32_t *U = is_k8
            ? (const int32_t *)((const int16_t *)g_bis + (size_t)off * nbx)
            : g_bis + (size_t)off * nbx * 2;
        gemv_b_dispatch(t, nb, y + (size_t)off * t->M,
                        g_bx + (size_t)off * (t->K + 16),
                        g_bsc + (size_t)off * (is_k8 ? nsb : nbx),
                        U,
                        g_bfs + (size_t)off * nbx, isa);
        off += nb;
    }
    return 1;
}

void qf_gemv_cpu_b(const QTensor *t, const float *x, int B, float *y) {
    if (!t || !x || !y || B <= 0) return;
    if (B > QF_MAXB) B = QF_MAXB;
    g_actGen++;
    pool_start();
#if QF_HAVE_SIMD
    if (B > 1 && qf_host_simd() && t->fmt != QF_F32 && !getenv("KLLM_CPU_ACCURATE")) {
        const int e8k = getenv("KLLM_CPU_INT8K") ? atoi(getenv("KLLM_CPU_INT8K")) : 1;
        const int can_k8 = e8k && t->ksc && t->K % 256 == 0 &&
                           (t->fmt == QF_Q4K || t->fmt == QF_Q5K || t->fmt == QF_Q6K);
        if (!can_k8 && !t->scf) qf_build_scf(t);
        int nbx = (t->K + 31) / 32;
        const int nsb = t->K / 256;
        if (batch_bufs(t->K, nbx, B) == 0) {
            int isa = qf_host_avx2() ? 2 : (qf_host_avx1() ? 1 : 0);
            g_use_k8 = can_k8;
            for (int j = 0; j < B; j++) {
                if (can_k8)
                    quant8k_row(x + (size_t)j * t->K, t->K,
                                g_bx + (size_t)j * (t->K + 16),
                                g_bsc + (size_t)j * nsb,
                                (int16_t *)g_bis + (size_t)j * nbx);
                else
                    quant8_row(x + (size_t)j * t->K, t->K,
                               g_bx + (size_t)j * (t->K + 16),
                               g_bsc + (size_t)j * nbx,
                               g_bis + (size_t)j * nbx * 2,
                               g_bfs + (size_t)j * nbx);
            }
            gemv_b_dispatch(t, B, y, g_bx, g_bsc, g_bis, g_bfs, isa);
            return;
        }
    }
#endif
    // Fallback: one row at a time, same code as the single-row GEMV.
    for (int j = 0; j < B; j++)
        qf_gemv_cpu(t, x + (size_t)j * t->K, y + (size_t)j * t->M);
}

void qf_gemv_cpu(const QTensor *t, const float *x, float *y) {
    g_actGen++;
    gemv_run(t, x, y, 1);
}

void qf_gemv_cpu_ref(const QTensor *t, const float *x, float *y) {
    gemv_run(t, x, y, 0);
}
