// onnx_exec_cpu_shape.c — CPU shape and data-movement operators: shape
// queries/edits, gather/slice/split/concat, pad/expand/range/clip/mod,
// constants, scatter/gather-N, cumsum and nonzero. Split from onnx_exec_cpu.c.
#include "onnx_exec_internal.h"
#include "cpu_isa.h"
#include "par.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TR_HAVE_AVX 1
#endif

static const float *fp(const OtTensor *t) { return (const float *)t->data; }
static float *fw(OtTensor *t) { return (float *)t->data; }

// ---- transpose worker -----------------------------------------------------

typedef struct {
    const void *a;
    void *o;
    int nd;
    int64_t od[OX_MAX_DIM];
    size_t as[OX_MAX_DIM];
    int perm[OX_MAX_DIM];
    size_t es, n;
} TrJob;

static void tr_worker(void *arg, int id) {
    const TrJob *j = arg;
    size_t lo, hi, chunk;
    ox_par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
    int idx[OX_MAX_DIM] = {0};
    size_t rem = lo;
    for (int d = j->nd - 1; d >= 0; d--) {
        idx[d] = (int)(rem % (size_t)j->od[d]);
        rem /= (size_t)j->od[d];
    }
    for (size_t k = lo; k < hi; k++) {
        size_t src = 0;
        for (int i = 0; i < j->nd; i++) src += (size_t)idx[i] * j->as[j->perm[i]];
        memcpy((char *)j->o + k * j->es, (const char *)j->a + src * j->es, j->es);
        for (int d = j->nd - 1; d >= 0; d--) {
            if (++idx[d] < j->od[d]) break;
            idx[d] = 0;
        }
    }
}

// 2-D f32 transpose (a leading batch of 1 is flattened away). Generic
// element-at-a-time transposes stream one column/row stride per write and
// thrash the cache; 16x16 tiles keep both the read window and the transposed
// write window contiguous.
#define TR2_B 16
typedef struct {
    const float *a;
    float *o;
    int rows, cols, batches;
    int col_tiles;
    int nt;
} Tr2Job;

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

static void tr2_tile(const Tr2Job *j, int b, int i0, int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    const float *ab = j->a + (size_t)b * (size_t)j->rows * (size_t)j->cols;
    float *ob = j->o + (size_t)b * (size_t)j->cols * (size_t)j->rows;
#if defined(__SSE2__) || defined(_M_X64)
    // 4x4 register transpose for the interior; the remaining border rows and
    // columns of the tile are scalar. Cuts the scalar load/store pairs and
    // temp stride-writes of the old element-at-a-time tile.
    int rfull = rb & ~3, cfull = cb & ~3;
    for (int r = 0; r < rfull; r += 4) {
        for (int c = 0; c < cfull; c += 4) {
            __m128 r0 = _mm_loadu_ps(ab + (size_t)(i0 + r) * j->cols + j0 + c);
            __m128 r1 = _mm_loadu_ps(ab + (size_t)(i0 + r + 1) * j->cols + j0 + c);
            __m128 r2 = _mm_loadu_ps(ab + (size_t)(i0 + r + 2) * j->cols + j0 + c);
            __m128 r3 = _mm_loadu_ps(ab + (size_t)(i0 + r + 3) * j->cols + j0 + c);
            _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
            _mm_storeu_ps(ob + (size_t)(j0 + c) * j->rows + i0 + r, r0);
            _mm_storeu_ps(ob + (size_t)(j0 + c + 1) * j->rows + i0 + r, r1);
            _mm_storeu_ps(ob + (size_t)(j0 + c + 2) * j->rows + i0 + r, r2);
            _mm_storeu_ps(ob + (size_t)(j0 + c + 3) * j->rows + i0 + r, r3);
        }
    }
    for (int r = 0; r < rfull; r++)
        for (int c = cfull; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                ab[(size_t)(i0 + r) * j->cols + j0 + c];
    for (int r = rfull; r < rb; r++)
        for (int c = 0; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                ab[(size_t)(i0 + r) * j->cols + j0 + c];
#else
    float tmp[TR2_B * TR2_B];
    for (int r = 0; r < rb; r++) {
        const float *src = ab + (size_t)(i0 + r) * (size_t)j->cols + j0;
        for (int c = 0; c < cb; c++) tmp[c * TR2_B + r] = src[c];
    }
    for (int c = 0; c < cb; c++) {
        float *dst = ob + (size_t)(j0 + c) * (size_t)j->rows + i0;
        const float *tr = tmp + c * TR2_B;
        for (int r = 0; r < rb; r++) dst[r] = tr[r];
    }
#endif
}

#ifdef TR_HAVE_AVX
// 8x8 f32 tiles: eight 256-bit row loads unpack into pairs, shuffle into
// 4-column groups and a 128-bit lane permute completes the transpose.
__attribute__((target("avx")))
static void tr2_tile_avx(const Tr2Job *j, int b, int i0, int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    const float *ab = j->a + (size_t)b * (size_t)j->rows * (size_t)j->cols;
    float *ob = j->o + (size_t)b * (size_t)j->cols * (size_t)j->rows;
    int rfull = rb & ~7, cfull = cb & ~7;
    for (int r = 0; r < rfull; r += 8) {
        for (int c = 0; c < cfull; c += 8) {
            const float *src = ab + (size_t)(i0 + r) * j->cols + j0 + c;
            __m256 r0 = _mm256_loadu_ps(src);
            __m256 r1 = _mm256_loadu_ps(src + j->cols);
            __m256 r2 = _mm256_loadu_ps(src + 2 * j->cols);
            __m256 r3 = _mm256_loadu_ps(src + 3 * j->cols);
            __m256 r4 = _mm256_loadu_ps(src + 4 * j->cols);
            __m256 r5 = _mm256_loadu_ps(src + 5 * j->cols);
            __m256 r6 = _mm256_loadu_ps(src + 6 * j->cols);
            __m256 r7 = _mm256_loadu_ps(src + 7 * j->cols);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);
            __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
            __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
            __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
            __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
            __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
            float *dst = ob + (size_t)(j0 + c) * j->rows + i0 + r;
            _mm256_storeu_ps(dst, _mm256_permute2f128_ps(s0, s4, 0x20));
            _mm256_storeu_ps(dst + j->rows, _mm256_permute2f128_ps(s1, s5, 0x20));
            _mm256_storeu_ps(dst + 2 * j->rows, _mm256_permute2f128_ps(s2, s6, 0x20));
            _mm256_storeu_ps(dst + 3 * j->rows, _mm256_permute2f128_ps(s3, s7, 0x20));
            _mm256_storeu_ps(dst + 4 * j->rows, _mm256_permute2f128_ps(s0, s4, 0x31));
            _mm256_storeu_ps(dst + 5 * j->rows, _mm256_permute2f128_ps(s1, s5, 0x31));
            _mm256_storeu_ps(dst + 6 * j->rows, _mm256_permute2f128_ps(s2, s6, 0x31));
            _mm256_storeu_ps(dst + 7 * j->rows, _mm256_permute2f128_ps(s3, s7, 0x31));
        }
    }
    for (int r = 0; r < rfull; r++)
        for (int c = cfull; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                ab[(size_t)(i0 + r) * j->cols + j0 + c];
    for (int r = rfull; r < rb; r++)
        for (int c = 0; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                ab[(size_t)(i0 + r) * j->cols + j0 + c];
}
#endif

static void tr2_worker(void *arg, int id) {
    const Tr2Job *j = arg;
    int tasks = j->batches * j->col_tiles;
#ifdef TR_HAVE_AVX
    if (qf_isa_at_least(QF_ISA_AVX)) {
        for (int t = id; t < tasks; t += j->nt) {
            int b = t / j->col_tiles;
            int j0 = (t % j->col_tiles) * TR2_B;
            for (int i0 = 0; i0 < j->rows; i0 += TR2_B)
                tr2_tile_avx(j, b, i0, j0);
        }
        return;
    }
#endif
    for (int t = id; t < tasks; t += j->nt) {
        int b = t / j->col_tiles;
        int j0 = (t % j->col_tiles) * TR2_B;
        for (int i0 = 0; i0 < j->rows; i0 += TR2_B)
            tr2_tile(j, b, i0, j0);
    }
}

typedef struct {
    const double *a;
    double *o;
    int rows, cols, batches;
    int col_tiles;
    int nt;
} Tr2DJob;

#ifdef TR_HAVE_AVX
// 4x4 double tiles: four 256-bit row loads, two unpack stages and a lane
// permute transpose the block in registers instead of bouncing through tmp.
__attribute__((target("avx")))
static void tr2d_tile_avx(const Tr2DJob *j, int b, int i0, int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    const double *ab = j->a + (size_t)b * (size_t)j->rows * (size_t)j->cols;
    double *ob = j->o + (size_t)b * (size_t)j->cols * (size_t)j->rows;
    int rfull = rb & ~3, cfull = cb & ~3;
    for (int r = 0; r < rfull; r += 4) {
        for (int c = 0; c < cfull; c += 4) {
            __m256d r0 = _mm256_loadu_pd(ab + (size_t)(i0 + r) * j->cols + j0 + c);
            __m256d r1 = _mm256_loadu_pd(ab + (size_t)(i0 + r + 1) * j->cols + j0 + c);
            __m256d r2 = _mm256_loadu_pd(ab + (size_t)(i0 + r + 2) * j->cols + j0 + c);
            __m256d r3 = _mm256_loadu_pd(ab + (size_t)(i0 + r + 3) * j->cols + j0 + c);
            __m256d t0 = _mm256_unpacklo_pd(r0, r1);
            __m256d t1 = _mm256_unpackhi_pd(r0, r1);
            __m256d t2 = _mm256_unpacklo_pd(r2, r3);
            __m256d t3 = _mm256_unpackhi_pd(r2, r3);
            _mm256_storeu_pd(ob + (size_t)(j0 + c) * j->rows + i0 + r,
                             _mm256_permute2f128_pd(t0, t2, 0x20));
            _mm256_storeu_pd(ob + (size_t)(j0 + c + 1) * j->rows + i0 + r,
                             _mm256_permute2f128_pd(t1, t3, 0x20));
            _mm256_storeu_pd(ob + (size_t)(j0 + c + 2) * j->rows + i0 + r,
                             _mm256_permute2f128_pd(t0, t2, 0x31));
            _mm256_storeu_pd(ob + (size_t)(j0 + c + 3) * j->rows + i0 + r,
                             _mm256_permute2f128_pd(t1, t3, 0x31));
        }
    }
    for (int r = 0; r < rfull; r++)
        for (int c = cfull; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                ab[(size_t)(i0 + r) * j->cols + j0 + c];
    for (int r = rfull; r < rb; r++)
        for (int c = 0; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                ab[(size_t)(i0 + r) * j->cols + j0 + c];
}
#endif

static void tr2d_tile(const Tr2DJob *j, int b, int i0, int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    double tmp[TR2_B * TR2_B];
    const double *ab = j->a + (size_t)b * (size_t)j->rows * (size_t)j->cols;
    double *ob = j->o + (size_t)b * (size_t)j->cols * (size_t)j->rows;
    for (int r = 0; r < rb; r++) {
        const double *src = ab + (size_t)(i0 + r) * (size_t)j->cols + j0;
        for (int c = 0; c < cb; c++) tmp[c * TR2_B + r] = src[c];
    }
    for (int c = 0; c < cb; c++) {
        double *dst = ob + (size_t)(j0 + c) * (size_t)j->rows + i0;
        const double *tr = tmp + c * TR2_B;
        for (int r = 0; r < rb; r++) dst[r] = tr[r];
    }
}

static void tr2d_worker(void *arg, int id) {
    const Tr2DJob *j = arg;
    int tasks = j->batches * j->col_tiles;
#ifdef TR_HAVE_AVX
    if (qf_isa_at_least(QF_ISA_AVX)) {
        for (int t = id; t < tasks; t += j->nt) {
            int b = t / j->col_tiles;
            int j0 = (t % j->col_tiles) * TR2_B;
            for (int i0 = 0; i0 < j->rows; i0 += TR2_B)
                tr2d_tile_avx(j, b, i0, j0);
        }
        return;
    }
#endif
    for (int t = id; t < tasks; t += j->nt) {
        int b = t / j->col_tiles;
        int j0 = (t % j->col_tiles) * TR2_B;
        for (int i0 = 0; i0 < j->rows; i0 += TR2_B)
            tr2d_tile(j, b, i0, j0);
    }
}

// ---- shape-only ops -------------------------------------------------------

int ox_exec_shape(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int64_t start = 0, end = a->ndim;
    ox_attr_i(n, "start", &start);
    if (!onnx_attr(n, "end")) end = a->ndim;
    else ox_attr_i(n, "end", &end);
    if (start < 0) start += a->ndim;
    if (end < 0) end += a->ndim;
    if (start < 0) start = 0;
    if (end > a->ndim) end = a->ndim;
    if (end < start) end = start;
    int64_t d[1] = { end - start };
    OtTensor *o = ox_ot_new(ONNX_INT64, 1, d);
    if (!o) return ox_fail(err, cap, "out of memory");
    for (int64_t i = start; i < end; i++)
        ((int64_t *)o->data)[i - start] = a->dim[i];
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_reshape(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *s = ox_map_find(x, n->inputs[1])->t;
    int64_t allowzero64 = 0;
    ox_attr_i(n, "allowzero", &allowzero64);
    int allowzero = (int)allowzero64;
    if (s->nelem > OX_MAX_DIM) return ox_fail(err, cap, "rank too large");
    int64_t d[OX_MAX_DIM];
    size_t known = 1;
    int infer = -1;
    for (size_t i = 0; i < s->nelem; i++) {
        int64_t v = ox_i64_at(s, i);
        if (v == 0 && !allowzero) {
            size_t src = i < (size_t)a->ndim ? i : (size_t)a->ndim - 1;
            v = a->dim[src];
        }
        if (v == -1) { infer = (int)i; v = 1; }
        d[i] = v;
        known *= (size_t)v;
    }
    if (infer >= 0) {
        if (!known) return ox_fail(err, cap, "reshape: divide by zero");
        d[infer] = (int64_t)(a->nelem / known);
    }
    size_t total = 1;
    for (size_t i = 0; i < s->nelem; i++) total *= (size_t)d[i];
    if (total != a->nelem) {
        char shape[160];
        size_t o = 0;
        for (size_t i = 0; i < s->nelem && o + 24 < sizeof shape; i++)
            o += (size_t)snprintf(shape + o, sizeof shape - o, "%s%lld",
                                  i ? "," : "", (long long)d[i]);
        return ox_fail(err, cap, "reshape %zu -> %zu [%s] (input ndim %d)",
                    a->nelem, total, shape, a->ndim);
    }
    OtTensor *o = ox_ot_alias_view(a->dtype, (int)s->nelem, d, a);
    if (!o) {
        o = ox_ot_new_raw(a->dtype, (int)s->nelem, d);
        if (!o) return ox_fail(err, cap, "out of memory");
        memcpy(o->data, a->data, a->nelem * ox_dtype_size(a->dtype));
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

typedef struct {
    const void *a;
    void *o;
    int rows, cols, batches, col_tiles, row_tiles, nt;
    int to_double;
} TrCastJob;
#define TRCAST_RB 256

#ifdef TR_HAVE_AVX
__attribute__((target("avx")))
static void trcast_tile_f32_f64(const TrCastJob *j, int b, int i0, int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    const float *ab = (const float *)j->a +
        (size_t)b * (size_t)j->rows * (size_t)j->cols;
    double *ob = (double *)j->o +
        (size_t)b * (size_t)j->cols * (size_t)j->rows;
    int rfull = rb & ~3, cfull = cb & ~3;
    for (int r = 0; r < rfull; r += 4) {
        for (int c = 0; c < cfull; c += 4) {
            const float *src = ab + (size_t)(i0 + r) * j->cols + j0 + c;
            __m256d r0 = _mm256_cvtps_pd(_mm_loadu_ps(src));
            __m256d r1 = _mm256_cvtps_pd(_mm_loadu_ps(src + j->cols));
            __m256d r2 = _mm256_cvtps_pd(_mm_loadu_ps(src + 2 * j->cols));
            __m256d r3 = _mm256_cvtps_pd(_mm_loadu_ps(src + 3 * j->cols));
            __m256d t0 = _mm256_unpacklo_pd(r0, r1);
            __m256d t1 = _mm256_unpackhi_pd(r0, r1);
            __m256d t2 = _mm256_unpacklo_pd(r2, r3);
            __m256d t3 = _mm256_unpackhi_pd(r2, r3);
            double *dst = ob + (size_t)(j0 + c) * j->rows + i0 + r;
            _mm256_storeu_pd(dst, _mm256_permute2f128_pd(t0, t2, 0x20));
            _mm256_storeu_pd(dst + j->rows,
                             _mm256_permute2f128_pd(t1, t3, 0x20));
            _mm256_storeu_pd(dst + 2 * j->rows,
                             _mm256_permute2f128_pd(t0, t2, 0x31));
            _mm256_storeu_pd(dst + 3 * j->rows,
                             _mm256_permute2f128_pd(t1, t3, 0x31));
        }
    }
    for (int r = 0; r < rfull; r++)
        for (int c = cfull; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                (double)ab[(size_t)(i0 + r) * j->cols + j0 + c];
    for (int r = rfull; r < rb; r++)
        for (int c = 0; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                (double)ab[(size_t)(i0 + r) * j->cols + j0 + c];
}

__attribute__((target("avx")))
static void trcast_tile_f64_f32(const TrCastJob *j, int b, int i0, int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    const double *ab = (const double *)j->a +
        (size_t)b * (size_t)j->rows * (size_t)j->cols;
    float *ob = (float *)j->o +
        (size_t)b * (size_t)j->cols * (size_t)j->rows;
    int rfull = rb & ~3, cfull = cb & ~3;
    for (int r = 0; r < rfull; r += 4) {
        for (int c = 0; c < cfull; c += 4) {
            const double *src = ab + (size_t)(i0 + r) * j->cols + j0 + c;
            __m128 r0 = _mm256_cvtpd_ps(_mm256_loadu_pd(src));
            __m128 r1 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + j->cols));
            __m128 r2 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + 2 * j->cols));
            __m128 r3 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + 3 * j->cols));
            _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
            float *dst = ob + (size_t)(j0 + c) * j->rows + i0 + r;
            _mm_storeu_ps(dst, r0);
            _mm_storeu_ps(dst + j->rows, r1);
            _mm_storeu_ps(dst + 2 * j->rows, r2);
            _mm_storeu_ps(dst + 3 * j->rows, r3);
        }
    }
    for (int r = 0; r < rfull; r++)
        for (int c = cfull; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                (float)ab[(size_t)(i0 + r) * j->cols + j0 + c];
    for (int r = rfull; r < rb; r++)
        for (int c = 0; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                (float)ab[(size_t)(i0 + r) * j->cols + j0 + c];
}
#endif

static void trcast_tile_scalar(const TrCastJob *j, int b, int i0, int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    if (j->to_double) {
        const float *ab = (const float *)j->a +
            (size_t)b * (size_t)j->rows * (size_t)j->cols;
        double *ob = (double *)j->o +
            (size_t)b * (size_t)j->cols * (size_t)j->rows;
        for (int r = 0; r < rb; r++)
            for (int c = 0; c < cb; c++)
                ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                    (double)ab[(size_t)(i0 + r) * j->cols + j0 + c];
    } else {
        const double *ab = (const double *)j->a +
            (size_t)b * (size_t)j->rows * (size_t)j->cols;
        float *ob = (float *)j->o +
            (size_t)b * (size_t)j->cols * (size_t)j->rows;
        for (int r = 0; r < rb; r++)
            for (int c = 0; c < cb; c++)
                ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                    (float)ab[(size_t)(i0 + r) * j->cols + j0 + c];
    }
}

static void trcast_worker(void *arg, int id) {
    const TrCastJob *j = arg;
    int tasks = j->batches * j->col_tiles * j->row_tiles;
#ifdef TR_HAVE_AVX
    if (qf_isa_at_least(QF_ISA_AVX)) {
        for (int t = id; t < tasks; t += j->nt) {
            int b = t / (j->col_tiles * j->row_tiles);
            int r = t % (j->col_tiles * j->row_tiles);
            int j0 = (r / j->row_tiles) * TR2_B;
            int i0 = (r % j->row_tiles) * TRCAST_RB;
            int i1 = i0 + TRCAST_RB < j->rows ? i0 + TRCAST_RB : j->rows;
            for (int i = i0; i < i1; i += TR2_B) {
                if (j->to_double) trcast_tile_f32_f64(j, b, i, j0);
                else trcast_tile_f64_f32(j, b, i, j0);
            }
        }
        return;
    }
#endif
    for (int t = id; t < tasks; t += j->nt) {
        int b = t / (j->col_tiles * j->row_tiles);
        int r = t % (j->col_tiles * j->row_tiles);
        int j0 = (r / j->row_tiles) * TR2_B;
        int i0 = (r % j->row_tiles) * TRCAST_RB;
        int i1 = i0 + TRCAST_RB < j->rows ? i0 + TRCAST_RB : j->rows;
        for (int i = i0; i < i1; i += TR2_B)
            trcast_tile_scalar(j, b, i, j0);
    }
}

int ox_transpose_cast_supported(const OtTensor *a, const OnnxNode *tr,
                                const OnnxNode *cast) {
    if (!a || !tr || !cast || !a->data) return 0;
    int64_t to = 0;
    if (!ox_attr_i(cast, "to", &to)) return 0;
    if (!((a->dtype == ONNX_FLOAT && to == ONNX_DOUBLE) ||
          (a->dtype == ONNX_DOUBLE && to == ONNX_FLOAT)))
        return 0;
    int nd = a->ndim;
    int perm[OX_MAX_DIM];
    const OnnxAttr *pa = onnx_attr(tr, "perm");
    for (int i = 0; i < nd; i++)
        perm[i] = pa && i < (int)pa->n_ints ? (int)pa->ints[i] : nd - 1 - i;
    if (nd == 2 && perm[0] == 1 && perm[1] == 0 &&
        a->dim[0] <= 0x7fffffff && a->dim[1] <= 0x7fffffff)
        return 1;
    if (nd == 3 && perm[0] == 0 && perm[1] == 2 && perm[2] == 1 &&
        a->dim[0] <= 0x7fffffff && a->dim[1] <= 0x7fffffff &&
        a->dim[2] <= 0x7fffffff)
        return 1;
    return 0;
}

// ---- fused Sub -> Div -> Transpose -> Cast for the iSTFT magnitude tail ----

typedef struct {
    const double *a, *b;
    float *o;
    double div;
    int rows, cols, col_tiles, nt;
} SubDivTrJob;

#ifdef TR_HAVE_AVX
__attribute__((target("avx")))
static void subdivtr_tile_avx(const SubDivTrJob *j, int i0, int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    int rfull = rb & ~3, cfull = cb & ~3;
    const __m256d vdiv = _mm256_set1_pd(j->div);
    for (int r = 0; r < rfull; r += 4) {
        const double *pa = j->a + (size_t)(i0 + r) * j->cols + j0;
        const double *pb = j->b + (size_t)(i0 + r) * j->cols + j0;
        for (int c = 0; c < cfull; c += 4) {
            __m256d r0 = _mm256_div_pd(_mm256_sub_pd(
                _mm256_loadu_pd(pa + c), _mm256_loadu_pd(pb + c)), vdiv);
            __m256d r1 = _mm256_div_pd(_mm256_sub_pd(
                _mm256_loadu_pd(pa + j->cols + c),
                _mm256_loadu_pd(pb + j->cols + c)), vdiv);
            __m256d r2 = _mm256_div_pd(_mm256_sub_pd(
                _mm256_loadu_pd(pa + 2 * j->cols + c),
                _mm256_loadu_pd(pb + 2 * j->cols + c)), vdiv);
            __m256d r3 = _mm256_div_pd(_mm256_sub_pd(
                _mm256_loadu_pd(pa + 3 * j->cols + c),
                _mm256_loadu_pd(pb + 3 * j->cols + c)), vdiv);
            __m256d t0 = _mm256_unpacklo_pd(r0, r1);
            __m256d t1 = _mm256_unpackhi_pd(r0, r1);
            __m256d t2 = _mm256_unpacklo_pd(r2, r3);
            __m256d t3 = _mm256_unpackhi_pd(r2, r3);
            __m128 f0 = _mm256_cvtpd_ps(_mm256_permute2f128_pd(t0, t2, 0x20));
            __m128 f1 = _mm256_cvtpd_ps(_mm256_permute2f128_pd(t1, t3, 0x20));
            __m128 f2 = _mm256_cvtpd_ps(_mm256_permute2f128_pd(t0, t2, 0x31));
            __m128 f3 = _mm256_cvtpd_ps(_mm256_permute2f128_pd(t1, t3, 0x31));
            float *dst = j->o + (size_t)(j0 + c) * j->rows + i0 + r;
            _mm_storeu_ps(dst, f0);
            _mm_storeu_ps(dst + j->rows, f1);
            _mm_storeu_ps(dst + 2 * j->rows, f2);
            _mm_storeu_ps(dst + 3 * j->rows, f3);
        }
    }
    for (int r = 0; r < rfull; r++)
        for (int c = cfull; c < cb; c++)
            j->o[(size_t)(j0 + c) * j->rows + i0 + r] =
                (float)((j->a[(size_t)(i0 + r) * j->cols + j0 + c] -
                         j->b[(size_t)(i0 + r) * j->cols + j0 + c]) / j->div);
    for (int r = rfull; r < rb; r++)
        for (int c = 0; c < cb; c++)
            j->o[(size_t)(j0 + c) * j->rows + i0 + r] =
                (float)((j->a[(size_t)(i0 + r) * j->cols + j0 + c] -
                         j->b[(size_t)(i0 + r) * j->cols + j0 + c]) / j->div);
}
#endif

static void subdivtr_tile_scalar(const SubDivTrJob *j, int i0, int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    for (int r = 0; r < rb; r++)
        for (int c = 0; c < cb; c++)
            j->o[(size_t)(j0 + c) * j->rows + i0 + r] =
                (float)((j->a[(size_t)(i0 + r) * j->cols + j0 + c] -
                         j->b[(size_t)(i0 + r) * j->cols + j0 + c]) / j->div);
}

static void subdivtr_worker(void *arg, int id) {
    const SubDivTrJob *j = arg;
    for (int t = id; t < j->col_tiles; t += j->nt) {
        int j0 = t * TR2_B;
#ifdef TR_HAVE_AVX
        if (qf_isa_at_least(QF_ISA_AVX)) {
            for (int i0 = 0; i0 < j->rows; i0 += TR2_B)
                subdivtr_tile_avx(j, i0, j0);
            continue;
        }
#endif
        for (int i0 = 0; i0 < j->rows; i0 += TR2_B)
            subdivtr_tile_scalar(j, i0, j0);
    }
}

int ox_subdiv_trcast_supported(OnnxExec *x, const OnnxNode *sub,
                               const OnnxNode *div, const OnnxNode *tr,
                               const OnnxNode *cast) {
    if (!sub || !div || !tr || !cast) return 0;
    if (!sub->op_type || strcmp(sub->op_type, "Sub") ||
        !div->op_type || strcmp(div->op_type, "Div") ||
        !tr->op_type || strcmp(tr->op_type, "Transpose") ||
        !cast->op_type || strcmp(cast->op_type, "Cast"))
        return 0;
    if (sub->n_inputs != 2 || sub->n_outputs < 1 || !sub->outputs[0] ||
        div->n_inputs != 2 || div->n_outputs < 1 || !div->outputs[0] ||
        tr->n_inputs < 1 || tr->n_outputs < 1 || !tr->outputs[0] ||
        cast->n_inputs < 1 || cast->n_outputs < 1)
        return 0;
    if (!div->inputs[0] || strcmp(div->inputs[0], sub->outputs[0]) ||
        !tr->inputs[0] || strcmp(tr->inputs[0], div->outputs[0]) ||
        !cast->inputs[0] || strcmp(cast->inputs[0], tr->outputs[0]))
        return 0;
    if (!sub->inputs[0] || !sub->inputs[1] || !div->inputs[1]) return 0;
    Entry *ea = ox_map_find(x, sub->inputs[0]);
    Entry *eb = ox_map_find(x, sub->inputs[1]);
    Entry *ed = ox_map_find(x, div->inputs[1]);
    if (!ea || !eb || !ed || !ea->t || !eb->t || !ed->t ||
        !ea->t->data || !eb->t->data || !ed->t->data)
        return 0;
    const OtTensor *a = ea->t, *b = eb->t, *d = ed->t;
    if (a->dtype != ONNX_DOUBLE || b->dtype != ONNX_DOUBLE ||
        d->dtype != ONNX_DOUBLE || d->nelem != 1)
        return 0;
    if (a->ndim != b->ndim || a->ndim < 2) return 0;
    if (a->ndim == 3 && a->dim[0] != 1) return 0;
    for (int i = 0; i < a->ndim; i++)
        if (a->dim[i] != b->dim[i]) return 0;
    int rows = (int)a->dim[a->ndim - 2];
    int cols = (int)a->dim[a->ndim - 1];
    if (rows <= 0 || cols <= 0 || rows > 0x7fffffff || cols > 0x7fffffff)
        return 0;
    int nd = a->ndim;
    int perm[OX_MAX_DIM];
    const OnnxAttr *pa = onnx_attr(tr, "perm");
    for (int i = 0; i < nd; i++)
        perm[i] = pa && i < (int)pa->n_ints ? (int)pa->ints[i] : nd - 1 - i;
    if (nd == 2) {
        if (perm[0] != 1 || perm[1] != 0) return 0;
    } else if (nd == 3) {
        if (perm[0] != 0 || perm[1] != 2 || perm[2] != 1) return 0;
    } else {
        return 0;
    }
    int64_t to = 0;
    if (!ox_attr_i(cast, "to", &to) || to != ONNX_FLOAT) return 0;
    return 1;
}

int ox_exec_subdiv_trcast(OnnxExec *x, const OnnxNode *sub,
                          const OnnxNode *div, const OnnxNode *tr,
                          const OnnxNode *cast, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, sub->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, sub->inputs[1])->t;
    const OtTensor *dt = ox_map_find(x, div->inputs[1])->t;
    int nd = a->ndim;
    int rows = (int)a->dim[nd - 2];
    int cols = (int)a->dim[nd - 1];
    int64_t od[OX_MAX_DIM];
    if (nd == 2) {
        od[0] = cols;
        od[1] = rows;
    } else {
        od[0] = 1;
        od[1] = cols;
        od[2] = rows;
    }
    OtTensor *o = ox_ot_new_raw(ONNX_FLOAT, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    int nt = (o->nelem >= 65536 && par_threads() > 1) ? par_threads() : 1;
    SubDivTrJob j = { .a = (const double *)a->data,
                      .b = (const double *)b->data,
                      .o = (float *)o->data,
                      .div = ((const double *)dt->data)[0],
                      .rows = rows, .cols = cols,
                      .col_tiles = (cols + TR2_B - 1) / TR2_B, .nt = nt };
    par_run(nt, subdivtr_worker, &j);
    if (ox_map_put(x, cast->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- fused Transpose -> Split for the iSTFT tail --------------------------

typedef struct {
    const float *a;
    float *o0, *o1;
    int rows, cols, in_cols, half;
    int col_tiles, nt;
} TrSplitJob;

static void trsplit_tile(const TrSplitJob *j, int half, int i0, int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    const float *ab = j->a + (size_t)half * (size_t)j->half;
    float *ob = half ? j->o1 : j->o0;
    int rfull = rb & ~3, cfull = cb & ~3;
#if defined(__SSE2__) || defined(_M_X64)
    for (int r = 0; r < rfull; r += 4) {
        for (int c = 0; c < cfull; c += 4) {
            const float *src = ab + (size_t)(i0 + r) * j->in_cols + j0 + c;
            __m128 r0 = _mm_loadu_ps(src);
            __m128 r1 = _mm_loadu_ps(src + j->in_cols);
            __m128 r2 = _mm_loadu_ps(src + 2 * j->in_cols);
            __m128 r3 = _mm_loadu_ps(src + 3 * j->in_cols);
            _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
            float *dst = ob + (size_t)(j0 + c) * j->rows + i0 + r;
            _mm_storeu_ps(dst, r0);
            _mm_storeu_ps(dst + j->rows, r1);
            _mm_storeu_ps(dst + 2 * j->rows, r2);
            _mm_storeu_ps(dst + 3 * j->rows, r3);
        }
    }
#endif
    for (int r = 0; r < rfull; r++)
        for (int c = cfull; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                ab[(size_t)(i0 + r) * j->in_cols + j0 + c];
    for (int r = rfull; r < rb; r++)
        for (int c = 0; c < cb; c++)
            ob[(size_t)(j0 + c) * j->rows + i0 + r] =
                ab[(size_t)(i0 + r) * j->in_cols + j0 + c];
}

static void trsplit_worker(void *arg, int id) {
    const TrSplitJob *j = arg;
    int tasks = 2 * j->col_tiles;
    for (int t = id; t < tasks; t += j->nt) {
        int half = t / j->col_tiles;
        int j0 = (t % j->col_tiles) * TR2_B;
        for (int i0 = 0; i0 < j->rows; i0 += TR2_B)
            trsplit_tile(j, half, i0, j0);
    }
}

int ox_transpose_split_supported(const OtTensor *a, const OnnxNode *tr,
                                 const OnnxNode *sp) {
    if (!a || !tr || !sp || !a->data || a->dtype != ONNX_FLOAT) return 0;
    if (a->ndim != 3 || a->dim[0] != 1) return 0;
    if (a->dim[1] <= 0 || a->dim[2] <= 0 || a->dim[2] % 2) return 0;
    if (a->dim[1] > 0x7fffffff || a->dim[2] > 0x7fffffff) return 0;
    const OnnxAttr *pa = onnx_attr(tr, "perm");
    if (!pa || pa->n_ints != 3 || pa->ints[0] != 0 || pa->ints[1] != 2 ||
        pa->ints[2] != 1)
        return 0;
    if (sp->n_inputs != 1 || sp->n_outputs != 2) return 0;
    if (!sp->inputs[0] || strcmp(sp->inputs[0], tr->outputs[0])) return 0;
    if (!sp->outputs[0] || !sp->outputs[1]) return 0;
    int64_t axis = 0;
    ox_attr_i(sp, "axis", &axis);
    if (axis != 1) return 0;
    int64_t half = a->dim[2] / 2;
    const OnnxAttr *sa = onnx_attr(sp, "split");
    if (sa) {
        if (sa->n_ints != 2 || sa->ints[0] != half || sa->ints[1] != half)
            return 0;
    }
    return 1;
}

int ox_exec_transpose_split(OnnxExec *x, const OnnxNode *tr, const OnnxNode *sp,
                            char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, tr->inputs[0])->t;
    int rows = (int)a->dim[1];
    int in_cols = (int)a->dim[2];
    int half = in_cols / 2;
    int64_t od[3] = { 1, half, rows };
    OtTensor *o0 = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    OtTensor *o1 = ox_ot_new_raw(ONNX_FLOAT, 3, od);
    if (!o0 || !o1) {
        if (o0) ox_ot_release(o0);
        if (o1) ox_ot_release(o1);
        return ox_fail(err, cap, "out of memory");
    }
    int nt = (o0->nelem * 2 >= 65536 && par_threads() > 1) ? par_threads() : 1;
    TrSplitJob j = { .a = (const float *)a->data,
                     .o0 = (float *)o0->data, .o1 = (float *)o1->data,
                     .rows = rows, .cols = half, .in_cols = in_cols,
                     .half = half,
                     .col_tiles = (half + TR2_B - 1) / TR2_B, .nt = nt };
    par_run(nt, trsplit_worker, &j);
    if (ox_map_put(x, sp->outputs[0], o0)) {
        ox_ot_release(o0);
        ox_ot_release(o1);
        return ox_fail(err, cap, "out of memory");
    }
    if (ox_map_put(x, sp->outputs[1], o1)) {
        ox_ot_release(o1);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- fused scale (last-dim vector) -> transpose -> residual add ------------
// Vocoder residual blocks apply a per-channel gamma, transpose [B,T,C] to
// [B,C,T] and add a residual plane of the transposed shape. The multiply
// commutes with the transpose, so one tiled pass writes the sum directly and
// skips both the scaled intermediate and the transposed intermediate.

typedef struct {
    const float *a, *g, *r;
    float *o;
    int batches, rows, cols, col_tiles, nt, tr_first;
} ScaleTrAddJob;

static void scaletradd_tile_scalar(const ScaleTrAddJob *j, int b, int i0,
                                   int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    const float *ab = j->a + (size_t)b * (size_t)j->rows * (size_t)j->cols;
    const float *rbp = j->r + (size_t)b * (size_t)j->cols * (size_t)j->rows;
    float *ob = j->o + (size_t)b * (size_t)j->cols * (size_t)j->rows;
    for (int r = 0; r < rb; r++)
        for (int c = 0; c < cb; c++) {
            float m = ab[(size_t)(i0 + r) * j->cols + j0 + c] * j->g[j0 + c];
            size_t di = (size_t)(j0 + c) * j->rows + i0 + r;
            ob[di] = j->tr_first ? m + rbp[di] : rbp[di] + m;
        }
}

#ifdef TR_HAVE_AVX
__attribute__((target("avx")))
static void scaletradd_tile_avx(const ScaleTrAddJob *j, int b, int i0,
                                int j0) {
    int rb = j->rows - i0 < TR2_B ? j->rows - i0 : TR2_B;
    int cb = j->cols - j0 < TR2_B ? j->cols - j0 : TR2_B;
    const float *ab = j->a + (size_t)b * (size_t)j->rows * (size_t)j->cols;
    const float *rbp = j->r + (size_t)b * (size_t)j->cols * (size_t)j->rows;
    float *ob = j->o + (size_t)b * (size_t)j->cols * (size_t)j->rows;
    int rfull = rb & ~7, cfull = cb & ~7;
    for (int r = 0; r < rfull; r += 8) {
        for (int c = 0; c < cfull; c += 8) {
            const float *src = ab + (size_t)(i0 + r) * j->cols + j0 + c;
            __m256 g = _mm256_loadu_ps(j->g + j0 + c);
            __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(src), g);
            __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(src + j->cols), g);
            __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(src + 2 * j->cols), g);
            __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(src + 3 * j->cols), g);
            __m256 r4 = _mm256_mul_ps(_mm256_loadu_ps(src + 4 * j->cols), g);
            __m256 r5 = _mm256_mul_ps(_mm256_loadu_ps(src + 5 * j->cols), g);
            __m256 r6 = _mm256_mul_ps(_mm256_loadu_ps(src + 6 * j->cols), g);
            __m256 r7 = _mm256_mul_ps(_mm256_loadu_ps(src + 7 * j->cols), g);
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);
            __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
            __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
            __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
            __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
            __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
            __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
            __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
            __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
            __m256 c0 = _mm256_permute2f128_ps(s0, s4, 0x20);
            __m256 c1 = _mm256_permute2f128_ps(s1, s5, 0x20);
            __m256 c2 = _mm256_permute2f128_ps(s2, s6, 0x20);
            __m256 c3 = _mm256_permute2f128_ps(s3, s7, 0x20);
            __m256 c4 = _mm256_permute2f128_ps(s0, s4, 0x31);
            __m256 c5 = _mm256_permute2f128_ps(s1, s5, 0x31);
            __m256 c6 = _mm256_permute2f128_ps(s2, s6, 0x31);
            __m256 c7 = _mm256_permute2f128_ps(s3, s7, 0x31);
            float *dst = ob + (size_t)(j0 + c) * j->rows + i0 + r;
            const float *rp = rbp + (size_t)(j0 + c) * j->rows + i0 + r;
            __m256 v0 = _mm256_loadu_ps(rp);
            __m256 v1 = _mm256_loadu_ps(rp + j->rows);
            __m256 v2 = _mm256_loadu_ps(rp + 2 * j->rows);
            __m256 v3 = _mm256_loadu_ps(rp + 3 * j->rows);
            __m256 v4 = _mm256_loadu_ps(rp + 4 * j->rows);
            __m256 v5 = _mm256_loadu_ps(rp + 5 * j->rows);
            __m256 v6 = _mm256_loadu_ps(rp + 6 * j->rows);
            __m256 v7 = _mm256_loadu_ps(rp + 7 * j->rows);
            if (j->tr_first) {
                c0 = _mm256_add_ps(c0, v0); c1 = _mm256_add_ps(c1, v1);
                c2 = _mm256_add_ps(c2, v2); c3 = _mm256_add_ps(c3, v3);
                c4 = _mm256_add_ps(c4, v4); c5 = _mm256_add_ps(c5, v5);
                c6 = _mm256_add_ps(c6, v6); c7 = _mm256_add_ps(c7, v7);
            } else {
                c0 = _mm256_add_ps(v0, c0); c1 = _mm256_add_ps(v1, c1);
                c2 = _mm256_add_ps(v2, c2); c3 = _mm256_add_ps(v3, c3);
                c4 = _mm256_add_ps(v4, c4); c5 = _mm256_add_ps(v5, c5);
                c6 = _mm256_add_ps(v6, c6); c7 = _mm256_add_ps(v7, c7);
            }
            _mm256_storeu_ps(dst, c0);
            _mm256_storeu_ps(dst + j->rows, c1);
            _mm256_storeu_ps(dst + 2 * j->rows, c2);
            _mm256_storeu_ps(dst + 3 * j->rows, c3);
            _mm256_storeu_ps(dst + 4 * j->rows, c4);
            _mm256_storeu_ps(dst + 5 * j->rows, c5);
            _mm256_storeu_ps(dst + 6 * j->rows, c6);
            _mm256_storeu_ps(dst + 7 * j->rows, c7);
        }
    }
    for (int r = 0; r < rfull; r++)
        for (int c = cfull; c < cb; c++) {
            float m = ab[(size_t)(i0 + r) * j->cols + j0 + c] * j->g[j0 + c];
            size_t di = (size_t)(j0 + c) * j->rows + i0 + r;
            ob[di] = j->tr_first ? m + rbp[di] : rbp[di] + m;
        }
    for (int r = rfull; r < rb; r++)
        for (int c = 0; c < cb; c++) {
            float m = ab[(size_t)(i0 + r) * j->cols + j0 + c] * j->g[j0 + c];
            size_t di = (size_t)(j0 + c) * j->rows + i0 + r;
            ob[di] = j->tr_first ? m + rbp[di] : rbp[di] + m;
        }
}
#endif

static void scaletradd_worker(void *arg, int id) {
    const ScaleTrAddJob *j = arg;
    int tasks = j->batches * j->col_tiles;
#ifdef TR_HAVE_AVX
    if (qf_isa_at_least(QF_ISA_AVX)) {
        for (int t = id; t < tasks; t += j->nt) {
            int b = t / j->col_tiles;
            int j0 = (t % j->col_tiles) * TR2_B;
            for (int i0 = 0; i0 < j->rows; i0 += TR2_B)
                scaletradd_tile_avx(j, b, i0, j0);
        }
        return;
    }
#endif
    for (int t = id; t < tasks; t += j->nt) {
        int b = t / j->col_tiles;
        int j0 = (t % j->col_tiles) * TR2_B;
        for (int i0 = 0; i0 < j->rows; i0 += TR2_B)
            scaletradd_tile_scalar(j, b, i0, j0);
    }
}

static const OtTensor *scaletradd_pick(OnnxExec *x, const OnnxNode *mul,
                                      const OnnxNode *tr, const OnnxNode *add,
                                      const OtTensor **pin,
                                      const OtTensor **pscale,
                                      const OtTensor **pres) {
    if (!mul || !tr || !add || !mul->op_type || !tr->op_type || !add->op_type)
        return NULL;
    if (strcmp(mul->op_type, "Mul") || strcmp(tr->op_type, "Transpose") ||
        strcmp(add->op_type, "Add"))
        return NULL;
    if (mul->n_inputs != 2 || tr->n_inputs != 1 || add->n_inputs != 2 ||
        mul->n_outputs < 1 || tr->n_outputs < 1 || add->n_outputs < 1)
        return NULL;
    if (!mul->outputs[0] || !tr->outputs[0] || !add->outputs[0] ||
        !mul->inputs[0] || !mul->inputs[1] || !tr->inputs[0] ||
        !add->inputs[0] || !add->inputs[1])
        return NULL;
    if (strcmp(tr->inputs[0], mul->outputs[0])) return NULL;
    const char *res_name = NULL;
    if (!strcmp(add->inputs[0], tr->outputs[0])) res_name = add->inputs[1];
    else if (!strcmp(add->inputs[1], tr->outputs[0])) res_name = add->inputs[0];
    else return NULL;
    const OnnxAttr *pa = onnx_attr(tr, "perm");
    if (!pa || pa->n_ints != 3 || pa->ints[0] != 0 || pa->ints[1] != 2 ||
        pa->ints[2] != 1)
        return NULL;
    Entry *em0 = ox_map_find(x, mul->inputs[0]);
    Entry *em1 = ox_map_find(x, mul->inputs[1]);
    Entry *er = ox_map_find(x, res_name);
    if (!er || !er->t || er->t->dtype != ONNX_FLOAT || !er->t->data)
        return NULL;
    for (int k = 0; k < 2; k++) {
        Entry *ein = k ? em1 : em0;
        Entry *esc = k ? em0 : em1;
        if (!ein || !esc || !ein->t || !esc->t || !ein->t->data ||
            !esc->t->data || ein->t->dtype != ONNX_FLOAT ||
            esc->t->dtype != ONNX_FLOAT || ein->t->ndim != 3)
            continue;
        const OtTensor *in = ein->t, *sc = esc->t, *res = er->t;
        int64_t B = in->dim[0], T = in->dim[1], C = in->dim[2];
        if (B <= 0 || T <= 0 || C <= 0 || B > 0x7fffffff ||
            T > 0x7fffffff || C > 0x7fffffff)
            continue;
        if ((int64_t)sc->nelem != C) continue;
        if (!(sc->ndim == 1 ||
              (sc->ndim == 3 && sc->dim[0] == 1 && sc->dim[1] == 1 &&
               sc->dim[2] == C)))
            continue;
        if (res->ndim != 3 || res->dim[0] != B || res->dim[1] != C ||
            res->dim[2] != T)
            continue;
        if (pin) *pin = in;
        if (pscale) *pscale = sc;
        if (pres) *pres = res;
        return in;
    }
    return NULL;
}

int ox_scale_transpose_add_supported(OnnxExec *x, const OnnxNode *mul,
                                     const OnnxNode *tr, const OnnxNode *add) {
    return scaletradd_pick(x, mul, tr, add, NULL, NULL, NULL) != NULL;
}

int ox_exec_scale_transpose_add(OnnxExec *x, const OnnxNode *mul,
                                const OnnxNode *tr, const OnnxNode *add,
                                char *err, size_t cap) {
    const OtTensor *in = NULL, *sc = NULL, *res = NULL;
    if (!scaletradd_pick(x, mul, tr, add, &in, &sc, &res))
        return ox_fail(err, cap, "scale+transpose+add: unsupported shapes");
    OtTensor *o = ox_ot_new_raw(ONNX_FLOAT, 3, res->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    int B = (int)in->dim[0], T = (int)in->dim[1], C = (int)in->dim[2];
    int tr_first = !strcmp(add->inputs[0], tr->outputs[0]);
    int nt = (o->nelem >= 65536 && par_threads() > 1) ? par_threads() : 1;
    ScaleTrAddJob j = { (const float *)in->data, (const float *)sc->data,
                        (const float *)res->data, (float *)o->data,
                        B, T, C, (C + TR2_B - 1) / TR2_B, nt, tr_first };
    par_run(nt, scaletradd_worker, &j);
    if (ox_map_put(x, add->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

int ox_exec_transpose_cast(OnnxExec *x, const OnnxNode *tr, const OnnxNode *cast,
                           char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, tr->inputs[0])->t;
    int nd = a->ndim;
    int perm[OX_MAX_DIM];
    const OnnxAttr *pa = onnx_attr(tr, "perm");
    for (int i = 0; i < nd; i++)
        perm[i] = pa && i < (int)pa->n_ints ? (int)pa->ints[i] : nd - 1 - i;
    int64_t od[OX_MAX_DIM] = {0};
    for (int i = 0; i < nd; i++) od[i] = a->dim[perm[i]];
    int64_t to = 0;
    if (!ox_attr_i(cast, "to", &to))
        return ox_fail(err, cap, "Cast without 'to'");
    OtTensor *o = ox_ot_new_raw((int)to, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    int r2, c2, batches = 1;
    if (nd == 2) {
        r2 = (int)a->dim[0];
        c2 = (int)a->dim[1];
    } else {
        batches = (int)a->dim[0];
        r2 = (int)a->dim[1];
        c2 = (int)a->dim[2];
    }
    int to_double = to == ONNX_DOUBLE;
    int nt = (o->nelem >= 65536 && par_threads() > 1) ? par_threads() : 1;
    TrCastJob j = { .a = a->data, .o = o->data, .rows = r2, .cols = c2,
                    .batches = batches,
                    .col_tiles = (c2 + TR2_B - 1) / TR2_B,
                    .row_tiles = (r2 + TRCAST_RB - 1) / TRCAST_RB,
                    .nt = nt, .to_double = to_double };
    par_run(nt, trcast_worker, &j);
    if (ox_map_put(x, cast->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

int ox_exec_transpose(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int nd = a->ndim;
    int perm[OX_MAX_DIM];
    const OnnxAttr *pa = onnx_attr(n, "perm");
    for (int i = 0; i < nd; i++)
        perm[i] = pa && i < (int)pa->n_ints ? (int)pa->ints[i] : nd - 1 - i;
    int64_t od[OX_MAX_DIM] = {0};
    for (int i = 0; i < nd; i++) od[i] = a->dim[perm[i]];
    // A transpose that only moves size-1 axes has the identical memory
    // layout: share the buffer instead of copying (common in attention).
    int identity = 1, last_src = -1;
    for (int i = 0; i < nd; i++) {
        int s = perm[i];
        if (a->dim[s] == 1) continue;
        if (s < last_src) { identity = 0; break; }
        last_src = s;
    }
    if (identity) {
        OtTensor *alias = ox_ot_alias_view(a->dtype, nd, od, a);
        if (alias) {
            if (ox_map_put(x, n->outputs[0], alias)) {
                ox_ot_release(alias);
                return ox_fail(err, cap, "out of memory");
            }
            return 0;
        }
    }
    OtTensor *o = ox_ot_new_raw(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t as[OX_MAX_DIM], os[OX_MAX_DIM];
    ox_strides_of(a->dim, nd, as);
    ox_strides_of(od, nd, os);
    size_t es = ox_dtype_size(a->dtype);
    int r2 = -1, c2 = -1, batches = 1, isf64 = 0;
    if (a->dtype == ONNX_FLOAT || a->dtype == ONNX_DOUBLE) {
        if (nd == 2 && perm[0] == 1 && perm[1] == 0) {
            r2 = (int)a->dim[0];
            c2 = (int)a->dim[1];
        } else if (nd == 3 && perm[0] == 0 && perm[1] == 2 &&
                   perm[2] == 1) {
            batches = (int)a->dim[0];
            r2 = (int)a->dim[1];
            c2 = (int)a->dim[2];
        }
        isf64 = a->dtype == ONNX_DOUBLE;
    }
    if (r2 >= 0 && c2 >= 0) {
        int nt = (o->nelem >= 65536 && par_threads() > 1) ? par_threads() : 1;
        int ctiles = (c2 + TR2_B - 1) / TR2_B;
        if (isf64) {
            Tr2DJob j = { .a = (const double *)a->data,
                          .o = (double *)o->data,
                          .rows = r2, .cols = c2, .batches = batches,
                          .col_tiles = ctiles, .nt = nt };
            par_run(nt, tr2d_worker, &j);
        } else {
            Tr2Job j = { .a = (const float *)a->data, .o = (float *)o->data,
                         .rows = r2, .cols = c2, .batches = batches,
                         .col_tiles = ctiles, .nt = nt };
            par_run(nt, tr2_worker, &j);
        }
    } else if (nd == 3 && perm[0] == 1 && perm[1] == 0 && perm[2] == 2 &&
               (int64_t)o->nelem <= INT32_MAX) {
        // [R,C,K] -> [C,R,K]: the innermost K elements stay contiguous, so
        // move whole rows instead of walking an odometer per element.
        int R = (int)a->dim[0], C = (int)a->dim[1], K = (int)a->dim[2];
        size_t rowb = (size_t)K * es;
        for (int r = 0; r < R; r++)
            for (int c = 0; c < C; c++)
                memcpy((char *)o->data + ((size_t)c * (size_t)R + r) * rowb,
                       (const char *)a->data + ((size_t)r * (size_t)C + c) * rowb,
                       rowb);
    } else if (o->nelem >= 65536 && par_threads() > 1) {
        TrJob j = { .a = a->data, .o = o->data, .nd = nd, .es = es, .n = o->nelem };
        memcpy(j.od, od, sizeof(int64_t) * (size_t)nd);
        memcpy(j.as, as, sizeof(size_t) * (size_t)nd);
        memcpy(j.perm, perm, sizeof(int) * (size_t)nd);
        par_run(par_threads(), tr_worker, &j);
    } else {
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < o->nelem; k++) {
        size_t src = 0;
        for (int i = 0; i < nd; i++) src += (size_t)idx[i] * as[perm[i]];
        memcpy((char *)o->data + k * es, (const char *)a->data + src * es, es);
        for (int i = nd - 1; i >= 0; i--) {
            if (++idx[i] < od[i]) break;
            idx[i] = 0;
        }
    }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_concat(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    int64_t axis = 0;
    if (!ox_attr_i(n, "axis", &axis)) return ox_fail(err, cap, "Concat without axis");
    int nd = ox_map_find(x, n->inputs[0])->t->ndim;
    if (axis < 0) axis += nd;
    int64_t od[OX_MAX_DIM];
    const OtTensor *first = ox_map_find(x, n->inputs[0])->t;
    for (int i = 0; i < nd; i++) od[i] = first->dim[i];
    od[axis] = 0;
    for (int j = 0; j < n->n_inputs; j++)
        od[axis] += ox_map_find(x, n->inputs[j])->t->dim[axis];
    OtTensor *o = ox_ot_new_raw(first->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(first->dtype), os[OX_MAX_DIM];
    ox_strides_of(od, nd, os);
    size_t off = 0;
    size_t inner = os[axis], outer = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)od[i];
    size_t orow = (size_t)od[axis] * inner;   // one outer block of the output
    for (int j = 0; j < n->n_inputs; j++) {
        const OtTensor *t = ox_map_find(x, n->inputs[j])->t;
        size_t bs = (size_t)t->dim[axis], chunk = bs * inner;
        for (size_t r = 0; r < outer; r++)
            memcpy((char *)o->data + (r * orow + off) * es,
                   (const char *)t->data + r * chunk * es, chunk * es);
        off += chunk;
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_flatten(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int64_t axis = 1;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis > a->ndim)
        return ox_fail(err, cap, "flatten axis out of range");
    int64_t d0 = 1, d1 = 1;
    for (int i = 0; i < axis; i++) d0 *= a->dim[i];
    for (int i = (int)axis; i < a->ndim; i++) d1 *= a->dim[i];
    int64_t od[2] = { d0, d1 };
    OtTensor *o = ox_ot_alias_view(a->dtype, 2, od, a);
    if (!o) {
        o = ox_ot_new_raw(a->dtype, 2, od);
        if (!o) return ox_fail(err, cap, "out of memory");
        memcpy(o->data, a->data, a->nelem * ox_dtype_size(a->dtype));
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_identity(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    OtTensor *o = ox_ot_alias_view(a->dtype, a->ndim, a->dim, a);
    if (!o) {
        o = ox_ot_new_raw(a->dtype, a->ndim, a->dim);
        if (!o) return ox_fail(err, cap, "out of memory");
        memcpy(o->data, a->data, a->nelem * ox_dtype_size(a->dtype));
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_squeeze(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *axes = n->n_inputs > 1 && n->inputs[1][0]
                           ? ox_map_find(x, n->inputs[1])->t : NULL;
    int keep[OX_MAX_DIM];
    for (int i = 0; i < a->ndim; i++) keep[i] = 1;
    if (axes) {
        for (size_t i = 0; i < axes->nelem; i++) {
            int64_t ax = ox_i64_at(axes, i);
            if (ax < 0) ax += a->ndim;
            keep[ax] = 0;
        }
    } else {
        for (int i = 0; i < a->ndim; i++)
            if (a->dim[i] == 1) keep[i] = 0;
    }
    int64_t od[OX_MAX_DIM];
    int nd = 0;
    for (int i = 0; i < a->ndim; i++) if (keep[i]) od[nd++] = a->dim[i];
    OtTensor *o = ox_ot_alias_view(a->dtype, nd, od, a);
    if (!o) {
        o = ox_ot_new_raw(a->dtype, nd, od);
        if (!o) return ox_fail(err, cap, "out of memory");
        memcpy(o->data, a->data, a->nelem * ox_dtype_size(a->dtype));
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_unsqueeze(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *axes = ox_map_find(x, n->inputs[1])->t;
    int nd = a->ndim + (int)axes->nelem;
    if (nd > OX_MAX_DIM) return ox_fail(err, cap, "rank too large");
    int insert[OX_MAX_DIM] = {0};
    for (size_t i = 0; i < axes->nelem; i++) {
        int64_t ax = ox_i64_at(axes, i);
        if (ax < 0) ax += nd;
        if (ax < 0 || ax >= nd) return ox_fail(err, cap, "axis out of range");
        insert[ax] = 1;
    }
    int64_t od[OX_MAX_DIM];
    int j = 0;
    for (int i = 0; i < nd; i++)
        od[i] = insert[i] ? 1 : a->dim[j++];
    OtTensor *o = ox_ot_alias_view(a->dtype, nd, od, a);
    if (!o) {
        o = ox_ot_new_raw(a->dtype, nd, od);
        if (!o) return ox_fail(err, cap, "out of memory");
        memcpy(o->data, a->data, a->nelem * ox_dtype_size(a->dtype));
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- gather / slice / split ----------------------------------------------

int ox_exec_gather(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *idx = ox_map_find(x, n->inputs[1])->t;
    int64_t axis = 0;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    int64_t od[OX_MAX_DIM] = {0};
    int nd = 0;
    for (int i = 0; i < axis; i++) od[nd++] = a->dim[i];
    for (int i = 0; i < idx->ndim; i++) od[nd++] = idx->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) od[nd++] = a->dim[i];
    if (nd > OX_MAX_DIM) return ox_fail(err, cap, "rank too large");
    OtTensor *o = ox_ot_new_raw(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    size_t dsize = (size_t)a->dim[axis], es = ox_dtype_size(a->dtype);
    for (size_t i = 0; i < idx->nelem; i++) {
        int64_t k = ox_i64_at(idx, i);
        if (k < 0) k += (int64_t)dsize;
        if (k < 0 || k >= (int64_t)dsize) { ox_ot_release(o); return ox_fail(err, cap, "gather index out of range"); }
        for (size_t r = 0; r < outer; r++)
            memcpy((char *)o->data + (r * idx->nelem + i) * inner * es,
                   (const char *)a->data + (r * dsize + (size_t)k) * inner * es,
                   inner * es);
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// Normalize a slice index like numpy: clamp to [0, dim].
int64_t ox_slice_norm(int64_t v, int64_t dim, int64_t step) {
    if (v < 0) v += dim;
    if (step > 0) {
        if (v < 0) v = 0;
        if (v > dim) v = dim;
    } else {
        if (v < 0) v = -1;
        if (v >= dim) v = dim - 1;
    }
    return v;
}

int ox_exec_slice(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *starts = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *ends = ox_map_find(x, n->inputs[2])->t;
    const OtTensor *axes = n->n_inputs > 3 && n->inputs[3][0]
                           ? ox_map_find(x, n->inputs[3])->t : NULL;
    const OtTensor *st = n->n_inputs > 4 && n->inputs[4][0]
                          ? ox_map_find(x, n->inputs[4])->t : NULL;
    int nd = a->ndim;
    int64_t begin[OX_MAX_DIM] = {0}, stepv[OX_MAX_DIM], count[OX_MAX_DIM];
    for (int i = 0; i < nd; i++) { stepv[i] = 1; count[i] = a->dim[i]; }
    for (size_t i = 0; i < starts->nelem; i++) {
        int64_t ax = axes ? ox_i64_at(axes, i) : (int64_t)i;
        if (ax < 0) ax += nd;
        if (ax < 0 || ax >= nd) return ox_fail(err, cap, "slice axis out of range");
        int64_t step = st ? ox_i64_at(st, i) : 1;
        if (!step) return ox_fail(err, cap, "slice step 0");
        int64_t dim = a->dim[ax];
        int64_t s = ox_slice_norm(ox_i64_at(starts, i), dim, step);
        int64_t e = ox_slice_norm(ox_i64_at(ends, i), dim, step);
        int64_t c;
        if (step > 0) c = e > s ? (e - s + step - 1) / step : 0;
        else c = s > e ? (s - e + (-step) - 1) / (-step) : 0;
        begin[ax] = s; stepv[ax] = step; count[ax] = c;
    }
    int64_t od[OX_MAX_DIM] = {0};
    for (int i = 0; i < nd; i++) od[i] = count[i];
    OtTensor *o = ox_ot_new_raw(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t as[OX_MAX_DIM], os[OX_MAX_DIM];
    ox_strides_of(a->dim, nd, as);
    ox_strides_of(od, nd, os);
    size_t es = ox_dtype_size(a->dtype);
    // Fast path: the last axis is contiguous when step is 1, and full trailing
    // axes fold into one block. Copy a block per outer index instead of one
    // element per odometer step.
    int fold = nd - 1;
    if (stepv[fold] == 1 && o->nelem > 0) {
        int kd = fold;
        int full = begin[fold] == 0 && count[fold] == a->dim[fold];
        while (full && kd > 0 && stepv[kd - 1] == 1 &&
               begin[kd - 1] == 0 && count[kd - 1] == a->dim[kd - 1])
            kd--;
        size_t span = 1;
        for (int i = kd; i <= fold; i++) span *= (size_t)count[i];
        size_t outer = 1;
        for (int i = 0; i < kd; i++) outer *= (size_t)count[i];
        size_t inner_base = 0;
        for (int i = kd; i < nd; i++)
            inner_base += (size_t)begin[i] * as[i];
        if (span > 0 && outer > 0) {
            int idx[OX_MAX_DIM] = {0};
            char *dst = (char *)o->data;
            for (size_t r = 0; r < outer; r++) {
                size_t src = inner_base;
                for (int i = 0; i < kd; i++)
                    src += (size_t)(begin[i] + (int64_t)idx[i] * stepv[i]) * as[i];
                memcpy(dst, (const char *)a->data + src * es, span * es);
                dst += span * es;
                for (int i = kd - 1; i >= 0; i--) {
                    if (++idx[i] < count[i]) break;
                    idx[i] = 0;
                }
            }
        }
    } else {
        int idx[OX_MAX_DIM] = {0};
        for (size_t k = 0; k < o->nelem; k++) {
            size_t src = 0;
            for (int i = 0; i < nd; i++)
                src += (size_t)(begin[i] + (int64_t)idx[i] * stepv[i]) * as[i];
            memcpy((char *)o->data + k * es, (const char *)a->data + src * es, es);
            for (int i = nd - 1; i >= 0; i--) {
                if (++idx[i] < od[i]) break;
                idx[i] = 0;
            }
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_split(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int64_t axis = 0;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    const OtTensor *sizes = n->n_inputs > 1 && n->inputs[1][0]
                            ? ox_map_find(x, n->inputs[1])->t : NULL;
    int nout = n->n_outputs;
    int64_t base[OX_MAX_DIM];
    for (int i = 0; i < a->ndim; i++) base[i] = a->dim[i];
    size_t es = ox_dtype_size(a->dtype);
    size_t outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    int64_t off = 0;
    int64_t def = 0;
    if (!sizes) {
        int64_t nout_attr = nout;
        ox_attr_i(n, "num_outputs", &nout_attr);
        if (!(a->dim[axis] % nout_attr)) def = a->dim[axis] / nout_attr;
    }
    for (int j = 0; j < nout; j++) {
        int64_t part = sizes ? ox_i64_at(sizes, j) : def ? def
                        : (j == nout - 1 ? a->dim[axis] - off : 0);
        if (part < 0) part = a->dim[axis] - off;
        int64_t od[OX_MAX_DIM];
        for (int i = 0; i < a->ndim; i++) od[i] = base[i];
        od[axis] = part;
        OtTensor *o = ox_ot_new_raw(a->dtype, a->ndim, od);
        if (!o) return ox_fail(err, cap, "out of memory");
        for (size_t r = 0; r < outer; r++)
            memcpy((char *)o->data + r * (size_t)part * inner * es,
                   (const char *)a->data + (r * (size_t)a->dim[axis] + (size_t)off) * inner * es,
                   (size_t)part * inner * es);
        if (ox_map_put(x, n->outputs[j], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
        off += part;
    }
    return 0;
}

// ---- pad / expand / range / clip / mod -----------------------------------

int ox_exec_pad(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *pads = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *val = n->n_inputs > 2 && n->inputs[2][0]
                          ? ox_map_find(x, n->inputs[2])->t : NULL;
    const OnnxAttr *mode = onnx_attr(n, "mode");
    if (mode && mode->s && strcmp(mode->s, "constant"))
        return ox_fail(err, cap, "pad mode '%s' not implemented", mode->s);
    int nd = a->ndim;
    if (pads->nelem != (size_t)(2 * nd)) return ox_fail(err, cap, "pad count mismatch");
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd; i++)
        od[i] = a->dim[i] + ox_i64_at(pads, i) + ox_i64_at(pads, nd + i);
    OtTensor *o = ox_ot_new_raw(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(a->dtype);
    double fill = 0;
    if (val && val->nelem) {
        if (val->dtype == ONNX_FLOAT) fill = fp(val)[0];
        else if (val->dtype == ONNX_INT64) fill = (double)ox_i64_at(val, 0);
        else if (val->dtype == ONNX_INT32) fill = (double)((const int32_t *)val->data)[0];
    }
    for (size_t i = 0; i < o->nelem; i++) {
        if (o->dtype == ONNX_FLOAT) fw(o)[i] = (float)fill;
        else if (o->dtype == ONNX_INT64) ((int64_t *)o->data)[i] = (int64_t)fill;
        else if (o->dtype == ONNX_INT32) ((int32_t *)o->data)[i] = (int32_t)fill;
    }
    size_t as[OX_MAX_DIM], os[OX_MAX_DIM];
    ox_strides_of(a->dim, nd, as);
    ox_strides_of(od, nd, os);
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < o->nelem; k++) {
        int inside = 1;
        size_t src = 0;
        for (int i = 0; i < nd; i++) {
            int64_t p = (int64_t)idx[i] - ox_i64_at(pads, i);
            if (p < 0 || p >= a->dim[i]) { inside = 0; break; }
            src += (size_t)p * as[i];
        }
        if (inside) memcpy((char *)o->data + k * es, (const char *)a->data + src * es, es);
        for (int i = nd - 1; i >= 0; i--) {
            if (++idx[i] < od[i]) break;
            idx[i] = 0;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_expand(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *shp = ox_map_find(x, n->inputs[1])->t;
    int tn = (int)shp->nelem;
    int ra = a->ndim;
    int nd = tn > ra ? tn : ra;
    if (nd > OX_MAX_DIM) return ox_fail(err, cap, "rank too large");
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd; i++) {
        int j = i - (nd - ra);
        int k = i - (nd - tn);
        int64_t da = j >= 0 ? a->dim[j] : 1;
        int64_t dt = k >= 0 ? ox_i64_at(shp, (size_t)k) : 1;
        if (dt < 0) return ox_fail(err, cap, "expand negative size");
        if (da == dt) od[i] = da;
        else if (da == 1) od[i] = dt;
        else if (dt == 1) od[i] = da;
        else return ox_fail(err, cap, "expand shape mismatch");
    }
    OtTensor *o = ox_ot_new_raw(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t sa[OX_MAX_DIM];
    ox_bcast_strides(a, od, nd, sa);
    size_t es = ox_dtype_size(a->dtype);
    if (nd > 0 && o->nelem > 0 && sa[nd - 1] == 1) {
        int row_bcast = 1;
        for (int i = 0; i + 1 < nd; i++)
            if (sa[i] != 0) { row_bcast = 0; break; }
        if (row_bcast) {
            // Input is a contiguous [K] row broadcast across leading dims
            // (the common [2400] -> [1,F,2400] case): plain repeated copy.
            size_t row = (size_t)od[nd - 1];
            size_t bytes = row * es;
            size_t rows = o->nelem / (row ? row : 1);
            char *dst = o->data;
            for (size_t r = 0; r < rows; r++)
                memcpy(dst + r * bytes, a->data, bytes);
            if (ox_map_put(x, n->outputs[0], o)) {
                ox_ot_release(o);
                return ox_fail(err, cap, "out of memory");
            }
            return 0;
        }
    }
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < o->nelem; k++) {
        size_t src = 0;
        for (int i = 0; i < nd; i++) src += (size_t)idx[i] * sa[i];
        memcpy((char *)o->data + k * es, (const char *)a->data + src * es, es);
        for (int i = nd - 1; i >= 0; i--) {
            if (++idx[i] < od[i]) break;
            idx[i] = 0;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_tile(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *rep = ox_map_find(x, n->inputs[1])->t;
    if ((int)rep->nelem != a->ndim)
        return ox_fail(err, cap, "tile repeats rank mismatch");
    int64_t od[OX_MAX_DIM];
    int nd = a->ndim;
    for (int i = 0; i < nd; i++) {
        int64_t r = ox_i64_at(rep, (size_t)i);
        if (r < 0) return ox_fail(err, cap, "tile negative repeat");
        if (a->dim[i] > 0 && r > INT64_MAX / a->dim[i])
            return ox_fail(err, cap, "tile output size overflow");
        od[i] = a->dim[i] * r;
    }
    OtTensor *o = ox_ot_new_raw(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(a->dtype);
    size_t os[OX_MAX_DIM], as[OX_MAX_DIM];
    ox_strides_of(od, nd, os);
    ox_strides_of(a->dim, nd, as);
    for (size_t k = 0; k < o->nelem; k++) {
        size_t rem = k, src = 0;
        for (int i = 0; i < nd; i++) {
            size_t c = rem / os[i];
            rem %= os[i];
            if (a->dim[i] > 0) src += (c % (size_t)a->dim[i]) * as[i];
        }
        memcpy((char *)o->data + k * es, (const char *)a->data + src * es, es);
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_range(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *s = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *l = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *d = ox_map_find(x, n->inputs[2])->t;
    // Integer ranges use exact arithmetic: a double cannot even represent
    // two adjacent int64 values above 2^53, so the old path produced an empty
    // tensor for start=2^60, limit=start+3, delta=1.
    int is_int = s->dtype != ONNX_FLOAT && s->dtype != ONNX_DOUBLE;
    if (is_int) {
        int64_t start = ox_i64_at(s, 0), limit = ox_i64_at(l, 0);
        int64_t delta = ox_i64_at(d, 0);
        if (delta == 0) return ox_fail(err, cap, "range delta 0");
        __int128 diff = (__int128)limit - (__int128)start;
        __int128 dv = delta;
        __int128 q = diff / dv, r = diff % dv;
        // ceil(diff/dv): add one when the truncated remainder has the same
        // sign as the divisor (so the exact quotient is above q).
        __int128 cnt = q + ((r != 0 && ((diff > 0) == (dv > 0))) ? 1 : 0);
        if (cnt < 0) cnt = 0;
        if (cnt > (__int128)INT64_MAX)
            return ox_fail(err, cap, "range length too large");
        int64_t count = (int64_t)cnt;
        int64_t od[1] = { count };
        OtTensor *o = ox_ot_new(s->dtype, 1, od);
        if (!o) return ox_fail(err, cap, "out of memory");
        for (int64_t i = 0; i < count; i++)
            ox_i_store(o, (size_t)i,
                    (int64_t)((__int128)start + (__int128)i * (__int128)delta));
        if (ox_map_put(x, n->outputs[0], o)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "out of memory");
        }
        return 0;
    }
    double start = fp(s)[0], limit = fp(l)[0], delta = fp(d)[0];
    if (delta == 0) return ox_fail(err, cap, "range delta 0");
    int64_t count = (int64_t)ceil((limit - start) / delta);
    if (count < 0) count = 0;
    int64_t od[1] = { count };
    OtTensor *o = ox_ot_new(s->dtype, 1, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    for (int64_t i = 0; i < count; i++)
        fw(o)[i] = (float)(start + (double)i * delta);
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_clip(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *lo = n->n_inputs > 1 && n->inputs[1][0] ? ox_map_find(x, n->inputs[1])->t : NULL;
    const OtTensor *hi = n->n_inputs > 2 && n->inputs[2][0] ? ox_map_find(x, n->inputs[2])->t : NULL;
    OtTensor *o = ox_ot_new_raw(a->dtype, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    if (a->dtype == ONNX_INT64) {
        const int64_t *x = a->data;
        int64_t *y = o->data;
        int64_t lov = lo ? ox_i64_at(lo, 0) : INT64_MIN;
        int64_t hiv = hi ? ox_i64_at(hi, 0) : INT64_MAX;
        for (size_t i = 0; i < a->nelem; i++) y[i] = x[i] < lov ? lov : x[i] > hiv ? hiv : x[i];
    } else if (a->dtype == ONNX_INT32) {
        const int32_t *x = a->data;
        int32_t *y = o->data;
        int32_t lov = lo ? ((const int32_t *)lo->data)[0] : INT32_MIN;
        int32_t hiv = hi ? ((const int32_t *)hi->data)[0] : INT32_MAX;
        for (size_t i = 0; i < a->nelem; i++) y[i] = x[i] < lov ? lov : x[i] > hiv ? hiv : x[i];
    } else {
        float lov = lo && lo->nelem ? fp(lo)[0] : -INFINITY;
        float hiv = hi && hi->nelem ? fp(hi)[0] : INFINITY;
        for (size_t i = 0; i < a->nelem; i++) {
            float v = fp(a)[i];
            fw(o)[i] = v < lov ? lov : v > hiv ? hiv : v;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_mod(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    int64_t fmod = 0;
    ox_attr_i(n, "fmod", &fmod);
    int nd;
    int64_t od[OX_MAX_DIM];
    if (ox_bcast_dims(a, b, od, &nd)) return ox_fail(err, cap, "shape mismatch");
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM];
    ox_bcast_strides(a, od, nd, sa);
    ox_bcast_strides(b, od, nd, sb);
    size_t n_out = 1;
    for (int i = 0; i < nd; i++) n_out *= (size_t)od[i];
    OtTensor *o = ox_ot_new_raw(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t ia = 0, ib = 0;
    int is_int = a->dtype != ONNX_FLOAT && a->dtype != ONNX_DOUBLE;
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < n_out; k++) {
        if (is_int) {
            int64_t x = ox_i64_at(a, ia), y = ox_i64_at(b, ib);
            int64_t r = 0;
            if (y != 0) {
                r = x % y;
                if (!fmod && r != 0 && ((r < 0) != (y < 0))) r += y;
            }
            ox_i_store(o, k, r);
        } else {
            float x = fp(a)[ia], y = fp(b)[ib];
            fw(o)[k] = fmod ? fmodf(x, y) : x - y * floorf(x / y);
        }
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < od[d]) { ia += sa[d]; ib += sb[d]; break; }
            idx[d] = 0;
            ia -= sa[d] * (od[d] - 1);
            ib -= sb[d] * (od[d] - 1);
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}


int ox_exec_constant(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OnnxAttr *v = onnx_attr(n, "value");
    OtTensor *o = NULL;
    if (v && v->t) {
        o = ox_ot_from_onnx(v->t);
    } else {
        // Scalar forms used by converters for shape arithmetic.
        int64_t id[1] = {1};
        const OnnxAttr *vi = onnx_attr(n, "value_int");
        const OnnxAttr *vf = onnx_attr(n, "value_float");
        const OnnxAttr *vfl = onnx_attr(n, "value_floats");
        const OnnxAttr *vin = onnx_attr(n, "value_ints");
        if (vi) {
            o = ox_ot_new(ONNX_INT64, 0, id);
            if (o) ((int64_t *)o->data)[0] = vi->i;
        } else if (vf) {
            o = ox_ot_new(ONNX_FLOAT, 0, id);
            if (o) fw(o)[0] = (float)vf->f;
        } else if (vfl && vfl->n_floats) {
            id[0] = (int64_t)vfl->n_floats;
            o = ox_ot_new(ONNX_FLOAT, 1, id);
            if (o) for (size_t i = 0; i < vfl->n_floats; i++) fw(o)[i] = (float)vfl->floats[i];
        } else if (vin && vin->n_ints) {
            id[0] = (int64_t)vin->n_ints;
            o = ox_ot_new(ONNX_INT64, 1, id);
            if (o) for (size_t i = 0; i < vin->n_ints; i++) ((int64_t *)o->data)[i] = vin->ints[i];
        }
    }
    if (!o) return ox_fail(err, cap, "Constant without a usable value");
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_constant_of_shape(OnnxExec *x, const OnnxNode *n,
                                  char *err, size_t cap) {
    const OtTensor *sh = ox_map_find(x, n->inputs[0])->t;
    if (sh->dtype != ONNX_INT64)
        return ox_fail(err, cap, "ConstantOfShape: shape must be int64");
    if (sh->nelem > OX_MAX_DIM) return ox_fail(err, cap, "ConstantOfShape: rank too high");
    int64_t dims[OX_MAX_DIM];
    for (size_t i = 0; i < sh->nelem; i++) dims[i] = ox_i64_at(sh, i);

    const OnnxAttr *v = onnx_attr(n, "value");
    const OnnxTensor *vt = v ? v->t : NULL;
    int dt = vt ? vt->dtype : ONNX_FLOAT;
    double fill = 0;
    if (vt) {
        if (vt->dtype == ONNX_FLOAT) {
            if (vt->raw && vt->raw_bytes >= 4) { float f; memcpy(&f, vt->raw, 4); fill = f; }
            else if (vt->f32 && vt->n_f32) fill = vt->f32[0];
        } else if (vt->dtype == ONNX_INT64) {
            if (vt->raw && vt->raw_bytes >= 8) { int64_t v; memcpy(&v, vt->raw, 8); fill = (double)v; }
            else if (vt->i64 && vt->n_i64) fill = (double)vt->i64[0];
        } else if (vt->dtype == ONNX_INT32) {
            if (vt->raw && vt->raw_bytes >= 4) { int32_t v; memcpy(&v, vt->raw, 4); fill = v; }
            else if (vt->i32 && vt->n_i32) fill = vt->i32[0];
        } else if (vt->raw && vt->raw_bytes >= 1) {
            fill = vt->raw[0];
        }
    }
    OtTensor *o = ox_ot_new(dt, (int)sh->nelem, dims);
    if (!o) return ox_fail(err, cap, "ConstantOfShape: out of memory");
    for (size_t i = 0; i < o->nelem; i++) {
        switch (dt) {
        case ONNX_FLOAT: fw(o)[i] = (float)fill; break;
        case ONNX_INT64: ((int64_t *)o->data)[i] = (int64_t)fill; break;
        case ONNX_INT32: ((int32_t *)o->data)[i] = (int32_t)fill; break;
        case ONNX_UINT8: ((uint8_t *)o->data)[i] = (uint8_t)fill; break;
        case ONNX_INT8: ((int8_t *)o->data)[i] = (int8_t)fill; break;
        default: break;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// Apply one updates slice to the destination slice. With no reduction the
// update overwrites; add/mul/min/max combine elementwise. Updates are applied
// in order, so duplicate indices accumulate as the operator requires.
static int scatter_apply(void *dst, const void *upd, int dtype, int rkind,
                         size_t n) {
    if (dtype == ONNX_FLOAT) {
        float *d = dst; const float *u = upd;
        for (size_t i = 0; i < n; i++) {
            if (rkind == 1) d[i] += u[i];
            else if (rkind == 2) d[i] *= u[i];
            else if (rkind == 3) { if (u[i] < d[i]) d[i] = u[i]; }
            else if (rkind == 4) { if (u[i] > d[i]) d[i] = u[i]; }
        }
        return 0;
    }
    if (dtype == ONNX_INT32) {
        int32_t *d = dst; const int32_t *u = upd;
        for (size_t i = 0; i < n; i++) {
            if (rkind == 1) d[i] += u[i];
            else if (rkind == 2) d[i] *= u[i];
            else if (rkind == 3) { if (u[i] < d[i]) d[i] = u[i]; }
            else if (rkind == 4) { if (u[i] > d[i]) d[i] = u[i]; }
        }
        return 0;
    }
    if (dtype == ONNX_INT64) {
        int64_t *d = dst; const int64_t *u = upd;
        for (size_t i = 0; i < n; i++) {
            if (rkind == 1) d[i] += u[i];
            else if (rkind == 2) d[i] *= u[i];
            else if (rkind == 3) { if (u[i] < d[i]) d[i] = u[i]; }
            else if (rkind == 4) { if (u[i] > d[i]) d[i] = u[i]; }
        }
        return 0;
    }
    return -1;
}

int ox_exec_scatter_nd(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *data = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *idx = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *upd = ox_map_find(x, n->inputs[2])->t;
    if (idx->ndim < 1) return ox_fail(err, cap, "ScatterND: empty indices");
    int k = (int)idx->dim[idx->ndim - 1];
    if (k > data->ndim) return ox_fail(err, cap, "ScatterND: index depth too large");
    size_t rows = 1;
    for (int i = 0; i < idx->ndim - 1; i++) rows *= (size_t)idx->dim[i];
    size_t tail = 1;
    for (int i = k; i < data->ndim; i++) tail *= (size_t)data->dim[i];
    if (upd->nelem != rows * tail)
        return ox_fail(err, cap, "ScatterND: updates shape mismatch (idx nd=%d k=%d rows=%zu, data nd=%d tail=%zu, upd nelem=%zu)",
                    idx->ndim, k, rows, data->ndim, tail, upd->nelem);
    int rkind = 0;
    const OnnxAttr *ra = onnx_attr(n, "reduction");
    if (ra && ra->s && ra->s[0]) {
        if (!strcmp(ra->s, "none")) rkind = 0;
        else if (!strcmp(ra->s, "add")) rkind = 1;
        else if (!strcmp(ra->s, "mul")) rkind = 2;
        else if (!strcmp(ra->s, "min")) rkind = 3;
        else if (!strcmp(ra->s, "max")) rkind = 4;
        else return ox_fail(err, cap, "ScatterND: unsupported reduction '%s'", ra->s);
    }
    OtTensor *o = ox_ot_new(data->dtype, data->ndim, data->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(data->dtype);
    memcpy(o->data, data->data, data->nelem * es);
    size_t strides[OX_MAX_DIM];
    ox_strides_of(data->dim, data->ndim, strides);
    for (size_t r = 0; r < rows; r++) {
        size_t off = 0;
        for (int i = 0; i < k; i++) {
            int64_t v = ox_i64_at(idx, r * (size_t)k + (size_t)i);
            if (v < 0) v += data->dim[i];
            if (v < 0 || v >= data->dim[i])
                return ox_fail(err, cap, "ScatterND: index %lld out of range",
                            (long long)v);
            off += (size_t)v * strides[i];
        }
        if (rkind == 0) {
            memcpy((char *)o->data + off * es,
                   (const char *)upd->data + r * tail * es, tail * es);
        } else if (scatter_apply((char *)o->data + off * es,
                                 (const char *)upd->data + r * tail * es,
                                 data->dtype, rkind, tail)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "ScatterND: reduction not supported for this dtype");
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_scatter_elements(OnnxExec *x, const OnnxNode *n,
                                char *err, size_t cap) {
    const OtTensor *data = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *idx = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *upd = ox_map_find(x, n->inputs[2])->t;
    if (!data || !idx || !upd)
        return ox_fail(err, cap, "ScatterElements: missing input");
    if (data->ndim != idx->ndim || idx->ndim != upd->ndim)
        return ox_fail(err, cap, "ScatterElements: rank mismatch");
    if (idx->nelem != upd->nelem)
        return ox_fail(err, cap, "ScatterElements: indices/updates size mismatch");
    int64_t axis = 0;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += data->ndim;
    if (axis < 0 || axis >= data->ndim)
        return ox_fail(err, cap, "ScatterElements: bad axis");
    int rkind = 0;
    const OnnxAttr *ra = onnx_attr(n, "reduction");
    if (ra && ra->s && ra->s[0]) {
        if (!strcmp(ra->s, "none")) rkind = 0;
        else if (!strcmp(ra->s, "add")) rkind = 1;
        else if (!strcmp(ra->s, "mul")) rkind = 2;
        else if (!strcmp(ra->s, "min")) rkind = 3;
        else if (!strcmp(ra->s, "max")) rkind = 4;
        else return ox_fail(err, cap, "ScatterElements: unsupported reduction '%s'", ra->s);
    }
    OtTensor *o = ox_ot_new(data->dtype, data->ndim, data->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(data->dtype);
    memcpy(o->data, data->data, data->nelem * es);
    size_t ds[OX_MAX_DIM], is[OX_MAX_DIM];
    ox_strides_of(data->dim, data->ndim, ds);
    ox_strides_of(idx->dim, idx->ndim, is);
    int coord[OX_MAX_DIM] = {0};
    for (size_t e = 0; e < idx->nelem; e++) {
        size_t doff = 0, ioff = 0;
        for (int d = 0; d < data->ndim; d++) {
            ioff += (size_t)coord[d] * is[d];
            if (d == (int)axis) continue;
            if (coord[d] >= data->dim[d]) {
                ox_ot_release(o);
                return ox_fail(err, cap, "ScatterElements: shape mismatch on axis %d", d);
            }
            doff += (size_t)coord[d] * ds[d];
        }
        int64_t v = ox_i64_at(idx, ioff);
        if (v < 0) v += data->dim[axis];
        if (v < 0 || v >= data->dim[axis]) {
            ox_ot_release(o);
            return ox_fail(err, cap, "ScatterElements: index out of range");
        }
        doff += (size_t)v * ds[axis];
        if (rkind == 0)
            memcpy((char *)o->data + doff * es,
                   (const char *)upd->data + e * es, es);
        else if (scatter_apply((char *)o->data + doff * es,
                               (const char *)upd->data + e * es,
                               data->dtype, rkind, 1)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "ScatterElements: reduction unsupported for this dtype");
        }
        for (int d = data->ndim - 1; d >= 0; d--) {
            coord[d]++;
            if (coord[d] < (int)idx->dim[d]) break;
            coord[d] = 0;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

#ifdef TR_HAVE_AVX
__attribute__((target("avx")))
static void col2im_overlap_avx(const float *A, float *O, int64_t N,
                               int64_t CH, int64_t L, int64_t BW,
                               int64_t W, int64_t sw) {
    enum { CB = 32 };
    __attribute__((aligned(32))) float tmp[CB][CB];
    for (int64_t nn = 0; nn < N; nn++) {
        const float *An = A + (size_t)nn * (size_t)CH * (size_t)L;
        float *On = O + (size_t)nn * (size_t)W;
        for (int64_t kw0 = 0; kw0 < BW; kw0 += CB) {
        int64_t kb = BW - kw0 < CB ? BW - kw0 : CB;
        for (int64_t l0 = 0; l0 < L; l0 += CB) {
            int64_t lb = L - l0 < CB ? L - l0 : CB;
            int rfull = (int)kb & ~7, cfull = (int)lb & ~7;
            for (int k = 0; k < rfull; k += 8) {
                const float *src = An + (size_t)(kw0 + k) * L + l0;
                for (int t = 0; t < cfull; t += 8) {
                    __m256 r0 = _mm256_loadu_ps(src + t);
                    __m256 r1 = _mm256_loadu_ps(src + L + t);
                    __m256 r2 = _mm256_loadu_ps(src + 2 * L + t);
                    __m256 r3 = _mm256_loadu_ps(src + 3 * L + t);
                    __m256 r4 = _mm256_loadu_ps(src + 4 * L + t);
                    __m256 r5 = _mm256_loadu_ps(src + 5 * L + t);
                    __m256 r6 = _mm256_loadu_ps(src + 6 * L + t);
                    __m256 r7 = _mm256_loadu_ps(src + 7 * L + t);
                    __m256 u0 = _mm256_unpacklo_ps(r0, r1);
                    __m256 u1 = _mm256_unpackhi_ps(r0, r1);
                    __m256 u2 = _mm256_unpacklo_ps(r2, r3);
                    __m256 u3 = _mm256_unpackhi_ps(r2, r3);
                    __m256 u4 = _mm256_unpacklo_ps(r4, r5);
                    __m256 u5 = _mm256_unpackhi_ps(r4, r5);
                    __m256 u6 = _mm256_unpacklo_ps(r6, r7);
                    __m256 u7 = _mm256_unpackhi_ps(r6, r7);
                    __m256 s0 = _mm256_shuffle_ps(u0, u2, 0x44);
                    __m256 s1 = _mm256_shuffle_ps(u0, u2, 0xEE);
                    __m256 s2 = _mm256_shuffle_ps(u1, u3, 0x44);
                    __m256 s3 = _mm256_shuffle_ps(u1, u3, 0xEE);
                    __m256 s4 = _mm256_shuffle_ps(u4, u6, 0x44);
                    __m256 s5 = _mm256_shuffle_ps(u4, u6, 0xEE);
                    __m256 s6 = _mm256_shuffle_ps(u5, u7, 0x44);
                    __m256 s7 = _mm256_shuffle_ps(u5, u7, 0xEE);
                    _mm256_storeu_ps(&tmp[t][k], _mm256_permute2f128_ps(s0, s4, 0x20));
                    _mm256_storeu_ps(&tmp[t + 1][k], _mm256_permute2f128_ps(s1, s5, 0x20));
                    _mm256_storeu_ps(&tmp[t + 2][k], _mm256_permute2f128_ps(s2, s6, 0x20));
                    _mm256_storeu_ps(&tmp[t + 3][k], _mm256_permute2f128_ps(s3, s7, 0x20));
                    _mm256_storeu_ps(&tmp[t + 4][k], _mm256_permute2f128_ps(s0, s4, 0x31));
                    _mm256_storeu_ps(&tmp[t + 5][k], _mm256_permute2f128_ps(s1, s5, 0x31));
                    _mm256_storeu_ps(&tmp[t + 6][k], _mm256_permute2f128_ps(s2, s6, 0x31));
                    _mm256_storeu_ps(&tmp[t + 7][k], _mm256_permute2f128_ps(s3, s7, 0x31));
                }
                for (int t = cfull; t < (int)lb; t++)
                    for (int q = 0; q < 8; q++)
                        tmp[t][k + q] = src[(size_t)q * L + t];
            }
            for (int k = rfull; k < (int)kb; k++) {
                const float *src = An + (size_t)(kw0 + k) * L + l0;
                for (int t = 0; t < (int)lb; t++)
                    tmp[t][k] = src[t];
            }
            for (int t = 0; t < (int)lb; t++) {
                float *dst = On + (size_t)(l0 + t) * (size_t)sw + kw0;
                int k = 0;
                for (; k + 8 <= (int)kb; k += 8)
                    _mm256_storeu_ps(dst + k,
                        _mm256_add_ps(_mm256_loadu_ps(dst + k),
                                      _mm256_loadu_ps(&tmp[t][k])));
                for (; k < (int)kb; k++) dst[k] += tmp[t][k];
            }
        }
    }
    }
}
#endif

// Fused Expand(window^2) -> Transpose -> Col2Im overlap-add for the
// vocoder iSTFT normalisation. The expanded+transposed tensor is just
// pow[k] repeated for every frame; write the overlap sums directly from the
// 1-D vector, preserving Col2Im's ascending-k accumulation order.
int ox_col2im_win_sq_supported(OnnxExec *x, const OnnxNode *ex,
                               const OnnxNode *tr, const OnnxNode *c2) {
    if (!ex || !tr || !c2 || !ex->op_type || !tr->op_type || !c2->op_type)
        return 0;
    if (strcmp(ex->op_type, "Expand") || strcmp(tr->op_type, "Transpose") ||
        strcmp(c2->op_type, "Col2Im"))
        return 0;
    if (ex->n_inputs != 2 || tr->n_inputs != 1 || c2->n_inputs != 3)
        return 0;
    if (!ex->inputs[0] || !ex->inputs[1] || !tr->inputs[0] ||
        !c2->inputs[0] || !c2->inputs[1] || !c2->inputs[2] ||
        strcmp(tr->inputs[0], ex->outputs[0]) ||
        strcmp(c2->inputs[0], tr->outputs[0]))
        return 0;
    const OnnxAttr *pa = onnx_attr(tr, "perm");
    if (!pa || pa->n_ints != 3 || pa->ints[0] != 0 ||
        pa->ints[1] != 2 || pa->ints[2] != 1)
        return 0;
    Entry *de = ox_map_find(x, ex->inputs[0]);
    Entry *se = ox_map_find(x, ex->inputs[1]);
    Entry *ie = ox_map_find(x, c2->inputs[1]);
    Entry *be = ox_map_find(x, c2->inputs[2]);
    if (!de || !se || !ie || !be || !de->t || !se->t || !ie->t || !be->t)
        return 0;
    const OtTensor *d = de->t, *sh = se->t, *img = ie->t, *blk = be->t;
    if (!d->data || d->dtype != ONNX_FLOAT || d->ndim != 1 || d->nelem <= 0)
        return 0;
    if (!sh->data || sh->dtype != ONNX_INT64 || sh->nelem != 3)
        return 0;
    if (!img->data || !blk->data || img->nelem < 2 || blk->nelem < 2)
        return 0;
    int64_t H = ox_i64_at(img, 0), W = ox_i64_at(img, 1);
    int64_t BH = ox_i64_at(blk, 0), BW = ox_i64_at(blk, 1);
    if (H != 1 || BH != 1 || BW <= 0 || BW != (int64_t)d->nelem) return 0;
    int64_t strides[2] = { 1, 1 }, dils[2] = { 1, 1 };
    int64_t pads[4] = { 0, 0, 0, 0 };
    const OnnxAttr *at = onnx_attr(c2, "strides");
    if (at && at->n_ints >= 2) {
        strides[0] = at->ints[0]; strides[1] = at->ints[1];
    }
    at = onnx_attr(c2, "dilations");
    if (at && at->n_ints >= 2) {
        dils[0] = at->ints[0]; dils[1] = at->ints[1];
    }
    at = onnx_attr(c2, "pads");
    if (at && at->n_ints >= 4) {
        pads[0] = at->ints[0]; pads[1] = at->ints[1];
        pads[2] = at->ints[2]; pads[3] = at->ints[3];
    } else if (at && at->n_ints >= 2) {
        pads[0] = pads[1] = at->ints[0];
        pads[2] = pads[3] = at->ints[1];
    }
    if (pads[0] || pads[1] || pads[2] || pads[3] || dils[0] != 1 ||
        dils[1] != 1 || strides[0] != 1 || strides[1] <= 0 || W <= 0)
        return 0;
    int64_t sw = strides[1];
    if (W < BW || (W - BW) % sw) return 0;
    int64_t Lw = (W - BW) / sw + 1;
    if (Lw <= 0 || (Lw - 1) * sw + BW - 1 >= W) return 0;
    if (((const int64_t *)sh->data)[0] != 1 ||
        ((const int64_t *)sh->data)[1] != Lw ||
        ((const int64_t *)sh->data)[2] != 1)
        return 0;
    return 1;
}


int ox_exec_col2im_win_sq(OnnxExec *x, const OnnxNode *ex,
                          const OnnxNode *c2, char *err, size_t cap) {
    const OtTensor *d = ox_map_find(x, ex->inputs[0])->t;
    const OtTensor *img = ox_map_find(x, c2->inputs[1])->t;
    const OtTensor *blk = ox_map_find(x, c2->inputs[2])->t;
    int64_t W = ox_i64_at(img, 1), BW = ox_i64_at(blk, 1);
    int64_t strides[2] = { 1, 1 };
    const OnnxAttr *at = onnx_attr(c2, "strides");
    if (at && at->n_ints >= 2) {
        strides[0] = at->ints[0]; strides[1] = at->ints[1];
    }
    (void)strides[0];
    int64_t sw = strides[1];
    int64_t Lw = (W - BW) / sw + 1;
    int64_t od[4] = { 1, 1, 1, W };
    OtTensor *o = ox_ot_new(ONNX_FLOAT, 4, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    const float *pw = (const float *)d->data;
    float *out = (float *)o->data;
    memset(out, 0, (size_t)W * sizeof *out);
    // Walk frames newest-to-oldest so every output position receives its
    // window coefficients in ascending k order, matching Col2Im.
    for (int64_t l = Lw - 1; l >= 0; l--) {
        float *dst = out + (size_t)l * (size_t)sw;
        int64_t k = 0;
#ifdef __SSE2__
        for (; k + 4 <= BW; k += 4)
            _mm_storeu_ps(dst + k, _mm_add_ps(_mm_loadu_ps(dst + k),
                                              _mm_loadu_ps(pw + k)));
#endif
        for (; k < BW; k++) dst[k] += pw[k];
    }
    if (ox_map_put(x, c2->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

int ox_exec_col2im(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *in = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *img = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *blk = ox_map_find(x, n->inputs[2])->t;
    if (!in || !img || !blk)
        return ox_fail(err, cap, "Col2Im: missing input");
    if (in->ndim != 3 || in->dtype != ONNX_FLOAT)
        return ox_fail(err, cap, "Col2Im: only 2-D f32 input (rank 3) is implemented");
    if (img->nelem < 2 || blk->nelem < 2)
        return ox_fail(err, cap, "Col2Im: bad shape tensors");
    int64_t H = ox_i64_at(img, 0), W = ox_i64_at(img, 1);
    int64_t BH = ox_i64_at(blk, 0), BW = ox_i64_at(blk, 1);
    if (H <= 0 || W <= 0 || BH <= 0 || BW <= 0)
        return ox_fail(err, cap, "Col2Im: non-positive shape");
    int64_t strides[2] = { 1, 1 }, pads[4] = { 0, 0, 0, 0 };
    int64_t dils[2] = { 1, 1 };
    const OnnxAttr *at = onnx_attr(n, "strides");
    if (at && at->n_ints >= 2) {
        strides[0] = at->ints[0]; strides[1] = at->ints[1];
    }
    at = onnx_attr(n, "dilations");
    if (at && at->n_ints >= 2) {
        dils[0] = at->ints[0]; dils[1] = at->ints[1];
    }
    at = onnx_attr(n, "pads");
    if (at && at->n_ints >= 4) {
        pads[0] = at->ints[0]; pads[1] = at->ints[1];
        pads[2] = at->ints[2]; pads[3] = at->ints[3];
    } else if (at && at->n_ints >= 2) {
        pads[0] = pads[1] = at->ints[0];
        pads[2] = pads[3] = at->ints[1];
    }
    int64_t N = in->dim[0], CH = in->dim[1], L = in->dim[2];
    int64_t per = BH * BW;
    if (per <= 0 || CH % per)
        return ox_fail(err, cap, "Col2Im: channel count not divisible by block");
    int64_t C = CH / per;
    int64_t Lh = (H + pads[0] + pads[2] - dils[0] * (BH - 1) - 1) / strides[0] + 1;
    int64_t Lw = (W + pads[1] + pads[3] - dils[1] * (BW - 1) - 1) / strides[1] + 1;
    if (Lh <= 0 || Lw <= 0) return ox_fail(err, cap, "Col2Im: empty patch grid");
    if (L != Lh * Lw)
        return ox_fail(err, cap, "Col2Im: input length %lld != %lld*%lld",
                       (long long)L, (long long)Lh, (long long)Lw);
    int64_t od[4] = { N, C, H, W };
    OtTensor *o = ox_ot_new(ONNX_FLOAT, 4, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    memset(o->data, 0, o->nelem * sizeof(float));
    const float *A = (const float *)in->data;
    float *O = (float *)o->data;
    // Fast path for the vocoder iSTFT overlap-add: image [N,1,1,W],
    // blocks [1,BW], one input column per patch position. Tile 32x32 so
    // reads of A are contiguous row chunks and writes of O are contiguous
    // kw chunks instead of striding through L for every element.
    if (BH == 1 && C == 1 && H == 1 && Lh == 1 && pads[0] == 0 &&
        pads[1] == 0 && dils[0] == 1 && dils[1] == 1 && strides[0] == 1 &&
        strides[1] > 0 && L == Lw &&
        (Lw - 1) * strides[1] + BW - 1 < W) {
        int64_t sw = strides[1];
        // Non-overlapping vocoder window (stride == block width, output
        // exactly L*BW): every element has a single contribution, so Col2Im
        // is just a batched [BW,L] -> [L,BW] transpose. Reuse the tiled AVX
        // transpose instead of the scalar gather/accumulate loop.
        if (sw == BW && W == L * sw && BW <= 0x7fffffff && L <= 0x7fffffff &&
            N <= 0x7fffffff) {
            Tr2Job tj = { .a = A, .o = O, .rows = (int)BW, .cols = (int)L,
                          .batches = (int)N,
                          .col_tiles = ((int)L + TR2_B - 1) / TR2_B,
                          .nt = (o->nelem >= 65536 && par_threads() > 1)
                                    ? par_threads() : 1 };
            par_run(tj.nt, tr2_worker, &tj);
            if (ox_map_put(x, n->outputs[0], o)) {
                ox_ot_release(o);
                return ox_fail(err, cap, "out of memory");
            }
            return 0;
        }
        enum { CB = 32 };
#ifdef TR_HAVE_AVX
        if (qf_isa_at_least(QF_ISA_AVX)) {
            col2im_overlap_avx(A, O, N, CH, L, BW, W, sw);
            if (ox_map_put(x, n->outputs[0], o)) {
                ox_ot_release(o);
                return ox_fail(err, cap, "out of memory");
            }
            return 0;
        }
#endif
        float tmp[CB][CB];
        for (int64_t nn = 0; nn < N; nn++) {
            const float *An = A + (size_t)nn * (size_t)CH * (size_t)L;
            float *On = O + (size_t)nn * (size_t)W;
            for (int64_t kw0 = 0; kw0 < BW; kw0 += CB) {
                int64_t kb = BW - kw0 < CB ? BW - kw0 : CB;
                for (int64_t l0 = 0; l0 < L; l0 += CB) {
                    int64_t lb = L - l0 < CB ? L - l0 : CB;
                    for (int64_t k = 0; k < kb; k++) {
                        const float *src = An + (size_t)(kw0 + k) * (size_t)L + l0;
                        for (int64_t t = 0; t < lb; t++) tmp[k][t] = src[t];
                    }
                    for (int64_t t = 0; t < lb; t++) {
                        float *dst = On + (size_t)(l0 + t) * (size_t)sw + kw0;
                        for (int64_t k = 0; k < kb; k++) dst[k] += tmp[k][t];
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
    for (int64_t nn = 0; nn < N; nn++) {
        for (int64_t l = 0; l < L; l++) {
            int64_t lh = l / Lw, lw = l % Lw;
            for (int64_t kh = 0; kh < BH; kh++) {
                int64_t oh = lh * strides[0] + kh * dils[0] - pads[0];
                if (oh < 0 || oh >= H) continue;
                for (int64_t kw = 0; kw < BW; kw++) {
                    int64_t ow = lw * strides[1] + kw * dils[1] - pads[1];
                    if (ow < 0 || ow >= W) continue;
                    for (int64_t c = 0; c < C; c++) {
                        int64_t ch = c * per + kh * BW + kw;
                        float v = A[((size_t)nn * (size_t)CH + (size_t)ch) *
                                    (size_t)L + (size_t)l];
                        O[(((size_t)nn * (size_t)C + (size_t)c) * (size_t)H +
                           (size_t)oh) * (size_t)W + (size_t)ow] += v;
                    }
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

int ox_exec_gather_nd(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *data = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *idx = ox_map_find(x, n->inputs[1])->t;
    int64_t batch = 0;
    ox_attr_i(n, "batch_dims", &batch);
    if (batch != 0) return ox_fail(err, cap, "GatherND: batch_dims != 0 unsupported");
    if (idx->ndim < 1) return ox_fail(err, cap, "GatherND: empty indices");
    int k = (int)idx->dim[idx->ndim - 1];
    if (k > data->ndim) return ox_fail(err, cap, "GatherND: index depth too large");
    size_t rows = 1;
    int64_t od[OX_MAX_DIM];
    int nd = 0;
    for (int i = 0; i < idx->ndim - 1; i++) {
        rows *= (size_t)idx->dim[i];
        od[nd++] = idx->dim[i];
    }
    for (int i = k; i < data->ndim; i++) od[nd++] = data->dim[i];
    size_t tail = 1;
    for (int i = k; i < data->ndim; i++) tail *= (size_t)data->dim[i];
    OtTensor *o = ox_ot_new_raw(data->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(data->dtype);
    size_t strides[OX_MAX_DIM];
    ox_strides_of(data->dim, data->ndim, strides);
    for (size_t r = 0; r < rows; r++) {
        size_t off = 0;
        for (int i = 0; i < k; i++) {
            int64_t v = ox_i64_at(idx, r * (size_t)k + (size_t)i);
            if (v < 0) v += data->dim[i];
            if (v < 0 || v >= data->dim[i])
                return ox_fail(err, cap, "GatherND: index out of range");
            off += (size_t)v * strides[i];
        }
        memcpy((char *)o->data + r * tail * es,
               (const char *)data->data + off * es, tail * es);
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_gather_elements(OnnxExec *x, const OnnxNode *n,
                                char *err, size_t cap) {
    const OtTensor *data = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *idx = ox_map_find(x, n->inputs[1])->t;
    if (data->ndim != idx->ndim) return ox_fail(err, cap, "GatherElements: rank mismatch");
    int64_t axis = 0;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += data->ndim;
    if (axis < 0 || axis >= data->ndim) return ox_fail(err, cap, "GatherElements: bad axis");
    OtTensor *o = ox_ot_new_raw(data->dtype, idx->ndim, idx->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(data->dtype);
    size_t ds[OX_MAX_DIM];
    ox_strides_of(data->dim, data->ndim, ds);
    int idxc[OX_MAX_DIM] = {0};
    for (size_t i = 0; i < idx->nelem; i++) {
        size_t off = 0;
        for (int d = 0; d < data->ndim; d++)
            off += (size_t)idxc[d] * ds[d];
        int64_t v = ox_i64_at(idx, i);
        if (v < 0) v += data->dim[axis];
        if (v < 0 || v >= data->dim[axis])
            return ox_fail(err, cap, "GatherElements: index out of range");
        off += (size_t)(v - idxc[axis]) * ds[axis];
        memcpy((char *)o->data + i * es, (const char *)data->data + off * es, es);
        for (int d = data->ndim - 1; d >= 0; d--) {
            if (++idxc[d] < (int)idx->dim[d]) break;
            idxc[d] = 0;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_exec_cumsum(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *ax = ox_map_find(x, n->inputs[1])->t;
    int64_t axis = ox_i64_at(ax, 0);
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return ox_fail(err, cap, "CumSum: bad axis");
    int64_t ex = 0, rev = 0;
    ox_attr_i(n, "exclusive", &ex);
    ox_attr_i(n, "reverse", &rev);
    OtTensor *o = ox_ot_new_raw(a->dtype, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t outer = 1, D = (size_t)a->dim[axis], inner = 1;
    for (int i = 0; i < (int)axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    for (size_t ou = 0; ou < outer; ou++)
        for (size_t inn = 0; inn < inner; inn++) {
            size_t base = ou * D * inner + inn;
            if (a->dtype == ONNX_INT64 || a->dtype == ONNX_INT32) {
                int64_t acc = 0;
                for (size_t q = 0; q < D; q++) {
                    size_t p = rev ? D - 1 - q : q;
                    size_t at = base + p * inner;
                    int64_t v = ox_i64_at(a, at);
                    int64_t r = ex ? acc : acc + v;
                    if (a->dtype == ONNX_INT64) ((int64_t *)o->data)[at] = r;
                    else ((int32_t *)o->data)[at] = (int32_t)r;
                    acc += v;
                }
            } else {
                double acc = 0;
                for (size_t q = 0; q < D; q++) {
                    size_t p = rev ? D - 1 - q : q;
                    size_t at = base + p * inner;
                    double v = fp(a)[at];
                    fw(o)[at] = (float)(ex ? acc : acc + v);
                    acc += v;
                }
            }
        }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int nonzero_dtype_ok(int dtype) {
    switch (dtype) {
    case ONNX_FLOAT: case ONNX_INT64: case ONNX_INT32:
    case ONNX_UINT8: case ONNX_INT8: case ONNX_BOOL: return 1;
    default: return 0;
    }
}

static int nonzero_at(const OtTensor *a, size_t i) {
    switch (a->dtype) {
    case ONNX_FLOAT: return fp(a)[i] != 0;
    case ONNX_INT64: return ((const int64_t *)a->data)[i] != 0;
    case ONNX_INT32: return ((const int32_t *)a->data)[i] != 0;
    case ONNX_UINT8:
    case ONNX_INT8:
    case ONNX_BOOL: return ((const uint8_t *)a->data)[i] != 0;
    default: return 0;
    }
}

int ox_exec_nonzero(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (!nonzero_dtype_ok(a->dtype))
        return ox_fail(err, cap, "NonZero: dtype %d", a->dtype);
    size_t count = 0;
    for (size_t i = 0; i < a->nelem; i++) count += nonzero_at(a, i) ? 1 : 0;
    int64_t od[2] = { a->ndim, (int64_t)count };
    OtTensor *o = ox_ot_new(ONNX_INT64, 2, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t pos = 0;
    int idx[OX_MAX_DIM] = {0};
    for (size_t i = 0; i < a->nelem; i++) {
        if (nonzero_at(a, i)) {
            for (int d = 0; d < a->ndim; d++)
                ((int64_t *)o->data)[(size_t)d * count + pos] = idx[d];
            pos++;
        }
        for (int d = a->ndim - 1; d >= 0; d--) {
            if (++idx[d] < (int)a->dim[d]) break;
            idx[d] = 0;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}
