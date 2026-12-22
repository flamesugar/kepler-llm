// gemm_f32.c — shared fp32 GEMM for the ONNX executor and the vision tower.
//
// Both callers were carrying their own worker/job code with the same
// par_run() pool but different layouts. Moving them here does not change the
// arithmetic: `nn` keeps the k-outer axpy order (bit-identical to the old
// executor loop) and `nt` keeps the row-dot order (scalar on older CPUs,
// 8-lane AVX when the host has it).
#include "gemm_f32.h"

#include "par.h"
#include "cpu_isa.h"

#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define NT_HAVE_AVX2 1
#endif

// ---- C[m][n] = A[m][k] * B[k][n] ------------------------------------------

typedef struct {
    const float *A, *B;
    float *O;
    int M, K, N;
    int nchunk;
} NnJob;

static void nn_worker(void *arg, int id) {
    const NnJob *j = arg;
    int i0 = id * j->M / j->nchunk;
    int i1 = (id + 1) * j->M / j->nchunk;
    for (int i = i0; i < i1; i++) {
        const float *arow = j->A + (size_t)i * (size_t)j->K;
        float *orow = j->O + (size_t)i * (size_t)j->N;
        memset(orow, 0, (size_t)j->N * sizeof(float));
        for (int k = 0; k < j->K; k++) {
            float av = arow[k];
            const float *brow = j->B + (size_t)k * (size_t)j->N;
            for (int q = 0; q < j->N; q++) orow[q] += av * brow[q];
        }
    }
}

void gemm_f32_nn(const float *A, int M, int K,
                 const float *B, int N, float *C, const float *bias) {
    if (M <= 0 || N <= 0) return;
    NnJob j = { A, B, C, M, K, N, 0 };
    int nchunk = par_threads() * 4;
    if (nchunk > M) nchunk = M;
    if (nchunk < 1) nchunk = 1;
    j.nchunk = nchunk;
    par_run(nchunk, nn_worker, &j);
    if (bias) {
        for (int i = 0; i < M; i++)
            for (int q = 0; q < N; q++)
                C[(size_t)i * N + q] += bias[i];
    }
}

// ---- C[n][m] = A[m][k] * B[n][k] ------------------------------------------

#define NT_ROWS 32
#define NT_BT   64

typedef struct {
    const float *W; int M, K, B, bt;
    const float *x; float *y; const float *bias;
} NtJob;

static void nt_worker(void *arg, int task) {
    NtJob *j = arg;
    int bt = j->bt;
    int rb = task % ((j->M + NT_ROWS - 1) / NT_ROWS);
    int b0 = (task / ((j->M + NT_ROWS - 1) / NT_ROWS)) * bt;
    int b1 = b0 + bt < j->B ? b0 + bt : j->B;
    int r0 = rb * NT_ROWS;
    int r1 = r0 + NT_ROWS < j->M ? r0 + NT_ROWS : j->M;
    for (int m = r0; m < r1; m++) {
        const float *w = j->W + (size_t)m * j->K;
        float bv = j->bias ? j->bias[m] : 0.0f;
        for (int b = b0; b < b1; b++) {
            const float *xb = j->x + (size_t)b * j->K;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int k = 0;
            for (; k + 3 < j->K; k += 4) {
                acc0 += w[k]     * xb[k];
                acc1 += w[k + 1] * xb[k + 1];
                acc2 += w[k + 2] * xb[k + 2];
                acc3 += w[k + 3] * xb[k + 3];
            }
            for (; k < j->K; k++) acc0 += w[k] * xb[k];
            j->y[(size_t)b * j->M + m] = (acc0 + acc1) + (acc2 + acc3) + bv;
        }
    }
}

#ifdef NT_HAVE_AVX2
// AVX1 (no FMA): the same 8-lane tiling as the AVX2 path below. Ivy Bridge
// has AVX but not AVX2/FMA, so both variants are kept.
__attribute__((target("avx")))
static void nt_worker_avx(void *arg, int task) {
    NtJob *j = arg;
    int rows = (j->M + NT_ROWS - 1) / NT_ROWS;
    int rb = task % rows;
    int b0 = (task / rows) * j->bt;
    int b1 = b0 + j->bt < j->B ? b0 + j->bt : j->B;
    int r0 = rb * NT_ROWS;
    int r1 = r0 + NT_ROWS < j->M ? r0 + NT_ROWS : j->M;
    for (int m = r0; m < r1; m++) {
        const float *w = j->W + (size_t)m * j->K;
        float bv = j->bias ? j->bias[m] : 0.0f;
        for (int b = b0; b < b1; b++) {
            const float *xb = j->x + (size_t)b * j->K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 31 < j->K; k += 32) {
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(w + k),
                                                     _mm256_loadu_ps(xb + k)));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(w + k + 8),
                                                     _mm256_loadu_ps(xb + k + 8)));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_loadu_ps(w + k + 16),
                                                     _mm256_loadu_ps(xb + k + 16)));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_loadu_ps(w + k + 24),
                                                     _mm256_loadu_ps(xb + k + 24)));
            }
            __m256 s256 = _mm256_add_ps(_mm256_add_ps(a0, a1),
                                        _mm256_add_ps(a2, a3));
            float lane[8];
            _mm256_storeu_ps(lane, s256);
            float acc = ((lane[0] + lane[1]) + (lane[2] + lane[3])) +
                        ((lane[4] + lane[5]) + (lane[6] + lane[7]));
            for (; k < j->K; k++) acc += w[k] * xb[k];
            j->y[(size_t)b * j->M + m] = acc + bv;
        }
    }
}

// Same tiling and summation shape as nt_worker, 8 lanes at a time. The lane
// sum is fixed, so thread count still cannot change the bits.
__attribute__((target("avx2,fma")))
static void nt_worker_avx2(void *arg, int task) {
    NtJob *j = arg;
    int rows = (j->M + NT_ROWS - 1) / NT_ROWS;
    int rb = task % rows;
    int b0 = (task / rows) * j->bt;
    int b1 = b0 + j->bt < j->B ? b0 + j->bt : j->B;
    int r0 = rb * NT_ROWS;
    int r1 = r0 + NT_ROWS < j->M ? r0 + NT_ROWS : j->M;
    for (int m = r0; m < r1; m++) {
        const float *w = j->W + (size_t)m * j->K;
        float bv = j->bias ? j->bias[m] : 0.0f;
        for (int b = b0; b < b1; b++) {
            const float *xb = j->x + (size_t)b * j->K;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            int k = 0;
            for (; k + 31 < j->K; k += 32) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k),
                                     _mm256_loadu_ps(xb + k), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 8),
                                     _mm256_loadu_ps(xb + k + 8), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 16),
                                     _mm256_loadu_ps(xb + k + 16), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + k + 24),
                                     _mm256_loadu_ps(xb + k + 24), a3);
            }
            __m256 s256 = _mm256_add_ps(_mm256_add_ps(a0, a1),
                                        _mm256_add_ps(a2, a3));
            float lane[8];
            _mm256_storeu_ps(lane, s256);
            float acc = ((lane[0] + lane[1]) + (lane[2] + lane[3])) +
                        ((lane[4] + lane[5]) + (lane[6] + lane[7]));
            for (; k < j->K; k++) acc += w[k] * xb[k];
            j->y[(size_t)b * j->M + m] = acc + bv;
        }
    }
}
#endif

void gemm_f32_nt(const float *A, int M, int K,
                 const float *B, int N, float *C, const float *bias) {
    if (M <= 0 || N <= 0) return;
    NtJob j = { A, M, K, N, NT_BT, B, C, bias };
    int rows = (M + NT_ROWS - 1) / NT_ROWS;
    int bts = (N + NT_BT - 1) / NT_BT;
#ifdef NT_HAVE_AVX2
    if (qf_isa_at_least(QF_ISA_AVX2)) {
        par_run(rows * bts, nt_worker_avx2, &j);
        return;
    }
    if (qf_isa_at_least(QF_ISA_AVX)) {
        par_run(rows * bts, nt_worker_avx, &j);
        return;
    }
#endif
    par_run(rows * bts, nt_worker, &j);
}

// ---- blocked nn for attention and the Silero vocoder -----------------------

typedef struct {
    const float *A, *B, *bias;
    float *C;
    int M, K, N;
    int coltiles, g;
} NnFastJob;

#define NN_FAST_MR 4
#define NN_FAST_NR 16
#define NN_FAST_KB 128
#define NN_FAST_G  2

static void nn_fast_tile_scalar(const NnFastJob *j, int r0, int mr,
                                int c0, int nc) {
    for (int r = 0; r < mr; r++) {
        const float *a = j->A + (size_t)(r0 + r) * j->K;
        float *c = j->C + (size_t)(r0 + r) * j->N + c0;
        for (int n = 0; n < nc; n++) {
            float s = 0.0f;
            for (int k = 0; k < j->K; k++)
                s += a[k] * j->B[(size_t)k * j->N + c0 + n];
            c[n] = j->bias ? s + j->bias[c0 + n] : s;
        }
    }
}

static void nn_fast_worker_scalar(void *arg, int task) {
    const NnFastJob *j = arg;
    int p0 = task * j->g;
    int c0 = p0 * NN_FAST_NR;
    int panels = j->coltiles - p0;
    if (panels > j->g) panels = j->g;
    int nc = panels * NN_FAST_NR;
    if (c0 + nc > j->N) nc = j->N - c0;
    nn_fast_tile_scalar(j, 0, j->M, c0, nc);
}

#if defined(NT_HAVE_AVX2)
__attribute__((target("avx")))
static void nn_fast_accum_avx(const NnFastJob *j, int c0, int panels) {
    // Pack G column panels of the current K block contiguously so the B
    // lines do not collide in a handful of L1 sets, and walk row tiles with
    // all G panels inside so each A row tile is loaded from L3 only once.
    __attribute__((aligned(32))) float bp[NN_FAST_G * NN_FAST_KB * NN_FAST_NR];
    for (int kb = 0; kb < j->K; kb += NN_FAST_KB) {
        int kend = kb + NN_FAST_KB < j->K ? kb + NN_FAST_KB : j->K;
        for (int p = 0; p < panels; p++) {
            for (int k = kb; k < kend; k++) {
                const float *b = j->B + (size_t)k * j->N + c0 + p * NN_FAST_NR;
                // B rows are separated by N floats, so the hardware
                // prefetcher cannot follow them; warm the line a few rows
                // ahead while packing the panel into L1.
                if (k + 16 < kend)
                    __builtin_prefetch(b + (size_t)16 * j->N, 0, 1);
                float *d = bp + ((size_t)p * NN_FAST_KB + (size_t)(k - kb)) * NN_FAST_NR;
                _mm256_store_ps(d, _mm256_loadu_ps(b));
                _mm256_store_ps(d + 8, _mm256_loadu_ps(b + 8));
            }
        }
        for (int r0 = 0; r0 < j->M; r0 += NN_FAST_MR) {
            int mr = j->M - r0 < NN_FAST_MR ? j->M - r0 : NN_FAST_MR;
            if (mr == NN_FAST_MR) {
                const float *a0 = j->A + (size_t)r0 * j->K;
                const float *a1 = a0 + j->K, *a2 = a1 + j->K, *a3 = a2 + j->K;
                for (int p = 0; p < panels; p++) {
                    int cc = c0 + p * NN_FAST_NR;
                    __m256 acc[NN_FAST_MR][2];
                    if (kb) {
                        for (int r = 0; r < NN_FAST_MR; r++) {
                            float *cp = j->C + (size_t)(r0 + r) * j->N + cc;
                            acc[r][0] = _mm256_loadu_ps(cp);
                            acc[r][1] = _mm256_loadu_ps(cp + 8);
                        }
                    } else {
                        for (int r = 0; r < NN_FAST_MR; r++) {
                            acc[r][0] = _mm256_setzero_ps();
                            acc[r][1] = _mm256_setzero_ps();
                        }
                    }
                    const float *bp0 = bp + (size_t)p * NN_FAST_KB * NN_FAST_NR;
                    for (int k = kb; k < kend; k++) {
                        const float *b = bp0 + (size_t)(k - kb) * NN_FAST_NR;
                        __m256 b0 = _mm256_load_ps(b);
                        __m256 b1 = _mm256_load_ps(b + 8);
                        __m256 x0 = _mm256_set1_ps(a0[k]);
                        __m256 x1 = _mm256_set1_ps(a1[k]);
                        __m256 x2 = _mm256_set1_ps(a2[k]);
                        __m256 x3 = _mm256_set1_ps(a3[k]);
                        acc[0][0] = _mm256_add_ps(acc[0][0], _mm256_mul_ps(x0, b0));
                        acc[0][1] = _mm256_add_ps(acc[0][1], _mm256_mul_ps(x0, b1));
                        acc[1][0] = _mm256_add_ps(acc[1][0], _mm256_mul_ps(x1, b0));
                        acc[1][1] = _mm256_add_ps(acc[1][1], _mm256_mul_ps(x1, b1));
                        acc[2][0] = _mm256_add_ps(acc[2][0], _mm256_mul_ps(x2, b0));
                        acc[2][1] = _mm256_add_ps(acc[2][1], _mm256_mul_ps(x2, b1));
                        acc[3][0] = _mm256_add_ps(acc[3][0], _mm256_mul_ps(x3, b0));
                        acc[3][1] = _mm256_add_ps(acc[3][1], _mm256_mul_ps(x3, b1));
                    }
                    if (kb + NN_FAST_KB >= j->K && j->bias) {
                        __m256 b0 = _mm256_loadu_ps(j->bias + cc);
                        __m256 b1 = _mm256_loadu_ps(j->bias + cc + 8);
                        for (int r = 0; r < NN_FAST_MR; r++) {
                            acc[r][0] = _mm256_add_ps(acc[r][0], b0);
                            acc[r][1] = _mm256_add_ps(acc[r][1], b1);
                        }
                    }
                    for (int r = 0; r < NN_FAST_MR; r++) {
                        float *cp = j->C + (size_t)(r0 + r) * j->N + cc;
                        _mm256_storeu_ps(cp, acc[r][0]);
                        _mm256_storeu_ps(cp + 8, acc[r][1]);
                    }
                }
            } else {
                // Vectorise the remaining rows instead of falling back to
                // scalar even when M is not a multiple of NN_FAST_MR.
                for (int r = 0; r < mr; r++) {
                    const float *a = j->A + (size_t)(r0 + r) * j->K;
                    for (int p = 0; p < panels; p++) {
                        int cc = c0 + p * NN_FAST_NR;
                        float *c = j->C + (size_t)(r0 + r) * j->N + cc;
                        __m256 acc0, acc1;
                        if (kb) {
                            acc0 = _mm256_loadu_ps(c);
                            acc1 = _mm256_loadu_ps(c + 8);
                        } else {
                            acc0 = _mm256_setzero_ps();
                            acc1 = _mm256_setzero_ps();
                        }
                        const float *bp0 = bp + (size_t)p * NN_FAST_KB * NN_FAST_NR;
                        for (int k = kb; k < kend; k++) {
                            const float *b = bp0 + (size_t)(k - kb) * NN_FAST_NR;
                            __m256 x = _mm256_set1_ps(a[k]);
                            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(x, _mm256_load_ps(b)));
                            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(x, _mm256_load_ps(b + 8)));
                        }
                        if (kb + NN_FAST_KB >= j->K && j->bias) {
                            acc0 = _mm256_add_ps(acc0,
                                _mm256_loadu_ps(j->bias + cc));
                            acc1 = _mm256_add_ps(acc1,
                                _mm256_loadu_ps(j->bias + cc + 8));
                        }
                        _mm256_storeu_ps(c, acc0);
                        _mm256_storeu_ps(c + 8, acc1);
                    }
                }
            }
        }
    }
}

__attribute__((target("avx2,fma")))
static void nn_fast_accum_avx2(const NnFastJob *j, int c0, int panels) {
    __attribute__((aligned(32))) float bp[NN_FAST_G * NN_FAST_KB * NN_FAST_NR];
    for (int kb = 0; kb < j->K; kb += NN_FAST_KB) {
        int kend = kb + NN_FAST_KB < j->K ? kb + NN_FAST_KB : j->K;
        for (int p = 0; p < panels; p++) {
            for (int k = kb; k < kend; k++) {
                const float *b = j->B + (size_t)k * j->N + c0 + p * NN_FAST_NR;
                // B rows are separated by N floats, so the hardware
                // prefetcher cannot follow them; warm the line a few rows
                // ahead while packing the panel into L1.
                if (k + 16 < kend)
                    __builtin_prefetch(b + (size_t)16 * j->N, 0, 1);
                float *d = bp + ((size_t)p * NN_FAST_KB + (size_t)(k - kb)) * NN_FAST_NR;
                _mm256_store_ps(d, _mm256_loadu_ps(b));
                _mm256_store_ps(d + 8, _mm256_loadu_ps(b + 8));
            }
        }
        for (int r0 = 0; r0 < j->M; r0 += NN_FAST_MR) {
            int mr = j->M - r0 < NN_FAST_MR ? j->M - r0 : NN_FAST_MR;
            if (mr == NN_FAST_MR) {
                const float *a0 = j->A + (size_t)r0 * j->K;
                const float *a1 = a0 + j->K, *a2 = a1 + j->K, *a3 = a2 + j->K;
                for (int p = 0; p < panels; p++) {
                    int cc = c0 + p * NN_FAST_NR;
                    __m256 acc[NN_FAST_MR][2];
                    if (kb) {
                        for (int r = 0; r < NN_FAST_MR; r++) {
                            float *cp = j->C + (size_t)(r0 + r) * j->N + cc;
                            acc[r][0] = _mm256_loadu_ps(cp);
                            acc[r][1] = _mm256_loadu_ps(cp + 8);
                        }
                    } else {
                        for (int r = 0; r < NN_FAST_MR; r++) {
                            acc[r][0] = _mm256_setzero_ps();
                            acc[r][1] = _mm256_setzero_ps();
                        }
                    }
                    const float *bp0 = bp + (size_t)p * NN_FAST_KB * NN_FAST_NR;
                    for (int k = kb; k < kend; k++) {
                        const float *b = bp0 + (size_t)(k - kb) * NN_FAST_NR;
                        __m256 b0 = _mm256_load_ps(b);
                        __m256 b1 = _mm256_load_ps(b + 8);
                        __m256 x0 = _mm256_set1_ps(a0[k]);
                        __m256 x1 = _mm256_set1_ps(a1[k]);
                        __m256 x2 = _mm256_set1_ps(a2[k]);
                        __m256 x3 = _mm256_set1_ps(a3[k]);
                        acc[0][0] = _mm256_fmadd_ps(x0, b0, acc[0][0]);
                        acc[0][1] = _mm256_fmadd_ps(x0, b1, acc[0][1]);
                        acc[1][0] = _mm256_fmadd_ps(x1, b0, acc[1][0]);
                        acc[1][1] = _mm256_fmadd_ps(x1, b1, acc[1][1]);
                        acc[2][0] = _mm256_fmadd_ps(x2, b0, acc[2][0]);
                        acc[2][1] = _mm256_fmadd_ps(x2, b1, acc[2][1]);
                        acc[3][0] = _mm256_fmadd_ps(x3, b0, acc[3][0]);
                        acc[3][1] = _mm256_fmadd_ps(x3, b1, acc[3][1]);
                    }
                    if (kb + NN_FAST_KB >= j->K && j->bias) {
                        __m256 b0 = _mm256_loadu_ps(j->bias + cc);
                        __m256 b1 = _mm256_loadu_ps(j->bias + cc + 8);
                        for (int r = 0; r < NN_FAST_MR; r++) {
                            acc[r][0] = _mm256_add_ps(acc[r][0], b0);
                            acc[r][1] = _mm256_add_ps(acc[r][1], b1);
                        }
                    }
                    for (int r = 0; r < NN_FAST_MR; r++) {
                        float *cp = j->C + (size_t)(r0 + r) * j->N + cc;
                        _mm256_storeu_ps(cp, acc[r][0]);
                        _mm256_storeu_ps(cp + 8, acc[r][1]);
                    }
                }
            } else {
                for (int r = 0; r < mr; r++) {
                    const float *a = j->A + (size_t)(r0 + r) * j->K;
                    for (int p = 0; p < panels; p++) {
                        int cc = c0 + p * NN_FAST_NR;
                        float *c = j->C + (size_t)(r0 + r) * j->N + cc;
                        __m256 acc0, acc1;
                        if (kb) {
                            acc0 = _mm256_loadu_ps(c);
                            acc1 = _mm256_loadu_ps(c + 8);
                        } else {
                            acc0 = _mm256_setzero_ps();
                            acc1 = _mm256_setzero_ps();
                        }
                        const float *bp0 = bp + (size_t)p * NN_FAST_KB * NN_FAST_NR;
                        for (int k = kb; k < kend; k++) {
                            const float *b = bp0 + (size_t)(k - kb) * NN_FAST_NR;
                            __m256 x = _mm256_set1_ps(a[k]);
                            acc0 = _mm256_fmadd_ps(x, _mm256_load_ps(b), acc0);
                            acc1 = _mm256_fmadd_ps(x, _mm256_load_ps(b + 8), acc1);
                        }
                        if (kb + NN_FAST_KB >= j->K && j->bias) {
                            acc0 = _mm256_add_ps(acc0,
                                _mm256_loadu_ps(j->bias + cc));
                            acc1 = _mm256_add_ps(acc1,
                                _mm256_loadu_ps(j->bias + cc + 8));
                        }
                        _mm256_storeu_ps(c, acc0);
                        _mm256_storeu_ps(c + 8, acc1);
                    }
                }
            }
        }
    }
}

__attribute__((target("avx")))
static void nn_fast_partial_avx(const NnFastJob *j, int c0, int nc) {
    __attribute__((aligned(32))) float bp[NN_FAST_KB * NN_FAST_NR];
    __attribute__((aligned(32))) float tmp[NN_FAST_NR];
    for (int kb = 0; kb < j->K; kb += NN_FAST_KB) {
        int kend = kb + NN_FAST_KB < j->K ? kb + NN_FAST_KB : j->K;
        for (int k = kb; k < kend; k++) {
            const float *b = j->B + (size_t)k * j->N + c0;
            float *d = bp + (size_t)(k - kb) * NN_FAST_NR;
            int n = 0;
            for (; n < nc; n++) d[n] = b[n];
            for (; n < NN_FAST_NR; n++) d[n] = 0.0f;
        }
        int r0 = 0;
        for (; r0 + NN_FAST_MR <= j->M; r0 += NN_FAST_MR) {
            const float *a0 = j->A + (size_t)r0 * j->K;
            const float *a1 = a0 + j->K, *a2 = a1 + j->K, *a3 = a2 + j->K;
            __m256 acc0[2], acc1[2], acc2[2], acc3[2];
            if (kb) {
                float *c0p = j->C + (size_t)r0 * j->N + c0;
                for (int r = 0; r < NN_FAST_MR; r++) {
                    memset(tmp, 0, sizeof tmp);
                    memcpy(tmp, c0p + (size_t)r * j->N, (size_t)nc * sizeof *tmp);
                    __m256 v0 = _mm256_load_ps(tmp);
                    __m256 v1 = _mm256_load_ps(tmp + 8);
                    if (r == 0) { acc0[0] = v0; acc0[1] = v1; }
                    else if (r == 1) { acc1[0] = v0; acc1[1] = v1; }
                    else if (r == 2) { acc2[0] = v0; acc2[1] = v1; }
                    else { acc3[0] = v0; acc3[1] = v1; }
                }
            } else {
                for (int r = 0; r < NN_FAST_MR; r++) {
                    if (r == 0) { acc0[0] = _mm256_setzero_ps(); acc0[1] = _mm256_setzero_ps(); }
                    else if (r == 1) { acc1[0] = _mm256_setzero_ps(); acc1[1] = _mm256_setzero_ps(); }
                    else if (r == 2) { acc2[0] = _mm256_setzero_ps(); acc2[1] = _mm256_setzero_ps(); }
                    else { acc3[0] = _mm256_setzero_ps(); acc3[1] = _mm256_setzero_ps(); }
                }
            }
            const float *bp0 = bp;
            for (int k = kb; k < kend; k++) {
                const float *b = bp0 + (size_t)(k - kb) * NN_FAST_NR;
                __m256 x0 = _mm256_set1_ps(a0[k]);
                __m256 x1 = _mm256_set1_ps(a1[k]);
                __m256 x2 = _mm256_set1_ps(a2[k]);
                __m256 x3 = _mm256_set1_ps(a3[k]);
                acc0[0] = _mm256_add_ps(acc0[0], _mm256_mul_ps(x0, _mm256_load_ps(b)));
                acc0[1] = _mm256_add_ps(acc0[1], _mm256_mul_ps(x0, _mm256_load_ps(b + 8)));
                acc1[0] = _mm256_add_ps(acc1[0], _mm256_mul_ps(x1, _mm256_load_ps(b)));
                acc1[1] = _mm256_add_ps(acc1[1], _mm256_mul_ps(x1, _mm256_load_ps(b + 8)));
                acc2[0] = _mm256_add_ps(acc2[0], _mm256_mul_ps(x2, _mm256_load_ps(b)));
                acc2[1] = _mm256_add_ps(acc2[1], _mm256_mul_ps(x2, _mm256_load_ps(b + 8)));
                acc3[0] = _mm256_add_ps(acc3[0], _mm256_mul_ps(x3, _mm256_load_ps(b)));
                acc3[1] = _mm256_add_ps(acc3[1], _mm256_mul_ps(x3, _mm256_load_ps(b + 8)));
            }
            for (int r = 0; r < NN_FAST_MR; r++) {
                float *c = j->C + (size_t)(r0 + r) * j->N + c0;
                __m256 v0 = r == 0 ? acc0[0] : r == 1 ? acc1[0] : r == 2 ? acc2[0] : acc3[0];
                __m256 v1 = r == 0 ? acc0[1] : r == 1 ? acc1[1] : r == 2 ? acc2[1] : acc3[1];
                _mm256_store_ps(tmp, v0);
                _mm256_store_ps(tmp + 8, v1);
                if (kb + NN_FAST_KB >= j->K && j->bias)
                    for (int n = 0; n < nc; n++) tmp[n] += j->bias[c0 + n];
                memcpy(c, tmp, (size_t)nc * sizeof *c);
            }
        }
        for (; r0 < j->M; r0++) {
            const float *a = j->A + (size_t)r0 * j->K;
            float *c = j->C + (size_t)r0 * j->N + c0;
            __m256 acc0, acc1;
            if (kb) {
                memset(tmp, 0, sizeof tmp);
                memcpy(tmp, c, (size_t)nc * sizeof *tmp);
                acc0 = _mm256_load_ps(tmp);
                acc1 = _mm256_load_ps(tmp + 8);
            } else {
                acc0 = _mm256_setzero_ps();
                acc1 = _mm256_setzero_ps();
            }
            for (int k = kb; k < kend; k++) {
                const float *b = bp + (size_t)(k - kb) * NN_FAST_NR;
                __m256 x = _mm256_set1_ps(a[k]);
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(x, _mm256_load_ps(b)));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(x, _mm256_load_ps(b + 8)));
            }
            _mm256_store_ps(tmp, acc0);
            _mm256_store_ps(tmp + 8, acc1);
            if (kb + NN_FAST_KB >= j->K && j->bias)
                for (int n = 0; n < nc; n++) tmp[n] += j->bias[c0 + n];
            memcpy(c, tmp, (size_t)nc * sizeof *c);
        }
    }
}

__attribute__((target("avx2,fma")))
static void nn_fast_partial_avx2(const NnFastJob *j, int c0, int nc) {
    __attribute__((aligned(32))) float bp[NN_FAST_KB * NN_FAST_NR];
    __attribute__((aligned(32))) float tmp[NN_FAST_NR];
    for (int kb = 0; kb < j->K; kb += NN_FAST_KB) {
        int kend = kb + NN_FAST_KB < j->K ? kb + NN_FAST_KB : j->K;
        for (int k = kb; k < kend; k++) {
            const float *b = j->B + (size_t)k * j->N + c0;
            float *d = bp + (size_t)(k - kb) * NN_FAST_NR;
            int n = 0;
            for (; n < nc; n++) d[n] = b[n];
            for (; n < NN_FAST_NR; n++) d[n] = 0.0f;
        }
        int r0 = 0;
        for (; r0 + NN_FAST_MR <= j->M; r0 += NN_FAST_MR) {
            const float *a0 = j->A + (size_t)r0 * j->K;
            const float *a1 = a0 + j->K, *a2 = a1 + j->K, *a3 = a2 + j->K;
            __m256 acc0[2], acc1[2], acc2[2], acc3[2];
            if (kb) {
                float *c0p = j->C + (size_t)r0 * j->N + c0;
                for (int r = 0; r < NN_FAST_MR; r++) {
                    memset(tmp, 0, sizeof tmp);
                    memcpy(tmp, c0p + (size_t)r * j->N, (size_t)nc * sizeof *tmp);
                    __m256 v0 = _mm256_load_ps(tmp);
                    __m256 v1 = _mm256_load_ps(tmp + 8);
                    if (r == 0) { acc0[0] = v0; acc0[1] = v1; }
                    else if (r == 1) { acc1[0] = v0; acc1[1] = v1; }
                    else if (r == 2) { acc2[0] = v0; acc2[1] = v1; }
                    else { acc3[0] = v0; acc3[1] = v1; }
                }
            } else {
                for (int r = 0; r < NN_FAST_MR; r++) {
                    if (r == 0) { acc0[0] = _mm256_setzero_ps(); acc0[1] = _mm256_setzero_ps(); }
                    else if (r == 1) { acc1[0] = _mm256_setzero_ps(); acc1[1] = _mm256_setzero_ps(); }
                    else if (r == 2) { acc2[0] = _mm256_setzero_ps(); acc2[1] = _mm256_setzero_ps(); }
                    else { acc3[0] = _mm256_setzero_ps(); acc3[1] = _mm256_setzero_ps(); }
                }
            }
            const float *bp0 = bp;
            for (int k = kb; k < kend; k++) {
                const float *b = bp0 + (size_t)(k - kb) * NN_FAST_NR;
                __m256 x0 = _mm256_set1_ps(a0[k]);
                __m256 x1 = _mm256_set1_ps(a1[k]);
                __m256 x2 = _mm256_set1_ps(a2[k]);
                __m256 x3 = _mm256_set1_ps(a3[k]);
                acc0[0] = _mm256_fmadd_ps(x0, _mm256_load_ps(b), acc0[0]);
                acc0[1] = _mm256_fmadd_ps(x0, _mm256_load_ps(b + 8), acc0[1]);
                acc1[0] = _mm256_fmadd_ps(x1, _mm256_load_ps(b), acc1[0]);
                acc1[1] = _mm256_fmadd_ps(x1, _mm256_load_ps(b + 8), acc1[1]);
                acc2[0] = _mm256_fmadd_ps(x2, _mm256_load_ps(b), acc2[0]);
                acc2[1] = _mm256_fmadd_ps(x2, _mm256_load_ps(b + 8), acc2[1]);
                acc3[0] = _mm256_fmadd_ps(x3, _mm256_load_ps(b), acc3[0]);
                acc3[1] = _mm256_fmadd_ps(x3, _mm256_load_ps(b + 8), acc3[1]);
            }
            for (int r = 0; r < NN_FAST_MR; r++) {
                float *c = j->C + (size_t)(r0 + r) * j->N + c0;
                __m256 v0 = r == 0 ? acc0[0] : r == 1 ? acc1[0] : r == 2 ? acc2[0] : acc3[0];
                __m256 v1 = r == 0 ? acc0[1] : r == 1 ? acc1[1] : r == 2 ? acc2[1] : acc3[1];
                _mm256_store_ps(tmp, v0);
                _mm256_store_ps(tmp + 8, v1);
                if (kb + NN_FAST_KB >= j->K && j->bias)
                    for (int n = 0; n < nc; n++) tmp[n] += j->bias[c0 + n];
                memcpy(c, tmp, (size_t)nc * sizeof *c);
            }
        }
        for (; r0 < j->M; r0++) {
            const float *a = j->A + (size_t)r0 * j->K;
            float *c = j->C + (size_t)r0 * j->N + c0;
            __m256 acc0, acc1;
            if (kb) {
                memset(tmp, 0, sizeof tmp);
                memcpy(tmp, c, (size_t)nc * sizeof *tmp);
                acc0 = _mm256_load_ps(tmp);
                acc1 = _mm256_load_ps(tmp + 8);
            } else {
                acc0 = _mm256_setzero_ps();
                acc1 = _mm256_setzero_ps();
            }
            for (int k = kb; k < kend; k++) {
                const float *b = bp + (size_t)(k - kb) * NN_FAST_NR;
                __m256 x = _mm256_set1_ps(a[k]);
                acc0 = _mm256_fmadd_ps(x, _mm256_load_ps(b), acc0);
                acc1 = _mm256_fmadd_ps(x, _mm256_load_ps(b + 8), acc1);
            }
            _mm256_store_ps(tmp, acc0);
            _mm256_store_ps(tmp + 8, acc1);
            if (kb + NN_FAST_KB >= j->K && j->bias)
                for (int n = 0; n < nc; n++) tmp[n] += j->bias[c0 + n];
            memcpy(c, tmp, (size_t)nc * sizeof *c);
        }
    }
}

static void nn_fast_worker_avx(void *arg, int task) {
    const NnFastJob *j = arg;
    int p0 = task * j->g;
    int c0 = p0 * NN_FAST_NR;
    int panels = j->coltiles - p0;
    if (panels > j->g) panels = j->g;
    int full = panels;
    if (c0 + full * NN_FAST_NR > j->N) full--;
    if (full > 0) nn_fast_accum_avx(j, c0, full);
    if (full < panels) {
        int cc = c0 + full * NN_FAST_NR;
        nn_fast_partial_avx(j, cc, j->N - cc);
    }
}

__attribute__((target("avx2,fma")))
static void nn_fast_worker_avx2(void *arg, int task) {
    const NnFastJob *j = arg;
    int p0 = task * j->g;
    int c0 = p0 * NN_FAST_NR;
    int panels = j->coltiles - p0;
    if (panels > j->g) panels = j->g;
    int full = panels;
    if (c0 + full * NN_FAST_NR > j->N) full--;
    if (full > 0) nn_fast_accum_avx2(j, c0, full);
    if (full < panels) {
        int cc = c0 + full * NN_FAST_NR;
        nn_fast_partial_avx2(j, cc, j->N - cc);
    }
}
#endif

void gemm_f32_nn_fast_bias(const float *A, int M, int K,
                           const float *B, int N, float *C,
                           const float *bias) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (int i = 0; i < M; i++)
            for (int q = 0; q < N; q++)
                C[(size_t)i * N + q] = bias ? bias[q] : 0.0f;
        return;
    }
    NnFastJob j;
    j.A = A; j.B = B; j.bias = bias; j.C = C; j.M = M; j.K = K; j.N = N;
    j.coltiles = (N + NN_FAST_NR - 1) / NN_FAST_NR;
    // Two panels per task reuse each A tile better, but on small N the
    // coarser tasks leave workers idle. Pick G=2 only when it does not
    // increase the worst per-worker panel count (g * ceil(groups / nt)).
    int nt = par_threads();
    int g2 = (j.coltiles + 1) / 2;
    int g2_cost = 2 * ((g2 + nt - 1) / nt);
    int g1_cost = (j.coltiles + nt - 1) / nt;
    j.g = (j.coltiles > 1 && g2_cost <= g1_cost) ? 2 : 1;
    int groups = (j.coltiles + j.g - 1) / j.g;
#ifdef NT_HAVE_AVX2
    if (qf_isa_at_least(QF_ISA_AVX2)) {
        par_run(groups, nn_fast_worker_avx2, &j);
        return;
    }
    if (qf_isa_at_least(QF_ISA_AVX)) {
        par_run(groups, nn_fast_worker_avx, &j);
        return;
    }
#endif
    par_run(groups, nn_fast_worker_scalar, &j);
}

void gemm_f32_nn_fast(const float *A, int M, int K,
                      const float *B, int N, float *C) {
    gemm_f32_nn_fast_bias(A, M, K, B, N, C, NULL);
}

// ---- f64 companion for the Silero vocoder iSTFT projections --------------
//
// The vocoder casts its mel projections to f64 before the two 2400x2400
// iSTFT matrix products. Those products have a very tall/wide B matrix
// (2400x2400 doubles = 46 MB), so the f32 tiling below (task = one small row
// x column tile, full K scan) streamed B from DRAM once per row tile and
// stayed memory bound. Here a task owns one column panel of B, which fits in
// L2, and walks M in small row tiles with K blocked so the B panel stays hot
// in L1. Each output still accumulates k ascending, so the AVX1 path matches
// the scalar reference bit for bit; AVX2+FMA uses fused multiply-add.

#define NN64_MR 6
#define NN64_NR 8
#define NN64_KB 128
#define NN64_G  6

typedef struct {
    const double *A, *B;
    double *C;
    int M, K, N;
    int coltiles;
} Nn64FastJob;

static void nn64_tile_scalar(const Nn64FastJob *j, int c0, int nc) {
    for (int r = 0; r < j->M; r++) {
        const double *a = j->A + (size_t)r * j->K;
        double *c = j->C + (size_t)r * j->N + c0;
        for (int n = 0; n < nc; n++) {
            double s = 0.0;
            for (int k = 0; k < j->K; k++)
                s += a[k] * j->B[(size_t)k * j->N + c0 + n];
            c[n] = s;
        }
    }
}

static void nn64_worker_scalar(void *arg, int task) {
    const Nn64FastJob *j = arg;
    int p0 = task * NN64_G;
    int c0 = p0 * NN64_NR;
    int panels = j->coltiles - p0;
    if (panels > NN64_G) panels = NN64_G;
    int nc = panels * NN64_NR;
    if (c0 + nc > j->N) nc = j->N - c0;
    nn64_tile_scalar(j, c0, nc);
}

#ifdef NT_HAVE_AVX2
__attribute__((target("avx")))
static void nn64_accum_avx(const Nn64FastJob *j, int c0, int panels) {
    // Pack G column panels of the current K block contiguously: the original
    // row stride (N doubles) maps the lines to only a few L1 sets, and
    // processing several panels per row tile reuses each A row in L1.
    __attribute__((aligned(32))) double bp[NN64_G * NN64_KB * NN64_NR];
    for (int kb = 0; kb < j->K; kb += NN64_KB) {
        int kend = kb + NN64_KB < j->K ? kb + NN64_KB : j->K;
        for (int p = 0; p < panels; p++) {
            for (int k = kb; k < kend; k++) {
                const double *b = j->B + (size_t)k * j->N + c0 + p * NN64_NR;
                double *d = bp + ((size_t)p * NN64_KB + (size_t)(k - kb)) * NN64_NR;
                _mm256_store_pd(d, _mm256_loadu_pd(b));
                _mm256_store_pd(d + 4, _mm256_loadu_pd(b + 4));
            }
        }
        for (int r0 = 0; r0 < j->M; r0 += NN64_MR) {
            int mr = j->M - r0 < NN64_MR ? j->M - r0 : NN64_MR;
            if (mr == NN64_MR) {
                const double *a0 = j->A + (size_t)r0 * j->K;
                const double *a1 = a0 + j->K, *a2 = a1 + j->K;
                const double *a3 = a2 + j->K, *a4 = a3 + j->K;
                const double *a5 = a4 + j->K;
                for (int p = 0; p < panels; p++) {
                    int cc = c0 + p * NN64_NR;
                    __m256d acc[NN64_MR][2];
                    if (kb == 0) {
                        for (int r = 0; r < NN64_MR; r++) {
                            acc[r][0] = _mm256_setzero_pd();
                            acc[r][1] = _mm256_setzero_pd();
                        }
                    } else {
                        for (int r = 0; r < NN64_MR; r++) {
                            const double *c = j->C + (size_t)(r0 + r) * j->N + cc;
                            acc[r][0] = _mm256_loadu_pd(c);
                            acc[r][1] = _mm256_loadu_pd(c + 4);
                        }
                    }
                    const double *bp0 = bp + (size_t)p * NN64_KB * NN64_NR;
                    for (int k = kb; k < kend; k++) {
                        const double *b = bp0 + (size_t)(k - kb) * NN64_NR;
                        __m256d b0 = _mm256_load_pd(b);
                        __m256d b1 = _mm256_load_pd(b + 4);
                        __m256d x0 = _mm256_set1_pd(a0[k]);
                        __m256d x1 = _mm256_set1_pd(a1[k]);
                        __m256d x2 = _mm256_set1_pd(a2[k]);
                        __m256d x3 = _mm256_set1_pd(a3[k]);
                        __m256d x4 = _mm256_set1_pd(a4[k]);
                        __m256d x5 = _mm256_set1_pd(a5[k]);
                        acc[0][0] = _mm256_add_pd(acc[0][0], _mm256_mul_pd(x0, b0));
                        acc[0][1] = _mm256_add_pd(acc[0][1], _mm256_mul_pd(x0, b1));
                        acc[1][0] = _mm256_add_pd(acc[1][0], _mm256_mul_pd(x1, b0));
                        acc[1][1] = _mm256_add_pd(acc[1][1], _mm256_mul_pd(x1, b1));
                        acc[2][0] = _mm256_add_pd(acc[2][0], _mm256_mul_pd(x2, b0));
                        acc[2][1] = _mm256_add_pd(acc[2][1], _mm256_mul_pd(x2, b1));
                        acc[3][0] = _mm256_add_pd(acc[3][0], _mm256_mul_pd(x3, b0));
                        acc[3][1] = _mm256_add_pd(acc[3][1], _mm256_mul_pd(x3, b1));
                        acc[4][0] = _mm256_add_pd(acc[4][0], _mm256_mul_pd(x4, b0));
                        acc[4][1] = _mm256_add_pd(acc[4][1], _mm256_mul_pd(x4, b1));
                        acc[5][0] = _mm256_add_pd(acc[5][0], _mm256_mul_pd(x5, b0));
                        acc[5][1] = _mm256_add_pd(acc[5][1], _mm256_mul_pd(x5, b1));
                    }
                    for (int r = 0; r < NN64_MR; r++) {
                        double *c = j->C + (size_t)(r0 + r) * j->N + cc;
                        _mm256_storeu_pd(c, acc[r][0]);
                        _mm256_storeu_pd(c + 4, acc[r][1]);
                    }
                }
            } else {
                for (int r = 0; r < mr; r++) {
                    const double *a = j->A + (size_t)(r0 + r) * j->K;
                    for (int p = 0; p < panels; p++) {
                        int cc = c0 + p * NN64_NR;
                        double *c = j->C + (size_t)(r0 + r) * j->N + cc;
                        const double *bp0 = bp + (size_t)p * NN64_KB * NN64_NR;
                        for (int n = 0; n < NN64_NR; n++) {
                            double s = kb == 0 ? 0.0 : c[n];
                            for (int k = kb; k < kend; k++)
                                s += a[k] * bp0[(size_t)(k - kb) * NN64_NR + n];
                            c[n] = s;
                        }
                    }
                }
            }
        }
    }
}

__attribute__((target("avx2,fma")))
static void nn64_accum_avx2(const Nn64FastJob *j, int c0, int panels) {
    __attribute__((aligned(32))) double bp[NN64_G * NN64_KB * NN64_NR];
    for (int kb = 0; kb < j->K; kb += NN64_KB) {
        int kend = kb + NN64_KB < j->K ? kb + NN64_KB : j->K;
        for (int p = 0; p < panels; p++) {
            for (int k = kb; k < kend; k++) {
                const double *b = j->B + (size_t)k * j->N + c0 + p * NN64_NR;
                double *d = bp + ((size_t)p * NN64_KB + (size_t)(k - kb)) * NN64_NR;
                _mm256_store_pd(d, _mm256_loadu_pd(b));
                _mm256_store_pd(d + 4, _mm256_loadu_pd(b + 4));
            }
        }
        for (int r0 = 0; r0 < j->M; r0 += NN64_MR) {
            int mr = j->M - r0 < NN64_MR ? j->M - r0 : NN64_MR;
            if (mr == NN64_MR) {
                const double *a0 = j->A + (size_t)r0 * j->K;
                const double *a1 = a0 + j->K, *a2 = a1 + j->K;
                const double *a3 = a2 + j->K, *a4 = a3 + j->K;
                const double *a5 = a4 + j->K;
                for (int p = 0; p < panels; p++) {
                    int cc = c0 + p * NN64_NR;
                    __m256d acc[NN64_MR][2];
                    if (kb == 0) {
                        for (int r = 0; r < NN64_MR; r++) {
                            acc[r][0] = _mm256_setzero_pd();
                            acc[r][1] = _mm256_setzero_pd();
                        }
                    } else {
                        for (int r = 0; r < NN64_MR; r++) {
                            const double *c = j->C + (size_t)(r0 + r) * j->N + cc;
                            acc[r][0] = _mm256_loadu_pd(c);
                            acc[r][1] = _mm256_loadu_pd(c + 4);
                        }
                    }
                    const double *bp0 = bp + (size_t)p * NN64_KB * NN64_NR;
                    for (int k = kb; k < kend; k++) {
                        const double *b = bp0 + (size_t)(k - kb) * NN64_NR;
                        __m256d b0 = _mm256_load_pd(b);
                        __m256d b1 = _mm256_load_pd(b + 4);
                        __m256d x0 = _mm256_set1_pd(a0[k]);
                        __m256d x1 = _mm256_set1_pd(a1[k]);
                        __m256d x2 = _mm256_set1_pd(a2[k]);
                        __m256d x3 = _mm256_set1_pd(a3[k]);
                        __m256d x4 = _mm256_set1_pd(a4[k]);
                        __m256d x5 = _mm256_set1_pd(a5[k]);
                        acc[0][0] = _mm256_fmadd_pd(x0, b0, acc[0][0]);
                        acc[0][1] = _mm256_fmadd_pd(x0, b1, acc[0][1]);
                        acc[1][0] = _mm256_fmadd_pd(x1, b0, acc[1][0]);
                        acc[1][1] = _mm256_fmadd_pd(x1, b1, acc[1][1]);
                        acc[2][0] = _mm256_fmadd_pd(x2, b0, acc[2][0]);
                        acc[2][1] = _mm256_fmadd_pd(x2, b1, acc[2][1]);
                        acc[3][0] = _mm256_fmadd_pd(x3, b0, acc[3][0]);
                        acc[3][1] = _mm256_fmadd_pd(x3, b1, acc[3][1]);
                        acc[4][0] = _mm256_fmadd_pd(x4, b0, acc[4][0]);
                        acc[4][1] = _mm256_fmadd_pd(x4, b1, acc[4][1]);
                        acc[5][0] = _mm256_fmadd_pd(x5, b0, acc[5][0]);
                        acc[5][1] = _mm256_fmadd_pd(x5, b1, acc[5][1]);
                    }
                    for (int r = 0; r < NN64_MR; r++) {
                        double *c = j->C + (size_t)(r0 + r) * j->N + cc;
                        _mm256_storeu_pd(c, acc[r][0]);
                        _mm256_storeu_pd(c + 4, acc[r][1]);
                    }
                }
            } else {
                for (int r = 0; r < mr; r++) {
                    const double *a = j->A + (size_t)(r0 + r) * j->K;
                    for (int p = 0; p < panels; p++) {
                        int cc = c0 + p * NN64_NR;
                        double *c = j->C + (size_t)(r0 + r) * j->N + cc;
                        const double *bp0 = bp + (size_t)p * NN64_KB * NN64_NR;
                        for (int n = 0; n < NN64_NR; n++) {
                            double s = kb == 0 ? 0.0 : c[n];
                            for (int k = kb; k < kend; k++)
                                s += a[k] * bp0[(size_t)(k - kb) * NN64_NR + n];
                            c[n] = s;
                        }
                    }
                }
            }
        }
    }
}

static void nn64_worker_avx(void *arg, int task) {
    const Nn64FastJob *j = arg;
    int p0 = task * NN64_G;
    int c0 = p0 * NN64_NR;
    int panels = j->coltiles - p0;
    if (panels > NN64_G) panels = NN64_G;
    int full = panels;
    if (c0 + full * NN64_NR > j->N) full--;
    if (full > 0) nn64_accum_avx(j, c0, full);
    if (full < panels) {
        int cc = c0 + full * NN64_NR;
        nn64_tile_scalar(j, cc, j->N - cc);
    }
}

static void nn64_worker_avx2(void *arg, int task) {
    const Nn64FastJob *j = arg;
    int p0 = task * NN64_G;
    int c0 = p0 * NN64_NR;
    int panels = j->coltiles - p0;
    if (panels > NN64_G) panels = NN64_G;
    int full = panels;
    if (c0 + full * NN64_NR > j->N) full--;
    if (full > 0) nn64_accum_avx2(j, c0, full);
    if (full < panels) {
        int cc = c0 + full * NN64_NR;
        nn64_tile_scalar(j, cc, j->N - cc);
    }
}
#endif

void gemm_f64_nn_fast(const double *A, int M, int K,
                      const double *B, int N, double *C) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (size_t i = 0; i < (size_t)M * (size_t)N; i++) C[i] = 0.0;
        return;
    }
    Nn64FastJob j;
    j.A = A; j.B = B; j.C = C; j.M = M; j.K = K; j.N = N;
    j.coltiles = (N + NN64_NR - 1) / NN64_NR;
    int groups = (j.coltiles + NN64_G - 1) / NN64_G;
#ifdef NT_HAVE_AVX2
    if (qf_isa_at_least(QF_ISA_AVX2)) {
        par_run(groups, nn64_worker_avx2, &j);
        return;
    }
    if (qf_isa_at_least(QF_ISA_AVX)) {
        par_run(groups, nn64_worker_avx, &j);
        return;
    }
#endif
    par_run(groups, nn64_worker_scalar, &j);
}
