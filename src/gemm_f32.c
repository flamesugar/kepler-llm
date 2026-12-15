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
