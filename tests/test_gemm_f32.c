// test_gemm_f32 — the shared GEMM against a naive reference in both layouts.
//
// The two layouts call different inner loops (k-outer axpy vs row dot), so a
// wrong transpose, a mixed-up bias index or a missing k tail shows up here,
// not in a VITS waveform. Odd sizes keep the scalar tail of both loops live.
#include "gemm_f32.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static float val(int a, int b) {
    return (float)((a * 17 + b * 29) % 23 - 11) / 7.0f;
}

static int close_enough(const float *got, const float *want, int n) {
    for (int i = 0; i < n; i++)
        if (fabs((double)got[i] - (double)want[i]) > 1e-5) return 0;
    return 1;
}

int main(void) {
    const int M = 37, K = 19, N = 23;   // deliberately not multiples of the tiles
    float *A = malloc((size_t)M * K * sizeof *A);
    float *B = malloc((size_t)K * N * sizeof *B);
    float *C = malloc((size_t)M * N * sizeof *C);
    float *Bt = malloc((size_t)N * K * sizeof *Bt);
    float *Ct = malloc((size_t)N * M * sizeof *Ct);
    float *want = malloc((size_t)M * N * sizeof *want);
    float *bias = malloc((size_t)M * sizeof *bias);
    float *bias_nt = malloc((size_t)M * sizeof *bias);
    check(A && B && C && Bt && Ct && want && bias && bias_nt, "fixtures allocated");
    if (!(A && B && C && Bt && Ct && want && bias && bias_nt)) return 1;

    for (int m = 0; m < M; m++) {
        for (int k = 0; k < K; k++) A[(size_t)m * K + k] = val(m, k);
        bias[m] = (float)m * 0.01f;
        bias_nt[m] = bias[m];
    }
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) B[(size_t)k * N + n] = val(k + 3, n);
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++) Bt[(size_t)n * K + k] = B[(size_t)k * N + n];

    // nn, no bias.
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)A[(size_t)m * K + k] * B[(size_t)k * N + n];
            want[(size_t)m * N + n] = (float)s;
        }
    gemm_f32_nn(A, M, K, B, N, C, NULL);
    check(close_enough(C, want, M * N), "nn matches the reference");

    // nn with bias.
    gemm_f32_nn(A, M, K, B, N, C, bias);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) want[(size_t)m * N + n] += bias[m];
    check(close_enough(C, want, M * N), "nn applies the bias by row");

    // nt: C[n][m], bias by m.
    for (int n = 0; n < N; n++)
        for (int m = 0; m < M; m++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)A[(size_t)m * K + k] * Bt[(size_t)n * K + k];
            want[(size_t)n * M + m] = (float)s + (float)m * 0.01f;
        }
    gemm_f32_nt(A, M, K, Bt, N, Ct, bias_nt);
    check(close_enough(Ct, want, N * M), "nt matches the reference and bias");

    // Blocked nn used by the vision attention P*V product, including the
    // partial 4x16 tiles at the edges.
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)A[(size_t)m * K + k] * B[(size_t)k * N + n];
            C[(size_t)m * N + n] = -1.0f;
            want[(size_t)m * N + n] = (float)s;
        }
    gemm_f32_nn_fast(A, M, K, B, N, C);
    check(close_enough(C, want, M * N), "nn_fast matches the reference");

    // f64 companion used by the Silero vocoder iSTFT projections: K larger
    // than one cache block and partial row/column tiles at the edges.
    {
        const int M6 = 37, K6 = 300, N6 = 23;
        double *A6 = malloc((size_t)M6 * K6 * sizeof *A6);
        double *B6 = malloc((size_t)K6 * N6 * sizeof *B6);
        double *C6 = malloc((size_t)M6 * N6 * sizeof *C6);
        check(A6 && B6 && C6, "f64 fixtures allocated");
        if (A6 && B6 && C6) {
            for (int m = 0; m < M6; m++)
                for (int k = 0; k < K6; k++)
                    A6[(size_t)m * K6 + k] =
                        (double)((m * 17 + k * 29) % 23 - 11) / 7.0;
            for (int k = 0; k < K6; k++)
                for (int n = 0; n < N6; n++)
                    B6[(size_t)k * N6 + n] =
                        (double)(((k + 3) * 13 + n * 7) % 19 - 9) / 5.0;
            gemm_f64_nn_fast(A6, M6, K6, B6, N6, C6);
            int ok64 = 1;
            for (int m = 0; m < M6 && ok64; m++)
                for (int n = 0; n < N6; n++) {
                    double s = 0;
                    for (int k = 0; k < K6; k++)
                        s += A6[(size_t)m * K6 + k] * B6[(size_t)k * N6 + n];
                    double got = C6[(size_t)m * N6 + n];
                    if (fabs(got - s) > 1e-9 * (1.0 + fabs(s))) ok64 = 0;
                }
            check(ok64, "f64 nn_fast matches the reference across k blocks");
        }
        free(A6); free(B6); free(C6);
    }

    // Two host threads may enter the shared par_run pool at the same time
    // (for example VAD and streaming ASR in hands-free chat). The jobs must
    // stay isolated and produce the same result as a single-threaded call.
    {
        enum { CM = 48, CK = 64, CN = 48, CL = 12 };
        typedef struct { int seed; int ok; } ParJob;
        static float PA[2][CM * CK], PB[2][CK * CN], PC[2][CM * CN], PW[2][CM * CN];
        for (int t = 0; t < 2; t++) {
            for (int m = 0; m < CM; m++)
                for (int k = 0; k < CK; k++)
                    PA[t][m * CK + k] = val(m + t * 7, k);
            for (int k = 0; k < CK; k++)
                for (int n = 0; n < CN; n++)
                    PB[t][k * CN + n] = val(k + t * 5 + 3, n);
            gemm_f32_nn(PA[t], CM, CK, PB[t], CN, PW[t], NULL);
        }
        ParJob jobs[2] = { {0, 1}, {1, 1} };
        void *par_gemm(void *arg) {
            ParJob *jb = arg;
            for (int r = 0; r < CL; r++) {
                gemm_f32_nn(PA[jb->seed], CM, CK, PB[jb->seed], CN,
                            PC[jb->seed], NULL);
                for (int i = 0; i < CM * CN; i++)
                    if (fabs((double)PC[jb->seed][i] - (double)PW[jb->seed][i]) > 1e-6)
                        jb->ok = 0;
            }
            return NULL;
        }
        pthread_t th[2];
        int made = pthread_create(&th[0], NULL, par_gemm, &jobs[0]) == 0 &&
                   pthread_create(&th[1], NULL, par_gemm, &jobs[1]) == 0;
        if (made) { pthread_join(th[0], NULL); pthread_join(th[1], NULL); }
        check(made && jobs[0].ok && jobs[1].ok,
              "concurrent gemm calls stay isolated");
    }

    free(A); free(B); free(C); free(Bt); free(Ct); free(want); free(bias); free(bias_nt);
    printf(fails ? "test_gemm_f32: %d failure(s)\n"
                 : "test_gemm_f32: all checks passed\n", fails);
    return fails ? 1 : 0;
}
