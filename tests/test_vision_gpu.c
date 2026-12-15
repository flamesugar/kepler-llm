// test_vision_gpu.c — device kernels behind the GPU vision tower.
//
// Validates mm_f32_nt (the transB GEMM the tower uses for every matmul) and
// the four elementwise kernels against scalar CPU references. The shapes
// include the tower's own (K = C = 768, N = 3C = 2304) and deliberately
// unaligned M/N so the row/column guards and the K tail are exercised.
#include "onnx_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
static float frand(void) { return (float)(rand() % 2000 - 1000) / 500.0f; }

static void check_ok(int ok, const char *name, double err, double tol) {
    printf("%-28s max|err|=%.3e %s\n", name, err, ok ? "OK" : "FAIL");
    if (!ok) fails++;
}

static unsigned long long upload(const void *src, size_t nbytes) {
    unsigned long long p = 0;
    if (og_dev_alloc(nbytes, &p) || og_upload(p, src, nbytes)) {
        fprintf(stderr, "alloc/upload: %s\n", og_last_error());
        exit(1);
    }
    return p;
}

static void download(unsigned long long p, void *dst, size_t nbytes) {
    if (og_download(dst, p, nbytes)) {
        fprintf(stderr, "download: %s\n", og_last_error());
        exit(1);
    }
}

// out[M,N] = A[M,K] * B[N,K]^T (transb) or A[M,K] * B[K,N], comparing only
// the written [M,N] window of the strided output buffer.
static void test_mm(int transb, int M, int K, int N, int astride, int bstride,
                    int ostride) {
    float *A = malloc((size_t)M * astride * sizeof *A);
    float *B = malloc((size_t)(transb ? N : K) * bstride * sizeof *B);
    float *O = malloc((size_t)M * ostride * sizeof *O);
    float *R = malloc((size_t)M * ostride * sizeof *R);
    if (!A || !B || !O || !R) exit(1);
    for (int i = 0; i < M * astride; i++) A[i] = frand();
    for (int i = 0; i < (transb ? N : K) * bstride; i++) B[i] = frand();
    for (int i = 0; i < M * ostride; i++) O[i] = R[i] = 12345.0f;

    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0.0;
            for (int k = 0; k < K; k++) {
                double bv = transb ? B[(size_t)n * bstride + k]
                                   : B[(size_t)k * bstride + n];
                s += (double)A[(size_t)m * astride + k] * bv;
            }
            R[(size_t)m * ostride + n] = (float)s;
        }

    unsigned long long da = upload(A, (size_t)M * astride * 4);
    unsigned long long db = upload(B, (size_t)(transb ? N : K) * bstride * 4);
    unsigned long long dout = 0;
    og_dev_alloc((size_t)M * ostride * 4, &dout);
    og_upload(dout, O, (size_t)M * ostride * 4);   // sentinel for columns >= N
    int rc = transb
        ? og_mm_f32_nt(dout, da, db, M, K, N, astride, bstride, ostride)
        : og_mm_f32_nn(dout, da, db, M, K, N, astride, bstride, ostride);
    og_sync();
    download(dout, O, (size_t)M * ostride * 4);

    double e = 0.0, mag = 0.0;
    int untouched = 0;
    for (int m = 0; m < M; m++)
        for (int j = 0; j < ostride; j++) {
            double want = (j < N) ? R[(size_t)m * ostride + j] : 12345.0;
            double d = fabs((double)O[(size_t)m * ostride + j] - want);
            if (j >= N && O[(size_t)m * ostride + j] != 12345.0f) untouched++;
            if (j >= N) continue;
            if (d > e) e = d;
            if (fabs(want) > mag) mag = fabs(want);
        }
    double tol = 1e-4 * (1.0 + mag);
    char nm[64];
    snprintf(nm, sizeof nm, "mm_%s %dx%dx%d", transb ? "nt" : "nn", M, K, N);
    check_ok(rc == 0 && e <= tol && !untouched, nm, e, tol);
    if (rc != 0) printf("  launch: %s\n", og_last_error());
    og_dev_free(da, (size_t)M * astride * 4);
    og_dev_free(db, (size_t)(transb ? N : K) * bstride * 4);
    og_dev_free(dout, (size_t)M * ostride * 4);
    free(A); free(B); free(O); free(R);
}

static void test_gelu(int n) {
    float *a = malloc((size_t)n * 4), *o = malloc((size_t)n * 4);
    for (int i = 0; i < n; i++) a[i] = frand() * 4.0f;
    unsigned long long da = upload(a, (size_t)n * 4), dout = 0;
    og_dev_alloc((size_t)n * 4, &dout);
    int rc = og_vision_gelu(dout, da, n);
    og_sync();
    download(dout, o, (size_t)n * 4);
    double e = 0.0;
    for (int i = 0; i < n; i++) {
        double want = 0.5 * a[i] * (1.0 + erf(a[i] * 0.7071067811865476));
        double d = fabs(o[i] - want);
        if (d > e) e = d;
    }
    check_ok(rc == 0 && e < 5e-6, "vision_gelu", e, 5e-6);
    og_dev_free(da, (size_t)n * 4);
    og_dev_free(dout, (size_t)n * 4);
    free(a); free(o);
}

static void test_bias(int rows, int cols) {
    int n = rows * cols;
    float *a = malloc((size_t)n * 4), *b = malloc((size_t)cols * 4);
    float *o = malloc((size_t)n * 4);
    for (int i = 0; i < n; i++) a[i] = frand();
    for (int i = 0; i < cols; i++) b[i] = frand();
    unsigned long long da = upload(a, (size_t)n * 4), db = upload(b, (size_t)cols * 4);
    unsigned long long dout = 0;
    og_dev_alloc((size_t)n * 4, &dout);
    int rc = og_vision_bias(dout, da, db, cols, n);
    og_sync();
    download(dout, o, (size_t)n * 4);
    double e = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fabs(o[i] - (a[i] + b[i % cols]));
        if (d > e) e = d;
    }
    check_ok(rc == 0 && e < 1e-6, "vision_bias", e, 1e-6);
    og_dev_free(da, (size_t)n * 4);
    og_dev_free(db, (size_t)cols * 4);
    og_dev_free(dout, (size_t)n * 4);
    free(a); free(b); free(o);
}

static void test_add(int n) {
    float *a = malloc((size_t)n * 4), *b = malloc((size_t)n * 4);
    float *o = malloc((size_t)n * 4);
    for (int i = 0; i < n; i++) { a[i] = frand(); b[i] = frand(); }
    unsigned long long da = upload(a, (size_t)n * 4), db = upload(b, (size_t)n * 4);
    unsigned long long dout = 0;
    og_dev_alloc((size_t)n * 4, &dout);
    int rc = og_vision_add(dout, da, db, n);
    og_sync();
    download(dout, o, (size_t)n * 4);
    double e = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fabs(o[i] - (a[i] + b[i]));
        if (d > e) e = d;
    }
    check_ok(rc == 0 && e < 1e-7, "vision_add", e, 1e-7);
    og_dev_free(da, (size_t)n * 4);
    og_dev_free(db, (size_t)n * 4);
    og_dev_free(dout, (size_t)n * 4);
    free(a); free(b); free(o);
}

// Copy of vision.c's apply_vision_rope, over an interleaved qkv tile.
static void rope_ref(float *qkv, const float *bias, const float *cs,
                     const float *sn, int n, int H, int D) {
    const int C = H * D, rot = D / 2;
    for (int t = 0; t < n; t++)
        for (int part = 0; part < 3; part++)
            for (int h = 0; h < H; h++)
                for (int i = 0; i < D; i++) {
                    size_t idx = ((size_t)t * 3 + part) * C + (size_t)h * D + i;
                    qkv[idx] += bias[(size_t)part * C + (size_t)h * D + i];
                }
    for (int t = 0; t < n; t++)
        for (int part = 0; part < 2; part++)
            for (int h = 0; h < H; h++)
                for (int i = 0; i < rot; i++) {
                    size_t idx = ((size_t)t * 3 + part) * C + (size_t)h * D + i;
                    float *x0 = &qkv[idx], *x1 = &qkv[idx + rot];
                    float a0 = *x0, a1 = *x1;
                    float c = cs[(size_t)t * rot + i], s = sn[(size_t)t * rot + i];
                    x0[0] = a0 * c - a1 * s;
                    x1[0] = a0 * s + a1 * c;
                }
}

static void test_rope(int n, int H, int D, float scale, int qscaled) {
    const int C = H * D, rot = D / 2, half = rot / 2, W = 3 * C;
    size_t nq = (size_t)n * W, nb = W, nc = (size_t)n * rot;
    float *a = malloc(nq * 4), *b = malloc(nb * 4);
    float *cs = malloc(nc * 4), *sn = malloc(nc * 4), *o = malloc(nq * 4);
    int *rows = malloc((size_t)n * sizeof *rows), *cols = malloc((size_t)n * sizeof *cols);
    if (!a || !b || !cs || !sn || !o || !rows || !cols) exit(1);
    for (size_t i = 0; i < nq; i++) a[i] = frand();
    for (size_t i = 0; i < nb; i++) b[i] = frand();
    float theta = powf(10000.0f, -2.0f / (float)rot), freq[128];
    for (int i = 0; i < rot; i++) freq[i] = powf(theta, (float)(i % half));
    for (int t = 0; t < n; t++) {
        rows[t] = t % 7;
        cols[t] = (t * 3) % 5;
        for (int i = 0; i < rot; i++) {
            float ang = (float)(i < half ? rows[t] : cols[t]) * freq[i];
            cs[(size_t)t * rot + i] = cosf(ang);
            sn[(size_t)t * rot + i] = sinf(ang);
        }
    }
    memcpy(o, a, nq * 4);
    rope_ref(o, b, cs, sn, n, H, D);
    if (qscaled)
        for (int t = 0; t < n; t++)
            for (int h = 0; h < H; h++)
                for (int i = 0; i < D; i++)
                    o[((size_t)t * 3) * C + (size_t)h * D + i] *= scale;

    unsigned long long dq = upload(a, nq * 4), db = upload(b, nb * 4);
    unsigned long long dc = upload(cs, nc * 4), ds = upload(sn, nc * 4);
    int rc = og_vision_qkv_rope(dq, db, dc, ds, H, D, (int)nq, scale);
    og_sync();
    download(dq, a, nq * 4);
    double e = 0.0;
    for (size_t i = 0; i < nq; i++) {
        double d = fabs((double)a[i] - o[i]);
        if (d > e) e = d;
    }
    char nm[64];
    snprintf(nm, sizeof nm, "vision_qkv_rope H=%d D=%d%s", H, D,
             qscaled ? " +qscale" : "");
    check_ok(rc == 0 && e < 1e-6, nm, e, 1e-6);
    og_dev_free(dq, nq * 4);
    og_dev_free(db, nb * 4);
    og_dev_free(dc, nc * 4);
    og_dev_free(ds, nc * 4);
    free(a); free(b); free(cs); free(sn); free(o); free(rows); free(cols);
}

int main(void) {
    if (og_init()) {
        // The kernels here only exist on the device; on a machine without a
        // usable card there is nothing to compare, same as test_onnx_exec.
        printf("test_vision_gpu: skip (no GPU: %s)\n", og_last_error());
        return 0;
    }
    srand(1234);

    test_mm(1, 7, 5, 11, 8, 12, 16);
    test_mm(1, 13, 768, 37, 768, 768, 40);
    test_mm(1, 64, 64, 96, 64, 64, 96);
    test_mm(1, 192, 3072, 1024, 3072, 3072, 1024);
    test_mm(0, 7, 5, 11, 8, 16, 16);
    test_mm(0, 48, 48, 64, 48, 2304, 768);   // attention P*V geometry
    test_mm(0, 768, 768, 64, 768, 2304, 768);
    test_gelu(4096);
    test_bias(7, 13);
    test_bias(192, 1024);
    test_add(5000);
    test_rope(5, 3, 8, 1.0f, 0);
    test_rope(8, 12, 64, 1.0f / sqrtf(64.0f), 1);

    printf("test_vision_gpu: %s\n", fails ? "FAILED" : "all checks passed");
    return fails ? 1 : 0;
}
