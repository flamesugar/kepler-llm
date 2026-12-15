// test_backend_ops — the shared operation table stays complete and its CPU
// bodies behave like the adapters they replaced.
//
// The checks pin down ordering/precision-sensitive behavior: in-place calls
// must produce the same bits as out-of-place ones, softmax rows must normalize
// including a non-trailing axis for the f64 variant, and the CUDA record must
// expose every device launcher while keeping the generic CPU fallbacks.
#include "backend_ops.h"
#include "gemm_f32.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static float val(int i, int salt) {
    return (float)(((i * 37 + salt * 91) % 101) - 50) / 13.0f;
}

static int same_bits(const float *a, const float *b, size_t n) {
    return memcmp(a, b, n * sizeof *a) == 0;
}

static int close_enough(const float *got, const float *want, size_t n,
                        double tol) {
    for (size_t i = 0; i < n; i++)
        if (fabs((double)got[i] - (double)want[i]) > tol) return 0;
    return 1;
}

int main(void) {
    const BackendOps *cpu = backend_ops_find("cpu");
    const BackendOps *cuda = backend_ops_find("cuda");
    check(cpu && cuda, "cpu and cuda records are registered");
    check(backend_ops_count() >= 2, "registry has both backends");
    check(backend_ops_at(-1) == NULL &&
          backend_ops_at(backend_ops_count()) == NULL,
          "registry bounds are enforced");
    check(backend_ops_find(NULL) == NULL && backend_ops_find("") == NULL &&
          backend_ops_find("no-such-backend") == NULL,
          "unknown backend names are NULL");
    if (!cpu || !cuda) return 1;

    int complete = 1, unique = 1;
    for (int i = 0; i < backend_ops_count(); i++) {
        const BackendOps *b = backend_ops_at(i);
        if (!b || !b->name || !*b->name) complete = 0;
        if (!b || !b->layernorm_f64 || !b->layernorm_f32 || !b->gelu ||
            !b->softmax_f64 || !b->softmax_f32 || !b->add ||
            !b->matmul_nn || !b->matmul_nt) complete = 0;
        if (b && backend_ops_find(b->name) != b) complete = 0;
        for (int j = 0; j < i; j++)
            if (!strcmp(backend_ops_at(i)->name, backend_ops_at(j)->name))
                unique = 0;
    }
    check(complete, "every record has a name, all host ops and lookup");
    check(unique, "backend names are unique");
    check(!cpu->is_device && cpu->layernorm_dev == NULL &&
          cpu->softmax_dev == NULL && cpu->gelu_dev == NULL &&
          cpu->add_dev == NULL && cpu->matmul_batched_dev == NULL &&
          cpu->matmul_nt_dev == NULL && cpu->matmul_nn_dev == NULL,
          "cpu record has no device launchers");
    check(cuda->is_device && cuda->layernorm_dev && cuda->softmax_dev &&
          cuda->gelu_dev && cuda->add_dev && cuda->matmul_batched_dev &&
          cuda->matmul_nt_dev && cuda->matmul_nn_dev,
          "cuda record exposes every device launcher");
    check(cuda->layernorm_f64 == cpu->layernorm_f64 &&
          cuda->layernorm_f32 == cpu->layernorm_f32 &&
          cuda->gelu == cpu->gelu && cuda->softmax_f64 == cpu->softmax_f64 &&
          cuda->softmax_f32 == cpu->softmax_f32 && cuda->add == cpu->add &&
          cuda->matmul_nn == cpu->matmul_nn &&
          cuda->matmul_nt == cpu->matmul_nt,
          "cuda host fallbacks are the generic CPU bodies");

    // ---- layer_norm_f32: rows, gamma/beta, in-place alias ------------------
    enum { R = 3, C = 17 };
    float *x = malloc(R * C * sizeof *x);
    float *y = malloc(R * C * sizeof *y);
    float *ref = malloc(R * C * sizeof *ref);
    float *g = malloc(C * sizeof *g);
    float *b = malloc(C * sizeof *b);
    check(x && y && ref && g && b, "layer norm fixtures allocated");
    if (!(x && y && ref && g && b)) return 1;
    for (int i = 0; i < R * C; i++) x[i] = val(i, 1);
    for (int i = 0; i < C; i++) { g[i] = val(i, 2); b[i] = val(i, 3); }

    // Independent double-precision reference; tolerance only, the exact bit
    // check below is separate-output vs in-place.
    for (int r = 0; r < R; r++) {
        double mean = 0;
        for (int i = 0; i < C; i++) mean += x[r * C + i];
        mean /= C;
        double var = 0;
        for (int i = 0; i < C; i++) {
            double d = (double)x[r * C + i] - mean;
            var += d * d;
        }
        var /= C;
        double inv = 1.0 / sqrt(var + 1e-5);
        for (int i = 0; i < C; i++)
            ref[r * C + i] = (float)(((double)x[r * C + i] - mean) * inv * g[i] + b[i]);
    }
    check(cpu->layernorm_f32(y, x, g, b, R, C, 1e-5f) == 0 &&
          close_enough(y, ref, R * C, 1e-4),
          "layer_norm_f32 matches a double reference on full rows");
    float *inplace = malloc(R * C * sizeof *inplace);
    check(inplace != NULL, "layer norm copy allocated");
    if (inplace) {
        memcpy(inplace, x, R * C * sizeof *inplace);
        check(cpu->layernorm_f32(inplace, inplace, g, b, R, C, 1e-5f) == 0 &&
              same_bits(inplace, y, R * C),
              "layer_norm_f32 in-place equals out-of-place bit for bit");
        free(inplace);
    }
    float badg[4] = { 0 };
    check(cpu->layernorm_f32(y, x, g, b, R, C, 1e-5f) == 0 &&
          cpu->layernorm_f32(NULL, x, g, b, R, C, 1e-5f) < 0 &&
          cpu->layernorm_f32(y, x, NULL, b, R, C, 1e-5f) < 0 &&
          cpu->layernorm_f32(y, x, g, b, R, 0, 1e-5f) < 0,
          "layer_norm_f32 rejects missing pointers and empty columns");
    (void)badg;

    // ---- layer_norm_f64: scalar/repeated broadcast, alias ------------------
    // Use gamma of length 1 and beta of length C for broadcast coverage.
    for (int r = 0; r < R; r++) {
        double mean = 0;
        for (int i = 0; i < C; i++) mean += x[r * C + i];
        mean /= C;
        double var = 0;
        for (int i = 0; i < C; i++) {
            double d = (double)x[r * C + i] - mean;
            var += d * d;
        }
        var /= C;
        double inv = 1.0 / sqrt(var + 1e-5);
        for (int i = 0; i < C; i++)
            ref[r * C + i] = (float)(((double)x[r * C + i] - mean) * inv * g[0] + b[i]);
    }
    check(cpu->layernorm_f64(y, x, g, b, R, C, 1e-5, 1, C) == 0 &&
          close_enough(y, ref, R * C, 1e-5),
          "layer_norm_f64 broadcasts a scalar gamma and matches reference");
    inplace = malloc(R * C * sizeof *inplace);
    if (inplace) {
        memcpy(inplace, x, R * C * sizeof *inplace);
        check(cpu->layernorm_f64(inplace, inplace, g, b, R, C, 1e-5, 1, C) == 0 &&
              same_bits(inplace, y, R * C),
              "layer_norm_f64 in-place equals out-of-place bit for bit");
        free(inplace);
    }
    check(cpu->layernorm_f64(y, x, NULL, NULL, R, C, 1e-5, 0, 0) == 0,
          "layer_norm_f64 accepts omitted scale and bias");
    int no_gb_ok = 1;
    for (int r = 0; r < R; r++) {
        double mean = 0;
        for (int i = 0; i < C; i++) mean += x[r * C + i];
        mean /= C;
        double var = 0;
        for (int i = 0; i < C; i++) {
            double d = (double)x[r * C + i] - mean;
            var += d * d;
        }
        var /= C;
        double inv = 1.0 / sqrt(var + 1e-5);
        for (int i = 0; i < C; i++) {
            float want = (float)(((double)x[r * C + i] - mean) * inv);
            if (fabs((double)y[r * C + i] - want) > 1e-6) no_gb_ok = 0;
        }
    }
    check(no_gb_ok, "layer_norm_f64 without scale/bias is pure normalization");
    check(cpu->layernorm_f64(y, x, g, b, R, C, 1e-5, 0, C) < 0 &&
          cpu->layernorm_f64(y, x, g, b, -1, C, 1e-5, 1, C) < 0,
          "layer_norm_f64 rejects a scale with zero length and bad rows");

    // ---- exact GELU --------------------------------------------------------
    const int N = 129;
    float *gx = malloc(N * sizeof *gx);
    float *gy = malloc(N * sizeof *gy);
    float *gr = malloc(N * sizeof *gr);
    check(gx && gy && gr, "gelu fixtures allocated");
    if (gx && gy && gr) {
        for (int i = 0; i < N; i++) gx[i] = (float)(i - 64) * 0.17f;
        for (int i = 0; i < N; i++)
            gr[i] = 0.5f * gx[i] *
                    (1.0f + erff(gx[i] * 0.70710678118654752440f));
        check(cpu->gelu(gy, gx, N) == 0 && same_bits(gy, gr, N),
              "gelu is the exact erf definition bit for bit");
        for (int i = 0; i < N; i++) gy[i] = gx[i];
        check(cpu->gelu(gy, gy, N) == 0 && same_bits(gy, gr, N),
              "gelu supports in-place evaluation");
        check(cpu->gelu(NULL, gx, N) < 0 && cpu->gelu(gy, NULL, N) < 0,
              "gelu rejects missing buffers");
    }

    // ---- softmax_f32: contiguous rows, alias --------------------------------
    enum { SR = 4, SC = 13 };
    float *sx = malloc(SR * SC * sizeof *sx);
    float *sy = malloc(SR * SC * sizeof *sy);
    float *sr = malloc(SR * SC * sizeof *sr);
    check(sx && sy && sr, "softmax_f32 fixtures allocated");
    if (sx && sy && sr) {
        for (int i = 0; i < SR * SC; i++) sx[i] = val(i, 4) * 1.7f;
        for (int r = 0; r < SR; r++) {
            const float *row = sx + r * SC;
            float mx = row[0];
            for (int j = 1; j < SC; j++) if (row[j] > mx) mx = row[j];
            float sum = 0;
            for (int j = 0; j < SC; j++) {
                sr[r * SC + j] = expf(row[j] - mx);
                sum += sr[r * SC + j];
            }
            float inv = sum > 0 ? 1.0f / sum : 0.0f;
            for (int j = 0; j < SC; j++) sr[r * SC + j] *= inv;
        }
        check(cpu->softmax_f32(sy, sx, SR, SC) == 0 &&
              same_bits(sy, sr, SR * SC),
              "softmax_f32 matches the reference rows bit for bit");
        float *sp = malloc(SR * SC * sizeof *sp);
        if (sp) {
            memcpy(sp, sx, SR * SC * sizeof *sp);
            check(cpu->softmax_f32(sp, sp, SR, SC) == 0 &&
                  same_bits(sp, sy, SR * SC),
                  "softmax_f32 in-place equals out-of-place bit for bit");
            free(sp);
        }
        int sums_ok = 1;
        for (int r = 0; r < SR; r++) {
            double sum = 0;
            for (int j = 0; j < SC; j++) sum += sy[r * SC + j];
            if (fabs(sum - 1.0) > 1e-5) sums_ok = 0;
        }
        check(sums_ok, "softmax_f32 rows sum to one");
        check(cpu->softmax_f32(sy, sx, SR, 0) < 0 &&
              cpu->softmax_f32(NULL, sx, SR, SC) < 0,
              "softmax_f32 rejects empty columns and missing output");
    }

    // ---- softmax_f64: middle axis, log flavour, alias -----------------------
    // Logical shape [outer=2, dim=3, inner=2].
    enum { SO = 2, SD = 3, SI = 2, SN = SO * SD * SI };
    float *lx = malloc(SN * sizeof *lx);
    float *ly = malloc(SN * sizeof *ly);
    float *lr = malloc(SN * sizeof *lr);
    check(lx && ly && lr, "softmax_f64 fixtures allocated");
    if (lx && ly && lr) {
        for (int i = 0; i < SN; i++) lx[i] = val(i, 5) * 0.9f;
        for (int o = 0; o < SO; o++)
            for (int j = 0; j < SI; j++) {
                int base = o * SD * SI + j;
                float mx = -INFINITY;
                for (int i = 0; i < SD; i++)
                    if (lx[base + i * SI] > mx) mx = lx[base + i * SI];
                double sum = 0;
                for (int i = 0; i < SD; i++)
                    sum += exp((double)lx[base + i * SI] - mx);
                for (int i = 0; i < SD; i++) {
                    float e = (float)exp((double)lx[base + i * SI] - mx);
                    lr[base + i * SI] = (float)(e / sum);
                }
            }
        check(cpu->softmax_f64(ly, lx, SO, SD, SI, 0) == 0 &&
              same_bits(ly, lr, SN),
              "softmax_f64 normalizes a non-trailing axis bit for bit");
        for (int o = 0; o < SO; o++)
            for (int j = 0; j < SI; j++) {
                int base = o * SD * SI + j;
                float mx = -INFINITY;
                for (int i = 0; i < SD; i++)
                    if (lx[base + i * SI] > mx) mx = lx[base + i * SI];
                double sum = 0;
                for (int i = 0; i < SD; i++)
                    sum += exp((double)lx[base + i * SI] - mx);
                for (int i = 0; i < SD; i++)
                    lr[base + i * SI] =
                        (float)((double)lx[base + i * SI] - mx - log(sum));
            }
        check(cpu->softmax_f64(ly, lx, SO, SD, SI, 1) == 0 &&
              same_bits(ly, lr, SN),
              "log softmax uses the same axis and stable shift bit for bit");
        float *lp = malloc(SN * sizeof *lp);
        if (lp) {
            memcpy(lp, lx, SN * sizeof *lp);
            check(cpu->softmax_f64(lp, lp, SO, SD, SI, 1) == 0 &&
                  same_bits(lp, ly, SN),
                  "softmax_f64 in-place equals out-of-place bit for bit");
            free(lp);
        }
        check(cpu->softmax_f64(ly, lx, SO, 0, SI, 0) == 0 &&
              cpu->softmax_f64(NULL, lx, SO, SD, SI, 0) < 0,
              "softmax_f64 handles an empty axis and rejects missing output");
    }

    // ---- add ---------------------------------------------------------------
    float a[5] = { 1, -2, 0.25f, 7, -0.5f };
    float b2[5] = { 3, 4, -0.75f, 0.125f, 2 };
    float o[5], want[5];
    for (int i = 0; i < 5; i++) want[i] = a[i] + b2[i];
    check(cpu->add(o, a, b2, 5) == 0 && same_bits(o, want, 5),
          "add writes elementwise sums bit for bit");
    check(cpu->add(a, a, b2, 5) == 0 && same_bits(a, want, 5),
          "add supports in-place accumulation");
    check(cpu->add(NULL, b2, b2, 5) < 0, "add rejects missing output");

    // ---- matmul: both layouts and bias, wrapper == shared GEMM ------------
    enum { MM = 5, MK = 7, MN = 3 };
    float *ma = malloc((size_t)MM * MK * sizeof *ma);
    float *mb_nn = malloc((size_t)MK * MN * sizeof *mb_nn);
    float *mb_nt = malloc((size_t)MN * MK * sizeof *mb_nt);
    float *mo_nn = malloc((size_t)MM * MN * sizeof *mo_nn);
    float *mo_nt = malloc((size_t)MN * MM * sizeof *mo_nt);
    float *mw_nn = malloc((size_t)MM * MN * sizeof *mw_nn);
    float *mw_nt = malloc((size_t)MN * MM * sizeof *mw_nt);
    float *mbias = malloc(MM * sizeof *mbias);
    float *mbias_nt = malloc(MM * sizeof *mbias_nt);
    check(ma && mb_nn && mb_nt && mo_nn && mo_nt && mw_nn && mw_nt &&
          mbias && mbias_nt, "matmul fixtures allocated");
    if (ma && mb_nn && mb_nt && mo_nn && mo_nt && mw_nn && mw_nt &&
        mbias && mbias_nt) {
        for (int i = 0; i < MM * MK; i++) ma[i] = val(i, 6);
        for (int i = 0; i < MK * MN; i++) mb_nn[i] = val(i, 7);
        // nt stores B as [N, K] rows; reuse the same numeric matrix by
        // transposing the nn fixture.
        for (int k = 0; k < MK; k++)
            for (int n = 0; n < MN; n++)
                mb_nt[n * MK + k] = mb_nn[k * MN + n];
        for (int m = 0; m < MM; m++) {
            mbias[m] = (float)m * 0.125f;
            mbias_nt[m] = -(float)m * 0.25f;
        }
        for (int i = 0; i < MM * MN; i++) mo_nn[i] = -99.0f;
        check(cpu->matmul_nn(ma, MM, MK, mb_nn, MN, mo_nn, mbias) == 0,
              "matmul_nn accepts a rectangular product with bias");
        gemm_f32_nn(ma, MM, MK, mb_nn, MN, mw_nn, mbias);
        check(same_bits(mo_nn, mw_nn, MM * MN),
              "matmul_nn delegates to the shared GEMM bit for bit");
        int nn_bias_ok = 1;
        for (int m = 0; m < MM; m++) {
            double sum = 0;
            for (int k = 0; k < MK; k++)
                sum += (double)ma[m * MK + k] * mb_nn[k * MN + 0];
            if (fabs((double)mo_nn[m * MN] -
                     (sum + (double)mbias[m])) > 1e-4) nn_bias_ok = 0;
        }
        check(nn_bias_ok, "matmul_nn adds bias by output row");
        for (int i = 0; i < MN * MM; i++) mo_nt[i] = -99.0f;
        check(cpu->matmul_nt(ma, MM, MK, mb_nt, MN, mo_nt, mbias_nt) == 0,
              "matmul_nt computes the transposed layout");
        gemm_f32_nt(ma, MM, MK, mb_nt, MN, mw_nt, mbias_nt);
        check(same_bits(mo_nt, mw_nt, MN * MM),
              "matmul_nt delegates to the shared GEMM bit for bit");
        int nt_bias_ok = 1;
        for (int m = 0; m < MM; m++) {
            double sum = 0;
            for (int k = 0; k < MK; k++)
                sum += (double)ma[m * MK + k] * mb_nt[0 * MK + k];
            if (fabs((double)mo_nt[0 * MM + m] -
                     (sum + (double)mbias_nt[m])) > 1e-4) nt_bias_ok = 0;
        }
        check(nt_bias_ok, "matmul_nt indexes bias by weight row, not batch");
        check(cpu->matmul_nn(ma, 0, MK, mb_nn, MN, mo_nn, NULL) == 0 &&
              cpu->matmul_nt(ma, MM, MK, mb_nt, 0, mo_nt, NULL) == 0,
              "matmul treats zero output extents as a no-op");
        check(cpu->matmul_nn(NULL, MM, MK, mb_nn, MN, mo_nn, NULL) < 0 &&
              cpu->matmul_nn(ma, MM, -1, mb_nn, MN, mo_nn, NULL) < 0 &&
              cpu->matmul_nt(ma, MM, MK, mb_nt, MN, NULL, NULL) < 0 &&
              cpu->matmul_nt(ma, MM, MK, mb_nt, MN, mo_nt, NULL) == 0,
              "matmul rejects bad pointers/negative extents, bias optional");
    }

    free(x); free(y); free(ref); free(g); free(b);
    free(gx); free(gy); free(gr);
    free(sx); free(sy); free(sr);
    free(lx); free(ly); free(lr);
    free(ma); free(mb_nn); free(mb_nt); free(mo_nn); free(mo_nt);
    free(mw_nn); free(mw_nt); free(mbias); free(mbias_nt);
    printf(fails ? "test_backend_ops: %d failure(s)\n"
                 : "test_backend_ops: all checks passed\n", fails);
    return fails ? 1 : 0;
}
