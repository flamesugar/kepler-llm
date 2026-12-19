// vision_gpu.c — Qwen3.5-VL CLIP vision tower on the GPU.
//
// Path selected by vision.c (KEPLER_VISION_GPU, or the token-count heuristic
// when unset): after the CPU patch embedding the ViT blocks and the post
// LayerNorm run on the card; the 2x2 merge and the projector stay on the CPU
// (a few GFLOP, ~1-2 s, and the projector's 64 MB weight would not fit next to
// a partially offloaded LLM).
//
// Layout: activations stay [rows, in]. GGUF stores weights as [out, in]; they
// are transposed in cache-sized tiles on the host (parallel across the CPU
// pool) and staged into one device buffer, so no GEMM reads a weight with a
// strided inner loop and the device never holds more than one matrix. That
// buffer and four activation buffers are allocated once: a 1 MPix image peaks
// at ~40 MB on the device, enough to run beside a partial LLM offload.
//
// Attention uses the shared transB/nt/nn kernels with fixed query blocks so
// the score scratch is qb * n instead of H * n * n (a 1 MPix image used to
// request a 768 MB scratch on the 2 GB card, and a 4 MPix one 12 GB, which
// made the whole encoder fall back to the CPU).
//
// Buffers are reused across the stream; kernels and async uploads are ordered
// on the same stream, so a later upload into a shared buffer cannot overtake
// an earlier kernel that reads it. If anything on the device fails, the
// function returns 1 and vision.c stays on the CPU path; it never produces a
// partially-GPU result.
#include "vision_internal.h"
#include "backend_ops.h"
#include "onnx_gpu.h"
#include "par.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double vnow(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#define TRY(x) do { if (x) { ok = 0; goto done; } } while (0)
#define VISION_GPU_QB 256

// Transpose src [rows, cols] into dst [cols, rows] in 16x16 tiles. Each task
// owns a 64-column stripe so reads are contiguous cache lines and writes are
// contiguous 64-byte runs; the local tile turns the remaining stride into a
// memcpy instead of scattered stores.
typedef struct {
    const float *src;
    float *dst;
    int rows, cols;
    int nstripe;
} TransJob;

static void transpose_worker(void *arg, int task) {
    const TransJob *j = arg;
    const int rows = j->rows, cols = j->cols;
    const int c_begin = task * 64;
    int c_end = c_begin + 64;
    if (c_end > cols) c_end = cols;
    for (int c0 = c_begin; c0 < c_end; c0 += 16) {
        int nc = c_end - c0 < 16 ? c_end - c0 : 16;
        for (int r0 = 0; r0 < rows; r0 += 16) {
            int nr = rows - r0 < 16 ? rows - r0 : 16;
            float tile[16][16];
            for (int r = 0; r < nr; r++) {
                const float *s = j->src + (size_t)(r0 + r) * cols + c0;
                for (int c = 0; c < nc; c++) tile[c][r] = s[c];
            }
            for (int c = 0; c < nc; c++)
                memcpy(j->dst + (size_t)(c0 + c) * rows + r0, &tile[c][0],
                       (size_t)nr * sizeof(float));
        }
    }
}

// Transpose and upload one [rows, cols] matrix into the staging buffer as
// [cols, rows]. The staging buffer is overwritten only in stream order.
static int upload_matrix(unsigned long long dst, const float *src, int rows,
                         int cols, float **scratch, size_t *cap,
                         double *t_trans, double *t_up) {
    size_t n = (size_t)rows * cols;
    if (n > *cap) {
        float *p = realloc(*scratch, n * sizeof(float));
        if (!p) return -1;
        *scratch = p;
        *cap = n;
    }
    double t0 = vnow();
    TransJob tj = { src, *scratch, rows, cols, (cols + 63) / 64 };
    if (tj.nstripe > 1) par_run(tj.nstripe, transpose_worker, &tj);
    else transpose_worker(&tj, 0);
    double t1 = vnow();
    int rc = og_upload(dst, *scratch, n * sizeof(float));
    double t2 = vnow();
    *t_trans += t1 - t0;
    *t_up += t2 - t1;
    return rc;
}

int vision_encode_gpu(const struct VisionEngine *v, const float *x, int n,
                      const int *rows, const int *cols,
                      float **out, int *n_tokens) {
    const int C = v->C, F = v->F, L = v->L, H = v->H, D = v->D;
    const int rot = D / 2, half = rot / 2;
    const int Wq = 3 * C;
    const int qbmax = n > 0 && n < VISION_GPU_QB ? n : VISION_GPU_QB;

    // The GEMM vector loads need 16-byte row starts.
    if (n <= 0 || n % 4 || D % 4 || D < 8 || C % 4 || v->merge != 2)
        return 1;
    if (og_init()) return 1;
    const BackendOps *bo = backend_ops_find("cuda");
    if (!bo || !bo->is_device) return 1;

    const int wmax = F > Wq ? F : Wq;
    const size_t act = (size_t)n * C;          // one [n, C] hidden buffer
    size_t big = (size_t)n * wmax;             // [n, max(3C, F)]
    const size_t qkv_floats = (size_t)n * Wq;
    if (big < qkv_floats + (size_t)qbmax * n)
        big = qkv_floats + (size_t)qbmax * n;  // room for the score block
    const size_t stage = (size_t)F * C;        // largest weight [out, in]
    const size_t vec = (size_t)2 * C + wmax;   // ln w/b + bias staging

    int ok = 1;
    unsigned long long dx = 0, dh = 0, db = 0, dv = 0, dw = 0;
    unsigned long long dcos = 0, dsin = 0;
    float *cs = NULL, *sn = NULL, *res = NULL, *tscratch = NULL;
    size_t tcap = 0;
    const double t0 = vnow();
    double t_trans = 0.0, t_up = 0.0;
    const unsigned long long vbias = 2ULL * C * 4;

    TRY(og_dev_alloc(act * 4, &dx) ||
        og_dev_alloc(act * 4, &dh) ||
        og_dev_alloc(big * 4, &db) ||
        og_dev_alloc(vec * 4, &dv) ||
        og_dev_alloc(stage * 4, &dw) ||
        og_dev_alloc((size_t)n * rot * 4, &dcos) ||
        og_dev_alloc((size_t)n * rot * 4, &dsin) ||
        og_upload(dx, x, act * 4));

    // cos/sin of the 2D rotary angles, one pair per (token, i). The frequency
    // ramp restarts at each half of the 32 pairs: sectors 0..15 rotate by the
    // patch row, the rest by its column (GGML_ROPE_TYPE_VISION).
    cs = malloc((size_t)n * rot * sizeof(float));
    sn = malloc((size_t)n * rot * sizeof(float));
    if (!cs || !sn) { ok = 0; goto done; }
    {
        float theta_scale = powf(10000.0f, -2.0f / (float)rot);
        float freq[128];
        if (rot > 128) { ok = 0; goto done; }
        for (int i = 0; i < rot; i++)
            freq[i] = powf(theta_scale, (float)(i % half));
        for (int t = 0; t < n; t++) {
            for (int i = 0; i < rot; i++) {
                float pos = (float)(i < half ? rows[t] : cols[t]);
                float a = pos * freq[i];
                cs[(size_t)t * rot + i] = cosf(a);
                sn[(size_t)t * rot + i] = sinf(a);
            }
        }
    }
    TRY(og_upload(dcos, cs, (size_t)n * rot * 4) ||
        og_upload(dsin, sn, (size_t)n * rot * 4));
    free(cs); cs = NULL;
    free(sn); sn = NULL;

    for (int il = 0; il < L; il++) {
        const VL *l = &v->layers[il];

        // h = ln1(x); qkv = h * Wqkv^T; bias + 2D RoPE fused.
        TRY(og_upload(dv, l->ln1_w, (size_t)C * 4) ||
            og_upload(dv + (unsigned long long)C * 4, l->ln1_b,
                      (size_t)C * 4) ||
            bo->layernorm_dev(dh, dx, dv, dv + (unsigned long long)C * 4,
                              n, C, v->eps, 1, 1) ||
            upload_matrix(dw, l->qkv_w, Wq, C, &tscratch, &tcap, &t_trans, &t_up) ||
            og_upload(dv + vbias, l->qkv_b, (size_t)Wq * 4) ||
            bo->matmul_batched_dev(db, dh, dw, n, C, Wq, 1, 0, 0, 0) ||
            og_vision_qkv_rope(db, dv + vbias, dcos, dsin, H, D, n * Wq,
                               1.0f / sqrtf((float)D)));

        // scores = Q K^T, softmax per row, then out = P V. The attention
        // result goes into dh (the qkv GEMM has consumed it).
        const unsigned long long dscore = db + qkv_floats * 4;
        for (int h = 0; h < H; h++) {
            unsigned long long q = db + (unsigned long long)h * D * 4;
            unsigned long long k = db + (unsigned long long)(C + h * D) * 4;
            unsigned long long vv = db + (unsigned long long)(2 * C + h * D) * 4;
            for (int q0 = 0; q0 < n; q0 += qbmax) {
                int nq = n - q0 < qbmax ? n - q0 : qbmax;
                unsigned long long qrow =
                    q + (unsigned long long)q0 * Wq * 4;
                unsigned long long orow =
                    dh + ((unsigned long long)q0 * C +
                          (unsigned long long)h * D) * 4;
                TRY(bo->matmul_nt_dev(dscore, qrow, k, nq, D, n,
                                      Wq, Wq, n));
                TRY(bo->softmax_dev(0, dscore, dscore, nq, n));
                TRY(bo->matmul_nn_dev(orow, dscore, vv, nq, n, D,
                                      n, Wq, C));
            }
        }

        // out projection into db (qkv/score are done), bias, residual add.
        TRY(upload_matrix(dw, l->out_w, C, C, &tscratch, &tcap, &t_trans, &t_up) ||
            og_upload(dv + vbias, l->out_b, (size_t)C * 4) ||
            bo->matmul_batched_dev(db, dh, dw, n, C, C, 1, 0, 0, 0) ||
            og_vision_bias(db, db, dv + vbias, C, n * C) ||
            bo->add_dev(dx, dx, db, act));

        // FFN: ln2 -> up -> GELU -> down, output reuses dh.
        TRY(og_upload(dv, l->ln2_w, (size_t)C * 4) ||
            og_upload(dv + (unsigned long long)C * 4, l->ln2_b,
                      (size_t)C * 4) ||
            bo->layernorm_dev(dh, dx, dv, dv + (unsigned long long)C * 4,
                              n, C, v->eps, 1, 1) ||
            upload_matrix(dw, l->up_w, F, C, &tscratch, &tcap, &t_trans, &t_up) ||
            og_upload(dv + vbias, l->up_b, (size_t)F * 4) ||
            bo->matmul_batched_dev(db, dh, dw, n, C, F, 1, 0, 0, 0) ||
            og_vision_bias(db, db, dv + vbias, F, n * F) ||
            bo->gelu_dev(db, db, (size_t)n * F) ||
            upload_matrix(dw, l->down_w, C, F, &tscratch, &tcap, &t_trans, &t_up) ||
            og_upload(dv + vbias, l->down_b, (size_t)C * 4) ||
            bo->matmul_batched_dev(dh, db, dw, n, F, C, 1, 0, 0, 0) ||
            og_vision_bias(dh, dh, dv + vbias, C, n * C) ||
            bo->add_dev(dx, dx, dh, act));
    }

    // post LayerNorm; the merge + projector run on the CPU.
    TRY(og_upload(dv, v->post_w, (size_t)C * 4) ||
        og_upload(dv + (unsigned long long)C * 4, v->post_b,
                  (size_t)C * 4) ||
        bo->layernorm_dev(dh, dx, dv, dv + (unsigned long long)C * 4,
                          n, C, v->eps, 1, 1));
    og_sync();
    res = malloc(act * sizeof(float));
    if (!res) { ok = 0; goto done; }
    TRY(og_download(res, dh, act * 4));

done:
    free(cs);
    free(sn);
    free(tscratch);
    og_dev_free(dx, act * 4);
    og_dev_free(dh, act * 4);
    og_dev_free(db, big * 4);
    og_dev_free(dv, vec * 4);
    og_dev_free(dw, stage * 4);
    og_dev_free(dcos, (size_t)n * rot * 4);
    og_dev_free(dsin, (size_t)n * rot * 4);
    // The tower is a one-shot burst of buffers; do not hold them in the ONNX
    // pool away from the LLM for the rest of the session.
    og_pool_trim();
    if (getenv("KEPLER_VISION_PROF"))
        fprintf(stderr, "[vision-gpu] n=%d all %.2fs trans %.2f up %.2f vram %.1f MB\n",
                n, vnow() - t0, t_trans, t_up,
                og_dev_bytes() / 1048576.0);
    if (!ok) {
        free(res);
        return 1;
    }
    *out = res;
    if (n_tokens) *n_tokens = n;
    return 0;
}
