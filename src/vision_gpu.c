// vision_gpu.c — Qwen3.5-VL CLIP vision tower on the GPU.
//
// Path selected by vision.c (KEPLER_VISION_GPU, or the token-count heuristic
// when unset): after the CPU patch embedding the 12 ViT blocks, the
// post-LayerNorm and the 2x2-merge projector run on the card.
// Weights are uploaded per layer and freed again, so the peak device footprint
// is one block's weights (~28 MB) plus activations and the attention scores,
// not the whole tower. Every launch goes through onnx_gpu.c: the operators
// are the shared ONNX kernels (MatMul with transB, LayerNormalization,
// Softmax) plus four small vision kernels.
//
// Layout: activations stay [rows, in]. GGUF stores weights as [out, in]; they
// are transposed once on upload into the [in, out] layout the row-coalesced
// MatMul kernel wants, so no GEMM reads a weight with a strided inner loop.
// Attention stays in the interleaved q/k/v rows: QK^T becomes a transB GEMM
// (out[M,N] = A[M,K]*B[N,K]^T) and P*V writes each head straight into the
// [n, C] output with an explicit row stride.
//
// If anything on the device fails, the function returns 1 and vision.c stays
// on the CPU path; it never produces a partially-GPU result.
#include "vision_internal.h"
#include "backend_ops.h"
#include "onnx_gpu.h"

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

// Allocate a device buffer and upload `n` floats into it.
static int upf(unsigned long long *dst, const float *src, size_t n) {
    if (og_dev_alloc(n * sizeof(float), dst)) return -1;
    return og_upload(*dst, src, n * sizeof(float));
}

// Upload a [rows, cols] matrix transposed to [cols, rows]. The tower's GEMMs
// multiply by the weight's transpose, and the ONNX MatMul kernel wants the
// right operand as [in, out] with contiguous outputs: a row-coalesced B tile
// is what makes the difference between ~8 and ~100 GFLOP/s here. The copy is
// done in 32x32 tiles so both the read and the write stay in cache.
static int upt(unsigned long long *dst, const float *src, int rows, int cols,
               float **scratch, size_t *cap) {
    size_t n = (size_t)rows * cols;
    if (n > *cap) {
        float *p = realloc(*scratch, n * sizeof(float));
        if (!p) return -1;
        *scratch = p;
        *cap = n;
    }
    float *t = *scratch;
    for (int r0 = 0; r0 < rows; r0 += 32)
        for (int c0 = 0; c0 < cols; c0 += 32) {
            int r1 = r0 + 32 < rows ? r0 + 32 : rows;
            int c1 = c0 + 32 < cols ? c0 + 32 : cols;
            for (int r = r0; r < r1; r++)
                for (int c = c0; c < c1; c++)
                    t[(size_t)c * rows + r] = src[(size_t)r * cols + c];
        }
    return upf(dst, t, n);
}

#define TRY(x) do { if (x) { ok = 0; goto done; } } while (0)

int vision_encode_gpu(const struct VisionEngine *v, const float *x, int n,
                      const int *rows, const int *cols,
                      float **out, int *n_tokens) {
    const int C = v->C, F = v->F, L = v->L, H = v->H, D = v->D;
    const int proj = v->proj, pin = v->proj_in;
    const int nt = n / 4;
    const int rot = D / 2, half = rot / 2;
    const int Wq = 3 * C;

    // The GEMM vector loads need 16-byte row starts, and attention is built
    // from q/k/v slices of the interleaved row.
    if (n <= 0 || n % 4 || D % 4 || D < 8 || C % 4 || pin % 4 || proj % 4 ||
        v->merge != 2)
        return 1;
    if (og_init()) return 1;
    const BackendOps *bo = backend_ops_find("cuda");
    if (!bo || !bo->is_device) return 1;

    int ok = 1;
    unsigned long long dx = 0, dh = 0, dqkv = 0, datt = 0, dff = 0;
    unsigned long long dscore = 0, dproj = 0, dres = 0, dcos = 0, dsin = 0;
    float *cs = NULL, *sn = NULL;
    float *res = NULL;
    float *tscratch = NULL;
    size_t tcap = 0;
    unsigned long long wp[12];
    const float *ws[12];
    size_t wn[12];
    unsigned long long wpost = 0, bpost = 0, w0 = 0, b0 = 0, w2 = 0, b2 = 0;
    double t0 = vnow(), tup = 0.0;

    memset(wp, 0, sizeof wp);
    TRY(og_dev_alloc((size_t)n * C * sizeof(float), &dx) ||
        og_dev_alloc((size_t)n * C * sizeof(float), &dh) ||
        og_dev_alloc((size_t)n * Wq * sizeof(float), &dqkv) ||
        og_dev_alloc((size_t)n * C * sizeof(float), &datt) ||
        og_dev_alloc((size_t)n * F * sizeof(float), &dff) ||
        og_dev_alloc((size_t)H * n * n * sizeof(float), &dscore) ||
        og_dev_alloc((size_t)nt * pin * sizeof(float), &dproj) ||
        og_dev_alloc((size_t)nt * proj * sizeof(float), &dres) ||
        og_dev_alloc((size_t)n * rot * sizeof(float), &dcos) ||
        og_dev_alloc((size_t)n * rot * sizeof(float), &dsin));
    TRY(og_upload(dx, x, (size_t)n * C * sizeof(float)));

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
    TRY(og_upload(dcos, cs, (size_t)n * rot * sizeof(float)) ||
        og_upload(dsin, sn, (size_t)n * rot * sizeof(float)));
    free(cs); cs = NULL;
    free(sn); sn = NULL;

    for (int il = 0; il < L; il++) {
        const VL *l = &v->layers[il];
        int nw = 0;
        // rows/cols describe a matrix that has to be transposed on upload;
        // a zero means a plain vector (biases, LayerNorm scales).
        int wr[12], wc[12];
#define W(field, r, c) do { \
        ws[nw] = l->field; wr[nw] = (r); wc[nw] = (c); \
        wn[nw] = (size_t)((r) ? (r) * (c) : (c)); wp[nw] = 0; nw++; \
    } while (0)
        W(ln1_w, 0, C); W(ln1_b, 0, C);
        W(qkv_w, Wq, C); W(qkv_b, 0, Wq);
        W(out_w, C, C); W(out_b, 0, C);
        W(ln2_w, 0, C); W(ln2_b, 0, C);
        W(up_w, F, C); W(up_b, 0, F);
        W(down_w, C, F); W(down_b, 0, C);
#undef W
        double tu = vnow();
        for (int i = 0; i < nw; i++) {
            if (wr[i]) TRY(upt(&wp[i], ws[i], wr[i], wc[i], &tscratch, &tcap));
            else TRY(upf(&wp[i], ws[i], wn[i]));
        }
        tup += vnow() - tu;

        // h = ln1(x); qkv = Wqkv h^T (attention stays interleaved)
        TRY(bo->layernorm_dev(dh, dx, wp[0], wp[1], n, C, v->eps, 1, 1) ||
            bo->matmul_batched_dev(dqkv, dh, wp[2], n, C, Wq, 1, 0, 0, 0));
        TRY(og_vision_qkv_rope(dqkv, wp[3], dcos, dsin, H, D, n * Wq,
                             1.0f / sqrtf((float)D)));

        // scores[h] = q[h] k[h]^T, softmax per row, then out[h] = P[h] v[h].
        // A head's slice is an explicit pointer; the row stride is the full
        // interleaved row, so nothing is copied out.
        for (int h = 0; h < H; h++) {
            unsigned long long q = dqkv + (unsigned long long)h * D * 4;
            unsigned long long k = dqkv + (unsigned long long)(C + h * D) * 4;
            unsigned long long o = dscore + (unsigned long long)h * n * n * 4;
            TRY(bo->matmul_nt_dev(o, q, k, n, D, n, Wq, Wq, n));
        }
        TRY(bo->softmax_dev(0, dscore, dscore, H * n, n));
        for (int h = 0; h < H; h++) {
            unsigned long long p = dscore + (unsigned long long)h * n * n * 4;
            unsigned long long vv = dqkv + (unsigned long long)(2 * C + h * D) * 4;
            TRY(bo->matmul_nn_dev(datt + (unsigned long long)h * D * 4, p, vv,
                             n, n, D, n, Wq, C));
        }

        // residual + FFN
        TRY(bo->matmul_batched_dev(dh, datt, wp[4], n, C, C, 1, 0, 0, 0) ||
            og_vision_bias(dh, dh, wp[5], C, n * C));
        TRY(bo->add_dev(dx, dx, dh, n * C) ||
            bo->layernorm_dev(dh, dx, wp[6], wp[7], n, C, v->eps, 1, 1) ||
            bo->matmul_batched_dev(dff, dh, wp[8], n, C, F, 1, 0, 0, 0) ||
            og_vision_bias(dff, dff, wp[9], F, n * F) ||
            bo->gelu_dev(dff, dff, n * F) ||
            bo->matmul_batched_dev(dqkv, dff, wp[10], n, F, C, 1, 0, 0, 0) ||
            og_vision_bias(dqkv, dqkv, wp[11], C, n * C));
        TRY(bo->add_dev(dx, dx, dqkv, n * C));

        for (int i = 0; i < nw; i++) { og_dev_free(wp[i], wn[i] * 4); wp[i] = 0; }
    }

    // post LayerNorm + 2x2 merge projector (mm.0 GELU mm.2)
    {
        double tu = vnow();
        TRY(upf(&wpost, v->post_w, C) || upf(&bpost, v->post_b, C) ||
            upt(&w0, v->mm0_w, pin, pin, &tscratch, &tcap) ||
            upf(&b0, v->mm0_b, pin) ||
            upt(&w2, v->mm2_w, proj, pin, &tscratch, &tcap) ||
            upf(&b2, v->mm2_b, proj));
        tup += vnow() - tu;
        TRY(bo->layernorm_dev(dh, dx, wpost, bpost, n, C, v->eps, 1, 1) ||
            bo->matmul_batched_dev(dproj, dh, w0, nt, pin, pin, 1, 0, 0, 0) ||
            og_vision_bias(dproj, dproj, b0, pin, nt * pin) ||
            bo->gelu_dev(dproj, dproj, nt * pin) ||
            bo->matmul_batched_dev(dres, dproj, w2, nt, pin, proj, 1, 0, 0, 0) ||
            og_vision_bias(dres, dres, b2, proj, nt * proj));
        og_dev_free(wpost, (size_t)C * 4); wpost = 0;
        og_dev_free(bpost, (size_t)C * 4); bpost = 0;
        og_dev_free(w0, (size_t)pin * pin * 4); w0 = 0;
        og_dev_free(b0, (size_t)pin * 4); b0 = 0;
        og_dev_free(w2, (size_t)proj * pin * 4); w2 = 0;
        og_dev_free(b2, (size_t)proj * 4); b2 = 0;
    }

    og_sync();
    res = malloc((size_t)nt * proj * sizeof(float));
    if (!res) { ok = 0; goto done; }
    TRY(og_download(res, dres, (size_t)nt * proj * sizeof(float)));

    if (getenv("KEPLER_VISION_PROF"))
        fprintf(stderr, "[vision-gpu] n=%d weights %.2fs all %.2fs\n",
                n, tup, vnow() - t0);

done:
    free(cs);
    free(sn);
    free(tscratch);
    og_dev_free(dx, (size_t)n * C * 4);
    og_dev_free(dh, (size_t)n * C * 4);
    og_dev_free(dqkv, (size_t)n * Wq * 4);
    og_dev_free(datt, (size_t)n * C * 4);
    og_dev_free(dff, (size_t)n * F * 4);
    og_dev_free(dscore, (size_t)H * n * n * 4);
    og_dev_free(dproj, (size_t)nt * pin * 4);
    og_dev_free(dres, (size_t)nt * proj * 4);
    og_dev_free(dcos, (size_t)n * rot * 4);
    og_dev_free(dsin, (size_t)n * rot * 4);
    // Weights of a layer that failed part-way, and the projector's.
    for (int i = 0; i < 12; i++) if (wp[i]) og_dev_free(wp[i], wn[i] * 4);
    og_dev_free(wpost, (size_t)C * 4);
    og_dev_free(bpost, (size_t)C * 4);
    og_dev_free(w0, (size_t)pin * pin * 4);
    og_dev_free(b0, (size_t)pin * 4);
    og_dev_free(w2, (size_t)proj * pin * 4);
    og_dev_free(b2, (size_t)proj * 4);
    // The tower is a one-shot burst of large scratch buffers; leaving them in
    // the ONNX pool would hold ~60 MB away from the LLM for the whole session.
    og_pool_trim();
    if (getenv("KEPLER_VISION_PROF"))
        fprintf(stderr, "[vision-gpu] vram after free %.1f MB\n",
                og_dev_bytes() / 1048576.0);
    if (!ok) {
        free(res);
        return 1;
    }
    *out = res;
    if (n_tokens) *n_tokens = nt;
    return 0;
}
