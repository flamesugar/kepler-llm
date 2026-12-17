// vision_gemma4_gpu.c — Gemma 4 vision tower ("gemma4v") on the GPU.
//
// Mirrors the CPU reference in vision_gemma4.c: patch embedding and learned
// x/y positions, 16 RMSNorm ViT layers with clipped projections, per-head
// Q/K RMSNorm and weightless V RMSNorm, 2D NEOX RoPE, full bidirectional
// attention, tanh GEGLU FFN with post-norms, then 3x3 average pooling,
// weightless RMSNorm and the clipped multimodal input projection.
//
// Path selected by vision_gemma4_encode() (KEPLER_VISION_GPU, or the patch
// count heuristic when unset). The patch features are assembled on the host
// from the preprocessed planar pixels, the same way the Qwen tower does;
// everything from the patch GEMM onward runs on the card. Weights are
// uploaded raw (GGUF [out, in]) and freed after each layer: the mm_f32_nt
// kernel reads B as [N, K] rows, so no transpose or staging buffer is needed.
// If anything on the device fails, the function returns 1 and the caller
// stays on the CPU path; a partially-GPU result is never returned.
#include "vision_internal.h"
#include "onnx_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double g4_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int g4_upf(unsigned long long *dst, const float *src, size_t n) {
    size_t bytes = n * sizeof(float);
    if (og_dev_alloc(bytes, dst)) return -1;
    if (og_upload(*dst, src, bytes)) {
        og_dev_free(*dst, bytes);
        *dst = 0;
        return -1;
    }
    return 0;
}

#define G4_TRY(x) do { if (x) { ok = 0; goto done; } } while (0)

#define G4_NW 13

int vision_gemma4_encode_gpu(const struct VisionEngine *v, const float *pix,
                             int tw, int th, float **out, int *n_tokens) {
    const VisionGemma4 *g4 = v ? v->g4 : NULL;
    if (!g4 || !pix || !out) return 1;
    const int C = v->C, F = v->F, L = v->L, H = v->H, D = v->D;
    const int P = v->patch, M = v->merge, proj = v->proj;
    if (tw <= 0 || th <= 0 || tw % P || th % P) return 1;
    const int Wp = tw / P, Hp = th / P;
    if (Wp <= 0 || Hp <= 0 || Wp % M || Hp % M) return 1;
    if (Wp > g4->pos_n || Hp > g4->pos_n || M <= 0) return 1;

    const int n = Wp * Hp;
    const int out_x = Wp / M, out_y = Hp / M;
    const int nt = out_x * out_y;
    const int Kp = 3 * P * P;
    const int half = D / 4;
    const int rot = D / 2;
    const int n_pad = (n + 3) & ~3;
    const int qblk = n < 64 ? n : 64;

    // mm_f32_nt/nn use 16-byte vector row loads: every row stride and both
    // head dimensions must be multiples of four.
    if (D < 8 || (D & 3) || (C & 3) || (F & 3) || (Kp & 3) || (proj & 3) ||
        M != 3)
        return 1;
    if (og_init()) return 1;

    const size_t nc = (size_t)n * (size_t)C;
    const size_t nf = (size_t)n * (size_t)F;
    const size_t nfp = (size_t)n * (size_t)Kp;
    const size_t npairs = (size_t)n * (size_t)H * (size_t)rot;

    float *pf = NULL, *cosx = NULL, *sinx = NULL, *cosy = NULL, *siny = NULL;
    float *res = NULL;
    unsigned long long dx = 0, dnorm = 0, dtmp = 0;
    unsigned long long dq = 0, dk = 0, dv = 0, datt = 0, dproj = 0;
    unsigned long long dff = 0, dup = 0, dscore = 0, dres = 0;
    unsigned long long dpf = 0, dpatw = 0, dposx = 0, dposy = 0;
    unsigned long long dcosx = 0, dsinx = 0, dcosy = 0, dsiny = 0;
    unsigned long long wmm = 0;
    size_t wmm_b = 0;
    unsigned long long wp[G4_NW];
    size_t wb[G4_NW];
    int nw = 0;
    int ok = 1;
    double t0 = g4_now(), tup = 0.0;

    memset(wp, 0, sizeof wp);
    memset(wb, 0, sizeof wb);
    if (!nc || !nf || !nfp || !npairs) return 1;

    // Assemble the raster-order patch features on the host: [token][c][ky][kx],
    // normalized pixels mapped from [0,1] to [-1,1] exactly like the CPU path.
    pf = malloc(nfp * sizeof *pf);
    cosx = malloc((size_t)Wp * (size_t)half * sizeof *cosx);
    sinx = malloc((size_t)Wp * (size_t)half * sizeof *sinx);
    cosy = malloc((size_t)Hp * (size_t)half * sizeof *cosy);
    siny = malloc((size_t)Hp * (size_t)half * sizeof *siny);
    if (!pf || !cosx || !sinx || !cosy || !siny) goto done;
    {
        const size_t pp = (size_t)P * (size_t)P;
        for (int i = 0; i < n; i++) {
            const int py = i / Wp, px = i % Wp;
            float *dst = pf + (size_t)i * (size_t)Kp;
            for (int c = 0; c < 3; c++) {
                const float *plane = pix + (size_t)c * (size_t)tw * (size_t)th;
                float *d = dst + (size_t)c * pp;
                for (int ky = 0; ky < P; ky++) {
                    const float *row = plane + (size_t)(py * P + ky) * (size_t)tw +
                                       (size_t)(px * P);
                    for (int kx = 0; kx < P; kx++)
                        d[(size_t)ky * (size_t)P + (size_t)kx] = 2.0f * row[kx] - 1.0f;
                }
            }
        }
        for (int i = 0; i < half; i++) {
            const float freq = powf(100.0f, -2.0f * (float)i / (float)(D / 2));
            for (int px = 0; px < Wp; px++) {
                float ang = (float)px * freq;
                cosx[(size_t)px * (size_t)half + (size_t)i] = cosf(ang);
                sinx[(size_t)px * (size_t)half + (size_t)i] = sinf(ang);
            }
            for (int py = 0; py < Hp; py++) {
                float ang = (float)py * freq;
                cosy[(size_t)py * (size_t)half + (size_t)i] = cosf(ang);
                siny[(size_t)py * (size_t)half + (size_t)i] = sinf(ang);
            }
        }
    }

    G4_TRY(og_dev_alloc(nc * sizeof(float), &dx) ||
           og_dev_alloc(nc * sizeof(float), &dnorm) ||
           og_dev_alloc(nc * sizeof(float), &dtmp) ||
           og_dev_alloc(nc * sizeof(float), &dq) ||
           og_dev_alloc(nc * sizeof(float), &dk) ||
           og_dev_alloc(nc * sizeof(float), &dv) ||
           og_dev_alloc(nc * sizeof(float), &datt) ||
           og_dev_alloc(nc * sizeof(float), &dproj) ||
           og_dev_alloc(nf * sizeof(float), &dff) ||
           og_dev_alloc(nf * sizeof(float), &dup) ||
           og_dev_alloc((size_t)qblk * (size_t)n_pad * sizeof(float), &dscore) ||
           og_dev_alloc((size_t)nt * (size_t)proj * sizeof(float), &dres) ||
           og_dev_alloc(nfp * sizeof(float), &dpf) ||
           og_dev_alloc((size_t)C * (size_t)Kp * sizeof(float), &dpatw) ||
           og_dev_alloc((size_t)Wp * (size_t)C * sizeof(float), &dposx) ||
           og_dev_alloc((size_t)Hp * (size_t)C * sizeof(float), &dposy) ||
           og_dev_alloc((size_t)Wp * (size_t)half * sizeof(float), &dcosx) ||
           og_dev_alloc((size_t)Wp * (size_t)half * sizeof(float), &dsinx) ||
           og_dev_alloc((size_t)Hp * (size_t)half * sizeof(float), &dcosy) ||
           og_dev_alloc((size_t)Hp * (size_t)half * sizeof(float), &dsiny));

    // Patch embedding + learned x/y position tables.
    {
        double tu = g4_now();
        G4_TRY(og_upload(dpf, pf, nfp * sizeof(float)) ||
               g4_upf(&dpatw, g4->patch_w, (size_t)C * (size_t)Kp));
        tup += g4_now() - tu;
        G4_TRY(og_mm_f32_nt(dx, dpf, dpatw, n, Kp, C, Kp, Kp, C));
        og_dev_free(dpf, nfp * sizeof(float)); dpf = 0;
        og_dev_free(dpatw, (size_t)C * (size_t)Kp * sizeof(float)); dpatw = 0;
        tu = g4_now();
        G4_TRY(og_upload(dposx, g4->pos_x, (size_t)Wp * (size_t)C * sizeof(float)) ||
               og_upload(dposy, g4->pos_y, (size_t)Hp * (size_t)C * sizeof(float)) ||
               og_upload(dcosx, cosx, (size_t)Wp * (size_t)half * sizeof(float)) ||
               og_upload(dsinx, sinx, (size_t)Wp * (size_t)half * sizeof(float)) ||
               og_upload(dcosy, cosy, (size_t)Hp * (size_t)half * sizeof(float)) ||
               og_upload(dsiny, siny, (size_t)Hp * (size_t)half * sizeof(float)));
        tup += g4_now() - tu;
        G4_TRY(og_g4_pos_add(dx, dposx, dposy, (int)nc, C, Wp));
        og_dev_free(dposx, (size_t)Wp * (size_t)C * sizeof(float)); dposx = 0;
        og_dev_free(dposy, (size_t)Hp * (size_t)C * sizeof(float)); dposy = 0;
    }

    for (int il = 0; il < L; il++) {
        const G4Layer *l = &g4->layers[il];
        nw = 0;
#define G4_UP(src, n_elems) do { \
        if (g4_upf(&wp[nw], (src), (size_t)(n_elems))) { ok = 0; goto done; } \
        wb[nw] = (size_t)(n_elems) * sizeof(float); nw++; \
    } while (0)
        double tu = g4_now();
        G4_UP(l->ln1_w, C);
        G4_UP(l->q_w, (size_t)C * C);
        G4_UP(l->k_w, (size_t)C * C);
        G4_UP(l->v_w, (size_t)C * C);
        G4_UP(l->out_w, (size_t)C * C);
        G4_UP(l->q_norm, D);
        G4_UP(l->k_norm, D);
        G4_UP(l->attn_post_norm, C);
        G4_UP(l->ln2_w, C);
        G4_UP(l->gate_w, (size_t)F * C);
        G4_UP(l->up_w, (size_t)F * C);
        G4_UP(l->down_w, (size_t)C * F);
        G4_UP(l->ffn_post_norm, C);
        tup += g4_now() - tu;
#undef G4_UP

        const unsigned long long wln1 = wp[0], wq = wp[1], wk = wp[2],
            wv = wp[3], wout = wp[4], wqn = wp[5], wkn = wp[6],
            wapn = wp[7], wln2 = wp[8], wgate = wp[9], wup = wp[10],
            wdown = wp[11], wfpn = wp[12];

        // Attention branch: LN1, clipped q/k/v, per-head norms, 2D RoPE.
        G4_TRY(og_g4_rmsnorm(dnorm, dx, wln1, n, C, v->eps, 1));
        G4_TRY(og_g4_clamp(dtmp, dnorm, (int)nc, l->q_cl.in_min, l->q_cl.in_max) ||
               og_mm_f32_nt(dq, dtmp, wq, n, C, C, C, C, C) ||
               og_g4_clamp(dq, dq, (int)nc, l->q_cl.out_min, l->q_cl.out_max));
        G4_TRY(og_g4_clamp(dtmp, dnorm, (int)nc, l->k_cl.in_min, l->k_cl.in_max) ||
               og_mm_f32_nt(dk, dtmp, wk, n, C, C, C, C, C) ||
               og_g4_clamp(dk, dk, (int)nc, l->k_cl.out_min, l->k_cl.out_max));
        G4_TRY(og_g4_clamp(dtmp, dnorm, (int)nc, l->v_cl.in_min, l->v_cl.in_max) ||
               og_mm_f32_nt(dv, dtmp, wv, n, C, C, C, C, C) ||
               og_g4_clamp(dv, dv, (int)nc, l->v_cl.out_min, l->v_cl.out_max));
        G4_TRY(og_g4_rmsnorm(dq, dq, wqn, n * H, D, v->eps, 1) ||
               og_g4_rmsnorm(dk, dk, wkn, n * H, D, v->eps, 1) ||
               og_g4_rmsnorm(dv, dv, 0, n * H, D, v->eps, 0));
        G4_TRY(og_g4_rope2d(dq, dcosx, dsinx, dcosy, dsiny, Wp, H, D,
                            (int)npairs) ||
               og_g4_rope2d(dk, dcosx, dsinx, dcosy, dsiny, Wp, H, D,
                            (int)npairs));

        // Full bidirectional attention per head, scale 1.0. Query blocks keep
        // the score scratch bounded; its row stride is padded to a multiple of
        // four for the GEMM kernels and g4_softmax ignores the padding.
        for (int h = 0; h < H; h++) {
            const unsigned long long kbase = dk + (unsigned long long)h * D * 4;
            const unsigned long long vbase = dv + (unsigned long long)h * D * 4;
            for (int q0 = 0; q0 < n; q0 += qblk) {
                const int qb = n - q0 < qblk ? n - q0 : qblk;
                const unsigned long long qbase =
                    dq + ((unsigned long long)q0 * C + (unsigned long long)h * D) * 4;
                const unsigned long long obase =
                    datt + ((unsigned long long)q0 * C + (unsigned long long)h * D) * 4;
                G4_TRY(og_mm_f32_nt(dscore, qbase, kbase, qb, D, n, C, C, n_pad) ||
                       og_g4_softmax(dscore, qb, n, n_pad) ||
                       og_mm_f32_nn(obase, dscore, vbase, qb, n, D, n_pad, C, C));
            }
        }

        // Clipped output projection + weighted post-norm + residual.
        G4_TRY(og_g4_clamp(dtmp, datt, (int)nc, l->out_cl.in_min, l->out_cl.in_max) ||
               og_mm_f32_nt(dproj, dtmp, wout, n, C, C, C, C, C) ||
               og_g4_clamp(dproj, dproj, (int)nc, l->out_cl.out_min, l->out_cl.out_max) ||
               og_g4_rmsnorm(dproj, dproj, wapn, n, C, v->eps, 1) ||
               og_vision_add(dx, dx, dproj, (int)nc));

        // GEGLU FFN: LN2, clipped gate/up, tanh GEGLU, clipped down, post-norm.
        G4_TRY(og_g4_rmsnorm(dnorm, dx, wln2, n, C, v->eps, 1) ||
               og_g4_clamp(dtmp, dnorm, (int)nc, l->gate_cl.in_min, l->gate_cl.in_max) ||
               og_mm_f32_nt(dff, dtmp, wgate, n, C, F, C, C, F) ||
               og_g4_clamp(dff, dff, (int)nf, l->gate_cl.out_min, l->gate_cl.out_max) ||
               og_g4_clamp(dtmp, dnorm, (int)nc, l->up_cl.in_min, l->up_cl.in_max) ||
               og_mm_f32_nt(dup, dtmp, wup, n, C, F, C, C, F) ||
               og_g4_clamp(dup, dup, (int)nf, l->up_cl.out_min, l->up_cl.out_max) ||
               og_g4_geglu(dff, dff, dup, (int)nf) ||
               og_g4_clamp(dff, dff, (int)nf, l->down_cl.in_min, l->down_cl.in_max) ||
               og_mm_f32_nt(dproj, dff, wdown, n, F, C, F, F, C) ||
               og_g4_clamp(dproj, dproj, (int)nc, l->down_cl.out_min, l->down_cl.out_max) ||
               og_g4_rmsnorm(dproj, dproj, wfpn, n, C, v->eps, 1) ||
               og_vision_add(dx, dx, dproj, (int)nc));

        for (int i = 0; i < nw; i++) { og_dev_free(wp[i], wb[i]); wp[i] = 0; }
        nw = 0;
    }

    og_dev_free(dcosx, (size_t)Wp * (size_t)half * sizeof(float)); dcosx = 0;
    og_dev_free(dsinx, (size_t)Wp * (size_t)half * sizeof(float)); dsinx = 0;
    og_dev_free(dcosy, (size_t)Hp * (size_t)half * sizeof(float)); dcosy = 0;
    og_dev_free(dsiny, (size_t)Hp * (size_t)half * sizeof(float)); dsiny = 0;

    // 3x3 average pooling in raster order, sqrt(C) scale, weightless RMSNorm.
    {
        const float pool_scale = sqrtf((float)C) / (float)(M * M);
        G4_TRY(og_g4_pool(dtmp, dx, nt * C, C, Wp, out_x, M, pool_scale) ||
               og_g4_rmsnorm(dtmp, dtmp, 0, nt, C, v->eps, 0));
    }

    // Clipped multimodal input projection to text-embedding width.
    {
        double tu = g4_now();
        G4_TRY(g4_upf(&wmm, g4->mm_w, (size_t)proj * (size_t)C));
        wmm_b = (size_t)proj * (size_t)C * sizeof(float);
        tup += g4_now() - tu;
        G4_TRY(og_g4_clamp(dtmp, dtmp, nt * C, g4->mm_cl.in_min, g4->mm_cl.in_max) ||
               og_mm_f32_nt(dres, dtmp, wmm, nt, C, proj, C, C, proj) ||
               og_g4_clamp(dres, dres, nt * proj, g4->mm_cl.out_min, g4->mm_cl.out_max));
        og_dev_free(wmm, wmm_b); wmm = 0; wmm_b = 0;
    }

    og_sync();
    res = malloc((size_t)nt * (size_t)proj * sizeof *res);
    if (!res) { ok = 0; goto done; }
    G4_TRY(og_download(res, dres, (size_t)nt * (size_t)proj * sizeof *res));

    if (getenv("KEPLER_VISION_PROF"))
        fprintf(stderr, "[vision-g4-gpu] n=%d nt=%d weights %.2fs all %.2fs\n",
                n, nt, tup, g4_now() - t0);

done:
    free(pf); free(cosx); free(sinx); free(cosy); free(siny);
    og_dev_free(dx, nc * sizeof(float));
    og_dev_free(dnorm, nc * sizeof(float));
    og_dev_free(dtmp, nc * sizeof(float));
    og_dev_free(dq, nc * sizeof(float));
    og_dev_free(dk, nc * sizeof(float));
    og_dev_free(dv, nc * sizeof(float));
    og_dev_free(datt, nc * sizeof(float));
    og_dev_free(dproj, nc * sizeof(float));
    og_dev_free(dff, nf * sizeof(float));
    og_dev_free(dup, nf * sizeof(float));
    og_dev_free(dscore, (size_t)qblk * (size_t)n_pad * sizeof(float));
    og_dev_free(dres, (size_t)nt * (size_t)proj * sizeof(float));
    og_dev_free(dpf, nfp * sizeof(float));
    og_dev_free(dpatw, (size_t)C * (size_t)Kp * sizeof(float));
    og_dev_free(dposx, (size_t)Wp * (size_t)C * sizeof(float));
    og_dev_free(dposy, (size_t)Hp * (size_t)C * sizeof(float));
    og_dev_free(dcosx, (size_t)Wp * (size_t)half * sizeof(float));
    og_dev_free(dsinx, (size_t)Wp * (size_t)half * sizeof(float));
    og_dev_free(dcosy, (size_t)Hp * (size_t)half * sizeof(float));
    og_dev_free(dsiny, (size_t)Hp * (size_t)half * sizeof(float));
    for (int i = 0; i < nw; i++) if (wp[i]) og_dev_free(wp[i], wb[i]);
    if (wmm) og_dev_free(wmm, wmm_b);
    // One-shot burst of large scratch: return it to the driver rather than
    // holding ~tens of MB in the ONNX executor's pool for the whole session.
    og_pool_trim();
    if (getenv("KEPLER_VISION_PROF"))
        fprintf(stderr, "[vision-g4-gpu] vram after free %.1f MB\n",
                og_dev_bytes() / 1048576.0);
    if (!ok) {
        free(res);
        return 1;
    }
    *out = res;
    if (n_tokens) *n_tokens = nt;
    return 0;
}
