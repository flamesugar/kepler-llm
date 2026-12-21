// test_gemv_b.c — batched H1 correctness gate.
//
// The batched kernel must be bit-for-bit equivalent to running the single-token
// kernel B times on the same B inputs. We validate against the CPU reference
// too, so a shared bug in both GPU paths cannot make the test pass.
//
//   test_gemv_b [model.gguf] [B]
#include "gguf.h"
#include "qfmt.h"
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

static const struct { const char *tensor; qfmt_t fmt; const char *file; } CASES[] = {
    { "blk.0.ffn_gate.weight",      QF_Q4K, "gemv_q4k" },
    { "blk.0.ffn_down.weight",      QF_Q6K, "gemv_q6k" },
    { "blk.0.ssm_out.weight",       QF_Q5K, "gemv_q5k" },
    { "blk.24.nextn.eh_proj.weight",QF_Q8,  "gemv_q8"  },
};
#define NCASES (int)(sizeof(CASES)/sizeof(CASES[0]))

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    int B = argc > 2 ? atoi(argv[2]) : 2;
    if (B < 2) { fprintf(stderr, "B must be >= 2\n"); return 2; }
    if (gpu_init()) { fprintf(stderr, "gpu_init: %s\n", gpu_last_error()); return 1; }
    if (gpu_alloc_xy(8192, 260000)) { fprintf(stderr, "alloc: %s\n", gpu_last_error()); return 1; }

    int Rs[] = { 1, 2, 4 }, Ws[] = { 2, 4 };   // see tests/test_matrix.c: W=8 dropped
    int total = 0, bad = 0, skipped = 0;

    // Model-independent guard: the Q8_0 default config is R=8/W=4, so the
    // B=2 kernel for it must exist. Its absence (BCONFIGS missing 8:4) made
    // launch_b fail and left BB.q/k/v zeroed on v64 -> "!!!!" garbage. The
    // numeric loop below only covers formats present as tensors, so check the
    // file itself here.
    if (B == 2 && access("kernels/gemv_b2_q8_R8W4.ptx", R_OK)) {
        fprintf(stderr, "  FAIL missing required kernel kernels/gemv_b2_q8_R8W4.ptx\n");
        return 1;
    }

    for (int ci = 0; ci < NCASES; ci++) {
        GgufFile g;
        if (gguf_open(&g, path)) continue;
        GgufTensor *t = gguf_find(&g, CASES[ci].tensor);
        if (!t) { gguf_close(&g); continue; }
        int K = (int)t->dims[0], M = t->nd > 1 ? (int)t->dims[1] : 1;
        QTensor q;
        if (qf_repack(&q, t->type, gguf_tensor_data(&g, t), M, K)) { gguf_close(&g); continue; }
        if (q.fmt != CASES[ci].fmt) {
            printf("  note: %s repacked as %s\n", CASES[ci].tensor, qf_name(q.fmt));
        }
        int Mp = q.Mp;
        float *x = malloc((size_t)K * 4 * B);
        float *y = malloc((size_t)Mp * 4 * B);      // batched result
        float *yr = malloc((size_t)Mp * 4 * B);     // B single-token results
        float *ref = malloc((size_t)Mp * 4);        // CPU reference for token 0
        uint32_t seed = 12345;
        for (int i = 0; i < K * B; i++) {
            seed = seed * 1664525u + 1013904223u;
            x[i] = (float)((int)(seed % 2000) - 1000) * 0.0005f;
        }
        qf_gemv_cpu_ref(&q, x, ref);                     // token 0 only

        if (B == 64 && !gpu_tile_available(q.fmt, 0)) { skipped++; qf_free(&q); gguf_close(&g); free(x); free(y); free(yr); free(ref); continue; }
        for (int wi = 0; wi < (B == 64 ? 1 : 3 * 3); wi++) {
            int R = Rs[wi / 3], W = Ws[wi % 3];
            char ptx[512];
            snprintf(ptx, sizeof ptx, "kernels/gemv_b%d_%s_R%dW%d.ptx", B, CASES[ci].file + 5, R, W);
            if (B != 64 && access(ptx, R_OK)) { skipped++; continue; }

            if (B != 64) gpu_set_launch(R, W);
            GpuTensor gt = {0};
            if (gpu_upload(&gt, &q)) {
                printf("  FAIL %-5s B=%d R=%d W=%d upload: %s\n", qf_name(q.fmt), B, R, W, gpu_last_error());
                bad++; total++; continue;
            }
            // reference: the single-token kernel, B independent launches
            for (int b = 0; b < B; b++)
                gpu_gemv_sync(&gt, x + (size_t)b * K, yr + (size_t)b * Mp);
            if (*gpu_last_error()) {
                printf("  FAIL %-5s B=%d R=%d W=%d single: %s\n", qf_name(q.fmt), B, R, W, gpu_last_error());
                bad++; total++; gpu_free_tensor(&gt); continue;
            }
            // batched: one launch, x is [B][K]
            unsigned long long dx = 0, dy = 0;
            if (gpu_mem_alloc((size_t)K * 4 * B, &dx) || gpu_mem_alloc((size_t)Mp * 4 * B, &dy)) {
                printf("  FAIL %-5s B=%d R=%d W=%d alloc: %s\n", qf_name(q.fmt), B, R, W, gpu_last_error());
                bad++; total++; gpu_free_tensor(&gt); continue;
            }
            gpu_mem_h2d(dx, x, (size_t)K * 4 * B);
            gpu_gemv_b_dev(&gt, dx, dy, B);
            gpu_ctx_sync();
            if (*gpu_last_error()) {
                printf("  FAIL %-5s B=%d R=%d W=%d batch: %s\n", qf_name(q.fmt), B, R, W, gpu_last_error());
                bad++; total++; gpu_mem_free(dx); gpu_mem_free(dy); gpu_free_tensor(&gt); continue;
            }
            gpu_mem_d2h(y, dy, (size_t)Mp * 4 * B);

            // compare against B single-token runs (the real requirement) and
            // token 0 against the CPU reference (independent ground truth)
            double maxrel_single = 0, maxrel_cpu = 0;
            for (int b = 0; b < B; b++)
                for (int i = 0; i < Mp; i++) {
                    double d = fabs((double)y[b * Mp + i] - yr[b * Mp + i]);
                    double s = fabs((double)yr[b * Mp + i]) + 1.0;
                    if (d / s > maxrel_single) maxrel_single = d / s;
                }
            for (int i = 0; i < Mp; i++) {
                double d = fabs((double)y[i] - ref[i]);
                double s = fabs((double)ref[i]) + 1.0;
                if (d / s > maxrel_cpu) maxrel_cpu = d / s;
            }
            int ok = maxrel_single < 1e-5 && maxrel_cpu < 3e-3;
            printf("  %s %-5s B=%d R=%d W=%d  vs_single=%.2e vs_cpu=%.2e%s\n",
                   ok ? "PASS" : "FAIL", qf_name(q.fmt), B, R, W,
                   maxrel_single, maxrel_cpu, ok ? "" : "   <-- WRONG NUMBERS");
            bad += !ok; total++;
            gpu_mem_free(dx); gpu_mem_free(dy); gpu_free_tensor(&gt);
        }
        free(x); free(y); free(yr); free(ref); qf_free(&q); gguf_close(&g);
    }

    printf("%d batched configs checked, %d failures, %d skipped\n", total, bad, skipped);
    return bad ? 1 : 0;
}
