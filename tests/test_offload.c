// test_offload.c — partial GPU offload must produce the same logits as the
// CPU reference. The CPU runs the first il0 layers, hands the hidden state to
// the GPU suffix; this is exactly what rt_feed/rt_prefill do for a hybrid
// split. If the state handoff or the per-layer boundary is wrong, the top
// token flips long before the cosine moves.
#include "forward.h"
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

static int top_of(const float *v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}

static double cosine(const float *a, const float *b, int n, double *maxabs) {
    double d = 0, na = 0, nb = 0;
    *maxabs = 0;
    for (int i = 0; i < n; i++) {
        d += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
        double e = fabs((double)a[i] - b[i]);
        if (e > *maxabs) *maxabs = e;
    }
    return d / sqrt(na * nb + 1e-30);
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    if (access(path, R_OK)) { printf("  SKIP (no model at %s)\n", path); return 0; }
    if (gpu_init()) { printf("  SKIP (no GPU: %s)\n", gpu_last_error()); return 0; }

    QwModel m;
    if (qw_load(&m, path)) { fprintf(stderr, "load failed: %s\n", path); return 1; }

    const int ctx = 64, n = 16;
    const int V = m.hp.n_vocab;
    static int toks[64];
    for (int i = 0; i < n; i++) toks[i] = 1 + (i * 37) % 500;

    float *la = malloc((size_t)V * 4), *lb = malloc((size_t)V * 4);
    float *hx = malloc((size_t)m.hp.n_embd * 4);
    if (!la || !lb || !hx) return 1;

    // 1) CPU reference, all layers.
    QwState *st = qw_state_new(&m, ctx);
    if (!st) return 1;
    for (int i = 0; i < n; i++)
        qw_forward(&m, st, toks[i], i, i == n - 1 ? la : NULL);

    // 2) Same tokens with the first half of the layers on the CPU and the
    //    rest resident on the GPU (the suffix writes its own KV/state).
    int il0 = argc > 2 ? atoi(argv[2]) : m.hp.n_layer / 2;
    if (il0 < 1) il0 = 1;
    if (il0 >= m.hp.n_layer) il0 = m.hp.n_layer - 1;
    QwGpu *g = qw_gpu_new_layers(&m, ctx, il0);
    if (!g) { printf("  SKIP (suffix does not fit: %s)\n", gpu_last_error()); return 0; }
    QwGpuState *gs = qw_gpu_state_new(&m, g, ctx);
    if (!gs) { printf("  SKIP (state does not fit: %s)\n", gpu_last_error()); return 0; }
    qw_state_reset(st, &m);
    for (int i = 0; i < n; i++) {
        qw_forward_cpu_part(&m, st, toks[i], i, hx, il0);
        if (i == n - 1) qw_forward_gpu_suffix(&m, g, gs, hx, i, lb);
        else            qw_forward_gpu_suffix_prefill(&m, g, gs, hx, i);
    }

    // 3) Same split, but the CPU prefix and GPU suffix run in prefill batches.
    // One QwGpu per process: reset both halves instead of uploading a second one.
    qw_state_reset(st, &m);
    qw_gpu_state_reset(gs, &m);
    float *hxb = malloc((size_t)4 * m.hp.n_embd * 4);
    int pre = n - 1;
    const char *cbe = getenv("KLLM_TEST_CB");
    int CB = cbe ? atoi(cbe) : 4;
    if (CB < 1 || CB > 4) CB = 4;
    for (int i = 0; i < pre; ) {
        int nb = pre - i < CB ? pre - i : CB;
        if (nb == 3) nb = 2;
        qw_forward_cpu_part_batch(&m, st, toks + i, nb, i, hxb, il0);
        qw_forward_gpu_suffix_prefill_batch(&m, g, gs, hxb, i, nb);
        i += nb;
    }
    // Last prompt token: same handoff, but it also produces the logits.
    qw_forward_cpu_part_batch(&m, st, toks + pre, 1, pre, hxb, il0);
    qw_forward_gpu_suffix(&m, g, gs, hxb, pre, lb);
    free(hxb);

    double md;
    double cs = cosine(la, lb, V, &md);
    int top_cpu = top_of(la, V), top_off = top_of(lb, V);
    // The split changes rounding: the prefix runs on the CPU instead of the
    // GPU, so the hidden state entering the suffix differs in the last bits.
    // Measured 0.9985 on 0.8B Q4_K_M; a state/handoff bug drops this to ~0.5,
    // so require the top token to match and cosine above 0.995.
    int ok = cs >= 0.995 && top_cpu == top_off;
    printf("  %s il0=%d/%d cos=%.8f maxdiff=%.4f top=%s\n",
           ok ? "PASS" : "FAIL", il0, m.hp.n_layer, cs, md,
           top_cpu == top_off ? "same" : "DIFF");
    return ok ? 0 : 1;
}
