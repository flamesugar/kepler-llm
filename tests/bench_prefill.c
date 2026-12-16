// bench_prefill — long-context prefill regression gate.
//
// The split-K vs tiled attention choice once depended on kv_nchunk, which
// grows with max_t: at ctx 16384 an ordinary 64-row chunk silently fell back
// to the per-token split path and prefill dropped from ~90 to ~52 tok/s.
// Short-context benchmarks cannot see that, so this gate runs one realistic
// prompt against a large cache and fails if prefill is far below its floor.
//
//   KLLM_TEST_CTX=16384 ./tests/bench_prefill [model.gguf] [n]
//
// KLLM_PREFILL_MIN (tok/s) overrides the 60 tok/s default floor; the floor is
// set with headroom so slower cards still pass while the regression does not.
#include "gpu.h"
#include "gpu_model.h"
#include "model.h"
#include "forward.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define MAXTOK 32768

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    int n = argc > 2 ? atoi(argv[2]) : 1509;
    const char *ctxenv = getenv("KLLM_TEST_CTX");
    const int ctx = ctxenv ? atoi(ctxenv) : 16384;
    double floor_tps = 60.0;
    const char *fenv = getenv("KLLM_PREFILL_MIN");
    if (fenv) floor_tps = atof(fenv);

    if (gpu_init()) { fprintf(stderr, "gpu_init: %s\n", gpu_last_error()); return 1; }
    if (access(path, R_OK)) { printf("  SKIP (no model at %s)\n", path); return 0; }
    QwModel m;
    if (qw_load(&m, path)) { fprintf(stderr, "load failed: %s\n", path); return 1; }
    if (n < 2 || n > MAXTOK || n > ctx) { printf("  SKIP n=%d (ctx %d)\n", n, ctx); return 0; }
    QwGpu *g = qw_gpu_new(&m, ctx);
    if (!g) { fprintf(stderr, "gpu model: %s\n", gpu_last_error()); return 1; }
    QwGpuState *gs = qw_gpu_state_new(&m, g, ctx);
    if (!gs) { fprintf(stderr, "gpu state: %s\n", gpu_last_error()); return 1; }

    static int toks[MAXTOK];
    for (int i = 0; i < n; i++) toks[i] = 1 + (i * 37) % 500;

    // One throwaway pass, then the best of three timed passes.
    qw_gpu_state_reset(gs, &m);
    qw_forward_gpu_prefill_batch(&m, NULL, g, gs, toks, n, 0);
    gpu_ctx_sync();
    double best = 1e30;
    for (int r = 0; r < 3; r++) {
        qw_gpu_state_reset(gs, &m);
        double t0 = now_ms();
        qw_forward_gpu_prefill_batch(&m, NULL, g, gs, toks, n, 0);
        gpu_ctx_sync();
        double ms = now_ms() - t0;
        if (ms < best) best = ms;
    }
    double tps = n * 1000.0 / best;
    int ok = tps >= floor_tps;
    printf("  %s long-context prefill n=%d ctx=%d  %.1f ms  %.1f tok/s (floor %.0f)\n",
           ok ? "PASS" : "FAIL", n, ctx, best, tps, floor_tps);
    return ok ? 0 : 1;
}
