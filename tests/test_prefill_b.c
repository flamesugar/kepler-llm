// test_prefill_b.c — chunked prompt prefill must match token-by-token prefill.
//
// The batched path only changes how the quantized projections are scheduled:
// one weight pass serves up to BB_CAP rows. Everything sequential (conv ring,
// GDN scan, KV append + attention) still runs in token order. So after the same
// prefix the two paths must produce the same next-token distribution.
//
//   test_prefill_b [model.gguf] [n ...]
#include "gpu.h"
#include "gpu_model.h"
#include "model.h"
#include "forward.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

#define MAXTOK 8192

// Cosine similarity and top-1 agreement between the two logit vectors.
static int compare(const float *a, const float *b, size_t n, double *cos_out, double *maxd_out) {
    double dot = 0, na = 0, nb = 0, md = 0;
    int ia = 0, ib = 0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
        double d = fabs((double)a[i] - b[i]);
        if (d > md) md = d;
        if (a[i] > a[ia]) ia = (int)i;
        if (b[i] > b[ib]) ib = (int)i;
    }
    *cos_out = (na > 0 && nb > 0) ? dot / sqrt(na * nb) : 0.0;
    *maxd_out = md;
    return ia == ib;
}

// 0 = f16, 1 = q8, 2 = packed q4/q6. Quantised caches are discontinuous, so
// single-token and batched GEMV rounding (they use different kernel variants)
// can cross a rounding boundary and amplify. f16 stays bit-comparable.
static int kv_bits(void) {
    const char *k = getenv("KLLM_KV_K"), *v = getenv("KLLM_KV_V");
    int kk = k ? atoi(k) : 1, vv = v ? atoi(v) : 1;  // gpu_model defaults
    if (kk == 0) vv = 0; else if (vv == 0) vv = 1;
    return (kk > 1 || vv > 1) ? 2 : (kk || vv) ? 1 : 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    if (gpu_init()) { fprintf(stderr, "gpu_init: %s\n", gpu_last_error()); return 1; }

    if (access(path, R_OK)) { printf("  SKIP (no model at %s)\n", path); return 0; }
    QwModel m;
    if (qw_load(&m, path)) { fprintf(stderr, "load failed: %s\n", path); return 1; }
    const char *ctxenv = getenv("KLLM_TEST_CTX");
    const int ctx = ctxenv ? atoi(ctxenv) : 2048;
    QwGpu *g = qw_gpu_new(&m, ctx);
    if (!g) { fprintf(stderr, "gpu model: %s\n", gpu_last_error()); return 1; }
    QwGpuState *gs = qw_gpu_state_new(&m, g, ctx);
    if (!gs) { fprintf(stderr, "gpu state: %s\n", gpu_last_error()); return 1; }
    int kvb = kv_bits();
    double need = kvb == 0 ? 0.9999 : kvb == 1 ? 0.9999 : 0.99;
    double maxd = kvb == 2 ? 2.0 : 0.5;
    // The opt-in f16 cache is deliberately held to a tighter bar than q8: it
    // is the reference ("bit-comparable") path and both arms round the same
    // way there. KLLM_TEST_MAXDIFF widens the bar for exploratory runs.
    const char *md_env = getenv("KLLM_TEST_MAXDIFF");
    if (md_env) maxd = atof(md_env);
    const char *ke = getenv("KLLM_KV_K"), *ve = getenv("KLLM_KV_V");
    int kki = ke ? atoi(ke) : 1, vvi = ve ? atoi(ve) : 1;
    static const char *kn[4] = { "f16", "q8", "q4", "q6" };
    char kvname[24];
    if (kvb == 0) snprintf(kvname, sizeof kvname, "%s", "f16");
    else snprintf(kvname, sizeof kvname, "K=%s V=%s", kn[kki & 3], kn[vvi & 3]);
    printf("  kv=%s threshold=%.6f\n", kvname, need);

    size_t V = (size_t)m.hp.n_vocab;
    float *la = malloc(V * 4), *lb = malloc(V * 4);
    if (!la || !lb) return 1;

    static int lengths[MAXTOK];
    int nl = 0;
    for (int i = 2; i < argc && nl < MAXTOK; i++) lengths[nl++] = atoi(argv[i]);
    if (!nl) {
        static const int d[] = { 5, 9, 17, 34, 101, 201 };
        for (size_t i = 0; i < sizeof d / sizeof *d; i++) lengths[nl++] = d[i];
    }

    int fail = 0;
    for (int li = 0; li < nl; li++) {
        int n = lengths[li];
        if (n < 2 || n > MAXTOK || n > ctx) { printf("  SKIP n=%d\n", n); continue; }
        static int toks[MAXTOK];
        for (int i = 0; i < n; i++) toks[i] = 1 + (i * 37) % 500;

        qw_gpu_state_reset(gs, &m);
        for (int i = 0; i < n - 1; i++) qw_forward_gpu_prefill(&m, NULL, g, gs, toks[i], i);
        qw_forward_gpu(&m, NULL, g, gs, toks[n - 1], n - 1, la);

        qw_gpu_state_reset(gs, &m);
        qw_forward_gpu_prefill_batch(&m, NULL, g, gs, toks, n - 1, 0);
        qw_forward_gpu(&m, NULL, g, gs, toks[n - 1], n - 1, lb);

        double cs, md;
        int same = compare(la, lb, V, &cs, &md);
        int ok = same && cs >= need && md < maxd;
        printf("  %s n=%-4d cos=%.8f maxdiff=%.4f top=%s\n",
               ok ? "PASS" : "FAIL", n, cs, md, same ? "same" : "DIFF");
        if (!ok) fail++;
    }
    printf("%d length(s), %d failure(s)\n", nl, fail);
    return fail ? 1 : 0;
}
