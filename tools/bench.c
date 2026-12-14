// bench.c — one command for a reproducible prefill/decode table.
//
//   ./tools/bench model.gguf [--ctx N] [--gen N] [--prompts 128,512,2048,4096]
//                           [--json]
//
// For each prompt length it resets the session, measures a cold prefill of
// exactly L tokens, then decodes --gen greedy tokens. The numbers are what
// README's table reports, so a new GPU can be compared without hand-running
// tests/bench_prefill and a chat session. --json emits the same numbers as
// one object for tools/perf_gate.py, which compares a run against a saved
// baseline and fails on a real regression.
#include "gpu.h"
#include "runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static const char *kText =
    "The river turned north after the bridge and the road followed it between "
    "low fields. In the morning the air was still cold, and the few cars on the "
    "road kept their lights on. A farmer walked along the edge of the field with "
    "a dog, stopping now and then to look at the sky. The town ahead had one "
    "square, a station, and a shop that opened late. By noon the clouds had moved "
    "east and the light on the water changed from grey to a pale yellow. ";

// Build at least `need` tokens by repeating neutral text, encode once.
static int make_prompt(Runtime *rt, int need, int *ids, int cap) {
    size_t len = strlen(kText);
    size_t reps = (size_t)(need * 6) / len + 2;
    char *text = malloc(len * reps + 1);
    if (!text) return -1;
    for (size_t i = 0; i < reps; i++) memcpy(text + i * len, kText, len);
    text[len * reps] = 0;
    int n = rt_encode(rt, text, ids, cap);
    free(text);
    return n;
}

int main(int argc, char **argv) {
    const char *path = NULL;
    int ctx = 0, gen = 32, json = 0;
    int prompts[16], np = 0;
    static const int def_prompts[] = { 128, 512, 2048, 4096 };

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) { path = argv[++i]; continue; }
        if (!strcmp(argv[i], "--ctx") && i + 1 < argc) { ctx = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--gen") && i + 1 < argc) { gen = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--prompts") && i + 1 < argc) {
            char *s = argv[++i];
            while (*s && np < (int)(sizeof prompts / sizeof prompts[0])) {
                char *end;
                int v = (int)strtol(s, &end, 10);
                if (v > 0) prompts[np++] = v;
                if (*end != ',') break;
                s = end + 1;
            }
            continue;
        }
        if (!strcmp(argv[i], "--json")) { json = 1; continue; }
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            printf("usage: bench model.gguf [--ctx N] [--gen N] "
                   "[--prompts 128,512,2048,4096]\n");
            return 0;
        }
        if (argv[i][0] == '-') { fprintf(stderr, "bench: unknown option %s\n", argv[i]); return 2; }
        if (!path) path = argv[i];
    }
    if (!path) {
        fprintf(stderr, "usage: bench model.gguf [--ctx N] [--gen N] "
                        "[--prompts 128,512,2048,4096]\n");
        return 2;
    }
    if (gen <= 0) gen = 32;
    if (!np) {
        np = (int)(sizeof def_prompts / sizeof def_prompts[0]);
        memcpy(prompts, def_prompts, sizeof def_prompts);
    }
    int max_prompt = 0;
    for (int i = 0; i < np; i++) if (prompts[i] > max_prompt) max_prompt = prompts[i];
    if (ctx <= 0) ctx = max_prompt + gen + 16;
    if (ctx < max_prompt + gen + 2) {
        fprintf(stderr, "bench: --ctx %d cannot hold %d prompt + %d generated tokens\n",
                ctx, max_prompt, gen);
        return 2;
    }

    fprintf(json ? stderr : stdout, "bench: loading %s (ctx %d)\n", path, ctx);
    RtModel *m = rt_model_load(path, ctx);
    if (!m) { fprintf(stderr, "bench: cannot load model\n"); return 1; }
    Runtime *rt = rt_session_new(m);
    if (!rt) { fprintf(stderr, "bench: cannot open a session\n"); rt_model_free(m); return 1; }

    int nctx = rt_n_ctx(rt);
    fprintf(json ? stderr : stdout, "bench: %d layers, ctx %d, %s\n",
            rt_model_n_layer(m), nctx,
            rt_model_gpu_active(m) ? "GPU" : "CPU");

    // The text repeats a whole paragraph, so it tokenises to more than
    // max_prompt tokens (roughly 1.5x plus a fixed paragraph); encode into a
    // roomy buffer and use the first L.
    int ecap = max_prompt * 2 + 1024;
    if (nctx > ecap) ecap = nctx;
    int *ids = malloc((size_t)ecap * sizeof *ids);
    if (!ids) { fprintf(stderr, "bench: out of memory\n"); return 1; }
    int n = make_prompt(rt, max_prompt, ids, ecap);
    if (n < max_prompt) {
        fprintf(stderr, "bench: prompt text produced %d tokens, need %d\n", n, max_prompt);
        free(ids); rt_session_free(rt); rt_model_free(m);
        return 1;
    }

    SampleParams sp;
    sp_defaults(&sp);
    sp.temp = 0;                 // greedy: same tokens on every run

    struct { int L; double pre, dec, ms; } res[sizeof prompts / sizeof prompts[0]];
    int nres = 0;
    if (!json) {
        printf("\n  prompt   prefill tok/s   decode tok/s   ms/token\n");
        printf("  ------   -------------   ------------   --------\n");
    }
    int fails = 0;
    for (int i = 0; i < np; i++) {
        int L = prompts[i];
        if (L + gen > nctx) {
            fprintf(stderr, "bench: skip %d (ctx %d too small for %d generated)\n",
                    L, nctx, gen);
            continue;
        }
        rt_reset(rt);
        double t0 = now_ms();
        if (rt_prefill(rt, ids, L)) { fails++; fprintf(stderr, "bench: prefill %d failed\n", L); continue; }
        double t1 = now_ms();
        int tok = rt_sample(rt, &sp);
        double t2 = now_ms();
        int ok = tok >= 0;
        for (int g = 0; g < gen && ok; g++) {
            if (rt_feed(rt, tok)) { ok = 0; break; }
            tok = rt_sample(rt, &sp);
            if (tok < 0) ok = 0;
        }
        double t3 = now_ms();
        if (!ok) { fails++; fprintf(stderr, "bench: decode %d failed\n", L); continue; }
        double pre_ms = t1 - t0, dec_ms = t3 - t2;
        res[nres].L = L;
        res[nres].pre = L * 1000.0 / pre_ms;
        res[nres].dec = gen * 1000.0 / dec_ms;
        res[nres].ms = dec_ms / gen;
        nres++;
        if (!json) {
            printf("  %6d   %13.1f   %12.2f   %8.2f\n",
                   L, res[nres - 1].pre, res[nres - 1].dec, res[nres - 1].ms);
            fflush(stdout);
        }
    }

    if (json) {
        printf("{\"model\": \"%s\", \"ctx\": %d, \"gen\": %d, \"gpu\": %s, "
               "\"results\": [", path, nctx, gen,
               rt_model_gpu_active(m) ? "true" : "false");
        for (int i = 0; i < nres; i++)
            printf("%s{\"prompt\": %d, \"prefill_tps\": %.3f, "
                   "\"decode_tps\": %.3f, \"ms_per_token\": %.3f}",
                   i ? ", " : "", res[i].L, res[i].pre, res[i].dec, res[i].ms);
        printf("]}\n");
    }
    free(ids);
    rt_session_free(rt);
    rt_model_free(m);
    return fails ? 1 : 0;
}
