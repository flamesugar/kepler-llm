// bench.c — one command for a reproducible prefill/decode table, plus a
// prefix-cache mode for shared-prefix workloads.
//
//   ./tools/bench model.gguf [--ctx N] [--gen N] [--prompts 128,512,2048,4096]
//                           [--json]
//   ./tools/bench model.gguf --prefix TEXT|FILE [--prefix-len 512,1024,2048]
//                           [--suffix-file F | --suffix-len N] [--gen 24]
//                           [--verify] [--passes N]
//
// For each prompt length it resets the session, measures a cold prefill of
// exactly L tokens, then decodes --gen greedy tokens. The numbers are what
// README's table reports, so a new GPU can be compared without hand-running
// tests/bench_prefill and a chat session. --json emits the same numbers as
// one object for tools/perf_gate.py, which compares a run against a saved
// baseline and fails on a real regression.
//
// Prefix-cache mode prefills a shared prefix once, captures a GPU-resident
// snapshot (RtGpuSnap), then per suffix restores via D2D + prefills only the
// suffix. --verify compares greedy ids against full prefix+suffix prefill.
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

static char *read_file_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len < 0) { fclose(f); return NULL; }
    char *buf = malloc((size_t)len + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)len, f);
    fclose(f);
    buf[rd] = 0;
    if (out_len) *out_len = rd;
    return buf;
}

static int gen_greedy(Runtime *rt, SampleParams *sp, int *out, int n) {
    int tok = rt_sample(rt, sp);
    int produced = 0;
    while (produced < n && tok >= 0) {
        out[produced++] = tok;
        if (rt_feed(rt, tok)) break;
        tok = rt_sample(rt, sp);
    }
    return produced;
}

struct PfxSuffix { int *ids; int n; };

static int pfx_run(const char *path, int ctx, int gen,
                   const char *prefix_arg, const char *prefix_len_arg,
                   const char *suffix_file, int suffix_len,
                   int verify, int passes) {
    int plen[16], npl = 0;
    if (prefix_len_arg) {
        const char *s = prefix_len_arg;
        while (*s && npl < 16) {
            char *end;
            int v = (int)strtol(s, &end, 10);
            if (v > 0) plen[npl++] = v;
            if (*end != ',') break;
            s = end + 1;
        }
    }
    int have_text = prefix_arg != NULL;
    if (!npl && !have_text) {
        fprintf(stderr, "prefix-cache: give --prefix and/or --prefix-len\n");
        return 2;
    }
    char *text_buf = NULL;
    size_t text_len = 0;
    if (have_text) {
        FILE *probe = fopen(prefix_arg, "rb");
        if (probe) {
            fclose(probe);
            text_buf = read_file_all(prefix_arg, &text_len);
            if (!text_buf) {
                fprintf(stderr, "prefix-cache: cannot read %s\n", prefix_arg);
                return 1;
            }
        } else {
            text_len = strlen(prefix_arg);
        }
    }

    char *sfx_all = NULL;
    char **sfx_lines = NULL;
    int nsfx_lines = 0;
    if (suffix_file) {
        size_t all_len = 0;
        sfx_all = read_file_all(suffix_file, &all_len);
        if (!sfx_all) {
            fprintf(stderr, "prefix-cache: cannot read %s\n", suffix_file);
            free(text_buf);
            return 1;
        }
        nsfx_lines = 1;
        for (size_t i = 0; i < all_len; i++) if (sfx_all[i] == '\n') nsfx_lines++;
        sfx_lines = calloc((size_t)nsfx_lines + 1, sizeof *sfx_lines);
        if (!sfx_lines) { free(sfx_all); free(text_buf); return 1; }
        int li = 0;
        sfx_lines[li++] = sfx_all;
        for (size_t i = 0; i < all_len; i++) {
            if (sfx_all[i] == '\n') {
                sfx_all[i] = 0;
                if (i + 1 < all_len) sfx_lines[li++] = sfx_all + i + 1;
            }
        }
        for (int i = 0; i < li; i++) {
            size_t l = strlen(sfx_lines[i]);
            if (l && sfx_lines[i][l - 1] == '\r') sfx_lines[i][l - 1] = 0;
        }
        nsfx_lines = li;
    }

    int est_pfx = 0;
    for (int i = 0; i < npl; i++) if (plen[i] > est_pfx) est_pfx = plen[i];
    if ((int)text_len > est_pfx) est_pfx = (int)text_len;
    int est_sfx = suffix_len;
    if (sfx_lines) {
        est_sfx = 0;
        for (int i = 0; i < nsfx_lines; i++) {
            int ll = (int)strlen(sfx_lines[i]);
            if (ll > est_sfx) est_sfx = ll;
        }
    }
    if (ctx <= 0) ctx = est_pfx + est_sfx + gen + 16;

    fprintf(stdout, "prefix-cache: loading %s (ctx %d, gen %d, passes %d, verify %d)\n",
            path, ctx, gen, passes, verify);
    RtModel *m = rt_model_load(path, ctx);
    if (!m) { fprintf(stderr, "prefix-cache: cannot load model\n"); return 1; }
    Runtime *rt = rt_session_new(m);
    if (!rt) { fprintf(stderr, "prefix-cache: cannot open a session\n"); rt_model_free(m); return 1; }
    const int nctx = rt_n_ctx(rt);
    if (!rt_model_gpu_active(m)) {
        fprintf(stderr, "prefix-cache: GPU-resident snapshots need the GPU path\n");
        rt_session_free(rt); rt_model_free(m);
        return 1;
    }

    const int npfx = npl + (have_text ? 1 : 0);
    int **pfx = calloc((size_t)npfx, sizeof *pfx);
    int *pfx_n = calloc((size_t)npfx, sizeof *pfx_n);
    int tmp_cap = 2 * est_pfx + 8192;
    int *tmp = malloc((size_t)tmp_cap * sizeof *tmp);
    if (!pfx || !pfx_n || !tmp) { fprintf(stderr, "prefix-cache: out of memory\n"); return 1; }
    for (int i = 0; i < npl; i++) {
        int n = make_prompt(rt, plen[i], tmp, tmp_cap);
        if (n < plen[i]) {
            fprintf(stderr, "prefix-cache: synthetic prefix got %d tokens, need %d\n",
                    n, plen[i]);
            return 1;
        }
        pfx[i] = malloc((size_t)plen[i] * sizeof(int));
        if (!pfx[i]) { fprintf(stderr, "prefix-cache: out of memory\n"); return 1; }
        memcpy(pfx[i], tmp, (size_t)plen[i] * sizeof(int));
        pfx_n[i] = plen[i];
    }
    if (have_text) {
        pfx[npl] = malloc((size_t)nctx * sizeof(int));
        if (!pfx[npl]) { fprintf(stderr, "prefix-cache: out of memory\n"); return 1; }
        int n = rt_encode(rt, text_buf ? text_buf : prefix_arg, pfx[npl], nctx);
        if (n <= 0) { fprintf(stderr, "prefix-cache: prefix encode failed\n"); return 1; }
        pfx_n[npl] = n;
    }
    free(tmp);

    const int max_sfx = sfx_lines ? nsfx_lines : 1;
    struct PfxSuffix *sfx = calloc((size_t)max_sfx, sizeof *sfx);
    if (!sfx) { fprintf(stderr, "prefix-cache: out of memory\n"); return 1; }
    int nsfx = 0;
    if (sfx_lines) {
        for (int i = 0; i < nsfx_lines; i++) {
            if (!sfx_lines[i][0]) continue;
            sfx[nsfx].ids = malloc((size_t)nctx * sizeof(int));
            if (!sfx[nsfx].ids) { fprintf(stderr, "prefix-cache: out of memory\n"); return 1; }
            int n = rt_encode(rt, sfx_lines[i], sfx[nsfx].ids, nctx);
            if (n <= 0) { fprintf(stderr, "prefix-cache: suffix %d encode failed\n", i); return 1; }
            sfx[nsfx].n = n;
            nsfx++;
        }
    } else {
        int cap = 2 * suffix_len + 4096;
        if (cap > nctx) cap = nctx;
        int *tmp2 = malloc((size_t)cap * sizeof(int));
        if (!tmp2) { fprintf(stderr, "prefix-cache: out of memory\n"); return 1; }
        int n = make_prompt(rt, suffix_len, tmp2, cap);
        if (n < suffix_len) {
            fprintf(stderr, "prefix-cache: synthetic suffix got %d tokens, need %d\n",
                    n, suffix_len);
            return 1;
        }
        sfx[0].ids = malloc((size_t)suffix_len * sizeof(int));
        if (!sfx[0].ids) { fprintf(stderr, "prefix-cache: out of memory\n"); return 1; }
        memcpy(sfx[0].ids, tmp2, (size_t)suffix_len * sizeof(int));
        sfx[0].n = suffix_len;
        nsfx = 1;
        free(tmp2);
    }

    SampleParams sp;
    sp_defaults(&sp);
    sp.temp = 0;

    int *ref = calloc((size_t)nsfx * gen, sizeof(int));
    double *base_ms = malloc((size_t)npfx * nsfx * sizeof(double));
    int *ids = malloc((size_t)gen * sizeof(int));
    int *full = malloc(((size_t)est_pfx + est_sfx + 64) * sizeof(int));
    if (!ref || !base_ms || !ids || !full) {
        fprintf(stderr, "prefix-cache: out of memory\n");
        return 1;
    }
    for (int i = 0; i < npfx * nsfx; i++) base_ms[i] = -1;

    int fails = 0, checked = 0, passed = 0;
    for (int pi = 0; pi < npfx; pi++) {
        const int P = pfx_n[pi];
        printf("prefix %d: %s %d tokens\n", pi, pi < npl ? "synthetic" : "text", P);
        fflush(stdout);
        for (int si = 0; si < nsfx; si++) {
            const int S = sfx[si].n;
            if (P + S + gen + 2 > nctx) {
                fprintf(stderr, "prefix-cache: skip prefix %d suffix %d (%d+%d+%d > ctx %d)\n",
                        pi, si, P, S, gen, nctx);
                continue;
            }
            memcpy(full, pfx[pi], (size_t)P * sizeof(int));
            memcpy(full + P, sfx[si].ids, (size_t)S * sizeof(int));
            rt_reset(rt);
            double t0 = now_ms();
            if (rt_prefill(rt, full, P + S)) {
                fprintf(stderr, "prefix-cache: baseline prefill failed\n");
                fails++;
                continue;
            }
            double full_ms = now_ms() - t0;
            base_ms[pi * nsfx + si] = full_ms;
            if (verify) {
                int produced = gen_greedy(rt, &sp, ref + (size_t)si * gen, gen);
                if (produced != gen) {
                    fprintf(stderr, "prefix-cache: baseline generation short (%d/%d)\n",
                            produced, gen);
                    fails++;
                    continue;
                }
            }
            printf("  baseline suffix %d (%d tok): full prefill %d tok = %.1f ms\n",
                   si, S, P + S, full_ms);
            fflush(stdout);
        }

        // One-time cost: prefix prefill + GPU snapshot capture (plus RAM snapshot
        // restore timing for direct comparison).
        rt_reset(rt);
        double t0 = now_ms();
        if (rt_prefill(rt, pfx[pi], P)) {
            fprintf(stderr, "prefix-cache: prefix prefill failed\n");
            fails++;
            continue;
        }
        double prefix_ms = now_ms() - t0;
        double tc0 = now_ms();
        RtGpuSnap *snap = rt_gpu_snap_create(rt);
        double capture_ms = now_ms() - tc0;
        if (!snap) {
            fprintf(stderr, "prefix-cache: snapshot capture failed (%s)\n", rt_last_error());
            fails++;
            continue;
        }
        double ram_cap_ms = -1, ram_res_ms = -1;
        double tr0 = now_ms();
        RtSnap *rsnap = rt_snapshot(rt);
        if (rsnap) {
            ram_cap_ms = now_ms() - tr0;
            double tr1 = now_ms();
            if (rt_restore(rt, rsnap) == 0) ram_res_ms = now_ms() - tr1;
            rt_snapshot_free(rsnap);
        }
        const double dev_mib = (double)rt_gpu_snap_bytes(snap) / 1048576.0;
        printf("  one-time: prefix prefill %d tok = %.1f ms; gpu_cap=%.2f ms (ram_cap=%.2f ms, ram_res=%.2f ms); device %.1f MiB\n",
               P, prefix_ms, capture_ms, ram_cap_ms, ram_res_ms, dev_mib);
        fflush(stdout);

        for (int pass = 0; pass < passes; pass++) {
            for (int si = 0; si < nsfx; si++) {
                const int S = sfx[si].n;
                if (P + S + gen + 2 > nctx) continue;
                double t1 = now_ms();
                if (rt_gpu_snap_restore(rt, snap)) {
                    fprintf(stderr, "prefix-cache: restore failed (prefix %d suffix %d pass %d: %s)\n",
                            pi, si, pass, rt_last_error());
                    fails++;
                    continue;
                }
                double res_ms = now_ms() - t1;
                if (rt_prefill(rt, sfx[si].ids, S)) {
                    fprintf(stderr, "prefix-cache: suffix prefill failed (prefix %d suffix %d pass %d: %s)\n",
                            pi, si, pass, rt_last_error());
                    fails++;
                    continue;
                }
                double snap_ms = now_ms() - t1;
                const double b_ms = base_ms[pi * nsfx + si];
                const double speedup = b_ms > 0 ? b_ms / snap_ms : -1;
                const char *verdict = "-";
                if (verify) {
                    int produced = gen_greedy(rt, &sp, ids, gen);
                    int ok = produced == gen &&
                             memcmp(ids, ref + (size_t)si * gen,
                                    (size_t)gen * sizeof(int)) == 0;
                    verdict = ok ? "PASS" : "FAIL";
                    checked++;
                    if (ok) passed++; else fails++;
                }
                printf("  suffix %d pass %d: gpu_res=%.2f ms, restore+suffix(%d tok)=%.1f ms (%.1fx)  verify=%s\n",
                       si, pass, res_ms, S, snap_ms, speedup, verdict);
                printf("PCSV prefix=%d plen=%d suffix=%d slen=%d pass=%d "
                       "full_ms=%.3f gpu_res_ms=%.3f ram_res_ms=%.3f snap_ms=%.3f "
                       "speedup=%.2f prefix_ms=%.3f capture_ms=%.3f dev_mib=%.2f verify=%s\n",
                       pi, P, si, S, pass, b_ms, res_ms, ram_res_ms, snap_ms, speedup,
                       prefix_ms, capture_ms, dev_mib, verdict);
                fflush(stdout);
            }
        }
        rt_gpu_snap_free(snap);
    }

    printf("summary: verify %d/%d PASS, %d failure(s)\n", passed, checked, fails);
    free(ref); free(base_ms); free(ids); free(full);
    for (int pi = 0; pi < npfx; pi++) free(pfx[pi]);
    free(pfx); free(pfx_n);
    for (int si = 0; si < nsfx; si++) free(sfx[si].ids);
    free(sfx);
    free(sfx_lines); free(sfx_all); free(text_buf);
    rt_session_free(rt);
    rt_model_free(m);
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
    const char *path = NULL;
    int ctx = 0, gen = 32, json = 0, gen_set = 0;
    const char *prefix_arg = NULL, *prefix_len_arg = NULL, *suffix_file = NULL;
    int suffix_len = 50, passes = 1, verify = 0;
    int prompts[16], np = 0;
    static const int def_prompts[] = { 128, 512, 2048, 4096 };

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) { path = argv[++i]; continue; }
        if (!strcmp(argv[i], "--ctx") && i + 1 < argc) { ctx = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--gen") && i + 1 < argc) { gen = atoi(argv[++i]); gen_set = 1; continue; }
        if (!strcmp(argv[i], "--prefix") && i + 1 < argc) { prefix_arg = argv[++i]; continue; }
        if (!strcmp(argv[i], "--prefix-len") && i + 1 < argc) { prefix_len_arg = argv[++i]; continue; }
        if (!strcmp(argv[i], "--suffix-file") && i + 1 < argc) { suffix_file = argv[++i]; continue; }
        if (!strcmp(argv[i], "--suffix-len") && i + 1 < argc) { suffix_len = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--verify")) { verify = 1; continue; }
        if (!strcmp(argv[i], "--passes") && i + 1 < argc) { passes = atoi(argv[++i]); continue; }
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
                   "[--prompts 128,512,2048,4096] [--json]\n"
                   "       bench model.gguf --prefix TEXT|FILE "
                   "[--prefix-len 512,1024,2048]\n"
                   "                        [--suffix-file F | --suffix-len N] "
                   "[--gen 24] [--verify] [--passes N]\n");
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

    if (prefix_arg || prefix_len_arg || suffix_file) {
        if (!gen_set) gen = 24;
        if (passes < 1) passes = 1;
        if (suffix_len < 1) suffix_len = 1;
        return pfx_run(path, ctx, gen, prefix_arg, prefix_len_arg,
                       suffix_file, suffix_len, verify, passes);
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
