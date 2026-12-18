// test_split.c — layer-split (pipeline-parallel) inference must match the
// fully resident single-device run.
//
// Several device slots can point at the same physical card (KLLM_DEVICES=0,0,0)
// to exercise the split code without extra hardware. Each stage keeps its own
// CUDA context, weights and session state; only the hidden state block crosses
// stages. Logits after batched prefill and per-token decode must be bit-identical
// to the resident reference. The runtime path with KLLM_DEVICES/KLLM_SPLIT must
// produce the same greedy continuation, and snapshots must round-trip a split
// session.
#include "forward.h"
#include "runtime.h"
#include "gpu_model.h"
#include "gpu_split.h"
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

static double maxdiff(const float *a, const float *b, int n) {
    double m = 0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

static int fails;
static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    if (access(path, R_OK)) { printf("  SKIP (no model at %s)\n", path); return 0; }
    if (gpu_init()) { printf("  SKIP (no GPU: %s)\n", gpu_last_error()); return 0; }
    setenv("KLLM_VISION", "0", 1);
    // The direct-handle phase builds four uploads from the same QwModel, so
    // keep the packed host copies until all handles are gone.
    setenv("KLLM_KEEP_HOST", "1", 1);

    QwModel m;
    if (qw_load(&m, path)) { fprintf(stderr, "load failed: %s\n", path); return 1; }
    // >64 prefix tokens makes the pipelined prefill (PR #7 design) take over
    // from the sequential stage handoff; both paths must match the resident.
    const int ctx = 256, n = 130, tail = 4;
    const int V = m.hp.n_vocab, nl = m.hp.n_layer;
    if (nl < 6) { printf("  SKIP (model has too few layers for a 3-way split)\n"); qw_free(&m); return 0; }
    static int toks[256];
    for (int i = 0; i < n; i++) toks[i] = 1 + (i * 41) % 500;

    // 1) Resident reference: batched prefill of the prefix, then decode the
    //    last `tail` tokens with the LM head and keep the logits.
    QwGpu *g = qw_gpu_new(&m, ctx);
    if (!g) { printf("  SKIP (resident handle does not fit: %s)\n", gpu_last_error()); qw_free(&m); return 0; }
    QwGpuState *s = qw_gpu_state_new(&m, g, ctx);
    QwState *st = qw_state_new(&m, ctx);
    if (!s || !st) return 1;
    float *ref[8];
    for (int i = 0; i < tail; i++) {
        ref[i] = malloc((size_t)V * 4);
        if (!ref[i]) return 1;
    }
    qw_forward_gpu_prefill_batch(&m, st, g, s, toks, n - tail, 0);
    for (int i = n - tail; i < n; i++)
        qw_forward_gpu(&m, st, g, s, toks[i], i, ref[i - (n - tail)]);
    // Also keep the reference hidden state for the last token (for embed).
    float *ref_h = malloc((size_t)m.hp.n_embd * n * 4);
    if (!ref_h) return 1;
    qw_forward_gpu_hidden_batch(&m, g, s, toks, n, 0, ref_h);
    // Reference for the embedding/mrope path: a few supplied rows with
    // non-sequential (t,h,w) rope positions. Split stages must match it
    // exactly, which also proves every stage receives the same triple.
    const int ne = 4, E = m.hp.n_embd;
    float *emb = malloc((size_t)ne * E * 4);
    float *ref_e[4];
    if (!emb) return 1;
    for (int i = 0; i < ne; i++) {
        qw_embed_row(&m, 100 + i * 37, emb + (size_t)i * E);
        for (int j = 0; j < E; j++)
            emb[(size_t)i * E + j] = emb[(size_t)i * E + j] * 0.7f +
                0.01f * (float)((j * 13 + i) % 29 - 14);
        ref_e[i] = malloc((size_t)V * 4);
        if (!ref_e[i]) return 1;
    }
    qw_gpu_state_reset(s, &m);
    for (int i = 0; i < ne; i++) {
        int mp[3] = { i, i / 3 + 5, i % 3 + 11 };
        qw_forward_gpu_embd(&m, g, s, emb + (size_t)i * E, i, mp, ref_e[i]);
    }
    qw_state_free(st, &m);
    qw_gpu_state_free(s);
    qw_gpu_free(g);
    printf("     resident reference ready (%d layers, V=%d)\n", nl, V);

    // 2) Three virtual stages on the same physical device. The planner splits
    //    layers by slot capacity; explicit cuts exercise non-uniform ranges.
    int cuts[2] = { nl / 3, (2 * nl) / 3 };
    if (cuts[0] < 1) cuts[0] = 1;
    if (cuts[1] <= cuts[0]) cuts[1] = cuts[0] + 1;
    for (int i = 0; i < 3; i++)
        if (gpu_slot_init(i, 0)) { printf("  SKIP (slot %d init: %s)\n", i, gpu_last_error()); return 0; }
    int il0[3] = { 0, cuts[0], cuts[1] }, il1[3] = { cuts[0], cuts[1], nl };
    QwGpu *sg[3] = {0};
    QwGpuState *ss[3] = {0};
    int ok_load = 1;
    for (int i = 0; i < 3; i++) {
        sg[i] = qw_gpu_new_range(&m, ctx, il0[i], il1[i], i, i == 2);
        if (!sg[i]) { ok_load = 0; break; }
        ss[i] = qw_gpu_state_new(&m, sg[i], ctx);
        if (!ss[i]) { ok_load = 0; break; }
    }
    if (!ok_load) {
        printf("  SKIP (3-way split does not fit this card: %s)\n", gpu_last_error());
    } else {
        GpuSplit *sp = gpu_split_new(&m, 3, sg, ss);
        check(sp != NULL, "3-stage split handle created");
        if (sp) {
            // The session phase starts from zero state, so run the prefill with
            // the reference's prefix tokens and compare the last tail logits.
            check(gpu_split_prefill(sp, toks, n - tail, 0) == 0,
                  "3-stage batched prefill succeeds");
            float *lg = malloc((size_t)V * 4);
            int exact = 1, top_ok = 1;
            double worst = 0;
            for (int i = n - tail; i < n && lg; i++) {
                gpu_split_step(sp, toks[i], i, lg, 1);
                double md = maxdiff(lg, ref[i - (n - tail)], V);
                if (md > worst) worst = md;
                if (md != 0.0) exact = 0;
                if (top_of(lg, V) != top_of(ref[i - (n - tail)], V)) top_ok = 0;
            }
            free(lg);
            check(top_ok, "split logits pick the same top tokens");
            check(exact, "split logits are bit-identical to resident");
            printf("     3-way [0,%d)[%d,%d)[%d,%d) maxdiff=%.3g\n",
                   cuts[0], cuts[0], cuts[1], cuts[1], nl, worst);

            // Hidden-state output through all stages must match the resident
            // hidden batch as well (no LM head on intermediate stages).
            float *hx = malloc((size_t)m.hp.n_embd * n * 4);
            if (hx) {
                check(gpu_split_embed(sp, toks, n, 0, hx) == 0,
                      "3-stage hidden-state batch succeeds");
                double hd = maxdiff(hx, ref_h, (int)((size_t)m.hp.n_embd * n));
                check(hd == 0.0, "split hidden states are bit-identical");
                printf("     3-way embed maxdiff=%.3g\n", hd);
                free(hx);
            }
            // Embedding/mrope step through the stages must equal the resident
            // embedding sequence bit for bit.
            for (int i = 0; i < 3; i++) qw_gpu_state_reset(ss[i], &m);
            float *el = malloc((size_t)V * 4);
            int eok = el != NULL;
            double ew = 0;
            for (int i = 0; i < ne && eok; i++) {
                int mp[3] = { i, i / 3 + 5, i % 3 + 11 };
                if (gpu_split_step_embd(sp, emb + (size_t)i * E, i, mp, el, 1) ||
                    maxdiff(el, ref_e[i], V) != 0.0) eok = 0;
                if (el) { double d = maxdiff(el, ref_e[i], V); if (d > ew) ew = d; }
            }
            free(el);
            check(eok, "split embedding/mrope logits are bit-identical to resident");
            printf("     3-way embedding mrope maxdiff=%.3g\n", ew);
            gpu_split_free(sp);
        }
    }
    for (int i = 0; i < 3; i++) {
        qw_gpu_state_free(ss[i]);
        qw_gpu_free(sg[i]);
    }
    free(ref_h);
    for (int i = 0; i < tail; i++) free(ref[i]);
    free(emb);
    for (int i = 0; i < ne; i++) free(ref_e[i]);
    qw_free(&m);
    unsetenv("KLLM_KEEP_HOST");

    // 3) End to end through the runtime: KLLM_DEVICES with repeated indices
    //    selects the split backend; greedy tokens must match the resident one.
    {
        Runtime *r = rt_new(path, 128);
        if (!r) {
            printf("SKIP runtime phase: %s\n", rt_last_error());
        } else {
            int ids[64];
            int nids = rt_encode(r, "The capital of France is", ids, 64);
            int plain[6];
            check(nids > 0 && rt_prefill(r, ids, nids) == 0, "runtime baseline prefill");
            for (int i = 0; i < 6; i++) {
                plain[i] = rt_greedy(r);
                if (rt_feed(r, plain[i])) break;
            }
            // Snapshot the resident run before feeding the last token? Keep the
            // plain token sequence and restore-check the split snapshot below.
            rt_free(r);

            setenv("KLLM_DEVICES", "0,0,0", 1);
            char cutenv[64];
            snprintf(cutenv, sizeof cutenv, "%d,%d", cuts[0], cuts[1]);
            setenv("KLLM_SPLIT", cutenv, 1);
            r = rt_new(path, 128);
            unsetenv("KLLM_DEVICES");
            unsetenv("KLLM_SPLIT");
            if (!r) {
                printf("FAIL runtime split load: %s\n", rt_last_error());
                fails++;
            } else {
                int nids2 = rt_encode(r, "The capital of France is", ids, 64);
                int split[6];
                check(nids2 == nids && rt_prefill(r, ids, nids2) == 0,
                      "runtime split prefill");
                for (int i = 0; i < 6; i++) {
                    split[i] = rt_greedy(r);
                    if (rt_feed(r, split[i])) break;
                }
                check(memcmp(plain, split, sizeof plain) == 0,
                      "runtime split greedy tokens match the resident run");

                // Snapshot/restore across all stages: rewind after a few tokens
                // and replay the same continuation.
                rt_reset(r);
                int nids3 = rt_encode(r, "The capital of France is", ids, 64);
                int pre[3];
                check(nids3 == nids && rt_prefill(r, ids, nids3) == 0,
                      "runtime split prefill for snapshot");
                for (int i = 0; i < 3; i++) {
                    pre[i] = rt_greedy(r);
                    if (rt_feed(r, pre[i])) break;
                }
                RtSnap *snap = rt_snapshot(r);
                check(snap != NULL, "split snapshot captured");
                int expect[3];
                for (int i = 0; i < 3; i++) {
                    expect[i] = rt_greedy(r);
                    if (rt_feed(r, expect[i])) break;
                }
                char tmp[128];
                snprintf(tmp, sizeof tmp, "/tmp/kllm_split_snap_%ld.bin", (long)getpid());
                int sv = snap ? rt_snapshot_save(snap, tmp) : -1;
                RtSnap *ld = sv == 0 ? rt_snapshot_load(r, tmp) : NULL;
                check(sv == 0 && ld != NULL, "split snapshot saves and loads");
                if (ld) {
                    rt_reset(r);
                    int fromdisk[3];
                    int okr = rt_restore(r, ld) == 0;
                    for (int i = 0; i < 3 && okr; i++) {
                        fromdisk[i] = rt_greedy(r);
                        if (rt_feed(r, fromdisk[i])) break;
                    }
                    check(okr && memcmp(expect, fromdisk, sizeof expect) == 0,
                          "disk-loaded split snapshot restores the continuation");
                    rt_snapshot_free(ld);
                }
                unlink(tmp);
                check(snap && rt_restore(r, snap) == 0, "split snapshot restored");
                int again[3];
                for (int i = 0; i < 3; i++) {
                    again[i] = rt_greedy(r);
                    if (rt_feed(r, again[i])) break;
                }
                check(memcmp(expect, again, sizeof expect) == 0,
                      "split restored continuation matches");
                if (snap) rt_snapshot_free(snap);
                rt_free(r);
            }
        }
    }
    printf(fails ? "test_split: %d FAILED\n" : "test_split: all checks passed\n", fails);
    return fails ? 1 : 0;
}
