// test_stream.c — host-RAM layer streaming must match the fully resident run.
//
// The resident weights handle produces reference logits for a short sequence.
// A second handle keeps only the first half of the layers in VRAM and streams
// the rest from pinned host slabs into two VRAM slots; after batched prefill
// and per-token decode its logits must match the resident reference bit for
// bit (same kernels, same bytes, only the copy timing differs). A third handle
// streams every layer (no resident prefix). Also checks that the streaming
// path actually copied bytes and kept the per-layer slabs in host memory.
#include "forward.h"
#include "runtime.h"
#include "gpu_model.h"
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
    // Both handles need the host copies of the weights: the resident one to
    // upload everything, the streamed one to pack its pinned slabs.
    setenv("KLLM_KEEP_HOST", "1", 1);
    setenv("KLLM_VISION", "0", 1);

    QwModel m;
    if (qw_load(&m, path)) { fprintf(stderr, "load failed: %s\n", path); return 1; }
    const int ctx = 64, n = 16, tail = 4;
    const int V = m.hp.n_vocab, nl = m.hp.n_layer;
    static int toks[64];
    for (int i = 0; i < n; i++) toks[i] = 1 + (i * 37) % 500;

    float *ref[4];
    int ref_top[4];
    for (int i = 0; i < tail; i++) {
        ref[i] = malloc((size_t)V * 4);
        if (!ref[i]) return 1;
    }

    // 1) Resident reference: batched prefill of the prefix, then decode the
    //    last `tail` tokens with the LM head and keep the logits.
    QwGpu *g = qw_gpu_new(&m, ctx);
    if (!g) { printf("  SKIP (resident handle does not fit: %s)\n", gpu_last_error()); return 0; }
    QwGpuState *s = qw_gpu_state_new(&m, g, ctx);
    if (!s) { printf("  SKIP (resident state does not fit: %s)\n", gpu_last_error()); qw_gpu_free(g); return 0; }
    QwState *st = qw_state_new(&m, ctx);
    if (!st) return 1;
    qw_forward_gpu_prefill_batch(&m, st, g, s, toks, n - tail, 0);
    for (int i = n - tail; i < n; i++) {
        qw_forward_gpu(&m, st, g, s, toks[i], i, ref[i - (n - tail)]);
        ref_top[i - (n - tail)] = top_of(ref[i - (n - tail)], V);
    }
    qw_state_free(st, &m);
    qw_gpu_state_free(s);
    qw_gpu_free(g);
    printf("     resident reference ready (%d layers, V=%d)\n", nl, V);

    // 2) Compare a streamed handle against the saved reference.
    int res = nl > 4 ? nl / 2 : (nl > 1 ? nl - 1 : 0);
    for (int phase = 0; phase < 2; phase++) {
        int resident = phase == 0 ? res : 0;
        const char *label = phase == 0 ? "half-resident stream" : "all-streamed";
        g = qw_gpu_new_stream(&m, ctx, resident);
        if (!g) {
            printf("FAIL %s: handle did not load: %s\n", label, gpu_last_error());
            fails++;
            continue;
        }
        s = qw_gpu_state_new(&m, g, ctx);
        st = qw_state_new(&m, ctx);
        if (!s || !st) {
            printf("FAIL %s: state allocation\n", label);
            fails++;
        } else {
            qw_forward_gpu_prefill_batch(&m, st, g, s, toks, n - tail, 0);
            float *lg = malloc((size_t)V * 4);
            int top_ok = 1, all_exact = 1;
            double worst = 0;
            for (int i = n - tail; i < n && lg; i++) {
                qw_forward_gpu(&m, st, g, s, toks[i], i, lg);
                double md = maxdiff(lg, ref[i - (n - tail)], V);
                if (md > worst) worst = md;
                if (md != 0.0) all_exact = 0;
                if (top_of(lg, V) != ref_top[i - (n - tail)]) top_ok = 0;
            }
            free(lg);
            check(top_ok, "streamed logits pick the same top tokens");
            check(all_exact, "streamed logits are bit-identical to resident");
            double slab_mb = 0;
            for (int il = g->stream_from; il < g->n_layer; il++)
                slab_mb += (double)g->stream_host_bytes[il] / 1048576.0;
            printf("     [%s] stream_from=%d slot=%.1f MB slabs=%.1f MB copies=%llu moved=%.1f MB maxdiff=%.3g\n",
                   label, g->stream_from, g->stream_slot_bytes / 1048576.0,
                   slab_mb,
                   g->stream_copies, g->stream_bytes_moved / 1048576.0, worst);
            // The planner's per-layer slab estimate must mirror the packer
            // exactly; a loader decides host RAM from it before allocating.
            {
                size_t planned = 0, actual = 0;
                int plan_ok = 1;
                for (int il = 0; il < nl; il++) {
                    size_t p = qw_gpu_stream_layer_bytes(&m, il);
                    if (!p) plan_ok = 0;
                    if (il >= resident) {
                        planned += p;
                        actual += g->stream_host_bytes[il];
                    }
                }
                check(plan_ok, "every layer reports a streamable host slab size");
                check(planned == actual,
                      "planned host slab bytes match the packed slabs");
            }
            check(g->streamed && g->stream_from == resident, "handle is in streaming mode");
            check(g->max_k >= (m.hp.n_ff > m.hp.n_embd ? m.hp.n_ff : m.hp.n_embd) &&
                  g->max_m >= m.hp.n_vocab,
                  "scratch buffers cover the streamed layer shapes");
            check(g->stream_slot_bytes > 0 && g->stream_copies >= (unsigned long long)(nl - resident),
                  "streamed layers were copied through the VRAM slots");
            check(g->stream_bytes_moved >= g->stream_slot_bytes, "copy traffic covers a slot pack");
            if (resident < nl)
                check(g->stream_host[resident] != NULL, "streamed layer has a host slab");
        }
        if (st) qw_state_free(st, &m);
        if (s) qw_gpu_state_free(s);
        qw_gpu_free(g);
    }

    for (int i = 0; i < tail; i++) free(ref[i]);
    qw_free(&m);

    // 3) End to end through the runtime: KLLM_STREAM selects the streamed
    //    handle and a greedy continuation must match the resident runtime.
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
            rt_free(r);
            setenv("KLLM_STREAM", "12", 1);
            r = rt_new(path, 128);
            unsetenv("KLLM_STREAM");
            if (!r) {
                printf("FAIL runtime streamed load: %s\n", rt_last_error());
                fails++;
            } else {
                int nids2 = rt_encode(r, "The capital of France is", ids, 64);
                int streamed[6];
                check(nids2 == nids && rt_prefill(r, ids, nids2) == 0,
                      "runtime streamed prefill");
                for (int i = 0; i < 6; i++) {
                    streamed[i] = rt_greedy(r);
                    if (rt_feed(r, streamed[i])) break;
                }
                check(memcmp(plain, streamed, sizeof plain) == 0,
                      "runtime streamed greedy tokens match the resident run");
                rt_free(r);
            }
        }
    }
    printf(fails ? "test_stream: %d FAILED\n" : "test_stream: all checks passed\n", fails);
    return fails ? 1 : 0;
}
