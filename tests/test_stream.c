// test_stream.c — host-RAM layer streaming must match the fully resident run.
//
// The resident weights handle produces reference logits for a short sequence.
// A second handle keeps only the first half of the layers in VRAM and streams
// the rest from the model's host weight buffers into two VRAM slots; after
// batched prefill and per-token decode its logits must match the resident
// reference bit for bit (same kernels, same bytes, only the copy timing
// differs). A third handle streams every layer (no resident prefix). Also
// checks that the streaming path actually copied bytes and kept the per-layer
// host sources in place (no duplicate slabs).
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

// Runtime load-plan probe shared by the environment-priority cases.
typedef struct {
    int ok;
    int stream_from;
    int gpu_active;
    int ntok;
    int tokens[8];
} RtRun;

static void clear_plan_env(void) {
    const char *names[] = {
        "KLLM_CPU", "KLLM_DEVICES", "KLLM_SPLIT", "KLLM_GPU_LAYERS",
        "KLLM_STREAM", "KLLM_NO_STREAM", "KLLM_GPU_CORE_OFF",
    };
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        unsetenv(names[i]);
}

static RtRun rt_run_plan(const char *path, int ntok) {
    RtRun out;
    memset(&out, 0, sizeof out);
    out.stream_from = -1;
    RtModel *m = rt_model_load(path, 128);
    if (!m) {
        printf("FAIL runtime load: %s\n", rt_last_error());
        return out;
    }
    out.stream_from = rt_model_stream_from(m);
    out.gpu_active = rt_model_gpu_active(m);
    Runtime *r = rt_session_new_ctx(m, 128);
    if (!r) {
        printf("FAIL runtime session: %s\n", rt_last_error());
        rt_model_free(m);
        return out;
    }
    int ids[64];
    int nids = rt_encode(r, "The capital of France is", ids, 64);
    int ok = nids > 0 && rt_prefill(r, ids, nids) == 0;
    if (!ok) printf("FAIL runtime prefill: %s\n", rt_last_error());
    out.ntok = ntok;
    for (int i = 0; ok && i < ntok; i++) {
        int tok = rt_greedy(r);
        if (tok < 0) {
            printf("FAIL runtime greedy: %s\n", rt_last_error());
            ok = 0;
            break;
        }
        out.tokens[i] = tok;
        if (i + 1 < ntok && rt_feed(r, tok)) {
            printf("FAIL runtime feed: %s\n", rt_last_error());
            ok = 0;
            break;
        }
    }
    rt_session_free(r);
    rt_model_free(m);
    out.ok = ok;
    return out;
}

static int same_tokens(const RtRun *a, const RtRun *b) {
    return a->ok && b->ok && a->ntok == b->ntok &&
           memcmp(a->tokens, b->tokens, (size_t)a->ntok * sizeof a->tokens[0]) == 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    if (access(path, R_OK)) { printf("  SKIP (no model at %s)\n", path); return 0; }
    if (gpu_init()) { printf("  SKIP (no GPU: %s)\n", gpu_last_error()); return 0; }
    // Both handles use the same model handle: the resident one uploads from
    // the host copies, the streamed one reuses them as its copy source.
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
            printf("     [%s] stream_from=%d slot=%.1f MB streamed=%.1f MB copies=%llu moved=%.1f MB maxdiff=%.3g\n",
                   label, g->stream_from, g->stream_slot_bytes / 1048576.0,
                   slab_mb,
                   g->stream_copies, g->stream_bytes_moved / 1048576.0, worst);
            // The planner's per-layer slot estimate must mirror the packer
            // exactly; the loader sizes the VRAM slots from it.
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
                check(plan_ok, "every layer reports a streamable slot size");
                check(planned == actual,
                      "planned slot bytes match the streamed layer layout");
            }
            check(g->streamed && g->stream_from == resident, "handle is in streaming mode");
            check(g->max_k >= (m.hp.n_ff > m.hp.n_embd ? m.hp.n_ff : m.hp.n_embd) &&
                  g->max_m >= m.hp.n_vocab,
                  "scratch buffers cover the streamed layer shapes");
            check(g->stream_slot_bytes > 0 && g->stream_copies >= (unsigned long long)(nl - resident),
                  "streamed layers were copied through the VRAM slots");
            check(g->stream_bytes_moved >= g->stream_slot_bytes, "copy traffic covers a slot pack");
            if (resident < nl)
                check(g->stream_items_n[resident] > 0,
                      "streamed layer reads its host weights directly");
        }
        if (st) qw_state_free(st, &m);
        if (s) qw_gpu_state_free(s);
        qw_gpu_free(g);
    }

    for (int i = 0; i < tail; i++) free(ref[i]);
    qw_free(&m);

    // 3) End to end through the runtime: load-plan environment priority and
    //    the streamed handle's greedy continuation vs the resident run.
    {
        const int want_res = 12 < nl ? 12 : nl;
        clear_plan_env();
        RtRun base = rt_run_plan(path, 4);
        check(base.ok, "runtime resident baseline prefill and decode");
        check(base.stream_from == -1, "runtime baseline is not streamed");

        setenv("KLLM_STREAM", "12", 1);
        RtRun st = rt_run_plan(path, 4);
        check(st.ok && st.stream_from == want_res,
              "KLLM_STREAM selects the streamed runtime plan");
        check(same_tokens(&st, &base),
              "runtime streamed greedy tokens match the resident run");

        // Explicit KLLM_STREAM outranks KLLM_GPU_LAYERS.
        clear_plan_env();
        setenv("KLLM_STREAM", "12", 1);
        setenv("KLLM_GPU_LAYERS", "4", 1);
        RtRun prio = rt_run_plan(path, 4);
        check(prio.ok && prio.stream_from == want_res,
              "KLLM_STREAM wins over KLLM_GPU_LAYERS at runtime");
        check(same_tokens(&prio, &base),
              "priority streamed tokens match the resident run");

        // KLLM_NO_STREAM only disables the automatic path: an explicit
        // stream plan still runs.
        clear_plan_env();
        setenv("KLLM_STREAM", "12", 1);
        setenv("KLLM_NO_STREAM", "1", 1);
        RtRun ns = rt_run_plan(path, 4);
        check(ns.ok && ns.stream_from == want_res,
              "KLLM_NO_STREAM does not disable explicit KLLM_STREAM");
        check(same_tokens(&ns, &base),
              "explicit stream with KLLM_NO_STREAM matches resident tokens");

        // KLLM_GPU_LAYERS=0 disables the GPU path even with KLLM_STREAM set.
        clear_plan_env();
        setenv("KLLM_STREAM", "12", 1);
        setenv("KLLM_GPU_LAYERS", "0", 1);
        RtRun zero = rt_run_plan(path, 0);
        check(zero.ok && !zero.gpu_active && zero.stream_from == -1,
              "KLLM_GPU_LAYERS=0 wins over KLLM_STREAM and runs on CPU");

        // KLLM_CPU wins over every GPU selector.
        clear_plan_env();
        setenv("KLLM_CPU", "1", 1);
        setenv("KLLM_STREAM", "12", 1);
        setenv("KLLM_GPU_LAYERS", "4", 1);
        RtRun cpu = rt_run_plan(path, 0);
        check(cpu.ok && !cpu.gpu_active && cpu.stream_from == -1,
              "KLLM_CPU=1 wins over KLLM_STREAM and KLLM_GPU_LAYERS");

        // Explicit partial offload and device-split plans stay selectable.
        clear_plan_env();
        setenv("KLLM_GPU_LAYERS", "4", 1);
        RtRun part = rt_run_plan(path, 2);
        check(part.ok && part.gpu_active && part.stream_from == -1,
              "KLLM_GPU_LAYERS=4 selects partial offload");

        clear_plan_env();
        char cutenv[32];
        snprintf(cutenv, sizeof cutenv, "%d", nl / 2 > 0 ? nl / 2 : 1);
        setenv("KLLM_DEVICES", "0,0", 1);
        setenv("KLLM_SPLIT", cutenv, 1);
        setenv("KLLM_STREAM", "12", 1);
        setenv("KLLM_GPU_LAYERS", "4", 1);
        RtRun split = rt_run_plan(path, 4);
        check(split.ok && split.stream_from == -1,
              "KLLM_DEVICES wins over KLLM_STREAM and KLLM_GPU_LAYERS");
        check(split.ok && same_tokens(&split, &base),
              "priority layer-split tokens match the resident run");
        clear_plan_env();
    }
    printf(fails ? "test_stream: %d FAILED\n" : "test_stream: all checks passed\n", fails);
    return fails ? 1 : 0;
}
