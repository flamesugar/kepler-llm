// test_paged_guards — feature intersections around the phase-1 paged KV path.
//
// Live model test: checks that KLLM_PAGED=1 is accepted only for the full
// resident q8/q8 plan, that every unsupported KV/plan falls back to the dense
// state (same greedy tokens and state accounting), and that the paged path
// explicitly rejects speculative drafts, snapshots/restores and keeps two
// sessions on one shared RtModel isolated.
#include "runtime.h"
#include "gpu_batch.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails;
static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static void clear_env(void) {
    const char *names[] = {
        "KLLM_PAGED", "KLLM_PAGED_F32", "KLLM_KV_K", "KLLM_KV_V",
        "KLLM_SPEC", "KLLM_STREAM", "KLLM_GPU_LAYERS", "KLLM_DEVICES",
        "KLLM_SPLIT", "KLLM_CPU", "KLLM_NO_STREAM", "KLLM_NOGRAPH",
    };
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        unsetenv(names[i]);
}

typedef struct {
    int tokens[6];
    int paged;
    size_t state_bytes;
    int rc;
} Run;

// Load the model under the current environment, prefill a tiny prompt and
// decode `steps` greedy tokens.
static Run run_case(const char *model, int steps) {
    Run out;
    memset(&out, 0, sizeof out);
    RtModel *m = rt_model_load(model, 512);
    if (!m) { printf("FAIL load: %s\n", rt_last_error()); out.rc = -1; return out; }
    Runtime *rt = rt_session_new_ctx(m, 512);
    if (!rt) {
        printf("FAIL session: %s\n", rt_last_error());
        rt_model_free(m);
        out.rc = -1;
        return out;
    }
    out.paged = rt_paged_active(rt);
    out.state_bytes = rt_model_state_bytes(m, 512);
    int ids[128];
    int n = rt_encode(rt, "The capital of France is", ids, 128);
    if (n <= 0 || rt_prefill(rt, ids, n)) {
        printf("FAIL prefill: %s\n", rt_last_error());
        out.rc = -1;
    } else {
        for (int i = 0; i < steps; i++) {
            int tok = rt_greedy(rt);
            if (tok < 0) { printf("FAIL greedy: %s\n", rt_last_error()); out.rc = -1; break; }
            out.tokens[i] = tok;
            if (rt_feed(rt, tok)) { printf("FAIL feed: %s\n", rt_last_error()); out.rc = -1; break; }
        }
    }
    rt_session_free(rt);
    rt_model_free(m);
    return out;
}

static int tokens_equal(const Run *a, const Run *b, int steps) {
    return a->rc == 0 && b->rc == 0 &&
           memcmp(a->tokens, b->tokens, (size_t)steps * sizeof a->tokens[0]) == 0;
}

// q8/q8 resident plan + spec/snapshot guards + two sessions on one model.
static void default_guards(const char *model) {
    clear_env();
    RtModel *m = rt_model_load(model, 512);
    if (!m) { printf("FAIL default load: %s\n", rt_last_error()); fails++; return; }
    Runtime *d = rt_session_new_ctx(m, 512);
    check(d != NULL, "dense session created on shared model");
    if (!d) { rt_model_free(m); return; }
    check(!rt_paged_active(d), "dense default session is not paged");

    int ids[128];
    int n = rt_encode(d, "The capital of France is", ids, 128);
    check(n > 0 && rt_prefill(d, ids, n) == 0, "dense session prefills");
    RtSnap *dsnap = rt_snapshot(d);
    check(dsnap != NULL, "dense session captures a snapshot");

    // Paged session with KLLM_SPEC requested: the index must stay off and
    // draft verification must be refused without touching position/history.
    setenv("KLLM_PAGED", "1", 1);
    setenv("KLLM_SPEC", "ngram", 1);
    Runtime *p = rt_session_new_ctx(m, 512);
    check(p != NULL, "paged session created on shared model");
    if (p) {
        check(rt_paged_active(p), "KLLM_PAGED=1 activates paged KV for q8/q8 resident plan");
        check(!rt_spec_active(p), "paged session ignores KLLM_SPEC=ngram");
        check(rt_prefill(p, ids, n) == 0, "paged session prefills");
        int pos0 = rt_pos(p), nh0 = 0;
        const int *h0 = rt_hist(p, &nh0);
        int *hcopy = nh0 > 0 ? malloc((size_t)nh0 * sizeof *hcopy) : NULL;
        if (hcopy) memcpy(hcopy, h0, (size_t)nh0 * sizeof *hcopy);
        int draft[2] = { ids[0], ids[1] }, bonus = -1;
        int vr = rt_verify_draft(p, draft, 2, &bonus);
        int nh1 = 0;
        const int *h1 = rt_hist(p, &nh1);
        check(vr < 0, "paged verify_draft is refused");
        check(rt_pos(p) == pos0 && nh1 == nh0 &&
              (!hcopy || memcmp(h1, hcopy, (size_t)nh0 * sizeof *hcopy) == 0),
              "refused draft leaves paged position/history unchanged");

        check(rt_snapshot(p) == NULL, "paged snapshot returns NULL");
        int rr = rt_restore(p, dsnap);
        check(rr != 0, "dense snapshot restore is refused on a paged session");
        nh1 = 0;
        h1 = rt_hist(p, &nh1);
        check(rt_pos(p) == pos0 && nh1 == nh0 &&
              (!hcopy || memcmp(h1, hcopy, (size_t)nh0 * sizeof *hcopy) == 0),
              "refused restore leaves paged position/history unchanged");
        check(rt_kv_bytes_per_token(p) == rt_kv_bytes_per_token(d),
              "paged q8 and dense q8 KV bytes per token agree");
        free(hcopy);

        // Fork/batch runtime guards: only paged sessions on one shared
        // model/arena can fork or batch; bad requests fail without state changes.
        check(rt_session_fork(NULL) == NULL && rt_session_fork(d) == NULL,
              "fork rejects NULL and dense sessions");
        Runtime *mix[2] = { p, d };
        Runtime *only_p[1] = { p };
        Runtime *bad_null[2] = { p, NULL };
        RtBatch *one = rt_batch_new(only_p, 1);
        int bpos = rt_pos(p);
        check(rt_batch_new(NULL, 1) == NULL && rt_batch_new(only_p, 0) == NULL &&
              rt_batch_new(only_p, GPU_PAGED_BATCH_MAX + 1) == NULL &&
              rt_batch_new(mix, 2) == NULL && rt_batch_new(bad_null, 2) == NULL,
              "batch rejects invalid sizes, dense/mixed rows and NULL rows");
        check(one != NULL && rt_batch_size(one) == 1 && rt_batch_size(NULL) == 0,
              "batch accepts a single paged session");
        int bad1[1] = { -1 }, bad2[1] = { rt_n_vocab(p) };
        check(rt_batch_feed(NULL, ids, 1, NULL, NULL) == -1 &&
              one && rt_batch_feed(one, bad1, 1, NULL, NULL) == -1 &&
              rt_batch_feed(one, bad2, 1, NULL, NULL) == -1 &&
              rt_batch_feed(one, ids, 1, NULL, NULL) == -1 &&
              rt_pos(p) == bpos,
              "batch feed rejects invalid tokens/outputs without advancing pos");
        rt_batch_free(one);

        // Both sessions share one weights handle; interleave their decode and
        // require identical greedy continuations.
        rt_reset(d);
        rt_reset(p);
        check(rt_prefill(d, ids, n) == 0 && rt_prefill(p, ids, n) == 0,
              "dense and paged sessions reset and refill");
        int same = 1;
        for (int i = 0; i < 6; i++) {
            int td = rt_greedy(d), tp = rt_greedy(p);
            if (td != tp) same = 0;
            if (td < 0 || tp < 0 || rt_feed(d, td) || rt_feed(p, tp)) same = 0;
        }
        check(same, "interleaved dense/paged sessions on one model agree");
        rt_session_free(p);
    }
    unsetenv("KLLM_SPEC");
    unsetenv("KLLM_PAGED");
    rt_snapshot_free(dsnap);
    rt_session_free(d);
    rt_model_free(m);
}

static void fallback_cases(const char *model) {
    // q6 K + q8 V: paged must be off and output must match the same dense plan.
    clear_env();
    setenv("KLLM_KV_K", "3", 1);
    setenv("KLLM_KV_V", "1", 1);
    setenv("KLLM_PAGED", "1", 1);
    Run q6p = run_case(model, 4);
    check(q6p.rc == 0 && !q6p.paged, "KLLM_PAGED is ignored with q6/q8 KV");
    unsetenv("KLLM_PAGED");
    Run q6d = run_case(model, 4);
    check(tokens_equal(&q6p, &q6d, 4),
          "q6/q8 paged-request fallback matches the dense q6/q8 tokens");

    // f16 (even with PAGED_F32) and q4 V stay dense and match dense refs.
    clear_env();
    setenv("KLLM_KV_K", "0", 1);
    setenv("KLLM_KV_V", "0", 1);
    setenv("KLLM_PAGED", "1", 1);
    setenv("KLLM_PAGED_F32", "1", 1);
    Run f16p = run_case(model, 2);
    check(f16p.rc == 0 && !f16p.paged,
          "KLLM_PAGED_F32 does not enable paged KV for f16");
    clear_env();
    setenv("KLLM_KV_K", "0", 1);
    setenv("KLLM_KV_V", "0", 1);
    Run f16d = run_case(model, 2);
    check(tokens_equal(&f16p, &f16d, 2),
          "f16 paged-request fallback matches the dense f16 tokens");

    clear_env();
    setenv("KLLM_KV_K", "1", 1);
    setenv("KLLM_KV_V", "2", 1);
    setenv("KLLM_PAGED", "1", 1);
    Run q4p = run_case(model, 2);
    check(q4p.rc == 0 && !q4p.paged, "KLLM_PAGED is ignored with q4 V KV");
    clear_env();
    setenv("KLLM_KV_K", "1", 1);
    setenv("KLLM_KV_V", "2", 1);
    Run q4d = run_case(model, 2);
    check(tokens_equal(&q4p, &q4d, 2),
          "q4 V paged-request fallback matches the dense q4 tokens");

    // Streamed plan: fallback tokens and state accounting match dense stream.
    clear_env();
    setenv("KLLM_STREAM", "12", 1);
    setenv("KLLM_PAGED", "1", 1);
    Run sp = run_case(model, 4);
    check(sp.rc == 0 && !sp.paged, "KLLM_PAGED is ignored on a streamed plan");
    unsetenv("KLLM_PAGED");
    Run sd = run_case(model, 4);
    check(tokens_equal(&sp, &sd, 4),
          "streamed paged-request fallback matches the dense stream tokens");
    check(sp.state_bytes == sd.state_bytes,
          "streamed fallback accounts dense state bytes, not paged pools");

    // Partial offload and layer split reject paged in every stage and still
    // match the same dense plan without KLLM_PAGED.
    clear_env();
    setenv("KLLM_GPU_LAYERS", "8", 1);
    setenv("KLLM_PAGED", "1", 1);
    Run part = run_case(model, 2);
    check(part.rc == 0 && !part.paged, "KLLM_PAGED is ignored with partial offload");
    clear_env();
    setenv("KLLM_GPU_LAYERS", "8", 1);
    Run partd = run_case(model, 2);
    check(tokens_equal(&part, &partd, 2),
          "partial offload paged-request fallback matches dense tokens");

    clear_env();
    setenv("KLLM_DEVICES", "0,0", 1);
    setenv("KLLM_SPLIT", "12", 1);
    setenv("KLLM_PAGED", "1", 1);
    Run split = run_case(model, 2);
    check(split.rc == 0 && !split.paged, "KLLM_PAGED is ignored with layer split");
    clear_env();
    setenv("KLLM_DEVICES", "0,0", 1);
    setenv("KLLM_SPLIT", "12", 1);
    Run splitd = run_case(model, 2);
    check(tokens_equal(&split, &splitd, 2),
          "layer split paged-request fallback matches dense tokens");

    clear_env();
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : getenv("KLLM_MODEL");
    if (!model || !*model) {
        printf("test_paged_guards: SKIP (no model path)\n");
        return 0;
    }
    if (access(model, R_OK) != 0) {
        printf("test_paged_guards: SKIP (no model at %s)\n", model);
        return 0;
    }
    default_guards(model);
    fallback_cases(model);
    printf(fails ? "test_paged_guards: %d FAILED\n"
                 : "test_paged_guards: all checks passed\n", fails);
    return fails ? 1 : 0;
}
