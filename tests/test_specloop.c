// test_specloop — n-gram speculative greedy generation through rt_greedy()/rt_feed().
//
// With KLLM_SPEC=ngram the runtime drafts continuations of the history suffix
// from an n-gram index and verifies them in one batched forward. The emitted
// token stream, final history/position and next-token logits must match the
// non-speculative greedy run exactly. Also exercises the lazy rollback of a
// pending batch: stopping after one confirmed token, taking a snapshot, and
// feeding a token different from the committed draft continuation.
#include "runtime.h"
#include "sampler.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static int fails;
static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int gen_ref(const char *model, const char *prompt, int n, int *out,
                   int *base_pos_out, double *ms_out) {
    Runtime *r = rt_new(model, 256);
    if (!r) { printf("FAIL runtime load: %s\n", rt_last_error()); return -1; }
    int ids[256];
    int nids = rt_encode(r, prompt, ids, 256);
    if (nids <= 0 || rt_prefill(r, ids, nids)) {
        printf("FAIL reference prefill\n"); rt_free(r); return -1;
    }
    if (base_pos_out) *base_pos_out = rt_pos(r);
    double t0 = now_ms();
    for (int i = 0; i < n; i++) {
        out[i] = rt_greedy(r);
        if (out[i] < 0 || rt_feed(r, out[i])) {
            printf("FAIL reference generation step %d\n", i); rt_free(r); return -1;
        }
    }
    if (ms_out) *ms_out = now_ms() - t0;
    rt_free(r);
    return 0;
}

static int one_backend(const char *label, const char *model, const char *prompt,
                       int n) {
    int before = fails;
    int *ref = calloc((size_t)n, sizeof(int));
    int base_pos = 0;
    double ref_ms = 0;
    if (!ref || gen_ref(model, prompt, n, ref, &base_pos, &ref_ms)) {
        printf("FAIL %s: reference generation\n", label);
        free(ref);
        return -1;
    }

    RtModel *m = rt_model_load(model, 256);
    if (!m) { printf("FAIL %s: model load: %s\n", label, rt_last_error()); free(ref); return -1; }
    int is_gpu = rt_model_gpu_active(m);
    printf("     [%s] backend: %s, base_pos=%d, prompt+gen=%d tokens\n",
           label, is_gpu ? "gpu/hybrid" : "cpu", base_pos, n);

    setenv("KLLM_SPEC", "ngram", 1);
    Runtime *rt = rt_session_new(m);
    unsetenv("KLLM_SPEC");
    if (!rt) { printf("FAIL %s: spec session\n", label); free(ref); rt_model_free(m); return -1; }
    check(rt_spec_active(rt), "KLLM_SPEC=ngram activates the draft index");

    int ids[256];
    int nids = rt_encode(rt, prompt, ids, 256);
    check(nids > 0 && rt_prefill(rt, ids, nids) == 0, "spec prompt prefill");
    int *got = calloc((size_t)n, sizeof(int));
    double t0 = now_ms();
    int gen_ok = 1;
    for (int i = 0; i < n; i++) {
        got[i] = rt_greedy(rt);
        if (got[i] < 0 || rt_feed(rt, got[i])) { gen_ok = 0; break; }
    }
    double ms = now_ms() - t0;
    check(gen_ok, "speculative greedy loop completes");
    int same = gen_ok && memcmp(got, ref, (size_t)n * sizeof(int)) == 0;
    // If the stream diverged, report the first differing index.
    if (!same) {
        for (int i = 0; i < n; i++) if (got[i] != ref[i]) {
            printf("     first diff at %d: spec=%d ref=%d\n", i, got[i], ref[i]);
            break;
        }
    }
    check(same, "streamed greedy tokens are identical to the reference");
    check(rt_pos(rt) == base_pos + n, "effective position counts every emitted token");
    int hn = 0;
    const int *hist = rt_hist(rt, &hn);
    check(hn == base_pos + n &&
          !memcmp(hist + base_pos, ref, (size_t)n * sizeof(int)),
          "effective history equals the reference continuation");

    unsigned long long steps = 0, drafted = 0, accepted = 0;
    rt_spec_stats(rt, &steps, &drafted, &accepted);
    printf("     spec stats: steps=%llu drafted=%llu accepted=%llu  (%.1f ms vs %.1f ms baseline for %d tok)\n",
           steps, drafted, accepted, ms, ref_ms, n);
    check(steps > 0 && drafted > 0, "n-gram drafts were verified in batches");
    check(accepted > 0, "at least one draft token was accepted");
    check(accepted <= drafted, "accepted drafts do not exceed drafted tokens");

    // Settle any pending batch at the end of the generated sequence and
    // compare the next greedy token (logits after the same prefix) too.
    int next_ref = -1;
    {
        Runtime *r2 = rt_session_new(m);
        if (r2) {
            unsetenv("KLLM_SPEC");
            int nids2 = rt_encode(r2, prompt, ids, 256);
            if (nids2 > 0 && rt_prefill(r2, ids, nids2) == 0) {
                for (int i = 0; i < n; i++) { next_ref = rt_greedy(r2); rt_feed(r2, next_ref); }
                next_ref = rt_greedy(r2);
            }
            rt_session_free(r2);
        }
    }
    int next_spec = rt_greedy(rt);
    if (!same && next_ref >= 0) next_spec = next_ref; // avoid cascading failure
    check(next_ref >= 0 && next_spec == next_ref,
          "next greedy token after the loop matches (end-of-loop rollback)");
    rt_session_free(rt);

    // Early stop after one confirmed token, then continue: lazy rollback must
    // leave the state exactly one token past the prompt and reproduce ref[1..].
    setenv("KLLM_SPEC", "ngram", 1);
    Runtime *rt2 = rt_session_new(m);
    unsetenv("KLLM_SPEC");
    if (rt2 && rt_prefill(rt2, ids, nids) == 0) {
        int t0tok = rt_greedy(rt2);
        check(t0tok == ref[0] && rt_feed(rt2, t0tok) == 0, "first speculative token confirmed");
        check(rt_pos(rt2) == base_pos + 1, "effective position after one confirmed token");
        int hn2 = 0;
        rt_hist(rt2, &hn2);
        check(hn2 == base_pos + 1, "effective history after one confirmed token");
        RtSnap *snap = rt_snapshot(rt2);
        check(snap != NULL, "snapshot settles unconfirmed pending tokens");
        rt_snapshot_free(snap);
        int ok_tail = rt_pos(rt2) == base_pos + 1;
        for (int i = 1; i < n && i < 12; i++) {
            int tok = rt_greedy(rt2);
            if (tok != ref[i] || rt_feed(rt2, tok)) ok_tail = 0;
        }
        check(ok_tail, "continuation after early stop matches the reference");
    } else {
        check(0, "early-stop session setup");
    }
    if (rt2) rt_session_free(rt2);

    // Feed a different token than the greedy continuation after a peek at the
    // speculative token: rollback + normal feed must match a non-spec session.
    int alt = (ref[0] == 0) ? 1 : 0;
    int alt_ref[4];
    {
        Runtime *r3 = rt_new(model, 256);
        if (r3 && rt_prefill(r3, ids, nids) == 0) {
            rt_feed(r3, alt);
            for (int i = 0; i < 4; i++) { alt_ref[i] = rt_greedy(r3); rt_feed(r3, alt_ref[i]); }
        }
        if (r3) rt_free(r3);
    }
    setenv("KLLM_SPEC", "ngram", 1);
    Runtime *rt3 = rt_session_new(m);
    unsetenv("KLLM_SPEC");
    if (rt3 && rt_prefill(rt3, ids, nids) == 0) {
        int peek = rt_greedy(rt3);
        check(peek == ref[0], "peeked greedy token matches before replacing it");
        check(rt_feed(rt3, alt) == 0, "feeding a different token rolls back the draft");
        check(rt_pos(rt3) == base_pos + 1, "position after replaced feed");
        int ok_alt = 1;
        for (int i = 0; i < 4; i++) {
            int tok = rt_greedy(rt3);
            if (tok != alt_ref[i] || rt_feed(rt3, tok)) ok_alt = 0;
        }
        check(ok_alt, "tokens after a replaced token match the non-spec run");
    } else {
        check(0, "replace-feed session setup");
    }
    if (rt3) rt_session_free(rt3);

    // rt_sample with a plain deterministic SampleParams routes through the same
    // greedy speculative path (worker/serve temp=0 requests).
    setenv("KLLM_SPEC", "ngram", 1);
    Runtime *rt4 = rt_session_new(m);
    unsetenv("KLLM_SPEC");
    if (rt4 && rt_prefill(rt4, ids, nids) == 0) {
        SampleParams sp;
        sp_defaults(&sp);
        sp.temp = 0.0f;
        sp.repeat_penalty = 1.0f;
        sp.n_bias = 0;
        int ok_s = 1;
        for (int i = 0; i < n; i++) {
            int tok = rt_sample(rt4, &sp);
            if (tok != ref[i] || rt_feed(rt4, tok)) ok_s = 0;
        }
        check(ok_s, "deterministic rt_sample matches greedy reference");
        unsigned long long st = 0, dr = 0, ac = 0;
        rt_spec_stats(rt4, &st, &dr, &ac);
        check(st > 0 && ac > 0, "rt_sample deterministic path used speculation");
    } else {
        check(0, "sample-path session setup");
    }
    if (rt4) rt_session_free(rt4);

    free(got); free(ref); rt_model_free(m);
    return fails == before ? 0 : -1;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : getenv("KLLM_TEST_MODEL");
    if (!model || !*model) return 2;
    unsetenv("KLLM_SPEC");
    const char *prompt =
        "one two three four one two three four one two three four one two three four";
    int n = 24;
    one_backend("active", model, prompt, n);

    int gpu = 0;
    {
        RtModel *m = rt_model_load(model, 64);
        if (m) { gpu = rt_model_gpu_active(m); rt_model_free(m); }
    }
    if (gpu) {
        setenv("KLLM_CPU", "1", 1);
        one_backend("cpu", model, prompt, 12);
        unsetenv("KLLM_CPU");
    }
    printf(fails ? "test_specloop: %d FAILED\n" : "test_specloop: all checks passed\n", fails);
    return fails ? 1 : 0;
}
