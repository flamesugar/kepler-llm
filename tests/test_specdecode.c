// test_specdecode — greedy n-gram draft verification against the live model.
//
// A reference session generates the model's own greedy continuation. On a
// fresh session with the same prompt, rt_verify_draft() is asked to verify
// drafts built from that continuation: a full-match draft must accept every
// token and predict the next one, a draft with a wrong token must accept the
// matching prefix, roll the rejected tail back and continue identically to
// the reference, and a wrong first token must leave the state untouched.
#include "runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static int make_prompt(Runtime *rt, const char *text, int **ids_out, int *n_out) {
    int *ids = malloc(256 * sizeof *ids);
    if (!ids) return -1;
    int n = rt_encode(rt, text, ids, 256);
    if (n <= 0) { free(ids); return -1; }
    *ids_out = ids; *n_out = n;
    return 0;
}

// Reference greedy continuation from the current state, without disturbing it.
static int ref_tokens(const char *path, const char *prompt, int n, int *out) {
    Runtime *r = rt_new(path, 256);
    if (!r) return -1;
    int *ids = NULL, nids = 0;
    if (make_prompt(r, prompt, &ids, &nids)) { rt_free(r); return -1; }
    int rc = rt_prefill(r, ids, nids);
    free(ids);
    if (rc) { rt_free(r); return -1; }
    for (int i = 0; i < n; i++) {
        out[i] = rt_greedy(r);
        if (rt_feed(r, out[i])) { rt_free(r); return -1; }
    }
    rt_free(r);
    return 0;
}

static int one_phase(const char *label, const char *path, const char *prompt,
                     const int *ref) {
    int before = fails;
    RtModel *m = rt_model_load(path, 256);
    if (!m) {
        printf("FAIL %s: load failed: %s\n", label, rt_last_error());
        fails++;
        return -1;
    }
    printf("     [%s] backend: %s\n", label,
           rt_model_gpu_active(m) ? "gpu/hybrid" : "cpu");
    Runtime *rt = rt_session_new(m);
    if (!rt) { rt_model_free(m); fails++; return -1; }
    int *ids = NULL, nids = 0;
    if (make_prompt(rt, prompt, &ids, &nids) || rt_prefill(rt, ids, nids)) {
        printf("FAIL %s: prompt prefill\n", label);
        fails++;
        free(ids); rt_session_free(rt); rt_model_free(m);
        return -1;
    }
    free(ids);
    int base_pos = rt_pos(rt);

    // 1) Wrong first token: no state change at all.
    int wrong = ref[0] == 0 ? 1 : ref[0] - 1;
    int bonus = -1;
    int acc = rt_verify_draft(rt, &wrong, 1, &bonus);
    check(acc == 0 && bonus == ref[0] && rt_pos(rt) == base_pos &&
          rt_greedy(rt) == ref[0],
          "wrong first draft token is rejected with no state change");

    // 2) Full match of 4 tokens: all accepted, bonus is the fifth reference
    //    token, and continuing from the accepted state reproduces it.
    acc = rt_verify_draft(rt, ref, 4, &bonus);
    check(acc == 4 && bonus == ref[4],
          "four matching draft tokens are all accepted");
    check(rt_pos(rt) == base_pos + 4 && rt_greedy(rt) == ref[4],
          "state after full acceptance predicts the reference bonus token");

    // 2b) Long draft crossing the 8-row batched LM-head chunk (GPU path).
    //     Current state predicts ref[4]; a 17-token draft keeps matching.
    if (rt_model_gpu_active(m)) {
        int d17[17];
        for (int i = 0; i < 17; i++) d17[i] = ref[4 + i];
        bonus = -1;
        acc = rt_verify_draft(rt, d17, 17, &bonus);
        check(acc == 17 && bonus == ref[21] &&
              rt_pos(rt) == base_pos + 21 && rt_greedy(rt) == ref[21],
              "17-token draft crosses the batched head chunk");
    }

    // 3) Partial acceptance on a fresh session: two correct, then wrong.
    Runtime *rt2 = rt_session_new(m);
    int *p2 = NULL, np2 = 0;
    if (!rt2 || make_prompt(rt2, prompt, &p2, &np2) ||
        rt_prefill(rt2, p2, np2)) {
        printf("FAIL %s: second session\n", label);
        fails++;
        free(p2);
    } else {
        free(p2);
        int draft[4] = { ref[0], ref[1], ref[2] == 0 ? 1 : ref[2] - 1, ref[3] };
        bonus = -1;
        acc = rt_verify_draft(rt2, draft, 4, &bonus);
        check(acc == 2 && bonus == ref[2] &&
              rt_pos(rt2) == base_pos + 2,
              "partial draft accepts the matching prefix and rolls back the tail");
        int hn = 0;
        const int *hist = rt_hist(rt2, &hn);
        int tail_ok = hn == base_pos + 2;
        if (tail_ok)
            for (int i = 0; i < 2; i++)
                if (hist[base_pos + i] != ref[i]) tail_ok = 0;
        check(tail_ok, "history contains exactly the accepted prefix");
        // Feed the bonus and regenerate the next reference token.
        check(rt_feed(rt2, bonus) == 0 && rt_greedy(rt2) == ref[3],
              "after partial acceptance the model continues like the reference");
        // Draft of length 1 after an advanced state.
        int d1[1] = { ref[3] };
        // ref[3] is the token predicted now; verify accepts it and predicts
        // ref[4] (the next token on the reference path).
        bonus = -1;
        acc = rt_verify_draft(rt2, d1, 1, &bonus);
        check(acc == 1 && bonus == ref[4],
              "single-token draft after rollback matches the reference");
        // A draft token that diverges mid-way from the current state.
        int wrong2[2] = { ref[4], ref[5] == 0 ? 1 : ref[5] - 1 };
        bonus = -1;
        acc = rt_verify_draft(rt2, wrong2, 2, &bonus);
        check(acc == 1 && bonus == ref[5],
              "mid-draft mismatch accepts its matching prefix and predicts the correction");
        rt_session_free(rt2);
    }
    rt_session_free(rt);
    rt_model_free(m);
    return fails == before ? 0 : -1;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : getenv("KLLM_TEST_MODEL");
    if (!model || !*model) return 2;
    const char *prompt = "The capital of France is";
    int ref[22];
    if (ref_tokens(model, prompt, 22, ref)) {
        printf("FAIL reference generation\n");
        return 1;
    }
    one_phase("active", model, prompt, ref);

    // If the active run used CUDA, also exercise the sequential fallback with
    // the CPU backend forced, so both verification paths are covered here.
    int gpu = 0;
    {
        RtModel *m = rt_model_load(model, 64);
        if (m) { gpu = rt_model_gpu_active(m); rt_model_free(m); }
    }
    if (gpu) {
        setenv("KLLM_CPU", "1", 1);
        int refcpu[12];
        if (ref_tokens(model, prompt, 12, refcpu)) {
            printf("FAIL CPU reference generation\n");
            fails++;
        } else {
            one_phase("cpu", model, prompt, refcpu);
        }
        unsetenv("KLLM_CPU");
    }
    printf(fails ? "test_specdecode: %d FAILED\n"
                 : "test_specdecode: all checks passed\n", fails);
    return fails ? 1 : 0;
}
