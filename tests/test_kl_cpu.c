// test_kl_cpu.c — load the model and run the public API entirely on the CPU
// backend (no GPU weights, no CUDA context). This is the "model and session
// without a GPU" path behind kl_model_opts.use_gpu = 0.
#include "kepler.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static int on_token(void *ud, int id, const char *piece, int stop) {
    int *n = ud;
    (void)id;
    if (!piece) return 1;
    (*n)++;
    return (*n >= 4 || stop) ? 1 : 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
                                : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    if (access(path, R_OK)) { printf("  SKIP (no model at %s)\n", path); return 0; }

    kl_model_opts mo;
    kl_model_opts_default(&mo);
    mo.use_gpu = 0;
    mo.n_ctx = 512;
    kl_error err;
    kl_error_init(&err);
    kl_model *m = NULL;
    if (kl_model_load(path, &mo, &m, &err) != KL_OK) {
        printf("  FAIL load: %s\n", err.msg);
        return 1;
    }
    ok(kl_model_on_gpu(m) == 0, "model reports the CPU path");

    kl_session *a = NULL, *b = NULL;
    kl_error_init(&err);
    if (kl_session_new(m, NULL, &a, &err) != KL_OK) {
        printf("  FAIL session a: %s\n", err.msg);
        return 1;
    }
    if (kl_session_new(m, NULL, &b, &err) != KL_OK) {
        printf("  FAIL session b: %s\n", err.msg);
        return 1;
    }
    ok(strcmp(kl_session_backend(a), "cpu") == 0, "session backend is cpu");
    ok(kl_session_pos(a) == 0 && kl_session_pos(b) == 0, "fresh sessions start at 0");

    int ids[64], n = 0;
    if (kl_encode(a, "The capital of France is", ids, 64, &n) != KL_OK || n < 2) {
        printf("  FAIL encode n=%d\n", n);
        fails++;
    }
    SampleParams sp;
    sp_defaults(&sp);
    sp.temp = 0;

    int got = 0;
    kl_status rc = kl_generate(a, ids, n, &sp, on_token, &got);
    ok(rc == KL_OK && got == 4, "CPU generate produces tokens");
    ok(kl_session_pos(a) == n + 3, "generated tokens advance the position");
    ok(kl_session_pos(b) == 0, "the other session is untouched");

    // A second session starts from its own empty state.
    got = 0;
    rc = kl_generate(b, ids, n, &sp, on_token, &got);
    ok(rc == KL_OK && got == 4, "second CPU session generates independently");
    ok(kl_session_pos(b) == kl_session_pos(a), "both sessions end at the same position");

    kl_session_set_timeout(a, 1);
    ok(kl_generate(a, ids, n, &sp, NULL, NULL) == KL_ETIMEDOUT,
       "timeout works on the CPU backend");
    kl_session_set_timeout(a, 0);
    kl_session_cancel(a);
    got = 0;
    ok(kl_generate(a, ids, n, &sp, on_token, &got) == KL_OK,
       "cancel flag clears on the next generate");

    kl_session_free(a);
    kl_session_free(b);
    kl_model_unref(m);

    printf("\ncpu backend: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
