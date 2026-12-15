// test_kl_err.c — argument checking and error text of the public API.
//
// CPU-only: no model, no CUDA. Runs in CI, where the GPU jobs cannot.
#include "kepler.h"
#include <stdio.h>
#include <string.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-56s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

int main(void) {
    kl_error err;
    kl_error_init(&err);
    ok(err.code == KL_OK && err.msg[0] == '\0', "kl_error_init clears");

    kl_model *m = (kl_model *)0x1;
    kl_status rc = kl_model_load("/tmp/kepler-definitely-missing.gguf", NULL, &m, &err);
    ok(rc != KL_OK && m == NULL, "missing model is an error");
    ok(err.code != KL_OK, "error code is set");
    ok(err.msg[0] != '\0', "error message is not empty");
    ok(strstr(err.msg, "kepler-definitely-missing") != NULL, "message names the path");

    ok(kl_model_load(NULL, NULL, &m, &err) == KL_EINVAL, "NULL path is EINVAL");
    ok(kl_model_load("/tmp/x", NULL, NULL, &err) == KL_EINVAL, "NULL out is EINVAL");
    ok(kl_session_new(NULL, NULL, NULL, &err) == KL_EINVAL, "NULL model is EINVAL");

    kl_device_info di;
    ok(kl_device_query(-1, &di, &err) == KL_EINVAL, "negative device index is EINVAL");
    ok(kl_device_query(0, NULL, &err) == KL_EINVAL, "NULL device out is EINVAL");
    kl_caps caps;
    ok(kl_device_caps(-1, &caps, &err) == KL_EINVAL, "caps: negative index is EINVAL");
    ok(kl_device_caps(0, NULL, &err) == KL_EINVAL, "caps: NULL out is EINVAL");
    ok(kl_device_count() >= 0, "device count is never negative");
    if (kl_device_count() == 0)
        ok(kl_device_caps(0, &caps, &err) == KL_EGPU, "caps: no GPU is EGPU");

    // NULL handles must be safe to release.
    kl_model_unref(NULL);
    kl_session_free(NULL);
    kl_session_cancel(NULL);
    kl_session_set_timeout(NULL, 10);
    ok(1, "NULL free/unref/cancel/timeout are no-ops");

    printf("%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
