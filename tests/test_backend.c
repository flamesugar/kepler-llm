// test_backend.c — backend selection without a model or a GPU.
#include "kl_backend.h"

#include <stdio.h>
#include <string.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

int main(void) {
    ok(strcmp(kl_backend_name(kl_backend_for(0, 0)), "cpu") == 0,
       "no GPU weights selects the CPU backend");
    ok(strcmp(kl_backend_name(kl_backend_for(0, 4)), "cpu") == 0,
       "partial split without GPU weights still selects CPU");
    ok(strcmp(kl_backend_name(kl_backend_for(1, 0)), "cuda") == 0,
       "fully resident GPU selects the CUDA backend");
    ok(strcmp(kl_backend_name(kl_backend_for(1, 4)), "hybrid") == 0,
       "CPU prefix + GPU suffix selects the hybrid backend");
    ok(kl_backend_for(0, 0) != kl_backend_for(1, 0),
       "backends are distinct tables");
    ok(kl_backend_for(1, 0) == kl_backend_for(1, 0),
       "selection is stable");
    ok(strcmp(kl_backend_name(NULL), "none") == 0,
       "NULL backend reports none");

    printf("\nbackend: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
