// test_launch — per-shape launch plan cache loading and cache path naming.
// No GPU is required: the parser and path helpers do not create a context.
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails;
static void check(int ok, const char *what) {
    printf("%-58s %s\n", what, ok ? "OK" : "FAIL");
    if (!ok) fails++;
}

static void put(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    fputs(text, f);
    fclose(f);
}

int main(void) {
    char tmpl[] = "/tmp/test_launch_XXXXXX";
    char *dir = mkdtemp(tmpl);
    check(dir != NULL, "temp dir");
    if (!dir) return 1;

    // Path naming: device name is sanitised, XDG_CACHE_HOME wins, HOME is the
    // fallback and the file carries gpu, driver and sm.
    char path[1024];
    setenv("XDG_CACHE_HOME", dir, 1);
    unsetenv("KLLM_AUTOTUNE_FILE");
    check(gpu_autotune_cache_path(path, sizeof path, "GeForce GT 740M", 12345, 30) == 0,
          "cache path: formats");
    char want[1200];
    snprintf(want, sizeof want, "%s/kepler/autotune-GeForce_GT_740M-12345-30.json", dir);
    check(!strcmp(path, want), "cache path: XDG + sanitised gpu/driver/sm");
    check(gpu_autotune_cache_path(path, sizeof path, "a/b:c", 0, 86) == 0 &&
          strstr(path, "autotune-a_b_c-0-86.json") != NULL,
          "cache path: punctuation becomes underscore");
    unsetenv("XDG_CACHE_HOME");
    setenv("HOME", dir, 1);
    check(gpu_autotune_cache_path(path, sizeof path, "Card", 1, 61) == 0 &&
          !strncmp(path, dir, strlen(dir)) &&
          strstr(path, "/.cache/kepler/autotune-Card-1-61.json") != NULL,
          "cache path: HOME fallback");
    setenv("XDG_CACHE_HOME", dir, 1);

    char fpath[1200];
    snprintf(fpath, sizeof fpath, "%s/cache.json", dir);
    const char *good =
        "{\n"
        "  \"sm\": 30, \"gpu\": \"GeForce GT 740M\", \"driver\": 12345,\n"
        "  \"rules\": [\n"
        "    {\"fmt\": \"Q6_K\", \"M\": 248320, \"K\": 1024, \"R\": 8, \"W\": 2},\n"
        "    {\"fmt\": \"Q4_K\", \"M\": 1024, \"K\": 3584, \"R\": 4, \"W\": 8}\n"
        "  ]\n"
        "}\n";
    put(fpath, good);
    gpu_clear_shapes();
    int n = gpu_load_launch_cache(fpath, 30, 12345);
    int R = 0, W = 0;
    const char *src = gpu_shape_cfg(QF_Q6K, 248320, 1024, &R, &W);
    check(n == 2, "cache: two rules applied");
    check(src && !strcmp(src, "tuned") && R == 8 && W == 2,
          "cache: overrides per-shape Q6_K geometry");
    check(gpu_shape_cfg(QF_Q4K, 1024, 3584, &R, &W) != NULL && R == 4 && W == 8,
          "cache: second rule present");

    check(gpu_load_launch_cache(fpath, 50, 12345) < 0, "cache: wrong sm rejected");
    check(gpu_load_launch_cache(fpath, 30, 999) < 0, "cache: wrong driver rejected");
    check(gpu_load_launch_cache("/no/such/autotune.json", 30, 12345) < 0,
          "cache: missing file rejected");

    put(fpath, "{\"sm\": 30, \"driver\": 12345, \"rules\": [{\"fmt\": \"Q6_K\", \"M\": 1, \"K\": 2, \"R\": 4, \"W\": 4}");
    gpu_clear_shapes();
    check(gpu_load_launch_cache(fpath, 30, 12345) < 0 &&
          gpu_shape_cfg(QF_Q6K, 1, 2, &R, &W) == NULL,
          "cache: truncated JSON rejected without partial rules");

    put(fpath, "{\"sm\": 30, \"rules\": [{\"fmt\": \"BOGUS\", \"M\": 1, \"K\": 2, \"R\": 4, \"W\": 4},"
               "{\"fmt\": \"Q6_K\", \"M\": 1, \"K\": 2, \"R\": 99, \"W\": 4}]}");
    gpu_clear_shapes();
    check(gpu_load_launch_cache(fpath, 30, 12345) == 0, "cache: invalid rules skipped");

    // KLLM_AUTOTUNE_FILE lets a caller point gpu_apply_launch_plan at a cache
    // without touching the XDG path; KLLM_LAUNCH_PLAN=off keeps the built-in
    // table out of the way so the rule can only come from the cache.
    int sm = 0, drv = gpu_driver_version();
    if (gpu_init() != 0) sm = 0;
    else gpu_device_caps(&sm, NULL);
    char custom[1200];
    snprintf(custom, sizeof custom, "%s/custom.json", dir);
    char jb[512];
    snprintf(jb, sizeof jb,
             "{\"sm\": %d, \"driver\": %d, \"rules\": [{\"fmt\": \"Q6_K\", "
             "\"M\": 512, \"K\": 1024, \"R\": 8, \"W\": 2}]}",
             sm ? sm : 30, drv);
    put(custom, jb);
    setenv("KLLM_AUTOTUNE_FILE", custom, 1);
    setenv("KLLM_LAUNCH_PLAN", "off", 1);
    unsetenv("KLLM_AUTOTUNE");
    gpu_clear_shapes();
    int an = gpu_apply_launch_plan();
    check(an == 1 && gpu_shape_cfg(QF_Q6K, 512, 1024, &R, &W) != NULL &&
          R == 8 && W == 2, "apply: custom autotune file is applied");
    setenv("KLLM_AUTOTUNE", "off", 1);
    gpu_clear_shapes();
    check(gpu_apply_launch_plan() == 0 &&
          gpu_shape_cfg(QF_Q6K, 512, 1024, &R, &W) == NULL,
          "apply: KLLM_AUTOTUNE=off disables cache");
    unsetenv("KLLM_AUTOTUNE_FILE");
    unsetenv("KLLM_LAUNCH_PLAN");
    unsetenv("KLLM_AUTOTUNE");

    printf("\n%s (%d failures)\n", fails ? "launch: FAILED" : "launch: passed", fails);
    return fails ? 1 : 0;
}
