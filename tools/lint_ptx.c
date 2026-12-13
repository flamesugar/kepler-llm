// lint_ptx.c — assemble/JIT every kernel through the driver before trusting any number.
// Usage: lint_ptx kernels/<files>.ptx  (or a directory)
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>

static int check(const char *path) {
    char err[256] = {0};
    int regs = 0, smem = 0;
    const char *entry = "gemv";
    if (strstr(path, "ops.ptx")) entry = "gdn";
    else if (strstr(path, "onnx.ptx")) entry = "mm_i8_uu";
    int rc = gpu_lint_file(path, entry, &regs, &smem, err, sizeof err);
    if (rc == 0) printf("  OK   %-44s regs=%-3d smem=%d\n", path, regs, smem);
    else         printf("  FAIL %-44s %s\n", path, err);
    return rc;
}

int main(int argc, char **argv) {
    if (gpu_init()) { fprintf(stderr, "gpu_init failed\n"); return 1; }
    if (argc < 2) { fprintf(stderr, "usage: %s <dir|file.ptx>...\n", argv[0]); return 2; }
    int fails = 0, n = 0;
    for (int i = 1; i < argc; i++) {
        DIR *d = opendir(argv[i]);
        if (d) {
            struct dirent *de;
            char path[1024];
            while ((de = readdir(d))) {
                size_t l = strlen(de->d_name);
                if (l < 5 || strcmp(de->d_name + l - 4, ".ptx")) continue;
                snprintf(path, sizeof path, "%s/%s", argv[i], de->d_name);
                fails += check(path) != 0; n++;
            }
            closedir(d);
        } else {
            fails += check(argv[i]) != 0; n++;
        }
    }
    printf("%d kernels, %d failures\n", n, fails);
    return fails ? 1 : 0;
}
