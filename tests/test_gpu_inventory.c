// test_gpu_inventory — scan real CUDA devices into the placement ledger.
// Skips cleanly on machines without a usable GPU driver; with a card it
// checks that the discovered entry matches the driver report.
#include "gpu_pool.h"
#include "gpu.h"

#include <stdio.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

int main(void) {
    char err[256];
    int n = gpu_device_count();
    if (n <= 0) {
        printf("skip: no CUDA devices\n");
        return 0;
    }
    GpuPool *p = gpu_pool_new();
    check(p != NULL, "create pool");
    if (!p) return 1;

    int added = gpu_pool_scan(p, 256, err, sizeof err);
    check(added >= 1, "scan adds discovered devices");
    check(gpu_pool_count(p) == added, "pool count matches scan");
    int ok = 0;
    for (int i = 0; i < n; i++) {
        GpuCaps c;
        if (gpu_query_caps(i, &c)) continue;
        GpuPoolDevice d;
        if (gpu_pool_device(p, i, &d) != 0) continue;
        long long total_mb = (long long)(c.vram_total / (1024ULL * 1024ULL));
        long long expect_usable = total_mb > 256 ? total_mb - 256 : 0;
        ok = d.total_mb == total_mb && d.usable_mb == expect_usable &&
             d.sm == c.sm && d.healthy;
        if (!ok) break;
    }
    check(ok, "scanned entry matches driver capabilities");
    check(gpu_pool_scan(p, 256, err, sizeof err) == 0 && gpu_pool_count(p) == added,
          "rescan adds nothing and keeps existing cards");

    // A discovered device can be leased through the same ledger.
    GpuPoolRank r;
    long long need = 1;
    check(gpu_pool_lease(p, "probe", &need, 1, &r, err, sizeof err) == 0 &&
          r.index >= 0 && r.index < n,
          "discovered device can be leased");
    gpu_pool_release(p, "probe");
    gpu_pool_destroy(p);
    printf(fails ? "test_gpu_inventory: %d FAILED\n" : "test_gpu_inventory: all checks passed\n", fails);
    return fails ? 1 : 0;
}
