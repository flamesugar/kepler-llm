// gpu_inventory.c — discover the real CUDA devices into a GpuPool ledger.
//
// Kept apart from gpu_pool.c so the placement policy stays CUDA-free and
// unit-testable; this file is the only bridge to the driver query in gpu.c.
#include "gpu_pool.h"
#include "gpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int gpu_pool_scan(GpuPool *p, long long headroom_mb, char *err, size_t cap) {
    if (err && cap) err[0] = 0;
    if (!p) {
        if (err && cap) snprintf(err, cap, "gpu_pool: pool is required");
        return -1;
    }
    int n = gpu_device_count();
    if (n <= 0) {
        if (err && cap) snprintf(err, cap, "no CUDA devices found");
        return -1;
    }
    // Remember what already existed so a failure mid-scan can roll back only
    // the devices this call inserted.
    int *existing = n > 0 ? calloc((size_t)n, sizeof *existing) : NULL;
    if (!existing) {
        if (err && cap) snprintf(err, cap, "gpu_pool: out of memory");
        return -1;
    }
    for (int i = 0; i < n; i++)
        existing[i] = gpu_pool_device(p, i, NULL) == 0;

    int added = 0, queried = 0;
    for (int i = 0; i < n; i++) {
        GpuCaps c;
        memset(&c, 0, sizeof c);
        if (gpu_query_caps(i, &c)) continue;  // broken/unqueryable card: skip
        queried++;
        if (existing[i]) continue;            // keep current ledger/budget
        if (gpu_pool_add_caps(p, &c, headroom_mb, err, cap)) {
            for (int j = 0; j < i; j++)
                if (!existing[j] && gpu_pool_device(p, j, NULL) == 0) {
                    char tmp[128];
                    gpu_pool_remove(p, j, tmp, sizeof tmp);
                }
            free(existing);
            return -1;
        }
        added++;
    }
    free(existing);
    if (queried == 0) {
        if (err && cap) snprintf(err, cap, "no CUDA device could be queried");
        return -1;
    }
    return added;
}
