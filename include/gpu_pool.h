// gpu_pool.h — per-device GPU lease ledger for the engine supervisor.
//
// The scheduler must decide *which cards* a worker/group may use and reserve
// VRAM before spawning it. This module is pure policy: it knows device
// budgets and outstanding leases, never touches CUDA and never spawns a
// process. A worker still checks the driver's real free memory on load and
// fails cleanly if the ledger and reality disagree.
#ifndef KEPLER_GPU_POOL_H
#define KEPLER_GPU_POOL_H

#include <stddef.h>
#include "gpu.h"

typedef struct {
    int index;              // CUDA ordinal (the key used by leases)
    char name[64];
    int sm;
    long long total_mb;     // physical VRAM
    long long usable_mb;    // budget after headroom; never above total_mb
    long long used_mb;      // sum of active leases on this device
    int healthy;            // 0 = excluded from new leases (driver fault/offline)
} GpuPoolDevice;

typedef struct {
    int index;              // CUDA ordinal granted to one rank
    long long mb;           // VRAM reserved on it for the owner
} GpuPoolRank;

typedef struct GpuPool GpuPool;

GpuPool *gpu_pool_new(void);
void     gpu_pool_destroy(GpuPool *p);

// Register a device. `usable_mb < 0` means total_mb - headroom_mb (clamped
// at 0); an explicit usable_mb may not exceed total_mb. Indices are unique.
int gpu_pool_add(GpuPool *p, int index, const char *name, int sm,
                 long long total_mb, long long usable_mb, long long headroom_mb,
                 char *err, size_t cap);

int  gpu_pool_count(const GpuPool *p);
int  gpu_pool_device(const GpuPool *p, int index, GpuPoolDevice *out);
int  gpu_pool_set_healthy(GpuPool *p, int index, int healthy);
int  gpu_pool_set_budget(GpuPool *p, int index, long long usable_mb,
                         char *err, size_t cap);
long long gpu_pool_free_mb(const GpuPool *p, int index);  // -1 when absent
long long gpu_pool_used_mb(const GpuPool *p, int index);  // -1 when absent
long long gpu_pool_total_used_mb(const GpuPool *p);

// Reserve one rank per distinct GPU for `owner`. `need_mb[i]` is the VRAM
// requirement of rank i. gpu_pool_lease() picks healthy GPUs with enough
// remaining budget (best-fit, larger needs first); gpu_pool_lease_on()
// uses the explicit device order. Both are atomic: on any failure nothing is
// reserved and the caller's `out` is left untouched. An owner may hold only
// one group lease at a time; release it before leasing again.
int  gpu_pool_lease(GpuPool *p, const char *owner, const long long *need_mb,
                    int n_ranks, GpuPoolRank *out, char *err, size_t cap);
int  gpu_pool_lease_on(GpuPool *p, const char *owner, const int *indices,
                       const long long *need_mb, int n_ranks, GpuPoolRank *out,
                       char *err, size_t cap);
int  gpu_pool_release(GpuPool *p, const char *owner);  // 0 released, -1 absent

int  gpu_pool_owner_has(const GpuPool *p, const char *owner);
int  gpu_pool_owner_ranks(const GpuPool *p, const char *owner,
                          GpuPoolRank *out, int max);
long long gpu_pool_owner_used(const GpuPool *p, const char *owner);

// Add one card from a stateless capability query (see gpu.h GpuCaps).
// `headroom_mb` is reserved for CUDA contexts, allocator overhead and
// fragmentation; usable = total - headroom, clamped at 0.
int  gpu_pool_add_caps(GpuPool *p, const GpuCaps *caps,
                       long long headroom_mb, char *err, size_t cap);

// Remove a device. Refuses while any lease is active on it, so a hot-unplug
// or inventory refresh cannot silently drop reservations.
int  gpu_pool_remove(GpuPool *p, int index, char *err, size_t cap);

// Query every CUDA device (gpu_device_count/gpu_query_caps) and register the
// ones not already present. Cards that fail the query are skipped; a failure
// while adding rolls back the devices added by this call. Returns the number
// of newly added cards, or -1 with err set.
int  gpu_pool_scan(GpuPool *p, long long headroom_mb, char *err, size_t cap);

#endif
