// gpu_pool.c — see gpu_pool.h. Pure per-device reservation ledger: no CUDA,
// no processes, so the supervisor placement policy is testable without cards.
#include "gpu_pool.h"
#include "gpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OWNER_MAX 64
#define MB_BYTES (1024LL * 1024LL)

typedef struct {
    int index;
    char name[64];
    int sm;
    long long total_mb, usable_mb, used_mb;
    int healthy;
} Device;

typedef struct {
    char owner[OWNER_MAX];
    int index;
    long long mb;
} Lease;

struct GpuPool {
    Device *dev;
    int ndev, capdev;
    Lease *lease;
    int nlease, caplease;
};

static Device *find_dev(const GpuPool *p, int index) {
    if (!p) return NULL;
    for (int i = 0; i < p->ndev; i++)
        if (p->dev[i].index == index) return &p->dev[i];
    return NULL;
}

static const Device *find_dev_c(const GpuPool *p, int index) {
    if (!p) return NULL;
    for (int i = 0; i < p->ndev; i++)
        if (p->dev[i].index == index) return &p->dev[i];
    return NULL;
}

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}

GpuPool *gpu_pool_new(void) {
    return calloc(1, sizeof(GpuPool));
}

void gpu_pool_destroy(GpuPool *p) {
    if (!p) return;
    free(p->dev);
    free(p->lease);
    free(p);
}

int gpu_pool_add(GpuPool *p, int index, const char *name, int sm,
                 long long total_mb, long long usable_mb, long long headroom_mb,
                 char *err, size_t cap) {
    if (err && cap) err[0] = 0;
    if (!p || index < 0) { set_err(err, cap, "gpu_pool: bad device"); return -1; }
    if (find_dev(p, index)) {
        if (err && cap) snprintf(err, cap, "gpu_pool: device %d already present", index);
        return -1;
    }
    if (total_mb <= 0) {
        if (err && cap) snprintf(err, cap, "gpu_pool: device %d has no VRAM", index);
        return -1;
    }
    long long usable = usable_mb;
    if (usable < 0) {
        if (headroom_mb < 0) headroom_mb = 0;
        usable = total_mb > headroom_mb ? total_mb - headroom_mb : 0;
    }
    if (usable > total_mb) {
        if (err && cap)
            snprintf(err, cap, "gpu_pool: device %d usable %lld > total %lld MB",
                     index, usable, total_mb);
        return -1;
    }
    if (p->ndev == p->capdev) {
        int cap2 = p->capdev ? p->capdev * 2 : 8;
        Device *v = realloc(p->dev, (size_t)cap2 * sizeof *v);
        if (!v) { set_err(err, cap, "gpu_pool: out of memory"); return -1; }
        p->dev = v;
        p->capdev = cap2;
    }
    Device *d = &p->dev[p->ndev++];
    memset(d, 0, sizeof *d);
    d->index = index;
    if (name) snprintf(d->name, sizeof d->name, "%s", name);
    d->sm = sm;
    d->total_mb = total_mb;
    d->usable_mb = usable;
    d->healthy = 1;
    return 0;
}

int gpu_pool_count(const GpuPool *p) { return p ? p->ndev : 0; }

int gpu_pool_device(const GpuPool *p, int index, GpuPoolDevice *out) {
    const Device *d = find_dev_c(p, index);
    if (!d) return -1;
    if (out) {
        memset(out, 0, sizeof *out);
        out->index = d->index;
        snprintf(out->name, sizeof out->name, "%s", d->name);
        out->sm = d->sm;
        out->total_mb = d->total_mb;
        out->usable_mb = d->usable_mb;
        out->used_mb = d->used_mb;
        out->healthy = d->healthy;
    }
    return 0;
}

int gpu_pool_set_healthy(GpuPool *p, int index, int healthy) {
    Device *d = find_dev(p, index);
    if (!d) return -1;
    d->healthy = healthy != 0;
    return 0;
}

int gpu_pool_set_budget(GpuPool *p, int index, long long usable_mb,
                        char *err, size_t cap) {
    if (err && cap) err[0] = 0;
    Device *d = find_dev(p, index);
    if (!d) {
        if (err && cap) snprintf(err, cap, "gpu_pool: no device %d", index);
        return -1;
    }
    if (usable_mb < 0) usable_mb = 0;
    if (usable_mb > d->total_mb) usable_mb = d->total_mb;
    if (usable_mb < d->used_mb) {
        if (err && cap)
            snprintf(err, cap, "gpu_pool: device %d has %lld MB leased, cannot cut budget to %lld",
                     index, d->used_mb, usable_mb);
        return -1;
    }
    d->usable_mb = usable_mb;
    return 0;
}

long long gpu_pool_free_mb(const GpuPool *p, int index) {
    const Device *d = find_dev_c(p, index);
    if (!d) return -1;
    return d->usable_mb - d->used_mb > 0 ? d->usable_mb - d->used_mb : 0;
}

long long gpu_pool_used_mb(const GpuPool *p, int index) {
    const Device *d = find_dev_c(p, index);
    return d ? d->used_mb : -1;
}

long long gpu_pool_total_used_mb(const GpuPool *p) {
    long long sum = 0;
    if (p) for (int i = 0; i < p->ndev; i++) sum += p->dev[i].used_mb;
    return sum;
}

int gpu_pool_owner_has(const GpuPool *p, const char *owner) {
    if (!p || !owner || !*owner) return 0;
    for (int i = 0; i < p->nlease; i++)
        if (!strcmp(p->lease[i].owner, owner)) return 1;
    return 0;
}

int gpu_pool_owner_ranks(const GpuPool *p, const char *owner,
                         GpuPoolRank *out, int max) {
    if (!p || !owner || !*owner) return 0;
    int n = 0;
    for (int i = 0; i < p->nlease; i++) {
        if (strcmp(p->lease[i].owner, owner)) continue;
        if (out && n < max) {
            out[n].index = p->lease[i].index;
            out[n].mb = p->lease[i].mb;
        }
        n++;
    }
    return n;
}

long long gpu_pool_owner_used(const GpuPool *p, const char *owner) {
    if (!p || !owner || !*owner) return 0;
    long long sum = 0;
    for (int i = 0; i < p->nlease; i++)
        if (!strcmp(p->lease[i].owner, owner)) sum += p->lease[i].mb;
    return sum;
}

static int validate_owner(const GpuPool *p, const char *owner,
                          char *err, size_t cap) {
    if (!owner || !*owner) {
        set_err(err, cap, "gpu_pool: owner is required");
        return -1;
    }
    if (strlen(owner) >= OWNER_MAX) {
        set_err(err, cap, "gpu_pool: owner name is too long");
        return -1;
    }
    if (gpu_pool_owner_has(p, owner)) {
        if (err && cap) snprintf(err, cap, "gpu_pool: owner '%s' already holds a lease", owner);
        return -1;
    }
    return 0;
}

static int ensure_lease_cap(GpuPool *p, int need) {
    if (p->nlease + need <= p->caplease) return 0;
    int cap2 = p->caplease ? p->caplease : 8;
    while (cap2 < p->nlease + need) cap2 *= 2;
    Lease *v = realloc(p->lease, (size_t)cap2 * sizeof *v);
    if (!v) return -1;
    p->lease = v;
    p->caplease = cap2;
    return 0;
}

// Apply a validated placement atomically. `sel_dev[k]` is the device chosen
// for rank k; the caller has already checked free space and distinctness.
static int commit_lease(GpuPool *p, const char *owner, const int *sel_dev,
                        const long long *need_mb, const int *sel_pos,
                        int n_ranks, GpuPoolRank *out, char *err, size_t cap) {
    if (ensure_lease_cap(p, n_ranks)) {
        set_err(err, cap, "gpu_pool: out of memory");
        return -1;
    }
    for (int k = 0; k < n_ranks; k++) {
        int pos = sel_pos ? sel_pos[k] : k;
        int dev = sel_dev[k];
        Device *d = &p->dev[pos];
        Lease *l = &p->lease[p->nlease++];
        memset(l, 0, sizeof *l);
        snprintf(l->owner, sizeof l->owner, "%s", owner);
        l->index = dev;
        l->mb = need_mb[k];
        d->used_mb += need_mb[k];
        if (out) {
            out[k].index = dev;
            out[k].mb = need_mb[k];
        }
    }
    return 0;
}

int gpu_pool_lease_on(GpuPool *p, const char *owner, const int *indices,
                      const long long *need_mb, int n_ranks, GpuPoolRank *out,
                      char *err, size_t cap) {
    if (err && cap) err[0] = 0;
    if (validate_owner(p, owner, err, cap)) return -1;
    if (!indices || !need_mb || n_ranks <= 0) {
        set_err(err, cap, "gpu_pool: lease needs at least one rank");
        return -1;
    }
    int pos[64];
    if (n_ranks > (int)(sizeof pos / sizeof pos[0])) {
        set_err(err, cap, "gpu_pool: too many ranks in one group");
        return -1;
    }
    if (n_ranks > p->ndev) {
        if (err && cap)
            snprintf(err, cap, "gpu_pool: group of %d ranks exceeds %d devices",
                     n_ranks, p->ndev);
        return -1;
    }
    for (int k = 0; k < n_ranks; k++) {
        if (need_mb[k] < 0) {
            if (err && cap) snprintf(err, cap, "gpu_pool: rank %d has negative VRAM need", k);
            return -1;
        }
        for (int j = 0; j < k; j++) {
            if (indices[j] == indices[k]) {
                if (err && cap) snprintf(err, cap, "gpu_pool: device %d requested twice", indices[k]);
                return -1;
            }
        }
        pos[k] = -1;
        for (int i = 0; i < p->ndev; i++)
            if (p->dev[i].index == indices[k]) { pos[k] = i; break; }
        if (pos[k] < 0) {
            if (err && cap) snprintf(err, cap, "gpu_pool: no device %d", indices[k]);
            return -1;
        }
        Device *d = &p->dev[pos[k]];
        if (!d->healthy) {
            if (err && cap) snprintf(err, cap, "gpu_pool: device %d is not healthy", indices[k]);
            return -1;
        }
        long long free_mb = d->usable_mb - d->used_mb;
        if (free_mb < need_mb[k]) {
            if (err && cap)
                snprintf(err, cap,
                         "gpu_pool: rank %d needs %lld MB on device %d, only %lld MB free",
                         k, need_mb[k], indices[k], free_mb > 0 ? free_mb : 0);
            return -1;
        }
    }
    return commit_lease(p, owner, indices, need_mb, pos, n_ranks, out, err, cap);
}

int gpu_pool_lease(GpuPool *p, const char *owner, const long long *need_mb,
                   int n_ranks, GpuPoolRank *out, char *err, size_t cap) {
    if (err && cap) err[0] = 0;
    if (validate_owner(p, owner, err, cap)) return -1;
    if (!need_mb || n_ranks <= 0) {
        set_err(err, cap, "gpu_pool: lease needs at least one rank");
        return -1;
    }
    if (n_ranks > 64) {
        set_err(err, cap, "gpu_pool: too many ranks in one group");
        return -1;
    }
    if (n_ranks > p->ndev) {
        if (err && cap)
            snprintf(err, cap, "gpu_pool: group of %d ranks exceeds %d devices",
                     n_ranks, p->ndev);
        return -1;
    }
    int order[64], used[64], pos[64], dev[64];
    for (int k = 0; k < n_ranks; k++) {
        if (need_mb[k] < 0) {
            if (err && cap) snprintf(err, cap, "gpu_pool: rank %d has negative VRAM need", k);
            return -1;
        }
        order[k] = k;
    }
    for (int i = 0; i < p->ndev; i++) used[i] = 0;
    // Larger requirements first, then best-fit: keeps big-card capacity for
    // the ranks that cannot fit anywhere else.
    for (int a = 1; a < n_ranks; a++) {
        int cur = order[a];
        int b = a - 1;
        while (b >= 0 && (need_mb[order[b]] < need_mb[cur] ||
               (need_mb[order[b]] == need_mb[cur] && order[b] > cur))) {
            order[b + 1] = order[b];
            b--;
        }
        order[b + 1] = cur;
    }
    for (int oi = 0; oi < n_ranks; oi++) {
        int rank = order[oi];
        long long need = need_mb[rank];
        int best = -1;
        long long best_free = 0;
        long long max_free = 0;
        for (int i = 0; i < p->ndev; i++) {
            if (used[i] || !p->dev[i].healthy) continue;
            long long fr = p->dev[i].usable_mb - p->dev[i].used_mb;
            if (fr > max_free) max_free = fr;
            if (fr < need) continue;
            if (best < 0 || fr < best_free ||
                (fr == best_free && p->dev[i].index < p->dev[best].index)) {
                best = i;
                best_free = fr;
            }
        }
        if (best < 0) {
            if (err && cap)
                snprintf(err, cap,
                         "gpu_pool: rank %d needs %lld MB, largest free device has %lld MB",
                         rank, need, max_free > 0 ? max_free : 0);
            return -1;
        }
        used[best] = 1;
        pos[rank] = best;
        dev[rank] = p->dev[best].index;
    }
    return commit_lease(p, owner, dev, need_mb, pos, n_ranks, out, err, cap);
}

int gpu_pool_release(GpuPool *p, const char *owner) {
    if (!p || !owner || !*owner) return -1;
    int found = 0;
    for (int i = 0; i < p->nlease;) {
        Lease *l = &p->lease[i];
        if (strcmp(l->owner, owner)) { i++; continue; }
        found = 1;
        Device *d = find_dev(p, l->index);
        if (d) {
            d->used_mb -= l->mb;
            if (d->used_mb < 0) d->used_mb = 0;
        }
        p->lease[i] = p->lease[--p->nlease];
    }
    return found ? 0 : -1;
}

int gpu_pool_add_caps(GpuPool *p, const GpuCaps *caps,
                      long long headroom_mb, char *err, size_t cap) {
    if (err && cap) err[0] = 0;
    if (!caps) {
        set_err(err, cap, "gpu_pool: caps are required");
        return -1;
    }
    long long total_mb = (long long)(caps->vram_total / (unsigned long long)MB_BYTES);
    if (total_mb <= 0) {
        if (err && cap)
            snprintf(err, cap, "gpu_pool: device %d reports no VRAM", caps->index);
        return -1;
    }
    return gpu_pool_add(p, caps->index, caps->name, caps->sm, total_mb, -1,
                        headroom_mb, err, cap);
}

int gpu_pool_remove(GpuPool *p, int index, char *err, size_t cap) {
    if (err && cap) err[0] = 0;
    Device *d = find_dev(p, index);
    if (!d) {
        if (err && cap) snprintf(err, cap, "gpu_pool: no device %d", index);
        return -1;
    }
    for (int i = 0; i < p->nlease; i++) {
        if (p->lease[i].index == index) {
            if (err && cap)
                snprintf(err, cap, "gpu_pool: device %d is leased to '%s'",
                         index, p->lease[i].owner);
            return -1;
        }
    }
    int pos = (int)(d - p->dev);
    for (int i = pos; i + 1 < p->ndev; i++) p->dev[i] = p->dev[i + 1];
    p->ndev--;
    return 0;
}
