// slot_pool.c — see slot_pool.h. A small LRU admission controller.
//
// Nothing here touches the disk or a GPU: it only accounts for residents and
// calls the owner's free callback when an idle one has to go. That keeps the
// policy testable without a model, and lets serve/chat decide what a resident
// is (an LLM, a recogniser, a voice, a projector).
#include "slot_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define POOL_NAME_MAX 64

typedef struct {
    char name[POOL_NAME_MAX];
    void *user;
    SlotPoolFreeFn on_free;
    long long ram_mb, vram_mb;
    int refcount;
    int pinned;
    unsigned long long used;
} Entry;

struct SlotPool {
    Entry *v;
    int n, cap;
    long long ram_mb, vram_mb;     // < 0 = unlimited
    unsigned long long clock;
};

static int fit(long long used, long long need, long long limit) {
    return limit < 0 || used + need <= limit;
}

static int find(const SlotPool *p, const char *name) {
    if (!p || !name) return -1;
    for (int i = 0; i < p->n; i++)
        if (!strcmp(p->v[i].name, name)) return i;
    return -1;
}

SlotPool *slot_pool_new(long long ram_mb, long long vram_mb) {
    SlotPool *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->ram_mb = ram_mb;
    p->vram_mb = vram_mb;
    return p;
}

void slot_pool_destroy(SlotPool *p) {
    if (!p) return;
    free(p->v);
    free(p);
}

long long slot_pool_used_ram(const SlotPool *p) {
    long long s = 0;
    if (p) for (int i = 0; i < p->n; i++) s += p->v[i].ram_mb;
    return s;
}

long long slot_pool_used_vram(const SlotPool *p) {
    long long s = 0;
    if (p) for (int i = 0; i < p->n; i++) s += p->v[i].vram_mb;
    return s;
}

int slot_pool_count(const SlotPool *p) { return p ? p->n : 0; }

int slot_pool_add(SlotPool *p, const char *name, void *user, SlotPoolFreeFn on_free,
                  long long ram_mb, long long vram_mb, int pinned,
                  char *err, size_t cap) {
    if (err && cap) err[0] = 0;
    if (!p || !name || !*name) return -1;
    if (strlen(name) >= POOL_NAME_MAX) {
        if (err) snprintf(err, cap, "pool: name '%s' is too long", name);
        return -1;
    }
    if (find(p, name) >= 0) {
        if (err) snprintf(err, cap, "pool: '%s' is already resident", name);
        return -1;
    }
    if (ram_mb < 0) ram_mb = 0;
    if (vram_mb < 0) vram_mb = 0;
    if (!fit(slot_pool_used_ram(p), ram_mb, p->ram_mb) ||
        !fit(slot_pool_used_vram(p), vram_mb, p->vram_mb)) {
        if (err)
            snprintf(err, cap,
                     "pool: '%s' needs %lld MB RAM + %lld MB VRAM, used %lld + %lld",
                     name, ram_mb, vram_mb, slot_pool_used_ram(p),
                     slot_pool_used_vram(p));
        return -1;
    }
    if (p->n == p->cap) {
        int cap2 = p->cap ? p->cap * 2 : 8;
        Entry *v = realloc(p->v, (size_t)cap2 * sizeof *v);
        if (!v) {
            if (err) snprintf(err, cap, "pool: out of memory");
            return -1;
        }
        p->v = v;
        p->cap = cap2;
    }
    Entry *e = &p->v[p->n++];
    memset(e, 0, sizeof *e);
    snprintf(e->name, sizeof e->name, "%s", name);
    e->user = user;
    e->on_free = on_free;
    e->ram_mb = ram_mb;
    e->vram_mb = vram_mb;
    e->pinned = pinned != 0;
    e->refcount = e->pinned ? 1 : 0;
    e->used = ++p->clock;
    return 0;
}

int slot_pool_acquire(SlotPool *p, const char *name) {
    int i = find(p, name);
    if (i < 0) return -1;
    p->v[i].refcount++;
    p->v[i].used = ++p->clock;
    return 0;
}

void slot_pool_release(SlotPool *p, const char *name) {
    int i = find(p, name);
    if (i < 0 || p->v[i].refcount <= 0) return;
    if (!p->v[i].pinned) p->v[i].refcount--;
}

void *slot_pool_user(const SlotPool *p, const char *name) {
    int i = find(p, name);
    return i < 0 ? NULL : p->v[i].user;
}

int slot_pool_remove(SlotPool *p, const char *name) {
    int i = find(p, name);
    if (i < 0) return -1;
    Entry gone = p->v[i];
    p->v[i] = p->v[--p->n];
    if (gone.on_free) gone.on_free(gone.user, gone.name);
    return 0;
}

int slot_pool_update(SlotPool *p, const char *name, long long ram_mb, long long vram_mb) {
    int i = find(p, name);
    if (i < 0) return -1;
    if (ram_mb < 0) ram_mb = 0;
    if (vram_mb < 0) vram_mb = 0;
    p->v[i].ram_mb = ram_mb;
    p->v[i].vram_mb = vram_mb;
    return 0;
}

// Oldest idle entry that is not protected.
static int victim(const SlotPool *p, const char *protect) {
    int best = -1;
    for (int i = 0; i < p->n; i++) {
        const Entry *e = &p->v[i];
        if (e->refcount > 0 || e->pinned) continue;
        if (protect && !strcmp(e->name, protect)) continue;
        if (best < 0 || e->used < p->v[best].used) best = i;
    }
    return best;
}

int slot_pool_make_room(SlotPool *p, long long ram_mb, long long vram_mb,
                        const char *protect, char *err, size_t cap) {
    if (err && cap) err[0] = 0;
    if (!p) return -1;
    if (ram_mb < 0) ram_mb = 0;
    if (vram_mb < 0) vram_mb = 0;
    if ((p->ram_mb >= 0 && ram_mb > p->ram_mb) ||
        (p->vram_mb >= 0 && vram_mb > p->vram_mb)) {
        if (err)
            snprintf(err, cap,
                     "pool: a resident needs %lld MB RAM + %lld MB VRAM, "
                     "more than the %lld + %lld MB budget",
                     ram_mb, vram_mb, p->ram_mb, p->vram_mb);
        return -1;
    }
    int evicted = 0;
    while (!fit(slot_pool_used_ram(p), ram_mb, p->ram_mb) ||
           !fit(slot_pool_used_vram(p), vram_mb, p->vram_mb)) {
        int i = victim(p, protect);
        if (i < 0) {
            if (err) {
                int n = snprintf(err, cap,
                                 "pool: need %lld MB RAM + %lld MB VRAM, "
                                 "%lld + %lld in use, %lld + %lld allowed; "
                                 "no idle resident to evict",
                                 ram_mb, vram_mb,
                                 slot_pool_used_ram(p), slot_pool_used_vram(p),
                                 p->ram_mb, p->vram_mb);
                for (int k = 0; k < p->n && n > 0 && (size_t)n < cap; k++) {
                    n += snprintf(err + n, cap - (size_t)n, "%s%s",
                                  k ? ", " : " (busy: ", p->v[k].name);
                }
                if (n > 0 && (size_t)n < cap) snprintf(err + n, cap - (size_t)n, ")");
            }
            return -1;
        }
        char name[POOL_NAME_MAX];
        snprintf(name, sizeof name, "%s", p->v[i].name);
        slot_pool_remove(p, name);
        evicted++;
    }
    (void)evicted;
    return 0;
}
