// slot_pool.h — in-process manager of resident models (see §8.13 M1).
//
// The on-disk registry in slots.h says what is loaded; this pool decides what
// may stay loaded. Every resident is an entry with an estimated RAM and VRAM
// cost, a reference count and a last-use stamp. A loader calls make_room()
// before allocating a new model: idle residents (refcount 0) are evicted
// least-recently-used first until the new one fits the hard budgets. Busy and
// pinned residents are never evicted; if the budget still does not fit, the
// call fails with an explanation instead of quietly overcommitting memory.
#ifndef KEPLER_SLOT_POOL_H
#define KEPLER_SLOT_POOL_H

#include <stddef.h>

typedef struct SlotPool SlotPool;
typedef void (*SlotPoolFreeFn)(void *user, const char *name);

// Budgets are in MB; a negative value means unlimited. Returns NULL on OOM.
SlotPool *slot_pool_new(long long ram_mb, long long vram_mb);
void      slot_pool_destroy(SlotPool *p);   // frees entries, does NOT call callbacks

// Register a resident. `name` must be unique. With `pinned` the entry starts
// with refcount 1 and is never evicted; otherwise it is idle (refcount 0) and
// available for LRU eviction. Fails if the budgets cannot hold it alongside
// the current entries (call make_room() first for a new model).
int slot_pool_add(SlotPool *p, const char *name, void *user, SlotPoolFreeFn on_free,
                  long long ram_mb, long long vram_mb, int pinned,
                  char *err, size_t cap);

// Mark a resident busy (refcount++) or idle (refcount--). Acquire also makes
// it the most recently used. Returns 0, or -1 when the name is not present.
int  slot_pool_acquire(SlotPool *p, const char *name);
void slot_pool_release(SlotPool *p, const char *name);

// Evict idle residents, oldest use first, until `ram_mb`/`vram_mb` fit.
// `protect` (may be NULL) names an entry that must not be evicted even if
// idle. Returns 0 with room made, -1 with a reason in err.
int slot_pool_make_room(SlotPool *p, long long ram_mb, long long vram_mb,
                        const char *protect, char *err, size_t cap);

// Remove one resident by name and call its callback. Returns -1 if missing.
int slot_pool_remove(SlotPool *p, const char *name);

// Refresh the cost of an existing resident after it measured itself (for
// example a graph that uploads its weights on the first run). Returns -1 when
// the name is absent.
int slot_pool_update(SlotPool *p, const char *name, long long ram_mb, long long vram_mb);

// Look up the user pointer of a resident (NULL when absent).
void *slot_pool_user(const SlotPool *p, const char *name);

long long slot_pool_used_ram(const SlotPool *p);
long long slot_pool_used_vram(const SlotPool *p);
int       slot_pool_count(const SlotPool *p);

#endif
