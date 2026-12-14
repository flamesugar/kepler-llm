// test_slot_pool — LRU admission without models or a GPU.
#include "slot_pool.h"

#include <stdio.h>
#include <string.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static char freed[16][64];
static int nfreed;

static void on_free(void *user, const char *name) {
    (void)user;
    if (nfreed < 16) snprintf(freed[nfreed], sizeof freed[0], "%s", name);
    nfreed++;
}

static int was_freed(const char *name) {
    for (int i = 0; i < nfreed && i < 16; i++)
        if (!strcmp(freed[i], name)) return 1;
    return 0;
}

int main(void) {
    char err[512];
    SlotPool *p = slot_pool_new(100, 10);
    check(p != NULL, "create pool");
    if (!p) return 1;

    check(slot_pool_add(p, "llm", (void *)1, on_free, 40, 2, 1, err, sizeof err) == 0,
          "pinned llm fits");
    check(slot_pool_add(p, "asr", (void *)2, on_free, 30, 3, 0, err, sizeof err) == 0,
          "idle asr fits");
    check(slot_pool_add(p, "tts", (void *)3, on_free, 20, 1, 0, err, sizeof err) == 0,
          "idle tts fits");
    check(slot_pool_count(p) == 3 && slot_pool_used_ram(p) == 90 &&
          slot_pool_used_vram(p) == 6, "usage is the sum of residents");
    check(slot_pool_add(p, "llm", NULL, NULL, 1, 0, 0, err, sizeof err) == -1 &&
          strstr(err, "already resident") != NULL, "duplicate name is rejected");

    check(slot_pool_acquire(p, "tts") == 0, "acquire tts");
    check(slot_pool_make_room(p, 15, 0, NULL, err, sizeof err) == 0,
          "make room under RAM pressure");
    check(was_freed("asr") && !was_freed("tts"),
          "least recently used idle resident is evicted");
    check(slot_pool_count(p) == 2 && slot_pool_used_ram(p) == 60,
          "eviction releases the claimed bytes");
    check(slot_pool_user(p, "tts") == (void *)3, "survivor keeps its user pointer");

    slot_pool_release(p, "tts");
    check(slot_pool_make_room(p, 41, 0, NULL, err, sizeof err) == 0 && was_freed("tts"),
          "released resident becomes evictable");
    check(slot_pool_used_ram(p) == 40 && slot_pool_count(p) == 1,
          "only the pinned llm is left");

    check(slot_pool_add(p, "vision", (void *)4, on_free, 10, 1, 0, err, sizeof err) == 0,
          "add an idle projector");
    check(slot_pool_acquire(p, "vision") == 0, "acquire projector");
    check(slot_pool_make_room(p, 60, 0, NULL, err, sizeof err) == -1 &&
          strstr(err, "no idle resident") != NULL && strstr(err, "vision"),
          "busy resident is never evicted; error names it");
    slot_pool_release(p, "vision");
    check(slot_pool_make_room(p, 60, 0, "vision", err, sizeof err) == -1,
          "a protected idle resident is not evicted");
    check(slot_pool_make_room(p, 60, 0, NULL, err, sizeof err) == 0 &&
          was_freed("vision") && slot_pool_used_ram(p) == 40,
          "protection can be dropped, then eviction proceeds");
    check(slot_pool_make_room(p, 61, 0, NULL, err, sizeof err) == -1 &&
          strstr(err, "need 61 MB") != NULL,
          "an oversized request fails with numbers");

    // VRAM is tracked independently from RAM.
    check(slot_pool_add(p, "asr-gpu", (void *)5, on_free, 0, 6, 0, err, sizeof err) == 0,
          "vram-only resident fits");
    check(slot_pool_make_room(p, 0, 3, NULL, err, sizeof err) == 0 &&
          was_freed("asr-gpu") && slot_pool_used_vram(p) == 2,
          "vram pressure evicts by device bytes");
    check(slot_pool_make_room(p, 0, 11, NULL, err, sizeof err) == -1 &&
          strstr(err, "more than") != NULL, "a need above the budget fails early");

    check(slot_pool_acquire(p, "missing") == -1, "acquire of a missing name fails");
    slot_pool_release(p, "missing");
    check(slot_pool_update(p, "missing", 1, 1) == -1, "update of a missing name fails");
    check(slot_pool_update(p, "llm", 45, 4) == 0 &&
          slot_pool_used_ram(p) == 45 && slot_pool_used_vram(p) == 4,
          "update refreshes a resident's cost");
    check(slot_pool_update(p, "llm", 40, 2) == 0,
          "update can lower a cost again");
    check(slot_pool_remove(p, "missing") == -1, "remove of a missing name fails");
    check(slot_pool_remove(p, "llm") == 0 && was_freed("llm") &&
          slot_pool_count(p) == 0, "remove calls the owner's callback");

    int before = nfreed;
    slot_pool_destroy(p);
    check(nfreed == before, "destroy only frees the accounting table");

    p = slot_pool_new(-1, -1);
    check(p && slot_pool_add(p, "big", NULL, NULL, 1 << 20, 1 << 20, 0, err, sizeof err) == 0,
          "negative budgets mean unlimited");
    slot_pool_destroy(p);

    printf("slot_pool: all checks passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
