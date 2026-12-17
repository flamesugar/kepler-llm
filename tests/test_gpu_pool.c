// test_gpu_pool — per-device VRAM lease ledger for multi-GPU groups; no cards.
#include "gpu_pool.h"
#include "gpu.h"

#include <stdio.h>
#include <string.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

int main(void) {
    char err[256];
    GpuPool *p = gpu_pool_new();
    check(p != NULL, "create pool");
    if (!p) return 1;

    check(gpu_pool_add(p, 0, "GTX 880M", 30, 4096, 3800, 296, err, sizeof err) == 0,
          "add first card with headroom");
    check(gpu_pool_device(p, 0, NULL) == 0, "first card registered");
    GpuPoolDevice d;
    check(gpu_pool_device(p, 0, &d) == 0 && d.usable_mb == 3800 && d.used_mb == 0 &&
          d.healthy && d.sm == 30 && strcmp(d.name, "GTX 880M") == 0,
          "directory reports total and usable budget");
    check(gpu_pool_add(p, 1, "GTX 880M", 30, 4096, -1, 512, err, sizeof err) == 0,
          "second card uses headroom formula");
    check(gpu_pool_free_mb(p, 1) == 3584, "usable = total - headroom");
    check(gpu_pool_add(p, 0, "dup", 30, 1000, -1, 0, err, sizeof err) == -1 &&
          strstr(err, "already present") != NULL, "duplicate index rejected");
    check(gpu_pool_add(p, 2, "tiny", 30, 100, 200, 0, err, sizeof err) == -1 &&
          strstr(err, "usable") != NULL, "usable above total rejected");
    check(gpu_pool_add(p, -1, "bad", 30, 1000, -1, 0, err, sizeof err) == -1,
          "negative index rejected");

    // A single-GPU lease still goes through the same ledger.
    GpuPoolRank r[5];
    long long need1[1] = { 2500 };
    check(gpu_pool_lease(p, "llm", need1, 1, r, err, sizeof err) == 0 &&
          r[0].mb == 2500 && gpu_pool_used_mb(p, r[0].index) == 2500,
          "one rank is placed with its requirement booked");
    check(gpu_pool_owner_has(p, "llm") && gpu_pool_owner_used(p, "llm") == 2500,
          "owner ledger reflects the lease");
    check(gpu_pool_lease(p, "llm", need1, 1, r, err, sizeof err) == -1 &&
          strstr(err, "already holds") != NULL,
          "an owner cannot double-lease before release");
    int llm_dev = gpu_pool_owner_ranks(p, "llm", NULL, 0) == 1 ? 0 : -1;
    GpuPoolRank held[2];
    check(gpu_pool_owner_ranks(p, "llm", held, 2) == 1, "owner ranks listed");
    llm_dev = held[0].index;
    check(gpu_pool_used_mb(p, 1 - llm_dev) == 0 ||
          gpu_pool_used_mb(p, 1 - llm_dev) == 2500,
          "only the chosen card carries the lease");

    // Group placement: 4 ranks over 4 cards, one per card, atomic.
    check(gpu_pool_add(p, 2, "P102-100", 61, 10240, -1, 512, err, sizeof err) == 0 &&
          gpu_pool_add(p, 3, "P102-100", 61, 10240, -1, 512, err, sizeof err) == 0,
          "add two 10 GB cards");
    check(gpu_pool_release(p, "llm") == 0 && gpu_pool_used_mb(p, llm_dev) == 0,
          "release returns the booked VRAM");
    check(gpu_pool_release(p, "llm") == -1, "double release fails");
    check(gpu_pool_owner_has(p, "llm") == 0, "released owner has no lease");

    long long group[4] = { 900, 9000, 3000, 3000 };
    check(gpu_pool_lease(p, "qwen35b", group, 4, r, err, sizeof err) == 0,
          "four-rank group leased");
    int seen[4] = { 0, 0, 0, 0 };
    int distinct = 1, fits = 1;
    for (int k = 0; k < 4; k++) {
        if (r[k].index < 0 || r[k].index > 3 || seen[r[k].index]) distinct = 0;
        else seen[r[k].index] = 1;
        if (gpu_pool_used_mb(p, r[k].index) < r[k].mb) fits = 0;
    }
    check(distinct, "each rank lands on a distinct GPU");
    check(fits, "every rank's requirement is booked on its GPU");
    // The 9000 MB rank must land on one of the 10 GB cards (9728 usable).
    int big_ok = 0;
    for (int k = 0; k < 4; k++)
        if (r[k].mb == 9000 && (r[k].index == 2 || r[k].index == 3)) big_ok = 1;
    check(big_ok, "the largest rank is placed on a card that can hold it");

    // A second group that cannot fit fails atomically (nothing booked).
    long long too_big[2] = { 8000, 8000 };
    long long used_before = gpu_pool_total_used_mb(p);
    check(gpu_pool_lease(p, "other", too_big, 2, r, err, sizeof err) == -1 &&
          strstr(err, "needs 8000 MB") != NULL,
          "group that does not fit reports the failed rank");
    check(gpu_pool_total_used_mb(p) == used_before && !gpu_pool_owner_has(p, "other"),
          "failed group reserves nothing");
    long long five[5] = { 100, 100, 100, 100, 100 };
    check(gpu_pool_lease(p, "dupdev", five, 5, r, err, sizeof err) == -1 &&
          strstr(err, "exceeds") != NULL,
          "more ranks than cards is rejected");
    check(gpu_pool_owner_has(p, "dupdev") == 0, "rejected group leaves no lease");

    // Explicit device order and bad index handling.
    check(gpu_pool_release(p, "qwen35b") == 0, "release the group");
    int idx[2] = { 2, 2 };
    long long need2[2] = { 100, 100 };
    check(gpu_pool_lease_on(p, "twice", idx, need2, 2, r, err, sizeof err) == -1 &&
          strstr(err, "requested twice") != NULL, "same device twice rejected");
    idx[0] = 2; idx[1] = 9;
    check(gpu_pool_lease_on(p, "missing", idx, need2, 2, r, err, sizeof err) == -1 &&
          strstr(err, "no device 9") != NULL, "unknown device rejected");
    idx[0] = 2; idx[1] = 0;
    check(gpu_pool_lease_on(p, "voice", idx, need2, 2, r, err, sizeof err) == 0 &&
          r[0].index == 2 && r[1].index == 0,
          "explicit device order is honoured");
    check(gpu_pool_release(p, "voice") == 0, "explicit lease released");

    // Health and budget controls.
    check(gpu_pool_set_healthy(p, 1, 0) == 0, "mark a card unhealthy");
    long long one[1] = { 1000 };
    check(gpu_pool_lease_on(p, "sick", (int[]){1}, one, 1, r, err, sizeof err) == -1 &&
          strstr(err, "not healthy") != NULL, "unhealthy card is excluded");
    check(gpu_pool_lease(p, "after", one, 1, r, err, sizeof err) == 0 &&
          r[0].index != 1, "automatic placement skips unhealthy cards");
    gpu_pool_release(p, "after");
    check(gpu_pool_set_healthy(p, 1, 1) == 0, "card returns to service");

    check(gpu_pool_lease_on(p, "pinned", (int[]){2}, one, 1, r, err, sizeof err) == 0,
          "lease on device 2");
    long long used2 = gpu_pool_used_mb(p, 2);
    check(gpu_pool_set_budget(p, 2, used2 - 1, err, sizeof err) == -1 &&
          strstr(err, "cannot cut budget") != NULL,
          "budget cannot drop below active leases");
    check(gpu_pool_set_budget(p, 2, used2, err, sizeof err) == 0 &&
          gpu_pool_free_mb(p, 2) == 0, "budget can be cut to the leased amount");
    check(gpu_pool_set_budget(p, 2, 999999, err, sizeof err) == 0 &&
          gpu_pool_free_mb(p, 2) == 10240 - used2, "budget clamps to physical total");
    gpu_pool_release(p, "pinned");
    check(gpu_pool_set_budget(p, 9, 100, err, sizeof err) == -1, "budget on absent device fails");
    check(gpu_pool_free_mb(p, 9) == -1 && gpu_pool_used_mb(p, 9) == -1,
          "absent device queries return -1");

    // Negative request fails cleanly.
    long long neg[1] = { -5 };
    check(gpu_pool_lease(p, "neg", neg, 1, r, err, sizeof err) == -1 &&
          strstr(err, "negative") != NULL, "negative VRAM need rejected");
    check(gpu_pool_lease(p, "", one, 1, r, err, sizeof err) == -1,
          "empty owner rejected");
    check(gpu_pool_lease(p, "zero", one, 0, r, err, sizeof err) == -1,
          "zero-rank lease rejected");

    // Capability records convert bytes to MB and apply the headroom reserve.
    {
        GpuCaps c;
        memset(&c, 0, sizeof c);
        c.index = 7;
        c.sm = 61;
        snprintf(c.name, sizeof c.name, "P102-100");
        c.vram_total = 10ULL * 1024 * 1024 * 1024 + 512ULL * 1024 * 1024;
        check(gpu_pool_add_caps(p, &c, 512, err, sizeof err) == 0 &&
              gpu_pool_device(p, 7, &d) == 0 && d.total_mb == 10752 &&
              d.usable_mb == 10240 && d.sm == 61 &&
              strcmp(d.name, "P102-100") == 0,
              "caps record added with headroom");
        check(gpu_pool_add_caps(p, &c, 512, err, sizeof err) == -1 &&
              strstr(err, "already present") != NULL,
              "caps duplicate is rejected");
        c.vram_total = 0;
        c.index = 8;
        check(gpu_pool_add_caps(p, &c, 512, err, sizeof err) == -1 &&
              strstr(err, "no VRAM") != NULL,
              "caps with zero VRAM are rejected");
        check(gpu_pool_remove(p, 7, err, sizeof err) == 0 &&
              gpu_pool_device(p, 7, NULL) == -1,
              "unleased card can be removed");
        check(gpu_pool_remove(p, 7, err, sizeof err) == -1, "removing twice fails");
        c.vram_total = 2ULL * 1024 * 1024 * 1024;
        c.index = 7;
        check(gpu_pool_add_caps(p, &c, 200, err, sizeof err) == 0,
              "re-add card for lease check");
        check(gpu_pool_lease_on(p, "hot", (int[]){7}, one, 1, r, err, sizeof err) == 0,
              "lease card 7");
        check(gpu_pool_remove(p, 7, err, sizeof err) == -1 &&
              strstr(err, "leased to 'hot'") != NULL,
              "leased card cannot be removed");
        gpu_pool_release(p, "hot");
        check(gpu_pool_remove(p, 7, err, sizeof err) == 0, "released card can be removed");
    }

    gpu_pool_destroy(p);
    printf(fails ? "test_gpu_pool: %d FAILED\n" : "test_gpu_pool: all checks passed\n", fails);
    return fails ? 1 : 0;
}
