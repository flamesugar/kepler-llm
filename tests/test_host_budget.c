// test_host_budget — host-RAM budget accounting and the streaming planner.
//
// Model-free: the MemAvailable reading is parsed from a string or a temp
// file, and the streaming plan runs over synthetic per-layer byte counts so
// every boundary (VRAM slack, pinned host total, slot count, host reserve)
// can be checked without a GPU or a GGUF file.
#include "host_budget.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails;
static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static const unsigned long long MB = 1048576ULL;
static void plan_case(void) {
    // Four layers: 100 MB each in VRAM, 30 MB each in a pinned slab.
    unsigned long long vram[4] = {100 * MB, 100 * MB, 100 * MB, 100 * MB};
    unsigned long long host[4] = {30 * MB, 30 * MB, 30 * MB, 30 * MB};
    HostBudget b;
    host_budget_init(&b, 8192, 4000, 256);        // 3744 MB free
    unsigned long long hb = 0, vb = 0;
    int k;

    // cap 470, reserve 50 (effective 420), shared 50, two slots:
    // k=4 -> 450 > 420; k=3 -> 50+300+2*30=410 <= 420, host 30.
    k = host_budget_stream_plan(&b, vram, host, 4, 50 * MB, 470 * MB, 50 * MB, 2, &hb, &vb);
    check(k == 3, "largest resident prefix that fits VRAM is picked");
    check(hb == 30 * MB, "host need is the streamed suffix only");
    check(vb == 410 * MB, "VRAM estimate includes both slots and the shared part");

    // Three slots no longer fit at the same effective cap; k=2 does (340 MB).
    k = host_budget_stream_plan(&b, vram, host, 4, 50 * MB, 470 * MB, 50 * MB, 3, &hb, &vb);
    check(k == 2, "slot count changes the resident cut");
    check(hb == 60 * MB && vb == 340 * MB, "k=2 reports 60 MB host and 340 MB VRAM");

    // Enough VRAM for the whole model: planner returns n (no streaming).
    k = host_budget_stream_plan(&b, vram, host, 4, 50 * MB, 500 * MB, 50 * MB, 2, NULL, NULL);
    check(k == 4, "full residency is returned as n_layer");

    // The pinned suffix grows as the prefix shrinks, so a tight host budget
    // either fits the VRAM-valid cut (30 MB here) and plans k=3, or refuses
    // every cut and returns -1.
    HostBudget tight;
    host_budget_init(&tight, 8192, 286, 256);     // 30 MB free
    k = host_budget_stream_plan(&tight, vram, host, 4, 50 * MB, 470 * MB, 50 * MB, 2, NULL, NULL);
    check(k == 3, "host budget admits a suffix that fits exactly");
    host_budget_init(&tight, 8192, 280, 256);     // 24 MB free
    k = host_budget_stream_plan(&tight, vram, host, 4, 50 * MB, 470 * MB, 50 * MB, 2, NULL, NULL);
    check(k == -1, "no plan is returned when the pinned suffix exceeds the host budget");

    // Unknown MemAvailable must not block a valid VRAM plan.
    HostBudget unknown;
    host_budget_init(&unknown, 8192, -1, 256);
    k = host_budget_stream_plan(&unknown, vram, host, 4, 50 * MB, 470 * MB, 50 * MB, 2, NULL, NULL);
    check(k == 3, "unknown host reading is treated as unlimited");

    // The slot must cover the largest streamed slab, not the first one.
    unsigned long long host_big[4] = {10 * MB, 90 * MB, 10 * MB, 10 * MB};
    // k=2 streams layers 2,3 (slab 10): 50+200+2*10 = 270.
    k = host_budget_stream_plan(&b, vram, host_big, 4, 50 * MB, 370 * MB, 50 * MB, 2, &hb, &vb);
    check(k == 2 && vb == 270 * MB && hb == 20 * MB, "slot sizing uses the streamed layers only");
    // k=1 would stream layer 1 (90 MB): 50+100+2*90 = 330 > 250 effective, so
    // the planner falls through to k=0, whose two slots also hold 90 MB.
    k = host_budget_stream_plan(&b, vram, host_big, 4, 50 * MB, 300 * MB, 50 * MB, 2, NULL, NULL);
    check(k == 0, "a big streamed slab raises both slots and moves the cut to zero");

    // Defensive arguments.
    k = host_budget_stream_plan(&b, vram, host, 0, 50 * MB, 470 * MB, 50 * MB, 2, NULL, NULL);
    check(k == -1, "zero layers is rejected");
    k = host_budget_stream_plan(&b, vram, host, 4, 50 * MB, 0, 50 * MB, 2, NULL, NULL);
    check(k == -1, "zero VRAM cap is rejected");
}

static void plan_policy_case(void) {
    HostPlanChoice p;

    // Default: automatic plan, automatic host-RAM streaming allowed.
    host_plan_choose(1, 32, NULL, NULL, NULL, NULL, NULL, &p);
    check(p.kind == HOST_PLAN_AUTO && p.layers == -1 && p.auto_stream,
          "policy: default environment chooses automatic load with streaming");

    // KLLM_CPU wins over every other selector, even when its value is empty
    // (the loader historically treats mere presence as set).
    host_plan_choose(1, 32, "1", "0,1", "8", "12", NULL, &p);
    check(p.kind == HOST_PLAN_CPU && p.layers == 0,
          "policy: KLLM_CPU beats devices, stream and GPU layers");
    host_plan_choose(1, 32, "", "0,1", "8", "12", NULL, &p);
    check(p.kind == HOST_PLAN_CPU,
          "policy: an empty KLLM_CPU value still selects the CPU path");

    // KLLM_GPU_LAYERS=0 disables the GPU path even with KLLM_STREAM set.
    host_plan_choose(1, 32, NULL, NULL, "0", "12", NULL, &p);
    check(p.kind == HOST_PLAN_CPU && p.layers == 0,
          "policy: KLLM_GPU_LAYERS=0 beats KLLM_STREAM and selects CPU");
    host_plan_choose(1, 32, NULL, NULL, "00", "12", NULL, &p);
    check(p.kind == HOST_PLAN_CPU,
          "policy: parsed zero GPU layers disables the GPU path");

    // Explicit clipping/parsing mirrors the loader.
    host_plan_choose(1, 32, NULL, NULL, "4", NULL, NULL, &p);
    check(p.kind == HOST_PLAN_GPU_LAYERS && p.layers == 4,
          "policy: explicit GPU layer count is selected");
    host_plan_choose(1, 32, NULL, NULL, "64", NULL, NULL, &p);
    check(p.kind == HOST_PLAN_GPU_LAYERS && p.layers == 32,
          "policy: GPU layer count is clamped to the model depth");
    host_plan_choose(1, 32, NULL, NULL, "-1", NULL, NULL, &p);
    check(p.kind == HOST_PLAN_AUTO,
          "policy: a negative GPU layer count keeps automatic mode");

    // Explicit streaming beats KLLM_GPU_LAYERS, and its value is clamped.
    host_plan_choose(1, 32, NULL, NULL, "4", "12", NULL, &p);
    check(p.kind == HOST_PLAN_STREAM && p.layers == 12,
          "policy: explicit KLLM_STREAM beats KLLM_GPU_LAYERS");
    host_plan_choose(1, 32, NULL, NULL, NULL, "99", NULL, &p);
    check(p.kind == HOST_PLAN_STREAM && p.layers == 32,
          "policy: stream resident count is clamped to the model depth");
    host_plan_choose(1, 32, NULL, NULL, NULL, "-5", NULL, &p);
    check(p.kind == HOST_PLAN_STREAM && p.layers == 0,
          "policy: negative stream count means every layer is streamed");
    host_plan_choose(1, 32, NULL, NULL, NULL, "abc", NULL, &p);
    check(p.kind == HOST_PLAN_STREAM && p.layers == 0,
          "policy: stream count parses like atoi");

    // KLLM_DEVICES splits only Qwen models, and outranks stream/GPU layers.
    host_plan_choose(1, 32, NULL, "0,1", "4", "12", NULL, &p);
    check(p.kind == HOST_PLAN_SPLIT,
          "policy: KLLM_DEVICES selects layer split before stream/GPU layers");
    host_plan_choose(0, 32, NULL, "0,1", "4", "12", NULL, &p);
    check(p.kind == HOST_PLAN_STREAM && p.layers == 12,
          "policy: KLLM_DEVICES is ignored for non-Qwen architectures");
    host_plan_choose(1, 32, NULL, "0,1", "0", "12", NULL, &p);
    check(p.kind == HOST_PLAN_CPU,
          "policy: GPU layer zero wins over KLLM_DEVICES");

    // KLLM_NO_STREAM only turns off the automatic fallback; explicit
    // streaming ignores it. "0" and empty keep the automatic fallback on.
    host_plan_choose(1, 32, NULL, NULL, NULL, NULL, "1", &p);
    check(p.kind == HOST_PLAN_AUTO && !p.auto_stream,
          "policy: KLLM_NO_STREAM=1 disables automatic host-RAM streaming");
    host_plan_choose(1, 32, NULL, NULL, NULL, NULL, "0", &p);
    check(p.kind == HOST_PLAN_AUTO && p.auto_stream,
          "policy: KLLM_NO_STREAM=0 keeps automatic streaming");
    host_plan_choose(1, 32, NULL, NULL, NULL, NULL, "0x", &p);
    check(p.kind == HOST_PLAN_AUTO && p.auto_stream,
          "policy: only a leading non-zero disables automatic streaming");
    host_plan_choose(1, 32, NULL, NULL, NULL, NULL, "", &p);
    check(p.kind == HOST_PLAN_AUTO && p.auto_stream,
          "policy: empty KLLM_NO_STREAM keeps automatic streaming");
    host_plan_choose(1, 32, NULL, NULL, NULL, "12", "1", &p);
    check(p.kind == HOST_PLAN_STREAM && p.layers == 12,
          "policy: KLLM_NO_STREAM does not cancel explicit KLLM_STREAM");

    // The wrapper reads the real environment variables.
    unsetenv("KLLM_CPU");
    unsetenv("KLLM_DEVICES");
    unsetenv("KLLM_NO_STREAM");
    setenv("KLLM_GPU_LAYERS", "5", 1);
    setenv("KLLM_STREAM", "7", 1);
    host_plan_from_env(1, 32, &p);
    check(p.kind == HOST_PLAN_STREAM && p.layers == 7,
          "policy: from_env reads KLLM_STREAM before KLLM_GPU_LAYERS");
    unsetenv("KLLM_GPU_LAYERS");
    unsetenv("KLLM_STREAM");
    setenv("KLLM_NO_STREAM", "1", 1);
    host_plan_from_env(1, 32, &p);
    check(p.kind == HOST_PLAN_AUTO && !p.auto_stream,
          "policy: from_env reads KLLM_NO_STREAM");
    unsetenv("KLLM_NO_STREAM");
}

int main(void) {
    long long total = -1, avail = -1;
    const char *sample =
        "MemTotal:        8008696 kB\n"
        "MemFree:         2000000 kB\n"
        "MemAvailable:    3691256 kB\n";
    check(host_budget_parse_meminfo(sample, &total, &avail) == 0,
          "parse_meminfo reads the sample");
    check(total == 8008696 / 1024 && avail == 3691256 / 1024,
          "parse_meminfo converts kB to MB");
    check(host_budget_parse_meminfo("MemFree: 10 kB\n", NULL, NULL) == -1,
          "missing MemAvailable fails the parse");

    // System reading through a temp meminfo file, with the env overrides.
    char path[] = "/tmp/hostbudget_XXXXXX";
    int fd = mkstemp(path);
    check(fd >= 0, "temp meminfo created");
    if (fd >= 0) {
        FILE *f = fdopen(fd, "w");
        fputs(sample, f);
        fclose(f);
        unsetenv("KLLM_HOST_BUDGET_MB");
        unsetenv("KLLM_HOST_RESERVE_MB");
        setenv("KLLM_MEMINFO", path, 1);
        HostBudget b;
        check(host_budget_from_system(&b) == 0, "system reading from KLLM_MEMINFO");
        check(b.total_mb == 8008696 / 1024 && b.available_mb == 3691256 / 1024 &&
              b.reserve_mb == 128, "system reading uses default 128 MB reserve");
        setenv("KLLM_HOST_RESERVE_MB", "512", 1);
        setenv("KLLM_HOST_BUDGET_MB", "1000", 1);
        check(host_budget_from_system(&b) == 0 && b.available_mb == 1000 &&
              b.reserve_mb == 512, "env overrides apply to the reading");
        unsetenv("KLLM_HOST_BUDGET_MB");
        unsetenv("KLLM_HOST_RESERVE_MB");
        setenv("KLLM_MEMINFO", "/nonexistent/meminfo", 1);
        check(host_budget_from_system(&b) == -1 && b.available_mb < 0 &&
              host_budget_can_pin(&b, 100000),
              "unreadable meminfo degrades to unlimited");
        unsetenv("KLLM_MEMINFO");
        unlink(path);
    }

    // Accounting.
    HostBudget b;
    host_budget_init(&b, 8192, 1000, 200);
    check(host_budget_free_mb(&b) == 800, "free = available - reserve");
    check(host_budget_can_pin(&b, 800) && !host_budget_can_pin(&b, 801),
          "can_pin checks the exact boundary");
    check(host_budget_reserve(&b, 500) == 0 && host_budget_committed_mb(&b) == 500,
          "reserve accounts a commitment");
    check(host_budget_free_mb(&b) == 300, "committed bytes reduce the free amount");
    check(host_budget_reserve(&b, 301) == -1 && host_budget_committed_mb(&b) == 500,
          "an over-budget reserve fails without changing the ledger");
    check(host_budget_reserve(&b, 300) == 0 && host_budget_free_mb(&b) == 0,
          "the remainder can be committed");
    host_budget_release(&b, 400);
    check(host_budget_committed_mb(&b) == 400 && host_budget_free_mb(&b) == 400,
          "release returns bytes to the budget");
    host_budget_release(&b, 9999);
    check(host_budget_committed_mb(&b) == 0, "over-release clamps at zero");
    check(host_budget_reserve(&b, -5) == 0 && host_budget_committed_mb(&b) == 0,
          "negative reservations are ignored");

    plan_case();
    plan_policy_case();

    printf(fails ? "test_host_budget: %d FAILED\n" : "test_host_budget: all checks passed\n",
           fails);
    return fails ? 1 : 0;
}
