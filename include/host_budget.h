// host_budget.h — how much host RAM a load may pin or commit.
//
// Host-RAM layer streaming keeps the non-resident layers in pinned slabs, and
// the optional residents (ASR/TTS/vision) also compete for the same memory.
// The loader needs a single policy answer to "may I commit N MB more?" that is
// based on MemAvailable, a reserve for the rest of the system and a running
// total of what this process already committed. Nothing here touches CUDA or
// allocates memory: the reading is an argument, so the policy is testable
// without a machine under pressure.
#ifndef KEPLER_HOST_BUDGET_H
#define KEPLER_HOST_BUDGET_H

#include <stddef.h>

typedef struct {
    long long total_mb;      // MemTotal (informational)
    long long available_mb;  // MemAvailable snapshot; < 0 = unknown
    long long reserve_mb;    // kept free for the system and other apps
    long long committed_mb;  // pinned slabs and other reservations
} HostBudget;

// Explicit snapshot (tests, callers that already read /proc/meminfo).
// available_mb < 0 means "unknown": loads are never blocked by this object.
void host_budget_init(HostBudget *b, long long total_mb, long long available_mb,
                      long long reserve_mb);

// Read /proc/meminfo (or $KLLM_MEMINFO) and apply $KLLM_HOST_BUDGET_MB /
// $KLLM_HOST_RESERVE_MB. Returns 0, or -1 when no reading is available (the
// budget is then unlimited so a missing /proc cannot block every load).
int  host_budget_from_system(HostBudget *b);

// Parse the two fields we need. `text` may contain arbitrary other lines.
// Returns 0 and fills the outputs, -1 when MemAvailable is absent.
int  host_budget_parse_meminfo(const char *text, long long *total_mb,
                               long long *available_mb);

// available - reserve - committed, clamped to >= 0. -1 when unknown.
long long host_budget_free_mb(const HostBudget *b);
long long host_budget_committed_mb(const HostBudget *b);

// 1 when `mb` fits the remaining budget (always 1 when the reading is
// unknown); 0 otherwise.
int  host_budget_can_pin(const HostBudget *b, long long mb);

// Account a commitment. Returns 0 and adds it to committed, or -1 without
// changing anything when it does not fit. Negative `mb` is treated as 0.
int  host_budget_reserve(HostBudget *b, long long mb);
void host_budget_release(HostBudget *b, long long mb);

// Choose the largest resident prefix for host-RAM layer streaming.
//
// `vram_layer[il]` is what layer il costs when resident in VRAM (weights, KV
// and state), `host_layer[il]` is the pinned slab a streamed layer needs.
// Layers [0, k) stay resident, layers [k, n) are streamed through `slots`
// VRAM slots, each as large as the biggest streamed slab. Returns the largest
// k in [0, n] that fits both `vram_cap` (minus `vram_reserve`) and the host
// budget, or -1 when even the all-streamed plan does not fit. A return of
// n means full residency (no streaming needed).
int  host_budget_stream_plan(const HostBudget *b,
                             const unsigned long long *vram_layer,
                             const unsigned long long *host_layer, int n_layer,
                             unsigned long long shared_vram,
                             unsigned long long vram_cap,
                             unsigned long long vram_reserve, int slots,
                             unsigned long long *host_bytes_out,
                             unsigned long long *vram_bytes_out);

#endif
