// host_budget.c — see host_budget.h. Pure policy plus one /proc/meminfo read.
#include "host_budget.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// A reading of MemAvailable is only a hint: the kernel may hand out less if
// other processes allocate between the snapshot and the pin. The reserve is
// the caller's tolerance for that, not a second copy of the budget.
#define HB_DEFAULT_RESERVE_MB 128

void host_budget_init(HostBudget *b, long long total_mb, long long available_mb,
                      long long reserve_mb) {
    if (!b) return;
    b->total_mb = total_mb > 0 ? total_mb : 0;
    b->available_mb = available_mb;
    b->reserve_mb = reserve_mb > 0 ? reserve_mb : 0;
    b->committed_mb = 0;
}

int host_budget_parse_meminfo(const char *text, long long *total_mb,
                              long long *available_mb) {
    long long total = -1, avail = -1;
    if (!text) return -1;
    const char *p = text;
    while (*p) {
        const char *eol = strchr(p, '\n');
        size_t len = eol ? (size_t)(eol - p) : strlen(p);
        if (len > 10 && !strncmp(p, "MemTotal:", 9)) {
            total = strtoll(p + 9, NULL, 10) / 1024;
        } else if (len > 14 && !strncmp(p, "MemAvailable:", 13)) {
            avail = strtoll(p + 13, NULL, 10) / 1024;
        }
        if (!eol) break;
        p = eol + 1;
    }
    if (avail < 0) return -1;
    if (total_mb) *total_mb = total;
    if (available_mb) *available_mb = avail;
    return 0;
}

int host_budget_from_system(HostBudget *b) {
    if (!b) return -1;
    host_budget_init(b, 0, -1, HB_DEFAULT_RESERVE_MB);
    const char *path = getenv("KLLM_MEMINFO");
    if (!path || !*path) path = "/proc/meminfo";
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    long long total = -1, avail = -1;
    if (host_budget_parse_meminfo(buf, &total, &avail)) return -1;
    long long reserve = HB_DEFAULT_RESERVE_MB;
    const char *rv = getenv("KLLM_HOST_RESERVE_MB");
    if (rv && *rv) reserve = strtoll(rv, NULL, 10);
    const char *bv = getenv("KLLM_HOST_BUDGET_MB");
    if (bv && *bv) avail = strtoll(bv, NULL, 10);
    host_budget_init(b, total, avail, reserve);
    return 0;
}

long long host_budget_free_mb(const HostBudget *b) {
    if (!b || b->available_mb < 0) return -1;
    long long free_mb = b->available_mb - b->reserve_mb - b->committed_mb;
    return free_mb > 0 ? free_mb : 0;
}

long long host_budget_committed_mb(const HostBudget *b) {
    return b ? b->committed_mb : 0;
}

int host_budget_can_pin(const HostBudget *b, long long mb) {
    if (!b || b->available_mb < 0) return 1;
    if (mb <= 0) return 1;
    long long free_mb = host_budget_free_mb(b);
    return free_mb >= mb;
}

int host_budget_reserve(HostBudget *b, long long mb) {
    if (!b) return -1;
    if (mb <= 0) return 0;
    if (!host_budget_can_pin(b, mb)) return -1;
    b->committed_mb += mb;
    return 0;
}

void host_budget_release(HostBudget *b, long long mb) {
    if (!b || mb <= 0) return;
    if (b->committed_mb > mb) b->committed_mb -= mb;
    else b->committed_mb = 0;
}

int host_budget_stream_plan(const HostBudget *b,
                            const unsigned long long *vram_layer,
                            const unsigned long long *host_layer, int n_layer,
                            unsigned long long shared_vram,
                            unsigned long long vram_cap,
                            unsigned long long vram_reserve, int slots,
                            unsigned long long *host_bytes_out,
                            unsigned long long *vram_bytes_out) {
    if (!vram_layer || !host_layer || n_layer <= 0 || slots < 0) return -1;
    if (vram_cap == 0) return -1;
    if (vram_reserve > vram_cap) vram_reserve = vram_cap;

    // Suffix sums and suffix maxima make each candidate O(1) instead of O(n).
    // host_suffix[k] is the pinned bytes of layers [k, n); slot_suffix[k] is
    // the largest slab among them (the VRAM slot has to hold the biggest one).
    unsigned long long *host_suffix = calloc((size_t)n_layer + 1, sizeof *host_suffix);
    unsigned long long *slot_suffix = calloc((size_t)n_layer + 1, sizeof *slot_suffix);
    unsigned long long *resident_sum = calloc((size_t)n_layer + 1, sizeof *resident_sum);
    if (!host_suffix || !slot_suffix || !resident_sum) {
        free(host_suffix); free(slot_suffix); free(resident_sum);
        return -1;
    }
    for (int il = n_layer - 1; il >= 0; il--) {
        host_suffix[il] = host_suffix[il + 1] + host_layer[il];
        slot_suffix[il] = host_layer[il] > slot_suffix[il + 1]
                              ? host_layer[il] : slot_suffix[il + 1];
    }
    for (int il = 0; il < n_layer; il++)
        resident_sum[il + 1] = resident_sum[il] + vram_layer[il];

    long long host_free = host_budget_free_mb(b);
    unsigned long long host_cap = host_free < 0 ? ~(unsigned long long)0
                                               : (unsigned long long)host_free << 20;
    int best = -1;
    // Descending: the first feasible candidate is the largest resident prefix.
    for (int k = n_layer; k >= 0; k--) {
        unsigned long long host = host_suffix[k];
        unsigned long long vram = shared_vram + resident_sum[k] +
                                  (unsigned long long)slots * slot_suffix[k];
        if (vram + vram_reserve > vram_cap) continue;
        if (host > host_cap) continue;
        best = k;
        if (host_bytes_out) *host_bytes_out = host;
        if (vram_bytes_out) *vram_bytes_out = vram;
        break;
    }
    free(host_suffix); free(slot_suffix); free(resident_sum);
    return best;
}

void host_plan_choose(int qwen_arch, int n_layer,
                      const char *cpu_env, const char *devices_env,
                      const char *gpu_layers_env, const char *stream_env,
                      const char *no_stream_env, HostPlanChoice *out) {
    if (!out) return;
    HostPlanChoice p;
    memset(&p, 0, sizeof p);
    p.layers = -1;
    p.auto_stream = 1;
    if (n_layer < 0) n_layer = 0;

    // KLLM_GPU_LAYERS is parsed the way the loader always did: only a
    // non-empty value counts, atoi never fails, and values above the layer
    // count clamp. Negative values keep the automatic mode.
    int want = -1;
    if (gpu_layers_env && *gpu_layers_env) want = atoi(gpu_layers_env);
    if (want > n_layer) want = n_layer;

    if (cpu_env) {
        p.kind = HOST_PLAN_CPU;
        p.layers = 0;
    } else if (want == 0) {
        p.kind = HOST_PLAN_CPU;
        p.layers = 0;
    } else if (qwen_arch && devices_env && *devices_env) {
        p.kind = HOST_PLAN_SPLIT;
    } else if (stream_env && *stream_env) {
        int resident = atoi(stream_env);
        if (resident < 0) resident = 0;
        if (resident > n_layer) resident = n_layer;
        p.kind = HOST_PLAN_STREAM;
        p.layers = resident;
    } else if (want > 0) {
        p.kind = HOST_PLAN_GPU_LAYERS;
        p.layers = want;
    } else {
        p.kind = HOST_PLAN_AUTO;
        p.auto_stream = !(no_stream_env && *no_stream_env &&
                          *no_stream_env != '0');
    }
    *out = p;
}

void host_plan_from_env(int qwen_arch, int n_layer, HostPlanChoice *out) {
    host_plan_choose(qwen_arch, n_layer, getenv("KLLM_CPU"),
                     getenv("KLLM_DEVICES"), getenv("KLLM_GPU_LAYERS"),
                     getenv("KLLM_STREAM"), getenv("KLLM_NO_STREAM"), out);
}
