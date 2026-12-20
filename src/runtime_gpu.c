// runtime_gpu.c — GPU memory planning and weight upload for the runtime
// (split from runtime.c): full/hybrid/streaming/split plans.
#include "runtime_internal.h"
#include "config.h"
#include "host_budget.h"
#include "clocksub.h"
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Fill the planner's KV format from the environment (0=f16, 1=q8, 2=q4, 3=q6).
void rt_plan_cfg_kv(KeplerConfig *kc) {
    const char *ek = getenv("KLLM_KV_K"), *ev = getenv("KLLM_KV_V");
    if (ek) { int k = atoi(ek);
              snprintf(kc->kv_k, sizeof kc->kv_k, "%s",
                       k == 0 ? "f16" : k == 3 ? "q6_0" : "q8_0"); }
    if (ev) { int v = atoi(ev);
              snprintf(kc->kv_v, sizeof kc->kv_v, "%s",
                       v == 0 ? "f16" : v == 2 ? "q4_0" : v == 3 ? "q6_0" : "q8_0"); }
}

// Pick the smallest GPU-resident suffix (largest il0) that fits free VRAM.
// Layer weights are taken as layer_bytes/n_layer and KV/state per layer from
// the planner, so the estimate stays within a few MB of the real allocation.
int rt_pick_il0(RtModel *r, const char *path, int ctx, int *out,
                    unsigned long long free_b, unsigned long long total_b) {
    KeplerConfig kc;
    kc_defaults(&kc);
    kc.ctx = ctx;
    rt_plan_cfg_kv(&kc);
    KcPlan pl;
    if (kc_plan_budget(path, &kc, &pl, free_b, total_b) ||
        !pl.budget_bytes || pl.n_layer <= 0) return -1;
    unsigned long long cap = pl.free_bytes ? pl.free_bytes : pl.budget_bytes;
    // Keep a small safety margin only. The full-model planner budgets 256 MB
    // "reserve" for the driver; for a partial suffix the exact per-layer and
    // scratch bytes are accounted below, and over-reserving costs whole layers
    // (measured on a 2.2 GB f32 model: 256 MB -> 16 GPU layers at 5.4 tok/s,
    // 48 MB -> 20 layers at 6.9 tok/s).
    unsigned long long reserve = pl.reserve_bytes;
    if (reserve > (48ULL << 20)) reserve = 48ULL << 20;
    // A session that has a vision projector needs device room for the vision
    // tower's one-shot buffers (~40 MB). Left to itself the suffix planner
    // fills VRAM to the last few MB, the tower then falls back to a much
    // slower CPU encode, so tools with vision set KLLM_GPU_RESERVE_MB.
    const char *rv = getenv("KLLM_GPU_RESERVE_MB");
    if (rv && *rv) {
        long long mb = atoll(rv);
        if (mb > 0 && mb <= 4096) reserve = (unsigned long long)mb << 20;
    }
    int n = r->m.hp.n_layer;
    // Plan from the bytes the upload really allocates, layer by layer. The
    // GGUF average is ~20% low here: Q6_K is expanded to one byte per weight
    // and Q4_K/Q5_K get a packed scale+min word, so the average predicted
    // 20/32 layers where only 15 fit and the auto split then fell back to CPU.
    unsigned long long fixed = qw_gpu_shared_bytes(&r->m, ctx) + reserve;
    unsigned long long layer[QW_MAX_LAYER];
    unsigned long long suffix = 0;
    for (int il = 0; il < n; il++) {
        layer[il] = qw_gpu_layer_bytes(&r->m, il, ctx);
        suffix += layer[il];
    }
    for (int il0 = 0; il0 < n; il0++) {
        unsigned long long need = fixed + suffix;
        if (getenv("KLLM_DBG_PLAN"))
            fprintf(stderr, "[plan] il0=%d need=%llu MB cap=%llu MB layers=%d\n",
                    il0, need >> 20, cap >> 20, n - il0);
        if (need <= cap) { *out = il0; return 0; }
        suffix -= layer[il0];
    }
    return -1;
}

// Priority split: the attention/GDN part of every layer is what has to stay
// together (KV/state, the scan, the norms), while the FFN is an independent
// matmul that can run on the host. If all cores fit, spend the rest of VRAM on
// as many FFNs as possible instead of dropping whole layers. Returns 1 and
// fills ffn_gpu[] when a plan exists, 0 when even the cores do not fit.
int rt_pick_core_plan(RtModel *r, const char *path, int ctx, unsigned char *ffn_gpu,
                          unsigned long long *cpu_bytes,
                          unsigned long long free_b, unsigned long long total_b) {
    KeplerConfig kc;
    kc_defaults(&kc);
    kc.ctx = ctx;
    rt_plan_cfg_kv(&kc);
    KcPlan pl;
    if (kc_plan_budget(path, &kc, &pl, free_b, total_b) ||
        !pl.budget_bytes || pl.n_layer <= 0) return 0;
    unsigned long long cap = pl.free_bytes ? pl.free_bytes : pl.budget_bytes;
    unsigned long long reserve = pl.reserve_bytes;
    // The last few MB matter here (the 4B model is within ~10 MB of fitting
    // all cores), and the exact per-layer accounting below already covers the
    // scratch, so keep only a driver-sized margin.
    if (reserve > (24ULL << 20)) reserve = 24ULL << 20;
    int n = r->m.hp.n_layer;
    unsigned long long fixed = qw_gpu_shared_bytes(&r->m, ctx) + reserve;
    unsigned long long *core = malloc((size_t)n * sizeof *core);
    unsigned long long *fb = malloc((size_t)n * sizeof *fb);
    if (!core || !fb) { free(core); free(fb); return 0; }
    unsigned long long cores = 0;
    for (int il = 0; il < n; il++) {
        core[il] = qw_gpu_layer_core_bytes(&r->m, il, ctx);
        fb[il] = qw_gpu_layer_ffn_bytes(&r->m, il, ctx);
        cores += core[il];
    }
    if (getenv("KLLM_DBG_PLAN"))
        fprintf(stderr, "[plan] core: fixed=%llu MB cores=%llu MB cap=%llu MB\n",
                fixed >> 20, cores >> 20, cap >> 20);
    if (fixed + cores > cap) { free(core); free(fb); return 0; }

    unsigned long long left = cap - fixed - cores;
    memset(ffn_gpu, 0, (size_t)n);
    for (;;) {
        int best = -1;
        for (int il = 0; il < n; il++)
            if (!ffn_gpu[il] && fb[il] <= left && (best < 0 || fb[il] < fb[best])) best = il;
        if (best < 0) break;
        ffn_gpu[best] = 1;
        left -= fb[best];
    }
    // Host work left over: the FFN of every layer that did not fit.
    unsigned long long cpu = 0;
    for (int il = 0; il < n; il++) if (!ffn_gpu[il]) cpu += fb[il];
    if (cpu_bytes) *cpu_bytes = cpu;
    free(core); free(fb);
    return 1;
}

// Load the shared part once. The GPU handle this returns is a weights-only
// template: its temporary session state is dropped before returning, and each
// rt_session_new() clones fresh state. Keeps the planning logic that used to
// live in rt_new().
// Device bytes the weights actually occupy, by the same accounting the
// planner uses for the upload (shared tensors + the layers that went to GPU).
static unsigned long long rt_gpu_weight_bytes(const RtModel *r) {
    if (!r->g) return 0;
    if (r->n_stages > 1) {
        unsigned long long b = 0;
        for (int i = 0; i < r->n_stages; i++) {
            int last = i == r->n_stages - 1;
            b += qw_gpu_stage_shared_bytes(&r->m, r->n_ctx, last);
            for (int il = r->stage_il0[i]; il < r->stage_il1[i]; il++)
                b += qw_gpu_layer_bytes(&r->m, il, r->n_ctx);
        }
        return b;
    }
    unsigned long long b = qw_gpu_shared_bytes(&r->m, r->n_ctx);
    int n = r->m.hp.n_layer;
    if (r->streamed) {
        for (int il = 0; il < r->stream_from && il < n; il++)
            b += qw_gpu_layer_bytes(&r->m, il, r->n_ctx);
        b += (unsigned long long)QW_STREAM_SLOTS * r->g->stream_slot_bytes;
        return b;
    }
    if (r->ffn_gpu) {
        for (int il = 0; il < n; il++) {
            b += qw_gpu_layer_core_bytes(&r->m, il, r->n_ctx);
            if (r->ffn_gpu[il]) b += qw_gpu_layer_ffn_bytes(&r->m, il, r->n_ctx);
        }
    } else {
        for (int il = r->il0; il < n; il++)
            b += qw_gpu_layer_bytes(&r->m, il, r->n_ctx);
    }
    return b;
}

void rt_slot_register(RtModel *r, double t0) {
    Slot s;
    memset(&s, 0, sizeof s);
    snprintf(s.modality, sizeof s.modality, "llm");
    snprintf(s.file, sizeof s.file, "%s", r->path ? r->path : "");
    snprintf(s.caps, sizeof s.caps, "chat,embed");
    if (!r->g) snprintf(s.backend, sizeof s.backend, "cpu");
    else if (r->il0 > 0 || r->gpu_partial) snprintf(s.backend, sizeof s.backend, "hybrid");
    else snprintf(s.backend, sizeof s.backend, "gpu");
    s.weights_mb = slot_file_mb(r->path);
    s.ram_mb = s.weights_mb;
    s.vram_mb = (long long)((rt_gpu_weight_bytes(r) + ((1ull << 20) - 1)) >> 20);
    s.load_ms = (long long)(kllm_dt_ms(t0) + 0.5);
    r->slot_ram_mb = s.ram_mb;
    r->slot_vram_mb = s.vram_mb;
    char err[128];
    if (slot_register(&s, err, sizeof err) == 0)
        snprintf(r->slot_id, sizeof r->slot_id, "%s", s.id);
}

// A weights handle is accepted only if one session's state also fits at the
// requested context. The probe state is freed right away; each session then
// allocates its own via qw_gpu_state_new().
QwGpu *rt_gpu_new_layers(QwModel *m, int max_t, int il0) {
    QwGpu *g = qw_gpu_new_layers(m, max_t, il0);
    if (!g) return NULL;
    QwGpuState *s = qw_gpu_state_new(m, g, max_t);
    if (!s) { qw_gpu_free(g); return NULL; }
    qw_gpu_state_free(s);
    qw_gpu_release_host(m, g);
    return g;
}

QwGpu *rt_gpu_new_core(QwModel *m, int max_t, const unsigned char *ffn_gpu) {
    QwGpu *g = qw_gpu_new_core(m, max_t, ffn_gpu);
    if (!g) return NULL;
    QwGpuState *s = qw_gpu_state_new(m, g, max_t);
    if (!s) { qw_gpu_free(g); return NULL; }
    qw_gpu_state_free(s);
    qw_gpu_release_host(m, g);
    return g;
}

QwGpu *rt_gpu_new_stream(QwModel *m, int max_t, int resident_layers) {
    QwGpu *g = qw_gpu_new_stream(m, max_t, resident_layers);
    if (!g) return NULL;
    QwGpuState *s = qw_gpu_state_new(m, g, max_t);
    if (!s) { qw_gpu_free(g); return NULL; }
    qw_gpu_state_free(s);
    qw_gpu_release_host(m, g);
    return g;
}

// Automatic host-RAM streaming: full residency did not fit, but the host may
// have room to pin the non-resident layers. Pick the largest resident prefix
// that fits both the device and the host budget, then let the caller fall back
// to a CPU/GPU split if the allocation still fails. Explicit KLLM_STREAM wins
// over this path and KLLM_NO_STREAM=1 disables it.
QwGpu *rt_try_auto_stream(RtModel *r, const char *path,
                                 unsigned long long dev_free,
                                 unsigned long long dev_total,
                                 int *resident_out,
                                 unsigned long long *host_out) {
    if (!r || !resident_out) return NULL;
    const char *ns = getenv("KLLM_NO_STREAM");
    if (ns && *ns && *ns != '0') return NULL;
    const char *es = getenv("KLLM_STREAM");
    if (es && *es) return NULL;             // explicit override wins
    const int n = r->m.hp.n_layer;
    if (n <= 0 || !dev_free) return NULL;

    KeplerConfig kc;
    kc_defaults(&kc);
    kc.ctx = r->n_ctx;
    rt_plan_cfg_kv(&kc);
    KcPlan pl;
    if (kc_plan_budget(path, &kc, &pl, dev_free, dev_total) || !pl.budget_bytes)
        return NULL;
    unsigned long long cap = pl.free_bytes ? pl.free_bytes : pl.budget_bytes;
    unsigned long long reserve = pl.reserve_bytes;
    // The per-layer numbers below already include KV/state and scratch; keep
    // only a driver-sized margin so one big FFN does not cost a whole layer.
    if (reserve > (24ULL << 20)) reserve = 24ULL << 20;

    unsigned long long *vram = malloc((size_t)n * sizeof *vram);
    unsigned long long *host = malloc((size_t)n * sizeof *host);
    unsigned long long *host_suffix = calloc((size_t)n + 1, sizeof *host_suffix);
    if (!vram || !host || !host_suffix) {
        free(vram); free(host); free(host_suffix);
        return NULL;
    }
    int streamable = 1;
    for (int il = 0; il < n; il++) {
        vram[il] = qw_gpu_layer_bytes(&r->m, il, r->n_ctx);
        host[il] = qw_gpu_stream_layer_bytes(&r->m, il);
        if (!host[il]) streamable = 0;
    }
    if (streamable)
        for (int il = n - 1; il >= 0; il--)
            host_suffix[il] = host_suffix[il + 1] + host[il];

    HostBudget hb;
    if (host_budget_from_system(&hb)) host_budget_init(&hb, 0, -1, 0);
    // Streaming copies from the model's existing host weights instead of
    // allocating a second pinned slab for every streamed layer. Those bytes
    // are already resident and part of MemAvailable's drop, so add them back
    // when testing whether the suffix is affordable; only the small packed
    // (scale,min) buffers are new host memory.
    if (streamable && hb.available_mb >= 0) {
        long long already_mb = 0;
        for (int il = 0; il < n; il++)
            already_mb += (long long)((host[il] + ((1ULL << 20) - 1)) >> 20);
        hb.available_mb += already_mb;
    }
    unsigned long long host_b = 0, vram_b = 0;
    int k = streamable
        ? host_budget_stream_plan(&hb, vram, host, n,
                                  qw_gpu_shared_bytes(&r->m, r->n_ctx),
                                  cap, reserve, QW_STREAM_SLOTS,
                                  &host_b, &vram_b)
        : -1;
    if (getenv("KLLM_DBG_PLAN")) {
        unsigned long long sum_v = 0, sum_h = 0, max_h = 0;
        for (int il = 0; il < n; il++) {
            sum_v += vram[il]; sum_h += host[il];
            if (host[il] > max_h) max_h = host[il];
        }
        fprintf(stderr, "[plan] stream: streamable=%d resident=%d host=%llu MB "
                        "vram=%llu MB cap=%llu MB host_free=%lld MB sums: vram=%llu "
                        "host=%llu slot=%llu shared=%llu\n",
                streamable, k, host_b >> 20, vram_b >> 20, cap >> 20,
                host_budget_free_mb(&hb), sum_v >> 20, sum_h >> 20, max_h >> 20,
                (unsigned long long)qw_gpu_shared_bytes(&r->m, r->n_ctx) >> 20);
    }
    // k == n would mean the resident plan fits; the caller already tried it.
    // If less than half the layers fit in VRAM, copying the whole rest over
    // PCIe every token is slower than computing those FFNs on the CPU from
    // RAM (measured on the 4B model: 1.2 vs 4.8 tok/s). Leave automatic mode
    // to partial/core offload there; KLLM_STREAM still selects it explicitly.
    if (k >= 0 && k < n && k * 2 < n) {
        if (getenv("KLLM_DBG_PLAN"))
            fprintf(stderr, "[plan] auto streaming skipped: %d/%d layers resident "
                            "(streamed %llu MB per token)\n",
                    k, n, host_suffix[k] >> 20);
        k = -1;
    }
    if (k < 0 || k >= n) { free(vram); free(host); free(host_suffix); return NULL; }

    QwGpu *g = NULL;
    int resident = k;
    // A failed allocation is usually fragmentation at the margin. Move one
    // layer from the resident prefix into the streamed set while the bigger
    // pinned total still fits the host budget, but do not thrash forever.
    for (int attempt = 0; attempt < 4 && resident >= 0; attempt++) {
        unsigned long long need = host_suffix[resident];
        long long need_mb = (long long)((need + ((1ULL << 20) - 1)) >> 20);
        if (!host_budget_can_pin(&hb, need_mb)) break;
        g = rt_gpu_new_stream(&r->m, r->n_ctx, resident);
        if (g) {
            *resident_out = resident;
            if (host_out) *host_out = need;
            break;
        }
        if (resident == 0) break;
        resident--;
    }
    free(vram); free(host); free(host_suffix);
    return g;
}

// ---- layer split across device slots (KLLM_DEVICES) ------------------------
// Internal experiment switch: KLLM_DEVICES="0,1" assigns contiguous layer
// ranges to one CUDA context per listed device (the same index may repeat:
// "0,0" creates two virtual GPU slots on one card for testing). KLLM_SPLIT,
// when set, gives explicit layer boundaries ("8,16" = 3 stages).
static int split_parse_devices(const char *env, int *devs, int max) {
    if (!env || !*env) return 0;
    int n = 0;
    const char *p = env;
    while (*p && n < max) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p || v < 0 || v > 1000) return -1;
        devs[n++] = (int)v;
        if (*end == ',') p = end + 1;
        else if (*end == 0) break;
        else return -1;
    }
    return n;
}

static int split_parse_bounds(const char *env, int n_layer, int *cuts, int max) {
    if (!env || !*env) return -1;
    int n = 0;
    const char *p = env;
    while (*p && n < max - 1) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p || v <= 0 || v >= n_layer) return -1;
        if (n > 0 && v <= cuts[n - 1]) return -1;
        cuts[n++] = (int)v;
        if (*end == ',') p = end + 1;
        else if (*end == 0) break;
        else return -1;
    }
    return n;
}

// Create stage contexts and pick layer boundaries for `devs[0..nd-1]`.
int rt_gpu_new_split(RtModel *r, const char *dev_env) {
    const QwModel *m = &r->m;
    const QwHparams *h = &m->hp;
    const int n = h->n_layer;
    int devs[GPU_MAX_SLOTS];
    int nd = split_parse_devices(dev_env, devs, GPU_MAX_SLOTS);
    if (nd < 2) {
        fprintf(stderr, "runtime: KLLM_DEVICES needs at least two devices (got %d)\n", nd);
        return -1;
    }
    int cuts[GPU_MAX_SLOTS];
    int ncut = 0;
    const char *se = getenv("KLLM_SPLIT");
    if (se && *se) {
        ncut = split_parse_bounds(se, n, cuts, GPU_MAX_SLOTS);
        if (ncut <= 0 || ncut != nd - 1) {
            fprintf(stderr, "runtime: KLLM_SPLIT=%s does not match %d device(s) for %d layers\n",
                    se, nd, n);
            return -1;
        }
    }
    // Initialise one slot per stage and record each slot's available VRAM.
    unsigned long long free_b[GPU_MAX_SLOTS], total_b[GPU_MAX_SLOTS];
    int dup[GPU_MAX_SLOTS];
    for (int i = 0; i < nd; i++) {
        if (gpu_slot_init(i, devs[i])) {
            fprintf(stderr, "runtime: GPU slot %d (device %d): %s\n", i, devs[i],
                    gpu_last_error());
            return -1;
        }
        dup[i] = 0;
        for (int j = 0; j < i; j++) if (devs[j] == devs[i]) dup[i]++;
        for (int j = i + 1; j < nd; j++) if (devs[j] == devs[i]) dup[i]++;
        if (gpu_slot_select(i)) return -1;
        free_b[i] = total_b[i] = 0;
        if (gpu_mem_info(&free_b[i], &total_b[i])) {
            fprintf(stderr, "runtime: GPU slot %d memory query failed: %s\n", i,
                    gpu_last_error());
            return -1;
        }
        // Several slots on one physical device share its free memory; give
        // each a fair share when planning.
        if (dup[i] > 0) free_b[i] /= (unsigned long long)(dup[i] + 1);
    }
    // Per-layer device bytes (weights + KV/recurrent state) and per-stage
    // fixed bytes (shared tensors, scratch, head, driver margin).
    unsigned long long eff[QW_MAX_LAYER];
    unsigned long long total_eff = 0;
    for (int il = 0; il < n; il++) {
        unsigned long long lb = qw_gpu_layer_bytes(m, il, r->n_ctx);
        unsigned long long s0 = qw_gpu_state_range_bytes(m, 0, 0, r->n_ctx);
        unsigned long long s1 = qw_gpu_state_range_bytes(m, il, il + 1, r->n_ctx);
        eff[il] = lb + (s1 > s0 ? s1 - s0 : 0);
        total_eff += eff[il];
    }
    unsigned long long usable[GPU_MAX_SLOTS], fixed[GPU_MAX_SLOTS];
    unsigned long long reserve = 64ULL << 20;
    unsigned long long capsum = 0;
    for (int i = 0; i < nd; i++) {
        int last = i == nd - 1;
        fixed[i] = qw_gpu_stage_shared_bytes(m, r->n_ctx, last) + reserve;
        usable[i] = free_b[i] > fixed[i] ? free_b[i] - fixed[i] : 0;
        capsum += usable[i];
        if (getenv("KLLM_DBG_PLAN"))
            fprintf(stderr, "[plan] stage %d dev=%d: free=%llu MB fixed=%llu MB "
                            "cap=%llu MB\n", i, devs[i], free_b[i] >> 20,
                    fixed[i] >> 20, usable[i] >> 20);
    }
    int il0[GPU_MAX_SLOTS], il1[GPU_MAX_SLOTS];
    if (ncut > 0) {
        il0[0] = 0;
        for (int i = 0; i < nd; i++) {
            il1[i] = i < ncut ? cuts[i] : n;
            il0[i + 1] = il1[i];
        }
    } else {
        if (!capsum) {
            fprintf(stderr, "runtime: layer split: no usable VRAM across %d slots\n", nd);
            return -1;
        }
        // Allocate layer weight roughly in proportion to each slot's capacity.
        int il = 0;
        unsigned long long acc_cap = 0, acc_eff = 0;
        for (int i = 0; i < nd; i++) {
            il0[i] = il;
            if (i == nd - 1) { il1[i] = n; il = n; break; }
            acc_cap += usable[i];
            unsigned long long target = (unsigned long long)
                ((long double)total_eff * (long double)acc_cap / (long double)capsum);
            int max_end = n - (nd - 1 - i);   // leave one layer per later stage
            int end = i == 0 ? 0 : il;
            while (end < max_end) {
                unsigned long long next = acc_eff + eff[end];
                if (end >= il + 1 && next > target + (eff[end] / 2)) break;
                acc_eff = next;
                end++;
            }
            if (end <= il) end = il + 1;
            if (end > max_end) end = max_end;
            il1[i] = end;
            il = end;
        }
    }
    // Validate the plan against each slot's usable capacity.
    int bad = 0;
    for (int i = 0; i < nd; i++) {
        unsigned long long need = 0;
        int a = il0[i], b = il1[i];
        if (b <= a || a < 0 || b > n) { bad = 1; break; }
        for (int il = a; il < b; il++) need += eff[il];
        if (getenv("KLLM_DBG_PLAN"))
            fprintf(stderr, "[plan] stage %d layers [%d,%d): need=%llu MB "
                            "(weights+state), cap=%llu MB\n", i, a, b,
                    need >> 20, usable[i] >> 20);
        if (need > usable[i]) bad = 1;
    }
    if (bad) {
        fprintf(stderr, "runtime: layer split plan does not fit the selected devices\n");
        return -1;
    }
    // Upload one QwGpu per stage. Only the last stage owns the LM head.
    r->n_stages = nd;
    for (int i = 0; i < nd; i++) {
        r->stage_il0[i] = il0[i];
        r->stage_il1[i] = il1[i];
        r->sg[i] = qw_gpu_new_range(&r->m, r->n_ctx, il0[i], il1[i], i, i == nd - 1);
        if (!r->sg[i]) {
            fprintf(stderr, "runtime: GPU stage %d (layers [%d,%d)) upload failed: %s\n",
                    i, il0[i], il1[i], gpu_last_error());
            for (int j = 0; j < i; j++) {
                qw_gpu_free(r->sg[j]);
                r->sg[j] = NULL;
            }
            r->n_stages = 0;
            return -1;
        }
        if (getenv("KLLM_DBG_PLAN"))
            fprintf(stderr, "runtime: layer split stage %d on device %d: layers [%d,%d)\n",
                    i, devs[i], il0[i], il1[i]);
    }
    r->g = r->sg[0];
    for (int i = 0; i < nd; i++) qw_gpu_release_host(&r->m, r->sg[i]);
    // Leave the calling thread on stage 0; per-call entry points switch slots.
    if (gpu_slot_select(r->sg[0]->dev_slot)) return -1;
    return 0;
}
