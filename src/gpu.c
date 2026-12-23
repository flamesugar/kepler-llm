// gpu.c — minimal libcuda driver wrapper (no CUDA toolkit needed).
#define _GNU_SOURCE   // dladdr(), for locating kernels next to libkepler.so
#include "gpu.h"
#include "kl_device.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <unistd.h>
#include <time.h>
#include "clocksub.h"

// CUDA driver types and the GpuDriver table live in gpu_driver.h. Distinct
// struct tags for CUmodule/CUfunction make a module/function mix-up a compile
// error without pulling in the CUDA headers.
#include "gpu_driver.h"

// Every driver call goes through this table (filled by load_driver() below).
// Tests can pass a fake GpuDriver to gpu_caps_from_driver() without libcuda.
static GpuDriver g_drv;
// Engine-level device ops over the driver table (include/kl_device.h).
#define GD kl_device_for(&g_drv)

static void *culib;
static char errbuf[256];
static void *csym(const char *n) {
    void *p = dlsym(culib, n);
    if (!p) { snprintf(errbuf, sizeof errbuf, "missing symbol %s", n); return NULL; }
    return p;
}
static int g_driver_loaded;

// ---- per-slot CUDA state -------------------------------------------------
// One slot is one CUDA context on one physical device. Kernel caches and the
// small g_x/g_y scratch belongs to the context that created it, so a process
// driving several stages keeps all of it here and selects the slot on the
// calling thread. g_slot/g_bound_slot are thread-local: pipelined stages run
// on separate host threads, each bound to its own slot's context.
#define SHAPE_RULES_MAX 32
typedef struct {
    qfmt_t f; int M, K, R, W;
    CUfunction fn;   // loaded on first use; NULL until then
} ShapeRule;

typedef struct {
    CUdevice dev;
    CUcontext ctx;
    CUstream stream;                  // NULL until graph mode is enabled
    int dev_index;
    int inited;
    CUdeviceptr g_x, g_y;
    unsigned long long g_xbytes, g_ybytes;
    int warned_b[QF_NFMT];
    CUfunction fn[QF_NFMT];
    int fn_ok[QF_NFMT];
    CUfunction fnb[QF_NFMT][15];      // indexed by B-2
    int fnb_ok[QF_NFMT][15];
    int g_Rb[QF_NFMT][15], g_Wb[QF_NFMT][15];
    CUfunction fnt[QF_NFMT];
    int fnt_ok[QF_NFMT];
    int fnt_bad[QF_NFMT];
    CUfunction fn_q4_soa;
    int fn_q4_soa_ok;
    CUfunction fnb_q4_soa[7];         // B=2..8 indexed by B-2
    int fnb_q4_soa_ok[7];
    CUfunction fnt_q4_soa;
    int fnt_q4_soa_ok;
    int fnt_q4_soa_bad;
    ShapeRule g_rule[SHAPE_RULES_MAX];
    int g_nrule;
} GpuSlot;

static GpuSlot g_slots[GPU_MAX_SLOTS];
static _Thread_local int g_slot = 0;
static _Thread_local int g_bound_slot = -1;

// Drop cached single/batch/tile kernels for one format in every slot so a
// launch-config change loads the new tile (and retries absent tiles).
static void forget_format(qfmt_t f) {
    for (int sl = 0; sl < GPU_MAX_SLOTS; sl++) {
        g_slots[sl].fn_ok[f] = 0;
        memset(g_slots[sl].fnb_ok[f], 0, sizeof g_slots[sl].fnb_ok[f]);
        g_slots[sl].fnt_ok[f] = 0;
        g_slots[sl].fnt_bad[f] = 0;
    }
}
#define GS (&g_slots[g_slot])
#define S0 (&g_slots[0])

int gpu_use_stream(void) {
    if (GS->stream) return 0;
    int r = GD->stream_create(&g_drv, (void **)&GS->stream);
    if (r == -1) { snprintf(errbuf, sizeof errbuf, "no cuStreamCreate"); return -1; }
    if (r) { snprintf(errbuf, sizeof errbuf, "cuStreamCreate failed"); return -1; }
    return 0;
}
int gpu_capture_begin(GpuGraphSet *s, int slot) {
    if (!s || slot < 0 || slot >= GPU_GRAPH_SLOTS) return -1;
    if (gpu_use_stream()) return -1;
    int r = GD->capture_begin(&g_drv, GS->stream);
    if (r == -1) { snprintf(errbuf, sizeof errbuf, "no cuStreamBeginCapture"); return -1; }
    if (r) { snprintf(errbuf, sizeof errbuf, "beginCapture(%d)", r); return -1; }
    return 0;
}
int gpu_capture_end(GpuGraphSet *s, int slot) {
    if (!s || slot < 0 || slot >= GPU_GRAPH_SLOTS) return -1;
    void *g = NULL;
    int r = GD->capture_end(&g_drv, GS->stream, &g);
    if (r) { snprintf(errbuf, sizeof errbuf, "endCapture(%d)", r); return -1; }
    s->graph[slot] = g;
    r = GD->graph_instantiate(&g_drv, g, (void **)&s->exec[slot]);
    if (r == -1) { snprintf(errbuf, sizeof errbuf, "no graph instantiate"); return -1; }
    if (r) { snprintf(errbuf, sizeof errbuf, "instantiate(%d)", r); return -1; }
    if (getenv("KLLM_GRAPH_DEBUG"))
        fprintf(stderr, "[graph] captured slot %d set %p\n", slot, (void *)s);
    return 0;
}
int gpu_graph_launch(GpuGraphSet *s, int slot) {
    if (!s || slot < 0 || slot >= GPU_GRAPH_SLOTS || !s->exec[slot]) return -1;
    int r = GD->graph_launch(&g_drv, s->exec[slot], GS->stream);
    if (r) { snprintf(errbuf, sizeof errbuf, "graphLaunch(%d)", r); return -1; }
    return 0;
}
int gpu_graph_active(const GpuGraphSet *s, int slot) {
    return s && slot >= 0 && slot < GPU_GRAPH_SLOTS && s->exec[slot] != NULL;
}
void gpu_graph_free(GpuGraphSet *s) {
    if (!s) return;
    for (int i = 0; i < GPU_GRAPH_SLOTS; i++) {
        if (s->exec[i]) GD->graph_exec_free(&g_drv, s->exec[i]);
        if (s->graph[i]) GD->graph_free(&g_drv, s->graph[i]);
        s->exec[i] = NULL; s->graph[i] = NULL;
    }
}
int gpu_mem_h2d_async(unsigned long long dst, const void *src, size_t n) {
    int r = GD->h2d_async(&g_drv, dst, src, n, GS->stream);
    if (r == -1) r = GD->h2d(&g_drv, dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "H2D_async(%zu)=%d", n, r); return -1; }
    return 0;
}
int gpu_mem_d2h_async(void *dst, unsigned long long src, size_t n) {
    int r = GD->d2h_async(&g_drv, dst, src, n, GS->stream);
    if (r == -1) r = GD->d2h(&g_drv, dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "D2H_async(%zu)=%d", n, r); return -1; }
    return 0;
}
int gpu_stream_sync(void) {
    if (GS->stream && g_drv.cuStreamSynchronize) {
        int r = GD->stream_sync(&g_drv, GS->stream);
        if (r) { snprintf(errbuf, sizeof errbuf, "streamSync(%d)", r); return -1; }
        return 0;
    }
    GD->sync(&g_drv);
    return 0;
}

// ---- cross-stream copy support (host-RAM layer streaming) ----------------
void *gpu_compute_stream(void) { return GS->stream; }

int gpu_copy_stream_create(void **out) {
    if (!out) return -1;
    *out = NULL;
    int r = -1;
    if (GD->stream_create_nb) r = GD->stream_create_nb(&g_drv, out);
    if (r == -1) r = GD->stream_create(&g_drv, out);
    if (r == -1) { snprintf(errbuf, sizeof errbuf, "no stream support"); return -1; }
    if (r) { snprintf(errbuf, sizeof errbuf, "copy stream create(%d)", r); return -1; }
    return 0;
}

void gpu_stream_destroy(void *stream) {
    if (stream && GD->stream_destroy) GD->stream_destroy(&g_drv, stream);
}

int gpu_mem_h2d_on(unsigned long long dst, const void *src, size_t n, void *stream) {
    int r = GD->h2d_async(&g_drv, dst, src, n, stream ? stream : GS->stream);
    // Pageable host sources can be rejected by the async entry point; a
    // blocking copy still works (streaming uses existing model weights).
    if (r) r = GD->h2d(&g_drv, dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "H2D_on(%zu)=%d", n, r); return -1; }
    return 0;
}

int gpu_event_record_on(void *ev, void *stream) {
    if (!ev) return -1;
    int r = GD->event_record(&g_drv, ev, stream ? stream : GS->stream);
    if (r == -1) return -1;
    if (r) { snprintf(errbuf, sizeof errbuf, "eventRecord(%d)", r); return -1; }
    return 0;
}

int gpu_stream_wait_event(void *stream, void *ev) {
    if (!stream || !ev || !GD->stream_wait_event) return -1;
    int r = GD->stream_wait_event(&g_drv, stream, ev);
    if (r == -1) return -1;
    if (r) { snprintf(errbuf, sizeof errbuf, "streamWaitEvent(%d)", r); return -1; }
    return 0;
}

// Exact quantities gpu_upload() transfers for a tensor and a host packer that
// fills the same byte layout. Host-RAM streaming copies the same layout from
// the model's host buffers into a VRAM slot without per-tensor upload logic.
size_t gpu_tensor_sbytes(const QTensor *t) {
    if (!t || t->M <= 0 || t->K <= 0 || t->fmt == QF_F32) return 0;
    return (size_t)t->Mp * (size_t)t->nb * (t->mn ? 4 : 2);
}

size_t gpu_tensor_qbytes(const QTensor *t) {
    if (!t || t->M <= 0 || t->K <= 0) return 0;
    if (t->fmt == QF_F32) return (size_t)t->Mp * t->K * 4;
    size_t nb = (size_t)t->nb;
    if (t->fmt == QF_Q4 || t->fmt == QF_Q4K)
        return (size_t)t->Mp * nb * 16;
    return (size_t)t->Mp * t->K;
}

// The quantized source can be deinterleaved for the CPU while `raw_il` holds
// the original per-head q|gate order the GPU kernel expects.
typedef struct {
    const uint16_t *sc, *mn;
    const uint8_t *q;
    size_t nb;
} TensorSrc;

static void tensor_src(const QTensor *t, TensorSrc *s) {
    s->nb = (size_t)t->nb;
    s->sc = t->sc;
    s->mn = t->mn;
    s->q = t->q;
    if (t->raw_il) {
        size_t scb = (size_t)t->Mp * s->nb * 2;
        s->sc = (const uint16_t *)t->raw_il;
        s->mn = t->mn ? (const uint16_t *)((const char *)t->raw_il + scb) : NULL;
        s->q = (const uint8_t *)t->raw_il + scb * (t->mn ? 2 : 1);
    }
}

// Expose where the existing model buffers hold the device layout. Streaming
// copies straight from these pointers into its VRAM slot instead of allocating
// a second host slab, so the model's resident host weights are reused.
int gpu_tensor_host_src(const QTensor *t, const void **s, const void **q,
                        int *pack_s) {
    if (pack_s) *pack_s = 0;
    if (!t || !s || !q) return -1;
    *s = NULL;
    *q = NULL;
    if (t->fmt == QF_F32) {
        *q = t->f32_il ? t->f32_il : t->f32;
        return *q ? 0 : -1;
    }
    TensorSrc src;
    tensor_src(t, &src);
    *s = src.sc;
    *q = src.q;
    if (pack_s) *pack_s = t->mn != NULL;
    if (!src.q) return -1;
    if (gpu_tensor_sbytes(t) && !src.sc) return -1;
    return 0;
}

int gpu_tensor_pack_scales(const QTensor *t, void *dst_s) {
    if (!t || !dst_s || t->fmt == QF_F32 || !t->mn) return -1;
    TensorSrc src;
    tensor_src(t, &src);
    if (!src.sc || !src.mn) return -1;
    size_t n = (size_t)t->Mp * src.nb;
    uint32_t *sm = (uint32_t *)dst_s;
    for (size_t i = 0; i < n; i++)
        sm[i] = (uint32_t)src.sc[i] | ((uint32_t)src.mn[i] << 16);
    return 0;
}

int gpu_tensor_pack_host(const QTensor *t, void *dst_s, void *dst_q) {
    if (!t || !dst_q) return -1;
    if (t->fmt == QF_F32) {
        size_t qb = gpu_tensor_qbytes(t);
        const void *src = t->f32_il ? t->f32_il : t->f32;
        if (!src || !qb) return -1;
        memcpy(dst_q, src, qb);
        return 0;
    }
    TensorSrc src;
    tensor_src(t, &src);
    size_t sb = gpu_tensor_sbytes(t), qb = gpu_tensor_qbytes(t);
    if (!dst_s || !sb || !qb || !src.sc || !src.q) return -1;
    if (t->mn) {
        if (!src.mn) return -1;
        size_t n = (size_t)t->Mp * src.nb;
        uint32_t *sm = (uint32_t *)dst_s;
        for (size_t i = 0; i < n; i++)
            sm[i] = (uint32_t)src.sc[i] | ((uint32_t)src.mn[i] << 16);
    } else {
        memcpy(dst_s, src.sc, sb);
    }
    memcpy(dst_q, src.q, qb);
    return 0;
}

// Per-format launch config. Measured on GT 740M (2 SM) after the unroll work:
// every K-quant prefers 4 rows/warp; only Q8_0 gains from 8 (its 8-bit body is
// short enough to hide behind more independent rows).
static int g_R[QF_NFMT] = { [QF_Q4] = 4, [QF_Q4K] = 4, [QF_Q5K] = 4, [QF_Q6K] = 4, [QF_Q8] = 4, [QF_F32] = 2 };
static int g_W[QF_NFMT] = { [QF_Q4] = 4, [QF_Q4K] = 4, [QF_Q5K] = 4, [QF_Q6K] = 4, [QF_Q8] = 4, [QF_F32] = 4 };
// Batched kernels can need a different tile than the single-row one: Q8 uses
// R=8, but B=4 with R=8 needs 292 registers on sm_30. The B=4 Q8 kernel is
// generated as R=4W4 instead, so remember the tile actually loaded.
// Shared-memory batched tile (kernels/gen_gemm_smem.py). For B>=3 the x tile
// lives in shared memory instead of registers, so the 63-register cap no longer
// limits the batch width. Measured best tile for q4k/q5k/q6k on this card.
static int g_Rs[QF_NFMT] = { [QF_Q4K] = 2, [QF_Q5K] = 2, [QF_Q6K] = 2 };
static int g_Ws[QF_NFMT] = { [QF_Q4K] = 32, [QF_Q5K] = 32, [QF_Q6K] = 32 };

// Launch geometry space shared by the per-shape tuner and tools/sweep_model.
// 8:8 is deliberately absent: measured 2x slower than 4:4 on every format
// (32 warps = one block per SM on this 2-SM GPU).
const int kllm_cfg_R[] = {1, 2, 4, 8};
const int kllm_cfg_W[] = {2, 4};
const int kllm_ncfg_R = (int)(sizeof kllm_cfg_R / sizeof kllm_cfg_R[0]);
const int kllm_ncfg_W = (int)(sizeof kllm_cfg_W / sizeof kllm_cfg_W[0]);

// Per-shape launch overrides live in each slot's GpuSlot (see above).
static ShapeRule *shape_find(qfmt_t f, int M, int K) {
    for (int i = 0; i < GS->g_nrule; i++)
        if (GS->g_rule[i].f == f && GS->g_rule[i].M == M && GS->g_rule[i].K == K)
            return &GS->g_rule[i];
    return NULL;
}

// Look up the launch config that a launch of this shape would use; NULL if the
// per-format default applies.
const char *gpu_shape_cfg(qfmt_t f, int M, int K, int *R, int *W) {
    ShapeRule *r = shape_find(f, M, K);
    if (!r) return NULL;
    *R = r->R; *W = r->W;
    return "tuned";
}

#ifndef KLLM_KERNELS_DIR
#define KLLM_KERNELS_DIR "kernels"
#endif

static int dir_readable(const char *d) { return d && *d && access(d, R_OK) == 0; }

// Optional per-architecture kernel packs: a build can emit several sm_<N>
// directories (make kernel-packs SM_PACKS="30 50 61 75 86"). Pick the newest
// pack whose PTX target is not newer than the card; PTX is forward compatible
// but a pack for a newer SM will not assemble on an older one. When no pack
// matches, keep the flat kernels/ directory built for the local GPU.
static const char *apply_sm_pack(const char *base) {
    static char pack[4096];
    static const char *chosen;
    if (chosen) return chosen;

    const char *force = getenv("KLLM_SM_PACK");
    int sm = 0;
    if (force && *force) sm = atoi(force);
    else gpu_device_caps(&sm, NULL);   // 0 when there is no device
    if (sm <= 0) { chosen = base; return chosen; }

    static const int known[] = {
        30, 32, 35, 37, 50, 52, 53, 60, 61, 62, 70, 72, 75,
        80, 86, 87, 89, 90, 100, 103, 120, 121
    };
    // Walk down until a pack that actually exists: a card newer than the
    // newest installed pack still gets the nearest older one, which is
    // forward compatible, instead of falling back to the flat build.
    chosen = base;
    for (int i = (int)(sizeof known / sizeof known[0]) - 1; i >= 0; i--) {
        if (known[i] > sm) continue;
        snprintf(pack, sizeof pack, "%s/sm_%d", base, known[i]);
        if (dir_readable(pack)) { chosen = pack; break; }
    }
    if (getenv("KLLM_KERNELS_DEBUG"))
        fprintf(stderr, "[kernels] device sm_%d, base=%s, using %s\n", sm, base, chosen);
    return chosen;
}


// Check `base + rel` for a kernels directory; returns 1 and writes `out` on a
// hit. `rels` are tried in order.
static int probe_rels(const char *base, char *out, size_t cap) {
    static const char *rels[] = { "/kernels", "/../kernels", "/../kernels-llm/kernels" };
    for (size_t i = 0; i < sizeof rels / sizeof rels[0]; i++) {
        char cand[4200];
        snprintf(cand, sizeof cand, "%s%s", base, rels[i]);
        if (dir_readable(cand)) { snprintf(out, cap, "%s", cand); return 1; }
    }
    return 0;
}

// PTX directory. Resolution order:
//   1. $KLLM_KERNELS (explicit override, needed when embedding the .so);
//   2. next to / one level above the executable (installed `kepler`);
//   3. next to / one level above libkepler.so (Python/ctypes, any client).
// The compile-time KLLM_KERNELS_DIR is the fallback, i.e. "kernels" in the
// build tree.
const char *kllm_kernels_dir(void) {
    static char buf[4096];
    static int done;
    if (done) return buf;
    done = 1;

    const char *env = getenv("KLLM_KERNELS");
    if (dir_readable(env)) { snprintf(buf, sizeof buf, "%s", env); return buf; }

    snprintf(buf, sizeof buf, "%s", KLLM_KERNELS_DIR);

    char exe[4096];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            if (probe_rels(exe, buf, sizeof buf)) return apply_sm_pack(buf);
        }
    }

    // Embedding: the host executable is python or some app, so look relative
    // to this shared object instead. dladdr does not resolve for a static
    // build; the exe probe above already covers that case.
    Dl_info info;
    if (dladdr((void *)kllm_kernels_dir, &info) && info.dli_fname && info.dli_fname[0]) {
        char so[4096];
        snprintf(so, sizeof so, "%s", info.dli_fname);
        char *slash = strrchr(so, '/');
        if (slash) {
            *slash = 0;
            if (probe_rels(so, buf, sizeof buf)) return apply_sm_pack(buf);
        }
    }
    return apply_sm_pack(buf);
}


static const char *fmt_file(qfmt_t f) {
    switch (f) {
        case QF_Q4: return "gemv_q4"; case QF_Q4K: return "gemv_q4k"; case QF_Q5K: return "gemv_q5k";
        case QF_Q6K: return "gemv_q6k"; case QF_Q8: return "gemv_q8";
        case QF_F32: return "gemv_f32"; default: return NULL;
    }
}

int gpu_set_launch(int R, int W) {   // explicit override for every format
    for (int f = 0; f < QF_NFMT; f++) { g_R[f] = R; g_W[f] = W; forget_format((qfmt_t)f); }
    return 0;
}
int gpu_set_launch_fmt(qfmt_t f, int R, int W) {
    g_R[f] = R; g_W[f] = W;
    forget_format(f);
    return 0;
}

// Optional per-format override: KLLM_CFG="Q4_K=8:4,Q6_K=4:4,Q5_K=2:4,Q8_0=4:4,Q4_0=4:4"
static void parse_cfg(void) {
    const char *env = getenv("KLLM_CFG");
    if (!env) return;
    char buf[256];
    snprintf(buf, sizeof buf, "%s", env);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        char name[16]; int R = 0, W = 0;
        if (sscanf(tok, "%15[^=]=%d:%d", name, &R, &W) != 3) continue;
        for (int f = 0; f < QF_NFMT; f++)
            if (!strcmp(name, qf_name((qfmt_t)f))) {
                g_R[f] = R; g_W[f] = W;
                forget_format((qfmt_t)f);
            }
    }
}

// Load libcuda and the driver entry points. Idempotent; a failed load is not
// retried (the driver is either there or not). Device queries (enumeration,
// name, SM) use this path too, so they work before a context exists.
static int load_driver(void) {
    if (g_driver_loaded) return culib ? 0 : -1;
    g_driver_loaded = 1;
    culib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!culib) { snprintf(errbuf, sizeof errbuf, "%s", dlerror()); return -1; }
    GpuDriver *d = &g_drv;
    #define DGS(f, s) d->f = csym(s)
    DGS(cuInit, "cuInit");
    DGS(cuDeviceGet, "cuDeviceGet");
    DGS(cuCtxCreate, "cuCtxCreate_v2");
    DGS(cuCtxSetCurrent, "cuCtxSetCurrent");
    DGS(cuModuleLoadData, "cuModuleLoadData");
    DGS(cuModuleGetFunction, "cuModuleGetFunction");
    DGS(cuMemAlloc, "cuMemAlloc_v2");
    DGS(cuMemFree, "cuMemFree_v2");
    DGS(cuMemcpyHtoD, "cuMemcpyHtoD_v2");
    DGS(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    DGS(cuMemcpyDtoD, "cuMemcpyDtoD_v2");
    DGS(cuLaunchKernel, "cuLaunchKernel");
    DGS(cuCtxSynchronize, "cuCtxSynchronize");
    DGS(cuFuncGetAttribute, "cuFuncGetAttribute");
    DGS(cuMemGetInfo, "cuMemGetInfo_v2");
    DGS(cuDeviceGetName, "cuDeviceGetName");
    DGS(cuDeviceGetCount, "cuDeviceGetCount");
    DGS(cuDeviceTotalMem, "cuDeviceTotalMem_v2");
    DGS(cuDeviceGetAttribute, "cuDeviceGetAttribute");
    DGS(cuDriverGetVersion, "cuDriverGetVersion");
    d->cuCtxSetSharedMemConfig = dlsym(culib, "cuCtxSetSharedMemConfig");
    // Optional stream/graph/event entry points (CUDA 11+).
    d->cuStreamCreate = dlsym(culib, "cuStreamCreate_v2");
    if (!d->cuStreamCreate) d->cuStreamCreate = dlsym(culib, "cuStreamCreate");
    d->cuStreamDestroy = dlsym(culib, "cuStreamDestroy_v2");
    d->cuStreamSynchronize = dlsym(culib, "cuStreamSynchronize");
    d->cuStreamWaitEvent = dlsym(culib, "cuStreamWaitEvent");
    d->cuMemcpyHtoDAsync = dlsym(culib, "cuMemcpyHtoDAsync_v2");
    d->cuMemcpyDtoHAsync = dlsym(culib, "cuMemcpyDtoHAsync_v2");
    d->cuMemAllocHost = dlsym(culib, "cuMemAllocHost_v2");
    if (!d->cuMemAllocHost) d->cuMemAllocHost = dlsym(culib, "cuMemAllocHost");
    d->cuMemFreeHost = dlsym(culib, "cuMemFreeHost");
    d->cuStreamBeginCapture = dlsym(culib, "cuStreamBeginCapture");
    d->cuStreamEndCapture = dlsym(culib, "cuStreamEndCapture");
    d->cuGraphInstantiate = dlsym(culib, "cuGraphInstantiate");
    d->cuGraphInstantiateWithFlags = dlsym(culib, "cuGraphInstantiateWithFlags");
    d->cuGraphLaunch = dlsym(culib, "cuGraphLaunch");
    d->cuGraphExecDestroy = dlsym(culib, "cuGraphExecDestroy");
    d->cuGraphDestroy = dlsym(culib, "cuGraphDestroy");
    d->cuEventCreate = dlsym(culib, "cuEventCreate");
    d->cuEventRecord = dlsym(culib, "cuEventRecord");
    d->cuEventSynchronize = dlsym(culib, "cuEventSynchronize");
    d->cuEventElapsedTime = dlsym(culib, "cuEventElapsedTime");
    d->cuEventDestroy = dlsym(culib, "cuEventDestroy");
    d->cuModuleLoadDataEx = dlsym(culib, "cuModuleLoadDataEx");
    #undef DGS
    if (!d->cuInit || !d->cuDeviceGet || !d->cuCtxCreate ||
        !d->cuModuleLoadData || !d->cuModuleGetFunction ||
        !d->cuMemAlloc || !d->cuMemcpyHtoD || !d->cuMemcpyDtoH ||
        !d->cuLaunchKernel || !d->cuCtxSynchronize)
        return -1;
    return 0;
}

int gpu_slot_select(int slot) {
    if (slot < 0 || slot >= GPU_MAX_SLOTS) return -1;
    GpuSlot *S = &g_slots[slot];
    if (!S->inited) return -1;
    if (g_bound_slot != slot) {
        if (!g_drv.cuCtxSetCurrent) return -1;
        if (g_drv.cuCtxSetCurrent(S->ctx)) {
            snprintf(errbuf, sizeof errbuf, "cuCtxSetCurrent(slot %d) failed", slot);
            return -1;
        }
        g_bound_slot = slot;
    }
    g_slot = slot;
    return 0;
}

int gpu_slot_current(void) { return g_slot; }

int gpu_slot_device_index(int slot) {
    if (slot < 0 || slot >= GPU_MAX_SLOTS || !g_slots[slot].inited) return -1;
    return g_slots[slot].dev_index;
}

int gpu_slot_init(int slot, int dev_index) {
    if (slot < 0 || slot >= GPU_MAX_SLOTS) {
        snprintf(errbuf, sizeof errbuf, "slot %d out of range", slot);
        return -1;
    }
    if (dev_index < 0) dev_index = 0;
    GpuSlot *S = &g_slots[slot];
    if (S->inited) {
        if (S->dev_index != dev_index) {
            snprintf(errbuf, sizeof errbuf, "slot %d already on device %d",
                     slot, S->dev_index);
            return -1;
        }
        return gpu_slot_select(slot);
    }
    if (load_driver()) return -1;
    CUdevice dev; CUcontext ctx;
    CUresult rc = g_drv.cuInit(0);
    if (rc) {
        if (rc == 802)   // CUDA_ERROR_SYSTEM_NOT_YET_INITIALIZED
            snprintf(errbuf, sizeof errbuf,
                     "cuInit failed: error 802. On some Kepler cards this is a known "
                     "driver 470 userspace bug (nvidia-smi works, CUDA does not). "
                     "See INSTALL.md; CPU mode still works with KLLM_CPU=1");
        else
            snprintf(errbuf, sizeof errbuf, "cuInit failed: %d", (int)rc);
        return -1;
    }
    if (g_drv.cuDeviceGet(&dev, dev_index)) {
        snprintf(errbuf, sizeof errbuf,
                 "no CUDA device %d (set KLLM_DEVICE to a valid index)", dev_index);
        return -1;
    }
    if (g_drv.cuCtxCreate(&ctx, 0, dev)) {
        snprintf(errbuf, sizeof errbuf, "ctx create failed on device %d", dev_index);
        return -1;
    }
    // 8-byte shared memory banks avoid ld.shared.v2/.v4 bank conflicts on Kepler.
    if (g_drv.cuCtxSetSharedMemConfig) g_drv.cuCtxSetSharedMemConfig(2);
    S->dev = dev;
    S->ctx = ctx;
    S->dev_index = dev_index;
    S->inited = 1;
    S->stream = NULL;
    S->g_x = S->g_y = 0;
    S->g_xbytes = S->g_ybytes = 0;
    memset(S->warned_b, 0, sizeof S->warned_b);
    // Bind this thread to the fresh context and make its slot current.
    if (g_drv.cuCtxSetCurrent) {
        if (g_drv.cuCtxSetCurrent(ctx)) {
            snprintf(errbuf, sizeof errbuf, "cuCtxSetCurrent(slot %d) failed", slot);
            S->inited = 0;
            return -1;
        }
        g_bound_slot = slot;
    }
    g_slot = slot;
    parse_cfg();
    (void)kllm_kernels_dir();
    return 0;
}

int gpu_init(void) {
    if (S0->inited) return gpu_slot_select(0);
    // KLLM_DEVICE picks the physical device for the single-device path.
    const char *denv = getenv("KLLM_DEVICE");
    int devi = denv && *denv ? atoi(denv) : 0;
    return gpu_slot_init(0, devi);
}

// Make the current slot's context current on the calling thread.
int gpu_bind_thread(void) {
    if (g_slot < 0 || g_slot >= GPU_MAX_SLOTS || !GS->inited || !GS->ctx ||
        !g_drv.cuCtxSetCurrent) return -1;
    if (g_drv.cuCtxSetCurrent(GS->ctx)) return -1;
    g_bound_slot = g_slot;
    return 0;
}

static int slot_ready(void) {
    if (GS->inited) return 0;
    if (g_slot == 0) return gpu_init();
    snprintf(errbuf, sizeof errbuf, "CUDA slot %d is not initialized", g_slot);
    return -1;
}

int gpu_mem_info(unsigned long long *free_b, unsigned long long *total_b) {
    if (slot_ready()) return -1;
    size_t fr = 0, tot = 0;
    if (!g_drv.cuMemGetInfo || g_drv.cuMemGetInfo(&fr, &tot)) return -1;
    if (free_b) *free_b = fr;
    if (total_b) *total_b = tot;
    return 0;
}

int gpu_device_name(char *out, int cap) {
    if (slot_ready()) return -1;
    if (!g_drv.cuDeviceGetName || !out || cap <= 0) return -1;
    return g_drv.cuDeviceGetName(out, cap, GS->dev) ? -1 : 0;
}

int gpu_device_caps(int *sm, int *n_sm) {
    if (slot_ready()) return -1;
    int major = 0, minor = 0, nm = 0;
    if (g_drv.cuDeviceGetAttribute) {
        // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR and
        // MULTIPROCESSOR_COUNT; the numeric ids are stable in the driver ABI.
        g_drv.cuDeviceGetAttribute(&major, 75, GS->dev);
        g_drv.cuDeviceGetAttribute(&minor, 76, GS->dev);
        g_drv.cuDeviceGetAttribute(&nm, 16, GS->dev);
    }
    // Without attributes, keep the build-time SM as a best guess.
    if (major == 0) {
        const char *e = getenv("KLLM_SM");
        int v = e ? atoi(e) : 30;
        major = v / 10;
        minor = v % 10;
    }
    if (sm)   *sm = major * 10 + minor;
    if (n_sm) *n_sm = nm;
    return 0;
}

int gpu_driver_version(void) {
    if (load_driver()) return 0;
    int v = 0;
    if (g_drv.cuDriverGetVersion) g_drv.cuDriverGetVersion(&v);
    return v;
}

// -1 when the process cannot drive a device (missing libcuda, bad KLLM_DEVICE);
// 0 is a real device index, so callers must not treat it as "no GPU".
int gpu_device_index(void) { return slot_ready() ? -1 : GS->dev_index; }

// Number of CUDA devices the driver reports (0 when libcuda is missing).
int gpu_device_count(void) {
    if (load_driver()) return 0;
    if (g_drv.cuInit(0)) return 0;
    int n = 0;
    if (!g_drv.cuDeviceGetCount || g_drv.cuDeviceGetCount(&n)) return 0;
    return n;
}

// Stateless query of any installed device: no context is created, so this is
// safe for indices the process does not drive. name/sm/n_sm/total may be NULL.
// Free VRAM is only meaningful for the active device and is left to
// gpu_mem_info().
int gpu_query_device(int index, char *name, int cap, int *sm, int *n_sm,
                     unsigned long long *total_b) {
    if (load_driver()) return -1;
    CUresult rc = g_drv.cuInit(0);
    if (rc) { snprintf(errbuf, sizeof errbuf, "cuInit failed: %d", (int)rc); return -1; }
    int count = 0;
    if (g_drv.cuDeviceGetCount && g_drv.cuDeviceGetCount(&count) == 0 &&
        (index < 0 || index >= count)) {
        snprintf(errbuf, sizeof errbuf, "no CUDA device %d (%d present)", index, count);
        return -1;
    }
    CUdevice dev;
    if (g_drv.cuDeviceGet(&dev, index)) {
        snprintf(errbuf, sizeof errbuf, "no CUDA device %d", index);
        return -1;
    }
    if (name && cap > 0 && g_drv.cuDeviceGetName) g_drv.cuDeviceGetName(name, cap, dev);
    int major = 0, minor = 0, nm = 0;
    if (g_drv.cuDeviceGetAttribute) {
        g_drv.cuDeviceGetAttribute(&major, 75, dev);
        g_drv.cuDeviceGetAttribute(&minor, 76, dev);
        g_drv.cuDeviceGetAttribute(&nm, 16, dev);
    }
    if (sm) *sm = major * 10 + minor;
    if (n_sm) *n_sm = nm;
    if (total_b && g_drv.cuDeviceTotalMem) {
        size_t t = 0;
        if (!g_drv.cuDeviceTotalMem(&t, dev)) *total_b = t;
    }
    return 0;
}

int gpu_caps_from_driver(const GpuDriver *d, int index, int ctx_live,
                         GpuCaps *out, char *err, size_t errcap) {
    #define CAPS_ERR(...) do { \
        if (err && errcap) snprintf(err, errcap, __VA_ARGS__); \
        return -1; \
    } while (0)
    if (err && errcap) err[0] = '\0';
    if (!d) CAPS_ERR("no driver table");
    if (!out) CAPS_ERR("out is required");
    memset(out, 0, sizeof *out);
    if (!d->cuInit) CAPS_ERR("cuInit is missing");
    CUresult rc = d->cuInit(0);
    if (rc) CAPS_ERR("cuInit failed: %d", (int)rc);
    int count = 0;
    if (d->cuDeviceGetCount && d->cuDeviceGetCount(&count) == 0 &&
        (index < 0 || index >= count))
        CAPS_ERR("no CUDA device %d (%d present)", index, count);
    CUdevice dev;
    if (!d->cuDeviceGet || d->cuDeviceGet(&dev, index))
        CAPS_ERR("no CUDA device %d", index);
    out->index = index;
    if (d->cuDeviceGetName) d->cuDeviceGetName(out->name, sizeof out->name, dev);
    int major = 0, minor = 0, nm = 0, v = 0;
    if (d->cuDeviceGetAttribute) {
        d->cuDeviceGetAttribute(&major, 75, dev);
        d->cuDeviceGetAttribute(&minor, 76, dev);
        d->cuDeviceGetAttribute(&nm, 16, dev);
        out->sm = major * 10 + minor;
        if (!d->cuDeviceGetAttribute(&v, 1, dev)) out->max_threads = v;
        if (!d->cuDeviceGetAttribute(&v, 8, dev)) out->shared_mem = v;
        if (!d->cuDeviceGetAttribute(&v, 41, dev)) out->unified_addr = v != 0;
    }
    out->n_sm = nm;
    if (out->sm >= 53) out->has_fp16 = 1;
    if (out->sm >= 61) out->has_dp4a = 1;
    if (d->cuDriverGetVersion && !d->cuDriverGetVersion(&v))
        out->driver_version = v;
    out->has_graph = d->cuStreamBeginCapture && d->cuStreamEndCapture &&
                     d->cuGraphLaunch &&
                     (d->cuGraphInstantiateWithFlags || d->cuGraphInstantiate);
    if (d->cuDeviceTotalMem) {
        size_t t = 0;
        if (!d->cuDeviceTotalMem(&t, dev)) out->vram_total = t;
    }
    // Free memory is only meaningful on the context this process owns;
    // querying it must not create a hidden second context.
    if (ctx_live && d->cuMemGetInfo) {
        size_t fr = 0, tot = 0;
        if (!d->cuMemGetInfo(&fr, &tot)) {
            out->vram_free = fr;
            if (!out->vram_total) out->vram_total = tot;
        }
    }
    // Estimated bandwidth: memory clock (kHz) * bus width (bits) / 8 * 2
    // (double data rate). Zero when the driver does not expose the clocks.
    if (out->sm >= 30 && d->cuDeviceGetAttribute) {
        int clock_khz = 0, bus_bits = 0;
        d->cuDeviceGetAttribute(&clock_khz, 13, dev);
        d->cuDeviceGetAttribute(&bus_bits, 37, dev);
        if (clock_khz > 0 && bus_bits > 0)
            out->bandwidth = (unsigned long long)clock_khz * 1000ULL *
                             (unsigned long long)bus_bits / 8ULL * 2ULL;
    }
    #undef CAPS_ERR
    return 0;
}

int gpu_query_caps(int index, GpuCaps *out) {
    if (!out) return -1;
    memset(out, 0, sizeof *out);
    if (load_driver()) return -1;
    return gpu_caps_from_driver(&g_drv, index,
                                GS->inited && index == GS->dev_index,
                                out, errbuf, sizeof errbuf);
}

int gpu_graph_supported(void) {
    return g_drv.cuStreamBeginCapture && g_drv.cuStreamEndCapture && g_drv.cuGraphLaunch &&
           (g_drv.cuGraphInstantiateWithFlags || g_drv.cuGraphInstantiate);
}

// Read a PTX file into a NUL-terminated buffer. *opened distinguishes an open
// failure from a short read for the caller's error message.
static char *read_ptx_file(const char *path, size_t *len, int *opened) {
    if (opened) *opened = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (opened) *opened = 1;
    if (fseek(fp, 0, SEEK_END)) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET)) { fclose(fp); return NULL; }
    char *ptx = malloc((size_t)sz + 1);
    if (!ptx || fread(ptx, 1, (size_t)sz, fp) != (size_t)sz) {
        fclose(fp);
        free(ptx);
        return NULL;
    }
    ptx[sz] = 0;
    fclose(fp);
    if (len) *len = (size_t)sz;
    return ptx;
}

static CUfunction get_fn(qfmt_t f) {
    if (GS->fn_ok[f]) return GS->fn[f];
    const char *base = fmt_file(f);
    if (!base) { snprintf(errbuf, sizeof errbuf, "no kernel for fmt %d", f); return NULL; }
    char path[512];
    snprintf(path, sizeof path, "%s/%s_R%dW%d.ptx", kllm_kernels_dir(), base, g_R[f], g_W[f]);
    int opened = 0;
    char *ptx = read_ptx_file(path, NULL, &opened);
    if (!ptx) {
        if (!opened) snprintf(errbuf, sizeof errbuf, "cannot open %s", path);
        else snprintf(errbuf, sizeof errbuf, "read %s", path);
        return NULL;
    }
    void *mod = NULL;
    int r = GD->module_load(&g_drv, ptx, &mod);
    free(ptx);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuModuleLoadData(%s) = %d", path, r); return NULL; }
    if (GD->module_fn(&g_drv, mod, "gemv", (void **)&GS->fn[f])) { snprintf(errbuf, sizeof errbuf, "no gemv in %s", path); return NULL; }
    if (g_drv.cuFuncGetAttribute) {
        int nregs = 0, smem = 0;
        GD->fn_attr(&g_drv, GS->fn[f], 1, &smem); GD->fn_attr(&g_drv, GS->fn[f], 4, &nregs);
        fprintf(stderr, "[gpu] %-6s regs=%d smem=%d (R=%d W=%d)\n", qf_name(f), nregs, smem, g_R[f], g_W[f]);
    }
    GS->fn_ok[f] = 1;
    return GS->fn[f];
}

// Load the B-token variant of the same format. Layout and launch geometry are
// identical to the single-token kernel -- only the body repeats the FMA over B
// input rows, so the weight load and the nibble/scale decode are amortised.
static CUfunction get_fnb(qfmt_t f, int B) {
    if (B < 2 || B > 16) { snprintf(errbuf, sizeof errbuf, "unsupported batch %d", B); return NULL; }
    int bi = B - 2;
    if (GS->fnb_ok[f][bi]) return GS->fnb[f][bi];
    const char *base = fmt_file(f);
    if (!base) { snprintf(errbuf, sizeof errbuf, "no kernel for fmt %d", f); return NULL; }
    char path[512];
    int rr = g_R[f], ww = g_W[f];
    snprintf(path, sizeof path, "%s/gemv_b%d_%s_R%dW%d.ptx", kllm_kernels_dir(), B, base + 5, rr, ww);
    // B>=3: prefer the shared-memory tile when this format has one. It keeps the
    // batch width off the 63-register budget; the register kernel stays the B=2
    // path and the fallback for formats without a shared-memory generator.
    char *ptx = NULL;
    if (B >= 3 && g_Rs[f] > 0) {
        int sr = g_Rs[f], sw = g_Ws[f];
        char spath[512];
        snprintf(spath, sizeof spath, "%s/gemv_b%d_%s_R%dW%d.ptx", kllm_kernels_dir(), B, base + 5, sr, sw);
        ptx = read_ptx_file(spath, NULL, NULL);
        if (ptx) { rr = sr; ww = sw; snprintf(path, sizeof path, "%s", spath); }
    }
    if (!ptx) ptx = read_ptx_file(path, NULL, NULL);
    if (!ptx && B == 4 && f == QF_Q8) {
        rr = 4; ww = 4;
        snprintf(path, sizeof path, "%s/gemv_b4_%s_R4W4.ptx", kllm_kernels_dir(), base + 5);
        ptx = read_ptx_file(path, NULL, NULL);
    }
    if (!ptx) { snprintf(errbuf, sizeof errbuf, "cannot open %s", path); return NULL; }
    void *mod = NULL;
    int r = GD->module_load(&g_drv, ptx, &mod);
    free(ptx);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuModuleLoadData(%s) = %d", path, r); return NULL; }
    if (GD->module_fn(&g_drv, mod, "gemv", (void **)&GS->fnb[f][bi])) { snprintf(errbuf, sizeof errbuf, "no gemv in %s", path); return NULL; }
    GS->g_Rb[f][bi] = rr; GS->g_Wb[f][bi] = ww;
    if (g_drv.cuFuncGetAttribute) {
        int nregs = 0, smem = 0, lmem = 0;
        GD->fn_attr(&g_drv, GS->fnb[f][bi], 1, &smem); GD->fn_attr(&g_drv, GS->fnb[f][bi], 4, &nregs);
        GD->fn_attr(&g_drv, GS->fnb[f][bi], 3, &lmem);
        fprintf(stderr, "[gpu] %-6s B=%d regs=%d smem=%d lmem=%d (R=%d W=%d)\n", qf_name(f), B, nregs, smem, lmem, rr, ww);
    }
    GS->fnb_ok[f][bi] = 1;
    return GS->fnb[f][bi];
}

// --- Q4_0 SoA-8 row-interleaved layout --------------------------------------
// gpu_upload() packs QF_Q4 tensors with K % 256 == 0 and Mp % 8 == 0 into
// 8-row groups: per (row group, 256-column chunk, row pair) the 32 lanes hold
// two rows' nibbles v4.u32-interleaved, scales fp16 pair-interleaved. The
// kernels then stream one contiguous 1024B weight run per warp and skip the
// per-block dequant round-trips of the row-major layout. KLLM_NO_Q4_SOA=1
// disables the path entirely (row-major upload as before).
static int want_q4_soa8(qfmt_t fmt, int Mp, int K) {
    static int env_no = -1;
    if (env_no < 0) {
        const char *e = getenv("KLLM_NO_Q4_SOA");
        env_no = (e && atoi(e) != 0) ? 1 : 0;
    }
    return !env_no && fmt == QF_Q4 && K > 0 && (K % 256) == 0 && Mp > 0 && (Mp % 8) == 0;
}

static int q4_pack_soa8(const uint16_t *sc_src, const uint8_t *q_src,
                        int M, int Mp, int K,
                        uint16_t **s_out, uint32_t **q_out) {
    int nb = K / 32, nc = K / 256, nrg = Mp / 8;
    size_t ns = (size_t)nrg * nc * 2 * 8 * 4;
    size_t nq = (size_t)nrg * nc * 2 * 32 * 4;
    uint16_t *so = calloc(ns, 2);
    uint32_t *qo = calloc(nq, 4);
    if (!so || !qo) { free(so); free(qo); return -1; }
    const uint32_t *q32 = (const uint32_t *)q_src;
    int row_u32 = nb * 4;
    for (int rg = 0; rg < nrg; rg++) {
        int r0 = rg * 8;
        for (int c = 0; c < nc; c++) {
            for (int pair = 0; pair < 4; pair++) {
                size_t qbase = (((size_t)rg * nc + c) * 4 + pair) * 32 * 2;
                size_t sbase = (((size_t)rg * nc + c) * 4 + pair) * 8 * 2;
                for (int lane = 0; lane < 32; lane++) {
                    int br = lane >> 2, g = lane & 3;
                    for (int rr = 0; rr < 2; rr++) {
                        int r = r0 + pair * 2 + rr;
                        qo[qbase + lane * 2 + rr] =
                            (r < M) ? q32[(size_t)r * row_u32 + (c * 8 + br) * 4 + g] : 0u;
                    }
                }
                for (int br = 0; br < 8; br++) {
                    for (int rr = 0; rr < 2; rr++) {
                        int r = r0 + pair * 2 + rr;
                        so[sbase + br * 2 + rr] =
                            (r < M) ? sc_src[(size_t)r * nb + c * 8 + br] : 0u;
                    }
                }
            }
        }
    }
    *s_out = so; *q_out = qo;
    return 0;
}

static CUfunction get_fn_q4_soa(void) {
    if (GS->fn_q4_soa_ok) return GS->fn_q4_soa;
    char path[512];
    snprintf(path, sizeof path, "%s/gemv_q4_soa8_R8W4.ptx", kllm_kernels_dir());
    CUfunction f = NULL;
    if (gpu_load_module(path, "gemv", (void **)&f)) return NULL;
    GS->fn_q4_soa = f;
    GS->fn_q4_soa_ok = 1;
    if (g_drv.cuFuncGetAttribute && GS->dev_index == 0) {
        int nregs = 0, smem = 0, lmem = 0;
        GD->fn_attr(&g_drv, f, 1, &smem); GD->fn_attr(&g_drv, f, 4, &nregs);
        GD->fn_attr(&g_drv, f, 3, &lmem);
        fprintf(stderr, "[gpu] Q4_SoA regs=%d smem=%d lmem=%d (R=8 W=4)\n", nregs, smem, lmem);
    }
    return f;
}

static CUfunction get_fnb_q4_soa(int B, int *rb_out, int *wb_out) {
    if (B < 2 || B > 8) return NULL;
    int bi = B - 2;
    // B=2 uses the R=8 W=4 prmt kernel and B=3 the R=4 W=16 smem+prmt kernel;
    // both beat the generic R=2 W=32 smem kernel on Kepler (see gpu_gemv_b_dev).
    int rr = (B == 2) ? 8 : ((B == 3) ? 4 : 2);
    int ww = (B == 2) ? 4 : ((B == 3) ? 16 : 32);
    if (rb_out) *rb_out = rr;
    if (wb_out) *wb_out = ww;
    if (GS->fnb_q4_soa_ok[bi]) return GS->fnb_q4_soa[bi];
    char path[512];
    snprintf(path, sizeof path, "%s/gemv_b%d_q4_soa8_R%dW%d.ptx", kllm_kernels_dir(), B, rr, ww);
    CUfunction f = NULL;
    if (gpu_load_module(path, "gemv", (void **)&f)) return NULL;
    GS->fnb_q4_soa[bi] = f;
    GS->fnb_q4_soa_ok[bi] = 1;
    if (g_drv.cuFuncGetAttribute) {
        int nregs = 0, smem = 0, lmem = 0;
        GD->fn_attr(&g_drv, f, 1, &smem); GD->fn_attr(&g_drv, f, 4, &nregs);
        GD->fn_attr(&g_drv, f, 3, &lmem);
        fprintf(stderr, "[gpu] Q4_SoA B=%d regs=%d smem=%d lmem=%d (R=%d W=%d)\n", B, nregs, smem, lmem, rr, ww);
    }
    return f;
}

static CUfunction get_tile_q4_soa(void) {
    if (GS->fnt_q4_soa_ok) return GS->fnt_q4_soa;
    if (GS->fnt_q4_soa_bad) return NULL;
    char path[512];
    snprintf(path, sizeof path, "%s/gemm_tile_q4_soa8.ptx", kllm_kernels_dir());
    CUfunction f = NULL;
    if (gpu_load_module(path, "gemv", (void **)&f)) { GS->fnt_q4_soa_bad = 1; return NULL; }
    GS->fnt_q4_soa = f;
    GS->fnt_q4_soa_ok = 1;
    return f;
}

static int launch_b(GpuTensor *g, unsigned long long xdev, unsigned long long ydev, int B) {
    if (g->fmt == QF_Q4 && g->soa == 8) {
        int rb = 0, wb = 0;
        CUfunction f = get_fnb_q4_soa(B, &rb, &wb);
        if (!f) return -1;
        void *args[] = { &g->s, &g->mn, &g->q, &xdev, &ydev, &g->M, &g->K };
        unsigned span = (unsigned)(wb * rb);
        unsigned grid = (unsigned)((g->M + span - 1) / span);
        int r = GD->launch(&g_drv, f, grid, 1, 1, (unsigned)(wb * 32), 1, 1, 0, GS->stream, args);
        if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel soa b%d (%d)", B, r); return -1; }
        return 0;
    }
    CUfunction f = get_fnb(g->fmt, B);
    if (!f) return -1;
    void *args[] = { &g->s, &g->mn, &g->q, &xdev, &ydev, &g->M, &g->K };
    int rb = GS->g_Rb[g->fmt][B - 2], wb = GS->g_Wb[g->fmt][B - 2];
    unsigned span = (unsigned)(wb * rb);
    unsigned grid = (unsigned)((g->M + span - 1) / span);
    int r = GD->launch(&g_drv, f, grid, 1, 1, (unsigned)(wb * 32), 1, 1, 0, GS->stream, args);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel b%d (%d)", B, r); return -1; }
    return 0;
}

// --- tiled prefill GEMM ---------------------------------------------------
// gemm_tile_<fmt>.ptx is generated by kernels/gen_gemm_tile.py. It computes a
// 64x64 output tile per block, dequantising each 32-value weight chunk into
// shared memory once and reusing it for all 64 tokens. Missing kernels are not
// fatal: the caller falls back to the row GEMV.
static CUfunction get_tile(qfmt_t f) {
    if (f < 0 || f >= QF_NFMT) return NULL;
    if (GS->fnt_ok[f]) return GS->fnt[f];
    if (GS->fnt_bad[f]) return NULL;
    const char *base = fmt_file(f);
    if (!base) { GS->fnt_bad[f] = 1; return NULL; }
    char path[512];
    snprintf(path, sizeof path, "%s/gemm_tile_%s.ptx", kllm_kernels_dir(), base + 5);
    char *ptx = read_ptx_file(path, NULL, NULL);
    if (!ptx) { GS->fnt_bad[f] = 1; return NULL; }
    void *mod = NULL;
    int r = GD->module_load(&g_drv, ptx, &mod);
    free(ptx);
    if (r) { GS->fnt_bad[f] = 1; return NULL; }
    if (GD->module_fn(&g_drv, mod, "gemv", (void **)&GS->fnt[f])) { GS->fnt_bad[f] = 1; return NULL; }
    GS->fnt_ok[f] = 1;
    return GS->fnt[f];
}

// Tile availability for a format. `soa` is the layout of the tensor that would
// use it (0 = row-major, 8 = Q4_0 SoA-8): a SoA-8 tensor has its own tile PTX,
// and the row-major gemm_tile_q4.ptx must never answer for it.
int gpu_tile_available(qfmt_t f, int soa) {
    if (f == QF_Q4 && soa == 8) return get_tile_q4_soa() != NULL;
    return get_tile(f) != NULL;
}

static int launch_tile_gy(GpuTensor *g, unsigned long long xdev, unsigned long long ydev, unsigned gy) {
    CUfunction f = (g->fmt == QF_Q4 && g->soa == 8) ? get_tile_q4_soa() : get_tile(g->fmt);
    if (!f) return -1;
    void *args[] = { &g->s, &g->mn, &g->q, &xdev, &ydev, &g->M, &g->K };
    unsigned grid = (unsigned)((g->M + 63) / 64);
    int r = GD->launch(&g_drv, f, grid, gy, 1, 256, 1, 1, 0, GS->stream, args);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel tile (%d)", r); return -1; }
    return 0;
}

static int launch_tile(GpuTensor *g, unsigned long long xdev, unsigned long long ydev) {
    return launch_tile_gy(g, xdev, ydev, 1);
}

int gpu_gemv_tile_dev(GpuTensor *g, unsigned long long xdev, unsigned long long ydev) {
    errbuf[0] = 0;
    return launch_tile(g, xdev, ydev);
}

int gpu_gemv_b_dev(GpuTensor *g, unsigned long long xdev, unsigned long long ydev, int B) {
    errbuf[0] = 0;
    if (B >= 64 && (B % 64) == 0) {
        if ((g->fmt == QF_Q4 && g->soa == 8) ? get_tile_q4_soa() != NULL : get_tile(g->fmt) != NULL)
            return launch_tile_gy(g, xdev, ydev, (unsigned)(B / 64));
        return -1;   // caller chose the tile width; no silent narrow fallback
    }
    if (B == 1) return gpu_gemv_dev(g, xdev, ydev);
    if (B < 2 || B > 16) { snprintf(errbuf, sizeof errbuf, "unsupported batch %d", B); return -1; }
    if (g->fmt == QF_Q4 && g->soa == 8) {
        // B=2 (R=8 W=4 prmt, smem=0, lmem=0) and B=3 (R=4 W=16 smem+prmt, lmem=0)
        // outperform B=4..6 R=2 W=32 smem by 15-35% on Kepler sm_30 because they
        // avoid bar.sync stalls and keep contiguous 1024B weight streams.
        // The 2xB2 / B3+B2 / 3xB2 decomposition is GK104-specific: later chips
        // have global L1/LDG and the single R=2 W=32 smem kernel wins there,
        // so gate it on sm == 30 (KLLM_NO_Q4_SOA=1 still disables SoA-8 entirely).
        static int sm30 = -1;
        if (sm30 < 0) { int sm = 0; gpu_device_caps(&sm, NULL); sm30 = (sm == 30); }
        if (sm30 && B == 4 && get_fnb_q4_soa(2, NULL, NULL)) {
            if (launch_b(g, xdev, ydev, 2)) return -1;
            return launch_b(g, xdev + (unsigned long long)2 * g->K * 4,
                            ydev + (unsigned long long)2 * g->M * 4, 2);
        }
        if (sm30 && B == 5 && get_fnb_q4_soa(3, NULL, NULL) && get_fnb_q4_soa(2, NULL, NULL)) {
            if (launch_b(g, xdev, ydev, 3)) return -1;
            return launch_b(g, xdev + (unsigned long long)3 * g->K * 4,
                            ydev + (unsigned long long)3 * g->M * 4, 2);
        }
        if (sm30 && B == 6 && get_fnb_q4_soa(2, NULL, NULL)) {
            for (int off = 0; off < 6; off += 2) {
                if (launch_b(g, xdev + (unsigned long long)off * g->K * 4,
                             ydev + (unsigned long long)off * g->M * 4, 2)) return -1;
            }
            return 0;
        }
        if (B <= 8 && get_fnb_q4_soa(B, NULL, NULL))
            return launch_b(g, xdev, ydev, B);
        for (int b = 0; b < B; b++) {
            if (gpu_gemv_dev(g, xdev + (unsigned long long)b * g->K * 4,
                             ydev + (unsigned long long)b * g->M * 4)) return -1;
        }
        return 0;
    }
    if (!get_fnb(g->fmt, B)) {
        // A missing batched .ptx must never turn into silent zeros: run B
        // single-row launches instead. The caller (prefill) keeps its state
        // consistent, only the GEMV is slower.
        if (g->fmt >= 0 && g->fmt < QF_NFMT && !GS->warned_b[g->fmt]) {
            GS->warned_b[g->fmt] = 1;
            fprintf(stderr, "[gpu] no %s B=%d kernel (%s); falling back to single rows\n",
                    qf_name(g->fmt), B, errbuf);
        }
        for (int b = 0; b < B; b++) {
            if (gpu_gemv_dev(g, xdev + (unsigned long long)b * g->K * 4,
                             ydev + (unsigned long long)b * g->M * 4)) return -1;
        }
        return 0;
    }
    return launch_b(g, xdev, ydev, B);
}

// Bench a batched launch. x is B*K, y is B*M, both device-side and untimed.
double gpu_bench_b(GpuTensor *g, int B, int iters) {
    CUdeviceptr xb = 0, yb = 0;
    if (GD->mem_alloc(&g_drv, (size_t)g->K * 4 * B, &xb)) return -1;
    if (GD->mem_alloc(&g_drv, (size_t)g->M * 4 * B, &yb)) { GD->mem_free(&g_drv, xb); return -1; }
    float *hx = malloc((size_t)g->K * 4 * B);
    for (int i = 0; i < g->K * B; i++) hx[i] = (float)(i % 17) * 0.01f;
    GD->h2d(&g_drv, xb, hx, (size_t)g->K * 4 * B);
    free(hx);
    // Route through gpu_gemv_b_dev so the benchmark measures the same dispatch
    // production uses: SoA-8 tile (B=64), the sm_30 B=4/5/6 decomposition, and
    // the single-kernel / per-row fallbacks. A bare launch_tile/launch_b split
    // would misreport SoA-8 tensors (row-major kernels or wrong B path).
    for (int i = 0; i < 10; i++) if (gpu_gemv_b_dev(g, xb, yb, B)) { GD->mem_free(&g_drv, xb); GD->mem_free(&g_drv, yb); return -1; }
    GD->sync(&g_drv);
    double best = 1e30;
    for (int round = 0; round < 3; round++) {
        double t0 = kllm_now_ms();
        for (int i = 0; i < iters; i++) if (gpu_gemv_b_dev(g, xb, yb, B)) { GD->mem_free(&g_drv, xb); GD->mem_free(&g_drv, yb); return -1; }
        GD->sync(&g_drv);
        double ms = kllm_dt_ms(t0) / iters;
        if (ms < best) best = ms;
    }
    GD->mem_free(&g_drv, xb); GD->mem_free(&g_drv, yb);
    return best;
}

int gpu_alloc_xy(int kmax, int mmax) {
    if (kmax <= 0 || mmax <= 0) return 0;
    // One shared scratch pair per context; grow it when a model used later in
    // the same slot needs a larger shape (two models can share a slot).
    unsigned long long need_x = (unsigned long long)kmax * 4;
    unsigned long long need_y = (unsigned long long)mmax * 4;
    if (GS->g_x && GS->g_y && GS->g_xbytes >= need_x && GS->g_ybytes >= need_y)
        return 0;
    CUdeviceptr nx = 0, ny = 0;
    if (GD->mem_alloc(&g_drv, (size_t)need_x, &nx)) return -1;
    if (GD->mem_alloc(&g_drv, (size_t)need_y, &ny)) {
        GD->mem_free(&g_drv, nx);
        return -1;
    }
    if (GS->g_x) GD->mem_free(&g_drv, GS->g_x);
    if (GS->g_y) GD->mem_free(&g_drv, GS->g_y);
    GS->g_x = nx; GS->g_y = ny;
    GS->g_xbytes = need_x; GS->g_ybytes = need_y;
    return 0;
}

int gpu_upload(GpuTensor *g, const QTensor *t) {
    g->fmt = t->fmt; g->M = t->Mp; g->Mlog = t->M; g->K = t->K; g->soa = 0;
    errbuf[0] = 0;
    // Q4_0 kernels (row-major and SoA-8 alike) stream K in 256-element chunks
    // (nc = K >> 8); a K that is not a multiple of 256 yields nc=0 -> dropped
    // tails at B=1/2 and an underflowed chunk count (CUDA error 700) at B>=3.
    // Fail loudly here instead. All Qwen3.5 hidden/ffn sizes are multiples.
    if (t->fmt == QF_Q4 && t->K % 256) {
        snprintf(errbuf, sizeof errbuf, "Q4_0 gpu gemv needs K %% 256 == 0 (K=%d)", t->K);
        return -1;
    }
    if (!get_fn(t->fmt)) return -1;
    if (t->fmt == QF_F32) {
        // Dense fp32 row-major, plain dot product (gen_gemv_f32.py). The
        // kernel loads 128 floats per warp iteration, so K must be a multiple
        // of 128 (all Qwen3.5 hidden/ffn sizes are).
        if (t->K % 128) {
            snprintf(errbuf, sizeof errbuf, "F32 gpu gemv needs K %% 128 == 0 (K=%d)", t->K);
            return -1;
        }
        size_t qb = (size_t)t->Mp * t->K * 4;
        CUresult r = GD->mem_alloc(&g_drv, qb, &g->q);
        if (r) { snprintf(errbuf, sizeof errbuf, "cuMemAlloc f32 quants (%d)", r); return -1; }
        if ((r = GD->h2d(&g_drv, g->q, t->f32_il ? t->f32_il : t->f32, qb))) {
            snprintf(errbuf, sizeof errbuf, "H2D f32 quants (%d)", r); return -1;
        }
        g->s = g->mn = 0;
        g->ready = 1;
        return 0;
    }
    TensorSrc src;
    tensor_src(t, &src);
    CUresult r;
    if (t->mn) {
        // Q4_K/Q5_K: pack (scale, min) into one u32 per 32-weight block. The
        // kernel then issues one coalesced 4-byte load per chunk instead of two
        // scattered 2-byte ones, and the 32 B sector carries data we use.
        // Measured on Q4_K: 11.8 -> ~15.5 GB/s.
        size_t n = (size_t)t->Mp * src.nb;
        uint32_t *sm = malloc(n * 4);
        if (!sm) { snprintf(errbuf, sizeof errbuf, "oom packing scales"); return -1; }
        for (size_t i = 0; i < n; i++)
            sm[i] = (uint32_t)src.sc[i] | ((uint32_t)src.mn[i] << 16);
        if ((r = GD->mem_alloc(&g_drv, n * 4, &g->s))) { free(sm); snprintf(errbuf, sizeof errbuf, "cuMemAlloc sm (%d)", r); return -1; }
        if ((r = GD->h2d(&g_drv, g->s, sm, n * 4))) { free(sm); snprintf(errbuf, sizeof errbuf, "H2D sm (%d)", r); return -1; }
        free(sm);
        g->mn = g->s;
    } else if (want_q4_soa8(t->fmt, t->Mp, t->K) && get_fn_q4_soa()) {
        // Q4_0 with K % 256 == 0 and Mp % 8 == 0: repack into the SoA-8
        // row-interleaved layout (gen_q4_soa.py kernels). Same total bytes as
        // the row-major upload, but each warp streams one contiguous 1024 B
        // weight chunk instead of K/32 scattered blocks.
        uint16_t *so = NULL; uint32_t *qo = NULL;
        if (q4_pack_soa8(src.sc, src.q, t->M, t->Mp, t->K, &so, &qo)) {
            snprintf(errbuf, sizeof errbuf, "oom packing q4 soa8"); return -1;
        }
        size_t sb = (size_t)t->Mp * src.nb * 2;
        size_t qb = (size_t)t->Mp * src.nb * 16;
        if ((r = GD->mem_alloc(&g_drv, sb, &g->s)) || (r = GD->h2d(&g_drv, g->s, so, sb))) {
            free(so); free(qo); snprintf(errbuf, sizeof errbuf, "upload q4 soa8 scales (%d)", r); return -1;
        }
        if ((r = GD->mem_alloc(&g_drv, qb, &g->q)) || (r = GD->h2d(&g_drv, g->q, qo, qb))) {
            free(so); free(qo); GD->mem_free(&g_drv, g->s); g->s = 0;
            snprintf(errbuf, sizeof errbuf, "upload q4 soa8 quants (%d)", r); return -1;
        }
        free(so); free(qo);
        g->mn = g->s;
        g->soa = 8;
        g->ready = 1;
        return 0;
    } else {
        size_t sb = gpu_tensor_sbytes(t);
        if ((r = GD->mem_alloc(&g_drv, sb, &g->s))) { snprintf(errbuf, sizeof errbuf, "cuMemAlloc scales (%d)", r); return -1; }
        if ((r = GD->h2d(&g_drv, g->s, src.sc, sb))) { snprintf(errbuf, sizeof errbuf, "H2D scales (%d)", r); return -1; }
        g->mn = g->s;
    }
    size_t qb = gpu_tensor_qbytes(t);
    if ((r = GD->mem_alloc(&g_drv, qb, &g->q))) { snprintf(errbuf, sizeof errbuf, "cuMemAlloc quants (%d)", r); return -1; }
    if ((r = GD->h2d(&g_drv, g->q, src.q, qb))) { snprintf(errbuf, sizeof errbuf, "H2D quants (%d)", r); return -1; }
    g->ready = 1;
    return 0;
}

void gpu_free_tensor(GpuTensor *g) {
    if (!g->ready) return;
    if (g->s) GD->mem_free(&g_drv, g->s);
    if (g->mn && g->mn != g->s) GD->mem_free(&g_drv, g->mn);
    if (g->q) GD->mem_free(&g_drv, g->q);
    memset(g, 0, sizeof *g);
}

static int launch_nosync(GpuTensor *g) {
    if (g->fmt == QF_Q4 && g->soa == 8) {
        CUfunction f = get_fn_q4_soa();
        if (!f) return -1;
        void *args[] = { &g->s, &g->mn, &g->q, &GS->g_x, &GS->g_y, &g->M, &g->K };
        unsigned grid = (unsigned)((g->M + 31) / 32);
        int r = GD->launch(&g_drv, f, grid, 1, 1, 128, 1, 1, 0, GS->stream, args);
        if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel soa (%d)", r); return -1; }
        return 0;
    }
    CUfunction f = get_fn(g->fmt);
    if (!f) return -1;
    void *args[] = { &g->s, &g->mn, &g->q, &GS->g_x, &GS->g_y, &g->M, &g->K };
    unsigned span = (unsigned)(g_W[g->fmt] * g_R[g->fmt]);
    unsigned grid = (unsigned)((g->M + span - 1) / span);
    int r = GD->launch(&g_drv, f, grid, 1, 1, (unsigned)(g_W[g->fmt] * 32), 1, 1, 0, GS->stream, args);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel (%d)", r); return -1; }
    return 0;
}

static int launch(GpuTensor *g) {
    if (launch_nosync(g)) return -1;
    int r;
    if ((r = GD->sync(&g_drv))) { snprintf(errbuf, sizeof errbuf, "launch sync (%d)", r); return -1; }
    return 0;
}

void gpu_gemv_sync(GpuTensor *g, const float *x, float *y) {
    CUresult r;
    errbuf[0] = 0;
    if ((r = GD->h2d(&g_drv, (CUdeviceptr)GS->g_x, x, (size_t)g->K * 4))) { snprintf(errbuf, sizeof errbuf, "H2D x (%d)", r); return; }
    if (launch(g)) return;
    if ((r = GD->d2h(&g_drv, y, (CUdeviceptr)GS->g_y, (size_t)g->Mlog * 4))) { snprintf(errbuf, sizeof errbuf, "D2H y (%d)", r); return; }
}

// Load "<base>_R<R>W<W>.ptx" and return its `gemv` entry, or NULL.
static CUfunction load_gemv(qfmt_t f, int R, int W) {
    const char *base = fmt_file(f);
    if (!base) { snprintf(errbuf, sizeof errbuf, "no kernel for fmt %d", f); return NULL; }
    char path[512];
    snprintf(path, sizeof path, "%s/%s_R%dW%d.ptx", kllm_kernels_dir(), base, R, W);
    CUfunction fnew = NULL;
    if (gpu_load_module(path, "gemv", (void **)&fnew)) return NULL;
    return fnew;
}

// Launch one GEMV on an explicit (R,W), bypassing the format defaults. The
// module is loaded per call (cuModuleLoadData caches), so this never perturbs
// the per-format g_R/g_W/fn cache used by the hot path.
static int launch_cfg(qfmt_t f, int R, int W, GpuTensor *g,
                      unsigned long long xdev, unsigned long long ydev) {
    if (f < 0 || f >= QF_NFMT) return -1;
    CUfunction fnc = load_gemv(f, R, W);
    if (!fnc) {
        // load_gemv leaves the reason in errbuf; snprintf cannot read and write
        // the same buffer, so keep a copy.
        char why[sizeof errbuf];
        snprintf(why, sizeof why, "%s", errbuf);
        snprintf(errbuf, sizeof errbuf, "load R%d W%d: %s", R, W, why);
        return -1;
    }
    unsigned span = (unsigned)(W * R);
    unsigned grid = (unsigned)((g->M + span - 1) / span);
    void *args[] = { &g->s, &g->mn, &g->q, &xdev, &ydev, &g->M, &g->K };
    int r = GD->launch(&g_drv, fnc, grid, 1, 1, (unsigned)(W * 32), 1, 1, 0, GS->stream, args);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel cfg R%dW%d (%d)", R, W, (int)r); return -1; }
    return 0;
}

int gpu_gemv_dev(GpuTensor *g, unsigned long long xdev, unsigned long long ydev) {
    errbuf[0] = 0;
    if (g->fmt == QF_Q4 && g->soa == 8) {
        CUfunction f = get_fn_q4_soa();
        if (!f) return -1;
        void *args[] = { &g->s, &g->mn, &g->q, &xdev, &ydev, &g->M, &g->K };
        unsigned grid = (unsigned)((g->M + 31) / 32);
        int r = GD->launch(&g_drv, f, grid, 1, 1, 128, 1, 1, 0, GS->stream, args);
        if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel dev soa (%d)", r); return -1; }
        return 0;
    }
    CUfunction f = NULL;
    int R, W;
    ShapeRule *rule = shape_find(g->fmt, g->M, g->K);
    if (rule) {
        if (!rule->fn) {
            char path[512];
            const char *base = fmt_file(rule->f);
            if (!base) { snprintf(errbuf, sizeof errbuf, "no kernel for fmt %d", rule->f); return -1; }
            snprintf(path, sizeof path, "%s/%s_R%dW%d.ptx", kllm_kernels_dir(), base, rule->R, rule->W);
            if (gpu_load_module(path, "gemv", (void **)&rule->fn)) return -1;
        }
        f = rule->fn; R = rule->R; W = rule->W;
    } else {
        f = get_fn(g->fmt);
        if (!f) return -1;
        R = g_R[g->fmt]; W = g_W[g->fmt];
    }
    void *args[] = { &g->s, &g->mn, &g->q, &xdev, &ydev, &g->M, &g->K };
    unsigned span = (unsigned)(W * R);
    unsigned grid = (unsigned)((g->M + span - 1) / span);
    int r = GD->launch(&g_drv, f, grid, 1, 1, (unsigned)(W * 32), 1, 1, 0, GS->stream, args);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel dev (%d)", r); return -1; }
    return 0;
}

int gpu_gemv_cfg(GpuTensor *g, int R, int W,
                 unsigned long long xdev, unsigned long long ydev) {
    errbuf[0] = 0;
    // The R/W config path launches the row-major kernels, which must never be
    // pointed at a Q4_0 SoA-8 tensor (the layout is interleaved per row-pair;
    // reading it as row-major returns garbage while the kernel "succeeds").
    if (g->fmt == QF_Q4 && g->soa == 8) {
        snprintf(errbuf, sizeof errbuf, "gpu_gemv_cfg unsupported on SoA-8 tensor");
        return -1;
    }
    if (launch_cfg(g->fmt, R, W, g, xdev, ydev)) return -1;
    return 0;
}

int gpu_set_launch_shape(qfmt_t f, int M, int K, int R, int W) {
    if (f < 0 || f >= QF_NFMT || R <= 0 || W <= 0) return -1;
    ShapeRule *r = shape_find(f, M, K);
    if (r) {
        if (getenv("KLLM_DBG_CFG") && (r->R != R || r->W != W))
            fprintf(stderr, "[cfg] %-5s M=%-6d K=%-5d %d:%d -> %d:%d\n",
                    qf_name(f), M, K, r->R, r->W, R, W);
        r->R = R; r->W = W; r->fn = NULL; return 0;
    }
    if (GS->g_nrule >= SHAPE_RULES_MAX) return -1;
    GS->g_rule[GS->g_nrule] = (ShapeRule){f, M, K, R, W, NULL};
    GS->g_nrule++;
    return 0;
}

void gpu_clear_shapes(void) {
    // Modules stay alive until the context goes away; only the table is reset.
    GS->g_nrule = 0;
}

static double gpu_bench_common(GpuTensor *g, int iters, int warmup,
                               int (*step)(GpuTensor *)) {
    static float *sx = NULL;
    static int sx_n = 0;
    if (g->K > sx_n) {
        float *ns = realloc(sx, (size_t)g->K * 4);
        if (!ns) return -1;
        sx = ns;
        for (int i = sx_n; i < g->K; i++) sx[i] = 0;
        sx_n = g->K;
    }
    for (int i = 0; i < g->K; i++) sx[i] = (float)(i % 17) * 0.01f;
    GD->h2d(&g_drv, (CUdeviceptr)GS->g_x, sx, (size_t)g->K * 4);
    for (int i = 0; i < warmup; i++) if (step(g)) return -1;
    GD->sync(&g_drv);
    double best = 1e30;
    for (int round = 0; round < 3; round++) {          // clocks drift; keep the best round
        double t0 = kllm_now_ms();
        for (int i = 0; i < iters; i++) if (step(g)) return -1;
        GD->sync(&g_drv);
        double ms = kllm_dt_ms(t0) / iters;
        if (ms < best) best = ms;
    }
    return best;
}

double gpu_bench_async(GpuTensor *g, int iters) {
    return gpu_bench_common(g, iters, 20, launch_nosync);
}

double gpu_bench(GpuTensor *g, int iters) {
    return gpu_bench_common(g, iters, 10, launch);
}

int gpu_load_module(const char *path, const char *entry, void **fnout) {
    int opened = 0;
    char *ptx = read_ptx_file(path, NULL, &opened);
    if (!ptx) {
        snprintf(errbuf, sizeof errbuf, "%s %s", opened ? "read" : "cannot open", path);
        return -1;
    }
    void *mod = NULL;
    int r = GD->module_load(&g_drv, ptx, &mod);
    free(ptx);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuModuleLoadData(%s)=%d", path, r); return -1; }
    r = GD->module_fn(&g_drv, mod, entry, fnout);
    if (r) { snprintf(errbuf, sizeof errbuf, "no %s in %s (%d)", entry, path, r); return -1; }
    return 0;
}
// Load one PTX module and resolve several entries from it. Loading the same
// file once per kernel used to JIT it 16+ times; this keeps startup cheap and
// keeps every function in a single module.
int gpu_load_module_multi(const char *path, const char *const *names, void **fns, int n) {
    int opened = 0;
    char *ptx = read_ptx_file(path, NULL, &opened);
    if (!ptx) {
        snprintf(errbuf, sizeof errbuf, "%s %s", opened ? "read" : "cannot open", path);
        return -1;
    }
    void *mod = NULL;
    int r = GD->module_load(&g_drv, ptx, &mod);
    free(ptx);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuModuleLoadData(%s)=%d", path, r); return -1; }
    int info = getenv("KLLM_GPU_INFO") != NULL;
    for (int i = 0; i < n; i++) {
        r = GD->module_fn(&g_drv, mod, names[i], fns[i]);
        if (r) { snprintf(errbuf, sizeof errbuf, "no %s in %s (%d)", names[i], path, r); return -1; }
        if (info && g_drv.cuFuncGetAttribute) {
            // regs/thread decides occupancy; 0 means "spills to local memory".
            int regs = 0, smem = 0, lmem = 0, thr = 0;
            GD->fn_attr(&g_drv, fns[i], 4, &regs);
            GD->fn_attr(&g_drv, fns[i], 1, &smem);
            GD->fn_attr(&g_drv, fns[i], 3, &lmem);
            GD->fn_attr(&g_drv, fns[i], 0, &thr);
            fprintf(stderr, "[kinfo] %-16s regs=%-3d smem=%-6d lmem=%-4d maxthr=%d\n",
                    names[i], regs, smem, lmem, thr);
        }
    }
    return 0;
}

int gpu_mem_alloc(size_t bytes, unsigned long long *out) {
    CUresult r = GD->mem_alloc(&g_drv, bytes, (unsigned long long *)out);
    if (r) {
        size_t fr = 0, tot = 0;
        if (g_drv.cuMemGetInfo) g_drv.cuMemGetInfo(&fr, &tot);
        if (fr || tot)
            snprintf(errbuf, sizeof errbuf,
                     "cuMemAlloc(%zu MB)=%d: %zu MB free of %zu MB; "
                     "lower --ctx / n_gpu_layers or close other sessions",
                     bytes >> 20, (int)r, fr >> 20, tot >> 20);
        else
            snprintf(errbuf, sizeof errbuf, "cuMemAlloc(%zu MB)=%d", bytes >> 20, (int)r);
        return -1;
    }
    return 0;
}
void gpu_mem_free(unsigned long long p) { if (p) GD->mem_free(&g_drv, p); }
// Page-locked host memory for copy staging. Pinning lets the driver DMA
// straight out of it instead of bouncing through its own staging buffer.
int gpu_host_alloc(size_t bytes, void **out) {
    CUresult r = GD->host_alloc(&g_drv, bytes, out);
    if (r) { snprintf(errbuf, sizeof errbuf, "MemAllocHost(%zu)=%d", bytes, (int)r); return -1; }
    return 0;
}
void gpu_host_free(void *p) {
    if (p) GD->host_free(&g_drv, p);
}

int gpu_mem_h2d(unsigned long long dst, const void *src, size_t n) {
    CUresult r = GD->h2d(&g_drv, dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "H2D(%zu)=%d", n, r); return -1; }
    return 0;
}
int gpu_mem_d2h(void *dst, unsigned long long src, size_t n) {
    CUresult r = GD->d2h(&g_drv, dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "D2H(%zu)=%d", n, r); return -1; }
    return 0;
}
int gpu_kernel_launch(void *fn, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz,
                      unsigned smem, void **args) {
    int r = GD->launch(&g_drv, fn, gx,gy,gz, bx,by,bz, smem, GS->stream, args);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel(%d)", r); return -1; }
    // Debug aid: make every launch synchronous so a kernel fault is reported
    // at the launch that caused it instead of the next memcpy.
    if (getenv("KLLM_SYNC_LAUNCH")) {
        r = GD->sync(&g_drv);
        if (r) { snprintf(errbuf, sizeof errbuf, "sync after launch(%d)", (int)r); return -1; }
    }
    return 0;
}
void gpu_ctx_sync(void) {
    int r = GD->sync(&g_drv);
    if (r) snprintf(errbuf, sizeof errbuf, "sync(%d)", (int)r);
}

int gpu_event_create(void **ev) {
    int r = GD->event_create(&g_drv, ev);
    if (r == -1) { snprintf(errbuf, sizeof errbuf, "no cuEventCreate"); return -1; }
    if (r) { snprintf(errbuf, sizeof errbuf, "eventCreate(%d)", r); return -1; }
    return 0;
}
void gpu_event_destroy(void *ev) {
    if (ev) GD->event_destroy(&g_drv, ev);
}
int gpu_event_record(void *ev) {
    int r = GD->event_record(&g_drv, ev, GS->stream);
    if (r == -1) return -1;
    if (r) { snprintf(errbuf, sizeof errbuf, "eventRecord(%d)", r); return -1; }
    return 0;
}
int gpu_event_sync(void *ev) {
    int r = GD->event_sync(&g_drv, ev);
    if (r == -1) return -1;
    if (r) { snprintf(errbuf, sizeof errbuf, "eventSync(%d)", r); return -1; }
    return 0;
}
double gpu_event_ms(void *a, void *b) {
    double ms = -1.0;
    if (GD->event_ms(&g_drv, a, b, &ms)) return -1.0;
    return ms;
}

int gpu_mem_copy(unsigned long long dst, unsigned long long src, size_t n) {
    CUresult r = GD->d2d(&g_drv, dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "D2D(%zu)=%d", n, r); return -1; }
    return 0;
}

const char *gpu_last_error(void) { return errbuf; }

// JIT-compile a PTX file without caching it: catches invalid PTX before benchmarking.
int gpu_lint_file(const char *path, const char *entry, int *regs, int *smem, char *err, int errlen) {
    char jitlog[8192] = {0};
    if (load_driver()) {
        snprintf(err, errlen, "CUDA driver unavailable%s%s", errbuf[0] ? ": " : "", errbuf);
        return -1;
    }
    int opened = 0;
    char *ptx = read_ptx_file(path, NULL, &opened);
    if (!ptx) {
        snprintf(err, errlen, "%s", opened ? "read failed" : "cannot open");
        return -1;
    }
    CUmodule mod;
    if (!g_drv.cuModuleLoadDataEx) g_drv.cuModuleLoadDataEx = (void*)dlsym(culib, "cuModuleLoadDataEx");
    CUresult r;
    if (g_drv.cuModuleLoadDataEx) {
        int opts[2] = { 5, 6 };              /* ERROR_LOG_BUFFER, ERROR_LOG_BUFFER_SIZE */
        void *vals[2] = { jitlog, (void*)(size_t)sizeof jitlog };
        r = g_drv.cuModuleLoadDataEx(&mod, ptx, 2, opts, vals);
    } else {
        r = g_drv.cuModuleLoadData(&mod, ptx);
    }
    free(ptx);
    if (r) {
        snprintf(err, errlen, "cuModuleLoadData = %d%s%s", r, jitlog[0] ? " :: " : "", jitlog);
        return -1;
    }
    CUfunction f;
    r = g_drv.cuModuleGetFunction(&f, mod, entry);
    if (r) { snprintf(err, errlen, "no %s entry (%d)", entry, r); return -1; }
    if (g_drv.cuFuncGetAttribute) { GD->fn_attr(&g_drv, f, 1, smem); GD->fn_attr(&g_drv, f, 4, regs); }
    return 0;
}
