// gpu.c — minimal libcuda driver wrapper (no CUDA toolkit needed).
#define _GNU_SOURCE   // dladdr(), for locating kernels next to libkepler.so
#include "gpu.h"
#include "launch_plan.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <unistd.h>
#include <time.h>
#include "clocksub.h"

typedef int CUresult; typedef int CUdevice;
// Opaque driver handles. The typedefs above used to be void*, which let a
// CUmodule be passed where a CUfunction was expected; distinct struct tags
// make those mix-ups a compiler error without pulling in the CUDA headers.
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef unsigned long long CUdeviceptr;

static void *culib;
static char errbuf[256];
static void *csym(const char *n) {
    void *p = dlsym(culib, n);
    if (!p) { snprintf(errbuf, sizeof errbuf, "missing symbol %s", n); return NULL; }
    return p;
}
static CUresult (*cuInit)(unsigned);
static CUresult (*cuDeviceGet)(CUdevice*, int);
static CUresult (*cuCtxCreate)(CUcontext*, unsigned, CUdevice);
static CUresult (*cuCtxSetCurrent)(CUcontext);
static CUresult (*cuCtxSetSharedMemConfig)(int);
static CUresult (*cuModuleLoadData)(CUmodule*, const void*);
static CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
static CUresult (*cuMemAlloc)(CUdeviceptr*, size_t);
static CUresult (*cuMemFree)(CUdeviceptr);
static CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
static CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
static CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t);
static CUresult (*cuLaunchKernel)(CUfunction, unsigned,unsigned,unsigned, unsigned,unsigned,unsigned, unsigned, void*, void**, void**);
static CUresult (*cuCtxSynchronize)(void);
static int (*cuFuncGetAttribute)(int*, int, CUfunction);
static CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice);
static CUresult (*cuMemGetInfo)(size_t*, size_t*);
static CUresult (*cuDeviceGetName)(char*, int, CUdevice);
static CUresult (*cuDeviceGetCount)(int*);
static CUresult (*cuDeviceTotalMem)(size_t*, CUdevice);
static CUdevice g_dev;
static CUcontext g_ctx;                 // the process context, created once
static int g_dev_index;                 // index chosen by KLLM_DEVICE
static int g_inited;
static int g_driver_loaded;

// ---- optional stream / graph support (CUDA 11+) -------------------------
typedef struct CUstream_st *CUstream;
typedef struct CUgraph_st *CUgraph;
typedef struct CUgraphexec_st *CUgraphExec;
static CUstream (*cuStreamCreate)(CUstream*, unsigned);
static CUresult (*cuStreamDestroy)(CUstream);
static CUresult (*cuStreamSynchronize)(CUstream);
static CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
static CUresult (*cuMemAllocHost)(void **, size_t);
static CUresult (*cuMemFreeHost)(void *);
static CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
static CUresult (*cuStreamBeginCapture)(CUstream, int);
static CUresult (*cuStreamEndCapture)(CUstream, CUgraph*);
static CUresult (*cuGraphInstantiate)(CUgraphExec*, CUgraph, void*, void*, size_t);
static CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, unsigned long long);
static CUresult (*cuGraphLaunch)(CUgraphExec, CUstream);
static CUresult (*cuGraphExecDestroy)(CUgraphExec);
static CUresult (*cuGraphDestroy)(CUgraph);
static CUresult (*cuEventCreate)(void**, unsigned);
static CUresult (*cuEventRecord)(void*, CUstream);
static CUresult (*cuEventSynchronize)(void*);
static CUresult (*cuEventElapsedTime)(float*, void*, void*);
static CUresult (*cuEventDestroy)(void*);

static CUstream g_stream;                  // NULL until graph mode is enabled

int gpu_use_stream(void) {
    if (g_stream) return 0;
    if (!cuStreamCreate) { snprintf(errbuf, sizeof errbuf, "no cuStreamCreate"); return -1; }
    if (cuStreamCreate(&g_stream, 0)) { snprintf(errbuf, sizeof errbuf, "cuStreamCreate failed"); return -1; }
    return 0;
}
int gpu_capture_begin(GpuGraphSet *s, int slot) {
    if (!s || slot < 0 || slot >= GPU_GRAPH_SLOTS) return -1;
    if (gpu_use_stream()) return -1;
    if (!cuStreamBeginCapture) { snprintf(errbuf, sizeof errbuf, "no cuStreamBeginCapture"); return -1; }
    CUresult r = cuStreamBeginCapture(g_stream, 1 /* GLOBAL */);
    if (r) { snprintf(errbuf, sizeof errbuf, "beginCapture(%d)", r); return -1; }
    return 0;
}
int gpu_capture_end(GpuGraphSet *s, int slot) {
    if (!s || slot < 0 || slot >= GPU_GRAPH_SLOTS) return -1;
    CUgraph g = NULL;
    CUresult r = cuStreamEndCapture(g_stream, &g);
    if (r) { snprintf(errbuf, sizeof errbuf, "endCapture(%d)", r); return -1; }
    s->graph[slot] = g;
    if (cuGraphInstantiateWithFlags)
        r = cuGraphInstantiateWithFlags((CUgraphExec *)&s->exec[slot], g, 0);
    else if (cuGraphInstantiate)
        r = cuGraphInstantiate((CUgraphExec *)&s->exec[slot], g, NULL, NULL, 0);
    else { snprintf(errbuf, sizeof errbuf, "no graph instantiate"); return -1; }
    if (r) { snprintf(errbuf, sizeof errbuf, "instantiate(%d)", r); return -1; }
    if (getenv("KLLM_GRAPH_DEBUG"))
        fprintf(stderr, "[graph] captured slot %d set %p\n", slot, (void *)s);
    return 0;
}
int gpu_graph_launch(GpuGraphSet *s, int slot) {
    if (!s || slot < 0 || slot >= GPU_GRAPH_SLOTS || !s->exec[slot]) return -1;
    CUresult r = cuGraphLaunch((CUgraphExec)s->exec[slot], g_stream);
    if (r) { snprintf(errbuf, sizeof errbuf, "graphLaunch(%d)", r); return -1; }
    return 0;
}
int gpu_graph_active(const GpuGraphSet *s, int slot) {
    return s && slot >= 0 && slot < GPU_GRAPH_SLOTS && s->exec[slot] != NULL;
}
void gpu_graph_free(GpuGraphSet *s) {
    if (!s) return;
    for (int i = 0; i < GPU_GRAPH_SLOTS; i++) {
        if (s->exec[i] && cuGraphExecDestroy) cuGraphExecDestroy((CUgraphExec)s->exec[i]);
        if (s->graph[i] && cuGraphDestroy) cuGraphDestroy((CUgraph)s->graph[i]);
        s->exec[i] = NULL; s->graph[i] = NULL;
    }
}
int gpu_mem_h2d_async(unsigned long long dst, const void *src, size_t n) {
    CUresult r = cuMemcpyHtoDAsync ? cuMemcpyHtoDAsync(dst, src, n, g_stream)
                                   : cuMemcpyHtoD(dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "H2D_async(%zu)=%d", n, r); return -1; }
    return 0;
}
int gpu_mem_d2h_async(void *dst, unsigned long long src, size_t n) {
    CUresult r = cuMemcpyDtoHAsync ? cuMemcpyDtoHAsync(dst, src, n, g_stream)
                                   : cuMemcpyDtoH(dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "D2H_async(%zu)=%d", n, r); return -1; }
    return 0;
}
int gpu_stream_sync(void) {
    if (cuStreamSynchronize && g_stream) {
        CUresult r = cuStreamSynchronize(g_stream);
        if (r) { snprintf(errbuf, sizeof errbuf, "streamSync(%d)", r); return -1; }
        return 0;
    }
    cuCtxSynchronize();
    return 0;
}

static CUdeviceptr g_x, g_y;
// Per-format launch config. Measured on GT 740M (2 SM) after the unroll work:
// every K-quant prefers 4 rows/warp; only Q8_0 gains from 8 (its 8-bit body is
// short enough to hide behind more independent rows).
static int g_R[QF_NFMT] = { [QF_Q4] = 4, [QF_Q4K] = 4, [QF_Q5K] = 4, [QF_Q6K] = 4, [QF_Q8] = 8, [QF_F32] = 2 };
static int g_W[QF_NFMT] = { [QF_Q4] = 4, [QF_Q4K] = 4, [QF_Q5K] = 4, [QF_Q6K] = 4, [QF_Q8] = 4, [QF_F32] = 4 };
// Batched kernels can need a different tile than the single-row one: Q8 uses
// R=8, but B=4 with R=8 needs 292 registers on sm_30. The B=4 Q8 kernel is
// generated as R=4W4 instead, so remember the tile actually loaded.
static int g_Rb[QF_NFMT][15], g_Wb[QF_NFMT][15];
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

// Per-shape launch override: gpu_apply_launch_plan() loads the measured table
// (include/launch_plan.h) into these rules at model load. The forward pass only
// does a small linear scan per launch, so a table is as fast as a tuner and
// costs no extra PTX modules. Tensor shapes are fixed for the life of a model.
#define SHAPE_RULES_MAX 16
typedef struct {
    qfmt_t f; int M, K, R, W;
    CUfunction fn;   // loaded on first use; NULL until then
} ShapeRule;
static ShapeRule g_rule[SHAPE_RULES_MAX];
static int g_nrule;

static ShapeRule *shape_find(qfmt_t f, int M, int K) {
    for (int i = 0; i < g_nrule; i++)
        if (g_rule[i].f == f && g_rule[i].M == M && g_rule[i].K == K) return &g_rule[i];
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

static CUfunction fn[QF_NFMT];
static int fn_ok[QF_NFMT];
// Batched (B>=2) variants: same weights, same launch geometry, B inputs.
static CUfunction fnb[QF_NFMT][15];   // indexed by B-2
static int fnb_ok[QF_NFMT][15];

static double now_ms(void) { return kllm_now_ms(); }

static const char *fmt_file(qfmt_t f) {
    switch (f) {
        case QF_Q4: return "gemv_q4"; case QF_Q4K: return "gemv_q4k"; case QF_Q5K: return "gemv_q5k";
        case QF_Q6K: return "gemv_q6k"; case QF_Q8: return "gemv_q8";
        case QF_F32: return "gemv_f32"; default: return NULL;
    }
}

int gpu_set_launch(int R, int W) {   // explicit override for every format
    for (int f = 0; f < QF_NFMT; f++) { g_R[f] = R; g_W[f] = W; }
    memset(fn_ok, 0, sizeof fn_ok);
    memset(fnb_ok, 0, sizeof fnb_ok);
    return 0;
}
int gpu_set_launch_fmt(qfmt_t f, int R, int W) {
    g_R[f] = R; g_W[f] = W; fn_ok[f] = 0;
    for (int b = 0; b < 15; b++) fnb_ok[f][b] = 0;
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
            if (!strcmp(name, qf_name((qfmt_t)f))) { g_R[f] = R; g_W[f] = W; fn_ok[f] = 0; }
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
    #define G(v) v = csym(#v)
    G(cuInit); G(cuDeviceGet); G(cuCtxCreate);
    cuCtxCreate = csym("cuCtxCreate_v2");
    cuCtxSetCurrent = dlsym(culib, "cuCtxSetCurrent");
    cuCtxSetSharedMemConfig = dlsym(culib, "cuCtxSetSharedMemConfig");
    G(cuModuleLoadData); G(cuModuleGetFunction);
    cuMemAlloc = csym("cuMemAlloc_v2"); cuMemFree = csym("cuMemFree_v2");
    cuMemcpyHtoD = csym("cuMemcpyHtoD_v2"); cuMemcpyDtoH = csym("cuMemcpyDtoH_v2");
    cuMemcpyDtoD = csym("cuMemcpyDtoD_v2");
    G(cuLaunchKernel); G(cuCtxSynchronize); G(cuFuncGetAttribute);
    cuMemGetInfo = csym("cuMemGetInfo_v2");
    cuDeviceGetName = csym("cuDeviceGetName");
    cuDeviceGetCount = dlsym(culib, "cuDeviceGetCount");
    cuDeviceTotalMem = dlsym(culib, "cuDeviceTotalMem_v2");
    cuDeviceGetAttribute = dlsym(culib, "cuDeviceGetAttribute");
    #undef G
    if (!cuInit || !cuDeviceGet || !cuCtxCreate || !cuModuleLoadData || !cuModuleGetFunction ||
        !cuMemAlloc || !cuMemcpyHtoD || !cuMemcpyDtoH || !cuLaunchKernel || !cuCtxSynchronize)
        return -1;
    return 0;
}

int gpu_init(void) {
    if (g_inited) return 0;
    if (load_driver()) return -1;
    // Optional: graph capture. Older drivers may not expose it.
    cuStreamCreate = dlsym(culib, "cuStreamCreate_v2");
    if (!cuStreamCreate) cuStreamCreate = dlsym(culib, "cuStreamCreate");
    cuStreamDestroy = dlsym(culib, "cuStreamDestroy_v2");
    cuStreamSynchronize = dlsym(culib, "cuStreamSynchronize");
    cuMemcpyHtoDAsync = dlsym(culib, "cuMemcpyHtoDAsync_v2");
    cuMemcpyDtoHAsync = dlsym(culib, "cuMemcpyDtoHAsync_v2");
    cuMemAllocHost = dlsym(culib, "cuMemAllocHost_v2");
    if (!cuMemAllocHost) cuMemAllocHost = dlsym(culib, "cuMemAllocHost");
    cuMemFreeHost = dlsym(culib, "cuMemFreeHost");
    cuStreamBeginCapture = dlsym(culib, "cuStreamBeginCapture");
    cuStreamEndCapture = dlsym(culib, "cuStreamEndCapture");
    cuGraphInstantiate = dlsym(culib, "cuGraphInstantiate");
    cuGraphInstantiateWithFlags = dlsym(culib, "cuGraphInstantiateWithFlags");
    cuGraphLaunch = dlsym(culib, "cuGraphLaunch");
    cuGraphExecDestroy = dlsym(culib, "cuGraphExecDestroy");
    cuGraphDestroy = dlsym(culib, "cuGraphDestroy");
    cuEventCreate = dlsym(culib, "cuEventCreate");
    cuEventRecord = dlsym(culib, "cuEventRecord");
    cuEventSynchronize = dlsym(culib, "cuEventSynchronize");
    cuEventElapsedTime = dlsym(culib, "cuEventElapsedTime");
    cuEventDestroy = dlsym(culib, "cuEventDestroy");
    CUdevice dev; CUcontext ctx;
    CUresult rc = cuInit(0);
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
    // One process still drives one GPU, but on a multi-GPU host it can be any
    // of them. KLLM_DEVICE selects the index (default 0).
    const char *denv = getenv("KLLM_DEVICE");
    int devi = denv && *denv ? atoi(denv) : 0;
    if (devi < 0) devi = 0;
    if (cuDeviceGet(&dev, devi)) {
        snprintf(errbuf, sizeof errbuf,
                 "no CUDA device %d (set KLLM_DEVICE to a valid index)", devi);
        return -1;
    }
    if (cuCtxCreate(&ctx, 0, dev)) { snprintf(errbuf, sizeof errbuf, "ctx create failed"); return -1; }
    // 8-byte shared memory banks avoid ld.shared.v2/.v4 bank conflicts on Kepler.
    if (cuCtxSetSharedMemConfig) cuCtxSetSharedMemConfig(2);
    g_dev_index = devi;
    g_dev = dev;
    g_ctx = ctx;
    parse_cfg();
    g_inited = 1;
    return 0;
}

// Make the process context current on the calling thread. CUDA keeps the
// current context per thread, so a worker thread (the chat speech queue)
// must bind once before it launches kernels that belong to the same device
// context. Returns 0 when bound, -1 when no context exists yet -- in that
// case the caller may become the owner by calling gpu_init() itself.
int gpu_bind_thread(void) {
    if (!g_inited || !g_ctx || !cuCtxSetCurrent) return -1;
    return cuCtxSetCurrent(g_ctx) ? -1 : 0;
}

int gpu_mem_info(unsigned long long *free_b, unsigned long long *total_b) {
    if (gpu_init()) return -1;
    size_t fr = 0, tot = 0;
    if (!cuMemGetInfo || cuMemGetInfo(&fr, &tot)) return -1;
    if (free_b) *free_b = fr;
    if (total_b) *total_b = tot;
    return 0;
}

int gpu_device_name(char *out, int cap) {
    if (gpu_init()) return -1;
    if (!cuDeviceGetName || !out || cap <= 0) return -1;
    return cuDeviceGetName(out, cap, g_dev) ? -1 : 0;
}

int gpu_device_caps(int *sm, int *n_sm) {
    if (gpu_init()) return -1;
    int major = 0, minor = 0, nm = 0;
    if (cuDeviceGetAttribute) {
        // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR/MINOR and
        // MULTIPROCESSOR_COUNT; the numeric ids are stable in the driver ABI.
        cuDeviceGetAttribute(&major, 75, g_dev);
        cuDeviceGetAttribute(&minor, 76, g_dev);
        cuDeviceGetAttribute(&nm, 16, g_dev);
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

// -1 when the process cannot drive a device (missing libcuda, bad KLLM_DEVICE);
// 0 is a real device index, so callers must not treat it as "no GPU".
int gpu_device_index(void) { return gpu_init() ? -1 : g_dev_index; }

// Number of CUDA devices the driver reports (0 when libcuda is missing).
int gpu_device_count(void) {
    if (load_driver()) return 0;
    if (cuInit(0)) return 0;
    int n = 0;
    if (!cuDeviceGetCount || cuDeviceGetCount(&n)) return 0;
    return n;
}

// Stateless query of any installed device: no context is created, so this is
// safe for indices the process does not drive. name/sm/n_sm/total may be NULL.
// Free VRAM is only meaningful for the active device and is left to
// gpu_mem_info().
int gpu_query_device(int index, char *name, int cap, int *sm, int *n_sm,
                     unsigned long long *total_b) {
    if (load_driver()) return -1;
    CUresult rc = cuInit(0);
    if (rc) { snprintf(errbuf, sizeof errbuf, "cuInit failed: %d", (int)rc); return -1; }
    int count = 0;
    if (cuDeviceGetCount && cuDeviceGetCount(&count) == 0 &&
        (index < 0 || index >= count)) {
        snprintf(errbuf, sizeof errbuf, "no CUDA device %d (%d present)", index, count);
        return -1;
    }
    CUdevice dev;
    if (cuDeviceGet(&dev, index)) {
        snprintf(errbuf, sizeof errbuf, "no CUDA device %d", index);
        return -1;
    }
    if (name && cap > 0 && cuDeviceGetName) cuDeviceGetName(name, cap, dev);
    int major = 0, minor = 0, nm = 0;
    if (cuDeviceGetAttribute) {
        cuDeviceGetAttribute(&major, 75, dev);
        cuDeviceGetAttribute(&minor, 76, dev);
        cuDeviceGetAttribute(&nm, 16, dev);
    }
    if (sm) *sm = major * 10 + minor;
    if (n_sm) *n_sm = nm;
    if (total_b && cuDeviceTotalMem) {
        size_t t = 0;
        if (!cuDeviceTotalMem(&t, dev)) *total_b = t;
    }
    return 0;
}

int gpu_graph_supported(void) {
    return cuStreamBeginCapture && cuStreamEndCapture && cuGraphLaunch &&
           (cuGraphInstantiateWithFlags || cuGraphInstantiate);
}

static CUfunction get_fn(qfmt_t f) {
    if (fn_ok[f]) return fn[f];
    const char *base = fmt_file(f);
    if (!base) { snprintf(errbuf, sizeof errbuf, "no kernel for fmt %d", f); return NULL; }
    char path[512];
    snprintf(path, sizeof path, "%s/%s_R%dW%d.ptx", kllm_kernels_dir(), base, g_R[f], g_W[f]);
    FILE *fp = fopen(path, "rb");
    if (!fp) { snprintf(errbuf, sizeof errbuf, "cannot open %s", path); return NULL; }
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    char *ptx = malloc(sz + 1);
    if (fread(ptx, 1, sz, fp) != (size_t)sz) { fclose(fp); free(ptx); return NULL; }
    ptx[sz] = 0; fclose(fp);
    CUmodule mod;
    CUresult r = cuModuleLoadData(&mod, ptx);
    free(ptx);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuModuleLoadData(%s) = %d", path, r); return NULL; }
    if (cuModuleGetFunction(&fn[f], mod, "gemv")) { snprintf(errbuf, sizeof errbuf, "no gemv in %s", path); return NULL; }
    if (cuFuncGetAttribute) {
        int nregs = 0, smem = 0;
        cuFuncGetAttribute(&smem, 1, fn[f]); cuFuncGetAttribute(&nregs, 4, fn[f]);
        fprintf(stderr, "[gpu] %-6s regs=%d smem=%d (R=%d W=%d)\n", qf_name(f), nregs, smem, g_R[f], g_W[f]);
    }
    fn_ok[f] = 1;
    return fn[f];
}

// Load the B-token variant of the same format. Layout and launch geometry are
// identical to the single-token kernel -- only the body repeats the FMA over B
// input rows, so the weight load and the nibble/scale decode are amortised.
static CUfunction get_fnb(qfmt_t f, int B) {
    if (B < 2 || B > 16) { snprintf(errbuf, sizeof errbuf, "unsupported batch %d", B); return NULL; }
    int bi = B - 2;
    if (fnb_ok[f][bi]) return fnb[f][bi];
    const char *base = fmt_file(f);
    if (!base) { snprintf(errbuf, sizeof errbuf, "no kernel for fmt %d", f); return NULL; }
    char path[512];
    int rr = g_R[f], ww = g_W[f];
    snprintf(path, sizeof path, "%s/gemv_b%d_%s_R%dW%d.ptx", kllm_kernels_dir(), B, base + 5, rr, ww);
    // B>=3: prefer the shared-memory tile when this format has one. It keeps the
    // batch width off the 63-register budget; the register kernel stays the B=2
    // path and the fallback for formats without a shared-memory generator.
    if (B >= 3 && g_Rs[f] > 0) {
        int sr = g_Rs[f], sw = g_Ws[f];
        char spath[512];
        snprintf(spath, sizeof spath, "%s/gemv_b%d_%s_R%dW%d.ptx", kllm_kernels_dir(), B, base + 5, sr, sw);
        FILE *sfp = fopen(spath, "rb");
        if (sfp) { fclose(sfp); rr = sr; ww = sw; snprintf(path, sizeof path, "%s", spath); }
    }
    FILE *fp = fopen(path, "rb");
    if (!fp && B == 4 && f == QF_Q8) {
        rr = 4; ww = 4;
        snprintf(path, sizeof path, "%s/gemv_b4_%s_R4W4.ptx", kllm_kernels_dir(), base + 5);
        fp = fopen(path, "rb");
    }
    if (!fp) { snprintf(errbuf, sizeof errbuf, "cannot open %s", path); return NULL; }
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    char *ptx = malloc(sz + 1);
    if (fread(ptx, 1, sz, fp) != (size_t)sz) { fclose(fp); free(ptx); return NULL; }
    ptx[sz] = 0; fclose(fp);
    CUmodule mod;
    CUresult r = cuModuleLoadData(&mod, ptx);
    free(ptx);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuModuleLoadData(%s) = %d", path, r); return NULL; }
    if (cuModuleGetFunction(&fnb[f][bi], mod, "gemv")) { snprintf(errbuf, sizeof errbuf, "no gemv in %s", path); return NULL; }
    g_Rb[f][bi] = rr; g_Wb[f][bi] = ww;
    if (cuFuncGetAttribute) {
        int nregs = 0, smem = 0, lmem = 0;
        cuFuncGetAttribute(&smem, 1, fnb[f][bi]); cuFuncGetAttribute(&nregs, 4, fnb[f][bi]);
        cuFuncGetAttribute(&lmem, 3, fnb[f][bi]);
        fprintf(stderr, "[gpu] %-6s B=%d regs=%d smem=%d lmem=%d (R=%d W=%d)\n", qf_name(f), B, nregs, smem, lmem, rr, ww);
    }
    fnb_ok[f][bi] = 1;
    return fnb[f][bi];
}

static int launch_b(GpuTensor *g, unsigned long long xdev, unsigned long long ydev, int B) {
    CUfunction f = get_fnb(g->fmt, B);
    if (!f) return -1;
    void *args[] = { &g->s, &g->mn, &g->q, &xdev, &ydev, &g->M, &g->K };
    int rb = g_Rb[g->fmt][B - 2], wb = g_Wb[g->fmt][B - 2];
    unsigned span = (unsigned)(wb * rb);
    unsigned grid = (unsigned)((g->M + span - 1) / span);
    CUresult r = cuLaunchKernel(f, grid, 1, 1, (unsigned)(wb * 32), 1, 1, 0, g_stream, args, NULL);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel b%d (%d)", B, r); return -1; }
    return 0;
}

// --- tiled prefill GEMM ---------------------------------------------------
// gemm_tile_<fmt>.ptx is generated by kernels/gen_gemm_tile.py. It computes a
// 64x64 output tile per block, dequantising each 32-value weight chunk into
// shared memory once and reusing it for all 64 tokens. Missing kernels are not
// fatal: the caller falls back to the row GEMV.
static CUfunction fnt[QF_NFMT];
static int fnt_ok[QF_NFMT];
static int fnt_bad[QF_NFMT];

static CUfunction get_tile(qfmt_t f) {
    if (f < 0 || f >= QF_NFMT) return NULL;
    if (fnt_ok[f]) return fnt[f];
    if (fnt_bad[f]) return NULL;
    const char *base = fmt_file(f);
    if (!base) { fnt_bad[f] = 1; return NULL; }
    char path[512];
    snprintf(path, sizeof path, "%s/gemm_tile_%s.ptx", kllm_kernels_dir(), base + 5);
    FILE *fp = fopen(path, "rb");
    if (!fp) { fnt_bad[f] = 1; return NULL; }
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    char *ptx = malloc(sz + 1);
    if (!ptx || fread(ptx, 1, sz, fp) != (size_t)sz) { fclose(fp); free(ptx); fnt_bad[f] = 1; return NULL; }
    ptx[sz] = 0; fclose(fp);
    CUmodule mod;
    CUresult r = cuModuleLoadData(&mod, ptx);
    free(ptx);
    if (r) { fnt_bad[f] = 1; return NULL; }
    if (cuModuleGetFunction(&fnt[f], mod, "gemv")) { fnt_bad[f] = 1; return NULL; }
    fnt_ok[f] = 1;
    return fnt[f];
}

int gpu_tile_available(qfmt_t f) { return get_tile(f) != NULL; }

static int launch_tile(GpuTensor *g, unsigned long long xdev, unsigned long long ydev) {
    CUfunction f = get_tile(g->fmt);
    if (!f) return -1;
    void *args[] = { &g->s, &g->mn, &g->q, &xdev, &ydev, &g->M, &g->K };
    unsigned grid = (unsigned)((g->M + 63) / 64);
    CUresult r = cuLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, g_stream, args, NULL);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel tile (%d)", r); return -1; }
    return 0;
}

int gpu_gemv_tile_dev(GpuTensor *g, unsigned long long xdev, unsigned long long ydev) {
    errbuf[0] = 0;
    return launch_tile(g, xdev, ydev);
}

int gpu_gemv_b_dev(GpuTensor *g, unsigned long long xdev, unsigned long long ydev, int B) {
    errbuf[0] = 0;
    if (B == 64) {
        if (get_tile(g->fmt)) return launch_tile(g, xdev, ydev);
        return -1;   // caller chose the tile width; no silent narrow fallback
    }
    if (B == 1) return gpu_gemv_dev(g, xdev, ydev);
    if (B < 2 || B > 16) { snprintf(errbuf, sizeof errbuf, "unsupported batch %d", B); return -1; }
    if (!get_fnb(g->fmt, B)) {
        // A missing batched .ptx must never turn into silent zeros: run B
        // single-row launches instead. The caller (prefill) keeps its state
        // consistent, only the GEMV is slower.
        static int warned[QF_NFMT];
        if (g->fmt >= 0 && g->fmt < QF_NFMT && !warned[g->fmt]) {
            warned[g->fmt] = 1;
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
    if (cuMemAlloc(&xb, (size_t)g->K * 4 * B)) return -1;
    if (cuMemAlloc(&yb, (size_t)g->M * 4 * B)) { cuMemFree(xb); return -1; }
    float *hx = malloc((size_t)g->K * 4 * B);
    for (int i = 0; i < g->K * B; i++) hx[i] = (float)(i % 17) * 0.01f;
    cuMemcpyHtoD(xb, hx, (size_t)g->K * 4 * B);
    free(hx);
    int tile = (B == 64 && get_tile(g->fmt) != NULL);
    for (int i = 0; i < 10; i++) if (tile ? launch_tile(g, xb, yb) : launch_b(g, xb, yb, B)) { cuMemFree(xb); cuMemFree(yb); return -1; }
    cuCtxSynchronize();
    double best = 1e30;
    for (int round = 0; round < 3; round++) {
        double t0 = now_ms();
        for (int i = 0; i < iters; i++) if (tile ? launch_tile(g, xb, yb) : launch_b(g, xb, yb, B)) { cuMemFree(xb); cuMemFree(yb); return -1; }
        cuCtxSynchronize();
        double ms = kllm_dt_ms(t0) / iters;
        if (ms < best) best = ms;
    }
    cuMemFree(xb); cuMemFree(yb);
    return best;
}

int gpu_alloc_xy(int kmax, int mmax) {
    if (cuMemAlloc(&g_x, (size_t)kmax * 4)) return -1;
    if (cuMemAlloc(&g_y, (size_t)mmax * 4)) return -1;
    return 0;
}

int gpu_upload(GpuTensor *g, const QTensor *t) {
    g->fmt = t->fmt; g->M = t->Mp; g->Mlog = t->M; g->K = t->K;
    errbuf[0] = 0;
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
        CUresult r = cuMemAlloc(&g->q, qb);
        if (r) { snprintf(errbuf, sizeof errbuf, "cuMemAlloc f32 quants (%d)", r); return -1; }
        if ((r = cuMemcpyHtoD(g->q, t->f32_il ? t->f32_il : t->f32, qb))) {
            snprintf(errbuf, sizeof errbuf, "H2D f32 quants (%d)", r); return -1;
        }
        g->s = g->mn = 0;
        g->ready = 1;
        return 0;
    }
    size_t nb = (size_t)t->nb;
    CUresult r;
    // attn_q is deinterleaved for the CPU, but the attention kernel wants the
    // original per-head q|gate order; `raw_il` holds that packed block.
    const uint16_t *sc_src = t->sc;
    const uint16_t *mn_src = t->mn;
    const uint8_t  *q_src  = t->q;
    if (t->raw_il) {
        size_t scb = (size_t)t->Mp * nb * 2;
        sc_src = (const uint16_t *)t->raw_il;
        mn_src = t->mn ? (const uint16_t *)((const char *)t->raw_il + scb) : NULL;
        q_src  = (const uint8_t *)t->raw_il + scb * (t->mn ? 2 : 1);
    }
    if (t->mn) {
        // Q4_K/Q5_K: pack (scale, min) into one u32 per 32-weight block. The
        // kernel then issues one coalesced 4-byte load per chunk instead of two
        // scattered 2-byte ones, and the 32 B sector carries data we use.
        // Measured on Q4_K: 11.8 -> ~15.5 GB/s.
        size_t n = (size_t)t->Mp * nb;
        uint32_t *sm = malloc(n * 4);
        if (!sm) { snprintf(errbuf, sizeof errbuf, "oom packing scales"); return -1; }
        for (size_t i = 0; i < n; i++)
            sm[i] = (uint32_t)sc_src[i] | ((uint32_t)mn_src[i] << 16);
        if ((r = cuMemAlloc(&g->s, n * 4))) { free(sm); snprintf(errbuf, sizeof errbuf, "cuMemAlloc sm (%d)", r); return -1; }
        if ((r = cuMemcpyHtoD(g->s, sm, n * 4))) { free(sm); snprintf(errbuf, sizeof errbuf, "H2D sm (%d)", r); return -1; }
        free(sm);
        g->mn = g->s;
    } else {
        if ((r = cuMemAlloc(&g->s, (size_t)t->Mp * nb * 2))) { snprintf(errbuf, sizeof errbuf, "cuMemAlloc scales (%d)", r); return -1; }
        if ((r = cuMemcpyHtoD(g->s, sc_src, (size_t)t->Mp * nb * 2))) { snprintf(errbuf, sizeof errbuf, "H2D scales (%d)", r); return -1; }
        g->mn = g->s;
    }
    size_t qb = (t->fmt == QF_Q4 || t->fmt == QF_Q4K) ? (size_t)t->Mp * nb * 16 : (size_t)t->Mp * t->K;
    if ((r = cuMemAlloc(&g->q, qb))) { snprintf(errbuf, sizeof errbuf, "cuMemAlloc quants (%d)", r); return -1; }
    if ((r = cuMemcpyHtoD(g->q, q_src, qb))) { snprintf(errbuf, sizeof errbuf, "H2D quants (%d)", r); return -1; }
    g->ready = 1;
    return 0;
}

void gpu_free_tensor(GpuTensor *g) {
    if (!g->ready) return;
    if (g->s) cuMemFree(g->s);
    if (g->mn && g->mn != g->s) cuMemFree(g->mn);
    if (g->q) cuMemFree(g->q);
    memset(g, 0, sizeof *g);
}

static int launch_nosync(GpuTensor *g) {
    CUfunction f = get_fn(g->fmt);
    if (!f) return -1;
    void *args[] = { &g->s, &g->mn, &g->q, &g_x, &g_y, &g->M, &g->K };
    unsigned span = (unsigned)(g_W[g->fmt] * g_R[g->fmt]);
    unsigned grid = (unsigned)((g->M + span - 1) / span);
    CUresult r = cuLaunchKernel(f, grid, 1, 1, (unsigned)(g_W[g->fmt] * 32), 1, 1, 0, g_stream, args, NULL);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel (%d)", r); return -1; }
    return 0;
}

static int launch(GpuTensor *g) {
    if (launch_nosync(g)) return -1;
    CUresult r;
    if ((r = cuCtxSynchronize())) { snprintf(errbuf, sizeof errbuf, "launch sync (%d)", r); return -1; }
    return 0;
}

void gpu_gemv_sync(GpuTensor *g, const float *x, float *y) {
    CUresult r;
    errbuf[0] = 0;
    if ((r = cuMemcpyHtoD(g_x, x, (size_t)g->K * 4))) { snprintf(errbuf, sizeof errbuf, "H2D x (%d)", r); return; }
    if (launch(g)) return;
    if ((r = cuMemcpyDtoH(y, g_y, (size_t)g->Mlog * 4))) { snprintf(errbuf, sizeof errbuf, "D2H y (%d)", r); return; }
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
    CUresult r = cuLaunchKernel(fnc, grid, 1, 1, (unsigned)(W * 32), 1, 1, 0, g_stream, args, NULL);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel cfg R%dW%d (%d)", R, W, (int)r); return -1; }
    return 0;
}

int gpu_gemv_dev(GpuTensor *g, unsigned long long xdev, unsigned long long ydev) {
    errbuf[0] = 0;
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
    CUresult r = cuLaunchKernel(f, grid, 1, 1, (unsigned)(W * 32), 1, 1, 0, g_stream, args, NULL);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel dev (%d)", r); return -1; }
    return 0;
}

int gpu_gemv_cfg(GpuTensor *g, int R, int W,
                 unsigned long long xdev, unsigned long long ydev) {
    errbuf[0] = 0;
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
    if (g_nrule >= SHAPE_RULES_MAX) return -1;
    g_rule[g_nrule] = (ShapeRule){f, M, K, R, W, NULL};
    g_nrule++;
    return 0;
}

void gpu_clear_shapes(void) {
    // Modules stay alive until the context goes away; only the table is reset.
    g_nrule = 0;
}

// Table lookup for the shapes the model has: see include/launch_plan.h.
int gpu_apply_launch_plan(void) {
    // The table was measured on sm_30 (2 SM, 2 GB). On a different card its
    // per-shape (R,W) is an untested guess, while the per-format defaults are
    // architecture-neutral; keep them there. KLLM_LAUNCH_PLAN=on forces it
    // for someone who wants to try the Kepler numbers elsewhere.
    int sm = 0;
    gpu_device_caps(&sm, NULL);
    const char *force = getenv("KLLM_LAUNCH_PLAN");
    int want_force = force && (!strcmp(force, "on") || !strcmp(force, "force"));
    if (sm && sm != 30 && !want_force) {
        if (getenv("KLLM_DBG_CFG"))
            fprintf(stderr, "[cfg] launch plan measured on sm_30, skipped on sm_%d\n", sm);
        return 0;
    }
    int n = 0;
    for (int i = 0; i < KLLM_LAUNCH_PLAN_N; i++) {
        const LaunchPlan *p = &kllm_launch_plan[i];
        if (gpu_set_launch_shape(p->fmt, p->M, p->K, p->R, p->W) == 0) n++;
    }
    return n;
}

double gpu_bench_async(GpuTensor *g, int iters) {
    static float *sx = NULL;
    if (!sx) { sx = calloc((size_t)g->K, 4); for (int i = 0; i < g->K; i++) sx[i] = (float)(i % 17) * 0.01f; }
    cuMemcpyHtoD(g_x, sx, (size_t)g->K * 4);
    for (int i = 0; i < 20; i++) if (launch_nosync(g)) return -1;
    cuCtxSynchronize();
    double best = 1e30;
    for (int round = 0; round < 3; round++) {
        double t0 = now_ms();
        for (int i = 0; i < iters; i++) if (launch_nosync(g)) return -1;
        cuCtxSynchronize();
        double ms = kllm_dt_ms(t0) / iters;
        if (ms < best) best = ms;
    }
    return best;
}

double gpu_bench(GpuTensor *g, int iters) {
    static float *sx = NULL;
    if (!sx) { sx = calloc((size_t)g->K, 4); for (int i = 0; i < g->K; i++) sx[i] = (float)(i % 17) * 0.01f; }
    cuMemcpyHtoD(g_x, sx, (size_t)g->K * 4);
    for (int i = 0; i < 10; i++) if (launch(g)) return -1;
    cuCtxSynchronize();
    double best = 1e30;
    for (int round = 0; round < 3; round++) {          // clocks drift; keep the best round
        double t0 = now_ms();
        for (int i = 0; i < iters; i++) if (launch(g)) return -1;
        cuCtxSynchronize();
        double t1 = now_ms();
        double ms = (t1 - t0) / iters;
        if (ms < best) best = ms;
    }
    return best;
}

int gpu_load_module(const char *path, const char *entry, void **fnout) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { snprintf(errbuf, sizeof errbuf, "cannot open %s", path); return -1; }
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    char *ptx = malloc(sz + 1);
    if (!ptx || fread(ptx, 1, sz, fp) != (size_t)sz) { fclose(fp); free(ptx); snprintf(errbuf, sizeof errbuf, "read %s", path); return -1; }
    ptx[sz] = 0; fclose(fp);
    CUmodule mod;
    CUresult r = cuModuleLoadData(&mod, ptx);
    free(ptx);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuModuleLoadData(%s)=%d", path, r); return -1; }
    r = cuModuleGetFunction((CUfunction*)fnout, mod, entry);
    if (r) { snprintf(errbuf, sizeof errbuf, "no %s in %s (%d)", entry, path, r); return -1; }
    return 0;
}
// Load one PTX module and resolve several entries from it. Loading the same
// file once per kernel used to JIT it 16+ times; this keeps startup cheap and
// keeps every function in a single module.
int gpu_load_module_multi(const char *path, const char *const *names, void **fns, int n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { snprintf(errbuf, sizeof errbuf, "cannot open %s", path); return -1; }
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    char *ptx = malloc(sz + 1);
    if (!ptx || fread(ptx, 1, sz, fp) != (size_t)sz) { fclose(fp); free(ptx); snprintf(errbuf, sizeof errbuf, "read %s", path); return -1; }
    ptx[sz] = 0; fclose(fp);
    CUmodule mod;
    CUresult r = cuModuleLoadData(&mod, ptx);
    free(ptx);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuModuleLoadData(%s)=%d", path, r); return -1; }
    int info = getenv("KLLM_GPU_INFO") != NULL;
    for (int i = 0; i < n; i++) {
        r = cuModuleGetFunction((CUfunction*)fns[i], mod, names[i]);
        if (r) { snprintf(errbuf, sizeof errbuf, "no %s in %s (%d)", names[i], path, r); return -1; }
        if (info && cuFuncGetAttribute) {
            // regs/thread decides occupancy; 0 means "spills to local memory".
            int regs = 0, smem = 0, lmem = 0, thr = 0;
            cuFuncGetAttribute(&regs, 4, (CUfunction)*(void**)fns[i]);
            cuFuncGetAttribute(&smem, 1, (CUfunction)*(void**)fns[i]);
            cuFuncGetAttribute(&lmem, 3, (CUfunction)*(void**)fns[i]);
            cuFuncGetAttribute(&thr, 0, (CUfunction)*(void**)fns[i]);
            fprintf(stderr, "[kinfo] %-16s regs=%-3d smem=%-6d lmem=%-4d maxthr=%d\n",
                    names[i], regs, smem, lmem, thr);
        }
    }
    return 0;
}

int gpu_mem_alloc(size_t bytes, unsigned long long *out) {
    CUresult r = cuMemAlloc((CUdeviceptr*)out, bytes);
    if (r) {
        size_t fr = 0, tot = 0;
        if (cuMemGetInfo) cuMemGetInfo(&fr, &tot);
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
void gpu_mem_free(unsigned long long p) { if (p) cuMemFree(p); }
// Page-locked host memory for copy staging. Pinning lets the driver DMA
// straight out of it instead of bouncing through its own staging buffer.
int gpu_host_alloc(size_t bytes, void **out) {
    if (!cuMemAllocHost) return -1;
    CUresult r = cuMemAllocHost(out, bytes);
    if (r) { snprintf(errbuf, sizeof errbuf, "MemAllocHost(%zu)=%d", bytes, (int)r); return -1; }
    return 0;
}
void gpu_host_free(void *p) {
    if (p && cuMemFreeHost) cuMemFreeHost(p);
}

int gpu_mem_h2d(unsigned long long dst, const void *src, size_t n) {
    CUresult r = cuMemcpyHtoD(dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "H2D(%zu)=%d", n, r); return -1; }
    return 0;
}
int gpu_mem_d2h(void *dst, unsigned long long src, size_t n) {
    CUresult r = cuMemcpyDtoH(dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "D2H(%zu)=%d", n, r); return -1; }
    return 0;
}
int gpu_kernel_launch(void *fn, unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz,
                      unsigned smem, void **args) {
    CUresult r = cuLaunchKernel((CUfunction)fn, gx,gy,gz, bx,by,bz, smem, g_stream, args, NULL);
    if (r) { snprintf(errbuf, sizeof errbuf, "cuLaunchKernel(%d)", r); return -1; }
    // Debug aid: make every launch synchronous so a kernel fault is reported
    // at the launch that caused it instead of the next memcpy.
    if (getenv("KLLM_SYNC_LAUNCH")) {
        r = cuCtxSynchronize();
        if (r) { snprintf(errbuf, sizeof errbuf, "sync after launch(%d)", (int)r); return -1; }
    }
    return 0;
}
void gpu_ctx_sync(void) {
    CUresult r = cuCtxSynchronize();
    if (r) snprintf(errbuf, sizeof errbuf, "sync(%d)", (int)r);
}

int gpu_event_create(void **ev) {
    if (!cuEventCreate) { snprintf(errbuf, sizeof errbuf, "no cuEventCreate"); return -1; }
    CUresult r = cuEventCreate(ev, 0);
    if (r) { snprintf(errbuf, sizeof errbuf, "eventCreate(%d)", (int)r); return -1; }
    return 0;
}
void gpu_event_destroy(void *ev) {
    if (ev && cuEventDestroy) cuEventDestroy(ev);
}
int gpu_event_record(void *ev) {
    if (!cuEventRecord) return -1;
    CUresult r = cuEventRecord(ev, g_stream);
    if (r) { snprintf(errbuf, sizeof errbuf, "eventRecord(%d)", (int)r); return -1; }
    return 0;
}
int gpu_event_sync(void *ev) {
    if (!cuEventSynchronize) return -1;
    CUresult r = cuEventSynchronize(ev);
    if (r) { snprintf(errbuf, sizeof errbuf, "eventSync(%d)", (int)r); return -1; }
    return 0;
}
double gpu_event_ms(void *a, void *b) {
    float ms = -1.0f;
    if (!cuEventElapsedTime || cuEventElapsedTime(&ms, a, b)) return -1.0;
    return (double)ms;
}

int gpu_mem_copy(unsigned long long dst, unsigned long long src, size_t n) {
    CUresult r = cuMemcpyDtoD(dst, src, n);
    if (r) { snprintf(errbuf, sizeof errbuf, "D2D(%zu)=%d", n, r); return -1; }
    return 0;
}

const char *gpu_last_error(void) { return errbuf; }

// JIT-compile a PTX file without caching it: catches invalid PTX before benchmarking.
int gpu_lint_file(const char *path, const char *entry, int *regs, int *smem, char *err, int errlen) {
    char jitlog[8192] = {0};
    FILE *fp = fopen(path, "rb");
    if (!fp) { snprintf(err, errlen, "cannot open"); return -1; }
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    char *ptx = malloc(sz + 1);
    if (!ptx || fread(ptx, 1, sz, fp) != (size_t)sz) { fclose(fp); free(ptx); snprintf(err, errlen, "read failed"); return -1; }
    ptx[sz] = 0; fclose(fp);
    CUmodule mod;
    static CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned, int*, void**);
    if (!cuModuleLoadDataEx) cuModuleLoadDataEx = (void*)dlsym(culib, "cuModuleLoadDataEx");
    CUresult r;
    if (cuModuleLoadDataEx) {
        int opts[2] = { 5, 6 };              /* ERROR_LOG_BUFFER, ERROR_LOG_BUFFER_SIZE */
        void *vals[2] = { jitlog, (void*)(size_t)sizeof jitlog };
        r = cuModuleLoadDataEx(&mod, ptx, 2, opts, vals);
    } else {
        r = cuModuleLoadData(&mod, ptx);
    }
    free(ptx);
    if (r) {
        snprintf(err, errlen, "cuModuleLoadData = %d%s%s", r, jitlog[0] ? " :: " : "", jitlog);
        return -1;
    }
    CUfunction f;
    r = cuModuleGetFunction(&f, mod, entry);
    if (r) { snprintf(err, errlen, "no %s entry (%d)", entry, r); return -1; }
    if (cuFuncGetAttribute) { cuFuncGetAttribute(smem, 1, f); cuFuncGetAttribute(regs, 4, f); }
    return 0;
}
