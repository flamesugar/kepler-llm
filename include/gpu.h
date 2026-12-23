// gpu.h — minimal libcuda driver wrapper for the Qwen engine.
#ifndef GPU_H
#define GPU_H
#include "qfmt.h"

typedef struct {
    unsigned long long s, mn, q, x, y;
    int M, K;      // M == padded rows used by the kernel
    int Mlog;      // logical rows (<= M); what the caller's y actually holds
    qfmt_t fmt;
    int soa;       // 0 = row-major, 8 = Q4_0 SoA-8 row-interleaved v4.u32 layout
    int ready;
} GpuTensor;

#define GPU_MAX_SLOTS 8

int  gpu_init(void);
// Multiple logical device slots in one process. A slot owns its own CUDA
// context, stream, kernel caches and scratch, so slots on different devices
// run stages of one model in parallel (layer split). Two slots may point at
// the same physical device (separate contexts), which is how the virtual
// multi-GPU tests exercise the layer-split path on one card.
int  gpu_slot_init(int slot, int dev_index);
int  gpu_slot_select(int slot);          // switch this thread's active slot
int  gpu_slot_current(void);
int  gpu_slot_device_index(int slot);
// Directory that holds the generated *.ptx files (resolved from the exe path).
const char *kllm_kernels_dir(void);
int  gpu_mem_info(unsigned long long *free_b, unsigned long long *total_b);
// Bind the process context to the calling thread (for worker threads that
// launch kernels on the same device). -1 before gpu_init() created one.
int  gpu_bind_thread(void);
int  gpu_device_name(char *out, int cap);
// Compute capability as major*10+minor (e.g. 30, 86) and SM count. Falls back
// to the build-time KLLM_SM when the driver does not expose attributes.
int  gpu_device_caps(int *sm, int *n_sm);
// Driver version number reported by cuDriverGetVersion (0 when unknown).
int  gpu_driver_version(void);
// Autotune cache path: $KLLM_AUTOTUNE_FILE, else
// ${XDG_CACHE_HOME:-~/.cache}/kepler/autotune-<gpu>-<driver>-<sm>.json.
// The pure variant formats a path for an explicit device tuple.
int  gpu_autotune_path(char *out, size_t cap);
int  gpu_autotune_cache_path(char *out, size_t cap, const char *gpu,
                             int driver, int sm);
// CUDA device index this process drives (KLLM_DEVICE, default 0), or -1
// when no device can be opened.
int  gpu_device_index(void);
// Devices the driver reports, and a stateless per-index query. The query
// creates no context, so it is safe for cards this process does not drive;
// free VRAM is only meaningful for the active device (gpu_mem_info).
int  gpu_device_count(void);
int  gpu_query_device(int index, char *name, int cap, int *sm, int *n_sm,
                      unsigned long long *total_b);
// Richer stateless capability report for any installed card. Bandwidth is
// estimated from the memory clock and bus width (0 when unavailable); free
// VRAM and graph support are meaningful for the active card.
typedef struct {
    int index, sm, n_sm;
    int has_graph, has_fp16, has_dp4a, unified_addr;
    int max_threads, shared_mem, driver_version;
    unsigned long long vram_total, vram_free, bandwidth;
    char name[128];
} GpuCaps;
int  gpu_query_caps(int index, GpuCaps *out);
// Same computation over an explicit driver table (see gpu_driver.h): used by
// gpu_query_caps() with the real libcuda and by tests with a fake driver.
struct GpuDriver;
int  gpu_caps_from_driver(const struct GpuDriver *d, int index, int ctx_live,
                          GpuCaps *out, char *err, size_t errcap);
// 1 when the driver exports the stream-capture / graph entry points.
int  gpu_graph_supported(void);
int  gpu_upload(GpuTensor *g, const QTensor *t);
void gpu_free_tensor(GpuTensor *g);
int  gpu_alloc_xy(int kmax, int mmax);
void gpu_gemv_sync(GpuTensor *g, const float *x, float *y);
// launch with device x/y, no host transfer or sync
int  gpu_gemv_dev(GpuTensor *g, unsigned long long xdev, unsigned long long ydev);
// Batched GEMV: one weight pass for B tokens. x is B*K floats, y is B*M floats,
// both contiguous (token-major). Falls back to the single-token kernel at B=1.
int  gpu_gemv_b_dev(GpuTensor *g, unsigned long long xdev, unsigned long long ydev, int B);
// Tiled prefill path: BN=64 columns at once, both operands staged in shared.
// Requires x to hold 64 rows and y to hold 64*M floats.
int  gpu_gemv_tile_dev(GpuTensor *g, unsigned long long xdev, unsigned long long ydev);
int  gpu_tile_available(qfmt_t f, int soa);  // soa: layout of the tensor (0 = row-major, 8 = Q4_0 SoA-8)
double gpu_bench_b(GpuTensor *g, int B, int iters);
double gpu_bench(GpuTensor *g, int iters);
double gpu_bench_async(GpuTensor *g, int iters);
int  gpu_set_launch(int R, int W);        // override rows/warp + warps/block for all formats
int  gpu_set_launch_fmt(qfmt_t f, int R, int W);
// Per-shape launch configs: the measured table in include/launch_plan.h, or
// one known good pair via gpu_set_launch_shape. gpu_gemv_cfg launches an
// explicit (R,W) without touching the per-shape rules.
int  gpu_gemv_cfg(GpuTensor *g, int R, int W,
                  unsigned long long xdev, unsigned long long ydev);
int  gpu_set_launch_shape(qfmt_t f, int M, int K, int R, int W);
int  gpu_apply_launch_plan(void);   // include/launch_plan.h + autotune cache -> shape rules
// Parse one autotune JSON cache and apply its rules. Returns applied count,
// -1 when the file is unreadable/malformed or belongs to another sm/driver.
int  gpu_load_launch_cache(const char *path, int sm, int driver);
void gpu_clear_shapes(void);
// Launch config a shape would use, or NULL for the per-format default.
const char *gpu_shape_cfg(qfmt_t f, int M, int K, int *R, int *W);
const char *gpu_last_error(void);
// --- low-level primitives for extra kernels (gpu_ops.c) -------------------
int  gpu_load_module(const char *path, const char *entry, void **fnout);
int  gpu_load_module_multi(const char *path, const char *const *names, void **fns, int n);
int  gpu_mem_alloc(size_t bytes, unsigned long long *out);
void gpu_mem_free(unsigned long long p);
int  gpu_mem_h2d(unsigned long long dst, const void *src, size_t n);
int  gpu_mem_d2h(void *dst, unsigned long long src, size_t n);
int  gpu_kernel_launch(void *fn, unsigned gx, unsigned gy, unsigned gz,
                       unsigned bx, unsigned by, unsigned bz,
                       unsigned smem, void **args);
void gpu_ctx_sync(void);
int  gpu_mem_copy(unsigned long long dst, unsigned long long src, size_t n);

// Sessions / CUDA graphs: capture one decode token, then replay it per token.
// The captured nodes embed one session's device pointers, so every session
// owns its own set. Slot 0 = full decode graph, slot 1 = prefill without the
// output head.
#define GPU_GRAPH_SLOTS 2
typedef struct { void *graph[GPU_GRAPH_SLOTS], *exec[GPU_GRAPH_SLOTS]; } GpuGraphSet;

int  gpu_use_stream(void);
int  gpu_capture_begin(GpuGraphSet *s, int slot);
int  gpu_capture_end(GpuGraphSet *s, int slot);
int  gpu_graph_launch(GpuGraphSet *s, int slot);
int  gpu_graph_active(const GpuGraphSet *s, int slot);
void gpu_graph_free(GpuGraphSet *s);
int  gpu_mem_h2d_async(unsigned long long dst, const void *src, size_t n);
// Cross-stream copy support for host-RAM layer streaming: a non-blocking
// copy stream, a compute-stream getter, event recording on an explicit stream
// and waiting for an event on a stream.
void *gpu_compute_stream(void);
int  gpu_copy_stream_create(void **out);
void gpu_stream_destroy(void *stream);
int  gpu_mem_h2d_on(unsigned long long dst, const void *src, size_t n, void *stream);
int  gpu_event_record_on(void *ev, void *stream);
int  gpu_stream_wait_event(void *stream, void *ev);
// Exact device byte layout of a tensor (what gpu_upload transfers) and a host
// packer that produces it; used by the streaming path.
size_t gpu_tensor_sbytes(const QTensor *t);
size_t gpu_tensor_qbytes(const QTensor *t);
int  gpu_tensor_pack_host(const QTensor *t, void *dst_s, void *dst_q);
// Host pointers holding the bytes the GPU layout needs: *s/*q point into the
// model's existing copies when possible (no duplicate slab). When *pack_s is
// set the caller packs the (scale,min) pairs with gpu_tensor_pack_scales().
int  gpu_tensor_host_src(const QTensor *t, const void **s, const void **q,
                         int *pack_s);
int  gpu_tensor_pack_scales(const QTensor *t, void *dst_s);

// Page-locked host memory (cuMemAllocHost).
int  gpu_host_alloc(size_t bytes, void **out);
void gpu_host_free(void *p);
int  gpu_mem_d2h_async(void *dst, unsigned long long src, size_t n);
int  gpu_stream_sync(void);

int  gpu_lint_file(const char *path, const char *entry, int *regs, int *smem, char *err, int errlen);

// CUDA events for opt-in per-node GPU timing (OX_GPU_TIME).
int    gpu_event_create(void **ev);
void   gpu_event_destroy(void *ev);
int    gpu_event_record(void *ev);
int    gpu_event_sync(void *ev);
double gpu_event_ms(void *a, void *b);

#endif
