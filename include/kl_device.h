// kl_device.h — device-level operations above the CUDA driver table.
//
// GpuDriver is the raw symbol table; KlDeviceOps is the engine's view of a
// device: memory (device and pinned host allocation, copies), modules and
// kernel launches, context/stream sync, and captured graphs. gpu.c performs
// these operations through this table, so a fake GpuDriver exercises them
// without CUDA.
#ifndef KLLM_KL_DEVICE_H
#define KLLM_KL_DEVICE_H

#include "gpu_driver.h"

#include <stddef.h>

// Return conventions follow the driver: 0 is success, non-zero is the
// CUresult, and -1 means the driver does not provide the entry point.
typedef struct KlDeviceOps {
    const char *name;
    int  (*mem_alloc)(const GpuDriver *d, size_t bytes, unsigned long long *out);
    void (*mem_free)(const GpuDriver *d, unsigned long long p);
    int  (*host_alloc)(const GpuDriver *d, size_t bytes, void **out);
    void (*host_free)(const GpuDriver *d, void *p);
    int  (*h2d)(const GpuDriver *d, unsigned long long dst, const void *src, size_t n);
    int  (*d2h)(const GpuDriver *d, void *dst, unsigned long long src, size_t n);
    int  (*d2d)(const GpuDriver *d, unsigned long long dst, unsigned long long src, size_t n);
    // Async copies on a stream; -1 when the driver has no async entry point.
    int  (*h2d_async)(const GpuDriver *d, unsigned long long dst, const void *src,
                      size_t n, void *stream);
    int  (*d2h_async)(const GpuDriver *d, void *dst, unsigned long long src,
                      size_t n, void *stream);

    // Modules: JIT-load a PTX image and resolve an entry point by name.
    int  (*module_load)(const GpuDriver *d, const void *ptx, void **mod);
    int  (*module_fn)(const GpuDriver *d, void *mod, const char *name, void **fn);
    // Kernel launch on a stream (NULL = default context stream).
    int  (*launch)(const GpuDriver *d, void *fn,
                   unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz,
                   unsigned smem, void *stream, void **args);
    int  (*sync)(const GpuDriver *d);
    int  (*stream_sync)(const GpuDriver *d, void *stream);

    // Streams and captured graphs. graph_instantiate prefers the flags form
    // (CUDA 11+) and falls back to the legacy cuGraphInstantiate.
    int  (*stream_create)(const GpuDriver *d, void **stream);
    int  (*capture_begin)(const GpuDriver *d, void *stream);
    int  (*capture_end)(const GpuDriver *d, void *stream, void **graph);
    int  (*graph_instantiate)(const GpuDriver *d, void *graph, void **exec);
    int  (*graph_launch)(const GpuDriver *d, void *exec, void *stream);
    void (*graph_exec_free)(const GpuDriver *d, void *exec);
    void (*graph_free)(const GpuDriver *d, void *graph);

    // Optional kernel metadata (registers, shared/local memory, max threads).
    int  (*fn_attr)(const GpuDriver *d, void *fn, int attr, int *out);
    // Timing events, recorded on the active stream.
    int  (*event_create)(const GpuDriver *d, void **ev);
    void (*event_destroy)(const GpuDriver *d, void *ev);
    int  (*event_record)(const GpuDriver *d, void *ev, void *stream);
    int  (*event_sync)(const GpuDriver *d, void *ev);
    int  (*event_ms)(const GpuDriver *d, void *a, void *b, double *ms);
    // Cross-stream ordering for a prefetch copy stream: non-blocking stream,
    // copy stream waits for an event recorded on the compute stream, and
    // compute waits for an event recorded on the copy stream.
    int  (*stream_create_nb)(const GpuDriver *d, void **stream);
    void (*stream_destroy)(const GpuDriver *d, void *stream);
    int  (*stream_wait_event)(const GpuDriver *d, void *stream, void *ev);
} KlDeviceOps;

// Resolve the ops for a driver table. The table itself is static; a driver
// with missing symbols simply makes the matching call return -1.
const KlDeviceOps *kl_device_for(const GpuDriver *d);

// "cuda", or "none" for a NULL table.
const char *kl_device_name(const KlDeviceOps *ops);

#endif // KLLM_KL_DEVICE_H
