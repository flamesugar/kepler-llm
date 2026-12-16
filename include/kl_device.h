// kl_device.h — device-level operations above the CUDA driver table.
//
// GpuDriver is the raw symbol table; KlDeviceOps is the engine's view of a
// device: allocate/free device and pinned host memory, and copy between host,
// device and device. gpu.c talks to the card through this table only, so a
// fake GpuDriver exercises the memory path without CUDA. Module loading,
// kernel launches and graphs join this table in the following steps.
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
} KlDeviceOps;

// Resolve the ops for a driver table. The table itself is static; a driver
// with missing symbols simply makes the matching call return -1.
const KlDeviceOps *kl_device_for(const GpuDriver *d);

// "cuda", or "none" for a NULL table.
const char *kl_device_name(const KlDeviceOps *ops);

#endif // KLLM_KL_DEVICE_H
