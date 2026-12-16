// kl_device.c — see kl_device.h.
#include "kl_device.h"

static int dev_mem_alloc(const GpuDriver *d, size_t bytes, unsigned long long *out) {
    if (!d || !out || !d->cuMemAlloc) return -1;
    CUdeviceptr p = 0;
    CUresult r = d->cuMemAlloc(&p, bytes);
    if (r) return r;
    *out = (unsigned long long)p;
    return 0;
}

static void dev_mem_free(const GpuDriver *d, unsigned long long p) {
    if (d && p && d->cuMemFree) d->cuMemFree((CUdeviceptr)p);
}

static int dev_host_alloc(const GpuDriver *d, size_t bytes, void **out) {
    if (!d || !out || !d->cuMemAllocHost) return -1;
    void *p = NULL;
    CUresult r = d->cuMemAllocHost(&p, bytes);
    if (r) return r;
    *out = p;
    return 0;
}

static void dev_host_free(const GpuDriver *d, void *p) {
    if (d && p && d->cuMemFreeHost) d->cuMemFreeHost(p);
}

static int dev_h2d(const GpuDriver *d, unsigned long long dst,
                   const void *src, size_t n) {
    if (!d || !d->cuMemcpyHtoD) return -1;
    return d->cuMemcpyHtoD((CUdeviceptr)dst, src, n);
}

static int dev_d2h(const GpuDriver *d, void *dst,
                   unsigned long long src, size_t n) {
    if (!d || !d->cuMemcpyDtoH) return -1;
    return d->cuMemcpyDtoH(dst, (CUdeviceptr)src, n);
}

static int dev_d2d(const GpuDriver *d, unsigned long long dst,
                   unsigned long long src, size_t n) {
    if (!d || !d->cuMemcpyDtoD) return -1;
    return d->cuMemcpyDtoD((CUdeviceptr)dst, (CUdeviceptr)src, n);
}

static const KlDeviceOps g_dev_cuda = {
    "cuda", dev_mem_alloc, dev_mem_free, dev_host_alloc, dev_host_free,
    dev_h2d, dev_d2h, dev_d2d
};

const KlDeviceOps *kl_device_for(const GpuDriver *d) {
    (void)d;
    return &g_dev_cuda;
}

const char *kl_device_name(const KlDeviceOps *ops) {
    return ops && ops->name ? ops->name : "none";
}
