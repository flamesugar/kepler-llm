// test_kl_device.c — the device-level memory ops over a fake GpuDriver.
//
// No CUDA and no card: a hand-written GpuDriver records each call and returns
// scripted results, and KlDeviceOps must forward arguments, propagate errors
// and answer -1 when a driver symbol is absent.
#include "kl_device.h"

#include <stdio.h>
#include <string.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static int n_alloc, n_free, n_halloc, n_hfree, n_h2d, n_d2h, n_d2d;
static size_t last_bytes, last_n;
static unsigned long long last_out, last_dst, last_src;
static void *last_host;
static CUresult g_alloc_rc, g_halloc_rc, g_copy_rc;

static CUresult f_alloc(CUdeviceptr *o, size_t n) {
    n_alloc++; last_bytes = n;
    if (g_alloc_rc) return g_alloc_rc;
    *o = 0xABC0;
    return 0;
}
static CUresult f_free(CUdeviceptr p) { n_free++; last_out = p; return 0; }
static CUresult f_halloc(void **o, size_t n) {
    n_halloc++; last_bytes = n;
    if (g_halloc_rc) return g_halloc_rc;
    *o = (void *)0x1234;
    return 0;
}
static CUresult f_hfree(void *p) { n_hfree++; last_host = p; return 0; }
static CUresult f_h2d(CUdeviceptr d, const void *s, size_t n) {
    n_h2d++; last_dst = d; last_src = (unsigned long long)(size_t)s; last_n = n;
    return g_copy_rc;
}
static CUresult f_d2h(void *d, CUdeviceptr s, size_t n) {
    n_d2h++; last_src = s; last_host = d; last_n = n;
    return g_copy_rc;
}
static CUresult f_d2d(CUdeviceptr d, CUdeviceptr s, size_t n) {
    n_d2d++; last_dst = d; last_src = s; last_n = n;
    return g_copy_rc;
}

int main(void) {
    GpuDriver d;
    memset(&d, 0, sizeof d);
    d.cuMemAlloc = f_alloc;
    d.cuMemFree = f_free;
    d.cuMemAllocHost = f_halloc;
    d.cuMemFreeHost = f_hfree;
    d.cuMemcpyHtoD = f_h2d;
    d.cuMemcpyDtoH = f_d2h;
    d.cuMemcpyDtoD = f_d2d;

    const KlDeviceOps *dev = kl_device_for(&d);
    ok(dev != NULL && strcmp(kl_device_name(dev), "cuda") == 0,
       "kl_device_for resolves the cuda ops");
    ok(strcmp(kl_device_name(NULL), "none") == 0,
       "kl_device_name(NULL) is none");

    unsigned long long p = 0;
    ok(dev->mem_alloc(&d, 4096, &p) == 0 && p == 0xABC0 && last_bytes == 4096,
       "mem_alloc forwards size and returns the device pointer");
    unsigned long long keep = 7;
    g_alloc_rc = 2;
    ok(dev->mem_alloc(&d, 64, &keep) == 2 && keep == 7,
       "mem_alloc propagates the driver error, out untouched");
    g_alloc_rc = 0;
    ok(dev->mem_alloc(&d, 64, NULL) == -1,
       "mem_alloc rejects a NULL out pointer");

    int before = n_free;
    dev->mem_free(&d, 0);
    ok(n_free == before, "mem_free(NULL) does not call the driver");
    dev->mem_free(&d, p);
    ok(n_free == before + 1 && last_out == p,
       "mem_free forwards the device pointer");

    void *hp = NULL;
    ok(dev->host_alloc(&d, 128, &hp) == 0 && hp == (void *)0x1234 &&
       last_bytes == 128, "host_alloc forwards size and returns pinned memory");
    g_halloc_rc = 3;
    hp = NULL;
    ok(dev->host_alloc(&d, 8, &hp) == 3 && hp == NULL,
       "host_alloc propagates the driver error");
    g_halloc_rc = 0;
    dev->host_free(&d, 0);
    ok(n_hfree == 0, "host_free(NULL) does not call the driver");
    dev->host_free(&d, (void *)0x1234);
    ok(n_hfree == 1 && last_host == (void *)0x1234,
       "host_free forwards the host pointer");

    int src = 0;
    ok(dev->h2d(&d, 0x100, &src, 16) == 0 && last_dst == 0x100 &&
       last_n == 16, "h2d forwards dst/src/size");
    ok(dev->d2h(&d, &src, 0x200, 32) == 0 && last_src == 0x200 && last_n == 32,
       "d2h forwards dst/src/size");
    ok(dev->d2d(&d, 0x300, 0x400, 8) == 0 && last_dst == 0x300 &&
       last_src == 0x400 && last_n == 8, "d2d forwards dst/src/size");
    g_copy_rc = 5;
    ok(dev->h2d(&d, 1, &src, 2) == 5 && dev->d2h(&d, &src, 1, 2) == 5 &&
       dev->d2d(&d, 1, 2, 3) == 5, "copies propagate the driver error");
    g_copy_rc = 0;

    // A driver with no optional symbols: every call fails cleanly.
    GpuDriver empty;
    memset(&empty, 0, sizeof empty);
    hp = NULL; p = 0;
    ok(dev->mem_alloc(&empty, 8, &p) == -1 &&
       dev->host_alloc(&empty, 8, &hp) == -1 &&
       dev->h2d(&empty, 1, &src, 1) == -1 &&
       dev->d2h(&empty, &src, 1, 1) == -1 &&
       dev->d2d(&empty, 1, 1, 1) == -1 &&
       dev->mem_alloc(NULL, 8, &p) == -1,
       "missing driver symbols and NULL driver answer -1");
    dev->mem_free(&empty, 0x10);
    dev->host_free(&empty, (void *)0x10);
    ok(1, "frees on an empty driver are no-ops");

    printf("\ntest_kl_device: %s (%d failures)\n",
           fails ? "FAIL" : "passed", fails);
    return fails ? 1 : 0;
}
