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

static int dev_h2d_async(const GpuDriver *d, unsigned long long dst,
                         const void *src, size_t n, void *stream) {
    if (!d || !d->cuMemcpyHtoDAsync) return -1;
    return d->cuMemcpyHtoDAsync((CUdeviceptr)dst, src, n, (CUstream)stream);
}

static int dev_d2h_async(const GpuDriver *d, void *dst,
                         unsigned long long src, size_t n, void *stream) {
    if (!d || !d->cuMemcpyDtoHAsync) return -1;
    return d->cuMemcpyDtoHAsync(dst, (CUdeviceptr)src, n, (CUstream)stream);
}

static int dev_module_load(const GpuDriver *d, const void *ptx, void **mod) {
    if (!d || !ptx || !mod || !d->cuModuleLoadData) return -1;
    CUmodule m = NULL;
    CUresult r = d->cuModuleLoadData(&m, ptx);
    if (r) return r;
    *mod = m;
    return 0;
}

static int dev_module_fn(const GpuDriver *d, void *mod, const char *name,
                         void **fn) {
    if (!d || !mod || !name || !fn || !d->cuModuleGetFunction) return -1;
    CUfunction f = NULL;
    CUresult r = d->cuModuleGetFunction(&f, (CUmodule)mod, name);
    if (r) return r;
    *fn = f;
    return 0;
}

static int dev_launch(const GpuDriver *d, void *fn,
                      unsigned gx, unsigned gy, unsigned gz,
                      unsigned bx, unsigned by, unsigned bz,
                      unsigned smem, void *stream, void **args) {
    if (!d || !fn || !d->cuLaunchKernel) return -1;
    return d->cuLaunchKernel((CUfunction)fn, gx, gy, gz, bx, by, bz, smem,
                             (CUstream)stream, args, NULL);
}

static int dev_sync(const GpuDriver *d) {
    if (!d || !d->cuCtxSynchronize) return -1;
    return d->cuCtxSynchronize();
}

static int dev_stream_sync(const GpuDriver *d, void *stream) {
    if (!d || !stream || !d->cuStreamSynchronize) return -1;
    return d->cuStreamSynchronize((CUstream)stream);
}

static int dev_stream_create(const GpuDriver *d, void **stream) {
    if (!d || !stream || !d->cuStreamCreate) return -1;
    CUstream s = NULL;
    CUresult r = d->cuStreamCreate(&s, 0);
    if (r) return r;
    *stream = s;
    return 0;
}

static int dev_capture_begin(const GpuDriver *d, void *stream) {
    if (!d || !stream || !d->cuStreamBeginCapture) return -1;
    return d->cuStreamBeginCapture((CUstream)stream, 1 /* GLOBAL */);
}

static int dev_capture_end(const GpuDriver *d, void *stream, void **graph) {
    if (!d || !stream || !graph || !d->cuStreamEndCapture) return -1;
    CUgraph g = NULL;
    CUresult r = d->cuStreamEndCapture((CUstream)stream, &g);
    if (r) return r;
    *graph = g;
    return 0;
}

static int dev_graph_instantiate(const GpuDriver *d, void *graph, void **exec) {
    if (!d || !graph || !exec) return -1;
    CUgraphExec e = NULL;
    CUresult r;
    if (d->cuGraphInstantiateWithFlags)
        r = d->cuGraphInstantiateWithFlags(&e, (CUgraph)graph, 0);
    else if (d->cuGraphInstantiate)
        r = d->cuGraphInstantiate(&e, (CUgraph)graph, NULL, NULL, 0);
    else
        return -1;
    if (r) return r;
    *exec = e;
    return 0;
}

static int dev_graph_launch(const GpuDriver *d, void *exec, void *stream) {
    if (!d || !exec || !d->cuGraphLaunch) return -1;
    return d->cuGraphLaunch((CUgraphExec)exec, (CUstream)stream);
}

static void dev_graph_exec_free(const GpuDriver *d, void *exec) {
    if (d && exec && d->cuGraphExecDestroy) d->cuGraphExecDestroy((CUgraphExec)exec);
}

static void dev_graph_free(const GpuDriver *d, void *graph) {
    if (d && graph && d->cuGraphDestroy) d->cuGraphDestroy((CUgraph)graph);
}

static int dev_fn_attr(const GpuDriver *d, void *fn, int attr, int *out) {
    if (!d || !fn || !out || !d->cuFuncGetAttribute) return -1;
    return d->cuFuncGetAttribute(out, attr, (CUfunction)fn);
}

static int dev_event_create(const GpuDriver *d, void **ev) {
    if (!d || !ev || !d->cuEventCreate) return -1;
    void *e = NULL;
    CUresult r = d->cuEventCreate(&e, 0);
    if (r) return r;
    *ev = e;
    return 0;
}

static void dev_event_destroy(const GpuDriver *d, void *ev) {
    if (d && ev && d->cuEventDestroy) d->cuEventDestroy(ev);
}

static int dev_event_record(const GpuDriver *d, void *ev, void *stream) {
    if (!d || !ev || !d->cuEventRecord) return -1;
    return d->cuEventRecord(ev, (CUstream)stream);
}

static int dev_event_sync(const GpuDriver *d, void *ev) {
    if (!d || !ev || !d->cuEventSynchronize) return -1;
    return d->cuEventSynchronize(ev);
}

static int dev_event_ms(const GpuDriver *d, void *a, void *b, double *ms) {
    if (!d || !a || !b || !ms || !d->cuEventElapsedTime) return -1;
    float f = -1.0f;
    CUresult r = d->cuEventElapsedTime(&f, a, b);
    if (r) return r;
    *ms = (double)f;
    return 0;
}

static int dev_stream_create_nb(const GpuDriver *d, void **stream) {
    if (!d || !stream || !d->cuStreamCreate) return -1;
    CUstream s = NULL;
    CUresult r = d->cuStreamCreate(&s, 1 /* CU_STREAM_NON_BLOCKING */);
    if (r) return r;
    *stream = s;
    return 0;
}

static void dev_stream_destroy(const GpuDriver *d, void *stream) {
    if (d && stream && d->cuStreamDestroy) d->cuStreamDestroy((CUstream)stream);
}

static int dev_stream_wait_event(const GpuDriver *d, void *stream, void *ev) {
    if (!d || !stream || !ev || !d->cuStreamWaitEvent) return -1;
    return d->cuStreamWaitEvent((CUstream)stream, ev, 0);
}

static const KlDeviceOps g_dev_cuda = {
    "cuda", dev_mem_alloc, dev_mem_free, dev_host_alloc, dev_host_free,
    dev_h2d, dev_d2h, dev_d2d, dev_h2d_async, dev_d2h_async,
    dev_module_load, dev_module_fn, dev_launch, dev_sync, dev_stream_sync,
    dev_stream_create, dev_capture_begin, dev_capture_end,
    dev_graph_instantiate, dev_graph_launch, dev_graph_exec_free, dev_graph_free,
    dev_fn_attr, dev_event_create, dev_event_destroy, dev_event_record,
    dev_event_sync, dev_event_ms,
    dev_stream_create_nb, dev_stream_destroy, dev_stream_wait_event
};

const KlDeviceOps *kl_device_for(const GpuDriver *d) {
    (void)d;
    return &g_dev_cuda;
}

const char *kl_device_name(const KlDeviceOps *ops) {
    return ops && ops->name ? ops->name : "none";
}
