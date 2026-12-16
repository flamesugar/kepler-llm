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
static int n_mload, n_mfn, n_launch, n_csync, n_ssync, n_screate;
static int n_cbegin, n_cend, n_inst, n_glaunch, n_gexecfree, n_gfree;
static int n_h2da, n_d2ha, n_fattr, n_ecr, n_edestroy, n_erec, n_esync, n_ems;
static size_t last_bytes, last_n;
static unsigned long long last_out, last_dst, last_src;
static void *last_host, *last_mod, *last_stream, *last_graph, *last_exec, *last_fn;
static unsigned gx_l, gy_l, gz_l, bx_l, by_l, bz_l, smem_l;
static const char *last_name;
static CUresult g_alloc_rc, g_halloc_rc, g_copy_rc, g_ml_rc, g_mfn_rc;
static CUresult g_launch_rc, g_sync_rc, g_ssync_rc, g_sc_rc, g_cap_rc, g_inst_rc, g_gl_rc;
static int n_inst_flags;         // WithFlags entry point was used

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
static CUresult f_h2da(CUdeviceptr d, const void *s, size_t n, CUstream st) {
    n_h2da++; last_dst = d; last_src = (unsigned long long)(size_t)s;
    last_n = n; last_stream = st; return g_copy_rc;
}
static CUresult f_d2ha(void *d, CUdeviceptr s, size_t n, CUstream st) {
    n_d2ha++; last_host = d; last_src = s; last_n = n; last_stream = st;
    return g_copy_rc;
}
static int f_fattr(int *v, int attr, CUfunction fn) {
    n_fattr++; last_fn = fn; if (v) *v = attr + 10; return 0;
}
static CUresult f_ecr(void **ev, unsigned flags) {
    n_ecr++; (void)flags; if (!ev) return 1; *ev = (void *)0x7700; return 0;
}
static CUresult f_edestroy(void *ev) { n_edestroy++; last_host = ev; return 0; }
static CUresult f_erec(void *ev, CUstream st) {
    n_erec++; last_host = ev; last_stream = st; return g_copy_rc;
}
static CUresult f_esync(void *ev) { n_esync++; last_host = ev; return g_copy_rc; }
static CUresult f_ems(float *ms, void *a, void *b) {
    n_ems++; (void)a; (void)b; if (g_copy_rc) return g_copy_rc;
    *ms = 1.5f; return 0;
}
static CUresult f_ml(CUmodule *m, const void *ptx) {
    n_mload++; (void)ptx;
    if (g_ml_rc) return g_ml_rc;
    *m = (CUmodule)0xAA00;
    return 0;
}
static CUresult f_mfn(CUfunction *f, CUmodule m, const char *name) {
    n_mfn++; last_mod = m; last_name = name;
    if (g_mfn_rc) return g_mfn_rc;
    *f = (CUfunction)0xBB00;
    return 0;
}
static CUresult f_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                         unsigned bx, unsigned by, unsigned bz, unsigned smem,
                         void *stream, void **args, void **extra) {
    n_launch++; last_fn = f; gx_l = gx; gy_l = gy; gz_l = gz;
    bx_l = bx; by_l = by; bz_l = bz; smem_l = smem; last_stream = stream;
    (void)args; (void)extra;
    return g_launch_rc;
}
static CUresult f_csync(void) { n_csync++; return g_sync_rc; }
static CUresult f_sc(CUstream *s, unsigned flags) {
    n_screate++; (void)flags;
    if (g_sc_rc) return g_sc_rc;
    *s = (CUstream)0xCC00;
    return 0;
}
static CUresult f_ssync(CUstream s) { n_ssync++; last_stream = s; return g_ssync_rc; }
static CUresult f_cbegin(CUstream s, int mode) {
    n_cbegin++; last_stream = s; (void)mode; return g_cap_rc;
}
static CUresult f_cend(CUstream s, CUgraph *g) {
    n_cend++; last_stream = s;
    if (g_cap_rc) return g_cap_rc;
    *g = (CUgraph)0xDD00;
    return 0;
}
static CUresult f_inst(CUgraphExec *e, CUgraph g, void *a, void *b, size_t n);
static CUresult f_inst_flags(CUgraphExec *e, CUgraph g, unsigned long long flags) {
    n_inst_flags++; (void)flags;
    return f_inst(e, g, NULL, NULL, 0);
}
static CUresult f_inst(CUgraphExec *e, CUgraph g, void *a, void *b, size_t n) {
    n_inst++; last_graph = g; (void)a; (void)b; (void)n;
    if (g_inst_rc) return g_inst_rc;
    *e = (CUgraphExec)0xEE00;
    return 0;
}
static CUresult f_gl(CUgraphExec e, CUstream s) {
    n_glaunch++; last_exec = e; last_stream = s; return g_gl_rc;
}
static CUresult f_gexecfree(CUgraphExec e) { n_gexecfree++; last_exec = e; return 0; }
static CUresult f_gfree(CUgraph g) { n_gfree++; last_graph = g; return 0; }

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
    d.cuMemcpyHtoDAsync = f_h2da;
    d.cuMemcpyDtoHAsync = f_d2ha;
    d.cuFuncGetAttribute = f_fattr;
    d.cuEventCreate = f_ecr;
    d.cuEventDestroy = f_edestroy;
    d.cuEventRecord = f_erec;
    d.cuEventSynchronize = f_esync;
    d.cuEventElapsedTime = f_ems;
    d.cuModuleLoadData = f_ml;
    d.cuModuleGetFunction = f_mfn;
    d.cuLaunchKernel = f_launch;
    d.cuCtxSynchronize = f_csync;
    d.cuStreamCreate = f_sc;
    d.cuStreamSynchronize = f_ssync;
    d.cuStreamBeginCapture = f_cbegin;
    d.cuStreamEndCapture = f_cend;
    d.cuGraphInstantiateWithFlags = f_inst_flags;
    d.cuGraphInstantiate = f_inst;
    d.cuGraphLaunch = f_gl;
    d.cuGraphExecDestroy = f_gexecfree;
    d.cuGraphDestroy = f_gfree;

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

    // Async copies, kernel attributes, events.
    ok(dev->h2d_async(&d, 0x10, &src, 24, (void *)0x5) == 0 &&
       last_dst == 0x10 && last_n == 24 && last_stream == (void *)0x5,
       "h2d_async forwards dst/src/size/stream");
    ok(dev->d2h_async(&d, &src, 0x20, 48, (void *)0x6) == 0 &&
       last_src == 0x20 && last_n == 48 && last_stream == (void *)0x6,
       "d2h_async forwards dst/src/size/stream");
    g_copy_rc = 14;
    ok(dev->h2d_async(&d, 1, &src, 1, NULL) == 14 &&
       dev->d2h_async(&d, &src, 1, 1, NULL) == 14,
       "async copies propagate the driver error");
    g_copy_rc = 0;
    int attr = 0;
    ok(dev->fn_attr(&d, (void *)0xBB00, 4, &attr) == 0 && attr == 14 &&
       last_fn == (void *)0xBB00 && n_fattr == 1,
       "fn_attr forwards function and attribute");
    ok(dev->fn_attr(&d, NULL, 4, &attr) == -1 &&
       dev->fn_attr(&d, (void *)0xBB00, 4, NULL) == -1,
       "fn_attr rejects NULL function or output");

    void *ev = NULL;
    ok(dev->event_create(&d, &ev) == 0 && ev == (void *)0x7700 && n_ecr == 1,
       "event_create returns the event handle");
    ok(dev->event_record(&d, ev, (void *)0x5) == 0 && last_host == ev &&
       last_stream == (void *)0x5, "event_record uses the given stream");
    ok(dev->event_sync(&d, ev) == 0 && last_host == ev,
       "event_sync forwards the event");
    double ms = 0.0;
    ok(dev->event_ms(&d, ev, ev, &ms) == 0 && ms == 1.5,
       "event_ms returns elapsed milliseconds");
    g_copy_rc = 15;
    ok(dev->event_record(&d, ev, NULL) == 15 &&
       dev->event_sync(&d, ev) == 15 &&
       dev->event_ms(&d, ev, ev, &ms) == 15,
       "event calls propagate the driver error");
    g_copy_rc = 0;
    dev->event_destroy(&d, ev);
    dev->event_destroy(&d, NULL);
    ok(n_edestroy == 1 && last_host == ev,
       "event_destroy skips NULL");

    // Modules, launches, sync and graphs.
    void *mod = NULL, *fn = NULL;
    ok(dev->module_load(&d, "ptx", &mod) == 0 && mod == (void *)0xAA00 &&
       n_mload == 1, "module_load returns the module handle");
    g_ml_rc = 4;
    mod = NULL;
    ok(dev->module_load(&d, "ptx", &mod) == 4 && mod == NULL,
       "module_load propagates the JIT error");
    g_ml_rc = 0;
    ok(dev->module_load(&d, NULL, &mod) == -1,
       "module_load rejects an empty image");
    ok(dev->module_fn(&d, (void *)0xAA00, "gemv", &fn) == 0 &&
       fn == (void *)0xBB00 && last_mod == (void *)0xAA00 &&
       strcmp(last_name, "gemv") == 0, "module_fn forwards module and name");
    g_mfn_rc = 6;
    fn = NULL;
    ok(dev->module_fn(&d, (void *)0xAA00, "nope", &fn) == 6 && fn == NULL,
       "module_fn propagates a missing symbol");

    int args[2] = { 0, 0 };
    ok(dev->launch(&d, (void *)0xBB00, 7, 2, 1, 256, 1, 1, 0, (void *)0x5,
                   (void **)args) == 0 &&
       last_fn == (void *)0xBB00 && gx_l == 7 && gy_l == 2 && gz_l == 1 &&
       bx_l == 256 && by_l == 1 && bz_l == 1 && last_stream == (void *)0x5,
       "launch forwards function, grid, block and stream");
    g_launch_rc = 8;
    ok(dev->launch(&d, (void *)0xBB00, 1, 1, 1, 1, 1, 1, 0, NULL,
                   (void **)args) == 8, "launch propagates the driver error");
    g_launch_rc = 0;
    ok(dev->sync(&d) == 0 && n_csync == 1, "sync calls cuCtxSynchronize");
    g_sync_rc = 9;
    ok(dev->sync(&d) == 9, "sync propagates the driver error");
    g_sync_rc = 0;

    void *stream = NULL;
    ok(dev->stream_create(&d, &stream) == 0 && stream == (void *)0xCC00 &&
       n_screate == 1, "stream_create returns the stream");
    g_sc_rc = 10;
    stream = NULL;
    ok(dev->stream_create(&d, &stream) == 10 && stream == NULL,
       "stream_create propagates the driver error");
    g_sc_rc = 0;
    stream = (void *)0xCC00;
    ok(dev->stream_sync(&d, stream) == 0 && last_stream == stream,
       "stream_sync forwards the stream");
    g_ssync_rc = 11;
    ok(dev->stream_sync(&d, stream) == 11 &&
       dev->stream_sync(&d, NULL) == -1, "stream_sync error and NULL stream");
    g_ssync_rc = 0;

    void *graph = NULL, *exec = NULL;
    ok(dev->capture_begin(&d, stream) == 0 && last_stream == stream,
       "capture_begin forwards the stream");
    ok(dev->capture_end(&d, stream, &graph) == 0 && graph == (void *)0xDD00 &&
       n_cend == 1, "capture_end returns the captured graph");
    g_inst_rc = 12;
    ok(dev->graph_instantiate(&d, graph, &exec) == 12 && exec == NULL,
       "graph_instantiate propagates the instantiate error");
    g_inst_rc = 0;
    ok(dev->graph_instantiate(&d, graph, &exec) == 0 &&
       exec == (void *)0xEE00 && last_graph == graph && n_inst_flags == 2,
       "graph_instantiate uses the flags form when present");
    ok(dev->graph_launch(&d, exec, stream) == 0 && last_exec == exec &&
       last_stream == stream, "graph_launch forwards exec and stream");
    g_gl_rc = 13;
    ok(dev->graph_launch(&d, exec, stream) == 13,
       "graph_launch propagates the driver error");
    g_gl_rc = 0;
    dev->graph_exec_free(&d, exec);
    dev->graph_free(&d, graph);
    ok(n_gexecfree == 1 && last_exec == exec && n_gfree == 1 &&
       last_graph == graph, "graph frees forward both handles");
    dev->graph_exec_free(&d, NULL);
    dev->graph_free(&d, NULL);
    ok(n_gexecfree == 1 && n_gfree == 1, "NULL graph handles are not freed");
    // No flags form: fall back to the legacy instantiate.
    d.cuGraphInstantiateWithFlags = NULL;
    exec = NULL;
    ok(dev->graph_instantiate(&d, graph, &exec) == 0 &&
       exec == (void *)0xEE00, "graph_instantiate falls back to legacy form");
    d.cuGraphInstantiate = NULL;
    ok(dev->graph_instantiate(&d, graph, &exec) == -1,
       "graph_instantiate without either symbol answers -1");

    // A driver with no optional symbols: every call fails cleanly.
    GpuDriver empty;
    memset(&empty, 0, sizeof empty);
    hp = NULL; p = 0;
    ok(dev->mem_alloc(&empty, 8, &p) == -1 &&
       dev->host_alloc(&empty, 8, &hp) == -1 &&
       dev->h2d(&empty, 1, &src, 1) == -1 &&
       dev->d2h(&empty, &src, 1, 1) == -1 &&
       dev->d2d(&empty, 1, 1, 1) == -1 &&
       dev->mem_alloc(NULL, 8, &p) == -1 &&
       dev->module_load(&empty, "ptx", &hp) == -1 &&
       dev->module_fn(&empty, &src, "x", &hp) == -1 &&
       dev->launch(&empty, &src, 1, 1, 1, 1, 1, 1, 0, NULL, &hp) == -1 &&
       dev->sync(&empty) == -1 && dev->stream_sync(&empty, &src) == -1 &&
       dev->capture_begin(&empty, &src) == -1 &&
       dev->capture_end(&empty, &src, &hp) == -1 &&
       dev->graph_instantiate(&empty, &src, &hp) == -1 &&
       dev->graph_launch(&empty, &src, &src) == -1 &&
       dev->h2d_async(&empty, 1, &src, 1, NULL) == -1 &&
       dev->d2h_async(&empty, &src, 1, 1, NULL) == -1 &&
       dev->fn_attr(&empty, &src, 1, &src) == -1 &&
       dev->event_create(&empty, &hp) == -1 &&
       dev->event_record(&empty, &src, NULL) == -1 &&
       dev->event_sync(&empty, &src) == -1 &&
       dev->event_ms(&empty, &src, &src, &ms) == -1,
       "missing driver symbols and NULL driver answer -1");
    dev->mem_free(&empty, 0x10);
    dev->host_free(&empty, (void *)0x10);
    ok(1, "frees on an empty driver are no-ops");

    printf("\ntest_kl_device: %s (%d failures)\n",
           fails ? "FAIL" : "passed", fails);
    return fails ? 1 : 0;
}
