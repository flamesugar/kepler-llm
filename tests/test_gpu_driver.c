// test_gpu_driver.c — the driver table seam, exercised with a fake backend.
//
// No CUDA and no card: a hand-written GpuDriver answers the same entry points
// libcuda would, and gpu_caps_from_driver() must turn those answers into the
// documented kl_caps fields (or a clear error). This is the CPU-only half of
// the kl_backend work: CUDA calls no longer live as file-scope pointers.
#include "gpu.h"
#include "gpu_driver.h"

#include <stdio.h>
#include <string.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

// ---- fake driver ----------------------------------------------------------
static int g_count = 2;
static int g_sm_major = 8, g_sm_minor = 6, g_nsm = 20;
static int g_max_threads = 1024, g_shared_mem = 49152, g_unified = 1;
static int g_clock_khz = 3500000, g_bus_bits = 256;
static int g_attr_fail = -1;          // attribute id that pretends to be absent
static int g_init_rc = 0;
static int g_has_name = 1, g_has_total = 1, g_has_attrs = 1;
static unsigned long long g_vram_total = 8ULL << 30;

static int f_init(unsigned flags) { (void)flags; return g_init_rc; }
static int f_count(int *n) { *n = g_count; return 0; }
static int f_dev(CUdevice *d, int i) {
    if (i < 0 || i >= g_count) return 1;
    *d = i;
    return 0;
}
static int f_name(char *out, int cap, CUdevice d) {
    if (!g_has_name) return 1;
    snprintf(out, (size_t)cap, "Fake GPU %d", d);
    return 0;
}
static int f_attr(int *v, int id, CUdevice d) {
    (void)d;
    if (!g_has_attrs || id == g_attr_fail) return 1;
    switch (id) {
    case 75: *v = g_sm_major; break;
    case 76: *v = g_sm_minor; break;
    case 16: *v = g_nsm; break;
    case 1:  *v = g_max_threads; break;
    case 8:  *v = g_shared_mem; break;
    case 41: *v = g_unified; break;
    case 13: *v = g_clock_khz; break;
    case 37: *v = g_bus_bits; break;
    default: return 1;
    }
    return 0;
}
static int f_total(size_t *t, CUdevice d) {
    (void)d;
    if (!g_has_total) return 1;
    *t = (size_t)g_vram_total;
    return 0;
}
static int f_driver_version(int *v) { *v = 12000; return 0; }
static int f_mem_info(size_t *fr, size_t *tot) {
    *fr = (size_t)(g_vram_total - (2ULL << 30));
    *tot = (size_t)g_vram_total;
    return 0;
}
static int f_stream_begin(CUstream s, int mode) { (void)s; (void)mode; return 0; }
static int f_stream_end(CUstream s, CUgraph *g) { (void)s; *g = NULL; return 0; }
static int f_graph_launch(CUgraphExec e, CUstream s) { (void)e; (void)s; return 0; }
static int f_graph_inst(CUgraphExec *e, CUgraph g, void *a, void *b, size_t n) {
    (void)g; (void)a; (void)b; (void)n;
    *e = NULL;
    return 0;
}

static GpuDriver make_driver(void) {
    GpuDriver d;
    memset(&d, 0, sizeof d);
    d.cuInit = f_init;
    d.cuDeviceGetCount = f_count;
    d.cuDeviceGet = f_dev;
    d.cuDeviceGetName = f_name;
    d.cuDeviceGetAttribute = f_attr;
    d.cuDeviceTotalMem = f_total;
    d.cuDriverGetVersion = f_driver_version;
    d.cuMemGetInfo = f_mem_info;
    d.cuStreamBeginCapture = f_stream_begin;
    d.cuStreamEndCapture = f_stream_end;
    d.cuGraphLaunch = f_graph_launch;
    d.cuGraphInstantiate = f_graph_inst;
    return d;
}

static void reset_fake(void) {
    g_count = 2;
    g_sm_major = 8; g_sm_minor = 6; g_nsm = 20;
    g_max_threads = 1024; g_shared_mem = 49152; g_unified = 1;
    g_clock_khz = 3500000; g_bus_bits = 256;
    g_attr_fail = -1; g_init_rc = 0;
    g_has_name = g_has_total = g_has_attrs = 1;
    g_vram_total = 8ULL << 30;
}

int main(void) {
    char err[128];
    GpuCaps c;

    reset_fake();
    GpuDriver d = make_driver();
    ok(gpu_caps_from_driver(&d, 0, 0, &c, err, sizeof err) == 0,
       "fake driver: index 0 succeeds");
    ok(c.index == 0 && c.sm == 86 && c.n_sm == 20, "sm and SM count come from attributes");
    ok(strcmp(c.name, "Fake GPU 0") == 0, "device name is copied");
    ok(c.max_threads == 1024 && c.shared_mem == 49152 && c.unified_addr == 1,
       "block limits and unified addressing");
    ok(c.has_fp16 == 1 && c.has_dp4a == 1, "fp16/dp4a inferred from sm_86");
    ok(c.has_graph == 1, "graph support needs all graph entry points");
    ok(c.driver_version == 12000, "driver version is reported");
    ok(c.vram_total == 8ULL << 30, "total VRAM is reported");
    ok(c.vram_free == 0, "free VRAM is not queried without a live context");
    ok(c.bandwidth == (unsigned long long)3500000 * 1000ULL * 256ULL / 8ULL * 2ULL,
       "bandwidth = clock * bus / 8 * 2");

    ok(gpu_caps_from_driver(&d, 0, 1, &c, err, sizeof err) == 0,
       "fake driver: live context succeeds");
    ok(c.vram_free == (6ULL << 30), "live context fills free VRAM");

    ok(gpu_caps_from_driver(&d, 1, 0, &c, err, sizeof err) == 0 && c.index == 1,
       "second card enumerates");
    ok(gpu_caps_from_driver(&d, 2, 0, &c, err, sizeof err) == -1 &&
       strstr(err, "2 present"), "missing index fails and names the count");
    ok(gpu_caps_from_driver(&d, -1, 0, &c, err, sizeof err) == -1,
       "negative index fails");

    GpuDriver empty;
    memset(&empty, 0, sizeof empty);
    ok(gpu_caps_from_driver(&empty, 0, 0, &c, err, sizeof err) == -1 &&
       strstr(err, "cuInit"), "driver without cuInit fails clearly");
    ok(gpu_caps_from_driver(NULL, 0, 0, &c, err, sizeof err) == -1,
       "NULL driver table fails");
    ok(gpu_caps_from_driver(&d, 0, 0, NULL, err, sizeof err) == -1,
       "NULL output fails");

    g_init_rc = 1;
    ok(gpu_caps_from_driver(&d, 0, 0, &c, err, sizeof err) == -1 &&
       strstr(err, "cuInit failed"), "cuInit error is propagated");
    reset_fake();

    g_sm_major = 5; g_sm_minor = 2;
    ok(gpu_caps_from_driver(&d, 0, 0, &c, err, sizeof err) == 0 &&
       c.sm == 52 && !c.has_fp16 && !c.has_dp4a,
       "sm_52 has neither fp16 nor dp4a");
    g_sm_major = 5; g_sm_minor = 3;
    ok(gpu_caps_from_driver(&d, 0, 0, &c, err, sizeof err) == 0 && c.has_fp16,
       "sm_53 advertises fp16");
    reset_fake();

    g_has_attrs = 0;
    ok(gpu_caps_from_driver(&d, 0, 0, &c, err, sizeof err) == 0 &&
       c.sm == 0 && c.n_sm == 0 && c.bandwidth == 0,
       "missing attributes leave zeroes instead of failing");
    g_has_attrs = 1;

    g_attr_fail = 13;
    ok(gpu_caps_from_driver(&d, 0, 0, &c, err, sizeof err) == 0 &&
       c.bandwidth == 0, "missing memory clock leaves bandwidth at zero");
    reset_fake();

    g_has_total = 0;
    ok(gpu_caps_from_driver(&d, 0, 1, &c, err, sizeof err) == 0 &&
       c.vram_total == (8ULL << 30), "cuMemGetInfo supplies total when needed");
    g_has_total = 1;
    reset_fake();

    d.cuStreamBeginCapture = NULL;
    ok(gpu_caps_from_driver(&d, 0, 0, &c, err, sizeof err) == 0 && !c.has_graph,
       "no capture entry point means no graph support");

    GpuDriver partial = make_driver();
    partial.cuDeviceGet = NULL;
    ok(gpu_caps_from_driver(&partial, 0, 0, &c, err, sizeof err) == -1,
       "missing cuDeviceGet fails instead of dereferencing NULL");

    printf("\ngpu_driver: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
