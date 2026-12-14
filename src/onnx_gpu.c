// onnx_gpu.c — device kernels for the native ONNX executor.
//
// One PTX module (kernels/onnx.ptx) holds every operator. The executor owns
// tensor residency; this file only moves bytes and launches. No operator here
// silently degrades: unsupported dtype/shape pairs return -1.
#include "onnx_gpu.h"
#include "gpu.h"
#include "onnx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *fn_mm_i8[4];          // uu, us, su, ss (a_sign bit1, b_sign bit0)
static void *fn_mm_f32;
static void *fn_ew[4];
static void *fn_un[4];
static void *fn_cast_i32_f32, *fn_cast_u8_f32, *fn_cast_i8_f32;
static void *fn_cast_bool_f32, *fn_cast_i64_f32;
static void *fn_cast_f32_i32, *fn_cast_f32_u8, *fn_cast_f32_i8;
static void *fn_cast_f32_bool, *fn_cast_f32_i64;
static void *fn_cast_u8_i32, *fn_cast_i32_u8, *fn_cast_i32_bool, *fn_cast_u8_bool;
static void *fn_dq_scan, *fn_dq_finish, *fn_dq_quant;
static void *fn_tr[4];             // 1,2,4,8-byte elements
static void *fn_conv1d;
static void *fn_softmax, *fn_logsoftmax;
static void *fn_where, *fn_reduce;
static void *fn_gather;
static unsigned long long dq_scratch;   // two f32: [mn, mx]
static int inited;

int og_init(void) {
    if (inited > 0) return 0;
    if (inited < 0) return -1;
    if (gpu_init()) { inited = -1; return -1; }
    static const char *names[] = {
        "mm_i8_uu", "mm_i8_us", "mm_i8_su", "mm_i8_ss", "mm_f32",
        "ew_add", "ew_sub", "ew_mul", "ew_div",
        "u_sqrt", "u_recip", "u_sigmoid", "u_isnan",
        "cast_i32_f32", "cast_u8_f32", "cast_i8_f32", "cast_bool_f32",
        "cast_i64_f32", "cast_f32_i32", "cast_f32_u8", "cast_f32_i8",
        "cast_f32_bool", "cast_f32_i64", "cast_u8_i32", "cast_i32_u8",
        "cast_i32_bool", "cast_u8_bool",
        "dq_scan", "dq_finish", "dq_quant",
        "tr_1", "tr_2", "tr_4", "tr_8", "conv1d",
        "softmax_last", "logsoftmax_last", "gather", "where_f32", "reduce_last",
    };
    static void *ptrs[] = {
        &fn_mm_i8[0], &fn_mm_i8[1], &fn_mm_i8[2], &fn_mm_i8[3], &fn_mm_f32,
        &fn_ew[0], &fn_ew[1], &fn_ew[2], &fn_ew[3],
        &fn_un[0], &fn_un[1], &fn_un[2], &fn_un[3],
        &fn_cast_i32_f32, &fn_cast_u8_f32, &fn_cast_i8_f32, &fn_cast_bool_f32,
        &fn_cast_i64_f32, &fn_cast_f32_i32, &fn_cast_f32_u8, &fn_cast_f32_i8,
        &fn_cast_f32_bool, &fn_cast_f32_i64, &fn_cast_u8_i32, &fn_cast_i32_u8,
        &fn_cast_i32_bool, &fn_cast_u8_bool,
        &fn_dq_scan, &fn_dq_finish, &fn_dq_quant,
        &fn_tr[0], &fn_tr[1], &fn_tr[2], &fn_tr[3], &fn_conv1d,
        &fn_softmax, &fn_logsoftmax, &fn_gather, &fn_where, &fn_reduce,
    };
    char path[512];
    snprintf(path, sizeof path, "%s/onnx.ptx", kllm_kernels_dir());
    if (gpu_load_module_multi(path, names, ptrs,
                              (int)(sizeof names / sizeof names[0]))) {
        fprintf(stderr, "[onnx_gpu] %s: %s\n", path, gpu_last_error());
        inited = -1;
        return -1;
    }
    if (og_dev_alloc(8, &dq_scratch)) {
        inited = -1;
        return -1;
    }
    inited = 1;
    return 0;
}

int og_ready(void) { return inited > 0; }

// Device allocations of >=1 MB cost ~0.7 ms in the driver, which dominates
// elementwise-heavy graphs. Keep a size-tagged free list and reuse blocks.
typedef struct DBlk {
    unsigned long long ptr;
    size_t bytes;
    struct DBlk *next;
} DBlk;

static DBlk *pool;
static size_t pool_bytes, live_bytes;
#define POOL_MIN   (4u << 10)
#define POOL_CAP   (192u << 20)

size_t og_dev_bytes(void) { return live_bytes + pool_bytes; }

static void pool_trim(size_t need) {
    while (pool && pool_bytes + need > POOL_CAP) {
        DBlk *b = pool;
        pool = b->next;
        pool_bytes -= b->bytes;
        gpu_mem_free(b->ptr);
        free(b);
    }
}

int og_dev_alloc(size_t bytes, unsigned long long *out) {
    if (!bytes) bytes = 1;
    if (bytes >= POOL_MIN) {
        DBlk **pp = &pool;
        while (*pp && (*pp)->bytes < bytes) pp = &(*pp)->next;
        if (*pp) {
            DBlk *b = *pp;
            *pp = b->next;
            pool_bytes -= b->bytes;
            live_bytes += b->bytes;
            *out = b->ptr;
            free(b);
            return 0;
        }
        // No fit: bound the cache before asking the driver for more.
        pool_trim(0);
    }
    if (gpu_mem_alloc(bytes, out)) {
        if (bytes < POOL_MIN) return -1;
        // Out of memory: drop the cache and retry once.
        while (pool) {
            DBlk *b = pool;
            pool = b->next;
            pool_bytes -= b->bytes;
            gpu_mem_free(b->ptr);
            free(b);
        }
        if (gpu_mem_alloc(bytes, out)) return -1;
    }
    live_bytes += bytes;
    return 0;
}

void og_dev_free(unsigned long long p, size_t bytes) {
    if (!p) return;
    if (bytes < POOL_MIN) {
        gpu_mem_free(p);
        if (live_bytes >= bytes) live_bytes -= bytes;
        return;
    }
    if (live_bytes >= bytes) live_bytes -= bytes;
    if (pool_bytes + bytes > POOL_CAP) {
        gpu_mem_free(p);
        return;
    }
    DBlk *b = malloc(sizeof *b);
    if (!b) { gpu_mem_free(p); return; }
    b->ptr = p;
    b->bytes = bytes;
    b->next = pool;
    pool = b;
    pool_bytes += bytes;
}
int og_upload(unsigned long long dst, const void *src, size_t n) {
    return gpu_mem_h2d(dst, src, n);
}
int og_download(void *dst, unsigned long long src, size_t n) {
    return gpu_mem_d2h(dst, src, n);
}
int og_dev_copy(unsigned long long dst, unsigned long long src, size_t n) {
    return gpu_mem_copy(dst, src, n);
}
void og_sync(void) { gpu_ctx_sync(); }
int og_device_name(char *out, int cap) { return gpu_device_name(out, cap); }
const char *og_last_error(void) { return gpu_last_error(); }

int og_mm_i8(unsigned long long o, unsigned long long a, unsigned long long b,
             unsigned long long bz, int M, int K, int N, int batch,
             int astride, int bstride, int ostride,
             int azp, int bscalar, int per_col, int a_u, int b_u) {
    int idx = (a_u ? 0 : 2) | (b_u ? 0 : 1);
    unsigned gx = (unsigned)((N + 1023) / 1024);   // 256 threads * 4 columns
    unsigned gy = (unsigned)((M + 1) / 2);         // kernel owns two rows
    int flags = per_col ? 1 : 0;
    void *args[] = { &o, &a, &b, &bz, &M, &K, &N, &batch, &astride, &bstride,
                     &ostride, &azp, &bscalar, &flags };
    return gpu_kernel_launch(fn_mm_i8[idx], gx, gy, (unsigned)batch,
                             256, 1, 1, 0, args);
}

int og_mm_f32(unsigned long long o, unsigned long long a, unsigned long long b,
              int M, int K, int N, int batch,
              int astride, int bstride, int ostride) {
    unsigned gx = (unsigned)((N + 1023) / 1024);
    void *args[] = { &o, &a, &b, &M, &K, &N, &batch, &astride, &bstride,
                     &ostride };
    return gpu_kernel_launch(fn_mm_f32, gx, (unsigned)M, (unsigned)batch,
                             256, 1, 1, 0, args);
}

int og_ew(int kind, unsigned long long o, unsigned long long a,
          unsigned long long b, int rows, int cols, int colblocks,
          int ola, int olb, const int *od, const int *astr, const int *bstr,
          int nd) {
    if (kind < 0 || kind > 3) return -1;
    void *args[] = { &o, &a, &b, &rows, &cols, &colblocks, &ola, &olb,
                     (int *)&od[0], (int *)&od[1], (int *)&od[2],
                     (int *)&od[3], (int *)&od[4], (int *)&od[5],
                     (int *)&astr[0], (int *)&astr[1], (int *)&astr[2],
                     (int *)&astr[3], (int *)&astr[4], (int *)&astr[5],
                     (int *)&bstr[0], (int *)&bstr[1], (int *)&bstr[2],
                     (int *)&bstr[3], (int *)&bstr[4], (int *)&bstr[5], &nd };
    unsigned gx = (unsigned)rows * (unsigned)colblocks;
    return gpu_kernel_launch(fn_ew[kind], gx, 1, 1, 256, 1, 1, 0, args);
}

int og_unary(int kind, unsigned long long o, unsigned long long a, int n) {
    if (kind < 0 || kind > 3) return -1;
    unsigned gx = (unsigned)((n + 255) / 256);
    void *args[] = { &o, &a, &n };
    return gpu_kernel_launch(fn_un[kind], gx, 1, 1, 256, 1, 1, 0, args);
}

int og_where(unsigned long long o, unsigned long long c, unsigned long long a,
             unsigned long long b, int rows, int cols, int colblocks,
             int oc, int oa, int ob,
             const int *od, const int *cs, const int *as, const int *bs,
             int nd) {
    void *args[] = { &o, &c, &a, &b, &rows, &cols, &colblocks, &oc, &oa, &ob,
                     (int *)&od[0], (int *)&od[1], (int *)&od[2],
                     (int *)&od[3], (int *)&od[4], (int *)&od[5],
                     (int *)&cs[0], (int *)&cs[1], (int *)&cs[2],
                     (int *)&cs[3], (int *)&cs[4], (int *)&cs[5],
                     (int *)&as[0], (int *)&as[1], (int *)&as[2],
                     (int *)&as[3], (int *)&as[4], (int *)&as[5],
                     (int *)&bs[0], (int *)&bs[1], (int *)&bs[2],
                     (int *)&bs[3], (int *)&bs[4], (int *)&bs[5], &nd };
    unsigned gx = (unsigned)rows * (unsigned)colblocks;
    return gpu_kernel_launch(fn_where, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_reduce(int kind, unsigned long long o, unsigned long long a,
              int rows, int cols) {
    if (kind < 0 || kind > 3) return -1;
    unsigned gx = (unsigned)((rows + 255) / 256);
    void *args[] = { &o, &a, &rows, &cols, &kind };
    return gpu_kernel_launch(fn_reduce, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_cast(int from, int to, unsigned long long o, unsigned long long a,
            int n) {
    void *fn = NULL;
    if (to == ONNX_FLOAT) {
        if (from == ONNX_INT32) fn = fn_cast_i32_f32;
        else if (from == ONNX_UINT8) fn = fn_cast_u8_f32;
        else if (from == ONNX_INT8) fn = fn_cast_i8_f32;
        else if (from == ONNX_BOOL) fn = fn_cast_bool_f32;
        else if (from == ONNX_INT64) fn = fn_cast_i64_f32;
    } else if (from == ONNX_FLOAT) {
        if (to == ONNX_INT32) fn = fn_cast_f32_i32;
        else if (to == ONNX_UINT8) fn = fn_cast_f32_u8;
        else if (to == ONNX_INT8) fn = fn_cast_f32_i8;
        else if (to == ONNX_BOOL) fn = fn_cast_f32_bool;
        else if (to == ONNX_INT64) fn = fn_cast_f32_i64;
    } else if (from == ONNX_UINT8 && to == ONNX_INT32) fn = fn_cast_u8_i32;
    else if (from == ONNX_INT32 && to == ONNX_UINT8) fn = fn_cast_i32_u8;
    else if (from == ONNX_INT32 && to == ONNX_BOOL) fn = fn_cast_i32_bool;
    else if (from == ONNX_UINT8 && to == ONNX_BOOL) fn = fn_cast_u8_bool;
    if (!fn) return -1;
    unsigned gx = (unsigned)((n + 255) / 256);
    void *args[] = { &o, &a, &n };
    return gpu_kernel_launch(fn, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_dynquant(unsigned long long y, unsigned long long scale,
                unsigned long long zp, unsigned long long a, int n) {
    unsigned long long mn = dq_scratch, mx = dq_scratch + 4;
    void *a1[] = { &a, &mn, &mx, &n };
    if (gpu_kernel_launch(fn_dq_scan, 1, 1, 1, 256, 1, 1, 0, a1)) return -1;
    void *a2[] = { &mn, &mx, &scale, &zp };
    if (gpu_kernel_launch(fn_dq_finish, 1, 1, 1, 1, 1, 1, 0, a2)) return -1;
    unsigned gx = (unsigned)((n + 255) / 256);
    void *a3[] = { &y, &a, &scale, &zp, &n };
    return gpu_kernel_launch(fn_dq_quant, gx, 1, 1, 256, 1, 1, 0, a3);
}

int og_transpose(unsigned long long o, unsigned long long a, int rows,
                 int cols, int colblocks, int slast, const int *od,
                 const int *sstr, int nd, int elem_size) {
    int wi;
    if (elem_size == 1) wi = 0;
    else if (elem_size == 2) wi = 1;
    else if (elem_size == 4) wi = 2;
    else if (elem_size == 8) wi = 3;
    else return -1;
    void *args[] = { &o, &a, &rows, &cols, &colblocks, &slast,
                     (int *)&od[0], (int *)&od[1], (int *)&od[2],
                     (int *)&od[3], (int *)&od[4], (int *)&od[5],
                     (int *)&sstr[0], (int *)&sstr[1], (int *)&sstr[2],
                     (int *)&sstr[3], (int *)&sstr[4], (int *)&sstr[5], &nd };
    unsigned gx = (unsigned)rows * (unsigned)colblocks;
    return gpu_kernel_launch(fn_tr[wi], gx, 1, 1, 256, 1, 1, 0, args);
}

int og_conv1d(unsigned long long o, unsigned long long a, unsigned long long w,
              unsigned long long bias, int has_bias, int N, int C, int L,
              int M, int Lout, int K, int Cg, int group, int stride, int dil,
              int pad) {
    int total = N * M * Lout;
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &o, &a, &w, &bias, &N, &C, &L, &M, &Lout, &K, &Cg,
                     &group, &stride, &dil, &pad, &has_bias, &total };
    return gpu_kernel_launch(fn_conv1d, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_softmax(int log_softmax, unsigned long long o, unsigned long long a,
               int rows, int cols) {
    void *args[] = { &o, &a, &rows, &cols };
    return gpu_kernel_launch(log_softmax ? fn_logsoftmax : fn_softmax,
                             (unsigned)rows, 1, 1, 256, 1, 1, 0, args);
}

int og_gather(unsigned long long o, unsigned long long a,
              unsigned long long idx, int outer, int axis_dim, int inner,
              int K, int total, int esize, int i64) {
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &o, &a, &idx, &outer, &axis_dim, &inner, &K, &total,
                     &esize, &i64 };
    return gpu_kernel_launch(fn_gather, gx, 1, 1, 256, 1, 1, 0, args);
}
