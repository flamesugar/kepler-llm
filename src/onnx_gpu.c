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
static void *fn_mm_i8v[2];         // uu, us with 4-byte vector loads of A
static void *fn_mm_i8_bz;          // u8 A, per-column u8 bzp folded into B
static void *fn_mm_i8_fs[2];       // sums kernel tiles: 4x4 and 8x2
static void *fn_rowsum, *fn_colsum;
static void *fn_mm_f32, *fn_mm_f32_t[4];  // rows: 4, 5, 6, 8
static void *fn_mm_f32_w5;              // warp-shared B tile
static void *fn_ew[4];
static void *fn_un[11];
static void *fn_layernorm;
static void *fn_mm_f32_nt, *fn_mm_f32_nn;
static void *fn_vision_gelu, *fn_vision_bias, *fn_vision_add;
static void *fn_vision_qkv_rope;
static void *fn_g4_rmsnorm, *fn_g4_clamp, *fn_g4_pos_add, *fn_g4_geglu;
static void *fn_g4_rope2d, *fn_g4_pool, *fn_g4_softmax;
static void *fn_cast_i32_f32, *fn_cast_u8_f32, *fn_cast_i8_f32;
static void *fn_cast_bool_f32, *fn_cast_i64_f32;
static void *fn_cast_f32_i32, *fn_cast_f32_u8, *fn_cast_f32_i8;
static void *fn_cast_f32_bool, *fn_cast_f32_i64;
static void *fn_cast_u8_i32, *fn_cast_i32_u8, *fn_cast_i32_bool, *fn_cast_u8_bool;
static void *fn_dq_scan, *fn_dq_finish, *fn_dq_quant;
static void *fn_tr[4];             // 1,2,4,8-byte elements
static void *fn_conv1d, *fn_convt1d, *fn_conv_col, *fn_bias_col;
static void *fn_softmax, *fn_logsoftmax;
static void *fn_where, *fn_reduce, *fn_reduce_axis;
static void *fn_scopy[4];              // 1,2,4,8-byte elements
static unsigned long long zero_scratch;
static void *fn_gather;
static unsigned long long dq_scratch;   // two f32: [mn, mx]
static int inited;

int og_init(void) {
    if (inited > 0) return 0;
    if (inited < 0) return -1;
    if (gpu_init()) { inited = -1; return -1; }
    static const char *names[] = {
        "mm_i8_uu", "mm_i8_us", "mm_i8_su", "mm_i8_ss",
        "mm_i8v_uu", "mm_i8v_us", "mm_i8_bz",
        "mm_i8_fs", "mm_i8_fs82",
        "rowsum_u8", "colsum_u8", "mm_f32", "mm_f32_t4", "mm_f32_t5",
        "mm_f32_t6", "mm_f32_t8", "mm_f32_w5",
        "ew_add", "ew_sub", "ew_mul", "ew_div",
        "u_sqrt", "u_recip", "u_sigmoid", "u_isnan",
        "u_tanh", "u_exp", "u_neg", "u_ceil", "u_relu", "u_leaky", "u_erf",
        "cast_i32_f32", "cast_u8_f32", "cast_i8_f32", "cast_bool_f32",
        "cast_i64_f32", "cast_f32_i32", "cast_f32_u8", "cast_f32_i8",
        "cast_f32_bool", "cast_f32_i64", "cast_u8_i32", "cast_i32_u8",
        "cast_i32_bool", "cast_u8_bool",
        "dq_scan", "dq_finish", "dq_quant",
        "tr_1", "tr_2", "tr_4", "tr_8", "conv1d", "convt1d", "conv_col", "bias_col",
        "softmax_last", "logsoftmax_last", "gather", "where_f32", "reduce_last",
        "reduce_axis", "layernorm",
        "mm_f32_nt", "mm_f32_nn", "vision_gelu", "vision_bias",
        "vision_add",
        "vision_qkv_rope",
        "g4_rmsnorm", "g4_clamp", "g4_pos_add", "g4_geglu",
        "g4_rope2d", "g4_pool", "g4_softmax",
        "scopy_1", "scopy_2", "scopy_4", "scopy_8",
    };
    static void *ptrs[] = {
        &fn_mm_i8[0], &fn_mm_i8[1], &fn_mm_i8[2], &fn_mm_i8[3],
        &fn_mm_i8v[0], &fn_mm_i8v[1], &fn_mm_i8_bz,
        &fn_mm_i8_fs[0], &fn_mm_i8_fs[1],
        &fn_rowsum, &fn_colsum, &fn_mm_f32, &fn_mm_f32_t[0],
        &fn_mm_f32_t[1], &fn_mm_f32_t[2], &fn_mm_f32_t[3],
        &fn_mm_f32_w5,
        &fn_ew[0], &fn_ew[1], &fn_ew[2], &fn_ew[3],
        &fn_un[0], &fn_un[1], &fn_un[2], &fn_un[3],
        &fn_un[4], &fn_un[5], &fn_un[6], &fn_un[7], &fn_un[8],
        &fn_un[9], &fn_un[10],
        &fn_cast_i32_f32, &fn_cast_u8_f32, &fn_cast_i8_f32, &fn_cast_bool_f32,
        &fn_cast_i64_f32, &fn_cast_f32_i32, &fn_cast_f32_u8, &fn_cast_f32_i8,
        &fn_cast_f32_bool, &fn_cast_f32_i64, &fn_cast_u8_i32, &fn_cast_i32_u8,
        &fn_cast_i32_bool, &fn_cast_u8_bool,
        &fn_dq_scan, &fn_dq_finish, &fn_dq_quant,
        &fn_tr[0], &fn_tr[1], &fn_tr[2], &fn_tr[3], &fn_conv1d, &fn_convt1d,
        &fn_conv_col, &fn_bias_col,
        &fn_softmax, &fn_logsoftmax, &fn_gather, &fn_where, &fn_reduce,
        &fn_reduce_axis, &fn_layernorm,
        &fn_mm_f32_nt, &fn_mm_f32_nn, &fn_vision_gelu, &fn_vision_bias,
        &fn_vision_add,
        &fn_vision_qkv_rope,
        &fn_g4_rmsnorm, &fn_g4_clamp, &fn_g4_pos_add, &fn_g4_geglu,
        &fn_g4_rope2d, &fn_g4_pool, &fn_g4_softmax,
        &fn_scopy[0], &fn_scopy[1], &fn_scopy[2], &fn_scopy[3],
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
    // A single zero element used as the broadcast source for Pad fills.
    if (og_dev_alloc(8, &zero_scratch)) {
        inited = -1;
        return -1;
    }
    {
        unsigned long long z = 0;
        if (gpu_mem_h2d(zero_scratch, &z, 8)) { inited = -1; return -1; }
    }
    inited = 1;
    return 0;
}

int og_ready(void) { return inited > 0; }

// Device allocations of >=1 MB cost ~0.7 ms in the driver, which dominates
// elementwise-heavy graphs. Keep a size-tagged free list and reuse blocks.
typedef struct DBlk {
    unsigned long long ptr;
    size_t cap;                 // driver allocation size
    struct DBlk *next;
} DBlk;

static DBlk *pool;
static size_t pool_bytes, live_bytes, peak_bytes;

// Every block handed to an interpreter carries its driver size. Free calls
// name a tensor size, which can be smaller than the block a pool hit returned
// (a 3 MB request may reuse a 4 MB block), so trusting the call-site size would
// leak the difference from the live counter on every reuse.
#define LIVE_BUCKETS 4096
typedef struct LiveBlk {
    unsigned long long ptr;
    size_t cap;
    struct LiveBlk *next;
} LiveBlk;
static LiveBlk *live_tab[LIVE_BUCKETS];

static LiveBlk **live_slot(unsigned long long p) {
    return &live_tab[(unsigned)((p >> 8) & (LIVE_BUCKETS - 1))];
}

static int live_add(unsigned long long p, size_t cap) {
    LiveBlk **pp = live_slot(p);
    LiveBlk *b = malloc(sizeof *b);
    if (!b) return -1;
    b->ptr = p;
    b->cap = cap;
    b->next = *pp;
    *pp = b;
    return 0;
}

static int live_take(unsigned long long p, size_t *cap) {
    for (LiveBlk **pp = live_slot(p); *pp; pp = &(*pp)->next) {
        LiveBlk *b = *pp;
        if (b->ptr != p) continue;
        *pp = b->next;
        *cap = b->cap;
        free(b);
        return 0;
    }
    return -1;
}
static long st_alloc, st_free, st_poolhit, st_up, st_up_async, st_dn, st_copy, st_launch;
static size_t st_upb, st_dnb;

size_t og_up_bytes(void) { return st_upb; }
size_t og_dn_bytes(void) { return st_dnb; }
long og_up_count(void) { return st_up; }

void og_print_stats(void) {
    if (!getenv("OX_GPU_STATS")) return;
    fprintf(stderr, "[og_stats] alloc %ld free %ld poolhit %ld up %ld (%zu B) dn %ld (%zu B) "
            "copy %ld launch %ld live %zu pool %zu async %ld\n", st_alloc, st_free, st_poolhit,
            st_up, st_upb, st_dn, st_dnb, st_copy, st_launch, live_bytes,
            pool_bytes, st_up_async);
}

#define POOL_CAP   (192u << 20)

size_t og_dev_bytes(void) { return live_bytes + pool_bytes; }

void og_pool_trim(void) {
    while (pool) {
        DBlk *b = pool;
        pool = b->next;
        pool_bytes -= b->cap;
        st_free++;
        gpu_mem_free(b->ptr);
        free(b);
    }
    pool_bytes = 0;
}
void og_dev_peak_reset(void) { peak_bytes = live_bytes + pool_bytes; }
size_t og_dev_peak_bytes(void) { return peak_bytes; }
static void note_peak(void) {
    size_t cur = live_bytes + pool_bytes;
    if (cur > peak_bytes) peak_bytes = cur;
}

// Size classes: round every driver allocation to a power of two up to 1 MB and
// to 1 MB multiples above. Activations of a transformer have only a handful of
// distinct sizes, so after the first few nodes almost every request is served
// from the pool; a cuMemAlloc/cuMemFree pair costs far more than a launch and
// also synchronises the context, which used to dominate the small-op cost.
static size_t drv_size(size_t n) {
    if (n < 256) return 256;
    if (n <= (1u << 20)) {
        size_t p = 256;
        while (p < n) p <<= 1;
        return p;
    }
    return (n + (1u << 20) - 1) & ~((size_t)(1u << 20) - 1);
}

#define POOL_MAX_BLK (64u << 20)

int og_dev_alloc(size_t bytes, unsigned long long *out) {
    size_t want = drv_size(bytes ? bytes : 1);
    DBlk **best = NULL;
    size_t bestcap = (size_t)-1;
    for (DBlk **pp = &pool; *pp; pp = &(*pp)->next) {
        if ((*pp)->cap >= want && (*pp)->cap < bestcap) {
            best = pp;
            bestcap = (*pp)->cap;
        }
    }
    if (best) {
        DBlk *b = *best;
        *best = b->next;
        pool_bytes -= b->cap;
        live_bytes += b->cap;
        *out = b->ptr;
        st_poolhit++;
        if (live_add(b->ptr, b->cap)) {
            gpu_mem_free(b->ptr);
            live_bytes -= b->cap;
            free(b);
            return -1;
        }
        free(b);
        return 0;
    }
    if (gpu_mem_alloc(want, out)) {
        // Out of memory: drop the cache and retry once.
        while (pool) {
            DBlk *b = pool;
            pool = b->next;
            pool_bytes -= b->cap;
            gpu_mem_free(b->ptr);
            free(b);
        }
        if (gpu_mem_alloc(want, out)) return -1;
    }
    st_alloc++;
    live_bytes += want;
    note_peak();
    if (live_add(*out, want)) {
        gpu_mem_free(*out);
        live_bytes -= want;
        return -1;
    }
    return 0;
}

void og_dev_free(unsigned long long p, size_t bytes) {
    if (!p) return;
    size_t cap;
    if (live_take(p, &cap)) cap = drv_size(bytes);
    if (live_bytes >= cap) live_bytes -= cap;
    else live_bytes = 0;
    if (cap > POOL_MAX_BLK || pool_bytes + cap > POOL_CAP) {
        st_free++;
        gpu_mem_free(p);
        return;
    }
    DBlk *b = malloc(sizeof *b);
    if (!b) { st_free++; gpu_mem_free(p); return; }
    b->ptr = p;
    b->cap = cap;
    b->next = pool;
    pool = b;
    pool_bytes += cap;
}
// Uploads go through a small ring of page-locked buffers and are queued on the
// same stream as the kernels. A synchronous cuMemcpyHtoD waits for every
// pending kernel before it starts, so one upload per node used to drain the
// pipeline (~0.8 s of the 1.2 s GigaAM pass); the bounce also means the host
// tensor can be freed as soon as the copy is queued.
// Bulk uploads go through a small ring of 8 MB page-locked slots; the many
// tiny ones (zero points, scales, shape vectors) get their own ring of 32 KB
// slots. Sharing one ring made eight scalars fill it and drain the whole
// pipeline, which showed up as isolated 20-30 ms nodes in the trace.
#define UP_RING_SLOTS  8
#define UP_SLOT_BYTES  (8u << 20)
#define UP_SMALL_BYTES (32u << 10)
#define UP_SMALL_SLOTS 512
static char *up_ring, *up_small;
static int up_ring_ok, up_slot, up_inflight;
static int up_small_slot, up_small_inflight;

static int up_ring_init(void) {
    if (up_ring_ok) return 0;
    if (up_ring_ok < 0) return -1;
    if (!gpu_host_alloc((size_t)UP_RING_SLOTS * UP_SLOT_BYTES, (void **)&up_ring) &&
        !gpu_host_alloc((size_t)UP_SMALL_SLOTS * UP_SMALL_BYTES, (void **)&up_small)) {
        up_ring_ok = 1;
        return 0;
    }
    gpu_host_free(up_ring);
    up_ring = NULL;
    up_ring_ok = -1;
    return -1;
}

int og_upload(unsigned long long dst, const void *src, size_t n) {
    st_up++; st_upb += n;
    if (up_ring_init()) return gpu_mem_h2d(dst, src, n);
    const char *p = src;
    if (n <= UP_SMALL_BYTES) {
        if (up_small_inflight == UP_SMALL_SLOTS) {
            if (gpu_stream_sync()) return -1;
            up_small_inflight = 0;
        }
        char *slot = up_small + (size_t)up_small_slot * UP_SMALL_BYTES;
        memcpy(slot, p, n);
        if (gpu_mem_h2d_async(dst, slot, n)) return -1;
        up_small_slot = (up_small_slot + 1) % UP_SMALL_SLOTS;
        up_small_inflight++;
        st_up_async++;
        return 0;
    }
    while (n) {
        size_t chunk = n < UP_SLOT_BYTES ? n : UP_SLOT_BYTES;
        if (up_inflight == UP_RING_SLOTS) {
            if (gpu_stream_sync()) return -1;
            up_inflight = 0;
        }
        char *slot = up_ring + (size_t)up_slot * UP_SLOT_BYTES;
        memcpy(slot, p, chunk);
        if (gpu_mem_h2d_async(dst, slot, chunk)) return -1;
        up_slot = (up_slot + 1) % UP_RING_SLOTS;
        up_inflight++;
        st_up_async++;
        p += chunk;
        dst += chunk;
        n -= chunk;
    }
    return 0;
}
int og_download(void *dst, unsigned long long src, size_t n) {
    st_dn++; st_dnb += n;
    return gpu_mem_d2h(dst, src, n);
}
int og_dev_copy(unsigned long long dst, unsigned long long src, size_t n) {
    return gpu_mem_copy(dst, src, n);
}
void og_sync(void) { gpu_ctx_sync(); }
int og_device_name(char *out, int cap) { return gpu_device_name(out, cap); }
const char *og_last_error(void) { return gpu_last_error(); }

int og_ev_create(void **ev) { return gpu_event_create(ev); }
void og_ev_destroy(void *ev) { gpu_event_destroy(ev); }
int og_ev_record(void *ev) { return gpu_event_record(ev); }
int og_ev_sync(void *ev) { return gpu_event_sync(ev); }
double og_ev_ms(void *a, void *b) { return gpu_event_ms(a, b); }

int og_mm_i8(unsigned long long o, unsigned long long a, unsigned long long b,
             unsigned long long bz, int M, int K, int N, int batch,
             int astride, int bstride, int ostride,
             int azp, int bscalar, int per_col, int a_u, int b_u) {
    int idx = (a_u ? 0 : 2) | (b_u ? 0 : 1);
    // The vector variants only cover unsigned A whose rows are 4-byte aligned.
    void *fn = fn_mm_i8[idx];
    if (a_u && !(K & 3) && !(astride & 3) && fn_mm_i8v[b_u ? 0 : 1])
        fn = fn_mm_i8v[b_u ? 0 : 1];
    // Byte activations with no zero point and a per-column weight zero point
    // are the common case in int8 transformer graphs; fold bzp into B.
    if (fn_mm_i8_bz && a_u && b_u && per_col && !azp &&
        !(K & 3) && !(astride & 3))
        fn = fn_mm_i8_bz;
    unsigned gx = (unsigned)((N + 1023) / 1024);   // 256 threads * 4 columns
    unsigned gy = (unsigned)((M + 1) / 2);         // kernel owns two rows
    int flags = per_col ? 1 : 0;
    void *args[] = { &o, &a, &b, &bz, &M, &K, &N, &batch, &astride, &bstride,
                     &ostride, &azp, &bscalar, &flags };
    return gpu_kernel_launch(fn, gx, gy, (unsigned)batch,
                             256, 1, 1, 0, args);
}

int og_mm_i8_sums(unsigned long long o, unsigned long long a,
                  unsigned long long b, unsigned long long bz,
                  unsigned long long azp_dev,
                  unsigned long long sa, unsigned long long sb,
                  int M, int K, int N, int batch, int astride, int bstride,
                  int ostride, int azp, int bscalar, int per_col, int rows,
                  int cols) {
    int idx = rows == 4 && cols == 4 ? 0 : rows == 8 && cols == 2 ? 1 : -1;
    if (idx < 0 || !fn_mm_i8_fs[idx]) return -1;
    unsigned gx = (unsigned)((N + 256 * cols - 1) / (256 * cols));
    unsigned gy = (unsigned)((M + rows - 1) / rows);
    int flags = (per_col ? 1 : 0) | (azp_dev ? 2 : 0);
    unsigned dummy = 0;
    void *args[] = { &o, &a, &b, &bz, &azp_dev, &sa, &sb, &M, &K, &N, &batch,
                     &astride, &bstride, &ostride, &azp, &bscalar, &flags,
                     &dummy };
    return gpu_kernel_launch(fn_mm_i8_fs[idx], gx, gy, (unsigned)batch,
                             256, 1, 1, 0, args);
}

int og_rowsum_u8(unsigned long long o, unsigned long long a,
                 int M, int K, int batch, int astride) {
    if (!fn_rowsum) return -1;
    unsigned g = (unsigned)(((size_t)M * (size_t)batch + 255) / 256);
    void *args[] = { &o, &a, &M, &K, &batch, &astride };
    return gpu_kernel_launch(fn_rowsum, g, 1, 1, 256, 1, 1, 0, args);
}

int og_colsum_u8(unsigned long long o, unsigned long long b,
                 int K, int N, int batch, int bstride) {
    if (!fn_colsum) return -1;
    unsigned g = (unsigned)(((size_t)N * (size_t)batch + 255) / 256);
    void *args[] = { &o, &b, &K, &N, &batch, &bstride };
    return gpu_kernel_launch(fn_colsum, g, 1, 1, 256, 1, 1, 0, args);
}

// Column sums of weight tensors are invariant, and MatMulInteger runs twice
// per layer per transcription, so the first call pays for the scan and later
// ones hit the cache. Keyed by the device block, which is stable for graph
// initializers; og_colsum_reset() drops everything when a graph goes away.
typedef struct SumEnt {
    unsigned long long b;
    int K, N, bstride;
    unsigned long long sum;
} SumEnt;
#define SUM_CACHE 256
static SumEnt sum_cache[SUM_CACHE];
static int sum_cache_n;

void og_colsum_reset(void) { sum_cache_n = 0; }

int og_colsum_get(unsigned long long b, int K, int N, int bstride,
                  unsigned long long *out) {
    for (int i = 0; i < sum_cache_n; i++) {
        SumEnt *e = &sum_cache[i];
        if (e->b == b && e->K == K && e->N == N && e->bstride == bstride) {
            *out = e->sum;
            return 0;
        }
    }
    unsigned long long d;
    if (og_dev_alloc((size_t)N * 4, &d)) return -1;
    if (og_colsum_u8(d, b, K, N, 1, bstride)) return -1;
    if (sum_cache_n < SUM_CACHE) {
        SumEnt *e = &sum_cache[sum_cache_n++];
        e->b = b; e->K = K; e->N = N; e->bstride = bstride; e->sum = d;
    }
    *out = d;
    return 0;
}

int og_mm_f32(unsigned long long o, unsigned long long a, unsigned long long b,
              int M, int K, int N, int batch,
              int astride, int bstride, int ostride) {
    // 4x4 register tile: 16 outputs per thread, A read as four 4-wide vectors
    // per row and B as one 4-wide vector per K step, so a block of 256 threads
    // covers 16 rows x 64 columns and re-reads B once for all of them. The
    // vector loads need 16-byte alignment, which the pool guarantees for the
    // base pointers; the row/batch strides must then stay multiples of four.
    // Five rows per thread pays off only on wide N: it halves how often B is
    // re-read across rows, but costs registers (and some occupancy) on the
    // narrow/square shapes. Switch by the column count.
    static const int rowopt[4] = { 4, 5, 6, 8 };
    const char *re = getenv("OX_MMF32_ROWS");
    int want = re ? atoi(re) : (N >= 2048 ? 5 : 4);
    int rows = 4, slot = 0;
    for (int i = 0; i < 4; i++) if (rowopt[i] == want) { rows = want; slot = i; }
    void *tile = fn_mm_f32_t[slot];
    int aligned = (K & 3) == 0 && (astride & 3) == 0 && (bstride & 3) == 0;
    // The warp tile gives every warp of a block its own row group over the same
    // 128-column B tile, so those 8 row groups share one B pass through L1
    // instead of eight trips to DRAM. That is worth ~15% on the encoder
    // projections (52 vs 45 G MAC/s) but wastes lanes on narrow N and short M,
    // where the flat tile stays ahead.
    if (fn_mm_f32_w5 && aligned && N >= 128 && M >= 40) {
        int cg = (N + 3) / 4;
        int rg = (M + 4) / 5;                    // row groups of five rows
        int ct = (cg + 31) / 32;                 // column tiles of 32 groups
        int rt = (rg + 7) / 8;                   // row tiles of eight warps
        int gxb = ct * rt;                       // blocks per batch slice
        void *args[] = { &o, &a, &b, &M, &K, &N, &batch, &astride, &bstride,
                         &ostride, &cg, &gxb };
        return gpu_kernel_launch(fn_mm_f32_w5, (unsigned)(gxb * batch), 1, 1,
                                 256, 1, 1, 0, args);
    }
    if (tile && aligned) {
        int cg = (N + 3) / 4;
        int rg = (M + rows - 1) / rows;
        long total = (long)cg * rg;
        int gxb = (int)((total + 255) / 256);   // blocks per batch slice
        unsigned gx = (unsigned)(gxb * batch);
        void *args[] = { &o, &a, &b, &M, &K, &N, &batch, &astride, &bstride,
                         &ostride, &cg, &gxb };
        return gpu_kernel_launch(tile, gx, 1, 1, 256, 1, 1, 0, args);
    }
    // Fallback: one row per block-row, four columns per thread, block sized to
    // the shape so narrow N does not idle seven eighths of the threads.
    int cg = (N + 3) / 4;
    int bx = cg < 256 ? ((cg + 31) / 32) * 32 : 256;
    int by = 256 / bx;
    unsigned gx = (unsigned)((cg + bx - 1) / bx);
    unsigned gy = (unsigned)((M + by - 1) / by);
    void *args[] = { &o, &a, &b, &M, &K, &N, &batch, &astride, &bstride,
                     &ostride };
    return gpu_kernel_launch(fn_mm_f32, gx, gy, (unsigned)batch,
                             (unsigned)bx, (unsigned)by, 1, 0, args);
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

int og_unary(int kind, unsigned long long o, unsigned long long a, int n,
             float alpha) {
    if (kind < 0 || kind > 10) return -1;
    unsigned gx = (unsigned)((n + 255) / 256);
    void *args[] = { &o, &a, &n, &alpha };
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

int og_scopy(int esize, unsigned long long dst, unsigned long long src, int total,
             const int *ds, const int *ss, const int *ex) {
    int idx = esize == 1 ? 0 : esize == 2 ? 1 : esize == 4 ? 2 : esize == 8 ? 3 : -1;
    if (idx < 0) return -1;
    void *args[] = { &dst, &src, &total,
                     (int *)&ds[0], (int *)&ds[1], (int *)&ds[2], (int *)&ds[3],
                     (int *)&ds[4], (int *)&ds[5],
                     (int *)&ss[0], (int *)&ss[1], (int *)&ss[2], (int *)&ss[3],
                     (int *)&ss[4], (int *)&ss[5],
                     (int *)&ex[0], (int *)&ex[1], (int *)&ex[2], (int *)&ex[3],
                     (int *)&ex[4], (int *)&ex[5] };
    unsigned gx = (unsigned)(((size_t)total + 255) / 256);
    st_copy++;
    return gpu_kernel_launch(fn_scopy[idx], gx, 1, 1, 256, 1, 1, 0, args);
}

int og_fill(int esize, unsigned long long dst, int total, const int *ds,
            const int *ex) {
    static const int zeros[6] = {0, 0, 0, 0, 0, 0};
    return og_scopy(esize, dst, zero_scratch, total, ds, zeros, ex);
}

int og_reduce(int kind, unsigned long long o, unsigned long long a,
              int rows, int cols) {
    if (kind < 0 || kind > 3) return -1;
    unsigned gx = (unsigned)((rows + 255) / 256);
    void *args[] = { &o, &a, &rows, &cols, &kind };
    return gpu_kernel_launch(fn_reduce, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_reduce_axis(int kind, unsigned long long o, unsigned long long a,
                   int outer, int red, int inner) {
    if (kind < 0 || kind > 3 || outer < 0 || red < 0 || inner < 0) return -1;
    unsigned long long total = (unsigned long long)outer * (unsigned long long)inner;
    if (total > 0xffffffffULL) return -1;
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &o, &a, &outer, &red, &inner, &kind };
    return gpu_kernel_launch(fn_reduce_axis, gx, 1, 1, 256, 1, 1, 0, args);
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

int og_conv_col(unsigned long long col, unsigned long long a, int L, int Lout,
                int K, int C, int stride, int dil, int pad, int l0) {
    int total = C * K * Lout;
    if (total <= 0) return 0;
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &a, &col, &L, &Lout, &K, &C, &stride, &dil, &pad, &l0,
                     &total };
    return gpu_kernel_launch(fn_conv_col, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_bias_col(unsigned long long o, unsigned long long bias, int Lout,
                int total) {
    if (total <= 0) return 0;
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &o, &bias, &Lout, &total };
    return gpu_kernel_launch(fn_bias_col, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_convt1d(unsigned long long o, unsigned long long a,
               unsigned long long w, unsigned long long bias, int has_bias,
               int N, int Cin, int L, int Cg, int mg, int M, int Lout,
               int K, int group, int stride, int dil, int pad) {
    int total = N * M * Lout;
    if (total <= 0) return 0;
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &o, &a, &w, &bias, &N, &Cin, &L, &Cg, &mg, &M, &Lout,
                     &K, &group, &stride, &dil, &pad, &has_bias, &total };
    return gpu_kernel_launch(fn_convt1d, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_softmax(int log_softmax, unsigned long long o, unsigned long long a,
               int rows, int cols) {
    void *args[] = { &o, &a, &rows, &cols };
    return gpu_kernel_launch(log_softmax ? fn_logsoftmax : fn_softmax,
                             (unsigned)rows, 1, 1, 256, 1, 1, 0, args);
}

int og_layernorm(unsigned long long o, unsigned long long a,
                 unsigned long long gamma, unsigned long long beta,
                 int rows, int cols, float eps, int has_gamma, int has_beta) {
    if (rows < 0 || cols <= 0) return -1;
    unsigned gx = (unsigned)((rows + 255) / 256);
    unsigned flags = (unsigned)((has_gamma ? 1u : 0u) | (has_beta ? 2u : 0u));
    void *args[] = { &o, &a, &gamma, &beta, &rows, &cols, &eps, &flags };
    return gpu_kernel_launch(fn_layernorm, gx, 1, 1, 256, 1, 1, 0, args);
}

// out[M,N] = A[M,K] * B[N,K]^T (MatMul with transB). Row strides are in
// elements and must be multiples of four; there is no batch dimension because
// every caller so far addresses a slice with an explicit pointer.
int og_mm_f32_nt(unsigned long long o, unsigned long long a,
                 unsigned long long b, int M, int K, int N,
                 int astride, int bstride, int ostride) {
    if (M <= 0 || K <= 0 || N <= 0) return 0;
    if ((astride & 3) || (bstride & 3) || (ostride & 3)) return -1;
    int cg = (N + 3) / 4;
    long total = (long)cg * ((M + 3) / 4);
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &o, &a, &b, &M, &K, &N, &astride, &bstride, &ostride,
                     &cg };
    return gpu_kernel_launch(fn_mm_f32_nt, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_mm_f32_nn(unsigned long long o, unsigned long long a,
                 unsigned long long b, int M, int K, int N,
                 int astride, int bstride, int ostride) {
    if (M <= 0 || K <= 0 || N <= 0) return 0;
    if ((astride & 3) || (bstride & 3) || (ostride & 3)) return -1;
    int cg = (N + 3) / 4;
    long total = (long)cg * ((M + 3) / 4);
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &o, &a, &b, &M, &K, &N, &astride, &bstride, &ostride,
                     &cg };
    return gpu_kernel_launch(fn_mm_f32_nn, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_vision_gelu(unsigned long long o, unsigned long long a, int n) {
    float alpha = 0.0f;
    unsigned gx = (unsigned)((n + 255) / 256);
    void *args[] = { &o, &a, &n, &alpha };
    return gpu_kernel_launch(fn_vision_gelu, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_vision_bias(unsigned long long o, unsigned long long a,
                   unsigned long long bias, int cols, int total) {
    if (total <= 0) return 0;
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &o, &a, &bias, &cols, &total };
    return gpu_kernel_launch(fn_vision_bias, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_vision_add(unsigned long long o, unsigned long long a,
                  unsigned long long b, int n) {
    if (n <= 0) return 0;
    unsigned gx = (unsigned)((n + 255) / 256);
    void *args[] = { &o, &a, &b, &n };
    return gpu_kernel_launch(fn_vision_add, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_vision_qkv_rope(unsigned long long qkv, unsigned long long bias,
                       unsigned long long cs, unsigned long long sn,
                       int H, int D, int total, float scale) {
    if (total <= 0) return 0;
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &qkv, &bias, &cs, &sn, &H, &D, &total, &scale };
    return gpu_kernel_launch(fn_vision_qkv_rope, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_g4_rmsnorm(unsigned long long o, unsigned long long a,
                  unsigned long long w, int rows, int cols, float eps,
                  int weighted) {
    if (rows < 0 || cols <= 0) return -1;
    unsigned gx = (unsigned)((rows + 255) / 256);
    int has_w = weighted ? 1 : 0;
    void *args[] = { &o, &a, &w, &rows, &cols, &eps, &has_w };
    return gpu_kernel_launch(fn_g4_rmsnorm, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_g4_clamp(unsigned long long o, unsigned long long a, int n,
                float lo, float hi) {
    if (n <= 0) return 0;
    unsigned gx = (unsigned)(((size_t)n + 255) / 256);
    void *args[] = { &o, &a, &n, &lo, &hi };
    return gpu_kernel_launch(fn_g4_clamp, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_g4_pos_add(unsigned long long x, unsigned long long px,
                  unsigned long long py, int total, int C, int Wp) {
    if (total <= 0) return 0;
    unsigned gx = (unsigned)(((size_t)total + 255) / 256);
    void *args[] = { &x, &px, &py, &total, &C, &Wp };
    return gpu_kernel_launch(fn_g4_pos_add, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_g4_geglu(unsigned long long o, unsigned long long gate,
                unsigned long long up, int n) {
    if (n <= 0) return 0;
    unsigned gx = (unsigned)(((size_t)n + 255) / 256);
    void *args[] = { &o, &gate, &up, &n };
    return gpu_kernel_launch(fn_g4_geglu, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_g4_rope2d(unsigned long long x, unsigned long long cosx,
                 unsigned long long sinx, unsigned long long cosy,
                 unsigned long long siny, int Wp, int H, int D, int total) {
    if (total <= 0) return 0;
    unsigned gx = (unsigned)(((size_t)total + 255) / 256);
    void *args[] = { &x, &cosx, &sinx, &cosy, &siny, &Wp, &H, &D, &total };
    return gpu_kernel_launch(fn_g4_rope2d, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_g4_pool(unsigned long long o, unsigned long long a, int total, int C,
               int Wp, int out_x, int M, float scale) {
    if (total <= 0) return 0;
    unsigned gx = (unsigned)(((size_t)total + 255) / 256);
    void *args[] = { &o, &a, &total, &C, &Wp, &out_x, &M, &scale };
    return gpu_kernel_launch(fn_g4_pool, gx, 1, 1, 256, 1, 1, 0, args);
}

int og_g4_softmax(unsigned long long p, int rows, int cols, int stride) {
    if (rows <= 0 || cols <= 0 || stride < cols) return -1;
    void *args[] = { &p, &rows, &cols, &stride };
    return gpu_kernel_launch(fn_g4_softmax, (unsigned)rows, 1, 1, 256, 1, 1, 0, args);
}

int og_gather(unsigned long long o, unsigned long long a,
              unsigned long long idx, int outer, int axis_dim, int inner,
              int K, int total, int esize, int i64) {
    unsigned gx = (unsigned)((total + 255) / 256);
    void *args[] = { &o, &a, &idx, &outer, &axis_dim, &inner, &K, &total,
                     &esize, &i64 };
    return gpu_kernel_launch(fn_gather, gx, 1, 1, 256, 1, 1, 0, args);
}
