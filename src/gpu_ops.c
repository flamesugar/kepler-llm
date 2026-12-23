// gpu_ops.c — wrappers around the extra PTX kernels in ops.ptx.
#include "gpu_ops.h"
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#ifndef KLLM_KERNELS_DIR
#define KLLM_KERNELS_DIR "kernels"
#endif

// Kernel handles are tied to the CUDA context that loaded them. Each device
// slot keeps its own module handles (plus the small legacy staging buffers).
#define ARGMAX_PARTS 64

typedef struct {
    void *fn_gdn, *fn_l2, *fn_rms, *fn_conv, *fn_prep, *fn_grms, *fn_smul, *fn_add;
    void *fn_aprep, *fn_adec, *fn_argmax, *fn_aprep8, *fn_adec8, *fn_apart8, *fn_amerge8;
    void *fn_atile, *fn_apaged, *fn_apaged8, *fn_aprepp, *fn_aprepp8;
    void *fn_apartmx, *fn_amrgmx, *fn_addrms, *fn_convprep, *fn_gdn_r8, *fn_prep_b;
    unsigned long long argpart;   // per-CTA (val, idx) partials for split argmax
    int inited;
    unsigned long long d_qkv, d_out, d_decay, d_beta;
    size_t cap_qkv, cap_out, cap_heads;
} OpsSlot;
static OpsSlot g_ops[GPU_MAX_SLOTS];
#define OS (&g_ops[gpu_slot_current()])

int gpu_ops_init(void) {
    if (gpu_slot_current() < 0 || gpu_slot_current() >= GPU_MAX_SLOTS) return -1;
    if (OS->inited) return 0;
    static const char *names[] = {
        "gdn", "l2norm_heads", "rmsnorm_w", "conv_silu", "gdn_prep",
        "gated_rmsnorm", "silu_mul", "vadd", "attn_prep", "attn_decode",
        "attn_prep_q8", "attn_decode_q8", "argmax_f32",
        "attn_decode_part_q8", "attn_merge_q8", "attn_prefill_cache_q8",
        "attn_paged_f32", "attn_paged_q8",
        "attn_prep_paged_f32", "attn_prep_paged_q8",
        "argmax_part_f32", "argmax_merge_f32", "add_rmsnorm", "gdn_conv_prep",
        "gdn_r8", "gdn_prep_b",
    };
    void *fns[] = {
        &OS->fn_gdn, &OS->fn_l2, &OS->fn_rms, &OS->fn_conv, &OS->fn_prep, &OS->fn_grms, &OS->fn_smul,
        &OS->fn_add, &OS->fn_aprep, &OS->fn_adec, &OS->fn_aprep8, &OS->fn_adec8, &OS->fn_argmax,
        &OS->fn_apart8, &OS->fn_amerge8, &OS->fn_atile, &OS->fn_apaged, &OS->fn_apaged8,
        &OS->fn_aprepp, &OS->fn_aprepp8, &OS->fn_apartmx, &OS->fn_amrgmx, &OS->fn_addrms,
        &OS->fn_convprep, &OS->fn_gdn_r8, &OS->fn_prep_b,
    };
    char path[512];
    snprintf(path, sizeof path, "%s/ops.ptx", kllm_kernels_dir());
    if (gpu_load_module_multi(path, names, fns, (int)(sizeof names / sizeof names[0]))) return -1;
    if (!OS->argpart && gpu_ops_alloc((size_t)ARGMAX_PARTS * 8, &OS->argpart)) return -1;
    if (getenv("KLLM_DBG_FN")) fprintf(stderr, "[ops slot=%d] aprep8=%p adec8=%p\n", gpu_slot_current(), OS->fn_aprep8, OS->fn_adec8);
    OS->inited = 1;
    return 0;
}

int gpu_ops_alloc(size_t bytes, unsigned long long *out) { return gpu_mem_alloc(bytes, out); }
void gpu_ops_free(unsigned long long p) { gpu_mem_free(p); }

int gpu_ops_rmsnorm_n(unsigned long long x, unsigned long long w, unsigned long long out,
                      int n, float eps, int ntok) {
    void *args[] = { &x, &w, &out, &n, &eps };
    return gpu_kernel_launch(OS->fn_rms, 1, (unsigned)ntok, 1, 256, 1, 1, 0, args);
}

int gpu_ops_rmsnorm(unsigned long long x, unsigned long long w, unsigned long long out,
                    int n, float eps) {
    return gpu_ops_rmsnorm_n(x, w, out, n, eps, 1);
}

int gpu_ops_add_rmsnorm(unsigned long long x, unsigned long long a, unsigned long long w,
                        unsigned long long out, int n, float eps) {
    void *args[] = { &x, &a, &w, &out, &n, &eps };
    return gpu_kernel_launch(OS->fn_addrms, 1, 1, 1, 256, 1, 1, 0, args);
}

int gpu_ops_conv_silu_n(unsigned long long out, unsigned long long xin,
                        unsigned long long w, unsigned long long hist, int cd,
                        int ntok, unsigned long long xstride,
                        unsigned long long ostride) {
    unsigned grid = (unsigned)((cd + 255) / 256);
    void *args[] = { &out, &xin, &w, &hist, &cd, &ntok, &xstride, &ostride };
    return gpu_kernel_launch(OS->fn_conv, grid, 1, 1, 256, 1, 1, 0, args);
}
int gpu_ops_conv_silu(unsigned long long out, unsigned long long xin,
                      unsigned long long w, unsigned long long hist, int cd) {
    return gpu_ops_conv_silu_n(out, xin, w, hist, cd, 1, 0, 0);
}

int gpu_ops_gdn_prep_n(unsigned long long wa, unsigned long long wb, unsigned long long x,
                       unsigned long long dt, unsigned long long sa,
                       unsigned long long decay, unsigned long long bt, int m, int k,
                       int ntok, unsigned long long xstride,
                       unsigned long long dstride) {
    void *args[] = { &wa, &wb, &x, &dt, &sa, &decay, &bt, &m, &k,
                     &xstride, &dstride };
    return gpu_kernel_launch(OS->fn_prep, (unsigned)m, (unsigned)ntok, 1, 32, 1, 1, 0, args);
}
int gpu_ops_gdn_prep(unsigned long long wa, unsigned long long wb, unsigned long long x,
                     unsigned long long dt, unsigned long long sa,
                     unsigned long long decay, unsigned long long bt, int m, int k) {
    return gpu_ops_gdn_prep_n(wa, wb, x, dt, sa, decay, bt, m, k, 1, 0, 0);
}

int gpu_ops_conv_prep_dec(unsigned long long out, unsigned long long xin,
                          unsigned long long w, unsigned long long hist, int cd,
                          unsigned long long wa, unsigned long long wb, unsigned long long x,
                          unsigned long long dt, unsigned long long sa, unsigned long long decay,
                          unsigned long long bt, int m, int k) {
    unsigned long long xs = 0, os = 0, pxs = 0, ds = 0;
    int ntok = 1;
    unsigned grid = (unsigned)((cd + 255) / 256);
    unsigned mgrid = (unsigned)((m + 7) / 8);
    if (grid < mgrid) grid = mgrid;
    void *args[] = { &out, &xin, &w, &hist, &cd, &ntok, &xs, &os,
                     &wa, &wb, &x, &dt, &sa, &decay, &bt, &m, &k, &pxs, &ds };
    return gpu_kernel_launch(OS->fn_convprep, grid, 1, 1, 256, 1, 1, 0, args);
}

int gpu_ops_l2norm_n(unsigned long long x, int kdim, int nheads, float eps,
                     int ntok, unsigned long long stride) {
    void *args[] = { &x, &kdim, &nheads, &eps, &stride };
    return gpu_kernel_launch(OS->fn_l2, (unsigned)nheads, (unsigned)ntok, 1, 32, 1, 1, 0, args);
}
int gpu_ops_l2norm(unsigned long long x, int kdim, int nheads, float eps) {
    return gpu_ops_l2norm_n(x, kdim, nheads, eps, 1, 0);
}

int gpu_ops_gdn_prep_b(unsigned long long wa, unsigned long long wb, unsigned long long x,
                       unsigned long long dt, unsigned long long sa,
                       unsigned long long decay, unsigned long long bt, int m, int k,
                       int ntok, unsigned long long xstride,
                       unsigned long long dstride) {
    if (!OS->fn_prep_b || (k & 3) || ntok <= 1)
        return gpu_ops_gdn_prep_n(wa, wb, x, dt, sa, decay, bt, m, k, ntok, xstride, dstride);
    void *args[] = { &wa, &wb, &x, &dt, &sa, &decay, &bt, &m, &k,
                     &ntok, &xstride, &dstride };
    unsigned gy = (unsigned)((ntok + 7) / 8);
    return gpu_kernel_launch(OS->fn_prep_b, (unsigned)m, gy, 1, 32, 1, 1, 0, args);
}

int gpu_ops_gdn_dev_n(unsigned long long state, unsigned long long q, unsigned long long k,
                      unsigned long long v, unsigned long long decay, unsigned long long bt,
                      int kdim, int nheads, int nkgroup, unsigned long long out,
                      int ntok, unsigned long long qstride,
                      unsigned long long dstride, unsigned long long ostride) {
    if (ntok > 1 && kdim == 128 && OS->fn_gdn_r8 &&
        ((qstride | ostride) & 15) == 0) {
        int wpb = 2, bph = kdim / (wpb * 8);
        float oscale = 1.0f / sqrtf((float)kdim);
        void *args[] = { &state, &q, &k, &v, &decay, &bt, &out,
                         &kdim, &nheads, &nkgroup, &wpb, &bph, &oscale,
                         &ntok, &qstride, &dstride, &ostride };
        return gpu_kernel_launch(OS->fn_gdn_r8, (unsigned)(nheads * bph), 1, 1,
                                 (unsigned)(wpb * 32), 1, 1, 0, args);
    }
    int wpb = 4, bph = kdim / wpb;
    float oscale = 1.0f / sqrtf((float)kdim);
    void *args[] = { &state, &q, &k, &v, &decay, &bt, &out,
                     &kdim, &nheads, &nkgroup, &wpb, &bph, &oscale,
                     &ntok, &qstride, &dstride, &ostride };
    return gpu_kernel_launch(OS->fn_gdn, (unsigned)(nheads * bph), 1, 1,
                             (unsigned)(wpb * 32), 1, 1, 0, args);
}
int gpu_ops_gdn_dev(unsigned long long state, unsigned long long q, unsigned long long k,
                    unsigned long long v, unsigned long long decay, unsigned long long bt,
                    int kdim, int nheads, int nkgroup, unsigned long long out) {
    return gpu_ops_gdn_dev_n(state, q, k, v, decay, bt, kdim, nheads, nkgroup,
                             out, 1, 0, 0, 0);
}

int gpu_ops_gated_rmsnorm_n(unsigned long long out, unsigned long long z,
                            unsigned long long w, int nheads, int hd, float eps,
                            int ntok, unsigned long long ostride,
                            unsigned long long zstride) {
    void *args[] = { &out, &z, &w, &hd, &eps, &ostride, &zstride };
    return gpu_kernel_launch(OS->fn_grms, (unsigned)nheads, (unsigned)ntok, 1, 32, 1, 1, 0, args);
}
int gpu_ops_gated_rmsnorm(unsigned long long out, unsigned long long z, unsigned long long w,
                          int nheads, int hd, float eps) {
    return gpu_ops_gated_rmsnorm_n(out, z, w, nheads, hd, eps, 1, 0, 0);
}

int gpu_ops_silu_mul(unsigned long long fg, unsigned long long fu, int n) {
    unsigned grid = (unsigned)((n + 255) / 256);
    void *args[] = { &fg, &fu, &n };
    return gpu_kernel_launch(OS->fn_smul, grid, 1, 1, 256, 1, 1, 0, args);
}

int gpu_ops_add(unsigned long long dst, unsigned long long a, unsigned long long b, int n) {
    unsigned grid = (unsigned)((n + 255) / 256);
    void *args[] = { &dst, &a, &b, &n };
    return gpu_kernel_launch(OS->fn_add, grid, 1, 1, 256, 1, 1, 0, args);
}

// Two-stage argmax for large vocabularies: ARGMAX_PARTS CTAs x 256 threads
// reduce strided slices to per-CTA partials, then one warp merges them.
// Every level preserves smallest-index tie breaking, so output is bit-exact.
int gpu_ops_argmax(unsigned long long x, unsigned long long val_out,
                   unsigned long long idx_out, int n) {
    if (n <= 4096 || !OS->argpart) {
        void *args[] = { &x, &val_out, &idx_out, &n };
        return gpu_kernel_launch(OS->fn_argmax, 1, 1, 1, 32, 1, 1, 0, args);
    }
    unsigned np = ARGMAX_PARTS;
    void *a1[] = { &x, &OS->argpart, &n };
    int rc = gpu_kernel_launch(OS->fn_apartmx, np, 1, 1, 256, 1, 1, 0, a1);
    if (rc) return rc;
    void *a2[] = { &OS->argpart, &val_out, &idx_out, &np };
    return gpu_kernel_launch(OS->fn_amrgmx, 1, 1, 1, 32, 1, 1, 0, a2);
}

int gpu_ops_attn_prep_mrope(unsigned long long q, unsigned long long k, unsigned long long v,
                            unsigned long long kc, unsigned long long vc,
                            unsigned long long qw, unsigned long long kw,
                            unsigned long long rope, unsigned long long pos_ptr,
                            unsigned long long mpos_ptr, int s0, int s1, int s2,
                            int hd, int nrot, int nhead, int nkv, float eps) {
    void *args[] = { &q, &k, &v, &kc, &vc, &qw, &kw, &rope,
                     &pos_ptr, &mpos_ptr, &s0, &s1, &s2,
                     &hd, &nrot, &nhead, &nkv, &eps };
    return gpu_kernel_launch(OS->fn_aprep, (unsigned)(nhead + nkv), 1, 1, 256, 1, 1, 0, args);
}

int gpu_ops_attn_prep(unsigned long long q, unsigned long long k, unsigned long long v,
                      unsigned long long kc, unsigned long long vc,
                      unsigned long long qw, unsigned long long kw,
                      unsigned long long rope, unsigned long long pos_ptr, int hd, int nrot,
                      int nhead, int nkv, float eps) {
    return gpu_ops_attn_prep_mrope(q, k, v, kc, vc, qw, kw, rope, pos_ptr, 0,
                                   0, 0, 0, hd, nrot, nhead, nkv, eps);
}

int gpu_ops_attn_decode(unsigned long long q, unsigned long long kc, unsigned long long vc,
                        unsigned long long out, unsigned long long scores,
                        unsigned long long pos_ptr, int hd, int nkv, int rep, int nhead,
                        int smax, float scale, int gate_type) {
    unsigned grid = (unsigned)((nhead + 7) / 8);
    unsigned gt = (unsigned)gate_type;
    void *args[] = { &q, &kc, &vc, &out, &scores, &pos_ptr, &hd, &nkv, &rep, &nhead, &smax, &scale, &gt };
    return gpu_kernel_launch(OS->fn_adec, grid, 1, 1, 256, 1, 1, 0, args);
}

int gpu_ops_attn_prep_q8_mrope(unsigned long long q, unsigned long long k, unsigned long long v,
                               unsigned long long kc, unsigned long long ks,
                               unsigned long long vc, unsigned long long vs,
                               unsigned long long qw, unsigned long long kw,
                               unsigned long long rope, unsigned long long pos_ptr,
                               unsigned long long mpos_ptr, int s0, int s1, int s2,
                               int hd, int nrot, int nhead, int nkv, int vtype,
                               int ktype, float eps) {
    void *args[] = { &q, &k, &v, &kc, &ks, &vc, &vs, &qw, &kw, &rope,
                     &pos_ptr, &mpos_ptr, &s0, &s1, &s2,
                     &hd, &nrot, &nhead, &nkv, &vtype, &ktype, &eps };
    return gpu_kernel_launch(OS->fn_aprep8, (unsigned)(nhead + nkv), 1, 1, 256, 1, 1, 0, args);
}

int gpu_ops_attn_prep_q8(unsigned long long q, unsigned long long k, unsigned long long v,
                         unsigned long long kc, unsigned long long ks,
                         unsigned long long vc, unsigned long long vs,
                         unsigned long long qw, unsigned long long kw,
                         unsigned long long rope, unsigned long long pos_ptr, int hd, int nrot,
                         int nhead, int nkv, int vtype, int ktype, float eps) {
    return gpu_ops_attn_prep_q8_mrope(q, k, v, kc, ks, vc, vs, qw, kw, rope, pos_ptr, 0,
                                      0, 0, 0, hd, nrot, nhead, nkv, vtype, ktype, eps);
}

int gpu_ops_attn_decode_split_q8(unsigned long long q, unsigned long long kc, unsigned long long ks,
                                 unsigned long long vc, unsigned long long vs,
                                 unsigned long long part, unsigned long long ml,
                                 unsigned long long out, unsigned long long pos_ptr,
                                 int hd, int nkv, int rep, int nhead, int smax, int vtype,
                                 int ktype, float scale, int chunk, int gate_type) {
    unsigned nch = (unsigned)((smax + chunk - 1) / chunk);
    unsigned groups = (unsigned)((nhead + 7) / 8);
    unsigned gt = (unsigned)gate_type;
    void *a1[] = { &q, &kc, &ks, &vc, &vs, &part, &ml, &pos_ptr,
                   &hd, &nkv, &rep, &nhead, &smax, &vtype, &ktype, &scale, &chunk, &gt };
    int rc = gpu_kernel_launch(OS->fn_apart8, nch, groups, 1, 256, 1, 1, 0, a1);
    if (rc) return rc;
    unsigned nc = nch;
    void *a2[] = { &part, &ml, &out, &hd, &nhead, &nc };
    return gpu_kernel_launch(OS->fn_amerge8, (unsigned)nhead, 1, 1, 256, 1, 1, 0, a2);
}

static int attn_prep_paged_launch(void *fn, unsigned long long q,
                                  unsigned long long k, unsigned long long v,
                                  unsigned long long kblocks,
                                  unsigned long long vblocks,
                                  unsigned long long ktable,
                                  unsigned long long vtable,
                                  unsigned long long qw, unsigned long long kw,
                                  unsigned long long rope,
                                  unsigned long long pos_ptr,
                                  unsigned long long mpos_ptr,
                                  int s0, int s1, int s2, int hd, int nrot,
                                  int nhead, int nkv, int bpb, int B,
                                  int max_blocks,
                                  unsigned long long kpage_stride,
                                  unsigned long long vpage_stride,
                                  unsigned long long row_stride,
                                  unsigned long long qstride,
                                  unsigned long long kstride,
                                  unsigned long long vstride, float eps) {
    if (!fn || hd <= 0 || hd > 256 || nhead <= 0 || nkv <= 0 || bpb <= 0 ||
        B <= 0 || max_blocks <= 0)
        return -1;
    void *args[] = { &q, &k, &v, &kblocks, &vblocks, &ktable, &vtable,
                     &qw, &kw, &rope, &pos_ptr, &mpos_ptr,
                     &s0, &s1, &s2, &hd, &nrot, &nhead, &nkv, &bpb, &B,
                     &max_blocks, &kpage_stride, &vpage_stride, &row_stride,
                     &qstride, &kstride, &vstride, &eps };
    return gpu_kernel_launch(fn, (unsigned)((nhead + nkv) * B), 1, 1, 256,
                             1, 1, 0, args);
}

int gpu_ops_attn_prep_paged_f32(unsigned long long q, unsigned long long k,
                                unsigned long long v,
                                unsigned long long kblocks,
                                unsigned long long vblocks,
                                unsigned long long ktable,
                                unsigned long long vtable,
                                unsigned long long qw, unsigned long long kw,
                                unsigned long long rope,
                                unsigned long long pos_ptr,
                                unsigned long long mpos_ptr,
                                int s0, int s1, int s2, int hd, int nrot,
                                int nhead, int nkv, int bpb, int B,
                                int max_blocks,
                                unsigned long long kpage_stride,
                                unsigned long long vpage_stride,
                                unsigned long long row_stride,
                                unsigned long long qstride,
                                unsigned long long kstride,
                                unsigned long long vstride, float eps) {
    return attn_prep_paged_launch(OS->fn_aprepp, q, k, v, kblocks, vblocks,
                                  ktable, vtable, qw, kw, rope, pos_ptr,
                                  mpos_ptr, s0, s1, s2, hd, nrot, nhead, nkv,
                                  bpb, B, max_blocks, kpage_stride,
                                  vpage_stride, row_stride, qstride, kstride,
                                  vstride, eps);
}

int gpu_ops_attn_prep_paged_q8(unsigned long long q, unsigned long long k,
                               unsigned long long v,
                               unsigned long long kblocks,
                               unsigned long long vblocks,
                               unsigned long long ktable,
                               unsigned long long vtable,
                               unsigned long long qw, unsigned long long kw,
                               unsigned long long rope,
                               unsigned long long pos_ptr,
                               unsigned long long mpos_ptr,
                               int s0, int s1, int s2, int hd, int nrot,
                               int nhead, int nkv, int bpb, int B,
                               int max_blocks,
                               unsigned long long kpage_stride,
                               unsigned long long vpage_stride,
                               unsigned long long row_stride,
                               unsigned long long qstride,
                               unsigned long long kstride,
                               unsigned long long vstride, float eps) {
    return attn_prep_paged_launch(OS->fn_aprepp8, q, k, v, kblocks, vblocks,
                                  ktable, vtable, qw, kw, rope, pos_ptr,
                                  mpos_ptr, s0, s1, s2, hd, nrot, nhead, nkv,
                                  bpb, B, max_blocks, kpage_stride,
                                  vpage_stride, row_stride, qstride, kstride,
                                  vstride, eps);
}

int gpu_ops_attn_decode_q8(unsigned long long q, unsigned long long kc, unsigned long long ks,
                           unsigned long long vc, unsigned long long vs, unsigned long long out,
                           unsigned long long scores, unsigned long long pos_ptr, int hd, int nkv,
                           int rep, int nhead, int smax, int vtype, int ktype, float scale,
                           int gate_type) {
    unsigned grid = (unsigned)((nhead + 7) / 8);
    unsigned pos0 = 0xffffffffu, zero = 0, gt = (unsigned)gate_type;
    void *args[] = { &q, &kc, &ks, &vc, &vs, &out, &scores, &pos_ptr,
                     &pos0, &zero, &zero, &zero,
                     &hd, &nkv, &rep, &nhead, &smax, &vtype, &ktype, &scale, &gt };
    return gpu_kernel_launch(OS->fn_adec8, grid, 1, 1, 256, 1, 1, 0, args);
}

// Batched variant for prompt prefill: one launch decodes ntok queries against
// their own causal prefixes. pos = pos0 + ctaid.y; q/out/scores are strided by
// token because the prefill buffers hold the whole chunk. The KV cache is
// already written by the caller, so no per-token launch or host round-trip.
int gpu_ops_attn_decode_q8_b(unsigned long long q, unsigned long long kc,
                             unsigned long long ks, unsigned long long vc,
                             unsigned long long vs, unsigned long long out,
                             unsigned long long scores, int pos0,
                             int hd, int nkv, int rep, int nhead, int smax,
                             int vtype, int ktype, float scale, int gate_type, int ntok,
                             unsigned long long qstride,
                             unsigned long long scstride,
                             unsigned long long ostride) {
    unsigned grid = (unsigned)((nhead + 7) / 8);
    unsigned p0 = (unsigned)pos0, qs = (unsigned)qstride;
    unsigned ss = (unsigned)scstride, os = (unsigned)ostride;
    unsigned gt = (unsigned)gate_type;
    unsigned long long dummy_pos = 0;   // unused: pos0 != -1 selects the batch path
    void *args[] = { &q, &kc, &ks, &vc, &vs, &out, &scores, &dummy_pos,
                     &p0, &qs, &ss, &os,
                     &hd, &nkv, &rep, &nhead, &smax, &vtype, &ktype, &scale, &gt };
    return gpu_kernel_launch(OS->fn_adec8, grid, (unsigned)ntok, 1, 256, 1, 1, 0, args);
}

// FlashAttention-style read-out for prefill: one block per two query tokens,
// with eight head warps per token sharing a K/V tile staged for both KV heads.
// Trades a little shared traffic for 8x fewer global KV reads than the row
// kernel. Fixed geometry (q8 KV, hd=256, 8 heads / 2 KV heads) is checked by
// the caller; keep QROWS/thread counts in sync with kernels/attn_tile.py.
#define ATTN_TILE_QROWS 2
#define ATTN_TILE_THREADS 512
int gpu_ops_attn_prefill_tile(unsigned long long q, unsigned long long kc,
                              unsigned long long ks, unsigned long long vc,
                              unsigned long long vs, unsigned long long out,
                              int pos0, int ntok, unsigned long long qstride,
                              unsigned long long ostride, float scale, int gate_type) {
    unsigned p0 = (unsigned)pos0, nt = (unsigned)ntok;
    unsigned qs = (unsigned)qstride, os = (unsigned)ostride;
    float sc = scale;
    unsigned gt = (unsigned)gate_type;
    void *args[] = { &q, &kc, &ks, &vc, &vs, &out, &p0, &nt, &qs, &os, &sc, &gt };
    unsigned gy = (nt + ATTN_TILE_QROWS - 1) / ATTN_TILE_QROWS;
    return gpu_kernel_launch(OS->fn_atile, 1, gy, 1, ATTN_TILE_THREADS, 1, 1, 0, args);
}

// ---------------------------------------------------------------- legacy -----
void *gpu_ops_state_alloc(size_t bytes) {
    unsigned long long p = 0;
    if (gpu_mem_alloc(bytes, &p)) return NULL;
    return (void *)(uintptr_t)p;
}
void gpu_ops_state_free(void *p) { gpu_mem_free((unsigned long long)(uintptr_t)p); }

int gpu_ops_gdn_host(void *state, const float *qkv, const float *decay,
                     const float *beta, int kdim, int nheads, int nkgroup, float *out) {
    // q/k have nkgroup heads, v/out/state have nheads value heads. The layout
    // is [q nkgroup*kdim][k nkgroup*kdim][v nheads*kdim] — not 3 equal blocks.
    const size_t nq = (size_t)kdim * nkgroup;
    const size_t nv = (size_t)kdim * nheads;
    const size_t nqkv = 2 * nq + nv;
    if (OS->cap_qkv < nqkv) {
        if (OS->d_qkv) gpu_mem_free(OS->d_qkv);
        if (gpu_mem_alloc(nqkv * 4, &OS->d_qkv)) { OS->cap_qkv = 0; return -1; }
        OS->cap_qkv = nqkv;
    }
    if (OS->cap_out < nv) {
        if (OS->d_out) gpu_mem_free(OS->d_out);
        if (gpu_mem_alloc(nv * 4, &OS->d_out)) { OS->cap_out = 0; return -1; }
        OS->cap_out = nv;
    }
    if (OS->cap_heads < (size_t)nheads) {
        if (OS->d_decay) gpu_mem_free(OS->d_decay);
        if (OS->d_beta) gpu_mem_free(OS->d_beta);
        if (gpu_mem_alloc((size_t)nheads * 4, &OS->d_decay)) { OS->cap_heads = 0; return -1; }
        if (gpu_mem_alloc((size_t)nheads * 4, &OS->d_beta)) { OS->cap_heads = 0; return -1; }
        OS->cap_heads = (size_t)nheads;
    }
    if (gpu_mem_h2d(OS->d_qkv, qkv, nqkv * 4)) return -1;
    if (gpu_mem_h2d(OS->d_decay, decay, (size_t)nheads * 4)) return -1;
    if (gpu_mem_h2d(OS->d_beta, beta, (size_t)nheads * 4)) return -1;
    if (gpu_ops_l2norm(OS->d_qkv, kdim, nkgroup, 1e-6f)) return -1;
    if (gpu_ops_l2norm(OS->d_qkv + nq * 4, kdim, nkgroup, 1e-6f)) return -1;
    if (gpu_ops_gdn_dev((unsigned long long)(uintptr_t)state, OS->d_qkv, OS->d_qkv + nq * 4,
                        OS->d_qkv + 2 * nq * 4, OS->d_decay, OS->d_beta, kdim, nheads, nkgroup, OS->d_out)) return -1;
    if (gpu_mem_d2h(out, OS->d_out, nv * 4)) return -1;
    return 0;
}

int gpu_ops_attn_paged_f32(unsigned long long q, unsigned long long kblocks,
                           unsigned long long vblocks, unsigned long long ktable,
                           unsigned long long vtable, unsigned long long out,
                           unsigned long long scores, unsigned long long qpos,
                           int B, int max_blocks, int max_t, int hd, int nkv,
                           int rep, int nhead, int bpb,
                           unsigned long long kpage_stride,
                           unsigned long long vpage_stride,
                           unsigned long long row_stride,
                           unsigned long long out_stride, float scale,
                           int gate_type) {
    if (!OS->fn_apaged || B <= 0 || nhead <= 0 || hd <= 0 || rep <= 0 ||
        nkv <= 0 || nhead != nkv * rep || bpb <= 0 || max_blocks <= 0 ||
        hd > 256)
        return -1;
    if (!out_stride) out_stride = (unsigned long long)nhead * (unsigned long long)hd * 4;
    unsigned grid = (unsigned)(B * nhead);
    void *args[] = { &q, &kblocks, &vblocks, &ktable, &vtable, &out, &scores,
                     &qpos, &kpage_stride, &vpage_stride, &row_stride,
                     &out_stride, &B, &max_blocks, &max_t, &hd, &nkv, &rep,
                     &nhead, &bpb, &gate_type, &scale };
    return gpu_kernel_launch(OS->fn_apaged, grid, 1, 1, 32, 1, 1, 0, args);
}

int gpu_ops_attn_paged_q8(unsigned long long q, unsigned long long kblocks,
                          unsigned long long vblocks, unsigned long long ktable,
                          unsigned long long vtable, unsigned long long out,
                          unsigned long long scores, unsigned long long qpos,
                          int B, int max_blocks, int max_t, int hd, int nkv,
                          int rep, int nhead, int bpb,
                          unsigned long long kpage_stride,
                          unsigned long long vpage_stride,
                          unsigned long long row_stride,
                          unsigned long long out_stride, float scale,
                          int gate_type) {
    if (!OS->fn_apaged8 || B <= 0 || nhead <= 0 || hd <= 0 || rep <= 0 ||
        nkv <= 0 || nhead != nkv * rep || bpb <= 0 || max_blocks <= 0 ||
        hd > 256 || (size_t)nkv * (4 + (size_t)hd) > row_stride)
        return -1;
    if (!out_stride) out_stride = (unsigned long long)nhead * (unsigned long long)hd * 4;
    unsigned grid = (unsigned)(B * nhead);
    void *args[] = { &q, &kblocks, &vblocks, &ktable, &vtable, &out, &scores,
                     &qpos, &kpage_stride, &vpage_stride, &row_stride,
                     &out_stride, &B, &max_blocks, &max_t, &hd, &nkv, &rep,
                     &nhead, &bpb, &gate_type, &scale };
    return gpu_kernel_launch(OS->fn_apaged8, grid, 1, 1, 32, 1, 1, 0, args);
}
