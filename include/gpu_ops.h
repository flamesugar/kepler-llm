// gpu_ops.h — device-resident helper kernels (elementwise, norms, GDN).
// All pointers are CUdeviceptr values (unsigned long long).
#ifndef KLLM_GPU_OPS_H
#define KLLM_GPU_OPS_H

#include <stddef.h>

int  gpu_ops_init(void);

// persistent buffers
int  gpu_ops_alloc(size_t bytes, unsigned long long *out);
void gpu_ops_free(unsigned long long p);

// device-resident kernels (no host transfers, no implicit sync)
int gpu_ops_rmsnorm(unsigned long long x, unsigned long long w, unsigned long long out,
                    int n, float eps);
int gpu_ops_rmsnorm_n(unsigned long long x, unsigned long long w, unsigned long long out,
                      int n, float eps, int ntok);
// x += a, then out = rmsnorm(x) * w in one launch (bit-identical to add + rmsnorm)
int gpu_ops_add_rmsnorm(unsigned long long x, unsigned long long a, unsigned long long w,
                        unsigned long long out, int n, float eps);
int gpu_ops_conv_silu(unsigned long long out, unsigned long long xin,
                      unsigned long long w, unsigned long long hist, int cd);
int gpu_ops_gdn_prep(unsigned long long wa, unsigned long long wb, unsigned long long x,
                     unsigned long long dt, unsigned long long sa,
                     unsigned long long decay, unsigned long long bt, int m, int k);
// Decode only: conv_silu + gdn_prep in one launch (bit-identical to the two).
int gpu_ops_conv_prep_dec(unsigned long long out, unsigned long long xin,
                          unsigned long long w, unsigned long long hist, int cd,
                          unsigned long long wa, unsigned long long wb, unsigned long long x,
                          unsigned long long dt, unsigned long long sa, unsigned long long decay,
                          unsigned long long bt, int m, int k);
int gpu_ops_l2norm(unsigned long long x, int kdim, int nheads, float eps);
int gpu_ops_gdn_dev(unsigned long long state, unsigned long long q, unsigned long long k,
                    unsigned long long v, unsigned long long decay, unsigned long long bt,
                    int kdim, int nheads, int nkgroup, unsigned long long out);
int gpu_ops_gated_rmsnorm(unsigned long long out, unsigned long long z, unsigned long long w,
                          int nheads, int hd, float eps);
// Batched (prefill) variants: one launch covers ntok tokens, token t's buffers
// start at base + t*stride bytes. State stays sequential and in order inside
// the kernel for conv/GDN.
int gpu_ops_conv_silu_n(unsigned long long out, unsigned long long xin,
                        unsigned long long w, unsigned long long hist, int cd,
                        int ntok, unsigned long long xstride,
                        unsigned long long ostride);
int gpu_ops_gdn_prep_n(unsigned long long wa, unsigned long long wb, unsigned long long x,
                       unsigned long long dt, unsigned long long sa,
                       unsigned long long decay, unsigned long long bt, int m, int k,
                       int ntok, unsigned long long xstride,
                       unsigned long long dstride);
int gpu_ops_gdn_prep_b(unsigned long long wa, unsigned long long wb, unsigned long long x,
                       unsigned long long dt, unsigned long long sa,
                       unsigned long long decay, unsigned long long bt, int m, int k,
                       int ntok, unsigned long long xstride,
                       unsigned long long dstride);
int gpu_ops_l2norm_n(unsigned long long x, int kdim, int nheads, float eps,
                     int ntok, unsigned long long stride);
int gpu_ops_gdn_dev_n(unsigned long long state, unsigned long long q, unsigned long long k,
                      unsigned long long v, unsigned long long decay, unsigned long long bt,
                      int kdim, int nheads, int nkgroup, unsigned long long out,
                      int ntok, unsigned long long qstride,
                      unsigned long long dstride, unsigned long long ostride);
int gpu_ops_gated_rmsnorm_n(unsigned long long out, unsigned long long z,
                            unsigned long long w, int nheads, int hd, float eps,
                            int ntok, unsigned long long ostride,
                            unsigned long long zstride);
int gpu_ops_silu_mul(unsigned long long fg, unsigned long long fu, int n);
int gpu_ops_add(unsigned long long dst, unsigned long long a, unsigned long long b, int n);

// argmax over `n` f32 values; writes max value and its (lowest) index.
int gpu_ops_argmax(unsigned long long x, unsigned long long val_out,
                   unsigned long long idx_out, int n);

// full attention, device-resident (q/k/v already projected on the device)
int gpu_ops_attn_prep(unsigned long long q, unsigned long long k, unsigned long long v,
                      unsigned long long kc, unsigned long long vc,
                      unsigned long long qw, unsigned long long kw,
                      unsigned long long rope, unsigned long long pos_ptr, int hd, int nrot,
                      int nhead, int nkv, float eps);
// Interleaved mrope variant: when mpos_ptr is non-zero it points to the three
// (t, h, w) positions; the per-pair sector follow rope_sections. pos_ptr is
// still the scalar KV-cache slot and the fallback when mpos_ptr is null.
int gpu_ops_attn_prep_mrope(unsigned long long q, unsigned long long k, unsigned long long v,
                            unsigned long long kc, unsigned long long vc,
                            unsigned long long qw, unsigned long long kw,
                            unsigned long long rope, unsigned long long pos_ptr,
                            unsigned long long mpos_ptr, int s0, int s1, int s2,
                            int hd, int nrot, int nhead, int nkv, float eps);
int gpu_ops_attn_decode(unsigned long long q, unsigned long long kc, unsigned long long vc,
                        unsigned long long out, unsigned long long scores,
                        unsigned long long pos_ptr, int hd, int nkv, int rep, int nhead,
                        int smax, float scale, int gate_type);
// Quantised K/V cache (Kepler has no dp4a; bytes are unpacked with shifts).
// K is int8 or q6; V is int8, q4 or q6, chosen independently.
int gpu_ops_attn_prep_q8(unsigned long long q, unsigned long long k, unsigned long long v,
                         unsigned long long kc, unsigned long long ks,
                         unsigned long long vc, unsigned long long vs,
                         unsigned long long qw, unsigned long long kw,
                         unsigned long long rope, unsigned long long pos_ptr, int hd, int nrot,
                         int nhead, int nkv, int vtype, int ktype, float eps);
int gpu_ops_attn_prep_q8_mrope(unsigned long long q, unsigned long long k, unsigned long long v,
                               unsigned long long kc, unsigned long long ks,
                               unsigned long long vc, unsigned long long vs,
                               unsigned long long qw, unsigned long long kw,
                               unsigned long long rope, unsigned long long pos_ptr,
                               unsigned long long mpos_ptr, int s0, int s1, int s2,
                               int hd, int nrot, int nhead, int nkv, int vtype,
                               int ktype, float eps);
// Paged KV prep: normalise+RoPE Q in place and write K/V into the page row
// resolved through the device page table. f32 rows are [nkv][hd] floats; q8
// rows are packed (scales then int8, see paged_attn.h).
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
                                unsigned long long vstride, float eps);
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
                               unsigned long long vstride, float eps);
int gpu_ops_attn_decode_q8(unsigned long long q, unsigned long long kc, unsigned long long ks,
                           unsigned long long vc, unsigned long long vs, unsigned long long out,
                           unsigned long long scores, unsigned long long pos_ptr, int hd, int nkv,
                           int rep, int nhead, int smax, int vtype, int ktype, float scale,
                           int gate_type);
// Batched q8 decode for prefill: grid.y is the query row, pos = pos0 + row, and
// q/out/scores are strided per token. One launch reads out a whole chunk.
int gpu_ops_attn_decode_q8_b(unsigned long long q, unsigned long long kc,
                             unsigned long long ks, unsigned long long vc,
                             unsigned long long vs, unsigned long long out,
                             unsigned long long scores, int pos0,
                             int hd, int nkv, int rep, int nhead, int smax,
                             int vtype, int ktype, float scale, int gate_type, int ntok,
                             unsigned long long qstride,
                             unsigned long long scstride,
                             unsigned long long ostride);
// Tiled prefill read-out for the q8 cache (hd=256, 8 heads / 2 KV heads):
// one block per two query tokens, K/V tile staged once in shared for all warps.
int gpu_ops_attn_prefill_tile(unsigned long long q, unsigned long long kc,
                              unsigned long long ks, unsigned long long vc,
                              unsigned long long vs, unsigned long long out,
                              int pos0, int ntok, unsigned long long qstride,
                              unsigned long long ostride, float scale, int gate_type);
// Split-K decode: nchunks blocks per head group write partial softmaxes, then a
// merge kernel combines them. Turns the old single-block serial scan of the KV
// cache into a bandwidth-bound pass.
int gpu_ops_attn_decode_split_q8(unsigned long long q, unsigned long long kc, unsigned long long ks,
                                 unsigned long long vc, unsigned long long vs,
                                 unsigned long long part, unsigned long long ml,
                                 unsigned long long out, unsigned long long pos_ptr,
                                 int hd, int nkv, int rep, int nhead, int smax, int vtype,
                                 int ktype, float scale, int chunk, int gate_type);

// Paged f32 attention: one warp per (sequence, query head), K/V pages found
// through per-sequence u32 page tables. q is [B][nhead][2*hd] with the gate
// half right after the query half; scores scratch is [B][nhead][max_t].
// kblocks/vblocks are page arrays with strides kpage_stride/vpage_stride and
// row_stride between tokens inside a page.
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
                           int gate_type);

// Paged q8 attention: same arguments as paged_f32, but every token row in a
// page is packed q8: nkv f32 scales followed by nkv*hd signed int8 values
// (row_stride >= nkv*(4+hd); see paged_q8_row_bytes in paged_attn.h).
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
                          int gate_type);

// legacy host-facing GDN (used by the CPU-validation path)
int  gpu_ops_gdn_host(void *state, const float *qkv, const float *decay,
                      const float *beta, int kdim, int nheads, int nkgroup, float *out);
void *gpu_ops_state_alloc(size_t bytes);
void  gpu_ops_state_free(void *p);

#endif
