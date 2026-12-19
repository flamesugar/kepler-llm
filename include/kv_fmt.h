// kv_fmt.h — one description of the KV cache storage formats.
//
// The planner, the GPU allocator, the snapshot code and runtime accounting all
// need the same row size, scale size and fallback rules. Keeping them here
// stops those three copies from drifting when a format is added.
#ifndef KEPLER_KV_FMT_H
#define KEPLER_KV_FMT_H

#include <stddef.h>
#include <string.h>

// Storage codes shared by KLLM_KV_K / kv_type and the GPU kernels.
enum {
    KV_F16 = 0,   // f16 K and V
    KV_Q8  = 1,   // int8, one f32 per (token, kv head) per cache
    KV_Q4  = 2,   // packed 4-bit V, one f32 per 32 values
    KV_Q6  = 3    // packed 6-bit, one f32 per 32 values (K and V independent)
};

// Config string -> storage code (unknown values fall back to q8).
static inline int kv_code(const char *s) {
    if (!strcmp(s, "f16")) return KV_F16;
    if (!strcmp(s, "q4_0")) return KV_Q4;
    if (!strcmp(s, "q6_0")) return KV_Q6;
    return KV_Q8;
}

// Packed formats index one warp per 32-value block; the kernels are only
// built for head_dim=256, so anything else falls back to q8 at runtime.
static inline int kv_block_supported(size_t head_dim) {
    return head_dim == 256;
}

// Bytes for one (token, kv head) row of one cache.
static inline size_t kv_row_bytes(int kind, size_t head_dim) {
    switch (kind) {
        case KV_F16: return head_dim * 2;
        case KV_Q4:  return (head_dim + 1) / 2;
        case KV_Q6:  return head_dim * 3 / 4;
        default:     return head_dim;          // q8
    }
}

// Scale bytes for one (token, kv head) row of one cache.
static inline size_t kv_scale_bytes(int kind, size_t head_dim) {
    switch (kind) {
        case KV_F16: return 0;
        case KV_Q4:
        case KV_Q6:  return 4 * (head_dim / 32);
        default:     return 4;                 // q8, one per (token, head)
    }
}

// Apply the pairing and hardware fallbacks the GPU path uses. The inputs are
// storage codes; the outputs are the codes actually allocated.
static inline void kv_normalize(int *kk, int *vv, size_t head_dim) {
    int k = *kk, v = *vv;
    if (k != KV_F16 && k != KV_Q6) k = KV_Q8;      // K is f16, q8 or q6
    if (v < KV_F16 || v > KV_Q6) v = KV_Q8;
    if (k == KV_F16) v = KV_F16;                   // f16 K only pairs with f16 V
    else if (v == KV_F16) v = KV_Q8;
    // K and V are stored independently: q6 K does not force q6 V, and V may
    // stay q8/q4 next to a q6 K cache. The packed kernels only support
    // head_dim 256, so each side falls back on its own.
    if (!kv_block_supported(head_dim)) {
        if (k == KV_Q6) k = KV_Q8;
        if (v == KV_Q4 || v == KV_Q6) v = KV_Q8;
    }
    *kk = k; *vv = v;
}

#endif
