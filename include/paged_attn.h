// paged_attn.h — reference paged attention over KvPool page tables.
//
// One query row per sequence (the decode shape): `q` holds B queries, each
// with n_head heads of head_dim floats. Keys and values live in shared
// reference-counted pages; every sequence has its own page table, and the
// kernel reads exactly the rows [0, qpos] of that sequence's table. This is
// the CPU reference for the GPU paged-attention kernel and the multi-sequence
// batched decode path; it is intentionally simple and exact (double
// accumulation) so tests can compare against a dense loop.
#ifndef KEPLER_PAGED_ATTN_H
#define KEPLER_PAGED_ATTN_H

#include <stddef.h>
#include "kv_pool.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n_head;      // query heads (multiple of n_kv_head)
    int n_kv_head;   // KV heads (GQA when smaller than n_head)
    int head_dim;
} PagedAttnSpec;

// q:   [B][n_head][head_dim]
// out: [B][n_head][head_dim]
// kpool/vpool pages each hold `tokens_per_block` rows of
// `n_kv_head * head_dim` floats (row-major per token).
// kseq/vseq: B page tables with matching geometry; qpos[b] is the position of
// the query token (keys 0..qpos[b] are attended, including the query's own
// key). Returns 0 on success, -1 on invalid geometry or a short page table.
int paged_attention_cpu(const PagedAttnSpec *spec, int B,
                        const float *q,
                        const KvPool *kpool, const KvPool *vpool,
                        const KvSeq *const *kseq, const KvSeq *const *vseq,
                        const int *qpos, float *out);

// Paged q8 KV pages: one token row is `n_kv_head` f32 scales (one per KV
// head) followed by `n_kv_head * head_dim` signed int8 values, padded to a
// 4-byte row size. A value is dequantized as int8 * scale; this matches the
// q8 KV cache format of the model (one scale per token and KV head).
size_t paged_q8_row_bytes(const PagedAttnSpec *spec);
// Quantize one token row `src` ([n_kv_head][head_dim] floats) into the packed
// q8 layout above. Scale = absmax/127 (1 when the row is zero).
void paged_q8_pack_row(const PagedAttnSpec *spec, unsigned char *dst,
                       const float *src);

// Same as paged_attention_cpu(), but K/V pools use the packed q8 row layout
// (paged_q8_row_bytes). Returns 0 on success, -1 on invalid geometry, a short
// page table or a row size mismatch.
int paged_attention_q8_cpu(const PagedAttnSpec *spec, int B,
                           const float *q,
                           const KvPool *kpool, const KvPool *vpool,
                           const KvSeq *const *kseq, const KvSeq *const *vseq,
                           const int *qpos, float *out);

#ifdef __cplusplus
}
#endif

#endif
