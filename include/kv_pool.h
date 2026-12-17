// kv_pool.h — paged KV cache allocator and per-sequence page tables.
//
// A layer's KV cache is stored as fixed-size pages of `tokens_per_block`
// tokens (the GCPU page size is 64; any positive value works here). A
// sequence owns a table of page ids; pages are reference counted so a forked
// sequence (or a cached prefix) can share the full pages of its parent while
// keeping its partial tail private. This module is backend independent
// bookkeeping: it owns a CPU backing store for tests and for a future CPU
// paged-attention kernel; a CUDA implementation will hand out device pages
// with the same page-table interface.
#ifndef KEPLER_KV_POOL_H
#define KEPLER_KV_POOL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KvPool KvPool;

// Page = tokens_per_block * row_bytes bytes. n_blocks pages are allocated up
// front (contiguous CPU backing store). Returns NULL on invalid arguments.
KvPool *kv_pool_new(int tokens_per_block, int n_blocks, size_t row_bytes);
void    kv_pool_free(KvPool *p);

int       kv_pool_tokens_per_block(const KvPool *p);
size_t    kv_pool_row_bytes(const KvPool *p);
size_t    kv_pool_block_bytes(const KvPool *p);
int       kv_pool_n_blocks(const KvPool *p);
int       kv_pool_free_blocks(const KvPool *p);
long long kv_pool_total_bytes(const KvPool *p);

// Allocate a free page (refcount 1) or return -1 when the pool is full.
int kv_pool_alloc(KvPool *p);
// Add a reference to a live page; returns the new refcount or -1.
int kv_pool_ref(KvPool *p, int id);
// Drop a reference; returns the new refcount (0 means the page is free) or -1.
int kv_pool_unref(KvPool *p, int id);
int kv_pool_refs(const KvPool *p, int id);
// Page backing memory (`tokens_per_block * row_bytes` bytes), or NULL.
void *kv_pool_block_data(KvPool *p, int id);

typedef struct KvSeq KvSeq;

// A sequence page table: page ids in logical order, plus its token length.
KvSeq *kv_seq_new(KvPool *p);
void   kv_seq_free(KvSeq *s);
int    kv_seq_len(const KvSeq *s);
int    kv_seq_capacity(const KvSeq *s);
int    kv_seq_n_blocks(const KvSeq *s);
const int *kv_seq_blocks(const KvSeq *s);

// Ensure the table can hold `n_tokens`; appends fresh pages as needed.
int kv_seq_reserve(KvSeq *s, int n_tokens);
// Advance the logical length to `n_tokens`, allocating pages as needed.
int kv_seq_set_len(KvSeq *s, int n_tokens);
// Clone the page table. Every full page of `src` is shared (refcounted); a
// partial tail page is copied, because both sequences will write to it at
// different positions. The clone starts with the same token length.
KvSeq *kv_seq_fork(const KvSeq *src);
// Shrink or grow to `n_tokens`: pages past the new end are released; growing
// allocates fresh zeroed pages and extends the logical length.
int kv_seq_truncate(KvSeq *s, int n_tokens);
// Append one fresh page to the table, extending capacity (not length).
int kv_seq_append_block(KvSeq *s);

#ifdef __cplusplus
}
#endif

#endif
