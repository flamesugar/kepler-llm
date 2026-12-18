// kv_pool.h — paged KV cache allocator and per-sequence page tables.
//
// A layer's KV cache is stored as fixed-size pages of `tokens_per_block`
// tokens (the GCPU page size is 64; any positive value works here). A
// sequence owns a table of page ids; pages are reference counted so a forked
// sequence (or a cached prefix) can share the full pages of its parent while
// keeping its partial tail private. The same bookkeeping/table interface backs
// two page stores: a CPU heap arena for tests and a device arena for
// gpu_ops_attn_paged_* (kv_pool_new_gpu). A page id maps to a fixed offset in
// that arena, which is exactly what the paged-attention kernels read through
// kblocks + id * kpage_stride.
#ifndef KEPLER_KV_POOL_H
#define KEPLER_KV_POOL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KvPool KvPool;

// Page = tokens_per_block * row_bytes bytes. n_blocks pages are allocated up
// front in one contiguous arena (CPU heap here, or device memory with
// kv_pool_new_gpu). Returns NULL on invalid arguments or allocation failure;
// for a GPU pool the driver error is available through gpu_last_error().
KvPool *kv_pool_new(int tokens_per_block, int n_blocks, size_t row_bytes);
// Device-backed pool: the same pages/refcounts/tables, stored in a single
// device allocation. Requires an active GPU context (gpu_init()). Fresh pages
// are not zeroed on the device; callers write rows [0, len) before attending.
KvPool *kv_pool_new_gpu(int tokens_per_block, int n_blocks, size_t row_bytes);
void    kv_pool_free(KvPool *p);

int       kv_pool_is_gpu(const KvPool *p);
// Device arena base (0 for CPU pools). Page `id` starts at
// base + id * kv_pool_block_bytes(); this is the kblocks/vblocks pointer and
// kpage_stride for gpu_ops_attn_paged_*.
unsigned long long kv_pool_device_base(const KvPool *p);
// Device address of a live page, or 0 for a CPU pool/free id.
unsigned long long kv_pool_block_device(const KvPool *p, int id);
// Copy one live page's bytes from host memory into its device page (GPU pool
// only); returns 0 on success.
int kv_pool_upload_block(KvPool *p, int id, const void *src);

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

// Write the active page ids into a device table row: `dev_dst` points at
// u32[max_blocks] for this sequence (the ktable/vtable layout of
// gpu_ops_attn_paged_*). Only the n_blocks live entries are copied; entries
// past the current length are never read by the kernels.
int kv_seq_upload_table(const KvSeq *s, unsigned long long dev_dst, int max_blocks);

#ifdef __cplusplus
}
#endif

#endif
