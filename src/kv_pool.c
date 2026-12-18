// kv_pool.c — reference-counted pages and sequence page tables.
#include "kv_pool.h"
#include "gpu.h"

#include <stdlib.h>
#include <string.h>

struct KvPool {
    int      tokens_per_block;
    int      n_blocks;
    int      free_blocks;
    size_t   row_bytes, block_bytes;
    int     *refs;          // 0 = free
    unsigned char *data;    // CPU arena: n_blocks * block_bytes
    unsigned long long dev_base; // GPU arena: one contiguous device range
    int      gpu;
    // Next-fit cursor keeps allocations O(1) amortized after frees.
    int      cursor;
};

static int valid_id(const KvPool *p, int id) {
    return p && id >= 0 && id < p->n_blocks && p->refs[id] > 0;
}

static KvPool *pool_alloc(int tokens_per_block, int n_blocks, size_t row_bytes,
                          int gpu) {
    if (tokens_per_block <= 0 || n_blocks <= 0 || row_bytes == 0) return NULL;
    if ((size_t)tokens_per_block > (size_t)-1 / row_bytes) return NULL;
    size_t block_bytes = (size_t)tokens_per_block * row_bytes;
    if ((size_t)n_blocks > (size_t)-1 / block_bytes) return NULL;
    KvPool *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->tokens_per_block = tokens_per_block;
    p->n_blocks = n_blocks;
    p->row_bytes = row_bytes;
    p->block_bytes = block_bytes;
    p->free_blocks = n_blocks;
    p->gpu = gpu;
    p->refs = calloc((size_t)n_blocks, sizeof *p->refs);
    if (!p->refs) { free(p); return NULL; }
    if (gpu) {
        if (gpu_mem_alloc((size_t)n_blocks * block_bytes, &p->dev_base)) {
            free(p->refs);
            free(p);
            return NULL;
        }
    } else {
        p->data = calloc((size_t)n_blocks, block_bytes);
        if (!p->data) {
            free(p->refs);
            free(p);
            return NULL;
        }
    }
    return p;
}

KvPool *kv_pool_new(int tokens_per_block, int n_blocks, size_t row_bytes) {
    return pool_alloc(tokens_per_block, n_blocks, row_bytes, 0);
}

KvPool *kv_pool_new_gpu(int tokens_per_block, int n_blocks, size_t row_bytes) {
    return pool_alloc(tokens_per_block, n_blocks, row_bytes, 1);
}

void kv_pool_free(KvPool *p) {
    if (!p) return;
    free(p->refs);
    if (p->gpu) gpu_mem_free(p->dev_base);
    else free(p->data);
    free(p);
}

int    kv_pool_tokens_per_block(const KvPool *p) { return p ? p->tokens_per_block : 0; }
size_t kv_pool_row_bytes(const KvPool *p) { return p ? p->row_bytes : 0; }
size_t kv_pool_block_bytes(const KvPool *p) { return p ? p->block_bytes : 0; }
int    kv_pool_n_blocks(const KvPool *p) { return p ? p->n_blocks : 0; }
int    kv_pool_free_blocks(const KvPool *p) { return p ? p->free_blocks : 0; }
long long kv_pool_total_bytes(const KvPool *p) {
    return p ? (long long)p->block_bytes * p->n_blocks : 0;
}

int kv_pool_is_gpu(const KvPool *p) { return p ? p->gpu : 0; }
unsigned long long kv_pool_device_base(const KvPool *p) {
    return p && p->gpu ? p->dev_base : 0;
}
unsigned long long kv_pool_block_device(const KvPool *p, int id) {
    if (!valid_id(p, id) || !p->gpu) return 0;
    return p->dev_base + (unsigned long long)id * p->block_bytes;
}

int kv_pool_upload_block(KvPool *p, int id, const void *src) {
    if (!valid_id(p, id) || !p->gpu || !src) return -1;
    return gpu_mem_h2d(kv_pool_block_device(p, id), src, p->block_bytes);
}

// Copy a page inside its pool: host memcpy for CPU pools, device-to-device
// copy for GPU pools. Used by fork and copy-on-write truncation.
static int block_copy(KvPool *p, int dst, int src) {
    if (!p || !valid_id(p, dst) || !valid_id(p, src)) return -1;
    if (p->gpu)
        return gpu_mem_copy(kv_pool_block_device(p, dst),
                            kv_pool_block_device(p, src), p->block_bytes);
    memcpy(p->data + (size_t)dst * p->block_bytes,
           p->data + (size_t)src * p->block_bytes, p->block_bytes);
    return 0;
}

int kv_pool_alloc(KvPool *p) {
    if (!p || p->free_blocks == 0) return -1;
    for (int i = 0; i < p->n_blocks; i++) {
        int id = (p->cursor + i) % p->n_blocks;
        if (p->refs[id] == 0) {
            p->refs[id] = 1;
            p->free_blocks--;
            p->cursor = (id + 1) % p->n_blocks;
            if (!p->gpu)
                memset(p->data + (size_t)id * p->block_bytes, 0, p->block_bytes);
            return id;
        }
    }
    return -1; // unreachable while free_blocks is accurate
}

int kv_pool_ref(KvPool *p, int id) {
    if (!valid_id(p, id)) return -1;
    if (p->refs[id] == 0x7fffffff) return -1;
    return ++p->refs[id];
}

int kv_pool_unref(KvPool *p, int id) {
    if (!valid_id(p, id)) return -1;
    int r = --p->refs[id];
    if (r == 0) p->free_blocks++;
    return r;
}

int kv_pool_refs(const KvPool *p, int id) {
    return valid_id(p, id) ? p->refs[id] : 0;
}

void *kv_pool_block_data(KvPool *p, int id) {
    if (!valid_id(p, id) || p->gpu) return NULL;
    return p->data + (size_t)id * p->block_bytes;
}

struct KvSeq {
    KvPool *pool;
    int    *blocks;
    int     n_blocks, cap_blocks;
    int     len;            // logical token length
};

KvSeq *kv_seq_new(KvPool *p) {
    if (!p) return NULL;
    KvSeq *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->pool = p;
    return s;
}

void kv_seq_free(KvSeq *s) {
    if (!s) return;
    for (int i = 0; i < s->n_blocks; i++) kv_pool_unref(s->pool, s->blocks[i]);
    free(s->blocks);
    free(s);
}

int kv_seq_len(const KvSeq *s) { return s ? s->len : 0; }
int kv_seq_n_blocks(const KvSeq *s) { return s ? s->n_blocks : 0; }
const int *kv_seq_blocks(const KvSeq *s) { return s ? s->blocks : NULL; }
int kv_seq_capacity(const KvSeq *s) {
    return s ? s->n_blocks * kv_pool_tokens_per_block(s->pool) : 0;
}

static int table_push(KvSeq *s, int id) {
    if (s->n_blocks == s->cap_blocks) {
        int ncap = s->cap_blocks ? s->cap_blocks * 2 : 8;
        int *nb = realloc(s->blocks, (size_t)ncap * sizeof *nb);
        if (!nb) return -1;
        s->blocks = nb;
        s->cap_blocks = ncap;
    }
    s->blocks[s->n_blocks++] = id;
    return 0;
}

static int table_pop(KvSeq *s) {
    if (s->n_blocks == 0) return -1;
    int id = s->blocks[--s->n_blocks];
    kv_pool_unref(s->pool, id);
    return 0;
}

int kv_seq_append_block(KvSeq *s) {
    if (!s) return -1;
    int id = kv_pool_alloc(s->pool);
    if (id < 0) return -1;
    if (table_push(s, id)) {
        kv_pool_unref(s->pool, id);
        return -1;
    }
    return 0;
}

int kv_seq_reserve(KvSeq *s, int n_tokens) {
    if (!s || n_tokens < 0) return -1;
    int bpb = kv_pool_tokens_per_block(s->pool);
    int need = n_tokens == 0 ? 0 : (n_tokens + bpb - 1) / bpb;
    while (s->n_blocks < need)
        if (kv_seq_append_block(s)) return -1;
    return 0;
}

int kv_seq_set_len(KvSeq *s, int n_tokens) {
    if (!s || n_tokens < 0) return -1;
    if (n_tokens < s->len) return kv_seq_truncate(s, n_tokens);
    if (kv_seq_reserve(s, n_tokens)) return -1;
    s->len = n_tokens;
    return 0;
}

int kv_seq_truncate(KvSeq *s, int n_tokens) {
    if (!s || n_tokens < 0) return -1;
    if (n_tokens >= s->len) {
        if (kv_seq_reserve(s, n_tokens)) return -1;
        s->len = n_tokens;
        return 0;
    }
    int bpb = kv_pool_tokens_per_block(s->pool);
    int need = n_tokens == 0 ? 0 : (n_tokens + bpb - 1) / bpb;
    int orig_n = s->n_blocks;
    if (need > orig_n) return -1; // cannot happen for a grow-only table

    // If the new end falls inside a page that is still shared, the tail must
    // become private before this sequence writes past `n_tokens`: otherwise
    // the next append would overwrite the parent's tokens in the same page.
    int cow_idx = (need > 0 && n_tokens % bpb != 0) ? need - 1 : -1;
    int cow_needed = cow_idx >= 0 &&
                     kv_pool_refs(s->pool, s->blocks[cow_idx]) > 1;
    int cow_id = -1;
    int popped = 0;
    if (cow_needed) {
        if (kv_pool_free_blocks(s->pool) > 0) {
            cow_id = kv_pool_alloc(s->pool);
        } else {
            // Reclaim pages that are being dropped anyway until one really
            // frees a block (pages shared with another sequence do not).
            while (s->n_blocks > need && kv_pool_free_blocks(s->pool) == 0) {
                if (table_pop(s)) return -1;
                popped++;
            }
            if (kv_pool_free_blocks(s->pool) > 0)
                cow_id = kv_pool_alloc(s->pool);
        }
        if (cow_id >= 0 && block_copy(s->pool, cow_id, s->blocks[cow_idx])) {
            kv_pool_unref(s->pool, cow_id);
            cow_id = -1;
        }
        if (cow_id < 0) {
            // Restore the shared pages popped above; they kept a reference
            // from their other owner, so ref + push re-creates the entries.
            for (int i = orig_n - popped; i < orig_n; i++) {
                if (kv_pool_ref(s->pool, s->blocks[i]) < 0 ||
                    table_push(s, s->blocks[i])) {
                    // Out of memory: drop what we restored and leave the
                    // sequence shortened only by the successfully restored
                    // prefix; this is an allocation failure path.
                    return -1;
                }
            }
            return -1;
        }
    }
    while (s->n_blocks > need)
        if (table_pop(s)) return -1;
    if (cow_needed) {
        int old = s->blocks[cow_idx];
        s->blocks[cow_idx] = cow_id;
        kv_pool_unref(s->pool, old);
    }
    s->len = n_tokens;
    return 0;
}

KvSeq *kv_seq_fork(const KvSeq *src) {
    if (!src) return NULL;
    KvPool *p = src->pool;
    int bpb = kv_pool_tokens_per_block(p);
    int full = src->len / bpb;            // pages entirely filled
    int partial = src->len % bpb != 0;    // tail page is shared only if full
    KvSeq *dst = kv_seq_new(p);
    if (!dst) return NULL;
    dst->len = src->len;
    for (int i = 0; i < full && i < src->n_blocks; i++) {
        if (kv_pool_ref(p, src->blocks[i]) < 0) goto fail;
        if (table_push(dst, src->blocks[i])) {
            kv_pool_unref(p, src->blocks[i]);
            goto fail;
        }
    }
    if (partial && full < src->n_blocks) {
        // The tail page has free room both sequences will write into, so the
        // clone gets a private copy of its bytes.
        int id = kv_pool_alloc(p);
        if (id < 0) goto fail;
        if (table_push(dst, id)) {
            kv_pool_unref(p, id);
            goto fail;
        }
        if (block_copy(p, id, src->blocks[full])) goto fail;
    }
    return dst;
fail:
    kv_seq_free(dst);
    return NULL;
}

int kv_seq_upload_table(const KvSeq *s, unsigned long long dev_dst, int max_blocks) {
    if (!s || !dev_dst || max_blocks <= 0 || s->n_blocks > max_blocks) return -1;
    if (s->n_blocks == 0) return 0;
    return gpu_mem_h2d(dev_dst, s->blocks,
                       (size_t)s->n_blocks * sizeof *s->blocks);
}
