// test_kv_pool — page allocator, refcounts and sequence page tables.
#include "kv_pool.h"

#include <stdio.h>
#include <string.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static void row_fill(KvPool *p, int id, int tok, unsigned char v) {
    size_t rb = kv_pool_row_bytes(p);
    unsigned char *d = kv_pool_block_data(p, id);
    memset(d + (size_t)tok * rb, v, rb);
}

static int row_is(KvPool *p, int id, int tok, unsigned char v) {
    size_t rb = kv_pool_row_bytes(p);
    unsigned char *d = kv_pool_block_data(p, id) + (size_t)tok * rb;
    for (size_t i = 0; i < rb; i++) if (d[i] != v) return 0;
    return 1;
}

int main(void) {
    check(kv_pool_new(0, 4, 8) == NULL, "reject tokens_per_block 0");
    check(kv_pool_new(4, 0, 8) == NULL, "reject zero blocks");
    check(kv_pool_new(4, 4, 0) == NULL, "reject zero row bytes");

    KvPool *p = kv_pool_new(4, 4, 8); // 4 pages of 4 tokens x 8 bytes = 128 B
    check(p != NULL, "create a pool");
    check(kv_pool_tokens_per_block(p) == 4 && kv_pool_row_bytes(p) == 8 &&
          kv_pool_block_bytes(p) == 32 && kv_pool_n_blocks(p) == 4 &&
          kv_pool_free_blocks(p) == 4 && kv_pool_total_bytes(p) == 128,
          "pool geometry is reported");

    int a = kv_pool_alloc(p), b = kv_pool_alloc(p), c = kv_pool_alloc(p),
        d = kv_pool_alloc(p);
    check(a >= 0 && b >= 0 && c >= 0 && d >= 0 && kv_pool_free_blocks(p) == 0,
          "allocate every page");
    check(kv_pool_alloc(p) == -1, "allocation fails when the pool is full");
    check(kv_pool_refs(p, a) == 1, "fresh page has refcount 1");
    check(kv_pool_ref(p, a) == 2 && kv_pool_refs(p, a) == 2, "ref bumps the count");
    check(kv_pool_unref(p, a) == 1 && kv_pool_refs(p, a) == 1, "unref drops it back");
    check(kv_pool_unref(p, b) == 0 && kv_pool_free_blocks(p) == 1,
          "last unref frees the page");
    check(kv_pool_ref(p, b) == -1 && kv_pool_unref(p, b) == -1 &&
          kv_pool_block_data(p, b) == NULL,
          "free pages reject ref/unref/data");
    check(kv_pool_ref(p, 99) == -1 && kv_pool_unref(p, -1) == -1,
          "out-of-range ids are rejected");
    int e = kv_pool_alloc(p);
    check(e >= 0 && kv_pool_free_blocks(p) == 0, "freed page is reusable");
    row_fill(p, e, 2, 0xAB);
    check(row_is(p, e, 2, 0xAB), "page data survives a round trip");
    kv_pool_unref(p, c);
    kv_pool_unref(p, d);
    kv_pool_unref(p, e);
    kv_pool_unref(p, a);
    check(kv_pool_free_blocks(p) == 4, "all pages are back");

    // Sequence tables -----------------------------------------------------
    KvSeq *s = kv_seq_new(p);
    check(s != NULL && kv_seq_len(s) == 0 && kv_seq_n_blocks(s) == 0,
          "new sequence is empty");
    check(kv_seq_set_len(s, 9) == 0 && kv_seq_len(s) == 9 &&
          kv_seq_capacity(s) == 12 && kv_seq_n_blocks(s) == 3,
          "set_len grows to three pages");
    check(kv_pool_free_blocks(p) == 1, "sequence holds three pages");
    const int *tbl = kv_seq_blocks(s);
    int b0 = tbl[0], b1 = tbl[1], b2 = tbl[2];
    for (int t = 0; t < 4; t++) row_fill(p, b0, t, (unsigned char)(0x10 + t));
    for (int t = 0; t < 4; t++) row_fill(p, b1, t, (unsigned char)(0x20 + t));
    row_fill(p, b2, 0, 0x30);

    // Fork: two full pages are shared, the partial tail is copied.
    KvSeq *f = kv_seq_fork(s);
    check(f != NULL && kv_seq_len(f) == 9 && kv_seq_n_blocks(f) == 3,
          "fork clones the table shape");
    const int *ft = kv_seq_blocks(f);
    check(ft[0] == b0 && ft[1] == b1 && kv_pool_refs(p, b0) == 2 &&
          kv_pool_refs(p, b1) == 2,
          "full pages are shared with the parent");
    check(ft[2] != b2 && kv_pool_refs(p, b2) == 1 && kv_pool_refs(p, ft[2]) == 1 &&
          row_is(p, ft[2], 0, 0x30),
          "partial tail page is copied");
    check(kv_pool_free_blocks(p) == 0, "fork used the last free page");

    // Diverge: appending to the fork allocates, parent data untouched.
    check(kv_seq_truncate(f, 5) == 0 && kv_seq_len(f) == 5 &&
          kv_seq_n_blocks(f) == 2,
          "fork truncates to five tokens");
    ft = kv_seq_blocks(f);
    check(kv_pool_refs(p, b1) == 1 && ft[1] != b1 &&
          kv_pool_refs(p, ft[1]) == 1 &&
          row_is(p, ft[1], 0, 0x20) && row_is(p, b1, 0, 0x20),
          "truncating into a shared page copies its tail (copy-on-write)");
    check(kv_pool_free_blocks(p) == 0 && kv_seq_set_len(f, 6) == 0 &&
          kv_seq_n_blocks(f) == 2,
          "existing private partial page is reused for growth");
    check(kv_seq_set_len(f, 13) == -1 && kv_seq_len(f) == 6 &&
          kv_seq_n_blocks(f) == 2 && kv_pool_refs(p, b0) == 2,
          "failed growth leaves the fork and parent intact");

    // Fork of an exactly-full sequence shares every page, including the last.
    kv_seq_free(f);
    check(kv_seq_truncate(s, 8) == 0 && kv_seq_n_blocks(s) == 2 &&
          kv_pool_free_blocks(p) == 2,
          "shrink parent to an exact page boundary");
    KvSeq *h = kv_seq_fork(s);
    check(h != NULL && kv_seq_n_blocks(h) == 2 && kv_pool_refs(p, b0) == 2 &&
          kv_pool_refs(p, b1) == 2 && kv_pool_free_blocks(p) == 2,
          "fork at an exact boundary shares every page");

    check(kv_seq_set_len(s, 4) == 0 && kv_seq_len(s) == 4 &&
          kv_pool_refs(p, b1) == 1 &&
          kv_seq_truncate(s, 0) == 0 && kv_seq_n_blocks(s) == 0 &&
          kv_seq_len(s) == 0 && kv_pool_refs(p, b0) == 1 &&
          kv_pool_free_blocks(p) == 2,
          "truncating the parent keeps the fork's pages alive");

    kv_seq_free(s);
    kv_seq_free(h);
    check(kv_pool_free_blocks(p) == 4, "freeing sequences returns every page");
    kv_pool_free(p);

    // Exhaustion during growth must not corrupt the table.
    KvPool *q = kv_pool_new(2, 2, 4);
    KvSeq *x = kv_seq_new(q);
    check(x && kv_seq_set_len(x, 4) == 0 && kv_pool_free_blocks(q) == 0,
          "fill a tiny pool through a sequence");
    check(kv_seq_reserve(x, 6) == -1 && kv_seq_len(x) == 4 &&
          kv_seq_n_blocks(x) == 2,
          "failed growth leaves the sequence intact");
    kv_seq_free(x);
    kv_pool_free(q);

    printf(fails ? "test_kv_pool: %d FAILED\n" : "test_kv_pool: all checks passed\n",
           fails);
    return fails ? 1 : 0;
}
