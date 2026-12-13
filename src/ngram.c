// ngram.c — fixed-capacity n-gram transition index (see ngram.h).
#include "ngram.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t hash;
    uint32_t count;
    int32_t  next;
    int32_t  ctx[NGRAM_MAX_CTX];
    unsigned char used;
} Ent;

struct NgramIndex {
    int      n;
    size_t   cap, mask, used;
    Ent     *e;
};

static uint64_t ctx_hash(const int *ctx, int n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < n; i++) {
        h ^= (uint32_t)ctx[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static size_t pow2_at_least(size_t want) {
    size_t cap = 16;
    while (cap < want) {
        if (cap > (SIZE_MAX >> 1)) return want;   // caller reports OOM
        cap <<= 1;
    }
    return cap;
}

NgramIndex *ngram_new(int ctx, size_t cap) {
    if (ctx < 2 || ctx > NGRAM_MAX_CTX || cap == 0) return NULL;
    cap = pow2_at_least(cap);
    if (cap > SIZE_MAX / sizeof(Ent)) return NULL;
    NgramIndex *ix = calloc(1, sizeof *ix);
    if (!ix) return NULL;
    ix->e = calloc(cap, sizeof *ix->e);
    if (!ix->e) { free(ix); return NULL; }
    ix->n = ctx;
    ix->cap = cap;
    ix->mask = cap - 1;
    return ix;
}

void ngram_free(NgramIndex *ix) {
    if (!ix) return;
    free(ix->e);
    free(ix);
}

void ngram_clear(NgramIndex *ix) {
    if (!ix) return;
    memset(ix->e, 0, ix->cap * sizeof *ix->e);
    ix->used = 0;
}

void ngram_add(NgramIndex *ix, const int *ctx, int next) {
    if (!ix || !ctx) return;
    const uint64_t h = ctx_hash(ctx, ix->n);
    size_t i = (size_t)h & ix->mask;
    size_t victim = i;
    uint32_t victim_count = UINT32_MAX;
    for (size_t p = 0; p < ix->cap; p++) {
        Ent *e = &ix->e[i];
        if (!e->used) {
            e->used = 1;
            e->hash = h;
            e->count = 1;
            e->next = next;
            memcpy(e->ctx, ctx, (size_t)ix->n * sizeof *ctx);
            ix->used++;
            return;
        }
        if (e->hash == h &&
            memcmp(e->ctx, ctx, (size_t)ix->n * sizeof *ctx) == 0) {
            if (e->next == next) {
                if (e->count != UINT32_MAX) e->count++;
                return;
            }
            // Same context, another continuation: keep probing so both
            // candidates can live in the table.
        }
        if (e->count < victim_count) {
            victim_count = e->count;
            victim = i;
        }
        i = (i + 1) & ix->mask;
    }
    // Full table: evict the least frequent transition seen on this cluster.
    // Lookups compare the full context, so a replaced entry can never be
    // mistaken for another key.
    Ent *e = &ix->e[victim];
    e->hash = h;
    e->count = 1;
    e->next = next;
    memcpy(e->ctx, ctx, (size_t)ix->n * sizeof *ctx);
}

void ngram_learn(NgramIndex *ix, const int *tokens, int n_tokens) {
    if (!ix || !tokens) return;
    for (int i = ix->n; i < n_tokens; i++)
        ngram_add(ix, tokens + i - ix->n, tokens[i]);
}

int ngram_propose(const NgramIndex *ix, const int *suffix, int k, int *out) {
    if (!ix || !suffix || !out || k <= 0) return 0;
    int window[NGRAM_MAX_CTX];
    memcpy(window, suffix, (size_t)ix->n * sizeof *suffix);
    int got = 0;
    while (got < k) {
        const uint64_t h = ctx_hash(window, ix->n);
        size_t i = (size_t)h & ix->mask;
        int best = -1;
        uint32_t best_count = 0;
        for (size_t p = 0; p < ix->cap; p++) {
            const Ent *e = &ix->e[i];
            if (!e->used) break;
            if (e->hash == h &&
                memcmp(e->ctx, window, (size_t)ix->n * sizeof *window) == 0 &&
                e->count > best_count) {
                best_count = e->count;
                best = e->next;
            }
            i = (i + 1) & ix->mask;
        }
        if (best < 0) break;
        out[got++] = best;
        // Slide the context: the proposal becomes part of the next suffix.
        if (ix->n > 1)
            memmove(window, window + 1, (size_t)(ix->n - 1) * sizeof *window);
        window[ix->n - 1] = best;
    }
    return got;
}

int ngram_ctx(const NgramIndex *ix) { return ix ? ix->n : 0; }
size_t ngram_count(const NgramIndex *ix) { return ix ? ix->used : 0; }
size_t ngram_capacity(const NgramIndex *ix) { return ix ? ix->cap : 0; }
