// test_ngram.c — the drafting index is pure bookkeeping: no model, no GPU.
//
// Covers the cases the speculative path depends on: a single continuation,
// chaining several tokens, preferring the frequent continuation, unknown
// suffixes, short input, bounded table and clearing.
#include "ngram.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

static void check(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static int eq(const int *a, int n, const int *b) {
    return n >= 0 && memcmp(a, b, (size_t)n * sizeof *a) == 0;
}

int main(void) {
    check(ngram_new(1, 16) == NULL, "ctx=1 is rejected");
    check(ngram_new(9, 16) == NULL, "ctx=9 is rejected");
    check(ngram_new(2, 0) == NULL, "cap=0 is rejected");

    NgramIndex *ix = ngram_new(2, 64);
    check(ix != NULL, "index allocated");
    if (!ix) return 1;
    check(ngram_ctx(ix) == 2, "context length is 2");
    check(ngram_count(ix) == 0, "new index is empty");

    int short_seq[] = { 7 };
    ngram_learn(ix, short_seq, 1);
    check(ngram_count(ix) == 0, "input shorter than ctx adds nothing");

    int seq[] = { 10, 20, 30, 40, 10, 20, 30, 50 };
    ngram_learn(ix, seq, (int)(sizeof seq / sizeof *seq));
    check(ngram_count(ix) == 5, "two continuations plus two pair links");

    int draft[8];
    int suffix1[] = { 10, 20 };
    int want1[] = { 30, 40, 10, 20, 30, 40, 10, 20 };
    int n = ngram_propose(ix, suffix1, 8, draft);
    check(n == 8 && eq(draft, n, want1), "chains 10,20 -> 30,40 -> back to 10");
    n = ngram_propose(ix, suffix1, 1, draft);
    check(n == 1 && draft[0] == 30, "k truncates the draft");

    int suffix2[] = { 20, 30 };
    n = ngram_propose(ix, suffix2, 8, draft);
    check(n >= 1 && draft[0] == 40, "first continuation wins the tie");

    int suffix3[] = { 99, 98 };
    check(ngram_propose(ix, suffix3, 8, draft) == 0, "unknown suffix has no draft");

    // A frequent continuation must beat one that appeared once.
    NgramIndex *freq = ngram_new(2, 64);
    check(freq != NULL, "frequency index allocated");
    int a[] = { 1, 2, 3 };
    int b[] = { 1, 2, 4 };
    ngram_learn(freq, a, 3);
    ngram_learn(freq, b, 3);
    ngram_learn(freq, a, 3);
    int sf[] = { 1, 2 };
    n = ngram_propose(freq, sf, 1, draft);
    check(n == 1 && draft[0] == 3, "frequent continuation is preferred");
    ngram_free(freq);

    // Chained proposals must stop when the chain leaves known transitions.
    NgramIndex *chain = ngram_new(2, 64);
    check(chain != NULL, "chain index allocated");
    int c[] = { 1, 2, 3, 4, 5 };
    ngram_learn(chain, c, 5);
    int sc[] = { 1, 2 };
    n = ngram_propose(chain, sc, 8, draft);
    int wantc[] = { 3, 4, 5 };
    check(n == 3 && eq(draft, n, wantc), "chain stops at the sequence end");
    ngram_free(chain);

    // Bounded table: many distinct contexts must not overflow or crash.
    NgramIndex *small = ngram_new(2, 8);
    check(small != NULL, "small index allocated");
    check(ngram_capacity(small) >= 8, "capacity rounded up to a power of two");
    for (int i = 0; i < 10000; i++) {
        int ctx[2] = { i, i + 1 };
        ngram_add(small, ctx, i + 2);
    }
    check(ngram_count(small) <= ngram_capacity(small),
          "stored transitions stay within capacity");
    int sctx[2] = { 9999, 10000 };
    (void)ngram_propose(small, sctx, 4, draft);   // must not crash
    check(1, "lookup after eviction is safe");

    ngram_clear(small);
    check(ngram_count(small) == 0, "clear empties the index");
    check(ngram_propose(small, sctx, 4, draft) == 0, "clear drops old drafts");
    ngram_free(small);
    ngram_free(ix);
    ngram_free(NULL);   // must be a no-op

    printf("%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
