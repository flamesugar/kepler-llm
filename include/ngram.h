// ngram.h — bounded n-gram transition index for speculative drafts.
//
// This is the drafting half of n-gram speculative decoding: it remembers
// which token followed a short context and proposes the most frequent
// continuation, then chains proposals to build a longer draft. The runtime
// (src/runtime.c, KLLM_SPEC=ngram) verifies those drafts in one batched
// forward through rt_verify_draft() and exposes the accepted tokens through
// rt_greedy()/rt_feed() with lazy rollback on early stops. tools/chat still
// uses the index to report how often the model picked the proposed token.
//
// The index is deliberately small and self-contained: a fixed-capacity,
// open-addressed table, no allocations during lookup, no model knowledge.
#ifndef KLLM_NGRAM_H
#define KLLM_NGRAM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NGRAM_MAX_CTX 8

typedef struct NgramIndex NgramIndex;

// `ctx` is the context length in tokens (2..8). `cap` is an upper bound on
// stored transitions; it is rounded up to a power of two. Returns NULL on
// invalid arguments or OOM.
NgramIndex *ngram_new(int ctx, size_t cap);
void        ngram_free(NgramIndex *ix);
void        ngram_clear(NgramIndex *ix);

// Record that `next` followed the `ngram_ctx()` tokens in `ctx`. A context
// may have several continuations; the one with the highest count wins.
void ngram_add(NgramIndex *ix, const int *ctx, int next);

// Record every transition in tokens[0..n_tokens). Each transition needs
// ngram_ctx() preceding tokens, so shorter inputs are ignored.
void ngram_learn(NgramIndex *ix, const int *tokens, int n_tokens);

// Propose up to `k` tokens after `suffix` (exactly ngram_ctx() tokens).
// Returns the number of proposals written to `out` (0 when unknown).
int ngram_propose(const NgramIndex *ix, const int *suffix, int k, int *out);

int    ngram_ctx(const NgramIndex *ix);
size_t ngram_count(const NgramIndex *ix);      // stored transitions
size_t ngram_capacity(const NgramIndex *ix);   // table slots

#ifdef __cplusplus
}
#endif

#endif
