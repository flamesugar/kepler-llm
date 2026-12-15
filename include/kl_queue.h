// kl_queue.h — bounded-time FIFO turnstile for one shared device.
//
// The engine drives a single CUDA context/stream. Several sessions can exist
// on one model, but only one of them may run a forward pass at a time. This
// tiny queue gives every waiter a fair turn and lets a waiter give up on a
// deadline or a cancellation flag instead of blocking forever. It has no
// dependency on CUDA or the engine, so it is unit-tested on its own.
#ifndef KL_QUEUE_H
#define KL_QUEUE_H

#include <stdatomic.h>

typedef struct KlQueue KlQueue;

// A node lives on the waiter's stack; the queue never allocates per waiter.
typedef struct KlQueueNode {
    struct KlQueueNode *next;
    int granted;                 // set by release() when this node gets the slot
    int queued;                  // still linked in the queue
} KlQueueNode;

enum {
    KLQ_OK = 0,
    KLQ_TIMEOUT,                 // deadline_ms passed while waiting
    KLQ_CANCELED,                // *cancel became non-zero while waiting
    KLQ_EINVAL                   // NULL queue or node
};

KlQueue *kl_queue_new(void);
void     kl_queue_free(KlQueue *q);

// Wait for the slot. deadline_ms is a CLOCK_MONOTONIC millisecond stamp
// (0 = wait forever). *cancel is polled while waiting and can be NULL.
// Returns KLQ_OK with the slot held (release it with kl_queue_release()),
// KLQ_TIMEOUT, or KLQ_CANCELED. A node must not be reused until acquire
// returns, and acquire must not be called again before release.
int  kl_queue_acquire(KlQueue *q, KlQueueNode *node,
                      long long deadline_ms, const _Atomic int *cancel);

// Hand the slot to the next waiter, or mark the queue idle when empty.
void kl_queue_release(KlQueue *q);

// Wake every waiter so the cancellation/deadline checks re-run. Callers set
// the flag first, then wake. Safe to call with no waiters.
void kl_queue_wake(KlQueue *q);

// Number of callers currently waiting (not counting the holder). Diagnostics
// and tests only; the value is stale the moment it is returned.
int  kl_queue_waiters(KlQueue *q);

#endif // KL_QUEUE_H
