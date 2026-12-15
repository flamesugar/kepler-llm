// kl_queue.c — see kl_queue.h.
#include "kl_queue.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Re-check cancellation at least this often even if nobody calls wake().
#define QUEUE_SLICE_MS 250

struct KlQueue {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    KlQueueNode    *head, *tail;
    int             active;      // slot held by someone
    int             waiters;     // linked nodes not including the holder
};

static long long mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

// pthread_cond_timedwait() wants CLOCK_REALTIME, the API deadline is
// CLOCK_MONOTONIC (immune to wall-clock jumps).
static struct timespec realtime_in(long long ms) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    if (ms < 0) ms = 0;
    ts.tv_sec  += (time_t)(ms / 1000);
    ts.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    return ts;
}

// Called with mu held. The node may be anywhere: its owner gives up while
// waiters ahead of it are still queued.
static void unlink_node(KlQueue *q, KlQueueNode *node) {
    KlQueueNode *prev = NULL, *cur = q->head;
    while (cur && cur != node) { prev = cur; cur = cur->next; }
    if (!cur) return;
    if (prev) prev->next = cur->next;
    else      q->head = cur->next;
    if (q->tail == cur) q->tail = prev;
    node->next = NULL;
    node->queued = 0;
}

KlQueue *kl_queue_new(void) {
    KlQueue *q = calloc(1, sizeof *q);
    if (!q) return NULL;
    if (pthread_mutex_init(&q->mu, NULL) != 0) { free(q); return NULL; }
    if (pthread_cond_init(&q->cv, NULL) != 0) {
        pthread_mutex_destroy(&q->mu);
        free(q);
        return NULL;
    }
    return q;
}

void kl_queue_free(KlQueue *q) {
    if (!q) return;
    pthread_mutex_destroy(&q->mu);
    pthread_cond_destroy(&q->cv);
    free(q);
}

int kl_queue_acquire(KlQueue *q, KlQueueNode *node,
                     long long deadline_ms, const _Atomic int *cancel) {
    if (!q || !node) return KLQ_EINVAL;
    node->next = NULL;
    node->granted = 0;
    node->queued = 0;

    pthread_mutex_lock(&q->mu);
    if (cancel && atomic_load(cancel)) {
        pthread_mutex_unlock(&q->mu);
        return KLQ_CANCELED;
    }
    if (deadline_ms && mono_ms() >= deadline_ms) {
        pthread_mutex_unlock(&q->mu);
        return KLQ_TIMEOUT;
    }

    node->queued = 1;
    if (q->tail) q->tail->next = node; else q->head = node;
    q->tail = node;
    q->waiters++;

    // Idle queue: take the slot without a round trip through the condvar.
    if (!q->active) {
        q->head = node->next;
        if (!q->head) q->tail = NULL;
        node->next = NULL;
        node->queued = 0;
        node->granted = 1;
        q->active = 1;
        q->waiters--;
        pthread_mutex_unlock(&q->mu);
        return KLQ_OK;
    }

    for (;;) {
        if (node->granted) {
            q->waiters--;
            pthread_mutex_unlock(&q->mu);
            return KLQ_OK;
        }
        if (cancel && atomic_load(cancel)) {
            unlink_node(q, node);
            q->waiters--;
            pthread_mutex_unlock(&q->mu);
            return KLQ_CANCELED;
        }
        long long now = mono_ms();
        if (deadline_ms && now >= deadline_ms) {
            unlink_node(q, node);
            q->waiters--;
            pthread_mutex_unlock(&q->mu);
            return KLQ_TIMEOUT;
        }
        long long slice = QUEUE_SLICE_MS;
        if (deadline_ms && deadline_ms - now < slice) slice = deadline_ms - now;
        struct timespec ts = realtime_in(slice);
        pthread_cond_timedwait(&q->cv, &q->mu, &ts);
    }
}

void kl_queue_release(KlQueue *q) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    if (q->head) {
        KlQueueNode *n = q->head;
        q->head = n->next;
        if (!q->head) q->tail = NULL;
        n->next = NULL;
        n->queued = 0;
        n->granted = 1;          // ownership passes directly to the next waiter
        pthread_cond_broadcast(&q->cv);
    } else {
        q->active = 0;
    }
    pthread_mutex_unlock(&q->mu);
}

void kl_queue_wake(KlQueue *q) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
}

int kl_queue_waiters(KlQueue *q) {
    if (!q) return 0;
    pthread_mutex_lock(&q->mu);
    int n = q->waiters;
    pthread_mutex_unlock(&q->mu);
    return n;
}
