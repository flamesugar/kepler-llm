// test_kl_queue.c — fairness, timeout and cancellation of the device queue.
//
// CPU-only and model-free: the queue is the part of kl_generate() that decides
// which session gets the single device next.
#include "kl_queue.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static long long mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static atomic_int g_active, g_max_active;
static int        g_order[16];
static atomic_int g_order_n;

typedef struct {
    KlQueue           *q;
    KlQueueNode        node;
    int                id;
    int                rc;
    int                hold_ms;
    long long          deadline;
    const atomic_int  *cancel;
} Worker;

static void *worker(void *arg) {
    Worker *w = arg;
    w->rc = kl_queue_acquire(w->q, &w->node, w->deadline, w->cancel);
    if (w->rc != KLQ_OK) return NULL;
    int a = atomic_fetch_add(&g_active, 1) + 1;
    int prev = atomic_load(&g_max_active);
    while (a > prev && !atomic_compare_exchange_weak(&g_max_active, &prev, a)) {}
    int i = atomic_fetch_add(&g_order_n, 1);
    if (i < (int)(sizeof g_order / sizeof g_order[0])) g_order[i] = w->id;
    if (w->hold_ms > 0) usleep((useconds_t)w->hold_ms * 1000);
    atomic_fetch_sub(&g_active, 1);
    kl_queue_release(w->q);
    return NULL;
}

// Wait until n callers are parked. Keeps the FIFO test deterministic: the
// next thread is only spawned once the previous one is actually queued.
static int wait_waiters(KlQueue *q, int n) {
    for (int i = 0; i < 500; i++) {
        if (kl_queue_waiters(q) == n) return 1;
        usleep(2000);
    }
    return 0;
}

int main(void) {
    KlQueue *q = kl_queue_new();
    if (!q) { printf("cannot create queue\n"); return 1; }

    KlQueueNode node;
    atomic_int cancel = 0;
    ok(kl_queue_acquire(NULL, &node, 0, NULL) == KLQ_EINVAL, "NULL queue is EINVAL");
    ok(kl_queue_acquire(q, NULL, 0, NULL) == KLQ_EINVAL, "NULL node is EINVAL");

    ok(kl_queue_acquire(q, &node, 0, NULL) == KLQ_OK, "idle queue grants immediately");
    ok(kl_queue_waiters(q) == 0, "holder is not counted as a waiter");
    kl_queue_release(q);
    kl_queue_release(q);                       // extra release must not corrupt
    ok(kl_queue_acquire(q, &node, 0, NULL) == KLQ_OK, "slot is reusable after release");
    kl_queue_release(q);

    ok(kl_queue_acquire(q, &node, mono_ms() - 1, NULL) == KLQ_TIMEOUT,
       "already-expired deadline is TIMEOUT");
    atomic_store(&cancel, 1);
    ok(kl_queue_acquire(q, &node, 0, &cancel) == KLQ_CANCELED,
       "pre-set cancel is CANCELED without queueing");
    ok(kl_queue_waiters(q) == 0, "rejected acquire leaves no waiter behind");
    atomic_store(&cancel, 0);

    // FIFO: hold the slot, park four workers in order, then let them run.
    atomic_store(&g_active, 0);
    atomic_store(&g_max_active, 0);
    atomic_store(&g_order_n, 0);
    ok(kl_queue_acquire(q, &node, 0, NULL) == KLQ_OK, "FIFO: main holds the slot");
    pthread_t th[4];
    Worker w[4];
    int parked = 1;
    for (int i = 0; i < 4; i++) {
        w[i] = (Worker){ q, {0}, i, -1, 20, 0, NULL };
        pthread_create(&th[i], NULL, worker, &w[i]);
        parked &= wait_waiters(q, i + 1);
    }
    ok(parked, "FIFO: all four workers are queued");
    kl_queue_release(q);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    ok(atomic_load(&g_order_n) == 4 && g_order[0] == 0 && g_order[1] == 1 &&
       g_order[2] == 2 && g_order[3] == 3, "FIFO: acquisition order is arrival order");
    ok(atomic_load(&g_max_active) == 1, "FIFO: at most one holder at a time");
    ok(kl_queue_waiters(q) == 0, "FIFO: queue drains");

    // Timeout while another caller holds the slot.
    Worker t = { q, {0}, 9, -1, 0, mono_ms() + 80, NULL };
    ok(kl_queue_acquire(q, &node, 0, NULL) == KLQ_OK, "timeout: main holds the slot");
    pthread_t tt;
    pthread_create(&tt, NULL, worker, &t);
    ok(wait_waiters(q, 1), "timeout: worker is queued");
    pthread_join(tt, NULL);
    ok(t.rc == KLQ_TIMEOUT, "timeout: waiting generate gets TIMEOUT");
    ok(kl_queue_waiters(q) == 0, "timeout: waiter is unlinked");
    kl_queue_release(q);

    // Cancellation while queued; the wake makes it immediate.
    atomic_int wcancel = 0;
    Worker c = { q, {0}, 8, -1, 0, 0, &wcancel };
    ok(kl_queue_acquire(q, &node, 0, NULL) == KLQ_OK, "cancel: main holds the slot");
    pthread_t tc;
    pthread_create(&tc, NULL, worker, &c);
    ok(wait_waiters(q, 1), "cancel: worker is queued");
    atomic_store(&wcancel, 1);
    kl_queue_wake(q);
    pthread_join(tc, NULL);
    ok(c.rc == KLQ_CANCELED, "cancel: queued generate gets CANCELED");
    ok(kl_queue_waiters(q) == 0, "cancel: waiter is unlinked");
    kl_queue_release(q);
    ok(kl_queue_acquire(q, &node, 0, NULL) == KLQ_OK, "queue still usable after cancel");
    kl_queue_release(q);

    kl_queue_free(q);
    kl_queue_free(NULL);

    printf("\nqueue: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
