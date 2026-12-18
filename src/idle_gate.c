// idle_gate.c — see idle_gate.h. A mutex/condvar quiet-period gate.
#include "idle_gate.h"

#include <pthread.h>
#include <stdlib.h>
#include <time.h>

struct IdlePrewarmGate {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    long long quiet_ms;
    long long last_end_ms;     // CLOCK_MONOTONIC stamp of the last end
    int       fg;              // active foreground requests
    int       stopped;
};

static long long mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

// Absolute CLOCK_MONOTONIC wake-up stamp for the condition variable.
static struct timespec mono_at(long long ms) {
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000);
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    return ts;
}

static long long add_ms(long long base, long long delta) {
    if (delta <= 0) return base;
    if (base > (long long)1 << 60) return base;
    long long sum = base + delta;
    return sum < base ? base : sum;
}

IdlePrewarmGate *idle_gate_new(long long quiet_ms) {
    if (quiet_ms < 0) quiet_ms = 0;
    IdlePrewarmGate *g = calloc(1, sizeof *g);
    if (!g) return NULL;
    if (pthread_mutex_init(&g->mu, NULL) != 0) { free(g); return NULL; }
    pthread_condattr_t ca;
    if (pthread_condattr_init(&ca) != 0) {
        pthread_mutex_destroy(&g->mu);
        free(g);
        return NULL;
    }
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    if (pthread_cond_init(&g->cv, &ca) != 0) {
        pthread_condattr_destroy(&ca);
        pthread_mutex_destroy(&g->mu);
        free(g);
        return NULL;
    }
    pthread_condattr_destroy(&ca);
    g->quiet_ms = quiet_ms;
    g->last_end_ms = mono_ms();
    return g;
}

void idle_gate_free(IdlePrewarmGate *g) {
    if (!g) return;
    pthread_cond_destroy(&g->cv);
    pthread_mutex_destroy(&g->mu);
    free(g);
}

void idle_gate_foreground_begin(IdlePrewarmGate *g) {
    if (!g) return;
    pthread_mutex_lock(&g->mu);
    g->fg++;
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
}

void idle_gate_foreground_end(IdlePrewarmGate *g) {
    if (!g) return;
    pthread_mutex_lock(&g->mu);
    if (g->fg > 0 && --g->fg == 0) g->last_end_ms = mono_ms();
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
}

static int open_locked(const IdlePrewarmGate *g, long long now) {
    return !g->stopped && g->fg == 0 &&
           now >= add_ms(g->last_end_ms, g->quiet_ms);
}

int idle_gate_open(IdlePrewarmGate *g) {
    if (!g) return 0;
    pthread_mutex_lock(&g->mu);
    int o = open_locked(g, mono_ms());
    pthread_mutex_unlock(&g->mu);
    return o;
}

int idle_gate_busy(IdlePrewarmGate *g) {
    if (!g) return 0;
    pthread_mutex_lock(&g->mu);
    int b = g->fg > 0;
    pthread_mutex_unlock(&g->mu);
    return b;
}

long long idle_gate_remaining_ms(IdlePrewarmGate *g) {
    if (!g) return 0;
    pthread_mutex_lock(&g->mu);
    long long now = mono_ms();
    long long rem;
    if (g->fg > 0) rem = -1;
    else {
        long long at = add_ms(g->last_end_ms, g->quiet_ms);
        rem = at > now ? at - now : 0;
    }
    pthread_mutex_unlock(&g->mu);
    return rem;
}

int idle_gate_wait(IdlePrewarmGate *g, long long wait_ms) {
    if (!g) return 0;
    pthread_mutex_lock(&g->mu);
    long long deadline = wait_ms < 0 ? -1 : add_ms(mono_ms(), wait_ms);
    for (;;) {
        if (g->stopped) { pthread_mutex_unlock(&g->mu); return 0; }
        long long now = mono_ms();
        if (open_locked(g, now)) { pthread_mutex_unlock(&g->mu); return 1; }
        if (deadline >= 0 && now >= deadline) {
            pthread_mutex_unlock(&g->mu);
            return 0;
        }
        if (g->fg > 0) {
            if (deadline < 0) {
                pthread_cond_wait(&g->cv, &g->mu);
            } else {
                struct timespec ts = mono_at(deadline);
                pthread_cond_timedwait(&g->cv, &g->mu, &ts);
            }
        } else {
            long long at = add_ms(g->last_end_ms, g->quiet_ms);
            if (deadline >= 0 && deadline < at) at = deadline;
            struct timespec ts = mono_at(at);
            pthread_cond_timedwait(&g->cv, &g->mu, &ts);
        }
    }
}

void idle_gate_stop(IdlePrewarmGate *g) {
    if (!g) return;
    pthread_mutex_lock(&g->mu);
    g->stopped = 1;
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
}

int idle_gate_stopped(IdlePrewarmGate *g) {
    if (!g) return 1;
    pthread_mutex_lock(&g->mu);
    int s = g->stopped;
    pthread_mutex_unlock(&g->mu);
    return s;
}
