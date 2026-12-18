// test_idle_gate.c — quiet-period, foreground precedence and stop wakeup.
//
// CPU-only and model-free: the gate only tracks foreground requests and time.
#include "idle_gate.h"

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

typedef struct {
    IdlePrewarmGate *gate;
    long long        wait_ms;
    int              rc;
    long long        elapsed_ms;
} Waiter;

static void *waiter(void *arg) {
    Waiter *w = arg;
    long long t0 = mono_ms();
    w->rc = idle_gate_wait(w->gate, w->wait_ms);
    w->elapsed_ms = mono_ms() - t0;
    return NULL;
}

int main(void) {
    ok(idle_gate_new(-5) != NULL, "negative quiet clamps to zero");
    IdlePrewarmGate *zero = idle_gate_new(-5);
    if (zero) {
        ok(idle_gate_open(zero) == 1, "zero-quiet gate is open immediately");
        ok(idle_gate_remaining_ms(zero) == 0, "zero-quiet remaining is zero");
        idle_gate_free(zero);
    }

    IdlePrewarmGate *g = idle_gate_new(120);
    if (!g) { printf("cannot create gate\n"); return 1; }

    ok(idle_gate_open(g) == 0, "fresh gate waits for the quiet period");
    long long r = idle_gate_remaining_ms(g);
    ok(r > 0 && r <= 120, "fresh remaining is inside the quiet period");
    ok(idle_gate_wait(g, 30) == 0, "timeout before quiet expires returns 0");
    ok(idle_gate_busy(g) == 0, "idle gate is not busy");

    // Blocking wait opens only after the quiet period elapses.
    Waiter w = { g, -1, -1, -1 };
    pthread_t th;
    pthread_create(&th, NULL, waiter, &w);
    pthread_join(th, NULL);
    ok(w.rc == 1, "blocking wait returns 1 when the gate opens");
    ok(w.elapsed_ms >= 60, "blocking wait slept through the quiet period");
    ok(idle_gate_open(g) == 1, "gate is open after waiting");

    // Foreground requests close the gate and suppress the quiet countdown.
    idle_gate_foreground_begin(g);
    idle_gate_foreground_begin(g);
    ok(idle_gate_busy(g) == 1, "nested foreground begin marks the gate busy");
    ok(idle_gate_open(g) == 0, "busy gate is closed");
    ok(idle_gate_remaining_ms(g) == -1, "busy gate reports no quiet deadline");
    ok(idle_gate_wait(g, 30) == 0, "waiting while busy times out");
    idle_gate_foreground_end(g);
    ok(idle_gate_busy(g) == 1, "inner end keeps the outer request active");
    ok(idle_gate_open(g) == 0, "still closed while nested request is active");
    idle_gate_foreground_end(g);
    ok(idle_gate_busy(g) == 0, "outer end clears foreground activity");
    ok(idle_gate_open(g) == 0, "quiet period restarts after the last request");
    r = idle_gate_remaining_ms(g);
    ok(r > 0 && r <= 120, "remaining restarts at the end of the request");

    // Extra ends must not underflow or reset the clock.
    long long before = mono_ms();
    idle_gate_foreground_end(g);
    ok(idle_gate_wait(g, 500) == 1, "gate opens after the quiet period");
    ok(mono_ms() - before >= 40, "extra end did not open the gate early");

    // A foreground request arriving during a blocking wait must delay the
    // open until it finishes plus the quiet period again.
    Waiter w2 = { g, -1, -1, -1 };
    idle_gate_foreground_begin(g);
    pthread_create(&th, NULL, waiter, &w2);
    usleep(40 * 1000);
    ok(w2.rc == -1, "blocking wait stays parked while foreground is active");
    idle_gate_foreground_end(g);
    pthread_join(th, NULL);
    ok(w2.rc == 1 && w2.elapsed_ms >= 100, "wait resumes and honors the quiet period");

    // Stop wakes an indefinite waiter and closes the gate permanently.
    idle_gate_foreground_begin(g);
    Waiter w3 = { g, -1, -1, -1 };
    pthread_create(&th, NULL, waiter, &w3);
    usleep(30 * 1000);
    idle_gate_stop(g);
    pthread_join(th, NULL);
    ok(w3.rc == 0 && w3.elapsed_ms < 400, "stop wakes an indefinite waiter");
    ok(idle_gate_stopped(g) == 1, "stopped state is visible");
    idle_gate_foreground_end(g);
    ok(idle_gate_wait(g, 0) == 0, "stopped gate never opens");
    ok(idle_gate_open(g) == 0, "stopped gate reports closed");

    // NULL is harmless for every call.
    idle_gate_free(NULL);
    idle_gate_foreground_begin(NULL);
    idle_gate_foreground_end(NULL);
    idle_gate_stop(NULL);
    ok(idle_gate_open(NULL) == 0 && idle_gate_busy(NULL) == 0, "NULL gate is closed");
    ok(idle_gate_wait(NULL, 0) == 0, "NULL gate wait returns 0");
    idle_gate_free(g);

    printf("\nidle_gate: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
