// idle_gate.h — foreground-priority gate for background prewarm work.
//
// Background residents (ASR, TTS, vision projector) can be loaded before the
// first request that needs them, but only after the server has been idle for
// a quiet period and never while a foreground request is active. This module
// is pure scheduling state: no model or device knowledge, so it is tested on
// its own. Callers bracket every foreground request with
// idle_gate_foreground_begin()/idle_gate_foreground_end(); background work
// waits with idle_gate_wait() or checks idle_gate_ready()/remaining_ms().
#ifndef KEPLER_IDLE_GATE_H
#define KEPLER_IDLE_GATE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct IdlePrewarmGate IdlePrewarmGate;

// `quiet_ms` is how long the foreground must stay idle before background
// work may run (negative values clamp to 0). Returns NULL on OOM.
IdlePrewarmGate *idle_gate_new(long long quiet_ms);
void             idle_gate_free(IdlePrewarmGate *g);

// Bracket foreground requests. Nested calls are counted; the quiet period
// starts when the last active request ends. Safe from any thread.
void idle_gate_foreground_begin(IdlePrewarmGate *g);
void idle_gate_foreground_end(IdlePrewarmGate *g);

// 1 when no foreground request is active and quiet_ms has elapsed since the
// last one ended (or since creation). 0 otherwise. Safe from any thread.
int idle_gate_open(IdlePrewarmGate *g);
// 1 while at least one foreground request is active.
int idle_gate_busy(IdlePrewarmGate *g);
// Milliseconds until the gate opens: 0 when open, -1 while a foreground
// request is active (the quiet countdown has not started yet).
long long idle_gate_remaining_ms(IdlePrewarmGate *g);

// Block a background thread until the gate opens. `wait_ms < 0` waits without
// a timeout; 0 polls once. Returns 1 when open, 0 on timeout or stop.
int idle_gate_wait(IdlePrewarmGate *g, long long wait_ms);
// Permanently close the gate and wake every waiter (wait() then returns 0).
void idle_gate_stop(IdlePrewarmGate *g);
int  idle_gate_stopped(IdlePrewarmGate *g);

#ifdef __cplusplus
}
#endif

#endif
