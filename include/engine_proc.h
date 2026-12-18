// engine_proc.h — spawn and stop a local engine worker process.
//
// The supervisor gets a connected EngineClient and a pid: the child inherits
// one end of a socketpair and serves the framed protocol on it. No socket file
// is created, so a crashed or stale worker cannot block the next start. Fork
// must happen before the parent creates its CUDA context; the child execs the
// worker binary, so the parent's memory and GPU state are not copied into it.
#ifndef KEPLER_ENGINE_PROC_H
#define KEPLER_ENGINE_PROC_H

#include <stddef.h>
#include <sys/types.h>
#include "engine_client.h"

typedef struct {
    pid_t         pid;
    EngineClient *client;
} EngineProc;

// Start `worker_exe --fd 3` with a fresh socketpair and wait until it answers
// PING (or fails). Returns NULL with `err` set on exec/startup failure; the
// child is reaped in that case.
EngineProc *engine_proc_spawn(const char *worker_exe, int ready_timeout_ms,
                              char *err, size_t errcap);
// Same, but the worker is pinned to CUDA device `device` (KLLM_DEVICE in the
// child). `device < 0` inherits the parent environment except the placement
// variables owned by the supervisor (KLLM_DEVICES/KLLM_SPLIT).
EngineProc *engine_proc_spawn_dev(const char *worker_exe, int device,
                                  int ready_timeout_ms,
                                  char *err, size_t errcap);
// Full placement control for a layer-split worker group. When `devices` is
// non-NULL the child gets KLLM_DEVICES (and KLLM_SPLIT if `split` is set)
// instead of KLLM_DEVICE, so one worker can span several GPUs. Passing NULL
// for both keeps the single-device behaviour of engine_proc_spawn_dev().
EngineProc *engine_proc_spawn_cfg(const char *worker_exe, int device,
                                  const char *devices, const char *split,
                                  int ready_timeout_ms,
                                  char *err, size_t errcap);

// Close the client and wait for the worker to exit, escalating to SIGTERM and
// SIGKILL after the grace periods. Returns 0 when the child exited (any code),
// -1 if it could not be reaped.
int engine_proc_stop(EngineProc *p, int grace_ms);

// Free the handle without touching the process (used after it already died).
void engine_proc_free(EngineProc *p);

#endif
