// schedule_speak.h — spoken reminder delivery for `kepler schedule run` and
// `kepler daemon --speak`.
//
// Uses the native VITS engine and audio_output (no external TTS or shell).
// One-shot runs call schedule_speak_announce() directly; the daemon pushes
// fired reminders onto a bounded background queue so slow CPU synthesis and
// playback never block reminder ticks or systemd watchdog heartbeats.
#ifndef KEPLER_SCHEDULE_SPEAK_H
#define KEPLER_SCHEDULE_SPEAK_H

#include <stddef.h>

// Speech callback shape used by the queue and by AgentScheduleAnnounceFn.
// Returns 0 when the reminder was accepted/played, 1 when voice output is
// unavailable and 2 on failure (3 for cancellation on direct calls).
typedef int (*SchedSpeakFn)(const char *title, const char *message,
                            char *err, size_t errcap,
                            int (*cancel)(void *), void *cancel_ctx);

// Speak one reminder synchronously. Title and message are flattened as
// markdown and split into sentences like the chat voice. Returns:
//   0  announced (PCM written and playback closed)
//   1  voice output unavailable (TTS model or audio backend missing)
//   2  synthesis/playback failed (or nothing speakable)
//   3  cancelled via cancel()
// `err` receives a short reason on any nonzero return. `cancel` may be NULL.
int schedule_speak_announce(const char *title, const char *message,
                            char *err, size_t errcap,
                            int (*cancel)(void *), void *cancel_ctx);

// Announcement callback matching AgentScheduleAnnounceFn: returns 0 when
// accepted, 1 unavailable, 2 failed. Useful with agent_schedule_run_ex().
int schedule_speak_callback(const char *title, const char *message,
                            char *err, size_t errcap, void *ctx);

typedef struct SchedSpeakQueue SchedSpeakQueue;

// Create a background speech worker with room for `max_pending` reminders
// (0 picks a small default). Returns NULL on OOM/thread failure.
SchedSpeakQueue *schedule_speak_queue_new(int max_pending);

// Test seam: same as schedule_speak_queue_new() but runs `fn` instead of the
// native TTS engine for each queued reminder (NULL means the real engine).
// The worker still serializes jobs and honors cancellation.
SchedSpeakQueue *schedule_speak_queue_new_ex(int max_pending, SchedSpeakFn fn);

// Push one reminder for asynchronous playback. Returns 0 when queued, -1
// when the queue is full or shutting down.
int schedule_speak_queue_push(SchedSpeakQueue *q, const char *title,
                              const char *message);

// Number of queued or currently speaking reminders (for tests/diagnostics).
int schedule_speak_queue_pending(SchedSpeakQueue *q);

// Stop the worker, cancel an in-flight announcement and free the queue.
void schedule_speak_queue_free(SchedSpeakQueue *q);

// Callback that pushes into `q` (pass the queue as ctx).
int schedule_speak_queue_callback(const char *title, const char *message,
                                  char *err, size_t errcap, void *ctx);

#endif
