// engine_server.h — serve many concurrent clients over a pool of engine workers.
//
// This is the multi-user/agent-swarm layer above the single worker protocol.
// A server starts N worker processes (usually one per GPU or a replica set),
// loads the model once in each, and accepts connections on one Unix socket.
// Every connection gets its own session: KV cache, recurrent state and history
// are per client, while weights inside a worker are shared by its sessions.
// A worker connection is leased for the duration of one request, so requests
// from different clients run in parallel across workers and are serialized
// only within a worker.
//
// The front protocol is the engine protocol minus the commands that would
// change the server's model ownership (LOAD/FREE/SESSION_*/SNAP_SAVE/SNAP_LOAD
// are answered with an error). PING, ENCODE, PREFILL, PREFILL_AUTO, FEED,
// SAMPLE, GREEDY, PIECE, POS, IS_EOG, GENERATE/CANCEL, PARK and RESUME work as
// usual; the server rewrites request ids and routes each call to the worker
// that owns the session. This is concurrency, not yet compute batching: to put
// several sequences through one forward pass the engine would need batched
// attention/KV kernels.
#ifndef KEPLER_ENGINE_SERVER_H
#define KEPLER_ENGINE_SERVER_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *worker_exe;   // e.g. "tools/engine_worker"
    const char *model_path;   // loaded once per worker
    const char *socket_path;  // Unix socket the server binds (required)
    int n_workers;            // <= 0 => 1
    int max_sessions_per_worker;  // <= 0 => 8
    int n_ctx;                // <= 0 => model default
    uint64_t seed;
    int ready_timeout_ms;     // <= 0 => 20000
    int spread_devices;       // 1: pin worker i to CUDA device i % device_count
} EngineServerConfig;

typedef struct EngineServer EngineServer;

// Spawn the workers, load the model in each and start accepting clients.
// Returns NULL with a message in `err` on any startup failure; workers that
// were already started are stopped before returning.
EngineServer *engine_server_start(const EngineServerConfig *cfg,
                                  char *err, size_t errcap);

// Stop accepting, wake client threads, join them, stop every worker and
// unlink the socket. Returns 0 on success.
int engine_server_stop(EngineServer *s);

const char *engine_server_socket_path(const EngineServer *s);
int         engine_server_worker_count(const EngineServer *s);
int         engine_server_peak_sessions(const EngineServer *s);
int         engine_server_active_sessions(const EngineServer *s);
// Bit i is set when worker i has served at least one session.
unsigned    engine_server_workers_used(const EngineServer *s);
unsigned long engine_server_requests(const EngineServer *s);

#endif
