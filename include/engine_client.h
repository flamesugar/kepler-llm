// engine_client.h — synchronous client for the framed engine worker protocol.
//
// One EngineClient owns one connected socket to a worker (or to the worker
// side of a socketpair in tests). Calls are serialized: each function sends
// one request and waits for its reply, including a detailed error string when
// the worker reports ERPC_F_ERROR. This is the building block for the
// supervisor and for a future Runtime transport; it does not create threads
// or a second event loop.
#ifndef KEPLER_ENGINE_CLIENT_H
#define KEPLER_ENGINE_CLIENT_H

#include <stddef.h>
#include <stdint.h>
#include "sampler.h"
#ifndef ERPC_DEFAULT_SESSION
#define ERPC_DEFAULT_SESSION 1u
#endif

typedef struct EngineClient EngineClient;

typedef struct {
    int  n_ctx;
    int  n_vocab;
    int  gemma4;
    char backend[32];
} EcLoaded;

// Adopt an already-connected stream. On success the client owns `fd` (closing
// the client closes it). Returns NULL on allocation failure.
EngineClient *engine_client_new(int fd);

// Connect to a Unix-domain socket, retrying every 20 ms until `timeout_ms`
// elapses (a freshly spawned worker may not have bound the socket yet).
EngineClient *engine_client_connect(const char *path, int timeout_ms,
                                    char *err, size_t errcap);
void          engine_client_close(EngineClient *c);
// The underlying descriptor, for poll(2) based callers; -1 when closed.
int           engine_client_fd(const EngineClient *c);

// All calls return 0 on success and -1 on failure with a human-readable
// message in `err`. Server-side command errors leave the connection usable.
int engine_client_ping(EngineClient *c, char *err, size_t errcap);
int engine_client_load(EngineClient *c, const char *path, int n_ctx,
                       uint64_t seed, EcLoaded *info, char *err, size_t errcap);
int engine_client_free(EngineClient *c, char *err, size_t errcap);
int engine_client_reset(EngineClient *c, char *err, size_t errcap);
// On success *ids is malloc'ed with *n entries and must be freed by the caller.
int engine_client_encode(EngineClient *c, const char *text, int **ids, int *n,
                         char *err, size_t errcap);
int engine_client_prefill(EngineClient *c, const int *ids, int n,
                          char *err, size_t errcap);
int engine_client_feed(EngineClient *c, int id, char *err, size_t errcap);
int engine_client_greedy(EngineClient *c, int *tok, char *err, size_t errcap);
int engine_client_sample(EngineClient *c, const SampleParams *p, int *tok,
                         char *err, size_t errcap);
// Extra session on the loaded model (LOAD installs ERPC_DEFAULT_SESSION = 1;
// new ones get ids 2, 3, ...). `n_ctx` <= 0 means the model's context. On
// success *sid is the new id and *out_ctx its clamped context size.
int engine_client_session_new(EngineClient *c, int n_ctx, uint64_t seed,
                              int *sid, int *out_ctx,
                              char *err, size_t errcap);
// Make `sid` the session subsequent commands operate on; *pos/*out_ctx
// report that session's state.
int engine_client_session_use(EngineClient *c, int sid, int *pos, int *out_ctx,
                              char *err, size_t errcap);
int engine_client_session_free(EngineClient *c, int sid,
                               char *err, size_t errcap);

// Feed a prompt reusing the longest prefix available from the current session
// or any parked snapshot (restoring it when a parked one wins), then prefill
// only the remainder. *cached receives the reused token count, *pos the new
// session position.
int engine_client_prefill_auto(EngineClient *c, const int *ids, int n,
                               int *cached, int *pos,
                               char *err, size_t errcap);

// Named in-RAM snapshot of the current session (prefix-cache / parked-agent
// primitive). A later RESUME, in this or any other session of the same model,
// restores KV/recurrent state, logits and history.
int engine_client_park(EngineClient *c, const char *name,
                       char *err, size_t errcap);
int engine_client_resume(EngineClient *c, const char *name, int *pos,
                         int *out_ctx, char *err, size_t errcap);

// Raw UTF-8 bytes of one token piece, NUL-terminated in `buf`. Returns the
// piece length (which may exceed cap-1 when truncated) or -1 on error.
int engine_client_piece(EngineClient *c, int id, char *buf, size_t cap,
                        char *err, size_t errcap);
int engine_client_pos(EngineClient *c, int *pos, int *n_ctx,
                      char *err, size_t errcap);
int engine_client_is_eog(EngineClient *c, int id, int *is_eog,
                         char *err, size_t errcap);
// Stream up to max_new tokens from the current session state, feeding every
// emitted token back into the session. on_token is called for each token in
// order; returning non-zero asks the client to send CANCEL and drain the
// stream. On success returns 0, sets *generated to the number of tokens
// received and *cancelled to 1 when the worker ended the stream with
// CANCELLED (including when cancellation lost the race and generation
// finished normally: then *cancelled stays 0). on_token may be NULL.
typedef int (*EcTokenFn)(int token, void *ud);
int engine_client_generate(EngineClient *c, const SampleParams *p, int max_new,
                           int stop_on_eog, EcTokenFn on_token, void *ud,
                           int *generated, int *cancelled,
                           char *err, size_t errcap);

int engine_client_snapshot_save(EngineClient *c, const char *path,
                                char *err, size_t errcap);
// Restores the snapshot; on success *pos receives the restored length.
int engine_client_snapshot_load(EngineClient *c, const char *path, int *pos,
                                char *err, size_t errcap);

#endif
