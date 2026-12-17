// engine_worker.h — server side of the framed engine protocol.
#ifndef KEPLER_ENGINE_WORKER_H
#define KEPLER_ENGINE_WORKER_H

#include <stddef.h>

// Serve engine commands on an already-connected byte stream until the peer
// closes it. One Runtime (one model/session) is owned by the call. Returns 0
// on a clean EOF and -1 on a transport/protocol failure described in `err`.
int engine_worker_serve(int fd, char *err, size_t errcap);

#endif
