// chat_engine.h — use the resident kepler engine as the LLM for chat.
//
// `kepler serve` owns the model and the VRAM; chat becomes a client over the
// same llama.cpp-style endpoints as a remote engine, after asking the local
// engine to load the requested GGUF. These helpers only handle discovery,
// model-path validation and the load request.
#ifndef KEPLER_CHAT_ENGINE_H
#define KEPLER_CHAT_ENGINE_H

#include <stddef.h>

// Port of a running local engine, or 0 when none is registered / answering.
// `model_dir` receives the engine's configured model directory (empty when
// unknown). KEPLER_ENGINE_PORT overrides the registry lookup.
int chat_engine_running(char *model_dir, size_t md_cap);

// True when `path` can be resolved by the engine: a bare model name, or a
// path that resolves inside `model_dir`. An empty model_dir rejects paths.
int chat_engine_model_ok(const char *path, const char *model_dir);

// POST /api/kepler/load for `model` (and optional ctx > 0). Blocks until the
// engine reports the model ready. On success `resolved` receives the absolute
// GGUF path reported by the engine (callers should record it as the session
// model identity). Returns 0 on success, -1 with a message in err on failure.
int chat_engine_load(int port, const char *model, int ctx,
                     char *resolved, size_t resolved_cap,
                     char *err, size_t errcap);

// GET /api/kepler/status; copies the JSON document into `resp`. Returns 0
// when the engine answered 200, -1 otherwise.
int chat_engine_status(int port, char *resp, size_t cap);

// POST /api/kepler/unload: drop the resident model but keep the engine up.
// `model` may be NULL/empty to unload whatever is loaded.
int chat_engine_unload(int port, const char *model, char *err, size_t errcap);

// POST /api/kepler/default: change the model an empty request resolves to.
int chat_engine_set_default(int port, const char *model, char *name,
                            size_t name_cap, char *err, size_t errcap);

#endif
