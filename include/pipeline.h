// pipeline.h — the shared ONNX pipeline wrapper: manifest, graph, executor.
//
// TTS and ASR are thin adapters around the same ONNX interpreter. Everything
// up to the first `ox_set_input` is structural and lives here: resolve the
// model directory or file, load and kind-check its kepler.json, pick the
// graph, open the executor and apply the pipeline's backend override. The
// adapter only names its manifest edges, tokenizer and decoder.
#ifndef KLLM_PIPELINE_H
#define KLLM_PIPELINE_H

#include <stddef.h>

#include "manifest.h"
#include "onnx.h"
#include "onnx_exec.h"

#define PIPELINE_PATH 512

typedef struct OnnxPipeline {
    KeplerManifest mf;              // stays open for the adapter's edge names
    char root[PIPELINE_PATH];       // directory side files resolve against
    char graph[PIPELINE_PATH];      // resolved graph file
    OnnxModel *model;
    OnnxExec *exec;
    size_t dev_base;                // ONNX device pool before this engine ran
} OnnxPipeline;

// Resolve a model argument for `kind` ("tts", "asr", ...): load the manifest
// (env_manifest overrides the default path), check its kind, and fill root and
// graph. A directory uses the manifest's "graph" or the first existing of
// default_graph / default_graph2; a file path is used as is. The manifest
// stays loaded in p->mf until pipeline_close. Returns 0 on success, -1 with
// err filled otherwise.
int pipeline_resolve(OnnxPipeline *p, const char *kind, const char *model_arg,
                     const char *env_manifest,
                     const char *default_graph, const char *default_graph2,
                     char *err, size_t cap);

// Same, using the registered defaults for `kind` (env manifest, conventional
// graph names). An unlisted kind is an error.
int pipeline_resolve_kind(OnnxPipeline *p, const char *kind,
                          const char *model_arg,
                          char *err, size_t cap);

// Open p->graph and create the executor. env_offload names the pipeline's
// backend override variable, tag the pipeline in its stderr notice. Tracks
// the device peak and records dev_base. On failure everything is released
// and -1 is returned; pipeline_close is still safe afterwards.
int pipeline_open(OnnxPipeline *p, const char *env_offload, const char *tag,
                  char *err, size_t cap);

// Same, using the registered backend override variable and tag for `kind`.
int pipeline_open_kind(OnnxPipeline *p, const char *kind,
                       char *err, size_t cap);

// Open p->graph on the CPU path only (ignores backend overrides). Used for
// small per-token helper graphs that should stay host-resident.
int pipeline_open_cpu(OnnxPipeline *p, char *err, size_t cap);

// Release the executor, graph and manifest; safe on a zeroed or partially
// opened pipeline. The struct is zeroed so a second call is a no-op.
void pipeline_close(OnnxPipeline *p);

#endif
