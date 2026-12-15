// pipelines.h — the registry of pipeline kinds: defaults and discovery.
//
// A pipeline kind is the name a manifest uses ("tts", "asr", "vision"). The
// adapter itself lives in its own file (tts.c, asr.c, vision.c); this table
// names only what every tool needs before the adapter is called: environment
// overrides, conventional file names and historical installed directories.
// Adding a kind means adding a record here and, if it has an ONNX graph, an
// adapter; a manifest or CLI argument naming an unlisted kind is an error,
// not a guess.
#ifndef KLLM_PIPELINES_H
#define KLLM_PIPELINES_H
#include <stddef.h>

typedef struct KllmPipelineKind {
    const char *kind;             // manifest "kind" and installed directory
    const char *tag;              // notice prefix ("tts:", "asr:", ...)
    const char *env_model;        // direct model/file override
    const char *env_manifest;     // explicit kepler.json override
    const char *env_backend;      // backend override (=0 / non-zero)
    const char *file_key;         // manifest key naming the model file
    const char *default_file;     // graph or mmproj file name
    const char *alt_file;         // second default graph name, or NULL
    const char *const *preferred; // NULL-terminated historical subdirs
} KllmPipelineKind;

int kllm_pipeline_count(void);
const KllmPipelineKind *kllm_pipeline_at(int i);

// Exact match of kind, or NULL.
const KllmPipelineKind *kllm_pipeline_find(const char *kind);

// Find an installed model for this kind under
// $HOME/.local/share/kepler/<kind> using model_find_installed() with the
// record's default and alternative file names. Returns 1 and writes the
// directory into out, or 0 when none is found (out is left empty).
int kllm_pipeline_find_installed(const KllmPipelineKind *k,
                                 char *out, size_t cap);

#endif
