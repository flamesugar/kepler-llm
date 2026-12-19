// model_dir.h — shared rules for finding a model's files and manifest.
//
// Every pipeline (LLM aside) takes either a model directory or a model file
// plus a flat kepler.json. The three adapters used to carry their own copy of
// the same path joining and kind checking, which drifted: an env override
// worked in one pipeline and not another, and a relative side file could mean
// two different directories. These helpers are the one place for that rule.
#ifndef KLLM_MODEL_DIR_H
#define KLLM_MODEL_DIR_H
#include <stddef.h>
#include "manifest.h"

// One GGUF file found in a model directory.
typedef struct {
    char name[256];              // filename without the .gguf suffix
    char path[1024];
    unsigned long long size;
} ModelEntry;

// Scan `dir` for *.gguf files and write up to `max` entries sorted by name.
// Returns the number of entries written; 0 when the directory is unreadable.
int model_scan_dir(const char *dir, ModelEntry *out, int max);

// Model name for a .gguf path: the file's base name without the suffix.
void model_name_of_path(const char *path, char *out, size_t cap);

// 1 when path exists and is a directory.
int model_is_dir(const char *path);

// 1 when path exists (file or directory, following symlinks).
int model_exists(const char *path);

// Manifest path for a model file or directory: the env override when set,
// otherwise DIR/kepler.json or the model file's sibling kepler.json. Never
// returns NULL; writes into `out`.
const char *model_manifest_path(const char *path, const char *env_name,
                                char *out, size_t cap);

// Directory that side files are resolved against: the model directory
// itself, or the parent directory of a model file. Writes into `out`.
void model_root_dir(const char *path, char *out, size_t cap);

// Path of a file named by a manifest. An absolute name is copied as-is; a
// relative name is joined with the model's directory (or, for a model file,
// its parent directory; no slash means the current directory). Never returns
// NULL; writes into `out`.
const char *model_side_path(const char *model, const char *name,
                            char *out, size_t cap);

// Find an installed model directory of `kind` under $HOME/.local/share/kepler/<kind>.
// `preferred` is a NULL-terminated list of historical subdirectory names (for
// example "ru_vits", "mms_rus"); each is tried in order and may be a legacy
// install without kepler.json when `default_graph` exists inside it. Other
// immediate subdirectories are then visited in lexicographic order, but only
// when their kepler.json names this kind, a known family (if set) and an
// existing model file (`file_key` names the manifest key, "graph" or
// "mmproj"; when absent the key defaults to `default_graph`). Returns 1 and
// writes the directory into out, or 0 when no candidate is found (out is left
// empty). `preferred` may be NULL.
int model_find_installed(const char *kind, const char *const *preferred,
                         const char *file_key, const char *default_graph,
                         char *out, size_t cap);

// Check a loaded manifest against the pipeline kind. A missing kind is fine:
// directories written before manifests existed keep working. A different
// kind is a hard error. An unknown family only warns, because it may be a
// newer checkpoint of a family this build does not list yet.
// 0 on success, -1 on error (err filled).
int model_check_manifest(const char *manifest_path, const KeplerManifest *m,
                         const char *kind, char *err, size_t cap);

#endif
