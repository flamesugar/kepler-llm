// manifest.h — a tiny reader for the per-model kepler.json.
//
// A model directory can carry one flat JSON object that names its graph
// inputs, output, tokenizer profile and sample rate. That is what lets a new
// checkpoint of a known family be added as data instead of a code change:
// the pipeline reads the names from here, with the historical names as
// defaults. Nested values are skipped, so a manifest may grow sections that
// older engines ignore.
#ifndef KLLM_MANIFEST_H
#define KLLM_MANIFEST_H

#include <stddef.h>

typedef struct {
    char **key;
    char **val;      // scalars only: strings unescaped, numbers/bools as text
    int n, cap;
} KeplerManifest;

// 0 loaded, 1 no such file (not an error), -1 malformed.
int manifest_load(KeplerManifest *m, const char *path, char *err, size_t cap);

const char *manifest_get(const KeplerManifest *m, const char *key);
// Integer value, or `def` when absent/unparsable.
int manifest_int(const KeplerManifest *m, const char *key, int def);

void manifest_free(KeplerManifest *m);

#endif
