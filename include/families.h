// families.h — the explicit list of model families the engine knows.
//
// Breadth is architectural, but support is a list, not a claim: each entry
// names a pipeline kind, a family and a status. "supported" means there is a
// golden/behavioural check and a speed measurement on a real model;
// "experimental" means it runs but without that guarantee. A manifest may
// name a family; an unknown one is reported instead of being silently
// treated as known. This table is the place to add a family before adding
// code for it, so tools and docs can agree on what is supported.
#ifndef KLLM_FAMILIES_H
#define KLLM_FAMILIES_H

typedef struct {
    const char *kind;    // "llm", "tts", "asr", "vision"
    const char *name;    // "qwen35", "vits", "gigaam", "qwen3vl"
    const char *status;  // "supported" or "experimental"
    const char *note;    // one line: graph family, layout, caveat
    const char *run;     // how to run a model of this family, one line
} KllmFamily;

int kllm_family_count(void);
const KllmFamily *kllm_family_at(int i);

// Exact match of kind and name, or NULL.
const KllmFamily *kllm_family_find(const char *kind, const char *name);

#endif
