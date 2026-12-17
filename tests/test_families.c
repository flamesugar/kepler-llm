// test_families — the supported-family table stays honest.
//
// The table is small on purpose; the risk is not size but drift: an empty
// status, a duplicate, or a lookup that quietly matches the wrong kind would
// make the "explicit supported list" claim meaningless.
#include "families.h"

#include <stdio.h>
#include <string.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

int main(void) {
    int n = kllm_family_count();
    check(n > 0, "table is not empty");
    check(kllm_family_at(-1) == NULL && kllm_family_at(n) == NULL,
          "bounds are enforced");

    int dup = 0;
    for (int i = 0; i < n; i++) {
        const KllmFamily *f = kllm_family_at(i);
        check(f && f->kind && *f->kind, "kind is set");
        check(f && f->name && *f->name, "name is set");
        check(f && f->note && *f->note, "note is set");
        check(f && f->run && *f->run, "runner hint is set");
        check(f && f->status &&
              (!strcmp(f->status, "supported") ||
               !strcmp(f->status, "experimental")),
              "status is supported or experimental");
        for (int j = 0; j < i; j++) {
            const KllmFamily *g = kllm_family_at(j);
            if (g && f && !strcmp(g->kind, f->kind) && !strcmp(g->name, f->name))
                dup++;
        }
    }
    check(!dup, "no duplicate kind/name pair");

    const KllmFamily *q = kllm_family_find("llm", "qwen35");
    check(q && !strcmp(q->status, "supported"), "qwen35 is listed as supported");
    const KllmFamily *g4 = kllm_family_find("llm", "gemma4");
    check(g4 && !strcmp(g4->status, "experimental"), "gemma4 is listed as experimental");
    const KllmFamily *gv = kllm_family_find("vision", "gemma4v");
    check(gv && !strcmp(gv->status, "experimental"),
          "gemma4v is listed as an experimental vision family");
    const KllmFamily *ga = kllm_family_find("audio", "gemma4a");
    check(ga && !strcmp(ga->status, "experimental"),
          "gemma4a is listed as an experimental audio family");
    check(kllm_family_find("tts", "qwen35") == NULL,
          "lookup is kind-specific");
    check(kllm_family_find("llm", "no-such-family") == NULL,
          "unknown family is NULL");
    check(kllm_family_find(NULL, "qwen35") == NULL, "NULL kind is NULL");

    printf(fails ? "test_families: %d failure(s)\n"
                 : "test_families: all checks passed\n", fails);
    return fails ? 1 : 0;
}
