// test_manifest — the per-model kepler.json reader.
//
// A manifest decides which graph edges a pipeline binds, so a typo or a
// half-written file must be an error rather than a silent fall back to the
// built-in names: that is the difference between "the model is described
// wrong" and "the model works but ignores its description".
#include "manifest.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else printf("ok   %s\n", what);
}

static const char *write_tmp(const char *text) {
    static char path[256];
    snprintf(path, sizeof path, "/tmp/test_manifest_%d.json", (int)getpid());
    FILE *f = fopen(path, "w");
    if (!f) return NULL;
    fputs(text, f);
    fclose(f);
    return path;
}

int main(void) {
    char err[256] = "";

    // Missing files are not errors: most models do not need a manifest.
    KeplerManifest m;
    check(manifest_load(&m, "/nonexistent/kepler.json", err, sizeof err) == 1,
          "missing file reports 1");
    manifest_free(&m);

    const char *p = write_tmp(
        "{\n"
        "  \"kind\": \"tts\",\n"
        "  \"text_input\": \"text\",\n"
        "  \"mask_input\": \"mask\",\n"
        "  \"rate\": 22050,\n"
        "  \"speaker\": -1,\n"
        "  \"enabled\": true,\n"
        "  \"nested\": { \"a\": 1, \"b\": [1, 2, {\"c\": \"d\"}] },\n"
        "  \"escaped\": \"a\\\"b\\\\c\\u0434\",\n"
        "  \"audio_output\": \"wave\"\n"
        "}\n");
    check(p != NULL, "temp file written");
    check(manifest_load(&m, p, err, sizeof err) == 0, "flat object loads");
    check(!strcmp(manifest_get(&m, "kind"), "tts"), "string value");
    check(!strcmp(manifest_get(&m, "text_input"), "text"),
          "renamed text input");
    check(manifest_int(&m, "rate", 16000) == 22050, "integer value");
    check(manifest_int(&m, "speaker", 0) == -1, "negative integer");
    check(manifest_int(&m, "missing", 7) == 7, "default for a missing key");
    check(manifest_get(&m, "nested") == NULL, "nested object is not flattened");
    check(!strcmp(manifest_get(&m, "escaped"), "a\"b\\cд"),
          "escapes and \\u are decoded");
    check(manifest_int(&m, "enabled", 5) == 5, "bool is not an integer");
    manifest_free(&m);
    unlink(p);

    p = write_tmp("{ \"rate\": 16000, }");
    check(manifest_load(&m, p, err, sizeof err) == -1,
          "trailing comma is rejected");
    check(strstr(err, "malformed") != NULL, "error names the problem");
    manifest_free(&m);
    unlink(p);

    p = write_tmp("[1, 2, 3]");
    check(manifest_load(&m, p, err, sizeof err) == -1,
          "an array is not a manifest");
    manifest_free(&m);
    unlink(p);

    p = write_tmp("{\"text_input\": }");
    check(manifest_load(&m, p, err, sizeof err) == -1, "missing value rejected");
    manifest_free(&m);
    unlink(p);

    p = write_tmp("");
    check(manifest_load(&m, p, err, sizeof err) == -1, "empty file rejected");
    manifest_free(&m);
    unlink(p);

    printf(fails ? "test_manifest: %d failure(s)\n"
                 : "test_manifest: all checks passed\n", fails);
    return fails ? 1 : 0;
}
