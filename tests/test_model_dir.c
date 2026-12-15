// test_model_dir — the shared rules for locating model files and manifests.
//
// TTS, ASR and vision used to carry their own copy of "sibling path" and
// "manifest kind" logic, which is how one pipeline ends up resolving a side
// file relative to the model directory and another relative to the cwd. These
// checks pin the shared rule, including the awkward cases (absolute names,
// a file in the cwd, a manifest override).
#include "model_dir.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static void write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    if (f) { fputs(text, f); fclose(f); }
}

int main(void) {
    char root[] = "/tmp/kepler-model-dir-XXXXXX";
    if (!mkdtemp(root)) { printf("FAIL temp dir\n"); return 1; }

    char p[1024], out[1024], out2[1024];
    snprintf(p, sizeof p, "%s/m.onnx", root);
    write_file(p, "x");

    check(model_is_dir(root), "a directory is a directory");
    check(!model_is_dir(p), "a file is not a directory");
    check(!model_is_dir("/no/such/path"), "a missing path is not a directory");

    model_manifest_path(root, NULL, out, sizeof out);
    snprintf(out2, sizeof out2, "%s/kepler.json", root);
    check(!strcmp(out, out2), "directory manifest is DIR/kepler.json");

    model_manifest_path(p, NULL, out, sizeof out);
    check(!strcmp(out, out2), "file manifest is its sibling");

    model_manifest_path("m.onnx", NULL, out, sizeof out);
    check(!strcmp(out, "./kepler.json"), "bare file manifest is in the cwd");

    setenv("KLLM_TEST_MANIFEST", "/tmp/custom.json", 1);
    model_manifest_path(p, "KLLM_TEST_MANIFEST", out, sizeof out);
    check(!strcmp(out, "/tmp/custom.json"), "env override wins");
    unsetenv("KLLM_TEST_MANIFEST");

    model_root_dir(root, out, sizeof out);
    check(!strcmp(out, root), "a directory is its own root");
    model_root_dir(p, out, sizeof out);
    check(!strcmp(out, root), "a file's root is its parent");
    model_root_dir("m.onnx", out, sizeof out);
    check(!strcmp(out, "."), "a bare file's root is the cwd");

    model_side_path(root, "vocab.json", out, sizeof out);
    snprintf(out2, sizeof out2, "%s/vocab.json", root);
    check(!strcmp(out, out2), "side file in a model directory");

    model_side_path(p, "vocab.json", out, sizeof out);
    check(!strcmp(out, out2), "side file next to a model file");

    model_side_path(p, "/abs/vocab.json", out, sizeof out);
    check(!strcmp(out, "/abs/vocab.json"), "absolute side file is kept");

    model_side_path("m.onnx", "vocab.json", out, sizeof out);
    check(!strcmp(out, "./vocab.json"), "bare model keeps side file in the cwd");

    // Kind validation.
    snprintf(p, sizeof p, "%s/kepler.json", root);
    char err[256];
    KeplerManifest mf;

    write_file(p, "{\"kind\":\"tts\",\"family\":\"vits\"}\n");
    check(manifest_load(&mf, p, err, sizeof err) == 0, "manifest loads");
    check(model_check_manifest(p, &mf, "tts", err, sizeof err) == 0,
          "matching kind is accepted");
    check(model_check_manifest(p, &mf, "asr", err, sizeof err) < 0,
          "a different kind is refused");
    check(strstr(err, "expected 'asr'") != NULL,
          "kind error names the expected kind");
    manifest_free(&mf);

    write_file(p, "{\"kind\":\"tts\",\"family\":\"unknown\"}\n");
    check(manifest_load(&mf, p, err, sizeof err) == 0, "family manifest loads");
    check(model_check_manifest(p, &mf, "tts", err, sizeof err) == 0,
          "an unknown family only warns");
    manifest_free(&mf);

    write_file(p, "{}\n");
    check(manifest_load(&mf, p, err, sizeof err) == 0, "empty manifest loads");
    check(model_check_manifest(p, &mf, "vision", err, sizeof err) == 0,
          "a missing kind is accepted");
    manifest_free(&mf);

    char cmd[1100];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    if (system(cmd)) { /* best effort */ }
    printf(fails ? "test_model_dir: %d failure(s)\n"
                 : "test_model_dir: all checks passed\n", fails);
    return fails ? 1 : 0;
}
