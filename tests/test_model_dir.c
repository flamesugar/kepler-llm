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

static void mkdirs(const char *path) {
    char buf[1024];
    snprintf(buf, sizeof buf, "%s", path);
    for (char *p = buf + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(buf, 0755);
        *p = '/';
    }
    mkdir(buf, 0755);
}

static void touch_model(const char *dir, const char *name) {
    char p[1024];
    mkdirs(dir);
    snprintf(p, sizeof p, "%s/%s", dir, name);
    write_file(p, "x");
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

    // Installed-model discovery: historical names keep precedence, legacy
    // directories work without a manifest, and other subdirectories are
    // selected only by a matching kepler.json with an existing graph.
    char home[] = "/tmp/kepler-model-home-XXXXXX";
    if (!mkdtemp(home)) { printf("FAIL temp home\n"); return 1; }
    char *old_home = getenv("HOME");
    char *saved_home = old_home ? strdup(old_home) : NULL;
    setenv("HOME", home, 1);
    char base[1024], d1[1024], d2[1024], d3[1024];
    snprintf(base, sizeof base, "%s/.local/share/kepler/tts", home);
    mkdirs(base);
    const char *pref[] = { "ru_vits", "mms_rus", NULL };
    check(model_find_installed("tts", pref, "graph", "model.onnx", out, sizeof out) == 0 &&
          out[0] == 0, "discovery: no installed model yet");

    snprintf(d2, sizeof d2, "%s/mms_rus", base);
    touch_model(d2, "model.onnx");
    check(model_find_installed("tts", pref, "graph", "model.onnx", out, sizeof out) == 1 &&
          !strcmp(out, d2), "discovery: legacy preferred directory without manifest");

    snprintf(d1, sizeof d1, "%s/ru_vits", base);
    touch_model(d1, "model.onnx");
    check(model_find_installed("tts", pref, "graph", "model.onnx", out, sizeof out) == 1 &&
          !strcmp(out, d1), "discovery: preferred order beats lexicographic order");

    unlink(strcat(strcpy(p, d1), "/model.onnx"));
    unlink(strcat(strcpy(p, d2), "/model.onnx"));
    snprintf(d3, sizeof d3, "%s/extra", base);
    touch_model(d3, "model.onnx");
    snprintf(p, sizeof p, "%s/kepler.json", d3);
    write_file(p, "{\"kind\":\"tts\",\"family\":\"vits\"}\n");
    check(model_find_installed("tts", pref, "graph", "model.onnx", out, sizeof out) == 1 &&
          !strcmp(out, d3), "discovery: manifest-declared model outside preferred names");

    // Other directories are skipped unless kind/family/graph all resolve.
    snprintf(base, sizeof base, "%s/.local/share/kepler/asr", home);
    mkdirs(base);
    struct { const char *name, *json, *file; } cases[] = {
        { "0badkind", "{\"kind\":\"tts\",\"family\":\"gigaam\"}\n", "v4_ctc.int8.onnx" },
        { "1unknown", "{\"kind\":\"asr\",\"family\":\"nope\"}\n", "v4_ctc.int8.onnx" },
        { "2nograph", "{\"kind\":\"asr\",\"family\":\"gigaam\",\"graph\":\"missing.onnx\"}\n", "v4_ctc.int8.onnx" },
        { "3badjson", "{not json\n", "v4_ctc.int8.onnx" },
        { "a_valid", "{\"kind\":\"asr\",\"family\":\"gigaam\"}\n", "v4_ctc.int8.onnx" },
        { "b_valid", "{\"kind\":\"asr\",\"family\":\"gigaam\"}\n", "v4_ctc.int8.onnx" },
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char cd[1024];
        snprintf(cd, sizeof cd, "%s/%s", base, cases[i].name);
        touch_model(cd, cases[i].file);
        snprintf(p, sizeof p, "%s/kepler.json", cd);
        write_file(p, cases[i].json);
    }
    char want[1024];
    snprintf(want, sizeof want, "%s/a_valid", base);
    check(model_find_installed("asr", NULL, "graph", "v4_ctc.int8.onnx", out, sizeof out) == 1 &&
          !strcmp(out, want), "discovery: mismatch/broken/missing-graph skipped, lexical pick");

    // A kind directory that is itself the model wins over its children.
    snprintf(base, sizeof base, "%s/.local/share/kepler/vision", home);
    mkdirs(base);
    snprintf(p, sizeof p, "%s/kepler.json", base);
    write_file(p, "{\"kind\":\"vision\",\"family\":\"qwen3vl\"}\n");
    char vf[1024];
    snprintf(vf, sizeof vf, "%s/mmproj.gguf", base);
    write_file(vf, "x");
    check(model_find_installed("vision", NULL, "mmproj", "mmproj.gguf", out, sizeof out) == 1 &&
          !strcmp(out, base), "discovery: kind directory itself can be the model");

    if (saved_home) { setenv("HOME", saved_home, 1); free(saved_home); }
    else unsetenv("HOME");

    char cmd[1100];
    snprintf(cmd, sizeof cmd, "rm -rf '%s' '%s'", root, home);
    if (system(cmd)) { /* best effort */ }
    printf(fails ? "test_model_dir: %d failure(s)\n"
                 : "test_model_dir: all checks passed\n", fails);
    return fails ? 1 : 0;
}
