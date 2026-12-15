// test_pipeline — the shared ONNX pipeline resolution rules.
//
// TTS and ASR both go through pipeline_resolve before opening a graph, so the
// directory/file/manifest/default-graph matrix is tested once here: a new
// checkpoint must be addable by putting kepler.json beside it, and a wrong
// kind or a missing graph must fail before any model bytes are touched.
#include "pipeline.h"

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

static void put_file(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f) { printf("FAIL create %s\n", path); fails++; return; }
    fputs(text, f);
    fclose(f);
}

static int contains(const char *s, const char *sub) {
    return s && strstr(s, sub) != NULL;
}

int main(void) {
    char td[] = "/tmp/test_pipeline_XXXXXX";
    if (!mkdtemp(td)) { printf("FAIL mkdtemp\n"); return 1; }
    char dir[512], q[512], want[512], err[256];
    OnnxPipeline pl;

    // 1. Directory with a manifest naming a custom graph file.
    snprintf(dir, sizeof dir, "%s/a", td);
    mkdir(dir, 0700);
    snprintf(q, sizeof q, "%s/kepler.json", dir);
    put_file(q, "{\"kind\":\"tts\",\"graph\":\"voice.onnx\"}\n");
    snprintf(q, sizeof q, "%s/voice.onnx", dir);
    put_file(q, "x");
    int rc = pipeline_resolve(&pl, "tts", dir, NULL, "model.onnx", "model_zero.onnx",
                              err, sizeof err);
    snprintf(want, sizeof want, "%s/voice.onnx", dir);
    check(rc == 0 && !strcmp(pl.graph, want) && !strcmp(pl.root, dir),
          "directory manifest graph wins over defaults");
    check(!strcmp(manifest_get(&pl.mf, "kind"), "tts"),
          "manifest stays open for the adapter");
    pipeline_close(&pl);
    check(pl.mf.n == 0 && !pl.model && !pl.exec && !pl.graph[0],
          "close zeroes the pipeline");

    // 2. No manifest: the first default that exists wins, else the second.
    snprintf(dir, sizeof dir, "%s/b", td);
    mkdir(dir, 0700);
    snprintf(q, sizeof q, "%s/model.onnx", dir);
    put_file(q, "x");
    rc = pipeline_resolve(&pl, "tts", dir, NULL, "model.onnx", "model_zero.onnx",
                          err, sizeof err);
    snprintf(want, sizeof want, "%s/model.onnx", dir);
    check(rc == 0 && !strcmp(pl.graph, want),
          "directory without manifest picks the first default");
    pipeline_close(&pl);

    snprintf(dir, sizeof dir, "%s/c", td);
    mkdir(dir, 0700);
    snprintf(q, sizeof q, "%s/model_zero.onnx", dir);
    put_file(q, "x");
    rc = pipeline_resolve(&pl, "tts", dir, NULL, "model.onnx", "model_zero.onnx",
                          err, sizeof err);
    snprintf(want, sizeof want, "%s/model_zero.onnx", dir);
    check(rc == 0 && !strcmp(pl.graph, want),
          "directory falls back to the second default graph");
    pipeline_close(&pl);

    // 3. A file argument is used as is; a sibling manifest is still checked.
    snprintf(dir, sizeof dir, "%s/f", td);
    mkdir(dir, 0700);
    snprintf(q, sizeof q, "%s/file.onnx", dir);
    put_file(q, "x");
    snprintf(want, sizeof want, "%s/file.onnx", dir);
    char mf[512];
    snprintf(mf, sizeof mf, "%s/kepler.json", dir);
    put_file(mf, "{\"kind\":\"asr\"}\n");
    rc = pipeline_resolve(&pl, "tts", want, NULL, "model.onnx", NULL,
                          err, sizeof err);
    check(rc < 0 && contains(err, "manifest kind 'asr', expected 'tts'"),
          "file with a foreign manifest kind is rejected");
    unlink(mf);
    rc = pipeline_resolve(&pl, "tts", want, NULL, "model.onnx", NULL,
                          err, sizeof err);
    check(rc == 0 && !strcmp(pl.graph, want), "file argument is used as is");
    pipeline_close(&pl);

    // 4. Missing graph fails in resolve, naming the expected path.
    snprintf(want, sizeof want, "%s/missing.onnx", td);
    rc = pipeline_resolve(&pl, "asr", want, NULL, "v4_ctc.int8.onnx", NULL,
                          err, sizeof err);
    check(rc < 0 && contains(err, "asr: no model at") &&
          contains(err, "missing.onnx"), "missing graph is a resolve error");
    pipeline_close(&pl);

    // 5. The env override selects the manifest path.
    snprintf(dir, sizeof dir, "%s/d", td);
    mkdir(dir, 0700);
    snprintf(q, sizeof q, "%s/other.json", dir);
    put_file(q, "{\"kind\":\"tts\",\"graph\":\"m.onnx\"}\n");
    snprintf(q, sizeof q, "%s/m.onnx", dir);
    put_file(q, "x");
    char envp[512];
    snprintf(envp, sizeof envp, "%s/other.json", dir);
    setenv("KLLM_TEST_PIPE_MANIFEST", envp, 1);
    rc = pipeline_resolve(&pl, "tts", dir, "KLLM_TEST_PIPE_MANIFEST",
                          "model.onnx", "model_zero.onnx", err, sizeof err);
    snprintf(want, sizeof want, "%s/m.onnx", dir);
    check(rc == 0 && !strcmp(pl.graph, want), "env manifest override applies");
    pipeline_close(&pl);
    unsetenv("KLLM_TEST_PIPE_MANIFEST");

    // 6. Malformed manifest is an error, not a fallback.
    snprintf(q, sizeof q, "%s/e.json", td);
    put_file(q, "{not json");
    snprintf(envp, sizeof envp, "%s/e.json", td);
    setenv("KLLM_TEST_PIPE_MANIFEST", envp, 1);
    rc = pipeline_resolve(&pl, "tts", dir, "KLLM_TEST_PIPE_MANIFEST",
                          "model.onnx", NULL, err, sizeof err);
    check(rc < 0 && err[0], "malformed manifest is rejected");
    pipeline_close(&pl);
    unsetenv("KLLM_TEST_PIPE_MANIFEST");

    // 7. The registry supplies the same defaults without repeating them at
    // every adapter, and an unlisted kind fails before any file is touched.
    snprintf(dir, sizeof dir, "%s/g", td);
    mkdir(dir, 0700);
    snprintf(q, sizeof q, "%s/model_zero.onnx", dir);
    put_file(q, "x");
    rc = pipeline_resolve_kind(&pl, "tts", dir, err, sizeof err);
    snprintf(want, sizeof want, "%s/model_zero.onnx", dir);
    check(rc == 0 && !strcmp(pl.graph, want),
          "registered tts defaults pick the second graph");
    pipeline_close(&pl);

    snprintf(dir, sizeof dir, "%s/h", td);
    mkdir(dir, 0700);
    snprintf(q, sizeof q, "%s/v4_ctc.int8.onnx", dir);
    put_file(q, "x");
    rc = pipeline_resolve_kind(&pl, "asr", dir, err, sizeof err);
    snprintf(want, sizeof want, "%s/v4_ctc.int8.onnx", dir);
    check(rc == 0 && !strcmp(pl.graph, want),
          "registered asr defaults pick v4_ctc.int8.onnx");
    pipeline_close(&pl);

    rc = pipeline_resolve_kind(&pl, "no-such-kind", dir, err, sizeof err);
    check(rc < 0 && contains(err, "unknown pipeline kind 'no-such-kind'"),
          "unknown pipeline kind is an explicit error");
    rc = pipeline_open_kind(&pl, "no-such-kind", err, sizeof err);
    check(rc < 0 && contains(err, "unknown pipeline kind 'no-such-kind'"),
          "unknown pipeline kind is an error when opening");

    char cmd[600];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", td);
    if (system(cmd) != 0) { printf("FAIL cleanup\n"); fails++; }
    printf(fails ? "test_pipeline: %d failure(s)\n"
                 : "test_pipeline: all checks passed\n", fails);
    return fails ? 1 : 0;
}
