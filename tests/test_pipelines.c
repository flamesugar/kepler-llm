// test_pipelines — the pipeline-kind registry stays complete and honest.
//
// The table is what lets tools name a kind without repeating its env knobs,
// default file names and historical install directories. Drift shows up as a
// duplicate kind, an empty field, a kind missing from the family table, or a
// wrapper that no longer passes the registered defaults through.
#include "pipelines.h"

#include "families.h"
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

int main(void) {
    int n = kllm_pipeline_count();
    check(n > 0, "registry is not empty");
    check(kllm_pipeline_at(-1) == NULL && kllm_pipeline_at(n) == NULL,
          "bounds are enforced");
    check(kllm_pipeline_find(NULL) == NULL &&
          kllm_pipeline_find("") == NULL &&
          kllm_pipeline_find("no-such-kind") == NULL,
          "unknown kinds are NULL");

    int dup = 0;
    for (int i = 0; i < n; i++) {
        const KllmPipelineKind *k = kllm_pipeline_at(i);
        check(k && k->kind && *k->kind, "kind is set");
        check(k && k->tag && *k->tag, "tag is set");
        check(k && k->env_model && *k->env_model, "model env override is set");
        check(k && k->env_manifest && *k->env_manifest,
              "manifest env override is set");
        check(k && k->env_backend && *k->env_backend,
              "backend env override is set");
        check(k && k->file_key && *k->file_key,
              "manifest file key is set");
        check(k && k->default_file && *k->default_file,
              "default file name is set");
        check(k && kllm_pipeline_find(k->kind) == k,
              "lookup finds the same record");
        for (int j = 0; j < i; j++) {
            const KllmPipelineKind *g = kllm_pipeline_at(j);
            if (!g || !k) continue;
            if (!strcmp(g->kind, k->kind)) dup++;
            if (!strcmp(g->env_model, k->env_model) ||
                !strcmp(g->env_manifest, k->env_manifest) ||
                !strcmp(g->env_backend, k->env_backend)) dup++;
        }
        // Every pipeline kind is a family namespace too; tools/list rely on
        // the two tables agreeing on the set of kinds.
        int seen = 0;
        for (int f = 0; f < kllm_family_count(); f++) {
            const KllmFamily *fam = kllm_family_at(f);
            if (fam && k && !strcmp(fam->kind, k->kind)) seen = 1;
        }
        check(seen, "every pipeline kind appears in the family table");
    }
    check(!dup, "kinds and env overrides are unique");

    const KllmPipelineKind *tts = kllm_pipeline_find("tts");
    const KllmPipelineKind *asr = kllm_pipeline_find("asr");
    const KllmPipelineKind *vis = kllm_pipeline_find("vision");
    const KllmPipelineKind *aud = kllm_pipeline_find("audio");
    check(tts && asr && vis && aud, "tts, asr, vision and audio are registered");
    check(tts && !strcmp(tts->env_model, "KEPLER_TTS_ONNX") &&
          !strcmp(tts->file_key, "graph") &&
          !strcmp(tts->default_file, "model.onnx") &&
          tts->alt_file && !strcmp(tts->alt_file, "model_zero.onnx"),
          "tts defaults match the documented historical names");
    check(asr && !strcmp(asr->env_model, "KEPLER_ASR_ONNX") &&
          !strcmp(asr->file_key, "graph") &&
          !strcmp(asr->default_file, "v4_ctc.int8.onnx") && !asr->alt_file,
          "asr defaults match the documented historical names");
    check(vis && !strcmp(vis->env_model, "KEPLER_VISION_MMPROJ") &&
          !strcmp(vis->file_key, "mmproj") &&
          !strcmp(vis->default_file, "mmproj.gguf") && !vis->alt_file,
          "vision defaults match the documented historical names");
    check(aud && !strcmp(aud->env_model, "KEPLER_AUDIO_MMPROJ") &&
          !strcmp(aud->file_key, "mmproj") &&
          !strcmp(aud->default_file, "mmproj.gguf") && !aud->alt_file,
          "audio defaults match the documented historical names");

    // Installed discovery runs through the record: a manifest-declared
    // directory outside historical names is found, a broken one is skipped.
    char home[] = "/tmp/kepler-pipelines-home-XXXXXX";
    if (!mkdtemp(home)) { printf("FAIL temp home\n"); return 1; }
    char *old_home = getenv("HOME");
    char *saved = old_home ? strdup(old_home) : NULL;
    setenv("HOME", home, 1);

    char base[1024], d[1024], p[1024], out[1024];
    snprintf(base, sizeof base, "%s/.local/share/kepler/vision", home);
    mkdirs(base);
    snprintf(d, sizeof d, "%s/custom", base);
    mkdirs(d);
    snprintf(p, sizeof p, "%s/kepler.json", d);
    write_file(p, "{\"kind\":\"vision\",\"family\":\"qwen3vl\","
                  "\"mmproj\":\"proj.gguf\"}\n");
    check(kllm_pipeline_find_installed(vis, out, sizeof out) == 0 &&
          out[0] == 0, "discovery: missing mmproj is skipped");
    snprintf(p, sizeof p, "%s/proj.gguf", d);
    write_file(p, "x");
    check(kllm_pipeline_find_installed(vis, out, sizeof out) == 1 &&
          !strcmp(out, d), "discovery: vision uses the registered mmproj name");
    check(kllm_pipeline_find_installed(NULL, out, sizeof out) == 0 &&
          out[0] == 0, "discovery: NULL record finds nothing");

    if (saved) { setenv("HOME", saved, 1); free(saved); }
    else unsetenv("HOME");

    char cmd[1100];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", home);
    if (system(cmd)) { /* best effort */ }
    printf(fails ? "test_pipelines: %d failure(s)\n"
                 : "test_pipelines: all checks passed\n", fails);
    return fails ? 1 : 0;
}
