// test_voice_cli — `kepler voice status|list|check|pull` against the built
// manager binary. No model is loaded: discovery and file checks only, with
// isolated HOME directories and a local file:// mirror for pull.
#define _GNU_SOURCE
#include <ftw.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-64s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

#pragma GCC diagnostic ignored "-Wunused-result"
static char *run(const char *fmt, ...) {
    char cmd[8192];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(cmd, sizeof cmd, fmt, ap);
    va_end(ap);
    char full[9000];
    snprintf(full, sizeof full, "%s 2>&1", cmd);
    FILE *p = popen(full, "r");
    if (!p) return NULL;
    char *buf = NULL;
    size_t cap = 0, len = 0;
    char chunk[2048];
    size_t n;
    while ((n = fread(chunk, 1, sizeof chunk, p)) > 0) {
        if (len + n + 1 > cap) {
            size_t nc = cap ? cap * 2 : 4096;
            while (nc < len + n + 1) nc *= 2;
            char *nb = realloc(buf, nc);
            if (!nb) break;
            buf = nb;
            cap = nc;
        }
        memcpy(buf + len, chunk, n);
        len += n;
    }
    int st = pclose(p);
    int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    if (!buf) { buf = malloc(1); if (!buf) return NULL; }
    buf[len] = 0;
    // Prefix the exit code as "N:" so callers can check both output and code.
    char *out = malloc(len + 16);
    if (!out) { free(buf); return NULL; }
    snprintf(out, len + 16, "%d:%s", rc, buf);
    free(buf);
    return out;
}

static int out_rc(const char *out) {
    return out ? atoi(out) : -1;
}

static const char *out_body(const char *out) {
    if (!out) return "";
    const char *c = strchr(out, ':');
    return c ? c + 1 : out;
}

static int mkdir_p(const char *path) {
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0755) != 0 && access(tmp, F_OK) != 0) return -1;
        *p = '/';
    }
    if (mkdir(tmp, 0755) != 0 && access(tmp, F_OK) != 0) return -1;
    return 0;
}

static int write_file(const char *path, const char *data) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t n = strlen(data);
    int ok = fwrite(data, 1, n, f) == n;
    if (fclose(f) != 0) ok = 0;
    return ok ? 0 : -1;
}

// tmpfs rejects truncate(2) creation of a missing file in some kernels; create
// the file normally and size it with ftruncate so the mirror stays sparse.
static int make_sparse(const char *path, unsigned long long bytes) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = ftruncate(fileno(f), (off_t)bytes) == 0;
    if (fclose(f) != 0) ok = 0;
    return ok ? 0 : -1;
}

static unsigned long long file_size(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) return ~0ULL;
    return (unsigned long long)st.st_size;
}

static int rm_cb(const char *p, const struct stat *st, int flag, struct FTW *f) {
    (void)st; (void)flag; (void)f;
    return remove(p);
}

static void rm_tree(const char *path) {
    nftw(path, rm_cb, 16, FTW_DEPTH | FTW_PHYS);
}

int main(void) {
    const char *bin = getenv("KLLM_KEPLER_BIN");
    if (!bin) bin = "./tools/kepler";
    char root[] = "/tmp/kvoice-XXXXXX";
    if (!mkdtemp(root)) { fprintf(stderr, "test_voice_cli: mkdtemp failed\n"); return 1; }
    char empty_home[PATH_MAX], fix_home[PATH_MAX], pull_home[PATH_MAX];
    char mirror[PATH_MAX], badmirror[PATH_MAX];
    snprintf(empty_home, sizeof empty_home, "%s/empty", root);
    snprintf(fix_home, sizeof fix_home, "%s/fix", root);
    snprintf(pull_home, sizeof pull_home, "%s/pull", root);
    snprintf(mirror, sizeof mirror, "%s/mirror", root);
    snprintf(badmirror, sizeof badmirror, "%s/badmirror", root);
    mkdir_p(empty_home);
    mkdir_p(fix_home);
    mkdir_p(pull_home);

    // Keep the user's voice environment out of the isolated homes.
    unsetenv("KEPLER_TTS_ONNX");
    unsetenv("KEPLER_TTS_VOCAB");
    unsetenv("KEPLER_TTS_CONFIG");
    unsetenv("KEPLER_TTS_MANIFEST");
    unsetenv("KEPLER_TTS_SPEAKER");
    unsetenv("KEPLER_ASR_ONNX");
    unsetenv("KEPLER_ASR_VOCAB");
    unsetenv("KEPLER_ASR_MEL");
    unsetenv("KEPLER_ASR_MANIFEST");
    unsetenv("KEPLER_VAD_ONNX");
    unsetenv("KEPLER_VAD_MANIFEST");
    unsetenv("KEPLER_VOICE_MIRROR");

    // ---- empty HOME: honest not-installed status, check fails, dry-run ----
    setenv("HOME", empty_home, 1);
    char *out = run("%s voice status --json", bin);
    ok(out && out_rc(out) == 0, "empty: voice status exits 0");
    ok(out && strstr(out_body(out), "\"asr\":{\"ready\":false") &&
       strstr(out_body(out), "\"installed\":false") &&
       strstr(out_body(out), "\"tts\":{\"ready\":false") &&
       strstr(out_body(out), "\"vad\":{\"ready\":false"),
       "empty: status --json reports all engines missing");
    ok(out && strstr(out_body(out), "gigaam-v4-ctc") &&
       strstr(out_body(out), "silero-v5-6-ru") &&
       strstr(out_body(out), "gigaam-vad"),
       "empty: status JSON carries install hints");
    free(out);

    out = run("%s voice", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "ASR (native GigaAM CTC): not installed") &&
       strstr(out_body(out), "TTS (native Silero v5.6): not installed") &&
       strstr(out_body(out), "VAD (native GigaAM): not installed"),
       "empty: bare voice defaults to human status");
    free(out);

    out = run("%s voice check", bin);
    ok(out && out_rc(out) == 1 &&
       strstr(out_body(out), "asr: not ready") &&
       strstr(out_body(out), "tts: not ready"),
       "empty: check reports both engines not ready with rc 1");
    free(out);

    out = run("%s voice check asr", bin);
    ok(out && out_rc(out) == 1 &&
       strstr(out_body(out), "asr: not ready") &&
       !strstr(out_body(out), "tts:"),
       "empty: check asr filters to one engine");
    free(out);

    out = run("%s voice check --json", bin);
    ok(out && out_rc(out) == 1 &&
       strstr(out_body(out), "\"asr\":{\"ready\":false") &&
       strstr(out_body(out), "\"tts\":{\"ready\":false"),
       "empty: check --json is machine-readable");
    free(out);

    out = run("%s voice check vad", bin);
    ok(out && out_rc(out) == 1 &&
       strstr(out_body(out), "vad: not ready") &&
       !strstr(out_body(out), "asr:") &&
       !strstr(out_body(out), "tts:"),
       "empty: check vad targets the VAD engine alone");
    free(out);

    out = run("%s voice check bogus", bin);
    ok(out && out_rc(out) == 1, "empty: unknown check target is rejected");
    free(out);

    out = run("%s voice list", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "gigaam-v4-ctc") &&
       strstr(out_body(out), "gigaam-v4-rnnt-stream") &&
       strstr(out_body(out), "gigaam-vad") &&
       strstr(out_body(out), "silero-v5-6-ru") &&
       strstr(out_body(out), "ru-vits") &&
       strstr(out_body(out), "missing") &&
       strstr(out_body(out), "asr: (none)") &&
       strstr(out_body(out), "vad: (none)") &&
       strstr(out_body(out), "tts: (none)"),
       "empty: list shows packages missing and no installed dirs");
    free(out);

    out = run("%s voice list --json", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"packages\":[") &&
       strstr(out_body(out), "\"installed\":false") &&
       strstr(out_body(out), "\"installed\":{\"asr\":[]") &&
       strstr(out_body(out), "\"vad\":[]"),
       "empty: list --json is valid catalogue shape");
    free(out);

    out = run("%s voice pull all --dry-run", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "would fetch https://huggingface.co/"
                             "istupakov/gigaam-v4-onnx/resolve/"
                             "ca06ac6f19de8e321a12e6a7804fc0975a04d293/"
                             "v4_ctc.int8.onnx") &&
       strstr(out_body(out), "would fetch https://huggingface.co/"
                             "istupakov/gigaam-v4-onnx/resolve/"
                             "ca06ac6f19de8e321a12e6a7804fc0975a04d293/"
                             "v4_rnnt_encoder.int8.onnx") &&
       strstr(out_body(out), "would fetch https://huggingface.co/"
                             "istupakov/gigaam-v4-onnx/resolve/"
                             "ca06ac6f19de8e321a12e6a7804fc0975a04d293/"
                             "v4_rnnt_e2e_decoder.int8.onnx") &&
       strstr(out_body(out), "would fetch https://huggingface.co/"
                             "utrobinmv/tts_ru_free_hf_vits_low_multispeaker/"
                             "resolve/0e9a39581aac24f21487004f7e4f6c4c8c441de2/"
                             "model.onnx") &&
       strstr(out_body(out), "would fetch https://huggingface.co/"
                             "Tdhdcd/gigaam-v4-rnnt-stream-int8-onnx/"
                             "resolve/8bfa195d60dac36259ad86d1a5ac0e2d9e1a0bad/"
                             "gigaam-v4-rnnt-stream-int8.tar") &&
       strstr(out_body(out), "frontend.onnx") &&
       strstr(out_body(out), "would extract from archive") &&
       strstr(out_body(out), "istupakov/gigaam-vad-onnx/resolve/"
                             "17f30d12288ec3d3ab8daa698b8d79d6b5eabfbb/vad.onnx") &&
       strstr(out_body(out), "vad.yaml") &&
       strstr(out_body(out), "https://huggingface.co/"
                             "aiparkmsg/silero-tts-v5_6_ru/resolve/"
                             "e292af96a257b3015689647dd31f1b80c092c62f/"
                             "onnx/acoustic_v5_6_ru.onnx") &&
       strstr(out_body(out), "silero_ngrams.tsv") &&
       strstr(out_body(out), "would copy") &&
       strstr(out_body(out), "would write manifest") &&
       !strstr(out_body(out), "would be"),
       "empty: pull --dry-run maps pinned URLs and manifests");
    free(out);

    out = run("%s voice pull gigaam-v4-ctc --dry-run", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "gigaam-v4-ctc") &&
       !strstr(out_body(out), "ru-vits"),
       "empty: pull dry-run accepts one package");
    free(out);
    out = run("%s voice pull tts --dry-run", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "silero-v5-6-ru") &&
       strstr(out_body(out), "acoustic_v5_6_ru.onnx") &&
       strstr(out_body(out), "silero_ngrams.tsv") &&
       !strstr(out_body(out), "ru-vits"),
       "empty: tts alias selects the Silero package");
    free(out);
    char probe[PATH_MAX];
    snprintf(probe, sizeof probe, "%s/.local/share/kepler/asr", empty_home);
    ok(access(probe, F_OK) != 0, "empty: dry-run creates no directories");

    out = run("%s voice pull nosuch", bin);
    ok(out && out_rc(out) == 1, "empty: unknown package is rejected");
    free(out);
    out = run("%s voice pull --bogus all", bin);
    ok(out && out_rc(out) == 1, "empty: unknown pull option is rejected");
    free(out);
    out = run("%s voice nope", bin);
    ok(out && out_rc(out) == 1, "empty: unknown subcommand is rejected");
    free(out);
    out = run("%s voice --nope", bin);
    ok(out && out_rc(out) == 1, "empty: unknown voice option is rejected");
    free(out);
    out = run("%s voice help", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "kepler voice [status|list|check|pull]"),
       "help text lists the subcommands");
    free(out);

    // ---- fixture HOME: discovery, manifest, built-in mel, config.json ----
    char p[PATH_MAX];
    snprintf(p, sizeof p, "%s/.local/share/kepler/asr/gigaam-v4-ctc", fix_home);
    mkdir_p(p);
    snprintf(p, sizeof p, "%s/.local/share/kepler/asr/gigaam-v4-ctc/model.onnx",
             fix_home);
    write_file(p, "graph");
    snprintf(p, sizeof p, "%s/.local/share/kepler/asr/gigaam-v4-ctc/words.txt",
             fix_home);
    write_file(p, "a 0\n");
    snprintf(p, sizeof p, "%s/.local/share/kepler/asr/gigaam-v4-ctc/kepler.json",
             fix_home);
    write_file(p, "{\"kind\":\"asr\",\"family\":\"gigaam\",\"graph\":\"model.onnx\","
                  "\"vocab\":\"words.txt\"}\n");
    snprintf(p, sizeof p, "%s/.local/share/kepler/tts/ru_vits", fix_home);
    mkdir_p(p);
    snprintf(p, sizeof p, "%s/.local/share/kepler/vad/gigaam-vad", fix_home);
    mkdir_p(p);
    snprintf(p, sizeof p, "%s/.local/share/kepler/vad/gigaam-vad/vad.onnx",
             fix_home);
    write_file(p, "vad graph");
    snprintf(p, sizeof p, "%s/.local/share/kepler/vad/gigaam-vad/kepler.json",
             fix_home);
    write_file(p, "{\"kind\":\"vad\",\"family\":\"gigaam-vad\","
                  "\"graph\":\"vad.onnx\"}\n");
    snprintf(p, sizeof p, "%s/.local/share/kepler/tts/ru_vits/model.onnx",
             fix_home);
    write_file(p, "graph");
    snprintf(p, sizeof p, "%s/.local/share/kepler/tts/ru_vits/vocab.json",
             fix_home);
    write_file(p, "{\"а\":1}\n");
    snprintf(p, sizeof p, "%s/.local/share/kepler/tts/ru_vits/config.json",
             fix_home);
    write_file(p, "{\n  \"sampling_rate\": 24000,\n  \"num_speakers\": 3\n}\n");

    setenv("HOME", fix_home, 1);
    out = run("%s voice status --json", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"asr\":{\"ready\":true") &&
       strstr(out_body(out), "\"mel_builtin\":true") &&
       strstr(out_body(out), "\"tts\":{\"ready\":true") &&
       strstr(out_body(out), "\"rate\":24000") &&
       strstr(out_body(out), "\"speakers\":3") &&
       strstr(out_body(out), "\"vad\":{\"ready\":true"),
       "fixture: status finds manifest ASR (builtin mel), legacy TTS and VAD");
    free(out);

    out = run("%s voice status", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "mel:    built-in (161x64)") &&
       strstr(out_body(out), "rate:   24000 Hz") &&
       strstr(out_body(out), "voices: 3 (speaker 0") &&
       strstr(out_body(out), "VAD (native GigaAM): ready"),
       "fixture: human status shows builtin mel and parsed voices");
    free(out);

    out = run("%s voice check vad", bin);
    ok(out && out_rc(out) == 0 && strstr(out_body(out), "vad: ready") &&
       !strstr(out_body(out), "asr:") && !strstr(out_body(out), "tts:"),
       "fixture: check vad passes on the installed manifest");
    free(out);

    out = run("%s voice check", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "asr: ready") &&
       strstr(out_body(out), "tts: ready"),
       "fixture: check passes for both engines");
    free(out);

    out = run("%s voice check tts --json", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"tts\":{\"ready\":true") &&
       !strstr(out_body(out), "\"asr\""),
       "fixture: check tts --json reports only tts");
    free(out);

    // Silero v5.6 fixture: preferred over ru_vits, 7 files, named speaker.
    char silero_dir[PATH_MAX];
    snprintf(silero_dir, sizeof silero_dir,
             "%s/.local/share/kepler/tts/silero_v5_6_ru", fix_home);
    mkdir_p(silero_dir);
    const char *silero_files[] = {
        "acoustic_v5_6_ru.onnx", "dur_predictor_v5_6_ru.onnx",
        "pitch_predictor_v5_6_ru.onnx", "vocoder_v5_6_ru.onnx",
        "ngram_core.onnx",
    };
    for (size_t i = 0; i < sizeof silero_files / sizeof silero_files[0]; i++) {
        snprintf(p, sizeof p, "%s/%s", silero_dir, silero_files[i]);
        write_file(p, "graph");
    }
    snprintf(p, sizeof p, "%s/silero_ru.json", silero_dir);
    write_file(p, "{\"speakers\":{\"aidar\":0,\"xenia\":4}}\n");
    snprintf(p, sizeof p, "%s/silero_ngrams.tsv", silero_dir);
    write_file(p, "\xd0\xb0\xd0\xb0\t1\n");
    snprintf(p, sizeof p, "%s/kepler.json", silero_dir);
    write_file(p, "{\"kind\":\"tts\",\"family\":\"silero\","
                  "\"graph\":\"acoustic_v5_6_ru.onnx\","
                  "\"dur_graph\":\"dur_predictor_v5_6_ru.onnx\","
                  "\"pitch_graph\":\"pitch_predictor_v5_6_ru.onnx\","
                  "\"vocoder_graph\":\"vocoder_v5_6_ru.onnx\","
                  "\"text_config\":\"silero_ru.json\","
                  "\"ngram_graph\":\"ngram_core.onnx\","
                  "\"ngrams\":\"silero_ngrams.tsv\","
                  "\"rate\":48000,\"speaker\":\"xenia\"}\n");
    out = run("%s voice status --json", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"tts\":{\"ready\":true") &&
       strstr(out_body(out), "\"family\":\"silero\"") &&
       strstr(out_body(out), "\"rate\":48000") &&
       strstr(out_body(out), "\"speakers\":2") &&
       strstr(out_body(out), "\"speaker\":4") &&
       strstr(out_body(out), "\"speaker_name\":\"xenia\"") &&
       strstr(out_body(out), "\"dur_graph\":") &&
       strstr(out_body(out), "pitch_predictor_v5_6_ru.onnx") &&
       strstr(out_body(out), "\"vocoder_graph\":") &&
       strstr(out_body(out), "\"text_config\":") &&
       strstr(out_body(out), "\"ngram_graph\":") &&
       strstr(out_body(out), "\"ngrams\":") &&
       strstr(out_body(out), "silero_v5_6_ru"),
       "fixture: Silero package is preferred and fully reported in JSON");
    free(out);
    out = run("%s voice status", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "TTS (native Silero v5.6): ready") &&
       strstr(out_body(out), "dur:") &&
       strstr(out_body(out), "pitch:") &&
       strstr(out_body(out), "vocoder:") &&
       strstr(out_body(out), "text:") &&
       strstr(out_body(out), "ngram:") &&
       strstr(out_body(out), "dict:") &&
       strstr(out_body(out), "rate:   48000 Hz") &&
       strstr(out_body(out), "voices: 2 (speaker 4 = xenia") &&
       !strstr(out_body(out), "config:"),
       "fixture: Silero human status lists the graph chain and speaker");
    free(out);
    out = run("KEPLER_TTS_SPEAKER=0 %s voice status --json", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"speaker\":0") &&
       strstr(out_body(out), "\"speaker_name\":\"aidar\""),
       "fixture: numeric Silero speaker resolves to a name");
    free(out);
    out = run("KEPLER_TTS_SPEAKER=nosuch %s voice check tts", bin);
    ok(out && out_rc(out) == 1 &&
       strstr(out_body(out), "unknown silero speaker 'nosuch'"),
       "fixture: unknown Silero speaker is reported by check");
    free(out);
    snprintf(p, sizeof p, "%s/pitch_predictor_v5_6_ru.onnx", silero_dir);
    unlink(p);
    out = run("%s voice status --json", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"tts\":{\"ready\":false") &&
       strstr(out_body(out), "pitch graph missing"),
       "fixture: missing Silero auxiliary graph fails readiness");
    free(out);
    write_file(p, "graph");

    // A named manifest mel that is missing is an explicit error, not builtin.
    snprintf(p, sizeof p, "%s/.local/share/kepler/asr/gigaam-v4-ctc/kepler.json",
             fix_home);
    write_file(p, "{\"kind\":\"asr\",\"graph\":\"model.onnx\","
                  "\"vocab\":\"words.txt\",\"mel\":\"absent.f32\"}\n");
    out = run("%s voice status --json", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"asr\":{\"ready\":false") &&
       strstr(out_body(out), "\"mel_builtin\":false") &&
       strstr(out_body(out), "mel matrix missing"),
       "fixture: manifest mel that is missing fails readiness");
    free(out);
    write_file(p, "{\"kind\":\"asr\",\"family\":\"gigaam\",\"graph\":\"model.onnx\","
                  "\"vocab\":\"words.txt\"}\n");

    // Malformed manifest is reported as not ready when pointed at explicitly
    // (unattended discovery skips directories whose kepler.json is broken).
    write_file(p, "{ not json");
    {
        char asr_dir_fix[PATH_MAX];
        snprintf(asr_dir_fix, sizeof asr_dir_fix,
                 "%s/.local/share/kepler/asr/gigaam-v4-ctc", fix_home);
        out = run("KEPLER_ASR_ONNX=%s %s voice status --json", asr_dir_fix, bin);
    }
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"asr\":{\"ready\":false") &&
       strstr(out_body(out), "bad manifest"),
       "fixture: malformed kepler.json is reported");
    free(out);
    write_file(p, "{\"kind\":\"asr\",\"family\":\"gigaam\",\"graph\":\"model.onnx\","
                  "\"vocab\":\"words.txt\"}\n");

    char vad_missing[PATH_MAX];
    snprintf(vad_missing, sizeof vad_missing, "%s/vad-missing", fix_home);
    mkdir_p(vad_missing);
    snprintf(p, sizeof p, "%s/kepler.json", vad_missing);
    write_file(p, "{\"kind\":\"vad\",\"family\":\"gigaam-vad\","
                  "\"graph\":\"vad.onnx\"}\n");
    out = run("KEPLER_VAD_ONNX=%s %s voice check vad --json", vad_missing, bin);
    ok(out && out_rc(out) == 1 &&
       strstr(out_body(out), "\"vad\":{\"ready\":false") &&
       strstr(out_body(out), "graph missing"),
       "fixture: VAD manifest with missing graph reports not ready");
    free(out);

    // A streaming RNN-T manifest names frontend/step/decoder/joint. The
    // stateful package is reported with its frontend, context and streaming flag.
    char stream_fix[PATH_MAX];
    snprintf(stream_fix, sizeof stream_fix,
             "%s/.local/share/kepler/asr/gigaam-v4-rnnt-stream", fix_home);
    mkdir_p(stream_fix);
    snprintf(p, sizeof p, "%s/step.onnx", stream_fix);
    write_file(p, "step");
    snprintf(p, sizeof p, "%s/decoder.onnx", stream_fix);
    write_file(p, "dec");
    snprintf(p, sizeof p, "%s/joint.onnx", stream_fix);
    write_file(p, "jnt");
    snprintf(p, sizeof p, "%s/pieces.txt", stream_fix);
    write_file(p, "▁a\n");
    snprintf(p, sizeof p, "%s/kepler.json", stream_fix);
    write_file(p, "{\"kind\":\"asr\",\"graph\":\"step.onnx\","
                  "\"frontend\":\"frontend.onnx\","
                  "\"decoder\":\"decoder.onnx\",\"joint\":\"joint.onnx\","
                  "\"vocab\":\"pieces.txt\",\"future_context_ms\":640}\n");
    out = run("KEPLER_ASR_ONNX=%s %s voice status --json", stream_fix, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"asr\":{\"ready\":false") &&
       strstr(out_body(out), "\"streaming\":true") &&
       strstr(out_body(out), "\"context_ms\":640") &&
       strstr(out_body(out), "frontend graph missing"),
       "fixture: streaming manifest reports a missing frontend");
    free(out);
    snprintf(p, sizeof p, "%s/frontend.onnx", stream_fix);
    write_file(p, "front");
    out = run("KEPLER_ASR_ONNX=%s %s voice status --json", stream_fix, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"asr\":{\"ready\":true") &&
       strstr(out_body(out), "\"mode\":\"rnnt\"") &&
       strstr(out_body(out), "\"streaming\":true") &&
       strstr(out_body(out), "frontend.onnx") &&
       strstr(out_body(out), "step.onnx") &&
       strstr(out_body(out), "\"context_ms\":640"),
       "fixture: complete streaming package reports ready in streaming mode");
    free(out);
    out = run("KEPLER_ASR_ONNX=%s %s voice status", stream_fix, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "ASR (native GigaAM RNN-T): ready") &&
       strstr(out_body(out), "RNN-T streaming (frontend+step+decoder+joint, 640 ms)") &&
       strstr(out_body(out), "frontend:"),
       "fixture: streaming human status names frontend and context");
    free(out);
    out = run("KEPLER_ASR_ONNX=%s %s voice check asr --json", stream_fix, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"ready\":true,\"mode\":\"rnnt\",\"streaming\":true"),
       "fixture: streaming check passes with streaming flag");
    free(out);

    // An RNN-T manifest names decoder/joint; missing helpers are reported
    // before the engine is opened, and a complete install reports mode rnnt.
    char rnnt_fix[PATH_MAX];
    snprintf(rnnt_fix, sizeof rnnt_fix,
             "%s/.local/share/kepler/asr/gigaam-v4-rnnt", fix_home);
    mkdir_p(rnnt_fix);
    snprintf(p, sizeof p, "%s/model.onnx", rnnt_fix);
    write_file(p, "graph");
    snprintf(p, sizeof p, "%s/v4_rnnt_e2e_vocab.txt", rnnt_fix);
    write_file(p, "a 0\n");
    snprintf(p, sizeof p, "%s/kepler.json", rnnt_fix);
    write_file(p, "{\"kind\":\"asr\",\"family\":\"gigaam\",\"graph\":\"model.onnx\","
                  "\"decoder\":\"dec.onnx\",\"joint\":\"joint.onnx\","
                  "\"vocab\":\"v4_rnnt_e2e_vocab.txt\"}\n");
    out = run("KEPLER_ASR_ONNX=%s %s voice status --json", rnnt_fix, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"asr\":{\"ready\":false") &&
       strstr(out_body(out), "\"mode\":\"rnnt\"") &&
       strstr(out_body(out), "decoder graph missing"),
       "fixture: RNN-T manifest reports a missing decoder");
    free(out);
    snprintf(p, sizeof p, "%s/dec.onnx", rnnt_fix);
    write_file(p, "dec");
    out = run("KEPLER_ASR_ONNX=%s %s voice status --json", rnnt_fix, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"asr\":{\"ready\":false") &&
       strstr(out_body(out), "joint graph missing"),
       "fixture: RNN-T manifest reports a missing joint");
    free(out);
    snprintf(p, sizeof p, "%s/joint.onnx", rnnt_fix);
    write_file(p, "jnt");
    out = run("KEPLER_ASR_ONNX=%s %s voice status --json", rnnt_fix, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"asr\":{\"ready\":true") &&
       strstr(out_body(out), "\"mode\":\"rnnt\"") &&
       strstr(out_body(out), "dec.onnx") &&
       strstr(out_body(out), "joint.onnx"),
       "fixture: RNN-T status reports mode and helper graphs");
    free(out);
    out = run("KEPLER_ASR_ONNX=%s %s voice check asr --json", rnnt_fix, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"ready\":true,\"mode\":\"rnnt\""),
       "fixture: RNN-T check passes with mode in JSON");
    free(out);
    out = run("KEPLER_ASR_ONNX=%s %s voice status", rnnt_fix, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "ASR (native GigaAM RNN-T): ready") &&
       strstr(out_body(out), "mode:   RNN-T (encoder+decoder+joint)") &&
       strstr(out_body(out), "decoder:") &&
       strstr(out_body(out), "joint:"),
       "fixture: RNN-T human status names the transducer");
    free(out);

    // ---- pull from a local file:// mirror (sparse files, hardlinked) -----
    const char *asr_repo = "istupakov/gigaam-v4-onnx";
    const char *asr_rev = "ca06ac6f19de8e321a12e6a7804fc0975a04d293";
    const char *tts_repo = "utrobinmv/tts_ru_free_hf_vits_low_multispeaker";
    const char *tts_rev = "0e9a39581aac24f21487004f7e4f6c4c8c441de2";
    const unsigned long long asr_model_b = 250327515ULL;
    const unsigned long long asr_vocab_b = 843ULL;
    const unsigned long long rnnt_enc_b = 249687548ULL;
    const unsigned long long rnnt_dec_b = 2156674ULL;
    const unsigned long long rnnt_joint_b = 704031ULL;
    const unsigned long long rnnt_vocab_b = 9982ULL;
    const unsigned long long tts_model_b = 50849741ULL;
    const unsigned long long tts_vocab_b = 507ULL;
    const unsigned long long tts_cfg_b = 1741ULL;
    const char *vad_repo = "istupakov/gigaam-vad-onnx";
    const char *vad_rev = "17f30d12288ec3d3ab8daa698b8d79d6b5eabfbb";
    const unsigned long long vad_model_b = 8052755ULL;
    const unsigned long long vad_cfg_b = 35ULL;
    const unsigned long long vad_yaml_b = 585ULL;
    snprintf(p, sizeof p, "%s/%s/resolve/%s", mirror, asr_repo, asr_rev);
    mkdir_p(p);
    snprintf(p, sizeof p, "%s/%s/resolve/%s/v4_ctc.int8.onnx", mirror, asr_repo,
             asr_rev);
    ok(make_sparse(p, asr_model_b) == 0, "mirror: create sparse asr graph");
    snprintf(p, sizeof p, "%s/%s/resolve/%s/v4_ctc_e2e_vocab.txt", mirror,
             asr_repo, asr_rev);
    ok(make_sparse(p, asr_vocab_b) == 0, "mirror: create sparse asr vocab");
    snprintf(p, sizeof p, "%s/%s/resolve/%s/v4_rnnt_encoder.int8.onnx", mirror,
             asr_repo, asr_rev);
    ok(make_sparse(p, rnnt_enc_b) == 0, "mirror: create sparse rnnt encoder");
    snprintf(p, sizeof p, "%s/%s/resolve/%s/v4_rnnt_e2e_decoder.int8.onnx",
             mirror, asr_repo, asr_rev);
    ok(make_sparse(p, rnnt_dec_b) == 0, "mirror: create sparse rnnt decoder");
    snprintf(p, sizeof p, "%s/%s/resolve/%s/v4_rnnt_e2e_joint.int8.onnx",
             mirror, asr_repo, asr_rev);
    ok(make_sparse(p, rnnt_joint_b) == 0, "mirror: create sparse rnnt joint");
    snprintf(p, sizeof p, "%s/%s/resolve/%s/v4_rnnt_e2e_vocab.txt", mirror,
             asr_repo, asr_rev);
    ok(make_sparse(p, rnnt_vocab_b) == 0, "mirror: create sparse rnnt vocab");
    snprintf(p, sizeof p, "%s/%s/resolve/%s", mirror, tts_repo, tts_rev);
    mkdir_p(p);
    snprintf(p, sizeof p, "%s/%s/resolve/%s/model.onnx", mirror, tts_repo,
             tts_rev);
    ok(make_sparse(p, tts_model_b) == 0, "mirror: create sparse tts graph");
    snprintf(p, sizeof p, "%s/%s/resolve/%s/vocab.json", mirror, tts_repo,
             tts_rev);
    ok(make_sparse(p, tts_vocab_b) == 0, "mirror: create sparse tts vocab");
    snprintf(p, sizeof p, "%s/%s/resolve/%s/config.json", mirror, tts_repo,
             tts_rev);
    ok(make_sparse(p, tts_cfg_b) == 0, "mirror: create sparse tts config");

    snprintf(p, sizeof p, "%s/%s/resolve/%s", mirror, vad_repo, vad_rev);
    mkdir_p(p);
    snprintf(p, sizeof p, "%s/%s/resolve/%s/vad.onnx", mirror, vad_repo,
             vad_rev);
    ok(make_sparse(p, vad_model_b) == 0, "mirror: create sparse vad graph");
    snprintf(p, sizeof p, "%s/%s/resolve/%s/config.json", mirror, vad_repo,
             vad_rev);
    ok(make_sparse(p, vad_cfg_b) == 0, "mirror: create sparse vad config");
    snprintf(p, sizeof p, "%s/%s/resolve/%s/vad.yaml", mirror, vad_repo,
             vad_rev);
    ok(make_sparse(p, vad_yaml_b) == 0, "mirror: create sparse vad yaml");

    setenv("HOME", pull_home, 1);
    char mirror_url[PATH_MAX + 16];
    snprintf(mirror_url, sizeof mirror_url, "file://%s", mirror);
    out = run("%s voice pull gigaam-v4-ctc gigaam-v4-rnnt ru-vits gigaam-vad "
              "--mirror %s", bin, mirror_url);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "gigaam-v4-ctc: ready") &&
       strstr(out_body(out), "gigaam-v4-rnnt: ready") &&
       strstr(out_body(out), "ru-vits: ready") &&
       strstr(out_body(out), "gigaam-vad: ready"),
       "pull: packages install and report ready");
    free(out);

    char asr_dir[PATH_MAX], rnnt_dir[PATH_MAX], tts_dir[PATH_MAX];
    char vad_dir[PATH_MAX];
    snprintf(asr_dir, sizeof asr_dir,
             "%s/.local/share/kepler/asr/gigaam-v4-ctc", pull_home);
    snprintf(rnnt_dir, sizeof rnnt_dir,
             "%s/.local/share/kepler/asr/gigaam-v4-rnnt", pull_home);
    snprintf(tts_dir, sizeof tts_dir,
             "%s/.local/share/kepler/tts/ru_vits", pull_home);
    snprintf(vad_dir, sizeof vad_dir,
             "%s/.local/share/kepler/vad/gigaam-vad", pull_home);
    snprintf(p, sizeof p, "%s/model.onnx", asr_dir);
    unsigned long long got_asr_model = file_size(p);
    snprintf(p, sizeof p, "%s/v4_ctc_e2e_vocab.txt", asr_dir);
    unsigned long long got_asr_vocab = file_size(p);
    snprintf(p, sizeof p, "%s/model.onnx", rnnt_dir);
    unsigned long long got_rnnt_enc = file_size(p);
    snprintf(p, sizeof p, "%s/v4_rnnt_e2e_decoder.int8.onnx", rnnt_dir);
    unsigned long long got_rnnt_dec = file_size(p);
    snprintf(p, sizeof p, "%s/v4_rnnt_e2e_joint.int8.onnx", rnnt_dir);
    unsigned long long got_rnnt_joint = file_size(p);
    snprintf(p, sizeof p, "%s/v4_rnnt_e2e_vocab.txt", rnnt_dir);
    unsigned long long got_rnnt_vocab = file_size(p);
    snprintf(p, sizeof p, "%s/model.onnx", tts_dir);
    unsigned long long got_tts_model = file_size(p);
    snprintf(p, sizeof p, "%s/vocab.json", tts_dir);
    unsigned long long got_tts_vocab = file_size(p);
    snprintf(p, sizeof p, "%s/config.json", tts_dir);
    unsigned long long got_tts_cfg = file_size(p);
    snprintf(p, sizeof p, "%s/vad.onnx", vad_dir);
    unsigned long long got_vad_model = file_size(p);
    snprintf(p, sizeof p, "%s/config.json", vad_dir);
    unsigned long long got_vad_cfg = file_size(p);
    snprintf(p, sizeof p, "%s/vad.yaml", vad_dir);
    unsigned long long got_vad_yaml = file_size(p);
    ok(got_asr_model == asr_model_b && got_asr_vocab == asr_vocab_b &&
       got_rnnt_enc == rnnt_enc_b && got_rnnt_dec == rnnt_dec_b &&
       got_rnnt_joint == rnnt_joint_b && got_rnnt_vocab == rnnt_vocab_b &&
       got_tts_model == tts_model_b && got_tts_vocab == tts_vocab_b &&
       got_tts_cfg == tts_cfg_b && got_vad_model == vad_model_b &&
       got_vad_cfg == vad_cfg_b && got_vad_yaml == vad_yaml_b,
       "pull: installed files have the exact expected sizes");
    snprintf(p, sizeof p, "%s/kepler.json", asr_dir);
    char *mf = NULL;
    {
        FILE *f = fopen(p, "rb");
        if (f) {
            char b[1024];
            size_t n = fread(b, 1, sizeof b - 1, f);
            b[n] = 0;
            mf = strdup(b);
            fclose(f);
        }
    }
    ok(mf && strstr(mf, "\"kind\": \"asr\"") &&
       strstr(mf, "\"graph\": \"model.onnx\"") &&
       strstr(mf, "\"vocab\": \"v4_ctc_e2e_vocab.txt\""),
       "pull: ASR kepler.json is written with graph and vocab");
    free(mf);
    snprintf(p, sizeof p, "%s/kepler.json", rnnt_dir);
    mf = NULL;
    {
        FILE *f = fopen(p, "rb");
        if (f) {
            char b[1024];
            size_t n = fread(b, 1, sizeof b - 1, f);
            b[n] = 0;
            mf = strdup(b);
            fclose(f);
        }
    }
    ok(mf && strstr(mf, "\"decoder\": \"v4_rnnt_e2e_decoder.int8.onnx\"") &&
       strstr(mf, "\"joint\": \"v4_rnnt_e2e_joint.int8.onnx\"") &&
       strstr(mf, "\"encoded_output\": \"encoded\"") &&
       strstr(mf, "\"max_tokens_per_step\": 10"),
       "pull: RNN-T kepler.json names decoder, joint and encoder edges");
    free(mf);
    snprintf(p, sizeof p, "%s/kepler.json", tts_dir);
    mf = NULL;
    {
        FILE *f = fopen(p, "rb");
        if (f) {
            char b[1024];
            size_t n = fread(b, 1, sizeof b - 1, f);
            b[n] = 0;
            mf = strdup(b);
            fclose(f);
        }
    }
    ok(mf && strstr(mf, "\"kind\": \"tts\"") &&
       strstr(mf, "\"text_profile\": \"grapheme\"") &&
       strstr(mf, "\"rate\": 16000"),
       "pull: TTS kepler.json is written with kind and profile");
    free(mf);
    snprintf(p, sizeof p, "%s/kepler.json", vad_dir);
    mf = NULL;
    {
        FILE *f = fopen(p, "rb");
        if (f) {
            char b[1024];
            size_t n = fread(b, 1, sizeof b - 1, f);
            b[n] = 0;
            mf = strdup(b);
            fclose(f);
        }
    }
    ok(mf && strstr(mf, "\"kind\": \"vad\"") &&
       strstr(mf, "\"family\": \"gigaam-vad\"") &&
       strstr(mf, "\"graph\": \"vad.onnx\""),
       "pull: VAD kepler.json is written with kind, family and graph");
    free(mf);
    snprintf(p, sizeof p, "%s/kepler.json.part", asr_dir);
    ok(access(p, F_OK) != 0, "pull: no .part files remain");

    out = run("%s voice check", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "asr: ready") &&
       strstr(out_body(out), "tts: ready"),
       "pull: check passes on the pulled install");
    free(out);
    out = run("%s voice check vad", bin);
    ok(out && out_rc(out) == 0 && strstr(out_body(out), "vad: ready"),
       "pull: check vad passes on the pulled install");
    free(out);
    out = run("%s voice status --json", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"asr\":{\"ready\":true") &&
       strstr(out_body(out), "\"mel_builtin\":true") &&
       strstr(out_body(out), "\"tts\":{\"ready\":true"),
       "pull: status sees the pulled ASR (builtin mel) and TTS");
    free(out);
    out = run("KEPLER_ASR_ONNX=%s %s voice status --json", rnnt_dir, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "\"asr\":{\"ready\":true") &&
       strstr(out_body(out), "\"mode\":\"rnnt\"") &&
       strstr(out_body(out), "v4_rnnt_e2e_decoder.int8.onnx") &&
       strstr(out_body(out), "v4_rnnt_e2e_joint.int8.onnx"),
       "pull: RNN-T install reports ready in rnnt mode");
    free(out);

    out = run("%s voice pull gigaam-v4-ctc gigaam-v4-rnnt ru-vits --mirror %s",
              bin, mirror_url);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "already installed") &&
       strstr(out_body(out), "kept existing"),
       "pull: second run skips present files and keeps kepler.json");
    free(out);

    // Partial RNN-T install: a missing joint is refetched alone.
    snprintf(p, sizeof p, "%s/v4_rnnt_e2e_joint.int8.onnx", rnnt_dir);
    unlink(p);
    out = run("%s voice pull gigaam-v4-rnnt --mirror %s", bin, mirror_url);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "v4_rnnt_e2e_joint.int8.onnx") &&
       strstr(out_body(out), "fetched") &&
       strstr(out_body(out), "already installed"),
       "pull: missing RNN-T joint is refetched, other files kept");
    free(out);

    // Partial install: remove one file, pull only that package.
    snprintf(p, sizeof p, "%s/model.onnx", asr_dir);
    unlink(p);
    out = run("%s voice pull asr --mirror %s", bin, mirror_url);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "model.onnx") &&
       strstr(out_body(out), "v4_ctc_e2e_vocab.txt") &&
       strstr(out_body(out), "already installed"),
       "pull: missing file is refetched, present file is kept");
    free(out);

    // Missing mirror file fails cleanly and leaves no .part behind.
    out = run("%s voice pull gigaam-v4-ctc --force --mirror file://%s",
              bin, badmirror);
    ok(out && out_rc(out) == 1 && strstr(out_body(out), "cannot open"),
       "pull: missing mirror file fails with a clear error");
    free(out);
    snprintf(p, sizeof p, "%s/model.onnx.part", asr_dir);
    ok(access(p, F_OK) != 0, "pull: failed fetch leaves no .part file");
    snprintf(p, sizeof p, "%s/model.onnx", asr_dir);
    ok(file_size(p) == asr_model_b, "pull: failed --force keeps the good file");

    // Wrong size is rejected; a wrong-size mirror must not overwrite.
    snprintf(p, sizeof p, "%s/%s/resolve/%s", badmirror, asr_repo, asr_rev);
    mkdir_p(p);
    snprintf(p, sizeof p, "%s/%s/resolve/%s/v4_ctc.int8.onnx", badmirror,
             asr_repo, asr_rev);
    write_file(p, "short");
    snprintf(p, sizeof p, "%s/%s/resolve/%s/v4_ctc_e2e_vocab.txt", badmirror,
             asr_repo, asr_rev);
    ok(make_sparse(p, asr_vocab_b) == 0, "mirror: create sparse asr vocab");
    out = run("%s voice pull gigaam-v4-ctc --force --mirror file://%s",
              bin, badmirror);
    ok(out && out_rc(out) == 1 && strstr(out_body(out), "size mismatch"),
       "pull: wrong-size file is rejected with a size mismatch");
    free(out);
    snprintf(p, sizeof p, "%s/model.onnx.part", asr_dir);
    ok(access(p, F_OK) != 0, "pull: size mismatch removes the .part file");
    snprintf(p, sizeof p, "%s/model.onnx", asr_dir);
    ok(file_size(p) == asr_model_b, "pull: size mismatch keeps the old file");

    // Streaming package: archive URL/size/SHA are pinned; a missing or wrong
    // archive is rejected without creating any installed member or .part.
    const char *stream_repo = "Tdhdcd/gigaam-v4-rnnt-stream-int8-onnx";
    const char *stream_rev = "8bfa195d60dac36259ad86d1a5ac0e2d9e1a0bad";
    const unsigned long long stream_tar_b = 250695680ULL;
    char stream_pull_home[PATH_MAX], stream_pull_dir[PATH_MAX];
    snprintf(stream_pull_home, sizeof stream_pull_home, "%s/streampull", root);
    mkdir_p(stream_pull_home);
    snprintf(stream_pull_dir, sizeof stream_pull_dir,
             "%s/.local/share/kepler/asr/gigaam-v4-rnnt-stream",
             stream_pull_home);
    out = run("HOME=%s %s voice pull stream --dry-run", stream_pull_home, bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "gigaam-v4-rnnt-stream") &&
       strstr(out_body(out), "would fetch https://huggingface.co/"
                             "Tdhdcd/gigaam-v4-rnnt-stream-int8-onnx/"
                             "resolve/8bfa195d60dac36259ad86d1a5ac0e2d9e1a0bad/"
                             "gigaam-v4-rnnt-stream-int8.tar") &&
       strstr(out_body(out), "step.onnx") &&
       strstr(out_body(out), "would extract from archive"),
       "pull: streaming package alias and archive plan are shown");
    free(out);
    ok(access(stream_pull_dir, F_OK) != 0,
       "pull: streaming dry-run creates no install directory");

    out = run("HOME=%s %s voice pull gigaam-v4-rnnt-stream --mirror %s",
              stream_pull_home, bin, mirror_url);
    ok(out && out_rc(out) == 1 && strstr(out_body(out), "cannot open"),
       "pull: missing streaming archive fails with a clear error");
    free(out);

    snprintf(p, sizeof p, "%s/%s/resolve/%s", badmirror, stream_repo,
             stream_rev);
    mkdir_p(p);
    snprintf(p, sizeof p, "%s/%s/resolve/%s/gigaam-v4-rnnt-stream-int8.tar",
             badmirror, stream_repo, stream_rev);
    write_file(p, "short");
    out = run("HOME=%s %s voice pull gigaam-v4-rnnt-stream --mirror file://%s",
              stream_pull_home, bin, badmirror);
    ok(out && out_rc(out) == 1 && strstr(out_body(out), "archive size mismatch"),
       "pull: wrong-size streaming archive is rejected");
    free(out);
    ok(make_sparse(p, stream_tar_b) == 0,
       "mirror: create sparse streaming archive");
    out = run("HOME=%s %s voice pull gigaam-v4-rnnt-stream --mirror file://%s",
              stream_pull_home, bin, badmirror);
    ok(out && out_rc(out) == 1 &&
       strstr(out_body(out), "archive sha256 mismatch"),
       "pull: wrong-SHA streaming archive is rejected");
    free(out);
    snprintf(p, sizeof p, "%s/.gigaam-v4-rnnt-stream-int8.tar.part",
             stream_pull_dir);
    ok(access(p, F_OK) != 0,
       "pull: rejected streaming archive leaves no .part file");
    snprintf(p, sizeof p, "%s/step.onnx", stream_pull_dir);
    ok(access(p, F_OK) != 0,
       "pull: rejected streaming archive installs no members");

    // Silero remote files are pinned by SHA-256: a same-size mirror file with
    // the wrong content is rejected and leaves no installed graph or .part.
    char silero_bad_home[PATH_MAX], silero_bad_dir[PATH_MAX];
    snprintf(silero_bad_home, sizeof silero_bad_home, "%s/silerobad", root);
    mkdir_p(silero_bad_home);
    snprintf(silero_bad_dir, sizeof silero_bad_dir,
             "%s/.local/share/kepler/tts/silero_v5_6_ru", silero_bad_home);
    const char *silero_repo = "aiparkmsg/silero-tts-v5_6_ru";
    const char *silero_rev = "e292af96a257b3015689647dd31f1b80c092c62f";
    snprintf(p, sizeof p, "%s/%s/resolve/%s/onnx", badmirror, silero_repo,
             silero_rev);
    mkdir_p(p);
    snprintf(p, sizeof p, "%s/%s/resolve/%s/onnx/acoustic_v5_6_ru.onnx",
             badmirror, silero_repo, silero_rev);
    ok(make_sparse(p, 26440521ULL) == 0,
       "mirror: create sparse silero acoustic graph");
    out = run("HOME=%s %s voice pull silero-v5-6-ru --mirror file://%s",
              silero_bad_home, bin, badmirror);
    ok(out && out_rc(out) == 1 &&
       strstr(out_body(out), "sha256 mismatch"),
       "pull: wrong-SHA Silero graph is rejected");
    free(out);
    snprintf(p, sizeof p, "%s/acoustic_v5_6_ru.onnx.part", silero_bad_dir);
    ok(access(p, F_OK) != 0,
       "pull: rejected Silero graph removes its .part file");
    snprintf(p, sizeof p, "%s/acoustic_v5_6_ru.onnx", silero_bad_dir);
    ok(access(p, F_OK) != 0,
       "pull: rejected Silero graph is not installed");

    // KEPLER_VOICE_MIRROR works when --mirror is omitted.
    char fresh_home[PATH_MAX];
    snprintf(fresh_home, sizeof fresh_home, "%s/envmirror", root);
    mkdir_p(fresh_home);
    setenv("HOME", fresh_home, 1);
    setenv("KEPLER_VOICE_MIRROR", mirror_url, 1);
    out = run("%s voice pull ru-vits", bin);
    ok(out && out_rc(out) == 0 &&
       strstr(out_body(out), "ru-vits: ready"),
       "pull: KEPLER_VOICE_MIRROR is used when --mirror is absent");
    free(out);

    rm_tree(root);
    if (fails) printf("test_voice_cli: %d failure(s)\n", fails);
    else printf("test_voice_cli: all checks passed\n");
    return fails ? 1 : 0;
}
