// test_audio_gemma4 — Gemma 4 ("gemma4a") audio encoder on a deterministic
// fixture. Like test_vision this is structural when the mmproj is absent and
// uses the checkpoint next to the models when present. It pins the metadata
// peek, manifest/default discovery, WAV reading, log-mel preprocessing,
// finite/repeatable embeddings and token geometry; setting KEPLER_AUDIO_REF
// to a llama.cpp reference dump additionally checks numerical parity.
#include "audio.h"

#include <math.h>
#include <stdint.h>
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
    char buf[512];
    snprintf(buf, sizeof buf, "%s", path);
    for (char *p = buf + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(buf, 0700);
        *p = '/';
    }
    mkdir(buf, 0700);
}

static int all_finite(const float *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!isfinite(p[i])) return 0;
    return 1;
}

static void put_u16(FILE *f, uint16_t v) { fwrite(&v, 2, 1, f); }
static void put_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }

// A tiny PCM16 WAV writer for the reader checks.
static int write_wav(const char *path, int rate, int channels, int bits,
                     const int16_t *pcm, int frames) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int fmt = 1;
    uint32_t data_bytes = (uint32_t)frames * (uint32_t)channels * (uint32_t)(bits / 8);
    fwrite("RIFF", 1, 4, f);
    put_u32(f, 36 + data_bytes);
    fwrite("WAVEfmt ", 1, 8, f);
    put_u32(f, 16);
    put_u16(f, (uint16_t)fmt);
    put_u16(f, (uint16_t)channels);
    put_u32(f, (uint32_t)rate);
    put_u32(f, (uint32_t)(rate * channels * bits / 8));
    put_u16(f, (uint16_t)(channels * bits / 8));
    put_u16(f, (uint16_t)bits);
    fwrite("data", 1, 4, f);
    put_u32(f, data_bytes);
    if (bits == 16) fwrite(pcm, 2, (size_t)frames * (size_t)channels, f);
    else {
        for (int i = 0; i < frames * channels; i++) fputc(0, f);
    }
    fclose(f);
    return 0;
}

static void wav_checks(void) {
    char root[] = "/tmp/kepler-audio-wav-XXXXXX";
    if (!mkdtemp(root)) { check(0, "temp WAV dir"); return; }
    char p[512];
    snprintf(p, sizeof p, "%s/mono.wav", root);
    int16_t mono[4] = { 0, 16384, -16384, 32767 };
    check(write_wav(p, 16000, 1, 16, mono, 4) == 0, "write mono WAV fixture");
    float *s = NULL;
    size_t n = 0;
    int rate = 0;
    check(audio_wav_load(p, &s, &n, &rate) == 0 && n == 4 && rate == 16000,
          "mono PCM16 16 kHz loads");
    check(s && fabsf(s[0]) < 1e-6f && fabsf(s[1] - 0.5f) < 1e-4f &&
          fabsf(s[2] + 0.5f) < 1e-4f && fabsf(s[3] - 32767.0f / 32768.0f) < 1e-6f,
          "mono samples are normalised PCM16");
    free(s);

    snprintf(p, sizeof p, "%s/stereo.wav", root);
    int16_t stereo[4] = { 16384, -16384, 32767, 32767 };
    check(write_wav(p, 16000, 2, 16, stereo, 2) == 0,
          "write stereo WAV fixture");
    s = NULL; n = 0; rate = 0;
    check(audio_wav_load(p, &s, &n, &rate) == 0 && n == 2 && rate == 16000,
          "stereo PCM16 16 kHz loads");
    check(s && fabsf(s[0]) < 1e-5f && fabsf(s[1] - 32767.0f / 32768.0f) < 1e-6f,
          "stereo is downmixed to mono");
    free(s);

    snprintf(p, sizeof p, "%s/wrong_rate.wav", root);
    check(write_wav(p, 8000, 1, 16, mono, 4) == 0, "write 8 kHz WAV fixture");
    s = NULL; n = 0; rate = 0;
    check(audio_wav_load(p, &s, &n, &rate) != 0 && audio_last_error()[0] &&
          strstr(audio_last_error(), "16000"),
          "wrong sample rate is rejected with a reason");

    snprintf(p, sizeof p, "%s/wrong_bits.wav", root);
    check(write_wav(p, 16000, 1, 8, mono, 4) == 0, "write 8-bit WAV fixture");
    check(audio_wav_load(p, &s, &n, &rate) != 0 && audio_last_error()[0],
          "non-PCM16 WAV is rejected");

    snprintf(p, sizeof p, "%s/not.wav", root);
    write_file(p, "not a wav");
    check(audio_wav_load(p, &s, &n, &rate) != 0 && audio_last_error()[0],
          "missing RIFF header is rejected");

    char cmd[600];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    if (system(cmd)) { /* best effort */ }
}

static void manifest_checks(void) {
    char root[] = "/tmp/kepler-audio-manifest-XXXXXX";
    if (!mkdtemp(root)) { check(0, "temp manifest dir"); return; }

    char p[512];
    snprintf(p, sizeof p, "%s/kepler.json", root);
    write_file(p, "{\"kind\":\"vision\",\"mmproj\":\"alt.gguf\"}\n");
    check(audio_load(root) == NULL, "foreign manifest kind is refused");
    check(audio_last_error() && strstr(audio_last_error(), "expected 'audio'"),
          "foreign kind error names the expected kind");

    snprintf(p, sizeof p, "%s/kepler.json", root);
    write_file(p, "{\"kind\":\"audio\",\"mmproj\":\"alt.gguf\"}\n");
    check(audio_load(root) == NULL, "named mmproj that is missing fails");
    check(audio_last_error() && strstr(audio_last_error(), "alt.gguf"),
          "missing mmproj error names the file");

    snprintf(p, sizeof p, "%s/kepler.json", root);
    write_file(p, "{ not json\n");
    check(audio_load(root) == NULL, "malformed manifest fails");
    check(audio_last_error() && strstr(audio_last_error(), "kepler.json"),
          "malformed manifest error names the file");

    snprintf(p, sizeof p, "%s/kepler.json", root);
    unlink(p);
    check(audio_load(root) == NULL, "directory without a manifest fails");
    check(audio_last_error() && strstr(audio_last_error(), "mmproj.gguf"),
          "default name is reported");

    snprintf(p, sizeof p, "%s/model.gguf", root);
    write_file(p, "not a gguf");
    snprintf(p, sizeof p, "%s/kepler.json", root);
    write_file(p, "{\"kind\":\"tts\"}\n");
    snprintf(p, sizeof p, "%s/model.gguf", root);
    check(audio_load(p) == NULL, "sibling manifest of another kind is refused");
    check(audio_last_error() && strstr(audio_last_error(), "expected 'audio'"),
          "sibling kind error names the expected kind");

    char home[] = "/tmp/kepler-audio-home-XXXXXX";
    if (mkdtemp(home)) {
        char *old_home = getenv("HOME");
        char *saved = old_home ? strdup(old_home) : NULL;
        setenv("HOME", home, 1);
        unsetenv("KEPLER_AUDIO_MMPROJ");
        check(audio_default_mmproj() == NULL, "no installed audio -> no default");
        char vd[512], vp[512], want[512];
        snprintf(vd, sizeof vd, "%s/.local/share/kepler/audio/custom", home);
        mkdirs(vd);
        snprintf(vp, sizeof vp, "%s/kepler.json", vd);
        write_file(vp, "{\"kind\":\"audio\",\"family\":\"gemma4a\","
                       "\"mmproj\":\"proj.gguf\"}\n");
        check(audio_default_mmproj() == NULL,
              "installed manifest with missing mmproj is skipped");
        snprintf(vp, sizeof vp, "%s/proj.gguf", vd);
        write_file(vp, "not a gguf");
        snprintf(want, sizeof want, "%s", vd);
        const char *def = audio_default_mmproj();
        check(def && !strcmp(def, want),
              "installed audio directory is discovered by default");
        setenv("KEPLER_AUDIO_MMPROJ", "/explicit/proj.gguf", 1);
        def = audio_default_mmproj();
        check(def && !strcmp(def, "/explicit/proj.gguf"),
              "KEPLER_AUDIO_MMPROJ overrides installed discovery");
        unsetenv("KEPLER_AUDIO_MMPROJ");
        if (saved) { setenv("HOME", saved, 1); free(saved); }
        else unsetenv("HOME");
        char hcmd[600];
        snprintf(hcmd, sizeof hcmd, "rm -rf '%s'", home);
        if (system(hcmd)) { /* best effort */ }
    }

    char cmd[600];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    if (system(cmd)) { /* best effort */ }
}

static void gemma4_checks(const char *mmproj) {
    int pd = -1, pa = -1;
    char err[256] = "";
    check(audio_peek_dim(mmproj, &pd, err, sizeof err) == 0 && pd == 1536,
          "gemma4a peek: projector width matches");
    check(audio_peek_arch(mmproj, &pa, err, sizeof err) == 0 &&
          pa == AUDIO_ARCH_GEMMA4A, "gemma4a peek: projector architecture");
    check(audio_peek_dim("/nonexistent/mmproj.gguf", &pd, err, sizeof err) == -1 &&
          err[0], "gemma4a peek: missing file fails with a reason");

    AudioEngine *a = audio_load(mmproj);
    check(a != NULL, "gemma4a mmproj loads");
    if (!a) { printf("gemma4a: %s\n", audio_last_error()); return; }
    check(audio_arch(a) == AUDIO_ARCH_GEMMA4A, "gemma4a arch tag");
    const int dim = audio_text_dim(a);
    check(dim == 1536, "gemma4a projector width");
    check(audio_sample_rate(a) == 16000 && audio_mel_bins(a) == 128,
          "gemma4a sample rate and mel bins");
    check(audio_ram_mb(a) > 0, "gemma4a weights are accounted");

    // Log-mel frontend: 1 second (16000 samples) -> 99 frames x 128 bins,
    // mel-major, finite, and different waveforms give different mel.
    const int ns = 16000;
    float *s0 = malloc((size_t)ns * sizeof *s0);
    float *s1 = malloc((size_t)ns * sizeof *s1);
    check(s0 && s1, "audio fixtures allocated");
    if (s0 && s1) {
        for (int i = 0; i < ns; i++) {
            s0[i] = 0.5f * sinf(2.0f * (float)M_PI * 440.0f * (float)i / 16000.0f);
            s1[i] = 0.5f * sinf(2.0f * (float)M_PI * 880.0f * (float)i / 16000.0f);
        }
        AudioMelChunk *c0 = NULL, *c1 = NULL;
        int n0 = 0, n1 = 0;
        check(audio_preprocess(a, s0, (size_t)ns, &c0, &n0) == 0 && n0 == 1,
              "preprocess 1 second -> one chunk");
        check(c0 && c0[0].n_frames == 99 && c0[0].n_mel == 128,
              "log-mel frame geometry for 1 second");
        size_t nm = c0 ? (size_t)c0[0].n_frames * (size_t)c0[0].n_mel : 0;
        check(c0 && all_finite(c0[0].data, nm), "log-mel values are finite");
        check(audio_preprocess(a, s1, (size_t)ns, &c1, &n1) == 0 && n1 == 1 &&
              c1, "preprocess second waveform");
        int diff = 0;
        if (c0 && c1 && c1[0].n_frames == c0[0].n_frames) {
            size_t n = (size_t)c0[0].n_frames * 128;
            for (size_t i = 0; i < n; i++)
                if (c0[0].data[i] != c1[0].data[i]) { diff = 1; break; }
        }
        check(diff, "different waveforms give different log-mel");

        // Encode a small mel chunk: 32 frames -> 16 -> 8 time tokens, width
        // 1536; deterministic and finite; reject wrong mel bin count.
        AudioMelChunk mc;
        mc.n_frames = 32;
        mc.n_mel = 128;
        mc.data = malloc(32 * 128 * sizeof *mc.data);
        check(mc.data != NULL, "mel fixture allocated");
        if (mc.data) {
            for (int f = 0; f < 32; f++)
                for (int m = 0; m < 128; m++)
                    mc.data[(size_t)m * 32 + f] = -1.0f + 0.1f * (float)((f + m) % 17);
            float *e0 = NULL, *e0b = NULL, *e1 = NULL;
            int t0 = 0, t0b = 0, t1 = 0;
            check(audio_encode_mel(a, &mc, &e0, &t0) == 0 && t0 == 8,
                  "gemma4a encode 32 mel frames -> 8 tokens");
            size_t ne = (size_t)t0 * (size_t)dim;
            check(e0 && all_finite(e0, ne), "gemma4a embedding is finite");
            check(audio_encode_mel(a, &mc, &e0b, &t0b) == 0 && t0b == t0 &&
                  e0b && !memcmp(e0, e0b, ne * sizeof *e0),
                  "same mel encodes to the same embedding");
            for (int i = 0; i < 32 * 128; i++) mc.data[i] = 0.25f * mc.data[i];
            check(audio_encode_mel(a, &mc, &e1, &t1) == 0 && t1 == t0 &&
                  e1, "gemma4a encode second mel");
            int ediff = 0;
            if (e1) for (size_t i = 0; i < ne; i++)
                if (e1[i] != e0[i]) { ediff = 1; break; }
            check(ediff, "different mel gives a different embedding");
            free(e0); free(e0b); free(e1);

            AudioMelChunk bad = mc;
            bad.n_mel = 64;
            float *eb = NULL;
            int tb = 0;
            check(audio_encode_mel(a, &bad, &eb, &tb) != 0 &&
                  audio_last_error()[0], "wrong mel bin count is rejected");
            free(mc.data);
        }

        // Convenience path: preprocess + encode equals preprocess then
        // encode_mel on the resulting chunk.
        float *emb = NULL;
        int nt = 0;
        check(audio_encode(a, s0, (size_t)ns, &emb, &nt) == 0 && nt > 0,
              "audio_encode preprocesses and encodes");
        int want_nt = 0;
        if (c0) {
            int frames = c0[0].n_frames;
            int t = frames;
            for (int i = 0; i < 2; i++) t = (t - 1) / 2 + 1;
            want_nt = t;
        }
        check(nt == want_nt, "audio_encode token count matches subsampling");
        check(emb && all_finite(emb, (size_t)nt * (size_t)dim),
              "audio_encode embedding is finite");
        free(emb);
        audio_mel_free(c0, n0);
        audio_mel_free(c1, n1);
    }
    free(s0); free(s1);

    // Malformed engine calls fail with a reason instead of crashing.
    float *bad = NULL;
    int nbad = 0;
    check(audio_encode(a, NULL, 0, &bad, &nbad) != 0 && audio_last_error()[0],
          "empty audio is rejected");

    // Optional numerical parity against llama.cpp (full 640-frame pattern):
    // the reference file is [n_tokens][dim] with a two-u32 header.
    const char *ref = getenv("KEPLER_AUDIO_REF");
    if (ref && *ref) {
        FILE *f = fopen(ref, "rb");
        check(f != NULL, "reference dump opens");
        if (f) {
            uint32_t hdr[2] = {0, 0};
            if (fread(hdr, 4, 2, f) != 2 || hdr[0] != 160 || hdr[1] != 1536) {
                check(0, "reference dump header is 160x1536");
            } else {
                size_t N = (size_t)hdr[0] * hdr[1];
                float *r = malloc(N * sizeof *r);
                AudioMelChunk mc;
                mc.n_frames = 640; mc.n_mel = 128;
                mc.data = malloc(640 * 128 * sizeof *mc.data);
                float *o = NULL;
                int no = 0;
                int ok = r && mc.data && fread(r, sizeof *r, N, f) == N;
                if (ok) {
                    for (size_t i = 0; i < 640u * 128u; i++) mc.data[i] = 1.0f;
                    ok = audio_encode_mel(a, &mc, &o, &no) == 0 && no == 160;
                }
                if (ok) {
                    double maxabs = 0.0;
                    for (size_t i = 0; i < N; i++) {
                        double d = fabs((double)o[i] - (double)r[i]);
                        if (d > maxabs) maxabs = d;
                    }
                    printf("info parity max abs diff = %.6g\n", maxabs);
                    check(maxabs < 1e-2, "640-frame all-ones mel matches reference");
                } else {
                    check(0, "reference parity encode failed");
                }
                free(r); free(mc.data); free(o);
            }
            fclose(f);
        }
    } else {
        printf("gemma4a parity: KEPLER_AUDIO_REF not set, skipped\n");
    }

    audio_free(a);

    // The same file reached through a model directory and kepler.json.
    char root[] = "/tmp/kepler-audio-dir-XXXXXX";
    if (mkdtemp(root)) {
        char j[1200], text[1400];
        snprintf(j, sizeof j, "%s/kepler.json", root);
        snprintf(text, sizeof text,
                 "{\"kind\":\"audio\",\"family\":\"gemma4a\","
                 "\"mmproj\":\"%s\"}\n", mmproj);
        write_file(j, text);
        AudioEngine *ad = audio_load(root);
        check(ad != NULL, "directory manifest loads the audio mmproj");
        check(ad && audio_text_dim(ad) == dim,
              "directory manifest gives the same projector");
        audio_free(ad);
        char cmd[600];
        snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
        if (system(cmd)) { /* best effort */ }
    }
}

int main(void) {
    manifest_checks();
    wav_checks();
    if (getenv("KLLM_TEST_FAST")) {
        printf("audio: checkpoint checks skipped (KLLM_TEST_FAST)\n");
        printf(fails ? "test_audio_gemma4: %d failure(s)\n"
                     : "test_audio_gemma4: all checks passed\n", fails);
        return fails ? 1 : 0;
    }

    const char *mmproj = getenv("KEPLER_AUDIO_MMPROJ");
    char path[512];
    if (!mmproj || !*mmproj) {
        const char *home = getenv("HOME");
        if (!home) { printf("audio: no HOME, skipped\n"); return fails ? 1 : 0; }
        snprintf(path, sizeof path,
                 "%s/models/gemma-4-E2B-it-mmproj-F16.gguf", home);
        mmproj = path;
    }
    FILE *f = fopen(mmproj, "rb");
    if (!f) {
        printf("audio: mmproj not found (%s), skipped\n", mmproj);
    } else {
        fclose(f);
        gemma4_checks(mmproj);
    }

    printf(fails ? "test_audio_gemma4: %d failure(s)\n"
                 : "test_audio_gemma4: all checks passed\n", fails);
    return fails ? 1 : 0;
}
