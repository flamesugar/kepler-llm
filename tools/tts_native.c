// tts_native — native VITS/Silero text-to-speech without onnxruntime or Python.
// Reads a model directory described by kepler.json (or legacy VITS
// model.onnx + vocab.json + config.json), writes a 16-bit WAV; --play sends
// the same PCM to the audio_output backend.
#include "audio_capture.h"
#include "audio_output.h"
#include "tts.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void usage(void) {
    printf("usage: tts_native [--model DIR|FILE] [--vocab FILE] [--config FILE]\n"
           "                  [--out FILE.wav] [--play] [--info] TEXT...\n"
           "  default model: %s\n"
           "  VITS and Silero v5.6 directories are detected by kepler.json;\n"
           "  --vocab/--config are only used by legacy VITS installs.\n",
           tts_default_model() ? tts_default_model() : "(unset)");
}

int main(int argc, char **argv) {
    const char *model = NULL, *vocab = NULL, *config = NULL, *out = "tts.wav";
    int play = 0, info = 0, i;
    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc) vocab = argv[++i];
        else if (!strcmp(argv[i], "--config") && i + 1 < argc) config = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--play")) play = 1;
        else if (!strcmp(argv[i], "--info")) info = 1;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(); return 0; }
        else if (argv[i][0] == '-' && argv[i][1]) { usage(); return 2; }
        else break;
    }
    if (i >= argc) { usage(); return 2; }

    char err[512] = {0};
    TtsEngine *t = tts_open(model, vocab, config, err, sizeof err);
    if (!t) { fprintf(stderr, "tts_native: %s\n", err); return 1; }
    if (info) {
        printf("model  %s\nvocab  %s\nconfig %s\nrate   %d Hz\n",
               model ? model : tts_default_model(),
               vocab ? vocab : tts_default_vocab(),
               config ? config : tts_default_config(), tts_rate(t));
        tts_close(t);
        return 0;
    }

    // Join the remaining arguments with single spaces.
    char text[4096];
    size_t pos = 0;
    text[0] = 0;
    for (; i < argc; i++) {
        size_t n = strlen(argv[i]);
        if (pos + n + 2 > sizeof text) { fprintf(stderr, "tts_native: text too long\n"); tts_close(t); return 2; }
        if (pos) text[pos++] = ' ';
        memcpy(text + pos, argv[i], n);
        pos += n;
        text[pos] = 0;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    float *pcm = NULL;
    size_t n = 0;
    if (tts_synthesize(t, text, &pcm, &n, err, sizeof err)) {
        fprintf(stderr, "tts_native: %s\n", err);
        tts_close(t);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (double)(t1.tv_sec - t0.tv_sec) +
                 (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;

    short *s16 = malloc(n * sizeof *s16);
    if (!s16) { free(pcm); tts_close(t); fprintf(stderr, "tts_native: oom\n"); return 1; }
    for (size_t k = 0; k < n; k++) {
        double v = pcm[k];
        if (v > 1) v = 1;
        if (v < -1) v = -1;
        s16[k] = (short)lrint(v * 32767.0);
    }
    int rate = tts_rate(t);
    if (audio_write_wav(out, s16, (int)n, rate)) {
        fprintf(stderr, "tts_native: cannot write %s\n", out);
        free(s16); free(pcm); tts_close(t);
        return 1;
    }
    printf("%s: %zu samples, %.2f s at %d Hz, synth %.3f s (RTF %.2f)\n",
           out, n, (double)n / (double)rate, rate, sec,
           sec / ((double)n / (double)rate));

    if (play) {
        AudioOutput *ao = audio_output_open(rate, 1);
        if (!ao) {
            fprintf(stderr, "tts_native: playback unavailable: %s\n", audio_output_error());
        } else {
            audio_output_write(ao, s16, (int)n);
            audio_output_close(ao);
        }
    }
    free(s16);
    free(pcm);
    tts_close(t);
    return 0;
}
