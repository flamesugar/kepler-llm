// vad_probe — run native GigaAM-v4 VAD on a 16 kHz mono PCM16 WAV.
//
//   vad_probe [--model DIR|FILE] [--threshold X] [--min-speech MS]
//             [--min-silence MS] [--pad MS] [--max-speech S] [--probs]
//             [--json] FILE.wav
//   vad_probe --info [--model DIR|FILE]
//
// Prints speech spans in samples and seconds plus probability diagnostics.
// onnxruntime is never involved.
#include "audio_capture.h"
#include "vad.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void usage(const char *exe) {
    fprintf(stderr,
            "usage: %s [--model DIR|FILE] [--threshold X] [--min-speech MS]\n"
            "          [--min-silence MS] [--pad MS] [--max-speech S]\n"
            "          [--probs] [--json] [--info] FILE.wav\n", exe);
}

int main(int argc, char **argv) {
    const char *model = NULL, *wav = NULL;
    VadOptions opts;
    vad_options_default(&opts);
    int info = 0, json = 0, show_probs = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--info")) info = 1;
        else if (!strcmp(argv[i], "--json")) json = 1;
        else if (!strcmp(argv[i], "--probs")) show_probs = 1;
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--threshold") && i + 1 < argc)
            opts.threshold = atof(argv[++i]);
        else if (!strcmp(argv[i], "--min-speech") && i + 1 < argc)
            opts.min_speech_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--min-silence") && i + 1 < argc)
            opts.min_silence_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pad") && i + 1 < argc)
            opts.speech_pad_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-speech") && i + 1 < argc)
            opts.max_speech_s = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            usage(argv[0]);
            return 0;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "vad_probe: bad option %s\n", argv[i]);
            return 2;
        } else {
            wav = argv[i];
        }
    }
    if (!wav && !info) { usage(argv[0]); return 2; }
    char err[512] = {0};
    double t0 = now_s();
    VadEngine *v = vad_open(model, err, sizeof err);
    if (!v) { fprintf(stderr, "vad_probe: %s\n", err); return 1; }
    double t1 = now_s();
    if (info) {
        printf("model: %s\n", vad_model_path(v));
        printf("ready: %d\n", vad_ready(v));
        printf("open:  %.2f s\n", t1 - t0);
    }
    if (!wav) { vad_close(v); return 0; }

    short *pcm = NULL;
    int n = 0, rate = 0, ch = 0;
    if (audio_read_wav(wav, &pcm, &n, &rate, &ch)) {
        fprintf(stderr, "vad_probe: cannot read %s: %s\n", wav, audio_error());
        vad_close(v);
        return 1;
    }
    if (rate != 16000 || ch != 1) {
        fprintf(stderr, "vad_probe: need 16 kHz mono PCM16 WAV (got %d Hz, "
                        "%d ch)\n", rate, ch);
        free(pcm);
        vad_close(v);
        return 2;
    }
    VadResult r;
    double t2 = now_s();
    int rc = vad_detect_pcm(v, pcm, n, &opts, &r, err, sizeof err);
    double t3 = now_s();
    if (rc) {
        fprintf(stderr, "vad_probe: %s\n", err);
        free(pcm);
        vad_close(v);
        return 1;
    }
    if (json) {
        printf("{\"samples\":%d,\"duration\":%.3f,\"elapsed\":%.3f,"
               "\"spans\":[", n, (double)n / 16000.0, t3 - t2);
        for (int i = 0; i < r.nspans; i++) {
            if (i) putchar(',');
            printf("{\"start\":%d,\"end\":%d,\"start_s\":%.3f,\"end_s\":%.3f}",
                   r.spans[i].start, r.spans[i].end,
                   (double)r.spans[i].start / 16000.0,
                   (double)r.spans[i].end / 16000.0);
        }
        printf("],\"probs\":%d}\n", r.nprobs);
    } else {
        printf("N %d dur %.3f\n", n, (double)n / 16000.0);
        printf("spans [");
        for (int i = 0; i < r.nspans; i++)
            printf("%s(%d, %d)", i ? ", " : "", r.spans[i].start, r.spans[i].end);
        printf("] [");
        for (int i = 0; i < r.nspans; i++)
            printf("%s(%.2f, %.2f)", i ? ", " : "",
                   (double)r.spans[i].start / 16000.0,
                   (double)r.spans[i].end / 16000.0);
        printf("]\n");
        if (r.nprobs > 0) {
            double sum = 0;
            int hot = 0;
            for (int i = 0; i < r.nprobs; i++) {
                sum += r.probs[i];
                if (r.probs[i] >= 0.5f) hot++;
            }
            printf("probs %d mean %.6f p>=.5 %d\n", r.nprobs,
                   sum / r.nprobs, hot);
            if (show_probs)
                for (int i = 0; i < r.nprobs; i++)
                    printf("  %d %.6f\n", i, (double)r.probs[i]);
        }
        printf("[vad_probe] open %.2f s, detect %.2f s (%.3f s audio)\n",
               t1 - t0, t3 - t2, (double)n / 16000.0);
    }
    vad_result_free(&r);
    free(pcm);
    vad_close(v);
    return 0;
}
