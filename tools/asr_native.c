// asr_native — transcribe a WAV on the engine's own ONNX executor.
//
//   asr_native FILE.wav                 discover the GigaAM-v4 model and assets
//   asr_native --model M --vocab V --mel B FILE.wav
//   asr_native --info                   print discovered paths and engine state
//   asr_native --repeat N FILE.wav      transcribe N times (warm-cache timing)
//   asr_native --stream FILE.wav        stateful streaming (or windowed) transcription
//
// Prints the transcript on stdout. onnxruntime is never involved.
#include "asr.h"
#include "audio_capture.h"
#include "onnx_gpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    const char *model = NULL, *vocab = NULL, *mel = NULL, *wav = NULL;
    int info = 0, repeat = 1, stream = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--info")) info = 1;
        else if (!strcmp(argv[i], "--stream")) stream = 1;
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc) vocab = argv[++i];
        else if (!strcmp(argv[i], "--mel") && i + 1 < argc) mel = argv[++i];
        else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) repeat = atoi(argv[++i]);
        else if (argv[i][0] == '-') { fprintf(stderr, "asr_native: bad option %s\n", argv[i]); return 2; }
        else wav = argv[i];
    }

    if (info) {
        const char *pm = model ? model : asr_default_model();
        printf("model: %s\n", pm ? pm : "(none)");
    }
    if (!wav && !info) {
        fprintf(stderr, "usage: asr_native [--model M --vocab V --mel B] [--repeat N] [--stream] FILE.wav | --info\n");
        return 2;
    }

    char err[512] = {0};
    double t0 = now_s();
    AsrEngine *a = asr_open(model, vocab, mel, err, sizeof err);
    if (!a) { fprintf(stderr, "asr_native: %s\n", err); return 1; }
    double t1 = now_s();
    if (info) {
        printf("engine: %s\n", asr_mode_name(asr_mode(a)));
        const char *vp = asr_vocab_path(a);
        const char *mp = asr_mel_path(a);
        if (vp) printf("vocab: %s\n", vp);
        if (mp) printf("mel:   %s\n", mp);
        const char *dec = asr_decoder_path(a);
        const char *jnt = asr_joint_path(a);
        if (dec) printf("decoder: %s\n", dec);
        if (jnt) printf("joint: %s\n", jnt);
        if (asr_streaming(a)) {
            printf("frontend: %s\n", asr_frontend_path(a));
            printf("context: %d ms\n", asr_stream_context_ms(a));
        }
    }
    if (!wav) {
        printf("engine ready in %.2f s\n", t1 - t0);
        asr_close(a);
        return 0;
    }
    if (stream) {
        short *pcm = NULL;
        int n = 0, rate = 0, channels = 0;
        if (audio_read_wav(wav, &pcm, &n, &rate, &channels)) {
            fprintf(stderr, "asr_native: cannot read %s\n", wav);
            asr_close(a);
            return 1;
        }
        if (rate != 16000 || channels != 1) {
            fprintf(stderr, "asr_native: --stream needs 16 kHz mono PCM16\n");
            free(pcm); asr_close(a);
            return 2;
        }
        char serr[512] = {0};
        AsrStream *st = asr_stream_open(a, serr, sizeof serr);
        if (!st) { fprintf(stderr, "asr_native: %s\n", serr); free(pcm); asr_close(a); return 1; }
        char *text = NULL;
        int pos = 0;
        while (pos < n) {
            int chunk = n - pos < 320 ? n - pos : 320;   // 20 ms capture blocks
            if (asr_stream_push(st, pcm + pos, chunk)) {
                fprintf(stderr, "asr_native: oom\n"); break;
            }
            pos += chunk;
            if (asr_stream_ready(st, 0)) {
                double u0 = now_s();
                free(text);
                text = asr_stream_update(st, 0, err, sizeof err);
                if (!text) { fprintf(stderr, "asr_native: %s\n", err); break; }
                if (getenv("ASR_STREAM_SHOW"))
                    fprintf(stderr, "[stream %.1fs, %.2fs work] %s\n",
                            (pos - 1) / 16000.0, now_s() - u0, text);
            }
        }
        if (!text || !err[0]) {
            double u0 = now_s();
            free(text);
            text = asr_stream_update(st, 1, err, sizeof err);
            if (getenv("ASR_STREAM_SHOW"))
                fprintf(stderr, "[stream final %.1fs, %.2fs work] %s\n",
                        n / 16000.0, now_s() - u0, text ? text : err);
        }
        asr_stream_close(st);
        free(pcm);
        asr_close(a);
        if (!text) { fprintf(stderr, "asr_native: %s\n", err); return 1; }
        printf("%s\n", text);
        fprintf(stderr, "[asr_native] stream %.2f s audio in %.2f s\n",
                n / 16000.0, now_s() - t1);
        free(text);
        return 0;
    }
    double best = 0, t2 = 0;
    char *text = NULL;
    for (int i = 0; i < repeat; i++) {
        double t = now_s();
        free(text);
        text = asr_transcribe_wav(a, wav, err, sizeof err);
        t2 = now_s();
        if (!text) break;
        if (i == 0 || t2 - t > best) best = t2 - t;
        fprintf(stderr, "[asr_native] run %d transcribe %.2f s\n", i + 1, t2 - t);
        if (getenv("OX_GPU_STATS")) og_print_stats();
    }
    asr_close(a);
    if (!text) { fprintf(stderr, "asr_native: %s\n", err); return 1; }
    printf("%s\n", text);
    fprintf(stderr, "[asr_native] open %.2f s, transcribe %.2f s (worst %.2f s)\n",
            t1 - t0, t2 - t1, best);
    free(text);
    return 0;
}
