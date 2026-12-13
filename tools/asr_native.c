// asr_native — transcribe a WAV on the engine's own ONNX executor.
//
//   asr_native FILE.wav                 discover the GigaAM-v4 model and assets
//   asr_native --model M --vocab V --mel B FILE.wav
//   asr_native --info                   print discovered paths and engine state
//
// Prints the transcript on stdout. onnxruntime is never involved.
#include "asr.h"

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
    int info = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--info")) info = 1;
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc) vocab = argv[++i];
        else if (!strcmp(argv[i], "--mel") && i + 1 < argc) mel = argv[++i];
        else if (argv[i][0] == '-') { fprintf(stderr, "asr_native: bad option %s\n", argv[i]); return 2; }
        else wav = argv[i];
    }

    if (info) {
        const char *pm = model ? model : asr_default_model();
        const char *pv = vocab ? vocab : asr_default_vocab();
        const char *pb = mel ? mel : asr_default_mel();
        printf("model: %s\n", pm ? pm : "(none)");
        printf("vocab: %s\n", pv ? pv : "(none)");
        printf("mel:   %s\n", pb ? pb : "(none)");
    }
    if (!wav && !info) {
        fprintf(stderr, "usage: asr_native [--model M --vocab V --mel B] FILE.wav | --info\n");
        return 2;
    }

    char err[512] = {0};
    double t0 = now_s();
    AsrEngine *a = asr_open(model, vocab, mel, err, sizeof err);
    if (!a) { fprintf(stderr, "asr_native: %s\n", err); return 1; }
    double t1 = now_s();
    if (!wav) {
        printf("engine ready in %.2f s\n", t1 - t0);
        asr_close(a);
        return 0;
    }
    char *text = asr_transcribe_wav(a, wav, err, sizeof err);
    double t2 = now_s();
    asr_close(a);
    if (!text) { fprintf(stderr, "asr_native: %s\n", err); return 1; }
    printf("%s\n", text);
    fprintf(stderr, "[asr_native] open %.2f s, transcribe %.2f s\n", t1 - t0, t2 - t1);
    free(text);
    return 0;
}
