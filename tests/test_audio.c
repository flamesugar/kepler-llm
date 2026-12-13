// test_audio — VAD bounds and WAV round-trip without a microphone.
#include "audio_capture.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

int main(void) {
    const int rate = 16000;
    // 0.5 s silence, 0.4 s 440 Hz tone, 0.7 s silence.
    int n = rate * 160 / 100;
    short *pcm = calloc((size_t)n, sizeof(short));
    if (!pcm) return 1;
    int tone_start = rate / 2, tone_n = rate * 40 / 100;
    for (int i = 0; i < tone_n; i++)
        pcm[tone_start + i] = (short)(12000.0 * sin(2.0 * M_PI * 440.0 * i / rate));

    int start = 0, end = 0;
    int found = audio_vad_bounds(pcm, n, rate, 150, &start, &end);
    check(found == 1, "vad: finds the tone");
    check(start >= tone_start - rate / 20 && start <= tone_start + rate / 20,
          "vad: start is near the tone");
    check(end >= tone_start + tone_n - rate / 20 &&
          end <= tone_start + tone_n + rate / 20, "vad: end is near the tone");

    short *quiet = calloc((size_t)rate, sizeof(short));
    check(quiet && audio_vad_bounds(quiet, rate, rate, 150, &start, &end) == 0,
          "vad: silence has no speech");
    free(quiet);

    // VAD noise floor adapts to a quiet block and arms on a loud one.
    VadParams v;
    vad_defaults(&v);
    double rms = 0;
    short loud[320];
    for (int i = 0; i < 320; i++) loud[i] = (short)(8000.0 * sin(2.0 * M_PI * 300.0 * i / rate));
    check(vad_block(&v, pcm, 320, &rms) == 0, "vad block: silence is quiet");
    check(vad_block(&v, loud, 320, &rms) == 1, "vad block: tone is speech");

    char path[] = "/tmp/test_audio_XXXXXX.wav";
    int fd = mkstemps(path, 4);
    check(fd >= 0, "wav: temp file");
    if (fd >= 0) close(fd);
    check(audio_write_wav(path, pcm + tone_start, tone_n, rate) == 0, "wav: write");
    FILE *f = fopen(path, "rb");
    check(f != NULL, "wav: reopen");
    if (f) {
        unsigned char h[44];
        check(fread(h, 1, sizeof h, f) == sizeof h, "wav: header");
        check(!memcmp(h, "RIFF", 4) && !memcmp(h + 8, "WAVEfmt ", 8), "wav: magic");
        unsigned rate_u = 0, data = 0;
        memcpy(&rate_u, h + 24, 4);
        memcpy(&data, h + 40, 4);
        check(rate_u == (unsigned)rate, "wav: sample rate");
        check(data == (unsigned)tone_n * 2u, "wav: data length");
        fseek(f, 0, SEEK_END);
        check(ftell(f) == 44 + tone_n * 2, "wav: file length");
        fclose(f);
    }
    unlink(path);
    free(pcm);

    printf("\n%s (%d failures)\n", fails ? "audio: FAILED" : "audio: passed", fails);
    return fails ? 1 : 0;
}
