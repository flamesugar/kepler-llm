// audio_probe — record from the default microphone, trim silence, write WAV.
//
//   audio_probe [--out FILE] [--rate N] [--max-ms N] [--hang-ms N]
//
// Useful before the ASR frontend lands: it proves capture works on the box and
// produces a 16 kHz mono WAV that any recogniser can consume.
#include "audio_capture.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void usage(const char *exe) {
    fprintf(stderr,
            "usage: %s [--out FILE] [--rate N] [--max-ms N] [--hang-ms N]\n"
            "  records the default input, trims silence, writes a mono WAV\n",
            exe);
}

int main(int argc, char **argv) {
    const char *out = "audio.wav";
    int rate = 16000, max_ms = 10000, hang_ms = 700;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--rate") && i + 1 < argc) rate = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-ms") && i + 1 < argc) max_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--hang-ms") && i + 1 < argc) hang_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(argv[0]); return 0; }
        else { usage(argv[0]); return 1; }
    }
    AudioCapture *cap = audio_capture_open(rate);
    if (!cap) {
        fprintf(stderr, "audio_probe: cannot open microphone: %s\n", audio_error());
        return 1;
    }
    fprintf(stderr, "audio_probe: listening (up to %d ms, %d Hz mono)...\n", max_ms, rate);
    AudioClip clip = {0};
    int rc = audio_record_until_silence(cap, rate, max_ms, hang_ms, &clip);
    audio_capture_close(cap);
    if (rc) {
        fprintf(stderr, "audio_probe: capture failed: %s\n", audio_error());
        return 1;
    }
    if (clip.n == 0) {
        fprintf(stderr, "audio_probe: no speech detected\n");
        return 2;
    }
    int peak = 0;
    for (int i = 0; i < clip.n; i++) {
        int v = clip.pcm[i] < 0 ? -clip.pcm[i] : clip.pcm[i];
        if (v > peak) peak = v;
    }
    if (audio_write_wav(out, clip.pcm, clip.n, rate)) {
        fprintf(stderr, "audio_probe: %s\n", audio_error());
        audio_clip_free(&clip);
        return 1;
    }
    printf("wrote %s: %d samples (%.2f s), peak %d\n",
           out, clip.n, (double)clip.n / rate, peak);
    audio_clip_free(&clip);
    return 0;
}
