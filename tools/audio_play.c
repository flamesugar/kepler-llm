// audio_play — play a 16-bit PCM WAV through the default sound server.
//
//   audio_play FILE.wav
//
// The playback counterpart of audio_probe: it proves the output path
// (pipe → pw-play/pacat/aplay) before the native TTS decoder lands. Set
// AUDIO_OUT_CMD to override the backend (the same knob tests use).
#include "audio_capture.h"
#include "audio_output.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *exe) {
    fprintf(stderr, "usage: %s FILE.wav\n  plays a 16-bit PCM WAV\n", exe);
}

int main(int argc, char **argv) {
    const char *path = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            usage(argv[0]);
            return 0;
        }
        if (!path) path = argv[i];
        else { usage(argv[0]); return 1; }
    }
    if (!path) { usage(argv[0]); return 1; }

    short *pcm = NULL;
    int frames = 0, rate = 0, channels = 0;
    if (audio_read_wav(path, &pcm, &frames, &rate, &channels)) {
        fprintf(stderr, "audio_play: %s\n", audio_error());
        return 1;
    }
    AudioOutput *out = audio_output_open(rate, channels);
    if (!out) {
        fprintf(stderr, "audio_play: %s\n", audio_output_error());
        free(pcm);
        return 1;
    }
    const int block = 4096;
    int done = 0;
    for (; done < frames; done += block) {
        int n = frames - done < block ? frames - done : block;
        if (audio_output_write(out, pcm + (size_t)done * channels, n)) {
            fprintf(stderr, "audio_play: %s\n", audio_output_error());
            break;
        }
    }
    audio_output_close(out);
    free(pcm);
    if (done < frames) return 1;
    fprintf(stderr, "played %s: %d frames, %d Hz, %d ch (%.2f s)\n",
            path, frames, rate, channels, (double)frames / rate);
    return 0;
}
