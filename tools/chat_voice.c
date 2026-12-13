// chat_voice.c — microphone input for `chat --mic`.
//
// Split out of tools/chat.c (R1 in PLAN-DRAFT §9). Recording uses
// audio_capture (arecord/parec child, energy VAD, WAV); transcription goes
// through KEPLER_ASR_CMD or the `kepler-asr` wrapper. The native ASR encoder
// (src/asr.c, P1.4) will replace the wrapper without changing this interface.
#include "chat_internal.h"
#include "audio_capture.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Is `name` an executable on PATH? Used to pick up `kepler-asr` without
// requiring the user to export KEPLER_ASR_CMD on every run.
static int on_path(const char *name) {
    const char *path = getenv("PATH");
    if (!path || !*name) return 0;
    char buf[PATH_MAX];
    const char *p = path;
    for (;;) {
        const char *c = strchr(p, ':');
        size_t n = c ? (size_t)(c - p) : strlen(p);
        if (n && n + strlen(name) + 2 < sizeof buf) {
            memcpy(buf, p, n);
            buf[n] = '/';
            snprintf(buf + n + 1, sizeof buf - n - 1, "%s", name);
            if (access(buf, X_OK) == 0) return 1;
        }
        if (!c) break;
        p = c + 1;
    }
    return 0;
}

// Transcribe an existing WAV through the configured recogniser. Returns a
// malloc'd transcript (trimmed), or NULL. `cmd` comes from KEPLER_ASR_CMD or
// the `kepler-asr` wrapper on PATH.
char *chat_voice_transcribe(const char *wav) {
    const char *cmd = getenv("KEPLER_ASR_CMD");
    if (!cmd || !*cmd) cmd = on_path("kepler-asr") ? "kepler-asr" : NULL;
    if (!cmd) {
        chat_log("[voice: no recogniser; install kepler-asr or set KEPLER_ASR_CMD "
                 "(native ASR is the next step)]\n");
        return NULL;
    }
    char line[4096];
    snprintf(line, sizeof line, "%s '%s'", cmd, wav);
    FILE *p = popen(line, "r");
    char *out = NULL;
    size_t n = 0;
    if (p) {
        char buf[1024];
        size_t r;
        while ((r = fread(buf, 1, sizeof buf, p)) > 0) {
            char *np = realloc(out, n + r + 1);
            if (!np) break;
            out = np;
            memcpy(out + n, buf, r);
            n += r;
        }
        pclose(p);
    }
    if (!out) return NULL;
    while (n && (out[n - 1] == '\n' || out[n - 1] == '\r' ||
                 out[n - 1] == ' ' || out[n - 1] == '\t'))
        out[--n] = 0;
    char *s = out;
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
    if (s != out) memmove(out, s, strlen(s) + 1);
    if (!*out) { free(out); return NULL; }
    chat_log("[voice: %s]\n", out);
    return out;
}

// Record one voice turn from the default microphone and transcribe it.
char *chat_voice_record(int max_ms) {
    AudioCapture *cap = audio_capture_open(16000);
    if (!cap) {
        chat_log("[voice: cannot open microphone: %s]\n", audio_error());
        return NULL;
    }
    chat_log("[voice: listening...]\n");
    AudioClip clip = {0};
    int rc = audio_record_until_silence(cap, 16000, max_ms, 700, &clip);
    audio_capture_close(cap);
    if (rc || clip.n == 0) {
        chat_log("[voice: no speech detected]\n");
        audio_clip_free(&clip);
        return NULL;
    }
    const char *dir = getenv("XDG_RUNTIME_DIR");
    if (!dir || !*dir) dir = "/tmp";
    char wav[PATH_MAX];
    snprintf(wav, sizeof wav, "%s/kepler-voice-%d.wav", dir, (int)getpid());
    if (audio_write_wav(wav, clip.pcm, clip.n, 16000)) {
        chat_log("[voice: %s]\n", audio_error());
        audio_clip_free(&clip);
        return NULL;
    }
    audio_clip_free(&clip);
    char *text = chat_voice_transcribe(wav);
    unlink(wav);
    return text;
}
