// chat_voice.c — microphone input for `chat --mic`.
//
// Split out of tools/chat.c (R1 in PLAN-DRAFT §9). Recording uses
// audio_capture (arecord/parec child, energy VAD, WAV); transcription goes
// through asr_cmd from chat.conf, KEPLER_ASR_CMD, or the `kepler-asr` wrapper.
// The native ASR encoder (src/asr.c, P1.4) will replace the wrapper without
// changing this interface.
#include "chat_internal.h"
#include "audio_capture.h"
#include "asr.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Status lines follow the configured interface language, like the rest of
// chat's chrome. Commands and environment variables stay English.
static int voice_ru(const ChatConfig *cfg) {
    return cfg && (!strcmp(cfg->lang, "ru") || !strcmp(cfg->lang, "russian"));
}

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

// Recogniser command: environment wins over chat.conf, then PATH.
static const char *asr_cmd(const ChatConfig *cfg) {
    const char *cmd = getenv("KEPLER_ASR_CMD");
    if (cmd && *cmd) return cmd;
    if (cfg && cfg->asr_cmd[0]) return cfg->asr_cmd;
    return on_path("kepler-asr") ? "kepler-asr" : NULL;
}

// Push the selected model and download policy into the bridge's environment.
// An explicitly exported variable still wins, so shell experiments are easy.
static void asr_env(const ChatConfig *cfg) {
    const char *m = getenv("KEPLER_ASR_MODEL");
    if ((!m || !*m) && cfg && cfg->asr_model[0])
        setenv("KEPLER_ASR_MODEL", cfg->asr_model, 1);
    if (!getenv("KEPLER_ASR_AUTO_PULL"))
        setenv("KEPLER_ASR_AUTO_PULL", cfg && cfg->asr_auto_pull ? "1" : "0", 1);
}

// Run the recogniser with `suffix` and collect stdout. Returns the trimmed,
// malloc'd output, or NULL.
static char *asr_run(const char *cmd, const char *suffix) {
    char line[4096];
    snprintf(line, sizeof line, "%s %s", cmd, suffix);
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
    return out;
}

// Transcribe an existing WAV through the configured recogniser.
char *chat_voice_transcribe(const char *wav, const ChatConfig *cfg) {
    const int ru = voice_ru(cfg);
    chat_log("[voice: %s...]\n", ru ? "распознаю" : "recognizing");
    // The native engine is the working path when its assets are present and the
    // user has not pinned an explicit external command. KEPLER_ASR_NATIVE=0
    // forces the bridge, =1 forces native even if discovery fails loudly.
    static AsrEngine *native;
    static int native_tried;
    const char *nat = getenv("KEPLER_ASR_NATIVE");
    int want_native = 1;
    if (nat && (!strcmp(nat, "0") || !strcmp(nat, "off") || !strcmp(nat, "no")))
        want_native = 0;
    if (getenv("KEPLER_ASR_CMD") || (cfg && cfg->asr_cmd[0]))
        want_native = 0;                       // explicit external command wins
    if (!nat && !want_native) want_native = 1;
    if (!nat && !asr_default_model()) want_native = 0;

    if (want_native) {
        if (!native_tried) {
            native_tried = 1;
            char err[512] = {0};
            chat_log("[voice: %s]\n", ru
                     ? "открываю нативный ASR (свои ядра, медленный CPU-эталон)..."
                     : "opening native ASR (own kernels, slow CPU baseline)...");
            native = asr_open(NULL, NULL, NULL, err, sizeof err);
            if (!native)
                chat_log(ru ? "[voice: нативный ASR недоступен: %s]\n"
                            : "[voice: native ASR unavailable: %s]\n", err);
        }
        if (native) {
            char err[512] = {0};
            char *text = asr_transcribe_wav(native, wav, err, sizeof err);
            if (text) {
                if (*text) chat_log("[voice: %s]\n", text);
                else {
                    chat_log(ru ? "[voice: (пустая расшифровка)]\n"
                                : "[voice: (empty transcript)]\n");
                    free(text); text = NULL;
                }
                return text;
            }
            chat_log(ru ? "[voice: ошибка нативного ASR: %s]\n"
                        : "[voice: native ASR error: %s]\n", err);
            // Fall through to the bridge if one exists.
        }
    }

    const char *cmd = asr_cmd(cfg);
    if (!cmd) {
        chat_log(ru ? "[voice: нет распознавателя; установите kepler-asr, "
                      "задайте asr_cmd в chat.conf или KEPLER_ASR_CMD]\n"
                    : "[voice: no recogniser; install kepler-asr, set asr_cmd in "
                      "chat.conf, or export KEPLER_ASR_CMD]\n");
        return NULL;
    }
    asr_env(cfg);
    char quoted[PATH_MAX + 8];
    snprintf(quoted, sizeof quoted, "'%s'", wav);
    char *text = asr_run(cmd, quoted);
    if (!text) return NULL;
    chat_log("[voice: %s]\n", text);
    return text;
}

// Record one voice turn from the default microphone and transcribe it.
// With a `stop_poll` callback the REPL holds the turn open for as long as the
// push-to-talk key is held (or the stop poll says the key was released).
char *chat_voice_record_ex(int max_ms, const ChatConfig *cfg,
                           int (*stop_poll)(void *), void *ctx) {
    AudioCapture *cap = audio_capture_open(16000);
    const int ru = voice_ru(cfg);
    if (!cap) {
        chat_log(ru ? "[voice: не удалось открыть микрофон: %s]\n"
                    : "[voice: cannot open microphone: %s]\n", audio_error());
        return NULL;
    }
    const char *src = getenv("KEPLER_AUDIO_SRC");
    const char *srcarg = src ? src : "";
    const char *stop = stop_poll
        ? (ru ? " (отпустите Ctrl+G — стоп)" : " (release Ctrl+G to stop)") : "";
    if (ru) {
        if (src && *src)
            chat_log("[voice: слушаю (%s)...%s]\n", srcarg, stop);
        else
            chat_log("[voice: слушаю...%s]\n", stop);
    } else {
        if (src && *src)
            chat_log("[voice: listening on %s...%s]\n", srcarg, stop);
        else
            chat_log("[voice: listening...%s]\n", stop);
    }
    AudioClip clip = {0};
    int hang = cfg && cfg->dict_silence > 0 ? cfg->dict_silence : 700;
    if (hang < 200) hang = 200;
    int rc = stop_poll
        ? audio_record_push_to_talk(cap, 16000, max_ms, &clip, stop_poll, ctx)
        : audio_record_until_silence(cap, 16000, max_ms, hang, &clip);
    audio_capture_close(cap);
    if (rc || clip.n == 0) {
        chat_log(ru ? "[voice: речь не обнаружена]\n"
                    : "[voice: no speech detected]\n");
        audio_clip_free(&clip);
        return NULL;
    }
    const char *dir = getenv("XDG_RUNTIME_DIR");
    if (!dir || !*dir) dir = "/tmp";
    char wav[PATH_MAX];
    snprintf(wav, sizeof wav, "%s/kepler-voice-%d.wav", dir, (int)getpid());
    if (audio_write_wav(wav, clip.pcm, clip.n, 16000)) {
        chat_log(ru ? "[voice: не удалось сохранить запись: %s]\n"
                    : "[voice: cannot save recording: %s]\n", audio_error());
        audio_clip_free(&clip);
        return NULL;
    }
    audio_clip_free(&clip);
    char *text = chat_voice_transcribe(wav, cfg);
    unlink(wav);
    return text;
}

char *chat_voice_record(int max_ms, const ChatConfig *cfg) {
    return chat_voice_record_ex(max_ms, cfg, NULL, NULL);
}

// Print the model catalogue with local-cache state.
int chat_voice_asr_list(const ChatConfig *cfg) {
    const char *nat = getenv("KEPLER_ASR_NATIVE");
    int native = !(nat && (!strcmp(nat, "0") || !strcmp(nat, "off") || !strcmp(nat, "no")));
    if (native && !getenv("KEPLER_ASR_CMD") && !(cfg && cfg->asr_cmd[0])) {
        const char *m = asr_default_model();
        if (m) {
            printf("native recogniser (own kernels, no onnxruntime):\n");
            printf("  model: %s\n", m);
            const char *v = asr_default_vocab();
            const char *b = asr_default_mel();
            if (v) printf("  vocab: %s\n", v);
            if (b) printf("  mel:   %s\n", b);
            printf("  hint:  KEPLER_ASR_NATIVE=0 uses the kepler-asr bridge; "
                   "tools/asr_export.py writes the mel matrix\n");
        }
    }
    const char *cmd = asr_cmd(cfg);
    if (!cmd) {
        if (native && asr_default_model()) return 0;
        chat_log(voice_ru(cfg) ? "[voice: нет распознавателя; установите "
                                 "kepler-asr или задайте asr_cmd]\n"
                               : "[voice: no recogniser; install kepler-asr "
                                 "or set asr_cmd]\n");
        return 1;
    }
    asr_env(cfg);
    char *out = asr_run(cmd, "--list");
    if (!out) return native && asr_default_model() ? 0 : 1;
    fputs(out, stdout);
    free(out);
    return 0;
}

// Download one model now (the explicit alternative to on-first-use pulling).
int chat_voice_asr_pull(const ChatConfig *cfg, const char *model) {
    const char *cmd = asr_cmd(cfg);
    if (!cmd) {
        chat_log(voice_ru(cfg) ? "[voice: нет распознавателя; установите "
                                 "kepler-asr или задайте asr_cmd]\n"
                               : "[voice: no recogniser; install kepler-asr "
                                 "or set asr_cmd]\n");
        return 1;
    }
    char arg[256];
    snprintf(arg, sizeof arg, "--pull '%s'", model);
    asr_env(cfg);
    char line[4096];
    snprintf(line, sizeof line, "%s %s", cmd, arg);
    return system(line) == 0 ? 0 : 1;
}
