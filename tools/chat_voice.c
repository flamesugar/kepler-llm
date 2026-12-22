// chat_voice.c — microphone input for `chat --mic`.
//
// Recording uses audio_capture (arecord/parec child, energy VAD, WAV).
// Transcription uses the native ASR engine (src/asr.c) when its model is
// installed, otherwise an external command from chat.conf, KEPLER_ASR_CMD or
// the `kepler-asr` wrapper.
#include "chat_internal.h"
#include "audio_capture.h"
#include "asr.h"
#include "gpu.h"
#include "vad.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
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

// Native VAD availability. The capture loop still uses the cheap energy VAD
// to end a turn; when the GigaAM VAD model is installed, its exact segmenter
// tightens the finished clip before ASR. Without a model the energy-trimmed
// clip is used unchanged, so `--mic` and hands-free keep working offline.
static VadEngine *g_vad;
static int g_vad_tried;
static char g_vad_err[512];

static VadEngine *native_vad_get(int ru, int log) {
    const char *off = getenv("KEPLER_VAD");
    if (off && (!strcmp(off, "0") || !strcmp(off, "off") ||
                !strcmp(off, "no")))
        return NULL;
    if (!g_vad_tried) {
        g_vad_tried = 1;
        if (!vad_default_model()) return NULL;
        g_vad = vad_open(NULL, g_vad_err, sizeof g_vad_err);
        if (!g_vad && log)
            chat_log(ru ? "[voice: нативный VAD недоступен: %s]\n"
                        : "[voice: native VAD unavailable: %s]\n", g_vad_err);
    }
    return g_vad;
}

// Streaming VAD early endpoint for silence-terminated listening. The energy
// VAD still owns the longer hang fallback; while speaking, blocks are fed
// into a native VadStream and, once the energy VAD reports a real pause, a
// model step confirms the endpoint from the tail probabilities. The pause
// must be long enough for a sentence (or a breath after the wake word), not
// just a short gap between words: an 80 ms probe cut normal phrases in half.
// This trims the fixed fallback when the native model is installed and
// changes nothing when it is not (or with KEPLER_VAD=0).
#define VOICE_EARLY_PROBE_MS 900
#define VOICE_WAKE_PROBE_MS  4000   // hands-free: allow a ~4 s thinking/breath pause
#define VOICE_WAKE_FAST_MS   900    // complete request: hybrid energy+semantic pause
#define VOICE_HANG_MS        1600
#define VOICE_WAKE_HANG_MS   4400
#define VOICE_VAD_WINDOW_MS  2000
#define VOICE_VAD_ENDPOINT_MS 400
#define VOICE_PREROLL_N      8000   // 500 ms before speech onset for ASR
#define VOICE_GATE_HOLD_N    9600   // keep feeding streaming ASR for 600 ms of silence

typedef struct {
    VadStream *stream;
    int failed;
    int min_silence_ms;
} VoiceEarlyVad;

static int voice_early_vad_block(void *ctx, const short *pcm, int n,
                                 int speech, int silence_ms, int fast_ok) {
    VoiceEarlyVad *e = ctx;
    if (!e || !e->stream || e->failed) return 0;
    char err[256] = {0};
    if (vad_stream_push_pcm(e->stream, pcm, n, err, sizeof err)) {
        e->failed = 1;
        return 0;
    }
    int need = e->min_silence_ms > 0 ? e->min_silence_ms : VOICE_EARLY_PROBE_MS;
    if (fast_ok && need > VOICE_WAKE_FAST_MS) need = VOICE_WAKE_FAST_MS;
    if (!speech || silence_ms < need) return 0;
    int r = vad_stream_step(e->stream, err, sizeof err);
    if (r < 0) {
        e->failed = 1;
        return 0;
    }
    return r > 0 && vad_stream_endpoint(e->stream);
}

static void native_vad_trim(AudioClip *clip, const ChatConfig *cfg) {
    if (!clip || clip->n <= 0 || clip->rate != 16000) return;
    VadEngine *v = native_vad_get(voice_ru(cfg), 1);
    if (!v) return;
    VadResult r;
    char err[512] = {0};
    if (vad_detect_pcm(v, clip->pcm, clip->n, NULL, &r, err, sizeof err)) {
        chat_log(voice_ru(cfg) ? "[voice: ошибка нативного VAD: %s]\n"
                               : "[voice: native VAD error: %s]\n", err);
        return;
    }
    if (r.nspans > 0) {
        int start = r.spans[0].start;
        int end = r.spans[r.nspans - 1].end;
        if (start < 0) start = 0;
        if (end > clip->n) end = clip->n;
        if (end > start && (start > 0 || end < clip->n)) {
            memmove(clip->pcm, clip->pcm + start,
                    (size_t)(end - start) * sizeof *clip->pcm);
            clip->n = end - start;
        }
    }
    vad_result_free(&r);
}

// Native ASR availability and one shared engine for the process. Opening it
// on first use keeps startup cheap; the streaming worker uses the same engine
// after binding the GPU context to its own thread.
static AsrEngine *g_native;
static int g_native_tried;
static char g_native_err[512];

static int native_wanted(const ChatConfig *cfg) {
    const char *nat = getenv("KEPLER_ASR_NATIVE");
    if (nat && (!strcmp(nat, "0") || !strcmp(nat, "off") || !strcmp(nat, "no")))
        return 0;
    if (getenv("KEPLER_ASR_CMD") || (cfg && cfg->asr_cmd[0]))
        return 0;                       // explicit external command wins
    if (nat && *nat) return 1;          // =1: force native even if discovery fails
    return asr_default_model() != NULL;
}

static AsrEngine *native_get(const ChatConfig *cfg, int ru, int log) {
    if (!native_wanted(cfg)) return NULL;
    if (!g_native_tried) {
        g_native_tried = 1;
        if (log)
            chat_log("[voice: %s]\n", ru
                     ? "открываю нативный ASR (свои ядра, медленный CPU-эталон)..."
                     : "opening native ASR (own kernels, slow CPU baseline)...");
        g_native = asr_open(NULL, NULL, NULL, g_native_err, sizeof g_native_err);
        if (!g_native && log)
            chat_log(ru ? "[voice: нативный ASR недоступен: %s]\n"
                        : "[voice: native ASR unavailable: %s]\n", g_native_err);
    }
    return g_native;
}

// Transcribe an existing WAV through the configured recogniser.
char *chat_voice_transcribe(const char *wav, const ChatConfig *cfg) {
    const int ru = voice_ru(cfg);
    chat_log("[voice: %s...]\n", ru ? "распознаю" : "recognizing");
    if (native_wanted(cfg)) {
        AsrEngine *native = native_get(cfg, ru, 1);
        if (native) {
            gpu_bind_thread();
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

// ---- live (windowed) dictation -------------------------------------------
//
// The capture loop runs on the caller's thread and must keep polling the
// push-to-talk key, so inference runs on a small worker thread. Captured
// blocks go into a queue; the worker feeds the AsrStream and publishes the
// latest cumulative hypothesis under a mutex. The capture loop drains the
// published text on the caller's thread, where updating the terminal/UI is
// safe.

typedef struct {
    AsrEngine *asr;
    int started, failed, quit, finish, done;
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    short *q;
    int qn, qcap;
    char *partial;
    char *final_text;
    unsigned gen, seen;
    char err[512];
    void (*on_partial)(void *, const char *);
    void *pctx;
    char wake[64];             // non-empty: gate on streaming partials
    int wake_heard;
} VoiceStream;

// Caller holds `v->mu`. Sticky: once a partial/final matches the wake word,
// later revisions cannot unhear it.
static void voice_stream_mark_wake(VoiceStream *v, const char *text) {
    if (!v->wake[0] || v->wake_heard || !text) return;
    if (speech_wake_match(text, v->wake)) v->wake_heard = 1;
}

static int voice_stream_wake_seen(VoiceStream *v) {
    pthread_mutex_lock(&v->mu);
    int seen = v->wake_heard;
    pthread_mutex_unlock(&v->mu);
    return seen;
}

// True while the streaming transcript still consists only of the wake word
// (for example "Кеплер," followed by a thinking pause). The early endpoint
// must not end such a turn; the user is about to say the request.
static int voice_stream_wake_only(VoiceStream *v) {
    if (!v->wake[0]) return 0;
    pthread_mutex_lock(&v->mu);
    char *p = v->partial ? strdup(v->partial) : NULL;
    int heard = v->wake_heard;
    pthread_mutex_unlock(&v->mu);
    if (!p) return heard;
    int only = speech_wake_match(p, v->wake) != 0;
    char *rest = speech_wake_strip(p, v->wake);
    if (rest) only = 0;
    free(rest);
    free(p);
    return only;
}

// True when the streaming partial already carries a semantically complete
// request after the wake word. The VAD still has to confirm the pause; this
// only chooses between the short hybrid endpoint and the full 4 s fallback.
static int voice_stream_request_complete(VoiceStream *v) {
    if (!v || !v->wake[0]) return 0;
    pthread_mutex_lock(&v->mu);
    char *p = v->partial ? strdup(v->partial) : NULL;
    pthread_mutex_unlock(&v->mu);
    if (!p) return 0;
    int complete = speech_request_complete(p, v->wake);
    free(p);
    return complete;
}

static void *voice_stream_worker(void *arg) {
    VoiceStream *v = arg;
    gpu_bind_thread();
    char err[512] = {0};
    AsrStream *st = asr_stream_open(v->asr, err, sizeof err);
    if (!st) {
        pthread_mutex_lock(&v->mu);
        snprintf(v->err, sizeof v->err, "%s", err);
        v->failed = 1;
        v->done = 1;
        pthread_mutex_unlock(&v->mu);
        return NULL;
    }
    for (;;) {
        pthread_mutex_lock(&v->mu);
        while (!v->quit && v->qn == 0)
            pthread_cond_wait(&v->cv, &v->mu);
        if (v->qn == 0) {
            pthread_mutex_unlock(&v->mu);
            break;
        }
        int n = v->qn;
        int prc = asr_stream_push(st, v->q, n);
        v->qn = 0;
        if (prc) {
            snprintf(v->err, sizeof v->err, "asr: oom");
            v->failed = 1;
        }
        int failed = v->failed;
        int run = !failed && asr_stream_ready(st, 0);
        pthread_mutex_unlock(&v->mu);
        if (failed) break;
        if (!run) continue;
        err[0] = 0;
        char *txt = asr_stream_update(st, 0, err, sizeof err);
        if (!txt) {
            pthread_mutex_lock(&v->mu);
            snprintf(v->err, sizeof v->err, "%s", err);
            v->failed = 1;
            v->done = 1;
            pthread_mutex_unlock(&v->mu);
            break;
        }
        pthread_mutex_lock(&v->mu);
        free(v->partial);
        v->partial = txt;
        v->gen++;
        voice_stream_mark_wake(v, txt);
        pthread_mutex_unlock(&v->mu);
    }
    pthread_mutex_lock(&v->mu);
    int finish = v->quit && v->finish && !v->failed;
    pthread_mutex_unlock(&v->mu);
    if (finish) {
        err[0] = 0;
        char *txt = asr_stream_update(st, 1, err, sizeof err);
        pthread_mutex_lock(&v->mu);
        if (!txt) {
            snprintf(v->err, sizeof v->err, "%s", err);
            v->failed = 1;
        } else {
            v->final_text = txt;
            voice_stream_mark_wake(v, txt);
        }
        pthread_mutex_unlock(&v->mu);
    }
    asr_stream_close(st);
    pthread_mutex_lock(&v->mu);
    v->done = 1;
    pthread_mutex_unlock(&v->mu);
    return NULL;
}

static int voice_stream_start(VoiceStream *v, AsrEngine *asr,
                              void (*on_partial)(void *, const char *),
                              void *pctx, const char *wake) {
    memset(v, 0, sizeof *v);
    v->asr = asr;
    v->on_partial = on_partial;
    v->pctx = pctx;
    if (wake && *wake)
        snprintf(v->wake, sizeof v->wake, "%s", wake);
    pthread_mutex_init(&v->mu, NULL);
    pthread_cond_init(&v->cv, NULL);
    if (pthread_create(&v->th, NULL, voice_stream_worker, v)) {
        pthread_cond_destroy(&v->cv);
        pthread_mutex_destroy(&v->mu);
        return -1;
    }
    v->started = 1;
    return 0;
}

static void voice_stream_release(VoiceStream *v) {
    pthread_cond_destroy(&v->cv);
    pthread_mutex_destroy(&v->mu);
    free(v->q);
    free(v->partial);
    free(v->final_text);
    v->q = NULL;
    v->partial = NULL;
    v->final_text = NULL;
    v->started = 0;
}

static void voice_stream_stop(VoiceStream *v) {
    if (!v->started) return;
    pthread_mutex_lock(&v->mu);
    v->quit = 1;
    v->finish = 0;
    pthread_cond_signal(&v->cv);
    pthread_mutex_unlock(&v->mu);
    pthread_join(v->th, NULL);
    voice_stream_release(v);
}

// Graceful finish used by the wake gate: drain queued blocks, flush the
// streaming tail and return the final cumulative transcript. Returns 0 on
// success, -1 on a worker/model failure (the caller then falls back to the
// full-clip ASR pass).
static int voice_stream_finish(VoiceStream *v, char **final, int *wake_heard,
                               char *err, size_t cap) {
    if (final) *final = NULL;
    if (wake_heard) *wake_heard = 0;
    if (!v->started) {
        if (err && cap) snprintf(err, cap, "streaming ASR not started");
        return -1;
    }
    pthread_mutex_lock(&v->mu);
    v->quit = 1;
    v->finish = 1;
    pthread_cond_signal(&v->cv);
    pthread_mutex_unlock(&v->mu);
    pthread_join(v->th, NULL);
    pthread_mutex_lock(&v->mu);
    int failed = v->failed;
    if (failed) {
        if (err && cap)
            snprintf(err, cap, "%s",
                     v->err[0] ? v->err : "streaming ASR failed");
    } else {
        if (final) {
            *final = v->final_text;
            v->final_text = NULL;
        }
        if (wake_heard) *wake_heard = v->wake_heard;
    }
    pthread_mutex_unlock(&v->mu);
    voice_stream_release(v);
    return failed ? -1 : 0;
}

// Capture-thread side: queue the block, and if the worker published a newer
// hypothesis deliver it to the UI callback on this thread.
static void voice_stream_feed(void *ctx, const short *pcm, int n) {
    VoiceStream *v = ctx;
    char *fresh = NULL;
    pthread_mutex_lock(&v->mu);
    if (v->qn + n > v->qcap) {
        int cap = v->qcap ? v->qcap : 16000;
        while (cap < v->qn + n) cap *= 2;
        short *nq = realloc(v->q, sizeof(short) * (size_t)cap);
        if (nq) { v->q = nq; v->qcap = cap; }
    }
    if (v->qn + n <= v->qcap) {
        memcpy(v->q + v->qn, pcm, sizeof(short) * (size_t)n);
        v->qn += n;
        pthread_cond_signal(&v->cv);
    }
    if (v->partial && v->gen != v->seen) {
        v->seen = v->gen;
        fresh = strdup(v->partial);
    }
    pthread_mutex_unlock(&v->mu);
    if (fresh && v->on_partial) v->on_partial(v->pctx, fresh);
    free(fresh);
}

// Silence-terminated capture probe combining the early native VAD with the
// streaming wake gate. Every block (including the calibration preamble) goes
// to the gate: the stateful streaming frontend needs a short leading silence
// to encode the first frames without clipping the first syllable.
typedef struct {
    VoiceEarlyVad *early;
    VoiceStream *vs;
    ChatVoiceWakeFn on_wake;
    void *wake_ctx;
    int wake_fired;
    int gate_stream;           // wake-gated: only feed ASR around speech
    int active;
    int seen_n;
    double noise;
    int loud_run;
    int quiet_n;               // trailing quiet samples while gate is active
    int active_n;              // continuous loud samples before wake word
    short preroll[VOICE_PREROLL_N];
    int pre_n;
} VoiceProbeCtx;

// Append a block to the pre-speech ring, dropping the oldest samples when full.
static void probe_preroll_add(VoiceProbeCtx *p, const short *pcm, int n) {
    if (n <= 0) return;
    if (n > VOICE_PREROLL_N) {
        pcm += n - VOICE_PREROLL_N;
        n = VOICE_PREROLL_N;
    }
    if (p->pre_n + n > VOICE_PREROLL_N) {
        int drop = p->pre_n + n - VOICE_PREROLL_N;
        if (drop >= p->pre_n) p->pre_n = 0;
        else {
            memmove(p->preroll, p->preroll + drop,
                    sizeof(short) * (size_t)(p->pre_n - drop));
            p->pre_n -= drop;
        }
    }
    memcpy(p->preroll + p->pre_n, pcm, sizeof(short) * (size_t)n);
    p->pre_n += n;
}

static double probe_rms(const short *pcm, int n) {
    if (n <= 0) return 0.0;
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)pcm[i] * pcm[i];
    return sqrt(s / n);
}

static int voice_probe_block(void *ctx, const short *pcm, int n,
                             int speech, int silence_ms) {
    VoiceProbeCtx *p = ctx;
    if (p->vs) {
        if (!p->gate_stream) {
            voice_stream_feed(p->vs, pcm, n);
        } else {
            // Hands-free spends most of its time in silence. Running the
            // streaming neural ASR over every silent block kept both cores of
            // a small laptop busy while merely listening. Gate the expensive
            // worker on cheap energy, keeping half a second of pre-roll so the
            // first syllable is still handed to the recogniser. After speech
            // the gate stays open for a short trailing pause, then closes again
            // so a noisy room cannot pin ASR at full load forever.
            double rms = probe_rms(pcm, n);
            int warm = p->seen_n < 4800;   // skip the HDA/PipeWire start thump
            p->seen_n += n;
            if (warm) {
                // The first blocks of a fresh capture carry the start thump
                // and a wide-band transient. Let the floor settle before
                // trusting loudness, but sample quiet blocks into it already.
                if (rms < 200.0) p->noise = p->noise * 0.9 + rms * 0.1;
                p->loud_run = 0;
                if (!p->active) probe_preroll_add(p, pcm, n);
                else voice_stream_feed(p->vs, pcm, n);
            } else {
                double thr = p->noise * 2.2;
                if (thr < 120.0) thr = 120.0;
                if (thr > 800.0) thr = 800.0;
                int loud = rms > thr;
                if (!loud) p->noise = p->noise * 0.90 + rms * 0.10;
                else p->noise = p->noise * 0.998 + rms * 0.002;
                if (p->active) {
                    p->active_n += n;
                    if (loud) {
                        p->quiet_n = 0;
                        p->loud_run++;
                    } else {
                        p->quiet_n += n;
                        p->loud_run = 0;
                    }
                    if (!p->wake_fired && p->active_n >= 16000 * 10) {
                        // Ten seconds without a wake word is the room (TV,
                        // fan, street), not a request: fold the level into
                        // the floor and close the gate instead of keeping
                        // the streaming recogniser at full load.
                        if (p->noise < rms) p->noise = rms;
                        p->active = 0;
                        p->loud_run = 0;
                        p->quiet_n = 0;
                        p->active_n = 0;
                        p->pre_n = 0;
                    } else if (loud || p->quiet_n <= VOICE_GATE_HOLD_N) {
                        voice_stream_feed(p->vs, pcm, n);
                    } else {
                        p->active = 0;
                        p->loud_run = 0;
                        p->quiet_n = 0;
                        p->active_n = 0;
                        p->pre_n = 0;
                    }
                } else {
                    probe_preroll_add(p, pcm, n);
                    // Require several consecutive loud blocks (~120 ms at
                    // 30 ms/block): isolated clicks and room ticks must not
                    // wake a neural recogniser that would then run forever.
                    if (loud) p->loud_run++;
                    else p->loud_run = 0;
                    if (p->loud_run >= 4) {
                        p->active = 1;
                        p->loud_run = 0;
                        p->quiet_n = 0;
                        p->active_n = 0;
                        if (p->pre_n > 0)
                            voice_stream_feed(p->vs, p->preroll, p->pre_n);
                        p->pre_n = 0;
                        voice_stream_feed(p->vs, pcm, n);
                    }
                }
            }
        }
        if (!p->wake_fired && p->on_wake && voice_stream_wake_seen(p->vs)) {
            p->wake_fired = 1;
            p->on_wake(p->wake_ctx);
        }
    }
    if (p->early && p->early->stream) {
        int fast_ok = p->gate_stream && p->early->min_silence_ms > VOICE_WAKE_FAST_MS &&
                      silence_ms >= VOICE_WAKE_FAST_MS &&
                      voice_stream_request_complete(p->vs);
        if (!voice_early_vad_block(p->early, pcm, n, speech, silence_ms, fast_ok))
            return 0;
        if (p->vs) {
            // Do not cut a wake-gated turn before the gate has actually
            // heard the wake word: a slow partial must still get its chance
            // to reveal the request. The longer hang is the fallback.
            if (!voice_stream_wake_seen(p->vs)) return 0;
            // A pause after the bare wake word is not the end of the request.
            if (voice_stream_wake_only(p->vs)) return 0;
        }
        return 1;
    }
    return 0;
}

// Record one voice turn from the default microphone and transcribe it.
// With `stop_poll` the REPL holds the turn open for as long as the
// push-to-talk key is held; `on_partial` receives live windowed text.
// `wake_gate` enables hands-free wake-word gating on the stateful streaming
// engine: partials decide whether the wake word was spoken, the final
// streaming transcript is returned directly, and a missing wake word sets
// `wake_missed` without running the full pass.
static char *record_transcribe(int max_ms, const ChatConfig *cfg,
                               int (*stop_poll)(void *), void *ctx,
                               int push_to_talk,
                               void (*on_partial)(void *, const char *),
                               void *pctx, int *failed,
                               const char *wake_gate, int *wake_missed,
                               ChatVoiceWakeFn on_wake, void *wake_ctx,
                               int quiet_idle) {
    if (failed) *failed = 0;
    if (wake_missed) *wake_missed = 0;
    AudioCapture *cap = audio_capture_open(16000);
    const int ru = voice_ru(cfg);
    if (!cap) {
        chat_log(ru ? "[voice: не удалось открыть микрофон: %s]\n"
                    : "[voice: cannot open microphone: %s]\n", audio_error());
        if (failed) *failed = 1;
        return NULL;
    }
    VoiceStream vs;
    int streaming = 0, wake_gated = 0;
    // Live windows are only meaningful while the user holds the key; the
    // one-shot --mic path keeps its single silence-terminated recording.
    // Hands-free uses the stateful streaming package to gate on the wake
    // word before any full-clip transcription.
    if (push_to_talk && stop_poll) {
        AsrEngine *asr = native_get(cfg, ru, 1);
        if (asr && voice_stream_start(&vs, asr, on_partial, pctx, NULL) == 0)
            streaming = 1;
    } else if (!push_to_talk && wake_gate && *wake_gate) {
        AsrEngine *asr = native_get(cfg, ru, 1);
        if (asr && asr_streaming(asr) &&
            voice_stream_start(&vs, asr, on_partial, pctx, wake_gate) == 0)
            wake_gated = 1;
    }
    const char *src = getenv("KEPLER_AUDIO_SRC");
    const char *srcarg = src ? src : "";
    const char *stop = push_to_talk && stop_poll
        ? (ru ? " (отпустите Ctrl+G — стоп)" : " (release Ctrl+G to stop)") : "";
    if (!quiet_idle) {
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
    }
    AudioClip clip = {0};
    int hang = cfg && cfg->dict_silence > 0 ? cfg->dict_silence : VOICE_HANG_MS;
    if (wake_gated && hang < VOICE_WAKE_HANG_MS) hang = VOICE_WAKE_HANG_MS;
    if (hang < 200) hang = 200;
    int rc;
    if (streaming)
        rc = audio_record_push_to_talk_feed(cap, 16000, max_ms, &clip,
                                            stop_poll, ctx,
                                            voice_stream_feed, &vs);
    else if (push_to_talk && stop_poll)
        rc = audio_record_push_to_talk(cap, 16000, max_ms, &clip,
                                       stop_poll, ctx);
    else {
        VoiceEarlyVad early = {0};
        VadEngine *v = native_vad_get(ru, 1);
        if (v) {
            VadStreamOptions vo;
            vad_stream_options_default(&vo);
            vo.window_ms = VOICE_VAD_WINDOW_MS; // keep prior speech in the window
            vo.hop_ms = 80;      // recheck quickly while a pause holds
            vo.endpoint_ms = VOICE_VAD_ENDPOINT_MS;
            vo.vad.min_speech_ms = 150;  // match the energy VAD's minimum burst
            early.min_silence_ms = wake_gated ? VOICE_WAKE_PROBE_MS
                                              : VOICE_EARLY_PROBE_MS;
            char verr[256] = {0};
            early.stream = vad_stream_open(v, &vo, verr, sizeof verr);
            if (!early.stream)
                chat_log(ru ? "[voice: потоковый VAD недоступен: %s]\n"
                            : "[voice: streaming VAD unavailable: %s]\n",
                         verr);
        }
        VoiceProbeCtx probe = { .early = &early,
                                .vs = wake_gated ? &vs : NULL,
                                .on_wake = on_wake, .wake_ctx = wake_ctx,
                                .gate_stream = wake_gated,
                                .noise = 20.0 };
        if (early.stream || wake_gated)
            rc = audio_record_until_silence_probe(cap, 16000, max_ms, hang,
                                                  &clip, stop_poll, ctx,
                                                  voice_probe_block, &probe);
        else
            rc = audio_record_until_silence_ex(cap, 16000, max_ms, hang,
                                               &clip, stop_poll, ctx);
        if (early.stream) vad_stream_close(early.stream);
    }
    char *stream_text = NULL;
    int wake_heard = 0, stream_failed = 0;
    char stream_err[512] = {0};
    if (wake_gated) {
        if (rc) {
            // Capture stopped by stop_poll (e.g. TTS finished during a
            // barge-in listen): do not spend a model flush.
            voice_stream_stop(&vs);
        } else if (voice_stream_finish(&vs, &stream_text, &wake_heard,
                                       stream_err, sizeof stream_err) != 0) {
            stream_failed = 1;
        }
    } else if (streaming) {
        voice_stream_stop(&vs);
    }
    audio_capture_close(cap);
    if (wake_gated && !stream_failed) {
        // The streaming worker already heard every captured block, including
        // a quiet phrase that never tripped the energy VAD (clip.n == 0).
        // Use its final transcript instead of discarding it on a silent
        // 20 s window; an idle window has no text and stays quiet.
        const int had_audio = stream_text && *stream_text;
        const char *vdbg = getenv("KEPLER_VOICE_DEBUG");
        if (vdbg && *vdbg && *vdbg != '0') {
            if (clip.n > 0)
                audio_write_wav("/tmp/opencode/kepler-voice-debug.wav",
                                clip.pcm, clip.n, 16000);
            chat_log("[voice: debug heard=\"%s\" wake=%d]\n",
                     stream_text ? stream_text : "(null)", wake_heard);
        }
        audio_clip_free(&clip);
        if (rc) {
            free(stream_text);
            if (failed) *failed = 1;
            return NULL;
        }
        if (!wake_heard) {
            free(stream_text);
            if (wake_missed && had_audio) *wake_missed = 1;
            return NULL;
        }
        if (!stream_text || !*stream_text) {
            chat_log(ru ? "[voice: (пустая расшифровка)]\n"
                        : "[voice: (empty transcript)]\n");
            free(stream_text);
            return NULL;
        }
        chat_log("[voice: %s]\n", stream_text);
        return stream_text;
    }
    if (rc || clip.n == 0) {
        free(stream_text);
        if (rc && failed) *failed = 1;
        else if (!quiet_idle)
            chat_log(ru ? "[voice: речь не обнаружена]\n"
                        : "[voice: no speech detected]\n");
        audio_clip_free(&clip);
        return NULL;
    }
    if (stream_failed) {
        chat_log(ru ? "[voice: потоковый ASR: %s; полный проход]\n"
                    : "[voice: streaming ASR: %s; falling back to full pass]\n",
                 stream_err);
        free(stream_text);
    }
    if (!rc && clip.n > 0) native_vad_trim(&clip, cfg);
    const char *dir = getenv("XDG_RUNTIME_DIR");
    if (!dir || !*dir) dir = "/tmp";
    char wav[PATH_MAX];
    snprintf(wav, sizeof wav, "%s/kepler-voice-%d.wav", dir, (int)getpid());
    if (audio_write_wav(wav, clip.pcm, clip.n, 16000)) {
        chat_log(ru ? "[voice: не удалось сохранить запись: %s]\n"
                    : "[voice: cannot save recording: %s]\n", audio_error());
        audio_clip_free(&clip);
        if (failed) *failed = 1;
        return NULL;
    }
    audio_clip_free(&clip);
    char *text = chat_voice_transcribe(wav, cfg);
    unlink(wav);
    return text;
}

char *chat_voice_record_stream(int max_ms, const ChatConfig *cfg,
                               int (*stop_poll)(void *), void *ctx,
                               void (*on_partial)(void *, const char *),
                               void *pctx) {
    return record_transcribe(max_ms, cfg, stop_poll, ctx, 1,
                             on_partial, pctx, NULL, NULL, NULL, NULL, NULL, 0);
}

// Hands-free: one silence-terminated turn, no push-to-talk timing. `failed`
// is set when the microphone or recorder is unavailable, so a listening loop
// can stop instead of retrying forever.
char *chat_voice_listen(int max_ms, const ChatConfig *cfg,
                        int (*stop_poll)(void *), void *ctx, int *failed) {
    return record_transcribe(max_ms, cfg, stop_poll, ctx, 0, NULL, NULL,
                             failed, NULL, NULL, NULL, NULL, 0);
}

char *chat_voice_listen_wake_ex(int max_ms, const ChatConfig *cfg,
                                int (*stop_poll)(void *), void *ctx,
                                int *failed, int *wake_missed,
                                ChatVoiceWakeFn on_wake, void *wake_ctx,
                                void (*on_partial)(void *, const char *),
                                void *pctx) {
    const char *wake = cfg && cfg->wake_word[0] ? cfg->wake_word : NULL;
    // Hands-free listens continuously: an idle 20 s window or a brief pause
    // is normal, so do not repeat "listening / no speech" every cycle.
    return record_transcribe(max_ms, cfg, stop_poll, ctx, 0, on_partial, pctx,
                             failed, wake, wake_missed, on_wake, wake_ctx, 1);
}

char *chat_voice_listen_wake(int max_ms, const ChatConfig *cfg,
                             int (*stop_poll)(void *), void *ctx,
                             int *failed, int *wake_missed) {
    return chat_voice_listen_wake_ex(max_ms, cfg, stop_poll, ctx,
                                     failed, wake_missed, NULL, NULL,
                                     NULL, NULL);
}

char *chat_voice_record_ex(int max_ms, const ChatConfig *cfg,
                           int (*stop_poll)(void *), void *ctx) {
    return chat_voice_record_stream(max_ms, cfg, stop_poll, ctx, NULL, NULL);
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
