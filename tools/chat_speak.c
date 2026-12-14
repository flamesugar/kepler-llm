// chat_speak.c — spoken replies for the chat frontend.
//
// One background thread turns the sentences prepared by speech_text.c into
// speech on the native VITS engine and writes PCM into the audio_output
// child. Synthesis and playback overlap sentence by sentence, and the reply
// path never waits for the voice.
#include "chat_internal.h"
#include "audio_output.h"
#include "gpu.h"
#include "tts.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---- background playback ---------------------------------------------------

typedef struct {
    pthread_mutex_t m;
    pthread_cond_t cv;
    char *job;                 // pending utterance (owned)
    char model[512];           // TTS directory for the queued job
    char lang[8];
    int max_chars;
    int stop, quit, busy, thread_started;
    pthread_t thread;
} SpeakState;

static int stop_requested(void);
static double since(const struct timespec *t0);

// Streaming sink: the TTS decoder hands us PCM as soon as a chunk is ready,
// so playback starts before the full sentence exists and the whole waveform
// never has to sit in RAM.
typedef struct {
    AudioOutput *ao;
    int failed;
    double *first;
    const struct timespec *t0;
} SpeakSink;

static int speak_chunk(void *ctx, const float *pcm, size_t n) {
    SpeakSink *s = ctx;
    short buf[1600];
    if (*s->first < 0) *s->first = since(s->t0);
    for (size_t pos = 0; pos < n; ) {
        if (stop_requested()) return 1;
        size_t k = n - pos < sizeof buf / sizeof buf[0]
                   ? n - pos : sizeof buf / sizeof buf[0];
        for (size_t q = 0; q < k; q++) {
            float v = pcm[pos + q];
            if (v > 1.0f) v = 1.0f;
            if (v < -1.0f) v = -1.0f;
            buf[q] = (short)lrintf(v * 32767.0f);
        }
        if (audio_output_write(s->ao, buf, (int)k)) {
            s->failed = 1;
            return 1;
        }
        pos += k;
    }
    return 0;
}

static SpeakState g_s = {
    .m = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
};

static int stop_requested(void) {
    pthread_mutex_lock(&g_s.m);
    int v = g_s.stop;
    pthread_mutex_unlock(&g_s.m);
    return v;
}

static double since(const struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(t1.tv_sec - t0->tv_sec) +
           (double)(t1.tv_nsec - t0->tv_nsec) / 1e9;
}

// Open the model lazily and keep it warm between replies.
static TtsEngine *engine_for(TtsEngine **slot, char *cur, size_t cap,
                             const char *model) {
    if (*slot && !strcmp(cur, model)) return *slot;
    if (*slot) tts_close(*slot);
    *slot = NULL;
    cur[0] = 0;
    char err[256] = "";
    TtsEngine *nt = tts_open(model[0] ? model : NULL, NULL, NULL, err, sizeof err);
    if (!nt) {
        fprintf(stderr, "speak: %s\n",
                err[0] ? err : "TTS model not found (speak_model / KEPLER_TTS_ONNX)");
        return NULL;
    }
    snprintf(cur, cap, "%s", model);
    *slot = nt;
    return nt;
}

static int synthesize_and_play(TtsEngine **slot, char *cur, size_t cap,
                               const char *model, const char *lang,
                               const char *text, int max_chars) {
    int n = 0;
    char **sent = speech_sentences(text, lang, &n);
    if (!sent) return -1;
    if (!n) {
        speech_free(sent, n);
        return 0;
    }
    if (max_chars > 0) {
        int total = 0, keep = 0;
        while (keep < n) {
            int l = (int)strlen(sent[keep]);
            if (total + l > max_chars) break;
            total += l;
            keep++;
        }
        if (keep <= 0) keep = 1;
        if (keep < n) {
            fprintf(stderr, "speak: voice limited to %d of %d sentences (speak_max)\n",
                    keep, n);
            for (int i = keep; i < n; i++) free(sent[i]);
            n = keep;
        }
    }

    // The voice needs a few words of context: a lone "Да." is silent and
    // "Понял." loses its first consonant. Feeding the same ids to
    // onnxruntime gives the same result, so this is the model, not the
    // executor; the cure is to never hand it a fragment that short.
    speech_merge_short(sent, &n, 16);

    TtsEngine *tts = engine_for(slot, cur, cap, model);
    if (!tts) {
        speech_free(sent, n);
        return -1;
    }
    int rate = tts_rate(tts);
    // Fail before spending seconds on synthesis: a machine without a player
    // should say so once, not after the first sentence is ready.
    AudioOutput *ao = audio_output_open(rate, 1);
    if (!ao) {
        fprintf(stderr, "speak: %s\n", audio_output_error());
        speech_free(sent, n);
        return -1;
    }
    int rc = 0;
    double first = -1;
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < n && !stop_requested(); i++) {
        char err[256] = "";
        SpeakSink sink = { ao, 0, &first, &t0 };
        int srr = tts_synthesize_stream(tts, sent[i], speak_chunk, &sink,
                                        err, sizeof err);
        if (srr < 0) {
            // A failed run can leave the executor half-filled (OOM in the
            // middle of the graph), so drop it instead of reusing it for the
            // next sentence; the next request opens a fresh engine.
            fprintf(stderr, "speak: %s\n", err);
            if (strstr(err, "out of memory"))
                fprintf(stderr, "speak: not enough VRAM for the voice while the model "
                                "is loaded (a remote or CPU model leaves the card free)\n");
            tts_close(tts);
            *slot = NULL;
            cur[0] = 0;
            rc = -1;
            break;
        }
        if (sink.failed) {
            fprintf(stderr, "speak: %s\n", audio_output_error());
            rc = -1;
            break;
        }
        if (srr == 1) {
            if (stop_requested()) break;
            rc = -1;
            break;
        }
        // A short breath between sentences so the reply does not run the
        // last word of one sentence into the first word of the next.
        if (i + 1 < n && !stop_requested()) {
            short silence[1600] = {0};
            int gap = rate / 8;             // 125 ms
            while (gap > 0 && !stop_requested()) {
                int k = gap < (int)(sizeof silence / sizeof silence[0])
                        ? gap : (int)(sizeof silence / sizeof silence[0]);
                silence[0] = 0;
                if (audio_output_write(ao, silence, k)) break;
                gap -= k;
            }
        }
    }
    audio_output_close(ao);
    // This is the stat row the chat panel was missing: how long the reply
    // waited for its first sound, and how long the whole utterance took.
    // It stays on by default because it is one line per spoken reply, unlike
    // the per-sentence TTS_TIMING trace.
    chat_log("[speak] first audio %.2f s, total %.2f s, %d sentence(s)%s\n",
             first < 0 ? 0.0 : first, since(&t0), n,
             stop_requested() ? ", stopped" : "");
    speech_free(sent, n);
    return rc;
}

static void *speak_worker(void *arg) {
    (void)arg;
    // A worker that shares the process context must bind it to this thread;
    // -1 means the context does not exist yet and the engine may create it.
    gpu_bind_thread();
    TtsEngine *tts = NULL;
    char cur[512] = "";
    for (;;) {
        pthread_mutex_lock(&g_s.m);
        while (!g_s.job && !g_s.quit) pthread_cond_wait(&g_s.cv, &g_s.m);
        if (g_s.quit) {
            pthread_mutex_unlock(&g_s.m);
            break;
        }
        char *text = g_s.job;
        g_s.job = NULL;
        char model[512], lang[8];
        snprintf(model, sizeof model, "%s", g_s.model);
        snprintf(lang, sizeof lang, "%s", g_s.lang);
        int maxc = g_s.max_chars;
        pthread_mutex_unlock(&g_s.m);

        synthesize_and_play(&tts, cur, sizeof cur, model, lang, text, maxc);
        free(text);

        pthread_mutex_lock(&g_s.m);
        g_s.busy = 0;
        pthread_mutex_unlock(&g_s.m);
    }
    if (tts) tts_close(tts);
    return NULL;
}

// Queue `text` for playback. 0 = queued, 1 = busy/empty, -1 = thread error.
int chat_speak_play(const ChatConfig *cfg, const char *text) {
    if (!text || !*text) return 1;
    pthread_mutex_lock(&g_s.m);
    if (g_s.busy || g_s.job) {
        pthread_mutex_unlock(&g_s.m);
        return 1;
    }
    if (!g_s.thread_started) {
        if (pthread_create(&g_s.thread, NULL, speak_worker, NULL)) {
            pthread_mutex_unlock(&g_s.m);
            return -1;
        }
        g_s.thread_started = 1;
    }
    g_s.job = strdup(text);
    if (!g_s.job) {
        pthread_mutex_unlock(&g_s.m);
        return -1;
    }
    snprintf(g_s.model, sizeof g_s.model, "%s", cfg ? cfg->speak_model : "");
    snprintf(g_s.lang, sizeof g_s.lang, "%s", cfg && cfg->lang[0] ? cfg->lang : "en");
    g_s.max_chars = cfg ? cfg->speak_max : 0;
    g_s.stop = 0;
    g_s.busy = 1;
    pthread_cond_signal(&g_s.cv);
    pthread_mutex_unlock(&g_s.m);
    return 0;
}

// Ask the worker to stop. Returns 1 when something was playing or queued.
int chat_speak_stop(void) {
    int was;
    pthread_mutex_lock(&g_s.m);
    was = g_s.busy;
    g_s.stop = 1;
    if (g_s.job) {                 // still queued: cancel it outright
        free(g_s.job);
        g_s.job = NULL;
        g_s.busy = 0;
    }
    pthread_mutex_unlock(&g_s.m);
    return was;
}

// Block until nothing is queued or playing. Used by one-shot mode (-p --speak
// --speak-auto), where main must not exit before the child has played the
// reply; the interactive REPL never waits.
void chat_speak_wait(void) {
    struct timespec ts = { 0, 50 * 1000 * 1000 };
    while (chat_speak_busy()) nanosleep(&ts, NULL);
}

int chat_speak_busy(void) {
    pthread_mutex_lock(&g_s.m);
    int b = g_s.busy;
    pthread_mutex_unlock(&g_s.m);
    return b;
}

void chat_speak_shutdown(void) {
    pthread_mutex_lock(&g_s.m);
    g_s.quit = 1;
    g_s.stop = 1;
    free(g_s.job);
    g_s.job = NULL;
    g_s.busy = 0;
    int started = g_s.thread_started;
    pthread_cond_broadcast(&g_s.cv);
    pthread_mutex_unlock(&g_s.m);
    if (started) pthread_join(g_s.thread, NULL);
    g_s.thread_started = 0;
    g_s.quit = 0;
}
