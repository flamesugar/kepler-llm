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

typedef struct SpeakJob {
    char *text;
    char model[512];           // TTS directory for this utterance
    char lang[8];
    int max_chars, streamed;
    struct SpeakJob *next;
} SpeakJob;

typedef struct {
    double first, total;
    int sentences, stopped;
} SpeakStat;

typedef struct {
    pthread_mutex_t m;
    pthread_cond_t cv;
    SpeakJob *head, *tail;     // FIFO of utterances awaiting synthesis
    int stop, quit, working, thread_started;
    int ao_open;               // shared player kept open across a streamed reply
    pthread_t thread;
    // Streaming reply mode: raw model text is cut into speakable pieces as
    // it arrives, so synthesis starts before the whole answer exists.
    int stream_active, stream_jobs;
    int stream_chars, stream_limited; // speak_max budget over one reply
    char *stream_buf;
    size_t stream_n, stream_cap;
    char stream_model[512], stream_lang[8];
    int stream_max;
} SpeakState;

static int stop_requested(void);
static double since(const struct timespec *t0);
static void *speak_worker(void *arg);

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
                               const char *text, int max_chars,
                               AudioOutput **ao_slot, int *ao_rate,
                               int trailing_gap, int streamed, SpeakStat *st) {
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
    // Reuse the player across the sentences of a streamed reply: spawning a
    // fresh pw-play/pacat/aplay for every sentence would insert process and
    // startup gaps between them. A changed voice rate reopens it.
    AudioOutput *ao = *ao_slot;
    if (ao && *ao_rate != rate) {
        audio_output_close(ao);
        ao = NULL;
        *ao_slot = NULL;
    }
    // Fail before spending seconds on synthesis: a machine without a player
    // should say so once, not after the first sentence is ready.
    if (!ao) {
        ao = audio_output_open(rate, 1);
        if (!ao) {
            fprintf(stderr, "speak: %s\n", audio_output_error());
            speech_free(sent, n);
            return -1;
        }
        *ao_slot = ao;
        *ao_rate = rate;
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
    if (rc == 0 && trailing_gap && !stop_requested()) {
        short silence[1600] = {0};
        int gap = rate / 8;                 // 125 ms before the next piece
        while (gap > 0 && !stop_requested()) {
            int k = gap < (int)(sizeof silence / sizeof silence[0])
                    ? gap : (int)(sizeof silence / sizeof silence[0]);
            silence[0] = 0;
            if (audio_output_write(ao, silence, k)) break;
            gap -= k;
        }
    }
    if (st) {
        st->first = first < 0 ? 0.0 : first;
        st->total = since(&t0);
        st->sentences = n;
        st->stopped = stop_requested();
    }
    // This is the stat row the chat panel was missing: how long the reply
    // waited for its first sound, and how long the whole utterance took.
    // Streamed replies aggregate it in the worker into one line per reply.
    if (!streamed)
        chat_log("[speak] first audio %.2f s, total %.2f s, %d sentence(s)%s\n",
                 first < 0 ? 0.0 : first, since(&t0), n,
                 stop_requested() ? ", stopped" : "");
    speech_free(sent, n);
    return rc;
}

static void jobs_free(SpeakJob *j) {
    while (j) {
        SpeakJob *n = j->next;
        free(j->text);
        free(j);
        j = n;
    }
}

static SpeakJob *job_new(const char *text, const char *model,
                         const char *lang, int max_chars, int streamed) {
    if (!text || !*text) return NULL;
    SpeakJob *j = calloc(1, sizeof *j);
    if (!j) return NULL;
    j->text = strdup(text);
    if (!j->text) { free(j); return NULL; }
    snprintf(j->model, sizeof j->model, "%s", model ? model : "");
    snprintf(j->lang, sizeof j->lang, "%s", lang && *lang ? lang : "en");
    j->max_chars = max_chars;
    j->streamed = streamed;
    return j;
}

static void job_push_locked(SpeakJob *j) {
    if (!g_s.head) g_s.head = j;
    else g_s.tail->next = j;
    g_s.tail = j;
}

static SpeakJob *job_pop_locked(void) {
    SpeakJob *j = g_s.head;
    if (!j) return NULL;
    g_s.head = j->next;
    if (!g_s.head) g_s.tail = NULL;
    j->next = NULL;
    return j;
}

// Queue one speakable piece of the streamed reply, enforcing speak_max over
// the whole reply instead of per piece. Over-budget text is cut at sentence
// boundaries; the very first sentence is always spoken, as in batch mode.
static int stream_push_locked(const char *text) {
    if (!text || !*text) return 0;
    size_t len = strlen(text);
    int max = g_s.stream_max;
    if (max > 0 && g_s.stream_chars + (int)len > max) {
        if (g_s.stream_chars >= max) { g_s.stream_limited = 1; return 0; }
        int sn = 0;
        char **sv = speech_sentences(text, g_s.stream_lang, &sn);
        if (!sv) return 0;
        size_t need = 0;
        int keep = 0;
        for (; keep < sn; keep++) {
            size_t l = strlen(sv[keep]);
            if (g_s.stream_chars + (int)(need + l) > max) {
                if (keep == 0 && g_s.stream_chars == 0) { need += l; keep++; }
                break;
            }
            need += l;
        }
        if (keep == 0) {
            g_s.stream_limited = 1;
            speech_free(sv, sn);
            return 0;
        }
        if (keep < sn) g_s.stream_limited = 1;
        char *joined = malloc(need + (size_t)keep + 1);
        if (!joined) { speech_free(sv, sn); return 0; }
        size_t o = 0;
        for (int i = 0; i < keep; i++) {
            if (i) joined[o++] = ' ';
            size_t l = strlen(sv[i]);
            memcpy(joined + o, sv[i], l);
            o += l;
        }
        joined[o] = 0;
        speech_free(sv, sn);
        SpeakJob *j = job_new(joined, g_s.stream_model, g_s.stream_lang,
                              g_s.stream_max, 1);
        free(joined);
        if (!j) return 0;
        job_push_locked(j);
        g_s.stream_jobs++;
        g_s.stream_chars += (int)need;
        return 1;
    }
    SpeakJob *j = job_new(text, g_s.stream_model, g_s.stream_lang,
                          g_s.stream_max, 1);
    if (!j) return 0;
    job_push_locked(j);
    g_s.stream_jobs++;
    if (max > 0) g_s.stream_chars += (int)len;
    return 1;
}

static int worker_start_locked(void) {
    if (g_s.thread_started) return 0;
    if (pthread_create(&g_s.thread, NULL, speak_worker, NULL)) return -1;
    g_s.thread_started = 1;
    return 0;
}

static void *speak_worker(void *arg) {
    (void)arg;
    // A worker that shares the process context must bind it to this thread;
    // -1 means the context does not exist yet and the engine may create it.
    gpu_bind_thread();
    TtsEngine *tts = NULL;
    char cur[512] = "";
    AudioOutput *ao = NULL;
    int ao_rate = 0;
    struct timespec stream_t0 = {0, 0};
    double stream_first = -1;
    int stream_sentences = 0, stream_stopped = 0, stream_had = 0;
    for (;;) {
        pthread_mutex_lock(&g_s.m);
        for (;;) {
            if (g_s.quit) break;
            if (g_s.stop) {
                jobs_free(g_s.head);
                g_s.head = g_s.tail = NULL;
                if (!ao) {
                    pthread_cond_wait(&g_s.cv, &g_s.m);
                    continue;
                }
                break;
            }
            if (g_s.head) break;
            if (ao && !g_s.stream_active) break;
            pthread_cond_wait(&g_s.cv, &g_s.m);
        }
        if (g_s.quit) {
            pthread_mutex_unlock(&g_s.m);
            break;
        }
        if (g_s.stop || (!g_s.head && ao)) {
            // Stop requested, or the streamed reply ended with no job
            // waiting: drain and close the shared player.
            int stopped = g_s.stop;
            g_s.working = 1;
            pthread_mutex_unlock(&g_s.m);
            if (ao) {
                audio_output_close(ao);
                ao = NULL;
                ao_rate = 0;
            }
            if (stream_had) {
                chat_log("[speak] first audio %.2f s, total %.2f s, %d sentence(s)%s\n",
                         stream_first < 0 ? 0.0 : stream_first,
                         since(&stream_t0), stream_sentences,
                         stream_stopped || stopped ? ", stopped" : "");
                stream_had = 0;
            }
            pthread_mutex_lock(&g_s.m);
            g_s.ao_open = 0;
            g_s.working = 0;
            pthread_cond_broadcast(&g_s.cv);
            pthread_mutex_unlock(&g_s.m);
            continue;
        }
        SpeakJob *j = job_pop_locked();
        if (!j) {
            pthread_mutex_unlock(&g_s.m);
            continue;
        }
        g_s.working = 1;
        if (j->streamed && !stream_had) {
            clock_gettime(CLOCK_MONOTONIC, &stream_t0);
            stream_had = 1;
            stream_first = -1;
            stream_sentences = 0;
            stream_stopped = 0;
        }
        int follow = g_s.head != NULL || g_s.stream_active;
        int streamed = j->streamed;
        pthread_mutex_unlock(&g_s.m);

        SpeakStat stat = {0};
        int rc = synthesize_and_play(&tts, cur, sizeof cur, j->model, j->lang,
                                     j->text, j->max_chars, &ao, &ao_rate,
                                     follow, streamed, &stat);
        free(j->text);
        free(j);

        if (streamed && rc == 0) {
            if (stream_first < 0) stream_first = stat.first;
            stream_sentences += stat.sentences;
            if (stat.stopped) stream_stopped = 1;
        }
        pthread_mutex_lock(&g_s.m);
        g_s.ao_open = ao != NULL;
        if (rc != 0 && !g_s.stop) {
            // Synthesis or playback failed: skip the rest of this reply so
            // the same error is not repeated for every queued sentence.
            g_s.stop = 1;
            jobs_free(g_s.head);
            g_s.head = g_s.tail = NULL;
        }
        if (rc != 0 || g_s.stop || (!g_s.head && !g_s.stream_active)) {
            // Keep busy while the backend drains what is buffered.
            int stopped = g_s.stop;
            pthread_mutex_unlock(&g_s.m);
            if (ao) {
                audio_output_close(ao);
                ao = NULL;
                ao_rate = 0;
            }
            if (stream_had) {
                chat_log("[speak] first audio %.2f s, total %.2f s, %d sentence(s)%s\n",
                         stream_first < 0 ? 0.0 : stream_first,
                         since(&stream_t0), stream_sentences,
                         stream_stopped || stopped ? ", stopped" : "");
                stream_had = 0;
            }
            pthread_mutex_lock(&g_s.m);
            g_s.ao_open = 0;
        }
        g_s.working = 0;
        pthread_cond_broadcast(&g_s.cv);
        pthread_mutex_unlock(&g_s.m);
    }
    if (ao) audio_output_close(ao);
    if (tts) tts_close(tts);
    return NULL;
}

// Queue `text` for playback. 0 = queued, 1 = busy/empty, -1 = thread error.
int chat_speak_play(const ChatConfig *cfg, const char *text) {
    if (!text || !*text) return 1;
    pthread_mutex_lock(&g_s.m);
    if (g_s.working || g_s.ao_open || g_s.head) {
        pthread_mutex_unlock(&g_s.m);
        return 1;
    }
    if (worker_start_locked()) {
        pthread_mutex_unlock(&g_s.m);
        return -1;
    }
    SpeakJob *j = job_new(text, cfg ? cfg->speak_model : "",
                          cfg && cfg->lang[0] ? cfg->lang : "en",
                          cfg ? cfg->speak_max : 0, 0);
    if (!j) {
        pthread_mutex_unlock(&g_s.m);
        return -1;
    }
    g_s.stop = 0;
    job_push_locked(j);
    pthread_cond_signal(&g_s.cv);
    pthread_mutex_unlock(&g_s.m);
    return 0;
}

// ---- streaming reply speech ------------------------------------------------

// Begin a streamed reply: later feed() calls cut raw model text and queue
// complete sentences while the model is still generating. Cancels the stop
// flag only after an earlier playback has actually observed it.
int chat_speak_stream_start(const ChatConfig *cfg) {
    pthread_mutex_lock(&g_s.m);
    if (worker_start_locked()) {
        pthread_mutex_unlock(&g_s.m);
        return -1;
    }
    if (g_s.stop) {
        while (g_s.working) pthread_cond_wait(&g_s.cv, &g_s.m);
        jobs_free(g_s.head);
        g_s.head = g_s.tail = NULL;
        g_s.stop = 0;
    }
    g_s.stream_active = 1;
    g_s.stream_jobs = 0;
    g_s.stream_chars = 0;
    g_s.stream_limited = 0;
    g_s.stream_n = 0;
    if (g_s.stream_buf) g_s.stream_buf[0] = 0;
    snprintf(g_s.stream_model, sizeof g_s.stream_model, "%s",
             cfg ? cfg->speak_model : "");
    snprintf(g_s.stream_lang, sizeof g_s.stream_lang, "%s",
             cfg && cfg->lang[0] ? cfg->lang : "en");
    g_s.stream_max = cfg ? cfg->speak_max : 0;
    pthread_mutex_unlock(&g_s.m);
    return 0;
}

int chat_speak_stream_feed(const char *text, size_t len) {
    if (!text || !len) return 0;
    pthread_mutex_lock(&g_s.m);
    if (!g_s.stream_active || g_s.stop) {
        pthread_mutex_unlock(&g_s.m);
        return 0;
    }
    if (g_s.stream_max > 0 && g_s.stream_chars >= g_s.stream_max) {
        g_s.stream_limited = 1;
        pthread_mutex_unlock(&g_s.m);
        return 0;
    }
    if (g_s.stream_n + len + 1 > g_s.stream_cap) {
        size_t cap = g_s.stream_cap ? g_s.stream_cap : 512;
        while (cap < g_s.stream_n + len + 1) cap *= 2;
        char *p = realloc(g_s.stream_buf, cap);
        if (!p) {
            pthread_mutex_unlock(&g_s.m);
            return -1;
        }
        g_s.stream_buf = p;
        g_s.stream_cap = cap;
    }
    memcpy(g_s.stream_buf + g_s.stream_n, text, len);
    g_s.stream_n += len;
    g_s.stream_buf[g_s.stream_n] = 0;
    int queued = 0;
    for (;;) {
        size_t cut = speech_stream_cut(g_s.stream_buf, g_s.stream_n, 0);
        if (!cut || cut > g_s.stream_n) break;
        char *piece = malloc(cut + 1);
        if (!piece) break;
        memcpy(piece, g_s.stream_buf, cut);
        piece[cut] = 0;
        memmove(g_s.stream_buf, g_s.stream_buf + cut, g_s.stream_n - cut);
        g_s.stream_n -= cut;
        g_s.stream_buf[g_s.stream_n] = 0;
        int q = stream_push_locked(piece);
        free(piece);
        if (q) queued = 1;
    }
    if (queued) pthread_cond_signal(&g_s.cv);
    pthread_mutex_unlock(&g_s.m);
    return 0;
}

// Finish a streamed reply and queue whatever text is still pending. Returns
// how many pieces were queued over the whole stream (0 = nothing was spoken).
int chat_speak_stream_end(void) {
    int jobs, limited, max;
    pthread_mutex_lock(&g_s.m);
    if (!g_s.stream_active) {
        pthread_mutex_unlock(&g_s.m);
        return 0;
    }
    g_s.stream_active = 0;
    if (!g_s.stop && g_s.stream_n > 0)
        stream_push_locked(g_s.stream_buf);
    g_s.stream_n = 0;
    if (g_s.stream_buf) g_s.stream_buf[0] = 0;
    pthread_cond_signal(&g_s.cv);       // wake the worker to drain/close too
    jobs = g_s.stream_jobs;
    g_s.stream_jobs = 0;
    limited = g_s.stream_limited;
    max = g_s.stream_max;
    g_s.stream_limited = 0;
    pthread_mutex_unlock(&g_s.m);
    if (limited)
        fprintf(stderr, "speak: voice limited by speak_max (%d characters)\n", max);
    return jobs;
}

// Ask the worker to stop. Returns 1 when something was playing or queued.
int chat_speak_stop(void) {
    pthread_mutex_lock(&g_s.m);
    int was = g_s.working || g_s.ao_open || g_s.head;
    g_s.stop = 1;
    jobs_free(g_s.head);           // queued but not started: cancel outright
    g_s.head = g_s.tail = NULL;
    pthread_cond_broadcast(&g_s.cv);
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
    int b = g_s.working || g_s.ao_open || g_s.head;
    pthread_mutex_unlock(&g_s.m);
    return b;
}

void chat_speak_shutdown(void) {
    pthread_mutex_lock(&g_s.m);
    g_s.quit = 1;
    g_s.stop = 1;
    jobs_free(g_s.head);
    g_s.head = g_s.tail = NULL;
    g_s.stream_active = 0;
    g_s.ao_open = 0;
    free(g_s.stream_buf);
    g_s.stream_buf = NULL;
    g_s.stream_n = g_s.stream_cap = 0;
    int started = g_s.thread_started;
    pthread_cond_broadcast(&g_s.cv);
    pthread_mutex_unlock(&g_s.m);
    if (started) pthread_join(g_s.thread, NULL);
    pthread_mutex_lock(&g_s.m);
    g_s.thread_started = 0;
    g_s.working = 0;
    g_s.ao_open = 0;
    g_s.quit = 0;
    pthread_mutex_unlock(&g_s.m);
}
