// schedule_speak.c — native voice announcements for fired reminders.
//
// The speaker keeps the schedule core free of TTS/audio dependencies through
// AgentScheduleAnnounceFn. One-shot `kepler schedule run --speak` announces
// synchronously; `kepler daemon --speak` queues jobs on a dedicated worker so
// a slow CPU synthesis or a long announcement cannot delay reminder ticks or
// systemd watchdog heartbeats.
#include "schedule_speak.h"

#include "audio_output.h"
#include "gpu.h"
#include "speech_text.h"
#include "tts.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    AudioOutput *ao;
    int (*cancel)(void *);
    void *cancel_ctx;
    int cancelled;
    int failed;
} SpeakSink;

static int speak_chunk(void *ctx, const float *pcm, size_t n) {
    SpeakSink *s = ctx;
    short buf[1600];
    for (size_t pos = 0; pos < n; ) {
        if (s->cancel && s->cancel(s->cancel_ctx)) {
            s->cancelled = 1;
            return 1;
        }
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

static int speak_silence(SpeakSink *s, int frames) {
    short zero[1600] = {0};
    while (frames > 0) {
        if (s->cancel && s->cancel(s->cancel_ctx)) {
            s->cancelled = 1;
            return -1;
        }
        int k = frames < (int)(sizeof zero / sizeof zero[0])
                ? frames : (int)(sizeof zero / sizeof zero[0]);
        if (audio_output_write(s->ao, zero, k)) {
            s->failed = 1;
            return -1;
        }
        frames -= k;
    }
    return 0;
}

static int announce_impl(const char *title, const char *message,
                         char *err, size_t errcap,
                         int (*cancel)(void *), void *cancel_ctx,
                         TtsEngine **warm) {
    if (err && errcap) err[0] = 0;
    const char *t = title ? title : "";
    const char *m = message ? message : "";
    size_t tl = strlen(t), ml = strlen(m);
    if (!tl && !ml) {
        if (err) snprintf(err, errcap, "empty reminder");
        return 2;
    }

    // Join the title and message, adding a sentence break when the title does
    // not already end with punctuation. Markdown is flattened by speech_text.
    char *raw = malloc(tl + ml + 4);
    if (!raw) {
        if (err) snprintf(err, errcap, "out of memory");
        return 2;
    }
    size_t pos = 0;
    memcpy(raw + pos, t, tl);
    pos += tl;
    if (tl && ml) {
        char last = t[tl - 1];
        if (last != '.' && last != '!' && last != '?' && last != ':' &&
            last != ';' && last != ',')
            raw[pos++] = '.';
        raw[pos++] = ' ';
    }
    memcpy(raw + pos, m, ml + 1);

    const char *lang = getenv("KEPLER_LANG");
    if (!lang || !*lang) lang = "ru";
    int n = 0;
    char **sent = speech_sentences(raw, lang, &n);
    free(raw);
    if (!sent) {
        if (err) snprintf(err, errcap, "out of memory");
        return 2;
    }
    if (n <= 0) {
        speech_free(sent, n);
        if (err) snprintf(err, errcap, "nothing speakable in the reminder");
        return 2;
    }
    // The VITS voice clips very short fragments; join them like the chat voice.
    speech_merge_short(sent, &n, 16);
    if (n <= 0) {
        speech_free(sent, 0);
        if (err) snprintf(err, errcap, "nothing speakable in the reminder");
        return 2;
    }
    if (cancel && cancel(cancel_ctx)) {
        speech_free(sent, n);
        if (err) snprintf(err, errcap, "stopped");
        return 3;
    }

    char terr[256] = "";
    TtsEngine *tts = warm ? *warm : NULL;
    int owned = 0;
    if (!tts) {
        tts = tts_open(NULL, NULL, NULL, terr, sizeof terr);
        if (!tts) {
            speech_free(sent, n);
            if (err) snprintf(err, errcap, "%s",
                              terr[0] ? terr : "TTS model not found");
            return 1;
        }
        if (warm) *warm = tts;
        else owned = 1;
    }
    int rate = tts_rate(tts);
    AudioOutput *ao = audio_output_open(rate, 1);
    if (!ao) {
        if (err) snprintf(err, errcap, "%s", audio_output_error());
        if (owned) tts_close(tts);
        speech_free(sent, n);
        return 1;
    }

    SpeakSink sink = { ao, cancel, cancel_ctx, 0, 0 };
    int rc = 0;
    for (int i = 0; i < n; i++) {
        if (cancel && cancel(cancel_ctx)) {
            if (err) snprintf(err, errcap, "stopped");
            rc = 3;
            break;
        }
        char serr[256] = "";
        int sr = tts_synthesize_stream(tts, sent[i], speak_chunk, &sink,
                                       serr, sizeof serr);
        if (sink.cancelled) {
            if (err) snprintf(err, errcap, "stopped");
            rc = 3;
            break;
        }
        if (sink.failed) {
            if (err) snprintf(err, errcap, "%s", audio_output_error());
            rc = 2;
            break;
        }
        if (sr < 0) {
            if (err) snprintf(err, errcap, "%s",
                              serr[0] ? serr : "speech synthesis failed");
            rc = 2;
            break;
        }
        if (sr == 1) {
            if (err) snprintf(err, errcap, "speech synthesis was interrupted");
            rc = 2;
            break;
        }
        // Match the chat voice: a short breath between sentences.
        if (i + 1 < n) {
            int gap = rate / 8;                 // 125 ms
            if (speak_silence(&sink, gap) != 0) {
                if (sink.cancelled) {
                    if (err) snprintf(err, errcap, "stopped");
                    rc = 3;
                } else {
                    if (err) snprintf(err, errcap, "%s",
                                      audio_output_error());
                    rc = 2;
                }
                break;
            }
        }
    }
    audio_output_close(ao);
    if (owned) tts_close(tts);
    speech_free(sent, n);
    return rc;
}

int schedule_speak_announce(const char *title, const char *message,
                            char *err, size_t errcap,
                            int (*cancel)(void *), void *cancel_ctx) {
    return announce_impl(title, message, err, errcap, cancel, cancel_ctx,
                         NULL);
}

int schedule_speak_callback(const char *title, const char *message,
                            char *err, size_t errcap, void *ctx) {
    (void)ctx;
    return schedule_speak_announce(title, message, err, errcap, NULL, NULL);
}

// ---- background announcement queue ----------------------------------------

typedef struct SpeakJob {
    char *title;
    char *message;
    struct SpeakJob *next;
} SpeakJob;

struct SchedSpeakQueue {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t th;
    SpeakJob *head, *tail;
    int pending, cap;
    int stop, started;
    _Atomic int cancel;
    SchedSpeakFn fn;
    TtsEngine *tts;     // worker-owned warm engine (real voice only)
};

static int queue_cancelled(void *ctx) {
    SchedSpeakQueue *q = ctx;
    return atomic_load(&q->cancel) != 0;
}

static void speak_job_free(SpeakJob *j) {
    if (!j) return;
    free(j->title);
    free(j->message);
    free(j);
}

static void *speak_queue_worker(void *arg) {
    SchedSpeakQueue *q = arg;
    // The TTS engine may use the process GPU context; bind it to this thread.
    gpu_bind_thread();
    for (;;) {
        pthread_mutex_lock(&q->mu);
        while (!q->head && !q->stop)
            pthread_cond_wait(&q->cv, &q->mu);
        if (q->stop) {
            // Drop anything still queued; an in-flight announcement is
            // cancelled through q->cancel and finishes before this returns.
            while (q->head) {
                SpeakJob *j = q->head;
                q->head = j->next;
                q->pending--;
                speak_job_free(j);
            }
            q->tail = NULL;
            pthread_mutex_unlock(&q->mu);
            break;
        }
        SpeakJob *j = q->head;
        q->head = j->next;
        if (!q->head) q->tail = NULL;
        pthread_mutex_unlock(&q->mu);

        char err[256] = "";
        int rc;
        if (!q->fn || q->fn == schedule_speak_announce)
            rc = announce_impl(j->title, j->message, err, sizeof err,
                               queue_cancelled, q, &q->tts);
        else
            rc = q->fn(j->title, j->message, err, sizeof err,
                       queue_cancelled, q);
        if (rc == 1 || rc == 2) {
            fprintf(stderr, "kepler daemon: speech: %s\n",
                    err[0] ? err : "announcement failed");
            fflush(stderr);
        }
        speak_job_free(j);
        pthread_mutex_lock(&q->mu);
        if (q->pending > 0) q->pending--;
        pthread_mutex_unlock(&q->mu);
    }
    if (q->tts) tts_close(q->tts);
    return NULL;
}

SchedSpeakQueue *schedule_speak_queue_new_ex(int max_pending, SchedSpeakFn fn) {
    SchedSpeakQueue *q = calloc(1, sizeof *q);
    if (!q) return NULL;
    if (pthread_mutex_init(&q->mu, NULL) != 0) {
        free(q);
        return NULL;
    }
    if (pthread_cond_init(&q->cv, NULL) != 0) {
        pthread_mutex_destroy(&q->mu);
        free(q);
        return NULL;
    }
    q->cap = max_pending > 0 ? max_pending : 16;
    q->fn = fn;
    atomic_init(&q->cancel, 0);
    if (pthread_create(&q->th, NULL, speak_queue_worker, q) != 0) {
        pthread_cond_destroy(&q->cv);
        pthread_mutex_destroy(&q->mu);
        free(q);
        return NULL;
    }
    q->started = 1;
    return q;
}

SchedSpeakQueue *schedule_speak_queue_new(int max_pending) {
    return schedule_speak_queue_new_ex(max_pending, schedule_speak_announce);
}

int schedule_speak_queue_push(SchedSpeakQueue *q, const char *title,
                              const char *message) {
    if (!q) return -1;
    SpeakJob *j = calloc(1, sizeof *j);
    if (!j) return -1;
    j->title = strdup(title ? title : "");
    j->message = strdup(message ? message : "");
    if (!j->title || !j->message) {
        speak_job_free(j);
        return -1;
    }
    pthread_mutex_lock(&q->mu);
    if (q->stop || q->pending >= q->cap) {
        pthread_mutex_unlock(&q->mu);
        speak_job_free(j);
        return -1;
    }
    if (q->tail) q->tail->next = j;
    else q->head = j;
    q->tail = j;
    q->pending++;
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mu);
    return 0;
}

int schedule_speak_queue_pending(SchedSpeakQueue *q) {
    if (!q) return 0;
    pthread_mutex_lock(&q->mu);
    int n = q->pending;
    pthread_mutex_unlock(&q->mu);
    return n;
}

void schedule_speak_queue_free(SchedSpeakQueue *q) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    q->stop = 1;
    atomic_store(&q->cancel, 1);
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mu);
    if (q->started) pthread_join(q->th, NULL);
    while (q->head) {
        SpeakJob *j = q->head;
        q->head = j->next;
        speak_job_free(j);
    }
    pthread_cond_destroy(&q->cv);
    pthread_mutex_destroy(&q->mu);
    free(q);
}

int schedule_speak_queue_callback(const char *title, const char *message,
                                  char *err, size_t errcap, void *ctx) {
    SchedSpeakQueue *q = ctx;
    if (schedule_speak_queue_push(q, title, message) != 0) {
        if (err) snprintf(err, errcap, "speech queue is full or stopping");
        return 2;
    }
    return 0;
}
