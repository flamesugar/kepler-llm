// chat_daemon.c — persistent chatd service over the loaded Chat.
//
// One long-lived session journal plus an AF_UNIX newline-delimited JSON
// control socket. Ask jobs are serialized on one turn thread through the
// headless agent path; ping/status/stop/speak/voice stay responsive on their
// connection threads even while a slow model turn is generating. Optional
// voice capture feeds the same ask queue. All state lives in the Chat and in
// the append-only journal; nothing extra is persisted here.
#define _GNU_SOURCE
#include "chat_internal.h"
#include "chatd_proto.h"
#include "clocksub.h"
#include "kl_util.h"
#include "speech_text.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

// ---- systemd notify helpers (same wire protocol as schedule_cli.c) --------

static int chatd_sd_notify(const char *state) {
    const char *sock = getenv("NOTIFY_SOCKET");
    if (!sock || !*sock) return 0;
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    size_t len = strlen(sock);
    socklen_t alen;
    if (sock[0] == '@') {
        if (len > sizeof sa.sun_path) { errno = EINVAL; return -1; }
        sa.sun_path[0] = '\0';
        memcpy(sa.sun_path + 1, sock + 1, len - 1);
        alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + len);
    } else {
        if (len >= sizeof sa.sun_path) { errno = EINVAL; return -1; }
        memcpy(sa.sun_path, sock, len + 1);
        alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + len + 1);
    }
    int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    ssize_t n;
    do {
        n = sendto(fd, state, strlen(state), MSG_NOSIGNAL,
                   (struct sockaddr *)&sa, alen);
    } while (n < 0 && errno == EINTR);
    int e = errno;
    close(fd);
    errno = e;
    return n < 0 ? -1 : 0;
}

static long long chatd_watchdog_half_ms(void) {
    const char *s = getenv("WATCHDOG_USEC");
    if (!s || !*s) return 0;
    errno = 0;
    char *end = NULL;
    long long usec = strtoll(s, &end, 10);
    if (errno || end == s || *end || usec <= 0) return 0;
    long long ms = usec / 2000;
    if (ms < 10) ms = 10;
    return ms;
}

static int mkdir_path_0700(const char *path) {
    char tmp[PATH_MAX];
    int n = snprintf(tmp, sizeof tmp, "%s", path ? path : "");
    if (n < 0 || (size_t)n >= sizeof tmp) return -1;
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (*tmp && mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int mkdir_parent_0700(const char *file) {
    char dir[PATH_MAX];
    int n = snprintf(dir, sizeof dir, "%s", file ? file : "");
    if (n < 0 || (size_t)n >= sizeof dir) return -1;
    char *slash = strrchr(dir, '/');
    if (!slash || slash == dir) return 0;
    *slash = 0;
    return mkdir_path_0700(dir);
}

// ---- daemon state ---------------------------------------------------------

typedef struct AskJob {
    char *text;
    int mode;            // -1 = keep current, else MODE_CHAT/AGENT/PLAN
    int max_steps;       // -1 = keep current, else override for this turn
    int speak;           // -1 = daemon default, 0 = silent, 1 = speak
    int has_reply;       // connection job: wait for completion + reply
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int done;
    char *reply;
    struct AskJob *next;
} AskJob;

struct Daemon;
static struct Daemon *g_chatd;

typedef struct Daemon {
    Chat *c;
    char sock_path[PATH_MAX];
    char lock_path[PATH_MAX];
    char journal[PATH_MAX];
    int listen_fd;
    int lock_fd;
    int wake_pipe[2];
    time_t started;

    // serialized ask queue
    pthread_mutex_t q_mu;
    pthread_cond_t q_cv;
    AskJob *q_head, *q_tail;
    int q_len;

    // shared observable state
    pthread_mutex_t state_mu;
    pthread_cond_t state_cv;
    int busy, turn_active, listening;
    int active_conns;
    long long requests, turns;
    char last_error[512];
    char *last_answer;

    // voice capture
    pthread_mutex_t voice_ctl_mu;
    pthread_mutex_t voice_mu;
    pthread_t voice_thr;
    int voice_started, voice_on, voice_stop;

    // watchdog thread
    pthread_t notify_thr;
    int notify_started;
    long long hb_ms;
    pthread_mutex_t notify_mu;
    pthread_cond_t notify_cv;
} Daemon;

static volatile sig_atomic_t g_chatd_stop;
static int g_chatd_wake_wr = -1;

static void chatd_request_shutdown(void) {
    g_chatd_stop = 1;
    g_intr = 1;
    int fd = g_chatd_wake_wr;
    if (fd >= 0) {
        char b = 1;
        ssize_t w = write(fd, &b, 1);
        (void)w;
    }
}

static void chatd_signal(int sig) {
    (void)sig;
    chatd_request_shutdown();
}

static void chatd_cleanup(Daemon *d);

// ---- JSON helpers ---------------------------------------------------------

static char *reply_error(const char *msg) {
    KlBuf b = {0};
    if (kl_buf_s(&b, "{\"ok\":false,\"error\":") ||
        kl_json_quote(&b, msg ? msg : "error") ||
        kl_buf_s(&b, "}")) {
        kl_buf_free(&b);
        return strdup("{\"ok\":false,\"error\":\"out of memory\"}");
    }
    return b.p;
}

static void kv_str(KlBuf *b, int *first, const char *key, const char *val) {
    if (!*first) kl_buf_s(b, ",");
    *first = 0;
    kl_buf_s(b, "\"");
    kl_buf_s(b, key);
    kl_buf_s(b, "\":");
    kl_json_quote(b, val ? val : "");
}

static void kv_bool(KlBuf *b, int *first, const char *key, int val) {
    if (!*first) kl_buf_s(b, ",");
    *first = 0;
    kl_buf_s(b, "\"");
    kl_buf_s(b, key);
    kl_buf_s(b, val ? "\":true" : "\":false");
}

static void kv_ll(KlBuf *b, int *first, const char *key, long long val) {
    if (!*first) kl_buf_s(b, ",");
    *first = 0;
    kl_buf_addf(b, "\"%s\":%lld", key, val);
}

// ---- ask jobs -------------------------------------------------------------

static AskJob *askjob_new(const char *text, int mode, int max_steps,
                          int speak, int has_reply) {
    AskJob *j = calloc(1, sizeof *j);
    if (!j) return NULL;
    j->text = strdup(text ? text : "");
    if (!j->text) { free(j); return NULL; }
    pthread_mutex_init(&j->mu, NULL);
    pthread_cond_init(&j->cv, NULL);
    j->mode = mode;
    j->max_steps = max_steps;
    j->speak = speak;
    j->has_reply = has_reply;
    return j;
}

static void askjob_free(AskJob *j) {
    if (!j) return;
    free(j->text);
    free(j->reply);
    pthread_mutex_destroy(&j->mu);
    pthread_cond_destroy(&j->cv);
    free(j);
}

static int ask_enqueue(Daemon *d, AskJob *job) {
    pthread_mutex_lock(&d->q_mu);
    if (g_chatd_stop) { pthread_mutex_unlock(&d->q_mu); return -1; }
    if (d->q_len >= 64) { pthread_mutex_unlock(&d->q_mu); return -2; }
    job->next = NULL;
    if (d->q_tail) d->q_tail->next = job;
    else d->q_head = job;
    d->q_tail = job;
    d->q_len++;
    pthread_cond_signal(&d->q_cv);
    pthread_mutex_unlock(&d->q_mu);
    return 0;
}

static void job_finish(AskJob *job, char *reply) {
    if (job->has_reply) {
        pthread_mutex_lock(&job->mu);
        job->reply = reply;
        job->done = 1;
        pthread_cond_signal(&job->cv);
        pthread_mutex_unlock(&job->mu);
    } else {
        free(reply);
        askjob_free(job);
    }
}

static void daemon_set_mode(Chat *c, int m) {
    if (!c || m == c->mode) return;
    c->mode = m;
    c->warned_budget = 0;
    snprintf(c->cfg.mode, sizeof c->cfg.mode, "%s", mode_name(m));
    mcp_sync(c);
    if (c->started && c->n_hist > 0) c->mode_dirty = 1;
}

static char *build_ask_reply(Daemon *d, AskJob *job, HeadlessTurn *ht,
                             int failed, const char *mode_buf) {
    Chat *c = d->c;
    KlBuf b = {0};
    if (failed) {
        const char *err = ht->error && *ht->error ? ht->error : "agent turn failed";
        pthread_mutex_lock(&d->state_mu);
        snprintf(d->last_error, sizeof d->last_error, "%s", err);
        pthread_mutex_unlock(&d->state_mu);
        if (kl_buf_s(&b, "{\"ok\":false,\"error\":") || kl_json_quote(&b, err) ||
            kl_buf_s(&b, "}")) {
            kl_buf_free(&b);
            return reply_error(err);
        }
        return b.p;
    }
    const char *ans = ht->answer ? ht->answer : "";
    const char *spoken = ht->spoken_answer ? ht->spoken_answer : "";
    if (kl_buf_s(&b, "{\"ok\":true,\"answer\":") || kl_json_quote(&b, ans) ||
        kl_buf_s(&b, ",\"spoken_answer\":") || kl_json_quote(&b, spoken) ||
        kl_buf_s(&b, ",\"actions\":["))
        goto oom;
    for (int i = 0; i < ht->nactions; i++) {
        HeadlessAction *a = &ht->actions[i];
        if (i && kl_buf_s(&b, ",")) goto oom;
        if (kl_buf_s(&b, "{\"name\":") || kl_json_quote(&b, a->name ? a->name : "") ||
            kl_buf_s(&b, ",\"summary\":") ||
            kl_json_quote(&b, a->summary ? a->summary : "") ||
            kl_buf_addf(&b, ",\"ok\":%s,\"at\":%lld}", a->ok ? "true" : "false",
                        a->at))
            goto oom;
    }
    if (kl_buf_s(&b, "],\"mode\":") ||
        kl_json_quote(&b, mode_buf && *mode_buf ? mode_buf : mode_name(c->mode)) ||
        kl_buf_addf(&b, ",\"ptok\":%d,\"gtok\":%d,\"prefill_ms\":%.3f,"
                        "\"decode_ms\":%.3f,\"ttfb_ms\":%.3f,\"journal\":",
                    ht->ptok, ht->gtok, ht->prefill_ms, ht->decode_ms,
                    ht->ttfb_ms) ||
        kl_json_quote(&b, d->journal) || kl_buf_s(&b, "}"))
        goto oom;

    pthread_mutex_lock(&d->state_mu);
    d->last_error[0] = 0;
    free(d->last_answer);
    d->last_answer = strdup(ans);
    pthread_mutex_unlock(&d->state_mu);

    int do_speak = job->speak > 0 ? 1
                 : job->speak == 0 ? 0
                 : (c->cfg.speak && c->cfg.speak_auto);
    if (do_speak) {
        const char *say = *spoken ? spoken : ans;
        if (*say) chat_speak_play(&c->cfg, say);
    }
    return b.p;
oom:
    kl_buf_free(&b);
    return reply_error("out of memory");
}

static char *daemon_run_job(Daemon *d, AskJob *job) {
    Chat *c = d->c;
    int old_mode = c->mode;
    int mode_changed = 0;
    if (job->mode >= 0 && job->mode != c->mode) {
        daemon_set_mode(c, job->mode);
        mode_changed = 1;
    }
    int old_max = c->max_steps;
    if (job->max_steps >= 0) c->max_steps = job->max_steps;

    HeadlessTurn ht;
    memset(&ht, 0, sizeof ht);
    int failed = 1;
    if (!g_chatd_stop) {
        failed = run_turn_headless(c, job->text, &ht);
    } else {
        ht.error = strdup("chatd is stopping");
    }
    char mode_buf[16];
    snprintf(mode_buf, sizeof mode_buf, "%s", mode_name(c->mode));

    char *reply = build_ask_reply(d, job, &ht, failed, mode_buf);
    headless_turn_free(&ht);

    if (mode_changed) daemon_set_mode(c, old_mode);
    c->max_steps = old_max;

    pthread_mutex_lock(&d->state_mu);
    d->turns++;
    pthread_mutex_unlock(&d->state_mu);

    return reply;
}

static void *turn_thread(void *arg) {
    Daemon *d = arg;
    for (;;) {
        pthread_mutex_lock(&d->q_mu);
        while (!d->q_head && !g_chatd_stop)
            pthread_cond_wait(&d->q_cv, &d->q_mu);
        if (!d->q_head) {
            pthread_mutex_unlock(&d->q_mu);
            break;
        }
        AskJob *job = d->q_head;
        d->q_head = job->next;
        if (!d->q_head) d->q_tail = NULL;
        d->q_len--;
        pthread_mutex_unlock(&d->q_mu);

        if (g_chatd_stop) {
            job_finish(job, reply_error("chatd is stopping"));
            continue;
        }
        pthread_mutex_lock(&d->state_mu);
        d->busy = 1;
        d->turn_active = 1;
        g_intr = 0;                 // a stale stop must not kill the new turn
        pthread_mutex_unlock(&d->state_mu);

        char *reply = daemon_run_job(d, job);

        pthread_mutex_lock(&d->state_mu);
        d->busy = 0;
        d->turn_active = 0;
        g_intr = 0;
        pthread_mutex_unlock(&d->state_mu);

        job_finish(job, reply);
    }
    return NULL;
}

// ---- voice capture thread -------------------------------------------------

static int voice_stop_requested(Daemon *d) {
    if (g_chatd_stop) return 1;
    pthread_mutex_lock(&d->voice_mu);
    int s = d->voice_stop;
    pthread_mutex_unlock(&d->voice_mu);
    return s;
}

static int voice_idle_stop(void *ctx) {
    Daemon *d = ctx;
    if (voice_stop_requested(d)) return 1;
    pthread_mutex_lock(&d->state_mu);
    int busy = d->busy;
    pthread_mutex_unlock(&d->state_mu);
    return busy || chat_speak_busy();
}

typedef struct { Daemon *d; int woken; } VoiceBarge;

static int voice_barge_stop(void *ctx) {
    VoiceBarge *b = ctx;
    if (voice_stop_requested(b->d)) return 1;
    if (b->woken) return 0;
    pthread_mutex_lock(&b->d->state_mu);
    int busy = b->d->busy;
    pthread_mutex_unlock(&b->d->state_mu);
    return busy || !chat_speak_busy();
}

static void voice_barge_wake(void *ctx) {
    VoiceBarge *b = ctx;
    if (!b || b->woken) return;
    b->woken = 1;
    chat_speak_stop();
}

static void voice_snapshot_cfg(Daemon *d, ChatConfig *cfg) {
    pthread_mutex_lock(&d->voice_mu);
    memcpy(cfg, &d->c->cfg, sizeof *cfg);
    pthread_mutex_unlock(&d->voice_mu);
}

static void voice_set_listening(Daemon *d, int v) {
    pthread_mutex_lock(&d->state_mu);
    d->listening = v;
    pthread_mutex_unlock(&d->state_mu);
}

static void *voice_thread_fn(void *arg) {
    Daemon *d = arg;
    Chat *c = d->c;
    for (;;) {
        if (voice_stop_requested(d)) break;

        pthread_mutex_lock(&d->state_mu);
        int busy = d->busy;
        pthread_mutex_unlock(&d->state_mu);
        int speaking = chat_speak_busy();
        if (busy) {
            struct timespec ts = { 0, 100 * 1000 * 1000 };
            nanosleep(&ts, NULL);
            continue;
        }

        ChatConfig cfg;
        voice_snapshot_cfg(d, &cfg);
        if (speaking) {
            if (!(cfg.barge_in && cfg.wake_word[0])) {
                struct timespec ts = { 0, 100 * 1000 * 1000 };
                nanosleep(&ts, NULL);
                continue;
            }
            VoiceBarge b = { d, 0 };
            int failed = 0, wake_missed = 0;
            voice_set_listening(d, 1);
            char *heard = chat_voice_listen_wake_ex(20000, &cfg,
                                                    voice_barge_stop, &b,
                                                    &failed, &wake_missed,
                                                    voice_barge_wake, &b,
                                                    NULL, NULL);
            voice_set_listening(d, 0);
            if (voice_stop_requested(d)) { free(heard); break; }
            int still = !b.woken && !busy && chat_speak_busy();
            if (failed && !b.woken && !still) { free(heard); continue; }
            if (failed) {
                pthread_mutex_lock(&d->state_mu);
                snprintf(d->last_error, sizeof d->last_error,
                         "microphone unavailable during playback");
                pthread_mutex_unlock(&d->state_mu);
                free(heard);
                continue;
            }
            if (heard && speech_wake_match(heard, cfg.wake_word)) {
                chat_speak_stop();
                char *request = speech_wake_strip(heard, cfg.wake_word);
                if (request) {
                    AskJob *job = askjob_new(request, -1, -1, -1, 0);
                    if (job && ask_enqueue(d, job) != 0) askjob_free(job);
                    free(request);
                }
            }
            free(heard);
            continue;
        }

        int failed = 0, wake_missed = 0;
        voice_set_listening(d, 1);
        char *heard = chat_voice_listen_wake_ex(20000, &cfg, voice_idle_stop, d,
                                                &failed, &wake_missed,
                                                NULL, NULL, NULL, NULL);
        voice_set_listening(d, 0);
        if (voice_stop_requested(d)) { free(heard); break; }
        if (failed) {
            pthread_mutex_lock(&d->state_mu);
            snprintf(d->last_error, sizeof d->last_error,
                     "microphone or recogniser unavailable");
            pthread_mutex_unlock(&d->state_mu);
            pthread_mutex_lock(&d->voice_mu);
            d->voice_on = 0;
            pthread_mutex_unlock(&d->voice_mu);
            fprintf(stderr, "chatd: voice capture unavailable; microphone/ASR "
                            "disabled\n");
            fflush(stderr);
            free(heard);
            break;
        }
        (void)wake_missed;
        if (!heard) continue;
        char *request = speech_wake_strip(heard, cfg.wake_word);
        free(heard);
        if (!request) continue;
        int cmd = speech_voice_command(request);
        if (cmd == 1) {
            free(request);
            chat_speak_stop();
            continue;
        }
        if (cmd == 2) {
            free(request);
            fprintf(stderr, "chatd: voice cannot stop the service; use "
                            "`kepler chatd stop`\n");
            continue;
        }
        if (cmd == 3) {
            free(request);
            pthread_mutex_lock(&d->state_mu);
            char *ans = d->last_answer ? strdup(d->last_answer) : NULL;
            pthread_mutex_unlock(&d->state_mu);
            if (ans && *ans) chat_speak_play(&cfg, ans);
            free(ans);
            continue;
        }
        if (cmd == 4) {
            free(request);
            pthread_mutex_lock(&d->voice_mu);
            c->cfg.hands_free = 1;
            pthread_mutex_unlock(&d->voice_mu);
            continue;
        }
        AskJob *job = askjob_new(request, -1, -1, -1, 0);
        free(request);
        if (job && ask_enqueue(d, job) != 0) askjob_free(job);
        // Half-duplex: the next iteration waits while the turn/speech is busy.
    }
    return NULL;
}

static void voice_disable(Daemon *d) {
    pthread_mutex_lock(&d->voice_ctl_mu);
    pthread_t th;
    pthread_mutex_lock(&d->voice_mu);
    d->voice_stop = 1;
    int have = d->voice_started != 0;
    if (have) { th = d->voice_thr; d->voice_started = 0; }
    d->voice_on = 0;
    d->c->cfg.hands_free = 0;
    pthread_mutex_unlock(&d->voice_mu);
    if (have) pthread_join(th, NULL);
    pthread_mutex_lock(&d->state_mu);
    d->listening = 0;
    pthread_mutex_unlock(&d->state_mu);
    pthread_mutex_unlock(&d->voice_ctl_mu);
}

static int voice_enable(Daemon *d, const char *wake_word, char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    pthread_mutex_lock(&d->voice_ctl_mu);
    // Join a previous thread (stopped on request or exited after a mic error).
    {
        pthread_t old;
        pthread_mutex_lock(&d->voice_mu);
        d->voice_stop = 1;
        int have = d->voice_started != 0;
        if (have) { old = d->voice_thr; d->voice_started = 0; }
        pthread_mutex_unlock(&d->voice_mu);
        if (have) pthread_join(old, NULL);
    }
    pthread_mutex_lock(&d->voice_mu);
    d->voice_stop = 0;
    d->c->cfg.hands_free = 1;
    d->c->cfg.speak = 1;
    d->c->cfg.speak_auto = 1;
    if (wake_word) {
        if (!strcmp(wake_word, "off") || !strcmp(wake_word, "any") ||
            !strcmp(wake_word, "-"))
            d->c->cfg.wake_word[0] = 0;
        else
            snprintf(d->c->cfg.wake_word, sizeof d->c->cfg.wake_word, "%s",
                     wake_word);
    }
    pthread_mutex_unlock(&d->voice_mu);
    int rc = pthread_create(&d->voice_thr, NULL, voice_thread_fn, d);
    if (rc != 0) {
        if (err && errcap)
            snprintf(err, errcap, "cannot start voice thread: %s", strerror(rc));
        pthread_mutex_unlock(&d->voice_ctl_mu);
        return -1;
    }
    pthread_mutex_lock(&d->voice_mu);
    d->voice_started = 1;
    d->voice_on = 1;
    pthread_mutex_unlock(&d->voice_mu);
    pthread_mutex_unlock(&d->voice_ctl_mu);
    return 0;
}

// ---- request handlers -----------------------------------------------------

static char *reply_ping(void) {
    KlBuf b = {0};
    if (kl_buf_addf(&b, "{\"ok\":true,\"pong\":true,\"pid\":%ld,\"version\":%d}",
                    (long)getpid(), CHATD_PROTO_VERSION)) {
        kl_buf_free(&b);
        return reply_error("out of memory");
    }
    return b.p;
}

static char *reply_status(Daemon *d) {
    pthread_mutex_lock(&d->state_mu);
    int busy = d->busy, q = 0, listening = d->listening;
    long long requests = d->requests, turns = d->turns;
    char last_error[512];
    memcpy(last_error, d->last_error, sizeof last_error);
    last_error[sizeof last_error - 1] = 0;
    pthread_mutex_unlock(&d->state_mu);
    pthread_mutex_lock(&d->q_mu);
    q = d->q_len;
    pthread_mutex_unlock(&d->q_mu);
    pthread_mutex_lock(&d->voice_mu);
    int voice = d->voice_on;
    char wake[sizeof d->c->cfg.wake_word];
    snprintf(wake, sizeof wake, "%s", d->c->cfg.wake_word);
    int hands = d->c->cfg.hands_free;
    pthread_mutex_unlock(&d->voice_mu);

    int speak_busy = chat_speak_busy() ? 1 : 0;
    int ctx = chat_ctx(d->c);
    int mode = d->c->mode;
    long long up = (long long)(time(NULL) - d->started) * 1000;
    if (up < 0) up = 0;

    KlBuf b = {0};
    int first = 1;
    if (kl_buf_s(&b, "{")) goto oom;
    kv_bool(&b, &first, "ok", 1);
    kv_ll(&b, &first, "pid", (long long)getpid());
    kv_str(&b, &first, "model", d->c->model ? d->c->model : "");
    kv_ll(&b, &first, "ctx", ctx);
    kv_str(&b, &first, "mode", mode_name(mode));
    kv_str(&b, &first, "journal", d->journal);
    kv_bool(&b, &first, "ready", 1);
    kv_bool(&b, &first, "busy", busy);
    kv_ll(&b, &first, "queue", q);
    kv_bool(&b, &first, "voice", voice);
    kv_bool(&b, &first, "listening", listening);
    kv_bool(&b, &first, "hands_free", hands);
    kv_str(&b, &first, "wake_word", wake);
    kv_bool(&b, &first, "barge_in", d->c->cfg.barge_in ? 1 : 0);
    kv_bool(&b, &first, "speak_busy", speak_busy);
    kv_ll(&b, &first, "uptime_ms", up);
    kv_ll(&b, &first, "requests", requests);
    kv_ll(&b, &first, "turns", turns);
    kv_str(&b, &first, "last_error", last_error);
    if (kl_buf_s(&b, "}")) goto oom;
    return b.p;
oom:
    kl_buf_free(&b);
    return reply_error("out of memory");
}

// Parse one request object and dispatch it. Returns a malloc'd reply line
// without the trailing newline.
static char *handle_request(Daemon *d, const char *line) {
    KlJsonCur root = { line, line + strlen(line) }, opv;
    kl_json_ws(&root);
    if (root.p >= root.e || *root.p != '{') return reply_error("malformed JSON");
    const char *end = NULL;
    if (kl_json_skip(root.p, root.e, &end, 0)) return reply_error("malformed JSON");
    while (end < root.e && isspace((unsigned char)*end)) end++;
    if (end != root.e) return reply_error("malformed JSON");
    if (!kl_json_member(root, "op", &opv)) return reply_error("missing op");
    char *op = kl_json_str(&opv);
    if (!op) return reply_error("op must be a string");
    char *reply = NULL;

    if (!strcmp(op, "ping")) {
        reply = reply_ping();
    } else if (!strcmp(op, "status")) {
        reply = reply_status(d);
    } else if (!strcmp(op, "stop")) {
        pthread_mutex_lock(&d->state_mu);
        int active = d->turn_active;
        if (active) g_intr = 1;
        pthread_mutex_unlock(&d->state_mu);
        int speaking = chat_speak_busy() ? 1 : 0;
        if (speaking) chat_speak_stop();
        KlBuf b = {0};
        if (kl_buf_addf(&b, "{\"ok\":true,\"stopped\":%s}",
                        (active || speaking) ? "true" : "false"))
            reply = reply_error("out of memory");
        else
            reply = b.p;
    } else if (!strcmp(op, "shutdown")) {
        chatd_request_shutdown();
        reply = strdup("{\"ok\":true,\"shutdown\":true}");
        if (!reply) reply = reply_error("out of memory");
    } else if (!strcmp(op, "ask")) {
        char *text = NULL;
        KlJsonCur tv;
        if (kl_json_member(root, "text", &tv)) text = kl_json_str(&tv);
        if (!text) {
            reply = reply_error("ask needs a text string");
        } else if (!*text) {
            reply = reply_error("empty text");
            free(text);
        } else if (strlen(text) > 512 * 1024) {
            reply = reply_error("text too long");
            free(text);
        } else {
            int mode = -1, max_steps = -1, speak = -1;
            int bad = 0;
            KlJsonCur mv;
            if (kl_json_member(root, "mode", &mv)) {
                char *ms = kl_json_str(&mv);
                if (!ms) bad = 1;
                else if (!strcmp(ms, "chat")) mode = MODE_CHAT;
                else if (!strcmp(ms, "agent")) mode = MODE_AGENT;
                else if (!strcmp(ms, "plan")) mode = MODE_PLAN;
                else bad = 1;
                free(ms);
                if (bad) reply = reply_error("unknown mode");
            }
            if (!bad) {
                KlJsonCur nv;
                if (kl_json_member(root, "max_steps", &nv)) {
                    kl_json_ws(&nv);
                    long long n = kl_json_ll(nv);
                    if (n < 0 || n > 100000) bad = 1;
                    else max_steps = (int)n;
                    if (bad) reply = reply_error("bad max_steps");
                }
            }
            if (!bad) {
                KlJsonCur sv;
                if (kl_json_member(root, "speak", &sv)) {
                    kl_json_ws(&sv);
                    if (sv.p < sv.e && *sv.p == 't') speak = 1;
                    else if (sv.p < sv.e && *sv.p == 'f') speak = 0;
                    else bad = 1;
                    if (bad) reply = reply_error("speak must be boolean");
                }
            }
            if (!bad) {
                AskJob *job = askjob_new(text, mode, max_steps, speak, 1);
                if (!job) {
                    reply = reply_error("out of memory");
                } else {
                    int rc = ask_enqueue(d, job);
                    if (rc != 0) {
                        askjob_free(job);
                        reply = reply_error(rc == -2 ? "queue is full"
                                                     : "chatd is stopping");
                    } else {
                        pthread_mutex_lock(&job->mu);
                        while (!job->done) pthread_cond_wait(&job->cv, &job->mu);
                        reply = job->reply;
                        job->reply = NULL;
                        pthread_mutex_unlock(&job->mu);
                        askjob_free(job);
                    }
                }
            }
            free(text);
        }
    } else if (!strcmp(op, "speak") || !strcmp(op, "say")) {
        KlJsonCur tv;
        char *text = kl_json_member(root, "text", &tv) ? kl_json_str(&tv) : NULL;
        if (!text) {
            reply = reply_error("speak needs a text string");
        } else if (!*text) {
            reply = reply_error("empty text");
        } else {
            int rc = chat_speak_play(&d->c->cfg, text);
            if (rc == 0)
                reply = strdup("{\"ok\":true,\"queued\":true}");
            else if (rc > 0)
                reply = reply_error("speech is busy");
            else
                reply = reply_error("speech is unavailable");
            if (!reply) reply = reply_error("out of memory");
        }
        free(text);
    } else if (!strcmp(op, "voice")) {
        KlJsonCur ev, wv;
        int have_enable = kl_json_member(root, "enable", &ev);
        int enable = 0;
        if (!have_enable) {
            reply = reply_error("voice needs enable boolean");
        } else {
            kl_json_ws(&ev);
            if (ev.p < ev.e && *ev.p == 't') enable = 1;
            else if (ev.p < ev.e && *ev.p == 'f') enable = 0;
            else {
                reply = reply_error("enable must be boolean");
                free(op);
                return reply;
            }
            char *wake = NULL;
            if (kl_json_member(root, "wake_word", &wv)) {
                wake = kl_json_str(&wv);
                if (!wake) {
                    reply = reply_error("wake_word must be a string");
                } else if (strlen(wake) >= sizeof d->c->cfg.wake_word) {
                    reply = reply_error("wake word too long");
                    free(wake);
                    wake = NULL;
                }
            }
            if (!reply) {
                if (enable) {
                    char err[256] = "";
                    // Update wake word even if the thread is already running:
                    // voice_enable joins/restarts it so the new cfg applies.
                    if (wake) {
                        // pass through; voice_enable applies and restarts
                    }
                    if (voice_enable(d, wake, err, sizeof err) != 0) {
                        reply = reply_error(err[0] ? err : "cannot start voice");
                    } else {
                        KlBuf b = {0};
                        if (kl_buf_s(&b, "{\"ok\":true,\"voice\":true,\"wake_word\":")) {
                            kl_buf_free(&b);
                            reply = reply_error("out of memory");
                        } else {
                            pthread_mutex_lock(&d->voice_mu);
                            char wkp[sizeof d->c->cfg.wake_word];
                            snprintf(wkp, sizeof wkp, "%s", d->c->cfg.wake_word);
                            pthread_mutex_unlock(&d->voice_mu);
                            kl_json_quote(&b, wkp);
                            kl_buf_s(&b, "}");
                            reply = b.p;
                        }
                    }
                } else {
                    if (wake) {
                        pthread_mutex_lock(&d->voice_mu);
                        if (!strcmp(wake, "off") || !strcmp(wake, "any") ||
                            !strcmp(wake, "-"))
                            d->c->cfg.wake_word[0] = 0;
                        else
                            snprintf(d->c->cfg.wake_word,
                                     sizeof d->c->cfg.wake_word, "%s", wake);
                        pthread_mutex_unlock(&d->voice_mu);
                    }
                    voice_disable(d);
                    reply = strdup("{\"ok\":true,\"voice\":false}");
                    if (!reply) reply = reply_error("out of memory");
                }
            }
            free(wake);
        }
    } else {
        reply = reply_error("unknown op");
    }
    free(op);
    return reply;
}

// ---- connection threads ---------------------------------------------------

typedef struct { Daemon *d; int fd; } ConnArg;

static void *conn_thread_fn(void *arg) {
    ConnArg *ca = arg;
    Daemon *d = ca->d;
    int fd = ca->fd;
    free(ca);
    ChatdLineReader r;
    chatd_reader_init(&r);
    for (;;) {
        char *line = NULL;
        char err[160] = "";
        int rr = chatd_read_line(fd, &r, &line, 200, err, sizeof err);
        if (rr == -3) {
            if (g_chatd_stop) break;
            continue;
        }
        if (rr != 1) {
            if (rr == -2) {
                char *msg = reply_error("line too long");
                if (msg) {
                    size_t n = strlen(msg);
                    char *out = malloc(n + 2);
                    if (out) {
                        memcpy(out, msg, n);
                        out[n] = '\n';
                        out[n + 1] = 0;
                        chatd_send_all(fd, out, n + 1);
                        free(out);
                    }
                    free(msg);
                }
            }
            break;
        }
        pthread_mutex_lock(&d->state_mu);
        d->requests++;
        pthread_mutex_unlock(&d->state_mu);

        char *reply = handle_request(d, line);
        free(line);
        if (!reply) reply = reply_error("out of memory");
        if (reply) {
            size_t n = strlen(reply);
            char *out = malloc(n + 2);
            if (out) {
                memcpy(out, reply, n);
                out[n] = '\n';
                out[n + 1] = 0;
                chatd_send_all(fd, out, n + 1);
                free(out);
            }
            free(reply);
        }
        if (g_chatd_stop) break;
    }
    chatd_reader_free(&r);
    close(fd);
    pthread_mutex_lock(&d->state_mu);
    d->active_conns--;
    pthread_cond_broadcast(&d->state_cv);
    pthread_mutex_unlock(&d->state_mu);
    return NULL;
}

// ---- watchdog thread ------------------------------------------------------

static void *notify_thread_fn(void *arg) {
    Daemon *d = arg;
    while (!g_chatd_stop) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        long long add = d->hb_ms * 1000000LL;
        ts.tv_sec += (time_t)(add / 1000000000LL);
        ts.tv_nsec += (long)(add % 1000000000LL);
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec++;
            ts.tv_nsec -= 1000000000L;
        }
        pthread_mutex_lock(&d->notify_mu);
        int rc = 0;
        while (!g_chatd_stop && rc != ETIMEDOUT)
            rc = pthread_cond_timedwait(&d->notify_cv, &d->notify_mu, &ts);
        int stop = g_chatd_stop;
        pthread_mutex_unlock(&d->notify_mu);
        if (stop) break;
        chatd_sd_notify("WATCHDOG=1");
    }
    return NULL;
}

// ---- setup / cleanup ------------------------------------------------------

static void chatd_cleanup(Daemon *d) {
    if (!d) return;
    if (d->sock_path[0]) unlink(d->sock_path);
    if (d->lock_fd >= 0) {
        close(d->lock_fd);
        d->lock_fd = -1;
    }
    if (d->lock_path[0]) unlink(d->lock_path);
}

static int open_journal(Daemon *d, const char *journal_arg) {
    Chat *c = d->c;
    char path[PATH_MAX];
    if (journal_arg && *journal_arg) {
        if (snprintf(path, sizeof path, "%s", journal_arg) >= (int)sizeof path)
            return -1;
    } else {
        char dir[PATH_MAX];
        if (slog_default_dir(dir, sizeof dir) != 0 ||
            snprintf(path, sizeof path, "%s/chatd.jsonl", dir) >= (int)sizeof path)
            return -1;
    }
    if (snprintf(d->journal, sizeof d->journal, "%s", path) >= (int)sizeof d->journal)
        return -1;
    c->repl = 1;
    c->park_on = 0;
    if (access(path, F_OK) == 0) {
        char arg[PATH_MAX];
        snprintf(arg, sizeof arg, "%s", path);
        if (resume_session_ex(c, arg, 0) && c->log) return 0;
        if (c->log) history_close(c);
    }
    history_open_journal(c, path);
    return c->log ? 0 : -1;
}

int chat_daemon_run(Chat *c, const char *socket_override, const char *journal_arg) {
    static Daemon d;
    g_headless = 1;             // notes/journal messages belong on stderr/log
    memset(&d, 0, sizeof d);
    d.c = c;
    d.listen_fd = -1;
    d.lock_fd = -1;
    d.wake_pipe[0] = d.wake_pipe[1] = -1;
    if (chatd_default_socket(socket_override, d.sock_path, sizeof d.sock_path) != 0) {
        fprintf(stderr, "chatd: bad socket path\n");
        return 1;
    }
    if (snprintf(d.lock_path, sizeof d.lock_path, "%s.lock", d.sock_path) >=
        (int)sizeof d.lock_path) {
        fprintf(stderr, "chatd: socket path too long for lock file\n");
        return 1;
    }
    pthread_mutex_init(&d.q_mu, NULL);
    pthread_cond_init(&d.q_cv, NULL);
    pthread_mutex_init(&d.state_mu, NULL);
    pthread_cond_init(&d.state_cv, NULL);
    pthread_mutex_init(&d.voice_ctl_mu, NULL);
    pthread_mutex_init(&d.voice_mu, NULL);
    pthread_mutex_init(&d.notify_mu, NULL);
    pthread_cond_init(&d.notify_cv, NULL);

    if (mkdir_parent_0700(d.sock_path) != 0) {
        fprintf(stderr, "chatd: cannot create socket directory: %s\n",
                strerror(errno));
        goto fail;
    }
    d.lock_fd = open(d.lock_path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (d.lock_fd < 0) {
        fprintf(stderr, "chatd: cannot open lock %s: %s\n", d.lock_path,
                strerror(errno));
        goto fail;
    }
    if (flock(d.lock_fd, LOCK_EX | LOCK_NB) != 0) {
        if (errno == EWOULDBLOCK || errno == EAGAIN)
            fprintf(stderr, "chatd: another instance is already running on %s\n",
                    d.sock_path);
        else
            fprintf(stderr, "chatd: cannot lock %s: %s\n", d.lock_path,
                    strerror(errno));
        close(d.lock_fd);
        d.lock_fd = -1;
        goto fail;
    }
    if (ftruncate(d.lock_fd, 0) == 0) {
        char pidbuf[32];
        int pn = snprintf(pidbuf, sizeof pidbuf, "%ld\n", (long)getpid());
        if (pn > 0) {
            ssize_t w = write(d.lock_fd, pidbuf, (size_t)pn);
            (void)w;
        }
    }

    if (open_journal(&d, journal_arg) != 0) {
        fprintf(stderr, "chatd: cannot open journal %s\n", d.journal);
        goto fail;
    }

    if (unlink(d.sock_path) != 0 && errno != ENOENT) {
        fprintf(stderr, "chatd: cannot remove stale socket %s: %s\n",
                d.sock_path, strerror(errno));
        goto fail;
    }
    d.listen_fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (d.listen_fd < 0) {
        fprintf(stderr, "chatd: socket: %s\n", strerror(errno));
        goto fail;
    }
    {
        struct sockaddr_un sa;
        memset(&sa, 0, sizeof sa);
        sa.sun_family = AF_UNIX;
        if (strlen(d.sock_path) >= sizeof sa.sun_path) {
            fprintf(stderr, "chatd: socket path too long\n");
            goto fail;
        }
        snprintf(sa.sun_path, sizeof sa.sun_path, "%s", d.sock_path);
        if (bind(d.listen_fd, (struct sockaddr *)&sa, sizeof sa) != 0) {
            fprintf(stderr, "chatd: bind %s: %s\n", d.sock_path, strerror(errno));
            goto fail;
        }
        chmod(d.sock_path, 0600);
        if (listen(d.listen_fd, 16) != 0) {
            fprintf(stderr, "chatd: listen: %s\n", strerror(errno));
            goto fail;
        }
        int fl = fcntl(d.listen_fd, F_GETFL, 0);
        if (fl >= 0) fcntl(d.listen_fd, F_SETFL, fl | O_NONBLOCK);
    }
    if (pipe(d.wake_pipe) != 0) {
        fprintf(stderr, "chatd: pipe: %s\n", strerror(errno));
        goto fail;
    }
    for (int i = 0; i < 2; i++) {
        int fl = fcntl(d.wake_pipe[i], F_GETFL, 0);
        if (fl >= 0) fcntl(d.wake_pipe[i], F_SETFL, fl | O_NONBLOCK);
    }
    g_chatd_wake_wr = d.wake_pipe[1];
    g_chatd_stop = 0;
    g_chatd = &d;
    g_intr = 0;

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = chatd_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    // Hands-free from config/--hands-free: keep the saved settings untouched
    // and enable speech for the daemon voice loop.
    if (c->cfg.hands_free) voice_enable(&d, NULL, NULL, 0);

    d.started = time(NULL);
    pthread_t turn_thr;
    if (pthread_create(&turn_thr, NULL, turn_thread, &d) != 0) {
        fprintf(stderr, "chatd: cannot start turn thread\n");
        goto fail;
    }

    printf("chatd: listening on %s (pid %ld, journal %s)\n", d.sock_path,
           (long)getpid(), d.journal);
    fflush(stdout);
    if (chatd_sd_notify("READY=1") != 0 && getenv("NOTIFY_SOCKET"))
        fprintf(stderr, "chatd: cannot send READY=1 to NOTIFY_SOCKET: %s\n",
                strerror(errno));
    d.hb_ms = chatd_watchdog_half_ms();
    if (d.hb_ms > 0 && getenv("NOTIFY_SOCKET")) {
        if (pthread_create(&d.notify_thr, NULL, notify_thread_fn, &d) == 0)
            d.notify_started = 1;
    }

    while (!g_chatd_stop) {
        struct pollfd pfds[2] = {
            { d.listen_fd, POLLIN, 0 },
            { d.wake_pipe[0], POLLIN, 0 },
        };
        int pr = poll(pfds, 2, 1000);
        if (pr < 0) {
            if (errno == EINTR) continue;
            fprintf(stderr, "chatd: poll: %s\n", strerror(errno));
            break;
        }
        if (pfds[1].revents & POLLIN) {
            char tmp[64];
            while (read(d.wake_pipe[0], tmp, sizeof tmp) > 0) {}
        }
        if (pfds[0].revents & POLLIN) {
            for (;;) {
                int cfd = accept(d.listen_fd, NULL, NULL);
                if (cfd < 0) {
                    if (errno == EINTR) continue;
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    break;
                }
                int fl = fcntl(cfd, F_GETFL, 0);
                if (fl >= 0) fcntl(cfd, F_SETFL, fl | O_NONBLOCK);
                ConnArg *ca = malloc(sizeof *ca);
                pthread_t th;
                if (!ca) { close(cfd); continue; }
                ca->d = &d;
                ca->fd = cfd;
                pthread_mutex_lock(&d.state_mu);
                d.active_conns++;
                pthread_mutex_unlock(&d.state_mu);
                pthread_attr_t attr;
                pthread_attr_init(&attr);
                pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
                int rc = pthread_create(&th, &attr, conn_thread_fn, ca);
                pthread_attr_destroy(&attr);
                if (rc != 0) {
                    free(ca);
                    close(cfd);
                    pthread_mutex_lock(&d.state_mu);
                    d.active_conns--;
                    pthread_cond_broadcast(&d.state_cv);
                    pthread_mutex_unlock(&d.state_mu);
                }
            }
        }
    }

    // Shutdown: stop accepting, interrupt the running turn, fail queued jobs.
    if (d.listen_fd >= 0) {
        close(d.listen_fd);
        d.listen_fd = -1;
    }
    g_chatd_stop = 1;
    g_intr = 1;
    pthread_mutex_lock(&d.q_mu);
    pthread_cond_broadcast(&d.q_cv);
    pthread_mutex_unlock(&d.q_mu);
    pthread_mutex_lock(&d.notify_mu);
    pthread_cond_broadcast(&d.notify_cv);
    pthread_mutex_unlock(&d.notify_mu);
    if (d.notify_started) {
        pthread_join(d.notify_thr, NULL);
        d.notify_started = 0;
    }
    voice_disable(&d);
    pthread_join(turn_thr, NULL);
    chat_speak_stop();

    // Let connection threads flush any final stop/error reply before the
    // process (and this stack Daemon) goes away.
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += 5;
    pthread_mutex_lock(&d.state_mu);
    while (d.active_conns > 0) {
        if (pthread_cond_timedwait(&d.state_cv, &d.state_mu, &deadline) == ETIMEDOUT)
            break;
    }
    pthread_mutex_unlock(&d.state_mu);

    chatd_sd_notify("STOPPING=1");
    chatd_cleanup(&d);
    if (d.wake_pipe[0] >= 0) close(d.wake_pipe[0]);
    if (d.wake_pipe[1] >= 0) close(d.wake_pipe[1]);
    g_chatd_wake_wr = -1;
    g_chatd = NULL;
    pthread_mutex_destroy(&d.q_mu);
    pthread_cond_destroy(&d.q_cv);
    pthread_mutex_destroy(&d.state_mu);
    pthread_cond_destroy(&d.state_cv);
    pthread_mutex_destroy(&d.voice_ctl_mu);
    pthread_mutex_destroy(&d.voice_mu);
    pthread_mutex_destroy(&d.notify_mu);
    pthread_cond_destroy(&d.notify_cv);
    return 0;

fail:
    if (d.listen_fd >= 0) close(d.listen_fd);
    if (d.wake_pipe[0] >= 0) close(d.wake_pipe[0]);
    if (d.wake_pipe[1] >= 0) close(d.wake_pipe[1]);
    g_chatd_wake_wr = -1;
    g_chatd = NULL;
    if (d.voice_started) voice_disable(&d);
    chatd_cleanup(&d);
    return 1;
}
