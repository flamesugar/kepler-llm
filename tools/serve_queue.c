// serve_queue.c — bounded FIFO request queue and idle prewarming.
#include "serve_internal.h"
#include "idle_gate.h"
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

// ---- request queue ---------------------------------------------------------
// One worker owns the single runtime/device, so requests are serialised, but
// the accept loop does not block behind a long generation or a slow client:
// connections wait in a bounded FIFO. A waiter that exceeds
// KLLM_QUEUE_TIMEOUT gets 503 instead of pinning a socket forever, and a full
// queue fails immediately. KLLM_QUEUE_MAX defaults to 8 (hard max 32).
#define SRV_QMAX 32
typedef struct { int fd; double t_enq; } QueuedReq;
static QueuedReq g_q[SRV_QMAX];
static int g_q_head, g_q_count;
static int g_q_max = 8;
static double g_q_timeout = 60.0;
static int g_q_stop;
static int g_q_started;
static pthread_mutex_t g_q_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_q_cv  = PTHREAD_COND_INITIALIZER;
static pthread_t g_q_thread;

static double now_sec(void) {
    return (double)serve_now_ns() / 1e9;
}

// Raw 503 writer usable from both the accept loop and the worker: it does not
// touch the shared g_status that the request logger uses.
static void queue_busy_reply(int fd, const char *reason) {
    char body[128];
    snprintf(body, sizeof body, "{\"error\":\"server busy: %s\"}\n", reason);
    char head[256];
    int n = snprintf(head, sizeof head,
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nRetry-After: 1\r\nConnection: close\r\n\r\n",
        strlen(body));
    if (n <= 0 || swrite(fd, head, (size_t)n) == 0)
        swrite(fd, body, strlen(body));
    // Drain the unread request before close: closing with bytes still queued
    // makes the kernel send RST, and the client can lose our 503 response.
    shutdown(fd, SHUT_WR);
    char tmp[512];
    while (recv(fd, tmp, sizeof tmp, MSG_DONTWAIT) > 0) {}
}

static int queue_push(int fd) {
    pthread_mutex_lock(&g_q_mtx);
    if (g_q_stop || g_q_count >= g_q_max) {
        pthread_mutex_unlock(&g_q_mtx);
        return -1;
    }
    QueuedReq *q = &g_q[(g_q_head + g_q_count) % SRV_QMAX];
    q->fd = fd;
    q->t_enq = now_sec();
    g_q_count++;
    pthread_cond_signal(&g_q_cv);
    pthread_mutex_unlock(&g_q_mtx);
    return 0;
}

static void queue_expire(void) {
    int expired[SRV_QMAX];
    int nexp = 0;
    double now = now_sec();
    pthread_mutex_lock(&g_q_mtx);
    int keep = 0;
    for (int i = 0; i < g_q_count; i++) {
        QueuedReq *q = &g_q[(g_q_head + i) % SRV_QMAX];
        if (g_q_timeout > 0 && now - q->t_enq >= g_q_timeout)
            expired[nexp++] = q->fd;
        else
            g_q[(g_q_head + keep++) % SRV_QMAX] = *q;
    }
    g_q_count = keep;
    pthread_mutex_unlock(&g_q_mtx);
    for (int i = 0; i < nexp; i++) {
        queue_busy_reply(expired[i], "request queue timeout");
        close(expired[i]);
    }
}

// Connections refused because the queue is full may not have sent their
// request bytes yet; writing 503 and closing immediately would race with the
// client's send and turn the reply into RST. Hold them briefly until their
// request is readable (or 1 s passes), drain it, then answer.
#define SRV_REJMAX 32
typedef struct { int fd; double deadline; const char *reason; } RejectReq;
static RejectReq g_rej[SRV_REJMAX];
static int g_nrej;

static void queue_reject_add(int fd, const char *reason) {
    if (g_nrej < SRV_REJMAX) {
        RejectReq *r = &g_rej[g_nrej++];
        r->fd = fd;
        r->deadline = now_sec() + 1.0;
        r->reason = reason;
    } else {
        queue_busy_reply(fd, reason);
        close(fd);
    }
}

static void queue_reject_poll(void) {
    double now = now_sec();
    int keep = 0;
    for (int i = 0; i < g_nrej; i++) {
        RejectReq *r = &g_rej[i];
        struct pollfd pfd = { r->fd, POLLIN, 0 };
        int ready = poll(&pfd, 1, 0) > 0;
        if (ready) {
            char tmp[1024];
            while (recv(r->fd, tmp, sizeof tmp, MSG_DONTWAIT) > 0) {}
        }
        if (ready || now >= r->deadline) {
            queue_busy_reply(r->fd, r->reason);
            close(r->fd);
        } else {
            g_rej[keep++] = *r;
        }
    }
    g_nrej = keep;
}

static void queue_reject_flush(void) {
    for (int i = 0; i < g_nrej; i++) {
        queue_busy_reply(g_rej[i].fd, g_rej[i].reason);
        close(g_rej[i].fd);
    }
    g_nrej = 0;
}

// ---- idle prewarm ---------------------------------------------------------
// Optional residents (voice engines, vision projector) still load lazily on
// the first request that needs them, but KLLM_PREWARM=asr,tts,vision (or
// `all`) lets the single worker load them after the server has been idle for
// KLLM_PREWARM_IDLE_MS (default 5000 ms). Any queued request wakes the worker
// immediately; the gate closes for the whole request, so prewarm never races
// the foreground path or holds the device while a request is being served.
#define PREWARM_ASR    1u
#define PREWARM_TTS    2u
#define PREWARM_VISION 4u
static unsigned g_prewarm_mask;
static unsigned g_prewarm_tried;
static long long g_prewarm_idle_ms = 5000;
static IdlePrewarmGate *g_prewarm_gate;

void prewarm_configure(void) {
    const char *v = getenv("KLLM_PREWARM");
    if (v && *v && strcmp(v, "0") && strcasecmp(v, "off") && strcasecmp(v, "none")) {
        if (!strcmp(v, "1") || !strcasecmp(v, "on") || !strcasecmp(v, "all"))
            g_prewarm_mask = PREWARM_ASR | PREWARM_TTS | PREWARM_VISION;
        else {
            char buf[128];
            snprintf(buf, sizeof buf, "%s", v);
            for (char *p = buf; p && *p; ) {
                char *end = strchr(p, ',');
                if (end) *end = 0;
                while (*p == ' ' || *p == '\t') p++;
                char *e = p + strlen(p);
                while (e > p && (e[-1] == ' ' || e[-1] == '\t')) *--e = 0;
                if (!strcasecmp(p, "asr") || !strcasecmp(p, "voice"))
                    g_prewarm_mask |= PREWARM_ASR;
                else if (!strcasecmp(p, "tts") || !strcasecmp(p, "speech"))
                    g_prewarm_mask |= PREWARM_TTS;
                else if (!strcasecmp(p, "vision") || !strcasecmp(p, "vl"))
                    g_prewarm_mask |= PREWARM_VISION;
                else if (*p)
                    fprintf(stderr, "serve: prewarm: unknown engine '%s' "
                                    "(want asr, tts, vision or all)\n", p);
                if (!end) break;
                p = end + 1;
            }
        }
    }
    const char *q = getenv("KLLM_PREWARM_IDLE_MS");
    if (q && *q) {
        char *end = NULL;
        long long ms = strtoll(q, &end, 10);
        if (end != q && ms >= 0) g_prewarm_idle_ms = ms;
        else fprintf(stderr, "serve: prewarm: invalid KLLM_PREWARM_IDLE_MS='%s'\n", q);
    }
    if (!g_prewarm_mask) return;
    g_prewarm_gate = idle_gate_new(g_prewarm_idle_ms);
    if (!g_prewarm_gate) {
        fprintf(stderr, "serve: prewarm disabled: out of memory\n");
        g_prewarm_mask = 0;
        return;
    }
    fprintf(stderr, "serve: prewarm %s%s%s after %lld ms idle\n",
            g_prewarm_mask & PREWARM_ASR ? "asr " : "",
            g_prewarm_mask & PREWARM_TTS ? "tts " : "",
            g_prewarm_mask & PREWARM_VISION ? "vision" : "",
            g_prewarm_idle_ms);
}

static unsigned prewarm_next(void) {
    if (!g_prewarm_gate || !g_prewarm_mask) return 0;
    unsigned todo = g_prewarm_mask & ~g_prewarm_tried;
    if ((todo & PREWARM_ASR) && !g_asr && !g_asr_tried) return PREWARM_ASR;
    if ((todo & PREWARM_TTS) && !g_tts && !g_tts_tried) return PREWARM_TTS;
    if ((todo & PREWARM_VISION) && g_mmproj[0] && !g_vis) return PREWARM_VISION;
    g_prewarm_tried |= todo;      // already resident or not available
    return 0;
}

static void prewarm_run(unsigned bit) {
    g_prewarm_tried |= bit;
    if (bit == PREWARM_ASR) {
        fprintf(stderr, "serve: prewarm asr (idle)\n");
        (void)serve_asr();
    } else if (bit == PREWARM_TTS) {
        fprintf(stderr, "serve: prewarm tts (idle)\n");
        (void)serve_tts();
    } else if (bit == PREWARM_VISION) {
        fprintf(stderr, "serve: prewarm vision (idle)\n");
        (void)serve_vision_ensure(g_rt);
    }
}

static void queue_wait_ms(long long ms) {
    if (ms < 0) ms = 0;
    if (ms > 3600000) ms = 3600000;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += (time_t)(ms / 1000);
    ts.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    pthread_cond_timedwait(&g_q_cv, &g_q_mtx, &ts);
}

static void *queue_worker(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_q_mtx);
        if (g_q_stop) {
            pthread_mutex_unlock(&g_q_mtx);
            break;                 // main drains queued fds on shutdown
        }
        if (g_q_count == 0) {
            unsigned bit = prewarm_next();
            if (bit) {
                long long rem = idle_gate_remaining_ms(g_prewarm_gate);
                if (rem == 0) {
                    pthread_mutex_unlock(&g_q_mtx);
                    prewarm_run(bit);
                } else if (rem > 0) {
                    queue_wait_ms(rem);
                    pthread_mutex_unlock(&g_q_mtx);
                } else {
                    // Foreground is active on this gate (not expected for the
                    // single worker): park until it ends instead of prewarming.
                    pthread_cond_wait(&g_q_cv, &g_q_mtx);
                    pthread_mutex_unlock(&g_q_mtx);
                }
                continue;
            }
            pthread_cond_wait(&g_q_cv, &g_q_mtx);
            pthread_mutex_unlock(&g_q_mtx);
            continue;
        }
        QueuedReq q = g_q[g_q_head];
        g_q_head = (g_q_head + 1) % SRV_QMAX;
        g_q_count--;
        pthread_mutex_unlock(&g_q_mtx);
        if (g_prewarm_gate) idle_gate_foreground_begin(g_prewarm_gate);
        serve_connection(q.fd);
        if (g_prewarm_gate) idle_gate_foreground_end(g_prewarm_gate);
    }
    return NULL;
}


void serve_queue_configure(void) {
    const char *qm = getenv("KLLM_QUEUE_MAX");
    if (qm && *qm) {
        int v = atoi(qm);
        if (v >= 1 && v <= SRV_QMAX) g_q_max = v;
    }
    const char *qt = getenv("KLLM_QUEUE_TIMEOUT");
    if (qt && *qt) {
        g_q_timeout = atof(qt);
        if (g_q_timeout < 0) g_q_timeout = 0;
    }
    prewarm_configure();
}

int serve_queue_start(void) {
    if (pthread_create(&g_q_thread, NULL, queue_worker, NULL)) {
        if (g_prewarm_gate) { idle_gate_free(g_prewarm_gate); g_prewarm_gate = NULL; }
        return -1;
    }
    g_q_started = 1;
    fprintf(stderr, "serve: queue max=%d timeout=%gs\n",
            g_q_max, g_q_timeout);
    return 0;
}

int serve_queue_poll(void) {
    queue_expire();
    queue_reject_poll();
    return g_nrej ? 50 : 200;
}

void serve_queue_accept(int fd) {
    if (queue_push(fd))
        queue_reject_add(fd, "request queue full");
}

void serve_queue_stop(void) {
    pthread_mutex_lock(&g_q_mtx);
    g_q_stop = 1;
    pthread_cond_broadcast(&g_q_cv);
    pthread_mutex_unlock(&g_q_mtx);
    if (g_q_started) pthread_join(g_q_thread, NULL);
    if (g_prewarm_gate) {
        idle_gate_stop(g_prewarm_gate);
        idle_gate_free(g_prewarm_gate);
        g_prewarm_gate = NULL;
    }
    int pending[SRV_QMAX], npending = 0;
    pthread_mutex_lock(&g_q_mtx);
    while (g_q_count > 0) {
        pending[npending++] = g_q[g_q_head].fd;
        g_q_head = (g_q_head + 1) % SRV_QMAX;
        g_q_count--;
    }
    pthread_mutex_unlock(&g_q_mtx);
    queue_reject_flush();
    for (int i = 0; i < npending; i++) {
        queue_busy_reply(pending[i], "server is stopping");
        close(pending[i]);
    }
}
