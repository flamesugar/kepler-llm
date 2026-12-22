// engine.c — resident HTTP front-end that loads a model on demand.
//
// `kepler serve start` runs this in the background. It owns the public port
// and stays idle until an Ollama-style request arrives; then it picks the
// model out of the JSON body, starts tools/serve for it, and proxies the
// request through. One model is resident at a time (the GPU is 2 GB), the
// previous one is unloaded before the next load, and an idle model is dropped
// after --idle seconds.
//
//   engine [--host H] [--port N] [--ctx N] [--idle SEC] [--config F]
//
// Control-plane endpoints are answered here: /api/version, /api/tags,
// /api/ps and the local management API under /api/kepler/:
//   GET  /api/kepler/status                  engine/model state snapshot
//   POST /api/kepler/load     {"model":...}  load (or switch to) a model
//   POST /api/kepler/unload   [{"model":...}] unload the model, keep engine
//   POST /api/kepler/default  {"model":...}  change the default model
// Every connection runs in its own detached thread, so status and control
// requests stay responsive while a model is loading or generating.
#include "clocksub.h"
#include "kl_util.h"
#include "net_util.h"
#include "config.h"
#include "model_dir.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static KeplerConfig g_kc;
static int g_srv = -1;
static volatile sig_atomic_t g_done;

// g_ctl_mtx serialises model lifecycle (load/unload/idle stop). The status
// snapshot is under g_state_mtx and is never held across a load or a proxy
// request, so /api/kepler/status answers while the GPU is busy.
static pthread_mutex_t g_ctl_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_state_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_models_mtx = PTHREAD_MUTEX_INITIALIZER;

enum { ENG_IDLE = 0, ENG_LOADING, ENG_READY };

// Backend replicas. Each resident model owns `g_want_workers` full `serve`
// children and requests for it go to the least busy replica. The scheduler
// keeps up to `g_max_models` resident models: a new model evicts the oldest
// idle one when the pool is full, requests queue while their model loads, and
// a busy model is never unloaded under an active generation.
#define ENG_MAX_WORKERS 8
#define ENG_MAX_MODELS  4
typedef struct {
    pid_t pid;
    int   port;
    int   active;               // proxied requests currently on this worker
} EngWorker;

typedef struct {
    int       used;
    int       state;            // ENG_LOADING or ENG_READY
    int       ctx;
    EngWorker workers[ENG_MAX_WORKERS];
    int       nworkers;
    int       active;           // proxied requests in flight on this model
    time_t    expire;           // 0 = never unload
    time_t    loaded_at;
    time_t    last_used;
    uint64_t  load_t0;
    long long last_load_ms;
    char      path[1024];
} EngModel;

static EngModel g_res[ENG_MAX_MODELS];
static int   g_want_workers = 1;  // configured replica count per model
static int   g_max_models = 2;    // resident model slots
static int   g_devices[ENG_MAX_WORKERS];
static int   g_ndevices;
static int   g_idle = 300;
static char  g_default_model[512];
static volatile int g_cancel_load;
static pthread_cond_t g_state_cv = PTHREAD_COND_INITIALIZER;

static char g_host[64];
static char g_reg[600];
static char g_runs[600];

static void run_file_of(const char *model_path, char *out, size_t cap) {
    char name[256];
    model_name_of_path(model_path, name, sizeof name);
    snprintf(out, cap, "%s/%s.json", g_runs, name);
}

static void child_registry_write(const char *model) {
    if (!g_runs[0] || !model || !*model) return;
    int child = 0, port = 0, count = 0;
    time_t started = 0;
    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < ENG_MAX_MODELS; i++) {
        if (!g_res[i].used || strcmp(g_res[i].path, model)) continue;
        child = g_res[i].nworkers > 0 ? (int)g_res[i].workers[0].pid : 0;
        port = g_res[i].nworkers > 0 ? g_res[i].workers[0].port : 0;
        count = g_res[i].nworkers;
        started = g_res[i].loaded_at ? g_res[i].loaded_at : time(NULL);
        break;
    }
    pthread_mutex_unlock(&g_state_mtx);
    if (child <= 0) return;
    char path[1200], name[256];
    run_file_of(model, path, sizeof path);
    model_name_of_path(model, name, sizeof name);
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "name=%s\nmodel=%s\nlog=%s/engine.log\npid=%d\nport=%d\nworkers=%d\nstarted=%lld\nowner=engine\n",
            name, model, g_runs, child, port, count, (long long)started);
    fclose(f);
}

static void child_registry_remove(const char *model) {
    if (!g_runs[0] || !model || !*model) return;
    char path[1200];
    run_file_of(model, path, sizeof path);
    unlink(path);
}

static void handle_signal(int s) { (void)s; g_done = 1; }

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ull + (uint64_t)ts.tv_nsec / 1000000ull;
}

// Best-effort sd_notify(3) without linking libsystemd: send one datagram to
// $NOTIFY_SOCKET (filesystem or "@abstract" path). No socket is a no-op.
static int sd_notify_send(const char *state) {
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

// How long a backend `serve` gets to finish its current request/load and free
// the GPU after SIGTERM. SIGKILL is only a last resort for a wedged process;
// an idle backend exits well before this. KLLM_ENGINE_STOP_GRACE_SEC overrides
// it (seconds, clamped to 1..600).
static int backend_stop_grace_ms(void) {
    int sec = 30;
    const char *v = getenv("KLLM_ENGINE_STOP_GRACE_SEC");
    if (v && *v) {
        char *end = NULL;
        long x = strtol(v, &end, 10);
        if (end != v && x >= 1 && x <= 600) sec = (int)x;
    }
    return sec * 1000;
}

// --------------------------------------------------------------- utilities

static void bprintf(char *b, size_t cap, size_t *n, const char *fmt, ...) {
    if (*n >= cap) return;
    va_list ap;
    va_start(ap, fmt);
    int r = vsnprintf(b + *n, cap - *n, fmt, ap);
    va_end(ap);
    if (r > 0) {
        *n += (size_t)r;
        if (*n >= cap) *n = cap - 1;
    }
}

static int send_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        if (!w) return -1;
        p += w; n -= (size_t)w;
    }
    return 0;
}

static int http_reply(int fd, int code, const char *status, const char *body) {
    char head[256];
    int n = snprintf(head, sizeof head,
        "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
        "Connection: close\r\n\r\n", code, status, strlen(body));
    if (send_all(fd, head, (size_t)n)) return -1;
    return send_all(fd, body, strlen(body));
}

static void json_esc(char *dst, size_t cap, const char *src) {
    size_t n = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && n + 7 < cap; p++) {
        if (*p == '"' || *p == '\\') { dst[n++] = '\\'; dst[n++] = (char)*p; }
        else if (*p == '\n') { dst[n++] = '\\'; dst[n++] = 'n'; }
        else if (*p < 0x20) { n += (size_t)snprintf(dst + n, cap - n, "\\u%04x", *p); }
        else dst[n++] = (char)*p;
    }
    dst[n] = 0;
}

// Escaped quoted JSON string, or `null` when s is empty/NULL.
static void jstr(char *dst, size_t cap, const char *s) {
    if (!s || !*s) { snprintf(dst, cap, "null"); return; }
    char e[2200];
    json_esc(e, sizeof e, s);
    snprintf(dst, cap, "\"%s\"", e);
}

static void reply_error_json(int fd, int code, const char *status, const char *msg) {
    char e[1200], b[1400];
    json_esc(e, sizeof e, msg);
    snprintf(b, sizeof b, "{\"error\":\"%s\"}\n", e);
    http_reply(fd, code, status, b);
}

static int wait_readable(int fd, long long deadline) {
    for (;;) {
        long long left = deadline - (long long)now_ms();
        if (left <= 0) return 0;
        struct pollfd p = { fd, POLLIN, 0 };
        int wait = left > 1000 ? 1000 : (int)left;
        int pr = poll(&p, 1, wait);
        if (pr < 0) {
            if (errno == EINTR) {
                if (g_done) return -1;
                continue;
            }
            return -1;
        }
        if (pr == 0) {
            if (g_done) return -1;
            continue;
        }
        if (p.revents & POLLNVAL) return -1;
        if (p.revents & (POLLIN | POLLHUP | POLLERR)) return 1;
    }
}

static int read_header(int fd, char *buf, int cap) {
    int n = 0;
    long long deadline = (long long)now_ms() + 30 * 1000;
    while (n < cap - 1) {
        if (wait_readable(fd, deadline) <= 0) return -1;
        ssize_t r;
        do { r = read(fd, buf + n, 1); } while (r < 0 && errno == EINTR && !g_done);
        if (r <= 0) return -1;
        n++;
        if (n >= 4 && !memcmp(buf + n - 4, "\r\n\r\n", 4)) { buf[n] = 0; return n; }
    }
    buf[cap - 1] = 0;
    return -1;
}

// Returns method (0 GET, 1 POST, -1 other) and copies the request target.
static int parse_req_line(const char *head, int *method, char *target, size_t cap) {
    const char *sp1 = strchr(head, ' ');
    if (!sp1) return -1;
    if (!strncmp(head, "GET ", 4)) *method = 0;
    else if (!strncmp(head, "POST ", 5)) *method = 1;
    else *method = -1;
    const char *t = sp1 + 1, *sp2 = strchr(t, ' ');
    if (!sp2) return -1;
    size_t n = (size_t)(sp2 - t);
    if (n >= cap) n = cap - 1;
    memcpy(target, t, n); target[n] = 0;
    return 0;
}

static const char *header_value(const char *head, const char *name, char *out, size_t cap) {
    size_t nl = strlen(name);
    const char *p = head;
    while (p && *p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol || eol == p) break;
        if (!strncasecmp(p, name, nl) && p[nl] == ':') {
            const char *v = p + nl + 1;
            while (*v == ' ') v++;
            size_t n = (size_t)(eol - v);
            if (n >= cap) n = cap - 1;
            memcpy(out, v, n); out[n] = 0;
            return out;
        }
        p = eol + 2;
    }
    return NULL;
}

static long content_length(const char *head) {
    char v[32];
    if (!header_value(head, "Content-Length", v, sizeof v)) return 0;
    return atol(v);
}

static int read_body(int fd, char **out, size_t *outlen, long len) {
    if (len <= 0) { *out = NULL; *outlen = 0; return 0; }
    if (len > (64 << 20)) return -1;
    char *b = malloc((size_t)len + 1);
    if (!b) return -1;
    size_t got = 0;
    long long deadline = (long long)now_ms() + 120 * 1000;
    while (got < (size_t)len) {
        if (wait_readable(fd, deadline) <= 0) { free(b); return -1; }
        ssize_t r = read(fd, b + got, (size_t)len - got);
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            free(b);
            return -1;
        }
        if (r == 0) { free(b); return -1; }
        got += (size_t)r;
    }
    b[len] = 0;
    *out = b; *outlen = (size_t)len;
    return 0;
}

static int connect_local(int port) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((unsigned short)port);
    if (connect(fd, (struct sockaddr *)&a, sizeof a)) { close(fd); return -1; }
    return fd;
}

// --------------------------------------------------------------- model dir

static ModelEntry g_ent[256];
static int g_nent;

static void scan_models(void) {
    g_nent = model_scan_dir(g_kc.model_dir, g_ent, 256);
}

// A client-supplied path is only accepted if it resolves inside model_dir.
// Without this, "model": "/etc/passwd" made the engine open (and try to parse)
// any readable file on the host.
static int path_under_model_dir(const char *path, char *out, size_t cap) {
    char dir[4096], real[4096];
    if (!g_kc.model_dir[0] || !realpath(g_kc.model_dir, dir)) return -1;
    if (!realpath(path, real)) return -1;
    size_t dl = strlen(dir);
    if (strncmp(real, dir, dl) != 0) return -1;
    if (real[dl] != '/' && real[dl] != 0) return -1;
    if (strlen(real) >= cap) return -1;
    snprintf(out, cap, "%s", real);
    return 0;
}

// Resolve a client-supplied model name to a path. Returns 0 on success.
static int resolve_model(const char *want, char *out, size_t cap) {
    if (want && strchr(want, '/'))
        return path_under_model_dir(want, out, cap);
    char def[512];
    pthread_mutex_lock(&g_state_mtx);
    snprintf(def, sizeof def, "%s", g_default_model);
    pthread_mutex_unlock(&g_state_mtx);

    pthread_mutex_lock(&g_models_mtx);
    scan_models();
    int rc = -1;
    if (want && *want) {
        // Entries come from readdir, but a symlink inside model_dir can still
        // point outside it, so re-check the resolved path.
        for (int i = 0; i < g_nent; i++)
            if (!strcmp(g_ent[i].name, want)) {
                rc = path_under_model_dir(g_ent[i].path, out, cap);
                goto done;
            }
        int hits = 0, first = -1;
        for (int i = 0; i < g_nent; i++)
            if (kl_ci_contains(g_ent[i].name, want)) { hits++; if (first < 0) first = i; }
        if (hits == 1) rc = path_under_model_dir(g_ent[first].path, out, cap);
        goto done;
    }
    if (def[0]) {
        if (access(def, R_OK) == 0) { snprintf(out, cap, "%s", def); rc = 0; goto done; }
        for (int i = 0; i < g_nent; i++)
            if (!strcmp(g_ent[i].name, def)) {
                rc = path_under_model_dir(g_ent[i].path, out, cap);
                goto done;
            }
    }
done:
    pthread_mutex_unlock(&g_models_mtx);
    return rc;
}

// Extract "model": "..." from a JSON body (first occurrence).
static int json_model(const char *body, size_t len, char *out, size_t cap) {
    if (!body) return 0;
    const char *end = body + len;
    for (const char *p = body; p + 7 < end; p++) {
        if (memcmp(p, "\"model\"", 7)) continue;
        const char *q = p + 7;
        while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        if (q >= end || *q != ':') continue;
        q++;
        while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        if (q >= end || *q != '"') continue;
        q++;
        size_t n = 0;
        while (q < end && *q != '"' && n + 1 < cap) {
            if (*q == '\\' && q + 1 < end) q++;
            out[n++] = *q++;
        }
        out[n] = 0;
        return n > 0;
    }
    return 0;
}

// Extract an integer field such as "ctx": 2048 from a JSON body.
static int json_int_field(const char *body, size_t len, const char *key, int *out) {
    if (!body || !key) return 0;
    char pat[64];
    int pl = snprintf(pat, sizeof pat, "\"%s\"", key);
    if (pl <= 0 || pl >= (int)sizeof pat) return 0;
    const char *end = body + len;
    for (const char *p = body; p + pl < end; p++) {
        if (memcmp(p, pat, (size_t)pl)) continue;
        const char *q = p + pl;
        while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        if (q >= end || *q != ':') continue;
        q++;
        while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        if (q >= end || !isdigit((unsigned char)*q)) return 0;
        char *e = NULL;
        long v = strtol(q, &e, 10);
        if (e == q || v <= 0 || v > INT_MAX) return 0;
        *out = (int)v;
        return 1;
    }
    return 0;
}

// Parses "keep_alive": 300 | "5m" | "1h" | -1 (seconds; -1 = keep forever).
static int json_keep_alive(const char *body, size_t len, long *out) {
    if (!body) return 0;
    const char *end = body + len;
    for (const char *p = body; p + 12 < end; p++) {
        if (memcmp(p, "\"keep_alive\"", 12)) continue;
        const char *q = p + 12;
        while (q < end && (*q == ' ' || *q == ':')) q++;
        if (q >= end) return 0;
        int neg = 0;
        if (*q == '-') { neg = 1; q++; }
        if (*q == '"') {
            q++;
            long v = 0;
            while (q < end && isdigit((unsigned char)*q)) v = v * 10 + (*q++ - '0');
            long mul = 1;
            if (q < end) {
                if (*q == 'm') mul = 60;
                else if (*q == 'h') mul = 3600;
                else if (*q == 's') mul = 1;
            }
            *out = neg ? -v : v * mul;
            return 1;
        }
        if (isdigit((unsigned char)*q)) {
            long v = 0;
            while (q < end && isdigit((unsigned char)*q)) v = v * 10 + (*q++ - '0');
            *out = neg ? -v : v;
            return 1;
        }
        return 0;
    }
    return 0;
}

// --------------------------------------------------------------- backend

typedef struct {
    int state;
    int active;
    int child;
    int port;
    int nworkers;
    int worker_pids[ENG_MAX_WORKERS];
    int worker_ports[ENG_MAX_WORKERS];
    int worker_active[ENG_MAX_WORKERS];
    time_t expire;
    time_t loaded_at;
    uint64_t load_t0;
    long long last_load_ms;
    char path[1024];
    char default_model[512];
    int resident;
} EngSnap;

typedef struct {
    char path[1024];
    int state;
    int active;
    time_t expire;
    time_t loaded_at;
    int nworkers;
} ResRow;

// Copy the resident model table for lock-free JSON formatting.
static int res_snapshot(ResRow *out, int max) {
    int n = 0;
    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < ENG_MAX_MODELS && n < max; i++) {
        if (!g_res[i].used) continue;
        snprintf(out[n].path, sizeof out[n].path, "%s", g_res[i].path);
        out[n].state = g_res[i].state;
        out[n].active = g_res[i].active;
        out[n].expire = g_res[i].expire;
        out[n].loaded_at = g_res[i].loaded_at;
        out[n].nworkers = g_res[i].nworkers;
        n++;
    }
    pthread_mutex_unlock(&g_state_mtx);
    return n;
}

static EngModel *res_find_locked(const char *path) {
    for (int i = 0; i < ENG_MAX_MODELS; i++)
        if (g_res[i].used && !strcmp(g_res[i].path, path)) return &g_res[i];
    return NULL;
}

static EngModel *res_free_locked(void) {
    for (int i = 0; i < ENG_MAX_MODELS; i++)
        if (!g_res[i].used) return &g_res[i];
    return NULL;
}

static void snap_get(EngSnap *s) {
    memset(s, 0, sizeof *s);
    pthread_mutex_lock(&g_state_mtx);
    int best = -1;
    for (int i = 0; i < ENG_MAX_MODELS; i++) {
        if (!g_res[i].used) continue;
        s->resident++;
        s->active += g_res[i].active;
        if (best < 0 || g_res[i].last_used >= g_res[best].last_used) best = i;
    }
    if (best >= 0) {
        EngModel *m = &g_res[best];
        s->state = m->state;
        s->child = m->nworkers > 0 ? (int)m->workers[0].pid : 0;
        s->port = m->nworkers > 0 ? m->workers[0].port : 0;
        s->nworkers = m->nworkers;
        for (int i = 0; i < m->nworkers && i < ENG_MAX_WORKERS; i++) {
            s->worker_pids[i] = (int)m->workers[i].pid;
            s->worker_ports[i] = m->workers[i].port;
            s->worker_active[i] = m->workers[i].active;
        }
        s->expire = m->expire;
        s->loaded_at = m->loaded_at;
        s->load_t0 = m->load_t0;
        s->last_load_ms = m->last_load_ms;
        snprintf(s->path, sizeof s->path, "%s", m->path);
    }
    snprintf(s->default_model, sizeof s->default_model, "%s", g_default_model);
    pthread_mutex_unlock(&g_state_mtx);
}

// Send SIGTERM to every backend at once, wait up to the shared grace period,
// then force only the stubborn ones with SIGKILL (logged). Caller holds
// g_ctl_mtx. Already-reaped children are treated as stopped.
static void stop_pids(pid_t *pids, int n) {
    if (n <= 0) return;
    int reaped[ENG_MAX_WORKERS] = {0};
    int left = 0;
    for (int i = 0; i < n; i++) {
        if (pids[i] > 0) { kill(pids[i], SIGTERM); left++; }
        else reaped[i] = 1;
    }
    uint64_t t0 = now_ms();
    int grace_ms = backend_stop_grace_ms();
    while (left > 0 && now_ms() - t0 < (uint64_t)grace_ms) {
        for (int i = 0; i < n; i++) {
            if (reaped[i]) continue;
            int st;
            pid_t r = waitpid(pids[i], &st, WNOHANG);
            if (r == pids[i] || (r < 0 && errno == ECHILD)) {
                reaped[i] = 1;
                left--;
            }
        }
        if (left > 0) usleep(100 * 1000);
    }
    for (int i = 0; i < n; i++) {
        if (reaped[i]) continue;
        fprintf(stderr, "engine: backend pid %d did not stop in %d ms; forcing\n",
                (int)pids[i], grace_ms);
        kill(pids[i], SIGKILL);
        waitpid(pids[i], NULL, 0);
    }
}

static void stop_workers(const EngWorker *w, int n) {
    pid_t pids[ENG_MAX_WORKERS];
    int np = 0;
    for (int i = 0; i < n && i < ENG_MAX_WORKERS; i++)
        if (w[i].pid > 0) pids[np++] = w[i].pid;
    stop_pids(pids, np);
}

// Remove one resident slot (caller holds g_ctl_mtx) and stop its workers.
static int res_unload_locked(EngModel *m) {
    EngWorker w[ENG_MAX_WORKERS];
    int n = 0;
    char path[1024] = "";
    pthread_mutex_lock(&g_state_mtx);
    n = m->nworkers;
    for (int i = 0; i < n && i < ENG_MAX_WORKERS; i++) w[i] = m->workers[i];
    snprintf(path, sizeof path, "%s", m->path);
    memset(m, 0, sizeof *m);
    pthread_cond_broadcast(&g_state_cv);
    pthread_mutex_unlock(&g_state_mtx);
    child_registry_remove(path);
    stop_workers(w, n);
    return 0;
}

// Evict the oldest idle ready model. Caller holds g_ctl_mtx.
static int evict_oldest_idle(void) {
    int best = -1;
    time_t oldest = 0;
    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < ENG_MAX_MODELS; i++) {
        if (!g_res[i].used || g_res[i].state != ENG_READY || g_res[i].active > 0)
            continue;
        if (best < 0 || g_res[i].last_used < oldest) {
            best = i;
            oldest = g_res[i].last_used;
        }
    }
    char path[1024] = "";
    if (best >= 0) snprintf(path, sizeof path, "%s", g_res[best].path);
    pthread_mutex_unlock(&g_state_mtx);
    if (best < 0) return 0;
    fprintf(stderr, "engine: evicting idle model %s\n", path);
    pthread_mutex_lock(&g_state_mtx);
    EngModel *m = &g_res[best];
    if (!m->used || m->state != ENG_READY || m->active > 0) {
        pthread_mutex_unlock(&g_state_mtx);
        return 0;
    }
    EngWorker w[ENG_MAX_WORKERS];
    int n = m->nworkers;
    for (int i = 0; i < n && i < ENG_MAX_WORKERS; i++) w[i] = m->workers[i];
    memset(m, 0, sizeof *m);
    pthread_cond_broadcast(&g_state_cv);
    pthread_mutex_unlock(&g_state_mtx);
    child_registry_remove(path);
    stop_workers(w, n);
    return 1;
}

static int child_ready(int port) {
    int fd = connect_local(port);
    if (fd < 0) return 0;
    close(fd);
    return 1;
}

static char g_self_dir[1024];

// Pick a free port near the engine port that is not already assigned to an
// earlier replica in this batch or to another resident model.
static int pick_worker_port(const int *used, int nused) {
    int start = g_kc.port + 1;
    for (int p = start; p < start + 400; p++) {
        int clash = 0;
        for (int j = 0; j < nused; j++) if (used[j] == p) { clash = 1; break; }
        if (!clash) {
            pthread_mutex_lock(&g_state_mtx);
            for (int i = 0; i < ENG_MAX_MODELS && !clash; i++) {
                if (!g_res[i].used) continue;
                for (int k = 0; k < g_res[i].nworkers; k++)
                    if (g_res[i].workers[k].port == p) { clash = 1; break; }
            }
            pthread_mutex_unlock(&g_state_mtx);
        }
        if (!clash && ku_port_free(p)) return p;
    }
    return -1;
}

// Start g_want_workers tools/serve replicas for `path` in the reserved slot
// `m`; returns 0 when every worker answers, -1 otherwise (started children
// are stopped and the slot is released). Caller holds g_ctl_mtx.
static int backend_start(EngModel *m, const char *path, int ctx) {
    int want = g_want_workers;
    if (want < 1) want = 1;
    if (want > ENG_MAX_WORKERS) want = ENG_MAX_WORKERS;

    char bin[1200], ctx_s[16];
    snprintf(bin, sizeof bin, "%s/serve", g_self_dir);
    snprintf(ctx_s, sizeof ctx_s, "%d", ctx);

    pid_t pids[ENG_MAX_WORKERS];
    int ports[ENG_MAX_WORKERS];
    int np = 0;
    uint64_t t0 = now_ms();
    for (int i = 0; i < want; i++) {
        int port = pick_worker_port(ports, np);
        if (port < 0) {
            fprintf(stderr, "engine: no free backend port near %d\n", g_kc.port);
            goto fail;
        }
        char port_s[16];
        snprintf(port_s, sizeof port_s, "%d", port);
        pid_t pid = fork();
        if (pid < 0) {
            fprintf(stderr, "engine: fork backend %d failed: %s\n", i, strerror(errno));
            goto fail;
        }
        if (pid == 0) {
            // The engine serves each client in its own thread, so another
            // thread may hold an accepted socket (e.g. the /api/kepler/load
            // request). Do not leak any of those fds into the backend:
            // otherwise the client waits for EOF until the model is unloaded.
            long maxfd = sysconf(_SC_OPEN_MAX);
            if (maxfd < 0 || maxfd > 4096) maxfd = 4096;
            for (int fd = 3; fd < maxfd; fd++) close(fd);
            if (kc_backend_cpu(&g_kc)) setenv("KLLM_CPU", "1", 1);
            if (g_ndevices > 0) {
                char dev[16];
                snprintf(dev, sizeof dev, "%d", g_devices[i % g_ndevices]);
                unsetenv("KLLM_DEVICES");
                setenv("KLLM_DEVICE", dev, 1);
            }
            char *args[] = { bin, "--model", (char *)path, "--port", port_s,
                             "--ctx", ctx_s, NULL };
            execv(bin, args);
            _exit(127);
        }
        pids[np] = pid;
        ports[np] = port;
        np++;
    }

    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < np; i++) {
        m->workers[i].pid = pids[i];
        m->workers[i].port = ports[i];
        m->workers[i].active = 0;
    }
    m->nworkers = np;
    m->state = ENG_LOADING;
    m->load_t0 = now_ms();
    m->loaded_at = 0;
    m->expire = 0;
    pthread_cond_broadcast(&g_state_cv);
    pthread_mutex_unlock(&g_state_mtx);

    fprintf(stderr, "engine: loading %s (%d ctx) with %d worker(s), first :%d (pid %d)\n",
            path, ctx, np, ports[0], (int)pids[0]);
    int ready[ENG_MAX_WORKERS] = {0};
    int nready = 0;
    int cancelled = 0;
    int failed = 0;
    while (now_ms() - t0 < 180000) {
        if (__atomic_load_n(&g_cancel_load, __ATOMIC_RELAXED) || g_done) { cancelled = 1; break; }
        for (int i = 0; i < np; i++) {
            if (ready[i]) continue;
            int st;
            pid_t w = waitpid(pids[i], &st, WNOHANG);
            if (w == pids[i]) {
                fprintf(stderr, "engine: serve worker %d for %s exited during load (pid %d)\n",
                        i, path, (int)pids[i]);
                failed = 1;
                break;
            }
            if (child_ready(ports[i])) { ready[i] = 1; nready++; }
        }
        if (failed) break;
        if (nready == np) {
            long long ms = (long long)(now_ms() - t0);
            pthread_mutex_lock(&g_state_mtx);
            m->state = ENG_READY;
            m->loaded_at = time(NULL);
            m->last_used = m->loaded_at;
            m->last_load_ms = ms;
            m->expire = g_idle > 0 ? time(NULL) + g_idle : 0;
            pthread_cond_broadcast(&g_state_cv);
            pthread_mutex_unlock(&g_state_mtx);
            fprintf(stderr, "engine: loaded %s with %d worker(s) (first :%d, pid %d, %.1fs)\n",
                    path, np, ports[0], (int)pids[0], (double)ms / 1000.0);
            child_registry_write(path);
            return 0;
        }
        usleep(100 * 1000);
    }
    if (cancelled) fprintf(stderr, "engine: load cancelled for %s\n", path);
    stop_pids(pids, np);
    pthread_mutex_lock(&g_state_mtx);
    memset(m, 0, sizeof *m);
    pthread_cond_broadcast(&g_state_cv);
    pthread_mutex_unlock(&g_state_mtx);
    return -1;

fail:
    stop_pids(pids, np);
    pthread_mutex_lock(&g_state_mtx);
    memset(m, 0, sizeof *m);
    pthread_cond_broadcast(&g_state_cv);
    pthread_mutex_unlock(&g_state_mtx);
    return -1;
}

// Load `path` if it is not resident yet. Other resident models are kept when
// there is a free slot and they are evicted oldest-idle-first only when the
// pool is full or when the new model does not fit alongside them (VRAM/RAM
// budget is enforced by the backend, so a failed load triggers one eviction
// retry if an idle model is available). Caller holds g_ctl_mtx.
static int load_model_locked(const char *path, int ctx, char *err, size_t errcap) {
    pthread_mutex_lock(&g_state_mtx);
    EngModel *exist = res_find_locked(path);
    if (exist && exist->state == ENG_READY) {
        if (g_idle > 0) exist->expire = time(NULL) + g_idle;
        exist->last_used = time(NULL);
        pthread_mutex_unlock(&g_state_mtx);
        return 0;
    }
    if (exist && exist->state == ENG_LOADING) {
        pthread_mutex_unlock(&g_state_mtx);
        snprintf(err, errcap, "model is already loading");
        return -1;
    }
    pthread_mutex_unlock(&g_state_mtx);

    int retried = 0;
    for (;;) {
        if (__atomic_load_n(&g_cancel_load, __ATOMIC_RELAXED) || g_done) {
            snprintf(err, errcap, "load cancelled");
            return -1;
        }
        int count = 0, has_idle = 0;
        pthread_mutex_lock(&g_state_mtx);
        for (int i = 0; i < ENG_MAX_MODELS; i++) {
            if (!g_res[i].used) continue;
            count++;
            if (g_res[i].state == ENG_READY && g_res[i].active == 0)
                has_idle = 1;
        }
        pthread_mutex_unlock(&g_state_mtx);
        if (count >= g_max_models) {
            if (!evict_oldest_idle()) {
                snprintf(err, errcap,
                         "model pool is full (%d resident, all busy)", count);
                return -1;
            }
        }
        pthread_mutex_lock(&g_state_mtx);
        EngModel *m = res_free_locked();
        if (!m) {
            pthread_mutex_unlock(&g_state_mtx);
            snprintf(err, errcap, "model pool is full");
            return -1;
        }
        memset(m, 0, sizeof *m);
        m->used = 1;
        m->state = ENG_LOADING;
        m->ctx = ctx;
        m->last_used = time(NULL);
        m->load_t0 = now_ms();
        snprintf(m->path, sizeof m->path, "%s", path);
        pthread_cond_broadcast(&g_state_cv);
        pthread_mutex_unlock(&g_state_mtx);

        if (backend_start(m, path, ctx) == 0)
            return 0;
        if (__atomic_load_n(&g_cancel_load, __ATOMIC_RELAXED) || g_done) {
            snprintf(err, errcap, "load cancelled");
            return -1;
        }
        if (!retried && has_idle && evict_oldest_idle()) {
            retried = 1;
            continue;
        }
        snprintf(err, errcap, "failed to load %s", path);
        return -1;
    }
}

// Reserve a ready worker for one request on `path`; waits while the model is
// being loaded by another connection instead of failing immediately.
static int model_acquire(const char *path, int *out_port, char *err, size_t errcap) {
    for (;;) {
        pthread_mutex_lock(&g_state_mtx);
        EngModel *m = res_find_locked(path);
        if (m && m->state == ENG_READY && m->nworkers > 0) {
            int best = -1;
            for (int i = 0; i < m->nworkers; i++)
                if (best < 0 || m->workers[i].active < m->workers[best].active)
                    best = i;
            if (best >= 0) {
                m->workers[best].active++;
                m->active++;
                m->last_used = time(NULL);
                *out_port = m->workers[best].port;
                pthread_mutex_unlock(&g_state_mtx);
                return 0;
            }
        }
        if (m && m->state == ENG_LOADING) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 500 * 1000 * 1000;
            if (ts.tv_nsec >= 1000000000L) {
                ts.tv_sec++;
                ts.tv_nsec -= 1000000000L;
            }
            pthread_cond_timedwait(&g_state_cv, &g_state_mtx, &ts);
            pthread_mutex_unlock(&g_state_mtx);
            if (g_done) {
                snprintf(err, errcap, "engine stopping");
                return -1;
            }
            continue;
        }
        pthread_mutex_unlock(&g_state_mtx);

        pthread_mutex_lock(&g_ctl_mtx);
        pthread_mutex_lock(&g_state_mtx);
        m = res_find_locked(path);
        int ready = m && m->state == ENG_READY;
        int loading = m && m->state == ENG_LOADING;
        int ctx = m ? m->ctx : 0;
        pthread_mutex_unlock(&g_state_mtx);
        if (ready || loading) {
            pthread_mutex_unlock(&g_ctl_mtx);
            continue;
        }
        if (ctx <= 1) ctx = g_kc.ctx;
        int rc = load_model_locked(path, ctx, err, errcap);
        pthread_mutex_unlock(&g_ctl_mtx);
        if (rc) return -1;
    }
}

// Release the replica identified by `port` after its proxied request ends.
static void backend_release(int port, const char *resolved) {
    pthread_mutex_lock(&g_state_mtx);
    EngModel *m = res_find_locked(resolved);
    if (m) {
        for (int i = 0; i < m->nworkers; i++) {
            if (m->workers[i].port == port) {
                if (m->workers[i].active > 0) m->workers[i].active--;
                break;
            }
        }
        if (m->active > 0) m->active--;
        m->last_used = time(NULL);
        if (g_idle > 0 && m->state == ENG_READY && m->active == 0)
            m->expire = time(NULL) + g_idle;
        pthread_cond_broadcast(&g_state_cv);
    }
    pthread_mutex_unlock(&g_state_mtx);
}

static void set_expire_for(const char *path, int have_ka, long ka) {
    pthread_mutex_lock(&g_state_mtx);
    EngModel *m = res_find_locked(path);
    if (m && m->state == ENG_READY) {
        if (have_ka) {
            if (ka < 0) m->expire = 0;
            else if (ka == 0) m->expire = time(NULL);
            else m->expire = time(NULL) + ka;
        } else if (g_idle > 0) {
            m->expire = time(NULL) + g_idle;
        }
        pthread_cond_broadcast(&g_state_cv);
    }
    pthread_mutex_unlock(&g_state_mtx);
}

// --------------------------------------------------------------- proxying

static int proxy(int cfd, int method, const char *target, const char *body,
                 size_t blen, int bport) {
    int bfd = connect_local(bport);
    if (bfd < 0) return http_reply(cfd, 502, "Bad Gateway", "{\"error\":\"backend down\"}\n");
    char head[4096];
    int n = snprintf(head, sizeof head,
        "%s %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n",
        method ? "POST" : "GET", target, blen);
    if (send_all(bfd, head, (size_t)n) || (blen && send_all(bfd, body, blen))) {
        close(bfd);
        return http_reply(cfd, 502, "Bad Gateway", "{\"error\":\"backend write failed\"}\n");
    }

    int rc = 0;
    char buf[16384];
    for (;;) {
        struct pollfd p[2] = { { bfd, POLLIN, 0 }, { cfd, POLLIN, 0 } };
        int pr = poll(p, 2, 500);
        if (pr < 0) { if (errno == EINTR) { if (g_done) { rc = -1; break; } continue; } rc = -1; break; }
        if (g_done) { rc = -1; break; }
        if (p[0].revents & (POLLIN | POLLHUP | POLLERR)) {
            ssize_t r = read(bfd, buf, sizeof buf);
            if (r < 0) { if (errno == EINTR) continue; rc = -1; break; }
            if (!r) break;
            if (send_all(cfd, buf, (size_t)r)) { rc = -1; break; }
        }
        if (p[1].revents & (POLLHUP | POLLERR)) { /* client gone */ rc = -1; break; }
    }
    close(bfd);
    return rc;
}

// --------------------------------------------------------------- control API

static void tags_json(int fd) {
    pthread_mutex_lock(&g_models_mtx);
    scan_models();
    size_t cap = 256 + (size_t)g_nent * 512, n = 0;
    char *b = malloc(cap);
    if (!b) {
        pthread_mutex_unlock(&g_models_mtx);
        http_reply(fd, 500, "Error", "{\"error\":\"oom\"}\n");
        return;
    }
    bprintf(b, cap, &n, "{\"models\":[");
    for (int i = 0; i < g_nent; i++) {
        char nm[600];
        json_esc(nm, sizeof nm, g_ent[i].name);
        bprintf(b, cap, &n, "%s{\"name\":\"%s\",\"model\":\"%s\",\"size\":%llu}",
                i ? "," : "", nm, nm, g_ent[i].size);
    }
    bprintf(b, cap, &n, "]}\n");
    pthread_mutex_unlock(&g_models_mtx);
    http_reply(fd, 200, "OK", b);
    free(b);
}

static void ps_json(int fd) {
    ResRow rows[ENG_MAX_MODELS];
    int nr = res_snapshot(rows, ENG_MAX_MODELS);
    size_t cap = 512 + (size_t)ENG_MAX_MODELS * 1600, n = 0;
    char *b = malloc(cap);
    if (!b) { http_reply(fd, 500, "Error", "{\"error\":\"oom\"}\n"); return; }
    bprintf(b, cap, &n, "{\"models\":[");
    for (int i = 0; i < nr; i++) {
        char name[300] = "";
        model_name_of_path(rows[i].path, name, sizeof name);
        char nm[700], pj[2200], exp[64] = "never";
        json_esc(nm, sizeof nm, name);
        json_esc(pj, sizeof pj, rows[i].path);
        if (rows[i].state == ENG_READY && rows[i].expire > 0) {
            struct tm tmv;
            gmtime_r(&rows[i].expire, &tmv);
            strftime(exp, sizeof exp, "%Y-%m-%dT%H:%M:%SZ", &tmv);
        }
        const char *st = rows[i].state == ENG_LOADING ? "loading" : "ready";
        bprintf(b, cap, &n,
                "%s{\"name\":\"%s\",\"model\":\"%s\",\"path\":\"%s\","
                "\"size_vram\":0,\"active_requests\":%d,\"workers\":%d,"
                "\"expires_at\":\"%s\",\"state\":\"%s\"}",
                i ? "," : "", nm, nm, pj, rows[i].active, rows[i].nworkers,
                rows[i].state == ENG_READY ? exp : "loading", st);
    }
    bprintf(b, cap, &n, "]}\n");
    http_reply(fd, 200, "OK", b);
    free(b);
}

static void status_json(int fd) {
    EngSnap s;
    snap_get(&s);
    const char *st = s.state == ENG_LOADING ? "loading" :
                     s.state == ENG_READY ? "ready" : "idle";
    char name[300] = "";
    if (s.path[0]) model_name_of_path(s.path, name, sizeof name);
    char dname[300] = "";
    if (s.default_model[0]) model_name_of_path(s.default_model, dname, sizeof dname);

    char mj[2300], pj[2300], dj[1200], dnj[700], hj[300], mdj[1200];
    jstr(mj, sizeof mj, name);
    jstr(pj, sizeof pj, s.path);
    jstr(dj, sizeof dj, s.default_model);
    jstr(dnj, sizeof dnj, dname);
    jstr(hj, sizeof hj, g_host);
    jstr(mdj, sizeof mdj, g_kc.model_dir);

    size_t cap = 32768, n = 0;
    char *b = malloc(cap);
    if (!b) { http_reply(fd, 500, "Error", "{\"error\":\"oom\"}\n"); return; }
    long long elapsed = 0;
    if (s.state == ENG_LOADING && s.load_t0) elapsed = (long long)(now_ms() - s.load_t0);
    char exp[32] = "null", loaded[32] = "null";
    if (s.state == ENG_READY && s.expire > 0) snprintf(exp, sizeof exp, "%lld", (long long)s.expire);
    if (s.state == ENG_READY && s.loaded_at > 0) snprintf(loaded, sizeof loaded, "%lld", (long long)s.loaded_at);
    char wpids[512] = "", wports[512] = "", wact[512] = "";
    for (int i = 0; i < s.nworkers && i < ENG_MAX_WORKERS; i++) {
        char one[64];
        snprintf(one, sizeof one, "%s%d", i ? "," : "", s.worker_pids[i]);
        strncat(wpids, one, sizeof wpids - strlen(wpids) - 1);
        snprintf(one, sizeof one, "%s%d", i ? "," : "", s.worker_ports[i]);
        strncat(wports, one, sizeof wports - strlen(wports) - 1);
        snprintf(one, sizeof one, "%s%d", i ? "," : "", s.worker_active[i]);
        strncat(wact, one, sizeof wact - strlen(wact) - 1);
    }
    bprintf(b, cap, &n,
        "{\"engine\":\"running\",\"pid\":%d,\"port\":%d,\"host\":%s,"
        "\"state\":\"%s\",\"model\":%s,\"model_path\":%s,"
        "\"model_dir\":%s,\"default_model\":%s,\"default_name\":%s,"
        "\"ctx\":%d,\"idle_sec\":%d,\"expires_at\":%s,\"loaded_at\":%s,"
        "\"load_elapsed_ms\":%lld,\"last_load_ms\":%lld,\"active_requests\":%d,"
        "\"backend_pid\":%d,\"backend_port\":%d,"
        "\"workers\":%d,\"pool_workers\":%d,"
        "\"worker_pids\":[%s],\"worker_ports\":[%s],\"worker_active\":[%s],"
        "\"resident_models\":%d,\"max_models\":%d,\"models\":[",
        (int)getpid(), g_kc.port, hj, st, mj, pj, mdj, dj, dnj,
        g_kc.ctx, g_idle, exp, loaded, elapsed, s.last_load_ms, s.active,
        s.child, s.port, s.nworkers, g_want_workers, wpids, wports, wact,
        s.resident, g_max_models);
    ResRow rows[ENG_MAX_MODELS];
    int nr = res_snapshot(rows, ENG_MAX_MODELS);
    for (int i = 0; i < nr; i++) {
        char rname[300] = "", rnj[700], rpj[2200], rexp[32] = "null", rload[32] = "null";
        model_name_of_path(rows[i].path, rname, sizeof rname);
        jstr(rnj, sizeof rnj, rname);
        jstr(rpj, sizeof rpj, rows[i].path);
        if (rows[i].state == ENG_READY && rows[i].expire > 0)
            snprintf(rexp, sizeof rexp, "%lld", (long long)rows[i].expire);
        if (rows[i].state == ENG_READY && rows[i].loaded_at > 0)
            snprintf(rload, sizeof rload, "%lld", (long long)rows[i].loaded_at);
        bprintf(b, cap, &n,
                "%s{\"name\":%s,\"path\":%s,\"state\":\"%s\",\"active_requests\":%d,"
                "\"workers\":%d,\"expires_at\":%s,\"loaded_at\":%s}",
                i ? "," : "", rnj, rpj,
                rows[i].state == ENG_LOADING ? "loading" : "ready",
                rows[i].active, rows[i].nworkers, rexp, rload);
    }
    bprintf(b, cap, &n, "]}\n");
    http_reply(fd, 200, "OK", b);
    free(b);
}

// POST /api/kepler/load — load a model now (switching from the current one).
static void handle_kepler_load(int c, const char *body, size_t blen) {
    char want[512] = "", resolved[1024] = "";
    if (!json_model(body, blen, want, sizeof want)) {
        reply_error_json(c, 400, "Bad Request", "model is required");
        return;
    }
    if (resolve_model(want, resolved, sizeof resolved)) {
        char msg[700];
        snprintf(msg, sizeof msg, "model '%s' not found in %s", want, g_kc.model_dir);
        reply_error_json(c, 404, "Not Found", msg);
        return;
    }
    int want_ctx = 0;
    json_int_field(body, blen, "ctx", &want_ctx);
    // A new explicit load cancels an older load still in progress.
    __atomic_store_n(&g_cancel_load, 1, __ATOMIC_RELAXED);
    pthread_mutex_lock(&g_ctl_mtx);
    __atomic_store_n(&g_cancel_load, 0, __ATOMIC_RELAXED);
    int ctx = want_ctx > 1 ? want_ctx : g_kc.ctx;
    if (want_ctx > 1) g_kc.ctx = want_ctx;
    char err[1024] = "";
    if (load_model_locked(resolved, ctx, err, sizeof err)) {
        pthread_mutex_unlock(&g_ctl_mtx);
        reply_error_json(c, 500, "Error", err);
        return;
    }
    long long lms = 0;
    pthread_mutex_lock(&g_state_mtx);
    EngModel *m = res_find_locked(resolved);
    if (m) lms = m->last_load_ms;
    pthread_mutex_unlock(&g_state_mtx);
    pthread_mutex_unlock(&g_ctl_mtx);
    char name[300];
    model_name_of_path(resolved, name, sizeof name);
    char nj[700], pj[2200], b[4096];
    json_esc(nj, sizeof nj, name);
    json_esc(pj, sizeof pj, resolved);
    snprintf(b, sizeof b,
             "{\"status\":\"loaded\",\"model\":\"%s\",\"name\":\"%s\",\"path\":\"%s\",\"load_ms\":%lld}\n",
             nj, nj, pj, lms);
    http_reply(c, 200, "OK", b);
}

// POST /api/kepler/unload — drop one resident model (or all when no model is
// named) but keep the engine up.
static void handle_kepler_unload(int c, const char *body, size_t blen) {
    char want[512] = "", resolved[1024] = "";
    if (json_model(body, blen, want, sizeof want) &&
        resolve_model(want, resolved, sizeof resolved)) {
        char msg[700];
        snprintf(msg, sizeof msg, "model '%s' not found in %s", want, g_kc.model_dir);
        reply_error_json(c, 404, "Not Found", msg);
        return;
    }
    // Cancel an in-progress load instead of waiting for it to finish first.
    __atomic_store_n(&g_cancel_load, 1, __ATOMIC_RELAXED);
    pthread_mutex_lock(&g_ctl_mtx);
    __atomic_store_n(&g_cancel_load, 0, __ATOMIC_RELAXED);
    int resident = 0, found = 0;
    char first_path[1024] = "";
    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < ENG_MAX_MODELS; i++) {
        if (!g_res[i].used) continue;
        if (!resident) snprintf(first_path, sizeof first_path, "%s", g_res[i].path);
        resident++;
        if (want[0] && !strcmp(g_res[i].path, resolved)) found = 1;
    }
    pthread_mutex_unlock(&g_state_mtx);
    if (!resident) {
        pthread_mutex_unlock(&g_ctl_mtx);
        http_reply(c, 200, "OK", "{\"status\":\"not_loaded\",\"model\":null}\n");
        return;
    }
    if (want[0] && !found) {
        char loaded[300], e1[700], e2[600], b[1500];
        model_name_of_path(first_path, loaded, sizeof loaded);
        json_esc(e1, sizeof e1, want);
        json_esc(e2, sizeof e2, loaded);
        snprintf(b, sizeof b, "{\"error\":\"model '%s' is not loaded (loaded: '%s')\"}\n",
                 e1, e2);
        pthread_mutex_unlock(&g_ctl_mtx);
        http_reply(c, 409, "Conflict", b);
        return;
    }
    char name[300] = "", path[1024] = "";
    for (;;) {
        EngModel *m = NULL;
        pthread_mutex_lock(&g_state_mtx);
        for (int i = 0; i < ENG_MAX_MODELS; i++) {
            if (!g_res[i].used) continue;
            if (want[0] && strcmp(g_res[i].path, resolved)) continue;
            m = &g_res[i];
            break;
        }
        if (m) {
            snprintf(path, sizeof path, "%s", m->path);
            model_name_of_path(m->path, name, sizeof name);
            fprintf(stderr, "engine: unloading %s on request\n", m->path);
        }
        pthread_mutex_unlock(&g_state_mtx);
        if (!m) break;
        res_unload_locked(m);
        if (want[0]) break;
    }
    pthread_mutex_unlock(&g_ctl_mtx);
    char nj[700], pj[2200], b[4096];
    json_esc(nj, sizeof nj, name);
    json_esc(pj, sizeof pj, path);
    snprintf(b, sizeof b, "{\"status\":\"unloaded\",\"model\":\"%s\",\"name\":\"%s\",\"path\":\"%s\"}\n",
             nj, nj, pj);
    http_reply(c, 200, "OK", b);
}

// POST /api/kepler/default — switch what an empty model field resolves to.
static void handle_kepler_default(int c, const char *body, size_t blen) {
    char want[512] = "", resolved[1024] = "";
    if (!json_model(body, blen, want, sizeof want)) {
        reply_error_json(c, 400, "Bad Request", "model is required");
        return;
    }
    if (resolve_model(want, resolved, sizeof resolved)) {
        char msg[700];
        snprintf(msg, sizeof msg, "model '%s' not found in %s", want, g_kc.model_dir);
        reply_error_json(c, 404, "Not Found", msg);
        return;
    }
    pthread_mutex_lock(&g_state_mtx);
    snprintf(g_default_model, sizeof g_default_model, "%s", resolved);
    pthread_mutex_unlock(&g_state_mtx);
    char name[300], nj[700], pj[2200], b[4096];
    model_name_of_path(resolved, name, sizeof name);
    json_esc(nj, sizeof nj, name);
    json_esc(pj, sizeof pj, resolved);
    snprintf(b, sizeof b, "{\"status\":\"ok\",\"default\":\"%s\",\"name\":\"%s\"}\n", pj, nj);
    http_reply(c, 200, "OK", b);
}

// --------------------------------------------------------------- registry

static void write_registry(void) {
    if (!g_reg[0]) return;
    FILE *f = fopen(g_reg, "w");
    if (!f) return;
    fprintf(f, "pid=%d\nhost=%s\nport=%d\nstarted=%lld\n", (int)getpid(), g_host, g_kc.port,
            (long long)time(NULL));
    fclose(f);
}

// --------------------------------------------------------------- compat API

static void props_json(int fd) {
    EngSnap s;
    snap_get(&s);
    const char *path = NULL;
    if (s.state == ENG_READY && s.path[0]) path = s.path;
    else if (s.default_model[0]) path = s.default_model;
    else path = g_kc.model;
    char name[300] = "";
    if (path && *path) model_name_of_path(path, name, sizeof name);
    int ctx = g_kc.ctx > 0 ? g_kc.ctx : 8192;
    char pj[2300], nj[700], mdj[1200], b[4096];
    jstr(pj, sizeof pj, path ? path : "");
    jstr(nj, sizeof nj, name);
    jstr(mdj, sizeof mdj, g_kc.model_dir);
    snprintf(b, sizeof b,
             "{\"n_ctx\":%d,\"model_path\":%s,\"model_alias\":%s,"
             "\"model_dir\":%s,"
             "\"default_generation_settings\":{\"n_ctx\":%d},\"total_slots\":1}\n",
             ctx, pj, nj, mdj, ctx);
    http_reply(fd, 200, "OK", b);
}

// Stop every resident model's workers. Caller holds g_ctl_mtx or is exiting.
static void backend_stop_all(void) {
    for (;;) {
        EngModel *m = NULL;
        pthread_mutex_lock(&g_state_mtx);
        for (int i = 0; i < ENG_MAX_MODELS; i++)
            if (g_res[i].used) { m = &g_res[i]; break; }
        pthread_mutex_unlock(&g_state_mtx);
        if (!m) break;
        res_unload_locked(m);
    }
}

// Resolve and load the model for one proxied request, then stream the reply.
// Caller has already parsed the request body.
static void proxy_with_model(int c, int method, const char *target,
                             const char *body, size_t blen, const char *want,
                             int update_keepalive) {
    char resolved[1024] = "";
    if (resolve_model(want, resolved, sizeof resolved)) {
        char msg[700];
        snprintf(msg, sizeof msg, "model '%s' not found in %s", want, g_kc.model_dir);
        reply_error_json(c, 404, "Not Found", msg);
        return;
    }
    char err[1024] = "";
    int bport = 0;
    if (model_acquire(resolved, &bport, err, sizeof err)) {
        reply_error_json(c, 500, "Error", err);
        return;
    }
    proxy(c, method, target, body, blen, bport);
    backend_release(bport, resolved);
    if (update_keepalive) {
        long ka = 0;
        if (json_keep_alive(body, blen, &ka))
            set_expire_for(resolved, 1, ka);
        else
            set_expire_for(resolved, 0, 0);
    }
}

// --------------------------------------------------------------- clients

typedef struct { int fd; } ClientArg;

static void *client_thread(void *arg) {
    ClientArg *ca = arg;
    int c = ca->fd;
    free(ca);
    ku_sock_timeouts(c);

    char head[8192], target[1024];
    if (read_header(c, head, sizeof head) < 0) { close(c); return NULL; }
    int method;
    if (parse_req_line(head, &method, target, sizeof target) < 0) { close(c); return NULL; }
    long cl = content_length(head);
    char *body = NULL; size_t blen = 0;
    if (read_body(c, &body, &blen, cl) < 0) { close(c); return NULL; }

    char *q = strchr(target, '?');
    char path[1024];
    snprintf(path, sizeof path, "%s", target);
    if (q) path[q - target] = 0;

    if (!strcmp(path, "/api/version") && method == 0) {
        http_reply(c, 200, "OK", "{\"version\":\"0.0.1\"}\n");
    } else if (!strcmp(path, "/api/tags") && method == 0) {
        tags_json(c);
    } else if (!strcmp(path, "/api/ps") && method == 0) {
        ps_json(c);
    } else if (!strcmp(path, "/api/kepler/status") && method == 0) {
        status_json(c);
    } else if (!strcmp(path, "/api/kepler/load") && method == 1) {
        handle_kepler_load(c, body, blen);
    } else if (!strcmp(path, "/api/kepler/unload") && method == 1) {
        handle_kepler_unload(c, body, blen);
    } else if (!strcmp(path, "/api/kepler/default") && method == 1) {
        handle_kepler_default(c, body, blen);
    } else if (!strcmp(path, "/props") && method == 0) {
        props_json(c);
    } else if ((!strcmp(path, "/tokenize") || !strcmp(path, "/completion") ||
                !strcmp(path, "/api/kepler/snapshot/save") ||
                !strcmp(path, "/api/kepler/snapshot/load")) && method == 1) {
        char want[512] = "";
        json_model(body, blen, want, sizeof want);
        proxy_with_model(c, method, target, body, blen, want, 0);
    } else if (!strcmp(path, "/api/show")) {
        char want[512] = "", resolved[1024] = "";
        json_model(body, blen, want, sizeof want);
        if (resolve_model(want, resolved, sizeof resolved)) {
            char msg[700];
            snprintf(msg, sizeof msg, "model '%s' not found in %s", want, g_kc.model_dir);
            reply_error_json(c, 404, "Not Found", msg);
        } else {
            KcPlan pl;
            if (kc_plan_meta(resolved, &g_kc, &pl)) {
                http_reply(c, 500, "Error", "{\"error\":\"cannot read the GGUF header\"}\n");
            } else {
                char b[1024];
                snprintf(b, sizeof b,
                    "{\"model\":\"%s\",\"details\":{\"format\":\"gguf\",\"family\":\"%s\","
                    "\"families\":[\"%s\"]},\"model_info\":{\"general.architecture\":\"%s\","
                    "\"context_length\":%d,\"block_count\":%d,\"embedding_length\":%d},"
                    "\"size\":%llu,\"kepler\":{\"weights_bytes\":%llu,\"kv_bytes\":%llu,"
                    "\"state_bytes\":%llu,\"weights_mb\":%llu}}\n",
                    pl.path, pl.arch, pl.arch, pl.arch, g_kc.ctx, pl.n_layer, pl.n_embd,
                    pl.file_bytes, pl.weight_bytes, pl.kv_bytes, pl.state_bytes,
                    pl.weight_bytes >> 20);
                http_reply(c, 200, "OK", b);
            }
        }
    } else if ((!strcmp(path, "/api/generate") || !strcmp(path, "/api/chat") ||
                !strcmp(path, "/api/embed") || !strcmp(path, "/api/embeddings") ||
                !strcmp(path, "/v1/embeddings")) && method >= 0) {
        char want[512] = "";
        json_model(body, blen, want, sizeof want);
        proxy_with_model(c, method, target, body, blen, want, 1);
    } else {
        http_reply(c, 404, "Not Found", "{\"error\":\"not found\"}\n");
    }
    free(body);
    close(c);
    return NULL;
}

// --------------------------------------------------------------- main

static int listen_on(const char *host, int port) {
    int s = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (s < 0) return -1;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons((unsigned short)port);
    if (!strcmp(host, "0.0.0.0")) a.sin_addr.s_addr = htonl(INADDR_ANY);
    else a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 16)) { close(s); return -1; }
    return s;
}

// Unload every resident model whose idle deadline passed and has no active
// requests. Only one eviction pass at a time; trylock keeps the poll loop
// non-blocking.
static int try_idle_unload(void) {
    if (pthread_mutex_trylock(&g_ctl_mtx)) return 0;
    int yes = 0;
    for (;;) {
        EngModel *pick = NULL;
        time_t now = time(NULL);
        pthread_mutex_lock(&g_state_mtx);
        for (int i = 0; i < ENG_MAX_MODELS; i++) {
            EngModel *m = &g_res[i];
            if (!m->used || m->state != ENG_READY || m->active > 0) continue;
            if (!m->expire || now < m->expire) continue;
            pick = m;
            break;
        }
        pthread_mutex_unlock(&g_state_mtx);
        if (!pick) break;
        char path[1024];
        snprintf(path, sizeof path, "%s", pick->path);
        fprintf(stderr, "engine: idle, unloading %s\n", path);
        res_unload_locked(pick);
        yes = 1;
    }
    pthread_mutex_unlock(&g_ctl_mtx);
    return yes;
}

// Parse a comma-separated CUDA device list ("0,1,0"). Returns the count, 0
// for an empty string, or -1 on malformed input / too many entries.
static int parse_device_list(const char *text, int *out, int max) {
    if (!text || !*text) return 0;
    const char *p = text;
    int n = 0;
    for (;;) {
        if (*p < '0' || *p > '9') return -1;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p || v < 0 || v > 1023 || n >= max) return -1;
        out[n++] = (int)v;
        if (*end == ',') {
            p = end + 1;
            if (!*p) return -1;
            continue;
        }
        if (*end == 0) break;
        return -1;
    }
    return n;
}

int main(int argc, char **argv) {
    kc_defaults(&g_kc);
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--config") && i + 1 < argc) setenv("KEPLER_CONFIG", argv[++i], 1);
    kc_load_default(&g_kc);
    kc_export_kv(&g_kc);
    snprintf(g_default_model, sizeof g_default_model, "%s", g_kc.model);

    snprintf(g_host, sizeof g_host, "%s", g_kc.host);
    int workers_set = 0;
    const char *ew = getenv("KEPLER_ENGINE_WORKERS");
    if (ew && *ew) {
        char *e = NULL;
        long v = strtol(ew, &e, 10);
        if (e == ew || *e || v < 1 || v > ENG_MAX_WORKERS) {
            fprintf(stderr, "engine: KEPLER_ENGINE_WORKERS must be 1..%d\n", ENG_MAX_WORKERS);
            return 1;
        }
        g_want_workers = (int)v;
        workers_set = 1;
    }
    const char *ed = getenv("KEPLER_ENGINE_DEVICES");
    if (ed && *ed) {
        int n = parse_device_list(ed, g_devices, ENG_MAX_WORKERS);
        if (n <= 0) {
            fprintf(stderr, "engine: KEPLER_ENGINE_DEVICES must be a comma-separated device list\n");
            return 1;
        }
        g_ndevices = n;
        if (!workers_set) g_want_workers = n;
    }
    const char *emm = getenv("KEPLER_ENGINE_MAX_MODELS");
    if (emm && *emm) {
        char *e = NULL;
        long v = strtol(emm, &e, 10);
        if (e != emm && !*e && v >= 1 && v <= ENG_MAX_MODELS) g_max_models = (int)v;
    }
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--host") && i + 1 < argc) snprintf(g_host, sizeof g_host, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) g_kc.port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) g_kc.ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--idle") && i + 1 < argc) g_idle = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-models") && i + 1 < argc) {
            char *e = NULL;
            long v = strtol(argv[++i], &e, 10);
            if (e == argv[i] || *e || v < 1 || v > ENG_MAX_MODELS) {
                fprintf(stderr, "engine: --max-models must be 1..%d\n", ENG_MAX_MODELS);
                return 1;
            }
            g_max_models = (int)v;
        }
        else if (!strcmp(argv[i], "--workers") && i + 1 < argc) {
            char *e = NULL;
            long v = strtol(argv[++i], &e, 10);
            if (e == argv[i] || *e || v < 1 || v > ENG_MAX_WORKERS) {
                fprintf(stderr, "engine: --workers must be 1..%d\n", ENG_MAX_WORKERS);
                return 1;
            }
            g_want_workers = (int)v;
            workers_set = 1;
        } else if (!strcmp(argv[i], "--devices") && i + 1 < argc) {
            int n = parse_device_list(argv[++i], g_devices, ENG_MAX_WORKERS);
            if (n <= 0) {
                fprintf(stderr, "engine: --devices must be a comma-separated device list\n");
                return 1;
            }
            g_ndevices = n;
            if (!workers_set) g_want_workers = n;
        }
        else if (!strcmp(argv[i], "--config") && i + 1 < argc) i++;
        else if (!strcmp(argv[i], "--log") && i + 1 < argc) { /* handled by kepler */ i++; }
        else { fprintf(stderr, "engine: unknown arg %s\n", argv[i]); return 1; }
    }

    ssize_t el = readlink("/proc/self/exe", g_self_dir, sizeof g_self_dir - 1);
    if (el <= 0) { fprintf(stderr, "engine: cannot locate my executable\n"); return 1; }
    g_self_dir[el] = 0;
    char *slash = strrchr(g_self_dir, '/');
    if (!slash) { fprintf(stderr, "engine: bad executable path\n"); return 1; }
    *slash = 0;

    const char *home = getenv("HOME");
    if (!home || !*home) home = ".";
    snprintf(g_reg, sizeof g_reg, "%s/.local/share/kepler/engine.json", home);
    snprintf(g_runs, sizeof g_runs, "%s/.local/share/kepler/runs", home);
    kl_mkdir_p(g_runs);

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    g_srv = listen_on(g_host, g_kc.port);
    if (g_srv < 0) { fprintf(stderr, "engine: cannot listen on %s:%d\n", g_host, g_kc.port); return 1; }
    write_registry();
    fprintf(stderr, "engine: listening on %s:%d, model dir %s, idle %ds, workers %d, max models %d\n",
            g_host, g_kc.port, g_kc.model_dir, g_idle, g_want_workers, g_max_models);
    if (sd_notify_send("READY=1") != 0 && getenv("NOTIFY_SOCKET"))
        fprintf(stderr, "engine: cannot notify systemd: %s\n", strerror(errno));

    while (!g_done) {
        struct pollfd pfd = { g_srv, POLLIN, 0 };
        int pr = poll(&pfd, 1, 500);
        if (pr < 0 && errno != EINTR) break;
        if (g_done) break;
        if (pr == 0) { try_idle_unload(); continue; }
        if (!(pfd.revents & POLLIN)) continue;
        int c = accept(g_srv, NULL, NULL);
        if (c < 0) continue;
        fcntl(c, F_SETFD, FD_CLOEXEC);
        ClientArg *ca = malloc(sizeof *ca);
        if (!ca) { close(c); continue; }
        ca->fd = c;
        pthread_t th;
        if (pthread_create(&th, NULL, client_thread, ca)) {
            free(ca);
            close(c);
            continue;
        }
        pthread_detach(th);
    }

    sd_notify_send("STOPPING=1");
    if (g_reg[0]) unlink(g_reg);
    close(g_srv);
    __atomic_store_n(&g_cancel_load, 1, __ATOMIC_RELAXED);
    pthread_mutex_lock(&g_ctl_mtx);
    backend_stop_all();
    pthread_mutex_unlock(&g_ctl_mtx);
    fprintf(stderr, "engine: stopped\n");
    return 0;
}
