// engine.c — resident HTTP front-end that loads a model on demand.
//
// `kepler start` runs this in the background. It owns the public port and
// stays idle until an Ollama-style request arrives; then it picks the model
// out of the JSON body, starts tools/serve for it, and proxies the request
// through. One model is resident at a time (the GPU is 2 GB), the previous
// one is unloaded before the next load, and an idle model is dropped after
// --idle seconds.
//
//   engine [--host H] [--port N] [--ctx N] [--idle SEC] [--config F]
//
// Control-plane endpoints are answered here: /api/version, /api/tags, /api/ps.
#include "clocksub.h"
#include "config.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static KeplerConfig g_kc;
static int g_srv = -1;
static volatile sig_atomic_t g_done;

static pid_t g_child;
static int   g_child_port;
static char  g_child_path[1024];
static time_t g_child_expire;   // 0 = never unload
static int g_idle = 300;

static char g_host[64];
static char g_reg[600];
static char g_runs[600];

static void model_name_of(const char *path, char *out, size_t cap);

static void mkdir_p(const char *path) {
    char tmp[700];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++)
        if (*p == '/') { *p = 0; mkdir(tmp, 0755); *p = '/'; }
    mkdir(tmp, 0755);
}

static void run_file_of(const char *model_path, char *out, size_t cap) {
    char name[256];
    model_name_of(model_path, name, sizeof name);
    snprintf(out, cap, "%s/%s.json", g_runs, name);
}

static void child_registry_write(void) {
    if (!g_runs[0]) return;
    char path[1200], name[256];
    run_file_of(g_child_path, path, sizeof path);
    model_name_of(g_child_path, name, sizeof name);
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "name=%s\nmodel=%s\nlog=%s/engine.log\npid=%d\nport=%d\nstarted=%lld\nowner=engine\n",
            name, g_child_path, g_runs, (int)g_child, g_child_port, (long long)time(NULL));
    fclose(f);
}

static void child_registry_remove(void) {
    if (!g_runs[0] || !g_child_path[0]) return;
    char path[1200];
    run_file_of(g_child_path, path, sizeof path);
    unlink(path);
}

static void handle_signal(int s) { (void)s; g_done = 1; }

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ull + (uint64_t)ts.tv_nsec / 1000000ull;
}

// --------------------------------------------------------------- utilities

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

static int port_free(int port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return 0;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((unsigned short)port);
    int ok = bind(s, (struct sockaddr *)&a, sizeof a) == 0;
    close(s);
    return ok;
}

static int pick_port(int start) {
    for (int p = start; p < start + 200; p++) if (port_free(p)) return p;
    return -1;
}

// Do not let a stalled client hold the accept loop (slowloris).
static void sock_timeouts(int fd) {
    struct timeval rv = { 30, 0 }, sv = { 60, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rv, sizeof rv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &sv, sizeof sv);
}

static int connect_local(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((unsigned short)port);
    if (connect(fd, (struct sockaddr *)&a, sizeof a)) { close(fd); return -1; }
    return fd;
}

// --------------------------------------------------------------- model dir

typedef struct { char name[256]; char path[1024]; unsigned long long size; } Entry;
static Entry g_ent[256];
static int g_nent;

static int cmp_entry(const void *a, const void *b) {
    return strcmp(((const Entry *)a)->name, ((const Entry *)b)->name);
}

static void scan_models(void) {
    g_nent = 0;
    if (!g_kc.model_dir[0]) return;
    DIR *d = opendir(g_kc.model_dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) && g_nent < 256) {
        size_t n = strlen(e->d_name);
        if (n < 6 || strcmp(e->d_name + n - 5, ".gguf")) continue;
        Entry *m = &g_ent[g_nent++];
        snprintf(m->name, sizeof m->name, "%s", e->d_name);
        m->name[n - 5] = 0;
        snprintf(m->path, sizeof m->path, "%s/%s", g_kc.model_dir, e->d_name);
        struct stat st;
        m->size = stat(m->path, &st) == 0 ? (unsigned long long)st.st_size : 0;
    }
    closedir(d);
    qsort(g_ent, (size_t)g_nent, sizeof(Entry), cmp_entry);
}

static int ci_find(const char *hay, const char *needle) {
    if (!*needle) return 1;
    for (const char *p = hay; *p; p++) {
        const char *a = p, *b = needle;
        while (*a && *b && tolower((unsigned char)*a) == tolower((unsigned char)*b)) { a++; b++; }
        if (!*b) return 1;
    }
    return 0;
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
    scan_models();
    if (want && *want) {
        // Entries come from readdir, but a symlink inside model_dir can still
        // point outside it, so re-check the resolved path.
        for (int i = 0; i < g_nent; i++)
            if (!strcmp(g_ent[i].name, want))
                return path_under_model_dir(g_ent[i].path, out, cap);
        int hits = 0, first = -1;
        for (int i = 0; i < g_nent; i++)
            if (ci_find(g_ent[i].name, want)) { hits++; if (first < 0) first = i; }
        if (hits == 1) return path_under_model_dir(g_ent[first].path, out, cap);
        return -1;
    }
    if (g_kc.model[0]) {
        if (access(g_kc.model, R_OK) == 0) { snprintf(out, cap, "%s", g_kc.model); return 0; }
        for (int i = 0; i < g_nent; i++)
            if (!strcmp(g_ent[i].name, g_kc.model)) { snprintf(out, cap, "%s", g_ent[i].path); return 0; }
    }
    return -1;
}

static void model_name_of(const char *path, char *out, size_t cap) {
    const char *b = strrchr(path, '/');
    snprintf(out, cap, "%s", b ? b + 1 : path);
    char *dot = strrchr(out, '.');
    if (dot && !strcmp(dot, ".gguf")) *dot = 0;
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

static int backend_alive(void) {
    if (g_child <= 0) return 0;
    int st;
    pid_t r = waitpid(g_child, &st, WNOHANG);
    if (r == 0) return 1;
    g_child = 0;
    return 0;
}

static void backend_stop(void) {
    if (g_child <= 0) return;
    child_registry_remove();
    kill(g_child, SIGTERM);
    for (int i = 0; i < 30 && backend_alive(); i++) usleep(100 * 1000);
    if (g_child > 0) { kill(g_child, SIGKILL); waitpid(g_child, NULL, 0); g_child = 0; }
    g_child_path[0] = 0;
    g_child_port = 0;
}

static int child_ready(int port) {
    int fd = connect_local(port);
    if (fd < 0) return 0;
    close(fd);
    return 1;
}

static char g_self_dir[1024];

// Starts tools/serve for `path`; returns 0 when it answers, -1 otherwise.
static int backend_start(const char *path, int ctx) {
    int port = pick_port(g_kc.port + 1);
    if (port < 0) return -1;

    char bin[1200], port_s[16], ctx_s[16];
    snprintf(bin, sizeof bin, "%s/serve", g_self_dir);
    snprintf(port_s, sizeof port_s, "%d", port);
    snprintf(ctx_s, sizeof ctx_s, "%d", ctx);

    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        if (kc_backend_cpu(&g_kc)) setenv("KLLM_CPU", "1", 1);
        char *args[] = { bin, "--model", (char *)path, "--port", port_s, "--ctx", ctx_s, NULL };
        execv(bin, args);
        _exit(127);
    }
    g_child = pid;
    g_child_port = port;
    snprintf(g_child_path, sizeof g_child_path, "%s", path);
    g_child_expire = g_idle > 0 ? time(NULL) + g_idle : 0;

    uint64_t t0 = now_ms();
    while (now_ms() - t0 < 180000) {
        if (!backend_alive()) {
            fprintf(stderr, "engine: serve for %s exited during load\n", path);
            g_child_path[0] = 0;
            return -1;
        }
        if (child_ready(port)) {
            fprintf(stderr, "engine: loaded %s on :%d (pid %d, %.1fs)\n",
                    path, port, (int)pid, (double)kllm_dt_ms(t0) / 1000.0);
            child_registry_write();
            return 0;
        }
        usleep(100 * 1000);
        if (g_done) break;
    }
    backend_stop();
    return -1;
}

static int ensure_model(const char *path, char *err, size_t errcap) {
    if (g_child > 0 && !strcmp(g_child_path, path)) { if (g_idle > 0) g_child_expire = time(NULL) + g_idle; return 0; }
    backend_stop();
    if (backend_start(path, g_kc.ctx)) {
        snprintf(err, errcap, "failed to load %s", path);
        return -1;
    }
    return 0;
}

// --------------------------------------------------------------- proxying

static int proxy(int cfd, int method, const char *target, const char *body, size_t blen) {
    int bfd = connect_local(g_child_port);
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
    scan_models();
    size_t cap = 256 + (size_t)g_nent * 512, n = 0;
    char *b = malloc(cap);
    if (!b) { http_reply(fd, 500, "Error", "{\"error\":\"oom\"}\n"); return; }
    n += (size_t)snprintf(b + n, cap - n, "{\"models\":[");
    for (int i = 0; i < g_nent; i++) {
        char nm[600];
        json_esc(nm, sizeof nm, g_ent[i].name);
        n += (size_t)snprintf(b + n, cap - n, "%s{\"name\":\"%s\",\"model\":\"%s\",\"size\":%llu}",
                              i ? "," : "", nm, nm, g_ent[i].size);
    }
    snprintf(b + n, cap - n, "]}\n");
    http_reply(fd, 200, "OK", b);
    free(b);
}

static void ps_json(int fd) {
    char name[300] = "";
    if (g_child > 0) model_name_of(g_child_path, name, sizeof name);
    char b[512];
    if (name[0])
        snprintf(b, sizeof b, "{\"models\":[{\"name\":\"%s\",\"size_vram\":0,\"expires_at\":\"never\"}]}\n", name);
    else
        snprintf(b, sizeof b, "{\"models\":[]}\n");
    http_reply(fd, 200, "OK", b);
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

// --------------------------------------------------------------- main

static int listen_on(const char *host, int port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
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

int main(int argc, char **argv) {
    kc_defaults(&g_kc);
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--config") && i + 1 < argc) setenv("KEPLER_CONFIG", argv[++i], 1);
    kc_load_default(&g_kc);
    kc_export_kv(&g_kc);

    snprintf(g_host, sizeof g_host, "%s", g_kc.host);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--host") && i + 1 < argc) snprintf(g_host, sizeof g_host, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) g_kc.port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) g_kc.ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--idle") && i + 1 < argc) g_idle = atoi(argv[++i]);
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
    mkdir_p(g_runs);

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    g_srv = listen_on(g_host, g_kc.port);
    if (g_srv < 0) { fprintf(stderr, "engine: cannot listen on %s:%d\n", g_host, g_kc.port); return 1; }
    write_registry();
    fprintf(stderr, "engine: listening on %s:%d, model dir %s, idle %ds\n",
            g_host, g_kc.port, g_kc.model_dir, g_idle);

    while (!g_done) {
        struct pollfd pfd = { g_srv, POLLIN, 0 };
        int pr = poll(&pfd, 1, 500);
        if (pr < 0 && errno != EINTR) break;
        if (g_done) break;
        if (pr == 0) {
            if (g_child > 0 && g_child_expire && time(NULL) >= g_child_expire) {
                fprintf(stderr, "engine: idle, unloading %s\n", g_child_path);
                backend_stop();
            }
            continue;
        }
        if (!(pfd.revents & POLLIN)) continue;
        int c = accept(g_srv, NULL, NULL);
        if (c < 0) continue;
        sock_timeouts(c);

        char head[8192], target[1024], ctype[128];
        if (read_header(c, head, sizeof head) < 0) { close(c); continue; }
        int method;
        if (parse_req_line(head, &method, target, sizeof target) < 0) { close(c); continue; }
        long cl = content_length(head);
        char *body = NULL; size_t blen = 0;
        if (read_body(c, &body, &blen, cl) < 0) { close(c); continue; }
        (void)ctype;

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
        } else if (!strcmp(path, "/api/show")) {
            char want[256] = "", resolved[1024] = "";
            json_model(body, blen, want, sizeof want);
            if (resolve_model(want, resolved, sizeof resolved)) {
                char e[700], b[800];
                json_esc(e, sizeof e, want);
                snprintf(b, sizeof b, "{\"error\":\"model '%s' not found in %s\"}\n", e, g_kc.model_dir);
                http_reply(c, 404, "Not Found", b);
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
            char want[256] = "", resolved[1024] = "", name[300];
            json_model(body, blen, want, sizeof want);
            if (resolve_model(want, resolved, sizeof resolved)) {
                char e[700];
                json_esc(e, sizeof e, want);
                char b[800];
                snprintf(b, sizeof b, "{\"error\":\"model '%s' not found in %s\"}\n", e, g_kc.model_dir);
                http_reply(c, 404, "Not Found", b);
            } else {
                char err[1024] = "";
                if (ensure_model(resolved, err, sizeof err)) {
                    char e[1200], b[1400];
                    json_esc(e, sizeof e, err);
                    snprintf(b, sizeof b, "{\"error\":\"%s\"}\n", e);
                    http_reply(c, 500, "Error", b);
                } else {
                    proxy(c, method, target, body, blen);
                    long ka = 0;
                    if (json_keep_alive(body, blen, &ka)) {
                        if (ka < 0) g_child_expire = 0;
                        else if (ka == 0) g_child_expire = time(NULL);   // unload now
                        else g_child_expire = time(NULL) + ka;
                    } else if (g_idle > 0) {
                        g_child_expire = time(NULL) + g_idle;
                    }
                }
            }
            (void)name;
        } else {
            http_reply(c, 404, "Not Found", "{\"error\":\"not found\"}\n");
        }
        free(body);
        close(c);
    }

    backend_stop();
    if (g_reg[0]) unlink(g_reg);
    close(g_srv);
    fprintf(stderr, "engine: stopped\n");
    return 0;
}
