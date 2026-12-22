// kepler_runs.c — model process launch/registry, resident engine daemon and
// ps/stop commands for the kepler CLI (split from kepler.c).
#define _GNU_SOURCE
#include "kepler_internal.h"
#include "config.h"
#include "slots.h"
#include "model_dir.h"
#include "kl_util.h"
#include "net_util.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static char g_dir[512];

static void base_name(const char *path, char *out, size_t cap) {
    model_name_of_path(path, out, cap);
    for (char *p = out; *p; p++)
        if (!isalnum((unsigned char)*p) && *p != '-' && *p != '_' && *p != '.') *p = '_';
}

// ------------------------------------------------------------ run registry

typedef struct {
    char name[256], model[1024], log[1024], owner[16];
    int pid, port;
    long long started;
} Run;

static void runs_dir(char *out, size_t cap) {
    snprintf(out, cap, "%s/.local/share/kepler/runs", kepler_home());
}

static void run_path(const char *name, char *out, size_t cap) {
    snprintf(out, cap, "%s/%s.json", g_dir, name);
}

static int alive(int pid) { return pid > 0 && kill(pid, 0) == 0; }

static int run_load(const char *path, Run *r) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    memset(r, 0, sizeof *r);
    char line[2200];
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        char *k = line, *v = eq + 1;
        char *nl = strchr(v, '\n'); if (nl) *nl = 0;
        if (!strcmp(k, "name")) snprintf(r->name, sizeof r->name, "%s", v);
        else if (!strcmp(k, "model")) snprintf(r->model, sizeof r->model, "%s", v);
        else if (!strcmp(k, "log")) snprintf(r->log, sizeof r->log, "%s", v);
        else if (!strcmp(k, "pid")) r->pid = atoi(v);
        else if (!strcmp(k, "port")) r->port = atoi(v);
        else if (!strcmp(k, "started")) r->started = atoll(v);
        else if (!strcmp(k, "owner")) snprintf(r->owner, sizeof r->owner, "%s", v);
    }
    fclose(f);
    return 0;
}

static void run_save(const Run *r) {
    char path[1200];
    run_path(r->name, path, sizeof path);
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "name=%s\nmodel=%s\nlog=%s\npid=%d\nport=%d\nstarted=%lld\n",
            r->name, r->model, r->log, r->pid, r->port, r->started);
    fclose(f);
}

// Visit every loadable run record in the registry directory. The callback may
// unlink the current record; readdir tolerates that on the supported systems.
typedef void (*RunVisit)(const char *path, const Run *r, void *ctx);

static void for_each_run(RunVisit fn, void *ctx) {
    DIR *d = opendir(g_dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        size_t l = strlen(e->d_name);
        if (l < 6 || strcmp(e->d_name + l - 5, ".json")) continue;
        char path[1200];
        snprintf(path, sizeof path, "%s/%s", g_dir, e->d_name);
        Run r;
        if (run_load(path, &r)) continue;
        fn(path, &r, ctx);
    }
    closedir(d);
}

static void list_run_cb(const char *path, const Run *r, void *ctx) {
    (void)path;
    printf("%-28s %-8d %-6d %s\n", r->name, r->pid, r->port,
           alive(r->pid) ? "running" : "stale");
    printf("    model: %s\n    log:   %s\n", r->model, r->log);
    (*(int *)ctx)++;
}

static int list_runs(void) {
    int n = 0;
    for_each_run(list_run_cb, &n);
    return n;
}

static void tail_log(const char *path);
void kepler_sibling_bin(const char *name, char *out, size_t cap);

int kepler_cmd_run(KeplerConfig *c, const char *arg, int argc, char **argv, int force_chat) {
    int port = c->port, ctx = c->ctx, chat = force_chat, fg = 0, force = 0;
    const char *pass[64]; int npass = 0;   // forwarded to tools/chat unchanged
    const char *place = NULL;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chat")) chat = 1;
        else if (!force_chat && (!strcmp(argv[i], "--foreground") ||
                                 !strcmp(argv[i], "-f"))) fg = 1;
        else if (!force_chat && !strcmp(argv[i], "--force")) force = 1;
        else if (!strcmp(argv[i], "--place") && i + 1 < argc) place = argv[++i];
        else if ((!strcmp(argv[i], "--n-gpu-layers") || !strcmp(argv[i], "-ngl")) && i + 1 < argc)
            c->n_gpu_layers = atoi(argv[++i]);
        else if (npass < (int)(sizeof pass / sizeof pass[0])) pass[npass++] = argv[i];
    }
    c->ctx = ctx;

    // `kepler chat --settings` edits the settings file and needs no model.
    if (chat) {
        int settings_only = 0;
        for (int i = 0; i < npass; i++)
            if (!strcmp(pass[i], "--settings")) settings_only = 1;
        if (settings_only) {
            char binpath[4200];
            kepler_sibling_bin("chat", binpath, sizeof binpath);
            char *args[3] = { binpath, "--settings", NULL };
            execv(binpath, args);
            perror(binpath);
            return 1;
        }
    }

    // `kepler chat` without a model lets the chat window pick one. Resolving
    // here would print a line-based list before the alternate screen starts.
    int pick_in_chat = chat && (!arg || !*arg) && !c->model[0];
    char *path = NULL;
    if (!pick_in_chat) {
        path = kepler_resolve_model(c, arg, 1);
        if (!path) return 1;
        if (ctx <= 0) {
            c->ctx = 0;
            kc_ctx_auto(path, c);
            ctx = c->ctx;
            fprintf(stderr, "kepler: ctx auto -> %d tokens (5%% margin, reserve %d MB)\n",
                    ctx, c->reserve_mb);
        }
    }
    c->ctx = ctx;

    KcPlan pl;
    memset(&pl, 0, sizeof pl);
    int have_plan = path && kc_plan(path, c, &pl) == 0;
    if (have_plan) kc_plan_print(stdout, &pl, c);
    if (have_plan && !pl.supported) {
        fprintf(stderr, "kepler: architecture %s is not supported by this engine\n", pl.arch);
        free(path);
        return 1;
    }

    const char *why_cpu = have_plan && pl.cpu_only
                        ? "architecture has no GPU path yet" : kc_backend_cpu(c);
    int auto_fit = 0;
    if (have_plan && !why_cpu && !pl.fits && pl.ctx_max_fit > 0 && pl.ctx_max_fit >= 512) {
        int fit = pl.ctx_max_fit;
        if (fit > 512) fit -= fit / 20;      // leave a small fragmentation margin
        fprintf(stderr, "kepler: ctx %d exceeds VRAM; using %d on GPU instead\n", ctx, fit);
        ctx = fit;
        c->ctx = ctx;
        auto_fit = 1;
    }
    if (!chat) {
        if (pl.budget_bytes && !pl.fits && !why_cpu && !force && !auto_fit) {
            fprintf(stderr, "kepler: plan exceeds VRAM, falling back to the CPU backend\n"
                            "        (override with --force, or lower ctx / use a smaller quant)\n");
            why_cpu = "does not fit";
        } else if (c->n_gpu_layers > 0 && c->n_gpu_layers < pl.n_layer) {
            fprintf(stderr, "kepler: partial offload: %d of %d layers on the GPU, %d on the CPU\n",
                    c->n_gpu_layers, pl.n_layer, pl.n_layer - c->n_gpu_layers);
        }
    }

    char port_s[16], ctx_s[16];
    snprintf(port_s, sizeof port_s, "%d", port);
    snprintf(ctx_s, sizeof ctx_s, "%d", ctx);
    // Pass the offload split to the child. -1 (config default) means "let the
    // runtime pick" (full GPU when it fits, otherwise an automatic suffix).
    if (c->n_gpu_layers >= 0) {
        char gl[16];
        snprintf(gl, sizeof gl, "%d", c->n_gpu_layers);
        setenv("KLLM_GPU_LAYERS", gl, 1);
    } else {
        unsetenv("KLLM_GPU_LAYERS");
    }
    const char *bin = chat ? "chat" : "serve";
    char binpath[4200];
    kepler_sibling_bin(bin, binpath, sizeof binpath);

    if (chat) {
        // Replace this process with the terminal chat. Anything we did not
        // consume (--mode, --allow-tools, --max-steps, -n, --greedy, ...)
        // goes straight to tools/chat.
        if (why_cpu) setenv("KLLM_CPU", "1", 1);
        char *args[80];
        int na = 0;
        args[na++] = (char *)binpath;
        if (path) {
            args[na++] = "--model"; args[na++] = path;
        }
        args[na++] = "--ctx"; args[na++] = ctx_s;
        // One-shot flags mean the caller wants a single answer, not a REPL:
        // `kepler chat -q -p "..."`, `kepler chat -f json -p "..."`.
        int oneshot = 0;
        for (int i = 0; i < npass; i++) {
            const char *a = pass[i];
            if (!strcmp(a, "-p") || !strcmp(a, "--prompt") ||
                !strcmp(a, "-q") || !strcmp(a, "--quiet") ||
                !strcmp(a, "--json") || !strcmp(a, "-f") ||
                !strcmp(a, "--format")) { oneshot = 1; break; }
        }
        if (!oneshot) args[na++] = "--repl";
        for (int i = 0; i < npass && na < 78; i++) args[na++] = (char *)pass[i];
        args[na] = NULL;
        execv(binpath, args);
        perror(binpath);
        free(path);
        return 1;
    }

    runs_dir(g_dir, sizeof g_dir);
    kl_mkdir_p(g_dir);
    char name[256];
    base_name(path, name, sizeof name);
    if (!ku_port_free(port)) {
        int p2 = ku_pick_port(port + 1);
        if (p2 < 0) { fprintf(stderr, "kepler: no free port near %d\n", port); free(path); return 1; }
        fprintf(stderr, "kepler: port %d busy, using %d\n", port, p2);
        port = p2;
        snprintf(port_s, sizeof port_s, "%d", port);
    }

    Run r;
    memset(&r, 0, sizeof r);
    snprintf(r.name, sizeof r.name, "%s", name);
    snprintf(r.model, sizeof r.model, "%s", path);
    snprintf(r.log, sizeof r.log, "%s/%s.log", g_dir, name);
    r.port = port;
    r.started = (long long)time(NULL);

    char *args[20];
    int n = 0;
    args[n++] = (char *)binpath;
    args[n++] = "--model"; args[n++] = path;
    args[n++] = "--port"; args[n++] = port_s;
    args[n++] = "--ctx"; args[n++] = ctx_s;
    if (place) { args[n++] = "--place"; args[n++] = (char *)place; }
    args[n] = NULL;
    if (why_cpu) setenv("KLLM_CPU", "1", 1);
    else unsetenv("KLLM_CPU");

    if (fg) {
        free(path);
        execv(binpath, args);
        perror(binpath);
        return 1;
    }

    pid_t pid = fork();
    if (pid < 0) { perror("fork"); free(path); return 1; }
    if (pid == 0) {
        setsid();
        int fd = open(r.log, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); if (fd > 2) close(fd); }
        execv(binpath, args);
        _exit(127);
    }
    r.pid = pid;
    run_save(&r);

    // Wait for the server to survive model loading; report the log tail on failure.
    for (int i = 0; i < 30 && alive(pid); i++) usleep(100 * 1000);
    if (!alive(pid)) {
        char pathj[1200];
        run_path(name, pathj, sizeof pathj);
        unlink(pathj);
        fprintf(stderr, "kepler: %s failed to start\n", name);
        tail_log(r.log);
        fprintf(stderr, "(full log: %s)\n", r.log);
        free(path);
        return 1;
    }
    printf("\nstarted %s  pid=%d  http://127.0.0.1:%d\n", name, pid, port);
    printf("log: %s\n", r.log);
    printf("stop: kepler stop %s\n", name);
    free(path);
    return 0;
}

// ------------------------------------------------------------ engine daemon

static void engine_path(char *out, size_t cap) {
    snprintf(out, cap, "%s/.local/share/kepler/engine.json", kepler_home());
}

static int engine_running(Run *r) {
    char p[600];
    engine_path(p, sizeof p);
    if (run_load(p, r)) return 0;
    return alive(r->pid);
}

// ------------------------------------------------------------ engine client

static void cli_json_esc(char *dst, size_t cap, const char *src) {
    size_t n = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && n + 7 < cap; p++) {
        if (*p == '"' || *p == '\\') { dst[n++] = '\\'; dst[n++] = (char)*p; }
        else if (*p == '\n') { dst[n++] = '\\'; dst[n++] = 'n'; }
        else if (*p < 0x20) { n += (size_t)snprintf(dst + n, cap - n, "\\u%04x", *p); }
        else dst[n++] = (char)*p;
    }
    dst[n] = 0;
}

static int cli_send_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        if (!w) return -1;
        p += w; n -= (size_t)w;
    }
    return 0;
}

// One-shot HTTP request to the local engine. Writes the response body into
// resp and returns the HTTP status code, or -1 when the engine did not answer.
static int engine_http(int port, const char *method, const char *path,
                       const char *body, char *resp, size_t cap, int timeout_s) {
    if (cap) resp[0] = 0;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv = { timeout_s, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((unsigned short)port);
    if (connect(fd, (struct sockaddr *)&a, sizeof a)) { close(fd); return -1; }

    size_t blen = body ? strlen(body) : 0;
    char head[1024];
    int n = snprintf(head, sizeof head,
        "%s %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n", method, path, blen);
    if (cli_send_all(fd, head, (size_t)n) || (blen && cli_send_all(fd, body, blen))) {
        close(fd);
        return -1;
    }
    char raw[32768];
    size_t rn = 0;
    for (;;) {
        if (rn + 1 >= sizeof raw) break;
        ssize_t r = read(fd, raw + rn, sizeof raw - rn - 1);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (!r) break;
        rn += (size_t)r;
    }
    close(fd);
    raw[rn] = 0;
    if (!rn) return -1;
    int code = -1;
    const char *sp = strchr(raw, ' ');
    if (!strncmp(raw, "HTTP/", 5) && sp) code = atoi(sp + 1);
    const char *sep = strstr(raw, "\r\n\r\n");
    const char *b = sep ? sep + 4 : "";
    if (cap) snprintf(resp, cap, "%s", b);
    return code;
}

static const char *json_value(const char *json, const char *key) {
    if (!json || !key) return NULL;
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    size_t pl = strlen(pat);
    const char *p = json;
    while ((p = strstr(p, pat))) {
        const char *q = p + pl;
        while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
        if (*q == ':') {
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            return q;
        }
        p += pl;
    }
    return NULL;
}

static int json_get_str(const char *json, const char *key, char *out, size_t cap) {
    if (out && cap) out[0] = 0;
    const char *v = json_value(json, key);
    if (!v || *v != '"') return 0;
    v++;
    size_t n = 0;
    while (*v && *v != '"') {
        unsigned char ch = (unsigned char)*v++;
        if (ch == '\\' && *v) {
            char e = *v++;
            if (e == 'n') ch = '\n';
            else if (e == 't') ch = '\t';
            else if (e == 'r') ch = '\r';
            else ch = (unsigned char)e;
        }
        if (out && n + 1 < cap) out[n++] = (char)ch;
    }
    if (out && cap) out[n < cap ? n : cap - 1] = 0;
    return 1;
}

static int json_get_ll(const char *json, const char *key, long long *out) {
    const char *v = json_value(json, key);
    if (!v || *v == 'n') return 0;
    char *end = NULL;
    long long x = strtoll(v, &end, 10);
    if (end == v) return 0;
    *out = x;
    return 1;
}

int kepler_engine_info(EngineInfo *out) {
    memset(out, 0, sizeof *out);
    Run er;
    if (!engine_running(&er)) return 0;
    out->running = 1;
    out->pid = er.pid;
    out->port = er.port;
    char resp[16384];
    int code = engine_http(er.port, "GET", "/api/kepler/status", NULL, resp, sizeof resp, 3);
    if (code == 200) {
        long long v = 0;
        if (json_get_ll(resp, "pid", &v) && v > 0) out->pid = (int)v;
        if (json_get_ll(resp, "port", &v) && v > 0) out->port = (int)v;
        json_get_str(resp, "state", out->state, sizeof out->state);
        json_get_str(resp, "model", out->model, sizeof out->model);
        json_get_str(resp, "model_path", out->model_path, sizeof out->model_path);
        json_get_str(resp, "default_model", out->default_model, sizeof out->default_model);
        json_get_str(resp, "default_name", out->default_name, sizeof out->default_name);
    }
    return 1;
}

int kepler_engine_set_default(const char *path) {
    EngineInfo ei;
    if (!kepler_engine_info(&ei)) return 0;
    char esc[2200], body[2400], resp[8192];
    cli_json_esc(esc, sizeof esc, path);
    snprintf(body, sizeof body, "{\"model\":\"%s\"}", esc);
    int code = engine_http(ei.port, "POST", "/api/kepler/default", body, resp, sizeof resp, 5);
    return code == 200 ? 1 : -1;
}

static int serve_load_model(int port, const char *want) {
    char esc[2200], body[2400], resp[16384];
    cli_json_esc(esc, sizeof esc, want);
    snprintf(body, sizeof body, "{\"model\":\"%s\"}", esc);
    int code = engine_http(port, "POST", "/api/kepler/load", body, resp, sizeof resp, 600);
    if (code < 0) {
        fprintf(stderr, "kepler: engine did not answer on port %d\n", port);
        return 1;
    }
    if (code >= 400) {
        char err[1200] = "";
        json_get_str(resp, "error", err, sizeof err);
        fprintf(stderr, "kepler: %s\n", err[0] ? err : "failed to load model");
        return 1;
    }
    if (g_json) {
        fputs(resp, stdout);
        if (!*resp || resp[strlen(resp) - 1] != '\n') putchar('\n');
        return 0;
    }
    char name[300] = "";
    long long ms = 0;
    json_get_str(resp, "name", name, sizeof name);
    json_get_ll(resp, "load_ms", &ms);
    printf("loaded %s  (%.1fs)\n", name[0] ? name : want, (double)ms / 1000.0);
    return 0;
}

int kepler_cmd_unload(const char *model_arg) {
    EngineInfo ei;
    if (!kepler_engine_info(&ei)) {
        if (g_json) printf("{\"engine\":\"stopped\",\"status\":\"not_loaded\"}\n");
        else printf("engine is not running\n");
        return 0;
    }
    char esc[2200], body[2400], resp[16384];
    if (model_arg && *model_arg) {
        cli_json_esc(esc, sizeof esc, model_arg);
        snprintf(body, sizeof body, "{\"model\":\"%s\"}", esc);
    } else {
        snprintf(body, sizeof body, "{}");
    }
    int code = engine_http(ei.port, "POST", "/api/kepler/unload", body, resp, sizeof resp, 15);
    if (code < 0) {
        fprintf(stderr, "kepler: engine did not answer on port %d\n", ei.port);
        return 1;
    }
    if (g_json) {
        fputs(resp, stdout);
        if (!*resp || resp[strlen(resp) - 1] != '\n') putchar('\n');
        return code >= 400 ? 1 : 0;
    }
    if (code >= 400) {
        char err[1200] = "";
        json_get_str(resp, "error", err, sizeof err);
        fprintf(stderr, "kepler: %s\n", err[0] ? err : "unload failed");
        return 1;
    }
    char status[64] = "", name[300] = "";
    json_get_str(resp, "status", status, sizeof status);
    json_get_str(resp, "name", name, sizeof name);
    if (!strcmp(status, "unloaded"))
        printf("unloaded %s\n", name[0] ? name : "model");
    else if (!strcmp(status, "not_loaded"))
        printf("no model is loaded\n");
    else fputs(resp, stdout);
    return 0;
}

static int kepler_cmd_status(void) {
    Run er;
    if (!engine_running(&er)) {
        if (g_json) printf("{\"engine\":\"stopped\"}\n");
        else printf("engine is not running\n");
        return 0;
    }
    char resp[16384];
    int code = engine_http(er.port, "GET", "/api/kepler/status", NULL, resp, sizeof resp, 3);
    if (code != 200) {
        fprintf(stderr, "kepler: engine is running (pid %d) but did not answer status\n", er.pid);
        return 1;
    }
    if (g_json) {
        fputs(resp, stdout);
        if (!*resp || resp[strlen(resp) - 1] != '\n') putchar('\n');
        return 0;
    }
    char state[32] = "", model[300] = "", defname[300] = "";
    json_get_str(resp, "state", state, sizeof state);
    json_get_str(resp, "model", model, sizeof model);
    json_get_str(resp, "default_name", defname, sizeof defname);
    long long pid = er.pid, port = er.port, ctx = 0, active = 0;
    long long exp = 0, loaded = 0, elapsed = 0, last_ms = 0;
    long long workers = 0, pool_workers = 0;
    json_get_ll(resp, "pid", &pid);
    json_get_ll(resp, "port", &port);
    json_get_ll(resp, "ctx", &ctx);
    json_get_ll(resp, "active_requests", &active);
    json_get_ll(resp, "expires_at", &exp);
    json_get_ll(resp, "loaded_at", &loaded);
    json_get_ll(resp, "load_elapsed_ms", &elapsed);
    json_get_ll(resp, "last_load_ms", &last_ms);
    json_get_ll(resp, "workers", &workers);
    json_get_ll(resp, "pool_workers", &pool_workers);
    printf("engine:  running  pid=%lld  http://127.0.0.1:%lld\n", pid, port);
    if (workers > 1 || pool_workers > 1)
        printf("workers: %lld live / %lld configured\n", workers, pool_workers);
    printf("state:   %s\n", state[0] ? state : "unknown");
    if (!strcmp(state, "loading")) {
        printf("model:   %s  loading %.1fs\n", model[0] ? model : "?", (double)elapsed / 1000.0);
    } else if (!strcmp(state, "ready")) {
        char tail[128];
        if (exp > 0) {
            long long now = (long long)time(NULL);
            long long left = exp > now ? exp - now : 0;
            snprintf(tail, sizeof tail, "expires in %llds", left);
        } else {
            snprintf(tail, sizeof tail, "kept loaded");
        }
        printf("model:   %s  ctx %lld  %s  active %lld\n",
               model[0] ? model : "?", ctx, tail, active);
        (void)loaded;
        (void)last_ms;
    } else {
        printf("model:   -\n");
    }
    printf("default: %s\n", defname[0] ? defname : "-");
    return 0;
}

static int engine_stop_wait(int quiet);

int kepler_cmd_serve(KeplerConfig *c, int argc, char **argv) {
    const char *sub = argc > 0 ? argv[0] : "status";
    if (!strcmp(sub, "start")) return kepler_cmd_start(c, argc - 1, argv + 1);
    if (!strcmp(sub, "stop")) {
        if (argc > 1 && argv[1][0]) return kepler_cmd_unload(argv[1]);
        engine_stop_wait(0);
        return 0;
    }
    if (!strcmp(sub, "status")) return kepler_cmd_status();
    fprintf(stderr,
            "kepler: unknown serve command '%s'\n"
            "usage: kepler serve [start [model]|stop [model]|status]\n", sub);
    return 1;
}

// How long a serve/engine process gets to finish its request (or model load)
// and release the GPU after SIGTERM. Only a wedged process is force-killed;
// the same env override as the engine keeps shutdown predictable.
static int stop_grace_ms(void) {
    int sec = 30;
    const char *v = getenv("KLLM_ENGINE_STOP_GRACE_SEC");
    if (v && *v) {
        char *end = NULL;
        long x = strtol(v, &end, 10);
        if (end != v && x >= 1 && x <= 600) sec = (int)x;
    }
    return sec * 1000;
}

static int wait_exit_ms(pid_t pid, int ms) {
    for (int i = 0; i < ms / 100 && alive(pid); i++) usleep(100 * 1000);
    return !alive(pid);
}

static void kill_engine_child(const char *path, const Run *r, void *ctx) {
    (void)ctx;
    if (strcmp(r->owner, "engine")) return;
    if (alive(r->pid)) {
        kill(r->pid, SIGTERM);
        if (!wait_exit_ms(r->pid, stop_grace_ms())) {
            fprintf(stderr, "kepler: backend pid %d did not stop; forcing\n", r->pid);
            kill(r->pid, SIGKILL);
        }
    }
    unlink(path);
}

static int engine_stop_wait(int quiet) {
    Run r;
    if (!engine_running(&r)) { if (!quiet) puts("engine is not running"); return 0; }
    kill(r.pid, SIGTERM);
    // The engine itself waits up to the backend grace period before exiting.
    if (!wait_exit_ms(r.pid, stop_grace_ms() + 5000)) {
        fprintf(stderr, "kepler: engine pid %d did not stop; forcing\n", r.pid);
        kill(r.pid, SIGKILL);
    }
    char p[600];
    engine_path(p, sizeof p);
    unlink(p);
    // The engine may have been killed before it could unload its child.
    for_each_run(kill_engine_child, NULL);
    if (!quiet) printf("stopped engine (pid %d)\n", r.pid);
    return 1;
}

static void stop_one(const char *name) {
    char path[1200];
    run_path(name, path, sizeof path);
    Run r;
    if (run_load(path, &r)) { fprintf(stderr, "kepler: no instance '%s'\n", name); return; }
    if (alive(r.pid)) {
        kill(r.pid, SIGTERM);
        if (!wait_exit_ms(r.pid, stop_grace_ms())) {
            fprintf(stderr, "kepler: %s pid %d did not stop; forcing\n", r.name, r.pid);
            kill(r.pid, SIGKILL);
        }
        printf("stopped %s (pid %d)\n", r.name, r.pid);
    } else {
        printf("%s was not running\n", r.name);
    }
    unlink(path);
}

static void stop_all_cb(const char *path, const Run *r, void *ctx) {
    (void)ctx;
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    char nm[256];
    snprintf(nm, sizeof nm, "%s", base);
    size_t l = strlen(nm);
    if (l >= 5) nm[l - 5] = 0;
    stop_one(nm);
}

static void stop_all_runs(void) {
    for_each_run(stop_all_cb, NULL);
}


static void tail_log(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[400], last[3][400] = {{0}};
    int k = 0;
    while (fgets(line, sizeof line, f)) { snprintf(last[k % 3], sizeof last[0], "%s", line); k++; }
    fclose(f);
    for (int j = 0; j < 3; j++) if (last[j][0]) fputs(last[j], stderr);
}

static int valid_device_list(const char *s) {
    if (!s || !*s) return 0;
    const char *p = s;
    for (;;) {
        if (*p < '0' || *p > '9') return 0;
        const char *d = p;
        while (*p >= '0' && *p <= '9') p++;
        if (p - d > 4) return 0;
        long v = strtol(d, NULL, 10);
        if (v < 0 || v > 1023) return 0;
        if (*p == ',') {
            p++;
            if (!*p) return 0;
            continue;
        }
        return *p == 0;
    }
}

int kepler_cmd_start(KeplerConfig *c, int argc, char **argv) {
    int fg = 0, idle = 300, port = c->port, ctx = c->ctx, workers = 0, max_models = 0;
    const char *model_arg = NULL, *host = NULL, *devices = NULL;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--idle") && i + 1 < argc) idle = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--workers") && i + 1 < argc) {
            char *e = NULL;
            long v = strtol(argv[++i], &e, 10);
            if (e == argv[i] || *e || v < 1 || v > 8) {
                fprintf(stderr, "kepler: --workers must be 1..8\n");
                return 1;
            }
            workers = (int)v;
        }
        else if (!strcmp(argv[i], "--max-models") && i + 1 < argc) {
            char *e = NULL;
            long v = strtol(argv[++i], &e, 10);
            if (e == argv[i] || *e || v < 1 || v > 4) {
                fprintf(stderr, "kepler: --max-models must be 1..4\n");
                return 1;
            }
            max_models = (int)v;
        }
        else if (!strcmp(argv[i], "--devices") && i + 1 < argc) {
            devices = argv[++i];
            if (!valid_device_list(devices)) {
                fprintf(stderr, "kepler: --devices must be a comma-separated CUDA device list\n");
                return 1;
            }
        }
        else if (!strcmp(argv[i], "--foreground") || !strcmp(argv[i], "-f")) fg = 1;
        else if (!strcmp(argv[i], "--config") && i + 1 < argc) i++;
        else if (argv[i][0] != '-') {
            if (model_arg) { fprintf(stderr, "kepler: only one model may be named\n"); return 1; }
            model_arg = argv[i];
        } else { fprintf(stderr, "kepler: unknown option %s\n", argv[i]); return 1; }
    }
    if (fg && model_arg) {
        fprintf(stderr, "kepler: --foreground cannot preload a model; start the engine, "
                        "then use `kepler serve start <model>`\n");
        return 1;
    }

    Run er;
    if (engine_running(&er)) {
        printf("engine already running: pid=%d http://127.0.0.1:%d\n", er.pid, er.port);
    } else {
        if (!ku_port_free(port)) {
            fprintf(stderr,
                "kepler: port %d is busy; the engine keeps a stable address for API clients,\n"
                "        so it will not drift to another port. Pass --port N (for example\n"
                "        `kepler serve start --port 11436`) or stop whatever holds %d.\n", port, port);
            return 1;
        }

        char binpath[4200], port_s[16], ctx_s[16], idle_s[16], workers_s[16], maxm_s[16];
        kepler_sibling_bin("engine", binpath, sizeof binpath);
        snprintf(port_s, sizeof port_s, "%d", port);
        snprintf(ctx_s, sizeof ctx_s, "%d", ctx);
        snprintf(idle_s, sizeof idle_s, "%d", idle);
        snprintf(workers_s, sizeof workers_s, "%d", workers);
        snprintf(maxm_s, sizeof maxm_s, "%d", max_models);

        runs_dir(g_dir, sizeof g_dir);
        kl_mkdir_p(g_dir);
        char log[700];
        snprintf(log, sizeof log, "%s/engine.log", g_dir);

        char *args[20];
        int na = 0;
        args[na++] = binpath;
        args[na++] = "--port"; args[na++] = port_s;
        args[na++] = "--ctx"; args[na++] = ctx_s;
        args[na++] = "--idle"; args[na++] = idle_s;
        if (host) { args[na++] = "--host"; args[na++] = (char *)host; }
        if (workers > 0) { args[na++] = "--workers"; args[na++] = workers_s; }
        if (devices) { args[na++] = "--devices"; args[na++] = (char *)devices; }
        if (max_models > 0) { args[na++] = "--max-models"; args[na++] = maxm_s; }
        args[na] = NULL;
        if (fg) {
            execv(binpath, args);
            perror(binpath);
            return 1;
        }

        pid_t pid = fork();
        if (pid < 0) { perror("fork"); return 1; }
        if (pid == 0) {
            setsid();
            int fd = open(log, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); if (fd > 2) close(fd); }
            execv(binpath, args);
            _exit(127);
        }

        int started = 0;
        for (int i = 0; i < 80 && alive(pid); i++) {
            usleep(100 * 1000);
            if (engine_running(&er)) { started = 1; break; }
        }
        if (!started) {
            fprintf(stderr, "kepler: engine failed to start\n");
            tail_log(log);
            fprintf(stderr, "(full log: %s)\n", log);
            return 1;
        }
        printf("engine started  pid=%d  http://127.0.0.1:%d\n", er.pid, er.port);
        printf("log:  %s\n", log);
        printf("stop: kepler serve stop\n");
    }

    if (model_arg && *model_arg) {
        printf("loading %s ...\n", model_arg);
        fflush(stdout);
        return serve_load_model(er.port, model_arg);
    }
    return 0;
}

static void ps_json_cb(const char *path, const Run *r, void *ctx) {
    (void)path;
    int *first = ctx;
    printf("%s{\"name\":\"%s\",\"model\":\"%s\",\"pid\":%d,\"port\":%d,"
           "\"status\":\"%s\",\"owner\":\"%s\"}",
           *first ? "" : ",", r->name, r->model, r->pid, r->port,
           alive(r->pid) ? "running" : "stale", r->owner);
    *first = 0;
}

int kepler_cmd_ps(void) {
    runs_dir(g_dir, sizeof g_dir);
    Run er;
    if (g_json) {
        int have_engine = engine_running(&er);
        printf("{\"engine\":");
        if (have_engine)
            printf("{\"pid\":%d,\"port\":%d,\"status\":\"running\"}", er.pid, er.port);
        else
            printf("null");
        printf(",\"models\":[");
        int first = 1;
        for_each_run(ps_json_cb, &first);
        Slot sv[64];
        char se[256];
        int ns = slot_list(sv, 64, 1, se, sizeof se);
        long long tw = 0, tv = 0;
        printf("],\"slots\":[");
        for (int i = 0; i < ns; i++) {
            printf("%s{\"id\":\"%s\",\"modality\":\"%s\",\"pid\":%d,"
                   "\"backend\":\"%s\",\"caps\":\"%s\",\"file\":\"%s\","
                   "\"weights_mb\":%lld,\"ram_mb\":%lld,\"vram_mb\":%lld,"
                   "\"rss_mb\":%lld,\"load_ms\":%lld}",
                   i ? "," : "", sv[i].id, sv[i].modality, sv[i].pid,
                   sv[i].backend, sv[i].caps, sv[i].file,
                   sv[i].weights_mb, sv[i].ram_mb, sv[i].vram_mb,
                   slot_rss_mb(sv[i].pid), sv[i].load_ms);
            tw += sv[i].weights_mb;
            tv += sv[i].vram_mb;
        }
        printf("],\"slots_total\":{\"weights_mb\":%lld,\"vram_mb\":%lld},"
               "\"slots_ok\":%s}\n", tw, tv, ns >= 0 ? "true" : "false");
        return 0;
    }
    printf("%-28s %-8s %-6s %s\n", "NAME", "PID", "PORT", "STATUS");
    if (engine_running(&er)) {
        printf("%-28s %-8d %-6d %s\n", "engine", er.pid, er.port, "running");
        printf("    log:   %s/engine.log\n", g_dir);
    }
    DIR *d = opendir(g_dir);
    int n = 0;
    if (d) { closedir(d); n = list_runs(); }
    Slot sv[64];
    char se[256];
    int ns = slot_list(sv, 64, 1, se, sizeof se);
    if (!n && ns <= 0 && !engine_running(&er)) printf("(nothing is running)\n");
    if (ns < 0) {
        printf("slots: %s\n", se);
    } else if (ns > 0) {
        printf("\n%-26s %-8s %-7s %8s %8s %8s %-7s %s\n",
               "SLOT", "MODALITY", "PID", "WEIGHTS", "VRAM", "RSS", "BACKEND", "MODEL");
        long long tw = 0, tv = 0;
        for (int i = 0; i < ns; i++) {
            const char *b = strrchr(sv[i].file, '/');
            printf("%-26s %-8s %-7d %5lld MB %5lld MB %5lld MB %-7s %s\n",
                   sv[i].id, sv[i].modality, sv[i].pid, sv[i].weights_mb,
                   sv[i].vram_mb, slot_rss_mb(sv[i].pid), sv[i].backend,
                   b ? b + 1 : sv[i].file);
            tw += sv[i].weights_mb;
            tv += sv[i].vram_mb;
        }
        printf("slots: %d  weights %lld MB  vram %lld MB\n", ns, tw, tv);
    }
    return 0;
}

typedef struct { char name[256]; int pid, port, is_engine; } StopItem;

typedef struct { StopItem *it; int n, max; } StopCollect;

static void collect_stop_cb(const char *path, const Run *r, void *ctx) {
    (void)path;
    StopCollect *sc = ctx;
    if (sc->n >= sc->max || !alive(r->pid)) return;
    StopItem *it = &sc->it[sc->n++];
    snprintf(it->name, sizeof it->name, "%s", r->name);
    it->pid = r->pid;
    it->port = r->port;
    it->is_engine = 0;
}

static int collect_stop_items(StopItem *it, int max) {
    int n = 0;
    Run er;
    if (engine_running(&er) && n < max) {
        snprintf(it[n].name, sizeof it[n].name, "engine");
        it[n].pid = er.pid;
        it[n].port = er.port;
        it[n].is_engine = 1;
        n++;
    }
    StopCollect sc = { it, n, max };
    for_each_run(collect_stop_cb, &sc);
    return sc.n;
}

static void stop_item(const StopItem *it) {
    if (it->is_engine) { engine_stop_wait(0); return; }
    stop_one(it->name);
}

int kepler_cmd_stop(const char *name) {
    runs_dir(g_dir, sizeof g_dir);
    kl_mkdir_p(g_dir);

    if (name && *name) {
        if (!strcmp(name, "engine")) { engine_stop_wait(0); return 0; }
        if (!strcmp(name, "all")) {
            engine_stop_wait(1);
            stop_all_runs();
            return 0;
        }
        stop_one(name);
        return 0;
    }

    StopItem items[64];
    int n = collect_stop_items(items, 64);
    if (!n) { printf("nothing is running\n"); return 0; }

    for (int i = 0; i < n; i++)
        printf("  %2d) %-28s pid=%-7d port=%-6d%s\n", i + 1, items[i].name,
               items[i].pid, items[i].port, items[i].is_engine ? "  (engine)" : "");
    if (!isatty(fileno(stdin))) {
        printf("pick with `kepler stop <name>`, `kepler stop all` or `kepler stop engine`\n");
        return 0;
    }
    printf("stop which? [1-%d, a=all, q=cancel]: ", n);
    fflush(stdout);
    char line[64];
    if (!fgets(line, sizeof line, stdin)) return 0;
    char *t = line;
    while (*t && isspace((unsigned char)*t)) t++;
    if (*t == 'q' || *t == 'Q' || !*t) return 0;
    if (*t == 'a' || *t == 'A') {
        engine_stop_wait(0);
        stop_all_runs();
        return 0;
    }
    int k = atoi(t);
    if (k < 1 || k > n) { fprintf(stderr, "kepler: bad choice\n"); return 1; }
    stop_item(&items[k - 1]);
    return 0;
}

