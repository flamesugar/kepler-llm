// kepler.c — one command to run, list and stop models.
//
//   kepler list                 models found in [model].dir
//   kepler info [model]         VRAM plan: weights / kv / state / scratch
//   kepler run [model]          start the server (INTERACTIVE picker if tty)
//   kepler run [model] --chat   open the terminal chat instead
//   kepler ps                   running instances + loaded model slots
//   kepler stop <name|all>      stop one or every instance
//   kepler config [init|set k v|path]
//   kepler sessions [list|export|delete]   saved chat journals
//
// Instances are tracked in ~/.local/share/kepler/runs/<name>.json and logs
// live next to them.
#define _GNU_SOURCE
#include "config.h"
#include "gpu.h"
#include "qfmt.h"
#include "slots.h"
#include "sessions_cli.h"
#include "debug_cli.h"
#include "vision_find.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static char g_exe[4096];
static char g_dir[512];
static int g_json;

static const char *home(void) { const char *h = getenv("HOME"); return h && *h ? h : "."; }

static void help(FILE *f) {
    fprintf(f,
"kepler — inference manager for kepler-llm\n"
"\n"
"usage: kepler <command> [model] [options]\n"
"\n"
"  list                     model names in the configured directory\n"
"  models [filter]          models with arch, params and context\n"
"  pull   [name|url]        download a GGUF model (resume + GGUF check)\n"
"  info   [model]           memory plan (weights / kv / state / scratch)\n"
"  benchmark [model]        prefill/decode table at 128/512/2048/4096 tokens\n"
"  doctor [model]           host/device diagnostics: CPU threads, VRAM, ctx fit, backend\n"
"  run    [model]           start one model server (picker on a tty)\n"
"  chat   [model]           interactive terminal chat (chat/agent/plan modes)\n"
"  start  [options]         start the resident engine (loads models on demand)\n"
"  sessions [list|export|delete]  saved chat journals (newest first)\n"
"  debug  paths|config|agents  resolved paths, effective config, agent modes\n"
"  ps                       what is running: engine, servers, model slots\n"
"  stop   [name|all|engine] stop one model, the engine, or everything\n"
"  config [show|init|set k v|path]\n"
"  help                     this text\n"
"\n"
"run options:\n"
"  -m, --model PATH   --port N   --ctx N|auto   --chat   --foreground   --force\n"
"  --n-gpu-layers N, -ngl N   last N layers on GPU (0=CPU, default auto)\n"
"  --place P   device layout: auto|voice_gpu|voice_cpu|llm_cpu|sequential\n"
"\n"
"chat options (after `kepler chat`):\n"
"  --mode chat|agent|plan   --allow-tools   --auto   --max-steps N   -n N\n"
"  -p \"prompt\" -q           one answer instead of a REPL (add -f json)\n"
"  --settings (edit ~/.config/kepler/chat.conf; no model needed)\n"
"\n"
"start options:\n"
"  --port N   --ctx N   --idle SEC   --foreground, -f\n"
"\n"
"benchmark options:\n"
"  --ctx N   --gen N   --prompts 128,512,2048,4096\n"
"\n"
"pull options:\n"
"  --dir DIR   --out FILE   --force   --dry-run   --list\n"
"  names: qwen3.5-0.8b, qwen3.5-2b, qwen3.5-4b; or hf:owner/repo/file.gguf;\n"
"  or a direct https:// URL. Files are saved to [model].dir (~/models).\n"
"\n"
"global options:\n"
"  --device N   CUDA device index (same as KLLM_DEVICE, default 0)\n"
"  --json       machine-readable output where supported\n"
"\n"
"engine: keeps the configured port open (default 11435, since Ollama owns\n"
"11434) and loads the model named in the first API request. One model is\n"
"resident at a time; it is unloaded after --idle seconds (default 300) or\n"
"when another model is requested. `kepler stop` without arguments lists\n"
"what is running and lets you pick a number.\n");
}

static void usage(void) { help(stderr); }

// ------------------------------------------------------------ model lookup

typedef struct { char name[256]; char path[1024]; unsigned long long size; } Model;
static Model g_models[256];
static int g_nmodels;

static int cmp_model(const void *a, const void *b) {
    return strcmp(((const Model *)a)->name, ((const Model *)b)->name);
}

static void scan_models(const KeplerConfig *c) {
    g_nmodels = 0;
    DIR *d = opendir(c->model_dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) && g_nmodels < 256) {
        size_t n = strlen(e->d_name);
        if (n < 6 || strcmp(e->d_name + n - 5, ".gguf")) continue;
        Model *m = &g_models[g_nmodels++];
        snprintf(m->name, sizeof m->name, "%s", e->d_name);
        snprintf(m->path, sizeof m->path, "%s/%s", c->model_dir, e->d_name);
        m->name[n - 5] = 0;
        struct stat st;
        m->size = stat(m->path, &st) == 0 ? (unsigned long long)st.st_size : 0;
    }
    closedir(d);
    qsort(g_models, (size_t)g_nmodels, sizeof(Model), cmp_model);
}

static int ci_contains(const char *hay, const char *needle) {
    if (!*needle) return 1;
    size_t nl = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nl && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nl) return 1;
    }
    return 0;
}

static void print_models(const KeplerConfig *c) {
    scan_models(c);
    if (g_json) {
        printf("{\"dir\":\"%s\",\"models\":[", c->model_dir);
        for (int i = 0; i < g_nmodels; i++)
            printf("%s{\"name\":\"%s\",\"path\":\"%s\",\"size\":%llu}",
                   i ? "," : "", g_models[i].name, g_models[i].path, g_models[i].size);
        printf("]}\n");
        return;
    }
    if (!g_nmodels) {
        printf("no *.gguf in %s\n", c->model_dir);
        return;
    }
    printf("models in %s:\n", c->model_dir);
    for (int i = 0; i < g_nmodels; i++)
        printf("  %2d) %s\n", i + 1, g_models[i].name);
}

static void human_size(unsigned long long n, char *out, size_t cap) {
    if (n >= 1000000000ULL) snprintf(out, cap, "%.1f GiB", n / 1073741824.0);
    else if (n >= 1000000ULL) snprintf(out, cap, "%.0f MiB", n / 1048576.0);
    else snprintf(out, cap, "%llu B", n);
}

// `kepler models` — like `list`, plus the metadata scripted callers need:
// architecture, context window, layer and embedding counts from the GGUF
// header only (kc_plan_meta does not load weights).
static int cmd_models(const KeplerConfig *c, const char *filter) {
    scan_models(c);
    if (g_json) {
        printf("{\"dir\":\"%s\",\"models\":[", c->model_dir);
        int first = 1;
        for (int i = 0; i < g_nmodels; i++) {
            if (filter && *filter && !ci_contains(g_models[i].name, filter)) continue;
            KcPlan p;
            memset(&p, 0, sizeof p);
            int ok = kc_plan_meta(g_models[i].path, c, &p) == 0;
            char vis[PATH_MAX], why[256];
            int vok = ok && p.supported &&
                      vision_find_for_model(g_models[i].path, p.n_embd, NULL,
                                            vis, sizeof vis, why, sizeof why) == 0;
            printf("%s{\"name\":\"%s\",\"path\":\"%s\",\"size\":%llu,"
                   "\"arch\":\"%s\",\"ctx\":%d,\"layers\":%d,\"embd\":%d,"
                   "\"supported\":%s,\"vision\":",
                   first ? "" : ",", g_models[i].name, g_models[i].path,
                   g_models[i].size, ok ? p.arch : "", ok ? p.ctx_train : 0,
                   ok ? p.n_layer_all : 0, ok ? p.n_embd : 0,
                   ok && p.supported ? "true" : "false");
            if (vok) printf("\"%s\"", vis);
            else fputs("null", stdout);
            fputc('}', stdout);
            first = 0;
        }
        printf("]}\n");
        return 0;
    }
    if (!g_nmodels) {
        printf("no *.gguf in %s\n", c->model_dir);
        return 0;
    }
    printf("models in %s:\n", c->model_dir);
    printf("  %-44s %9s  %-14s %6s %6s %6s %7s\n", "NAME", "SIZE", "ARCH", "CTX",
           "LAYERS", "EMBED", "VISION");
    int shown = 0;
    for (int i = 0; i < g_nmodels; i++) {
        if (filter && *filter && !ci_contains(g_models[i].name, filter)) continue;
        KcPlan p;
        memset(&p, 0, sizeof p);
        int ok = kc_plan_meta(g_models[i].path, c, &p) == 0;
        char sz[32];
        human_size(g_models[i].size, sz, sizeof sz);
        char vis[PATH_MAX], why[256];
        int vok = ok && p.supported &&
                  vision_find_for_model(g_models[i].path, p.n_embd, NULL,
                                        vis, sizeof vis, why, sizeof why) == 0;
        printf("  %-44s %9s  %-14s %6d %6d %6d %7s\n", g_models[i].name, sz,
               ok && p.arch[0] ? p.arch : "-", ok ? p.ctx_train : 0,
               ok ? p.n_layer_all : 0, ok ? p.n_embd : 0, vok ? "yes" : "-");
        shown++;
    }
    if (!shown) printf("  (nothing matches '%s')\n", filter);
    return 0;
}

// Returns a malloc'd absolute path or NULL.
static char *resolve_model(const KeplerConfig *c, const char *arg, int pick) {
    scan_models(c);
    if (arg && strchr(arg, '/')) {
        if (access(arg, R_OK) == 0) return strdup(arg);
        fprintf(stderr, "kepler: no such file: %s\n", arg);
        return NULL;
    }
    if (!arg) {
        if (c->model[0] && access(c->model, R_OK) == 0) return strdup(c->model);
        if (c->model[0]) {
            for (int i = 0; i < g_nmodels; i++)
                if (!strcmp(g_models[i].name, c->model)) return strdup(g_models[i].path);
        }
    }
    if (arg && *arg) {
        int hits = 0, first = -1;
        for (int i = 0; i < g_nmodels; i++) {
            if (ci_contains(g_models[i].name, arg)) { hits++; if (first < 0) first = i; }
        }
        if (hits == 1) return strdup(g_models[first].path);
        if (hits > 1) {
            printf("'%s' matches %d models:\n", arg, hits);
            for (int i = 0; i < g_nmodels; i++)
                if (ci_contains(g_models[i].name, arg)) printf("  %s\n", g_models[i].name);
            return NULL;
        }
        fprintf(stderr, "kepler: no model matches '%s' (try `kepler list`)\n", arg);
        return NULL;
    }
    if (!pick) return NULL;
    if (!g_nmodels) { fprintf(stderr, "kepler: no models in %s\n", c->model_dir); return NULL; }
    print_models(c);
    if (!isatty(fileno(stdin))) {
        fprintf(stderr, "kepler: model argument required when stdin is not a tty\n");
        return NULL;
    }
    printf("pick a model [1-%d, q to cancel]: ", g_nmodels);
    fflush(stdout);
    char line[32];
    if (!fgets(line, sizeof line, stdin)) return NULL;
    char *t = line;
    while (*t && isspace((unsigned char)*t)) t++;
    if (*t == 'q' || *t == 'Q' || !*t) return NULL;
    int k = atoi(t);
    if (k < 1 || k > g_nmodels) { fprintf(stderr, "kepler: bad choice\n"); return NULL; }
    return strdup(g_models[k - 1].path);
}

static void base_name(const char *path, char *out, size_t cap) {
    const char *b = strrchr(path, '/');
    snprintf(out, cap, "%s", b ? b + 1 : path);
    char *dot = strrchr(out, '.');
    if (dot && !strcmp(dot, ".gguf")) *dot = 0;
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
    snprintf(out, cap, "%s/.local/share/kepler/runs", home());
}

static void mkdir_p(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') { *p = 0; mkdir(tmp, 0755); *p = '/'; }
    }
    mkdir(tmp, 0755);
}

static int run_path(const char *name, char *out, size_t cap) {
    snprintf(out, cap, "%s/%s.json", g_dir, name);
    return 0;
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

static int port_free(int port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return 0;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((unsigned short)port);
    int free_ = bind(s, (struct sockaddr *)&a, sizeof a) == 0;
    close(s);
    return free_;
}

static int pick_port(int start) {
    for (int p = start; p < start + 200; p++)
        if (port_free(p)) return p;
    return -1;
}

static int list_runs(void) {
    DIR *d = opendir(g_dir);
    if (!d) return 0;
    struct dirent *e;
    int n = 0;
    while ((e = readdir(d))) {
        size_t l = strlen(e->d_name);
        if (l < 6 || strcmp(e->d_name + l - 5, ".json")) continue;
        char path[1200];
        snprintf(path, sizeof path, "%s/%s", g_dir, e->d_name);
        Run r;
        if (run_load(path, &r)) continue;
        printf("%-28s %-8d %-6d %s\n", r.name, r.pid, r.port,
               alive(r.pid) ? "running" : "stale");
        printf("    model: %s\n    log:   %s\n", r.model, r.log);
        n++;
    }
    closedir(d);
    return n;
}

// ------------------------------------------------------------ commands

static int cmd_info(const KeplerConfig *c0, const char *arg) {
    KeplerConfig cbuf = *c0;
    const char *ge = getenv("KLLM_GPU_LAYERS");
    if (ge && *ge) cbuf.n_gpu_layers = atoi(ge);
    const KeplerConfig *c = &cbuf;
    char *path = resolve_model(c, arg, arg == NULL && isatty(fileno(stdin)));
    if (!path) return 1;
    if (cbuf.ctx <= 0) {
        cbuf.ctx = 0;
        kc_ctx_auto(path, &cbuf);
    }
    KcPlan pl;
    if (kc_plan(path, c, &pl)) {
        fprintf(stderr, "kepler: cannot read %s\n", path);
        free(path);
        return 1;
    }
    char vis[PATH_MAX], whyv[256];
    int vok = pl.supported &&
              vision_find_for_model(path, pl.n_embd, NULL, vis, sizeof vis,
                                    whyv, sizeof whyv) == 0;
    if (g_json) {
        char vjson[PATH_MAX + 8];
        if (vok) snprintf(vjson, sizeof vjson, "\"%s\"", vis);
        else snprintf(vjson, sizeof vjson, "null");
        printf("{\"model\":\"%s\",\"arch\":\"%s\",\"supported\":%s,"
               "\"layers\":%d,\"layers_attn\":%d,\"layers_recurrent\":%d,"
               "\"n_embd\":%d,\"n_ff\":%d,\"n_vocab\":%d,"
               "\"ctx\":%d,\"ctx_train\":%d,\"ctx_max_fit\":%d,"
               "\"file_bytes\":%llu,\"weights_bytes\":%llu,"
               "\"kv_bytes\":%llu,\"kv_elem\":%d,\"state_bytes\":%llu,"
               "\"compute_bytes\":%llu,\"reserve_bytes\":%llu,"
               "\"gpu_bytes\":%llu,\"device_total_bytes\":%llu,"
               "\"device_free_bytes\":%llu,\"fits\":%s,\"cpu_only\":%s,"
               "\"vision\":%s}\n",
               pl.path, pl.arch, pl.supported ? "true" : "false",
               pl.n_layer, pl.n_layer_full, pl.n_layer_recr,
               pl.n_embd, pl.n_ff, pl.n_vocab,
               c->ctx, pl.ctx_train, pl.ctx_max_fit,
               pl.file_bytes, pl.weight_bytes,
               pl.kv_bytes, pl.kv_elem, pl.state_bytes, pl.compute_bytes, pl.reserve_bytes,
               pl.gpu_bytes, pl.budget_bytes, pl.free_bytes, pl.fits ? "true" : "false",
               pl.cpu_only ? "true" : "false",
               vjson);
    } else {
        kc_plan_print(stdout, &pl, c);
        if (vok) printf("  vision:   %s\n", vis);
        else printf("  vision:   none (%s)\n", whyv[0] ? whyv : "images unavailable");
    }
    free(path);
    return 0;
}

// Every installed CUDA device, with free VRAM and the graph flag on the one
// this process drives. Does not create a context for the others.
static void print_devices(void) {
    int n = gpu_device_count();
    if (n <= 0) {
        printf("  gpu:      NOT DETECTED (%s)\n",
               gpu_last_error()[0] ? gpu_last_error() : "no CUDA device");
        return;
    }
    int active = gpu_device_index();
    for (int i = 0; i < n; i++) {
        char name[128] = {0};
        int sm = 0, nsm = 0;
        unsigned long long total = 0, free_b = 0;
        if (gpu_query_device(i, name, sizeof name, &sm, &nsm, &total)) {
            printf("  gpu:      #%d query failed: %s\n", i, gpu_last_error());
            continue;
        }
        if (i == active) gpu_mem_info(&free_b, &total);
        printf("  gpu:      #%d%s %s sm_%d, %d SM, %.1f GB total",
               i, i == active ? " *" : " ", name, sm, nsm,
               (double)total / 1073741824.0);
        if (i == active)
            printf(", %.1f GB free now, graphs=%d", (double)free_b / 1073741824.0,
                   gpu_graph_supported());
        printf("\n");
    }
    if (n > 1) printf("            (* = KLLM_DEVICE selects the one this process drives)\n");
    if (active < 0)
        printf("  gpu:      the selected device cannot be opened: %s\n",
               gpu_last_error()[0] ? gpu_last_error() : "CUDA init failed");
}

static int cmd_doctor(const KeplerConfig *c0, const char *arg) {
    KeplerConfig kc = *c0;
    const char *ge = getenv("KLLM_GPU_LAYERS");
    if (ge && *ge) kc.n_gpu_layers = atoi(ge);
    char *path = resolve_model(&kc, arg, arg == NULL && isatty(fileno(stdin)));
    if (!path && arg) return 1;      // a model was named but not found
    if (path && kc.ctx <= 0) {
        kc.ctx = 0;
        kc_ctx_auto(path, &kc);
    }
    KcPlan pl;
    int have = path && kc_plan(path, &kc, &pl) == 0;

    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;

    unsigned long long ram_total = 0, ram_avail = 0;
    FILE *mi = fopen("/proc/meminfo", "r");
    if (mi) {
        char key[64];
        unsigned long long val;
        char unit[16];
        while (fscanf(mi, "%63s %llu %15s", key, &val, unit) == 3) {
            if (!strcmp(key, "MemTotal:")) ram_total = val << 10;
            else if (!strcmp(key, "MemAvailable:")) ram_avail = val << 10;
        }
        fclose(mi);
    }

    printf("kepler doctor\n");
    int nthreads = kc.threads > 0 ? kc.threads : 0;
    const char *te = getenv("KLLM_THREADS");
    if (te && *te) nthreads = atoi(te);
    if (nthreads <= 0) nthreads = (int)ncpu;
    printf("  host:     %ld logical cores; CPU path uses up to %d thread%s, %s dots\n",
           ncpu, nthreads, nthreads == 1 ? "" : "s",
           qf_simd_active() ? "SSE4.1/SSSE3" : "scalar");
    if (ram_total) printf("  ram:      %.1f GB total, %.1f GB available\n",
                          (double)ram_total / 1073741824.0, (double)ram_avail / 1073741824.0);
    if (!have) {
        // No model (or an unreadable one): still report the host and the
        // device, which is what people run `doctor` for on a new machine.
        print_devices();
        if (path) {
            fprintf(stderr, "kepler: cannot read %s\n", path);
            free(path);
            return 1;
        }
        printf("  model:    none selected; pass a model for the VRAM plan\n");
        return 0;
    }

    print_devices();

    printf("  model:    %s, %d layers (%d attn + %d recurrent), hidden %d, ffn %d, vocab %d\n",
           pl.arch, pl.n_layer, pl.n_layer_full, pl.n_layer_recr, pl.n_embd, pl.n_ff, pl.n_vocab);
    printf("  weights:  %.1f MB%s\n", (double)pl.weight_bytes / 1048576.0,
           pl.supported ? "" : "   (ARCHITECTURE NOT SUPPORTED)");
    printf("  ctx:      requested %d; model context_length %d%s\n", kc.ctx,
           pl.ctx_train, pl.ctx_train == 262144 ? " (256k)" : "");
    if (pl.ctx_max_fit > 0)
        printf("  fit:      max ctx on this device ~%d tokens (KV alone drives this)\n", pl.ctx_max_fit);
    if (kc.ctx > 0) {
        printf("  kv:       K=%s V=%s, %.1f KB/token, %.1f MB at ctx %d\n", kc.kv_k, kc.kv_v,
               (double)pl.kv_bytes / (double)kc.ctx / 1024.0,
               (double)pl.kv_bytes / 1048576.0, kc.ctx);
    }
    printf("  vram:     %.1f MB needed = weights %.1f + kv %.1f + state %.1f + scratch %.1f + reserve %.1f\n",
           (double)pl.gpu_bytes / 1048576.0,
           (double)(pl.weight_bytes) / 1048576.0,
           (double)pl.kv_bytes / 1048576.0,
           (double)pl.state_bytes / 1048576.0,
           (double)pl.compute_bytes / 1048576.0,
           (double)pl.reserve_bytes / 1048576.0);

    const char *why = pl.cpu_only ? "architecture has no GPU path yet" : kc_backend_cpu(&kc);
    int gpu_by_req = !why && kc.n_gpu_layers != 0;
    int can_autofit = !pl.cpu_only && pl.ctx_max_fit >= 512 && !pl.fits;
    int partial_by_req = kc.n_gpu_layers > 0 && kc.n_gpu_layers < pl.n_layer;
    int will_gpu = gpu_by_req && pl.budget_bytes && (pl.fits || can_autofit || kc.n_gpu_layers < 0 || partial_by_req);
    int kind = 0;
    if (!gpu_by_req) {
        kind = 0;
        printf("  backend:  CPU (%s) -> SLOW\n", why ? why : "n_gpu_layers=0");
    } else if (!pl.budget_bytes) {
        kind = 0;
        printf("  backend:  CPU (no CUDA device found) -> SLOW\n");
    } else if (pl.fits && !partial_by_req) {
        kind = 1;
        printf("  backend:  GPU\n");
    } else if (partial_by_req) {
        kind = 3;
        printf("  backend:  GPU+CPU partial (%d/%d layers on GPU, %d on CPU)\n",
               kc.n_gpu_layers, pl.n_layer, pl.n_layer - kc.n_gpu_layers);
    } else if (!pl.fits && can_autofit) {
        kind = 2;
        printf("  backend:  GPU (auto-fits ctx to ~%d tokens to stay on the GPU)\n", pl.ctx_max_fit);
    } else if (!pl.fits && kc.n_gpu_layers < 0) {
        kind = 3;
        printf("  backend:  GPU+CPU partial (weights exceed VRAM: keeps the largest suffix that fits, "
               "the rest runs on CPU)\n");
    } else if (!pl.fits) {
        kind = 0;
        printf("  backend:  CPU fallback (GPU does NOT fit: %.1f MB needed > %.1f MB device) -> SLOW\n",
               (double)pl.gpu_bytes / 1048576.0, (double)pl.budget_bytes / 1048576.0);
    } else {
        kind = 1;
        printf("  backend:  GPU\n");
    }

    int warn = 0;
    if (!pl.supported) { printf("  WARN:     architecture %s is not supported by this engine\n", pl.arch); warn = 1; }
    if (pl.ctx_train > 0 && kc.ctx > pl.ctx_train) {
        printf("  WARN:     requested ctx %d exceeds model context_length %d\n", kc.ctx, pl.ctx_train); warn = 1;
    }
    if (pl.ctx_max_fit > 0 && kc.ctx > pl.ctx_max_fit && can_autofit) {
        printf("  NOTE:     requested ctx %d > device fit ~%d; will auto-fit to the GPU\n",
               kc.ctx, pl.ctx_max_fit);
    } else if (pl.ctx_max_fit > 0 && kc.ctx > pl.ctx_max_fit) {
        printf("  WARN:     requested ctx %d exceeds device fit ~%d; lower --ctx or use a smaller KV type\n",
               kc.ctx, pl.ctx_max_fit); warn = 1;
    }
    if (!will_gpu && gpu_by_req) {
        printf("  WARN:     GPU requested but not usable; the CPU fallback runs on a single thread (~1 tok/s)\n");
        warn = 1;
    }
    const char *v = kind == 0 ? (warn ? "runs on CPU with warnings" : "runs on CPU")
                  : kind == 3 ? (warn ? "runs on GPU+CPU with warnings" : "runs on GPU+CPU (partial offload)")
                  : (warn ? "runs on GPU with warnings" : "runs on GPU");
    printf("  verdict:  %s\n", v);
    free(path);
    return 0;
}

static int cmd_run(KeplerConfig *c, const char *arg, int argc, char **argv, int force_chat) {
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
            const char *slash = strrchr(g_exe, '/');
            if (slash) snprintf(binpath, sizeof binpath, "%.*s/chat", (int)(slash - g_exe), g_exe);
            else snprintf(binpath, sizeof binpath, "./tools/chat");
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
        path = resolve_model(c, arg, 1);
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
    const char *slash = strrchr(g_exe, '/');
    if (slash) snprintf(binpath, sizeof binpath, "%.*s/%s", (int)(slash - g_exe), g_exe, bin);
    else snprintf(binpath, sizeof binpath, "./tools/%s", bin);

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
    mkdir_p(g_dir);
    char name[256];
    base_name(path, name, sizeof name);
    if (!port_free(port)) {
        int p2 = pick_port(port + 1);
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
        FILE *lf = fopen(r.log, "r");
        if (lf) {
            char line[400], last[3][400] = {{0}};
            int k = 0;
            while (fgets(line, sizeof line, lf)) { snprintf(last[k % 3], sizeof last[0], "%s", line); k++; }
            fclose(lf);
            for (int j = 0; j < 3; j++) if (last[j][0]) fputs(last[j], stderr);
        }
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
    snprintf(out, cap, "%s/.local/share/kepler/engine.json", home());
}

static int engine_running(Run *r) {
    char p[600];
    engine_path(p, sizeof p);
    if (run_load(p, r)) return 0;
    return alive(r->pid);
}

static int engine_stop_wait(int quiet) {
    Run r;
    if (!engine_running(&r)) { if (!quiet) puts("engine is not running"); return 0; }
    kill(r.pid, SIGTERM);
    for (int i = 0; i < 80 && alive(r.pid); i++) usleep(100 * 1000);
    if (alive(r.pid)) kill(r.pid, SIGKILL);
    char p[600];
    engine_path(p, sizeof p);
    unlink(p);
    // The engine may have been killed before it could unload its child.
    DIR *d = opendir(g_dir);
    if (d) {
        struct dirent *e;
        while ((e = readdir(d))) {
            size_t l = strlen(e->d_name);
            if (l < 6 || strcmp(e->d_name + l - 5, ".json")) continue;
            char path[1200];
            snprintf(path, sizeof path, "%s/%s", g_dir, e->d_name);
            Run c;
            if (run_load(path, &c) || strcmp(c.owner, "engine")) continue;
            if (alive(c.pid)) kill(c.pid, SIGKILL);
            unlink(path);
        }
        closedir(d);
    }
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
        for (int i = 0; i < 30 && alive(r.pid); i++) usleep(100 * 1000);
        if (alive(r.pid)) kill(r.pid, SIGKILL);
        printf("stopped %s (pid %d)\n", r.name, r.pid);
    } else {
        printf("%s was not running\n", r.name);
    }
    unlink(path);
}

static void stop_all_runs(void) {
    DIR *d = opendir(g_dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        size_t n = strlen(e->d_name);
        if (n < 6 || strcmp(e->d_name + n - 5, ".json")) continue;
        char nm[256];
        snprintf(nm, sizeof nm, "%s", e->d_name);
        nm[n - 5] = 0;
        stop_one(nm);
    }
    closedir(d);
}

static int spawned_bin(const char *name, char *out, size_t cap) {
    const char *slash = strrchr(g_exe, '/');
    if (slash) snprintf(out, cap, "%.*s/%s", (int)(slash - g_exe), g_exe, name);
    else snprintf(out, cap, "./tools/%s", name);
    return 0;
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

static int cmd_start(KeplerConfig *c, int argc, char **argv) {
    int fg = 0, idle = 300, port = c->port, ctx = c->ctx;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--idle") && i + 1 < argc) idle = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--foreground") || !strcmp(argv[i], "-f")) fg = 1;
        else if (!strcmp(argv[i], "--config") && i + 1 < argc) i++;
        else { fprintf(stderr, "kepler: unknown option %s\n", argv[i]); return 1; }
    }

    Run er;
    if (engine_running(&er)) {
        printf("engine already running: pid=%d http://127.0.0.1:%d\n", er.pid, er.port);
        printf("stop: kepler stop engine\n");
        return 0;
    }

    if (!port_free(port)) {
        fprintf(stderr,
            "kepler: port %d is busy; the engine keeps a stable address for API clients,\n"
            "        so it will not drift to another port. Pass --port N (for example\n"
            "        `kepler start --port 11436`) or stop whatever holds %d.\n", port, port);
        return 1;
    }

    char binpath[4200], port_s[16], ctx_s[16], idle_s[16];
    spawned_bin("engine", binpath, sizeof binpath);
    snprintf(port_s, sizeof port_s, "%d", port);
    snprintf(ctx_s, sizeof ctx_s, "%d", ctx);
    snprintf(idle_s, sizeof idle_s, "%d", idle);

    runs_dir(g_dir, sizeof g_dir);
    mkdir_p(g_dir);
    char log[700];
    snprintf(log, sizeof log, "%s/engine.log", g_dir);

    char *args[] = { binpath, "--port", port_s, "--ctx", ctx_s, "--idle", idle_s, NULL };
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

    for (int i = 0; i < 80 && alive(pid); i++) {
        usleep(100 * 1000);
        if (engine_running(&er)) {
            printf("engine started  pid=%d  http://127.0.0.1:%d\n", er.pid, er.port);
            printf("log:  %s\n", log);
            printf("stop: kepler stop engine\n");
            return 0;
        }
    }
    fprintf(stderr, "kepler: engine failed to start\n");
    tail_log(log);
    fprintf(stderr, "(full log: %s)\n", log);
    return 1;
}

static int cmd_ps(void) {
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
        DIR *jd = opendir(g_dir);
        int first = 1;
        if (jd) {
            struct dirent *e;
            while ((e = readdir(jd))) {
                size_t l = strlen(e->d_name);
                if (l < 6 || strcmp(e->d_name + l - 5, ".json")) continue;
                char jp[1200];
                snprintf(jp, sizeof jp, "%s/%s", g_dir, e->d_name);
                Run r;
                if (run_load(jp, &r)) continue;
                printf("%s{\"name\":\"%s\",\"model\":\"%s\",\"pid\":%d,\"port\":%d,"
                       "\"status\":\"%s\",\"owner\":\"%s\"}",
                       first ? "" : ",", r.name, r.model, r.pid, r.port,
                       alive(r.pid) ? "running" : "stale", r.owner);
                first = 0;
            }
            closedir(jd);
        }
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
    DIR *d = opendir(g_dir);
    if (!d) return n;
    struct dirent *e;
    while ((e = readdir(d)) && n < max) {
        size_t l = strlen(e->d_name);
        if (l < 6 || strcmp(e->d_name + l - 5, ".json")) continue;
        char path[1200];
        snprintf(path, sizeof path, "%s/%s", g_dir, e->d_name);
        Run r;
        if (run_load(path, &r) || !alive(r.pid)) continue;
        snprintf(it[n].name, sizeof it[n].name, "%s", r.name);
        it[n].pid = r.pid;
        it[n].port = r.port;
        it[n].is_engine = 0;
        n++;
    }
    closedir(d);
    return n;
}

static void stop_item(const StopItem *it) {
    if (it->is_engine) { engine_stop_wait(0); return; }
    stop_one(it->name);
}

static int cmd_stop(const char *name) {
    runs_dir(g_dir, sizeof g_dir);
    mkdir_p(g_dir);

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

// ------------------------------------------------------------ pull

typedef struct {
    const char *name, *repo, *file, *note;
    unsigned long long bytes;
} PullModel;

static const PullModel g_pull_models[] = {
    {"qwen3.5-0.8b", "unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf",
     "fits a 2 GB card; recommended", 532517120ULL},
    {"qwen3.5-2b", "unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf",
     "fits a 2 GB card with a small context", 1280835840ULL},
    {"qwen3.5-4b", "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf",
     "needs a bigger card or GPU+CPU offload", 2740937888ULL},
};
#define N_PULL ((int)(sizeof g_pull_models / sizeof g_pull_models[0]))

static void pull_size(unsigned long long b, char *out, size_t cap) {
    if (b >= 1000000000ULL) snprintf(out, cap, "%.1f GB", (double)b / 1e9);
    else snprintf(out, cap, "%.0f MB", (double)b / 1e6);
}

static void pull_list(void) {
    printf("known GGUF models (Q4_K_M):\n");
    for (int i = 0; i < N_PULL; i++) {
        char sz[32];
        pull_size(g_pull_models[i].bytes, sz, sizeof sz);
        printf("  %-14s %8s  %s\n", g_pull_models[i].name, sz, g_pull_models[i].note);
    }
    printf("\nany other file:\n"
           "  kepler pull hf:owner/repo/file.gguf\n"
           "  kepler pull https://example.com/model.gguf\n"
           "\nfiles go to [model].dir (default ~/models); see --dir, --out, --force.\n");
}

// Last path component of a URL, without query or fragment. 0 on failure.
static int pull_basename(const char *url, char *out, size_t cap) {
    const char *end = url + strlen(url);
    const char *q = strpbrk(url, "?#");
    if (q) end = q;
    const char *base = url;
    for (const char *p = url; p < end; p++)
        if (*p == '/') base = p + 1;
    size_t n = (size_t)(end - base);
    if (n == 0 || n >= cap) return -1;
    memcpy(out, base, n);
    out[n] = 0;
    if (!strcmp(out, ".") || !strcmp(out, "..")) return -1;
    return 0;
}

static int pull_have(const char *cmd) {
    const char *path = getenv("PATH");
    if (!path) return 0;
    while (*path) {
        const char *e = strchr(path, ':');
        size_t n = e ? (size_t)(e - path) : strlen(path);
        char buf[1200];
        if (n == 0) {
            snprintf(buf, sizeof buf, "./%s", cmd);
        } else if (n + strlen(cmd) + 2 < sizeof buf) {
            memcpy(buf, path, n);
            buf[n] = '/';
            snprintf(buf + n + 1, sizeof buf - n - 1, "%s", cmd);
        } else {
            buf[0] = 0;
        }
        if (buf[0] && access(buf, X_OK) == 0) return 1;
        if (!e) break;
        path = e + 1;
    }
    return 0;
}

static int pull_fetch(const char *url, const char *part) {
    int tty = isatty(fileno(stderr));
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        if (pull_have("curl")) {
            char *a[16];
            int n = 0;
            a[n++] = "curl";
            a[n++] = "-fL";
            a[n++] = "--retry"; a[n++] = "3";
            a[n++] = "--connect-timeout"; a[n++] = "30";
            if (!strncmp(url, "http", 4)) { a[n++] = "-C"; a[n++] = "-"; }
            a[n++] = tty ? "--progress-bar" : "-sS";
            a[n++] = "-o"; a[n++] = (char *)part;
            a[n++] = (char *)url;
            a[n] = NULL;
            execvp("curl", a);
        } else if (pull_have("wget")) {
            char *a[10];
            int n = 0;
            a[n++] = "wget";
            a[n++] = "-c";
            if (!tty) a[n++] = "-q";
            a[n++] = "-O"; a[n++] = (char *)part;
            a[n++] = (char *)url;
            a[n] = NULL;
            execvp("wget", a);
        }
        fprintf(stderr, "kepler: curl or wget is required to download\n");
        _exit(127);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) < 0) return -1;
    if (!WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

static int pull_is_gguf(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[4];
    size_t n = fread(magic, 1, 4, f);
    fclose(f);
    return n == 4 && !memcmp(magic, "GGUF", 4);
}

static int cmd_pull(const KeplerConfig *c, int argc, char **argv) {
    const char *arg = NULL, *dir = c->model_dir, *out = NULL;
    int force = 0, dry = 0;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--list")) { pull_list(); return 0; }
        if (!strcmp(argv[i], "--force")) { force = 1; continue; }
        if (!strcmp(argv[i], "--dry-run")) { dry = 1; continue; }
        if (!strcmp(argv[i], "--dir") && i + 1 < argc) { dir = argv[++i]; continue; }
        if (!strcmp(argv[i], "--out") && i + 1 < argc) { out = argv[++i]; continue; }
        if (argv[i][0] == '-' && argv[i][1]) {
            fprintf(stderr, "kepler: unknown pull option '%s'\n", argv[i]);
            return 1;
        }
        if (!arg) arg = argv[i];
        else { fprintf(stderr, "kepler: pull takes one model\n"); return 1; }
    }
    if (!arg) { pull_list(); return 0; }

    char url[4096], fname[512];
    unsigned long long expected = 0;
    const PullModel *m = NULL;

    if (!strncmp(arg, "http://", 7) || !strncmp(arg, "https://", 8) ||
        !strncmp(arg, "file://", 7)) {
        snprintf(url, sizeof url, "%s", arg);
        if (pull_basename(arg, fname, sizeof fname)) {
            fprintf(stderr, "kepler: cannot get a file name from that URL\n");
            return 1;
        }
    } else if (!strncmp(arg, "hf:", 3)) {
        const char *p = arg + 3;
        const char *s1 = strchr(p, '/');
        const char *s2 = s1 ? strchr(s1 + 1, '/') : NULL;
        if (!s2 || !s2[1]) {
            fprintf(stderr, "kepler: use hf:owner/repo/file.gguf\n");
            return 1;
        }
        snprintf(url, sizeof url,
                 "https://huggingface.co/%.*s/resolve/main/%s?download=true",
                 (int)(s2 - p), p, s2 + 1);
        if (pull_basename(s2 + 1, fname, sizeof fname)) {
            fprintf(stderr, "kepler: bad file name in '%s'\n", arg);
            return 1;
        }
    } else {
        for (int i = 0; i < N_PULL; i++)
            if (!strcasecmp(arg, g_pull_models[i].name)) { m = &g_pull_models[i]; break; }
        if (!m) {
            fprintf(stderr, "kepler: unknown model '%s'\n\n", arg);
            pull_list();
            return 1;
        }
        snprintf(url, sizeof url,
                 "https://huggingface.co/%s/resolve/main/%s?download=true",
                 m->repo, m->file);
        snprintf(fname, sizeof fname, "%s", m->file);
        expected = m->bytes;
    }

    char d[2048], dest[2048];
    if (!strncmp(dir, "~/", 2)) snprintf(d, sizeof d, "%s/%s", home(), dir + 2);
    else snprintf(d, sizeof d, "%s", dir);
    if (out) {
        if (out[0] == '~' && out[1] == '/')
            snprintf(dest, sizeof dest, "%s/%s", home(), out + 2);
        else if (strchr(out, '/'))
            snprintf(dest, sizeof dest, "%s", out);
        else
            snprintf(dest, sizeof dest, "%s/%s", d, out);
    } else {
        snprintf(dest, sizeof dest, "%s/%s", d, fname);
    }

    struct stat st;
    if (stat(dest, &st) == 0 && S_ISREG(st.st_mode)) {
        if (!force && (!expected || (unsigned long long)st.st_size == expected)) {
            printf("%s already exists (%llu bytes); use --force to download again\n",
                   dest, (unsigned long long)st.st_size);
            return 0;
        }
        if (!force) {
            fprintf(stderr, "kepler: %s has %llu bytes, expected %llu; use --force\n",
                    dest, (unsigned long long)st.st_size, expected);
            return 1;
        }
    }

    if (dry) {
        printf("url:  %s\n", url);
        printf("dest: %s\n", dest);
        if (expected) printf("size: %llu bytes\n", expected);
        return 0;
    }

    mkdir_p(d);
    if (access(d, W_OK) != 0) {
        fprintf(stderr, "kepler: cannot write to %s: %s\n", d, strerror(errno));
        return 1;
    }

    char part[2100];
    snprintf(part, sizeof part, "%s.part", dest);
    if (force) unlink(part);

    if (m) {
        char sz[32];
        pull_size(expected, sz, sizeof sz);
        printf("pulling %s (%s) into %s\n", m->name, sz, d);
    } else {
        printf("pulling %s into %s\n", url, d);
    }

    int rc = pull_fetch(url, part);
    if (rc == 127) {
        fprintf(stderr, "kepler: curl or wget is required to download\n");
        return 1;
    }
    if (rc) {
        fprintf(stderr, "kepler: download failed (exit %d); %.100s kept for resume\n",
                rc, part);
        return 1;
    }
    if (!pull_is_gguf(part)) {
        fprintf(stderr, "kepler: downloaded file is not a GGUF model; removed\n");
        unlink(part);
        return 1;
    }
    if (expected && stat(part, &st) == 0 && (unsigned long long)st.st_size != expected) {
        fprintf(stderr, "kepler: warning: got %llu bytes, the manifest lists %llu\n",
                (unsigned long long)st.st_size, expected);
    }
    if (rename(part, dest) != 0) {
        fprintf(stderr, "kepler: cannot move %s to %s: %s\n", part, dest, strerror(errno));
        return 1;
    }
    unsigned long long got = stat(dest, &st) == 0 ? (unsigned long long)st.st_size : 0;
    if (g_json) {
        printf("{\"path\":\"%s\",\"bytes\":%llu,\"url\":\"%s\"}\n", dest, got, url);
    } else {
        printf("saved %s (%llu bytes)\n", dest, got);
        printf("next: kepler chat %s\n", dest);
    }
    return 0;
}

int main(int argc, char **argv) {
    ssize_t el = readlink("/proc/self/exe", g_exe, sizeof g_exe - 1);
    if (el > 0) g_exe[el] = 0; else snprintf(g_exe, sizeof g_exe, "%s", argv[0]);

    KeplerConfig c;
    kc_defaults(&c);
    kc_load_default(&c);

    // Global options are removed before the subcommand parses its own argv.
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) {
            g_json = 1;
            for (int j = i; j + 1 < argc; j++) argv[j] = argv[j + 1];
            argc--;
            i--;                 // re-examine the argument that moved here
            continue;
        }
        if (!strcmp(argv[i], "--device") && i + 1 < argc) {
            setenv("KLLM_DEVICE", argv[i + 1], 1);
            for (int j = i; j + 2 <= argc; j++) argv[j] = argv[j + 2];
            argc -= 2;
            i--;
        }
    }

    const char *cmd = argc > 1 ? argv[1] : "help";
    if (!strcmp(cmd, "help") || !strcmp(cmd, "--help") || !strcmp(cmd, "-h")) { help(stdout); return 0; }
    if (!strcmp(cmd, "list")) { print_models(&c); return 0; }
    if (!strcmp(cmd, "models")) return cmd_models(&c, argc > 2 ? argv[2] : NULL);
    if (!strcmp(cmd, "debug")) return debug_cmd(argc - 2, argv + 2, &c, g_json);
    if (!strcmp(cmd, "pull")) return cmd_pull(&c, argc - 2, argv + 2);
    if (!strcmp(cmd, "sessions") || !strcmp(cmd, "session"))
        return sessions_cmd(argc - 2, argv + 2, g_json);
    if (!strcmp(cmd, "ps")) return cmd_ps();
    if (!strcmp(cmd, "start")) return cmd_start(&c, argc - 2, argv + 2);
    if (!strcmp(cmd, "stop")) return cmd_stop(argc > 2 ? argv[2] : NULL);
    if (!strcmp(cmd, "doctor") || !strcmp(cmd, "diag")) {
        const char *model = NULL;
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--ctx") && i + 1 < argc) { c.ctx = atoi(argv[++i]); continue; }
            if ((!strcmp(argv[i], "--n-gpu-layers") || !strcmp(argv[i], "-ngl")) && i + 1 < argc) {
                c.n_gpu_layers = atoi(argv[++i]); continue;
            }
            if (argv[i][0] != '-' && !model) model = argv[i];
        }
        return cmd_doctor(&c, model);
    }
    if (!strcmp(cmd, "info")) {
        const char *model = NULL;
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--ctx") && i + 1 < argc) { c.ctx = atoi(argv[++i]); continue; }
            if ((!strcmp(argv[i], "--n-gpu-layers") || !strcmp(argv[i], "-ngl")) && i + 1 < argc) {
                c.n_gpu_layers = atoi(argv[++i]); continue;
            }
            if (argv[i][0] != '-' && !model) model = argv[i];
        }
        return cmd_info(&c, model);
    }
    if (!strcmp(cmd, "benchmark") || !strcmp(cmd, "bench")) {
        const char *model_arg = NULL;
        int mi = -1;
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--model") && i + 1 < argc) {
                model_arg = argv[++i]; mi = -2; continue;   // forwarded as-is
            }
            if (!strcmp(argv[i], "--ctx") || !strcmp(argv[i], "--gen") ||
                !strcmp(argv[i], "--prompts")) { i++; continue; }
            if (argv[i][0] != '-' && !model_arg) { model_arg = argv[i]; mi = i; }
        }
        char *path = resolve_model(&c, model_arg, model_arg == NULL);
        if (!path) return 1;
        char binpath[4200];
        spawned_bin("bench", binpath, sizeof binpath);
        char *args[32];
        int n = 0;
        args[n++] = binpath;
        args[n++] = "--model"; args[n++] = path;
        for (int i = 2; i < argc && n < 30; i++)
            if (i != mi) args[n++] = argv[i];
        args[n] = NULL;
        execv(binpath, args);
        perror(binpath);
        free(path);
        return 1;
    }
    if (!strcmp(cmd, "run") || !strcmp(cmd, "chat")) {
        const char *model = NULL;
        int i = 2;
        if (i < argc && argv[i][0] != '-') { model = argv[i]; i++; }
        for (int j = i; j < argc; j++) {
            if ((!strcmp(argv[j], "-m") || !strcmp(argv[j], "--model")) && j + 1 < argc)
                model = argv[++j];
        }
        return cmd_run(&c, model, argc - i, argv + i, !strcmp(cmd, "chat"));
    }
    if (!strcmp(cmd, "config")) {
        const char *sub = argc > 2 ? argv[2] : NULL;
        if (!sub || !strcmp(sub, "show")) { kc_print(stdout, &c); return 0; }
        if (!strcmp(sub, "path")) { printf("%s\n", kc_path()); return 0; }
        if (!strcmp(sub, "init")) {
            char path[600];
            snprintf(path, sizeof path, "%s", kc_path());
            char dir[600];
            snprintf(dir, sizeof dir, "%s", path);
            char *slash = strrchr(dir, '/');
            if (slash) { *slash = 0; mkdir_p(dir); }
            if (kc_save(&c, path)) return 1;
            printf("wrote %s\n", path);
            return 0;
        }
        if (!strcmp(sub, "set") && argc > 4) {
            if (kc_set(&c, argv[3], argv[4])) { fprintf(stderr, "kepler: unknown key %s\n", argv[3]); return 1; }
            char path[600];
            snprintf(path, sizeof path, "%s", kc_path());
            if (kc_save(&c, path)) return 1;
            printf("%s = %s\n", argv[3], argv[4]);
            return 0;
        }
        fprintf(stderr, "usage: kepler config [init|set <key> <value>|path]\n");
        return 1;
    }
    fprintf(stderr, "kepler: unknown command '%s'\n\n", cmd);
    usage();
    return 1;
}
