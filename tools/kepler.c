// kepler.c — one command to run, list and stop models.
//
//   kepler list                 models found in [model].dir (selected/loaded)
//   kepler use [model]          select the default model for chat and engine
//   kepler unload [model]       unload the resident engine model, keep engine
//   kepler serve start [model]  start the resident engine (optional preload)
//   kepler serve stop [model]   stop the engine, or unload just one model
//   kepler serve status         engine and loaded model state
//   kepler info [model]         VRAM plan: weights / kv / state / scratch
//   kepler run [model]          start the server (INTERACTIVE picker if tty)
//   kepler run [model] --chat   open the terminal chat instead
//   kepler ps                   running instances + loaded model slots
//   kepler stop <name|all>      stop one or every instance
//   kepler config [init|set k v|path]
//   kepler sessions [list|export|delete]   saved chat journals
//   kepler memory [list|search|set|forget|export|import|path]  local memory
//   kepler schedule [list|add|cancel|run|log|next|path]  local reminders
//   kepler queue [list|add|show|cancel|clear|run|path]   persistent tasks
//   kepler daemon               foreground reminders + queue worker loop
//   kepler planner              visual HTML dashboard of schedule + queue
//
// Instances are tracked in ~/.local/share/kepler/runs/<name>.json and logs
// live next to them.
#define _GNU_SOURCE
#include "config.h"
#include "gpu.h"
#include "qfmt.h"
#include "slots.h"
#include "sessions_cli.h"
#include "memory_cli.h"
#include "schedule_cli.h"
#include "queue_cli.h"
#include "chatd_cli.h"
#include "debug_cli.h"
#include "kepler_pull.h"
#include "kepler_voice.h"
#include "kepler_internal.h"
#include "vision_find.h"
#include "model_dir.h"
#include "kl_util.h"
#include "net_util.h"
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
int g_json;

const char *kepler_home(void) { const char *h = getenv("HOME"); return h && *h ? h : "."; }

static void help(FILE *f) {
    fprintf(f,
"kepler — inference manager for kepler-llm\n"
"\n"
"usage: kepler <command> [model] [options]\n"
"\n"
"  list                     models: size, selected default, loaded state\n"
"  use [model]              select the default model (writes kepler.conf)\n"
"  unload [model]           unload the resident model from the engine\n"
"  models [filter]          models with arch, params and context\n"
"  pull   [name|url]        download a GGUF model (resume + GGUF check)\n"
"  voice  [status|list|check|pull]  native ASR/TTS package and readiness\n"
"  info   [model]           memory plan (weights / kv / state / scratch)\n"
"  benchmark [model]        prefill/decode table at 128/512/2048/4096 tokens\n"
"  doctor [model]           host/device diagnostics: CPU threads, VRAM, ctx fit, backend\n"
"  run    [model]           start one model server (picker on a tty)\n"
"  chat   [model]           interactive terminal chat (chat/agent/plan modes)\n"
"  serve  start [model]     start the resident engine (optional model preload)\n"
"  serve  stop [model]      stop the engine, or unload one model (engine stays)\n"
"  serve  status            engine state, loaded model, default model\n"
"  start  [options]         alias for `serve start`\n"
"  sessions [list|export|delete]  saved chat journals (newest first)\n"
"  memory list|search|set|forget|export|import|path  local agent memory\n"
"  schedule list|add|cancel|run|log|next|path  local reminders\n"
"  queue list|add|show|cancel|clear|run|path  persistent task queue\n"
"  daemon [--interval SEC] [--speak]  serve reminders/queue in the foreground\n"
"  chatd  start|stop|restart|status|ask|speak|voice  persistent voice daemon\n"
"  ask    TEXT...            one prompt through the running chatd service\n"
"  planner [--month YYYY-MM] [--out FILE] [--open]  visual HTML dashboard\n"
"  planner --serve [--port N]             interactive loopback planner UI\n"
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
"serve start options:\n"
"  --port N   --host H   --ctx N   --idle SEC   --foreground, -f\n"
"  --workers N   replica backends loaded in parallel (default 1, max 8)\n"
"  --devices L   pin replicas round-robin to CUDA devices, e.g. 0,1,2,3\n"
"  --max-models N   resident models kept in the scheduler pool (default 2, max 4)\n"
"\n"
"benchmark options:\n"
"  --ctx N   --gen N   --prompts 128,512,2048,4096\n"
"\n"
"pull options:\n"
"  --dir DIR   --out FILE   --force   --dry-run   --list\n"
"  names: qwen3.5-0.8b, qwen3.5-2b, qwen3.5-4b (each with its vision\n"
"  mmproj); or hf:owner/repo/file.gguf (also owner/repo/file.gguf); or a\n"
"  Hugging Face file link (blob/ or resolve/) / direct https:// URL.\n"
"  Files are saved to [model].dir (~/models).\n"
"\n"
"global options:\n"
"  --device N   CUDA device index (same as KLLM_DEVICE, default 0)\n"
"  --json       machine-readable output where supported\n"
"\n"
"engine: keeps the configured port open (default 11435, since Ollama owns\n"
"11434) and loads the model named in the first API request (or the default\n"
"selected with `kepler use`). One model is resident at a time; it is unloaded\n"
"after --idle seconds (default 300), by `kepler unload` / `serve stop <model>`\n"
"(engine keeps running), or when another model is requested. `serve stop`\n"
"stops the engine itself. `kepler stop` without arguments lists what is\n"
"running and lets you pick a number.\n");
}

static void usage(void) { help(stderr); }

// ------------------------------------------------------------ model lookup

static ModelEntry g_models[256];
static int g_nmodels;

static void scan_models(const KeplerConfig *c) {
    g_nmodels = model_scan_dir(c->model_dir, g_models, 256);
}

static void human_size(unsigned long long n, char *out, size_t cap);

static int model_selected(const KeplerConfig *c, const ModelEntry *m) {
    if (!c->model[0]) return 0;
    if (!strcmp(c->model, m->path)) return 1;
    char nm[256];
    model_name_of_path(m->path, nm, sizeof nm);
    return !strcmp(c->model, nm);
}

static int model_loaded(const EngineInfo *ei, const ModelEntry *m) {
    if (!ei->running || !ei->model_path[0]) return 0;
    return !strcmp(ei->model_path, m->path) ||
           (ei->model[0] && !strcmp(ei->model, m->name));
}

static void print_models(const KeplerConfig *c) {
    scan_models(c);
    EngineInfo ei;
    memset(&ei, 0, sizeof ei);
    kepler_engine_info(&ei);
    if (g_json) {
        printf("{\"dir\":\"%s\",\"models\":[", c->model_dir);
        for (int i = 0; i < g_nmodels; i++) {
            int sel = model_selected(c, &g_models[i]);
            int loaded = model_loaded(&ei, &g_models[i]);
            printf("%s{\"name\":\"%s\",\"path\":\"%s\",\"size\":%llu,"
                   "\"selected\":%s,\"loaded\":%s}",
                   i ? "," : "", g_models[i].name, g_models[i].path, g_models[i].size,
                   sel ? "true" : "false", loaded ? "true" : "false");
        }
        printf("]}\n");
        return;
    }
    if (!g_nmodels) {
        printf("no *.gguf in %s\n", c->model_dir);
        return;
    }
    printf("models in %s:\n", c->model_dir);
    for (int i = 0; i < g_nmodels; i++) {
        int sel = model_selected(c, &g_models[i]);
        int loaded = model_loaded(&ei, &g_models[i]);
        char sz[32], flags[80] = "";
        size_t fl = 0;
        human_size(g_models[i].size, sz, sizeof sz);
        if (sel) fl += (size_t)snprintf(flags + fl, sizeof flags - fl, "  selected");
        if (loaded)
            fl += (size_t)snprintf(flags + fl, sizeof flags - fl, "  %s",
                                   !strcmp(ei.state, "loading") ? "loading" : "loaded");
        printf("  %2d) %c %-42s %9s%s\n", i + 1, sel ? '*' : ' ',
               g_models[i].name, sz, flags);
    }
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
            if (filter && *filter && !kl_ci_contains(g_models[i].name, filter)) continue;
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
        if (filter && *filter && !kl_ci_contains(g_models[i].name, filter)) continue;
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
char *kepler_resolve_model(const KeplerConfig *c, const char *arg, int pick) {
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
            if (kl_ci_contains(g_models[i].name, arg)) { hits++; if (first < 0) first = i; }
        }
        if (hits == 1) return strdup(g_models[first].path);
        if (hits > 1) {
            printf("'%s' matches %d models:\n", arg, hits);
            for (int i = 0; i < g_nmodels; i++)
                if (kl_ci_contains(g_models[i].name, arg)) printf("  %s\n", g_models[i].name);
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

// ------------------------------------------------------------ commands

static int cmd_info(const KeplerConfig *c0, const char *arg) {
    KeplerConfig cbuf = *c0;
    const char *ge = getenv("KLLM_GPU_LAYERS");
    if (ge && *ge) cbuf.n_gpu_layers = atoi(ge);
    const KeplerConfig *c = &cbuf;
    char *path = kepler_resolve_model(c, arg, arg == NULL && isatty(fileno(stdin)));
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
    char *path = kepler_resolve_model(&kc, arg, arg == NULL && isatty(fileno(stdin)));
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

void kepler_sibling_bin(const char *name, char *out, size_t cap) {
    const char *slash = strrchr(g_exe, '/');
    if (slash) snprintf(out, cap, "%.*s/%s", (int)(slash - g_exe), g_exe, name);
    else snprintf(out, cap, "./tools/%s", name);
}

static void json_put_str(const char *s) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') { putchar('\\'); putchar((char)*p); }
        else if (*p == '\n') fputs("\\n", stdout);
        else if (*p == '\t') fputs("\\t", stdout);
        else if (*p < 0x20) printf("\\u%04x", *p);
        else putchar((char)*p);
    }
    putchar('"');
}

static int cmd_use(KeplerConfig *c, const char *arg) {
    if (!arg || !*arg) {
        if (g_json) {
            fputs("{\"model\":", stdout);
            if (c->model[0]) json_put_str(c->model);
            else fputs("null", stdout);
            puts("}");
        } else if (c->model[0]) {
            printf("current model: %s\n", c->model);
        } else {
            printf("no model selected (see `kepler list`, then `kepler use <model>`)\n");
        }
        return 0;
    }
    char *path = kepler_resolve_model(c, arg, 0);
    if (!path) return 1;
    char save[700];
    snprintf(save, sizeof save, "%s", kc_path());
    if (kc_set(c, "model.file", path) || kc_save(c, save)) {
        fprintf(stderr, "kepler: cannot write %s\n", save);
        free(path);
        return 1;
    }
    char name[256];
    model_name_of_path(path, name, sizeof name);
    int eng = kepler_engine_set_default(path);
    if (eng < 0)
        fprintf(stderr, "kepler: engine is running but did not accept the new default\n");
    if (g_json) {
        fputs("{\"selected\":", stdout);
        json_put_str(path);
        fputs(",\"name\":", stdout);
        json_put_str(name);
        fputs(",\"config\":", stdout);
        json_put_str(save);
        printf(",\"engine_updated\":%s}\n", eng > 0 ? "true" : "false");
    } else {
        printf("selected %s\n", name);
        printf("model:  %s\n", path);
        printf("config: %s\n", save);
    }
    free(path);
    return eng < 0 ? 1 : 0;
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
    if (!strcmp(cmd, "use")) return cmd_use(&c, argc > 2 ? argv[2] : NULL);
    if (!strcmp(cmd, "unload")) return kepler_cmd_unload(argc > 2 ? argv[2] : NULL);
    if (!strcmp(cmd, "serve")) return kepler_cmd_serve(&c, argc - 2, argv + 2);
    if (!strcmp(cmd, "debug")) return debug_cmd(argc - 2, argv + 2, &c, g_json);
    if (!strcmp(cmd, "pull")) return kepler_cmd_pull(&c, argc - 2, argv + 2, kepler_home(), g_json);
    if (!strcmp(cmd, "voice")) return voice_cmd(argc - 2, argv + 2, g_json);
    if (!strcmp(cmd, "sessions") || !strcmp(cmd, "session"))
        return sessions_cmd(argc - 2, argv + 2, g_json);
    if (!strcmp(cmd, "memory") || !strcmp(cmd, "mem"))
        return memory_cmd(argc - 2, argv + 2, g_json);
    if (!strcmp(cmd, "schedule") || !strcmp(cmd, "sched"))
        return schedule_cmd(argc - 2, argv + 2, g_json);
    if (!strcmp(cmd, "queue") || !strcmp(cmd, "tasks"))
        return queue_cmd(argc - 2, argv + 2, g_json);
    if (!strcmp(cmd, "daemon"))
        return schedule_daemon_cmd(argc - 2, argv + 2, g_json);
    if (!strcmp(cmd, "chatd"))
        return chatd_cli_cmd(&c, argc - 2, argv + 2, g_json);
    if (!strcmp(cmd, "ask"))
        return kepler_ask_cmd(&c, argc - 2, argv + 2, g_json);
    if (!strcmp(cmd, "planner"))
        return planner_cmd(argc - 2, argv + 2, g_json);
    if (!strcmp(cmd, "ps")) return kepler_cmd_ps();
    if (!strcmp(cmd, "start")) return kepler_cmd_start(&c, argc - 2, argv + 2);
    if (!strcmp(cmd, "stop")) return kepler_cmd_stop(argc > 2 ? argv[2] : NULL);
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
        char *path = kepler_resolve_model(&c, model_arg, model_arg == NULL);
        if (!path) return 1;
        char binpath[4200];
        kepler_sibling_bin("bench", binpath, sizeof binpath);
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
        return kepler_cmd_run(&c, model, argc - i, argv + i, !strcmp(cmd, "chat"));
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
            if (slash) { *slash = 0; kl_mkdir_p(dir); }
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
