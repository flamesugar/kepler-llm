// config.c — kepler.conf parser and a header-only VRAM planner.
#include "config.h"
#include "gpu.h"
#include "kv_fmt.h"
#include "kl_util.h"
#include <ctype.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// ---------------------------------------------------------------- defaults

static const char *home_dir(void) {
    const char *h = getenv("HOME");
    return h && *h ? h : ".";
}

static void copy_str(char *dst, size_t cap, const char *src) {
    if (!cap) return;
    snprintf(dst, cap, "%s", src ? src : "");
}

void kc_defaults(KeplerConfig *c) {
    memset(c, 0, sizeof *c);
    snprintf(c->model_dir, sizeof c->model_dir, "%s/models", home_dir());
    c->model[0] = 0;
    c->ctx = 8192;
    c->n_gpu_layers = -1;
    copy_str(c->backend, sizeof c->backend, "auto");
    copy_str(c->kv_type, sizeof c->kv_type, "q8_0");
    copy_str(c->kv_k, sizeof c->kv_k, "q8_0");
    copy_str(c->kv_v, sizeof c->kv_v, "q8_0");
    c->flash = 1;
    c->threads = 0;
    c->reserve_mb = 0;         // 0 = auto: clamp(5% VRAM, 64, 512) MB
    c->seed = 1234;
    copy_str(c->place, sizeof c->place, "auto");
    c->temp = 0.7f;
    c->top_k = 20;
    c->top_p = 0.8f;
    c->min_p = 0.0f;
    // Qwen's own generation_config.json asks for 1.05; it is what breaks the
    // "**Спасибо за ваше обращение." loop on a 0.8B without penalising normal
    // prose the way llama.cpp's 1.1 default does.
    c->repeat_penalty = 1.05f;
    c->repeat_last = 64;
    c->n_predict = 1024;
    copy_str(c->host, sizeof c->host, "127.0.0.1");
    c->port = 11435;
}

// ---------------------------------------------------------------- helpers

static int parse_bool(const char *v) {
    return !strcmp(v, "1") || !strcmp(v, "on") || !strcmp(v, "true") ||
           !strcmp(v, "yes") || !strcmp(v, "flash") || !strcmp(v, "enabled");
}

static void kv_norm(KeplerConfig *c) {
    if (strcmp(c->kv_k, "f16") && strcmp(c->kv_k, "q8_0") && strcmp(c->kv_k, "q6_0"))
        copy_str(c->kv_k, sizeof c->kv_k, "q8_0");
    if (strcmp(c->kv_v, "f16") && strcmp(c->kv_v, "q8_0") && strcmp(c->kv_v, "q4_0") &&
        strcmp(c->kv_v, "q6_0"))
        copy_str(c->kv_v, sizeof c->kv_v, "q8_0");
    // A quantized V needs at least q8 K: K quantisation errors hit the scores.
    // q6 K is a quantized K, so it is allowed with any quantized V.
    if (!strcmp(c->kv_k, "f16") && strcmp(c->kv_v, "f16")) copy_str(c->kv_k, sizeof c->kv_k, "q8_0");
    // K and V are stored independently: q6 on one side does not force the
    // other, so q6 K with q8/q4 V (and q8 K with q6 V) is a valid mix.
}

void kc_export_kv(const KeplerConfig *c) {
    if (!getenv("KLLM_KV_K")) {
        char b[2] = { (char)('0' + kv_code(c->kv_k)), 0 };
        setenv("KLLM_KV_K", b, 1);
    }
    int v = kv_code(c->kv_v);
    if (!strcmp(c->kv_k, "f16")) v = 0;
    if (!getenv("KLLM_KV_V")) {
        char b[2] = { (char)('0' + v), 0 };
        setenv("KLLM_KV_V", b, 1);
    }
}

int kc_set(KeplerConfig *c, const char *key, const char *val) {
    // Accept both "section.key" and a bare key from the matching section.
    if (!strcmp(key, "model.dir") || !strcmp(key, "model_dir")) {
        kl_expand_tilde_home(val, c->model_dir, sizeof c->model_dir, home_dir());
    } else if (!strcmp(key, "model.file") || !strcmp(key, "model")) {
        kl_expand_tilde_home(val, c->model, sizeof c->model, home_dir());
    } else if (!strcmp(key, "model.ctx") || !strcmp(key, "ctx")) {
        c->ctx = !strcmp(val, "auto") ? 0 : atoi(val);
    } else if (!strcmp(key, "model.n_gpu_layers") || !strcmp(key, "n_gpu_layers")) {
        c->n_gpu_layers = atoi(val);
    } else if (!strcmp(key, "model.backend") || !strcmp(key, "backend")) {
        copy_str(c->backend, sizeof c->backend, val);
    } else if (!strcmp(key, "model.kv_type") || !strcmp(key, "kv_type")) {
        copy_str(c->kv_type, sizeof c->kv_type, val);
        if (!strcmp(val, "f16")) { copy_str(c->kv_k, sizeof c->kv_k, "f16"); copy_str(c->kv_v, sizeof c->kv_v, "f16"); }
        else if (!strcmp(val, "q4_0")) { copy_str(c->kv_k, sizeof c->kv_k, "q8_0"); copy_str(c->kv_v, sizeof c->kv_v, "q4_0"); }
        else if (!strcmp(val, "q6_0")) { copy_str(c->kv_k, sizeof c->kv_k, "q6_0"); copy_str(c->kv_v, sizeof c->kv_v, "q6_0"); }
        else { copy_str(c->kv_k, sizeof c->kv_k, "q8_0"); copy_str(c->kv_v, sizeof c->kv_v, "q8_0"); }
    } else if (!strcmp(key, "model.kv_k") || !strcmp(key, "kv_k")) {
        copy_str(c->kv_k, sizeof c->kv_k, val);
    } else if (!strcmp(key, "model.kv_v") || !strcmp(key, "kv_v")) {
        copy_str(c->kv_v, sizeof c->kv_v, val);
    } else if (!strcmp(key, "model.flash") || !strcmp(key, "flash")) {
        c->flash = parse_bool(val);
    } else if (!strcmp(key, "runtime.threads") || !strcmp(key, "threads")) {
        c->threads = atoi(val);
    } else if (!strcmp(key, "runtime.reserve_mb") || !strcmp(key, "reserve_mb")) {
        c->reserve_mb = atoi(val);
    } else if (!strcmp(key, "runtime.seed") || !strcmp(key, "seed")) {
        c->seed = strtoull(val, NULL, 10);
    } else if (!strcmp(key, "runtime.place") || !strcmp(key, "place")) {
        if (!kc_place_valid(val)) return -1;
        copy_str(c->place, sizeof c->place, val);
    } else if (!strcmp(key, "sampling.temperature") || !strcmp(key, "temperature") || !strcmp(key, "temp")) {
        c->temp = (float)atof(val);
    } else if (!strcmp(key, "sampling.top_k") || !strcmp(key, "top_k")) {
        c->top_k = atoi(val);
    } else if (!strcmp(key, "sampling.top_p") || !strcmp(key, "top_p")) {
        c->top_p = (float)atof(val);
    } else if (!strcmp(key, "sampling.min_p") || !strcmp(key, "min_p")) {
        c->min_p = (float)atof(val);
    } else if (!strcmp(key, "sampling.repeat_penalty") || !strcmp(key, "repeat_penalty")) {
        c->repeat_penalty = (float)atof(val);
    } else if (!strcmp(key, "sampling.repeat_last") || !strcmp(key, "repeat_last")) {
        c->repeat_last = atoi(val);
    } else if (!strcmp(key, "sampling.n_predict") || !strcmp(key, "n_predict")) {
        c->n_predict = atoi(val);
    } else if (!strcmp(key, "server.host") || !strcmp(key, "host")) {
        copy_str(c->host, sizeof c->host, val);
    } else if (!strcmp(key, "server.port") || !strcmp(key, "port")) {
        c->port = atoi(val);
    } else {
        return -1;
    }
    kv_norm(c);
    return 0;
}

const char *kc_backend_cpu(const KeplerConfig *c) {
    if (!strcmp(c->backend, "cpu")) return "config backend=cpu";
    if (c->n_gpu_layers == 0) return "config n_gpu_layers=0";
    return NULL;
}

// ---------------------------------------------------------------- placement

int kc_place_valid(const char *name) {
    return name && (!strcmp(name, "auto") || !strcmp(name, "voice_gpu") ||
                    !strcmp(name, "voice_cpu") || !strcmp(name, "llm_cpu") ||
                    !strcmp(name, "sequential"));
}

static int has_gpu_device(void) {
    // Stateless probe: does not create a context or upload anything.
    return gpu_device_count() > 0;
}

void kc_place_layout(const char *resolved, char *out, size_t cap) {
    if (!out || !cap) return;
    if (!resolved) resolved = "auto";
    if (!strcmp(resolved, "voice_gpu"))
        snprintf(out, cap, "llm=config asr=cpu tts=gpu");
    else if (!strcmp(resolved, "voice_cpu"))
        snprintf(out, cap, "llm=config asr=cpu tts=cpu");
    else if (!strcmp(resolved, "llm_cpu"))
        snprintf(out, cap, "llm=cpu asr=cpu tts=cpu");
    else if (!strcmp(resolved, "sequential"))
        snprintf(out, cap, "llm=config asr=gpu tts=gpu");
    else
        snprintf(out, cap, "%s", resolved);
}

int kc_place_apply(KeplerConfig *c, const char *place, char *out, size_t cap,
                   char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    const char *name = place;
    if (!name || !*name) name = getenv("KEPLER_PLACE");
    if (!name || !*name) name = c ? c->place : NULL;
    if (!name || !*name) name = "auto";
    if (!kc_place_valid(name)) {
        if (err && errcap)
            snprintf(err, errcap,
                     "unknown place '%s' (use auto, voice_gpu, voice_cpu, llm_cpu, sequential)",
                     name);
        return -1;
    }
    const char *res = name;
    if (!strcmp(name, "auto"))
        res = has_gpu_device() ? "voice_gpu" : "llm_cpu";
    if (c) copy_str(c->place, sizeof c->place, res);
    if (out && cap) snprintf(out, cap, "%s", res);

    // The profile is the default; an explicit KEPLER_*_GPU from the user is a
    // debug override and stays untouched. llm_cpu is the one profile that
    // also has to force the text model off the card.
    int asr_gpu = !strcmp(res, "sequential");
    int tts_gpu = !strcmp(res, "voice_gpu") || !strcmp(res, "sequential");
    if (!getenv("KEPLER_ASR_GPU"))
        setenv("KEPLER_ASR_GPU", asr_gpu ? "1" : "0", 1);
    if (!getenv("KEPLER_TTS_GPU"))
        setenv("KEPLER_TTS_GPU", tts_gpu ? "1" : "0", 1);
    if (!strcmp(res, "llm_cpu") && !getenv("KLLM_CPU"))
        setenv("KLLM_CPU", "1", 1);
    return 0;
}

// ---------------------------------------------------------------- load/save

static char g_path[600];

const char *kc_path(void) { return g_path; }

int kc_load(KeplerConfig *c, const char *path) {
    snprintf(g_path, sizeof g_path, "%s", path);
    FILE *f = fopen(path, "r");
    if (!f) return 1;
    char line[1024], section[64] = "";
    int lineno = 0;
    while (fgets(line, sizeof line, f)) {
        lineno++;
        // strip comments (# or ; outside of a value is fine for our keys)
        char *hash = strpbrk(line, "#;");
        if (hash) *hash = 0;
        char *s = kl_trim(line);
        if (!*s) continue;
        if (*s == '[') {
            char *end = strchr(s, ']');
            if (end) *end = 0;
            copy_str(section, sizeof section, kl_trim(s + 1));
            continue;
        }
        char *eq = strchr(s, '=');
        if (!eq) { fprintf(stderr, "kepler config %s:%d: expected key = value\n", path, lineno); continue; }
        *eq = 0;
        char *k = kl_trim(s), *v = kl_trim(eq + 1);
        size_t vl = strlen(v);
        if (vl >= 2 && (v[0] == '"' || v[0] == '\'') && v[vl - 1] == v[0]) { v[vl - 1] = 0; v++; }
        char full[160];
        if (*section) snprintf(full, sizeof full, "%s.%s", section, k);
        else snprintf(full, sizeof full, "%s", k);
        if (kc_set(c, full, v))
            fprintf(stderr, "kepler config %s:%d: unknown key '%s'\n", path, lineno, full);
    }
    fclose(f);
    return 0;
}

static int exists(const char *p) {
    struct stat st;
    return stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

int kc_load_default(KeplerConfig *c) {
    char p[600];
    const char *env = getenv("KEPLER_CONFIG");
    if (env && *env) {
        snprintf(p, sizeof p, "%s", env);
        return kc_load(c, p);
    }
    if (exists("kepler.conf")) return kc_load(c, "kepler.conf");
    snprintf(p, sizeof p, "%s/.config/kepler/kepler.conf", home_dir());
    int rc = kc_load(c, p);
    if (rc != 0) snprintf(g_path, sizeof g_path, "%s", p);  // remember the default target
    return rc;
}

static void mkdir_parents(const char *path) {
    char tmp[600];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0; mkdir(tmp, 0755); *p = '/';
    }
}

int kc_save(const KeplerConfig *c, const char *path) {
    mkdir_parents(path);
    char tmp[640];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) { perror(tmp); return -1; }
    int bad = 0;
    fprintf(f, "# kepler.conf — inference engine settings\n\n");
    fprintf(f, "[model]\n");
    fprintf(f, "dir = %s\n", c->model_dir);
    fprintf(f, "file = %s\n", c->model);
    if (c->ctx > 0) fprintf(f, "ctx = %d\n", c->ctx);
    else fprintf(f, "ctx = auto\n");
    fprintf(f, "backend = %s\n", c->backend);
    fprintf(f, "n_gpu_layers = %d\n", c->n_gpu_layers);
    fprintf(f, "kv_k = %s\n", c->kv_k);
    fprintf(f, "kv_v = %s\n", c->kv_v);
    fprintf(f, "flash = %d\n", c->flash);
    fprintf(f, "\n[runtime]\n");
    fprintf(f, "threads = %d\n", c->threads);
    fprintf(f, "reserve_mb = %d\n", c->reserve_mb);
    fprintf(f, "seed = %llu\n", c->seed);
    fprintf(f, "place = %s\n", c->place[0] ? c->place : "auto");
    fprintf(f, "\n[sampling]\n");
    fprintf(f, "temperature = %.2f\n", c->temp);
    fprintf(f, "top_k = %d\n", c->top_k);
    fprintf(f, "top_p = %.2f\n", c->top_p);
    fprintf(f, "min_p = %.2f\n", c->min_p);
    fprintf(f, "repeat_penalty = %.3f\n", c->repeat_penalty);
    fprintf(f, "repeat_last = %d\n", c->repeat_last);
    fprintf(f, "n_predict = %d\n", c->n_predict);
    fprintf(f, "\n[server]\n");
    fprintf(f, "host = %s\n", c->host);
    fprintf(f, "port = %d\n", c->port);
    if (fflush(f) || ferror(f)) bad = 1;
    if (fclose(f)) bad = 1;
    if (bad) { unlink(tmp); return -1; }
    if (rename(tmp, path)) { unlink(tmp); return -1; }
    return 0;
}

void kc_print(FILE *f, const KeplerConfig *c) {
    char ctxs[16];
    if (c->ctx > 0) snprintf(ctxs, sizeof ctxs, "%d", c->ctx);
    else snprintf(ctxs, sizeof ctxs, "auto");
    fprintf(f, "# %s\n", g_path[0] ? g_path : "(defaults)");
    fprintf(f, "[model]\n  dir = %s\n  file = %s\n  ctx = %s\n", c->model_dir, c->model, ctxs);
    fprintf(f, "  backend = %s\n  n_gpu_layers = %d\n  kv_k = %s\n  kv_v = %s\n  flash = %s\n",
            c->backend, c->n_gpu_layers, c->kv_k, c->kv_v, c->flash ? "on" : "off");
    fprintf(f, "[runtime]\n  threads = %d\n  reserve_mb = %d\n  seed = %llu\n"
            "  place = %s\n",
            c->threads, c->reserve_mb, c->seed,
            c->place[0] ? c->place : "auto");
    fprintf(f, "[sampling]\n  temperature = %.2f\n  top_k = %d\n  top_p = %.2f\n  min_p = %.2f\n",
            c->temp, c->top_k, c->top_p, c->min_p);
    fprintf(f, "  repeat_penalty = %.3f\n  repeat_last = %d\n  n_predict = %d\n",
            c->repeat_penalty, c->repeat_last, c->n_predict);
    fprintf(f, "[server]\n  host = %s\n  port = %d\n", c->host, c->port);
}
