// gpu_tune.c — autotune cache paths/parser and launch-shape planning.
#include "gpu.h"
#include "qfmt.h"
#include "launch_plan.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void cache_tag(const char *in, char *out, size_t cap) {
    if (!out || cap == 0) return;
    size_t j = 0;
    for (const unsigned char *p = (const unsigned char *)(in ? in : "");
         *p && j + 1 < cap; p++)
        out[j++] = (isalnum(*p) || *p == '-' || *p == '_') ? (char)*p : '_';
    if (!j) {
        snprintf(out, cap, "unknown");
        return;
    }
    out[j] = 0;
}

int gpu_autotune_cache_path(char *out, size_t cap, const char *gpu,
                            int driver, int sm) {
    if (!out || cap == 0) return -1;
    const char *xdg = getenv("XDG_CACHE_HOME");
    const char *home = getenv("HOME");
    char base[768];
    if (xdg && *xdg) snprintf(base, sizeof base, "%s/kepler", xdg);
    else if (home && *home) snprintf(base, sizeof base, "%s/.cache/kepler", home);
    else snprintf(base, sizeof base, "/tmp/kepler-%ld", (long)getuid());
    char tag[96];
    cache_tag(gpu, tag, sizeof tag);
    int n = snprintf(out, cap, "%s/autotune-%s-%d-%d.json",
                     base, tag, driver, sm);
    return n > 0 && (size_t)n < cap ? 0 : -1;
}

int gpu_autotune_path(char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    const char *ov = getenv("KLLM_AUTOTUNE_FILE");
    if (ov && *ov) {
        int n = snprintf(out, cap, "%s", ov);
        return n > 0 && (size_t)n < cap ? 0 : -1;
    }
    char name[128] = "unknown";
    int sm = 0;
    if (gpu_init() == 0) {
        gpu_device_name(name, sizeof name);
        gpu_device_caps(&sm, NULL);
    } else {
        const char *e = getenv("KLLM_SM");
        if (e && *e) sm = atoi(e);
    }
    return gpu_autotune_cache_path(out, cap, name, gpu_driver_version(), sm);
}


// ---- autotune cache -------------------------------------------------------
// Small JSON reader for the cache format written by tools/sweep_model. It is
// deliberately self-contained: gpu.c is linked into tools that do not carry a
// general JSON parser.
static const char *jp_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

static const char *jp_string(const char *p, char *out, size_t cap) {
    p = jp_ws(p);
    if (*p != '"') return NULL;
    p++;
    size_t n = 0;
    while (*p && *p != '"') {
        unsigned char c = (unsigned char)*p++;
        if (c == '\\') {
            c = (unsigned char)*p++;
            if (!c) return NULL;
            switch (c) {
            case 'n': c = '\n'; break;
            case 't': c = '\t'; break;
            case 'r': c = '\r'; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            case '"': case '\\': case '/': break;
            default: return NULL;
            }
        }
        if (c < 0x20) return NULL;
        if (out && cap && n + 1 < cap) out[n] = (char)c;
        if (cap && n + 1 < cap) n++;
    }
    if (*p != '"') return NULL;
    if (out && cap) out[n] = 0;
    return p + 1;
}

static const char *jp_int(const char *p, int *out) {
    p = jp_ws(p);
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    if (*p < '0' || *p > '9') return NULL;
    long v = 0;
    while (*p >= '0' && *p <= '9') {
        v = v * 10 + (*p - '0');
        if (v > 1000000000L) return NULL;
        p++;
    }
    if (out) *out = neg ? -(int)v : (int)v;
    return p;
}

static const char *jp_skip(const char *p) {
    p = jp_ws(p);
    if (*p == '"') return jp_string(p, NULL, 0);
    if (*p == '{' || *p == '[') {
        char open = *p, close = open == '{' ? '}' : ']';
        p = jp_ws(p + 1);
        if (*p == close) return p + 1;
        for (;;) {
            if (open == '{') {
                p = jp_string(p, NULL, 0);
                if (!p) return NULL;
                p = jp_ws(p);
                if (*p != ':') return NULL;
                p++;
            }
            p = jp_skip(p);
            if (!p) return NULL;
            p = jp_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == close) return p + 1;
            return NULL;
        }
    }
    if (!strncmp(p, "true", 4)) return p + 4;
    if (!strncmp(p, "false", 5)) return p + 5;
    if (!strncmp(p, "null", 4)) return p + 4;
    const char *s = p;
    if (*p == '-') p++;
    if (*p < '0' || *p > '9') return NULL;
    while ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' ||
           *p == 'E' || *p == '+' || *p == '-') p++;
    return p > s ? p : NULL;
}

// Value of `key` in the JSON object at `obj` (which starts with '{').
static const char *jp_find_key(const char *obj, const char *key) {
    const char *p = jp_ws(obj);
    if (*p != '{') return NULL;
    p++;
    for (;;) {
        p = jp_ws(p);
        if (*p == '}') return NULL;
        char k[64];
        p = jp_string(p, k, sizeof k);
        if (!p) return NULL;
        p = jp_ws(p);
        if (*p != ':') return NULL;
        p = jp_ws(p + 1);
        if (!strcmp(k, key)) return p;
        p = jp_skip(p);
        if (!p) return NULL;
        p = jp_ws(p);
        if (*p == ',') { p++; continue; }
        if (*p == '}') return NULL;
        return NULL;
    }
}

static int jp_get_string(const char *obj, const char *key,
                         char *out, size_t cap) {
    const char *v = jp_find_key(obj, key);
    return v && jp_string(v, out, cap) ? 0 : -1;
}

static int jp_get_int(const char *obj, const char *key, int *out) {
    const char *v = jp_find_key(obj, key);
    return v && jp_int(v, out) ? 0 : -1;
}

int gpu_load_launch_cache(const char *path, int sm, int driver) {
    if (!path || !*path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz < 0 || sz > (4 << 20)) { fclose(f); return -1; }
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = 0;
    const char *root = jp_ws(buf);
    if (*root != '{') { free(buf); return -1; }
    int fsm = -1;
    if (jp_get_int(root, "sm", &fsm) != 0) { free(buf); return -1; }
    if (sm > 0 && fsm != sm) { free(buf); return -1; }
    int fdrv = -1;
    if (jp_get_int(root, "driver", &fdrv) == 0 && driver > 0 && fdrv != driver) {
        free(buf);
        return -1;
    }
    const char *rules = jp_find_key(root, "rules");
    if (!rules || *rules != '[') { free(buf); return -1; }
    const char *p = jp_ws(rules + 1);
    struct { qfmt_t f; int M, K, R, W; } pend[64];
    int npend = 0, bad = 0;
    for (;;) {
        p = jp_ws(p);
        if (*p == ']') break;
        if (*p != '{') { bad = 1; break; }
        const char *obj = p;
        const char *end = jp_skip(obj);
        if (!end) { bad = 1; break; }
        char name[16];
        int M = 0, K = 0, R = 0, W = 0;
        if (jp_get_string(obj, "fmt", name, sizeof name) == 0 &&
            jp_get_int(obj, "M", &M) == 0 && jp_get_int(obj, "K", &K) == 0 &&
            jp_get_int(obj, "R", &R) == 0 && jp_get_int(obj, "W", &W) == 0 &&
            M > 0 && M <= 10000000 && K > 0 && K <= 10000000 &&
            R >= 1 && R <= 8 && W >= 1 && W <= 8 && npend < 64) {
            qfmt_t fmt = QF_NFMT;
            for (int i = 0; i < QF_NFMT; i++)
                if (!strcmp(name, qf_name((qfmt_t)i))) { fmt = (qfmt_t)i; break; }
            if (fmt != QF_NFMT) {
                pend[npend].f = fmt; pend[npend].M = M; pend[npend].K = K;
                pend[npend].R = R; pend[npend].W = W; npend++;
            }
        }
        p = jp_ws(end);
        if (*p == ',') { p++; continue; }
        if (*p == ']') break;
        bad = 1;
        break;
    }
    // Validate the whole document before applying anything: a truncated cache
    // must not wipe or partially overwrite the built-in launch plan.
    const char *all_end = bad ? NULL : jp_skip(root);
    if (!all_end || *jp_ws(all_end)) bad = 1;
    if (bad) { free(buf); return -1; }
    int applied = 0;
    for (int i = 0; i < npend; i++)
        if (gpu_set_launch_shape(pend[i].f, pend[i].M, pend[i].K,
                                 pend[i].R, pend[i].W) == 0) applied++;
    free(buf);
    return applied;
}

// Table lookup for the shapes the model has: see include/launch_plan.h.
int gpu_apply_launch_plan(void) {
    // Built-in rows are keyed by SM (currently the measured sm_30 table). On a
    // different card its per-shape (R,W) is an untested guess; the per-format
    // defaults stay, unless KLLM_LAUNCH_PLAN=on forces the sm_30 numbers.
    int sm = 0;
    gpu_device_caps(&sm, NULL);
    const char *force = getenv("KLLM_LAUNCH_PLAN");
    int want_force = force && (!strcmp(force, "on") || !strcmp(force, "force"));
    int plan_off = force && (!strcmp(force, "off") || !strcmp(force, "0"));
    int n = 0;
    if (!plan_off) {
        int skipped = 0;
        for (int i = 0; i < KLLM_LAUNCH_PLAN_N; i++) {
            const LaunchPlan *p = &kllm_launch_plan[i];
            if (p->sm && sm && p->sm != sm && !(want_force && p->sm == 30)) {
                skipped++;
                continue;
            }
            if (gpu_set_launch_shape(p->fmt, p->M, p->K, p->R, p->W) == 0) n++;
        }
        if (skipped && getenv("KLLM_DBG_CFG"))
            fprintf(stderr, "[cfg] launch plan measured on another sm, skipped on sm_%d\n", sm);
    }
    const char *ae = getenv("KLLM_AUTOTUNE");
    int cache_off = ae && (!strcmp(ae, "off") || !strcmp(ae, "0"));
    if (!cache_off) {
        char path[1024];
        if (gpu_autotune_path(path, sizeof path) == 0) {
            int drv = gpu_driver_version();
            int c = gpu_load_launch_cache(path, sm, drv);
            if (c >= 0) {
                n += c;
                if (getenv("KLLM_DBG_CFG"))
                    fprintf(stderr, "[cfg] autotune cache: %d shape(s) from %s\n", c, path);
            } else if (access(path, F_OK) == 0 && getenv("KLLM_DBG_CFG")) {
                fprintf(stderr, "[cfg] autotune cache ignored (stale/bad): %s\n", path);
            }
        }
    }
    return n;
}

