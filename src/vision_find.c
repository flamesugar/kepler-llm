// vision_find.c — see vision_find.h.
#include "vision_find.h"
#include "vision.h"
#include "gguf.h"
#include "pipelines.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static int peek_model_arch(const char *model_path, char *out, size_t cap) {
    if (out && cap) out[0] = 0;
    if (!model_path || !*model_path) return 0;
    struct stat st;
    if (stat(model_path, &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    GgufFile g;
    if (gguf_open(&g, model_path)) return 0;
    const char *arch = gguf_str(&g, "general.architecture");
    int ok = arch && *arch;
    if (ok && out && cap) snprintf(out, cap, "%s", arch);
    gguf_close(&g);
    return ok;
}

int vision_peek_model_dim(const char *model_path) {
    if (!model_path || !*model_path) return -1;
    struct stat st;
    if (stat(model_path, &st) != 0 || !S_ISREG(st.st_mode)) return -1;
    GgufFile g;
    if (gguf_open(&g, model_path)) return -1;
    int dim = -1;
    const char *arch = gguf_str(&g, "general.architecture");
    if (arch && *arch) {
        char key[128];
        uint32_t v = 0;
        if (snprintf(key, sizeof key, "%s.embedding_length", arch) <
                (int)sizeof key && gguf_u32(&g, key, &v) == 0 && v > 0)
            dim = (int)v;
    }
    gguf_close(&g);
    return dim;
}

typedef struct {
    char **v;
    int n, cap;
} StrList;

static void sl_free(StrList *l) {
    for (int i = 0; i < l->n; i++) free(l->v[i]);
    free(l->v);
    l->v = NULL;
    l->n = l->cap = 0;
}

static int sl_has(const StrList *l, const char *s) {
    for (int i = 0; i < l->n; i++)
        if (!strcmp(l->v[i], s)) return 1;
    return 0;
}

static void sl_add(StrList *l, const char *s) {
    if (!s || !*s || sl_has(l, s)) return;
    if (l->n == l->cap) {
        int nc = l->cap ? l->cap * 2 : 16;
        char **p = realloc(l->v, sizeof *p * (size_t)nc);
        if (!p) return;
        l->v = p;
        l->cap = nc;
    }
    char *d = strdup(s);
    if (d) l->v[l->n++] = d;
}

static int cmp_str(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int is_mmproj_name(const char *name) {
    size_t n = strlen(name);
    if (n < 11 || strcmp(name + n - 5, ".gguf")) return 0;
    if (!strncmp(name, "mmproj", 6)) return 1;
    // Also accept prefixed projector names such as
    // "gemma-4-E2B-it-mmproj-F16.gguf" (and underscore/dot variants).
    for (const char *p = strstr(name, "mmproj"); p; p = strstr(p + 1, "mmproj"))
        if (p > name && (p[-1] == '-' || p[-1] == '_' || p[-1] == '.'))
            return 1;
    return 0;
}

static void collect_dir(const char *dir, StrList *out) {
    DIR *d = opendir(dir);
    if (!d) return;
    char **names = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (is_mmproj_name(e->d_name)) {
            if (n == cap) {
                int nc = cap ? cap * 2 : 8;
                char **p = realloc(names, sizeof *p * (size_t)nc);
                if (!p) break;
                names = p; cap = nc;
            }
            names[n] = strdup(e->d_name);
            if (names[n]) n++;
        }
    }
    closedir(d);
    if (n > 1) qsort(names, (size_t)n, sizeof *names, cmp_str);
    for (int i = 0; i < n; i++) {
        char full[PATH_MAX];
        if (snprintf(full, sizeof full, "%s/%s", dir, names[i]) < (int)sizeof full)
            sl_add(out, full);
        free(names[i]);
    }
    free(names);
}

// Directories under `dir` (for models stored as ~/models/<name>/mmproj*.gguf).
static void collect_subdirs(const char *dir, StrList *out) {
    DIR *d = opendir(dir);
    if (!d) return;
    char **names = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char full[PATH_MAX];
        if (snprintf(full, sizeof full, "%s/%s", dir, e->d_name) >= (int)sizeof full)
            continue;
        struct stat st;
        if (stat(full, &st) == 0 && S_ISDIR(st.st_mode)) {
            if (n == cap) {
                int nc = cap ? cap * 2 : 8;
                char **p = realloc(names, sizeof *p * (size_t)nc);
                if (!p) break;
                names = p; cap = nc;
            }
            names[n] = strdup(e->d_name);
            if (names[n]) n++;
        }
    }
    closedir(d);
    if (n > 1) qsort(names, (size_t)n, sizeof *names, cmp_str);
    for (int i = 0; i < n; i++) {
        char full[PATH_MAX];
        if (snprintf(full, sizeof full, "%s/%s", dir, names[i]) < (int)sizeof full) {
            // A manifest directory participates through its kepler.json; a
            // plain VL folder participates through its mmproj*.gguf files.
            char mf[PATH_MAX];
            if (snprintf(mf, sizeof mf, "%s/kepler.json", full) < (int)sizeof mf) {
                struct stat st;
                if (stat(mf, &st) == 0 && S_ISREG(st.st_mode)) sl_add(out, full);
            }
            collect_dir(full, out);
        }
        free(names[i]);
    }
    free(names);
}

// Find a likely matching LM file name in the model's directory (used only for
// the mismatch hint). Prefers a name sharing the size token from the mmproj,
// e.g. "0.8B" in mmproj-0.8B-F16.gguf matches Qwen3.5-0.8B-*.gguf.
static void suggest_model(const char *model_path, int want_dim,
                          char *out, size_t cap) {
    out[0] = 0;
    if (!model_path || want_dim <= 0) return;
    const char *slash = strrchr(model_path, '/');
    char dir[PATH_MAX];
    if (slash) {
        size_t n = (size_t)(slash - model_path);
        if (n == 0) n = 1;
        if (n >= sizeof dir) return;
        memcpy(dir, model_path, n);
        dir[n] = 0;
    } else snprintf(dir, sizeof dir, ".");
    DIR *d = opendir(dir);
    if (!d) return;
    char best[256] = "";
    int best_score = -1;
    struct dirent *e;
    while ((e = readdir(d))) {
        size_t n = strlen(e->d_name);
        if (n < 6 || strcmp(e->d_name + n - 5, ".gguf") != 0) continue;
        if (strstr(e->d_name, "mmproj")) continue;
        char full[PATH_MAX];
        if (snprintf(full, sizeof full, "%s/%s", dir, e->d_name) >= (int)sizeof full)
            continue;
        if (vision_peek_model_dim(full) != want_dim) continue;
        int score = 0;
        // Same size token as the model whose file we are resolving is a good
        // signal; keep it simple: prefer names with "VL" or a shorter name.
        if (strstr(e->d_name, "VL") || strstr(e->d_name, "vl")) score++;
        if (best_score < 0 || score > best_score ||
            (score == best_score && strcmp(e->d_name, best) < 0)) {
            best_score = score;
            snprintf(best, sizeof best, "%s", e->d_name);
        }
    }
    closedir(d);
    if (best[0]) {
        char *dot = strrchr(best, '.');
        if (dot) *dot = 0;
        snprintf(out, cap, "%s", best);
    }
}

int vision_find_for_model(const char *model_path, int model_dim,
                          const char *explicit_path,
                          char *out, size_t outcap,
                          char *why, size_t whycap) {
    if (out && outcap) out[0] = 0;
    if (why && whycap) why[0] = 0;
    if (!out || outcap == 0) return -1;
    if (explicit_path && *explicit_path) {
        snprintf(out, outcap, "%s", explicit_path);
        return 0;
    }

    char dir[PATH_MAX];
    if (model_path && *model_path) {
        struct stat st;
        if (stat(model_path, &st) == 0 && S_ISDIR(st.st_mode))
            snprintf(dir, sizeof dir, "%s", model_path);
        else {
            const char *slash = strrchr(model_path, '/');
            if (slash) {
                size_t n = (size_t)(slash - model_path);
                if (n == 0) n = 1;
                if (n >= sizeof dir) n = sizeof dir - 1;
                memcpy(dir, model_path, n);
                dir[n] = 0;
            } else snprintf(dir, sizeof dir, ".");
        }
    } else snprintf(dir, sizeof dir, ".");

    StrList cand = {0};
    collect_dir(dir, &cand);
    collect_subdirs(dir, &cand);
    const KllmPipelineKind *k = kllm_pipeline_find("vision");
    if (k) {
        char installed[1024];
        if (kllm_pipeline_find_installed(k, installed, sizeof installed))
            sl_add(&cand, installed);
    }

    char model_arch[64] = "";
    const int have_model_arch = peek_model_arch(model_path, model_arch, sizeof model_arch);
    const int model_g4 = have_model_arch && !strcmp(model_arch, "gemma4");

    int found_any = 0, mismatch_dim = 0, mismatch_arch = 0, mismatch_arch_val = -1;
    char mismatch_path[PATH_MAX] = "", arch_path[PATH_MAX] = "";
    char first_err[256] = "", first_err_path[PATH_MAX] = "";
    for (int i = 0; i < cand.n; i++) {
        int d = 0;
        char err[192] = "";
        if (vision_peek_dim(cand.v[i], &d, err, sizeof err) == 0) {
            int va = -1;
            if (vision_peek_arch(cand.v[i], &va, err, sizeof err) != 0) continue;
            int arch_ok = 1;
            if (have_model_arch)
                arch_ok = model_g4 ? (va == VISION_ARCH_GEMMA4V)
                                   : (va != VISION_ARCH_GEMMA4V);
            if ((model_dim <= 0 || d == model_dim) && arch_ok) {
                snprintf(out, outcap, "%s", cand.v[i]);
                sl_free(&cand);
                return 0;
            }
            if (model_dim <= 0 || d == model_dim) {
                if (!mismatch_arch) {
                    mismatch_arch = 1;
                    mismatch_arch_val = va;
                    snprintf(arch_path, sizeof arch_path, "%s", cand.v[i]);
                }
            } else if (!found_any) {
                found_any = 1;
                mismatch_dim = d;
                snprintf(mismatch_path, sizeof mismatch_path, "%s", cand.v[i]);
            }
        } else if (!first_err[0]) {
            snprintf(first_err, sizeof first_err, "%s", err[0] ? err : "unreadable mmproj");
            snprintf(first_err_path, sizeof first_err_path, "%s", cand.v[i]);
        }
    }
    sl_free(&cand);

    if (why && whycap) {
        if (mismatch_arch) {
            const char *has = mismatch_arch_val == VISION_ARCH_GEMMA4V
                                  ? "gemma4v" : "qwen3vl_merger";
            if (model_g4)
                snprintf(why, whycap,
                         "no mmproj matching Gemma 4 architecture (found %s: %s); "
                         "pass a gemma4v projector with --mmproj FILE",
                         arch_path, has);
            else
                snprintf(why, whycap,
                         "no mmproj matching model architecture %s (found %s: %s); "
                         "pass a compatible projector with --mmproj FILE",
                         model_arch, arch_path, has);
        } else if (found_any) {
            char sug[256];
            suggest_model(model_path, mismatch_dim, sug, sizeof sug);
            if (sug[0])
                snprintf(why, whycap,
                         "no mmproj matching model embedding %d (found %s: output %d); "
                         "matching model: %s (switch with /model %s), or pass --mmproj FILE",
                         model_dim, mismatch_path, mismatch_dim, sug, sug);
            else
                snprintf(why, whycap,
                         "no mmproj matching model embedding %d (found %s: output %d); "
                         "switch to a matching model with /model or pass --mmproj FILE",
                         model_dim, mismatch_path, mismatch_dim);
        } else if (first_err[0]) {
            snprintf(why, whycap, "no usable mmproj (%s: %s)", first_err_path, first_err);
        } else {
            snprintf(why, whycap,
                     "no mmproj found next to the model, in its subdirectories, or "
                     "installed under ~/.local/share/kepler/vision; pass --mmproj FILE "
                     "or set KEPLER_VISION_MMPROJ");
        }
    }
    return -1;
}
