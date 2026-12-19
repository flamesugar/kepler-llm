// model_dir.c — see model_dir.h.
#include "model_dir.h"

#include "families.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int model_entry_cmp(const void *a, const void *b) {
    return strcmp(((const ModelEntry *)a)->name, ((const ModelEntry *)b)->name);
}

int model_scan_dir(const char *dir, ModelEntry *out, int max) {
    if (!dir || !*dir || !out || max <= 0) return 0;
    DIR *d = opendir(dir);
    if (!d) return 0;
    int n = 0;
    struct dirent *e;
    while ((e = readdir(d)) && n < max) {
        size_t l = strlen(e->d_name);
        if (l < 6 || strcmp(e->d_name + l - 5, ".gguf")) continue;
        ModelEntry *m = &out[n++];
        snprintf(m->name, sizeof m->name, "%s", e->d_name);
        snprintf(m->path, sizeof m->path, "%s/%s", dir, e->d_name);
        m->name[l - 5] = 0;
        struct stat st;
        m->size = stat(m->path, &st) == 0 ? (unsigned long long)st.st_size : 0;
    }
    closedir(d);
    qsort(out, (size_t)n, sizeof *out, model_entry_cmp);
    return n;
}

void model_name_of_path(const char *path, char *out, size_t cap) {
    const char *b = strrchr(path, '/');
    snprintf(out, cap, "%s", b ? b + 1 : path);
    char *dot = strrchr(out, '.');
    if (dot && !strcmp(dot, ".gguf")) *dot = 0;
}

int model_is_dir(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

int model_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0;
}

// Copy the parent directory of `path` (with trailing slash) into out.
static void dir_of(const char *path, char *out, size_t cap) {
    const char *slash = strrchr(path, '/');
    if (!slash) { snprintf(out, cap, "."); return; }
    size_t n = (size_t)(slash - path);
    if (n == 0) n = 1;                       // "/model.onnx" -> "/"
    if (n >= cap) n = cap - 1;
    memcpy(out, path, n);
    out[n] = 0;
}

// `dir` may point into `out` (see model_manifest_path), so the name is moved
// into place first and snprintf is not used with overlapping buffers.
static void join(const char *dir, const char *name, char *out, size_t cap) {
    size_t dn = strlen(dir), nn = strlen(name);
    int slash = strcmp(dir, "/") != 0;
    if (slash) {
        if (dn + 1 + nn + 1 > cap) {
            snprintf(out, cap, "%s/%s", dir, name);
            return;
        }
        memmove(out + dn + 1, name, nn + 1);
        if (dir != out) memmove(out, dir, dn);
        out[dn] = '/';
    } else {
        if (1 + nn + 1 > cap) { snprintf(out, cap, "/%s", name); return; }
        memmove(out + 1, name, nn + 1);
        out[0] = '/';
    }
}

const char *model_manifest_path(const char *path, const char *env_name,
                                char *out, size_t cap) {
    if (env_name) {
        const char *e = getenv(env_name);
        if (e && *e) { snprintf(out, cap, "%s", e); return out; }
    }
    if (model_is_dir(path)) {
        join(path, "kepler.json", out, cap);
        return out;
    }
    dir_of(path, out, cap);
    join(out, "kepler.json", out, cap);
    return out;
}

void model_root_dir(const char *path, char *out, size_t cap) {
    if (model_is_dir(path)) { snprintf(out, cap, "%s", path); return; }
    dir_of(path, out, cap);
}

const char *model_side_path(const char *model, const char *name,
                            char *out, size_t cap) {
    if (!name) { out[0] = 0; return out; }
    if (name[0] == '/') { snprintf(out, cap, "%s", name); return out; }
    if (model_is_dir(model)) {
        join(model, name, out, cap);
        return out;
    }
    dir_of(model, out, cap);
    join(out, name, out, cap);
    return out;
}

// 1: manifest exists, matches kind/family and its graph exists.
// 0: manifest exists but is invalid/mismatched or the graph is missing.
// -1: no manifest at dir/kepler.json.
static int installed_manifest_ok(const char *dir, const char *kind,
                                 const char *file_key,
                                 const char *default_graph) {
    char mp[1024], err[256];
    model_manifest_path(dir, NULL, mp, sizeof mp);
    KeplerManifest mf;
    int rc = manifest_load(&mf, mp, err, sizeof err);
    if (rc > 0) return -1;
    if (rc < 0) return 0;
    const char *k = manifest_get(&mf, "kind");
    int ok = !k || !*k || !strcmp(k, kind);
    const char *fam = manifest_get(&mf, "family");
    if (ok && fam && *fam && !kllm_family_find(kind, fam)) ok = 0;
    const char *g = manifest_get(&mf, file_key ? file_key : "graph");
    if (ok) {
        if (!g || !*g) g = default_graph ? default_graph : "model.onnx";
        char gp[1024];
        model_side_path(dir, g, gp, sizeof gp);
        ok = model_exists(gp);
    }
    manifest_free(&mf);
    return ok ? 1 : 0;
}

int model_find_installed(const char *kind, const char *const *preferred,
                         const char *file_key, const char *default_graph,
                         char *out, size_t cap) {
    if (!kind || !*kind || !out || cap == 0) return 0;
    out[0] = 0;
    const char *home = getenv("HOME");
    if (!home || !*home) return 0;
    const char *dg = default_graph ? default_graph : "model.onnx";
    const char *fk = file_key ? file_key : "graph";
    char base[1024];
    if (snprintf(base, sizeof base, "%s/.local/share/kepler/%s", home, kind) >=
        (int)sizeof base)
        return 0;
    if (!model_is_dir(base)) return 0;

    // Historical names keep their precedence and may predate kepler.json.
    for (int i = 0; preferred && preferred[i]; i++) {
        char d[1024], gp[1024];
        if (snprintf(d, sizeof d, "%s/%s", base, preferred[i]) >= (int)sizeof d)
            continue;
        if (!model_is_dir(d)) continue;
        int st = installed_manifest_ok(d, kind, fk, dg);
        if (st == 1) { snprintf(out, cap, "%s", d); return 1; }
        if (st == -1) {
            model_side_path(d, dg, gp, sizeof gp);
            if (model_exists(gp)) { snprintf(out, cap, "%s", d); return 1; }
        }
    }

    // The kind directory itself may be one model rather than a container.
    if (installed_manifest_ok(base, kind, fk, dg) == 1) {
        snprintf(out, cap, "%s", base);
        return 1;
    }

    DIR *dp = opendir(base);
    if (!dp) return 0;
    char **names = NULL;
    size_t n = 0, cap_n = 0;
    struct dirent *e;
    while ((e = readdir(dp)) != NULL) {
        if (e->d_name[0] == '.') continue;
        char sub[1024];
        if (snprintf(sub, sizeof sub, "%s/%s", base, e->d_name) >=
            (int)sizeof sub)
            continue;
        if (!model_is_dir(sub)) continue;
        if (n == cap_n) {
            size_t nc = cap_n ? cap_n * 2 : 16;
            char **p = realloc(names, nc * sizeof *p);
            if (!p) break;
            names = p;
            cap_n = nc;
        }
        names[n] = strdup(e->d_name);
        if (!names[n]) break;
        n++;
    }
    closedir(dp);

    // Lexicographic order makes discovery deterministic across filesystems
    // and readdir implementations.
    for (size_t i = 1; i < n; i++) {
        char *key = names[i];
        size_t j = i;
        while (j > 0 && strcmp(names[j - 1], key) > 0) {
            names[j] = names[j - 1];
            j--;
        }
        names[j] = key;
    }

    int found = 0;
    for (size_t i = 0; i < n && !found; i++) {
        char d[1024];
        if (snprintf(d, sizeof d, "%s/%s", base, names[i]) >= (int)sizeof d)
            continue;
        if (installed_manifest_ok(d, kind, fk, dg) == 1) {
            snprintf(out, cap, "%s", d);
            found = 1;
        }
    }
    for (size_t i = 0; i < n; i++) free(names[i]);
    free(names);
    return found;
}

int model_check_manifest(const char *manifest_path, const KeplerManifest *m,
                         const char *kind, char *err, size_t cap) {
    const char *k = manifest_get(m, "kind");
    if (k && *k && strcmp(k, kind)) {
        snprintf(err, cap, "%s: %s: manifest kind '%s', expected '%s'",
                 kind, manifest_path, k, kind);
        return -1;
    }
    const char *fam = manifest_get(m, "family");
    if (fam && *fam && !kllm_family_find(kind, fam))
        fprintf(stderr, "[%s] unknown family '%s'; tools/model_info --list "
                        "shows the supported ones\n", kind, fam);
    return 0;
}
