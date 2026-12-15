// model_dir.c — see model_dir.h.
#include "model_dir.h"

#include "families.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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
