// model_info — inspect a model directory's kepler.json and the family list.
//
//   model_info --list          families the engine knows, with status
//   model_info DIR|FILE        read DIR/kepler.json (or the model's sibling),
//                              print kind/family/status and check that the
//                              files it names exist
//
// This is the data-driven half of adding a model: a new checkpoint of a
// known family should be describable and checkable without opening the graph.
#include "families.h"
#include "manifest.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static void list_families(void) {
    printf("%-8s %-12s %-13s %s\n", "kind", "family", "status", "note");
    for (int i = 0; i < kllm_family_count(); i++) {
        const KllmFamily *f = kllm_family_at(i);
        printf("%-8s %-12s %-13s %s\n", f->kind, f->name, f->status, f->note);
    }
}

static const char *sibling_manifest(const char *path, char *out, size_t cap) {
    struct stat st;
    if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
        snprintf(out, cap, "%s/kepler.json", path);
        return out;
    }
    const char *slash = strrchr(path, '/');
    if (!slash) { snprintf(out, cap, "kepler.json"); return out; }
    size_t d = (size_t)(slash - path) + 1;
    if (d >= cap) d = cap - 1;
    memcpy(out, path, d);
    snprintf(out + d, cap - d, "kepler.json");
    return out;
}

static int check_file(const char *dir, const char *name) {
    if (!name || !*name) return 0;
    char p[1024];
    if (name[0] == '/') snprintf(p, sizeof p, "%s", name);
    else snprintf(p, sizeof p, "%s/%s", dir, name);
    struct stat st;
    if (stat(p, &st) == 0) {
        printf("  file %-10s %s\n", name, p);
        return 1;
    }
    printf("  MISSING %-7s %s\n", name, p);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--list")) {
        list_families();
        return 0;
    }
    if (argc != 2) {
        fprintf(stderr, "usage: %s --list | DIR|FILE\n", argv[0]);
        return 2;
    }

    char mpath[1024];
    sibling_manifest(argv[1], mpath, sizeof mpath);
    char err[256];
    KeplerManifest m;
    int rc = manifest_load(&m, mpath, err, sizeof err);
    if (rc > 0) {
        fprintf(stderr, "model_info: no %s\n", mpath);
        return 1;
    }
    if (rc < 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }

    const char *kind = manifest_get(&m, "kind");
    const char *fam = manifest_get(&m, "family");
    printf("manifest %s\n", mpath);
    printf("  kind     %s\n", kind && *kind ? kind : "(not set)");
    printf("  family   %s\n", fam && *fam ? fam : "(not set)");
    if (kind && *kind && fam && *fam) {
        const KllmFamily *f = kllm_family_find(kind, fam);
        if (f) printf("  status   %s: %s\n", f->status, f->note);
        else printf("  status   unknown family (see --list)\n");
    }

    // The directory whose files the manifest names.
    char dir[1024];
    struct stat st;
    if (stat(argv[1], &st) == 0 && S_ISDIR(st.st_mode))
        snprintf(dir, sizeof dir, "%s", argv[1]);
    else {
        const char *slash = strrchr(mpath, '/');
        if (slash) {
            size_t d = (size_t)(slash - mpath);
            if (d >= sizeof dir) d = sizeof dir - 1;
            memcpy(dir, mpath, d);
            dir[d] = 0;
        } else {
            snprintf(dir, sizeof dir, ".");
        }
    }

    int missing = 0;
    const char *files[] = { "graph", "vocab", "mel", "mmproj" };
    for (int i = 0; i < 4; i++) {
        const char *name = manifest_get(&m, files[i]);
        if (name && *name && !check_file(dir, name)) missing++;
    }
    int rate = manifest_int(&m, "rate", 0);
    if (rate) printf("  rate     %d\n", rate);
    manifest_free(&m);
    return missing ? 1 : 0;
}
