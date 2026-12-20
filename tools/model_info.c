// model_info — inspect a model directory's kepler.json and the family list.
//
//   model_info --list          families the engine knows, with status
//   model_info DIR|FILE        read DIR/kepler.json (or the model's sibling),
//                              print kind/family/status and check that the
//                              files it names exist
//   model_info --scan DIR      find every kepler.json under DIR and print a
//                              one-line status for each (autodiscovery)
//
// This is the data-driven half of adding a model: a new checkpoint of a
// known family should be describable and checkable without opening the graph.
#include "families.h"
#include "manifest.h"
#include "model_dir.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static void list_families(void) {
    printf("%-8s %-12s %-13s %-34s %s\n", "kind", "family", "status",
           "run", "note");
    for (int i = 0; i < kllm_family_count(); i++) {
        const KllmFamily *f = kllm_family_at(i);
        printf("%-8s %-12s %-13s %-34s %s\n", f->kind, f->name, f->status,
               f->run, f->note);
    }
}

static int check_file(const char *dir, const char *name, int verbose) {
    if (!name || !*name) return 0;
    char p[1024];
    model_side_path(dir, name, p, sizeof p);
    struct stat st;
    if (stat(p, &st) == 0) {
        if (verbose) printf("  file %-10s %s\n", name, p);
        return 1;
    }
    printf("MISSING %-8s %s\n", name, p);
    return 0;
}

// Directory whose files the manifest names: the argument itself when it is a
// directory, otherwise the manifest's parent (for DIR/kepler.json that is DIR).
static void manifest_dir(const char *arg, const char *mpath, char *out, size_t cap) {
    if (model_is_dir(arg)) { snprintf(out, cap, "%s", arg); return; }
    const char *slash = strrchr(mpath, '/');
    if (!slash) { snprintf(out, cap, "."); return; }
    size_t d = (size_t)(slash - mpath);
    if (d == 0) d = 1;
    if (d >= cap) d = cap - 1;
    memcpy(out, mpath, d);
    out[d] = 0;
}

// 0 when the manifest is readable and its named files exist.
static int inspect(const char *arg, int verbose) {
    char mpath[1024];
    model_manifest_path(arg, NULL, mpath, sizeof mpath);
    char err[256];
    KeplerManifest m;
    int rc = manifest_load(&m, mpath, err, sizeof err);
    if (rc > 0) {
        if (verbose) fprintf(stderr, "model_info: no %s\n", mpath);
        return 1;
    }
    if (rc < 0) {
        if (verbose) fprintf(stderr, "%s\n", err);
        else printf("BAD     %s\n", err);
        return 1;
    }

    const char *kind = manifest_get(&m, "kind");
    const char *fam = manifest_get(&m, "family");
    const KllmFamily *f = (kind && *kind && fam && *fam)
                          ? kllm_family_find(kind, fam) : NULL;

    if (verbose) {
        printf("manifest %s\n", mpath);
        printf("  kind     %s\n", kind && *kind ? kind : "(not set)");
        printf("  family   %s\n", fam && *fam ? fam : "(not set)");
        if (f) {
            printf("  status   %s: %s\n", f->status, f->note);
            printf("  run      %s\n", f->run);
        } else if (kind && *kind && fam && *fam) {
            printf("  status   unknown family (see --list)\n");
        }
    }

    char dir[1024];
    manifest_dir(arg, mpath, dir, sizeof dir);

    int missing = 0;
    const char *files[] = { "graph", "decoder", "joint", "vocab", "mel", "mmproj" };
    for (int i = 0; i < (int)(sizeof files / sizeof files[0]); i++) {
        const char *name = manifest_get(&m, files[i]);
        if (name && *name && !check_file(dir, name, verbose)) missing++;
    }
    if (verbose) {
        int rate = manifest_int(&m, "rate", 0);
        if (rate) printf("  rate     %d\n", rate);
    } else {
        printf("%-7s %s/%s %-11s %s\n",
               missing ? "MISSING" : "ok",
               kind && *kind ? kind : "?",
               fam && *fam ? fam : "?",
               f ? f->status : "unknown", dir);
    }
    manifest_free(&m);
    return missing ? 1 : 0;
}

// Recursively inspect every kepler.json under root. Symlinked directories are
// not followed: an installed model is a real directory, and following links
// here would only add loops.
static int scan(const char *root, int depth) {
    int bad = 0;
    char p[1024];
    snprintf(p, sizeof p, "%s/kepler.json", root);
    struct stat st;
    if (stat(p, &st) == 0 && S_ISREG(st.st_mode)) bad += inspect(root, 0);
    if (depth >= 6) return bad;

    DIR *d = opendir(root);
    if (!d) return bad;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (e->d_name[0] == '.') continue;
        char sub[1024];
        snprintf(sub, sizeof sub, "%s/%s", root, e->d_name);
        if (lstat(sub, &st) != 0 || !S_ISDIR(st.st_mode)) continue;
        bad += scan(sub, depth + 1);
    }
    closedir(d);
    return bad;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--list")) {
        list_families();
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "--scan")) {
        if (!model_is_dir(argv[2])) {
            fprintf(stderr, "model_info: %s is not a directory\n", argv[2]);
            return 2;
        }
        int bad = scan(argv[2], 0);
        if (!bad) printf("model_info: all manifests complete\n");
        return bad ? 1 : 0;
    }
    if (argc != 2) {
        fprintf(stderr, "usage: %s --list | --scan DIR | DIR|FILE\n", argv[0]);
        return 2;
    }
    return inspect(argv[1], 1) ? 1 : 0;
}
