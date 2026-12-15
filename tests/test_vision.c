// test_vision — the Qwen3.5-VL CLIP tower on a deterministic fixture.
//
// The encoder was checked against llama.cpp when it was written, but that
// comparison lived outside the repo. A model file is not in git either, so
// this test uses the mmproj next to the models when present and otherwise
// reports a skip. What it pins down is what breaks silently: the projector
// width, the patch/merge geometry, preprocessing to a multiple of
// patch*merge, finite and repeatable embeddings, and a difference between two
// different images (a constant encoder would otherwise look healthy).
#include "vision.h"
#include "vision_find.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static unsigned char *pattern(int w, int h, int variant) {
    unsigned char *rgb = malloc((size_t)w * h * 3);
    if (!rgb) return NULL;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++) {
                int v;
                if (variant == 0) v = (x * 7 + y * 13 + c * 29) & 255;
                else v = ((x / 8 + y / 8 + c) % 2) ? 0 : 255;
                rgb[((size_t)y * w + x) * 3 + c] = (unsigned char)v;
            }
    return rgb;
}

static int all_finite(const float *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!isfinite(p[i])) return 0;
    return 1;
}

static void write_file(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    if (f) { fputs(text, f); fclose(f); }
}

static void mkdirs(const char *path) {
    char buf[512];
    snprintf(buf, sizeof buf, "%s", path);
    for (char *p = buf + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(buf, 0700);
        *p = '/';
    }
    mkdir(buf, 0700);
}

// kepler.json handling needs no model: a wrong kind must be refused before
// the graph is touched, and a directory without a manifest must name the file
// it looked for instead of silently picking something.
static void manifest_checks(void) {
    char root[] = "/tmp/kepler-vision-manifest-XXXXXX";
    if (!mkdtemp(root)) { check(0, "temp manifest dir"); return; }

    char p[512];
    snprintf(p, sizeof p, "%s/kepler.json", root);
    write_file(p, "{\"kind\":\"asr\",\"mmproj\":\"alt.gguf\"}\n");
    check(vision_load(root) == NULL, "foreign manifest kind is refused");
    check(vision_error() && strstr(vision_error(), "expected 'vision'"),
          "foreign kind error names the expected kind");

    snprintf(p, sizeof p, "%s/kepler.json", root);
    write_file(p, "{\"kind\":\"vision\",\"mmproj\":\"alt.gguf\"}\n");
    check(vision_load(root) == NULL, "named mmproj that is missing fails");
    check(vision_error() && strstr(vision_error(), "alt.gguf"),
          "missing mmproj error names the file");

    snprintf(p, sizeof p, "%s/kepler.json", root);
    write_file(p, "{ not json\n");
    check(vision_load(root) == NULL, "malformed manifest fails");
    check(vision_error() && strstr(vision_error(), "kepler.json"),
          "malformed manifest error names the file");

    // Without a manifest a directory means the conventional mmproj.gguf.
    snprintf(p, sizeof p, "%s/kepler.json", root);
    unlink(p);
    check(vision_load(root) == NULL, "directory without a manifest fails");
    check(vision_error() && strstr(vision_error(), "mmproj.gguf"),
          "default name is reported");

    // A file path with a sibling manifest of another kind is refused too.
    snprintf(p, sizeof p, "%s/model.gguf", root);
    write_file(p, "not a gguf");
    snprintf(p, sizeof p, "%s/kepler.json", root);
    write_file(p, "{\"kind\":\"tts\"}\n");
    snprintf(p, sizeof p, "%s/model.gguf", root);
    check(vision_load(p) == NULL, "sibling manifest of another kind is refused");
    check(vision_error() && strstr(vision_error(), "expected 'vision'"),
          "sibling kind error names the expected kind");

    // Default discovery: env wins, then an installed directory whose
    // kepler.json names an existing mmproj, found without opening GGUF.
    char home[] = "/tmp/kepler-vision-home-XXXXXX";
    if (mkdtemp(home)) {
        char *old_home = getenv("HOME");
        char *saved = old_home ? strdup(old_home) : NULL;
        setenv("HOME", home, 1);
        unsetenv("KEPLER_VISION_MMPROJ");
        check(vision_default_mmproj() == NULL, "no installed vision -> no default");
        char vd[512], vp[512], want[512];
        snprintf(vd, sizeof vd, "%s/.local/share/kepler/vision/custom", home);
        mkdirs(vd);
        snprintf(vp, sizeof vp, "%s/kepler.json", vd);
        write_file(vp, "{\"kind\":\"vision\",\"family\":\"qwen3vl\","
                       "\"mmproj\":\"proj.gguf\"}\n");
        check(vision_default_mmproj() == NULL,
              "installed manifest with missing mmproj is skipped");
        snprintf(vp, sizeof vp, "%s/proj.gguf", vd);
        write_file(vp, "not a gguf");
        snprintf(want, sizeof want, "%s", vd);
        const char *def = vision_default_mmproj();
        check(def && !strcmp(def, want),
              "installed vision directory is discovered by default");
        setenv("KEPLER_VISION_MMPROJ", "/explicit/proj.gguf", 1);
        def = vision_default_mmproj();
        check(def && !strcmp(def, "/explicit/proj.gguf"),
              "KEPLER_VISION_MMPROJ overrides installed discovery");
        unsetenv("KEPLER_VISION_MMPROJ");
        if (saved) { setenv("HOME", saved, 1); free(saved); }
        else unsetenv("HOME");
        char hcmd[600];
        snprintf(hcmd, sizeof hcmd, "rm -rf '%s'", home);
        if (system(hcmd)) { /* best effort */ }
    }

    char cmd[600];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    if (system(cmd)) { /* best effort */ }
}

// Projector metadata peek and compatibility-aware discovery need no model
// weights: a manifest directory in an immediate subdirectory points at the
// real mmproj when this test runs.
static void find_checks(const char *mmproj, int dim) {
    int pd = -1;
    char err[256] = "";
    check(vision_peek_dim(mmproj, &pd, err, sizeof err) == 0 && pd == dim,
          "peek: mmproj projector width matches");
    check(vision_peek_dim("/nonexistent/mmproj.gguf", &pd, err, sizeof err) == -1 &&
          err[0], "peek: missing file fails with a reason");

    char root[] = "/tmp/kepler-vision-find-XXXXXX";
    if (!mkdtemp(root)) return;
    char sub[512], mf[1100];
    snprintf(sub, sizeof sub, "%s/vl", root);
    mkdirs(sub);
    snprintf(mf, sizeof mf, "%s/kepler.json", sub);
    char body[1300];
    snprintf(body, sizeof body,
             "{\"kind\":\"vision\",\"family\":\"qwen3vl\",\"mmproj\":\"%s\"}\n",
             mmproj);
    write_file(mf, body);

    char out[1024] = "", why[512] = "";
    check(vision_find_for_model(root, dim, NULL, out, sizeof out, why, sizeof why) == 0 &&
          !strcmp(out, sub), "find: compatible mmproj in subdirectory manifest");
    check(vision_peek_dim(sub, &pd, err, sizeof err) == 0 && pd == dim,
          "peek: directory manifest resolves the projector");
    check(vision_find_for_model(root, dim + 1, NULL, out, sizeof out, why, sizeof why) == -1 &&
          strstr(why, "no mmproj matching model embedding") &&
          strstr(why, "output"), "find: mismatch names both widths");
    check(vision_find_for_model(root, dim, "/explicit/proj.gguf", out, sizeof out,
                                why, sizeof why) == 0 &&
          !strcmp(out, "/explicit/proj.gguf"), "find: explicit path wins");

    char cmd[600];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    if (system(cmd)) { /* best effort */ }
}

int main(void) {
    manifest_checks();

    const char *mmproj = getenv("KEPLER_VISION_MMPROJ");
    char path[512];
    if (!mmproj || !*mmproj) {
        const char *home = getenv("HOME");
        if (!home) { printf("vision: no HOME, skipped\n"); return 0; }
        snprintf(path, sizeof path,
                 "%s/models/qwen35vl/mmproj-0.8B-F16.gguf", home);
        mmproj = path;
    }
    FILE *f = fopen(mmproj, "rb");
    if (!f) {
        printf("vision: mmproj not found (%s), skipped\n", mmproj);
        return 0;
    }
    fclose(f);

    check(vision_load("/nonexistent/mmproj.gguf") == NULL,
          "missing mmproj fails");
    check(vision_error() != NULL && *vision_error(), "error has a reason");

    VisionEngine *v = vision_load(mmproj);
    check(v != NULL, "mmproj loads");
    if (!v) {
        printf("vision: %s\n", vision_error());
        printf("test_vision: %d failure(s)\n", fails);
        return 1;
    }

    int dim = vision_text_dim(v);
    find_checks(mmproj, dim);

    // The same file reached through a model directory and kepler.json.
    {
        char root[] = "/tmp/kepler-vision-dir-XXXXXX";
        if (mkdtemp(root)) {
            char j[1200];
            snprintf(j, sizeof j, "%s/kepler.json", root);
            char text[1400];
            snprintf(text, sizeof text,
                     "{\"kind\":\"vision\",\"family\":\"qwen3vl\","
                     "\"mmproj\":\"%s\"}\n", mmproj);
            write_file(j, text);
            VisionEngine *vd = vision_load(root);
            check(vd != NULL, "directory manifest loads the mmproj");
            check(vd && vision_text_dim(vd) == dim,
                  "directory manifest gives the same projector");
            vision_free(vd);
            char cmd[600];
            snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
            if (system(cmd)) { /* best effort */ }
        }
    }

    int patch = vision_patch_size(v);
    int merge = vision_merge(v);
    int img = vision_image_size(v);
    check(dim > 0, "projector width is positive");
    check(patch > 0 && merge > 0 && img > 0, "geometry is positive");
    check(vision_ram_mb(v) > 0, "weights are accounted");

    // Target size snaps to a multiple of patch*merge and scales tiny inputs up.
    int tw = 0, th = 0, align = patch * merge;
    vision_target_size(v, 64, 48, &tw, &th);
    check(tw > 0 && th > 0, "target size is positive");
    check(tw % align == 0 && th % align == 0,
          "target size is a multiple of patch*merge");
    int tiny_w = 0, tiny_h = 0;
    vision_target_size(v, 3, 2, &tiny_w, &tiny_h);
    check(tiny_w >= align && tiny_h >= align, "tiny input is scaled up");

    // The same pixels must encode to the same floats on every run.
    int w = 64, h = 48;
    unsigned char *rgb0 = pattern(w, h, 0), *rgb1 = pattern(w, h, 1);
    check(rgb0 && rgb1, "fixtures allocated");
    if (rgb0 && rgb1) {
        float *pix0 = NULL, *pix1 = NULL;
        int tw0 = 0, th0 = 0, tw1 = 0, th1 = 0;
        check(vision_preprocess(v, rgb0, w, h, &pix0, &tw0, &th0) == 0,
              "preprocess fixture 0");
        check(tw0 % align == 0 && th0 % align == 0,
              "preprocessed size is aligned");
        size_t npix = (size_t)3 * (size_t)tw0 * (size_t)th0;
        check(pix0 && all_finite(pix0, npix), "pixels are finite");

        float *e0 = NULL, *e0b = NULL, *e1 = NULL;
        int n0 = 0, n0b = 0, n1 = 0;
        check(vision_encode(v, pix0, tw0, th0, &e0, &n0) == 0,
              "encode fixture 0");
        int want = (tw0 / align) * (th0 / align);
        check(n0 == want, "token count matches the merged patch grid");
        size_t ne = (size_t)n0 * (size_t)dim;
        check(e0 && all_finite(e0, ne), "embedding is finite");

        check(vision_encode(v, pix0, tw0, th0, &e0b, &n0b) == 0 &&
              n0b == n0 && e0b && !memcmp(e0, e0b, ne * sizeof *e0),
              "same pixels encode to the same embedding");

        check(vision_preprocess(v, rgb1, w, h, &pix1, &tw1, &th1) == 0,
              "preprocess fixture 1");
        check(vision_encode(v, pix1, tw1, th1, &e1, &n1) == 0 &&
              n1 == (tw1 / align) * (th1 / align),
              "encode fixture 1");
        int diff = 0;
        if (e1 && n1 == n0)
            for (size_t i = 0; i < ne; i++)
                if (e1[i] != e0[i]) { diff = 1; break; }
        check(diff, "different images encode differently");

        free(e0); free(e0b); free(e1);
        free(pix0); free(pix1);
    }
    free(rgb0); free(rgb1);
    vision_free(v);

    printf(fails ? "test_vision: %d failure(s)\n"
                 : "test_vision: all checks passed\n", fails);
    return fails ? 1 : 0;
}
