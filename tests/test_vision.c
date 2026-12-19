// test_vision — the Qwen3.5-VL CLIP and Gemma 4 vision towers on
// deterministic fixtures (including CPU/GPU parity when a card is present).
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
#include "onnx_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdint.h>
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

// Metadata-only GGUF header: enough for vision_find_for_model's architecture
// and embedding-width checks without weights.
static void put_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void put_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void put_str(FILE *f, const char *s) {
    uint64_t n = strlen(s);
    put_u64(f, n);
    fwrite(s, 1, (size_t)n, f);
}
static void write_peek_model(const char *path, const char *arch, uint32_t embd) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite("GGUF", 1, 4, f);
    put_u32(f, 3);
    put_u64(f, 0);   // tensors
    put_u64(f, 2);   // metadata entries
    put_str(f, "general.architecture");
    put_u32(f, 8);   // string
    put_str(f, arch);
    char key[96];
    snprintf(key, sizeof key, "%s.embedding_length", arch);
    put_str(f, key);
    put_u32(f, 4);   // u32
    put_u32(f, embd);
    // gguf_open requires the tensor-data alignment padding to be present even
    // when the header declares zero tensors.
    long pos = ftell(f);
    while (pos > 0 && pos % 32) { fputc(0, f); pos++; }
    fclose(f);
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


// Gemma 4 vision tower ("gemma4v"): 16-layer ViT, 3x3 pooling, 48-pixel
// alignment. Like the Qwen check this is structural (model files are not in
// git): projector width, geometry, token count, finite repeatable embeddings
// and a difference between two images.
static float *planar_pattern(int w, int h, int variant) {
    float *pix = malloc((size_t)3 * w * h * sizeof *pix);
    if (!pix) return NULL;
    const size_t plane = (size_t)w * h;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++) {
                int v = variant == 0 ? (x * 7 + y * 13 + c * 29) & 255
                                     : ((x / 4 + y / 6 + c) & 1) ? 0 : 255;
                pix[(size_t)c * plane + (size_t)y * w + x] = (float)v / 255.0f;
            }
    return pix;
}

static double emb_rel(const float *a, const float *b, size_t n) {
    double ss = 0.0, se = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)a[i] - b[i];
        ss += (double)a[i] * a[i];
        se += d * d;
    }
    return ss > 0 ? sqrt(se / ss) : (se == 0 ? 0.0 : 1e9);
}

static void gemma4_checks(const char *mmproj) {
    // The structural checks below run on the CPU reference; the GPU tower is
    // compared against them explicitly when a card is available.
    char envsave[16] = "";
    const char *ge = getenv("KEPLER_VISION_GPU");
    if (ge) snprintf(envsave, sizeof envsave, "%s", ge);
    setenv("KEPLER_VISION_GPU", "0", 1);
    int pd = -1, pa = -1;
    char err[256] = "";
    check(vision_peek_dim(mmproj, &pd, err, sizeof err) == 0 && pd == 1536,
          "gemma4 peek: projector width matches");
    check(vision_peek_arch(mmproj, &pa, err, sizeof err) == 0 &&
          pa == VISION_ARCH_GEMMA4V, "gemma4 peek: projector architecture");
    VisionEngine *v = vision_load(mmproj);
    check(v != NULL, "gemma4 mmproj loads");
    if (!v) { printf("gemma4: %s\n", vision_error()); return; }
    check(vision_arch(v) == VISION_ARCH_GEMMA4V, "gemma4 arch tag");
    check(vision_text_dim(v) == 1536, "gemma4 projector width");
    check(vision_patch_size(v) == 16 && vision_merge(v) == 3 &&
          vision_image_size(v) == 224, "gemma4 patch/merge/image size");

    int tw = 0, th = 0;
    vision_target_size(v, 96, 96, &tw, &th);
    check(tw == 432 && th == 432, "gemma4 tiny input scales to min pixels");
    vision_target_size(v, 120, 3000, &tw, &th);
    check(tw == 144 && th == 3024,
          "gemma4 target size rounds half away and aligns to 48");

    unsigned char *rgb = pattern(60, 40, 0);
    float *pix = NULL;
    int ptw = 0, pth = 0;
    check(rgb != NULL && vision_preprocess(v, rgb, 60, 40, &pix, &ptw, &pth) == 0,
          "gemma4 preprocess");
    check(ptw % 48 == 0 && pth % 48 == 0 && all_finite(pix, (size_t)3 * ptw * pth),
          "gemma4 preprocessed pixels aligned and finite");
    free(pix);
    free(rgb);

    float *p48a = planar_pattern(48, 48, 0);
    float *p48b = planar_pattern(48, 48, 1);
    float *p96 = planar_pattern(96, 96, 0);
    check(p48a && p48b && p96, "gemma4 fixtures allocated");
    if (p48a && p48b && p96) {
        float *e0 = NULL, *e0b = NULL, *e1 = NULL, *e96 = NULL;
        int n0 = 0, n0b = 0, n1 = 0, n96 = 0;
        check(vision_encode(v, p48a, 48, 48, &e0, &n0) == 0 && n0 == 1,
              "gemma4 encode 48x48 gives one token");
        check(e0 && all_finite(e0, 1536), "gemma4 48x48 embedding finite");
        check(vision_encode(v, p48a, 48, 48, &e0b, &n0b) == 0 &&
              n0b == n0 && e0b && !memcmp(e0, e0b, 1536 * sizeof *e0),
              "gemma4 same pixels encode identically");
        check(vision_encode(v, p48b, 48, 48, &e1, &n1) == 0 && n1 == 1,
              "gemma4 encode second 48x48 image");
        int diff = 0;
        if (e1) for (int i = 0; i < 1536; i++)
            if (e1[i] != e0[i]) { diff = 1; break; }
        check(diff, "gemma4 different images encode differently");
        check(vision_encode(v, p96, 96, 96, &e96, &n96) == 0 &&
              n96 == (96 / 48) * (96 / 48) &&
              all_finite(e96, (size_t)n96 * 1536),
              "gemma4 96x96 gives a 2x2 grid of merged tokens");
        if (og_init() == 0) {
            setenv("KEPLER_VISION_GPU", "1", 1);
            float *g0 = NULL, *g96 = NULL;
            int gn0 = 0, gn96 = 0;
            check(vision_encode(v, p48a, 48, 48, &g0, &gn0) == 0 &&
                  gn0 == 1 && g0 && all_finite(g0, 1536),
                  "gemma4 gpu 48x48 matches shape");
            check(vision_encode(v, p96, 96, 96, &g96, &gn96) == 0 &&
                  gn96 == 4 && g96 && all_finite(g96, 4 * 1536),
                  "gemma4 gpu 96x96 matches shape");
            double r0 = (e0 && g0 && gn0 == 1) ? emb_rel(e0, g0, 1536) : 1e9;
            double r96 = (e96 && g96 && gn96 == 4)
                             ? emb_rel(e96, g96, 4 * 1536) : 1e9;
            check(r0 < 1e-4, "gemma4 gpu 48x48 close to CPU");
            check(r96 < 1e-4, "gemma4 gpu 96x96 close to CPU");
            if (r0 >= 1e-4 || r96 >= 1e-4)
                printf("  gpu rel L2: 48x48 %.3e, 96x96 %.3e\n", r0, r96);
            free(g0); free(g96);
            setenv("KEPLER_VISION_GPU", "0", 1);
        }
        float *bad = NULL;
        int nbad = 0;
        check(vision_encode(v, p96, 50, 50, &bad, &nbad) != 0 &&
              vision_error() && *vision_error(),
              "gemma4 rejects unaligned size with a reason");
        free(e0); free(e0b); free(e1); free(e96);
    }
    free(p48a); free(p48b); free(p96);
    vision_free(v);
    if (ge) setenv("KEPLER_VISION_GPU", envsave, 1);
    else unsetenv("KEPLER_VISION_GPU");

    // Discovery matches the projector architecture, not just the output
    // width: a Gemma 4 model must skip a qwen3vl_merger projector even when
    // widths match, and a Qwen model must not accept gemma4v.
    char abs[PATH_MAX];
    if (realpath(mmproj, abs)) {
        char root[] = "/tmp/kepler-vision-arch-XXXXXX";
        if (mkdtemp(root)) {
            char sub[512], mf[1200], body[PATH_MAX + 160];
            snprintf(sub, sizeof sub, "%s/proj", root);
            mkdirs(sub);
            snprintf(mf, sizeof mf, "%s/kepler.json", sub);
            snprintf(body, sizeof body,
                     "{\"kind\":\"vision\",\"family\":\"gemma4v\","
                     "\"mmproj\":\"%s\"}\n", abs);
            write_file(mf, body);
            char gm[600], qm[600], out[1024] = "", why[512] = "";
            snprintf(gm, sizeof gm, "%s/gemma4.gguf", root);
            snprintf(qm, sizeof qm, "%s/qwen.gguf", root);
            write_peek_model(gm, "gemma4", 1536);
            write_peek_model(qm, "qwen35", 1536);
            check(vision_find_for_model(gm, 1536, NULL, out, sizeof out,
                                        why, sizeof why) == 0 &&
                  !strcmp(out, sub),
                  "gemma4 find: selects gemma4v for a gemma4 model");
            out[0] = 0; why[0] = 0;
            check(vision_find_for_model(qm, 1536, NULL, out, sizeof out,
                                        why, sizeof why) == -1 &&
                  strstr(why, "architecture"),
                  "gemma4 find: rejects gemma4v for a Qwen model");

            // A prefixed projector name in the model's own directory
            // ("gemma-4-E2B-it-mmproj-F16.gguf") is discovered too.
            char linkp[700], ownroot[] = "/tmp/kepler-vision-own-XXXXXX";
            char cmd[600];
            if (mkdtemp(ownroot)) {
                char ownm[600];
                snprintf(ownm, sizeof ownm, "%s/gemma4.gguf", ownroot);
                write_peek_model(ownm, "gemma4", 1536);
                snprintf(linkp, sizeof linkp,
                         "%s/gemma-4-E2B-it-mmproj-F16.gguf", ownroot);
                if (symlink(abs, linkp) == 0) {
                    out[0] = 0; why[0] = 0;
                    check(vision_find_for_model(ownm, 1536, NULL, out,
                                                sizeof out, why, sizeof why) == 0 &&
                          !strcmp(out, linkp),
                          "gemma4 find: discovers a -mmproj- GGUF next to the model");
                }
                snprintf(cmd, sizeof cmd, "rm -rf '%s'", ownroot);
                if (system(cmd)) { /* best effort */ }
            }
            snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
            if (system(cmd)) { /* best effort */ }
        }
    }
}

int main(void) {
    manifest_checks();
    if (getenv("KLLM_TEST_FAST")) {
        printf("vision: checkpoint checks skipped (KLLM_TEST_FAST)\n");
        printf(fails ? "test_vision: %d failure(s)\n"
                     : "test_vision: all checks passed\n", fails);
        return fails ? 1 : 0;
    }

    {
        const char *home = getenv("HOME");
        char gp[512] = "";
        const char *gmm = getenv("KEPLER_GEMMA4_VISION_MMPROJ");
        if (!gmm || !*gmm) {
            if (home) snprintf(gp, sizeof gp,
                               "%s/models/gemma-4-E2B-it-mmproj-F16.gguf", home);
            gmm = gp[0] ? gp : NULL;
        }
        FILE *gf = gmm ? fopen(gmm, "rb") : NULL;
        if (gf) {
            fclose(gf);
            gemma4_checks(gmm);
        } else {
            printf("gemma4 vision: mmproj not found (%s), skipped\n",
                   gmm ? gmm : "(no HOME)");
        }
    }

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
