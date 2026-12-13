// vision_probe — encode a test image or file and dump raw embeddings.
// Usage: vision_probe mmproj out.bin W H pattern|@file
#include "vision.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s mmproj out.bin W H pattern|@file\n", argv[0]);
        return 2;
    }
    int W = atoi(argv[3]), H = atoi(argv[4]);
    const char *what = argv[5];
    double t0 = now();
    VisionEngine *v = vision_load(argv[1]);
    if (!v) { fprintf(stderr, "%s\n", vision_error()); return 1; }
    fprintf(stderr, "loaded in %.2fs: C=%d F=%d L=%d H=%d dim=%d\n",
            now() - t0, 0, 0, 0, 0, vision_text_dim(v));

    float *out = NULL;
    int nt = 0;
    unsigned char *rgb = NULL;
    int raw = 0;
    if (!strncmp(what, "raw", 3)) { raw = 1; what += 3; }
    if (what[0] == '@') {
        const char *path = what + 1;
        int iw, ih;
        if (vision_image_load(path, &rgb, &iw, &ih)) { fprintf(stderr, "%s\n", vision_error()); return 1; }
        W = iw; H = ih;
    } else {
        rgb = malloc((size_t)W * H * 3);
        if (!rgb) return 1;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                for (int c = 0; c < 3; c++) {
                    int val;
                    if (!strcmp(what, "gray")) val = 128;
                    else if (!strcmp(what, "white")) val = 255;
                    else if (!strcmp(what, "black")) val = 0;
                    else if (!strcmp(what, "cb")) val = ((x + y) % 2) ? 0 : 255;
                    else val = (x * 7 + y * 13 + c * 29) & 255;
                    rgb[((size_t)y * W + x) * 3 + c] = (unsigned char)val;
                }
    }

    float *pix = NULL;
    int tw = W, th = H;
    double tmid = now();
    if (raw) {
        // Feed raw floats (0..1) straight into the ViT, mirroring mtmd-debug.
        pix = malloc((size_t)3 * W * H * sizeof *pix);
        if (!pix) return 1;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                for (int c = 0; c < 3; c++)
                    pix[(size_t)c * W * H + (size_t)y * W + x] = (float)rgb[((size_t)y * W + x) * 3 + c] / 255.0f;
        free(rgb);
        fprintf(stderr, "raw %dx%d (no resize/normalise)\n", tw, th);
    } else {
        if (vision_preprocess(v, rgb, W, H, &pix, &tw, &th)) { fprintf(stderr, "%s\n", vision_error()); return 1; }
        free(rgb);
        fprintf(stderr, "preprocess %dx%d -> %dx%d in %.2fs\n", W, H, tw, th, now() - tmid);
    }

    t0 = now();
    if (vision_encode(v, pix, tw, th, &out, &nt)) { fprintf(stderr, "%s\n", vision_error()); return 1; }
    free(pix);
    int dim = vision_text_dim(v);
    fprintf(stderr, "encode %dx%d patches -> %d tokens x %d in %.2fs\n",
            tw / vision_patch_size(v), th / vision_patch_size(v), nt, dim, now() - t0);

    FILE *f = fopen(argv[2], "wb");
    if (!f) { perror("out"); return 1; }
    fwrite(&nt, sizeof(int), 1, f);
    fwrite(&dim, sizeof(int), 1, f);
    fwrite(out, sizeof(float), (size_t)nt * dim, f);
    fclose(f);
    fprintf(stderr, "wrote %d x %d to %s\n", nt, dim, argv[2]);
    free(out);
    vision_free(v);
    return 0;
}
