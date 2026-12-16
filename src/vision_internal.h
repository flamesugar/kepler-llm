// vision_internal.h — state shared by the CPU and GPU vision towers.
//
// vision.c owns loading/preprocessing and the reference CPU encode;
// vision_gpu.c runs the 12 transformer blocks and the projector on the card
// from the same loaded weights, so both files need the module layout.
#ifndef KLLM_VISION_INTERNAL_H
#define KLLM_VISION_INTERNAL_H
#include "slots.h"
#include "gguf.h"
#include "vision.h"

typedef struct {
    float *ln1_w, *ln1_b;
    float *qkv_w, *qkv_b;      // [3*C, C], [3*C]
    float *out_w, *out_b;      // [C, C], [C]
    float *ln2_w, *ln2_b;
    float *up_w, *up_b;        // [F, C], [F]
    float *down_w, *down_b;    // [C, F], [C]
} VL;

typedef struct VisionGemma4 VisionGemma4;

struct VisionEngine {
    int arch;
    int C, F, L, H, D, patch, merge, proj;
    int img_size, n_per_side;
    float eps, mean[3], std[3];
    int min_pixels, max_pixels;

    float *patch_w[2];         // [C, 3*16*16] rows = out channels
    float *patch_ws;           // patch_w[0] + patch_w[1], the fused kernel
    float *patch_b;            // [C]
    float *pos;                // [n_per_side*n_per_side, C]
    float *post_w, *post_b;    // [C], [C]
    VL    *layers;
    float *mm0_w, *mm0_b;      // [proj_in, 4*C], [proj_in]
    float *mm2_w, *mm2_b;      // [proj, proj_in], [proj]
    int    proj_in;
    VisionGemma4 *g4;          // Gemma 4 vision tower weights (arch == GEMMA4V)
    char   slot_id[SLOT_ID_MAX];
    long long ram_mb;          // weights, as reported to the slot registry
};

// Build the fused patch kernel. Returns 0 on success.
int vision_patch_fuse(struct VisionEngine *v);

// Run blocks + projector on the card, starting from the patch-embedded
// activations x [n, C] and the per-token 2D positions. On success returns 0
// and a malloc'd [nt, proj] host buffer (nt = n / 4); returns 1 when the card
// is unavailable or a launch fails, leaving the caller on the CPU path.
int vision_encode_gpu(const struct VisionEngine *v, const float *x, int n,
                      const int *rows, const int *cols,
                      float **out, int *n_tokens);

// Error text shared with the architecture loaders in vision.c.
void vision_set_error(const char *what, const char *name);

// Tensor loaders shared with the architecture loaders. Both return a malloc'd
// row-major F32 copy and report failures through vision_set_error().
float *vision_load_f32(GgufFile *g, const char *name, size_t want);
float *vision_load_mat(GgufFile *g, const char *name, int rows, int cols);

// Gemma 4 vision tower (vision_gemma4.c). vision.c owns the VisionEngine
// allocation, metadata-independent preprocessing and the slot registry.
int  vision_gemma4_load(struct VisionEngine *v, GgufFile *g);
void vision_gemma4_free(struct VisionEngine *v);
int  vision_gemma4_encode(const struct VisionEngine *v, const float *pix,
                          int tw, int th, float **out, int *n_tokens);

#endif
