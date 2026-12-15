// vision.h — CLIP-style image encoder for Qwen3.5-VL mmproj files.
//
// The encoder is self-contained: it reads the mmproj GGUF (architecture
// "clip", projector "qwen3vl_merger"), decodes PNG/JPEG/BMP via stb_image,
// applies the same smart-resize + Pillow bicubic preprocessing as llama.cpp,
// runs the 12-layer ViT on the CPU and returns one embedding row per merged
// 2x2 patch block, in the text model's embedding space.
#ifndef KLLM_VISION_H
#define KLLM_VISION_H
#include <stddef.h>

typedef struct VisionEngine VisionEngine;

// NULL on failure; *err (when non-NULL) receives a static reason.
VisionEngine *vision_load(const char *mmproj_path);
void          vision_free(VisionEngine *v);
const char   *vision_error(void);

// Default projector when no path is given on the command line:
// $KEPLER_VISION_MMPROJ, else the installed model directory under
// $HOME/.local/share/kepler/vision discovered through its kepler.json (which
// names the mmproj file, so pass the result to vision_load as usual). NULL
// when neither exists. The returned pointer is owned by the library.
const char   *vision_default_mmproj(void);

// Read only the metadata of a mmproj file or vision model directory and return
// its projector output width in *dim. Does not load any weights. Returns 0 on
// success, -1 on error with a reason copied into err (when non-NULL).
int vision_peek_dim(const char *mmproj_path, int *dim, char *err, size_t errcap);

int vision_text_dim(const VisionEngine *v);      // projector output width
long long vision_ram_mb(const VisionEngine *v);  // host weights in MB
int vision_image_size(const VisionEngine *v);    // native square side (768)
int vision_patch_size(const VisionEngine *v);    // 16
int vision_merge(const VisionEngine *v);         // 2

// Target pixel size the preprocessor picks for a w x h input (multiple of
// patch_size * merge, within the model's min/max pixel budget).
void vision_target_size(const VisionEngine *v, int w, int h, int *tw, int *th);

// Decode an image file to packed RGB8. Caller frees *rgb with free().
int vision_image_load(const char *path, unsigned char **rgb, int *w, int *h);

// Normalise packed RGB8 into planar float pixels, resizing to the target size.
// *pix has 3 * th * tw floats, channel-major (c * th * tw + y * tw + x).
int vision_preprocess(const VisionEngine *v, const unsigned char *rgb,
                      int w, int h, float **pix, int *tw, int *th);

// Run the ViT on already normalised planar pixels (see vision_preprocess).
// *out is malloc'd n_tokens * vision_text_dim() floats, token-major.
int vision_encode(const VisionEngine *v, const float *pix, int tw, int th,
                  float **out, int *n_tokens);

// Convenience: decode + preprocess + encode one file.
int vision_encode_file(const VisionEngine *v, const char *path,
                       float **out, int *n_tokens);

#endif
