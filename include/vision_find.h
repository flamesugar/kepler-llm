// vision_find.h — find a mmproj that fits a local language model.
//
// The projector output width must equal the LM embedding width, otherwise the
// image tokens cannot enter the model. Discovery checks that width before a
// candidate is selected and gives an actionable reason when nothing matches.
#ifndef KLLM_VISION_FIND_H
#define KLLM_VISION_FIND_H
#include <stddef.h>

// Peek the embedding width of a local LM GGUF without loading its weights.
// Returns -1 when the file is not a readable GGUF or has no embedding_length.
int vision_peek_model_dim(const char *model_path);

// Resolve a projector for `model_path` whose embedding width is `model_dim`.
// `explicit_path` (from --mmproj / KEPLER_VISION_MMPROJ) wins when non-empty.
// Otherwise search the model's directory, its immediate subdirectories and
// the installed vision pipeline under ~/.local/share/kepler/vision.
// Returns 0 and writes the projector path/directory to out, or -1 with an
// actionable message in why. model_dim <= 0 skips the compatibility check.
int vision_find_for_model(const char *model_path, int model_dim,
                          const char *explicit_path,
                          char *out, size_t outcap,
                          char *why, size_t whycap);
#endif
