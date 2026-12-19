// audio_internal.h — state shared by audio.c and the architecture loaders.
//
// audio.c owns the engine shell, metadata peek, WAV loading and the slot
// registry; audio_gemma4.c owns the gemma4a weights and CPU Conformer
// encoder, and audio_gemma4_mel.c owns the log-mel frontend.
#ifndef KLLM_AUDIO_INTERNAL_H
#define KLLM_AUDIO_INTERNAL_H
#include "slots.h"
#include "gguf.h"
#include "audio.h"

typedef struct AudioGemma4 AudioGemma4;

struct AudioEngine {
    int arch;
    int embd, ffn, L, H, D;   // tower geometry (gemma4a / audio metadata)
    float eps;                // RMS/LayerNorm epsilon
    int n_mel;
    int sample_rate;
    int out_dim;              // embedding width handed to the text model
    AudioGemma4 *g4;          // gemma4a weights (arch == AUDIO_ARCH_GEMMA4A)
    char slot_id[SLOT_ID_MAX];
    long long ram_mb;
};

// Error text shared by audio.c and audio_gemma4.c.
void audio_set_error(const char *what, const char *name);

// Tensor loaders: malloc'd row-major F32 copies. audio_load_mat expects the
// GGUF tensor dims [cols, rows] (or any shape with rows*cols elements).
float *audio_load_f32(GgufFile *g, const char *name, size_t want);
float *audio_load_mat(GgufFile *g, const char *name, int rows, int cols);
// Optional tensor: returns NULL without setting an error when absent.
float *audio_load_f32_opt(GgufFile *g, const char *name, size_t want);
float *audio_load_mat_opt(GgufFile *g, const char *name, int rows, int cols);

// Gemma 4 audio tower (audio_gemma4.c) and log-mel frontend
// (audio_gemma4_mel.c).
int  audio_gemma4_load(struct AudioEngine *a, GgufFile *g);
void audio_gemma4_free(struct AudioEngine *a);
int  audio_gemma4_preprocess(const struct AudioEngine *a, const float *samples,
                             size_t n_samples, AudioMelChunk **chunks,
                             int *n_chunks);
int  audio_gemma4_encode_mel(const struct AudioEngine *a,
                             const AudioMelChunk *chunk,
                             float **out, int *n_tokens);

#endif
