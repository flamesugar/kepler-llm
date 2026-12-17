// audio.h — native audio encoders for audio-capable mmproj files.
//
// The encoder is self-contained: it reads the mmproj GGUF (architecture
// "clip"), applies the model's log-mel frontend, runs the CPU audio tower and
// returns one embedding row per audio token, in the text model's embedding
// space. Supported projector: "gemma4a" (Gemma 4 audio Conformer).
#ifndef KLLM_AUDIO_H
#define KLLM_AUDIO_H
#include <stddef.h>

typedef struct AudioEngine AudioEngine;

// One log-mel chunk (Gemma 4 splits input into 30-second chunks). `data` is
// mel-major: data[bin * n_frames + frame].
typedef struct {
    float *data;
    int n_frames;
    int n_mel;
} AudioMelChunk;

// NULL on failure; audio_last_error() has the reason.
AudioEngine *audio_load(const char *mmproj_path);
void          audio_free(AudioEngine *a);
const char   *audio_last_error(void);

// Default projector when no path is given: $KEPLER_AUDIO_MMPROJ, else the
// installed model directory under $HOME/.local/share/kepler/audio discovered
// through its kepler.json (which names the mmproj file). NULL when absent.
const char   *audio_default_mmproj(void);

// Read only the metadata of a mmproj file or audio model directory. Returns
// the projector output width / architecture (AUDIO_ARCH_*) in *dim / *arch.
// Both return 0 on success, -1 on error with a reason copied into err.
int audio_peek_dim(const char *mmproj_path, int *dim, char *err, size_t errcap);
int audio_peek_arch(const char *mmproj_path, int *arch, char *err, size_t errcap);

enum { AUDIO_ARCH_GEMMA4A = 0 };
int audio_arch(const AudioEngine *a);          // AUDIO_ARCH_*
int audio_text_dim(const AudioEngine *a);      // projector output width
int audio_sample_rate(const AudioEngine *a);   // required input sample rate (16000)
int audio_mel_bins(const AudioEngine *a);      // log-mel bins (128)
long long audio_ram_mb(const AudioEngine *a);  // host weights in MB

// Split mono 16 kHz float samples into the model's chunks and compute the
// log-mel spectrogram of each. On success returns 0 with malloc'd *chunks
// (n_chunks >= 1); free with audio_mel_free().
int  audio_preprocess(const AudioEngine *a, const float *samples, size_t n_samples,
                      AudioMelChunk **chunks, int *n_chunks);
void audio_mel_free(AudioMelChunk *chunks, int n_chunks);

// Encode one mel chunk. *out is malloc'd n_tokens * audio_text_dim() floats,
// token-major. Returns 0 on success.
int audio_encode_mel(const AudioEngine *a, const AudioMelChunk *chunk,
                     float **out, int *n_tokens);

// Convenience: preprocess + encode all chunks, concatenating their rows.
int audio_encode(const AudioEngine *a, const float *samples, size_t n_samples,
                 float **out, int *n_tokens);

// Read a RIFF/WAVE file as mono float samples at 16 kHz.
// Supports 16-bit PCM (mono or stereo, downmixed). Fails with a clear reason
// when the file is not 16-bit PCM or its sample rate is not 16 kHz.
int audio_wav_load(const char *path, float **samples, size_t *n_samples,
                   int *sample_rate);

#endif
