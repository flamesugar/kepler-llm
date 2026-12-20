// gigaam_mel.h — the GigaAM-v4 64-mel frontend shared by ASR and VAD.
//
// One 20 ms periodic-Hann window every 10 ms, a 320-point real spectrum and
// the embedded HTK 161x64 filterbank in src/asr_mel_data.h, followed by
// log(clamp(energy, 1e-9, 1e9)). Features are mel-major [64][T], matching the
// [1, 64, T] graph input both GigaAM-v4 recognisers and the VAD expect.
#ifndef KLLM_GIGAAM_MEL_H
#define KLLM_GIGAAM_MEL_H

#include <stddef.h>

#define GIGAAM_SAMPLE_RATE 16000
#define GIGAAM_NFFT        320
#define GIGAAM_HOP         160
#define GIGAAM_NBINS       161
#define GIGAAM_NMEL        64
#define GIGAAM_FLOOR       1e-9f
#define GIGAAM_CEIL        1e9f

typedef struct {
    float *matrix;                  // [GIGAAM_NBINS][GIGAAM_NMEL], k-major
    double *ct[GIGAAM_NFFT];        // cos twiddles
    double *st[GIGAAM_NFFT];        // -sin twiddles
} GigaamMel;

void gigam_mel_free(GigaamMel *g);

// The embedded matrix plus twiddle tables. Returns 0 or -1 with err filled.
int gigam_mel_load_builtin(GigaamMel *g, char *err, size_t cap);

// An explicit float32 matrix file: 161*64 little-endian floats, k-major.
int gigam_mel_load_file(GigaamMel *g, const char *path, char *err, size_t cap);

// Compute log-mel frames for 16 kHz mono PCM. Returns a malloc'd [64][T]
// buffer (owned by the caller) or NULL with *T_out set to 0 when the clip is
// shorter than one window / out of memory.
float *gigam_mel_features(const GigaamMel *g, const float *pcm, long n,
                          int *T_out);

#endif // KLLM_GIGAAM_MEL_H
