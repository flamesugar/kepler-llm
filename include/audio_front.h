// audio_front.h — log-mel filterbank features for the ASR frontend.
//
// 16 kHz mono PCM -> frames of 25 ms every 10 ms -> power spectrum -> mel
// filterbank -> log. The layout matches what speech encoders (Qwen3-ASR AuT,
// GigaAM, Conformer CTC) expect: frame-major [frames][n_mel] floats.
#ifndef KLLM_AUDIO_FRONT_H
#define KLLM_AUDIO_FRONT_H

#include <stddef.h>

typedef struct {
    int rate;       // input sample rate, default 16000
    int n_mel;      // mel bins, default 80
    int frame_ms;   // window length, default 25
    int hop_ms;     // hop, default 10
    int fmin;       // filterbank low edge, default 0
    int fmax;       // 0 => rate / 2
    int htk;        // 1 => HTK mel scale, 0 => Slaney
} FbankParams;

void fbank_defaults(FbankParams *p);

// Compute log-mel features. On success *out is malloc'd frames*n_mel floats
// (frame-major) and the caller frees it. Returns 0, or -1 on bad input/OOM.
int audio_fbank(const short *pcm, int n, const FbankParams *p,
                float **out, int *frames_out);

#endif
