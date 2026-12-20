// vad.h — native GigaAM-v4 voice activity detector (VAD) on the engine's
// own ONNX executor.
//
// The model consumes GigaAM 64-mel features (src/gigaam_mel.c, shared with
// the ASR frontend) in independent windows of 1000 feature frames (160,160
// samples = 10 s) advanced by 160,000 samples, then produces one speech
// probability per 640 samples (40 ms). The exact Silero-style hysteresis,
// silence and padding segmenter from the onnx-asr reference turns those
// probabilities into speech spans in samples. No onnxruntime, no Python.
#ifndef KLLM_VAD_H
#define KLLM_VAD_H

#include <stddef.h>

typedef struct VadEngine VadEngine;

// Half-open speech span [start, end) in 16 kHz samples.
typedef struct {
    int start;
    int end;
} VadSpan;

typedef struct {
    double threshold;       // speech probability threshold (0.5)
    double neg_threshold;   // non-speech threshold; <= 0 -> max(threshold-0.15, 0.01)
    int min_speech_ms;      // minimum unpadded speech duration (250)
    int max_speech_s;       // maximum padded speech duration in seconds (20)
    int min_silence_ms;     // silence that ends a span (100)
    int speech_pad_ms;      // padding on each side (30)
} VadOptions;

// Output of one detect pass. `spans` are sorted non-overlapping speech
// intervals. `probs` holds every valid model probability on the 640-sample
// grid (one value per 40 ms of input), and can be NULL when only spans are
// needed? (Currently always filled for diagnostics.)
typedef struct {
    VadSpan *spans;
    int nspans;
    float *probs;
    int nprobs;
} VadResult;

// Open the VAD graph. `model` may be NULL for discovery: KEPLER_VAD_ONNX,
// then an installed directory with kepler.json of kind=vad under
// ~/.local/share/kepler/vad, then the Hugging Face cache entry for
// istupakov/gigaam-vad-onnx. A model path may be a directory (its manifest
// names "graph", default vad.onnx) or an ONNX file.
VadEngine *vad_open(const char *model, char *err, size_t cap);
void vad_close(VadEngine *v);

// 1 when the graph is loaded and its input/output contract is valid.
int vad_ready(const VadEngine *v);
const char *vad_model_path(const VadEngine *v);
const char *vad_default_model(void);

void vad_options_default(VadOptions *o);

// Run VAD on 16 kHz mono samples in [-1, 1]. Returns 0 and fills *out
// (caller releases with vad_result_free), or -1 with err filled. `opts` may
// be NULL for defaults.
int vad_detect(VadEngine *v, const float *pcm, int n, const VadOptions *opts,
               VadResult *out, char *err, size_t cap);

// Same for 16-bit PCM (scaled by 1/32768).
int vad_detect_pcm(VadEngine *v, const short *pcm, int n,
                   const VadOptions *opts, VadResult *out,
                   char *err, size_t cap);

void vad_result_free(VadResult *r);

// Apply the hysteresis/padding segmenter to speech probabilities on a
// uniform grid (frame i sits at sample i * step), closing the row at
// total_samples. Used by vad_detect and exposed for deterministic tests.
// Returns 0 and fills *spans/*nspans (caller frees *spans with free()), or -1.
int vad_segment_probs(const float *probs, int nprobs, int step, int total_samples,
                      const VadOptions *opts, VadSpan **spans, int *nspans,
                      char *err, size_t cap);

#endif // KLLM_VAD_H
