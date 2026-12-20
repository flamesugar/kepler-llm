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

// Early endpoint test over a probability sequence (frame i on the grid at
// sample i * step). Returns 1 when the tail is a likely end of speech: at
// least min_speech_ms of speech followed by endpoint_ms of probabilities
// below the negative threshold (intermediate probabilities do not reset the
// silence timer, matching the segmenter). This is the pure streaming half of
// VadStream and is also deterministic for tests.
int vad_endpoint_probs(const float *probs, int nprobs, int step,
                       const VadOptions *opts, int endpoint_ms);

// Incremental native VAD. Audio is appended to a sliding window buffer and
// the GigaAM graph runs on complete 640-sample (40 ms) grid windows when
// vad_stream_step() is called at the desired cadence. The window is
// window_ms long (or the whole input when shorter, down to 400 ms); no
// probabilities are produced until at least 400 ms have been fed. The
// probability history is contiguous and resets if the caller leaves a gap
// longer than the window. vad_stream_endpoint() is evaluated after every
// step with endpoint_ms (see vad_endpoint_probs). Exact clip spans still come
// from vad_detect(); the stream exists for live endpointing.
typedef struct VadStream VadStream;

typedef struct {
    VadOptions vad;         // thresholds, min speech, silences and padding
    int window_ms;          // sliding look-back fed to the graph (1000)
    int hop_ms;             // minimum new audio before another run (160)
    int endpoint_ms;        // trailing low-probability time for endpoint (160)
} VadStreamOptions;

void vad_stream_options_default(VadStreamOptions *o);

// `v` must be a ready VadEngine. Options must be NULL (defaults) or have
// window_ms and hop_ms exact multiples of 40 ms, window_ms >= 400, hop_ms >= 40,
// and endpoint_ms >= 0.
VadStream *vad_stream_open(VadEngine *v, const VadStreamOptions *opts,
                           char *err, size_t cap);
void vad_stream_close(VadStream *s);

// Push 16 kHz mono audio. Float samples are in [-1, 1]; PCM16 is scaled by
// 1/32768. Pushing only buffers the ring window and never runs the graph, so
// callers can feed every capture block cheaply.
int vad_stream_push(VadStream *s, const float *pcm, int n,
                    char *err, size_t cap);
int vad_stream_push_pcm(VadStream *s, const short *pcm, int n,
                        char *err, size_t cap);

// Run the graph on the latest complete-grid window if at least one new
// 40 ms step is available and either no probabilities exist yet or hop_ms of
// new audio accumulated since the last run. Returns 1 when new probabilities
// were appended, 0 when nothing was due, or -1 with err filled. After a
// failure the stream stays failed.
int vad_stream_step(VadStream *s, char *err, size_t cap);

// Live state after the last successful step.
int vad_stream_endpoint(const VadStream *s);
float vad_stream_last_prob(const VadStream *s);   // < 0 before any step
int vad_stream_nprobs(const VadStream *s);        // contiguous history size

#endif // KLLM_VAD_H
