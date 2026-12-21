// tts.h — native TTS (VITS and Silero v5.6) on the engine's own ONNX executor.
//
// VITS models take token ids and return a mono waveform. Two tokenizer
// profiles are supported and picked from the vocabulary: MMS-TTS Russian
// ("ч" = filler id 0, no stress mark, ё folded to е) and grapheme exports
// such as utrobinmv's ru voices (keep ё, "+" before the stressed vowel,
// optional speaker id input). Silero v5.6 models are selected by the manifest
// family "silero" and run four CPU graphs (duration, pitch, acoustic,
// vocoder) with a native Russian stress/ngram frontend at 48 kHz. Both paths
// run on src/onnx_exec.c, so the working path has no onnxruntime and no
// Python; onnxruntime stays a test reference only.
#ifndef KLLM_TTS_H
#define KLLM_TTS_H

#include <stddef.h>
#include <stdint.h>

typedef struct TtsEngine TtsEngine;

// `model` may be a directory with a kepler.json (Silero v5.6 or VITS) or a
// legacy VITS directory containing model.onnx and vocab.json, or a file.
// NULL uses discovery: KEPLER_TTS_ONNX / KEPLER_TTS_VOCAB / KEPLER_TTS_CONFIG,
// then ~/.local/share/kepler/tts/silero_v5_6_ru, then ru_vits (older mms_rus),
// then any other installed directory with a kepler.json of kind=tts. The
// discovered model is a directory, so its manifest picks the graph and
// auxiliary files. A missing VITS config means 16 kHz; Silero runs at 48 kHz.
// KEPLER_TTS_SPEAKER picks the speaker of a multi-speaker graph (default 0
// for VITS, "xenia" for Silero).
TtsEngine *tts_open(const char *model, const char *vocab, const char *config,
                    char *err, size_t cap);

void tts_close(TtsEngine *t);

// 1 if the graph and vocabulary are loaded.
int tts_ready(const TtsEngine *t);

// Resident cost of this engine: weights on the host and device buffers the
// graph keeps between runs (0 until the first run uploads them).
long long tts_ram_mb(const TtsEngine *t);
long long tts_vram_mb(const TtsEngine *t);

// Output sample rate in Hz (from the model config; 48000 for Silero, else 16000).
int tts_rate(const TtsEngine *t);

// Synthesise UTF-8 text into mono float PCM in [-1, 1]. On success returns 0
// and a malloc'd buffer (caller frees) with *n samples. Empty or unspeakable
// text is an error, not silence. This is the batch wrapper over the streaming
// path below and keeps the whole utterance in RAM.
int tts_synthesize(TtsEngine *t, const char *text,
                   float **pcm, size_t *n, char *err, size_t cap);

// Streaming synthesis. The decoder suffix of a VITS graph is cut at the first
// purely local convolution/activation node and run chunk by chunk with enough
// latent overlap for an exact waveform, so PCM can be played or sent while the
// rest of the utterance is still synthesising. The callback receives mono
// float samples in [-1, 1] (valid only for the duration of the call); a
// nonzero return stops synthesis cleanly. Returns 0 when the utterance is
// complete, 1 when the callback stopped it, -1 on an error. The split is
// derived from the graph, not from a device backend, so CPU, GPU and future
// accelerators use the same path; graphs without a local suffix fall back to
// a full run and one callback.
typedef int (*TtsChunkFn)(void *ctx, const float *pcm, size_t n);
int tts_synthesize_stream(TtsEngine *t, const char *text,
                          TtsChunkFn cb, void *ctx, char *err, size_t cap);

// Pure text -> token ids helper, no model needed. Replicates the vocabulary's
// tokenizer normaliser (lowercase, drop unsupported characters, trim spaces,
// ё folded to е in the MMS profile) and the interleaved filler id 0 that the
// VITS graph expects; the MMS profile also ends on a word boundary so the
// last phone is not swallowed. Integer runs are spelled out in Russian first:
// these graphs read words, not digits. Used by tts_synthesize and by tests.
int tts_tokenize(const char *vocab, const char *text,
                 int64_t **ids, size_t *n, char *err, size_t cap);

const char *tts_default_model(void);
const char *tts_default_vocab(void);
const char *tts_default_config(void);

#endif
