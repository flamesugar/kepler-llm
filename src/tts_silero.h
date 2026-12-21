// tts_silero.h — private interface of the native Silero TTS v5.6 engine.
//
// The text frontend (tts_silero_text.c) loads silero_ru.json, the ngram
// dictionary/model used for stress and ё prediction, and turns UTF-8 text
// into symbol/type/focus token arrays. The engine (tts_silero.c) runs the four
// ONNX graphs: duration predictor, pitch predictor, acoustic model and
// vocoder, returning 48 kHz mono float PCM through the shared TtsChunkFn.
#ifndef KEPLER_TTS_SILERO_H
#define KEPLER_TTS_SILERO_H

#include "pipeline.h"
#include "tts.h"

#include <stddef.h>
#include <stdint.h>

typedef struct SileroFrontend SileroFrontend;
typedef struct SileroEngine SileroEngine;

typedef struct {
    int64_t *ids;       // symbol ids including sos/eos
    int64_t *types;     // phrase type id per token
    int64_t *focus;     // emphasis strength per token (0..3)
    size_t n;
} SileroSeq;

SileroFrontend *silero_fe_load(const char *json_path, const char *ngram_onnx,
                               const char *ngrams_tsv, char *err, size_t cap);
void silero_fe_free(SileroFrontend *f);
int silero_fe_prepare(const SileroFrontend *f, const char *text,
                      SileroSeq *out, char *err, size_t cap);
int silero_fe_speaker(const SileroFrontend *f, const char *name);
int silero_fe_speaker_count(const SileroFrontend *f);
void silero_seq_free(SileroSeq *s);

SileroEngine *tts_silero_open(OnnxPipeline *base, char *err, size_t cap);
void tts_silero_close(SileroEngine *s);
int tts_silero_ready(const SileroEngine *s);
int tts_silero_rate(const SileroEngine *s);
long long tts_silero_ram_mb(const SileroEngine *s);
long long tts_silero_vram_mb(const SileroEngine *s);
int tts_silero_synthesize_stream(SileroEngine *s, const char *text,
                                 TtsChunkFn cb, void *ctx,
                                 char *err, size_t cap);

#endif
