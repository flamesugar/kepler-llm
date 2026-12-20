// asr.h — native GigaAM-v4 recogniser (CTC and RNN-T) on the engine's own
// ONNX executor.
//
// This is the working dictation path: no onnxruntime, no Python. A WAV is
// turned into GigaAM 64-mel features, the ONNX graph runs on src/onnx_exec.c,
// and either CTC log-probs or an RNN-T encoder/decoder/joint transducer are
// greedily decoded with the model vocabulary. onnxruntime stays a test
// reference (tools/onnx_dump.py) only.
#ifndef KLLM_ASR_H
#define KLLM_ASR_H

#include <stddef.h>

typedef struct AsrEngine AsrEngine;

typedef enum {
    ASR_MODE_CTC = 0,
    ASR_MODE_RNNT = 1,
} AsrMode;

// Paths may be NULL to use discovery: KEPLER_ASR_ONNX / KEPLER_ASR_VOCAB /
// KEPLER_ASR_MEL, then an installed directory with kepler.json of kind=asr
// under ~/.local/share/kepler/asr, then the Hugging Face cache for the
// GigaAM-v4 int8 CTC model; the mel matrix defaults to
// ~/.local/share/kepler/asr/gigaam_v4_mel.f32. The model path may also be a
// directory (the manifest picks the graph, default v4_ctc.int8.onnx).
// A kepler.json with "decoder" and "joint" (or an encoder graph whose name
// contains "rnnt") selects the RNN-T pipeline instead of CTC. A manifest with
// "frontend" names the stateful streaming package (frontend/step/decoder/joint
// + pieces.txt); asr_stream_update() then runs true incremental inference.
AsrEngine *asr_open(const char *model, const char *vocab, const char *mel,
                    char *err, size_t cap);

void asr_close(AsrEngine *a);

// 1 if the engine is usable (graph(s) + vocab + mel loaded).
int asr_ready(const AsrEngine *a);

// Decoder flavour and the resolved RNN-T helper graph paths (NULL for CTC).
// Vocab/mel paths are the files actually chosen after manifest discovery.
AsrMode asr_mode(const AsrEngine *a);
const char *asr_mode_name(AsrMode mode);
const char *asr_decoder_path(const AsrEngine *a);
const char *asr_joint_path(const AsrEngine *a);
const char *asr_vocab_path(const AsrEngine *a);
const char *asr_mel_path(const AsrEngine *a);
// 1 when the engine is the stateful streaming RNN-T package, with the
// frontend path and the chunk context in milliseconds (0 for non-streaming).
int  asr_streaming(const AsrEngine *a);
const char *asr_frontend_path(const AsrEngine *a);
int  asr_stream_context_ms(const AsrEngine *a);

// Resident cost of this engine: weights on the host and device buffers the
// graph keeps between runs (0 until the first run uploads them).
long long asr_ram_mb(const AsrEngine *a);
long long asr_vram_mb(const AsrEngine *a);

// Transcribe a WAV file (PCM16, any rate/channels; mixed to 16k mono). Returns
// a malloc'd UTF-8 string (possibly empty) or NULL with err set.
char *asr_transcribe_wav(AsrEngine *a, const char *wav, char *err, size_t cap);

// Streaming dictation. With a streaming package, audio is processed in
// context-sized chunks through the stateful frontend/step graphs and text is
// decoded incrementally with persistent decoder state; otherwise the stream
// slides a 4 s window every 1.5 s and joins hypotheses over the overlap.
// Push 16 kHz mono PCM, call asr_stream_ready() to decide when to run more
// work, and asr_stream_update(..., final=1) to flush the tail. update()
// returns the cumulative transcript (malloc'd, possibly empty) or NULL.
typedef struct AsrStream AsrStream;
AsrStream *asr_stream_open(AsrEngine *a, char *err, size_t cap);
void asr_stream_close(AsrStream *s);
int  asr_stream_push(AsrStream *s, const short *pcm, int n);   // 16 kHz mono
int  asr_stream_ready(const AsrStream *s, int final);
char *asr_stream_update(AsrStream *s, int final, char *err, size_t cap);

// Default locations for diagnostics; each returns a static buffer or NULL.
const char *asr_default_model(void);
const char *asr_default_vocab(void);
const char *asr_default_mel(void);

#endif
