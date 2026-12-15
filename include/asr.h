// asr.h — native GigaAM-v4 CTC recogniser on the engine's own ONNX executor.
//
// This is the working dictation path: no onnxruntime, no Python. A WAV is
// turned into GigaAM 64-mel features, the ONNX graph runs on src/onnx_exec.c,
// and the CTC log-probs are greedily decoded with the model vocabulary.
// onnxruntime stays a test reference (tools/onnx_dump.py) only.
#ifndef KLLM_ASR_H
#define KLLM_ASR_H

#include <stddef.h>

typedef struct AsrEngine AsrEngine;

// Paths may be NULL to use discovery: KEPLER_ASR_ONNX / KEPLER_ASR_VOCAB /
// KEPLER_ASR_MEL, then an installed directory with kepler.json of kind=asr
// under ~/.local/share/kepler/asr, then the Hugging Face cache for the
// GigaAM-v4 int8 CTC model; the mel matrix defaults to
// ~/.local/share/kepler/asr/gigaam_v4_mel.f32. The model path may also be a
// directory (the manifest picks the graph, default v4_ctc.int8.onnx).
AsrEngine *asr_open(const char *model, const char *vocab, const char *mel,
                    char *err, size_t cap);

void asr_close(AsrEngine *a);

// 1 if the engine is usable (graph + vocab + mel loaded).
int asr_ready(const AsrEngine *a);

// Resident cost of this engine: weights on the host and device buffers the
// graph keeps between runs (0 until the first run uploads them).
long long asr_ram_mb(const AsrEngine *a);
long long asr_vram_mb(const AsrEngine *a);

// Transcribe a WAV file (PCM16, any rate/channels; mixed to 16k mono). Returns
// a malloc'd UTF-8 string (possibly empty) or NULL with err set.
char *asr_transcribe_wav(AsrEngine *a, const char *wav, char *err, size_t cap);

// Default locations for diagnostics; each returns a static buffer or NULL.
const char *asr_default_model(void);
const char *asr_default_vocab(void);
const char *asr_default_mel(void);

#endif
