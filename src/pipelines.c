// pipelines.c — see pipelines.h.
//
// The order of `preferred` is historical precedence: an old install that
// predates kepler.json keeps working, and a new checkpoint of the same family
// is found through its manifest by model_dir.
#include "pipelines.h"

#include "model_dir.h"

#include <string.h>

static const char *const tts_preferred[] = {
    "silero_v5_6_ru", "ru_vits", "mms_rus", NULL
};

static const KllmPipelineKind kinds[] = {
    { "tts", "tts", "KEPLER_TTS_ONNX", "KEPLER_TTS_MANIFEST", "KEPLER_TTS_GPU",
      "graph", "model.onnx", "model_zero.onnx", tts_preferred },
    { "asr", "asr", "KEPLER_ASR_ONNX", "KEPLER_ASR_MANIFEST", "KEPLER_ASR_GPU",
      "graph", "v4_ctc.int8.onnx", NULL, NULL },
    { "vad", "vad", "KEPLER_VAD_ONNX", "KEPLER_VAD_MANIFEST", "KEPLER_VAD_GPU",
      "graph", "vad.onnx", NULL, NULL },
    { "vision", "vision", "KEPLER_VISION_MMPROJ", "KEPLER_VISION_MANIFEST",
      "KEPLER_VISION_GPU", "mmproj", "mmproj.gguf", NULL, NULL },
    { "audio", "audio", "KEPLER_AUDIO_MMPROJ", "KEPLER_AUDIO_MANIFEST",
      "KEPLER_AUDIO_GPU", "mmproj", "mmproj.gguf", NULL, NULL },
};

int kllm_pipeline_count(void) {
    return (int)(sizeof kinds / sizeof kinds[0]);
}

const KllmPipelineKind *kllm_pipeline_at(int i) {
    if (i < 0 || i >= kllm_pipeline_count()) return NULL;
    return &kinds[i];
}

const KllmPipelineKind *kllm_pipeline_find(const char *kind) {
    if (!kind || !*kind) return NULL;
    for (int i = 0; i < kllm_pipeline_count(); i++)
        if (!strcmp(kinds[i].kind, kind)) return &kinds[i];
    return NULL;
}

int kllm_pipeline_find_installed(const KllmPipelineKind *k,
                                 char *out, size_t cap) {
    if (!k) {
        if (out && cap) out[0] = 0;
        return 0;
    }
    return model_find_installed(k->kind, k->preferred, k->file_key,
                                k->default_file, out, cap);
}
