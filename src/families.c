// families.c — the supported model families, in one place.
//
// Keep this list short and honest. A line is added when a real checkpoint of
// that family has been loaded and checked; "experimental" is for a family
// that runs but has no golden test or no measured path yet. Adding a new
// checkpoint of an already-listed family must not need a code change (see
// kepler.json and the ONNX manifest).
#include "families.h"

#include <string.h>

static const KllmFamily families[] = {
    { "llm", "qwen35", "supported",
      "Qwen3.5 hybrid: gated delta net + attention, 0.8B/2B/4B",
      "chat MODEL.gguf, or kepler run MODEL.gguf" },
    { "llm", "gemma4", "experimental",
      "Gemma 4 text backbone (sliding/full attention, PLE) on the CPU path; "
      "E2B/E4B chat and tool calls checked, images via gemma4v, audio via gemma4a",
      "chat MODEL.gguf (CPU)" },
    { "tts", "vits", "supported",
      "VITS: MMS-TTS-RUS and ru_vits grapheme exports",
      "tools/tts_native DIR \"text\"" },
    { "tts", "silero", "supported",
      "Silero v5.6 Russian: four ONNX graphs + native stress/ё frontend (48 kHz)",
      "tools/tts_native DIR \"text\"" },
    { "asr", "gigaam", "supported",
      "GigaAM-v4 CTC and RNN-T with its 64-mel frontend",
      "tools/asr_native --model DIR FILE.wav" },
    { "vad", "gigaam-vad", "supported",
      "GigaAM-v4 VAD with the shared 64-mel frontend (10 s windows, 40 ms frame grid)",
      "tools/vad_probe --model DIR FILE.wav" },
    { "vision", "qwen3vl", "supported",
      "CLIP tower + qwen3vl_merger projector (CPU or GPU)",
      "vision_probe DIR out.bin W H pattern; chat --mmproj DIR" },
    { "vision", "gemma4v", "experimental",
      "Gemma 4 vision tower + gemma4v projector (CPU; 3x3 patch pooling)",
      "vision_probe DIR out.bin W H pattern; chat --mmproj DIR" },
    { "audio", "gemma4a", "experimental",
      "Gemma 4 audio Conformer + gemma4a projector (CPU; 128-bin log-mel)",
      "audio_load/audio_encode + rt_feed_audio (library API; no CLI flag yet)" },
};

int kllm_family_count(void) {
    return (int)(sizeof families / sizeof families[0]);
}

const KllmFamily *kllm_family_at(int i) {
    if (i < 0 || i >= kllm_family_count()) return NULL;
    return &families[i];
}

const KllmFamily *kllm_family_find(const char *kind, const char *name) {
    if (!kind || !name) return NULL;
    for (int i = 0; i < kllm_family_count(); i++)
        if (!strcmp(families[i].kind, kind) && !strcmp(families[i].name, name))
            return &families[i];
    return NULL;
}
