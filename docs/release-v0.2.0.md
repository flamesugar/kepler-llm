# KeplerAI (kepler-llm) v0.2.0 — voice, vision and native ONNX runtime

**2026-12-15**

**KeplerAI** is the human-facing name introduced with this release. The
repository, binaries (`kepler`, `chat`, `serve`), libraries and install paths
stay `kepler-llm` / `kepler`, so existing installs, scripts and links keep
working.

Since v0.1.5 the project grew from a text-only LLM engine into a small local
multimodal runtime: it now speaks, listens and looks at images without
onnxruntime, Python or the CUDA toolkit. This is still a 0.x preview — the
text path remains the most thoroughly tested part, and image/music
generation are not part of this release.

## Native ONNX runtime

`src/onnx_exec.c` runs ONNX graphs on the engine's own CPU and GPU kernels:

- a small protobuf reader and an executor with operator dispatch tables;
- CPU SIMD MatMulInteger with a thread pool and profiling, GPU f32 MatMul,
  MatMulInteger, Gather, Where, Reduce, LayerNormalization, Erf, Range and
  other operators needed by the audio and vision graphs;
- `BackendOps` and `gemm_f32` shared with the LLM/vision paths, and mmap'd
  weight files instead of copying them into RAM;
- models are directories with a `kepler.json` manifest (`kind`, `graph`,
  vocabulary/mel/projector side files); old file-based configs keep working;
- model discovery, pipeline kinds and families are data in the registry, so
  `kepler list` and `kepler ps` see audio and vision models too.

`tools/onnx_probe` shows native operator coverage, `tools/onnx_run` executes a
graph directly, and `make conform` compares the executor, vision encoder and
audio outputs with ONNX Runtime / saved baselines on CPU and GPU.

## Voice: speech synthesis and recognition

- **TTS:** native VITS (`ru_vits` by default, MMS-TTS-RUS as fallback) on the
  ONNX executor. Spoken replies in chat (`speak on`, `Ctrl+T`, `/speak`,
  `speak_auto`), `POST /v1/audio/speech` (wav/pcm, chunked) and
  `tools/tts_native`. The decoder streams chunks with overlap, so the first
  audio arrives in ~1.8–2.1 s on a GT 740M and peak VRAM stays bounded
  (RTF ~1.0 for `ru_vits`). Russian numbers are spelled out in words, short
  sentences are merged so the voice does not clip them, and playback goes
  through `pw-play`/`pacat`/`aplay` (`AUDIO_OUT_CMD` for tests).
- **ASR:** native GigaAM-v4 CTC with the engine's own 64-mel frontend and
  greedy CTC decode. Microphone capture (`arecord`/`parec`, selectable source
  including a speaker monitor), energy VAD and `--mic` / `--mic-file`.
  `POST /v1/audio/transcriptions` and `input_audio` in chat completions are
  available in `serve`; `tools/asr_native` transcribes a WAV directly.
- **Push-to-talk dictation:** in `kepler chat` hold `Ctrl+G` while speaking
  and release to stop. The terminal sends no key-up event, so release is
  detected from the end of key auto-repeat. While held, overlapping 4 s
  windows with a 1.5 s stride are transcribed on a worker thread and merged by
  word overlap; the temporary transcript appears live in the input line
  without touching text typed before or after the cursor. On release one full
  pass over the whole recording refines punctuation and case. `dict_hold`
  keeps the line in `agent`/`plan`, `dict_silence` lets one dictation span
  pauses between sentences, and `Ctrl+G` works with legacy/remote bridges via
  `asr_cmd` / `KEPLER_ASR_NATIVE=0`.

## Vision preview

Qwen3.5-VL images enter through a separate `mmproj*.gguf` with our own CLIP
encoder (no llama.cpp, no Python). `chat --image photo.png --mmproj
mmproj.gguf -p "what is this?"`, agent/API image input and `vision_probe` use
the same feed. The encoder picks CPU or GPU from the patch grid (GPU from 96
patch tokens, `KEPLER_VISION_GPU=1/0` forces the choice); patch embeddings
replace `<|image_pad|>` with per-patch mrope positions. Vision is a preview:
it is less exercised than text, and image generation plus music generation
are not implemented.

## Device layouts, server and chat

- `place` (in `kepler.conf`), `KEPLER_PLACE` and `--place` select one of
  `auto`, `voice_gpu`, `voice_cpu`, `llm_cpu`, `sequential`; `chat` also has
  a `place`/`layout` setting and panel row. The resolved profile is printed
  at startup, and a profile that demands more VRAM than available fails
  loudly instead of silently falling back to CPU.
- One CUDA context per process: LLM, ASR and TTS share the device stream.
- `serve` tracks resident slots (LLM pinned; ASR, TTS and the vision
  projector loaded on demand) with RAM/VRAM budgets, evicts idle residents,
  and publishes all loaded models in `kepler ps`. The system prompt/tool
  prefix cache is reused on disk between sessions.
- Chat sessions are journaled and can be listed/resumed (`/sessions`,
  `/resume`, `.meta` model/ctx warnings, retention via `sessions clean`);
  KV snapshots beside the journal restore the tail without re-prefill on CPU
  and GPU. Chat can also talk to a running llama.cpp server
  (`/model llama://host:port`).
- Dictation, dual-`Esc` stop, remote engines, localised voice status and UI
  layout fixes (blank row above the input, legacy `mouse on` migration so
  drag-selection keeps working).

## Engine and reliability

- CPU snapshots and a shared system-prefix cache, hybrid-prefill and 9-row
  GEMV tail fixes; optional THP is measured and left opt-in.
- N-gram drafting probe for measuring speculative acceptance; remote
  llama.cpp engine support in chat; repeat-guard and unlimited tool rounds by
  default.
- Build/CI: `make test-fast` runs 33 model-free unit tests locally and in CI;
  installed binaries are replaced atomically; `make release-tarball` builds
  the relocatable archive.

## Verification

- Full `make test` on Qwen3.5-0.8B Q4_K_M: exit 0 (GPU, hybrid, CPU decode,
  offload, long context, snapshots, HTTP/chat checks).
- `make test-fast`: 33 model-free tests pass; `tests/test_audio`,
  `tests/test_lineedit`, `tests/test_chat_config`, `tests/test_chat_ui`
  cover live capture feed, preview line restore, legacy-config migration and
  transcript bounds.
- Push-to-talk verified end to end in a PTY with an emulated microphone and
  real GigaAM/TTS on GPU: live partial text in the input line, refined final
  transcript on release, preserved base/typed-ahead text; streaming output on
  TTS clips of 8.5 s and 14.8 s matched the full pass apart from early
  case/punctuation.

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/semenchikpaha/kepler-llm/main/install.sh | sh
```

or from a checkout:

```sh
make -j"$(nproc)" && make install
kepler chat
```

The prebuilt archive is `kepler-llm-linux-x86_64.tar.gz` with
`SHA256SUMS`; its `VERSION` file and the chat status line report `0.2.0`.
Model assets for voice/vision are documented in `docs/kepler-cli.md` and
`docs/model-manifest.md` and are not bundled in the archive.
