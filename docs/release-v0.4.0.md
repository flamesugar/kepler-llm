# KeplerAI (kepler-llm) v0.4.0 — voice assistant, desktop agent tools and the engine

**2026-12-21**

Since v0.3.0 the project grew from an engine with a chat frontend into a
local assistant: hands-free speech in and out, a planner with a background
daemon and task queue, native document and desktop tools, and a single
engine that the TUI attaches to as a client. The project is still a 0.x
preview: text is the best-tested path, and the limits at the end of these
notes are intentional for this release.

## Voice: recognition, synthesis and hands-free chat

- Native **GigaAM-v4** speech recognition: offline CTC and RNN-T transducer
  (`src/asr.c`, ONNX CPU runtime), plus a stateful streaming RNN-T model
  (`kepler voice pull gigaam-v4-rnnt-stream`) that emits partial results
  and a final hypothesis. The 64-mel filterbank matrix is embedded in the
  binary; an explicit mel file still overrides it.
- Native **GigaAM-v4 VAD** (`src/vad.c`): 10 s window, hysteresis
  segmenter, streaming early endpointing and a `VadStream` probe used by
  microphone capture to stop recording before the fixed silence timeout.
- `kepler voice status|list|check|pull` installs and verifies pinned
  ASR/TTS/VAD packages under `~/.local/share/kepler/{asr,tts}/` (resumable
  `.part` downloads, size and SHA-256 checks, `KEPLER_VOICE_MIRROR`).
- Hands-free loop in `chat --mic` / `--hands-free`: streaming ASR wake-word
  gate, opt-in `barge_in` (interrupt spoken replies with the wake word),
  sentence-by-sentence TTS streamed while the model is still generating,
  one reused audio backend for streamed sentences, spoken tool approvals,
  and deterministic RU/EN voice commands that add, list and cancel planner
  reminders without going through the LLM.
- TTS synthesis is also available for scheduler events: `kepler schedule
  run --speak`, `kepler daemon --speak` and `KEPLER_SCHEDULE_SPEAK=1` speak
  fired reminders without blocking reminder delivery or systemd watchdogs.
- Faster CPU speech pipeline: SSE4.1 `MatMulInteger` panels and packed
  weight cache in the ONNX executor, SSE2 elementwise/broadcast paths,
  zero-copy tensor views and a faster DynamicQuantizeLSTM for RNN-T.

## Agent tools, documents and memory

- Native desktop tools: `open`, `volume`, `player`, `brightness`, `notify`,
  `list_windows`, `window`, `system_info`, `list_processes`,
  `kill_process`, plus the read-only `check_command` for `plan` mode.
- File and web research tools: recursive `find_files`/`search_text`,
  native `fetch_url` (SSRF checks and limits), `web_search` with a
  configurable backend, a bounded on-disk page cache with offline search,
  and CDP-based `read_page` for an open Chromium/Chrome tab.
- Native document writers: `write_doc` for txt/md/csv/json/html, DOCX,
  XLSX, PPTX and PDF (embedded TrueType font, Cyrillic ToUnicode), plus
  `write_report` templates with numbered sources. `read_file` extracts
  selectable text from native PDFs.
- Built-in persistent local memory: `memory_save`, `memory_recall`,
  `memory_forget` with scopes, keys, tags, TTL, versions and lexical search;
  `kepler memory list|search|set|forget|path|export|import`.
- Planner and background work: cron and calendar schedules, watch/web/
  process/power/network triggers, reminder history, `kepler schedule`,
  `kepler queue` for persistent command and headless agent tasks,
  `kepler daemon` with a background queue worker and systemd readiness,
  the HTML schedule dashboard `kepler planner`, and the loopback-only
  interactive planner web UI `kepler planner --serve`.

## Engine, CLI, TUI and sessions

- `kepler serve` is now the single owner of local models with a local
  control API (`GET /api/kepler/status`, `POST /api/kepler/load|unload|
  default`) and llama.cpp-compatible `/props`, `/tokenize`, `/completion`
  and path-checked KV snapshot save/load endpoints.
- Short CLI management: `kepler list`, `kepler use [model]`,
  `kepler unload [model]`, `kepler serve start [model] [--workers N]
  [--devices LIST] [--host H] [--ctx N] [--idle SEC]`, `serve stop [model]`
  and `serve status [--json]`; `kepler start` remains an alias.
- The engine can run a pool of HTTP replicas (`--workers`/`--devices`,
  `KEPLER_ENGINE_WORKERS`/`KEPLER_ENGINE_DEVICES`, up to 8), pins replicas
  round-robin to devices via `KLLM_DEVICE`, and routes each request to the
  least-busy replica. A new load cancels an in-flight one, and SIGTERM
  stops every backend with one shared grace period before SIGKILL.
- `kepler serve start --foreground` speaks systemd `READY=1`/`STOPPING=1`
  notifications; `contrib/kepler-serve.service` uses `Type=notify` and the
  default model chosen by `kepler use`.
- `kepler chat` attaches to a running engine as a client, keeps journals,
  `.meta` and KV snapshots local, and switches `/model` or `/ctx` in place
  with rollback on failure. `KLLM_CHAT_ENGINE=0` forces the local runtime.
- Responsive TUI: background model loading and generation, persistent
  per-session message queue, `/status`, `/stop` and Esc/Ctrl-C cancel,
  settings panel usable during generation (safe fields apply immediately,
  model/ctx deferred), and a first launch without a model that opens the
  TUI instead of exiting.
- Session tabs and background runtime: `tabs.state`, `/tabs`, `/tab
  N|new|close [N]`, persistent `.queue`/`.park`/`.allow` files,
  `/approve` and `/deny`, per-journal run locks, detached
  `chat --session-worker <journal>` workers, and tabs that continue in the
  background after the TUI exits while parked tool calls wait for approval.
- Cross-session system-prompt/tool-schema prefix cache for the local chat
  runtime, in addition to the engine's prefix cache.

## GPU and runtime performance

- PR #8: decode fusions for residual add + RMSNorm, GDN q/k L2
  normalisation and conv-SiLU/prep, SWAR nibble unpacking for Q4/Q4_K GEMV,
  two-stage parallel argmax for large vocabularies, and decode-only split-KV
  chunk sizing (`KLLM_KV_DCHUNK`).
- PR #9: GPU-resident D2D prefix snapshots (`RtGpuSnap`), a benchmark for
  the GPU prefix cache and greedy verify mode.
- Host-RAM streaming reuses host weights instead of allocating pinned slabs
  and defers host release until the GPU plan succeeds.
- Vision fixes for the Qwen3.5-VL GPU tower and batched image prefill.
- Phase-2 paged/batched KV (`KLLM_PAGED=1`): shared page arenas for forked
  and batched sessions, copy-on-write page tables, per-session sequence
  tables, and B>1 paged prefill/decode (`rt_session_fork`, `rt_batch_*`).
- `install.sh` replaces installed binaries atomically during updates.

## Verification

- `make test-fast`: **69/69** model-free checks passed.
- `make test` on Qwen3.5-0.8B MTP Q4_K_M: **79/79** checks passed,
  including the responsive TUI/queue, tabs, engine pool, snapshot/prefix
  cache and voice/ASR/planner suites.
- Strict `-Werror -fsyntax-only` compiles and `git diff --check` are clean.
- `make lint`: **153 kernels, 0 failures**.
- `make release-tarball` built `kepler-llm-linux-x86_64.tar.gz` (22 MB) and
  its `VERSION` / pkg-config metadata report `0.4.0`.
- CI covers the Python binding, CPU unit tests, SSE2 baseline, memory check,
  tarball, prebuilt archive and CLI smoke test.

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
`SHA256SUMS`; its `VERSION` file and the chat status line report `0.4.0`.
Model assets for voice/vision are documented in `docs/kepler-cli.md` and
`docs/model-manifest.md`; they are not bundled in the archive.

## Known limits

- Qwen3.8-27B support is implemented on CPU and GPU, but still needs
  validation on a real 27B model with a larger-VRAM host; dense `qwen3` is
  not supported.
- Audio input is WAV 16 kHz PCM16; `mp3/opus` and ZAC-1 are not supported.
  The voice assistant is a hands-free chat loop, not an always-on assistant
  daemon; echo-gate/AEC, full duplex and a local wake-word detector before
  ASR are still future work, and barge-in is opt-in and needs a configured
  wake word.
- Gemma 4 text and audio run on the CPU only; there is no image or music
  generation and no classification endpoint. Audio/vision remain previews.
- AVX2 code is built but has not been validated on an AVX2-only host.
- Multi-GPU execution uses layer split; tensor parallelism is not
  implemented. Paged/batched KV remains opt-in (`KLLM_PAGED=1`) for
  full-resident q8/q8 plans; other KV formats and split/streamed plans
  stay dense.
- The API, `chat.conf` and flags may still change; production guarantees
  such as backups and output validation remain the user's responsibility.
