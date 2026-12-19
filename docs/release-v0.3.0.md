# KeplerAI (kepler-llm) v0.3.0 — Gemma 4, worker engines and tool policies

**2026-12-19**

Since v0.2.0 the runtime gained a second model family, a separate worker
process for engine RPC, multi-GPU and host-streaming paths, and a more
complete chat/CLI surface. The project is still a 0.x preview: text remains
the best-tested path, and the limits listed at the end are intentional for
this release.

## Gemma 4 (experimental)

- Text backbone loader and scalar CPU forward (`src/gemma4.c`,
  `src/forward_gemma4.c`), its chat template and same-turn tool-call DSL in
  `chat`/`serve`. The planner and `kepler doctor` recognise Gemma 4.
- Vision tower `gemma4v` with image preprocessing (`src/vision_image.c`) and
  a CPU or GPU encoder; images use `<|image>`/`<image|>` markers and the
  text model stays on the CPU path for image turns.
- Audio encoder `gemma4a`, its log-mel frontend and `rt_feed_audio` on CPU.
  The Gemma 4 audio path is library-only in this release.
- Qwen3.5-VL interleaved mrope (`rope_sections`) works on the CPU and GPU
  text paths.

## Engine, workers and memory

- A standalone engine worker process with endian-stable RPC, client and
  server (`tools/engine_worker`, `tools/engine`, `src/engine_*.c`): several
  clients share one loaded model, stream tokens, cancel requests, reuse the
  longest prefix, and park/resume named snapshots in worker RAM.
- GPU inventory, pool and lease ledger (`src/gpu_pool.c`,
  `src/gpu_inventory.c`); engine replicas and layer-split groups are placed
  through leases, and `serve` can spread workers across GPUs with a
  pre-flight VRAM budget.
- Multi-GPU layer split with pipelined prefill (`KLLM_DEVICES`,
  `KLLM_SPLIT`), host-RAM layer streaming (`KLLM_STREAM`) with a host budget
  planner, and n-gram speculative greedy decode (`KLLM_SPEC=ngram`) with
  exact rollback in batches.
- Opt-in phase-1 paged KV attention (`KLLM_PAGED=1`) and its CPU/GPU tests
  and pools. The phase-2 batched paging work is not part of this release.
- `serve` request queue with wait timeouts (`KLLM_QUEUE_MAX`,
  `KLLM_QUEUE_TIMEOUT`) and optional idle prewarm for ASR/TTS/vision
  (`KLLM_PREWARM`).

## Chat, CLI and API

- Declarative tool permissions `allow`/`ask`/`deny` via `chat.conf`, `/policy`
  and `--policy`; `--auto` and policy-aware agent prompts.
- `kepler sessions list|export|delete` (`--json`), one-shot
  `kepler chat -p/-q/-f` with `--format json/--file/stdin`, and `/models`
  with grouped local, vision and remote choices.
- OpenAI-compatible cloud gateway models (`cloud://...`, OFM) next to
  `llama://` engines; in-place engine reload when switching model or ctx;
  GitHub release check and `/update`.
- `kepler models`, `kepler info`, `kepler debug paths|config|agents` and
  new debug/policy tests.
- `libkepler`: cooperative cancellation and timeouts, per-model serialised
  generation queue, device capability report and C++ wrappers; the CUDA
  driver and runtime backends sit behind `GpuDriver`/`KlBackend` tables.

## Fixes and cleanup

- `fix: recognize standard JSON tool calls` (`3145076`).
- Near-duplicate JSON/printf, WAV, model discovery, session and ONNX paths
  were consolidated into shared helpers/modules.
- Large files were split along cohesive seams: `chat.c` → `chat_render.c`,
  `runtime.c` → `runtime_gpu.c`/`runtime_spec.c`/`runtime_media.c`/
  `runtime_snap.c`, `serve.c` → `serve_chat.c`/`serve_http.c`/`serve_audio.c`/
  `serve_image.c`/`serve_queue.c`, `kepler.c` → `kepler_runs.c`/`kepler_pull.c`,
  the `chat` frontend into `tools/chat_*.c`, plus ONNX CPU shape, vision
  image, Gemma 4 mel and agent screenshot modules.
- `make`/`all` now builds production tools only; tests are manifest-driven
  (`tests/suites.json` + `tests/run_tests.py`) with a single `tests/testsuite`
  dispatcher and parallel model-free execution.
- `gguf_tensor_data()` accepts a `const GgufFile *`.

## Verification

- `make test` on Qwen3.5-0.8B MTP Q4_K_M: **78/78** checks passed.
- `make test-fast`: **58/58** model-free checks passed.
- SSE2 `make baseline` build + `make test-fast`: **58/58** passed; normal
  SSE4.1 build restored afterwards.
- `make lint`: **153 kernels, 0 failures**.
- `make fuzz`: `fuzz_gguf` 5080 cases, `fuzz_json` 20053 checks,
  `fuzz_jstr` 20000 iterations under ASan/UBSan — 0 failures.
- `make python-test`, `make smoke`, `test_pull.sh`, HTTP/snapshot/prefix/tools
  serve checks, `test_agent_e2e.py`, `test_chat_soak.py` and
  `test_serve_soak.py` passed.
- `make dist` and `make release-tarball` build the archives; the relocatable
  archive unpacked and ran `bin/kepler --help`, with `VERSION` reporting
  `0.3.0`. `make memcheck` runs in CI (valgrind is not installed on the
  reference machine).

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
`SHA256SUMS`; its `VERSION` file and the chat status line report `0.3.0`.
Model assets for voice/vision are documented in `docs/kepler-cli.md` and
`docs/model-manifest.md` and are not bundled in the archive.

## Known limits

- Qwen3.8-27B support is implemented on CPU and GPU but still needs
  validation on a real 27B model with a larger-VRAM host; dense `qwen3` is
  not supported.
- Audio input is WAV 16 kHz PCM16; `mp3/opus` and ZAC-1 are not supported.
- Gemma 4 text and audio run on the CPU only; there is no image or music
  generation and no classification endpoint. Audio/vision remain previews.
- AVX2 code is built but has not been validated on an AVX2-only host.
- Multi-GPU execution uses layer split; tensor parallelism is not
  implemented. Phase-2 paged/batched KV work remains on its work branch.
- The API, `chat.conf` and flags may still change; production guarantees
  such as backups and output validation remain the user's responsibility.
