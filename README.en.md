# KeplerAI (kepler-llm)

[Русский](README.md) · **English**

**KeplerAI** is the human-facing project name; the repository, `kepler`
binary, packages and install paths stay `kepler-llm` / `kepler` so existing
installs and links keep working.

**A local AI engine for old NVIDIA Kepler GPUs (sm_30, including the GT 740M)
and CPU — and a voice and agent assistant built on it: local LLMs (GGUF,
Qwen3.5, Gemma 4), speech recognition and synthesis (GigaAM-v4, TTS), vision
(preview), and tools for files, the web, documents and the Linux desktop.
With no CUDA toolkit, nvcc, Vulkan or onnxruntime.**

The foundation is the engine: a small, readable C/PTX runtime that talks to
`libcuda` directly and ships its own PTX kernels, which the driver JIT-compiles
at startup; it also runs on the CPU, just slower. It is built for old GPUs that
modern stacks no longer support well.

The local assistant is built on top: `kepler serve` owns the models and the
OpenAI-compatible API, `kepler chat` is a full-screen TUI with tabs and
background tasks, `kepler voice` and hands-free mode cover speech input and
spoken replies, `kepler daemon`/`kepler planner` provide scheduling, a task
queue and a dashboard, and the `agent`/`plan` modes use tools under an access
policy. Inference runs locally, with no cloud; only the web tools need the
internet.

> This README is available in English (this file) and Russian
> ([README.md](README.md)).
>
> **Русская версия:** [README.md](README.md).
>
> New to Linux or LLMs? Step-by-step beginner guide (in Russian):
> [docs/beginner.ru.md](docs/beginner.ru.md).

> **Status: an engine for old GPUs and a local assistant built on it, under
> active development.** It already runs Qwen3.5-0.8B/2B/4B, serves an
> OpenAI-compatible endpoint and includes a full-screen terminal chat with tabs
> and background tasks, including a CPU-only path; native TTS/ASR, a hands-free
> voice mode, a scheduler daemon and a Qwen3.5-VL vision preview are included
> too. The project is young: Kepler (sm_30) and a handful of GGUF quants are tested in
> depth, the API and config format can still change, and unusual drivers may
> expose rough edges.
> Fine for personal experiments and small jobs; for production, test your own
> models and workflows first.

## Why

Old Kepler cards (GT 640/740M, K80, …) still have useful memory bandwidth, but
new CUDA toolkits dropped `sm_30` and many inference engines now require
Vulkan/Metal/CUDA 12. This project keeps those cards usable with a plain C
runtime, hand-written PTX and a GGUF loader — and leaves the door open for
other legacy GPUs.

It started with an old laptop and a stubborn question: why should a 2 GB
GT 740M be useless for local LLMs? Modern stacks either did not see the card
or crawled through Vulkan, so the runtime was rebuilt from `libcuda`, PTX and
measurements. It was built by a human and an AI agent in a tight loop: every
kernel was checked against a reference, not against a feeling that it looked
right.

It also runs models that are larger than VRAM. If the whole model does not
fit, the engine picks between the largest layer suffix that does fit and a
priority split that keeps every layer's attention/GDN on the GPU while placing
FFNs in the remaining VRAM (the rest of the FFNs run on the CPU). The GPU still
owns the LM head, so a token crosses PCIe only a few times.

The reference machine is a 2012 laptop: Intel Core i3-3217U (Ivy Bridge,
2C/4T, SSE4.1 + AVX, **no AVX2/FMA**), 8 GB RAM, and GeForce GT 740M (GK107,
2 GB). It runs Ubuntu 26.04.1 LTS on the mainline `7.2.6-070206-generic` kernel
with a custom DKMS build of the NVIDIA `470.256.02` driver (the stock 470
package predates that kernel), and GCC 15.2. The default build targets that
baseline — SSE4.1 on the host and autodetected PTX on the GPU. AVX2 and
`sm_35` are not required; the Makefile probes the local card and `KLLM_SM`
still overrides the target.

Verified on that machine with Qwen3.5-0.8B Q4_K_M:

| metric | kepler-llm | llama.cpp Vulkan, default | llama.cpp Vulkan, `-b 128 -ub 64` | llama.cpp CPU (4 threads) |
|---|---:|---:|---:|---:|
| decode (ctx≈0, graph) | **21.4 tok/s** (46.8 ms/tok) | 9.5 tok/s | 9.4–9.6 tok/s | 8.12 tok/s |
| prefill, ~1k tokens | **95.3 tok/s** (93.6 at 529) | ~7 tok/s | 61.4 tok/s | — |

21.4 tok/s is the forward-only decode ceiling at near-zero context with the
CUDA graph enabled (`tests/test_logits`, no sampler or CLI overhead). A real
chat at context 2048 measures 19.3–20.1 tok/s depending on run and clocks; see
the table below.

Prefill by prompt length (same Q4_K_M model, q8 KV). 529 and 925 tokens run at
ctx 2048, 1509 and 5686 at ctx 16384: a longer cache does not change the rate,
prompt length does.

| tokens | tok/s | |
|---:|---:|---|
| 529 | 93.6 | |
| 925 | 95.2 | peak at medium chunks |
| 1509 | 89.7 | |
| 5686 | 77.1 | long context |

`kepler benchmark model.gguf` prints this table (prefill and decode at
128/512/2048/4096 tokens) for any model, so a new GPU can be compared without
hand-running the test binaries.

The two Vulkan columns are two different scenarios. "Default" means the stock
`ubatch 512`, which collapses on Kepler: prefill drops to ~7 tok/s at 1k (and
to 3.8 at pp256) — that is what most users see when they just run Ollama or
llama.cpp without flags. Setting `-ub 64` by hand makes the same llama.cpp read
much faster — 61 tok/s at 1k. Generation is independent of `ubatch` and stays
around 9.5 tok/s either way.

So the honest picture is: **kepler-llm is roughly 2× faster at generation in
any configuration**, beats stock Vulkan at reading by more than 10×, and at
~1k tokens is also about 1.5× faster at reading than hand-tuned llama.cpp
(`-ub 64`). The reason is architectural: dense prefill projections run in
64-token tiles, while llama.cpp's Vulkan path is weak on this Kepler card; the
GDN scan inside a chunk is one launch but still walks tokens in order, and the
KV append runs one token at a time. These are the parts that still limit
prefill, not the absence of a working batched path.

A Qwen3.5-2B Q4_0 model also fits entirely in the same 2 GB and decodes at
**10.4–10.5 tok/s**. The LM head (248320×1024) runs at 22.1 GB/s, ~90% of the
measured 24.6 GB/s memory ceiling. Full profile:
[docs/architecture.md](docs/architecture.md).

Chat and HTTP API, greedy, short prompts, context 2048:

| path | model | prefill | decode |
|---|---|---:|---:|
| `kepler chat` | 0.8B Q4_K_M | 61.6 tok/s | 20.0 tok/s |
| `/api/chat` | 0.8B Q4_K_M | 59.6 tok/s | 19.9 tok/s |
| `/api/generate` (raw) | 0.8B Q4_K_M | 43.9 tok/s | 20.1 tok/s |
| `kepler chat` | 2B Q4_0 | 16.0 tok/s | 10.5 tok/s |
| `/api/generate` (raw) | 2B Q4_0 | 14.4 tok/s | 10.4 tok/s |
| `kepler chat` (CPU, 4 threads) | 0.8B Q4_K_M | ~28 tok/s | ~10 tok/s |

CPU prefill is at parity with llama.cpp on this host; CPU decode is about
1.3× faster. The CPU path is benchmarked separately in the release notes and
in [docs/history.md](docs/history.md).

The CLI and the API return the same text for the same prompt, seed and
temperature (checked byte-for-byte on greedy prompts). A client that closes a
streaming response stops generation instead of blocking the next request.

## Install

Requirements: Linux x86-64. The GPU path needs an NVIDIA driver with
`libcuda` (Kepler or newer); without a GPU the CPU path works, just slower.
**The CUDA toolkit is not required.** The one-command installer uses a
prebuilt archive when the release publishes one, which only needs `curl` and
`tar`; otherwise it builds from source, which additionally needs a C compiler
(`gcc`/`clang`), `make` and `python3`.

The default host build uses SSE4.1 (every x86-64 CPU since Nehalem, 2008).
`make baseline` targets SSE2 and falls back to the scalar dot path at
runtime on CPUs without SSE4.1; `make avx` builds for AVX hosts (no
measurable gain on the reference Ivy Bridge). A source install tunes the
non-dispatched code with `-march=native` automatically, since it runs on the
machine that built it; `KEPLER_NATIVE=0` opts out. The redistributed prebuilt
archive stays on the SSE4.1 baseline and needs no compiler. PTX targets the
local GPU by default: the
Makefile asks `libcuda` for its compute capability (device `KLLM_DEVICE`,
default 0) and falls back to `sm_30`.
Override with `make SM=61` (or `KLLM_SM=61 make`) for a newer card.

### Driver on a modern kernel

The official NVIDIA 470.256.02 installer no longer builds on kernels newer
than 6.8, and 470 is the last branch that supports Kepler. Install a patched
driver first; a ready DKMS installer with patches for 6.8 – 7.4 lives here:
[nvidia-470-modern-linux](https://github.com/semenchikpaha/nvidia-470-modern-linux).

Driver and engine, two commands (reboot in between):

```sh
# 1. driver: patches, build, DKMS; asks for sudo
git clone --depth=1 https://github.com/semenchikpaha/nvidia-470-modern-linux.git \
  && cd nvidia-470-modern-linux && ./install.sh

# 2. after reboot — the engine
curl -fsSL https://raw.githubusercontent.com/semenchikpaha/kepler-llm/main/install.sh | sh
```

On Debian/Ubuntu use `nvidia-tesla-470-driver` from Sid instead of step 1;
on Fedora, `akmod-nvidia-470xx` from RPM Fusion. Secure Boot, X11/Wayland
and troubleshooting notes are in the installer's README.

### One command (prebuilt or source)

```sh
curl -fsSL https://raw.githubusercontent.com/semenchikpaha/kepler-llm/main/install.sh | sh
```

It installs the Linux x86-64 archive attached to the latest release when one
is available, or builds from source otherwise. Set `KEPLER_PREBUILT=0` to
force a source build, or `KEPLER_TARBALL=./archive.tar.gz` for an offline
install.

Installs into `~/.local` by default. Use `PREFIX=/usr/local` for a system-wide
install:

```sh
curl -fsSL https://raw.githubusercontent.com/semenchikpaha/kepler-llm/main/install.sh | PREFIX=/usr/local sh
```

### Manual

```sh
git clone https://github.com/semenchikpaha/kepler-llm.git
cd kepler-llm
make -j"$(nproc)"          # generate PTX + build
make install               # PREFIX=~/.local by default
```

`make install` copies the binaries and PTX kernels into
`$PREFIX/lib/kepler-llm/` and links `kepler`, `chat`, `serve`, `engine` and
`tokenize` into `$PREFIX/bin`. It also adds **Kepler Chat** (plain
`kepler chat`) to the application menu, with the `kepler` icon. Settings
open inside the chat: the `settings` button in the bottom bar or
`/settings`.

More options and troubleshooting: [INSTALL.md](INSTALL.md).

## Get a model

Text LLMs are standard GGUF files with `general.architecture = qwen35` (the
Qwen3.5 family, GPU/CPU/hybrid) or `gemma4` (the Gemma 4 text backbone: E2B is
checked, CPU-only for now and experimental; Gemma 4 image inputs via a
`gemma4v` `mmproj` and audio via a `gemma4a` `mmproj` are wired). TTS/ASR models are separate ONNX
graphs (optionally with a `kepler.json` manifest), and vision uses a separate
`mmproj*.gguf`. Models are not bundled in the repository or the release
archive. The fastest way to get a text model:

```sh
kepler pull qwen3.5-0.8b      # ~533 MB, good default for a 2 GB card
kepler pull --list            # the built-in list
```

`kepler pull` downloads from Hugging Face, resumes an interrupted download,
checks the GGUF signature, and saves into `[model].dir` (default `~/models`).
It also accepts any file: `kepler pull hf:owner/repo/file.gguf` (or simply
`kepler pull owner/repo/file.gguf`), a normal Hugging Face file link
(`.../blob/main/...` or `.../resolve/main/...`), or a direct `https://` URL.
The built-in list is `qwen3.5-0.8b`, `qwen3.5-2b` and
`qwen3.5-4b` (4B expects a bigger card or GPU+CPU offload). Each built-in
Qwen3.5 entry also downloads the matching vision projector
`mmproj-Qwen3.5-<size>-F16.gguf`, so images work out of the box.

See what is already in the model directory with `kepler list` and
`kepler models` (the latter reads the GGUF header and adds architecture,
`ctx`, layers, embedding size and whether a compatible vision `mmproj` is
available; `--json` for scripts). `kepler list` marks the selected default
(`selected`) and the model resident in the engine (`loaded`). Short engine
commands: `kepler use [model]` selects the default model (writes
`model.file` to `kepler.conf` and updates a running engine without switching
the loaded model), `kepler serve start [model]` starts the resident engine
(optionally preloading a model), `kepler serve status` shows its state,
`kepler unload [model]` / `kepler serve stop <model>` unload only the model
while the engine keeps running, and `kepler serve stop` stops the engine
itself. On a multi-GPU host `kepler serve start --workers N --devices 0,1`
keeps N HTTP `serve` replicas of the model (each pinned to its card via
`KLLM_DEVICE`) and routes every request to the least busy one. The old
`kepler start` is an alias for `kepler serve start`; the
engine control API (`/api/kepler/status`, `/api/kepler/load`,
`/api/kepler/unload`, `/api/kepler/default`,
`/api/kepler/snapshot/save|load`) is documented in `docs/kepler-cli.md`. `kepler debug paths|config|agents` prints the resolved
paths, the effective config and the chat modes — handy for bug reports.

Voice and vision are configured separately: TTS looks in
`~/.local/share/kepler/tts/silero_v5_6_ru` by default (fallbacks `ru_vits`
and `mms_rus`), ASR uses GigaAM-v4 from the Hugging Face cache or
`~/.local/share/kepler/asr`, and
vision uses `mmproj*.gguf` next to the model (or in its immediate
subdirectories) or an installed model under `~/.local/share/kepler/vision`
via `kepler.json`; the projector must match the text model embedding width
and architecture (`qwen3vl` or `gemma4v`). Gemma 4 audio (`gemma4a`) is
library-only for now (`audio_load`/`audio_encode` and `rt_feed_audio`):
the audio `mmproj*.gguf` comes from `KEPLER_AUDIO_MMPROJ` or
`~/.local/share/kepler/audio` via `kepler.json`; the WAV must be 16 kHz
PCM16 mono or stereo.
Check discovered pipelines
with `tools/model_info --scan ~/.local/share/kepler`; step-by-step notes are
in [docs/kepler-cli.md](docs/kepler-cli.md) and
[docs/model-manifest.md](docs/model-manifest.md).
Voice packages are installed and verified with `kepler voice`: `status
[--json]` reports discovered ASR/TTS/VAD engines and readiness without loading
them, `list` shows the package catalogue and installed directories, `check
[asr|tts|vad]` returns exit code 0/1, and `pull gigaam-v4-ctc|gigaam-v4-rnnt|gigaam-v4-rnnt-stream|
gigaam-vad|silero-v5-6-ru|ru-vits|all [--dry-run] [--force] [--mirror URL]`
fetches pinned Hugging Face revisions (resumable, via `.part` and `rename`,
with size checks, SHA-256 for Silero/the local dictionary/archives and `kepler.json`) into
`~/.local/share/kepler/{asr,tts,vad}/`. The ASR 64-mel
matrix is embedded in the binary, so Python/numpy and `asr_export.py` are
not needed for installation; an explicit `KEPLER_ASR_MEL` or
`gigaam_v4_mel.f32` file still wins. The `gigaam-v4-rnnt` package installs
the encoder as `model.onnx` plus `decoder`/`joint` graphs and its own vocab;
`status`/`check --json` report the selected mode (`ctc`/`rnnt`), and an
installed RNN-T model is selected with
`KEPLER_ASR_ONNX=~/.local/share/kepler/asr/gigaam-v4-rnnt` (otherwise
discovery prefers `gigaam-v4-ctc`). The `gigaam-v4-rnnt-stream` package
(`Tdhdcd/gigaam-v4-rnnt-stream-int8-onnx@8bfa195d…`) ships one tar archive
pinned by size and SHA-256 (frontend/step/decoder/joint + `pieces.txt`),
extracts only the pinned regular members with per-member SHA-256 checks into
the package directory, and writes a manifest with `frontend`/
`future_context_ms`; `voice status|check --json` expose `streaming`,
`frontend` and `context_ms`. The `gigaam-vad` package
(`istupakov/gigaam-vad-onnx@17f30d12…`, `vad.onnx` 8 MB, `config.json`,
`vad.yaml`) provides native GigaAM-v4 VAD on the same 64-mel frontend and
ONNX executor; `voice check vad` reports readiness and
`KEPLER_VAD_ONNX`/`KEPLER_VAD_MANIFEST` override the path.
The streaming `VadStream` (sliding window, contiguous probabilities, early
endpoint) is checked with `tools/vad_probe --stream`.
The `silero-v5-6-ru` package (`aiparkmsg/silero-tts-v5_6_ru@e292af96…`, CC
BY-NC-SA 4.0) is the primary TTS: four CPU graphs (acoustic/duration/pitch/
vocoder), `ngram_core.onnx` and `silero_ru.json` pinned by size and SHA-256,
plus the local `data/silero_ngrams.tsv` dictionary shipped with the install;
`pull silero-v5-6-ru` (alias `tts`) installs 48 kHz speech with 5 voices
(`aidar`, `baya`, `kseniya`, `eugene`, `xenia`), selected by name or id via
`KEPLER_TTS_SPEAKER`, with stress, ё and homograph handling. VITS (`ru-vits`,
`mms_rus`) remains the fallback.
`tools/asr_native --info` prints the resolved
mode, helper graph paths and streaming context.

The same file can be fetched with the Hugging Face CLI:

```sh
pip install -U "huggingface_hub[cli]"

# change the include pattern for Q5_K_M / Q6_K / Q8_0 if you prefer
huggingface-cli download unsloth/Qwen3.5-0.8B-GGUF \
    --include "*Q4_K_M.gguf" --local-dir models
```

A 0.8B Q4_K_M file needs roughly 0.7 GB of VRAM for weights; CPU-only mode
works too (`--n-gpu-layers 0`).

## Run

```sh
# interactive chat
kepler chat -m ~/models/Qwen3.5-0.8B-Q4_K_M.gguf

# one-shot, raw prompt (no chat template)
chat -m ~/models/Qwen3.5-0.8B-Q4_K_M.gguf --raw --greedy \
     -p "The capital of France is" -n 32

# same via the wrapper: no REPL, answer only (or -f json for scripts)
kepler chat -m ~/models/Qwen3.5-0.8B-Q4_K_M.gguf -q -p "Hello!"

# OpenAI/Ollama-compatible HTTP server (stream and tools)
serve -m ~/models/Qwen3.5-0.8B-Q4_K_M.gguf --ctx 4096
```

Check the host and the chosen backend:

```sh
kepler doctor ~/models/Qwen3.5-0.8B-Q4_K_M.gguf
kepler info   ~/models/Qwen3.5-0.8B-Q4_K_M.gguf
```

Context defaults to **8192 tokens**, with `q8_0` K/V cache and tiled prefill
attention enabled. On a 2 GB card that leaves plenty of headroom. If you prefer to use
the free VRAM instead, `--ctx auto` (or `ctx = auto` in the config) picks the
largest context that fits after weights, state and the reserve (by default
5% of VRAM, clamped to 64..512 MB), then keeps an extra 5% margin for
allocation fragmentation:

```sh
kepler chat model.gguf --ctx auto
```

### Chat: modes and settings

`kepler chat` starts as a plain conversation. The `agent` and `plan` modes
give the model local tools: `agent` has `read_file`, `list_dir`, `find_files`,
`search_text`, `fetch_url`, `web_search`, `read_page`, `memory_save`,
`memory_recall`, `memory_extract`, `memory_forget`, `schedule_add`, `schedule_list`,
`schedule_cancel`, `queue_list`, `queue_add`, `queue_cancel`, `write_file`, `write_doc`, `write_report`, `run_command`, `check_command` and `calculate`, plus `view_image` and `screenshot` when a
vision projector is available, and native desktop tools `open`, `volume`, `player`,
`brightness`, `notify`, `system_info`, `list_processes`, `kill_process`,
`list_windows`, `window`, `active_window`, `clipboard_read`, `clipboard_write`,
`type_text`, `press_key` and `mouse`; `plan` is read-only: `read_file`,
`list_dir`, `view_image`, `find_files`, `search_text`, `fetch_url`,
`web_search`, `read_page`, `memory_recall`, `memory_extract`, `schedule_list`, `queue_list`, `check_command`, `calculate`,
`system_info`, `list_processes`, `list_windows`, `active_window` and
`clipboard_read` (no writes, commands or desktop control). `check_command`
runs one read-only check without a shell: `git status/log/diff/show` (plus
listing `branch`/`tag`/`remote`/`stash list|show`/`worktree list`/`reflog
show` and other reading subcommands), `ls`, `pwd`, `stat`, `file`, `wc`,
`du`, `df`, `uname`, `id`, `readlink`; writing flags, external
diff/textconv programs, pipes and redirection are refused, output is capped
at 32 KiB and the timeout is 20 s.
`find_files` recursively searches files and directories under `path` (default:
the current directory) whose relative path contains the `query` substring
case-insensitively (ASCII and Cyrillic); `limit` defaults to 20, max 200.
Results are sorted, directories end with `/`, symlinked directories are not
followed, `proc`/`sys`/`dev`/`run` under `/` are skipped, the depth is capped
at 16 and unreadable directories are noted at the end. `search_text`
recursively searches text files under `path` for the `query` substring
case-insensitively (ASCII and Cyrillic) and returns matching lines as
`<path>:<line>: <text>` (sorted by path and line; `limit` defaults to 20, max
200). Binary files (containing a NUL byte), files over 1 MiB and `.git`
directories are skipped, symlinked directories are not followed, with the same
traversal bounds and unreadable-directory note. `fetch_url` (read-only) loads
an http:// or https:// page through the installed `curl` helper (argv, no
shell) and returns `title`, `url`, `content-type` and readable text: HTML has
scripts, styles, comments and boilerplate removed, entities decoded and block
tags turned into line breaks; `max_chars` defaults to 8000 (max 48000) and
marks cuts with `[truncated]`. It rejects non-HTTP schemes (`file://`), URL
credentials, local and private addresses (`localhost`, `*.local`, `127/8`,
`10/8`, `172.16/12`, `192.168/16`, `169.254/16`, `::1`, `fc00::/7`,
`fe80::/10`, etc.) — including every DNS answer and every redirect (up to 5,
each hop pinned through `curl --resolve`) — as well as binary bodies, pages
over 2 MiB and types such as `application/pdf`. Its policy resource is the URL
(`policy fetch_url ... allow|ask|deny`). Successfully extracted pages are
cached under `$XDG_CACHE_HOME/kepler/web` (default `~/.cache/kepler/web`;
directory `0700`, files `0600`, atomic writes, at most 200 pages and 32 MiB,
`KEPLER_WEB_CACHE=0` disables caching); `offline=true` reads only that cache
without network access or `curl`. `web_search` (read-only) queries the
`KEPLER_WEB_SEARCH_URL` template through `curl` (default
`https://lite.duckduckgo.com/lite/?q={query}`; `{query}` is replaced by the
percent-encoded query, and a template without the placeholder gets
`?q=`/`&q=` appended) and returns numbered results `[N] title`, URL and
snippet for citations. It understands DuckDuckGo HTML results
(`result-link`/`result__a` and `result-snippet`/`result__snippet`, plus
`uddg` redirect links) and JSON `{"results":[{"title","url","content"}]}`
(SearXNG with `format=json` or a custom index). `query` is capped at 512
bytes (whitespace is collapsed), `limit` defaults to 5 and maxes out at 10;
local and private URLs are filtered out of results. The endpoint gets the same
SSRF checks, limits and redirect handling as `fetch_url`; its policy resource
is the canonical query (`policy web_search ... allow|ask|deny`). With
`offline=true` it searches cached pages locally without the network: the
query is split into up to 16 terms, each of which must match
case-insensitively (ASCII and Cyrillic) in the title, URL or text; results
are ranked (title, URL, text; fresher first) and returned as
`search: N cached results ...` with snippets around the match, while an
empty cache yields `0 cached results`. `read_page` (approval-gated: it only
reads locally but exposes browser contents) reads an open Chromium/Chrome tab
through a native CDP client without `curl` or a shell using `KEPLER_CDP_URL`
(default `http://127.0.0.1:9222`; only the loopback hosts
`127.0.0.1`/`localhost`/`[::1]` with a port are accepted). Start the browser
with `--remote-debugging-port=9222`. It returns the tab list as `tabs: N`
(up to 64 shown, the rest counted), the selected `tab: N/M`, `title`, `url`,
cleaned page text and http(s) links; `tab` is the 1-based index (default:
first), `max_chars` defaults to 8000 and maxes out at 48000 (`[truncated]`
marks cuts), `max_links` defaults to 20, maxes out at 100 (`0` hides links).
Every `webSocketDebuggerUrl` must be loopback on the same port; an
unreachable/invalid endpoint, missing tab and CDP errors return a concrete
error. Its policy resource is `tab:<N>` (`policy read_page ...
allow|ask|deny`).
`read_file` (no approval, also available in `plan`) reads a text file as
numbered lines with `offset`/`limit` and `[truncated]` markers; binary files
with a NUL byte are rejected. If a file starts with `%PDF-` (within the first
1024 bytes), `read_file` extracts selectable text natively with no helpers or
libraries: it parses objects and streams (`FlateDecode` through a built-in
zlib/Deflate decoder, `ASCIIHexDecode`/`ASCII85Decode`), `/ObjStm` object
streams, the page tree with inherited resources, `/ToUnicode` CMaps
(`bfchar`/`bfrange`/`codespacerange`, Type0 `Identity-H`) and simple WinAnsi
fonts, then emits the text as the same numbered lines with `offset`/`limit`.
Encrypted or malformed PDFs return a concrete error; for text-less scans
`read_file` renders up to 4 requested pages with the optional `pdftoppm`
helper (144 DPI, `KEPLER_PDFTOPPM`, disabled by `KEPLER_PDF_RENDER=0`) into a
private cache, then optionally recognizes pages with `tesseract`
(`KEPLER_OCR_HELPER`, `KEPLER_OCR_LANG`, disabled by `KEPLER_PDF_OCR=0`) and
caches the text in a private `.ocr` file next to the PNG (0600, keyed by
helper and language, corrupt cache rebuilt). Recognized pages are returned as
text; remaining pages are passed to model vision as `RT_IMG` markers; limits
are 64 MiB per file and 8 MiB of extracted text.
`write_doc` builds a document from Markdown-like text (`#` headings,
paragraphs, `-`/`1.` lists, `---` rules): formats `txt`, `md`, `csv`, `json`
(validated), `html` (standalone styled page), `docx` (WordprocessingML),
`xlsx` (CSV into an Excel sheet), `pptx` (PowerPoint: `#`/`##` and `---`
start a new slide, `###` is a bold subheading, a body-only first slide gets
the `title`) and `pdf` (A4, wrapping by real glyph
advances, multiple pages; embeds a TrueType font as Type0/Identity-H with a
ToUnicode map, so Cyrillic text can be copied and searched). The format comes
from the path extension or the `format` argument; `title` sets the HTML
title, DOCX heading, XLSX sheet name, PDF title and PPTX title.
`.docx`/`.xlsx`/`.pptx` are packed by a built-in ZIP writer (stored entries,
CRC32) with no `zip` or office suite. For PDF the font is taken from `KEPLER_PDF_FONT` or looked up
among DejaVu Sans, Liberation Sans, FreeSans, Noto Sans and fonts in
`~/.local/share/fonts`/`~/.fonts`; when none is found the tool returns a
concrete error. It needs approval; its policy resource is the file path.
`write_report` builds a structured document from a built-in template
(`report` by default, `brief`, `memo`, `slides`) and fields `title`
(required), `subtitle`, `summary`, `content`, `author`, `date`, `to`, `lang`
(`ru`/`en`) and numbered `sources` (a JSON array of strings or
`{title,url,note}` objects, up to 100, normalized to one line). `report`
renders the title and metadata, a `## Summary` (`## Кратко`) section from
`summary`, the body and a final numbered `## Sources` section; `brief` is a
one-page extract with `summary` as the lead paragraph; `memo` adds a
`To/From/Date` (`Кому/От/Дата` for `ru`) header; `slides` builds a title
slide, a Summary slide, one slide per `#`/`##` section of `content` and a
final sources slide (a `---` separates the summary from the body). Formats
are `txt`, `md`, `html`, `docx`, `pdf` and `pptx` (path extension or
`format`; use `write_doc` for tables/`xlsx`), each rendered by the same
native writer as `write_doc` with an atomic write. At least one of
`content`/`summary` is required; limits are 512 bytes per field, 2048 bytes
per source and 1 MiB per report. It needs approval; its policy resource is
the file path.
`memory_save`/`memory_recall`/`memory_extract`/`memory_forget` provide built-in local
long-term memory for facts and preferences: a JSONL file at
`$KEPLER_MEMORY_DIR/memory.jsonl` (default
`$XDG_DATA_HOME/kepler/memory`, else `~/.local/share/kepler/memory`);
directory `0700`, file `0600`, atomic temp+rename writes, at most 500 entries
and 2 MiB. An entry is identified by `scope` (default `global`) and `key`;
`content` is up to 4096 bytes, `tags` are optional comma-separated tags and
`ttl` is a lifetime in seconds (0 means never; expired entries are hidden and
evicted on the next write). Saving the same `scope`+`key` bumps its version
and keeps the previous value as `old` (shown by `memory_recall` with
`history=true`); the output lists `[scope] key (vN, updated ...; tags: ...)`
and the text. By default `memory_recall` searches lexically,
case-insensitively (ASCII and Cyrillic), across key/tags/scope/content: every
query term must match and key/tag matches rank higher; it supports `scope`,
`tag` and `limit` (default 10, max 50) filters. `memory_forget` deletes one entry by `key`+`scope`, all
entries in a scope (`all=true` + `scope`) or everything (`all=true`).
`memory_save` and `memory_forget` need approval (policy resource
`<scope>/<key>`, or `scope:<scope>` / `*` for `all=true`); `memory_recall`
and `memory_extract` are read-only. `memory_extract` deterministically
suggests candidates without a model from "remember…"/"don't forget…" and
anchored profile phrases (name, location, preference, work, birthplace;
RU/EN) and never saves; interactive chat shows a suggestion after a turn
(`KEPLER_MEMORY_EXTRACT=0` disables it), and `memory_save` stores it after
confirmation. Memory is local and editable: plain JSONL plus
`kepler memory list|search|suggest|set|forget|export|import|path` (import merges by
default, `--replace --yes` replaces the store; export/import use the
canonical `kepler-memory` v1 JSON snapshot, see `docs/kepler-cli.md`).
Optional hybrid recall activates automatically when an OpenAI-compatible
`/v1/embeddings` endpoint is available (explicit `KEPLER_EMBED_URL`, or the
local engine discovered from `KEPLER_ENGINE_PORT`/
`~/.local/share/kepler/engine.json`): the query and uncached entries are
embedded in batches of up to 16 inputs (at most 4 requests, 10 s total
budget), vectors are cached in a rebuildable
`$KEPLER_MEMORY_DIR/vectors.jsonl` (0600, base64 float32, signature over text
and endpoint/model/prefixes), and semantic hits with cosine ≥
`KEPLER_EMBED_MIN_SIM` (default 0.75) are appended after lexical hits and
annotated `; sim 0.XX`; lexical hits that also match semantically are
boosted. `KEPLER_MEMORY_EMBED=0` disables embeddings; `KEPLER_EMBED_MODEL`
sets the model, `KEPLER_EMBED_API_KEY` supplies a bearer token (via a
private header file, never argv) and `KEPLER_EMBED_PREFIXES=auto|1|0`
controls `query: `/`passage: ` prefixes (auto for e5 models). Any
curl/HTTP/parse error, timeout or corrupt cache silently falls back to
lexical search, and save/forget/import prune stale vectors. SQLite/plugins
and automatic fact extraction from a dialogue are not implemented yet.
`schedule_add`/`schedule_list`/`schedule_cancel` provide local reminders: a
JSONL store at `$KEPLER_SCHEDULE_DIR/schedule.jsonl` (default
`$XDG_DATA_HOME/kepler/schedule` or `~/.local/share/kepler/schedule`;
directory `0700`, files `0600`, atomic writes, up to 500 reminders) and a
fired-event log `history.jsonl`. A reminder stores an id, title (up to 128
bytes, default `Reminder`), message (up to 4096 bytes; newlines and tabs are
allowed), `due` time, optional repeat interval `every` (up to 10 years),
optional cron schedule `cron` (5 fields `min hour day-of-month month
day-of-week` in local time: `*`, lists, ranges, `/n` steps, month/day
names; macros `@hourly`, `@daily`/`@midnight`, `@weekly`, `@monthly`,
`@yearly`/`@annually`; `7` is Sunday; `cron` cannot be combined with
`every`), optional file-change trigger `watch` (path made absolute at add
time; `~/...` and relative paths are resolved; metadata snapshot
`watch_sig` covers mtime/ctime/size; cannot be combined with
`in`/`at`/`cron`/`every`), optional web-page trigger `web` on the readable
text of a page (canonical `http://`/`https://` URL; the page is fetched when
the reminder is added and its text hash `web_sig` is 16 hex digits; cannot
be combined with `in`/`at`/`cron`/`every`/`watch`), optional system-event
trigger `event` (`proc:NAME` for a process running/stopped,
`power:ac` for AC power online/offline, `net:IFACE` for a network link
up/down; the baseline state is stored in `event_sig`; cannot be combined
with `in`/`at`/`cron`/`every`/`watch`/`web`) and counters; `schedule_add` takes `message`,
`title` and exactly one of `in` (seconds from now), `at` (Unix timestamp),
`cron` (the next match after now), `watch` (file or directory), `web`
(page URL) or `event` (system event `SPEC`),
`schedule_list` is read-only (`limit` up to 100, `history=true`), and
`schedule_cancel` removes by `id`. `kepler schedule run` or the foreground
daemon `kepler daemon [--interval DURATION]` delivers due reminders through
`notify-send` (argv after `--`, no shell; a missing or failing notifier is
not fatal and is recorded in history as `unavailable`/`failed`); missed
repeat occurrences (and missed cron matches) collapse into one firing with
a `missed` count and the `due` time advanced beyond now (for cron, to the
next match after `now`). A watch reminder fires when `watch_sig` no longer
matches (change, removal or reappearance of the path) and re-arms with the
new snapshot; history events carry the watched `watch` path. A web
reminder polls the page on every `run`/daemon tick: a change in the readable
text hash (`web_sig`) fires the reminder and re-arms it with the new
signature; a fetch failure neither fires nor changes the signature; history
events carry `; web URL`. An event reminder compares the current source state
(`/proc/*/comm` for `proc:NAME`, `/sys/class/power_supply/*` with type
`Mains`/`USB*` for `power:ac`, `/sys/class/net/IFACE/operstate` and
`carrier` when `unknown` for `net:IFACE`) with the stored `event_sig`; a
state change fires the reminder and re-arms it with the new signature, while
an unavailable source neither fires nor changes the signature; history
events carry `; event SPEC`. `kepler schedule run --speak` or `kepler daemon
--speak` (or `KEPLER_SCHEDULE_SPEAK=1`) also speaks fired reminders through
the native TTS voice (Silero/VITS); missing or failing TTS/audio backends are non-fatal
(notification and history are always delivered), and the daemon announces on
a bounded background queue so reminder ticks and watchdog heartbeats keep
flowing; the `run` JSON summary gains `spoken`/`speak_failed`. `schedule_add`
and `schedule_cancel` need approval (policy resources are the title and
`id:<N>`), while `schedule_list` is read-only. Manage and inspect reminders from the CLI with
`kepler schedule list|add|cancel|run|log|next|path` and `kepler daemon`, see
`docs/kepler-cli.md`. For an overview open `kepler planner [--month
YYYY-MM] [--out FILE] [--open] [--json]`: an offline HTML dashboard with no
network access or external resources (an inline script adds local search and
kind filters), showing a month calendar, upcoming reminders, triggers, the
task queue and firing history; by default it writes
`~/.local/share/kepler/planner.html` and `--out -` prints the HTML to stdout.
`kepler planner --serve [--port N]` starts an interactive loopback UI on
`127.0.0.1` (default port 8765, `0` picks a free one): forms add one-shot,
repeating and cron reminders, cancel reminders and queue tasks, run due
reminders now and clear finished tasks; every POST is protected by a
per-process CSRF token, the page live-refreshes on state changes via
`/api/revision`, and month navigation plus live search/filter are built in.
The "Настройки" (Settings) link opens `/settings`, a browser form to set the
model/context, the voice assistant (the "Голосовой ассистент" preset enables
hands-free, the "кеплер" wake word and spoken replies), generation and tools
once, and to load/unload the resident engine model or change its default.

A persistent local queue lives at `kepler queue
list|add|show|cancel|clear|run|path`: JSONL store
`$KEPLER_QUEUE_DIR/queue.jsonl` (default `$XDG_DATA_HOME/kepler/queue` or
`~/.local/share/kepler/queue`; directory `0700`, files `0600`, atomic writes,
up to 500 tasks and 4 MiB). A task has one of two kinds. An `argv` task stores
an argv vector (1..64 entries, run through `execvp` without a shell, stdin
from `/dev/null`); stdout+stderr are captured into a bounded tail (64 KiB,
prefixed with `[...truncated...]` on overflow). An agent task (`add
--agent|--plan`) stores a prompt (1..4096 bytes), mode, step budget
`--max-steps` (1..100, default 20), up to 32 `--policy` rules,
`--allow-tools`/`--auto` flags and optional `--model`, `--ctx`, `-n`; the
worker runs headless `chat --format json` and stores the final `answer` or a
JSON/parse/process error. Both kinds store `due`, `attempts`/`max_attempts`
(1..20), per-attempt `timeout` (1s..24h; default 60s for argv and 300s for
agent) and status `pending|running|done|failed`. `queue
add` takes `--in DURATION` or `--at UNIX_TIME` (default: now), `--attempts`
(default 3), `--timeout` and the command after `--` (or starting at the first
non-option argument); for an agent task use `-p/--prompt` or positional
words. `queue run` executes due tasks one at a time in their own process
group: a non-zero exit, signal, invalid JSON or timeout (SIGTERM, then
SIGKILL) schedules a retry with exponential backoff 5s, 10s, ... up to 1h
until attempts run out; only one worker per store runs at a time
(`worker.lock`). A task left `running` by a crashed worker is recovered on the
next `run`: it is rescheduled or marked `failed` with `interrupted before
completion`. `kepler daemon` holds `worker.lock` and processes the queue on
a background worker thread on every tick alongside reminders and watchdog
heartbeats; when another worker already owns the lock it logs a warning and
keeps delivering reminders. The queue persists on disk across daemon restarts;
a graceful `SIGTERM` interrupts a running task and leaves it `pending` without
consuming an attempt. Agent queue tools: `queue_list` (read-only, `limit`
up to 500, `status` filter, available in `plan`), `queue_add`
(prompt/mode/steps/policy/attempts/timeout, needs approval with policy
resource `queue`) and `queue_cancel` (approval, resource `id:<N>`). `open` launches
a URL, file or directory with the
default application (`xdg-open`/`gio`, no shell) and expands `~/...` and
`Desktop/...` paths. `volume` reads or changes the default output volume
(`get`, `set N`, `up`/`down`, `mute`/`unmute`/`toggle`) through `wpctl` or
`pactl`. `player` queries or controls the active MPRIS media player (`status`,
`play`, `pause`, `play-pause`, `next`, `previous`, `stop`) through `playerctl`
and reports `Media: <status> - <artist> - <title>`. `brightness` reads or
changes the screen brightness (`get`, `set N`, `up`/`down`) through
`brightnessctl` and reports `Brightness: N%`. `notify` shows a desktop
notification (`title`, `body`) through `notify-send` without a shell.
`system_info` reads native host facts (hostname, OS/kernel, uptime, load,
CPU, memory/swap, free space on `$HOME`, battery and local time) from
`uname`/`/proc`/sysfs/`statvfs` with no external helpers. `list_processes`
only reads `/proc` and shows processes with the largest resident memory
(`limit`, default 10, max 100). `kill_process` sends `SIGTERM` (`term`,
default) or `SIGKILL` (`kill`) to a process by `pid` through `kill(2)`,
refusing PID 1 and the assistant's own process. `list_windows` only
lists open windows (title, class, id), while `window`
controls them: `focus` + `match` (substring of title or class), `next`/`prev`,
`close` (with `match` or the active window). On Hyprland it uses
`hyprctl clients -j` and `dispatch` (`focuswindow`/`closewindow` by address,
`cyclenext`, `killactive`); on X11 it uses `xdotool` + `xprop` (list, focus,
close; `next`/`prev` are honestly unsupported). `screenshot target=active`
captures the focused window and says so explicitly if only a full-desktop
capture is available; `find_files`, `search_text`, `fetch_url`, `web_search`, `memory_recall`, `memory_extract`, `active_window`,
`list_windows`, `system_info`, `schedule_list`, `queue_list`, `check_command`, `calculate` and `list_processes` are read-only, while
`write_file`, `write_doc`, `write_report`, `run_command`, `read_page`, `memory_save`, `memory_forget`, `schedule_add`, `schedule_cancel`, `queue_add`, `queue_cancel`, clipboard, input, `open`, `volume`, `player`, `brightness`, `notify`,
`kill_process` and `window` ask for approval like writes and commands. Desktop
actions use the existing command-line helpers (`xdg-open`/`gio`,
`wpctl`/`pactl`, `playerctl`, `brightnessctl`, `notify-send`, `hyprctl`,
`xprop`,
`xdotool`, `grim`/`gnome-screenshot`/
`spectacle`/`scrot`/`import`/`maim`, `wl-copy`/`wl-paste`, `xclip`/`xsel`,
`wtype`, `ydotool`, `curl`) and return concrete capability errors when none is
installed. Writes and commands ask first: Enter/`н`/`y` allows once, `т`/`n`
denies, and `ф`/`a` always allows that tool for the session (both EN and RU
layouts work; `--allow-tools` skips the questions for scripts, `--auto`
approves the `ask` level but never `deny`). Declarative rules
`policy <tool> <pattern> allow|ask|deny` with path, command and URL wildcards live
in `chat.conf`, can be
added with `/policy` inside the chat, or passed for one run as
`--policy "..."`. The
`agent`/`plan` system prompt includes the current directory, home and the desktop directory
from XDG `user-dirs.dirs`, and tools accept `~/...`, `Desktop/...` and
`Рабочий стол/...` paths. Switch with `--mode agent` or `/mode agent`; the
mode is shown in the status line. Switching modes mid-conversation keeps the
context: history and the KV cache stay, and the next turn receives a short
system note plus the current tool schemas.
The same modes work without the REPL in a single request: `kepler chat -p
"..." --mode agent` (or piped stdin) runs a headless tool turn with the same
policy and `--max-steps`; stdout carries only the final answer or the JSON
document, while the tool trace and notes go to stderr. Without a TTY,
`ask`-level calls are denied unless `--allow-tools`, `--auto` or a
`policy ... allow` rule approves them; `deny` always wins.

With no model argument and no configured default, `kepler chat` opens the
model picker right away; the chosen model is saved to
`~/.config/kepler/chat.conf`. Switch models inside the chat with `/model`
(no argument opens the picker) or `/model path/to/model.gguf`. The
`/models` command prints the same list without opening the picker: local
GGUF files, `cloud://` OFM models and `llama://` engines are grouped, the
current model is marked `*`, and cloud rows show their context
(`OFM · ctx N`). Without a TTY, `/model` with no argument prints that list
too. The engine is
swapped inside the running chat: the interface, journal and history stay
(history is re-prefilled into the new context when it fits). `/ctx` reloads
the engine with the new context size the same way; an unchanged path or size
does nothing. A failed load restores the previous model.

When the resident `kepler serve` engine is already running, `kepler chat`
with a local GGUF (a path inside the engine's `model_dir` or a bare model
name) asks the engine to load it via `/api/kepler/load` and talks to it as a
`llama://` client: the LLM and VRAM stay with the engine, while the journal,
`.meta` and KV snapshots stay local to chat. `KLLM_CHAT_ENGINE=0` keeps the
in-process runtime (also used for `--image`/`--mmproj`/`--raw`). In this mode
`/model` and `/ctx` switch inside the engine (changing `ctx` restarts the
backend), keeping the interface, journal and history; a model outside the
engine's `model_dir` is rejected and the previous one stays. The
interface language is `/lang en|ru`; the `/settings` panel also has `ctx`
and `language` rows.

On an interactive TTY (without `--mic`/`--hands-free`/`--image`/`--format
json`/`--quiet`) the full-screen chat opens immediately instead of waiting
for the model: loading and turns run on a background worker thread, so input,
`/status`, `/settings` and `/lang` stay responsive while a model loads or
a reply streams. Messages typed during a turn wait in a queue (`[queued: N]`)
and run one at a time in input order; the queue lives beside the journal
(`<journal>.queue`), survives an abnormal exit and is picked up when the same
session is reopened with `/resume`, while an empty queue file is removed.
A lone Esc (not arrows or other escape sequences) or `Ctrl+C` interrupts
the current turn (`/stop` does the same); a model load is not cancellable.
`/status` reports `idle`/`loading`/`generating`, model, backend, ctx, queue
length and, in engine mode, the engine state. While the worker is busy only
`/stop`, `/status`, `/settings`, `/lang`, `/speak`, `/help` and exit are
accepted; `/settings` opens the panel, applies safe interface fields at
once and hands model/ctx changes to the worker when it is free. `/model`
and `/ctx` in the TUI also schedule a background load/reload without
blocking the screen; on failure the model, ctx and `chat.conf` roll back.

Session tabs survive closing the TUI: the set of open tabs and the active
one live in `tabs.state` beside the journals and are restored on the next
start (the active tab is shown immediately and its history is rebuilt once
the model loads). `/tab new`, `/tab N`, `/tab close [N]` and `/tabs` manage
tabs; the title bar marks the active tab with `*`, a parked approval with
`!` and a queued message with `+`. Background `chat --session-worker
<journal>` processes keep draining each journal's queue
(`<journal>.queue`): they start when the TUI exits or a tab is switched,
hold `<journal>.run.lock` (one worker per journal) and do not start for a
parked tab. When a tool needs approval the turn parks in `<journal>.park`,
the message goes back to the head of the queue and the tab is marked `!`;
`/approve` writes a one-shot `<journal>.allow` and wakes the worker, `/deny`
drops the park, the approval and the queued message.

Conversations are journaled on disk: `/sessions` lists saved sessions and
`/resume` continues one (the KV snapshot next to the journal avoids
re-prefill; `KLLM_CHAT_SNAP=0` disables snapshots, `/sessions clean` removes
old ones). Instead of a local GGUF you can connect a running llama.cpp server
with `/model llama://127.0.0.1:8080` (engines on common ports are discovered
automatically). You can also use a free cloud model through the local
Our Free Model (OFM) gateway: `/model cloud://deepseek-v4.1-flash-free`
(or pick it in the model picker; default gateway `http://127.0.0.1:18900/v1`,
key read from `~/.local/share/ofm/settings.json`, override with
`KEPLER_CLOUD_URL`/`KEPLER_CLOUD_KEY`). In `llama://` mode (including through
the `kepler serve` engine) `/resume` works with a KV snapshot: the journal and
`.jsonl.kv` stay local next to each other, and the engine saves/loads the
active model's KV through `/api/kepler/snapshot/save|load`. Cloud `cloud://`
models have no KV snapshots — `/resume` replays the history from the journal.

Voice: `Ctrl+G` in interactive chat is push-to-talk with live transcription
in the input line (hold while speaking, release to stop); `--mic` and
`--mic-file FILE.wav` do a one-shot voice turn. For hands-free use
`--hands-free` or `/hands-free [on|off|wake WORD]`: the chat records until
silence (the energy VAD uses an adaptive 1.5×/250 RMS threshold and
suppresses a startup DC thump; when the native GigaAM VAD is installed it
also stops earlier from streaming probabilities — 2000 ms window, 400 ms
endpoint after 900 ms of silence — and refines the clip boundaries before
ASR; idle hands-free listening no longer prints "listening"/"no speech" on
every cycle), answers, waits for
speech playback to finish and listens again
(half-duplex: the microphone is closed while the reply is generated and
spoken). Opt-in `--barge-in` (`barge_in on`, `/set barge_in on`) keeps the
microphone open during playback when a wake word is configured: a phrase
starting with the wake word stops TTS and becomes the next request (as soon
as the streaming partial matches with streaming ASR, otherwise after the
phrase is transcribed); speech without the wake word is ignored. This is
opt-in without echo cancellation: barge-in needs a wake word, and the
speaker's own voice may trigger it falsely. Tool approval in this mode is
spoken too: say "yes", "no" or
"always" instead of pressing a key (an unclear answer counts as no). Say
`стоп`/`stop` to stop playback and the current turn without leaving the
mode: the chat keeps listening. Only `Ctrl+C` in the terminal or
`/hands-free off` turns hands-free off; spoken `выход`/`exit`/`goodbye`
explain this and do not end the session. "Enable hands-free mode" (and
Russian variants) confirms that the mode is on. `повтори`/`repeat` replays
the last answer without a new model request. Hands-free mode also understands
deterministic spoken
planner commands — `remind me in 5 minutes to drink tea`, `set a reminder
every day at 9 to drink water`, `show reminders` or `show reminder history`,
`cancel reminder number 3`, plus Russian equivalents and relative spellings
such as «напомни через 5 минут ...» — which update the reminder store and
speak a confirmation without a model call; requests without a time fall
through to ordinary chat. A configured `wake_word` (for example
`--wake-word кеплер`) must start each request, while an empty wake word
accepts any speech; Latin and Cyrillic spellings compare equal (`Kepler` =
`кеплер`, `Jarvis` = `джарвис`). When a streaming ASR model is available
the wake word is checked in streaming partials while recording: a turn
without it is dropped without a full transcription pass, and the final
streaming transcript is returned directly; without streaming ASR the
previous check after the full transcription is kept. A pause after the bare
wake word does not end the turn. `Ctrl+T` or `/speak last` speaks the last answer, and
`--speak-auto` speaks every reply (sentence by sentence as the reply streams,
so TTS starts before the answer is complete). `--asr-list`
shows recognisers and `--asr-auto-pull` allows downloading a missing model.
Vision is enabled with `--image`: `--mmproj` or `KEPLER_VISION_MMPROJ` wins
when set, otherwise chat looks for a compatible `mmproj*.gguf` next to the
model, in its immediate subdirectories and in the installed vision pipeline.
The projector width is checked against the text model embedding, and the
projector architecture against the model architecture (Qwen3.5-VL ↔ `qwen3vl`,
Gemma 4 ↔ `gemma4v`); on a mismatch chat names a matching model for `/model`
or asks for `--mmproj` instead of just saying "no mmproj". `agent` also has
`view_image` and `screenshot` tools.

Chat settings live in their own file, `~/.config/kepler/chat.conf` (system
layer: `/etc/kepler/chat.conf`). Change and save one value with
`/set temp 0.6`; open the panel with `/settings`, the `settings` button
in the bottom bar, or `kepler chat --settings` with no model loaded; the
full browser form with voice and model lives in `kepler planner --serve`
(link "Настройки"). Configure once — `hands_free on`, `wake_word кеплер`,
`speak on`/`speak_auto on` in `chat.conf` — then run plain `kepler chat` with
no flags; these keys never break `-p`, piped input, `--mic`, `--repl` or
`--json` (the voice loop only engages on an interactive TTY). With no
`chat.conf` yet and ASR/TTS installed, the first interactive launch enables
the voice assistant by itself. If the voice packages are missing, the first
interactive launch offers once to download them (`gigaam-v4-ctc` and
`silero-v5-6-ru`); without a saved config or `--lang`, the interface language
follows the locale (`ru*` → Russian, otherwise English). On
startup the chat checks GitHub for a newer release; when one is available,
a clickable `↑ vX.Y.Z` badge appears next to the version. Clicking it or
running `/update` updates the installed copy (with confirmation),
`/update check` only reports the version, and `update_check off` /
`KLLM_UPDATE_CHECK=0` disables the check. Installation replaces files
atomically, so updating works while `chat`/`serve` are running; restart them
to pick up the new version (until then a running process keeps the old
binary).
`Ctrl+P` opens a command palette with descriptions and `Shift+Tab` cycles the
modes. Mouse capture is on by default: the wheel and `PgUp`/`PgDn` scroll the
transcript, while dragging over it selects and copies text (to the clipboard
and via OSC 52; `/set mouse off` still disables capture). A right-hand session
sidebar shows the chat title, context usage and MCP servers; command output
expands on click, and `Ctrl+B` opens the `Subagents / Shell / Terminals`
panel: the `Shell` tab and bottom bar list only currently running commands,
while finished ones stay as cards in the transcript.

The context compacts itself: when `compact_pct` percent of the window is used
(90 by default), the chat folds older turns into a short digest, keeps the
latest messages verbatim and rebuilds the KV state once. The digest is
extractive, not a model summary, so it is deterministic and cannot make a
small model invent a fact. `/compact` compacts on demand, `/set compact off`
disables the automatic pass, and `/set compact_pct 95` moves the threshold.

In `agent` mode, external tools can be added over MCP (Model Context
Protocol). Servers live in `~/.config/kepler/mcp.conf`, one line per server:
`name command` (stdio) or `name http://host:port/path` (Streamable HTTP).
MCP stays off until the file exists; every call asks for confirmation like
`write_file` (unless `--allow-tools` or an `always` grant applies). There are
no MCP tools in `plan` mode. `/mcp` shows the state, `/mcp tools` lists the
tools, `/mcp reload` re-reads the config, and `/mcp on|off` toggles it for
the session.

Device placement for LLM/ASR/TTS is selected by `place` in `kepler.conf`, the
`KEPLER_PLACE` variable or `--place`: `auto`, `voice_gpu`, `voice_cpu`,
`llm_cpu` or `sequential`; chat can override it with `place` in `chat.conf`
or the `layout` settings row. One CUDA context is used per process; `serve`
keeps residents in a pool and evicts idle ones within RAM/VRAM budgets.

See [docs/kepler-cli.md](docs/kepler-cli.md).

### systemd user service

The optional [`contrib/kepler-serve.service`](contrib/kepler-serve.service)
runs the resident engine at login (`kepler serve start --foreground`,
`Type=notify`) and restarts it after a failure. The engine reports `READY=1`
to systemd once its port is open and `STOPPING=1` on shutdown. Select the
default model with `kepler use <model>` (or uncomment `ExecStartPost` in the
unit to preload it right after startup). Copy it into your user units
directory and adjust `--port`/`--ctx`/`--idle` in `ExecStart` if needed:

```sh
mkdir -p ~/.config/systemd/user
cp contrib/kepler-serve.service ~/.config/systemd/user/
${EDITOR:-vi} ~/.config/systemd/user/kepler-serve.service
systemctl --user daemon-reload
systemctl --user enable --now kepler-serve
```

The engine keeps the port open (11435 by default, so it does not clash with
Ollama), loads a model on demand, and unloads it after `--idle` seconds of
inactivity (`0` keeps it loaded). Manage it with `kepler serve status`,
`kepler serve start <model>`, `kepler unload` and `kepler use <model>`;
`systemctl --user stop kepler-serve` (or `kepler serve stop`) stops the whole
engine. Check its status and logs with
`systemctl --user status kepler-serve` and
`journalctl --user -u kepler-serve -f`. Replace an old unit that started
`serve -m ...` directly with this one: the port and model loading are now
owned by `kepler serve`.

To start the service after a reboot even when you are not logged in, enable
lingering once for your account:

```sh
loginctl enable-linger "$USER"
```

`serve` and the engine bind `127.0.0.1` by default. To expose them on the LAN,
set `host = 0.0.0.0` in `kepler.conf` or pass `--host 0.0.0.0`; only do that
on a trusted network and restrict the port with a firewall.

Local reminders have their own unit,
[`contrib/kepler-daemon.service`](contrib/kepler-daemon.service): it runs
`kepler daemon` (`Type=notify`, `WatchdogSec=120`, restarts after a failure)
and delivers due reminders and runs `kepler queue` tasks in the background
without an open terminal. Install it the same way:

```sh
cp contrib/kepler-daemon.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now kepler-daemon
```

The daemon reports `READY=1` once `daemon.lock` is held, sends `WATCHDOG=1`
including while sleeping between ticks, and `STOPPING=1` on exit; change the
poll interval in `ExecStart` (`--interval 10s`). `notify-send` delivers
notifications when a D-Bus session bus is available. Status and logs:
`systemctl --user status kepler-daemon`,
`journalctl --user -u kepler-daemon -f`.

## Bigger models than VRAM

When the model fits, the whole forward pass stays on the GPU. When it does
not, kepler-llm switches automatically between the largest layer suffix that
fits and a priority split: attention/GDN of every layer stays on the GPU, FFNs
are placed in the remaining VRAM, and any FFN that does not fit runs on the
CPU — no flags needed:

```sh
kepler run model.gguf

# or pin the split explicitly: keep the last N layers on the GPU
kepler run model.gguf --n-gpu-layers 20
```

The GPU still holds the LM head, so only the hidden state (plus the FFNs that
stayed on the host) crosses PCIe per token. On the 2 GB GT 740M a 2.2 GB f32
model runs with 20/24 layers on the GPU at 6.9 tok/s (Ollama: 5.5 tok/s on the
same machine).

## Features

- Hybrid Qwen3.5 forward: full attention + gated delta-net (GDN) layers.
- Gemma 4 text backbone (experimental, CPU): sliding/full attention with
  shared K/V, PLE, its native chat template and a tool-call DSL
  (`<|tool_call>`).
- Gemma 4 vision (experimental, CPU/GPU): a `gemma4v` tower (patch 48, 3×3
  average pooling, GELU projector) through a separate `mmproj`, with
  `<|image>`/`<image|>` markers; the encoder picks CPU or GPU from the patch
  grid (the card from 256 patch tokens, `KEPLER_VISION_GPU=1/0` forces it).
- Quantization: Q4_0, Q4_K, Q5_K, Q6_K, Q8_0 for matrices, F16/F32 for norms
  and other small tensors; GGUF tensor types are repacked into GPU-native
  layouts at load time.
- Whole model on GPU, CPU-only, or an automatic GPU+CPU layer split for
  models larger than VRAM (`--n-gpu-layers N` to pin it).
- Batched prefill, CUDA graphs per token, argmax LM head on device.
- KV cache in f16, Q8_0, Q6_0 (K+V) or Q4_0 (V); prefix snapshots for fast
  follow-up prompts. Q6_0 stores both K and V as 6-bit with one scale per 32
  values: ~14% fewer KV bytes than Q8_0, at a small prefill/decode cost and
  only on the GPU path (hd=256).
- Tokenizer, sampler, JSON grammar, embeddings.
- Native ONNX executor for TTS/ASR/vision on CPU and GPU (no onnxruntime, no
  Python): `kepler.json` manifests, model discovery, `tools/onnx_probe`,
  `tools/onnx_run`, and `make conform` against ONNX Runtime.
- Speech: native TTS on the same ONNX executor, no onnxruntime and no
  Python: Silero v5.6 (four CPU graphs, 48 kHz, 5 voices, stress/ё/homographs,
  RTF ~0.11 on an AVX CPU) and fallback VITS (`ru_vits`/MMS-TTS-RUS, RTF ~1.0 on a
  GT 740M). Spoken chat replies,
  `/v1/audio/speech` (wav/pcm, chunked), `tools/tts_native` (in the source
  tree). A new voice is added with a `kepler.json` manifest —
  [docs/model-manifest.md](docs/model-manifest.md).
- Recognition: native GigaAM-v4 CTC and RNN-T (encoder+decoder+joint, greedy
  transducer) with its own 64-mel frontend; the mel filterbank is embedded in
  the binary, so no Python/numpy side files are needed; on this card a 4.5 s
  phrase transcribes in about 1 s (CPU ~5 s), no onnxruntime. The tiny RNN-T
  decoder/joint graphs always run on CPU and use no VRAM. The
  `gigaam-v4-rnnt-stream` package provides true streaming RNN-T: stateful
  `frontend`/`step` caches and persistent decoder state process chunks of
  4×context mel frames (64 frames at 640 ms context); `AsrStream` publishes
  cumulative partials after each chunk and flushes the tail with the actual
  `feature_lengths` (steady CPU step ~0.5 s per 640 ms chunk, first chunk
  ~0.7 s while the weight cache is packed; 2.35 s phrase ~2.3–2.4 s). `Ctrl+G` in chat
  (streamed dictation), `--mic`/`--mic-file`, hands-free
  `--hands-free` (`/hands-free`, optional `--wake-word`, barge-in
  `--barge-in`),
  `/v1/audio/transcriptions` and `input_audio` in `/v1/chat/completions`,
  `tools/asr_native` (in the source tree). Native GigaAM-v4 VAD
  (`src/vad.c`, package `gigaam-vad`, `tools/vad_probe`) shares the 64-mel
  frontend (`src/gigaam_mel.c`), runs 10 s windows on a 40 ms grid and uses
  the hysteresis/20 s split/30 ms padding segmenter; on CPU 2.35 s of audio
  takes ~0.19 s and spans match onnx-asr. The streaming `VadStream` scores
  probabilities over a sliding 2000 ms window on an 80 ms hop and, after
  900 ms of energy silence, stops `--mic`/`--hands-free` capture when the
  400 ms tail stays below the negative threshold after speech (a pause after
  the bare wake word does not end the turn); this is earlier than the
  1600 ms `dict_silence` hang, while wake-gated turns fall back at 3000 ms.
  When capture starts with a large DC offset (an HDA/PipeWire thump),
  `audio_capture` mutes the first 260 ms, high-passes the input at 400 Hz
  and raises the gate until speech is confirmed; verify with
  `tools/vad_probe --stream` and `test_audio`.
- Vision: Qwen3.5-VL and (experimentally) Gemma 4 images via a
  separate `mmproj*.gguf` (our own encoders, no llama.cpp; preview).
  `chat --image photo.png --mmproj mmproj.gguf -p "what is this?"` (or
  `--image` with an installed vision model). `chat` picks a `mmproj` whose
  output width and architecture (`qwen3vl`/`gemma4v`) match the text model
  and suggests a matching model on a mismatch. The Qwen3.5-VL encoder
  chooses CPU or GPU from the patch grid (the card from 96 patch tokens;
  `KEPLER_VISION_GPU=1/0` forces the choice); patch embeddings replace
  `<|image_pad|>` with mrope row/column positions, and interleaved mrope
  (`rope_sections`) runs on both CPU and GPU, so a Qwen3.5 text model with
  images uses the selected backend. Large photos are downscaled to 131,072
  pixels, about 352×352 (override with `KEPLER_VISION_MAX_PIXELS`), and
  encoder attention runs in query blocks on GPU and CPU without a quadratic
  score buffer. The Gemma 4 encoder can use the GPU too
  (auto from 256 patch tokens, same `KEPLER_VISION_GPU`), while its text
  model still runs on the CPU path for images (`KLLM_CPU=1` is set only for
  a Gemma 4 mmproj); its embeddings sit between `<|image>` and `<image|>`
  without a pad token.
  In `agent` mode `view_image`, `screenshot` (including `target=active`) and
  native desktop tools (`open`, `volume`, `player`, `brightness`, `notify`,
  `find_files`, `search_text`, `fetch_url`, `web_search`, `read_page`, `memory_save`, `memory_recall`, `memory_extract`, `schedule_add`, `schedule_list`, `schedule_cancel`, `queue_list`, `queue_add`, `queue_cancel`, `write_doc`, `write_report`, `system_info`, `list_processes`, `kill_process`,
  `list_windows`, `window`, `active_window`, clipboard, typing, keys, mouse)
  are available under the permission policy.
- Interactive chat with `chat`/`agent`/`plan` modes, local tools, MCP
  servers, automatic context compaction, session journal/`/resume`, remote
  llama.cpp engine support, a separate settings file, voice, mouse support
  and a desktop launcher.
- HTTP endpoints: `/api/generate`, `/api/chat`, `/v1/chat/completions`
  (stream, `tools`, images and `input_audio`), `/api/embed`,
  `/api/embeddings`, `/v1/embeddings`, `/v1/audio/transcriptions`,
  `/v1/audio/speech` (wav/pcm, chunked), `/v1/models`, `/api/tags`,
  `/api/ps`, `/api/version` (Ollama/OpenAI style), llama.cpp-compatible
  `/props`, `/tokenize`, `/completion` and path-based
  `/api/kepler/snapshot/save|load` for session KV snapshots; the
  `kepler serve` engine answers `/props` immediately from state/config and
  routes the other requests to the active model, and `kepler chat` attaches
  to the running engine automatically.
- No CUDA toolkit, no nvcc: PTX is generated by Python scripts and
  JIT-compiled by the installed driver; ONNX graphs run through the same
  executor on its own kernels.

## Status

**A working engine for old GPUs and a local assistant built on it, under
active development.** Not a release candidate, but not a demo either: it runs
real models on a 12-year-old laptop, with a voice and agent assistant built
around the engine.

What works today:

- Qwen3.5-0.8B/2B/4B in GGUF (Q4/Q5/Q6/Q8) on GPU, CPU, or hybrid when
  weights do not fit in VRAM; experimental Gemma 4 E2B (text, chat, tool
  calls and images via `mmproj`, including the GPU vision encoder) with the
  text path on CPU;
- `kepler serve` as the single owner of models and an OpenAI/Ollama-compatible
  endpoint for scripts and apps (control API, HTTP replica pool, KV snapshots);
- `kepler chat` with a responsive TUI, background loading, queue, tabs and a
  background session runtime, chat/agent/plan modes, model picker, history,
  settings, MCP tools, automatic context compaction, session journal/`/resume`
  and a remote llama.cpp engine; saved sessions, reminders, the task queue and
  the planner are also available from the CLI (`kepler sessions
  list|export|delete`, `kepler schedule ...`, `kepler planner ...`, `kepler
  queue ...`, `kepler daemon`, `--json`), and one-shot prompts can return a
  single JSON document (`kepler chat -p ... --format json --file ...`);
- native TTS/ASR (spoken replies, streamed `Ctrl+G` dictation, hands-free with
  a wake word and opt-in barge-in), a Qwen3.5-VL / Gemma 4 vision preview via
  `--image`, and agent tools for files, the web, documents, memory and the
  Linux desktop;
- quality gates: `make test` compares logits with llama.cpp, with separate
  tests for quants, offload, long context and HTTP; `make test-fast` runs the
  model-free suite.

Where it is still rough:

- one GPU family (Kepler, sm_30) and a narrow model set are tested in depth;
  other cards and drivers may surprise you;
- the API, `chat.conf` format and flags may still change;
- voice and vision are previews: verified on Silero v5.6, `ru_vits`/MMS, GigaAM-v4,
  Qwen3.5-VL and Gemma 4, but there is no image or music generation yet, and
  vision has seen less testing than text; Gemma 4 text and audio are
  CPU-only for now (audio is library-only), although its vision tower
  already runs on the GPU; barge-in is opt-in, has no echo cancellation, and
  has not been tested on every speaker/microphone;
- there are no production guarantees: backups, output checks and your own
  tests remain your responsibility.

The project is moving, not frozen: CI builds it, runs the CPU tests and
`make memcheck`; recent work added a native ONNX runtime, TTS/ASR and VAD,
vision preview, the full-screen chat, an engine with model control and a
replica pool, tabs and a background session runtime, hands-free voice mode, a
scheduler daemon with a task queue and web planner, agent tools, memory and
native documents. See [docs/history.md](docs/history.md) for the changelog and
reproducible numbers.

Validated against llama.cpp tensor dumps on the same GGUF and prompt:

| model | CPU logits cosine | GPU logits cosine | greedy continuation |
|---|---:|---:|---|
| Qwen3.5-0.8B Q4_K_M | 0.99944 (int16: 0.99972) | 0.99970 | ` Paris.` |
| Qwen3.5-2B Q4_0 | 0.99867 | 0.99962 | ` Paris. The capital…` |

`test_matrix` 40/40, `test_fmt` all tensors OK. See
[docs/history.md](docs/history.md) and [docs/open-issues.md](docs/open-issues.md).

## Hardware compatibility

The reference target is a GT 740M (GK107, `sm_30`, driver 470). The engine is
not tied to that chip: the build probes the local GPU through `libcuda` and
targets its compute capability, without changing the C code. `KLLM_SM`
overrides the probe. Use `35` for Tesla K80, `50` for GTX 750 Ti, `52` for
GTX 960, `61` for GTX 1060 / 1080 Ti / P102-100 / P106, and `75`/`86` for
newer cards (with a matching newer driver). Only `sm_30` is validated on real
hardware here; reports from other cards are very welcome.

On a multi-GPU host `kepler doctor` lists every CUDA device and marks the one
`KLLM_DEVICE` selects. By default one process drives one card (`--device N` or
`KLLM_DEVICE=N`). To use several cards as replicas of one model,
`kepler serve start --workers N --devices 0,1` spawns N `serve` backends
(round-robin pin via `KLLM_DEVICE`) and routes each request to the least busy
worker; `kepler serve status` reports `workers`/`worker_pids`/`worker_ports`
and `serve stop` gracefully stops all replicas. For one model across several
cards there is **layer split / pipeline**: `KLLM_DEVICES=0,1` partitions layers over
the listed devices (one CUDA context per slot), `KLLM_SPLIT=8,16` sets layer
boundaries explicitly, and without `KLLM_SPLIT` the plan is sized in
proportion to each card's free VRAM (works for mixed card sets). There is no
tensor parallelism: on Pascal/P102 without NVLink it is not planned. Repeating
an index (`KLLM_DEVICES=0,0`) creates virtual slots on one card for testing
the split path.

## Environment variables

| variable | meaning |
|---|---|
| `KLLM_CFG="Q6_K=2:4,Q4_K=4:4"` | per-format launch config (R:W) |
| `KLLM_CFG_SHAPE=off` | ignore the per-shape launch table |
| `KLLM_LAUNCH_PLAN=on\|off` | use the Kepler (sm_30) launch table on another card / disable the built-in table |
| `KLLM_AUTOTUNE=off` | do not load the autotuned launch-config cache |
| `KLLM_AUTOTUNE_FILE=FILE` | explicit autotune cache file instead of `~/.cache/kepler/autotune-<gpu>-<driver>-<sm>.json` |
| `KLLM_UNROLL=2` | k-unroll depth for generated PTX |
| `KLLM_QMOD=lu` | weight load cache modifier (`.lu`/`cg`/`cs`) |
| `KLLM_NOGRAPH=1` | disable the CUDA graph |
| `KLLM_PROF=1` / `2` | token time / per-stage profile |
| `KLLM_SM=30` | override the probed PTX target (`35`/`50`/`52`/`61`/`75`/`86`) |
| `KLLM_DEVICE=N` | CUDA device index to use (default 0) |
| `KLLM_DEVICES=0,1` | layer split over the device list: one slot (own CUDA context) per device; repeat an index (`0,0`) for virtual slots used in tests; boundaries auto-sized by VRAM |
| `KLLM_SPLIT=8,16` | explicit layer boundaries for `KLLM_DEVICES` (n-1 cuts for n slots, e.g. `12` for `0,0`) |
| `KLLM_NOPIPE=1` | disable layer-split pipelined prefill (keep the sequential stage handoff) |
| `KLLM_SPEC=ngram` | greedy speculative decoding with n-gram drafts (`1` is an alias): `rt_greedy`/`rt_feed` verify a draft in one batch (optional `KLLM_SPEC_CTX=N`, default 4; `KLLM_SPEC_K=N`, default 8; tokens are bit-identical to non-speculative decoding) |
| `KLLM_SM_PACK=N` | force `kernels/sm_<N>` instead of the card's own SM |
| `KLLM_KERNELS=DIR` | explicit kernel directory (disables SM pack selection) |
| `KLLM_CPU=1` | CPU only (planner-aware; outranks every other plan) |
| `KLLM_GPU_LAYERS=N` | layers kept on the GPU (`0` = CPU only) |
| `KLLM_STREAM=N` | host-RAM streaming: N layers resident in VRAM, the rest copied layer by layer from the model's existing host weight copies into two VRAM slots (all layers still run on the GPU); outranks `KLLM_GPU_LAYERS` |
| `KLLM_NO_STREAM=1` | disable the automatic streaming plan when the model does not fit VRAM (falls back to the CPU/GPU split); an explicit `KLLM_STREAM=N` still runs |
| `KLLM_HOST_RESERVE_MB=N` | host RAM kept free by the streaming planner (default 128) |
| `KLLM_HOST_BUDGET_MB=N` | override the `MemAvailable` reading used by the streaming planner |
| `KLLM_PREFILL_B=N` | CPU prefill chunk size (1..16) |
| `KLLM_GBATCH_B=N` | GPU prefill batch width, default 64 (1..64) |
| `KLLM_GBATCH=1/0` | force GPU batched prefill on/off |
| `KLLM_CPU_ACCURATE=1` | use the exact int16 CPU GEMV path |
| `KLLM_CPU_NO_SIMD=1` | force the scalar CPU dot path (no SSE4.1/SSSE3) |
| `KLLM_HEADER_TIMEOUT=N` | total seconds allowed to read HTTP headers (default 30) |
| `KLLM_BODY_TIMEOUT=N` | total seconds allowed to read an HTTP body (default 120) |
| `KLLM_QUEUE_MAX=N` | `serve` request queue size (8, max 32; excess requests get 503 immediately) |
| `KLLM_QUEUE_TIMEOUT=N` | seconds a `serve` request may wait in the queue (60; 0 disables the timeout) |
| `KLLM_PREWARM=asr,tts,vision` | `serve` preloads the listed optional engines after being idle (off by default; `all` selects all three) |
| `KLLM_PREWARM_IDLE_MS=N` | milliseconds of quiet before idle prewarm starts (default 5000) |
| `KLLM_HEAD_Q4=1` | Q4_0 copy of the tied LM head (opt-in, −137 MB VRAM) |
| `KLLM_DIET_Q4=ffn_down,...` | Q4_0 for the listed tensors on the GPU only (off by default) |
| `KLLM_CHAT_PREFIX=0` | disable the shared system+tools cache between chat sessions |
| `KLLM_CHAT_PREFIX_DIR=DIR` | prefix cache directory (default `~/.cache/kepler/prefix`) |
| `KLLM_CHAT_SNAP=0` | do not write the KV snapshot next to the journal (`/resume`) |
| `KLLM_CHAT_SNAP_EVERY=N` | turns between snapshots (default 4) |
| `KLLM_CHAT_ENGINE=0` | do not attach `chat` to a running `kepler serve` engine; run in-process |
| `KLLM_MODEL=PATH` | default model for `chat`/`serve` |
| `KEPLER_CONFIG=FILE` | alternate `kepler.conf` path |
| `KEPLER_PLACE=auto\|voice_gpu\|voice_cpu\|llm_cpu\|sequential` | LLM/ASR/TTS device placement |
| `KEPLER_RAM_BUDGET_MB=N`, `KEPLER_VRAM_BUDGET_MB=N` | `serve` resident-pool budgets |
| `KEPLER_ENGINE_WORKERS=N`, `KEPLER_ENGINE_DEVICES=0,1` | engine replica count (1..8) and CUDA device list for round-robin pinning (default one unpinned worker; `--devices` without `--workers` sets workers to the number of entries) |
| `KLLM_CHAT_CONFIG=FILE`, `KLLM_CHAT_LOG_DIR=DIR` | chat config path and session journal directory |
| `KEPLER_TABS_DIR=DIR` | where `tabs.state` lives (default: beside the session journals) |
| `KEPLER_CHAT_BIN=PATH` | `chat` executable for background queue tasks and the session worker (default: sibling `chat`) |
| `KLLM_UPDATE_CHECK=0` | do not check GitHub for new releases on chat start |
| `KEPLER_UPDATE_URL=URL` | alternate release feed URL for the update check |
| `KLLM_MCP_CONFIG=FILE` | `mcp.conf` path |
| `KLLM_ENGINE_PORTS=8080,18081` | ports scanned for remote llama.cpp engines |
| `KEPLER_CLOUD_URL=URL` | base URL of an OpenAI-compatible cloud gateway (default OFM `http://127.0.0.1:18900/v1`) |
| `KEPLER_CLOUD_KEY=KEY` | cloud gateway key (defaults to OFM `forwardKey`) |
| `KEPLER_PDF_FONT=FILE` | TrueType font path for `write_doc`/`write_report` PDF output (defaults to DejaVu Sans and other system fonts) |
| `KEPLER_PDFTOPPM=FILE` | `pdftoppm` path for rendering scanned PDFs in `read_file` (default from PATH) |
| `KEPLER_PDF_RENDER=0` | disable scanned PDF rendering in `read_file` |
| `KEPLER_OCR_HELPER=FILE` | OCR helper path (`tesseract`) for scanned PDFs in `read_file` (default from PATH) |
| `KEPLER_OCR_LANG=LANG` | OCR language(s) for scans, e.g. `rus+eng` (default: tesseract default) |
| `KEPLER_PDF_OCR=0` | disable OCR for scanned PDFs in `read_file` (pages remain images for vision) |
| `KEPLER_CDP_URL=URL` | loopback CDP endpoint for `read_page` (default `http://127.0.0.1:9222`) |
| `KEPLER_WEB_SEARCH_URL=URL` | `web_search` URL template with `{query}` (default DuckDuckGo Lite HTML; SearXNG JSON with `format=json` works too) |
| `KEPLER_WEB_CACHE=0` | disable the `$XDG_CACHE_HOME/kepler/web` page cache and offline `fetch_url`/`web_search` mode |
| `KEPLER_MEMORY_DIR=DIR` | built-in memory directory (default `$XDG_DATA_HOME/kepler/memory` or `~/.local/share/kepler/memory`) |
| `KEPLER_MEMORY_EMBED=0` | disable hybrid semantic memory recall (default `auto`) |
| `KEPLER_EMBED_URL=URL` | full OpenAI-compatible `/v1/embeddings` URL (otherwise the local engine from `KEPLER_ENGINE_PORT`/`engine.json`) |
| `KEPLER_EMBED_MODEL=NAME`, `KEPLER_EMBED_API_KEY=KEY` | embedding model and bearer token (never passed in argv) |
| `KEPLER_EMBED_PREFIXES=auto\|1\|0`, `KEPLER_EMBED_MIN_SIM=0.75` | `query: `/`passage: ` prefixes (auto for e5) and semantic cosine threshold |
| `KEPLER_TTS_ONNX=PATH`, `KEPLER_TTS_GPU=1/0` | TTS model path and backend |
| `KEPLER_SCHEDULE_SPEAK=1` | speak fired reminders in `schedule run`/`daemon` |
| `KEPLER_ASR_ONNX=PATH`, `KEPLER_ASR_NATIVE=0` | ASR model path; force the `kepler-asr` bridge |
| `KEPLER_ASR_GPU=1/0`, `KEPLER_VISION_GPU=1/0` | ASR and vision backend (CPU/GPU) |
| `KEPLER_VISION_MMPROJ=PATH` | default vision projector |
| `KEPLER_VISION_MAX_PIXELS=N` | pixel cap for Qwen3.5-VL photos before encoding (default 131072) |
| `AUDIO_OUT_CMD=CMD` | PCM playback command (tests or a custom player) |

The full list of variables, `kepler.conf`/`chat.conf` keys and model paths is
in [docs/kepler-cli.md](docs/kepler-cli.md).

## Python

`python/kepler` is a ctypes wrapper over the same `libkepler.so` (no
extension module, no build step):

```python
import sys; sys.path.insert(0, "python")
from kepler import Model, device_info

print(device_info())                # card 0: name, SM, VRAM
with Model("model.gguf", n_ctx=4096) as m:
    with m.session(n_ctx=2048) as s:
        print(s.generate("The capital of France is", max_tokens=16))
```

Set `KEPLER_LIB` to an installed `libkepler.so`; in a build tree it is found
automatically. After `make install`, add `$(PREFIX)/lib/kepler-llm/python` to
`PYTHONPATH` (and `$(PREFIX)/lib/kepler-llm/lib` to `LD_LIBRARY_PATH` if the
prefix is not a system one). `make python-test` runs the CPU-only checks.

## C++

`include/kepler.hpp` is a header-only C++17 wrapper over the same C API. The
handles are move-only and errors throw `kepler::Error` carrying the
`kl_status` code:

```cpp
#include <kepler.hpp>

kepler::Model model("model.gguf");
kepler::Session s(model);
auto ids = s.encode("The capital of France is");
std::string out = s.generate(ids, kepler::sample_params(0.0f), 16);

s.set_timeout(5000);        // 0 disables the deadline
s.cancel();                 // from another thread or the token callback
std::string be = s.backend(); // "cpu" | "cuda" | "hybrid"
kl_caps caps = kepler::device_caps(0);
```

`make test` runs `tests/test_kepler_cpp` (no GPU or model required), and
`make install` ships the header next to `kepler.h`. `make memcheck` runs the
fast CPU tests under valgrind (used in CI; install valgrind to run it locally).

## Documentation

| file | contents |
|---|---|
| [docs/kepler-cli.md](docs/kepler-cli.md) | CLI, config, voice, vision, API |
| [docs/beginner.ru.md](docs/beginner.ru.md) | step-by-step beginner guide (Russian) |
| [docs/libkepler.md](docs/libkepler.md) | C/C++/Python library API |
| [docs/architecture.md](docs/architecture.md) | decode step, memory, graph, profile |
| [docs/model-manifest.md](docs/model-manifest.md) | `kepler.json`: pipeline and edges as data |
| [docs/formats.md](docs/formats.md) | quant formats, internal layouts, byte budget |
| [docs/target-model.md](docs/target-model.md) | what the engine reads from GGUF |
| [docs/acceptance.md](docs/acceptance.md) | correctness gates before any tok/s claim |
| [docs/ptx-kepler.md](docs/ptx-kepler.md) | sm_30 / PTX / driver 470 pitfalls |
| [docs/open-issues.md](docs/open-issues.md) | known defects and roadmap |

## Contributors

Fixes, tests, benchmarks and hardware reports come from the community; the
list is in [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Contributing

Contributions are welcome — especially support for other legacy GPUs, new
quantization formats and old-driver workarounds. Please read
[CONTRIBUTING.md](CONTRIBUTING.md) first: correctness gates come before
performance numbers.

## License

MIT — see [LICENSE](LICENSE). Same spirit as llama.cpp: use it,
embed it, fork it, ship it, and send improvements back.
