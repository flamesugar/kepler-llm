# Contributing to kepler-llm

Thanks for helping old GPUs stay useful. This project is deliberately small:
plain C99, a GGUF loader, hand-written/generated PTX and a few command-line
tools. Correctness comes before speed.

## Good first contributions

- Support for another legacy GPU / PTX target (`KLLM_SM=...`).
- New GGUF quantization formats and faster GEMV layouts.
- Driver workarounds for old NVIDIA stacks (Kepler, Maxwell, Pascal).
- Reproducible benchmarks on other cards.
- Documentation fixes and translations.
- Smaller, clearer C code and better error messages.

Please open an issue before a large change so the design is agreed first.

## Build and test

```sh
make -j"$(nproc)"      # generate PTX + build all binaries
make lint              # JIT-assemble every PTX kernel
make test-fast         # model-free unit tests; GPU only when present
make test              # full correctness tests (needs a compatible GGUF)
make dist              # self-contained tarball
```

`make` does not track header dependencies. After changing a header, do:

```sh
rm -f src/*.o && make -s
```

Tests that load a model accept a path as the first argument, or use
`KLLM_MODEL` / `~/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf` as the development
default.

## Correctness gates

A performance patch is not accepted if it changes numerics beyond the
documented tolerance. Before sending a PR, run the relevant gates:

```sh
./tests/test_matrix <model.gguf>
./tests/test_fmt <model.gguf>
./tests/test_logits <model.gguf> <reference-logits.txt>
./tools/sweep.sh
```

`test_logits` compares against llama.cpp on the same GGUF and prompt. A cosine
similarity of about `0.999+` and the same top token is the expected result.
See [docs/acceptance.md](docs/acceptance.md) for the full list.

If you change quantization layouts or a kernel, add or update a test that
would have caught the bug. A GPU-vs-our-CPU test alone is not enough: it can
pass while both paths are wrong. Compare against an independent reference
(`ggml` dequantization, llama.cpp tensor dumps, or a scalar implementation).

## Code layout

| path | purpose |
|---|---|
| `src/gguf.c` | GGUF parser |
| `src/model.c` | model/tensor loading and metadata |
| `src/qfmt.c` | quantization repack + row decoders |
| `src/qfmt_gemv.c` | CPU GEMV kernels, batched prefill, worker pool |
| `src/forward_cpu.c` | scalar reference forward pass |
| `src/forward_gpu.c` | GPU graph |
| `src/gpu*.c` | CUDA driver calls, kernels, memory |
| `src/runtime.c` | token loop, KV cache, snapshots |
| `src/tokenizer.c`, `src/sampler.c` | text and sampling |
| `tools/` | `kepler`, `chat`, `serve`, `engine`, benchmarks |
| `tools/serve_http.c` | HTTP/JSON transport shared by the `serve` endpoints |
| `kernels/` | PTX sources/generated kernels |
| `tests/` | correctness gates |

Keep the CPU path a readable reference. GPU code may be specialized, but the
two paths must agree within the documented tolerance.

## Style

- C99, no C++ in the engine, no external runtime dependencies.
- Prefer small functions and explicit error returns over hidden global state.
- Match the surrounding naming and formatting.
- Do not add hard-coded paths from your machine. Use `KLLM_MODEL`,
  `$HOME`, config keys, or command-line arguments.
- Document non-obvious numeric choices (rounding, scale, layout) in a comment.
- Public behaviour changes belong in `docs/` and the README.

## Contributors

Names are kept in [CONTRIBUTORS.md](CONTRIBUTORS.md). Add yourself there in
the same pull request as your first contribution.

## Commits and PRs

- One logical change per commit. Explain the symptom, the root cause and how
  it was verified. Include the exact commands and numbers when possible.
- Do not mix formatting-only churn with behaviour changes.
- Keep model files, generated binaries and `*.ptx` build outputs out of git.
- By contributing you agree that your work is released under the MIT license
  (see [LICENSE](LICENSE)).

## Reporting bugs

Include:

- GPU model, driver version, distribution and kernel.
- CPU model and RAM.
- Exact model file name and quantization.
- The command line, expected result and actual result.
- Output of `kepler doctor`, `make lint` and, when relevant,
  `KLLM_PROF=2`.
- Whether CPU-only (`KLLM_CPU=1`) reproduces it.

Please do not attach model weights. A short prompt plus the token IDs is
usually enough to reproduce a forward-pass bug.
