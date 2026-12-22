# KeplerAI (kepler-llm) v0.4.1 — Silero TTS and faster CPU speech

**2026-12-22**

v0.4.1 follows the v0.4.0 voice release with a native Russian Silero TTS
engine as the default voice, voice-capture fixes and a large speed-up of
CPU speech synthesis. The project remains a 0.x preview.

## Voice: Silero TTS v5.6

- Native Silero v5.6 Russian engine (`src/tts_silero.c`,
  `src/tts_silero_text.c`): four CPU ONNX graphs (duration, pitch, acoustic,
  vocoder), 48 kHz output, five voices (`aidar`, `baya`, `kseniya`,
  `eugene`, `xenia`; default `KEPLER_TTS_SPEAKER` or voice 4), stress/ё/
  homograph frontend and a bundled ngram dictionary.
- `kepler voice pull silero-v5-6-ru` installs the pinned package with size
  and SHA-256 checks (resumable downloads, local/remote mirror support).
  `ru_vits` and `mms_rus` remain available as fallbacks.
- The ONNX executor gained `Gemm`, `Col2Im`, `AveragePool`,
  `ScatterElements`, `NonZero`/`Range`/`CumSum`/`GatherND` support and f64
  kernels needed by Silero and GigaAM.
- Voice capture: more robust microphone handling, transliterated wake-word
  matching (`Кеплер`/`Kepler`), safe early endpointing and saved hands-free
  mode kept under `kepler chat --repl`.

## CPU speech performance

- Packed panel GEMM for f32 and f64 MatMul, mixed-radix 2/3/5 FFT instead
  of dense f64 iSTFT matrices, tiled/AVX Conv1d, Col2Im, transpose,
  elementwise and unary kernels, host activation-buffer pool, and fused
  GELU, RMSNorm, iSTFT/DFT and residual scale-transpose-add passes.
- On the i3-3217U (2 cores, AVX): the 3.46 s test phrase synthesizes in
  ~0.36–0.38 s (**RTF ~0.11**); a 10.99 s phrase in ~1.15–1.20 s.
- Compared with the first Silero integration measurements (RTF ~2.45),
  synthesis is ~22–23× faster, the vocoder ~25× and the acoustic model
  ~18×. The waveform is bitwise identical to the reference.
- GigaAM ASR round-trips the synthesized speech correctly (RTF ~1.0 on
  the same CPU).

## Planner and settings

- Browser planner settings page, voice presets and a one-command chat
  launch; schedule and planner UI improvements from the v0.4.0 line.

## Verification

- `make test-fast`: **70/70** model-free checks passed.
- Strict `-Werror -fsyntax-only` compiles and `git diff --check` are clean.
- `make release-tarball` builds `kepler-llm-linux-x86_64.tar.gz` (22 MB);
  its `VERSION` and pkg-config metadata report `0.4.1`.
- Synthesized waveforms were compared bitwise with the reference WAV.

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
`SHA256SUMS`; its `VERSION` file and chat status line report `0.4.1`.

## Known limits

- Silero TTS runs on the CPU in this release; GPU offload for Silero is
  not implemented. VITS can use the GPU. AVX2 code is built but has not
  been validated on an AVX2-only host.
- Audio input is WAV 16 kHz PCM16; echo-gate/AEC, full duplex and a local
  wake-word detector before ASR remain future work.
- Voice and vision remain previews; model packages are not bundled in the
  archive and are installed separately with `kepler voice pull`.
