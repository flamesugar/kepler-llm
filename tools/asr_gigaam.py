#!/usr/bin/env python3
"""asr_gigaam.py — offline Russian/English speech recognition for kepler-llm.

This is the bridge behind `chat --mic` and `KEPLER_ASR_CMD`: it takes a mono
16-bit WAV and prints the transcript on stdout. It is deliberately small and
model-agnostic through onnx-asr, which runs the same ONNX graphs the native
encoder (src/asr.c, P1.4) will eventually consume.

Dependencies (CPU only, no torch):
    python3 -m pip install --target <prefix> onnx-asr onnxruntime huggingface_hub

Then either put <prefix> on PYTHONPATH or use the `kepler-asr` wrapper, which
sets it. Models are cached in ~/.cache/huggingface by onnx-asr.

Model management is explicit:
    kepler-asr --list          known models, cached or not
    kepler-asr --pull NAME     download NAME now
    kepler-asr FILE.wav        transcribe (downloads only if allowed)

Environment:
    KEPLER_ASR_MODEL     model name (default gigaam-v4-e2e-ctc: Russian +
                         English, punctuation and casing included, ~2x faster
                         than the RNNT tier; gigaam-v4-e2e-rnnt is the quality
                         tier)
    KEPLER_ASR_QUANT     export variant: int8 (default), fp16 or empty for fp32
    KEPLER_ASR_AUTO_PULL 1 allows a missing model to be downloaded on first
                         use; otherwise only an explicit `--pull` downloads it
"""
import os
import sys

DEFAULT_MODEL = "gigaam-v4-e2e-ctc"


def _quant() -> str | None:
    return os.environ.get("KEPLER_ASR_QUANT", "int8") or None


def _auto_pull() -> bool:
    v = os.environ.get("KEPLER_ASR_AUTO_PULL", "0").strip().lower()
    return v in ("1", "on", "yes", "true")


def _models():
    from onnx_asr.model_specs import _ASR_MODELS

    return _ASR_MODELS


def _cached_repos() -> dict[str, int]:
    """repo_id -> bytes on disk for fully materialised snapshots."""
    try:
        from huggingface_hub import scan_cache_dir

        return {r.repo_id: r.size_on_disk for r in scan_cache_dir().repos}
    except Exception:
        return {}


def _repo_of(name: str) -> str | None:
    try:
        spec = _models().get(name)
    except Exception:
        spec = None
    if spec is not None and spec.repo_id:
        return spec.repo_id
    # An unregistered name may still be a plain Hugging Face repository ID.
    return name if "/" in name else None


def cmd_list() -> int:
    try:
        models = _models()
    except Exception as e:
        sys.stderr.write("asr_gigaam: %s\n" % e)
        return 3
    cache = _cached_repos()
    print("voice models (mark * = downloaded):")
    for name in sorted(models):
        repo = models[name].repo_id or ""
        size = cache.get(repo)
        mark = "*" if size is not None else " "
        tail = "  %5.0f MB" % (size / 1e6) if size else ""
        print(" %s %-36s %s%s" % (mark, name, repo, tail))
    print("\npull: kepler-asr --pull NAME | select: chat --asr-model NAME")
    return 0


def cmd_pull(name: str) -> int:
    if not name:
        sys.stderr.write("asr_gigaam: --pull needs a model name\n")
        return 2
    try:
        import onnx_asr
    except Exception as e:
        sys.stderr.write("asr_gigaam: %s\n" % e)
        return 3
    try:
        onnx_asr.load_model(name, quantization=_quant())
    except Exception as e:
        sys.stderr.write("asr_gigaam: %s\n" % e)
        return 4
    cache = _cached_repos()
    size = cache.get(_repo_of(name) or "")
    print("downloaded %s%s" % (name, " (%.0f MB)" % (size / 1e6) if size else ""))
    return 0


def cmd_cached(name: str) -> int:
    repo = _repo_of(name)
    if repo is None:
        print("unknown")
        return 2
    state = "yes" if repo in _cached_repos() else "no"
    print(state)
    return 0 if state == "yes" else 1


def transcribe(path: str) -> int:
    if not os.path.isfile(path):
        sys.stderr.write("asr_gigaam: no such file: %s\n" % path)
        return 2

    try:
        import onnx_asr
    except Exception as e:  # missing onnxruntime / onnx-asr / hub
        sys.stderr.write(
            "asr_gigaam: %s\n"
            "install: python3 -m pip install --target <prefix> onnx-asr "
            "onnxruntime huggingface_hub\n" % e
        )
        return 3

    model = os.environ.get("KEPLER_ASR_MODEL") or DEFAULT_MODEL
    if not _auto_pull():
        repo = _repo_of(model)
        if repo and repo not in _cached_repos():
            sys.stderr.write(
                "asr_gigaam: model %s is not downloaded.\n"
                "  run: kepler-asr --pull %s\n"
                "  or set asr_auto_pull on (chat.conf) / KEPLER_ASR_AUTO_PULL=1\n"
                % (model, model)
            )
            return 5

    quant = _quant()
    try:
        asr = onnx_asr.load_model(model, quantization=quant)
        text = asr.recognize(path)
    except Exception as e:
        sys.stderr.write("asr_gigaam: %s\n" % e)
        return 4

    sys.stdout.write(str(text).strip() + "\n")
    return 0


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        sys.stderr.write(
            "usage: asr_gigaam.py FILE.wav\n"
            "       asr_gigaam.py --list | --pull NAME | --cached NAME\n"
        )
        return 2
    cmd = args[0]
    if cmd in ("-l", "--list", "--models"):
        return cmd_list()
    if cmd == "--pull":
        return cmd_pull(args[1] if len(args) > 1 else "")
    if cmd == "--cached":
        return cmd_cached(args[1] if len(args) > 1 else DEFAULT_MODEL)
    if len(args) != 1:
        sys.stderr.write("asr_gigaam: expected one WAV path\n")
        return 2
    return transcribe(cmd)


if __name__ == "__main__":
    sys.exit(main())
