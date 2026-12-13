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

Environment:
    KEPLER_ASR_MODEL   model name (default gigaam-v4-e2e-ctc: Russian + English,
                       punctuation and casing included, ~2x faster than the
                       RNNT tier; set gigaam-v4-e2e-rnnt for the quality tier)
    KEPLER_ASR_QUANT   export variant: int8 (default), fp16 or empty for fp32
"""
import os
import sys


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        sys.stderr.write("usage: asr_gigaam.py FILE.wav\n")
        return 2
    path = sys.argv[1]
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

    model = os.environ.get("KEPLER_ASR_MODEL") or "gigaam-v4-e2e-ctc"
    quant = os.environ.get("KEPLER_ASR_QUANT", "int8") or None
    try:
        asr = onnx_asr.load_model(model, quantization=quant)
        text = asr.recognize(path)
    except Exception as e:
        sys.stderr.write("asr_gigaam: %s\n" % e)
        return 4

    sys.stdout.write(str(text).strip() + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
