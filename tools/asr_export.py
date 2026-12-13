#!/usr/bin/env python3
"""asr_export.py — export the GigaAM-v4 mel filterbank for the native ASR.

The native recogniser (src/asr.c) does not depend on onnx-asr or numpy at
runtime, but it needs GigaAM's exact 64-mel filterbank. This one-off helper
writes it as a raw little-endian float32 matrix [161][64] (FFT bin major),
taken from onnx-asr's shipped `fbanks.npz`.

    python3 tools/asr_export.py [OUTDIR]
    default OUTDIR: ~/.local/share/kepler/asr
"""
import os
import sys


def main() -> int:
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/.local/share/kepler/asr")
    try:
        import numpy as np
        from importlib.resources import files
    except Exception as e:  # pragma: no cover
        sys.stderr.write("asr_export: %s (install numpy / onnx-asr)\n" % e)
        return 3
    p = files("onnx_asr.preprocessors").joinpath("data").joinpath("fbanks.npz")
    with np.load(str(p)) as data:
        mel = np.ascontiguousarray(data["gigaam_v4"].astype(np.float32))
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "gigaam_v4_mel.f32")
    mel.tofile(path)
    print("wrote %s  shape=%s  %d bytes" % (path, mel.shape, mel.nbytes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
