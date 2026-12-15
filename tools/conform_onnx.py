#!/usr/bin/env python3
"""conform_onnx.py — compare the native ONNX executor with ONNX Runtime.

test_onnx_exec compares our CPU and GPU backends with each other; both could
be wrong in the same way. This is the external reference: onnx_dump.py runs
the graph under onnxruntime and records every node output, then onnx_run
executes the same graph with our interpreter and compares tensor by tensor.

    conform_onnx.py [MODEL ...] [--ids 1,2,3,4] [--frames N] [--tol 1e-3]

MODEL can be any graph the executor supports: a TTS checkpoint, or an ASR
graph with --frames for its feature length. Without arguments it checks the
TTS graphs found under ~/.local/share/kepler/*/*/model.onnx. ONNX Runtime is
a test-only dependency: without it the script reports a skip. Tensors that
depend on Random* nodes are skipped by the dump, since no two RNGs produce
the same samples.
"""
import argparse
import glob
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMP = os.path.join(ROOT, "tools", "onnx_dump.py")
RUN = os.path.join(ROOT, "tools", "onnx_run")


def default_models():
    out = []
    home = os.environ.get("HOME")
    if not home:
        return out
    for p in sorted(glob.glob(os.path.join(home, ".local", "share", "kepler",
                                           "*", "*", "model.onnx"))):
        out.append(p)
    env = os.environ.get("KEPLER_ONNX_MODEL")
    if env:
        out.insert(0, env)
    return out


def have_ort():
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="*")
    ap.add_argument("--ids", default="1,2,3,4,5,6",
                    help="token ids for int64 input_ids (TTS graphs)")
    ap.add_argument("--frames", type=int, default=200,
                    help="feature frames for graphs with a time axis")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="relative/absolute tolerance per tensor")
    a = ap.parse_args()

    if not os.access(RUN, os.X_OK):
        raise SystemExit("conform_onnx: build tools/onnx_run first")
    if not have_ort():
        print("conform_onnx: onnxruntime not installed, skipped")
        print("  (pip install onnxruntime onnx numpy to enable this check)")
        return 0

    models = a.model or default_models()
    if not models:
        print("conform_onnx: no models found, skipped")
        return 0

    bad = 0
    for model in models:
        print("onnx %s" % model)
        with tempfile.TemporaryDirectory(prefix="kepler-conform-onnx-") as d:
            p = subprocess.run([sys.executable, DUMP, model, d,
                                "--ids", a.ids, "--frames", str(a.frames)],
                               cwd=ROOT, capture_output=True, text=True)
            if p.returncode != 0:
                sys.stderr.write(p.stdout + p.stderr)
                print("  dump failed (rc=%d)" % p.returncode)
                bad += 1
                continue
            p = subprocess.run([RUN, model, d, "--tol", str(a.tol)],
                               cwd=ROOT, capture_output=True, text=True)
        tail = [ln for ln in (p.stdout + p.stderr).splitlines()
                if ln.startswith("compared ") or ln.startswith("ok   all")
                or ln.startswith("FAIL")]
        for ln in tail[:10]:
            print("  " + ln)
        if p.returncode != 0:
            print("  %s" % ("mismatch against onnxruntime"
                            if p.returncode == 1 else "onnx_run failed"))
            bad += 1

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
