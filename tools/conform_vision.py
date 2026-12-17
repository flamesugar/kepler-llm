#!/usr/bin/env python3
"""conform_vision.py — compare the vision tower across the CPU and the GPU.

`test_vision_gpu` checks individual kernels; this checks the other end of the
contract: the same patch-embedded image through the whole tower and the
projector on both backends, then compares the embeddings. The CPU path is the
reference, the GPU path is `KEPLER_VISION_GPU=1`. A machine without a working
device reports a skip: there is nothing to compare against.

    conform_vision.py [--mmproj PATH] [--size 256x192] [--max-rel 1e-3]

Works for both vision families (qwen3vl and gemma4v); pass the Gemma 4
mmproj with --mmproj or KEPLER_VISION_MMPROJ. Gemma 4 snaps small inputs up
to its minimum pixel budget (e.g. 192x192 becomes 432x432), so its CPU run
can take tens of seconds. The CPU encode is slow, so this is an opt-in
target (`make conform-vision`), not part of `make test`.
"""
import argparse
import math
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE = os.path.join(ROOT, "tools", "vision_probe")
ENCODE_RE = re.compile(r"encode\s+(\d+)x(\d+) patches\s+->\s+(\d+) tokens"
                       r"\s+x\s+(\d+)\s+in\s+([0-9.]+)\s*s")


def default_mmproj():
    p = os.environ.get("KEPLER_VISION_MMPROJ")
    if p:
        return p
    home = os.environ.get("HOME")
    if not home:
        return None
    return os.path.join(home, "models", "qwen35vl", "mmproj-0.8B-F16.gguf")


def read_emb(path):
    with open(path, "rb") as f:
        nt, dim = struct.unpack("<2i", f.read(8))
        n = nt * dim
        data = f.read(n * 4)
    if len(data) != n * 4:
        raise SystemExit("conform_vision: truncated %s" % path)
    return nt, dim, struct.unpack("<%df" % n, data)


def encode(mmproj, w, h, out, gpu):
    env = dict(os.environ)
    env["KEPLER_VISION_GPU"] = "1" if gpu else "0"
    p = subprocess.run([PROBE, mmproj, out, str(w), str(h), "pattern"],
                       capture_output=True, text=True, cwd=ROOT, env=env)
    text = p.stdout + p.stderr
    if p.returncode != 0:
        sys.stderr.write(text)
        raise SystemExit("conform_vision: vision_probe (%s) failed with rc=%d"
                         % ("gpu" if gpu else "cpu", p.returncode))
    m = ENCODE_RE.search(text)
    if not m:
        sys.stderr.write(text)
        raise SystemExit("conform_vision: cannot read the encode line")
    return float(m.group(5)), text


def compare(a, b, max_rel):
    ss = se = peak = 0.0
    bad = 0
    for x, y in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            bad += 1
            continue
        d = x - y
        if abs(d) > peak:
            peak = abs(d)
        se += d * d
        ss += x * x
    rel = math.sqrt(se / ss) if ss > 0 else (0.0 if se == 0 else float("inf"))
    ok = bad == 0 and rel <= max_rel
    print("  rel L2 %.3e, max |diff| %.3e -> %s"
          % (rel, peak, "ok" if ok else "MISMATCH"))
    if bad:
        print("  non-finite values: %d" % bad)
    return 0 if ok else 1


def parse_size(s):
    m = re.fullmatch(r"(\d+)x(\d+)", s)
    if not m:
        raise argparse.ArgumentTypeError("expected WxH, got %r" % s)
    return int(m.group(1)), int(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmproj", default=default_mmproj())
    ap.add_argument("--size", type=parse_size, action="append",
                    help="WxH, repeatable (default 256x192)")
    ap.add_argument("--max-rel", type=float, default=1e-3,
                    help="largest allowed relative L2 of the embeddings")
    a = ap.parse_args()

    if not os.access(PROBE, os.X_OK):
        raise SystemExit("conform_vision: build tools/vision_probe first")
    if not a.mmproj or not os.path.exists(a.mmproj):
        print("conform_vision: no mmproj, skipped")
        return 0

    sizes = a.size or [(256, 192)]
    bad = 0
    with tempfile.TemporaryDirectory(prefix="kepler-conform-vision-") as d:
        for w, h in sizes:
            print("vision %dx%d" % (w, h))
            cpu_bin = os.path.join(d, "cpu.bin")
            gpu_bin = os.path.join(d, "gpu.bin")

            cpu_s, _ = encode(a.mmproj, w, h, cpu_bin, gpu=False)
            gpu_s, log = encode(a.mmproj, w, h, gpu_bin, gpu=True)
            if "GPU path unavailable" in log:
                print("  no GPU backend, skipped")
                continue

            c_nt, c_dim, c = read_emb(cpu_bin)
            g_nt, g_dim, g = read_emb(gpu_bin)
            if (c_nt, c_dim) != (g_nt, g_dim):
                print("  shape differs: %dx%d vs %dx%d"
                      % (c_nt, c_dim, g_nt, g_dim))
                bad += 1
                continue
            print("  %d tokens x %d, cpu %.2fs, gpu %.2fs, %.1fx"
                  % (c_nt, c_dim, cpu_s, gpu_s,
                     cpu_s / gpu_s if gpu_s > 0 else 0.0))
            bad += compare(c, g, a.max_rel)

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
