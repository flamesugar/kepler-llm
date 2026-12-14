#!/usr/bin/env python3
"""perf_vision.py — measure and gate the native vision encoder.

The encoder loads the mmproj and runs one deterministic 64x48 pattern through
the ViT. The gate compares load and encode time with a local baseline, so the
vision path cannot quietly become several times slower while its geometry
test stays green. Vision is optional: without an mmproj the measurement says
so and the gate skips instead of failing.

    perf_vision.py --out build/perf_vision_baseline.json
    perf_vision.py --baseline ... --current ...
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE = os.path.join(ROOT, "tools", "vision_probe")


def default_mmproj():
    p = os.environ.get("KEPLER_VISION_MMPROJ")
    if p:
        return p
    home = os.environ.get("HOME")
    if not home:
        return None
    return os.path.join(home, "models", "qwen35vl", "mmproj-0.8B-F16.gguf")


def measure(mmproj):
    if not os.access(PROBE, os.X_OK):
        raise SystemExit("perf_vision: build tools/vision_probe first")
    if not mmproj or not os.path.exists(mmproj):
        return {"vision": False}

    with tempfile.TemporaryDirectory(prefix="kepler-perf-vision-") as d:
        out = os.path.join(d, "emb.bin")
        p = subprocess.run([PROBE, mmproj, out, "64", "48", "pattern"],
                           capture_output=True, text=True, cwd=ROOT)
        if p.returncode != 0:
            sys.stderr.write(p.stdout)
            sys.stderr.write(p.stderr)
            raise SystemExit("perf_vision: vision_probe failed with rc=%d"
                             % p.returncode)
        text = p.stdout + p.stderr
        m = re.search(r"loaded in\s+([0-9.]+)\s*s", text)
        n = re.search(r"encode\s+(\d+)x(\d+) patches\s+->\s+(\d+) tokens"
                      r"\s+x\s+(\d+)\s+in\s+([0-9.]+)\s*s", text)
        if not m or not n:
            sys.stderr.write(text)
            raise SystemExit("perf_vision: cannot read the timing lines")

    return {
        "vision": True,
        "vision_load_s": round(float(m.group(1)), 3),
        "vision_encode_s": round(float(n.group(5)), 3),
        "vision_tokens": int(n.group(3)),
        "vision_dim": int(n.group(4)),
    }


# Higher is worse for every metric here.
METRICS = ("vision_load_s", "vision_encode_s")


def compare(base, cur, tol):
    if not base.get("vision"):
        print("perf_vision: baseline has no vision model, skipped")
        return 0
    if not cur.get("vision"):
        print("perf_vision: current run has no vision model, skipped")
        return 0
    bad = 0
    print("  %-16s %10s %10s %8s" % ("metric", "baseline", "current", "delta"))
    for k in METRICS:
        b, c = base.get(k), cur.get(k)
        if b is None or c is None:
            print("perf_vision: missing %s in a baseline" % k)
            return 1
        d = (c - b) / b * 100.0 if b else 0.0
        flag = ""
        if c > b * (1.0 + tol):
            flag = "  REGRESSED"
            bad += 1
            print("perf_vision: %s: %.3f -> %.3f (+%.1f%%)" % (k, b, c, d))
        print("  %-16s %10.3f %10.3f %+7.1f%%%s" % (k, b, c, d, flag))
    if base.get("vision_tokens") != cur.get("vision_tokens") or \
       base.get("vision_dim") != cur.get("vision_dim"):
        print("perf_vision: embedding shape changed")
        bad += 1
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="measure and write the timings here")
    ap.add_argument("--baseline", help="baseline JSON to compare against")
    ap.add_argument("--current", help="already measured JSON to compare")
    ap.add_argument("--mmproj", help="mmproj file or model directory")
    ap.add_argument("--tol", type=float, default=0.15,
                    help="allowed slowdown fraction (default 15%%)")
    a = ap.parse_args()

    mmproj = a.mmproj or default_mmproj()
    if a.out:
        m = measure(mmproj)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(m, f, indent=2)
            f.write("\n")
        print("perf_vision: %s%s" % (a.out,
                                     "" if m.get("vision") else " (no model)"))

    if a.baseline:
        with open(a.baseline) as f:
            base = json.load(f)
        if a.current:
            with open(a.current) as f:
                cur = json.load(f)
        else:
            cur = measure(mmproj)
        return compare(base, cur, a.tol)

    if not a.out:
        ap.error("give --out, --baseline or both")
    return 0


if __name__ == "__main__":
    sys.exit(main())
