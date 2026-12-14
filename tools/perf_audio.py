#!/usr/bin/env python3
"""perf_audio.py — measure and gate the native TTS/ASR speed.

Speed is part of the model contract (AGENT 3.7): a change that keeps the
transcript right but doubles the synthesis time is a regression. This tool
synthesises a fixed phrase, transcribes it back, and compares both timings
with a saved baseline. It is deliberately separate from the LLM gate because
the metrics are RTF/seconds, not tokens/s.

    perf_audio.py --out build/perf_audio_baseline.json
    perf_audio.py --baseline build/perf_audio_baseline.json \\
                  --current build/perf_audio_current.json

The baseline is machine-specific (card, CPU), so it lives in build/.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TTS = os.path.join(ROOT, "tools", "tts_native")
ASR = os.path.join(ROOT, "tools", "asr_native")
TEXT = "Перф-гейт проверяет скорость синтеза и распознавания речи."


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if p.returncode != 0:
        sys.stderr.write(p.stdout)
        sys.stderr.write(p.stderr)
        raise SystemExit("perf_audio: %s failed with rc=%d" % (cmd[0], p.returncode))
    return p.stdout + p.stderr


def measure():
    if not (os.access(TTS, os.X_OK) and os.access(ASR, os.X_OK)):
        raise SystemExit("perf_audio: build tools/tts_native and tools/asr_native first")

    with tempfile.TemporaryDirectory(prefix="kepler-perf-audio-") as d:
        wav = os.path.join(d, "gate.wav")
        out = run([TTS, "--out", wav, TEXT])
        m = re.search(r"synth\s+([0-9.]+)\s*s\s*\(RTF\s+([0-9.]+)\)", out)
        if not m:
            sys.stderr.write(out)
            raise SystemExit("perf_audio: cannot read the TTS timing line")
        rtf, synth = float(m.group(2)), float(m.group(1))

        out = run([ASR, wav])
        m = re.search(r"transcribe\s+([0-9.]+)\s*s", out)
        if not m:
            sys.stderr.write(out)
            raise SystemExit("perf_audio: cannot read the ASR timing line")
        transcribe = float(m.group(1))

    return {
        "tts_rtf": round(rtf, 4),
        "tts_synth_s": round(synth, 4),
        "asr_s": round(transcribe, 4),
        "tts_gpu": bool(os.environ.get("KEPLER_TTS_GPU") not in (None, "0", "")),
        "asr_gpu": bool(os.environ.get("KEPLER_ASR_GPU") not in (None, "0", "")),
    }


# Higher is worse for every metric here.
METRICS = ("tts_rtf", "tts_synth_s", "asr_s")


def compare(base, cur, tol):
    bad = 0
    print("  %-14s %10s %10s %8s" % ("metric", "baseline", "current", "delta"))
    for k in METRICS:
        b, c = base.get(k), cur.get(k)
        if b is None or c is None:
            print("perf_audio: missing %s in a baseline" % k)
            return 1
        d = (c - b) / b * 100.0 if b else 0.0
        flag = ""
        if c > b * (1.0 + tol):
            flag = "  REGRESSED"
            bad += 1
            print("perf_audio: %s: %.4f -> %.4f (+%.1f%%)" % (k, b, c, d))
        print("  %-14s %10.4f %10.4f %+7.1f%%%s" % (k, b, c, d, flag))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="measure and write the timings here")
    ap.add_argument("--baseline", help="baseline JSON to compare against")
    ap.add_argument("--current", help="already measured JSON to compare")
    ap.add_argument("--tol", type=float, default=0.15,
                    help="allowed slowdown fraction (default 15%%)")
    a = ap.parse_args()

    if a.out:
        m = measure()
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(m, f, indent=2)
            f.write("\n")
        print("perf_audio: %s" % a.out)

    if a.baseline:
        with open(a.baseline) as f:
            base = json.load(f)
        if a.current:
            with open(a.current) as f:
                cur = json.load(f)
        else:
            cur = measure()
        return compare(base, cur, a.tol)

    if not a.out:
        ap.error("give --out, --baseline or both")
    return 0


if __name__ == "__main__":
    sys.exit(main())
