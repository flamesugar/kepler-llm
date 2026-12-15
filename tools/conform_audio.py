#!/usr/bin/env python3
"""conform_audio.py — compare the whole TTS/ASR pipelines across CPU and GPU.

test_onnx_exec compares individual operators on hand-built graphs. This is the
other end of the same contract: one real voice, one real recogniser, the same
input, both backends. TTS is checked sample by sample (equal length, small
LSB difference, high SNR) and ASR must return exactly the same transcript.
A CPU-only machine reports a skip: there is nothing to compare against.

    conform_audio.py [--text "Проверка."] [--min-snr 60] [--max-lsb 4]

The CPU synthesis is deliberately slow (tens of seconds), so this is an
opt-in target (`make conform-audio`), not part of `make test`.
"""
import argparse
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TTS = os.path.join(ROOT, "tools", "tts_native")
ASR = os.path.join(ROOT, "tools", "asr_native")


def run(cmd, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
    return p


def read_pcm16(path):
    with wave.open(path) as w:
        if w.getsampwidth() != 2:
            raise SystemExit("conform_audio: %s is not PCM16" % path)
        n = w.getnframes()
        data = w.readframes(n)
    return list(struct.unpack("<%dh" % n, data))


def synth(backend, text, out):
    env = {"KEPLER_TTS_GPU": "1" if backend == "gpu" else "0"}
    p = run([TTS, "--out", out, text], env)
    if p.returncode != 0:
        return None
    return p.stderr


def compare_pcm(a, b, max_lsb, min_snr):
    if len(a) != len(b):
        print("conform_audio: length differs: %d vs %d samples" % (len(a), len(b)))
        return 1
    if not a:
        print("conform_audio: empty audio")
        return 1
    peak = 0
    se = 0.0
    ss = 0.0
    for x, y in zip(a, b):
        d = x - y
        if abs(d) > peak:
            peak = abs(d)
        se += d * d
        ss += x * x
    rms_e = math.sqrt(se / len(a))
    rms_s = math.sqrt(ss / len(a))
    snr = 20.0 * math.log10(rms_s / rms_e) if rms_e > 0 else float("inf")
    ok = peak <= max_lsb and snr >= min_snr
    print("  samples %d, max |diff| %d LSB, SNR %.1f dB -> %s"
          % (len(a), peak, snr, "ok" if ok else "MISMATCH"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="Проверка согласованности.")
    ap.add_argument("--min-snr", type=float, default=60.0)
    ap.add_argument("--max-lsb", type=int, default=4)
    a = ap.parse_args()

    if not (os.access(TTS, os.X_OK) and os.access(ASR, os.X_OK)):
        raise SystemExit("conform_audio: build tools/tts_native and "
                         "tools/asr_native first")

    with tempfile.TemporaryDirectory(prefix="kepler-conform-audio-") as d:
        gpu_wav = os.path.join(d, "gpu.wav")
        cpu_wav = os.path.join(d, "cpu.wav")

        log = synth("gpu", a.text, gpu_wav)
        if log is None or "gpu backend" not in log:
            print("conform_audio: no GPU backend, skipped")
            return 0
        log = synth("cpu", a.text, cpu_wav)
        if log is None:
            print("conform_audio: CPU synthesis failed")
            return 1

        print("TTS CPU vs GPU")
        bad = compare_pcm(read_pcm16(gpu_wav), read_pcm16(cpu_wav),
                          a.max_lsb, a.min_snr)

        print("ASR CPU vs GPU")
        texts = {}
        for backend in ("cpu", "gpu"):
            env = {"KEPLER_ASR_GPU": "1" if backend == "gpu" else "0"}
            p = run([ASR, gpu_wav], env)
            if p.returncode != 0:
                sys.stderr.write(p.stdout)
                sys.stderr.write(p.stderr)
                print("conform_audio: ASR %s failed" % backend)
                return 1
            texts[backend] = p.stdout.strip()
        if texts["cpu"] != texts["gpu"]:
            print("conform_audio: transcript differs:")
            print("  cpu: %s" % texts["cpu"])
            print("  gpu: %s" % texts["gpu"])
            bad += 1
        else:
            print("  transcript matches: %s" % (texts["cpu"] or "(empty)"))

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
