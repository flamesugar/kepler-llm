#!/usr/bin/env python3
"""Smoke test for the ctypes binding.

CPU-only by default: version, device enumeration and the error path. With
KLLM_MODEL set it also loads the model and generates a few greedy tokens.

    make python-test
    KLLM_MODEL=/path/model.gguf KEPLER_LIB=lib/libkepler.so make python-test
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import kepler


def check(cond, what):
    print(f"{what:<58} {'OK' if cond else 'FAIL'}")
    return 0 if cond else 1


def main() -> int:
    fails = 0
    lib = kepler.load_library()
    print(f"libkepler {kepler.version()} (API {kepler.api_version()})")
    fails += check(kepler.api_version() >= 1, "api version")

    n = kepler.device_count()
    print(f"devices: {n}")
    for i in range(n):
        print(f"  {kepler.device_info(i)!r}")
        caps = kepler.device_caps(i)
        print(f"  {caps!r}")
        fails += check(caps.sm > 0 and caps.n_sm > 0 and caps.max_threads > 0,
                       f"device {i} caps")
    fails += check(n >= 0, "device count is not negative")

    try:
        kepler.Model("/tmp/kepler-python-missing.gguf")
    except kepler.KeplError as exc:
        fails += check("kepler-python-missing" in str(exc), "missing model names the path")
    else:
        fails += check(False, "missing model raises")

    model_path = os.environ.get("KLLM_MODEL")
    if model_path:
        with kepler.Model(model_path, n_ctx=256) as m:
            print(f"model: layers={m.n_layer} ctx={m.n_ctx} gpu={m.on_gpu}")
            fails += check(m.n_layer > 0 and m.n_ctx == 256, "model metadata")
            with m.session(n_ctx=128) as s:
                text = s.generate("The capital of France is", max_tokens=4,
                                  params=kepler.sample_params(temp=0.0))
                print(f"generated: {text!r}")
                fails += check(len(text) > 0, "generation returns text")
                fails += check(s.n_ctx == 128 and s.pos > 0, "session ctx/pos")
                fails += check(s.backend in ("cpu", "cuda", "hybrid"),
                               "session reports its backend")
                s.reset()
                fails += check(s.pos == 0, "reset clears position")
    else:
        print("KLLM_MODEL not set: generation skipped")

    print(f"{fails} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
