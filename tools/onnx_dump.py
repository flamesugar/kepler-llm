#!/usr/bin/env python3
"""Dump every ONNX node output with onnxruntime, as a reference for the native
executor.

    onnx_dump.py MODEL.onnx OUTDIR [--frames N] [--vocab-len N]

ONNX Runtime stays a *test reference* only (T7.1): the production path runs the
graph on our own kernels. The dump is deterministic (fixed seed), so the native
run can compare tensor by tensor and report the first node that diverges.

Files: manifest.json + one raw little-endian file per tensor.
"""
import argparse
import json
import os
import sys

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("outdir")
    ap.add_argument("--frames", type=int, default=200,
                    help="feature frames (T) fed to the model")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ids", default="",
                    help="comma-separated token ids for an int64 input_ids "
                         "input (TTS); attention_mask becomes ones")
    args = ap.parse_args()

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(args.seed)
    ids = [int(x) for x in args.ids.split(",") if x.strip()]
    feeds = {}
    for inp in sess.get_inputs():
        shape = [d if isinstance(d, int) and d > 0 else None for d in inp.shape]
        if inp.name.endswith("lengths"):
            feeds[inp.name] = np.array([args.frames], dtype=np.int64)
        elif inp.type == "tensor(int64)":
            # TTS graphs take token ids and a mask; a random int would index
            # outside the embedding and the dump would mean nothing.
            n = len(ids) if ids else args.frames
            if "mask" in inp.name:
                a = np.ones((1, n), dtype=np.int64)
            elif len(inp.shape) == 1:
                # A per-run selector like the speaker id, not a token stream.
                d = inp.shape[0] if isinstance(inp.shape[0], int) else 1
                a = np.zeros((d,), dtype=np.int64)
            else:
                a = np.array([ids], dtype=np.int64) if ids else np.zeros((1, n), np.int64)
            feeds[inp.name] = a
        else:
            shape = [1 if d is None else d for d in shape]
            if len(shape) == 3 and not isinstance(inp.shape[2], int):
                shape[2] = args.frames
            feeds[inp.name] = rng.standard_normal(shape).astype(np.float32)

    os.makedirs(args.outdir, exist_ok=True)
    manifest = {
        "model": os.path.abspath(args.model),
        "seed": args.seed,
        "inputs": [],
        "nodes": [],
    }

    def save(name, arr):
        safe = name.replace("/", "_")
        fn = os.path.join(args.outdir, safe + ".bin")
        a = np.ascontiguousarray(arr)
        a.tofile(fn)
        return {
            "name": name,
            "file": os.path.basename(fn),
            "dtype": str(a.dtype),
            "shape": list(a.shape),
            "bytes": int(a.nbytes),
        }

    for k, v in feeds.items():
        manifest["inputs"].append(save(k, v))

    # ORT does not let a session fetch arbitrary node outputs in 1.32, so
    # promote every node output into graph.output (value_info already has the
    # type and shape). Build the dump from the promoted model instead of the
    # original file.
    import onnx
    proto = onnx.load(args.model)
    names = []
    seen = set()
    for node in proto.graph.node:
        for o in node.output:
            if o and o not in seen:
                seen.add(o)
                names.append(o)
    # Do not exclude the graph's own outputs: they are the tensors that
    # actually matter, and leaving them out compared only internal nodes.
    names = [n for n in names if n not in feeds]
    declared = {o.name for o in proto.graph.output}
    for n in names:
        if n not in declared:
            proto.graph.output.append(onnx.ValueInfoProto(name=n))
    model_bytes = proto.SerializeToString()
    sess = ort.InferenceSession(model_bytes, so, providers=["CPUExecutionProvider"])
    outs = sess.run(names, feeds)
    for name, arr in zip(names, outs):
        manifest["nodes"].append(save(name, arr))

    # RandomNormalLike/RandomUniformLike draw from the runtime's own RNG, so
    # their tensors (and everything computed from them) can never match a
    # second run bit for bit. Mark the affected tensors so the native
    # comparison skips them instead of reporting a cascade of noise.
    consumers = {}
    for node in proto.graph.node:
        for i in node.input:
            if i:
                consumers.setdefault(i, []).append(node)
    unstable = set()
    stack = [o for node in proto.graph.node
             if node.op_type.startswith("Random") for o in node.output]
    while stack:
        name = stack.pop()
        if name in unstable:
            continue
        unstable.add(name)
        for node in consumers.get(name, []):
            stack.extend(node.output)
    for n in manifest["nodes"]:
        if n["name"] in unstable:
            n["unstable"] = True

    with open(os.path.join(args.outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)

    total = sum(n["bytes"] for n in manifest["nodes"])
    print("%d tensors, %.1f MB -> %s" % (len(manifest["nodes"]), total / 1e6, args.outdir))
    for n in manifest["nodes"][:8]:
        print("  %-40s %-8s %s" % (n["name"], n["dtype"], n["shape"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
