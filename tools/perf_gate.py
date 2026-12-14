#!/usr/bin/env python3
"""perf_gate.py — compare two `tools/bench --json` runs.

The engine keeps its speed through hand-tuned kernels, so a refactor that
costs 10% of decode throughput is a bug even when every test is green. This
gate takes a saved baseline and the current run and fails when a metric got
worse by more than the tolerance.

    ./tools/bench model.gguf --json > build/perf_baseline.json
    ./tools/bench model.gguf --json > build/perf_current.json
    tools/perf_gate.py --baseline build/perf_baseline.json \\
                       --current  build/perf_current.json

Higher is better for prefill_tps and decode_tps; lower is better for
ms_per_token. Missing prompts, a different model or a CPU/GPU switch are
reported as errors because the comparison would be meaningless.
"""

import argparse
import json
import sys

HIGHER_IS_BETTER = ("prefill_tps", "decode_tps")
LOWER_IS_BETTER = ("ms_per_token",)


def load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except OSError as e:
        sys.exit("perf_gate: cannot read %s: %s" % (path, e))
    except json.JSONDecodeError as e:
        sys.exit("perf_gate: %s is not bench JSON: %s" % (path, e))


def index_by_prompt(run):
    out = {}
    for r in run.get("results", []):
        out[int(r["prompt"])] = r
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--current", required=True)
    ap.add_argument("--tol", type=float, default=0.05,
                    help="allowed regression fraction (default 5%%)")
    ap.add_argument("--json", action="store_true",
                    help="emit the comparison as JSON")
    args = ap.parse_args()

    base = load(args.baseline)
    cur = load(args.current)
    problems = []

    if base.get("model") != cur.get("model"):
        problems.append("different model: %s vs %s" %
                        (base.get("model"), cur.get("model")))
    if bool(base.get("gpu")) != bool(cur.get("gpu")):
        problems.append("backend changed: gpu=%s vs gpu=%s" %
                        (base.get("gpu"), cur.get("gpu")))

    b = index_by_prompt(base)
    c = index_by_prompt(cur)
    rows = []
    for prompt in sorted(b):
        if prompt not in c:
            problems.append("prompt %d missing from the current run" % prompt)
            continue
        for metric in HIGHER_IS_BETTER + LOWER_IS_BETTER:
            want = float(b[prompt].get(metric, 0.0))
            got = float(c[prompt].get(metric, 0.0))
            if want <= 0 or got <= 0:
                problems.append("prompt %d %s has no value" % (prompt, metric))
                continue
            if metric in LOWER_IS_BETTER:
                delta = (want - got) / want          # >0 means slower
            else:
                delta = (got - want) / want          # >0 means faster
            rows.append({"prompt": prompt, "metric": metric,
                         "baseline": want, "current": got,
                         "delta": delta, "regressed": delta < -args.tol})
            if delta < -args.tol:
                problems.append("prompt %d %s: %.1f -> %.1f (%+.1f%%)" %
                                (prompt, metric, want, got, 100.0 * delta))

    if args.json:
        print(json.dumps({"tolerance": args.tol, "rows": rows,
                          "problems": problems}, indent=2))
    else:
        print("%8s  %-14s %10s %10s %8s" %
              ("prompt", "metric", "baseline", "current", "delta"))
        for r in rows:
            print("%8d  %-14s %10.2f %10.2f %+7.1f%%%s" %
                  (r["prompt"], r["metric"], r["baseline"], r["current"],
                   100.0 * r["delta"], "  REGRESSED" if r["regressed"] else ""))
        for p in problems:
            print("perf_gate: %s" % p, file=sys.stderr)

    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
