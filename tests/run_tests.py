#!/usr/bin/env python3
"""Run the C/Python test suites declared in tests/suites.json.

The manifest is the single source of truth for which checks run in
`make test-fast` and `make test`; the Makefile asks this script for the
prerequisite binaries and then invokes it again to execute the suite.
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "tests", "suites.json")


def load_manifest():
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def expand(value, model):
    return value.replace("{model}", model or "")


def build_command(entry, model, tmpdir):
    if entry.get("python"):
        cmd = [sys.executable, entry["bin"]]
    else:
        cmd = ["./" + entry["bin"]]
    cmd += [expand(a, model) for a in entry.get("args", [])]
    env = os.environ.copy()
    env["TMPDIR"] = tmpdir
    for key, value in entry.get("env", {}).items():
        env[key] = expand(value, model)
    return cmd, env


def display_name(entry):
    return entry.get("name") or entry["bin"]


def tmp_parent():
    """Prefer RAM-backed storage for test fixtures when it is available."""
    want = os.environ.get("KEPLER_TEST_TMPDIR")
    if want and os.path.isdir(want) and os.access(want, os.W_OK):
        return want
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return "/dev/shm"
    return None


def run_one(entry, model, timeout, workroot):
    tmpdir = tempfile.mkdtemp(prefix="t-", dir=workroot)
    try:
        cmd, env = build_command(entry, model, tmpdir)
        return _run_process(cmd, env, timeout)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _run_process(cmd, env, timeout):
    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        rc = proc.returncode
        output = proc.stdout
    except subprocess.TimeoutExpired as exc:
        rc = 124
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        output = out + f"\nTIMEOUT after {timeout}s\n"
    except OSError as exc:
        rc = 127
        output = f"failed to start: {exc}\n"
    return rc, output, time.monotonic() - started


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", nargs="?", help="suite to run (fast or full)")
    ap.add_argument("--model", default=os.environ.get("KLLM_MODEL", ""))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=0,
                    help="per-test timeout in seconds (0 = suite default)")
    ap.add_argument("--list", action="store_true", help="list test names")
    ap.add_argument("--bins", action="store_true",
                    help="print prerequisite binary paths and exit")
    ap.add_argument("--verbose", action="store_true",
                    help="show passing test output too")
    ap.add_argument("--keep-going", action="store_true",
                    help="continue after a failure in sequential mode")
    args = ap.parse_args()

    suites = load_manifest()
    if args.bins:
        if not args.suite:
            ap.error("--bins needs a suite name")
        seen = []
        for entry in suites[args.suite]:
            if entry.get("python") or entry["bin"] in seen:
                continue
            seen.append(entry["bin"])
        print(" ".join(seen))
        return 0

    if not args.suite:
        ap.error("suite name required")
    if args.suite not in suites:
        ap.error(f"unknown suite: {args.suite} (available: {', '.join(suites)})")
    entries = suites[args.suite]

    if args.list:
        for entry in entries:
            print(display_name(entry))
        return 0

    timeout = args.timeout or (180 if args.suite == "fast" else 1800)
    jobs = max(1, args.jobs)
    verbose = args.verbose
    serial = [e for e in entries if e.get("serial")]
    parallel = [e for e in entries if not e.get("serial")]
    failed = []

    def report(entry, rc, output, elapsed):
        status = "ok  " if rc == 0 else "FAIL"
        print(f"{status} {display_name(entry)} ({elapsed:.2f}s)", flush=True)
        if rc != 0 or verbose:
            if output:
                for line in output.splitlines():
                    print(f"     {line}")
            if rc != 0:
                print(f"     exit status {rc}")

    workroot = tempfile.mkdtemp(prefix="kepler-tests-", dir=tmp_parent())
    try:
        if jobs == 1 or len(parallel) <= 1:
            for entry in parallel:
                rc, output, elapsed = run_one(entry, args.model, timeout, workroot)
                report(entry, rc, output, elapsed)
                if rc != 0:
                    failed.append(entry)
                    if not args.keep_going:
                        break
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
                futs = [
                    pool.submit(run_one, entry, args.model, timeout, workroot)
                    for entry in parallel
                ]
                for entry, fut in zip(parallel, futs):
                    rc, output, elapsed = fut.result()
                    report(entry, rc, output, elapsed)
                    if rc != 0:
                        failed.append(entry)

        if not failed or args.keep_going:
            for entry in serial:
                rc, output, elapsed = run_one(entry, args.model, timeout, workroot)
                report(entry, rc, output, elapsed)
                if rc != 0:
                    failed.append(entry)
                    if not args.keep_going:
                        break
    finally:
        shutil.rmtree(workroot, ignore_errors=True)

    total = len(entries)
    if failed:
        print(f"{args.suite}: {len(failed)} of {total} failed", flush=True)
        return 1
    print(f"{args.suite}: {total} checks passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
