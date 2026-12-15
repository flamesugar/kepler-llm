#!/usr/bin/env python3
"""One real agent turn: the model has to use the file tools end to end.

tools/test_agent_tools checks the tool implementations in isolation, but the
contract is the loop: model -> tool call -> result -> file on disk. This
drives `tools/chat --repl --mode agent --allow-tools` in a temporary directory
with a small file, asks it to replace one word, and checks the file, the exit
code and the wall-clock limit. Needs a model, so it is a local check:

    make agent-test MODEL=/path/model.gguf
"""
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
failures = 0


def check(cond, what):
    global failures
    print(f"{what:<58} {'OK' if cond else 'FAIL'}", flush=True)
    if not cond:
        failures += 1


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("KLLM_MODEL")
    if not model or not os.path.exists(model):
        print("agent-test: no KLLM_MODEL, skipped")
        return 0

    with tempfile.TemporaryDirectory(prefix="kepler-agent-") as td:
        logs = os.path.join(td, "logs")
        os.makedirs(logs, exist_ok=True)
        conf = os.path.join(td, "chat.conf")
        with open(conf, "w", encoding="utf-8") as f:
            f.write("ctx 2048\n"
                    "n_predict 256\n"
                    "temp 0\n"
                    "stats off\n")
        notes = os.path.join(td, "notes.txt")
        with open(notes, "w", encoding="utf-8") as f:
            f.write("alpha\nbeta\ngamma\n")

        env = dict(os.environ)
        env["KLLM_CHAT_CONFIG"] = conf
        env["KLLM_CHAT_SYS_CONFIG"] = os.path.join(logs, "missing.conf")
        env["KLLM_CHAT_LOG_DIR"] = logs
        env["KLLM_CHAT_SNAP"] = "0"
        prompt = ("Use the file tools: call read_file on notes.txt, then call "
                  "write_file to replace the word beta with BETA in notes.txt. "
                  "Reply done when finished.\n/exit\n")
        limit = 240
        t0 = time.time()
        try:
            p = subprocess.run(
                [os.path.join(ROOT, "tools", "chat"), "--repl", "-m", model,
                 "--mode", "agent", "--allow-tools"],
                input=prompt, text=True, capture_output=True, cwd=td, env=env,
                timeout=limit)
            out = p.stdout + p.stderr
            rc = p.returncode
        except subprocess.TimeoutExpired as e:
            so, se = e.stdout or "", e.stderr or ""
            if isinstance(so, bytes):
                so = so.decode("utf-8", "replace")
            if isinstance(se, bytes):
                se = se.decode("utf-8", "replace")
            out, rc = so + se, -1
        dt = time.time() - t0
        print(out.strip())
        print(f"agent turn: {dt:.1f} s, rc={rc} (limit {limit} s)")
        check(rc == 0, f"agent turn exits 0 within {limit} s")
        with open(notes, encoding="utf-8") as f:
            got = f.read()
        # A rewritten file may lose the trailing newline; the lines are the
        # contract, not the final byte.
        check(got.splitlines() == ["alpha", "BETA", "gamma"],
              "notes.txt edited by the model's write_file call")
        if got.splitlines() != ["alpha", "BETA", "gamma"]:
            print("  notes.txt now: %r" % got)
        check("read_file" in out and "write_file" in out,
              "transcript shows both tool calls")
    print(f"test_agent_e2e: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
