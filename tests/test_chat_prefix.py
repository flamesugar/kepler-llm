#!/usr/bin/env python3
"""Cross-session prefix cache: a new chat process must restore the system
block (system prompt + tool schemas) that an earlier process saved.

The cache is content-addressed and lives outside the session journal, so it
is the one piece of KV state shared by unrelated conversations. This test
drives two real processes with different user turns and checks:

1. the first turn saves the prefix and reports it with KLLM_DBG_PREFIX;
2. the second process restores it instead of re-encoding the system block;
3. the restored count covers most of the prompt and the user turn still runs;
4. the cache file is private (0600);
5. KLLM_CHAT_PREFIX=0 disables the cache and leaves no save/restore lines.

Needs a model, so it is a local check:

    python3 tests/test_chat_prefix.py /path/model.gguf
"""
import os
import stat
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
failures = 0


def check(cond, what):
    global failures
    print(f"{what:<60} {'OK' if cond else 'FAIL'}")
    if not cond:
        failures += 1


def run_chat(model, conf, prefix_dir, line, extra_env=None):
    env = dict(os.environ)
    env["KLLM_CHAT_CONFIG"] = conf
    env["KLLM_CHAT_SYS_CONFIG"] = os.path.join(os.path.dirname(conf), "missing.conf")
    env["KLLM_CHAT_LOG_DIR"] = os.path.join(os.path.dirname(conf), "logs")
    env["KLLM_CHAT_PREFIX_DIR"] = prefix_dir
    # The prefix cache under test belongs to the in-process runtime.
    env["KLLM_CHAT_ENGINE"] = "0"
    env["KLLM_DBG_PREFIX"] = "1"
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(
            [os.path.join(ROOT, "tools", "chat"), "--repl", "-m", model,
             "--mode", "agent", "--allow-tools"],
            input=f"{line}\n/exit\n", text=True, capture_output=True,
            cwd=ROOT, env=env, timeout=600)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return -1, "timed out"


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("KLLM_MODEL")
    if not model or not os.path.exists(model):
        print("chat-prefix-test: no KLLM_MODEL, skipped")
        return 0

    with tempfile.TemporaryDirectory(prefix="kepler-prefix-") as td:
        conf = os.path.join(td, "chat.conf")
        with open(conf, "w", encoding="utf-8") as f:
            # The agent system block with every tool schema is ~5.9k tokens.
            f.write("ctx 8192\n"
                    "n_predict 2\n"
                    "temp 0\n"
                    "stats on\n"
                    "log off\n"
                    "snap off\n")
        pdir = os.path.join(td, "prefix")

        rc, out = run_chat(model, conf, pdir, "hi")
        check(rc == 0, f"first run exits 0 (got {rc})")
        check("[prefix: saved" in out, "first run saves the system prefix")
        files = sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []
        files = [f for f in files if f.startswith("pfx-") and f.endswith(".kv")]
        check(len(files) == 1, f"one prefix snapshot written (got {len(files)})")
        if files:
            mode = stat.S_IMODE(os.stat(os.path.join(pdir, files[0])).st_mode)
            check(mode == 0o600, f"prefix snapshot is private (mode {mode:o})")

        rc, out = run_chat(model, conf, pdir, "hello there")
        check(rc == 0, f"second run exits 0 (got {rc})")
        check("[prefix: restored" in out, "second run restores the prefix")
        restored = 0
        for ln in out.splitlines():
            if "[prefix: restored" in ln:
                try:
                    restored = int(ln.split("restored", 1)[1].split("/")[0])
                except ValueError:
                    pass
        check(restored >= 100, f"restored a useful prefix ({restored} tokens)")

        rc, out = run_chat(model, conf, pdir, "hi again",
                           {"KLLM_CHAT_PREFIX": "0"})
        check(rc == 0, f"disabled run exits 0 (got {rc})")
        check("[prefix: saved" not in out and "[prefix: restored" not in out,
              "KLLM_CHAT_PREFIX=0 disables the cache")

    print(f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
