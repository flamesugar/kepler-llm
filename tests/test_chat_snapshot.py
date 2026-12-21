#!/usr/bin/env python3
"""Resume a chat from its journal and the KV snapshot beside it.

A normal turn writes both `chat-*.jsonl` and `chat-*.jsonl.kv`. The snapshot
is a KV/recurrent prefix, so `/resume` can skip the prefill instead of
re-encoding the whole tail. This drives the real chat over piped stdin with
`--repl` (the plain, non-fullscreen path):

1. one turn with a code word, then exit; check journal, snapshot and 0600;
2. a new process resumes the journal and must report `snapshot` and remember
   the code word;
3. a copy with one prepended journal record must not match: it falls back to
   prefill and removes the stale snapshot instead of restoring wrong state;
4. a session that exits with throttled saves still writes the final snapshot
   on exit, so the next /resume does not prefill a tail;
5. `KLLM_CHAT_SNAP=0` keeps the journal but writes no snapshot at all;
6. the journal gets a private `.meta` (model, ctx); `/sessions` shows it and
   `/resume` warns when the current window is different;
7. `/sessions clean DAYS` previews old sessions (journal + kv + meta) and
   `... DAYS yes` removes them; recent ones and the open journal survive.

Needs a model, so it is a local check:

    python3 tests/test_chat_snapshot.py /path/model.gguf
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
    print(f"{what:<58} {'OK' if cond else 'FAIL'}")
    if not cond:
        failures += 1


def run_chat(model, logs, conf, lines, timeout=240, extra_env=None):
    env = dict(os.environ)
    env["KLLM_CHAT_CONFIG"] = conf
    env["KLLM_CHAT_SYS_CONFIG"] = os.path.join(logs, "missing.conf")
    env["KLLM_CHAT_LOG_DIR"] = logs
    # This test checks the local snapshot beside the journal; do not attach
    # to a resident engine when one happens to be running on the machine.
    env["KLLM_CHAT_ENGINE"] = "0"
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(
            [os.path.join(ROOT, "tools", "chat"), "--repl", "-m", model],
            input=lines, text=True, capture_output=True, cwd=ROOT,
            env=env, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return -1, "timed out"


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("KLLM_MODEL")
    if not model or not os.path.exists(model):
        print("chat-snapshot-test: no KLLM_MODEL, skipped")
        return 0

    with tempfile.TemporaryDirectory(prefix="kepler-resume-") as td:
        logs = os.path.join(td, "logs")
        conf = os.path.join(td, "chat.conf")
        with open(conf, "w", encoding="utf-8") as f:
            f.write("ctx 2048\n"
                    "n_predict 8\n"
                    "temp 0\n"
                    "stats off\n")

        rc, out = run_chat(
            model, logs, conf,
            "Remember the code word MANGO-9. Reply OK.\n/exit\n")
        check(rc == 0, f"first run exits 0 (got {rc})")

        journals = [f for f in os.listdir(logs) if f.endswith(".jsonl")] \
            if os.path.isdir(logs) else []
        check(len(journals) == 1, f"one journal written (got {len(journals)})")
        if len(journals) != 1:
            print(out[-800:])
            return 1
        journal = os.path.join(logs, journals[0])
        snap = journal + ".kv"

        check(os.path.getsize(journal) > 0, "journal has records")
        check(os.path.exists(snap) and os.path.getsize(snap) > 1 << 20,
              "snapshot written next to the journal")
        mode = stat.S_IMODE(os.stat(snap).st_mode) if os.path.exists(snap) else -1
        check(mode == 0o600, f"snapshot is private (mode {mode:o})")

        meta = journal + ".meta"
        check(os.path.exists(meta), "meta written next to the journal")
        mode = stat.S_IMODE(os.stat(meta).st_mode) if os.path.exists(meta) else -1
        check(mode == 0o600, f"meta is private (mode {mode:o})")
        if os.path.exists(meta):
            with open(meta, encoding="utf-8") as f:
                mb = f.read()
            check("ctx=2048" in mb and "model=" in mb, "meta names model and ctx")
            check(os.path.basename(model) in mb, "meta records the model file")

        rc, out = run_chat(model, logs, conf, "/sessions\n/exit\n")
        check("ctx2048" in out, "/sessions shows model and ctx")

        # A different window warns but still resumes by prefill/snapshot.
        conf2 = os.path.join(td, "chat-1024.conf")
        with open(conf2, "w", encoding="utf-8") as f:
            f.write("ctx 1024\nn_predict 8\ntemp 0\nstats off\n")
        rc, out = run_chat(
            model, logs, conf2, f"/resume {journal}\n/exit\n")
        check("[resume: saved with ctx 2048, now 1024]" in out,
              "resume warns about a different ctx")

        rc, out = run_chat(
            model, logs, conf,
            f"/resume {journal}\n"
            "What is the code word? Reply with just it.\n/exit\n")
        check(rc == 0, f"resume run exits 0 (got {rc})")
        check("[resumed" in out and ", snapshot" in out,
              "resume reports a snapshot restore")
        check("MANGO-9" in out, "resumed model remembers the code word")

        # A journal that no longer matches the snapshot must not restore it.
        bad = os.path.join(logs, "mismatch.jsonl")
        with open(journal, encoding="utf-8") as f:
            body = f.read()
        with open(bad, "w", encoding="utf-8") as f:
            f.write('{"role":"user","content":"a different opening"}\n' + body)
        with open(journal + ".kv", "rb") as f:
            with open(bad + ".kv", "wb") as g:
                g.write(f.read())
        rc, out = run_chat(
            model, logs, conf,
            f"/resume {bad}\n/exit\n")
        check(rc == 0, f"mismatch run exits 0 (got {rc})")
        check("[resumed" in out and ", snapshot" not in out,
              "a changed journal falls back to prefill")
        check(not os.path.exists(bad + ".kv"),
              "stale snapshot is removed after a mismatch")

        # Throttled saves: with a large interval only the first two turns save;
        # the third is written by the exit flush, so /resume has no tail left.
        logs2 = os.path.join(td, "logs-exit")
        rc, out = run_chat(
            model, logs2, conf,
            "Say OK.\nSay OK.\nSay OK.\n/exit\n",
            extra_env={"KLLM_CHAT_SNAP_EVERY": "50"}, timeout=480)
        check(rc == 0, f"throttled run exits 0 (got {rc})")
        js = [f for f in os.listdir(logs2) if f.endswith(".jsonl")] \
            if os.path.isdir(logs2) else []
        check(len(js) == 1, f"throttled run writes one journal (got {len(js)})")
        if len(js) == 1:
            j2 = os.path.join(logs2, js[0])
            check(os.path.exists(j2 + ".kv"), "exit flush wrote the snapshot")
            rc, out = run_chat(
                model, logs2, conf, f"/resume {j2}\n/exit\n")
            line = next((l for l in out.splitlines() if "[resumed" in l), "")
            check(line.endswith("snapshot]"),
                  "exit-flushed snapshot needs no tail prefill")

        # KLLM_CHAT_SNAP=0 is the documented off switch: journal only.
        logs3 = os.path.join(td, "logs-off")
        rc, out = run_chat(
            model, logs3, conf, "Say OK.\n/exit\n",
            extra_env={"KLLM_CHAT_SNAP": "0"})
        js = [f for f in os.listdir(logs3) if f.endswith(".jsonl")] \
            if os.path.isdir(logs3) else []
        check(rc == 0 and len(js) == 1, "snap=0 run writes a journal")
        if len(js) == 1:
            j3 = os.path.join(logs3, js[0])
            check(not os.path.exists(j3 + ".kv"),
                  "snap=0 writes no snapshot")
            rc, out = run_chat(
                model, logs3, conf, f"/resume {j3}\n/exit\n")
            check("[resumed" in out and ", snapshot" not in out,
                  "snap=0 journal still resumes by prefill")

        # Retention: /sessions clean removes whole old sessions, but only
        # after confirmation and never the journal this process has open.
        import time
        logs4 = os.path.join(td, "logs-ret")
        os.makedirs(logs4, exist_ok=True)
        now = time.time()

        def fake(name, age_days):
            p = os.path.join(logs4, name)
            with open(p, "w", encoding="utf-8") as f:
                f.write('{"role":"user","content":"old session"}\n')
            with open(p + ".kv", "wb") as f:
                f.write(b"x" * 4096)
            with open(p + ".meta", "w", encoding="utf-8") as f:
                f.write("version=x\nmodel=/m/x.gguf\nctx=2048\n")
            for q in (p, p + ".kv", p + ".meta"):
                os.utime(q, (now - age_days * 86400,) * 2)
            return p

        old = fake("chat-20260101-000000-1.jsonl", 40)
        fresh = fake("chat-20260102-000000-2.jsonl", 2)
        rc, out = run_chat(model, logs4, conf, "/sessions clean 30\n/exit\n")
        check(rc == 0 and "to remove" in out, "clean previews old sessions")
        check(os.path.basename(old) in out, "clean preview names the session")
        check(os.path.exists(old + ".kv"), "clean preview deletes nothing")
        rc, out = run_chat(
            model, logs4, conf, "/sessions clean 30 yes\n/exit\n")
        check(rc == 0 and "removed 1" in out, "clean yes removes one session")
        check(not os.path.exists(old) and not os.path.exists(old + ".kv") and
              not os.path.exists(old + ".meta"), "clean removes kv and meta too")
        check(os.path.exists(fresh + ".kv"), "clean keeps recent sessions")

    print(f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
