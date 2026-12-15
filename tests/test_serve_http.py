#!/usr/bin/env python3
"""HTTP robustness checks for tools/serve.

Starts the real server on a temporary port and throws malformed requests at
it: an unknown path, broken JSON, an oversized Content-Length, a body that
ends early, and finally a normal small generation. The last /api/version
request proves the accept loop survived all of it.

Needs a model, so it is a local check (CI skips it):

    KLLM_MODEL=/path/model.gguf make serve-test
    python3 tests/test_serve_http.py /path/model.gguf
"""
import base64
import json
import os
import struct
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
failures = 0


def check(cond, what):
    global failures
    print(f"{what:<58} {'OK' if cond else 'FAIL'}")
    if not cond:
        failures += 1


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def lib_version():
    """Read LIB_VERSION from the Makefile so a version bump does not break
    this check. Returns None when it cannot be read."""
    try:
        with open(os.path.join(ROOT, "Makefile"), encoding="utf-8") as f:
            for line in f:
                if line.startswith("LIB_VERSION"):
                    return line.split(":=", 1)[1].strip()
    except (OSError, IndexError):
        pass
    return None


def exchange(port, raw, timeout=10.0):
    """Send bytes, return (status, body) of the HTTP reply."""
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        s.sendall(raw)
        try:
            s.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        chunks = []
        while True:
            try:
                b = s.recv(65536)
            except socket.timeout:
                break
            if not b:
                break
            chunks.append(b)
    finally:
        s.close()
    data = b"".join(chunks)
    if not data:
        return 0, b""
    head, _, body = data.partition(b"\r\n\r\n")
    first = head.split(b"\r\n", 1)[0]
    try:
        status = int(first.split()[1])
    except (IndexError, ValueError):
        status = 0
    return status, body


def post(port, path, body, headers=""):
    if isinstance(body, str):
        body = body.encode()
    raw = (f"POST {path} HTTP/1.1\r\nHost: localhost\r\n"
           f"Content-Length: {len(body)}\r\n{headers}\r\n").encode() + body
    return exchange(port, raw)


def get(port, path):
    return exchange(port, f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode())


def dribble(port, prefix, chunk, seconds, interval=0.3):
    """Send one byte at a time; return seconds until the server closes."""
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    start = time.time()
    closed = None
    try:
        s.sendall(prefix)
        s.settimeout(0.25)
        while time.time() - start < seconds:
            try:
                s.sendall(chunk)
            except OSError:
                closed = time.time() - start
                break
            try:
                if s.recv(4096) == b"":
                    closed = time.time() - start
                    break
            except socket.timeout:
                pass
            except OSError:
                closed = time.time() - start
                break
            time.sleep(interval)
    finally:
        s.close()
    return closed


def wait_ready(port, proc, timeout=120.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("KLLM_MODEL")
    if not model or not os.path.exists(model):
        print("serve-test: no KLLM_MODEL, skipped")
        return 0

    # The model's basename is echoed by /api/tags, /api/show and /api/ps.
    # A quote and a backslash in it must come back as JSON, not break the body.
    td = tempfile.mkdtemp(prefix="kllm-serve-name-")
    weird = os.path.join(td, 'model-"q"\\x.gguf')
    os.symlink(os.path.abspath(model), weird)

    port = free_port()
    env = dict(os.environ, KLLM_HEADER_TIMEOUT="1", KLLM_BODY_TIMEOUT="2",
               KLLM_PREFIX_DIR="off", KLLM_QUEUE_MAX="2",
               KLLM_QUEUE_TIMEOUT="1")
    proc = subprocess.Popen(
        [os.path.join(ROOT, "tools", "serve"), "-m", weird,
         "--port", str(port), "--ctx", "256"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        if not wait_ready(port, proc):
            err = b""
            if proc.poll() is not None:
                err = proc.stderr.read()[-800:]
            print("serve-test: server did not start")
            if err:
                print(err.decode(errors="replace"))
            return 1

        status, body = get(port, "/api/version")
        check(status == 200 and b"version" in body, "GET /api/version is 200")
        want_ver = lib_version()
        try:
            got_ver = json.loads(body)["version"]
            check(bool(got_ver) and (want_ver is None or got_ver == want_ver),
                  "/api/version reports the build version")
        except (ValueError, KeyError, UnicodeDecodeError):
            check(False, "/api/version reports the build version")

        want = os.path.basename(weird)
        for path, field in (("/api/tags", "models"), ("/api/ps", "models"),
                            ("/api/show", None)):
            status, body = get(port, path)
            try:
                obj = json.loads(body)
                got = obj["model"] if field is None else obj[field][0]["name"]
                ok = status == 200 and got == want
            except (ValueError, KeyError, IndexError, UnicodeDecodeError):
                ok = False
            check(ok, f"{path} escapes a quoted model name")

        status, _ = get(port, "/definitely-not-here")
        check(status == 404, "unknown path is 404")

        status, body = post(port, "/api/generate", "{not json")
        check(status == 400, "broken JSON is 400")
        check(b"error" in body, "400 body names an error")

        status, body = post(port, "/v1/audio/transcriptions", '{"file":"x"}',
                            headers="Content-Type: application/json\r\n")
        check(status == 400 and b"multipart" in body.lower(),
              "transcription without multipart is 400")

        status, body = post(port, "/v1/audio/transcriptions", b"--x\r\n\r\n",
                            headers="Content-Type: multipart/form-data; boundary=x\r\n")
        check(status == 400, "multipart without a file part is 400")

        status, body = post(port, "/v1/audio/speech", '{"response_format":"wav"}')
        check(status == 400 and b"input" in body, "speech without input is 400")

        status, body = post(port, "/v1/audio/speech",
                            '{"input":"hi","response_format":"mp3"}')
        check(status == 400 and b"not supported" in body,
              "speech rejects mp3 explicitly instead of guessing")

        status, body = post(port, "/v1/audio/speech",
                            '{"input":"hi","speed":1.5}')
        check(status == 400 and b"speed" in body,
              "speech rejects speed instead of silently ignoring it")

        # Streaming takes the same validation path: a bad format is still a
        # 400 before anything starts writing audio into the response.
        status, body = post(port, "/v1/audio/speech",
                            '{"input":"hi","response_format":"mp3","stream":true}')
        check(status == 400 and b"not supported" in body,
              "streamed speech validates the format first")
        status, body = post(port, "/v1/audio/speech", '{"stream":true}')
        check(status == 400 and b"input" in body,
              "streamed speech without input is 400")

        raw = (b"POST /api/generate HTTP/1.1\r\nHost: localhost\r\n"
               b"Content-Length: 999999999\r\n\r\n")
        status, body = exchange(port, raw)
        check(status == 413, "oversized Content-Length is 413")

        raw = (b"POST /api/generate HTTP/1.1\r\nHost: localhost\r\n"
               b"Content-Length: 500\r\n\r\n{\"model\":")
        status, body = exchange(port, raw)
        check(status == 400, "body ending early is 400")

        req = json.dumps({
            "model": "test", "prompt": "Say hi", "stream": False,
            "options": {"num_predict": 2},
        })
        status, body = post(port, "/api/generate", req)
        check(status == 200, "small generation is 200")
        try:
            obj = json.loads(body.decode())
            check("response" in obj, "generation body has a response field")
        except (ValueError, UnicodeDecodeError):
            check(False, "generation body is JSON")

        # OpenAI-style input_audio: the server transcribes the part and puts
        # the text into the prompt. Silence is enough to exercise the path;
        # a missing ASR engine leaves a marker instead of failing the turn.
        pcm = b"\0\0" * 3200                    # 0.2 s, 16 kHz mono
        wav = (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " +
               struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) +
               b"data" + struct.pack("<I", len(pcm)) + pcm)
        req = json.dumps({
            "model": "test", "max_tokens": 1,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Say hi"},
                {"type": "input_audio", "input_audio": {
                    "data": base64.b64encode(wav).decode(), "format": "wav"}},
            ]}],
        })
        status, body = post(port, "/v1/chat/completions", req)
        try:
            ok = status == 200 and "choices" in json.loads(body.decode())
        except (ValueError, UnicodeDecodeError):
            ok = False
        check(ok, "input_audio in chat/completions is accepted")

        # Slowloris: a header or body dribbled byte by byte must still hit the
        # total deadline (1 s header, 2 s body), not pin the accept loop.
        # A silent connection (no bytes at all) must hit the same header
        # deadline; before this used to sit in a blocking read for 30 s.
        t0 = time.time()
        silent = socket.create_connection(("127.0.0.1", port), timeout=10)
        silent.settimeout(5.0)
        try:
            got = silent.recv(4096)
        except OSError:
            got = b"timeout"
        finally:
            silent.close()
        took = time.time() - t0
        check(got == b"" and took < 2.5,
              f"silent client is dropped at header timeout (took {took:.2f} s)")

        took = dribble(port, b"GET /api/version HTTP/1.1\r\nX-Pad: ", b"a", 4.0)
        check(took is not None and took < 3.0,
              f"slow header is dropped (took {took})")

        took = dribble(port, b"POST /api/version HTTP/1.1\r\nContent-Length: 200\r\n\r\n",
                       b"{", 6.0)
        check(took is not None and took < 5.0,
              f"slow body is dropped (took {took})")

        # Request queue: occupy the single worker with a slow body, then queue
        # one request (it must get a timeout 503 around 1 s) and overflow the
        # queue with a second one (it must get an immediate "full" 503).
        slow = threading.Thread(
            target=dribble,
            args=(port, b"POST /api/version HTTP/1.1\r\nContent-Length: 200\r\n\r\n",
                  b"{", 4.0),
            daemon=True)
        slow.start()
        time.sleep(0.25)
        t0 = time.time()
        results = [None, None]

        def queued_call(i):
            results[i] = get(port, "/api/version")

        q1 = threading.Thread(target=queued_call, args=(0,), daemon=True)
        q2 = threading.Thread(target=queued_call, args=(1,), daemon=True)
        q1.start()
        time.sleep(0.1)
        q2.start()
        time.sleep(0.1)
        status_full, body_full = get(port, "/api/version")
        check(status_full == 503 and b"full" in body_full,
              "queue overflow is rejected immediately with 503")
        q1.join(timeout=4.0)
        q2.join(timeout=4.0)
        took = time.time() - t0
        status_q, body_q = results[0] or (0, b"")
        check(status_q == 503 and b"timeout" in body_q,
              "queued request hits KLLM_QUEUE_TIMEOUT with 503")
        check(0.8 <= took <= 2.4, f"queued request times out promptly ({took:.2f} s)")
        slow.join(timeout=4.0)

        status, _ = get(port, "/api/version")
        check(status == 200, "server still answers after bad requests")
        check(proc.poll() is None, "server process is still alive")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        proc.stderr.close()
        shutil.rmtree(td, ignore_errors=True)

    print(f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
