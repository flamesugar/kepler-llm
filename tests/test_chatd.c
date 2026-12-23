// test_chatd.c — persistent chatd service: protocol/client helpers, CLI
// validation, lifecycle (start/status/ask/stop/restart/resume), serialized
// turns with responsive ping/status/stop while a turn runs, graceful shutdown,
// and systemd READY/WATCHDOG/STOPPING notifications. No model file is needed:
// a tiny Python SSE gateway serves cloud://test-a.
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE 1
#include "chatd_proto.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static int fails;
static void ok(int cond, const char *what) {
    printf("%-70s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static void sleep_ms(long ms) {
    struct timespec ts = { ms / 1000, (ms % 1000) * 1000000L };
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
}

static long long mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static const char *tmpdir(void) {
    const char *t = getenv("TMPDIR");
    return t && *t ? t : "/tmp";
}

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = n > 0 ? fread(buf, 1, (size_t)n, f) : 0;
    fclose(f);
    buf[got] = 0;
    return buf;
}

static int write_file(const char *path, const char *data) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t n = strlen(data);
    int good = fwrite(data, 1, n, f) == n;
    if (fclose(f) != 0) good = 0;
    return good ? 0 : -1;
}

static int count_lines(const char *text) {
    if (!text) return 0;
    int n = 0;
    for (const char *p = text; *p; p++)
        if (*p == '\n') n++;
    return n;
}

static int count_substr(const char *text, const char *needle) {
    if (!text || !needle || !*needle) return 0;
    int n = 0;
    for (const char *p = text; (p = strstr(p, needle)); p += strlen(needle)) n++;
    return n;
}

static char *run_capture(int *rc, int merge_err, const char *fmt, ...) {
    char cmd[16384];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(cmd, sizeof cmd, fmt, ap);
    va_end(ap);
    char tp[PATH_MAX];
    snprintf(tp, sizeof tp, "%s/kchatd-cmd-XXXXXX", tmpdir());
    int fd = mkstemp(tp);
    if (fd < 0) return NULL;
    close(fd);
    char full[17000];
    snprintf(full, sizeof full, "%s >%s %s", cmd, tp,
             merge_err ? "2>&1" : "2>/dev/null");
    int st = system(full);
    if (rc) *rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    char *out = slurp(tp);
    unlink(tp);
    return out;
}

static char *raw_call(const char *sock, const char *req, int timeout_ms) {
    char *reply = NULL;
    char err[512] = "";
    if (chatd_client_call(sock, req, timeout_ms, &reply, err, sizeof err) != 0)
        return NULL;
    return reply;
}

static pid_t spawn_child(const char *bin, char *const argv[],
                         const char *outpath) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        setsid();
        int nullfd = open("/dev/null", O_RDONLY);
        if (nullfd >= 0) {
            dup2(nullfd, STDIN_FILENO);
            if (nullfd > 2) close(nullfd);
        }
        int outfd = open(outpath, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (outfd >= 0) {
            dup2(outfd, STDOUT_FILENO);
            dup2(outfd, STDERR_FILENO);
            if (outfd > 2) close(outfd);
        }
        execv(bin, argv);
        _exit(127);
    }
    return pid;
}

static int wait_timeout(pid_t pid, int timeout_ms, int *status_out) {
    int st = 0;
    long long end = mono_ms() + timeout_ms;
    for (;;) {
        pid_t w = waitpid(pid, &st, WNOHANG);
        if (w == pid) {
            if (status_out) *status_out = st;
            return 0;
        }
        if (w < 0 && errno != EINTR) return -1;
        if (mono_ms() >= end) {
            kill(pid, SIGKILL);
            waitpid(pid, &st, 0);
            return -1;
        }
        sleep_ms(20);
    }
}

static int process_gone(long long pid) {
    if (pid <= 1) return 1;
    return kill((pid_t)pid, 0) != 0 && errno == ESRCH;
}

// ---- python fake gateway --------------------------------------------------

static const char *GW_SCRIPT =
    "import http.server, json, sys, time, threading\n"
    "portfile = sys.argv[1]\n"
    "logfile = sys.argv[2] if len(sys.argv) > 2 else ''\n"
    "class H(http.server.BaseHTTPRequestHandler):\n"
    "    protocol_version = 'HTTP/1.1'\n"
    "    def do_GET(self):\n"
    "        if self.path.endswith('/models'):\n"
    "            b = json.dumps({'data': [{'id': 'test-a'}]}).encode()\n"
    "            self.send_response(200)\n"
    "            self.send_header('Content-Type', 'application/json')\n"
    "            self.send_header('Content-Length', str(len(b)))\n"
    "            self.end_headers()\n"
    "            self.wfile.write(b)\n"
    "        else:\n"
    "            self.send_response(404)\n"
    "            self.send_header('Content-Length', '0')\n"
    "            self.end_headers()\n"
    "    def do_POST(self):\n"
    "        n = int(self.headers.get('Content-Length', '0') or 0)\n"
    "        body = self.rfile.read(n) if n else b''\n"
    "        if logfile:\n"
    "            try:\n"
    "                open(logfile, 'wb').write(body)\n"
    "            except Exception:\n"
    "                pass\n"
    "        try:\n"
    "            req = json.loads(body or b'{}')\n"
    "        except Exception:\n"
    "            req = {}\n"
    "        msgs = req.get('messages') or []\n"
    "        last = str(msgs[-1].get('content', '')) if msgs else ''\n"
    "        delay = 0.0\n"
    "        for w in last.split():\n"
    "            if w.startswith('SLEEP='):\n"
    "                try:\n"
    "                    delay = float(w[6:])\n"
    "                except ValueError:\n"
    "                    delay = 0.0\n"
    "        if delay > 0:\n"
    "            time.sleep(delay)\n"
    "        ev = {'choices': [{'delta': {'content': 'Reply: hello'},\n"
    "                           'finish_reason': 'stop'}]}\n"
    "        data = (b'data: ' + json.dumps(ev).encode() + b'\\n\\n'\n"
    "                b'data: [DONE]\\n\\n')\n"
    "        try:\n"
    "            self.send_response(200)\n"
    "            self.send_header('Content-Type', 'text/event-stream')\n"
    "            self.send_header('Content-Length', str(len(data)))\n"
    "            self.end_headers()\n"
    "            self.wfile.write(data)\n"
    "            self.wfile.flush()\n"
    "        except (BrokenPipeError, ConnectionResetError):\n"
    "            pass\n"
    "    def log_message(self, *a):\n"
    "        pass\n"
    "s = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)\n"
    "s.daemon_threads = True\n"
    "open(portfile, 'w').write(str(s.server_address[1]))\n"
    "s.serve_forever()\n";

static pid_t start_gateway(const char *root, int *port_out) {
    char script[PATH_MAX], portfile[PATH_MAX], pidfile[PATH_MAX], gwlog[PATH_MAX];
    char reqlog[PATH_MAX];
    snprintf(script, sizeof script, "%s/gw.py", root);
    snprintf(portfile, sizeof portfile, "%s/port", root);
    snprintf(pidfile, sizeof pidfile, "%s/gw.pid", root);
    snprintf(gwlog, sizeof gwlog, "%s/gw.log", root);
    snprintf(reqlog, sizeof reqlog, "%s/gw.req", root);
    if (write_file(script, GW_SCRIPT) != 0) return -1;
    char cmd[PATH_MAX * 6];
    snprintf(cmd, sizeof cmd,
             "python3 %s %s %s >%s 2>&1 & echo $! > %s",
             script, portfile, reqlog, gwlog, pidfile);
    if (system(cmd) != 0) return -1;
    int port = 0;
    for (int i = 0; i < 100 && !port; i++) {
        FILE *f = fopen(portfile, "r");
        if (f) {
            if (fscanf(f, "%d", &port) != 1) port = 0;
            fclose(f);
        }
        if (!port) sleep_ms(50);
    }
    *port_out = port;
    char *p = slurp(pidfile);
    pid_t pid = p ? (pid_t)atol(p) : 0;
    free(p);
    if (!port || pid <= 0) {
        if (pid > 0) kill(pid, SIGTERM);
        return -1;
    }
    return pid;
}

// ---- protocol helper unit tests -------------------------------------------

static void test_protocol_helpers(void) {
    char buf[PATH_MAX];

    setenv("KEPLER_CHATD_SOCKET", "/from/env.sock", 1);
    setenv("XDG_RUNTIME_DIR", "/run/user/123", 1);
    ok(chatd_default_socket("/explicit.sock", buf, sizeof buf) == 0 &&
       !strcmp(buf, "/explicit.sock"), "default socket: explicit path wins");
    unsetenv("KEPLER_CHATD_SOCKET");
    ok(chatd_default_socket(NULL, buf, sizeof buf) == 0 &&
       !strcmp(buf, "/run/user/123/kepler/chatd.sock"),
       "default socket: XDG_RUNTIME_DIR/kepler/chatd.sock");
    unsetenv("XDG_RUNTIME_DIR");
    char expect[PATH_MAX];
    snprintf(expect, sizeof expect, "/tmp/kepler-chatd-%lu.sock",
             (unsigned long)getuid());
    ok(chatd_default_socket(NULL, buf, sizeof buf) == 0 && !strcmp(buf, expect),
       "default socket: /tmp/kepler-chatd-<uid>.sock fallback");
    ok(chatd_default_socket("/too-long", buf, 4) != 0,
       "default socket: rejects a buffer that is too small");

    char *r = chatd_req_ask("hi \"x\"\nмир", "plan", 7, 1);
    ok(r && strstr(r, "\"op\":\"ask\"") && strstr(r, "\"text\":\"hi \\\"x\\\"\\nмир\"") &&
       strstr(r, "\"mode\":\"plan\"") && strstr(r, "\"max_steps\":7") &&
       strstr(r, "\"speak\":true") && r[strlen(r) - 1] == '\n',
       "req_ask quotes text/mode and encodes options");
    free(r);
    r = chatd_req_ask("plain", NULL, -1, 0);
    ok(r && strstr(r, "\"speak\":false") && !strstr(r, "\"mode\"") &&
       !strstr(r, "\"max_steps\""), "req_ask omits unset options");
    free(r);
    r = chatd_req_speak("say \"this\"");
    ok(r && strstr(r, "\"op\":\"speak\"") &&
       strstr(r, "\"text\":\"say \\\"this\\\"\""), "req_speak escapes text");
    free(r);
    r = chatd_req_voice(1, "Джарвис");
    ok(r && strstr(r, "\"enable\":true") && strstr(r, "\"wake_word\":\"Джарвис\""),
       "req_voice encodes enable and wake word");
    free(r);
    r = chatd_req_voice(0, NULL);
    ok(r && strstr(r, "\"enable\":false") && !strstr(r, "wake_word"),
       "req_voice omits empty wake word");
    free(r);
    r = chatd_req_simple("status");
    ok(r && !strcmp(r, "{\"op\":\"status\"}\n"), "req_simple builds op line");
    free(r);

    const char *j = "{\"ok\":true,\"s\":\"a\\\"b\",\"n\":42,\"f\":1.5,"
                    "\"t\":true,\"z\":false,\"u\":\"привет\"}";
    char *s = chatd_reply_str(j, "s");
    ok(chatd_reply_bool(j, "ok", 0) == 1 && chatd_reply_bool(j, "t", 0) == 1 &&
       chatd_reply_bool(j, "z", 1) == 0 && chatd_reply_bool(j, "missing", 7) == 7,
       "reply_bool parses booleans and defaults");
    ok(s && !strcmp(s, "a\"b"), "reply_str unescapes strings");
    free(s);
    s = chatd_reply_str(j, "u");
    ok(s && !strcmp(s, "привет"), "reply_str keeps UTF-8");
    free(s);
    ok(chatd_reply_ll(j, "n", -1) == 42 &&
       chatd_reply_ll(j, "missing", -1) == -1, "reply_ll parses numbers");
    double d = chatd_reply_double(j, "f", 0.0);
    ok(d > 1.49 && d < 1.51 && chatd_reply_str(j, "missing") == NULL,
       "reply_double parses floats; missing string is NULL");

    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0) {
        ChatdLineReader rd;
        chatd_reader_init(&rd);
        const char *msgs = "one\ntwo\r\n";
        ssize_t w = write(sv[1], msgs, strlen(msgs));
        (void)w;
        char *line = NULL;
        int rr = chatd_read_line(sv[0], &rd, &line, 200, NULL, 0);
        ok(rr == 1 && line && !strcmp(line, "one"), "read_line reads first buffered line");
        free(line);
        line = NULL;
        rr = chatd_read_line(sv[0], &rd, &line, 200, NULL, 0);
        ok(rr == 1 && line && !strcmp(line, "two"), "read_line strips CR before LF");
        free(line);
        rr = chatd_read_line(sv[0], &rd, &line, 20, NULL, 0);
        ok(rr == -3, "read_line reports timeout on an idle socket");
        w = write(sv[1], "partial", 7);
        (void)w;
        close(sv[1]);
        rr = chatd_read_line(sv[0], &rd, &line, 200, NULL, 0);
        ok(rr == -1, "read_line fails when the peer closes mid-line");
        chatd_reader_free(&rd);
        close(sv[0]);
    } else {
        ok(0, "socketpair for read_line");
    }
    int fd = socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    if (fd == 0) {
        close(sv[1]);
        ChatdLineReader rd;
        chatd_reader_init(&rd);
        char *line = NULL;
        int rr = chatd_read_line(sv[0], &rd, &line, 200, NULL, 0);
        ok(rr == 0, "read_line reports a clean EOF");
        chatd_reader_free(&rd);
        close(sv[0]);
    }
    char err[256] = "";
    ok(chatd_connect_unix("/tmp/kchatd-no-such-sock-xyz", 100, err, sizeof err) < 0 &&
       err[0] != 0 && strstr(err, "connect"), "connect reports a missing socket");
}

// ---- chat flag validation without a model ---------------------------------

static void test_chat_flags(const char *chat) {
    int rc = 0;
    char *out = run_capture(&rc, 1, "%s --socket /tmp/x.sock -p hi", chat);
    ok(rc != 0 && out && strstr(out, "--socket requires --daemon"),
       "chat: --socket without --daemon is rejected");
    free(out);

    out = run_capture(&rc, 1, "%s --daemon --repl -m cloud://test-a", chat);
    ok(rc != 0 && out && strstr(out, "--daemon cannot be combined"),
       "chat: --daemon rejects REPL/one-shot/format/mic flags");
    free(out);

    out = run_capture(&rc, 1, "%s --daemon -m cloud://test-a --format json", chat);
    ok(rc != 0 && out && strstr(out, "--daemon cannot be combined"),
       "chat: --daemon rejects --format json");
    free(out);

    out = run_capture(&rc, 1, "%s --daemon", chat);
    ok(rc != 0 && out && strstr(out, "--daemon needs a model"),
       "chat: --daemon requires a model");
    free(out);

    out = run_capture(&rc, 1, "%s --daemon --socket bad -m /nonexistent/m.gguf", chat);
    ok(rc != 0 && out &&
       (strstr(out, "failed to load model") || strstr(out, "cannot open file") ||
        strstr(out, "no such file")),
       "chat: --daemon with a missing model fails before serving");
    free(out);
}

static void test_cli_errors(const char *kepler, const char *sock) {
    int rc = 0;
    char *out = run_capture(&rc, 1, "%s chatd bogus", kepler);
    ok(rc != 0 && out && strstr(out, "unknown command bogus"),
       "chatd CLI: unknown subcommand fails");
    free(out);

    out = run_capture(&rc, 0, "%s --json chatd bogus", kepler);
    ok(rc != 0 && out && strstr(out, "\"ok\":false") &&
       strstr(out, "\"error\":\"unknown command bogus\""),
       "chatd CLI: --json reports errors as a JSON object");
    free(out);

    out = run_capture(&rc, 1, "%s chatd start --ctx nope --socket %s", kepler, sock);
    ok(rc != 0 && out && strstr(out, "--ctx needs a positive integer"),
       "chatd CLI: invalid --ctx is rejected");
    free(out);

    out = run_capture(&rc, 1, "%s chatd start --model /no/such/model.gguf --socket %s",
                      kepler, sock);
    ok(rc != 0 && out && strstr(out, "no such file"),
       "chatd CLI: missing local model is rejected before spawning");
    free(out);

    out = run_capture(&rc, 1, "%s chatd voice --socket %s", kepler, sock);
    ok(rc != 0 && out && strstr(out, "voice needs on or off"),
       "chatd CLI: voice without state is rejected");
    free(out);

    out = run_capture(&rc, 1, "%s chatd speak --socket %s", kepler, sock);
    ok(rc != 0 && out && strstr(out, "speak needs text"),
       "chatd CLI: speak without text is rejected");
    free(out);

    out = run_capture(&rc, 0, "%s --json chatd stop --socket %s", kepler, sock);
    ok(rc == 0 && out && strstr(out, "\"ok\":true") &&
       strstr(out, "\"stopped\":false") && strstr(out, "\"was_running\":false") &&
       strstr(out, "\"running\":false"),
       "chatd CLI: stop when not running reports stopped=false");
    free(out);

    out = run_capture(&rc, 0, "%s --json chatd status --socket %s", kepler, sock);
    ok(rc != 0 && out && strstr(out, "\"ok\":false") &&
       strstr(out, "\"error\":\"connect "),
       "chatd CLI: status on a missing socket reports a JSON error");
    free(out);

    out = run_capture(&rc, 0, "%s --json chatd ask --socket %s hi", kepler, sock);
    ok(rc != 0 && out && strstr(out, "\"ok\":false") && strstr(out, "\"error\":\"connect "),
       "chatd CLI: ask on a missing socket reports a JSON error");
    free(out);
}

// ---- daemon lifecycle -----------------------------------------------------

static void test_protocol_errors(const char *sock) {
    char *r = raw_call(sock, "{\"op\":\"bogus\"}\n", 2000);
    ok(r && !chatd_reply_bool(r, "ok", 1) &&
       strstr(r, "\"error\":\"unknown op\""), "daemon: unknown op is rejected");
    free(r);

    r = raw_call(sock, "{bad json\n", 2000);
    ok(r && !chatd_reply_bool(r, "ok", 1) &&
       strstr(r, "\"error\":\"malformed JSON\""), "daemon: malformed JSON is rejected");
    free(r);

    r = raw_call(sock, "{\"x\":1}\n", 2000);
    ok(r && !chatd_reply_bool(r, "ok", 1) &&
       strstr(r, "\"error\":\"missing op\""), "daemon: missing op is rejected");
    free(r);

    r = raw_call(sock, "{\"op\":123}\n", 2000);
    ok(r && !chatd_reply_bool(r, "ok", 1) &&
       strstr(r, "\"error\":\"op must be a string\""),
       "daemon: non-string op is rejected");
    free(r);

    char *q = chatd_req_ask("", NULL, -1, -1);
    r = q ? raw_call(sock, q, 2000) : NULL;
    ok(r && !chatd_reply_bool(r, "ok", 1) && strstr(r, "\"error\":\"empty text\""),
       "daemon: ask with empty text is rejected");
    free(q);
    free(r);

    q = chatd_req_ask("hi", "bogus", -1, -1);
    r = q ? raw_call(sock, q, 2000) : NULL;
    ok(r && !chatd_reply_bool(r, "ok", 1) && strstr(r, "\"error\":\"unknown mode\""),
       "daemon: ask with unknown mode is rejected");
    free(q);
    free(r);

    r = raw_call(sock, "{\"op\":\"ask\",\"text\":\"hi\",\"max_steps\":-5}\n", 2000);
    ok(r && !chatd_reply_bool(r, "ok", 1) && strstr(r, "\"error\":\"bad max_steps\""),
       "daemon: ask with negative max_steps is rejected");
    free(r);

    r = raw_call(sock, "{\"op\":\"ask\",\"text\":\"hi\",\"speak\":\"yes\"}\n", 2000);
    ok(r && !chatd_reply_bool(r, "ok", 1) &&
       strstr(r, "\"error\":\"speak must be boolean\""),
       "daemon: ask with non-boolean speak is rejected");
    free(r);

    q = chatd_req_speak("");
    r = q ? raw_call(sock, q, 2000) : NULL;
    ok(r && !chatd_reply_bool(r, "ok", 1) && strstr(r, "\"error\":\"empty text\""),
       "daemon: speak with empty text is rejected");
    free(q);
    free(r);

    r = raw_call(sock, "{\"op\":\"voice\"}\n", 2000);
    ok(r && !chatd_reply_bool(r, "ok", 1) &&
       strstr(r, "\"error\":\"voice needs enable boolean\""),
       "daemon: voice without enable is rejected");
    free(r);

    r = raw_call(sock, "{\"op\":\"voice\",\"enable\":\"yes\"}\n", 2000);
    ok(r && !chatd_reply_bool(r, "ok", 1) &&
       strstr(r, "\"error\":\"enable must be boolean\""),
       "daemon: voice with non-boolean enable is rejected");
    free(r);

    char bigwake[140];
    memset(bigwake, 'x', sizeof bigwake - 1);
    bigwake[sizeof bigwake - 1] = 0;
    char req[512];
    snprintf(req, sizeof req, "{\"op\":\"voice\",\"enable\":false,\"wake_word\":\"%s\"}\n",
             bigwake);
    r = raw_call(sock, req, 2000);
    ok(r && !chatd_reply_bool(r, "ok", 1) &&
       strstr(r, "\"error\":\"wake word too long\""),
       "daemon: overly long wake word is rejected");
    free(r);

    q = chatd_req_voice(0, NULL);
    r = q ? raw_call(sock, q, 2000) : NULL;
    ok(r && chatd_reply_bool(r, "ok", 0) && !chatd_reply_bool(r, "voice", 1),
       "daemon: voice off succeeds and reports voice=false");
    free(q);
    free(r);
}

int main(void) {
    setenv("LC_ALL", "C", 1);
    const char *chat = getenv("KLLM_CHAT_BIN");
    if (!chat) chat = "./tools/chat";
    const char *kepler = getenv("KLLM_KEPLER_BIN");
    if (!kepler) kepler = "./tools/kepler";
    static char chat_abs[PATH_MAX], kepler_abs[PATH_MAX];
    if (realpath(chat, chat_abs)) chat = chat_abs;
    if (realpath(kepler, kepler_abs)) kepler = kepler_abs;

    test_protocol_helpers();

    char root[] = "/tmp/kchatd-XXXXXX";
    if (!mkdtemp(root)) {
        ok(0, "create isolated temp dir");
        return 1;
    }
    char home[PATH_MAX], cfg[PATH_MAX], data[PATH_MAX], rt[PATH_MAX];
    char nosock[PATH_MAX], chatconf[PATH_MAX], sysconf[PATH_MAX], ofm[PATH_MAX];
    snprintf(home, sizeof home, "%s/home", root);
    snprintf(cfg, sizeof cfg, "%s/cfg", root);
    snprintf(data, sizeof data, "%s/data", root);
    snprintf(rt, sizeof rt, "%s/rt", root);
    snprintf(nosock, sizeof nosock, "%s/no-such.sock", root);
    snprintf(chatconf, sizeof chatconf, "%s/no-chat.conf", root);
    snprintf(sysconf, sizeof sysconf, "%s/no-sys.conf", root);
    snprintf(ofm, sizeof ofm, "%s/data ofm", root);
    mkdir(home, 0700);
    mkdir(cfg, 0700);
    mkdir(data, 0700);
    mkdir(rt, 0700);

    setenv("HOME", root, 1);
    setenv("XDG_CONFIG_HOME", cfg, 1);
    setenv("XDG_DATA_HOME", data, 1);
    setenv("XDG_RUNTIME_DIR", rt, 1);
    setenv("OFM_DATA", data, 1);
    setenv("KLLM_CHAT_CONFIG", chatconf, 1);
    setenv("KLLM_CHAT_SYS_CONFIG", sysconf, 1);
    setenv("KEPLER_CONFIG", chatconf, 1);
    setenv("KEPLER_CLOUD_KEY", "test", 1);
    unsetenv("KEPLER_CHATD_SOCKET");
    unsetenv("KLLM_MODEL");
    unsetenv("KLLM_TEST_MODEL");
    unsetenv("NOTIFY_SOCKET");
    unsetenv("WATCHDOG_USEC");
    unsetenv("KEPLER_SCHEDULE_SPEAK");

    test_chat_flags(chat);
    test_cli_errors(kepler, nosock);

    int port = 0;
    pid_t gw = start_gateway(root, &port);
    ok(gw > 0 && port > 0, "fake SSE cloud gateway starts");
    char cloud_url[256];
    snprintf(cloud_url, sizeof cloud_url, "http://127.0.0.1:%d/v1", port);
    setenv("KEPLER_CLOUD_URL", cloud_url, 1);

    // One headless cloud agent turn: the fake gateway records the request so
    // we can check the compact Qwen prompt, current-time placement and that
    // every agent tool is still declared to the OpenAI-compatible endpoint.
    {
        int rc = 0;
        char *agent_out = run_capture(&rc, 0,
            "KLLM_CHAT_CONFIG=%s KLLM_CHAT_SYS_CONFIG=%s %s -m cloud://test-a "
            "--mode agent -p 'agent compact prompt check' -n 1 --no-stats --format json",
            chatconf, sysconf, chat);
        ok(rc == 0 && agent_out && strstr(agent_out, "\"exit_code\":0") &&
           strstr(agent_out, "\"answer\":\"Reply: hello\""),
           "cloud agent prompt: headless turn succeeds against fake gateway");
        free(agent_out);
        char reqlog[PATH_MAX];
        snprintf(reqlog, sizeof reqlog, "%s/gw.req", root);
        char *body = slurp(reqlog);
        const char *lt = body ? strstr(body, "[Local time:") : NULL;
        const char *ut = body ? strstr(body, "agent compact prompt check") : NULL;
        ok(body && lt && ut && lt < ut,
           "cloud agent prompt: local-time note precedes the user question");
        ok(body &&
           strstr(body, "read_file(path,offset?:int,limit?:int): Read text/PDF lines (scanned pages OCR/vision).") &&
           strstr(body, "queue_add(prompt,mode?,in?:int,at?:int,max_steps?:int,attempts?:int,") &&
           !strstr(body, "You have access to the following functions") &&
           !strstr(body, "Read a UTF-8 text file"),
           "cloud agent prompt: compact English tool signatures, no verbose schemas");
        ok(body &&
           count_substr(body, "{\"type\":\"function\",\"function\":{\"name\":\"") == 45 &&
           strstr(body, "\"name\":\"read_file\"") &&
           strstr(body, "\"name\":\"queue_add\"") &&
           strstr(body, "\"name\":\"memory_extract\"") &&
           strstr(body, "\"name\":\"mouse\""),
           "cloud agent prompt: gateway declares read/shell plus all 43 compact tools");
        free(body);
    }

    char sock[PATH_MAX], journal[PATH_MAX], logpath[PATH_MAX];
    snprintf(sock, sizeof sock, "%s/run/nested/chatd.sock", root);
    snprintf(journal, sizeof journal, "%s/chatd.jsonl", root);
    snprintf(logpath, sizeof logpath, "%s.log", sock);

    // ---- lifecycle ----
    int rc = 0;
    char *out = run_capture(&rc, 0,
        "%s chatd start --socket %s --model cloud://test-a --journal %s --json",
        kepler, sock, journal);
    long long pid = out ? chatd_reply_ll(out, "pid", 0) : 0;
    ok(rc == 0 && out && strstr(out, "\"ok\":true") &&
       strstr(out, "\"started\":true") && strstr(out, "\"already_running\":false") == NULL &&
       pid > 1, "chatd start spawns the detached daemon and reports its pid");
    free(out);

    struct stat st;
    char sockdir[PATH_MAX];
    snprintf(sockdir, sizeof sockdir, "%s/run/nested", root);
    ok(stat(sock, &st) == 0 && S_ISSOCK(st.st_mode) &&
       (st.st_mode & 0777) == 0600, "control socket exists with mode 0600");
    ok(stat(sockdir, &st) == 0 && S_ISDIR(st.st_mode) &&
       (st.st_mode & 0777) == 0700, "socket parent directory is created 0700");
    char lockpath[PATH_MAX];
    snprintf(lockpath, sizeof lockpath, "%s.lock", sock);
    ok(stat(lockpath, &st) == 0 && st.st_size > 0 &&
       access(logpath, F_OK) == 0, "lock file holds the pid and log exists");

    out = run_capture(&rc, 0,
        "%s chatd start --socket %s --model cloud://test-a --journal %s --json",
        kepler, sock, journal);
    ok(rc == 0 && out && strstr(out, "\"already_running\":true") &&
       chatd_reply_ll(out, "pid", 0) == pid,
       "second chatd start is idempotent");
    free(out);

    out = run_capture(&rc, 0, "%s chatd ping --socket %s --json", kepler, sock);
    ok(rc == 0 && out && chatd_reply_bool(out, "ok", 0) &&
       chatd_reply_bool(out, "pong", 0) &&
       chatd_reply_ll(out, "pid", 0) == pid &&
       chatd_reply_ll(out, "version", 0) == CHATD_PROTO_VERSION,
       "chatd ping answers with pid and protocol version");
    free(out);

    out = run_capture(&rc, 0, "%s chatd ping --socket %s", kepler, sock);
    ok(rc == 0 && out && strstr(out, "chatd: pong (pid "), "chatd ping human output");
    free(out);

    out = run_capture(&rc, 0, "%s chatd status --socket %s --json", kepler, sock);
    ok(rc == 0 && out && chatd_reply_bool(out, "ok", 0) &&
       chatd_reply_bool(out, "ready", 0) && !chatd_reply_bool(out, "busy", 1) &&
       !chatd_reply_bool(out, "voice", 1) && !chatd_reply_bool(out, "listening", 1) &&
       !chatd_reply_bool(out, "speak_busy", 1) &&
       chatd_reply_ll(out, "pid", 0) == pid &&
       chatd_reply_ll(out, "queue", -1) == 0,
       "chatd status JSON reports pid/ready/idle/voice/queue");
    char *smodel = out ? chatd_reply_str(out, "model") : NULL;
    char *smode = out ? chatd_reply_str(out, "mode") : NULL;
    char *sjournal = out ? chatd_reply_str(out, "journal") : NULL;
    ok(smodel && !strcmp(smodel, "cloud://test-a") && smode && !strcmp(smode, "chat") &&
       sjournal && !strcmp(sjournal, journal) && chatd_reply_ll(out, "ctx", 0) > 0,
       "chatd status JSON carries model/mode/journal/ctx");
    free(smodel); free(smode); free(sjournal);
    free(out);

    out = run_capture(&rc, 0, "%s chatd status --socket %s", kepler, sock);
    ok(rc == 0 && out && strstr(out, "chatd: pid ") &&
       strstr(out, "model: cloud://test-a") && strstr(out, "mode: chat") &&
       strstr(out, "journal: ") && strstr(out, "voice: off"),
       "chatd status human output");
    free(out);

    test_protocol_errors(sock);

    // First real turn via `kepler ask` alias.
    out = run_capture(&rc, 0, "%s ask --socket %s --json 'hello daemon'", kepler, sock);
    char *answer = out ? chatd_reply_str(out, "answer") : NULL;
    char *spoken = out ? chatd_reply_str(out, "spoken_answer") : NULL;
    char *mode = out ? chatd_reply_str(out, "mode") : NULL;
    char *rjournal = out ? chatd_reply_str(out, "journal") : NULL;
    long long ptok1 = out ? chatd_reply_ll(out, "ptok", 0) : 0;
    long long gtok1 = out ? chatd_reply_ll(out, "gtok", 0) : 0;
    ok(rc == 0 && out && chatd_reply_bool(out, "ok", 0) && answer &&
       !strcmp(answer, "Reply: hello") && spoken && spoken[0] &&
       strstr(out, "\"actions\":[]") && mode && !strcmp(mode, "chat") &&
       ptok1 > 0 && gtok1 > 0 && strstr(out, "\"prefill_ms\":") &&
       strstr(out, "\"decode_ms\":") && strstr(out, "\"ttfb_ms\":") &&
       rjournal && !strcmp(rjournal, journal),
       "kepler ask returns answer/spoken_answer/actions/mode/stats/journal");
    free(answer); free(spoken); free(mode); free(rjournal);
    free(out);

    char *jtext = slurp(journal);
    int jlines = count_lines(jtext);
    ok(stat(journal, &st) == 0 && (st.st_mode & 0777) == 0600 &&
       jtext && strstr(jtext, "\"role\":\"user\"") &&
       strstr(jtext, "\"content\":\"hello daemon\"") &&
       strstr(jtext, "\"role\":\"assistant\"") &&
       strstr(jtext, "\"content\":\"Reply: hello\"") && jlines == 2,
       "journal is created 0600 with the user+assistant turn");
    free(jtext);

    // Escaping through the protocol: Cyrillic, quotes and newline survive.
    {
        char *req = chatd_req_ask("привет \"квота\"\nстрока", NULL, -1, -1);
        char *reply = req ? raw_call(sock, req, 5000) : NULL;
        ok(reply && chatd_reply_bool(reply, "ok", 0) &&
           strstr(reply, "\"answer\":\"Reply: hello\""),
           "raw ask with Cyrillic, quotes and newline succeeds");
        free(req);
        free(reply);
    }
    jtext = slurp(journal);
    ok(jtext && count_lines(jtext) == 4 && strstr(jtext, "привет") &&
       strstr(jtext, "квота") && strstr(jtext, "строка"),
       "journal records escaped UTF-8 text across turns");
    free(jtext);

    // Per-turn mode override does not stick to the daemon mode.
    {
        char *req = chatd_req_ask("plan step", "plan", 3, -1);
        char *reply = req ? raw_call(sock, req, 5000) : NULL;
        char *m = reply ? chatd_reply_str(reply, "mode") : NULL;
        ok(reply && chatd_reply_bool(reply, "ok", 0) && m && !strcmp(m, "plan"),
           "ask can override mode for a single turn");
        free(m);
        free(req);
        free(reply);
    }
    out = run_capture(&rc, 0, "%s chatd status --socket %s --json", kepler, sock);
    mode = out ? chatd_reply_str(out, "mode") : NULL;
    ok(rc == 0 && mode && !strcmp(mode, "chat"),
       "per-turn mode override leaves the daemon in chat mode");
    free(mode);
    free(out);

    out = run_capture(&rc, 0, "%s chatd ask --socket %s 'human output'", kepler, sock);
    ok(rc == 0 && out && !strcmp(out, "Reply: hello\n"),
       "chatd ask human output prints only the answer");
    free(out);

    out = run_capture(&rc, 0, "%s --json chatd voice off --socket %s", kepler, sock);
    ok(rc == 0 && out && chatd_reply_bool(out, "ok", 0) &&
       !chatd_reply_bool(out, "voice", 1), "chatd voice off succeeds");
    free(out);

    // Graceful stop removes socket/lock and stops the process.
    out = run_capture(&rc, 0, "%s chatd stop --socket %s --json", kepler, sock);
    ok(rc == 0 && out && chatd_reply_bool(out, "ok", 0) &&
       chatd_reply_bool(out, "stopped", 0) &&
       chatd_reply_bool(out, "was_running", 0) &&
       !chatd_reply_bool(out, "running", 1) &&
       chatd_reply_ll(out, "pid", 0) == pid,
       "chatd stop gracefully shuts the daemon down");
    free(out);
    for (int i = 0; i < 50 && kill((pid_t)pid, 0) == 0; i++) sleep_ms(20);
    ok(access(sock, F_OK) != 0 && access(lockpath, F_OK) != 0 &&
       process_gone(pid), "stop removes socket and lock and reaps the process");
    out = run_capture(&rc, 0, "%s chatd stop --socket %s --json", kepler, sock);
    ok(rc == 0 && out && strstr(out, "\"stopped\":false") &&
       strstr(out, "\"was_running\":false"),
       "stopping an already stopped service is a no-op");
    free(out);

    // Restart/resume with the same journal preserves history.
    int jlines_before = 0;
    jtext = slurp(journal);
    jlines_before = count_lines(jtext);
    free(jtext);
    out = run_capture(&rc, 0,
        "%s chatd start --socket %s --model cloud://test-a --journal %s --json",
        kepler, sock, journal);
    long long pid2 = out ? chatd_reply_ll(out, "pid", 0) : 0;
    ok(rc == 0 && out && chatd_reply_bool(out, "ok", 0) &&
       chatd_reply_bool(out, "started", 0) && pid2 > 1 && pid2 != pid,
       "chatd starts again after stop");
    free(out);
    char *dlog = slurp(logpath);
    ok(dlog && strstr(dlog, "resumed") && strstr(dlog, journal),
       "daemon log reports resuming the journal");
    free(dlog);
    out = run_capture(&rc, 0, "%s chatd ask --socket %s --json 'after resume'", kepler, sock);
    long long ptok2 = out ? chatd_reply_ll(out, "ptok", 0) : 0;
    ok(rc == 0 && out && chatd_reply_bool(out, "ok", 0) && ptok2 > ptok1,
       "resumed turn includes prior history (prompt tokens grow)");
    free(out);
    jtext = slurp(journal);
    ok(jtext && count_lines(jtext) == jlines_before + 2 &&
       strstr(jtext, "after resume"),
       "resumed turn appends to the same canonical journal");
    free(jtext);

    // ---- serialized turns, responsive control ops, stop and queued follow-up ----
    char slow_out[PATH_MAX], queued_out[PATH_MAX];
    snprintf(slow_out, sizeof slow_out, "%s/slow.out", root);
    snprintf(queued_out, sizeof queued_out, "%s/queued.out", root);
    size_t jlines_pre_slow = 0;
    (void)jlines_pre_slow;

    pid_t slow_pid = spawn_child(kepler, (char *const[]){
        (char *)kepler, "chatd", "ask", "--socket", sock, "--json",
        "SLEEP=4 slow turn", NULL }, slow_out);
    int busy_seen = 0;
    for (int i = 0; i < 60; i++) {
        out = run_capture(&rc, 0, "%s chatd status --socket %s --json", kepler, sock);
        int busy = out && chatd_reply_bool(out, "busy", 0);
        free(out);
        if (busy) { busy_seen = 1; break; }
        sleep_ms(50);
    }
    ok(slow_pid > 0 && busy_seen, "status reports busy while a slow turn runs");

    long long t0 = mono_ms();
    out = run_capture(&rc, 0, "%s chatd ping --socket %s --json", kepler, sock);
    long long elapsed = mono_ms() - t0;
    ok(rc == 0 && out && chatd_reply_bool(out, "pong", 0) && elapsed < 1500,
       "ping answers quickly while the turn thread is busy");
    free(out);

    pid_t q_pid = spawn_child(kepler, (char *const[]){
        (char *)kepler, "chatd", "ask", "--socket", sock, "--json",
        "queued turn", NULL }, queued_out);
    int queued_seen = 0;
    for (int i = 0; i < 40; i++) {
        out = run_capture(&rc, 0, "%s chatd status --socket %s --json", kepler, sock);
        long long qlen = out ? chatd_reply_ll(out, "queue", 0) : 0;
        int busy = out && chatd_reply_bool(out, "busy", 0);
        free(out);
        if (busy && qlen >= 1) { queued_seen = 1; break; }
        sleep_ms(30);
    }
    ok(queued_seen, "second ask is queued while the first turn is busy");

    {
        char *stopreq = chatd_req_simple("stop");
        char *stoprep = stopreq ? raw_call(sock, stopreq, 2000) : NULL;
        ok(stoprep && chatd_reply_bool(stoprep, "ok", 0) &&
           chatd_reply_bool(stoprep, "stopped", 0),
           "stop op interrupts the active slow turn");
        free(stopreq);
        free(stoprep);
    }
    int wst = 0;
    int wrc = wait_timeout(slow_pid, 8000, &wst);
    char *slow_text = slurp(slow_out);
    ok(wrc == 0 && WIFEXITED(wst) && WEXITSTATUS(wst) != 0 && slow_text &&
       strstr(slow_text, "\"ok\":false") && strstr(slow_text, "interrupted"),
       "interrupted ask finishes with an ok=false error");
    free(slow_text);

    wrc = wait_timeout(q_pid, 12000, &wst);
    char *qtext = slurp(queued_out);
    ok(wrc == 0 && WIFEXITED(wst) && WEXITSTATUS(wst) == 0 && qtext &&
       strstr(qtext, "\"ok\":true") && strstr(qtext, "\"answer\":\"Reply: hello\""),
       "queued ask runs after the interrupted turn and succeeds");
    free(qtext);

    // g_intr was cleared after stop: the next ask must not be interrupted.
    out = run_capture(&rc, 0, "%s --json chatd ask --socket %s 'after stop'", kepler, sock);
    ok(rc == 0 && out && chatd_reply_bool(out, "ok", 0) &&
       strstr(out, "\"answer\":\"Reply: hello\""),
       "turn after stop is not killed by a stale interrupt flag");
    free(out);

    out = run_capture(&rc, 0, "%s chatd status --socket %s --json", kepler, sock);
    ok(rc == 0 && out && !chatd_reply_bool(out, "busy", 1) &&
       chatd_reply_ll(out, "queue", -1) == 0 &&
       chatd_reply_ll(out, "turns", 0) > 0,
       "service returns to idle after interrupted/serialized turns");
    free(out);

    // Restart command stops the running daemon and starts a fresh one.
    out = run_capture(&rc, 0,
        "%s chatd restart --socket %s --model cloud://test-a --journal %s --json",
        kepler, sock, journal);
    long long pid3 = out ? chatd_reply_ll(out, "pid", 0) : 0;
    ok(rc == 0 && out && chatd_reply_bool(out, "ok", 0) &&
       chatd_reply_bool(out, "started", 0) && pid3 > 1 && pid3 != pid2,
       "chatd restart replaces the running daemon");
    free(out);
    out = run_capture(&rc, 0, "%s chatd stop --socket %s --json", kepler, sock);
    ok(rc == 0 && out && chatd_reply_bool(out, "stopped", 0), "final stop succeeds");
    free(out);
    for (int i = 0; i < 50 && kill((pid_t)pid3, 0) == 0; i++) sleep_ms(20);
    ok(process_gone(pid3), "restarted daemon exits cleanly on stop");

    // ---- systemd READY/WATCHDOG/STOPPING via direct `chat --daemon` ----
    {
        char sdsock[PATH_MAX], sdjournal[PATH_MAX], sdlog[PATH_MAX], nsock[PATH_MAX];
        snprintf(sdsock, sizeof sdsock, "%s/sd/chatd.sock", root);
        snprintf(sdjournal, sizeof sdjournal, "%s/sd.jsonl", root);
        snprintf(sdlog, sizeof sdlog, "%s/sd.log", root);
        snprintf(nsock, sizeof nsock, "%s/notify.sock", root);
        unlink(nsock);
        int nfd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
        struct sockaddr_un na;
        memset(&na, 0, sizeof na);
        na.sun_family = AF_UNIX;
        snprintf(na.sun_path, sizeof na.sun_path, "%s", nsock);
        int bound = nfd >= 0 && bind(nfd, (struct sockaddr *)&na, sizeof na) == 0;
        if (bound) {
            setenv("NOTIFY_SOCKET", nsock, 1);
            setenv("WATCHDOG_USEC", "400000", 1);
        }
        pid_t sdpid = bound ? spawn_child(chat, (char *const[]){
            (char *)chat, "--daemon", "--socket", sdsock,
            "--model", "cloud://test-a", "--session-journal", sdjournal,
            "--no-stats", NULL }, sdlog) : -1;
        int saw_ready = 0, saw_wdog = 0, saw_stopping = 0;
        long long deadline = mono_ms() + 6000;
        int shutdown_sent = 0;
        while (bound && sdpid > 0 && mono_ms() < deadline) {
            struct pollfd pfd = { nfd, POLLIN, 0 };
            int pr = poll(&pfd, 1, 100);
            if (pr > 0 && (pfd.revents & POLLIN)) {
                char nb[256];
                ssize_t n = recv(nfd, nb, sizeof nb - 1, 0);
                if (n > 0) {
                    nb[n] = 0;
                    if (strstr(nb, "READY=1")) saw_ready = 1;
                    if (strstr(nb, "WATCHDOG=1")) saw_wdog = 1;
                    if (strstr(nb, "STOPPING=1")) saw_stopping = 1;
                }
            }
            if (saw_ready && saw_wdog && !shutdown_sent) {
                char *ping = chatd_req_simple("ping");
                char *rep = ping ? raw_call(sdsock, ping, 1000) : NULL;
                char *sdreq = chatd_req_simple("shutdown");
                char *sdrep = sdreq ? raw_call(sdsock, sdreq, 2000) : NULL;
                if (rep && chatd_reply_bool(rep, "pong", 0) && sdrep &&
                    chatd_reply_bool(sdrep, "ok", 0) &&
                    chatd_reply_bool(sdrep, "shutdown", 0))
                    shutdown_sent = 1;
                free(ping); free(rep); free(sdreq); free(sdrep);
            }
            if (saw_stopping && shutdown_sent) break;
        }
        if (sdpid > 0) {
            int sst = 0;
            int wait = wait_timeout(sdpid, 5000, &sst);
            ok(bound && saw_ready && saw_wdog && shutdown_sent && saw_stopping &&
               wait == 0 && WIFEXITED(sst) && WEXITSTATUS(sst) == 0 &&
               access(sdsock, F_OK) != 0,
               "systemd notifications: READY=1, WATCHDOG=1, STOPPING=1 and exit 0");
        } else {
            ok(0, "systemd notifications: daemon spawned");
        }
        if (nfd >= 0) close(nfd);
        unlink(nsock);
        unsetenv("NOTIFY_SOCKET");
        unsetenv("WATCHDOG_USEC");
    }

    // Make sure nothing is left behind even if an assertion above failed.
    snprintf(lockpath, sizeof lockpath, "%s.lock", sock);
    if (access(sock, F_OK) == 0) {
        char *ping = chatd_req_simple("ping");
        char *rep = ping ? raw_call(sock, ping, 500) : NULL;
        long long left = rep ? chatd_reply_ll(rep, "pid", 0) : 0;
        char *sdreq = chatd_req_simple("shutdown");
        if (sdreq) {
            char *r2 = raw_call(sock, sdreq, 500);
            free(r2);
        }
        if (left > 1) kill((pid_t)left, SIGTERM);
        free(ping); free(rep); free(sdreq);
    }
    if (gw > 0) {
        kill(gw, SIGTERM);
        int gwst = 0;
        wait_timeout(gw, 2000, &gwst);
    }

    char rmcmd[PATH_MAX + 64];
    snprintf(rmcmd, sizeof rmcmd, "rm -rf '%s'", root);
    (void)system(rmcmd);

    printf("test_chatd: %d failure%s\n", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
