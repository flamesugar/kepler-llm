// test_engine_cli — `kepler use/list/unload` and `kepler serve` management
// against the built CLI and resident engine. Uses an empty temp model dir and
// fake *.gguf files: only listing, default selection and the control API are
// exercised, no weights are loaded.
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-64s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

#pragma GCC diagnostic ignored "-Wunused-result"
static char *run(const char *cmd, int *rc) {
    char tmp[] = "/tmp/kengcli-XXXXXX";
    int fd = mkstemp(tmp);
    if (fd < 0) return NULL;
    close(fd);
    char full[1600];
    snprintf(full, sizeof full, "%s >%s 2>/dev/null", cmd, tmp);
    int r = system(full);
    *rc = WIFEXITED(r) ? WEXITSTATUS(r) : -1;
    FILE *f = fopen(tmp, "r");
    char *buf = NULL;
    if (f) {
        fseek(f, 0, SEEK_END);
        long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        buf = malloc((size_t)n + 1);
        if (buf && n > 0) fread(buf, 1, (size_t)n, f);
        if (buf) buf[n > 0 ? n : 0] = 0;
        fclose(f);
    }
    unlink(tmp);
    return buf;
}

static int free_port(void) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return 0;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    if (bind(s, (struct sockaddr *)&a, sizeof a)) { close(s); return 0; }
    socklen_t al = sizeof a;
    if (getsockname(s, (struct sockaddr *)&a, &al)) { close(s); return 0; }
    int port = ntohs(a.sin_port);
    close(s);
    return port;
}

static int notify_socket(const char *path) {
    int fd = socket(AF_UNIX, SOCK_DGRAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof sa.sun_path) { close(fd); return -1; }
    strcpy(sa.sun_path, path);
    unlink(path);
    if (bind(fd, (struct sockaddr *)&sa, sizeof sa)) { close(fd); return -1; }
    return fd;
}

static int notify_expect(int fd, const char *want, int timeout_ms) {
    struct pollfd pfd = { fd, POLLIN, 0 };
    if (poll(&pfd, 1, timeout_ms) <= 0) return 0;
    char buf[128];
    ssize_t n = recv(fd, buf, sizeof buf - 1, 0);
    if (n <= 0) return 0;
    buf[n] = 0;
    return strstr(buf, want) != NULL;
}

static void put(const char *path, const void *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    if (n) fwrite(data, 1, n, f);
    fclose(f);
}

static int connect_local(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((unsigned short)port);
    if (connect(fd, (struct sockaddr *)&a, sizeof a)) { close(fd); return -1; }
    return fd;
}

static int http_call(int port, const char *method, const char *path,
                     const char *body, char *out, size_t cap) {
    int fd = connect_local(port);
    if (fd < 0) return -1;
    char req[1024];
    size_t blen = body ? strlen(body) : 0;
    int n = snprintf(req, sizeof req,
                     "%s %s HTTP/1.1\r\nHost: x\r\n"
                     "Content-Type: application/json\r\nContent-Length: %zu\r\n"
                     "Connection: close\r\n\r\n%s",
                     method, path, blen, body ? body : "");
    if (n < 0 || n >= (int)sizeof req) { close(fd); return -1; }
    if (write(fd, req, (size_t)n) != n) { close(fd); return -1; }
    size_t got = 0;
    while (got + 1 < cap) {
        ssize_t r = read(fd, out + got, cap - 1 - got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    out[got] = 0;
    close(fd);
    return (int)got;
}

int main(void) {
    const char *bin = getenv("KLLM_DEBUG_BIN");
    if (!bin) bin = "./tools/kepler";
    char home[] = "/tmp/kengcli-home-XXXXXX";
    if (!mkdtemp(home)) { perror("mkdtemp"); return 1; }
    setenv("HOME", home, 1);
    unsetenv("XDG_CONFIG_HOME");
    unsetenv("XDG_DATA_HOME");
    unsetenv("XDG_CACHE_HOME");
    unsetenv("XDG_STATE_HOME");
    unsetenv("KEPLER_CONFIG");
    unsetenv("KLLM_MODEL");
    unsetenv("KLLM_CHAT_CONFIG");

    char models[600], a[700], b[700], conf[700];
    snprintf(models, sizeof models, "%s/models", home);
    mkdir(models, 0755);
    snprintf(a, sizeof a, "%s/model-a.gguf", models);
    snprintf(b, sizeof b, "%s/model-b.gguf", models);
    snprintf(conf, sizeof conf, "%s/.config/kepler/kepler.conf", home);
    unsigned char blob[4096];
    memset(blob, 0, sizeof blob);
    put(a, blob, 1024);
    put(b, blob, 2048);

    char cmd[1600];
    int rc = 0;

    snprintf(cmd, sizeof cmd, "%s serve status --json", bin);
    char *out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "\"engine\":\"stopped\""),
       "serve status reports a stopped engine");
    free(out);

    snprintf(cmd, sizeof cmd, "%s list --json", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "\"model-a\"") && strstr(out, "\"model-b\"") &&
       strstr(out, "\"selected\":false") && strstr(out, "\"loaded\":false"),
       "list --json lists models with selected/loaded flags");
    free(out);

    snprintf(cmd, sizeof cmd, "%s use model-a", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "selected model-a"),
       "use selects the default model");
    free(out);
    FILE *f = fopen(conf, "r");
    char cbuf[2048] = "";
    if (f) { fread(cbuf, 1, sizeof cbuf - 1, f); fclose(f); }
    ok(strstr(cbuf, "file = ") && strstr(cbuf, "model-a.gguf"),
       "use writes model.file into kepler.conf");

    snprintf(cmd, sizeof cmd, "%s list", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "* model-a") && strstr(out, "selected"),
       "list marks the selected model");
    free(out);

    snprintf(cmd, sizeof cmd, "%s use --json model-b", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "\"selected\"") && strstr(out, "model-b.gguf") &&
       strstr(out, "\"engine_updated\":false"),
       "use --json updates the selection without an engine");
    free(out);

    snprintf(cmd, sizeof cmd, "%s use no-such-model", bin);
    out = run(cmd, &rc);
    ok(rc != 0, "use rejects an unknown model");
    free(out);

    int port = free_port();
    ok(port > 0, "temporary port picked");
    snprintf(cmd, sizeof cmd, "%s serve start --port %d --idle 60", bin, port);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "engine started"),
       "serve start launches the engine");
    free(out);

    snprintf(cmd, sizeof cmd, "%s serve status --json", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "\"engine\":\"running\"") &&
       strstr(out, "\"state\":\"idle\"") && strstr(out, "\"default_name\":\"model-b\"") &&
       strstr(out, "\"pid\":") && !strstr(out, "\"pid\":0"),
       "serve status --json reports engine pid/state/default");
    free(out);

    snprintf(cmd, sizeof cmd, "%s serve status", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "running") && strstr(out, "state:") &&
       strstr(out, "default: model-b"),
       "serve status prints a human summary");
    free(out);

    char resp[4096];
    int hn = http_call(port, "GET", "/props", NULL, resp, sizeof resp);
    ok(hn > 0 && strstr(resp, "HTTP/1.1 200") && strstr(resp, "\"n_ctx\":") &&
       strstr(resp, "\"model_alias\":\"model-b\"") &&
       strstr(resp, "\"model_dir\":\"") &&
       strstr(resp, "\"model_path\":\"") && strstr(resp, "model-b.gguf"),
       "GET /props answers from the engine without loading the model");
    hn = http_call(port, "POST", "/tokenize",
                   "{\"model\":\"no-such-model\",\"content\":\"hi\"}",
                   resp, sizeof resp);
    ok(hn > 0 && strstr(resp, "HTTP/1.1 404") && strstr(resp, "not found"),
       "POST /tokenize rejects an unknown model");
    hn = http_call(port, "POST", "/api/kepler/load",
                   "{\"model\":\"no-such-model\"}",
                   resp, sizeof resp);
    ok(hn > 0 && strstr(resp, "HTTP/1.1 404") && strstr(resp, "not found"),
       "POST /api/kepler/load rejects an unknown model");
    hn = http_call(port, "POST", "/api/kepler/snapshot/load",
                   "{\"model\":\"no-such-model\",\"path\":\"/tmp/x.jsonl.kv\",\"ids\":[]}",
                   resp, sizeof resp);
    ok(hn > 0 && strstr(resp, "HTTP/1.1 404") && strstr(resp, "not found"),
       "snapshot load rejects an unknown model");
    hn = http_call(port, "POST", "/api/kepler/snapshot/save",
                   "{\"model\":\"no-such-model\",\"path\":\"/tmp/x.jsonl.kv\"}",
                   resp, sizeof resp);
    ok(hn > 0 && strstr(resp, "HTTP/1.1 404") && strstr(resp, "not found"),
       "snapshot save rejects an unknown model");

    snprintf(cmd, sizeof cmd, "%s use model-a", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && !strstr(out, "did not accept"),
       "use updates the running engine default");
    free(out);
    snprintf(cmd, sizeof cmd, "%s serve status --json", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "\"default_name\":\"model-a\""),
       "running engine sees the new default model");
    free(out);

    hn = http_call(port, "GET", "/props", NULL, resp, sizeof resp);
    ok(hn > 0 && strstr(resp, "\"model_alias\":\"model-a\""),
       "GET /props reflects the updated default model");

    // A stalled client must not block the control API: the engine serves each
    // connection in its own thread.
    int stall = connect_local(port);
    ok(stall >= 0, "open a stalled client connection");
    if (stall >= 0) {
        const char *partial = "GET /api/version HTTP/1.1\r\nHost: x\r\n";
        ssize_t w = write(stall, partial, strlen(partial));
        ok(w == (ssize_t)strlen(partial), "send an incomplete request header");
        snprintf(cmd, sizeof cmd, "timeout 5 %s serve status --json", bin);
        out = run(cmd, &rc);
        ok(rc == 0 && out && strstr(out, "\"engine\":\"running\""),
           "serve status answers while another client is stalled");
        free(out);
        close(stall);
    }

    snprintf(cmd, sizeof cmd, "%s unload", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "no model is loaded"),
       "unload with an idle engine reports nothing loaded");
    free(out);

    snprintf(cmd, sizeof cmd, "%s serve stop model-a", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "no model is loaded"),
       "serve stop <model> unloads a model (idle case succeeds)");
    free(out);

    snprintf(cmd, sizeof cmd, "%s serve start model-a", bin);
    out = run(cmd, &rc);
    ok(rc != 0, "serve start <model> reports a failed load with a fake GGUF");
    free(out);
    snprintf(cmd, sizeof cmd, "%s serve status --json", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "\"state\":\"idle\""),
       "engine stays up and idle after a failed model load");
    free(out);

    snprintf(cmd, sizeof cmd, "%s serve stop", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "stopped engine"),
       "serve stop stops the engine");
    free(out);

    snprintf(cmd, sizeof cmd, "%s serve status --json", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "\"engine\":\"stopped\""),
       "engine is stopped afterwards");
    free(out);

    snprintf(cmd, sizeof cmd, "%s unload", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "engine is not running"),
       "unload without an engine is a no-op");
    free(out);

    // `kepler serve start --foreground` is what the systemd unit execs: it
    // must report READY/STOPPING via NOTIFY_SOCKET and exit cleanly.
    char npath[700], regp[700];
    snprintf(npath, sizeof npath, "%s/notify.sock", home);
    snprintf(regp, sizeof regp, "%s/.local/share/kepler/engine.json", home);
    int nfd = notify_socket(npath);
    ok(nfd >= 0, "bind fake systemd NOTIFY_SOCKET");
    int fport = free_port();
    ok(fport > 0, "foreground port picked");
    if (nfd >= 0 && fport > 0) {
        pid_t fg = fork();
        if (fg == 0) {
            setenv("NOTIFY_SOCKET", npath, 1);
            char ps[16];
            snprintf(ps, sizeof ps, "%d", fport);
            execl(bin, bin, "serve", "start", "--foreground", "--port", ps,
                  (char *)NULL);
            _exit(127);
        }
        ok(fg > 0, "fork a foreground engine");
        ok(notify_expect(nfd, "READY=1", 5000),
           "foreground engine reports READY=1 to systemd");
        hn = http_call(fport, "GET", "/props", NULL, resp, sizeof resp);
        ok(hn > 0 && strstr(resp, "HTTP/1.1 200") &&
           strstr(resp, "\"model_alias\""),
           "foreground engine serves requests");
        if (fg > 0) {
            kill(fg, SIGTERM);
            ok(notify_expect(nfd, "STOPPING=1", 5000),
               "foreground engine reports STOPPING=1 on SIGTERM");
            int st = 0;
            waitpid(fg, &st, 0);
            ok(WIFEXITED(st) && WEXITSTATUS(st) == 0,
               "foreground engine exits cleanly on SIGTERM");
            ok(access(regp, F_OK) != 0,
               "foreground engine removes engine.json on exit");
            snprintf(cmd, sizeof cmd, "%s serve status --json", bin);
            out = run(cmd, &rc);
            ok(rc == 0 && out && strstr(out, "\"engine\":\"stopped\""),
               "engine is stopped after the foreground service exits");
            free(out);
        }
        close(nfd);
        unlink(npath);
    }

    snprintf(cmd, sizeof cmd, "rm -rf '%s'", home);
    if (system(cmd)) { /* best effort */ }
    printf("\ntest_engine_cli: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
