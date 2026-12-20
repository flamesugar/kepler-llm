// test_snapshot_api — fast checks for the HTTP snapshot API contract:
// path validation and the remote client's request/response wire format
// against a tiny mock HTTP server (no model weights needed).
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
#include "remote.h"
#include "serve_http.h"

static int fails;
static void ok(int cond, const char *what) {
    printf("%-64s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static void reply_http(int fd, int code, const char *body) {
    char b[1024];
    int n = snprintf(b, sizeof b,
        "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
        code, code == 200 ? "OK" : "Conflict", strlen(body), body);
    if (n > 0) (void)!write(fd, b, (size_t)n);
}

static int find_header_ci(const char *head, const char *name, int *out) {
    for (const char *p = head; *p; p++) {
        size_t i = 0;
        while (p[i] && name[i] && (p[i] == name[i] ||
               (p[i] >= 'A' && p[i] <= 'Z' && p[i] + 32 == name[i]))) i++;
        if (!name[i] && p[i] == ':') {
            *out = atoi(p + i + 1);
            return 1;
        }
    }
    return 0;
}

// Read one HTTP request; returns path (without query) or NULL.
static int read_req(int fd, char *path, size_t pcap, char *body, size_t bcap) {
    static char buf[65536];
    size_t n = 0;
    char *he = NULL;
    while (n + 1 < sizeof buf) {
        ssize_t r = recv(fd, buf + n, sizeof buf - 1 - n, 0);
        if (r <= 0) return -1;
        n += (size_t)r;
        buf[n] = 0;
        he = strstr(buf, "\r\n\r\n");
        if (he) break;
    }
    if (!he) return -1;
    size_t hlen = (size_t)(he - buf) + 4;
    int cl = 0;
    find_header_ci(buf, "Content-Length", &cl);
    if (cl < 0) return -1;
    while (n < hlen + (size_t)cl && n + 1 < sizeof buf) {
        ssize_t r = recv(fd, buf + n, sizeof buf - 1 - n, 0);
        if (r <= 0) return -1;
        n += (size_t)r;
        buf[n] = 0;
    }
    if (n < hlen + (size_t)cl) return -1;
    *he = 0;
    const char *sp = strchr(buf, ' ');
    if (!sp) return -1;
    sp++;
    size_t pl = 0;
    while (sp[pl] && sp[pl] != ' ' && sp[pl] != '?' && pl + 1 < pcap) {
        path[pl] = sp[pl];
        pl++;
    }
    path[pl] = 0;
    size_t bl = (size_t)cl < bcap - 1 ? (size_t)cl : bcap - 1;
    memcpy(body, buf + hlen, bl);
    body[bl] = 0;
    return 0;
}

static int mock_server(int ls) {
    int bad = 0;
    for (int k = 0; k < 5; k++) {
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) { bad = 1; break; }
        struct timeval tv = { 5, 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        char path[256], body[4096];
        if (read_req(fd, path, sizeof path, body, sizeof body)) {
            close(fd);
            bad = 1;
            break;
        }
        int has_model = strstr(body, "\"model\":\"/models/test.gguf\"") != NULL;
        if (!strcmp(path, "/props")) {
            reply_http(fd, 200,
                "{\"n_ctx\":2048,\"model_path\":\"/models/test.gguf\"}");
        } else if (!strcmp(path, "/tokenize")) {
            if (!has_model || !strstr(body, "\"content\":\"hello\"")) bad = 1;
            reply_http(fd, 200, "{\"tokens\":[10,20,30],\"eos_token_id\":99}");
        } else if (!strcmp(path, "/api/kepler/snapshot/save")) {
            if (!has_model || !strstr(body, "\"path\":\"/tmp/x.jsonl.kv\"")) bad = 1;
            reply_http(fd, 200,
                "{\"status\":\"saved\",\"tokens\":42,\"bytes\":100,\"ctx\":2048}");
        } else if (!strcmp(path, "/api/kepler/snapshot/load")) {
            if (!has_model || !strstr(body, "\"path\":\"/tmp/x.jsonl.kv\"")) bad = 1;
            if (strstr(body, "\"ids\":[10,20,30]")) {
                reply_http(fd, 200,
                    "{\"status\":\"restored\",\"tokens\":3,\"snapshot_tokens\":2,\"ctx\":2048}");
            } else if (strstr(body, "\"ids\":[7]")) {
                reply_http(fd, 409,
                    "{\"error\":\"snapshot does not match the resumed tokens\"}");
            } else {
                bad = 1;
                reply_http(fd, 400, "{\"error\":\"bad ids\"}");
            }
        } else {
            bad = 1;
            reply_http(fd, 404, "{\"error\":\"not found\"}");
        }
        close(fd);
    }
    return bad;
}

static int listen_loopback(int *port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return -1;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 8)) { close(s); return -1; }
    socklen_t al = sizeof a;
    if (getsockname(s, (struct sockaddr *)&a, &al)) { close(s); return -1; }
    *port = ntohs(a.sin_port);
    return s;
}

int main(void) {
    char root[] = "/tmp/ksnapapi-XXXXXX";
    if (!mkdtemp(root)) { perror("mkdtemp"); return 1; }
    char home[512], sess[768], other[768];
    snprintf(home, sizeof home, "%s/home", root);
    char cmd[1200];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s/.local/share/kepler/sessions' '%s/other'", home, root);
    if (system(cmd)) return 1;
    setenv("HOME", home, 1);
    unsetenv("KLLM_CHAT_LOG_DIR");
    unsetenv("XDG_DATA_HOME");
    snprintf(sess, sizeof sess, "%s/.local/share/kepler/sessions", home);

    char p[1400];
    snprintf(p, sizeof p, "%s/chat-1.jsonl.kv", sess);
    ok(http_snapshot_path_ok(p), "snapshot path in the default sessions dir is allowed");
    snprintf(p, sizeof p, "%s/chat-1.jsonl.kv", root);
    ok(!http_snapshot_path_ok(p), "snapshot path in another directory is rejected");
    snprintf(p, sizeof p, "%s/other/chat-1.jsonl.kv", root);
    ok(!http_snapshot_path_ok(p), "snapshot path in a non-sessions home dir is rejected");
    ok(!http_snapshot_path_ok("/tmp/evil.jsonl.kv"), "arbitrary /tmp snapshot path is rejected");
    ok(!http_snapshot_path_ok("chat-1.jsonl.kv"), "relative snapshot path is rejected");
    snprintf(p, sizeof p, "%s/chat-1.kv", sess);
    ok(!http_snapshot_path_ok(p), "snapshot path without .jsonl.kv suffix is rejected");
    snprintf(p, sizeof p, "%s/../chat-1.jsonl.kv", sess);
    ok(!http_snapshot_path_ok(p), "snapshot path through a parent component is rejected");
    snprintf(other, sizeof other, "%s/outside", root);
    if (mkdir(other, 0755)) return 1;
    snprintf(p, sizeof p, "%s/link", sess);
    if (symlink(other, p)) return 1;
    char q[1500];
    snprintf(q, sizeof q, "%s/link/chat-1.jsonl.kv", sess);
    ok(!http_snapshot_path_ok(q), "snapshot dir reached through a symlink is rejected");
    unlink(p);

    snprintf(other, sizeof other, "%s/custom-logs", root);
    if (mkdir(other, 0700)) return 1;
    setenv("KLLM_CHAT_LOG_DIR", other, 1);
    snprintf(p, sizeof p, "%s/chat-2.jsonl.kv", other);
    ok(http_snapshot_path_ok(p), "KLLM_CHAT_LOG_DIR snapshot path is allowed");
    unsetenv("KLLM_CHAT_LOG_DIR");

    int port = 0;
    int ls = listen_loopback(&port);
    ok(ls >= 0 && port > 0, "mock engine listening socket created");
    if (ls < 0) return 1;
    pid_t pid = fork();
    if (pid == 0) {
        int bad = mock_server(ls);
        close(ls);
        _exit(bad ? 1 : 0);
    }
    close(ls);
    int before_rpc = fails;
    char url[64];
    snprintf(url, sizeof url, "llama://127.0.0.1:%d", port);
    char err[256] = "";
    Remote *r = remote_open(url, err, sizeof err);
    ok(r != NULL, "remote_open probes /props");
    if (r) {
        ok(remote_ctx(r) == 2048 && !strcmp(remote_model(r), "/models/test.gguf"),
           "probe reads ctx and model path");
        int *ids = NULL, n = 0;
        int rc = remote_tokenize(r, "hello", &ids, &n);
        ok(rc == 0 && n == 3 && ids && ids[0] == 10 && ids[2] == 30,
           "remote_tokenize parses the token id array");
        ok(remote_eos(r) == 99, "remote_tokenize reads eos_token_id");
        int tok = 0;
        rc = remote_snapshot_save(r, "/tmp/x.jsonl.kv", &tok, err, sizeof err);
        ok(rc == 0 && tok == 42, "remote_snapshot_save posts path and reads tokens");
        int st = 0;
        rc = remote_snapshot_load(r, "/tmp/x.jsonl.kv", ids, n, &st, err, sizeof err);
        ok(rc == 0 && st == 2, "remote_snapshot_load sends ids JSON and reads snapshot_tokens");
        int one = 7;
        st = 0;
        err[0] = 0;
        rc = remote_snapshot_load(r, "/tmp/x.jsonl.kv", &one, 1, &st, err, sizeof err);
        ok(rc != 0 && strstr(err, "snapshot does not match"),
           "remote_snapshot_load reports a 409 mismatch");
        free(ids);
        remote_close(r);
    }
    int status = 0, killed = 0;
    if (fails > before_rpc) { kill(pid, SIGTERM); killed = 1; }
    waitpid(pid, &status, 0);
    ok(!killed && WIFEXITED(status) && WEXITSTATUS(status) == 0,
       "mock engine saw well-formed snapshot requests");
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    if (system(cmd)) { /* best effort */ }
    printf("\ntest_snapshot_api: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
