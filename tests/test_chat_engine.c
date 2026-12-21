// test_chat_engine — fast checks for chat's local-engine discovery and load
// request against a tiny mock HTTP server (no model weights needed).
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
#include "chat_engine.h"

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
        code, code == 200 ? "OK" : "Not Found", strlen(body), body);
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

static int read_req(int fd, char *method, size_t mcap, char *path, size_t pcap,
                    char *body, size_t bcap) {
    static char buf[16384];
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
    size_t ml = (size_t)(sp - buf);
    if (ml + 1 > mcap) ml = mcap - 1;
    memcpy(method, buf, ml);
    method[ml] = 0;
    sp++;
    size_t pl = 0;
    while (sp[pl] && sp[pl] != ' ' && pl + 1 < pcap) {
        path[pl] = sp[pl];
        pl++;
    }
    path[pl] = 0;
    size_t bl = (size_t)cl < bcap - 1 ? (size_t)cl : bcap - 1;
    memcpy(body, buf + hlen, bl);
    body[bl] = 0;
    return 0;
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
    if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 8)) {
        close(s);
        return -1;
    }
    socklen_t al = sizeof a;
    if (getsockname(s, (struct sockaddr *)&a, &al)) { close(s); return -1; }
    *port = ntohs(a.sin_port);
    return s;
}

static const char *g_mdir;

static int mock_server(int ls) {
    int bad = 0;
    for (int k = 0; k < 7; k++) {
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) { bad = 1; break; }
        struct timeval tv = { 5, 0 };
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        char method[16], path[256], body[4096];
        if (read_req(fd, method, sizeof method, path, sizeof path,
                     body, sizeof body)) {
            close(fd);
            bad = 1;
            break;
        }
        if (!strcmp(path, "/api/kepler/status")) {
            if (strcmp(method, "GET")) bad = 1;
            char b[1024];
            snprintf(b, sizeof b,
                "{\"engine\":\"running\",\"state\":\"idle\",\"port\":1234,"
                "\"model_dir\":\"%s\",\"ctx\":2048}", g_mdir);
            reply_http(fd, 200, b);
        } else if (!strcmp(path, "/api/kepler/load")) {
            char want[2048];
            snprintf(want, sizeof want, "%s/a.gguf", g_mdir);
            if (strstr(body, want) && strstr(body, "\"ctx\":4096")) {
                char rb[2048];
                snprintf(rb, sizeof rb,
                    "{\"status\":\"loaded\",\"name\":\"a\",\"path\":\"%s\"}",
                    want);
                reply_http(fd, 200, rb);
            } else if (strstr(body, want) && !strstr(body, "\"ctx\"")) {
                char rb[2048];
                snprintf(rb, sizeof rb,
                    "{\"status\":\"loaded\",\"name\":\"a\",\"path\":\"%s\"}",
                    want);
                reply_http(fd, 200, rb);
            } else if (strstr(body, "/tmp/outside.gguf")) {
                reply_http(fd, 404, "{\"error\":\"model not found in dir\"}");
            } else {
                bad = 1;
                reply_http(fd, 400, "{\"error\":\"bad request\"}");
            }
        } else if (!strcmp(path, "/api/kepler/unload")) {
            if (strcmp(method, "POST")) bad = 1;
            reply_http(fd, 200, "{\"status\":\"unloaded\",\"model\":\"a\"}");
        } else if (!strcmp(path, "/api/kepler/default")) {
            if (strcmp(method, "POST") ||
                (!strstr(body, "\"model\":\"a\"") &&
                 !strstr(body, "a.gguf"))) bad = 1;
            reply_http(fd, 200,
                "{\"status\":\"ok\",\"name\":\"a\",\"default\":\"x\"}");
        } else {
            bad = 1;
            reply_http(fd, 404, "{\"error\":\"not found\"}");
        }
        close(fd);
    }
    return bad;
}

int main(void) {
    char root[] = "/tmp/kchateng-XXXXXX";
    if (!mkdtemp(root)) { perror("mkdtemp"); return 1; }
    char home[512], mdir[768], sub[768], cmd[2400];
    snprintf(home, sizeof home, "%s/home", root);
    snprintf(mdir, sizeof mdir, "%s/models", root);
    snprintf(sub, sizeof sub, "%s/models2", root);
    snprintf(cmd, sizeof cmd,
             "mkdir -p '%s/.local/share/kepler' '%s' '%s'",
             home, mdir, sub);
    if (system(cmd)) return 1;
    char f1[1024], f2[1024];
    snprintf(f1, sizeof f1, "%s/a.gguf", mdir);
    snprintf(f2, sizeof f2, "%s/a.gguf", sub);
    FILE *f = fopen(f1, "w"); if (f) { fputs("x", f); fclose(f); }
    f = fopen(f2, "w"); if (f) { fputs("x", f); fclose(f); }
    setenv("HOME", home, 1);
    unsetenv("KEPLER_ENGINE_PORT");

    char md[1024] = "x";
    ok(chat_engine_running(md, sizeof md) == 0 && !md[0],
       "no registry -> no local engine");

    ok(chat_engine_model_ok(f1, mdir), "GGUF inside model_dir is accepted");
    ok(!chat_engine_model_ok(f2, mdir),
       "path sharing the model_dir prefix is rejected");
    ok(!chat_engine_model_ok("/tmp/outside.gguf", mdir),
       "path outside model_dir is rejected");
    ok(chat_engine_model_ok("a.gguf", mdir), "bare model name is accepted");
    ok(!chat_engine_model_ok(f1, ""), "empty model_dir rejects paths");

    int port = 0;
    int ls = listen_loopback(&port);
    ok(ls >= 0 && port > 0, "mock engine listening socket created");
    if (ls < 0) return 1;
    pid_t pid = fork();
    if (pid == 0) {
        g_mdir = mdir;
        int bad = mock_server(ls);
        close(ls);
        _exit(bad ? 1 : 0);
    }
    close(ls);

    char reg[1200];
    snprintf(reg, sizeof reg, "%s/.local/share/kepler/engine.json", home);
    f = fopen(reg, "w");
    if (!f) return 1;
    fprintf(f, "pid=%d\nhost=127.0.0.1\nport=%d\n", (int)pid, port);
    fclose(f);

    int before_rpc = fails;
    memset(md, 0, sizeof md);
    int rp = chat_engine_running(md, sizeof md);
    ok(rp == port && !strcmp(md, mdir),
       "registry + status identify the engine and model_dir");

    char err[512] = "", res[1024] = "";
    ok(chat_engine_load(port, f1, 4096, res, sizeof res, err, sizeof err) == 0 &&
       !err[0] && !strcmp(res, f1),
       "load request sends the model path and ctx, returns resolved path");
    res[0] = 0;
    ok(chat_engine_load(port, f1, 0, res, sizeof res, err, sizeof err) == 0 &&
       !strcmp(res, f1),
       "load request without ctx omits the ctx field");
    err[0] = 0; res[0] = 'x';
    ok(chat_engine_load(port, "/tmp/outside.gguf", 0, res, sizeof res,
                        err, sizeof err) != 0 &&
       strstr(err, "model not found in dir") && !res[0],
       "failed load reports the engine's error message");
    err[0] = 0;
    ok(chat_engine_load(1, f1, 0, res, sizeof res, err, sizeof err) != 0 &&
       strstr(err, "did not answer"),
       "unreachable engine reports a transport error");

    char sres[1024] = "";
    ok(chat_engine_status(port, sres, sizeof sres) == 0 &&
       strstr(sres, "\"state\":\"idle\"") && strstr(sres, mdir),
       "status request returns the engine's JSON document");
    sres[0] = 0;
    ok(chat_engine_status(1, sres, sizeof sres) != 0 && !sres[0],
       "status request fails cleanly when the engine is unreachable");

    err[0] = 0;
    ok(chat_engine_unload(port, NULL, err, sizeof err) == 0 && !err[0],
       "unload request drops the resident model");
    err[0] = 0;
    ok(chat_engine_unload(1, NULL, err, sizeof err) != 0 &&
       strstr(err, "did not answer"),
       "unload fails cleanly when the engine is unreachable");
    err[0] = 0;
    char dname[128] = "";
    ok(chat_engine_set_default(port, "a", dname, sizeof dname, err,
                               sizeof err) == 0 && !strcmp(dname, "a"),
       "default request changes the engine default and returns its name");
    err[0] = 0;
    ok(chat_engine_set_default(port, "", dname, sizeof dname, err,
                               sizeof err) != 0 && strstr(err, "required"),
       "default request requires a model name");

    setenv("KEPLER_ENGINE_PORT", "1", 1);
    ok(chat_engine_running(md, sizeof md) == 0,
       "KEPLER_ENGINE_PORT overrides the registry");
    unsetenv("KEPLER_ENGINE_PORT");

    int status = 0, killed = 0;
    if (fails > before_rpc) { kill(pid, SIGTERM); killed = 1; }
    waitpid(pid, &status, 0);
    ok(!killed && WIFEXITED(status) && WEXITSTATUS(status) == 0,
       "mock engine saw well-formed discovery and load requests");
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    if (system(cmd)) { /* best effort */ }
    printf("\ntest_chat_engine: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
