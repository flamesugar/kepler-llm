// chat_engine.c — discovery and control requests for the resident engine.
#include "chat_engine.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

static void json_esc(char *dst, size_t cap, const char *src) {
    size_t n = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && n + 7 < cap; p++) {
        if (*p == '"' || *p == '\\') { dst[n++] = '\\'; dst[n++] = (char)*p; }
        else if (*p == '\n') { dst[n++] = '\\'; dst[n++] = 'n'; }
        else if (*p == '\r') { dst[n++] = '\\'; dst[n++] = 'r'; }
        else if (*p == '\t') { dst[n++] = '\\'; dst[n++] = 't'; }
        else if (*p < 0x20) n += (size_t)snprintf(dst + n, cap - n, "\\u%04x", *p);
        else dst[n++] = (char)*p;
    }
    dst[n] = 0;
}

static const char *json_value(const char *json, const char *key) {
    if (!json || !key) return NULL;
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    size_t pl = strlen(pat);
    const char *p = json;
    while ((p = strstr(p, pat))) {
        const char *q = p + pl;
        while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
        if (*q == ':') {
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            return q;
        }
        p += pl;
    }
    return NULL;
}

static int json_str(const char *json, const char *key, char *out, size_t cap) {
    if (out && cap) out[0] = 0;
    const char *v = json_value(json, key);
    if (!v || *v != '"') return 0;
    v++;
    size_t n = 0;
    while (*v && *v != '"') {
        unsigned char ch = (unsigned char)*v++;
        if (ch == '\\' && *v) {
            char e = *v++;
            if (e == 'n') ch = '\n';
            else if (e == 't') ch = '\t';
            else if (e == 'r') ch = '\r';
            else ch = (unsigned char)e;
        }
        if (out && n + 1 < cap) out[n++] = (char)ch;
    }
    if (out && cap) out[n < cap ? n : cap - 1] = 0;
    return 1;
}

static int send_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        if (!w) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

// One-shot POST/GET to the local engine. Returns the HTTP status code, or -1
// when the engine did not answer. `resp` receives the response body.
static int engine_http(int port, const char *method, const char *path,
                       const char *body, int timeout_s, char *resp, size_t cap) {
    if (cap) resp[0] = 0;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv = { timeout_s, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((unsigned short)port);
    if (connect(fd, (struct sockaddr *)&a, sizeof a)) { close(fd); return -1; }

    size_t blen = body ? strlen(body) : 0;
    char head[1024];
    int n = snprintf(head, sizeof head,
        "%s %s HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n", method, path, blen);
    if (n < 0 || n >= (int)sizeof head ||
        send_all(fd, head, (size_t)n) || (blen && send_all(fd, body, blen))) {
        close(fd);
        return -1;
    }
    // Keep the headers and as much of the body as `cap` allows, but read the
    // connection to EOF: closing early while the engine is still writing its
    // reply can turn a completed request into a broken pipe on the server.
    size_t rn = 0;
    size_t raw_cap = 4096;
    if (raw_cap < cap + 512) raw_cap = cap + 512;
    char *raw = malloc(raw_cap);
    if (!raw) { close(fd); return -1; }
    for (;;) {
        char junk[4096];
        ssize_t r;
        if (rn + 1 < raw_cap) {
            size_t room = raw_cap - 1 - rn;
            if (room > sizeof junk) room = sizeof junk;
            r = read(fd, raw + rn, room);
            if (r > 0) rn += (size_t)r;
        } else {
            r = read(fd, junk, sizeof junk);
        }
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (!r) break;
    }
    close(fd);
    raw[rn] = 0;
    if (!rn) { free(raw); return -1; }
    const char *sep = strstr(raw, "\r\n\r\n");
    int code = -1;
    const char *sp = strchr(raw, ' ');
    if (!strncmp(raw, "HTTP/", 5) && sp) code = atoi(sp + 1);
    if (code < 0) { free(raw); return -1; }
    const char *rb = sep ? sep + 4 : raw + rn;
    if (cap) snprintf(resp, cap, "%s", rb);
    free(raw);
    return code;
}

static void registry_port(int *pid_out, int *port_out) {
    *pid_out = 0;
    *port_out = 0;
    const char *home = getenv("HOME");
    if (!home || !*home) home = ".";
    char path[1200];
    if (snprintf(path, sizeof path, "%s/.local/share/kepler/engine.json", home) >=
        (int)sizeof path)
        return;
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        char *v = eq + 1;
        char *nl = strchr(v, '\n');
        if (nl) *nl = 0;
        if (!strcmp(line, "pid")) *pid_out = atoi(v);
        else if (!strcmp(line, "port")) *port_out = atoi(v);
    }
    fclose(f);
}

int chat_engine_running(char *model_dir, size_t md_cap) {
    if (model_dir && md_cap) model_dir[0] = 0;
    int port = 0;
    const char *ep = getenv("KEPLER_ENGINE_PORT");
    if (ep && *ep) {
        port = atoi(ep);
    } else {
        int pid = 0;
        registry_port(&pid, &port);
        if (pid <= 0 || kill((pid_t)pid, 0) != 0) return 0;
    }
    if (port <= 0 || port > 65535) return 0;
    char resp[8192];
    int code = engine_http(port, "GET", "/api/kepler/status", NULL, 2,
                           resp, sizeof resp);
    if (code != 200) return 0;
    char eng[32] = "";
    if (!json_str(resp, "engine", eng, sizeof eng) || strcmp(eng, "running"))
        return 0;
    if (model_dir && md_cap) json_str(resp, "model_dir", model_dir, md_cap);
    return port;
}

int chat_engine_model_ok(const char *path, const char *model_dir) {
    if (!path || !*path || !model_dir || !*model_dir) return 0;
    if (!strchr(path, '/')) return 1;   // bare name resolved by the engine
    char dir[PATH_MAX], real[PATH_MAX];
    if (!realpath(model_dir, dir) || !realpath(path, real)) return 0;
    size_t dl = strlen(dir);
    if (strncmp(real, dir, dl)) return 0;
    return real[dl] == '/' || real[dl] == 0;
}

int chat_engine_load(int port, const char *model, int ctx,
                     char *resolved, size_t resolved_cap,
                     char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (resolved && resolved_cap) resolved[0] = 0;
    if (port <= 0 || !model || !*model) {
        if (err && errcap) snprintf(err, errcap, "no engine model");
        return -1;
    }
    char esc[PATH_MAX * 2];
    json_esc(esc, sizeof esc, model);
    char body[PATH_MAX * 2 + 64];
    if (ctx > 0)
        snprintf(body, sizeof body, "{\"model\":\"%s\",\"ctx\":%d}", esc, ctx);
    else
        snprintf(body, sizeof body, "{\"model\":\"%s\"}", esc);
    char resp[8192];
    int code = engine_http(port, "POST", "/api/kepler/load", body, 600,
                           resp, sizeof resp);
    if (code < 0) {
        if (err && errcap)
            snprintf(err, errcap, "engine did not answer on port %d", port);
        return -1;
    }
    if (code == 200) {
        if (resolved && resolved_cap) {
            if (!json_str(resp, "path", resolved, resolved_cap))
                snprintf(resolved, resolved_cap, "%s", model);
        }
        return 0;
    }
    char msg[512] = "";
    json_str(resp, "error", msg, sizeof msg);
    if (err && errcap)
        snprintf(err, errcap, "%s", msg[0] ? msg : "failed to load model");
    return -1;
}

int chat_engine_status(int port, char *resp, size_t cap) {
    if (port <= 0 || !resp || cap == 0) return -1;
    int code = engine_http(port, "GET", "/api/kepler/status", NULL, 2, resp, cap);
    return code == 200 ? 0 : -1;
}

int chat_engine_unload(int port, const char *model, char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (port <= 0) {
        if (err && errcap) snprintf(err, errcap, "no engine");
        return -1;
    }
    char esc[PATH_MAX * 2] = "";
    char body[PATH_MAX * 2 + 64];
    if (model && *model) {
        json_esc(esc, sizeof esc, model);
        snprintf(body, sizeof body, "{\"model\":\"%s\"}", esc);
    } else {
        snprintf(body, sizeof body, "{}");
    }
    char resp[8192];
    int code = engine_http(port, "POST", "/api/kepler/unload", body, 60,
                           resp, sizeof resp);
    if (code == 200) return 0;
    if (code < 0) {
        if (err && errcap)
            snprintf(err, errcap, "engine did not answer on port %d", port);
        return -1;
    }
    char msg[512] = "";
    json_str(resp, "error", msg, sizeof msg);
    if (err && errcap)
        snprintf(err, errcap, "%s", msg[0] ? msg : "failed to unload model");
    return -1;
}

int chat_engine_set_default(int port, const char *model, char *name,
                            size_t name_cap, char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (name && name_cap) name[0] = 0;
    if (port <= 0 || !model || !*model) {
        if (err && errcap) snprintf(err, errcap, "model is required");
        return -1;
    }
    char esc[PATH_MAX * 2];
    json_esc(esc, sizeof esc, model);
    char body[PATH_MAX * 2 + 64];
    snprintf(body, sizeof body, "{\"model\":\"%s\"}", esc);
    char resp[8192];
    int code = engine_http(port, "POST", "/api/kepler/default", body, 15,
                           resp, sizeof resp);
    if (code == 200) {
        if (name && name_cap) json_str(resp, "name", name, name_cap);
        return 0;
    }
    if (code < 0) {
        if (err && errcap)
            snprintf(err, errcap, "engine did not answer on port %d", port);
        return -1;
    }
    char msg[512] = "";
    json_str(resp, "error", msg, sizeof msg);
    if (err && errcap)
        snprintf(err, errcap, "%s", msg[0] ? msg : "failed to set default model");
    return -1;
}
