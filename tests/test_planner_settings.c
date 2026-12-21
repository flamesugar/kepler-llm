// test_planner_settings.c — browser settings form on `kepler planner --serve`.
//
// Drives planner_serve_conn over a socketpair with isolated config dirs:
// rendering, CSRF, validation, saving chat.conf + kepler.conf, voice/text
// presets and engine actions when no resident engine is running.
#include "../tools/planner_serve.h"
#include "chat_config.h"
#include "config.h"
#include "kl_util.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int fails;
static void check(int cond, const char *msg) {
    if (!cond) { fails++; fprintf(stderr, "FAIL: %s\n", msg); }
    else printf("ok: %s\n", msg);
}

static int has(const char *hay, const char *needle) {
    return hay && needle && strstr(hay, needle) != NULL;
}

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) n = 0;
    char *s = malloc((size_t)n + 1);
    if (!s) { fclose(f); return NULL; }
    size_t got = fread(s, 1, (size_t)n, f);
    s[got] = 0;
    fclose(f);
    return s;
}

static void put(const char *path, const char *data) {
    FILE *f = fopen(path, "wb");
    if (f) { fputs(data, f); fclose(f); }
}

static char *ps_http(const char *req, const char *csrf, int *handler_rc) {
    int sv[2];
    if (handler_rc) *handler_rc = -1;
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return NULL;
    size_t len = strlen(req), off = 0;
    while (off < len) {
        ssize_t w = write(sv[0], req + off, len - off);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) { close(sv[0]); close(sv[1]); return NULL; }
        off += (size_t)w;
    }
    int rc = planner_serve_conn(sv[1], csrf, NULL);
    if (handler_rc) *handler_rc = rc;
    shutdown(sv[1], SHUT_WR);
    close(sv[1]);
    KlBuf b = {0};
    char chunk[4096];
    for (;;) {
        ssize_t n = read(sv[0], chunk, sizeof chunk);
        if (n < 0) { if (errno == EINTR) continue; break; }
        if (n == 0) break;
        if (kl_buf_add(&b, chunk, (size_t)n) != 0) break;
    }
    close(sv[0]);
    if (!b.p) b.p = strdup("");
    return b.p;
}

static void enc_add(KlBuf *b, const char *s) {
    static const char hx[] = "0123456789ABCDEF";
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') ||
            (*p >= '0' && *p <= '9') || *p == '-' || *p == '_' ||
            *p == '.' || *p == '~') {
            kl_buf_c(b, (char)*p);
        } else {
            kl_buf_c(b, '%');
            kl_buf_c(b, hx[*p >> 4]);
            kl_buf_c(b, hx[*p & 15]);
        }
    }
}

static char *post_req(const char *path, const char *body) {
    size_t bl = strlen(body);
    char head[1024];
    snprintf(head, sizeof head,
             "POST %s HTTP/1.1\r\nHost: 127.0.0.1\r\n"
             "Content-Type: application/x-www-form-urlencoded\r\n"
             "Content-Length: %zu\r\nConnection: close\r\n\r\n", path, bl);
    char *req = malloc(strlen(head) + bl + 1);
    if (!req) return NULL;
    strcpy(req, head);
    strcat(req, body);
    return req;
}

static char *get_req(const char *path) {
    char buf[512];
    snprintf(buf, sizeof buf,
             "GET %s HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
             path);
    return strdup(buf);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    char dir[] = "/tmp/kepler-settings-XXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    char oldcwd[PATH_MAX];
    if (!getcwd(oldcwd, sizeof oldcwd)) oldcwd[0] = 0;
    if (chdir(dir) != 0) { perror("chdir"); return 1; }
    char cfgdir[PATH_MAX], models[PATH_MAX], user[PATH_MAX], kconf[PATH_MAX];
    snprintf(cfgdir, sizeof cfgdir, "%s/cfg", dir);
    snprintf(models, sizeof models, "%s/models", dir);
    snprintf(user, sizeof user, "%s/chat.conf", cfgdir);
    snprintf(kconf, sizeof kconf, "%s/kepler.conf", dir);
    mkdir(cfgdir, 0755);
    mkdir(models, 0755);
    char m1[PATH_MAX], m2[PATH_MAX];
    snprintf(m1, sizeof m1, "%s/Qwen3.5-2B-Q4_0-clean.gguf", models);
    snprintf(m2, sizeof m2, "%s/Tiny-0.8B-Q4_K_M.gguf", models);
    put(m1, "not-a-real-gguf");
    put(m2, "not-a-real-gguf");
    char kc0[1024];
    snprintf(kc0, sizeof kc0,
             "# test kepler.conf\n[model]\ndir = %s\nfile = Tiny-0.8B-Q4_K_M\n"
             "ctx = 8192\nbackend = auto\nn_gpu_layers = -1\nkv_k = q8_0\n"
             "kv_v = q8_0\nflash = 1\n\n[runtime]\nthreads = 0\nreserve_mb = 0\n"
             "seed = 1234\nplace = auto\n\n[sampling]\ntemperature = 0.70\n"
             "top_k = 20\ntop_p = 0.80\nmin_p = 0.00\nrepeat_penalty = 1.050\n"
             "repeat_last = 64\nn_predict = 1024\n\n[server]\nhost = 127.0.0.1\n"
             "port = 11435\n", models);
    put(kconf, kc0);

    char *old_home = getenv("HOME") ? strdup(getenv("HOME")) : NULL;
    char *old_xdg = getenv("XDG_CONFIG_HOME") ? strdup(getenv("XDG_CONFIG_HOME")) : NULL;
    char *old_cfg = getenv("KEPLER_CONFIG") ? strdup(getenv("KEPLER_CONFIG")) : NULL;
    char *old_chatcfg = getenv("KLLM_CHAT_CONFIG") ? strdup(getenv("KLLM_CHAT_CONFIG")) : NULL;
    char *old_ep = getenv("KEPLER_ENGINE_PORT") ? strdup(getenv("KEPLER_ENGINE_PORT")) : NULL;
    char *old_sys = getenv("KLLM_CHAT_SYS_CONFIG") ? strdup(getenv("KLLM_CHAT_SYS_CONFIG")) : NULL;
    setenv("HOME", dir, 1);
    setenv("XDG_CONFIG_HOME", cfgdir, 1);
    setenv("KEPLER_CONFIG", kconf, 1);
    setenv("KLLM_CHAT_CONFIG", user, 1);
    setenv("KLLM_CHAT_SYS_CONFIG", "/nonexistent/kepler-chat-sys.conf", 1);
    unsetenv("KEPLER_ENGINE_PORT");

    const char *csrf = "0123456789abcdef0123456789abcdef";
    int rc = 0;

    {   // GET /settings renders the form with models, nav and CSRF
        char *req = get_req("/settings");
        char *resp = ps_http(req, csrf, &rc);
        free(req);
        check(rc == 0 && has(resp, "200 OK") &&
              has(resp, "Настройки Kepler") &&
              has(resp, "name=\"csrf\" value=\"0123456789abcdef0123456789abcdef\"") &&
              has(resp, "Qwen3.5-2B-Q4_0-clean") &&
              has(resp, "Tiny-0.8B-Q4_K_M") &&
              has(resp, "href=\"/\"") &&
              has(resp, "formaction=\"/settings/preset\"") &&
              has(resp, "kepler serve start") &&
              has(resp, "не запущен"),
              "settings: GET renders the form, model list, nav and engine hint");
        free(resp);
    }

    {   // Planner page links to settings when served
        char *req = get_req("/");
        char *resp = ps_http(req, csrf, &rc);
        free(req);
        check(rc == 0 && has(resp, "href=\"/settings\"") &&
              has(resp, "Настройки"),
              "settings: planner header links to /settings in served mode");
        free(resp);
    }

    {   // POST without CSRF is rejected and changes nothing
        char *body = strdup("model=Tiny-0.8B-Q4_K_M&ctx=4096");
        char *req = post_req("/settings/save", body);
        char *resp = ps_http(req, csrf, &rc);
        free(req); free(body);
        check(has(resp, "403 Forbidden") && access(user, F_OK) != 0,
              "settings: POST without CSRF is forbidden");
        free(resp);
    }

    {   // Invalid values are rejected before any file is written
        KlBuf body = {0};
        kl_buf_s(&body, "csrf="); kl_buf_s(&body, csrf);
        kl_buf_s(&body, "&model=Tiny-0.8B-Q4_K_M&ctx=abc");
        char *req = post_req("/settings/save", body.p);
        char *resp = ps_http(req, csrf, &rc);
        free(req); kl_buf_free(&body);
        check(has(resp, "303 See Other") && has(resp, "level=error") &&
              access(user, F_OK) != 0,
              "settings: invalid number is rejected without saving");
        free(resp);
    }

    {   // Unknown model is rejected
        KlBuf body = {0};
        kl_buf_s(&body, "csrf="); kl_buf_s(&body, csrf);
        kl_buf_s(&body, "&model=No-Such-Model&ctx=4096");
        char *req = post_req("/settings/save", body.p);
        char *resp = ps_http(req, csrf, &rc);
        free(req); kl_buf_free(&body);
        check(has(resp, "303 See Other") && has(resp, "level=error") &&
              access(user, F_OK) != 0,
              "settings: unknown model is rejected");
        free(resp);
    }

    {   // Save full form: chat.conf + kepler.conf stay in sync
        KlBuf body = {0};
        kl_buf_s(&body, "csrf="); kl_buf_s(&body, csrf);
        kl_buf_s(&body, "&model=Qwen3.5-2B-Q4_0-clean");
        kl_buf_s(&body, "&model_dir="); enc_add(&body, models);
        kl_buf_s(&body, "&ctx=16384&mode=agent&place=auto&lang=ru");
        kl_buf_s(&body, "&wake_word="); enc_add(&body, "кеплер");
        kl_buf_s(&body, "&asr_model=gigaam-v4-e2e-ctc&speak_max=600");
        kl_buf_s(&body, "&dict_hold=auto&dict_silence=900");
        kl_buf_s(&body, "&temp=0.6&top_k=40&top_p=0.95&min_p=0.05&repeat=1.05"
                        "&repeat_last=64&n_predict=768&max_steps=12&compact_pct=85");
        kl_buf_s(&body, "&hands_free=on&speak=on&speak_auto=on&asr_auto_pull=on"
                        "&think=off&greedy=off&stats=on&allow_tools=off"
                        "&compact=on&mcp=on&log=on&snap=on&mouse=on&update_check=on");
        char *req = post_req("/settings/save", body.p);
        char *resp = ps_http(req, csrf, &rc);
        free(req); kl_buf_free(&body);
        check(has(resp, "303 See Other") && has(resp, "/settings?notice=") &&
              has(resp, "level=error") == 0,
              "settings: valid form saves and redirects with notice");
        free(resp);
        char *u = slurp(user);
        char *k = slurp(kconf);
        char wantm[PATH_MAX + 64];
        snprintf(wantm, sizeof wantm, "model %s/Qwen3.5-2B-Q4_0-clean.gguf\n", models);
        char wantk[PATH_MAX + 64];
        snprintf(wantk, sizeof wantk, "file = %s/Qwen3.5-2B-Q4_0-clean.gguf\n", models);
        check(u && has(u, wantm) &&
              has(u, "ctx 16384\n") && has(u, "mode agent\n") &&
              has(u, "hands_free on\n") && has(u, "speak_auto on\n") &&
              has(u, "wake_word кеплер\n") && has(u, "asr_auto_pull on\n") &&
              has(u, "asr_model gigaam-v4-e2e-ctc\n") &&
              has(u, "lang ru\n") && has(u, "n_predict 768\n"),
              "settings: chat.conf contains the saved voice/model values");
        check(k && has(k, wantk) &&
              has(k, "ctx = 16384\n") && has(k, "n_predict = 768\n") &&
              has(k, "dir = "),
              "settings: kepler.conf follows model, ctx and sampling");
        free(u); free(k);

        ChatConfig c;
        chatc_defaults(&c);
        check(chatc_load(&c) == 0 && c.hands_free == 1 && c.speak_auto == 1 &&
              !strcmp(c.wake_word, "кеплер") && c.ctx == 16384 &&
              c.asr_auto_pull == 1 && c.dict_silence == 900 &&
              c.n_predict == 768 && c.max_steps == 12 && c.compact_pct == 85,
              "settings: saved chat.conf reloads through chatc_load");
    }

    {   // Presets: voice enables the assistant, text turns it off
        KlBuf body = {0};
        kl_buf_s(&body, "csrf="); kl_buf_s(&body, csrf);
        kl_buf_s(&body, "&preset=text");
        char *req = post_req("/settings/preset", body.p);
        char *resp = ps_http(req, csrf, &rc);
        free(req); kl_buf_free(&body);
        ChatConfig c;
        chatc_defaults(&c);
        chatc_load(&c);
        check(has(resp, "303 See Other") && has(resp, "level=error") == 0 &&
              c.hands_free == 0 && c.speak == 0 && c.speak_auto == 0 &&
              !strcmp(c.mode, "chat"),
              "settings: text preset disables voice");
        free(resp);

        KlBuf b2 = {0};
        kl_buf_s(&b2, "csrf="); kl_buf_s(&b2, csrf);
        kl_buf_s(&b2, "&preset=voice");
        req = post_req("/settings/preset", b2.p);
        resp = ps_http(req, csrf, &rc);
        free(req); kl_buf_free(&b2);
        chatc_defaults(&c);
        chatc_load(&c);
        check(has(resp, "303 See Other") && has(resp, "level=error") == 0 &&
              c.hands_free == 1 && c.speak == 1 && c.speak_auto == 1 &&
              c.asr_auto_pull == 1 && !strcmp(c.mode, "agent") &&
              !strcmp(c.wake_word, "кеплер") && c.barge_in == 0,
              "settings: voice preset enables hands-free, wake word, TTS and agent");
        free(resp);
    }

    {   // Engine buttons without a resident engine fail cleanly
        KlBuf body = {0};
        kl_buf_s(&body, "csrf="); kl_buf_s(&body, csrf);
        kl_buf_s(&body, "&action=load&model=Tiny-0.8B-Q4_K_M&ctx=4096");
        char *req = post_req("/settings/engine", body.p);
        char *resp = ps_http(req, csrf, &rc);
        free(req); kl_buf_free(&body);
        check(has(resp, "303 See Other") && has(resp, "level=error") &&
              (has(resp, "не+запущен") ||
               has(resp, "%D0%BD%D0%B5%20%D0%B7%D0%B0%D0%BF%D1%83%D1%89%D0%B5%D0%BD")),
              "settings: engine action without an engine reports an error");
        free(resp);
    }

    {   // Bad preset name
        KlBuf body = {0};
        kl_buf_s(&body, "csrf="); kl_buf_s(&body, csrf);
        kl_buf_s(&body, "&preset=nope");
        char *req = post_req("/settings/preset", body.p);
        char *resp = ps_http(req, csrf, &rc);
        free(req); kl_buf_free(&body);
        check(has(resp, "303 See Other") && has(resp, "level=error"),
              "settings: unknown preset is rejected");
        free(resp);
    }

    if (old_home) { setenv("HOME", old_home, 1); free(old_home); } else unsetenv("HOME");
    if (old_xdg) { setenv("XDG_CONFIG_HOME", old_xdg, 1); free(old_xdg); } else unsetenv("XDG_CONFIG_HOME");
    if (old_cfg) { setenv("KEPLER_CONFIG", old_cfg, 1); free(old_cfg); } else unsetenv("KEPLER_CONFIG");
    if (old_chatcfg) { setenv("KLLM_CHAT_CONFIG", old_chatcfg, 1); free(old_chatcfg); } else unsetenv("KLLM_CHAT_CONFIG");
    if (old_ep) { setenv("KEPLER_ENGINE_PORT", old_ep, 1); free(old_ep); } else unsetenv("KEPLER_ENGINE_PORT");
    if (old_sys) { setenv("KLLM_CHAT_SYS_CONFIG", old_sys, 1); free(old_sys); } else unsetenv("KLLM_CHAT_SYS_CONFIG");
    if (oldcwd[0]) { if (chdir(oldcwd) != 0) {} }
    char cmd[PATH_MAX + 32];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
    if (system(cmd) != 0) {}
    printf("\nplanner settings: %s (%d failures)\n",
           fails ? "FAILED" : "all checks passed", fails);
    return fails ? 1 : 0;
}
