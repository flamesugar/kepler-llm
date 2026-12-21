// test_chat_async — the background TUI worker: persistent queue, strict
// ordering, cancellation, deferred settings apply and model load requests.
//
// No terminal and no model: the frontend stubs below record what the worker
// calls, and a gate in run_turn holds a turn open so queued input can be
// observed while the worker is busy.
#define _GNU_SOURCE
#include "chat_internal.h"
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// ---- frontend stubs --------------------------------------------------------
// All test sources share one binary, so every frontend symbol is renamed to
// avoid clashing with the other suites and with the shared library.
#define g_cui                 test_async_cui
#define g_ui_failed           test_async_ui_failed
#define g_intr                test_async_intr
#define g_esc_armed_ms        test_async_esc_armed
#define g_queue_path          test_async_queue_path
#define g_open_model          test_async_open_model
#define g_reload_model        test_async_reload_model
#define g_turn_line           test_async_turn_line
#define now_ms                test_async_now_ms
#define chat_log              test_async_chat_log
#define chat_lock             test_async_lock
#define chat_unlock           test_async_unlock
#define ui_on                 test_async_ui_on
#define trc                   test_async_trc
#define slog_path             test_async_slog_path
#define chat_model_ready      test_async_model_ready
#define same_model            test_async_same_model
#define model_short_name      test_async_short_name
#define mode_name             test_async_mode_name
#define chat_backend          test_async_backend
#define chat_ctx              test_async_ctx
#define chat_pos              test_async_pos
#define journal_meta_write    test_async_meta_write
#define chatc_save            test_async_chatc_save
#define chat_apply_cfg        test_async_apply_cfg
#define cui_set_meta          test_async_set_meta
#define cui_set_hint          test_async_set_hint
#define cui_set_busy          test_async_set_busy
#define cui_set_busy_text     test_async_set_busy_text
#define cui_set_context_used  test_async_set_context_used
#define run_turn              test_async_run_turn
#define chat_open_model       test_async_open_model_fn
#define chat_engine_reload    test_async_engine_reload
#define session_journal_size  test_async_journal_size
#define session_rollback      test_async_rollback
#define resume_initial_session test_async_resume_initial

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static ChatUI *g_cui;
static int g_ui_failed;
static volatile sig_atomic_t g_intr;
static double g_esc_armed_ms;

static pthread_mutex_t g_tm = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_tcv = PTHREAD_COND_INITIALIZER;
static int g_in_turn, g_release, g_turn_calls, g_cancel_saw_intr;
static char g_turn_line[1024];

static int g_ready, g_open_calls, g_open_fail, g_reload_calls, g_reload_ret;
static char g_open_model[256], g_reload_model[256];
static int g_open_ctx, g_reload_ctx;
static int g_apply_calls, g_save_calls;
static char g_queue_path[PATH_MAX];

void chat_lock(void) {}
void chat_unlock(void) {}
int ui_on(void) { return 0; }
const char *trc(const char *en, const char *ru) { (void)ru; return en; }
const char *slog_path(const SessionLog *l) { (void)l; return g_queue_path; }
int chat_model_ready(const Chat *c) { (void)c; return g_ready; }
int same_model(const char *a, const char *b) {
    return a && b && (!strcmp(a, b) || strstr(a, b) || strstr(b, a));
}
void model_short_name(const char *path, char *out, size_t cap) {
    const char *b = path ? strrchr(path, '/') : NULL;
    snprintf(out, cap, "%s", b ? b + 1 : (path && *path ? path : "model"));
}
const char *mode_name(int m) {
    return m == MODE_AGENT ? "agent" : m == MODE_PLAN ? "plan" : "chat";
}
const char *chat_backend(const Chat *c) { (void)c; return "gpu"; }
int chat_ctx(const Chat *c) { (void)c; return 2048; }
int chat_pos(const Chat *c) { (void)c; return 12; }

static char g_log[4096];
static size_t g_log_n;
int chat_log(const char *fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    // Keep the text so status output can be checked by the suite.
    size_t len = n > 0 ? (size_t)n : 0;
    if (len >= sizeof b) len = sizeof b - 1;
    if (g_log_n + len + 1 < sizeof g_log) {
        memcpy(g_log + g_log_n, b, len);
        g_log_n += len;
        g_log[g_log_n] = 0;
    }
    return n;
}
void journal_meta_write(Chat *c) { (void)c; }
int chatc_save(const ChatConfig *c) { (void)c; g_save_calls++; return 0; }
void chat_apply_cfg(Chat *c) { (void)c; g_apply_calls++; }
void cui_set_meta(ChatUI *u, const char *m, const char *b, const char *md, int ctx) {
    (void)u; (void)m; (void)b; (void)md; (void)ctx;
}
void cui_set_hint(ChatUI *u, const char *h) { (void)u; (void)h; }
void cui_set_busy(ChatUI *u, int b) { (void)u; (void)b; }
void cui_set_busy_text(ChatUI *u, const char *t) { (void)u; (void)t; }
void cui_set_context_used(ChatUI *u, int n) { (void)u; (void)n; }

void run_turn(Chat *c, const char *line) {
    (void)c;
    pthread_mutex_lock(&g_tm);
    g_turn_calls++;
    snprintf(g_turn_line, sizeof g_turn_line, "%s", line ? line : "");
    g_in_turn = 1;
    g_cancel_saw_intr = 0;
    pthread_cond_broadcast(&g_tcv);
    // Timed wait: chat_async_stop() sets g_intr but cannot signal this
    // test's private condition variable.
    while (!g_release && !g_intr) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 20 * 1000000L;
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        pthread_cond_timedwait(&g_tcv, &g_tm, &ts);
    }
    if (g_intr) g_cancel_saw_intr = 1;
    g_in_turn = 0;
    g_release = 0;
    pthread_cond_broadcast(&g_tcv);
    pthread_mutex_unlock(&g_tm);
}

int chat_open_model(Chat *c, const char *model, int ctx, char *err, size_t errcap) {
    snprintf(g_open_model, sizeof g_open_model, "%s", model ? model : "");
    g_open_ctx = ctx;
    g_open_calls++;
    if (g_open_fail) {
        if (err && errcap) snprintf(err, errcap, "synthetic load failure");
        return -1;
    }
    g_ready = 1;
    free(c->model);
    c->model = strdup(model ? model : "");
    return 0;
}

long long session_journal_size(Chat *c) { (void)c; return -1; }
int session_rollback(Chat *c, const char *path, long long size) {
    (void)c; (void)path; (void)size; return 0;
}
int resume_initial_session(Chat *c) { (void)c; return 0; }

int chat_engine_reload(Chat *c, const char *model, int ctx) {
    snprintf(g_reload_model, sizeof g_reload_model, "%s", model ? model : "");
    g_reload_ctx = ctx;
    g_reload_calls++;
    if (g_reload_ret < 0) return -1;
    if (g_reload_ret == 1) return 1;
    free(c->model);
    c->model = strdup(model ? model : "");
    g_ready = 1;
    return 0;
}

// Include the worker implementation directly (the frontend is not in the
// shared test library).
#include "../tools/chat_async.c"

// ---- helpers ---------------------------------------------------------------

static int fails;
static void check(int cond, const char *what) {
    printf("%-64s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static int wait_turn(int want_calls, int ms) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += ms / 1000;
    ts.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    pthread_mutex_lock(&g_tm);
    while (!(g_in_turn && g_turn_calls >= want_calls)) {
        if (pthread_cond_timedwait(&g_tcv, &g_tm, &ts) != 0) break;
    }
    int ok = g_in_turn && g_turn_calls >= want_calls;
    pthread_mutex_unlock(&g_tm);
    return ok;
}

static void release_turn(void) {
    pthread_mutex_lock(&g_tm);
    g_release = 1;
    pthread_cond_broadcast(&g_tcv);
    pthread_mutex_unlock(&g_tm);
}

static void wait_idle(Chat *c, int ms) {
    for (int i = 0; i < ms / 10 && chat_async_busy(c); i++) usleep(10000);
}

static char *read_all(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *buf = malloc(8192);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, 8191, f);
    fclose(f);
    buf[n] = 0;
    if (out_n) *out_n = n;
    return buf;
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    char root[PATH_MAX];
    snprintf(root, sizeof root, "%s/kchatasync-XXXXXX", tmp);
    if (!mkdtemp(root)) { perror("mkdtemp"); return 1; }
    char journal[PATH_MAX + 32];
    snprintf(journal, sizeof journal, "%s/chat-test.jsonl", root);
    snprintf(g_queue_path, sizeof g_queue_path, "%s", journal);

    // 1. A turn is held open; two more messages queue on disk and drain in
    // order. Empty queue removes the file.
    Chat c;
    memset(&c, 0, sizeof c);
    c.log = (SessionLog *)1;
    c.cfg.compact = 0;
    g_ready = 1;
    g_turn_calls = 0;
    g_intr = 0;
    chat_async_start(&c);
    chat_async_submit(&c, "one");
    check(wait_turn(1, 2000) && !strcmp(g_turn_line, "one"),
          "first submitted message starts a turn in the worker");
    chat_async_submit(&c, "two");
    chat_async_submit(&c, "three");
    check(chat_async_queue_len(&c) == 2, "two messages wait in the queue");
    char qpath[PATH_MAX + 32];
    snprintf(qpath, sizeof qpath, "%s.queue", journal);
    char *q = read_all(qpath, NULL);
    check(q && strstr(q, "two\n") && strstr(q, "three\n"),
          "queued messages are persisted beside the journal");
    free(q);
    g_log[0] = 0;
    g_log_n = 0;
    chat_async_status(&c);
    check(strstr(g_log, "generating") && strstr(g_log, "turn running") &&
          strstr(g_log, "queued 2"),
          "status reports the running turn and queued count");
    release_turn();
    check(wait_turn(2, 2000) && !strcmp(g_turn_line, "two"),
          "queued message two runs next");
    release_turn();
    check(wait_turn(3, 2000) && !strcmp(g_turn_line, "three"),
          "queued message three runs last");
    release_turn();
    wait_idle(&c, 2000);
    check(access(qpath, F_OK) != 0, "drained queue removes its file");
    g_log[0] = 0;
    g_log_n = 0;
    chat_async_status(&c);
    check(strstr(g_log, "idle") && !strstr(g_log, "turn running"),
          "status reports idle once the queue is empty");

    // 2. /stop style cancellation sets g_intr only while a turn is active,
    // and the whole worker observes it.
    chat_async_submit(&c, "four");
    check(wait_turn(4, 2000), "next turn starts");
    chat_async_cancel(&c);
    check(g_intr == 1, "cancel sets the interrupt flag during a turn");
    pthread_mutex_lock(&g_tm);
    pthread_cond_broadcast(&g_tcv);
    pthread_mutex_unlock(&g_tm);
    wait_idle(&c, 2000);
    check(g_cancel_saw_intr == 1, "the running turn sees the interrupt");
    g_intr = 0;

    // 3. Deferred settings apply runs on the worker.
    g_apply_calls = 0;
    chat_async_request_apply(&c);
    wait_idle(&c, 2000);
    check(g_apply_calls == 1, "deferred settings apply runs once on the worker");

    // 4. Queued messages and their escaping survive stop and the next start.
    chat_async_submit(&c, "first");
    check(wait_turn(5, 2000), "first turn of persistence check starts");
    chat_async_submit(&c, "keep1\nline");
    chat_async_submit(&c, "keep\\2");
    chat_async_stop(&c);
    check(access(qpath, F_OK) == 0, "queued messages survive stop");
    q = read_all(qpath, NULL);
    check(q && strstr(q, "keep1\\nline") && strstr(q, "keep\\\\2"),
          "queue file escapes newlines and backslashes");
    free(q);

    Chat c2;
    memset(&c2, 0, sizeof c2);
    c2.log = (SessionLog *)2;
    c2.cfg.compact = 0;
    g_ready = 1;
    g_turn_calls = 0;
    g_intr = 0;
    chat_async_start(&c2);
    check(wait_turn(1, 2000) && !strcmp(g_turn_line, "keep1\nline"),
          "restored queue delivers the newline message first");
    release_turn();
    check(wait_turn(2, 2000) && !strcmp(g_turn_line, "keep\\2"),
          "restored queue delivers the backslash message second");
    release_turn();
    wait_idle(&c2, 2000);
    check(access(qpath, F_OK) != 0, "restored queue file disappears when drained");
    chat_async_stop(&c2);

    // Resuming a session swaps the journal; a queue left beside the new one
    // is picked up and delivered without restarting the worker.
    Chat c4;
    memset(&c4, 0, sizeof c4);
    c4.log = (SessionLog *)4;
    c4.cfg.compact = 0;
    g_ready = 1;
    g_turn_calls = 0;
    g_intr = 0;
    chat_async_start(&c4);
    FILE *qf = fopen(qpath, "w");
    check(qf != NULL, "queue file for resumed session can be written");
    if (qf) { fputs("from resume\n", qf); fclose(qf); }
    check(chat_async_queue_reload(&c4) == 1,
          "queue_reload loads pending messages beside the journal");
    check(wait_turn(1, 2000) && !strcmp(g_turn_line, "from resume"),
          "resumed queue message runs in the worker");
    release_turn();
    wait_idle(&c4, 2000);
    check(access(qpath, F_OK) != 0, "reloaded queue removes its file when drained");
    chat_async_stop(&c4);

    // 5. Loading through the worker: first open uses chat_open_model; a
    // failed switch restores the saved model name.
    Chat c3;
    memset(&c3, 0, sizeof c3);
    g_ready = 0;
    g_open_calls = g_open_fail = 0;
    g_intr = 0;
    chat_async_start(&c3);
    chat_async_request_model(&c3, "/models/a.gguf", 4096);
    wait_idle(&c3, 2000);
    check(g_open_calls == 1 && !strcmp(g_open_model, "/models/a.gguf") &&
          g_open_ctx == 4096,
          "initial model load goes through chat_open_model with ctx");
    check(g_ready && c3.model && !strcmp(c3.model, "/models/a.gguf"),
          "worker publishes the loaded model identity");

    // The main thread mirrors the worker's loaded identity back into cfg.
    snprintf(c3.cfg.model, sizeof c3.cfg.model, "%s", "/models/a.gguf");
    c3.cfg.ctx = 4096;
    c3.ctx = 4096;
    g_reload_calls = 0;
    g_reload_ret = 0;
    chat_async_request_apply(&c3);
    wait_idle(&c3, 2000);
    check(g_reload_calls == 0, "unchanged model and ctx do not reload");

    // A pending ctx change applies through the in-place reload.
    c3.cfg.ctx = 2048;
    chat_async_request_apply(&c3);
    wait_idle(&c3, 2000);
    check(g_reload_calls == 1 && g_reload_ctx == 2048 &&
          !strcmp(g_reload_model, "/models/a.gguf"),
          "deferred ctx change reloads the current model in place");
    c3.cfg.ctx = 4096;
    c3.ctx = 4096;

    snprintf(c3.cfg.model, sizeof c3.cfg.model, "%s", "/models/missing.gguf");
    g_reload_calls = 0;
    g_reload_ret = -1;
    g_save_calls = 0;
    chat_async_request_model(&c3, "/models/missing.gguf", 4096);
    wait_idle(&c3, 2000);
    check(g_reload_calls == 1 && !strcmp(g_reload_model, "/models/missing.gguf"),
          "a later model switch uses the in-place reload");
    check(!strcmp(c3.cfg.model, "/models/a.gguf") && g_save_calls > 0,
          "failed load restores the saved model name");

    chat_async_stop(&c3);
    free(c.model);
    free(c2.model);
    free(c3.model);
    free(c4.model);
    char cmd[PATH_MAX + 32];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    if (system(cmd)) { /* best effort */ }
    printf("\ntest_chat_async: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
