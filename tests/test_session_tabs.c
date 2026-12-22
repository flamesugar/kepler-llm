// test_session_tabs — persisted tab set, per-session queue, parked approval
// files, the TUI tab bar and the background worker launcher.
//
// CPU-only: no model, no terminal. A fake worker binary records the journal
// it was started for, and the lock handoff is checked through the real
// session_tabs.c implementation.
#define _GNU_SOURCE
#include "session_tabs.h"
#include "session_log.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int fails;
static void check(int cond, const char *what) {
    printf("%-64s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static void touch(const char *path) {
    FILE *f = fopen(path, "w");
    if (f) { fputs("{\"role\":\"user\",\"text\":\"hi\"}\n", f); fclose(f); }
}

static int read_file(const char *path, char *out, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    size_t n = fread(out, 1, cap - 1, f);
    fclose(f);
    out[n] = 0;
    return 1;
}

static int env_fd_lock_held(const char *journal) {
    // The lock is held while the worker is alive; try from a child? A
    // same-process flock on a second open conflicts on Linux, which is enough.
    int fd = session_lock_try(journal);
    if (fd >= 0) { session_lock_release(fd); return 0; }
    return 1;
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    char root[PATH_MAX];
    snprintf(root, sizeof root, "%s/ktabs-XXXXXX", tmp);
    if (!mkdtemp(root)) { perror("mkdtemp"); return 1; }
    setenv("KEPLER_TABS_DIR", root, 1);

    char j1[PATH_MAX], j2[PATH_MAX], j3[PATH_MAX];
    snprintf(j1, sizeof j1, "%s/chat-aaaa1111.jsonl", root);
    snprintf(j2, sizeof j2, "%s/chat-bbbb2222.jsonl", root);
    snprintf(j3, sizeof j3, "%s/chat-cccc3333.jsonl", root);
    touch(j1);
    touch(j2);
    touch(j3);

    // 1. Tabs persist with the active index and restore in order.
    SessionTabSet s;
    memset(&s, 0, sizeof s);
    s.active = -1;
    check(session_tabs_load(&s) == 0 && s.n == 0 && s.active == -1,
          "missing tabs.state loads as an empty set");
    check(session_tabs_open(&s, j1) == 0 && s.active == 0,
          "open first tab selects it");
    check(session_tabs_open(&s, j2) == 0 && s.active == 1,
          "open second tab selects it");
    check(session_tabs_open(&s, j1) == 0 && s.n == 2 && s.active == 0,
          "reopening an existing tab only activates it");
    check(session_tabs_save(&s) == 0, "tabs.state saves");
    SessionTabSet r;
    memset(&r, 0, sizeof r);
    check(session_tabs_load(&r) == 0 && r.n == 2 && r.active == 0 &&
          !strcmp(r.tab[0].path, j1) && !strcmp(r.tab[1].path, j2),
          "tabs.state restores tabs and the active index");
    check(session_tabs_close(&r, 0) == 0 && r.n == 1 &&
          !strcmp(r.tab[0].path, j2) && r.active == 0,
          "closing the active tab activates its neighbor");
    check(session_tabs_open(&r, j3) == 0 && r.n == 2 && r.active == 1,
          "a new tab opens after closing one");
    check(session_tabs_close(&r, 1) == 0 && r.n == 1 && r.active == 0 &&
          !strcmp(r.tab[0].path, j2),
          "closing the last tab leaves the previous one active");
    check(session_tabs_close(&r, 0) == 0 && r.n == 0 && r.active == -1,
          "closing the final tab empties the set");

    // 2. Per-journal queue: FIFO with push/pop, front insertion and drop.
    char qpath[PATH_MAX + 16];
    snprintf(qpath, sizeof qpath, "%s.queue", j1);
    check(session_queue_count(j1) == 0, "empty queue counts zero");
    check(session_queue_push_back(j1, "one") == 0 &&
          session_queue_push_back(j1, "two") == 0 &&
          session_queue_count(j1) == 2,
          "push_back appends and persists");
    check(session_queue_push_front(j1, "zero") == 0 &&
          session_queue_count(j1) == 3,
          "push_front inserts at the head");
    char *m = NULL;
    check(session_queue_peek(j1, &m) == 1 && m && !strcmp(m, "zero"),
          "peek returns the head without removing it");
    free(m); m = NULL;
    check(session_queue_pop(j1, &m) == 1 && m && !strcmp(m, "zero"),
          "pop returns the head");
    free(m); m = NULL;
    check(session_queue_pop(j1, &m) == 1 && m && !strcmp(m, "one"),
          "queue is FIFO after the front insertion");
    free(m); m = NULL;
    check(session_queue_drop_front(j1, "two") == 1 &&
          session_queue_count(j1) == 0 && access(qpath, F_OK) != 0,
          "drop_front removes the matching message and empties the file");
    check(session_queue_push_back(j1, "line1\nline2\\x") == 0,
          "messages with newlines and backslashes queue");
    char buf[256];
    check(read_file(qpath, buf, sizeof buf) &&
          strstr(buf, "line1\\nline2\\\\x"),
          "queue escapes newlines and backslashes");
    check(session_queue_pop(j1, &m) == 1 && m &&
          !strcmp(m, "line1\nline2\\x"),
          "pop unescapes the message");
    free(m);

    // 3. Parked approval: park -> allow one-shot -> approve / deny.
    SessionPark p;
    memset(&p, 0, sizeof p);
    snprintf(p.tool, sizeof p.tool, "run_command");
    snprintf(p.args, sizeof p.args, "{\"command\":\"ls\"}");
    snprintf(p.message, sizeof p.message, "do it\nplease");
    p.since = 123;
    check(session_park_save(j1, &p) == 0 && session_park_pending(j1),
          "park file marks the tab as waiting for approval");
    check(session_queue_push_back(j1, "do it\nplease") == 0, "parked message queued");
    SessionPark lp;
    check(session_park_load(j1, &lp) == 1 && !strcmp(lp.tool, "run_command") &&
          !strcmp(lp.message, "do it\nplease") && lp.since == 123,
          "park metadata round-trips");
    check(session_park_approve(j1) == 1, "approve moves park to a one-shot allow");
    check(!session_park_pending(j1), "approval clears the park marker");
    check(session_allow_pending(j1) && session_allow_check(j1, "other_tool") == 0,
          "allow for another tool is not consumed");
    check(session_allow_check(j1, "run_command") == 1 &&
          !session_allow_pending(j1),
          "allow matches once and is consumed");
    check(session_queue_drop_front(j1, "do it\nplease") == 1, "queue cleaned");

    check(session_park_save(j1, &p) == 0 &&
          session_queue_push_back(j1, "do it\nplease") == 0,
          "second park with queued message");
    check(session_park_deny(j1) == 1 && !session_park_pending(j1) &&
          !session_allow_pending(j1) && session_queue_count(j1) == 0,
          "deny drops the park, any allow and the parked message");

    // 4. Tab bar markers: active *, parked !, queued +.
    SessionTabSet b;
    memset(&b, 0, sizeof b);
    b.active = -1;
    session_tabs_open(&b, j1);
    session_tabs_open(&b, j2);
    session_tabs_open(&b, j3);
    session_tabs_set_active(&b, 1);
    session_park_save(j3, &p);
    session_queue_push_back(j2, "queued");
    char bar[512];
    session_tabs_bar(&b, bar, sizeof bar);
    check(strstr(bar, "1:") && strstr(bar, "2:") && strstr(bar, "3:"),
          "bar numbers every open tab");
    check(strstr(bar, "2:bbbb2222*+") != NULL,
          "active tab is marked * and queued tab +");
    check(strstr(bar, "3:cccc222!") == NULL &&
          strstr(bar, "3:cccc3333!") != NULL, "parked tab is marked !");
    check(session_queue_push_back(j3, "blocked by park") == 0 &&
          session_runtime_spawn(j3) == 0 &&
          session_queue_count(j3) == 1,
          "parked tab without approval is not started in the background");
    session_queue_drop_front(j3, "blocked by park");

    // Readable labels: first user message, or the journal timestamp.
    char jl[PATH_MAX], jt[PATH_MAX];
    snprintf(jl, sizeof jl, "%s/chat-20261222-101530-abc.jsonl", root);
    snprintf(jt, sizeof jt, "%s/chat-20261222-111500-xyz.jsonl", root);
    FILE *lf = fopen(jl, "w");
    if (lf) {
        fputs("{\"role\":\"user\",\"content\":\"Привет, мир\"}\n", lf);
        fclose(lf);
    }
    lf = fopen(jt, "w");
    if (lf) fclose(lf);
    SessionTabSet lb;
    memset(&lb, 0, sizeof lb);
    lb.active = -1;
    session_tabs_open(&lb, jl);
    session_tabs_open(&lb, jt);
    session_tabs_refresh_labels(&lb);
    char lbar[512];
    session_tabs_bar(&lb, lbar, sizeof lbar);
    check(strstr(lbar, "1:Привет, мир") != NULL,
          "tab label comes from the first user message");
    check(strstr(lbar, "2:22.12 10:15") == NULL &&
          strstr(lbar, "2:22.12 11:15*") != NULL,
          "tab without messages falls back to a readable timestamp");

    // 5. Lock handoff and the background runtime launcher. A fake worker
    // binary records its argv and exits when the lock was handed over.
    char script[PATH_MAX], log[PATH_MAX], out[PATH_MAX];
    snprintf(script, sizeof script, "%s/fake-chat", root);
    snprintf(log, sizeof log, "%s/spawn.log", root);
    snprintf(out, sizeof out, "%s/spawn.out", root);
    FILE *sf = fopen(script, "w");
    if (sf) {
        fprintf(sf,
                "#!/bin/sh\n"
                "echo \"$1 $2 fd=${KEPLER_SESSION_LOCK_FD:-none}\" > '%s'\n"
                "if [ -n \"$KEPLER_SESSION_LOCK_FD\" ]; then\n"
                "  echo held >> '%s'\n"
                "  sleep 0.5\n"
                "fi\n",
                out, log);
        fclose(sf);
        chmod(script, 0755);
    }
    setenv("KEPLER_CHAT_BIN", script, 1);

    // Queue one message, spawn, wait for the recorded argv, and verify the
    // journal lock is held by the worker until it exits.
    session_queue_push_back(j1, "run in background");
    int spawned_ok = session_runtime_spawn(j1) == 0;
    int saw_file = 0;
    for (int i = 0; i < 100; i++) {
        usleep(10000);
        saw_file = read_file(out, buf, sizeof buf);
        if (saw_file && strstr(buf, "--session-worker")) break;
    }
    check(spawned_ok, "session_runtime_spawn launches a queued tab");
    check(saw_file && strstr(buf, "--session-worker") && strstr(buf, j1),
          "worker gets --session-worker and the journal path");
    check(strstr(buf, "fd=") && !strstr(buf, "fd=none"),
          "worker inherits the journal lock descriptor");
    usleep(60000);
    {
        // While the fake worker sleeps, the journal lock is busy; once it
        // exits, the lock is free again.
        int held = env_fd_lock_held(j1);
        check(held, "journal lock stays held while the worker runs");
        int free_again = 0;
        for (int i = 0; i < 80 && !free_again; i++) {
            usleep(50000);
            free_again = !env_fd_lock_held(j1);
        }
        check(free_again, "journal lock is released when the worker exits");
    }
    unsetenv("KEPLER_CHAT_BIN");

    char cmd[PATH_MAX + 32];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", root);
    if (system(cmd)) { /* best effort */ }
    unsetenv("KEPLER_TABS_DIR");
    printf("\ntest_session_tabs: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
