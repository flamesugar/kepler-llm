// chat_tabs.c — session tabs, parked approvals and the background session
// worker for the chat frontend.
//
// Tabs are journals kept in tabs.state; the TUI shows them in the title row.
// Inactive tabs with queued messages are worked by `chat --session-worker`
// processes (src/session_tabs.c), so closing the TUI leaves the agent running.
// A tool that needs approval parks the turn in `<journal>.park`, puts the
// message back at the front of `<journal>.queue` and marks the tab with `!`;
// /approve writes `<journal>.allow` and wakes the worker, /deny drops both.
#include "chat_internal.h"
#include "config.h"
#include "session_log.h"
#include "session_tabs.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static Chat *g_tabs_chat;

static void journal_path(Chat *c, char *out, size_t cap) {
    out[0] = 0;
    const char *p = NULL;
    if (c) {
        chat_lock();
        if (c->log) p = slog_path(c->log);
        if (p && *p) snprintf(out, cap, "%s", p);
        chat_unlock();
    }
}

static void tabs_idle_hook(void) {
    Chat *c = g_tabs_chat;
    if (!c) return;
    chat_hands_free_sync(c);
    session_runtime_tick();
    chat_tabs_update(c);
}

void chat_tabs_update(Chat *c) {
    if (!c || !ui_on()) return;
    char bar[1024] = "";
    if (c->tabs) {
        session_tabs_refresh_labels(c->tabs);
        session_tabs_bar(c->tabs, bar, sizeof bar);
    }
    cui_set_tabs(g_cui, bar);
}

void chat_tabs_prestart(Chat *c) {
    if (!c || c->session_worker[0]) return;
    if (!c->tabs) c->tabs = calloc(1, sizeof *c->tabs);
    if (!c->tabs) return;
    session_tabs_load(c->tabs);
    // Drop tabs whose journal vanished (deleted, pruned). The rest restore
    // in order with the saved active tab selected.
    int pruned = 0;
    for (int i = 0; i < c->tabs->n; ) {
        struct stat st;
        if (stat(c->tabs->tab[i].path, &st) != 0 || !S_ISREG(st.st_mode)) {
            session_tabs_close(c->tabs, i);
            pruned = 1;
            continue;
        }
        i++;
    }
    if (c->tabs->n > 0 && c->tabs->active >= 0 &&
        c->tabs->active < c->tabs->n)
        snprintf(c->initial_journal, sizeof c->initial_journal, "%s",
                 c->tabs->tab[c->tabs->active].path);
    if (pruned) session_tabs_save(c->tabs);
    g_tabs_chat = c;
    g_tui_idle = tabs_idle_hook;
}

void chat_tabs_sync(Chat *c) {
    if (!c || c->session_worker[0] || !c->tabs) return;
    char jp[PATH_MAX];
    journal_path(c, jp, sizeof jp);
    if (!jp[0]) return;
    if (session_tabs_open(c->tabs, jp) == 0) {
        session_tabs_save(c->tabs);
        chat_tabs_update(c);
    }
}

static void tab_reset_meta(Chat *c) {
    c->view_end = 0;
    c->paged = 0;
    c->snap_off = 0;
    c->snap_fail = 0;
    c->snap_turn = c->turn_no;
    c->started = 0;
    c->park_tool[0] = 0;
    c->parked = 0;
}

// Open a brand-new journal as the active tab (shared by /tab new and by
// closing the last tab). Caller must have stopped any in-process worker.
static int tabs_fresh(Chat *c, const char *old_journal) {
    Chat *cc = c;
    history_close(cc);
    ctx_clear(cc);
    cc->initial_journal[0] = 0;
    cc->log = slog_open(NULL);
    if (!cc->log) {
        chat_log("[%s]\n", trc("cannot create a session journal",
                               "не удалось создать журнал сессии"));
        if (old_journal && *old_journal && chat_model_ready(cc))
            resume_session_ex(cc, (char *)old_journal, 1);
        return -1;
    }
    tab_reset_meta(cc);
    journal_meta_write(cc);
    if (cc->tabs) session_tabs_open(cc->tabs, slog_path(cc->log));
    if (cc->tabs) session_tabs_save(cc->tabs);
    if (ui_on()) cui_clear(g_cui);
    chat_tabs_update(cc);
    return 0;
}

// Switch to tab `idx`. The caller has set the desired active index only
// after this succeeds (except when closing a tab, where the tab set already
// moved the active index); `old_hint` overrides the current journal path for
// spawning the old tab in the background.
static int tabs_switch(Chat *c, int idx, const char *old_hint, int quiet) {
    if (!c || !c->tabs || idx < 0 || idx >= c->tabs->n) return -1;
    if (chat_async_busy(c)) {
        if (!quiet)
            chat_log("[%s]\n", trc("busy: stop or wait before switching tabs",
                                   "идёт работа: остановите или дождитесь перед сменой вкладки"));
        return -1;
    }
    char target[PATH_MAX], old[PATH_MAX];
    snprintf(target, sizeof target, "%s", c->tabs->tab[idx].path);
    if (old_hint && *old_hint) snprintf(old, sizeof old, "%s", old_hint);
    else journal_path(c, old, sizeof old);
    if (!strcmp(old, target)) {
        session_tabs_set_active(c->tabs, idx);
        session_tabs_save(c->tabs);
        chat_tabs_update(c);
        return 0;
    }
    int prev_active = c->tabs->active;
    int had_async = c->async_tui;
    if (c->async) chat_async_stop(c);
    int old_in_tabs = session_tabs_find(c->tabs, old) >= 0;
    int ok = 0;
    if (chat_model_ready(c)) {
        ok = resume_session_ex(c, target, !quiet) != 0;
        if (ok) c->initial_journal[0] = 0;
    } else {
        history_close(c);
        ctx_clear(c);
        snprintf(c->initial_journal, sizeof c->initial_journal, "%s", target);
        history_open(c);
        if (c->log && ui_on()) history_render(c);
        ok = c->log != NULL;
    }
    if (!ok) {
        if (old_in_tabs) {
            session_tabs_set_active(c->tabs, prev_active);
            if (old[0] && chat_model_ready(c)) resume_session_ex(c, old, 1);
        } else if (old[0] && chat_model_ready(c)) {
            resume_session_ex(c, old, 1);
        }
        session_tabs_save(c->tabs);
        if (had_async) chat_async_start(c);
        if (!quiet)
            chat_log("[%s]\n", trc("cannot open the tab session",
                                   "не удалось открыть сессию вкладки"));
        chat_tabs_update(c);
        return -1;
    }
    session_tabs_set_active(c->tabs, idx);
    session_tabs_save(c->tabs);
    if (had_async) chat_async_start(c);
    if (old[0] && strcmp(old, target)) session_runtime_spawn(old);
    if (!quiet) {
        char bar[1024] = "";
        session_tabs_bar(c->tabs, bar, sizeof bar);
        chat_log("[%s %d: %s]\n", trc("tab", "вкладка"), idx + 1, bar);
    }
    chat_tabs_update(c);
    return 0;
}

static int tabs_new(Chat *c) {
    if (!c || !c->tabs) return -1;
    if (chat_async_busy(c)) {
        chat_log("[%s]\n", trc("busy: stop or wait before opening a tab",
                               "идёт работа: остановите или дождитесь перед новой вкладкой"));
        return -1;
    }
    char old[PATH_MAX];
    journal_path(c, old, sizeof old);
    int had_async = c->async_tui;
    if (c->async) chat_async_stop(c);
    int rc = tabs_fresh(c, old);
    if (had_async) chat_async_start(c);
    if (rc != 0) return -1;
    if (old[0]) session_runtime_spawn(old);
    chat_log("[%s %d]\n", trc("new tab", "новая вкладка"),
             c->tabs->active + 1);
    return 0;
}

static void tabs_list(Chat *c) {
    SessionTabSet *s = c ? c->tabs : NULL;
    if (!s || s->n <= 0) {
        chat_log("[tabs: %s]\n", trc("none", "нет"));
        return;
    }
    char bar[1024] = "";
    session_tabs_bar(s, bar, sizeof bar);
    chat_log("[tabs] %s\n", bar);
    char active[PATH_MAX];
    journal_path(c, active, sizeof active);
    for (int i = 0; i < s->n; i++) {
        const char *p = s->tab[i].path;
        SessionPark pk;
        int parked = session_park_load(p, &pk) == 1;
        int qn = session_queue_count(p);
        const char *mark = !strcmp(p, active) ? "*" : " ";
        chat_log("  %2d %s %s", i + 1, mark, p);
        if (parked)
            chat_log("  [%s: %s]", trc("waiting for approval",
                                       "ждёт подтверждения"), pk.tool);
        if (qn > 0) chat_log("  [%s: %d]", trc("queued", "в очереди"), qn);
        chat_log("\n");
    }
}

static int tabs_close(Chat *c, int idx) {
    SessionTabSet *s = c ? c->tabs : NULL;
    if (!c || !s || idx < 0 || idx >= s->n) return -1;
    if (idx != s->active) {
        int lock = session_lock_try(s->tab[idx].path);
        if (lock < 0) {
            chat_log("[%s]\n", trc("tab is busy in the background",
                                   "вкладка выполняется в фоне"));
            return -1;
        }
        session_lock_release(lock);
        session_tabs_close(s, idx);
        session_tabs_save(s);
        chat_log("[%s %d]\n", trc("closed tab", "вкладка закрыта"), idx + 1);
        chat_tabs_update(c);
        return 0;
    }
    if (chat_async_busy(c)) {
        chat_log("[%s]\n", trc("busy: stop or wait before closing the tab",
                               "идёт работа: остановите или дождитесь перед закрытием вкладки"));
        return -1;
    }
    char closed[PATH_MAX];
    journal_path(c, closed, sizeof closed);
    int had_async = c->async_tui;
    if (c->async) chat_async_stop(c);
    session_tabs_close(s, idx);
    session_tabs_save(s);
    int rc = 0;
    if (s->n > 0) {
        rc = tabs_switch(c, s->active, closed, 1);
        if (rc != 0) {
            // The closed journal is gone from the tab set, so fall back to a
            // fresh session instead of leaving the TUI attached to it.
            if (had_async && !c->async) chat_async_start(c);
            char old[PATH_MAX] = "";
            journal_path(c, old, sizeof old);
            if (c->async) chat_async_stop(c);
            rc = tabs_fresh(c, old);
            if (had_async) chat_async_start(c);
        }
    } else {
        rc = tabs_fresh(c, NULL);
        if (had_async) chat_async_start(c);
    }
    if (rc != 0) return -1;
    chat_log("[%s %d]\n", trc("closed tab", "вкладка закрыта"), idx + 1);
    chat_tabs_update(c);
    return 0;
}

void chat_tabs_command(Chat *c, const char *arg) {
    if (!c) return;
    if (!c->tabs) {
        chat_log("[tabs: %s]\n", trc("available in the full-screen chat only",
                                     "доступны только в полноэкранном чате"));
        return;
    }
    while (arg && (*arg == ' ' || *arg == '\t')) arg++;
    if (!arg || !*arg || !strcmp(arg, "list")) {
        tabs_list(c);
        return;
    }
    if (!strcmp(arg, "new")) {
        tabs_new(c);
        return;
    }
    if (!strncmp(arg, "close", 5) && (arg[5] == 0 || arg[5] == ' ')) {
        const char *a = arg + 5;
        while (*a == ' ') a++;
        int idx = *a ? atoi(a) - 1 : (c->tabs ? c->tabs->active : -1);
        if (!c->tabs || idx < 0 || idx >= c->tabs->n) {
            chat_log("[usage: /tab close [N]]\n");
            return;
        }
        tabs_close(c, idx);
        return;
    }
    char *end = NULL;
    long v = strtol(arg, &end, 10);
    while (end && *end == ' ') end++;
    if (end && *end == 0 && v >= 1) {
        if (v > c->tabs->n) {
            chat_log("[tab: %s %ld]\n", trc("no such tab", "нет вкладки"), v);
            return;
        }
        tabs_switch(c, (int)v - 1, NULL, 0);
        return;
    }
    chat_log("[usage: /tabs | /tab N | /tab new | /tab close [N]]\n");
}

void chat_approve_command(Chat *c) {
    if (!c) return;
    char jp[PATH_MAX];
    journal_path(c, jp, sizeof jp);
    SessionPark pk;
    if (!jp[0] || session_park_load(jp, &pk) != 1) {
        chat_log("[%s]\n", trc("nothing is waiting for approval",
                               "ничто не ждёт подтверждения"));
        return;
    }
    int r = session_park_approve(jp);
    if (r != 1) {
        chat_log("[%s]\n", trc("cannot record the approval",
                               "не удалось сохранить подтверждение"));
        return;
    }
    chat_log("[%s %s] %s\n", trc("approved", "подтверждено"), pk.tool,
             trc("continuing the parked task", "задача продолжается"));
    if (c->async) chat_async_resume(c);
    if (c->tabs) session_runtime_tick();
    else if (c->repl) session_runtime_spawn(jp);
    chat_tabs_update(c);
}

void chat_deny_command(Chat *c) {
    if (!c) return;
    char jp[PATH_MAX];
    journal_path(c, jp, sizeof jp);
    SessionPark pk;
    int had = jp[0] && session_park_load(jp, &pk) == 1;
    if (!had) {
        chat_log("[%s]\n", trc("nothing is waiting for approval",
                               "ничто не ждёт подтверждения"));
        return;
    }
    session_park_deny(jp);
    chat_log("[%s %s] %s\n", trc("denied", "отклонено"), pk.tool,
             trc("the parked message was dropped", "сообщение удалено из очереди"));
    if (c->async) chat_async_queue_reload(c);
    if (c->tabs) session_runtime_tick();
    chat_tabs_update(c);
}

int chat_tabs_resume(Chat *c, const char *arg) {
    if (!c || !c->tabs) return 0;
    if (!arg || !*arg) {
        chat_log("[usage: /resume N|PATH   (see /sessions)]\n");
        return 0;
    }
    char path[PATH_MAX] = "";
    if (resume_find_path(arg, path, sizeof path) != 1) {
        chat_log("[resume: %s %s; /sessions %s]\n",
                 trc("no session", "нет сессии"), arg, trc("lists", "показывает"));
        return 0;
    }
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
        chat_log("[resume: %s %s]\n", trc("cannot open", "не удалось открыть"), path);
        return 0;
    }
    char cur[PATH_MAX];
    journal_path(c, cur, sizeof cur);
    if (!strcmp(cur, path)) {
        chat_log("[resume: %s]\n", trc("this session is already open",
                                       "эта сессия уже открыта"));
        return 0;
    }
    int prev_active = c->tabs->active;
    int existed = session_tabs_find(c->tabs, path);
    int idx = existed;
    if (idx < 0) {
        if (session_tabs_open(c->tabs, path) != 0) {
            chat_log("[%s]\n", trc("too many open tabs", "слишком много вкладок"));
            return 0;
        }
        idx = c->tabs->active;
    }
    int rc = tabs_switch(c, idx, NULL, 0);
    if (rc != 0) {
        if (existed < 0) session_tabs_close(c->tabs, idx);
        session_tabs_set_active(c->tabs, prev_active);
        session_tabs_save(c->tabs);
        chat_tabs_update(c);
        return 0;
    }
    int n = c->async ? chat_async_queue_len(c) : session_queue_count(path);
    if (n > 0)
        chat_log("[%s: %d]\n", trc("queued", "в очереди"), n);
    return 1;
}

void chat_tabs_on_exit(Chat *c) {
    if (!c) return;
    g_tabs_chat = NULL;
    g_tui_idle = NULL;
    if (c->tabs) {
        char jp[PATH_MAX];
        journal_path(c, jp, sizeof jp);
        if (jp[0]) session_tabs_open(c->tabs, jp);
        session_tabs_save(c->tabs);
    }
    // Queued messages on every tab continue in background workers after the
    // TUI is gone; parked tabs wait for /approve before a worker starts.
    session_runtime_tick();
}

void chat_tabs_free(Chat *c) {
    if (!c) return;
    if (g_tabs_chat == c) g_tabs_chat = NULL;
    free(c->tabs);
    c->tabs = NULL;
}

// ---- background session worker --------------------------------------------

// `chat --session-worker JOURNAL`: drain the per-session queue until empty,
// parked or interrupted. One process per journal via `<journal>.run.lock`.
int session_worker_run(Chat *c) {
    if (!c || !c->session_worker[0]) return 0;
    const char *journal = c->session_worker;
    int lock = -1;
    const char *lf = getenv("KEPLER_SESSION_LOCK_FD");
    if (lf && *lf) {
        lock = atoi(lf);
        unsetenv("KEPLER_SESSION_LOCK_FD");
        if (lock < 0 || fcntl(lock, F_GETFD) < 0) lock = -1;
    }
    if (lock < 0) lock = session_lock_try(journal);
    if (lock < 0) return 0;      // another worker or an attached TUI owns it
    c->repl = 1;
    c->park_on = 1;
    c->park_message[0] = 0;
    for (;;) {
        if (session_park_pending(journal) && !session_allow_pending(journal))
            break;
        char *msg = NULL;
        int got = session_queue_pop(journal, &msg);
        if (got <= 0) break;
        snprintf(c->park_message, sizeof c->park_message, "%s", msg);
        long long jsz = session_journal_size(c);
        c->parked = 0;
        g_intr = 0;
        run_turn(c, msg);
        if (c->parked) {
            // Keep the journal clean for the retry after /approve: undo the
            // partial turn and put the same message back at the queue front.
            if (jsz >= 0) session_rollback(c, journal, jsz);
            session_queue_push_front(journal, msg);
            c->parked = 0;
        }
        free(msg);
        c->park_message[0] = 0;
        if (c->log) journal_meta_write(c);
        g_intr = 0;
        if (session_queue_count(journal) <= 0) break;
    }
    c->parked = 0;
    c->park_on = 0;
    session_lock_release(lock);
    return 0;
}
