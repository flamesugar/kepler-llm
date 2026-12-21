// chat_async.c — background worker for the responsive interactive TUI.
//
// The main thread owns the terminal and the input line; this worker opens the
// model, runs turns and drains queued user messages one at a time. Model
// loading and generation both run here so the draft, /status, /settings,
// language/voice toggles and Esc//stop stay responsive meanwhile. Without a
// TTY (tests, one-shot, piped stdin) the worker is never started.
#include "chat_internal.h"
#include "clocksub.h"
#include "chat_engine.h"
#include "config.h"
#include "kl_util.h"
#include "remote.h"
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct ChatAsync {
    pthread_mutex_t mtx;
    pthread_cond_t cv;
    pthread_t thr;
    int started;
    int exit;
    int busy;                   // worker is loading or running a turn
    int loading;                // model load in progress
    int turn;                   // generation/tool turn in progress
    int stop;                   // cancel requested for the current load/turn
    int apply;                  // apply settings saved while busy
    int have_req;               // pending model load request
    char req_model[PATH_MAX];
    int req_ctx;
    char **q;
    int qn, qcap;
    int lock_fd;                // <journal>.run.lock held while the worker owns the tab
    int lock_ok;
    double load_t0, turn_t0;
} ChatAsync;

static _Thread_local int t_in_worker;

int chat_async_in_worker(void) { return t_in_worker; }

// ---- persistent queue beside the journal ----------------------------------
// One escaped line per queued message: chat-...jsonl.queue. It survives a
// crash or restart of the same session, and is removed once empty.

static void queue_path(Chat *c, char *out, size_t cap) {
    out[0] = 0;
    const char *p = NULL;
    chat_lock();
    if (c->log) p = slog_path(c->log);
    if (p && *p) snprintf(out, cap, "%s.queue", p);
    chat_unlock();
}

// Path of the journal this TUI worker is attached to (empty when none).
static int current_journal(Chat *c, char *out, size_t cap) {
    if (out && cap) out[0] = 0;
    const char *p = NULL;
    chat_lock();
    if (c->log) p = slog_path(c->log);
    if (p && *p && out && cap) snprintf(out, cap, "%s", p);
    chat_unlock();
    return p && *p ? 0 : -1;
}

// A parked turn waits for the user to approve or deny it; the worker never
// blocks on stdin from its background thread.
static int park_waiting(Chat *c) {
    char jp[PATH_MAX];
    if (current_journal(c, jp, sizeof jp) != 0) return 0;
    return session_park_pending(jp) && !session_allow_pending(jp);
}

// Caller holds a->mtx.
static void q_push_front_locked(ChatAsync *a, char *line) {
    if (!a || !line) return;
    if (a->qn == a->qcap) {
        int nc = a->qcap ? a->qcap * 2 : 8;
        char **v = realloc(a->q, sizeof *v * (size_t)nc);
        if (!v) { free(line); return; }
        a->q = v;
        a->qcap = nc;
    }
    memmove(a->q + 1, a->q, sizeof *a->q * (size_t)a->qn);
    a->q[0] = line;
    a->qn++;
}

static void q_escape(FILE *f, const char *s) {
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if (*p == '\\') fputs("\\\\", f);
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\r') fputs("\\r", f);
        else fputc(*p, f);
    }
    fputc('\n', f);
}

static char *q_unescape(const char *line) {
    size_t n = strlen(line);
    char *out = malloc(n + 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        if (line[i] == '\\' && i + 1 < n) {
            char e = line[++i];
            if (e == 'n') out[o++] = '\n';
            else if (e == 'r') out[o++] = '\r';
            else out[o++] = e;
        } else out[o++] = line[i];
    }
    out[o] = 0;
    return out;
}

// Caller holds a->mtx.
static void queue_save(Chat *c) {
    ChatAsync *a = c->async;
    if (!a) return;
    char path[PATH_MAX + 16];
    queue_path(c, path, sizeof path);
    if (!path[0]) return;
    if (a->qn == 0) { remove(path); return; }
    char tmp[PATH_MAX + 24];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    for (int i = 0; i < a->qn; i++) q_escape(f, a->q[i]);
    if (fclose(f) == 0) rename(tmp, path);
    else remove(tmp);
}

static void queue_load(Chat *c) {
    ChatAsync *a = c->async;
    char path[PATH_MAX + 16];
    queue_path(c, path, sizeof path);
    if (!path[0]) return;
    FILE *f = fopen(path, "r");
    if (!f) return;
    char *line = NULL;
    size_t cap = 0;
    ssize_t n;
    while ((n = getline(&line, &cap, f)) > 0) {
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
        if (!n) continue;
        char *text = q_unescape(line);
        if (!text) continue;
        if (a->qn == a->qcap) {
            int nc = a->qcap ? a->qcap * 2 : 8;
            char **v = realloc(a->q, sizeof *v * (size_t)nc);
            if (!v) { free(text); break; }
            a->q = v; a->qcap = nc;
        }
        a->q[a->qn++] = text;
    }
    free(line);
    fclose(f);
}

// ---- worker ---------------------------------------------------------------

static void loading_ui(Chat *c, const char *model) {
    if (!ui_on()) return;
    if (model) {
        char mn[128], hint[300];
        model_short_name(model, mn, sizeof mn);
        snprintf(hint, sizeof hint, "%s %s — /status",
                 trc("loading", "загрузка"), mn);
        cui_set_busy_text(g_cui, trc("loading model…", "загрузка модели…"));
        cui_set_hint(g_cui, hint);
        cui_set_busy(g_cui, 1);
    } else {
        cui_set_busy(g_cui, 0);
        cui_set_busy_text(g_cui, NULL);
        cui_set_hint(g_cui, NULL);
    }
}

static void refresh_meta(Chat *c) {
    if (!ui_on()) return;
    char mname[128];
    if (c->model && *c->model) model_short_name(c->model, mname, sizeof mname);
    else snprintf(mname, sizeof mname, "%s", trc("no model", "нет модели"));
    cui_set_meta(g_cui, mname, c->rem ? chat_backend(c) : (c->rt ? chat_backend(c) : "—"),
                 mode_name(c->mode), chat_ctx(c));
    cui_set_context_used(g_cui, chat_pos(c));
}

// Load/switch to `model` at `ctx` from the worker. First load opens the
// runtime directly; later switches use the in-place reload so the visible
// conversation is re-prefilled/rebuilt. Returns 0 on success, -1 on failure.
static int load_requested(Chat *c, const char *model, int ctx, char *err,
                          size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (!chat_model_ready(c)) {
        if (chat_open_model(c, model, ctx, err, errcap) == 0) return 0;
        return -1;
    }
    int r = chat_engine_reload(c, model, ctx);
    if (r == 0) return 0;
    if (r == 1) {
        if (err && errcap)
            snprintf(err, errcap, "%s",
                     trc("changing this model needs a restart",
                         "смена этой модели требует перезапуска"));
        return -1;
    }
    if (err && errcap) snprintf(err, errcap, "%s", c->last_err);
    return -1;
}

// Apply settings saved by the panel while a turn/load was running. Runs in
// the worker between jobs, when nothing else touches the runtime.
static void apply_pending(Chat *c) {
    c->cfg_pending = 0;
    const char *want = c->cfg.model;
    int wctx = c->cfg.ctx > 0 ? c->cfg.ctx : c->ctx;
    int ready = chat_model_ready(c);
    int reload = 0;
    if (want[0]) {
        const char *cur = c->model ? c->model : "";
        if (!ready || !same_model(cur, want)) reload = 1;
        if (wctx > 1 && (c->ctx != wctx)) reload = 1;
    }
    if (strcmp(c->active_place, c->cfg.place) != 0) {
        snprintf(c->active_place, sizeof c->active_place, "%s", c->cfg.place);
        chat_log("[place %s: %s]\n", c->cfg.place,
                 trc("takes effect on the next start", "применяется при следующем запуске"));
    }
    if (reload && *want) {
        char em[600] = "";
        if (load_requested(c, want, wctx, em, sizeof em) != 0) {
            chat_log("[error: %s]\n", em[0] ? em : "failed to load model");
            if (c->model && *c->model) {
                snprintf(c->cfg.model, sizeof c->cfg.model, "%s", c->model);
                c->cfg.ctx = chat_ctx(c);
                chatc_save(&c->cfg);
            }
        } else {
            if (c->log) { chat_lock(); journal_meta_write(c); chat_unlock(); }
            char mn[128];
            model_short_name(c->model, mn, sizeof mn);
            chat_log("[%s %s (%s, ctx %d)]\n", trc("loaded", "загружено"),
                     mn, chat_backend(c), chat_ctx(c));
        }
    }
    chat_apply_cfg(c);
    c->cfg_pending = 0;
    refresh_meta(c);
}

static void *worker_fn(void *arg) {
    Chat *c = arg;
    ChatAsync *a = c->async;
    t_in_worker = 1;
    pthread_mutex_lock(&a->mtx);
    // Own the journal before touching its queue: another attached TUI or a
    // background session worker may still be finishing a turn for this tab.
    while (!a->exit && !a->lock_ok) {
        char jp[PATH_MAX];
        if (current_journal(c, jp, sizeof jp) != 0) {
            // No journal (persistence disabled): nothing to serialize on.
            a->lock_fd = -1;
            a->lock_ok = 1;
            break;
        }
        int fd = session_lock_try(jp);
        if (fd >= 0) { a->lock_fd = fd; a->lock_ok = 1; break; }
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 100 * 1000000L;
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        pthread_cond_timedwait(&a->cv, &a->mtx, &ts);
    }
    if (!a->lock_ok) {
        pthread_mutex_unlock(&a->mtx);
        t_in_worker = 0;
        return NULL;
    }
    for (;;) {
        while (!a->exit && !a->have_req && !a->apply &&
               (a->qn == 0 || park_waiting(c) || !chat_model_ready(c)))
            pthread_cond_wait(&a->cv, &a->mtx);
        if (a->exit) {
            if (a->apply) { a->apply = 0; a->busy = 0; }
            break;
        }
        if (a->apply) {
            a->busy = 1;
            a->apply = 0;
            pthread_mutex_unlock(&a->mtx);
            apply_pending(c);
            pthread_mutex_lock(&a->mtx);
            a->busy = a->have_req || a->apply ||
                      (a->qn > 0 && !park_waiting(c) && chat_model_ready(c));
            continue;
        }
        if (a->have_req) {
            char model[PATH_MAX];
            snprintf(model, sizeof model, "%s", a->req_model);
            int ctx = a->req_ctx;
            a->have_req = 0;
            a->busy = 1;
            a->loading = 1;
            a->load_t0 = now_ms();
            pthread_mutex_unlock(&a->mtx);

            loading_ui(c, model);
            g_intr = 0;
            g_esc_armed_ms = 0;
            char err[600] = "";
            int ok = load_requested(c, model, ctx, err, sizeof err);
            g_intr = 0;

            loading_ui(c, NULL);
            if (ok == 0) {
                // A tab restored from tabs.state showed its journal read-only
                // so far; once the model is up, rebuild its history and KV.
                if (c->initial_journal[0]) resume_initial_session(c);
                if (c->log) { chat_lock(); journal_meta_write(c); chat_unlock(); }
                char mn[128];
                model_short_name(c->model, mn, sizeof mn);
                chat_log("[%s %s (%s, ctx %d)]\n", trc("loaded", "загружено"),
                         mn, chat_backend(c), chat_ctx(c));
                refresh_meta(c);
            } else {
                chat_log("[error: %s]\n", err[0] ? err : "failed to load model");
                // A rejected switch restores what the settings file says.
                int fixed = 0;
                if (c->model && *c->model &&
                    strcmp(c->cfg.model, c->model) != 0) {
                    snprintf(c->cfg.model, sizeof c->cfg.model, "%s", c->model);
                    fixed = 1;
                }
                if (chat_model_ready(c) && c->cfg.ctx != chat_ctx(c)) {
                    c->cfg.ctx = chat_ctx(c);
                    fixed = 1;
                }
                if (fixed) chatc_save(&c->cfg);
                refresh_meta(c);
            }
            pthread_mutex_lock(&a->mtx);
            a->loading = 0;
            a->busy = a->have_req || a->apply ||
                      (a->qn > 0 && !park_waiting(c) && chat_model_ready(c));
            continue;
        }
        if (a->qn > 0 && !park_waiting(c) && chat_model_ready(c)) {
            char *line = a->q[0];
            memmove(a->q, a->q + 1, sizeof *a->q * (size_t)(a->qn - 1));
            a->qn--;
            queue_save(c);
            a->busy = 1;
            a->turn = 1;
            a->turn_t0 = now_ms();
            pthread_mutex_unlock(&a->mtx);

            char jp[PATH_MAX];
            current_journal(c, jp, sizeof jp);
            long long jsz = session_journal_size(c);
            snprintf(c->park_message, sizeof c->park_message, "%s", line);
            c->parked = 0;
            g_intr = 0;
            g_esc_armed_ms = 0;
            if (chat_model_ready(c))
                run_turn(c, line);
            else
                chat_log("[%s]\n", trc("no model loaded yet: /model or /settings",
                                         "модель ещё не загружена: /model или /settings"));
            int parked = c->parked;
            pthread_mutex_lock(&a->mtx);
            if (parked) {
                // Discard the partial turn so it restarts cleanly after the
                // approval, and put its message back at the queue head.
                if (jsz >= 0 && jp[0]) session_rollback(c, jp, jsz);
                q_push_front_locked(a, line);
                queue_save(c);
            } else {
                // A stopped turn is dropped; messages queued behind it stay
                // persisted beside the journal for the next start.
                free(line);
            }
            c->parked = 0;
            g_intr = 0;
            g_esc_armed_ms = 0;
            a->turn = 0;
            a->busy = a->have_req || a->apply ||
                      (a->qn > 0 && !park_waiting(c) && chat_model_ready(c));
            continue;
        }
        a->busy = 0;
        // A parked turn or missing model leaves nothing to do until the user
        // acts; wait for a cond signal rather than spinning on the file.
        if (!a->exit && a->qn > 0)
            pthread_cond_wait(&a->cv, &a->mtx);
    }
    a->busy = 0;
    a->started = 0;
    int lfd = a->lock_fd;
    a->lock_fd = -1;
    a->lock_ok = 0;
    pthread_mutex_unlock(&a->mtx);
    session_lock_release(lfd);
    t_in_worker = 0;
    return NULL;
}

// ---- public API -----------------------------------------------------------

void chat_async_start(Chat *c) {
    if (!c || c->async) return;
    ChatAsync *a = calloc(1, sizeof *a);
    if (!a) return;
    pthread_mutex_init(&a->mtx, NULL);
    pthread_cond_init(&a->cv, NULL);
    c->async = a;
    pthread_mutex_lock(&a->mtx);
    queue_load(c);
    pthread_mutex_unlock(&a->mtx);
    if (pthread_create(&a->thr, NULL, worker_fn, c) != 0) {
        queue_save(c); // path only
        for (int i = 0; i < a->qn; i++) free(a->q[i]);
        free(a->q);
        pthread_mutex_destroy(&a->mtx);
        pthread_cond_destroy(&a->cv);
        free(a);
        c->async = NULL;
        return;
    }
    pthread_mutex_lock(&a->mtx);
    a->started = 1;
    if (a->qn > 0) pthread_cond_signal(&a->cv);
    pthread_mutex_unlock(&a->mtx);
}

void chat_async_stop(Chat *c) {
    ChatAsync *a = c ? c->async : NULL;
    if (!a) return;
    pthread_mutex_lock(&a->mtx);
    a->exit = 1;
    a->have_req = 0;
    a->apply = 0;
    pthread_cond_broadcast(&a->cv);
    pthread_mutex_unlock(&a->mtx);
    g_intr = 1;                 // interrupt a running generation
    pthread_join(a->thr, NULL);
    // Queued messages stay in a->q until the worker exits; an interrupted
    // turn puts its own message back at the front, and the whole queue is
    // already persisted beside the journal for the next start.
    for (int i = 0; i < a->qn; i++) free(a->q[i]);
    free(a->q);
    pthread_mutex_destroy(&a->mtx);
    pthread_cond_destroy(&a->cv);
    free(a);
    c->async = NULL;
    g_intr = 0;
}

int chat_async_queue_reload(Chat *c) {
    ChatAsync *a = c ? c->async : NULL;
    if (!a) return 0;
    pthread_mutex_lock(&a->mtx);
    for (int i = 0; i < a->qn; i++) free(a->q[i]);
    a->qn = 0;
    queue_load(c);
    int n = a->qn;
    a->busy = a->have_req || a->apply ||
              (n > 0 && !park_waiting(c) && chat_model_ready(c));
    pthread_cond_broadcast(&a->cv);
    pthread_mutex_unlock(&a->mtx);
    return n;
}

void chat_async_request_model(Chat *c, const char *model, int ctx) {
    ChatAsync *a = c ? c->async : NULL;
    if (!a || !model || !*model) return;
    pthread_mutex_lock(&a->mtx);
    snprintf(a->req_model, sizeof a->req_model, "%s", model);
    a->req_ctx = ctx;
    a->have_req = 1;
    a->busy = 1;
    pthread_cond_signal(&a->cv);
    pthread_mutex_unlock(&a->mtx);
}

void chat_async_submit(Chat *c, const char *line) {
    ChatAsync *a = c ? c->async : NULL;
    if (!a || !line) return;
    char *copy = strdup(line);
    if (!copy) return;
    pthread_mutex_lock(&a->mtx);
    if (a->qn == a->qcap) {
        int nc = a->qcap ? a->qcap * 2 : 8;
        char **v = realloc(a->q, sizeof *v * (size_t)nc);
        if (!v) { pthread_mutex_unlock(&a->mtx); free(copy); return; }
        a->q = v; a->qcap = nc;
    }
    a->q[a->qn++] = copy;
    queue_save(c);
    a->busy = 1;
    pthread_cond_signal(&a->cv);
    pthread_mutex_unlock(&a->mtx);
}

void chat_async_cancel(Chat *c) {
    ChatAsync *a = c ? c->async : NULL;
    if (!a) return;
    pthread_mutex_lock(&a->mtx);
    int turning = a->turn;
    pthread_mutex_unlock(&a->mtx);
    if (turning) g_intr = 1;
}

void chat_async_request_apply(Chat *c) {
    ChatAsync *a = c ? c->async : NULL;
    if (!a) return;
    pthread_mutex_lock(&a->mtx);
    a->apply = 1;
    a->busy = 1;
    pthread_cond_signal(&a->cv);
    pthread_mutex_unlock(&a->mtx);
}

int chat_async_busy(const Chat *c) {
    ChatAsync *a = c ? (ChatAsync *)c->async : NULL;
    if (!a) return 0;
    pthread_mutex_lock(&a->mtx);
    int b = a->loading || a->turn || a->have_req || a->apply ||
            (a->qn > 0 && !park_waiting((Chat *)c) && chat_model_ready((Chat *)c));
    pthread_mutex_unlock(&a->mtx);
    return b;
}

int chat_async_parked(const Chat *c) {
    ChatAsync *a = c ? (ChatAsync *)c->async : NULL;
    if (!a) return park_waiting((Chat *)c);
    pthread_mutex_lock(&a->mtx);
    int p = park_waiting((Chat *)c);
    pthread_mutex_unlock(&a->mtx);
    return p;
}

void chat_async_resume(Chat *c) {
    ChatAsync *a = c ? c->async : NULL;
    if (!a) return;
    pthread_mutex_lock(&a->mtx);
    pthread_cond_broadcast(&a->cv);
    pthread_mutex_unlock(&a->mtx);
}

int chat_async_loading(const Chat *c) {
    ChatAsync *a = c ? c->async : NULL;
    if (!a) return 0;
    pthread_mutex_lock(&a->mtx);
    int b = a->loading || a->have_req;
    pthread_mutex_unlock(&a->mtx);
    return b;
}

int chat_async_turn_busy(const Chat *c) {
    ChatAsync *a = c ? c->async : NULL;
    if (!a) return 0;
    pthread_mutex_lock(&a->mtx);
    int b = a->turn;
    pthread_mutex_unlock(&a->mtx);
    return b;
}

int chat_async_queue_len(const Chat *c) {
    ChatAsync *a = c ? c->async : NULL;
    if (!a) return 0;
    pthread_mutex_lock(&a->mtx);
    int n = a->qn;
    pthread_mutex_unlock(&a->mtx);
    return n;
}

void chat_async_status(Chat *c) {
    if (!c) return;
    ChatAsync *a = c->async;
    const char *state = "idle";
    char qmodel[PATH_MAX] = "";
    int qctx = 0, qn = 0, loading = 0, turn = 0;
    double since = 0;
    if (a) {
        pthread_mutex_lock(&a->mtx);
        loading = a->loading || a->have_req;
        turn = a->turn;
        qn = a->qn;
        if (a->have_req) { snprintf(qmodel, sizeof qmodel, "%s", a->req_model); qctx = a->req_ctx; }
        if (loading && qmodel[0]) snprintf(qmodel, sizeof qmodel, "%s", a->req_model);
        if (a->loading) since = (now_ms() - a->load_t0) / 1000.0;
        else if (turn) since = (now_ms() - a->turn_t0) / 1000.0;
        pthread_mutex_unlock(&a->mtx);
        state = loading ? "loading" : turn ? "generating" : (qn > 0 ? "queued" : "idle");
    }
    int parked = chat_async_parked(c);
    if (parked && !loading && !turn) state = "waiting";
    char cmodel[PATH_MAX] = "";
    int ready, pos, cctx, mode, eport;
    const char *backend;
    chat_lock();
    snprintf(cmodel, sizeof cmodel, "%s", c->model ? c->model : "");
    ready = chat_model_ready(c);
    pos = chat_pos(c);
    cctx = chat_ctx(c);
    mode = c->mode;
    eport = c->engine_port;
    backend = ready ? chat_backend(c) : "\xe2\x80\x94";
    chat_unlock();
    char mn[128] = "none";
    const char *shown = loading && qmodel[0] ? qmodel : cmodel;
    if (shown && *shown) model_short_name(shown, mn, sizeof mn);
    chat_log("[status] %s · model %s · backend %s · ctx %d/%d · mode %s%s",
             state, mn, backend, pos, cctx, mode_name(mode),
             eport > 0 ? " · engine" : "");
    if (eport > 0) chat_log(" port %d", eport);
    chat_log("\n");
    if (parked) {
        char jp[PATH_MAX];
        SessionPark pk;
        if (current_journal(c, jp, sizeof jp) == 0 &&
            session_park_load(jp, &pk) == 1)
            chat_log("[status] waiting for approval: %s (/approve or /deny)\n",
                     pk.tool);
        else
            chat_log("[status] waiting for approval (/approve or /deny)\n");
    }
    if (loading) {
        char rmn[128];
        model_short_name(qmodel[0] ? qmodel : cmodel, rmn, sizeof rmn);
        chat_log("[status] loading %s · %.1f s · /stop does not cancel a load\n",
                 rmn, since);
        if (qctx > 0) chat_log("[status] requested ctx %d\n", qctx);
    } else if (turn) {
        chat_log("[status] turn running %.1f s · queued %d · Esc or /stop interrupts\n",
                 since, qn);
    } else if (qn > 0) {
        chat_log("[status] queued %d message(s)\n", qn);
    }
    if (eport > 0) {
        char resp[4096];
        if (chat_engine_status(eport, resp, sizeof resp) == 0) {
            const char *st = strstr(resp, "\"state\"");
            char brief[768];
            size_t n = 0;
            if (st) {
                const char *v = strchr(st + 7, ':');
                if (v) {
                    v++;
                    while (*v == ' ' || *v == '"') v++;
                    while (*v && *v != '"' && *v != ',' && *v != '}' && n + 1 < sizeof brief)
                        brief[n++] = *v++;
                }
            }
            brief[n] = 0;
            chat_log("[status] engine state %s · queue %d · model %s\n",
                     brief[0] ? brief : "ok", qn, mn);
        } else {
            chat_log("[status] engine not answering on port %d\n", eport);
        }
    }
}

void chat_status_command(Chat *c) { chat_async_status(c); }
