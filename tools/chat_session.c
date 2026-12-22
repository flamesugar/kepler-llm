// chat_session.c — journal, scrollback pages, in-memory history and stats.
//
// Saved sessions,
// snapshots and /resume live in chat_resume.c. All functions here are
// frontend-private; shared declarations are in chat_internal.h.
#include "chat_internal.h"
#include "kl_util.h"
#include "oneshot.h"
#include "clocksub.h"
#include "runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <limits.h>
#include <unistd.h>
#include <errno.h>
#include <dirent.h>
#include <sys/stat.h>

#ifndef KEPLER_VERSION
#define KEPLER_VERSION "0.4.1"
#endif

// ---- session journal and scrollback --------------------------------------

#define HISTORY_PAGE_RECORDS 120
#define HISTORY_TEXT_BYTES   1600

static int history_page_records(const Chat *c) {
    return c->page >= 2 ? c->page : HISTORY_PAGE_RECORDS;
}

// One journal record as a transcript block. Old tool output is shown as its
// beginning: the full text stays in the file and in /save, but a scrollback
// page must stay small enough to render instantly.
static void history_note(const char *role, const char *text) {
    CuiStyle st = CUI_ASSIST;
    const char *label = "";
    const char *body = text ? text : "";
    char *owned = NULL;
    if (!strcmp(role, "assistant")) {
        const char *m = strstr(body, "<tool_call>");
        if (!m) m = strstr(body, "<|tool_call|>");
        if (m) {
            size_t k = (size_t)(m - body);
            owned = malloc(k + 64);
            if (owned) {
                memcpy(owned, body, k);
                snprintf(owned + k, 64, "\n… [%s]", trc("tool call", "вызов инструмента"));
                body = owned;
            }
        }
    }
    size_t cap = !strcmp(role, "tool") ? 600 : HISTORY_TEXT_BYTES;
    if (strlen(body) > cap) {
        size_t k = utf8_floor(body, cap);
        char *t = malloc(k + 8);
        if (t) {
            memcpy(t, body, k);
            memcpy(t + k, " …", 4);
            free(owned);
            owned = t;
            body = t;
        }
    }
    if (!strcmp(role, "user")) { st = CUI_USER; label = "❯ "; }
    else if (!strcmp(role, "tool")) { st = CUI_TOOL; label = "⚙ "; }
    cui_note(g_cui, st, "%s%s", label, body);
    free(owned);
}

// Repaint the transcript from the journal, newest at the bottom. Called with
// the UI idle: keys are only read between turns.
void history_render(Chat *c) {
    if (!ui_on() || !c->log) return;
    chat_lock();
    int n = slog_count(c->log);
    int end = c->view_end > n ? n : c->view_end;
    int start = end - history_page_records(c);
    if (start < 0) start = 0;
    cui_batch_begin(g_cui);
    cui_clear(g_cui);
    for (int i = start; i < end; i++) {
        char *role = NULL, *text = NULL;
        if (slog_read(c->log, i, &role, &text) == 0)
            history_note(role ? role : "", text ? text : "");
        free(role);
        free(text);
    }
    cui_batch_end(g_cui);        // renders with scroll at 0: the seam is visible
    chat_unlock();
}

void history_open(Chat *c) {
    if (!c->repl || c->log || !c->cfg.log) return;
    chat_lock();
    // A restored tab or the background session worker opens the journal it
    // was given instead of creating a fresh one.
    int is_new = 1;
    if (c->initial_journal[0]) {
        is_new = access(c->initial_journal, F_OK) != 0;
        c->log = slog_open_path(c->initial_journal);
    }
    if (!c->log) { c->log = slog_open(NULL); is_new = 1; }
    if (!c->log) { chat_unlock(); return; }
    const char *v = getenv("KLLM_CHAT_PAGE");
    int page = v && *v ? atoi(v) : 0;
    if (page >= 2 && page <= 5000) c->page = page;
    c->paged = 0;
    c->view_end = slog_count(c->log);
    if (is_new) journal_meta_write(c);
    if (c->cfg.keep_auto) sessions_auto_prune(c);
    chat_unlock();
}

// Child sessions/tasks run headless with a deterministic journal path: open
// it for append (creating it when missing) without touching the REPL state.
void history_open_journal(Chat *c, const char *path) {
    if (!c || c->log || !path || !*path) return;
    chat_lock();
    int is_new = access(path, F_OK) != 0;
    c->log = slog_open_path_create(path);
    if (c->log) {
        c->paged = 0;
        c->view_end = slog_count(c->log);
    }
    chat_unlock();
    if (c->log && is_new) journal_meta_write(c);
}

void history_close(Chat *c) {
    chat_lock();
    if (c->log) slog_close(c->log);
    c->log = NULL;
    c->paged = 0;
    chat_unlock();
}

// Load one page older (-1) or newer (+1). Returns 1 when the transcript was
// rebuilt, 0 when there is nothing in that direction.
static int history_page(Chat *c, int dir) {
    if (!c->log || !ui_on()) return 0;
    chat_lock();
    int n = slog_count(c->log), page = history_page_records(c);
    int end = c->view_end > n ? n : c->view_end;
    if (dir < 0) {
        if (end <= page) { chat_unlock(); return 0; } // [0, end) is already all there is
        end -= page;
    } else {
        if (end >= n) { chat_unlock(); return 0; }
        end += page;
        if (end > n) end = n;
    }
    c->view_end = end;
    c->paged = end < n;
    history_render(c);
    chat_unlock();
    return 1;
}

// Back to the live tail: called when a turn starts, so a page somebody left
// on screen never swallows the new prompt.
void history_live(Chat *c) {
    if (!c->log || !c->paged) return;
    chat_lock();
    c->paged = 0;
    c->view_end = slog_count(c->log);
    history_render(c);
    chat_unlock();
}

// A scroll reached an edge. Page only in the direction the user asked for:
// a short page can be at both edges at once, and paging back and forth would
// make PgUp/PgDn fight each other.
void history_after_scroll(Chat *c, int dir) {
    if (!ui_on() || !c->log) return;
    chat_lock();
    if (dir < 0) {
        if (cui_at_top(g_cui)) history_page(c, -1);
    } else if (c->paged && cui_at_bottom(g_cui)) {
        history_page(c, +1);
    }
    chat_unlock();
}

// ---- journal metadata ------------------------------------------------------

// The model/ctx/version tag beside the journal lives in session_log.c, so the
// CLI can list and export sessions without linking the whole chat.

void journal_meta_write(Chat *c) {
    if (!c->log) return;
    chat_lock();
    slog_meta_write(slog_path(c->log), c->model, chat_ctx(c), KEPLER_VERSION);
    chat_unlock();
}

void hist_clear(Chat *c) {
    chat_lock();
    for (int i = 0; i < c->n_hist; i++) { free(c->h_role[i]); free(c->h_text[i]); }
    c->n_hist = 0;
    chat_unlock();
}

// Add one message to the in-RAM window without touching the journal. /resume
// uses this to rebuild the live history from a file it is already reading.
void hist_add(Chat *c, const char *role, const char *text) {
    chat_lock();
    if (c->n_hist == c->cap_hist) {
        int cap = c->cap_hist ? c->cap_hist * 2 : 16;
        char **r = realloc(c->h_role, sizeof(char *) * (size_t)cap);
        char **t = realloc(c->h_text, sizeof(char *) * (size_t)cap);
        if (!r || !t) { chat_unlock(); return; }
        c->h_role = r;
        c->h_text = t;
        c->cap_hist = cap;
    }
    c->h_role[c->n_hist] = strdup(role ? role : "");
    c->h_text[c->n_hist] = strdup(text ? text : "");
    if (c->h_role[c->n_hist] && c->h_text[c->n_hist]) c->n_hist++;
    chat_unlock();
}

void hist_push(Chat *c, const char *role, const char *text) {
    chat_lock();
    hist_add(c, role, text);
    // The live window follows new messages; a page somebody scrolled back to
    // stays where it is until the next turn calls history_live().
    if (c->log) {
        if (slog_append(c->log, role, text) == 0) {
            if (!c->paged) c->view_end = slog_count(c->log);
        } else {
            slog_close(c->log);
            c->log = NULL;
            c->paged = 0;
        }
    }
    chat_unlock();
}

// Newest real answer: the last assistant turn that is not a tool call. Tool
// markup is invisible on screen, so speaking it would say "<function=...>".
const char *last_answer(const Chat *c) {
    chat_lock();
    for (int i = c->n_hist - 1; i >= 0; i--) {
        const char *role = c->h_role[i], *text = c->h_text[i];
        if (!role || !text || strcmp(role, "assistant") || !*text) continue;
        if (strstr(text, "<tool_call>") || strstr(text, "<function=")) continue;
        chat_unlock();
        return text;
    }
    chat_unlock();
    return NULL;
}

// Ctrl+T and /speak: an explicit ask works even when speaking is off, which
// is what a button on a silent setup has to do.
void speak_last(Chat *c) {
    const char *text = last_answer(c);
    if (!text) { chat_log("[nothing to speak yet]\n"); return; }
    int rc = chat_speak_play(&c->cfg, text);
    if (rc == 1) chat_log("[voice is busy]\n");
    else if (rc) chat_log("[speech is unavailable]\n");
}

// Forget the first `n` turns. Compaction folds them into the digest; keeping
// the strings would make a chat left open for days grow without bound.
void hist_drop_prefix(Chat *c, int n) {
    if (n <= 0 || n > c->n_hist) return;
    for (int i = 0; i < n; i++) { free(c->h_role[i]); free(c->h_text[i]); }
    int left = c->n_hist - n;
    if (left > 0) {
        memmove(c->h_role, c->h_role + n, sizeof(char *) * (size_t)left);
        memmove(c->h_text, c->h_text + n, sizeof(char *) * (size_t)left);
    }
    c->n_hist = left;
}

// Drop the live context and everything derived from it. Settings and the
// loaded model stay. Used by /reset, /sys and the end of the session.
void ctx_clear(Chat *c) {
    chat_lock();
    if (c->rem) remote_reset(c->rem);
    else rt_reset(c->rt);
    c->started = 0;
    c->mode_dirty = 0;
    hist_clear(c);
    free(c->summary);
    c->summary = NULL;
    c->summary_upto = 0;
    c->compactions = 0;
    c->force_compact = 0;
    if (c->gen_flags && c->gen_cap > 0) memset(c->gen_flags, 0, (size_t)c->gen_cap);
    if (ui_on()) cui_set_context_used(g_cui, chat_pos(c));
    chat_unlock();
}

void print_stats(Chat *c, int ptok, double pms, int gtok, double gms, double ttfb) {
    c->tot_read += ptok;
    c->tot_gen += gtok;
    c->tot_ms += pms + gms;
    c->tot_dec_ms += gms;
    c->turns++;
    if (ui_on()) cui_set_context_used(g_cui, chat_pos(c));
    if (oneshot_json_on()) {
        oneshot_stats(ptok, gtok, pms, gms, ttfb);
        return;                  // the JSON document carries the counters
    }
    if (!c->stats_on) return;

    size_t per = c->rem ? 0 : rt_kv_bytes_per_token(c->rt);
    int pos = chat_pos(c), ctx = chat_ctx(c);
    char msg[1024];
    int n = snprintf(msg, sizeof msg,
        "[stats] \xe2\x86\x91%d tok \xc2\xb7 %.1f t/s \xc2\xb7 "
        "\xe2\x86\x93%d tok \xc2\xb7 %.1f t/s \xc2\xb7 "
        "ctx %d/%d \xc2\xb7 %.1f MB \xc2\xb7 %.2f s",
        ptok, pms > 0 ? 1000.0 * ptok / pms : 0.0,
        gtok, gms > 0 ? 1000.0 * gtok / gms : 0.0,
        pos, ctx, per * (size_t)pos / 1048576.0,
        (pms + gms) / 1000.0);
    if (ttfb >= 0 && n > 0 && (size_t)n < sizeof msg)
        snprintf(msg + n, sizeof msg - (size_t)n,
                 "\nfirst token %.0f ms \xc2\xb7 %s",
                 ttfb, chat_backend(c));
    if (ui_on()) cui_note(g_cui, CUI_STATS, "%s", msg);
    else fprintf(stderr, "%s\n", msg);
}


typedef struct {
    FILE *f;
    int first;
} SaveCtx;

// One journal record as a JSON message. /save walks the whole journal, so a
// compacted or scrolled-away turn is still in the export.
static int save_visit(void *vp, const char *role, const char *text) {
    SaveCtx *s = vp;
    if (!s->first) fputc(',', s->f);
    s->first = 0;
    fputs("{\"role\":\"", s->f);
    kl_json_fput(s->f, role ? role : "");
    fputs("\",\"content\":\"", s->f);
    kl_json_fput(s->f, text ? text : "");
    fputs("\"}", s->f);
    return 0;
}

void save_chat(Chat *c, const char *path) {
    char def[64];
    if (!*path) {
        time_t t = time(NULL);
        struct tm *g = localtime(&t);
        strftime(def, sizeof def, "chat-%Y%m%d-%H%M%S.json", g);
        path = def;
    }
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return; }
    fputs("{\"model\":\"", f); kl_json_fput(f, c->model ? c->model : ""); fputs("\",\"messages\":[", f);
    int first = 1, count = 0;
    if (c->sys) { fputs("{\"role\":\"system\",\"content\":\"", f); kl_json_fput(f, c->sys); fputs("\"}", f); first = 0; count++; }
    if (c->log && slog_count(c->log) > 0) {
        SaveCtx s = { f, first };
        slog_each(c->log, 0, -1, save_visit, &s);
        first = s.first;
        count += slog_count(c->log);
    } else {
        // No journal: at least keep what is still in memory, plus the digest
        // of the turns compaction removed.
        if (c->summary && *c->summary) {
            if (!first) fputc(',', f);
            first = 0;
            fputs("{\"role\":\"system\",\"content\":\"Earlier conversation "
                  "(compressed):\\n", f);
            kl_json_fput(f, c->summary);
            fputs("\"}", f);
            count++;
        }
        for (int i = 0; i < c->n_hist; i++) {
            if (!first) fputc(',', f);
            first = 0;
            fputs("{\"role\":\"", f); kl_json_fput(f, c->h_role[i]);
            fputs("\",\"content\":\"", f); kl_json_fput(f, c->h_text[i]); fputs("\"}", f);
            count++;
        }
    }
    fputs("]}\n", f);
    fclose(f);
    chat_log("[saved %s (%d messages)]\n", path, count);
}

void session_stats(Chat *c) {
    chat_log("[session] turns=%d read=%ld tok decode=%ld tok wall=%.1f s",
           c->turns, c->tot_read, c->tot_gen, c->tot_ms / 1000.0);
    if (c->tot_dec_ms > 0) chat_log(" avg decode=%.1f tok/s", 1000.0 * c->tot_gen / c->tot_dec_ms);
    if (c->compactions) chat_log(" compactions=%d", c->compactions);
    if (c->log) chat_log(" journal=%s (%d msgs)", slog_path(c->log), slog_count(c->log));
    chat_log("\n");
}
