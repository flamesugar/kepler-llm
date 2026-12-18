// chat_session.c — journal, scrollback pages, snapshots and /resume.
//
// Split out of tools/chat.c (PLAN-DRAFT §9, phase R2). All functions here are
// frontend-private; shared declarations are in chat_internal.h.
#include "chat_internal.h"
#include "oneshot.h"
#include "clocksub.h"
#include "runtime.h"
#include "vision_find.h"
#include "vision.h"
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
#define KEPLER_VERSION "0.2.0"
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
static void history_render(Chat *c) {
    if (!ui_on() || !c->log) return;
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
}

void history_open(Chat *c) {
    if (!c->repl || c->log || !c->cfg.log) return;
    c->log = slog_open(NULL);
    if (!c->log) return;
    const char *v = getenv("KLLM_CHAT_PAGE");
    int page = v && *v ? atoi(v) : 0;
    if (page >= 2 && page <= 5000) c->page = page;
    c->paged = 0;
    c->view_end = slog_count(c->log);
    journal_meta_write(c);
    if (c->cfg.keep_auto) sessions_auto_prune(c);
}

void history_close(Chat *c) {
    if (c->log) slog_close(c->log);
    c->log = NULL;
    c->paged = 0;
}

// Load one page older (-1) or newer (+1). Returns 1 when the transcript was
// rebuilt, 0 when there is nothing in that direction.
static int history_page(Chat *c, int dir) {
    if (!c->log || !ui_on()) return 0;
    int n = slog_count(c->log), page = history_page_records(c);
    int end = c->view_end > n ? n : c->view_end;
    if (dir < 0) {
        if (end <= page) return 0;        // [0, end) is already all there is
        end -= page;
    } else {
        if (end >= n) return 0;
        end += page;
        if (end > n) end = n;
    }
    c->view_end = end;
    c->paged = end < n;
    history_render(c);
    return 1;
}

// Back to the live tail: called when a turn starts, so a page somebody left
// on screen never swallows the new prompt.
void history_live(Chat *c) {
    if (!c->log || !c->paged) return;
    c->paged = 0;
    c->view_end = slog_count(c->log);
    history_render(c);
}

// A scroll reached an edge. Page only in the direction the user asked for:
// a short page can be at both edges at once, and paging back and forth would
// make PgUp/PgDn fight each other.
void history_after_scroll(Chat *c, int dir) {
    if (!ui_on() || !c->log) return;
    if (dir < 0) {
        if (cui_at_top(g_cui)) history_page(c, -1);
    } else if (c->paged && cui_at_bottom(g_cui)) {
        history_page(c, +1);
    }
}

// ---- journal metadata ------------------------------------------------------

// The model/ctx/version tag beside the journal lives in session_log.c, so the
// CLI can list and export sessions without linking the whole chat.

void journal_meta_write(Chat *c) {
    if (!c->log) return;
    slog_meta_write(slog_path(c->log), c->model, chat_ctx(c), KEPLER_VERSION);
}

// ---- saved sessions: /sessions and /resume -------------------------------

typedef struct {
    char path[PATH_MAX];
    time_t mtime;
    int msgs;
    long snap_mb;                // 0 when there is no resume snapshot
    char tag[64];                // "Qwen3.5-4B ctx2048" from the .meta file
    char preview[96];
} SessionEntry;

static int session_cmp(const void *a, const void *b) {
    const SessionEntry *x = a, *y = b;
    if (x->mtime != y->mtime) return x->mtime < y->mtime ? 1 : -1;
    return strcmp(y->path, x->path);
}

// One line of the first message, clipped on a UTF-8 boundary. Journal entries
// can hold a whole file dump; the picker needs a label, not a transcript.
static void session_preview(char *dst, size_t cap, const char *src) {
    size_t n = 0, limit = cap > 4 ? cap - 4 : cap;
    int space = 0, clipped = 0;
    const unsigned char *p = (const unsigned char *)(src ? src : "");
    for (; *p; p++) {
        unsigned char c = *p;
        if (n >= limit) { clipped = 1; break; }
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!space) { dst[n++] = ' '; space = 1; }
            continue;
        }
        dst[n++] = (char)c;
        space = 0;
    }
    dst[n] = 0;
    if (clipped) {
        size_t cut = utf8_floor(dst, n);
        memcpy(dst + cut, " …", 4);
    }
}

static int session_list(SessionEntry **out) {
    *out = NULL;
    char dir[PATH_MAX];
    if (slog_default_dir(dir, sizeof dir) != 0) return 0;
    DIR *d = opendir(dir);
    if (!d) return 0;
    SessionEntry *v = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        size_t l = strlen(e->d_name);
        if (l < 7 || strcmp(e->d_name + l - 6, ".jsonl") != 0) continue;
        char path[PATH_MAX];
        if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >= (int)sizeof path)
            continue;
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        int msgs = 0;
        char *first = NULL;
        if (slog_peek(path, &msgs, &first) != 0 || msgs <= 0) { free(first); continue; }
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            SessionEntry *p = realloc(v, sizeof *p * (size_t)nc);
            if (!p) { free(first); break; }
            v = p;
            cap = nc;
        }
        SessionEntry *s = &v[n];
        memset(s, 0, sizeof *s);
        snprintf(s->path, sizeof s->path, "%s", path);
        s->mtime = st.st_mtime;
        s->msgs = msgs;
        char kv[PATH_MAX + 4];
        struct stat ks;
        if (snprintf(kv, sizeof kv, "%s.kv", path) < (int)sizeof kv &&
            stat(kv, &ks) == 0 && S_ISREG(ks.st_mode) && ks.st_size > 0)
            s->snap_mb = (long)((ks.st_size + 1048575) / 1048576);
        SlogMeta jm;
        if (slog_meta_read(path, &jm) == 0) {
            char mn[40] = "";
            if (jm.model[0]) model_short_name(jm.model, mn, sizeof mn);
            if (jm.ctx > 0)
                snprintf(s->tag, sizeof s->tag, "%s ctx%d", mn, jm.ctx);
            else
                snprintf(s->tag, sizeof s->tag, "%s", mn);
        }
        session_preview(s->preview, sizeof s->preview, first);
        free(first);
        n++;
    }
    closedir(d);
    if (n > 1) qsort(v, (size_t)n, sizeof *v, session_cmp);
    *out = v;
    return n;
}

// ---- retention: /sessions clean -------------------------------------------

typedef struct {
    char path[PATH_MAX];
    char name[NAME_MAX + 1];
    time_t mtime;
    long long bytes;
} PruneEntry;

static int prune_cmp(const void *a, const void *b) {
    const PruneEntry *x = a, *y = b;
    if (x->mtime != y->mtime) return x->mtime < y->mtime ? -1 : 1;
    return strcmp(x->path, y->path);
}

// Remove whole sessions (journal + snapshot + meta), oldest first, by age
// and/or by total size. The journal this process has open is never touched.
// `yes` is the confirmation step: without it only the plan is printed.
// `quiet` (automatic mode) skips the preview and prints only a summary when
// something was actually removed.
static void sessions_prune(Chat *c, int days, int mb, int yes, int quiet) {
    char dir[PATH_MAX];
    if (slog_default_dir(dir, sizeof dir) != 0) {
        if (!quiet) chat_log("[sessions: %s]\n",
                             trc("no journal directory",
                                 "каталог журналов не найден"));
        return;
    }
    DIR *d = opendir(dir);
    if (!d) return;
    const char *cur = c->log ? slog_path(c->log) : NULL;
    PruneEntry *v = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        size_t l = strlen(e->d_name);
        if (l < 7 || strcmp(e->d_name + l - 6, ".jsonl") != 0) continue;
        char path[PATH_MAX];
        if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >=
            (int)sizeof path) continue;
        if (cur && !strcmp(path, cur)) continue;
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        long long bytes = st.st_size;
        static const char *const ext[] = { ".kv", ".meta" };
        for (int i = 0; i < 2; i++) {
            char x[PATH_MAX + 8];
            struct stat xs;
            if (snprintf(x, sizeof x, "%s%s", path, ext[i]) < (int)sizeof x &&
                stat(x, &xs) == 0 && S_ISREG(xs.st_mode))
                bytes += xs.st_size;
        }
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            PruneEntry *p = realloc(v, sizeof *p * (size_t)nc);
            if (!p) break;
            v = p;
            cap = nc;
        }
        snprintf(v[n].path, sizeof v[n].path, "%s", path);
        snprintf(v[n].name, sizeof v[n].name, "%s", e->d_name);
        v[n].mtime = st.st_mtime;
        v[n].bytes = bytes;
        n++;
    }
    closedir(d);
    if (n > 0) qsort(v, (size_t)n, sizeof *v, prune_cmp);
    unsigned char *del = n > 0 ? calloc((size_t)n, 1) : NULL;
    if (n > 0 && !del) { free(v); return; }

    time_t now = time(NULL);
    for (int i = 0; i < n; i++)
        if (days > 0 && now - v[i].mtime > (time_t)days * 86400) del[i] = 1;
    long long limit = mb > 0 ? (long long)mb << 20 : 0, remain = 0;
    for (int i = 0; i < n; i++) if (!del[i]) remain += v[i].bytes;
    for (int i = 0; i < n && limit > 0 && remain > limit; i++) {
        if (del[i]) continue;
        del[i] = 1;
        remain -= v[i].bytes;
    }
    int cnt = 0;
    long long freed = 0;
    for (int i = 0; i < n; i++) if (del[i]) { cnt++; freed += v[i].bytes; }
    long long freed_mb = (freed + 1048575) / 1048576;

    if (cnt == 0) {
        if (!quiet)
            chat_log("[sessions: %s]\n",
                     trc("nothing to remove", "нечего удалять"));
    } else if (!yes) {
        chat_log("[sessions: %d %s, %lld MB]\n", cnt,
                 trc("to remove", "к удалению"), freed_mb);
        int shown = 0;
        for (int i = 0; i < n && shown < 10; i++) {
            if (!del[i]) continue;
            struct tm tm;
            localtime_r(&v[i].mtime, &tm);
            chat_log("  %04d-%02d-%02d %02d:%02d  %6lld MB  %s\n",
                     tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                     tm.tm_hour, tm.tm_min,
                     (v[i].bytes + 1048575) / 1048576, v[i].name);
            shown++;
        }
        if (cnt > shown)
            chat_log("  ... %d %s\n", cnt - shown, trc("more", "ещё"));
        if (days > 0 && days != c->cfg.keep_days)
            chat_log("[%s /sessions clean %d yes]\n",
                     trc("delete with", "удалить:"), days);
        else
            chat_log("[%s]\n", trc("run /sessions clean yes to delete",
                                   "удалить: /sessions clean yes"));
    } else {
        int removed = 0;
        for (int i = 0; i < n; i++) {
            if (!del[i]) continue;
            static const char *const ext[] = { "", ".kv", ".meta" };
            for (int k = 0; k < 3; k++) {
                char x[PATH_MAX + 8];
                if (snprintf(x, sizeof x, "%s%s", v[i].path, ext[k]) <
                    (int)sizeof x)
                    remove(x);
            }
            removed++;
        }
        chat_log("[sessions: %s %d, %lld MB]\n",
                 trc("removed", "удалено"), removed, freed_mb);
    }
    free(del);
    free(v);
}

void sessions_auto_prune(Chat *c) {
    sessions_prune(c, c->cfg.keep_days, c->cfg.keep_mb, 1, 1);
}

void sessions_command(Chat *c, const char *arg) {
    if (arg && !strncmp(arg, "clean", 5)) {
        const char *p = arg + 5;
        int yes = 0, days = -1;
        while (*p) {
            while (*p == ' ') p++;
            if (!*p) break;
            if (!strncmp(p, "yes", 3) && (p[3] == 0 || p[3] == ' ')) {
                yes = 1;
                p += 3;
            } else if (*p >= '0' && *p <= '9') {
                days = atoi(p);
                while (*p >= '0' && *p <= '9') p++;
            } else {
                break;
            }
        }
        if (days < 0) days = c->cfg.keep_days;
        sessions_prune(c, days, c->cfg.keep_mb, yes, 0);
        return;
    }
    SessionEntry *v = NULL;
    int n = session_list(&v);
    char dir[PATH_MAX];
    if (n <= 0) {
        if (slog_default_dir(dir, sizeof dir) == 0)
            chat_log("[sessions: %s %s]\n",
                     trc("none saved in", "нет сохранённых в"), dir);
        else
            chat_log("[sessions: %s]\n",
                     trc("no journal directory", "каталог журналов не найден"));
        free(v);
        return;
    }
    slog_default_dir(dir, sizeof dir);
    chat_log("[sessions in %s]\n", dir);
    for (int i = 0; i < n && i < 20; i++) {
        struct tm tm;
        localtime_r(&v[i].mtime, &tm);
        char kvm[20] = "";
        if (v[i].snap_mb > 0)
            snprintf(kvm, sizeof kvm, "  kv %ldM", v[i].snap_mb);
        chat_log("  %2d) %04d-%02d-%02d %02d:%02d  %5d %s%s%s%s  %s\n",
                 i + 1, tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                 tm.tm_hour, tm.tm_min, v[i].msgs,
                 trc("msgs", "сообщ."), kvm,
                 v[i].tag[0] ? "  " : "", v[i].tag, v[i].preview);
    }
    if (n > 20) chat_log("  ... %d %s\n", n - 20, trc("more", "ещё"));
    chat_log("[%s]\n", trc("resume with /resume N or /resume PATH",
                           "продолжить: /resume N или /resume PATH"));
    free(v);
}

typedef struct { char *role, *text; } ResumeMsg;

static void resume_free(ResumeMsg *m, int n) {
    for (int i = 0; i < n; i++) { free(m[i].role); free(m[i].text); }
}

// Newest `max` records that fit `budget` bytes, returned in chronological
// order. A lone oversized last message is still kept: dropping it would make
// /resume silently lose the answer the user is looking at.
static int resume_load(SessionLog *l, int n, int max, size_t budget,
                       ResumeMsg *out, int *full) {
    int got = 0;
    size_t bytes = 0;
    if (full) *full = 0;
    for (int i = n - 1; i >= 0 && got < max; i--) {
        char *r = NULL, *t = NULL;
        if (slog_read(l, i, &r, &t) != 0) { free(r); free(t); break; }
        size_t len = strlen(t ? t : "");
        if (got > 0 && bytes + len > budget) { free(r); free(t); break; }
        out[got].role = r;
        out[got].text = t;
        got++;
        bytes += len;
    }
    for (int a = 0, b = got - 1; a < b; a++, b--) {
        ResumeMsg t = out[a]; out[a] = out[b]; out[b] = t;
    }
    // Starting on a tool result without its call confuses the model; fold it
    // into the first kept turn instead.
    int drop = 0;
    while (drop < got - 1 && out[drop].role && !strcmp(out[drop].role, "tool")) drop++;
    if (drop) {
        resume_free(out, drop);
        memmove(out, out + drop, sizeof *out * (size_t)(got - drop));
        got -= drop;
    }
    // "Full" means this is the whole journal, not a tail cut by the message
    // cap, the byte budget or a leading tool result. Only then does the live
    // KV correspond to the journal's first token and a snapshot make sense.
    if (full) *full = !drop && got == n;
    return got;
}

// Render history [m, m+n) with the system prompt and the mode rules, then cut
// the "assistant is next" header chat_prompt_mode() appends. The live KV after
// a normal turn ends at <|im_end|>; the next turn supplies its own leading
// newline, so keeping the header would leave an empty assistant turn.
static char *render_resume(Chat *c, const ResumeMsg *m, int n) {
    char *rules = mode_rules_alloc(c);
    size_t cap = 65536;
    if (c->sys) cap += strlen(c->sys);
    if (rules) cap += strlen(rules);
    for (int i = 0; i < n; i++) cap += strlen(m[i].text ? m[i].text : "") + 32;
    for (int i = 0; i < c->ntools; i++)
        cap += strlen(c->tools[i].name ? c->tools[i].name : "") +
               strlen(c->tools[i].description ? c->tools[i].description : "") +
               strlen(c->tools[i].spec ? c->tools[i].spec : "") + 64;
    char *sysbuf = malloc(cap), *out = malloc(cap);
    ChatMsg *msgs = calloc((size_t)n + 1, sizeof *msgs);
    if (!sysbuf || !out || !msgs) {
        free(sysbuf); free(out); free(msgs); free(rules);
        return NULL;
    }
    size_t sn = 0;
    sysbuf[0] = 0;
    if (c->sys && *c->sys)
        sn += (size_t)snprintf(sysbuf + sn, cap - sn, "%s", c->sys);
    if (rules)
        sn += (size_t)snprintf(sysbuf + sn, cap - sn, "%s%s",
                               sn ? "\n\n" : "", rules);
    int nm = 0;
    if (sn) msgs[nm++] = (ChatMsg){ "system", sysbuf };
    for (int i = 0; i < n; i++) msgs[nm++] = (ChatMsg){ m[i].role, m[i].text };
    int ok = chat_prompt_mode(msgs, nm, c->tools, c->ntools,
                              c->cmode ? c->cmode : CHAT_MODE_QWEN,
                              c->think, out, cap) >= 0;
    free(sysbuf);
    free(msgs);
    free(rules);
    if (!ok) { free(out); return NULL; }
    char *last = NULL;
    for (char *p = out; (p = strstr(p, "<|im_start|>assistant")) != NULL; p++)
        last = p;
    if (last) {
        char *cut = last;
        if (cut > out && cut[-1] == '\n') cut--;
        *cut = 0;
    } else {
        size_t l = strlen(out);
        while (l > 0 && out[l - 1] == '\n') out[--l] = 0;
    }
    return out;
}

// ---- per-session KV snapshot ---------------------------------------------

// The snapshot lives beside the journal: chat-....jsonl -> chat-....jsonl.kv.
// It is a prefix of the token stream, not a copy of the transcript, so it is
// only useful together with that exact journal file.
static char *snap_path_for(const char *journal) {
    if (!journal || !*journal) return NULL;
    size_t n = strlen(journal) + 4;
    char *p = malloc(n);
    if (p) snprintf(p, n, "%s.kv", journal);
    return p;
}

void snapshot_save(Chat *c) {
    if (c->snap_off || !c->log || c->rem) return;   // remote has no local KV
    const char *e = getenv("KLLM_CHAT_SNAP");
    if (e && (*e == '0' || *e == 'n' || *e == 'N')) { c->snap_off = 1; return; }
    if (!c->cfg.snap) return;
    RtSnap *s = rt_snapshot(c->rt);
    if (!s) return;              // CPU-only or OOM: prefill still works
    char *p = snap_path_for(slog_path(c->log));
    int rc = p ? rt_snapshot_save(s, p) : -1;
    free(p);
    rt_snapshot_free(s);
    if (rc == 0) { c->snap_fail = 0; c->snap_turn = c->turn_no; return; }
    if (++c->snap_fail >= 2) {
        c->snap_off = 1;
        chat_log("[snapshot: %s]\n", trc("disabled after write errors",
                                          "отключён после ошибок записи"));
    }
}

// A snapshot of a long 4B context is tens of megabytes, so rewriting it after
// every turn would dominate a slow disk. Save the first turns (a short session
// is the common way to test /resume), then every few turns; the process also
// saves once on exit. A crash in between only costs a tail prefill, which is
// exactly the no-snapshot path.
static int snap_every_n(const Chat *c) {
    const char *v = getenv("KLLM_CHAT_SNAP_EVERY");
    int n = v && *v ? atoi(v) : c->cfg.snap_every;
    if (n < 1) n = 1;
    if (n > 50) n = 50;
    return n;
}

void snapshot_maybe_save(Chat *c) {
    if (c->snap_off || !c->log || !c->cfg.snap || c->rem) return;
    int every = snap_every_n(c);
    if (c->turn_no > 2 && c->turn_no - c->snap_turn < every) return;
    snapshot_save(c);
}

void snapshot_forget(Chat *c) {
    char *p = c->log ? snap_path_for(slog_path(c->log)) : NULL;
    if (p) remove(p);
    free(p);
}

// Rebuild the token ids the live session had after the last kept turn.
//
// The live path never encodes one long transcript: the first turn is encoded
// with the system prompt, every later user/tool turn is encoded as
// "\n" + chat_prompt_mode(...), and the assistant text is fed token by token
// followed by EOS. Encoding the whole rendered prompt in one call tokenizes
// the seams differently (a lone newline after <|im_end|> may merge or not), so
// the KV snapshot would never match a multi-turn journal. Mirror the per-turn
// pieces here; the model sees the same text, in the same chunking.
static int resume_ids_chunked(Chat *c, const ResumeMsg *m, int keep,
                              int *ids, int cap) {
    if (!m || keep <= 0 || !ids || cap <= 0) return -1;
    if (!m[0].role || strcmp(m[0].role, "user")) return -1;  // window seam
    c->mode_dirty = 0;
    int k = 0;
    for (int i = 0; i < keep; ) {
        const char *role = m[i].role ? m[i].role : "user";
        char *piece = NULL;
        if (!strcmp(role, "assistant")) {
            size_t l = strlen(m[i].text ? m[i].text : "");
            piece = malloc(l + 1);
            if (!piece) return -1;
            memcpy(piece, m[i].text ? m[i].text : "", l + 1);
            i++;
        } else if (!strcmp(role, "tool")) {
            // Consecutive results share one envelope, as make_tool_prompt
            // does in the live loop.
            int j = i;
            while (j < keep && m[j].role && !strcmp(m[j].role, "tool")) j++;
            ChatMsg *tm = calloc((size_t)(j - i), sizeof *tm);
            if (!tm) return -1;
            for (int t = i; t < j; t++) {
                tm[t - i].role = "tool";
                tm[t - i].content = m[t].text ? m[t].text : "";
            }
            piece = make_tool_prompt(c, tm, j - i);
            free(tm);
            if (!piece) return -1;
            i = j;
        } else {
            piece = make_turn_prompt(c, m[i].text ? m[i].text : "", i == 0);
            if (!piece) return -1;
            i++;
        }
        int n = rt_encode(c->rt, piece, ids + k, cap - k);
        free(piece);
        if (n < 0) return -1;
        k += n;
        if (!strcmp(role, "assistant")) {
            int e = rt_eos(c->rt);
            if (e < 0 || k >= cap) return -1;
            ids[k++] = e;
        }
    }
    return k;
}

int resume_session(Chat *c, char *arg) {
    if (c->rem) {
        chat_log("[resume: not available with a remote engine; use /reset]\n");
        return 0;
    }
    if (!*arg) {
        chat_log("[usage: /resume N|PATH   (see /sessions)]\n");
        return 0;
    }
    char path[PATH_MAX] = "";
    SessionEntry *v = NULL;
    int nv = session_list(&v);
    char *end = NULL;
    long idx = strtol(arg, &end, 10);
    if (end && *end == 0 && idx >= 1) {
        if (idx > nv) {
            chat_log("[resume: %s %ld; /sessions %s %d]\n",
                     trc("no session", "нет сессии"), idx,
                     trc("lists", "показывает"), nv);
            free(v);
            return 0;
        }
        snprintf(path, sizeof path, "%s", v[idx - 1].path);
    } else {
        struct stat st;
        if (stat(arg, &st) == 0) {
            snprintf(path, sizeof path, "%s", arg);
        } else {
            char dir[PATH_MAX];
            if (slog_default_dir(dir, sizeof dir) != 0 ||
                snprintf(path, sizeof path, "%s/%s", dir, arg) >= (int)sizeof path) {
                chat_log("[resume: %s]\n", trc("bad path", "неверный путь"));
                free(v);
                return 0;
            }
        }
    }
    free(v);
    if (c->log && !strcmp(slog_path(c->log), path)) {
        chat_log("[resume: %s]\n", trc("this session is already open",
                                       "эта сессия уже открыта"));
        return 0;
    }

    SessionLog *l = slog_open_path(path);
    if (!l) {
        chat_log("[resume: %s %s]\n", trc("cannot open", "не удалось открыть"), path);
        return 0;
    }
    int n = slog_count(l);
    int ctx = rt_n_ctx(c->rt);
    SlogMeta jm;
    int have_meta = slog_meta_read(path, &jm) == 0;
    if (have_meta) {
        if (jm.ctx > 0 && jm.ctx != ctx)
            chat_log("[resume: %s %d, %s %d]\n",
                     trc("saved with ctx", "сохранена с ctx"), jm.ctx,
                     trc("now", "сейчас"), ctx);
        if (jm.model[0] && c->model && strcmp(jm.model, c->model)) {
            char a[48], b[48];
            model_short_name(jm.model, a, sizeof a);
            model_short_name(c->model, b, sizeof b);
            if (strcmp(a, b))
                chat_log("[resume: %s %s, %s %s]\n",
                         trc("saved with", "сохранена с"), a,
                         trc("now", "сейчас"), b);
        }
    }
    if (n <= 0) {
        if (c->log) slog_close(c->log);
        ctx_clear(c);
        c->log = l;
        if (!have_meta) journal_meta_write(c);
        c->view_end = 0;
        c->paged = 0;
        history_render(c);
        chat_log("[resumed %s (0 msgs)]\n", path);
        return 1;
    }

    int maxmsgs = 64;
    size_t budget = ctx > 0 ? (size_t)ctx * 3 * 55 / 100 : 16384;
    ResumeMsg *m = calloc((size_t)maxmsgs, sizeof *m);
    if (!m) { slog_close(l); return 0; }
    int full = 0;
    int got = resume_load(l, n, maxmsgs, budget, m, &full);
    if (got <= 0) {
        free(m);
        slog_close(l);
        chat_log("[resume: %s]\n", trc("cannot read the journal", "не читается журнал"));
        return 0;
    }

    int *ids = ctx > 0 ? malloc(sizeof(int) * (size_t)ctx) : NULL;
    char *prompt = NULL;
    int k = -1, keep = got;
    if (ids) {
        while (keep > 0) {
            free(prompt);
            prompt = render_resume(c, m + (got - keep), keep);
            if (!prompt) { keep--; continue; }
            k = rt_encode(c->rt, prompt, ids, ctx);
            if (k > 0 && k < ctx && (!ctx || k <= ctx * 85 / 100)) break;
            k = -1;
            keep--;
            while (keep > 0 && m[got - keep].role &&
                   !strcmp(m[got - keep].role, "tool")) keep--;
        }
    }
    // Prefer the per-turn chunking of the live session, so a snapshot can
    // match; fall back to the single-render ids when the window starts on
    // an assistant message or the model has no EOS token.
    int kc = k > 0 ? resume_ids_chunked(c, m + (got - keep), keep, ids, ctx) : -1;
    free(prompt);
    if (kc > 0) k = kc;
    if (k <= 0) {
        resume_free(m, got);
        free(m);
        free(ids);
        slog_close(l);
        chat_log("[resume: %s]\n", trc("the saved tail does not fit this context; "
                                      "use /ctx with a larger window",
                                      "хвост сессии не влезает в контекст; "
                                      "увеличьте /ctx"));
        return 0;
    }

    if (c->log) slog_close(c->log);
    ctx_clear(c);
    c->log = l;
    if (!have_meta) journal_meta_write(c);
    for (int i = got - keep; i < got; i++)
        hist_add(c, m[i].role, m[i].text);

    // Restore the KV/recurrent prefix saved by the process that last used
    // this journal. A snapshot may be older than the tail (it is taken after
    // a whole turn), so it only has to be a prefix of the re-encoded prompt.
    // A tail window that is not the whole journal cannot correspond to the
    // journal's first token, so it neither restores nor overwrites a snapshot.
    int full_window = full && keep == got;
    int rc = -1, from_snap = 0;
    char *kp = full_window ? snap_path_for(path) : NULL;
    RtSnap *snap = kp ? rt_snapshot_load(c->rt, kp) : NULL;
    free(kp);
    if (snap) {
        int sl = rt_snapshot_match(snap, ids, k);
        if (sl > 0 && rt_restore(c->rt, snap) == 0) {
            if (sl < k) {
                if (rt_prefill(c->rt, ids + sl, k - sl) == 0) {
                    rc = 0;
                    from_snap = sl;
                } else {
                    rt_reset(c->rt);
                }
            } else {
                rc = 0;
                from_snap = sl;
            }
        }
        // A stale or incompatible file only costs disk; drop it so the next
        // turn writes a clean one.
        if (from_snap == 0) snapshot_forget(c);
        rt_snapshot_free(snap);
    }
    if (rc != 0) rc = rt_prefill(c->rt, ids, k);

    c->started = rc == 0;
    c->mode_dirty = 0;
    // The journal changed, so snapshots are meaningful again even if an
    // earlier /reset or compaction had turned them off in this process. A
    // truncated window keeps them off: the live KV starts mid-journal, and
    // saving it would only clobber the full-journal snapshot on disk.
    c->snap_off = !full_window;
    c->snap_fail = 0;
    c->snap_turn = c->turn_no;
    c->view_end = n;
    c->paged = 0;
    history_render(c);
    resume_free(m, got);
    free(m);
    free(ids);
    if (rc != 0)
        chat_log("[resume: %s]\n", trc("journal loaded, but context prefill failed",
                                       "журнал загружен, но контекст не собран"));
    if (from_snap > 0 && from_snap < k)
        chat_log("[resumed %s: %d msgs, %d kept, %d tokens, snapshot %d + %d]\n",
                 path, n, keep, k, from_snap, k - from_snap);
    else if (from_snap > 0)
        chat_log("[resumed %s: %d msgs, %d kept, %d tokens, snapshot]\n",
                 path, n, keep, k);
    else
        chat_log("[resumed %s: %d msgs, %d kept, %d tokens]\n", path, n, keep, k);
    return 1;
}

void hist_clear(Chat *c) {
    for (int i = 0; i < c->n_hist; i++) { free(c->h_role[i]); free(c->h_text[i]); }
    c->n_hist = 0;
}

// Add one message to the in-RAM window without touching the journal. /resume
// uses this to rebuild the live history from a file it is already reading.
void hist_add(Chat *c, const char *role, const char *text) {
    if (c->n_hist == c->cap_hist) {
        int cap = c->cap_hist ? c->cap_hist * 2 : 16;
        char **r = realloc(c->h_role, sizeof(char *) * (size_t)cap);
        char **t = realloc(c->h_text, sizeof(char *) * (size_t)cap);
        if (!r || !t) return;
        c->h_role = r;
        c->h_text = t;
        c->cap_hist = cap;
    }
    c->h_role[c->n_hist] = strdup(role ? role : "");
    c->h_text[c->n_hist] = strdup(text ? text : "");
    if (c->h_role[c->n_hist] && c->h_text[c->n_hist]) c->n_hist++;
}

void hist_push(Chat *c, const char *role, const char *text) {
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
}

// Newest real answer: the last assistant turn that is not a tool call. Tool
// markup is invisible on screen, so speaking it would say "<function=...>".
const char *last_answer(const Chat *c) {
    for (int i = c->n_hist - 1; i >= 0; i--) {
        const char *role = c->h_role[i], *text = c->h_text[i];
        if (!role || !text || strcmp(role, "assistant") || !*text) continue;
        if (strstr(text, "<tool_call>") || strstr(text, "<function=")) continue;
        return text;
    }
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
}

static int engine_path_remote(const char *m) {
    return m && (!strncmp(m, "llama://", 8) || !strncmp(m, "cloud://", 8) ||
                 !strncmp(m, "http://", 7) || !strncmp(m, "https://", 8));
}

// Re-resolve the vision projector for a model. Qwen3.5-VL image pads carry
// their per-patch mrope positions on both CPU and GPU paths, so no pin is
// needed; a Gemma 4 projector still needs the CPU text path for embeddings
// and only chat's own pin is undone when switching models.
static void model_vision_env(Chat *c, const char *model) {
    if (c->cpu_auto_vision) {
        unsetenv("KLLM_CPU");
        c->cpu_auto_vision = 0;
    }
    c->mmproj[0] = 0;
    const char *menv = getenv("KEPLER_VISION_MMPROJ");
    const char *explicit = c->mmproj_arg[0] ? c->mmproj_arg
                         : (menv && *menv ? menv : NULL);
    char why[512] = "";
    int mdim = vision_peek_model_dim(model);
    if (vision_find_for_model(model, mdim, explicit, c->mmproj, sizeof c->mmproj,
                              why, sizeof why) != 0)
        c->mmproj[0] = 0;
    const char *vo = getenv("KLLM_VISION");
    int vision_on = !(vo && (*vo == '0' || *vo == 'n' || *vo == 'N'));
    int va = -1;
    if (c->mmproj[0] && vision_on &&
        vision_peek_arch(c->mmproj, &va, NULL, 0) == 0 &&
        va == VISION_ARCH_GEMMA4V) {
        if (!getenv("KLLM_CPU")) c->cpu_auto_vision = 1;
        setenv("KLLM_CPU", "1", 1);
    }
}

int chat_engine_reload(Chat *c, const char *model, int ctx) {
    if (!c || !model || !*model) return -1;
    // Remote engines have their own transport and keep the fatal-failure
    // semantics of the old process: let the caller re-exec for those.
    if (c->rem || engine_path_remote(model)) return 1;

    // Spoken replies run on a background thread that shares this process's
    // CUDA context. Stop and join the current utterance before tearing down
    // the old LLM tensors, or a TTS kernel can race allocator/context reuse
    // (and hold VRAM the new model needs). The old re-exec path also cut
    // speech off on a model/ctx switch, so this keeps the same UX.
    chat_speak_stop();
    chat_speak_wait();

    char old_model[PATH_MAX], new_model[PATH_MAX], err[512] = "";
    snprintf(old_model, sizeof old_model, "%s", c->model ? c->model : "");
    // `model` may alias c->model (e.g. /ctx reloads the current model);
    // keep a private copy before the old name is freed below.
    snprintf(new_model, sizeof new_model, "%s", model);
    int old_ctx = c->ctx > 0 ? c->ctx : chat_ctx(c);

    Runtime *old = c->rt;
    c->rt = NULL;
    vision_free(c->vis);
    c->vis = NULL;
    if (old) rt_free(old);

    model_vision_env(c, new_model);
    Runtime *nrt = rt_new(new_model, ctx > 0 ? ctx : 0);
    if (!nrt) {
        snprintf(err, sizeof err, "%s", rt_last_error());
        if (old_model[0]) {
            model_vision_env(c, old_model);
            c->rt = rt_new(old_model, old_ctx > 0 ? old_ctx : 0);
        }
        if (!c->rt) {
            chat_log("[error: %s]\n", err[0] ? err : "failed to load model");
            chat_log("[engine: %s %s]\n", trc("cannot restore", "не удалось вернуть"),
                     old_model);
            return -1;
        }
        chat_log("[error: %s]\n", err[0] ? err : "failed to load model");
        chat_log("[engine: %s]\n", trc("kept the previous model",
                                       "оставлена прежняя модель"));
        return -1;
    }

    free(c->model);
    c->model = strdup(new_model);
    c->rt = nrt;
    c->ctx = rt_n_ctx(nrt);
    rt_seed(c->rt, c->sp.seed);
    c->last_err[0] = 0;

    c->cmode = CHAT_MODE_GENERIC;
    ChatMsg probe[1] = {{ "user", "hi" }};
    char pb[4096];
    if (rt_chat_prompt(c->rt, probe, 1, pb, sizeof pb, 0) > 0)
        c->cmode = chat_detect_mode(pb);

    // The old KV snapshot belongs to the previous model; the journal now
    // describes the new one. Re-prefill the visible transcript when it fits.
    snapshot_forget(c);
    c->snap_off = 0;
    c->snap_fail = 0;
    c->snap_turn = c->turn_no;
    journal_meta_write(c);

    c->started = 0;
    c->mode_dirty = 1;
    int ctxn = rt_n_ctx(c->rt);
    int total = c->n_hist;
    int keep = total, k = -1;
    int *ids = ctxn > 0 ? malloc(sizeof(int) * (size_t)ctxn) : NULL;
    ResumeMsg *m = total > 0 ? calloc((size_t)total, sizeof *m) : NULL;
    if (ids && m) {
        for (int i = 0; i < total; i++) {
            m[i].role = c->h_role[i];
            m[i].text = c->h_text[i];
        }
        while (keep > 0) {
            const char *r0 = m[total - keep].role;
            if (!r0 || strcmp(r0, "user")) { keep--; continue; }
            k = resume_ids_chunked(c, m + (total - keep), keep, ids, ctxn);
            if (k > 0 && k < ctxn && k <= ctxn * 85 / 100) break;
            k = -1;
            keep--;
        }
        if (k > 0 && rt_prefill(c->rt, ids, k) == 0) {
            c->started = 1;
            c->mode_dirty = 0;
        } else {
            rt_reset(c->rt);
        }
    }
    free(ids);
    free(m);

    char mname[128];
    model_short_name(c->model, mname, sizeof mname);
    if (ui_on()) {
        cui_set_meta(g_cui, mname, chat_backend(c), mode_name(c->mode), chat_ctx(c));
        cui_set_context_used(g_cui, chat_pos(c));
    }
    if (c->started) {
        chat_log("[%s %s (%s, ctx %d, %d msgs, %d tokens)]\n",
                 trc("reloaded", "перезапущено"), mname, chat_backend(c),
                 chat_ctx(c), keep, k);
    } else if (total > 0) {
        chat_log("[%s %s (%s, ctx %d); %s]\n",
                 trc("reloaded", "перезапущено"), mname, chat_backend(c),
                 chat_ctx(c), trc("history does not fit, context starts fresh",
                                  "история не влезает, контекст с чистого листа"));
    } else {
        chat_log("[%s %s (%s, ctx %d)]\n",
                 trc("reloaded", "перезапущено"), mname, chat_backend(c),
                 chat_ctx(c));
    }
    return 0;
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

static void jesc(FILE *f, const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", f); break;
        case '\\': fputs("\\\\", f); break;
        case '\n': fputs("\\n", f); break;
        case '\r': fputs("\\r", f); break;
        case '\t': fputs("\\t", f); break;
        default:
            if (*p < 0x20) fprintf(f, "\\u%04x", *p);
            else fputc(*p, f);
        }
    }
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
    jesc(s->f, role ? role : "");
    fputs("\",\"content\":\"", s->f);
    jesc(s->f, text ? text : "");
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
    fputs("{\"model\":\"", f); jesc(f, c->model ? c->model : ""); fputs("\",\"messages\":[", f);
    int first = 1, count = 0;
    if (c->sys) { fputs("{\"role\":\"system\",\"content\":\"", f); jesc(f, c->sys); fputs("\"}", f); first = 0; count++; }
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
            jesc(f, c->summary);
            fputs("\"}", f);
            count++;
        }
        for (int i = 0; i < c->n_hist; i++) {
            if (!first) fputc(',', f);
            first = 0;
            fputs("{\"role\":\"", f); jesc(f, c->h_role[i]);
            fputs("\",\"content\":\"", f); jesc(f, c->h_text[i]); fputs("\"}", f);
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
