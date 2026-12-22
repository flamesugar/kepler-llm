// chat_resume.c — saved sessions (/sessions), retention, KV snapshots and
// /resume, split out of chat_session.c.
#include "chat_internal.h"
#include "chat_engine.h"
#include "kl_util.h"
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
#include <unistd.h>

#ifndef KEPLER_VERSION
#define KEPLER_VERSION "0.4.1"
#endif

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
        if (!slog_is_journal_name(e->d_name)) continue;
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
        s->snap_mb = slog_snap_mb(path);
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
        if (!slog_is_journal_name(e->d_name)) continue;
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

typedef struct { char *role, *text; long long ts; } ResumeMsg;

static void resume_free(ResumeMsg *m, int n) {
    for (int i = 0; i < n; i++) { free(m[i].role); free(m[i].text); }
}

// Number of leading tool-result messages, capped at `max_drop`.
static int tool_prefix_len(const ResumeMsg *m, int max_drop) {
    int drop = 0;
    while (drop < max_drop && m[drop].role && !strcmp(m[drop].role, "tool"))
        drop++;
    return drop;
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
        long long ts = 0;
        if (slog_read_ts(l, i, &r, &t, &ts) != 0) { free(r); free(t); break; }
        size_t len = strlen(t ? t : "");
        if (got > 0 && bytes + len > budget) { free(r); free(t); break; }
        out[got].role = r;
        out[got].text = t;
        out[got].ts = ts;
        got++;
        bytes += len;
    }
    for (int a = 0, b = got - 1; a < b; a++, b--) {
        ResumeMsg t = out[a]; out[a] = out[b]; out[b] = t;
    }
    // Starting on a tool result without its call confuses the model; fold it
    // into the first kept turn instead.
    int drop = tool_prefix_len(out, got > 1 ? got - 1 : 0);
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

// Tokenize one prompt piece with whichever backend owns the session.
static int chat_encode_ids(Chat *c, const char *text, int *ids, int cap) {
    if (c->rem) {
        int *v = NULL, n = 0;
        if (remote_tokenize(c->rem, text, &v, &n)) return -1;
        if (n > cap) { free(v); return -1; }
        if (n > 0) memcpy(ids, v, sizeof(int) * (size_t)n);
        free(v);
        return n;
    }
    return rt_encode(c->rt, text, ids, cap);
}

static int chat_eos_id(Chat *c) {
    if (c->rem) return remote_eos(c->rem);
    return rt_eos(c->rt);
}

static char *abs_snap_path(const char *p) {
    if (!p || !*p) return NULL;
    if (p[0] == '/') return strdup(p);
    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof cwd)) return NULL;
    size_t n = strlen(cwd) + strlen(p) + 2;
    char *out = malloc(n);
    if (out) snprintf(out, n, "%s/%s", cwd, p);
    return out;
}

void snapshot_save(Chat *c) {
    if (c->snap_off || !c->log) return;
    const char *e = getenv("KLLM_CHAT_SNAP");
    if (e && (*e == '0' || *e == 'n' || *e == 'N')) { c->snap_off = 1; return; }
    if (!c->cfg.snap) return;
    char *p = snap_path_for(slog_path(c->log));
    int rc = -1;
    if (c->rem) {
        // Cloud gateways have no local KV to persist.
        if (c->model && !strncmp(c->model, "cloud://", 8)) { free(p); return; }
        char *ap = abs_snap_path(p);
        char err[256] = "";
        int tok = 0;
        if (ap) rc = remote_snapshot_save(c->rem, ap, &tok, err, sizeof err);
        free(ap);
    } else {
        RtSnap *s = rt_snapshot(c->rt);
        if (!s) { free(p); return; }   // CPU-only or OOM: prefill still works
        if (p) rc = rt_snapshot_save(s, p);
        rt_snapshot_free(s);
    }
    free(p);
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
    if (c->snap_off || !c->log || !c->cfg.snap) return;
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
            piece = make_turn_prompt_at(c, m[i].text ? m[i].text : "", i == 0,
                                        (time_t)m[i].ts);
            if (!piece) return -1;
            i++;
        }
        int n = chat_encode_ids(c, piece, ids + k, cap - k);
        free(piece);
        if (n < 0) return -1;
        k += n;
        if (!strcmp(role, "assistant")) {
            int e = chat_eos_id(c);
            if (e < 0 || k >= cap) return -1;
            ids[k++] = e;
        }
    }
    return k;
}

// Rebuild the exact transcript text a remote session has sent so far: first
// turn prompt, assistant reply, <|im_end|>, then "\n" + next turn prompt, ...
// This mirrors how remote_generate appends to r->hist, without the chat-level
// rendering differences of a single whole-transcript render.
static char *resume_remote_text(Chat *c, const ResumeMsg *m, int keep) {
    if (!m || keep <= 0) return NULL;
    if (!m[0].role || strcmp(m[0].role, "user")) return NULL;  // window seam
    KlBuf b = {0};
    c->mode_dirty = 0;
    for (int i = 0; i < keep; ) {
        const char *role = m[i].role ? m[i].role : "user";
        char *piece = NULL;
        int is_asst = 0;
        if (!strcmp(role, "assistant")) {
            piece = strdup(m[i].text ? m[i].text : "");
            is_asst = 1;
            i++;
        } else if (!strcmp(role, "tool")) {
            int j = i;
            while (j < keep && m[j].role && !strcmp(m[j].role, "tool")) j++;
            ChatMsg *tm = calloc((size_t)(j - i), sizeof *tm);
            if (!tm) { kl_buf_free(&b); return NULL; }
            for (int t = i; t < j; t++) {
                tm[t - i].role = "tool";
                tm[t - i].content = m[t].text ? m[t].text : "";
            }
            piece = make_tool_prompt(c, tm, j - i);
            free(tm);
            i = j;
        } else {
            piece = make_turn_prompt_at(c, m[i].text ? m[i].text : "", i == 0,
                                        (time_t)m[i].ts);
            i++;
        }
        if (!piece) { kl_buf_free(&b); return NULL; }
        int bad = kl_buf_s(&b, piece);
        free(piece);
        if (bad) { kl_buf_free(&b); return NULL; }
        if (is_asst && kl_buf_s(&b, "<|im_end|>")) { kl_buf_free(&b); return NULL; }
    }
    return b.p ? b.p : strdup("");
}

// The server returns HTTP 404 (file gone) or 409 (model/ctx/tokens mismatch)
// when a stored snapshot cannot be used; such a file is stale and safe to
// remove locally. Transport errors are not a reason to delete it.
static int snap_error_stale(const char *err) {
    return err && (strstr(err, "HTTP 404") || strstr(err, "HTTP 409"));
}

// Resolve a /resume argument (1-based index from /sessions or a journal
// path/name) to a journal path. Returns 1 when a path was produced.
int resume_find_path(const char *arg, char *out, size_t cap) {
    if (!arg || !*arg || !out || cap == 0) return 0;
    out[0] = 0;
    SessionEntry *v = NULL;
    int nv = session_list(&v);
    char *end = NULL;
    long idx = strtol(arg, &end, 10);
    if (end && *end == 0 && idx >= 1) {
        int ok = idx <= nv;
        if (ok) snprintf(out, cap, "%s", v[idx - 1].path);
        free(v);
        return ok;
    }
    free(v);
    struct stat st;
    if (stat(arg, &st) == 0) {
        snprintf(out, cap, "%s", arg);
        return 1;
    }
    char dir[PATH_MAX];
    if (slog_default_dir(dir, sizeof dir) != 0) return 0;
    if (snprintf(out, cap, "%s/%s", dir, arg) >= (int)cap) return 0;
    return 1;
}

int resume_session_ex(Chat *c, char *arg, int quiet) {
    if (!*arg) {
        if (!quiet) chat_log("[usage: /resume N|PATH   (see /sessions)]\n");
        return 0;
    }
    char path[PATH_MAX] = "";
    SessionEntry *v = NULL;
    int nv = session_list(&v);
    char *end = NULL;
    long idx = strtol(arg, &end, 10);
    if (end && *end == 0 && idx >= 1) {
        if (idx > nv) {
            if (!quiet) chat_log("[resume: %s %ld; /sessions %s %d]\n",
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
                if (!quiet) chat_log("[resume: %s]\n", trc("bad path", "неверный путь"));
                free(v);
                return 0;
            }
        }
    }
    free(v);
    if (c->log && !strcmp(slog_path(c->log), path)) {
        if (!quiet) chat_log("[resume: %s]\n", trc("this session is already open",
                                       "эта сессия уже открыта"));
        return 0;
    }

    SessionLog *l = slog_open_path(path);
    if (!l) {
        if (!quiet) chat_log("[resume: %s %s]\n", trc("cannot open", "не удалось открыть"), path);
        return 0;
    }
    int n = slog_count(l);
    int ctx = chat_ctx(c);
    SlogMeta jm;
    int have_meta = slog_meta_read(path, &jm) == 0;
    if (have_meta) {
        if (jm.ctx > 0 && jm.ctx != ctx)
            if (!quiet) chat_log("[resume: %s %d, %s %d]\n",
                     trc("saved with ctx", "сохранена с ctx"), jm.ctx,
                     trc("now", "сейчас"), ctx);
        if (jm.model[0] && c->model && strcmp(jm.model, c->model)) {
            char a[48], b[48];
            model_short_name(jm.model, a, sizeof a);
            model_short_name(c->model, b, sizeof b);
            if (strcmp(a, b))
                if (!quiet) chat_log("[resume: %s %s, %s %s]\n",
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
        if (!quiet) chat_log("[resumed %s (0 msgs)]\n", path);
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
        if (!quiet) chat_log("[resume: %s]\n", trc("cannot read the journal", "не читается журнал"));
        return 0;
    }

    // Cloud gateways have no /tokenize, so the transcript is only measured
    // by the client-side estimate and resumed without a KV snapshot.
    int cloud = c->rem && c->model && !strncmp(c->model, "cloud://", 8);
    int *ids = ctx > 0 && !cloud ? malloc(sizeof(int) * (size_t)ctx) : NULL;
    char *prompt = NULL, *rtext = NULL;
    int k = -1, keep = got;
    if (ids && c->rem) {
        // A remote session sends one growing transcript string to the engine,
        // so encode the reconstructed text in one piece to match what the
        // engine will tokenize on the next /completion call.
        while (keep > 0) {
            free(rtext);
            rtext = resume_remote_text(c, m + (got - keep), keep);
            if (!rtext) {
                keep--;
                keep -= tool_prefix_len(m + (got - keep), keep);
                continue;
            }
            k = chat_encode_ids(c, rtext, ids, ctx);
            if (k > 0 && k < ctx && k <= ctx * 85 / 100) break;
            k = -1;
            keep--;
            keep -= tool_prefix_len(m + (got - keep), keep);
        }
    } else if (cloud) {
        while (keep > 0) {
            free(rtext);
            rtext = resume_remote_text(c, m + (got - keep), keep);
            if (!rtext) {
                keep--;
                keep -= tool_prefix_len(m + (got - keep), keep);
                continue;
            }
            k = remote_token_count(c->rem, rtext);
            if (k > 0 && (!ctx || (k < ctx && k <= ctx * 85 / 100))) break;
            k = -1;
            keep--;
            keep -= tool_prefix_len(m + (got - keep), keep);
        }
    } else if (ids) {
        while (keep > 0) {
            free(prompt);
            prompt = render_resume(c, m + (got - keep), keep);
            if (!prompt) { keep--; continue; }
            k = rt_encode(c->rt, prompt, ids, ctx);
            if (k > 0 && k < ctx && (!ctx || k <= ctx * 85 / 100)) break;
            k = -1;
            keep--;
            keep -= tool_prefix_len(m + (got - keep), keep);
        }
    }
    if (!c->rem) {
        // Prefer the per-turn chunking of the live session, so a snapshot can
        // match; fall back to the single-render ids when the window starts on
        // an assistant message or the model has no EOS token.
        int kc = k > 0 ? resume_ids_chunked(c, m + (got - keep), keep, ids, ctx) : -1;
        if (kc > 0) k = kc;
    }
    free(prompt);
    if (k <= 0) {
        resume_free(m, got);
        free(m);
        free(ids);
        free(rtext);
        slog_close(l);
        if (!quiet) chat_log("[resume: %s]\n", trc("the saved tail does not fit this context; "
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
    if (c->rem) {
        if (remote_set_history(c->rem, rtext ? rtext : "") >= 0) rc = 0;
        if (rc == 0 && full_window && !cloud) {
            char *kp = snap_path_for(path);
            char *ap = abs_snap_path(kp);
            free(kp);
            if (ap) {
                int st = 0;
                char serr[256] = "";
                if (remote_snapshot_load(c->rem, ap, ids, k, &st, serr, sizeof serr) == 0 &&
                    st > 0) {
                    from_snap = st;
                } else if (snap_error_stale(serr)) {
                    snapshot_forget(c);
                }
                free(ap);
            }
        }
    } else {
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
    }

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
    free(rtext);
    if (rc != 0)
        if (!quiet) chat_log("[resume: %s]\n", trc("journal loaded, but context prefill failed",
                                       "журнал загружен, но контекст не собран"));
    if (!quiet) {
        if (from_snap > 0 && from_snap < k)
            chat_log("[resumed %s: %d msgs, %d kept, %d tokens, snapshot %d + %d]\n",
                     path, n, keep, k, from_snap, k - from_snap);
        else if (from_snap > 0)
            chat_log("[resumed %s: %d msgs, %d kept, %d tokens, snapshot]\n",
                     path, n, keep, k);
        else
            chat_log("[resumed %s: %d msgs, %d kept, %d tokens]\n",
                     path, n, keep, k);
    }
    return 1;
}

int resume_session(Chat *c, char *arg) { return resume_session_ex(c, arg, 0); }

long long session_journal_size(Chat *c) {
    const char *p = c && c->log ? slog_path(c->log) : NULL;
    struct stat st;
    if (!p || !*p || stat(p, &st) != 0) return -1;
    return (long long)st.st_size;
}

// Undo a parked turn: truncate the journal back to `size` and rebuild the
// live history/KV from the clean journal (silently, as a /resume).
int session_rollback(Chat *c, const char *path, long long size) {
    if (!c || !path || !*path || size < 0) return -1;
    chat_lock();
    if (c->log) { slog_close(c->log); c->log = NULL; }
    chat_unlock();
    if (truncate(path, (off_t)size) != 0) return -1;
    ctx_clear(c);
    char arg[PATH_MAX];
    if (snprintf(arg, sizeof arg, "%s", path) >= (int)sizeof arg) return -1;
    return resume_session_ex(c, arg, 1) ? 0 : -1;
}

// After the worker loads the model for a restored tab, rebuild the journal
// history and KV prefix that were displayed read-only at startup.
int resume_initial_session(Chat *c) {
    if (!c || !c->initial_journal[0]) return 0;
    char path[PATH_MAX];
    snprintf(path, sizeof path, "%s", c->initial_journal);
    c->initial_journal[0] = 0;
    chat_lock();
    if (c->log) { slog_close(c->log); c->log = NULL; }
    chat_unlock();
    char arg[PATH_MAX];
    snprintf(arg, sizeof arg, "%s", path);
    int rc = resume_session_ex(c, arg, 1);
    if (rc) {
        if (ui_on()) history_render(c);
        return 0;
    }
    // Keep a writable journal even when the restore failed, so the queued
    // turn still has somewhere to append its messages.
    chat_lock();
    if (!c->log) c->log = slog_open_path(path);
    chat_unlock();
    return -1;
}

// ---- engine reload over a live session ------------------------------------

static int engine_path_remote(const char *m) {
    return m && (!strncmp(m, "llama://", 8) || !strncmp(m, "cloud://", 8) ||
                 !strncmp(m, "http://", 7) || !strncmp(m, "https://", 8));
}

// Re-resolve the vision projector for a model. Qwen3.5-VL image pads carry
// their per-patch mrope positions on both CPU and GPU paths, so no pin is
// needed; a Gemma 4 projector still needs the CPU text path for embeddings
// and only chat's own pin is undone when switching models.
void model_vision_env(Chat *c, const char *model) {
    if (c->cpu_auto_vision) {
        unsetenv("KLLM_CPU");
        c->cpu_auto_vision = 0;
    }
    if (c->gpu_reserve_auto) {
        unsetenv("KLLM_GPU_RESERVE_MB");
        c->gpu_reserve_auto = 0;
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
    if (c->mmproj[0] && vision_on && !getenv("KLLM_GPU_RESERVE_MB")) {
        setenv("KLLM_GPU_RESERVE_MB", "96", 1);
        c->gpu_reserve_auto = 1;
    }
}

// Rebuild the transcript a remote engine will resend after a model or ctx
// switch. Mirrors /resume: keep the newest user-anchored suffix that fits,
// and start fresh when none does.
static void engine_remote_rebuild(Chat *c, int *keep_out, int *tok_out) {
    *keep_out = 0;
    *tok_out = 0;
    if (c->rem) remote_reset(c->rem);
    c->started = 0;
    c->mode_dirty = 1;
    int total = c->n_hist;
    int ctxn = c->rem ? remote_ctx(c->rem) : 0;
    if (!c->rem || total <= 0 || ctxn <= 0) return;
    ResumeMsg *m = calloc((size_t)total, sizeof *m);
    if (!m) return;
    for (int i = 0; i < total; i++) {
        m[i].role = c->h_role[i];
        m[i].text = c->h_text[i];
    }
    int keep = total, k = -1;
    char *rtext = NULL;
    while (keep > 0) {
        const char *r0 = m[total - keep].role;
        if (!r0 || strcmp(r0, "user")) {
            keep--;
            keep -= tool_prefix_len(m + (total - keep), keep);
            if (keep < 0) keep = 0;
            continue;
        }
        free(rtext);
        rtext = resume_remote_text(c, m + (total - keep), keep);
        if (!rtext) {
            keep--;
            keep -= tool_prefix_len(m + (total - keep), keep);
            if (keep < 0) keep = 0;
            continue;
        }
        k = remote_token_count(c->rem, rtext);
        if (k > 0 && k < ctxn && k <= ctxn * 85 / 100) break;
        k = -1;
        keep--;
        keep -= tool_prefix_len(m + (total - keep), keep);
        if (keep < 0) keep = 0;
    }
    if (k > 0 && rtext && remote_set_history(c->rem, rtext) >= 0) {
        c->started = 1;
        c->mode_dirty = 0;
        *keep_out = keep;
        *tok_out = k;
    }
    free(rtext);
    free(m);
    if (!c->started) c->mode_dirty = 1;
}

// A chat attached to the local `kepler serve` engine can swap models and the
// context window in place: the engine owns the LLM process, so the chat shell
// survives while its remote transport is reopened against the new model.
static int engine_reload_in_place(Chat *c, const char *model, int ctx) {
    char old_model[PATH_MAX], new_model[PATH_MAX];
    snprintf(old_model, sizeof old_model, "%s", c->model ? c->model : "");
    snprintf(new_model, sizeof new_model, "%s", model);
    if (engine_path_remote(new_model)) return 1;
    char mdir[1024];
    int port = chat_engine_running(mdir, sizeof mdir);
    if (port <= 0) return 1;            // engine stopped: re-exec falls back to local
    if (!chat_engine_model_ok(new_model, mdir)) {
        chat_log("[error: %s %s]\n",
                 trc("model is outside the engine's model directory",
                     "модель вне каталога моделей движка"),
                 mdir[0] ? mdir : "");
        chat_log("[engine: %s]\n", trc("kept the previous model",
                                       "оставлена прежняя модель"));
        return -1;
    }
    int old_ctx = c->ctx > 0 ? c->ctx : chat_ctx(c);
    int want_ctx = ctx > 1 ? ctx : old_ctx;
    char resolved[PATH_MAX] = "", err[512] = "";
    if (chat_engine_load(port, new_model, want_ctx, resolved, sizeof resolved,
                         err, sizeof err) != 0) {
        // The failed load may have stopped the old backend; ask the engine
        // for the previous model again so the next turn can keep going.
        if (old_model[0]) {
            char rst[PATH_MAX] = "", ierr[256] = "";
            (void)chat_engine_load(port, old_model, old_ctx, rst, sizeof rst,
                                   ierr, sizeof ierr);
        }
        chat_log("[error: %s]\n", err[0] ? err : "failed to load model");
        chat_log("[engine: %s]\n", trc("kept the previous model",
                                       "оставлена прежняя модель"));
        return -1;
    }
    char url[64];
    snprintf(url, sizeof url, "llama://127.0.0.1:%d", port);
    char rerr[256] = "";
    Remote *nrem = remote_open(url, rerr, sizeof rerr);
    if (!nrem) {
        chat_log("[error: %s]\n", rerr[0] ? rerr : "cannot connect to the engine");
        return -1;
    }
    remote_close(c->rem);
    c->rem = nrem;
    remote_set_interrupt(&g_intr);
    c->engine_port = port;
    free(c->model);
    c->model = strdup(resolved[0] ? resolved : new_model);
    c->ctx = remote_ctx(c->rem);
    c->cmode = CHAT_MODE_QWEN;
    c->last_err[0] = 0;

    // The old KV snapshot belongs to the previous model/ctx; the journal now
    // describes the new one. Rebuild the remote transcript when it fits.
    snapshot_forget(c);
    c->snap_off = 0;
    c->snap_fail = 0;
    c->snap_turn = c->turn_no;
    journal_meta_write(c);

    int keep = 0, k = 0, total = c->n_hist;
    engine_remote_rebuild(c, &keep, &k);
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

int chat_engine_reload(Chat *c, const char *model, int ctx) {
    if (!c || !model || !*model) return -1;
    if (c->engine_port > 0) return engine_reload_in_place(c, model, ctx);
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

