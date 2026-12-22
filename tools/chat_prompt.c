// chat_prompt.c — prompt rendering, context compaction, prefix cache and
// vision feed.
//
// Frontend-private: shared declarations live in chat_internal.h.
#include "chat_internal.h"
#include "agent_tools.h"
#include "clocksub.h"
#include "kl_util.h"
#include "vision_find.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <limits.h>
#include <dirent.h>
#include <sys/stat.h>
#include <time.h>

// ---- cross-session prefix cache -------------------------------------------
//
// The system block (system prompt + tool schemas) is identical for every new
// conversation in the same mode. Its KV state is saved once, content-addressed
// by model, ctx and the exact prefix bytes, so the next process restores it
// instead of re-encoding several hundred tokens. This is the chat counterpart
// of serve's --prefix-cache; unlike the journal snapshot it is shared between
// sessions and is safe to delete at any time.

static char g_pfx_dir[PATH_MAX];
static int g_pfx_ready;

static int pfx_mkdirs(const char *dir) {
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

static const char *pfx_dir(void) {
    if (g_pfx_ready) return g_pfx_dir[0] ? g_pfx_dir : NULL;
    g_pfx_ready = 1;
    const char *on = getenv("KLLM_CHAT_PREFIX");
    if (on && (*on == '0' || *on == 'n' || *on == 'N')) return NULL;
    const char *d = getenv("KLLM_CHAT_PREFIX_DIR");
    if (d && *d) {
        snprintf(g_pfx_dir, sizeof g_pfx_dir, "%s", d);
    } else {
        const char *xdg = getenv("XDG_CACHE_HOME");
        const char *home = getenv("HOME");
        if (xdg && *xdg) {
            if (snprintf(g_pfx_dir, sizeof g_pfx_dir, "%s/kepler/prefix", xdg)
                >= (int)sizeof g_pfx_dir) g_pfx_dir[0] = 0;
        } else if (home && *home) {
            if (snprintf(g_pfx_dir, sizeof g_pfx_dir,
                         "%s/.cache/kepler/prefix", home)
                >= (int)sizeof g_pfx_dir) g_pfx_dir[0] = 0;
        }
    }
    if (!g_pfx_dir[0] || pfx_mkdirs(g_pfx_dir) != 0) { g_pfx_dir[0] = 0; return NULL; }
    return g_pfx_dir;
}

// Byte offset where the first user turn starts: everything before it is the
// system block shared by every conversation with these tools.
static int pfx_cut(const char *text) {
    if (!text || !*text) return 0;
    const char *hit = !strncmp(text, "<|im_start|>", 12)
                          ? strstr(text, "<|im_start|>user\n")
                          : strstr(text, "user: ");
    return hit && hit > text ? (int)(hit - text) : 0;
}

// Leading tokens of `ids` that belong to the prefix. Encoding the bytes alone
// can differ from the full render at the seam; the common part is what is
// guaranteed to be identical for the next conversation too.
static int pfx_tokens(Runtime *rt, const char *text, int cut,
                      const int *ids, int n) {
    char *pre = malloc((size_t)cut + 1);
    int *pi = malloc(sizeof(int) * (size_t)n);
    if (!pre || !pi) { free(pre); free(pi); return 0; }
    memcpy(pre, text, (size_t)cut);
    pre[cut] = 0;
    int sn = rt_encode(rt, pre, pi, n);
    free(pre);
    if (sn <= 0) { free(pi); return 0; }
    int l = 0;
    while (l < sn && l < n && pi[l] == ids[l]) l++;
    free(pi);
    return l;
}

static uint64_t pfx_fnv(uint64_t h, const void *p, size_t n) {
    const unsigned char *s = p;
    for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 0x100000001b3ull; }
    return h;
}

static void pfx_path(const Chat *c, const char *text, int cut, char *out, size_t cap) {
    uint64_t h = 0xcbf29ce484222325ull;
    const char *mf = c->model ? c->model : "";
    h = pfx_fnv(h, mf, strlen(mf));
    int ctx = rt_n_ctx(c->rt);
    h = pfx_fnv(h, &ctx, sizeof ctx);
    h = pfx_fnv(h, text, (size_t)cut);
    snprintf(out, cap, "%s/pfx-%016llx.kv", pfx_dir(),
             (unsigned long long)h);
}

// Keep the cache directory bounded: snapshots are tens of megabytes each.
static void pfx_prune(int keep) {
    const char *dir = pfx_dir();
    if (!dir) return;
    DIR *d = opendir(dir);
    if (!d) return;
    struct { char name[NAME_MAX + 1]; time_t mt; } *v = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (strncmp(e->d_name, "pfx-", 4) != 0) continue;
        char p[PATH_MAX];
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        struct stat st;
        if (stat(p, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            void *nv = realloc(v, (size_t)nc * sizeof *v);
            if (!nv) break;
            v = nv; cap = nc;
        }
        snprintf(v[n].name, sizeof v[n].name, "%s", e->d_name);
        v[n].mt = st.st_mtime;
        n++;
    }
    closedir(d);
    while (n > keep) {
        int oldest = 0;
        for (int i = 1; i < n; i++) if (v[i].mt < v[oldest].mt) oldest = i;
        char p[PATH_MAX];
        snprintf(p, sizeof p, "%s/%s", dir, v[oldest].name);
        unlink(p);
        v[oldest] = v[--n];
    }
    free(v);
}

// Restore the shared system block, or prefill it once and save it. Returns the
// number of prompt tokens saved by a restore, 0 when the caller must prefill
// normally, or -1 on a hard prefill error.
static int pfx_feed(Chat *c, const char *text, int *ids, int n, int *ptok) {
    Runtime *rt = c->rt;
    const char *dir = pfx_dir();
    if (!dir || c->rem || c->started || rt_pos(rt) != 0) return 0;
    int cut = pfx_cut(text);
    if (cut <= 0) return 0;
    int plen = pfx_tokens(rt, text, cut, ids, n);
    if (plen <= 0) return 0;
    char path[PATH_MAX];
    pfx_path(c, text, cut, path, sizeof path);
    const int dbg = getenv("KLLM_DBG_PREFIX") != NULL;

    int cached = 0;
    struct stat st;
    if (stat(path, &st) == 0 && S_ISREG(st.st_mode)) {
        RtSnap *s = rt_snapshot_load(rt, path);
        if (s) {
            int ml = rt_snapshot_match(s, ids, n);
            if (ml >= plen && rt_restore(rt, s) == 0) cached = ml;
            rt_snapshot_free(s);
        }
        if (!cached) remove(path);   // stale or from another build
    }
    if (cached > 0) {
        if (rt_prefill(rt, ids + cached, n - cached)) return -1;
        if (dbg) chat_log("[prefix: restored %d/%d tokens]\n", cached, n);
        *ptok = n - cached;
        return 1;
    }
    if (plen >= n) {
        if (rt_prefill(rt, ids, n)) return -1;
        *ptok = n;
        return 1;
    }
    if (rt_prefill(rt, ids, plen)) return -1;
    RtSnap *s = rt_snapshot(rt);
    if (s) {
        if (rt_snapshot_save(s, path) == 0) {
            const char *k = getenv("KLLM_CHAT_PREFIX_KEEP");
            pfx_prune(k && *k ? atoi(k) : 16);
            if (dbg) chat_log("[prefix: saved %d tokens]\n", plen);
        }
        rt_snapshot_free(s);
    }
    if (rt_prefill(rt, ids + plen, n - plen)) return -1;
    *ptok = n;
    return 1;
}

// A prompt may carry inline image markers (RT_IMG_OPEN path RT_IMG_CLOSE).
// rt_feed_vision replaces each with <|vision_start|> + CLIP embeddings with
// per-patch mrope positions + <|vision_end|>.
static int feed_text_image(Chat *c, const char *text, int *ntok, double *ms) {
    double t0 = now_ms();
    int p0 = rt_pos(c->rt);
    if (rt_feed_vision(c->rt, c->vis, text)) {
        const char *e = rt_last_error();
        snprintf(c->last_err, sizeof c->last_err, "vision: %s",
                 e && *e ? e : "could not process image");
        chat_log("[vision: %s]\n", e && *e ? e : "could not process image");
        return -1;
    }
    *ntok = rt_pos(c->rt) - p0;
    *ms = kllm_dt_ms(t0);
    return 0;
}

static int has_image_marker(const char *t) { return t && strstr(t, RT_IMG_OPEN); }

int feed_text(Chat *c, const char *text, int *ntok, double *ms) {
    if (has_image_marker(text)) {
        if (!c->vis && vision_init(c)) return -1;
        return feed_text_image(c, text, ntok, ms);
    }
    Runtime *rt = c->rt;
    int nctx = rt_n_ctx(rt);
    int *ids = malloc(sizeof(int) * (size_t)nctx);
    if (!ids) {
        snprintf(c->last_err, sizeof c->last_err, "out of memory");
        return -1;
    }
    int n = rt_encode(rt, text, ids, nctx);
    if (n < 0) {
        free(ids);
        snprintf(c->last_err, sizeof c->last_err, "prompt does not fit in context");
        return -1;
    }
    double t0 = now_ms();
    int used = pfx_feed(c, text, ids, n, ntok);
    if (used < 0) {
        free(ids);
        if (!c->last_err[0])
            snprintf(c->last_err, sizeof c->last_err, "prompt prefill failed");
        return -1;
    }
    if (used == 0) {
        if (rt_prefill(rt, ids, n)) {
            free(ids);
            if (!c->last_err[0])
                snprintf(c->last_err, sizeof c->last_err, "prompt prefill failed");
            return -1;
        }
        *ntok = n;
    }
    *ms = kllm_dt_ms(t0);
    free(ids);
    return 0;
}

// Instructions that make a mode readable to a small model. They are also the
// only place where "plan" means "do not write yet": without them a model just
// answers in prose and never reaches for the tools. Agent/plan also get the
// real cwd/home/Desktop paths so the model does not guess ~/Desktop and does
// not try to create a text file with `echo > screenshot.png`.
char *mode_rules_alloc(const Chat *c) {
    const char *base = NULL;
    if (c->mode == MODE_PLAN)
        base = "You are in plan mode. Only read-only tools are available: "
               "read_file, list_dir, find_files, search_text, check_command "
               "(git status/log/diff/show and similar inspections), "
               "fetch_url, web_search, read_page, memory_recall, "
               "session_search, session_read, "
               "schedule_list, queue_list, system_info, list_processes, "
               "list_windows, "
               "active_window and clipboard_read (plus view_image with a "
               "vision model). Inspect what you need, then propose a concrete "
               "step-by-step plan. Do not claim to have changed anything; ask "
               "the user to switch to agent mode to carry it out.";
    else if (c->mode == MODE_AGENT)
        base = "You are in agent mode. Use read_file and list_dir to understand "
               "the workspace, and write_file or run_command to complete the task. "
               "Use session_search/session_read to recall details from past "
               "chat sessions without loading their full histories. "
               "For the screen use screenshot with target=\"active\" (or "
               "active_window to identify the focused window). clipboard_read, "
               "clipboard_write, type_text, press_key and mouse can read or "
               "control the desktop when the user asks. Check the result, then "
               "give a short summary.";
    if (!base) return NULL;
    char cwd[PATH_MAX] = ".", home[PATH_MAX] = "", desk[PATH_MAX] = "";
    if (!getcwd(cwd, sizeof cwd)) snprintf(cwd, sizeof cwd, ".");
    const char *h = getenv("HOME");
    if (h && *h) snprintf(home, sizeof home, "%s", h);
    if (agent_desktop_dir(desk, sizeof desk) != 0) desk[0] = 0;
    const char *extra = c->mode == MODE_PLAN ?
        " Environment: current directory is %s. Home directory is %s. "
        "Desktop directory is %s. Plan mode cannot create or edit files or "
        "run commands; describe the changes a later agent turn should make. "
        "If a tool call is denied by the user or the permission policy, do "
        "not retry it with another spelling or tool: explain the limitation "
        "in your answer." :
        " Environment: current directory is %s. Home directory is %s. "
        "Desktop directory is %s. Create or edit files with write_file and an "
        "absolute path; do not use run_command with echo/cat redirection for "
        "file creation. For 'desktop' or 'рабочий стол' use the Desktop "
        "directory above. Never overwrite an existing screenshot or image "
        "unless the user explicitly asks. Do not use desktop input tools unless "
        "the user asks to type, click, press a key or change the clipboard; "
        "if an approval prompt appears, wait for the user. If a tool call is "
        "denied by the user or the permission policy, do not retry it with "
        "another spelling or tool: explain the limitation in your answer.";
    size_t cap = strlen(base) + strlen(extra) + strlen(cwd) + strlen(home) +
                 strlen(desk) + 32;
    char *out = malloc(cap);
    if (!out) return NULL;
    snprintf(out, cap, "%s", base);
    size_t n = strlen(out);
    snprintf(out + n, cap - n, extra, cwd, home, desk);
    return out;
}

// A one-line nudge that keeps an auto-spoken answer listenable. It lives in
// the system prompt, so it never shows up in the history or the journal.
static const char *speak_style(const Chat *c) {
    if (!(c->cfg.speak && c->cfg.speak_auto)) return NULL;
    return "Your answer is read aloud. Use short sentences, put the conclusion "
           "first, and avoid tables, code blocks and long lists unless the "
           "user asks for them. Write numbers, units and abbreviations in full "
           "words so speech synthesis says them naturally (for example "
           "\"двадцать граммов\", not \"20 гр.\"; \"пятьсот пятьдесят пять "
           "рублей\", not \"555 р.\").";
}

// Current local date and time, injected into every non-raw user turn. It lives
// in the user message rather than the system block so the shared system
// prefix cache stays byte-identical between turns and sessions.
static void turn_time_note(const Chat *c, time_t when, char *out, size_t cap) {
    time_t now = when ? when : time(NULL);
    struct tm tm;
    if (now == (time_t)-1 || !localtime_r(&now, &tm)) {
        out[0] = 0;
        return;
    }
    static const char *wd_ru[] = { "воскресенье", "понедельник", "вторник",
        "среда", "четверг", "пятница", "суббота" };
    static const char *mo_ru[] = { "января", "февраля", "марта", "апреля",
        "мая", "июня", "июля", "августа", "сентября", "октября",
        "ноября", "декабря" };
    static const char *wd_en[] = { "Sunday", "Monday", "Tuesday",
        "Wednesday", "Thursday", "Friday", "Saturday" };
    static const char *mo_en[] = { "January", "February", "March", "April",
        "May", "June", "July", "August", "September", "October",
        "November", "December" };
    int wd = tm.tm_wday >= 0 && tm.tm_wday < 7 ? tm.tm_wday : 0;
    int mo = tm.tm_mon >= 0 && tm.tm_mon < 12 ? tm.tm_mon : 0;
    int ru = c && c->cfg.lang[0] && !strcmp(c->cfg.lang, "ru");
    if (ru)
        snprintf(out, cap,
                 "\n\n[Текущие местные дата и время: %02d:%02d, %s, "
                 "%d %s %d. Используй это, если спрашивают о времени или дате, "
                 "и не говори, что не можешь посмотреть время.]",
                 tm.tm_hour, tm.tm_min, wd_ru[wd], tm.tm_mday, mo_ru[mo],
                 tm.tm_year + 1900);
    else
        snprintf(out, cap,
                 "\n\n[Current local date and time: %02d:%02d, %s, "
                 "%d %s %d. Use this when asked about the time or date, and "
                 "never say you cannot check the time.]",
                 tm.tm_hour, tm.tm_min, wd_en[wd], tm.tm_mday, mo_en[mo],
                 tm.tm_year + 1900);
}

char *make_turn_prompt_at(Chat *c, const char *user, int first, time_t when) {
    char *rules = mode_rules_alloc(c);
    size_t cap = strlen(user) + (c->sys ? strlen(c->sys) : 0) +
                 (rules ? strlen(rules) : 0) + 32768;
    if (first || c->mode_dirty)
        for (int i = 0; i < c->ntools; i++)
            cap += strlen(c->tools[i].name ? c->tools[i].name : "") +
                   strlen(c->tools[i].description ? c->tools[i].description : "") +
                   strlen(c->tools[i].spec ? c->tools[i].spec : "") + 64;
    char *out = malloc(cap);
    if (!out) { free(rules); return NULL; }
    if (c->raw) {
        snprintf(out, cap, "%s", user);
        c->mode_dirty = 0;
        free(rules);
        return out;
    }
    char tnote[512];
    turn_time_note(c, when, tnote, sizeof tnote);
    size_t ulen = strlen(user), tlen = strlen(tnote);
    char *aug = malloc(ulen + tlen + 1);
    if (!aug) { free(rules); free(out); return NULL; }
    memcpy(aug, user, ulen);
    memcpy(aug + ulen, tnote, tlen + 1);
    const char *u = aug;
    if (first) {
        ChatMsg msgs[2]; int nm = 0;
        char *sysbuf = NULL;
        const char *style = speak_style(c);
        size_t n = (c->sys ? strlen(c->sys) : 0) +
                   (rules ? strlen(rules) : 0) +
                   (style ? strlen(style) : 0) + 6;
        if (c->sys || rules || style) {
            sysbuf = malloc(n);
            if (sysbuf) {
                size_t k = 0;
                if (c->sys) k += (size_t)snprintf(sysbuf + k, n - k, "%s", c->sys);
                if (rules)
                    k += (size_t)snprintf(sysbuf + k, n - k, "%s%s", k ? "\n\n" : "", rules);
                if (style)
                    k += (size_t)snprintf(sysbuf + k, n - k, "%s%s", k ? "\n\n" : "", style);
            }
        }
        if (sysbuf) msgs[nm++] = (ChatMsg){ "system", sysbuf };
        else if (c->sys) msgs[nm++] = (ChatMsg){ "system", c->sys };
        else if (rules) msgs[nm++] = (ChatMsg){ "system", rules };
        msgs[nm++] = (ChatMsg){ "user", u };
        ChatMode m = c->cmode ? c->cmode : CHAT_MODE_QWEN;
        if (chat_prompt_mode(msgs, nm, c->tools, c->ntools, m, c->think, out, cap) < 0) {
            free(sysbuf); free(out); free(rules); free(aug); return NULL;
        }
        free(sysbuf);
        c->mode_dirty = 0;
    } else if (c->mode_dirty) {
        // A mode change in the middle of a conversation gets one short
        // system turn. It keeps the history and tells the model which tools
        // are available now; the tool schemas go into the same turn.
        const char *rb = rules ? rules : "You are in chat mode, with no tools.";
        size_t nn = strlen(rb) + 160;
        char *note = malloc(nn);
        if (!note) { free(rules); free(out); free(aug); return NULL; }
        snprintf(note, nn,
                 "%s The user switched to %s mode. Continue the same conversation.",
                 rb, mode_name(c->mode));
        ChatMsg msgs[2] = {
            { "system", note },
            { "user", u },
        };
        if (chat_prompt_mode(msgs, 2, c->tools, c->ntools,
                             c->cmode ? c->cmode : CHAT_MODE_QWEN,
                             c->think, out, cap) < 0) {
            free(note); free(rules); free(out); free(aug); return NULL;
        }
        free(note);
        size_t n = strlen(out);
        if (n + 2 > cap) { free(rules); free(out); free(aug); return NULL; }
        memmove(out + 1, out, n + 1);
        out[0] = '\n';
        c->mode_dirty = 0;
    } else {
        ChatMsg m = { "user", u };
        if (chat_prompt_mode(&m, 1, NULL, 0, c->cmode ? c->cmode : CHAT_MODE_QWEN,
                             c->think, out, cap) < 0) { free(rules); free(out); free(aug); return NULL; }
        size_t n = strlen(out);
        if (n + 2 > cap) { free(rules); free(out); free(aug); return NULL; }
        memmove(out + 1, out, n + 1);
        out[0] = '\n';
    }
    free(aug);
    free(rules);
    return out;
}

char *make_turn_prompt(Chat *c, const char *user, int first) {
    return make_turn_prompt_at(c, user, first, 0);
}

// Tool results are the user turn that follows an assistant call in ChatML.
// Rendering them as one message keeps consecutive results in one envelope.
// Gemma 4 instead labels each result with the name of the call it answers, so
// the names are recovered from the assistant message that made the calls.
char *make_tool_prompt(Chat *c, const ChatMsg *msgs, int n) {
    char **names = NULL;
    int nn = 0;
    for (int i = c->n_hist - 1; i >= 0; i--) {
        if (c->h_role[i] && !strcmp(c->h_role[i], "assistant")) {
            names = chat_call_names(c->h_text[i], c->cmode, &nn);
            break;
        }
    }
    size_t cap = 4096;
    for (int i = 0; i < n; i++) cap += strlen(msgs[i].content ? msgs[i].content : "");
    char *out = malloc(cap);
    if (!out) { chat_call_names_free(names, nn); return NULL; }
    int rc = chat_prompt_tool_results(msgs, n, (const char *const *)names, nn,
                                      c->cmode ? c->cmode : CHAT_MODE_QWEN,
                                      out + 1, cap - 1);
    chat_call_names_free(names, nn);
    if (rc < 0) { free(out); return NULL; }
    size_t len = strlen(out + 1);
    // The Qwen template appends its assistant header itself; the live loop
    // feeds the separator newline before the next turn. Gemma 4 continues the
    // open model turn directly, so it takes no extra newline.
    if (c->cmode == CHAT_MODE_GEMMA4) {
        memmove(out, out + 1, len + 1);
        return out;
    }
    memmove(out + 1, out + 1, len + 1);
    out[0] = '\n';
    return out;
}

// ---- context compaction ----------------------------------------------------
// Each turn is appended to a live KV state, so the context grows until it is
// full and the next prefill fails. Before that, fold the oldest messages into
// a compact digest, keep the last few turns verbatim and rebuild the state
// once. The digest is extractive: a small checkpoint asked to summarize its
// own history is slow and can invent facts, while truncating is deterministic
// and cheap. Repeated compactions roll the previous digest forward, so the
// beginning of the conversation leaves a trace instead of being forgotten.

#define COMPACT_KEEP_MSGS 8

// Back a byte cut off a UTF-8 continuation byte so a slice never ends inside a
// multi-byte character. The digest and the tool budget both cut by bytes.
size_t utf8_floor(const char *s, size_t n) { return kl_utf8_floor(s, n); }

// Copy up to `budget` bytes of history [from,to) into a digest, extending the
// previous one. Per-message slices are equal so every turn leaves a trace;
// tool output (often a file dump) gets the shortest slice.
static char *compact_digest(Chat *c, int from, int to, size_t budget) {
    size_t old = c->summary ? strlen(c->summary) : 0;
    size_t old_keep = old < budget / 2 ? old : budget / 2;
    size_t msg_budget = budget > old_keep ? budget - old_keep : budget / 2;
    size_t cap = old_keep + msg_budget + 256;
    char *out = malloc(cap);
    if (!out) return NULL;
    size_t n = 0;
    if (old_keep) {
        // The tail of the previous digest is its most recent part. Start on a
        // character boundary: the budget is in bytes, not characters.
        size_t start = old - old_keep;
        while (start < old && ((unsigned char)c->summary[start] & 0xC0) == 0x80)
            start++;
        memcpy(out, c->summary + start, old - start);
        n = old - start;
    }
    int count = to > from ? to - from : 0;
    if (count > 0) {
        size_t per = msg_budget / (size_t)count;
        if (per < 96) per = 96;
        if (per > 600) per = 600;
        for (int i = from; i < to && n + 64 < cap; i++) {
            const char *role = c->h_role[i] && *c->h_role[i] ? c->h_role[i] : "?";
            const char *txt = c->h_text[i] ? c->h_text[i] : "";
            size_t lim = !strcmp(role, "tool") && per > 160 ? 160 : per;
            int k = snprintf(out + n, cap - n, "\n%s: ", role);
            if (k < 0 || (size_t)k >= cap - n) break;
            n += (size_t)k;
            size_t tl = strlen(txt), take = tl < lim ? tl : lim;
            if (take < tl) take = utf8_floor(txt, take);
            if (take > cap - n - 8) take = cap > n + 8 ? cap - n - 8 : 0;
            memcpy(out + n, txt, take);
            n += take;
            if (take < tl && n + 4 < cap) { memcpy(out + n, " ...", 4); n += 4; }
            out[n] = 0;
        }
    }
    out[n] = 0;
    return out;
}

// Render [system + digest] + history[keep_from..] + user. The caller feeds the
// result into a freshly reset runtime.
static char *compact_render(Chat *c, const char *summary, int keep_from,
                            const char *user) {
    char *rules = mode_rules_alloc(c);
    int kept = c->n_hist - keep_from;
    if (kept < 0) kept = 0;
    ChatMsg *msgs = calloc((size_t)kept + 2, sizeof *msgs);
    if (!msgs) { free(rules); return NULL; }
    size_t cap = 65536;
    if (c->sys) cap += strlen(c->sys);
    if (rules) cap += strlen(rules);
    if (summary) cap += strlen(summary);
    if (user) cap += strlen(user);
    for (int i = keep_from; i < c->n_hist; i++)
        cap += strlen(c->h_text[i] ? c->h_text[i] : "") + 32;
    for (int i = 0; i < c->ntools; i++)
        cap += strlen(c->tools[i].name ? c->tools[i].name : "") +
               strlen(c->tools[i].description ? c->tools[i].description : "") +
               strlen(c->tools[i].spec ? c->tools[i].spec : "") + 64;
    char *sysbuf = malloc(cap), *out = malloc(cap);
    if (!sysbuf || !out) { free(sysbuf); free(out); free(msgs); free(rules); return NULL; }

    size_t sn = 0;
    sysbuf[0] = 0;
    if (c->sys && *c->sys) {
        int k = snprintf(sysbuf, cap, "%s", c->sys);
        if (k > 0 && (size_t)k < cap) sn = (size_t)k;
    }
    if (rules) {
        int k = snprintf(sysbuf + sn, cap - sn, "%s%s", sn ? "\n\n" : "", rules);
        if (k > 0 && (size_t)k < cap - sn) sn += (size_t)k;
    }
    if (summary && *summary) {
        int k = snprintf(sysbuf + sn, cap - sn,
                         "%sEarlier conversation (compressed; keep the facts, "
                         "file names and open tasks):%s", sn ? "\n\n" : "", summary);
        if (k > 0 && (size_t)k < cap - sn) sn += (size_t)k;
    }
    int nm = 0;
    if (sn) msgs[nm++] = (ChatMsg){ "system", sysbuf };
    for (int i = keep_from; i < c->n_hist; i++)
        msgs[nm++] = (ChatMsg){ c->h_role[i], c->h_text[i] };
    if (user) msgs[nm++] = (ChatMsg){ "user", user };
    if (chat_prompt_mode(msgs, nm, c->tools, c->ntools,
                         c->cmode ? c->cmode : CHAT_MODE_QWEN,
                         c->think, out, cap) < 0) {
        free(sysbuf); free(out); free(msgs); free(rules); return NULL;
    }
    free(sysbuf);
    free(msgs);
    free(rules);
    return out;
}

// First history entry to keep verbatim: newest first, bounded by bytes and by
// COMPACT_KEEP_MSGS. Never returns below summary_upto (already compressed).
static int compact_keep_from(const Chat *c, size_t budget) {
    int from = c->n_hist;
    size_t bytes = 0;
    for (int kept = 0; from > 0 && kept < COMPACT_KEEP_MSGS; kept++) {
        size_t len = strlen(c->h_text[from - 1] ? c->h_text[from - 1] : "");
        if (bytes + len > budget) break;
        bytes += len;
        from--;
    }
    if (from < c->summary_upto) from = c->summary_upto;
    // A tool result without its call in front is meaningless; let the digest
    // cover it instead of starting the kept window on a dangling response.
    while (from < c->n_hist && c->h_role[from] && !strcmp(c->h_role[from], "tool"))
        from++;
    return from;
}

static int compact_tokens(Chat *c, const char *text) {
    if (c->rem) return remote_token_count(c->rem, text);
    int ctx = rt_n_ctx(c->rt);
    if (ctx <= 0) return -1;
    int *ids = malloc(sizeof(int) * (size_t)ctx);
    if (!ids) return -1;
    int n = rt_encode(c->rt, text, ids, ctx);
    free(ids);
    return n;
}

// Build a compacted prompt for `user`, reset the runtime so generate() will
// prefill it, and commit the new digest. Returns NULL when nothing fits (the
// caller then falls back to the normal prompt). `after` is the new token count.
char *compact_build(Chat *c, const char *user, int *after) {
    int ctx = chat_ctx(c);
    if (ctx <= 0) return NULL;
    int before = chat_pos(c);
    size_t keep_bytes = (size_t)ctx * 4 * 35 / 100;
    size_t sum_bytes = (size_t)ctx * 4 * 15 / 100;
    if (keep_bytes < 256) keep_bytes = 256;
    if (sum_bytes < 256) sum_bytes = 256;
    int soft = ctx - ctx / 4;    // leave a quarter of the window for the reply
    int hard = ctx * 80 / 100;   // still below the trigger, so no immediate refold
    int drop_all = 0;

    for (int attempt = 0; attempt < 6; attempt++) {
        int target = attempt < 3 ? soft : hard;
        int keep_from = drop_all ? c->n_hist : compact_keep_from(c, keep_bytes);
        char *sum = compact_digest(c, c->summary_upto, keep_from, sum_bytes);
        char *out = sum ? compact_render(c, sum, keep_from, user) : NULL;
        int n = out ? compact_tokens(c, out) : -1;
        // A rebuild that leaves more tokens than the live state is not a
        // compaction; shrink the budgets and fold more instead.
        if (out && n > 0 && n <= target && n < before) {
            free(c->summary);
            c->summary = sum;
            // The digest now covers [0, keep_from): drop those strings so the
            // history is bounded by the verbatim window, not by uptime.
            hist_drop_prefix(c, keep_from);
            c->summary_upto = 0;
            c->compactions++;
            if (c->rem) remote_set_history(c->rem, out);
            else rt_reset(c->rt);
            c->started = 1;
            c->mode_dirty = 0;
            if (after) *after = n;
            return out;
        }
        free(sum);
        free(out);
        if (keep_bytes > 256) keep_bytes = keep_bytes / 2 < 256 ? 256 : keep_bytes / 2;
        else if (sum_bytes > 256) sum_bytes = sum_bytes / 2 < 256 ? 256 : sum_bytes / 2;
        else if (!drop_all) drop_all = 1;
        else break;
    }
    return NULL;
}

// Keep the tool responses fed back to the model inside the remaining window.
// The limit is deliberately pessimistic (3 bytes per token): cutting a result
// a little too eagerly is better than a prefill that does not fit. Turn
// boundaries compact history, but a single large read can still overflow the
// current turn, before the next boundary is reached.
void trim_tool_results(Chat *c, char **res, int n) {
    if (n <= 0) return;
    int ctx = chat_ctx(c), pos = chat_pos(c);
    if (ctx <= 0) return;
    int reserve = ctx / 10;
    if (reserve < 64) reserve = 64;
    long avail = (long)(ctx - pos - reserve) * 3;
    if (avail < 0) avail = 0;
    size_t total = 0;
    for (int i = 0; i < n; i++) total += strlen(res[i] ? res[i] : "");
    while ((long)total > avail) {
        int big = -1;
        size_t bl = 64;                 // do not bother trimming tiny strings
        for (int i = 0; i < n; i++) {
            size_t l = strlen(res[i] ? res[i] : "");
            if (l > bl) { bl = l; big = i; }
        }
        if (big < 0) break;
        size_t over = (size_t)((long)total - avail);
        size_t want = bl > over + 64 ? bl - over : 64;
        want = utf8_floor(res[big], want);
        if (want >= bl) break;
        static const char note[] = "\n[... tool output truncated to fit the context]";
        char *nw = malloc(want + sizeof note);
        if (!nw) break;
        memcpy(nw, res[big], want);
        memcpy(nw + want, note, sizeof note);
        total = total - bl + strlen(nw);
        free(res[big]);
        res[big] = nw;
    }
    if ((long)total > avail) {
        // Still over (many results, almost no window): hard-cap every one.
        size_t each = avail > 0 ? (size_t)avail / (size_t)n : 0;
        for (int i = 0; i < n; i++) {
            size_t l = strlen(res[i] ? res[i] : "");
            if (l <= each) continue;
            size_t cut = utf8_floor(res[i], each);
            char *nw = malloc(cut + 1);
            if (!nw) continue;
            memcpy(nw, res[i], cut);
            nw[cut] = 0;
            free(res[i]);
            res[i] = nw;
        }
    }
}

static int tok_one(Runtime *rt, const char *s) {
    int id = -1;
    return rt_encode(rt, s, &id, 1) == 1 ? id : -1;
}

// Load the CLIP engine once and verify it matches the runtime vocabulary and
// embedding width. The image is encoded later, at feed time, so the same engine
// serves --image, view_image and screenshot.
static int is_engine_path(const char *model) {
    return model && (!strncmp(model, "llama://", 8) ||
                     !strncmp(model, "cloud://", 8) ||
                     !strncmp(model, "http://", 7) ||
                     !strncmp(model, "https://", 8));
}

int vision_init(Chat *c) {
    if (c->vis) return 0;
    if (!c->mmproj[0]) {
        const char *env = getenv("KEPLER_VISION_MMPROJ");
        const char *explicit = env && *env ? env : NULL;
        char why[512] = "";
        int mdim = is_engine_path(c->model) ? -1 : vision_peek_model_dim(c->model);
        if (vision_find_for_model(c->model, mdim, explicit,
                                  c->mmproj, sizeof c->mmproj,
                                  why, sizeof why) != 0) {
            snprintf(c->last_err, sizeof c->last_err, "%s",
                     why[0] ? why : "no compatible vision projector found");
            chat_log("[vision: %s]\n", c->last_err);
            return -1;
        }
    }
    c->vis = vision_load(c->mmproj);
    if (!c->vis) {
        snprintf(c->last_err, sizeof c->last_err, "vision: %s: %s",
                 c->mmproj, vision_error());
        chat_log("[%s]\n", c->last_err);
        return -1;
    }
    int dim = vision_text_dim(c->vis);
    int want = rt_n_embd(c->rt);
    if (dim != want) {
        char msg[512];
        snprintf(msg, sizeof msg,
                 "%s: mmproj output %d != model embedding %d; switch to a "
                 "matching model with /model or pass a matching --mmproj FILE",
                 c->mmproj, dim, want);
        snprintf(c->last_err, sizeof c->last_err, "vision: %s", msg);
        chat_log("[vision: %s]\n", msg);
        vision_free(c->vis); c->vis = NULL;
        return -1;
    }
    const int g4 = rt_is_gemma4(c->rt);
    const int vis_g4 = vision_arch(c->vis) == VISION_ARCH_GEMMA4V;
    if (g4 != vis_g4) {
        snprintf(c->last_err, sizeof c->last_err,
                 "vision: %s: projector architecture does not match %s",
                 c->mmproj, g4 ? "Gemma 4" : "Qwen3.5-VL");
        chat_log("[%s]\n", c->last_err);
        vision_free(c->vis); c->vis = NULL;
        return -1;
    }
    if (g4 ? (tok_one(c->rt, "<|image>") < 0 || tok_one(c->rt, "<image|>") < 0)
           : (tok_one(c->rt, "<|image_pad|>") < 0 ||
              tok_one(c->rt, "<|vision_start|>") < 0 ||
              tok_one(c->rt, "<|vision_end|>") < 0)) {
        snprintf(c->last_err, sizeof c->last_err,
                 "vision: tokenizer has no vision tokens; not a VL model");
        chat_log("[%s]\n", c->last_err);
        vision_free(c->vis); c->vis = NULL;
        return -1;
    }
    return 0;
}

