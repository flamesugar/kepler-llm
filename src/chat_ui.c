// chat_ui.c — see include/chat_ui.h.
#define _DEFAULT_SOURCE
#include "chat_ui_internal.h"
#include "clocksub.h"
#include "kl_util.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// ---- transcript store -----------------------------------------------------

static void block_reserve(Block *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap * 2 : 256;
    while (cap < b->len + extra + 1) cap *= 2;
    char *p = realloc(b->s, cap);
    if (!p) return;
    b->s = p;
    b->cap = cap;
}

// Strip control bytes and expand tabs: model output must never be able to
// inject cursor control sequences into the screen.
static void block_add(Block *b, const char *s, size_t n) {
    if (b->len >= CUI_MAX_BLOCK_BYTES) return;
    for (size_t i = 0; i < n; i++) {
        if (b->len >= CUI_MAX_BLOCK_BYTES) break;
        unsigned char c = (unsigned char)s[i];
        if (c == '\r') continue;
        if (c == '\t') {
            block_reserve(b, 4);
            if (b->cap >= b->len + 5) {
                memset(b->s + b->len, ' ', 4);
                b->len += 4;
                b->s[b->len] = 0;
            }
            continue;
        }
        if (c < 0x20 && c != '\n') continue;
        if (c == 0x7F) continue;
        block_reserve(b, 1);
        if (b->cap >= b->len + 2) {
            b->s[b->len++] = (char)c;
            b->s[b->len] = 0;
        }
    }
}

static size_t transcript_bytes(const ChatUI *u) {
    size_t n = 0;
    for (int i = 0; i < u->nblk; i++) n += u->blk[i].len;
    return n;
}

static void drop_first_locked(ChatUI *u) {
    if (u->nblk <= 0) return;
    free(u->blk[0].s);
    free(u->blk[0].head);
    u->nblk--;
    if (u->nblk > 0)
        memmove(&u->blk[0], &u->blk[1], sizeof(Block) * (size_t)u->nblk);
    if (u->cur > 0) u->cur--;
    else if (u->cur == 0) u->cur = -1;
}

// Called with u->mtx held, before a new block is appended.
static void trim_locked(ChatUI *u) {
    size_t bytes = transcript_bytes(u);
    while (u->nblk >= CUI_MAX_BLOCKS ||
           (bytes > CUI_MAX_BYTES && u->nblk > 1)) {
        bytes -= u->blk[0].len;
        drop_first_locked(u);
    }
}

static int block_new(ChatUI *u, CuiStyle st) {
    trim_locked(u);
    if (u->nblk == u->capblk) {
        int cap = u->capblk ? u->capblk * 2 : 32;
        Block *p = realloc(u->blk, sizeof *p * (size_t)cap);
        if (!p) return -1;
        u->blk = p;
        u->capblk = cap;
    }
    Block *b = &u->blk[u->nblk];
    memset(b, 0, sizeof *b);
    b->st = st;
    return u->nblk++;
}

// ---- spinner --------------------------------------------------------------

static void *spinner_fn(void *arg) {
    ChatUI *u = arg;
    for (;;) {
        pthread_mutex_lock(&u->mtx);
        int busy = u->busy;
        pthread_mutex_unlock(&u->mtx);
        if (!busy) break;
        struct timespec ts = { 0, 80 * 1000 * 1000 };
        nanosleep(&ts, NULL);
        cui_render(u);
    }
    return NULL;
}

// While the spinner owns the redraw timer, per-token renders are redundant and
// make a long transcript progressively more expensive. If the thread could not
// start, fall back to drawing on every change.
static int spinner_draws(const ChatUI *u) {
    return u->busy && u->thr_on;
}

// ---- public API -----------------------------------------------------------

ChatUI *cui_new(void) {
    ChatUI *u = calloc(1, sizeof *u);
    if (!u) return NULL;
    pthread_mutex_init(&u->mtx, NULL);
    u->cur = -1;
    snprintf(u->mode, sizeof u->mode, "chat");
    return u;
}

void cui_free(ChatUI *u) {
    if (!u) return;
    cui_vis_text_free(u);
    for (int i = 0; i < u->nshell; i++) free(u->shell[i].cmd);
    if (u->on) cui_stop(u);
    for (int i = 0; i < u->nblk; i++) { free(u->blk[i].s); free(u->blk[i].head); }
    free(u->blk);
    for (int i = 0; i < CUI_MAX_MCP; i++) free((void *)u->mcp[i].name);
    free(u->in);
    free(u->pcmd);
    free(u->row_blk);
    free(u->panel_map);
    pthread_mutex_destroy(&u->mtx);
    free(u);
}

void cui_usage(ChatUI *u, int *blocks, size_t *bytes) {
    if (!u) {
        if (blocks) *blocks = 0;
        if (bytes) *bytes = 0;
        return;
    }
    pthread_mutex_lock(&u->mtx);
    if (blocks) *blocks = u->nblk;
    if (bytes) *bytes = transcript_bytes(u);
    pthread_mutex_unlock(&u->mtx);
}

int cui_start(ChatUI *u, const char *version, const char *model,
              const char *backend, const char *mode, int ctx) {
    if (!u || u->on) return u && u->on;
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) return 0;
    snprintf(u->version, sizeof u->version, "%s", version ? version : "");
    snprintf(u->model, sizeof u->model, "%s", model ? model : "");
    snprintf(u->backend, sizeof u->backend, "%s", backend ? backend : "cpu");
    snprintf(u->mode, sizeof u->mode, "%s", mode ? mode : "chat");
    u->ctx = ctx;

    char cwd[sizeof u->cwd];
    if (getcwd(cwd, sizeof cwd)) {
        const char *home = getenv("HOME");
        if (home && *home && !strncmp(cwd, home, strlen(home)) &&
            (cwd[strlen(home)] == '/' || cwd[strlen(home)] == 0))
            snprintf(u->cwd, sizeof u->cwd, "~%s", cwd + strlen(home));
        else
            snprintf(u->cwd, sizeof u->cwd, "%s", cwd);
    }

    u->on = 1;
    static const char enter[] = "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H";
    kl_write_all(STDOUT_FILENO, enter, sizeof enter - 1);
    cui_render(u);
    return 1;
}

void cui_stop(ChatUI *u) {
    if (!u || !u->on) return;
    pthread_mutex_lock(&u->mtx);
    u->busy = 0;
    pthread_mutex_unlock(&u->mtx);
    if (u->thr_on) { pthread_join(u->thr, NULL); u->thr_on = 0; }
    static const char leave[] = "\x1b[0m\x1b[?25h\x1b[?1049l";
    kl_write_all(STDOUT_FILENO, leave, sizeof leave - 1);
    u->on = 0;
}

int cui_on(const ChatUI *u) { return u && u->on; }

void cui_set_lang(ChatUI *u, const char *lang) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->lang_ru = lang && (!strcmp(lang, "ru") || !strcmp(lang, "russian"));
    pthread_mutex_unlock(&u->mtx);
    cui_render(u);
}
void cui_set_meta(ChatUI *u, const char *model, const char *backend,
                  const char *mode, int ctx) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    if (model) snprintf(u->model, sizeof u->model, "%s", model);
    if (backend) snprintf(u->backend, sizeof u->backend, "%s", backend);
    if (mode) snprintf(u->mode, sizeof u->mode, "%s", mode);
    u->ctx = ctx;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_mode(ChatUI *u, const char *mode) {
    if (!u || !mode) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->mode, sizeof u->mode, "%s", mode);
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_input(ChatUI *u, const char *buf, size_t len, size_t pos) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    if (len + 1 > u->incap) {
        size_t cap = u->incap ? u->incap : 128;
        while (cap < len + 1) cap *= 2;
        char *p = realloc(u->in, cap);
        if (p) { u->in = p; u->incap = cap; }
    }
    if (u->in) {
        if (buf && len) memcpy(u->in, buf, len);
        u->in[len] = 0;
        u->inlen = len;
        u->inpos = pos > len ? len : pos;
    }
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_hint(ChatUI *u, const char *hint) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->hint, sizeof u->hint, "%s", hint ? hint : "");
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_busy(ChatUI *u, int busy) {
    if (!u) return;
    int join = 0;
    pthread_mutex_lock(&u->mtx);
    if (busy) {
        if (!u->busy) {
            u->busy = 1;
            u->busy_t0 = kllm_now_ms();
            u->gen = 0;
            u->tps = 0;
        }
        if (!u->thr_on) {
            if (pthread_create(&u->thr, NULL, spinner_fn, u) == 0) u->thr_on = 1;
        }
    } else if (u->busy) {
        u->busy = 0;
        join = u->thr_on;
    }
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
    if (join) { pthread_join(u->thr, NULL); u->thr_on = 0; }
}

void cui_set_busy_text(ChatUI *u, const char *text) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->busy_text, sizeof u->busy_text, "%s", text ? text : "");
    if (!spinner_draws(u)) cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_suspend(ChatUI *u, int on) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    if (u->suspended != on) {
        u->suspended = on;
        if (!on) cui_render_locked(u);
    }
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_progress(ChatUI *u, long gen, double tps) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->gen = gen;
    u->tps = tps;
    // During generation the spinner redraws on a timer; re-wrapping the whole
    // transcript per token would make a long session progressively slower.
    if (!spinner_draws(u)) cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_ask(ChatUI *u, const char *question) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->ask, sizeof u->ask, "%s", question ? question : "");
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_update(ChatUI *u, const char *version) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->update, sizeof u->update, "%s", version ? version : "");
    if (!u->update[0]) u->upd_x0 = u->upd_x1 = 0;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_title(ChatUI *u, const char *title) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->title, sizeof u->title, "%s", title ? title : "");
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_tabs(ChatUI *u, const char *tabs) {
    if (!u) return;
    const char *t = tabs ? tabs : "";
    pthread_mutex_lock(&u->mtx);
    if (strcmp(u->tabs, t) != 0) {
        snprintf(u->tabs, sizeof u->tabs, "%s", t);
        cui_render_locked(u);
    }
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_context_used(ChatUI *u, int used) {
    if (!u) return;
    if (used < 0) used = 0;
    pthread_mutex_lock(&u->mtx);
    int changed = u->ctx_used != used;
    u->ctx_used = used;
    if (changed && !u->busy) cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_mcp(ChatUI *u, const CuiMcp *servers, int n) {
    if (!u) return;
    if (n < 0) n = 0;
    if (n > CUI_MAX_MCP) n = CUI_MAX_MCP;
    pthread_mutex_lock(&u->mtx);
    for (int i = 0; i < CUI_MAX_MCP; i++) {
        free((void *)u->mcp[i].name);
        u->mcp[i].name = NULL;
        u->mcp[i].ok = 0;
    }
    u->nmcp = n;
    for (int i = 0; i < n; i++) {
        u->mcp[i].name = strdup(servers[i].name ? servers[i].name : "");
        u->mcp[i].ok = servers[i].ok;
    }
    if (!u->busy) cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_palette(ChatUI *u, const CuiCmd *cmds, int n, int sel) {
    cui_set_menu(u, "Commands", cmds, n, sel);
}

void cui_set_menu(ChatUI *u, const char *title, const CuiCmd *cmds, int n, int sel) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    if (n > u->pcapcmd) {
        int cap = u->pcapcmd ? u->pcapcmd : 32;
        while (cap < n) cap *= 2;
        CuiCmd *p = realloc(u->pcmd, sizeof *p * (size_t)cap);
        if (p) { u->pcmd = p; u->pcapcmd = cap; }
    }
    if (n > u->pcapcmd) n = u->pcapcmd;
    for (int i = 0; i < n; i++) u->pcmd[i] = cmds[i];
    snprintf(u->pal_title, sizeof u->pal_title, "%s", title ? title : "Commands");
    u->npcmd = n;
    u->pal_open = 1;
    u->pal_sel = sel < 0 ? 0 : (sel >= n ? (n ? n - 1 : 0) : sel);
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_clear_palette(ChatUI *u) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->pal_open = 0;
    u->npcmd = 0;
    u->pal_sel = 0;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_clear(ChatUI *u) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    for (int i = 0; i < u->nblk; i++) { free(u->blk[i].s); free(u->blk[i].head); }
    u->nblk = 0;
    u->cur = -1;
    u->scroll = 0;
    u->panel_sel = -1;
    u->sel_active = 0;
    u->title[0] = 0;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_note(ChatUI *u, CuiStyle st, const char *fmt, ...) {
    if (!u) return;
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    char *buf = n > 0 ? malloc((size_t)n + 1) : NULL;
    if (buf) vsnprintf(buf, (size_t)n + 1, fmt, ap2);
    va_end(ap2);

    pthread_mutex_lock(&u->mtx);
    int i = block_new(u, st);
    if (i >= 0) {
        block_add(&u->blk[i], buf ? buf : "", buf ? (size_t)n : 0);
        u->cur = -1;
        // Only a new user turn snaps the viewport back to the tail; tool
        // notes, stats and errors keep whatever scroll position the reader
        // chose while the turn was running.
        if (st == CUI_USER) { u->scroll = 0; u->sel_active = 0; }
        if (st == CUI_USER && !u->title[0] && buf) {
            const char *p = buf;
            while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
            if (!strncmp(p, "\xe2\x9d\xaf ", 4)) p += 4;
            size_t k = 0;
            while (p[k] && p[k] != '\n' && p[k] != '\r' &&
                   k + 1 < sizeof u->title) {
                u->title[k] = p[k];
                k++;
            }
            while (k > 0 && (u->title[k - 1] == ' ' || u->title[k - 1] == '\t')) k--;
            u->title[k] = 0;
        }
    }
    if (!spinner_draws(u)) cui_render_locked(u);      // the spinner redraws during generation
    pthread_mutex_unlock(&u->mtx);
    free(buf);
}

void cui_append(ChatUI *u, CuiStyle st, const char *s, size_t n) {
    if (!u || !s || !n) return;
    pthread_mutex_lock(&u->mtx);
    int i = u->cur;
    if (i < 0 || i >= u->nblk || u->blk[i].st != st) {
        i = block_new(u, st);
        u->cur = i;
    }
    if (i >= 0) block_add(&u->blk[i], s, n);
    if (!spinner_draws(u)) cui_render_locked(u);      // one redraw per spinner tick, not per token
    pthread_mutex_unlock(&u->mtx);
}

void cui_break(ChatUI *u) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->cur = -1;
    pthread_mutex_unlock(&u->mtx);
}

void cui_scroll(ChatUI *u, int lines) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->sel_active = 0;
    u->scroll += lines;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_page(ChatUI *u, int dir) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->sel_active = 0;
    int page = u->view_h > 2 ? u->view_h - 2 : 1;
    u->scroll += dir < 0 ? page : -page;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_jump_latest(ChatUI *u) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->sel_active = 0;
    u->scroll = 0;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_command_card(ChatUI *u, const char *command, const char *output, int ok) {
    if (!u) return;
    char *head = strdup(command ? command : "");
    if (head) {
        for (char *p = head; *p; p++)
            if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
    }
    pthread_mutex_lock(&u->mtx);
    int i = block_new(u, CUI_CARD);
    if (i >= 0) {
        Block *b = &u->blk[i];
        b->card = 1;
        b->expanded = 0;
        b->ok = ok ? 1 : 0;
        b->head = head;
        head = NULL;
        block_add(b, output ? output : "", output ? strlen(output) : 0);
        u->cur = -1;
    }
    if (!spinner_draws(u)) cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
    free(head);
}

void cui_toggle_card(ChatUI *u, int blk) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    if (blk >= 0 && blk < u->nblk && u->blk[blk].card) {
        u->blk[blk].expanded = !u->blk[blk].expanded;
        cui_render_locked(u);
    }
    pthread_mutex_unlock(&u->mtx);
}

int cui_shell_begin(ChatUI *u, const char *command) {
    if (!u || !command) return 0;
    pthread_mutex_lock(&u->mtx);
    if (u->nshell >= (int)(sizeof u->shell / sizeof u->shell[0])) {
        pthread_mutex_unlock(&u->mtx);
        return 0;
    }
    int id = ++u->shell_next_id;
    if (id <= 0) id = u->shell_next_id = 1;
    int i = u->nshell;
    u->shell[i].id = id;
    u->shell[i].cmd = strdup(command);
    if (!u->shell[i].cmd) {
        pthread_mutex_unlock(&u->mtx);
        return 0;
    }
    for (char *p = u->shell[i].cmd; *p; p++)
        if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
    u->shell[i].t0 = kllm_now_ms();
    u->nshell++;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
    return id;
}

void cui_shell_end(ChatUI *u, int id) {
    if (!u || id <= 0) return;
    pthread_mutex_lock(&u->mtx);
    for (int i = 0; i < u->nshell; i++) {
        if (u->shell[i].id != id) continue;
        free(u->shell[i].cmd);
        for (int j = i + 1; j < u->nshell; j++)
            u->shell[j - 1] = u->shell[j];
        u->nshell--;
        if (u->panel_sel >= u->nshell) u->panel_sel = u->nshell - 1;
        break;
    }
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

int cui_shell_count(ChatUI *u) {
    if (!u) return 0;
    pthread_mutex_lock(&u->mtx);
    int n = u->nshell;
    pthread_mutex_unlock(&u->mtx);
    return n;
}

static int sel_clamp_row(const ChatUI *u, int y, int *row) {
    if (!u || u->vis_n <= 0) return 0;
    int top = u->view_top, h = u->vis_n;
    if (y < top) y = top;
    if (y >= top + h) y = top + h - 1;
    *row = y - top;
    return 1;
}

static int sel_clamp_col(const ChatUI *u, int x) {
    int w = u->view_w > 0 ? u->view_w : 1;
    int c = x - 1;
    if (c < 0) c = 0;
    if (c >= w) c = w - 1;
    return c;
}

void cui_select_begin(ChatUI *u, int x, int y) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    int row;
    if (!sel_clamp_row(u, y, &row)) {
        pthread_mutex_unlock(&u->mtx);
        return;
    }
    u->sel_active = 1;
    u->sel_r0 = u->sel_r1 = row;
    u->sel_c0 = u->sel_c1 = sel_clamp_col(u, x);
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_select_update(ChatUI *u, int x, int y) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    if (!u->sel_active) {
        pthread_mutex_unlock(&u->mtx);
        return;
    }
    int row;
    if (sel_clamp_row(u, y, &row)) {
        u->sel_r1 = row;
        u->sel_c1 = sel_clamp_col(u, x);
        cui_render_locked(u);
    }
    pthread_mutex_unlock(&u->mtx);
}

void cui_select_end(ChatUI *u, int x, int y) {
    cui_select_update(u, x, y);
}

void cui_select_clear(ChatUI *u) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    if (u->sel_active) {
        u->sel_active = 0;
        cui_render_locked(u);
    }
    pthread_mutex_unlock(&u->mtx);
}

char *cui_selection_text(ChatUI *u, size_t *len) {
    if (len) *len = 0;
    if (!u) return NULL;
    pthread_mutex_lock(&u->mtx);
    if (!u->sel_active || u->vis_n <= 0 || !u->vis_text) {
        pthread_mutex_unlock(&u->mtx);
        return NULL;
    }
    int r0 = u->sel_r0, r1 = u->sel_r1, a = u->sel_c0, b = u->sel_c1;
    if (r0 > r1 || (r0 == r1 && a > b)) {
        int t = r0; r0 = r1; r1 = t;
        t = a; a = b; b = t;
    }
    if (r0 < 0) r0 = 0;
    if (r1 >= u->vis_n) r1 = u->vis_n - 1;
    size_t cap = 256, n = 0;
    char *out = malloc(cap);
    if (!out) {
        pthread_mutex_unlock(&u->mtx);
        return NULL;
    }
    out[0] = 0;
    for (int r = r0; r <= r1; r++) {
        const char *s = u->vis_text[r] ? u->vis_text[r] : "";
        int c0 = r == r0 ? a : 0;
        int c1 = r == r1 ? b : u->view_w;
        size_t i0 = cui_byte_at_col(s, c0);
        size_t i1 = cui_byte_after_col(s, c1);
        while (i1 > i0 && (s[i1 - 1] == ' ' || s[i1 - 1] == '\t')) i1--;
        size_t seg = i1 > i0 ? i1 - i0 : 0;
        if (n + seg + 2 > cap) {
            while (n + seg + 2 > cap) cap *= 2;
            char *p = realloc(out, cap);
            if (!p) { free(out); pthread_mutex_unlock(&u->mtx); return NULL; }
            out = p;
        }
        if (r > r0) out[n++] = '\n';
        if (seg) { memcpy(out + n, s + i0, seg); n += seg; }
    }
    out[n] = 0;
    pthread_mutex_unlock(&u->mtx);
    if (len) *len = n;
    return out;
}

int cui_panel_on(const ChatUI *u) { return u && u->panel_open; }

void cui_panel_toggle(ChatUI *u, int open) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->panel_open = open < 0 ? !u->panel_open : (open != 0);
    if (u->panel_open) u->panel_sel = -1;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_panel_tab(ChatUI *u, int tab) {
    if (!u) return;
    if (tab < 0) tab = 0;
    if (tab > 2) tab = 2;
    pthread_mutex_lock(&u->mtx);
    u->panel_tab = tab;
    u->panel_sel = -1;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

int cui_panel_key(ChatUI *u, int key) {
    if (!u) return 0;
    pthread_mutex_lock(&u->mtx);
    if (!u->panel_open) {
        pthread_mutex_unlock(&u->mtx);
        return 0;
    }
    int redraw = 1;
    switch (key) {
    case CUI_PK_ESC:
        u->panel_open = 0;
        break;
    case CUI_PK_TAB:
        u->panel_tab = (u->panel_tab + 1) % 3;
        u->panel_sel = -1;
        break;
    case CUI_PK_BACKTAB:
        u->panel_tab = (u->panel_tab + 2) % 3;
        u->panel_sel = -1;
        break;
    case CUI_PK_UP:
    case CUI_PK_DOWN:
        if (u->panel_tab == 1) {
            int nc = u->nshell;
            if (nc > 0) {
                int sel = u->panel_sel < 0 ? nc - 1 : u->panel_sel;
                sel += key == CUI_PK_UP ? -1 : 1;
                if (sel < 0) sel = 0;
                if (sel >= nc) sel = nc - 1;
                u->panel_sel = sel;
            }
        }
        break;
    case CUI_PK_ENTER:
        if (u->panel_tab == 1) {
            u->panel_open = 0;
            u->scroll = 0;
        }
        break;
    default:
        redraw = 0;
        break;
    }
    if (redraw) cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
    return 1;
}

int cui_at_top(ChatUI *u) {
    if (!u) return 0;
    pthread_mutex_lock(&u->mtx);
    int top = u->max_scroll <= 0 || u->scroll >= u->max_scroll;
    pthread_mutex_unlock(&u->mtx);
    return top;
}

int cui_at_bottom(ChatUI *u) {
    if (!u) return 0;
    pthread_mutex_lock(&u->mtx);
    int bottom = u->scroll <= 0;
    pthread_mutex_unlock(&u->mtx);
    return bottom;
}

void cui_batch_begin(ChatUI *u) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->quiet = 1;
    pthread_mutex_unlock(&u->mtx);
}

void cui_batch_end(ChatUI *u) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->quiet = 0;
    cui_render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_redraw(ChatUI *u) { cui_render(u); }

void cui_resized(ChatUI *u) { cui_render(u); }

CuiHit cui_hit(ChatUI *u, int x, int y, int button, int release, int *item) {
    if (!u || !u->on) return CUI_HIT_NONE;
    if (item) *item = -1;
    if (button & 64) {                       // wheel
        cui_scroll(u, (button & 3) == 0 ? 3 : -3);
        return CUI_HIT_NONE;
    }
    if (release || (button & 3) != 0) return CUI_HIT_NONE;

    pthread_mutex_lock(&u->mtx);
    int w = u->w, h = u->h;
    int pal_open = u->pal_open, pal_top = u->pal_top, pal_vis = u->pal_vis;
    int pal_off = u->pal_off, np = u->npcmd;
    int set0 = u->set_x0, set1 = u->set_x1;
    int upd0 = u->upd_x0, upd1 = u->upd_x1;
    int in_x0 = u->in_x0;
    size_t in_start = u->in_start;
    int jump0 = u->jump_x0, jump1 = u->jump_x1;
    int shell0 = u->shell_x0, shell1 = u->shell_x1;
    int panel_open = u->panel_open && !pal_open, panel_top = u->panel_top;
    int panel_vis = u->panel_vis;
    int panel_tab = u->panel_tab;
    int tab0[3], tab1[3];
    for (int t = 0; t < 3; t++) {
        tab0[t] = u->panel_tab_x0[t];
        tab1[t] = u->panel_tab_x1[t];
    }
    int view_top = u->view_top, view_h = u->view_h;
    int view_w = u->view_w;
    int panel_blk = -1;
    if (panel_open && u->panel_map && y >= 1 && y <= h)
        panel_blk = u->panel_map[y - 1];
    int row_blk = -1;
    if (u->row_blk && y >= 1 && y <= h)
        row_blk = u->row_blk[y - 1];
    int card_block = 0;
    if (row_blk >= 0 && row_blk < u->nblk) card_block = u->blk[row_blk].card;
    pthread_mutex_unlock(&u->mtx);

    (void)w;
    if (y == h && x >= set0 && x <= set1) return CUI_HIT_SETTINGS;
    if (y == h && upd0 > 0 && x >= upd0 && x <= upd1) return CUI_HIT_UPDATE;
    if (y == h && shell0 > 0 && x >= shell0 && x <= shell1) return CUI_HIT_SHELL;
    if (jump0 > 0 && y == h - 1 && x >= jump0 && x <= jump1) return CUI_HIT_JUMP;
    if (panel_open && y == panel_top) {
        for (int t = 0; t < 3; t++) {
            if (tab0[t] > 0 && x >= tab0[t] && x <= tab1[t]) {
                if (item) *item = t;
                return CUI_HIT_PANEL_TAB;
            }
        }
    }
    (void)panel_tab;
    if (panel_open && y >= panel_top + 2 && y < panel_top + 2 + panel_vis &&
        panel_blk >= 0) {
        if (item) *item = panel_blk;
        return CUI_HIT_PANEL_ROW;
    }
    int in_view = y >= view_top && y < view_top + view_h &&
                  x >= 1 && x <= view_w;
    if (!panel_open && !pal_open && in_view && card_block && row_blk >= 0) {
        if (item) *item = row_blk;
        return CUI_HIT_CARD;
    }
    if (pal_open && y >= pal_top && y < pal_top + pal_vis) {
        int idx = pal_off + (y - pal_top);
        if (idx >= 0 && idx < np) {
            if (item) *item = idx;
            return CUI_HIT_PALETTE;
        }
    }
    if (y == h - 3) {
        if (item) {
            int col = x < in_x0 ? 0 : (int)(in_start + (size_t)(x - in_x0));
            *item = col;
        }
        return CUI_HIT_INPUT;
    }
    // Only the transcript viewport is selectable/toggleable by mouse; clicks
    // on the sidebar, panel chrome or blank rows are ignored.
    if (!panel_open && !pal_open && in_view) return CUI_HIT_VIEW;
    return CUI_HIT_NONE;
}
