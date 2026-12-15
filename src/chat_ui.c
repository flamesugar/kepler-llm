// chat_ui.c — see include/chat_ui.h.
#define _DEFAULT_SOURCE
#include "chat_ui.h"

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdarg.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
#include <pthread.h>
#include <sys/ioctl.h>

#define C_RESET  "\x1b[0m"
#define C_DIM    "\x1b[2m"
#define C_BOLD   "\x1b[1m"
#define C_ACCENT "\x1b[38;5;75m"
#define C_ACC2   "\x1b[38;5;111m"
#define C_ACC3   "\x1b[38;5;147m"
#define C_GREEN  "\x1b[38;5;114m"
#define C_RED    "\x1b[38;5;203m"
#define C_GRAY   "\x1b[38;5;245m"
#define C_BORDER "\x1b[38;5;240m"
#define C_BG1    "\x1b[48;5;235m"
#define C_BG2    "\x1b[48;5;237m"
#define C_SEL    "\x1b[48;5;238m\x1b[38;5;231m\x1b[1m"
#define C_REV    "\x1b[7m"

typedef struct {
    CuiStyle st;
    char *s;
    size_t len, cap;
} Block;

// Bound the in-memory transcript. A chat left open for days must not grow
// without limit, and the renderer re-wraps the whole transcript on every
// streamed token, so a cap also keeps redraws linear in the visible history.
#define CUI_MAX_BLOCKS       2000
#define CUI_MAX_BYTES        (2u << 20)
#define CUI_MAX_BLOCK_BYTES  (1u << 20)

struct ChatUI {
    int on;
    int w, h;

    char version[32];
    char update[64];
    char model[128];
    char backend[16];
    char mode[16];
    int ctx;
    char cwd[160];

    Block *blk;
    int nblk, capblk;
    int cur;                 // block that cui_append extends, -1 = none

    int scroll;
    int total;
    int max_scroll;
    int view_h;
    int view_top;

    int quiet;               // batch edit in progress: do not paint
    pthread_mutex_t mtx;
    pthread_t thr;
    int thr_on;
    volatile int busy;
    double busy_t0;
    long gen;
    double tps;
    char ask[300];

    char *in;
    size_t inlen, incap, inpos;
    size_t in_start;
    int in_x0;

    CuiCmd *pcmd;
    int npcmd, pcapcmd;
    int pal_open, pal_sel, pal_n;
    int pal_vis, pal_off, pal_top;
    char pal_title[48];

    int set_x0, set_x1;
    int upd_x0, upd_x1;
    int cur_row, cur_col;
    int show_cursor;

    int lang_ru;
    int prev_w, prev_h;

    char hint[256];
};

// ---- small helpers --------------------------------------------------------

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void get_size(ChatUI *u) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        u->w = ws.ws_col;
        u->h = ws.ws_row;
    } else {
        u->w = 80;
        u->h = 24;
    }
    if (u->w < 20) u->w = 20;
    if (u->h < 8) u->h = 8;
}

static void write_all(const char *s, size_t n) {
    while (n > 0) {
        ssize_t w = write(STDOUT_FILENO, s, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return;
        }
        s += w;
        n -= (size_t)w;
    }
}

// UTF-8: return consumed bytes and the code point. Invalid bytes count as one
// byte of width one so the renderer always makes progress.
static size_t u8_next(const char *s, size_t n, unsigned *cp) {
    const unsigned char *p = (const unsigned char *)s;
    if (n == 0) { *cp = 0; return 0; }
    if (p[0] < 0x80) { *cp = p[0]; return 1; }
    if ((p[0] & 0xE0) == 0xC0 && n >= 2) {
        *cp = ((unsigned)(p[0] & 0x1F) << 6) | (p[1] & 0x3F);
        return 2;
    }
    if ((p[0] & 0xF0) == 0xE0 && n >= 3) {
        *cp = ((unsigned)(p[0] & 0x0F) << 12) |
              ((unsigned)(p[1] & 0x3F) << 6) | (p[2] & 0x3F);
        return 3;
    }
    if ((p[0] & 0xF8) == 0xF0 && n >= 4) {
        *cp = ((unsigned)(p[0] & 0x07) << 18) |
              ((unsigned)(p[1] & 0x3F) << 12) |
              ((unsigned)(p[2] & 0x3F) << 6) | (p[3] & 0x3F);
        return 4;
    }
    *cp = p[0];
    return 1;
}

static int cp_width(unsigned cp) {
    if (cp == 0) return 0;
    if (cp < 0x20 || (cp >= 0x7F && cp < 0xA0)) return 0;
    if (cp >= 0x300 && cp <= 0x36F) return 0;             // combining marks
    if ((cp >= 0x1100 && cp <= 0x115F) ||
        (cp >= 0x2E80 && cp <= 0xA4CF && cp != 0x303F) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) ||
        (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0xFE10 && cp <= 0xFE19) ||
        (cp >= 0xFE30 && cp <= 0xFE6F) ||
        (cp >= 0xFF00 && cp <= 0xFF60) ||
        (cp >= 0xFFE0 && cp <= 0xFFE6) ||
        (cp >= 0x1F300 && cp <= 0x1F64F) ||
        (cp >= 0x1F900 && cp <= 0x1F9FF) ||
        (cp >= 0x20000 && cp <= 0x3FFFD)) return 2;
    return 1;
}

static int text_cols(const char *s, size_t n) {
    int col = 0;
    size_t i = 0;
    while (i < n) {
        unsigned cp;
        size_t adv = u8_next(s + i, n - i, &cp);
        if (!adv) break;
        col += cp_width(cp);
        i += adv;
    }
    return col;
}

// ---- frame buffer ---------------------------------------------------------

typedef struct {
    char *p;
    size_t n, cap;
} Out;

static int o_reserve(Out *o, size_t extra) {
    if (o->n + extra + 1 <= o->cap) return 1;
    size_t cap = o->cap ? o->cap : 4096;
    while (cap < o->n + extra + 1) cap *= 2;
    char *p = realloc(o->p, cap);
    if (!p) return 0;
    o->p = p;
    o->cap = cap;
    return 1;
}

static void o_add(Out *o, const char *s, size_t n) {
    if (!o_reserve(o, n)) return;
    memcpy(o->p + o->n, s, n);
    o->n += n;
    o->p[o->n] = 0;
}

static void o_puts(Out *o, const char *s) { o_add(o, s, strlen(s)); }

static void o_printf(Out *o, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n <= 0) { va_end(ap2); return; }
    if (o_reserve(o, (size_t)n)) {
        vsnprintf(o->p + o->n, o->cap - o->n, fmt, ap2);
        o->n += (size_t)n;
    }
    va_end(ap2);
}

static void o_spaces(Out *o, int n) {
    static const char sp[] = "                                                                ";
    while (n > 0) {
        int k = n > (int)sizeof sp - 1 ? (int)sizeof sp - 1 : n;
        o_add(o, sp, (size_t)k);
        n -= k;
    }
}

// Append UTF-8 text truncated to `cols` terminal columns.
static void o_text(Out *o, const char *s, size_t n, int cols) {
    size_t i = 0;
    int col = 0;
    while (i < n && col < cols) {
        unsigned cp;
        size_t adv = u8_next(s + i, n - i, &cp);
        if (!adv) break;
        int w = cp_width(cp);
        if (col + w > cols) break;
        o_add(o, s + i, adv);
        col += w;
        i += adv;
    }
}

static void row_begin(Out *o, int row) {
    o_printf(o, "\x1b[%d;1H\x1b[K", row);
}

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

// ---- layout ---------------------------------------------------------------

typedef struct {
    const char *s;
    size_t n;
    CuiStyle st;
    int first;
} VLine;

typedef struct {
    VLine *v;
    int n, cap;
} VLines;

static void vl_push(VLines *vl, const char *s, size_t n, CuiStyle st, int first) {
    if (vl->n == vl->cap) {
        int cap = vl->cap ? vl->cap * 2 : 256;
        VLine *p = realloc(vl->v, sizeof *p * (size_t)cap);
        if (!p) return;
        vl->v = p;
        vl->cap = cap;
    }
    vl->v[vl->n].s = s;
    vl->v[vl->n].n = n;
    vl->v[vl->n].st = st;
    vl->v[vl->n].first = first;
    vl->n++;
}

static int style_indent(CuiStyle st) {
    (void)st;
    return 2;
}

// Blank separators are reserved for the main conversation turns. Notes,
// stats and errors stay attached to the answer they belong to, so several
// status lines do not push the transcript off a small terminal.
static int block_gap(CuiStyle prev, CuiStyle cur) {
    (void)prev;
    return cur == CUI_USER || cur == CUI_ASSIST || cur == CUI_TOOL;
}

// Wrap one block. Word breaks are preferred; a word longer than the viewport
// is split at the column limit so the renderer always makes progress.
static void wrap_block(const Block *b, int width, VLines *vl) {
    int tw = width - style_indent(b->st);
    if (tw < 4) tw = 4;
    const char *p = b->s;
    const char *end = b->s + b->len;
    int first = 1;

    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (ll == 0) {
            vl_push(vl, "", 0, b->st, first);
            first = 0;
        } else {
            size_t off = 0;
            while (off < ll) {
                size_t i = off, col = 0, last_space = SIZE_MAX;
                while (i < ll) {
                    unsigned cp;
                    size_t adv = u8_next(p + i, ll - i, &cp);
                    if (!adv) break;
                    int w = cp_width(cp);
                    if (col + (size_t)w > (size_t)tw && col > 0) break;
                    if (cp == ' ') last_space = i;
                    col += (size_t)w;
                    i += adv;
                    if (col >= (size_t)tw) break;
                }
                if (i < ll && last_space != SIZE_MAX && last_space > off) {
                    vl_push(vl, p + off, last_space - off, b->st, first);
                    off = last_space;
                    while (off < ll && p[off] == ' ') off++;
                } else {
                    size_t cut = i > off ? i - off : 1;
                    vl_push(vl, p + off, cut, b->st, first);
                    off += cut;
                }
                first = 0;
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
}

static void draw_vline(Out *o, const VLine *l, int width) {
    switch (l->st) {
    case CUI_USER:
        o_puts(o, C_ACCENT "\xe2\x94\x83 " C_RESET);
        break;
    case CUI_ASSIST:
        if (l->first) o_puts(o, C_ACCENT "\xe2\x97\x8f " C_RESET);
        else o_puts(o, "  ");
        break;
    case CUI_THINK:
        if (l->first) o_puts(o, C_DIM "\xc2\xb7 " C_RESET);
        else o_puts(o, "  ");
        break;
    case CUI_TOOL:
        if (l->first) o_puts(o, C_GREEN "\xe2\x8f\xba " C_RESET);
        else o_puts(o, "  ");
        break;
    case CUI_NOTE:
        o_puts(o, "  ");
        break;
    case CUI_STATS:
        o_puts(o, "  " C_DIM);
        break;
    case CUI_ERROR:
        o_puts(o, "  " C_RED);
        break;
    }
    int cols = width - style_indent(l->st);
    if (cols < 1) cols = 1;
    o_text(o, l->s, l->n, cols);
    o_puts(o, C_RESET);
}

// ---- start screen ---------------------------------------------------------

static const char *const g_logo[] = {
    "██╗  ██╗ ███████╗ ██████╗  ██╗     ███████╗ ██████╗  ",
    "██║ ██╔╝ ██╔════╝ ██╔══██╗ ██║     ██╔════╝ ██╔══██╗ ",
    "█████╔╝  █████╗   ██████╔╝ ██║     █████╗   ██████╔╝ ",
    "██╔═██╗  ██╔══╝   ██╔═══╝  ██║     ██╔══╝   ██╔══██╗ ",
    "██║  ██╗ ███████╗ ██║      ███████╗ ███████╗ ██║  ██║",
    "╚═╝  ╚═╝ ╚══════╝ ╚═╝      ╚══════╝ ╚══════╝ ╚═╝  ╚═╝",
};
static const char *const g_logo_color[] = {
    C_ACCENT, C_ACCENT, C_ACC2, C_ACC2, C_ACC3, C_ACC3,
};

static void short_ctx(int ctx, char *out, size_t cap) {
    if (ctx >= 1024 && ctx % 1024 == 0) snprintf(out, cap, "%dk", ctx / 1024);
    else if (ctx >= 1000) snprintf(out, cap, "%.1fk", ctx / 1000.0);
    else snprintf(out, cap, "%d", ctx);
}

// Pick a chrome string; the interface has exactly two languages for now.
static const char *L(const ChatUI *u, const char *en, const char *ru) {
    return u->lang_ru ? ru : en;
}

// actual centering needs the terminal width; kept separate for clarity
static void draw_center_row(Out *o, int row, int term_w, const char *s, const char *color) {
    int cols = text_cols(s, strlen(s));
    int x = (term_w - cols) / 2;
    if (x < 0) x = 0;
    o_printf(o, "\x1b[%d;1H\x1b[K", row);
    o_spaces(o, x);
    o_puts(o, color);
    o_text(o, s, strlen(s), term_w - x);
    o_puts(o, C_RESET);
}

// ---- rendering ------------------------------------------------------------

static void render_locked(ChatUI *u) {
    if (!u->on || u->quiet) return;
    get_size(u);

    int w = u->w, h = u->h;
    int resized = u->prev_w && (u->prev_w != w || u->prev_h != h);
    u->prev_w = w;
    u->prev_h = h;
    int view_top = 2;
    // Leave one blank row (h-4) between the transcript and the input row
    // (h-3): streaming answers then stop short of the prompt instead of
    // appearing to run into or hide behind it.
    int view_h = h - 6;              // rows 2..h-5, gap h-4, input h-3
    if (view_h < 1) view_h = 1;
    u->view_top = view_top;
    u->view_h = view_h;

    // Flatten the transcript and clamp the scroll offset.
    VLines vl = {0};
    for (int i = 0; i < u->nblk; i++) {
        if (i > 0 && block_gap(u->blk[i - 1].st, u->blk[i].st))
            vl_push(&vl, "", 0, CUI_NOTE, 0);
        wrap_block(&u->blk[i], w, &vl);
    }
    u->total = vl.n;
    int max_scroll = vl.n > view_h ? vl.n - view_h : 0;
    u->max_scroll = max_scroll;
    if (u->scroll < 0) u->scroll = 0;
    if (u->scroll > max_scroll) u->scroll = max_scroll;
    int start = vl.n - view_h - u->scroll;
    if (start < 0) start = 0;

    Out o = {0};
    if (resized) o_puts(&o, "\x1b[2J\x1b[H");
    o_puts(&o, "\x1b[?25l");

    // Title row: a thin tinted strip, name on the left, working directory on
    // the right. Filling first gives the bar a little depth without a border.
    {
        row_begin(&o, 1);
        o_puts(&o, C_BG1);
        o_spaces(&o, w);
        o_printf(&o, "\x1b[1;1H");
        o_puts(&o, "  " C_BOLD C_ACCENT "\xe2\x97\x86 kepler" C_RESET C_BG1
                    C_DIM " chat" C_RESET C_BG1);
        if (u->cwd[0]) {
            int rc = text_cols(u->cwd, strlen(u->cwd));
            int maxc = w - 24;
            if (rc > maxc) rc = maxc > 0 ? maxc : 0;
            int x = w - rc - 1;
            if (rc > 0 && x > 18) {
                o_printf(&o, "\x1b[1;%dH" C_DIM, x + 1);
                o_text(&o, u->cwd, strlen(u->cwd), rc);
                o_puts(&o, C_RESET C_BG1);
            }
        }
        o_puts(&o, C_RESET);
    }

    // Transcript viewport.
    for (int i = 0; i < view_h; i++) {
        int row = view_top + i;
        row_begin(&o, row);
        int idx = start + i;
        if (idx >= 0 && idx < vl.n) draw_vline(&o, &vl.v[idx], w);
    }

    // Start screen: no transcript yet and no palette.
    if (u->nblk == 0 && !u->pal_open) {
        int logo_w = text_cols(g_logo[0], strlen(g_logo[0]));
        int logo_n = (int)(sizeof g_logo / sizeof g_logo[0]);
        int need = logo_n + 5;
        if (w >= logo_w + 2 && view_h >= need) {
            int top = view_top + (view_h - need) / 2;
            for (int i = 0; i < logo_n; i++)
                draw_center_row(&o, top + i, w, g_logo[i], g_logo_color[i]);
            draw_center_row(&o, top + logo_n + 1, w,
                            L(u, "local inference · private by default",
                               "локальный инференс · приватность"), C_DIM);
            char ctx[16], meta[256];
            short_ctx(u->ctx, ctx, sizeof ctx);
            snprintf(meta, sizeof meta, "%s  ·  %s  ·  %s ctx",
                     u->model[0] ? u->model : "model",
                     u->backend[0] ? u->backend : "cpu", ctx);
            draw_center_row(&o, top + logo_n + 2, w, meta, C_ACCENT);
            draw_center_row(&o, top + logo_n + 4, w,
                            L(u, "type a message  ·  ctrl+p commands  ·  shift+tab modes",
                               "введите сообщение  ·  ctrl+p команды  ·  shift+tab режимы"),
                            C_GRAY);
        } else {
            draw_center_row(&o, view_top + view_h / 2, w, "kepler", C_BOLD C_ACCENT);
        }
    }

    // Palette/picker overlay: a small bordered panel docked above the input.
    // Rows carry only short labels; the description of the selected row sits
    // in a dedicated footer line, so the list never becomes a wall of text.
    u->pal_top = 0;
    u->pal_vis = 0;
    u->pal_off = 0;
    if (u->pal_open) {
        int chrome = 4;                 // title, rule, detail, bottom
        int vis = u->npcmd < view_h - chrome ? u->npcmd : view_h - chrome;
        int bare = 0;
        if (vis < 1) { vis = view_h; chrome = 0; bare = 1; }
        int off = 0;
        if (u->npcmd > vis) {
            off = u->pal_sel - vis / 2;
            if (off < 0) off = 0;
            if (off > u->npcmd - vis) off = u->npcmd - vis;
        }
        int top = view_top + view_h - (vis + chrome);
        int item_top = top + (bare ? 0 : 1);
        u->pal_top = item_top;
        u->pal_vis = vis;
        u->pal_off = off;

        int namew = 0;
        for (int i = 0; i < vis; i++) {
            int idx = off + i;
            if (idx >= u->npcmd) break;
            int n = text_cols(u->pcmd[idx].name, strlen(u->pcmd[idx].name));
            if (n > namew) namew = n;
        }
        if (namew > 30) namew = 30;

        if (!bare) {
            row_begin(&o, top);
            o_puts(&o, C_BG2 C_BORDER "\xe2\x95\xad\xe2\x94\x80 " C_RESET C_BG2
                       C_BOLD C_ACCENT);
            const char *title = u->pal_title[0] ? u->pal_title
                                                 : L(u, "Commands", "Команды");
            o_text(&o, title, strlen(title), w - 8);
            int used = 5 + text_cols(title, strlen(title));
            o_puts(&o, C_RESET C_BG2 C_BORDER " ");
            int fill = w - used;
            while (fill-- > 0) o_puts(&o, "\xe2\x94\x80");
            o_puts(&o, "\xe2\x95\xae" C_RESET);
        }

        for (int i = 0; i < vis; i++) {
            int idx = off + i;
            int row = item_top + i;
            row_begin(&o, row);
            o_puts(&o, C_BG2);
            if (!bare) o_puts(&o, C_BORDER "\xe2\x94\x82" C_RESET C_BG2);
            int used = 1 + 2 + namew;
            if (idx < u->npcmd) {
                const CuiCmd *c = &u->pcmd[idx];
                int sel = idx == u->pal_sel;
                o_puts(&o, sel ? C_SEL "\xe2\x96\x8c " : "  ");
                o_text(&o, c->name, strlen(c->name), namew);
                int nc = text_cols(c->name, strlen(c->name));
                o_spaces(&o, namew > nc ? namew - nc : 0);
                if (sel) o_puts(&o, C_RESET C_BG2);
                int room = w - 8 - namew;
                const char *desc = u->lang_ru && c->desc_ru ? c->desc_ru : c->desc;
                if (desc && *desc && room > 6) {
                    int dc = text_cols(desc, strlen(desc));
                    int lim = room - 2;
                    if (dc > lim) dc = lim;
                    o_puts(&o, "  " C_DIM);
                    o_text(&o, desc, strlen(desc), lim);
                    o_puts(&o, C_RESET C_BG2);
                    used += 2 + dc;
                }
            } else {
                o_puts(&o, C_DIM "  ");
                const char *none = L(u, "no matches", "нет совпадений");
                o_puts(&o, none);
                o_puts(&o, C_RESET C_BG2);
                used += 2 + text_cols(none, strlen(none));
            }
            if (bare) {
                o_puts(&o, C_RESET);
            } else {
                int fill = w - used - 1;
                while (fill-- > 0) o_puts(&o, " ");
                o_puts(&o, C_BORDER "\xe2\x94\x82" C_RESET);
            }
        }

        if (!bare) {
            row_begin(&o, top + 1 + vis);
            o_puts(&o, C_BG2 C_BORDER "\xe2\x94\x9c");
            int n = w - 2;
            while (n-- > 0) o_puts(&o, "\xe2\x94\x80");
            o_puts(&o, "\xe2\x94\xa4" C_RESET);

            row_begin(&o, top + 2 + vis);
            o_puts(&o, C_BG2 C_BORDER "\xe2\x94\x82 " C_RESET C_BG2 C_DIM);
            const CuiCmd *selc = u->pal_sel >= 0 && u->pal_sel < u->npcmd
                                 ? &u->pcmd[u->pal_sel] : NULL;
            const char *fallback = selc && u->lang_ru && selc->desc_ru
                                   ? selc->desc_ru : (selc ? selc->desc : NULL);
            const char *det = selc ? (selc->detail && *selc->detail
                                        ? selc->detail
                                        : (fallback ? fallback : "")) : "";
            o_text(&o, det, strlen(det), w - 4);
            int dc = text_cols(det, strlen(det));
            if (dc > w - 4) dc = w - 4;
            int fill = w - 3 - dc;
            while (fill-- > 0) o_puts(&o, " ");
            o_puts(&o, C_RESET C_BG2 C_BORDER "\xe2\x94\x82" C_RESET);

            row_begin(&o, top + 3 + vis);
            o_puts(&o, C_BG2 C_BORDER "\xe2\x95\xb0");
            n = w - 2;
            while (n-- > 0) o_puts(&o, "\xe2\x94\x80");
            o_puts(&o, "\xe2\x95\xaf" C_RESET);
        }
    }

    // Compact prompt: no heavy frame around the editor. A single accent
    // marker introduces the input row; the status row below carries model,
    // backend, context and progress, and the hint row stays one line high.
    int row_in = h - 3, row_build = h - 2, row_hint = h - 1, row_bar = h;

    // Input line: single-row editor, horizontally scrolled around the cursor.
    row_begin(&o, row_in);
    o_puts(&o, "  " C_ACCENT "\xe2\x9d\xaf " C_RESET);
    u->in_x0 = 4;
    int avail = w - 5;                       // keep one column clear on the right
    if (avail < 4) avail = 4;
    int cur_col = 0;
    {
        size_t i = 0;
        while (i < u->inpos) {
            unsigned cp;
            size_t adv = u8_next(u->in + i, u->inpos - i, &cp);
            if (!adv) break;
            cur_col += cp == '\n' ? 1 : cp_width(cp);
            i += adv;
        }
    }
    size_t s0 = cur_col >= avail ? (size_t)(cur_col - avail + 1) : 0;
    u->in_start = s0;
    if (u->inlen == 0) {
        const char *ph = L(u, "Ask anything…  \"/help for commands\"",
                               "Спросите что угодно…  \"/help — команды\"");
        o_puts(&o, C_DIM);
        o_text(&o, ph, strlen(ph), avail);
        o_puts(&o, C_RESET);
        u->cur_col = u->in_x0 + 1;
    } else {
        size_t i = 0;
        int col = 0, out_col = 0;
        while (i < u->inlen && out_col < avail) {
            unsigned cp;
            size_t adv = u8_next(u->in + i, u->inlen - i, &cp);
            if (!adv) break;
            int cw = cp == '\n' ? 1 : cp_width(cp);
            if (col >= (int)s0) {
                if (col + cw > (int)s0 + avail) break;
                if (cp == '\n') o_puts(&o, "\xe2\x86\xb5");
                else o_add(&o, u->in + i, adv);
                out_col += cw;
            }
            col += cw;
            i += adv;
        }
        u->cur_col = u->in_x0 + (cur_col - (int)s0) + 1;
    }
    u->cur_row = row_in;

    // Status row: short labels on the left and progress on the right.
    row_begin(&o, row_build);
    {
        char ctx[16], left[512], right[320] = "";
        short_ctx(u->ctx, ctx, sizeof ctx);
        snprintf(left, sizeof left, "%s \xc2\xb7 %s \xc2\xb7 %s ctx \xc2\xb7 %s",
                 u->model[0] ? u->model : "model",
                 u->backend[0] ? u->backend : "cpu", ctx, u->mode);
        if (u->ask[0]) {
            snprintf(right, sizeof right, "%s", u->ask);
        } else if (u->busy) {
            static const char *const fr[] = {
                "\xe2\xa0\x8b", "\xe2\xa0\x99", "\xe2\xa0\xb9", "\xe2\xa0\xb8",
                "\xe2\xa0\xbc", "\xe2\xa0\xb4", "\xe2\xa0\xa6", "\xe2\xa0\xa7",
                "\xe2\xa0\x87", "\xe2\xa0\x8f"
            };
            double el = (now_ms() - u->busy_t0) / 1000.0;
            const char *sp = fr[(int)(el * 12) % 10];
            if (u->gen > 0)
                snprintf(right, sizeof right, "%s %ld tok \xc2\xb7 %.1f t/s", sp,
                         u->gen, u->tps);
            else
                snprintf(right, sizeof right, "%s %s %.1fs", sp,
                         L(u, "thinking…", "думаю…"), el);
        }
        int rx = 0;
        if (right[0]) {
            int rc = text_cols(right, strlen(right));
            rx = w - rc - 2;
            if (rx < 14) { right[0] = 0; rx = 0; }
        }
        int lavail = (rx > 0 ? rx - 4 : w - 4);
        if (lavail < 0) lavail = 0;
        o_printf(&o, "\x1b[%d;3H" C_DIM, row_build);
        o_text(&o, left, strlen(left), lavail);
        o_puts(&o, C_RESET);
        if (right[0]) {
            o_printf(&o, "\x1b[%d;%dH", row_build, rx + 1);
            o_puts(&o, u->ask[0] ? C_ACCENT : C_DIM);
            o_text(&o, right, strlen(right), w - rx - 1);
            o_puts(&o, C_RESET);
        }
    }

    // Hint line: keyboard help on the right, scroll indicator on the left.
    row_begin(&o, row_hint);
    if (u->scroll > 0) {
        o_puts(&o, C_DIM "  ↑ ");
        o_printf(&o, L(u, "%d lines", "%d строк"), (int)u->scroll);
        o_puts(&o, C_RESET);
    }
    {
        const char *hint = u->pal_open
            ? L(u, "↑↓ move   enter select   esc close",
                    "↑↓ выбор   enter выбрать   esc закрыть")
            : u->hint[0] ? u->hint
            : L(u, "shift+tab modes   ctrl+p commands   ctrl+o mouse",
                    "shift+tab режимы   ctrl+p команды   ctrl+o мышь");
        int hc = text_cols(hint, strlen(hint));
        int x = w - hc - 1;
        if (x < 1) x = 1;
        o_printf(&o, "\x1b[%d;%dH" C_DIM, row_hint, x + 1);
        o_text(&o, hint, strlen(hint), w - x);
        o_puts(&o, C_RESET);
    }

    // Bottom bar: a tinted strip with one settings button and the version.
    row_begin(&o, row_bar);
    o_puts(&o, C_BG1);
    o_spaces(&o, w);
    o_printf(&o, "\x1b[%d;1H", row_bar);
    {
        const char *slabel = L(u, "settings", "настройки");
        int sw = 4 + text_cols(slabel, strlen(slabel)) + 11;
        if (w >= 30 && sw < w - 12) {
            o_puts(&o, "  " C_ACCENT "⊙ " C_BG1 C_BOLD);
            o_puts(&o, slabel);
            o_puts(&o, C_RESET C_BG1 C_DIM "  /settings" C_RESET C_BG1);
            u->set_x0 = 3;
            u->set_x1 = sw;
        } else if (w >= 14) {
            o_puts(&o, "  " C_ACCENT "⊙ " C_BG1 C_BOLD);
            o_puts(&o, slabel);
            o_puts(&o, C_RESET C_BG1);
            u->set_x0 = 3;
            u->set_x1 = 4 + text_cols(slabel, strlen(slabel));
        } else {
            o_puts(&o, "  " C_ACCENT "⊙" C_RESET C_BG1);
            u->set_x0 = 3;
            u->set_x1 = 4;
        }
    }
    if (u->set_x1 > w) u->set_x1 = w;
    {
        char ver[48], badge[80] = "";
        snprintf(ver, sizeof ver, "v%s", u->version[0] ? u->version : "0");
        int vc = text_cols(ver, strlen(ver));
        int bc = 0;
        if (u->update[0]) {
            snprintf(badge, sizeof badge, "\xe2\x86\x91 v%s", u->update);
            bc = text_cols(badge, strlen(badge));
        }
        int total = vc + (bc ? 2 + bc : 0);
        int x = w - total - 1;
        u->upd_x0 = u->upd_x1 = 0;
        if (x > 20) {
            o_printf(&o, "\x1b[%d;%dH" C_DIM "%s" C_RESET C_BG1, row_bar, x + 1, ver);
            if (bc) {
                int ux = x + vc + 2;
                o_printf(&o, "\x1b[%d;%dH" C_BOLD C_GREEN "%s" C_RESET C_BG1,
                         row_bar, ux + 1, badge);
                u->upd_x0 = ux + 1;
                u->upd_x1 = ux + bc;
            }
        }
    }
    o_puts(&o, C_RESET);

    u->show_cursor = !u->busy && !u->ask[0];
    if (u->show_cursor) {
        int col = u->cur_col;
        if (col < 1) col = 1;
        if (col > w) col = w;
        o_printf(&o, "\x1b[%d;%dH\x1b[?25h", u->cur_row, col);
    }

    write_all(o.p ? o.p : "", o.n);
    free(o.p);
    free(vl.v);
}

static void render(ChatUI *u) {
    if (!u || !u->on) return;
    pthread_mutex_lock(&u->mtx);
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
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
        render(u);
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
    if (u->on) cui_stop(u);
    for (int i = 0; i < u->nblk; i++) free(u->blk[i].s);
    free(u->blk);
    free(u->in);
    free(u->pcmd);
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
    write_all(enter, sizeof enter - 1);
    render(u);
    return 1;
}

void cui_stop(ChatUI *u) {
    if (!u || !u->on) return;
    pthread_mutex_lock(&u->mtx);
    u->busy = 0;
    pthread_mutex_unlock(&u->mtx);
    if (u->thr_on) { pthread_join(u->thr, NULL); u->thr_on = 0; }
    static const char leave[] = "\x1b[0m\x1b[?25h\x1b[?1049l";
    write_all(leave, sizeof leave - 1);
    u->on = 0;
}

int cui_on(const ChatUI *u) { return u && u->on; }

void cui_set_lang(ChatUI *u, const char *lang) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->lang_ru = lang && (!strcmp(lang, "ru") || !strcmp(lang, "russian"));
    pthread_mutex_unlock(&u->mtx);
    render(u);
}
void cui_set_meta(ChatUI *u, const char *model, const char *backend,
                  const char *mode, int ctx) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    if (model) snprintf(u->model, sizeof u->model, "%s", model);
    if (backend) snprintf(u->backend, sizeof u->backend, "%s", backend);
    if (mode) snprintf(u->mode, sizeof u->mode, "%s", mode);
    u->ctx = ctx;
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_mode(ChatUI *u, const char *mode) {
    if (!u || !mode) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->mode, sizeof u->mode, "%s", mode);
    render_locked(u);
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
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_hint(ChatUI *u, const char *hint) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->hint, sizeof u->hint, "%s", hint ? hint : "");
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_busy(ChatUI *u, int busy) {
    if (!u) return;
    int join = 0;
    pthread_mutex_lock(&u->mtx);
    if (busy) {
        if (!u->busy) {
            u->busy = 1;
            u->busy_t0 = now_ms();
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
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
    if (join) { pthread_join(u->thr, NULL); u->thr_on = 0; }
}

void cui_set_progress(ChatUI *u, long gen, double tps) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->gen = gen;
    u->tps = tps;
    // During generation the spinner redraws on a timer; re-wrapping the whole
    // transcript per token would make a long session progressively slower.
    if (!spinner_draws(u)) render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_ask(ChatUI *u, const char *question) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->ask, sizeof u->ask, "%s", question ? question : "");
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_update(ChatUI *u, const char *version) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->update, sizeof u->update, "%s", version ? version : "");
    if (!u->update[0]) u->upd_x0 = u->upd_x1 = 0;
    render_locked(u);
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
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_clear_palette(ChatUI *u) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->pal_open = 0;
    u->npcmd = 0;
    u->pal_sel = 0;
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_clear(ChatUI *u) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    for (int i = 0; i < u->nblk; i++) free(u->blk[i].s);
    u->nblk = 0;
    u->cur = -1;
    u->scroll = 0;
    render_locked(u);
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
        u->scroll = 0;
    }
    if (!spinner_draws(u)) render_locked(u);      // the spinner redraws during generation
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
    if (!spinner_draws(u)) render_locked(u);      // one redraw per spinner tick, not per token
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
    u->scroll += lines;
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_page(ChatUI *u, int dir) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    int page = u->view_h > 2 ? u->view_h - 2 : 1;
    u->scroll += dir < 0 ? page : -page;
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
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
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_redraw(ChatUI *u) { render(u); }

void cui_resized(ChatUI *u) { render(u); }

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
    pthread_mutex_unlock(&u->mtx);

    (void)w;
    if (y == h && x >= set0 && x <= set1) return CUI_HIT_SETTINGS;
    if (y == h && upd0 > 0 && x >= upd0 && x <= upd1) return CUI_HIT_UPDATE;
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
    return CUI_HIT_VIEW;
}
