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
    // Shell-command card (st == CUI_CARD): header command, expandable body
    // in s, and the exit status shown in the footer.
    char *head;
    int card, expanded, ok;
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
    int ctx_used;
    char title[160];
    CuiMcp mcp[CUI_MAX_MCP];
    int nmcp;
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

    // Per-viewport hit testing: which transcript block occupies each row.
    int *row_blk;
    int row_blk_cap;
    int jump_x0, jump_x1;
    int shell_x0, shell_x1;

    // Active shell commands (bottom bar and Shell panel list only these).
    struct { int id; char *cmd; double t0; } shell[16];
    int nshell, shell_next_id;

    // Last rendered transcript rows as plain text, used by mouse selection.
    char **vis_text;
    int vis_n, view_w;
    int sel_active, sel_r0, sel_c0, sel_r1, sel_c1;

    // Shell panel overlay.
    int panel_open, panel_tab, panel_sel;
    int panel_top, panel_vis;
    int panel_tab_x0[3], panel_tab_x1[3];
    int panel_sel_blk;
    int *panel_map;
    int panel_map_cap;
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

// ---- layout ---------------------------------------------------------------

typedef struct {
    const char *s;
    size_t n;
    CuiStyle st;
    int first;
    int blk;                 // source block index, -1 for generated rows
    int kind;                // CUI_CARD line kind (1 top, 2 top cont, 3 body, 4 earlier, 5 foot)
    char *own;               // allocated text freed after render, or NULL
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
    vl->v[vl->n].blk = -1;
    vl->v[vl->n].kind = 0;
    vl->v[vl->n].own = NULL;
    vl->n++;
}

static VLine *vl_push2(VLines *vl, const char *s, size_t n, CuiStyle st,
                       int kind, int blk, char *own) {
    if (vl->n == vl->cap) {
        int cap = vl->cap ? vl->cap * 2 : 256;
        VLine *p = realloc(vl->v, sizeof *p * (size_t)cap);
        if (!p) { free(own); return NULL; }
        vl->v = p;
        vl->cap = cap;
    }
    VLine *v = &vl->v[vl->n++];
    v->s = s; v->n = n; v->st = st; v->first = 1;
    v->blk = blk; v->kind = kind; v->own = own;
    return v;
}

static int style_indent(CuiStyle st) {
    if (st == CUI_CARD) return 0;
    return 2;
}

// Blank separators are reserved for the main conversation turns. Notes,
// stats and errors stay attached to the answer they belong to, so several
// status lines do not push the transcript off a small terminal.
static int block_gap(CuiStyle prev, CuiStyle cur) {
    (void)prev;
    return cur == CUI_USER || cur == CUI_ASSIST || cur == CUI_TOOL ||
           cur == CUI_CARD;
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

// Wrap text into CUI_CARD rows; kind_first is used for the first visual
// row, kind_rest for its continuations.
static void wrap_kind(const char *p, size_t len, int tw, VLines *vl,
                      int blk, int kind_first, int kind_rest) {
    if (tw < 4) tw = 4;
    const char *end = p + len;
    int first = 1;
    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t ll = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (ll == 0) {
            vl_push2(vl, "", 0, CUI_CARD, first ? kind_first : kind_rest, blk, NULL);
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
                const char *seg;
                size_t segn;
                if (i < ll && last_space != SIZE_MAX && last_space > off) {
                    seg = p + off;
                    segn = last_space - off;
                    off = last_space;
                    while (off < ll && p[off] == ' ') off++;
                } else {
                    seg = p + off;
                    segn = i > off ? i - off : 1;
                    off += segn;
                }
                vl_push2(vl, seg, segn, CUI_CARD,
                         first ? kind_first : kind_rest, blk, NULL);
                first = 0;
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
}

static void wrap_card(const ChatUI *u, const Block *b, int blk, int width,
                      VLines *vl) {
    int topw = width - 5;
    if (topw < 4) topw = 4;
    const char *head = b->head ? b->head : "";
    wrap_kind(head, strlen(head), topw, vl, blk, 1, 2);

    // Split the output into logical lines and count them; a trailing newline
    // does not create an extra empty row.
    const char *body = b->s ? b->s : "";
    size_t bl = b->len;
    int total = 0;
    {
        size_t i = 0;
        while (i < bl) {
            size_t j = i;
            while (j < bl && body[j] != '\n') j++;
            total++;
            i = j < bl ? j + 1 : bl;
            if (i == bl && j < bl) break;      // trailing newline
        }
    }
    int show = b->expanded ? total : (total > 6 ? 6 : total);
    int skip = total - show;
    if (skip > 0) {
        char buf[128];
        if (u->lang_ru)
            snprintf(buf, sizeof buf, "… ещё строк: %d", skip);
        else
            snprintf(buf, sizeof buf, "(%d earlier lines)", skip);
        char *own = strdup(buf);
        if (own) vl_push2(vl, own, strlen(own), CUI_CARD, 4, blk, own);
    }
    int idx = 0;
    size_t i = 0;
    int bodyw = width - 2;
    if (bodyw < 4) bodyw = 4;
    while (i < bl) {
        size_t j = i;
        while (j < bl && body[j] != '\n') j++;
        if (idx >= skip)
            wrap_kind(body + i, j - i, bodyw, vl, blk, 3, 3);
        idx++;
        if (j >= bl) break;
        i = j + 1;
        if (i >= bl) break;
    }
    char foot[160];
    if (u->lang_ru)
        snprintf(foot, sizeof foot, "%s · %s",
                 b->ok ? "✓ готово" : "✗ ошибка",
                 b->expanded ? "свернуть" : "раскрыть лог");
    else
        snprintf(foot, sizeof foot, "%s · %s",
                 b->ok ? "✓ ok" : "✗ failed",
                 b->expanded ? "collapse" : "expand log");
    char *own = strdup(foot);
    int fw = width - 3;
    if (own) {
        int before = vl->n;
        wrap_kind(own, strlen(own), fw < 4 ? 4 : fw, vl, blk, 5, 5);
        if (vl->n > before) vl->v[before].own = own;
        else free(own);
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
    case CUI_CARD: {
        int pc = 2;
        switch (l->kind) {
        case 1: o_puts(o, C_ACCENT "\xe2\x95\xad\xe2\x94\x80 $" C_RESET " "); pc = 5; break;
        case 2: o_puts(o, C_BORDER "\xe2\x94\x82" C_RESET "    "); pc = 5; break;
        case 3: o_puts(o, C_BORDER "\xe2\x94\x82 " C_RESET); pc = 2; break;
        case 4: o_puts(o, C_BORDER "\xe2\x94\x82 " C_RESET C_DIM); pc = 2; break;
        case 5: o_puts(o, C_BORDER "\xe2\x95\xb0\xe2\x94\x80 " C_RESET); pc = 3; break;
        default: o_puts(o, "  "); break;
        }
        int cols = width - pc;
        if (cols < 1) cols = 1;
        o_text(o, l->s, l->n, cols);
        o_puts(o, C_RESET);
        return;
    }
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

// Plain (uncoloured) text of one rendered transcript line, truncated to the
// transcript width. Used by mouse selection and by highlighted rows.
static int line_prefix(const VLine *l, char *out, size_t cap) {
    const char *p = "  ";
    switch (l->st) {
    case CUI_USER: p = "\xe2\x94\x83 "; break;
    case CUI_ASSIST: p = l->first ? "\xe2\x97\x8f " : "  "; break;
    case CUI_THINK: p = l->first ? "\xc2\xb7 " : "  "; break;
    case CUI_TOOL: p = l->first ? "\xe2\x8f\xba " : "  "; break;
    case CUI_CARD:
        switch (l->kind) {
        case 1: p = "\xe2\x95\xad\xe2\x94\x80 $ "; break;
        case 2: p = "\xe2\x94\x82    "; break;
        case 3: p = "\xe2\x94\x82 "; break;
        case 4: p = "\xe2\x94\x82 "; break;
        case 5: p = "\xe2\x95\xb0\xe2\x94\x80 "; break;
        default: p = "  "; break;
        }
        break;
    default: break;
    }
    snprintf(out, cap, "%s", p);
    int cols = 0;
    for (const unsigned char *q = (const unsigned char *)p; *q;) {
        if (*q < 0x80) { q++; cols++; }
        else if ((*q & 0xE0) == 0xC0) { q += 2; cols++; }
        else if ((*q & 0xF0) == 0xE0) { q += 3; cols++; }
        else if ((*q & 0xF8) == 0xF0) { q += 4; cols += 2; }
        else { q++; cols++; }
    }
    return cols;
}

static char *vline_plain(const VLine *l, int width) {
    char *out = malloc(4096);
    if (!out) return NULL;
    size_t n = 0;
    int cols = line_prefix(l, out, 4096);
    n = strlen(out);
    size_t i = 0;
    while (i < l->n && cols < width && n + 8 < 4096) {
        unsigned cp;
        size_t adv = u8_next(l->s + i, l->n - i, &cp);
        if (!adv) break;
        int w = cp_width(cp);
        if (cols + w > width) break;
        if (n + adv + 1 >= 4096) break;
        memcpy(out + n, l->s + i, adv);
        n += adv;
        cols += w;
        i += adv;
    }
    out[n] = 0;
    return out;
}

static size_t byte_at_col(const char *s, int col) {
    size_t i = 0;
    int c = 0;
    while (s[i]) {
        unsigned cp;
        size_t adv = u8_next(s + i, strlen(s + i), &cp);
        if (!adv) break;
        int w = cp_width(cp);
        if (c >= col) return i;
        if (c + w > col) return i;
        c += w;
        i += adv;
    }
    return i;
}

static size_t byte_after_col(const char *s, int col) {
    size_t i = 0;
    int c = 0;
    while (s[i]) {
        unsigned cp;
        size_t adv = u8_next(s + i, strlen(s + i), &cp);
        if (!adv) break;
        int w = cp_width(cp);
        if (c > col) break;
        c += w;
        i += adv;
    }
    return i;
}

static void vis_text_free(ChatUI *u) {
    if (u->vis_text) {
        for (int i = 0; i < u->vis_n; i++) free(u->vis_text[i]);
        free(u->vis_text);
    }
    u->vis_text = NULL;
    u->vis_n = 0;
}

static void sel_range(const ChatUI *u, int row, int *c0, int *c1, int *on) {
    *on = 0;
    if (!u->sel_active || u->vis_n <= 0 || row < 0 || row >= u->vis_n) return;
    int r0 = u->sel_r0, r1 = u->sel_r1, a = u->sel_c0, b = u->sel_c1;
    if (r0 > r1 || (r0 == r1 && a > b)) {
        int t = r0; r0 = r1; r1 = t;
        t = a; a = b; b = t;
    }
    if (row < r0 || row > r1) return;
    int w = u->view_w > 0 ? u->view_w : 1;
    if (r0 == r1) {
        if (a < 0) a = 0;
        if (b >= w) b = w - 1;
        if (a > b) return;
        *c0 = a; *c1 = b; *on = 1;
    } else if (row == r0) {
        if (a < 0) a = 0;
        *c0 = a; *c1 = w - 1; *on = a <= *c1;
    } else if (row == r1) {
        if (b >= w) b = w - 1;
        *c0 = 0; *c1 = b; *on = b >= 0;
    } else {
        *c0 = 0; *c1 = w - 1; *on = 1;
    }
}

// Rewrite one row with the selected display columns in reverse video.
static void draw_sel_row(Out *o, const char *s, int c0, int c1) {
    o_puts(o, C_RESET);
    int col = 0, rev = 0;
    size_t i = 0, len = strlen(s);
    while (i < len) {
        unsigned cp;
        size_t adv = u8_next(s + i, len - i, &cp);
        if (!adv) break;
        int w = cp_width(cp);
        if (col > c1) break;
        if (col >= c0 && col + w - 1 <= c1 && !rev) {
            o_puts(o, C_REV);
            rev = 1;
        } else if (rev && (col < c0 || col > c1)) {
            o_puts(o, C_RESET);
            rev = 0;
        }
        if (col >= c0 && col <= c1) {
            o_add(o, s + i, adv);
        } else {
            o_add(o, s + i, adv);
        }
        col += w;
        i += adv;
    }
    if (rev) o_puts(o, C_RESET);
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

// Right sidebar: conversation title, context usage and MCP server states.
static void draw_sidebar(Out *o, const ChatUI *u, int full_w, int main_w,
                         int side_w, int h) {
    (void)side_w;
    int div = main_w + 1;            // vertical divider column (1-based)
    int x = div + 2;                 // one space after the divider
    int inner = full_w - x + 1;
    if (inner < 4) return;
    for (int r = 1; r <= h; r++) {
        o_printf(o, "\x1b[%d;%dH" C_BORDER "\xe2\x94\x82" C_RESET, r, div);
        o_printf(o, "\x1b[%d;%dH\x1b[K", r, x);
    }
    const char *title = u->title[0] ? u->title
                                    : L(u, "New chat", "Новый чат");
    o_printf(o, "\x1b[1;%dH" C_BOLD C_ACCENT, x);
    o_text(o, title, strlen(title), inner);
    o_puts(o, C_RESET);

    int row = 3;
    if (row + 2 < h) {
        o_printf(o, "\x1b[%d;%dH" C_GRAY, row, x);
        o_puts(o, L(u, "Context", "Контекст"));
        o_puts(o, C_RESET);
        long used = u->ctx_used > 0 ? u->ctx_used : 0;
        char line[96];
        snprintf(line, sizeof line, "%ld %s", used,
                 L(u, "tokens", "токенов"));
        o_printf(o, "\x1b[%d;%dH" C_RED "%s" C_RESET, row + 1, x, line);
        int pct = u->ctx > 0 ? (int)(used * 100 / u->ctx) : 0;
        snprintf(line, sizeof line, "%d%% %s", pct, L(u, "used", "занято"));
        o_printf(o, "\x1b[%d;%dH" C_DIM "%s" C_RESET, row + 2, x, line);
    }
    row = 6;
    if (row < h) {
        o_printf(o, "\x1b[%d;%dH" C_BOLD C_ACCENT "\xe2\x96\xbc MCP" C_RESET, row, x);
    }
    row++;
    if (u->nmcp == 0) {
        if (row < h) {
            o_printf(o, "\x1b[%d;%dH" C_DIM "%s" C_RESET, row, x,
                     L(u, "no servers", "нет серверов"));
        }
        return;
    }
    for (int i = 0; i < u->nmcp && row < h; i++, row++) {
        const char *name = u->mcp[i].name ? u->mcp[i].name : "";
        const char *status = u->mcp[i].ok ? L(u, "Connected", "подключён")
                                         : L(u, "Error", "ошибка");
        int sc = text_cols(status, strlen(status));
        int avail = inner - sc - 2;
        if (avail < 4) avail = inner - 2;
        o_printf(o, "\x1b[%d;%dH", row, x);
        o_puts(o, u->mcp[i].ok ? C_GREEN "\xe2\x80\xa2 " C_RESET
                              : C_RED "\xe2\x80\xa2 " C_RESET);
        o_text(o, name, strlen(name), avail);
        int nc = text_cols(name, strlen(name));
        if (nc > avail) nc = avail;
        if (inner - 2 - nc >= sc) {
            int sx = full_w - sc;
            o_printf(o, "\x1b[%d;%dH%s%s%s", row, sx,
                     u->mcp[i].ok ? C_GREEN : C_RED, status, C_RESET);
        }
    }
}

static void render_locked(ChatUI *u) {
    if (!u->on || u->quiet) return;
    get_size(u);

    int full_w = u->w, h = u->h;
    int resized = u->prev_w && (u->prev_w != full_w || u->prev_h != h);
    u->prev_w = full_w;
    u->prev_h = h;
    int side_w = 0;
    if (full_w >= 96 && h >= 18) {
        side_w = full_w / 4;
        if (side_w < 28) side_w = 28;
        if (side_w > 38) side_w = 38;
        if (full_w - side_w - 1 < 60) side_w = 0;
    }
    int w = full_w - (side_w ? side_w + 1 : 0);
    int view_top = 2;
    // Leave one blank row (h-4) between the transcript and the input row
    // (h-3): streaming answers then stop short of the prompt instead of
    // appearing to run into or hide behind it.
    int view_h = h - 6;              // rows 2..h-5, gap h-4, input h-3
    if (view_h < 1) view_h = 1;
    u->view_top = view_top;
    u->view_h = view_h;

    // Flatten the transcript and clamp the scroll offset. The last column of
    // the transcript viewport is the scrollbar, so text wraps one column
    // narrower.
    int vw = w > 24 ? w - 1 : w;
    VLines vl = {0};
    for (int i = 0; i < u->nblk; i++) {
        if (i > 0 && block_gap(u->blk[i - 1].st, u->blk[i].st))
            vl_push(&vl, "", 0, CUI_NOTE, 0);
        int before = vl.n;
        if (u->blk[i].st == CUI_CARD)
            wrap_card(u, &u->blk[i], i, vw, &vl);
        else
            wrap_block(&u->blk[i], vw, &vl);
        for (int k = before; k < vl.n; k++)
            if (vl.v[k].blk < 0) vl.v[k].blk = i;
    }
    u->total = vl.n;
    int max_scroll = vl.n > view_h ? vl.n - view_h : 0;
    u->max_scroll = max_scroll;
    if (u->scroll < 0) u->scroll = 0;
    if (u->scroll > max_scroll) u->scroll = max_scroll;
    int start = vl.n - view_h - u->scroll;
    if (start < 0) start = 0;

    vis_text_free(u);
    u->view_w = vw;
    u->vis_text = calloc((size_t)view_h, sizeof *u->vis_text);
    if (u->vis_text) {
        u->vis_n = view_h;
        for (int i = 0; i < view_h; i++) {
            int idx = start + i;
            u->vis_text[i] = idx >= 0 && idx < vl.n
                ? vline_plain(&vl.v[idx], vw) : strdup("");
        }
    }

    if (u->row_blk_cap < h) {
        int *p = realloc(u->row_blk, sizeof *p * (size_t)h);
        if (p) { u->row_blk = p; u->row_blk_cap = h; }
    }
    if (u->row_blk)
        for (int r = 0; r < h; r++) u->row_blk[r] = -1;
    for (int i = 0; i < view_h; i++) {
        int idx = start + i;
        if (u->row_blk && idx >= 0 && idx < vl.n)
            u->row_blk[view_top + i - 1] = vl.v[idx].blk;
    }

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
        int sc0 = 0, sc1 = 0, selected = 0;
        sel_range(u, i, &sc0, &sc1, &selected);
        if (selected && u->vis_text && i < u->vis_n && u->vis_text[i])
            draw_sel_row(&o, u->vis_text[i], sc0, sc1);
        else if (idx >= 0 && idx < vl.n)
            draw_vline(&o, &vl.v[idx], vw);
    }
    if (u->nblk > 0 && u->max_scroll > 0 && w > 24) {
        int thumb = (int)((long)view_h * view_h / (vl.n > 0 ? vl.n : 1));
        if (thumb < 1) thumb = 1;
        if (thumb > view_h) thumb = view_h;
        int track = view_h - thumb;
        long pos = track > 0
            ? (long)track * (u->max_scroll - u->scroll) / u->max_scroll : 0;
        for (int i = 0; i < view_h; i++) {
            o_printf(&o, "\x1b[%d;%dH", view_top + i, w);
            if (i >= pos && i < pos + thumb)
                o_puts(&o, C_ACCENT "\xe2\x96\x88" C_RESET);
            else
                o_puts(&o, C_BORDER "\xe2\x94\x82" C_RESET);
        }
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

    // Shell panel: a compact overlay docked at the bottom of the transcript.
    // Tabs mirror OpenCode (Subagents / Shell / Terminals); the Shell tab lists
    // command cards, and selecting one expands its output log.
    if (u->panel_map_cap < h) {
        int *p = realloc(u->panel_map, sizeof *p * (size_t)h);
        if (p) { u->panel_map = p; u->panel_map_cap = h; }
    }
    if (u->panel_map)
        for (int r = 0; r < h; r++) u->panel_map[r] = -1;
    u->panel_top = 0;
    u->panel_vis = 0;
    for (int t = 0; t < 3; t++) u->panel_tab_x0[t] = u->panel_tab_x1[t] = 0;
    if (u->panel_open && !u->pal_open) {
        int nc = u->nshell;
        int maxvis = view_h - 3;
        if (maxvis < 1) maxvis = 1;
        int vis = u->panel_tab == 1 && nc > 0
                  ? (nc < maxvis ? nc : maxvis) : 1;
        int height = vis + 3;
        if (height > view_h) { height = view_h; vis = height > 3 ? height - 3 : 1; }
        int top = view_top + view_h - height;
        if (top < view_top) top = view_top;
        u->panel_top = top;
        u->panel_vis = vis;

        // Tab strip.
        row_begin(&o, top);
        const char *tabs[3] = {
            L(u, "Subagents", "Субагенты"),
            "Shell",
            L(u, "Terminals", "Терминалы"),
        };
        int col = 2;
        for (int t = 0; t < 3; t++) {
            int tw = text_cols(tabs[t], strlen(tabs[t]));
            o_printf(&o, "\x1b[%d;%dH", top, col);
            o_puts(&o, t == u->panel_tab ? C_ACCENT C_BOLD : C_DIM);
            o_text(&o, tabs[t], strlen(tabs[t]), tw);
            o_puts(&o, C_RESET);
            u->panel_tab_x0[t] = col;
            u->panel_tab_x1[t] = col + tw - 1;
            col += tw + 2;
        }
        if (w > col + 6)
            o_printf(&o, "\x1b[%d;%dH" C_DIM "esc" C_RESET, top, w - 3);
        row_begin(&o, top + 1);
        o_puts(&o, C_BORDER);
        for (int k = 0; k < w; k++) o_puts(&o, "\xe2\x94\x80");
        o_puts(&o, C_RESET);

        int sel = u->panel_sel;
        if (u->panel_tab == 1 && nc > 0) {
            if (sel < 0 || sel >= nc) sel = nc - 1;
            u->panel_sel = sel;
            int off = sel >= vis ? sel - vis + 1 : 0;
            for (int i = 0; i < vis; i++) {
                int idx = off + i;
                if (idx >= nc) break;
                int row = top + 2 + i;
                row_begin(&o, row);
                if (idx == sel) {
                    o_puts(&o, C_SEL);
                    o_spaces(&o, w);
                    o_printf(&o, "\x1b[%d;1H" C_SEL, row);
                    o_puts(&o, "\xe2\x96\xb6 ");
                } else {
                    o_puts(&o, "  ");
                }
                int avail = w - 10;
                if (avail < 4) avail = 4;
                o_puts(&o, idx == sel ? "\x1b[38;5;231m" : C_ACCENT);
                o_puts(&o, "\xe2\x97\x8f ");
                o_puts(&o, "\x1b[38;5;231m");
                o_puts(&o, C_BOLD);
                const char *cmd = u->shell[idx].cmd ? u->shell[idx].cmd : "";
                o_text(&o, cmd, strlen(cmd), avail);
                char el[32];
                double sec = (now_ms() - u->shell[idx].t0) / 1000.0;
                snprintf(el, sizeof el, "%.1fs", sec < 0 ? 0 : sec);
                int ec = text_cols(el, strlen(el));
                if (w > ec + 4) {
                    o_printf(&o, "\x1b[%d;%dH" C_DIM, row, w - ec);
                    o_puts(&o, el);
                }
                o_puts(&o, C_RESET);
            }
        } else {
            row_begin(&o, top + 2);
            o_puts(&o, C_DIM "  ");
            const char *msg;
            if (u->panel_tab == 0)
                msg = L(u, "Subagents are planned for plan mode",
                           "Субагенты запланированы для режима plan");
            else if (u->panel_tab == 2)
                msg = L(u, "No terminals yet", "Терминалов пока нет");
            else
                msg = L(u, "No active shell commands", "Нет активных команд");
            o_text(&o, msg, strlen(msg), w - 4);
            o_puts(&o, C_RESET);
        }
        row_begin(&o, top + height - 1);
        o_puts(&o, C_DIM);
        const char *ph = L(u, "  \xe2\x86\x91\xe2\x86\x93 select  enter expand  tab tabs  ctrl+b close",
                              "  \xe2\x86\x91\xe2\x86\x93 выбор  enter раскрыть  tab вкладки  ctrl+b закрыть");
        o_text(&o, ph, strlen(ph), w - 2);
        o_puts(&o, C_RESET);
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
        char ctx[48], left[512], right[320] = "";
        int pct = u->ctx > 0 ? (int)((long)u->ctx_used * 100 / u->ctx) : 0;
        if (u->ctx_used > 0)
            snprintf(ctx, sizeof ctx, "%d/%d (%d%%)", u->ctx_used, u->ctx, pct);
        else {
            char brief[16];
            short_ctx(u->ctx, brief, sizeof brief);
            snprintf(ctx, sizeof ctx, "%s ctx", brief);
        }
        snprintf(left, sizeof left, "%s \xc2\xb7 %s \xc2\xb7 %s \xc2\xb7 %s",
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
    u->jump_x0 = u->jump_x1 = 0;
    row_begin(&o, row_hint);
    if (u->scroll > 0) {
        o_puts(&o, C_DIM "  ↑ ");
        o_printf(&o, L(u, "%d lines", "%d строк"), (int)u->scroll);
        o_puts(&o, C_RESET);
    }
    {
        if (u->scroll > 0) {
            const char *jl = L(u, "Jump to latest ↓", "К последним ↓");
            int jc = text_cols(jl, strlen(jl));
            int jx = w - jc - 2;
            if (jx > 12) {
                o_printf(&o, "\x1b[%d;%dH" C_ACCENT C_BOLD, row_hint, jx + 1);
                o_text(&o, jl, strlen(jl), jc);
                o_puts(&o, C_RESET);
                u->jump_x0 = jx + 1;
                u->jump_x1 = jx + jc;
            }
        } else {
            const char *hint = u->pal_open
                ? L(u, "↑↓ move   enter select   esc close",
                        "↑↓ выбор   enter выбрать   esc закрыть")
                : u->hint[0] ? u->hint
                : L(u, "shift+tab modes   ctrl+p commands   PgUp/PgDn scroll",
                        "shift+tab режимы   ctrl+p команды   PgUp/PgDn прокрутка");
            int hc = text_cols(hint, strlen(hint));
            int x = w - hc - 1;
            if (x < 1) x = 1;
            o_printf(&o, "\x1b[%d;%dH" C_DIM, row_hint, x + 1);
            o_text(&o, hint, strlen(hint), w - x);
            o_puts(&o, C_RESET);
        }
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
    u->shell_x0 = u->shell_x1 = 0;
    {
        char ver[48], badge[80] = "", mid[160] = "";
        int ncards = u->nshell;
        snprintf(ver, sizeof ver, "v%s", u->version[0] ? u->version : "0");
        int vc = text_cols(ver, strlen(ver));
        int bc = 0;
        if (u->update[0]) {
            snprintf(badge, sizeof badge, "\xe2\x86\x91 v%s", u->update);
            bc = text_cols(badge, strlen(badge));
        }
        if (ncards > 0)
            snprintf(mid, sizeof mid, L(u, "\xe2\x97\x8f %d running \xc2\xb7 ctrl+p commands",
                                             "\xe2\x97\x8f %d выполняется \xc2\xb7 ctrl+p команды"),
                     ncards);
        else
            snprintf(mid, sizeof mid, "%s", L(u, "ctrl+p commands", "ctrl+p команды"));
        int mc = text_cols(mid, strlen(mid));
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
        int mx = w - total - 3 - mc;
        if (mx > 18) {
            o_printf(&o, "\x1b[%d;%dH" C_ACCENT, row_bar, mx + 1);
            o_puts(&o, mid);
            o_puts(&o, C_RESET C_BG1);
            if (ncards > 0) {
                u->shell_x0 = mx + 1;
                u->shell_x1 = mx + mc;
            }
        }
    }
    o_puts(&o, C_RESET);

    if (side_w > 0) draw_sidebar(&o, u, full_w, w, side_w, h);

    u->show_cursor = !u->busy && !u->ask[0];
    if (u->show_cursor) {
        int col = u->cur_col;
        if (col < 1) col = 1;
        if (col > w) col = w;
        o_printf(&o, "\x1b[%d;%dH\x1b[?25h", u->cur_row, col);
    }

    write_all(o.p ? o.p : "", o.n);
    free(o.p);
    for (int i = 0; i < vl.n; i++) free(vl.v[i].own);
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
    vis_text_free(u);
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

void cui_set_title(ChatUI *u, const char *title) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    snprintf(u->title, sizeof u->title, "%s", title ? title : "");
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_set_context_used(ChatUI *u, int used) {
    if (!u) return;
    if (used < 0) used = 0;
    pthread_mutex_lock(&u->mtx);
    int changed = u->ctx_used != used;
    u->ctx_used = used;
    if (changed && !u->busy) render_locked(u);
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
    if (!u->busy) render_locked(u);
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
    for (int i = 0; i < u->nblk; i++) { free(u->blk[i].s); free(u->blk[i].head); }
    u->nblk = 0;
    u->cur = -1;
    u->scroll = 0;
    u->panel_sel = -1;
    u->sel_active = 0;
    u->title[0] = 0;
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
    u->sel_active = 0;
    u->scroll += lines;
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_page(ChatUI *u, int dir) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->sel_active = 0;
    int page = u->view_h > 2 ? u->view_h - 2 : 1;
    u->scroll += dir < 0 ? page : -page;
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_jump_latest(ChatUI *u) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    u->sel_active = 0;
    u->scroll = 0;
    render_locked(u);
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
    if (!spinner_draws(u)) render_locked(u);
    pthread_mutex_unlock(&u->mtx);
    free(head);
}

void cui_toggle_card(ChatUI *u, int blk) {
    if (!u) return;
    pthread_mutex_lock(&u->mtx);
    if (blk >= 0 && blk < u->nblk && u->blk[blk].card) {
        u->blk[blk].expanded = !u->blk[blk].expanded;
        render_locked(u);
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
    u->shell[i].t0 = now_ms();
    u->nshell++;
    render_locked(u);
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
    render_locked(u);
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
    render_locked(u);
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
        render_locked(u);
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
        render_locked(u);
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
        size_t i0 = byte_at_col(s, c0);
        size_t i1 = byte_after_col(s, c1);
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
    render_locked(u);
    pthread_mutex_unlock(&u->mtx);
}

void cui_panel_tab(ChatUI *u, int tab) {
    if (!u) return;
    if (tab < 0) tab = 0;
    if (tab > 2) tab = 2;
    pthread_mutex_lock(&u->mtx);
    u->panel_tab = tab;
    u->panel_sel = -1;
    render_locked(u);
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
    if (redraw) render_locked(u);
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
