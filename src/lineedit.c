#include "lineedit.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static void le_ensure(LineEdit *e, size_t extra) {
    if (e->len + extra + 1 <= e->cap) return;
    size_t c = (e->len + extra + 1) * 2;
    char *p = realloc(e->buf, c);
    if (!p) return;
    e->buf = p;
    e->cap = c;
}

static void le_insert_mem(LineEdit *e, const char *s, size_t n) {
    if (!n) return;
    le_ensure(e, n);
    if (e->len + n + 1 > e->cap) return;     // allocation failed
    memmove(e->buf + e->pos + n, e->buf + e->pos, e->len - e->pos);
    memcpy(e->buf + e->pos, s, n);
    e->len += n;
    e->pos += n;
    e->buf[e->len] = 0;
}

static void le_delete_range(LineEdit *e, size_t a, size_t b) {
    if (a >= b || b > e->len) return;
    memmove(e->buf + a, e->buf + b, e->len - b);
    e->len -= b - a;
    if (e->pos > b) e->pos -= b - a;
    else if (e->pos > a) e->pos = a;
    e->buf[e->len] = 0;
}

static size_t prev_cp(const char *s, size_t pos) {
    if (!pos) return 0;
    pos--;
    while (pos > 0 && ((unsigned char)s[pos] & 0xC0) == 0x80) pos--;
    return pos;
}

static size_t next_cp(const char *s, size_t len, size_t pos) {
    if (pos >= len) return len;
    pos++;
    while (pos < len && ((unsigned char)s[pos] & 0xC0) == 0x80) pos++;
    return pos;
}

static void le_set_buf(LineEdit *e, const char *s) {
    size_t n = s ? strlen(s) : 0;
    if (n + 1 > e->cap) {
        char *p = realloc(e->buf, n + 1);
        if (!p) return;
        e->buf = p;
        e->cap = n + 1;
    }
    if (s) memcpy(e->buf, s, n);
    e->buf[n] = 0;
    e->len = n;
    e->pos = n;
}

void le_init(LineEdit *e) {
    memset(e, 0, sizeof *e);
}

void le_clear(LineEdit *e) {
    e->len = e->pos = 0;
    if (e->buf && e->cap) e->buf[0] = 0;
}

void le_set(LineEdit *e, const char *s, size_t n, size_t pos) {
    if (!e) return;
    le_ensure(e, n);
    if (n + 1 > e->cap) return;               // allocation failed
    if (s && n) memcpy(e->buf, s, n);
    e->buf[n] = 0;
    e->len = n;
    e->pos = pos > n ? n : pos;
}

void le_reset(LineEdit *e) {
    le_clear(e);
    e->state = 0;
    e->seqn = 0;
    e->paste = 0;
    e->last_cr = 0;
    e->submit = e->eof = e->cancel = e->clear = 0;
    e->hidx = e->nhist;
    free(e->draft);
    e->draft = NULL;
}

void le_free(LineEdit *e) {
    free(e->buf);
    for (int i = 0; i < e->nhist; i++) free(e->hist[i]);
    free(e->hist);
    free(e->draft);
    memset(e, 0, sizeof *e);
}

// Keep recall bounded: a chat left open for days would otherwise keep every
// submitted line until exit.
#define LE_MAX_HIST 1000

void le_add_history(LineEdit *e, const char *s) {
    if (!s || !*s) return;
    if (e->nhist > 0 && !strcmp(e->hist[e->nhist - 1], s)) return;
    if (e->nhist >= LE_MAX_HIST) {
        free(e->hist[0]);
        memmove(e->hist, e->hist + 1, sizeof(char *) * (size_t)(e->nhist - 1));
        e->nhist--;
        if (e->hidx > 0) e->hidx--;
    }
    if (e->nhist == e->hcap) {
        int c = e->hcap ? e->hcap * 2 : 16;
        char **p = realloc(e->hist, (size_t)c * sizeof *p);
        if (!p) return;
        e->hist = p;
        e->hcap = c;
    }
    e->hist[e->nhist] = strdup(s);
    if (!e->hist[e->nhist]) return;
    e->nhist++;
    e->hidx = e->nhist;
}

static void hist_prev(LineEdit *e) {
    if (!e->nhist || e->hidx == 0) return;
    if (e->hidx == e->nhist) {
        free(e->draft);
        e->draft = strdup(e->buf ? e->buf : "");
    }
    e->hidx--;
    le_set_buf(e, e->hist[e->hidx]);
}

static void hist_next(LineEdit *e) {
    if (!e->nhist || e->hidx >= e->nhist) return;
    e->hidx++;
    if (e->hidx == e->nhist) le_set_buf(e, e->draft ? e->draft : "");
    else le_set_buf(e, e->hist[e->hidx]);
}

// Insert pasted bytes, normalizing CRLF/CR to LF. The paste's newlines are
// literal: only the Enter after ESC[201~ submits.
static void le_paste_byte(LineEdit *e, unsigned char c) {
    if (c == '\r') {
        char nl = '\n';
        le_insert_mem(e, &nl, 1);
        e->last_cr = 1;
    } else if (c == '\n') {
        if (!e->last_cr) {
            char nl = '\n';
            le_insert_mem(e, &nl, 1);
        }
        e->last_cr = 0;
    } else {
        le_insert_mem(e, (const char *)&c, 1);
        e->last_cr = 0;
    }
}

static void handle_csi(LineEdit *e, unsigned char final) {
    int n = e->seqn ? atoi(e->seq) : 0;
    switch (final) {
    case 'A': hist_prev(e); break;
    case 'B': hist_next(e); break;
    case 'C': e->pos = next_cp(e->buf, e->len, e->pos); break;
    case 'D': e->pos = prev_cp(e->buf, e->pos); break;
    case 'H': e->pos = 0; break;
    case 'F': e->pos = e->len; break;
    case 'u':                       // CSI-u: Shift/Ctrl+Enter = newline
        if (e->seq[0] == '1' && e->seq[1] == '3' &&
            (strstr(e->seq, ";2") || strstr(e->seq, ";5")))
            le_insert_mem(e, "\n", 1);
        break;
    case '~':
        if (n == 1 || n == 7) e->pos = 0;
        else if (n == 4 || n == 8) e->pos = e->len;
        else if (n == 3 && e->pos < e->len)
            le_delete_range(e, e->pos, next_cp(e->buf, e->len, e->pos));
        else if (n == 200) e->paste = 1;
        else if (n == 201) e->paste = 0;
        else if (n == 27 && strstr(e->seq, ";13"))   // modifyOtherKeys Shift+Enter
            le_insert_mem(e, "\n", 1);
        break;
    default: break;
    }
}

int le_feed(LineEdit *e, unsigned char c) {
    if (e->submit || e->eof || e->cancel) return 1;

    // Inside a paste, look for the end marker ESC[201~. Anything else is data.
    if (e->state == 4) {
        static const char end[] = "[201~";
        size_t want = sizeof end - 1;
        if (e->seqn < want && c == (unsigned char)end[e->seqn]) {
            e->seq[e->seqn++] = (char)c;
            if (e->seqn == want) {
                e->state = 0;
                e->seqn = 0;
                e->paste = 0;
            }
            return 0;
        }
        // Not the marker: emit the ESC we held back plus the collected bytes.
        le_insert_mem(e, "\x1b", 1);
        le_insert_mem(e, e->seq, e->seqn);
        e->state = 0;
        e->seqn = 0;
        if (c == 0x1b) { e->state = 4; return 0; }
        le_paste_byte(e, c);
        return 0;
    }

    if (e->paste) {
        if (c == 0x1b) { e->state = 4; e->seqn = 0; return 0; }
        le_paste_byte(e, c);
        return 0;
    }

    if (e->state == 1) {                 // after ESC
        if (c == '[') { e->state = 2; e->seqn = 0; e->seq[0] = 0; return 0; }
        if (c == 'O') { e->state = 3; e->seqn = 0; e->seq[0] = 0; return 0; }
        if (c == '\r' || c == '\n') {    // Alt+Enter: line break
            e->state = 0;
            le_insert_mem(e, "\n", 1);
            return 0;
        }
        e->state = 0;                    // Alt-key: drop ESC, handle the key
    } else if (e->state == 2 || e->state == 3) {
        if (c >= 0x40 && c <= 0x7e) {
            e->state = 0;
            handle_csi(e, c);
            return 0;
        }
        if (e->seqn + 1 < sizeof e->seq) {
            e->seq[e->seqn++] = (char)c;
            e->seq[e->seqn] = 0;
        }
        return 0;
    }

    switch (c) {
    case 0x1b: e->state = 1; return 0;
    case 0x0d:                            // Enter submits
        while (e->len && (e->buf[e->len - 1] == '\n' || e->buf[e->len - 1] == '\r'))
            e->len--;
        if (e->buf) e->buf[e->len] = 0;
        e->submit = 1;
        return 1;
    case 0x0a:                            // Ctrl+J / Ctrl+Enter: line break
        le_insert_mem(e, "\n", 1);
        return 0;
    case 0x04:                            // Ctrl-D: EOF on empty, else delete
        if (!e->len) { e->eof = 1; return 1; }
        if (e->pos < e->len)
            le_delete_range(e, e->pos, next_cp(e->buf, e->len, e->pos));
        return 0;
    case 0x03: e->cancel = 1; return 1;
    case 0x7f:
    case 0x08: {
        if (e->pos) {
            size_t a = prev_cp(e->buf, e->pos);
            le_delete_range(e, a, e->pos);
        }
        return 0;
    }
    case 0x01: e->pos = 0; return 0;                       // Ctrl-A
    case 0x05: e->pos = e->len; return 0;                  // Ctrl-E
    case 0x02: e->pos = prev_cp(e->buf, e->pos); return 0; // Ctrl-B
    case 0x06: e->pos = next_cp(e->buf, e->len, e->pos); return 0; // Ctrl-F
    case 0x0b:                                             // Ctrl-K
        if (e->pos < e->len) { e->len = e->pos; e->buf[e->len] = 0; }
        return 0;
    case 0x15:                                             // Ctrl-U
        if (e->pos) { le_delete_range(e, 0, e->pos); e->pos = 0; }
        return 0;
    case 0x17: {                                           // Ctrl-W
        size_t p = e->pos;
        while (p && (e->buf[p - 1] == ' ' || e->buf[p - 1] == '\t' || e->buf[p - 1] == '\n')) p--;
        while (p && !(e->buf[p - 1] == ' ' || e->buf[p - 1] == '\t' || e->buf[p - 1] == '\n')) p--;
        le_delete_range(e, p, e->pos);
        e->pos = p;
        return 0;
    }
    case 0x0c: e->clear = 1; return 0;                     // Ctrl-L
    case 0x10: hist_prev(e); return 0;                     // Ctrl-P
    case 0x0e: hist_next(e); return 0;                     // Ctrl-N
    case '\t': {
        char sp[4] = { ' ', ' ', ' ', ' ' };
        le_insert_mem(e, sp, sizeof sp);
        return 0;
    }
    default:
        if (c >= 0x20) le_insert_mem(e, (const char *)&c, 1);
        return 0;
    }
}

char *le_take_line(LineEdit *e) {
    char *line = NULL;
    if (e->submit) {
        line = e->buf;
        e->buf = NULL;
        e->len = e->cap = e->pos = 0;
        if (line && line[0]) le_add_history(e, line);
    }
    le_reset(e);
    return line;
}

char *le_display(const LineEdit *e) {
    size_t n = e->len;
    char *out = malloc(n * 3 + 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        if (e->buf[i] == '\n') {
            out[o++] = (char)0xE2;
            out[o++] = (char)0x86;
            out[o++] = (char)0xB5;
        } else {
            out[o++] = e->buf[i];
        }
    }
    out[o] = 0;
    return out;
}

size_t le_visual_cols(const char *s, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char b = (unsigned char)s[i];
        if (b == '\n') c++;
        else if ((b & 0xC0) != 0x80) c++;
    }
    return c;
}
