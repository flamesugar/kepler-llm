// speech_text.c — markdown flattening and sentence splitting for the voice.
//
// Pure text: no model and no audio. The chat frontend and the HTTP server
// share it so "/v1/audio/speech" and "speak" cut sentences the same way.
#include "speech_text.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- small string buffer ---------------------------------------------------

typedef struct { char *p; size_t n, cap; } Buf;

static int buf_grow(Buf *b, size_t add) {
    if (b->n + add + 1 <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->n + add + 1) cap *= 2;
    char *np = realloc(b->p, cap);
    if (!np) return -1;
    b->p = np;
    b->cap = cap;
    return 0;
}

static int buf_add(Buf *b, const char *s, size_t n) {
    if (buf_grow(b, n)) return -1;
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
    return 0;
}

static int buf_str(Buf *b, const char *s) { return buf_add(b, s, strlen(s)); }

static int buf_ch(Buf *b, char c) { return buf_add(b, &c, 1); }

static int is_alpha(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}

// ---- markdown flattening ---------------------------------------------------

static const char *trim_left(const char *s) {
    while (*s == ' ' || *s == '\t') s++;
    return s;
}

static int blank_line(const char *s) {
    s = trim_left(s);
    return *s == 0 || *s == '\r';
}

static int table_line(const char *s) { return *trim_left(s) == '|'; }

// A rule under the header: |---|:---:|---|
static int table_rule(const char *s) {
    s = trim_left(s);
    if (*s != '|') return 0;
    for (; *s; s++)
        if (*s != '|' && *s != '-' && *s != ':' && *s != ' ' &&
            *s != '\t' && *s != '\r' && *s != '\n')
            return 0;
    return 1;
}

// Drop heading, quote and list markers from the start of a line.
static const char *line_body(const char *s) {
    s = trim_left(s);
    if (*s == '#') {
        while (*s == '#') s++;
        while (*s == ' ') s++;
        return s;
    }
    if (*s == '>') {
        s++;
        while (*s == ' ') s++;
        return s;
    }
    if ((s[0] == '-' || s[0] == '*' || s[0] == '+') && s[1] == ' ')
        return s + 2;
    const char *p = s;
    while (*p >= '0' && *p <= '9') p++;
    if (p > s && *p == '.' && p[1] == ' ') return p + 2;
    return s;
}

// Length of a bare URL at `s`, or 0.
static int url_len(const char *s) {
    if (strncmp(s, "http://", 7) && strncmp(s, "https://", 8)) return 0;
    const char *p = s;
    while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' &&
           *p != ')' && *p != '"' && *p != '\'')
        p++;
    return (int)(p - s);
}

// Length of a filesystem path worth replacing with "файл"/"file".
static int path_len(const char *s) {
    if (!(*s == '/' || (s[0] == '~' && s[1] == '/'))) return 0;
    const char *p = s;
    int slashes = 0;
    while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' &&
           *p != ')' && *p != ',' && *p != ';' && *p != '"') {
        if (*p == '/') slashes++;
        p++;
    }
    return slashes >= 2 && p - s >= 4 ? (int)(p - s) : 0;
}

// Strip inline markup from one line, keeping the words.
static int strip_inline(const char *s, int ru, Buf *o) {
    while (*s) {
        if (s[0] == '!' && s[1] == '[') {
            const char *close = strchr(s + 2, ']');
            const char *paren = close && close[1] == '(' ? strchr(close, ')') : NULL;
            if (close && paren) {
                if (buf_str(o, ru ? " изображение " : " image ")) return -1;
                s = paren + 1;
                continue;
            }
        }
        if (s[0] == '[') {
            const char *close = strchr(s + 1, ']');
            if (close && close[1] == '(') {
                const char *paren = strchr(close + 2, ')');
                if (paren) {
                    if (buf_add(o, s + 1, (size_t)(close - s - 1))) return -1;
                    s = paren + 1;
                    continue;
                }
            }
        }
        int u = url_len(s);
        if (u) {
            if (buf_str(o, ru ? " ссылка " : " link ")) return -1;
            s += u;
            continue;
        }
        int path = path_len(s);
        if (path) {
            if (buf_str(o, ru ? " файл " : " file ")) return -1;
            s += path;
            continue;
        }
        if (s[0] == '<' && (is_alpha((unsigned char)s[1]) || s[1] == '/')) {
            const char *gt = strchr(s, '>');
            if (gt && gt - s <= 64) {
                s = gt + 1;
                continue;
            }
        }
        char c = *s++;
        if (c == '*' || c == '`' || c == '_' || c == '~') continue;
        if (buf_ch(o, c)) return -1;
    }
    return 0;
}

static char **split_lines(const char *md, int *out_n) {
    int n = 0, cap = 0;
    char **v = NULL;
    const char *p = md ? md : "";
    while (*p || p == md) {
        const char *e = strchr(p, '\n');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        if (len && p[len - 1] == '\r') len--;
        char *line = malloc(len + 1);
        if (!line) goto fail;
        memcpy(line, p, len);
        line[len] = 0;
        if (n + 2 > cap) {
            cap = cap ? cap * 2 : 32;
            char **nv = realloc(v, (size_t)cap * sizeof *v);
            if (!nv) { free(line); goto fail; }
            v = nv;
        }
        v[n++] = line;
        if (!e) break;
        p = e + 1;
    }
    if (!v) {
        v = malloc(sizeof *v);
        if (!v) return NULL;
    }
    v[n] = NULL;
    *out_n = n;
    return v;
fail:
    for (int i = 0; i < n; i++) free(v[i]);
    free(v);
    return NULL;
}

static void free_lines(char **v, int n) {
    for (int i = 0; i < n; i++) free(v[i]);
    free(v);
}

// Markdown -> plain speakable text. Never fails for empty input.
char *speech_prepare(const char *md, const char *lang) {
    int ru = lang && !strcmp(lang, "ru");
    int nline = 0;
    char **lines = split_lines(md, &nline);
    if (!lines) return NULL;
    Buf out = {0};
    int in_code = 0;

    for (int i = 0; i < nline; i++) {
        const char *t = trim_left(lines[i]);
        if (!strncmp(t, "```", 3)) {
            if (!in_code && buf_str(&out, ru ? " Пример кода. " : " Code example. "))
                goto oom;
            in_code = !in_code;
            continue;
        }
        if (in_code) continue;
        if (table_line(lines[i])) {
            int j = i;
            while (j < nline && table_line(lines[j])) j++;
            int rows = j - i - 1;              // the header is not read
            if (i + 1 < j && table_rule(lines[i + 1])) rows--;
            if (rows < 0) rows = 0;
            char msg[96];
            if (ru) snprintf(msg, sizeof msg, " Таблица, %d строк. ", rows);
            else snprintf(msg, sizeof msg, " Table, %d rows. ", rows);
            if (buf_str(&out, msg)) goto oom;
            i = j - 1;
            continue;
        }
        if (blank_line(lines[i])) {
            if (out.n && out.p[out.n - 1] != '\n' && buf_ch(&out, '\n')) {
                free(out.p);
                goto oom;
            }
            continue;
        }
        Buf line = {0};
        if (strip_inline(line_body(lines[i]), ru, &line)) {
            free(line.p);
            goto oom;
        }
        while (line.n && (line.p[line.n - 1] == ' ' || line.p[line.n - 1] == '\t'))
            line.n--;
        if (line.p) line.p[line.n] = 0;
        if (line.n) {
            if (out.n && out.p[out.n - 1] != '\n' && buf_ch(&out, ' ')) {
                free(line.p);
                goto oom;
            }
            if (buf_add(&out, line.p, line.n) || buf_ch(&out, '\n')) {
                free(line.p);
                goto oom;
            }
        }
        free(line.p);
    }
    free_lines(lines, nline);
    if (!out.p) {
        out.p = calloc(1, 1);
        if (out.p) return out.p;
        return NULL;
    }
    return out.p;
oom:
    free_lines(lines, nline);
    free(out.p);
    return NULL;
}

// ---- sentence splitting ----------------------------------------------------

typedef struct { char **v; int n, cap; } Sent;

static int sent_push(Sent *s, const char *p, size_t len) {
    while (len && (p[0] == ' ' || p[0] == '\t' || p[0] == '\n' || p[0] == '\r')) {
        p++;
        len--;
    }
    while (len && (p[len - 1] == ' ' || p[len - 1] == '\t' ||
                   p[len - 1] == '\n' || p[len - 1] == '\r'))
        len--;
    int words = 0;
    for (size_t i = 0; i < len; i++)
        if (is_alpha((unsigned char)p[i])) words++;
    if (len < 2 || !words) return 0;      // "---", "1." and the like
    if (s->n + 2 > s->cap) {
        int cap = s->cap ? s->cap * 2 : 16;
        char **nv = realloc(s->v, (size_t)cap * sizeof *nv);
        if (!nv) return -1;
        s->v = nv;
        s->cap = cap;
    }
    char *one = malloc(len + 1);
    if (!one) return -1;
    memcpy(one, p, len);
    one[len] = 0;
    s->v[s->n++] = one;
    return 0;
}

// Lowercase test for the start of the next word: an ASCII letter or a
// Cyrillic one. A lowercase continue means the dot was an abbreviation, not
// the end of a sentence.
static int lower_at(const char *s, size_t len, size_t i) {
    unsigned char c = (unsigned char)s[i];
    if (c >= 'a' && c <= 'z') return 1;
    if (i + 1 >= len) return 0;
    unsigned char d = (unsigned char)s[i + 1];
    if (c == 0xd0) return (d >= 0xb0 && d <= 0xbf) || d == 0x91;  // а-п, ё
    if (c == 0xd1) return (d >= 0x80 && d <= 0x8f) || d == 0x91;  // р-я, ё
    return 0;
}

// Is this byte an opening/trailing quote or bracket that belongs to the
// sentence just ended?
static int closing_char(unsigned char c) {
    return c == '"' || c == '\'' || c == ')' || c == ']' || c == 0xbb /* » */ ||
           c == 0x94 || c == 0x9d;  // UTF-8 tails of “ ”
}

// Split text that is already plain (the HTTP API speaks its input as given,
// without the markdown pass) and return NULL-terminated sentences.
char **speech_split(const char *clean, int *out_n) {
    if (out_n) *out_n = 0;
    if (!clean) return NULL;
    Sent s = {0};
    size_t len = strlen(clean), seg = 0, i = 0, soft = 0;
    while (i < len) {
        unsigned char c = (unsigned char)clean[i];
        size_t plen = 1;
        int punct = c == '.' || c == '!' || c == '?' || c == '\n';
        if (c == 0xe2 && i + 2 < len && (unsigned char)clean[i + 1] == 0x80 &&
            (unsigned char)clean[i + 2] == 0xa6) {   // …
            punct = 1;
            plen = 3;
        }
        // Safety net for graphs without a streaming decoder suffix: one
        // whole-graph run scales its device buffers with duration. The
        // streaming VITS path keeps a long utterance flat (10 s of speech
        // peaked at ~478 MiB), so normal sentences are no longer cut at
        // ~36 characters; only a run-on without punctuation is bounded here.
        // Commas and dashes make the cut natural.
        if (c == ',' || c == ';' || c == ':') soft = i + 1;
        if (c == 0xe2 && i + 2 < len && (unsigned char)clean[i + 1] == 0x80 &&
            (unsigned char)clean[i + 2] == 0x94) soft = i + 3;   // —
        if (punct) {
            size_t j = i + plen;
            while (j < len && closing_char((unsigned char)clean[j])) j++;
            size_t k = j;
            while (k < len && (clean[k] == ' ' || clean[k] == '\t')) k++;
            int brk = 1;
            if (c == '.') {
                if (i > 0 && clean[i - 1] >= '0' && clean[i - 1] <= '9' &&
                    k < len && clean[k] >= '0' && clean[k] <= '9')
                    brk = 0;                  // 3.14
                else if (j < len && is_alpha((unsigned char)clean[j]))
                    brk = 0;                  // т.д., e.g.
                else if (k < len && lower_at(clean, len, k))
                    brk = 0;                  // an abbreviation, not an end
            }
            if (brk) {
                if (sent_push(&s, clean + seg, i + plen - seg)) goto oom;
                seg = j;
                i = j;
                continue;
            }
        }
        // ~220 bytes (about 110 Cyrillic characters, ~8 s of speech: the
        // old fallback limit for a full-graph run). A word may overshoot by
        // its own length. Prefer the last comma if it is not too far back;
        // otherwise cut at the space.
        if (c == ' ' && i - seg >= 220) {
            size_t cut = (soft > seg + 60 && soft <= i) ? soft : i;
            if (sent_push(&s, clean + seg, cut - seg)) goto oom;
            seg = cut;
            soft = 0;
        }
        // No spaces at all (a long URL): the same cap keeps the graph small.
        if (i - seg >= 220) {
            if (sent_push(&s, clean + seg, i - seg)) goto oom;
            seg = i;
            soft = 0;
        }
        i += plen;
    }
    if (seg < len && sent_push(&s, clean + seg, len - seg)) goto oom;
    if (!s.v) {
        s.v = malloc(sizeof *s.v);
        if (!s.v) return NULL;
    }
    s.v[s.n] = NULL;
    if (out_n) *out_n = s.n;
    return s.v;
oom:
    for (int i2 = 0; i2 < s.n; i2++) free(s.v[i2]);
    free(s.v);
    return NULL;
}

char **speech_sentences(const char *md, const char *lang, int *out_n) {
    char *clean = speech_prepare(md, lang);
    if (!clean) return NULL;
    char **v = speech_split(clean, out_n);
    free(clean);
    return v;
}

void speech_free(char **v, int n) {
    if (!v) return;
    for (int i = 0; i < n; i++) free(v[i]);
    free(v);
}

static size_t utf8_chars(const char *s) {
    size_t n = 0;
    for (; *s; s++)
        if (((unsigned char)*s & 0xc0) != 0x80) n++;
    return n;
}

// Join neighbours until every chunk is at least `min` characters. The voice
// (utrobinmv ru VITS) needs a few words of context: a lone "Да." comes out
// silent and "Понял." loses its first consonant. onnxruntime fed with the
// same ids behaves the same way, so this is the model, not our executor.
void speech_merge_short(char **v, int *pn, int min) {
    if (!v || !pn || min <= 0) return;
    int n = *pn;
    for (int i = 0; i + 1 < n; ) {
        if (utf8_chars(v[i]) >= (size_t)min) { i++; continue; }
        size_t al = strlen(v[i]), bl = strlen(v[i + 1]);
        char *j = malloc(al + bl + 2);
        if (!j) { i++; continue; }
        memcpy(j, v[i], al);
        j[al] = ' ';
        memcpy(j + al + 1, v[i + 1], bl + 1);
        free(v[i]);
        free(v[i + 1]);
        v[i] = j;
        memmove(&v[i + 1], &v[i + 2], (size_t)(n - i - 1) * sizeof *v);
        n--;
    }
    if (n > 1 && utf8_chars(v[n - 1]) < (size_t)min) {
        size_t al = strlen(v[n - 2]), bl = strlen(v[n - 1]);
        char *j = malloc(al + bl + 2);
        if (j) {
            memcpy(j, v[n - 2], al);
            j[al] = ' ';
            memcpy(j + al + 1, v[n - 1], bl + 1);
            free(v[n - 2]);
            free(v[n - 1]);
            v[n - 2] = j;
            v[n - 1] = NULL;
            n--;
        }
    }
    *pn = n;
}
