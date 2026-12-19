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

static size_t utf8_count_n(const char *s, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; i++)
        if (((unsigned char)s[i] & 0xc0) != 0x80) c++;
    return c;
}

// Lowercase letter at s[i] (a dot was an abbreviation, not a sentence end).
// Same UTF-8 ranges as lower_at(), but bounded by `len`.
static int lower_at_n(const char *s, size_t len, size_t i) {
    if (i >= len) return 0;
    unsigned char c = (unsigned char)s[i];
    if (c >= 'a' && c <= 'z') return 1;
    if (i + 1 >= len) return 0;
    unsigned char d = (unsigned char)s[i + 1];
    if (c == 0xd0) return (d >= 0xb0 && d <= 0xbf) || d == 0x91;
    if (c == 0xd1) return (d >= 0x80 && d <= 0x8f) || d == 0x91;
    return 0;
}

size_t speech_stream_cut(const char *buf, size_t len, int finish) {
    if (!buf || len == 0) return 0;
    if (finish) return len;
    const size_t MIN_CHARS = 16;
    size_t pos = 0;
    int in_fence = 0;
    while (pos < len) {
        size_t line_end = pos;
        while (line_end < len && buf[line_end] != '\n') line_end++;
        int has_nl = line_end < len;
        size_t t = pos;
        while (t < line_end && (buf[t] == ' ' || buf[t] == '\t')) t++;
        size_t ticks = 0;
        while (t + ticks < line_end && buf[t + ticks] == '`') ticks++;
        int fence_line = 0;
        if (ticks >= 3) {
            // A fence marker split across chunks must not be misread as an
            // inline run of backticks: wait until the line is complete.
            if (!has_nl) return 0;
            fence_line = 1;
            in_fence = !in_fence;
        }
        if (!in_fence && !fence_line) {
            for (size_t i = pos; i < line_end; ) {
                unsigned char c = (unsigned char)buf[i];
                size_t plen = 1;
                int punct = 0;
                if (c == '.' || c == '!' || c == '?') punct = 1;
                else if (c == 0xe2 && i + 2 < line_end &&
                         (unsigned char)buf[i + 1] == 0x80 &&
                         (unsigned char)buf[i + 2] == 0xa6) {   // …
                    punct = 1;
                    plen = 3;
                }
                if (punct) {
                    size_t j = i + plen;
                    while (j < line_end && closing_char((unsigned char)buf[j])) j++;
                    size_t k = j;
                    while (k < line_end && (buf[k] == ' ' || buf[k] == '\t')) k++;
                    int brk = 1;
                    if (c == '.') {
                        int prev_digit = i > 0 && buf[i - 1] >= '0' && buf[i - 1] <= '9';
                        int next_digit = k < line_end && buf[k] >= '0' && buf[k] <= '9';
                        if (prev_digit && next_digit) brk = 0;       // 3.14
                        else if (j < line_end && is_alpha((unsigned char)buf[j]))
                            brk = 0;                                  // e.g.
                        else if (k < line_end && lower_at_n(buf, len, k))
                            brk = 0;                                  // abbreviation
                        else if (k >= line_end && !has_nl) {
                            // The next chunk decides what follows the dot.
                            return 0;
                        }
                    }
                    if (brk && utf8_count_n(buf, j) >= MIN_CHARS) return j;
                    i = j > i ? j : i + plen;
                    continue;
                }
                if (c == ' ' && i - pos >= 360 &&
                    utf8_count_n(buf, i + 1) >= MIN_CHARS)
                    return i + 1;                                  // run-on line
                if (i - pos >= 400 &&
                    (i + 1 >= len ||
                     ((unsigned char)buf[i + 1] & 0xc0) != 0x80) &&
                    utf8_count_n(buf, i + 1) >= MIN_CHARS)
                    return i + 1;
                i += plen;
            }
        }
        if (has_nl) {
            size_t next = line_end + 1;
            if (!in_fence && !fence_line &&
                utf8_count_n(buf, line_end) >= MIN_CHARS)
                return next;
            if (!in_fence && fence_line &&
                utf8_count_n(buf, next) >= MIN_CHARS)
                return next;
            pos = next;
        } else {
            pos = len;
        }
    }
    return 0;
}

// ---- hands-free voice ------------------------------------------------------

// ASCII and Russian lowercase. U+0410..U+041F (D0 90..9F) map to
// D0 B0..BF; U+0420..U+042F (D0 A0..AF) cross the UTF-8 boundary and map to
// D1 80..8F; Ё (D0 81) maps to ё (D1 91). Other bytes pass through unchanged.
static void fold_utf8(const char *s, Buf *out) {
    for (const unsigned char *p = (const unsigned char *)s; *p; ) {
        if (*p >= 'A' && *p <= 'Z') {
            buf_ch(out, (char)(*p - 'A' + 'a'));
            p++;
        } else if (p[0] == 0xd0 && p[1] == 0x81) {           // Ё
            buf_add(out, "\xd1\x91", 2);
            p += 2;
        } else if (p[0] == 0xd0 && p[1] >= 0x90 && p[1] <= 0x9f) {
            char pair[2] = { (char)0xd0, (char)(p[1] + 0x20) };
            buf_add(out, pair, 2);
            p += 2;
        } else if (p[0] == 0xd0 && p[1] >= 0xa0 && p[1] <= 0xaf) {
            char pair[2] = { (char)0xd1, (char)(p[1] - 0x20) };
            buf_add(out, pair, 2);
            p += 2;
        } else {
            buf_ch(out, (char)*p);
            p++;
        }
    }
}

// Skip punctuation and whitespace that may precede a spoken word: ASCII
// punctuation plus the common UTF-8 quotes, dashes and ellipses. Cyrillic
// letters (D0/D1 pairs) are never skipped.
static const char *skip_voice_space(const char *s) {
    while (*s) {
        unsigned char c = (unsigned char)*s;
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' ||
            c == ',' || c == '.' || c == '!' || c == '?' || c == ';' ||
            c == ':' || c == '-' || c == '"' || c == '\'' ||
            c == '(' || c == ')' || c == '[' || c == ']') {
            s++;
        } else if (c == 0xc2 && ((unsigned char)s[1] == 0xab ||
                                 (unsigned char)s[1] == 0xbb ||
                                 (unsigned char)s[1] == 0xa0)) {
            s += 2;
        } else if (c == 0xe2 && (unsigned char)s[1] == 0x80 &&
                   (unsigned char)s[2] >= 0x80 && (unsigned char)s[2] <= 0xbf) {
            s += 3;
        } else {
            break;
        }
    }
    return s;
}

// True when the byte at `p` is not the continuation of a word. ASCII
// alphanumerics and Cyrillic letters are word characters; spaces, punctuation,
// quotes and other high-byte symbols are boundaries.
static int wake_boundary(const unsigned char *p) {
    unsigned char c = p[0];
    if (!c) return 1;
    if (c < 0x80)
        return !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                 (c >= '0' && c <= '9') || c == '_');
    if ((c == 0xd0 || c == 0xd1) && p[1] >= 0x80 && p[1] <= 0xbf)
        return 0;
    return 1;
}

// True when folded `text` starts with folded `word` on a word boundary.
static int wake_prefix(const char *folded, const char *word) {
    size_t n = strlen(word);
    if (n == 0 || strncmp(folded, word, n)) return 0;
    return wake_boundary((const unsigned char *)folded + n);
}

char *speech_wake_strip(const char *text, const char *wake) {
    const char *s = skip_voice_space(text ? text : "");
    if (!*s) return NULL;
    Buf folded = {0};
    fold_utf8(s, &folded);
    if (!folded.p) return NULL;
    const char *rest = s;
    size_t cut = 0;

    if (wake && *wake) {
        Buf wf = {0};
        fold_utf8(skip_voice_space(wake), &wf);
        int hit = wf.p && wake_prefix(folded.p, wf.p);
        if (hit) cut = strlen(wf.p);
        free(wf.p);
        if (!hit) { free(folded.p); return NULL; }
    } else {
        static const char *const builtins[] = {
            "кеплер", "kepler", "джарвис", "jarvis"
        };
        for (size_t i = 0; i < sizeof builtins / sizeof builtins[0]; i++) {
            if (wake_prefix(folded.p, builtins[i])) {
                cut = strlen(builtins[i]);
                break;
            }
        }
    }
    // Advance `rest` by the same byte count in the original string. Folding
    // preserves byte length for ASCII and the two-byte Cyrillic pairs above.
    if (cut) rest += cut;
    rest = skip_voice_space(rest);
    free(folded.p);
    if (!*rest) return NULL;
    return strdup(rest);
}

static int voice_eq(const char *folded, const char *phrase) {
    size_t n = strlen(phrase);
    return !strncmp(folded, phrase, n) && folded[n] == 0;
}

int speech_voice_command(const char *text) {
    const char *s = skip_voice_space(text ? text : "");
    size_t n = strlen(s);
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r' ||
                 s[n - 1] == '\n' || s[n - 1] == '.' || s[n - 1] == '!' ||
                 s[n - 1] == '?'))
        n--;
    char *trimmed = malloc(n + 1);
    if (!trimmed) return 0;
    memcpy(trimmed, s, n);
    trimmed[n] = 0;
    Buf f = {0};
    fold_utf8(trimmed, &f);
    free(trimmed);
    if (!f.p) return 0;
    int cmd = 0;
    static const char *const stop[] = {
        "стоп", "stop", "хватит", "выключись", "замолчи", "тихо",
        "стоп слушать", "stop listening", "спать", "sleep"
    };
    static const char *const quit[] = {
        "выход", "выйти", "заверши работу", "закончить", "quit", "exit",
        "close", "goodbye"
    };
    static const char *const again[] = {
        "повтори", "повтори еще раз", "повтори ещё раз", "еще раз",
        "ещё раз", "скажи еще раз", "скажи ещё раз", "repeat", "say again",
        "again"
    };
    for (size_t i = 0; i < sizeof stop / sizeof stop[0]; i++)
        if (voice_eq(f.p, stop[i])) { cmd = 1; break; }
    if (!cmd)
        for (size_t i = 0; i < sizeof quit / sizeof quit[0]; i++)
            if (voice_eq(f.p, quit[i])) { cmd = 2; break; }
    if (!cmd)
        for (size_t i = 0; i < sizeof again / sizeof again[0]; i++)
            if (voice_eq(f.p, again[i])) { cmd = 3; break; }
    free(f.p);
    return cmd;
}

int speech_approval(const char *text) {
    const char *s = skip_voice_space(text ? text : "");
    size_t n = strlen(s);
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\r' ||
                 s[n - 1] == '\n' || s[n - 1] == '.' || s[n - 1] == '!' ||
                 s[n - 1] == '?' || s[n - 1] == ',' || s[n - 1] == ';'))
        n--;
    if (!n) return -1;
    char *trimmed = malloc(n + 1);
    if (!trimmed) return -1;
    memcpy(trimmed, s, n);
    trimmed[n] = 0;
    Buf f = {0};
    fold_utf8(trimmed, &f);
    free(trimmed);
    if (!f.p || !f.n) { free(f.p); return -1; }
    static const struct { const char *phrase; int action; } tbl[] = {
        { "всегда разрешай", 2 }, { "разреши всегда", 2 }, { "всегда", 2 },
        { "always allow", 2 }, { "allow always", 2 }, { "always", 2 },
        { "да разрешаю", 1 }, { "да", 1 }, { "yes", 1 },
        { "разрешаю", 1 }, { "разреши", 1 }, { "можно", 1 },
        { "конечно", 1 }, { "подтверждаю", 1 }, { "хорошо", 1 },
        { "давай", 1 }, { "окей", 1 }, { "ок", 1 }, { "okay", 1 }, { "ok", 1 },
        { "нет", 0 }, { "no", 0 }, { "не", 0 }, { "нельзя", 0 },
        { "отмена", 0 }, { "отмени", 0 }, { "запрещаю", 0 },
        { "deny", 0 }, { "cancel", 0 }, { "never", 0 },
    };
    int verdict = -1;
    for (size_t i = 0; i < sizeof tbl / sizeof tbl[0]; i++) {
        size_t l = strlen(tbl[i].phrase);
        if (f.n >= l && !memcmp(f.p, tbl[i].phrase, l) &&
            wake_boundary((const unsigned char *)f.p + l)) {
            verdict = tbl[i].action;
            break;
        }
    }
    free(f.p);
    return verdict;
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
