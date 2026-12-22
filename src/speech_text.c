// speech_text.c — markdown flattening and sentence splitting for the voice.
//
// Pure text: no model and no audio. The chat frontend and the HTTP server
// share it so "/v1/audio/speech" and "speak" cut sentences the same way.
#define _POSIX_C_SOURCE 200809L
#include "speech_text.h"

#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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


// ---- spoken abbreviations and units ----------------------------------------

// Decode one UTF-8 code point and optionally fold ASCII/Cyrillic case.
static int next_cp(const char **ps, int fold, unsigned *out) {
    const unsigned char *p = (const unsigned char *)*ps;
    unsigned cp;
    if (p[0] < 0x80) {
        cp = p[0];
        if (fold && cp >= 'A' && cp <= 'Z') cp += 32;
        *ps += 1;
    } else if ((p[0] & 0xE0) == 0xC0 && p[1]) {
        cp = ((unsigned)(p[0] & 0x1F) << 6) | (unsigned)(p[1] & 0x3F);
        *ps += 2;
    } else if ((p[0] & 0xF0) == 0xE0 && p[1] && p[2]) {
        cp = ((unsigned)(p[0] & 0x0F) << 12) |
             ((unsigned)(p[1] & 0x3F) << 6) | (unsigned)(p[2] & 0x3F);
        *ps += 3;
    } else {
        cp = p[0];
        *ps += 1;
    }
    if (fold) {
        if (cp >= 0x410 && cp <= 0x42F) cp += 0x20;   // А-Я -> а-я
        else if (cp == 0x401) cp = 0x451;             // Ё -> ё
    }
    *out = cp;
    return 1;
}

static int ci_match(const char *s, const char *lit) {
    for (;;) {
        if (!*lit) return 1;
        unsigned a, b;
        next_cp(&s, 1, &a);
        if (!a) return 0;
        next_cp(&lit, 1, &b);
        if (a != b) return 0;
    }
}

static int alpha_byte(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}

static int token_end(const char *s) {
    return !*s || !alpha_byte((unsigned char)*s);
}

typedef struct { const char *from, *ru, *en; } SpokenAbbrev;

// Dotted abbreviations and words that TTS engines otherwise spell out.
// Longest entries first.
static const SpokenAbbrev k_abbrev[] = {
    { "т.д.", "так далее", "etc." },
    { "т.п.", "тому подобное", "and so on" },
    { "т.е.", "то есть", "that is" },
    { "т.к.", "потому что", "because" },
    { "т.н.", "так называемый", "so-called" },
    { "т.с.", "так сказать", "so to speak" },
    { "т.о.", "таким образом", "thus" },
    { "и др.", "и другие", "and others" },
    { "др.", "другие", "others" },
    { "пр.", "прочее", "etc." },
    { "см.", "смотрите", "see" },
    { "ср.", "сравните", "compare" },
    { "напр.", "например", "for example" },
    { "ок.", "около", "about" },
    { "тыс.", "тысяч", "thousand" },
    { "млн.", "миллионов", "million" },
    { "млрд.", "миллиардов", "billion" },
    { "чел.", "человек", "people" },
    { "шт.", "штук", "pieces" },
    { "руб.", "рублей", "rubles" },
    { "коп.", "копеек", "kopecks" },
    { "долл.", "долларов", "dollars" },
    { "стр.", "страница", "page" },
    { "рис.", "рисунок", "figure" },
    { "им.", "имени", "named" },
    { "ул.", "улица", "street" },
    { "проф.", "профессор", "professor" },
    { "акад.", "академик", "academician" },
    { "т.д", "так далее", "etc." },
    { "т.п", "тому подобное", "and so on" },
    { "т.е", "то есть", "that is" },
    { "т.к", "потому что", "because" },
    { "т.с", "так сказать", "so to speak" },
    { "e.g.", "например", "for example" },
    { "i.e.", "то есть", "that is" },
    { "etc.", "и так далее", "et cetera" },
    { "vs.", "против", "versus" },
    { "approx.", "примерно", "approximately" },
};

// Units and currency marks that follow a number; expanded while keeping the
// number intact ("20 гр." -> "20 граммов", "555 р." -> "555 рублей").
typedef struct { const char *from; const char *ru; const char *en; } SpokenUnit;

static const SpokenUnit k_unit[] = {
    { "км/ч", "километров в час", "kilometres per hour" },
    { "м/с", "метров в секунду", "metres per second" },
    { "руб.", "рублей", "rubles" },
    { "коп.", "копеек", "kopecks" },
    { "гр.", "граммов", "grams" },
    { "кг.", "килограммов", "kilograms" },
    { "мг.", "миллиграммов", "milligrams" },
    { "мл.", "миллилитров", "millilitres" },
    { "мин.", "минут", "minutes" },
    { "сек.", "секунд", "seconds" },
    { "тыс.", "тысяч", "thousand" },
    { "млн.", "миллионов", "million" },
    { "млрд.", "миллиардов", "billion" },
    { "чел.", "человек", "people" },
    { "шт.", "штук", "pieces" },
    { "руб", "рублей", "rubles" },
    { "р.", "рублей", "rubles" },
    { "р", "рублей", "rubles" },
    { "гр", "граммов", "grams" },
    { "кг", "килограммов", "kilograms" },
    { "мг", "миллиграммов", "milligrams" },
    { "мл", "миллилитров", "millilitres" },
    { "км", "километров", "kilometres" },
    { "см", "сантиметров", "centimetres" },
    { "мм", "миллиметров", "millimetres" },
    { "мин", "минут", "minutes" },
    { "сек", "секунд", "seconds" },
    { "шт", "штук", "pieces" },
    { "тыс", "тысяч", "thousand" },
    { "млн", "миллионов", "million" },
    { "млрд", "миллиардов", "billion" },
    { "гб", "гигабайт", "gigabytes" },
    { "мб", "мегабайт", "megabytes" },
    { "gb", "гигабайт", "gigabytes" },
    { "mb", "мегабайт", "megabytes" },
    { "tb", "терабайт", "terabytes" },
    { "л", "литров", "litres" },
    { "ч", "часов", "hours" },
    { "м", "метров", "metres" },
    { "₽", "рублей", "rubles" },
    { "%", "процентов", "percent" },
    { "°", "градусов", "degrees" },
};

static const SpokenUnit *find_unit(const char *s) {
    for (size_t i = 0; i < sizeof k_unit / sizeof k_unit[0]; i++) {
        const SpokenUnit *u = &k_unit[i];
        if (ci_match(s, u->from) && token_end(s + strlen(u->from)))
            return u;
    }
    return NULL;
}

static const char *scan_number(const char *s) {
    while (*s >= '0' && *s <= '9') s++;
    if ((*s == '.' || *s == ',') && s[1] >= '0' && s[1] <= '9') {
        s++;
        while (*s >= '0' && *s <= '9') s++;
    }
    return s;
}

static int buf_word(Buf *o, const char *word, int space) {
    if (space && o->n && o->p[o->n - 1] != ' ' && o->p[o->n - 1] != '\n')
        if (buf_ch(o, ' ')) return -1;
    return buf_str(o, word);
}

static int expand_speech(const char *in, int ru, Buf *o) {
    const char *s = in;
    while (*s) {
        if (*s == '$' && s[1] >= '0' && s[1] <= '9') {
            const char *n = scan_number(s + 1);
            if (buf_add(o, s + 1, (size_t)(n - s - 1)) ||
                buf_str(o, ru ? " долларов" : " dollars")) return -1;
            s = n;
            continue;
        }
        if (*s >= '0' && *s <= '9') {
            const char *n = scan_number(s);
            const char *u = n;
            while (*u == ' ' || *u == '\t') u++;
            const SpokenUnit *unit = u > n ? find_unit(u) : NULL;
            if (unit) {
                if (buf_add(o, s, (size_t)(n - s)) || buf_ch(o, ' ') ||
                    buf_str(o, ru ? unit->ru : unit->en)) return -1;
                s = u + strlen(unit->from);
                continue;
            }
            if (buf_add(o, s, (size_t)(n - s))) return -1;
            s = n;
            continue;
        }
        if (s > in && s[-1] >= '0' && s[-1] <= '9') {
            const SpokenUnit *unit = find_unit(s);
            if (unit) {
                if (buf_ch(o, ' ') || buf_str(o, ru ? unit->ru : unit->en))
                    return -1;
                s += strlen(unit->from);
                continue;
            }
        }
        if (s == in || !alpha_byte((unsigned char)s[-1])) {
            int matched = 0;
            for (size_t i = 0; i < sizeof k_abbrev / sizeof k_abbrev[0]; i++) {
                const SpokenAbbrev *a = &k_abbrev[i];
                size_t n = strlen(a->from);
                if (ci_match(s, a->from) && token_end(s + n)) {
                    if (buf_str(o, ru ? a->ru : a->en)) return -1;
                    s += n;
                    matched = 1;
                    break;
                }
            }
            if (matched) continue;
        }
        if ((unsigned char)s[0] == 0xE2 && (unsigned char)s[1] == 0x82 &&
            (unsigned char)s[2] == 0xBD) {   // ₽
            if (buf_word(o, ru ? "рублей" : "rubles", 1)) return -1;
            s += 3;
            continue;
        }
        if ((unsigned char)s[0] == 0xE2 && (unsigned char)s[1] == 0x84 &&
            (unsigned char)s[2] == 0x96) {   // №
            if (buf_word(o, ru ? "номер" : "number", 1)) return -1;
            s += 3;
            continue;
        }
        if ((unsigned char)s[0] == 0xC2 && (unsigned char)s[1] == 0xB0) {  // °
            if (buf_word(o, ru ? "градусов" : "degrees", 1)) return -1;
            s += 2;
            continue;
        }
        if (*s == '%') {
            if (buf_word(o, ru ? "процентов" : "percent", 1)) return -1;
            s++;
            continue;
        }
        if (buf_ch(o, *s++)) return -1;
    }
    return 0;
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
    {
        Buf spoken = {0};
        if (expand_speech(out.p, ru, &spoken)) {
            free(out.p);
            free(spoken.p);
            return NULL;
        }
        free(out.p);
        if (!spoken.p) {
            spoken.p = calloc(1, 1);
            if (!spoken.p) return NULL;
        }
        return spoken.p;
    }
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

// Fold Russian letters to lowercase for wake matching, keeping their UTF-8
// bytes. U+0410..U+041F map to D0 B0..BF; U+0420..U+042F cross the UTF-8
// boundary and map to D1 80..8F; Ё maps to ё.
static void wake_fold_cyr(const unsigned char *p, size_t *adv, Buf *out) {
    if (p[0] == 0xd0 && p[1] == 0x81) {                     // Ё
        buf_add(out, "\xd1\x91", 2);
        *adv = 2;
    } else if (p[0] == 0xd0 && p[1] >= 0x90 && p[1] <= 0x9f) {
        char pair[2] = { (char)0xd0, (char)(p[1] + 0x20) };
        buf_add(out, pair, 2);
        *adv = 2;
    } else if (p[0] == 0xd0 && p[1] >= 0xa0 && p[1] <= 0xaf) {
        char pair[2] = { (char)0xd1, (char)(p[1] - 0x20) };
        buf_add(out, pair, 2);
        *adv = 2;
    } else if ((p[0] == 0xd0 && p[1] >= 0xb0 && p[1] <= 0xbf) ||
               (p[0] == 0xd1 && p[1] >= 0x80 && p[1] <= 0x9f)) { // lower
        buf_add(out, (const char *)p, 2);
        *adv = 2;
    } else {
        buf_ch(out, (char)p[0]);
        *adv = 1;
    }
}

// Case-fold a wake phrase and transliterate Latin speech-to-text output to
// Cyrillic so "Kepler" matches the configured "кеплер" and "Jarvis" matches
// "джарвис". Keeping canonical text in Cyrillic makes mixed-script ASR
// hypotheses comparable with one prefix test.
static void fold_wake_utf8(const char *s, Buf *out) {
    static const char *const lat[26] = {
        "а","б","к","д","е","ф","г","х","и","дж","к","л","м",
        "н","о","п","к","р","с","т","у","в","в","кс","и","з"
    };
    for (const unsigned char *p = (const unsigned char *)s; *p; ) {
        unsigned char c = p[0];
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
            char lo = (char)(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
            unsigned char n1 = p[1];
            char l1 = (char)(n1 >= 'A' && n1 <= 'Z' ? n1 - 'A' + 'a' : n1);
            unsigned char n2 = n1 ? p[2] : 0;
            char l2 = (char)(n2 >= 'A' && n2 <= 'Z' ? n2 - 'A' + 'a' : n2);
            if (lo == 'y' && l1) {
                const char *v = NULL;
                if (l1 == 'a') v = "я";
                else if (l1 == 'u') v = "ю";
                else if (l1 == 'o') v = "ё";
                else if (l1 == 'e') v = "е";
                if (v) { buf_str(out, v); p += 2; continue; }
            }
            if (lo == 's' && l1 == 'c' && l2 == 'h') {
                buf_str(out, "щ"); p += 3; continue;
            }
            if (lo == 's' && l1 == 'h' && l2 == 'c') {
                buf_str(out, "щ"); p += 3; continue;
            }
            if (lo == 's' && l1 == 'h') { buf_str(out, "ш"); p += 2; continue; }
            if (lo == 'c' && l1 == 'h') { buf_str(out, "ч"); p += 2; continue; }
            if (lo == 'z' && l1 == 'h') { buf_str(out, "ж"); p += 2; continue; }
            if (lo == 'k' && l1 == 'h') { buf_str(out, "х"); p += 2; continue; }
            if (lo == 't' && l1 == 's') { buf_str(out, "ц"); p += 2; continue; }
            buf_str(out, lat[lo - 'a']);
            p++;
            continue;
        }
        if (c >= 0x80 && (c == 0xd0 || c == 0xd1)) {
            size_t adv = 1;
            wake_fold_cyr(p, &adv, out);
            p += adv;
            continue;
        }
        buf_ch(out, (char)c);
        p++;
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

// Byte length of the leading word in folded text (punctuation/space ends it).
static size_t folded_token_len(const char *s) {
    size_t i = 0;
    while (s[i]) {
        unsigned char c = (unsigned char)s[i];
        if (wake_boundary((const unsigned char *)s + i)) break;
        i += c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 :
             (c >> 4) == 0xe ? 3 : (c >> 3) == 0x1e ? 4 : 1;
    }
    return i;
}

static int wake_cp_len(unsigned char c) {
    return c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 :
           (c >> 4) == 0xe ? 3 : (c >> 3) == 0x1e ? 4 : 1;
}

// UTF-8 codepoints of a short folded token.
static int wake_codepoints(const char *s, size_t n, int *out, int max) {
    int k = 0;
    for (size_t i = 0; i < n && k < max; ) {
        unsigned char c = (unsigned char)s[i];
        int l = wake_cp_len(c);
        if (i + (size_t)l > n) l = (int)(n - i);
        unsigned cp = l == 1 ? c :
                      l == 2 ? ((unsigned)(c & 0x1f) << 6) |
                               ((unsigned char)s[i + 1] & 0x3f) : 0;
        out[k++] = (int)cp;
        i += (size_t)l;
    }
    return k;
}

// Levenshtein distance <= 1 between short folded words. Speech recognition
// often substitutes one consonant ("Кеплер" -> "Теплер" or "Чеплер");
// accepting one edit keeps the wake word usable without matching a
// longer unrelated word. Words shorter than four letters require an exact
// match to avoid false wakes.
static int wake_close1(const char *a, size_t an, const char *b, size_t bn) {
    int ca[32], cb[32];
    int na = wake_codepoints(a, an, ca, 32);
    int nb = wake_codepoints(b, bn, cb, 32);
    if (na < 4 || nb < 4 || na == 0 || nb == 0) return 0;
    int d = na - nb;
    if (d < -1 || d > 1) return 0;
    int prev[33], cur[33];
    for (int j = 0; j <= nb; j++) prev[j] = j;
    for (int i = 1; i <= na; i++) {
        cur[0] = i;
        for (int j = 1; j <= nb; j++) {
            int cost = ca[i - 1] == cb[j - 1] ? 0 : 1;
            int v = prev[j - 1] + cost;
            if (prev[j] + 1 < v) v = prev[j] + 1;
            if (cur[j - 1] + 1 < v) v = cur[j - 1] + 1;
            cur[j] = v;
        }
        for (int j = 0; j <= nb; j++) prev[j] = cur[j];
    }
    return prev[nb] <= 1;
}

// True when folded `text` starts with folded `word` on a word boundary.
static int wake_prefix(const char *folded, const char *word, int fuzzy) {
    size_t n = strlen(word);
    if (n == 0) return 0;
    if (!strncmp(folded, word, n) && wake_boundary((const unsigned char *)folded + n))
        return 1;
    if (!fuzzy) return 0;
    size_t tl = folded_token_len(folded);
    return tl > 0 && wake_close1(folded, tl, word, n);
}

// Byte length in `s` of the prefix whose canonical wake form matches `canon`.
// Latin-to-Cyrillic mapping changes byte length ("Kepler" is 6 bytes but
// canonical "кеплер" is 12), so the cut cannot reuse the folded length.
static size_t wake_consume_len(const char *s, const char *canon, int fuzzy) {
    size_t target = strlen(canon);
    if (!s || !*s || !target) return 0;
    for (size_t i = 0; s[i]; ) {
        unsigned char c = (unsigned char)s[i];
        i += wake_cp_len(c);
        if (i > 128) return 0;               // a wake word is short
        if (s[i] && !wake_boundary((const unsigned char *)s + i)) continue;
        char sub[129];
        if (i >= sizeof sub) return 0;
        memcpy(sub, s, i);
        sub[i] = 0;
        Buf f = {0};
        fold_wake_utf8(sub, &f);
        if (!f.p || f.n < target - 4 || f.n > target + 4) { free(f.p); continue; }
        int exact = f.n == target && !memcmp(f.p, canon, target);
        if (exact || (fuzzy && wake_close1(f.p, f.n, canon, target))) {
            free(f.p);
            return i;
        }
        free(f.p);
    }
    return 0;
}

char *speech_wake_strip(const char *text, const char *wake) {
    const char *s = skip_voice_space(text ? text : "");
    if (!*s) return NULL;
    Buf folded = {0};
    fold_wake_utf8(s, &folded);
    if (!folded.p) return NULL;
    size_t cut = 0;

    if (wake && *wake) {
        Buf wf = {0};
        fold_wake_utf8(skip_voice_space(wake), &wf);
        int hit = wf.p && wake_prefix(folded.p, wf.p, 1);
        if (hit) cut = wake_consume_len(s, wf.p, 1);
        free(wf.p);
        if (!hit || !cut) { free(folded.p); return NULL; }
    } else {
        static const char *const builtins[] = {
            "кеплер", "kepler", "джарвис", "jarvis"
        };
        for (size_t i = 0; i < sizeof builtins / sizeof builtins[0]; i++) {
            Buf bf = {0};
            fold_wake_utf8(builtins[i], &bf);
            if (bf.p && bf.n && wake_prefix(folded.p, bf.p, 1)) {
                cut = wake_consume_len(s, bf.p, 1);
                free(bf.p);
                if (cut) break;
            } else {
                free(bf.p);
            }
        }
    }
    const char *rest = s + cut;
    rest = skip_voice_space(rest);
    free(folded.p);
    if (!*rest) return NULL;
    return strdup(rest);
}

int speech_wake_match(const char *text, const char *wake) {
    const char *s = skip_voice_space(text ? text : "");
    if (!*s) return 0;
    if (!wake || !*wake) return 1;
    Buf folded = {0}, wf = {0};
    fold_wake_utf8(s, &folded);
    fold_wake_utf8(skip_voice_space(wake), &wf);
    int hit = folded.p && wf.p && wake_prefix(folded.p, wf.p, 1);
    free(folded.p);
    free(wf.p);
    return hit;
}

static int voice_eq(const char *folded, const char *phrase) {
    size_t n = strlen(phrase);
    return !strncmp(folded, phrase, n) && folded[n] == 0;
}

// Rough semantic endpointing for hands-free streaming partials: true when
// the text starts with the wake word and the request after it already looks
// finished (sentence punctuation, two or more words not ending in a
// conjunction/preposition, or a known one-word voice command). The audio VAD
// still has to confirm the silence; this only lets a complete request finish
// after a short pause while a bare wake word or a half-spoken sentence keeps
// the full 4-second pause.
static int endpoint_word_char(unsigned char c) {
    if (c >= 0xd0 && c <= 0xd1) return 1;         // Cyrillic letter start
    if (c >= 0x80) return 0;                      // continuation or other punct
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
           (c >= 'A' && c <= 'Z') || c == '-' || c == '\'';
}

static int endpoint_continuation(const char *folded) {
    static const char *const words[] = {
        "и", "а", "но", "или", "либо", "что", "чтобы", "как", "когда",
        "где", "куда", "откуда", "почему", "зачем", "который", "которая",
        "которое", "которые", "если", "то", "так", "вот", "же", "ли",
        "не", "ни", "в", "во", "на", "за", "под", "над", "с", "со", "к",
        "ко", "у", "о", "об", "обо", "от", "ото", "до", "по", "при",
        "про", "для", "без", "через", "между", "перед", "после", "около",
        "также", "тоже", "ещё", "еще", "уже", "только", "очень", "самый",
        "самая", "самое", "самые", "этот", "эта", "это", "эти", "тот",
        "та", "те", "мой", "моя", "моё", "мое", "мои", "твой", "наш",
        "ваш", "его", "её", "ее", "их", "мне", "тебя", "меня", "нам",
        "вам", "них", "the", "a", "an", "and", "or", "but", "that", "to",
        "of", "in", "on", "at", "for", "with", "from", "by", "if", "when",
        "where", "because", "so", "is", "are", "was", "were"
    };
    for (size_t i = 0; i < sizeof words / sizeof words[0]; i++)
        if (!strcmp(folded, words[i])) return 1;
    return 0;
}

int speech_request_complete(const char *text, const char *wake) {
    const char *s = skip_voice_space(text ? text : "");
    if (!*s) return 0;
    char *rest = speech_wake_strip(s, wake);
    if (!rest) return 0;
    const char *p = skip_voice_space(rest);
    size_t n = strlen(p);
    while (n && (p[n - 1] == ' ' || p[n - 1] == '\t' ||
                 p[n - 1] == '\r' || p[n - 1] == '\n'))
        n--;
    int complete = 0;
    if (n) {
        // A trailing comma/dash/colon is an explicit continuation cue.
        int trailing_break = p[n - 1] == ',' || p[n - 1] == ';' ||
                             p[n - 1] == ':' || p[n - 1] == '-';
        if (!trailing_break && n >= 3 &&
            (unsigned char)p[n - 3] == 0xe2 &&
            (unsigned char)p[n - 2] == 0x80 &&
            ((unsigned char)p[n - 1] == 0x93 ||
             (unsigned char)p[n - 1] == 0x94))
            trailing_break = 1;
        if (!trailing_break) {
            size_t e = n;
            while (e > 0) {
                unsigned char c = (unsigned char)p[e - 1];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n' ||
                    c == '"' || c == '\'' || c == ')' || c == ']' ||
                    c == '}') { e--; continue; }
                if (e >= 2 && (unsigned char)p[e - 2] == 0xd0 &&
                    (unsigned char)p[e - 1] == 0xbb) { e -= 2; continue; }
                if (e >= 3 && (unsigned char)p[e - 3] == 0xe2 &&
                    (unsigned char)p[e - 2] == 0x80 &&
                    (unsigned char)p[e - 1] == 0x9d) { e -= 3; continue; }
                break;
            }
            int terminal = 0;
            if (e && (p[e - 1] == '.' || p[e - 1] == '!' || p[e - 1] == '?'))
                terminal = 1;
            else if (e >= 3 && (unsigned char)p[e - 3] == 0xe2 &&
                     (unsigned char)p[e - 2] == 0x80 &&
                     (unsigned char)p[e - 1] == 0xa6)
                terminal = 1;
            int words = 0;
            size_t last_start = 0, last_len = 0;
            for (size_t i = 0; i < n; ) {
                unsigned char c = (unsigned char)p[i];
                if (!endpoint_word_char(c)) { i++; continue; }
                size_t st = i;
                while (i < n) {
                    unsigned char q = (unsigned char)p[i];
                    if (q >= 0xd0 && q <= 0xd1) { i += 2; continue; }
                    if (q >= 0x80) { i++; continue; }
                    if ((q >= '0' && q <= '9') || (q >= 'a' && q <= 'z') ||
                        (q >= 'A' && q <= 'Z') || q == '-' || q == '\'')
                        i++;
                    else break;
                }
                words++;
                last_start = st;
                last_len = i - st;
            }
            if (terminal && words >= 1) {
                complete = 1;
            } else if (words >= 2 && last_len < 64) {
                char tok[64];
                memcpy(tok, p + last_start, last_len);
                tok[last_len] = 0;
                Buf f = {0};
                fold_utf8(tok, &f);
                if (f.p) complete = !endpoint_continuation(f.p);
                free(f.p);
            } else if (words == 1) {
                complete = speech_voice_command(rest) != 0;
            }
        }
    }
    free(rest);
    return complete;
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
        "стоп", "stop", "остановись", "остановить", "прекрати", "перестань",
        "хватит", "выключись", "замолчи", "тихо", "стоп слушать",
        "stop listening", "спать", "sleep"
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
    static const char *const hands_free[] = {
        "включи режим свободные руки", "включи свободные руки",
        "включи режим свободных рук", "включи режим свободные руки пожалуйста",
        "включи голосовой режим", "включи голосовой режим свободные руки",
        "режим свободные руки", "свободные руки", "голосовой режим",
        "hands free", "hands-free", "hands free on", "enable hands free",
        "turn on hands free", "enable hands-free", "turn on hands-free"
    };
    for (size_t i = 0; i < sizeof stop / sizeof stop[0]; i++)
        if (voice_eq(f.p, stop[i])) { cmd = 1; break; }
    if (!cmd)
        for (size_t i = 0; i < sizeof quit / sizeof quit[0]; i++)
            if (voice_eq(f.p, quit[i])) { cmd = 2; break; }
    if (!cmd)
        for (size_t i = 0; i < sizeof again / sizeof again[0]; i++)
            if (voice_eq(f.p, again[i])) { cmd = 3; break; }
    if (!cmd)
        for (size_t i = 0; i < sizeof hands_free / sizeof hands_free[0]; i++)
            if (voice_eq(f.p, hands_free[i])) { cmd = 4; break; }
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

// ---- spoken scheduler commands --------------------------------------------

typedef struct {
    int off;
    int len;
    char w[64];
} SchedTok;

#define SCHED_TOK_MAX 256

static int sched_tok_eq(const SchedTok *t, const char *w) {
    size_t n = strlen(w);
    return n < sizeof t->w && (size_t)t->len == n &&
           !memcmp(t->w, w, n) && t->w[n] == 0;
}

static int sched_tok_in(const SchedTok *t, const char *const *v, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (sched_tok_eq(t, v[i])) return 1;
    return 0;
}

static int sched_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

static int sched_is_word_start(const char *s, size_t i, size_t n) {
    unsigned char c = (unsigned char)s[i];
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_')
        return 1;
    return (c == 0xd0 || c == 0xd1) && i + 1 < n &&
           (unsigned char)s[i + 1] >= 0x80 &&
           (unsigned char)s[i + 1] <= 0xbf;
}

// Tokenise folded text into words while keeping byte offsets into the
// original string (folding preserves byte lengths). Colons and dots inside
// numbers stay part of the token so "18:30" remains one clock token.
static int sched_tokenize(const char *orig, SchedTok *t, int max, int *nt_out) {
    char *folded = NULL;
    size_t fl = 0;
    Buf f = {0};
    fold_utf8(orig, &f);
    folded = f.p;
    if (!folded) return 0;
    fl = f.n;
    for (size_t k = 0; k + 1 < fl; k++) {
        if ((unsigned char)folded[k] == 0xd1 &&
            (unsigned char)folded[k + 1] == 0x91) {
            folded[k] = (char)0xd0;
            folded[k + 1] = (char)0xb5;
            k++;
        }
    }
    int nt = 0;
    size_t i = 0;
    while (i < fl) {
        while (i < fl && !sched_is_word_start(folded, i, fl)) i++;
        if (i >= fl) break;
        if (nt >= max) { free(folded); return -1; }
        size_t start = i;
        while (i < fl) {
            unsigned char c = (unsigned char)folded[i];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '_') {
                i++;
                continue;
            }
            if ((c == 0xd0 || c == 0xd1) && i + 1 < fl &&
                (unsigned char)folded[i + 1] >= 0x80 &&
                (unsigned char)folded[i + 1] <= 0xbf) {
                i += 2;
                continue;
            }
            if ((c == ':' || c == '.') && i > start && i + 1 < fl &&
                sched_digit((unsigned char)folded[i - 1]) &&
                sched_digit((unsigned char)folded[i + 1])) {
                i++;
                continue;
            }
            break;
        }
        size_t len = i - start;
        SchedTok *tk = &t[nt++];
        tk->off = (int)start;
        tk->len = (int)len;
        size_t copy = len < sizeof tk->w - 1 ? len : sizeof tk->w - 1;
        memcpy(tk->w, folded + start, copy);
        tk->w[copy] = 0;
    }
    free(folded);
    *nt_out = nt;
    return 0;
}

static int sched_num_word(const SchedTok *t, long long *out) {
    static const struct { const char *w; int v; } tbl[] = {
        { "ноль", 0 }, { "нуль", 0 }, { "zero", 0 },
        { "один", 1 }, { "одна", 1 }, { "одну", 1 }, { "одно", 1 },
        { "one", 1 },
        { "два", 2 }, { "две", 2 }, { "two", 2 },
        { "три", 3 }, { "three", 3 },
        { "четыре", 4 }, { "four", 4 },
        { "пять", 5 }, { "five", 5 },
        { "шесть", 6 }, { "six", 6 },
        { "семь", 7 }, { "seven", 7 },
        { "восемь", 8 }, { "eight", 8 },
        { "девять", 9 }, { "nine", 9 },
        { "десять", 10 }, { "ten", 10 },
        { "одиннадцать", 11 }, { "eleven", 11 },
        { "двенадцать", 12 }, { "twelve", 12 },
        { "тринадцать", 13 }, { "thirteen", 13 },
        { "четырнадцать", 14 }, { "fourteen", 14 },
        { "пятнадцать", 15 }, { "fifteen", 15 },
        { "шестнадцать", 16 }, { "sixteen", 16 },
        { "семнадцать", 17 }, { "seventeen", 17 },
        { "восемнадцать", 18 }, { "eighteen", 18 },
        { "девятнадцать", 19 }, { "nineteen", 19 },
        { "двадцать", 20 }, { "twenty", 20 },
        { "тридцать", 30 }, { "thirty", 30 },
        { "сорок", 40 }, { "forty", 40 },
        { "пятьдесят", 50 }, { "fifty", 50 },
        { "шестьдесят", 60 }, { "sixty", 60 },
        { "семьдесят", 70 }, { "seventy", 70 },
        { "восемьдесят", 80 }, { "eighty", 80 },
        { "девяносто", 90 }, { "ninety", 90 },
        { "сто", 100 }, { "hundred", 100 },
    };
    for (size_t i = 0; i < sizeof tbl / sizeof tbl[0]; i++)
        if (sched_tok_eq(t, tbl[i].w)) { *out = tbl[i].v; return 1; }
    return 0;
}

static int sched_parse_number_single(const SchedTok *t, long long *out) {
    if (t->len > 0 && t->len < (int)sizeof t->w) {
        int all = 1;
        long long v = 0;
        for (int i = 0; i < t->len; i++) {
            if (!sched_digit((unsigned char)t->w[i])) { all = 0; break; }
            v = v * 10 + (t->w[i] - '0');
            if (v > 1000000000LL) return 0;
        }
        if (all) { *out = v; return 1; }
    }
    return sched_num_word(t, out);
}

static int sched_parse_number_at(const SchedTok *t, int nt, int i,
                                 long long *out, int *used) {
    long long v = 0;
    if (i >= nt || !sched_parse_number_single(&t[i], &v)) return 0;
    *out = v;
    *used = 1;
    if (i + 1 < nt && ((v >= 20 && v <= 90 && v % 10 == 0) ||
                       v == 100)) {
        long long v2 = 0;
        if (sched_parse_number_single(&t[i + 1], &v2) &&
            ((v == 100 && v2 > 0 && v2 < 100) ||
             (v >= 20 && v <= 90 && v2 > 0 && v2 < 10))) {
            *out = v + v2;
            *used = 2;
        }
    }
    return 1;
}

static int sched_unit_seconds(const SchedTok *t, long long *sec) {
    static const struct { const char *w; long long sec; } tbl[] = {
        { "секунда", 1 }, { "секунду", 1 }, { "секунды", 1 },
        { "секунд", 1 }, { "second", 1 }, { "seconds", 1 },
        { "sec", 1 }, { "secs", 1 },
        { "минута", 60 }, { "минуту", 60 }, { "минуты", 60 },
        { "минут", 60 }, { "minute", 60 }, { "minutes", 60 },
        { "min", 60 }, { "mins", 60 },
        { "час", 3600 }, { "часа", 3600 }, { "часов", 3600 },
        { "hour", 3600 }, { "hours", 3600 }, { "hr", 3600 },
        { "hrs", 3600 },
        { "день", 86400 }, { "дня", 86400 }, { "дней", 86400 },
        { "сутки", 86400 }, { "суток", 86400 },
        { "day", 86400 }, { "days", 86400 },
        { "неделя", 604800 }, { "неделю", 604800 },
        { "недели", 604800 }, { "недель", 604800 },
        { "week", 604800 }, { "weeks", 604800 },
    };
    for (size_t i = 0; i < sizeof tbl / sizeof tbl[0]; i++)
        if (sched_tok_eq(t, tbl[i].w)) { *sec = tbl[i].sec; return 1; }
    return 0;
}

static int sched_parse_relative(const SchedTok *t, int nt, int i,
                                long long now, int *next, long long *due) {
    long long total = 0;
    int pos = i, pairs = 0;
    while (pos < nt) {
        if (pairs > 0 && (sched_tok_eq(&t[pos], "и") ||
                          sched_tok_eq(&t[pos], "and"))) {
            long long dummy = 0, mul = 0;
            int used = 0;
            if (pos + 1 < nt &&
                sched_parse_number_at(t, nt, pos + 1, &dummy, &used) &&
                pos + 1 + used < nt &&
                sched_unit_seconds(&t[pos + 1 + used], &mul))
                pos++;
            else
                break;
        }
        long long num = 0, mul = 0;
        int used = 0, gotnum = 0;
        if (sched_tok_eq(&t[pos], "a") || sched_tok_eq(&t[pos], "an")) {
            num = 1;
            used = 1;
            gotnum = 1;
        } else if (sched_parse_number_at(t, nt, pos, &num, &used)) {
            gotnum = 1;
        }
        int upos = pos + (gotnum ? used : 0);
        if (upos >= nt || !sched_unit_seconds(&t[upos], &mul)) break;
        if (!gotnum) {
            if (pairs > 0) break;
            num = 1;
        }
        if (num <= 0 || mul <= 0) break;
        if (num > (LLONG_MAX - total) / mul) return 0;
        total += num * mul;
        pos = upos + 1;
        pairs++;
    }
    if (pairs == 0 || total <= 0 || now > LLONG_MAX - total) return 0;
    *due = now + total;
    *next = pos;
    return 1;
}

static int sched_marker_at(const SchedTok *t, int nt, int pos,
                           int *kind, int *adv) {
    if (pos >= nt) return 0;
    if (pos + 1 < nt && sched_tok_eq(&t[pos], "a") &&
        sched_tok_eq(&t[pos + 1], "m")) {
        *kind = 1; *adv = 2; return 1;
    }
    if (pos + 1 < nt && sched_tok_eq(&t[pos], "p") &&
        sched_tok_eq(&t[pos + 1], "m")) {
        *kind = 2; *adv = 2; return 1;
    }
    static const struct { const char *w; int kind; } tbl[] = {
        { "am", 1 }, { "pm", 2 },
        { "утра", 3 }, { "утром", 3 },
        { "дня", 4 }, { "днем", 4 },
        { "вечера", 5 }, { "вечером", 5 },
        { "ночи", 6 }, { "ночью", 6 },
    };
    for (size_t i = 0; i < sizeof tbl / sizeof tbl[0]; i++) {
        if (sched_tok_eq(&t[pos], tbl[i].w)) {
            *kind = tbl[i].kind;
            *adv = 1;
            return 1;
        }
    }
    return 0;
}

static int sched_clock_token(const SchedTok *t, int *hour, int *minute) {
    if (t->len < 3 || t->len >= (int)sizeof t->w) return 0;
    const char *s = t->w;
    const char *sep = strpbrk(s, ":.");
    if (!sep || sep == s) return 0;
    if (sep - s > 2 || !*sep || sep[1] == 0) return 0;
    const char *m = sep + 1;
    if (strpbrk(m, ":.")) return 0;
    size_t ml = strlen(m);
    if (ml < 1 || ml > 2) return 0;
    int h = 0, mn = 0;
    for (const char *p = s; p < sep; p++) {
        if (!sched_digit((unsigned char)*p)) return 0;
        h = h * 10 + (*p - '0');
    }
    for (const char *p = m; *p; p++) {
        if (!sched_digit((unsigned char)*p)) return 0;
        mn = mn * 10 + (*p - '0');
    }
    if (h < 0 || h > 23 || mn < 0 || mn > 59) return 0;
    *hour = h;
    *minute = mn;
    return 1;
}

typedef struct {
    int hour, minute;
    int strong;
    int end;
} SchedClock;

// Split a compact "9am"/"6:30pm" token into its clock part and marker.
static int sched_clock_suffix(const SchedTok *t, SchedTok *base) {
    if (t->len < 3 || t->len >= (int)sizeof t->w) return 0;
    size_t l = (size_t)t->len;
    int kind = 0;
    if (!memcmp(t->w + l - 2, "am", 2)) kind = 1;
    else if (!memcmp(t->w + l - 2, "pm", 2)) kind = 2;
    else return 0;
    *base = *t;
    base->len -= 2;
    base->w[base->len] = 0;
    return kind;
}

static int sched_parse_clock(const SchedTok *t, int nt, int i,
                             SchedClock *out) {
    if (i >= nt) return 0;
    int hour = 0, minute = 0, pos = i, strong = 0;
    SchedTok base;
    int suffix = sched_clock_suffix(&t[i], &base);
    const SchedTok *cur = suffix ? &base : &t[i];
    if (sched_tok_eq(cur, "полдень") || sched_tok_eq(cur, "noon")) {
        hour = 12;
        pos = i + 1;
        strong = 1;
    } else if (sched_tok_eq(cur, "полночь") ||
               sched_tok_eq(cur, "midnight")) {
        hour = 0;
        pos = i + 1;
        strong = 1;
    } else if (sched_clock_token(cur, &hour, &minute)) {
        pos = i + 1;
        strong = 1;
    } else {
        long long hv = 0;
        if (sched_parse_number_single(cur, &hv)) {
            if (hv < 0 || hv > 23) return 0;
            hour = (int)hv;
            pos = i + 1;
            if (hour >= 13) strong = 1;
        } else if (sched_tok_eq(cur, "час") ||
                   sched_tok_eq(cur, "часа")) {
            hour = 1;
            pos = i + 1;
            strong = 1;
        } else {
            return 0;
        }
        if (!suffix) {
            if (pos < nt && (sched_tok_eq(&t[pos], "час") ||
                             sched_tok_eq(&t[pos], "часа") ||
                             sched_tok_eq(&t[pos], "часов"))) {
                pos++;
                strong = 1;
            } else if (pos + 1 < nt && sched_tok_eq(&t[pos], "o") &&
                       sched_tok_eq(&t[pos + 1], "clock")) {
                pos += 2;
                strong = 1;
            } else if (pos < nt && (sched_tok_eq(&t[pos], "oclock") ||
                                    sched_tok_eq(&t[pos], "o'clock"))) {
                pos++;
                strong = 1;
            }
            if (pos + 1 < nt) {
                long long mv = 0;
                int mused = 0;
                if (sched_parse_number_at(t, nt, pos, &mv, &mused) &&
                    pos + mused < nt) {
                    long long msec = 0;
                    if (sched_unit_seconds(&t[pos + mused], &msec) &&
                        msec == 60) {
                        if (mv < 0 || mv > 59) return 0;
                        minute = (int)mv;
                        pos += mused + 1;
                    }
                }
            }
        }
    }
    int marker = 0, adv = 0;
    if (suffix) {
        marker = suffix;
    } else if (sched_marker_at(t, nt, pos, &marker, &adv)) {
        pos += adv;
    }
    if (marker) {
        if (suffix && pos < nt) {
            int m2 = 0, a2 = 0;
            if (sched_marker_at(t, nt, pos, &m2, &a2)) return 0;
        }
        strong = 1;
        switch (marker) {
        case 1:
            if (hour > 12) return 0;
            if (hour == 12) hour = 0;
            break;
        case 2:
            if (hour > 12) return 0;
            if (hour < 12) hour += 12;
            break;
        case 3:
            if (hour > 12) return 0;
            if (hour == 12) hour = 0;
            break;
        case 4:
            if (hour > 12) return 0;
            if (hour >= 1 && hour < 12) hour += 12;
            break;
        case 5:
            if (hour > 12) return 0;
            if (hour == 12) hour = 0;
            else if (hour < 12) hour += 12;
            break;
        case 6:
            if (hour > 12) return 0;
            if (hour == 12) hour = 0;
            else if (hour >= 6 && hour < 12) hour += 12;
            break;
        default:
            break;
        }
    }
    if (hour < 0 || hour > 23 || minute < 0 || minute > 59) return 0;
    out->hour = hour;
    out->minute = minute;
    out->strong = strong;
    out->end = pos;
    return 1;
}

static long long sched_local_due(long long now, int day_offset, int has_day,
                                 int hour, int minute, int *ok) {
    *ok = 0;
    time_t tt = (time_t)now;
    struct tm base;
    if (!localtime_r(&tt, &base)) return 0;
    struct tm tm = base;
    if (has_day) tm.tm_mday += day_offset;
    tm.tm_hour = hour;
    tm.tm_min = minute;
    tm.tm_sec = 0;
    tm.tm_isdst = -1;
    time_t when = mktime(&tm);
    if (when == (time_t)-1) return 0;
    long long due = (long long)when;
    if (due <= now) {
        if (has_day) return 0;
        tm = base;
        tm.tm_mday += 1;
        tm.tm_hour = hour;
        tm.tm_min = minute;
        tm.tm_sec = 0;
        tm.tm_isdst = -1;
        when = mktime(&tm);
        if (when == (time_t)-1) return 0;
        due = (long long)when;
        if (due <= now) return 0;
    }
    *ok = 1;
    return due;
}

static int sched_parse_repeat(const SchedTok *t, int nt, int i, long long now,
                              int *next, long long *due, long long *every) {
    const long long max_every = 10LL * 365 * 24 * 3600;
    long long interval = 0;
    int pos = i;
    if (sched_tok_eq(&t[i], "ежедневно")) {
        interval = 86400;
        pos = i + 1;
    } else if (sched_tok_eq(&t[i], "еженедельно")) {
        interval = 604800;
        pos = i + 1;
    } else if (sched_tok_eq(&t[i], "каждые")) {
        pos = i + 1;
        long long num = 0, mul = 0;
        int used = 0;
        if (pos < nt &&
            sched_parse_number_at(t, nt, pos, &num, &used) &&
            pos + used < nt &&
            sched_unit_seconds(&t[pos + used], &mul)) {
            if (num <= 0 || num > max_every / mul) return 0;
            interval = num * mul;
            pos += used + 1;
        } else if (pos < nt && sched_unit_seconds(&t[pos], &mul)) {
            interval = mul;
            pos++;
        } else {
            return 0;
        }
    } else if (sched_tok_eq(&t[i], "каждый") ||
               sched_tok_eq(&t[i], "каждая") ||
               sched_tok_eq(&t[i], "каждую") ||
               sched_tok_eq(&t[i], "каждое")) {
        pos = i + 1;
        if (pos >= nt) return 0;
        long long mul = 0;
        if (sched_unit_seconds(&t[pos], &mul)) {
            interval = mul;
            pos++;
        } else if (sched_tok_eq(&t[pos], "утро") ||
                   sched_tok_eq(&t[pos], "утром") ||
                   sched_tok_eq(&t[pos], "утра") ||
                   sched_tok_eq(&t[pos], "вечер") ||
                   sched_tok_eq(&t[pos], "вечером") ||
                   sched_tok_eq(&t[pos], "ночь") ||
                   sched_tok_eq(&t[pos], "ночью")) {
            interval = 86400;
            pos++;
        } else {
            return 0;
        }
    } else if (sched_tok_eq(&t[i], "every")) {
        pos = i + 1;
        if (pos >= nt) return 0;
        long long num = 0, mul = 0;
        int used = 0;
        if (sched_parse_number_at(t, nt, pos, &num, &used) &&
            pos + used < nt &&
            sched_unit_seconds(&t[pos + used], &mul)) {
            if (num <= 0 || num > max_every / mul) return 0;
            interval = num * mul;
            pos += used + 1;
        } else if (sched_tok_eq(&t[pos], "day") ||
                   sched_tok_eq(&t[pos], "morning") ||
                   sched_tok_eq(&t[pos], "evening") ||
                   sched_tok_eq(&t[pos], "night")) {
            interval = 86400;
            pos++;
        } else if (sched_tok_eq(&t[pos], "hour")) {
            interval = 3600;
            pos++;
        } else if (sched_tok_eq(&t[pos], "minute")) {
            interval = 60;
            pos++;
        } else if (sched_tok_eq(&t[pos], "week")) {
            interval = 604800;
            pos++;
        } else {
            return 0;
        }
    } else {
        return 0;
    }
    if (interval <= 0 || interval > max_every) return 0;
    long long when = 0;
    if (interval % 86400 == 0 && pos < nt &&
        (sched_tok_eq(&t[pos], "в") || sched_tok_eq(&t[pos], "во") ||
         sched_tok_eq(&t[pos], "at"))) {
        SchedClock cp;
        if (pos + 1 < nt && sched_parse_clock(t, nt, pos + 1, &cp)) {
            int ok = 0;
            long long d = sched_local_due(now, 0, 0, cp.hour, cp.minute, &ok);
            if (!ok) return 0;
            when = d;
            pos = cp.end;
        }
    }
    if (when == 0) {
        if (now > LLONG_MAX - interval) return 0;
        when = now + interval;
    }
    *due = when;
    *every = interval;
    *next = pos;
    return 1;
}

static int sched_parse_when(const SchedTok *t, int nt, int i, long long now,
                            int *next, long long *due, long long *every) {
    if (i >= nt) return 0;
    *every = 0;
    if (sched_tok_eq(&t[i], "через") || sched_tok_eq(&t[i], "in")) {
        int end = 0;
        long long d = 0;
        if (!sched_parse_relative(t, nt, i + 1, now, &end, &d)) return 0;
        *due = d;
        *next = end;
        return 1;
    }
    if (sched_tok_eq(&t[i], "на")) {
        int end = 0;
        long long d = 0;
        if (sched_parse_relative(t, nt, i + 1, now, &end, &d)) {
            int nem = 0, adv = 0;
            if (end >= nt ||
                !sched_marker_at(t, nt, end, &nem, &adv)) {
                *due = d;
                *next = end;
                return 1;
            }
        }
    }
    if (sched_tok_eq(&t[i], "каждые") || sched_tok_eq(&t[i], "каждый") ||
        sched_tok_eq(&t[i], "каждая") || sched_tok_eq(&t[i], "каждую") ||
        sched_tok_eq(&t[i], "каждое") || sched_tok_eq(&t[i], "ежедневно") ||
        sched_tok_eq(&t[i], "еженедельно") || sched_tok_eq(&t[i], "every")) {
        int end = 0;
        long long d = 0, e = 0;
        if (!sched_parse_repeat(t, nt, i, now, &end, &d, &e)) return 0;
        *due = d;
        *every = e;
        *next = end;
        return 1;
    }

    int day_seen = 0, day_offset = 0, pos = i;
    if (sched_tok_eq(&t[pos], "сегодня") || sched_tok_eq(&t[pos], "today")) {
        day_seen = 1;
        pos++;
    } else if (sched_tok_eq(&t[pos], "завтра") ||
               sched_tok_eq(&t[pos], "tomorrow")) {
        day_seen = 1;
        day_offset = 1;
        pos++;
    } else if (sched_tok_eq(&t[pos], "послезавтра")) {
        day_seen = 1;
        day_offset = 2;
        pos++;
    } else if (sched_tok_eq(&t[pos], "day") && pos + 2 < nt &&
               sched_tok_eq(&t[pos + 1], "after") &&
               sched_tok_eq(&t[pos + 2], "tomorrow")) {
        day_seen = 1;
        day_offset = 2;
        pos += 3;
    }
    if (pos >= nt) return 0;
    int intro = 0;
    if (sched_tok_eq(&t[pos], "в") || sched_tok_eq(&t[pos], "во") ||
        sched_tok_eq(&t[pos], "на") || sched_tok_eq(&t[pos], "at") ||
        sched_tok_eq(&t[pos], "к")) {
        intro = 1;
        pos++;
    }
    if (!day_seen && !intro) return 0;
    if (pos >= nt) return 0;
    SchedClock cp;
    if (!sched_parse_clock(t, nt, pos, &cp)) return 0;
    if (!day_seen && !cp.strong) return 0;
    int ok = 0;
    long long d = sched_local_due(now, day_offset, day_seen, cp.hour,
                                  cp.minute, &ok);
    if (!ok) return 0;
    *due = d;
    *every = 0;
    *next = cp.end;
    return 1;
}

static int sched_is_connector(const SchedTok *t) {
    static const char *const v[] = {
        "о", "об", "обо", "про", "что", "чтобы", "to", "about", "that",
        "мне", "me", "пожалуйста", "please"
    };
    return sched_tok_in(t, v, sizeof v / sizeof v[0]);
}

static int sched_is_polite(const SchedTok *t) {
    return sched_tok_eq(t, "пожалуйста") || sched_tok_eq(t, "please");
}

static int sched_add_prefix(const SchedTok *t, int nt) {
    if (nt <= 0) return 0;
    static const char *const single[] = {
        "напомни", "напомните", "напоминай", "напоминайте", "напомнить",
        "напоминание", "remind", "reminder"
    };
    if (sched_tok_in(&t[0], single, sizeof single / sizeof single[0]))
        return 1;
    static const char *const make_ru[] = {
        "поставь", "поставьте", "создай", "создайте", "добавь", "добавьте",
        "заведи", "заведите", "новое"
    };
    if (sched_tok_in(&t[0], make_ru, sizeof make_ru / sizeof make_ru[0]) &&
        nt > 1 && sched_tok_eq(&t[1], "напоминание"))
        return 2;
    static const char *const make_en[] = { "set", "create", "add", "new" };
    if (sched_tok_in(&t[0], make_en, sizeof make_en / sizeof make_en[0])) {
        if (nt > 1 && sched_tok_eq(&t[1], "reminder")) return 2;
        if (nt > 2 && sched_tok_eq(&t[1], "a") &&
            sched_tok_eq(&t[2], "reminder"))
            return 3;
    }
    return 0;
}

static int sched_join_eq(const SchedTok *t, int nt, const char *phrase) {
    int a = 0, b = nt;
    if (a < b && sched_is_polite(&t[a])) a++;
    if (b > a && sched_is_polite(&t[b - 1])) b--;
    char buf[512];
    size_t pos = 0;
    for (int i = a; i < b; i++) {
        size_t l = strlen(t[i].w);
        if ((size_t)t[i].len != l) return 0;
        if (pos + l + (i > a ? 1 : 0) + 1 > sizeof buf) return 0;
        if (i > a) buf[pos++] = ' ';
        memcpy(buf + pos, t[i].w, l);
        pos += l;
    }
    buf[pos] = 0;
    return !strcmp(buf, phrase);
}

static int sched_list_match(const SchedTok *t, int nt, int *history) {
    static const char *const normal[] = {
        "напоминания", "мои напоминания", "список напоминаний",
        "покажи напоминания", "покажи список напоминаний",
        "покажи мои напоминания", "какие напоминания",
        "какие у меня напоминания", "что в напоминаниях",
        "что у меня в напоминаниях", "reminders", "my reminders",
        "list reminders", "show reminders", "show my reminders",
        "show list of reminders", "check reminders",
        "what are my reminders", "what reminders do i have",
    };
    static const char *const hist[] = {
        "история напоминаний", "покажи историю напоминаний",
        "журнал напоминаний", "покажи журнал напоминаний",
        "reminder history", "show reminder history", "reminder log",
        "show reminder log",
    };
    for (size_t i = 0; i < sizeof normal / sizeof normal[0]; i++)
        if (sched_join_eq(t, nt, normal[i])) { *history = 0; return 1; }
    for (size_t i = 0; i < sizeof hist / sizeof hist[0]; i++)
        if (sched_join_eq(t, nt, hist[i])) { *history = 1; return 1; }
    return 0;
}

static int sched_parse_cancel(const SchedTok *t, int nt, long long *id_out) {
    static const char *const verbs[] = {
        "отмени", "отмените", "удали", "удалите", "убери", "уберите",
        "сними", "снимите", "отменить", "cancel", "delete", "remove", "drop"
    };
    if (nt < 3 || !sched_tok_in(&t[0], verbs, sizeof verbs / sizeof verbs[0]))
        return 0;
    int pos = 1;
    if (pos < nt && (sched_tok_eq(&t[pos], "the") ||
                     sched_tok_eq(&t[pos], "my") ||
                     sched_tok_eq(&t[pos], "это") ||
                     sched_tok_eq(&t[pos], "мое") ||
                     sched_tok_eq(&t[pos], "мои")))
        pos++;
    if (pos >= nt || !(sched_tok_eq(&t[pos], "напоминание") ||
                       sched_tok_eq(&t[pos], "reminder")))
        return 0;
    pos++;
    static const char *const cue[] = {
        "номер", "номером", "под", "с", "no", "number", "id", "the"
    };
    while (pos < nt && sched_tok_in(&t[pos], cue, sizeof cue / sizeof cue[0]))
        pos++;
    if (pos >= nt) return 0;
    long long val = 0;
    int used = 0;
    if (!sched_parse_number_at(t, nt, pos, &val, &used)) return 0;
    pos += used;
    while (pos < nt && sched_is_polite(&t[pos])) pos++;
    if (pos != nt || val <= 0) return 0;
    *id_out = val;
    return 1;
}

void speech_schedule_free(SpeechScheduleCmd *cmd) {
    if (!cmd) return;
    free(cmd->message);
    memset(cmd, 0, sizeof *cmd);
}

int speech_schedule_command(const char *text, long long now,
                            SpeechScheduleCmd *out) {
    if (out) memset(out, 0, sizeof *out);
    if (!out || !text || !*text || now <= 0) return 0;
    SchedTok tok[SCHED_TOK_MAX];
    int nt = 0;
    if (sched_tokenize(text, tok, SCHED_TOK_MAX, &nt) != 0 || nt <= 0)
        return 0;

    int history = 0;
    if (sched_list_match(tok, nt, &history)) {
        out->action = SPEECH_SCHED_LIST;
        out->history = history;
        return 1;
    }
    long long id = 0;
    if (sched_parse_cancel(tok, nt, &id)) {
        out->action = SPEECH_SCHED_CANCEL;
        out->id = id;
        return 1;
    }

    int prefix = sched_add_prefix(tok, nt);
    if (!prefix) return 0;
    int start = prefix;
    if (start < nt && (sched_tok_eq(&tok[start], "мне") ||
                       sched_tok_eq(&tok[start], "me")))
        start++;
    if (start < nt && sched_is_polite(&tok[start])) start++;
    if (start >= nt) return 0;

    int where = -1, when_end = -1;
    long long due = 0, every = 0;
    int end = 0;
    if (sched_parse_when(tok, nt, start, now, &end, &due, &every)) {
        where = start;
        when_end = end;
    } else {
        int explicit_day =
            sched_tok_eq(&tok[start], "сегодня") ||
            sched_tok_eq(&tok[start], "завтра") ||
            sched_tok_eq(&tok[start], "послезавтра") ||
            sched_tok_eq(&tok[start], "today") ||
            sched_tok_eq(&tok[start], "tomorrow") ||
            (sched_tok_eq(&tok[start], "day") && start + 2 < nt &&
             sched_tok_eq(&tok[start + 1], "after") &&
             sched_tok_eq(&tok[start + 2], "tomorrow"));
        if (!explicit_day) {
            for (int k = start + 1; k < nt; k++) {
                if (sched_parse_when(tok, nt, k, now, &end, &due,
                                     &every)) {
                    where = k;
                    when_end = end;
                    break;
                }
            }
        }
    }
    if (where < 0) return 0;

    int idx[SCHED_TOK_MAX];
    int m = 0;
    int bs = start, be = where;
    while (bs < be && sched_is_connector(&tok[bs])) bs++;
    for (int i = bs; i < be; i++) idx[m++] = i;
    int as = when_end, ae = nt;
    while (as < ae && sched_is_connector(&tok[as])) as++;
    for (int i = as; i < ae; i++) idx[m++] = i;
    while (m > 0 && sched_is_polite(&tok[idx[m - 1]])) m--;

    Buf msg = {0};
    for (int i = 0; i < m; i++) {
        const SchedTok *tk = &tok[idx[i]];
        if (i && buf_ch(&msg, ' ')) goto oom;
        if (buf_add(&msg, text + tk->off, (size_t)tk->len)) goto oom;
    }
    if (!msg.p) {
        msg.p = calloc(1, 1);
        if (!msg.p) goto oom;
    }
    out->action = SPEECH_SCHED_ADD;
    out->message = msg.p;
    out->due = due;
    out->every = every;
    return 1;
oom:
    free(msg.p);
    speech_schedule_free(out);
    return 0;
}
