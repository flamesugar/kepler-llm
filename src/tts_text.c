// tts_text.c — vocabulary loading, Russian number expansion and the VITS text
// normaliser/tokenizer (split from tts.c). Public tts_tokenize() lives here.
#include "tts_internal.h"
#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- small JSON reader for vocab.json ------------------------------------

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
        p++;
    return p;
}

// Parse a JSON string into out (UTF-8). Returns the position after the closing
// quote, or NULL. The vocabulary and config files are tiny local assets, but
// the parser still rejects truncation and overlong keys.
static const char *json_string(const char *p, const char *end,
                               char *out, size_t cap) {
    size_t n = 0;
    if (p >= end || *p != '"') return NULL;
    p++;
    while (p < end) {
        unsigned char c = (unsigned char)*p++;
        if (c == '"') { out[n < cap ? n : cap - 1] = 0; return p; }
        if (c == '\\') {
            if (p >= end) return NULL;
            char e = *p++;
            switch (e) {
            case '"': case '\\': case '/': c = (unsigned char)e; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            case 'n': c = '\n'; break;
            case 'r': c = '\r'; break;
            case 't': c = '\t'; break;
            case 'u': {
                if (end - p < 4) return NULL;
                unsigned cp = 0;
                for (int i = 0; i < 4; i++) {
                    char h = *p++;
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                    else return NULL;
                }
                // Surrogate pairs are not used by these vocabularies.
                if (cp >= 0xD800 && cp <= 0xDFFF) return NULL;
                if (cp < 0x80) c = (unsigned char)cp;
                else if (cp < 0x800) {
                    if (n + 2 > cap) return NULL;
                    out[n++] = (char)(0xC0 | (cp >> 6));
                    out[n++] = (char)(0x80 | (cp & 0x3F));
                    continue;
                } else {
                    if (n + 3 > cap) return NULL;
                    out[n++] = (char)(0xE0 | (cp >> 12));
                    out[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                    out[n++] = (char)(0x80 | (cp & 0x3F));
                    continue;
                }
                break;
            }
            default: return NULL;
            }
        }
        if (n + 1 >= cap) return NULL;
        out[n++] = (char)c;
    }
    return NULL;
}

char *tts_read_text(const char *path, size_t *size, char *err, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, cap, "tts: cannot open %s: %s", path, strerror(errno)); return NULL; }
    if (fseek(f, 0, SEEK_END) || ftell(f) < 0) {
        fclose(f);
        snprintf(err, cap, "tts: cannot size %s", path);
        return NULL;
    }
    long sz = ftell(f);
    rewind(f);
    if (sz > 4 * 1024 * 1024) {
        fclose(f);
        snprintf(err, cap, "tts: %s is too large", path);
        return NULL;
    }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); snprintf(err, cap, "tts: out of memory"); return NULL; }
    if (sz && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        snprintf(err, cap, "tts: %s is truncated", path);
        return NULL;
    }
    fclose(f);
    buf[sz] = 0;
    *size = (size_t)sz;
    return buf;
}

int tts_vocab_load(const char *path, TtsVocab *v, char *err, size_t cap) {
    size_t sz = 0;
    char *buf = tts_read_text(path, &sz, err, cap);
    if (!buf) return -1;
    v->v = calloc(TTS_MAX_VOCAB, sizeof *v->v);
    if (!v->v) { free(buf); snprintf(err, cap, "tts: out of memory"); return -1; }
    v->n = 0;

    const char *p = buf, *end = buf + sz;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') {
        free(buf);
        snprintf(err, cap, "tts: %s is not a JSON object", path);
        return -1;
    }
    p = skip_ws(p + 1, end);
    while (p < end && *p != '}') {
        char key[TTS_KEY_MAX];
        if (!(p = json_string(p, end, key, sizeof key))) break;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p = skip_ws(p + 1, end);
        char *q = NULL;
        long id = strtol(p, &q, 10);
        if (q == p || q > end || id < 0 || id > 65535) break;
        p = skip_ws(q, end);
        if (v->n < TTS_MAX_VOCAB) {
            snprintf(v->v[v->n].key, sizeof v->v[v->n].key, "%s", key);
            v->v[v->n].id = (int)id;
            v->n++;
        }
        if (p < end && *p == ',') { p = skip_ws(p + 1, end); continue; }
        if (p < end && *p == '}') break;
        break;
    }
    int closed = p < end && *p == '}';
    free(buf);
    if (!closed) {
        free(v->v);
        v->v = NULL;
        v->n = 0;
        snprintf(err, cap, "tts: malformed vocabulary %s", path);
        return -1;
    }
    if (!v->n) {
        free(v->v);
        v->v = NULL;
        snprintf(err, cap, "tts: empty vocabulary %s", path);
        return -1;
    }
    return 0;
}

void tts_vocab_free(TtsVocab *v) {
    free(v->v);
    v->v = NULL;
    v->n = 0;
}

static int utf8_decode(const char *s, size_t len, uint32_t *cp, int *used);

static int vocab_find(const TtsVocab *v, const char *key) {
    for (int i = 0; i < v->n; i++)
        if (!strcmp(v->v[i].key, key)) return v->v[i].id;
    return -1;
}

// Codepoint behind a vocabulary id (0 if the id is unknown).
static uint32_t vocab_cp(const TtsVocab *v, int id) {
    for (int i = 0; i < v->n; i++) {
        if (v->v[i].id != id) continue;
        uint32_t cp = 0;
        int used = 0;
        if (!utf8_decode(v->v[i].key, strlen(v->v[i].key), &cp, &used))
            return cp;
        return 0;
    }
    return 0;
}

// ---- UTF-8 helpers --------------------------------------------------------

static int utf8_decode(const char *s, size_t len, uint32_t *cp, int *used) {
    if (!len) return -1;
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *cp = c; *used = 1; return 0; }
    int n;
    uint32_t v;
    if ((c & 0xE0) == 0xC0) { n = 2; v = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { n = 3; v = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { n = 4; v = c & 0x07; }
    else return -1;
    if ((size_t)n > len) return -1;
    for (int i = 1; i < n; i++) {
        unsigned char cc = (unsigned char)s[i];
        if ((cc & 0xC0) != 0x80) return -1;
        v = (v << 6) | (cc & 0x3F);
    }
    *cp = v;
    *used = n;
    return 0;
}

static int utf8_encode(uint32_t cp, char out[4]) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

static uint32_t lower_cp(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    if (cp == 0x0401) return 0x0451;                       // Ё -> ё
    if (cp >= 0x0410 && cp <= 0x042F) return cp + 32;      // А-Я -> а-я
    return cp;
}

// ---- tokenizer ------------------------------------------------------------

// Russian vowels; "ё" is folded to "е" before this check.
static int is_vowel_cp(uint32_t cp) {
    switch (cp) {
    case 0x0430: case 0x0435: case 0x0438: case 0x043e:
    case 0x0443: case 0x044b: case 0x044d: case 0x044e: case 0x044f:
        return 1;
    }
    return 0;
}

// ---- numbers --------------------------------------------------------------
// The vocabulary holds a few digits (0, 1, 2, 4), but the model was trained
// on spelled-out Russian: "2026" comes out as noise, while "две тысячи
// двадцать шесть" is understood. Spell every integer run out before the
// normaliser drops what it cannot read.

static const char *const ru_ones[20] = {
    "ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь",
    "восемь", "девять", "десять", "одиннадцать", "двенадцать",
    "тринадцать", "четырнадцать", "пятнадцать", "шестнадцать",
    "семнадцать", "восемнадцать", "девятнадцать"
};
static const char *const ru_tens[10] = {
    "", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят",
    "семьдесят", "восемьдесят", "девяносто"
};
static const char *const ru_hundreds[10] = {
    "", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот",
    "семьсот", "восемьсот", "девятьсот"
};

static void txt_add(char *out, size_t cap, const char *word) {
    size_t n = strlen(out);
    if (n + 1 >= cap) return;
    if (n) out[n++] = ' ';
    snprintf(out + n, cap - n, "%s", word);
}

// 1..999. Thousands take the feminine "одна"/"две" ("одна тысяча").
static void ru_group(char *out, size_t cap, unsigned v, int feminine) {
    unsigned h = v / 100, r = v % 100;
    if (h) txt_add(out, cap, ru_hundreds[h]);
    if (r < 20) {
        if (!r) return;
        const char *w = ru_ones[r];
        if (feminine && r == 1) w = "одна";
        else if (feminine && r == 2) w = "две";
        txt_add(out, cap, w);
    } else {
        txt_add(out, cap, ru_tens[r / 10]);
        if (r % 10) txt_add(out, cap, ru_ones[r % 10]);
    }
}

static void ru_scale(char *out, size_t cap, unsigned v,
                     const char *one, const char *few, const char *many,
                     int feminine) {
    if (!v) return;
    ru_group(out, cap, v, feminine);
    unsigned r = v % 100;
    if (r >= 11 && r <= 14) txt_add(out, cap, many);
    else if (v % 10 == 1) txt_add(out, cap, one);
    else if (v % 10 >= 2 && v % 10 <= 4) txt_add(out, cap, few);
    else txt_add(out, cap, many);
}

static void ru_number(char *out, size_t cap, unsigned long long n) {
    out[0] = 0;
    if (!n) { snprintf(out, cap, "ноль"); return; }
    unsigned milliard = (unsigned)(n / 1000000000ULL);
    unsigned million = (unsigned)((n / 1000000ULL) % 1000);
    unsigned thousand = (unsigned)((n / 1000ULL) % 1000);
    unsigned rest = (unsigned)(n % 1000);
    if (milliard)
        ru_scale(out, cap, milliard, "миллиард", "миллиарда", "миллиардов", 0);
    if (million)
        ru_scale(out, cap, million, "миллион", "миллиона", "миллионов", 0);
    if (thousand)
        ru_scale(out, cap, thousand, "тысяча", "тысячи", "тысяч", 1);
    if (rest) ru_group(out, cap, rest, 0);
}

// The longest spelling is a 12-digit number, well under 256 bytes; keep a
// larger margin so a whole group fits without re-checking every word.
#define NUMPHRASE_MAX 512

static char *expand_numbers(const char *text) {
    size_t len = strlen(text);
    size_t cap = len * 8 + 128, o = 0, i = 0;
    char *out = malloc(cap);
    if (!out) return NULL;
    while (i < len) {
        if (text[i] < '0' || text[i] > '9') {
            if (o + 2 > cap) {
                cap *= 2;
                char *np = realloc(out, cap);
                if (!np) { free(out); return NULL; }
                out = np;
            }
            out[o++] = text[i++];
            continue;
        }
        size_t j = i;
        unsigned long long v = 0;
        int overflow = 0;
        while (j < len && text[j] >= '0' && text[j] <= '9') {
            if (v > 99999999999ULL) overflow = 1;
            else v = v * 10 + (unsigned)(text[j] - '0');
            j++;
        }
        size_t need = (overflow || j - i > 12) ? j - i : NUMPHRASE_MAX;
        if (o + need + 1 > cap) {
            while (o + need + 1 > cap) cap *= 2;
            char *np = realloc(out, cap);
            if (!np) { free(out); return NULL; }
            out = np;
        }
        if (overflow || j - i > 12) {
            memcpy(out + o, text + i, j - i);
            o += j - i;
        } else {
            char num[NUMPHRASE_MAX];
            ru_number(num, sizeof num, v);
            size_t nl = strlen(num);
            memcpy(out + o, num, nl);
            o += nl;
        }
        i = j;
    }
    out[o] = 0;
    return out;
}

// MMS vocabularies use "ч" (U+0447) as the filler id 0 and have no stress
// mark. Grapheme VITS exports (utrobinmv's ru voices, piper-style) instead
// keep "ё" and carry "+" before the stressed vowel, which the MMS normaliser
// would drop. One flag separates the two behaviours.
int tts_vocab_is_mms(const TtsVocab *v) {
    // "ч" as id 0 is the MMS filler; a "+" stress mark means a grapheme
    // export. Vocabularies with neither (the unit-test fixture) follow MMS.
    return vocab_find(v, "ч") == 0 || vocab_find(v, "+") < 0;
}

int tts_text_to_ids(const TtsVocab *v, const char *text, int mms,
                       int64_t **out, size_t *n, char *err, size_t cap) {
    char *expanded = expand_numbers(text);
    const char *src = expanded ? expanded : text;
    size_t len = strlen(src);
    if (!len) {
        free(expanded);
        snprintf(err, cap, "tts: empty text");
        return -1;
    }
    int *ids = malloc(len * sizeof *ids);       // one codepoint is >= 1 byte
    int *space = malloc(len * sizeof *space);
    if (!ids || !space) {
        free(ids); free(space); free(expanded);
        snprintf(err, cap, "tts: out of memory");
        return -1;
    }
    int cnt = 0;
    size_t off = 0;
    while (off < len) {
        uint32_t cp;
        int used = 0;
        if (utf8_decode(src + off, len - off, &cp, &used)) {
            free(ids); free(space); free(expanded);
            snprintf(err, cap, "tts: invalid UTF-8 in text");
            return -1;
        }
        off += (size_t)used;
        cp = lower_cp(cp);
        if (mms && cp == 0x0451) cp = 0x0435;   // ё -> е: the MMS vocab has
                                                // no ё and would drop it;
                                                // grapheme voices keep it
        char key[8];
        int kl = utf8_encode(cp, key);
        key[kl] = 0;
        int id = vocab_find(v, key);
        if (id < 0) continue;                   // normaliser drops it
        if (cnt >= TTS_MAX_CHARS) {
            free(ids); free(space); free(expanded);
            snprintf(err, cap, "tts: text is longer than %d characters", TTS_MAX_CHARS);
            return -1;
        }
        ids[cnt] = id;
        space[cnt] = cp == ' ';
        cnt++;
    }
    int lo = 0, hi = cnt;
    while (lo < hi && space[lo]) lo++;
    while (hi > lo && space[hi - 1]) hi--;
    if (lo >= hi) {
        free(ids); free(space); free(expanded);
        snprintf(err, cap, "tts: no speakable characters in text");
        return -1;
    }
    size_t chars = (size_t)(hi - lo);
    int64_t *outv = malloc((2 * chars + 3) * sizeof *outv);
    if (!outv) {
        free(ids); free(space); free(expanded);
        snprintf(err, cap, "tts: out of memory");
        return -1;
    }
    size_t k = 0;
    for (int i = lo; i < hi; i++) {
        outv[k++] = 0;                          // filler before every character
        outv[k++] = ids[i];
    }
    outv[k++] = 0;                              // and one after the last one
    if (!mms) {
        // Grapheme exports (utrobinmv) are trained exactly on this: the
        // interleaved space id 0 already closes the utterance on a word
        // boundary, and an extra space token would only add silence.
        free(ids);
        free(space);
        free(expanded);
        *out = outv;
        *n = k;
        return 0;
    }
    // The MMS normaliser's final rule inserts a filler after the last
    // character too: (?=.) before every char and (?<!^)$ at the end. Without
    // that trailing 0 the duration predictor gives the last phone of every
    // utterance almost no time, and its ending is swallowed ("мир" -> "ми").
    // A trailing word boundary keeps the last vowel alive. Ending the
    // utterance on a letter makes the model fade it out from -15 dB to -60 dB
    // in 0.3 s ("дела" -> "дел"); with the space token the same vowel stays
    // above -35 dB for 0.26 s instead of 0.12 s. The reference strips the
    // space before inserting fillers, so it never sounds like this.
    int sp = vocab_find(v, " ");
    uint32_t last_cp = vocab_cp(v, ids[hi - 1]);
    if (sp >= 0) {
        outv[k++] = sp;
        // A vowel-final utterance ends on the space alone. The trailing 0
        // would be spoken as the letter "ч" (id 0 in this vocabulary) and
        // stretch the vowel until "дела" sounds like "дела-а"; a consonant-
        // final one needs that 0 to keep its last phone ("мир" -> "ми").
        if (!is_vowel_cp(last_cp)) outv[k++] = 0;
    }
    free(ids);
    free(space);
    free(expanded);
    *out = outv;
    *n = k;
    return 0;
}

int tts_utf8_decode(const char *s, size_t len, uint32_t *cp, int *used) {
    return utf8_decode(s, len, cp, used);
}

int tts_utf8_encode(uint32_t cp, char out[4]) {
    return utf8_encode(cp, out);
}

uint32_t tts_lower_cp(uint32_t cp) {
    return lower_cp(cp);
}

int tts_is_vowel_cp(uint32_t cp) {
    return is_vowel_cp(cp);
}

char *tts_expand_numbers(const char *text) {
    return expand_numbers(text);
}

int tts_tokenize(const char *vocab, const char *text,
                 int64_t **ids, size_t *n, char *err, size_t cap) {
    TtsVocab v = {0};
    const char *vp = vocab ? vocab : tts_default_vocab();
    if (!vp) { snprintf(err, cap, "tts: no vocabulary (set KEPLER_TTS_VOCAB)"); return -1; }
    if (tts_vocab_load(vp, &v, err, cap)) return -1;
    int rc = tts_text_to_ids(&v, text, tts_vocab_is_mms(&v), ids, n, err, cap);
    tts_vocab_free(&v);
    return rc;
}

