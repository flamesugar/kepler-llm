// tts.c — native VITS text-to-speech (see include/tts.h).
//
// Text -> model token ids -> the ONNX graph on src/onnx_exec.c -> mono float
// waveform. The first model is MMS-TTS Russian (VITS, 16 kHz, 114 MB). The
// tokenizer is the model's own normaliser: lowercase, keep characters that
// exist in vocab.json, drop everything else, trim spaces, then interleave the
// filler id 0 before and after every character (the graph was exported with
// that quirk and it is what the reference tokenizer does).
#include "tts.h"
#include "manifest.h"
#include "families.h"
#include "onnx.h"
#include "onnx_exec.h"
#include "onnx_gpu.h"
#include "clocksub.h"
#include "slots.h"

#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>

#define TTS_RATE_DEFAULT 16000
#define TTS_MAX_CHARS    1024
#define TTS_MAX_VOCAB    4096
#define TTS_KEY_MAX      16
#define TTS_SPLIT_MAX    16

typedef struct {
    char key[TTS_KEY_MAX];
    int id;
} TtsTok;

typedef struct {
    TtsTok *v;
    int n;
} TtsVocab;

struct TtsEngine {
    OnnxModel *model;
    OnnxExec *exec;
    TtsVocab vocab;
    int rate;
    int mms;                        // MMS normaliser (see vocab_is_mms)
    int has_sid;                    // graph wants a speaker id
    long sid;                       // speaker id to feed
    char slot_id[SLOT_ID_MAX];
    char in_ids[64];                // graph input names (kepler.json or default)
    char in_mask[64];
    char in_sid[64];
    char out_name[64];              // waveform output name
    long long ram_mb;               // weights, as reported to the slot registry
    // Streaming split: the trailing run of local operators is a convolutional
    // decoder. It is fed from the values on its incoming edges, so the text /
    // flow prefix runs once and the decoder can run on latent chunks. The
    // split comes from the graph shape, not from node names or a backend.
    int split_cut;                  // first node of the suffix, or -1
    char *split_in[TTS_SPLIT_MAX];  // suffix boundary names
    int split_n;
    size_t dev_base;                // ONNX device pool before this engine ran
    long long vram_peak_mb;         // measured high-water for slot accounting
};

// ---- path discovery -------------------------------------------------------

// The default voice lives in tts/ru_vits (utrobinmv's Russian VITS). An
// older MMS install in tts/mms_rus keeps working, so upgrading the engine
// does not break a setup that only has the previous model on disk.
static const char *default_path(const char *leaf) {
    static char buf[512];
    const char *home = getenv("HOME");
    if (!home) return NULL;
    static const char *const dirs[] = { "ru_vits", "mms_rus" };
    for (size_t i = 0; i < sizeof dirs / sizeof dirs[0]; i++) {
        char probe[512];
        snprintf(probe, sizeof probe,
                 "%s/.local/share/kepler/tts/%s/model.onnx", home, dirs[i]);
        struct stat st;
        if (stat(probe, &st)) continue;
        snprintf(buf, sizeof buf,
                 "%s/.local/share/kepler/tts/%s/%s", home, dirs[i], leaf);
        return buf;
    }
    return NULL;
}

const char *tts_default_model(void) {
    const char *e = getenv("KEPLER_TTS_ONNX");
    if (e && *e) return e;
    return default_path("model.onnx");
}

const char *tts_default_vocab(void) {
    const char *e = getenv("KEPLER_TTS_VOCAB");
    if (e && *e) return e;
    return default_path("vocab.json");
}

const char *tts_default_config(void) {
    const char *e = getenv("KEPLER_TTS_CONFIG");
    if (e && *e) return e;
    return default_path("config.json");
}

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

static char *read_text(const char *path, size_t *size, char *err, size_t cap) {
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

static int vocab_load(const char *path, TtsVocab *v, char *err, size_t cap) {
    size_t sz = 0;
    char *buf = read_text(path, &sz, err, cap);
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

static void vocab_free(TtsVocab *v) {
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
static int vocab_is_mms(const TtsVocab *v) {
    // "ч" as id 0 is the MMS filler; a "+" stress mark means a grapheme
    // export. Vocabularies with neither (the unit-test fixture) follow MMS.
    return vocab_find(v, "ч") == 0 || vocab_find(v, "+") < 0;
}

static int text_to_ids(const TtsVocab *v, const char *text, int mms,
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

int tts_tokenize(const char *vocab, const char *text,
                 int64_t **ids, size_t *n, char *err, size_t cap) {
    TtsVocab v = {0};
    const char *vp = vocab ? vocab : tts_default_vocab();
    if (!vp) { snprintf(err, cap, "tts: no vocabulary (set KEPLER_TTS_VOCAB)"); return -1; }
    if (vocab_load(vp, &v, err, cap)) return -1;
    int rc = text_to_ids(&v, text, vocab_is_mms(&v), ids, n, err, cap);
    vocab_free(&v);
    return rc;
}

// ---- config ---------------------------------------------------------------

static int config_rate(const char *path) {
    size_t sz = 0;
    char err[128];
    char *buf = read_text(path, &sz, err, sizeof err);
    if (!buf) return TTS_RATE_DEFAULT;
    const char *p = strstr(buf, "\"sampling_rate\"");
    int rate = TTS_RATE_DEFAULT;
    if (p) {
        p = strchr(p, ':');
        if (p) {
            long v = strtol(p + 1, NULL, 10);
            if (v >= 8000 && v <= 96000) rate = (int)v;
        }
    }
    free(buf);
    return rate;
}

// ---- model helpers --------------------------------------------------------

static int has_value(const OnnxValue *v, int n, const char *name) {
    for (int i = 0; i < n; i++)
        if (v[i].name && !strcmp(v[i].name, name)) return 1;
    return 0;
}

// Derive a sibling path ("<dir>/<file>") from a model path.
static void sibling(const char *model, const char *file, char *out, size_t cap) {
    const char *slash = strrchr(model, '/');
    if (!slash) { snprintf(out, cap, "%s", file); return; }
    size_t d = (size_t)(slash - model) + 1;
    if (d >= cap) d = cap - 1;
    memcpy(out, model, d);
    snprintf(out + d, cap - d, "%s", file);
}

// ---- streaming split ------------------------------------------------------

// Operators whose output at a time step depends only on a bounded window of
// their inputs. A trailing run of these is a convolutional decoder (HiFi-GAN
// and its variants): it can be run on latent chunks with overlap and produces
// the same waveform as a single full-length run. Anything with a global
// reduction, shape-dependent broadcast or data-dependent indexing stops the
// scan; the split then starts after that node.
static int stream_local_op(const char *op) {
    static const char *const ops[] = {
        "Conv", "ConvTranspose", "LeakyRelu", "Relu", "Add", "Mul", "Div",
        "Sub", "Tanh", "Sigmoid", "Constant", "Squeeze", "Unsqueeze",
        "Identity"
    };
    if (!op) return 0;
    for (size_t i = 0; i < sizeof ops / sizeof ops[0]; i++)
        if (!strcmp(op, ops[i])) return 1;
    return 0;
}

static int tts_find_split(const OnnxModel *m) {
    int cut = m->n_nodes;
    while (cut > 0 && stream_local_op(m->nodes[cut - 1].op_type)) cut--;
    if (cut <= 0 || m->n_nodes - cut < 4) return -1;
    int has_conv = 0;
    for (int i = cut; i < m->n_nodes; i++) {
        const char *op = m->nodes[i].op_type;
        if (op && (!strcmp(op, "Conv") || !strcmp(op, "ConvTranspose"))) {
            has_conv = 1;
            break;
        }
    }
    return has_conv ? cut : -1;
}

static int tts_produced_in_suffix(const OnnxModel *m, int cut, const char *name) {
    for (int i = cut; i < m->n_nodes; i++)
        for (int j = 0; j < m->nodes[i].n_outputs; j++)
            if (m->nodes[i].outputs[j] && !strcmp(m->nodes[i].outputs[j], name))
                return 1;
    return 0;
}

static int tts_collect_split_inputs(TtsEngine *t, int cut) {
    t->split_n = 0;
    for (int i = cut; i < t->model->n_nodes; i++) {
        const OnnxNode *n = &t->model->nodes[i];
        for (int j = 0; j < n->n_inputs; j++) {
            const char *in = n->inputs[j];
            if (!in || !*in) continue;
            if (onnx_initializer(t->model, in)) continue;
            if (tts_produced_in_suffix(t->model, cut, in)) continue;
            int seen = 0;
            for (int k = 0; k < t->split_n; k++)
                if (!strcmp(t->split_in[k], in)) { seen = 1; break; }
            if (seen) continue;
            if (t->split_n >= TTS_SPLIT_MAX) return -1;
            t->split_in[t->split_n] = strdup(in);
            if (!t->split_in[t->split_n]) return -1;
            t->split_n++;
        }
    }
    return t->split_n > 0 ? 0 : -1;
}

typedef struct {
    char *name;
    int dtype, ndim;
    int64_t dim[8];
    size_t nelem, esz;
    void *data;
} TtsBound;

typedef struct {
    float *pcm;
    size_t n, cap;
    int fail;
} TtsCollect;

static int tts_collect_cb(void *ctx, const float *pcm, size_t n) {
    TtsCollect *c = ctx;
    if (n > c->cap - c->n) {
        size_t cap = c->cap ? c->cap : 4096;
        while (cap < c->n + n) cap *= 2;
        float *p = realloc(c->pcm, cap * sizeof *p);
        if (!p) { c->fail = 1; return -1; }
        c->pcm = p;
        c->cap = cap;
    }
    memcpy(c->pcm + c->n, pcm, n * sizeof *pcm);
    c->n += n;
    return 0;
}

static int tts_env_int(const char *name, int def, int lo, int hi) {
    const char *v = getenv(name);
    if (!v || !*v) return def;
    char *end = NULL;
    long x = strtol(v, &end, 10);
    if (!end || *end || x < lo || x > hi) return def;
    return (int)x;
}

static double tts_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

// ---- engine ---------------------------------------------------------------

TtsEngine *tts_open(const char *model, const char *vocab, const char *config,
                    char *err, size_t cap) {
    double t_load0 = kllm_now_ms();
    KeplerManifest mf;
    memset(&mf, 0, sizeof mf);
    TtsEngine *t = calloc(1, sizeof *t);
    if (!t) { snprintf(err, cap, "tts: out of memory"); return NULL; }
    t->rate = TTS_RATE_DEFAULT;

    char mpath[512];
    const char *m = model ? model : tts_default_model();
    if (!m) { snprintf(err, cap, "tts: no model (set KEPLER_TTS_ONNX)"); goto bad; }
    struct stat st;
    int isdir = stat(m, &st) == 0 && S_ISDIR(st.st_mode);

    // Read kepler.json before touching the graph: it can name the graph file
    // and says which pipeline the directory belongs to.
    char mpath2[512], mferr[256];
    const char *mfp = getenv("KEPLER_TTS_MANIFEST");
    if (!mfp || !*mfp) {
        if (isdir) snprintf(mpath2, sizeof mpath2, "%s/kepler.json", m);
        else sibling(m, "kepler.json", mpath2, sizeof mpath2);
        mfp = mpath2;
    }
    if (manifest_load(&mf, mfp, mferr, sizeof mferr) < 0) {
        snprintf(err, cap, "%s", mferr);
        goto bad;
    }
    const char *kind = manifest_get(&mf, "kind");
    if (kind && *kind && strcmp(kind, "tts")) {
        snprintf(err, cap, "tts: %s: manifest kind '%s', expected 'tts'", mfp, kind);
        goto bad;
    }
    const char *fam = manifest_get(&mf, "family");
    if (fam && *fam && !kllm_family_find("tts", fam))
        fprintf(stderr, "[tts] unknown family '%s'; tools/model_info --list "
                        "shows the supported ones\n", fam);
    if (isdir) {
        const char *graph = manifest_get(&mf, "graph");
        if (graph && *graph) {
            snprintf(mpath, sizeof mpath, "%s/%s", m, graph);
        } else {
            snprintf(mpath, sizeof mpath, "%s/model.onnx", m);
            if (stat(mpath, &st) != 0)
                snprintf(mpath, sizeof mpath, "%s/model_zero.onnx", m);
        }
        m = mpath;
    }
    if (stat(m, &st) != 0) { snprintf(err, cap, "tts: no model at %s", m); goto bad; }

    char vpath[512], cpath[512];
    const char *v = vocab;
    if (!v) v = getenv("KEPLER_TTS_VOCAB");
    if (!v || !*v) { sibling(m, "vocab.json", vpath, sizeof vpath); v = vpath; }
    const char *c = config;
    if (!c) c = getenv("KEPLER_TTS_CONFIG");
    if (!c || !*c) { sibling(m, "config.json", cpath, sizeof cpath); c = cpath; }

    t->model = onnx_load(m, err, cap);
    if (!t->model) goto bad;
    t->exec = ox_create(t->model, err, cap);
    if (!t->exec) goto bad;
    // KEPLER_TTS_GPU=1 offloads the graph; =0 forces CPU; unset follows the
    // executor default (KEPLER_ONNX_GPU).
    const char *ge = getenv("KEPLER_TTS_GPU");
    if (ge && strcmp(ge, "0") != 0) {
        if (ox_set_gpu(t->exec, 1, err, cap)) goto bad;
        fprintf(stderr, "[tts] gpu backend: %s\n", ox_backend_name(t->exec));
    } else if (ge) {
        ox_set_gpu(t->exec, 0, err, cap);
    }
    ox_track_peak(t->exec, 1);
    t->dev_base = og_dev_bytes();
    if (vocab_load(v, &t->vocab, err, cap)) goto bad;
    t->mms = vocab_is_mms(&t->vocab);
    if (stat(c, &st) == 0) t->rate = config_rate(c);

    // kepler.json names the edges of the graph. Historical exports used
    // input_ids/attention_mask/sid, so those remain the defaults; a new
    // checkpoint only needs a manifest when it differs.
    const char *v_ = manifest_get(&mf, "text_input");
    snprintf(t->in_ids, sizeof t->in_ids, "%s", v_ && *v_ ? v_ : "input_ids");
    v_ = manifest_get(&mf, "mask_input");
    snprintf(t->in_mask, sizeof t->in_mask, "%s",
             v_ && *v_ ? v_ : "attention_mask");
    v_ = manifest_get(&mf, "sid_input");
    snprintf(t->in_sid, sizeof t->in_sid, "%s", v_ && *v_ ? v_ : "sid");
    t->rate = manifest_int(&mf, "rate", t->rate);
    v_ = manifest_get(&mf, "text_profile");
    if (v_ && !strcmp(v_, "mms")) t->mms = 1;
    else if (v_ && !strcmp(v_, "grapheme")) t->mms = 0;

    if (!has_value(t->model->inputs, t->model->n_inputs, t->in_ids) ||
        !has_value(t->model->inputs, t->model->n_inputs, t->in_mask)) {
        snprintf(err, cap, "tts: graph has no '%s'/'%s' inputs; this model "
                           "needs a kepler.json naming its edges",
                 t->in_ids, t->in_mask);
        goto bad;
    }
    // Multi-speaker grapheme exports (utrobinmv ru voices) take a speaker id.
    t->has_sid = has_value(t->model->inputs, t->model->n_inputs, t->in_sid);
    t->sid = manifest_int(&mf, "speaker", 0);
    const char *sp = getenv("KEPLER_TTS_SPEAKER");
    if (sp && *sp) t->sid = strtol(sp, NULL, 10);
    // MMS exports call the waveform "waveform", the transformers.js-style
    // grapheme exports call it "output".
    v_ = manifest_get(&mf, "audio_output");
    if (v_ && *v_ && has_value(t->model->outputs, t->model->n_outputs, v_))
        snprintf(t->out_name, sizeof t->out_name, "%s", v_);
    else if (has_value(t->model->outputs, t->model->n_outputs, "waveform"))
        snprintf(t->out_name, sizeof t->out_name, "waveform");
    else if (has_value(t->model->outputs, t->model->n_outputs, "output"))
        snprintf(t->out_name, sizeof t->out_name, "output");
    else {
        snprintf(err, cap, "tts: graph has no waveform output; this model "
                           "needs a kepler.json naming its edges");
        goto bad;
    }
    // The names are copied; the manifest itself is no longer needed.
    manifest_free(&mf);
    t->split_cut = tts_find_split(t->model);
    if (t->split_cut > 0 && tts_collect_split_inputs(t, t->split_cut)) {
        for (int i = 0; i < t->split_n; i++) free(t->split_in[i]);
        t->split_n = 0;
        t->split_cut = -1;
    }
    if (getenv("TTS_TIMING") && t->split_cut > 0)
        fprintf(stderr, "[tts] stream split at node %d/%d, %d boundary value(s)\n",
                t->split_cut, t->model->n_nodes, t->split_n);
    {
        Slot s;
        memset(&s, 0, sizeof s);
        snprintf(s.modality, sizeof s.modality, "tts");
        snprintf(s.file, sizeof s.file, "%s", m);
        snprintf(s.backend, sizeof s.backend, "%s",
                 ox_backend_name(t->exec) ? "gpu" : "cpu");
        snprintf(s.caps, sizeof s.caps, "speech");
        s.weights_mb = slot_file_mb(m);
        s.ram_mb = s.weights_mb;
        s.load_ms = (long long)(kllm_dt_ms(t_load0) + 0.5);
        t->ram_mb = s.ram_mb;
        char serr[128];
        if (slot_register(&s, serr, sizeof serr) == 0)
            snprintf(t->slot_id, sizeof t->slot_id, "%s", s.id);
    }
    return t;
bad:
    manifest_free(&mf);
    tts_close(t);
    return NULL;
}

void tts_close(TtsEngine *t) {
    if (!t) return;
    slot_unregister(t->slot_id);
    for (int i = 0; i < t->split_n; i++) free(t->split_in[i]);
    vocab_free(&t->vocab);
    ox_free(t->exec);
    onnx_free(t->model);
    free(t);
}

int tts_ready(const TtsEngine *t) {
    return t && t->exec && t->vocab.n > 0;
}

long long tts_ram_mb(const TtsEngine *t) { return t ? t->ram_mb : 0; }

long long tts_vram_mb(const TtsEngine *t) {
    if (!t || !t->exec) return 0;
    long long mb = t->vram_peak_mb;
    size_t bytes = ox_dev_bytes(t->exec);
    long long live = (long long)((bytes + ((1ull << 20) - 1)) >> 20);
    return mb > live ? mb : live;
}

int tts_rate(const TtsEngine *t) {
    return t && t->rate > 0 ? t->rate : TTS_RATE_DEFAULT;
}

static int tts_run_full(TtsEngine *t, TtsChunkFn cb, void *ctx,
                        int *stopped, char *err, size_t cap) {
    ox_set_range(t->exec, 0, ox_node_count(t->exec));
    if (ox_run(t->exec, err, cap)) return -1;
    const OtTensor *w = ox_get(t->exec, t->out_name);
    if (!w || w->dtype != ONNX_FLOAT || !w->nelem) {
        snprintf(err, cap, "tts: no waveform output");
        return -1;
    }
    if (cb && cb(ctx, w->data, w->nelem)) *stopped = 1;
    return 0;
}

int tts_synthesize_stream(TtsEngine *t, const char *text,
                          TtsChunkFn cb, void *ctx, char *err, size_t cap) {
    if (!tts_ready(t)) { snprintf(err, cap, "tts: engine is not ready"); return -1; }
    int64_t *ids = NULL, *mask = NULL;
    size_t count = 0;
    TtsBound bd[TTS_SPLIT_MAX];
    memset(bd, 0, sizeof bd);
    int stream_used = 0, stopped = 0, rc = -1;
    int chunks = 0;
    size_t nout = 0;
    double t_bind = 0, t_prefix = 0, t_decode = 0, t_first = -1, t_full = 0;

    if (text_to_ids(&t->vocab, text, t->mms, &ids, &count, err, cap)) return -1;
    // The grapheme ru voice was trained on sentences: below roughly six
    // characters it returns near-silence or clips the onset ("Да." is
    // silent, "Понял." loses its first consonant). The reference runtime
    // behaves the same way, so the caller has to supply context.
    if (!t->mms && count < 12)
        fprintf(stderr, "tts: very short text (%zu tokens): the voice may "
                        "silence or clip it\n", count);
    mask = malloc(count * sizeof *mask);
    if (!mask) {
        free(ids);
        snprintf(err, cap, "tts: out of memory");
        return -1;
    }
    for (size_t i = 0; i < count; i++) mask[i] = 1;

    int64_t dims[2] = { 1, (int64_t)count };
    int64_t sidv[1] = { (int64_t)t->sid };
    int64_t sid_dims[1] = { 1 };
    double t_bind0 = getenv("TTS_TIMING") ? tts_now_ms() : 0;
    if (ox_set_input(t->exec, t->in_ids, ONNX_INT64, dims, 2, ids) ||
        ox_set_input(t->exec, t->in_mask, ONNX_INT64, dims, 2, mask) ||
        (t->has_sid &&
         ox_set_input(t->exec, t->in_sid, ONNX_INT64, sid_dims, 1, sidv))) {
        snprintf(err, cap, "tts: cannot bind graph inputs");
        goto done;
    }
    t_bind = getenv("TTS_TIMING") ? tts_now_ms() - t_bind0 : 0;
    ox_reset_peak(t->exec);
    og_dev_peak_reset();

    if (t->split_cut <= 0) {
        double tf = getenv("TTS_TIMING") ? tts_now_ms() : 0;
        rc = tts_run_full(t, cb, ctx, &stopped, err, cap);
        if (getenv("TTS_TIMING")) t_full = tts_now_ms() - tf;
        goto done;
    }

    // Pin the boundary values before the prefix run so they survive its
    // liveness sweep. The prefix (text encoder + flow) then runs once.
    for (int i = 0; i < t->split_n; i++)
        if (ox_pin(t->exec, t->split_in[i])) {
            snprintf(err, cap, "tts: cannot pin streaming boundary");
            goto done;
        }
    stream_used = 1;
    double t0 = getenv("TTS_TIMING") ? tts_now_ms() : 0;
    ox_set_range(t->exec, 0, t->split_cut);
    if (ox_run(t->exec, err, cap)) goto done;
    t_prefix = getenv("TTS_TIMING") ? tts_now_ms() - t0 : 0;

    int tv[TTS_SPLIT_MAX], ntv = 0;
    int64_t T = 0;
    for (int i = 0; i < t->split_n; i++) {
        const OtTensor *bt = ox_get(t->exec, t->split_in[i]);
        if (!bt) {
            snprintf(err, cap, "tts: missing streaming boundary '%s'",
                     t->split_in[i]);
            goto done;
        }
        bd[i].name = t->split_in[i];
        bd[i].dtype = bt->dtype;
        bd[i].ndim = bt->ndim;
        bd[i].nelem = bt->nelem;
        bd[i].esz = onnx_dtype_size(bt->dtype);
        for (int d = 0; d < bt->ndim; d++) bd[i].dim[d] = bt->dim[d];
        bd[i].data = malloc(bt->nelem * bd[i].esz);
        if (!bd[i].data) {
            snprintf(err, cap, "tts: out of memory");
            goto done;
        }
        memcpy(bd[i].data, bt->data, bt->nelem * bd[i].esz);
        if (getenv("TTS_TIMING")) {
            fprintf(stderr, "[tts] boundary %s dtype %s dims", bd[i].name,
                    onnx_dtype_name(bt->dtype));
            for (int d = 0; d < bt->ndim; d++)
                fprintf(stderr, " %lld", (long long)bt->dim[d]);
            fprintf(stderr, "\n");
        }
        if (bt->dtype == ONNX_FLOAT && bt->ndim >= 2 &&
            bt->dim[bt->ndim - 1] > 1) {
            int64_t len = bt->dim[bt->ndim - 1];
            if (T && T != len) {
                snprintf(err, cap, "tts: streaming boundaries disagree on length");
                goto done;
            }
            T = len;
            tv[ntv++] = i;
        }
    }
    if (!ntv) {
        // A graph whose suffix has no time-varying edge is not a decoder we
        // can chunk. Fall back to one full run and stream its result.
        for (int i = 0; i < t->split_n; i++) ox_unbind(t->exec, t->split_in[i]);
        ox_unpin_all(t->exec);
        if (ox_set_input(t->exec, t->in_ids, ONNX_INT64, dims, 2, ids) ||
            ox_set_input(t->exec, t->in_mask, ONNX_INT64, dims, 2, mask) ||
            (t->has_sid &&
             ox_set_input(t->exec, t->in_sid, ONNX_INT64, sid_dims, 1, sidv))) {
            snprintf(err, cap, "tts: cannot rebind graph inputs");
            goto done;
        }
        t->split_cut = -1;
        double tf = getenv("TTS_TIMING") ? tts_now_ms() : 0;
        rc = tts_run_full(t, cb, ctx, &stopped, err, cap);
        if (getenv("TTS_TIMING")) t_full = tts_now_ms() - tf;
        goto done;
    }
    if (T <= 0) {
        snprintf(err, cap, "tts: streaming boundary has no time axis");
        goto done;
    }
    // Drop the full-length boundary copies on the device; each chunk is fed
    // from the host copies below.
    for (int i = 0; i < t->split_n; i++) ox_unbind(t->exec, t->split_in[i]);
    for (int i = 0; i < t->split_n; i++) {
        int is_tv = 0;
        for (int k = 0; k < ntv; k++) if (tv[k] == i) is_tv = 1;
        if (is_tv) continue;
        if (ox_set_input(t->exec, bd[i].name, bd[i].dtype, bd[i].dim,
                         bd[i].ndim, bd[i].data)) {
            snprintf(err, cap, "tts: cannot bind streaming boundary");
            goto done;
        }
    }

    int chunk = tts_env_int("KEPLER_TTS_CHUNK", 128, 4, 4096);
    int overlap = tts_env_int("KEPLER_TTS_OVERLAP", 16, 4, 1024);
    int first_chunk = tts_env_int("KEPLER_TTS_FIRST_CHUNK", 96, 4, chunk);
    if (overlap > chunk) overlap = chunk;
    if (first_chunk > chunk) first_chunk = chunk;

    ox_set_range(t->exec, t->split_cut, ox_node_count(t->exec));
    size_t hop = 0;
    for (int64_t a = 0; a < T; ) {
        int cs = (a == 0 && T > chunk) ? first_chunk : chunk;
        int64_t e = a + cs < T ? a + cs : T;
        int64_t a0 = a > overlap ? a - overlap : 0;
        int64_t e0 = e + overlap < T ? e + overlap : T;
        int64_t len = e0 - a0;
        for (int k = 0; k < ntv; k++) {
            int i = tv[k];
            int64_t lead = bd[i].nelem / T;
            size_t bytes = (size_t)lead * (size_t)len * bd[i].esz;
            char *packed = malloc(bytes ? bytes : 1);
            if (!packed) {
                snprintf(err, cap, "tts: out of memory");
                goto done;
            }
            for (int64_t l = 0; l < lead; l++)
                memcpy(packed + (size_t)l * (size_t)len * bd[i].esz,
                       (char *)bd[i].data +
                           ((size_t)l * (size_t)T + (size_t)a0) * bd[i].esz,
                       (size_t)len * bd[i].esz);
            int64_t zdim[8];
            memcpy(zdim, bd[i].dim, sizeof zdim);
            zdim[bd[i].ndim - 1] = len;
            int setrc = ox_set_input(t->exec, bd[i].name, bd[i].dtype, zdim,
                                     bd[i].ndim, packed);
            free(packed);
            if (setrc) {
                snprintf(err, cap, "tts: cannot bind chunk boundary");
                goto done;
            }
        }
        double tc = getenv("TTS_TIMING") ? tts_now_ms() : 0;
        if (ox_run(t->exec, err, cap)) goto done;
        if (getenv("TTS_TIMING")) t_decode += tts_now_ms() - tc;
        chunks++;
        const OtTensor *w = ox_get(t->exec, t->out_name);
        if (!w || w->dtype != ONNX_FLOAT || !w->nelem) {
            snprintf(err, cap, "tts: no waveform output");
            goto done;
        }
        if (!hop) {
            if ((size_t)len == 0 || w->nelem % (size_t)len) {
                snprintf(err, cap, "tts: decoder output is not a whole hop grid");
                goto done;
            }
            hop = w->nelem / (size_t)len;
        }
        size_t off = (size_t)(a - a0) * hop;
        size_t want = (size_t)(e - a) * hop;
        if (off > w->nelem) off = w->nelem;
        if (want > w->nelem - off) want = w->nelem - off;
        if (want && cb && cb(ctx, (const float *)w->data + off, want)) {
            stopped = 1;
            break;
        }
        nout += want;
        if (t_first < 0 && getenv("TTS_TIMING")) t_first = tts_now_ms() - t0;
        a = e;
    }
    rc = 0;

done:
    for (int i = 0; i < t->split_n; i++) free(bd[i].data);
    if (stream_used) {
        for (int i = 0; i < t->split_n; i++) ox_unbind(t->exec, t->split_in[i]);
        ox_unbind(t->exec, t->out_name);
        ox_unpin_all(t->exec);
        ox_set_range(t->exec, 0, ox_node_count(t->exec));
    }
    {
        // The executor reports live tensors; the backend pool keeps freed
        // blocks resident for reuse, so account for the reserved high-water
        // above what the shared ONNX pool held before this engine opened.
        size_t live = ox_dev_peak(t->exec);
        size_t g = og_dev_peak_bytes();
        size_t used = g > t->dev_base ? g - t->dev_base : 0;
        if (live > used) used = live;
        long long mb = (long long)((used + ((1ull << 20) - 1)) >> 20);
        if (mb > t->vram_peak_mb) t->vram_peak_mb = mb;
    }
    if (getenv("TTS_TIMING")) {
        if (stream_used)
            fprintf(stderr, "[tts_t] bind %.3f s, prefix %.3f s, %d chunk(s), "
                            "decode %.3f s, %zu samples, first audio %.3f s, "
                            "vram %lld MB%s\n",
                    t_bind / 1e3, t_prefix / 1e3, chunks, t_decode / 1e3, nout,
                    t_first < 0 ? 0.0 : t_first / 1e3, tts_vram_mb(t),
                    rc < 0 ? ", failed" : stopped ? ", stopped" : "");
        else
            fprintf(stderr, "[tts_t] bind %.3f s, run %.3f s, %zu samples, "
                            "vram %lld MB%s\n",
                    t_bind / 1e3, t_full / 1e3, nout, tts_vram_mb(t),
                    rc < 0 ? ", failed" : stopped ? ", stopped" : "");
    }
    free(ids);
    free(mask);
    return stopped ? 1 : rc;
}

int tts_synthesize(TtsEngine *t, const char *text,
                   float **pcm, size_t *n, char *err, size_t cap) {
    if (!pcm || !n) { snprintf(err, cap, "tts: bad output pointer"); return -1; }
    *pcm = NULL;
    *n = 0;
    TtsCollect c = {0};
    int rc = tts_synthesize_stream(t, text, tts_collect_cb, &c, err, cap);
    if (rc < 0 || c.fail) {
        if (c.fail) snprintf(err, cap, "tts: out of memory");
        free(c.pcm);
        return -1;
    }
    *pcm = c.pcm;
    *n = c.n;
    return 0;
}
