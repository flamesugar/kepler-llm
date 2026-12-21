// tts_silero_text.c — text frontend for Silero TTS v5.6 Russian.
//
// Loads silero_ru.json (symbol table, speakers, exceptions, homographs), the
// n-gram dictionary extracted from accentor.pt and the tiny MLP from
// ngram_core.onnx. Every word gets a stress mark ("+" before the stressed
// vowel), exceptions/homographs are taken from the pack, and unknown words
// are accented by the n-gram model. Sentence type is encoded into type_ids
// and *word* markup (one to three asterisks) into focus strength 1..3.
#include "tts_silero.h"
#include "tts_internal.h"
#include "onnx.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FE_SYM_CP       65536
#define FE_MAX_SPEAKERS 16
#define FE_MAX_LAYERS   4
#define FE_MAX_MLP      256
#define FE_MAX_TOKENS   4096
#define FE_EMB_DIM      16
#define FE_HOMO_VARIANTS 4

typedef struct {
    char *word;
    int stress;
    int yo;
} FeExc;

typedef struct {
    char *word;
    char *v[FE_HOMO_VARIANTS];
    int n;
} FeHomo;

typedef struct {
    const char *key;
    int id;
} FeNgram;

typedef struct {
    char *name;
    int id;
} FeSpeaker;

typedef struct {
    int n;
    float *w[FE_MAX_LAYERS];
    float *b[FE_MAX_LAYERS];
    int din[FE_MAX_LAYERS];
    int dout[FE_MAX_LAYERS];
} FeMlp;

struct SileroFrontend {
    int32_t *s2i;                         // codepoint -> symbol id, or -1
    int sos_id, eos_id, space_id, unknown_id;
    int type_st, type_wh, type_gen, type_alt, type_tag, type_excl;
    FeExc *exc;
    int nexc;
    FeHomo *hom;
    int nhom;
    FeSpeaker spk[FE_MAX_SPEAKERS];
    int nspk;
    char *ng_buf;
    FeNgram *ng;
    int nng;
    float *emb;
    int emb_rows, emb_dim;
    FeMlp stress_mlp, yo_mlp;
};

// ---- growable buffers / UTF-8 --------------------------------------------

typedef struct {
    char *p;
    size_t n, cap;
} FeBuf;

static int buf_need(FeBuf *b, size_t add) {
    if (add > SIZE_MAX - b->n - 1) return -1;
    size_t need = b->n + add + 1;
    if (need <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < need) cap *= 2;
    char *np = realloc(b->p, cap);
    if (!np) return -1;
    b->p = np;
    b->cap = cap;
    return 0;
}

static int buf_byte(FeBuf *b, char c) {
    if (buf_need(b, 1)) return -1;
    b->p[b->n++] = c;
    b->p[b->n] = 0;
    return 0;
}

static int buf_cp(FeBuf *b, uint32_t cp) {
    char tmp[4];
    int n = tts_utf8_encode(cp, tmp);
    if (buf_need(b, (size_t)n)) return -1;
    memcpy(b->p + b->n, tmp, (size_t)n);
    b->n += (size_t)n;
    b->p[b->n] = 0;
    return 0;
}

static uint32_t *decode_cps(const char *s, size_t slen, size_t *outn) {
    uint32_t *cps = malloc((slen + 1) * sizeof *cps);
    if (!cps) return NULL;
    size_t n = 0, off = 0;
    while (off < slen) {
        uint32_t cp;
        int used = 0;
        if (tts_utf8_decode(s + off, slen - off, &cp, &used)) {
            free(cps);
            return NULL;
        }
        off += (size_t)used;
        cps[n++] = cp;
    }
    *outn = n;
    return cps;
}

static int is_word_letter(uint32_t cp) {
    return (cp >= 0x0430 && cp <= 0x044F) || cp == 0x0451;
}

static int is_terminal(uint32_t cp) {
    return cp == '.' || cp == '!' || cp == '?' || cp == 0x2026;
}

static void cps_utf8(const uint32_t *cps, size_t n, char *out, size_t cap) {
    size_t o = 0;
    for (size_t i = 0; i < n && o + 1 < cap; i++) {
        char tmp[4];
        int k = tts_utf8_encode(cps[i], tmp);
        if (o + (size_t)k + 1 > cap) break;
        memcpy(out + o, tmp, (size_t)k);
        o += (size_t)k;
    }
    out[o] = 0;
}

// ---- minimal JSON reader --------------------------------------------------

typedef struct {
    const char *p, *end;
    int bad;
} Json;

static void j_ws(Json *j) {
    while (j->p < j->end &&
           (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r'))
        j->p++;
}

static int hex4(const char *p, unsigned *v) {
    unsigned x = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        x <<= 4;
        if (c >= '0' && c <= '9') x |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') x |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') x |= (unsigned)(c - 'A' + 10);
        else return -1;
    }
    *v = x;
    return 0;
}

static char *j_string(Json *j) {
    if (j->bad) return NULL;
    j_ws(j);
    if (j->p >= j->end || *j->p != '"') { j->bad = 1; return NULL; }
    j->p++;
    FeBuf b = {0};
    if (buf_need(&b, 0)) { j->bad = 1; return NULL; }
    b.p[0] = 0;
    while (j->p < j->end) {
        unsigned char c = (unsigned char)*j->p++;
        if (c == '"') return b.p;
        if (c == '\\') {
            if (j->p >= j->end) { free(b.p); j->bad = 1; return NULL; }
            char e = *j->p++;
            switch (e) {
            case '"': case '\\': case '/': c = (unsigned char)e; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            case 'n': c = '\n'; break;
            case 'r': c = '\r'; break;
            case 't': c = '\t'; break;
            case 'u': {
                if (j->end - j->p < 4) { free(b.p); j->bad = 1; return NULL; }
                unsigned u = 0;
                if (hex4(j->p, &u)) { free(b.p); j->bad = 1; return NULL; }
                j->p += 4;
                if (u >= 0xD800 && u <= 0xDBFF) {
                    if (j->end - j->p < 6 || j->p[0] != '\\' ||
                        j->p[1] != 'u') { free(b.p); j->bad = 1; return NULL; }
                    unsigned lo = 0;
                    if (hex4(j->p + 2, &lo) || lo < 0xDC00 || lo > 0xDFFF) {
                        free(b.p); j->bad = 1; return NULL;
                    }
                    j->p += 6;
                    u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                }
                if (buf_cp(&b, u)) { free(b.p); j->bad = 1; return NULL; }
                continue;
            }
            default: free(b.p); j->bad = 1; return NULL;
            }
        }
        if (buf_byte(&b, (char)c)) { free(b.p); j->bad = 1; return NULL; }
    }
    free(b.p);
    j->bad = 1;
    return NULL;
}

static int j_number(Json *j, long long *out) {
    if (j->bad) return -1;
    j_ws(j);
    char *end = NULL;
    errno = 0;
    long long v = strtoll(j->p, &end, 10);
    if (end == j->p || errno) return -1;
    if (end > j->end) end = (char *)j->end;
    j->p = end;
    if (out) *out = v;
    return 0;
}

static int j_skip_value(Json *j, int depth) {
    if (j->bad || depth > 64) { j->bad = 1; return -1; }
    j_ws(j);
    if (j->p >= j->end) { j->bad = 1; return -1; }
    char c = *j->p;
    if (c == '"') {
        char *s = j_string(j);
        free(s);
        return j->bad ? -1 : 0;
    }
    if (c == '{') {
        j->p++;
        j_ws(j);
        if (j->p < j->end && *j->p == '}') { j->p++; return 0; }
        for (;;) {
            char *k = j_string(j);
            if (!k) return -1;
            free(k);
            j_ws(j);
            if (j->p >= j->end || *j->p != ':') { j->bad = 1; return -1; }
            j->p++;
            if (j_skip_value(j, depth + 1)) return -1;
            j_ws(j);
            if (j->p < j->end && *j->p == ',') { j->p++; continue; }
            if (j->p < j->end && *j->p == '}') { j->p++; return 0; }
            j->bad = 1;
            return -1;
        }
    }
    if (c == '[') {
        j->p++;
        j_ws(j);
        if (j->p < j->end && *j->p == ']') { j->p++; return 0; }
        for (;;) {
            if (j_skip_value(j, depth + 1)) return -1;
            j_ws(j);
            if (j->p < j->end && *j->p == ',') { j->p++; continue; }
            if (j->p < j->end && *j->p == ']') { j->p++; return 0; }
            j->bad = 1;
            return -1;
        }
    }
    if (!strncmp(j->p, "true", 4)) { j->p += 4; return 0; }
    if (!strncmp(j->p, "false", 5)) { j->p += 5; return 0; }
    if (!strncmp(j->p, "null", 4)) { j->p += 4; return 0; }
    {
        const char *q = j->p;
        if (q < j->end && (*q == '-' || *q == '+')) q++;
        while (q < j->end && (isdigit((unsigned char)*q) || *q == '.' ||
                              *q == 'e' || *q == 'E' || *q == '+' || *q == '-'))
            q++;
        if (q == j->p) { j->bad = 1; return -1; }
        j->p = q;
        return 0;
    }
}

// ---- dictionary comparisons ----------------------------------------------

static int cmp_exc(const void *a, const void *b) {
    return strcmp(((const FeExc *)a)->word, ((const FeExc *)b)->word);
}

static int cmp_hom(const void *a, const void *b) {
    return strcmp(((const FeHomo *)a)->word, ((const FeHomo *)b)->word);
}

static int cmp_ng(const void *a, const void *b) {
    return strcmp(((const FeNgram *)a)->key, ((const FeNgram *)b)->key);
}

static const FeExc *lookup_exc(const SileroFrontend *f, const char *word) {
    int lo = 0, hi = f->nexc - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        int c = strcmp(f->exc[mid].word, word);
        if (!c) return &f->exc[mid];
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

static const FeHomo *lookup_hom(const SileroFrontend *f, const char *word) {
    int lo = 0, hi = f->nhom - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        int c = strcmp(f->hom[mid].word, word);
        if (!c) return &f->hom[mid];
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

static const FeNgram *lookup_ng(const SileroFrontend *f, const char *key) {
    int lo = 0, hi = f->nng - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        int c = strcmp(f->ng[mid].key, key);
        if (!c) return &f->ng[mid];
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

// ---- ngram_core.onnx weight extraction ------------------------------------

static float *tensor_f32_copy(const OnnxTensor *t, int *d0, int *d1,
                              char *err, size_t cap) {
    if (!t || t->dtype != ONNX_FLOAT) {
        snprintf(err, cap, "silero: missing float initializer '%s'",
                 t && t->name ? t->name : "?");
        return NULL;
    }
    size_t elems = 1;
    for (int i = 0; i < t->n_dims; i++) {
        if (t->dims[i] < 0 || (size_t)t->dims[i] > SIZE_MAX / elems) {
            snprintf(err, cap, "silero: bad initializer shape");
            return NULL;
        }
        elems *= (size_t)t->dims[i];
    }
    float *p = malloc(elems ? elems * sizeof *p : 1);
    if (!p) { snprintf(err, cap, "tts: out of memory"); return NULL; }
    if (t->raw) {
        if (t->raw_bytes != elems * 4) {
            free(p);
            snprintf(err, cap, "silero: truncated initializer '%s'", t->name);
            return NULL;
        }
        memcpy(p, t->raw, elems * 4);
    } else if (t->f32 && t->n_f32 == elems) {
        memcpy(p, t->f32, elems * sizeof *p);
    } else {
        free(p);
        snprintf(err, cap, "silero: initializer '%s' has no float data",
                 t->name ? t->name : "?");
        return NULL;
    }
    if (d0) *d0 = t->n_dims >= 1 ? (int)t->dims[0] : 1;
    if (d1) *d1 = t->n_dims >= 2 ? (int)t->dims[1] : 1;
    return p;
}

static int load_mlp(const OnnxModel *m, const char *tag, FeMlp *mlp,
                    char *err, size_t cap) {
    memset(mlp, 0, sizeof *mlp);
    int nw = 0, nb = 0;
    for (int i = 0; i < m->n_nodes; i++) {
        const OnnxNode *n = &m->nodes[i];
        if (!n->name || !strstr(n->name, tag)) continue;
        if (!strcmp(n->op_type, "MatMul") && n->n_inputs >= 2) {
            if (nw >= FE_MAX_LAYERS) {
                snprintf(err, cap, "silero: too many MLP layers");
                return -1;
            }
            const OnnxTensor *t = onnx_initializer(m, n->inputs[1]);
            int a = 0, b = 0;
            float *w = tensor_f32_copy(t, &a, &b, err, cap);
            if (!w) return -1;
            mlp->w[nw] = w;
            mlp->din[nw] = a;
            mlp->dout[nw] = b;
            nw++;
        } else if (!strcmp(n->op_type, "Add") && n->n_inputs >= 1) {
            if (nb >= FE_MAX_LAYERS) {
                snprintf(err, cap, "silero: too many MLP biases");
                return -1;
            }
            const OnnxTensor *t = onnx_initializer(m, n->inputs[0]);
            int a = 0, b = 0;
            float *bv = tensor_f32_copy(t, &a, &b, err, cap);
            if (!bv) return -1;
            mlp->b[nb++] = bv;
        }
    }
    if (nw != FE_MAX_LAYERS || nb != FE_MAX_LAYERS) {
        snprintf(err, cap, "silero: unexpected MLP layout (%d/%d)", nw, nb);
        return -1;
    }
    for (int i = 0; i < FE_MAX_LAYERS; i++) {
        if (mlp->din[i] <= 0 || mlp->dout[i] <= 0 ||
            mlp->dout[i] > FE_MAX_MLP) {
            snprintf(err, cap, "silero: bad MLP dimensions");
            return -1;
        }
        if (i && mlp->din[i] != mlp->dout[i - 1]) {
            snprintf(err, cap, "silero: MLP layer dimensions disagree");
            return -1;
        }
        if (mlp->din[i] > FE_MAX_MLP) {
            snprintf(err, cap, "silero: MLP input too wide");
            return -1;
        }
    }
    if (mlp->din[0] != FE_EMB_DIM) {
        snprintf(err, cap, "silero: ngram embedding width %d, expected %d",
                 mlp->din[0], FE_EMB_DIM);
        return -1;
    }
    mlp->n = nw;
    return 0;
}

static int load_ngram_model(SileroFrontend *f, const char *path,
                            char *err, size_t cap) {
    OnnxModel *m = onnx_load(path, err, cap);
    if (!m) return -1;
    const OnnxTensor *emb = onnx_initializer(m, "emb.weight");
    int rows = 0, dim = 0;
    f->emb = tensor_f32_copy(emb, &rows, &dim, err, cap);
    if (!f->emb) { onnx_free(m); return -1; }
    f->emb_rows = rows;
    f->emb_dim = dim;
    if (dim != FE_EMB_DIM) {
        snprintf(err, cap, "silero: ngram embedding width %d, expected %d",
                 dim, FE_EMB_DIM);
        onnx_free(m);
        return -1;
    }
    int rc = load_mlp(m, "stress_clf", &f->stress_mlp, err, cap);
    if (!rc) rc = load_mlp(m, "yo_clf", &f->yo_mlp, err, cap);
    onnx_free(m);
    return rc;
}

// ---- load ngram dictionary ------------------------------------------------

static int load_ngrams(SileroFrontend *f, const char *path,
                       char *err, size_t cap) {
    size_t sz = 0;
    char *buf = tts_read_text(path, &sz, err, cap);
    if (!buf) return -1;
    int capn = 1024, n = 0;
    FeNgram *v = malloc((size_t)capn * sizeof *v);
    if (!v) { free(buf); snprintf(err, cap, "tts: out of memory"); return -1; }
    char *p = buf, *end = buf + sz;
    while (p < end) {
        char *nl = memchr(p, '\n', (size_t)(end - p));
        if (!nl) nl = end;
        char *nxt = nl < end ? nl + 1 : end;
        *nl = 0;
        char *tab = strchr(p, '\t');
        if (tab) {
            if (nl > p && nl[-1] == '\r') nl[-1] = 0;
            *tab = 0;
            int id = (int)strtol(tab + 1, NULL, 10);
            if (n == capn) {
                capn *= 2;
                FeNgram *nv = realloc(v, (size_t)capn * sizeof *nv);
                if (!nv) {
                    free(v); free(buf);
                    snprintf(err, cap, "tts: out of memory");
                    return -1;
                }
                v = nv;
            }
            v[n].key = p;
            v[n].id = id;
            n++;
        }
        p = nxt;
    }
    if (!n) {
        free(v); free(buf);
        snprintf(err, cap, "silero: empty ngram dictionary %s", path);
        return -1;
    }
    qsort(v, (size_t)n, sizeof *v, cmp_ng);
    f->ng_buf = buf;
    f->ng = v;
    f->nng = n;
    return 0;
}

// ---- JSON load ------------------------------------------------------------

static int parse_json(SileroFrontend *f, const char *path,
                      char *err, size_t cap) {
    size_t sz = 0;
    char *buf = tts_read_text(path, &sz, err, cap);
    if (!buf) return -1;
    f->s2i = malloc(FE_SYM_CP * sizeof *f->s2i);
    if (!f->s2i) {
        free(buf);
        snprintf(err, cap, "tts: out of memory");
        return -1;
    }
    for (int i = 0; i < FE_SYM_CP; i++) f->s2i[i] = -1;
    f->type_st = 0; f->type_wh = 1; f->type_gen = 2;
    f->type_alt = 3; f->type_tag = 4; f->type_excl = 5;

    uint32_t sos_cp = 0, eos_cp = 0;
    Json j = { buf, buf + sz, 0 };
    j_ws(&j);
    if (j.p >= j.end || *j.p != '{') { j.bad = 1; goto bad; }
    j.p++;
    j_ws(&j);
    if (j.p < j.end && *j.p == '}') j.p++;
    else {
        for (;;) {
            char *key = j_string(&j);
            if (!key) goto bad;
            j_ws(&j);
            if (j.p >= j.end || *j.p != ':') { free(key); j.bad = 1; goto bad; }
            j.p++;
            j_ws(&j);
            if (!strcmp(key, "symbol_to_id")) {
                free(key);
                if (j.p >= j.end || *j.p != '{') { j.bad = 1; goto bad; }
                j.p++;
                j_ws(&j);
                if (j.p < j.end && *j.p == '}') j.p++;
                else for (;;) {
                    char *k = j_string(&j);
                    if (!k) goto bad;
                    j_ws(&j);
                    if (j.p >= j.end || *j.p != ':') { free(k); j.bad = 1; goto bad; }
                    j.p++;
                    long long v = 0;
                    if (j_number(&j, &v)) { free(k); j.bad = 1; goto bad; }
                    size_t kl = strlen(k);
                    uint32_t cp = 0;
                    int used = 0;
                    if (kl && !tts_utf8_decode(k, kl, &cp, &used) &&
                        (size_t)used == kl && cp < FE_SYM_CP)
                        f->s2i[cp] = (int32_t)v;
                    free(k);
                    j_ws(&j);
                    if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                    if (j.p < j.end && *j.p == '}') { j.p++; break; }
                    j.bad = 1;
                    goto bad;
                }
            } else if (!strcmp(key, "sos") || !strcmp(key, "eos")) {
                int is_sos = !strcmp(key, "sos");
                free(key);
                char *s = j_string(&j);
                if (!s) goto bad;
                uint32_t cp = 0;
                int used = 0;
                size_t l = strlen(s);
                if (l && !tts_utf8_decode(s, l, &cp, &used) && (size_t)used == l) {
                    if (is_sos) sos_cp = cp;
                    else eos_cp = cp;
                }
                free(s);
            } else if (!strcmp(key, "type2id")) {
                free(key);
                if (j.p >= j.end || *j.p != '{') { j.bad = 1; goto bad; }
                j.p++;
                j_ws(&j);
                if (j.p < j.end && *j.p == '}') j.p++;
                else for (;;) {
                    char *k = j_string(&j);
                    if (!k) goto bad;
                    j_ws(&j);
                    if (j.p >= j.end || *j.p != ':') { free(k); j.bad = 1; goto bad; }
                    j.p++;
                    long long v = 0;
                    if (j_number(&j, &v)) { free(k); j.bad = 1; goto bad; }
                    if (!strcmp(k, "st")) f->type_st = (int)v;
                    else if (!strcmp(k, "wh_q")) f->type_wh = (int)v;
                    else if (!strcmp(k, "general_q")) f->type_gen = (int)v;
                    else if (!strcmp(k, "alternative_q")) f->type_alt = (int)v;
                    else if (!strcmp(k, "tag_q")) f->type_tag = (int)v;
                    else if (!strcmp(k, "exclam")) f->type_excl = (int)v;
                    free(k);
                    j_ws(&j);
                    if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                    if (j.p < j.end && *j.p == '}') { j.p++; break; }
                    j.bad = 1;
                    goto bad;
                }
            } else if (!strcmp(key, "speakers")) {
                free(key);
                if (j.p >= j.end || *j.p != '{') { j.bad = 1; goto bad; }
                j.p++;
                j_ws(&j);
                if (j.p < j.end && *j.p == '}') j.p++;
                else for (;;) {
                    char *k = j_string(&j);
                    if (!k) goto bad;
                    j_ws(&j);
                    if (j.p >= j.end || *j.p != ':') { free(k); j.bad = 1; goto bad; }
                    j.p++;
                    long long v = 0;
                    if (j_number(&j, &v)) { free(k); j.bad = 1; goto bad; }
                    if (f->nspk < FE_MAX_SPEAKERS) {
                        f->spk[f->nspk].name = k;
                        f->spk[f->nspk].id = (int)v;
                        f->nspk++;
                    } else free(k);
                    j_ws(&j);
                    if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                    if (j.p < j.end && *j.p == '}') { j.p++; break; }
                    j.bad = 1;
                    goto bad;
                }
            } else if (!strcmp(key, "exceptions")) {
                free(key);
                if (j.p >= j.end || *j.p != '{') { j.bad = 1; goto bad; }
                j.p++;
                j_ws(&j);
                int capn = 1024;
                f->exc = malloc((size_t)capn * sizeof *f->exc);
                if (!f->exc) { j.bad = 1; goto bad; }
                if (j.p < j.end && *j.p == '}') j.p++;
                else for (;;) {
                    char *w = j_string(&j);
                    if (!w) goto bad;
                    j_ws(&j);
                    if (j.p >= j.end || *j.p != ':') { free(w); j.bad = 1; goto bad; }
                    j.p++;
                    j_ws(&j);
                    if (j.p >= j.end || *j.p != '[') { free(w); j.bad = 1; goto bad; }
                    j.p++;
                    long long a = -1, b = -1;
                    j_ws(&j);
                    if (j.p < j.end && *j.p != ']') {
                        if (j_number(&j, &a)) { free(w); j.bad = 1; goto bad; }
                        j_ws(&j);
                        if (j.p < j.end && *j.p == ',') {
                            j.p++;
                            if (j_number(&j, &b)) { free(w); j.bad = 1; goto bad; }
                            j_ws(&j);
                            while (j.p < j.end && *j.p == ',') {
                                j.p++;
                                if (j_skip_value(&j, 0)) { free(w); goto bad; }
                                j_ws(&j);
                            }
                        }
                    }
                    if (j.p >= j.end || *j.p != ']') { free(w); j.bad = 1; goto bad; }
                    j.p++;
                    if (f->nexc == capn) {
                        capn *= 2;
                        FeExc *nv = realloc(f->exc, (size_t)capn * sizeof *nv);
                        if (!nv) { free(w); j.bad = 1; goto bad; }
                        f->exc = nv;
                    }
                    f->exc[f->nexc].word = w;
                    f->exc[f->nexc].stress = (int)a;
                    f->exc[f->nexc].yo = (int)b;
                    f->nexc++;
                    j_ws(&j);
                    if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                    if (j.p < j.end && *j.p == '}') { j.p++; break; }
                    j.bad = 1;
                    goto bad;
                }
            } else if (!strcmp(key, "homodict")) {
                free(key);
                if (j.p >= j.end || *j.p != '{') { j.bad = 1; goto bad; }
                j.p++;
                j_ws(&j);
                int capn = 512;
                f->hom = malloc((size_t)capn * sizeof *f->hom);
                if (!f->hom) { j.bad = 1; goto bad; }
                if (j.p < j.end && *j.p == '}') j.p++;
                else for (;;) {
                    char *w = j_string(&j);
                    if (!w) goto bad;
                    j_ws(&j);
                    if (j.p >= j.end || *j.p != ':') { free(w); j.bad = 1; goto bad; }
                    j.p++;
                    j_ws(&j);
                    if (j.p >= j.end || *j.p != '[') { free(w); j.bad = 1; goto bad; }
                    j.p++;
                    FeHomo h;
                    memset(&h, 0, sizeof h);
                    h.word = w;
                    j_ws(&j);
                    if (j.p < j.end && *j.p != ']') {
                        for (;;) {
                            char *v = j_string(&j);
                            if (!v) {
                                for (int z = 0; z < h.n; z++) free(h.v[z]);
                                free(w);
                                goto bad;
                            }
                            if (h.n < FE_HOMO_VARIANTS) h.v[h.n++] = v;
                            else free(v);
                            j_ws(&j);
                            if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                            break;
                        }
                    }
                    if (j.p >= j.end || *j.p != ']') {
                        for (int z = 0; z < h.n; z++) free(h.v[z]);
                        free(w);
                        j.bad = 1;
                        goto bad;
                    }
                    j.p++;
                    if (f->nhom == capn) {
                        capn *= 2;
                        FeHomo *nv = realloc(f->hom, (size_t)capn * sizeof *nv);
                        if (!nv) {
                            for (int z = 0; z < h.n; z++) free(h.v[z]);
                            free(w);
                            j.bad = 1;
                            goto bad;
                        }
                        f->hom = nv;
                    }
                    f->hom[f->nhom++] = h;
                    j_ws(&j);
                    if (j.p < j.end && *j.p == ',') { j.p++; continue; }
                    if (j.p < j.end && *j.p == '}') { j.p++; break; }
                    j.bad = 1;
                    goto bad;
                }
            } else {
                free(key);
                if (j_skip_value(&j, 0)) goto bad;
            }
            j_ws(&j);
            if (j.p < j.end && *j.p == ',') { j.p++; continue; }
            if (j.p < j.end && *j.p == '}') { j.p++; break; }
            j.bad = 1;
            goto bad;
        }
    }
    if (j.bad) goto bad;
    if (sos_cp >= FE_SYM_CP || eos_cp >= FE_SYM_CP ||
        f->s2i[sos_cp] < 0 || f->s2i[eos_cp] < 0) {
        snprintf(err, cap, "silero: text config has no sos/eos symbols");
        goto bad;
    }
    f->sos_id = f->s2i[sos_cp];
    f->eos_id = f->s2i[eos_cp];
    f->space_id = f->s2i[' '];
    f->unknown_id = f->s2i['_'] >= 0 ? f->s2i['_'] : 0;
    qsort(f->exc, (size_t)f->nexc, sizeof *f->exc, cmp_exc);
    qsort(f->hom, (size_t)f->nhom, sizeof *f->hom, cmp_hom);
    free(buf);
    return 0;
bad:
    free(buf);
    snprintf(err, cap, "silero: malformed text config %s", path);
    return -1;
}

// ---- ngram stress / yo inference -----------------------------------------

static void mlp_forward(const FeMlp *m, const float *in, float *out) {
    float a[FE_MAX_MLP], b[FE_MAX_MLP];
    int din = m->din[0];
    for (int i = 0; i < din; i++) a[i] = in[i];
    for (int l = 0; l < m->n; l++) {
        int dn = m->din[l], dout = m->dout[l];
        for (int j = 0; j < dout; j++) {
            float s = m->b[l] ? m->b[l][j] : 0.0f;
            for (int k = 0; k < dn; k++)
                s += a[k] * m->w[l][k * dout + j];
            b[j] = l + 1 < m->n && s < 0.0f ? 0.0f : s;
        }
        memcpy(a, b, (size_t)dout * sizeof a[0]);
    }
    for (int j = 0; j < m->dout[m->n - 1]; j++) out[j] = a[j];
}

static int argmax_prob(const float *v, int n, float *prob) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += exp((double)v[i] - (double)v[best]);
    *prob = (float)(1.0 / sum);
    return best;
}

static int ngram_embedding(const SileroFrontend *f, const uint32_t *w, size_t wn,
                           float *avg, char *err, size_t cap) {
    uint32_t *padded = malloc((wn + 2) * sizeof *padded);
    if (!padded) { snprintf(err, cap, "tts: out of memory"); return -1; }
    padded[0] = '<';
    memcpy(padded + 1, w, wn * sizeof *w);
    padded[wn + 1] = '>';
    size_t np = wn + 2;
    memset(avg, 0, FE_EMB_DIM * sizeof *avg);
    int found = 0;
    for (size_t len = 1; len <= 4 && len <= np; len++) {
        for (size_t s = 0; s + len <= np; s++) {
            char key[4 * 4 + 1];
            size_t ko = 0;
            for (size_t k = 0; k < len; k++) {
                char tmp[4];
                int m = tts_utf8_encode(padded[s + k], tmp);
                memcpy(key + ko, tmp, (size_t)m);
                ko += (size_t)m;
            }
            key[ko] = 0;
            const FeNgram *ng = lookup_ng(f, key);
            if (!ng) continue;
            if (ng->id < 0 || ng->id >= f->emb_rows) continue;
            const float *row = f->emb + (size_t)ng->id * (size_t)f->emb_dim;
            for (int j = 0; j < FE_EMB_DIM; j++) avg[j] += row[j];
            found++;
        }
    }
    free(padded);
    if (!found) {
        const FeNgram *unk = lookup_ng(f, "UNK");
        if (!unk || unk->id < 0 || unk->id >= f->emb_rows) {
            snprintf(err, cap, "silero: n-gram lookup found nothing");
            return -1;
        }
        memcpy(avg, f->emb + (size_t)unk->id * (size_t)f->emb_dim,
               FE_EMB_DIM * sizeof *avg);
        found = 1;
    }
    for (int j = 0; j < FE_EMB_DIM; j++) avg[j] /= (float)found;
    return 0;
}

// Accent one lowercase Russian word (no spaces/punctuation). The returned
// string is malloc'd and carries "+" before the stressed vowel and "ё" where
// predicted; user-supplied "+" or "ё" marks are preserved/derived directly.
static char *accent_word(const SileroFrontend *f, const char *word,
                         char *err, size_t cap) {
    size_t wl = strlen(word), wn = 0;
    uint32_t *wcp = decode_cps(word, wl, &wn);
    if (!wcp) { snprintf(err, cap, "tts: invalid UTF-8 in text"); return NULL; }
    int has_plus = 0, has_yo = 0;
    for (size_t i = 0; i < wn; i++) {
        if (wcp[i] == '+') has_plus = 1;
        if (wcp[i] == 0x0451) has_yo = 1;
    }
    FeBuf out = {0};
    if (has_plus) {
        free(wcp);
        char *s = strdup(word);
        if (!s) snprintf(err, cap, "tts: out of memory");
        return s;
    }
    if (has_yo) {
        for (size_t i = 0; i < wn; i++) {
            if (wcp[i] == 0x0451 && buf_byte(&out, '+')) goto oom;
            if (buf_cp(&out, wcp[i])) goto oom;
        }
        free(wcp);
        return out.p;
    }
    // Exception dictionary stores character positions (codepoints).
    const FeExc *ex = lookup_exc(f, word);
    if (ex) {
        for (size_t i = 0; i < wn; i++) {
            if (ex->stress >= 0 && (size_t)ex->stress == i &&
                buf_byte(&out, '+')) goto oom;
            uint32_t cp = wcp[i];
            if (ex->yo >= 0 && (size_t)ex->yo == i) cp = 0x0451;
            if (buf_cp(&out, cp)) goto oom;
        }
        free(wcp);
        return out.p;
    }
    const FeHomo *ho = lookup_hom(f, word);
    if (ho && ho->n > 0) {
        free(wcp);
        char *s = strdup(ho->v[0]);
        if (!s) snprintf(err, cap, "tts: out of memory");
        return s;
    }
    // Unknown word: n-gram accentor predicts the stressed vowel index (0..9)
    // and yo index (0 = none, 1.. = k-th 'е').
    float avg[FE_EMB_DIM];
    if (ngram_embedding(f, wcp, wn, avg, err, cap)) {
        free(wcp);
        return NULL;
    }
    float slog[10], ylog[7];
    mlp_forward(&f->stress_mlp, avg, slog);
    mlp_forward(&f->yo_mlp, avg, ylog);
    float sprob = 0, yprob = 0;
    int sidx = argmax_prob(slog, 10, &sprob);
    int yidx = argmax_prob(ylog, 7, &yprob);
    int vpos[64], nv = 0;
    int epos[64], ne = 0;
    for (size_t i = 0; i < wn; i++) {
        if (tts_is_vowel_cp(wcp[i]) && nv < 64) vpos[nv++] = (int)i;
        if (wcp[i] == 0x0435 && ne < 64) epos[ne++] = (int)i;
    }
    int stress_cp = -1;
    if (nv == 1) stress_cp = vpos[0];
    else if (nv > 1 && sprob > 0.5f && sidx >= 0 && sidx < nv)
        stress_cp = vpos[sidx];
    int yo_cp = -1;
    if (yprob > 0.5f && yidx >= 1 && yidx - 1 < ne)
        yo_cp = epos[yidx - 1];
    if (stress_cp < 0) {
        free(wcp);
        char *s = strdup(word);
        if (!s) snprintf(err, cap, "tts: out of memory");
        return s;
    }
    for (size_t i = 0; i < wn; i++) {
        if ((int)i == stress_cp && buf_byte(&out, '+')) goto oom;
        uint32_t cp = wcp[i];
        if ((int)i == stress_cp && yo_cp == stress_cp) cp = 0x0451;
        if (buf_cp(&out, cp)) goto oom;
    }
    free(wcp);
    return out.p;
oom:
    free(wcp);
    free(out.p);
    snprintf(err, cap, "tts: out of memory");
    return NULL;
}

// ---- phrase type heuristics ----------------------------------------------

static int word_in_list(const char *w, const char *const *list) {
    for (int i = 0; list[i]; i++)
        if (!strcmp(w, list[i])) return 1;
    return 0;
}

static int classify_sentence(const uint32_t *cps, size_t start, size_t end,
                             const SileroFrontend *f) {
    size_t last = end;
    while (last > start && (cps[last - 1] == ' ' ||
                            isspace((unsigned char)cps[last - 1])))
        last--;
    if (last == start) return f->type_st;
    uint32_t term = cps[last - 1];
    if (term == '!') return f->type_excl;
    if (term != '?') return f->type_st;
    static const char *const wh[] = {
        "кто", "что", "где", "когда", "куда", "откуда", "почему",
        "зачем", "как", "какой", "какая", "какое", "какие", "какой",
        "который", "которая", "которое", "которые", "которых", "чей",
        "чья", "чьё", "чьи", "сколько", NULL
    };
    static const char *const tag[] = {
        "правда", "верно", "да", "нет", "ага", "хорошо", NULL
    };
    char first[64] = "";
    char lw[3][64] = { "", "", "" };
    int nwords = 0, has_ili = 0, comma_before_last = 0;
    size_t p = start;
    while (p < last) {
        while (p < last && !is_word_letter(cps[p])) p++;
        size_t ws = p;
        while (p < last && is_word_letter(cps[p])) p++;
        if (p == ws) continue;
        char w[64];
        cps_utf8(cps + ws, p - ws, w, sizeof w);
        if (!nwords) snprintf(first, sizeof first, "%s", w);
        if (!strcmp(w, "или")) has_ili = 1;
        size_t q = ws;
        while (q > start && cps[q - 1] == ' ') q--;
        comma_before_last = q > start && cps[q - 1] == ',';
        memcpy(lw[2], lw[1], sizeof lw[2]);
        memcpy(lw[1], lw[0], sizeof lw[1]);
        snprintf(lw[0], sizeof lw[0], "%s", w);
        nwords++;
    }
    if (nwords && word_in_list(lw[0], tag) && comma_before_last)
        return f->type_tag;
    if (nwords >= 2 && !strcmp(lw[0], "ли") &&
        (!strcmp(lw[1], "так") || !strcmp(lw[1], "правда")))
        return f->type_tag;
    if (nwords >= 3 && !strcmp(lw[0], "ли") && !strcmp(lw[1], "так") &&
        !strcmp(lw[2], "не"))
        return f->type_tag;
    if (nwords && word_in_list(first, wh)) return f->type_wh;
    if (has_ili) return f->type_alt;
    return f->type_gen;
}

// ---- public frontend API --------------------------------------------------

SileroFrontend *silero_fe_load(const char *json_path, const char *ngram_onnx,
                               const char *ngrams_tsv, char *err, size_t cap) {
    SileroFrontend *f = calloc(1, sizeof *f);
    if (!f) { snprintf(err, cap, "tts: out of memory"); return NULL; }
    if (parse_json(f, json_path, err, cap)) goto bad;
    if (load_ngrams(f, ngrams_tsv, err, cap)) goto bad;
    if (load_ngram_model(f, ngram_onnx, err, cap)) goto bad;
    return f;
bad:
    silero_fe_free(f);
    return NULL;
}

void silero_fe_free(SileroFrontend *f) {
    if (!f) return;
    if (f->exc) {
        for (int i = 0; i < f->nexc; i++) free(f->exc[i].word);
        free(f->exc);
    }
    if (f->hom) {
        for (int i = 0; i < f->nhom; i++) {
            free(f->hom[i].word);
            for (int j = 0; j < f->hom[i].n; j++) free(f->hom[i].v[j]);
        }
        free(f->hom);
    }
    for (int i = 0; i < f->nspk; i++) free(f->spk[i].name);
    free(f->ng);
    free(f->ng_buf);
    free(f->emb);
    for (int i = 0; i < f->stress_mlp.n; i++) {
        free(f->stress_mlp.w[i]);
        free(f->stress_mlp.b[i]);
    }
    for (int i = 0; i < f->yo_mlp.n; i++) {
        free(f->yo_mlp.w[i]);
        free(f->yo_mlp.b[i]);
    }
    free(f->s2i);
    free(f);
}

int silero_fe_speaker(const SileroFrontend *f, const char *name) {
    if (!f || !name) return -1;
    for (int i = 0; i < f->nspk; i++)
        if (!strcmp(f->spk[i].name, name)) return f->spk[i].id;
    return -1;
}

int silero_fe_speaker_count(const SileroFrontend *f) {
    return f && f->nspk > 0 ? f->nspk : 0;
}

void silero_seq_free(SileroSeq *s) {
    if (!s) return;
    free(s->ids);
    free(s->types);
    free(s->focus);
    memset(s, 0, sizeof *s);
}

typedef struct {
    int64_t *ids, *types, *focus;
    size_t n, cap;
} OutVec;

static int out_push(OutVec *o, int64_t id, int64_t type, int64_t focus) {
    if (o->n == o->cap) {
        size_t cap = o->cap ? o->cap * 2 : 64;
        int64_t *ni = realloc(o->ids, cap * sizeof *ni);
        if (!ni) return -1;
        o->ids = ni;
        int64_t *nt = realloc(o->types, cap * sizeof *nt);
        if (!nt) return -1;
        o->types = nt;
        int64_t *nf = realloc(o->focus, cap * sizeof *nf);
        if (!nf) return -1;
        o->focus = nf;
        o->cap = cap;
    }
    o->ids[o->n] = id;
    o->types[o->n] = type;
    o->focus[o->n] = focus;
    o->n++;
    return 0;
}

int silero_fe_prepare(const SileroFrontend *f, const char *text,
                      SileroSeq *out, char *err, size_t cap) {
    if (!f || !text || !out) {
        snprintf(err, cap, "tts: bad text request");
        return -1;
    }
    memset(out, 0, sizeof *out);
    char *expanded = tts_expand_numbers(text);
    const char *src = expanded ? expanded : text;
    size_t sl = strlen(src), ncps = 0;
    uint32_t *cps = decode_cps(src, sl, &ncps);
    if (!cps) {
        free(expanded);
        snprintf(err, cap, "tts: invalid UTF-8 in text");
        return -1;
    }
    for (size_t i = 0; i < ncps; i++) cps[i] = tts_lower_cp(cps[i]);
    int *ct = malloc((ncps ? ncps : 1) * sizeof *ct);
    if (!ct) {
        free(cps); free(expanded);
        snprintf(err, cap, "tts: out of memory");
        return -1;
    }
    size_t seg = 0, i = 0;
    while (i < ncps) {
        if (is_terminal(cps[i])) {
            size_t j = i;
            while (j + 1 < ncps && is_terminal(cps[j + 1])) j++;
            int t = classify_sentence(cps, seg, j + 1, f);
            for (size_t k = seg; k <= j; k++) ct[k] = t;
            seg = j + 1;
            i = j + 1;
        } else i++;
    }
    if (seg < ncps) {
        int t = classify_sentence(cps, seg, ncps, f);
        for (size_t k = seg; k < ncps; k++) ct[k] = t;
    }
    OutVec ov = {0};
    int focus = 0, rc = -1;
    i = 0;
    while (i < ncps) {
        uint32_t cp = cps[i];
        if (cp == '*') {
            size_t j = i;
            while (j < ncps && cps[j] == '*') j++;
            int lvl = (int)(j - i);
            if (lvl > 3) lvl = 3;
            if (lvl < 1) lvl = 1;
            focus = focus == 0 ? lvl : 0;
            i = j;
            continue;
        }
        if (is_word_letter(cp) || cp == '+') {
            size_t s = i;
            int letters = 0;
            while (i < ncps && (is_word_letter(cps[i]) || cps[i] == '+')) {
                if (is_word_letter(cps[i])) letters = 1;
                i++;
            }
            if (!letters) continue;
            char wbuf[512];
            if (i - s > 100) {
                free(ov.ids); free(ov.types); free(ov.focus);
                free(ct); free(cps); free(expanded);
                snprintf(err, cap, "tts: word is too long");
                return -1;
            }
            cps_utf8(cps + s, i - s, wbuf, sizeof wbuf);
            char *acc = accent_word(f, wbuf, err, cap);
            if (!acc) {
                free(ov.ids); free(ov.types); free(ov.focus);
                free(ct); free(cps); free(expanded);
                return -1;
            }
            size_t al = strlen(acc), an = 0;
            uint32_t *acp = decode_cps(acc, al, &an);
            if (!acp) {
                free(acc);
                free(ov.ids); free(ov.types); free(ov.focus);
                free(ct); free(cps); free(expanded);
                snprintf(err, cap, "tts: invalid UTF-8 in accented word");
                return -1;
            }
            for (size_t k = 0; k < an; k++) {
                uint32_t ac = acp[k];
                int id = ac < FE_SYM_CP ? f->s2i[ac] : -1;
                if (id < 0) continue;
                if (out_push(&ov, id, ct[s], focus)) {
                    free(acp); free(acc);
                    free(ov.ids); free(ov.types); free(ov.focus);
                    free(ct); free(cps); free(expanded);
                    snprintf(err, cap, "tts: out of memory");
                    return -1;
                }
            }
            free(acp);
            free(acc);
            continue;
        }
        // Normalise whitespace and punctuation to the pack's alphabet.
        if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0xA0)
            cp = ' ';
        else if (cp == 0x2014 || cp == 0x2212 || cp == 0x2010 ||
                 cp == 0x2011 || cp == 0x2012)
            cp = '-';
        else if (cp == 0x2013)
            cp = f->s2i[0x2013] >= 0 ? 0x2013 : '-';
        int id = cp < FE_SYM_CP ? f->s2i[cp] : -1;
        if (id < 0) cp = ' ';
        int is_punct = cp == '.' || cp == ',' || cp == '!' || cp == '?' ||
                       cp == ':' || cp == ';' || cp == '-' || cp == 0x2013 ||
                       cp == 0x2026;
        if (cp == ' ') {
            if (ov.n > 0 && ov.ids[ov.n - 1] != f->space_id &&
                out_push(&ov, f->space_id, ct[i], 0)) {
                snprintf(err, cap, "tts: out of memory");
                goto done;
            }
        } else if (is_punct) {
            if (out_push(&ov, id, ct[i], 0)) {
                snprintf(err, cap, "tts: out of memory");
                goto done;
            }
        }
        i++;
    }
    while (ov.n > 0 && ov.ids[ov.n - 1] == f->space_id) ov.n--;
    if (ov.n == 0) {
        snprintf(err, cap, "tts: no speakable characters in text");
        goto done;
    }
    if (ov.n + 2 > FE_MAX_TOKENS) {
        snprintf(err, cap, "tts: text is longer than %d tokens", FE_MAX_TOKENS);
        goto done;
    }
    out->n = ov.n + 2;
    out->ids = malloc(out->n * sizeof *out->ids);
    out->types = malloc(out->n * sizeof *out->types);
    out->focus = malloc(out->n * sizeof *out->focus);
    if (!out->ids || !out->types || !out->focus) {
        silero_seq_free(out);
        snprintf(err, cap, "tts: out of memory");
        goto done;
    }
    out->ids[0] = f->sos_id;
    out->types[0] = ov.types[0];
    out->focus[0] = 0;
    memcpy(out->ids + 1, ov.ids, ov.n * sizeof *ov.ids);
    memcpy(out->types + 1, ov.types, ov.n * sizeof *ov.types);
    memcpy(out->focus + 1, ov.focus, ov.n * sizeof *ov.focus);
    out->ids[out->n - 1] = f->eos_id;
    out->types[out->n - 1] = ov.types[ov.n - 1];
    out->focus[out->n - 1] = 0;
    rc = 0;
done:
    free(ov.ids); free(ov.types); free(ov.focus);
    free(ct); free(cps); free(expanded);
    return rc;
}
