// agent_pdf_read.c — native selectable-text extraction from PDF files.
//
// Parses PDF objects without an external library or shell: searches object
// headers, decodes FlateDecode/ASCIIHexDecode/ASCII85Decode streams with a
// built-in zlib/Deflate reader, resolves object streams, follows the page
// tree and maps text through per-font ToUnicode CMaps (or WinAnsi/Latin-1 for
// simple fonts). Content streams are interpreted for text operators only, so
// positions become line breaks and spaces while graphics are ignored.
// Encrypted, scanned/image-only or malformed files return concrete errors.
#include "agent_docs_internal.h"
#include "agent_tools_internal.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define PDFR_MAX_OBJECTS   200000
#define PDFR_MAX_PAGES     2000
#define PDFR_MAX_STREAM    (64u * 1024u * 1024u)
#define PDFR_MAX_TEXT      (8u * 1024u * 1024u)
#define PDFR_MAX_CMAP_NUM  262144
#define PDFR_MAX_CMAP_ENT  131072

// ---- small helpers ---------------------------------------------------------

static int pdf_space(unsigned char c) {
    return c == 0 || c == 9 || c == 10 || c == 12 || c == 13 || c == 32;
}

static int pdf_delim(unsigned char c) {
    return pdf_space(c) || c == '(' || c == ')' || c == '<' || c == '>' ||
           c == '[' || c == ']' || c == '{' || c == '}' || c == '/' || c == '%';
}

static const unsigned char *find_bytes(const unsigned char *p, size_t n,
                                       const void *needle, size_t m) {
    if (!p || !needle || m == 0 || n < m) return NULL;
    const unsigned char *nd = needle;
    for (size_t i = 0; i + m <= n; i++) {
        if (p[i] == nd[0] && memcmp(p + i, nd, m) == 0) return p + i;
    }
    return NULL;
}

static int set_err(char **err, const char *fmt, ...) {
    if (!err || *err) return -1;
    va_list ap;
    va_start(ap, fmt);
    char *s = kl_vasprintf(fmt, ap);
    va_end(ap);
    *err = s;
    return -1;
}

// ---- FlateDecode (native zlib + RFC 1951 Deflate) --------------------------

typedef struct {
    const unsigned char *p, *e;
    uint32_t buf;
    int cnt;
} BitR;

static int br_get(BitR *b, int n, uint32_t *v) {
    while (b->cnt < n) {
        if (b->p >= b->e) return -1;
        b->buf |= (uint32_t)*b->p++ << b->cnt;
        b->cnt += 8;
    }
    uint32_t mask = (1u << n) - 1u;
    *v = b->buf & mask;
    b->buf >>= n;
    b->cnt -= n;
    return 0;
}

typedef struct {
    int count[16];
    int sym[288];
} Huff;

static int huff_build(Huff *h, const int *lens, int n) {
    if (n <= 0 || n > 288) return -1;
    memset(h, 0, sizeof *h);
    for (int i = 0; i < n; i++) {
        if (lens[i] < 0 || lens[i] > 15) return -1;
        h->count[lens[i]]++;
    }
    int left = 1;
    for (int len = 1; len <= 15; len++) {
        left <<= 1;
        left -= h->count[len];
        if (left < 0) return -1;
    }
    int off[16];
    int sum = 0;
    for (int len = 1; len <= 15; len++) {
        off[len] = sum;
        sum += h->count[len];
    }
    for (int i = 0; i < n; i++) {
        int len = lens[i];
        if (len) h->sym[off[len]++] = i;
    }
    return 0;
}

static int huff_decode(BitR *b, const Huff *h) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= 15; len++) {
        uint32_t bit;
        if (br_get(b, 1, &bit)) return -1;
        code |= (int)bit;
        int count = h->count[len];
        if (code >= first && code < first + count)
            return h->sym[index + (code - first)];
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    return -1;
}

typedef struct {
    unsigned char *p;
    size_t n, cap, max;
} OutBuf;

static int out_need(OutBuf *o, size_t add) {
    if (add > o->max - o->n) return -1;
    size_t need = o->n + add;
    if (need <= o->cap) return 0;
    size_t nc = o->cap ? o->cap : 8192;
    while (nc < need) {
        if (nc > o->max / 2) { nc = o->max; break; }
        nc *= 2;
    }
    if (nc < need) nc = need;
    unsigned char *np = realloc(o->p, nc);
    if (!np) return -1;
    o->p = np;
    o->cap = nc;
    return 0;
}

static int out_byte(OutBuf *o, unsigned char c) {
    if (out_need(o, 1)) return -1;
    o->p[o->n++] = c;
    return 0;
}

static const int def_len_base[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51,
    59, 67, 83, 99, 115, 131, 163, 195, 227, 258
};
static const int def_len_extra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
    4, 5, 5, 5, 5, 0
};
static const int def_dist_base[30] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385,
    513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
};
static const int def_dist_extra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10,
    10, 11, 11, 12, 12, 13, 13
};

static int def_fixed_trees(Huff *lit, Huff *dist) {
    int ll[288], dl[32];
    for (int i = 0; i <= 143; i++) ll[i] = 8;
    for (int i = 144; i <= 255; i++) ll[i] = 9;
    for (int i = 256; i <= 279; i++) ll[i] = 7;
    for (int i = 280; i <= 287; i++) ll[i] = 8;
    for (int i = 0; i < 32; i++) dl[i] = 5;
    return huff_build(lit, ll, 288) || huff_build(dist, dl, 32);
}

static int def_dynamic_trees(BitR *b, Huff *lit, Huff *dist) {
    static const int order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };
    uint32_t v;
    if (br_get(b, 5, &v)) return -1;
    int hlit = (int)v + 257;
    if (br_get(b, 5, &v)) return -1;
    int hdist = (int)v + 1;
    if (br_get(b, 4, &v)) return -1;
    int hclen = (int)v + 4;
    if (hlit > 286 || hdist > 30 || hclen > 19) return -1;
    int cll[19];
    memset(cll, 0, sizeof cll);
    for (int i = 0; i < hclen; i++) {
        if (br_get(b, 3, &v)) return -1;
        cll[order[i]] = (int)v;
    }
    Huff clh;
    if (huff_build(&clh, cll, 19)) return -1;
    int lens[320];
    memset(lens, 0, sizeof lens);
    int total = hlit + hdist, idx = 0;
    while (idx < total) {
        int sym = huff_decode(b, &clh);
        if (sym < 0) return -1;
        if (sym < 16) {
            lens[idx++] = sym;
        } else if (sym == 16) {
            if (idx == 0 || br_get(b, 2, &v)) return -1;
            int rep = (int)v + 3;
            if (idx + rep > total) return -1;
            int val = lens[idx - 1];
            while (rep--) lens[idx++] = val;
        } else if (sym == 17) {
            if (br_get(b, 3, &v)) return -1;
            int rep = (int)v + 3;
            if (idx + rep > total) return -1;
            while (rep--) lens[idx++] = 0;
        } else if (sym == 18) {
            if (br_get(b, 7, &v)) return -1;
            int rep = (int)v + 11;
            if (idx + rep > total) return -1;
            while (rep--) lens[idx++] = 0;
        } else {
            return -1;
        }
    }
    if (huff_build(lit, lens, hlit) || huff_build(dist, lens + hlit, hdist))
        return -1;
    return 0;
}

static int def_codes(BitR *b, const Huff *lit, const Huff *dist, OutBuf *o) {
    for (;;) {
        int sym = huff_decode(b, lit);
        if (sym < 0) return -1;
        if (sym < 256) {
            if (out_byte(o, (unsigned char)sym)) return -1;
            continue;
        }
        if (sym == 256) return 0;
        if (sym < 257 || sym > 285) return -1;
        int li = sym - 257;
        if (li < 0 || li >= 29) return -1;
        uint32_t extra = 0;
        if (def_len_extra[li] > 0 && br_get(b, def_len_extra[li], &extra))
            return -1;
        int len = def_len_base[li] + (int)extra;
        int dsym = huff_decode(b, dist);
        if (dsym < 0 || dsym >= 30) return -1;
        uint32_t dextra = 0;
        if (def_dist_extra[dsym] > 0 &&
            br_get(b, def_dist_extra[dsym], &dextra))
            return -1;
        size_t d = (size_t)def_dist_base[dsym] + (size_t)dextra;
        if (d == 0 || d > o->n) return -1;
        if (out_need(o, (size_t)len)) return -1;
        for (int i = 0; i < len; i++)
            o->p[o->n + (size_t)i] = o->p[o->n + (size_t)i - d];
        o->n += (size_t)len;
    }
}

static int zlib_inflate(const unsigned char *src, size_t n,
                        unsigned char **out, size_t *outn, char **err) {
    if (n < 2) {
        set_err(err, "ERROR: truncated FlateDecode header in PDF.");
        return -1;
    }
    unsigned cmf = src[0], flg = src[1];
    if ((cmf & 0x0F) != 8 || (cmf >> 4) > 7 || ((cmf << 8) | flg) % 31 != 0) {
        set_err(err, "ERROR: invalid zlib header in PDF FlateDecode stream.");
        return -1;
    }
    if (flg & 0x20) {
        set_err(err, "ERROR: PDF FlateDecode stream uses a preset dictionary, which is unsupported.");
        return -1;
    }
    BitR br = { src + 2, src + n, 0, 0 };
    OutBuf o = {0};
    o.max = PDFR_MAX_STREAM;
    int final = 0;
    while (!final) {
        uint32_t v;
        if (br_get(&br, 1, &v)) goto bad;
        final = (int)v;
        if (br_get(&br, 2, &v)) goto bad;
        int type = (int)v;
        Huff lit, dist;
        if (type == 0) {
            int drop = br.cnt % 8;
            if (drop) {
                br.buf >>= drop;
                br.cnt -= drop;
            }
            uint32_t len, nlen;
            if (br_get(&br, 16, &len) || br_get(&br, 16, &nlen)) goto bad;
            if ((len ^ 0xFFFFu) != nlen || len > PDFR_MAX_STREAM) goto bad;
            if (out_need(&o, len)) goto bad;
            for (uint32_t i = 0; i < len; i++) {
                uint32_t c;
                if (br_get(&br, 8, &c)) goto bad;
                o.p[o.n++] = (unsigned char)c;
            }
            continue;
        } else if (type == 1) {
            if (def_fixed_trees(&lit, &dist)) goto bad;
        } else if (type == 2) {
            if (def_dynamic_trees(&br, &lit, &dist)) goto bad;
        } else {
            goto bad;
        }
        if (def_codes(&br, &lit, &dist, &o)) goto bad;
    }
    if (out_need(&o, 1)) goto bad;
    o.p[o.n] = 0;
    *out = o.p;
    *outn = o.n;
    return 0;
bad:
    free(o.p);
    set_err(err, "ERROR: malformed FlateDecode stream in PDF.");
    return -1;
}

// ---- other stream filters --------------------------------------------------

static int hex_val(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int ascii_hex_decode(const unsigned char *src, size_t n,
                            unsigned char **out, size_t *outn, char **err) {
    OutBuf o = {0};
    o.max = PDFR_MAX_STREAM;
    int hi = -1;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = src[i];
        if (pdf_space(c)) continue;
        if (c == '>') break;
        int v = hex_val(c);
        if (v < 0) {
            free(o.p);
            set_err(err, "ERROR: invalid ASCIIHexDecode data in PDF.");
            return -1;
        }
        if (hi < 0) {
            hi = v;
        } else {
            if (out_byte(&o, (unsigned char)((hi << 4) | v))) goto oom;
            hi = -1;
        }
    }
    if (hi >= 0 && out_byte(&o, (unsigned char)(hi << 4))) goto oom;
    if (out_need(&o, 1)) goto oom;
    o.p[o.n] = 0;
    *out = o.p;
    *outn = o.n;
    return 0;
oom:
    free(o.p);
    set_err(err, "ERROR: out of memory decoding PDF stream.");
    return -1;
}

static int ascii85_decode(const unsigned char *src, size_t n,
                          unsigned char **out, size_t *outn, char **err) {
    OutBuf o = {0};
    o.max = PDFR_MAX_STREAM;
    size_t i = 0;
    if (n >= 2 && src[0] == '<' && src[1] == '~') i = 2;
    unsigned long grp[5];
    int gn = 0;
    for (; i < n; i++) {
        unsigned char c = src[i];
        if (pdf_space(c)) continue;
        if (c == '~') break;
        if (c == 'z' && gn == 0) {
            for (int k = 0; k < 4; k++)
                if (out_byte(&o, 0)) goto oom;
            continue;
        }
        if (c < '!' || c > 'u') {
            free(o.p);
            set_err(err, "ERROR: invalid ASCII85Decode data in PDF.");
            return -1;
        }
        grp[gn++] = (unsigned long)(c - '!');
        if (gn == 5) {
            unsigned long long v = 0;
            for (int k = 0; k < 5; k++) v = v * 85 + grp[k];
            if (v > 0xFFFFFFFFull) {
                free(o.p);
                set_err(err, "ERROR: ASCII85Decode value overflows in PDF.");
                return -1;
            }
            for (int k = 3; k >= 0; k--)
                if (out_byte(&o, (unsigned char)(v >> (k * 8)))) goto oom;
            gn = 0;
        }
    }
    if (gn == 1) {
        free(o.p);
        set_err(err, "ERROR: truncated ASCII85Decode group in PDF.");
        return -1;
    }
    if (gn > 1) {
        int bytes = gn - 1;
        while (gn < 5) grp[gn++] = 84;
        unsigned long long v = 0;
        for (int k = 0; k < 5; k++) v = v * 85 + grp[k];
        if (v > 0xFFFFFFFFull) {
            free(o.p);
            set_err(err, "ERROR: ASCII85Decode value overflows in PDF.");
            return -1;
        }
        for (int k = 0; k < bytes; k++)
            if (out_byte(&o, (unsigned char)(v >> (24 - k * 8)))) goto oom;
    }
    if (out_need(&o, 1)) goto oom;
    o.p[o.n] = 0;
    *out = o.p;
    *outn = o.n;
    return 0;
oom:
    free(o.p);
    set_err(err, "ERROR: out of memory decoding PDF stream.");
    return -1;
}

// ---- PDF lexical helpers ---------------------------------------------------

static const unsigned char *pdf_skip_ws(const unsigned char *p,
                                        const unsigned char *e) {
    while (p < e) {
        if (pdf_space(*p)) { p++; continue; }
        if (*p == '%') {
            while (p < e && *p != '\n' && *p != '\r') p++;
            continue;
        }
        break;
    }
    return p;
}

static const unsigned char *pdf_skip_literal(const unsigned char *p,
                                             const unsigned char *e) {
    if (p >= e || *p != '(') return p;
    p++;
    int depth = 1;
    while (p < e) {
        unsigned char c = *p++;
        if (c == '\\') {
            if (p < e) p++;
            continue;
        }
        if (c == '(') depth++;
        else if (c == ')') {
            depth--;
            if (depth == 0) return p;
        }
    }
    return e;
}

static const unsigned char *pdf_skip_hex(const unsigned char *p,
                                         const unsigned char *e) {
    if (p < e && *p == '<') p++;
    while (p < e && *p != '>') p++;
    if (p < e) p++;
    return p;
}

static const unsigned char *pdf_token_end(const unsigned char *p,
                                          const unsigned char *e) {
    while (p < e && !pdf_delim(*p)) p++;
    return p;
}

static int pdf_name_read(const unsigned char *p, const unsigned char *e,
                         const unsigned char **next, char *out, size_t cap) {
    if (p >= e || *p != '/') return -1;
    p++;
    size_t n = 0;
    while (p < e && !pdf_delim(*p)) {
        unsigned char c = *p++;
        if (c == '#' && p + 1 < e) {
            int a = hex_val(p[0]), b = hex_val(p[1]);
            if (a >= 0 && b >= 0) {
                c = (unsigned char)((a << 4) | b);
                p += 2;
            }
        }
        if (out && cap && n + 1 < cap) out[n] = (char)c;
        n++;
    }
    if (out && cap) out[n < cap ? n : cap - 1] = 0;
    if (next) *next = p;
    return (int)n;
}

static int pdf_name_eq(const unsigned char *p, const unsigned char *e,
                       const unsigned char **next, const char *key) {
    char buf[128];
    const unsigned char *nx = NULL;
    int n = pdf_name_read(p, e, &nx, buf, sizeof buf);
    if (n < 0) return 0;
    if (next) *next = nx;
    return (size_t)n == strlen(key) && strcmp(buf, key) == 0;
}

static const unsigned char *pdf_skip_value_d(const unsigned char *p,
                                             const unsigned char *e,
                                             int depth) {
    p = pdf_skip_ws(p, e);
    if (p >= e || depth > 32) return e;
    if (*p == '(') return pdf_skip_literal(p, e);
    if (*p == '<') {
        if (p + 1 < e && p[1] == '<') {
            p += 2;
            while (p < e) {
                p = pdf_skip_ws(p, e);
                if (p >= e) return e;
                if (p + 1 < e && p[0] == '>' && p[1] == '>') return p + 2;
                const unsigned char *q = pdf_skip_value_d(p, e, depth + 1);
                if (q <= p) return e;
                p = q;
            }
            return e;
        }
        return pdf_skip_hex(p, e);
    }
    if (*p == '[') {
        p++;
        while (p < e) {
            p = pdf_skip_ws(p, e);
            if (p >= e) return e;
            if (*p == ']') return p + 1;
            const unsigned char *q = pdf_skip_value_d(p, e, depth + 1);
            if (q <= p) return e;
            p = q;
        }
        return e;
    }
    if (*p == '/') {
        const unsigned char *nx = NULL;
        if (pdf_name_read(p, e, &nx, NULL, 0) < 0) return e;
        return nx;
    }
    if (*p == ']' || *p == '>' || *p == ')' || *p == '}' || *p == '{')
        return p + 1;
    const unsigned char *q = pdf_token_end(p, e);
    // An indirect reference is three tokens: N G R.
    if (q > p) {
        int digits = 1;
        for (const unsigned char *s = p; s < q; s++)
            if (*s < '0' || *s > '9') { digits = 0; break; }
        if (digits) {
            const unsigned char *r = pdf_skip_ws(q, e);
            const unsigned char *g0 = r;
            while (r < e && *r >= '0' && *r <= '9') r++;
            if (r > g0 && (r >= e || pdf_delim(*r))) {
                const unsigned char *rr = pdf_skip_ws(r, e);
                if (rr + 1 <= e && rr < e && *rr == 'R' &&
                    (rr + 1 >= e || pdf_delim(rr[1])))
                    return rr + 1;
            }
        }
    }
    return q;
}

static const unsigned char *pdf_skip_value(const unsigned char *p,
                                           const unsigned char *e) {
    return pdf_skip_value_d(p, e, 0);
}

static int pdf_dict_bounds(const unsigned char *p, size_t n,
                           const unsigned char **ds,
                           const unsigned char **de) {
    const unsigned char *e = p + n;
    p = pdf_skip_ws(p, e);
    if (p + 1 >= e || p[0] != '<' || p[1] != '<') return -1;
    const unsigned char *start = p;
    p += 2;
    int depth = 1;
    while (p < e) {
        p = pdf_skip_ws(p, e);
        if (p >= e) return -1;
        if (*p == '(') { p = pdf_skip_literal(p, e); continue; }
        if (*p == '/') {
            const unsigned char *nx = NULL;
            if (pdf_name_read(p, e, &nx, NULL, 0) < 0) return -1;
            p = nx;
            continue;
        }
        if (*p == '<') {
            if (p + 1 < e && p[1] == '<') { depth++; p += 2; continue; }
            p = pdf_skip_hex(p, e);
            continue;
        }
        if (*p == '>' && p + 1 < e && p[1] == '>') {
            depth--;
            p += 2;
            if (depth == 0) {
                if (ds) *ds = start;
                if (de) *de = p;
                return 0;
            }
            continue;
        }
        p++;
    }
    return -1;
}

static int pdf_dict_find(const unsigned char *dict, size_t len,
                         const char *key, const unsigned char **vstart,
                         const unsigned char **vend) {
    const unsigned char *ds = NULL, *de = NULL;
    if (pdf_dict_bounds(dict, len, &ds, &de)) return 0;
    const unsigned char *p = ds + 2;
    while (p < de) {
        p = pdf_skip_ws(p, de);
        if (p >= de || (p + 1 < de && p[0] == '>' && p[1] == '>')) break;
        if (*p != '/') {
            const unsigned char *q = pdf_skip_value_d(p, de, 0);
            if (q <= p) break;
            p = q;
            continue;
        }
        char name[128];
        const unsigned char *nx = NULL;
        int nl = pdf_name_read(p, de, &nx, name, sizeof name);
        if (nl < 0) { p++; continue; }
        p = pdf_skip_ws(nx, de);
        const unsigned char *vs = p;
        const unsigned char *ve = pdf_skip_value_d(p, de, 0);
        if (ve <= p) break;
        if ((size_t)nl == strlen(key) && strcmp(name, key) == 0) {
            if (vstart) *vstart = vs;
            if (vend) *vend = ve;
            return 1;
        }
        p = ve;
    }
    return 0;
}

static int pdf_value_to_ref(const unsigned char *p, const unsigned char *e,
                            int *num, int *gen) {
    p = pdf_skip_ws(p, e);
    if (p >= e || *p < '0' || *p > '9') return 0;
    long a = 0;
    int d = 0;
    while (p < e && *p >= '0' && *p <= '9') {
        a = a * 10 + (*p - '0');
        if (a > 100000000) return 0;
        p++;
        d++;
    }
    if (!d) return 0;
    p = pdf_skip_ws(p, e);
    if (p >= e || *p < '0' || *p > '9') return 0;
    long b = 0;
    d = 0;
    while (p < e && *p >= '0' && *p <= '9') {
        b = b * 10 + (*p - '0');
        if (b > 65535) return 0;
        p++;
        d++;
    }
    if (!d) return 0;
    p = pdf_skip_ws(p, e);
    if (p >= e || *p != 'R') return 0;
    p++;
    if (p < e && !pdf_delim(*p)) return 0;
    p = pdf_skip_ws(p, e);
    if (p < e) return 0;
    if (num) *num = (int)a;
    if (gen) *gen = (int)b;
    return 1;
}

static int pdf_value_int(const unsigned char *p, const unsigned char *e,
                         long *out) {
    p = pdf_skip_ws(p, e);
    int neg = 0;
    if (p < e && (*p == '-' || *p == '+')) {
        neg = (*p == '-');
        p++;
    }
    if (p >= e || *p < '0' || *p > '9') return -1;
    long v = 0;
    int d = 0;
    while (p < e && *p >= '0' && *p <= '9') {
        v = v * 10 + (*p - '0');
        if (v > 200000000) return -1;
        p++;
        d++;
    }
    if (!d) return -1;
    p = pdf_skip_ws(p, e);
    if (p < e) return -1;
    *out = neg ? -v : v;
    return 0;
}

static int pdf_value_name_eq(const unsigned char *p, const unsigned char *e,
                             const char *name) {
    p = pdf_skip_ws(p, e);
    const unsigned char *nx = NULL;
    if (!pdf_name_eq(p, e, &nx, name)) return 0;
    nx = pdf_skip_ws(nx, e);
    return nx >= e;
}

// ---- PDF objects -----------------------------------------------------------

typedef struct {
    int num, gen;
    unsigned char *body;
    size_t body_len;
    const unsigned char *stream;
    size_t stream_len;
    int has_stream;
    size_t order;
} PdfObj;

typedef struct {
    const unsigned char *data;
    size_t n;
    PdfObj *objs;
    int nobjs, cap;
    size_t next_order;
} Pdf;

static void pdf_obj_free(PdfObj *o) {
    free(o->body);
    o->body = NULL;
}

static void pdf_free(Pdf *p) {
    for (int i = 0; i < p->nobjs; i++) pdf_obj_free(&p->objs[i]);
    free(p->objs);
    memset(p, 0, sizeof *p);
}

static int pdf_obj_add(Pdf *p, int num, int gen, const unsigned char *body,
                       size_t len, const unsigned char *stream,
                       size_t stream_len, int has_stream) {
    if (p->nobjs >= PDFR_MAX_OBJECTS) return -1;
    if (p->nobjs == p->cap) {
        int nc = p->cap ? p->cap * 2 : 64;
        if (nc > PDFR_MAX_OBJECTS) nc = PDFR_MAX_OBJECTS;
        PdfObj *nv = realloc(p->objs, (size_t)nc * sizeof *nv);
        if (!nv) return -1;
        p->objs = nv;
        p->cap = nc;
    }
    unsigned char *copy = malloc(len + 1);
    if (!copy) return -1;
    if (len) memcpy(copy, body, len);
    copy[len] = 0;
    PdfObj *o = &p->objs[p->nobjs++];
    memset(o, 0, sizeof *o);
    o->num = num;
    o->gen = gen;
    o->body = copy;
    o->body_len = len;
    o->stream = stream;
    o->stream_len = stream_len;
    o->has_stream = has_stream;
    o->order = ++p->next_order;
    return 0;
}

static int pdf_obj_cmp(const void *a, const void *b) {
    const PdfObj *x = a, *y = b;
    if (x->num != y->num) return x->num < y->num ? -1 : 1;
    if (x->order != y->order) return x->order < y->order ? -1 : 1;
    return 0;
}

static void pdf_finalize_objects(Pdf *p) {
    if (p->nobjs <= 1) return;
    qsort(p->objs, (size_t)p->nobjs, sizeof *p->objs, pdf_obj_cmp);
    int w = 0;
    for (int i = 0; i < p->nobjs;) {
        int j = i + 1;
        while (j < p->nobjs && p->objs[j].num == p->objs[i].num) j++;
        for (int k = i; k < j - 1; k++) pdf_obj_free(&p->objs[k]);
        if (w != j - 1) p->objs[w] = p->objs[j - 1];
        w++;
        i = j;
    }
    p->nobjs = w;
}

static PdfObj *pdf_lookup(Pdf *p, int num) {
    int lo = 0, hi = p->nobjs - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (p->objs[mid].num == num) return &p->objs[mid];
        if (p->objs[mid].num < num) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

static int pdf_obj_type_is(const PdfObj *o, const char *type) {
    const unsigned char *vs = NULL, *ve = NULL;
    if (!pdf_dict_find(o->body, o->body_len, "Type", &vs, &ve)) return 0;
    return pdf_value_name_eq(vs, ve, type);
}

static int pdf_scan_objects(Pdf *p, char **err) {
    const unsigned char *d = p->data;
    size_t n = p->n, pos = 0;
    while (pos < n) {
        const unsigned char *hit = find_bytes(d + pos, n - pos, "obj", 3);
        if (!hit) break;
        size_t off = (size_t)(hit - d);
        size_t after = off + 3;
        if (after < n && !pdf_delim(d[after])) {
            pos = after;
            continue;
        }
        // Parse "N G obj" backwards: two unsigned integers separated by ws.
        size_t q = off;
        while (q > 0 && pdf_space(d[q - 1])) q--;
        size_t gend = q;
        while (q > 0 && d[q - 1] >= '0' && d[q - 1] <= '9') q--;
        size_t gstart = q;
        if (gstart == gend) { pos = after; continue; }
        while (q > 0 && pdf_space(d[q - 1])) q--;
        size_t nend = q;
        while (q > 0 && d[q - 1] >= '0' && d[q - 1] <= '9') q--;
        size_t nstart = q;
        if (nstart == nend) { pos = after; continue; }
        if (nstart > 0 && !pdf_delim(d[nstart - 1])) { pos = after; continue; }
        long onum = 0, ogen = 0;
        for (size_t i = nstart; i < nend; i++) {
            onum = onum * 10 + (d[i] - '0');
            if (onum > PDFR_MAX_OBJECTS * 10L) break;
        }
        for (size_t i = gstart; i < gend; i++) {
            ogen = ogen * 10 + (d[i] - '0');
            if (ogen > 65535) break;
        }
        if (onum <= 0 || onum > 100000000 || ogen > 65535) {
            pos = after;
            continue;
        }
        size_t body_start = after;
        const unsigned char *pcur = d + body_start;
        const unsigned char *e = d + n;
        const unsigned char *stream_kw = NULL, *endobj_kw = NULL;
        while (pcur < e) {
            pcur = pdf_skip_ws(pcur, e);
            if (pcur >= e) break;
            if (*pcur == '(') {
                pcur = pdf_skip_literal(pcur, e);
                continue;
            }
            if (*pcur == '<') {
                if (pcur + 1 < e && pcur[1] == '<') { pcur += 2; continue; }
                pcur = pdf_skip_hex(pcur, e);
                continue;
            }
            if (*pcur == '/') {
                const unsigned char *nx = NULL;
                if (pdf_name_read(pcur, e, &nx, NULL, 0) < 0) { pcur++; continue; }
                pcur = nx;
                continue;
            }
            const unsigned char *te = pdf_token_end(pcur, e);
            size_t tl = (size_t)(te - pcur);
            if (tl == 6 && !memcmp(pcur, "stream", 6)) { stream_kw = pcur; break; }
            if (tl == 6 && !memcmp(pcur, "endobj", 6)) { endobj_kw = pcur; break; }
            if (te <= pcur) pcur++;
            else pcur = te;
        }
        const unsigned char *stream_ptr = NULL;
        size_t stream_len = 0;
        int has_stream = 0;
        const unsigned char *body_end = NULL;
        size_t next_pos = n;
        if (stream_kw) {
            has_stream = 1;
            body_end = stream_kw;
            const unsigned char *sp = stream_kw + 6;
            if (sp + 1 < e && sp[0] == '\r' && sp[1] == '\n') sp += 2;
            else if (sp < e && (*sp == '\n' || *sp == '\r')) sp++;
            long direct_len = -1;
            const unsigned char *lvs = NULL, *lve = NULL;
            if (pdf_dict_find(d + body_start, (size_t)(stream_kw - (d + body_start)),
                              "Length", &lvs, &lve) &&
                pdf_value_int(lvs, lve, &direct_len) == 0)
                direct_len = direct_len;
            else
                direct_len = -1;
            const unsigned char *endstream = NULL;
            const unsigned char *after_stream = sp;
            if (direct_len >= 0 && (size_t)direct_len <= n - (size_t)(sp - d)) {
                stream_ptr = sp;
                stream_len = (size_t)direct_len;
                after_stream = sp + direct_len;
                endstream = find_bytes(after_stream, (size_t)(e - after_stream),
                                       "endstream", 9);
                if (endstream) after_stream = endstream + 9;
                else after_stream = sp + direct_len;
            } else {
                endstream = find_bytes(sp, (size_t)(e - sp), "endstream", 9);
                if (endstream) {
                    stream_ptr = sp;
                    stream_len = (size_t)(endstream - sp);
                    while (stream_len > 0 &&
                           (sp[stream_len - 1] == '\n' || sp[stream_len - 1] == '\r'))
                        stream_len--;
                    after_stream = endstream + 9;
                } else {
                    stream_ptr = sp;
                    stream_len = (size_t)(e - sp);
                    after_stream = e;
                }
            }
            const unsigned char *eo = find_bytes(after_stream,
                                                 (size_t)(e - after_stream),
                                                 "endobj", 6);
            if (eo) {
                endobj_kw = eo;
                next_pos = (size_t)(eo - d) + 6;
            } else {
                next_pos = (size_t)(after_stream - d);
            }
        } else if (endobj_kw) {
            body_end = endobj_kw;
            next_pos = (size_t)(endobj_kw - d) + 6;
        } else {
            body_end = e;
            next_pos = n;
        }
        if (body_end < d + body_start) body_end = d + body_start;
        if (pdf_obj_add(p, (int)onum, (int)ogen, d + body_start,
                        (size_t)(body_end - (d + body_start)), stream_ptr,
                        stream_len, has_stream)) {
            set_err(err, "ERROR: too many objects or out of memory reading PDF.");
            return -1;
        }
        pos = next_pos > pos ? next_pos : off + 3;
    }
    if (p->nobjs == 0) {
        pdf_finalize_objects(p);
        set_err(err, "ERROR: malformed PDF: no objects found.");
        return -1;
    }
    pdf_finalize_objects(p);
    return 0;
}

// ---- stream decoding -------------------------------------------------------

static int pdf_collect_filters(Pdf *p, const unsigned char *vs,
                               const unsigned char *ve, char filters[][32],
                               int *nf, int maxf, int depth) {
    if (depth > 8) return -1;
    vs = pdf_skip_ws(vs, ve);
    if (vs >= ve) return 0;
    int num = 0, gen = 0;
    if (pdf_value_to_ref(vs, ve, &num, &gen)) {
        PdfObj *o = pdf_lookup(p, num);
        if (!o) return -1;
        return pdf_collect_filters(p, o->body, o->body + o->body_len,
                                   filters, nf, maxf, depth + 1);
    }
    if (*vs == '[') {
        const unsigned char *q = vs + 1;
        while (q < ve) {
            q = pdf_skip_ws(q, ve);
            if (q >= ve || *q == ']') break;
            const unsigned char *ne = pdf_skip_value(q, ve);
            if (ne <= q) break;
            if (pdf_collect_filters(p, q, ne, filters, nf, maxf, depth + 1))
                return -1;
            q = ne;
        }
        return 0;
    }
    if (*vs == '/') {
        if (*nf >= maxf) return -1;
        char name[32];
        const unsigned char *nx = NULL;
        int nl = pdf_name_read(vs, ve, &nx, name, sizeof name);
        if (nl < 0 || (size_t)nl >= sizeof name) return -1;
        snprintf(filters[*nf], 32, "%s", name);
        (*nf)++;
        return 0;
    }
    return -1;
}

static int pdf_decode_stream(Pdf *p, const PdfObj *o, unsigned char **out,
                             size_t *outn, char **err) {
    if (!o->has_stream) {
        set_err(err, "ERROR: malformed PDF: expected a stream object.");
        return -1;
    }
    if (o->stream_len > PDFR_MAX_STREAM) {
        set_err(err, "ERROR: PDF stream exceeds %u MiB limit.",
                PDFR_MAX_STREAM / (1024u * 1024u));
        return -1;
    }
    char filters[8][32];
    int nf = 0;
    const unsigned char *vs = NULL, *ve = NULL;
    if (pdf_dict_find(o->body, o->body_len, "Filter", &vs, &ve)) {
        if (pdf_collect_filters(p, vs, ve, filters, &nf, 8, 0) || nf == 0) {
            set_err(err, "ERROR: unsupported or malformed PDF stream /Filter.");
            return -1;
        }
    }
    size_t curlen = o->stream_len;
    unsigned char *cur = malloc(curlen ? curlen : 1);
    if (!cur) {
        set_err(err, "ERROR: out of memory decoding PDF stream.");
        return -1;
    }
    if (curlen) memcpy(cur, o->stream, curlen);
    for (int i = 0; i < nf; i++) {
        unsigned char *next = NULL;
        size_t nextlen = 0;
        int rc = -1;
        if (!strcmp(filters[i], "FlateDecode") || !strcmp(filters[i], "Fl")) {
            rc = zlib_inflate(cur, curlen, &next, &nextlen, err);
        } else if (!strcmp(filters[i], "ASCIIHexDecode") ||
                   !strcmp(filters[i], "AHx")) {
            rc = ascii_hex_decode(cur, curlen, &next, &nextlen, err);
        } else if (!strcmp(filters[i], "ASCII85Decode") ||
                   !strcmp(filters[i], "A85")) {
            rc = ascii85_decode(cur, curlen, &next, &nextlen, err);
        } else {
            set_err(err, "ERROR: unsupported PDF stream filter /%s.", filters[i]);
        }
        free(cur);
        if (rc) {
            free(next);
            return -1;
        }
        cur = next;
        curlen = nextlen;
    }
    *out = cur;
    *outn = curlen;
    return 0;
}

// ---- object streams and encryption ----------------------------------------

static PdfObj *pdf_lookup_prefix(Pdf *p, int n, int num) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (p->objs[mid].num == num) return &p->objs[mid];
        if (p->objs[mid].num < num) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

static int pdf_next_long(const unsigned char **pp, const unsigned char *e,
                         long *out) {
    const unsigned char *p = pdf_skip_ws(*pp, e);
    int neg = 0;
    if (p < e && (*p == '-' || *p == '+')) {
        neg = (*p == '-');
        p++;
    }
    if (p >= e || *p < '0' || *p > '9') return -1;
    long v = 0;
    while (p < e && *p >= '0' && *p <= '9') {
        v = v * 10 + (*p - '0');
        if (v > 200000000L) return -1;
        p++;
    }
    if (p < e && !pdf_delim(*p)) return -1;
    *out = neg ? -v : v;
    *pp = p;
    return 0;
}

typedef struct {
    int num;
    long off;
} ObjStmEnt;

static int objstm_ent_cmp(const void *a, const void *b) {
    const ObjStmEnt *x = a, *y = b;
    if (x->off != y->off) return x->off < y->off ? -1 : 1;
    return x->num < y->num ? -1 : (x->num > y->num ? 1 : 0);
}

static int pdf_process_objstms(Pdf *p, char **err) {
    int initial = p->nobjs;
    int added = 0;
    for (int i = 0; i < initial; i++) {
        if (!p->objs[i].has_stream) continue;
        PdfObj tmp = p->objs[i];
        if (!pdf_obj_type_is(&tmp, "ObjStm")) continue;
        long nf = 0, first = 0;
        const unsigned char *vs = NULL, *ve = NULL;
        if (!pdf_dict_find(tmp.body, tmp.body_len, "N", &vs, &ve) ||
            pdf_value_int(vs, ve, &nf) || nf <= 0 ||
            nf > PDFR_MAX_OBJECTS) {
            set_err(err, "ERROR: malformed PDF object stream /N.");
            return -1;
        }
        if (!pdf_dict_find(tmp.body, tmp.body_len, "First", &vs, &ve) ||
            pdf_value_int(vs, ve, &first) || first < 0) {
            set_err(err, "ERROR: malformed PDF object stream /First.");
            return -1;
        }
        unsigned char *buf = NULL;
        size_t blen = 0;
        if (pdf_decode_stream(p, &tmp, &buf, &blen, err)) return -1;
        if ((size_t)first > blen) {
            free(buf);
            set_err(err, "ERROR: PDF object stream header exceeds stream length.");
            return -1;
        }
        ObjStmEnt *ents = calloc((size_t)nf, sizeof *ents);
        if (!ents) {
            free(buf);
            set_err(err, "ERROR: out of memory reading PDF object stream.");
            return -1;
        }
        const unsigned char *hp = buf, *he = buf + (size_t)first;
        int bad = 0;
        for (long k = 0; k < nf; k++) {
            long onum = 0, off = 0;
            if (pdf_next_long(&hp, he, &onum) || pdf_next_long(&hp, he, &off) ||
                onum <= 0 || onum > 100000000L || off < 0) {
                bad = 1;
                break;
            }
            ents[k].num = (int)onum;
            ents[k].off = off;
        }
        if (!bad) {
            qsort(ents, (size_t)nf, sizeof *ents, objstm_ent_cmp);
            for (long k = 0; k < nf; k++) {
                if ((size_t)ents[k].off > blen - (size_t)first) { bad = 1; break; }
                size_t s = (size_t)first + (size_t)ents[k].off;
                size_t e = blen;
                if (k + 1 < nf) {
                    if ((size_t)ents[k + 1].off > blen - (size_t)first) {
                        bad = 1;
                        break;
                    }
                    e = (size_t)first + (size_t)ents[k + 1].off;
                }
                if (e < s) { bad = 1; break; }
                if (pdf_lookup_prefix(p, initial, ents[k].num)) continue;
                if (pdf_obj_add(p, ents[k].num, 0, buf + s, e - s,
                                NULL, 0, 0)) {
                    bad = 1;
                    break;
                }
                added = 1;
            }
        }
        free(ents);
        free(buf);
        if (bad) {
            set_err(err, "ERROR: malformed PDF object stream contents.");
            return -1;
        }
    }
    if (added) pdf_finalize_objects(p);
    return 0;
}

static int pdf_check_encrypted(Pdf *p, int *enc) {
    *enc = 0;
    const unsigned char *d = p->data;
    size_t n = p->n, pos = 0;
    while (pos + 7 <= n) {
        const unsigned char *hit = find_bytes(d + pos, n - pos, "trailer", 7);
        if (!hit) break;
        size_t off = (size_t)(hit - d);
        pos = off + 7;
        if (off > 0 && !pdf_delim(d[off - 1])) continue;
        if (pos < n && !pdf_delim(d[pos])) continue;
        const unsigned char *q = pdf_skip_ws(d + pos, d + n);
        const unsigned char *ds = NULL, *de = NULL;
        if (pdf_dict_bounds(q, (size_t)(d + n - q), &ds, &de)) continue;
        const unsigned char *vs = NULL, *ve = NULL;
        if (pdf_dict_find(ds, (size_t)(de - ds), "Encrypt", &vs, &ve)) {
            *enc = 1;
            return 0;
        }
    }
    for (int i = 0; i < p->nobjs; i++) {
        PdfObj *o = &p->objs[i];
        if (!pdf_obj_type_is(o, "XRef")) continue;
        const unsigned char *vs = NULL, *ve = NULL;
        if (pdf_dict_find(o->body, o->body_len, "Encrypt", &vs, &ve)) {
            *enc = 1;
            return 0;
        }
    }
    return 0;
}

// ---- ToUnicode CMaps -------------------------------------------------------

typedef struct {
    uint32_t code;
    uint8_t len;
    uint8_t nout;
    uint32_t out[4];
} CMapMap;

typedef struct {
    uint8_t len;
    uint32_t lo, hi;
} CMapRange;

typedef struct {
    CMapMap *maps;
    int nmaps, capmaps;
    CMapRange *ranges;
    int nranges, capranges;
    int fixed_len;
} CMap;

static void cmap_free(CMap *cm) {
    free(cm->maps);
    free(cm->ranges);
    memset(cm, 0, sizeof *cm);
}

static uint32_t pdf_clean_cp(uint32_t cp) {
    if (cp == 0) return 0;
    if (cp == 0xA0) return ' ';
    if (cp < 0x20 || cp == 0x7F) {
        if (cp == '\t' || cp == '\n' || cp == '\r') return ' ';
        return 0;
    }
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0xFFFD;
    return cp;
}

static int buf_cp(KlBuf *b, uint32_t cp) {
    cp = pdf_clean_cp(cp);
    if (!cp) return 0;
    unsigned char u[4];
    int n = 0;
    if (cp < 0x80) {
        u[0] = (unsigned char)cp;
        n = 1;
    } else if (cp < 0x800) {
        u[0] = (unsigned char)(0xC0 | (cp >> 6));
        u[1] = (unsigned char)(0x80 | (cp & 0x3F));
        n = 2;
    } else if (cp < 0x10000) {
        u[0] = (unsigned char)(0xE0 | (cp >> 12));
        u[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        u[2] = (unsigned char)(0x80 | (cp & 0x3F));
        n = 3;
    } else {
        u[0] = (unsigned char)(0xF0 | (cp >> 18));
        u[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
        u[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        u[3] = (unsigned char)(0x80 | (cp & 0x3F));
        n = 4;
    }
    if (kl_buf_add(b, u, (size_t)n)) return -1;
    return 1;
}

static uint32_t cp1252_byte(unsigned code) {
    static const uint16_t tab[32] = {
        0x20AC, 0, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021,
        0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0, 0x017D, 0,
        0, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
        0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0, 0x017E, 0x0178
    };
    if (code >= 0x80 && code <= 0x9F) return tab[code - 0x80];
    return code;
}

enum { CMT_EOF = 0, CMT_HEX, CMT_WORD, CMT_LBR, CMT_RBR };

typedef struct {
    int type;
    unsigned char hex[64];
    size_t hn;
    int overflow;
    char word[32];
} CmTok;

static int cmap_next(const unsigned char *t, size_t n, size_t *pos,
                     CmTok *tok) {
    const unsigned char *p = t + *pos, *e = t + n;
    for (;;) {
        while (p < e && pdf_space(*p)) p++;
        if (p < e && *p == '%') {
            while (p < e && *p != '\n' && *p != '\r') p++;
            continue;
        }
        break;
    }
    memset(tok, 0, sizeof *tok);
    if (p >= e) {
        *pos = n;
        return 0;
    }
    if (*p == '<') {
        if (p + 1 < e && p[1] == '<') {
            p += 2;
            tok->type = CMT_WORD;
            snprintf(tok->word, sizeof tok->word, "<<");
            *pos = (size_t)(p - t);
            return 1;
        }
        p++;
        int nib = -1;
        while (p < e && *p != '>') {
            unsigned char c = *p++;
            if (pdf_space(c)) continue;
            int v = hex_val(c);
            if (v < 0) continue;
            if (nib < 0) {
                nib = v;
            } else {
                if (tok->hn < sizeof tok->hex) tok->hex[tok->hn++] = (unsigned char)((nib << 4) | v);
                else tok->overflow = 1;
                nib = -1;
            }
        }
        if (nib >= 0) {
            if (tok->hn < sizeof tok->hex) tok->hex[tok->hn++] = (unsigned char)(nib << 4);
            else tok->overflow = 1;
        }
        if (p < e) p++;
        tok->type = CMT_HEX;
        *pos = (size_t)(p - t);
        return 1;
    }
    if (*p == '[') {
        p++;
        tok->type = CMT_LBR;
        *pos = (size_t)(p - t);
        return 1;
    }
    if (*p == ']') {
        p++;
        tok->type = CMT_RBR;
        *pos = (size_t)(p - t);
        return 1;
    }
    if (*p == '(') {
        p = pdf_skip_literal(p, e);
        tok->type = CMT_WORD;
        *pos = (size_t)(p - t);
        return 1;
    }
    if (*p == '/') {
        const unsigned char *nx = NULL;
        if (pdf_name_read(p, e, &nx, NULL, 0) < 0) nx = p + 1;
        p = nx;
        tok->type = CMT_WORD;
        *pos = (size_t)(p - t);
        return 1;
    }
    if (*p == '>' || *p == ')' || *p == '{' || *p == '}') {
        p++;
        tok->type = CMT_WORD;
        *pos = (size_t)(p - t);
        return 1;
    }
    size_t wl = 0;
    while (p < e && !pdf_delim(*p)) {
        if (wl + 1 < sizeof tok->word) tok->word[wl++] = (char)*p;
        p++;
    }
    if (wl == 0) p++;
    tok->word[wl] = 0;
    tok->type = CMT_WORD;
    *pos = (size_t)(p - t);
    return 1;
}

static int cmap_map_cmp(const void *a, const void *b) {
    const CMapMap *x = a, *y = b;
    if (x->len != y->len) return x->len < y->len ? -1 : 1;
    if (x->code != y->code) return x->code < y->code ? -1 : 1;
    return 0;
}

static int cmap_add_map(CMap *cm, uint32_t code, int len,
                        const uint32_t *out, int nout, char **err) {
    if (len < 1 || len > 4 || nout <= 0) return 0;
    if (cm->nmaps >= PDFR_MAX_CMAP_ENT) {
        set_err(err, "ERROR: PDF ToUnicode CMap has too many mappings.");
        return -1;
    }
    if (cm->nmaps == cm->capmaps) {
        int nc = cm->capmaps ? cm->capmaps * 2 : 64;
        if (nc > PDFR_MAX_CMAP_ENT) nc = PDFR_MAX_CMAP_ENT;
        CMapMap *nv = realloc(cm->maps, (size_t)nc * sizeof *nv);
        if (!nv) {
            set_err(err, "ERROR: out of memory reading PDF ToUnicode CMap.");
            return -1;
        }
        cm->maps = nv;
        cm->capmaps = nc;
    }
    CMapMap *m = &cm->maps[cm->nmaps++];
    m->code = code;
    m->len = (uint8_t)len;
    if (nout > 4) nout = 4;
    m->nout = (uint8_t)nout;
    for (int i = 0; i < nout; i++) m->out[i] = out[i];
    return 0;
}

static int cmap_add_range(CMap *cm, int len, uint32_t lo, uint32_t hi,
                          char **err) {
    if (len < 1 || len > 4 || hi < lo) return 0;
    if (cm->nranges >= 1024) {
        set_err(err, "ERROR: PDF ToUnicode CMap has too many codespace ranges.");
        return -1;
    }
    if (cm->nranges == cm->capranges) {
        int nc = cm->capranges ? cm->capranges * 2 : 8;
        CMapRange *nv = realloc(cm->ranges, (size_t)nc * sizeof *nv);
        if (!nv) {
            set_err(err, "ERROR: out of memory reading PDF ToUnicode CMap.");
            return -1;
        }
        cm->ranges = nv;
        cm->capranges = nc;
    }
    cm->ranges[cm->nranges].len = (uint8_t)len;
    cm->ranges[cm->nranges].lo = lo;
    cm->ranges[cm->nranges].hi = hi;
    cm->nranges++;
    return 0;
}

static int cmap_hex_u32(const CmTok *t, uint32_t *out) {
    if (t->overflow || t->hn < 1 || t->hn > 4) return -1;
    uint32_t v = 0;
    for (size_t i = 0; i < t->hn; i++) v = (v << 8) | t->hex[i];
    *out = v;
    return 0;
}

static int cmap_dest_cps(const CmTok *t, uint32_t *out, int max, int *nout) {
    if (t->overflow || (t->hn & 1)) return -1;
    int n = 0;
    for (size_t i = 0; i + 1 < t->hn; i += 2) {
        uint32_t u = ((uint32_t)t->hex[i] << 8) | t->hex[i + 1];
        if (u >= 0xD800 && u <= 0xDBFF && i + 3 < t->hn) {
            uint32_t lo = ((uint32_t)t->hex[i + 2] << 8) | t->hex[i + 3];
            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                u = 0x10000u + ((u - 0xD800u) << 10) + (lo - 0xDC00u);
                i += 2;
            }
        }
        if (n < max) out[n++] = u;
    }
    *nout = n;
    return 0;
}

static int cmap_parse(const unsigned char *t, size_t n, CMap *cm,
                      char **err) {
    size_t pos = 0;
    CmTok tok;
    while (cmap_next(t, n, &pos, &tok)) {
        if (tok.type != CMT_WORD) continue;
        if (!strcmp(tok.word, "begincodespacerange")) {
            for (;;) {
                CmTok a, b;
                if (!cmap_next(t, n, &pos, &a)) goto malformed;
                if (a.type == CMT_WORD && !strcmp(a.word, "endcodespacerange")) break;
                if (a.type != CMT_HEX) continue;
                if (!cmap_next(t, n, &pos, &b) || b.type != CMT_HEX)
                    goto malformed;
                uint32_t lo = 0, hi = 0;
                if (cmap_hex_u32(&a, &lo) || cmap_hex_u32(&b, &hi)) {
                    if (a.hn != b.hn || a.hn > 4) goto malformed;
                    continue;
                }
                if (a.hn != b.hn) goto malformed;
                if (cmap_add_range(cm, (int)a.hn, lo, hi, err)) return -1;
            }
        } else if (!strcmp(tok.word, "beginbfchar")) {
            for (;;) {
                CmTok a, b;
                if (!cmap_next(t, n, &pos, &a)) goto malformed;
                if (a.type == CMT_WORD && !strcmp(a.word, "endbfchar")) break;
                if (a.type != CMT_HEX) continue;
                if (!cmap_next(t, n, &pos, &b) || b.type != CMT_HEX)
                    goto malformed;
                uint32_t code = 0, cps[4];
                int nc = 0;
                if (cmap_hex_u32(&a, &code) || cmap_dest_cps(&b, cps, 4, &nc))
                    continue;
                if (cmap_add_map(cm, code, (int)a.hn, cps, nc, err)) return -1;
            }
        } else if (!strcmp(tok.word, "beginbfrange")) {
            for (;;) {
                CmTok a, b, c;
                if (!cmap_next(t, n, &pos, &a)) goto malformed;
                if (a.type == CMT_WORD && !strcmp(a.word, "endbfrange")) break;
                if (a.type != CMT_HEX) continue;
                if (!cmap_next(t, n, &pos, &b) || b.type != CMT_HEX)
                    goto malformed;
                uint32_t lo = 0, hi = 0;
                if (cmap_hex_u32(&a, &lo) || cmap_hex_u32(&b, &hi)) {
                    if (a.hn != b.hn || a.hn > 4) goto malformed;
                    continue;
                }
                if (a.hn != b.hn) goto malformed;
                if (!cmap_next(t, n, &pos, &c)) goto malformed;
                if (c.type == CMT_WORD && !strcmp(c.word, "endbfrange")) break;
                if (hi < lo) {
                    if (c.type == CMT_LBR) {
                        while (cmap_next(t, n, &pos, &c) && c.type != CMT_RBR) {}
                    }
                    continue;
                }
                uint32_t count = hi - lo + 1;
                if (count > PDFR_MAX_CMAP_ENT ||
                    cm->nmaps + (int)count > PDFR_MAX_CMAP_ENT) {
                    set_err(err, "ERROR: PDF ToUnicode CMap range is too large.");
                    return -1;
                }
                if (c.type == CMT_HEX) {
                    uint32_t base[4];
                    int nb = 0;
                    if (cmap_dest_cps(&c, base, 4, &nb)) continue;
                    if (nb <= 0) continue;
                    for (uint32_t code = lo; code <= hi; code++) {
                        uint32_t cps[4];
                        int nc = nb;
                        for (int j = 0; j < nb; j++) cps[j] = base[j];
                        cps[nc - 1] += code - lo;
                        if (cps[nc - 1] > 0x10FFFF) cps[nc - 1] = 0xFFFD;
                        if (cmap_add_map(cm, code, (int)a.hn, cps, nc, err))
                            return -1;
                    }
                } else if (c.type == CMT_LBR) {
                    uint32_t code = lo;
                    for (;;) {
                        CmTok d;
                        if (!cmap_next(t, n, &pos, &d)) goto malformed;
                        if (d.type == CMT_RBR) break;
                        if (d.type != CMT_HEX) continue;
                        uint32_t cps[4];
                        int nc = 0;
                        if (code <= hi && !cmap_dest_cps(&d, cps, 4, &nc)) {
                            if (cmap_add_map(cm, code, (int)a.hn, cps, nc, err))
                                return -1;
                        }
                        if (code <= hi) code++;
                    }
                } else {
                    goto malformed;
                }
            }
        }
    }
    if (cm->nmaps > 1)
        qsort(cm->maps, (size_t)cm->nmaps, sizeof *cm->maps, cmap_map_cmp);
    return 0;
malformed:
    set_err(err, "ERROR: malformed PDF ToUnicode CMap.");
    return -1;
}

static const CMapMap *cmap_lookup(const CMap *cm, int len, uint32_t code) {
    int lo = 0, hi = cm->nmaps - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        const CMapMap *m = &cm->maps[mid];
        if (m->len == len && m->code == code) return m;
        if (m->len < len || (m->len == len && m->code < code)) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

static int cmap_match_range(const CMap *cm, int len, uint32_t code) {
    for (int i = 0; i < cm->nranges; i++) {
        const CMapRange *r = &cm->ranges[i];
        if ((int)r->len == len && code >= r->lo && code <= r->hi) return 1;
    }
    return 0;
}

static int cmap_decode(const CMap *cm, const unsigned char *s, size_t n,
                       int fallback_simple, KlBuf *out, int *chars,
                       char **err) {
    size_t pos = 0;
    while (pos < n) {
        int len = 0;
        uint32_t code = 0;
        for (int l = 1; l <= 4 && !len; l++) {
            if (pos + (size_t)l > n) break;
            uint32_t c = 0;
            for (int j = 0; j < l; j++) c = (c << 8) | s[pos + (size_t)j];
            if (cm->nranges) {
                if (cmap_match_range(cm, l, c)) {
                    len = l;
                    code = c;
                }
            } else if (l == cm->fixed_len) {
                len = l;
                code = c;
            }
        }
        if (!len) {
            len = cm->fixed_len;
            if (len < 1 || len > 4) len = 1;
            if (pos + (size_t)len > n) len = (int)(n - pos);
            if (len <= 0) break;
            code = 0;
            for (int j = 0; j < len; j++) code = (code << 8) | s[pos + (size_t)j];
        }
        const CMapMap *m = cmap_lookup(cm, len, code);
        if (m) {
            for (int j = 0; j < m->nout; j++) {
                int rc = buf_cp(out, m->out[j]);
                if (rc < 0) {
                    set_err(err, "ERROR: out of memory extracting PDF text.");
                    return -1;
                }
                if (rc > 0) (*chars)++;
            }
        } else if (fallback_simple && len == 1) {
            uint32_t cp = cp1252_byte(code & 0xFF);
            int rc = buf_cp(out, cp);
            if (rc < 0) {
                set_err(err, "ERROR: out of memory extracting PDF text.");
                return -1;
            }
            if (rc > 0) (*chars)++;
        }
        pos += (size_t)len;
    }
    return 0;
}

// ---- fonts and resources ---------------------------------------------------

typedef struct {
    char name[64];
    CMap cm;
    int is_type0;
} PdfFont;

typedef struct {
    PdfFont *v;
    int n, cap;
} PdfFonts;

static void fonts_free(PdfFonts *fs) {
    for (int i = 0; i < fs->n; i++) cmap_free(&fs->v[i].cm);
    free(fs->v);
    memset(fs, 0, sizeof *fs);
}

static int font_parse(Pdf *p, const unsigned char *dict, size_t len,
                      PdfFont *f, char **err) {
    memset(f, 0, sizeof *f);
    f->cm.fixed_len = 1;
    const unsigned char *ds = NULL, *de = NULL;
    if (pdf_dict_bounds(dict, len, &ds, &de)) {
        set_err(err, "ERROR: malformed PDF font dictionary.");
        return -1;
    }
    const unsigned char *vs = NULL, *ve = NULL;
    if (pdf_dict_find(ds, (size_t)(de - ds), "Subtype", &vs, &ve) &&
        pdf_value_name_eq(vs, ve, "Type0")) {
        f->is_type0 = 1;
        f->cm.fixed_len = 2;
    }
    int has_tu = 0;
    if (pdf_dict_find(ds, (size_t)(de - ds), "ToUnicode", &vs, &ve)) {
        int num = 0, gen = 0;
        if (!pdf_value_to_ref(vs, ve, &num, &gen)) {
            set_err(err, "ERROR: malformed PDF font /ToUnicode entry.");
            return -1;
        }
        PdfObj *o = pdf_lookup(p, num);
        if (!o || !o->has_stream) {
            set_err(err, "ERROR: PDF font /ToUnicode references a missing stream.");
            return -1;
        }
        unsigned char *buf = NULL;
        size_t blen = 0;
        if (pdf_decode_stream(p, o, &buf, &blen, err)) return -1;
        int rc = cmap_parse(buf, blen, &f->cm, err);
        free(buf);
        if (rc) {
            cmap_free(&f->cm);
            return -1;
        }
        has_tu = 1;
    }
    if (!has_tu) {
        if (pdf_dict_find(ds, (size_t)(de - ds), "Encoding", &vs, &ve)) {
            vs = pdf_skip_ws(vs, ve);
            if (vs < ve && *vs == '<') {
                set_err(err, "ERROR: PDF font uses a Differences encoding without a ToUnicode map.");
                return -1;
            }
            if (vs < ve && *vs == '/') {
                if (!pdf_value_name_eq(vs, ve, "WinAnsiEncoding") &&
                    !pdf_value_name_eq(vs, ve, "StandardEncoding")) {
                    set_err(err, "ERROR: PDF font uses an unsupported encoding without a ToUnicode map.");
                    return -1;
                }
            }
        }
    }
    return 0;
}

static int fonts_load(Pdf *p, const unsigned char *res_body, size_t res_len,
                      PdfFonts *fs, char **err) {
    memset(fs, 0, sizeof *fs);
    if (!res_body) return 0;
    const unsigned char *vs = NULL, *ve = NULL;
    if (!pdf_dict_find(res_body, res_len, "Font", &vs, &ve)) return 0;
    const unsigned char *fb = NULL;
    size_t fl = 0;
    int num = 0, gen = 0;
    if (pdf_value_to_ref(vs, ve, &num, &gen)) {
        PdfObj *fo = pdf_lookup(p, num);
        if (!fo) {
            set_err(err, "ERROR: PDF page /Font resource references a missing object.");
            return -1;
        }
        fb = fo->body;
        fl = fo->body_len;
    } else {
        vs = pdf_skip_ws(vs, ve);
        if (vs >= ve || !(*vs == '<' && vs + 1 < ve && vs[1] == '<')) {
            set_err(err, "ERROR: malformed PDF /Font resource dictionary.");
            return -1;
        }
        fb = vs;
        fl = (size_t)(ve - vs);
    }
    const unsigned char *ds = NULL, *de = NULL;
    if (pdf_dict_bounds(fb, fl, &ds, &de)) {
        set_err(err, "ERROR: malformed PDF /Font resource dictionary.");
        return -1;
    }
    const unsigned char *q = ds + 2;
    while (q < de) {
        q = pdf_skip_ws(q, de);
        if (q >= de || (q + 1 < de && q[0] == '>' && q[1] == '>')) break;
        if (*q != '/') {
            const unsigned char *nx = pdf_skip_value(q, de);
            if (nx <= q) break;
            q = nx;
            continue;
        }
        char fname[64];
        const unsigned char *nx = NULL;
        int nl = pdf_name_read(q, de, &nx, fname, sizeof fname);
        if (nl < 0) { q++; continue; }
        q = pdf_skip_ws(nx, de);
        const unsigned char *fvs = q;
        const unsigned char *fve = pdf_skip_value(q, de);
        if (fve <= q) break;
        const unsigned char *fbody = NULL;
        size_t fbody_len = 0;
        if (pdf_value_to_ref(fvs, fve, &num, &gen)) {
            PdfObj *fo = pdf_lookup(p, num);
            if (!fo) {
                set_err(err, "ERROR: PDF font resource /%s references a missing object.",
                        fname);
                goto fail;
            }
            fbody = fo->body;
            fbody_len = fo->body_len;
        } else {
            const unsigned char *fstart = pdf_skip_ws(fvs, fve);
            if (fstart >= fve || !(*fstart == '<' && fstart + 1 < fve && fstart[1] == '<')) {
                set_err(err, "ERROR: malformed PDF font resource /%s.", fname);
                goto fail;
            }
            fbody = fstart;
            fbody_len = (size_t)(fve - fstart);
        }
        if (fs->n == fs->cap) {
            int nc = fs->cap ? fs->cap * 2 : 8;
            PdfFont *nv = realloc(fs->v, (size_t)nc * sizeof *nv);
            if (!nv) {
                set_err(err, "ERROR: out of memory reading PDF resources.");
                goto fail;
            }
            fs->v = nv;
            fs->cap = nc;
        }
        PdfFont *f = &fs->v[fs->n];
        if (font_parse(p, fbody, fbody_len, f, err)) goto fail;
        snprintf(f->name, sizeof f->name, "%s", fname);
        fs->n++;
        q = fve;
    }
    return 0;
fail:
    fonts_free(fs);
    return -1;
}

static int fonts_find(const PdfFonts *fs, const char *name) {
    for (int i = 0; i < fs->n; i++)
        if (!strcmp(fs->v[i].name, name)) return i;
    return -1;
}

// ---- page tree -------------------------------------------------------------

typedef struct {
    int objnum;
    const unsigned char *inline_p;
    size_t inline_len;
} ResSpec;

typedef struct {
    int objnum;
    ResSpec res;
} PdfPage;

typedef struct {
    PdfPage *v;
    int n, cap;
} PdfPages;

static void pages_free(PdfPages *pg) {
    free(pg->v);
    memset(pg, 0, sizeof *pg);
}

static int res_from_value(const unsigned char *vs, const unsigned char *ve,
                          ResSpec *out) {
    memset(out, 0, sizeof *out);
    int num = 0, gen = 0;
    if (pdf_value_to_ref(vs, ve, &num, &gen)) {
        if (num <= 0) return -1;
        out->objnum = num;
        return 0;
    }
    vs = pdf_skip_ws(vs, ve);
    if (vs < ve && *vs == '<' && vs + 1 < ve && vs[1] == '<') {
        out->inline_p = vs;
        out->inline_len = (size_t)(ve - vs);
        return 0;
    }
    return -1;
}

typedef struct {
    Pdf *p;
    PdfPages pages;
    int *vis;
    int nvis, capvis;
    char **err;
} PageWalk;

static int walk_seen(PageWalk *w, int num) {
    for (int i = 0; i < w->nvis; i++)
        if (w->vis[i] == num) return 1;
    if (w->nvis == w->capvis) {
        int nc = w->capvis ? w->capvis * 2 : 16;
        int *nv = realloc(w->vis, (size_t)nc * sizeof *nv);
        if (!nv) return -1;
        w->vis = nv;
        w->capvis = nc;
    }
    w->vis[w->nvis++] = num;
    return 0;
}

static int walk_page_node(PageWalk *w, int objnum, ResSpec inherited, int depth) {
    if (depth > 64) {
        set_err(w->err, "ERROR: PDF page tree is nested too deeply.");
        return -1;
    }
    int seen = walk_seen(w, objnum);
    if (seen < 0) {
        set_err(w->err, "ERROR: out of memory walking PDF page tree.");
        return -1;
    }
    if (seen > 0) return 0;
    PdfObj *o = pdf_lookup(w->p, objnum);
    if (!o) {
        set_err(w->err, "ERROR: PDF page tree references a missing object %d.", objnum);
        return -1;
    }
    ResSpec res = inherited;
    const unsigned char *vs = NULL, *ve = NULL;
    if (pdf_dict_find(o->body, o->body_len, "Resources", &vs, &ve)) {
        if (res_from_value(vs, ve, &res)) {
            set_err(w->err, "ERROR: malformed /Resources in PDF page tree.");
            return -1;
        }
    }
    int is_pages = pdf_obj_type_is(o, "Pages");
    int is_page = pdf_obj_type_is(o, "Page");
    const unsigned char *kvs = NULL, *kve = NULL;
    int has_kids = pdf_dict_find(o->body, o->body_len, "Kids", &kvs, &kve);
    const unsigned char *cvs = NULL, *cve = NULL;
    int has_contents = pdf_dict_find(o->body, o->body_len, "Contents", &cvs, &cve);
    if (is_pages || (!is_page && has_kids)) {
        if (!has_kids) return 0;
        kvs = pdf_skip_ws(kvs, kve);
        if (kvs >= kve || *kvs != '[') {
            set_err(w->err, "ERROR: malformed PDF /Kids array.");
            return -1;
        }
        const unsigned char *q = kvs + 1;
        while (q < kve) {
            q = pdf_skip_ws(q, kve);
            if (q >= kve || *q == ']') break;
            const unsigned char *qe = pdf_skip_value(q, kve);
            if (qe <= q) break;
            int knum = 0, kgen = 0;
            if (!pdf_value_to_ref(q, qe, &knum, &kgen)) {
                set_err(w->err, "ERROR: malformed PDF /Kids reference.");
                return -1;
            }
            if (walk_page_node(w, knum, res, depth + 1)) return -1;
            q = qe;
        }
        return 0;
    }
    if (!is_page && !has_contents) {
        set_err(w->err, "ERROR: malformed PDF page tree object %d.", objnum);
        return -1;
    }
    if (w->pages.n >= PDFR_MAX_PAGES) {
        set_err(w->err, "ERROR: PDF has too many pages (limit %d).", PDFR_MAX_PAGES);
        return -1;
    }
    if (w->pages.n == w->pages.cap) {
        int nc = w->pages.cap ? w->pages.cap * 2 : 16;
        PdfPage *nv = realloc(w->pages.v, (size_t)nc * sizeof *nv);
        if (!nv) {
            set_err(w->err, "ERROR: out of memory reading PDF pages.");
            return -1;
        }
        w->pages.v = nv;
        w->pages.cap = nc;
    }
    w->pages.v[w->pages.n].objnum = objnum;
    w->pages.v[w->pages.n].res = res;
    w->pages.n++;
    return 0;
}

static int pdf_collect_pages(Pdf *p, PdfPages *pages, char **err) {
    memset(pages, 0, sizeof *pages);
    PageWalk w;
    memset(&w, 0, sizeof w);
    w.p = p;
    w.err = err;
    int root = 0;
    for (int i = 0; i < p->nobjs; i++) {
        if (!pdf_obj_type_is(&p->objs[i], "Catalog")) continue;
        const unsigned char *vs = NULL, *ve = NULL;
        if (!pdf_dict_find(p->objs[i].body, p->objs[i].body_len,
                           "Pages", &vs, &ve)) {
            set_err(err, "ERROR: PDF catalog has no /Pages tree.");
            free(w.vis);
            return -1;
        }
        int num = 0, gen = 0;
        if (!pdf_value_to_ref(vs, ve, &num, &gen) || num <= 0) {
            set_err(err, "ERROR: malformed PDF catalog /Pages reference.");
            free(w.vis);
            return -1;
        }
        root = num;
        break;
    }
    if (!root) {
        for (int i = 0; i < p->nobjs; i++) {
            if (!pdf_obj_type_is(&p->objs[i], "Pages")) continue;
            const unsigned char *ps = NULL, *pe = NULL;
            if (pdf_dict_find(p->objs[i].body, p->objs[i].body_len,
                              "Parent", &ps, &pe))
                continue;
            root = p->objs[i].num;
            break;
        }
    }
    if (!root) {
        set_err(err, "ERROR: malformed PDF: no page tree found.");
        free(w.vis);
        return -1;
    }
    ResSpec none;
    memset(&none, 0, sizeof none);
    int rc = walk_page_node(&w, root, none, 0);
    free(w.vis);
    if (rc) {
        pages_free(&w.pages);
        return -1;
    }
    *pages = w.pages;
    if (pages->n == 0) {
        pages_free(pages);
        set_err(err, "ERROR: PDF has no pages.");
        return -1;
    }
    return 0;
}

// ---- content stream lexer --------------------------------------------------

enum { CV_NUM = 1, CV_STR, CV_NAME, CV_ARR };

typedef struct CVal {
    int kind;
    double num;
    KlBuf str;
    struct CVal *items;
    int nitems, capitems;
} CVal;

static void cval_free(CVal *v) {
    if (!v) return;
    if (v->kind == CV_STR || v->kind == CV_NAME) kl_buf_free(&v->str);
    if (v->kind == CV_ARR) {
        for (int i = 0; i < v->nitems; i++) cval_free(&v->items[i]);
        free(v->items);
    }
    memset(v, 0, sizeof *v);
}

enum { CT_EOF = 0, CT_NUM, CT_STR, CT_NAME, CT_LBR, CT_RBR, CT_OP };

typedef struct {
    int type;
    double num;
    KlBuf str;
    char op[48];
} CTok;

typedef struct {
    const unsigned char *p, *e;
} CLex;

static void cl_skip(CLex *lx) {
    lx->p = pdf_skip_ws(lx->p, lx->e);
}

static int cl_num(const char *s, double *out) {
    size_t i = 0, n = strlen(s);
    if (i < n && (s[i] == '+' || s[i] == '-')) i++;
    int digits = 0;
    while (i < n && isdigit((unsigned char)s[i])) { i++; digits++; }
    if (i < n && s[i] == '.') {
        i++;
        while (i < n && isdigit((unsigned char)s[i])) { i++; digits++; }
    }
    if (!digits || i != n) return 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (!end || *end) return 0;
    *out = v;
    return 1;
}

static KlBuf cl_read_literal(CLex *lx) {
    KlBuf b = {0};
    const unsigned char *p = lx->p;
    if (p < lx->e && *p == '(') p++;
    int depth = 1;
    while (p < lx->e && depth > 0) {
        unsigned char c = *p++;
        if (c == '\\') {
            if (p >= lx->e) break;
            c = *p++;
            if (c == 'n') kl_buf_c(&b, '\n');
            else if (c == 'r') kl_buf_c(&b, '\r');
            else if (c == 't') kl_buf_c(&b, '\t');
            else if (c == 'b') kl_buf_c(&b, '\b');
            else if (c == 'f') kl_buf_c(&b, '\f');
            else if (c == '(' || c == ')' || c == '\\') kl_buf_c(&b, (char)c);
            else if (c >= '0' && c <= '7') {
                int v = c - '0';
                for (int k = 0; k < 2 && p < lx->e && *p >= '0' && *p <= '7'; k++) {
                    v = (v << 3) | (*p - '0');
                    p++;
                }
                kl_buf_c(&b, (char)(v & 0xFF));
            } else if (c == '\r') {
                if (p < lx->e && *p == '\n') p++;
            } else if (c == '\n') {
                // line continuation: no byte emitted
            } else {
                kl_buf_c(&b, (char)c);
            }
        } else if (c == '(') {
            depth++;
            kl_buf_c(&b, '(');
        } else if (c == ')') {
            depth--;
            if (depth > 0) kl_buf_c(&b, ')');
        } else {
            kl_buf_c(&b, (char)c);
        }
    }
    lx->p = p;
    return b;
}

static int cl_token(CLex *lx, CTok *t) {
    memset(t, 0, sizeof *t);
    cl_skip(lx);
    const unsigned char *p = lx->p, *e = lx->e;
    if (p >= e) {
        t->type = CT_EOF;
        return 0;
    }
    if (*p == '(') {
        t->str = cl_read_literal(lx);
        t->type = CT_STR;
        return 1;
    }
    if (*p == '<') {
        if (p + 1 < e && p[1] == '<') {
            const unsigned char *q = pdf_skip_value(p, e);
            lx->p = q > p ? q : p + 2;
            t->type = CT_OP;
            t->op[0] = 0;
            return 1;
        }
        p++;
        int nib = -1;
        while (p < e && *p != '>') {
            unsigned char c = *p++;
            if (pdf_space(c)) continue;
            int v = hex_val(c);
            if (v < 0) continue;
            if (nib < 0) nib = v;
            else {
                kl_buf_c(&t->str, (char)((nib << 4) | v));
                nib = -1;
            }
        }
        if (nib >= 0) kl_buf_c(&t->str, (char)(nib << 4));
        if (p < e) p++;
        lx->p = p;
        t->type = CT_STR;
        return 1;
    }
    if (*p == '[') {
        lx->p = p + 1;
        t->type = CT_LBR;
        return 1;
    }
    if (*p == ']') {
        lx->p = p + 1;
        t->type = CT_RBR;
        return 1;
    }
    if (*p == '/') {
        p++;
        while (p < e && !pdf_delim(*p)) {
            unsigned char c = *p++;
            if (c == '#' && p + 1 < e) {
                int a = hex_val(p[0]), b = hex_val(p[1]);
                if (a >= 0 && b >= 0) {
                    c = (unsigned char)((a << 4) | b);
                    p += 2;
                }
            }
            kl_buf_c(&t->str, (char)c);
        }
        lx->p = p;
        t->type = CT_NAME;
        return 1;
    }
    if (pdf_delim(*p)) {
        lx->p = p + 1;
        t->type = CT_OP;
        t->op[0] = (char)*p;
        t->op[1] = 0;
        return 1;
    }
    char word[48];
    size_t wl = 0;
    int truncated = 0;
    while (p < e && !pdf_delim(*p)) {
        if (wl + 1 < sizeof word) word[wl++] = (char)*p;
        else truncated = 1;
        p++;
    }
    word[wl] = 0;
    lx->p = p;
    if (!truncated && cl_num(word, &t->num)) {
        t->type = CT_NUM;
        return 1;
    }
    t->type = CT_OP;
    if (truncated) snprintf(t->op, sizeof t->op, "?");
    else snprintf(t->op, sizeof t->op, "%s", word);
    return 1;
}

static void cval_from_tok(CVal *v, CTok *t) {
    memset(v, 0, sizeof *v);
    if (t->type == CT_NUM) {
        v->kind = CV_NUM;
        v->num = t->num;
    } else if (t->type == CT_STR) {
        v->kind = CV_STR;
        v->str = t->str;
        memset(&t->str, 0, sizeof t->str);
    } else if (t->type == CT_NAME) {
        v->kind = CV_NAME;
        v->str = t->str;
        memset(&t->str, 0, sizeof t->str);
    }
}

static int cval_push(CVal *arr, CVal *item) {
    if (arr->nitems == arr->capitems) {
        int nc = arr->capitems ? arr->capitems * 2 : 8;
        CVal *nv = realloc(arr->items, (size_t)nc * sizeof *nv);
        if (!nv) return -1;
        arr->items = nv;
        arr->capitems = nc;
    }
    arr->items[arr->nitems++] = *item;
    memset(item, 0, sizeof *item);
    return 0;
}

static int cl_parse_array(CLex *lx, CVal *v, int depth, char **err) {
    memset(v, 0, sizeof *v);
    v->kind = CV_ARR;
    if (depth > 16) {
        set_err(err, "ERROR: PDF content array is nested too deeply.");
        return -1;
    }
    for (;;) {
        CTok t;
        if (!cl_token(lx, &t)) {
            kl_buf_free(&t.str);
            set_err(err, "ERROR: malformed PDF content array.");
            return -1;
        }
        if (t.type == CT_RBR) {
            kl_buf_free(&t.str);
            return 0;
        }
        if (t.type == CT_LBR) {
            CVal child;
            kl_buf_free(&t.str);
            if (cl_parse_array(lx, &child, depth + 1, err) ||
                cval_push(v, &child)) {
                cval_free(&child);
                set_err(err, "ERROR: out of memory parsing PDF content.");
                return -1;
            }
        } else if (t.type == CT_NUM || t.type == CT_STR || t.type == CT_NAME) {
            CVal child;
            cval_from_tok(&child, &t);
            kl_buf_free(&t.str);
            if (cval_push(v, &child)) {
                cval_free(&child);
                set_err(err, "ERROR: out of memory parsing PDF content.");
                return -1;
            }
        } else {
            kl_buf_free(&t.str);
        }
    }
}

static void cl_skip_inline_image(CLex *lx) {
    const unsigned char *p = lx->p, *e = lx->e;
    while (p + 1 < e) {
        if (p[0] == 'E' && p[1] == 'I' &&
            (p + 2 >= e || pdf_space(p[2])) &&
            (p == lx->p || pdf_space(p[-1]))) {
            lx->p = p + 2;
            return;
        }
        p++;
    }
    lx->p = e;
}

// ---- page content interpreter ----------------------------------------------

typedef struct {
    KlBuf *out;
    const PdfFonts *fonts;
    int cur_font;
    double font_size;
    double leading;
    double line_x, line_y;
    double last_x, last_y, last_end_x;
    int have_pos;
    int chars;
} PageCtx;

static int out_last(const KlBuf *b) {
    return b->n ? (unsigned char)b->p[b->n - 1] : -1;
}

static int ctx_newline(PageCtx *c) {
    if (c->out->n && out_last(c->out) != '\n') {
        if (kl_buf_c(c->out, '\n')) return -1;
    }
    c->have_pos = 0;
    return 0;
}

static int ctx_space(PageCtx *c) {
    if (!c->out->n) return 0;
    int last = out_last(c->out);
    if (last < 0 || pdf_space((unsigned char)last) || last == '\n') return 0;
    if (kl_buf_c(c->out, ' ')) return -1;
    c->chars++;
    c->last_end_x += (c->font_size > 0 ? c->font_size : 11.0) * 0.5;
    return 0;
}

static int ctx_move_to(PageCtx *c, double x, double y) {
    double sz = c->font_size > 0 ? c->font_size : 11.0;
    if (c->have_pos && c->out->n) {
        double dy = y - c->last_y;
        if (dy > sz * 0.25 || dy < -sz * 0.25) {
            int had_blank = c->out->n > 1 && c->out->p[c->out->n - 2] == '\n';
            if (fabs(dy) > sz * 2.4 && !had_blank && out_last(c->out) == '\n') {
                if (kl_buf_c(c->out, '\n')) return -1;
            }
            if (ctx_newline(c)) return -1;
        } else if (x > c->last_end_x + sz * 0.15) {
            if (ctx_space(c)) return -1;
        } else if (x + sz < c->last_x) {
            if (ctx_newline(c)) return -1;
        }
    }
    c->last_x = x;
    c->last_y = y;
    c->last_end_x = x;
    c->have_pos = 1;
    return 0;
}

static int blen_append(KlBuf *out, const KlBuf *add, char **err) {
    if (out->n + add->n > PDFR_MAX_TEXT) {
        set_err(err, "ERROR: PDF text is too large to extract (limit %u MiB).",
                PDFR_MAX_TEXT / (1024u * 1024u));
        return -1;
    }
    if (add->n && kl_buf_add(out, add->p, add->n)) {
        set_err(err, "ERROR: out of memory extracting PDF text.");
        return -1;
    }
    return 0;
}

static int ctx_show(PageCtx *c, const unsigned char *s, size_t n, char **err) {
    const PdfFont *font = NULL;
    if (c->cur_font >= 0 && c->cur_font < c->fonts->n)
        font = &c->fonts->v[c->cur_font];
    CMap fallback;
    memset(&fallback, 0, sizeof fallback);
    fallback.fixed_len = 1;
    const CMap *cm = font ? &font->cm : &fallback;
    int simple = font ? !font->is_type0 : 1;
    KlBuf dec = {0};
    int chars = 0;
    if (cmap_decode(cm, s, n, simple, &dec, &chars, err)) {
        kl_buf_free(&dec);
        return -1;
    }
    if (chars > 0) {
        if (!c->have_pos) {
            c->last_x = c->line_x;
            c->last_y = c->line_y;
            c->last_end_x = c->line_x;
            c->have_pos = 1;
        }
        if (blen_append(c->out, &dec, err)) {
            kl_buf_free(&dec);
            return -1;
        }
        c->chars += chars;
        double sz = c->font_size > 0 ? c->font_size : 11.0;
        c->last_end_x += (double)chars * sz * 0.5;
        c->last_y = c->line_y;
    }
    kl_buf_free(&dec);
    return 0;
}

static int ctx_show_val(PageCtx *c, const CVal *v, char **err) {
    if (v->kind != CV_STR) return 0;
    return ctx_show(c, (const unsigned char *)(v->str.p ? v->str.p : ""),
                    v->str.n, err);
}

static int op_push(CVal **ops, int *n, int *cap, CVal *v) {
    if (*n == *cap) {
        int nc = *cap ? *cap * 2 : 8;
        CVal *nv = realloc(*ops, (size_t)nc * sizeof *nv);
        if (!nv) return -1;
        *ops = nv;
        *cap = nc;
    }
    (*ops)[(*n)++] = *v;
    memset(v, 0, sizeof *v);
    return 0;
}

static int dispatch_op(CLex *lx, PageCtx *c, const char *op, CVal *ops,
                       int n, char **err) {
    if (!strcmp(op, "BI")) {
        cl_skip_inline_image(lx);
        return 0;
    }
    if (!strcmp(op, "BT")) {
        c->line_x = c->line_y = 0;
        return 0;
    }
    if (!strcmp(op, "Tf")) {
        if (n < 2 || ops[n - 2].kind != CV_NAME || ops[n - 1].kind != CV_NUM)
            return 0;
        char fname[80];
        size_t fl = ops[n - 2].str.n;
        if (fl >= sizeof fname) fl = sizeof fname - 1;
        if (fl && ops[n - 2].str.p)
            memcpy(fname, ops[n - 2].str.p, fl);
        fname[fl] = 0;
        int idx = fonts_find(c->fonts, fname);
        if (idx < 0) {
            set_err(err, "ERROR: PDF page uses font /%s without a matching resource.",
                    fname);
            return -1;
        }
        c->cur_font = idx;
        double sz = ops[n - 1].num;
        if (sz < 0) sz = -sz;
        c->font_size = sz > 0.01 ? sz : 11.0;
        return 0;
    }
    if (!strcmp(op, "Tj")) {
        if (n >= 1 && ops[n - 1].kind == CV_STR)
            return ctx_show_val(c, &ops[n - 1], err);
        return 0;
    }
    if (!strcmp(op, "TJ")) {
        if (n >= 1 && ops[n - 1].kind == CV_ARR) {
            const CVal *arr = &ops[n - 1];
            for (int i = 0; i < arr->nitems; i++) {
                const CVal *item = &arr->items[i];
                if (item->kind == CV_STR) {
                    if (ctx_show_val(c, item, err)) return -1;
                } else if (item->kind == CV_NUM && item->num <= -120.0) {
                    if (ctx_space(c)) {
                        set_err(err, "ERROR: out of memory extracting PDF text.");
                        return -1;
                    }
                }
            }
        }
        return 0;
    }
    if (!strcmp(op, "'")) {
        if (ctx_newline(c)) {
            set_err(err, "ERROR: out of memory extracting PDF text.");
            return -1;
        }
        c->line_y -= c->leading;
        if (n >= 1 && ops[n - 1].kind == CV_STR)
            return ctx_show_val(c, &ops[n - 1], err);
        return 0;
    }
    if (!strcmp(op, "\"")) {
        if (ctx_newline(c)) {
            set_err(err, "ERROR: out of memory extracting PDF text.");
            return -1;
        }
        c->line_y -= c->leading;
        if (n >= 1 && ops[n - 1].kind == CV_STR)
            return ctx_show_val(c, &ops[n - 1], err);
        return 0;
    }
    if (!strcmp(op, "Td") || !strcmp(op, "TD")) {
        if (n < 2 || ops[n - 2].kind != CV_NUM || ops[n - 1].kind != CV_NUM)
            return 0;
        double dx = ops[n - 2].num, dy = ops[n - 1].num;
        c->line_x += dx;
        c->line_y += dy;
        if (!strcmp(op, "TD")) c->leading = -dy;
        if (dy > 0.01 || dy < -0.01) {
            if (ctx_newline(c)) {
                set_err(err, "ERROR: out of memory extracting PDF text.");
                return -1;
            }
        } else if (dx != 0) {
            if (ctx_move_to(c, c->line_x, c->line_y)) {
                set_err(err, "ERROR: out of memory extracting PDF text.");
                return -1;
            }
        }
        return 0;
    }
    if (!strcmp(op, "Tm")) {
        if (n < 6) return 0;
        int ok = 1;
        for (int i = n - 6; i < n; i++)
            if (ops[i].kind != CV_NUM) ok = 0;
        if (!ok) return 0;
        double x = ops[n - 2].num, y = ops[n - 1].num;
        c->line_x = x;
        c->line_y = y;
        if (ctx_move_to(c, x, y)) {
            set_err(err, "ERROR: out of memory extracting PDF text.");
            return -1;
        }
        return 0;
    }
    if (!strcmp(op, "T*")) {
        if (ctx_newline(c)) {
            set_err(err, "ERROR: out of memory extracting PDF text.");
            return -1;
        }
        c->line_y -= c->leading;
        return 0;
    }
    if (!strcmp(op, "TL")) {
        if (n >= 1 && ops[n - 1].kind == CV_NUM)
            c->leading = ops[n - 1].num;
        return 0;
    }
    return 0;
}

static int content_append_value(Pdf *p, const unsigned char *vs,
                                const unsigned char *ve, KlBuf *out,
                                int depth, char **err) {
    if (depth > 8) {
        set_err(err, "ERROR: PDF /Contents nesting is too deep.");
        return -1;
    }
    vs = pdf_skip_ws(vs, ve);
    if (vs >= ve) return 0;
    int num = 0, gen = 0;
    if (pdf_value_to_ref(vs, ve, &num, &gen)) {
        PdfObj *o = pdf_lookup(p, num);
        if (!o) {
            set_err(err, "ERROR: PDF /Contents references a missing object %d.", num);
            return -1;
        }
        if (o->has_stream) {
            unsigned char *buf = NULL;
            size_t blen = 0;
            if (pdf_decode_stream(p, o, &buf, &blen, err)) return -1;
            if (blen > PDFR_MAX_STREAM - out->n - 1) {
                free(buf);
                set_err(err, "ERROR: PDF page content is too large to extract.");
                return -1;
            }
            if (out->n && out->p[out->n - 1] != '\n') {
                if (kl_buf_c(out, '\n')) {
                    free(buf);
                    set_err(err, "ERROR: out of memory extracting PDF text.");
                    return -1;
                }
            }
            if (kl_buf_add(out, buf, blen)) {
                free(buf);
                set_err(err, "ERROR: out of memory extracting PDF text.");
                return -1;
            }
            free(buf);
            if (out->n && out->p[out->n - 1] != '\n' && kl_buf_c(out, '\n')) {
                set_err(err, "ERROR: out of memory extracting PDF text.");
                return -1;
            }
            return 0;
        }
        if (o->body_len > 0 && o->body[0] == '[')
            return content_append_value(p, o->body, o->body + o->body_len,
                                        out, depth + 1, err);
        set_err(err, "ERROR: PDF /Contents object %d is not a stream.", num);
        return -1;
    }
    if (*vs == '[') {
        const unsigned char *q = vs + 1;
        while (q < ve) {
            q = pdf_skip_ws(q, ve);
            if (q >= ve || *q == ']') break;
            const unsigned char *qe = pdf_skip_value(q, ve);
            if (qe <= q) break;
            if (content_append_value(p, q, qe, out, depth + 1, err)) return -1;
            q = qe;
        }
        return 0;
    }
    if (ve - vs >= 4 && !memcmp(vs, "null", 4)) return 0;
    set_err(err, "ERROR: malformed PDF /Contents value.");
    return -1;
}

static int extract_page(Pdf *p, const PdfPage *pg, KlBuf *out, char **err) {
    PdfObj *o = pdf_lookup(p, pg->objnum);
    if (!o) {
        set_err(err, "ERROR: PDF page object %d disappeared.", pg->objnum);
        return -1;
    }
    const unsigned char *rb = NULL;
    size_t rl = 0;
    if (pg->res.objnum) {
        PdfObj *ro = pdf_lookup(p, pg->res.objnum);
        if (!ro) {
            set_err(err, "ERROR: PDF page resources reference a missing object.");
            return -1;
        }
        rb = ro->body;
        rl = ro->body_len;
    } else if (pg->res.inline_p) {
        rb = pg->res.inline_p;
        rl = pg->res.inline_len;
    }
    PdfFonts fonts;
    if (fonts_load(p, rb, rl, &fonts, err)) return -1;
    KlBuf content = {0};
    const unsigned char *vs = NULL, *ve = NULL;
    if (pdf_dict_find(o->body, o->body_len, "Contents", &vs, &ve)) {
        if (content_append_value(p, vs, ve, &content, 0, err)) {
            kl_buf_free(&content);
            fonts_free(&fonts);
            return -1;
        }
    }
    static const unsigned char empty[] = "";
    const unsigned char *cp = content.p ? (const unsigned char *)content.p : empty;
    CLex lx = { cp, cp + content.n };
    PageCtx c;
    memset(&c, 0, sizeof c);
    c.out = out;
    c.fonts = &fonts;
    c.cur_font = -1;
    c.font_size = 11.0;
    c.leading = 12.0;
    CVal *ops = NULL;
    int nops = 0, capops = 0;
    int rc = 0;
    for (;;) {
        CTok t;
        if (!cl_token(&lx, &t)) break;
        if (t.type == CT_NUM || t.type == CT_STR || t.type == CT_NAME) {
            CVal v;
            cval_from_tok(&v, &t);
            kl_buf_free(&t.str);
            if (op_push(&ops, &nops, &capops, &v)) {
                cval_free(&v);
                set_err(err, "ERROR: out of memory parsing PDF content stream.");
                rc = -1;
                break;
            }
        } else if (t.type == CT_LBR) {
            kl_buf_free(&t.str);
            CVal arr;
            if (cl_parse_array(&lx, &arr, 0, err)) {
                rc = -1;
                break;
            }
            if (op_push(&ops, &nops, &capops, &arr)) {
                cval_free(&arr);
                set_err(err, "ERROR: out of memory parsing PDF content stream.");
                rc = -1;
                break;
            }
        } else if (t.type == CT_OP) {
            if (t.op[0] && dispatch_op(&lx, &c, t.op, ops, nops, err))
                rc = -1;
            kl_buf_free(&t.str);
            for (int i = 0; i < nops; i++) cval_free(&ops[i]);
            nops = 0;
            if (rc) break;
        } else {
            kl_buf_free(&t.str);
        }
    }
    for (int i = 0; i < nops; i++) cval_free(&ops[i]);
    free(ops);
    kl_buf_free(&content);
    fonts_free(&fonts);
    if (rc == 0) {
        while (out->n > 0) {
            char ch = out->p[out->n - 1];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                out->n--;
                out->p[out->n] = 0;
            } else {
                break;
            }
        }
    }
    return rc;
}

// ---- public entry ----------------------------------------------------------

static int pdf_finalize_text(const KlBuf *in, KlBuf *out, char **err) {
    for (size_t i = 0; i < in->n; i++) {
        unsigned char ch = (unsigned char)in->p[i];
        if (ch == '\r') continue;
        if (ch == '\t') ch = ' ';
        if (ch == '\n') {
            while (out->n > 0 &&
                   (out->p[out->n - 1] == ' ' || out->p[out->n - 1] == '\t'))
                out->n--;
            if (out->n == 0) continue;
            int nl = 0;
            for (size_t k = out->n; k > 0 && out->p[k - 1] == '\n'; k--) nl++;
            if (nl < 2 && kl_buf_c(out, '\n')) goto oom;
        } else {
            if (kl_buf_c(out, (char)ch)) goto oom;
        }
    }
    while (out->n > 0) {
        char ch = out->p[out->n - 1];
        if (ch == ' ' || ch == '\t' || ch == '\n') {
            out->n--;
            out->p[out->n] = 0;
        } else {
            break;
        }
    }
    int visible = 0;
    for (size_t i = 0; i < out->n; i++)
        if (!pdf_space((unsigned char)out->p[i])) { visible = 1; break; }
    if (!visible) {
        set_err(err, "ERROR: PDF has no extractable text (it may be scanned images or use an unsupported encoding).");
        return -1;
    }
    return 0;
oom:
    set_err(err, "ERROR: out of memory extracting PDF text.");
    return -1;
}

int agent_pdf_extract(const unsigned char *data, size_t n, char **out,
                      char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (!data || n < 8) {
        set_err(err, "ERROR: malformed PDF: file is too short.");
        return -1;
    }
    size_t hlim = n < 1024 ? n : 1024;
    if (!find_bytes(data, hlim, "%PDF-", 5)) {
        set_err(err, "ERROR: not a PDF file.");
        return -1;
    }
    Pdf p;
    memset(&p, 0, sizeof p);
    p.data = data;
    p.n = n;
    if (pdf_scan_objects(&p, err)) {
        pdf_free(&p);
        return -1;
    }
    int enc = 0;
    pdf_check_encrypted(&p, &enc);
    if (enc) {
        pdf_free(&p);
        set_err(err, "ERROR: encrypted PDF is not supported.");
        return -1;
    }
    if (pdf_process_objstms(&p, err)) {
        pdf_free(&p);
        return -1;
    }
    PdfPages pages;
    if (pdf_collect_pages(&p, &pages, err)) {
        pdf_free(&p);
        return -1;
    }
    KlBuf text = {0};
    for (int i = 0; i < pages.n; i++) {
        KlBuf pg = {0};
        if (extract_page(&p, &pages.v[i], &pg, err)) {
            kl_buf_free(&pg);
            kl_buf_free(&text);
            pages_free(&pages);
            pdf_free(&p);
            return -1;
        }
        if (pg.n > 0) {
            if (text.n > 0) {
                if (text.p[text.n - 1] != '\n' && kl_buf_c(&text, '\n')) goto oom;
                if (kl_buf_c(&text, '\n')) goto oom;
            }
            if (text.n + pg.n > PDFR_MAX_TEXT) {
                kl_buf_free(&pg);
                kl_buf_free(&text);
                pages_free(&pages);
                pdf_free(&p);
                set_err(err, "ERROR: PDF text is too large to extract (limit %u MiB).",
                        PDFR_MAX_TEXT / (1024u * 1024u));
                return -1;
            }
            if (kl_buf_add(&text, pg.p, pg.n)) {
                kl_buf_free(&pg);
                goto oom;
            }
        }
        kl_buf_free(&pg);
    }
    pages_free(&pages);
    pdf_free(&p);
    KlBuf clean = {0};
    if (pdf_finalize_text(&text, &clean, err)) {
        kl_buf_free(&text);
        kl_buf_free(&clean);
        return -1;
    }
    kl_buf_free(&text);
    if (out) {
        *out = clean.p;
    } else {
        kl_buf_free(&clean);
    }
    return 0;
oom:
    kl_buf_free(&text);
    pages_free(&pages);
    pdf_free(&p);
    set_err(err, "ERROR: out of memory extracting PDF text.");
    return -1;
}

