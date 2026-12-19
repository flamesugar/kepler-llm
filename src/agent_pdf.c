// agent_pdf.c — minimal native PDF writer for the interactive agent.
//
// Renders the Markdown-lite blocks from agent_docs.c to a PDF 1.4 file with
// a single embedded TrueType font (Type0 / CIDFontType2 / Identity-H) and a
// ToUnicode map, so Cyrillic and other Unicode text survives copy/paste.
// The font comes from KEPLER_PDF_FONT or common system paths (DejaVu Sans,
// Liberation Sans, FreeSans, Noto Sans). Everything else — word wrapping
// with real glyph advances, headings, lists, rules and page breaks — is
// computed here; no PDF library, LaTeX or office suite is involved.
#include "agent_docs_internal.h"
#include "agent_tools_internal.h"
#include "kl_util.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#define PDF_PAGE_W      595.0
#define PDF_PAGE_H      842.0
#define PDF_MARGIN      56.0
#define PDF_CONTENT_W   (PDF_PAGE_W - 2.0 * PDF_MARGIN)
#define PDF_MAX_FONT    (32 * 1024 * 1024)

// ---- big-endian readers ----------------------------------------------------

static uint16_t be16(const unsigned char *p) {
    return (uint16_t)((uint16_t)p[0] << 8 | p[1]);
}

static int16_t bes16(const unsigned char *p) {
    return (int16_t)be16(p);
}

static uint32_t be32(const unsigned char *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

// ---- TrueType font ---------------------------------------------------------

typedef struct {
    unsigned char *data;
    size_t n;
    uint16_t units_per_em;
    int16_t xmin, ymin, xmax, ymax, ascent, descent;
    uint16_t num_glyphs, num_hmetrics;
    const unsigned char *hmtx;
    size_t hmtx_len;
    const unsigned char *cmap4;
    size_t cmap4_len;
} Ttf;

static void ttf_free(Ttf *t) {
    free(t->data);
    memset(t, 0, sizeof *t);
}

static int find_cmap4(const unsigned char *cmap, size_t cmap_len,
                      const unsigned char **out, size_t *out_len) {
    if (cmap_len < 4) return -1;
    uint16_t nrec = be16(cmap + 2);
    if ((size_t)4 + (size_t)nrec * 8 > cmap_len) return -1;
    const unsigned char *best = NULL;
    size_t best_len = 0;
    int best_score = -1;
    for (uint16_t i = 0; i < nrec; i++) {
        const unsigned char *r = cmap + 4 + (size_t)i * 8;
        uint16_t plat = be16(r), enc = be16(r + 2);
        uint32_t off = be32(r + 4);
        if (off + 4 > cmap_len) continue;
        const unsigned char *sub = cmap + off;
        if (be16(sub) != 4) continue;
        size_t len = be16(sub + 2);
        if (len < 16 || off + len > cmap_len) continue;
        int score = -1;
        if (plat == 3 && enc == 1) score = 3;
        else if (plat == 0 && enc == 3) score = 2;
        else if (plat == 0) score = 1;
        else if (plat == 3 && enc == 0) score = 0;
        if (score > best_score) {
            best_score = score;
            best = sub;
            best_len = len;
        }
    }
    if (!best) return -1;
    *out = best;
    *out_len = best_len;
    return 0;
}

static int ttf_load(const char *path, Ttf *t, char **err) {
    memset(t, 0, sizeof *t);
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (err) *err = kl_asprintf("ERROR: cannot open font %s: %s", path, strerror(errno));
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); if (err) *err = strdup("ERROR: cannot seek font."); return -1; }
    long sz = ftell(f);
    if (sz < 12 || sz > PDF_MAX_FONT) {
        fclose(f);
        if (err) *err = kl_asprintf("ERROR: font %s has an unsupported size.", path);
        return -1;
    }
    rewind(f);
    unsigned char *buf = malloc((size_t)sz);
    if (!buf) { fclose(f); if (err) *err = strdup("ERROR: out of memory reading font."); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        if (err) *err = kl_asprintf("ERROR: short read on font %s.", path);
        return -1;
    }
    t->data = buf;
    t->n = got;
    uint32_t ver = be32(buf);
    if (ver != 0x00010000u && ver != 0x74727565u) {  // 1.0 or 'true'
        if (err) *err = kl_asprintf("ERROR: %s is not a TrueType font.", path);
        ttf_free(t);
        return -1;
    }
    uint16_t ntab = be16(buf + 4);
    if (12u + (size_t)ntab * 16u > t->n) {
        if (err) *err = kl_asprintf("ERROR: truncated font %s.", path);
        ttf_free(t);
        return -1;
    }
    const unsigned char *head = NULL, *hhea = NULL, *maxp = NULL;
    const unsigned char *hmtx = NULL, *cmap = NULL;
    size_t head_len = 0, hhea_len = 0, maxp_len = 0, hmtx_len = 0, cmap_len = 0;
    for (uint16_t i = 0; i < ntab; i++) {
        const unsigned char *r = buf + 12 + (size_t)i * 16;
        uint32_t tag = be32(r);
        size_t off = be32(r + 8), len = be32(r + 12);
        if (off > t->n || len > t->n - off) continue;
        const unsigned char *p = buf + off;
        if (tag == 0x68656164u && len >= 54) { head = p; head_len = len; }        // head
        else if (tag == 0x68686561u && len >= 36) { hhea = p; hhea_len = len; }   // hhea
        else if (tag == 0x6D617870u && len >= 6) { maxp = p; maxp_len = len; }    // maxp
        else if (tag == 0x686D7478u) { hmtx = p; hmtx_len = len; }                // hmtx
        else if (tag == 0x636D6170u) { cmap = p; cmap_len = len; }                // cmap
    }
    (void)head_len; (void)hhea_len; (void)maxp_len;
    if (!head || !hhea || !maxp || !hmtx || !cmap) {
        if (err) *err = kl_asprintf("ERROR: font %s is missing required TrueType tables.", path);
        ttf_free(t);
        return -1;
    }
    t->units_per_em = be16(head + 18);
    if (t->units_per_em < 16 || t->units_per_em > 16384) t->units_per_em = 1000;
    t->xmin = bes16(head + 36);
    t->ymin = bes16(head + 38);
    t->xmax = bes16(head + 40);
    t->ymax = bes16(head + 42);
    t->ascent = bes16(hhea + 4);
    t->descent = bes16(hhea + 6);
    t->num_hmetrics = be16(hhea + 34);
    t->num_glyphs = be16(maxp + 4);
    t->hmtx = hmtx;
    t->hmtx_len = hmtx_len;
    if (t->num_hmetrics == 0 || (size_t)t->num_hmetrics * 4 > hmtx_len) {
        if (err) *err = kl_asprintf("ERROR: font %s has a malformed hmtx table.", path);
        ttf_free(t);
        return -1;
    }
    if (find_cmap4(cmap, cmap_len, &t->cmap4, &t->cmap4_len) != 0) {
        if (err) *err = kl_asprintf("ERROR: font %s has no Unicode BMP cmap.", path);
        ttf_free(t);
        return -1;
    }
    return 0;
}

static uint16_t ttf_advance(const Ttf *t, uint16_t gid) {
    if (gid >= t->num_hmetrics) gid = (uint16_t)(t->num_hmetrics - 1);
    size_t off = (size_t)gid * 4;
    if (off + 2 > t->hmtx_len) return 0;
    return be16(t->hmtx + off);
}

static uint16_t ttf_gid(const Ttf *t, uint32_t cp) {
    if (cp > 0xFFFF || !t->cmap4 || t->cmap4_len < 16) return 0;
    const unsigned char *p = t->cmap4;
    uint16_t segs = (uint16_t)(be16(p + 6) / 2);
    if (segs == 0) return 0;
    if (16u + (size_t)segs * 8u > t->cmap4_len) return 0;
    const unsigned char *endc = p + 14;
    const unsigned char *startc = endc + (size_t)segs * 2 + 2;
    const unsigned char *delta = startc + (size_t)segs * 2;
    const unsigned char *rangeoff = delta + (size_t)segs * 2;
    int lo = 0, hi = (int)segs - 1, seg = -1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (be16(endc + (size_t)mid * 2) >= cp) { seg = mid; hi = mid - 1; }
        else lo = mid + 1;
    }
    if (seg < 0) return 0;
    uint16_t s0 = be16(startc + (size_t)seg * 2);
    if (cp < s0) return 0;
    uint16_t ro = be16(rangeoff + (size_t)seg * 2);
    uint16_t d = be16(delta + (size_t)seg * 2);
    if (ro == 0) return (uint16_t)((cp + d) & 0xFFFF);
    size_t pos = (size_t)(rangeoff - p) + (size_t)seg * 2 + ro +
                 (size_t)(cp - s0) * 2;
    if (pos + 2 > t->cmap4_len) return 0;
    uint16_t g = be16(p + pos);
    if (g == 0) return 0;
    return (uint16_t)((g + d) & 0xFFFF);
}

// ---- PDF document state ----------------------------------------------------

typedef struct {
    uint32_t cp;
    uint16_t gid;
    double w;
} PdfGlyph;

typedef struct {
    int s, e;
} LineSpan;

typedef struct {
    Ttf ttf;
    unsigned char *used;      // per glyph id
    uint32_t *gid_cp;         // Unicode codepoint for each used glyph
    int used_count;
    KlBuf *pages;
    int npage, pcap;
    double cursor;
} PdfDoc;

static void pdf_new_page(PdfDoc *d) {
    if (d->npage == d->pcap) {
        int nc = d->pcap ? d->pcap * 2 : 4;
        KlBuf *p = realloc(d->pages, (size_t)nc * sizeof *p);
        if (!p) return;
        d->pages = p;
        d->pcap = nc;
    }
    memset(&d->pages[d->npage], 0, sizeof(KlBuf));
    d->npage++;
    d->cursor = PDF_PAGE_H - PDF_MARGIN;
}

static uint32_t utf8_next(const unsigned char **pp) {
    const unsigned char *p = *pp;
    unsigned b = p[0];
    if (b < 0x80) { *pp = p + 1; return b; }
    int len;
    uint32_t cp;
    if ((b & 0xE0) == 0xC0) { len = 2; cp = b & 0x1F; }
    else if ((b & 0xF0) == 0xE0) { len = 3; cp = b & 0x0F; }
    else if ((b & 0xF8) == 0xF0) { len = 4; cp = b & 0x07; }
    else { *pp = p + 1; return 0xFFFD; }
    for (int i = 1; i < len; i++) {
        if ((p[i] & 0xC0) != 0x80) { *pp = p + 1; return 0xFFFD; }
        cp = (cp << 6) | (p[i] & 0x3F);
    }
    if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) ||
        (len == 4 && cp < 0x10000) || cp > 0x10FFFF ||
        (cp >= 0xD800 && cp <= 0xDFFF)) {
        *pp = p + len;
        return 0xFFFD;
    }
    *pp = p + len;
    return cp;
}

static uint16_t pdf_map_glyph(PdfDoc *d, uint32_t cp) {
    uint16_t gid = ttf_gid(&d->ttf, cp);
    uint32_t use_cp = cp;
    if (gid == 0 || gid >= d->ttf.num_glyphs) {
        gid = ttf_gid(&d->ttf, '?');
        use_cp = '?';
        if (gid == 0 || gid >= d->ttf.num_glyphs) return 0;
    }
    if (d->used && !d->used[gid]) {
        d->used[gid] = 1;
        d->gid_cp[gid] = use_cp;
        d->used_count++;
    }
    return gid;
}

static int pdf_emit_cp(PdfDoc *d, uint32_t cp, double size, double upem,
                       PdfGlyph **v, int *n, int *cap) {
    if (cp == '\n' || cp == '\r' || cp == '\t') cp = ' ';
    uint16_t gid = pdf_map_glyph(d, cp);
    if (*n == *cap) {
        int nc = *cap ? *cap * 2 : 32;
        PdfGlyph *np = realloc(*v, (size_t)nc * sizeof *np);
        if (!np) return -1;
        *v = np;
        *cap = nc;
    }
    (*v)[*n].cp = cp;
    (*v)[*n].gid = gid;
    (*v)[*n].w = (double)ttf_advance(&d->ttf, gid) * size / upem;
    (*n)++;
    return 0;
}

static int pdf_emit_raw(PdfDoc *d, const char *s, const char *end, double size,
                        double upem, PdfGlyph **v, int *n, int *cap) {
    const unsigned char *p = (const unsigned char *)s;
    const unsigned char *limit = (const unsigned char *)end;
    while (p < limit && *p) {
        uint32_t cp = utf8_next(&p);
        if (cp == 0) break;
        if (pdf_emit_cp(d, cp, size, upem, v, n, cap)) return -1;
    }
    return 0;
}

// Decode `s` to positioned glyphs at `size` points, dropping paired Markdown
// markers (paired **bold**, *italic*, `code`). Unknown code points become '?'.
static int pdf_glyphs(PdfDoc *d, const char *s, double size, PdfGlyph **out,
                      int *nout) {
    PdfGlyph *v = NULL;
    int n = 0, cap = 0;
    double upem = d->ttf.units_per_em ? (double)d->ttf.units_per_em : 1000.0;
    const char *p = s ? s : "";
    while (*p) {
        const char *end = NULL;
        if (!strncmp(p, "**", 2) && (end = strstr(p + 2, "**")) != NULL) {
            if (pdf_emit_raw(d, p + 2, end, size, upem, &v, &n, &cap)) goto fail;
            p = end + 2;
            continue;
        }
        if (*p == '`' && (end = strchr(p + 1, '`')) != NULL) {
            if (pdf_emit_raw(d, p + 1, end, size, upem, &v, &n, &cap)) goto fail;
            p = end + 1;
            continue;
        }
        if (*p == '*' && (end = strchr(p + 1, '*')) != NULL && end > p + 1) {
            if (pdf_emit_raw(d, p + 1, end, size, upem, &v, &n, &cap)) goto fail;
            p = end + 1;
            continue;
        }
        const unsigned char *q = (const unsigned char *)p;
        uint32_t cp = utf8_next(&q);
        p = (const char *)q;
        if (cp == 0) break;
        if (pdf_emit_cp(d, cp, size, upem, &v, &n, &cap)) goto fail;
    }
    *out = v;
    *nout = n;
    return 0;
fail:
    free(v);
    return -1;
}

static int span_push(LineSpan **v, int *n, int *cap, int s, int e) {
    if (e <= s) return 0;
    if (*n == *cap) {
        int nc = *cap ? *cap * 2 : 16;
        LineSpan *p = realloc(*v, (size_t)nc * sizeof *p);
        if (!p) return -1;
        *v = p;
        *cap = nc;
    }
    (*v)[*n].s = s;
    (*v)[*n].e = e;
    (*n)++;
    return 0;
}

static int wrap_glyphs(const PdfGlyph *g, int n, double maxw, LineSpan **out,
                       int *nout) {
    LineSpan *v = NULL;
    int vn = 0, cap = 0;
    int line_s = 0, line_e = 0, i = 0;
    double lw = 0;
    if (maxw < 8.0) maxw = 8.0;
    while (i < n) {
        if (g[i].cp == ' ') { i++; continue; }
        int ws = i;
        while (i < n && g[i].cp != ' ') i++;
        int we = i;
        double ww = 0;
        for (int k = ws; k < we; k++) ww += g[k].w;
        if (line_e == line_s) {
            if (ww <= maxw) {
                line_s = ws; line_e = we; lw = ww;
            } else {
                int k = ws;
                while (k < we) {
                    if (line_e > line_s && lw + g[k].w > maxw) {
                        if (span_push(&v, &vn, &cap, line_s, line_e)) goto oom;
                        line_s = line_e = k;
                        lw = 0;
                    }
                    if (line_e == line_s) line_s = k;
                    lw += g[k].w;
                    line_e = k + 1;
                    k++;
                }
            }
            continue;
        }
        double sep = 0;
        for (int k = line_e; k < ws; k++) sep += g[k].w;
        if (sep <= 0) sep = 3.0;
        if (lw + sep + ww <= maxw) {
            lw += sep + ww;
            line_e = we;
            continue;
        }
        if (span_push(&v, &vn, &cap, line_s, line_e)) goto oom;
        line_s = line_e = 0;
        lw = 0;
        if (ww <= maxw) {
            line_s = ws; line_e = we; lw = ww;
        } else {
            int k = ws;
            while (k < we) {
                if (line_e > line_s && lw + g[k].w > maxw) {
                    if (span_push(&v, &vn, &cap, line_s, line_e)) goto oom;
                    line_s = line_e = k;
                    lw = 0;
                }
                if (line_e == line_s) line_s = k;
                lw += g[k].w;
                line_e = k + 1;
                k++;
            }
        }
    }
    if (line_e > line_s && span_push(&v, &vn, &cap, line_s, line_e)) goto oom;
    *out = v;
    *nout = vn;
    return 0;
oom:
    free(v);
    return -1;
}

static double pdf_line_baseline(PdfDoc *d, double size, double line_factor) {
    double lh = size * line_factor;
    if (d->npage == 0) pdf_new_page(d);
    if (d->cursor - lh < PDF_MARGIN) pdf_new_page(d);
    double baseline = d->cursor - size * 0.85;
    d->cursor -= lh;
    return baseline;
}

static void pdf_draw_at(PdfDoc *d, double x, double baseline, const PdfGlyph *g,
                        int s, int e, double size, int bold) {
    if (d->npage == 0 || e <= s) return;
    KlBuf *pg = &d->pages[d->npage - 1];
    kl_buf_addf(pg, "BT /F1 %.2f Tf %.2f w %d Tr 1 0 0 1 %.2f %.2f Tm <",
                size, bold ? 0.35 : 0.0, bold ? 2 : 0, x, baseline);
    for (int i = s; i < e; i++) kl_buf_addf(pg, "%04X", g[i].gid);
    kl_buf_s(pg, "> Tj ET\n");
}

// Flow `text` at (x, maxw). A non-empty `prefix` is drawn once at `x` and the
// text is indented by the prefix width (hanging indent for lists).
static int pdf_flow(PdfDoc *d, const char *text, double size, int bold,
                    double x, double maxw, double line_factor,
                    const char *prefix) {
    PdfGlyph *g = NULL, *pfx = NULL;
    int n = 0, npfx = 0;
    LineSpan *sp = NULL;
    int nsp = 0;
    double indent = 0;
    if (pdf_glyphs(d, text, size, &g, &n)) return -1;
    if (prefix && *prefix) {
        if (pdf_glyphs(d, prefix, size, &pfx, &npfx)) { free(g); return -1; }
        for (int i = 0; i < npfx; i++) indent += pfx[i].w;
        indent += 3.0;
    }
    if (n > 0 && wrap_glyphs(g, n, maxw - indent, &sp, &nsp)) {
        free(g); free(pfx);
        return -1;
    }
    for (int i = 0; i < nsp; i++) {
        double baseline = pdf_line_baseline(d, size, line_factor);
        if (i == 0 && npfx > 0)
            pdf_draw_at(d, x, baseline, pfx, 0, npfx, size, 0);
        pdf_draw_at(d, x + indent, baseline, g, sp[i].s, sp[i].e, size, bold);
    }
    free(sp);
    free(g);
    free(pfx);
    return 0;
}

static void pdf_space_before(PdfDoc *d, double pts) {
    if (d->npage == 0) return;
    if (d->cursor - pts < PDF_MARGIN + 24.0) pdf_new_page(d);
    else d->cursor -= pts;
}

static int pdf_render_blocks(PdfDoc *d, const char *title, const DocBlocks *bs) {
    static const double head_size[6] = { 20, 17, 15, 13, 12, 11 };
    if (title && *title) {
        if (pdf_flow(d, title, 24, 1, PDF_MARGIN, PDF_CONTENT_W, 1.22, NULL)) return -1;
        pdf_space_before(d, 10);
    }
    int num = 0;
    for (int i = 0; i < bs->n; i++) {
        const DocBlk *blk = &bs->v[i];
        switch (blk->kind) {
        case BLK_HEAD: {
            int lvl = blk->level < 1 ? 1 : blk->level > 6 ? 6 : blk->level;
            pdf_space_before(d, 9);
            if (pdf_flow(d, blk->text, head_size[lvl - 1], 1, PDF_MARGIN,
                         PDF_CONTENT_W, 1.25, NULL)) return -1;
            pdf_space_before(d, 5);
            num = 0;
            break;
        }
        case BLK_PARA:
            if (pdf_flow(d, blk->text, 11, 0, PDF_MARGIN, PDF_CONTENT_W,
                         1.38, NULL)) return -1;
            pdf_space_before(d, 7);
            num = 0;
            break;
        case BLK_BULLET:
            if (pdf_flow(d, blk->text, 11, 0, PDF_MARGIN, PDF_CONTENT_W,
                         1.35, "\xE2\x80\xA2 ")) return -1;
            pdf_space_before(d, 2);
            num = 0;
            break;
        case BLK_NUM: {
            num++;
            char pfx[32];
            snprintf(pfx, sizeof pfx, "%d. ", num);
            if (pdf_flow(d, blk->text, 11, 0, PDF_MARGIN, PDF_CONTENT_W,
                         1.35, pfx)) return -1;
            pdf_space_before(d, 2);
            break;
        }
        case BLK_RULE:
            if (d->npage == 0) pdf_new_page(d);
            if (d->cursor - 14 < PDF_MARGIN) pdf_new_page(d);
            d->cursor -= 6;
            {
                KlBuf *pg = &d->pages[d->npage - 1];
                kl_buf_addf(pg, "0.6 w 0.75 G %.2f %.2f m %.2f %.2f l S 0 G\n",
                            PDF_MARGIN, d->cursor, PDF_PAGE_W - PDF_MARGIN, d->cursor);
            }
            d->cursor -= 8;
            num = 0;
            break;
        default:
            break;
        }
    }
    return 0;
}

// ---- font discovery --------------------------------------------------------

static void pdf_font_name(const char *path, char *out, size_t cap) {
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    size_t n = 0;
    for (const char *p = base; *p && *p != '.' && n + 1 < cap; p++) {
        unsigned char c = (unsigned char)*p;
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_')
            out[n++] = (char)c;
    }
    if (!n) snprintf(out, cap, "EmbeddedFont");
    else out[n] = 0;
}

static int pdf_load_font(PdfDoc *d, char **fontname, char **err) {
    const char *env = getenv("KEPLER_PDF_FONT");
    const char *cands_fixed[] = {
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        NULL
    };
    char name[64];
    if (env && *env) {
        char *e = NULL;
        if (ttf_load(env, &d->ttf, &e) == 0) {
            pdf_font_name(env, name, sizeof name);
            *fontname = strdup(name);
            free(e);
            if (!*fontname) {
                if (err) *err = strdup("ERROR: out of memory building PDF.");
                return -1;
            }
            return 0;
        }
        if (err) *err = e ? e : strdup("ERROR: cannot load KEPLER_PDF_FONT.");
        return -1;
    }
    char *tmp = NULL;
    for (int i = 0; cands_fixed[i]; i++) {
        if (ttf_load(cands_fixed[i], &d->ttf, &tmp) == 0) {
            pdf_font_name(cands_fixed[i], name, sizeof name);
            *fontname = strdup(name);
            free(tmp);
            if (!*fontname) {
                if (err) *err = strdup("ERROR: out of memory building PDF.");
                return -1;
            }
            return 0;
        }
        free(tmp);
        tmp = NULL;
    }
    const char *home = getenv("HOME");
    if (home && *home) {
        static const char *rel[] = {
            "/.local/share/fonts/DejaVuSans.ttf",
            "/.fonts/DejaVuSans.ttf",
            "/.local/share/fonts/LiberationSans-Regular.ttf"
        };
        for (size_t i = 0; i < sizeof rel / sizeof rel[0]; i++) {
            char path[PATH_MAX];
            if (snprintf(path, sizeof path, "%s%s", home, rel[i]) >= (int)sizeof path) continue;
            if (ttf_load(path, &d->ttf, &tmp) == 0) {
                pdf_font_name(path, name, sizeof name);
                *fontname = strdup(name);
                free(tmp);
                if (!*fontname) {
                    if (err) *err = strdup("ERROR: out of memory building PDF.");
                    return -1;
                }
                return 0;
            }
            free(tmp);
            tmp = NULL;
        }
    }
    if (err)
        *err = strdup("ERROR: no TrueType font found for PDF. Install fonts-dejavu "
                      "(DejaVuSans.ttf) or set KEPLER_PDF_FONT to a .ttf file.");
    return -1;
}

// ---- PDF serialization -----------------------------------------------------

static void pdf_utf16_hex(KlBuf *b, const char *s) {
    // UTF-8 -> UTF-16BE hex for /Title <FEFF...>
    kl_buf_s(b, "FEFF");
    const unsigned char *p = (const unsigned char *)(s ? s : "");
    while (*p) {
        uint32_t cp = utf8_next(&p);
        if (cp == 0) break;
        if (cp <= 0xFFFF) kl_buf_addf(b, "%04X", cp);
        else {
            cp -= 0x10000;
            kl_buf_addf(b, "%04X%04X", 0xD800u + (cp >> 10), 0xDC00u + (cp & 0x3FF));
        }
    }
}

static void pdf_write_obj_header(KlBuf *out, size_t *offsets, int objn) {
    offsets[objn] = out->n;
    kl_buf_addf(out, "%d 0 obj\n", objn);
}

static void pdf_write_stream(KlBuf *out, size_t *offsets, int objn,
                             const void *data, size_t n, const char *extra_dict) {
    pdf_write_obj_header(out, offsets, objn);
    kl_buf_addf(out, "<< /Length %zu%s%s >>\nstream\n", n,
                extra_dict ? " " : "", extra_dict ? extra_dict : "");
    kl_buf_add(out, data, n);
    kl_buf_s(out, "\nendstream\nendobj\n");
}

static void pdf_write_widths(PdfDoc *d, KlBuf *w) {
    double upem = d->ttf.units_per_em ? (double)d->ttf.units_per_em : 1000.0;
    kl_buf_s(w, "[");
    for (uint32_t gid = 0; gid < d->ttf.num_glyphs; gid++) {
        if (!d->used[gid]) continue;
        int iw = (int)(ttf_advance(&d->ttf, (uint16_t)gid) * 1000.0 / upem + 0.5);
        if (iw < 0) iw = 0;
        kl_buf_addf(w, "%u [%d]", gid, iw);
    }
    kl_buf_s(w, "]");
}

static void pdf_write_tounicode(PdfDoc *d, KlBuf *tu) {
    kl_buf_s(tu,
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n"
        "<0000> <FFFF>\n"
        "endcodespacerange\n");
    uint16_t *gids = NULL;
    int ng = 0;
    if (d->used_count > 0) {
        gids = malloc((size_t)d->used_count * sizeof *gids);
        if (gids) {
            for (uint32_t gid = 0; gid < d->ttf.num_glyphs && ng < d->used_count; gid++)
                if (d->used[gid]) gids[ng++] = (uint16_t)gid;
        }
    }
    for (int i = 0; i < ng; i += 100) {
        int cnt = ng - i < 100 ? ng - i : 100;
        kl_buf_addf(tu, "%d beginbfchar\n", cnt);
        for (int j = 0; j < cnt; j++) {
            uint16_t gid = gids[i + j];
            uint32_t cp = d->gid_cp[gid];
            if (cp <= 0xFFFF) {
                kl_buf_addf(tu, "<%04X> <%04X>\n", gid, cp);
            } else {
                uint32_t v = cp - 0x10000;
                kl_buf_addf(tu, "<%04X> <%04X%04X>\n", gid, 0xD800u + (v >> 10),
                            0xDC00u + (v & 0x3FF));
            }
        }
        kl_buf_s(tu, "endbfchar\n");
    }
    free(gids);
    kl_buf_s(tu, "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
}

int agent_pdf_build(const char *title, const DocBlocks *bs, KlBuf *out,
                    char **err) {
    PdfDoc d;
    memset(&d, 0, sizeof d);
    char *fontname = NULL;
    if (pdf_load_font(&d, &fontname, err) != 0) {
        ttf_free(&d.ttf);
        return -1;
    }
    d.used = calloc(d.ttf.num_glyphs ? d.ttf.num_glyphs : 1, 1);
    d.gid_cp = calloc(d.ttf.num_glyphs ? d.ttf.num_glyphs : 1, sizeof(uint32_t));
    if (!d.used || !d.gid_cp) {
        free(fontname);
        free(d.used);
        free(d.gid_cp);
        ttf_free(&d.ttf);
        if (err) *err = strdup("ERROR: out of memory building PDF.");
        return -1;
    }
    pdf_new_page(&d);
    if (pdf_render_blocks(&d, title, bs) != 0) {
        for (int i = 0; i < d.npage; i++) kl_buf_free(&d.pages[i]);
        free(d.pages);
        free(fontname);
        free(d.used);
        free(d.gid_cp);
        ttf_free(&d.ttf);
        if (err) *err = strdup("ERROR: out of memory building PDF.");
        return -1;
    }

    int npages = d.npage;
    int total = 8 + 2 * npages;
    size_t *offsets = calloc((size_t)total + 1, sizeof *offsets);
    KlBuf buf = {0};
    if (!offsets) goto oom;

    kl_buf_s(&buf, "%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    // 1: Catalog, 2: Pages
    pdf_write_obj_header(&buf, offsets, 1);
    kl_buf_s(&buf, "<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    pdf_write_obj_header(&buf, offsets, 2);
    kl_buf_s(&buf, "<< /Type /Pages /Kids [");
    for (int i = 0; i < npages; i++)
        kl_buf_addf(&buf, "%d 0 R ", 10 + 2 * i);
    kl_buf_addf(&buf, "] /Count %d >>\nendobj\n", npages);

    // 3: Type0 font
    pdf_write_obj_header(&buf, offsets, 3);
    kl_buf_addf(&buf, "<< /Type /Font /Subtype /Type0 /BaseFont /%s "
                      "/Encoding /Identity-H /DescendantFonts [4 0 R] "
                      "/ToUnicode 7 0 R >>\nendobj\n", fontname);

    // 4: CIDFontType2
    KlBuf widths = {0};
    pdf_write_widths(&d, &widths);
    pdf_write_obj_header(&buf, offsets, 4);
    kl_buf_addf(&buf, "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /%s "
                      "/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) "
                      "/Supplement 0 >> /FontDescriptor 5 0 R /CIDToGIDMap /Identity "
                      "/DW 1000 /W ", fontname);
    kl_buf_add(&buf, widths.p ? widths.p : "[]", widths.n);
    kl_buf_s(&buf, " >>\nendobj\n");
    kl_buf_free(&widths);

    // 5: FontDescriptor
    double scale = 1000.0 / (d.ttf.units_per_em ? (double)d.ttf.units_per_em : 1000.0);
    int bx0 = (int)(d.ttf.xmin * scale), by0 = (int)(d.ttf.ymin * scale);
    int bx1 = (int)(d.ttf.xmax * scale), by1 = (int)(d.ttf.ymax * scale);
    int asc = (int)(d.ttf.ascent * scale), desc = (int)(d.ttf.descent * scale);
    int cap = (int)(asc * 0.9);
    pdf_write_obj_header(&buf, offsets, 5);
    kl_buf_addf(&buf, "<< /Type /FontDescriptor /FontName /%s /Flags 32 "
                      "/FontBBox [%d %d %d %d] /ItalicAngle 0 /Ascent %d "
                      "/Descent %d /CapHeight %d /StemV 80 /FontFile2 6 0 R >>\nendobj\n",
                fontname, bx0, by0, bx1, by1, asc, desc, cap);

    // 6: FontFile2 (the raw TrueType file)
    char extra[64];
    snprintf(extra, sizeof extra, "/Length1 %zu", d.ttf.n);
    pdf_write_stream(&buf, offsets, 6, d.ttf.data, d.ttf.n, extra);

    // 7: ToUnicode CMap
    KlBuf tu = {0};
    pdf_write_tounicode(&d, &tu);
    pdf_write_stream(&buf, offsets, 7, tu.p ? tu.p : "", tu.n, NULL);
    kl_buf_free(&tu);

    // 8: Info
    pdf_write_obj_header(&buf, offsets, 8);
    kl_buf_s(&buf, "<< /Producer (Kepler write_doc)");
    if (title && *title) {
        kl_buf_s(&buf, " /Title <");
        pdf_utf16_hex(&buf, title);
        kl_buf_s(&buf, ">");
    }
    kl_buf_s(&buf, " >>\nendobj\n");

    // Pages: content stream + page object
    for (int i = 0; i < npages; i++) {
        int cobj = 9 + 2 * i, pobj = 10 + 2 * i;
        KlBuf *pg = &d.pages[i];
        pdf_write_stream(&buf, offsets, cobj, pg->p ? pg->p : "", pg->n, NULL);
        pdf_write_obj_header(&buf, offsets, pobj);
        kl_buf_addf(&buf, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.0f %.0f] "
                          "/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>\nendobj\n",
                    PDF_PAGE_W, PDF_PAGE_H, cobj);
    }

    // xref
    size_t xref_off = buf.n;
    kl_buf_addf(&buf, "xref\n0 %d\n0000000000 65535 f \n", total + 1);
    for (int i = 1; i <= total; i++)
        kl_buf_addf(&buf, "%010zu 00000 n \n", offsets[i]);
    kl_buf_addf(&buf, "trailer\n<< /Size %d /Root 1 0 R /Info 8 0 R >>\n"
                      "startxref\n%zu\n%%%%EOF\n", total + 1, xref_off);

    *out = buf;
    free(offsets);
    for (int i = 0; i < d.npage; i++) kl_buf_free(&d.pages[i]);
    free(d.pages);
    free(fontname);
    free(d.used);
    free(d.gid_cp);
    ttf_free(&d.ttf);
    return 0;

oom:
    free(offsets);
    kl_buf_free(&buf);
    for (int i = 0; i < d.npage; i++) kl_buf_free(&d.pages[i]);
    free(d.pages);
    free(fontname);
    free(d.used);
    free(d.gid_cp);
    ttf_free(&d.ttf);
    if (err) *err = strdup("ERROR: out of memory building PDF.");
    return -1;
}
