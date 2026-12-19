// agent_docs.c — native document writer for the interactive agent.
//
// Turns a small Markdown subset (headings, paragraphs, bullet/numbered lists,
// rules) into a standalone HTML page, a real WordprocessingML .docx or a PDF
// with an embedded TrueType font (agent_pdf.c), and a CSV table into an .xlsx
// sheet. Text formats (txt/md/csv/json) are written as-is, with JSON validated
// first. OOXML packages are built by a minimal built-in ZIP writer (stored
// entries, CRC32), so there is no zip/unzip or office-suite dependency.
// Everything is UTF-8; Cyrillic works everywhere without external tools.
#include "agent_tools_internal.h"
#include "agent_docs_internal.h"
#include "kl_json.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define DOC_MAX_BYTES   (1024 * 1024)
#define DOC_MAX_OUTPUT  (16 * 1024 * 1024)
#define DOC_MAX_ROWS    10000
#define DOC_MAX_COLS    256

// ---- ZIP (stored entries) --------------------------------------------------

static uint32_t g_crc_table[256];
static int g_crc_ready;

static void crc_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        g_crc_table[i] = c;
    }
    g_crc_ready = 1;
}

static uint32_t crc32_bytes(const void *data, size_t n) {
    if (!g_crc_ready) crc_init();
    const unsigned char *p = data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) c = g_crc_table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static int put_u16(KlBuf *b, unsigned v) {
    unsigned char x[2] = { (unsigned char)(v & 0xFF), (unsigned char)((v >> 8) & 0xFF) };
    return kl_buf_add(b, x, 2);
}

static int put_u32(KlBuf *b, uint32_t v) {
    unsigned char x[4] = { (unsigned char)(v & 0xFF), (unsigned char)((v >> 8) & 0xFF),
                           (unsigned char)((v >> 16) & 0xFF), (unsigned char)((v >> 24) & 0xFF) };
    return kl_buf_add(b, x, 4);
}

typedef struct {
    const char *name;
    const char *data;
    size_t n;
    uint32_t crc;
    uint32_t off;
} ZipEnt;

typedef struct {
    ZipEnt *v;
    int n, cap;
    KlBuf out;
    uint16_t dos_time, dos_date;
} Zip;

static void zip_dos_time(Zip *z) {
    time_t now = time(NULL);
    struct tm tmv;
    if (!localtime_r(&now, &tmv)) { z->dos_time = 0; z->dos_date = 0x21; return; }
    int year = tmv.tm_year + 1900;
    if (year < 1980) year = 1980;
    if (year > 2107) year = 2107;
    z->dos_time = (uint16_t)((tmv.tm_hour << 11) | (tmv.tm_min << 5) | (tmv.tm_sec / 2));
    z->dos_date = (uint16_t)(((year - 1980) << 9) | ((tmv.tm_mon + 1) << 5) | tmv.tm_mday);
}

static int zip_add(Zip *z, const char *name, const char *data, size_t n) {
    if (z->n == z->cap) {
        int nc = z->cap ? z->cap * 2 : 8;
        ZipEnt *p = realloc(z->v, (size_t)nc * sizeof *p);
        if (!p) return -1;
        z->v = p;
        z->cap = nc;
    }
    ZipEnt *e = &z->v[z->n++];
    e->name = name;
    e->data = data;
    e->n = n;
    e->crc = crc32_bytes(data, n);
    e->off = (uint32_t)z->out.n;
    size_t nl = strlen(name);
    if (nl > 0xFFFF) return -1;
    if (put_u32(&z->out, 0x04034b50u) || put_u16(&z->out, 20) ||
        put_u16(&z->out, 0x0800) || put_u16(&z->out, 0) ||
        put_u16(&z->out, z->dos_time) || put_u16(&z->out, z->dos_date) ||
        put_u32(&z->out, e->crc) || put_u32(&z->out, (uint32_t)n) ||
        put_u32(&z->out, (uint32_t)n) || put_u16(&z->out, (unsigned)nl) ||
        put_u16(&z->out, 0) || kl_buf_add(&z->out, name, nl) ||
        kl_buf_add(&z->out, data, n))
        return -1;
    return 0;
}

static int zip_finish(Zip *z, KlBuf *out) {
    uint32_t cd_off = (uint32_t)z->out.n;
    for (int i = 0; i < z->n; i++) {
        ZipEnt *e = &z->v[i];
        size_t nl = strlen(e->name);
        if (put_u32(&z->out, 0x02014b50u) || put_u16(&z->out, 20) ||
            put_u16(&z->out, 20) || put_u16(&z->out, 0x0800) ||
            put_u16(&z->out, 0) || put_u16(&z->out, z->dos_time) ||
            put_u16(&z->out, z->dos_date) || put_u32(&z->out, e->crc) ||
            put_u32(&z->out, (uint32_t)e->n) || put_u32(&z->out, (uint32_t)e->n) ||
            put_u16(&z->out, (unsigned)nl) || put_u16(&z->out, 0) ||
            put_u16(&z->out, 0) || put_u16(&z->out, 0) || put_u16(&z->out, 0) ||
            put_u32(&z->out, 0) || put_u32(&z->out, e->off) ||
            kl_buf_add(&z->out, e->name, nl))
            return -1;
    }
    uint32_t cd_size = (uint32_t)z->out.n - cd_off;
    if (put_u32(&z->out, 0x06054b50u) || put_u16(&z->out, 0) ||
        put_u16(&z->out, 0) || put_u16(&z->out, (unsigned)z->n) ||
        put_u16(&z->out, (unsigned)z->n) || put_u32(&z->out, cd_size) ||
        put_u32(&z->out, cd_off) || put_u16(&z->out, 0))
        return -1;
    *out = z->out;
    z->out.p = NULL;
    z->out.n = z->out.cap = 0;
    return 0;
}

static void zip_free(Zip *z) {
    free(z->v);
    kl_buf_free(&z->out);
    memset(z, 0, sizeof *z);
}

// ---- XML helpers -----------------------------------------------------------

static void xml_escape(KlBuf *b, const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '&': kl_buf_s(b, "&amp;"); break;
        case '<': kl_buf_s(b, "&lt;"); break;
        case '>': kl_buf_s(b, "&gt;"); break;
        case '"': kl_buf_s(b, "&quot;"); break;
        case '\'': kl_buf_s(b, "&apos;"); break;
        default: kl_buf_c(b, (char)*p); break;
        }
    }
}

static void html_escape(KlBuf *b, const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '&': kl_buf_s(b, "&amp;"); break;
        case '<': kl_buf_s(b, "&lt;"); break;
        case '>': kl_buf_s(b, "&gt;"); break;
        case '"': kl_buf_s(b, "&quot;"); break;
        default: kl_buf_c(b, (char)*p); break;
        }
    }
}

// ---- Markdown-lite blocks --------------------------------------------------

static void blocks_push_free(DocBlocks *bs) {
    for (int i = 0; i < bs->n; i++) free(bs->v[i].text);
    free(bs->v);
    kl_buf_free(&bs->para);
    memset(bs, 0, sizeof *bs);
}

void agent_doc_blocks_free(DocBlocks *bs) { blocks_push_free(bs); }

static int blocks_push(DocBlocks *bs, int kind, int level, const char *text, size_t n) {
    if (bs->n == bs->cap) {
        int nc = bs->cap ? bs->cap * 2 : 16;
        DocBlk *p = realloc(bs->v, (size_t)nc * sizeof *p);
        if (!p) return -1;
        bs->v = p;
        bs->cap = nc;
    }
    char *copy = malloc(n + 1);
    if (!copy) return -1;
    memcpy(copy, text, n);
    copy[n] = 0;
    bs->v[bs->n].kind = kind;
    bs->v[bs->n].level = level;
    bs->v[bs->n].text = copy;
    bs->n++;
    return 0;
}

static int flush_para(DocBlocks *bs) {
    if (bs->para.n == 0) return 0;
    int rc = blocks_push(bs, BLK_PARA, 0, bs->para.p, bs->para.n);
    bs->para.n = 0;
    if (bs->para.p) bs->para.p[0] = 0;
    return rc;
}

int agent_doc_parse_blocks(const char *content, DocBlocks *bs) {
    const char *p = content;
    while (*p) {
        const char *nl = strchr(p, '\n');
        const char *line_end = nl ? nl : p + strlen(p);
        const char *s = p, *e = line_end;
        if (e > s && e[-1] == '\r') e--;
        while (s < e && (*s == ' ' || *s == '\t')) s++;
        while (e > s && (e[-1] == ' ' || e[-1] == '\t')) e--;

        if (s == e) {
            if (flush_para(bs)) return -1;
        } else if (*s == '#' && e - s > 1) {
            const char *h = s;
            int lvl = 0;
            while (h < e && *h == '#' && lvl < 6) { h++; lvl++; }
            if (h < e && (*h == ' ' || *h == '\t')) {
                if (flush_para(bs)) return -1;
                while (h < e && (*h == ' ' || *h == '\t')) h++;
                if (blocks_push(bs, BLK_HEAD, lvl, h, (size_t)(e - h))) return -1;
            } else {
                if (bs->para.n) kl_buf_c(&bs->para, ' ');
                if (kl_buf_add(&bs->para, s, (size_t)(e - s))) return -1;
            }
        } else if ((e - s >= 3) &&
                   ((!strncmp(s, "---", 3) && (size_t)(e - s) == strspn(s, "-")) ||
                    (!strncmp(s, "***", 3) && (size_t)(e - s) == strspn(s, "*")) ||
                    (!strncmp(s, "___", 3) && (size_t)(e - s) == strspn(s, "_")))) {
            if (flush_para(bs)) return -1;
            if (blocks_push(bs, BLK_RULE, 0, "", 0)) return -1;
        } else if ((e - s >= 2) && (s[0] == '-' || s[0] == '*') &&
                   (s[1] == ' ' || s[1] == '\t')) {
            if (flush_para(bs)) return -1;
            const char *t = s + 2;
            while (t < e && (*t == ' ' || *t == '\t')) t++;
            if (blocks_push(bs, BLK_BULLET, 0, t, (size_t)(e - t))) return -1;
        } else if (isdigit((unsigned char)*s)) {
            const char *d = s;
            while (d < e && isdigit((unsigned char)*d)) d++;
            if (d > s && d + 1 < e && d[0] == '.' && (d[1] == ' ' || d[1] == '\t')) {
                if (flush_para(bs)) return -1;
                const char *t = d + 2;
                while (t < e && (*t == ' ' || *t == '\t')) t++;
                if (blocks_push(bs, BLK_NUM, 0, t, (size_t)(e - t))) return -1;
            } else {
                if (bs->para.n) kl_buf_c(&bs->para, ' ');
                if (kl_buf_add(&bs->para, s, (size_t)(e - s))) return -1;
            }
        } else {
            if (bs->para.n) kl_buf_c(&bs->para, ' ');
            if (kl_buf_add(&bs->para, s, (size_t)(e - s))) return -1;
        }

        if (!nl) break;
        p = nl + 1;
    }
    return flush_para(bs);
}

// ---- HTML rendering --------------------------------------------------------

static void html_inline(KlBuf *b, const char *s) {
    while (*s) {
        if (!strncmp(s, "**", 2)) {
            const char *end = strstr(s + 2, "**");
            if (end) {
                char *tmp = strndup(s + 2, (size_t)(end - (s + 2)));
                kl_buf_s(b, "<strong>");
                if (tmp) { html_escape(b, tmp); free(tmp); }
                kl_buf_s(b, "</strong>");
                s = end + 2;
                continue;
            }
        } else if (*s == '`') {
            const char *end = strchr(s + 1, '`');
            if (end) {
                char *tmp = strndup(s + 1, (size_t)(end - (s + 1)));
                kl_buf_s(b, "<code>");
                if (tmp) { html_escape(b, tmp); free(tmp); }
                kl_buf_s(b, "</code>");
                s = end + 1;
                continue;
            }
        } else if (*s == '*') {
            const char *end = strchr(s + 1, '*');
            if (end && end > s + 1) {
                char *tmp = strndup(s + 1, (size_t)(end - (s + 1)));
                kl_buf_s(b, "<em>");
                if (tmp) { html_escape(b, tmp); free(tmp); }
                kl_buf_s(b, "</em>");
                s = end + 1;
                continue;
            }
        }
        char one[2] = { *s, 0 };
        html_escape(b, one);
        s++;
    }
}

static int render_html(const char *title, const DocBlocks *bs, KlBuf *b) {
    kl_buf_s(b, "<!doctype html>\n<html lang=\"ru\">\n<head>\n<meta charset=\"utf-8\">\n"
                "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>");
    if (title && *title) html_escape(b, title);
    else kl_buf_s(b, "Документ");
    kl_buf_s(b, "</title>\n<style>\n"
                "body{max-width:52rem;margin:2.5rem auto;padding:0 1.2rem;"
                "font:16px/1.55 system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;color:#1d1d1f}\n"
                "h1,h2,h3,h4{line-height:1.25;margin:1.6em 0 .5em}h1{font-size:2rem}"
                "h2{font-size:1.5rem}h3{font-size:1.25rem}h4{font-size:1.1rem}\n"
                "p{margin:.6em 0}ul,ol{margin:.5em 0 .8em;padding-left:1.6em}"
                "li{margin:.25em 0}hr{border:0;border-top:1px solid #d2d2d7;margin:1.6em 0}\n"
                "code{background:#f5f5f7;border-radius:4px;padding:.1em .35em;font-size:.9em}\n"
                ".doc-title{font-size:2.2rem;margin-top:0}\n</style>\n</head>\n<body>\n");
    if (title && *title) {
        kl_buf_s(b, "<h1 class=\"doc-title\">");
        html_escape(b, title);
        kl_buf_s(b, "</h1>\n");
    }
    int list = 0; // 0 none, 1 ul, 2 ol
    for (int i = 0; i < bs->n; i++) {
        const DocBlk *blk = &bs->v[i];
        int want = blk->kind == BLK_BULLET ? 1 : blk->kind == BLK_NUM ? 2 : 0;
        if (list && list != want) {
            kl_buf_s(b, list == 1 ? "</ul>\n" : "</ol>\n");
            list = 0;
        }
        switch (blk->kind) {
        case BLK_HEAD: {
            int lvl = blk->level < 1 ? 1 : blk->level > 6 ? 6 : blk->level;
            kl_buf_addf(b, "<h%d>", lvl);
            html_inline(b, blk->text);
            kl_buf_addf(b, "</h%d>\n", lvl);
            break;
        }
        case BLK_PARA:
            kl_buf_s(b, "<p>");
            html_inline(b, blk->text);
            kl_buf_s(b, "</p>\n");
            break;
        case BLK_BULLET:
            if (!list) { kl_buf_s(b, "<ul>\n"); list = 1; }
            kl_buf_s(b, "<li>");
            html_inline(b, blk->text);
            kl_buf_s(b, "</li>\n");
            break;
        case BLK_NUM:
            if (!list) { kl_buf_s(b, "<ol>\n"); list = 2; }
            kl_buf_s(b, "<li>");
            html_inline(b, blk->text);
            kl_buf_s(b, "</li>\n");
            break;
        case BLK_RULE:
            kl_buf_s(b, "<hr>\n");
            break;
        default:
            break;
        }
    }
    if (list) kl_buf_s(b, list == 1 ? "</ul>\n" : "</ol>\n");
    kl_buf_s(b, "</body>\n</html>\n");
    return 0;
}

// ---- DOCX rendering --------------------------------------------------------

static void docx_text(KlBuf *b, const char *s) {
    // Strip inline Markdown markers; keep the words.
    while (*s) {
        if (!strncmp(s, "**", 2)) { s += 2; continue; }
        if (*s == '`') { s++; continue; }
        char one[2] = { *s, 0 };
        xml_escape(b, one);
        s++;
    }
}

static int render_docx_body(const char *title, const DocBlocks *bs, KlBuf *x) {
    kl_buf_s(x, "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
                "<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body>");
    if (title && *title) {
        kl_buf_s(x, "<w:p><w:pPr><w:spacing w:after=\"180\"/></w:pPr><w:r><w:rPr>"
                    "<w:b/><w:sz w:val=\"40\"/></w:rPr><w:t xml:space=\"preserve\">");
        docx_text(x, title);
        kl_buf_s(x, "</w:t></w:r></w:p>");
    }
    int num = 0;
    for (int i = 0; i < bs->n; i++) {
        const DocBlk *blk = &bs->v[i];
        switch (blk->kind) {
        case BLK_HEAD: {
            int lvl = blk->level < 1 ? 1 : blk->level > 6 ? 6 : blk->level;
            int sz = 36 - (lvl - 1) * 4;
            if (sz < 22) sz = 22;
            kl_buf_addf(x, "<w:p><w:pPr><w:spacing w:before=\"240\" w:after=\"120\"/>"
                           "</w:pPr><w:r><w:rPr><w:b/><w:sz w:val=\"%d\"/></w:rPr>"
                           "<w:t xml:space=\"preserve\">", sz);
            docx_text(x, blk->text);
            kl_buf_s(x, "</w:t></w:r></w:p>");
            break;
        }
        case BLK_PARA:
            kl_buf_s(x, "<w:p><w:pPr><w:spacing w:after=\"120\"/></w:pPr>"
                        "<w:r><w:t xml:space=\"preserve\">");
            docx_text(x, blk->text);
            kl_buf_s(x, "</w:t></w:r></w:p>");
            break;
        case BLK_BULLET:
            kl_buf_s(x, "<w:p><w:pPr><w:spacing w:after=\"60\"/>"
                        "<w:ind w:left=\"720\" w:hanging=\"360\"/></w:pPr>"
                        "<w:r><w:t xml:space=\"preserve\">\xE2\x80\xA2 ");
            docx_text(x, blk->text);
            kl_buf_s(x, "</w:t></w:r></w:p>");
            break;
        case BLK_NUM:
            num++;
            kl_buf_addf(x, "<w:p><w:pPr><w:spacing w:after=\"60\"/>"
                           "<w:ind w:left=\"720\" w:hanging=\"360\"/></w:pPr>"
                           "<w:r><w:t xml:space=\"preserve\">%d. ", num);
            docx_text(x, blk->text);
            kl_buf_s(x, "</w:t></w:r></w:p>");
            break;
        case BLK_RULE:
            kl_buf_s(x, "<w:p><w:pPr><w:pBdr><w:bottom w:val=\"single\" w:sz=\"6\" "
                        "w:space=\"1\" w:color=\"999999\"/></w:pBdr></w:pPr></w:p>");
            break;
        default:
            break;
        }
        if (blk->kind != BLK_NUM) num = 0;
    }
    kl_buf_s(x, "<w:sectPr><w:pgSz w:w=\"11906\" w:h=\"16838\"/><w:pgMar w:top=\"1134\" "
                "w:right=\"1134\" w:bottom=\"1134\" w:left=\"1134\" w:header=\"708\" "
                "w:footer=\"708\" w:gutter=\"0\"/></w:sectPr></w:body></w:document>\n");
    return 0;
}

static int build_docx(const char *title, const DocBlocks *bs, KlBuf *zipout) {
    static const char ct[] =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
        "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
        "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
        "<Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>"
        "</Types>";
    static const char rels[] =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
        "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"word/document.xml\"/>"
        "</Relationships>";
    KlBuf doc = {0};
    if (render_docx_body(title, bs, &doc)) { kl_buf_free(&doc); return -1; }
    Zip z = {0};
    zip_dos_time(&z);
    int rc = zip_add(&z, "[Content_Types].xml", ct, sizeof ct - 1) ||
             zip_add(&z, "_rels/.rels", rels, sizeof rels - 1) ||
             zip_add(&z, "word/document.xml", doc.p, doc.n);
    if (!rc) rc = zip_finish(&z, zipout);
    zip_free(&z);
    kl_buf_free(&doc);
    return rc ? -1 : 0;
}

// ---- XLSX rendering --------------------------------------------------------

typedef struct {
    char **field;
    int n;
} CsvRow;

typedef struct {
    CsvRow *v;
    int n, cap;
} CsvRows;

static void csv_free(CsvRows *rows) {
    for (int i = 0; i < rows->n; i++) {
        for (int j = 0; j < rows->v[i].n; j++) free(rows->v[i].field[j]);
        free(rows->v[i].field);
    }
    free(rows->v);
    memset(rows, 0, sizeof *rows);
}

static int csv_push_field(CsvRow *r, const char *s, size_t n) {
    char **p = realloc(r->field, (size_t)(r->n + 1) * sizeof *p);
    if (!p) return -1;
    r->field = p;
    char *copy = malloc(n + 1);
    if (!copy) return -1;
    memcpy(copy, s, n);
    copy[n] = 0;
    r->field[r->n++] = copy;
    return 0;
}

static int csv_push_row(CsvRows *rows, CsvRow *r) {
    if (rows->n == rows->cap) {
        int nc = rows->cap ? rows->cap * 2 : 16;
        CsvRow *p = realloc(rows->v, (size_t)nc * sizeof *p);
        if (!p) return -1;
        rows->v = p;
        rows->cap = nc;
    }
    rows->v[rows->n++] = *r;
    memset(r, 0, sizeof *r);
    return 0;
}

static int parse_csv(const char *s, CsvRows *rows) {
    CsvRow row = {0};
    KlBuf field = {0};
    int in_quote = 0;
    while (*s) {
        char c = *s++;
        if (in_quote) {
            if (c == '"') {
                if (*s == '"') { kl_buf_c(&field, '"'); s++; }
                else in_quote = 0;
            } else {
                kl_buf_c(&field, c);
            }
            continue;
        }
        if (c == '"' && field.n == 0) { in_quote = 1; continue; }
        if (c == ',') {
            if (csv_push_field(&row, field.p ? field.p : "", field.n)) goto fail;
            field.n = 0;
            if (field.p) field.p[0] = 0;
            if (row.n > DOC_MAX_COLS) goto fail;
            continue;
        }
        if (c == '\r') continue;
        if (c == '\n') {
            if (csv_push_field(&row, field.p ? field.p : "", field.n)) goto fail;
            field.n = 0;
            if (field.p) field.p[0] = 0;
            if (csv_push_row(rows, &row)) goto fail;
            if (rows->n > DOC_MAX_ROWS) goto fail;
            continue;
        }
        kl_buf_c(&field, c);
    }
    if (in_quote) goto fail;
    if (field.n || row.n) {
        if (csv_push_field(&row, field.p ? field.p : "", field.n)) goto fail;
        if (csv_push_row(rows, &row)) goto fail;
    }
    kl_buf_free(&field);
    return 0;
fail:
    kl_buf_free(&field);
    free(row.field);
    return -1;
}

static void cell_ref(int row, int col, char *out, size_t cap) {
    char letters[8];
    int n = 0;
    int c = col;
    while (c >= 0 && n < (int)sizeof letters - 1) {
        letters[n++] = (char)('A' + c % 26);
        c = c / 26 - 1;
    }
    char rev[8];
    for (int i = 0; i < n; i++) rev[i] = letters[n - 1 - i];
    rev[n] = 0;
    snprintf(out, cap, "%s%d", rev, row + 1);
}

static int looks_number(const char *s) {
    if (!s || !*s) return 0;
    const char *p = s;
    if (*p == '-' || *p == '+') p++;
    if (!isdigit((unsigned char)*p) && *p != '.') return 0;
    int digits = 0, dot = 0;
    for (; *p; p++) {
        if (isdigit((unsigned char)*p)) { digits++; continue; }
        if (*p == '.' && !dot) { dot = 1; continue; }
        return 0;
    }
    return digits > 0;
}

static void sanitize_sheet_name(const char *title, char *out, size_t cap) {
    const char *src = (title && *title) ? title : "Sheet1";
    size_t n = 0;
    for (; *src && n + 1 < cap && n < 31; src++) {
        char c = *src;
        if (c == '[' || c == ']' || c == ':' || c == '*' || c == '?' ||
            c == '/' || c == '\\' || c == '\'' || (unsigned char)c < 0x20)
            c = '_';
        out[n++] = c;
    }
    if (n == 0) {
        snprintf(out, cap, "Sheet1");
        return;
    }
    size_t i = n;
    while (i > 0 && ((unsigned char)out[i - 1] & 0xC0) == 0x80) i--;
    if (i > 0) {
        unsigned char lead = (unsigned char)out[i - 1];
        size_t need = (lead & 0xF8) == 0xF0 ? 4 :
                      (lead & 0xF0) == 0xE0 ? 3 :
                      (lead & 0xE0) == 0xC0 ? 2 : 1;
        if (i - 1 + need > n) n = i - 1;
    }
    if (n == 0) snprintf(out, cap, "Sheet1");
    else out[n] = 0;
}

static int build_xlsx(const char *title, const char *content, KlBuf *zipout) {
    CsvRows rows = {0};
    if (parse_csv(content, &rows)) { csv_free(&rows); return -1; }
    KlBuf sheet = {0};
    kl_buf_s(&sheet, "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
                     "<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\"><sheetData>");
    for (int i = 0; i < rows.n; i++) {
        kl_buf_addf(&sheet, "<row r=\"%d\">", i + 1);
        for (int j = 0; j < rows.v[i].n; j++) {
            char ref[16];
            cell_ref(i, j, ref, sizeof ref);
            const char *v = rows.v[i].field[j];
            if (looks_number(v)) {
                kl_buf_addf(&sheet, "<c r=\"%s\"><v>%s</v></c>", ref, v);
            } else {
                kl_buf_addf(&sheet, "<c r=\"%s\" t=\"inlineStr\"><is><t xml:space=\"preserve\">", ref);
                xml_escape(&sheet, v);
                kl_buf_s(&sheet, "</t></is></c>");
            }
        }
        kl_buf_s(&sheet, "</row>");
    }
    kl_buf_s(&sheet, "</sheetData></worksheet>\n");

    char name[40];
    sanitize_sheet_name(title, name, sizeof name);
    KlBuf wb = {0};
    kl_buf_s(&wb, "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
                  "<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" "
                  "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">"
                  "<sheets><sheet name=\"");
    xml_escape(&wb, name);
    kl_buf_s(&wb, "\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>");

    static const char ct[] =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
        "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
        "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
        "<Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>"
        "<Override PartName=\"/xl/worksheets/sheet1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>"
        "</Types>";
    static const char rels[] =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
        "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"xl/workbook.xml\"/>"
        "</Relationships>";
    static const char wbrels[] =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
        "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet1.xml\"/>"
        "</Relationships>";

    Zip z = {0};
    zip_dos_time(&z);
    int rc = zip_add(&z, "[Content_Types].xml", ct, sizeof ct - 1) ||
             zip_add(&z, "_rels/.rels", rels, sizeof rels - 1) ||
             zip_add(&z, "xl/workbook.xml", wb.p, wb.n) ||
             zip_add(&z, "xl/_rels/workbook.xml.rels", wbrels, sizeof wbrels - 1) ||
             zip_add(&z, "xl/worksheets/sheet1.xml", sheet.p, sheet.n);
    if (!rc) rc = zip_finish(&z, zipout);
    zip_free(&z);
    kl_buf_free(&sheet);
    kl_buf_free(&wb);
    csv_free(&rows);
    return rc ? -1 : 0;
}

// ---- public entry ----------------------------------------------------------

static int write_atomic(const char *path, const void *data, size_t n, char **err) {
    char tmpl[4096];
    if (snprintf(tmpl, sizeof tmpl, "%s.tmpXXXXXX", path) >= (int)sizeof tmpl) {
        if (err) *err = strdup("ERROR: path too long");
        return -1;
    }
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        if (err) *err = kl_asprintf("ERROR: cannot create %s: %s", path, strerror(errno));
        return -1;
    }
    fchmod(fd, 0644);
    int bad = kl_write_all(fd, data, n);
    if (close(fd) != 0) bad = 1;
    if (!bad && rename(tmpl, path) != 0) bad = 1;
    if (bad) {
        unlink(tmpl);
        if (err) *err = kl_asprintf("ERROR: cannot write %s: %s", path, strerror(errno));
        return -1;
    }
    return 0;
}

static const char *ext_of(const char *path) {
    const char *dot = strrchr(path, '.');
    const char *slash = strrchr(path, '/');
    if (!dot || (slash && dot < slash) || !dot[1]) return "";
    return dot + 1;
}

static int fmt_is(const char *fmt, const char *want) {
    return fmt && !strcasecmp(fmt, want);
}

int agent_doc_write(const char *path, const char *format, const char *title,
                    const char *content, char **out, char **err) {
    if (!path || !*path) {
        if (err) *err = strdup("ERROR: write_doc needs a non-empty \"path\".");
        return -1;
    }
    if (!content) {
        if (err) *err = strdup("ERROR: write_doc needs \"content\" (may be an empty string).");
        return -1;
    }
    size_t n = strlen(content);
    if (n > DOC_MAX_BYTES) {
        if (err) *err = kl_asprintf("ERROR: refusing to write %zu bytes of content (limit %d).",
                                    n, DOC_MAX_BYTES);
        return -1;
    }
    const char *fmt = (format && *format) ? format : ext_of(path);
    if (fmt_is(fmt, "markdown")) fmt = "md";
    if (fmt_is(fmt, "htm")) fmt = "html";

    int rc = 0;
    KlBuf payload = {0};
    const char *what = fmt;
    if (fmt_is(fmt, "txt") || fmt_is(fmt, "md") || fmt_is(fmt, "csv")) {
        if (kl_buf_add(&payload, content, n)) rc = -1;
    } else if (fmt_is(fmt, "json")) {
        const char *end = NULL;
        if (kl_json_skip(content, content + n, &end, 0) || !end) {
            if (err) *err = strdup("ERROR: invalid JSON content.");
            return -1;
        }
        if (kl_buf_add(&payload, content, n)) rc = -1;
    } else if (fmt_is(fmt, "html")) {
        DocBlocks bs = {0};
        if (agent_doc_parse_blocks(content, &bs)) rc = -1;
        else rc = render_html(title, &bs, &payload);
        agent_doc_blocks_free(&bs);
    } else if (fmt_is(fmt, "docx")) {
        DocBlocks bs = {0};
        if (agent_doc_parse_blocks(content, &bs)) rc = -1;
        else rc = build_docx(title, &bs, &payload);
        agent_doc_blocks_free(&bs);
    } else if (fmt_is(fmt, "xlsx")) {
        rc = build_xlsx(title, content, &payload);
        if (rc && err && !*err) *err = strdup("ERROR: cannot build XLSX (check the CSV content).");
    } else if (fmt_is(fmt, "pdf")) {
        DocBlocks bs = {0};
        if (agent_doc_parse_blocks(content, &bs)) rc = -1;
        else rc = agent_pdf_build(title, &bs, &payload, err);
        agent_doc_blocks_free(&bs);
    } else {
        if (err)
            *err = kl_asprintf("ERROR: unsupported document format \"%s\" "
                               "(use txt, md, csv, json, html, docx, xlsx or pdf).", fmt);
        return -1;
    }

    if (rc) {
        kl_buf_free(&payload);
        if (err && !*err) *err = strdup("ERROR: out of memory while building the document.");
        return -1;
    }
    if (payload.n > DOC_MAX_OUTPUT) {
        kl_buf_free(&payload);
        if (err) *err = kl_asprintf("ERROR: document is too large (%zu bytes, limit %d).",
                                    payload.n, DOC_MAX_OUTPUT);
        return -1;
    }
    rc = write_atomic(path, payload.p ? payload.p : "", payload.n, err);
    size_t written = payload.n;
    kl_buf_free(&payload);
    if (rc) return -1;
    if (out) *out = kl_asprintf("wrote %zu bytes to %s (%s)", written, path, what);
    return 0;
}
