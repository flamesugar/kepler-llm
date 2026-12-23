// test_agent_tools — argument parsing and the local tools, no model needed.
#include "agent_tools.h"
#include "../src/agent_tools_internal.h"
#include "calc.h"
#include "kl_util.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int failures = 0;

static void check(int cond, const char *what) {
    printf("%-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) failures++;
}

static int has(const char *s, const char *sub) {
    return s && strstr(s, sub) != NULL;
}

static void remove_tree(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (d) {
            struct dirent *de;
            while ((de = readdir(d))) {
                if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
                    continue;
                char child[PATH_MAX];
                if (snprintf(child, sizeof child, "%s/%s", path, de->d_name) <
                    (int)sizeof child)
                    remove_tree(child);
            }
            closedir(d);
        }
        rmdir(path);
    } else {
        unlink(path);
    }
}


// ---- write_doc helpers ----------------------------------------------------

static char *read_file_all(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *b = malloc((size_t)sz + 1);
    if (!b) { fclose(f); return NULL; }
    size_t got = fread(b, 1, (size_t)sz, f);
    fclose(f);
    b[got] = 0;
    if (len) *len = got;
    return b;
}

static int count_lines(const char *path) {
    size_t n = 0;
    char *s = read_file_all(path, &n);
    if (!s) return 0;
    int c = 0;
    for (size_t i = 0; i < n; i++)
        if (s[i] == '\n') c++;
    free(s);
    return c;
}

static char *save_env(const char *name) {
    const char *v = getenv(name);
    return v ? strdup(v) : NULL;
}

static void restore_env(const char *name, char *v) {
    if (v) setenv(name, v, 1);
    else unsetenv(name);
    free(v);
}

static uint32_t test_crc32(const unsigned char *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    }
    return c ^ 0xFFFFFFFFu;
}

static uint16_t zle16(const unsigned char *p) {
    return (uint16_t)(p[0] | (p[1] << 8));
}

static uint32_t zle32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// Validate a stored-entry ZIP we produced (local headers, CRC32, central
// directory, EOCD, entry count). Returns 1 when entry `want` exists (and
// contains `sub` when non-NULL), 0 when it is missing, -1 when malformed.
static int zip_lookup(const unsigned char *z, size_t n, const char *want,
                      const char *sub) {
    size_t off = 0;
    int found = 0, entries = 0;
    while (off + 30 <= n && zle32(z + off) == 0x04034b50u) {
        uint32_t crc = zle32(z + off + 14);
        uint32_t cs = zle32(z + off + 18), us = zle32(z + off + 22);
        uint16_t nl = zle16(z + off + 26), xl = zle16(z + off + 28);
        size_t d0 = off + 30u + nl + xl;
        if (d0 > n || d0 + cs > n || cs != us) return -1;
        if (test_crc32(z + d0, cs) != crc) return -1;
        entries++;
        char nm[256];
        if (nl >= sizeof nm) return -1;
        memcpy(nm, z + off + 30, nl);
        nm[nl] = 0;
        if (!strcmp(nm, want)) {
            found = 1;
            if (sub) {
                char *data = malloc(cs + 1);
                if (!data) return -1;
                memcpy(data, z + d0, cs);
                data[cs] = 0;
                found = strstr(data, sub) != NULL;
                free(data);
            }
        }
        off = d0 + cs;
    }
    if (entries == 0 || off + 4 > n || zle32(z + off) != 0x02014b50u) return -1;
    if (n < 22 || zle32(z + n - 22) != 0x06054b50u) return -1;
    if (zle16(z + n - 22 + 10) != entries) return -1;
    return found;
}

static int mem_has(const void *hay, size_t n, const void *needle, size_t m) {
    if (m == 0) return 1;
    if (!hay || n < m) return 0;
    const unsigned char *h = hay, *nd = needle;
    for (size_t i = 0; i + m <= n; i++)
        if (h[i] == nd[0] && !memcmp(h + i, nd, m)) return 1;
    return 0;
}

static int pdf_has(const unsigned char *z, size_t n, const char *s) {
    return mem_has(z, n, s, strlen(s));
}

static int pdf_int_after(const unsigned char *z, size_t n, const char *key) {
    size_t kl = strlen(key);
    for (size_t i = 0; i + kl < n; i++) {
        if (memcmp(z + i, key, kl)) continue;
        size_t j = i + kl;
        int v = 0, d = 0;
        while (j < n && z[j] >= '0' && z[j] <= '9') {
            v = v * 10 + (z[j] - '0');
            j++; d++;
        }
        if (d) return v;
    }
    return -1;
}

// Validate PDF xref offsets: each in-use entry points at "<obj> 0 obj", object
// 0 is free, the xref location from startxref matches, and the trailer names
// the catalog and info objects.
static int pdf_xref_ok(const unsigned char *p, size_t n) {
    const char *sx = "startxref\n";
    size_t sl = strlen(sx), pos = (size_t)-1;
    for (size_t i = 0; i + sl <= n; i++)
        if (!memcmp(p + i, sx, sl)) pos = i;
    if (pos == (size_t)-1) return 0;
    size_t q = pos + sl, xref = 0;
    int digits = 0;
    while (q < n && p[q] >= '0' && p[q] <= '9') {
        xref = xref * 10 + (size_t)(p[q] - '0');
        q++; digits++;
    }
    if (!digits || xref >= n || p[q] != '\n') return 0;
    q++;
    while (q < n && (p[q] == '\n' || p[q] == '\r')) q++;
    if (q + 5 > n || memcmp(p + q, "%%EOF", 5)) return 0;
    const char *tag = "xref\n0 ";
    size_t tl = strlen(tag);
    if (xref + tl >= n || memcmp(p + xref, tag, tl)) return 0;
    size_t e = xref + tl;
    int total = 0; digits = 0;
    while (e < n && p[e] >= '0' && p[e] <= '9') {
        total = total * 10 + (p[e] - '0');
        e++; digits++;
    }
    if (!digits || total < 2 || e >= n || p[e] != '\n') return 0;
    e++;
    for (int i = 0; i < total; i++) {
        if (e + 20 > n) return 0;
        if (p[e + 10] != ' ' || p[e + 16] != ' ' ||
            p[e + 18] != ' ' || p[e + 19] != '\n')
            return 0;
        if (i == 0) {
            if (p[e + 17] != 'f') return 0;
        } else {
            if (p[e + 17] != 'n') return 0;
            size_t off = 0;
            for (int k = 0; k < 10; k++) {
                if (p[e + k] < '0' || p[e + k] > '9') return 0;
                off = off * 10 + (size_t)(p[e + k] - '0');
            }
            char hdr[32];
            int hl = snprintf(hdr, sizeof hdr, "%d 0 obj", i);
            if (hl <= 0 || off + (size_t)hl > n || memcmp(p + off, hdr, (size_t)hl))
                return 0;
        }
        e += 20;
    }
    const char *tr = "trailer\n<< /Size ";
    size_t trl = strlen(tr);
    if (e + trl >= n || memcmp(p + e, tr, trl)) return 0;
    size_t win = n - e < 256 ? n - e : 256;
    return mem_has(p + e, win, "/Root 1 0 R", 11) &&
           mem_has(p + e, win, "/Info 8 0 R", 11);
}

static int pdf_font_available(void) {
    const char *env = getenv("KEPLER_PDF_FONT");
    if (env && *env) return access(env, R_OK) == 0;
    static const char *cands[] = {
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        NULL
    };
    for (int i = 0; cands[i]; i++)
        if (access(cands[i], R_OK) == 0) return 1;
    const char *home = getenv("HOME");
    if (!home || !*home) return 0;
    static const char *rel[] = {
        "/.local/share/fonts/DejaVuSans.ttf",
        "/.fonts/DejaVuSans.ttf",
        "/.local/share/fonts/LiberationSans-Regular.ttf"
    };
    for (size_t i = 0; i < sizeof rel / sizeof rel[0]; i++) {
        char path[PATH_MAX];
        if (snprintf(path, sizeof path, "%s%s", home, rel[i]) < (int)sizeof path &&
            access(path, R_OK) == 0)
            return 1;
    }
    return 0;
}

static int doc_tool(const char *path, const char *format, const char *title,
                    const char *content, char **out) {
    KlBuf b = {0};
    kl_buf_s(&b, "{\"path\":\"");
    kl_json_escape(&b, path);
    if (format) {
        kl_buf_s(&b, "\",\"format\":\"");
        kl_json_escape(&b, format);
    }
    if (title) {
        kl_buf_s(&b, "\",\"title\":\"");
        kl_json_escape(&b, title);
    }
    if (content) {
        kl_buf_s(&b, "\",\"content\":\"");
        kl_json_escape(&b, content);
    }
    kl_buf_s(&b, "\"}");
    int rc = agent_tool_run("write_doc", b.p, out);
    kl_buf_free(&b);
    return rc;
}


// ---- PDF read_file fixtures -----------------------------------------------

static uint32_t adler32_test(const unsigned char *p, size_t n) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < n; i++) {
        a = (a + p[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

// Wrap bytes in a zlib stream using stored Deflate blocks (level 0).
static unsigned char *zlib_stored_test(const unsigned char *in, size_t n,
                                       size_t *outn) {
    size_t cap = 2 + 5 + n + 4;
    unsigned char *o = malloc(cap);
    if (!o) return NULL;
    size_t k = 0;
    o[k++] = 0x78;
    o[k++] = 0x01;
    o[k++] = 0x01; // BFINAL=1, BTYPE=00 (stored)
    o[k++] = (unsigned char)(n & 0xFF);
    o[k++] = (unsigned char)((n >> 8) & 0xFF);
    o[k++] = (unsigned char)(~n & 0xFF);
    o[k++] = (unsigned char)(((~n) >> 8) & 0xFF);
    memcpy(o + k, in, n);
    k += n;
    uint32_t ad = adler32_test(in, n);
    o[k++] = (unsigned char)(ad >> 24);
    o[k++] = (unsigned char)(ad >> 16);
    o[k++] = (unsigned char)(ad >> 8);
    o[k++] = (unsigned char)ad;
    *outn = k;
    return o;
}

static void pdf_fixture_obj(KlBuf *b, int num, const char *body) {
    kl_buf_addf(b, "%d 0 obj\n%s\nendobj\n", num, body);
}

static void pdf_fixture_stream(KlBuf *b, int num, const char *extra,
                               const unsigned char *data, size_t len) {
    kl_buf_addf(b, "%d 0 obj\n<< /Length %zu%s%s >>\nstream\n", num, len,
                (extra && *extra) ? " " : "", extra ? extra : "");
    kl_buf_add(b, data, len);
    kl_buf_s(b, "\nendstream\nendobj\n");
}

static int pdf_fixture_save(const char *path, KlBuf *b) {
    FILE *f = fopen(path, "wb");
    if (!f) { kl_buf_free(b); return -1; }
    int ok = (b->n == 0 || fwrite(b->p, 1, b->n, f) == b->n);
    if (fclose(f) != 0) ok = 0;
    kl_buf_free(b);
    return ok ? 0 : -1;
}

static void pdf_fixture_end(KlBuf *b, const char *trailer_extra) {
    kl_buf_s(b, "trailer\n<< /Size 99 /Root 1 0 R");
    if (trailer_extra) {
        kl_buf_s(b, " ");
        kl_buf_s(b, trailer_extra);
    }
    kl_buf_s(b, " >>\n%%EOF\n");
}

// Fixed-Huffman Flate stream of "BT /F1 12 Tf 72 720 Td <0001..0007> Tj ET".
static const unsigned char pdf_flate_cyr[] = {
    0x78, 0xda, 0x73, 0x0a, 0x51, 0xd0, 0x77, 0x33, 0x54, 0x30, 0x34, 0x52,
    0x08, 0x49, 0x53, 0x30, 0x37, 0x02, 0x22, 0x03, 0x85, 0x90, 0x14, 0x05,
    0x1b, 0x03, 0x03, 0x03, 0x43, 0x20, 0x36, 0x02, 0x62, 0x63, 0x20, 0x36,
    0x01, 0x62, 0x53, 0x20, 0x36, 0x03, 0x62, 0x73, 0x3b, 0x85, 0x90, 0x2c,
    0x05, 0xd7, 0x10, 0x00, 0x6f, 0xcb, 0x0c, 0x61
};

// Dynamic-Huffman Flate stream of a WinAnsi text block with four lines.
static const unsigned char pdf_flate_dyn[] = {
    0x78, 0xda, 0x35, 0x90, 0xcd, 0x4e, 0x03, 0x31, 0x0c, 0x84, 0xef, 0x7d,
    0x8a, 0x39, 0x82, 0x54, 0x2d, 0xb4, 0x17, 0xee, 0x08, 0xb8, 0xc0, 0x71,
    0x79, 0x80, 0x34, 0x71, 0xb7, 0x2e, 0xf9, 0x6b, 0x62, 0x2f, 0x85, 0xa7,
    0xc7, 0xdb, 0x15, 0x52, 0x0e, 0xb1, 0x1d, 0xcf, 0x7c, 0x93, 0xe7, 0x11,
    0x0f, 0x6f, 0x3b, 0xec, 0xf6, 0x18, 0x8f, 0x78, 0xda, 0xdb, 0x79, 0xc4,
    0x18, 0x70, 0xf7, 0x4e, 0x35, 0x52, 0x43, 0x28, 0x5e, 0x13, 0x65, 0x01,
    0x5d, 0xa5, 0x39, 0x2f, 0x5c, 0x32, 0x84, 0xba, 0x0c, 0x18, 0x4f, 0x84,
    0x8b, 0xb2, 0xff, 0xc2, 0xa1, 0x95, 0xef, 0x8c, 0x63, 0xb9, 0xe2, 0xac,
    0xa9, 0x76, 0x94, 0xd9, 0x16, 0xc5, 0xc6, 0xd1, 0xfd, 0xfe, 0x98, 0xc2,
    0x34, 0x6c, 0x3e, 0x4a, 0xa3, 0x04, 0xae, 0x5d, 0x93, 0x35, 0x62, 0x69,
    0xe8, 0x2c, 0x70, 0x89, 0x64, 0x0b, 0x5f, 0x72, 0x27, 0x2f, 0x24, 0xda,
    0xe0, 0x02, 0x57, 0xee, 0x9e, 0xf3, 0x04, 0x8a, 0x6c, 0xc3, 0x4e, 0xc1,
    0x16, 0x40, 0xac, 0x3d, 0x95, 0x60, 0xd6, 0xa9, 0xda, 0x32, 0x67, 0xcf,
    0x81, 0x83, 0x1a, 0x97, 0x8a, 0xd9, 0x1c, 0x4c, 0x1e, 0x24, 0xab, 0x34,
    0x21, 0xb9, 0x29, 0x3b, 0xb8, 0xc8, 0x17, 0x75, 0xc3, 0xe6, 0xd3, 0xe0,
    0x33, 0x27, 0xd3, 0x46, 0xe2, 0xe5, 0x32, 0x5b, 0xe9, 0xd2, 0x76, 0xa1,
    0xef, 0xc8, 0xa5, 0x4b, 0xd3, 0x60, 0xf9, 0xa8, 0x79, 0x16, 0x77, 0x4b,
    0xa8, 0x31, 0xba, 0xe4, 0xcb, 0xaa, 0xbc, 0x3c, 0xe2, 0xce, 0x8b, 0xd3,
    0x4d, 0x92, 0xab, 0x3d, 0x06, 0x39, 0x03, 0x4f, 0xc6, 0x54, 0xd6, 0x00,
    0x66, 0x25, 0xc3, 0xe6, 0x65, 0x91, 0x74, 0x2a, 0x04, 0x6e, 0x6a, 0x24,
    0x6b, 0x56, 0xce, 0x68, 0x54, 0x1b, 0x9d, 0x28, 0x07, 0x6a, 0x16, 0xdc,
    0x1a, 0x73, 0x89, 0x5a, 0xcd, 0x8e, 0x0c, 0xc7, 0x92, 0x82, 0x7a, 0x27,
    0x78, 0x8e, 0xf1, 0xff, 0x87, 0x2c, 0x90, 0xe2, 0xa8, 0x13, 0x3b, 0x41,
    0x5e, 0x80, 0x50, 0x5d, 0xb3, 0x42, 0xdb, 0x70, 0x8f, 0xf1, 0x8c, 0xd7,
    0xf1, 0x0f, 0x42, 0xcf, 0x9f, 0x2a
};


static int make_pdf_win_fixture(const char *path) {
    static const char content1[] =
        "BT /F1 12 Tf 72 720 Td (Hello PDF & more) Tj 0 -14 Td (Second line) Tj ET";
    static const char content2[] =
        "BT /F1 12 Tf 72 720 Td (Page two) Tj ET";
    static const char digits[] = "0123456789ABCDEF";
    size_t z1n = 0;
    unsigned char *z1 = zlib_stored_test((const unsigned char *)content1,
                                         strlen(content1), &z1n);
    if (!z1) return -1;
    KlBuf hex2 = {0};
    for (size_t i = 0; content2[i]; i++) {
        unsigned char c = (unsigned char)content2[i];
        kl_buf_c(&hex2, digits[c >> 4]);
        kl_buf_c(&hex2, digits[c & 15]);
    }
    kl_buf_c(&hex2, '>');
    KlBuf b = {0};
    kl_buf_s(&b, "%PDF-1.4\n");
    pdf_fixture_obj(&b, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf_fixture_obj(&b, 2, "<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>");
    pdf_fixture_obj(&b, 3, "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>");
    pdf_fixture_obj(&b, 4, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>");
    pdf_fixture_obj(&b, 5, "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 7 0 R >>");
    pdf_fixture_stream(&b, 6, "/Filter /FlateDecode", z1, z1n);
    pdf_fixture_stream(&b, 7, "/Filter /ASCIIHexDecode",
                       (const unsigned char *)(hex2.p ? hex2.p : ""), hex2.n);
    pdf_fixture_end(&b, NULL);
    free(z1);
    kl_buf_free(&hex2);
    return pdf_fixture_save(path, &b);
}

static int make_pdf_cyr_fixture(const char *path) {
    static const char cmap[] =
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "1 begincodespacerange\n"
        "<0000> <FFFF>\n"
        "endcodespacerange\n"
        "5 beginbfchar\n"
        "<0001> <041F>\n"
        "<0002> <0440>\n"
        "<0003> <0438>\n"
        "<0004> <0432>\n"
        "<0005> <0435>\n"
        "endbfchar\n"
        "1 beginbfrange\n"
        "<0006> <0007> <0442>\n"
        "endbfrange\n"
        "endcmap\n"
        "end\n"
        "end\n";
    KlBuf b = {0};
    kl_buf_s(&b, "%PDF-1.5\n");
    pdf_fixture_obj(&b, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf_fixture_obj(&b, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf_fixture_obj(&b, 3, "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>");
    pdf_fixture_obj(&b, 4, "<< /Type /Font /Subtype /Type0 /BaseFont /Test /Encoding /Identity-H /ToUnicode 6 0 R >>");
    pdf_fixture_stream(&b, 5, "/Filter /FlateDecode", pdf_flate_cyr,
                       sizeof pdf_flate_cyr);
    pdf_fixture_stream(&b, 6, NULL, (const unsigned char *)cmap,
                       strlen(cmap));
    pdf_fixture_end(&b, NULL);
    return pdf_fixture_save(path, &b);
}

static int make_pdf_dyn_fixture(const char *path) {
    KlBuf b = {0};
    kl_buf_s(&b, "%PDF-1.5\n");
    pdf_fixture_obj(&b, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf_fixture_obj(&b, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf_fixture_obj(&b, 3, "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>");
    pdf_fixture_obj(&b, 4, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>");
    pdf_fixture_stream(&b, 5, "/Filter /FlateDecode", pdf_flate_dyn,
                       sizeof pdf_flate_dyn);
    pdf_fixture_end(&b, NULL);
    return pdf_fixture_save(path, &b);
}

// kind: 0 encrypted, 1 malformed (no /Pages), 2 scanned page with no text.
static int make_pdf_error_fixture(const char *path, int kind) {
    KlBuf b = {0};
    kl_buf_s(&b, "%PDF-1.4\n");
    if (kind == 0) {
        static const char body[] = "BT /F1 12 Tf 72 720 Td (secret) Tj ET";
        pdf_fixture_obj(&b, 1, "<< /Type /Catalog /Pages 2 0 R >>");
        pdf_fixture_obj(&b, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        pdf_fixture_obj(&b, 3, "<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>");
        pdf_fixture_stream(&b, 4, NULL, (const unsigned char *)body,
                           strlen(body));
        pdf_fixture_end(&b, "/Encrypt 9 0 R");
    } else if (kind == 1) {
        pdf_fixture_obj(&b, 1, "<< /Type /Catalog >>");
        pdf_fixture_end(&b, NULL);
    } else {
        static const char body[] = "q 100 0 0 100 0 0 cm /Im1 Do Q";
        pdf_fixture_obj(&b, 1, "<< /Type /Catalog /Pages 2 0 R >>");
        pdf_fixture_obj(&b, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        pdf_fixture_obj(&b, 3, "<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>");
        pdf_fixture_stream(&b, 4, NULL, (const unsigned char *)body,
                           strlen(body));
        pdf_fixture_end(&b, NULL);
    }
    return pdf_fixture_save(path, &b);
}

// ---- fake loopback Chrome DevTools Protocol server for read_page ----------

static int test_read_n(int fd, void *buf, size_t n) {
    unsigned char *p = buf;
    while (n) {
        ssize_t r = read(fd, p, n);
        if (r > 0) { p += r; n -= (size_t)r; continue; }
        if (r < 0 && errno == EINTR) continue;
        return -1;
    }
    return 0;
}

static void test_write_all(int fd, const void *buf, size_t n) {
    const char *p = buf;
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w > 0) { p += w; n -= (size_t)w; continue; }
        if (w < 0 && errno == EINTR) continue;
        return;
    }
}

static int test_read_headers(int fd, char *buf, size_t cap) {
    size_t n = 0;
    while (n + 1 < cap) {
        char ch;
        ssize_t r = read(fd, &ch, 1);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return -1;
        buf[n++] = ch;
        buf[n] = 0;
        if (n >= 4 && !memcmp(buf + n - 4, "\r\n\r\n", 4)) return (int)n;
    }
    return -1;
}

static int test_header_value(const char *head, const char *name, char *out,
                             size_t cap) {
    size_t nl = strlen(name);
    const char *p = head;
    while (*p) {
        const char *e = strstr(p, "\r\n");
        if (!e) break;
        if ((size_t)(e - p) > nl && !strncasecmp(p, name, nl) && p[nl] == ':') {
            const char *v = p + nl + 1;
            while (v < e && (*v == ' ' || *v == '\t')) v++;
            size_t n = (size_t)(e - v);
            if (n >= cap) n = cap - 1;
            memcpy(out, v, n);
            out[n] = 0;
            return 0;
        }
        p = e + 2;
    }
    return -1;
}

typedef struct {
    uint32_t h[5];
    uint64_t len;
    unsigned char block[64];
    size_t used;
} TestSha1;

static uint32_t test_rol(uint32_t v, int n) {
    return (v << n) | (v >> (32 - n));
}

static void test_sha1_block(TestSha1 *s, const unsigned char *p) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
               ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
    for (int i = 16; i < 80; i++)
        w[i] = test_rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3], e = s->h[4];
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
        else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1u; }
        else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
        else { f = b ^ c ^ d; k = 0xCA62C1D6u; }
        uint32_t t = test_rol(a, 5) + f + e + k + w[i];
        e = d; d = c; c = test_rol(b, 30); b = a; a = t;
    }
    s->h[0] += a; s->h[1] += b; s->h[2] += c; s->h[3] += d; s->h[4] += e;
}

static void test_sha1(const unsigned char *data, size_t n,
                      unsigned char out[20]) {
    TestSha1 s = { { 0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u,
                     0xC3D2E1F0u }, 0, {0}, 0 };
    s.len = n;
    size_t i = 0;
    while (i + 64 <= n) { test_sha1_block(&s, data + i); i += 64; }
    size_t used = n - i;
    memcpy(s.block, data + i, used);
    s.block[used++] = 0x80;
    if (used > 56) {
        memset(s.block + used, 0, 64 - used);
        test_sha1_block(&s, s.block);
        used = 0;
    }
    memset(s.block + used, 0, 56 - used);
    uint64_t bits = (uint64_t)n * 8;
    for (int j = 0; j < 8; j++)
        s.block[56 + j] = (unsigned char)(bits >> ((7 - j) * 8));
    test_sha1_block(&s, s.block);
    for (int j = 0; j < 5; j++) {
        out[j * 4] = (unsigned char)(s.h[j] >> 24);
        out[j * 4 + 1] = (unsigned char)(s.h[j] >> 16);
        out[j * 4 + 2] = (unsigned char)(s.h[j] >> 8);
        out[j * 4 + 3] = (unsigned char)s.h[j];
    }
}

static void test_b64(const unsigned char *in, size_t n, char *out) {
    static const char tbl[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t o = 0;
    for (size_t i = 0; i < n; i += 3) {
        unsigned v = (unsigned)in[i] << 16;
        if (i + 1 < n) v |= (unsigned)in[i + 1] << 8;
        if (i + 2 < n) v |= (unsigned)in[i + 2];
        out[o++] = tbl[(v >> 18) & 63];
        out[o++] = tbl[(v >> 12) & 63];
        out[o++] = (i + 1 < n) ? tbl[(v >> 6) & 63] : '=';
        out[o++] = (i + 2 < n) ? tbl[v & 63] : '=';
    }
    out[o] = 0;
}

static void test_ws_accept(const char *key, char *out) {
    char src[256];
    snprintf(src, sizeof src, "%s258EAFA5-E914-47DA-95CA-C5AB0DC85B11", key);
    unsigned char digest[20];
    test_sha1((const unsigned char *)src, strlen(src), digest);
    test_b64(digest, sizeof digest, out);
}

static char *test_read_ws_frame(int fd) {
    unsigned char h[2];
    if (test_read_n(fd, h, 2) != 0) return NULL;
    int masked = (h[1] & 0x80) != 0;
    uint64_t len = h[1] & 0x7f;
    if (len == 126) {
        unsigned char b[2];
        if (test_read_n(fd, b, 2) != 0) return NULL;
        len = ((uint64_t)b[0] << 8) | b[1];
    } else if (len == 127) {
        unsigned char b[8];
        if (test_read_n(fd, b, 8) != 0) return NULL;
        len = 0;
        for (int i = 0; i < 8; i++) len = (len << 8) | b[i];
    }
    if (len > 65536) return NULL;
    unsigned char mask[4] = {0, 0, 0, 0};
    if (masked && test_read_n(fd, mask, 4) != 0) return NULL;
    char *s = malloc((size_t)len + 1);
    if (!s) return NULL;
    if (len && test_read_n(fd, s, (size_t)len) != 0) { free(s); return NULL; }
    if (masked)
        for (uint64_t i = 0; i < len; i++) s[i] ^= (char)mask[i & 3];
    s[len] = 0;
    return s;
}

static void test_send_ws_text(int fd, const char *s) {
    size_t n = strlen(s);
    unsigned char h[10];
    size_t hn = 0;
    h[hn++] = 0x81;
    if (n <= 125) {
        h[hn++] = (unsigned char)n;
    } else if (n <= 65535) {
        h[hn++] = 126;
        h[hn++] = (unsigned char)(n >> 8);
        h[hn++] = (unsigned char)n;
    } else {
        h[hn++] = 127;
        for (int i = 7; i >= 0; i--)
            h[hn++] = (unsigned char)((uint64_t)n >> (8 * i));
    }
    test_write_all(fd, h, hn);
    test_write_all(fd, s, n);
}

static void test_json_escape(const char *in, char *out, size_t cap) {
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)in;
         *p && o + 8 < cap; p++) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') {
            out[o++] = '\\';
            out[o++] = (char)c;
        } else if (c == '\n') {
            out[o++] = '\\';
            out[o++] = 'n';
        } else if (c == '\r') {
            out[o++] = '\\';
            out[o++] = 'r';
        } else if (c == '\t') {
            out[o++] = '\\';
            out[o++] = 't';
        } else if (c < 0x20) {
            o += (size_t)snprintf(out + o, cap - o, "\\u%04x", c);
        } else {
            out[o++] = (char)c;
        }
    }
    out[o] = 0;
}

static void fake_cdp_serve(int lfd, int port) {
    signal(SIGPIPE, SIG_IGN);
    for (;;) {
        int c = accept(lfd, NULL, NULL);
        if (c < 0) {
            if (errno == EINTR) continue;
            _exit(0);
        }
        char head[8192];
        if (test_read_headers(c, head, sizeof head) < 0) { close(c); continue; }
        char method[16] = "", path[512] = "";
        if (sscanf(head, "%15s %511s", method, path) != 2) { close(c); continue; }
        if (!strcmp(path, "/json/list")) {
            char body[4096];
            int bn = snprintf(body, sizeof body,
                "[{\"id\":\"tab1\",\"type\":\"page\",\"title\":\"First Tab\","
                "\"url\":\"https://example.com/one\","
                "\"webSocketDebuggerUrl\":\"ws://127.0.0.1:%d/devtools/page/tab1\"},"
                "{\"id\":\"sw1\",\"type\":\"service_worker\",\"title\":\"sw\","
                "\"url\":\"https://example.com/sw.js\","
                "\"webSocketDebuggerUrl\":\"ws://127.0.0.1:%d/devtools/page/sw1\"},"
                "{\"id\":\"tab2\",\"type\":\"page\",\"title\":\"Вторая\","
                "\"url\":\"https://example.org/two\","
                "\"webSocketDebuggerUrl\":\"ws://127.0.0.1:%d/devtools/page/tab2\"},"
                "{\"id\":\"tab3\",\"type\":\"page\",\"title\":\"Broken\","
                "\"url\":\"https://example.org/err\","
                "\"webSocketDebuggerUrl\":\"ws://127.0.0.1:%d/devtools/page/err\"},"
                "{\"id\":\"tab4\",\"type\":\"page\",\"title\":\"Remote\","
                "\"url\":\"https://example.org/remote\","
                "\"webSocketDebuggerUrl\":\"ws://10.1.2.3:9222/devtools/page/tab4\"}]",
                port, port, port, port);
            char resp[512];
            int rn = snprintf(resp, sizeof resp,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                "Content-Length: %d\r\nConnection: close\r\n\r\n", bn);
            test_write_all(c, resp, (size_t)rn);
            test_write_all(c, body, (size_t)bn);
        } else if (!strncmp(path, "/devtools/page/", 15) &&
                   !strcmp(method, "GET")) {
            char key[128];
            if (test_header_value(head, "Sec-WebSocket-Key", key, sizeof key) != 0) {
                close(c);
                continue;
            }
            char accept[64], resp[512];
            test_ws_accept(key, accept);
            int rn = snprintf(resp, sizeof resp,
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                "Connection: Upgrade\r\nSec-WebSocket-Accept: %s\r\n\r\n",
                accept);
            test_write_all(c, resp, (size_t)rn);
            char *req = test_read_ws_frame(c);
            if (!req) { close(c); continue; }
            const char *inner = NULL;
            if (!strcmp(path, "/devtools/page/tab1"))
                inner = "{\"title\":\"First Tab\",\"url\":\"https://example.com/one\","
                        "\"text\":\"Hello from tab one\\nLine two\","
                        "\"truncated\":false,"
                        "\"links\":[{\"text\":\"Docs\",\"url\":\"https://example.com/docs\"},"
                        "{\"text\":\"\",\"url\":\"https://example.com/empty\"},"
                        "{\"text\":\"Third\",\"url\":\"https://example.com/three\"}],"
                        "\"links_total\":3}";
            else if (!strcmp(path, "/devtools/page/tab2"))
                inner = "{\"title\":\"Вторая\",\"url\":\"https://example.org/two\","
                        "\"text\":\"Привет\\nмир\",\"truncated\":false,"
                        "\"links\":[],\"links_total\":0}";
            if (!strcmp(path, "/devtools/page/err")) {
                test_send_ws_text(c, "{\"id\":1,\"error\":{\"code\":-32000,"
                                     "\"message\":\"Cannot evaluate\"}}");
            } else if (inner && strstr(req, "\"Runtime.evaluate\"")) {
                char *esc = malloc(8192);
                char *outer = esc ? malloc(16384) : NULL;
                if (esc && outer) {
                    test_json_escape(inner, esc, 8192);
                    snprintf(outer, 16384,
                             "{\"id\":1,\"result\":{\"result\":{\"type\":"
                             "\"string\",\"value\":\"%s\"}}}", esc);
                    test_send_ws_text(c, outer);
                }
                free(outer);
                free(esc);
            } else {
                test_send_ws_text(c, "{\"id\":1,\"error\":{\"code\":-32601,"
                                     "\"message\":\"bad request\"}}");
            }
            free(req);
        }
        close(c);
    }
}

static void check_read_file(const char *path, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return;
    size_t n = fread(out, 1, cap - 1, f);
    out[n] = 0;
    fclose(f);
}

static int run_check_cmd(const char *cmd, char **out) {
    char a[2048];
    snprintf(a, sizeof a, "{\"command\":\"%s\"}", cmd);
    return agent_tool_run("check_command", a, out);
}

static int check_cmd_ok(const char *cmd) {
    char *r = NULL;
    int ok = run_check_cmd(cmd, &r) == 0;
    free(r);
    return ok;
}

static int check_cmd_refused(const char *cmd, const char *needle) {
    char *r = NULL;
    int rc = run_check_cmd(cmd, &r);
    int ok = rc == -1 && r && strstr(r, needle) != NULL;
    free(r);
    return ok;
}

int main(void) {
    char dir[] = "/tmp/kepler-agent-XXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    char file[512], missing[512], bin[512], sub[512];
    snprintf(file, sizeof file, "%s/note.txt", dir);
    snprintf(missing, sizeof missing, "%s/nope.txt", dir);
    snprintf(bin, sizeof bin, "%s/blob.bin", dir);
    snprintf(sub, sizeof sub, "%s/sub", dir);
    mkdir(sub, 0755);

    FILE *f = fopen(file, "wb");
    fputs("alpha\nbeta\ngamma\ndelta\n", f);
    fclose(f);
    f = fopen(bin, "wb");
    fwrite("ab\0cd", 1, 5, f);
    fclose(f);

    char out[128];
    check(agent_arg_str("{\"path\":\"a b\",\"x\":1}", "path", out, sizeof out) == 0 &&
          !strcmp(out, "a b"), "arg: quoted string");
    check(agent_arg_str("{\"content\":\"line1\\nline2\\t\\\\\\\"\"}", "content", out, sizeof out) == 0 &&
          !strcmp(out, "line1\nline2\t\\\""), "arg: escapes decoded");
    check(agent_arg_int("{\"limit\":\"25\"}", "limit", 7) == 25, "arg: quoted integer");
    check(agent_arg_int("{\"limit\":25}", "limit", 7) == 25, "arg: bare integer");
    check(agent_arg_int("{\"other\":1}", "limit", 7) == 7, "arg: missing uses default");
    check(agent_arg_str("{\"other\":\"x\"}", "path", out, sizeof out) == -1, "arg: missing string fails");
    char *dup = agent_arg_dup("{\"path\":\"x/y\"}", "path");
    check(dup && !strcmp(dup, "x/y"), "arg: dup");
    free(dup);

    AgentToolSet all = agent_tools(0), plan = agent_tools(1);
    check(all.n == 43 && plan.n == 21, "tools: agent has 43, plan has 21");
    static const char *const ro_names[] = {
        "read_file", "list_dir", "view_image", "find_files", "search_text",
        "fetch_url", "web_search", "read_page", "memory_recall",
        "memory_extract", "session_search", "session_read",
        "schedule_list", "queue_list", "check_command", "calculate", "system_info",
        "list_processes", "list_windows", "active_window", "clipboard_read"
    };
    int ro_ok = plan.n == (int)(sizeof ro_names / sizeof ro_names[0]);
    for (int i = 0; ro_ok && i < plan.n; i++) {
        ro_ok = !strcmp(plan.v[i].name, ro_names[i]) && plan.v[i].description &&
                plan.v[i].spec;
        int in_all = 0;
        for (int j = 0; j < all.n; j++)
            if (!strcmp(all.v[j].name, plan.v[i].name) &&
                all.v[j].description == plan.v[i].description &&
                all.v[j].spec == plan.v[i].spec)
                in_all = 1;
        if (!in_all) ro_ok = 0;
    }
    check(ro_ok, "tools: plan exposes the read-only subset");
    AgentToolSet plan2 = agent_tools(1);
    check(plan2.n == plan.n && plan2.v == plan.v,
          "tools: plan set is built once and stable");
    const char *mut[] = { "write_file", "write_doc", "write_report",
                          "run_command", "screenshot", "open", "volume",
                          "player", "brightness", "notify", "kill_process",
                          "window", "clipboard_write", "type_text", "press_key",
                          "mouse", "memory_save", "memory_forget",
                          "schedule_add", "schedule_cancel",
                          "queue_add", "queue_cancel" };
    int mut_ok = 1;
    for (size_t i = 0; i < sizeof mut / sizeof mut[0]; i++)
        for (int j = 0; j < plan.n; j++)
            if (!strcmp(plan.v[j].name, mut[i])) mut_ok = 0;
    check(mut_ok, "tools: plan excludes mutating and desktop-control tools");
    check(agent_tool_needs_approval("write_file") &&
          agent_tool_needs_approval("write_doc") &&
          agent_tool_needs_approval("write_report") &&
          agent_tool_needs_approval("run_command") &&
          agent_tool_needs_approval("clipboard_read") &&
          agent_tool_needs_approval("clipboard_write") &&
          agent_tool_needs_approval("type_text") &&
          agent_tool_needs_approval("press_key") &&
          agent_tool_needs_approval("mouse") &&
          agent_tool_needs_approval("open") &&
          agent_tool_needs_approval("volume") &&
          agent_tool_needs_approval("player") &&
          agent_tool_needs_approval("brightness") &&
          agent_tool_needs_approval("notify") &&
          agent_tool_needs_approval("window") &&
          agent_tool_needs_approval("kill_process") &&
          agent_tool_needs_approval("read_page") &&
          agent_tool_needs_approval("memory_save") &&
          agent_tool_needs_approval("memory_forget") &&
          agent_tool_needs_approval("schedule_add") &&
          agent_tool_needs_approval("schedule_cancel") &&
          agent_tool_needs_approval("queue_add") &&
          agent_tool_needs_approval("queue_cancel") &&
          !agent_tool_needs_approval("queue_list") &&
          !agent_tool_needs_approval("memory_recall") &&
          !agent_tool_needs_approval("schedule_list") &&
          !agent_tool_needs_approval("check_command") &&
          !agent_tool_needs_approval("calculate") &&
          !agent_tool_needs_approval("list_windows") &&
          !agent_tool_needs_approval("list_processes") &&
          !agent_tool_needs_approval("system_info") &&
          !agent_tool_needs_approval("read_file") &&
          !agent_tool_needs_approval("list_dir") &&
          !agent_tool_needs_approval("find_files") &&
          !agent_tool_needs_approval("search_text") &&
          !agent_tool_needs_approval("fetch_url") &&
          !agent_tool_needs_approval("web_search") &&
          !agent_tool_needs_approval("active_window") &&
          !agent_tool_needs_approval("screenshot"), "tools: approval policy");

    // calculate: pure arithmetic evaluator and its tool wrapper.
    {
        char val[128], err[160];
        check(calc_eval("2 + 3 * 4", val, sizeof val, err, sizeof err) == 0 &&
              !strcmp(val, "14"), "calculate: precedence");
        check(calc_eval("(2 + 3) * 4", val, sizeof val, err, sizeof err) == 0 &&
              !strcmp(val, "20"), "calculate: parentheses");
        check(calc_eval("2^3^2", val, sizeof val, err, sizeof err) == 0 &&
              !strcmp(val, "512"), "calculate: right-associative power");
        check(calc_eval("-2^2", val, sizeof val, err, sizeof err) == 0 &&
              !strcmp(val, "-4"), "calculate: unary minus below power");
        check(calc_eval("200 * 15%", val, sizeof val, err, sizeof err) == 0 &&
              !strcmp(val, "30"), "calculate: postfix percent");
        check(calc_eval("sqrt(16) + pow(2, 10) + max(1, 3)", val, sizeof val, err, sizeof err) == 0 &&
              !strcmp(val, "1031"), "calculate: functions");
        check(calc_eval("1 / 0", val, sizeof val, err, sizeof err) == -1 &&
              strstr(err, "division by zero"), "calculate: division by zero");
        check(calc_eval("2 +", val, sizeof val, err, sizeof err) == -1 &&
              err[0], "calculate: incomplete expression");
        check(calc_eval("__import__('os')", val, sizeof val, err, sizeof err) == -1,
              "calculate: rejects code-like input");
        char *cres = NULL;
        check(agent_tool_run("calculate", "{\"expression\":\"1.5 * 4\"}", &cres) == 0 &&
              cres && !strcmp(cres, "6"), "calculate: tool result");
        free(cres); cres = NULL;
        check(agent_tool_run("calculate", "{\"expression\":\"1/0\"}", &cres) == -1 &&
              has(cres, "division by zero"), "calculate: tool error");
        free(cres); cres = NULL;
        char *cs = agent_tool_summary("calculate", "{\"expression\":\"2+2\"}");
        check(cs && !strcmp(cs, "calculate(2+2)"), "calculate: summary");
        free(cs);
        char *cr = agent_tool_resource("calculate", "{\"expression\":\"2+2\"}");
        check(cr && !strcmp(cr, "2+2"), "calculate: resource");
        free(cr);
    }

    char args[1024];
    snprintf(args, sizeof args, "{\"path\":\"%s\"}", file);
    char *res = NULL;
    check(agent_tool_run("system_info", "{}", &res) == 0 &&
          has(res, "host: ") && has(res, "os: ") && has(res, "kernel: ") &&
          has(res, "uptime: ") && has(res, "load: ") && has(res, "memory: ") &&
          has(res, "disk ") && has(res, "time: "),
          "tools: system_info reports native host facts");
    free(res); res = NULL;
    check(agent_tool_run("list_processes", "{\"limit\":1}", &res) == 0 &&
          has(res, "processes: ") && has(res, "top 1 by memory") &&
          has(res, "MiB"),
          "tools: list_processes reports top processes natively");
    free(res); res = NULL;
    check(agent_tool_run("read_file", args, &res) == 0 && has(res, "     1\talpha") &&
          has(res, "     4\tdelta"), "read_file: numbered lines");
    free(res); res = NULL;

    snprintf(args, sizeof args, "{\"path\":\"%s\",\"offset\":\"2\",\"limit\":2}", file);
    check(agent_tool_run("read_file", args, &res) == 0 && has(res, "beta") &&
          has(res, "gamma") && !has(res, "alpha") && has(res, "truncated"),
          "read_file: offset and limit");
    free(res); res = NULL;

    snprintf(args, sizeof args, "{\"path\":\"%s\"}", bin);
    check(agent_tool_run("read_file", args, &res) == -1 && has(res, "binary"),
          "read_file: rejects binary");
    free(res); res = NULL;

    snprintf(args, sizeof args, "{\"path\":\"%s\"}", missing);
    check(agent_tool_run("read_file", args, &res) == -1 && has(res, "cannot open"),
          "read_file: missing file is an error");
    free(res); res = NULL;

    snprintf(args, sizeof args, "{\"path\":\"%s\"}", dir);
    check(agent_tool_run("list_dir", args, &res) == 0 && has(res, "note.txt") &&
          has(res, "sub/") && !has(res, "../"), "list_dir: files and directories");
    free(res); res = NULL;

    char report[512], cyr[512];
    snprintf(report, sizeof report, "%s/report.txt", sub);
    f = fopen(report, "wb");
    if (f) {
        fputs("first report line\nnothing here\nSecond REPORT line\n", f);
        fclose(f);
    }
    snprintf(cyr, sizeof cyr, "%s/Отчёт.txt", sub);
    f = fopen(cyr, "wb");
    if (f) { fputs("Итоговый Отчёт\n", f); fclose(f); }
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"REPORT\"}", dir);
    check(agent_tool_run("find_files", args, &res) == 0 &&
          has(res, "find: 1 matches for \"REPORT\"") &&
          has(res, "sub/report.txt"),
          "find_files: recursive case-insensitive path match");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"отчёт\"}", dir);
    check(agent_tool_run("find_files", args, &res) == 0 &&
          has(res, "sub/Отчёт.txt"),
          "find_files: Cyrillic case folding");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"txt\",\"limit\":1}", dir);
    check(agent_tool_run("find_files", args, &res) == 0 &&
          has(res, "find: ") && has(res, "[truncated]"),
          "find_files: limit truncates matches");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"zzz\"}", dir);
    check(agent_tool_run("find_files", args, &res) == 0 &&
          has(res, "No paths matching"),
          "find_files: reports no matches");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\"}", dir);
    check(agent_tool_run("find_files", args, &res) == -1 &&
          has(res, "needs a non-empty \"query\""),
          "find_files: requires a query");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"x\"}", missing);
    check(agent_tool_run("find_files", args, &res) == -1 &&
          has(res, "cannot open directory"),
          "find_files: missing directory is an error");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"x\"}", file);
    check(agent_tool_run("find_files", args, &res) == -1 &&
          has(res, "not a directory"),
          "find_files: a file path is not a directory");
    free(res); res = NULL;

    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"report\"}", dir);
    check(agent_tool_run("search_text", args, &res) == 0 &&
          has(res, "search: 2 matches for \"report\"") &&
          has(res, "sub/report.txt:1: first report line") &&
          has(res, "sub/report.txt:3: Second REPORT line"),
          "search_text: recursive case-insensitive line matches");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"отчёт\"}", dir);
    check(agent_tool_run("search_text", args, &res) == 0 &&
          has(res, "sub/Отчёт.txt:1: Итоговый Отчёт"),
          "search_text: Cyrillic case folding in contents");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"report\",\"limit\":1}", dir);
    check(agent_tool_run("search_text", args, &res) == 0 &&
          has(res, "search: 2 matches") && has(res, "[truncated]") &&
          has(res, "first report line") && !has(res, "Second REPORT line"),
          "search_text: limit truncates matches");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"ab\"}", dir);
    check(agent_tool_run("search_text", args, &res) == 0 &&
          has(res, "No text matching") && !has(res, "blob.bin"),
          "search_text: skips binary files");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\"}", dir);
    check(agent_tool_run("search_text", args, &res) == -1 &&
          has(res, "needs a non-empty \"query\""),
          "search_text: requires a query");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"x\"}", missing);
    check(agent_tool_run("search_text", args, &res) == -1 &&
          has(res, "cannot open directory"),
          "search_text: missing directory is an error");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"x\"}", file);
    check(agent_tool_run("search_text", args, &res) == -1 &&
          has(res, "not a directory"),
          "search_text: a file path is not a directory");
    free(res); res = NULL;

    char created[512];
    snprintf(created, sizeof created, "%s/created.txt", dir);
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"content\":\"one\\ntwo\\n\"}", created);
    check(agent_tool_run("write_file", args, &res) == 0 && has(res, "wrote 8 bytes"),
          "write_file: writes content");
    free(res); res = NULL;
    f = fopen(created, "rb");
    char got[64] = "";
    if (f) { size_t n = fread(got, 1, sizeof got - 1, f); got[n] = 0; fclose(f); }
    check(!strcmp(got, "one\ntwo\n"), "write_file: bytes round-trip");

    check(agent_tool_run("run_command", "{\"command\":\"printf hi; exit 3\"}", &res) == -1 &&
          has(res, "hi") && has(res, "exit: 3"), "run_command: output and exit code");
    free(res); res = NULL;

    check(agent_tool_run("run_command", "{\"command\":\"printf ok\"}", &res) == 0 &&
          has(res, "ok") && has(res, "exit: 0"), "run_command: success");
    free(res); res = NULL;

    // A model emits `cd /path/with spaces && ...` without quotes; the shell
    // must still enter the directory instead of splitting the path.
    char spaced[512];
    snprintf(spaced, sizeof spaced, "%s/my dir", dir);
    mkdir(spaced, 0755);
    snprintf(args, sizeof args,
             "{\"command\":\"cd %s && pwd\"}", spaced);
    check(agent_tool_run("run_command", args, &res) == 0 &&
          has(res, spaced), "run_command: quotes a cd path with spaces");
    free(res); res = NULL;
    snprintf(args, sizeof args,
             "{\"command\":\"cd \\\"%s\\\" && pwd\"}", spaced);
    check(agent_tool_run("run_command", args, &res) == 0 &&
          has(res, spaced), "run_command: keeps an already quoted cd path");
    free(res); res = NULL;

    volatile sig_atomic_t flag = 1;
    agent_tools_set_interrupt(&flag);
    check(agent_tool_run("run_command", "{\"command\":\"sleep 5\"}", &res) == -1 &&
          has(res, "interrupted"), "run_command: interrupt kills the child");
    agent_tools_set_interrupt(NULL);
    free(res); res = NULL;

    // ---- check_command: read-only allowlist with a fake git in PATH -------
    {
        char *csum = agent_tool_summary("check_command",
                                        "{\"command\":\"git status --short\"}");
        check(csum && !strcmp(csum, "check_command(git status --short)"),
              "check_command: summary shows the command");
        free(csum);
        char *cres = agent_tool_resource("check_command",
                                         "{\"command\":\"  git\\tstatus --short \\n\"}");
        check(cres && !strcmp(cres, "git status --short"),
              "check_command: policy resource is the trimmed command");
        free(cres);
        check(agent_tool_run("check_command", "{}", &res) == -1 &&
              has(res, "non-empty"), "check_command: missing command rejected");
        free(res); res = NULL;
        check(agent_tool_run("check_command", "{\"command\":\"   \"}", &res) == -1 &&
              has(res, "non-empty"), "check_command: blank command rejected");
        free(res); res = NULL;
    }
    {
        char ctmp[] = "/tmp/kepler-check-XXXXXX";
        if (mkdtemp(ctmp)) {
            char cbin[512], clog[512], logbuf[1024], gp[512], lp[512], up[512],
                 dp[512], empty[512];
            snprintf(cbin, sizeof cbin, "%s/bin", ctmp);
            mkdir(cbin, 0755);
            snprintf(empty, sizeof empty, "%s/empty", ctmp);
            mkdir(empty, 0755);
            snprintf(clog, sizeof clog, "%s/log", ctmp);
            const char *oldp = getenv("PATH");
            char *savedp = oldp ? strdup(oldp) : NULL;
            setenv("PATH", cbin, 1);
            setenv("CHECK_LOG", clog, 1);
            snprintf(gp, sizeof gp, "%s/git", cbin);
            const char *gitsh =
                "#!/bin/sh\n"
                "{ printf 'locks=%s\\n' \"${GIT_OPTIONAL_LOCKS:-}\";"
                " printf 'pager=%s\\n' \"${GIT_PAGER:-}\";"
                " printf 'ext=%s\\n' \"${GIT_EXTERNAL_DIFF-unset}\";"
                " printf 'args:'; for a in \"$@\"; do printf ' [%s]' \"$a\"; done;"
                " printf '\\n'; } > \"$CHECK_LOG\"\n"
                "printf 'fake-output\\n'\n";
            FILE *cf = fopen(gp, "w");
            if (cf) { fputs(gitsh, cf); fclose(cf); chmod(gp, 0755); }
            snprintf(lp, sizeof lp, "%s/ls", cbin);
            cf = fopen(lp, "w");
            if (cf) {
                fputs("#!/bin/sh\necho 'ls failed' >&2\nexit 3\n", cf);
                fclose(cf); chmod(lp, 0755);
            }
            snprintf(up, sizeof up, "%s/uname", cbin);
            cf = fopen(up, "w");
            if (cf) {
                fputs("#!/bin/sh\ni=0; while [ $i -lt 2000 ]; do "
                      "printf '0123456789abcdef0123456789abcdef\\n'; "
                      "i=$((i+1)); done\n", cf);
                fclose(cf); chmod(up, 0755);
            }
            snprintf(dp, sizeof dp, "%s/du", cbin);
            cf = fopen(dp, "w");
            if (cf) {
                fputs("#!/bin/sh\n/bin/sleep 5\n", cf);
                fclose(cf); chmod(dp, 0755);
            }

            check(run_check_cmd("git status --short", &res) == 0 &&
                  has(res, "fake-output") && has(res, "exit: 0"),
                  "check_command: git status runs and reports exit code");
            free(res); res = NULL;
            check_read_file(clog, logbuf, sizeof logbuf);
            check(has(logbuf, "locks=0") && has(logbuf, "pager=cat") &&
                  has(logbuf, "ext=unset") &&
                  has(logbuf, "args: [status] [--short]"),
                  "check_command: git gets optional locks off, pager cat, no ext diff");

            check(run_check_cmd("git log --oneline -5", &res) == 0 &&
                  has(res, "fake-output"), "check_command: git log allowed");
            free(res); res = NULL;
            check_read_file(clog, logbuf, sizeof logbuf);
            check(has(logbuf, "args: [log] [--no-ext-diff] [--no-textconv] "
                              "[--oneline] [-5]"),
                  "check_command: git log gets safe diff flags");

            check(run_check_cmd("git diff --stat -- '*.c'", &res) == 0,
                  "check_command: git diff with a quoted pathspec allowed");
            free(res); res = NULL;
            check_read_file(clog, logbuf, sizeof logbuf);
            check(has(logbuf, "args: [diff] [--no-ext-diff] [--no-textconv] "
                              "[--stat] [--] [*.c]"),
                  "check_command: quotes group one argument");

            check(run_check_cmd("git show --stat HEAD", &res) == 0,
                  "check_command: git show allowed");
            free(res); res = NULL;
            check_read_file(clog, logbuf, sizeof logbuf);
            check(has(logbuf, "args: [show] [--no-ext-diff] [--no-textconv] "
                              "[--stat] [HEAD]"),
                  "check_command: git show gets safe diff flags");

            check(check_cmd_ok("git branch -a -v") &&
                  check_cmd_ok("git branch --list 'feat/*'") &&
                  check_cmd_ok("git branch --contains HEAD"),
                  "check_command: git branch list forms allowed");
            check(check_cmd_ok("git tag -l 'v*'") &&
                  check_cmd_ok("git tag -n2"),
                  "check_command: git tag list forms allowed");
            check(check_cmd_ok("git remote -v") &&
                  check_cmd_ok("git remote show origin"),
                  "check_command: git remote list forms allowed");
            check(check_cmd_ok("git stash list") &&
                  check_cmd_ok("git stash show -p") &&
                  check_cmd_ok("git worktree list --porcelain"),
                  "check_command: git stash/worktree read forms allowed");
            check(check_cmd_ok("git reflog show --oneline") &&
                  check_cmd_refused("git -C . status", "subcommand is not allowed"),
                  "check_command: git reflog show allowed, global -C refused");
            check(check_cmd_ok("git symbolic-ref HEAD"),
                  "check_command: git symbolic-ref read allowed");

            unlink(clog);
            check(check_cmd_refused("git branch -D old", "not allowed") &&
                  check_cmd_refused("git branch newname", "only lists"),
                  "check_command: git branch delete/create refused");
            check(check_cmd_refused("git tag -d v1", "not allowed") &&
                  check_cmd_refused("git tag v1", "only lists"),
                  "check_command: git tag delete/create refused");
            check(check_cmd_refused("git remote add origin u", "git remote allows") &&
                  check_cmd_refused("git stash drop", "git stash allows") &&
                  check_cmd_refused("git worktree add /tmp/x", "git worktree allows"),
                  "check_command: git remote/stash/worktree writes refused");
            check(check_cmd_refused("git reflog expire --all", "git reflog allows") &&
                  check_cmd_refused("git symbolic-ref HEAD refs/heads/x",
                                    "git symbolic-ref reads") &&
                  check_cmd_refused("git symbolic-ref -d x", "git symbolic-ref reads"),
                  "check_command: git reflog/symbolic-ref writes refused");
            check(check_cmd_refused("git push origin main", "subcommand is not allowed"),
                  "check_command: git push refused");
            check(check_cmd_refused("git status --output=/tmp/x", "not allowed") &&
                  check_cmd_refused("git log --output=/tmp/x", "not allowed"),
                  "check_command: git --output refused");
            check(check_cmd_refused("git grep --open-files-in-pager=less foo",
                                    "not allowed") &&
                  check_cmd_refused("git cat-file --filters HEAD:a", "not allowed") &&
                  check_cmd_refused("git diff --textconv", "not allowed") &&
                  check_cmd_refused("git diff --ext-diff", "not allowed") &&
                  check_cmd_refused("git grep -O less foo", "not allowed"),
                  "check_command: git pager/filters/textconv/ext-diff refused");
            check(access(clog, F_OK) != 0,
                  "check_command: refused git commands never ran");

            check(check_cmd_refused("rm -rf /", "not allowed"),
                  "check_command: rm refused");
            check(check_cmd_refused("/bin/ls -l", "program name, not a path"),
                  "check_command: program paths refused");
            check(check_cmd_refused("git status; rm -rf /", "shell operator") &&
                  check_cmd_refused("git log $(pwd)", "shell operator"),
                  "check_command: shell operators refused");
            check(agent_tool_run("check_command",
                                 "{\"command\":\"git log 'unterminated\"}", &res) == -1 &&
                  has(res, "unterminated quote"),
                  "check_command: unterminated quote refused");
            free(res); res = NULL;
            check(check_cmd_refused("file -C magic", "not allowed"),
                  "check_command: file -C refused");

            check(run_check_cmd("ls -l", &res) == -1 &&
                  has(res, "ls failed") && has(res, "exit: 3"),
                  "check_command: non-zero exit returns output and code");
            free(res); res = NULL;
            check(run_check_cmd("uname -a", &res) == 0 &&
                  has(res, "truncated") && strlen(res) < 34000,
                  "check_command: output is capped");
            free(res); res = NULL;
            volatile sig_atomic_t cflag = 1;
            agent_tools_set_interrupt(&cflag);
            check(run_check_cmd("du -sh .", &res) == -1 &&
                  has(res, "interrupted"), "check_command: interrupt kills the child");
            agent_tools_set_interrupt(NULL);
            free(res); res = NULL;

            setenv("PATH", empty, 1);
            check(run_check_cmd("pwd", &res) == -1 &&
                  has(res, "cannot run pwd"),
                  "check_command: missing program reports an error");
            free(res); res = NULL;
            if (savedp) setenv("PATH", savedp, 1); else unsetenv("PATH");
            free(savedp);
            unsetenv("CHECK_LOG");
            unlink(gp); unlink(lp); unlink(up); unlink(dp); unlink(clog);
            rmdir(empty); rmdir(cbin); rmdir(ctmp);
        }
    }

    check(agent_tool_run("no_such_tool", "{}", &res) == -1 && has(res, "unknown tool"),
          "dispatch: unknown tool");
    free(res); res = NULL;

    char *sum = agent_tool_summary("read_file", args);
    check(sum != NULL, "summary: allocates");
    free(sum);

    // Desktop alias and ~ expansion follow the configured XDG desktop dir.
    char home[] = "/tmp/kepler-agent-home-XXXXXX";
    if (mkdtemp(home)) {
        char cfgdir[512], desk[512], xdg[512], alias[512], tilde[512];
        snprintf(cfgdir, sizeof cfgdir, "%s/.config", home);
        mkdir(cfgdir, 0755);
        snprintf(cfgdir, sizeof cfgdir, "%s/.config/user-dirs.dirs", home);
        FILE *cf = fopen(cfgdir, "w");
        if (cf) { fputs("XDG_DESKTOP_DIR=\"$HOME/MyDesk\"\n", cf); fclose(cf); }
        snprintf(desk, sizeof desk, "%s/MyDesk", home);
        mkdir(desk, 0755);
        const char *old_home = getenv("HOME");
        char *saved_home = old_home ? strdup(old_home) : NULL;
        setenv("HOME", home, 1);
        char dout[512] = "";
        check(agent_desktop_dir(dout, sizeof dout) == 0 && !strcmp(dout, desk),
              "desktop: reads XDG user-dirs.dirs");
        snprintf(xdg, sizeof xdg, "%s", desk);
        snprintf(alias, sizeof alias, "%s/alias.txt", xdg);
        snprintf(args, sizeof args, "{\"path\":\"Desktop/alias.txt\",\"content\":\"hi\"}");
        check(agent_tool_run("write_file", args, &res) == 0 && has(res, alias),
              "write_file: Desktop alias resolves to XDG desktop");
        free(res); res = NULL;
        char ru_alias[512];
        snprintf(ru_alias, sizeof ru_alias, "%s/ru.txt", xdg);
        snprintf(args, sizeof args, "{\"path\":\"Рабочий стол/ru.txt\",\"content\":\"ok\"}");
        check(agent_tool_run("write_file", args, &res) == 0 && has(res, ru_alias),
              "write_file: Russian desktop alias resolves too");
        free(res); res = NULL;
        snprintf(tilde, sizeof tilde, "%s/tilde.txt", home);
        snprintf(args, sizeof args, "{\"path\":\"~/tilde.txt\",\"content\":\"ok\"}");
        check(agent_tool_run("write_file", args, &res) == 0 && has(res, tilde),
              "write_file: ~/ expands to HOME");
        free(res); res = NULL;
        if (saved_home) { setenv("HOME", saved_home, 1); free(saved_home); }
        else unsetenv("HOME");
        unlink(alias); unlink(ru_alias); unlink(tilde);
        unlink(cfgdir);   // ~/.config/user-dirs.dirs
        rmdir(desk);
        snprintf(cfgdir, sizeof cfgdir, "%s/.config", home);
        rmdir(cfgdir); rmdir(home);
    }

    // Shell redirection must not overwrite an existing screenshot/image.
    char img[512];
    snprintf(img, sizeof img, "%s/shot.png", dir);
    f = fopen(img, "wb");
    if (f) { fputs("PNGDATA", f); fclose(f); }
    snprintf(args, sizeof args, "{\"command\":\"echo hi > %s\"}", img);
    check(agent_tool_run("run_command", args, &res) == -1 &&
          has(res, "refusing to overwrite"), "run_command: refuses image overwrite");
    free(res); res = NULL;
    char imgdata[32] = "";
    f = fopen(img, "rb");
    if (f) { size_t n = fread(imgdata, 1, sizeof imgdata - 1, f); imgdata[n] = 0; fclose(f); }
    check(!strcmp(imgdata, "PNGDATA"), "run_command: image stayed intact");
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"content\":\"OVERWRITE\"}", img);
    check(agent_tool_run("write_file", args, &res) == -1 &&
          has(res, "refusing to overwrite existing image"),
          "write_file: refuses image overwrite");
    free(res); res = NULL;
    imgdata[0] = 0;
    f = fopen(img, "rb");
    if (f) { size_t n = fread(imgdata, 1, sizeof imgdata - 1, f); imgdata[n] = 0; fclose(f); }
    check(!strcmp(imgdata, "PNGDATA"), "write_file: image stayed intact");
    unlink(img);

    // ---- desktop tools with fake PATH backends -----------------------------
    char dtmp[] = "/tmp/kepler-desk-XXXXXX";
    if (mkdtemp(dtmp)) {
        char db[512], logf[512];
        snprintf(db, sizeof db, "%s/bin", dtmp);
        mkdir(db, 0755);
        snprintf(logf, sizeof logf, "%s/log", dtmp);
        const char *old_path = getenv("PATH");
        const char *old_disp = getenv("DISPLAY");
        const char *old_way = getenv("WAYLAND_DISPLAY");

        char pathbuf[768];
        snprintf(pathbuf, sizeof pathbuf, "%s", db);
        setenv("PATH", pathbuf, 1);
        unsetenv("WAYLAND_DISPLAY");
        setenv("DISPLAY", ":99", 1);

        check(agent_tool_run("active_window", "{}", &res) == -1 &&
              has(res, "cannot detect the active window"),
              "desktop: active_window reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("type_text", "{\"text\":\"hi\"}", &res) == -1 &&
              has(res, "no keyboard injection tool"),
              "desktop: type_text reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("clipboard_read", "{}", &res) == -1 &&
              has(res, "no clipboard reader"),
              "desktop: clipboard_read reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("open", "{\"target\":\"https://example.com\"}", &res) == -1 &&
              has(res, "no desktop opener"),
              "desktop: open reports missing opener");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{}", &res) == -1 &&
              has(res, "no volume backend"),
              "desktop: volume reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("player", "{}", &res) == -1 &&
              has(res, "no media player controller"),
              "desktop: player reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{}", &res) == -1 &&
              has(res, "no brightness backend"),
              "desktop: brightness reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("notify", "{\"body\":\"hi\"}", &res) == -1 &&
              has(res, "no notification sender"),
              "desktop: notify reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("list_windows", "{}", &res) == -1 &&
              has(res, "no window manager backend"),
              "desktop: list_windows reports missing backend");
        free(res); res = NULL;

        const char *xdo =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  getactivewindow) echo 123 ;;\n"
            "  getwindowname) if [ \"$2\" = \"456\" ]; then echo \"Fake Terminal\"; else echo \"Fake Editor\"; fi ;;\n"
            "  getwindowgeometry) printf 'X=10\\nY=20\\nWIDTH=800\\nHEIGHT=600\\n' ;;\n"
            "  search) printf '123\\n456\\n' ;;\n"
            "  windowactivate) exit 0 ;;\n"
            "  windowclose) exit 0 ;;\n"
            "  type) exit 0 ;;\n"
            "  key) exit 0 ;;\n"
            "  mousemove) exit 0 ;;\n"
            "  click) exit 0 ;;\n"
            "esac\n";
        char pth[600];
        snprintf(pth, sizeof pth, "%s/xdotool", db);
        f = fopen(pth, "w");
        if (f) { fputs(xdo, f); fclose(f); chmod(pth, 0755); }

        const char *xcl =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$*\" in\n"
            "  *\"-o\"*) echo \"fake clipboard\" ;;\n"
            "  *\"-in\"*) /bin/cat > \"$KEPLER_DESK_CLIP\" ;;\n"
            "esac\n";
        snprintf(pth, sizeof pth, "%s/xclip", db);
        f = fopen(pth, "w");
        if (f) { fputs(xcl, f); fclose(f); chmod(pth, 0755); }

        const char *imp =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "for a in \"$@\"; do last=\"$a\"; done\n"
            "echo PNGDATA > \"$last\"\n";
        snprintf(pth, sizeof pth, "%s/import", db);
        f = fopen(pth, "w");
        if (f) { fputs(imp, f); fclose(f); chmod(pth, 0755); }

        const char *xopen =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "exit 0\n";
        snprintf(pth, sizeof pth, "%s/xdg-open", db);
        f = fopen(pth, "w");
        if (f) { fputs(xopen, f); fclose(f); chmod(pth, 0755); }
        snprintf(pth, sizeof pth, "%s/import", db);   // keep for later unlink

        const char *wp =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  get-volume) echo \"Volume: 0.35 [MUTED]\" ;;\n"
            "esac\n";
        const char *pl =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  status) echo \"Playing\" ;;\n"
            "  metadata) echo \"Fake Artist - Fake Song\" ;;\n"
            "esac\n";
        const char *br =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  get) echo 120 ;;\n"
            "  max) echo 240 ;;\n"
            "esac\n";
        const char *nt =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "exit 0\n";
        char wpp[600], pap[600], plp[600], brp[600], ntp[600];
        snprintf(wpp, sizeof wpp, "%s/wpctl", db);
        f = fopen(wpp, "w");
        if (f) { fputs(wp, f); fclose(f); chmod(wpp, 0755); }
        snprintf(plp, sizeof plp, "%s/playerctl", db);
        f = fopen(plp, "w");
        if (f) { fputs(pl, f); fclose(f); chmod(plp, 0755); }
        snprintf(brp, sizeof brp, "%s/brightnessctl", db);
        f = fopen(brp, "w");
        if (f) { fputs(br, f); fclose(f); chmod(brp, 0755); }
        snprintf(ntp, sizeof ntp, "%s/notify-send", db);
        f = fopen(ntp, "w");
        if (f) { fputs(nt, f); fclose(f); chmod(ntp, 0755); }

        const char *xp =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "if [ \"$2\" = \"123\" ]; then\n"
            "  echo 'WM_CLASS(STRING) = \"fake-editor\", \"FakeEditor\"'\n"
            "else\n"
            "  echo 'WM_CLASS(STRING) = \"terminal\", \"Terminal\"'\n"
            "fi\n";
        const char *hp =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  clients) echo '[{\"address\": \"0xabc\", \"class\": \"firefox\", "
            "\"title\": \"Docs - Firefox\"},{\"address\": \"0xdef\", "
            "\"class\": \"kitty\", \"title\": \"shell\"}]' ;;\n"
            "  dispatch) exit 0 ;;\n"
            "esac\n";
        char xpp[600], hyp[600];
        snprintf(xpp, sizeof xpp, "%s/xprop", db);
        f = fopen(xpp, "w");
        if (f) { fputs(xp, f); fclose(f); chmod(xpp, 0755); }
        snprintf(hyp, sizeof hyp, "%s/hyprctl", db);
        f = fopen(hyp, "w");
        if (f) { fputs(hp, f); fclose(f); chmod(hyp, 0755); }

        setenv("KEPLER_DESK_LOG", logf, 1);
        char clipf[512];
        snprintf(clipf, sizeof clipf, "%s/clip", dtmp);
        setenv("KEPLER_DESK_CLIP", clipf, 1);

        check(agent_tool_run("active_window", "{}", &res) == 0 &&
              has(res, "Fake Editor") && has(res, "geometry: x=10 y=20 800x600") &&
              has(res, "source: x11"),
              "desktop: active_window parses xdotool output");
        free(res); res = NULL;

        check(agent_tool_run("clipboard_read", "{}", &res) == 0 &&
              has(res, "fake clipboard"), "desktop: clipboard_read via xclip");
        free(res); res = NULL;
        check(agent_tool_run("clipboard_write", "{\"text\":\"hello clip\"}", &res) == 0,
              "desktop: clipboard_write succeeds");
        free(res); res = NULL;
        f = fopen(clipf, "rb");
        char cb[64] = "";
        if (f) { size_t n = fread(cb, 1, sizeof cb - 1, f); cb[n] = 0; fclose(f); }
        check(!strcmp(cb, "hello clip"), "desktop: clipboard_write sends text");

        check(agent_tool_run("type_text", "{\"text\":\"hello world\"}", &res) == 0,
              "desktop: type_text succeeds");
        free(res); res = NULL;
        check(agent_tool_run("press_key", "{\"key\":\"ctrl+l\"}", &res) == 0,
              "desktop: press_key succeeds");
        free(res); res = NULL;
        check(agent_tool_run("mouse", "{\"action\":\"click\",\"x\":15,\"y\":25}", &res) == 0,
              "desktop: mouse click succeeds");
        free(res); res = NULL;
        check(agent_tool_run("mouse", "{\"action\":\"scroll\",\"amount\":-2}", &res) == 0,
              "desktop: mouse scroll succeeds");
        free(res); res = NULL;
        check(agent_tool_run("open", "{\"target\":\"https://example.com/a b\"}", &res) == 0 &&
              has(res, "Opened https://example.com/a b"),
              "desktop: open launches a URL");
        free(res); res = NULL;
        check(agent_tool_run("open", "{\"target\":\"Desktop/note.txt\"}", &res) == 0 &&
              has(res, "Opened ") && has(res, "note.txt"),
              "desktop: open expands Desktop paths");
        free(res); res = NULL;

        check(agent_tool_run("volume", "{}", &res) == 0 &&
              has(res, "Volume: 35% (muted)"),
              "desktop: volume get parses wpctl");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"set\",\"percent\":60}", &res) == 0 &&
              has(res, "Volume: 35% (muted)"),
              "desktop: volume set succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"up\",\"step\":7}", &res) == 0,
              "desktop: volume up succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"down\"}", &res) == 0,
              "desktop: volume down succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"mute\"}", &res) == 0 &&
              has(res, "Volume: 35% (muted)"),
              "desktop: volume mute succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"unmute\"}", &res) == 0 &&
              has(res, "Volume: 35% (muted)"),
              "desktop: volume unmute succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"toggle\"}", &res) == 0 &&
              has(res, "Volume: 35% (muted)"),
              "desktop: volume toggle succeeds");
        free(res); res = NULL;

        check(agent_tool_run("player", "{}", &res) == 0 &&
              has(res, "Media: Playing - Fake Artist - Fake Song"),
              "desktop: player status includes metadata");
        free(res); res = NULL;
        check(agent_tool_run("player", "{\"action\":\"play-pause\"}", &res) == 0 &&
              has(res, "Media: Playing"),
              "desktop: player action reports status");
        free(res); res = NULL;
        check(agent_tool_run("player", "{\"action\":\"next\"}", &res) == 0,
              "desktop: player next succeeds");
        free(res); res = NULL;

        check(agent_tool_run("brightness", "{}", &res) == 0 &&
              has(res, "Brightness: 50%"),
              "desktop: brightness get parses brightnessctl");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"set\",\"percent\":70}", &res) == 0 &&
              has(res, "Brightness: 50%"),
              "desktop: brightness set succeeds");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"up\",\"step\":10}", &res) == 0,
              "desktop: brightness up succeeds");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"down\"}", &res) == 0,
              "desktop: brightness down succeeds");
        free(res); res = NULL;

        check(agent_tool_run("notify", "{\"title\":\"Build\",\"body\":\"finished\"}", &res) == 0 &&
              has(res, "Notification sent."),
              "desktop: notify sends title and body");
        free(res); res = NULL;
        check(agent_tool_run("notify", "{\"body\":\"ping\"}", &res) == 0,
              "desktop: notify uses the default title");
        free(res); res = NULL;

        check(agent_tool_run("list_windows", "{}", &res) == 0 &&
              has(res, "- Fake Editor [FakeEditor] (123)") &&
              has(res, "- Fake Terminal [Terminal] (456)"),
              "desktop: list_windows parses xdotool windows");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"focus\",\"match\":\"terminal\"}", &res) == 0 &&
              has(res, "Focused Fake Terminal."),
              "desktop: window focus matches the app class");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"close\"}", &res) == 0 &&
              has(res, "Closed the active window."),
              "desktop: window close closes the active window");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"close\",\"match\":\"terminal\"}", &res) == 0 &&
              has(res, "Closed Fake Terminal."),
              "desktop: window close matches a title");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"focus\",\"match\":\"missing\"}", &res) == -1 &&
              has(res, "no window matching"),
              "desktop: window reports a missing match");
        free(res); res = NULL;

        // Hyprland backend (JSON clients + dispatch) under a Wayland session.
        setenv("WAYLAND_DISPLAY", "wayland-test", 1);
        check(agent_tool_run("list_windows", "{}", &res) == 0 &&
              has(res, "- Docs - Firefox [firefox] (0xabc)") &&
              has(res, "- shell [kitty] (0xdef)"),
              "desktop: list_windows parses hyprctl clients");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"focus\",\"match\":\"firefox\"}", &res) == 0 &&
              has(res, "Focused Docs - Firefox."),
              "desktop: hyprctl focuswindow by address");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"close\",\"match\":\"kitty\"}", &res) == 0 &&
              has(res, "Closed shell."),
              "desktop: hyprctl closewindow by address");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"next\"}", &res) == 0,
              "desktop: hyprctl cycles to the next window");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"prev\"}", &res) == 0,
              "desktop: hyprctl cycles to the previous window");
        free(res); res = NULL;
        unsetenv("WAYLAND_DISPLAY");

        f = fopen(logf, "rb");
        char lg[4096] = "";
        if (f) { size_t n = fread(lg, 1, sizeof lg - 1, f); lg[n] = 0; fclose(f); }
        check(has(lg, "type --delay 12 -- hello world") &&
              has(lg, "key ctrl+l") &&
              has(lg, "mousemove 15 25") &&
              has(lg, "click --repeat 1 1") &&
              has(lg, "click --repeat 2 5") &&
              has(lg, "https://example.com/a b") &&
              has(lg, "note.txt") &&
              has(lg, "set-volume --limit 1.0 @DEFAULT_AUDIO_SINK@ 60%") &&
              has(lg, "set-volume --limit 1.0 @DEFAULT_AUDIO_SINK@ 7%+") &&
              has(lg, "set-volume --limit 1.0 @DEFAULT_AUDIO_SINK@ 5%-") &&
              has(lg, "set-mute @DEFAULT_AUDIO_SINK@ 1") &&
              has(lg, "set-mute @DEFAULT_AUDIO_SINK@ 0") &&
              has(lg, "set-mute @DEFAULT_AUDIO_SINK@ toggle") &&
              has(lg, "status") &&
              has(lg, "metadata --format {{artist}} - {{title}}") &&
              has(lg, "play-pause") && has(lg, "next") &&
              has(lg, "set 70%") && has(lg, "set 10%+") && has(lg, "set 5%-") &&
              has(lg, "--app-name=Kepler -- Build finished") &&
              has(lg, "--app-name=Kepler -- Kepler ping") &&
              has(lg, "windowactivate 456") &&
              has(lg, "windowclose 123") &&
              has(lg, "windowclose 456") &&
              has(lg, "-id 123 WM_CLASS") &&
              has(lg, "dispatch focuswindow address:0xabc") &&
              has(lg, "dispatch closewindow address:0xdef") &&
              has(lg, "dispatch cyclenext") &&
              has(lg, "dispatch cyclenext prev"),
              "desktop: input, volume, media, browser, notify and window helpers pass arguments");

        check(agent_tool_run("open", "{}", &res) == -1 &&
              has(res, "needs a non-empty"), "desktop: open validates target");
        free(res); res = NULL;
        check(agent_tool_run("open", "{\"target\":\"--bogus\"}", &res) == -1 &&
              has(res, "must not start with"), "desktop: open rejects options");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"set\"}", &res) == -1 &&
              has(res, "percent 0..100"), "desktop: volume validates percent");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"set\",\"percent\":150}", &res) == -1 &&
              has(res, "percent 0..100"), "desktop: volume rejects out of range");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"jump\"}", &res) == -1 &&
              has(res, "unsupported volume action"),
              "desktop: volume validates action");
        free(res); res = NULL;
        check(agent_tool_run("player", "{\"action\":\"jump\"}", &res) == -1 &&
              has(res, "unsupported media action"),
              "desktop: player validates action");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"set\"}", &res) == -1 &&
              has(res, "percent 0..100"), "desktop: brightness validates percent");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"set\",\"percent\":150}", &res) == -1 &&
              has(res, "percent 0..100"), "desktop: brightness rejects out of range");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"jump\"}", &res) == -1 &&
              has(res, "unsupported brightness action"),
              "desktop: brightness validates action");
        free(res); res = NULL;
        check(agent_tool_run("notify", "{}", &res) == -1 &&
              has(res, "needs a non-empty"), "desktop: notify validates body");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"focus\"}", &res) == -1 &&
              has(res, "needs a non-empty \"match\""),
              "desktop: window focus requires match");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"jump\"}", &res) == -1 &&
              has(res, "unsupported window action"),
              "desktop: window validates action");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"next\"}", &res) == -1 &&
              has(res, "not supported on X11"),
              "desktop: window next honestly unsupported on X11");
        free(res); res = NULL;
        check(agent_tool_run("kill_process", "{\"pid\":1}", &res) == -1 &&
              has(res, "pid greater than 1"),
              "processes: kill_process refuses PID 1");
        free(res); res = NULL;
        check(agent_tool_run("kill_process", "{}", &res) == -1 &&
              has(res, "pid greater than 1"),
              "processes: kill_process requires a pid");
        free(res); res = NULL;
        check(agent_tool_run("kill_process", "{\"pid\":2147483647,\"signal\":\"bogus\"}", &res) == -1 &&
              has(res, "unsupported signal"),
              "processes: kill_process validates the signal");
        free(res); res = NULL;
        check(agent_tool_run("kill_process", "{\"pid\":2147483647}", &res) == -1 &&
              has(res, "no such process"),
              "processes: kill_process reports a missing pid");
        free(res); res = NULL;
        snprintf(args, sizeof args, "{\"pid\":%d,\"signal\":\"term\"}", (int)getpid());
        check(agent_tool_run("kill_process", args, &res) == -1 &&
              has(res, "refusing to kill"),
              "processes: kill_process refuses the assistant itself");
        free(res); res = NULL;

        // PulseAudio/pactl fallback when wpctl is not installed.
        unlink(wpp);
        const char *pa =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  get-sink-volume) echo \"Volume: front-left: 27525 /  42% / -1.00 dB, "
            "front-right: 27525 /  42% / -1.00 dB\" ;;\n"
            "  get-sink-mute) echo \"Mute: yes\" ;;\n"
            "esac\n";
        snprintf(pap, sizeof pap, "%s/pactl", db);
        f = fopen(pap, "w");
        if (f) { fputs(pa, f); fclose(f); chmod(pap, 0755); }
        check(agent_tool_run("volume", "{}", &res) == 0 &&
              has(res, "Volume: 42% (muted)"),
              "desktop: volume falls back to pactl");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"set\",\"percent\":50}", &res) == 0 &&
              has(res, "Volume: 42% (muted)"),
              "desktop: pactl volume set succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"up\",\"step\":3}", &res) == 0 &&
              has(res, "Volume: 42% (muted)"),
              "desktop: pactl volume up succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"mute\"}", &res) == 0,
              "desktop: pactl volume mute succeeds");
        free(res); res = NULL;
        f = fopen(logf, "rb");
        lg[0] = 0;
        if (f) { size_t n = fread(lg, 1, sizeof lg - 1, f); lg[n] = 0; fclose(f); }
        check(has(lg, "set-sink-volume @DEFAULT_SINK@ 50%") &&
              has(lg, "set-sink-volume @DEFAULT_SINK@ +3%") &&
              has(lg, "set-sink-mute @DEFAULT_SINK@ 1"),
              "desktop: pactl helpers pass expected arguments");
        check(agent_tool_run("clipboard_write", "{}", &res) == -1 &&
              has(res, "needs a \"text\""), "desktop: clipboard_write validates text");
        free(res); res = NULL;
        check(agent_tool_run("type_text", "{\"text\":\"\"}", &res) == -1,
              "desktop: type_text rejects empty text");
        free(res); res = NULL;
        check(agent_tool_run("press_key", "{\"key\":\"ctrl+bogus+a\"}", &res) == -1 &&
              has(res, "unsupported modifier"),
              "desktop: press_key validates modifiers");
        free(res); res = NULL;
        check(agent_tool_run("mouse", "{\"action\":\"jump\",\"x\":1,\"y\":2}", &res) == -1 &&
              has(res, "unsupported mouse action"),
              "desktop: mouse validates action");
        free(res); res = NULL;

        char shotpath[512];
        snprintf(shotpath, sizeof shotpath, "%s/active.png", dtmp);
        snprintf(args, sizeof args,
                 "{\"target\":\"active\",\"path\":\"%s\"}", shotpath);
        check(agent_tool_run("screenshot", args, &res) == 0 &&
              has(res, "Screenshot saved") && !has(res, "full desktop"),
              "desktop: screenshot target=active captures focused window");
        free(res); res = NULL;
        struct stat sst;
        check(stat(shotpath, &sst) == 0 && sst.st_size > 0,
              "desktop: active screenshot file exists");
        unlink(shotpath);

        // Without a focused-window backend, target=active falls back to a
        // full-screen capture only and says so.
        unlink(pth);  // import no longer available
        const char *ff =
            "#!/bin/sh\n"
            "for a in \"$@\"; do last=\"$a\"; done\n"
            "echo FALLBACK > \"$last\"\n";
        snprintf(pth, sizeof pth, "%s/ffmpeg", db);
        f = fopen(pth, "w");
        if (f) { fputs(ff, f); fclose(f); chmod(pth, 0755); }
        check(agent_tool_run("screenshot", args, &res) == 0 &&
              has(res, "full desktop") && has(res, "Screenshot saved"),
              "desktop: screenshot active falls back honestly");
        free(res); res = NULL;
        unlink(shotpath);

        check(agent_tool_run("screenshot", "{\"target\":\"weird\"}", &res) == -1 &&
              has(res, "target must be"), "desktop: screenshot validates target");
        free(res); res = NULL;

        if (old_path) setenv("PATH", old_path, 1); else unsetenv("PATH");
        if (old_disp) setenv("DISPLAY", old_disp, 1); else unsetenv("DISPLAY");
        if (old_way) setenv("WAYLAND_DISPLAY", old_way, 1); else unsetenv("WAYLAND_DISPLAY");
        unlink(logf); unlink(clipf);
        snprintf(pth, sizeof pth, "%s/xdotool", db); unlink(pth);
        snprintf(pth, sizeof pth, "%s/xclip", db); unlink(pth);
        snprintf(pth, sizeof pth, "%s/import", db); unlink(pth);
        snprintf(pth, sizeof pth, "%s/ffmpeg", db); unlink(pth);
        snprintf(pth, sizeof pth, "%s/xdg-open", db); unlink(pth);
        unlink(wpp);
        unlink(pap);
        unlink(plp);
        unlink(brp);
        unlink(ntp);
        unlink(xpp);
        unlink(hyp);
        rmdir(db); rmdir(dtmp);
    }

    // ---- web tools with a fake curl helper -------------------------------
    char wtmp[] = "/tmp/kepler-web-test-XXXXXX";
    if (mkdtemp(wtmp)) {
        char wbin[512], wempty[512], wlog[512], wcurl[512], wcachedir[512];
        snprintf(wbin, sizeof wbin, "%s/bin", wtmp);
        snprintf(wempty, sizeof wempty, "%s/empty", wtmp);
        snprintf(wcachedir, sizeof wcachedir, "%s/cache", wtmp);
        mkdir(wbin, 0755);
        mkdir(wempty, 0755);
        snprintf(wlog, sizeof wlog, "%s/log", wtmp);
        snprintf(wcurl, sizeof wcurl, "%s/curl", wbin);
        const char *old_wpath = getenv("PATH");
        char *saved_wpath = old_wpath ? strdup(old_wpath) : NULL;
        const char *old_wlog = getenv("KEPLER_WEB_LOG");
        char *saved_wlog = old_wlog ? strdup(old_wlog) : NULL;
        const char *old_wsearch = getenv("KEPLER_WEB_SEARCH_URL");
        char *saved_wsearch = old_wsearch ? strdup(old_wsearch) : NULL;
        const char *old_wxdg = getenv("XDG_CACHE_HOME");
        char *saved_wxdg = old_wxdg ? strdup(old_wxdg) : NULL;
        const char *old_wdisable = getenv("KEPLER_WEB_CACHE");
        char *saved_wdisable = old_wdisable ? strdup(old_wdisable) : NULL;
        setenv("KEPLER_WEB_LOG", wlog, 1);
        setenv("XDG_CACHE_HOME", wcachedir, 1);
        unsetenv("KEPLER_WEB_CACHE");
        setenv("PATH", wbin, 1);

        setenv("PATH", wempty, 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"nothing\",\"offline\":true}", &res) == 0 &&
              res && !strcmp(res, "search: 0 cached results for \"nothing\""),
              "web: offline search without cache returns zero");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\",\"offline\":true}", &res) == -1 &&
              has(res, "no cached copy"),
              "web: offline fetch without cache reports a miss");
        free(res); res = NULL;
        setenv("PATH", wbin, 1);

        const char *fake_curl =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_WEB_LOG\"\n"
            "out=\"\"; url=\"\"\n"
            "while [ $# -gt 0 ]; do\n"
            "  case \"$1\" in\n"
            "    --output) out=\"$2\"; shift 2 ;;\n"
            "    --url) url=\"$2\"; shift 2 ;;\n"
            "    *) shift ;;\n"
            "  esac\n"
            "done\n"
            "case \"$url\" in\n"
            "  */none?*)\n"
            "    printf '%s' '<html><body>No results here.</body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html\\t\\n'\n"
            "    ;;\n"
            "  */badjson?*)\n"
            "    printf '%s' '{\"results\": [' > \"$out\"\n"
            "    printf '200\\tapplication/json\\t\\n'\n"
            "    ;;\n"
            "  */json?*)\n"
            "    printf '%s' '{\"results\":[{\"title\":\"Json \\\"Title\\\"\",\"url\":\"https://example.net/doc\",\"content\":\"Line1\\nLine2 & more\"},{\"title\":\"Local\",\"url\":\"http://127.0.0.1/secret\",\"content\":\"bad\"},{\"title\":\"Second\",\"url\":\"https://example.net/two\",\"snippet\":\"S2\"}]}' > \"$out\"\n"
            "    printf '200\\tapplication/json; charset=utf-8\\t\\n'\n"
            "    ;;\n"
            "  */search?*)\n"
            "    printf '%s' '<html><body><table>"
            "<tr><td><a rel=\"nofollow\" href=\"https://example.com/a\" class=\"result-link\"><b>Alpha</b> &amp; Beta</a></td></tr>"
            "<tr><td class=\"result-snippet\">First <em>result</em> here.</td></tr>"
            "<tr><td><a rel=\"nofollow\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fb%3Fx%3D1%26y%3D2&amp;rut=abc\" class=\"result-link\">Second Result</a></td></tr>"
            "<tr><td class=\"result-snippet\">Second snippet.</td></tr>"
            "<tr><td><a rel=\"nofollow\" href=\"https://example.com/third\" class=\"result-link\">Third Result</a></td></tr>"
            "<tr><td class=\"result-snippet\">Third snippet.</td></tr>"
            "</table></body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html; charset=utf-8\\t\\n'\n"
            "    ;;\n"
            "  */cyr)\n"
            "    printf '%s' '<html><head><title>Привет</title></head><body>Мир и тест.</body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html; charset=utf-8\\t\\n'\n"
            "    ;;\n"
            "  */page)\n"
            "    printf '%s' '<!doctype html><html><head><title>Fake &amp; Title</title>"
            "<style>body { color: red; }</style><script>alert(\"x\")</script></head>"
            "<body><h1>Hello &laquo;world&raquo;</h1><p>One&nbsp;two &mdash; three.</p>"
            "<ul><li>first</li><li>second</li></ul></body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html; charset=utf-8\\t\\n'\n"
            "    ;;\n"
            "  */plain)\n"
            "    printf 'plain text line\\nsecond <line> &amp;\\n' > \"$out\"\n"
            "    printf '200\\ttext/plain; charset=utf-8\\t\\n'\n"
            "    ;;\n"
            "  */redir)\n"
            "    printf 'redirect body' > \"$out\"\n"
            "    printf '302\\ttext/html\\thttp://93.184.216.35/final\\n'\n"
            "    ;;\n"
            "  */final)\n"
            "    printf '<html><head><title>Final Page</title></head>"
            "<body>Arrived after redirect.</body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html\\t\\n'\n"
            "    ;;\n"
            "  */local-redir)\n"
            "    printf '302\\ttext/html\\thttp://127.0.0.1/secret\\n'\n"
            "    ;;\n"
            "  */notfound)\n"
            "    printf '<html><title>Nope</title></html>' > \"$out\"\n"
            "    printf '404\\ttext/html\\t\\n'\n"
            "    ;;\n"
            "  */pdf)\n"
            "    printf '%s' '%PDF-1.4 fake' > \"$out\"\n"
            "    printf '200\\tapplication/pdf\\t\\n'\n"
            "    ;;\n"
            "  */binary)\n"
            "    { printf 'abc'; printf '\\0'; printf 'def'; } > \"$out\"\n"
            "    printf '200\\ttext/plain\\t\\n'\n"
            "    ;;\n"
            "  */long)\n"
            "    printf '%s' '<html><head><title>Long</title></head><body>' > \"$out\"\n"
            "    i=0\n"
            "    while [ \"$i\" -lt 80 ]; do\n"
            "      printf '%s' 'abcdefghij' >> \"$out\"\n"
            "      i=$((i+1))\n"
            "    done\n"
            "    printf '%s' '</body></html>' >> \"$out\"\n"
            "    printf '200\\ttext/html\\t\\n'\n"
            "    ;;\n"
            "  */fail)\n"
            "    echo 'curl: (7) Failed to connect' >&2\n"
            "    exit 7\n"
            "    ;;\n"
            "  *)\n"
            "    printf '<html><body>default</body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html\\t\\n'\n"
            "    ;;\n"
            "esac\n";
        f = fopen(wcurl, "w");
        if (f) { fputs(fake_curl, f); fclose(f); chmod(wcurl, 0755); }

        char *sum = agent_tool_summary("fetch_url",
                                       "{\"url\":\"http://93.184.216.34/page\"}");
        check(sum && !strcmp(sum, "fetch_url(http://93.184.216.34/page)"),
              "web: fetch_url summary carries the URL");
        free(sum);
        char *rsc = agent_tool_resource("fetch_url",
                                        "{\"url\":\"http://93.184.216.34/page\"}");
        check(rsc && !strcmp(rsc, "http://93.184.216.34/page"),
              "web: fetch_url policy resource is the URL");
        free(rsc);
        rsc = agent_tool_resource("fetch_url",
                                  "{\"url\":\" HTTP://93.184.216.34:80/page#frag\"}");
        check(rsc && !strcmp(rsc, "http://93.184.216.34/page"),
              "web: fetch_url policy resource is canonicalized");
        free(rsc);

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\"}", &res) == 0 &&
              has(res, "title: Fake & Title") &&
              has(res, "url: http://93.184.216.34/page") &&
              has(res, "content-type: text/html") &&
              has(res, "Hello \xC2\xABworld\xC2\xBB") &&
              has(res, "One two \xE2\x80\x94 three.") &&
              has(res, "first\nsecond") &&
              !has(res, "alert") && !has(res, "color: red"),
              "web: fetch_url extracts readable HTML text");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/plain\"}", &res) == 0 &&
              has(res, "content-type: text/plain") &&
              has(res, "plain text line\nsecond <line> &amp;"),
              "web: fetch_url returns plain text verbatim");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/cyr\"}", &res) == 0 &&
              has(res, "title: Привет") && has(res, "Мир и тест."),
              "web: fetch_url handles and caches Cyrillic HTML");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/long\",\"max_chars\":25}",
                             &res) == 0 && has(res, "[truncated]") &&
              has(res, "title: Long"),
              "web: fetch_url truncates extracted text");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/redir\"}", &res) == 0 &&
              has(res, "title: Final Page") &&
              has(res, "Arrived after redirect.") &&
              has(res, "url: http://93.184.216.35/final"),
              "web: fetch_url follows a validated redirect");
        free(res); res = NULL;
        f = fopen(wlog, "rb");
        char wlg[32768] = "";
        if (f) { size_t n = fread(wlg, 1, sizeof wlg - 1, f); wlg[n] = 0; fclose(f); }
        check(has(wlg, "--url http://93.184.216.35/final") &&
              has(wlg, "--proto =http,https") &&
              has(wlg, "--max-redirs 0"),
              "web: curl gets strict protocol and no-follow arguments");

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/local-redir\"}", &res) == -1 &&
              has(res, "blocked private/local address 127.0.0.1"),
              "web: fetch_url blocks a redirect to a private address");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/notfound\"}", &res) == -1 &&
              has(res, "HTTP 404"), "web: fetch_url reports HTTP errors");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/pdf\"}", &res) == -1 &&
              has(res, "unsupported content type") && has(res, "application/pdf"),
              "web: fetch_url rejects non-text content types");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/binary\"}", &res) == -1 &&
              has(res, "binary"), "web: fetch_url rejects binary bodies");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/fail\"}", &res) == -1 &&
              has(res, "Failed to connect"), "web: fetch_url surfaces curl errors");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url", "{}", &res) == -1 &&
              has(res, "needs a non-empty \"url\""),
              "web: fetch_url requires a URL");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"file:///etc/passwd\"}", &res) == -1 &&
              has(res, "only supports http:// and https://"),
              "web: fetch_url rejects file URLs");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://localhost/\"}", &res) == -1 &&
              has(res, "blocked host") && has(res, "localhost"),
              "web: fetch_url blocks localhost names");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://127.0.0.1/\"}", &res) == -1 &&
              has(res, "blocked private/local address"),
              "web: fetch_url blocks loopback addresses");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://10.0.0.1/\"}", &res) == -1 &&
              has(res, "blocked private/local address"),
              "web: fetch_url blocks private IPv4 ranges");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://192.168.1.1/\"}", &res) == -1 &&
              has(res, "blocked private/local address"),
              "web: fetch_url blocks LAN addresses");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://169.254.169.254/latest\"}", &res) == -1 &&
              has(res, "blocked private/local address"),
              "web: fetch_url blocks link-local metadata addresses");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://[::1]/\"}", &res) == -1 &&
              has(res, "blocked private/local address"),
              "web: fetch_url blocks IPv6 loopback");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://user:pass@93.184.216.34/\"}", &res) == -1 &&
              has(res, "credentials"), "web: fetch_url rejects URL credentials");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34:99999/\"}", &res) == -1 &&
              has(res, "invalid port"), "web: fetch_url validates the port");
        free(res); res = NULL;

        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/search?q={query}", 1);
        char *s_sum = agent_tool_summary("web_search",
                                         "{\"query\":\"  kepler   llm  \"}");
        check(s_sum && !strcmp(s_sum, "web_search(\"kepler llm\")"),
              "web: web_search summary canonicalizes the query");
        free(s_sum);
        char *s_rsc = agent_tool_resource("web_search",
                                          "{\"query\":\"  kepler   llm  \"}");
        check(s_rsc && !strcmp(s_rsc, "kepler llm"),
              "web: web_search policy resource is the query");
        free(s_rsc);

        check(agent_tool_run("web_search",
                             "{\"query\":\"kepler llm\",\"limit\":2}", &res) == 0 &&
              has(res, "search: 2 results for \"kepler llm\"") &&
              has(res, "[1] Alpha & Beta") &&
              has(res, "https://example.com/a") &&
              has(res, "First result here.") &&
              has(res, "[2] Second Result") &&
              has(res, "https://example.org/b?x=1&y=2") &&
              has(res, "Second snippet.") &&
              !has(res, "Third Result"),
              "web: web_search parses DuckDuckGo HTML results");
        free(res); res = NULL;
        f = fopen(wlog, "rb");
        wlg[0] = 0;
        if (f) { size_t n = fread(wlg, 1, sizeof wlg - 1, f); wlg[n] = 0; fclose(f); }
        check(has(wlg, "--url http://93.184.216.34/search?q=kepler%20llm"),
              "web: web_search percent-encodes the query in --url");

        check(agent_tool_run("web_search",
                             "{\"query\":\"  a+b&c=d/привет  \",\"limit\":1}", &res) == 0 &&
              has(res, "search: 1 result for \"a+b&c=d/привет\"") &&
              has(res, "[1] Alpha & Beta") && !has(res, "[2]"),
              "web: web_search canonicalizes and limits results");
        free(res); res = NULL;
        f = fopen(wlog, "rb");
        wlg[0] = 0;
        if (f) { size_t n = fread(wlg, 1, sizeof wlg - 1, f); wlg[n] = 0; fclose(f); }
        check(has(wlg, "search?q=a%2Bb%26c%3Dd%2F%D0%BF%D1%80%D0%B8%D0%B2%D0%B5%D1%82"),
              "web: web_search encodes reserved bytes and UTF-8");

        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/json?q={query}", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"json test\",\"limit\":5}", &res) == 0 &&
              has(res, "search: 2 results for \"json test\"") &&
              has(res, "[1] Json \"Title\"") &&
              has(res, "https://example.net/doc") &&
              has(res, "Line1 Line2 & more") &&
              has(res, "[2] Second") &&
              has(res, "S2") &&
              !has(res, "127.0.0.1") &&
              !has(res, "Local"),
              "web: web_search parses JSON results and filters local URLs");
        free(res); res = NULL;

        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/none?q={query}", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"nothing\",\"limit\":3}", &res) == 0 &&
              res && !strcmp(res, "search: 0 results for \"nothing\""),
              "web: web_search reports zero results");
        free(res); res = NULL;

        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/badjson?q={query}", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"bad\",\"limit\":3}", &res) == -1 &&
              has(res, "malformed JSON"),
              "web: web_search rejects malformed JSON");
        free(res); res = NULL;

        check(agent_tool_run("web_search", "{}", &res) == -1 &&
              has(res, "needs a non-empty \"query\""),
              "web: web_search requires a query");
        free(res); res = NULL;
        char longq[600];
        memset(longq, 'a', sizeof longq - 1);
        longq[sizeof longq - 1] = 0;
        snprintf(args, sizeof args, "{\"query\":\"%s\"}", longq);
        check(agent_tool_run("web_search", args, &res) == -1 &&
              has(res, "longer than 512"),
              "web: web_search rejects overly long queries");
        free(res); res = NULL;

        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/search", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"bare\",\"limit\":1}", &res) == 0 &&
              has(res, "search: 1 result for \"bare\""),
              "web: web_search appends q= when the template lacks {query}");
        free(res); res = NULL;

        setenv("KEPLER_WEB_SEARCH_URL", "http://127.0.0.1/search?q={query}", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"local\",\"limit\":3}", &res) == -1 &&
              has(res, "web_search blocked private/local address 127.0.0.1") &&
              !has(res, "fetch_url"),
              "web: web_search applies SSRF guards and labels errors");
        free(res); res = NULL;

        setenv("PATH", wempty, 1);
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\"}", &res) == -1 &&
              has(res, "requires curl"),
              "web: fetch_url reports a missing curl helper");
        free(res); res = NULL;
        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/search?q={query}", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"offline\",\"limit\":1}", &res) == -1 &&
              has(res, "web_search requires curl"),
              "web: web_search reports a missing curl helper");
        free(res); res = NULL;

        // PATH is empty (no curl) from here on: every success must come from
        // the local disk cache in $XDG_CACHE_HOME/kepler/web.
        check(agent_tool_run("fetch_url",
                             "{\"url\":\" HTTP://93.184.216.34:80/page#frag\",\"offline\":true}",
                             &res) == 0 &&
              has(res, "cache: hit (fetched ") &&
              has(res, "title: Fake & Title") &&
              has(res, "url: http://93.184.216.34/page") &&
              has(res, "content-type: text/html") &&
              has(res, "Hello \xC2\xABworld\xC2\xBB") &&
              !has(res, "[truncated]"),
              "web: offline fetch_url reads a cached canonical page");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\",\"max_chars\":8,\"offline\":true}",
                             &res) == 0 &&
              has(res, "cache: hit (fetched ") && has(res, "[truncated]") &&
              !has(res, "second"),
              "web: offline fetch_url honors max_chars");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/cyr\",\"offline\":true}",
                             &res) == 0 &&
              has(res, "title: Привет") && has(res, "Мир и тест."),
              "web: offline fetch_url returns a cached Cyrillic page");
        free(res); res = NULL;

        check(agent_tool_run("web_search",
                             "{\"query\":\"FAKE hello\",\"offline\":true}", &res) == 0 &&
              has(res, "search: 1 cached result for \"FAKE hello\"") &&
              has(res, "[1] Fake & Title") &&
              has(res, "    http://93.184.216.34/page") &&
              has(res, "Hello"),
              "web: offline web_search matches cached pages case-insensitively");
        free(res); res = NULL;

        check(agent_tool_run("web_search",
                             "{\"query\":\"привет\",\"offline\":true}", &res) == 0 &&
              has(res, "search: 1 cached result") &&
              has(res, "[1] Привет"),
              "web: offline web_search folds Cyrillic case");
        free(res); res = NULL;

        check(agent_tool_run("web_search",
                             "{\"query\":\"93.184.216.34\",\"limit\":2,\"offline\":true}",
                             &res) == 0 &&
              has(res, "search: 2 cached results for \"93.184.216.34\"") &&
              has(res, "[1] ") && has(res, "[2] ") && !has(res, "[3]"),
              "web: offline web_search sorts and limits cached hits");
        free(res); res = NULL;

        check(agent_tool_run("web_search",
                             "{\"query\":\"absentword\",\"offline\":true}", &res) == 0 &&
              res && !strcmp(res, "search: 0 cached results for \"absentword\""),
              "web: offline web_search reports zero cache hits");
        free(res); res = NULL;

        check(agent_tool_run("web_search",
                             "{\"query\":\"a b c d e f g h i j k l m n o p q\",\"offline\":true}",
                             &res) == -1 && has(res, "too many terms"),
              "web: offline web_search caps query terms");
        free(res); res = NULL;

        {
            char cdir[600], junk[640];
            snprintf(cdir, sizeof cdir, "%s/kepler/web", wcachedir);
            snprintf(junk, sizeof junk, "%s/junk.page", cdir);
            f = fopen(junk, "wb");
            if (f) { fputs("not a cache file\n", f); fclose(f); }
            check(agent_tool_run("web_search",
                                 "{\"query\":\"junk\",\"offline\":true}", &res) == 0 &&
                  res && !strcmp(res, "search: 0 cached results for \"junk\""),
                  "web: offline search ignores invalid cache files");
            free(res); res = NULL;
        }

        setenv("KEPLER_WEB_CACHE", "0", 1);
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\",\"offline\":true}",
                             &res) == -1 && has(res, "offline cache is disabled"),
              "web: offline fetch_url reports a disabled cache");
        free(res); res = NULL;
        check(agent_tool_run("web_search",
                             "{\"query\":\"fake\",\"offline\":true}", &res) == -1 &&
              has(res, "offline cache is disabled"),
              "web: offline web_search reports a disabled cache");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\"}", &res) == -1 &&
              has(res, "requires curl"),
              "web: disabled cache is not used by online fetch");
        free(res); res = NULL;
        unsetenv("KEPLER_WEB_CACHE");

        if (saved_wpath) setenv("PATH", saved_wpath, 1); else unsetenv("PATH");
        if (saved_wlog) setenv("KEPLER_WEB_LOG", saved_wlog, 1);
        else unsetenv("KEPLER_WEB_LOG");
        if (saved_wsearch) setenv("KEPLER_WEB_SEARCH_URL", saved_wsearch, 1);
        else unsetenv("KEPLER_WEB_SEARCH_URL");
        if (saved_wxdg) setenv("XDG_CACHE_HOME", saved_wxdg, 1);
        else unsetenv("XDG_CACHE_HOME");
        if (saved_wdisable) setenv("KEPLER_WEB_CACHE", saved_wdisable, 1);
        else unsetenv("KEPLER_WEB_CACHE");
        free(saved_wpath);
        free(saved_wlog);
        free(saved_wsearch);
        free(saved_wxdg);
        free(saved_wdisable);
        unlink(wlog); unlink(wcurl);
        remove_tree(wcachedir);
        rmdir(wbin); rmdir(wempty); rmdir(wtmp);
    }


    // ---- read_page via a fake loopback CDP server -------------------------
    {
        int lfd = socket(AF_INET, SOCK_STREAM, 0);
        check(lfd >= 0, "read_page: creates fake CDP listener");
        if (lfd >= 0) {
            int one = 1;
            setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof addr);
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port = 0;
            int bound = bind(lfd, (struct sockaddr *)&addr, sizeof addr) == 0 &&
                        listen(lfd, 16) == 0;
            socklen_t alen = sizeof addr;
            if (bound && getsockname(lfd, (struct sockaddr *)&addr, &alen) != 0)
                bound = 0;
            pid_t srv = -1;
            int port = bound ? ntohs(addr.sin_port) : 0;
            if (bound) {
                srv = fork();
                if (srv == 0) {
                    fake_cdp_serve(lfd, port);
                    _exit(0);
                }
                if (srv < 0) bound = 0;
            }
            check(bound && srv > 0, "read_page: fake CDP server starts");
            if (bound && srv > 0) {
                char url[128];
                snprintf(url, sizeof url, "http://127.0.0.1:%d", port);
                const char *old_cdp = getenv("KEPLER_CDP_URL");
                char *saved_cdp = old_cdp ? strdup(old_cdp) : NULL;
                setenv("KEPLER_CDP_URL", url, 1);
                char *rp = agent_tool_resource("read_page", "{\"tab\":2}");
                check(rp && !strcmp(rp, "tab:2"),
                      "read_page: policy resource is tab index");
                free(rp);
                char *sum = agent_tool_summary("read_page", "{\"tab\":3}");
                check(sum && !strcmp(sum, "read_page(tab 3)"),
                      "read_page: summary names the tab");
                free(sum);
                check(agent_tool_run("read_page", "{}", &res) == 0 &&
                      has(res, "tabs: 4\n") &&
                      has(res, "[1] * First Tab - https://example.com/one\n") &&
                      has(res, "[2] Вторая - https://example.org/two\n") &&
                      has(res, "tab: 1/4\n") &&
                      has(res, "title: First Tab\n") &&
                      has(res, "url: https://example.com/one\n") &&
                      has(res, "text:\nHello from tab one\nLine two\n"
                               "links: 3 (showing 3)\n") &&
                      has(res, "[1] Docs - https://example.com/docs\n") &&
                      has(res, "[2] (no text) - https://example.com/empty\n") &&
                      !has(res, "service_worker") && !has(res, "sw1"),
                      "read_page: default tab returns tabs, text and links");
                free(res); res = NULL;
                check(agent_tool_run("read_page", "{\"tab\":2}", &res) == 0 &&
                      has(res, "tab: 2/4\n") &&
                      has(res, "[2] * Вторая - https://example.org/two\n") &&
                      has(res, "title: Вторая\n") &&
                      has(res, "url: https://example.org/two\n") &&
                      has(res, "text:\nПривет\nмир\nlinks: 0\n"),
                      "read_page: selects a tab and preserves Cyrillic text");
                free(res); res = NULL;
                check(agent_tool_run("read_page", "{\"max_chars\":5}", &res) == 0 &&
                      has(res, "text:\nHello\n[truncated]\n") &&
                      !has(res, "from tab one"),
                      "read_page: max_chars truncates text");
                free(res); res = NULL;
                check(agent_tool_run("read_page", "{\"max_links\":1}", &res) == 0 &&
                      has(res, "links: 3 (showing 1)\n") &&
                      has(res, "[1] Docs - https://example.com/docs\n") &&
                      !has(res, "[2] (no text)"),
                      "read_page: max_links caps link list");
                free(res); res = NULL;
                check(agent_tool_run("read_page", "{\"max_links\":0}", &res) == 0 &&
                      has(res, "links: 3 (not shown)\n") &&
                      !has(res, "[1] Docs"),
                      "read_page: zero max_links hides links");
                free(res); res = NULL;
                check(agent_tool_run("read_page", "{\"tab\":3}", &res) == -1 &&
                      has(res, "browser error: Cannot evaluate"),
                      "read_page: reports CDP errors");
                free(res); res = NULL;
                check(agent_tool_run("read_page", "{\"tab\":4}", &res) == -1 &&
                      has(res, "refusing non-loopback CDP websocket"),
                      "read_page: refuses non-loopback tab websocket");
                free(res); res = NULL;
                check(agent_tool_run("read_page", "{\"tab\":99}", &res) == -1 &&
                      has(res, "out of range (1..4)"),
                      "read_page: rejects out-of-range tab");
                free(res); res = NULL;
                setenv("KEPLER_CDP_URL", "http://93.184.216.34:9222", 1);
                check(agent_tool_run("read_page", "{}", &res) == -1 &&
                      has(res, "invalid KEPLER_CDP_URL"),
                      "read_page: rejects non-loopback CDP endpoint config");
                free(res); res = NULL;
                int pfd = socket(AF_INET, SOCK_STREAM, 0);
                if (pfd >= 0) {
                    struct sockaddr_in pa;
                    memset(&pa, 0, sizeof pa);
                    pa.sin_family = AF_INET;
                    pa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                    pa.sin_port = 0;
                    socklen_t plen = sizeof pa;
                    int deadport = 0;
                    if (bind(pfd, (struct sockaddr *)&pa, sizeof pa) == 0 &&
                        getsockname(pfd, (struct sockaddr *)&pa, &plen) == 0)
                        deadport = ntohs(pa.sin_port);
                    close(pfd);
                    char deadurl[128];
                    snprintf(deadurl, sizeof deadurl, "http://127.0.0.1:%d",
                             deadport ? deadport : 9);
                    setenv("KEPLER_CDP_URL", deadurl, 1);
                    check(agent_tool_run("read_page", "{}", &res) == -1 &&
                          has(res, "cannot connect to CDP endpoint"),
                          "read_page: reports unreachable CDP endpoint");
                    free(res); res = NULL;
                }
                if (saved_cdp) setenv("KEPLER_CDP_URL", saved_cdp, 1);
                else unsetenv("KEPLER_CDP_URL");
                free(saved_cdp);
            }
            if (srv > 0) {
                kill(srv, SIGTERM);
                waitpid(srv, NULL, 0);
            }
            close(lfd);
        }
    }

    // ---- write_doc: native documents (text, HTML, DOCX, XLSX) -------------
    {
        char p_txt[512], p_md[512], p_html[512], p_json[512], p_csv[512];
        char p_docx[512], p_xlsx[512], p_pdf[512], p_pdf2[512], p_bad[512];
        char p_pptx[512], p_pptx2[512];
        char p_win[512], p_cyr[512], p_dyn[512];
        char p_enc[512], p_malf[512], p_scan[512];
        snprintf(p_txt, sizeof p_txt, "%s/out.txt", dir);
        snprintf(p_md, sizeof p_md, "%s/out.md", dir);
        snprintf(p_html, sizeof p_html, "%s/out.html", dir);
        snprintf(p_json, sizeof p_json, "%s/out.json", dir);
        snprintf(p_csv, sizeof p_csv, "%s/out.csv", dir);
        snprintf(p_docx, sizeof p_docx, "%s/out.docx", dir);
        snprintf(p_xlsx, sizeof p_xlsx, "%s/out.xlsx", dir);
        snprintf(p_pdf, sizeof p_pdf, "%s/out.pdf", dir);
        snprintf(p_pdf2, sizeof p_pdf2, "%s/long.pdf", dir);
        snprintf(p_bad, sizeof p_bad, "%s/out.bin", dir);
        snprintf(p_pptx, sizeof p_pptx, "%s/slides.pptx", dir);
        snprintf(p_pptx2, sizeof p_pptx2, "%s/title.pptx", dir);
        snprintf(p_win, sizeof p_win, "%s/win.pdf", dir);
        snprintf(p_cyr, sizeof p_cyr, "%s/cyr.pdf", dir);
        snprintf(p_dyn, sizeof p_dyn, "%s/dyn.pdf", dir);
        snprintf(p_enc, sizeof p_enc, "%s/enc.pdf", dir);
        snprintf(p_malf, sizeof p_malf, "%s/malf.pdf", dir);
        snprintf(p_scan, sizeof p_scan, "%s/scan.pdf", dir);

        const char *md =
            "# Заголовок\n\n"
            "Первый **жирный** абзац с `кодом`.\n\n"
            "- пункт один\n- пункт два\n\n"
            "1. шаг один\n2. шаг два\n\n"
            "---\n\n"
            "## Итог\nТекст <tag> & \"цитата\".";
        char *res2 = NULL;
        size_t len = 0;

        check(doc_tool(p_md, NULL, NULL, md, &res2) == 0 &&
              has(res2, "wrote ") && has(res2, "(md)"),
              "write_doc: markdown writable");
        free(res2); res2 = NULL;
        char *body = read_file_all(p_md, &len);
        check(body && len == strlen(md) && !strcmp(body, md),
              "write_doc: markdown bytes preserved");
        free(body);

        check(doc_tool(p_txt, NULL, NULL, "привет\nмир", &res2) == 0 &&
              has(res2, "(txt)"), "write_doc: txt format by extension");
        free(res2); res2 = NULL;
        body = read_file_all(p_txt, &len);
        check(body && !strcmp(body, "привет\nмир"),
              "write_doc: txt preserves Cyrillic and newlines");
        free(body);

        check(doc_tool(p_bad, "csv", NULL, "a,b\n1,2\n", &res2) == 0 &&
              has(res2, "(csv)"), "write_doc: explicit format overrides extension");
        free(res2); res2 = NULL;
        check(doc_tool(p_bad, NULL, NULL, "x", &res2) == -1 &&
              has(res2, "unsupported document format"),
              "write_doc: unknown extension reports unsupported format");
        free(res2); res2 = NULL;
        unlink(p_bad);

        check(doc_tool(p_csv, NULL, NULL, "a,b\n1,2\n", &res2) == 0,
              "write_doc: csv passthrough");
        free(res2); res2 = NULL;
        check(doc_tool(p_json, NULL, NULL, "{\"a\":[1,2]}", &res2) == 0,
              "write_doc: valid JSON accepted");
        free(res2); res2 = NULL;
        body = read_file_all(p_json, &len);
        check(body && !strcmp(body, "{\"a\":[1,2]}"),
              "write_doc: JSON bytes preserved");
        free(body);
        unlink(p_json);
        check(doc_tool(p_json, NULL, NULL, "{\"a\":", &res2) == -1 &&
              has(res2, "invalid JSON"),
              "write_doc: invalid JSON rejected");
        free(res2); res2 = NULL;

        check(doc_tool(p_html, NULL, "Отчёт", md, &res2) == 0, "write_doc: HTML created");
        free(res2); res2 = NULL;
        body = read_file_all(p_html, &len);
        check(body && has(body, "<!doctype html>") &&
              has(body, "<meta charset=\"utf-8\">") &&
              has(body, "<title>Отчёт</title>") &&
              has(body, "<h1 class=\"doc-title\">Отчёт</h1>") &&
              has(body, "<h1>Заголовок</h1>") &&
              has(body, "<h2>Итог</h2>"),
              "write_doc: HTML has title, headings and meta");
        check(body && has(body, "<strong>жирный</strong>") &&
              has(body, "<code>кодом</code>") &&
              has(body, "<ul>") && has(body, "<li>пункт один</li>") &&
              has(body, "<ol>") && has(body, "<li>шаг один</li>") &&
              has(body, "<hr>"),
              "write_doc: HTML renders inline markup and lists");
        check(body && has(body, "&lt;tag&gt; &amp; &quot;цитата&quot;") &&
              !has(body, "<tag>"),
              "write_doc: HTML escapes raw markup");
        free(body);

        check(doc_tool(p_docx, NULL, "Отчёт", md, &res2) == 0 &&
              has(res2, "(docx)"), "write_doc: DOCX created");
        free(res2); res2 = NULL;
        size_t zlen = 0;
        unsigned char *z = (unsigned char *)read_file_all(p_docx, &zlen);
        check(z && zlen > 4 && z[0] == 'P' && z[1] == 'K' && z[2] == 3 && z[3] == 4,
              "write_doc: DOCX starts with a ZIP header");
        check(z && zip_lookup(z, zlen, "[Content_Types].xml", "wordprocessingml.document.main+xml") == 1 &&
              zip_lookup(z, zlen, "_rels/.rels", "word/document.xml") == 1,
              "write_doc: DOCX package parts and CRCs are valid");
        check(z && zip_lookup(z, zlen, "word/document.xml", "Отчёт") == 1 &&
              zip_lookup(z, zlen, "word/document.xml", "Заголовок") == 1 &&
              zip_lookup(z, zlen, "word/document.xml", "жирный") == 1 &&
              zip_lookup(z, zlen, "word/document.xml", "<w:b/>") == 1 &&
              zip_lookup(z, zlen, "word/document.xml", "\xD0\xBF\xD1\x83\xD0\xBD\xD0\xBA\xD1\x82") == 1 &&
              zip_lookup(z, zlen, "word/document.xml", "1. шаг один") == 1,
              "write_doc: DOCX body has headings, formatting, lists and Cyrillic");
        check(z && zip_lookup(z, zlen, "word/document.xml", "pBdr") == 1 &&
              zip_lookup(z, zlen, "word/document.xml", "**") == 0 &&
              zip_lookup(z, zlen, "word/document.xml", "&lt;tag&gt;") == 1,
              "write_doc: DOCX renders rule, strips markers and escapes XML");
        free(z);

        const char *csv = "Товар,Цена\nЯблоко,42\n\"a,b\",3.5\n";
        check(doc_tool(p_xlsx, NULL, "Таблица", csv, &res2) == 0 &&
              has(res2, "(xlsx)"), "write_doc: XLSX created");
        free(res2); res2 = NULL;
        z = (unsigned char *)read_file_all(p_xlsx, &zlen);
        check(z && zlen > 4 && z[0] == 'P' && z[1] == 'K' && z[2] == 3 && z[3] == 4,
              "write_doc: XLSX starts with a ZIP header");
        check(z && zip_lookup(z, zlen, "xl/workbook.xml", "sheet name=\"Таблица\"") == 1 &&
              zip_lookup(z, zlen, "xl/_rels/workbook.xml.rels", "worksheets/sheet1.xml") == 1 &&
              zip_lookup(z, zlen, "xl/worksheets/sheet1.xml", "Товар") == 1,
              "write_doc: XLSX workbook names the sheet and links it");
        check(z && zip_lookup(z, zlen, "xl/worksheets/sheet1.xml", "<v>42</v>") == 1 &&
              zip_lookup(z, zlen, "xl/worksheets/sheet1.xml", "<v>3.5</v>") == 1 &&
              zip_lookup(z, zlen, "xl/worksheets/sheet1.xml", ">a,b<") == 1 &&
              zip_lookup(z, zlen, "xl/worksheets/sheet1.xml", "r=\"B3\"") == 1,
              "write_doc: XLSX writes numbers and quoted CSV fields");
        free(z);

        // PPTX: real OOXML slides, title/body shapes, lists and core props.
        const char *slides =
            "# Первый слайд\n\n"
            "Текст с **жирным**, <тегом> & \"кавычками\".\n\n"
            "- пункт раз\n- пункт два\n\n"
            "1. шаг один\n2. шаг два\n\n"
            "### Подробности\n\n"
            "## Второй слайд\nТекст второго.\n\n"
            "---\n\n"
            "Третий слайд";
        check(doc_tool(p_pptx, NULL, "Презентация", slides, &res2) == 0 &&
              has(res2, "(pptx)") && has(res2, "wrote "),
              "write_doc: PPTX created");
        free(res2); res2 = NULL;
        size_t pzlen = 0;
        unsigned char *pz = (unsigned char *)read_file_all(p_pptx, &pzlen);
        check(pz && pzlen > 4 && pz[0] == 'P' && pz[1] == 'K' && pz[2] == 3 && pz[3] == 4,
              "write_doc: PPTX starts with a ZIP header");
        check(pz && zip_lookup(pz, pzlen, "[Content_Types].xml", "presentationml.presentation.main+xml") == 1 &&
              zip_lookup(pz, pzlen, "[Content_Types].xml", "/ppt/slides/slide3.xml") == 1 &&
              zip_lookup(pz, pzlen, "_rels/.rels", "ppt/presentation.xml") == 1 &&
              zip_lookup(pz, pzlen, "ppt/presentation.xml", "<p:sldId id=\"256\" r:id=\"rId2\"/>") == 1 &&
              zip_lookup(pz, pzlen, "ppt/presentation.xml", "<p:sldId id=\"258\" r:id=\"rId4\"/>") == 1 &&
              zip_lookup(pz, pzlen, "ppt/presentation.xml", "<p:sldSz cx=\"12192000\" cy=\"6858000\"") == 1,
              "write_doc: PPTX package lists presentation and three slides");
        check(pz && zip_lookup(pz, pzlen, "ppt/_rels/presentation.xml.rels", "slides/slide3.xml") == 1 &&
              zip_lookup(pz, pzlen, "ppt/_rels/presentation.xml.rels", "slideMasters/slideMaster1.xml") == 1 &&
              zip_lookup(pz, pzlen, "ppt/_rels/presentation.xml.rels", "theme/theme1.xml") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slideMasters/slideMaster1.xml", "<p:clrMap ") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slideLayouts/slideLayout1.xml", "type=\"blank\"") == 1 &&
              zip_lookup(pz, pzlen, "ppt/theme/theme1.xml", "<a:clrScheme ") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slides/_rels/slide3.xml.rels", "slideLayout1.xml") == 1,
              "write_doc: PPTX master, layout, theme and slide rels are valid");
        check(pz && zip_lookup(pz, pzlen, "ppt/slides/slide1.xml", "<a:t>Первый слайд</a:t>") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slides/slide1.xml", "Текст с жирным, &lt;тегом&gt; &amp; &quot;кавычками&quot;.") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slides/slide1.xml", "<a:buChar char=\"\xE2\x80\xA2\"/>") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slides/slide1.xml", "<a:buAutoNum type=\"arabicPeriod\" startAt=\"2\"/>") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slides/slide1.xml", "<a:t>Подробности</a:t>") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slides/slide1.xml", "sz=\"2200\"") == 1,
              "write_doc: PPTX slide renders title, text, bullets, numbers and subheading");
        check(pz && zip_lookup(pz, pzlen, "ppt/slides/slide2.xml", "<a:t>Второй слайд</a:t>") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slides/slide2.xml", "Текст второго.") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slides/slide3.xml", "Третий слайд") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slides/slide3.xml", "name=\"Title\"") == 0,
              "write_doc: PPTX headings and rules start new slides");
        check(pz && zip_lookup(pz, pzlen, "docProps/core.xml", "<dc:title>Презентация</dc:title>") == 1 &&
              zip_lookup(pz, pzlen, "docProps/core.xml", "dcterms:W3CDTF") == 1 &&
              zip_lookup(pz, pzlen, "docProps/core.xml", "Kepler write_doc") == 1 &&
              zip_lookup(pz, pzlen, "docProps/app.xml", "<Slides>3</Slides>") == 1,
              "write_doc: PPTX metadata records title, timestamp and slide count");
        free(pz);

        check(doc_tool(p_pptx2, NULL, "Титул", "- один\n- два", &res2) == 0,
              "write_doc: PPTX with titled lead slide created");
        free(res2); res2 = NULL;
        pz = (unsigned char *)read_file_all(p_pptx2, &pzlen);
        check(pz && zip_lookup(pz, pzlen, "ppt/slides/slide1.xml", "<a:t>Титул</a:t>") == 1 &&
              zip_lookup(pz, pzlen, "ppt/slides/slide1.xml", "<a:t>один</a:t>") == 1 &&
              zip_lookup(pz, pzlen, "docProps/app.xml", "<Slides>1</Slides>") == 1,
              "write_doc: PPTX title argument titles a body-only first slide");
        free(pz);
        unlink(p_pptx2);

        check(doc_tool(p_bad, "pptx", "Формат", "Текст", &res2) == 0 &&
              has(res2, "(pptx)"), "write_doc: explicit pptx format overrides extension");
        free(res2); res2 = NULL;
        pz = (unsigned char *)read_file_all(p_bad, &pzlen);
        check(pz && pzlen > 4 && pz[0] == 'P' && pz[1] == 'K',
              "write_doc: explicit pptx format writes a ZIP package");
        free(pz);
        unlink(p_bad);

        // PDF: embedded TrueType, ToUnicode, xref, title and multi-page flow.
        const char *old_font = getenv("KEPLER_PDF_FONT");
        char *saved_font = old_font ? strdup(old_font) : NULL;
        setenv("KEPLER_PDF_FONT", "/nonexistent/kepler-no-font.ttf", 1);
        check(doc_tool(p_pdf, NULL, "Отчёт", md, &res2) == -1 &&
              has(res2, "cannot open font"),
              "write_doc: PDF reports a missing KEPLER_PDF_FONT");
        free(res2); res2 = NULL;
        if (saved_font) setenv("KEPLER_PDF_FONT", saved_font, 1);
        else unsetenv("KEPLER_PDF_FONT");
        free(saved_font);

        if (pdf_font_available()) {
            check(doc_tool(p_pdf, NULL, "Отчёт", md, &res2) == 0 &&
                  has(res2, "(pdf)"), "write_doc: PDF created");
            free(res2); res2 = NULL;
            size_t plen = 0;
            unsigned char *pdf = (unsigned char *)read_file_all(p_pdf, &plen);
            check(pdf && plen > 1000 &&
                  !memcmp(pdf, "%PDF-1.4\n", 9) &&
                  plen >= 6 && !memcmp(pdf + plen - 6, "%%EOF\n", 6),
                  "write_doc: PDF header and EOF");
            check(pdf && pdf_has(pdf, plen, "/Type /Catalog") &&
                  pdf_has(pdf, plen, "/Type /Pages") &&
                  pdf_has(pdf, plen, "/Type /Page /Parent 2 0 R") &&
                  pdf_has(pdf, plen, "/MediaBox [0 0 595 842]") &&
                  pdf_has(pdf, plen, "/Count 1"),
                  "write_doc: PDF catalog, A4 page and count");
            check(pdf && pdf_has(pdf, plen, "/Type /Font /Subtype /Type0") &&
                  pdf_has(pdf, plen, "/Encoding /Identity-H") &&
                  pdf_has(pdf, plen, "/CIDFontType2") &&
                  pdf_has(pdf, plen, "/FontFile2 6 0 R") &&
                  pdf_has(pdf, plen, "/ToUnicode 7 0 R") &&
                  pdf_has(pdf, plen, "/Length1 "),
                  "write_doc: PDF embeds a Type0 TrueType font and ToUnicode");
            check(pdf && pdf_has(pdf, plen, "/Title <FEFF041E0442044704510442>") &&
                  pdf_has(pdf, plen, "beginbfchar") &&
                  pdf_has(pdf, plen, "<041E>") &&
                  pdf_has(pdf, plen, "<0447>") &&
                  pdf_has(pdf, plen, "/Producer (Kepler write_doc)"),
                  "write_doc: PDF title, producer and Cyrillic ToUnicode map");
            check(pdf && pdf_xref_ok(pdf, plen),
                  "write_doc: PDF xref offsets point at objects");
            free(pdf);

            KlBuf longb = {0};
            for (int i = 0; i < 120; i++)
                kl_buf_addf(&longb, "Строка номер %d: проверка переноса длинного абзаца.\n\n", i);
            check(doc_tool(p_pdf2, NULL, NULL, longb.p ? longb.p : "", &res2) == 0,
                  "write_doc: multi-page PDF created");
            free(res2); res2 = NULL;
            kl_buf_free(&longb);
            pdf = (unsigned char *)read_file_all(p_pdf2, &plen);
            int pages = pdf ? pdf_int_after(pdf, plen, "/Count ") : -1;
            check(pdf && pages > 1 && pdf_xref_ok(pdf, plen),
                  "write_doc: multi-page PDF has pages and valid xref");
            free(pdf);

            char pdfargs[600];
            char *pdfres = NULL;
            snprintf(pdfargs, sizeof pdfargs, "{\"path\":\"%s\"}", p_pdf);
            check(agent_tool_run("read_file", pdfargs, &pdfres) == 0 &&
                  has(pdfres, "     1\tОтчёт") &&
                  has(pdfres, "Заголовок") &&
                  has(pdfres, "жирный") &&
                  has(pdfres, "• пункт один") &&
                  has(pdfres, "1. шаг один") &&
                  has(pdfres, "Итог") &&
                  has(pdfres, "<tag> & \"цитата\""),
                  "read_file: extracts Cyrillic text from generated PDF");
            free(pdfres);
            unlink(p_pdf2);
        } else {
            check(doc_tool(p_pdf, NULL, "Отчёт", md, &res2) == -1 &&
                  has(res2, "no TrueType font found"),
                  "write_doc: PDF reports missing font on this system");
            free(res2); res2 = NULL;
        }

        // read_file native PDF extraction: filters, ToUnicode, errors.
        {
            char rargs[600];
            char *rr = NULL;
            check(make_pdf_win_fixture(p_win) == 0,
                  "read_file PDF fixture: WinAnsi pages with stored Flate and ASCIIHex");
            snprintf(rargs, sizeof rargs, "{\"path\":\"%s\"}", p_win);
            check(agent_tool_run("read_file", rargs, &rr) == 0 &&
                  has(rr, "     1\tHello PDF & more") &&
                  has(rr, "     2\tSecond line") &&
                  has(rr, "     4\tPage two"),
                  "read_file: extracts WinAnsi pages, stored Flate and ASCIIHex");
            free(rr); rr = NULL;
            snprintf(rargs, sizeof rargs,
                     "{\"path\":\"%s\",\"offset\":2,\"limit\":1}", p_win);
            check(agent_tool_run("read_file", rargs, &rr) == 0 &&
                  has(rr, "     2\tSecond line") && !has(rr, "Hello PDF") &&
                  has(rr, "truncated"),
                  "read_file: extracted PDF text honors offset, limit and truncation");
            free(rr); rr = NULL;

            check(make_pdf_cyr_fixture(p_cyr) == 0,
                  "read_file PDF fixture: Type0 ToUnicode with fixed Flate");
            snprintf(rargs, sizeof rargs, "{\"path\":\"%s\"}", p_cyr);
            check(agent_tool_run("read_file", rargs, &rr) == 0 &&
                  has(rr, "     1\tПривету"),
                  "read_file: extracts Cyrillic via ToUnicode bfchar and bfrange");
            free(rr); rr = NULL;

            check(make_pdf_dyn_fixture(p_dyn) == 0,
                  "read_file PDF fixture: dynamic-Huffman Flate");
            snprintf(rargs, sizeof rargs, "{\"path\":\"%s\"}", p_dyn);
            check(agent_tool_run("read_file", rargs, &rr) == 0 &&
                  has(rr, "     1\tKepler document extraction test.") &&
                  has(rr, "Duis aute irure dolor in reprehenderit") &&
                  strstr(rr, "Lorem ipsum") < strstr(rr, "Duis aute irure"),
                  "read_file: extracts text from dynamic-Huffman Flate stream");
            free(rr); rr = NULL;

            check(make_pdf_error_fixture(p_enc, 0) == 0,
                  "read_file PDF fixture: encrypted trailer");
            snprintf(rargs, sizeof rargs, "{\"path\":\"%s\"}", p_enc);
            check(agent_tool_run("read_file", rargs, &rr) == -1 &&
                  has(rr, "encrypted PDF is not supported"),
                  "read_file: rejects encrypted PDF with a concrete error");
            free(rr); rr = NULL;

            check(make_pdf_error_fixture(p_malf, 1) == 0,
                  "read_file PDF fixture: malformed catalog");
            snprintf(rargs, sizeof rargs, "{\"path\":\"%s\"}", p_malf);
            check(agent_tool_run("read_file", rargs, &rr) == -1 &&
                  has(rr, "no /Pages tree"),
                  "read_file: reports malformed PDF structure concretely");
            free(rr); rr = NULL;

            check(make_pdf_error_fixture(p_scan, 2) == 0,
                  "read_file PDF fixture: image-only page");
            snprintf(rargs, sizeof rargs, "{\"path\":\"%s\"}", p_scan);
            const char *old_render = getenv("KEPLER_PDF_RENDER");
            char *saved_render = old_render ? strdup(old_render) : NULL;
            const char *old_ptop = getenv("KEPLER_PDFTOPPM");
            char *saved_ptop = old_ptop ? strdup(old_ptop) : NULL;
            const char *old_xcache = getenv("XDG_CACHE_HOME");
            char *saved_xcache = old_xcache ? strdup(old_xcache) : NULL;
            const char *old_ocr = getenv("KEPLER_PDF_OCR");
            char *saved_ocr = old_ocr ? strdup(old_ocr) : NULL;
            const char *old_ocrh = getenv("KEPLER_OCR_HELPER");
            char *saved_ocrh = old_ocrh ? strdup(old_ocrh) : NULL;
            const char *old_ocrl = getenv("KEPLER_OCR_LANG");
            char *saved_ocrl = old_ocrl ? strdup(old_ocrl) : NULL;
            const char *old_ocrlog = getenv("KEPLER_OCR_LOG");
            char *saved_ocrlog = old_ocrlog ? strdup(old_ocrlog) : NULL;
            setenv("KEPLER_PDF_RENDER", "0", 1);
            check(agent_tool_run("read_file", rargs, &rr) == -1 &&
                  has(rr, "no extractable text"),
                  "read_file: reports PDFs without selectable text when rendering is off");
            free(rr); rr = NULL;

            char fpdftoppm[512], pcache[512];
            snprintf(fpdftoppm, sizeof fpdftoppm, "%s/fake-pdftoppm.sh", dir);
            snprintf(pcache, sizeof pcache, "%s/cache", dir);
            FILE *fp = fopen(fpdftoppm, "w");
            if (fp) {
                fputs("#!/bin/sh\n"
                      "page=1\n"
                      "while [ $# -gt 0 ]; do\n"
                      "  case \"$1\" in\n"
                      "    -f) page=\"$2\"; shift 2;;\n"
                      "    -r|-l) shift 2;;\n"
                      "    -png|-singlefile) shift;;\n"
                      "    *) break;;\n"
                      "  esac\n"
                      "done\n"
                      "printf 'FAKEPNG page %s of %s' \"$page\" \"$1\" > \"$2.png\"\n",
                      fp);
                fclose(fp);
                chmod(fpdftoppm, 0755);
            }
            unsetenv("KEPLER_PDF_RENDER");
            setenv("KEPLER_PDFTOPPM", fpdftoppm, 1);
            setenv("XDG_CACHE_HOME", pcache, 1);
            setenv("KEPLER_PDF_OCR", "0", 1);
            snprintf(rargs, sizeof rargs,
                     "{\"path\":\"%s\",\"offset\":2,\"limit\":2}", p_scan);
            int rrc = agent_tool_run("read_file", rargs, &rr);
            int imgs = 0, img_private = 1, img_cache = 1;
            if (rrc == 0 && rr) {
                for (const char *q = rr; (q = strstr(q, "\x01IMG:")); q += 5) {
                    const char *ep = strchr(q + 5, '\x01');
                    if (!ep) break;
                    char ip[PATH_MAX];
                    size_t il = (size_t)(ep - (q + 5));
                    if (il >= sizeof ip) il = sizeof ip - 1;
                    memcpy(ip, q + 5, il);
                    ip[il] = 0;
                    struct stat ist;
                    if (stat(ip, &ist) != 0 || !S_ISREG(ist.st_mode) ||
                        ist.st_size <= 0 || (ist.st_mode & 0777) != 0600)
                        img_private = 0;
                    if (!strstr(ip, "/cache/kepler/pdf-pages/")) img_cache = 0;
                    imgs++;
                }
            }
            check(rrc == 0 && has(rr, "Scanned PDF has no selectable text") &&
                  has(rr, "Page 2:") && has(rr, "Page 3:") &&
                  has(rr, "-p2.png") && has(rr, "-p3.png") &&
                  has(rr, "rendered 2 page(s)") && !has(rr, "Page 4:"),
                  "read_file: scanned PDF renders requested pages as cache images");
            check(imgs == 2 && img_private && img_cache,
                  "read_file: scanned PDF image markers point to private cache files");
            free(rr); rr = NULL;

            snprintf(rargs, sizeof rargs,
                     "{\"path\":\"%s\",\"limit\":9}", p_scan);
            check(agent_tool_run("read_file", rargs, &rr) == 0 && rr &&
                  has(rr, "Page 1:") && has(rr, "Page 4:") &&
                  !has(rr, "Page 5:") && has(rr, "rendered 4 page(s)") &&
                  has(rr, "max 4 per call"),
                  "read_file: scanned PDF caps rendered pages per call");
            free(rr); rr = NULL;

            char focr[512], ocrlog[512];
            snprintf(focr, sizeof focr, "%s/fake-tesseract.sh", dir);
            snprintf(ocrlog, sizeof ocrlog, "%s/ocr.log", dir);
            unlink(ocrlog);
            FILE *fo = fopen(focr, "w");
            if (fo) {
                fputs("#!/bin/sh\n"
                      "if [ -n \"$KEPLER_OCR_LOG\" ]; then "
                      "printf '%s\\n' \"$1\" >> \"$KEPLER_OCR_LOG\"; fi\n"
                      "png=\"$1\"; shift\n"
                      "out=\"$1\"; shift\n"
                      "lang=\"\"\n"
                      "if [ \"$1\" = \"-l\" ]; then lang=\"$2\"; fi\n"
                      "case \"$png\" in\n"
                      "  *-p2.png) printf 'OCR page two %s\\n\\n' \"$lang\";;\n"
                      "  *-p3.png) printf 'OCR page three %s\\n' \"$lang\";;\n"
                      "  *) exit 1;;\n"
                      "esac\n",
                      fo);
                fclose(fo);
                chmod(focr, 0755);
            }
            setenv("KEPLER_PDF_OCR", "1", 1);
            setenv("KEPLER_OCR_HELPER", focr, 1);
            setenv("KEPLER_OCR_LANG", "rus+eng", 1);
            setenv("KEPLER_OCR_LOG", ocrlog, 1);
            snprintf(rargs, sizeof rargs,
                     "{\"path\":\"%s\",\"offset\":2,\"limit\":2}", p_scan);
            check(agent_tool_run("read_file", rargs, &rr) == 0 && rr &&
                  has(rr, "OCR extracted text:") &&
                  has(rr, "Page 2:\nOCR page two rus+eng") &&
                  has(rr, "Page 3:\nOCR page three rus+eng") &&
                  !has(rr, "\x01IMG:") &&
                  has(rr, "OCR extracted 2 page(s)") &&
                  has(rr, "KEPLER_PDF_OCR=0"),
                  "read_file: scanned PDF pages use OCR text when available");
            free(rr); rr = NULL;
            check(count_lines(ocrlog) == 2,
                  "read_file: OCR helper runs once per unread page");

            char ocr_dir[512], ocr2_path[PATH_MAX] = "";
            snprintf(ocr_dir, sizeof ocr_dir, "%s/kepler/pdf-pages", pcache);
            int ocr_files = 0, ocr_private = 1, ocr_header = 1;
            DIR *od = opendir(ocr_dir);
            if (od) {
                struct dirent *de;
                while ((de = readdir(od))) {
                    size_t dn = strlen(de->d_name);
                    if (dn < 4 || strcmp(de->d_name + dn - 4, ".ocr")) continue;
                    char op[PATH_MAX];
                    snprintf(op, sizeof op, "%s/%s", ocr_dir, de->d_name);
                    struct stat ost;
                    if (stat(op, &ost) != 0 || !S_ISREG(ost.st_mode) ||
                        (ost.st_mode & 0777) != 0600)
                        ocr_private = 0;
                    char *ob = read_file_all(op, NULL);
                    if (!ob || strncmp(ob, "kepler-ocr-v1 ", 14) != 0)
                        ocr_header = 0;
                    free(ob);
                    if (strstr(de->d_name, "-p2.ocr")) {
                        snprintf(ocr2_path, sizeof ocr2_path, "%s", op);
                    }
                    ocr_files++;
                }
                closedir(od);
            }
            check(ocr_files == 2 && ocr_private && ocr_header,
                  "read_file: OCR cache files are private and versioned");

            int calls_before = count_lines(ocrlog);
            check(agent_tool_run("read_file", rargs, &rr) == 0 && rr &&
                  has(rr, "Page 2:\nOCR page two rus+eng") &&
                  has(rr, "Page 3:\nOCR page three rus+eng") &&
                  count_lines(ocrlog) == calls_before,
                  "read_file: repeated OCR reads reuse cached page text");
            free(rr); rr = NULL;

            if (ocr2_path[0]) {
                FILE *cor = fopen(ocr2_path, "w");
                if (cor) { fputs("corrupt", cor); fclose(cor); }
            }
            snprintf(rargs, sizeof rargs,
                     "{\"path\":\"%s\",\"offset\":2,\"limit\":1}", p_scan);
            check(ocr2_path[0] &&
                  agent_tool_run("read_file", rargs, &rr) == 0 && rr &&
                  has(rr, "Page 2:\nOCR page two rus+eng") &&
                  count_lines(ocrlog) == calls_before + 1,
                  "read_file: corrupt OCR cache is ignored and rebuilt");
            free(rr); rr = NULL;

            setenv("KEPLER_OCR_LANG", "eng", 1);
            snprintf(rargs, sizeof rargs,
                     "{\"path\":\"%s\",\"offset\":2,\"limit\":1}", p_scan);
            check(agent_tool_run("read_file", rargs, &rr) == 0 && rr &&
                  has(rr, "Page 2:\nOCR page two eng") &&
                  count_lines(ocrlog) == calls_before + 2,
                  "read_file: OCR cache is keyed by language configuration");
            free(rr); rr = NULL;
            setenv("KEPLER_OCR_LANG", "rus+eng", 1);

            snprintf(rargs, sizeof rargs,
                     "{\"path\":\"%s\",\"offset\":1,\"limit\":2}", p_scan);
            check(agent_tool_run("read_file", rargs, &rr) == 0 && rr &&
                  has(rr, "Page 1:") && has(rr, "\x01IMG:") &&
                  has(rr, "Page 2:\nOCR page two rus+eng") &&
                  has(rr, "OCR extracted 1 page(s), rendered 1 page(s) as images") &&
                  !has(rr, "Page 3:"),
                  "read_file: partial OCR keeps images for unreadable pages");
            free(rr); rr = NULL;

            setenv("KEPLER_PDF_OCR", "0", 1);
            calls_before = count_lines(ocrlog);
            snprintf(rargs, sizeof rargs,
                     "{\"path\":\"%s\",\"offset\":2,\"limit\":2}", p_scan);
            check(agent_tool_run("read_file", rargs, &rr) == 0 && rr &&
                  has(rr, "rendered 2 page(s)") &&
                  has(rr, "\x01IMG:") && !has(rr, "OCR page") &&
                  count_lines(ocrlog) == calls_before,
                  "read_file: KEPLER_PDF_OCR=0 keeps page images for vision");
            free(rr); rr = NULL;

            setenv("KEPLER_PDF_OCR", "1", 1);
            setenv("KEPLER_OCR_HELPER", "/nonexistent/kepler-ocr", 1);
            check(agent_tool_run("read_file", rargs, &rr) == 0 && rr &&
                  has(rr, "rendered 2 page(s)") &&
                  has(rr, "\x01IMG:") && !has(rr, "OCR extracted"),
                  "read_file: failed OCR helper falls back to page images");
            free(rr); rr = NULL;

            setenv("KEPLER_PDFTOPPM", "/nonexistent/kepler-pdftoppm", 1);
            snprintf(rargs, sizeof rargs, "{\"path\":\"%s\"}", p_scan);
            check(agent_tool_run("read_file", rargs, &rr) == -1 &&
                  has(rr, "no extractable text"),
                  "read_file: reports PDFs without selectable text when helper fails");
            free(rr); rr = NULL;
            unlink(fpdftoppm);
            unlink(focr);
            remove_tree(pcache);
            if (saved_render) setenv("KEPLER_PDF_RENDER", saved_render, 1);
            else unsetenv("KEPLER_PDF_RENDER");
            if (saved_ptop) setenv("KEPLER_PDFTOPPM", saved_ptop, 1);
            else unsetenv("KEPLER_PDFTOPPM");
            if (saved_xcache) setenv("XDG_CACHE_HOME", saved_xcache, 1);
            else unsetenv("XDG_CACHE_HOME");
            if (saved_ocr) setenv("KEPLER_PDF_OCR", saved_ocr, 1);
            else unsetenv("KEPLER_PDF_OCR");
            if (saved_ocrh) setenv("KEPLER_OCR_HELPER", saved_ocrh, 1);
            else unsetenv("KEPLER_OCR_HELPER");
            if (saved_ocrl) setenv("KEPLER_OCR_LANG", saved_ocrl, 1);
            else unsetenv("KEPLER_OCR_LANG");
            if (saved_ocrlog) setenv("KEPLER_OCR_LOG", saved_ocrlog, 1);
            else unsetenv("KEPLER_OCR_LOG");
            unlink(ocrlog);
            free(saved_render); free(saved_ptop); free(saved_xcache);
            free(saved_ocr); free(saved_ocrh); free(saved_ocrl);
            free(saved_ocrlog);
        }

        char *sum = agent_tool_summary("write_doc", "{\"path\":\"out.docx\"}");
        check(sum && !strcmp(sum, "write_doc(out.docx)"),
              "write_doc: summary names the file");
        free(sum);
        sum = agent_tool_summary("write_doc", "{\"path\":\"out.pdf\"}");
        check(sum && !strcmp(sum, "write_doc(out.pdf)"),
              "write_doc: PDF summary names the file");
        free(sum);
        sum = agent_tool_summary("write_doc", "{\"path\":\"out.xlsx\",\"format\":\"xlsx\"}");
        check(sum && !strcmp(sum, "write_doc(out.xlsx, xlsx)"),
              "write_doc: summary includes explicit format");
        free(sum);
        char *r = agent_tool_resource("write_doc", "{\"path\":\"out.docx\"}");
        check(r && !strcmp(r, "out.docx"), "write_doc: policy resource is the path");
        free(r);
        check(doc_tool(p_txt, NULL, NULL, NULL, &res2) == -1 &&
              has(res2, "needs \"content\""),
              "write_doc: missing content is rejected");
        free(res2);

        unlink(p_txt); unlink(p_md); unlink(p_html); unlink(p_csv);
        unlink(p_docx); unlink(p_xlsx); unlink(p_pdf); unlink(p_pdf2);
        unlink(p_pptx); unlink(p_pptx2);
        unlink(p_win); unlink(p_cyr); unlink(p_dyn);
        unlink(p_enc); unlink(p_malf); unlink(p_scan);
    }

    // ---- write_report: report templates and numbered sources --------------
    {
        char p_html[512], p_docx[512], p_pptx[512], p_md[512];
        char p_txt[512], p_memo[512], p_sum[512], p_pdf[512], p_stale[512];
        snprintf(p_html, sizeof p_html, "%s/market.html", dir);
        snprintf(p_docx, sizeof p_docx, "%s/market.docx", dir);
        snprintf(p_pptx, sizeof p_pptx, "%s/climate.pptx", dir);
        snprintf(p_md, sizeof p_md, "%s/brief.md", dir);
        snprintf(p_txt, sizeof p_txt, "%s/market.txt", dir);
        snprintf(p_memo, sizeof p_memo, "%s/memo.html", dir);
        snprintf(p_sum, sizeof p_sum, "%s/only-summary.html", dir);
        snprintf(p_pdf, sizeof p_pdf, "%s/market.pdf", dir);
        snprintf(p_stale, sizeof p_stale, "%s/stale.html", dir);
        char args[4096];
        char *res = NULL;
        size_t len = 0;

        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"Отчёт о рынке\","
            "\"subtitle\":\"Квартал\",\"summary\":\"Коротко о главном.\","
            "\"content\":\"## Раздел\\nТекст [1].\",\"author\":\"Алиса\","
            "\"date\":\"2026-12-20\",\"sources\":["
            "{\"title\":\"Исследование\",\"url\":\"https://example.org/a\"},"
            "\"https://example.org/b\"]}", p_html);
        check(agent_tool_run("write_report", args, &res) == 0 &&
              has(res, "wrote ") && has(res, "(html)"),
              "write_report: HTML report created");
        free(res); res = NULL;
        char *body = read_file_all(p_html, &len);
        check(body && has(body, "<title>Отчёт о рынке</title>") &&
              has(body, "<h1 class=\"doc-title\">Отчёт о рынке</h1>") &&
              has(body, "Квартал") && has(body, "Алиса · 2026-12-20") &&
              has(body, "<h2>Кратко</h2>") && has(body, "Коротко о главном.") &&
              has(body, "<h2>Раздел</h2>") && has(body, "Текст [1].") &&
              has(body, "<h2>Источники</h2>") &&
              has(body, "<li>Исследование — https://example.org/a</li>") &&
              has(body, "<li>https://example.org/b</li>"),
              "write_report: report template renders summary, metadata and sources");
        free(body);

        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"Отчёт о рынке\","
            "\"summary\":\"Коротко о главном.\",\"content\":\"## Раздел\\nТекст [1].\","
            "\"sources\":[{\"title\":\"Исследование\",\"url\":\"https://example.org/a\"},"
            "\"https://example.org/b\"]}", p_docx);
        check(agent_tool_run("write_report", args, &res) == 0 &&
              has(res, "(docx)"), "write_report: DOCX report created");
        free(res); res = NULL;
        size_t zlen = 0;
        unsigned char *z = (unsigned char *)read_file_all(p_docx, &zlen);
        check(z && zlen > 4 && z[0] == 'P' && z[1] == 'K' &&
              zip_lookup(z, zlen, "word/document.xml", "Отчёт о рынке") == 1 &&
              zip_lookup(z, zlen, "word/document.xml", "Кратко") == 1 &&
              zip_lookup(z, zlen, "word/document.xml", "Коротко о главном.") == 1 &&
              zip_lookup(z, zlen, "word/document.xml", "Исследование — https://example.org/a") == 1 &&
              zip_lookup(z, zlen, "word/document.xml", "https://example.org/b") == 1,
              "write_report: DOCX package keeps report body and numbered sources");
        free(z);

        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"template\":\"slides\",\"title\":\"Климат 2026\","
            "\"subtitle\":\"Обзор\",\"author\":\"Иван\",\"date\":\"2026-12-20\","
            "\"summary\":\"Главное.\",\"content\":\"## Выводы\\nТекст.\","
            "\"sources\":[{\"title\":\"Отчёт МГЭИК\",\"url\":\"https://example.org/ipcc\","
            "\"note\":\"2023\"},\"https://example.org/raw\"]}", p_pptx);
        check(agent_tool_run("write_report", args, &res) == 0 &&
              has(res, "(pptx)"), "write_report: slides template creates PPTX");
        free(res); res = NULL;
        z = (unsigned char *)read_file_all(p_pptx, &zlen);
        check(z && zip_lookup(z, zlen, "ppt/slides/slide1.xml", "<a:t>Климат 2026</a:t>") == 1 &&
              zip_lookup(z, zlen, "ppt/slides/slide1.xml", "<a:t>Обзор</a:t>") == 1 &&
              zip_lookup(z, zlen, "ppt/slides/slide1.xml", "Иван · 2026-12-20") == 1 &&
              zip_lookup(z, zlen, "ppt/slides/slide2.xml", "<a:t>Кратко</a:t>") == 1 &&
              zip_lookup(z, zlen, "ppt/slides/slide2.xml", "Главное.") == 1 &&
              zip_lookup(z, zlen, "ppt/slides/slide3.xml", "<a:t>Выводы</a:t>") == 1 &&
              zip_lookup(z, zlen, "ppt/slides/slide3.xml", "Текст.") == 1 &&
              zip_lookup(z, zlen, "ppt/slides/slide4.xml", "<a:t>Источники</a:t>") == 1 &&
              zip_lookup(z, zlen, "ppt/slides/slide4.xml",
                         "Отчёт МГЭИК — https://example.org/ipcc — 2023") == 1 &&
              zip_lookup(z, zlen, "ppt/slides/slide4.xml", "https://example.org/raw") == 1 &&
              zip_lookup(z, zlen, "docProps/core.xml", "<dc:title>Климат 2026</dc:title>") == 1 &&
              zip_lookup(z, zlen, "docProps/app.xml", "<Slides>4</Slides>") == 1,
              "write_report: slides template builds title, summary, body and sources slides");
        free(z);

        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"template\":\"brief\",\"lang\":\"en\","
            "\"title\":\"Brief\",\"summary\":\"Lead paragraph.\","
            "\"content\":\"- point one\\n- point two\","
            "\"sources\":[\"https://example.org/src\"]}", p_md);
        check(agent_tool_run("write_report", args, &res) == 0 &&
              has(res, "(md)"), "write_report: English brief in Markdown created");
        free(res); res = NULL;
        body = read_file_all(p_md, &len);
        check(body && has(body, "# Brief\n\nLead paragraph.") &&
              has(body, "- point one") && has(body, "- point two") &&
              !has(body, "## Summary") &&
              has(body, "## Sources") && has(body, "1. https://example.org/src"),
              "write_report: brief keeps summary as lead and localizes labels");
        free(body);

        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"template\":\"memo\",\"title\":\"Записка\","
            "\"to\":\"Отделу\",\"author\":\"Иван\",\"date\":\"2026-12-20\","
            "\"content\":\"Текст записки.\"}", p_memo);
        check(agent_tool_run("write_report", args, &res) == 0 &&
              has(res, "(html)"), "write_report: memo template created");
        free(res); res = NULL;
        body = read_file_all(p_memo, &len);
        check(body && has(body, "<h1 class=\"doc-title\">Записка</h1>") &&
              has(body, "Кому: Отделу · От: Иван · Дата: 2026-12-20") &&
              has(body, "Текст записки.") && !has(body, "Источники"),
              "write_report: memo renders localized To/From/Date header");
        free(body);

        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"Отчёт о рынке\","
            "\"summary\":\"Коротко о главном.\",\"content\":\"## Раздел\\nТекст [1].\","
            "\"sources\":[{\"title\":\"Исследование\",\"url\":\"https://example.org/a\"},"
            "\"https://example.org/b\"]}", p_txt);
        check(agent_tool_run("write_report", args, &res) == 0 &&
              has(res, "(txt)"), "write_report: plain text report created");
        free(res); res = NULL;
        body = read_file_all(p_txt, &len);
        check(body && !strncmp(body, "Отчёт о рынке\n\n", strlen("Отчёт о рынке\n\n")) &&
              has(body, "Кратко") && has(body, "Коротко о главном.") &&
              has(body, "Раздел") && has(body, "Текст [1].") &&
              has(body, "1. Исследование — https://example.org/a") &&
              has(body, "2. https://example.org/b") &&
              !has(body, "## ") && !has(body, "**"),
              "write_report: txt renders blocks as plain text without Markdown markers");
        free(body);

        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"template\":\"brief\",\"title\":\"Only\","
            "\"summary\":\"Коротко.\"}", p_sum);
        check(agent_tool_run("write_report", args, &res) == 0 &&
              has(res, "(html)"), "write_report: summary alone is accepted");
        free(res); res = NULL;
        body = read_file_all(p_sum, &len);
        check(body && has(body, "Коротко.") && has(body, "Only"),
              "write_report: summary-only brief has title and lead");
        free(body);

        if (pdf_font_available()) {
            snprintf(args, sizeof args,
                "{\"path\":\"%s\",\"title\":\"Отчёт о рынке\","
                "\"summary\":\"Коротко о главном.\",\"content\":\"## Раздел\\nТекст [1].\","
                "\"sources\":[\"https://example.org/a\"]}", p_pdf);
            check(agent_tool_run("write_report", args, &res) == 0 &&
                  has(res, "(pdf)"), "write_report: PDF report created");
            free(res); res = NULL;
            char rargs[600];
            char *rr = NULL;
            snprintf(rargs, sizeof rargs, "{\"path\":\"%s\"}", p_pdf);
            check(agent_tool_run("read_file", rargs, &rr) == 0 &&
                  has(rr, "Отчёт о рынке") && has(rr, "Кратко") &&
                  has(rr, "Коротко о главном.") && has(rr, "Раздел") &&
                  has(rr, "Источники") && has(rr, "1. https://example.org/a"),
                  "write_report: PDF round-trips title, sections and sources");
            free(rr);
        }

        // Validation errors are concrete and do not create a document.
        snprintf(args, sizeof args, "{\"path\":\"%s\",\"content\":\"x\"}", p_html);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "needs a non-empty \"title\""),
              "write_report: rejects a missing title");
        free(res); res = NULL;
        snprintf(args, sizeof args, "{\"path\":\"%s\",\"title\":\"T\"}", p_html);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "needs \"content\" or \"summary\""),
              "write_report: rejects a report without body or summary");
        free(res); res = NULL;

        // Atomic write: a failed call leaves an existing report untouched
        // and a successful call replaces it.
        FILE *sf = fopen(p_stale, "wb");
        check(sf && fputs("OLD", sf) >= 0, "write_report: stale fixture created");
        if (sf) fclose(sf);
        snprintf(args, sizeof args, "{\"path\":\"%s\",\"title\":\"T\"}", p_stale);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "needs \"content\" or \"summary\""),
              "write_report: rejects a report over an existing file");
        free(res); res = NULL;
        body = read_file_all(p_stale, &len);
        check(body && strcmp(body, "OLD") == 0,
              "write_report: failed call leaves the old file untouched");
        free(body);
        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"New\",\"content\":\"x\"}", p_stale);
        check(agent_tool_run("write_report", args, &res) == 0 &&
              has(res, "(html)"), "write_report: replaces an existing report");
        free(res); res = NULL;
        body = read_file_all(p_stale, &len);
        check(body && has(body, "New") && !has(body, "OLD"),
              "write_report: successful write replaces the stale file");
        free(body);
        {
            KlBuf bad = {0};
            kl_buf_s(&bad, "{\"path\":\"");
            kl_json_escape(&bad, p_html);
            kl_buf_s(&bad, "\",\"title\":\"");
            for (int i = 0; i < 513; i++) kl_buf_c(&bad, 'x');
            kl_buf_s(&bad, "\",\"content\":\"x\"}");
            check(agent_tool_run("write_report", bad.p, &res) == -1 &&
                  has(res, "title is too long (limit 512 bytes)"),
                  "write_report: rejects an overlong title");
            free(res); res = NULL;
            kl_buf_free(&bad);
        }
        {
            KlBuf bad = {0};
            kl_buf_s(&bad, "{\"path\":\"");
            kl_json_escape(&bad, p_html);
            kl_buf_s(&bad, "\",\"title\":\"T\",\"content\":\"x\",\"sources\":[\"");
            for (int i = 0; i < 2049; i++) kl_buf_c(&bad, 's');
            kl_buf_s(&bad, "\"]}");
            check(agent_tool_run("write_report", bad.p, &res) == -1 &&
                  has(res, "source is too long (limit 2048 bytes)"),
                  "write_report: rejects an overlong source");
            free(res); res = NULL;
            kl_buf_free(&bad);
        }
        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"T\",\"content\":\"x\",\"template\":\"poster\"}",
            p_html);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "unknown report template \"poster\""),
              "write_report: rejects an unknown template");
        free(res); res = NULL;
        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"T\",\"content\":\"x\",\"lang\":\"de\"}",
            p_html);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "unsupported lang \"de\""),
              "write_report: rejects an unsupported language");
        free(res); res = NULL;
        char bad_ext[560];
        snprintf(bad_ext, sizeof bad_ext, "%s/out.xlsx", dir);
        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"T\",\"content\":\"x\"}", bad_ext);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "unsupported report format \"xlsx\"") &&
              has(res, "use write_doc"),
              "write_report: rejects spreadsheet formats and points to write_doc");
        free(res); res = NULL;
        unlink(bad_ext);
        char noext[560];
        snprintf(noext, sizeof noext, "%s/noext", dir);
        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"T\",\"content\":\"x\"}", noext);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "cannot infer format"),
              "write_report: rejects a path without a format");
        free(res); res = NULL;
        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"T\",\"content\":\"x\",\"sources\":42}",
            p_html);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "\"sources\" must be a JSON array"),
              "write_report: rejects non-array sources");
        free(res); res = NULL;
        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"T\",\"content\":\"x\","
            "\"sources\":[1,}", p_html);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "\"sources\" is not valid JSON"),
              "write_report: rejects malformed sources JSON");
        free(res); res = NULL;
        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"T\",\"content\":\"x\","
            "\"sources\":[{\"title\":7}]}", p_html);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "source 1 field \"title\" must be a string"),
              "write_report: rejects non-string source fields");
        free(res); res = NULL;
        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"T\",\"content\":\"x\","
            "\"sources\":[\"ok\",5]}", p_html);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "source 2 must be a string or an object"),
              "write_report: rejects invalid source elements");
        free(res); res = NULL;
        snprintf(args, sizeof args,
            "{\"path\":\"%s\",\"title\":\"T\",\"content\":\"x\","
            "\"sources\":[\"  \"]}", p_html);
        check(agent_tool_run("write_report", args, &res) == -1 &&
              has(res, "source 1 is empty"),
              "write_report: rejects an empty source");
        free(res); res = NULL;
        {
            KlBuf many = {0};
            kl_buf_s(&many, "{\"path\":\"");
            kl_json_escape(&many, p_html);
            kl_buf_s(&many, "\",\"title\":\"T\",\"content\":\"x\",\"sources\":[");
            for (int i = 0; i < 101; i++) {
                if (i) kl_buf_c(&many, ',');
                kl_buf_s(&many, "\"s\"");
            }
            kl_buf_s(&many, "]}");
            check(many.p && agent_tool_run("write_report", many.p, &res) == -1 &&
                  has(res, "too many sources (limit 100)"),
                  "write_report: caps the source list at 100");
            free(res); res = NULL;
            kl_buf_free(&many);
        }

        char *sum = agent_tool_summary("write_report",
            "{\"path\":\"out.pdf\",\"title\":\"T\"}");
        check(sum && !strcmp(sum, "write_report(out.pdf, report)"),
              "write_report: summary includes the default template");
        free(sum);
        sum = agent_tool_summary("write_report",
            "{\"path\":\"out.md\",\"template\":\"brief\",\"title\":\"T\"}");
        check(sum && !strcmp(sum, "write_report(out.md, brief)"),
              "write_report: summary includes the chosen template");
        free(sum);
        char *r = agent_tool_resource("write_report",
            "{\"path\":\"out.pdf\",\"title\":\"T\"}");
        check(r && !strcmp(r, "out.pdf"),
              "write_report: policy resource is the path");
        free(r);

        unlink(p_html); unlink(p_docx); unlink(p_pptx); unlink(p_md);
        unlink(p_txt); unlink(p_memo); unlink(p_sum); unlink(p_pdf);
        unlink(p_stale); unlink(noext);
    }

    // ---- built-in local long-term memory ----------------------------------
    {
        char memdir[512], memfile[600], memargs[2048];
        snprintf(memdir, sizeof memdir, "%s/memory", dir);
        snprintf(memfile, sizeof memfile, "%s/memory.jsonl", memdir);
        char *saved_mem = getenv("KEPLER_MEMORY_DIR");
        char *saved_copy = saved_mem ? strdup(saved_mem) : NULL;
        char *saved_embed = getenv("KEPLER_MEMORY_EMBED");
        char *saved_embed_copy = saved_embed ? strdup(saved_embed) : NULL;
        setenv("KEPLER_MEMORY_DIR", memdir, 1);
        setenv("KEPLER_MEMORY_EMBED", "0", 1);
        char *mres = NULL;

        check(agent_tool_run("memory_recall", "{}", &mres) == 0 &&
              has(mres, "(memory is empty)"),
              "memory: empty store recalls empty");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_save", "{\"key\":\"x\"}", &mres) == -1 &&
              has(mres, "needs a non-empty \"content\""),
              "memory: save requires non-empty content");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_save", "{\"content\":\"x\"}", &mres) == -1 &&
              has(mres, "needs a non-empty \"key\""),
              "memory: save requires a non-empty key");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_save",
              "{\"key\":\"k\",\"content\":\"v\",\"ttl\":-5}", &mres) == -1 &&
              has(mres, "ttl must be between 0 and"),
              "memory: negative ttl is rejected");
        free(mres); mres = NULL;
        {
            char longkey[128];
            memset(longkey, 'k', 80);
            longkey[80] = 0;
            snprintf(memargs, sizeof memargs,
                     "{\"key\":\"%s\",\"content\":\"v\"}", longkey);
            check(agent_tool_run("memory_save", memargs, &mres) == -1 &&
                  has(mres, "key is too long (limit 64 bytes)"),
                  "memory: overlong key is rejected");
            free(mres); mres = NULL;
            char *big = malloc(4300);
            if (big) {
                memset(big, 'a', 4200);
                big[4200] = 0;
                char *jargs = kl_asprintf(
                    "{\"key\":\"big\",\"content\":\"%s\"}", big);
                free(big);
                check(jargs && agent_tool_run("memory_save", jargs, &mres) == -1 &&
                      has(mres, "content is too long (limit 4096 bytes)"),
                      "memory: overlong content is rejected");
                free(jargs); free(mres); mres = NULL;
            } else {
                check(0, "memory: overlong content is rejected");
            }
        }

        check(agent_tool_run("memory_save",
              "{\"key\":\"city\",\"content\":\"Москва\"}", &mres) == 0 &&
              has(mres, "saved memory \"global/city\" (v1)"),
              "memory: save stores a first version");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_recall", "{\"query\":\"моск\"}", &mres) == 0 &&
              has(mres, "[global] city (v1, updated ") &&
              has(mres, "Москва"),
              "memory: lexical recall matches Cyrillic case-insensitively");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_save",
              "{\"key\":\"city\",\"content\":\"Казань\",\"tags\":\"travel, user\"}",
              &mres) == 0 &&
              has(mres, "updated memory \"global/city\" (v2"),
              "memory: same scope+key updates and versions the entry");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_recall", "{\"query\":\"city\"}", &mres) == 0 &&
              has(mres, "Казань") && !has(mres, "Москва") &&
              has(mres, "tags: travel, user") && !has(mres, "old (v1"),
              "memory: recall returns current value without old by default");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_recall",
              "{\"query\":\"city\",\"history\":true}", &mres) == 0 &&
              has(mres, "Казань") && has(mres, "old (v1, updated ") &&
              has(mres, "Москва"),
              "memory: history=true shows the previous value");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_save",
              "{\"key\":\"city\",\"scope\":\"project/a\",\"content\":\"Сочи\","
              "\"tags\":\"travel\"}", &mres) == 0,
              "memory: save in another scope");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_save",
              "{\"key\":\"style\",\"content\":\"short answers\\nwith \\\"quotes\\\" and \\\\\"}",
              &mres) == 0,
              "memory: save content with quotes and newlines");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_recall", "{\"query\":\"сочи\"}", &mres) == 0 &&
              has(mres, "[project/a] city") && has(mres, "Сочи"),
              "memory: scopes isolate entries and search crosses scopes");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_recall", "{\"scope\":\"project/a\"}", &mres) == 0 &&
              has(mres, "Сочи") && !has(mres, "Казань") && !has(mres, "style"),
              "memory: scope filter lists only that scope");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_recall", "{\"tag\":\"user\"}", &mres) == 0 &&
              has(mres, "Казань") && !has(mres, "Сочи"),
              "memory: tag filter matches comma-separated tags");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_recall", "{\"query\":\"city\",\"limit\":1}",
              &mres) == 0 &&
              has(mres, "1 of 2 matching memories shown"),
              "memory: limit caps results and reports the remainder");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_recall",
              "{\"query\":\"quotes\\\" and\"}", &mres) == 0 &&
              has(mres, "short answers") &&
              has(mres, "with \"quotes\" and \\"),
              "memory: stored JSON round-trips quotes, newlines and backslash");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_recall", "{\"query\":\"missingterm\"}", &mres) == 0 &&
              has(mres, "(no matching memories)"),
              "memory: unmatched query reports no matching memories");
        free(mres); mres = NULL;

        struct stat mst;
        check(stat(memfile, &mst) == 0 && S_ISREG(mst.st_mode) &&
              (mst.st_mode & 0777) == 0600 &&
              stat(memdir, &mst) == 0 && S_ISDIR(mst.st_mode) &&
              (mst.st_mode & 0777) == 0700,
              "memory: file is 0600 in a 0700 directory");
        size_t mlen = 0;
        char *mdata = read_file_all(memfile, &mlen);
        int mlines = 0;
        if (mdata)
            for (size_t i = 0; i < mlen; i++)
                if (mdata[i] == '\n') mlines++;
        check(mdata && mlines == 3 && has(mdata, "\"version\":2") &&
              has(mdata, "\"prev\":\"Москва\"") &&
              has(mdata, "\\nwith \\\"quotes\\\"") &&
              has(mdata, "\"scope\":\"project/a\""),
              "memory: JSONL keeps one line per entry with old value");
        free(mdata);

        check(agent_tool_run("memory_save",
              "{\"key\":\"weather\",\"content\":\"sunny\",\"ttl\":1}", &mres) == 0 &&
              has(mres, "(v1)"), "memory: save with ttl");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_recall", "{\"query\":\"weather\"}", &mres) == 0 &&
              has(mres, "expires ") && has(mres, "sunny"),
              "memory: ttl entry is visible before expiry");
        free(mres); mres = NULL;
        sleep(2);
        check(agent_tool_run("memory_recall", "{\"query\":\"weather\"}", &mres) == 0 &&
              !has(mres, "sunny") && has(mres, "(no matching memories)"),
              "memory: ttl entry expires and is hidden");
        free(mres); mres = NULL;

        check(agent_tool_run("memory_forget", "{\"key\":\"nope\"}", &mres) == -1 &&
              has(mres, "memory \"global/nope\" not found"),
              "memory: forgetting a missing entry errors");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_forget", "{\"key\":\"style\"}", &mres) == 0 &&
              has(mres, "forgot memory \"global/style\" (v1)"),
              "memory: forget deletes by scope+key");
        free(mres); mres = NULL;
        {
            size_t elen = 0;
            char *edata = read_file_all(memfile, &elen);
            int elines = 0;
            if (edata)
                for (size_t i = 0; i < elen; i++)
                    if (edata[i] == '\n') elines++;
            check(edata && elines == 2 && !has(edata, "\"key\":\"weather\"") &&
                  !has(edata, "\"key\":\"style\""),
                  "memory: next write evicts expired entries from disk");
            free(edata);
        }
        check(agent_tool_run("memory_recall", "{\"query\":\"style\"}", &mres) == 0 &&
              has(mres, "(no matching memories)"),
              "memory: forgotten entry is gone");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_forget",
              "{\"all\":true,\"scope\":\"project/a\"}", &mres) == 0 &&
              has(mres, "forgot 1 memory in scope \"project/a\""),
              "memory: forget all in one scope");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_recall", "{\"scope\":\"global\"}", &mres) == 0 &&
              has(mres, "Казань") && !has(mres, "Сочи"),
              "memory: scope-wide forget leaves other scopes");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_forget", "{\"all\":true}", &mres) == 0 &&
              has(mres, "forgot 1 memory"),
              "memory: forget all clears the store (and expired entries)");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_recall", "{}", &mres) == 0 &&
              has(mres, "(memory is empty)"),
              "memory: store is empty after forget all");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_forget", "{}", &mres) == -1 &&
              has(mres, "needs a non-empty \"key\" (or all=true)"),
              "memory: forget without key or all is rejected");
        free(mres); mres = NULL;

        {
            FILE *mf = fopen(memfile, "wb");
            check(mf != NULL, "memory: open store for malformed fixture");
            if (mf) {
                fputs("{bad json\n", mf);
                fclose(mf);
            }
            check(agent_tool_run("memory_recall", "{}", &mres) == -1 &&
                  has(mres, "memory file is malformed on line 1"),
                  "memory: malformed store reports a concrete error");
            free(mres); mres = NULL;
            check(agent_tool_run("memory_save",
                  "{\"key\":\"k\",\"content\":\"v\"}", &mres) == -1 &&
                  has(mres, "memory file is malformed on line 1"),
                  "memory: save refuses a malformed store");
            free(mres); mres = NULL;
            check(agent_tool_run("memory_forget", "{\"key\":\"k\"}", &mres) == -1 &&
                  has(mres, "memory file is malformed on line 1"),
                  "memory: forget refuses a malformed store");
            free(mres); mres = NULL;
            unlink(memfile);
        }

        check(agent_tool_run("memory_extract", "{\"text\":\"  \"}", &mres) == -1 &&
              has(mres, "needs a non-empty \"text\""),
              "memory extract: empty text is rejected");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_extract",
              "{\"text\":\"Запомни, что я предпочитаю чай. Меня зовут Иван. Как меня зовут?\"}",
              &mres) == 0 &&
              has(mres, "not saved") && has(mres, "fact-") &&
              has(mres, ": я предпочитаю чай (scope global; tags auto; source explicit)") &&
              has(mres, "- user-name: Меня зовут Иван (scope global; tags auto,profile; source name)") &&
              !has(mres, "Как меня зовут"),
              "memory extract: explicit fact, profile rule, question skipped");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_extract",
              "{\"text\":\"remember that my name is Alice\",\"scope\":\"work\",\"tags\":\"custom\"}",
              &mres) == 0 &&
              has(mres, ": my name is Alice (scope work; tags custom; source explicit)") &&
              !has(mres, "user-name"),
              "memory extract: scope/tags are passed through");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_extract",
              "{\"text\":\"my name is Alice\",\"scope\":\"work\",\"tags\":\"custom\"}",
              &mres) == 0 &&
              has(mres, "- user-name: my name is Alice (scope work; tags custom; source name)"),
              "memory extract: profile rule respects explicit scope/tags");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_extract",
              "{\"text\":\"Просто вопрос?\"}", &mres) == 0 &&
              has(mres, "no memory candidates"),
              "memory extract: question yields no candidates");
        free(mres); mres = NULL;
        check(agent_tool_run("memory_recall", "{}", &mres) == 0 &&
              has(mres, "(memory is empty)"),
              "memory extract: never writes to the store");
        free(mres); mres = NULL;
        {
            AgentMemoryCandidate *mc = NULL;
            int mn = 0;
            char *me = NULL;
            check(agent_memory_extract("Я живу в Москве. I prefer green tea.",
                                       NULL, NULL, &mc, &mn, &me) == 0 &&
                  mn == 2 && !strcmp(mc[0].key, "user-location") &&
                  !strcmp(mc[0].tags, "auto,profile") &&
                  !strcmp(mc[1].key, "user-preference"),
                  "memory extract: direct API returns profile candidates");
            free(me);
            agent_memory_candidates_free(mc, mn);
        }

        char *msum = agent_tool_summary("memory_save",
            "{\"scope\":\"project/a\",\"key\":\"city\",\"content\":\"x\"}");
        check(msum && !strcmp(msum, "memory_save(project/a/city)"),
              "memory: summary names scope and key");
        free(msum);
        msum = agent_tool_summary("memory_recall", "{\"query\":\" city \"}");
        check(msum && !strcmp(msum, "memory_recall(\"city\")"),
              "memory: recall summary names the query");
        free(msum);
        msum = agent_tool_summary("memory_forget", "{\"all\":true}");
        check(msum && !strcmp(msum, "memory_forget(all)"),
              "memory: forget summary handles all");
        free(msum);
        char *mr = agent_tool_resource("memory_save",
            "{\"scope\":\"project/a\",\"key\":\"city\",\"content\":\"x\"}");
        check(mr && !strcmp(mr, "project/a/city"),
              "memory: policy resource is scope/key");
        free(mr);
        mr = agent_tool_resource("memory_recall", "{\"query\":\" city \"}");
        check(mr && !strcmp(mr, "city"),
              "memory: recall policy resource is the trimmed query");
        free(mr);
        mr = agent_tool_resource("memory_forget", "{\"all\":true}");
        check(mr && !strcmp(mr, "*"),
              "memory: forget-all policy resource is wildcard");
        free(mr);

        if (saved_copy) setenv("KEPLER_MEMORY_DIR", saved_copy, 1);
        else unsetenv("KEPLER_MEMORY_DIR");
        free(saved_copy);
        if (saved_embed_copy) setenv("KEPLER_MEMORY_EMBED", saved_embed_copy, 1);
        else unsetenv("KEPLER_MEMORY_EMBED");
        free(saved_embed_copy);
        remove_tree(memdir);
    }

    // ---- memory hybrid search with optional embeddings --------------------
    {
        char hroot[] = "/tmp/kepler-mem-embed-XXXXXX";
        char *hr = mkdtemp(hroot);
        check(hr != NULL, "memory hybrid: create temporary directory");
        if (hr) {
            char hmem[PATH_MAX], hvec[PATH_MAX], hbin[PATH_MAX];
            char hempty[PATH_MAX], hcurl[PATH_MAX], hlog[PATH_MAX];
            snprintf(hmem, sizeof hmem, "%s/memory", hr);
            snprintf(hvec, sizeof hvec, "%s/vectors.jsonl", hmem);
            snprintf(hbin, sizeof hbin, "%s/bin", hr);
            snprintf(hempty, sizeof hempty, "%s/empty", hr);
            snprintf(hcurl, sizeof hcurl, "%s/curl", hbin);
            snprintf(hlog, sizeof hlog, "%s/embed.log", hr);
            mkdir(hbin, 0755);
            mkdir(hempty, 0755);
            const char *fcurl =
                "#!/usr/bin/python3\n"
                "import json, os, sys\n"
                "args = sys.argv[1:]\n"
                "def log(line):\n"
                "    p = os.environ.get('KEPLER_EMBED_LOG')\n"
                "    if p:\n"
                "        with open(p, 'a', encoding='utf-8') as f:\n"
                "            f.write(line + '\\n')\n"
                "log('ARGS ' + ' '.join(args))\n"
                "log('ARGV_SECRET_CHECK ' + ('1' if 'secret-token' in ' '.join(args) else '0'))\n"
                "data = None\n"
                "i = 0\n"
                "while i < len(args):\n"
                "    a = args[i]\n"
                "    if a in ('--header', '-H') and i + 1 < len(args):\n"
                "        h = args[i + 1]\n"
                "        if h.startswith('@'):\n"
                "            try:\n"
                "                with open(h[1:], encoding='utf-8') as f:\n"
                "                    h = f.read().strip()\n"
                "            except OSError:\n"
                "                h = '<missing>'\n"
                "        log('HDR ' + h)\n"
                "        i += 2\n"
                "        continue\n"
                "    if a == '--data-binary' and i + 1 < len(args):\n"
                "        b = args[i + 1]\n"
                "        try:\n"
                "            if b.startswith('@'):\n"
                "                with open(b[1:], encoding='utf-8') as f:\n"
                "                    b = f.read()\n"
                "            data = json.loads(b)\n"
                "        except Exception:\n"
                "            sys.exit(9)\n"
                "        i += 2\n"
                "        continue\n"
                "    i += 1\n"
                "if os.environ.get('KEPLER_FAKE_EMBED_FAIL'):\n"
                "    sys.exit(22)\n"
                "if os.environ.get('KEPLER_FAKE_EMBED_BAD'):\n"
                "    sys.stdout.write('{\"data\":[{\"index\":0,\"embedding\":[1,0]}]}')\n"
                "    sys.exit(0)\n"
                "if not data or 'input' not in data:\n"
                "    sys.exit(8)\n"
                "if 'model' in data:\n"
                "    log('MODEL ' + str(data['model']))\n"
                "inp = data['input']\n"
                "if isinstance(inp, str):\n"
                "    inp = [inp]\n"
                "log('INPUTS %d' % len(inp))\n"
                "def vec(t):\n"
                "    s = t.lower()\n"
                "    if s.startswith('query: '):\n"
                "        if 'место' in s or 'жительств' in s or 'живу' in s:\n"
                "            return [1.0, 0.0, 0.0, 0.0]\n"
                "        if 'ед' in s or 'люблю' in s:\n"
                "            return [0.0, 1.0, 0.0, 0.0]\n"
                "        if 'работ' in s or 'професс' in s:\n"
                "            return [0.0, 0.0, 1.0, 0.0]\n"
                "        if 'сочи' in s:\n"
                "            return [0.0, 0.0, 0.0, 1.0]\n"
                "        return [0.5, 0.5, 0.5, 0.5]\n"
                "    if 'квартир' in s:\n"
                "        return [0.8, 0.6, 0.0, 0.0]\n"
                "    if 'казан' in s:\n"
                "        return [1.0, 0.0, 0.0, 0.0]\n"
                "    if 'сочи' in s:\n"
                "        return [0.0, 0.0, 0.0, 1.0]\n"
                "    if 'борщ' in s or 'пельмен' in s:\n"
                "        return [0.0, 1.0, 0.0, 0.0]\n"
                "    if 'инженер' in s:\n"
                "        return [0.0, 0.0, 1.0, 0.0]\n"
                "    return [0.5, 0.5, 0.5, 0.5]\n"
                "out = {'object': 'list', 'data': [\n"
                "    {'object': 'embedding', 'index': i, 'embedding': vec(t)}\n"
                "    for i, t in enumerate(inp)]}\n"
                "sys.stdout.write(json.dumps(out))\n";
            FILE *hf = fopen(hcurl, "wb");
            if (hf) {
                fputs(fcurl, hf);
                fclose(hf);
                chmod(hcurl, 0755);
            }
            check(hf != NULL, "memory hybrid: create fake curl helper");

            char *sv_path = save_env("PATH");
            char *sv_memdir = save_env("KEPLER_MEMORY_DIR");
            char *sv_embed = save_env("KEPLER_MEMORY_EMBED");
            char *sv_url = save_env("KEPLER_EMBED_URL");
            char *sv_model = save_env("KEPLER_EMBED_MODEL");
            char *sv_prefix = save_env("KEPLER_EMBED_PREFIXES");
            char *sv_key = save_env("KEPLER_EMBED_API_KEY");
            char *sv_min = save_env("KEPLER_EMBED_MIN_SIM");
            char *sv_log = save_env("KEPLER_EMBED_LOG");
            char *sv_fail = save_env("KEPLER_FAKE_EMBED_FAIL");
            char *sv_bad = save_env("KEPLER_FAKE_EMBED_BAD");
            char *sv_port = save_env("KEPLER_ENGINE_PORT");

            setenv("PATH", hbin, 1);
            setenv("KEPLER_MEMORY_DIR", hmem, 1);
            setenv("KEPLER_MEMORY_EMBED", "1", 1);
            setenv("KEPLER_EMBED_URL", "http://127.0.0.1:9/v1/embeddings", 1);
            setenv("KEPLER_EMBED_MODEL", "test-embed", 1);
            setenv("KEPLER_EMBED_PREFIXES", "1", 1);
            setenv("KEPLER_EMBED_API_KEY", "secret-token", 1);
            setenv("KEPLER_EMBED_MIN_SIM", "0.75", 1);
            setenv("KEPLER_EMBED_LOG", hlog, 1);
            unsetenv("KEPLER_FAKE_EMBED_FAIL");
            unsetenv("KEPLER_FAKE_EMBED_BAD");
            unsetenv("KEPLER_ENGINE_PORT");

            char *hres = NULL;
            check(agent_tool_run("memory_save",
                  "{\"key\":\"city\",\"content\":\"Живу в Казани\","
                  "\"tags\":\"home\"}", &hres) == 0,
                  "memory hybrid: save city");
            free(hres); hres = NULL;
            check(agent_tool_run("memory_save",
                  "{\"key\":\"food\",\"content\":\"Люблю борщ\","
                  "\"tags\":\"food\"}", &hres) == 0,
                  "memory hybrid: save food");
            free(hres); hres = NULL;
            check(agent_tool_run("memory_save",
                  "{\"key\":\"job\",\"content\":\"Работаю инженером\"}",
                  &hres) == 0, "memory hybrid: save job");
            free(hres); hres = NULL;
            struct stat hst;
            check(lstat(hlog, &hst) != 0,
                  "memory hybrid: saving entries does not call embeddings");

            check(agent_tool_run("memory_recall",
                  "{\"query\":\"место жительства\"}", &hres) == 0 &&
                  has(hres, "[global] city") &&
                  has(hres, "Живу в Казани") &&
                  has(hres, "sim 1.00") &&
                  !has(hres, "борщ") && !has(hres, "инженер"),
                  "memory hybrid: semantic recall finds a non-lexical match");
            free(hres); hres = NULL;
            size_t hlen = 0;
            char *hdata = read_file_all(hlog, &hlen);
            check(hdata && has(hdata, "INPUTS 4") &&
                  has(hdata, "MODEL test-embed") &&
                  has(hdata, "HDR Content-Type: application/json") &&
                  has(hdata, "HDR Authorization: Bearer secret-token") &&
                  has(hdata, "ARGV_SECRET_CHECK 0"),
                  "memory hybrid: request batches query+passages and hides key from argv");
            free(hdata); hdata = NULL;
            size_t vlen = 0;
            char *vdata = read_file_all(hvec, &vlen);
            int vlines = 0;
            if (vdata)
                for (size_t i = 0; i < vlen; i++)
                    if (vdata[i] == '\n') vlines++;
            check(stat(hvec, &hst) == 0 && S_ISREG(hst.st_mode) &&
                  (hst.st_mode & 0777) == 0600 &&
                  stat(hmem, &hst) == 0 && S_ISDIR(hst.st_mode) &&
                  (hst.st_mode & 0777) == 0700,
                  "memory hybrid: vector cache is 0600 in a 0700 directory");
            check(vdata && vlines == 3 && has(vdata, "\"key\":\"city\"") &&
                  has(vdata, "\"dim\":4"),
                  "memory hybrid: vector cache stores one line per entry");
            free(vdata); vdata = NULL;

            unlink(hlog);
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"любимая еда\"}", &hres) == 0 &&
                  has(hres, "[global] food") && has(hres, "sim 1.00") &&
                  !has(hres, "city") && !has(hres, "инженер"),
                  "memory hybrid: semantic recall ranks the closest entry");
            free(hres); hres = NULL;
            hdata = read_file_all(hlog, &hlen);
            check(hdata && has(hdata, "INPUTS 1") &&
                  !has(hdata, "INPUTS 4"),
                  "memory hybrid: cached passage vectors are reused");
            free(hdata); hdata = NULL;

            setenv("KEPLER_EMBED_MIN_SIM", "0.4", 1);
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"погода\",\"limit\":2}", &hres) == 0 &&
                  has(hres, "2 of 3 matching memories shown") &&
                  has(hres, "sim 0.50"),
                  "memory hybrid: configurable similarity threshold includes weaker hits");
            free(hres); hres = NULL;
            setenv("KEPLER_EMBED_MIN_SIM", "0.75", 1);
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"погода\"}", &hres) == 0 &&
                  has(hres, "(no matching memories)"),
                  "memory hybrid: hits below the threshold are rejected");
            free(hres); hres = NULL;

            check(agent_tool_run("memory_save",
                  "{\"key\":\"city\",\"content\":\"Живу в Сочи\","
                  "\"tags\":\"home\"}", &hres) == 0,
                  "memory hybrid: update city content");
            free(hres); hres = NULL;
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"место жительства\"}", &hres) == 0 &&
                  has(hres, "(no matching memories)"),
                  "memory hybrid: changed content invalidates its cached vector");
            free(hres); hres = NULL;
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"сочи\"}", &hres) == 0 &&
                  has(hres, "[global] city") && has(hres, "Сочи") &&
                  has(hres, "sim 1.00") && !has(hres, "борщ"),
                  "memory hybrid: updated passage gets a fresh vector");
            free(hres); hres = NULL;

            check(agent_tool_run("memory_forget",
                  "{\"key\":\"city\"}", &hres) == 0 &&
                  has(hres, "forgot memory \"global/city\""),
                  "memory hybrid: forget city");
            free(hres); hres = NULL;
            vdata = read_file_all(hvec, &vlen);
            vlines = 0;
            if (vdata)
                for (size_t i = 0; i < vlen; i++)
                    if (vdata[i] == '\n') vlines++;
            check(vdata && vlines == 2 && !has(vdata, "\"key\":\"city\""),
                  "memory hybrid: forgetting an entry drops its cached vector");
            free(vdata); vdata = NULL;
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"сочи\"}", &hres) == 0 &&
                  has(hres, "(no matching memories)"),
                  "memory hybrid: forgotten entry is no longer semantically recalled");
            free(hres); hres = NULL;
            check(agent_tool_run("memory_forget", "{\"all\":true}", &hres) == 0 &&
                  has(hres, "forgot 2 memories"),
                  "memory hybrid: forget all entries");
            free(hres); hres = NULL;
            check(stat(hvec, &hst) != 0 && errno == ENOENT,
                  "memory hybrid: forgetting all removes the vector cache file");

            check(agent_tool_run("memory_save",
                  "{\"key\":\"city\",\"content\":\"Живу в Казани\"}",
                  &hres) == 0,
                  "memory hybrid: save city for fallback tests");
            free(hres); hres = NULL;
            check(agent_tool_run("memory_save",
                  "{\"key\":\"food\",\"content\":\"Люблю борщ\"}",
                  &hres) == 0,
                  "memory hybrid: save food for fallback tests");
            free(hres); hres = NULL;

            setenv("KEPLER_FAKE_EMBED_FAIL", "1", 1);
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"Казани\"}", &hres) == 0 &&
                  has(hres, "[global] city") && !has(hres, "sim "),
                  "memory hybrid: embedding failure falls back to lexical recall");
            free(hres); hres = NULL;
            check(stat(hvec, &hst) != 0,
                  "memory hybrid: failed embedding does not write cache");
            unsetenv("KEPLER_FAKE_EMBED_FAIL");

            setenv("KEPLER_FAKE_EMBED_BAD", "1", 1);
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"Казани\"}", &hres) == 0 &&
                  has(hres, "[global] city") && !has(hres, "sim "),
                  "memory hybrid: malformed embedding response falls back cleanly");
            free(hres); hres = NULL;
            unsetenv("KEPLER_FAKE_EMBED_BAD");

            setenv("PATH", hempty, 1);
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"Казани\"}", &hres) == 0 &&
                  has(hres, "[global] city") && !has(hres, "sim "),
                  "memory hybrid: missing curl falls back to lexical recall");
            free(hres); hres = NULL;
            setenv("PATH", hbin, 1);

            unlink(hlog);
            setenv("KEPLER_MEMORY_EMBED", "0", 1);
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"место жительства\"}", &hres) == 0 &&
                  has(hres, "(no matching memories)"),
                  "memory hybrid: KEPLER_MEMORY_EMBED=0 disables semantic hits");
            free(hres); hres = NULL;
            check(lstat(hlog, &hst) != 0,
                  "memory hybrid: disabled embeddings make no network requests");
            setenv("KEPLER_MEMORY_EMBED", "1", 1);

            unsetenv("KEPLER_EMBED_URL");
            unsetenv("KEPLER_EMBED_API_KEY");
            setenv("KEPLER_ENGINE_PORT", "12345", 1);
            unlink(hlog);
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"место жительства\"}", &hres) == 0 &&
                  has(hres, "[global] city") && has(hres, "sim 1.00"),
                  "memory hybrid: KEPLER_ENGINE_PORT discovers the local engine");
            free(hres); hres = NULL;
            hdata = read_file_all(hlog, &hlen);
            check(hdata && has(hdata,
                  "http://127.0.0.1:12345/v1/embeddings"),
                  "memory hybrid: discovered engine URL is used");
            free(hdata); hdata = NULL;

            check(agent_tool_run("memory_save",
                  "{\"key\":\"flat\",\"content\":\"Квартира\"}", &hres) == 0,
                  "memory hybrid: save ranking entry");
            free(hres); hres = NULL;
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"место жительства\"}", &hres) == 0 &&
                  has(hres, "[global] city") && has(hres, "sim 1.00") &&
                  has(hres, "[global] flat") && has(hres, "sim 0.80") &&
                  strstr(hres, "[global] city") < strstr(hres, "[global] flat"),
                  "memory hybrid: semantic hits rank by cosine similarity");
            free(hres); hres = NULL;
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"Живу в Казани\"}", &hres) == 0 &&
                  strstr(hres, "[global] city") &&
                  (!strstr(hres, "[global] flat") ||
                   strstr(hres, "[global] city") < strstr(hres, "[global] flat")),
                  "memory hybrid: lexical matches rank above semantic-only hits");
            free(hres); hres = NULL;

            FILE *hc = fopen(hvec, "wb");
            check(hc && fputs("not-json\n{}\n", hc) >= 0 && fclose(hc) == 0,
                  "memory hybrid: corrupt the vector cache");
            check(agent_tool_run("memory_recall",
                  "{\"query\":\"место жительства\"}", &hres) == 0 &&
                  has(hres, "[global] city") && has(hres, "sim 1.00") &&
                  has(hres, "[global] flat") && has(hres, "sim 0.80"),
                  "memory hybrid: corrupt cache is ignored and rebuilt");
            free(hres); hres = NULL;
            vdata = read_file_all(hvec, &vlen);
            vlines = 0;
            if (vdata)
                for (size_t i = 0; i < vlen; i++)
                    if (vdata[i] == '\n') vlines++;
            check(vdata && vlines == 3 && strncmp(vdata, "{\"scope\":", 9) == 0,
                  "memory hybrid: rebuilt cache is valid JSONL");
            free(vdata); vdata = NULL;

            const char *snap =
                "{\"format\":\"kepler-memory\",\"version\":1,\"entries\":[{"
                "\"key\":\"city\",\"scope\":\"global\",\"content\":\"Живу в "
                "Казани\",\"tags\":\"home\",\"created\":1700000000,"
                "\"updated\":1700000000,\"version\":1,\"expires\":0,"
                "\"prev_updated\":0,\"prev\":\"\"}]}";
            char *imported_out = NULL, *imported_err = NULL;
            check(agent_memory_import(snap, strlen(snap), 1, NULL,
                                      &imported_out, &imported_err) == 0,
                  "memory hybrid: replace import keeps only city");
            free(imported_out); imported_out = NULL;
            free(imported_err); imported_err = NULL;
            vdata = read_file_all(hvec, &vlen);
            vlines = 0;
            if (vdata)
                for (size_t i = 0; i < vlen; i++)
                    if (vdata[i] == '\n') vlines++;
            check(vdata && vlines == 1 && has(vdata, "\"key\":\"city\"") &&
                  !has(vdata, "food") && !has(vdata, "flat"),
                  "memory hybrid: replace import prunes dropped cache entries");
            free(vdata); vdata = NULL;

            restore_env("PATH", sv_path);
            restore_env("KEPLER_MEMORY_DIR", sv_memdir);
            restore_env("KEPLER_MEMORY_EMBED", sv_embed);
            restore_env("KEPLER_EMBED_URL", sv_url);
            restore_env("KEPLER_EMBED_MODEL", sv_model);
            restore_env("KEPLER_EMBED_PREFIXES", sv_prefix);
            restore_env("KEPLER_EMBED_API_KEY", sv_key);
            restore_env("KEPLER_EMBED_MIN_SIM", sv_min);
            restore_env("KEPLER_EMBED_LOG", sv_log);
            restore_env("KEPLER_FAKE_EMBED_FAIL", sv_fail);
            restore_env("KEPLER_FAKE_EMBED_BAD", sv_bad);
            restore_env("KEPLER_ENGINE_PORT", sv_port);
            remove_tree(hr);
        }
    }


    // ---- scheduled local reminders ----------------------------------------
    {
        char scheddir[512], schedfile[600];
        snprintf(scheddir, sizeof scheddir, "%s/schedule", dir);
        snprintf(schedfile, sizeof schedfile, "%s/schedule.jsonl", scheddir);
        char *saved_sch = getenv("KEPLER_SCHEDULE_DIR");
        char *saved_sch_copy = saved_sch ? strdup(saved_sch) : NULL;
        setenv("KEPLER_SCHEDULE_DIR", scheddir, 1);
        char *sres = NULL;
        char sargs[512];

        check(agent_tool_run("schedule_list", "{}", &sres) == 0 &&
              has(sres, "(no scheduled reminders)"),
              "schedule: empty list is explicit");
        free(sres); sres = NULL;

        check(agent_tool_run("schedule_add", "{\"in\":60}", &sres) == -1 &&
              has(sres, "needs a non-empty \"message\""),
              "schedule: add requires a non-empty message");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_add",
              "{\"message\":\"x\",\"title\":\"T\"}", &sres) == -1 &&
              has(sres, "needs \"in\" (seconds from now) or \"at\""),
              "schedule: add requires in or at");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_add",
              "{\"message\":\"x\",\"in\":5,\"at\":1800000000}", &sres) == -1 &&
              has(sres, "needs either \"in\" or \"at\", not both"),
              "schedule: add rejects both in and at");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_add",
              "{\"message\":\"x\",\"in\":\"soon\"}", &sres) == -1 &&
              has(sres, "must be integers"),
              "schedule: add rejects non-integer time fields");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_add",
              "{\"message\":\"x\",\"in\":-1}", &sres) == -1 &&
              has(sres, "\"in\" must be non-negative"),
              "schedule: add rejects negative in");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_add",
              "{\"message\":\"x\",\"at\":0}", &sres) == -1 &&
              has(sres, "\"at\" must be a positive Unix timestamp"),
              "schedule: add rejects non-positive at");
        free(sres); sres = NULL;

        check(agent_tool_run("schedule_add",
              "{\"message\":\"drink water\",\"title\":\" Water \","
              "\"in\":60,\"every\":3600}", &sres) == 0 &&
              has(sres, "scheduled reminder #1 \"Water\"") &&
              has(sres, "repeats every 1h"),
              "schedule: add stores a repeating reminder");
        free(sres); sres = NULL;

        long long at = (long long)time(NULL) + 7200;
        snprintf(sargs, sizeof sargs,
                 "{\"message\":\"call home\",\"at\":%lld}", at);
        check(agent_tool_run("schedule_add", sargs, &sres) == 0 &&
              has(sres, "scheduled reminder #2 \"Reminder\""),
              "schedule: add with at defaults the title");
        free(sres); sres = NULL;

        check(agent_tool_run("schedule_list", "{}", &sres) == 0 &&
              has(sres, "[Water]") && has(sres, "[Reminder]") &&
              has(sres, "every 1h") && has(sres, "drink water") &&
              has(sres, "call home"),
              "schedule: list shows both reminders");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_list", "{\"limit\":1}", &sres) == 0 &&
              has(sres, "(1 of 2 reminders shown; raise limit)"),
              "schedule: list limit reports the remainder");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_list", "{\"history\":true}", &sres) == 0 &&
              has(sres, "reminder history:") &&
              has(sres, "(no reminder history)"),
              "schedule: list history=true includes the empty history");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_list", "{\"limit\":0}", &sres) == -1 &&
              has(sres, "limit must be an integer between 1 and 100"),
              "schedule: list rejects limit 0");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_list", "{\"limit\":101}", &sres) == -1 &&
              has(sres, "between 1 and 100"),
              "schedule: list rejects limit 101");
        free(sres); sres = NULL;

        check(agent_tool_run("schedule_cancel", "{}", &sres) == -1 &&
              has(sres, "needs an \"id\""),
              "schedule: cancel requires an id");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_cancel", "{\"id\":\"x\"}", &sres) == -1 &&
              has(sres, "must be an integer"),
              "schedule: cancel rejects a non-integer id");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_cancel", "{\"id\":99}", &sres) == -1 &&
              has(sres, "no reminder #99"),
              "schedule: cancel reports a missing reminder");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_cancel", "{\"id\":1}", &sres) == 0 &&
              has(sres, "cancelled reminder #1 \"Water\""),
              "schedule: cancel removes the reminder");
        free(sres); sres = NULL;

        struct stat sst;
        check(stat(scheddir, &sst) == 0 && S_ISDIR(sst.st_mode) &&
              (sst.st_mode & 0777) == 0700 &&
              stat(schedfile, &sst) == 0 && S_ISREG(sst.st_mode) &&
              (sst.st_mode & 0777) == 0600,
              "schedule: store is 0600 inside a 0700 directory");

        check(agent_tool_run("schedule_list", "{}", &sres) == 0 &&
              has(sres, "[Reminder]") && !has(sres, "[Water]"),
              "schedule: cancelled reminder disappears from list");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_cancel", "{\"id\":2}", &sres) == 0,
              "schedule: cancel the second reminder");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_list", "{}", &sres) == 0 &&
              has(sres, "(no scheduled reminders)"),
              "schedule: empty list after cancelling all");
        free(sres); sres = NULL;

        check(agent_tool_run("schedule_add",
              "{\"message\":\"x\",\"cron\":\"* * * * *\",\"in\":5}", &sres) == -1 &&
              has(sres, "cannot be combined with \"in\", \"at\" or \"every\""),
              "schedule: add rejects cron combined with in");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_add",
              "{\"message\":\"x\",\"cron\":\"@daily\",\"every\":60}", &sres) == -1 &&
              has(sres, "cannot be combined"),
              "schedule: add rejects cron combined with every");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_add",
              "{\"message\":\"x\",\"cron\":\"\"}", &sres) == -1 &&
              has(sres, "must be a non-empty cron expression"),
              "schedule: add rejects an empty cron expression");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_add",
              "{\"message\":\"x\",\"cron\":\"61 * * * *\"}", &sres) == -1 &&
              has(sres, "invalid cron expression"),
              "schedule: add rejects an invalid cron expression");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_add",
              "{\"message\":\"stand up\",\"title\":\"Ping\","
              "\"cron\":\"*/15 * * * *\"}", &sres) == 0 &&
              has(sres, "scheduled reminder #1 \"Ping\"") &&
              has(sres, "cron \"*/15 * * * *\""),
              "schedule: add stores a cron reminder");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_list", "{}", &sres) == 0 &&
              has(sres, "cron \"*/15 * * * *\"") && has(sres, "[Ping]") &&
              has(sres, "stand up"),
              "schedule: list shows the stored cron expression");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_cancel", "{\"id\":1}", &sres) == 0 &&
              has(sres, "cancelled reminder #1 \"Ping\""),
              "schedule: cancel removes the cron reminder");
        free(sres); sres = NULL;

        char wfile[600];
        snprintf(wfile, sizeof wfile, "%s/watched-agent.txt", dir);
        {
            FILE *wf = fopen(wfile, "wb");
            check(wf != NULL, "schedule: create file for watch tests");
            if (wf) { fputs("one\n", wf); fclose(wf); }
        }
        snprintf(sargs, sizeof sargs,
                 "{\"message\":\"x\",\"watch\":\"%s\",\"in\":5}", wfile);
        check(agent_tool_run("schedule_add", sargs, &sres) == -1 &&
              has(sres, "cannot be combined with \"in\", \"at\", \"every\" "
                        "or \"cron\""),
              "schedule: add rejects watch combined with in");
        free(sres); sres = NULL;
        snprintf(sargs, sizeof sargs,
                 "{\"message\":\"x\",\"watch\":\"%s\",\"cron\":\"@daily\"}",
                 wfile);
        check(agent_tool_run("schedule_add", sargs, &sres) == -1 &&
              has(sres, "cannot be combined"),
              "schedule: add rejects watch combined with cron");
        free(sres); sres = NULL;
        snprintf(sargs, sizeof sargs,
                 "{\"message\":\"x\",\"watch\":\"%s\",\"every\":60}", wfile);
        check(agent_tool_run("schedule_add", sargs, &sres) == -1 &&
              has(sres, "cannot be combined"),
              "schedule: add rejects watch combined with every");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_add",
              "{\"message\":\"x\",\"watch\":\"\"}", &sres) == -1 &&
              has(sres, "needs a non-empty \"watch\" path"),
              "schedule: add rejects an empty watch path");
        free(sres); sres = NULL;
        snprintf(sargs, sizeof sargs,
                 "{\"message\":\"x\",\"watch\":\"%s/nope\"}", dir);
        check(agent_tool_run("schedule_add", sargs, &sres) == -1 &&
              has(sres, "cannot watch"),
              "schedule: add reports a missing watched path");
        free(sres); sres = NULL;
        snprintf(sargs, sizeof sargs,
                 "{\"message\":\"changed\",\"title\":\"Watcher\","
                 "\"watch\":\"%s\"}", wfile);
        check(agent_tool_run("schedule_add", sargs, &sres) == 0 &&
              has(sres, "scheduled reminder #1 \"Watcher\" watching ") &&
              has(sres, wfile),
              "schedule: add stores a file watch reminder");
        free(sres); sres = NULL;
        snprintf(sargs, sizeof sargs, "watch %s [Watcher]", wfile);
        check(agent_tool_run("schedule_list", "{}", &sres) == 0 &&
              has(sres, sargs) && has(sres, "changed"),
              "schedule: list shows the watch path and message");
        free(sres); sres = NULL;
        check(agent_tool_run("schedule_cancel", "{\"id\":1}", &sres) == 0 &&
              has(sres, "cancelled reminder #1 \"Watcher\""),
              "schedule: cancel removes the watch reminder");
        free(sres); sres = NULL;
        unlink(wfile);

        {
            FILE *sf = fopen(schedfile, "wb");
            check(sf != NULL, "schedule: open store for malformed fixture");
            if (sf) {
                fputs("{bad json\n", sf);
                fclose(sf);
            }
            check(agent_tool_run("schedule_list", "{}", &sres) == -1 &&
                  has(sres, "schedule store is malformed on line 1"),
                  "schedule: malformed store reports a concrete error");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_add",
                  "{\"message\":\"x\",\"in\":5}", &sres) == -1 &&
                  has(sres, "schedule store is malformed on line 1"),
                  "schedule: add refuses a malformed store");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_cancel", "{\"id\":1}", &sres) == -1 &&
                  has(sres, "schedule store is malformed on line 1"),
                  "schedule: cancel refuses a malformed store");
            free(sres); sres = NULL;
            unlink(schedfile);
        }

        {   // web-change watches through the tool
            char webbin[512], webcurl[512];
            snprintf(webbin, sizeof webbin, "%s/webbin", dir);
            snprintf(webcurl, sizeof webcurl, "%s/curl", webbin);
            check(mkdir(webbin, 0700) == 0,
                  "schedule: create fake curl directory for web tests");
            const char *fake_curl =
                "#!/bin/sh\n"
                "out=\"\"\n"
                "while [ $# -gt 0 ]; do\n"
                "  case \"$1\" in\n"
                "    --output) out=\"$2\"; shift 2 ;;\n"
                "    *) shift ;;\n"
                "  esac\n"
                "done\n"
                "if [ \"$KEPLER_WEB_FAIL\" = \"1\" ]; then\n"
                "  echo 'curl: (7) Failed to connect' >&2\n"
                "  exit 7\n"
                "fi\n"
                "printf '%s' \"$KEPLER_WEB_CONTENT\" > \"$out\"\n"
                "printf '200\\ttext/html\\t\\n'\n";
            FILE *cf = fopen(webcurl, "w");
            int cok = cf != NULL;
            if (cf) { fputs(fake_curl, cf); fclose(cf); }
            if (cok) cok = chmod(webcurl, 0755) == 0;
            check(cok, "schedule: install fake curl for web tests");

            const char *old_path = getenv("PATH");
            char *saved_path = old_path ? strdup(old_path) : NULL;
            const char *old_wcont = getenv("KEPLER_WEB_CONTENT");
            char *saved_wcont = old_wcont ? strdup(old_wcont) : NULL;
            const char *old_wcache = getenv("KEPLER_WEB_CACHE");
            char *saved_wcache = old_wcache ? strdup(old_wcache) : NULL;
            const char *old_wfail = getenv("KEPLER_WEB_FAIL");
            char *saved_wfail = old_wfail ? strdup(old_wfail) : NULL;
            const char *weburl = "http://93.184.216.34/feed";
            setenv("KEPLER_WEB_CACHE", "0", 1);
            setenv("KEPLER_WEB_CONTENT",
                   "<html><head><title>Feed</title></head>"
                   "<body>one</body></html>", 1);
            unsetenv("KEPLER_WEB_FAIL");
            setenv("PATH", webbin, 1);

            snprintf(sargs, sizeof sargs,
                     "{\"message\":\"x\",\"web\":\"%s\",\"in\":5}", weburl);
            check(agent_tool_run("schedule_add", sargs, &sres) == -1 &&
                  has(sres, "cannot be combined with \"in\", \"at\", \"every\" "
                            "or \"cron\""),
                  "schedule: add rejects web combined with in");
            free(sres); sres = NULL;
            snprintf(sargs, sizeof sargs,
                     "{\"message\":\"x\",\"web\":\"%s\",\"cron\":\"@daily\"}",
                     weburl);
            check(agent_tool_run("schedule_add", sargs, &sres) == -1 &&
                  has(sres, "cannot be combined"),
                  "schedule: add rejects web combined with cron");
            free(sres); sres = NULL;
            snprintf(sargs, sizeof sargs,
                     "{\"message\":\"x\",\"web\":\"%s\",\"every\":60}",
                     weburl);
            check(agent_tool_run("schedule_add", sargs, &sres) == -1 &&
                  has(sres, "cannot be combined"),
                  "schedule: add rejects web combined with every");
            free(sres); sres = NULL;
            snprintf(sargs, sizeof sargs,
                     "{\"message\":\"x\",\"web\":\"%s\",\"watch\":\"%s\"}",
                     weburl, scheddir);
            check(agent_tool_run("schedule_add", sargs, &sres) == -1 &&
                  has(sres, "cannot be combined with \"web\""),
                  "schedule: add rejects web combined with watch");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_add",
                  "{\"message\":\"x\",\"web\":\"\"}", &sres) == -1 &&
                  has(sres, "needs a non-empty \"web\" URL"),
                  "schedule: add rejects an empty web URL");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_add",
                  "{\"message\":\"x\",\"web\":\"ftp://93.184.216.34/x\"}",
                  &sres) == -1 &&
                  has(sres, "valid http:// or https:// URL"),
                  "schedule: add rejects a non-http web URL");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_add",
                  "{\"message\":\"x\",\"web\":\"example.com/feed\"}",
                  &sres) == -1 &&
                  has(sres, "valid http:// or https:// URL"),
                  "schedule: add rejects a web URL without a scheme");
            free(sres); sres = NULL;
            setenv("KEPLER_WEB_FAIL", "1", 1);
            snprintf(sargs, sizeof sargs,
                     "{\"message\":\"x\",\"web\":\"%s\"}", weburl);
            check(agent_tool_run("schedule_add", sargs, &sres) == -1 &&
                  has(sres, "cannot watch URL") &&
                  has(sres, "Failed to connect"),
                  "schedule: add reports a failed initial web fetch");
            free(sres); sres = NULL;
            unsetenv("KEPLER_WEB_FAIL");

            snprintf(sargs, sizeof sargs,
                     "{\"message\":\"watch page\",\"title\":\"Site\","
                     "\"web\":\"%s\"}", weburl);
            check(agent_tool_run("schedule_add", sargs, &sres) == 0 &&
                  has(sres, "scheduled reminder #1 \"Site\" monitoring ") &&
                  has(sres, weburl),
                  "schedule: add stores a web page reminder");
            free(sres); sres = NULL;
            snprintf(sargs, sizeof sargs, "web %s [Site]", weburl);
            check(agent_tool_run("schedule_list", "{}", &sres) == 0 &&
                  has(sres, sargs) && has(sres, "watch page"),
                  "schedule: list shows the web URL and message");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_cancel", "{\"id\":1}", &sres) == 0 &&
                  has(sres, "cancelled reminder #1 \"Site\""),
                  "schedule: cancel removes the web reminder");
            free(sres); sres = NULL;

            if (saved_path) setenv("PATH", saved_path, 1);
            else unsetenv("PATH");
            if (saved_wcont) setenv("KEPLER_WEB_CONTENT", saved_wcont, 1);
            else unsetenv("KEPLER_WEB_CONTENT");
            if (saved_wcache) setenv("KEPLER_WEB_CACHE", saved_wcache, 1);
            else unsetenv("KEPLER_WEB_CACHE");
            if (saved_wfail) setenv("KEPLER_WEB_FAIL", saved_wfail, 1);
            else unsetenv("KEPLER_WEB_FAIL");
            free(saved_path); free(saved_wcont);
            free(saved_wcache); free(saved_wfail);
        }

        {   // system event triggers through the tool
            char evsys[600], evclass[600], evps[600], evac[600], evpath[600];
            snprintf(evsys, sizeof evsys, "%s/evsys", dir);
            snprintf(evclass, sizeof evclass, "%s/class", evsys);
            snprintf(evps, sizeof evps, "%s/power_supply", evclass);
            snprintf(evac, sizeof evac, "%s/AC0", evps);
            check(mkdir(evsys, 0755) == 0 && mkdir(evclass, 0755) == 0 &&
                  mkdir(evps, 0755) == 0 && mkdir(evac, 0755) == 0,
                  "schedule: create fake sysfs for event tests");
            snprintf(evpath, sizeof evpath, "%s/type", evac);
            FILE *ef = fopen(evpath, "wb");
            check(ef != NULL, "schedule: create fake AC type");
            if (ef) { fputs("Mains\n", ef); fclose(ef); }
            snprintf(evpath, sizeof evpath, "%s/online", evac);
            ef = fopen(evpath, "wb");
            check(ef != NULL, "schedule: create fake AC online state");
            if (ef) { fputs("1\n", ef); fclose(ef); }
            const char *old_sysfs = getenv("KEPLER_SYSFS_ROOT");
            char *saved_sysfs = old_sysfs ? strdup(old_sysfs) : NULL;
            setenv("KEPLER_SYSFS_ROOT", evsys, 1);

            check(agent_tool_run("schedule_add",
                  "{\"message\":\"x\",\"event\":\"power:ac\",\"in\":5}",
                  &sres) == -1 &&
                  has(sres, "\"event\" cannot be combined with") &&
                  has(sres, "\"watch\" or \"web\""),
                  "schedule: add rejects event combined with in");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_add",
                  "{\"message\":\"x\",\"event\":\"power:ac\","
                  "\"cron\":\"@daily\"}", &sres) == -1 &&
                  has(sres, "\"event\" cannot be combined"),
                  "schedule: add rejects event combined with cron");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_add",
                  "{\"message\":\"x\",\"event\":\"power:ac\",\"every\":60}",
                  &sres) == -1 &&
                  has(sres, "\"event\" cannot be combined"),
                  "schedule: add rejects event combined with every");
            free(sres); sres = NULL;
            snprintf(sargs, sizeof sargs,
                     "{\"message\":\"x\",\"event\":\"power:ac\","
                     "\"watch\":\"%s\"}", scheddir);
            check(agent_tool_run("schedule_add", sargs, &sres) == -1 &&
                  has(sres, "\"event\" cannot be combined"),
                  "schedule: add rejects event combined with watch");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_add",
                  "{\"message\":\"x\",\"event\":\"\"}", &sres) == -1 &&
                  has(sres, "must be a non-empty event source"),
                  "schedule: add rejects an empty event source");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_add",
                  "{\"message\":\"x\",\"event\":\"bogus:x\"}", &sres) == -1 &&
                  has(sres, "invalid event source") &&
                  has(sres, "expected proc:NAME, power:ac or net:IFACE"),
                  "schedule: add rejects an invalid event source");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_add",
                  "{\"message\":\"x\",\"event\":\"net:eth-missing9\"}",
                  &sres) == -1 &&
                  has(sres, "cannot watch event net:eth-missing9"),
                  "schedule: add reports an unavailable event source");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_add",
                  "{\"message\":\"plugged\",\"title\":\"Power\","
                  "\"event\":\"power:ac\"}", &sres) == 0 &&
                  has(sres, "scheduled reminder #1 \"Power\" watching event "
                            "power:ac"),
                  "schedule: add stores an event trigger");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_list", "{}", &sres) == 0 &&
                  has(sres, "event power:ac [Power]") &&
                  has(sres, "plugged"),
                  "schedule: list shows the event source and message");
            free(sres); sres = NULL;
            check(agent_tool_run("schedule_cancel", "{\"id\":1}", &sres) == 0 &&
                  has(sres, "cancelled reminder #1 \"Power\""),
                  "schedule: cancel removes the event reminder");
            free(sres); sres = NULL;

            if (saved_sysfs) setenv("KEPLER_SYSFS_ROOT", saved_sysfs, 1);
            else unsetenv("KEPLER_SYSFS_ROOT");
            free(saved_sysfs);
        }

        char *ssum = agent_tool_summary("schedule_add",
            "{\"title\":\"Tea\\nTime\",\"message\":\"x\",\"in\":5,"
            "\"every\":10}");
        check(ssum && !strcmp(ssum, "schedule_add(Tea Time, in 5s, every 10s)"),
              "schedule: add summary names title, time and repeat");
        free(ssum);
        ssum = agent_tool_summary("schedule_add",
            "{\"message\":\"x\",\"at\":1800000000}");
        check(ssum && !strcmp(ssum, "schedule_add(Reminder, at 1800000000)"),
              "schedule: add summary defaults the title");
        free(ssum);
        ssum = agent_tool_summary("schedule_add",
            "{\"title\":\"Daily\",\"message\":\"x\","
            "\"cron\":\"*/15 * * * *\"}");
        check(ssum && !strcmp(ssum, "schedule_add(Daily, cron */15 * * * *)"),
              "schedule: add summary names the cron expression");
        free(ssum);
        ssum = agent_tool_summary("schedule_add",
            "{\"message\":\"x\",\"cron\":\"@daily\"}");
        check(ssum && !strcmp(ssum, "schedule_add(Reminder, cron @daily)"),
              "schedule: cron summary defaults the title");
        free(ssum);
        ssum = agent_tool_summary("schedule_add",
            "{\"title\":\"Watcher\",\"message\":\"x\",\"watch\":\"/tmp/a b\"}");
        check(ssum && !strcmp(ssum, "schedule_add(Watcher, watch /tmp/a b)"),
              "schedule: add summary names the watched path");
        free(ssum);
        ssum = agent_tool_summary("schedule_add",
            "{\"message\":\"x\",\"watch\":\"/tmp/a\"}");
        check(ssum && !strcmp(ssum, "schedule_add(Reminder, watch /tmp/a)"),
              "schedule: watch summary defaults the title");
        free(ssum);
        ssum = agent_tool_summary("schedule_add",
            "{\"title\":\"Feed\",\"message\":\"x\","
            "\"web\":\"http://93.184.216.34/feed\"}");
        check(ssum && !strcmp(ssum, "schedule_add(Feed, web "
                                    "http://93.184.216.34/feed)"),
              "schedule: add summary names the web URL");
        free(ssum);
        ssum = agent_tool_summary("schedule_add",
            "{\"message\":\"x\",\"web\":\"http://93.184.216.34/feed\"}");
        check(ssum && !strcmp(ssum, "schedule_add(Reminder, web "
                                    "http://93.184.216.34/feed)"),
              "schedule: web summary defaults the title");
        free(ssum);
        ssum = agent_tool_summary("schedule_add",
            "{\"title\":\"Link\",\"message\":\"x\",\"event\":\"net:eth0\"}");
        check(ssum && !strcmp(ssum, "schedule_add(Link, event net:eth0)"),
              "schedule: add summary names the event source");
        free(ssum);
        ssum = agent_tool_summary("schedule_add",
            "{\"message\":\"x\",\"event\":\"power:ac\"}");
        check(ssum && !strcmp(ssum, "schedule_add(Reminder, event power:ac)"),
              "schedule: event summary defaults the title");
        free(ssum);
        ssum = agent_tool_summary("schedule_list",
            "{\"limit\":5,\"history\":true}");
        check(ssum && !strcmp(ssum, "schedule_list(limit 5, history)"),
              "schedule: list summary includes limit and history");
        free(ssum);
        ssum = agent_tool_summary("schedule_list", "{}");
        check(ssum && !strcmp(ssum, "schedule_list()"),
              "schedule: list summary with defaults");
        free(ssum);
        ssum = agent_tool_summary("schedule_cancel", "{\"id\":7}");
        check(ssum && !strcmp(ssum, "schedule_cancel(#7)"),
              "schedule: cancel summary names the id");
        free(ssum);

        char *sr = agent_tool_resource("schedule_add",
            "{\"title\":\" Tea \",\"message\":\"x\",\"in\":5}");
        check(sr && !strcmp(sr, "Tea"),
              "schedule: add policy resource is the title");
        free(sr);
        sr = agent_tool_resource("schedule_add",
            "{\"message\":\"x\",\"in\":5}");
        check(sr && !strcmp(sr, "Reminder"),
              "schedule: add default policy resource is Reminder");
        free(sr);
        sr = agent_tool_resource("schedule_list", "{}");
        check(sr && !strcmp(sr, "schedule"),
              "schedule: list policy resource is schedule");
        free(sr);
        sr = agent_tool_resource("schedule_cancel", "{\"id\":7}");
        check(sr && !strcmp(sr, "id:7"),
              "schedule: cancel policy resource is id:N");
        free(sr);

        if (saved_sch_copy) setenv("KEPLER_SCHEDULE_DIR", saved_sch_copy, 1);
        else unsetenv("KEPLER_SCHEDULE_DIR");
        free(saved_sch_copy);
        remove_tree(scheddir);
    }

    {   // queue tools: list/add/cancel schema, validation, summary, resource
        char qdir[PATH_MAX];
        snprintf(qdir, sizeof qdir, "%s/queue", dir);
        char *saved_q = getenv("KEPLER_QUEUE_DIR");
        saved_q = saved_q ? strdup(saved_q) : NULL;
        setenv("KEPLER_QUEUE_DIR", qdir, 1);
        char *qres = NULL;

        check(agent_tool_run("queue_list", "{}", &qres) == 0 && qres &&
              has(qres, "(no queued tasks)"),
              "queue: list on empty queue prints placeholder");
        free(qres); qres = NULL;

        check(agent_tool_run("queue_add", "{}", &qres) == -1 && qres &&
              has(qres, "needs a non-empty \"prompt\""),
              "queue: add requires a prompt");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_add",
              "{\"prompt\":\"x\",\"mode\":\"chat\"}", &qres) == -1 && qres &&
              has(qres, "mode must be agent or plan"),
              "queue: add rejects unknown mode");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_add",
              "{\"prompt\":\"x\",\"max_steps\":0}", &qres) == -1 && qres &&
              has(qres, "\"max_steps\" must be between 1 and 100"),
              "queue: add rejects out-of-range max_steps");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_add",
              "{\"prompt\":\"x\",\"max_steps\":\"bad\"}", &qres) == -1 &&
              qres && has(qres, "\"max_steps\" must be between 1 and 100"),
              "queue: add rejects non-integer max_steps");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_add",
              "{\"prompt\":\"x\",\"attempts\":21}", &qres) == -1 && qres &&
              has(qres, "\"attempts\" must be between 1 and 20"),
              "queue: add rejects out-of-range attempts");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_add",
              "{\"prompt\":\"x\",\"timeout\":0}", &qres) == -1 && qres &&
              has(qres, "\"timeout\" must be between 1 and 86400"),
              "queue: add rejects out-of-range timeout");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_add",
              "{\"prompt\":\"x\",\"in\":5,\"at\":1800000000}", &qres) == -1 &&
              qres && has(qres, "needs either \"in\" or \"at\""),
              "queue: add rejects in together with at");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_add",
              "{\"prompt\":\"x\",\"policy\":\"read_file * allow\"}", &qres) == -1 &&
              qres && has(qres, "\"policy\" must be a JSON array"),
              "queue: add rejects non-array policy");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_add",
              "{\"prompt\":\"x\",\"policy\":[\"read_file * maybe\"]}",
              &qres) == -1 && qres &&
              has(qres, "invalid agent policy rule #1"),
              "queue: add rejects malformed policy rule");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_add",
              "{\"prompt\":\"x\",\"ctx\":-1}", &qres) == -1 && qres &&
              has(qres, "\"ctx\" must be between 0 and"),
              "queue: add rejects negative ctx");
        free(qres); qres = NULL;

        char qargs[1024];
        snprintf(qargs, sizeof qargs,
                 "{\"prompt\":\"Plan\\nwork\",\"mode\":\"plan\","
                 "\"max_steps\":7,"
                 "\"policy\":[\"read_file * allow\","
                 "\"run_command * deny\"],"
                 "\"allow_tools\":true,\"auto\":true,"
                 "\"model\":\"/tmp/q.gguf\",\"ctx\":8192,\"npred\":64,"
                 "\"in\":60,\"attempts\":2,\"timeout\":45}");
        check(agent_tool_run("queue_add", qargs, &qres) == 0 && qres &&
              has(qres, "queued task #1 for") &&
              has(qres, "2 attempts, 45s timeout") &&
              has(qres, "agent[plan] Plan work"),
              "queue: add stores agent task with options and label");
        free(qres); qres = NULL;

        check(agent_tool_run("queue_list", "{}", &qres) == 0 && qres &&
              has(qres, "#1 pending 0/2 due") &&
              has(qres, "timeout 45s: agent[plan] Plan work"),
              "queue: list shows pending agent task and label");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_list", "{\"status\":\"pending\"}",
              &qres) == 0 && qres && has(qres, "#1 pending"),
              "queue: list filters by status");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_list", "{\"status\":\"done\"}",
              &qres) == 0 && qres && has(qres, "(no queued tasks)"),
              "queue: list with non-matching status is empty");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_list", "{\"limit\":0}", &qres) == -1 &&
              qres && has(qres, "\"limit\" must be an integer between 1 and 500"),
              "queue: list rejects zero limit");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_list", "{\"limit\":501}", &qres) == -1 &&
              qres && has(qres, "\"limit\" must be an integer between 1 and 500"),
              "queue: list rejects limit above 500");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_list", "{\"status\":\"wat\"}",
              &qres) == -1 && qres &&
              has(qres, "unknown task status filter"),
              "queue: list rejects unknown status filter");
        free(qres); qres = NULL;

        check(agent_tool_run("queue_cancel", "{}", &qres) == -1 && qres &&
              has(qres, "needs an \"id\""),
              "queue: cancel requires an id");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_cancel", "{\"id\":\"x\"}", &qres) == -1 &&
              qres && has(qres, "\"id\" must be an integer"),
              "queue: cancel rejects non-integer id");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_cancel", "{\"id\":0}", &qres) == -1 &&
              qres && has(qres, "\"id\" must be a positive integer"),
              "queue: cancel rejects non-positive id");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_cancel", "{\"id\":99}", &qres) == -1 &&
              qres && has(qres, "no queued task #99"),
              "queue: cancel reports missing task");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_cancel", "{\"id\":1}", &qres) == 0 &&
              qres && has(qres, "cancelled task #1"),
              "queue: cancel removes stored task");
        free(qres); qres = NULL;
        check(agent_tool_run("queue_list", "{}", &qres) == 0 && qres &&
              has(qres, "(no queued tasks)"),
              "queue: list reflects cancellation");
        free(qres); qres = NULL;

        char *qsum = agent_tool_summary("queue_list",
            "{\"limit\":5,\"status\":\"pending\"}");
        check(qsum && !strcmp(qsum, "queue_list(limit 5, status pending)"),
              "queue: list summary includes limit and status");
        free(qsum);
        qsum = agent_tool_summary("queue_list", "{\"status\":\"failed\"}");
        check(qsum && !strcmp(qsum, "queue_list(status failed)"),
              "queue: list summary includes status alone");
        free(qsum);
        qsum = agent_tool_summary("queue_list", "{}");
        check(qsum && !strcmp(qsum, "queue_list()"),
              "queue: list summary with defaults");
        free(qsum);
        qsum = agent_tool_summary("queue_add",
            "{\"mode\":\"plan\",\"prompt\":\"Inspect\\nfiles\"}");
        check(qsum && !strcmp(qsum, "queue_add(plan, \"Inspect files\")"),
              "queue: add summary names mode and one-line prompt");
        free(qsum);
        qsum = agent_tool_summary("queue_add", "{\"prompt\":\"do it\"}");
        check(qsum && !strcmp(qsum, "queue_add(agent, \"do it\")"),
              "queue: add summary defaults to agent mode");
        free(qsum);
        qsum = agent_tool_summary("queue_cancel", "{\"id\":7}");
        check(qsum && !strcmp(qsum, "queue_cancel(#7)"),
              "queue: cancel summary names the id");
        free(qsum);

        char *qr = agent_tool_resource("queue_list", "{}");
        check(qr && !strcmp(qr, "queue"),
              "queue: list policy resource is queue");
        free(qr);
        qr = agent_tool_resource("queue_add", "{\"prompt\":\"x\"}");
        check(qr && !strcmp(qr, "queue"),
              "queue: add policy resource is queue");
        free(qr);
        qr = agent_tool_resource("queue_cancel", "{\"id\":7}");
        check(qr && !strcmp(qr, "id:7"),
              "queue: cancel policy resource is id:N");
        free(qr);

        if (saved_q) setenv("KEPLER_QUEUE_DIR", saved_q, 1);
        else unsetenv("KEPLER_QUEUE_DIR");
        free(saved_q);
        remove_tree(qdir);
    }

    unlink(report); unlink(cyr);
    unlink(file); unlink(bin); unlink(created); rmdir(sub); rmdir(spaced); rmdir(dir);
    printf("\nagent tools: %s (%d failures)\n", failures ? "FAILED" : "all checks passed", failures);
    return failures ? 1 : 0;
}
