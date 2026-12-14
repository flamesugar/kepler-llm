// manifest.c — flat JSON object reader for per-model kepler.json files.
//
// The engine is deliberately dependency-free in the working path, so this is
// not a general JSON library: it collects the scalar members of the top-level
// object, skips nested objects/arrays, and rejects a malformed file instead of
// guessing. A manifest that cannot be parsed must be an error, otherwise a
// typo silently falls back to the built-in names and the model "works" while
// ignoring its own description.
#include "manifest.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- scanner --------------------------------------------------------------

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static int hex4(const char *p, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

static int put_utf8(char *out, size_t cap, size_t *n, unsigned cp) {
    if (cp < 0x80) {
        if (*n + 1 >= cap) return -1;
        out[(*n)++] = (char)cp;
    } else if (cp < 0x800) {
        if (*n + 2 >= cap) return -1;
        out[(*n)++] = (char)(0xC0 | (cp >> 6));
        out[(*n)++] = (char)(0x80 | (cp & 0x3F));
    } else {
        if (*n + 3 >= cap) return -1;
        out[(*n)++] = (char)(0xE0 | (cp >> 12));
        out[(*n)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[(*n)++] = (char)(0x80 | (cp & 0x3F));
    }
    return 0;
}

// Reads a string into out (if non-NULL) and returns the position after the
// closing quote, or NULL on error.
static const char *scan_string(const char *p, const char *end, char *out,
                               size_t cap, size_t *outn) {
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        unsigned ch = (unsigned char)*p++;
        if (ch == '\\') {
            if (p >= end) return NULL;
            char e = *p++;
            switch (e) {
            case '"': ch = '"'; break;
            case '\\': ch = '\\'; break;
            case '/': ch = '/'; break;
            case 'b': ch = '\b'; break;
            case 'f': ch = '\f'; break;
            case 'n': ch = '\n'; break;
            case 'r': ch = '\r'; break;
            case 't': ch = '\t'; break;
            case 'u': {
                unsigned cp;
                if (p + 4 > end || hex4(p, &cp)) return NULL;
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end &&
                    p[0] == '\\' && p[1] == 'u') {
                    unsigned lo;
                    if (!hex4(p + 2, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        p += 6;
                    }
                }
                if (out && put_utf8(out, cap, &n, cp)) return NULL;
                continue;
            }
            default: return NULL;
            }
        }
        if (out) {
            if (n + 1 >= cap) return NULL;
            out[n++] = (char)ch;
        }
    }
    if (p >= end) return NULL;
    if (out) out[n] = 0;
    if (outn) *outn = n;
    return p + 1;
}

static int is_scalar_start(char c) {
    return c == '"' || c == '-' || (c >= '0' && c <= '9') ||
           c == 't' || c == 'f' || c == 'n';
}

// Skips any value (scalar or nested) and returns the position after it.
static const char *skip_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return scan_string(p, end, NULL, 0, NULL);
    if (*p == '{' || *p == '[') {
        int depth = 0;
        while (p < end) {
            if (*p == '"') { p = scan_string(p, end, NULL, 0, NULL); if (!p) return NULL; continue; }
            if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') { depth--; if (!depth) return p + 1; }
            p++;
        }
        return NULL;
    }
    const char *q = p;
    while (q < end && *q != ',' && *q != '}' && *q != ']' &&
           *q != ' ' && *q != '\n' && *q != '\r' && *q != '\t') q++;
    if (q == p) return NULL;      // '}' or ',' where a value was expected
    char c = *p;
    if (!(c == '-' || (c >= '0' && c <= '9') ||
          c == 't' || c == 'f' || c == 'n')) return NULL;
    return q;
}

static char *dup_range(const char *s, size_t n) {
    char *r = malloc(n + 1);
    if (!r) return NULL;
    memcpy(r, s, n);
    r[n] = 0;
    return r;
}

static int add(KeplerManifest *m, char *key, char *val) {
    if (m->n == m->cap) {
        int cap = m->cap ? m->cap * 2 : 16;
        char **k = realloc(m->key, (size_t)cap * sizeof *k);
        if (!k) return -1;
        m->key = k;
        char **v = realloc(m->val, (size_t)cap * sizeof *v);
        if (!v) return -1;
        m->val = v;
        m->cap = cap;
    }
    m->key[m->n] = key;
    m->val[m->n] = val;
    m->n++;
    return 0;
}

int manifest_load(KeplerManifest *m, const char *path, char *err, size_t cap) {
    memset(m, 0, sizeof *m);
    FILE *f = fopen(path, "r");
    if (!f) return 1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz < 0 || sz > (long)(4 << 20)) {
        fclose(f);
        snprintf(err, cap, "manifest: %s is not a small text file", path);
        return -1;
    }
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); snprintf(err, cap, "manifest: out of memory"); return -1; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = 0;

    const char *p = buf, *end = buf + got;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') {
        free(buf);
        snprintf(err, cap, "manifest: %s: expected a JSON object", path);
        return -1;
    }
    p++;
    int after_comma = 0;
    for (;;) {
        p = skip_ws(p, end);
        if (p >= end) goto bad;
        if (*p == '}') {
            if (after_comma) goto bad;   // trailing comma
            p++;
            break;
        }
        char key[96];
        size_t kn = 0;
        p = scan_string(p, end, key, sizeof key, &kn);
        if (!p) goto bad;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') goto bad;
        p = skip_ws(p + 1, end);
        if (p >= end) goto bad;
        if (is_scalar_start(*p)) {
            char val[512];
            size_t vn = 0;
            const char *after;
            if (*p == '"') {
                after = scan_string(p, end, val, sizeof val, &vn);
            } else {
                const char *q = p;
                while (q < end && *q != ',' && *q != '}' &&
                       *q != ' ' && *q != '\n' && *q != '\r' && *q != '\t') q++;
                vn = (size_t)(q - p);
                if (vn >= sizeof val) goto bad;
                memcpy(val, p, vn);
                val[vn] = 0;
                after = q;
            }
            if (!after) goto bad;
            char *k = dup_range(key, kn), *v = dup_range(val, vn);
            if (!k || !v || add(m, k, v)) { free(k); free(v); goto bad; }
            p = after;
        } else {
            p = skip_value(p, end);
            if (!p) goto bad;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') { p++; after_comma = 1; continue; }
        if (p < end && *p == '}') { p++; break; }
        goto bad;
    }
    free(buf);
    return 0;
bad:
    free(buf);
    manifest_free(m);
    snprintf(err, cap, "manifest: %s: malformed JSON (only a flat object is read)",
             path);
    return -1;
}

const char *manifest_get(const KeplerManifest *m, const char *key) {
    if (!m || !key) return NULL;
    for (int i = 0; i < m->n; i++)
        if (!strcmp(m->key[i], key)) return m->val[i];
    return NULL;
}

int manifest_int(const KeplerManifest *m, const char *key, int def) {
    const char *v = manifest_get(m, key);
    if (!v || !*v) return def;
    char *end = NULL;
    long x = strtol(v, &end, 10);
    if (end == v || *end) return def;
    return (int)x;
}

void manifest_free(KeplerManifest *m) {
    if (!m) return;
    for (int i = 0; i < m->n; i++) {
        free(m->key[i]);
        free(m->val[i]);
    }
    free(m->key);
    free(m->val);
    memset(m, 0, sizeof *m);
}
