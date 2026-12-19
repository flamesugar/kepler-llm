// kl_json.h — tiny span-based JSON reader shared by remote.c and mcp.c.
//
// Header-only static inline on purpose: remote.c is in libkepler, mcp.c is
// frontend-only, and both should use the same parser without a new link
// dependency. `KlJsonCur` is always a subrange of the original message.
#ifndef KLLM_KL_JSON_H
#define KLLM_KL_JSON_H

#include "kl_util.h"

typedef struct { const char *p, *e; } KlJsonCur;

static inline void kl_json_ws(KlJsonCur *c) {
    while (c->p < c->e && (*c->p == ' ' || *c->p == '\t' ||
                           *c->p == '\n' || *c->p == '\r')) c->p++;
}

static inline int kl_json_skip(const char *p, const char *e,
                               const char **out, int depth) {
    if (depth > 64) return -1;
    KlJsonCur c = { p, e };
    kl_json_ws(&c);
    if (c.p >= c.e) return -1;
    if (*c.p == '"') {
        c.p++;
        while (c.p < c.e && *c.p != '"') {
            if (*c.p == '\\') { c.p++; if (c.p >= c.e) return -1; }
            c.p++;
        }
        if (c.p >= c.e) return -1;
        c.p++;
        *out = c.p;
        return 0;
    }
    if (*c.p == '{' || *c.p == '[') {
        char open = *c.p, close = open == '{' ? '}' : ']';
        c.p++;
        kl_json_ws(&c);
        if (c.p < c.e && *c.p == close) { c.p++; *out = c.p; return 0; }
        for (;;) {
            if (open == '{') {
                kl_json_ws(&c);
                if (c.p >= c.e || *c.p != '"') return -1;
                const char *kp = NULL;
                if (kl_json_skip(c.p, c.e, &kp, depth + 1)) return -1;
                c.p = kp;
                kl_json_ws(&c);
                if (c.p >= c.e || *c.p != ':') return -1;
                c.p++;
            }
            const char *vp = NULL;
            if (kl_json_skip(c.p, c.e, &vp, depth + 1)) return -1;
            c.p = vp;
            kl_json_ws(&c);
            if (c.p >= c.e) return -1;
            if (*c.p == ',') { c.p++; continue; }
            if (*c.p == close) { c.p++; *out = c.p; return 0; }
            return -1;
        }
    }
    const char *s = c.p;
    while (c.p < c.e && *c.p != ',' && *c.p != ']' && *c.p != '}' &&
           *c.p != ' ' && *c.p != '\t' && *c.p != '\n' && *c.p != '\r') c.p++;
    if (c.p == s) return -1;
    *out = c.p;
    return 0;
}

static inline char *kl_json_str(KlJsonCur *c) {
    kl_json_ws(c);
    if (c->p >= c->e || *c->p != '"') return NULL;
    const char *p = c->p + 1;
    size_t cap = 64, n = 0;
    char *s = malloc(cap);
    if (!s) return NULL;
    while (p < c->e && *p != '"') {
        unsigned char ch = (unsigned char)*p++;
        char tmp[8];
        size_t tn = 1;
        tmp[0] = (char)ch;
        if (ch == '\\' && p < c->e) {
            char esc = *p++;
            switch (esc) {
            case 'n': tmp[0] = '\n'; break;
            case 'r': tmp[0] = '\r'; break;
            case 't': tmp[0] = '\t'; break;
            case 'b': tmp[0] = '\b'; break;
            case 'f': tmp[0] = '\f'; break;
            case '"': tmp[0] = '"'; break;
            case '\\': tmp[0] = '\\'; break;
            case '/': tmp[0] = '/'; break;
            case 'u': {
                unsigned cp = 0;
                if (p + 4 > c->e || kl_hex4(p, &cp)) { tmp[0] = '?'; break; }
                p += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF &&
                    p + 6 <= c->e && p[0] == '\\' && p[1] == 'u') {
                    unsigned lo = 0;
                    if (!kl_hex4(p + 2, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        p += 6;
                    }
                }
                if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
                tn = kl_utf8_put(tmp, cp);
                break;
            }
            default: tmp[0] = esc; break;
            }
        }
        if (n + tn + 1 > cap) {
            cap = (n + tn + 1) * 2;
            char *np = realloc(s, cap);
            if (!np) { free(s); return NULL; }
            s = np;
        }
        memcpy(s + n, tmp, tn);
        n += tn;
    }
    if (p >= c->e || *p != '"') { free(s); return NULL; }
    c->p = p + 1;
    s[n] = 0;
    return s;
}

static inline int kl_json_member(KlJsonCur obj, const char *key,
                                 KlJsonCur *val) {
    KlJsonCur c = obj;
    kl_json_ws(&c);
    if (c.p >= c.e || *c.p != '{') return 0;
    c.p++;
    for (;;) {
        kl_json_ws(&c);
        if (c.p >= c.e || *c.p == '}') return 0;
        KlJsonCur kc = c;
        char *k = kl_json_str(&kc);
        if (!k) return 0;
        int match = !strcmp(k, key);
        free(k);
        c = kc;
        kl_json_ws(&c);
        if (c.p >= c.e || *c.p != ':') return 0;
        c.p++;
        KlJsonCur v = c;
        const char *end = NULL;
        if (kl_json_skip(v.p, v.e, &end, 0)) return 0;
        v.e = end;
        kl_json_ws(&v);
        if (match) { *val = v; return 1; }
        c.p = end;
        kl_json_ws(&c);
        if (c.p < c.e && *c.p == ',') { c.p++; continue; }
        return 0;
    }
}

static inline long long kl_json_ll(KlJsonCur v) {
    char b[40];
    size_t n = (size_t)(v.e - v.p);
    if (n >= sizeof b) return -1;
    memcpy(b, v.p, n);
    b[n] = 0;
    char *end = NULL;
    errno = 0;
    long long x = strtoll(b, &end, 10);
    if (errno || end == b) return -1;
    return x;
}

static inline double kl_json_double(KlJsonCur v) {
    char b[64];
    size_t n = (size_t)(v.e - v.p);
    if (n >= sizeof b) return -1;
    memcpy(b, v.p, n);
    b[n] = 0;
    return atof(b);
}

static inline int kl_json_bool(KlJsonCur v) {
    kl_json_ws(&v);
    return v.p < v.e && *v.p == 't';
}

// 1 = element, 0 = end, -1 = malformed.
static inline int kl_json_arr_next(KlJsonCur *arr, KlJsonCur *elem) {
    kl_json_ws(arr);
    if (arr->p >= arr->e) return -1;
    if (*arr->p == '[') {
        arr->p++;
        kl_json_ws(arr);
        if (arr->p < arr->e && *arr->p == ']') { arr->p++; return 0; }
    } else if (*arr->p == ',') {
        arr->p++;
        kl_json_ws(arr);
        if (arr->p < arr->e && *arr->p == ']') return -1;
    } else if (*arr->p == ']') {
        arr->p++;
        return 0;
    } else {
        return -1;
    }
    if (arr->p >= arr->e) return -1;
    const char *end = NULL;
    if (kl_json_skip(arr->p, arr->e, &end, 0)) return -1;
    elem->p = arr->p;
    elem->e = end;
    arr->p = end;
    return 1;
}

#endif
