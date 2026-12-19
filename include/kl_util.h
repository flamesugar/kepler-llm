// kl_util.h — small shared helpers for the engine, tools and tests.
//
// Header-only and static inline on purpose: the helpers are tiny, every
// translation unit may use them, and none of the library/tool link lines
// need to change just to share a string buffer or a path helper.
#ifndef KLLM_KL_UTIL_H
#define KLLM_KL_UTIL_H

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

// Monotonic milliseconds as an integer. Do not compare two absolute samples
// across threads (see clocksub.h); use it for deadlines and elapsed totals.
static inline long long kl_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static inline long long kl_real_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static inline const char *kl_home(void) {
    const char *h = getenv("HOME");
    return h && *h ? h : "";
}

static inline void kl_expand_tilde_home(const char *in, char *out, size_t cap,
                                        const char *home) {
    if (in && in[0] == '~' && (in[1] == 0 || in[1] == '/'))
        snprintf(out, cap, "%s%s", home ? home : "", in + 1);
    else
        snprintf(out, cap, "%s", in ? in : "");
}

static inline void kl_expand_tilde(const char *in, char *out, size_t cap) {
    kl_expand_tilde_home(in, out, cap, kl_home());
}

// Case-insensitive substring search; an empty needle always matches.
static inline int kl_ci_contains(const char *hay, const char *needle) {
    if (!*needle) return 1;
    size_t nl = strlen(needle);
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nl && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i]))
            i++;
        if (i == nl) return 1;
    }
    return 0;
}

static inline char *kl_trim(char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    char *e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) *--e = 0;
    return s;
}

static inline char *kl_strndup(const char *s, size_t n) {
    char *r = malloc(n + 1);
    if (!r) return NULL;
    if (n) memcpy(r, s, n);
    r[n] = 0;
    return r;
}

// printf-style allocation. The va_list variant consumes `ap` like vsnprintf.
static inline char *kl_vasprintf(const char *fmt, va_list ap) {
    va_list aq;
    va_copy(aq, ap);
    int n = vsnprintf(NULL, 0, fmt, aq);
    va_end(aq);
    if (n < 0) return NULL;
    char *s = malloc((size_t)n + 1);
    if (s) vsnprintf(s, (size_t)n + 1, fmt, ap);
    return s;
}

static inline char *kl_asprintf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char *s = kl_vasprintf(fmt, ap);
    va_end(ap);
    return s;
}

static inline void kl_mkdir_p(const char *path) {
    if (!path || !*path) return;
    char tmp[PATH_MAX];
    int n = snprintf(tmp, sizeof tmp, "%s", path);
    if (n < 0 || (size_t)n >= sizeof tmp) return;
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(tmp, 0755);
        *p = '/';
    }
    mkdir(tmp, 0755);
}

// Back a byte cut off a UTF-8 continuation byte so a slice never ends inside
// a multi-byte character. `s` is the source and `n` the copied byte count.
static inline size_t kl_utf8_floor(const char *s, size_t n) {
    while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) n--;
    return n;
}

// Parse exactly four hex digits; 0 on success, -1 on malformed input.
static inline int kl_hex4(const char *p, unsigned *out) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char c = (unsigned char)p[i];
        int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else return -1;
        v = (v << 4) | (unsigned)d;
    }
    *out = v;
    return 0;
}

// Encode one code point as UTF-8. Surrogates become U+FFFD, matching the
// JSON decoders' replacement policy.
static inline size_t kl_utf8_put(char *out, unsigned cp) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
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

// Write the whole buffer, retrying EINTR. Returns 0 or -1.
static inline int kl_write_all(int fd, const void *buf, size_t n) {
    const char *p = buf;
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

// Growable NUL-terminated string buffer, shared by chat/remote/agent code.
typedef struct {
    char *p;
    size_t n, cap;
} KlBuf;

static inline int kl_buf_reserve(KlBuf *b, size_t add) {
    if (b->n + add + 1 <= b->cap) return 0;
    size_t nc = b->cap ? b->cap : 256;
    while (nc < b->n + add + 1) nc *= 2;
    char *p = realloc(b->p, nc);
    if (!p) return -1;
    b->p = p;
    b->cap = nc;
    return 0;
}

static inline int kl_buf_add(KlBuf *b, const void *s, size_t n) {
    if (kl_buf_reserve(b, n)) return -1;
    if (n) memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
    return 0;
}

static inline int kl_buf_s(KlBuf *b, const char *s) {
    return kl_buf_add(b, s, s ? strlen(s) : 0);
}

static inline int kl_buf_c(KlBuf *b, char c) {
    return kl_buf_add(b, &c, 1);
}

static inline int kl_buf_vaddf(KlBuf *b, const char *fmt, va_list ap) {
    va_list aq;
    va_copy(aq, ap);
    int n = vsnprintf(NULL, 0, fmt, aq);
    va_end(aq);
    if (n < 0) return -1;
    if (kl_buf_reserve(b, (size_t)n)) return -1;
    vsnprintf(b->p + b->n, b->cap - b->n, fmt, ap);
    b->n += (size_t)n;
    return 0;
}

static inline int kl_buf_addf(KlBuf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int rc = kl_buf_vaddf(b, fmt, ap);
    va_end(ap);
    return rc;
}

static inline void kl_buf_free(KlBuf *b) {
    free(b->p);
    b->p = NULL;
    b->n = b->cap = 0;
}

// JSON string escaping shared by the HTTP server, journals and tool calls.
// `_n` writes the escaped bytes without surrounding quotes; `quote_n` adds
// the quotes; `kl_json_fput` writes the raw escaped bytes to a FILE.
static inline int kl_json_escape_n(KlBuf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        const char *rep = NULL;
        char tmp[8];
        if (c == '"') rep = "\\\"";
        else if (c == '\\') rep = "\\\\";
        else if (c == '\b') rep = "\\b";
        else if (c == '\f') rep = "\\f";
        else if (c == '\n') rep = "\\n";
        else if (c == '\r') rep = "\\r";
        else if (c == '\t') rep = "\\t";
        else if (c < 0x20 || c == 0x7F) {
            snprintf(tmp, sizeof tmp, "\\u%04x", c);
            rep = tmp;
        }
        if (rep) {
            if (kl_buf_add(b, rep, strlen(rep))) return -1;
        } else if (kl_buf_c(b, (char)c)) {
            return -1;
        }
    }
    return 0;
}

static inline int kl_json_escape(KlBuf *b, const char *s) {
    return kl_json_escape_n(b, s ? s : "", s ? strlen(s) : 0);
}

static inline int kl_json_quote_n(KlBuf *b, const char *s, size_t n) {
    if (kl_buf_c(b, '"')) return -1;
    if (kl_json_escape_n(b, s, n)) return -1;
    return kl_buf_c(b, '"');
}

static inline int kl_json_quote(KlBuf *b, const char *s) {
    return kl_json_quote_n(b, s ? s : "", s ? strlen(s) : 0);
}

static inline void kl_json_fput(FILE *f, const char *s) {
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", f); break;
        case '\\': fputs("\\\\", f); break;
        case '\b': fputs("\\b", f); break;
        case '\f': fputs("\\f", f); break;
        case '\n': fputs("\\n", f); break;
        case '\r': fputs("\\r", f); break;
        case '\t': fputs("\\t", f); break;
        default:
            if (*p < 0x20 || *p == 0x7F) fprintf(f, "\\u%04x", *p);
            else fputc(*p, f);
        }
    }
}

#endif
