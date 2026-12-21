// planner_serve.c — local interactive web UI for `kepler planner --serve`.
//
// The static dashboard stays a single offline HTML file. With --serve the
// same renderer adds forms, month links and a small polling script, and this
// compact loopback-only server handles them:
//   GET  /                 dashboard (?month=YYYY-MM, notice/level flash)
//   GET  /api/revision     state hash for live refresh
//   GET  /settings         browser settings form (chat.conf + kepler.conf)
//   POST /settings/save    save settings
//   POST /settings/preset  apply a voice/text preset
//   POST /settings/engine  load/unload/default on the resident engine
//   POST /schedule/add     one-shot/repeat/cron reminder
//   POST /schedule/cancel  remove a reminder by id
//   POST /schedule/run     deliver all due reminders now
//   POST /queue/cancel     remove a queue task by id
//   POST /queue/clear      drop finished queue tasks
// All POSTs require the per-process CSRF token embedded in the served HTML.
// Only 127.0.0.1 is bound; there are no external assets or scripts.
#define _POSIX_C_SOURCE 200809L
#include "planner_serve.h"
#include "../src/agent_tools_internal.h"
#include "kl_util.h"
#include "chat_config.h"
#include "config.h"
#include "model_dir.h"
#include "chat_engine.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define PS_MAX_HEAD     8192u
#define PS_MAX_TARGET   2048u
#define PS_PATH_CAP     1024u
#define PS_MAX_BODY     (64u * 1024u)
#define PS_MAX_FIELDS   64
#define PS_IO_TIMEOUT_MS 10000LL
#define PS_NOTICE_CAP   300

typedef struct {
    char *key;
    char *val;
} PsField;

typedef struct {
    char *key;
    char *val;
    int error;
} PsQuery;

static long long ps_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static int ps_write_all(int fd, const char *p, size_t n) {
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}

static int ps_escape(KlBuf *b, const char *s) {
    if (!s) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        const char *r = NULL;
        switch (*p) {
        case '&': r = "&amp;"; break;
        case '<': r = "&lt;"; break;
        case '>': r = "&gt;"; break;
        case '"': r = "&quot;"; break;
        case '\'': r = "&#39;"; break;
        default: break;
        }
        if (r) {
            if (kl_buf_s(b, r) != 0) return -1;
        } else if (kl_buf_c(b, (char)*p) != 0) {
            return -1;
        }
    }
    return 0;
}

static void ps_clip(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = 0; return; }
    size_t n = strlen(src);
    if (n >= cap) {
        n = cap - 1;
        // Do not cut a UTF-8 sequence in half.
        while (n > 0 && ((unsigned char)src[n] & 0xC0) == 0x80) n--;
    }
    memcpy(dst, src, n);
    dst[n] = 0;
}

static const char *ps_api_err(const char *err) {
    if (!err) return "неизвестная ошибка";
    return !strncmp(err, "ERROR: ", 7) ? err + 7 : err;
}

static const char *const PS_CSP =
    "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'";

static int ps_send(int fd, int code, const char *reason, const char *ctype,
                   const char *extra_headers, const char *body, size_t len) {
    char head[4096];
    int n = snprintf(head, sizeof head,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Cache-Control: no-store\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Referrer-Policy: no-referrer\r\n"
        "Connection: close\r\n"
        "%s\r\n",
        code, reason, ctype, len, extra_headers ? extra_headers : "");
    if (n < 0 || (size_t)n >= sizeof head) return -1;
    if (ps_write_all(fd, head, (size_t)n) != 0) return -1;
    return len && ps_write_all(fd, body, len) != 0 ? -1 : 0;
}

static int ps_send_html(int fd, int code, const char *reason, const char *html) {
    char extra[1024];
    snprintf(extra, sizeof extra, "Content-Security-Policy: %s\r\n", PS_CSP);
    return ps_send(fd, code, reason, "text/html; charset=utf-8", extra,
                   html, html ? strlen(html) : 0);
}

static int ps_send_json(int fd, int code, const char *reason, const char *json) {
    return ps_send(fd, code, reason, "application/json; charset=utf-8", NULL,
                   json, json ? strlen(json) : 0);
}

static int ps_error_page(int fd, int code, const char *reason,
                         const char *message) {
    KlBuf b = {0};
    const char *msg = message ? message : reason;
    if (kl_buf_addf(&b, "<!DOCTYPE html>\n<html lang=\"ru\"><head>"
                       "<meta charset=\"utf-8\"><meta name=\"viewport\" "
                       "content=\"width=device-width, initial-scale=1\">"
                       "<title>%d %s</title><style>body{font:15px/1.45 "
                       "system-ui,sans-serif;max-width:680px;margin:48px auto;"
                       "padding:0 18px;color:#1d2433}a{color:#4263eb}</style>"
                       "</head><body><h1>%d %s</h1><p>", code, reason,
                       code, reason) != 0 ||
        ps_escape(&b, msg) != 0 ||
        kl_buf_s(&b, "</p><p><a href=\"/\">← Планировщик</a></p>"
                     "</body></html>\n") != 0) {
        kl_buf_free(&b);
        return -1;
    }
    int rc = ps_send_html(fd, code, reason, b.p ? b.p : "");
    kl_buf_free(&b);
    return rc;
}

static int ps_json_error(int fd, int code, const char *reason,
                         const char *message) {
    KlBuf b = {0};
    if (kl_buf_s(&b, "{\"error\":") != 0 ||
        kl_json_quote(&b, message ? message : reason) != 0 ||
        kl_buf_s(&b, "}\n") != 0) {
        kl_buf_free(&b);
        return -1;
    }
    int rc = ps_send_json(fd, code, reason, b.p);
    kl_buf_free(&b);
    return rc;
}

// ---- form/query parsing ----

static int ps_hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int ps_url_decode(const char *s, size_t n, char **out) {
    char *d = malloc(n + 1);
    if (!d) return -1;
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '+') {
            d[o++] = ' ';
        } else if (c == '%') {
            if (i + 2 >= n) { free(d); return -1; }
            int h = ps_hexval((unsigned char)s[i + 1]);
            int l = ps_hexval((unsigned char)s[i + 2]);
            if (h < 0 || l < 0) { free(d); return -1; }
            c = (unsigned char)((h << 4) | l);
            if (c == 0) { free(d); return -1; }
            d[o++] = (char)c;
            i += 2;
        } else {
            d[o++] = (char)c;
        }
    }
    d[o] = 0;
    *out = d;
    return 0;
}

static char *ps_url_encode(const char *s) {
    static const char hx[] = "0123456789ABCDEF";
    KlBuf b = {0};
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if (isalnum(*p) || *p == '-' || *p == '_' || *p == '.' || *p == '~') {
            if (kl_buf_c(&b, (char)*p) != 0) goto oom;
        } else {
            if (kl_buf_c(&b, '%') != 0 ||
                kl_buf_c(&b, hx[*p >> 4]) != 0 ||
                kl_buf_c(&b, hx[*p & 15]) != 0) goto oom;
        }
    }
    return b.p ? b.p : strdup("");
oom:
    kl_buf_free(&b);
    return NULL;
}

static void ps_fields_free(PsField *f, int n) {
    if (!f) return;
    for (int i = 0; i < n; i++) {
        free(f[i].key);
        free(f[i].val);
    }
    free(f);
}

static int ps_parse_fields(const char *s, size_t len, PsField **out, int *nout) {
    *out = NULL;
    *nout = 0;
    if (len == 0) return 0;
    PsField *v = NULL;
    int n = 0, cap = 0;
    size_t i = 0;
    while (i <= len) {
        size_t start = i;
        while (i < len && s[i] != '&') i++;
        size_t end = i;
        if (end > start) {
            if (n >= PS_MAX_FIELDS) goto bad;
            size_t eq = start;
            while (eq < end && s[eq] != '=') eq++;
            char *key = NULL, *val = NULL;
            if (ps_url_decode(s + start, eq - start, &key) != 0) goto bad;
            size_t vstart = eq < end ? eq + 1 : end;
            if (ps_url_decode(s + vstart, end - vstart, &val) != 0) {
                free(key);
                goto bad;
            }
            if (n == cap) {
                int nc = cap ? cap * 2 : 8;
                PsField *nv = realloc(v, (size_t)nc * sizeof *nv);
                if (!nv) {
                    free(key); free(val);
                    goto bad;
                }
                v = nv;
                cap = nc;
            }
            v[n].key = key;
            v[n].val = val;
            n++;
        }
        if (i >= len) break;
        i++;                    // skip '&'
        if (i == len) break;    // trailing '&' does not add an empty field
    }
    *out = v;
    *nout = n;
    return 0;
bad:
    ps_fields_free(v, n);
    return -1;
}

static const char *ps_get(const PsField *f, int n, const char *key) {
    for (int i = 0; i < n; i++)
        if (!strcmp(f[i].key, key)) return f[i].val;
    return NULL;
}

static int ps_parse_fields(const char *s, size_t len, PsField **out, int *nout);

// ---- validation helpers ----

static int ps_parse_month(const char *s, int *year, int *month) {
    if (!s || strlen(s) != 7 || s[4] != '-') return -1;
    for (int i = 0; i < 7; i++)
        if (i != 4 && !isdigit((unsigned char)s[i])) return -1;
    int y = (s[0] - '0') * 1000 + (s[1] - '0') * 100 +
            (s[2] - '0') * 10 + (s[3] - '0');
    int m = (s[5] - '0') * 10 + (s[6] - '0');
    if (y < 1970 || y > 9999 || m < 1 || m > 12) return -1;
    *year = y;
    *month = m;
    return 0;
}

static int ps_parse_duration(const char *in, int allow_zero, long long *out) {
    if (!in) return -1;
    const char *s = in;
    while (*s == ' ' || *s == '\t') s++;
    const char *e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t')) e--;
    size_t n = (size_t)(e - s);
    if (n == 0 || n > 32 || !isdigit((unsigned char)*s)) return -1;
    char buf[40];
    memcpy(buf, s, n);
    buf[n] = 0;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(buf, &end, 10);
    if (errno == ERANGE || end == buf || v < 0) return -1;
    long long mul = 1;
    if (*end) {
        if (end[1]) return -1;
        switch (tolower((unsigned char)*end)) {
        case 's': mul = 1; break;
        case 'm': mul = 60; break;
        case 'h': mul = 3600; break;
        case 'd': mul = 86400; break;
        case 'w': mul = 604800; break;
        default: return -1;
        }
    }
    if (v > LLONG_MAX / mul) return -1;
    v *= mul;
    if (!allow_zero && v <= 0) return -1;
    *out = v;
    return 0;
}

static int ps_parse_local_time(const char *s, long long *out) {
    if (!s || !*s) return -1;
    int y = 0, mo = 0, d = 0, h = 0, mi = 0, sec = 0, n = 0;
    if (sscanf(s, "%4d-%2d-%2dT%2d:%2d%n", &y, &mo, &d, &h, &mi, &n) != 5)
        return -1;
    const char *p = s + n;
    if (*p == ':') {
        int k = 0;
        if (sscanf(p, ":%2d%n", &sec, &k) != 1) return -1;
        p += k;
    }
    if (*p) return -1;
    if (y < 1970 || y > 9999 || mo < 1 || mo > 12 || d < 1 || d > 31 ||
        h < 0 || h > 23 || mi < 0 || mi > 59 || sec < 0 || sec > 59)
        return -1;
    struct tm tm;
    memset(&tm, 0, sizeof tm);
    tm.tm_year = y - 1900;
    tm.tm_mon = mo - 1;
    tm.tm_mday = d;
    tm.tm_hour = h;
    tm.tm_min = mi;
    tm.tm_sec = sec;
    tm.tm_isdst = -1;
    time_t t = mktime(&tm);
    if (t == (time_t)-1) return -1;
    struct tm chk;
    if (!localtime_r(&t, &chk)) return -1;
    if (chk.tm_year != y - 1900 || chk.tm_mon != mo - 1 ||
        chk.tm_mday != d || chk.tm_hour != h || chk.tm_min != mi ||
        chk.tm_sec != sec)
        return -1;              // nonexistent local time (DST jump, Feb 30...)
    long long v = (long long)t;
    if (v <= 0) return -1;
    *out = v;
    return 0;
}

static int ps_parse_id(const char *s, long long *out) {
    if (!s || !*s || strlen(s) > 10) return -1;
    long long v = 0;
    for (const char *p = s; *p; p++) {
        if (!isdigit((unsigned char)*p)) return -1;
        v = v * 10 + (*p - '0');
    }
    if (v < 1 || v > 1000000000LL) return -1;
    *out = v;
    return 0;
}

static int ps_csrf_ok(const char *got, const char *want) {
    if (!got || !want || !*want) return 0;
    size_t a = strlen(got), b = strlen(want);
    unsigned char diff = (unsigned char)(a != b);
    size_t n = a < b ? a : b;
    for (size_t i = 0; i < n; i++)
        diff |= (unsigned char)(got[i] ^ want[i]);
    return diff == 0;
}

// ---- state revision for live refresh ----

static unsigned long long ps_fnv(unsigned long long h, const void *p, size_t n) {
    const unsigned char *s = p;
    for (size_t i = 0; i < n; i++) {
        h ^= s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static unsigned long long ps_fnv_ll(unsigned long long h, long long v) {
    unsigned long long u = (unsigned long long)v;
    return ps_fnv(h, &u, sizeof u);
}

static unsigned long long ps_fnv_s(unsigned long long h, const char *s) {
    if (!s) s = "";
    return ps_fnv(h, s, strlen(s) + 1);
}

static unsigned long long ps_revision(const AgentScheduleSnapshot *s,
                                      const AgentQueueSnapshot *q) {
    unsigned long long h = 1469598103934665603ULL;
    h = ps_fnv_ll(h, s ? s->njobs : 0);
    if (s) {
        for (int i = 0; i < s->njobs; i++) {
            const AgentScheduleJobInfo *j = &s->jobs[i];
            h = ps_fnv_ll(h, j->id);
            h = ps_fnv_ll(h, j->due);
            h = ps_fnv_ll(h, j->every);
            h = ps_fnv_ll(h, j->created);
            h = ps_fnv_ll(h, j->updated);
            h = ps_fnv_ll(h, j->last_fired);
            h = ps_fnv_ll(h, j->fired);
            h = ps_fnv_s(h, j->title);
            h = ps_fnv_s(h, j->message);
            h = ps_fnv_s(h, j->cron);
            h = ps_fnv_s(h, j->watch);
            h = ps_fnv_s(h, j->web);
            h = ps_fnv_s(h, j->event);
            h = ps_fnv_s(h, j->event_sig);
        }
        h = ps_fnv_ll(h, s->nhistory);
        for (int i = 0; i < s->nhistory; i++) {
            const AgentScheduleHistInfo *x = &s->history[i];
            h = ps_fnv_ll(h, x->at);
            h = ps_fnv_ll(h, x->id);
            h = ps_fnv_ll(h, x->due);
            h = ps_fnv_ll(h, x->next);
            h = ps_fnv_ll(h, x->missed);
            h = ps_fnv_s(h, x->title);
            h = ps_fnv_s(h, x->message);
            h = ps_fnv_s(h, x->watch);
            h = ps_fnv_s(h, x->web);
            h = ps_fnv_s(h, x->event);
            h = ps_fnv_s(h, x->notify);
            h = ps_fnv_s(h, x->error);
        }
    }
    h = ps_fnv_ll(h, q ? q->ntasks : 0);
    if (q) {
        for (int i = 0; i < q->ntasks; i++) {
            const AgentQueueTaskInfo *t = &q->tasks[i];
            h = ps_fnv_ll(h, t->id);
            h = ps_fnv_ll(h, t->agent);
            h = ps_fnv_ll(h, t->due);
            h = ps_fnv_ll(h, t->attempts);
            h = ps_fnv_ll(h, t->max_attempts);
            h = ps_fnv_ll(h, t->exit_code);
            h = ps_fnv_ll(h, t->timeout);
            h = ps_fnv_ll(h, t->created);
            h = ps_fnv_ll(h, t->updated);
            h = ps_fnv_ll(h, t->last_run);
            h = ps_fnv_s(h, t->label);
            h = ps_fnv_s(h, t->status);
            h = ps_fnv_s(h, t->error);
        }
    }
    return h;
}

// ---- HTTP request reading ----

static int ps_ci_prefix(const char *s, const char *pfx) {
    while (*pfx) {
        if (tolower((unsigned char)*s) != tolower((unsigned char)*pfx)) return 0;
        s++;
        pfx++;
    }
    return 1;
}

static const char *ps_find_ci(const char *hay, const char *needle) {
    size_t n = strlen(needle);
    for (const char *p = hay; *p; p++)
        if (ps_ci_prefix(p, needle) && n > 0) return p;
    return NULL;
}

static const char *ps_find_line_end(const char *p, const char *end) {
    for (; p < end; p++) {
        if (*p == '\r' && p + 1 < end && p[1] == '\n') return p;
        if (*p == '\n') return p;
    }
    return NULL;
}

// Parse Content-Length and reject chunked/ambiguous bodies.
static int ps_parse_headers(const char *head, size_t hlen, size_t *clen,
                            int *status) {
    *clen = 0;
    const char *p = strstr(head, "\r\n");
    if (!p) { *status = 400; return -1; }
    p += 2;
    const char *end = head + hlen;
    int seen_len = 0;
    while (p < end) {
        const char *le = ps_find_line_end(p, end);
        if (!le) break;
        if (le == p) break;           // empty line ends headers
        const char *colon = memchr(p, ':', (size_t)(le - p));
        if (colon) {
            const char *name = p, *name_end = colon;
            while (name_end > name && (name_end[-1] == ' ' || name_end[-1] == '\t'))
                name_end--;
            size_t nn = (size_t)(name_end - name);
            if (nn == 14 && ps_ci_prefix(name, "content-length")) {
                if (seen_len) { *status = 400; return -1; }
                seen_len = 1;
                const char *v = colon + 1;
                while (v < le && (*v == ' ' || *v == '\t')) v++;
                const char *ve = le;
                while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
                if (ve == v) { *status = 400; return -1; }
                unsigned long long val = 0;
                for (const char *q = v; q < ve; q++) {
                    if (!isdigit((unsigned char)*q)) { *status = 400; return -1; }
                    val = val * 10 + (unsigned)(*q - '0');
                    if (val > PS_MAX_BODY) { *status = 413; return -1; }
                }
                *clen = (size_t)val;
            } else if (nn == 17 && ps_ci_prefix(name, "transfer-encoding")) {
                *status = 400;
                return -1;
            }
        }
        if (le + 2 <= end && le[0] == '\r' && le[1] == '\n') p = le + 2;
        else p = le + 1;
    }
    return 0;
}

typedef struct {
    int method;             // 0 GET, 1 POST
    char path[PS_PATH_CAP];
    char *query;            // raw query string (decoded later), or NULL
    char *body;
    size_t body_len;
} PsRequest;

static void ps_request_free(PsRequest *r) {
    if (!r) return;
    free(r->query);
    free(r->body);
    r->query = NULL;
    r->body = NULL;
}

// Return 0 on success; on failure sets *status and returns -1.
static int ps_read_request(int fd, const volatile sig_atomic_t *stop,
                           PsRequest *r, int *status) {
    memset(r, 0, sizeof *r);
    *status = 400;
    char head[PS_MAX_HEAD];
    size_t hlen = 0, hdr_end = 0;
    int have_end = 0;
    long long deadline = ps_now_ms() + PS_IO_TIMEOUT_MS;
    while (!have_end) {
        if (stop && *stop) { *status = 0; return -1; }
        long long left = deadline - ps_now_ms();
        if (left <= 0) { *status = 408; return -1; }
        struct pollfd pfd = { fd, POLLIN, 0 };
        int wait = left > 200 ? 200 : (int)left;
        int pr = poll(&pfd, 1, wait);
        if (pr < 0) {
            if (errno == EINTR) continue;
            *status = 400;
            return -1;
        }
        if (pr == 0) continue;
        ssize_t got = read(fd, head + hlen, sizeof head - 1 - hlen);
        if (got < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            *status = 400;
            return -1;
        }
        if (got == 0) { *status = 400; return -1; }
        if (memchr(head + hlen, 0, (size_t)got)) { *status = 400; return -1; }
        size_t chunk_start = hlen;
        hlen += (size_t)got;
        head[hlen] = 0;
        // A CRLFCRLF split across two reads can start up to 3 bytes before
        // this chunk, so rescan the previous tail too.
        size_t scan_from = chunk_start >= 3 ? chunk_start - 3 : 0;
        for (size_t i = scan_from; i + 3 < hlen; i++) {
            if (head[i] == '\r' && head[i + 1] == '\n' &&
                head[i + 2] == '\r' && head[i + 3] == '\n') {
                hdr_end = i + 4;
                have_end = 1;
                break;
            }
        }
        if (!have_end && hlen >= sizeof head - 1) { *status = 431; return -1; }
    }
    // Request line.
    char *eol = strstr(head, "\r\n");
    if (!eol) { *status = 400; return -1; }
    *eol = 0;
    const char *p = head;
    const char *sp = strchr(p, ' ');
    if (!sp || sp == p) { *status = 400; return -1; }
    size_t mlen = (size_t)(sp - p);
    if (mlen == 3 && ps_ci_prefix(p, "GET")) r->method = 0;
    else if (mlen == 4 && ps_ci_prefix(p, "POST")) r->method = 1;
    else if (mlen == 4 && ps_ci_prefix(p, "HEAD")) { *status = 405; return -1; }
    else { *status = 405; return -1; }
    const char *target = sp + 1;
    const char *tsp = strchr(target, ' ');
    if (!tsp || tsp == target) { *status = 400; return -1; }
    const char *ver = tsp + 1;
    if (!ps_ci_prefix(ver, "HTTP/1.")) { *status = 400; return -1; }
    size_t tlen = (size_t)(tsp - target);
    if (tlen == 0 || tlen >= PS_MAX_TARGET) { *status = 414; return -1; }
    if (*target != '/') { *status = 400; return -1; }
    char *tmp = malloc(tlen + 1);
    if (!tmp) { *status = 500; return -1; }
    memcpy(tmp, target, tlen);
    tmp[tlen] = 0;
    char *qs = strchr(tmp, '?');
    if (qs) {
        *qs = 0;
        r->query = strdup(qs + 1);
        if (!r->query) { free(tmp); *status = 500; return -1; }
    }
    if (strlen(tmp) >= sizeof r->path) {
        free(tmp); *status = 414; return -1;
    }
    strcpy(r->path, tmp);
    free(tmp);

    // Header is still NUL-terminated at hdr_end; temporarily keep it parseable.
    // (We overwrote the first line's CRLF with NUL, so use headers from after it.)
    const char *hstart = eol + 2;
    char *hdr_copy = malloc(hdr_end - (size_t)(hstart - head) + 1);
    if (!hdr_copy) { *status = 500; return -1; }
    size_t hrest = hdr_end - (size_t)(hstart - head);
    memcpy(hdr_copy, hstart, hrest);
    hdr_copy[hrest] = 0;
    char fake[PS_MAX_HEAD + 32];
    int fn = snprintf(fake, sizeof fake, "X: x\r\n%s", hdr_copy);
    free(hdr_copy);
    if (fn < 0 || (size_t)fn >= sizeof fake) { *status = 400; return -1; }
    size_t clen = 0;
    *status = 400;
    if (ps_parse_headers(fake, strlen(fake), &clen, status) != 0)
        return -1;
    if (r->method == 0 && clen != 0) { *status = 400; return -1; }

    r->body_len = clen;
    r->body = malloc(clen + 1);
    if (!r->body) { *status = 500; return -1; }
    size_t have = hlen - hdr_end;
    if (have > clen) { *status = 400; return -1; }
    if (have) memcpy(r->body, head + hdr_end, have);
    size_t got_body = have;
    while (got_body < clen) {
        if (stop && *stop) { *status = 0; return -1; }
        long long left = deadline - ps_now_ms();
        if (left <= 0) { *status = 408; return -1; }
        struct pollfd pfd = { fd, POLLIN, 0 };
        int wait = left > 200 ? 200 : (int)left;
        int pr = poll(&pfd, 1, wait);
        if (pr < 0) {
            if (errno == EINTR) continue;
            *status = 400;
            return -1;
        }
        if (pr == 0) continue;
        ssize_t n = read(fd, r->body + got_body, clen - got_body);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            *status = 400;
            return -1;
        }
        if (n == 0) { *status = 400; return -1; }
        got_body += (size_t)n;
    }
    r->body[clen] = 0;
    *status = 200;
    return 0;
}

// ---- settings page --------------------------------------------------------
//
// The settings form edits chat.conf (voice, generation, tools) and the
// model/ctx/place part of kepler.conf, so `kepler chat` and `kepler serve`
// agree on the default model. The resident engine can be queried and
// controlled from the same page without exposing arbitrary commands.

static const char *const PS_ASR_MODELS[] = {
    "gigaam-v4-rnnt-stream",
    "gigaam-v4-rnnt",
    "gigaam-v4-e2e-ctc",
    "gigaam-v4-e2e-rnnt",
    "gigaam-v4-ctc",
    "gigaam-multilingual-ctc",
    "t-tech/t-one",
    "alphacep/vosk-model-small-ru",
};

typedef struct {
    int running;
    int port;
    char state[32];
    char model[300];
    char default_name[300];
    char model_dir[1024];
    int ctx;
    int idle_sec;
    long long expires_at;
} PsEngine;

static const char *ps_json_value(const char *json, const char *key) {
    if (!json || !key) return NULL;
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    size_t pl = strlen(pat);
    const char *p = json;
    while ((p = strstr(p, pat))) {
        const char *q = p + pl;
        while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
        if (*q == ':') {
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            return q;
        }
        p += pl;
    }
    return NULL;
}

static int ps_json_str(const char *json, const char *key, char *out, size_t cap) {
    if (out && cap) out[0] = 0;
    const char *v = ps_json_value(json, key);
    if (!v || *v != '"') return 0;
    v++;
    size_t n = 0;
    while (*v && *v != '"') {
        unsigned char ch = (unsigned char)*v++;
        if (ch == '\\' && *v) {
            char e = *v++;
            if (e == 'n') ch = '\n';
            else if (e == 't') ch = '\t';
            else if (e == 'r') ch = '\r';
            else ch = (unsigned char)e;
        }
        if (out && n + 1 < cap) out[n++] = (char)ch;
    }
    if (out && cap) out[n < cap ? n : cap - 1] = 0;
    return 1;
}

static long long ps_json_int(const char *json, const char *key, long long def) {
    const char *v = ps_json_value(json, key);
    if (!v) return def;
    char *end = NULL;
    long long n = strtoll(v, &end, 10);
    return end == v ? def : n;
}

static void ps_engine_query(PsEngine *e) {
    memset(e, 0, sizeof *e);
    char mdir[1024] = "";
    int port = chat_engine_running(mdir, sizeof mdir);
    if (port <= 0) return;
    char resp[16384];
    if (chat_engine_status(port, resp, sizeof resp) != 0) return;
    e->running = 1;
    e->port = port;
    ps_json_str(resp, "state", e->state, sizeof e->state);
    ps_json_str(resp, "model", e->model, sizeof e->model);
    ps_json_str(resp, "default_name", e->default_name, sizeof e->default_name);
    ps_json_str(resp, "model_dir", e->model_dir, sizeof e->model_dir);
    e->ctx = (int)ps_json_int(resp, "ctx", 0);
    e->idle_sec = (int)ps_json_int(resp, "idle_sec", 0);
    e->expires_at = ps_json_int(resp, "expires_at", 0);
}

static void ps_settings_load(ChatConfig *cfg, KeplerConfig *kc) {
    kc_defaults(kc);
    kc_load_default(kc);
    ChatConfig base;
    chatc_defaults(&base);
    snprintf(base.model, sizeof base.model, "%s", kc->model);
    snprintf(base.place, sizeof base.place, "%s", kc->place);
    base.ctx = kc->ctx;
    base.temp = kc->temp;
    base.top_k = kc->top_k;
    base.top_p = kc->top_p;
    base.min_p = kc->min_p;
    base.repeat_penalty = kc->repeat_penalty;
    base.repeat_last = kc->repeat_last;
    base.n_predict = kc->n_predict;
    chatc_load_from(cfg, &base);
}

static int ps_resolve_model(const char *model, const char *dir,
                            char *out, size_t cap) {
    if (out && cap) out[0] = 0;
    if (!model || !*model) return 0;
    if (strchr(model, '/')) {
        struct stat st;
        if (stat(model, &st) != 0 || !S_ISREG(st.st_mode)) return 0;
        if (out && cap) snprintf(out, cap, "%s", model);
        return 1;
    }
    ModelEntry ent[256];
    int n = model_scan_dir(dir, ent, 256);
    for (int i = 0; i < n; i++) {
        if (!strcmp(ent[i].name, model)) {
            if (out && cap) snprintf(out, cap, "%s", ent[i].path);
            return 1;
        }
    }
    char base[256];
    snprintf(base, sizeof base, "%s", model);
    size_t bl = strlen(base);
    if (bl > 5 && !strcmp(base + bl - 5, ".gguf")) base[bl - 5] = 0;
    for (int i = 0; i < n; i++) {
        if (!strcmp(ent[i].name, base)) {
            if (out && cap) snprintf(out, cap, "%s", ent[i].path);
            return 1;
        }
    }
    // Unique substring, same rule the engine uses for bare names.
    int hits = 0, idx = -1;
    for (int i = 0; i < n; i++) {
        if (strstr(ent[i].name, model)) { hits++; idx = i; }
    }
    if (hits == 1) {
        if (out && cap) snprintf(out, cap, "%s", ent[idx].path);
        return 1;
    }
    return 0;
}

static int ps_redirect_to(int fd, const char *path, const char *notice,
                          int is_error) {
    char clipped[PS_NOTICE_CAP + 1];
    ps_clip(clipped, sizeof clipped, notice ? notice : "");
    char *enc = ps_url_encode(clipped);
    if (!enc) return ps_error_page(fd, 500, "Internal Server Error",
                                   "Недостаточно памяти.");
    char loc[2048];
    int n = snprintf(loc, sizeof loc, "%s?notice=%s%s", path, enc,
                     is_error ? "&level=error" : "");
    free(enc);
    if (n < 0 || (size_t)n >= sizeof loc)
        return ps_error_page(fd, 500, "Internal Server Error",
                             "Слишком длинное уведомление.");
    char extra[2300];
    int en = snprintf(extra, sizeof extra, "Location: %s\r\n", loc);
    if (en < 0 || (size_t)en >= sizeof extra)
        return ps_error_page(fd, 500, "Internal Server Error",
                             "Слишком длинный заголовок.");
    return ps_send(fd, 303, "See Other", "text/plain; charset=utf-8", extra,
                   "See Other\n", 10);
}

// Apply a form value to the chat config when the field is present. Returns 0
// on success, 1 when the value is rejected (the field name is left in bad).
static int ps_form_set(ChatConfig *cfg, const PsField *f, int nf,
                       const char *key, const char *field_label,
                       char *bad, size_t badcap) {
    const char *v = ps_get(f, nf, key);
    if (!v) return 0;
    if (chatc_set(cfg, key, v) != 0) {
        snprintf(bad, badcap, "%s", field_label ? field_label : key);
        return 1;
    }
    return 0;
}

static int ps_form_bool(ChatConfig *cfg, const PsField *f, int nf,
                        const char *key, const char *field_label,
                        char *bad, size_t badcap) {
    const char *v = ps_get(f, nf, key);
    const char *val = v ? v : "off";
    if (chatc_set(cfg, key, val) != 0) {
        snprintf(bad, badcap, "%s", field_label ? field_label : key);
        return 1;
    }
    return 0;
}

// Save the chat config and the engine-facing model/ctx/place fields of
// kepler.conf. `model_dir` may be empty to keep the current directory.
static int ps_settings_save(const ChatConfig *cfg, KeplerConfig *kc,
                            const char *model_dir, char *err, size_t errcap) {
    if (chatc_save(cfg) != 0) {
        snprintf(err, errcap, "Не удалось сохранить chat.conf.");
        return -1;
    }
    KeplerConfig kc2;
    kc_defaults(&kc2);
    kc_load_default(&kc2);
    if (model_dir && *model_dir) {
        if (kc_set(&kc2, "model.dir", model_dir) != 0) {
            snprintf(err, errcap, "Неверный каталог моделей.");
            return -1;
        }
    }
    if (cfg->model[0] && kc_set(&kc2, "model.file", cfg->model) != 0) {
        snprintf(err, errcap, "Неверный путь модели.");
        return -1;
    }
    {
        char nb[32];
        snprintf(nb, sizeof nb, "%d", cfg->ctx);
        if (kc_set(&kc2, "model.ctx", nb) != 0) {
            snprintf(err, errcap, "Неверный размер контекста.");
            return -1;
        }
    }
    if (cfg->place[0] && kc_set(&kc2, "runtime.place", cfg->place) != 0) {
        snprintf(err, errcap, "Неверная раскладка устройств.");
        return -1;
    }
    {
        char b[64];
        snprintf(b, sizeof b, "%g", cfg->temp);
        kc_set(&kc2, "sampling.temperature", b);
        snprintf(b, sizeof b, "%d", cfg->top_k);
        kc_set(&kc2, "sampling.top_k", b);
        snprintf(b, sizeof b, "%g", cfg->top_p);
        kc_set(&kc2, "sampling.top_p", b);
        snprintf(b, sizeof b, "%g", cfg->min_p);
        kc_set(&kc2, "sampling.min_p", b);
        snprintf(b, sizeof b, "%g", cfg->repeat_penalty);
        kc_set(&kc2, "sampling.repeat_penalty", b);
        snprintf(b, sizeof b, "%d", cfg->repeat_last);
        kc_set(&kc2, "sampling.repeat_last", b);
        snprintf(b, sizeof b, "%d", cfg->n_predict);
        kc_set(&kc2, "sampling.n_predict", b);
    }
    if (kc_save(&kc2, kc_path()) != 0) {
        snprintf(err, errcap, "Не удалось сохранить kepler.conf.");
        return -1;
    }
    *kc = kc2;
    return 0;
}

static int ps_apply_form(ChatConfig *cfg, KeplerConfig *kc, const PsField *f,
                         int nf, char *err, size_t errcap) {
    char bad[96] = "";
    ChatConfig orig = *cfg;
    const char *model_dir = ps_get(f, nf, "model_dir");
    if (model_dir && *model_dir) {
        char tmp[512];
        kl_expand_tilde_home(model_dir, tmp, sizeof tmp, kl_home());
        if (kc_set(kc, "model.dir", tmp) != 0) {
            snprintf(err, errcap, "Неверный каталог моделей.");
            return -1;
        }
    }
    if (ps_form_set(cfg, f, nf, "model", "Модель", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "ctx", "Размер контекста", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "mode", "Режим", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "place", "Раскладка устройств", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "lang", "Язык интерфейса", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "wake_word", "Слово вызова", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "asr_model", "Модель распознавания", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "speak_max", "Лимит озвучки", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "dict_hold", "Удержание диктовки", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "dict_silence", "Пауза диктовки", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "temp", "Температура", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "top_k", "top_k", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "top_p", "top_p", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "min_p", "min_p", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "repeat", "Штраф повторов", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "repeat_last", "Окно повторов", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "n_predict", "Макс. новых токенов", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "max_steps", "Раундов инструментов", bad, sizeof bad) ||
        ps_form_set(cfg, f, nf, "compact_pct", "Сжатие при % контекста", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "hands_free", "Голосовой режим", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "speak", "Озвучка ответов", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "speak_auto", "Автоозвучка", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "barge_in", "Перебивание по слову", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "asr_auto_pull", "Автоскачивание ASR", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "think", "Показ размышлений", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "greedy", "Жадная выборка", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "stats", "Статистика", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "allow_tools", "Инструменты без спроса", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "compact", "Автосжатие", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "mcp", "MCP", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "log", "Журнал сессии", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "snap", "KV-снимки", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "mouse", "Мышь", bad, sizeof bad) ||
        ps_form_bool(cfg, f, nf, "update_check", "Проверка обновлений", bad, sizeof bad)) {
        *cfg = orig;
        snprintf(err, errcap, "Неверное значение: %s.", bad);
        return -1;
    }
    if (!cfg->model[0]) {
        *cfg = orig;
        snprintf(err, errcap, "Выберите модель.");
        return -1;
    }
    const char *dir = model_dir && *model_dir ? model_dir : kc->model_dir;
    char expdir[512], resolved[PATH_MAX];
    kl_expand_tilde_home(dir, expdir, sizeof expdir, kl_home());
    if (!ps_resolve_model(cfg->model, expdir, resolved, sizeof resolved)) {
        char want[256];
        snprintf(want, sizeof want, "%s", cfg->model);
        *cfg = orig;
        snprintf(err, errcap, "Модель «%s» не найдена в %s.", want, expdir);
        return -1;
    }
    chatc_set(cfg, "model", resolved);
    return 0;
}

static int ps_action_settings_save(int fd, const PsField *f, int nf) {
    ChatConfig cfg;
    KeplerConfig kc;
    ps_settings_load(&cfg, &kc);
    char err[600] = "";
    const char *model_dir = ps_get(f, nf, "model_dir");
    if (ps_apply_form(&cfg, &kc, f, nf, err, sizeof err) != 0) {
        return ps_redirect_to(fd, "/settings", err, 1);
    }
    if (ps_settings_save(&cfg, &kc, model_dir, err, sizeof err) != 0) {
        return ps_redirect_to(fd, "/settings", err, 1);
    }
    char notice[PS_NOTICE_CAP + 1];
    snprintf(notice, sizeof notice,
             "Настройки сохранены. Модель: %s, контекст: %d.",
             cfg.model, cfg.ctx);
    PsEngine e;
    ps_engine_query(&e);
    if (e.running && cfg.model[0]) {
        char name[300] = "", eerr[300] = "";
        if (chat_engine_set_default(e.port, cfg.model, name, sizeof name,
                                    eerr, sizeof eerr) == 0) {
            size_t l = strlen(notice);
            snprintf(notice + l, sizeof notice - l,
                     " Движок: модель по умолчанию обновлена.");
        } else {
            size_t l = strlen(notice);
            snprintf(notice + l, sizeof notice - l,
                     " Движок не принял модель по умолчанию: %s.", eerr);
        }
    }
    return ps_redirect_to(fd, "/settings", notice, 0);
}

static int ps_action_preset(int fd, const PsField *f, int nf) {
    const char *preset = ps_get(f, nf, "preset");
    if (!preset || (strcmp(preset, "voice") && strcmp(preset, "text"))) {
        return ps_redirect_to(fd, "/settings", "Неизвестный пресет.", 1);
    }
    ChatConfig cfg;
    KeplerConfig kc;
    ps_settings_load(&cfg, &kc);
    int voice = !strcmp(preset, "voice");
    const char *vals[][2] = {
        { "hands_free", voice ? "on" : "off" },
        { "speak", voice ? "on" : "off" },
        { "speak_auto", voice ? "on" : "off" },
        { "barge_in", "off" },
        { "asr_auto_pull", voice ? "on" : "off" },
        { "dict_hold", "auto" },
        { "mode", voice ? "agent" : "chat" },
        { "place", "auto" },
        { "wake_word", voice ? "кеплер" : "" },
    };
    for (size_t i = 0; i < sizeof vals / sizeof vals[0]; i++)
        chatc_set(&cfg, vals[i][0], vals[i][1]);
    char err[600] = "";
    if (ps_settings_save(&cfg, &kc, NULL, err, sizeof err) != 0)
        return ps_redirect_to(fd, "/settings", err, 1);
    return ps_redirect_to(fd, "/settings",
                          voice ? "Пресет «Голосовой ассистент» применён: "
                                  "hands-free, слово «кеплер», озвучка и агент."
                                : "Пресет «Только текст» применён: голос выключен.",
                          0);
}

static int ps_action_engine(int fd, const PsField *f, int nf) {
    const char *action = ps_get(f, nf, "action");
    PsEngine e;
    ps_engine_query(&e);
    if (!e.running) {
        return ps_redirect_to(fd, "/settings",
                              "Резидентный движок не запущен. Запустите: "
                              "kepler serve start", 1);
    }
    const char *model = ps_get(f, nf, "model");
    const char *ctxs = ps_get(f, nf, "ctx");
    int ctx = ctxs ? atoi(ctxs) : 0;
    char notice[PS_NOTICE_CAP + 1];
    char err[512] = "";
    if (!action) {
        return ps_redirect_to(fd, "/settings", "Неизвестное действие.", 1);
    }
    if (!strcmp(action, "unload")) {
        if (chat_engine_unload(e.port, NULL, err, sizeof err) != 0)
            return ps_redirect_to(fd, "/settings",
                                  err[0] ? err : "Не удалось выгрузить модель.", 1);
        return ps_redirect_to(fd, "/settings",
                              "Модель выгружена; движок остаётся запущенным.", 0);
    }
    if (!model || !*model) {
        return ps_redirect_to(fd, "/settings", "Сначала выберите модель.", 1);
    }
    if (!strcmp(action, "load")) {
        char resolved[PATH_MAX] = "";
        if (chat_engine_load(e.port, model, ctx > 0 ? ctx : 0, resolved,
                             sizeof resolved, err, sizeof err) != 0) {
            snprintf(notice, sizeof notice, "Не удалось загрузить модель: %s",
                     err[0] ? err : "ошибка движка");
            return ps_redirect_to(fd, "/settings", notice, 1);
        }
        snprintf(notice, sizeof notice, "Модель загружена: %s.", model);
        return ps_redirect_to(fd, "/settings", notice, 0);
    }
    if (!strcmp(action, "default")) {
        char name[300] = "";
        if (chat_engine_set_default(e.port, model, name, sizeof name, err,
                                    sizeof err) != 0) {
            snprintf(notice, sizeof notice,
                     "Не удалось сменить модель по умолчанию: %s",
                     err[0] ? err : "ошибка движка");
            return ps_redirect_to(fd, "/settings", notice, 1);
        }
        ChatConfig cfg;
        KeplerConfig kc;
        ps_settings_load(&cfg, &kc);
        chatc_set(&cfg, "model", model);
        if (ctx > 0) {
            char cb[32];
            snprintf(cb, sizeof cb, "%d", ctx);
            chatc_set(&cfg, "ctx", cb);
        }
        if (ps_settings_save(&cfg, &kc, NULL, err, sizeof err) != 0)
            return ps_redirect_to(fd, "/settings", err, 1);
        snprintf(notice, sizeof notice,
                 "Модель по умолчанию: %s (сохранено в конфиг).",
                 name[0] ? name : model);
        return ps_redirect_to(fd, "/settings", notice, 0);
    }
    return ps_redirect_to(fd, "/settings", "Неизвестное действие.", 1);
}

static void ps_html_esc(KlBuf *b, const char *s) {
    ps_escape(b, s ? s : "");
}

static void ps_html_opt(KlBuf *b, const char *value, const char *label,
                        const char *cur) {
    kl_buf_s(b, "<option value=\"");
    ps_html_esc(b, value);
    kl_buf_s(b, "\"");
    if (cur && !strcmp(cur, value)) kl_buf_s(b, " selected");
    kl_buf_s(b, ">");
    ps_html_esc(b, label);
    kl_buf_s(b, "</option>");
}

static void ps_html_check(KlBuf *b, const char *name, const char *label,
                          const char *hint, int on) {
    kl_buf_addf(b, "<label class=\"check\"><input type=\"checkbox\" name=\"%s\" "
                   "value=\"on\"%s><span><b>%s</b>", name,
                on ? " checked" : "", label);
    if (hint && *hint) {
        kl_buf_s(b, "<small>");
        ps_html_esc(b, hint);
        kl_buf_s(b, "</small>");
    }
    kl_buf_s(b, "</span></label>\n");
}

static int ps_render_settings(int fd, const char *csrf, const char *notice,
                              int notice_error) {
    ChatConfig cfg;
    KeplerConfig kc;
    ps_settings_load(&cfg, &kc);
    PsEngine eng;
    ps_engine_query(&eng);
    long long now = (long long)time(NULL);

    KlBuf b = {0};
    kl_buf_s(&b,
        "<!DOCTYPE html>\n<html lang=\"ru\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>Настройки Kepler</title><style>\n"
        ":root{--bg:#f4f6fb;--card:#fff;--ink:#1d2433;--muted:#687386;"
        "--line:#dfe5f0;--accent:#4263eb;--soft:#eef2ff;--good:#1f7a4d;"
        "--bad:#b91c1c;--warn:#b45309}\n"
        "*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);"
        "font:15px/1.45 system-ui,-apple-system,'Segoe UI',Roboto,Arial,sans-serif}\n"
        "main{max-width:1000px;margin:0 auto;padding:24px 18px 64px}\n"
        "header{background:linear-gradient(135deg,#20305f,#4263eb);color:#fff;"
        "border-radius:16px;padding:20px 24px;margin-bottom:18px;"
        "box-shadow:0 8px 24px rgba(43,62,128,.18);display:flex;"
        "flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}\n"
        "header h1{margin:0;font-size:1.5rem}header .sub{opacity:.86;font-size:.9rem}\n"
        ".nav{display:flex;gap:8px;flex-wrap:wrap}.nav a{color:#fff;text-decoration:none;"
        "border:1px solid rgba(255,255,255,.45);border-radius:9px;padding:7px 12px;"
        "font-weight:600;font-size:.9rem;background:rgba(255,255,255,.1)}\n"
        ".nav a:hover{background:rgba(255,255,255,.22)}\n"
        "section{background:var(--card);border:1px solid var(--line);border-radius:14px;"
        "padding:16px 18px;margin-bottom:18px;box-shadow:0 2px 8px rgba(30,45,90,.04)}\n"
        "section h2{margin:0 0 4px;font-size:1.1rem}section .lead{color:var(--muted);"
        "font-size:.86rem;margin:0 0 14px}\n"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));"
        "gap:12px 16px;align-items:start}\n"
        ".grid .wide{grid-column:1/-1}\n"
        "label.field{display:flex;flex-direction:column;gap:5px;font-size:.82rem;"
        "color:var(--muted);font-weight:600}\n"
        "input[type=text],input[type=number],select{font:inherit;color:var(--ink);"
        "border:1px solid var(--line);border-radius:9px;padding:8px 10px;background:#fff;"
        "width:100%}\n"
        "input:focus,select:focus,button:focus-visible{outline:2px solid var(--accent);"
        "outline-offset:1px}\n"
        ".checks{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));"
        "gap:8px;margin-top:4px}\n"
        "label.check{display:flex;gap:9px;align-items:flex-start;border:1px solid var(--line);"
        "border-radius:10px;padding:9px 11px;background:#fbfcff;cursor:pointer;"
        "font-size:.88rem;font-weight:600}\n"
        "label.check:hover{border-color:#b9c6e6}\n"
        "label.check input{margin-top:3px;width:17px;height:17px;accent-color:var(--accent)}\n"
        "label.check small{display:block;color:var(--muted);font-weight:400;"
        "font-size:.78rem;margin-top:2px}\n"
        ".hint{color:var(--muted);font-size:.82rem;margin:8px 0 0}\n"
        ".hint code{background:var(--soft);border-radius:5px;padding:1px 5px}\n"
        "button{font:inherit;border:0;border-radius:9px;padding:9px 14px;"
        "background:var(--accent);color:#fff;font-weight:650;cursor:pointer}\n"
        "button:hover{filter:brightness(1.08)}button.ghost{background:#e5e7eb;color:var(--ink)}\n"
        "button.warn{background:#d97706}button.danger{background:#dc2626}\n"
        ".bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:14px}\n"
        ".presets{display:flex;flex-wrap:wrap;gap:8px}\n"
        ".notice{border-radius:12px;padding:11px 14px;margin:0 0 16px;background:#ecfdf5;"
        "color:#065f46;border:1px solid #a7f3d0;overflow-wrap:anywhere}\n"
        ".notice.error{background:#fef2f2;color:#991b1b;border-color:#fecaca}\n"
        ".engine{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));"
        "gap:10px;margin:8px 0 12px}\n"
        ".stat{background:#f8faff;border:1px solid var(--line);border-radius:10px;"
        "padding:10px 12px}.stat b{display:block;font-size:1.02rem;overflow-wrap:anywhere}"
        ".stat span{color:var(--muted);font-size:.78rem}\n"
        ".badge{display:inline-block;font-size:.75rem;font-weight:700;padding:2px 9px;"
        "border-radius:999px;background:#e5e7eb;color:#374151}\n"
        ".badge.ready{background:#dcfce7;color:#166534}"
        ".badge.loading{background:#dbeafe;color:#1d4ed8}"
        ".badge.idle{background:#fef3c7;color:#92400e}\n"
        "footer{color:var(--muted);font-size:.8rem;text-align:center;margin-top:22px}\n"
        "</style></head><body><main>\n");

    kl_buf_s(&b, "<header><div><h1>Настройки Kepler</h1>"
                 "<div class=\"sub\">Один раз сохраните — дальше запускайте "
                 "<code>kepler chat</code> без флагов.</div></div>"
                 "<nav class=\"nav\"><a href=\"/\">← Планировщик</a></nav></header>\n");
    if (notice && *notice) {
        kl_buf_s(&b, "<div class=\"notice");
        if (notice_error) kl_buf_s(&b, " error");
        kl_buf_s(&b, "\" role=\"status\">");
        ps_html_esc(&b, notice);
        kl_buf_s(&b, "</div>\n");
    }

    kl_buf_s(&b, "<form method=\"post\" action=\"/settings/save\" id=\"settings-form\">");
    kl_buf_s(&b, "<input type=\"hidden\" name=\"csrf\" value=\"");
    ps_html_esc(&b, csrf ? csrf : "");
    kl_buf_s(&b, "\">\n");

    // Engine card.
    kl_buf_s(&b, "<section><h2>Движок и модель</h2>"
                 "<p class=\"lead\">Резидентный движок загружает модель по запросу "
                 "и сам выгружает её после простоя. Модель и контекст ниже "
                 "сохраняются и в <code>kepler.conf</code>, и в <code>chat.conf</code>.</p>\n");
    if (!eng.running) {
        kl_buf_s(&b, "<p class=\"hint\">Резидентный движок не запущен. "
                     "Запустите его командой <code>kepler serve start</code> "
                     "(или включите сервис <code>kepler-serve.service</code>).</p>\n");
    } else {
        const char *st = eng.state[0] ? eng.state : "idle";
        const char *stlabel = !strcmp(st, "ready") ? "модель загружена"
                              : !strcmp(st, "loading") ? "загружается"
                              : "ожидает запрос";
        kl_buf_s(&b, "<div class=\"engine\">");
        kl_buf_addf(&b, "<div class=\"stat\"><span>Состояние</span><b>"
                        "<span class=\"badge %s\">%s</span> %s</b></div>",
                    st, st, stlabel);
        kl_buf_s(&b, "<div class=\"stat\"><span>Модель в памяти</span><b>");
        ps_html_esc(&b, eng.model[0] ? eng.model : "—");
        kl_buf_s(&b, "</b></div><div class=\"stat\"><span>По умолчанию</span><b>");
        ps_html_esc(&b, eng.default_name[0] ? eng.default_name : "—");
        kl_buf_addf(&b, "</b></div><div class=\"stat\"><span>Контекст / порт</span>"
                        "<b>%d / %d</b></div>", eng.ctx, eng.port);
        if (eng.idle_sec > 0) {
            kl_buf_addf(&b, "<div class=\"stat\"><span>Автовыгрузка</span>"
                            "<b>через %d с простоя</b></div>", eng.idle_sec);
        }
        if (eng.expires_at > 0 && eng.expires_at > now) {
            kl_buf_addf(&b, "<div class=\"stat\"><span>До выгрузки</span>"
                            "<b>%lld с</b></div>", eng.expires_at - now);
        }
        kl_buf_s(&b, "</div>\n<div class=\"bar\">"
                     "<button type=\"submit\" formaction=\"/settings/engine\" "
                     "name=\"action\" value=\"load\">Загрузить модель сейчас</button>"
                     "<button type=\"submit\" class=\"warn\" "
                     "formaction=\"/settings/engine\" name=\"action\" value=\"unload\">"
                     "Выгрузить модель</button>"
                     "<button type=\"submit\" class=\"ghost\" "
                     "formaction=\"/settings/engine\" name=\"action\" value=\"default\">"
                     "Сделать моделью по умолчанию</button></div>\n");
    }
    kl_buf_s(&b, "</section>\n");

    // Model and context.
    kl_buf_s(&b, "<section><h2>Модель и контекст</h2>"
                 "<p class=\"lead\">Основная модель, окно контекста и раскладка "
                 "устройств. Список моделей строится по каталогу <code>model_dir</code>.</p>"
                 "<div class=\"grid\">\n");
    kl_buf_s(&b, "<label class=\"field\">Модель<select name=\"model\">");
    {
        ModelEntry ent[256];
        int n = model_scan_dir(kc.model_dir, ent, 256);
        int found = 0;
        char cur_name[256] = "";
        model_name_of_path(cfg.model, cur_name, sizeof cur_name);
        for (int i = 0; i < n; i++) {
            int sel = !strcmp(ent[i].path, cfg.model) ||
                      !strcmp(ent[i].name, cfg.model) ||
                      !strcmp(ent[i].name, cur_name);
            if (sel) found = 1;
            char lbl[300];
            snprintf(lbl, sizeof lbl, "%s (%.1f ГиБ)", ent[i].name,
                     (double)ent[i].size / (1024.0 * 1024.0 * 1024.0));
            kl_buf_s(&b, "<option value=\"");
            ps_html_esc(&b, ent[i].path);
            kl_buf_s(&b, "\"");
            if (sel) kl_buf_s(&b, " selected");
            kl_buf_s(&b, ">");
            ps_html_esc(&b, lbl);
            kl_buf_s(&b, "</option>");
        }
        if (!found && cfg.model[0]) ps_html_opt(&b, cfg.model, cfg.model, cfg.model);
        if (!n && !cfg.model[0]) ps_html_opt(&b, "", "— моделей не найдено —", "");
    }
    kl_buf_s(&b, "</select></label>\n");
    kl_buf_s(&b, "<label class=\"field\">Каталог моделей (model_dir)<input type=\"text\" "
                 "name=\"model_dir\" maxlength=\"511\" value=\"");
    ps_html_esc(&b, kc.model_dir);
    kl_buf_s(&b, "\"></label>\n");
    kl_buf_s(&b, "<label class=\"field\">Размер контекста (ctx)<input type=\"number\" "
                 "name=\"ctx\" min=\"0\" max=\"131072\" step=\"512\" value=\"");
    kl_buf_addf(&b, "%d", cfg.ctx);
    kl_buf_s(&b, "\"></label>\n");
    kl_buf_s(&b, "<label class=\"field\">Режим чата<select name=\"mode\">");
    ps_html_opt(&b, "chat", "chat — обычный чат", cfg.mode);
    ps_html_opt(&b, "agent", "agent — инструменты и агент", cfg.mode);
    ps_html_opt(&b, "plan", "plan — планирование", cfg.mode);
    kl_buf_s(&b, "</select></label>\n");
    kl_buf_s(&b, "<label class=\"field\">Раскладка устройств<select name=\"place\">");
    ps_html_opt(&b, "auto", "auto — авто", cfg.place);
    ps_html_opt(&b, "voice_gpu", "voice_gpu — голос на GPU", cfg.place);
    ps_html_opt(&b, "voice_cpu", "voice_cpu — голос на CPU", cfg.place);
    ps_html_opt(&b, "llm_cpu", "llm_cpu — LLM на CPU", cfg.place);
    ps_html_opt(&b, "sequential", "sequential — по очереди", cfg.place);
    kl_buf_s(&b, "</select></label>\n");
    kl_buf_s(&b, "<label class=\"field\">Язык интерфейса<select name=\"lang\">");
    ps_html_opt(&b, "ru", "Русский", cfg.lang);
    ps_html_opt(&b, "en", "English", cfg.lang);
    kl_buf_s(&b, "</select></label>\n</div></section>\n");

    // Voice.
    kl_buf_s(&b, "<section><h2>Голос и hands-free</h2>"
                 "<p class=\"lead\">Слово вызова включает микрофон: скажите "
                 "«кеплер …», получите ответ голосом. Пресет ниже включает всё "
                 "оптимальное одной кнопкой.</p>\n"
                 "<div class=\"presets\">"
                 "<button type=\"submit\" formaction=\"/settings/preset\" "
                 "name=\"preset\" value=\"voice\">Голосовой ассистент</button>"
                 "<button type=\"submit\" class=\"ghost\" formaction=\"/settings/preset\" "
                 "name=\"preset\" value=\"text\">Только текст</button></div>\n"
                 "<div class=\"grid\" style=\"margin-top:14px\">\n");
    kl_buf_s(&b, "<label class=\"field\">Слово вызова (wake word)<input type=\"text\" "
                 "name=\"wake_word\" maxlength=\"63\" placeholder=\"кеплер\" value=\"");
    ps_html_esc(&b, cfg.wake_word);
    kl_buf_s(&b, "\"></label>\n");
    kl_buf_s(&b, "<label class=\"field\">Модель распознавания речи (ASR)<select name=\"asr_model\">");
    {
        int found = 0;
        for (size_t i = 0; i < sizeof PS_ASR_MODELS / sizeof PS_ASR_MODELS[0]; i++) {
            if (!strcmp(PS_ASR_MODELS[i], cfg.asr_model)) found = 1;
            ps_html_opt(&b, PS_ASR_MODELS[i], PS_ASR_MODELS[i], cfg.asr_model);
        }
        if (!found && cfg.asr_model[0])
            ps_html_opt(&b, cfg.asr_model, cfg.asr_model, cfg.asr_model);
    }
    kl_buf_s(&b, "</select></label>\n");
    kl_buf_s(&b, "<label class=\"field\">Лимит озвучки, символов (0 = без лимита)"
                 "<input type=\"number\" name=\"speak_max\" min=\"0\" value=\"");
    kl_buf_addf(&b, "%d", cfg.speak_max);
    kl_buf_s(&b, "\"></label>\n");
    kl_buf_s(&b, "<label class=\"field\">Диктовка: удержание строки<select name=\"dict_hold\">");
    ps_html_opt(&b, "auto", "auto — в agent/plan", cfg.dict_hold < 0 ? "auto" : cfg.dict_hold ? "on" : "off");
    ps_html_opt(&b, "on", "всегда", cfg.dict_hold < 0 ? "auto" : cfg.dict_hold ? "on" : "off");
    ps_html_opt(&b, "off", "никогда", cfg.dict_hold < 0 ? "auto" : cfg.dict_hold ? "on" : "off");
    kl_buf_s(&b, "</select></label>\n");
    kl_buf_s(&b, "<label class=\"field\">Пауза конца диктовки, мс (0 = 700)"
                 "<input type=\"number\" name=\"dict_silence\" min=\"0\" max=\"10000\" value=\"");
    kl_buf_addf(&b, "%d", cfg.dict_silence);
    kl_buf_s(&b, "\"></label>\n</div>\n<div class=\"checks\">\n");
    ps_html_check(&b, "hands_free", "Голосовой режим (hands-free)",
                  "слушать микрофон сразу при запуске", cfg.hands_free);
    ps_html_check(&b, "speak", "Озвучка ответов (TTS)", "кнопка Ctrl+T и /speak",
                  cfg.speak);
    ps_html_check(&b, "speak_auto", "Озвучивать автоматически",
                  "каждый ответ сразу голосом", cfg.speak_auto);
    ps_html_check(&b, "barge_in", "Перебивать по слову вызова (barge-in)",
                  "без AEC может слышать свой голос", cfg.barge_in);
    ps_html_check(&b, "asr_auto_pull", "Скачивать модель речи при первом запуске",
                  "иначе спросит/попросит kepler voice pull", cfg.asr_auto_pull);
    kl_buf_s(&b, "</div>\n<p class=\"hint\">Слово вызова «кеплер» работает через "
                 "распознавание речи; пустое поле или <code>any</code> принимает "
                 "любую фразу. Модели речи ставятся командой "
                 "<code>kepler voice pull</code>.</p></section>\n");

    // Generation.
    kl_buf_s(&b, "<section><h2>Генерация</h2><div class=\"grid\">\n");
    struct { const char *key, *label, *fmt; double val; } nums[] = {
        { "temp", "Температура", "%g", cfg.temp },
        { "top_k", "top_k", "%d", (double)cfg.top_k },
        { "top_p", "top_p", "%g", cfg.top_p },
        { "min_p", "min_p", "%g", cfg.min_p },
        { "repeat", "Штраф повторов", "%g", cfg.repeat_penalty },
        { "repeat_last", "Окно повторов", "%d", (double)cfg.repeat_last },
        { "n_predict", "Макс. новых токенов", "%d", (double)cfg.n_predict },
    };
    for (size_t i = 0; i < sizeof nums / sizeof nums[0]; i++) {
        char val[64];
        snprintf(val, sizeof val, nums[i].fmt, nums[i].val);
        kl_buf_addf(&b, "<label class=\"field\">%s<input type=\"number\" "
                        "name=\"%s\" step=\"any\" value=\"", nums[i].label,
                    nums[i].key);
        ps_html_esc(&b, val);
        kl_buf_s(&b, "\"></label>\n");
    }
    kl_buf_s(&b, "</div>\n<div class=\"checks\">\n");
    ps_html_check(&b, "think", "Показывать размышления", NULL, cfg.think);
    ps_html_check(&b, "greedy", "Жадная выборка", NULL, cfg.greedy);
    ps_html_check(&b, "stats", "Строка статистики", NULL, cfg.stats);
    kl_buf_s(&b, "</div></section>\n");

    // Tools and extras.
    kl_buf_s(&b, "<section><h2>Инструменты и дополнительные</h2><div class=\"grid\">\n");
    kl_buf_s(&b, "<label class=\"field\">Раундов инструментов за ход (0 = без лимита)"
                 "<input type=\"number\" name=\"max_steps\" min=\"0\" value=\"");
    kl_buf_addf(&b, "%d", cfg.max_steps);
    kl_buf_s(&b, "\"></label>\n");
    kl_buf_s(&b, "<label class=\"field\">Сжатие контекста при % (50–99)"
                 "<input type=\"number\" name=\"compact_pct\" min=\"50\" max=\"99\" value=\"");
    kl_buf_addf(&b, "%d", cfg.compact_pct);
    kl_buf_s(&b, "\"></label>\n</div>\n<div class=\"checks\">\n");
    ps_html_check(&b, "compact", "Автосжатие контекста", NULL, cfg.compact);
    ps_html_check(&b, "allow_tools", "Инструменты без спроса",
                  "осторожно: включает авто-одобрение", cfg.allow_tools);
    ps_html_check(&b, "mcp", "MCP-инструменты", NULL, cfg.mcp);
    ps_html_check(&b, "log", "Журнал сессии", NULL, cfg.log);
    ps_html_check(&b, "snap", "KV-снимки для /resume", NULL, cfg.snap);
    ps_html_check(&b, "mouse", "Мышь в терминале", NULL, cfg.mouse);
    ps_html_check(&b, "update_check", "Проверять обновления", NULL, cfg.update_check);
    kl_buf_s(&b, "</div></section>\n");

    kl_buf_s(&b, "<div class=\"bar\"><button type=\"submit\">Сохранить настройки</button>"
                 "<span class=\"hint\">Файлы: <code>");
    {
        char up[1024] = "";
        chatc_user_path(up, sizeof up);
        ps_html_esc(&b, up);
    }
    kl_buf_s(&b, "</code> и <code>");
    ps_html_esc(&b, kc_path());
    kl_buf_s(&b, "</code></span></div>\n</form>\n"
                 "<footer>KeplerAI · локальный интерфейс на 127.0.0.1 · "
                 "все изменения сохраняются на диск</footer>\n"
                 "</main></body></html>\n");
    int rc = ps_send_html(fd, 200, "OK", b.p ? b.p : "");
    kl_buf_free(&b);
    return rc;
}

// ---- handlers ----

static int ps_now_ym(long long now, int *year, int *month) {
    time_t t = (time_t)now;
    struct tm tm;
    if (!localtime_r(&t, &tm)) return -1;
    *year = tm.tm_year + 1900;
    *month = tm.tm_mon + 1;
    return 0;
}

static int ps_redirect(int fd, int year, int month, const char *notice,
                       int is_error) {
    char clipped[PS_NOTICE_CAP + 1];
    ps_clip(clipped, sizeof clipped, notice ? notice : "");
    char *enc = ps_url_encode(clipped);
    if (!enc) return ps_error_page(fd, 500, "Internal Server Error",
                                   "Недостаточно памяти.");
    char loc[2048];
    int n = snprintf(loc, sizeof loc, "/?month=%04d-%02d&notice=%s%s",
                     year, month, enc, is_error ? "&level=error" : "");
    free(enc);
    if (n < 0 || (size_t)n >= sizeof loc)
        return ps_error_page(fd, 500, "Internal Server Error",
                             "Слишком длинное уведомление.");
    char extra[2300];
    int en = snprintf(extra, sizeof extra, "Location: %s\r\n", loc);
    if (en < 0 || (size_t)en >= sizeof extra)
        return ps_error_page(fd, 500, "Internal Server Error",
                             "Слишком длинный заголовок.");
    return ps_send(fd, 303, "See Other", "text/plain; charset=utf-8", extra,
                   "See Other\n", 10);
}

static int ps_render_page(int fd, long long now, int year, int month,
                          const char *csrf, const char *notice,
                          int notice_error) {
    AgentScheduleSnapshot sched;
    AgentQueueSnapshot queue;
    memset(&sched, 0, sizeof sched);
    memset(&queue, 0, sizeof queue);
    char *err = NULL;
    if (agent_schedule_snapshot(now, 100, &sched, &err) != 0 ||
        agent_queue_snapshot(now, NULL, &queue, &err) != 0) {
        ps_error_page(fd, 500, "Internal Server Error",
                      ps_api_err(err));
        free(err);
        agent_schedule_snapshot_free(&sched);
        agent_queue_snapshot_free(&queue);
        return -1;
    }
    AgentPlannerOptions opts;
    memset(&opts, 0, sizeof opts);
    opts.interactive = 1;
    opts.served = 1;
    opts.revision = ps_revision(&sched, &queue);
    opts.csrf = csrf;
    opts.notice = notice;
    opts.notice_is_error = notice_error;
    char *html = agent_planner_render_html_ex(now, year, month, &sched, &queue,
                                              &opts, &err);
    agent_schedule_snapshot_free(&sched);
    agent_queue_snapshot_free(&queue);
    if (!html) {
        ps_error_page(fd, 500, "Internal Server Error", ps_api_err(err));
        free(err);
        return -1;
    }
    int rc = ps_send_html(fd, 200, "OK", html);
    free(html);
    return rc;
}

static int ps_revision_json(int fd, long long now) {
    AgentScheduleSnapshot sched;
    AgentQueueSnapshot queue;
    memset(&sched, 0, sizeof sched);
    memset(&queue, 0, sizeof queue);
    char *err = NULL;
    if (agent_schedule_snapshot(now, 100, &sched, &err) != 0 ||
        agent_queue_snapshot(now, NULL, &queue, &err) != 0) {
        ps_json_error(fd, 500, "Internal Server Error", ps_api_err(err));
        free(err);
        agent_schedule_snapshot_free(&sched);
        agent_queue_snapshot_free(&queue);
        return -1;
    }
    unsigned long long rev = ps_revision(&sched, &queue);
    agent_schedule_snapshot_free(&sched);
    agent_queue_snapshot_free(&queue);
    char json[128];
    snprintf(json, sizeof json, "{\"revision\":\"%016llx\"}\n", rev);
    return ps_send_json(fd, 200, "OK", json);
}

static int ps_handle_get(int fd, const PsRequest *r, const char *csrf) {
    long long now = (long long)time(NULL);
    PsField *qf = NULL;
    int nqf = 0;
    int qstatus = 0;
    if (r->query && ps_parse_fields(r->query, strlen(r->query), &qf, &nqf) != 0) {
        ps_error_page(fd, 400, "Bad Request", "Некорректная строка запроса.");
        return -1;
    }
    int rc = 0;
    if (!strcmp(r->path, "/")) {
        int year = 0, month = 0;
        const char *m = ps_get(qf, nqf, "month");
        if (m) {
            if (ps_parse_month(m, &year, &month) != 0) {
                ps_error_page(fd, 400, "Bad Request",
                              "Некорректный месяц (ожидается YYYY-MM).");
                rc = -1;
                goto done;
            }
        } else if (ps_now_ym(now, &year, &month) != 0) {
            ps_error_page(fd, 500, "Internal Server Error",
                          "Не удалось определить локальную дату.");
            rc = -1;
            goto done;
        }
        const char *notice = ps_get(qf, nqf, "notice");
        const char *level = ps_get(qf, nqf, "level");
        int is_err = level && !strcmp(level, "error");
        char clipped[PS_NOTICE_CAP + 1];
        if (notice) ps_clip(clipped, sizeof clipped, notice);
        else clipped[0] = 0;
        rc = ps_render_page(fd, now, year, month, csrf,
                            clipped[0] ? clipped : NULL, is_err);
    } else if (!strcmp(r->path, "/api/revision")) {
        rc = ps_revision_json(fd, now);
    } else if (!strcmp(r->path, "/settings")) {
        const char *notice = ps_get(qf, nqf, "notice");
        const char *level = ps_get(qf, nqf, "level");
        int is_err = level && !strcmp(level, "error");
        char clipped[PS_NOTICE_CAP + 1];
        if (notice) ps_clip(clipped, sizeof clipped, notice);
        else clipped[0] = 0;
        rc = ps_render_settings(fd, csrf, clipped[0] ? clipped : NULL, is_err);
    } else if (!strcmp(r->path, "/favicon.ico")) {
        rc = ps_send(fd, 204, "No Content", "text/plain", NULL, "", 0);
    } else {
        ps_error_page(fd, 404, "Not Found", "Страница не найдена.");
        rc = -1;
    }
done:
    (void)qstatus;
    ps_fields_free(qf, nqf);
    return rc;
}

static int ps_query_month(const PsRequest *r, long long now, int *year, int *month) {
    if (ps_now_ym(now, year, month) != 0) return -1;
    if (!r->query || !*r->query) return 0;
    PsField *qf = NULL;
    int nqf = 0;
    if (ps_parse_fields(r->query, strlen(r->query), &qf, &nqf) != 0)
        return 0;                // actions fall back to the current month
    const char *m = ps_get(qf, nqf, "month");
    if (m) {
        int y = 0, mo = 0;
        if (ps_parse_month(m, &y, &mo) == 0) {
            *year = y;
            *month = mo;
        }
    }
    ps_fields_free(qf, nqf);
    return 0;
}

static void ps_strip_newline(char *s) {
    if (s) {
        size_t n = strlen(s);
        while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = 0;
    }
}

static int ps_action_add(int fd, long long now, const char *csrf,
                         const PsRequest *r, const PsField *f, int nf,
                         int year, int month) {
    if (!ps_csrf_ok(ps_get(f, nf, "csrf"), csrf)) {
        ps_error_page(fd, 403, "Forbidden",
                      "Неверный или отсутствующий CSRF-токен.");
        return -1;
    }
    const char *title = ps_get(f, nf, "title");
    const char *message = ps_get(f, nf, "message");
    const char *mode = ps_get(f, nf, "mode");
    if (!mode) mode = "in";
    const char *every_s = ps_get(f, nf, "every");
    long long every = 0;
    char notice[PS_NOTICE_CAP + 1];
    int is_err = 0;
    long long id = 0;
    char *out = NULL, *err = NULL;
    if (every_s && *every_s) {
        if (ps_parse_duration(every_s, 0, &every) != 0) {
            snprintf(notice, sizeof notice,
                     "Неверный интервал повтора: укажите например 30m, 2h или 1d.");
            return ps_redirect(fd, year, month, notice, 1);
        }
    }
    int rc;
    if (!strcmp(mode, "cron")) {
        if (every_s && *every_s) {
            snprintf(notice, sizeof notice,
                     "Повтор нельзя задавать вместе с cron-расписанием.");
            return ps_redirect(fd, year, month, notice, 1);
        }
        const char *cron = ps_get(f, nf, "cron");
        rc = agent_schedule_add_cron(title, message, cron, now, &id, 1,
                                     &out, &err);
    } else if (!strcmp(mode, "in")) {
        long long in = 0;
        if (ps_parse_duration(ps_get(f, nf, "in"), 0, &in) != 0 ||
            in > LLONG_MAX - now) {
            snprintf(notice, sizeof notice,
                     "Неверный интервал: укажите например 30s, 5m, 2h или 1d.");
            return ps_redirect(fd, year, month, notice, 1);
        }
        rc = agent_schedule_add(title, message, now + in, every, now, &id, 1,
                                &out, &err);
    } else if (!strcmp(mode, "at")) {
        long long due = 0;
        if (ps_parse_local_time(ps_get(f, nf, "at"), &due) != 0) {
            snprintf(notice, sizeof notice,
                     "Укажите корректные локальные дату и время.");
            return ps_redirect(fd, year, month, notice, 1);
        }
        rc = agent_schedule_add(title, message, due, every, now, &id, 1,
                                &out, &err);
    } else {
        snprintf(notice, sizeof notice, "Неизвестный режим напоминания.");
        return ps_redirect(fd, year, month, notice, 1);
    }
    if (rc == 0) {
        snprintf(notice, sizeof notice, "Напоминание #%lld добавлено.", id);
    } else {
        is_err = 1;
        ps_clip(notice, sizeof notice, ps_api_err(err));
    }
    free(out);
    free(err);
    (void)r;
    return ps_redirect(fd, year, month, notice, is_err);
}

static int ps_action_cancel(int fd, int year, int month, const char *csrf,
                            const PsField *f, int nf, int queue) {
    if (!ps_csrf_ok(ps_get(f, nf, "csrf"), csrf)) {
        ps_error_page(fd, 403, "Forbidden",
                      "Неверный или отсутствующий CSRF-токен.");
        return -1;
    }
    long long id = 0;
    char notice[PS_NOTICE_CAP + 1];
    if (ps_parse_id(ps_get(f, nf, "id"), &id) != 0) {
        snprintf(notice, sizeof notice, "Некорректный номер задания.");
        return ps_redirect(fd, year, month, notice, 1);
    }
    char *out = NULL, *err = NULL;
    int rc = queue ? agent_queue_cancel(id, 1, &out, &err)
                   : agent_schedule_cancel(id, 1, &out, &err);
    int is_err = rc != 0;
    if (rc == 0) {
        snprintf(notice, sizeof notice, queue ? "Задача #%lld удалена."
                                              : "Напоминание #%lld отменено.",
                 id);
    } else {
        ps_clip(notice, sizeof notice, ps_api_err(err));
    }
    free(out);
    free(err);
    return ps_redirect(fd, year, month, notice, is_err);
}

static int ps_action_run(int fd, long long now, int year, int month,
                         const char *csrf, const PsField *f, int nf) {
    if (!ps_csrf_ok(ps_get(f, nf, "csrf"), csrf)) {
        ps_error_page(fd, 403, "Forbidden",
                      "Неверный или отсутствующий CSRF-токен.");
        return -1;
    }
    AgentScheduleRunStats st;
    memset(&st, 0, sizeof st);
    char *out = NULL, *err = NULL;
    char notice[PS_NOTICE_CAP + 1];
    int rc = agent_schedule_run_ex(now, &st, 1, NULL, NULL, &out, &err);
    int is_err = rc != 0;
    if (rc == 0) {
        snprintf(notice, sizeof notice,
                 "Сработало: %d, уведомлено: %d, не уведомлено: %d.",
                 st.fired, st.notified, st.notify_failed);
    } else {
        ps_clip(notice, sizeof notice, ps_api_err(err));
    }
    free(out);
    free(err);
    return ps_redirect(fd, year, month, notice, is_err);
}

static int ps_action_clear(int fd, int year, int month, const char *csrf,
                           const PsField *f, int nf) {
    if (!ps_csrf_ok(ps_get(f, nf, "csrf"), csrf)) {
        ps_error_page(fd, 403, "Forbidden",
                      "Неверный или отсутствующий CSRF-токен.");
        return -1;
    }
    char *out = NULL, *err = NULL;
    char notice[PS_NOTICE_CAP + 1];
    int rc = agent_queue_clear(1, &out, &err);
    int is_err = rc != 0;
    if (rc == 0) {
        snprintf(notice, sizeof notice,
                 "Завершённые задачи удалены.");
    } else {
        ps_clip(notice, sizeof notice, ps_api_err(err));
    }
    free(out);
    free(err);
    return ps_redirect(fd, year, month, notice, is_err);
}

static int ps_handle_post(int fd, const PsRequest *r, const char *csrf) {
    static const char *const routes[] = {
        "/schedule/add", "/schedule/cancel", "/schedule/run",
        "/queue/cancel", "/queue/clear",
        "/settings/save", "/settings/preset", "/settings/engine"
    };
    int route = -1;
    for (int i = 0; i < 8; i++)
        if (!strcmp(r->path, routes[i])) { route = i; break; }
    if (route < 0) {
        ps_error_page(fd, 404, "Not Found", "Страница не найдена.");
        return -1;
    }
    // Content-Type must be application/x-www-form-urlencoded.
    const char *ct = NULL;
    // ps_read_request does not retain headers, so the handler only sees the
    // decoded body. Be strict about what the body looks like instead: a form
    // body without '=' and token is rejected by the CSRF check below. We do
    // accept standard browser form posts and fetch FormData posts alike.
    (void)ct;
    PsField *f = NULL;
    int nf = 0;
    if (ps_parse_fields(r->body ? r->body : "", r->body_len, &f, &nf) != 0) {
        ps_error_page(fd, 400, "Bad Request", "Некорректные данные формы.");
        return -1;
    }
    if (!ps_csrf_ok(ps_get(f, nf, "csrf"), csrf)) {
        ps_error_page(fd, 403, "Forbidden",
                      "Неверный или отсутствующий CSRF-токен.");
        ps_fields_free(f, nf);
        return -1;
    }
    long long now = (long long)time(NULL);
    int year = 0, month = 0;
    if (ps_query_month(r, now, &year, &month) != 0) {
        ps_error_page(fd, 500, "Internal Server Error",
                      "Не удалось определить локальную дату.");
        ps_fields_free(f, nf);
        return -1;
    }
    int rc;
    switch (route) {
    case 0: rc = ps_action_add(fd, now, csrf, r, f, nf, year, month); break;
    case 1: rc = ps_action_cancel(fd, year, month, csrf, f, nf, 0); break;
    case 2: rc = ps_action_run(fd, now, year, month, csrf, f, nf); break;
    case 3: rc = ps_action_cancel(fd, year, month, csrf, f, nf, 1); break;
    case 4: rc = ps_action_clear(fd, year, month, csrf, f, nf); break;
    case 5: rc = ps_action_settings_save(fd, f, nf); break;
    case 6: rc = ps_action_preset(fd, f, nf); break;
    default: rc = ps_action_engine(fd, f, nf); break;
    }
    ps_fields_free(f, nf);
    return rc;
}

int planner_serve_conn(int fd, const char *csrf, const volatile sig_atomic_t *stop) {
    PsRequest r;
    int status = 400;
    if (ps_read_request(fd, stop, &r, &status) != 0) {
        if (status != 0) {
            const char *reason = "Bad Request";
            const char *msg = "Некорректный HTTP-запрос.";
            if (status == 405) { reason = "Method Not Allowed"; msg = "Метод не поддерживается."; }
            else if (status == 408) { reason = "Request Timeout"; msg = "Истекло время ожидания запроса."; }
            else if (status == 413) { reason = "Payload Too Large"; msg = "Слишком большое тело запроса."; }
            else if (status == 414) { reason = "URI Too Long"; msg = "Слишком длинный URL."; }
            else if (status == 431) { reason = "Request Header Fields Too Large"; msg = "Слишком длинные заголовки."; }
            else if (status == 500) { reason = "Internal Server Error"; msg = "Недостаточно памяти."; }
            ps_error_page(fd, status, reason, msg);
        }
        ps_request_free(&r);
        return -1;
    }
    int rc = r.method == 0 ? ps_handle_get(fd, &r, csrf)
                           : ps_handle_post(fd, &r, csrf);
    ps_request_free(&r);
    return rc;
}

// ---- server loop ----

static volatile sig_atomic_t g_ps_stop = 0;

static void ps_sig_handler(int sig) {
    (void)sig;
    g_ps_stop = 1;
}

static void ps_make_csrf(char out[33]) {
    unsigned char b[16];
    int ok = 0;
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd >= 0) {
        size_t got = 0;
        while (got < sizeof b) {
            ssize_t r = read(fd, b + got, sizeof b - got);
            if (r < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (r == 0) break;
            got += (size_t)r;
        }
        if (got == sizeof b) ok = 1;
        close(fd);
    }
    if (!ok) {
        uint64_t x = (uint64_t)time(NULL) * 0x9e3779b97f4a7c15ULL ^
                     ((uint64_t)getpid() << 32) ^ (uintptr_t)b;
        for (size_t i = 0; i < sizeof b; i++) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            b[i] = (unsigned char)((x * 2685821657736338717ULL) >> 56);
        }
    }
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 16; i++) {
        out[i * 2] = hx[b[i] >> 4];
        out[i * 2 + 1] = hx[b[i] & 15];
    }
    out[32] = 0;
}

int planner_serve_run(int port, int json) {
    if (port < 0 || port > 65535) {
        fprintf(stderr, "kepler planner: --port must be between 0 and 65535\n");
        return 1;
    }
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        fprintf(stderr, "kepler planner: cannot create socket: %s\n",
                strerror(errno));
        return 1;
    }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((uint16_t)port);
    if (bind(lfd, (struct sockaddr *)&a, sizeof a) != 0) {
        fprintf(stderr, "kepler planner: cannot listen on 127.0.0.1:%d: %s\n",
                port, strerror(errno));
        close(lfd);
        return 1;
    }
    if (listen(lfd, 8) != 0) {
        fprintf(stderr, "kepler planner: cannot listen on 127.0.0.1:%d: %s\n",
                port, strerror(errno));
        close(lfd);
        return 1;
    }
    socklen_t alen = sizeof a;
    int bound_port = port;
    if (getsockname(lfd, (struct sockaddr *)&a, &alen) == 0)
        bound_port = ntohs(a.sin_port);
    char csrf[33];
    ps_make_csrf(csrf);
    g_ps_stop = 0;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = ps_sig_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    if (json) {
        printf("{\"format\":\"kepler-planner-serve\",\"url\":"
               "\"http://127.0.0.1:%d/\",\"port\":%d}\n",
               bound_port, bound_port);
    } else {
        printf("planner: serving http://127.0.0.1:%d/ (Ctrl-C to stop)\n",
               bound_port);
    }
    fflush(stdout);
    while (!g_ps_stop) {
        struct pollfd pfd = { lfd, POLLIN, 0 };
        int pr = poll(&pfd, 1, 250);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        if (!(pfd.revents & POLLIN)) {
            if (pfd.revents & (POLLERR | POLLNVAL)) break;
            continue;
        }
        int c = accept(lfd, NULL, NULL);
        if (c < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
                continue;
            break;
        }
        planner_serve_conn(c, csrf, &g_ps_stop);
        close(c);
    }
    close(lfd);
    return 0;
}
