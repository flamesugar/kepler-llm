// session_search.c — read-only streaming search and paging over JSONL
// chat journals. No SQLite, no sidecar index, no journal writes.
#define _POSIX_C_SOURCE 200809L

#include "session_search.h"
#include "session_log.h"
#include "kl_util.h"

#include <dirent.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define SS_MAX_TERMS 16
#define SS_TOK 96

static int ss_err(char **err, const char *fmt, ...) {
    if (!err) return -1;
    va_list ap;
    va_start(ap, fmt);
    char *s = kl_vasprintf(fmt, ap);
    va_end(ap);
    *err = s ? s : strdup("ERROR: out of memory.");
    return -1;
}

// ---- tokenizer -------------------------------------------------------------

typedef struct {
    char terms[SS_MAX_TERMS][SS_TOK];
    size_t lens[SS_MAX_TERMS];
    int chars[SS_MAX_TERMS];
    int n;
} QueryTerms;

static int ascii_alnum(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9');
}

static int cyr_pair(const unsigned char *p) {
    return (p[0] == 0xd0 || p[0] == 0xd1) &&
           p[1] >= 0x80 && p[1] <= 0xbf;
}

// One folded token from *pp: ASCII is lowercased, Cyrillic is lowercased
// in place (kept as 2-byte UTF-8); other punctuation and non-Cyrillic UTF-8
// separates tokens. Returns 1 with the token, 0 at end of string.
static int next_token(const char **pp, char *out, size_t cap,
                      size_t *out_len, int *out_chars) {
    const unsigned char *p = (const unsigned char *)*pp;
    for (;;) {
        if (!*p) {
            *pp = (const char *)p;
            return 0;
        }
        if (*p < 0x80) {
            if (ascii_alnum(*p)) break;
            p++;
            continue;
        }
        if (cyr_pair(p)) break;
        p++;
    }
    size_t n = 0;
    int nc = 0;
    while (*p) {
        if (*p < 0x80) {
            if (!ascii_alnum(*p)) break;
            unsigned char c = *p;
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
            if (n + 1 < cap) out[n++] = (char)c;
            nc++;
            p++;
            continue;
        }
        if (cyr_pair(p)) {
            unsigned char b0 = p[0], b1 = p[1];
            if (b0 == 0xd0) {
                unsigned cp = 0x400u + (unsigned)(b1 - 0x80);
                if (cp == 0x401u) cp = 0x451u;
                else if (cp >= 0x410u && cp <= 0x42fu) cp += 0x20u;
                else if (cp >= 0x400u && cp <= 0x40fu) cp += 0x50u;
                unsigned char o0 = (unsigned char)(0xc0u | (cp >> 6));
                unsigned char o1 = (unsigned char)(0x80u | (cp & 0x3fu));
                if (n + 2 < cap) { out[n++] = (char)o0; out[n++] = (char)o1; }
            } else if (n + 2 < cap) {
                out[n++] = (char)b0;
                out[n++] = (char)b1;
            }
            nc++;
            p += 2;
            continue;
        }
        break;
    }
    out[n] = 0;
    if (out_len) *out_len = n;
    if (out_chars) *out_chars = nc;
    *pp = (const char *)p;
    return 1;
}

static int parse_query(const char *query, QueryTerms *qt, char **err) {
    memset(qt, 0, sizeof *qt);
    const char *p = query ? query : "";
    char tok[SS_TOK];
    size_t tlen = 0;
    int tchars = 0;
    while (next_token(&p, tok, sizeof tok, &tlen, &tchars)) {
        int dup = 0;
        for (int i = 0; i < qt->n; i++) {
            if (qt->lens[i] == tlen &&
                memcmp(qt->terms[i], tok, tlen) == 0) {
                dup = 1;
                break;
            }
        }
        if (dup) continue;
        if (qt->n >= SS_MAX_TERMS)
            return ss_err(err, "ERROR: session search query has too many "
                               "distinct terms (max %d).", SS_MAX_TERMS);
        memcpy(qt->terms[qt->n], tok, tlen + 1);
        qt->lens[qt->n] = tlen;
        qt->chars[qt->n] = tchars;
        qt->n++;
    }
    if (query) {
        const char *q0 = query;
        while (*q0 && ((unsigned char)*q0 <= ' ')) q0++;
        if (*q0 && qt->n == 0)
            return ss_err(err, "ERROR: session search query has no "
                               "searchable words.");
    }
    return 0;
}

static size_t utf8_prefix_bytes(const char *s, size_t len, int nchars) {
    size_t i = 0;
    int c = 0;
    while (i < len && c < nchars) {
        unsigned char ch = (unsigned char)s[i];
        size_t step = ch < 0x80 ? 1 : (ch & 0xe0) == 0xc0 ? 2 :
                      (ch & 0xf0) == 0xe0 ? 3 : 4;
        if (i + step > len) step = len - i;
        i += step;
        c++;
    }
    return i;
}

static int token_matches(const char *tok, size_t tlen, int tchars,
                         const char *term, size_t qlen, int qchars) {
    if (tchars == qchars && tlen == qlen && memcmp(tok, term, tlen) == 0)
        return 1;
    if (tchars < qchars)
        return tchars >= 3 && tlen <= qlen && memcmp(tok, term, tlen) == 0;
    if (qchars >= 3 && qlen <= tlen && memcmp(tok, term, qlen) == 0)
        return 1;
    // A shared 4-character stem catches common inflections that have the
    // same length but different endings (e.g. погода/погоду).
    if (qchars >= 4 && tchars >= 4) {
        size_t tp = utf8_prefix_bytes(tok, tlen, 4);
        size_t qp = utf8_prefix_bytes(term, qlen, 4);
        if (tp == qp && memcmp(tok, term, tp) == 0) return 1;
    }
    return 0;
}

static void analyze_part(const char *s, const QueryTerms *qt, int *tf,
                         int *doclen, unsigned *mask) {
    if (!s || !*s) return;
    const char *p = s;
    char tok[SS_TOK];
    size_t tlen = 0;
    int tchars = 0;
    while (next_token(&p, tok, sizeof tok, &tlen, &tchars)) {
        (*doclen)++;
        for (int i = 0; i < qt->n; i++) {
            if (!token_matches(tok, tlen, tchars, qt->terms[i],
                               qt->lens[i], qt->chars[i]))
                continue;
            if (tf) tf[i]++;
            if (mask) *mask |= (1u << i);
        }
    }
}

static void analyze_doc(const char *role, const char *text,
                        const QueryTerms *qt, int *tf, int *doclen,
                        unsigned *mask) {
    *doclen = 0;
    *mask = 0;
    if (tf)
        for (int i = 0; i < qt->n; i++) tf[i] = 0;
    analyze_part(role, qt, tf, doclen, mask);
    analyze_part(text, qt, tf, doclen, mask);
}

// ---- journals and paths ----------------------------------------------------

typedef struct {
    char **v;
    int n, cap;
} PathList;

static void pl_free(PathList *pl) {
    if (!pl) return;
    for (int i = 0; i < pl->n; i++) free(pl->v[i]);
    free(pl->v);
    memset(pl, 0, sizeof *pl);
}

static int pl_add(PathList *pl, const char *p) {
    if (pl->n == pl->cap) {
        int nc = pl->cap ? pl->cap * 2 : 8;
        char **nv = realloc(pl->v, sizeof *nv * (size_t)nc);
        if (!nv) return -1;
        pl->v = nv;
        pl->cap = nc;
    }
    char *s = strdup(p);
    if (!s) return -1;
    pl->v[pl->n++] = s;
    return 0;
}

static int cmp_strp(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static void id_from_path(const char *path, char *out, size_t cap) {
    const char *b = strrchr(path, '/');
    b = b ? b + 1 : path;
    snprintf(out, cap, "%s", b);
    size_t l = strlen(out);
    if (l > 6 && !strcmp(out + l - 6, ".jsonl")) out[l - 6] = 0;
}

static int get_dir(const char *override, char *out, size_t cap) {
    if (override && *override) {
        if (snprintf(out, cap, "%s", override) >= (int)cap) return -1;
        return 0;
    }
    return slog_default_dir(out, cap);
}

static int list_journals(const char *dir, PathList *pl) {
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *e;
    int rc = 0;
    while ((e = readdir(d))) {
        if (!slog_is_journal_name(e->d_name)) continue;
        char path[PATH_MAX];
        if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >=
            (int)sizeof path)
            continue;
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (pl_add(pl, path) != 0) { rc = -1; break; }
    }
    closedir(d);
    if (rc == 0 && pl->n > 1)
        qsort(pl->v, (size_t)pl->n, sizeof *pl->v, cmp_strp);
    return rc;
}

static int resolve_journal(const char *session, const char *current,
                           const char *dir, char *out, size_t cap,
                           char **err) {
    if (session && !strcmp(session, "current")) session = current;
    if ((!session || !*session) && current) session = current;
    if (!session || !*session)
        return ss_err(err, "ERROR: no current session journal is open; "
                           "pass a session id or scope=all.");

    if (strchr(session, '/') || session[0] == '~') {
        char expanded[PATH_MAX];
        const char *use = session;
        if (session[0] == '~' && (session[1] == '/' || session[1] == 0)) {
            const char *home = getenv("HOME");
            if (!home || !*home)
                return ss_err(err, "ERROR: HOME is unset; cannot expand ~.");
            if (snprintf(expanded, sizeof expanded, "%s%s", home,
                         session + 1) >= (int)sizeof expanded)
                return ss_err(err, "ERROR: session path is too long.");
            use = expanded;
        }
        const char *base = strrchr(use, '/');
        base = base ? base + 1 : use;
        if (!slog_is_journal_name(base))
            return ss_err(err, "ERROR: session journal must be a .jsonl "
                               "file: %s.", session);
        struct stat st;
        if (stat(use, &st) != 0 || !S_ISREG(st.st_mode))
            return ss_err(err, "ERROR: session journal not found: %s.",
                          session);
        if (snprintf(out, cap, "%s", use) >= (int)cap)
            return ss_err(err, "ERROR: session path is too long.");
        return 0;
    }

    char id[512];
    snprintf(id, sizeof id, "%s", session);
    size_t l = strlen(id);
    if (l > 6 && !strcmp(id + l - 6, ".jsonl")) id[l - 6] = 0;
    if (!id[0])
        return ss_err(err, "ERROR: session id is empty.");
    if (snprintf(out, cap, "%s/%s.jsonl", dir, id) >= (int)cap)
        return ss_err(err, "ERROR: session path is too long.");
    struct stat st;
    if (stat(out, &st) == 0 && S_ISREG(st.st_mode)) return 0;
    // An explicit current journal may live outside the default directory.
    if (current && *current) {
        char cid[512];
        id_from_path(current, cid, sizeof cid);
        if (!strcmp(cid, id) && stat(current, &st) == 0 &&
            S_ISREG(st.st_mode)) {
            if (snprintf(out, cap, "%s", current) >= (int)cap)
                return ss_err(err, "ERROR: session path is too long.");
            return 0;
        }
    }
    return ss_err(err, "ERROR: session not found: %s.", session);
}

// ---- search ----------------------------------------------------------------

typedef struct {
    const QueryTerms *qt;
    const char *role_filter;
    long long since, until;
    long long n;
    long long df[SS_MAX_TERMS];
    long long sumdl;
    long long all_matches;
    const char *cur_path;
    char cur_id[512];
    double idf[SS_MAX_TERMS];
    double avgdl;
    SessionSearchHit *hits;
    long long *offs;
    int nhits, limit;
    int oom;
} SearchCtx;

typedef int (*HitBetter)(const SessionSearchHit *a,
                         const SessionSearchHit *b);

static int hit_better(const SessionSearchHit *a, const SessionSearchHit *b) {
    if (a->score > b->score) return 1;
    if (a->score < b->score) return 0;
    if (a->ts != b->ts) return a->ts > b->ts;
    int c = strcmp(a->session_path, b->session_path);
    if (c) return c < 0;
    return a->record < b->record;
}

static int recent_better(const SessionSearchHit *a,
                         const SessionSearchHit *b) {
    if (a->ts != b->ts) return a->ts > b->ts;
    int c = strcmp(a->session_path, b->session_path);
    if (c) return c < 0;
    return a->record > b->record;
}

static void hit_free_fields(SessionSearchHit *h) {
    if (!h) return;
    free(h->session_id);
    free(h->session_path);
    free(h->role);
    free(h->snippet);
    memset(h, 0, sizeof *h);
}

static int record_selected(const SearchCtx *cx, const char *role,
                           long long ts) {
    if (cx->role_filter && *cx->role_filter &&
        strcasecmp(role ? role : "", cx->role_filter) != 0)
        return 0;
    if (cx->since > 0 && ts < cx->since) return 0;
    if (cx->until > 0 && ts > cx->until) return 0;
    return 1;
}

static int build_hit(const SearchCtx *cx, int record, const char *role,
                     long long ts, double score, SessionSearchHit *h) {
    memset(h, 0, sizeof *h);
    h->session_id = strdup(cx->cur_id);
    h->session_path = strdup(cx->cur_path);
    h->role = strdup(role ? role : "");
    if (!h->session_id || !h->session_path || !h->role) {
        hit_free_fields(h);
        return -1;
    }
    h->record = record;
    h->ts = ts;
    h->score = score;
    return 0;
}

static void consider_hit(SearchCtx *cx, SessionSearchHit *h, long long off,
                         HitBetter better) {
    int pos = -1;
    if (cx->nhits < cx->limit) {
        pos = cx->nhits++;
        cx->hits[pos] = *h;
        cx->offs[pos] = off;
        memset(h, 0, sizeof *h);
    } else if (cx->limit > 0 && better(h, &cx->hits[cx->limit - 1])) {
        pos = cx->limit - 1;
        hit_free_fields(&cx->hits[pos]);
        cx->hits[pos] = *h;
        cx->offs[pos] = off;
        memset(h, 0, sizeof *h);
    } else {
        hit_free_fields(h);
        return;
    }
    while (pos > 0 && better(&cx->hits[pos], &cx->hits[pos - 1])) {
        SessionSearchHit th = cx->hits[pos];
        cx->hits[pos] = cx->hits[pos - 1];
        cx->hits[pos - 1] = th;
        long long to = cx->offs[pos];
        cx->offs[pos] = cx->offs[pos - 1];
        cx->offs[pos - 1] = to;
        pos--;
    }
}

static int scan_pass1(void *vctx, int index, const char *role,
                      const char *text, long long ts, long long off) {
    SearchCtx *cx = vctx;
    (void)index;
    (void)off;
    if (!record_selected(cx, role, ts)) return 0;
    cx->n++;
    if (cx->qt->n == 0) return 0;
    int tf[SS_MAX_TERMS];
    int doclen = 0;
    unsigned mask = 0;
    analyze_doc(role, text, cx->qt, tf, &doclen, &mask);
    cx->sumdl += doclen;
    for (int i = 0; i < cx->qt->n; i++)
        if (mask & (1u << i)) cx->df[i]++;
    unsigned full = (1u << cx->qt->n) - 1u;
    if (mask == full) cx->all_matches++;
    return 0;
}

static int scan_recent(void *vctx, int index, const char *role,
                       const char *text, long long ts, long long off) {
    SearchCtx *cx = vctx;
    (void)text;
    if (!record_selected(cx, role, ts)) return 0;
    cx->n++;
    SessionSearchHit h;
    if (build_hit(cx, index, role, ts, 0.0, &h) != 0) {
        cx->oom = 1;
        return 1;
    }
    consider_hit(cx, &h, off, recent_better);
    return 0;
}

static int scan_pass2(void *vctx, int index, const char *role,
                      const char *text, long long ts, long long off) {
    SearchCtx *cx = vctx;
    if (!record_selected(cx, role, ts)) return 0;
    int tf[SS_MAX_TERMS];
    int doclen = 0;
    unsigned mask = 0;
    analyze_doc(role, text, cx->qt, tf, &doclen, &mask);
    unsigned full = (1u << cx->qt->n) - 1u;
    if (mask != full) return 0;
    double dl = doclen > 0 ? (double)doclen : 1.0;
    double avg = cx->avgdl > 0.0 ? cx->avgdl : 1.0;
    double score = 0.0;
    for (int i = 0; i < cx->qt->n; i++) {
        double f = (double)tf[i];
        if (f <= 0.0) continue;
        score += cx->idf[i] * (f * 2.2) /
                 (f + 1.2 * (1.0 - 0.75 + 0.75 * dl / avg));
    }
    SessionSearchHit h;
    if (build_hit(cx, index, role, ts, score, &h) != 0) {
        cx->oom = 1;
        return 1;
    }
    consider_hit(cx, &h, off, hit_better);
    return 0;
}

static int scan_paths(SearchCtx *cx, const PathList *pl, SlogScanVisit fn,
                      char **err) {
    for (int i = 0; i < pl->n; i++) {
        char id[512];
        id_from_path(pl->v[i], id, sizeof id);
        cx->cur_path = pl->v[i];
        snprintf(cx->cur_id, sizeof cx->cur_id, "%s", id);
        if (slog_scan_file(pl->v[i], fn, cx) != 0)
            return ss_err(err, "ERROR: cannot read session journal: %s.",
                          pl->v[i]);
        if (cx->oom) return ss_err(err, "ERROR: out of memory.");
    }
    return 0;
}

// Fold a buffer preserving byte length (so byte offsets in the folded copy
// map directly to the original): ASCII lowered, Cyrillic lowered in place.
static char *fold_copy(const char *s, size_t len) {
    char *out = malloc(len + 1);
    if (!out) return NULL;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) {
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
            out[i] = (char)c;
            continue;
        }
        if (c == 0xd0 && i + 1 < len) {
            unsigned char b1 = (unsigned char)s[i + 1];
            if (b1 >= 0x80 && b1 <= 0xbf) {
                unsigned cp = 0x400u + (unsigned)(b1 - 0x80);
                if (cp == 0x401u) cp = 0x451u;
                else if (cp >= 0x410u && cp <= 0x42fu) cp += 0x20u;
                else if (cp >= 0x400u && cp <= 0x40fu) cp += 0x50u;
                out[i] = (char)(0xc0u | (cp >> 6));
                out[i + 1] = (char)(0x80u | (cp & 0x3fu));
                i++;
                continue;
            }
        }
        out[i] = (char)c;
    }
    out[len] = 0;
    return out;
}

static size_t find_folded_term(const char *folded, const char *term,
                               int qchars) {
    size_t len = strlen(term);
    if (!len) return (size_t)-1;
    const char *hit = strstr(folded, term);
    if (hit) return (size_t)(hit - folded);
    // Word forms often share a stem but not the full ending (погода/погоду).
    for (int chars = qchars - 1; chars >= 4; chars--) {
        size_t n = utf8_prefix_bytes(term, len, chars);
        if (n == len) break;
        char tmp[SS_TOK];
        if (n >= sizeof tmp) break;
        memcpy(tmp, term, n);
        tmp[n] = 0;
        hit = strstr(folded, tmp);
        if (hit) return (size_t)(hit - folded);
    }
    return (size_t)-1;
}

static char *make_snippet(const char *text, const QueryTerms *qt,
                          int width) {
    if (!text) return strdup("");
    size_t len = strlen(text);
    if (len == 0) return strdup("");
    if (width < 20) width = 20;
    if (width > 500) width = 500;

    size_t pos = (size_t)-1;
    if (qt->n > 0) {
        char *folded = fold_copy(text, len);
        if (folded) {
            for (int i = 0; i < qt->n; i++) {
                size_t p = find_folded_term(folded, qt->terms[i],
                                            qt->chars[i]);
                if (p < pos) pos = p;
            }
            free(folded);
        }
    }

    size_t start = 0, end = len;
    if (len > (size_t)width) {
        size_t w = (size_t)width;
        size_t at = pos == (size_t)-1 ? 0 : pos;
        start = at > w / 3 ? at - w / 3 : 0;
        end = start + w;
        if (end > len) {
            end = len;
            start = end > w ? end - w : 0;
        }
        while (start < len && ((unsigned char)text[start] & 0xc0) == 0x80)
            start++;
        while (end > start && end < len &&
               ((unsigned char)text[end] & 0xc0) == 0x80)
            end--;
    }

    char *body = malloc(end - start + 2);
    if (!body) return NULL;
    size_t n = 0;
    int prev_space = 1;
    for (size_t i = start; i < end; i++) {
        unsigned char c = (unsigned char)text[i];
        int sp = (c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
                  c == '\f' || c == '\v');
        if (sp) {
            if (!prev_space) body[n++] = ' ';
            prev_space = 1;
        } else {
            body[n++] = (char)c;
            prev_space = 0;
        }
    }
    while (n > 0 && body[n - 1] == ' ') n--;
    body[n] = 0;

    const char *pre = start > 0 ? "..." : "";
    const char *suf = end < len ? "..." : "";
    size_t total = strlen(pre) + n + strlen(suf);
    char *out = malloc(total + 1);
    if (!out) { free(body); return NULL; }
    snprintf(out, total + 1, "%s%s%s", pre, body, suf);
    free(body);
    return out;
}

static int fill_snippets(SearchCtx *cx, int snippet_chars, char **err) {
    for (int i = 0; i < cx->nhits; i++) {
        char *role = NULL, *text = NULL;
        long long ts = 0;
        if (slog_read_offset(cx->hits[i].session_path, cx->offs[i],
                             &role, &text, &ts) == 0) {
            cx->hits[i].snippet = make_snippet(text ? text : "", cx->qt,
                                               snippet_chars);
            free(role);
            free(text);
        } else {
            cx->hits[i].snippet = strdup("");
        }
        if (!cx->hits[i].snippet)
            return ss_err(err, "ERROR: out of memory.");
    }
    return 0;
}

int session_search_run(const SessionSearchQuery *q_in,
                       SessionSearchHit **hits, int *nhits, char **err) {
    if (hits) *hits = NULL;
    if (nhits) *nhits = 0;
    if (err) *err = NULL;
    if (!q_in || !hits || !nhits)
        return ss_err(err, "ERROR: invalid session search arguments.");

    SessionSearchQuery q = *q_in;
    if (q.limit <= 0) q.limit = SESSION_SEARCH_DEFAULT_LIMIT;
    if (q.limit > SESSION_SEARCH_MAX_LIMIT) q.limit = SESSION_SEARCH_MAX_LIMIT;
    if (q.snippet_chars <= 0) q.snippet_chars = 160;
    if (q.snippet_chars < 20) q.snippet_chars = 20;
    if (q.snippet_chars > 500) q.snippet_chars = 500;
    if (q.since < 0 || q.until < 0)
        return ss_err(err, "ERROR: since and until must be non-negative Unix "
                           "timestamps.");
    if (q.since > 0 && q.until > 0 && q.since > q.until)
        return ss_err(err, "ERROR: since must not be after until.");

    char dir[PATH_MAX];
    if (get_dir(q.dir, dir, sizeof dir) != 0)
        return ss_err(err, "ERROR: cannot locate the session directory.");

    PathList pl = {0};
    char resolved[PATH_MAX];
    const char *scope = q.scope && *q.scope ? q.scope : "current";
    if (q.session && *q.session) {
        if (resolve_journal(q.session, q.current, dir, resolved,
                            sizeof resolved, err) != 0)
            return -1;
        if (pl_add(&pl, resolved) != 0) {
            pl_free(&pl);
            return ss_err(err, "ERROR: out of memory.");
        }
    } else if (!strcmp(scope, "current")) {
        if (resolve_journal(q.current, q.current, dir, resolved,
                            sizeof resolved, err) != 0)
            return -1;
        if (pl_add(&pl, resolved) != 0) {
            pl_free(&pl);
            return ss_err(err, "ERROR: out of memory.");
        }
    } else if (!strcmp(scope, "all")) {
        if (list_journals(dir, &pl) != 0) {
            pl_free(&pl);
            return ss_err(err, "ERROR: out of memory.");
        }
        if (q.current && *q.current) {
            char prefix[PATH_MAX];
            int inside = 0;
            if (snprintf(prefix, sizeof prefix, "%s/", dir) <
                (int)sizeof prefix) {
                size_t l = strlen(prefix);
                if (!strncmp(q.current, prefix, l) &&
                    strchr(q.current + l, '/') == NULL)
                    inside = 1;
            }
            if (!inside) {
                struct stat st;
                if (stat(q.current, &st) == 0 && S_ISREG(st.st_mode)) {
                    int dup = 0;
                    for (int i = 0; i < pl.n; i++)
                        if (!strcmp(pl.v[i], q.current)) dup = 1;
                    if (!dup && pl_add(&pl, q.current) != 0) {
                        pl_free(&pl);
                        return ss_err(err, "ERROR: out of memory.");
                    }
                }
            }
        }
        if (pl.n > 1)
            qsort(pl.v, (size_t)pl.n, sizeof *pl.v, cmp_strp);
    } else {
        pl_free(&pl);
        return ss_err(err, "ERROR: scope must be \"current\" or \"all\".");
    }

    QueryTerms qt;
    if (parse_query(q.query, &qt, err) != 0) {
        pl_free(&pl);
        return -1;
    }

    SearchCtx cx;
    memset(&cx, 0, sizeof cx);
    cx.qt = &qt;
    cx.role_filter = q.role;
    cx.since = q.since;
    cx.until = q.until;
    cx.limit = q.limit;
    cx.hits = calloc((size_t)q.limit, sizeof *cx.hits);
    cx.offs = calloc((size_t)q.limit, sizeof *cx.offs);
    if (!cx.hits || !cx.offs) {
        free(cx.hits);
        free(cx.offs);
        pl_free(&pl);
        return ss_err(err, "ERROR: out of memory.");
    }

    int rc = 0;
    if (qt.n == 0) {
        rc = scan_paths(&cx, &pl, scan_recent, err);
        if (rc == 0) rc = fill_snippets(&cx, q.snippet_chars, err);
    } else {
        rc = scan_paths(&cx, &pl, scan_pass1, err);
        if (rc == 0 && cx.n > 0 && cx.all_matches > 0) {
            cx.avgdl = (double)cx.sumdl / (double)cx.n;
            for (int i = 0; i < qt.n; i++) {
                double num = (double)(cx.n - cx.df[i]) + 0.5;
                double den = (double)cx.df[i] + 0.5;
                cx.idf[i] = log(num / den + 1.0);
            }
            rc = scan_paths(&cx, &pl, scan_pass2, err);
            if (rc == 0) rc = fill_snippets(&cx, q.snippet_chars, err);
        }
    }
    pl_free(&pl);
    if (rc != 0) {
        for (int i = 0; i < cx.nhits; i++) hit_free_fields(&cx.hits[i]);
        free(cx.hits);
        free(cx.offs);
        return -1;
    }
    free(cx.offs);
    if (cx.nhits == 0) {
        free(cx.hits);
        return 0;
    }
    *hits = cx.hits;
    *nhits = cx.nhits;
    return 0;
}

void session_search_hits_free(SessionSearchHit *hits, int nhits) {
    if (!hits) return;
    for (int i = 0; i < nhits; i++) hit_free_fields(&hits[i]);
    free(hits);
}

// ---- paged reading ---------------------------------------------------------

typedef struct {
    int record;
    int offset, limit;
    int total;
    int oom;
    SessionRecord *v;
    int n, cap;
} ReadCtx;

static int read_ctx_add(ReadCtx *rc, int record, const char *role,
                        const char *text, long long ts) {
    if (rc->n == rc->cap) {
        int nc = rc->cap ? rc->cap * 2 : 16;
        SessionRecord *nv = realloc(rc->v, sizeof *nv * (size_t)nc);
        if (!nv) { rc->oom = 1; return -1; }
        rc->v = nv;
        rc->cap = nc;
    }
    SessionRecord *r = &rc->v[rc->n];
    memset(r, 0, sizeof *r);
    r->record = record;
    r->role = strdup(role ? role : "");
    r->text = strdup(text ? text : "");
    r->ts = ts;
    if (!r->role || !r->text) {
        free(r->role);
        free(r->text);
        memset(r, 0, sizeof *r);
        rc->oom = 1;
        return -1;
    }
    rc->n++;
    return 0;
}

static int read_cb(void *vctx, int index, const char *role,
                   const char *text, long long ts, long long off) {
    ReadCtx *rc = vctx;
    (void)off;
    rc->total = index + 1;
    int want;
    if (rc->record >= 0)
        want = index == rc->record;
    else
        want = index >= rc->offset && index - rc->offset < rc->limit;
    if (!want) return 0;
    if (read_ctx_add(rc, index, role, text, ts) != 0) return 1;
    return 0;
}

int session_read_records(const char *session, const char *current,
                         const char *dir_override, int record, int offset,
                         int limit, SessionRecord **records, int *nrecords,
                         int *total, char **err) {
    if (records) *records = NULL;
    if (nrecords) *nrecords = 0;
    if (total) *total = 0;
    if (err) *err = NULL;
    if (!records || !nrecords)
        return ss_err(err, "ERROR: invalid session read arguments.");
    if (offset < 0)
        return ss_err(err, "ERROR: offset must be non-negative.");
    if (record < -1)
        return ss_err(err, "ERROR: record must be non-negative.");

    char dir[PATH_MAX];
    if (get_dir(dir_override, dir, sizeof dir) != 0)
        return ss_err(err, "ERROR: cannot locate the session directory.");
    char path[PATH_MAX];
    if (resolve_journal(session, current, dir, path, sizeof path, err) != 0)
        return -1;

    if (record < 0) {
        if (limit <= 0) limit = SESSION_READ_DEFAULT_LIMIT;
        if (limit > SESSION_READ_MAX_LIMIT) limit = SESSION_READ_MAX_LIMIT;
    }
    ReadCtx rc;
    memset(&rc, 0, sizeof rc);
    rc.record = record;
    rc.offset = offset;
    rc.limit = limit;
    if (slog_scan_file(path, read_cb, &rc) != 0) {
        free(rc.v);
        return ss_err(err, "ERROR: cannot read session journal: %s.", path);
    }
    if (rc.oom) {
        session_read_records_free(rc.v, rc.n);
        return ss_err(err, "ERROR: out of memory.");
    }
    if (total) *total = rc.total;
    if (rc.n == 0) {
        free(rc.v);
        return 0;
    }
    *records = rc.v;
    *nrecords = rc.n;
    return 0;
}

void session_read_records_free(SessionRecord *records, int nrecords) {
    if (!records) return;
    for (int i = 0; i < nrecords; i++) {
        free(records[i].role);
        free(records[i].text);
    }
    free(records);
}
