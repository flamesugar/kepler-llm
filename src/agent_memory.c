// agent_memory.c — built-in local long-term memory (facts and preferences).
//
// Storage is a private JSON-lines file under $KEPLER_MEMORY_DIR (when set),
// $XDG_DATA_HOME/kepler/memory or ~/.local/share/kepler/memory. Every entry
// has a scope, key, content, optional tags, timestamps, version and optional
// expiry (TTL). Saving the same scope+key updates the entry, increments its
// version and keeps the previous value as `old` for history recall. The file
// is written atomically (temp+rename, 0600 in a 0700 directory) and is capped
// by entries and size. Search is lexical (case-insensitive ASCII/Cyrillic),
// ranking key/tag matches above content matches.
#include "agent_tools_internal.h"
#include "kl_json.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define MEM_MAX_KEY      64
#define MEM_MAX_SCOPE    64
#define MEM_MAX_CONTENT  4096
#define MEM_MAX_TAGS     256
#define MEM_MAX_ENTRIES  500
#define MEM_MAX_FILE     (2 * 1024 * 1024)
#define MEM_MAX_TTL      (10LL * 365 * 24 * 3600)
#define MEM_VEC_MAX_DIM  4096
#define MEM_VEC_MAX_FILE (16u * 1024u * 1024u)
#define MEM_VEC_RESP_MAX (8u * 1024u * 1024u)
#define MEM_VEC_BATCH    16
#define MEM_VEC_BATCHES_PER_RECALL 4
#define MEM_SEM_DEFAULT_MIN 0.75
#define MEM_SEM_BONUS    300
#define MEM_EMBED_TIMEOUT_MS 10000

typedef struct {
    char *key;
    char *scope;
    char *content;
    char *tags;
    char *prev;
    long long created;
    long long updated;
    long long prev_updated;
    long long expires;
    int version;
} MemEntry;

typedef struct {
    MemEntry *v;
    int n, cap;
} MemList;

// Optional embedding cache (vectors.jsonl next to memory.jsonl). Entries are
// keyed by scope/key and carry a signature of the exact embedded text plus
// endpoint/model/prefix settings, so edits, imports and model changes
// recompute lazily while unchanged entries are reused.
typedef struct {
    char *scope;
    char *key;
    char sig[17];
    int dim;
    float *vec;
} MemVec;

typedef struct {
    MemVec *v;
    int n, cap;
} MemVecList;

typedef struct {
    char *url;
    char *key;
    char *model;
    int prefixes;
    double min_sim;
} MemEmbedCfg;

// ---- small helpers ---------------------------------------------------------

static int mem_err(char **err, const char *fmt, ...) {
    if (!err) return -1;
    va_list ap;
    va_start(ap, fmt);
    *err = kl_vasprintf(fmt, ap);
    va_end(ap);
    return -1;
}

static char *trim_inplace(char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    char *e = s + strlen(s);
    while (e > s && isspace((unsigned char)e[-1])) *--e = 0;
    return s;
}

static char *dup_trimmed(const char *in) {
    if (!in) return NULL;
    char *s = strdup(in);
    if (!s) return NULL;
    char *t = trim_inplace(s);
    if (t != s) memmove(s, t, strlen(t) + 1);
    return s;
}

static int has_control(const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        if (*p < 0x20 || *p == 0x7f) return 1;
    return 0;
}

static int has_nonspace(const char *s) {
    for (; *s; s++)
        if (!isspace((unsigned char)*s)) return 1;
    return 0;
}

// Fold ASCII and Cyrillic to lower case for lexical search.
static char *mem_fold_dup(const char *s) {
    size_t n = strlen(s);
    char *out = malloc(n + 1);
    if (!out) return NULL;
    const unsigned char *p = (const unsigned char *)s;
    size_t o = 0;
    while (*p) {
        unsigned char c = *p;
        if (c < 0x80) {
            out[o++] = (char)tolower(c);
            p++;
            continue;
        }
        if (c == 0xd0 && p[1] >= 0x80 && p[1] <= 0xbf) {
            unsigned cp = 0x400u + (unsigned)(p[1] - 0x80);
            if (cp == 0x401u) cp = 0x451u;
            else if (cp >= 0x410u && cp <= 0x42fu) cp += 0x20;
            else if (cp >= 0x400u && cp <= 0x40fu) cp += 0x50;
            if (cp >= 0x80u) {
                out[o++] = (char)(0xc0u | (cp >> 6));
                out[o++] = (char)(0x80u | (cp & 0x3fu));
            } else {
                out[o++] = (char)cp;
            }
            p += 2;
            continue;
        }
        out[o++] = (char)c;
        p++;
    }
    out[o] = 0;
    return out;
}

static int count_occ(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    int n = 0;
    const char *p = hay;
    while ((p = strstr(p, needle)) != NULL) {
        if (++n >= 32) break;
        p++;
    }
    return n;
}

static void fmt_time(long long t, char *out, size_t cap) {
    time_t tt = (time_t)t;
    struct tm tm;
    if (!gmtime_r(&tt, &tm)) {
        snprintf(out, cap, "?");
        return;
    }
    if (!strftime(out, cap, "%Y-%m-%d %H:%M UTC", &tm)) out[0] = 0;
}

static void entry_free(MemEntry *e) {
    free(e->key);
    free(e->scope);
    free(e->content);
    free(e->tags);
    free(e->prev);
    memset(e, 0, sizeof *e);
}

static void list_free(MemList *l) {
    for (int i = 0; i < l->n; i++) entry_free(&l->v[i]);
    free(l->v);
    memset(l, 0, sizeof *l);
}

// ---- storage ---------------------------------------------------------------

static char *mem_dir(void) {
    const char *env = getenv("KEPLER_MEMORY_DIR");
    if (env && *env) {
        size_t n = strlen(env);
        while (n > 1 && env[n - 1] == '/') n--;
        return kl_asprintf("%.*s", (int)n, env);
    }
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg && xdg[0] == '/') {
        size_t n = strlen(xdg);
        while (n > 1 && xdg[n - 1] == '/') n--;
        return kl_asprintf("%.*s/kepler/memory", (int)n, xdg);
    }
    const char *home = getenv("HOME");
    if (home && home[0]) {
        size_t n = strlen(home);
        while (n > 1 && home[n - 1] == '/') n--;
        return kl_asprintf("%.*s/.local/share/kepler/memory", (int)n, home);
    }
    return NULL;
}

static int mem_mkdir_p(const char *dir) {
    if (!dir || !*dir || strlen(dir) >= PATH_MAX) return -1;
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    struct stat st;
    if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) return -1;
    return 0;
}

static int json_nonneg_ll(KlJsonCur v, long long *out) {
    kl_json_ws(&v);
    if (v.p >= v.e) return -1;
    const char *p = v.p;
    while (p < v.e && *p >= '0' && *p <= '9') p++;
    if (p == v.p || p != v.e) return -1;
    long long x = kl_json_ll(v);
    if (x < 0) return -1;
    *out = x;
    return 0;
}

static int parse_long_field(KlJsonCur obj, const char *key, long long def,
                            long long *out) {
    KlJsonCur v;
    if (!kl_json_member(obj, key, &v)) {
        *out = def;
        return 0;
    }
    long long x = 0;
    if (json_nonneg_ll(v, &x) != 0) return -1;
    *out = x;
    return 0;
}

// Parse one JSON-lines record. Returns 0 on success (keep=0 when expired),
// -1 on malformed input.
static int parse_line(const char *line, size_t len, long long now,
                      MemEntry *out, int *keep) {
    memset(out, 0, sizeof *out);
    *keep = 0;
    KlJsonCur obj = { line, line + len };
    KlJsonCur v;
    char *f1 = NULL, *f2 = NULL, *f3 = NULL, *f4 = NULL, *f5 = NULL;
    if (!kl_json_member(obj, "key", &v) || !(f1 = kl_json_str(&v)) ||
        !kl_json_member(obj, "scope", &v) || !(f2 = kl_json_str(&v)) ||
        !kl_json_member(obj, "content", &v) || !(f3 = kl_json_str(&v)))
        goto bad;
    // tags and prev are optional strings
    if (kl_json_member(obj, "tags", &v)) {
        f4 = kl_json_str(&v);
        if (!f4) goto bad;
    } else {
        f4 = strdup("");
        if (!f4) goto bad;
    }
    if (kl_json_member(obj, "prev", &v)) {
        f5 = kl_json_str(&v);
        if (!f5) goto bad;
    } else {
        f5 = strdup("");
        if (!f5) goto bad;
    }
    if (!*f1 || !*f2 || strlen(f1) > MEM_MAX_KEY ||
        strlen(f2) > MEM_MAX_SCOPE || strlen(f3) > MEM_MAX_CONTENT ||
        strlen(f4) > MEM_MAX_TAGS || strlen(f5) > MEM_MAX_CONTENT ||
        has_control(f1) || has_control(f2) || has_control(f4))
        goto bad;
    long long created = 0, updated = 0, expires = 0, prev_updated = 0,
              version = 1;
    if (parse_long_field(obj, "created", 0, &created) != 0 ||
        parse_long_field(obj, "updated", created, &updated) != 0 ||
        parse_long_field(obj, "version", 1, &version) != 0 ||
        parse_long_field(obj, "expires", 0, &expires) != 0 ||
        parse_long_field(obj, "prev_updated", 0, &prev_updated) != 0)
        goto bad;
    if (version < 1) version = 1;
    if (version > 1000000000LL) version = 1000000000;
    if (expires > 0 && expires <= now) {
        free(f1); free(f2); free(f3); free(f4); free(f5);
        return 0;
    }
    out->key = f1;
    out->scope = f2;
    out->content = f3;
    out->tags = f4;
    out->prev = f5;
    out->created = created;
    out->updated = updated;
    out->prev_updated = prev_updated;
    out->expires = expires;
    out->version = (int)version;
    *keep = 1;
    return 0;
bad:
    free(f1); free(f2); free(f3); free(f4); free(f5);
    return -1;
}

static int mem_load(MemList *list, char **err) {
    memset(list, 0, sizeof *list);
    char *dir = mem_dir();
    if (!dir)
        return mem_err(err, "ERROR: cannot locate memory directory "
                            "(set HOME, XDG_DATA_HOME or KEPLER_MEMORY_DIR).");
    char *path = kl_asprintf("%s/memory.jsonl", dir);
    free(dir);
    if (!path) return mem_err(err, "ERROR: out of memory.");

    struct stat lst;
    if (lstat(path, &lst) != 0) {
        if (errno == ENOENT) { free(path); return 0; }
        int e = errno;
        free(path);
        return mem_err(err, "ERROR: cannot stat memory file: %s.", strerror(e));
    }
    if (!S_ISREG(lst.st_mode)) {
        free(path);
        return mem_err(err, "ERROR: memory file is not a regular file.");
    }
    if (lst.st_size < 0 || lst.st_size > MEM_MAX_FILE) {
        free(path);
        return mem_err(err, "ERROR: memory file is too large (limit %d MiB).",
                       MEM_MAX_FILE / (1024 * 1024));
    }
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        int e = errno;
        free(path);
        return mem_err(err, "ERROR: cannot open memory file: %s.", strerror(e));
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        st.st_size > MEM_MAX_FILE) {
        close(fd);
        free(path);
        return mem_err(err, "ERROR: memory file is invalid or too large.");
    }
    size_t size = (size_t)st.st_size;
    char *buf = malloc(size + 1);
    if (!buf) {
        close(fd);
        free(path);
        return mem_err(err, "ERROR: out of memory.");
    }
    size_t got = 0;
    int rerr = 0;
    while (got < size) {
        ssize_t r = read(fd, buf + got, size - got);
        if (r > 0) got += (size_t)r;
        else if (r < 0 && errno == EINTR) continue;
        else {
            if (r < 0) rerr = errno;
            break;
        }
    }
    close(fd);
    if (got != size) {
        free(buf);
        free(path);
        return mem_err(err, "ERROR: cannot read memory file: %s.",
                       strerror(rerr ? rerr : EIO));
    }
    buf[size] = 0;
    if (memchr(buf, 0, size)) {
        free(buf);
        free(path);
        return mem_err(err, "ERROR: memory file is malformed "
                            "(unexpected NUL byte).");
    }

    long long now = (long long)time(NULL);
    size_t pos = 0;
    int lineno = 0;
    while (pos < size) {
        lineno++;
        size_t start = pos;
        while (pos < size && buf[pos] != '\n') pos++;
        size_t len = pos - start;
        if (pos < size) pos++;
        if (len && buf[start + len - 1] == '\r') len--;
        if (len == 0) continue;
        MemEntry e;
        int keep = 0;
        if (parse_line(buf + start, len, now, &e, &keep) != 0) {
            free(buf);
            free(path);
            list_free(list);
            return mem_err(err, "ERROR: memory file is malformed on line %d.",
                           lineno);
        }
        if (!keep) continue;
        if (list->n >= MEM_MAX_ENTRIES) {
            entry_free(&e);
            free(buf);
            free(path);
            list_free(list);
            return mem_err(err, "ERROR: memory has too many entries "
                                "(limit %d).", MEM_MAX_ENTRIES);
        }
        if (list->n == list->cap) {
            int nc = list->cap ? list->cap * 2 : 16;
            MemEntry *nv = realloc(list->v, sizeof *nv * (size_t)nc);
            if (!nv) {
                entry_free(&e);
                free(buf);
                free(path);
                list_free(list);
                return mem_err(err, "ERROR: out of memory.");
            }
            list->v = nv;
            list->cap = nc;
        }
        list->v[list->n++] = e;
    }
    free(buf);
    free(path);
    return 0;
}

static int mem_entry_json(KlBuf *b, const MemEntry *e) {
    return (kl_buf_s(b, "{\"key\":") || kl_json_quote(b, e->key) ||
            kl_buf_s(b, ",\"scope\":") || kl_json_quote(b, e->scope) ||
            kl_buf_s(b, ",\"content\":") || kl_json_quote(b, e->content) ||
            kl_buf_s(b, ",\"tags\":") || kl_json_quote(b, e->tags) ||
            kl_buf_addf(b, ",\"created\":%lld,\"updated\":%lld,"
                           "\"version\":%d,\"expires\":%lld,"
                           "\"prev_updated\":%lld,\"prev\":",
                        e->created, e->updated, e->version, e->expires,
                        e->prev_updated) ||
            kl_json_quote(b, e->prev) || kl_buf_s(b, "}")) ? -1 : 0;
}

static int mem_write(const MemList *list, char **err) {
    KlBuf b = {0};
    for (int i = 0; i < list->n; i++) {
        if (mem_entry_json(&b, &list->v[i]) != 0 ||
            kl_buf_c(&b, '\n'))
            goto fail;
    }
    if (b.n > MEM_MAX_FILE) {
        kl_buf_free(&b);
        return mem_err(err, "ERROR: memory store is full (limit %d MiB).",
                       MEM_MAX_FILE / (1024 * 1024));
    }
    char *dir = mem_dir();
    if (!dir) {
        kl_buf_free(&b);
        return mem_err(err, "ERROR: cannot locate memory directory "
                            "(set HOME, XDG_DATA_HOME or KEPLER_MEMORY_DIR).");
    }
    if (mem_mkdir_p(dir) != 0) {
        int e = errno;
        free(dir);
        kl_buf_free(&b);
        return mem_err(err, "ERROR: cannot create memory directory: %s.",
                       strerror(e));
    }
    char *path = kl_asprintf("%s/memory.jsonl", dir);
    char *tmpl = kl_asprintf("%s/.memory-XXXXXX", dir);
    free(dir);
    if (!path || !tmpl) {
        free(path); free(tmpl);
        kl_buf_free(&b);
        return mem_err(err, "ERROR: out of memory.");
    }
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        int e = errno;
        free(path); free(tmpl);
        kl_buf_free(&b);
        return mem_err(err, "ERROR: cannot create temporary memory file: %s.",
                       strerror(e));
    }
    int bad = 0;
    if (fchmod(fd, 0600) != 0) bad = 1;
    if (!bad && b.n && kl_write_all(fd, b.p, b.n) != 0) bad = 1;
    int werr = bad ? errno : 0;
    if (close(fd) != 0) {
        if (!bad) werr = errno;
        bad = 1;
    }
    if (bad || rename(tmpl, path) != 0) {
        if (!bad) werr = errno;
        unlink(tmpl);
        free(path); free(tmpl);
        kl_buf_free(&b);
        return mem_err(err, "ERROR: cannot write memory file: %s.",
                       strerror(werr ? werr : EIO));
    }
    free(path);
    free(tmpl);
    kl_buf_free(&b);
    return 0;
    fail:
    kl_buf_free(&b);
    return mem_err(err, "ERROR: out of memory.");
}

static int mem_find(const MemList *l, const char *scope, const char *key) {
    for (int i = 0; i < l->n; i++)
        if (!strcmp(l->v[i].scope, scope) && !strcmp(l->v[i].key, key))
            return i;
    return -1;
}

static int valid_ident(const char *s, size_t max, const char *kind,
                       char **err) {
    if (!*s)
        return mem_err(err, "ERROR: memory_save needs a non-empty \"%s\".",
                       kind);
    if (strlen(s) > max)
        return mem_err(err, "ERROR: memory %s is too long (limit %zu bytes).",
                       kind, max);
    if (has_control(s))
        return mem_err(err, "ERROR: memory %s contains control characters.",
                       kind);
    return 0;
}

// ---- optional embeddings (hybrid recall) ----------------------------------
//
// When a local engine (or KEPLER_EMBED_URL) can embed text, memory recall is
// augmented with cosine similarity over cached passage/query vectors. Vectors
// live in vectors.jsonl next to memory.jsonl as private rebuildable cache keyed
// by scope+key and a signature of the exact embedded text/config. Any failure
// (no endpoint, curl missing, HTTP error, malformed response) silently falls
// back to lexical ranking; memory data itself never depends on embeddings.

static int env_off(const char *v) {
    return v && (!strcasecmp(v, "0") || !strcasecmp(v, "false") ||
                 !strcasecmp(v, "off") || !strcasecmp(v, "no"));
}

static int env_on(const char *v) {
    return v && (!strcasecmp(v, "1") || !strcasecmp(v, "true") ||
                 !strcasecmp(v, "on") || !strcasecmp(v, "yes"));
}

static void embed_cfg_free(MemEmbedCfg *c) {
    if (!c) return;
    free(c->url);
    free(c->key);
    free(c->model);
    memset(c, 0, sizeof *c);
}

static int embed_engine_port(void) {
    const char *ep = getenv("KEPLER_ENGINE_PORT");
    if (ep && *ep) {
        char *end = NULL;
        errno = 0;
        long p = strtol(ep, &end, 10);
        if (errno || !end || *end || p <= 0 || p > 65535) return 0;
        return (int)p;
    }
    const char *home = getenv("HOME");
    if (!home || !*home) return 0;
    char path[PATH_MAX];
    int n = snprintf(path, sizeof path, "%s/.local/share/kepler/engine.json",
                     home);
    if (n < 0 || (size_t)n >= sizeof path) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int pid = 0, port = 0;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        char *v = eq + 1;
        char *nl = strchr(v, '\n');
        if (nl) *nl = 0;
        if (!strcmp(line, "pid")) pid = atoi(v);
        else if (!strcmp(line, "port")) port = atoi(v);
    }
    fclose(f);
    if (pid > 0 && kill((pid_t)pid, 0) != 0 && errno != EPERM) return 0;
    if (port <= 0 || port > 65535) return 0;
    return port;
}

// Resolve embedding settings. Returns 0 when enabled, -1 when disabled or
// unavailable (callers fall back to lexical search).
static int embed_cfg_load(MemEmbedCfg *c) {
    memset(c, 0, sizeof *c);
    c->min_sim = MEM_SEM_DEFAULT_MIN;
    const char *enabled = getenv("KEPLER_MEMORY_EMBED");
    if (enabled && *enabled) {
        if (env_off(enabled)) return -1;
        if (!env_on(enabled) && strcasecmp(enabled, "auto")) return -1;
    }
    const char *url = getenv("KEPLER_EMBED_URL");
    if (url) {
        if (!*url) return -1;
        size_t n = strlen(url);
        if (n > 2048) return -1;
        if (strncasecmp(url, "http://", 7) && strncasecmp(url, "https://", 8))
            return -1;
        for (const unsigned char *p = (const unsigned char *)url; *p; p++)
            if (*p <= 0x20 || *p == 0x7f) return -1;
        c->url = strdup(url);
    } else {
        int port = embed_engine_port();
        if (port <= 0) return -1;
        c->url = kl_asprintf("http://127.0.0.1:%d/v1/embeddings", port);
    }
    if (!c->url) goto fail;
    const char *model = getenv("KEPLER_EMBED_MODEL");
    if (model && *model) {
        size_t n = strlen(model);
        if (n > 512 || has_control(model)) goto fail;
        c->model = strdup(model);
    } else {
        c->model = strdup("");
    }
    if (!c->model) goto fail;
    const char *key = getenv("KEPLER_EMBED_API_KEY");
    if (key && *key) {
        size_t n = strlen(key);
        if (n > 4096 || has_control(key)) goto fail;
        c->key = strdup(key);
        if (!c->key) goto fail;
    }
    const char *pf = getenv("KEPLER_EMBED_PREFIXES");
    if (pf && *pf && strcasecmp(pf, "auto")) {
        if (env_on(pf)) c->prefixes = 1;
        else if (env_off(pf)) c->prefixes = 0;
        else c->prefixes = kl_ci_contains(c->model, "e5");
    } else {
        c->prefixes = kl_ci_contains(c->model, "e5");
    }
    const char *ms = getenv("KEPLER_EMBED_MIN_SIM");
    if (ms && *ms) {
        char *end = NULL;
        errno = 0;
        double d = strtod(ms, &end);
        if (!errno && end && *end == 0 && isfinite(d) && d >= 0.0 && d <= 1.0)
            c->min_sim = d;
    }
    return 0;
fail:
    embed_cfg_free(c);
    return -1;
}

static char *embed_query_text(const MemEmbedCfg *cfg, const char *query) {
    size_t n = strlen(query);
    if (n > 4096) {
        n = 4096;
        while (n > 0 && ((unsigned char)query[n] & 0xC0) == 0x80) n--;
    }
    return kl_asprintf("%s%.*s", cfg->prefixes ? "query: " : "", (int)n, query);
}

static char *embed_entry_text(const MemEmbedCfg *cfg, const MemEntry *e) {
    KlBuf b = {0};
    if (cfg->prefixes && kl_buf_s(&b, "passage: ")) goto oom;
    if (kl_buf_s(&b, e->key) || kl_buf_c(&b, '\n')) goto oom;
    if (e->tags && e->tags[0]) {
        if (kl_buf_s(&b, "tags: ") || kl_buf_s(&b, e->tags) ||
            kl_buf_c(&b, '\n'))
            goto oom;
    }
    if (kl_buf_s(&b, e->content)) goto oom;
    if (!b.p) return strdup("");
    return b.p;
oom:
    kl_buf_free(&b);
    return NULL;
}

static void embed_sig(const MemEmbedCfg *cfg, const char *text, char out[17]) {
    uint64_t h = 14695981039346656037ULL;
    const char *parts[3] = { cfg->url, cfg->model, text };
    for (int i = 0; i < 3; i++) {
        for (const unsigned char *p = (const unsigned char *)parts[i]; *p; p++) {
            h ^= (uint64_t)*p;
            h *= 1099511628211ULL;
        }
        h ^= 0xffu;
        h *= 1099511628211ULL;
    }
    h ^= (uint64_t)(cfg->prefixes ? 1 : 0);
    h *= 1099511628211ULL;
    snprintf(out, 17, "%016llx", (unsigned long long)h);
}

static void vec_free(MemVec *v) {
    if (!v) return;
    free(v->scope);
    free(v->key);
    free(v->vec);
    memset(v, 0, sizeof *v);
}

static void veclist_free(MemVecList *l) {
    if (!l) return;
    for (int i = 0; i < l->n; i++) vec_free(&l->v[i]);
    free(l->v);
    memset(l, 0, sizeof *l);
}

static int veclist_find(const MemVecList *l, const char *scope,
                        const char *key) {
    for (int i = 0; i < l->n; i++)
        if (!strcmp(l->v[i].scope, scope) && !strcmp(l->v[i].key, key))
            return i;
    return -1;
}

// Stores ownership of `vec` on success; on failure the caller still owns it.
static int veclist_set(MemVecList *l, const char *scope, const char *key,
                       const char sig[17], float *vec, int dim) {
    int idx = veclist_find(l, scope, key);
    if (idx >= 0) {
        MemVec *v = &l->v[idx];
        free(v->vec);
        v->vec = vec;
        v->dim = dim;
        memcpy(v->sig, sig, 17);
        return 0;
    }
    if (l->n >= MEM_MAX_ENTRIES) return -1;
    if (l->n == l->cap) {
        int nc = l->cap ? l->cap * 2 : 16;
        MemVec *nv = realloc(l->v, sizeof *nv * (size_t)nc);
        if (!nv) return -1;
        l->v = nv;
        l->cap = nc;
    }
    char *sc = strdup(scope), *ky = strdup(key);
    if (!sc || !ky) {
        free(sc);
        free(ky);
        return -1;
    }
    MemVec *v = &l->v[l->n];
    memset(v, 0, sizeof *v);
    v->scope = sc;
    v->key = ky;
    memcpy(v->sig, sig, 17);
    v->dim = dim;
    v->vec = vec;
    l->n++;
    return 0;
}

static const char VEC_B64[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static char *vec_b64_encode(const unsigned char *in, size_t n, size_t *outn) {
    size_t olen = ((n + 2) / 3) * 4;
    char *out = malloc(olen + 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < n; i += 3) {
        unsigned v = (unsigned)in[i] << 16;
        if (i + 1 < n) v |= (unsigned)in[i + 1] << 8;
        if (i + 2 < n) v |= (unsigned)in[i + 2];
        out[o++] = VEC_B64[(v >> 18) & 63];
        out[o++] = VEC_B64[(v >> 12) & 63];
        out[o++] = (i + 1 < n) ? VEC_B64[(v >> 6) & 63] : '=';
        out[o++] = (i + 2 < n) ? VEC_B64[v & 63] : '=';
    }
    out[o] = 0;
    if (outn) *outn = o;
    return out;
}

static int vec_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static unsigned char *vec_b64_decode(const char *s, size_t n, size_t *outn) {
    if (!s || n == 0 || (n & 3)) return NULL;
    size_t cap = (n / 4) * 3;
    unsigned char *out = malloc(cap ? cap : 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < n; i += 4) {
        int a = vec_b64_val((unsigned char)s[i]);
        int b = vec_b64_val((unsigned char)s[i + 1]);
        unsigned char c3 = (unsigned char)s[i + 2];
        unsigned char c4 = (unsigned char)s[i + 3];
        int last = i + 4 == n;
        if (a < 0 || b < 0) goto bad;
        int pad3 = c3 == '=', pad4 = c4 == '=';
        if (pad3) {
            if (!last || !pad4) goto bad;
            out[o++] = (unsigned char)(((unsigned)a << 2) | ((unsigned)b >> 4));
            break;
        }
        int c = vec_b64_val(c3);
        if (c < 0) goto bad;
        if (pad4) {
            if (!last) goto bad;
            unsigned v = ((unsigned)a << 12) | ((unsigned)b << 6) |
                         (unsigned)c;
            out[o++] = (unsigned char)(v >> 10);
            out[o++] = (unsigned char)((v >> 2) & 0xff);
            break;
        }
        int d = vec_b64_val(c4);
        if (d < 0) goto bad;
        unsigned v = ((unsigned)a << 18) | ((unsigned)b << 12) |
                     ((unsigned)c << 6) | (unsigned)d;
        out[o++] = (unsigned char)(v >> 16);
        out[o++] = (unsigned char)((v >> 8) & 0xff);
        out[o++] = (unsigned char)(v & 0xff);
    }
    if (outn) *outn = o;
    return out;
bad:
    free(out);
    return NULL;
}

static char *vec_floats_encode(const float *v, int dim) {
    size_t n = (size_t)dim * 4;
    unsigned char *bytes = malloc(n ? n : 1);
    if (!bytes) return NULL;
    for (int i = 0; i < dim; i++) {
        uint32_t u = 0;
        memcpy(&u, &v[i], 4);
        bytes[(size_t)i * 4 + 0] = (unsigned char)(u & 0xff);
        bytes[(size_t)i * 4 + 1] = (unsigned char)((u >> 8) & 0xff);
        bytes[(size_t)i * 4 + 2] = (unsigned char)((u >> 16) & 0xff);
        bytes[(size_t)i * 4 + 3] = (unsigned char)((u >> 24) & 0xff);
    }
    char *out = vec_b64_encode(bytes, n, NULL);
    free(bytes);
    return out;
}

static int vec_floats_decode(const char *b64, int dim, float **out) {
    *out = NULL;
    if (!b64 || dim <= 0 || dim > MEM_VEC_MAX_DIM) return -1;
    size_t n = 0;
    unsigned char *bytes = vec_b64_decode(b64, strlen(b64), &n);
    if (!bytes) return -1;
    if (n != (size_t)dim * 4) {
        free(bytes);
        return -1;
    }
    float *v = malloc(sizeof(float) * (size_t)dim);
    if (!v) {
        free(bytes);
        return -1;
    }
    for (int i = 0; i < dim; i++) {
        uint32_t u = (uint32_t)bytes[(size_t)i * 4 + 0] |
                     ((uint32_t)bytes[(size_t)i * 4 + 1] << 8) |
                     ((uint32_t)bytes[(size_t)i * 4 + 2] << 16) |
                     ((uint32_t)bytes[(size_t)i * 4 + 3] << 24);
        float x = 0;
        memcpy(&x, &u, 4);
        if (!isfinite(x)) {
            free(bytes);
            free(v);
            return -1;
        }
        v[i] = x;
    }
    free(bytes);
    *out = v;
    return 0;
}

static char *vec_path(void) {
    char *dir = mem_dir();
    if (!dir) return NULL;
    char *p = kl_asprintf("%s/vectors.jsonl", dir);
    free(dir);
    return p;
}

// Cache reads are strictly best-effort: missing, oversized or malformed files
// are ignored and never fail the memory operation.
static int vec_load(MemVecList *l, int *exists) {
    memset(l, 0, sizeof *l);
    if (exists) *exists = 0;
    char *path = vec_path();
    if (!path) return -1;
    struct stat lst;
    if (lstat(path, &lst) != 0) {
        int e = errno;
        free(path);
        return e == ENOENT ? 0 : -1;
    }
    if (!S_ISREG(lst.st_mode) || lst.st_size < 0 ||
        lst.st_size > MEM_VEC_MAX_FILE) {
        free(path);
        return -1;
    }
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        free(path);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        st.st_size > MEM_VEC_MAX_FILE) {
        close(fd);
        free(path);
        return -1;
    }
    size_t size = (size_t)st.st_size;
    char *buf = malloc(size + 1);
    if (!buf) {
        close(fd);
        free(path);
        return -1;
    }
    size_t got = 0;
    while (got < size) {
        ssize_t r = read(fd, buf + got, size - got);
        if (r > 0) got += (size_t)r;
        else if (r < 0 && errno == EINTR) continue;
        else break;
    }
    close(fd);
    if (got != size) {
        free(buf);
        free(path);
        return -1;
    }
    buf[size] = 0;
    if (memchr(buf, 0, size)) {
        free(buf);
        free(path);
        return -1;
    }
    if (exists) *exists = 1;
    size_t pos = 0;
    while (pos < size) {
        size_t start = pos;
        while (pos < size && buf[pos] != '\n') pos++;
        size_t len = pos - start;
        if (pos < size) pos++;
        if (len && buf[start + len - 1] == '\r') len--;
        if (len == 0) continue;
        KlJsonCur obj = { buf + start, buf + start + len };
        KlJsonCur v;
        char *scope = NULL, *key = NULL, *sig = NULL, *b64 = NULL;
        long long dim = 0;
        int ok = 0;
        if (kl_json_member(obj, "scope", &v)) scope = kl_json_str(&v);
        if (scope && kl_json_member(obj, "key", &v)) key = kl_json_str(&v);
        if (key && kl_json_member(obj, "sig", &v)) sig = kl_json_str(&v);
        if (sig && kl_json_member(obj, "dim", &v) &&
            json_nonneg_ll(v, &dim) == 0 && kl_json_member(obj, "v", &v))
            b64 = kl_json_str(&v);
        if (scope && *scope && key && *key && sig && strlen(sig) == 16 &&
            dim > 0 && dim <= MEM_VEC_MAX_DIM && b64 &&
            strlen(scope) <= MEM_MAX_SCOPE && strlen(key) <= MEM_MAX_KEY &&
            !has_control(scope) && !has_control(key)) {
            float *vec = NULL;
            if (vec_floats_decode(b64, (int)dim, &vec) == 0) {
                if (veclist_set(l, scope, key, sig, vec, (int)dim) != 0)
                    free(vec);
                else
                    ok = 1;
            }
        }
        (void)ok;
        free(scope);
        free(key);
        free(sig);
        free(b64);
    }
    free(buf);
    free(path);
    return 0;
}

static int vec_write(const MemVecList *l) {
    char *path = vec_path();
    if (!path) return -1;
    if (l->n == 0) {
        int rc = 0;
        if (unlink(path) != 0 && errno != ENOENT) rc = -1;
        free(path);
        return rc;
    }
    KlBuf b = {0};
    for (int i = 0; i < l->n; i++) {
        const MemVec *v = &l->v[i];
        char *b64 = vec_floats_encode(v->vec, v->dim);
        if (!b64) goto oom;
        int bad = kl_buf_s(&b, "{\"scope\":") || kl_json_quote(&b, v->scope) ||
                  kl_buf_s(&b, ",\"key\":") || kl_json_quote(&b, v->key) ||
                  kl_buf_s(&b, ",\"sig\":") || kl_json_quote(&b, v->sig) ||
                  kl_buf_addf(&b, ",\"dim\":%d,\"v\":", v->dim) ||
                  kl_json_quote(&b, b64) || kl_buf_s(&b, "}\n");
        free(b64);
        if (bad) goto oom;
        if (b.n > MEM_VEC_MAX_FILE) goto oom;
    }
    char *dir = mem_dir();
    if (!dir) goto oom;
    if (mem_mkdir_p(dir) != 0) {
        free(dir);
        goto oom;
    }
    char *tmpl = kl_asprintf("%s/.vectors-XXXXXX", dir);
    free(dir);
    if (!tmpl) goto oom;
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        free(tmpl);
        goto oom;
    }
    int bad = 0;
    if (fchmod(fd, 0600) != 0) bad = 1;
    if (!bad && b.n && kl_write_all(fd, b.p, b.n) != 0) bad = 1;
    if (close(fd) != 0) bad = 1;
    if (bad || rename(tmpl, path) != 0) {
        unlink(tmpl);
        free(tmpl);
        free(path);
        kl_buf_free(&b);
        return -1;
    }
    free(tmpl);
    free(path);
    kl_buf_free(&b);
    return 0;
oom:
    free(path);
    kl_buf_free(&b);
    return -1;
}

// Remove cached vectors that no longer correspond to a live entry, or to the
// explicitly changed scope+key, after memory storage was rewritten.
static int vec_sync(const MemList *keep, const char *drop_scope,
                    const char *drop_key) {
    MemVecList cache;
    int exists = 0;
    if (vec_load(&cache, &exists) != 0) {
        veclist_free(&cache);
        return -1;
    }
    int changed = 0, out = 0;
    for (int i = 0; i < cache.n; i++) {
        int drop = 0;
        if (drop_key && drop_scope &&
            !strcmp(cache.v[i].scope, drop_scope) &&
            !strcmp(cache.v[i].key, drop_key))
            drop = 1;
        if (!drop && keep &&
            mem_find(keep, cache.v[i].scope, cache.v[i].key) < 0)
            drop = 1;
        if (drop) {
            vec_free(&cache.v[i]);
            changed = 1;
        } else {
            if (out != i) cache.v[out] = cache.v[i];
            out++;
        }
    }
    cache.n = out;
    int rc = 0;
    if (changed || (exists && cache.n == 0)) rc = vec_write(&cache);
    veclist_free(&cache);
    return rc;
}

// Run curl with a hard deadline and bounded stdout capture (stderr and stdin
// go to /dev/null); its process group is killed on timeout or overflow.
static int embed_run_curl(char *const argv[], int timeout_ms, char **out,
                          size_t *outlen) {
    *out = NULL;
    *outlen = 0;
    fflush(NULL);
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -1;
    }
    if (pid == 0) {
        setpgid(0, 0);
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDERR_FILENO);
            if (devnull > STDERR_FILENO) close(devnull);
        }
        dup2(pfd[1], STDOUT_FILENO);
        close(pfd[0]);
        if (pfd[1] > STDOUT_FILENO) close(pfd[1]);
        execvp(argv[0], argv);
        _exit(127);
    }
    setpgid(pid, pid);
    close(pfd[1]);
    fcntl(pfd[0], F_SETFL, O_NONBLOCK);
    KlBuf b = {0};
    int status = 0, exited = 0, timed = 0, too_big = 0;
    int rfd = pfd[0];
    long long deadline = kl_mono_ms() + timeout_ms;
    while ((!exited || rfd >= 0) && !too_big) {
        if (!exited) {
            pid_t wr = waitpid(pid, &status, WNOHANG);
            if (wr == pid) exited = 1;
            else if (wr < 0 && errno != EINTR) {
                timed = 1;
                break;
            }
        }
        long long left = deadline - kl_mono_ms();
        if (left <= 0) {
            timed = 1;
            break;
        }
        if (rfd >= 0) {
            struct pollfd pf = { rfd, POLLIN, 0 };
            int pr = poll(&pf, 1, left > 50 ? 50 : (int)left);
            if (pr < 0) {
                if (errno == EINTR) continue;
                timed = 1;
                break;
            }
            if (pr > 0 && (pf.revents & (POLLIN | POLLHUP | POLLERR))) {
                for (;;) {
                    char tmp[8192];
                    ssize_t r = read(rfd, tmp, sizeof tmp);
                    if (r > 0) {
                        if (b.n + (size_t)r > MEM_VEC_RESP_MAX ||
                            kl_buf_add(&b, tmp, (size_t)r) != 0) {
                            too_big = 1;
                            break;
                        }
                        continue;
                    }
                    if (r == 0) {
                        close(rfd);
                        rfd = -1;
                        break;
                    }
                    if (errno == EINTR) continue;
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    close(rfd);
                    rfd = -1;
                    break;
                }
            }
        } else if (!exited) {
            usleep(2 * 1000);
        }
    }
    if (timed || too_big) {
        kill(-pid, SIGKILL);
        if (!exited) waitpid(pid, &status, 0);
        if (rfd >= 0) close(rfd);
        kl_buf_free(&b);
        return -1;
    }
    if (rfd >= 0) close(rfd);
    if (!exited && waitpid(pid, &status, 0) != pid) {
        kl_buf_free(&b);
        return -1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        kl_buf_free(&b);
        return -1;
    }
    if (!b.p) {
        *out = strdup("");
        if (!*out) return -1;
        *outlen = 0;
        return 0;
    }
    *out = b.p;
    *outlen = b.n;
    return 0;
}

static int embed_http_post(const char *url, const char *json, size_t json_len,
                           const char *api_key, int timeout_ms, char **out,
                           size_t *outlen) {
    *out = NULL;
    *outlen = 0;
    char *dir = mem_dir();
    char *body_path = NULL, *hdr_path = NULL;
    char *bodyarg = NULL, *hdrarg = NULL;
    int rc = -1;
    if (!dir) return -1;
    if (mem_mkdir_p(dir) != 0) goto done;
    body_path = kl_asprintf("%s/.embed-XXXXXX", dir);
    if (!body_path) goto done;
    int bfd = mkstemp(body_path);
    if (bfd < 0) goto done;
    int bad = fchmod(bfd, 0600) != 0;
    if (!bad && json_len && kl_write_all(bfd, json, json_len) != 0) bad = 1;
    if (close(bfd) != 0) bad = 1;
    if (bad) goto done;
    bodyarg = kl_asprintf("@%s", body_path);
    if (!bodyarg) goto done;
    if (api_key && *api_key) {
        hdr_path = kl_asprintf("%s/.embedhdr-XXXXXX", dir);
        if (!hdr_path) goto done;
        int hfd = mkstemp(hdr_path);
        if (hfd < 0) goto done;
        char *hdr = kl_asprintf("Authorization: Bearer %s\n", api_key);
        if (!hdr) {
            close(hfd);
            goto done;
        }
        bad = fchmod(hfd, 0600) != 0 ||
              kl_write_all(hfd, hdr, strlen(hdr)) != 0;
        free(hdr);
        if (close(hfd) != 0) bad = 1;
        if (bad) goto done;
        hdrarg = kl_asprintf("@%s", hdr_path);
        if (!hdrarg) goto done;
    }
    {
        char tbuf[16];
        snprintf(tbuf, sizeof tbuf, "%d", (timeout_ms + 999) / 1000);
        char *av[32];
        int n = 0;
        av[n++] = "curl";
        av[n++] = "-sS";
        av[n++] = "--proto";
        av[n++] = "=http,https";
        av[n++] = "--connect-timeout";
        av[n++] = "3";
        av[n++] = "--max-time";
        av[n++] = tbuf;
        av[n++] = "--max-filesize";
        av[n++] = "8388608";
        av[n++] = "--request";
        av[n++] = "POST";
        av[n++] = "--header";
        av[n++] = "Content-Type: application/json";
        if (hdrarg) {
            av[n++] = "--header";
            av[n++] = hdrarg;
        }
        av[n++] = "--data-binary";
        av[n++] = bodyarg;
        av[n++] = "--url";
        av[n++] = (char *)url;
        av[n] = NULL;
        rc = embed_run_curl(av, timeout_ms, out, outlen);
    }
done:
    if (bodyarg) free(bodyarg);
    if (hdrarg) free(hdrarg);
    if (body_path) {
        unlink(body_path);
        free(body_path);
    }
    if (hdr_path) {
        unlink(hdr_path);
        free(hdr_path);
    }
    free(dir);
    return rc;
}

// Parse an OpenAI-compatible /v1/embeddings response into `expected` vectors
// indexed by element `index` (or ordinal when absent).
static int embed_parse_response(const char *body, size_t len, int expected,
                                float ***vecs_out, int **dims_out) {
    *vecs_out = NULL;
    *dims_out = NULL;
    if (!body || len == 0 || memchr(body, 0, len)) return -1;
    const char *end = NULL;
    if (kl_json_skip(body, body + len, &end, 0) != 0) return -1;
    while (end < body + len && (*end == ' ' || *end == '\t' ||
                                *end == '\n' || *end == '\r'))
        end++;
    if (end != body + len) return -1;
    KlJsonCur root = { body, body + len };
    KlJsonCur data;
    kl_json_ws(&root);
    if (root.p >= root.e || *root.p != '{') return -1;
    if (!kl_json_member(root, "data", &data)) return -1;
    kl_json_ws(&data);
    if (data.p >= data.e || *data.p != '[') return -1;
    float **out = calloc((size_t)expected, sizeof *out);
    int *dims = calloc((size_t)expected, sizeof *dims);
    if (!out || !dims) goto fail_empty;
    KlJsonCur arr = data;
    int count = 0, dim0 = 0;
    for (;;) {
        KlJsonCur elem;
        int r = kl_json_arr_next(&arr, &elem);
        if (r < 0) goto fail;
        if (r == 0) break;
        kl_json_ws(&elem);
        if (elem.p >= elem.e || *elem.p != '{') goto fail;
        long long idx = count;
        KlJsonCur iv;
        if (kl_json_member(elem, "index", &iv)) {
            if (json_nonneg_ll(iv, &idx) != 0) goto fail;
        }
        if (idx < 0 || idx >= expected || out[idx]) goto fail;
        KlJsonCur ev;
        if (!kl_json_member(elem, "embedding", &ev)) goto fail;
        kl_json_ws(&ev);
        if (ev.p >= ev.e || *ev.p != '[') goto fail;
        KlJsonCur earr = ev;
        float *vals = malloc(sizeof(float) * MEM_VEC_MAX_DIM);
        if (!vals) goto fail;
        int dim = 0;
        for (;;) {
            KlJsonCur num;
            int nr = kl_json_arr_next(&earr, &num);
            if (nr < 0) {
                free(vals);
                goto fail;
            }
            if (nr == 0) break;
            kl_json_ws(&num);
            if (num.p >= num.e || dim >= MEM_VEC_MAX_DIM) {
                free(vals);
                goto fail;
            }
            char c0 = *num.p;
            if (!((c0 >= '0' && c0 <= '9') || c0 == '-')) {
                free(vals);
                goto fail;
            }
            double d = kl_json_double(num);
            if (!isfinite(d)) {
                free(vals);
                goto fail;
            }
            vals[dim++] = (float)d;
        }
        if (dim <= 0) {
            free(vals);
            goto fail;
        }
        if (dim0 == 0) dim0 = dim;
        else if (dim != dim0) {
            free(vals);
            goto fail;
        }
        out[idx] = vals;
        dims[idx] = dim;
        count++;
    }
    kl_json_ws(&arr);
    if (arr.p != arr.e || count != expected) goto fail;
    *vecs_out = out;
    *dims_out = dims;
    return 0;
fail:
    for (int i = 0; i < expected; i++) free(out[i]);
fail_empty:
    free(out);
    free(dims);
    return -1;
}

static double vec_cosine(const float *a, const float *b, int dim) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < dim; i++) {
        double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na <= 0 || nb <= 0) return -1;
    double s = dot / sqrt(na * nb);
    if (!isfinite(s)) return -1;
    if (s > 1) s = 1;
    if (s < -1) s = -1;
    return s;
}

// ---- public operations -----------------------------------------------------

int agent_memory_save(const char *key_in, const char *content_in,
                      const char *scope_in, const char *tags_in,
                      long long ttl, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (ttl < 0 || ttl > MEM_MAX_TTL)
        return mem_err(err, "ERROR: memory_save ttl must be between 0 and "
                            "%lld seconds.", MEM_MAX_TTL);

    char *key = dup_trimmed(key_in ? key_in : "");
    if (!key) return mem_err(err, "ERROR: out of memory.");
    if (valid_ident(key, MEM_MAX_KEY, "key", err) != 0) {
        free(key);
        return -1;
    }
    char *scope = NULL;
    if (scope_in && *scope_in) scope = dup_trimmed(scope_in);
    if (!scope || !*scope) {
        free(scope);
        scope = strdup("global");
    }
    if (!scope) { free(key); return mem_err(err, "ERROR: out of memory."); }
    if (strlen(scope) > MEM_MAX_SCOPE || has_control(scope)) {
        free(key); free(scope);
        return mem_err(err, "ERROR: memory scope is invalid or too long "
                            "(limit %d bytes).", MEM_MAX_SCOPE);
    }
    char *tags = dup_trimmed(tags_in ? tags_in : "");
    if (!tags) {
        free(key); free(scope);
        return mem_err(err, "ERROR: out of memory.");
    }
    if (strlen(tags) > MEM_MAX_TAGS || has_control(tags)) {
        free(key); free(scope); free(tags);
        return mem_err(err, "ERROR: memory tags are invalid or too long "
                            "(limit %d bytes).", MEM_MAX_TAGS);
    }
    if (!content_in || !has_nonspace(content_in)) {
        free(key); free(scope); free(tags);
        return mem_err(err, "ERROR: memory_save needs a non-empty \"content\".");
    }
    if (strlen(content_in) > MEM_MAX_CONTENT) {
        free(key); free(scope); free(tags);
        return mem_err(err, "ERROR: memory content is too long "
                            "(limit %d bytes).", MEM_MAX_CONTENT);
    }
    char *content = strdup(content_in);
    if (!content) {
        free(key); free(scope); free(tags);
        return mem_err(err, "ERROR: out of memory.");
    }

    MemList list;
    if (mem_load(&list, err) != 0) {
        free(key); free(scope); free(tags); free(content);
        return -1;
    }
    long long now = (long long)time(NULL);
    int idx = mem_find(&list, scope, key);
    int version = 1;
    char *saved_id = kl_asprintf("%s/%s", scope, key);
    if (!saved_id) {
        free(key); free(scope); free(tags); free(content);
        list_free(&list);
        return mem_err(err, "ERROR: out of memory.");
    }
    if (idx >= 0) {
        MemEntry *e = &list.v[idx];
        free(e->prev);
        e->prev = e->content;
        e->content = content;
        content = NULL;
        e->prev_updated = e->updated;
        e->updated = now;
        if (e->version < 1000000000) e->version++;
        version = e->version;
        free(e->tags);
        e->tags = tags;
        tags = NULL;
        e->expires = ttl > 0 ? now + ttl : 0;
    } else {
        if (list.n >= MEM_MAX_ENTRIES) {
            free(saved_id); free(key); free(scope); free(tags); free(content);
            list_free(&list);
            return mem_err(err, "ERROR: memory store is full (limit %d "
                                "entries); forget some memories first.",
                           MEM_MAX_ENTRIES);
        }
        if (list.n == list.cap) {
            int nc = list.cap ? list.cap * 2 : 16;
            MemEntry *nv = realloc(list.v, sizeof *nv * (size_t)nc);
            if (!nv) {
                free(saved_id); free(key); free(scope); free(tags);
                free(content);
                list_free(&list);
                return mem_err(err, "ERROR: out of memory.");
            }
            list.v = nv;
            list.cap = nc;
        }
        MemEntry *e = &list.v[list.n];
        memset(e, 0, sizeof *e);
        e->key = key;
        e->scope = scope;
        e->content = content;
        e->tags = tags;
        e->prev = strdup("");
        key = scope = tags = content = NULL;
        if (!e->prev) {
            entry_free(e);
            free(saved_id);
            list_free(&list);
            return mem_err(err, "ERROR: out of memory.");
        }
        e->created = e->updated = now;
        e->version = 1;
        e->expires = ttl > 0 ? now + ttl : 0;
        list.n++;
        version = 1;
    }
    free(key); free(scope); free(tags); free(content);
    if (mem_write(&list, err) != 0) {
        free(saved_id);
        list_free(&list);
        return -1;
    }
    int chg_idx = idx >= 0 ? idx : list.n - 1;
    if (chg_idx >= 0 && chg_idx < list.n)
        vec_sync(&list, list.v[chg_idx].scope, list.v[chg_idx].key);
    list_free(&list);
    if (out) {
        if (version > 1)
            *out = kl_asprintf("updated memory \"%s\" (v%d; previous value "
                               "kept as old)", saved_id, version);
        else
            *out = kl_asprintf("saved memory \"%s\" (v1)", saved_id);
        if (!*out) {
            free(saved_id);
            return mem_err(err, "ERROR: out of memory.");
        }
    }
    free(saved_id);
    return 0;
}

static int tag_matches(const char *tags, const char *want_folded) {
    char *copy = strdup(tags ? tags : "");
    if (!copy) return 0;
    int ok = 0;
    char *save = NULL;
    for (char *tok = strtok_r(copy, ",", &save); tok;
         tok = strtok_r(NULL, ",", &save)) {
        char *t = trim_inplace(tok);
        char *f = mem_fold_dup(t);
        if (f && !strcmp(f, want_folded)) ok = 1;
        free(f);
        if (ok) break;
    }
    free(copy);
    return ok;
}

// Returns 1 on match, 0 on no match, -1 on allocation failure.
static int entry_matches(const MemEntry *e, const char *fq,
                         char **terms, int nterms, const char *scope_filter,
                         const char *tag_filter, long long *score) {
    if (scope_filter && strcmp(e->scope, scope_filter) != 0) return 0;
    if (tag_filter && !tag_matches(e->tags, tag_filter)) return 0;
    *score = 0;
    if (!fq || !*fq) return 1;
    char *fk = mem_fold_dup(e->key);
    char *fs = mem_fold_dup(e->scope);
    char *ft = mem_fold_dup(e->tags);
    char *fc = mem_fold_dup(e->content);
    if (!fk || !fs || !ft || !fc) {
        free(fk); free(fs); free(ft); free(fc);
        return -1;
    }
    int matched = 1;
    for (int i = 0; i < nterms; i++) {
        const char *t = terms[i];
        if (!strstr(fk, t) && !strstr(fs, t) && !strstr(ft, t) &&
            !strstr(fc, t)) {
            matched = 0;
            break;
        }
    }
    if (matched) {
        long long s = 0;
        if (!strcmp(fk, fq)) s += 1000;
        if (strstr(fc, fq)) s += 100;
        for (int i = 0; i < nterms; i++) {
            const char *t = terms[i];
            int c = count_occ(fk, t);
            s += (long long)(c > 4 ? 4 : c) * 50;
            c = count_occ(ft, t);
            s += (long long)(c > 4 ? 4 : c) * 20;
            c = count_occ(fs, t);
            s += (long long)(c > 4 ? 4 : c) * 5;
            c = count_occ(fc, t);
            s += (long long)(c > 10 ? 10 : c) * 3;
        }
        *score = s;
    }
    free(fk); free(fs); free(ft); free(fc);
    return matched;
}

typedef struct {
    MemEntry *e;
    long long score;
    double sim;
    int lex;
    int sem;
} MemHit;

static int hit_cmp(const void *a, const void *b) {
    const MemHit *x = a, *y = b;
    if (x->lex != y->lex) return x->lex > y->lex ? -1 : 1;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    if (x->sim != y->sim) return x->sim > y->sim ? -1 : 1;
    if (x->e->updated != y->e->updated)
        return x->e->updated > y->e->updated ? -1 : 1;
    if (x->e->version != y->e->version)
        return x->e->version > y->e->version ? -1 : 1;
    int c = strcmp(x->e->scope, y->e->scope);
    if (c) return c;
    return strcmp(x->e->key, y->e->key);
}

static int entry_filter_ok(const MemEntry *e, const char *scope_filter,
                           const char *tag_filter) {
    if (scope_filter && strcmp(e->scope, scope_filter) != 0) return 0;
    if (tag_filter && !tag_matches(e->tags, tag_filter)) return 0;
    return 1;
}

static void mem_semantic_augment(const MemList *list, const char *query,
                                 const char *scope_filter,
                                 const char *tag_filter, MemHit *hits,
                                 int *nhits_io, int max_hits) {
    MemEmbedCfg cfg;
    if (embed_cfg_load(&cfg) != 0) return;
    int ne = 0;
    for (int i = 0; i < list->n; i++)
        if (entry_filter_ok(&list->v[i], scope_filter, tag_filter)) ne++;
    if (ne <= 0) {
        embed_cfg_free(&cfg);
        return;
    }
    char *qtext = NULL;
    int *eidx = NULL, *emissing = NULL;
    char **etext = NULL;
    char (*esig)[17] = NULL;
    MemVecList cache;
    memset(&cache, 0, sizeof cache);
    float *qvec = NULL;
    int qdim = 0, cache_changed = 0;
    qtext = embed_query_text(&cfg, query);
    if (!qtext) goto cleanup;
    if (vec_load(&cache, NULL) != 0) memset(&cache, 0, sizeof cache);
    eidx = malloc(sizeof *eidx * (size_t)ne);
    emissing = malloc(sizeof *emissing * (size_t)ne);
    etext = calloc((size_t)ne, sizeof *etext);
    esig = calloc((size_t)ne, sizeof *esig);
    if (!eidx || !emissing || !etext || !esig) goto cleanup;
    int k = 0, nmissing = 0;
    for (int i = 0; i < list->n; i++) {
        const MemEntry *e = &list->v[i];
        if (!entry_filter_ok(e, scope_filter, tag_filter)) continue;
        eidx[k] = i;
        etext[k] = embed_entry_text(&cfg, e);
        if (!etext[k]) goto cleanup;
        embed_sig(&cfg, etext[k], esig[k]);
        int ci = veclist_find(&cache, e->scope, e->key);
        if (ci < 0 || strcmp(cache.v[ci].sig, esig[k]) != 0 ||
            cache.v[ci].dim <= 0)
            emissing[nmissing++] = k;
        k++;
    }
    int pos = 0;
    long long deadline = kl_mono_ms() + MEM_EMBED_TIMEOUT_MS;
    for (int batch = 0; batch < MEM_VEC_BATCHES_PER_RECALL; batch++) {
        if (batch > 0 && pos >= nmissing) break;
        long long left = deadline - kl_mono_ms();
        if (left <= 0) break;
        const char *inputs[MEM_VEC_BATCH];
        int slots[MEM_VEC_BATCH];
        int ninputs = 0, nslots = 0;
        if (batch == 0) inputs[ninputs++] = qtext;
        int room = MEM_VEC_BATCH - (batch == 0 ? 1 : 0);
        while (nslots < room && pos < nmissing) {
            slots[nslots] = emissing[pos++];
            inputs[ninputs++] = etext[slots[nslots]];
            nslots++;
        }
        KlBuf body = {0};
        int bad = kl_buf_s(&body, "{\"input\":[") != 0;
        for (int i = 0; !bad && i < ninputs; i++) {
            if (i && kl_buf_c(&body, ',') != 0) {
                bad = 1;
                break;
            }
            if (kl_json_quote(&body, inputs[i]) != 0) bad = 1;
        }
        if (!bad && kl_buf_c(&body, ']') != 0) bad = 1;
        if (!bad && cfg.model[0]) {
            if (kl_buf_s(&body, ",\"model\":") != 0 ||
                kl_json_quote(&body, cfg.model) != 0)
                bad = 1;
        }
        if (!bad && kl_buf_c(&body, '}') != 0) bad = 1;
        if (bad) {
            kl_buf_free(&body);
            break;
        }
        char *resp = NULL;
        size_t resplen = 0;
        left = deadline - kl_mono_ms();
        int sent = left <= 0 ? -1 :
            embed_http_post(cfg.url, body.p, body.n, cfg.key,
                            left > INT_MAX ? INT_MAX : (int)left,
                            &resp, &resplen);
        kl_buf_free(&body);
        if (sent != 0) break;
        float **vecs = NULL;
        int *dims = NULL;
        int parsed = embed_parse_response(resp, resplen, ninputs, &vecs,
                                          &dims);
        free(resp);
        if (parsed != 0) break;
        int offset = batch == 0 ? 1 : 0;
        if (batch == 0) {
            qvec = vecs[0];
            qdim = dims[0];
            vecs[0] = NULL;
        }
        for (int j = 0; j < nslots; j++) {
            int vi = j + offset;
            if (!vecs[vi] || dims[vi] <= 0) continue;
            int slot = slots[j];
            const MemEntry *e = &list->v[eidx[slot]];
            if (veclist_set(&cache, e->scope, e->key, esig[slot], vecs[vi],
                            dims[vi]) == 0) {
                vecs[vi] = NULL;
                cache_changed = 1;
            }
        }
        for (int i = 0; i < ninputs; i++) free(vecs[i]);
        free(vecs);
        free(dims);
    }
    if (qvec && qdim > 0) {
        for (int slot = 0; slot < ne; slot++) {
            const MemEntry *e = &list->v[eidx[slot]];
            int ci = veclist_find(&cache, e->scope, e->key);
            if (ci < 0 || strcmp(cache.v[ci].sig, esig[slot]) != 0 ||
                cache.v[ci].dim != qdim)
                continue;
            double sim = vec_cosine(qvec, cache.v[ci].vec, qdim);
            if (sim < cfg.min_sim) continue;
            int found = -1;
            for (int h = 0; h < *nhits_io; h++)
                if (hits[h].e == e) {
                    found = h;
                    break;
                }
            long long bonus = (long long)(MEM_SEM_BONUS * sim);
            if (found >= 0) {
                hits[found].score += bonus;
                hits[found].sim = sim;
                hits[found].sem = 1;
            } else if (*nhits_io < max_hits) {
                MemHit *h = &hits[(*nhits_io)++];
                h->e = (MemEntry *)e;
                h->score = bonus;
                h->sim = sim;
                h->lex = 0;
                h->sem = 1;
            }
        }
    }
    if (cache_changed) vec_write(&cache);
cleanup:
    free(qvec);
    if (etext)
        for (int i = 0; i < ne; i++) free(etext[i]);
    free(etext);
    free(esig);
    free(eidx);
    free(emissing);
    free(qtext);
    veclist_free(&cache);
    embed_cfg_free(&cfg);
}

static int buf_content(KlBuf *b, const char *s) {
    if (kl_buf_s(b, s ? s : "")) return -1;
    size_t n = s ? strlen(s) : 0;
    if (n == 0 || s[n - 1] != '\n') return kl_buf_c(b, '\n');
    return 0;
}

// Select matching entries in ranked order. The returned array borrows
// pointers from `list`; the caller frees the arrays, not their elements.
// With hybrid!=0 a non-empty query also includes semantic hits from optional
// embeddings; out_sims, when requested, receives -1 for lexical-only hits and
// the cosine similarity for semantic hits.
static int mem_select(const MemList *list, const char *query_in,
                      const char *scope_in, const char *tag_in, int hybrid,
                      MemEntry ***out_v, int *out_n, double **out_sims,
                      int *out_had_filter, char **err) {
    if (out_v) *out_v = NULL;
    if (out_n) *out_n = 0;
    if (out_sims) *out_sims = NULL;
    if (out_had_filter) *out_had_filter = 0;
    char *query = NULL, *scope = NULL, *tag = NULL, *tag_f = NULL, *fq = NULL;
    char *qwork = NULL;
    char **terms = NULL;
    MemHit *hits = NULL;
    MemEntry **sel = NULL;
    double *sims = NULL;
    int nhits = 0, rc = -1;

    query = dup_trimmed(query_in ? query_in : "");
    scope = dup_trimmed(scope_in && *scope_in ? scope_in : "");
    tag = dup_trimmed(tag_in && *tag_in ? tag_in : "");
    if (!query || !scope || !tag) {
        mem_err(err, "ERROR: out of memory.");
        goto done;
    }
    if (out_had_filter) *out_had_filter = scope[0] != 0 || tag[0] != 0;
    tag_f = tag[0] ? mem_fold_dup(tag) : NULL;
    if (tag[0] && !tag_f) {
        mem_err(err, "ERROR: out of memory.");
        goto done;
    }
    fq = query[0] ? mem_fold_dup(query) : NULL;
    if (query[0] && !fq) {
        mem_err(err, "ERROR: out of memory.");
        goto done;
    }
    int nterms = 0;
    if (fq && fq[0]) {
        qwork = strdup(fq);
        size_t max_terms = strlen(fq) + 1;
        terms = calloc(max_terms, sizeof *terms);
        if (!qwork || !terms) {
            mem_err(err, "ERROR: out of memory.");
            goto done;
        }
        char *save = NULL;
        for (char *t = strtok_r(qwork, " \t\r\n", &save); t;
             t = strtok_r(NULL, " \t\r\n", &save))
            terms[nterms++] = t;
    }
    if (list->n > 0) {
        hits = malloc(sizeof *hits * (size_t)list->n);
        if (!hits) {
            mem_err(err, "ERROR: out of memory.");
            goto done;
        }
    }
    for (int i = 0; i < list->n; i++) {
        long long score = 0;
        int m = entry_matches(&list->v[i], fq, terms, nterms,
                              scope[0] ? scope : NULL,
                              tag_f ? tag_f : NULL, &score);
        if (m < 0) {
            mem_err(err, "ERROR: out of memory.");
            goto done;
        }
        if (m) {
            hits[nhits].e = &list->v[i];
            hits[nhits].score = score;
            hits[nhits].sim = -1;
            hits[nhits].lex = 1;
            hits[nhits].sem = 0;
            nhits++;
        }
    }
    if (hybrid && query[0] && list->n > 0)
        mem_semantic_augment(list, query, scope[0] ? scope : NULL,
                             tag_f ? tag_f : NULL, hits, &nhits, list->n);
    if (nhits > 1) qsort(hits, (size_t)nhits, sizeof *hits, hit_cmp);
    if (nhits > 0) {
        sel = malloc(sizeof *sel * (size_t)nhits);
        if (!sel) {
            mem_err(err, "ERROR: out of memory.");
            goto done;
        }
        if (out_sims) {
            sims = malloc(sizeof *sims * (size_t)nhits);
            if (!sims) {
                mem_err(err, "ERROR: out of memory.");
                goto done;
            }
            for (int i = 0; i < nhits; i++)
                sims[i] = hits[i].sem ? hits[i].sim : -1.0;
        }
        for (int i = 0; i < nhits; i++) sel[i] = hits[i].e;
    }
    if (out_v) *out_v = sel;
    else free(sel);
    if (out_n) *out_n = nhits;
    if (out_sims) {
        *out_sims = sims;
        sims = NULL;
    }
    sel = NULL;
    rc = 0;
done:
    free(query); free(scope); free(tag); free(tag_f); free(fq);
    free(qwork); free(terms); free(hits); free(sel); free(sims);
    return rc;
}

int agent_memory_recall(const char *query_in, const char *scope_in,
                        const char *tag_in, int limit, int history,
                        char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (limit <= 0) limit = 10;
    if (limit > 50) limit = 50;
    char *query_display = dup_trimmed(query_in ? query_in : "");
    if (!query_display) return mem_err(err, "ERROR: out of memory.");

    MemList list;
    if (mem_load(&list, err) != 0) {
        free(query_display);
        return -1;
    }
    MemEntry **sel = NULL;
    double *sims = NULL;
    int nhits = 0, had_filter = 0;
    if (mem_select(&list, query_display, scope_in, tag_in, 1, &sel, &nhits,
                   &sims, &had_filter, err) != 0) {
        free(query_display);
        list_free(&list);
        return -1;
    }
    if (nhits == 0) {
        if (list.n == 0 && !query_display[0] && !had_filter) {
            *out = strdup("(memory is empty)");
        } else {
            *out = strdup("(no matching memories)");
        }
        free(query_display);
        free(sel);
        free(sims);
        list_free(&list);
        if (!*out) return mem_err(err, "ERROR: out of memory.");
        return 0;
    }
    KlBuf b = {0};
    int shown = nhits < limit ? nhits : limit;
    int bad = 0;
    for (int i = 0; i < shown; i++) {
        MemEntry *e = sel[i];
        char tb[40], eb[40], ptb[40];
        fmt_time(e->updated, tb, sizeof tb);
        if (i > 0) bad |= kl_buf_c(&b, '\n');
        bad |= kl_buf_addf(&b, "[%s] %s (v%d, updated %s", e->scope, e->key,
                           e->version, tb);
        if (e->tags && e->tags[0]) bad |= kl_buf_addf(&b, "; tags: %s", e->tags);
        if (e->expires > 0) {
            fmt_time(e->expires, eb, sizeof eb);
            bad |= kl_buf_addf(&b, "; expires %s", eb);
        }
        if (sims && sims[i] >= 0.0) bad |= kl_buf_addf(&b, "; sim %.2f", sims[i]);
        bad |= kl_buf_s(&b, ")\n");
        bad |= buf_content(&b, e->content);
        if (history && e->version > 1 && e->prev && e->prev[0]) {
            fmt_time(e->prev_updated, ptb, sizeof ptb);
            bad |= kl_buf_addf(&b, "old (v%d, updated %s):\n",
                               e->version - 1, ptb);
            bad |= buf_content(&b, e->prev);
        }
    }
    if (nhits > shown)
        bad |= kl_buf_addf(&b, "(%d of %d matching memories shown; raise "
                               "limit)\n", shown, nhits);
    free(query_display);
    free(sel);
    free(sims);
    list_free(&list);
    if (bad) {
        kl_buf_free(&b);
        return mem_err(err, "ERROR: out of memory.");
    }
    *out = b.p ? b.p : strdup("");
    if (!*out) return mem_err(err, "ERROR: out of memory.");
    return 0;
}

int agent_memory_forget(const char *key_in, const char *scope_in, int all,
                        char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    char *key = dup_trimmed(key_in ? key_in : "");
    char *scope = dup_trimmed(scope_in && *scope_in ? scope_in : "");
    if (!key || !scope) {
        free(key); free(scope);
        return mem_err(err, "ERROR: out of memory.");
    }
    if (!all) {
        if (!key[0]) {
            free(key); free(scope);
            return mem_err(err, "ERROR: memory_forget needs a non-empty "
                                "\"key\" (or all=true).");
        }
        if (valid_ident(key, MEM_MAX_KEY, "key", err) != 0) {
            free(key); free(scope);
            return -1;
        }
        if (!scope[0]) {
            free(scope);
            scope = strdup("global");
            if (!scope) {
                free(key);
                return mem_err(err, "ERROR: out of memory.");
            }
        }
        if (strlen(scope) > MEM_MAX_SCOPE || has_control(scope)) {
            free(key); free(scope);
            return mem_err(err, "ERROR: memory scope is invalid or too long "
                                "(limit %d bytes).", MEM_MAX_SCOPE);
        }
    } else if (scope[0] && (strlen(scope) > MEM_MAX_SCOPE ||
                            has_control(scope))) {
        free(key); free(scope);
        return mem_err(err, "ERROR: memory scope is invalid or too long "
                            "(limit %d bytes).", MEM_MAX_SCOPE);
    }

    MemList list;
    if (mem_load(&list, err) != 0) {
        free(key); free(scope);
        return -1;
    }
    if (all) {
        int removed = 0, keep = 0;
        for (int i = 0; i < list.n; i++) {
            int match = !scope[0] || !strcmp(list.v[i].scope, scope);
            if (match) {
                entry_free(&list.v[i]);
                removed++;
            } else {
                if (keep != i) list.v[keep] = list.v[i];
                keep++;
            }
        }
        list.n = keep;
        if (removed > 0 && mem_write(&list, err) != 0) {
            list_free(&list);
            free(key); free(scope);
            return -1;
        }
        if (removed > 0) vec_sync(&list, NULL, NULL);
        if (out) {
            if (scope[0])
                *out = kl_asprintf("forgot %d %s in scope \"%s\"",
                                   removed, removed == 1 ? "memory" : "memories",
                                   scope);
            else
                *out = kl_asprintf("forgot %d %s", removed,
                                   removed == 1 ? "memory" : "memories");
            if (!*out) {
                list_free(&list);
                free(key); free(scope);
                return mem_err(err, "ERROR: out of memory.");
            }
        }
        list_free(&list);
        free(key); free(scope);
        return 0;
    }
    int idx = mem_find(&list, scope, key);
    if (idx < 0) {
        char *id = kl_asprintf("%s/%s", scope, key);
        list_free(&list);
        free(key); free(scope);
        if (!id) return mem_err(err, "ERROR: out of memory.");
        int rc = mem_err(err, "ERROR: memory \"%s\" not found.", id);
        free(id);
        return rc;
    }
    int version = list.v[idx].version;
    char *id = kl_asprintf("%s/%s", scope, key);
    if (!id) {
        list_free(&list);
        free(key); free(scope);
        return mem_err(err, "ERROR: out of memory.");
    }
    entry_free(&list.v[idx]);
    if (idx + 1 < list.n)
        memmove(&list.v[idx], &list.v[idx + 1],
                sizeof list.v[0] * (size_t)(list.n - idx - 1));
    list.n--;
    if (mem_write(&list, err) != 0) {
        free(id);
        list_free(&list);
        free(key); free(scope);
        return -1;
    }
    vec_sync(&list, NULL, NULL);
    list_free(&list);
    free(key); free(scope);
    if (out) {
        *out = kl_asprintf("forgot memory \"%s\" (v%d)", id, version);
        if (!*out) {
            free(id);
            return mem_err(err, "ERROR: out of memory.");
        }
    }
    free(id);
    return 0;
}

int agent_memory_path(char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    char *dir = mem_dir();
    if (!dir)
        return mem_err(err, "ERROR: cannot locate memory directory "
                            "(set HOME, XDG_DATA_HOME or KEPLER_MEMORY_DIR).");
    char *path = kl_asprintf("%s/memory.jsonl", dir);
    free(dir);
    if (!path) return mem_err(err, "ERROR: out of memory.");
    if (out) *out = path;
    else free(path);
    return 0;
}

static int mem_entry_scope_key_cmp(const void *a, const void *b) {
    const MemEntry *x = *(MemEntry *const *)a;
    const MemEntry *y = *(MemEntry *const *)b;
    int c = strcmp(x->scope, y->scope);
    if (c) return c;
    return strcmp(x->key, y->key);
}

static int snapshot_build(MemEntry *const *entries, int n, char **out,
                          char **err) {
    KlBuf b = {0};
    if (kl_buf_s(&b, "{\"format\":\"kepler-memory\",\"version\":1,"
                     "\"entries\":[") != 0)
        goto oom;
    for (int i = 0; i < n; i++) {
        if (i && kl_buf_c(&b, ',') != 0) goto oom;
        if (mem_entry_json(&b, entries[i]) != 0) goto oom;
    }
    if (kl_buf_s(&b, "]}\n") != 0) goto oom;
    if (b.n > AGENT_MEMORY_IMPORT_MAX) {
        kl_buf_free(&b);
        return mem_err(err, "ERROR: memory snapshot is too large "
                            "(limit %d MiB).",
                       AGENT_MEMORY_IMPORT_MAX / (1024 * 1024));
    }
    *out = b.p;
    b.p = NULL;
    kl_buf_free(&b);
    return 0;
oom:
    kl_buf_free(&b);
    return mem_err(err, "ERROR: out of memory.");
}

int agent_memory_export(const char *query_in, const char *scope_in,
                        const char *tag_in, int limit, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    char *query = dup_trimmed(query_in ? query_in : "");
    char *scope = dup_trimmed(scope_in ? scope_in : "");
    char *tag = dup_trimmed(tag_in ? tag_in : "");
    if (!query || !scope || !tag) {
        free(query); free(scope); free(tag);
        return mem_err(err, "ERROR: out of memory.");
    }
    MemList list;
    if (mem_load(&list, err) != 0) {
        free(query); free(scope); free(tag);
        return -1;
    }
    MemEntry **sel = NULL;
    int n = 0, bad = 0;
    if (query[0]) {
        if (mem_select(&list, query, scope, tag, 0, &sel, &n, NULL, NULL,
                       err) != 0)
            bad = 1;
    } else {
        char *tag_f = tag[0] ? mem_fold_dup(tag) : NULL;
        if (tag[0] && !tag_f) {
            mem_err(err, "ERROR: out of memory.");
            bad = 1;
        } else if (list.n > 0) {
            sel = malloc(sizeof *sel * (size_t)list.n);
            if (!sel) {
                mem_err(err, "ERROR: out of memory.");
                bad = 1;
            } else {
                for (int i = 0; i < list.n; i++) {
                    if (scope[0] && strcmp(list.v[i].scope, scope)) continue;
                    if (tag_f && !tag_matches(list.v[i].tags, tag_f)) continue;
                    sel[n++] = &list.v[i];
                }
                if (n > 1)
                    qsort(sel, (size_t)n, sizeof *sel,
                          mem_entry_scope_key_cmp);
            }
        }
        free(tag_f);
    }
    if (!bad && limit > 0 && n > limit) n = limit;
    char *snap = NULL;
    if (!bad && snapshot_build(sel, n, &snap, err) != 0) bad = 1;
    free(sel);
    free(query);
    free(scope);
    free(tag);
    list_free(&list);
    if (bad) return -1;
    if (out) *out = snap;
    else free(snap);
    return 0;
}

static int snapshot_parse(const char *json, size_t len, MemList *out,
                          int *expired_out, char **err) {
    memset(out, 0, sizeof *out);
    if (expired_out) *expired_out = 0;
    if (!json || len == 0)
        return mem_err(err, "ERROR: memory snapshot is empty.");
    if (len > AGENT_MEMORY_IMPORT_MAX)
        return mem_err(err, "ERROR: memory snapshot is too large "
                            "(limit %d MiB).",
                       AGENT_MEMORY_IMPORT_MAX / (1024 * 1024));
    if (memchr(json, 0, len))
        return mem_err(err, "ERROR: memory snapshot contains a NUL byte.");
    const char *end = NULL;
    if (kl_json_skip(json, json + len, &end, 0) != 0)
        return mem_err(err, "ERROR: memory snapshot is not valid JSON.");
    while (end < json + len && (*end == ' ' || *end == '\t' ||
                                *end == '\n' || *end == '\r'))
        end++;
    if (end != json + len)
        return mem_err(err, "ERROR: memory snapshot has trailing data "
                            "after JSON.");
    KlJsonCur root = { json, json + len };
    KlJsonCur v;
    kl_json_ws(&root);
    if (root.p >= root.e || *root.p != '{')
        return mem_err(err, "ERROR: memory snapshot must be a JSON object.");
    if (!kl_json_member(root, "format", &v))
        return mem_err(err, "ERROR: memory snapshot needs "
                            "\"format\": \"kepler-memory\".");
    char *fmt = kl_json_str(&v);
    if (!fmt)
        return mem_err(err, "ERROR: memory snapshot \"format\" must be "
                            "a string.");
    int fmt_ok = !strcmp(fmt, "kepler-memory");
    free(fmt);
    if (!fmt_ok)
        return mem_err(err, "ERROR: memory snapshot format must be "
                            "\"kepler-memory\".");
    if (!kl_json_member(root, "version", &v))
        return mem_err(err, "ERROR: memory snapshot needs \"version\": 1.");
    long long version = 0;
    if (json_nonneg_ll(v, &version) != 0)
        return mem_err(err, "ERROR: memory snapshot \"version\" must be "
                            "an integer.");
    if (version != 1)
        return mem_err(err, "ERROR: memory snapshot version %lld is not "
                            "supported (expected 1).", version);
    if (!kl_json_member(root, "entries", &v))
        return mem_err(err, "ERROR: memory snapshot needs an "
                            "\"entries\" array.");
    kl_json_ws(&v);
    if (v.p >= v.e || *v.p != '[')
        return mem_err(err, "ERROR: memory snapshot \"entries\" must be "
                            "a JSON array.");
    KlJsonCur arr = v;
    long long now = (long long)time(NULL);
    int expired = 0, idx = 0, rc = -1;
    for (;;) {
        KlJsonCur elem;
        int r = kl_json_arr_next(&arr, &elem);
        if (r < 0) {
            mem_err(err, "ERROR: memory snapshot entries array is malformed.");
            goto done;
        }
        if (r == 0) break;
        idx++;
        MemEntry e;
        int keep = 0;
        if (parse_line(elem.p, (size_t)(elem.e - elem.p), now, &e, &keep) != 0) {
            mem_err(err, "ERROR: memory snapshot entry %d is invalid.", idx);
            goto done;
        }
        if (!keep) {
            expired++;
            continue;
        }
        if (mem_find(out, e.scope, e.key) >= 0) {
            char *id = kl_asprintf("%s/%s", e.scope, e.key);
            if (id) {
                mem_err(err, "ERROR: memory snapshot has duplicate entry "
                             "\"%s\".", id);
                free(id);
            } else {
                mem_err(err, "ERROR: out of memory.");
            }
            entry_free(&e);
            goto done;
        }
        if (out->n >= MEM_MAX_ENTRIES) {
            entry_free(&e);
            mem_err(err, "ERROR: memory snapshot has too many entries "
                         "(limit %d).", MEM_MAX_ENTRIES);
            goto done;
        }
        if (out->n == out->cap) {
            int nc = out->cap ? out->cap * 2 : 16;
            MemEntry *nv = realloc(out->v, sizeof *nv * (size_t)nc);
            if (!nv) {
                entry_free(&e);
                mem_err(err, "ERROR: out of memory.");
                goto done;
            }
            out->v = nv;
            out->cap = nc;
        }
        out->v[out->n++] = e;
    }
    kl_json_ws(&arr);
    if (arr.p != arr.e) {
        mem_err(err, "ERROR: memory snapshot entries array is malformed.");
        goto done;
    }
    if (expired_out) *expired_out = expired;
    rc = 0;
done:
    if (rc != 0) list_free(out);
    return rc;
}

// Merge is value-oriented: an entry whose content, tags and expiry already
// match the snapshot is unchanged, even if local timestamps/version moved on
// since the snapshot was written. This keeps repeated imports idempotent.
static int mem_entry_same(const MemEntry *a, const MemEntry *b) {
    return a->expires == b->expires &&
           !strcmp(a->content, b->content) && !strcmp(a->tags, b->tags);
}

int agent_memory_import(const char *json, size_t len, int replace,
                        AgentMemoryImportStats *stats, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (stats) memset(stats, 0, sizeof *stats);
    MemList imported;
    int expired = 0;
    if (snapshot_parse(json, len, &imported, &expired, err) != 0)
        return -1;
    int nimport = imported.n;
    if (replace) {
        if (mem_write(&imported, err) != 0) {
            list_free(&imported);
            return -1;
        }
        vec_sync(&imported, NULL, NULL);
        if (stats) {
            stats->entries = nimport;
            stats->added = nimport;
            stats->expired = expired;
        }
        int rc = 0;
        if (out) {
            if (expired)
                *out = kl_asprintf("replaced memory store with %d %s "
                                   "(%d expired skipped)", nimport,
                                   nimport == 1 ? "memory" : "memories",
                                   expired);
            else
                *out = kl_asprintf("replaced memory store with %d %s",
                                   nimport, nimport == 1 ? "memory" : "memories");
            if (!*out) rc = mem_err(err, "ERROR: out of memory.");
        }
        list_free(&imported);
        return rc;
    }
    MemList store;
    if (mem_load(&store, err) != 0) {
        list_free(&imported);
        return -1;
    }
    int newslots = 0;
    for (int i = 0; i < imported.n; i++)
        if (mem_find(&store, imported.v[i].scope, imported.v[i].key) < 0)
            newslots++;
    if (store.n + newslots > MEM_MAX_ENTRIES) {
        list_free(&store);
        list_free(&imported);
        return mem_err(err, "ERROR: memory import would exceed the limit of "
                            "%d entries.", MEM_MAX_ENTRIES);
    }
    if (store.n + newslots > store.cap) {
        int nc = store.cap ? store.cap : 16;
        while (nc < store.n + newslots) nc *= 2;
        MemEntry *nv = realloc(store.v, sizeof *nv * (size_t)nc);
        if (!nv) {
            list_free(&store);
            list_free(&imported);
            return mem_err(err, "ERROR: out of memory.");
        }
        store.v = nv;
        store.cap = nc;
    }
    long long now = (long long)time(NULL);
    int added = 0, updated = 0, unchanged = 0;
    for (int i = 0; i < imported.n; i++) {
        MemEntry *imp = &imported.v[i];
        int idx = mem_find(&store, imp->scope, imp->key);
        if (idx < 0) {
            store.v[store.n++] = *imp;
            memset(imp, 0, sizeof *imp);
            added++;
            continue;
        }
        MemEntry *cur = &store.v[idx];
        if (mem_entry_same(cur, imp)) {
            unchanged++;
            continue;
        }
        long long ver = cur->version > imp->version
                            ? (long long)cur->version : (long long)imp->version;
        if (ver < 1000000000) ver++;
        free(cur->prev);
        cur->prev = cur->content;
        cur->prev_updated = cur->updated;
        cur->content = imp->content;
        imp->content = NULL;
        free(cur->tags);
        cur->tags = imp->tags;
        imp->tags = NULL;
        cur->expires = imp->expires;
        cur->updated = now;
        cur->version = (int)ver;
        updated++;
    }
    int rc = mem_write(&store, err);
    if (rc == 0) {
        vec_sync(&store, NULL, NULL);
        if (stats) {
            stats->entries = nimport;
            stats->added = added;
            stats->updated = updated;
            stats->unchanged = unchanged;
            stats->expired = expired;
        }
        if (out) {
            if (expired)
                *out = kl_asprintf("imported %d %s (%d added, %d updated, "
                                   "%d unchanged; %d expired skipped)",
                                   nimport, nimport == 1 ? "memory" : "memories",
                                   added, updated, unchanged, expired);
            else
                *out = kl_asprintf("imported %d %s (%d added, %d updated, "
                                   "%d unchanged)",
                                   nimport, nimport == 1 ? "memory" : "memories",
                                   added, updated, unchanged);
            if (!*out) rc = mem_err(err, "ERROR: out of memory.");
        }
    }
    list_free(&store);
    list_free(&imported);
    return rc;
}

// ---- dialogue fact extraction ---------------------------------------------
//
// Deterministic, model-free extraction of durable facts the user explicitly
// asked to remember ("запомни: ...", "remember that ...") plus a small set
// of anchored profile statements (name, location, preference, work, ...).
// Candidates are only suggestions: nothing is written to the store here.

#define MEM_EXTRACT_MAX 16
#define MEM_EXTRACT_FACT_MAX 1000

typedef struct {
    const char *prefix;
    const char *key;
    const char *source;
} MemExtractRule;

static const MemExtractRule mem_extract_rules[] = {
    { "меня зовут",              "user-name",        "name" },
    { "my name is",              "user-name",        "name" },
    { "я живу в",                "user-location",    "location" },
    { "i live in",               "user-location",    "location" },
    { "я предпочитаю",           "user-preference",  "preference" },
    { "i prefer",                "user-preference",  "preference" },
    { "я работаю",               "user-work",        "work" },
    { "i work",                  "user-work",        "work" },
    { "я родился в",             "user-birthplace",  "birthplace" },
    { "я родилась в",            "user-birthplace",  "birthplace" },
    { "i was born in",           "user-birthplace",  "birthplace" },
};

static const char *const mem_extract_triggers[] = {
    "запомни", "запомните", "не забудь", "не забудьте",
    "remember", "note that", "don't forget", "do not forget",
};

static unsigned long long mem_fnv1a(const char *s) {
    unsigned long long h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (unsigned long long)*p;
        h *= 1099511628211ULL;
    }
    return h;
}

static int mem_word_boundary(unsigned char c) {
    return c == 0 || isspace(c) || c == ':' || c == ',' || c == '-' ||
           c == 0xe2 /* UTF-8 dash/— lead byte */ || c == '.' || c == '!';
}

static void mem_skip_seps(const char **p) {
    while (**p && (isspace((unsigned char)**p) || **p == ':' || **p == ',' ||
                   **p == '-' || **p == '.'))
        (*p)++;
}

// Trim, collapse whitespace to one space and drop trailing ASCII punctuation.
// Returns NULL when fewer than two non-space bytes remain or the fact is too
// long. The result is NUL-terminated and UTF-8 is never cut mid-sequence.
static char *mem_norm_fact(const char *s, size_t len) {
    while (len && isspace((unsigned char)*s)) { s++; len--; }
    while (len && (isspace((unsigned char)s[len - 1]) ||
                   s[len - 1] == '.' || s[len - 1] == ';' ||
                   s[len - 1] == ',' || s[len - 1] == '!')) len--;
    if (!len) return NULL;
    char *out = malloc(len + 1);
    if (!out) return NULL;
    size_t o = 0, i = 0;
    int pending = 0;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        if (isspace(c)) {
            pending = 1;
            i++;
            continue;
        }
        if (pending && o > 0) out[o++] = ' ';
        pending = 0;
        // Keep the original bytes, but cap the fact length on a UTF-8
        // boundary so very long sentences do not become memory entries.
        size_t clen = 1;
        if (c >= 0xf0 && i + 3 < len) clen = 4;
        else if (c >= 0xe0 && i + 2 < len) clen = 3;
        else if (c >= 0xc0 && i + 1 < len) clen = 2;
        if (o + clen > MEM_EXTRACT_FACT_MAX) break;
        memcpy(out + o, s + i, clen);
        o += clen;
        i += clen;
    }
    out[o] = 0;
    while (o && (out[o - 1] == ' ' || out[o - 1] == '.' || out[o - 1] == ',' ||
                 out[o - 1] == ';' || out[o - 1] == '!'))
        out[--o] = 0;
    if (o < 2) { free(out); return NULL; }
    return out;
}

void agent_memory_candidates_free(AgentMemoryCandidate *cands, int ncands) {
    if (!cands) return;
    for (int i = 0; i < ncands; i++) {
        free(cands[i].key);
        free(cands[i].content);
        free(cands[i].scope);
        free(cands[i].tags);
        free(cands[i].source);
    }
    free(cands);
}

static int mem_cand_add(AgentMemoryCandidate **v, int *n, const char *key,
                        const char *content, const char *scope,
                        const char *tags, const char *source) {
    for (int i = 0; i < *n; i++) {
        if (strcmp((*v)[i].key, key) == 0) {
            char *nc = strdup(content);
            if (!nc) return -1;
            free((*v)[i].content);
            (*v)[i].content = nc;
            return 0;
        }
    }
    if (*n >= MEM_EXTRACT_MAX) return 0;
    AgentMemoryCandidate *nv = realloc(*v, sizeof **v * (size_t)(*n + 1));
    if (!nv) return -1;
    *v = nv;
    AgentMemoryCandidate *c = &nv[*n];
    memset(c, 0, sizeof *c);
    c->key = strdup(key);
    c->content = strdup(content);
    c->scope = strdup(scope);
    c->tags = strdup(tags);
    c->source = strdup(source);
    if (!c->key || !c->content || !c->scope || !c->tags || !c->source) {
        free(c->key); free(c->content); free(c->scope); free(c->tags);
        free(c->source);
        memset(c, 0, sizeof *c);
        return -1;
    }
    (*n)++;
    return 0;
}

int agent_memory_extract(const char *text, const char *scope_in,
                         const char *tags_in, AgentMemoryCandidate **cands_out,
                         int *ncands_out, char **err) {
    if (cands_out) *cands_out = NULL;
    if (ncands_out) *ncands_out = 0;
    if (err) *err = NULL;
    if (!cands_out || !ncands_out)
        return mem_err(err, "ERROR: memory_extract needs output pointers.");

    char *scope = dup_trimmed(scope_in ? scope_in : "");
    if (!scope) return mem_err(err, "ERROR: out of memory.");
    if (!*scope) { free(scope); scope = strdup("global"); }
    if (!scope) return mem_err(err, "ERROR: out of memory.");
    if (strlen(scope) > MEM_MAX_SCOPE || has_control(scope)) {
        free(scope);
        return mem_err(err, "ERROR: memory scope is invalid or too long "
                            "(limit %d bytes).", MEM_MAX_SCOPE);
    }
    char *tags_raw = dup_trimmed(tags_in ? tags_in : "");
    if (!tags_raw) { free(scope); return mem_err(err, "ERROR: out of memory."); }
    if (strlen(tags_raw) > MEM_MAX_TAGS || has_control(tags_raw)) {
        free(scope); free(tags_raw);
        return mem_err(err, "ERROR: memory tags are invalid or too long "
                            "(limit %d bytes).", MEM_MAX_TAGS);
    }
    int tags_given = *tags_raw != 0;
    if (!tags_given) { free(tags_raw); tags_raw = strdup("auto"); }
    if (!tags_raw) { free(scope); return mem_err(err, "ERROR: out of memory."); }

    AgentMemoryCandidate *cands = NULL;
    int ncands = 0;
    if (text) {
        const char *p = text;
        while (*p) {
            while (*p && (isspace((unsigned char)*p) || *p == '\r' ||
                          *p == '\n'))
                p++;
            if (!*p) break;
            const char *start = p;
            int question = 0;
            while (*p && *p != '\n' && *p != '.' && *p != '!' && *p != '?') {
                if (*p == ';') break;
                p++;
            }
            const char *end = p;
            if (*p == '?') question = 1;
            if (*p) p++;
            // Trim leading whitespace, quotes and list bullets.
            while (start < end && (isspace((unsigned char)*start) ||
                                   *start == '"' || *start == '\'' ||
                                   *start == '-' || *start == '*')) start++;
            while (end > start && isspace((unsigned char)end[-1])) end--;
            if (end - start < 2 || end - start > 4000) continue;

            size_t slen = (size_t)(end - start);
            char *orig = strndup(start, slen);
            char *fold = orig ? mem_fold_dup(orig) : NULL;
            if (!orig || !fold) { free(orig); free(fold); continue; }
            size_t core = 0;
            // Drop a leading connective so "и меня зовут ..." still matches.
            const char *const conn[] = { "и ", "а ", "also ", "and ", "but ",
                                         "но ", "пожалуйста ", "please " };
            for (int pass = 0; pass < 2; pass++) {
                for (size_t k = 0; k < sizeof conn / sizeof conn[0]; k++) {
                    size_t cl = strlen(conn[k]);
                    if (strncmp(fold + core, conn[k], cl) == 0) {
                        core += cl;
                        break;
                    }
                }
            }
            const char *fo = fold + core;
            const char *oa = orig + core;
            int matched = 0;

            if (!question) {
                for (size_t k = 0;
                     k < sizeof mem_extract_triggers / sizeof mem_extract_triggers[0];
                     k++) {
                    const char *tr = mem_extract_triggers[k];
                    size_t tl = strlen(tr);
                    if (strncmp(fo, tr, tl) != 0) continue;
                    if (!mem_word_boundary((unsigned char)fo[tl])) continue;
                    const char *rest = fo + tl;
                    mem_skip_seps(&rest);
                    static const char ru_that[] = "что ";
                    size_t rl = sizeof ru_that - 1;
                    if (strncmp(rest, ru_that, rl) == 0) rest += rl;
                    else if (strncmp(rest, "that ", 5) == 0) rest += 5;
                    while (*rest && isspace((unsigned char)*rest)) rest++;
                    const char *ob = oa + (rest - fo);
                    if ((size_t)(orig + slen - ob) > 0) {
                        char *content = mem_norm_fact(ob,
                                                      (size_t)(orig + slen - ob));
                        if (content) {
                            char key[32];
                            snprintf(key, sizeof key, "fact-%016llx",
                                     mem_fnv1a(content));
                            if (mem_cand_add(&cands, &ncands, key, content,
                                             scope, tags_raw, "explicit") != 0) {
                                free(content);
                                free(orig); free(fold); free(scope);
                                free(tags_raw);
                                agent_memory_candidates_free(cands, ncands);
                                return mem_err(err, "ERROR: out of memory.");
                            }
                            free(content);
                            matched = 1;
                        }
                    }
                    break;
                }
            }
            if (!matched && !question) {
                for (size_t k = 0;
                     k < sizeof mem_extract_rules / sizeof mem_extract_rules[0];
                     k++) {
                    const MemExtractRule *r = &mem_extract_rules[k];
                    size_t pl = strlen(r->prefix);
                    if (strncmp(fo, r->prefix, pl) != 0) continue;
                    if (!mem_word_boundary((unsigned char)fo[pl])) continue;
                    const char *rest = fo + pl;
                    mem_skip_seps(&rest);
                    if (!*rest) continue;
                    char *content = mem_norm_fact(orig + core, slen - core);
                    if (!content) continue;
                    char *tags_use = tags_raw;
                    char *tags_alloc = NULL;
                    if (!tags_given)
                        tags_alloc = tags_use = strdup("auto,profile");
                    if (tags_use &&
                        mem_cand_add(&cands, &ncands, r->key, content, scope,
                                     tags_use, r->source) != 0) {
                        free(tags_alloc);
                        free(content);
                        free(orig); free(fold); free(scope);
                        free(tags_raw);
                        agent_memory_candidates_free(cands, ncands);
                        return mem_err(err, "ERROR: out of memory.");
                    }
                    free(tags_alloc);
                    free(content);
                    break;
                }
            }
            free(orig);
            free(fold);
        }
    }

    free(scope);
    free(tags_raw);
    *cands_out = cands;
    *ncands_out = ncands;
    return 0;
}
