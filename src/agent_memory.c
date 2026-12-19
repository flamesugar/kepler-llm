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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MEM_MAX_KEY      64
#define MEM_MAX_SCOPE    64
#define MEM_MAX_CONTENT  4096
#define MEM_MAX_TAGS     256
#define MEM_MAX_ENTRIES  500
#define MEM_MAX_FILE     (2 * 1024 * 1024)
#define MEM_MAX_TTL      (10LL * 365 * 24 * 3600)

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

static int parse_long_field(KlJsonCur obj, const char *key, long long def,
                            long long *out) {
    KlJsonCur v;
    if (!kl_json_member(obj, key, &v)) {
        *out = def;
        return 0;
    }
    long long x = kl_json_ll(v);
    *out = x < 0 ? def : x;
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
    parse_long_field(obj, "created", 0, &created);
    parse_long_field(obj, "updated", created, &updated);
    parse_long_field(obj, "version", 1, &version);
    parse_long_field(obj, "expires", 0, &expires);
    parse_long_field(obj, "prev_updated", 0, &prev_updated);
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

static int mem_write(const MemList *list, char **err) {
    KlBuf b = {0};
    for (int i = 0; i < list->n; i++) {
        const MemEntry *e = &list->v[i];
        if (kl_buf_s(&b, "{\"key\":") || kl_json_quote(&b, e->key) ||
            kl_buf_s(&b, ",\"scope\":") || kl_json_quote(&b, e->scope) ||
            kl_buf_s(&b, ",\"content\":") || kl_json_quote(&b, e->content) ||
            kl_buf_s(&b, ",\"tags\":") || kl_json_quote(&b, e->tags) ||
            kl_buf_addf(&b, ",\"created\":%lld,\"updated\":%lld,"
                            "\"version\":%d,\"expires\":%lld,"
                            "\"prev_updated\":%lld,\"prev\":",
                        e->created, e->updated, e->version, e->expires,
                        e->prev_updated) ||
            kl_json_quote(&b, e->prev) || kl_buf_s(&b, "}\n"))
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
} MemHit;

static int hit_cmp(const void *a, const void *b) {
    const MemHit *x = a, *y = b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    if (x->e->updated != y->e->updated)
        return x->e->updated > y->e->updated ? -1 : 1;
    if (x->e->version != y->e->version)
        return x->e->version > y->e->version ? -1 : 1;
    int c = strcmp(x->e->scope, y->e->scope);
    if (c) return c;
    return strcmp(x->e->key, y->e->key);
}

static int buf_content(KlBuf *b, const char *s) {
    if (kl_buf_s(b, s ? s : "")) return -1;
    size_t n = s ? strlen(s) : 0;
    if (n == 0 || s[n - 1] != '\n') return kl_buf_c(b, '\n');
    return 0;
}

int agent_memory_recall(const char *query_in, const char *scope_in,
                        const char *tag_in, int limit, int history,
                        char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (limit <= 0) limit = 10;
    if (limit > 50) limit = 50;
    char *query = dup_trimmed(query_in ? query_in : "");
    char *scope = dup_trimmed(scope_in && *scope_in ? scope_in : "");
    char *tag = dup_trimmed(tag_in && *tag_in ? tag_in : "");
    if (!query || !scope || !tag) {
        free(query); free(scope); free(tag);
        return mem_err(err, "ERROR: out of memory.");
    }
    char *tag_f = tag[0] ? mem_fold_dup(tag) : NULL;
    if (tag[0] && !tag_f) {
        free(query); free(scope); free(tag);
        return mem_err(err, "ERROR: out of memory.");
    }
    char *fq = query[0] ? mem_fold_dup(query) : NULL;
    if (query[0] && !fq) {
        free(query); free(scope); free(tag); free(tag_f);
        return mem_err(err, "ERROR: out of memory.");
    }
    char **terms = NULL;
    char *qwork = NULL;
    int nterms = 0;
    if (fq && fq[0]) {
        qwork = strdup(fq);
        size_t max_terms = strlen(fq) + 1;
        terms = calloc(max_terms, sizeof *terms);
        if (!qwork || !terms) {
            free(qwork); free(terms); free(fq); free(query); free(scope);
            free(tag); free(tag_f);
            return mem_err(err, "ERROR: out of memory.");
        }
        char *save = NULL;
        for (char *t = strtok_r(qwork, " \t\r\n", &save); t;
             t = strtok_r(NULL, " \t\r\n", &save))
            terms[nterms++] = t;
    }
    char *query_display = query;
    query = NULL;

    MemList list;
    if (mem_load(&list, err) != 0) {
        free(qwork); free(terms); free(fq); free(query_display);
        free(scope); free(tag); free(tag_f);
        return -1;
    }
    MemHit *hits = NULL;
    int nhits = 0;
    if (list.n > 0) {
        hits = malloc(sizeof *hits * (size_t)list.n);
        if (!hits) {
            list_free(&list);
            free(qwork); free(terms); free(fq); free(query_display);
            free(scope); free(tag); free(tag_f);
            return mem_err(err, "ERROR: out of memory.");
        }
    }
    for (int i = 0; i < list.n; i++) {
        long long score = 0;
        int m = entry_matches(&list.v[i], fq, terms, nterms,
                              scope[0] ? scope : NULL,
                              tag_f ? tag_f : NULL, &score);
        if (m < 0) {
            free(hits);
            list_free(&list);
            free(qwork); free(terms); free(fq); free(query_display);
            free(scope); free(tag); free(tag_f);
            return mem_err(err, "ERROR: out of memory.");
        }
        if (m) {
            hits[nhits].e = &list.v[i];
            hits[nhits].score = score;
            nhits++;
        }
    }
    int had_filter = scope[0] || tag_f;
    // scope/tag/fq are not needed after matching; keep had_filter for output.
    free(qwork); free(terms); free(fq); free(scope); free(tag); free(tag_f);
    if (nhits == 0) {
        if (list.n == 0 && !query_display[0] && !had_filter) {
            *out = strdup("(memory is empty)");
        } else {
            *out = strdup("(no matching memories)");
        }
        free(query_display);
        free(hits);
        list_free(&list);
        if (!*out) return mem_err(err, "ERROR: out of memory.");
        return 0;
    }
    qsort(hits, (size_t)nhits, sizeof *hits, hit_cmp);
    KlBuf b = {0};
    int shown = nhits < limit ? nhits : limit;
    int bad = 0;
    for (int i = 0; i < shown; i++) {
        MemEntry *e = hits[i].e;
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
    free(hits);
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
