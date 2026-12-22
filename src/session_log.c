// session_log.c — append-only JSON Lines journal for one chat session.
#define _POSIX_C_SOURCE 200809L

#include "session_log.h"
#include "kl_util.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

struct SessionLog {
    FILE *fp;            // append handle, NULL after a write failure or close
    char *path;
    long *off;           // byte offset of every record
    int n, cap;
    int broken;
};

static int parse_line(const char *line, char **role, char **text,
                      long long *ts);

void slog_json_escape(FILE *f, const char *s) { kl_json_fput(f, s); }

static char *meta_path_for(const char *journal) {
    if (!journal || !*journal) return NULL;
    size_t n = strlen(journal) + 6;
    char *p = malloc(n);
    if (p) snprintf(p, n, "%s.meta", journal);
    return p;
}

int slog_meta_read(const char *journal, SlogMeta *m) {
    if (!m) return -1;
    memset(m, 0, sizeof *m);
    m->ctx = -1;
    char *p = meta_path_for(journal);
    if (!p) return -1;
    FILE *f = fopen(p, "r");
    free(p);
    if (!f) return -1;
    char line[PATH_MAX + 48];
    while (fgets(line, sizeof line, f)) {
        char *e = line + strlen(line);
        while (e > line && (e[-1] == '\n' || e[-1] == '\r')) *--e = 0;
        if (!strncmp(line, "model=", 6))
            snprintf(m->model, sizeof m->model, "%s", line + 6);
        else if (!strncmp(line, "ctx=", 4))
            m->ctx = atoi(line + 4);
        else if (!strncmp(line, "version=", 8))
            snprintf(m->version, sizeof m->version, "%s", line + 8);
    }
    fclose(f);
    return 0;
}

int slog_meta_write(const char *journal, const char *model, int ctx,
                    const char *version) {
    char *p = meta_path_for(journal);
    if (!p) return -1;
    // 0600 from the first byte: the model path can name a private checkpoint.
    int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    free(p);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "w");
    if (!f) { close(fd); return -1; }
    char vm[PATH_MAX], vv[sizeof ((SlogMeta*)0)->version];
    snprintf(vm, sizeof vm, "%s", model ? model : "");
    snprintf(vv, sizeof vv, "%s", version ? version : "");
    for (char *q = vm; *q; q++) if (*q == '\n' || *q == '\r') *q = ' ';
    for (char *q = vv; *q; q++) if (*q == '\n' || *q == '\r') *q = ' ';
    fprintf(f, "version=%s\nmodel=%s\nctx=%d\n", vv, vm, ctx);
    return fclose(f) == 0 ? 0 : -1;
}

int slog_default_dir(char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    const char *d = getenv("KLLM_CHAT_LOG_DIR");
    if (d && *d) {
        if (snprintf(out, cap, "%s", d) >= (int)cap) return -1;
        return 0;
    }
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg && *xdg) {
        if (snprintf(out, cap, "%s/kepler/sessions", xdg) >= (int)cap) return -1;
        return 0;
    }
    const char *home = getenv("HOME");
    if (!home || !*home) return -1;
    if (snprintf(out, cap, "%s/.local/share/kepler/sessions", home) >= (int)cap)
        return -1;
    return 0;
}

static const char *default_dir(void) {
    static char buf[PATH_MAX];
    return slog_default_dir(buf, sizeof buf) == 0 ? buf : NULL;
}

// mkdir -p with private permissions; every component is attempted and an
// existing one is fine, so the data dir's parents do not have to exist yet.
static int make_dirs(const char *dir) {
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

SessionLog *slog_open(const char *dir) {
    if (!dir) dir = default_dir();
    if (!dir || make_dirs(dir) != 0) return NULL;

    SessionLog *l = calloc(1, sizeof *l);
    if (!l) return NULL;
    char path[PATH_MAX];
    time_t t = time(NULL);
    struct tm tm;
    localtime_r(&t, &tm);
    snprintf(path, sizeof path, "%s/chat-%04d%02d%02d-%02d%02d%02d-%ld.jsonl",
             dir, tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
             tm.tm_hour, tm.tm_min, tm.tm_sec, (long)getpid());

    l->path = strdup(path);
    if (!l->path) { free(l); return NULL; }
    int fd = open(path, O_CREAT | O_WRONLY | O_APPEND, 0600);
    if (fd < 0) { free(l->path); free(l); return NULL; }
    l->fp = fdopen(fd, "a");
    if (!l->fp) { close(fd); unlink(path); free(l->path); free(l); return NULL; }
    if (ftello(l->fp) < 0) l->broken = 1;
    return l;
}

void slog_close(SessionLog *l) {
    if (!l) return;
    if (l->fp) fclose(l->fp);
    free(l->off);
    free(l->path);
    free(l);
}

const char *slog_path(const SessionLog *l) { return l ? l->path : NULL; }
int slog_count(const SessionLog *l) { return l ? l->n : 0; }

// Record the byte offset of every complete line. A torn final append (no
// newline) is not indexed: appending after it would glue two records together.
static int index_scan(FILE *f, long **offp, int *np, off_t *complete,
                      char **first_text) {
    long *off = NULL;
    int n = 0, cap = 0;
    off_t end = 0;
    char *line = NULL;
    size_t lc = 0;
    for (;;) {
        off_t at = ftello(f);
        if (at < 0 || at > LONG_MAX) { free(off); free(line); return -1; }
        ssize_t got = getline(&line, &lc, f);
        if (got < 0) break;
        if (got == 0) continue;
        if (line[got - 1] != '\n') break;
        if (n == cap) {
            int nc = cap ? cap * 2 : 64;
            long *p = realloc(off, sizeof *p * (size_t)nc);
            if (!p) { free(off); free(line); return -1; }
            off = p;
            cap = nc;
        }
        off[n++] = (long)at;
        end = at + (off_t)got;
        if (n == 1 && first_text) {
            char *r = NULL, *t = NULL;
            if (parse_line(line, &r, &t, NULL) == 0) *first_text = t;
            free(r);
        }
    }
    free(line);
    *offp = off;
    *np = n;
    if (complete) *complete = end;
    return 0;
}

SessionLog *slog_open_path(const char *path) {
    if (!path || !*path) return NULL;
    FILE *rf = fopen(path, "r");
    if (!rf) return NULL;
    long *off = NULL;
    int n = 0;
    off_t complete = 0;
    if (index_scan(rf, &off, &n, &complete, NULL) != 0) {
        fclose(rf);
        free(off);
        return NULL;
    }
    fclose(rf);
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) { free(off); return NULL; }
    if ((off_t)st.st_size > complete && truncate(path, complete) != 0) {
        free(off);
        return NULL;
    }
    int fd = open(path, O_WRONLY | O_APPEND);
    if (fd < 0) { free(off); return NULL; }
    SessionLog *l = calloc(1, sizeof *l);
    if (!l) { close(fd); free(off); return NULL; }
    l->path = strdup(path);
    l->fp = l->path ? fdopen(fd, "a") : NULL;
    if (!l->fp) {
        if (l->path) { close(fd); free(l->path); } else close(fd);
        free(off);
        free(l);
        return NULL;
    }
    // fopen("a") starts its stream position at 0 even though writes go to the
    // end; without this ftello() would report 0 and the first new record would
    // be indexed at the wrong byte.
    if (fseeko(l->fp, 0, SEEK_END) != 0) l->broken = 1;
    l->off = off;
    l->n = n;
    l->cap = n;
    return l;
}

SessionLog *slog_open_path_create(const char *path) {
    if (!path || !*path) return NULL;
    const char *slash = strrchr(path, '/');
    if (slash && slash != path) {
        char dir[PATH_MAX];
        size_t n = (size_t)(slash - path);
        if (n >= sizeof dir) return NULL;
        memcpy(dir, path, n);
        dir[n] = 0;
        if (make_dirs(dir) != 0) return NULL;
    }
    if (access(path, F_OK) != 0) {
        int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (fd < 0) return NULL;
        close(fd);
    }
    return slog_open_path(path);
}

int slog_peek(const char *path, int *count, char **first_text) {
    if (count) *count = 0;
    if (first_text) *first_text = NULL;
    if (!path || !*path) return -1;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    long *off = NULL;
    int n = 0;
    int rc = index_scan(f, &off, &n, NULL, first_text);
    fclose(f);
    free(off);
    if (rc != 0) return -1;
    if (count) *count = n;
    return 0;
}

int slog_append_path(const char *path, const char *role, const char *text) {
    if (!path || !*path) return -1;
    const char *slash = strrchr(path, '/');
    if (slash && slash != path) {
        char dir[PATH_MAX];
        size_t n = (size_t)(slash - path);
        if (n >= sizeof dir) return -1;
        memcpy(dir, path, n);
        dir[n] = 0;
        if (make_dirs(dir) != 0) return -1;
    }
    KlBuf b = {0};
    int rc = -1;
    if (kl_buf_s(&b, "{\"role\":") != 0 || kl_json_quote(&b, role) != 0 ||
        kl_buf_s(&b, ",\"content\":") != 0 ||
        kl_json_quote(&b, text) != 0 ||
        kl_buf_addf(&b, ",\"ts\":%lld}\n", (long long)time(NULL)) != 0)
        goto done;
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (fd < 0) goto done;
    if (kl_write_all(fd, b.p, b.n) == 0) rc = 0;
    if (close(fd) != 0) rc = -1;
done:
    kl_buf_free(&b);
    return rc;
}

int slog_append(SessionLog *l, const char *role, const char *text) {
    if (!l || l->broken || !l->fp) return -1;
    off_t at = ftello(l->fp);
    if (at < 0 || at > LONG_MAX) { l->broken = 1; return -1; }
    fputs("{\"role\":\"", l->fp);
    kl_json_fput(l->fp, role ? role : "");
    fputs("\",\"content\":\"", l->fp);
    kl_json_fput(l->fp, text ? text : "");
    fprintf(l->fp, "\",\"ts\":%lld}\n", (long long)time(NULL));
    if (fflush(l->fp) != 0) {
        l->broken = 1;
        fclose(l->fp);
        l->fp = NULL;
        return -1;
    }
    if (l->n == l->cap) {
        int cap = l->cap ? l->cap * 2 : 64;
        long *p = realloc(l->off, sizeof *p * (size_t)cap);
        if (!p) {
            // The record is on disk but unindexed; stop using the journal
            // rather than read pages with a wrong index.
            l->broken = 1;
            fclose(l->fp);
            l->fp = NULL;
            return -1;
        }
        l->off = p;
        l->cap = cap;
    }
    l->off[l->n++] = (long)at;
    return 0;
}

// Decode the escapes our writer produces (and the usual JSON set). `out` has
// room for at least end - p + 1 bytes; returns the written length.
static size_t json_unescape(const char *p, const char *end, char *out) {
    size_t n = 0;
    while (p < end) {
        unsigned char c = (unsigned char)*p++;
        if (c != '\\' || p >= end) { out[n++] = (char)c; continue; }
        unsigned char e = (unsigned char)*p++;
        switch (e) {
        case '"': out[n++] = '"'; break;
        case '\\': out[n++] = '\\'; break;
        case '/': out[n++] = '/'; break;
        case 'b': out[n++] = '\b'; break;
        case 'f': out[n++] = '\f'; break;
        case 'n': out[n++] = '\n'; break;
        case 'r': out[n++] = '\r'; break;
        case 't': out[n++] = '\t'; break;
        case 'u': {
            unsigned cp = 0;
            int k = 0;
            for (; k < 4 && p < end; k++) {
                int d = (unsigned char)*p;
                if (d >= '0' && d <= '9') d -= '0';
                else if (d >= 'a' && d <= 'f') d -= 'a' - 10;
                else if (d >= 'A' && d <= 'F') d -= 'A' - 10;
                else break;
                cp = cp * 16 + (unsigned)d;
                p++;
            }
            if (k < 4) { out[n++] = '?'; break; }   // malformed: keep going
            if (cp < 0x80) out[n++] = (char)cp;
            else if (cp < 0x800) {
                out[n++] = (char)(0xC0 | (cp >> 6));
                out[n++] = (char)(0x80 | (cp & 0x3F));
            } else {
                out[n++] = (char)(0xE0 | (cp >> 12));
                out[n++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                out[n++] = (char)(0x80 | (cp & 0x3F));
            }
            break;
        }
        default: out[n++] = (char)e;
        }
    }
    out[n] = 0;
    return n;
}

// Parse one line of our own format:
//   {"role":"...","content":"..."}
static int parse_line(const char *line, char **role, char **text,
                      long long *ts) {
    const char *p = line;
    if (ts) *ts = 0;
    while (*p == ' ' || *p == '\t') p++;
    if (strncmp(p, "{\"role\":\"", 9) != 0) return -1;
    p += 9;
    const char *re = p;
    while (*re && *re != '"') re += (*re == '\\' && re[1]) ? 2 : 1;
    if (!*re || strncmp(re, "\",\"content\":\"", 13) != 0) return -1;
    const char *ce = re + 13;
    const char *te = ce;
    long long stamp = 0;
    for (;;) {
        if (!*te) return -1;
        if (*te == '\\' && te[1]) { te += 2; continue; }
        if (*te == '"' && (te[1] == '}' || te[1] == ',')) {
            const char *q = te + 1;
            if (*q == ',') {
                if (strncmp(q, ",\"ts\":", 6) != 0) return -1;
                q += 6;
                while (*q == ' ' || *q == '\t') q++;
                int any = 0;
                long long v = 0;
                while (*q >= '0' && *q <= '9') {
                    if (v < 1000000000000LL) v = v * 10 + (*q - '0');
                    any = 1;
                    q++;
                }
                if (!any) return -1;
                stamp = v;
            }
            if (*q != '}') return -1;
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
            if (!*q) break;
        }
        te++;
    }
    size_t rn = (size_t)(re - p), tn = (size_t)(te - ce);
    char *r = malloc(rn + 1), *t = malloc(tn + 1);
    if (!r || !t) { free(r); free(t); return -1; }
    json_unescape(p, re, r);
    json_unescape(ce, te, t);
    *role = r;
    *text = t;
    if (ts) *ts = stamp;
    return 0;
}

static int read_at(FILE *f, long off, char **role, char **text,
                   long long *ts) {
    char *line = NULL;
    size_t cap = 0;
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) return -1;
    ssize_t got = getline(&line, &cap, f);
    if (got < 0) { free(line); return -1; }
    int rc = parse_line(line, role, text, ts);
    free(line);
    return rc;
}

int slog_read_ts(SessionLog *l, int i, char **role, char **text,
                 long long *ts) {
    if (role) *role = NULL;
    if (text) *text = NULL;
    if (ts) *ts = 0;
    if (!l || i < 0 || i >= l->n) return -1;
    FILE *f = fopen(l->path, "r");
    if (!f) return -1;
    int rc = read_at(f, l->off[i], role, text, ts);
    fclose(f);
    return rc;
}

int slog_read(SessionLog *l, int i, char **role, char **text) {
    return slog_read_ts(l, i, role, text, NULL);
}

int slog_each(SessionLog *l, int from, int to, SlogVisit fn, void *ctx) {
    if (!l || !fn) return -1;
    if (from < 0) from = 0;
    if (to < 0 || to > l->n) to = l->n;
    if (from >= to) return 0;
    FILE *f = fopen(l->path, "r");
    if (!f) return -1;
    int rc = 0;
    for (int i = from; i < to; i++) {
        char *role = NULL, *text = NULL;
        if (read_at(f, l->off[i], &role, &text, NULL) != 0) { rc = -1; break; }
        int stop = fn(ctx, role, text);
        free(role);
        free(text);
        if (stop) break;
    }
    fclose(f);
    return rc;
}

int slog_scan_file(const char *path, SlogScanVisit fn, void *ctx) {
    if (!path || !*path || !fn) return -1;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char *line = NULL;
    size_t lc = 0;
    int idx = 0, rc = 0;
    for (;;) {
        off_t at = ftello(f);
        if (at < 0 || at > LONG_MAX) { rc = -1; break; }
        ssize_t got = getline(&line, &lc, f);
        if (got < 0) break;
        if (got == 0) continue;
        if (line[got - 1] != '\n') break;   // torn final line: not a record
        char *role = NULL, *text = NULL;
        long long ts = 0;
        int ok = parse_line(line, &role, &text, &ts) == 0;
        int stop = 0;
        if (ok) stop = fn(ctx, idx, role, text, ts, (long long)at);
        free(role);
        free(text);
        idx++;
        if (stop) break;
    }
    free(line);
    fclose(f);
    return rc;
}

int slog_read_offset(const char *path, long long off, char **role,
                     char **text, long long *ts) {
    if (role) *role = NULL;
    if (text) *text = NULL;
    if (ts) *ts = 0;
    if (!path || !*path || off < 0 || off > LONG_MAX) return -1;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int rc = read_at(f, (long)off, role, text, ts);
    fclose(f);
    return rc;
}
