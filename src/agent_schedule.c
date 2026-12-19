// agent_schedule.c — built-in local reminders with repeat and catch-up.
//
// Reminders live in a private JSON-lines file under $KEPLER_SCHEDULE_DIR,
// $XDG_DATA_HOME/kepler/schedule or ~/.local/share/kepler/schedule (0700
// directory, 0600 files, atomic temp+rename writes). Each reminder has a
// numeric id, title, message, due time and optional repeat interval; firing a
// due reminder logs it to a bounded audit history and sends a desktop
// notification through notify-send (argv, no shell). A repeating reminder
// that slept through several occurrences fires once and records how many
// were collapsed. Store mutations take an exclusive flock so the daemon and
// CLI/agent edits cannot drop each other's changes.
#include "agent_tools_internal.h"
#include "kl_json.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define SCHED_MAX_JOBS       AGENT_SCHEDULE_MAX_JOBS
#define SCHED_MAX_TITLE      AGENT_SCHEDULE_MAX_TITLE
#define SCHED_MAX_MESSAGE    AGENT_SCHEDULE_MAX_MESSAGE
#define SCHED_MAX_EVERY      AGENT_SCHEDULE_MAX_EVERY
#define SCHED_MAX_STORE      (4u * 1024u * 1024u)
#define SCHED_MAX_HISTORY    500
#define SCHED_MAX_HIST_FILE  (2u * 1024u * 1024u)
#define SCHED_MAX_ERROR      256
#define SCHED_MAX_ID         1000000000LL

typedef struct {
    long long id;
    char *title;
    char *message;
    long long due;
    long long every;
    long long created;
    long long updated;
    long long last_fired;
    long long fired;
    int drop;           // runtime only: one-shot fired, remove on write
} SchedJob;

typedef struct {
    SchedJob *v;
    int n, cap;
} JobList;

typedef struct {
    long long at;
    long long id;
    char *title;
    char *message;
    long long due;
    long long next;
    long long missed;
    char notify[16];    // sent | unavailable | failed
    char *error;
} HistEvent;

typedef struct {
    HistEvent *v;
    int n, cap;
} HistList;

// ---- small helpers ---------------------------------------------------------

static int sched_err(char **err, const char *fmt, ...) {
    if (!err) return -1;
    va_list ap;
    va_start(ap, fmt);
    *err = kl_vasprintf(fmt, ap);
    va_end(ap);
    return -1;
}

static char *sched_trimmed_dup(const char *in) {
    if (!in) return NULL;
    char *s = strdup(in);
    if (!s) return NULL;
    char *t = kl_trim(s);
    if (t != s) memmove(s, t, strlen(t) + 1);
    return s;
}

static int has_control(const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        if (*p < 0x20 || *p == 0x7f) return 1;
    return 0;
}

// Allow newlines, tabs and CR inside reminder body text; reject other C0/DEL.
static int has_bad_control_ws(const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        if (c == '\n' || c == '\r' || c == '\t') continue;
        if (c < 0x20 || c == 0x7f) return 1;
    }
    return 0;
}

static int has_nonspace(const char *s) {
    for (; *s; s++)
        if (!isspace((unsigned char)*s)) return 1;
    return 0;
}

static void fmt_time(long long t, char *out, size_t cap) {
    time_t tt = (time_t)t;
    struct tm tm;
    if (!gmtime_r(&tt, &tm) || !strftime(out, cap, "%Y-%m-%d %H:%M UTC", &tm))
        snprintf(out, cap, "?");
}

// Compact relative duration with at most two units: "1d 2h", "1h 1m", "59s".
static void fmt_delta(long long sec, char *out, size_t cap) {
    if (sec < 0) sec = 0;
    long long d = sec / 86400;
    long long h = (sec % 86400) / 3600;
    long long m = (sec % 3600) / 60;
    long long s = sec % 60;
    size_t off = 0;
    out[0] = 0;
    struct { long long v; const char *u; } parts[] = {
        { d, "d" }, { h, "h" }, { m, "m" }, { s, "s" }
    };
    int shown = 0;
    for (size_t i = 0; i < sizeof parts / sizeof parts[0] && shown < 2; i++) {
        if (parts[i].v == 0 && (shown > 0 || i + 1 < sizeof parts / sizeof parts[0]))
            continue;
        int n = snprintf(out + off, off < cap ? cap - off : 0, "%s%lld%s",
                         shown ? " " : "", parts[i].v, parts[i].u);
        if (n < 0 || (size_t)n >= (off < cap ? cap - off : 0)) break;
        off += (size_t)n;
        shown++;
    }
    if (shown == 0) snprintf(out, cap, "0s");
}

static char *flatten_dup(const char *s) {
    if (!s) return strdup("");
    char *o = malloc(strlen(s) + 1);
    if (!o) return NULL;
    size_t n = 0;
    for (const char *p = s; *p; p++) {
        char c = *p;
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        o[n++] = c;
    }
    o[n] = 0;
    return o;
}

// ---- storage paths and atomic writes ---------------------------------------

static char *sched_dir(void) {
    const char *env = getenv("KEPLER_SCHEDULE_DIR");
    if (env && *env) {
        size_t n = strlen(env);
        while (n > 1 && env[n - 1] == '/') n--;
        return kl_asprintf("%.*s", (int)n, env);
    }
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg && xdg[0] == '/') {
        size_t n = strlen(xdg);
        while (n > 1 && xdg[n - 1] == '/') n--;
        return kl_asprintf("%.*s/kepler/schedule", (int)n, xdg);
    }
    const char *home = getenv("HOME");
    if (home && home[0]) {
        size_t n = strlen(home);
        while (n > 1 && home[n - 1] == '/') n--;
        return kl_asprintf("%.*s/.local/share/kepler/schedule", (int)n, home);
    }
    return NULL;
}

static int sched_mkdir_p(const char *dir) {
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

static int sched_read_file(const char *dir, const char *name, size_t max,
                           const char *label, char **out, size_t *out_len,
                           char **err) {
    *out = NULL;
    *out_len = 0;
    char *path = kl_asprintf("%s/%s", dir, name);
    if (!path) return sched_err(err, "ERROR: out of memory.");
    struct stat lst;
    if (lstat(path, &lst) != 0) {
        if (errno == ENOENT) { free(path); return 0; }
        int e = errno;
        free(path);
        return sched_err(err, "ERROR: cannot stat %s: %s.", label,
                         strerror(e));
    }
    if (!S_ISREG(lst.st_mode)) {
        free(path);
        return sched_err(err, "ERROR: %s is not a regular file.", label);
    }
    if (lst.st_size < 0 || (unsigned long long)lst.st_size > max) {
        free(path);
        return sched_err(err, "ERROR: %s is too large (limit %zu MiB).",
                         label, max / (1024u * 1024u));
    }
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        int e = errno;
        free(path);
        return sched_err(err, "ERROR: cannot open %s: %s.", label,
                         strerror(e));
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (unsigned long long)st.st_size > max) {
        close(fd);
        free(path);
        return sched_err(err, "ERROR: %s is invalid or too large.", label);
    }
    size_t size = (size_t)st.st_size;
    char *buf = malloc(size + 1);
    if (!buf) {
        close(fd);
        free(path);
        return sched_err(err, "ERROR: out of memory.");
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
    free(path);
    if (got != size) {
        free(buf);
        return sched_err(err, "ERROR: cannot read %s: %s.", label,
                         strerror(rerr ? rerr : EIO));
    }
    buf[size] = 0;
    if (memchr(buf, 0, size)) {
        free(buf);
        return sched_err(err, "ERROR: %s contains a NUL byte.", label);
    }
    *out = buf;
    *out_len = size;
    return 0;
}

static int sched_write_file(const char *dir, const char *name,
                            const char *tmp_prefix, const char *label,
                            const char *data, size_t len, char **err) {
    if (sched_mkdir_p(dir) != 0) {
        int e = errno;
        return sched_err(err, "ERROR: cannot create schedule directory: %s.",
                         strerror(e));
    }
    char *path = kl_asprintf("%s/%s", dir, name);
    char *tmpl = kl_asprintf("%s/.%s-XXXXXX", dir, tmp_prefix);
    if (!path || !tmpl) {
        free(path); free(tmpl);
        return sched_err(err, "ERROR: out of memory.");
    }
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        int e = errno;
        free(path); free(tmpl);
        return sched_err(err, "ERROR: cannot create temporary %s: %s.", label,
                         strerror(e));
    }
    int bad = 0, werr = 0;
    if (fchmod(fd, 0600) != 0) {
        bad = 1;
        werr = errno;
    }
    if (!bad && len && kl_write_all(fd, data, len) != 0) {
        bad = 1;
        werr = errno;
    }
    if (close(fd) != 0) {
        if (!bad) werr = errno;
        bad = 1;
    }
    if (bad || rename(tmpl, path) != 0) {
        if (!bad) werr = errno;
        unlink(tmpl);
        free(path); free(tmpl);
        return sched_err(err, "ERROR: cannot write %s: %s.", label,
                         strerror(werr ? werr : EIO));
    }
    free(path);
    free(tmpl);
    return 0;
}

static int sched_open_lock(const char *dir, const char *name, int nb,
                           const char *busy_msg, char **err) {
    if (sched_mkdir_p(dir) != 0) {
        int e = errno;
        return sched_err(err, "ERROR: cannot create schedule directory: %s.",
                         strerror(e));
    }
    char *path = kl_asprintf("%s/%s", dir, name);
    if (!path) return sched_err(err, "ERROR: out of memory.");
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) {
        int e = errno;
        free(path);
        return sched_err(err, "ERROR: cannot open schedule lock: %s.",
                         strerror(e));
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || fchmod(fd, 0600) != 0) {
        close(fd);
        free(path);
        return sched_err(err, "ERROR: schedule lock is not a regular file.");
    }
    int flags = LOCK_EX | (nb ? LOCK_NB : 0);
    for (;;) {
        if (flock(fd, flags) == 0) break;
        if (errno == EINTR) continue;
        int e = errno;
        close(fd);
        free(path);
        if (nb && (e == EWOULDBLOCK || e == EAGAIN))
            return sched_err(err, "ERROR: %s", busy_msg);
        return sched_err(err, "ERROR: cannot lock schedule store: %s.",
                         strerror(e));
    }
    free(path);
    return fd;
}

static int sched_lock_store(const char *dir, char **err) {
    return sched_open_lock(dir, "schedule.lock", 0, NULL, err);
}

int agent_schedule_daemon_lock(char **err) {
    if (err) *err = NULL;
    char *dir = sched_dir();
    if (!dir)
        return sched_err(err, "ERROR: cannot locate schedule directory "
                            "(set HOME, XDG_DATA_HOME or KEPLER_SCHEDULE_DIR).");
    int fd = sched_open_lock(dir, "daemon.lock", 1,
                             "another kepler schedule daemon is already "
                             "running.", err);
    free(dir);
    return fd;
}

// ---- strict JSONL parsing ---------------------------------------------------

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

static int line_is_object(const char *p, size_t len) {
    const char *end = NULL;
    if (kl_json_skip(p, p + len, &end, 0) != 0) return 0;
    while (end < p + len && (*end == ' ' || *end == '\t' ||
                             *end == '\n' || *end == '\r'))
        end++;
    if (end != p + len) return 0;
    KlJsonCur obj = { p, p + len };
    kl_json_ws(&obj);
    return obj.p < obj.e && *obj.p == '{';
}

static int get_string(KlJsonCur obj, const char *key, int required,
                      char **out) {
    *out = NULL;
    KlJsonCur v;
    if (!kl_json_member(obj, key, &v)) return required ? -1 : 0;
    char *s = kl_json_str(&v);
    if (!s) return -1;
    *out = s;
    return 0;
}

static int get_ll(KlJsonCur obj, const char *key, long long def,
                  long long *out) {
    KlJsonCur v;
    if (!kl_json_member(obj, key, &v)) {
        *out = def;
        return 0;
    }
    return json_nonneg_ll(v, out);
}

static int valid_title(const char *s) {
    return s && *s && strlen(s) <= SCHED_MAX_TITLE && !has_control(s);
}

static int valid_message(const char *s) {
    return s && has_nonspace(s) && strlen(s) <= SCHED_MAX_MESSAGE &&
           !has_bad_control_ws(s);
}

static int parse_job_line(const char *p, size_t len, SchedJob *j) {
    memset(j, 0, sizeof *j);
    if (!line_is_object(p, len)) return -1;
    KlJsonCur obj = { p, p + len };
    char *title = NULL, *message = NULL;
    long long id = 0, due = 0, every = 0, created = 0, updated = 0,
              last_fired = 0, fired = 0;
    int bad = get_string(obj, "title", 1, &title) != 0 ||
              get_string(obj, "message", 1, &message) != 0 ||
              get_ll(obj, "id", 0, &id) != 0 ||
              get_ll(obj, "due", 0, &due) != 0 ||
              get_ll(obj, "every", 0, &every) != 0 ||
              get_ll(obj, "created", 0, &created) != 0 ||
              get_ll(obj, "updated", 0, &updated) != 0 ||
              get_ll(obj, "last_fired", 0, &last_fired) != 0 ||
              get_ll(obj, "fired", 0, &fired) != 0;
    if (bad || id < 1 || id > SCHED_MAX_ID || due < 1 ||
        every > SCHED_MAX_EVERY || fired > SCHED_MAX_ID ||
        !valid_title(title) || !valid_message(message)) {
        free(title);
        free(message);
        return -1;
    }
    j->id = id;
    j->title = title;
    j->message = message;
    j->due = due;
    j->every = every;
    j->created = created;
    j->updated = updated;
    j->last_fired = last_fired;
    j->fired = fired;
    j->drop = 0;
    return 0;
}

static int parse_hist_line(const char *p, size_t len, HistEvent *h) {
    memset(h, 0, sizeof *h);
    if (!line_is_object(p, len)) return -1;
    KlJsonCur obj = { p, p + len };
    char *title = NULL, *message = NULL, *notify = NULL, *error = NULL;
    long long at = 0, id = 0, due = 0, next = 0, missed = 0;
    int bad = get_string(obj, "title", 1, &title) != 0 ||
              get_string(obj, "message", 1, &message) != 0 ||
              get_string(obj, "notify", 1, &notify) != 0 ||
              get_string(obj, "error", 0, &error) != 0 ||
              get_ll(obj, "at", 0, &at) != 0 ||
              get_ll(obj, "id", 0, &id) != 0 ||
              get_ll(obj, "due", 0, &due) != 0 ||
              get_ll(obj, "next", 0, &next) != 0 ||
              get_ll(obj, "missed", 0, &missed) != 0;
    if (!error) error = strdup("");
    int ok_notify = notify && (!strcmp(notify, "sent") ||
                               !strcmp(notify, "unavailable") ||
                               !strcmp(notify, "failed"));
    if (bad || !error || at < 1 || id < 1 || id > SCHED_MAX_ID || due < 1 ||
        !ok_notify || !valid_title(title) || !valid_message(message) ||
        strlen(error) > SCHED_MAX_ERROR || has_control(error)) {
        free(title); free(message); free(notify); free(error);
        return -1;
    }
    h->at = at;
    h->id = id;
    h->title = title;
    h->message = message;
    h->due = due;
    h->next = next;
    h->missed = missed;
    snprintf(h->notify, sizeof h->notify, "%s", notify);
    h->error = error;
    free(notify);
    return 0;
}

// ---- list ownership ---------------------------------------------------------

static void job_free(SchedJob *j) {
    free(j->title);
    free(j->message);
    memset(j, 0, sizeof *j);
}

static void jobs_free(JobList *l) {
    for (int i = 0; i < l->n; i++) job_free(&l->v[i]);
    free(l->v);
    memset(l, 0, sizeof *l);
}

static void hist_free_one(HistEvent *h) {
    free(h->title);
    free(h->message);
    free(h->error);
    memset(h, 0, sizeof *h);
}

static void hist_free(HistList *l) {
    for (int i = 0; i < l->n; i++) hist_free_one(&l->v[i]);
    free(l->v);
    memset(l, 0, sizeof *l);
}

static int jobs_push(JobList *l, SchedJob *j) {
    if (l->n == l->cap) {
        int nc = l->cap ? l->cap * 2 : 16;
        SchedJob *nv = realloc(l->v, sizeof *nv * (size_t)nc);
        if (!nv) return -1;
        l->v = nv;
        l->cap = nc;
    }
    l->v[l->n++] = *j;
    memset(j, 0, sizeof *j);
    return 0;
}

static int hist_push_capped(HistList *l, HistEvent *h) {
    if (l->n >= SCHED_MAX_HISTORY) {
        int drop = l->n - (SCHED_MAX_HISTORY - 1);
        for (int i = 0; i < drop; i++) hist_free_one(&l->v[i]);
        if (l->n > drop)
            memmove(l->v, l->v + drop,
                    sizeof l->v[0] * (size_t)(l->n - drop));
        memset(l->v + (l->n - drop), 0, sizeof l->v[0] * (size_t)drop);
        l->n -= drop;
    }
    if (l->n == l->cap) {
        int nc = l->cap ? l->cap * 2 : 16;
        HistEvent *nv = realloc(l->v, sizeof *nv * (size_t)nc);
        if (!nv) return -1;
        l->v = nv;
        l->cap = nc;
    }
    l->v[l->n++] = *h;
    memset(h, 0, sizeof *h);
    return 0;
}

// ---- loading and saving -----------------------------------------------------

static int load_jobs(const char *dir, JobList *l, char **err) {
    memset(l, 0, sizeof *l);
    char *buf = NULL;
    size_t size = 0;
    if (sched_read_file(dir, "schedule.jsonl", SCHED_MAX_STORE,
                        "schedule store", &buf, &size, err) != 0)
        return -1;
    if (!buf) return 0;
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
        SchedJob j;
        if (parse_job_line(buf + start, len, &j) != 0) {
            free(buf);
            jobs_free(l);
            return sched_err(err, "ERROR: schedule store is malformed on "
                                 "line %d.", lineno);
        }
        if (j.id > 0) {
            for (int i = 0; i < l->n; i++) {
                if (l->v[i].id == j.id) {
                    long long dup = j.id;
                    job_free(&j);
                    free(buf);
                    jobs_free(l);
                    return sched_err(err, "ERROR: schedule store has "
                                         "duplicate reminder #%lld.", dup);
                }
            }
        }
        if (l->n >= SCHED_MAX_JOBS) {
            job_free(&j);
            free(buf);
            jobs_free(l);
            return sched_err(err, "ERROR: schedule store has too many "
                                 "reminders (limit %d).", SCHED_MAX_JOBS);
        }
        if (jobs_push(l, &j) != 0) {
            job_free(&j);
            free(buf);
            jobs_free(l);
            return sched_err(err, "ERROR: out of memory.");
        }
    }
    free(buf);
    return 0;
}

static int load_history(const char *dir, HistList *l, char **err) {
    memset(l, 0, sizeof *l);
    char *buf = NULL;
    size_t size = 0;
    if (sched_read_file(dir, "history.jsonl", SCHED_MAX_HIST_FILE,
                        "reminder history", &buf, &size, err) != 0)
        return -1;
    if (!buf) return 0;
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
        HistEvent h;
        if (parse_hist_line(buf + start, len, &h) != 0) {
            free(buf);
            hist_free(l);
            return sched_err(err, "ERROR: reminder history is malformed on "
                                 "line %d.", lineno);
        }
        if (l->n >= SCHED_MAX_HISTORY) {
            hist_free_one(&h);
            free(buf);
            hist_free(l);
            return sched_err(err, "ERROR: reminder history has too many "
                                 "entries (limit %d).", SCHED_MAX_HISTORY);
        }
        if (hist_push_capped(l, &h) != 0) {
            hist_free_one(&h);
            free(buf);
            hist_free(l);
            return sched_err(err, "ERROR: out of memory.");
        }
    }
    free(buf);
    return 0;
}

static int job_json(KlBuf *b, const SchedJob *j) {
    if (kl_buf_s(b, "{\"id\":") || kl_buf_addf(b, "%lld", j->id) ||
        kl_buf_s(b, ",\"title\":") || kl_json_quote(b, j->title) ||
        kl_buf_s(b, ",\"message\":") || kl_json_quote(b, j->message) ||
        kl_buf_addf(b, ",\"due\":%lld,\"every\":%lld,\"created\":%lld,"
                       "\"updated\":%lld,\"last_fired\":%lld,\"fired\":%lld}",
                    j->due, j->every, j->created, j->updated,
                    j->last_fired, j->fired))
        return -1;
    return 0;
}

static int hist_json(KlBuf *b, const HistEvent *h) {
    if (kl_buf_s(b, "{\"at\":") || kl_buf_addf(b, "%lld", h->at) ||
        kl_buf_s(b, ",\"id\":") || kl_buf_addf(b, "%lld", h->id) ||
        kl_buf_s(b, ",\"title\":") || kl_json_quote(b, h->title) ||
        kl_buf_s(b, ",\"message\":") || kl_json_quote(b, h->message) ||
        kl_buf_addf(b, ",\"due\":%lld,\"next\":%lld,\"missed\":%lld,"
                       "\"notify\":", h->due, h->next, h->missed) ||
        kl_json_quote(b, h->notify) ||
        kl_buf_s(b, ",\"error\":") || kl_json_quote(b, h->error ? h->error : "") ||
        kl_buf_c(b, '}'))
        return -1;
    return 0;
}

static int write_jobs(const JobList *l, const char *dir, char **err) {
    KlBuf b = {0};
    for (int i = 0; i < l->n; i++) {
        if (job_json(&b, &l->v[i]) != 0 || kl_buf_c(&b, '\n') != 0)
            goto oom;
    }
    if (b.n > SCHED_MAX_STORE) {
        kl_buf_free(&b);
        return sched_err(err, "ERROR: schedule store is full (limit %zu MiB).",
                         SCHED_MAX_STORE / (1024u * 1024u));
    }
    int rc = sched_write_file(dir, "schedule.jsonl", "schedule",
                              "schedule store", b.p ? b.p : "", b.n, err);
    kl_buf_free(&b);
    return rc;
oom:
    kl_buf_free(&b);
    return sched_err(err, "ERROR: out of memory.");
}

static int write_history(const HistList *l, const char *dir, char **err) {
    KlBuf b = {0};
    for (int i = 0; i < l->n; i++) {
        if (hist_json(&b, &l->v[i]) != 0 || kl_buf_c(&b, '\n') != 0)
            goto oom;
    }
    if (b.n > SCHED_MAX_HIST_FILE) {
        kl_buf_free(&b);
        return sched_err(err, "ERROR: reminder history is full (limit %zu MiB).",
                         SCHED_MAX_HIST_FILE / (1024u * 1024u));
    }
    int rc = sched_write_file(dir, "history.jsonl", "history",
                              "reminder history", b.p ? b.p : "", b.n, err);
    kl_buf_free(&b);
    return rc;
oom:
    kl_buf_free(&b);
    return sched_err(err, "ERROR: out of memory.");
}

// ---- desktop notification ---------------------------------------------------

static int have_exe(const char *name) {
    const char *path = getenv("PATH");
    if (!path || !name || !*name) return 0;
    char buf[PATH_MAX];
    const char *p = path;
    for (;;) {
        const char *c = strchr(p, ':');
        size_t n = c ? (size_t)(c - p) : strlen(p);
        if (n && n + strlen(name) + 2 < sizeof buf) {
            memcpy(buf, p, n);
            buf[n] = '/';
            snprintf(buf + n + 1, sizeof buf - n - 1, "%s", name);
            if (access(buf, X_OK) == 0) return 1;
        }
        if (!c) break;
        p = c + 1;
    }
    return 0;
}

// 0 sent, 1 notify-send unavailable, 2 notify-send failed. Title and message
// are passed as argv after `--`, never through a shell.
static int sched_notify(const char *title, const char *message, char *err,
                        size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (!have_exe("notify-send")) {
        if (err) snprintf(err, errcap, "notify-send is not installed or not on PATH");
        return 1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        if (err) snprintf(err, errcap, "fork failed: %s", strerror(errno));
        return 2;
    }
    if (pid == 0) {
        setpgid(0, 0);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            close(dn);
        }
        char *av[] = { "notify-send", "--app-name=Kepler", "--",
                       (char *)title, (char *)message, NULL };
        execvp(av[0], av);
        _exit(127);
    }
    setpgid(pid, pid);
    long deadline = kl_mono_ms() + 2000;
    int status = 0, done = 0, timed_out = 0;
    for (;;) {
        pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid) { done = 1; break; }
        if (w < 0 && errno != EINTR) break;
        if (kl_mono_ms() >= deadline) { timed_out = 1; break; }
        poll(NULL, 0, 10);
    }
    if (!done) {
        kill(-pid, SIGKILL);
        kill(pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        if (timed_out) {
            if (err) snprintf(err, errcap, "notify-send timed out");
            return 2;
        }
        if (err) snprintf(err, errcap, "waitpid failed: %s", strerror(errno));
        return 2;
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return 0;
    if (WIFEXITED(status) && WEXITSTATUS(status) == 127) {
        if (err) snprintf(err, errcap, "notify-send could not be executed");
        return 1;
    }
    if (WIFEXITED(status)) {
        if (err) snprintf(err, errcap, "notify-send exited with status %d",
                          WEXITSTATUS(status));
    } else if (WIFSIGNALED(status)) {
        if (err) snprintf(err, errcap, "notify-send was killed by signal %d",
                          WTERMSIG(status));
    } else {
        if (err) snprintf(err, errcap, "notify-send failed");
    }
    return 2;
}

// ---- output formatting ------------------------------------------------------

static int buf_indented(KlBuf *b, const char *text, const char *indent) {
    const char *p = text ? text : "";
    for (;;) {
        const char *nl = strchr(p, '\n');
        size_t n = nl ? (size_t)(nl - p) : strlen(p);
        if (n && p[n - 1] == '\r') n--;
        if (kl_buf_s(b, indent) != 0 || kl_buf_add(b, p, n) != 0 ||
            kl_buf_c(b, '\n') != 0)
            return -1;
        if (!nl) break;
        p = nl + 1;
        if (!*p) break;
    }
    return 0;
}

static int append_history_human(KlBuf *b, const HistEvent *h) {
    char atb[40], nextb[40];
    fmt_time(h->at, atb, sizeof atb);
    if (kl_buf_addf(b, "[%s] #%lld %s (", atb, h->id, h->title) != 0)
        return -1;
    if (!strcmp(h->notify, "sent")) {
        if (kl_buf_s(b, "notified") != 0) return -1;
    } else if (!strcmp(h->notify, "unavailable")) {
        if (kl_buf_s(b, "notify unavailable") != 0) return -1;
    } else {
        if (kl_buf_s(b, "notify failed") != 0) return -1;
    }
    if (h->error && *h->error &&
        kl_buf_addf(b, ": %s", h->error) != 0)
        return -1;
    if (h->missed > 0 &&
        kl_buf_addf(b, "; %lld missed collapsed", h->missed) != 0)
        return -1;
    if (h->next > 0) {
        fmt_time(h->next, nextb, sizeof nextb);
        if (kl_buf_addf(b, "; next %s", nextb) != 0) return -1;
    }
    if (kl_buf_s(b, ")\n") != 0) return -1;
    return buf_indented(b, h->message, "  ");
}

static int append_history_json(KlBuf *b, const HistList *h, int start) {
    if (kl_buf_c(b, '[') != 0) return -1;
    for (int i = start; i < h->n; i++) {
        if (i > start && kl_buf_c(b, ',') != 0) return -1;
        if (hist_json(b, &h->v[i]) != 0) return -1;
    }
    return kl_buf_c(b, ']');
}

static int job_cmp(const void *a, const void *b) {
    const SchedJob *x = *(SchedJob *const *)a;
    const SchedJob *y = *(SchedJob *const *)b;
    if (x->due != y->due) return x->due < y->due ? -1 : 1;
    if (x->id != y->id) return x->id < y->id ? -1 : 1;
    return 0;
}

static long long jobs_next_due(const JobList *l) {
    long long next = 0;
    for (int i = 0; i < l->n; i++) {
        if (l->v[i].drop) continue;
        if (next == 0 || l->v[i].due < next) next = l->v[i].due;
    }
    return next;
}

// ---- public operations ------------------------------------------------------

int agent_schedule_add(const char *title_in, const char *message_in,
                       long long due, long long every, long long now,
                       long long *id_out, int json, char **out, char **err) {
    if (id_out) *id_out = 0;
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return sched_err(err, "ERROR: invalid current time.");
    char *title = sched_trimmed_dup(title_in ? title_in : "");
    if (!title) return sched_err(err, "ERROR: out of memory.");
    if (!*title) {
        free(title);
        title = strdup("Reminder");
        if (!title) return sched_err(err, "ERROR: out of memory.");
    }
    if (!valid_title(title)) {
        free(title);
        return sched_err(err, "ERROR: reminder title is empty, too long "
                             "(limit %d bytes) or contains control characters.",
                         SCHED_MAX_TITLE);
    }
    char *message = sched_trimmed_dup(message_in ? message_in : "");
    if (!message) {
        free(title);
        return sched_err(err, "ERROR: out of memory.");
    }
    if (!*message || !has_nonspace(message)) {
        free(title); free(message);
        return sched_err(err, "ERROR: schedule_add needs a non-empty "
                             "\"message\".");
    }
    if (!valid_message(message)) {
        free(title); free(message);
        return sched_err(err, "ERROR: reminder message is too long "
                             "(limit %d bytes) or contains unsupported "
                             "control characters.", SCHED_MAX_MESSAGE);
    }
    if (every < 0 || every > SCHED_MAX_EVERY) {
        free(title); free(message);
        return sched_err(err, "ERROR: reminder repeat interval is out of "
                             "range (0..%lld seconds).", SCHED_MAX_EVERY);
    }
    if (due <= 0) {
        free(title); free(message);
        return sched_err(err, "ERROR: reminder time must be a positive "
                             "Unix timestamp.");
    }
    if (due > now && due - now > SCHED_MAX_EVERY) {
        free(title); free(message);
        return sched_err(err, "ERROR: reminder time is too far in the future "
                             "(limit 10 years).");
    }
    char *dir = sched_dir();
    if (!dir) {
        free(title); free(message);
        return sched_err(err, "ERROR: cannot locate schedule directory "
                             "(set HOME, XDG_DATA_HOME or KEPLER_SCHEDULE_DIR).");
    }
    int lock = sched_lock_store(dir, err);
    if (lock < 0) {
        free(dir); free(title); free(message);
        return -1;
    }
    JobList list;
    int rc = -1;
    if (load_jobs(dir, &list, err) != 0) goto done;
    if (list.n >= SCHED_MAX_JOBS) {
        sched_err(err, "ERROR: schedule is full (limit %d reminders); cancel "
                       "one first.", SCHED_MAX_JOBS);
        jobs_free(&list);
        goto done;
    }
    long long maxid = 0;
    for (int i = 0; i < list.n; i++)
        if (list.v[i].id > maxid) maxid = list.v[i].id;
    if (maxid >= SCHED_MAX_ID) {
        sched_err(err, "ERROR: schedule id space is exhausted.");
        jobs_free(&list);
        goto done;
    }
    long long id = maxid + 1;
    SchedJob j;
    memset(&j, 0, sizeof j);
    j.id = id;
    j.title = title;
    j.message = message;
    j.due = due;
    j.every = every;
    j.created = now;
    j.updated = now;
    if (jobs_push(&list, &j) != 0) {
        jobs_free(&list);
        sched_err(err, "ERROR: out of memory.");
        goto done;
    }
    title = NULL;
    message = NULL;
    if (write_jobs(&list, dir, err) != 0) {
        jobs_free(&list);
        goto done;
    }
    if (out) {
        const SchedJob *nj = &list.v[list.n - 1];
        if (json) {
            KlBuf b = {0};
            if (kl_buf_s(&b, "{\"format\":\"kepler-schedule\",\"version\":1,"
                             "\"action\":\"add\",\"job\":") != 0 ||
                job_json(&b, nj) != 0 || kl_buf_s(&b, "}\n") != 0) {
                kl_buf_free(&b);
                jobs_free(&list);
                sched_err(err, "ERROR: out of memory.");
                goto done;
            }
            *out = b.p;
        } else {
            char tb[40], db[48], eb[48];
            fmt_time(due, tb, sizeof tb);
            if (due > now) fmt_delta(due - now, db, sizeof db);
            else snprintf(db, sizeof db, "due now");
            if (every > 0) fmt_delta(every, eb, sizeof eb);
            *out = every > 0
                ? kl_asprintf("scheduled reminder #%lld \"%s\" for %s "
                              "(%s; repeats every %s)\n",
                              id, nj->title, tb, db, eb)
                : kl_asprintf("scheduled reminder #%lld \"%s\" for %s (%s)\n",
                              id, nj->title, tb, db);
            if (!*out) {
                jobs_free(&list);
                sched_err(err, "ERROR: out of memory.");
                goto done;
            }
        }
    }
    jobs_free(&list);
    if (id_out) *id_out = id;
    rc = 0;
done:
    close(lock);
    free(dir);
    free(title);
    free(message);
    return rc;
}

int agent_schedule_cancel(long long id, int json, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (id < 1 || id > SCHED_MAX_ID)
        return sched_err(err, "ERROR: reminder id must be a positive integer.");
    char *dir = sched_dir();
    if (!dir)
        return sched_err(err, "ERROR: cannot locate schedule directory "
                             "(set HOME, XDG_DATA_HOME or KEPLER_SCHEDULE_DIR).");
    int lock = sched_lock_store(dir, err);
    if (lock < 0) {
        free(dir);
        return -1;
    }
    JobList list;
    int rc = -1;
    if (load_jobs(dir, &list, err) != 0) goto done;
    int idx = -1;
    for (int i = 0; i < list.n; i++)
        if (list.v[i].id == id) { idx = i; break; }
    if (idx < 0) {
        sched_err(err, "ERROR: no reminder #%lld.", id);
        jobs_free(&list);
        goto done;
    }
    char *title = strdup(list.v[idx].title);
    job_free(&list.v[idx]);
    if (idx + 1 < list.n)
        memmove(&list.v[idx], &list.v[idx + 1],
                sizeof list.v[0] * (size_t)(list.n - idx - 1));
    list.n--;
    if (!title) {
        jobs_free(&list);
        sched_err(err, "ERROR: out of memory.");
        goto done;
    }
    if (write_jobs(&list, dir, err) != 0) {
        free(title);
        jobs_free(&list);
        goto done;
    }
    jobs_free(&list);
    if (out) {
        if (json) {
            KlBuf b = {0};
            if (kl_buf_addf(&b, "{\"format\":\"kepler-schedule\",\"version\":1,"
                                "\"action\":\"cancel\",\"id\":%lld,"
                                "\"title\":", id) != 0 ||
                kl_json_quote(&b, title) != 0 || kl_buf_s(&b, "}\n") != 0) {
                kl_buf_free(&b);
                free(title);
                sched_err(err, "ERROR: out of memory.");
                goto done;
            }
            *out = b.p;
        } else {
            *out = kl_asprintf("cancelled reminder #%lld \"%s\"\n", id, title);
            if (!*out) {
                free(title);
                sched_err(err, "ERROR: out of memory.");
                goto done;
            }
        }
    }
    free(title);
    rc = 0;
done:
    close(lock);
    free(dir);
    return rc;
}

int agent_schedule_list(long long now, int limit, int history, int json,
                        char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (limit < 0)
        return sched_err(err, "ERROR: list limit must be non-negative.");
    char *dir = sched_dir();
    if (!dir)
        return sched_err(err, "ERROR: cannot locate schedule directory "
                             "(set HOME, XDG_DATA_HOME or KEPLER_SCHEDULE_DIR).");
    JobList list;
    HistList hist;
    memset(&hist, 0, sizeof hist);
    int rc = -1;
    if (load_jobs(dir, &list, err) != 0) {
        free(dir);
        return -1;
    }
    if (history && load_history(dir, &hist, err) != 0) {
        jobs_free(&list);
        free(dir);
        return -1;
    }
    free(dir);
    SchedJob **sorted = NULL;
    KlBuf b = {0};
    if (list.n > 0) {
        sorted = malloc(sizeof *sorted * (size_t)list.n);
        if (!sorted) goto oom;
        for (int i = 0; i < list.n; i++) sorted[i] = &list.v[i];
        qsort(sorted, (size_t)list.n, sizeof *sorted, job_cmp);
    }
    int total = list.n;
    int shown = limit > 0 && limit < total ? limit : total;
    if (json) {
        if (kl_buf_addf(&b, "{\"format\":\"kepler-schedule\",\"version\":1,"
                            "\"now\":%lld,\"jobs\":[", now) != 0)
            goto oom;
        for (int i = 0; i < shown; i++) {
            if (i && kl_buf_c(&b, ',') != 0) goto oom;
            if (job_json(&b, sorted[i]) != 0) goto oom;
        }
        if (kl_buf_c(&b, ']') != 0) goto oom;
        if (history) {
            if (kl_buf_s(&b, ",\"history\":") != 0 ||
                append_history_json(&b, &hist, 0) != 0)
                goto oom;
        }
        if (kl_buf_s(&b, "}\n") != 0) goto oom;
    } else {
        if (total == 0) {
            if (kl_buf_s(&b, "(no scheduled reminders)\n") != 0) goto oom;
        }
        for (int i = 0; i < shown; i++) {
            SchedJob *j = sorted[i];
            char tb[40], db[48], eb[48];
            fmt_time(j->due, tb, sizeof tb);
            if (j->due > now) fmt_delta(j->due - now, db, sizeof db);
            else snprintf(db, sizeof db, "due now");
            if (j->every > 0) fmt_delta(j->every, eb, sizeof eb);
            if (kl_buf_addf(&b, "#%lld %s (%s%s%s) [%s]\n", j->id, tb, db,
                            j->every > 0 ? ", every " : "",
                            j->every > 0 ? eb : "", j->title) != 0 ||
                buf_indented(&b, j->message, "  ") != 0)
                goto oom;
        }
        if (limit > 0 && total > shown) {
            if (kl_buf_addf(&b, "(%d of %d reminders shown; raise limit)\n",
                            shown, total) != 0)
                goto oom;
        }
        if (history) {
            if (kl_buf_s(&b, "\nreminder history:\n") != 0) goto oom;
            if (hist.n == 0) {
                if (kl_buf_s(&b, "  (no reminder history)\n") != 0) goto oom;
            } else {
                for (int i = 0; i < hist.n; i++)
                    if (append_history_human(&b, &hist.v[i]) != 0) goto oom;
            }
        }
    }
    *out = b.p ? b.p : strdup("");
    b.p = NULL;
    if (!*out) goto oom;
    rc = 0;
    goto done;
oom:
    kl_buf_free(&b);
    sched_err(err, "ERROR: out of memory.");
done:
    free(sorted);
    jobs_free(&list);
    hist_free(&hist);
    return rc;
}

int agent_schedule_log(int limit, int json, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (limit < 0)
        return sched_err(err, "ERROR: log limit must be non-negative.");
    char *dir = sched_dir();
    if (!dir)
        return sched_err(err, "ERROR: cannot locate schedule directory "
                             "(set HOME, XDG_DATA_HOME or KEPLER_SCHEDULE_DIR).");
    HistList hist;
    int rc = -1;
    if (load_history(dir, &hist, err) != 0) {
        free(dir);
        return -1;
    }
    free(dir);
    int start = 0;
    if (limit > 0 && hist.n > limit) start = hist.n - limit;
    KlBuf b = {0};
    if (json) {
        if (kl_buf_s(&b, "{\"format\":\"kepler-schedule-log\",\"version\":1,"
                         "\"history\":") != 0 ||
            append_history_json(&b, &hist, start) != 0 ||
            kl_buf_s(&b, "}\n") != 0)
            goto oom;
    } else if (hist.n == 0) {
        if (kl_buf_s(&b, "(no reminder history)\n") != 0) goto oom;
    } else {
        for (int i = start; i < hist.n; i++)
            if (append_history_human(&b, &hist.v[i]) != 0) goto oom;
    }
    *out = b.p ? b.p : strdup("");
    b.p = NULL;
    if (!*out) goto oom;
    rc = 0;
    goto done;
oom:
    kl_buf_free(&b);
    sched_err(err, "ERROR: out of memory.");
done:
    hist_free(&hist);
    return rc;
}

int agent_schedule_run(long long now, AgentScheduleRunStats *stats, int json,
                       char **out, char **err) {
    if (stats) memset(stats, 0, sizeof *stats);
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return sched_err(err, "ERROR: invalid current time.");
    char *dir = sched_dir();
    if (!dir)
        return sched_err(err, "ERROR: cannot locate schedule directory "
                             "(set HOME, XDG_DATA_HOME or KEPLER_SCHEDULE_DIR).");
    int lock = sched_lock_store(dir, err);
    if (lock < 0) {
        free(dir);
        return -1;
    }
    JobList list;
    HistList hist;
    memset(&hist, 0, sizeof hist);
    SchedJob **due = NULL;
    KlBuf outb = {0};
    int rc = -1;
    if (load_jobs(dir, &list, err) != 0) goto done;
    if (load_history(dir, &hist, err) != 0) {
        jobs_free(&list);
        goto done;
    }
    int ndue = 0;
    for (int i = 0; i < list.n; i++)
        if (list.v[i].due <= now) ndue++;
    AgentScheduleRunStats st;
    memset(&st, 0, sizeof st);
    if (ndue > 0) {
        due = malloc(sizeof *due * (size_t)ndue);
        if (!due) {
            sched_err(err, "ERROR: out of memory.");
            jobs_free(&list);
            hist_free(&hist);
            goto done;
        }
        int n = 0;
        for (int i = 0; i < list.n; i++)
            if (list.v[i].due <= now) due[n++] = &list.v[i];
        qsort(due, (size_t)ndue, sizeof *due, job_cmp);
        for (int k = 0; k < ndue; k++) {
            SchedJob *j = due[k];
            long long missed = 0, next = 0;
            if (j->every > 0) {
                long long elapsed = now - j->due;
                if (elapsed < 0) elapsed = 0;
                long long occ = elapsed / j->every + 1;
                missed = occ - 1;
                if (occ > (LLONG_MAX - j->due) / j->every)
                    next = now > LLONG_MAX - j->every
                               ? LLONG_MAX : now + j->every;
                else
                    next = j->due + occ * j->every;
                if (next <= now)
                    next = now > LLONG_MAX - j->every
                               ? LLONG_MAX : now + j->every;
            }
            char nerr[SCHED_MAX_ERROR];
            int nr = sched_notify(j->title, j->message, nerr, sizeof nerr);
            if (nr == 0) nerr[0] = 0;
            HistEvent he;
            memset(&he, 0, sizeof he);
            he.at = now;
            he.id = j->id;
            he.title = strdup(j->title);
            he.message = strdup(j->message);
            he.due = j->due;
            he.next = next;
            he.missed = missed;
            snprintf(he.notify, sizeof he.notify, "%s",
                     nr == 0 ? "sent" : nr == 1 ? "unavailable" : "failed");
            he.error = strdup(nerr);
            if (!he.title || !he.message || !he.error) {
                hist_free_one(&he);
                sched_err(err, "ERROR: out of memory.");
                goto run_fail;
            }
            if (hist_push_capped(&hist, &he) != 0) {
                hist_free_one(&he);
                sched_err(err, "ERROR: out of memory.");
                goto run_fail;
            }
            char tb[40], nb[40], mb[48];
            fmt_time(j->due, tb, sizeof tb);
            char *flat = flatten_dup(j->message);
            if (!flat) {
                sched_err(err, "ERROR: out of memory.");
                goto run_fail;
            }
            int bad = kl_buf_addf(&outb, "reminder #%lld \"%s\": %s (",
                                  j->id, j->title, flat) != 0;
            free(flat);
            if (bad) {
                sched_err(err, "ERROR: out of memory.");
                goto run_fail;
            }
            if (nr == 0) {
                bad |= kl_buf_s(&outb, "notified") != 0;
            } else if (nr == 1) {
                bad |= kl_buf_addf(&outb, "notify unavailable: %s", nerr) != 0;
            } else {
                bad |= kl_buf_addf(&outb, "notify failed: %s", nerr) != 0;
            }
            if (missed > 0) {
                fmt_delta(missed, mb, sizeof mb);
                bad |= kl_buf_addf(&outb, "; %lld missed collapsed", missed) != 0;
            }
            if (next > 0) {
                fmt_time(next, nb, sizeof nb);
                bad |= kl_buf_addf(&outb, "; next %s", nb) != 0;
            }
            bad |= kl_buf_addf(&outb, ")\n") != 0;
            if (bad) {
                sched_err(err, "ERROR: out of memory.");
                goto run_fail;
            }
            (void)tb;
            st.fired++;
            st.missed += missed;
            if (nr == 0) st.notified++;
            else st.notify_failed++;
            if (j->every > 0) {
                j->due = next;
                j->last_fired = now;
                if (j->fired < SCHED_MAX_ID) j->fired++;
                j->updated = now;
            } else {
                j->drop = 1;
            }
        }
    }
    st.next_due = jobs_next_due(&list);
    if (st.fired > 0) {
        if (write_history(&hist, dir, err) != 0) goto run_fail;
        int keep = 0;
        for (int i = 0; i < list.n; i++) {
            if (list.v[i].drop) {
                job_free(&list.v[i]);
                continue;
            }
            if (keep != i) list.v[keep] = list.v[i];
            keep++;
        }
        list.n = keep;
        if (write_jobs(&list, dir, err) != 0) goto run_fail;
    }
    if (json) {
        KlBuf jb = {0};
        if (kl_buf_addf(&jb, "{\"format\":\"kepler-schedule-run\",\"version\":1,"
                             "\"fired\":%d,\"notified\":%d,"
                             "\"notify_failed\":%d,\"missed\":%lld,"
                             "\"next_due\":%lld}\n",
                        st.fired, st.notified, st.notify_failed, st.missed,
                        st.next_due) != 0) {
            kl_buf_free(&jb);
            sched_err(err, "ERROR: out of memory.");
            goto run_fail;
        }
        *out = jb.p;
    } else {
        *out = outb.p ? outb.p : strdup("");
        outb.p = NULL;
        if (!*out) {
            sched_err(err, "ERROR: out of memory.");
            goto run_fail;
        }
    }
    if (stats) *stats = st;
    rc = 0;
    goto done;
run_fail:
    kl_buf_free(&outb);
done:
    free(due);
    kl_buf_free(&outb);
    jobs_free(&list);
    hist_free(&hist);
    close(lock);
    free(dir);
    return rc;
}

int agent_schedule_next(long long *due_out, char **err) {
    if (due_out) *due_out = 0;
    if (err) *err = NULL;
    char *dir = sched_dir();
    if (!dir)
        return sched_err(err, "ERROR: cannot locate schedule directory "
                             "(set HOME, XDG_DATA_HOME or KEPLER_SCHEDULE_DIR).");
    JobList list;
    if (load_jobs(dir, &list, err) != 0) {
        free(dir);
        return -1;
    }
    free(dir);
    long long next = jobs_next_due(&list);
    jobs_free(&list);
    if (due_out) *due_out = next;
    return 0;
}

int agent_schedule_path(char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    char *dir = sched_dir();
    if (!dir)
        return sched_err(err, "ERROR: cannot locate schedule directory "
                             "(set HOME, XDG_DATA_HOME or KEPLER_SCHEDULE_DIR).");
    char *path = kl_asprintf("%s/schedule.jsonl", dir);
    free(dir);
    if (!path) return sched_err(err, "ERROR: out of memory.");
    if (out) *out = path;
    else free(path);
    return 0;
}
