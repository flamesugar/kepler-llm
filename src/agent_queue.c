// agent_queue.c — persistent local task queue (argv commands, no shell).
//
// Tasks live in a private JSON-lines file under $KEPLER_QUEUE_DIR,
// $XDG_DATA_HOME/kepler/queue or ~/.local/share/kepler/queue (0700 directory,
// 0600 files, atomic temp+rename writes). Each task stores an argv vector, its
// next due time, attempt/max-attempt counters, a per-attempt timeout and the
// terminal status. A worker (kepler queue run or the daemon) holds
// worker.lock exclusively, persists "running" before exec, runs the command
// in its own process group with stdin from /dev/null, captures a bounded
// output tail and retries failures with exponential backoff until attempts
// reach max_attempts. A stale "running" task left by a crashed worker is
// recovered on the next run.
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
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define Q_MAX_TASKS      AGENT_QUEUE_MAX_TASKS
#define Q_MAX_ARGS       AGENT_QUEUE_MAX_ARGS
#define Q_MAX_ARG        AGENT_QUEUE_MAX_ARG
#define Q_MAX_CMD        AGENT_QUEUE_MAX_CMD
#define Q_MAX_ATTEMPTS   AGENT_QUEUE_MAX_ATTEMPTS
#define Q_MAX_TIMEOUT    AGENT_QUEUE_MAX_TIMEOUT
#define Q_MAX_OUTPUT     AGENT_QUEUE_MAX_OUTPUT
#define Q_MAX_ERROR      256
#define Q_MAX_STORE      (4u * 1024u * 1024u)
#define Q_MAX_ID         1000000000LL
#define Q_MAX_DUE        AGENT_QUEUE_MAX_DUE
#define Q_MARKER         "[...truncated...]\n"
#define Q_MARKER_LEN     (sizeof(Q_MARKER) - 1)
#define Q_TAIL_CAP       (Q_MAX_OUTPUT - Q_MARKER_LEN)
#define Q_RETRY_BASE     5LL
#define Q_RETRY_CAP      3600LL

typedef struct {
    long long id;
    char **argv;
    int argc;
    long long due;
    int attempts;
    int max_attempts;
    long long timeout;
    char *status;       // pending | running | done | failed
    int exit_code;
    char *output;       // bounded sanitized tail of combined stdout/stderr
    char *error;        // empty on success
    long long created;
    long long updated;
    long long last_run;
} QueueTask;

typedef struct {
    QueueTask *v;
    int n, cap;
} TaskList;

// ---- small helpers ---------------------------------------------------------

static int q_err(char **err, const char *fmt, ...) {
    if (!err) return -1;
    va_list ap;
    va_start(ap, fmt);
    *err = kl_vasprintf(fmt, ap);
    va_end(ap);
    return -1;
}

static int has_control(const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        if (*p < 0x20 || *p == 0x7f) return 1;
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
        if (parts[i].v == 0 &&
            (shown > 0 || i + 1 < sizeof parts / sizeof parts[0]))
            continue;
        int n = snprintf(out + off, off < cap ? cap - off : 0, "%s%lld%s",
                         shown ? " " : "", parts[i].v, parts[i].u);
        if (n < 0 || (size_t)n >= (off < cap ? cap - off : 0)) break;
        off += (size_t)n;
        shown++;
    }
    if (shown == 0) snprintf(out, cap, "0s");
}

// Shell-like rendering for human output (informational only; execution always
// uses argv directly). Safe word characters stay bare, everything else is
// single-quoted with '\'' for embedded quotes.
static char *argv_join(char *const *argv, int argc) {
    KlBuf b = {0};
    for (int i = 0; i < argc; i++) {
        const char *s = argv[i] ? argv[i] : "";
        int bare = *s != 0;
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            unsigned char c = *p;
            if (!(isalnum(c) || strchr("_@%+=:,./-", (int)c))) {
                bare = 0;
                break;
            }
        }
        if (i && kl_buf_c(&b, ' ') != 0) { kl_buf_free(&b); return NULL; }
        if (bare) {
            if (kl_buf_s(&b, s) != 0) { kl_buf_free(&b); return NULL; }
            continue;
        }
        if (kl_buf_c(&b, '\'') != 0) { kl_buf_free(&b); return NULL; }
        for (const char *p = s; *p; p++) {
            if (*p == '\'') {
                if (kl_buf_s(&b, "'\\''") != 0) {
                    kl_buf_free(&b);
                    return NULL;
                }
            } else if (kl_buf_c(&b, *p) != 0) {
                kl_buf_free(&b);
                return NULL;
            }
        }
        if (kl_buf_c(&b, '\'') != 0) { kl_buf_free(&b); return NULL; }
    }
    if (!b.p) return strdup("");
    return b.p;
}

static const char *status_of(const QueueTask *t) {
    return t->status ? t->status : "pending";
}

static int status_is(const char *s, const char *want) {
    return s && !strcmp(s, want);
}

static int status_valid(const char *s) {
    return status_is(s, "pending") || status_is(s, "running") ||
           status_is(s, "done") || status_is(s, "failed");
}

static int valid_arg(const char *s, int first) {
    size_t n = s ? strlen(s) : 0;
    if (first && n == 0) return 0;
    if (n > Q_MAX_ARG) return 0;
    return !has_control(s ? s : "");
}

static int valid_output(const char *s) {
    if (!s || strlen(s) > Q_MAX_OUTPUT) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '\n' || *p == '\t' || *p == '\r') continue;
        if (*p < 0x20 || *p == 0x7f) return 0;
    }
    return 1;
}

static int valid_error(const char *s) {
    return s && strlen(s) <= Q_MAX_ERROR && !has_control(s);
}

static int valid_argv(char *const *argv, int argc) {
    if (argc < 1 || argc > Q_MAX_ARGS || !argv) return 0;
    size_t total = 0;
    for (int i = 0; i < argc; i++) {
        if (!argv[i] || !valid_arg(argv[i], i == 0)) return 0;
        total += strlen(argv[i]);
        if (total > Q_MAX_CMD) return 0;
    }
    return 1;
}

static char **argv_clone(char *const *argv, int argc) {
    char **v = calloc((size_t)argc + 1, sizeof *v);
    if (!v) return NULL;
    for (int i = 0; i < argc; i++) {
        v[i] = strdup(argv[i]);
        if (!v[i]) {
            for (int j = 0; j < i; j++) free(v[j]);
            free(v);
            return NULL;
        }
    }
    return v;
}

static long long retry_delay(int attempts) {
    long long d = Q_RETRY_BASE;
    for (int i = 1; i < attempts && d < Q_RETRY_CAP; i++) d *= 2;
    return d > Q_RETRY_CAP ? Q_RETRY_CAP : d;
}

static long long safe_add(long long a, long long b) {
    if (b > 0 && a > LLONG_MAX - b) return LLONG_MAX;
    return a + b;
}

// ---- storage paths and atomic writes ---------------------------------------

static char *queue_dir(void) {
    const char *env = getenv("KEPLER_QUEUE_DIR");
    if (env && *env) {
        size_t n = strlen(env);
        while (n > 1 && env[n - 1] == '/') n--;
        return kl_asprintf("%.*s", (int)n, env);
    }
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg && xdg[0] == '/') {
        size_t n = strlen(xdg);
        while (n > 1 && xdg[n - 1] == '/') n--;
        return kl_asprintf("%.*s/kepler/queue", (int)n, xdg);
    }
    const char *home = getenv("HOME");
    if (home && home[0]) {
        size_t n = strlen(home);
        while (n > 1 && home[n - 1] == '/') n--;
        return kl_asprintf("%.*s/.local/share/kepler/queue", (int)n, home);
    }
    return NULL;
}

static int q_mkdir_p(const char *dir) {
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

static int q_read_file(const char *dir, const char *name, size_t max,
                       const char *label, char **out, size_t *out_len,
                       char **err) {
    *out = NULL;
    *out_len = 0;
    char *path = kl_asprintf("%s/%s", dir, name);
    if (!path) return q_err(err, "ERROR: out of memory.");
    struct stat lst;
    if (lstat(path, &lst) != 0) {
        if (errno == ENOENT) { free(path); return 0; }
        int e = errno;
        free(path);
        return q_err(err, "ERROR: cannot stat %s: %s.", label, strerror(e));
    }
    if (!S_ISREG(lst.st_mode)) {
        free(path);
        return q_err(err, "ERROR: %s is not a regular file.", label);
    }
    if (lst.st_size < 0 || (unsigned long long)lst.st_size > max) {
        free(path);
        return q_err(err, "ERROR: %s is too large (limit %zu MiB).",
                     label, max / (1024u * 1024u));
    }
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        int e = errno;
        free(path);
        return q_err(err, "ERROR: cannot open %s: %s.", label, strerror(e));
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (unsigned long long)st.st_size > max) {
        close(fd);
        free(path);
        return q_err(err, "ERROR: %s is invalid or too large.", label);
    }
    size_t size = (size_t)st.st_size;
    char *buf = malloc(size + 1);
    if (!buf) {
        close(fd);
        free(path);
        return q_err(err, "ERROR: out of memory.");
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
        return q_err(err, "ERROR: cannot read %s: %s.", label,
                     strerror(rerr ? rerr : EIO));
    }
    buf[size] = 0;
    if (memchr(buf, 0, size)) {
        free(buf);
        return q_err(err, "ERROR: %s contains a NUL byte.", label);
    }
    *out = buf;
    *out_len = size;
    return 0;
}

static int q_write_file(const char *dir, const char *name,
                        const char *tmp_prefix, const char *label,
                        const char *data, size_t len, char **err) {
    if (q_mkdir_p(dir) != 0) {
        int e = errno;
        return q_err(err, "ERROR: cannot create queue directory: %s.",
                     strerror(e));
    }
    char *path = kl_asprintf("%s/%s", dir, name);
    char *tmpl = kl_asprintf("%s/.%s-XXXXXX", dir, tmp_prefix);
    if (!path || !tmpl) {
        free(path); free(tmpl);
        return q_err(err, "ERROR: out of memory.");
    }
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        int e = errno;
        free(path); free(tmpl);
        return q_err(err, "ERROR: cannot create temporary %s: %s.", label,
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
        return q_err(err, "ERROR: cannot write %s: %s.", label,
                     strerror(werr ? werr : EIO));
    }
    free(path);
    free(tmpl);
    return 0;
}

static int q_open_lock(const char *dir, const char *name, int nb,
                       const char *busy_msg, char **err) {
    if (q_mkdir_p(dir) != 0) {
        int e = errno;
        return q_err(err, "ERROR: cannot create queue directory: %s.",
                     strerror(e));
    }
    char *path = kl_asprintf("%s/%s", dir, name);
    if (!path) return q_err(err, "ERROR: out of memory.");
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) {
        int e = errno;
        free(path);
        return q_err(err, "ERROR: cannot open queue lock: %s.", strerror(e));
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || fchmod(fd, 0600) != 0) {
        close(fd);
        free(path);
        return q_err(err, "ERROR: queue lock is not a regular file.");
    }
    int flags = LOCK_EX | (nb ? LOCK_NB : 0);
    for (;;) {
        if (flock(fd, flags) == 0) break;
        if (errno == EINTR) continue;
        int e = errno;
        close(fd);
        free(path);
        if (nb && (e == EWOULDBLOCK || e == EAGAIN))
            return q_err(err, "ERROR: %s", busy_msg);
        return q_err(err, "ERROR: cannot lock queue store: %s.",
                     strerror(e));
    }
    free(path);
    return fd;
}

static int q_lock_store(const char *dir, char **err) {
    return q_open_lock(dir, "queue.lock", 0, NULL, err);
}

int agent_queue_worker_lock(char **err) {
    if (err) *err = NULL;
    char *dir = queue_dir();
    if (!dir)
        return q_err(err, "ERROR: cannot locate queue directory "
                          "(set HOME, XDG_DATA_HOME or KEPLER_QUEUE_DIR).");
    int fd = q_open_lock(dir, "worker.lock", 1,
                         "another kepler queue worker is already running.",
                         err);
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

static int json_signed_ll(KlJsonCur v, long long *out) {
    kl_json_ws(&v);
    if (v.p >= v.e) return -1;
    const char *p = v.p;
    if (*p == '-') p++;
    if (p >= v.e) return -1;
    const char *digits = p;
    while (p < v.e && *p >= '0' && *p <= '9') p++;
    if (p == digits || p != v.e) return -1;
    char b[40];
    size_t n = (size_t)(v.e - v.p);
    if (n >= sizeof b) return -1;
    memcpy(b, v.p, n);
    b[n] = 0;
    errno = 0;
    char *end = NULL;
    long long x = strtoll(b, &end, 10);
    if (errno == ERANGE || end != b + n) return -1;
    *out = x;
    return 0;
}

static int get_sll(KlJsonCur obj, const char *key, long long def,
                   long long *out) {
    KlJsonCur v;
    if (!kl_json_member(obj, key, &v)) {
        *out = def;
        return 0;
    }
    return json_signed_ll(v, out);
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

static int parse_argv(KlJsonCur obj, char ***out, int *argc_out) {
    KlJsonCur v;
    if (!kl_json_member(obj, "argv", &v)) return -1;
    kl_json_ws(&v);
    if (v.p >= v.e || *v.p != '[') return -1;
    char **av = NULL;
    int n = 0;
    size_t total = 0;
    KlJsonCur arr = v;
    for (;;) {
        KlJsonCur el;
        int r = kl_json_arr_next(&arr, &el);
        if (r == 0) break;
        if (r < 0) goto fail;
        kl_json_ws(&el);
        if (el.p >= el.e || *el.p != '"') goto fail;
        char *s = kl_json_str(&el);
        if (!s) goto fail;
        if (n >= Q_MAX_ARGS || !valid_arg(s, n == 0) ||
            strlen(s) + total > Q_MAX_CMD) {
            free(s);
            goto fail;
        }
        total += strlen(s);
        char **nv = realloc(av, sizeof *av * (size_t)(n + 1));
        if (!nv) {
            free(s);
            goto fail;
        }
        av = nv;
        av[n++] = s;
    }
    if (n == 0) goto fail;
    *out = av;
    *argc_out = n;
    return 0;
fail:
    for (int i = 0; i < n; i++) free(av[i]);
    free(av);
    return -1;
}

static int parse_task_line(const char *p, size_t len, QueueTask *t) {
    memset(t, 0, sizeof *t);
    if (!line_is_object(p, len)) return -1;
    KlJsonCur obj = { p, p + len };
    char *status = NULL, *output = NULL, *error = NULL;
    long long id = 0, due = 0, attempts = 0, max_attempts = 0, timeout = 0,
              exit_code = 0, created = 0, updated = 0, last_run = 0;
    int bad = get_string(obj, "status", 1, &status) != 0 ||
              get_string(obj, "output", 0, &output) != 0 ||
              get_string(obj, "error", 0, &error) != 0 ||
              get_ll(obj, "id", 0, &id) != 0 ||
              get_ll(obj, "due", 0, &due) != 0 ||
              get_ll(obj, "attempts", 0, &attempts) != 0 ||
              get_ll(obj, "max_attempts", 0, &max_attempts) != 0 ||
              get_ll(obj, "timeout", 0, &timeout) != 0 ||
              get_sll(obj, "exit_code", 0, &exit_code) != 0 ||
              get_ll(obj, "created", 0, &created) != 0 ||
              get_ll(obj, "updated", 0, &updated) != 0 ||
              get_ll(obj, "last_run", 0, &last_run) != 0;
    if (!output) output = strdup("");
    if (!error) error = strdup("");
    int argc = 0;
    char **argv = NULL;
    if (!bad) bad = parse_argv(obj, &argv, &argc) != 0;
    if (!output || !error || !status) bad = 1;
    if (!bad) {
        int pending = status_is(status, "pending") ||
                      status_is(status, "running");
        if (!status_valid(status) || due < (pending ? 1 : 0) ||
            (!pending && due != 0) || max_attempts < 1 ||
            max_attempts > Q_MAX_ATTEMPTS || timeout < 1 ||
            timeout > Q_MAX_TIMEOUT || created < 0 || updated < 0 ||
            last_run < 0 || last_run > updated ||
            attempts < 0 || attempts > max_attempts ||
            exit_code < -255 || exit_code > 255 ||
            !valid_output(output) || !valid_error(error))
            bad = 1;
    }
    if (bad || id < 1 || id > Q_MAX_ID) {
        free(status);
        free(output);
        free(error);
        if (argv) {
            for (int i = 0; i < argc; i++) free(argv[i]);
            free(argv);
        }
        return -1;
    }
    t->id = id;
    t->argv = argv;
    t->argc = argc;
    t->due = due;
    t->attempts = (int)attempts;
    t->max_attempts = (int)max_attempts;
    t->timeout = timeout;
    t->status = status;
    t->exit_code = (int)exit_code;
    t->output = output;
    t->error = error;
    t->created = created;
    t->updated = updated;
    t->last_run = last_run;
    return 0;
}

// ---- ownership and serialization -------------------------------------------

static void task_free(QueueTask *t) {
    if (t->argv) {
        for (int i = 0; i < t->argc; i++) free(t->argv[i]);
        free(t->argv);
    }
    free(t->status);
    free(t->output);
    free(t->error);
    memset(t, 0, sizeof *t);
}

static void tasks_free(TaskList *l) {
    for (int i = 0; i < l->n; i++) task_free(&l->v[i]);
    free(l->v);
    memset(l, 0, sizeof *l);
}

static int tasks_push(TaskList *l, QueueTask *t) {
    if (l->n == l->cap) {
        int nc = l->cap ? l->cap * 2 : 16;
        QueueTask *nv = realloc(l->v, sizeof *nv * (size_t)nc);
        if (!nv) return -1;
        l->v = nv;
        l->cap = nc;
    }
    l->v[l->n++] = *t;
    memset(t, 0, sizeof *t);
    return 0;
}

static int task_json(KlBuf *b, const QueueTask *t) {
    if (kl_buf_s(b, "{\"id\":") != 0 || kl_buf_addf(b, "%lld", t->id) != 0 ||
        kl_buf_s(b, ",\"argv\":[") != 0)
        return -1;
    for (int i = 0; i < t->argc; i++) {
        if (i && kl_buf_c(b, ',') != 0) return -1;
        if (kl_json_quote(b, t->argv[i]) != 0) return -1;
    }
    if (kl_buf_s(b, "],\"due\":") != 0 ||
        kl_buf_addf(b, "%lld", t->due) != 0 ||
        kl_buf_addf(b, ",\"attempts\":%d,\"max_attempts\":%d,"
                       "\"timeout\":%lld,\"status\":",
                    t->attempts, t->max_attempts, t->timeout) != 0 ||
        kl_json_quote(b, status_of(t)) != 0 ||
        kl_buf_addf(b, ",\"exit_code\":%d,\"output\":", t->exit_code) != 0 ||
        kl_json_quote(b, t->output ? t->output : "") != 0 ||
        kl_buf_s(b, ",\"error\":") != 0 ||
        kl_json_quote(b, t->error ? t->error : "") != 0 ||
        kl_buf_addf(b, ",\"created\":%lld,\"updated\":%lld,"
                       "\"last_run\":%lld}",
                    t->created, t->updated, t->last_run) != 0)
        return -1;
    return 0;
}

static int write_tasks(const TaskList *l, const char *dir, char **err) {
    KlBuf b = {0};
    for (int i = 0; i < l->n; i++) {
        if (task_json(&b, &l->v[i]) != 0 || kl_buf_c(&b, '\n') != 0)
            goto oom;
    }
    if (b.n > Q_MAX_STORE) {
        kl_buf_free(&b);
        return q_err(err, "ERROR: queue store is full (limit %zu MiB).",
                     Q_MAX_STORE / (1024u * 1024u));
    }
    int rc = q_write_file(dir, "queue.jsonl", "queue", "queue store",
                          b.p ? b.p : "", b.n, err);
    kl_buf_free(&b);
    return rc;
oom:
    kl_buf_free(&b);
    return q_err(err, "ERROR: out of memory.");
}

static int load_tasks(const char *dir, TaskList *l, char **err) {
    memset(l, 0, sizeof *l);
    char *buf = NULL;
    size_t size = 0;
    if (q_read_file(dir, "queue.jsonl", Q_MAX_STORE, "queue store", &buf,
                    &size, err) != 0)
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
        QueueTask t;
        if (parse_task_line(buf + start, len, &t) != 0) {
            free(buf);
            tasks_free(l);
            return q_err(err, "ERROR: queue store is malformed on line %d.",
                         lineno);
        }
        for (int i = 0; i < l->n; i++) {
            if (l->v[i].id == t.id) {
                long long dup = t.id;
                task_free(&t);
                free(buf);
                tasks_free(l);
                return q_err(err, "ERROR: queue store has duplicate task "
                                  "#%lld.", dup);
            }
        }
        if (l->n >= Q_MAX_TASKS) {
            task_free(&t);
            free(buf);
            tasks_free(l);
            return q_err(err, "ERROR: queue store has too many tasks "
                              "(limit %d).", Q_MAX_TASKS);
        }
        if (tasks_push(l, &t) != 0) {
            task_free(&t);
            free(buf);
            tasks_free(l);
            return q_err(err, "ERROR: out of memory.");
        }
    }
    free(buf);
    return 0;
}

static void set_str(char **dst, char *src) {
    free(*dst);
    *dst = src;
}

static QueueTask *find_task(TaskList *l, long long id) {
    for (int i = 0; i < l->n; i++)
        if (l->v[i].id == id) return &l->v[i];
    return NULL;
}

// ---- command execution -----------------------------------------------------

// Sanitize captured output bytes: keep printable ASCII, UTF-8 high bytes,
// newlines and tabs; map other controls (including CR) to spaces.
static int tail_push(char *ring, size_t *rlen, size_t *rhead, long long *total,
                     unsigned char c) {
    if (c == '\r' || c < 0x20) {
        if (c != '\n' && c != '\t') c = ' ';
    } else if (c == 0x7f) {
        c = ' ';
    }
    if (*rlen < Q_TAIL_CAP) {
        ring[(*rhead + *rlen) % Q_TAIL_CAP] = (char)c;
        (*rlen)++;
    } else {
        ring[*rhead] = (char)c;
        *rhead = (*rhead + 1) % Q_TAIL_CAP;
    }
    (*total)++;
    return 0;
}

// Execute argv without a shell. Returns 0 with *exit_code and *output/*error
// allocated, or -1 with *error set for an internal setup failure.
static int q_exec(char *const *argv, long long timeout_s, int *exit_code,
                  char **output, char **error) {
    *output = NULL;
    *error = NULL;
    *exit_code = 127;
    int outp[2] = { -1, -1 }, errp[2] = { -1, -1 };
    if (pipe(outp) != 0) {
        *error = kl_asprintf("pipe failed: %s", strerror(errno));
        return *error ? 0 : -1;
    }
    if (pipe(errp) != 0) {
        *error = kl_asprintf("pipe failed: %s", strerror(errno));
        close(outp[0]); close(outp[1]);
        return *error ? 0 : -1;
    }
    for (int i = 0; i < 2; i++) {
        fcntl(outp[i], F_SETFD, FD_CLOEXEC);
        fcntl(errp[i], F_SETFD, FD_CLOEXEC);
    }
    pid_t pid = fork();
    if (pid < 0) {
        *error = kl_asprintf("fork failed: %s", strerror(errno));
        close(outp[0]); close(outp[1]);
        close(errp[0]); close(errp[1]);
        return *error ? 0 : -1;
    }
    if (pid == 0) {
        setpgid(0, 0);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > STDERR_FILENO) close(dn);
        }
        dup2(outp[1], STDOUT_FILENO);
        dup2(outp[1], STDERR_FILENO);
        close(outp[0]);
        close(errp[0]);
        execvp(argv[0], argv);
        int e = errno;
        ssize_t w = write(errp[1], &e, sizeof e);
        (void)w;
        _exit(127);
    }
    setpgid(pid, pid);
    close(outp[1]);
    close(errp[1]);
    int fl = fcntl(outp[0], F_GETFL, 0);
    if (fl >= 0) fcntl(outp[0], F_SETFL, fl | O_NONBLOCK);

    char ring[Q_TAIL_CAP];
    size_t rlen = 0, rhead = 0;
    long long total = 0;
    long long deadline = kl_mono_ms() + timeout_s * 1000;
    int status = 0, done = 0, timed_out = 0;
    for (;;) {
        char chunk[4096];
        for (;;) {
            ssize_t n = read(outp[0], chunk, sizeof chunk);
            if (n > 0) {
                for (ssize_t i = 0; i < n; i++)
                    tail_push(ring, &rlen, &rhead, &total,
                              (unsigned char)chunk[i]);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid) { done = 1; break; }
        if (w < 0 && errno != EINTR) { done = 1; break; }
        if (kl_mono_ms() >= deadline) { timed_out = 1; break; }
        long long rem = deadline - kl_mono_ms();
        if (rem > 50) rem = 50;
        if (rem < 1) rem = 1;
        struct pollfd pfd;
        pfd.fd = outp[0];
        pfd.events = POLLIN;
        pfd.revents = 0;
        poll(&pfd, 1, (int)rem);
    }
    if (!done) {
        kill(-pid, SIGTERM);
        kill(pid, SIGTERM);
        long long grace = kl_mono_ms() + 200;
        while (kl_mono_ms() < grace) {
            pid_t w = waitpid(pid, &status, WNOHANG);
            if (w == pid) { done = 1; break; }
            poll(NULL, 0, 10);
        }
        if (!done) {
            kill(-pid, SIGKILL);
            kill(pid, SIGKILL);
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        }
    }
    // Drain whatever the child wrote between our last read and exit.
    for (;;) {
        char chunk[4096];
        ssize_t n = read(outp[0], chunk, sizeof chunk);
        if (n > 0) {
            for (ssize_t i = 0; i < n; i++)
                tail_push(ring, &rlen, &rhead, &total,
                          (unsigned char)chunk[i]);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    int exec_errno = 0;
    ssize_t en;
    do en = read(errp[0], &exec_errno, sizeof exec_errno);
    while (en < 0 && errno == EINTR);
    if (en != (ssize_t)sizeof exec_errno) exec_errno = 0;
    close(outp[0]);
    close(errp[0]);

    KlBuf ob = {0};
    if (total > (long long)Q_TAIL_CAP &&
        kl_buf_s(&ob, Q_MARKER) != 0)
        goto oom;
    for (size_t i = 0; i < rlen; i++) {
        if (kl_buf_c(&ob, ring[(rhead + i) % Q_TAIL_CAP]) != 0) goto oom;
    }
    *output = ob.p ? ob.p : strdup("");
    if (!*output) {
        kl_buf_free(&ob);
        *error = strdup("ERROR: out of memory.");
        return -1;
    }
    ob.p = NULL;

    if (exec_errno > 0) {
        *exit_code = 127;
        *error = kl_asprintf("exec failed: %s", strerror(exec_errno));
    } else if (timed_out) {
        if (WIFSIGNALED(status)) *exit_code = -WTERMSIG(status);
        else *exit_code = 124;
        *error = kl_asprintf("timed out after %llds", timeout_s);
    } else if (WIFEXITED(status)) {
        *exit_code = WEXITSTATUS(status);
        if (*exit_code == 0) *error = strdup("");
        else *error = kl_asprintf("exited with status %d", *exit_code);
    } else if (WIFSIGNALED(status)) {
        *exit_code = -WTERMSIG(status);
        *error = kl_asprintf("killed by signal %d", WTERMSIG(status));
    } else {
        *exit_code = 127;
        *error = strdup("unexpected wait status");
    }
    if (!*error) {
        free(*output);
        *output = NULL;
        return -1;
    }
    return 0;
oom:
    kl_buf_free(&ob);
    *error = strdup("ERROR: out of memory.");
    return -1;
}

// ---- public API ------------------------------------------------------------

int agent_queue_add(char *const *argv, int argc, long long due,
                    int max_attempts, long long timeout, long long now,
                    long long *id_out, int json, char **out, char **err) {
    if (id_out) *id_out = 0;
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return q_err(err, "ERROR: invalid current time.");
    if (!valid_argv(argv, argc))
        return q_err(err, "ERROR: queue command needs 1..%d argv entries "
                          "(each up to %d bytes, total up to %d bytes, "
                          "no control characters).",
                     Q_MAX_ARGS, Q_MAX_ARG, Q_MAX_CMD);
    if (max_attempts < 1 || max_attempts > Q_MAX_ATTEMPTS)
        return q_err(err, "ERROR: max attempts must be between 1 and %d.",
                     Q_MAX_ATTEMPTS);
    if (timeout < 1 || timeout > Q_MAX_TIMEOUT)
        return q_err(err, "ERROR: task timeout must be between 1 and %lld "
                          "seconds.", Q_MAX_TIMEOUT);
    if (due <= 0)
        return q_err(err, "ERROR: task time must be a positive Unix "
                          "timestamp.");
    if (due > now && due - now > Q_MAX_DUE)
        return q_err(err, "ERROR: task time is too far in the future "
                          "(limit 10 years).");
    char *dir = queue_dir();
    if (!dir)
        return q_err(err, "ERROR: cannot locate queue directory "
                          "(set HOME, XDG_DATA_HOME or KEPLER_QUEUE_DIR).");
    int lock = q_lock_store(dir, err);
    if (lock < 0) {
        free(dir);
        return -1;
    }
    TaskList list;
    int rc = -1;
    if (load_tasks(dir, &list, err) != 0) {
        close(lock);
        free(dir);
        return -1;
    }
    if (list.n >= Q_MAX_TASKS) {
        q_err(err, "ERROR: queue is full (limit %d tasks); cancel or clear "
                   "finished tasks first.", Q_MAX_TASKS);
        goto done;
    }
    long long maxid = 0;
    for (int i = 0; i < list.n; i++)
        if (list.v[i].id > maxid) maxid = list.v[i].id;
    if (maxid >= Q_MAX_ID) {
        q_err(err, "ERROR: queue id space is exhausted.");
        goto done;
    }
    long long id = maxid + 1;
    QueueTask t;
    memset(&t, 0, sizeof t);
    t.id = id;
    t.argv = argv_clone(argv, argc);
    t.argc = argc;
    if (!t.argv) {
        q_err(err, "ERROR: out of memory.");
        goto done;
    }
    t.due = due;
    t.attempts = 0;
    t.max_attempts = max_attempts;
    t.timeout = timeout;
    t.status = strdup("pending");
    t.exit_code = 0;
    t.output = strdup("");
    t.error = strdup("");
    t.created = now;
    t.updated = now;
    t.last_run = 0;
    if (!t.status || !t.output || !t.error) {
        task_free(&t);
        q_err(err, "ERROR: out of memory.");
        goto done;
    }
    if (tasks_push(&list, &t) != 0) {
        task_free(&t);
        q_err(err, "ERROR: out of memory.");
        goto done;
    }
    if (write_tasks(&list, dir, err) != 0) goto done;
    if (out) {
        const QueueTask *nt = &list.v[list.n - 1];
        if (json) {
            KlBuf b = {0};
            if (kl_buf_s(&b, "{\"format\":\"kepler-queue\",\"version\":1,"
                             "\"action\":\"add\",\"task\":") != 0 ||
                task_json(&b, nt) != 0 || kl_buf_s(&b, "}\n") != 0) {
                kl_buf_free(&b);
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
            *out = b.p;
        } else {
            char *cmd = argv_join(nt->argv, nt->argc);
            if (!cmd) {
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
            char tb[40], db[48];
            fmt_time(due, tb, sizeof tb);
            if (due > now) fmt_delta(due - now, db, sizeof db);
            else snprintf(db, sizeof db, "due now");
            if (due > now)
                *out = kl_asprintf("queued task #%lld for %s (%s; "
                                   "%d attempts, %llds timeout): %s\n",
                                   id, tb, db, max_attempts, timeout, cmd);
            else
                *out = kl_asprintf("queued task #%lld (due now; "
                                   "%d attempts, %llds timeout): %s\n",
                                   id, max_attempts, timeout, cmd);
            free(cmd);
            if (!*out) {
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
        }
    }
    if (id_out) *id_out = id;
    rc = 0;
done:
    tasks_free(&list);
    close(lock);
    free(dir);
    return rc;
}

typedef struct {
    const QueueTask *t;
} TaskRef;

static int pending_before(const void *a, const void *b) {
    const QueueTask *x = *(const QueueTask *const *)a;
    const QueueTask *y = *(const QueueTask *const *)b;
    int xp = status_is(x->status, "pending") || status_is(x->status, "running");
    int yp = status_is(y->status, "pending") || status_is(y->status, "running");
    if (xp != yp) return xp ? -1 : 1;
    if (xp) {
        if (x->due != y->due) return x->due < y->due ? -1 : 1;
        return x->id < y->id ? -1 : x->id > y->id ? 1 : 0;
    }
    if (x->updated != y->updated) return x->updated > y->updated ? -1 : 1;
    return x->id > y->id ? -1 : x->id < y->id ? 1 : 0;
}

int agent_queue_list(int limit, const char *status_filter, long long now,
                     int json, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return q_err(err, "ERROR: invalid current time.");
    if (status_filter && *status_filter && !status_valid(status_filter))
        return q_err(err, "ERROR: unknown task status filter: %s.",
                     status_filter);
    char *dir = queue_dir();
    if (!dir)
        return q_err(err, "ERROR: cannot locate queue directory "
                          "(set HOME, XDG_DATA_HOME or KEPLER_QUEUE_DIR).");
    TaskList list;
    if (load_tasks(dir, &list, err) != 0) {
        free(dir);
        return -1;
    }
    free(dir);
    QueueTask **sorted = NULL;
    int count = 0;
    if (list.n > 0) {
        sorted = malloc(sizeof *sorted * (size_t)list.n);
        if (!sorted) goto oom;
        for (int i = 0; i < list.n; i++) {
            if (status_filter && *status_filter &&
                !status_is(list.v[i].status, status_filter))
                continue;
            sorted[count++] = &list.v[i];
        }
        if (count > 1)
            qsort(sorted, (size_t)count, sizeof *sorted, pending_before);
    }
    int shown = limit > 0 && limit < count ? limit : count;
    KlBuf b = {0};
    if (json) {
        if (kl_buf_addf(&b, "{\"format\":\"kepler-queue\",\"version\":1,"
                            "\"now\":%lld,\"total\":%d,\"tasks\":[",
                        now, count) != 0)
            goto oom;
        for (int i = 0; i < shown; i++) {
            if (i && kl_buf_c(&b, ',') != 0) goto oom;
            if (task_json(&b, sorted[i]) != 0) goto oom;
        }
        if (kl_buf_s(&b, "]}\n") != 0) goto oom;
    } else {
        if (count == 0) {
            if (kl_buf_s(&b, "(no queued tasks)\n") != 0) goto oom;
        }
        for (int i = 0; i < shown; i++) {
            const QueueTask *t = sorted[i];
            char *cmd = argv_join(t->argv, t->argc);
            if (!cmd) goto oom;
            int bad;
            if (status_is(t->status, "pending") ||
                status_is(t->status, "running")) {
                char tb[40], db[48];
                fmt_time(t->due, tb, sizeof tb);
                if (t->due > now) fmt_delta(t->due - now, db, sizeof db);
                else snprintf(db, sizeof db, "due now");
                bad = kl_buf_addf(&b, "#%lld %s %d/%d due %s (%s) "
                                      "timeout %llds: %s\n",
                                  t->id, status_of(t), t->attempts,
                                  t->max_attempts, tb, db, t->timeout, cmd);
            } else {
                if (t->error && *t->error)
                    bad = kl_buf_addf(&b, "#%lld %s attempts %d/%d exit %d "
                                          "(%s): %s\n",
                                      t->id, status_of(t), t->attempts,
                                      t->max_attempts, t->exit_code, t->error,
                                      cmd);
                else
                    bad = kl_buf_addf(&b, "#%lld %s attempts %d/%d exit %d: "
                                          "%s\n",
                                      t->id, status_of(t), t->attempts,
                                      t->max_attempts, t->exit_code, cmd);
            }
            free(cmd);
            if (bad) goto oom;
        }
        if (limit > 0 && count > shown) {
            if (kl_buf_addf(&b, "(%d of %d tasks shown; raise limit)\n",
                            shown, count) != 0)
                goto oom;
        }
    }
    *out = b.p ? b.p : strdup("");
    b.p = NULL;
    int rc = *out ? 0 : -1;
    if (rc != 0) q_err(err, "ERROR: out of memory.");
    goto done;
oom:
    kl_buf_free(&b);
    q_err(err, "ERROR: out of memory.");
    rc = -1;
done:
    free(sorted);
    tasks_free(&list);
    return rc;
}

int agent_queue_cancel(long long id, int json, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (id < 1 || id > Q_MAX_ID)
        return q_err(err, "ERROR: task id must be a positive integer.");
    char *dir = queue_dir();
    if (!dir)
        return q_err(err, "ERROR: cannot locate queue directory "
                          "(set HOME, XDG_DATA_HOME or KEPLER_QUEUE_DIR).");
    int lock = q_lock_store(dir, err);
    if (lock < 0) {
        free(dir);
        return -1;
    }
    TaskList list;
    int rc = -1;
    if (load_tasks(dir, &list, err) != 0) goto done;
    int idx = -1;
    for (int i = 0; i < list.n; i++)
        if (list.v[i].id == id) { idx = i; break; }
    if (idx < 0) {
        q_err(err, "ERROR: no queued task #%lld.", id);
        tasks_free(&list);
        goto done;
    }
    char *cmd = argv_join(list.v[idx].argv, list.v[idx].argc);
    if (!cmd) {
        tasks_free(&list);
        q_err(err, "ERROR: out of memory.");
        goto done;
    }
    task_free(&list.v[idx]);
    if (idx + 1 < list.n)
        memmove(&list.v[idx], &list.v[idx + 1],
                sizeof list.v[0] * (size_t)(list.n - idx - 1));
    list.n--;
    if (write_tasks(&list, dir, err) != 0) {
        free(cmd);
        tasks_free(&list);
        goto done;
    }
    tasks_free(&list);
    if (out) {
        if (json) {
            KlBuf b = {0};
            if (kl_buf_addf(&b, "{\"format\":\"kepler-queue\",\"version\":1,"
                                "\"action\":\"cancel\",\"id\":%lld,"
                                "\"command\":", id) != 0 ||
                kl_json_quote(&b, cmd) != 0 || kl_buf_s(&b, "}\n") != 0) {
                kl_buf_free(&b);
                free(cmd);
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
            *out = b.p;
        } else {
            *out = kl_asprintf("cancelled task #%lld: %s\n", id, cmd);
            if (!*out) {
                free(cmd);
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
        }
    }
    free(cmd);
    rc = 0;
done:
    close(lock);
    free(dir);
    return rc;
}

int agent_queue_show(long long id, int json, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (id < 1 || id > Q_MAX_ID)
        return q_err(err, "ERROR: task id must be a positive integer.");
    char *dir = queue_dir();
    if (!dir)
        return q_err(err, "ERROR: cannot locate queue directory "
                          "(set HOME, XDG_DATA_HOME or KEPLER_QUEUE_DIR).");
    TaskList list;
    if (load_tasks(dir, &list, err) != 0) {
        free(dir);
        return -1;
    }
    free(dir);
    QueueTask *t = find_task(&list, id);
    if (!t) {
        tasks_free(&list);
        return q_err(err, "ERROR: no queued task #%lld.", id);
    }
    int rc = -1;
    if (json) {
        KlBuf b = {0};
        if (kl_buf_s(&b, "{\"format\":\"kepler-queue\",\"version\":1,"
                         "\"task\":") != 0 ||
            task_json(&b, t) != 0 || kl_buf_s(&b, "}\n") != 0) {
            kl_buf_free(&b);
            q_err(err, "ERROR: out of memory.");
            goto done;
        }
        *out = b.p;
    } else {
        char *cmd = argv_join(t->argv, t->argc);
        if (!cmd) {
            q_err(err, "ERROR: out of memory.");
            goto done;
        }
        char tb[40], cb[40], ub[40], lb[40];
        fmt_time(t->due, tb, sizeof tb);
        fmt_time(t->created, cb, sizeof cb);
        fmt_time(t->updated, ub, sizeof ub);
        if (t->last_run > 0) fmt_time(t->last_run, lb, sizeof lb);
        else snprintf(lb, sizeof lb, "never");
        KlBuf b = {0};
        int bad = kl_buf_addf(&b, "task #%lld %s\ncommand: %s\n"
                                  "due: %s\nattempts: %d/%d\n"
                                  "timeout: %llds\nexit code: %d\n"
                                  "created: %s\nupdated: %s\n"
                                  "last run: %s\n",
                               t->id, status_of(t), cmd,
                               t->due ? tb : "-", t->attempts,
                               t->max_attempts, t->timeout, t->exit_code,
                               cb, ub, lb) != 0;
        free(cmd);
        if (!bad && t->error && *t->error)
            bad = kl_buf_addf(&b, "error: %s\n", t->error) != 0;
        if (!bad && t->output && *t->output) {
            bad = kl_buf_s(&b, "output:\n") != 0 ||
                  kl_buf_s(&b, t->output) != 0;
            size_t n = strlen(t->output);
            if (!bad && t->output[n - 1] != '\n')
                bad = kl_buf_c(&b, '\n') != 0;
        } else if (!bad) {
            bad = kl_buf_s(&b, "output: (empty)\n") != 0;
        }
        if (bad) {
            kl_buf_free(&b);
            q_err(err, "ERROR: out of memory.");
            goto done;
        }
        *out = b.p;
    }
    rc = 0;
done:
    tasks_free(&list);
    return rc;
}

int agent_queue_clear(int json, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    char *dir = queue_dir();
    if (!dir)
        return q_err(err, "ERROR: cannot locate queue directory "
                          "(set HOME, XDG_DATA_HOME or KEPLER_QUEUE_DIR).");
    int lock = q_lock_store(dir, err);
    if (lock < 0) {
        free(dir);
        return -1;
    }
    TaskList list;
    int rc = -1;
    if (load_tasks(dir, &list, err) != 0) goto done;
    int removed = 0, keep = 0;
    for (int i = 0; i < list.n; i++) {
        if (status_is(list.v[i].status, "pending") ||
            status_is(list.v[i].status, "running")) {
            if (keep != i) {
                list.v[keep] = list.v[i];
                memset(&list.v[i], 0, sizeof list.v[i]);
            }
            keep++;
        } else {
            task_free(&list.v[i]);
            removed++;
        }
    }
    list.n = keep;
    if (removed > 0 && write_tasks(&list, dir, err) != 0) {
        tasks_free(&list);
        goto done;
    }
    if (out) {
        if (json) {
            *out = kl_asprintf("{\"format\":\"kepler-queue\",\"version\":1,"
                               "\"action\":\"clear\",\"removed\":%d,"
                               "\"remaining\":%d}\n", removed, keep);
        } else {
            *out = kl_asprintf("cleared %d finished task(s) (%d remaining)\n",
                               removed, keep);
        }
        if (!*out) {
            tasks_free(&list);
            q_err(err, "ERROR: out of memory.");
            goto done;
        }
    }
    tasks_free(&list);
    rc = 0;
done:
    close(lock);
    free(dir);
    return rc;
}

int agent_queue_path(char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    char *dir = queue_dir();
    if (!dir)
        return q_err(err, "ERROR: cannot locate queue directory "
                          "(set HOME, XDG_DATA_HOME or KEPLER_QUEUE_DIR).");
    char *path = kl_asprintf("%s/queue.jsonl", dir);
    free(dir);
    if (!path)
        return q_err(err, "ERROR: out of memory.");
    if (out) *out = path;
    else free(path);
    return 0;
}

static int scan_next_due(const char *dir, long long *next_out, char **err) {
    *next_out = 0;
    int lock = q_lock_store(dir, err);
    if (lock < 0) return -1;
    TaskList list;
    if (load_tasks(dir, &list, err) != 0) {
        close(lock);
        return -1;
    }
    long long next = 0;
    for (int i = 0; i < list.n; i++) {
        if (!status_is(list.v[i].status, "pending")) continue;
        if (next == 0 || list.v[i].due < next) next = list.v[i].due;
    }
    tasks_free(&list);
    close(lock);
    *next_out = next;
    return 0;
}

static int queue_run_impl(long long now, int max_tasks, int json,
                          int held_lock, AgentQueueRunStats *stats,
                          char **out, char **err) {
    if (stats) memset(stats, 0, sizeof *stats);
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return q_err(err, "ERROR: invalid current time.");
    if (max_tasks <= 0) max_tasks = Q_MAX_TASKS;
    char *dir = queue_dir();
    if (!dir)
        return q_err(err, "ERROR: cannot locate queue directory "
                          "(set HOME, XDG_DATA_HOME or KEPLER_QUEUE_DIR).");
    int wlock = -1;
    if (!held_lock) {
        wlock = q_open_lock(dir, "worker.lock", 1,
                            "another kepler queue worker is already running.",
                            err);
        if (wlock < 0) {
            free(dir);
            return -1;
        }
    }
    AgentQueueRunStats st;
    memset(&st, 0, sizeof st);
    KlBuf human = {0};
    int rc = -1;

    // Recover tasks left "running" by a crashed worker. Holding worker.lock
    // proves no live worker owns them.
    {
        int lock = q_lock_store(dir, err);
        if (lock < 0) goto done;
        TaskList list;
        if (load_tasks(dir, &list, err) != 0) { close(lock); goto done; }
        int changed = 0;
        for (int i = 0; i < list.n; i++) {
            QueueTask *t = &list.v[i];
            if (!status_is(t->status, "running")) continue;
            st.recovered++;
            char *cmd = argv_join(t->argv, t->argc);
            char *ns = NULL;
            if (!cmd) {
                free(cmd);
                tasks_free(&list);
                close(lock);
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
            if (t->attempts >= t->max_attempts) {
                set_str(&t->status, strdup("failed"));
                t->due = 0;
                set_str(&t->error, strdup("interrupted before completion"));
                st.failed++;
                ns = kl_asprintf("task #%lld recovered as failed after an "
                                 "interrupted run (%d/%d): %s\n",
                                 t->id, t->attempts, t->max_attempts, cmd);
            } else {
                set_str(&t->status, strdup("pending"));
                t->due = now;
                set_str(&t->error, strdup("interrupted before completion"));
                ns = kl_asprintf("task #%lld recovered after an interrupted "
                                 "run (%d/%d), retrying: %s\n",
                                 t->id, t->attempts, t->max_attempts, cmd);
            }
            free(cmd);
            if (!t->status || !t->error || !ns ||
                (!json && kl_buf_s(&human, ns) != 0)) {
                free(ns);
                tasks_free(&list);
                close(lock);
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
            free(ns);
            t->updated = now;
            changed = 1;
        }
        if (changed && write_tasks(&list, dir, err) != 0) {
            tasks_free(&list);
            close(lock);
            goto done;
        }
        tasks_free(&list);
        close(lock);
    }

    while (st.ran < max_tasks) {
        int lock = q_lock_store(dir, err);
        if (lock < 0) goto done;
        TaskList list;
        if (load_tasks(dir, &list, err) != 0) { close(lock); goto done; }
        QueueTask *pick = NULL;
        for (int i = 0; i < list.n; i++) {
            QueueTask *t = &list.v[i];
            if (!status_is(t->status, "pending") || t->due > now) continue;
            if (!pick || t->due < pick->due ||
                (t->due == pick->due && t->id < pick->id))
                pick = t;
        }
        if (!pick) {
            tasks_free(&list);
            close(lock);
            break;
        }
        char *cmd = argv_join(pick->argv, pick->argc);
        if (!cmd) {
            tasks_free(&list);
            close(lock);
            q_err(err, "ERROR: out of memory.");
            goto done;
        }
        long long id = pick->id;
        long long timeout = pick->timeout;
        pick->attempts++;
        set_str(&pick->status, strdup("running"));
        if (!pick->status) {
            free(cmd);
            tasks_free(&list);
            close(lock);
            q_err(err, "ERROR: out of memory.");
            goto done;
        }
        set_str(&pick->output, strdup(""));
        set_str(&pick->error, strdup(""));
        pick->last_run = now;
        pick->updated = now;
        if (!pick->output || !pick->error ||
            write_tasks(&list, dir, err) != 0) {
            free(cmd);
            tasks_free(&list);
            close(lock);
            goto done;
        }
        // Keep a private copy of argv for the child: the list is freed while
        // the command runs and the store may be edited concurrently.
        int argn = pick->argc;
        char **argv_run = argv_clone(pick->argv, argn);
        if (!argv_run) {
            set_str(&pick->status, strdup("pending"));
            pick->attempts--;
            pick->updated = now;
            write_tasks(&list, dir, NULL);
            free(cmd);
            tasks_free(&list);
            close(lock);
            q_err(err, "ERROR: out of memory.");
            goto done;
        }
        tasks_free(&list);
        close(lock);
        st.ran++;

        int exit_code = 127;
        char *output = NULL, *error = NULL;
        int rr = q_exec(argv_run, timeout, &exit_code, &output, &error);
        if (rr != 0 || !output || !error) {
            exit_code = 127;
            if (!error) error = strdup("ERROR: out of memory.");
            if (!output) output = strdup("");
        }
        for (int i = 0; i < argn; i++) free(argv_run[i]);
        free(argv_run);
        if (!output || !error) {
            free(output);
            free(error);
            free(cmd);
            q_err(err, "ERROR: out of memory.");
            goto done;
        }
        if (strlen(output) > Q_MAX_OUTPUT) {
            // q_exec caps the tail; clamp defensively for unusual lengths.
            size_t keep = Q_MAX_OUTPUT - Q_MARKER_LEN;
            char *short_out = kl_asprintf("%s", output + strlen(output) - keep);
            free(output);
            output = short_out;
            if (!output) {
                free(error);
                free(cmd);
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
        }

        lock = q_lock_store(dir, err);
        if (lock < 0) {
            free(output); free(error); free(cmd);
            goto done;
        }
        if (load_tasks(dir, &list, err) != 0) {
            close(lock);
            free(output); free(error); free(cmd);
            goto done;
        }
        QueueTask *cur = find_task(&list, id);
        if (!cur || !status_is(cur->status, "running")) {
            st.cancelled++;
            if (!json) {
                if (kl_buf_addf(&human, "task #%lld was cancelled while "
                                        "running: %s\n", id, cmd) != 0)
                    goto run_oom;
            }
            tasks_free(&list);
            close(lock);
            free(output);
            free(error);
            free(cmd);
            continue;
        }
        cur->exit_code = exit_code;
        set_str(&cur->output, output);
        output = NULL;
        int success = exit_code == 0 && (!error || !*error);
        if (success) {
            set_str(&cur->status, strdup("done"));
            set_str(&cur->error, strdup(""));
            cur->due = 0;
            st.succeeded++;
            if (!cur->status || !cur->error)
                goto run_oom;
            if (!json &&
                kl_buf_addf(&human, "task #%lld done (exit 0): %s\n",
                            id, cmd) != 0)
                goto run_oom;
        } else {
            if (cur->attempts < cur->max_attempts) {
                long long delay = retry_delay(cur->attempts);
                set_str(&cur->status, strdup("pending"));
                cur->due = safe_add(now, delay);
                st.retried++;
                if (!cur->status) goto run_oom;
                set_str(&cur->error, error);
                error = NULL;
                if (!cur->error) goto run_oom;
                if (!json &&
                    kl_buf_addf(&human, "task #%lld attempt %d/%d failed "
                                        "(%s); retry in %llds: %s\n",
                                id, cur->attempts, cur->max_attempts,
                                cur->error, delay, cmd) != 0)
                    goto run_oom;
            } else {
                set_str(&cur->status, strdup("failed"));
                cur->due = 0;
                st.failed++;
                if (!cur->status) goto run_oom;
                set_str(&cur->error, error);
                error = NULL;
                if (!cur->error) goto run_oom;
                if (!json &&
                    kl_buf_addf(&human, "task #%lld failed after %d attempt(s) "
                                        "(%s): %s\n",
                                id, cur->attempts, cur->error, cmd) != 0)
                    goto run_oom;
            }
        }
        cur->updated = now;
        if (write_tasks(&list, dir, err) != 0) {
            tasks_free(&list);
            close(lock);
            free(cmd);
            goto done;
        }
        tasks_free(&list);
        close(lock);
        free(cmd);
        free(error);
        continue;
run_oom:
        tasks_free(&list);
        close(lock);
        free(cmd);
        free(output);
        free(error);
        q_err(err, "ERROR: out of memory.");
        goto done;
    }

    if (scan_next_due(dir, &st.next_due, err) != 0) goto done;
    if (stats) *stats = st;
    if (out) {
        if (json) {
            KlBuf b = {0};
            if (kl_buf_addf(&b, "{\"format\":\"kepler-queue-run\","
                                "\"version\":1,\"ran\":%d,\"succeeded\":%d,"
                                "\"retried\":%d,\"failed\":%d,"
                                "\"cancelled\":%d,\"recovered\":%d,"
                                "\"next_due\":%lld}\n",
                            st.ran, st.succeeded, st.retried, st.failed,
                            st.cancelled, st.recovered, st.next_due) != 0) {
                kl_buf_free(&b);
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
            *out = b.p;
        } else {
            *out = human.p ? human.p : strdup("");
            human.p = NULL;
            if (!*out) {
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
        }
    }
    rc = 0;
done:
    if (rc != 0) {
        if (stats) *stats = st;
    }
    kl_buf_free(&human);
    if (wlock >= 0) close(wlock);
    free(dir);
    return rc;
}

int agent_queue_run(long long now, int max_tasks, int json,
                    AgentQueueRunStats *stats, char **out, char **err) {
    return queue_run_impl(now, max_tasks, json, 0, stats, out, err);
}

int agent_queue_run_locked(long long now, int max_tasks, int json,
                           AgentQueueRunStats *stats, char **out, char **err) {
    return queue_run_impl(now, max_tasks, json, 1, stats, out, err);
}
