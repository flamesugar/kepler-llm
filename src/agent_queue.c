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
#include "session_log.h"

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
#define Q_MAX_PROMPT     AGENT_QUEUE_MAX_PROMPT
#define Q_MAX_STEPS      AGENT_QUEUE_MAX_STEPS
#define Q_DEFAULT_STEPS  AGENT_QUEUE_DEFAULT_STEPS
#define Q_MAX_POLICY     32
#define Q_MAX_MODEL      AGENT_QUEUE_MAX_MODEL
#define Q_MAX_TOK_LIMIT  AGENT_QUEUE_MAX_TOKEN_LIMIT
#define Q_MAX_PARENT     1024
#define Q_MAX_JOURNAL    1024
#define Q_MAX_TASK_ID    64
#define Q_MAX_SUMMARY    4096
#define Q_MAX_SPOKEN     1024
#define Q_MAX_RESULT_ARRAY 65536
#define Q_AGENT_CAPTURE  (1024 * 1024)
#define Q_POLICY_SPEC_MAX 512
#define Q_POLICY_TOOL_MAX 48
#define Q_POLICY_RES_MAX  192
#define Q_MARKER         "[...truncated...]\n"
#define Q_MARKER_LEN     (sizeof(Q_MARKER) - 1)
#define Q_TAIL_CAP       (Q_MAX_OUTPUT - Q_MARKER_LEN)
#define Q_RETRY_BASE     5LL
#define Q_RETRY_CAP      3600LL

typedef struct {
    long long id;
    int agent;          // 0 = argv command, 1 = headless chat agent task
    char **argv;
    int argc;
    char *prompt;
    char *mode;         // "agent" or "plan"
    int max_steps;
    char **policy;      // "tool pattern allow|ask|deny" rules
    int npolicy;
    int allow_tools;
    int auto_approve;
    char *model;        // optional model path
    int ctx;            // optional context size (0 = default)
    int npred;          // optional max new tokens (0 = default)
    char *task_id;      // stable child task id (default task-<queue id>)
    char *parent_session; // parent journal path or session id (optional)
    char *journal;      // deterministic child journal path (agent tasks)
    long long started;  // start of the last attempt (0 = not started)
    long long finished; // end of the last attempt (0 = not finished)
    // Structured child result envelope (agent tasks; all arrays are JSON).
    char *summary;
    char *spoken_answer;
    char *findings;
    char *sources;
    char *artifacts;
    char *open_questions;
    char *actions;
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
static const volatile sig_atomic_t *g_q_cancel_flag;

void agent_queue_set_cancel_flag(const volatile sig_atomic_t *flag) {
    g_q_cancel_flag = flag;
}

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

static char *task_label(const QueueTask *t) {
    if (!t->agent) return argv_join(t->argv, t->argc);
    const char *prompt = t->prompt ? t->prompt : "";
    size_t total = strlen(prompt);
    size_t shown = total < 160 ? total : 160;
    char *out = malloc(strlen(prompt) + 96);
    if (!out) return NULL;
    int pre = snprintf(out, strlen(prompt) + 96, "agent[%s] ",
                       t->mode ? t->mode : "agent");
    if (pre < 0) { free(out); return NULL; }
    size_t n = (size_t)pre;
    for (size_t i = 0; i < shown; i++) {
        char c = prompt[i];
        out[n++] = (c == '\n' || c == '\r' || c == '\t') ? ' ' : c;
    }
    if (total > shown) {
        memcpy(out + n, "...", 3);
        n += 3;
    }
    out[n] = 0;
    return out;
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

static int valid_prompt(const char *s) {
    if (!s) return 0;
    size_t n = strlen(s);
    if (n == 0 || n > Q_MAX_PROMPT) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == 0x7f) return 0;
        if (*p < 0x20 && *p != '\n' && *p != '\t') return 0;
    }
    return 1;
}

static int valid_mode(const char *s) {
    return s && (!strcmp(s, "agent") || !strcmp(s, "plan"));
}

static int valid_model(const char *s) {
    size_t n = s ? strlen(s) : 0;
    return n > 0 && n <= Q_MAX_MODEL && !has_control(s);
}

static int valid_parent_session(const char *s) {
    size_t n = s ? strlen(s) : 0;
    return n > 0 && n <= Q_MAX_PARENT && !has_control(s);
}

static int valid_task_id(const char *s) {
    size_t n = s ? strlen(s) : 0;
    if (n == 0 || n > Q_MAX_TASK_ID) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (!(isalnum(*p) || *p == '-' || *p == '_' || *p == '.' ||
              *p == ':'))
            return 0;
    }
    return 1;
}

static int valid_journal_path(const char *s) {
    size_t n = s ? strlen(s) : 0;
    if (n < 7 || n > Q_MAX_JOURNAL || has_control(s)) return 0;
    return !strcmp(s + n - 6, ".jsonl");
}

static int valid_summary_text(const char *s) {
    if (!s || strlen(s) > Q_MAX_SUMMARY) return 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '\n' || *p == '\t' || *p == '\r') continue;
        if (*p < 0x20 || *p == 0x7f) return 0;
    }
    return 1;
}

static int valid_spoken_text(const char *s) {
    return s && strlen(s) <= Q_MAX_SPOKEN && !has_control(s);
}

static int json_array_span(const char *s, size_t n) {
    if (!s || n < 2) return 0;
    while (n && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r')) {
        s++; n--;
    }
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' ||
                 s[n - 1] == '\n' || s[n - 1] == '\r'))
        n--;
    if (n < 2 || s[0] != '[' || n > Q_MAX_RESULT_ARRAY) return 0;
    const char *end = NULL;
    if (kl_json_skip(s, s + n, &end, 0) != 0) return 0;
    return end == s + n;
}

static int valid_result_json_array(const char *s) {
    return s && json_array_span(s, strlen(s));
}

// Deterministic journal path for an agent child task under the standard
// sessions directory, so session_search scope=all finds it like any chat.
// Reuses task-<id>.jsonl normally; after clearing the queue and reusing ids it
// picks a timestamped name instead of appending into an older child journal.
static char *make_child_journal(long long id, long long now) {
    char dir[PATH_MAX];
    if (slog_default_dir(dir, sizeof dir) != 0) return NULL;
    char path[Q_MAX_JOURNAL + 1];
    struct stat st;
    snprintf(path, sizeof path, "%s/task-%lld.jsonl", dir, id);
    if (stat(path, &st) == 0) {
        snprintf(path, sizeof path, "%s/task-%lld-%lld.jsonl", dir, id, now);
        if (stat(path, &st) == 0)
            snprintf(path, sizeof path, "%s/task-%lld-%lld-%ld.jsonl", dir,
                     id, now, (long)getpid());
    }
    if (strlen(path) > Q_MAX_JOURNAL) return NULL;
    return strdup(path);
}

// Mirror the syntax and limits of tool_policy_add_spec/tool_policy_add so a
// stored rule is guaranteed to load when chat receives it via --policy.
static int valid_policy_rule(const char *s) {
    if (!s || has_control(s)) return 0;
    size_t len = strlen(s);
    if (len == 0 || len >= Q_POLICY_SPEC_MAX) return 0;
    char buf[Q_POLICY_SPEC_MAX];
    memcpy(buf, s, len + 1);
    char *p = buf;
    while (*p == ' ' || *p == '\t') p++;
    size_t n = strlen(p);
    while (n > 0 && (p[n - 1] == ' ' || p[n - 1] == '\t')) p[--n] = 0;
    if (!*p) return 0;
    char *q = p;
    while (*q && *q != ' ' && *q != '\t') q++;
    if (!*q) return 0;
    *q++ = 0;
    if (strlen(p) >= Q_POLICY_TOOL_MAX) return 0;
    while (*q == ' ' || *q == '\t') q++;
    char *eff = q + strlen(q);
    while (eff > q && eff[-1] != ' ' && eff[-1] != '\t') eff--;
    if (eff == q) return 0;
    char *res_end = eff;
    while (res_end > q && (res_end[-1] == ' ' || res_end[-1] == '\t')) res_end--;
    if (res_end == q) return 0;
    char *effect = eff;
    char *space = effect;
    while (*space && *space != ' ' && *space != '\t') space++;
    *space = 0;
    *res_end = 0;
    if (strlen(q) >= Q_POLICY_RES_MAX) return 0;
    return !strcmp(effect, "allow") || !strcmp(effect, "ask") ||
           !strcmp(effect, "deny");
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

// Copy an optional raw JSON array member after checking it is exactly one
// bounded array value. The stored text is already serialized JSON.
static int get_json_array_raw(KlJsonCur obj, const char *key, int required,
                              char **out) {
    *out = NULL;
    KlJsonCur v;
    if (!kl_json_member(obj, key, &v)) return required ? -1 : 0;
    size_t n = (size_t)(v.e - v.p);
    if (!json_array_span(v.p, n)) return -1;
    char *s = malloc(n + 1);
    if (!s) return -1;
    memcpy(s, v.p, n);
    s[n] = 0;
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

static int get_bool(KlJsonCur obj, const char *key, int def, int *out) {
    KlJsonCur v;
    if (!kl_json_member(obj, key, &v)) {
        *out = def;
        return 0;
    }
    kl_json_ws(&v);
    size_t n = (size_t)(v.e - v.p);
    if (n == 4 && !memcmp(v.p, "true", 4)) { *out = 1; return 0; }
    if (n == 5 && !memcmp(v.p, "false", 5)) { *out = 0; return 0; }
    return -1;
}

static int parse_policy(KlJsonCur obj, char ***out, int *n_out) {
    *out = NULL;
    *n_out = 0;
    KlJsonCur v;
    if (!kl_json_member(obj, "policy", &v)) return 0;
    kl_json_ws(&v);
    if (v.p >= v.e || *v.p != '[') return -1;
    char **av = NULL;
    int n = 0;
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
        if (n >= Q_MAX_POLICY || !valid_policy_rule(s)) {
            free(s);
            goto fail;
        }
        char **nv = realloc(av, sizeof *av * (size_t)(n + 1));
        if (!nv) { free(s); goto fail; }
        av = nv;
        av[n++] = s;
    }
    *out = av;
    *n_out = n;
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
    char *status = NULL, *output = NULL, *error = NULL, *kind = NULL;
    long long id = 0, due = 0, attempts = 0, max_attempts = 0, timeout = 0,
              exit_code = 0, created = 0, updated = 0, last_run = 0;
    long long max_steps = Q_DEFAULT_STEPS, ctx = 0, npred = 0;
    char **argv = NULL, **policy = NULL;
    int argc = 0, npolicy = 0, allow_tools = 0, auto_approve = 0;
    char *prompt = NULL, *mode = NULL, *model = NULL;
    char *task_id = NULL, *parent = NULL, *journal = NULL;
    char *summary = NULL, *spoken = NULL, *findings = NULL, *sources = NULL;
    char *artifacts = NULL, *open_questions = NULL, *actions = NULL;
    long long started = 0, finished = 0;
    int bad = get_string(obj, "kind", 0, &kind) != 0 ||
              get_string(obj, "status", 1, &status) != 0 ||
              get_string(obj, "output", 0, &output) != 0 ||
              get_string(obj, "error", 0, &error) != 0 ||
              get_string(obj, "task_id", 0, &task_id) != 0 ||
              get_string(obj, "parent_session", 0, &parent) != 0 ||
              get_string(obj, "journal", 0, &journal) != 0 ||
              get_string(obj, "summary", 0, &summary) != 0 ||
              get_string(obj, "spoken_answer", 0, &spoken) != 0 ||
              get_json_array_raw(obj, "findings", 0, &findings) != 0 ||
              get_json_array_raw(obj, "sources", 0, &sources) != 0 ||
              get_json_array_raw(obj, "artifacts", 0, &artifacts) != 0 ||
              get_json_array_raw(obj, "open_questions", 0, &open_questions) != 0 ||
              get_json_array_raw(obj, "actions", 0, &actions) != 0 ||
              get_ll(obj, "id", 0, &id) != 0 ||
              get_ll(obj, "due", 0, &due) != 0 ||
              get_ll(obj, "attempts", 0, &attempts) != 0 ||
              get_ll(obj, "max_attempts", 0, &max_attempts) != 0 ||
              get_ll(obj, "timeout", 0, &timeout) != 0 ||
              get_sll(obj, "exit_code", 0, &exit_code) != 0 ||
              get_ll(obj, "created", 0, &created) != 0 ||
              get_ll(obj, "updated", 0, &updated) != 0 ||
              get_ll(obj, "last_run", 0, &last_run) != 0 ||
              get_ll(obj, "started", 0, &started) != 0 ||
              get_ll(obj, "finished", 0, &finished) != 0;
    int is_agent = kind && !strcmp(kind, "agent");
    if (kind && !is_agent && strcmp(kind, "argv") != 0) bad = 1;
    if (!bad && !is_agent) {
        bad = parse_argv(obj, &argv, &argc) != 0;
    } else if (!bad) {
        KlJsonCur av;
        if (kl_json_member(obj, "argv", &av)) bad = 1;
        if (!bad && get_string(obj, "prompt", 1, &prompt) != 0) bad = 1;
        if (!bad && !valid_prompt(prompt)) bad = 1;
        if (!bad && get_string(obj, "mode", 0, &mode) != 0) bad = 1;
        if (!bad && !mode) {
            mode = strdup("agent");
            if (!mode) bad = 1;
        }
        if (!bad && !valid_mode(mode)) bad = 1;
        if (!bad && (get_ll(obj, "max_steps", Q_DEFAULT_STEPS, &max_steps) != 0 ||
                     max_steps < 1 || max_steps > Q_MAX_STEPS)) bad = 1;
        if (!bad && (get_bool(obj, "allow_tools", 0, &allow_tools) != 0 ||
                     get_bool(obj, "auto", 0, &auto_approve) != 0)) bad = 1;
        if (!bad && get_string(obj, "model", 0, &model) != 0) bad = 1;
        if (!bad && model && !valid_model(model)) bad = 1;
        if (!bad && (get_ll(obj, "ctx", 0, &ctx) != 0 || ctx > Q_MAX_TOK_LIMIT ||
                     get_ll(obj, "npred", 0, &npred) != 0 ||
                     npred > Q_MAX_TOK_LIMIT)) bad = 1;
        if (!bad && parse_policy(obj, &policy, &npolicy) != 0) bad = 1;
    }
    if (!output) output = strdup("");
    if (!error) error = strdup("");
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
            !valid_output(output) || !valid_error(error) ||
            started < 0 || finished < 0 ||
            (finished > 0 && started > 0 && finished < started))
            bad = 1;
        if (task_id && !valid_task_id(task_id)) bad = 1;
        if (parent && !valid_parent_session(parent)) bad = 1;
        if (journal && !valid_journal_path(journal)) bad = 1;
        if (summary && !valid_summary_text(summary)) bad = 1;
        if (spoken && !valid_spoken_text(spoken)) bad = 1;
        if (findings && !valid_result_json_array(findings)) bad = 1;
        if (sources && !valid_result_json_array(sources)) bad = 1;
        if (artifacts && !valid_result_json_array(artifacts)) bad = 1;
        if (open_questions && !valid_result_json_array(open_questions)) bad = 1;
        if (actions && !valid_result_json_array(actions)) bad = 1;
        if (is_agent && (!prompt || !mode)) bad = 1;
        if (!is_agent && (!argv || argc < 1)) bad = 1;
    }
    if (bad || id < 1 || id > Q_MAX_ID) {
        free(status); free(output); free(error); free(kind);
        free(prompt); free(mode); free(model);
        free(task_id); free(parent); free(journal);
        free(summary); free(spoken); free(findings); free(sources);
        free(artifacts); free(open_questions); free(actions);
        if (argv) {
            for (int i = 0; i < argc; i++) free(argv[i]);
            free(argv);
        }
        if (policy) {
            for (int i = 0; i < npolicy; i++) free(policy[i]);
            free(policy);
        }
        return -1;
    }
    free(kind);
    t->id = id;
    t->agent = is_agent;
    t->argv = argv;
    t->argc = argc;
    t->prompt = prompt;
    t->mode = mode;
    t->max_steps = (int)max_steps;
    t->policy = policy;
    t->npolicy = npolicy;
    t->allow_tools = allow_tools;
    t->auto_approve = auto_approve;
    t->model = model;
    t->ctx = (int)ctx;
    t->npred = (int)npred;
    t->task_id = task_id;
    t->parent_session = parent;
    t->journal = journal;
    t->started = started;
    t->finished = finished;
    t->summary = summary;
    t->spoken_answer = spoken;
    t->findings = findings;
    t->sources = sources;
    t->artifacts = artifacts;
    t->open_questions = open_questions;
    t->actions = actions;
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
    if (t->policy) {
        for (int i = 0; i < t->npolicy; i++) free(t->policy[i]);
        free(t->policy);
    }
    free(t->prompt);
    free(t->mode);
    free(t->model);
    free(t->task_id);
    free(t->parent_session);
    free(t->journal);
    free(t->summary);
    free(t->spoken_answer);
    free(t->findings);
    free(t->sources);
    free(t->artifacts);
    free(t->open_questions);
    free(t->actions);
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

static int json_array_or_empty(KlBuf *b, const char *s) {
    return kl_buf_s(b, s && *s ? s : "[]");
}

static int task_json(KlBuf *b, const QueueTask *t) {
    if (kl_buf_addf(b, "{\"id\":%lld", t->id) != 0) return -1;
    if (t->agent) {
        if (kl_buf_s(b, ",\"kind\":\"agent\",\"prompt\":") != 0 ||
            kl_json_quote(b, t->prompt ? t->prompt : "") != 0 ||
            kl_buf_s(b, ",\"mode\":") != 0 ||
            kl_json_quote(b, t->mode ? t->mode : "agent") != 0 ||
            kl_buf_addf(b, ",\"max_steps\":%d,\"policy\":[",
                        t->max_steps) != 0)
            return -1;
        for (int i = 0; i < t->npolicy; i++) {
            if (i && kl_buf_c(b, ',') != 0) return -1;
            if (kl_json_quote(b, t->policy[i]) != 0) return -1;
        }
        if (kl_buf_addf(b, "],\"allow_tools\":%s,\"auto\":%s",
                        t->allow_tools ? "true" : "false",
                        t->auto_approve ? "true" : "false") != 0)
            return -1;
        if (t->model && *t->model &&
            (kl_buf_s(b, ",\"model\":") != 0 ||
             kl_json_quote(b, t->model) != 0))
            return -1;
        if (t->ctx > 0 && kl_buf_addf(b, ",\"ctx\":%d", t->ctx) != 0)
            return -1;
        if (t->npred > 0 && kl_buf_addf(b, ",\"npred\":%d", t->npred) != 0)
            return -1;
    } else {
        if (kl_buf_s(b, ",\"argv\":[") != 0) return -1;
        for (int i = 0; i < t->argc; i++) {
            if (i && kl_buf_c(b, ',') != 0) return -1;
            if (kl_json_quote(b, t->argv[i]) != 0) return -1;
        }
        if (kl_buf_c(b, ']') != 0) return -1;
    }
    if (kl_buf_addf(b, ",\"due\":%lld", t->due) != 0 ||
        kl_buf_addf(b, ",\"attempts\":%d,\"max_attempts\":%d,"
                       "\"timeout\":%lld,\"status\":",
                    t->attempts, t->max_attempts, t->timeout) != 0 ||
        kl_json_quote(b, status_of(t)) != 0 ||
        kl_buf_addf(b, ",\"exit_code\":%d,\"output\":", t->exit_code) != 0 ||
        kl_json_quote(b, t->output ? t->output : "") != 0 ||
        kl_buf_s(b, ",\"error\":") != 0 ||
        kl_json_quote(b, t->error ? t->error : "") != 0 ||
        kl_buf_addf(b, ",\"created\":%lld,\"updated\":%lld,"
                       "\"last_run\":%lld",
                    t->created, t->updated, t->last_run) != 0)
        return -1;
    if (t->task_id && *t->task_id &&
        (kl_buf_s(b, ",\"task_id\":") != 0 ||
         kl_json_quote(b, t->task_id) != 0))
        return -1;
    if (t->parent_session && *t->parent_session &&
        (kl_buf_s(b, ",\"parent_session\":") != 0 ||
         kl_json_quote(b, t->parent_session) != 0))
        return -1;
    if (t->journal && *t->journal &&
        (kl_buf_s(b, ",\"journal\":") != 0 ||
         kl_json_quote(b, t->journal) != 0))
        return -1;
    if (kl_buf_addf(b, ",\"started\":%lld,\"finished\":%lld",
                    t->started, t->finished) != 0)
        return -1;
    if (t->agent) {
        if (kl_buf_s(b, ",\"summary\":") != 0 ||
            kl_json_quote(b, t->summary ? t->summary : "") != 0 ||
            kl_buf_s(b, ",\"spoken_answer\":") != 0 ||
            kl_json_quote(b, t->spoken_answer ? t->spoken_answer : "") != 0 ||
            kl_buf_s(b, ",\"findings\":") != 0 ||
            json_array_or_empty(b, t->findings) != 0 ||
            kl_buf_s(b, ",\"sources\":") != 0 ||
            json_array_or_empty(b, t->sources) != 0 ||
            kl_buf_s(b, ",\"artifacts\":") != 0 ||
            json_array_or_empty(b, t->artifacts) != 0 ||
            kl_buf_s(b, ",\"open_questions\":") != 0 ||
            json_array_or_empty(b, t->open_questions) != 0 ||
            kl_buf_s(b, ",\"actions\":") != 0 ||
            json_array_or_empty(b, t->actions) != 0)
            return -1;
    }
    if (kl_buf_c(b, '}') != 0) return -1;
    return 0;
}

// Session id of a child journal: basename without the .jsonl suffix.
static char *journal_session_id(const char *journal, const char *task_id) {
    if (!journal || !*journal) return strdup(task_id ? task_id : "");
    const char *base = strrchr(journal, '/');
    base = base ? base + 1 : journal;
    size_t n = strlen(base);
    if (n > 6 && !strcmp(base + n - 6, ".jsonl")) n -= 6;
    char *id = malloc(n + 1);
    if (!id) return NULL;
    memcpy(id, base, n);
    id[n] = 0;
    return id;
}

// Resolve a parent_session value recorded on a task: an explicit journal path
// (with '/' or ~), or a session id under the standard sessions directory.
static char *resolve_parent_journal(const char *parent) {
    if (!parent || !*parent) return NULL;
    if (parent[0] == '~' && (parent[1] == '/' || parent[1] == 0)) {
        const char *home = getenv("HOME");
        if (!home || !*home) return NULL;
        return kl_asprintf("%s%s", home, parent + 1);
    }
    if (strchr(parent, '/')) return strdup(parent);
    char dir[PATH_MAX];
    if (slog_default_dir(dir, sizeof dir) != 0) return NULL;
    char id[512];
    snprintf(id, sizeof id, "%s", parent);
    size_t l = strlen(id);
    if (l > 6 && !strcmp(id + l - 6, ".jsonl")) id[l - 6] = 0;
    if (!id[0]) return NULL;
    return kl_asprintf("%s/%s.jsonl", dir, id);
}

// Compact structured result record appended to the parent journal as role
// "task_result". The full child transcript stays in its own journal and only
// the summary/envelope travels to the parent.
static char *task_result_json(const QueueTask *t) {
    if (!t) return NULL;
    char *child = journal_session_id(t->journal, t->task_id);
    if (!child) return NULL;
    KlBuf b = {0};
    int bad = kl_buf_s(&b, "{\"type\":\"task_result\",\"task_id\":") != 0 ||
              kl_json_quote(&b, t->task_id ? t->task_id : "") != 0 ||
              kl_buf_addf(&b, ",\"queue_id\":%lld,\"status\":", t->id) != 0 ||
              kl_json_quote(&b, status_of(t)) != 0 ||
              kl_buf_s(&b, ",\"child_session\":") != 0 ||
              kl_json_quote(&b, child) != 0 ||
              kl_buf_s(&b, ",\"journal\":") != 0 ||
              kl_json_quote(&b, t->journal ? t->journal : "") != 0 ||
              kl_buf_s(&b, ",\"parent_session\":") != 0 ||
              kl_json_quote(&b, t->parent_session ? t->parent_session : "") != 0 ||
              kl_buf_addf(&b, ",\"started\":%lld,\"finished\":%lld,"
                              "\"updated\":%lld,\"attempts\":%d,"
                              "\"max_attempts\":%d,\"exit_code\":%d,"
                              "\"error\":",
                          t->started, t->finished, t->updated, t->attempts,
                          t->max_attempts, t->exit_code) != 0 ||
              kl_json_quote(&b, t->error ? t->error : "") != 0 ||
              kl_buf_s(&b, ",\"summary\":") != 0 ||
              kl_json_quote(&b, t->summary ? t->summary : "") != 0 ||
              kl_buf_s(&b, ",\"spoken_answer\":") != 0 ||
              kl_json_quote(&b, t->spoken_answer ? t->spoken_answer : "") != 0 ||
              kl_buf_s(&b, ",\"findings\":") != 0 ||
              json_array_or_empty(&b, t->findings) != 0 ||
              kl_buf_s(&b, ",\"sources\":") != 0 ||
              json_array_or_empty(&b, t->sources) != 0 ||
              kl_buf_s(&b, ",\"artifacts\":") != 0 ||
              json_array_or_empty(&b, t->artifacts) != 0 ||
              kl_buf_s(&b, ",\"open_questions\":") != 0 ||
              json_array_or_empty(&b, t->open_questions) != 0 ||
              kl_buf_s(&b, ",\"actions\":") != 0 ||
              json_array_or_empty(&b, t->actions) != 0 ||
              kl_buf_c(&b, '}') != 0;
    free(child);
    if (bad) {
        kl_buf_free(&b);
        return NULL;
    }
    return b.p;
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

typedef struct {
    char *buf;
    long long cap;
    size_t len, head;
    long long total;
} CatchRing;

static int ring_init(CatchRing *r, long long cap) {
    memset(r, 0, sizeof *r);
    if (cap < 1) cap = 1;
    r->buf = malloc((size_t)cap);
    if (!r->buf) return -1;
    r->cap = cap;
    return 0;
}

static void ring_free(CatchRing *r) {
    free(r->buf);
    memset(r, 0, sizeof *r);
}

static void ring_push(CatchRing *r, unsigned char c) {
    if (c == '\r' || c < 0x20) {
        if (c != '\n' && c != '\t') c = ' ';
    } else if (c == 0x7f) {
        c = ' ';
    }
    size_t cap = (size_t)r->cap;
    if (r->len < cap) {
        r->buf[(r->head + r->len) % cap] = (char)c;
        r->len++;
    } else {
        r->buf[r->head] = (char)c;
        r->head = (r->head + 1) % cap;
    }
    r->total++;
}

static char *ring_build(const CatchRing *r) {
    KlBuf b = {0};
    if (r->total > r->cap && kl_buf_s(&b, Q_MARKER) != 0) goto oom;
    size_t cap = (size_t)r->cap;
    for (size_t i = 0; i < r->len; i++) {
        if (kl_buf_c(&b, r->buf[(r->head + i) % cap]) != 0) goto oom;
    }
    if (!b.p) return strdup("");
    return b.p;
oom:
    kl_buf_free(&b);
    return NULL;
}

// Read everything currently available from *fdp into r. Closes *fdp on EOF.
// Non-blocking fds return once EAGAIN is reached; returns 1 on EOF/closed.
static int drain_fd(int *fdp, CatchRing *r) {
    if (*fdp < 0) return 1;
    for (;;) {
        char chunk[4096];
        ssize_t n = read(*fdp, chunk, sizeof chunk);
        if (n > 0) {
            for (ssize_t i = 0; i < n; i++)
                ring_push(r, (unsigned char)chunk[i]);
            continue;
        }
        if (n == 0) {
            close(*fdp);
            *fdp = -1;
            return 1;
        }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
        close(*fdp);
        *fdp = -1;
        return 1;
    }
}

// Execute argv without a shell. When split is set, stderr is captured into a
// separate ring and returned via stderr_out instead of being merged with
// stdout. Returns 0 with *exit_code and *output/*error allocated, or -1 with
// *error (and possibly *output) set for an internal setup failure.
static int q_exec_impl(char *const *argv, long long timeout_s, int split,
                       long long out_cap, long long err_cap, int *exit_code,
                       char **output, char **stderr_out, char **error,
                       int *interrupted) {
    *output = NULL;
    if (stderr_out) *stderr_out = NULL;
    *error = NULL;
    *exit_code = 127;
    if (interrupted) *interrupted = 0;
    int outp[2] = { -1, -1 }, errp[2] = { -1, -1 },
        datap[2] = { -1, -1 };
    CatchRing ro = {0}, re = {0};
    int rings = 0;
    if (ring_init(&ro, out_cap) != 0)
        goto oom;
    rings = 1;
    if (split) {
        if (ring_init(&re, err_cap) != 0) goto oom;
    }
    if (pipe(outp) != 0) {
        *error = kl_asprintf("pipe failed: %s", strerror(errno));
        goto fail;
    }
    if (pipe(errp) != 0) {
        *error = kl_asprintf("pipe failed: %s", strerror(errno));
        goto fail;
    }
    if (split && pipe(datap) != 0) {
        *error = kl_asprintf("pipe failed: %s", strerror(errno));
        goto fail;
    }
    for (int i = 0; i < 2; i++) {
        fcntl(outp[i], F_SETFD, FD_CLOEXEC);
        fcntl(errp[i], F_SETFD, FD_CLOEXEC);
        if (split) fcntl(datap[i], F_SETFD, FD_CLOEXEC);
    }
    pid_t pid = fork();
    if (pid < 0) {
        *error = kl_asprintf("fork failed: %s", strerror(errno));
        goto fail;
    }
    if (pid == 0) {
        setpgid(0, 0);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > STDERR_FILENO) close(dn);
        }
        dup2(outp[1], STDOUT_FILENO);
        if (split) dup2(datap[1], STDERR_FILENO);
        else dup2(outp[1], STDERR_FILENO);
        close(outp[0]);
        close(outp[1]);
        close(errp[0]);
        if (split) {
            close(datap[0]);
            close(datap[1]);
        }
        execvp(argv[0], argv);
        int e = errno;
        ssize_t w = write(errp[1], &e, sizeof e);
        (void)w;
        _exit(127);
    }
    setpgid(pid, pid);
    close(outp[1]);
    close(errp[1]);
    if (split) close(datap[1]);
    int outfd = outp[0], errfd = split ? datap[0] : -1;
    int fl = fcntl(outfd, F_GETFL, 0);
    if (fl >= 0) fcntl(outfd, F_SETFL, fl | O_NONBLOCK);
    if (errfd >= 0) {
        fl = fcntl(errfd, F_GETFL, 0);
        if (fl >= 0) fcntl(errfd, F_SETFL, fl | O_NONBLOCK);
    }

    long long deadline = kl_mono_ms() + timeout_s * 1000;
    int status = 0, done = 0, timed_out = 0, cancelled = 0;
    for (;;) {
        drain_fd(&outfd, &ro);
        if (errfd >= 0) drain_fd(&errfd, &re);
        pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid) { done = 1; break; }
        if (w < 0 && errno != EINTR) { done = 1; break; }
        if (g_q_cancel_flag && *g_q_cancel_flag) { cancelled = 1; break; }
        if (kl_mono_ms() >= deadline) { timed_out = 1; break; }
        long long rem = deadline - kl_mono_ms();
        if (rem > 50) rem = 50;
        if (rem < 1) rem = 1;
        struct pollfd pfds[2];
        int nf = 0;
        if (outfd >= 0) {
            pfds[nf].fd = outfd;
            pfds[nf].events = POLLIN;
            pfds[nf].revents = 0;
            nf++;
        }
        if (errfd >= 0) {
            pfds[nf].fd = errfd;
            pfds[nf].events = POLLIN;
            pfds[nf].revents = 0;
            nf++;
        }
        poll(nf ? pfds : NULL, (nfds_t)nf, (int)rem);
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
    drain_fd(&outfd, &ro);
    if (errfd >= 0) drain_fd(&errfd, &re);
    int exec_errno = 0;
    ssize_t en;
    do en = read(errp[0], &exec_errno, sizeof exec_errno);
    while (en < 0 && errno == EINTR);
    if (en != (ssize_t)sizeof exec_errno) exec_errno = 0;
    if (outfd >= 0) close(outfd);
    if (errfd >= 0) close(errfd);
    close(errp[0]);

    char *ob = ring_build(&ro);
    char *eb = split ? ring_build(&re) : NULL;
    if (!ob || (split && !eb)) {
        free(ob);
        free(eb);
        goto oom;
    }
    if (split && stderr_out && eb) {
        *stderr_out = eb;
        eb = NULL;
    }
    free(eb);
    *output = ob;

    if (interrupted) *interrupted = cancelled;
    if (exec_errno > 0) {
        *exit_code = 127;
        *error = kl_asprintf("exec failed: %s", strerror(exec_errno));
    } else if (cancelled) {
        if (WIFSIGNALED(status)) *exit_code = -WTERMSIG(status);
        else *exit_code = 143;
        *error = strdup("interrupted");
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
    if (rings) ring_free(&ro);
    if (split) ring_free(&re);
    if (!*error) {
        free(*output);
        *output = NULL;
        if (stderr_out) { free(*stderr_out); *stderr_out = NULL; }
        return -1;
    }
    return 0;
oom:
    if (rings) ring_free(&ro);
    if (split) ring_free(&re);
    if (outp[0] >= 0) close(outp[0]);
    if (outp[1] >= 0) close(outp[1]);
    if (errp[0] >= 0) close(errp[0]);
    if (errp[1] >= 0) close(errp[1]);
    if (datap[0] >= 0) close(datap[0]);
    if (datap[1] >= 0) close(datap[1]);
    free(*output);
    *output = NULL;
    if (stderr_out) { free(*stderr_out); *stderr_out = NULL; }
    free(*error);
    *error = strdup("ERROR: out of memory.");
    return -1;
fail:
    if (rings) ring_free(&ro);
    if (split) ring_free(&re);
    if (outp[0] >= 0) close(outp[0]);
    if (outp[1] >= 0) close(outp[1]);
    if (errp[0] >= 0) close(errp[0]);
    if (errp[1] >= 0) close(errp[1]);
    if (datap[0] >= 0) close(datap[0]);
    if (datap[1] >= 0) close(datap[1]);
    free(*output);
    *output = NULL;
    if (stderr_out) { free(*stderr_out); *stderr_out = NULL; }
    return *error ? 0 : -1;
}

static int q_exec(char *const *argv, long long timeout_s, int *exit_code,
                  char **output, char **error, int *interrupted) {
    return q_exec_impl(argv, timeout_s, 0, Q_TAIL_CAP, 0, exit_code, output,
                       NULL, error, interrupted);
}

static char *sanitize_error_text(const char *s) {
    char *out = malloc(Q_MAX_ERROR);
    if (!out) return NULL;
    size_t n = 0;
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s;
             *p && n + 1 < Q_MAX_ERROR; p++) {
            unsigned char c = *p;
            if (c < 0x20 || c == 0x7f) c = ' ';
            out[n++] = (char)c;
        }
    }
    while (n > 0 && out[n - 1] == ' ') n--;
    out[n] = 0;
    return out;
}

static char *sanitize_output_text(const char *s) {
    size_t len = s ? strlen(s) : 0;
    int trunc = len > Q_TAIL_CAP;
    size_t keep = trunc ? Q_TAIL_CAP : len;
    size_t off = trunc ? Q_MARKER_LEN : 0;
    char *out = malloc(keep + off + 1);
    if (!out) return NULL;
    if (trunc) memcpy(out, Q_MARKER, Q_MARKER_LEN);
    const char *src = s ? s + (len - keep) : "";
    for (size_t i = 0; i < keep; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '\r' || c < 0x20) {
            if (c != '\n' && c != '\t') c = ' ';
        } else if (c == 0x7f) {
            c = ' ';
        }
        out[off + i] = (char)c;
    }
    out[off + keep] = 0;
    return out;
}

typedef struct {
    char *summary;
    char *spoken_answer;
    char *findings;
    char *sources;
    char *artifacts;
    char *open_questions;
    char *actions;
} AgentResult;

static void agent_result_free(AgentResult *r) {
    if (!r) return;
    free(r->summary);
    free(r->spoken_answer);
    free(r->findings);
    free(r->sources);
    free(r->artifacts);
    free(r->open_questions);
    free(r->actions);
    memset(r, 0, sizeof *r);
}

static int agent_result_ensure(AgentResult *r) {
    if (!r->summary) r->summary = strdup("");
    if (!r->spoken_answer) r->spoken_answer = strdup("");
    if (!r->findings) r->findings = strdup("[]");
    if (!r->sources) r->sources = strdup("[]");
    if (!r->artifacts) r->artifacts = strdup("[]");
    if (!r->open_questions) r->open_questions = strdup("[]");
    if (!r->actions) r->actions = strdup("[]");
    return r->summary && r->spoken_answer && r->findings && r->sources &&
           r->artifacts && r->open_questions && r->actions ? 0 : -1;
}

// One-line result text for summaries/voice: control characters become single
// spaces and the byte length is capped at a UTF-8 boundary.
static char *sanitize_result_text(const char *s, size_t max) {
    if (!s) s = "";
    char *out = malloc(max + 1);
    if (!out) return NULL;
    size_t n = 0;
    int sep = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        if (c < 0x20 || c == 0x7f) {
            if (n > 0) sep = 1;
            continue;
        }
        if (sep && n + 1 < max) out[n++] = ' ';
        sep = 0;
        if (n >= max) break;
        out[n++] = (char)c;
    }
    while (n && out[n - 1] == ' ') n--;
    out[n] = 0;
    if (n == max && n > 0) {
        size_t k = n;
        while (k > 0 && ((unsigned char)out[k - 1] & 0xC0) == 0x80) k--;
        if (k > 0) {
            unsigned char lead = (unsigned char)out[k - 1];
            size_t need = lead < 0x80 ? 1 : (lead & 0xE0) == 0xC0 ? 2
                        : (lead & 0xF0) == 0xE0 ? 3
                        : (lead & 0xF8) == 0xF0 ? 4 : 1;
            if (n - (k - 1) < need) {
                out[k - 1] = 0;
                n = k - 1;
            }
        }
    }
    return out;
}

// Parse the single JSON response document printed by headless chat. Result
// envelope fields are optional so older chat binaries and plain responses
// still work; malformed optional fields are ignored rather than failing the
// task. Bounded arrays are stored as already-serialized JSON.
static int parse_agent_response(const char *s, int *doc_exit, char **answer,
                                char **doc_error, AgentResult *result) {
    if (result) memset(result, 0, sizeof *result);
    *answer = NULL;
    *doc_error = NULL;
    *doc_exit = 0;
    if (!s) return -1;
    const char *p = s, *end = s + strlen(s);
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
        p++;
    while (end > p && (end[-1] == ' ' || end[-1] == '\t' ||
                       end[-1] == '\n' || end[-1] == '\r'))
        end--;
    if (p >= end || *p != '{') return -1;
    const char *e2 = NULL;
    if (kl_json_skip(p, end, &e2, 0) != 0 || e2 != end) return -1;
    KlJsonCur obj = { p, end }, v;
    if (!kl_json_member(obj, "type", &v)) return -1;
    char *type = kl_json_str(&v);
    if (!type || strcmp(type, "response") != 0) { free(type); return -1; }
    free(type);
    if (kl_json_member(obj, "answer", &v)) {
        kl_json_ws(&v);
        if (v.p >= v.e || *v.p != '"') return -1;
        *answer = kl_json_str(&v);
        if (!*answer) return -1;
    } else {
        *answer = strdup("");
        if (!*answer) return -1;
    }
    if (kl_json_member(obj, "error", &v)) {
        kl_json_ws(&v);
        size_t n = (size_t)(v.e - v.p);
        if (n == 4 && !memcmp(v.p, "null", 4)) {
            *doc_error = strdup("");
        } else if (n >= 2 && *v.p == '"') {
            *doc_error = kl_json_str(&v);
        } else {
            free(*answer);
            *answer = NULL;
            return -1;
        }
        if (!*doc_error) {
            free(*answer);
            *answer = NULL;
            return -1;
        }
    } else {
        *doc_error = strdup("");
        if (!*doc_error) {
            free(*answer);
            *answer = NULL;
            return -1;
        }
    }
    if (kl_json_member(obj, "exit_code", &v)) {
        long long ec = 0;
        if (json_signed_ll(v, &ec) != 0 || ec < 0 || ec > 255) {
            free(*answer);
            free(*doc_error);
            *answer = *doc_error = NULL;
            return -1;
        }
        *doc_exit = (int)ec;
    }
    if (result) {
        if (get_string(obj, "summary", 0, &result->summary) != 0)
            result->summary = NULL;
        if (get_string(obj, "spoken_answer", 0, &result->spoken_answer) != 0)
            result->spoken_answer = NULL;
        if (get_json_array_raw(obj, "findings", 0, &result->findings) != 0)
            result->findings = NULL;
        if (get_json_array_raw(obj, "sources", 0, &result->sources) != 0)
            result->sources = NULL;
        if (get_json_array_raw(obj, "artifacts", 0, &result->artifacts) != 0)
            result->artifacts = NULL;
        if (get_json_array_raw(obj, "open_questions", 0,
                               &result->open_questions) != 0)
            result->open_questions = NULL;
        if (get_json_array_raw(obj, "actions", 0, &result->actions) != 0)
            result->actions = NULL;
    }
    return 0;
}

// Execute one background agent task through the sibling `chat` binary in
// headless JSON mode. The stored output is the final answer (or captured raw
// output on failure); the stored error is the JSON error or a concrete
// exec/timeout/parse failure.
static int q_exec_agent(char *const *argv, long long timeout_s,
                        int *exit_code, char **output, char **error,
                        int *interrupted, AgentResult *result) {
    *output = NULL;
    *error = NULL;
    *exit_code = 127;
    if (interrupted) *interrupted = 0;
    if (result) memset(result, 0, sizeof *result);
    int child_exit = 127;
    char *child_err = NULL, *stdout_tail = NULL, *stderr_tail = NULL;
    int rc = q_exec_impl(argv, timeout_s, 1, Q_AGENT_CAPTURE, Q_MAX_OUTPUT,
                         &child_exit, &stdout_tail, &stderr_tail, &child_err,
                         interrupted);
    if (rc != 0) {
        *error = child_err ? child_err : strdup("ERROR: out of memory.");
        child_err = NULL;
        free(stdout_tail);
        free(stderr_tail);
        return *error ? -1 : -1;
    }
    int doc_exit = 0;
    char *answer = NULL, *doc_err = NULL;
    int parsed = parse_agent_response(stdout_tail, &doc_exit, &answer,
                                      &doc_err, result) == 0;
    int effective = child_exit;
    if (parsed && doc_exit > 0 && effective == 0) effective = doc_exit;
    int success = parsed && child_exit == 0 && doc_exit == 0 &&
                  (!doc_err || !*doc_err) && (!child_err || !*child_err);
    if (!success && effective == 0) effective = 1;
    char *emsg = NULL;
    if (!success) {
        if (parsed && doc_err && *doc_err) {
            emsg = strdup(doc_err);
        } else if (child_err && *child_err) {
            emsg = strdup(child_err);
        } else if (!parsed) {
            emsg = strdup("agent returned invalid JSON");
        } else if (effective != 0) {
            emsg = kl_asprintf("exited with status %d", effective);
        } else {
            emsg = strdup("agent failed");
        }
    }
    char *src = success ? strdup("") : emsg;
    emsg = NULL;
    char *err_txt = src ? sanitize_error_text(src) : NULL;
    free(src);
    if (!success && err_txt && !*err_txt) {
        free(err_txt);
        err_txt = strdup("agent task failed");
    }
    const char *dbg = "";
    if (success) dbg = answer ? answer : "";
    else if (stdout_tail && *stdout_tail) dbg = stdout_tail;
    else if (stderr_tail && *stderr_tail) dbg = stderr_tail;
    else if (answer) dbg = answer;
    char *out_txt = err_txt ? sanitize_output_text(dbg) : NULL;
    if (result) {
        char *sum = sanitize_result_text(result->summary, Q_MAX_SUMMARY);
        char *spoken = sanitize_result_text(result->spoken_answer,
                                            Q_MAX_SPOKEN);
        free(result->summary);
        result->summary = sum;
        free(result->spoken_answer);
        result->spoken_answer = spoken;
        if (parsed) {
            if ((!result->summary || !*result->summary)) {
                const char *src = result->spoken_answer &&
                                          *result->spoken_answer
                                      ? result->spoken_answer
                                      : (answer ? answer : "");
                free(result->summary);
                result->summary = sanitize_result_text(src, Q_MAX_SUMMARY);
            }
            if ((!result->spoken_answer || !*result->spoken_answer)) {
                const char *src = result->summary && *result->summary
                                      ? result->summary
                                      : (answer ? answer : "");
                free(result->spoken_answer);
                result->spoken_answer = sanitize_result_text(src, 480);
            }
        } else {
            if (!result->summary) result->summary = strdup("");
            if (!result->spoken_answer) result->spoken_answer = strdup("");
        }
        if (!result->findings) result->findings = strdup("[]");
        if (!result->sources) result->sources = strdup("[]");
        if (!result->artifacts) result->artifacts = strdup("[]");
        if (!result->open_questions) result->open_questions = strdup("[]");
        if (!result->actions) result->actions = strdup("[]");
    }
    free(answer);
    free(doc_err);
    free(child_err);
    free(stdout_tail);
    free(stderr_tail);
    if (!out_txt || !err_txt) {
        free(out_txt);
        free(err_txt);
        *error = strdup("ERROR: out of memory.");
        return *error ? -1 : -1;
    }
    *exit_code = effective;
    *output = out_txt;
    *error = err_txt;
    return 0;
}

// Locate the headless chat frontend used to run background agent tasks:
// KEPLER_CHAT_BIN override (tests, custom installs), then `chat` next to the
// current executable, then PATH lookup via execvp.
static char *resolve_chat_bin(void) {
    const char *env = getenv("KEPLER_CHAT_BIN");
    if (env && *env) return strdup(env);
    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            char *cand = kl_asprintf("%s/chat", exe);
            if (cand && access(cand, X_OK) == 0) return cand;
            free(cand);
        }
    }
    return strdup("chat");
}

static int av_add(char ***av, int *n, int *cap, char *s) {
    if (!s) return -1;
    if (*n + 1 >= *cap) {
        int nc = *cap ? *cap * 2 : 24;
        char **nv = realloc(*av, sizeof *nv * (size_t)nc);
        if (!nv) { free(s); return -1; }
        *av = nv;
        *cap = nc;
    }
    (*av)[(*n)++] = s;
    (*av)[*n] = NULL;
    return 0;
}

static char **build_agent_argv(const QueueTask *t, int *out_n) {
    char **av = NULL;
    int n = 0, cap = 0;
    char *bin = resolve_chat_bin();
    if (!bin) return NULL;
    if (av_add(&av, &n, &cap, bin) != 0) goto fail;
    if (av_add(&av, &n, &cap, strdup("--mode")) != 0 ||
        av_add(&av, &n, &cap, strdup(t->mode ? t->mode : "agent")) != 0 ||
        av_add(&av, &n, &cap, strdup("--max-steps")) != 0 ||
        av_add(&av, &n, &cap, kl_asprintf("%d", t->max_steps)) != 0)
        goto fail;
    for (int i = 0; i < t->npolicy; i++) {
        if (av_add(&av, &n, &cap, strdup("--policy")) != 0 ||
            av_add(&av, &n, &cap, strdup(t->policy[i])) != 0)
            goto fail;
    }
    if (t->allow_tools &&
        av_add(&av, &n, &cap, strdup("--allow-tools")) != 0)
        goto fail;
    if (t->auto_approve && av_add(&av, &n, &cap, strdup("--auto")) != 0)
        goto fail;
    if (t->model && *t->model) {
        if (av_add(&av, &n, &cap, strdup("--model")) != 0 ||
            av_add(&av, &n, &cap, strdup(t->model)) != 0)
            goto fail;
    }
    if (t->ctx > 0) {
        if (av_add(&av, &n, &cap, strdup("--ctx")) != 0 ||
            av_add(&av, &n, &cap, kl_asprintf("%d", t->ctx)) != 0)
            goto fail;
    }
    if (t->npred > 0) {
        if (av_add(&av, &n, &cap, strdup("-n")) != 0 ||
            av_add(&av, &n, &cap, kl_asprintf("%d", t->npred)) != 0)
            goto fail;
    }
    if (t->journal && *t->journal) {
        if (av_add(&av, &n, &cap, strdup("--session-journal")) != 0 ||
            av_add(&av, &n, &cap, strdup(t->journal)) != 0)
            goto fail;
    }
    if (av_add(&av, &n, &cap, strdup("--format")) != 0 ||
        av_add(&av, &n, &cap, strdup("json")) != 0 ||
        av_add(&av, &n, &cap, strdup("-p")) != 0 ||
        av_add(&av, &n, &cap, strdup(t->prompt ? t->prompt : "")) != 0)
        goto fail;
    *out_n = n;
    return av;
fail:
    if (av) {
        for (int i = 0; i < n; i++) free(av[i]);
        free(av);
    }
    return NULL;
}

// ---- public API ------------------------------------------------------------

// Insert a prepared task (argv or agent fields populated) into the store.
// Takes ownership of *t and frees it on failure.
static int queue_insert_task(QueueTask *t, long long due, int max_attempts,
                             long long timeout, long long now,
                             long long *id_out, int json, char **out,
                             char **err) {
    if (id_out) *id_out = 0;
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0) {
        task_free(t);
        return q_err(err, "ERROR: invalid current time.");
    }
    if (max_attempts < 1 || max_attempts > Q_MAX_ATTEMPTS) {
        task_free(t);
        return q_err(err, "ERROR: max attempts must be between 1 and %d.",
                     Q_MAX_ATTEMPTS);
    }
    if (timeout < 1 || timeout > Q_MAX_TIMEOUT) {
        task_free(t);
        return q_err(err, "ERROR: task timeout must be between 1 and %lld "
                          "seconds.", Q_MAX_TIMEOUT);
    }
    if (due <= 0) {
        task_free(t);
        return q_err(err, "ERROR: task time must be a positive Unix "
                          "timestamp.");
    }
    if (due > now && due - now > Q_MAX_DUE) {
        task_free(t);
        return q_err(err, "ERROR: task time is too far in the future "
                          "(limit 10 years).");
    }
    char *dir = queue_dir();
    if (!dir) {
        task_free(t);
        return q_err(err, "ERROR: cannot locate queue directory "
                          "(set HOME, XDG_DATA_HOME or KEPLER_QUEUE_DIR).");
    }
    int lock = q_lock_store(dir, err);
    if (lock < 0) {
        free(dir);
        task_free(t);
        return -1;
    }
    TaskList list;
    int rc = -1;
    if (load_tasks(dir, &list, err) != 0) {
        close(lock);
        free(dir);
        task_free(t);
        return -1;
    }
    if (list.n >= Q_MAX_TASKS) {
        q_err(err, "ERROR: queue is full (limit %d tasks); cancel or clear "
                   "finished tasks first.", Q_MAX_TASKS);
        goto done_not_pushed;
    }
    long long maxid = 0;
    for (int i = 0; i < list.n; i++)
        if (list.v[i].id > maxid) maxid = list.v[i].id;
    if (maxid >= Q_MAX_ID) {
        q_err(err, "ERROR: queue id space is exhausted.");
        goto done_not_pushed;
    }
    t->id = maxid + 1;
    if (t->agent && (!t->task_id || !*t->task_id)) {
        free(t->task_id);
        t->task_id = kl_asprintf("task-%lld", t->id);
        if (!t->task_id) {
            q_err(err, "ERROR: out of memory.");
            goto done_not_pushed;
        }
    }
    if (t->agent && (!t->journal || !*t->journal)) {
        free(t->journal);
        t->journal = make_child_journal(t->id, now);
    }
    t->due = due;
    t->attempts = 0;
    t->max_attempts = max_attempts;
    t->timeout = timeout;
    t->status = strdup("pending");
    t->exit_code = 0;
    t->output = strdup("");
    t->error = strdup("");
    t->created = now;
    t->updated = now;
    t->last_run = 0;
    if (!t->status || !t->output || !t->error) {
        q_err(err, "ERROR: out of memory.");
        goto done_not_pushed;
    }
    if (tasks_push(&list, t) != 0) {
        q_err(err, "ERROR: out of memory.");
        goto done_not_pushed;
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
            char *cmd = task_label(nt);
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
                                   nt->id, tb, db, max_attempts, timeout, cmd);
            else
                *out = kl_asprintf("queued task #%lld (due now; "
                                   "%d attempts, %llds timeout): %s\n",
                                   nt->id, max_attempts, timeout, cmd);
            free(cmd);
            if (!*out) {
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
        }
    }
    if (id_out) *id_out = list.v[list.n - 1].id;
    rc = 0;
    goto done;
done_not_pushed:
    task_free(t);
done:
    tasks_free(&list);
    close(lock);
    free(dir);
    return rc;
}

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
    QueueTask t;
    memset(&t, 0, sizeof t);
    t.argv = argv_clone(argv, argc);
    t.argc = argc;
    if (!t.argv) {
        q_err(err, "ERROR: out of memory.");
        return -1;
    }
    return queue_insert_task(&t, due, max_attempts, timeout, now, id_out,
                             json, out, err);
}

int agent_queue_add_agent(const AgentQueueAgentSpec *spec, long long due,
                          int max_attempts, long long timeout, long long now,
                          long long *id_out, int json, char **out, char **err) {
    if (id_out) *id_out = 0;
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return q_err(err, "ERROR: invalid current time.");
    if (!spec)
        return q_err(err, "ERROR: agent task specification is missing.");
    if (!valid_prompt(spec->prompt))
        return q_err(err, "ERROR: agent task prompt must be between 1 and %d "
                          "bytes without control characters (newline and tab "
                          "are allowed).", Q_MAX_PROMPT);
    const char *mode = spec->mode && *spec->mode ? spec->mode : "agent";
    if (!valid_mode(mode))
        return q_err(err, "ERROR: agent task mode must be agent or plan.");
    if (spec->max_steps < 0 || spec->max_steps > Q_MAX_STEPS)
        return q_err(err, "ERROR: agent max steps must be between 1 and %d "
                          "(or 0 for the default %d).",
                     Q_MAX_STEPS, Q_DEFAULT_STEPS);
    int steps = spec->max_steps <= 0 ? Q_DEFAULT_STEPS : spec->max_steps;
    if (spec->npolicy < 0 || spec->npolicy > Q_MAX_POLICY ||
        (spec->npolicy > 0 && !spec->policy))
        return q_err(err, "ERROR: agent policy can hold at most %d rules.",
                     Q_MAX_POLICY);
    for (int i = 0; i < spec->npolicy; i++) {
        if (!valid_policy_rule(spec->policy[i]))
            return q_err(err, "ERROR: invalid agent policy rule #%d "
                              "(expected \"tool pattern allow|ask|deny\").",
                         i + 1);
    }
    const char *model = spec->model && *spec->model ? spec->model : NULL;
    if (model && !valid_model(model))
        return q_err(err, "ERROR: agent model path must be between 1 and %d "
                          "bytes without control characters.", Q_MAX_MODEL);
    if (spec->ctx < 0 || spec->ctx > Q_MAX_TOK_LIMIT)
        return q_err(err, "ERROR: agent context size must be between 0 and "
                          "%d.", Q_MAX_TOK_LIMIT);
    if (spec->npred < 0 || spec->npred > Q_MAX_TOK_LIMIT)
        return q_err(err, "ERROR: agent max new tokens must be between 0 and "
                          "%d.", Q_MAX_TOK_LIMIT);
    const char *task_id = spec->task_id && *spec->task_id
                              ? spec->task_id : NULL;
    if (task_id && !valid_task_id(task_id))
        return q_err(err, "ERROR: agent task id must be 1..%d characters "
                          "from letters, digits, '.', '_', '-', ':'.",
                     Q_MAX_TASK_ID);
    const char *parent = spec->parent_session && *spec->parent_session
                             ? spec->parent_session : NULL;
    if (parent && !valid_parent_session(parent))
        return q_err(err, "ERROR: agent parent session must be between 1 "
                          "and %d bytes without control characters.",
                     Q_MAX_PARENT);
    QueueTask t;
    memset(&t, 0, sizeof t);
    t.agent = 1;
    t.prompt = strdup(spec->prompt);
    t.mode = strdup(mode);
    if (task_id) t.task_id = strdup(task_id);
    if (parent) t.parent_session = strdup(parent);
    t.max_steps = steps;
    t.allow_tools = spec->allow_tools ? 1 : 0;
    t.auto_approve = spec->auto_approve ? 1 : 0;
    t.ctx = spec->ctx;
    t.npred = spec->npred;
    if (model) t.model = strdup(model);
    if (spec->npolicy > 0) {
        t.policy = calloc((size_t)spec->npolicy + 1, sizeof *t.policy);
        t.npolicy = spec->npolicy;
        if (t.policy) {
            for (int i = 0; i < spec->npolicy; i++) {
                t.policy[i] = strdup(spec->policy[i]);
                if (!t.policy[i]) break;
            }
        }
    }
    int ok = t.prompt && t.mode && (!model || t.model) &&
             (!task_id || t.task_id) && (!parent || t.parent_session);
    for (int i = 0; ok && i < t.npolicy; i++)
        if (!t.policy || !t.policy[i]) ok = 0;
    if (!ok) {
        task_free(&t);
        q_err(err, "ERROR: out of memory.");
        return -1;
    }
    return queue_insert_task(&t, due, max_attempts, timeout, now, id_out,
                             json, out, err);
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
            char *cmd = task_label(t);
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

void agent_queue_snapshot_free(AgentQueueSnapshot *s) {
    if (!s) return;
    for (int i = 0; i < s->ntasks; i++) {
        free(s->tasks[i].label);
        free(s->tasks[i].status);
        free(s->tasks[i].task_id);
        free(s->tasks[i].parent_session);
        free(s->tasks[i].journal);
        free(s->tasks[i].summary);
        free(s->tasks[i].spoken_answer);
        free(s->tasks[i].error);
    }
    free(s->tasks);
    memset(s, 0, sizeof *s);
}

int agent_queue_snapshot(long long now, const char *status_filter,
                         AgentQueueSnapshot *out, char **err) {
    if (out) memset(out, 0, sizeof *out);
    if (err) *err = NULL;
    if (!out) return q_err(err, "ERROR: invalid snapshot output.");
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
    int count = 0;
    for (int i = 0; i < list.n; i++) {
        if (status_filter && *status_filter &&
            !status_is(list.v[i].status, status_filter))
            continue;
        count++;
    }
    AgentQueueSnapshot snap;
    memset(&snap, 0, sizeof snap);
    if (count > 0) {
        snap.tasks = calloc((size_t)count, sizeof *snap.tasks);
        if (!snap.tasks) {
            tasks_free(&list);
            return q_err(err, "ERROR: out of memory.");
        }
    }
    for (int i = 0; i < list.n; i++) {
        const QueueTask *src = &list.v[i];
        if (status_filter && *status_filter &&
            !status_is(src->status, status_filter))
            continue;
        AgentQueueTaskInfo *dst = &snap.tasks[snap.ntasks];
        snap.ntasks++;
        dst->id = src->id;
        dst->agent = src->agent;
        dst->due = src->due;
        dst->attempts = src->attempts;
        dst->max_attempts = src->max_attempts;
        dst->exit_code = src->exit_code;
        dst->timeout = src->timeout;
        dst->created = src->created;
        dst->updated = src->updated;
        dst->last_run = src->last_run;
        dst->started = src->started;
        dst->finished = src->finished;
        dst->label = task_label(src);
        dst->status = strdup(status_of(src));
        dst->task_id = src->task_id ? strdup(src->task_id) : NULL;
        dst->parent_session = src->parent_session
                                  ? strdup(src->parent_session) : NULL;
        dst->journal = src->journal ? strdup(src->journal) : NULL;
        dst->summary = src->summary ? strdup(src->summary) : NULL;
        dst->spoken_answer = src->spoken_answer
                                 ? strdup(src->spoken_answer) : NULL;
        dst->error = strdup(src->error ? src->error : "");
        if (!dst->label || !dst->status || !dst->error ||
            (src->task_id && !dst->task_id) ||
            (src->parent_session && !dst->parent_session) ||
            (src->journal && !dst->journal) ||
            (src->summary && !dst->summary) ||
            (src->spoken_answer && !dst->spoken_answer)) {
            agent_queue_snapshot_free(&snap);
            tasks_free(&list);
            return q_err(err, "ERROR: out of memory.");
        }
    }
    tasks_free(&list);
    *out = snap;
    return 0;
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
    char *cmd = task_label(&list.v[idx]);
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
        char tb[40], cb[40], ub[40], lb[40];
        fmt_time(t->due, tb, sizeof tb);
        fmt_time(t->created, cb, sizeof cb);
        fmt_time(t->updated, ub, sizeof ub);
        if (t->last_run > 0) fmt_time(t->last_run, lb, sizeof lb);
        else snprintf(lb, sizeof lb, "never");
        KlBuf b = {0};
        int bad = 0;
        if (t->agent) {
            bad = kl_buf_addf(&b, "task #%lld %s (agent)\nprompt: %s\n",
                              t->id, status_of(t), t->prompt ? t->prompt : "") != 0 ||
                  kl_buf_addf(&b, "mode: %s\nmax steps: %d\n",
                              t->mode ? t->mode : "agent", t->max_steps) != 0;
            for (int i = 0; !bad && i < t->npolicy; i++)
                bad = kl_buf_addf(&b, "policy: %s\n", t->policy[i]) != 0;
            if (!bad)
                bad = kl_buf_addf(&b, "allow tools: %s\nauto: %s\n",
                                  t->allow_tools ? "yes" : "no",
                                  t->auto_approve ? "yes" : "no") != 0;
            if (!bad && t->model && *t->model)
                bad = kl_buf_addf(&b, "model: %s\n", t->model) != 0;
            if (!bad && t->ctx > 0)
                bad = kl_buf_addf(&b, "ctx: %d\n", t->ctx) != 0;
            if (!bad && t->npred > 0)
                bad = kl_buf_addf(&b, "npred: %d\n", t->npred) != 0;
            if (!bad && t->task_id && *t->task_id)
                bad = kl_buf_addf(&b, "task id: %s\n", t->task_id) != 0;
            if (!bad && t->parent_session && *t->parent_session)
                bad = kl_buf_addf(&b, "parent session: %s\n",
                                  t->parent_session) != 0;
            if (!bad && t->journal && *t->journal)
                bad = kl_buf_addf(&b, "journal: %s\n", t->journal) != 0;
            if (!bad)
                bad = kl_buf_addf(&b, "due: %s\nattempts: %d/%d\n"
                                      "timeout: %llds\nexit code: %d\n"
                                      "created: %s\nupdated: %s\n"
                                      "last run: %s\n",
                                  t->due ? tb : "-", t->attempts,
                                  t->max_attempts, t->timeout, t->exit_code,
                                  cb, ub, lb) != 0;
            if (!bad && t->started > 0) {
                char sb[40];
                fmt_time(t->started, sb, sizeof sb);
                bad = kl_buf_addf(&b, "started: %s\n", sb) != 0;
            }
            if (!bad && t->finished > 0) {
                char fb[40];
                fmt_time(t->finished, fb, sizeof fb);
                bad = kl_buf_addf(&b, "finished: %s\n", fb) != 0;
            }
            if (!bad && t->summary && *t->summary)
                bad = kl_buf_addf(&b, "summary: %s\n", t->summary) != 0;
            if (!bad && t->spoken_answer && *t->spoken_answer)
                bad = kl_buf_addf(&b, "spoken answer: %s\n",
                                  t->spoken_answer) != 0;
            if (!bad && t->findings && strcmp(t->findings, "[]"))
                bad = kl_buf_addf(&b, "findings: %s\n", t->findings) != 0;
            if (!bad && t->sources && strcmp(t->sources, "[]"))
                bad = kl_buf_addf(&b, "sources: %s\n", t->sources) != 0;
            if (!bad && t->artifacts && strcmp(t->artifacts, "[]"))
                bad = kl_buf_addf(&b, "artifacts: %s\n", t->artifacts) != 0;
            if (!bad && t->open_questions &&
                strcmp(t->open_questions, "[]"))
                bad = kl_buf_addf(&b, "open questions: %s\n",
                                  t->open_questions) != 0;
            if (!bad && t->actions && strcmp(t->actions, "[]"))
                bad = kl_buf_addf(&b, "actions: %s\n", t->actions) != 0;
        } else {
            char *cmd = task_label(t);
            if (!cmd) {
                q_err(err, "ERROR: out of memory.");
                goto done;
            }
            bad = kl_buf_addf(&b, "task #%lld %s\ncommand: %s\n"
                                  "due: %s\nattempts: %d/%d\n"
                                  "timeout: %llds\nexit code: %d\n"
                                  "created: %s\nupdated: %s\n"
                                  "last run: %s\n",
                               t->id, status_of(t), cmd,
                               t->due ? tb : "-", t->attempts,
                               t->max_attempts, t->timeout, t->exit_code,
                               cb, ub, lb) != 0;
            free(cmd);
        }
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
            char *cmd = task_label(t);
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
        if (g_q_cancel_flag && *g_q_cancel_flag) break;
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
        char *cmd = task_label(pick);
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
        set_str(&pick->summary, strdup(""));
        set_str(&pick->spoken_answer, strdup(""));
        set_str(&pick->findings, strdup("[]"));
        set_str(&pick->sources, strdup("[]"));
        set_str(&pick->artifacts, strdup("[]"));
        set_str(&pick->open_questions, strdup("[]"));
        set_str(&pick->actions, strdup("[]"));
        pick->started = now;
        pick->finished = 0;
        pick->last_run = now;
        pick->updated = now;
        if (!pick->output || !pick->error || !pick->summary ||
            !pick->spoken_answer || !pick->findings || !pick->sources ||
            !pick->artifacts || !pick->open_questions || !pick->actions ||
            write_tasks(&list, dir, err) != 0) {
            free(cmd);
            tasks_free(&list);
            close(lock);
            goto done;
        }
        // Keep a private copy of the command/agent arguments for the child:
        // the list is freed while the task runs and the store may be edited
        // concurrently.
        int is_agent = pick->agent;
        int argn = 0;
        char **argv_run = NULL;
        if (is_agent) {
            argv_run = build_agent_argv(pick, &argn);
        } else {
            argn = pick->argc;
            argv_run = argv_clone(pick->argv, argn);
        }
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
        int interrupted = 0;
        AgentResult ares;
        memset(&ares, 0, sizeof ares);
        int rr = is_agent
                     ? q_exec_agent(argv_run, timeout, &exit_code, &output,
                                    &error, &interrupted, &ares)
                     : q_exec(argv_run, timeout, &exit_code, &output, &error,
                              &interrupted);
        if (rr != 0 || !output || !error) {
            exit_code = 127;
            if (!error) error = strdup("ERROR: out of memory.");
            if (!output) output = strdup("");
        }
        if (is_agent && agent_result_ensure(&ares) != 0) {
            agent_result_free(&ares);
            free(output);
            free(error);
            for (int i = 0; i < argn; i++) free(argv_run[i]);
            free(argv_run);
            free(cmd);
            q_err(err, "ERROR: out of memory.");
            goto done;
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
            agent_result_free(&ares);
            free(output); free(error); free(cmd);
            goto done;
        }
        if (load_tasks(dir, &list, err) != 0) {
            agent_result_free(&ares);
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
            agent_result_free(&ares);
            free(output);
            free(error);
            free(cmd);
            continue;
        }
        if (interrupted) {
            // Graceful worker shutdown: do not consume the attempt; the task
            // stays pending and runs again on the next tick/start.
            free(output);
            output = NULL;
            free(error);
            error = NULL;
            if (cur->attempts > 0) cur->attempts--;
            cur->exit_code = 0;
            cur->due = now;
            cur->finished = now;
            st.retried++;
            set_str(&cur->status, strdup("pending"));
            set_str(&cur->error, strdup("interrupted before completion"));
            set_str(&cur->output, strdup(""));
            if (!cur->status || !cur->error || !cur->output) goto run_oom;
            if (!json &&
                kl_buf_addf(&human, "task #%lld interrupted, left pending: %s\n",
                            id, cmd) != 0)
                goto run_oom;
            cur->updated = now;
            if (write_tasks(&list, dir, err) != 0) {
                tasks_free(&list);
                close(lock);
                free(cmd);
                goto done;
            }
            tasks_free(&list);
            close(lock);
            agent_result_free(&ares);
            free(cmd);
            continue;
        }
        cur->exit_code = exit_code;
        set_str(&cur->output, output);
        output = NULL;
        set_str(&cur->summary, ares.summary); ares.summary = NULL;
        set_str(&cur->spoken_answer, ares.spoken_answer);
        ares.spoken_answer = NULL;
        set_str(&cur->findings, ares.findings); ares.findings = NULL;
        set_str(&cur->sources, ares.sources); ares.sources = NULL;
        set_str(&cur->artifacts, ares.artifacts); ares.artifacts = NULL;
        set_str(&cur->open_questions, ares.open_questions);
        ares.open_questions = NULL;
        set_str(&cur->actions, ares.actions); ares.actions = NULL;
        agent_result_free(&ares);
        char *parent_rec = NULL, *parent_path = NULL;
        int terminal = 0;
        int success = exit_code == 0 && (!error || !*error);
        if (success) {
            set_str(&cur->status, strdup("done"));
            set_str(&cur->error, strdup(""));
            cur->due = 0;
            st.succeeded++;
            terminal = 1;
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
                cur->finished = now;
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
                terminal = 1;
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
        if (terminal) {
            cur->finished = now;
            parent_rec = task_result_json(cur);
            if (parent_rec && cur->parent_session && *cur->parent_session)
                parent_path = resolve_parent_journal(cur->parent_session);
        }
        cur->updated = now;
        if (write_tasks(&list, dir, err) != 0) {
            free(parent_path);
            free(parent_rec);
            tasks_free(&list);
            close(lock);
            free(cmd);
            goto done;
        }
        tasks_free(&list);
        close(lock);
        if (parent_rec && parent_path)
            slog_append_path(parent_path, "task_result", parent_rec);
        free(parent_path);
        free(parent_rec);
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
