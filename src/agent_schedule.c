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
#include <dirent.h>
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

#define SCHED_MAX_JOBS       AGENT_SCHEDULE_MAX_JOBS
#define SCHED_MAX_TITLE      AGENT_SCHEDULE_MAX_TITLE
#define SCHED_MAX_MESSAGE    AGENT_SCHEDULE_MAX_MESSAGE
#define SCHED_MAX_EVERY      AGENT_SCHEDULE_MAX_EVERY
#define SCHED_MAX_CRON       AGENT_SCHEDULE_MAX_CRON
#define SCHED_MAX_CRON_MISSED 10000LL
#define SCHED_MAX_WATCH      AGENT_SCHEDULE_MAX_WATCH
#define SCHED_WATCH_SIG_MAX  128
#define SCHED_MAX_WEB        AGENT_SCHEDULE_MAX_WEB
#define SCHED_WEB_SIG_LEN    16
#define SCHED_WEB_FETCH_CHARS 48000
#define SCHED_MAX_EVENT      AGENT_SCHEDULE_MAX_EVENT
#define SCHED_EVENT_SIG_MAX  32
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
    char *cron;         // optional 5-field cron expression (local time)
    char *watch;        // optional absolute path watched for changes
    char *watch_sig;    // stat signature observed when last armed/fired
    char *web;          // optional URL watched for content changes
    char *web_sig;      // FNV-1a content signature observed at last check
    char *event;        // optional system event source (proc:/power:/net:)
    char *event_sig;    // observed event state (running/stopped, ...)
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
    char *watch;        // optional watched path for file-change triggers
    char *web;          // optional watched URL for web-change triggers
    char *event;        // optional system event source for event triggers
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

// ---- cron expressions ------------------------------------------------------
// Standard 5-field expressions (minute hour day-of-month month weekday) and
// @hourly/@daily/@weekly/@monthly/@yearly macros evaluated in local time.

typedef struct {
    unsigned long long minute; // bits 0..59
    unsigned long long hour;   // bits 0..23
    unsigned long long dom;    // bits 1..31 (0 unused)
    unsigned long long mon;    // bits 1..12
    unsigned long long dow;    // bits 0..6 (Sun=0)
    int dom_any, dow_any;
} CronSpec;

static int cron_ci_equal(const char *a, const char *lower) {
    for (int i = 0; i < 3; i++) {
        if (!a[i]) return 0;
        if (tolower((unsigned char)a[i]) != lower[i]) return 0;
    }
    return a[3] == 0;
}

static int cron_name_value(const char *s, int is_dow) {
    static const char *const dows[] = {
        "sun", "mon", "tue", "wed", "thu", "fri", "sat"
    };
    static const char *const mons[] = {
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec"
    };
    if (strlen(s) != 3) return -1;
    if (is_dow) {
        for (int i = 0; i < 7; i++)
            if (cron_ci_equal(s, dows[i])) return i;
        return -1;
    }
    for (int i = 0; i < 12; i++)
        if (cron_ci_equal(s, mons[i])) return i + 1;
    return -1;
}

static int cron_parse_val(const char *s, int is_dow, int is_mon, int *out) {
    if (!s || !*s) return -1;
    int all_digits = 1;
    for (const char *p = s; *p; p++)
        if (!isdigit((unsigned char)*p)) { all_digits = 0; break; }
    if (all_digits) {
        int v = 0;
        for (const char *p = s; *p; p++) {
            if (v > 100000) return -1;
            v = v * 10 + (*p - '0');
        }
        *out = v;
        return 0;
    }
    if (is_dow || is_mon) {
        int v = cron_name_value(s, is_dow);
        if (v >= 0) { *out = v; return 0; }
    }
    return -1;
}

static int cron_parse_field(const char *field, int min, int max,
                            int is_dow, int is_mon,
                            unsigned long long *mask_out, int *any_out) {
    *mask_out = 0;
    *any_out = 0;
    if (!field || !*field || strlen(field) >= 64) return -1;
    if (!strcmp(field, "*")) *any_out = 1;
    const char *p = field;
    for (;;) {
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        if (len == 0 || len >= 64) return -1;
        char tok[64];
        memcpy(tok, p, len);
        tok[len] = 0;
        int step = 1;
        char *slash = strchr(tok, '/');
        if (slash) {
            if (strchr(slash + 1, '/')) return -1;
            *slash = 0;
            const char *ss = slash + 1;
            if (!*ss) return -1;
            int st = 0;
            for (const char *q = ss; *q; q++) {
                if (!isdigit((unsigned char)*q)) return -1;
                if (st > 1000) return -1;
                st = st * 10 + (*q - '0');
            }
            if (st <= 0 || st > max - min + 1) return -1;
            step = st;
        }
        int lo, hi;
        if (!strcmp(tok, "*")) {
            lo = min;
            hi = (is_dow && max == 7) ? 6 : max;
        } else {
            char *dash = strchr(tok, '-');
            if (dash) {
                if (strchr(dash + 1, '-')) return -1;
                *dash = 0;
                if (cron_parse_val(tok, is_dow, is_mon, &lo) != 0 ||
                    cron_parse_val(dash + 1, is_dow, is_mon, &hi) != 0)
                    return -1;
                if (lo < min || hi > max || lo > hi) return -1;
            } else {
                if (cron_parse_val(tok, is_dow, is_mon, &lo) != 0 ||
                    lo < min || lo > max) return -1;
                if (slash)
                    hi = (is_dow && max == 7 && lo <= 6) ? 6 : max;
                else
                    hi = lo;
            }
        }
        for (int v = lo; v <= hi; v += step) {
            int bit = (is_dow && v == 7) ? 0 : v;
            if (bit < 0 || bit > 63) return -1;
            *mask_out |= 1ULL << bit;
        }
        if (!comma) break;
        p = comma + 1;
        if (!*p) return -1;
    }
    return *mask_out ? 0 : -1;
}

static int cron_normalize(const char *in, char *out, size_t cap) {
    if (!in || !out || cap < 2) return -1;
    const unsigned char *p = (const unsigned char *)in;
    while (*p == ' ' || *p == '\t') p++;
    size_t n = 0;
    int pending = 0;
    for (; *p; p++) {
        unsigned char c = *p;
        if (c == ' ' || c == '\t') { pending = 1; continue; }
        if (c < 0x20 || c == 0x7f) return -1;
        if (pending && n > 0) {
            if (n + 1 >= cap) return -1;
            out[n++] = ' ';
        }
        pending = 0;
        if (n + 1 >= cap) return -1;
        out[n++] = (char)c;
    }
    if (n == 0) return -1;
    out[n] = 0;
    return 0;
}

static int cron_parse_norm(const char *norm, CronSpec *sp) {
    const char *src = norm;
    if (norm[0] == '@') {
        if (!strcmp(norm, "@hourly")) src = "0 * * * *";
        else if (!strcmp(norm, "@daily") || !strcmp(norm, "@midnight"))
            src = "0 0 * * *";
        else if (!strcmp(norm, "@weekly")) src = "0 0 * * 0";
        else if (!strcmp(norm, "@monthly")) src = "0 0 1 * *";
        else if (!strcmp(norm, "@yearly") || !strcmp(norm, "@annually"))
            src = "0 0 1 1 *";
        else
            return -1;
    }
    char copy[SCHED_MAX_CRON + 1];
    size_t len = strlen(src);
    if (len >= sizeof copy) return -1;
    memcpy(copy, src, len + 1);
    char *tok[5];
    int nt = 0;
    char *p = copy;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        if (nt >= 5) return -1;
        tok[nt++] = p;
        while (*p && *p != ' ') p++;
        if (*p) *p++ = 0;
    }
    if (nt != 5) return -1;
    memset(sp, 0, sizeof *sp);
    int any = 0;
    if (cron_parse_field(tok[0], 0, 59, 0, 0, &sp->minute, &any) != 0 ||
        cron_parse_field(tok[1], 0, 23, 0, 0, &sp->hour, &any) != 0 ||
        cron_parse_field(tok[2], 1, 31, 0, 0, &sp->dom, &sp->dom_any) != 0 ||
        cron_parse_field(tok[3], 1, 12, 0, 1, &sp->mon, &any) != 0 ||
        cron_parse_field(tok[4], 0, 7, 1, 0, &sp->dow, &sp->dow_any) != 0)
        return -1;
    return 0;
}

static int cron_prepare(const char *in, char *norm, size_t cap, CronSpec *sp) {
    if (cron_normalize(in, norm, cap) != 0) return -1;
    return cron_parse_norm(norm, sp);
}

static int cron_day_ok(const CronSpec *sp, const struct tm *tm) {
    int dm = (int)((sp->dom >> tm->tm_mday) & 1ULL);
    int wm = (int)((sp->dow >> tm->tm_wday) & 1ULL);
    if (sp->dom_any) return sp->dow_any ? 1 : wm;
    if (sp->dow_any) return dm;
    return dm || wm;
}

static int cron_tm_ok(const CronSpec *sp, const struct tm *tm) {
    return ((sp->mon >> (tm->tm_mon + 1)) & 1ULL) &&
           cron_day_ok(sp, tm) &&
           ((sp->hour >> tm->tm_hour) & 1ULL) &&
           ((sp->minute >> tm->tm_min) & 1ULL);
}

static int cron_recalc(struct tm *tm, time_t *out) {
    tm->tm_isdst = -1;
    time_t t = mktime(tm);
    if (t == (time_t)-1) return -1;
    struct tm c;
    if (!localtime_r(&t, &c)) return -1;
    *tm = c;
    if (out) *out = t;
    return 0;
}

static int cron_next_bit(unsigned long long mask, int from, int max) {
    for (int v = from; v <= max; v++)
        if ((mask >> v) & 1ULL) return v;
    return -1;
}

// First matching minute strictly after `after` in local time, or 0 when no
// match exists within ~10 years / time_t range.
static long long cron_next_after(const char *expr, long long after) {
    if (after < 0 || after > LLONG_MAX - 12LL * 366 * 86400) return 0;
    CronSpec sp;
    char norm[SCHED_MAX_CRON + 1];
    if (cron_prepare(expr, norm, sizeof norm, &sp) != 0) return 0;
    long long next_min = (after / 60 + 1) * 60;
    time_t base = (time_t)next_min;
    struct tm tm;
    if (!localtime_r(&base, &tm)) return 0;
    tm.tm_sec = 0;
    if (cron_recalc(&tm, NULL) != 0) return 0;
    int start_year = tm.tm_year;
    for (int iter = 0; iter < 200000; iter++) {
        if (tm.tm_year < start_year || tm.tm_year - start_year > 10)
            return 0;
        if (!((sp.mon >> (tm.tm_mon + 1)) & 1ULL)) {
            tm.tm_mon++;
            tm.tm_mday = 1;
            tm.tm_hour = 0;
            tm.tm_min = 0;
            tm.tm_sec = 0;
            if (cron_recalc(&tm, NULL) != 0) return 0;
            continue;
        }
        if (!cron_day_ok(&sp, &tm)) {
            tm.tm_mday++;
            tm.tm_hour = 0;
            tm.tm_min = 0;
            tm.tm_sec = 0;
            if (cron_recalc(&tm, NULL) != 0) return 0;
            continue;
        }
        if (!((sp.hour >> tm.tm_hour) & 1ULL)) {
            int nh = cron_next_bit(sp.hour, tm.tm_hour + 1, 23);
            if (nh < 0) {
                tm.tm_mday++;
                tm.tm_hour = 0;
            } else {
                tm.tm_hour = nh;
            }
            tm.tm_min = 0;
            tm.tm_sec = 0;
            if (cron_recalc(&tm, NULL) != 0) return 0;
            continue;
        }
        if (!((sp.minute >> tm.tm_min) & 1ULL)) {
            int nm = cron_next_bit(sp.minute, tm.tm_min + 1, 59);
            if (nm < 0) {
                tm.tm_hour++;
                tm.tm_min = 0;
            } else {
                tm.tm_min = nm;
            }
            tm.tm_sec = 0;
            if (cron_recalc(&tm, NULL) != 0) return 0;
            continue;
        }
        time_t cand = 0;
        if (cron_recalc(&tm, &cand) != 0) return 0;
        if (cron_tm_ok(&sp, &tm) && (long long)cand > after)
            return (long long)cand;
        tm.tm_min++;
        tm.tm_sec = 0;
        if (cron_recalc(&tm, NULL) != 0) return 0;
    }
    return 0;
}

// ---- file-change watches ---------------------------------------------------
// A watch-only reminder has due=0 and fires whenever the stored stat
// signature of its absolute path no longer matches the file. After firing it
// re-arms with the new signature (or "missing" when the path disappears).

static int watch_is_valid_path(const char *p) {
    return p && *p && strlen(p) <= SCHED_MAX_WATCH && p[0] == '/' &&
           !has_control(p);
}

static int watch_sig_of(const char *path, char *out, size_t cap) {
    struct stat st;
    if (stat(path, &st) != 0) {
        if (cap) snprintf(out, cap, "missing");
        return 0;
    }
    int n = snprintf(out, cap, "%lld:%lld:%lld:%lld:%lld",
                     (long long)st.st_mtim.tv_sec,
                     (long long)st.st_mtim.tv_nsec,
                     (long long)st.st_ctim.tv_sec,
                     (long long)st.st_ctim.tv_nsec,
                     (long long)st.st_size);
    if (cap && (n < 0 || (size_t)n >= cap)) return -1;
    return 0;
}

static int watch_resolve(const char *in, char **out, char **err) {
    *out = NULL;
    if (!in || !*in)
        return sched_err(err, "ERROR: schedule_add needs a non-empty "
                             "\"watch\" path.");
    if (has_control(in))
        return sched_err(err, "ERROR: watch path contains control "
                             "characters.");
    if (strlen(in) > SCHED_MAX_WATCH)
        return sched_err(err, "ERROR: watch path is too long (limit %d "
                             "bytes).", SCHED_MAX_WATCH);
    char *joined;
    if (in[0] == '~' && (in[1] == '/' || in[1] == 0)) {
        const char *home = getenv("HOME");
        if (!home || !*home)
            return sched_err(err, "ERROR: cannot expand ~ in watch path "
                                 "without HOME.");
        joined = in[1] == 0 ? strdup(home)
                            : kl_asprintf("%s/%s", home, in + 2);
    } else if (in[0] == '/') {
        joined = strdup(in);
    } else {
        char cwd[PATH_MAX];
        if (!getcwd(cwd, sizeof cwd))
            return sched_err(err, "ERROR: cannot resolve relative watch "
                                 "path: %s.", strerror(errno));
        joined = kl_asprintf("%s/%s", cwd, in);
    }
    if (!joined) return sched_err(err, "ERROR: out of memory.");
    if (strlen(joined) > SCHED_MAX_WATCH) {
        free(joined);
        return sched_err(err, "ERROR: watch path is too long (limit %d "
                             "bytes).", SCHED_MAX_WATCH);
    }
    *out = joined;
    return 0;
}

static int job_is_watch(const SchedJob *j) {
    return j->watch && *j->watch;
}

static int web_is_valid_url(const char *u) {
    if (!u || !*u || strlen(u) > SCHED_MAX_WEB || has_control(u)) return 0;
    if (strncmp(u, "http://", 7) != 0 && strncmp(u, "https://", 8) != 0)
        return 0;
    for (const char *p = u; *p; p++)
        if (*p == ' ' || *p == '\t') return 0;
    return 1;
}

static int web_sig_is_valid(const char *s) {
    if (!s || strlen(s) != SCHED_WEB_SIG_LEN) return 0;
    for (int i = 0; i < SCHED_WEB_SIG_LEN; i++) {
        char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
    }
    return 1;
}

static void web_hash(const char *s, char out[SCHED_WEB_SIG_LEN + 1]) {
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p;
         p++) {
        h ^= (uint64_t)*p;
        h *= 1099511628211ULL;
    }
    snprintf(out, SCHED_WEB_SIG_LEN + 1, "%016llx",
             (unsigned long long)h);
}

// Fetch the page and hash its extracted text. Returns 0 on success, -1 with
// a short reason (without the leading "ERROR: ") on network/tool failure.
static int web_fetch_hash(const char *url, char out[SCHED_WEB_SIG_LEN + 1],
                          char **reason) {
    if (reason) *reason = NULL;
    char *body = NULL;
    int rc = agent_web_fetch(url, SCHED_WEB_FETCH_CHARS, 0, &body);
    if (rc != 0) {
        if (reason) {
            const char *msg = body ? body : "fetch failed";
            if (!strncmp(msg, "ERROR: ", 7)) msg += 7;
            *reason = strdup(msg);
        }
        free(body);
        return -1;
    }
    web_hash(body ? body : "", out);
    free(body);
    return 0;
}

static int job_is_web(const SchedJob *j) {
    return j->web && *j->web;
}

// Re-check a web watcher: returns 1 when content changed (and stores the new
// signature in j->web_sig), 0 when unchanged or the fetch failed, -1 on OOM.
static int web_refresh_due(SchedJob *j) {
    char sig[SCHED_WEB_SIG_LEN + 1];
    if (web_fetch_hash(j->web, sig, NULL) != 0) return 0;
    if (j->web_sig && !strcmp(j->web_sig, sig)) return 0;
    char *ns = strdup(sig);
    if (!ns) return -1;
    free(j->web_sig);
    j->web_sig = ns;
    return 1;
}

// ---- system event triggers -------------------------------------------------
// An event reminder has due=0 and fires whenever the observed system state
// changes: proc:NAME watches whether a process is running, power:ac watches
// Mains/USB AC online state and net:IFACE watches interface link state.
// After firing it re-arms with the new state signature.

typedef enum {
    SCHED_EV_NONE = 0,
    SCHED_EV_PROC,
    SCHED_EV_POWER,
    SCHED_EV_NET
} SchedEventKind;

static int event_parse(const char *spec, SchedEventKind *kind_out,
                       char arg_out[16], const char **why) {
    if (kind_out) *kind_out = SCHED_EV_NONE;
    if (arg_out) arg_out[0] = 0;
    if (why) *why = "";
    if (!spec || !*spec) {
        if (why) *why = "empty event specification";
        return -1;
    }
    if (strlen(spec) > SCHED_MAX_EVENT) {
        if (why) *why = "event specification is too long";
        return -1;
    }
    const char *arg = NULL;
    SchedEventKind kind = SCHED_EV_NONE;
    if (!strncmp(spec, "proc:", 5)) {
        kind = SCHED_EV_PROC;
        arg = spec + 5;
    } else if (!strncmp(spec, "power:", 6)) {
        kind = SCHED_EV_POWER;
        arg = spec + 6;
    } else if (!strncmp(spec, "net:", 4)) {
        kind = SCHED_EV_NET;
        arg = spec + 4;
    } else {
        if (why) *why = "expected proc:NAME, power:ac or net:IFACE";
        return -1;
    }
    size_t alen = strlen(arg);
    if (kind == SCHED_EV_POWER) {
        if (strcmp(arg, "ac") != 0) {
            if (why) *why = "only power:ac is supported";
            return -1;
        }
    } else if (alen < 1 || alen > 15) {
        if (why)
            *why = kind == SCHED_EV_PROC
                       ? "proc:NAME needs a process name of 1..15 bytes"
                       : "net:IFACE needs an interface name of 1..15 bytes";
        return -1;
    } else {
        for (const unsigned char *p = (const unsigned char *)arg; *p; p++) {
            if (*p < 0x21 || *p > 0x7e || (kind == SCHED_EV_NET && *p == '/')) {
                if (why)
                    *why = kind == SCHED_EV_PROC
                               ? "proc:NAME accepts printable non-space bytes"
                               : "net:IFACE accepts printable non-space bytes "
                                 "without '/'";
                return -1;
            }
        }
        if (kind == SCHED_EV_NET && (!strcmp(arg, ".") || !strcmp(arg, ".."))) {
            if (why) *why = "net:IFACE must name a network interface";
            return -1;
        }
    }
    if (kind_out) *kind_out = kind;
    if (arg_out) snprintf(arg_out, 16, "%s", arg);
    return 0;
}

static int event_is_valid_spec(const char *spec) {
    return event_parse(spec, NULL, NULL, NULL) == 0;
}

static int event_state_is_valid(const char *spec, const char *sig) {
    if (!sig || !*sig) return 0;
    SchedEventKind kind = SCHED_EV_NONE;
    if (event_parse(spec, &kind, NULL, NULL) != 0) return 0;
    if (kind == SCHED_EV_PROC)
        return !strcmp(sig, "running") || !strcmp(sig, "stopped");
    if (kind == SCHED_EV_POWER)
        return !strcmp(sig, "online") || !strcmp(sig, "offline");
    if (kind == SCHED_EV_NET)
        return !strcmp(sig, "up") || !strcmp(sig, "down");
    return 0;
}

static int event_pid_digits(const char *s) {
    if (!s || !*s) return 0;
    for (; *s; s++)
        if (!isdigit((unsigned char)*s)) return 0;
    return 1;
}

static int event_read_line(const char *path, char *out, size_t cap) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    char buf[128];
    ssize_t n;
    do n = read(fd, buf, sizeof buf - 1);
    while (n < 0 && errno == EINTR);
    int saved = errno;
    close(fd);
    if (n <= 0) {
        errno = n == 0 ? EIO : saved;
        return -1;
    }
    buf[n] = 0;
    size_t len = (size_t)n;
    while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r'))
        buf[--len] = 0;
    if (strlen(buf) >= cap) return -1;
    strcpy(out, buf);
    return 0;
}

// Read the current state of an event source. Returns 0 and stores the state
// signature in out, or -1 with a short reason when the source is unavailable.
static int event_probe(const char *spec, char out[SCHED_EVENT_SIG_MAX],
                       char *why, size_t whycap) {
    SchedEventKind kind = SCHED_EV_NONE;
    char arg[16];
    const char *msg = NULL;
    if (event_parse(spec, &kind, arg, &msg) != 0) {
        if (why && whycap) snprintf(why, whycap, "%s", msg ? msg : "bad event");
        return -1;
    }
    if (kind == SCHED_EV_PROC) {
        DIR *d = opendir("/proc");
        if (!d) {
            if (why && whycap)
                snprintf(why, whycap, "cannot read /proc: %s", strerror(errno));
            return -1;
        }
        int running = 0;
        struct dirent *de;
        while ((de = readdir(d))) {
            if (!event_pid_digits(de->d_name)) continue;
            char path[PATH_MAX], comm[128];
            if (snprintf(path, sizeof path, "/proc/%s/comm", de->d_name) >=
                (int)sizeof path)
                continue;
            if (event_read_line(path, comm, sizeof comm) != 0) continue;
            if (!strcmp(comm, arg)) {
                running = 1;
                break;
            }
        }
        closedir(d);
        snprintf(out, SCHED_EVENT_SIG_MAX, "%s",
                 running ? "running" : "stopped");
        return 0;
    }
    const char *root = getenv("KEPLER_SYSFS_ROOT");
    if (!root || !*root) root = "/sys";
    if (kind == SCHED_EV_POWER) {
        char base[PATH_MAX];
        if (snprintf(base, sizeof base, "%s/class/power_supply", root) >=
            (int)sizeof base) {
            if (why && whycap) snprintf(why, whycap, "sysfs path is too long");
            return -1;
        }
        DIR *d = opendir(base);
        if (!d) {
            if (why && whycap)
                snprintf(why, whycap, "no power-supply information in %s: %s",
                         base, strerror(errno));
            return -1;
        }
        int found = 0, online = 0;
        struct dirent *de;
        while ((de = readdir(d))) {
            if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
            char path[PATH_MAX], type[32], state[32];
            if (snprintf(path, sizeof path, "%s/%s/type", base, de->d_name) >=
                (int)sizeof path)
                continue;
            if (event_read_line(path, type, sizeof type) != 0) continue;
            if (strcmp(type, "Mains") != 0 && strncmp(type, "USB", 3) != 0)
                continue;
            if (snprintf(path, sizeof path, "%s/%s/online", base, de->d_name) >=
                (int)sizeof path)
                continue;
            if (event_read_line(path, state, sizeof state) != 0) continue;
            found = 1;
            if (!strcmp(state, "1")) online = 1;
        }
        closedir(d);
        if (!found) {
            if (why && whycap)
                snprintf(why, whycap,
                         "no AC power supply with online status was found");
            return -1;
        }
        snprintf(out, SCHED_EVENT_SIG_MAX, "%s", online ? "online" : "offline");
        return 0;
    }
    if (kind == SCHED_EV_NET) {
        char path[PATH_MAX], state[32];
        if (snprintf(path, sizeof path, "%s/class/net/%s/operstate", root,
                     arg) >= (int)sizeof path) {
            if (why && whycap) snprintf(why, whycap, "sysfs path is too long");
            return -1;
        }
        if (event_read_line(path, state, sizeof state) != 0) {
            if (why && whycap)
                snprintf(why, whycap, "network interface %s is unavailable: %s",
                         arg, strerror(errno));
            return -1;
        }
        int up = !strcmp(state, "up");
        if (!up && !strcmp(state, "unknown")) {
            char carrier[32];
            if (snprintf(path, sizeof path, "%s/class/net/%s/carrier", root,
                         arg) < (int)sizeof path &&
                event_read_line(path, carrier, sizeof carrier) == 0 &&
                !strcmp(carrier, "1"))
                up = 1;
        }
        snprintf(out, SCHED_EVENT_SIG_MAX, "%s", up ? "up" : "down");
        return 0;
    }
    if (why && whycap) snprintf(why, whycap, "unsupported event source");
    return -1;
}

static int job_is_event(const SchedJob *j) {
    return j->event && *j->event;
}

// Re-check an event watcher: returns 1 when the observed state changed (and
// stores the new signature in j->event_sig), 0 when unchanged or unavailable,
// -1 on OOM.
static int event_refresh_due(SchedJob *j) {
    char sig[SCHED_EVENT_SIG_MAX];
    if (event_probe(j->event, sig, NULL, 0) != 0) return 0;
    if (j->event_sig && !strcmp(j->event_sig, sig)) return 0;
    char *ns = strdup(sig);
    if (!ns) return -1;
    free(j->event_sig);
    j->event_sig = ns;
    return 1;
}

static int job_is_due_now(const SchedJob *j, long long now) {
    if (job_is_watch(j)) {
        char sig[SCHED_WATCH_SIG_MAX];
        if (watch_sig_of(j->watch, sig, sizeof sig) != 0) return 0;
        return strcmp(sig, j->watch_sig ? j->watch_sig : "") != 0;
    }
    if (job_is_web(j)) return 0;   // handled in web_refresh_due
    if (job_is_event(j)) return 0; // handled in event_refresh_due
    return j->due <= now;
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
    char *title = NULL, *message = NULL, *cron = NULL, *watch = NULL,
         *watch_sig = NULL, *web = NULL, *web_sig = NULL, *event = NULL,
         *event_sig = NULL;
    long long id = 0, due = 0, every = 0, created = 0, updated = 0,
              last_fired = 0, fired = 0;
    int bad = get_string(obj, "title", 1, &title) != 0 ||
              get_string(obj, "message", 1, &message) != 0 ||
              get_string(obj, "cron", 0, &cron) != 0 ||
              get_string(obj, "watch", 0, &watch) != 0 ||
              get_string(obj, "watch_sig", 0, &watch_sig) != 0 ||
              get_string(obj, "web", 0, &web) != 0 ||
              get_string(obj, "web_sig", 0, &web_sig) != 0 ||
              get_string(obj, "event", 0, &event) != 0 ||
              get_string(obj, "event_sig", 0, &event_sig) != 0 ||
              get_ll(obj, "id", 0, &id) != 0 ||
              get_ll(obj, "due", 0, &due) != 0 ||
              get_ll(obj, "every", 0, &every) != 0 ||
              get_ll(obj, "created", 0, &created) != 0 ||
              get_ll(obj, "updated", 0, &updated) != 0 ||
              get_ll(obj, "last_fired", 0, &last_fired) != 0 ||
              get_ll(obj, "fired", 0, &fired) != 0;
    if (!bad && cron) {
        char cnorm[SCHED_MAX_CRON + 1];
        CronSpec cs;
        if (!*cron || every != 0 ||
            cron_prepare(cron, cnorm, sizeof cnorm, &cs) != 0) {
            bad = 1;
        } else {
            free(cron);
            cron = strdup(cnorm);
            if (!cron) bad = 1;
        }
    }
    if (!bad) {
        if ((event && (watch || web)) || (watch && web)) {
            bad = 1;
        } else if (event) {
            if (!event_is_valid_spec(event) || !event_sig ||
                !event_state_is_valid(event, event_sig) || due != 0 ||
                every != 0 || cron || watch_sig || web_sig)
                bad = 1;
        } else if (watch) {
            if (!watch_is_valid_path(watch) || !watch_sig || !*watch_sig ||
                strlen(watch_sig) >= SCHED_WATCH_SIG_MAX ||
                has_control(watch_sig) || due != 0 || every != 0 || cron ||
                web_sig || event_sig)
                bad = 1;
        } else if (web) {
            if (!web_is_valid_url(web) || !web_sig_is_valid(web_sig) ||
                due != 0 || every != 0 || cron || watch_sig || event_sig)
                bad = 1;
        } else if (watch_sig || web_sig || event_sig || due < 1) {
            bad = 1;
        }
    }
    if (bad || id < 1 || id > SCHED_MAX_ID ||
        every > SCHED_MAX_EVERY || fired > SCHED_MAX_ID ||
        !valid_title(title) || !valid_message(message)) {
        free(title);
        free(message);
        free(cron);
        free(watch);
        free(watch_sig);
        free(web);
        free(web_sig);
        free(event);
        free(event_sig);
        return -1;
    }
    j->id = id;
    j->title = title;
    j->message = message;
    j->due = due;
    j->every = every;
    j->cron = cron;
    j->watch = watch;
    j->watch_sig = watch_sig;
    j->web = web;
    j->web_sig = web_sig;
    j->event = event;
    j->event_sig = event_sig;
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
    char *title = NULL, *message = NULL, *notify = NULL, *error = NULL,
         *watch = NULL, *web = NULL, *event = NULL;
    long long at = 0, id = 0, due = 0, next = 0, missed = 0;
    int bad = get_string(obj, "title", 1, &title) != 0 ||
              get_string(obj, "message", 1, &message) != 0 ||
              get_string(obj, "notify", 1, &notify) != 0 ||
              get_string(obj, "error", 0, &error) != 0 ||
              get_string(obj, "watch", 0, &watch) != 0 ||
              get_string(obj, "web", 0, &web) != 0 ||
              get_string(obj, "event", 0, &event) != 0 ||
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
        (watch && !watch_is_valid_path(watch)) ||
        (web && !web_is_valid_url(web)) ||
        (event && !event_is_valid_spec(event)) ||
        (watch && web) || (watch && event) || (web && event) ||
        !ok_notify || !valid_title(title) || !valid_message(message) ||
        strlen(error) > SCHED_MAX_ERROR || has_control(error)) {
        free(title); free(message); free(notify); free(error); free(watch);
        free(web); free(event);
        return -1;
    }
    h->at = at;
    h->id = id;
    h->title = title;
    h->message = message;
    h->due = due;
    h->next = next;
    h->missed = missed;
    h->watch = watch;
    h->web = web;
    h->event = event;
    snprintf(h->notify, sizeof h->notify, "%s", notify);
    h->error = error;
    free(notify);
    return 0;
}

// ---- list ownership ---------------------------------------------------------

static void job_free(SchedJob *j) {
    free(j->title);
    free(j->message);
    free(j->cron);
    free(j->watch);
    free(j->watch_sig);
    free(j->web);
    free(j->web_sig);
    free(j->event);
    free(j->event_sig);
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
    free(h->watch);
    free(h->web);
    free(h->event);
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
        kl_buf_addf(b, ",\"due\":%lld,\"every\":%lld", j->due, j->every))
        return -1;
    if (j->cron && *j->cron &&
        (kl_buf_s(b, ",\"cron\":") || kl_json_quote(b, j->cron)))
        return -1;
    if (j->watch && *j->watch &&
        (kl_buf_s(b, ",\"watch\":") || kl_json_quote(b, j->watch) ||
         kl_buf_s(b, ",\"watch_sig\":") ||
         kl_json_quote(b, j->watch_sig ? j->watch_sig : "")))
        return -1;
    if (j->web && *j->web &&
        (kl_buf_s(b, ",\"web\":") || kl_json_quote(b, j->web) ||
         kl_buf_s(b, ",\"web_sig\":") ||
         kl_json_quote(b, j->web_sig ? j->web_sig : "")))
        return -1;
    if (j->event && *j->event &&
        (kl_buf_s(b, ",\"event\":") || kl_json_quote(b, j->event) ||
         kl_buf_s(b, ",\"event_sig\":") ||
         kl_json_quote(b, j->event_sig ? j->event_sig : "")))
        return -1;
    if (kl_buf_addf(b, ",\"created\":%lld,\"updated\":%lld,"
                       "\"last_fired\":%lld,\"fired\":%lld}",
                    j->created, j->updated, j->last_fired, j->fired))
        return -1;
    return 0;
}

static int hist_json(KlBuf *b, const HistEvent *h) {
    if (kl_buf_s(b, "{\"at\":") || kl_buf_addf(b, "%lld", h->at) ||
        kl_buf_s(b, ",\"id\":") || kl_buf_addf(b, "%lld", h->id) ||
        kl_buf_s(b, ",\"title\":") || kl_json_quote(b, h->title) ||
        kl_buf_s(b, ",\"message\":") || kl_json_quote(b, h->message) ||
        kl_buf_addf(b, ",\"due\":%lld,\"next\":%lld,\"missed\":%lld",
                    h->due, h->next, h->missed) ||
        (h->watch && *h->watch &&
         (kl_buf_s(b, ",\"watch\":") || kl_json_quote(b, h->watch))) ||
        (h->web && *h->web &&
         (kl_buf_s(b, ",\"web\":") || kl_json_quote(b, h->web))) ||
        (h->event && *h->event &&
         (kl_buf_s(b, ",\"event\":") || kl_json_quote(b, h->event))) ||
        kl_buf_s(b, ",\"notify\":") || kl_json_quote(b, h->notify) ||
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
    if (h->watch && *h->watch &&
        kl_buf_addf(b, "; watch %s", h->watch) != 0)
        return -1;
    if (h->web && *h->web &&
        kl_buf_addf(b, "; web %s", h->web) != 0)
        return -1;
    if (h->event && *h->event &&
        kl_buf_addf(b, "; event %s", h->event) != 0)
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
        if (l->v[i].drop || job_is_watch(&l->v[i]) ||
            job_is_web(&l->v[i]) || job_is_event(&l->v[i])) continue;
        if (l->v[i].due > 0 && (next == 0 || l->v[i].due < next))
            next = l->v[i].due;
    }
    return next;
}

// ---- public operations ------------------------------------------------------

static int prep_job_text(const char *title_in, const char *message_in,
                         char **title_out, char **message_out, char **err) {
    *title_out = NULL;
    *message_out = NULL;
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
        free(title);
        free(message);
        return sched_err(err, "ERROR: schedule_add needs a non-empty "
                             "\"message\".");
    }
    if (!valid_message(message)) {
        free(title);
        free(message);
        return sched_err(err, "ERROR: reminder message is too long "
                             "(limit %d bytes) or contains unsupported "
                             "control characters.", SCHED_MAX_MESSAGE);
    }
    *title_out = title;
    *message_out = message;
    return 0;
}

// Insert a validated job. Takes ownership of text and trigger fields.
static int store_new_job(char *title, char *message, char *cron, char *watch,
                         char *watch_sig, char *web, char *web_sig,
                         char *event, char *event_sig,
                         long long due, long long every, long long now,
                         long long *id_out, int json, char **out, char **err) {
    char *dir = sched_dir();
    if (!dir) {
        free(title); free(message); free(cron); free(watch); free(watch_sig);
        free(web); free(web_sig); free(event); free(event_sig);
        return sched_err(err, "ERROR: cannot locate schedule directory "
                             "(set HOME, XDG_DATA_HOME or KEPLER_SCHEDULE_DIR).");
    }
    int lock = sched_lock_store(dir, err);
    if (lock < 0) {
        free(dir); free(title); free(message); free(cron); free(watch);
        free(watch_sig); free(web); free(web_sig); free(event); free(event_sig);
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
    j.cron = cron;
    j.watch = watch;
    j.watch_sig = watch_sig;
    j.web = web;
    j.web_sig = web_sig;
    j.event = event;
    j.event_sig = event_sig;
    j.created = now;
    j.updated = now;
    if (jobs_push(&list, &j) != 0) {
        jobs_free(&list);
        sched_err(err, "ERROR: out of memory.");
        goto done;
    }
    title = NULL;
    message = NULL;
    cron = NULL;
    watch = NULL;
    watch_sig = NULL;
    web = NULL;
    web_sig = NULL;
    event = NULL;
    event_sig = NULL;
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
            if (nj->watch && *nj->watch)
                *out = kl_asprintf("scheduled reminder #%lld \"%s\" "
                                   "watching %s\n",
                                   id, nj->title, nj->watch);
            else if (nj->web && *nj->web)
                *out = kl_asprintf("scheduled reminder #%lld \"%s\" "
                                   "monitoring %s\n",
                                   id, nj->title, nj->web);
            else if (nj->event && *nj->event)
                *out = kl_asprintf("scheduled reminder #%lld \"%s\" "
                                   "watching event %s\n",
                                   id, nj->title, nj->event);
            else if (nj->cron && *nj->cron)
                *out = kl_asprintf("scheduled reminder #%lld \"%s\" for %s "
                                   "(%s; cron \"%s\")\n",
                                   id, nj->title, tb, db, nj->cron);
            else if (every > 0) {
                fmt_delta(every, eb, sizeof eb);
                *out = kl_asprintf("scheduled reminder #%lld \"%s\" for %s "
                                   "(%s; repeats every %s)\n",
                                   id, nj->title, tb, db, eb);
            } else {
                *out = kl_asprintf("scheduled reminder #%lld \"%s\" for %s "
                                   "(%s)\n", id, nj->title, tb, db);
            }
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
    free(cron);
    free(watch);
    free(watch_sig);
    free(web);
    free(web_sig);
    free(event);
    free(event_sig);
    return rc;
}

int agent_schedule_add(const char *title_in, const char *message_in,
                       long long due, long long every, long long now,
                       long long *id_out, int json, char **out, char **err) {
    if (id_out) *id_out = 0;
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return sched_err(err, "ERROR: invalid current time.");
    char *title = NULL, *message = NULL;
    if (prep_job_text(title_in, message_in, &title, &message, err) != 0)
        return -1;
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
    return store_new_job(title, message, NULL, NULL, NULL, NULL, NULL, NULL,
                         NULL, due, every, now, id_out, json, out, err);
}

int agent_schedule_add_cron(const char *title_in, const char *message_in,
                            const char *cron_in, long long now,
                            long long *id_out, int json, char **out,
                            char **err) {
    if (id_out) *id_out = 0;
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return sched_err(err, "ERROR: invalid current time.");
    char *title = NULL, *message = NULL;
    if (prep_job_text(title_in, message_in, &title, &message, err) != 0)
        return -1;
    char norm[SCHED_MAX_CRON + 1];
    CronSpec cs;
    if (!cron_in || cron_normalize(cron_in, norm, sizeof norm) != 0) {
        free(title); free(message);
        return sched_err(err, "ERROR: cron expression is empty, too long "
                             "(limit %d bytes) or contains control characters.",
                         SCHED_MAX_CRON);
    }
    if (cron_parse_norm(norm, &cs) != 0) {
        free(title); free(message);
        return sched_err(err, "ERROR: invalid cron expression: %s "
                             "(expected 5 fields: minute hour day-of-month "
                             "month day-of-week, or @hourly/@daily/@weekly/"
                             "@monthly/@yearly)", norm);
    }
    long long due = cron_next_after(norm, now);
    if (due <= now || due - now > SCHED_MAX_EVERY) {
        free(title); free(message);
        return sched_err(err, "ERROR: cron expression has no upcoming run "
                             "within 10 years: %s", norm);
    }
    char *cron = strdup(norm);
    if (!cron) {
        free(title); free(message);
        return sched_err(err, "ERROR: out of memory.");
    }
    return store_new_job(title, message, cron, NULL, NULL, NULL, NULL, NULL,
                         NULL, due, 0, now, id_out, json, out, err);
}

int agent_schedule_add_watch(const char *title_in, const char *message_in,
                             const char *watch_in, long long now,
                             long long *id_out, int json, char **out,
                             char **err) {
    if (id_out) *id_out = 0;
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return sched_err(err, "ERROR: invalid current time.");
    char *title = NULL, *message = NULL;
    if (prep_job_text(title_in, message_in, &title, &message, err) != 0)
        return -1;
    char *path = NULL;
    if (watch_resolve(watch_in, &path, err) != 0) {
        free(title); free(message);
        return -1;
    }
    struct stat st;
    if (stat(path, &st) != 0) {
        int e = errno;
        sched_err(err, "ERROR: cannot watch %s: %s.", path, strerror(e));
        free(title); free(message); free(path);
        return -1;
    }
    char sig[SCHED_WATCH_SIG_MAX];
    if (watch_sig_of(path, sig, sizeof sig) != 0) {
        free(title); free(message); free(path);
        return sched_err(err, "ERROR: cannot read stat of watched path.");
    }
    char *wsig = strdup(sig);
    if (!wsig) {
        free(title); free(message); free(path);
        return sched_err(err, "ERROR: out of memory.");
    }
    return store_new_job(title, message, NULL, path, wsig, NULL, NULL, NULL,
                         NULL, 0, 0, now, id_out, json, out, err);
}

int agent_schedule_add_web(const char *title_in, const char *message_in,
                           const char *url_in, long long now,
                           long long *id_out, int json, char **out,
                           char **err) {
    if (id_out) *id_out = 0;
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return sched_err(err, "ERROR: invalid current time.");
    char *title = NULL, *message = NULL;
    if (prep_job_text(title_in, message_in, &title, &message, err) != 0)
        return -1;
    if (!url_in || !*url_in) {
        free(title); free(message);
        return sched_err(err, "ERROR: schedule_add needs a non-empty "
                             "\"web\" URL.");
    }
    if (has_control(url_in)) {
        free(title); free(message);
        return sched_err(err, "ERROR: web URL contains control characters.");
    }
    char *canon = NULL;
    if (agent_web_canonical_url(url_in, &canon) != 0 || !canon) {
        free(title); free(message); free(canon);
        return sched_err(err, "ERROR: schedule_add \"web\" needs a valid "
                             "http:// or https:// URL.");
    }
    if (strlen(canon) > SCHED_MAX_WEB) {
        free(title); free(message); free(canon);
        return sched_err(err, "ERROR: web URL is too long (limit %d bytes).",
                         SCHED_MAX_WEB);
    }
    char sig[SCHED_WEB_SIG_LEN + 1], *reason = NULL;
    if (web_fetch_hash(canon, sig, &reason) != 0) {
        sched_err(err, "ERROR: cannot watch URL %s: %s", canon,
                  reason ? reason : "fetch failed.");
        free(reason);
        free(title); free(message); free(canon);
        return -1;
    }
    free(reason);
    char *wsig = strdup(sig);
    if (!wsig) {
        free(title); free(message); free(canon);
        return sched_err(err, "ERROR: out of memory.");
    }
    return store_new_job(title, message, NULL, NULL, NULL, canon, wsig, NULL,
                         NULL, 0, 0, now, id_out, json, out, err);
}

int agent_schedule_add_event(const char *title_in, const char *message_in,
                             const char *event_in, long long now,
                             long long *id_out, int json, char **out,
                             char **err) {
    if (id_out) *id_out = 0;
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (now <= 0)
        return sched_err(err, "ERROR: invalid current time.");
    char *title = NULL, *message = NULL;
    if (prep_job_text(title_in, message_in, &title, &message, err) != 0)
        return -1;
    if (!event_in || !*event_in) {
        free(title); free(message);
        return sched_err(err, "ERROR: schedule_add needs a non-empty "
                             "\"event\" source.");
    }
    if (has_control(event_in)) {
        free(title); free(message);
        return sched_err(err, "ERROR: event source contains control "
                             "characters.");
    }
    if (strlen(event_in) > SCHED_MAX_EVENT) {
        free(title); free(message);
        return sched_err(err, "ERROR: event source is too long (limit %d "
                             "bytes).", SCHED_MAX_EVENT);
    }
    SchedEventKind kind = SCHED_EV_NONE;
    const char *why = NULL;
    if (event_parse(event_in, &kind, NULL, &why) != 0) {
        free(title); free(message);
        return sched_err(err, "ERROR: invalid event source \"%s\": %s.",
                         event_in, why ? why : "unsupported");
    }
    char sig[SCHED_EVENT_SIG_MAX], reason[256];
    if (event_probe(event_in, sig, reason, sizeof reason) != 0) {
        free(title); free(message);
        return sched_err(err, "ERROR: cannot watch event %s: %s", event_in,
                         reason);
    }
    char *event = strdup(event_in);
    char *esig = strdup(sig);
    if (!event || !esig) {
        free(title); free(message); free(event); free(esig);
        return sched_err(err, "ERROR: out of memory.");
    }
    return store_new_job(title, message, NULL, NULL, NULL, NULL, NULL, event,
                         esig, 0, 0, now, id_out, json, out, err);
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
            int bad;
            if (job_is_watch(j)) {
                bad = kl_buf_addf(&b, "#%lld watch %s [%s]\n", j->id,
                                  j->watch, j->title) != 0;
            } else if (job_is_web(j)) {
                bad = kl_buf_addf(&b, "#%lld web %s [%s]\n", j->id,
                                  j->web, j->title) != 0;
            } else if (job_is_event(j)) {
                bad = kl_buf_addf(&b, "#%lld event %s [%s]\n", j->id,
                                  j->event, j->title) != 0;
            } else if (j->cron && *j->cron) {
                bad = kl_buf_addf(&b, "#%lld %s (%s, cron \"%s\") [%s]\n",
                                  j->id, tb, db, j->cron, j->title) != 0;
            } else {
                if (j->every > 0) fmt_delta(j->every, eb, sizeof eb);
                bad = kl_buf_addf(&b, "#%lld %s (%s%s%s) [%s]\n", j->id, tb,
                                  db, j->every > 0 ? ", every " : "",
                                  j->every > 0 ? eb : "", j->title) != 0;
            }
            if (bad || buf_indented(&b, j->message, "  ") != 0)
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
    return agent_schedule_run_ex(now, stats, json, NULL, NULL, out, err);
}

int agent_schedule_run_ex(long long now, AgentScheduleRunStats *stats, int json,
                          AgentScheduleAnnounceFn announce, void *announce_ctx,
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
    AgentScheduleRunStats st;
    memset(&st, 0, sizeof st);
    int ndue = 0;
    if (list.n > 0) {
        due = malloc(sizeof *due * (size_t)list.n);
        if (!due) {
            sched_err(err, "ERROR: out of memory.");
            goto done;
        }
        int n = 0;
        for (int i = 0; i < list.n; i++) {
            SchedJob *j = &list.v[i];
            int isdue;
            if (job_is_web(j)) {
                isdue = web_refresh_due(j);
                if (isdue < 0) {
                    sched_err(err, "ERROR: out of memory.");
                    goto run_fail;
                }
            } else if (job_is_event(j)) {
                isdue = event_refresh_due(j);
                if (isdue < 0) {
                    sched_err(err, "ERROR: out of memory.");
                    goto run_fail;
                }
            } else {
                isdue = job_is_due_now(j, now);
            }
            if (isdue) due[n++] = j;
        }
        ndue = n;
    }
    if (ndue > 1) qsort(due, (size_t)ndue, sizeof *due, job_cmp);
    for (int k = 0; k < ndue; k++) {
            SchedJob *j = due[k];
            int is_watch = job_is_watch(j);
            int is_web = job_is_web(j);
            int is_event = job_is_event(j);
            int is_trigger = is_watch || is_web || is_event;
            int is_cron = !is_trigger && j->cron && *j->cron;
            long long missed = 0, next = 0;
            if (is_watch) {
                char sig[SCHED_WATCH_SIG_MAX];
                if (watch_sig_of(j->watch, sig, sizeof sig) != 0) sig[0] = 0;
                char *ns = strdup(sig);
                if (!ns) {
                    sched_err(err, "ERROR: out of memory.");
                    goto run_fail;
                }
                free(j->watch_sig);
                j->watch_sig = ns;
            } else if (is_cron) {
                long long cur = j->due;
                for (;;) {
                    long long nx = cron_next_after(j->cron, cur);
                    if (nx <= 0) {
                        next = 0;
                        break;
                    }
                    if (nx <= now && missed < SCHED_MAX_CRON_MISSED) {
                        missed++;
                        cur = nx;
                        continue;
                    }
                    if (nx <= now) {
                        next = cron_next_after(j->cron, now);
                        break;
                    }
                    next = nx;
                    break;
                }
                if (next <= now) next = cron_next_after(j->cron, now);
            } else if (j->every > 0) {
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
            char aerr[SCHED_MAX_ERROR];
            int ar = 0;
            if (announce) {
                aerr[0] = 0;
                ar = announce(j->title, j->message, aerr, sizeof aerr,
                              announce_ctx);
                if (ar == 0) {
                    aerr[0] = 0;
                } else if (!aerr[0]) {
                    snprintf(aerr, sizeof aerr, "%s",
                             ar == 1 ? "no TTS/audio output available"
                                     : "announcement failed");
                }
            }
            HistEvent he;
            memset(&he, 0, sizeof he);
            he.at = now;
            he.id = j->id;
            he.title = strdup(j->title);
            he.message = strdup(j->message);
            he.due = is_trigger ? now : j->due;
            he.next = next;
            he.missed = missed;
            he.watch = is_watch ? strdup(j->watch) : NULL;
            he.web = is_web ? strdup(j->web) : NULL;
            he.event = is_event ? strdup(j->event) : NULL;
            snprintf(he.notify, sizeof he.notify, "%s",
                     nr == 0 ? "sent" : nr == 1 ? "unavailable" : "failed");
            he.error = strdup(nerr);
            if (!he.title || !he.message || !he.error ||
                (is_watch && !he.watch) || (is_web && !he.web) ||
                (is_event && !he.event)) {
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
            if (announce) {
                if (ar == 0) {
                    bad |= kl_buf_s(&outb, "; spoken") != 0;
                } else if (ar == 1) {
                    bad |= kl_buf_addf(&outb, "; speak unavailable: %s",
                                       aerr) != 0;
                } else {
                    bad |= kl_buf_addf(&outb, "; speak failed: %s", aerr) != 0;
                }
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
            if (announce) {
                if (ar == 0) st.spoken++;
                else st.speak_failed++;
            }
            if (is_trigger) {
                j->last_fired = now;
                if (j->fired < SCHED_MAX_ID) j->fired++;
                j->updated = now;
            } else if (is_cron) {
                if (next <= 0) {
                    j->drop = 1;
                } else {
                    j->due = next;
                    j->last_fired = now;
                    if (j->fired < SCHED_MAX_ID) j->fired++;
                    j->updated = now;
                }
            } else if (j->every > 0) {
                j->due = next;
                j->last_fired = now;
                if (j->fired < SCHED_MAX_ID) j->fired++;
                j->updated = now;
            } else {
                j->drop = 1;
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
                             "\"next_due\":%lld,\"spoken\":%d,"
                             "\"speak_failed\":%d}\n",
                        st.fired, st.notified, st.notify_failed, st.missed,
                        st.next_due, st.spoken, st.speak_failed) != 0) {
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

static char *sched_view_dup(const char *s) {
    return s ? strdup(s) : NULL;
}

void agent_schedule_snapshot_free(AgentScheduleSnapshot *s) {
    if (!s) return;
    for (int i = 0; i < s->njobs; i++) {
        AgentScheduleJobInfo *j = &s->jobs[i];
        free(j->title); free(j->message);
        free(j->cron); free(j->watch); free(j->web);
        free(j->event); free(j->event_sig);
    }
    for (int i = 0; i < s->nhistory; i++) {
        AgentScheduleHistInfo *h = &s->history[i];
        free(h->title); free(h->message);
        free(h->watch); free(h->web); free(h->event); free(h->error);
    }
    free(s->jobs);
    free(s->history);
    memset(s, 0, sizeof *s);
}

int agent_schedule_snapshot(long long now, int history_limit,
                            AgentScheduleSnapshot *out, char **err) {
    if (out) memset(out, 0, sizeof *out);
    if (err) *err = NULL;
    if (!out) return sched_err(err, "ERROR: invalid snapshot output.");
    if (now <= 0)
        return sched_err(err, "ERROR: invalid current time.");
    char *dir = sched_dir();
    if (!dir)
        return sched_err(err, "ERROR: cannot locate schedule directory "
                             "(set HOME, XDG_DATA_HOME or KEPLER_SCHEDULE_DIR).");
    JobList jobs;
    HistList hist;
    memset(&hist, 0, sizeof hist);
    if (load_jobs(dir, &jobs, err) != 0) {
        free(dir);
        return -1;
    }
    if (load_history(dir, &hist, err) != 0) {
        jobs_free(&jobs);
        free(dir);
        return -1;
    }
    free(dir);
    AgentScheduleSnapshot snap;
    memset(&snap, 0, sizeof snap);
    if (jobs.n > 0) {
        snap.jobs = calloc((size_t)jobs.n, sizeof *snap.jobs);
        if (!snap.jobs) goto oom_cleanup;
    }
    for (int i = 0; i < jobs.n; i++) {
        const SchedJob *src = &jobs.v[i];
        AgentScheduleJobInfo *dst = &snap.jobs[i];
        snap.njobs = i + 1;
        dst->id = src->id;
        dst->due = src->due;
        dst->every = src->every;
        dst->created = src->created;
        dst->updated = src->updated;
        dst->last_fired = src->last_fired;
        dst->fired = src->fired;
        dst->title = sched_view_dup(src->title);
        dst->message = sched_view_dup(src->message);
        dst->cron = sched_view_dup(src->cron);
        dst->watch = sched_view_dup(src->watch);
        dst->web = sched_view_dup(src->web);
        dst->event = sched_view_dup(src->event);
        dst->event_sig = sched_view_dup(src->event_sig);
        if ((src->title && !dst->title) || (src->message && !dst->message) ||
            (src->cron && !dst->cron) || (src->watch && !dst->watch) ||
            (src->web && !dst->web) || (src->event && !dst->event) ||
            (src->event_sig && !dst->event_sig))
            goto oom_cleanup;
    }
    int hstart = 0;
    if (history_limit > 0 && hist.n > history_limit)
        hstart = hist.n - history_limit;
    int hcount = hist.n - hstart;
    if (hcount > 0) {
        snap.history = calloc((size_t)hcount, sizeof *snap.history);
        if (!snap.history) goto oom_cleanup;
    }
    for (int i = hstart; i < hist.n; i++) {
        const HistEvent *src = &hist.v[i];
        AgentScheduleHistInfo *dst = &snap.history[snap.nhistory];
        snap.nhistory++;
        dst->at = src->at;
        dst->id = src->id;
        dst->due = src->due;
        dst->next = src->next;
        dst->missed = src->missed;
        snprintf(dst->notify, sizeof dst->notify, "%s", src->notify);
        dst->title = sched_view_dup(src->title);
        dst->message = sched_view_dup(src->message);
        dst->watch = sched_view_dup(src->watch);
        dst->web = sched_view_dup(src->web);
        dst->event = sched_view_dup(src->event);
        dst->error = sched_view_dup(src->error);
        if ((src->title && !dst->title) || (src->message && !dst->message) ||
            (src->watch && !dst->watch) || (src->web && !dst->web) ||
            (src->event && !dst->event) || (src->error && !dst->error))
            goto oom_cleanup;
    }
    jobs_free(&jobs);
    hist_free(&hist);
    *out = snap;
    return 0;
oom_cleanup:
    agent_schedule_snapshot_free(&snap);
    jobs_free(&jobs);
    hist_free(&hist);
    return sched_err(err, "ERROR: out of memory.");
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
