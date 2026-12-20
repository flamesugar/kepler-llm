// schedule_cli.c — `kepler schedule` add/list/cancel/run/log/next/path and
// the foreground `kepler daemon` loop over the local reminder store.
#define _POSIX_C_SOURCE 200809L

#include "schedule_cli.h"
#include "schedule_speak.h"
#include "planner_serve.h"
#include "../src/agent_tools_internal.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static void cli_err(const char *fmt, ...) {
    fputs("kepler schedule: ", stderr);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

static void api_err(const char *err) {
    const char *s = err ? err : "unknown error";
    if (!strncmp(s, "ERROR: ", 7)) s += 7;
    cli_err("%s", s);
}

static void json_string(FILE *f, const char *s) {
    fputc('"', f);
    kl_json_fput(f, s ? s : "");
    fputc('"', f);
}

static void print_message(const char *msg) {
    fputs(msg ? msg : "", stdout);
    size_t n = msg ? strlen(msg) : 0;
    if (n == 0 || msg[n - 1] != '\n') fputc('\n', stdout);
}

static void fmt_time(long long t, char *out, size_t cap) {
    time_t tt = (time_t)t;
    struct tm tm;
    if (!gmtime_r(&tt, &tm) || !strftime(out, cap, "%Y-%m-%d %H:%M UTC", &tm))
        snprintf(out, cap, "?");
}

static int parse_ll(const char *s, long long *out) {
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end) return -1;
    *out = v;
    return 0;
}

// True when `name` is set to a non-empty value that does not start with '0'.
static int env_flag_on(const char *name) {
    const char *v = getenv(name);
    return v && *v && *v != '0';
}

static int parse_limit(const char *s, int max, int *out, const char *cmd) {
    long long v = 0;
    if (parse_ll(s, &v) != 0 || v < 1 || v > max) {
        cli_err("%s: limit must be an integer between 1 and %d: %s",
                cmd, max, s ? s : "");
        return -1;
    }
    *out = (int)v;
    return 0;
}

// Parse a duration like 30, 30s, 5m, 2h, 1d or 1w into seconds.
static int parse_duration(const char *s, int allow_zero, long long *out) {
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || v < 0) return -1;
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

static int cmd_add(int argc, char **argv, int json) {
    const char *title = NULL, *message = NULL, *cron = NULL, *watch = NULL,
               *web = NULL, *event = NULL;
    long long in = 0, at = 0, every = 0;
    int have_in = 0, have_at = 0, have_every = 0, have_cron = 0,
        have_watch = 0, have_web = 0, have_event = 0, endopts = 0;
    KlBuf pos = {0};
    int rc = 1;

    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!endopts && !strcmp(a, "--")) { endopts = 1; continue; }
        if (!endopts && !strcmp(a, "--json")) { json = 1; continue; }
        if (!endopts && (!strcmp(a, "--title") || !strcmp(a, "-t"))) {
            if (++i >= argc) { cli_err("add: --title needs a value"); goto done; }
            title = argv[i];
            continue;
        }
        if (!endopts && (!strcmp(a, "--message") || !strcmp(a, "-m") ||
                         !strcmp(a, "--body"))) {
            if (++i >= argc) { cli_err("add: --message needs a value"); goto done; }
            message = argv[i];
            continue;
        }
        if (!endopts && !strcmp(a, "--cron")) {
            if (++i >= argc) { cli_err("add: --cron needs a value"); goto done; }
            if (have_cron) { cli_err("add: --cron given twice"); goto done; }
            cron = argv[i];
            have_cron = 1;
            continue;
        }
        if (!endopts && !strcmp(a, "--watch")) {
            if (++i >= argc) { cli_err("add: --watch needs a value"); goto done; }
            if (have_watch) { cli_err("add: --watch given twice"); goto done; }
            watch = argv[i];
            have_watch = 1;
            continue;
        }
        if (!endopts && !strcmp(a, "--web")) {
            if (++i >= argc) { cli_err("add: --web needs a value"); goto done; }
            if (have_web) { cli_err("add: --web given twice"); goto done; }
            web = argv[i];
            have_web = 1;
            continue;
        }
        if (!endopts && !strcmp(a, "--event")) {
            if (++i >= argc) { cli_err("add: --event needs a value"); goto done; }
            if (have_event) { cli_err("add: --event given twice"); goto done; }
            event = argv[i];
            have_event = 1;
            continue;
        }
        if (!endopts && !strcmp(a, "--in")) {
            if (++i >= argc) { cli_err("add: --in needs a value"); goto done; }
            if (parse_duration(argv[i], 1, &in) != 0) {
                cli_err("add: invalid --in duration: %s (use seconds or s/m/h/d/w)",
                        argv[i]);
                goto done;
            }
            have_in = 1;
            continue;
        }
        if (!endopts && !strcmp(a, "--at")) {
            if (++i >= argc) { cli_err("add: --at needs a value"); goto done; }
            if (parse_ll(argv[i], &at) != 0 || at <= 0) {
                cli_err("add: --at must be a positive Unix timestamp: %s",
                        argv[i]);
                goto done;
            }
            have_at = 1;
            continue;
        }
        if (!endopts && !strcmp(a, "--every")) {
            if (++i >= argc) { cli_err("add: --every needs a value"); goto done; }
            if (parse_duration(argv[i], 1, &every) != 0) {
                cli_err("add: invalid --every duration: %s (use seconds or s/m/h/d/w)",
                        argv[i]);
                goto done;
            }
            have_every = 1;
            continue;
        }
        if (!endopts && a[0] == '-' && a[1]) {
            cli_err("add: unknown option: %s", a);
            goto done;
        }
        if (pos.n && kl_buf_c(&pos, ' ') != 0) {
            cli_err("out of memory");
            goto done;
        }
        if (kl_buf_s(&pos, a) != 0) {
            cli_err("out of memory");
            goto done;
        }
    }
    (void)have_every;
    if (message && pos.n > 0) {
        cli_err("add: give either the message positionally or with --message, not both");
        goto done;
    }
    const char *msg = message ? message : (pos.p ? pos.p : "");
    if (!*msg) {
        cli_err("add needs a MESSAGE (positional or --message)");
        goto done;
    }
    if (have_in && have_at) {
        cli_err("add: use either --in or --at, not both");
        goto done;
    }
    if (have_cron && (have_in || have_at)) {
        cli_err("add: use either --cron or --in/--at, not both");
        goto done;
    }
    if (have_cron && have_every) {
        cli_err("add: use either --cron or --every, not both");
        goto done;
    }
    if (have_watch && have_web) {
        cli_err("add: use either --watch or --web, not both");
        goto done;
    }
    if (have_watch && (have_in || have_at || have_cron || have_every)) {
        cli_err("add: use either --watch or --in/--at/--cron/--every, not both");
        goto done;
    }
    if (have_web && (have_in || have_at || have_cron || have_every)) {
        cli_err("add: use either --web or --in/--at/--cron/--every, not both");
        goto done;
    }
    if (have_event && (have_watch || have_web)) {
        cli_err("add: use either --event or --watch/--web, not both");
        goto done;
    }
    if (have_event && (have_in || have_at || have_cron || have_every)) {
        cli_err("add: use either --event or --in/--at/--cron/--every, not both");
        goto done;
    }
    if (!have_in && !have_at && !have_cron && !have_watch && !have_web &&
        !have_event) {
        cli_err("add needs --in SECONDS or --at TIMESTAMP "
                "(or --cron EXPR, --watch PATH, --web URL or --event SPEC)");
        goto done;
    }
    long long now = (long long)time(NULL);
    long long due = at;
    if (have_in) {
        if (in > LLONG_MAX - now) {
            cli_err("add: --in is too large");
            goto done;
        }
        due = now + in;
    }
    char *out = NULL, *err = NULL;
    long long id = 0;
    int arc = have_event
        ? agent_schedule_add_event(title, msg, event, now, &id, json, &out,
                                   &err)
        : have_watch
          ? agent_schedule_add_watch(title, msg, watch, now, &id, json, &out,
                                     &err)
          : have_web
            ? agent_schedule_add_web(title, msg, web, now, &id, json, &out,
                                     &err)
            : have_cron
              ? agent_schedule_add_cron(title, msg, cron, now, &id, json, &out,
                                        &err)
              : agent_schedule_add(title, msg, due, every, now, &id, json, &out,
                                   &err);
    if (arc != 0) {
        api_err(err);
        free(err);
        goto done;
    }
    free(err);
    print_message(out);
    free(out);
    rc = 0;
done:
    kl_buf_free(&pos);
    return rc;
}

static int cmd_cancel(int argc, char **argv, int json) {
    const char *ids = NULL;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if ((!strcmp(a, "--id") || !strcmp(a, "-i"))) {
            if (++i >= argc) { cli_err("cancel: --id needs a value"); return 1; }
            if (ids) { cli_err("cancel: reminder id given twice"); return 1; }
            ids = argv[i];
        } else if (a[0] == '-' && a[1]) {
            cli_err("cancel: unknown option: %s", a);
            return 1;
        } else if (!ids) {
            ids = a;
        } else {
            cli_err("cancel: unexpected argument: %s", a);
            return 1;
        }
    }
    if (!ids) {
        cli_err("cancel needs a reminder ID (see `kepler schedule list`)");
        return 1;
    }
    long long id = 0;
    if (parse_ll(ids, &id) != 0 || id <= 0) {
        cli_err("cancel: reminder id must be a positive integer: %s", ids);
        return 1;
    }
    char *out = NULL, *err = NULL;
    if (agent_schedule_cancel(id, json, &out, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    print_message(out);
    free(out);
    return 0;
}

static int cmd_list(int argc, char **argv, int json) {
    int limit = 0, want_limit = 0, history = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--history") || !strcmp(a, "--log")) history = 1;
        else if (!strcmp(a, "--limit") || !strcmp(a, "-n")) {
            if (++i >= argc) { cli_err("list: --limit needs a value"); return 1; }
            if (parse_limit(argv[i], AGENT_SCHEDULE_MAX_JOBS, &limit, "list") != 0)
                return 1;
            want_limit = 1;
        } else if (a[0] == '-' && a[1]) {
            cli_err("list: unknown option: %s", a);
            return 1;
        } else {
            cli_err("list: unexpected argument: %s", a);
            return 1;
        }
    }
    (void)want_limit;
    char *out = NULL, *err = NULL;
    if (agent_schedule_list((long long)time(NULL), limit, history, json, &out,
                            &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    print_message(out);
    free(out);
    return 0;
}

static int cmd_run(int argc, char **argv, int json) {
    int speak = env_flag_on("KEPLER_SCHEDULE_SPEAK");
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else if (!strcmp(argv[i], "--speak")) speak = 1;
        else {
            cli_err("run: unexpected argument: %s", argv[i]);
            return 1;
        }
    }
    char *out = NULL, *err = NULL;
    AgentScheduleRunStats st;
    if (agent_schedule_run_ex((long long)time(NULL), &st, json,
                              speak ? schedule_speak_callback : NULL, NULL,
                              &out, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    if (!json && st.fired == 0) {
        fputs("(no reminders due)\n", stdout);
    } else {
        print_message(out);
    }
    free(out);
    return 0;
}

static int cmd_log(int argc, char **argv, int json) {
    int limit = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--limit") || !strcmp(a, "-n")) {
            if (++i >= argc) { cli_err("log: --limit needs a value"); return 1; }
            if (parse_limit(argv[i], 500, &limit, "log") != 0) return 1;
        } else if (a[0] == '-' && a[1]) {
            cli_err("log: unknown option: %s", a);
            return 1;
        } else {
            cli_err("log: unexpected argument: %s", a);
            return 1;
        }
    }
    char *out = NULL, *err = NULL;
    if (agent_schedule_log(limit, json, &out, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    print_message(out);
    free(out);
    return 0;
}

static int cmd_next(int argc, char **argv, int json) {
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else {
            cli_err("next: unexpected argument: %s", argv[i]);
            return 1;
        }
    }
    long long due = 0;
    char *err = NULL;
    if (agent_schedule_next(&due, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    if (json) {
        printf("{\"next_due\":%lld}\n", due);
    } else if (due > 0) {
        char tb[40];
        fmt_time(due, tb, sizeof tb);
        printf("%s\n", tb);
    } else {
        puts("(no scheduled reminders)");
    }
    return 0;
}

static int cmd_path(int argc, char **argv, int json) {
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else {
            cli_err("path: unexpected argument: %s", argv[i]);
            return 1;
        }
    }
    char *path = NULL, *err = NULL;
    if (agent_schedule_path(&path, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    if (json) {
        fputs("{\"path\":", stdout);
        json_string(stdout, path);
        fputs("}\n", stdout);
    } else {
        printf("%s\n", path);
    }
    free(path);
    return 0;
}

// `kepler planner [--month YYYY-MM] [--out FILE] [--open] [--json]`:
// render a self-contained HTML dashboard from the schedule and queue stores.
static int mkdir_parents(const char *path) {
    if (!path || !strchr(path, '/')) return 0;
    char *dir = strdup(path);
    if (!dir) return -1;
    char *slash = strrchr(dir, '/');
    if (slash == dir) { free(dir); return 0; }
    *slash = 0;
    for (char *p = dir + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
            int e = errno;
            free(dir);
            errno = e;
            return -1;
        }
        *p = '/';
    }
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
        int e = errno;
        free(dir);
        errno = e;
        return -1;
    }
    free(dir);
    return 0;
}

static int write_planner_file(const char *path, const char *data, size_t len) {
    if (!strcmp(path, "-")) {
        int rc = (len && fwrite(data, 1, len, stdout) != len) ? -1 : 0;
        if (fflush(stdout) != 0) rc = -1;
        return rc;
    }
    if (mkdir_parents(path) != 0) return -1;
    char *tmpl = kl_asprintf("%s.tmp-XXXXXX", path);
    if (!tmpl) { errno = ENOMEM; return -1; }
    int fd = mkstemp(tmpl);
    if (fd < 0) { free(tmpl); return -1; }
    int bad = 0;
    if (fchmod(fd, 0644) != 0) bad = 1;
    if (!bad && len && kl_write_all(fd, data, len) != 0) bad = 1;
    int e = bad ? errno : 0;
    if (close(fd) != 0 && !bad) { bad = 1; e = errno; }
    if (!bad && rename(tmpl, path) != 0) { bad = 1; e = errno; }
    if (bad) unlink(tmpl);
    free(tmpl);
    if (bad) { errno = e ? e : EIO; return -1; }
    return 0;
}

static int open_planner_file(const char *path, char **err) {
    pid_t pid = fork();
    if (pid < 0) {
        if (err) *err = kl_asprintf("ERROR: cannot fork to open planner: %s.",
                                    strerror(errno));
        return -1;
    }
    if (pid == 0) {
        char *av[] = { "xdg-open", (char *)path, NULL };
        execvp(av[0], av);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (err) *err = kl_asprintf("ERROR: xdg-open could not open %s.", path);
        return -1;
    }
    return 0;
}

int planner_cmd(int argc, char **argv, int json) {
    long long now = (long long)time(NULL);
    struct tm ltm;
    time_t tt = (time_t)now;
    if (!localtime_r(&tt, &ltm)) {
        cli_err("planner: cannot read local time");
        return 1;
    }
    int year = ltm.tm_year + 1900, month = ltm.tm_mon + 1;
    const char *out = NULL, *month_arg = NULL;
    int do_open = 0, do_serve = 0, have_port = 0, port_arg = 8765;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) { json = 1; continue; }
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            fputs("usage: kepler planner [--month YYYY-MM] [--out FILE] "
                  "[--open] [--json]\n"
                  "       kepler planner --serve [--port N] [--json]\n"
                  "\n"
                  "Renders a self-contained HTML dashboard of local reminders\n"
                  "(month calendar and upcoming jobs), system/file/web triggers,\n"
                  "the persistent task queue and firing history. Without --out\n"
                  "it writes ~/.local/share/kepler/planner.html; --out - prints\n"
                  "the HTML to stdout; --open launches xdg-open on the file.\n"
                  "--serve starts a loopback-only interactive web UI on\n"
                  "127.0.0.1 (default port 8765, 0 picks a free port) with\n"
                  "forms to add/cancel reminders and manage the task queue.\n"
                  "--json prints {\"format\":\"kepler-planner-serve\",\"url\":...,\n"
                  "\"port\":N} when serving, or the file result otherwise.\n",
                  stdout);
            return 0;
        }
        if (!strcmp(a, "--month")) {
            if (++i >= argc) { cli_err("planner: --month needs YYYY-MM"); return 1; }
            month_arg = argv[i];
            continue;
        }
        if (!strcmp(a, "--out") || !strcmp(a, "-o")) {
            if (++i >= argc) { cli_err("planner: --out needs a file path"); return 1; }
            out = argv[i];
            continue;
        }
        if (!strcmp(a, "--open")) { do_open = 1; continue; }
        if (!strcmp(a, "--serve")) { do_serve = 1; continue; }
        if (!strcmp(a, "--port")) {
            if (++i >= argc) { cli_err("planner: --port needs a number"); return 1; }
            char *end = NULL;
            errno = 0;
            long v = strtol(argv[i], &end, 10);
            if (errno || !end || end == argv[i] || *end || v < 0 || v > 65535) {
                cli_err("planner: --port must be 0..65535: %s", argv[i]);
                return 1;
            }
            port_arg = (int)v;
            have_port = 1;
            continue;
        }
        cli_err("planner: unexpected argument: %s", a);
        return 1;
    }
    if (do_serve) {
        if (out || do_open) {
            cli_err("planner: --serve cannot be combined with --out or --open");
            return 1;
        }
        if (month_arg) {
            cli_err("planner: --serve cannot be combined with --month "
                    "(use the month links in the page)");
            return 1;
        }
        return planner_serve_run(port_arg, json);
    }
    if (have_port) {
        cli_err("planner: --port requires --serve");
        return 1;
    }
    if (month_arg) {
        int y = 0, m = 0, used = 0;
        if (sscanf(month_arg, "%4d-%2d%n", &y, &m, &used) != 2 ||
            month_arg[used] != 0 || y < 1970 || y > 9999 || m < 1 || m > 12) {
            cli_err("planner: --month must be YYYY-MM (e.g. 2026-12): %s",
                    month_arg);
            return 1;
        }
        year = y;
        month = m;
    }
    char *path = out ? strdup(out) : NULL;
    if (!out) {
        const char *xdg = getenv("XDG_DATA_HOME");
        const char *home = getenv("HOME");
        if (xdg && *xdg) path = kl_asprintf("%s/kepler/planner.html", xdg);
        else if (home && *home)
            path = kl_asprintf("%s/.local/share/kepler/planner.html", home);
        if (!path) {
            cli_err("planner: cannot locate output path "
                    "(set HOME, XDG_DATA_HOME or --out)");
            return 1;
        }
    }
    if (!strcmp(path, "-") && do_open) {
        cli_err("planner: --open needs a file, not --out -");
        free(path);
        return 1;
    }
    AgentScheduleSnapshot sched;
    AgentQueueSnapshot queue;
    memset(&sched, 0, sizeof sched);
    memset(&queue, 0, sizeof queue);
    char *err = NULL;
    if (agent_schedule_snapshot(now, 100, &sched, &err) != 0 ||
        agent_queue_snapshot(now, NULL, &queue, &err) != 0) {
        api_err(err);
        free(err);
        agent_schedule_snapshot_free(&sched);
        agent_queue_snapshot_free(&queue);
        free(path);
        return 1;
    }
    char *html = agent_planner_render_html(now, year, month, &sched, &queue, &err);
    agent_schedule_snapshot_free(&sched);
    agent_queue_snapshot_free(&queue);
    if (!html) {
        api_err(err);
        free(err);
        free(path);
        return 1;
    }
    if (write_planner_file(path, html, strlen(html)) != 0) {
        cli_err("planner: cannot write %s: %s", path, strerror(errno));
        free(html);
        free(path);
        return 1;
    }
    free(html);
    if (!strcmp(path, "-")) {
        free(path);
        return 0;
    }
    if (json) {
        fputs("{\"format\":\"kepler-planner\",\"path\":", stdout);
        json_string(stdout, path);
        printf(",\"month\":\"%04d-%02d\"}\n", year, month);
    } else {
        printf("planner: %s\n", path);
    }
    int rc = 0;
    if (do_open) {
        char *oerr = NULL;
        if (open_planner_file(path, &oerr) != 0) {
            api_err(oerr);
            free(oerr);
            rc = 1;
        }
    }
    free(path);
    return rc;
}

static void usage(FILE *f) {
    fputs(
        "usage: kepler schedule <command> [options]\n"
        "  list [--limit N] [--history] [--json]\n"
        "  add MESSAGE|--message TEXT\n"
        "      (--in DURATION | --at UNIX_TIME | --cron EXPR | --watch PATH |\n"
        "       --web URL | --event SPEC)\n"
        "      [--title TITLE] [--every DURATION] [--json]\n"
        "  cancel ID [--json]\n"
        "  run [--speak] [--json]             fire due reminders once\n"
        "  log [--limit N] [--json]           fired-reminder history\n"
        "  next [--json]                      earliest pending due time\n"
        "  path [--json]\n"
        "  daemon [--interval DURATION] [--speak] [--json]  foreground loop\n"
        "  help\n"
        "\n"
        "`kepler planner [--month YYYY-MM] [--out FILE] [--open]` renders a\n"
        "visual HTML dashboard of reminders, triggers, queue and history;\n"
        "`kepler planner --serve [--port N]` serves an interactive loopback UI.\n"
        "\n"
        "Durations accept seconds or s/m/h/d/w suffixes (e.g. 30m, 2h).\n"
        "--cron takes a 5-field expression \"min hour day month weekday\" in\n"
        "local time (or @hourly/@daily/@weekly/@monthly/@yearly) and cannot\n"
        "be combined with --in/--at/--every. --watch PATH arms a reminder on\n"
        "file metadata changes (cannot be combined with --in/--at/--cron/\n"
        "--every). --web URL polls a page and fires when its readable text\n"
        "changes (cannot be combined with --in/--at/--cron/--watch/--every).\n"
        "--event SPEC triggers on system state changes: proc:NAME (process\n"
        "running/stopped), power:ac (AC online/offline) or net:IFACE (link\n"
        "up/down); cannot be combined with --in/--at/--cron/--every/--watch/\n"
        "--web.\n"
        "Reminders are stored in local JSONL (default\n"
        "~/.local/share/kepler/schedule/, override KEPLER_SCHEDULE_DIR).\n"
        "`run` and `daemon` deliver due reminders with notify-send and log\n"
        "them to history; missed repeats collapse into one firing.\n"
        "--speak (or KEPLER_SCHEDULE_SPEAK=1) also announces fired reminders\n"
        "through the native VITS voice and audio backend; in daemon mode\n"
        "speech runs on a background queue so reminders and watchdog\n"
        "heartbeats keep flowing.\n",
        f);
}

int schedule_cmd(int argc, char **argv, int json) {
    if (argc <= 0) return cmd_list(0, NULL, json);
    if (!strcmp(argv[0], "--json")) return schedule_cmd(argc - 1, argv + 1, 1);
    const char *sub = argv[0];
    if (!strcmp(sub, "list") || !strcmp(sub, "ls"))
        return cmd_list(argc - 1, argv + 1, json);
    if (!strcmp(sub, "add") || !strcmp(sub, "remind") ||
        !strcmp(sub, "at"))
        return cmd_add(argc - 1, argv + 1, json);
    if (!strcmp(sub, "cancel") || !strcmp(sub, "rm") ||
        !strcmp(sub, "delete"))
        return cmd_cancel(argc - 1, argv + 1, json);
    if (!strcmp(sub, "run") || !strcmp(sub, "tick") ||
        !strcmp(sub, "check"))
        return cmd_run(argc - 1, argv + 1, json);
    if (!strcmp(sub, "log") || !strcmp(sub, "history"))
        return cmd_log(argc - 1, argv + 1, json);
    if (!strcmp(sub, "next"))
        return cmd_next(argc - 1, argv + 1, json);
    if (!strcmp(sub, "path") || !strcmp(sub, "where"))
        return cmd_path(argc - 1, argv + 1, json);
    if (!strcmp(sub, "daemon"))
        return schedule_daemon_cmd(argc - 1, argv + 1, json);
    if (!strcmp(sub, "help") || !strcmp(sub, "-h") || !strcmp(sub, "--help")) {
        usage(stdout);
        return 0;
    }
    cli_err("unknown command: %s", sub);
    usage(stderr);
    return 1;
}

// ---- foreground daemon -----------------------------------------------------

static volatile sig_atomic_t g_sched_stop;
static pthread_mutex_t g_print_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_queue_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_queue_cv = PTHREAD_COND_INITIALIZER;
static int g_queue_tick;
static int g_queue_stop;
static int g_queue_rc;
static volatile sig_atomic_t g_queue_cancel;

static void sched_stop_handler(int sig) {
    (void)sig;
    g_sched_stop = 1;
    g_queue_cancel = 1;
}

static void print_stdout_locked(const char *s) {
    if (!s) return;
    pthread_mutex_lock(&g_print_mu);
    fputs(s, stdout);
    fflush(stdout);
    pthread_mutex_unlock(&g_print_mu);
}

typedef struct {
    int json;
} DaemonQueueArg;

// Queue worker thread: runs due background tasks while the main loop keeps
// delivering reminders and systemd watchdog heartbeats. The thread is the
// only reader/writer of the queue for the daemon lifetime; store mutations
// still use queue.lock so `kepler queue list/show/add/cancel` remain safe.
static void *daemon_queue_worker(void *arg) {
    DaemonQueueArg *qa = arg;
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGINT);
    sigaddset(&set, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &set, NULL);
    for (;;) {
        pthread_mutex_lock(&g_queue_mu);
        while (!g_queue_tick && !g_queue_stop && !g_queue_cancel)
            pthread_cond_wait(&g_queue_cv, &g_queue_mu);
        int stop = g_queue_stop || g_queue_cancel;
        int run = !stop && g_queue_tick;
        g_queue_tick = 0;
        pthread_mutex_unlock(&g_queue_mu);
        if (stop) break;
        if (!run) continue;
        char *qout = NULL, *qerr = NULL;
        AgentQueueRunStats qst;
        long long now = (long long)time(NULL);
        if (agent_queue_run_locked(now, 0, qa->json, &qst, &qout, &qerr) != 0) {
            const char *qs = qerr ? qerr : "unknown error";
            if (!strncmp(qs, "ERROR: ", 7)) qs += 7;
            pthread_mutex_lock(&g_print_mu);
            fprintf(stderr, "kepler daemon: queue: %s\n", qs);
            fflush(stderr);
            pthread_mutex_unlock(&g_print_mu);
            free(qerr);
            free(qout);
            pthread_mutex_lock(&g_queue_mu);
            g_queue_rc = 1;
            pthread_mutex_unlock(&g_queue_mu);
            break;
        }
        free(qerr);
        if (qout && (qst.ran > 0 || qst.recovered > 0))
            print_stdout_locked(qout);
        free(qout);
    }
    return NULL;
}

// Best-effort sd_notify(3) equivalent: send one datagram state line to the
// $NOTIFY_SOCKET unix socket (filesystem path or "@abstract" name) without
// linking libsystemd. Returns 0 when no socket is configured or on success.
static int sd_notify_send(const char *state) {
    const char *sock = getenv("NOTIFY_SOCKET");
    if (!sock || !*sock) return 0;
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    size_t len = strlen(sock);
    socklen_t alen;
    if (sock[0] == '@') {
        if (len > sizeof sa.sun_path) { errno = EINVAL; return -1; }
        sa.sun_path[0] = '\0';
        memcpy(sa.sun_path + 1, sock + 1, len - 1);
        alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + len);
    } else {
        if (len >= sizeof sa.sun_path) { errno = EINVAL; return -1; }
        memcpy(sa.sun_path, sock, len + 1);
        alen = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + len + 1);
    }
    int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    ssize_t n;
    do {
        n = sendto(fd, state, strlen(state), MSG_NOSIGNAL,
                   (struct sockaddr *)&sa, alen);
    } while (n < 0 && errno == EINTR);
    int e = errno;
    close(fd);
    errno = e;
    return n < 0 ? -1 : 0;
}

// Half the watchdog period from $WATCHDOG_USEC, in milliseconds, or 0 when
// systemd did not request a watchdog. Invalid or tiny values are ignored.
static long long watchdog_half_ms(void) {
    const char *s = getenv("WATCHDOG_USEC");
    if (!s || !*s) return 0;
    errno = 0;
    char *end = NULL;
    long long usec = strtoll(s, &end, 10);
    if (errno || end == s || *end || usec <= 0) return 0;
    long long ms = usec / 2000;
    if (ms < 10) ms = 10;
    return ms;
}

static void daemon_sleep(long long seconds) {
    long long remain_ms = seconds * 1000;
    long long hb_ms = watchdog_half_ms();
    while (!g_sched_stop && remain_ms > 0) {
        long long chunk = remain_ms;
        if (hb_ms > 0 && chunk > hb_ms) chunk = hb_ms;
        struct timespec ts;
        ts.tv_sec = (time_t)(chunk / 1000);
        ts.tv_nsec = (long)((chunk % 1000) * 1000000L);
        while (!g_sched_stop && nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
        if (g_sched_stop) break;
        remain_ms -= chunk;
        if (hb_ms > 0 && remain_ms > 0) sd_notify_send("WATCHDOG=1");
    }
}

static int daemon_usage_error(const char *msg, const char *arg) {
    if (arg) cli_err("%s: %s", msg, arg);
    else cli_err("%s", msg);
    fputs("usage: kepler daemon [--interval DURATION] [--speak] [--json]\n", stderr);
    return 1;
}

int schedule_daemon_cmd(int argc, char **argv, int json) {
    long long interval = 30;
    int speak = env_flag_on("KEPLER_SCHEDULE_SPEAK");
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--speak")) speak = 1;
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            fputs("usage: kepler daemon [--interval DURATION] [--speak] [--json]\n"
                  "\n"
                  "Runs due reminders and queued tasks in a foreground loop\n"
                  "(default interval 30s, min 1s, max 24h). Queued tasks run\n"
                  "on a background worker thread so reminders and watchdog\n"
                  "heartbeats keep flowing; Ctrl-C/SIGTERM interrupts a\n"
                  "running child and leaves its task pending. Only one daemon\n"
                  "can run per schedule directory (daemon.lock); while\n"
                  "running it also holds the queue worker lock (worker.lock)\n"
                  "and recovers tasks left running by a crashed worker. Under\n"
                  "systemd (NOTIFY_SOCKET set) it sends READY=1, WATCHDOG=1\n"
                  "heartbeats honoring WATCHDOG_USEC, and STOPPING=1 on exit.\n"
                  "--speak (or KEPLER_SCHEDULE_SPEAK=1) reads fired reminders\n"
                  "aloud through the native voice on a background queue.\n", stdout);
            return 0;
        } else if (!strcmp(a, "--interval") || !strcmp(a, "-i")) {
            if (++i >= argc) return daemon_usage_error("--interval needs a value", NULL);
            if (parse_duration(argv[i], 0, &interval) != 0 ||
                interval < 1 || interval > 86400)
                return daemon_usage_error("--interval must be between 1s and 24h",
                                          argv[i]);
        } else {
            return daemon_usage_error("unknown option", a);
        }
    }

    char *err = NULL;
    int lock = agent_schedule_daemon_lock(&err);
    if (lock < 0) {
        api_err(err);
        free(err);
        return 1;
    }
    // Hold the queue worker lock for the daemon lifetime so explicit one-shot
    // `kepler queue run` workers do not race us. If another worker already
    // owns it, keep serving reminders and report why the queue is disabled.
    int qlock = agent_queue_worker_lock(&err);
    if (qlock < 0) {
        const char *qs = err ? err : "unknown error";
        if (!strncmp(qs, "ERROR: ", 7)) qs += 7;
        fprintf(stderr, "kepler daemon: queue disabled: %s\n", qs);
        free(err);
        err = NULL;
    }
    char *path = NULL;
    if (agent_schedule_path(&path, &err) != 0) {
        api_err(err);
        free(err);
        if (qlock >= 0) close(qlock);
        close(lock);
        return 1;
    }
    SchedSpeakQueue *speakq = NULL;
    if (speak) {
        speakq = schedule_speak_queue_new(16);
        if (!speakq) {
            cli_err("cannot start the speech queue");
            free(path);
            if (qlock >= 0) close(qlock);
            close(lock);
            return 1;
        }
    }

    g_sched_stop = 0;
    g_queue_cancel = 0;
    pthread_mutex_lock(&g_queue_mu);
    g_queue_tick = 0;
    g_queue_stop = 0;
    g_queue_rc = 0;
    pthread_mutex_unlock(&g_queue_mu);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = sched_stop_handler;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGINT, &sa, NULL) != 0 ||
        sigaction(SIGTERM, &sa, NULL) != 0) {
        cli_err("cannot install signal handlers: %s", strerror(errno));
        schedule_speak_queue_free(speakq);
        free(path);
        if (qlock >= 0) close(qlock);
        close(lock);
        return 1;
    }
    long pid = (long)getpid();
    if (json) {
        printf("{\"format\":\"kepler-schedule-daemon\",\"version\":1,"
               "\"event\":\"started\",\"interval\":%lld,\"pid\":%ld,\"path\":",
               interval, pid);
        json_string(stdout, path ? path : "");
        fputs("}\n", stdout);
    } else {
        printf("schedule daemon: watching %s every %llds (pid %ld); "
               "Ctrl-C to stop\n", path ? path : "?", interval, pid);
    }
    fflush(stdout);
    if (sd_notify_send("READY=1") != 0 && getenv("NOTIFY_SOCKET"))
        fprintf(stderr, "kepler daemon: cannot send READY=1 to "
                        "NOTIFY_SOCKET: %s\n", strerror(errno));

    pthread_t qthr;
    DaemonQueueArg qarg = { json };
    int qstarted = 0;
    if (qlock >= 0) {
        agent_queue_set_cancel_flag(&g_queue_cancel);
        sigset_t block, oldmask;
        sigemptyset(&block);
        sigaddset(&block, SIGINT);
        sigaddset(&block, SIGTERM);
        pthread_sigmask(SIG_BLOCK, &block, &oldmask);
        int prc = pthread_create(&qthr, NULL, daemon_queue_worker, &qarg);
        pthread_sigmask(SIG_SETMASK, &oldmask, NULL);
        if (prc == 0) {
            qstarted = 1;
        } else {
            agent_queue_set_cancel_flag(NULL);
            fprintf(stderr, "kepler daemon: queue worker thread failed: %s\n",
                    strerror(prc));
        }
    }

    int rc = 0;
    while (!g_sched_stop) {
        long long now = (long long)time(NULL);
        char *out = NULL;
        AgentScheduleRunStats st;
        if (agent_schedule_run_ex(now, &st, json,
                                  speakq ? schedule_speak_queue_callback : NULL,
                                  speakq, &out, &err) != 0) {
            api_err(err);
            free(err);
            err = NULL;
            free(out);
            rc = 1;
            break;
        }
        free(err);
        err = NULL;
        if (st.fired > 0 && out) print_stdout_locked(out);
        free(out);
        int qrc = 0;
        pthread_mutex_lock(&g_queue_mu);
        if (g_queue_rc) {
            qrc = 1;
        } else if (qstarted && !g_sched_stop) {
            g_queue_tick = 1;
            pthread_cond_signal(&g_queue_cv);
        }
        pthread_mutex_unlock(&g_queue_mu);
        if (qrc) {
            rc = 1;
            break;
        }
        if (!g_sched_stop) {
            sd_notify_send("WATCHDOG=1");
            daemon_sleep(interval);
        }
    }
    if (qstarted) {
        pthread_mutex_lock(&g_queue_mu);
        g_queue_stop = 1;
        g_queue_cancel = 1;
        pthread_cond_signal(&g_queue_cv);
        pthread_mutex_unlock(&g_queue_mu);
        pthread_join(qthr, NULL);
        agent_queue_set_cancel_flag(NULL);
        if (g_queue_rc) rc = 1;
    } else if (qlock >= 0) {
        agent_queue_set_cancel_flag(NULL);
    }
    schedule_speak_queue_free(speakq);
    sd_notify_send("STOPPING=1");
    free(path);
    free(err);
    if (qlock >= 0) close(qlock);
    close(lock);
    return rc;
}
