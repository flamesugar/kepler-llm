// schedule_cli.c — `kepler schedule` add/list/cancel/run/log/next/path and
// the foreground `kepler daemon` loop over the local reminder store.
#define _POSIX_C_SOURCE 200809L

#include "schedule_cli.h"
#include "../src/agent_tools_internal.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
               *web = NULL;
    long long in = 0, at = 0, every = 0;
    int have_in = 0, have_at = 0, have_every = 0, have_cron = 0,
        have_watch = 0, have_web = 0, endopts = 0;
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
    if (!have_in && !have_at && !have_cron && !have_watch && !have_web) {
        cli_err("add needs --in SECONDS or --at TIMESTAMP "
                "(or --cron EXPR or --watch PATH or --web URL)");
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
    int arc = have_watch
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
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else {
            cli_err("run: unexpected argument: %s", argv[i]);
            return 1;
        }
    }
    char *out = NULL, *err = NULL;
    AgentScheduleRunStats st;
    if (agent_schedule_run((long long)time(NULL), &st, json, &out, &err) != 0) {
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

static void usage(FILE *f) {
    fputs(
        "usage: kepler schedule <command> [options]\n"
        "  list [--limit N] [--history] [--json]\n"
        "  add MESSAGE|--message TEXT\n"
        "      (--in DURATION | --at UNIX_TIME | --cron EXPR | --watch PATH |\n"
        "       --web URL)\n"
        "      [--title TITLE] [--every DURATION] [--json]\n"
        "  cancel ID [--json]\n"
        "  run [--json]                       fire due reminders once\n"
        "  log [--limit N] [--json]           fired-reminder history\n"
        "  next [--json]                      earliest pending due time\n"
        "  path [--json]\n"
        "  daemon [--interval DURATION] [--json]   foreground loop\n"
        "  help\n"
        "\n"
        "Durations accept seconds or s/m/h/d/w suffixes (e.g. 30m, 2h).\n"
        "--cron takes a 5-field expression \"min hour day month weekday\" in\n"
        "local time (or @hourly/@daily/@weekly/@monthly/@yearly) and cannot\n"
        "be combined with --in/--at/--every. --watch PATH arms a reminder on\n"
        "file metadata changes (cannot be combined with --in/--at/--cron/\n"
        "--every). --web URL polls a page and fires when its readable text\n"
        "changes (cannot be combined with --in/--at/--cron/--watch/--every).\n"
        "Reminders are stored in local JSONL (default\n"
        "~/.local/share/kepler/schedule/, override KEPLER_SCHEDULE_DIR).\n"
        "`run` and `daemon` deliver due reminders with notify-send and log\n"
        "them to history; missed repeats collapse into one firing.\n",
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

static void sched_stop_handler(int sig) {
    (void)sig;
    g_sched_stop = 1;
}

static void daemon_sleep(long long seconds) {
    struct timespec ts;
    ts.tv_sec = (time_t)seconds;
    ts.tv_nsec = 0;
    while (!g_sched_stop && nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
}

static int daemon_usage_error(const char *msg, const char *arg) {
    if (arg) cli_err("%s: %s", msg, arg);
    else cli_err("%s", msg);
    fputs("usage: kepler daemon [--interval DURATION] [--json]\n", stderr);
    return 1;
}

int schedule_daemon_cmd(int argc, char **argv, int json) {
    long long interval = 30;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            fputs("usage: kepler daemon [--interval DURATION] [--json]\n"
                  "\n"
                  "Runs due reminders in a foreground loop (default interval 30s,\n"
                  "min 1s, max 24h). Stop with Ctrl-C/SIGTERM. Only one daemon\n"
                  "can run per schedule directory (daemon.lock).\n", stdout);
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
    char *path = NULL;
    if (agent_schedule_path(&path, &err) != 0) {
        api_err(err);
        free(err);
        close(lock);
        return 1;
    }

    g_sched_stop = 0;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = sched_stop_handler;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGINT, &sa, NULL) != 0 ||
        sigaction(SIGTERM, &sa, NULL) != 0) {
        cli_err("cannot install signal handlers: %s", strerror(errno));
        free(path);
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

    int rc = 0;
    while (!g_sched_stop) {
        long long now = (long long)time(NULL);
        char *out = NULL;
        AgentScheduleRunStats st;
        if (agent_schedule_run(now, &st, json, &out, &err) != 0) {
            api_err(err);
            free(err);
            err = NULL;
            free(out);
            rc = 1;
            break;
        }
        free(err);
        err = NULL;
        if (st.fired > 0 && out) {
            fputs(out, stdout);
            fflush(stdout);
        }
        free(out);
        if (!g_sched_stop) daemon_sleep(interval);
    }
    free(path);
    free(err);
    close(lock);
    return rc;
}
