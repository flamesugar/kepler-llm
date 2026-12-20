// test_schedule_cli.c — local reminders: store, catch-up, CLI, daemon lock.
#define _POSIX_C_SOURCE 200809L
#include "../tools/schedule_cli.h"
#include "../tools/schedule_speak.h"
#include "../tools/planner_serve.h"
#include "../include/gpu.h"
#include "../include/tts.h"
#include "../src/agent_tools_internal.h"
#include "kl_util.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-68s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static int has(const char *s, const char *sub) {
    return s && strstr(s, sub) != NULL;
}

static int recv_notify(int fd, char *buf, size_t cap, int timeout_ms) {
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int pr;
    do pr = poll(&pfd, 1, timeout_ms);
    while (pr < 0 && errno == EINTR);
    if (pr <= 0) return -1;
    ssize_t n = recv(fd, buf, cap - 1, 0);
    if (n <= 0) return -1;
    buf[n] = 0;
    return 0;
}

static void sleep_ms(long ms) {
    struct timespec ts = { ms / 1000, (ms % 1000) * 1000000L };
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
}

static int read_fd_all(int fd, char **out) {
    *out = NULL;
    if (lseek(fd, 0, SEEK_SET) < 0) return -1;
    KlBuf b = {0};
    char chunk[4096];
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof chunk);
        if (n < 0) {
            if (errno == EINTR) continue;
            kl_buf_free(&b);
            return -1;
        }
        if (n == 0) break;
        if (kl_buf_add(&b, chunk, (size_t)n) != 0) {
            kl_buf_free(&b);
            return -1;
        }
    }
    if (!b.p) {
        b.p = strdup("");
        if (!b.p) return -1;
    }
    *out = b.p;
    return 0;
}

typedef int (*CliFn)(int argc, char **argv, int json);

static int run_fn(CliFn fn, int argc, char **argv, int json,
                  char **out, char **errout, int *rc_out) {
    *out = NULL;
    *errout = NULL;
    *rc_out = 1;
    char to[] = "/tmp/ksched-out-XXXXXX";
    char te[] = "/tmp/ksched-err-XXXXXX";
    char ti[] = "/tmp/ksched-in-XXXXXX";
    int fo = mkstemp(to), fe = mkstemp(te), fi = mkstemp(ti);
    if (fo < 0 || fe < 0 || fi < 0) {
        if (fo >= 0) { close(fo); unlink(to); }
        if (fe >= 0) { close(fe); unlink(te); }
        if (fi >= 0) { close(fi); unlink(ti); }
        return -1;
    }
    int si = dup(STDIN_FILENO), so = dup(STDOUT_FILENO),
        se = dup(STDERR_FILENO);
    if (si < 0 || so < 0 || se < 0) {
        if (si >= 0) close(si);
        if (so >= 0) close(so);
        if (se >= 0) close(se);
        close(fo); close(fe); close(fi);
        unlink(to); unlink(te); unlink(ti);
        return -1;
    }
    fflush(stdout);
    fflush(stderr);
    int redirected = dup2(fi, STDIN_FILENO) >= 0 &&
                     dup2(fo, STDOUT_FILENO) >= 0 &&
                     dup2(fe, STDERR_FILENO) >= 0;
    int rc = 1;
    if (redirected) {
        clearerr(stdin);
        clearerr(stdout);
        clearerr(stderr);
        rc = fn(argc, argv, json);
    }
    fflush(stdout);
    fflush(stderr);
    if (dup2(si, STDIN_FILENO) < 0 || dup2(so, STDOUT_FILENO) < 0 ||
        dup2(se, STDERR_FILENO) < 0)
        redirected = 0;
    close(si); close(so); close(se); close(fi);
    int got = read_fd_all(fo, out) == 0 && read_fd_all(fe, errout) == 0;
    close(fo); close(fe);
    unlink(to); unlink(te); unlink(ti);
    if (!redirected || !got) {
        free(*out); free(*errout);
        *out = *errout = NULL;
        return -1;
    }
    *rc_out = rc;
    return 0;
}

static int run_cmd(int argc, char **argv, int json,
                   char **out, char **errout, int *rc_out) {
    return run_fn(schedule_cmd, argc, argv, json, out, errout, rc_out);
}

// Drive planner_serve_conn directly over a socketpair, returning the whole
// raw HTTP response (status line, headers, body) and the handler's return code.
static char *ps_http(const char *req, const char *csrf, int *handler_rc) {
    int sv[2];
    if (handler_rc) *handler_rc = -1;
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return NULL;
    size_t len = strlen(req), off = 0;
    while (off < len) {
        ssize_t w = write(sv[0], req + off, len - off);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) { close(sv[0]); close(sv[1]); return NULL; }
        off += (size_t)w;
    }
    int rc = planner_serve_conn(sv[1], csrf, NULL);
    if (handler_rc) *handler_rc = rc;
    shutdown(sv[1], SHUT_WR);
    close(sv[1]);
    KlBuf b = {0};
    char chunk[4096];
    for (;;) {
        ssize_t n = read(sv[0], chunk, sizeof chunk);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        if (kl_buf_add(&b, chunk, (size_t)n) != 0) break;
    }
    close(sv[0]);
    if (!b.p) b.p = strdup("");
    return b.p;
}


typedef struct {
    int calls;
    int rc;
    const char *err;
    char title[128];
    char message[256];
} FakeAnnounce;

static int fake_announce(const char *title, const char *message, char *err,
                         size_t errcap, void *ctx) {
    FakeAnnounce *f = ctx;
    f->calls++;
    if (title) snprintf(f->title, sizeof f->title, "%s", title);
    if (message) snprintf(f->message, sizeof f->message, "%s", message);
    if (f->rc != 0 && err && errcap && f->err)
        snprintf(err, errcap, "%s", f->err);
    return f->rc;
}

static int cancel_true(void *ctx) { (void)ctx; return 1; }

typedef struct {
    pthread_mutex_t mu;
    int calls;
    int block;
    int started;
    int cancelled;
    char titles[4][64];
    char last_message[128];
} FakeQueueSpeak;

static FakeQueueSpeak *g_fake_queue_ctx;

static int fake_queue_speak(const char *title, const char *message,
                            char *err, size_t errcap,
                            int (*cancel)(void *), void *cancel_ctx) {
    FakeQueueSpeak *f = g_fake_queue_ctx;
    pthread_mutex_lock(&f->mu);
    int slot = f->calls < 4 ? f->calls : 3;
    snprintf(f->titles[slot], sizeof f->titles[slot], "%s",
             title ? title : "");
    snprintf(f->last_message, sizeof f->last_message, "%s",
             message ? message : "");
    f->calls++;
    f->started = 1;
    int block = f->block;
    pthread_mutex_unlock(&f->mu);
    if (block) {
        for (;;) {
            if (cancel && cancel(cancel_ctx)) {
                pthread_mutex_lock(&f->mu);
                f->cancelled = 1;
                pthread_mutex_unlock(&f->mu);
                if (err && errcap) snprintf(err, errcap, "stopped");
                return 3;
            }
            struct timespec ts = { 0, 5 * 1000 * 1000L };
            nanosleep(&ts, NULL);
        }
    }
    return 0;
}

static int put_text(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    int rc = kl_write_all(fd, text, strlen(text));
    if (close(fd) != 0) rc = -1;
    return rc;
}

static char *read_file_all(const char *path, size_t *len_out) {
    if (len_out) *len_out = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) { free(buf); return NULL; }
    buf[got] = 0;
    if (len_out) *len_out = got;
    return buf;
}

static void remove_tree(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        struct dirent *de;
        while (d && (de = readdir(d))) {
            if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
                continue;
            char child[PATH_MAX];
            if (snprintf(child, sizeof child, "%s/%s", path, de->d_name) <
                (int)sizeof child)
                remove_tree(child);
        }
        if (d) closedir(d);
        rmdir(path);
    } else {
        unlink(path);
    }
}

static int make_script(const char *path, const char *body) {
    if (put_text(path, body) != 0) return -1;
    return chmod(path, 0755);
}

static int add_cron_fails(const char *expr, const char *needle, long long now) {
    char *out = NULL, *err = NULL;
    long long id = 0;
    int rc = agent_schedule_add_cron("T", "m", expr, now, &id, 0, &out, &err);
    int okk = rc == -1 && err && strstr(err, needle) != NULL;
    free(out);
    free(err);
    return okk;
}

static int cron_due_only(const char *expr, long long now, long long *due_out) {
    char *out = NULL, *err = NULL;
    long long id = 0;
    int rc = agent_schedule_add_cron("C", "m", expr, now, &id, 1, &out, &err);
    int okk = 0;
    if (rc == 0 && out && id > 0) {
        const char *p = strstr(out, "\"due\":");
        if (p) {
            *due_out = strtoll(p + 6, NULL, 10);
            okk = 1;
        }
    }
    char *co = NULL, *ce = NULL;
    if (id > 0) agent_schedule_cancel(id, 0, &co, &ce);
    free(co);
    free(ce);
    free(out);
    free(err);
    return okk;
}

#define RUN(args, json, rc, out, err) \
    run_cmd((int)(sizeof(args) / sizeof((args)[0])), (args), (json), \
            &(out), &(err), &(rc))

int main(void) {
    char tmpl[] = "/tmp/kepler-schedule-cli-XXXXXX";
    char *dir = mkdtemp(tmpl);
    if (!dir) { perror("mkdtemp"); return 1; }
    char coredir[PATH_MAX], clidir[PATH_MAX], daemondir[PATH_MAX];
    char rundir[PATH_MAX], rundir2[PATH_MAX], rundir3[PATH_MAX];
    char daemon2[PATH_MAX], db[PATH_MAX], faildb[PATH_MAX], emptybin[PATH_MAX];
    char corefile[PATH_MAX], logfile[PATH_MAX];
    snprintf(coredir, sizeof coredir, "%s/core", dir);
    snprintf(clidir, sizeof clidir, "%s/cli", dir);
    snprintf(daemondir, sizeof daemondir, "%s/daemon", dir);
    snprintf(rundir, sizeof rundir, "%s/run1", dir);
    snprintf(rundir2, sizeof rundir2, "%s/run2", dir);
    snprintf(rundir3, sizeof rundir3, "%s/run3", dir);
    snprintf(daemon2, sizeof daemon2, "%s/daemon2", dir);
    snprintf(db, sizeof db, "%s/bin", dir);
    snprintf(faildb, sizeof faildb, "%s/failbin", dir);
    snprintf(emptybin, sizeof emptybin, "%s/emptybin", dir);
    snprintf(corefile, sizeof corefile, "%s/schedule.jsonl", coredir);
    snprintf(logfile, sizeof logfile, "%s/notify.log", dir);
    mkdir(db, 0755);
    mkdir(faildb, 0755);
    mkdir(emptybin, 0755);

    char *old_path = getenv("PATH") ? strdup(getenv("PATH")) : NULL;
    char *old_dir = getenv("KEPLER_SCHEDULE_DIR")
                        ? strdup(getenv("KEPLER_SCHEDULE_DIR")) : NULL;
    char *old_home = getenv("HOME") ? strdup(getenv("HOME")) : NULL;
    char *old_xdg = getenv("XDG_DATA_HOME")
                        ? strdup(getenv("XDG_DATA_HOME")) : NULL;
    char *old_qdir = getenv("KEPLER_QUEUE_DIR")
                        ? strdup(getenv("KEPLER_QUEUE_DIR")) : NULL;
    unsetenv("NOTIFY_LOG");

    char nspath[PATH_MAX], failpath[PATH_MAX];
    snprintf(nspath, sizeof nspath, "%s/notify-send", db);
    snprintf(failpath, sizeof failpath, "%s/notify-send", faildb);
    ok(make_script(nspath,
           "#!/bin/sh\n"
           "{ printf '%s\\n' \"$@\"; printf 'END\\n'; } >> \"$NOTIFY_LOG\"\n"
           "exit 0\n") == 0, "fixture: fake notify-send installed");
    ok(make_script(failpath,
           "#!/bin/sh\nexit 2\n") == 0, "fixture: failing notify-send installed");

    setenv("KEPLER_SCHEDULE_DIR", coredir, 1);
    const long long now = 1800000000LL;
    char *out = NULL, *err = NULL;
    int rc = 1;
    long long id = 0;

    {   // paths, empty store, validation
        char *path = NULL;
        ok(agent_schedule_path(&path, &err) == 0 && path &&
           has(path, "schedule.jsonl") && has(path, coredir),
           "core: path reports schedule.jsonl under the configured directory");
        free(path); free(err); err = NULL;

        char homedir[PATH_MAX], xdgdir[PATH_MAX];
        snprintf(homedir, sizeof homedir, "%s/home", dir);
        snprintf(xdgdir, sizeof xdgdir, "%s/xdg", dir);
        unsetenv("KEPLER_SCHEDULE_DIR");
        setenv("HOME", homedir, 1);
        setenv("XDG_DATA_HOME", xdgdir, 1);
        ok(agent_schedule_path(&path, &err) == 0 && path && has(path, xdgdir) &&
           has(path, "kepler/schedule/schedule.jsonl"),
           "core: path uses an absolute XDG_DATA_HOME");
        free(path); free(err); path = NULL; err = NULL;
        setenv("XDG_DATA_HOME", "relative-data", 1);
        ok(agent_schedule_path(&path, &err) == 0 && path && has(path, homedir) &&
           has(path, ".local/share/kepler/schedule/schedule.jsonl"),
           "core: relative XDG_DATA_HOME falls back to HOME");
        free(path); free(err); path = NULL; err = NULL;
        setenv("KEPLER_SCHEDULE_DIR", coredir, 1);

        ok(agent_schedule_list(now, 0, 0, 0, &out, &err) == 0 && out &&
           !strcmp(out, "(no scheduled reminders)\n"),
           "core: empty list reports no scheduled reminders");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_list(now, 0, 0, 1, &out, &err) == 0 && out &&
           !strcmp(out, "{\"format\":\"kepler-schedule\",\"version\":1,"
                        "\"now\":1800000000,\"jobs\":[]}\n"),
           "core: empty JSON list is canonical");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_list(now, 0, 1, 0, &out, &err) == 0 && out &&
           has(out, "reminder history:\n  (no reminder history)\n"),
           "core: list --history with no events is explicit");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_list(now, 0, 1, 1, &out, &err) == 0 && out &&
           has(out, "\"history\":[]}\n"),
           "core: JSON list with history includes an empty array");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_log(0, 0, &out, &err) == 0 && out &&
           !strcmp(out, "(no reminder history)\n"),
           "core: empty log is explicit");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_log(0, 1, &out, &err) == 0 && out &&
           !strcmp(out, "{\"format\":\"kepler-schedule-log\",\"version\":1,"
                        "\"history\":[]}\n"),
           "core: empty JSON log includes an empty history array");
        free(out); free(err); out = err = NULL;

        long long next = -1;
        ok(agent_schedule_next(&next, &err) == 0 && next == 0,
           "core: next due is 0 when nothing is scheduled");
        free(err); err = NULL;

        ok(agent_schedule_list(now, -1, 0, 0, &out, &err) == -1 &&
           err && has(err, "list limit must be non-negative"),
           "core: negative list limit is rejected");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_log(-1, 0, &out, &err) == -1 &&
           err && has(err, "log limit must be non-negative"),
           "core: negative log limit is rejected");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_add("T", "", now + 5, 0, now, &id, 0, &out, &err) == -1 &&
           err && has(err, "schedule_add needs a non-empty \"message\""),
           "core: add rejects an empty message");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_add("T", " \n\t", now + 5, 0, now, &id, 0, &out,
                              &err) == -1 &&
           err && has(err, "needs a non-empty \"message\""),
           "core: add rejects a whitespace-only message");
        free(out); free(err); out = err = NULL;

        char longtitle[200];
        memset(longtitle, 'a', 129);
        longtitle[129] = 0;
        ok(agent_schedule_add(longtitle, "msg", now + 5, 0, now, &id, 0, &out,
                              &err) == -1 &&
           err && has(err, "title is empty, too long (limit 128 bytes)"),
           "core: add rejects an overlong title");
        free(out); free(err); out = err = NULL;

        char *longmsg = malloc(4098);
        if (longmsg) {
            memset(longmsg, 'b', 4097);
            longmsg[4097] = 0;
            ok(agent_schedule_add("T", longmsg, now + 5, 0, now, &id, 0, &out,
                                  &err) == -1 &&
               err && has(err, "message is too long (limit 4096 bytes)"),
               "core: add rejects an overlong message");
            free(out); free(err); out = err = NULL;
            free(longmsg);
        } else {
            ok(0, "core: add rejects an overlong message");
        }

        ok(agent_schedule_add("T", "msg", now + 5, -1, now, &id, 0, &out,
                              &err) == -1 &&
           err && has(err, "repeat interval is out of range"),
           "core: add rejects a negative repeat interval");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_add("T", "msg", now + 5, AGENT_SCHEDULE_MAX_EVERY + 1,
                              now, &id, 0, &out, &err) == -1 &&
           err && has(err, "repeat interval is out of range"),
           "core: add rejects a repeat interval above the 10-year cap");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_add("T", "msg", 0, 0, now, &id, 0, &out, &err) == -1 &&
           err && has(err, "positive Unix timestamp"),
           "core: add rejects a non-positive due time");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_add("T", "msg", now + AGENT_SCHEDULE_MAX_EVERY + 1, 0,
                              now, &id, 0, &out, &err) == -1 &&
           err && has(err, "too far in the future (limit 10 years)"),
           "core: add rejects a due time over 10 years away");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_add("T", "msg", now + 5, 0, 0, &id, 0, &out, &err) == -1 &&
           err && has(err, "invalid current time"),
           "core: add rejects a non-positive current time");
        free(out); free(err); out = err = NULL;
    }

    {   // add/list ordering, limits, JSON and file permissions
        ok(agent_schedule_add("Tea", "drink tea\nwith milk", now + 60, 0, now,
                              &id, 0, &out, &err) == 0 && out &&
           has(out, "scheduled reminder #1 \"Tea\"") && has(out, "(1m)") &&
           id == 1,
           "core: one-shot add prints title and relative time");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_add(NULL, "wash cat", now + 120, 60, now, &id, 0,
                              &out, &err) == 0 && out &&
           has(out, "scheduled reminder #2 \"Reminder\"") &&
           has(out, "(2m; repeats every 1m)") && id == 2,
           "core: repeat add defaults the title and formats the interval");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_add("Earlier", "json job", now + 30, 0, now, &id, 1,
                              &out, &err) == 0 && out &&
           has(out, "{\"format\":\"kepler-schedule\",\"version\":1,"
                    "\"action\":\"add\",\"job\":{") &&
           has(out, "\"id\":3,\"title\":\"Earlier\",\"message\":\"json job\"") &&
           has(out, "\"due\":1800000030,\"every\":0") && id == 3,
           "core: JSON add returns the stored job object");
        free(out); free(err); out = err = NULL;

        struct stat st;
        ok(stat(coredir, &st) == 0 && S_ISDIR(st.st_mode) &&
           (st.st_mode & 0777) == 0700, "core: schedule directory is 0700");
        ok(stat(corefile, &st) == 0 && S_ISREG(st.st_mode) &&
           (st.st_mode & 0777) == 0600, "core: schedule store is 0600");
        char *data = read_file_all(corefile, NULL);
        ok(data && has(data, "\"title\":\"Tea\"") &&
           has(data, "\"message\":\"drink tea\\nwith milk\"") &&
           has(data, "\"every\":60"), "core: JSONL stores escaped text and repeat");
        free(data);

        ok(agent_schedule_list(now, 0, 0, 0, &out, &err) == 0 && out,
           "core: list three jobs");
        char *p3 = out ? strstr(out, "#3 ") : NULL;
        char *p1 = out ? strstr(out, "#1 ") : NULL;
        char *p2 = out ? strstr(out, "#2 ") : NULL;
        ok(p3 && p1 && p2 && p3 < p1 && p1 < p2 &&
           has(out, "[Earlier]") && has(out, "[Tea]") &&
           has(out, "  drink tea\n  with milk\n") &&
           has(out, ", every 1m) [Reminder]"),
           "core: list sorts by due time and indents multi-line messages");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_list(now, 1, 0, 0, &out, &err) == 0 && out &&
           has(out, "#3 ") && !has(out, "#1 ") &&
           has(out, "(1 of 3 reminders shown; raise limit)"),
           "core: list limit truncates and reports how many remain");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_list(now, 1, 0, 1, &out, &err) == 0 && out &&
           has(out, "\"jobs\":[{\"id\":3") && !has(out, "\"id\":1") &&
           !has(out, "\"id\":2"),
           "core: JSON list limit includes only the first job");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_list(now, 0, 1, 0, &out, &err) == 0 && out &&
           has(out, "\nreminder history:\n  (no reminder history)\n") &&
           has(out, "[Earlier]"),
           "core: list --history appends the empty history section");
        free(out); free(err); out = err = NULL;

        long long next = -1;
        ok(agent_schedule_next(&next, &err) == 0 && next == now + 30,
           "core: next due returns the earliest reminder");
        free(err); err = NULL;

        ok(agent_schedule_cancel(0, 0, &out, &err) == -1 &&
           err && has(err, "reminder id must be a positive integer"),
           "core: cancel rejects id 0");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_cancel(99, 0, &out, &err) == -1 &&
           err && has(err, "no reminder #99"),
           "core: cancel reports a missing reminder");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_cancel(2, 1, &out, &err) == 0 && out &&
           has(out, "\"format\":\"kepler-schedule\"") &&
           has(out, "\"action\":\"cancel\",\"id\":2,\"title\":\"Reminder\"}"),
           "core: JSON cancel reports the removed id and title");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_cancel(3, 0, &out, &err) == 0 && out &&
           !strcmp(out, "cancelled reminder #3 \"Earlier\"\n"),
           "core: human cancel names the removed reminder");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_list(now, 0, 0, 1, &out, &err) == 0 && out &&
           has(out, "\"jobs\":[{\"id\":1") && !has(out, "\"id\":2") &&
           !has(out, "\"id\":3"),
           "core: cancelled reminders disappear from JSON list");
        free(out); free(err); out = err = NULL;
    }

    {   // malformed store / history fixtures
        size_t olen = 0;
        char *orig = read_file_all(corefile, &olen);
        ok(orig && olen > 0, "fixture: read schedule store");
        ok(put_text(corefile, "{bad json\n") == 0, "fixture: malformed store");
        ok(agent_schedule_list(now, 0, 0, 0, &out, &err) == -1 &&
           err && has(err, "schedule store is malformed on line 1"),
           "core: malformed store is reported on list");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_add("X", "y", now + 5, 0, now, &id, 0, &out, &err) == -1 &&
           err && has(err, "schedule store is malformed on line 1"),
           "core: malformed store is reported on add");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_cancel(1, 0, &out, &err) == -1 &&
           err && has(err, "schedule store is malformed on line 1"),
           "core: malformed store is reported on cancel");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_run(now, NULL, 0, &out, &err) == -1 &&
           err && has(err, "schedule store is malformed on line 1"),
           "core: malformed store is reported on run");
        free(out); free(err); out = err = NULL;

        if (orig && olen > 0) {
            char *dup = kl_asprintf("%s%s", orig, orig);
            if (dup && put_text(corefile, dup) == 0) {
                ok(agent_schedule_list(now, 0, 0, 0, &out, &err) == -1 && err &&
                   has(err, "duplicate reminder #1"),
                   "core: duplicate reminder id in store is rejected");
                free(out); free(err); out = err = NULL;
            } else {
                ok(0, "core: duplicate reminder id in store is rejected");
            }
            free(dup);
            ok(put_text(corefile, orig) == 0, "fixture: restore schedule store");
        }
        free(orig);

        char histpath[PATH_MAX];
        snprintf(histpath, sizeof histpath, "%s/history.jsonl", coredir);
        ok(put_text(histpath, "{bad history\n") == 0,
           "fixture: malformed history");
        ok(agent_schedule_log(0, 0, &out, &err) == -1 && err &&
           has(err, "reminder history is malformed on line 1"),
           "core: malformed history is reported on log");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_list(now, 0, 1, 0, &out, &err) == -1 && err &&
           has(err, "reminder history is malformed on line 1"),
           "core: malformed history is reported on list --history");
        free(out); free(err); out = err = NULL;
        unlink(histpath);
    }

    {   // cron expressions: parsing, next-run math, list/run JSON, CLI
        char crondir[PATH_MAX], cronrundir[PATH_MAX], cronbaddir[PATH_MAX],
             cronclidir[PATH_MAX];
        char cronfile[PATH_MAX];
        snprintf(crondir, sizeof crondir, "%s/cron", dir);
        snprintf(cronrundir, sizeof cronrundir, "%s/cronrun", dir);
        snprintf(cronbaddir, sizeof cronbaddir, "%s/cronbad", dir);
        snprintf(cronclidir, sizeof cronclidir, "%s/croncli", dir);
        snprintf(cronfile, sizeof cronfile, "%s/schedule.jsonl", crondir);
        char *saved_tz = getenv("TZ") ? strdup(getenv("TZ")) : NULL;
        setenv("TZ", "UTC", 1);
        tzset();
        setenv("KEPLER_SCHEDULE_DIR", crondir, 1);

        ok(add_cron_fails("", "cron expression is empty", now) &&
           add_cron_fails("   ", "cron expression is empty", now),
           "cron: add rejects an empty expression");
        ok(add_cron_fails("* * * *", "invalid cron expression", now) &&
           add_cron_fails("* * * * * *", "invalid cron expression", now) &&
           add_cron_fails("x * * * *", "invalid cron expression", now),
           "cron: add rejects wrong field counts and garbage");
        ok(add_cron_fails("60 * * * *", "invalid cron expression", now) &&
           add_cron_fails("* 24 * * *", "invalid cron expression", now) &&
           add_cron_fails("* * 0 * *", "invalid cron expression", now) &&
           add_cron_fails("* * * 13 *", "invalid cron expression", now) &&
           add_cron_fails("* * * * 8", "invalid cron expression", now),
           "cron: add rejects out-of-range fields");
        ok(add_cron_fails("*/0 * * * *", "invalid cron expression", now) &&
           add_cron_fails("5-2 * * * *", "invalid cron expression", now) &&
           add_cron_fails("1,,2 * * * *", "invalid cron expression", now) &&
           add_cron_fails("@reboot", "invalid cron expression", now),
           "cron: add rejects bad steps, ranges, lists and macros");
        ok(add_cron_fails("0 0 31 2 *", "no upcoming run within 10 years",
                          now),
           "cron: impossible dates are rejected as having no next run");

        char *cout = NULL, *cerr = NULL;
        long long cid = 0;
        ok(agent_schedule_add_cron("Daily", "drink", "@daily", now, &cid, 0,
                                   &cout, &cerr) == 0 && cid == 1 && cout &&
           has(cout, "scheduled reminder #1 \"Daily\"") &&
           has(cout, "cron \"@daily\""),
           "cron: add prints the cron expression in human output");
        free(cout); free(cerr); cout = cerr = NULL;
        ok(agent_schedule_list(now, 0, 0, 0, &cout, &cerr) == 0 && cout &&
           has(cout, "(16h, cron \"@daily\") [Daily]") &&
           has(cout, "  drink\n"),
           "cron: list shows next run and the cron expression");
        free(cout); free(cerr); cout = cerr = NULL;
        ok(agent_schedule_list(now, 0, 0, 1, &cout, &cerr) == 0 && cout &&
           has(cout, "\"due\":1800057600,\"every\":0,\"cron\":\"@daily\"") &&
           has(cout, "\"created\":1800000000"),
           "cron: JSON list includes the cron field and next due");
        free(cout); free(cerr); cout = cerr = NULL;
        long long nxt = 0;
        ok(agent_schedule_next(&nxt, &cerr) == 0 && nxt == 1800057600,
           "cron: next reports the computed cron due time");
        free(cerr); cerr = NULL;
        ok(agent_schedule_cancel(1, 0, &cout, &cerr) == 0,
           "cron: cancel removes a cron reminder");
        free(cout); free(cerr); cout = cerr = NULL;

        long long cd = 0;
        ok(cron_due_only("*/15 * * * *", now, &cd) && cd == now + 900,
           "cron: */15 computes the next quarter hour");
        ok(cron_due_only("59 * * * *", now, &cd) && cd == now + 3540,
           "cron: a lone minute in every hour is found promptly");
        ok(cron_due_only("59 23 * * *", now, &cd) && cd == now + 57540,
           "cron: a late daily minute is found within the same day");
        ok(cron_due_only("0 9 * * 1-5", now, &cd) && cd == 1800003600,
           "cron: weekday range matches Friday 09:00");
        ok(cron_due_only("0 0 1 * 0", now, &cd) && cd == 1800144000,
           "cron: restricted day-of-month and weekday use OR semantics");
        ok(cron_due_only("0 0 1 * *", now, &cd) && cd == 1801440000,
           "cron: first of the month advances to February");
        ok(cron_due_only("0 0 29 2 *", now, &cd) && cd == 1835395200,
           "cron: leap-day expression finds 2028-02-29");
        ok(cron_due_only("0 9 * jan,mar mon-fri", now, &cd) &&
           cd == 1800003600,
           "cron: month and weekday names are accepted");
        ok(cron_due_only("0 0 * * 7", now, &cd) && cd == 1800144000,
           "cron: weekday 7 means Sunday");
        ok(cron_due_only("10-20/5 * * * *", now, &cd) && cd == now + 600,
           "cron: numeric range with a step is accepted");
        ok(cron_due_only("@hourly", now, &cd) && cd == now + 3600 &&
           cron_due_only("@weekly", now, &cd) && cd == 1800144000 &&
           cron_due_only("@monthly", now, &cd) && cd == 1801440000,
           "cron: macros expand to hourly, weekly and monthly schedules");
        ok(cron_due_only("0 0 * * *", now, &cd) && cd == 1800057600,
           "cron: midnight evaluates in the UTC test timezone");

        setenv("TZ", "UTC-3", 1);
        tzset();
        ok(cron_due_only("0 9 * * *", now, &cd) && cd == 1800079200,
           "cron: expressions are evaluated in the local timezone");
        setenv("TZ", "UTC", 1);
        tzset();

        // malformed stored cron fixtures
        ok(mkdir(cronbaddir, 0700) == 0, "cron: fixture directory created");
        char cronbadfile[PATH_MAX];
        snprintf(cronbadfile, sizeof cronbadfile, "%s/schedule.jsonl",
                 cronbaddir);
        setenv("KEPLER_SCHEDULE_DIR", cronbaddir, 1);
        ok(put_text(cronbadfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\","
            "\"due\":1800000000,\"every\":0,\"cron\":\"bad\","
            "\"created\":1,\"updated\":1,\"last_fired\":0,\"fired\":0}\n") == 0,
           "cron: fixture with a malformed cron expression");
        ok(agent_schedule_list(now, 0, 0, 0, &cout, &cerr) == -1 && cerr &&
           has(cerr, "schedule store is malformed on line 1"),
           "cron: malformed stored cron is rejected");
        free(cerr); cerr = NULL;
        ok(put_text(cronbadfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\","
            "\"due\":1800000000,\"every\":60,\"cron\":\"@daily\","
            "\"created\":1,\"updated\":1,\"last_fired\":0,\"fired\":0}\n") == 0,
           "cron: fixture with both every and cron");
        ok(agent_schedule_list(now, 0, 0, 0, &cout, &cerr) == -1 && cerr &&
           has(cerr, "schedule store is malformed on line 1"),
           "cron: stored reminder with every and cron is rejected");
        free(cerr); cerr = NULL;

        // firing cron reminders and collapsing missed occurrences
        setenv("KEPLER_SCHEDULE_DIR", cronrundir, 1);
        setenv("PATH", db, 1);
        setenv("NOTIFY_LOG", logfile, 1);
        if (logfile[0]) unlink(logfile);
        AgentScheduleRunStats cst;
        ok(agent_schedule_add_cron("Ping", "stand up", "*/15 * * * *", now,
                                   &cid, 0, &cout, &cerr) == 0 && cid == 1,
           "cron: schedule an every-15-minutes reminder");
        free(cout); free(cerr); cout = cerr = NULL;
        ok(agent_schedule_run(now + 900, &cst, 0, &cout, &cerr) == 0 &&
           cst.fired == 1 && cst.notified == 1 && cst.missed == 0 &&
           cst.next_due == now + 1800 && cout &&
           has(cout, "reminder #1 \"Ping\"") && has(cout, "; next "),
           "cron: firing advances to the next cron occurrence");
        free(cout); free(cerr); cout = cerr = NULL;
        ok(agent_schedule_run(now + 4500, &cst, 1, &cout, &cerr) == 0 &&
           cst.fired == 1 && cst.missed == 3 && cst.next_due == now + 5400 &&
           cout && has(cout, "\"missed\":3,\"next_due\":1800005400"),
           "cron: missed occurrences collapse into one firing");
        free(cout); free(cerr); cout = cerr = NULL;
        ok(agent_schedule_list(now + 4500, 0, 0, 1, &cout, &cerr) == 0 &&
           cout && has(cout, "\"due\":1800005400") &&
           has(cout, "\"cron\":\"*/15 * * * *\"") &&
           has(cout, "\"last_fired\":1800004500"),
           "cron: list after firing shows the advanced due and cron");
        free(cout); free(cerr); cout = cerr = NULL;
        ok(agent_schedule_log(0, 0, &cout, &cerr) == 0 && cout &&
           has(cout, "#1 Ping (notified; 3 missed collapsed; next "),
           "cron: history records collapsed cron occurrences");
        free(cout); free(cerr); cout = cerr = NULL;
        ok(agent_schedule_cancel(1, 0, &cout, &cerr) == 0,
           "cron: cancel after firing");
        free(cout); free(cerr); cout = cerr = NULL;

        ok(agent_schedule_add_cron("Weekday", "morning", "0 9 * * 1-5",
                                   now, &cid, 0, &cout, &cerr) == 0,
           "cron: schedule a weekday reminder");
        free(cout); free(cerr); cout = cerr = NULL;
        ok(agent_schedule_run(now + 3600, &cst, 0, &cout, &cerr) == 0 &&
           cst.fired == 1 && cst.missed == 0 &&
           cst.next_due == 1800262800,
           "cron: weekday firing skips the weekend to Monday 09:00");
        free(cout); free(cerr); cout = cerr = NULL;
        ok(agent_schedule_cancel(1, 0, &cout, &cerr) == 0,
           "cron: cancel the weekday reminder");
        free(cout); free(cerr); cout = cerr = NULL;

        // cron through the CLI
        setenv("KEPLER_SCHEDULE_DIR", cronclidir, 1);
        char *h[] = { "help" };
        ok(RUN(h, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "--cron EXPR") && has(out, "5-field expression"),
           "cli: help documents --cron expressions");
        free(out); free(err); out = err = NULL;
        char *ca[] = { "add", "Check in", "--cron", "*/15 * * * *",
                       "--title", "Cron", "--json" };
        ok(RUN(ca, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"action\":\"add\"") &&
           has(out, "\"cron\":\"*/15 * * * *\""),
           "cli: add --cron stores a cron reminder in JSON");
        free(out); free(err); out = err = NULL;
        char *ca2[] = { "add", "--message", "Daily note", "--cron", "@daily",
                        "--title", "Daily" };
        ok(RUN(ca2, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "scheduled reminder #2 \"Daily\"") &&
           has(out, "cron \"@daily\""),
           "cli: add --cron prints a human confirmation");
        free(out); free(err); out = err = NULL;
        char *cb1[] = { "add", "x", "--cron", "* * * * *", "--in", "1m" };
        ok(RUN(cb1, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --cron or --in/--at, not both"),
           "cli: add rejects --cron with --in/--at");
        free(out); free(err); out = err = NULL;
        char *cb2[] = { "add", "x", "--cron", "* * * * *", "--every", "1h" };
        ok(RUN(cb2, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --cron or --every, not both"),
           "cli: add rejects --cron with --every");
        free(out); free(err); out = err = NULL;
        char *cb3[] = { "add", "x", "--cron", "bad" };
        ok(RUN(cb3, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "invalid cron expression"),
           "cli: add rejects an invalid cron expression");
        free(out); free(err); out = err = NULL;
        char *cb4[] = { "add", "x", "--cron" };
        ok(RUN(cb4, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add: --cron needs a value"),
           "cli: add rejects a missing --cron value");
        free(out); free(err); out = err = NULL;
        char *cb5[] = { "add", "x", "--cron", "* * * * *",
                        "--cron", "@daily" };
        ok(RUN(cb5, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add: --cron given twice"),
           "cli: add rejects a repeated --cron");
        free(out); free(err); out = err = NULL;
        char *cl[] = { "list" };
        ok(RUN(cl, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "cron \"*/15 * * * *\"") &&
           has(out, "cron \"@daily\""),
           "cli: list shows cron expressions");
        free(out); free(err); out = err = NULL;

        if (saved_tz) { setenv("TZ", saved_tz, 1); free(saved_tz); }
        else unsetenv("TZ");
        tzset();
    }

    {   // file-change watches: validation, list/next/run, history, CLI
        char watchstore[PATH_MAX], watchcli[PATH_MAX], wfile[PATH_MAX];
        char badwatch[PATH_MAX], badwatchfile[PATH_MAX];
        snprintf(watchstore, sizeof watchstore, "%s/watchstore", dir);
        snprintf(watchcli, sizeof watchcli, "%s/watchcli", dir);
        snprintf(badwatch, sizeof badwatch, "%s/badwatch", dir);
        snprintf(badwatchfile, sizeof badwatchfile, "%s/schedule.jsonl",
                 badwatch);
        snprintf(wfile, sizeof wfile, "%s/watched.txt", dir);
        ok(put_text(wfile, "one\n") == 0,
           "watch: fixture file exists");
        char *wout = NULL, *werr = NULL;
        long long wid = 0;
        setenv("KEPLER_SCHEDULE_DIR", watchstore, 1);
        ok(agent_schedule_add_watch("T", "m", "", now, &wid, 0, &wout,
                                    &werr) == -1 &&
           has(werr, "needs a non-empty \"watch\" path"),
           "watch: add rejects an empty watch path");
        free(wout); free(werr); wout = werr = NULL;
        char nofile[PATH_MAX];
        snprintf(nofile, sizeof nofile, "%s/does-not-exist", dir);
        ok(agent_schedule_add_watch("T", "m", nofile, now, &wid, 0, &wout,
                                    &werr) == -1 &&
           has(werr, "cannot watch") && has(werr, "No such file"),
           "watch: add reports a missing watched path");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_add_watch("T", "m", "/tmp/a\nb", now, &wid, 0,
                                    &wout, &werr) == -1 &&
           has(werr, "control characters"),
           "watch: add rejects control characters in the path");
        free(wout); free(werr); wout = werr = NULL;

        setenv("PATH", db, 1);
        setenv("NOTIFY_LOG", logfile, 1);
        if (logfile[0]) unlink(logfile);
        ok(agent_schedule_add_watch("Change", "note", wfile, now, &wid, 0,
                                    &wout, &werr) == 0 && wid == 1 &&
           has(wout, "scheduled reminder #1 \"Change\" watching ") &&
           has(wout, wfile),
           "watch: add prints a human confirmation");
        free(wout); free(werr); wout = werr = NULL;
        char want[PATH_MAX + 64];
        snprintf(want, sizeof want, "\"due\":0,\"every\":0,\"watch\":\"%s\"",
                 wfile);
        ok(agent_schedule_list(now, 0, 0, 1, &wout, &werr) == 0 && wout &&
           has(wout, want) && has(wout, "\"watch_sig\":\"") &&
           has(wout, "\"created\":1800000000"),
           "watch: JSON list includes path, signature and due 0");
        free(wout); free(werr); wout = werr = NULL;
        snprintf(want, sizeof want, "#1 watch %s [Change]", wfile);
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == 0 && wout &&
           has(wout, want) && has(wout, "  note\n"),
           "watch: human list names the watched path");
        free(wout); free(werr); wout = werr = NULL;

        long long tid = 0, nxt = -1;
        ok(agent_schedule_add("Timed", "later", now + 200, 0, now, &tid, 0,
                              &wout, &werr) == 0 && tid == 2,
           "watch: add a timed reminder beside the watch");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_next(&nxt, &werr) == 0 && nxt == now + 200,
           "watch: next ignores file watches and reports the timed due");
        free(werr); werr = NULL;
        ok(agent_schedule_cancel(2, 0, &wout, &werr) == 0,
           "watch: cancel the timed reminder");
        free(wout); free(werr); wout = werr = NULL;

        AgentScheduleRunStats wst;
        ok(agent_schedule_run(now + 10, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 0 && wst.next_due == 0 &&
           wout && !*wout,
           "watch: run without file changes fires nothing");
        free(wout); free(werr); wout = werr = NULL;

        ok(put_text(wfile, "two changed\n") == 0,
           "watch: modify the watched file");
        struct timespec wts[2] = { { now + 10, 123456789 },
                                   { now + 10, 123456789 } };
        (void)utimensat(AT_FDCWD, wfile, wts, 0);
        ok(agent_schedule_run(now + 10, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 1 && wst.notified == 1 && wst.missed == 0 &&
           wst.next_due == 0 && wout &&
           has(wout, "reminder #1 \"Change\": note (notified)"),
           "watch: run fires once when the file changes");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_log(0, 0, &wout, &werr) == 0 && wout &&
           has(wout, "#1 Change (notified; watch ") && has(wout, wfile),
           "watch: history records the watched path");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_log(0, 1, &wout, &werr) == 0 && wout &&
           has(wout, "\"watch\":\"") && has(wout, wfile),
           "watch: JSON history includes the watched path");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_list(now + 10, 0, 0, 1, &wout, &werr) == 0 &&
           wout && has(wout, "\"fired\":1") &&
           has(wout, "\"last_fired\":1800000010"),
           "watch: firing updates counters and stays armed");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_run(now + 20, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 0,
           "watch: unchanged file does not fire again");
        free(wout); free(werr); wout = werr = NULL;

        unlink(wfile);
        ok(agent_schedule_run(now + 30, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 1 && wst.notified == 1,
           "watch: removing the watched file fires the reminder");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_run(now + 35, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 0,
           "watch: missing path does not refire every run");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(wfile, "back\n") == 0,
           "watch: recreate the watched file");
        ok(agent_schedule_run(now + 40, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 1,
           "watch: reappearing file fires the reminder");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_cancel(1, 0, &wout, &werr) == 0,
           "watch: cancel removes the watch reminder");
        free(wout); free(werr); wout = werr = NULL;

        // HOME and ~/ expansion resolves to an absolute watched path
        setenv("HOME", dir, 1);
        ok(agent_schedule_add_watch("Home", "m", "~/watched.txt", now, &wid,
                                    1, &wout, &werr) == 0 && wid == 1 &&
           wout && has(wout, wfile),
           "watch: ~/ path expands to HOME with an absolute stored path");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_cancel(1, 0, &wout, &werr) == 0,
           "watch: cancel the HOME-expanded reminder");
        free(wout); free(werr); wout = werr = NULL;
        if (old_home) setenv("HOME", old_home, 1);
        else unsetenv("HOME");

        // malformed stored watch fixtures
        ok(mkdir(badwatch, 0700) == 0,
           "watch: malformed fixture directory created");
        setenv("KEPLER_SCHEDULE_DIR", badwatch, 1);
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":0,\"watch\":\"relative.txt\","
            "\"watch_sig\":\"1:2:3:4:5\",\"created\":1,\"updated\":1,"
            "\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with a relative path");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: relative stored path is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":1800000000,"
            "\"every\":0,\"watch\":\"/tmp/x\","
            "\"watch_sig\":\"1:2:3:4:5\",\"created\":1,\"updated\":1,"
            "\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with a nonzero due");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: stored watch with a timed due is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":60,\"watch\":\"/tmp/x\","
            "\"watch_sig\":\"1:2:3:4:5\",\"created\":1,\"updated\":1,"
            "\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with every set");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: stored watch with every is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":0,\"watch\":\"/tmp/x\",\"watch_sig\":\"\","
            "\"created\":1,\"updated\":1,\"last_fired\":0,\"fired\":0}\n")
           == 0,
           "watch: fixture with an empty signature");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: stored watch with an empty signature is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":0,\"watch\":\"/tmp/x\",\"watch_sig\":\"abc\","
            "\"cron\":\"@daily\",\"created\":1,\"updated\":1,"
            "\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with both watch and cron");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: stored watch with cron is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":1800000000,"
            "\"every\":0,\"watch_sig\":\"abc\",\"created\":1,\"updated\":1,"
            "\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with signature but no watch path");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: stored signature without a path is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":0,\"web\":\"http://93.184.216.34/x\","
            "\"web_sig\":\"abc\",\"created\":1,\"updated\":1,"
            "\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with a malformed web signature");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: malformed web signature is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":0,\"web\":\"ftp://93.184.216.34/x\","
            "\"web_sig\":\"0123456789abcdef\",\"created\":1,\"updated\":1,"
            "\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with a non-http web URL");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: non-http web URL is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":1800000000,"
            "\"every\":0,\"web\":\"http://93.184.216.34/x\","
            "\"web_sig\":\"0123456789abcdef\",\"created\":1,\"updated\":1,"
            "\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with a timed web reminder");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: stored web reminder with a timed due is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":60,\"web\":\"http://93.184.216.34/x\","
            "\"web_sig\":\"0123456789abcdef\",\"created\":1,\"updated\":1,"
            "\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with every on a web reminder");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: stored web reminder with every is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":0,\"watch\":\"/tmp/x\",\"watch_sig\":\"1\","
            "\"web\":\"http://93.184.216.34/x\","
            "\"web_sig\":\"0123456789abcdef\",\"created\":1,\"updated\":1,"
            "\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with both watch and web");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: stored reminder with both watch and web is rejected");
        free(wout); free(werr); wout = werr = NULL;
        ok(put_text(badwatchfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":0,\"web_sig\":\"0123456789abcdef\",\"created\":1,"
            "\"updated\":1,\"last_fired\":0,\"fired\":0}\n") == 0,
           "watch: fixture with web_sig but no web URL");
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == -1 &&
           has(werr, "schedule store is malformed on line 1"),
           "watch: stored web signature without a URL is rejected");
        free(wout); free(werr); wout = werr = NULL;

        // web-change watches
        char webbin[PATH_MAX], webstore[PATH_MAX], webcli[PATH_MAX],
             webcurl[PATH_MAX], wpath[PATH_MAX * 2 + 2];
        snprintf(webbin, sizeof webbin, "%s/webbin", dir);
        snprintf(webstore, sizeof webstore, "%s/webstore", dir);
        snprintf(webcli, sizeof webcli, "%s/webcli", dir);
        snprintf(webcurl, sizeof webcurl, "%s/curl", webbin);
        ok(mkdir(webbin, 0700) == 0,
           "web: fake curl directory created");
        ok(make_script(webcurl,
               "#!/bin/sh\n"
               "out=\"\"\n"
               "while [ $# -gt 0 ]; do\n"
               "  case \"$1\" in\n"
               "    --output) out=\"$2\"; shift 2 ;;\n"
               "    *) shift ;;\n"
               "  esac\n"
               "done\n"
               "if [ \"$KEPLER_WEB_FAIL\" = \"1\" ]; then\n"
               "  echo 'curl: (7) Failed to connect' >&2\n"
               "  exit 7\n"
               "fi\n"
               "printf '%s' \"$KEPLER_WEB_CONTENT\" > \"$out\"\n"
               "printf '200\\ttext/html\\t\\n'\n") == 0,
           "web: fake curl helper installed");
        char weburl[] = "http://93.184.216.34/feed";
        const char *v1 = "<html><head><title>Feed</title></head>"
                         "<body>one</body></html>";
        const char *v2 = "<html><head><title>Feed</title></head>"
                         "<body>two changed</body></html>";
        const char *v3 = "<html><head><title>Feed</title></head>"
                         "<body>three final</body></html>";
        setenv("KEPLER_WEB_CACHE", "0", 1);
        setenv("KEPLER_WEB_CONTENT", v1, 1);
        unsetenv("KEPLER_WEB_FAIL");
        snprintf(wpath, sizeof wpath, "%s:%s", db, webbin);
        setenv("PATH", wpath, 1);
        setenv("KEPLER_SCHEDULE_DIR", webstore, 1);

        ok(agent_schedule_add_web("T", "m", "", now, &wid, 0, &wout,
                                  &werr) == -1 &&
           has(werr, "needs a non-empty \"web\" URL"),
           "web: add rejects an empty URL");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_add_web("T", "m", "ftp://93.184.216.34/x", now,
                                  &wid, 0, &wout, &werr) == -1 &&
           has(werr, "valid http:// or https:// URL"),
           "web: add rejects a non-http URL");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_add_web("T", "m", "example.com/feed", now, &wid, 0,
                                  &wout, &werr) == -1 &&
           has(werr, "valid http:// or https:// URL"),
           "web: add rejects a URL without a scheme");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_add_web("T", "m", "http://93.184.216.34/a\nb", now,
                                  &wid, 0, &wout, &werr) == -1 &&
           has(werr, "control characters"),
           "web: add rejects control characters in the URL");
        free(wout); free(werr); wout = werr = NULL;
        setenv("KEPLER_WEB_FAIL", "1", 1);
        ok(agent_schedule_add_web("T", "m", weburl, now, &wid, 0, &wout,
                                  &werr) == -1 &&
           has(werr, "cannot watch URL") && has(werr, "Failed to connect"),
           "web: add reports an initial fetch failure");
        free(wout); free(werr); wout = werr = NULL;
        unsetenv("KEPLER_WEB_FAIL");

        ok(agent_schedule_add_web("Site", "watch page", weburl, now, &wid, 0,
                                  &wout, &werr) == 0 && wid == 1 && wout &&
           has(wout, "scheduled reminder #1 \"Site\" monitoring ") &&
           has(wout, weburl),
           "web: add prints a human confirmation");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_list(now, 0, 0, 1, &wout, &werr) == 0 && wout &&
           has(wout, "\"due\":0,\"every\":0,\"web\":\"http://93.184.216.34/"
                     "feed\",\"web_sig\":\"") &&
           has(wout, "\"created\":1800000000"),
           "web: JSON list includes URL, signature and due 0");
        const char *sigp = wout ? strstr(wout, "\"web_sig\":\"") : NULL;
        int sigok = 1;
        if (sigp) {
            sigp += strlen("\"web_sig\":\"");
            for (int i = 0; i < 16; i++)
                if (!isxdigit((unsigned char)sigp[i])) sigok = 0;
            if (sigp[16] != '"') sigok = 0;
        }
        ok(sigp && sigok, "web: stored signature is 16 hex digits");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_list(now, 0, 0, 0, &wout, &werr) == 0 && wout &&
           has(wout, "#1 web http://93.184.216.34/feed [Site]") &&
           has(wout, "  watch page\n"),
           "web: human list names the watched URL");
        free(wout); free(werr); wout = werr = NULL;
        long long wnext = -1;
        ok(agent_schedule_next(&wnext, &werr) == 0 && wnext == 0,
           "web: next ignores web watchers");
        free(werr); werr = NULL;

        ok(agent_schedule_run(now + 5, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 0 && wst.next_due == 0 && wout && !*wout,
           "web: unchanged page fires nothing");
        free(wout); free(werr); wout = werr = NULL;
        setenv("KEPLER_WEB_CONTENT", v2, 1);
        ok(agent_schedule_run(now + 10, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 1 && wst.notified == 1 && wst.missed == 0 &&
           wst.next_due == 0 && wout &&
           has(wout, "reminder #1 \"Site\": watch page (notified)"),
           "web: run fires once when the page text changes");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_log(0, 0, &wout, &werr) == 0 && wout &&
           has(wout, "#1 Site (notified; web ") && has(wout, weburl),
           "web: history records the watched URL");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_log(0, 1, &wout, &werr) == 0 && wout &&
           has(wout, "\"web\":\"") && has(wout, weburl),
           "web: JSON history includes the watched URL");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_list(now + 10, 0, 0, 1, &wout, &werr) == 0 &&
           wout && has(wout, "\"fired\":1") &&
           has(wout, "\"last_fired\":1800000010"),
           "web: firing updates counters and stays armed");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_run(now + 20, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 0,
           "web: unchanged page does not fire again");
        free(wout); free(werr); wout = werr = NULL;
        setenv("KEPLER_WEB_FAIL", "1", 1);
        setenv("KEPLER_WEB_CONTENT", v3, 1);
        ok(agent_schedule_run(now + 25, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 0 && wout && !*wout,
           "web: fetch failure does not fire or update the signature");
        free(wout); free(werr); wout = werr = NULL;
        unsetenv("KEPLER_WEB_FAIL");
        ok(agent_schedule_run(now + 30, &wst, 0, &wout, &werr) == 0 &&
           wst.fired == 1 && wout &&
           has(wout, "reminder #1 \"Site\""),
           "web: recovery fires on the pending content change");
        free(wout); free(werr); wout = werr = NULL;
        ok(agent_schedule_cancel(1, 0, &wout, &werr) == 0,
           "web: cancel removes the web reminder");
        free(wout); free(werr); wout = werr = NULL;

        // web through the CLI
        setenv("KEPLER_SCHEDULE_DIR", webcli, 1);
        char *wh2[] = { "help" };
        ok(RUN(wh2, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "--web URL") && has(out, "readable text"),
           "cli: help documents --web URLs");
        free(out); free(err); out = err = NULL;
        char *wc1[] = { "add", "Changed", "--web", weburl, "--json" };
        ok(RUN(wc1, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"action\":\"add\"") && has(out, "\"due\":0") &&
           has(out, "\"web\":\"http://93.184.216.34/feed\""),
           "cli: add --web stores a web reminder in JSON");
        free(out); free(err); out = err = NULL;
        char *wc2[] = { "add", "Page", "--web", weburl, "--title", "Feed" };
        ok(RUN(wc2, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "scheduled reminder #2 \"Feed\" monitoring ") &&
           has(out, weburl),
           "cli: add --web prints a human confirmation");
        free(out); free(err); out = err = NULL;
        char *wl2[] = { "list" };
        ok(RUN(wl2, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "web http://93.184.216.34/feed [Feed]"),
           "cli: list shows web reminders");
        free(out); free(err); out = err = NULL;
        char *wcb1[] = { "add", "x", "--web", weburl, "--in", "1m" };
        ok(RUN(wcb1, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --web or --in/--at/--cron/--every, not both"),
           "cli: add rejects --web with --in");
        free(out); free(err); out = err = NULL;
        char *wcb2[] = { "add", "x", "--web", weburl, "--cron", "@daily" };
        ok(RUN(wcb2, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --web or --in/--at/--cron/--every, not both"),
           "cli: add rejects --web with --cron");
        free(out); free(err); out = err = NULL;
        char *wcb3[] = { "add", "x", "--web", weburl, "--every", "1h" };
        ok(RUN(wcb3, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --web or --in/--at/--cron/--every, not both"),
           "cli: add rejects --web with --every");
        free(out); free(err); out = err = NULL;
        char *wcb4[] = { "add", "x", "--web", weburl, "--watch", "/tmp" };
        ok(RUN(wcb4, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --watch or --web, not both"),
           "cli: add rejects --web with --watch");
        free(out); free(err); out = err = NULL;
        char *wcb5[] = { "add", "x", "--web" };
        ok(RUN(wcb5, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add: --web needs a value"),
           "cli: add rejects a missing --web value");
        free(out); free(err); out = err = NULL;
        char *wcb6[] = { "add", "x", "--web", weburl, "--web", weburl };
        ok(RUN(wcb6, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add: --web given twice"),
           "cli: add rejects a repeated --web");
        free(out); free(err); out = err = NULL;
        char *wcb7[] = { "add", "x", "--web", "ftp://93.184.216.34/x" };
        ok(RUN(wcb7, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "valid http:// or https:// URL"),
           "cli: add rejects an invalid --web URL");
        free(out); free(err); out = err = NULL;
        setenv("KEPLER_WEB_FAIL", "1", 1);
        char *wcb8[] = { "add", "x", "--web", weburl };
        ok(RUN(wcb8, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "cannot watch URL"),
           "cli: add reports a failed initial web fetch");
        free(out); free(err); out = err = NULL;
        unsetenv("KEPLER_WEB_FAIL");
        unsetenv("KEPLER_WEB_CONTENT");
        unsetenv("KEPLER_WEB_CACHE");
        setenv("PATH", db, 1);
        // watch through the CLI
        setenv("KEPLER_SCHEDULE_DIR", watchcli, 1);
        char *wh[] = { "help" };
        ok(RUN(wh, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "--watch PATH") && has(out, "file metadata changes"),
           "cli: help documents --watch paths");
        free(out); free(err); out = err = NULL;
        char *wa[] = { "add", "Changed", "--watch", wfile, "--json" };
        snprintf(want, sizeof want, "\"watch\":\"%s\"", wfile);
        ok(RUN(wa, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"action\":\"add\"") && has(out, "\"due\":0") &&
           has(out, want),
           "cli: add --watch stores a watch reminder in JSON");
        free(out); free(err); out = err = NULL;
        char *wa2[] = { "add", "Watching", "--watch", wfile, "--title",
                        "File" };
        ok(RUN(wa2, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "scheduled reminder #2 \"File\" watching ") &&
           has(out, wfile),
           "cli: add --watch prints a human confirmation");
        free(out); free(err); out = err = NULL;
        char *wl[] = { "list" };
        snprintf(want, sizeof want, "watch %s [File]", wfile);
        ok(RUN(wl, 0, rc, out, err) == 0 && rc == 0 && has(out, want),
           "cli: list shows watch reminders");
        free(out); free(err); out = err = NULL;
        char *wb1[] = { "add", "x", "--watch", wfile, "--in", "1m" };
        ok(RUN(wb1, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --watch or --in/--at/--cron/--every, not both"),
           "cli: add rejects --watch with --in");
        free(out); free(err); out = err = NULL;
        char *wb2[] = { "add", "x", "--watch", wfile, "--cron", "@daily" };
        ok(RUN(wb2, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --watch or --in/--at/--cron/--every, not both"),
           "cli: add rejects --watch with --cron");
        free(out); free(err); out = err = NULL;
        char *wb3[] = { "add", "x", "--watch", wfile, "--every", "1h" };
        ok(RUN(wb3, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --watch or --in/--at/--cron/--every, not both"),
           "cli: add rejects --watch with --every");
        free(out); free(err); out = err = NULL;
        char *wb4[] = { "add", "x", "--watch" };
        ok(RUN(wb4, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add: --watch needs a value"),
           "cli: add rejects a missing --watch value");
        free(out); free(err); out = err = NULL;
        char *wb5[] = { "add", "x", "--watch", wfile, "--watch", wfile };
        ok(RUN(wb5, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add: --watch given twice"),
           "cli: add rejects a repeated --watch");
        free(out); free(err); out = err = NULL;
        char *wb6[] = { "add", "x", "--watch", nofile };
        ok(RUN(wb6, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "cannot watch") && has(err, "No such file"),
           "cli: add rejects a missing watched path");
        free(out); free(err); out = err = NULL;
        char *wb7[] = { "add", "x", "--watch", "" };
        ok(RUN(wb7, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "needs a non-empty \"watch\" path"),
           "cli: add rejects an empty watched path");
        free(out); free(err); out = err = NULL;
    }

    {   // system event triggers: proc/power/net, list/run/history/CLI
        char evstore[PATH_MAX], evcli[PATH_MAX], evbad[PATH_MAX];
        char evbadfile[PATH_MAX], evsys[PATH_MAX], evsysempty[PATH_MAX];
        char evclass[PATH_MAX], evps[PATH_MAX], evac[PATH_MAX];
        char evnet[PATH_MAX], evif[PATH_MAX], evscript[PATH_MAX];
        char evlog[PATH_MAX], pname[32], spec[64];
        snprintf(evstore, sizeof evstore, "%s/evstore", dir);
        snprintf(evcli, sizeof evcli, "%s/evcli", dir);
        snprintf(evbad, sizeof evbad, "%s/evbad", dir);
        snprintf(evbadfile, sizeof evbadfile, "%s/schedule.jsonl", evbad);
        snprintf(evsys, sizeof evsys, "%s/evsys", dir);
        snprintf(evsysempty, sizeof evsysempty, "%s/evsysempty", dir);
        snprintf(evclass, sizeof evclass, "%s/class", evsys);
        snprintf(evps, sizeof evps, "%s/power_supply", evclass);
        snprintf(evac, sizeof evac, "%s/AC0", evps);
        snprintf(evnet, sizeof evnet, "%s/net", evclass);
        snprintf(evif, sizeof evif, "%s/eth9", evnet);
        snprintf(evlog, sizeof evlog, "%s/notify-evt.log", dir);
        snprintf(pname, sizeof pname, "k%05ld", (long)getpid());
        snprintf(spec, sizeof spec, "proc:%s", pname);
        snprintf(evscript, sizeof evscript, "%s/%s", dir, pname);
        ok(mkdir(evsys, 0755) == 0 && mkdir(evsysempty, 0755) == 0 &&
           mkdir(evclass, 0755) == 0 && mkdir(evps, 0755) == 0 &&
           mkdir(evac, 0755) == 0 && mkdir(evnet, 0755) == 0 &&
           mkdir(evif, 0755) == 0,
           "event: create fake sysfs fixtures");
        char evpath[PATH_MAX];
        snprintf(evpath, sizeof evpath, "%s/type", evac);
        ok(put_text(evpath, "Mains\n") == 0, "event: fake AC supply type");
        snprintf(evpath, sizeof evpath, "%s/online", evac);
        ok(put_text(evpath, "1\n") == 0, "event: fake AC supply online");
        snprintf(evpath, sizeof evpath, "%s/operstate", evif);
        ok(put_text(evpath, "up\n") == 0, "event: fake interface operstate");
        ok(make_script(evscript, "#!/bin/sh\nsleep 20\n") == 0,
           "event: create named helper process script");

        setenv("KEPLER_SYSFS_ROOT", evsys, 1);
        setenv("KEPLER_SCHEDULE_DIR", evstore, 1);
        setenv("PATH", db, 1);
        setenv("NOTIFY_LOG", evlog, 1);
        if (evlog[0]) unlink(evlog);
        const char *old_ss = getenv("KEPLER_SYSFS_ROOT");
        char *saved_ss = old_ss ? strdup(old_ss) : NULL;

        char *eout = NULL, *eerr = NULL;
        long long eid = 0;
        AgentScheduleRunStats est;
        ok(agent_schedule_add_event("T", "m", "", now, &eid, 0, &eout,
                                    &eerr) == -1 &&
           has(eerr, "needs a non-empty \"event\" source"),
           "event: add rejects an empty event source");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_add_event("T", "m", "bogus:x", now, &eid, 0,
                                    &eout, &eerr) == -1 &&
           has(eerr, "expected proc:NAME, power:ac or net:IFACE"),
           "event: add rejects an unknown event source");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_add_event("T", "m", "proc:", now, &eid, 0, &eout,
                                    &eerr) == -1 &&
           has(eerr, "proc:NAME needs a process name"),
           "event: add rejects an empty proc name");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_add_event("T", "m", "proc:abcdefghijklmnop", now,
                                    &eid, 0, &eout, &eerr) == -1 &&
           has(eerr, "1..15 bytes"),
           "event: add rejects a proc name longer than 15 bytes");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_add_event("T", "m", "proc:a b", now, &eid, 0,
                                    &eout, &eerr) == -1 &&
           has(eerr, "printable non-space"),
           "event: add rejects spaces in a proc name");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_add_event("T", "m", "power:usb", now, &eid, 0,
                                    &eout, &eerr) == -1 &&
           has(eerr, "only power:ac is supported"),
           "event: add rejects unsupported power sources");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_add_event("T", "m", "net:a/b", now, &eid, 0, &eout,
                                    &eerr) == -1 &&
           has(eerr, "without '/'"),
           "event: add rejects slashes in interface names");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_add_event("T", "m", "net:eth-missing9", now, &eid,
                                    0, &eout, &eerr) == -1 &&
           has(eerr, "cannot watch event net:eth-missing9") &&
           has(eerr, "unavailable"),
           "event: add reports a missing network interface");
        free(eout); free(eerr); eout = eerr = NULL;
        setenv("KEPLER_SYSFS_ROOT", evsysempty, 1);
        ok(agent_schedule_add_event("T", "m", "power:ac", now, &eid, 0,
                                    &eout, &eerr) == -1 &&
           has(eerr, "cannot watch event power:ac") &&
           has(eerr, "no power-supply information"),
           "event: add reports missing power-supply information");
        free(eout); free(eerr); eout = eerr = NULL;
        setenv("KEPLER_SYSFS_ROOT", evsys, 1);

        ok(agent_schedule_add_event("Proc Off", "proc note", spec, now, &eid,
                                    0, &eout, &eerr) == 0 && eid == 1 &&
           has(eout, "scheduled reminder #1 \"Proc Off\" watching event ") &&
           has(eout, spec),
           "event: add proc trigger prints a human confirmation");
        free(eout); free(eerr); eout = eerr = NULL;
        char want[512];
        snprintf(want, sizeof want,
                 "\"due\":0,\"every\":0,\"event\":\"%s\","
                 "\"event_sig\":\"stopped\"", spec);
        ok(agent_schedule_list(now, 0, 0, 1, &eout, &eerr) == 0 && eout &&
           has(eout, want),
           "event: JSON list includes event source and initial state");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_add_event("AC", "plug note", "power:ac", now, &eid,
                                    0, &eout, &eerr) == 0 && eid == 2 &&
           has(eout, "watching event power:ac"),
           "event: add AC power trigger");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_add_event("Link", "link note", "net:eth9", now,
                                    &eid, 0, &eout, &eerr) == 0 && eid == 3 &&
           has(eout, "watching event net:eth9"),
           "event: add network link trigger");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_list(now, 0, 0, 1, &eout, &eerr) == 0 && eout &&
           has(eout, "\"event\":\"power:ac\",\"event_sig\":\"online\"") &&
           has(eout, "\"event\":\"net:eth9\",\"event_sig\":\"up\""),
           "event: JSON list stores power and link initial states");
        free(eout); free(eerr); eout = eerr = NULL;
        snprintf(want, sizeof want, "#2 event power:ac [AC]");
        ok(agent_schedule_list(now, 0, 0, 0, &eout, &eerr) == 0 && eout &&
           has(eout, want) && has(eout, "event net:eth9 [Link]") &&
           has(eout, "  proc note\n"),
           "event: human list shows event sources and messages");
        free(eout); free(eerr); eout = eerr = NULL;
        long long enext = -1;
        ok(agent_schedule_next(&enext, &eerr) == 0 && enext == 0,
           "event: next ignores event triggers");
        free(eerr); eerr = NULL;

        ok(agent_schedule_run(now + 10, &est, 0, &eout, &eerr) == 0 &&
           est.fired == 0 && est.next_due == 0 && eout && !*eout,
           "event: unchanged system state fires nothing");
        free(eout); free(eerr); eout = eerr = NULL;

        snprintf(evpath, sizeof evpath, "%s/online", evac);
        ok(put_text(evpath, "0\n") == 0, "event: unplug the fake AC supply");
        ok(agent_schedule_run(now + 20, &est, 0, &eout, &eerr) == 0 &&
           est.fired == 1 && est.notified == 1 && est.missed == 0 &&
           eout && has(eout, "reminder #2 \"AC\": plug note (notified)"),
           "event: run fires once when AC state changes");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_log(0, 0, &eout, &eerr) == 0 && eout &&
           has(eout, "; event power:ac)"),
           "event: history records the event source");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_log(0, 1, &eout, &eerr) == 0 && eout &&
           has(eout, "\"event\":\"power:ac\""),
           "event: JSON history includes the event source");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_list(now + 20, 0, 0, 1, &eout, &eerr) == 0 && eout &&
           has(eout, "\"event\":\"power:ac\",\"event_sig\":\"offline\"") &&
           has(eout, "\"fired\":1") && has(eout, "\"last_fired\":1800000020"),
           "event: firing re-arms with the new state and counters");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_run(now + 30, &est, 0, &eout, &eerr) == 0 &&
           est.fired == 0,
           "event: stable state does not re-fire");
        free(eout); free(eerr); eout = eerr = NULL;

        snprintf(evpath, sizeof evpath, "%s/operstate", evif);
        ok(put_text(evpath, "down\n") == 0, "event: bring the fake link down");
        ok(agent_schedule_run(now + 40, &est, 0, &eout, &eerr) == 0 &&
           est.fired == 1 && eout &&
           has(eout, "reminder #3 \"Link\": link note (notified)"),
           "event: run fires when a network link goes down");
        free(eout); free(eerr); eout = eerr = NULL;
        unlink(evpath);
        ok(agent_schedule_run(now + 50, &est, 0, &eout, &eerr) == 0 &&
           est.fired == 0 && eout && !*eout,
           "event: unavailable source does not fire or update state");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(put_text(evpath, "up\n") == 0, "event: bring the fake link back");
        ok(agent_schedule_run(now + 60, &est, 0, &eout, &eerr) == 0 &&
           est.fired == 1 && eout &&
           has(eout, "reminder #3 \"Link\": link note (notified)"),
           "event: recovery fires the pending link change");
        free(eout); free(eerr); eout = eerr = NULL;

        ok(agent_schedule_run(now + 70, &est, 0, &eout, &eerr) == 0 &&
           est.fired == 0,
           "event: state stable again after recovery");
        free(eout); free(eerr); eout = eerr = NULL;
        pid_t cpid = fork();
        if (cpid == 0) {
            execl(evscript, evscript, (char *)NULL);
            _exit(127);
        }
        int named = 0;
        for (int i = 0; i < 100 && cpid > 0; i++) {
            char cp[64], cm[64];
            snprintf(cp, sizeof cp, "/proc/%ld/comm", (long)cpid);
            FILE *cf = fopen(cp, "r");
            if (cf) {
                if (fgets(cm, sizeof cm, cf) && has(cm, pname)) named = 1;
                fclose(cf);
            }
            if (named) break;
            sleep_ms(10);
        }
        ok(cpid > 0 && named, "event: fake process runs under the watched name");
        ok(agent_schedule_run(now + 80, &est, 0, &eout, &eerr) == 0 &&
           est.fired == 1 && eout &&
           has(eout, "reminder #1 \"Proc Off\": proc note (notified)"),
           "event: run fires when the watched process appears");
        free(eout); free(eerr); eout = eerr = NULL;
        if (cpid > 0) {
            kill(cpid, SIGKILL);
            int cst = 0;
            while (waitpid(cpid, &cst, 0) < 0 && errno == EINTR) {}
            /* Give /proc a moment to drop the exited task's entry. */
            for (int i = 0; i < 100; i++) {
                char cp[64];
                snprintf(cp, sizeof cp, "/proc/%ld/comm", (long)cpid);
                if (access(cp, F_OK) != 0) break;
                sleep_ms(10);
            }
        }
        ok(agent_schedule_run(now + 90, &est, 0, &eout, &eerr) == 0 &&
           est.fired == 1 && eout &&
           has(eout, "reminder #1 \"Proc Off\": proc note (notified)"),
           "event: run fires again when the watched process exits");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(agent_schedule_run(now + 100, &est, 0, &eout, &eerr) == 0 &&
           est.fired == 0,
           "event: stopped process does not refire");
        free(eout); free(eerr); eout = eerr = NULL;
        for (long long cid = 1; cid <= 3; cid++) {
            ok(agent_schedule_cancel(cid, 0, &eout, &eerr) == 0,
               cid == 1 ? "event: cancel proc trigger"
                        : cid == 2 ? "event: cancel power trigger"
                                   : "event: cancel link trigger");
            free(eout); free(eerr); eout = eerr = NULL;
        }

        // malformed stored event fixtures
        ok(mkdir(evbad, 0700) == 0, "event: malformed fixture directory");
        setenv("KEPLER_SCHEDULE_DIR", evbad, 1);
        ok(put_text(evbadfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":0,\"event\":\"bogus:x\",\"event_sig\":\"running\","
            "\"created\":1,\"updated\":1,\"last_fired\":0,\"fired\":0}\n") == 0,
           "event: fixture with unknown source");
        ok(agent_schedule_list(now, 0, 0, 0, &eout, &eerr) == -1 &&
           has(eerr, "schedule store is malformed on line 1"),
           "event: unknown stored event source is rejected");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(put_text(evbadfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":0,\"event\":\"power:ac\",\"event_sig\":\"running\","
            "\"created\":1,\"updated\":1,\"last_fired\":0,\"fired\":0}\n") == 0,
           "event: fixture with mismatched state signature");
        ok(agent_schedule_list(now, 0, 0, 0, &eout, &eerr) == -1 &&
           has(eerr, "schedule store is malformed on line 1"),
           "event: mismatched event state signature is rejected");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(put_text(evbadfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":5,"
            "\"every\":0,\"event\":\"power:ac\",\"event_sig\":\"online\","
            "\"created\":1,\"updated\":1,\"last_fired\":0,\"fired\":0}\n") == 0,
           "event: fixture with a non-zero due time");
        ok(agent_schedule_list(now, 0, 0, 0, &eout, &eerr) == -1 &&
           has(eerr, "schedule store is malformed on line 1"),
           "event: stored event trigger with due is rejected");
        free(eout); free(eerr); eout = eerr = NULL;
        ok(put_text(evbadfile,
            "{\"id\":1,\"title\":\"T\",\"message\":\"m\",\"due\":0,"
            "\"every\":0,\"event\":\"power:ac\",\"event_sig\":\"online\","
            "\"watch\":\"/tmp\",\"watch_sig\":\"1\","
            "\"created\":1,\"updated\":1,\"last_fired\":0,\"fired\":0}\n") == 0,
           "event: fixture combining event and watch");
        ok(agent_schedule_list(now, 0, 0, 0, &eout, &eerr) == -1 &&
           has(eerr, "schedule store is malformed on line 1"),
           "event: stored event combined with watch is rejected");
        free(eout); free(eerr); eout = eerr = NULL;

        // CLI --event
        setenv("KEPLER_SCHEDULE_DIR", evcli, 1);
        setenv("KEPLER_SYSFS_ROOT", evsys, 1);
        setenv("PATH", db, 1);
        char *eh[] = { "help" };
        ok(RUN(eh, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "--event SPEC") && has(out, "proc:NAME"),
           "cli: help documents --event sources");
        free(out); free(err); out = err = NULL;
        char *ea1[] = { "add", "Power", "--event", "power:ac", "--json" };
        ok(RUN(ea1, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"action\":\"add\"") && has(out, "\"due\":0") &&
           has(out, "\"event\":\"power:ac\",\"event_sig\":\"offline\""),
           "cli: add --event stores an event reminder in JSON");
        free(out); free(err); out = err = NULL;
        char *ea2[] = { "add", "Net", "--event", "net:eth9", "--title",
                        "Link" };
        ok(RUN(ea2, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "scheduled reminder #2 \"Link\" watching event net:eth9"),
           "cli: add --event prints a human confirmation");
        free(out); free(err); out = err = NULL;
        char *el[] = { "list" };
        ok(RUN(el, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "event power:ac [Reminder]") &&
           has(out, "event net:eth9 [Link]"),
           "cli: list shows event reminders");
        free(out); free(err); out = err = NULL;
        char *ec1[] = { "add", "x", "--event", "power:ac", "--in", "1m" };
        ok(RUN(ec1, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --event or --in/--at/--cron/--every, not both"),
           "cli: add rejects --event with --in");
        free(out); free(err); out = err = NULL;
        char *ec2[] = { "add", "x", "--event", "power:ac", "--cron", "@daily" };
        ok(RUN(ec2, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --event or --in/--at/--cron/--every, not both"),
           "cli: add rejects --event with --cron");
        free(out); free(err); out = err = NULL;
        char *ec3[] = { "add", "x", "--event", "power:ac", "--every", "1h" };
        ok(RUN(ec3, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --event or --in/--at/--cron/--every, not both"),
           "cli: add rejects --event with --every");
        free(out); free(err); out = err = NULL;
        char *ec4[] = { "add", "x", "--event", "power:ac", "--watch", "/tmp" };
        ok(RUN(ec4, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --event or --watch/--web, not both"),
           "cli: add rejects --event with --watch");
        free(out); free(err); out = err = NULL;
        char *ec5[] = { "add", "x", "--event", "power:ac", "--web",
                        "http://93.184.216.34/x" };
        ok(RUN(ec5, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --event or --watch/--web, not both"),
           "cli: add rejects --event with --web");
        free(out); free(err); out = err = NULL;
        char *ec6[] = { "add", "x", "--event" };
        ok(RUN(ec6, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add: --event needs a value"),
           "cli: add rejects a missing --event value");
        free(out); free(err); out = err = NULL;
        char *ec7[] = { "add", "x", "--event", "power:ac", "--event",
                        "power:ac" };
        ok(RUN(ec7, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add: --event given twice"),
           "cli: add rejects a repeated --event");
        free(out); free(err); out = err = NULL;
        char *ec8[] = { "add", "x", "--event", "bogus:1" };
        ok(RUN(ec8, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "expected proc:NAME, power:ac or net:IFACE"),
           "cli: add rejects an invalid --event source");
        free(out); free(err); out = err = NULL;
        setenv("KEPLER_SYSFS_ROOT", evsysempty, 1);
        char *ec9[] = { "add", "x", "--event", "power:ac" };
        ok(RUN(ec9, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "cannot watch event power:ac"),
           "cli: add reports a missing event source");
        free(out); free(err); out = err = NULL;
        setenv("KEPLER_SYSFS_ROOT", evsys, 1);
        if (saved_ss) {
            setenv("KEPLER_SYSFS_ROOT", old_ss, 1);
            free(saved_ss);
        } else {
            unsetenv("KEPLER_SYSFS_ROOT");
        }
    }

    {   // run: notify, repeat catch-up collapsing and history log
        setenv("KEPLER_SCHEDULE_DIR", rundir, 1);
        setenv("PATH", db, 1);
        setenv("NOTIFY_LOG", logfile, 1);
        if (logfile[0]) unlink(logfile);

        ok(agent_schedule_add("Tea", "drink tea", now + 10, 0, now, &id, 0,
                              &out, &err) == 0 && id == 1,
           "run: schedule one-shot reminder");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_add("Hourly", "stretch", now + 100, 60, now, &id, 0,
                              &out, &err) == 0 && id == 2,
           "run: schedule repeating reminder");
        free(out); free(err); out = err = NULL;

        AgentScheduleRunStats st;
        ok(agent_schedule_run(now + 10, &st, 0, &out, &err) == 0 && out,
           "run: first due reminder fires");
        ok(st.fired == 1 && st.notified == 1 && st.notify_failed == 0 &&
           st.missed == 0 && st.next_due == now + 100,
           "run: stats count one notified reminder and the next due");
        ok(has(out, "reminder #1 \"Tea\": drink tea (notified)"),
           "run: human output names the fired reminder");
        free(out); free(err); out = err = NULL;

        char *nlog = read_file_all(logfile, NULL);
        ok(nlog && has(nlog, "Tea") && has(nlog, "drink tea") &&
           has(nlog, "END\n"),
           "run: notify-send receives title and message as arguments");
        free(nlog);

        ok(agent_schedule_list(now + 10, 0, 0, 0, &out, &err) == 0 && out &&
           has(out, "#2 ") && !has(out, "#1 "),
           "run: one-shot reminder is removed after firing");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_run(now + 400, &st, 1, &out, &err) == 0 && out &&
           !strcmp(out, "{\"format\":\"kepler-schedule-run\",\"version\":1,"
                        "\"fired\":1,\"notified\":1,\"notify_failed\":0,"
                        "\"missed\":5,\"next_due\":1800000460,"
                        "\"spoken\":0,\"speak_failed\":0}\n"),
           "run: JSON summary collapses 5 missed repeats");
        ok(st.fired == 1 && st.notified == 1 && st.missed == 5 &&
           st.next_due == now + 460,
           "run: repeat catch-up stats match the JSON summary");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_run(now + 400, &st, 1, &out, &err) == 0 && out &&
           has(out, "\"fired\":0,\"notified\":0,\"notify_failed\":0,"
                    "\"missed\":0,\"next_due\":1800000460"),
           "run: repeated tick with nothing due reports zero fired");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_list(now + 400, 0, 0, 0, &out, &err) == 0 && out &&
           has(out, "#2 ") && has(out, "(1m, every 1m) [Hourly]"),
           "run: repeating reminder advances by whole intervals");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_log(1, 0, &out, &err) == 0 && out &&
           has(out, "#2 Hourly (notified; 5 missed collapsed; next ") &&
           !has(out, "#1 Tea"),
           "run: log --limit 1 shows only the newest event");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_log(0, 0, &out, &err) == 0 && out &&
           has(out, "#1 Tea (notified)") &&
           has(out, "#2 Hourly (notified; 5 missed collapsed") &&
           has(out, "5 missed collapsed"),
           "run: log shows both events and the collapsed count");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_log(1, 1, &out, &err) == 0 && out &&
           has(out, "{\"format\":\"kepler-schedule-log\",\"version\":1,"
                    "\"history\":[{") &&
           has(out, "\"id\":2,\"title\":\"Hourly\"") &&
           has(out, "\"notify\":\"sent\"") && !has(out, "\"id\":1"),
           "run: JSON log carries event details");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_list(now + 400, 0, 1, 1, &out, &err) == 0 && out &&
           has(out, "\"history\":[") && has(out, "\"notify\":\"sent\""),
           "run: JSON list --history includes fired events");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_cancel(2, 0, &out, &err) == 0 && out &&
           has(out, "cancelled reminder #2"),
           "run: cancel the repeating reminder");
        free(out); free(err); out = err = NULL;
        long long next = -1;
        ok(agent_schedule_next(&next, &err) == 0 && next == 0,
           "run: no pending reminder remains after cancelling");
        free(err); err = NULL;
        ok(agent_schedule_run(now + 500, &st, 0, &out, &err) == 0 && out &&
           !strcmp(out, "") && st.fired == 0,
           "run: human run with nothing due returns an empty line set");
        free(out); free(err); out = err = NULL;
    }

    {   // extreme timestamps saturate rather than overflow
        char edgedir[PATH_MAX];
        snprintf(edgedir, sizeof edgedir, "%s/edge", dir);
        setenv("KEPLER_SCHEDULE_DIR", edgedir, 1);
        ok(agent_schedule_add("Far", "future edge", LLONG_MAX, 1, LLONG_MAX,
                              &id, 0, &out, &err) == 0 && id == 1,
           "edge: add accepts a reminder at LLONG_MAX");
        free(out); free(err); out = err = NULL;
        AgentScheduleRunStats est;
        ok(agent_schedule_run(LLONG_MAX, &est, 0, &out, &err) == 0 &&
           est.fired == 1 && est.notified == est.fired &&
           est.next_due == LLONG_MAX,
           "edge: repeat catch-up saturates next due at LLONG_MAX");
        free(out); free(err); out = err = NULL;
    }

    {   // notify unavailable and notify failure still log the reminder
        setenv("KEPLER_SCHEDULE_DIR", rundir2, 1);
        setenv("PATH", emptybin, 1);
        ok(agent_schedule_add("Offline", "no notifier", now + 5, 0, now, &id,
                              0, &out, &err) == 0 && id == 1,
           "notify: schedule reminder with no notify-send");
        free(out); free(err); out = err = NULL;
        AgentScheduleRunStats st;
        ok(agent_schedule_run(now + 5, &st, 0, &out, &err) == 0 && out &&
           st.fired == 1 && st.notified == 0 && st.notify_failed == 1 &&
           st.next_due == 0,
           "notify: missing notify-send is counted as a failed delivery");
        ok(has(out, "reminder #1 \"Offline\": no notifier "
                    "(notify unavailable:") &&
           has(out, "notify-send is not installed or not on PATH"),
           "notify: unavailable output explains the missing backend");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_log(0, 1, &out, &err) == 0 && out &&
           has(out, "\"notify\":\"unavailable\"") &&
           has(out, "\"error\":\"notify-send is not installed or not on PATH\""),
           "notify: history records the unavailable backend");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_log(0, 0, &out, &err) == 0 && out &&
           has(out, "(notify unavailable: notify-send is not installed"),
           "notify: human history shows the unavailable reason");
        free(out); free(err); out = err = NULL;

        setenv("KEPLER_SCHEDULE_DIR", rundir3, 1);
        setenv("PATH", faildb, 1);
        ok(agent_schedule_add("Broken", "notifier exits 2", now + 5, 0, now,
                              &id, 0, &out, &err) == 0 && id == 1,
           "notify: schedule reminder with failing notify-send");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_run(now + 5, &st, 0, &out, &err) == 0 && out &&
           st.fired == 1 && st.notify_failed == 1,
           "notify: non-zero notify-send exit is a failed delivery");
        ok(has(out, "(notify failed: notify-send exited with status 2)"),
           "notify: failed output reports the exit status");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_log(0, 1, &out, &err) == 0 && out &&
           has(out, "\"notify\":\"failed\"") &&
           has(out, "notify-send exited with status 2"),
           "notify: history records the failed exit status");
        free(out); free(err); out = err = NULL;
    }

    {   // CLI commands and human/JSON output
        setenv("KEPLER_SCHEDULE_DIR", clidir, 1);
        setenv("PATH", db, 1);
        setenv("NOTIFY_LOG", logfile, 1);

        char *a[] = { "list" };
        ok(RUN(a, 0, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "(no scheduled reminders)\n"),
           "cli: list on an empty store is explicit");
        free(out); free(err); out = err = NULL;

        char *help[] = { "help" };
        ok(RUN(help, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "usage: kepler schedule") &&
           has(out, "--interval DURATION"),
           "cli: help prints usage including the daemon");
        free(out); free(err); out = err = NULL;

        long long realnow = (long long)time(NULL);
        char attime[32];
        snprintf(attime, sizeof attime, "%lld", realnow + 3600);
        char *ad1[] = { "add", "Drink water", "--in", "2m", "--title",
                        "Water", "--every", "1h", "--json" };
        ok(RUN(ad1, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"format\":\"kepler-schedule\",\"version\":1,"
                    "\"action\":\"add\",\"job\":{") &&
           has(out, "\"title\":\"Water\",\"message\":\"Drink water\"") &&
           has(out, "\"every\":3600"),
           "cli: add parses duration, repeat and --json");
        free(out); free(err); out = err = NULL;

        char *ad2[] = { "add", "--message", "Call mom", "--at", attime,
                        "--title", "Family" };
        ok(RUN(ad2, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "scheduled reminder #2 \"Family\"") &&
           has(out, " for 20"), "cli: add --at --message prints a human line");
        free(out); free(err); out = err = NULL;

        char *bad1[] = { "add", "x" };
        ok(RUN(bad1, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add needs --in SECONDS or --at TIMESTAMP"),
           "cli: add without a time is rejected");
        free(out); free(err); out = err = NULL;
        char *bad2[] = { "add", "--in", "1m" };
        ok(RUN(bad2, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add needs a MESSAGE"),
           "cli: add without a message is rejected");
        free(out); free(err); out = err = NULL;
        char *bad3[] = { "add", "x", "--in", "1m", "--at", attime };
        ok(RUN(bad3, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "use either --in or --at"),
           "cli: add with both --in and --at is rejected");
        free(out); free(err); out = err = NULL;
        char *bad4[] = { "add", "x", "--in", "soon" };
        ok(RUN(bad4, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "invalid --in duration: soon"),
           "cli: add rejects an invalid duration");
        free(out); free(err); out = err = NULL;
        char *bad5[] = { "add", "x", "--at", "0" };
        ok(RUN(bad5, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "--at must be a positive Unix timestamp"),
           "cli: add rejects a non-positive --at");
        free(out); free(err); out = err = NULL;
        char *bad6[] = { "add", "x", "--message", "y", "--in", "1m" };
        ok(RUN(bad6, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "either the message positionally or with --message"),
           "cli: add rejects both positional and --message text");
        free(out); free(err); out = err = NULL;
        char *bad7[] = { "add", "x", "--in", "1m", "--nope" };
        ok(RUN(bad7, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add: unknown option: --nope"),
           "cli: add rejects unknown options");
        free(out); free(err); out = err = NULL;
        char *bad8[] = { "add", "x", "--at" };
        ok(RUN(bad8, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "add: --at needs a value"),
           "cli: add rejects a missing option value");
        free(out); free(err); out = err = NULL;
        char *bad9[] = { "add", "x", "--in", "1m", "--every", "soon" };
        ok(RUN(bad9, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "invalid --every duration: soon"),
           "cli: add rejects an invalid repeat duration");
        free(out); free(err); out = err = NULL;

        char *ls[] = { "list" };
        ok(RUN(ls, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "[Water]") && has(out, "[Family]") &&
           has(out, ", every 1h) [Water]"),
           "cli: list prints both reminders with repeat info");
        free(out); free(err); out = err = NULL;

        char *lsj[] = { "list", "--json" };
        ok(RUN(lsj, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "{\"format\":\"kepler-schedule\",\"version\":1,") &&
           has(out, "\"jobs\":[") && has(out, "\"title\":\"Water\"") &&
           has(out, "\"title\":\"Family\""),
           "cli: list --json returns the snapshot");
        free(out); free(err); out = err = NULL;

        char *lsl[] = { "list", "--limit", "1" };
        ok(RUN(lsl, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "(1 of 2 reminders shown; raise limit)"),
           "cli: list --limit reports the remainder");
        free(out); free(err); out = err = NULL;

        char *lslj[] = { "list", "--json", "--limit", "1" };
        int idcount = 0;
        if (RUN(lslj, 0, rc, out, err) == 0 && rc == 0 && out)
            for (const char *p = out; (p = strstr(p, "\"id\":")); p++)
                idcount++;
        ok(idcount == 1, "cli: list --json --limit returns one job");
        free(out); free(err); out = err = NULL;

        char *lsbad[] = { "list", "--limit", "0" };
        ok(RUN(lsbad, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "between 1 and 500"), "cli: list rejects limit 0");
        free(out); free(err); out = err = NULL;
        char *lsbad2[] = { "list", "--limit", "x" };
        ok(RUN(lsbad2, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "between 1 and 500"), "cli: list rejects non-numeric limit");
        free(out); free(err); out = err = NULL;

        char *path[] = { "path", "--json" };
        ok(RUN(path, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"path\":") && has(out, "schedule.jsonl") &&
           has(out, clidir), "cli: path --json reports the store file");
        free(out); free(err); out = err = NULL;

        char *nextj[] = { "next", "--json" };
        ok(RUN(nextj, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "{\"next_due\":") && !has(out, "\"next_due\":0"),
           "cli: next --json reports the earliest due time");
        free(out); free(err); out = err = NULL;

        char *lasth[] = { "log" };
        ok(RUN(lasth, 0, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "(no reminder history)\n"),
           "cli: log before any firing is explicit");
        free(out); free(err); out = err = NULL;

        char *runj0[] = { "run", "--json" };
        ok(RUN(runj0, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"fired\":0,\"notified\":0,\"notify_failed\":0,"
                    "\"missed\":0,\"next_due\":"),
           "cli: run --json with nothing due reports zero fired");
        free(out); free(err); out = err = NULL;

        char *runh0[] = { "run" };
        ok(RUN(runh0, 0, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "(no reminders due)\n"),
           "cli: run with nothing due prints an explicit human line");
        free(out); free(err); out = err = NULL;

        char *adnow[] = { "add", "Now", "--in", "0", "--title", "Immediate" };
        ok(RUN(adnow, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "scheduled reminder #3 \"Immediate\""),
           "cli: add --in 0 schedules an immediate reminder");
        free(out); free(err); out = err = NULL;

        char *runh[] = { "run" };
        ok(RUN(runh, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "reminder #3 \"Immediate\": Now (notified)"),
           "cli: run fires a due reminder in human mode");
        free(out); free(err); out = err = NULL;

        char *logh[] = { "log" };
        ok(RUN(logh, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "#3 Immediate (notified)") && has(out, "  Now\n"),
           "cli: log shows the fired reminder and its message");
        free(out); free(err); out = err = NULL;

        char *logj[] = { "log", "--json" };
        ok(RUN(logj, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"notify\":\"sent\"") && has(out, "\"id\":3"),
           "cli: log --json includes event details");
        free(out); free(err); out = err = NULL;

        char *adnow2[] = { "add", "Second now", "--in", "0" };
        ok(RUN(adnow2, 0, rc, out, err) == 0 && rc == 0,
           "cli: schedule a second immediate reminder");
        free(out); free(err); out = err = NULL;
        char *runj[] = { "run", "--json" };
        ok(RUN(runj, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"fired\":1,\"notified\":1,\"notify_failed\":0,"
                    "\"missed\":0"),
           "cli: run --json reports the fired reminder");
        free(out); free(err); out = err = NULL;

        char *canj[] = { "cancel", "1", "--json" };
        ok(RUN(canj, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"action\":\"cancel\",\"id\":1,\"title\":\"Water\""),
           "cli: cancel --json reports the removed reminder");
        free(out); free(err); out = err = NULL;
        char *canh[] = { "cancel", "2" };
        ok(RUN(canh, 0, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "cancelled reminder #2 \"Family\"\n"),
           "cli: cancel prints a human confirmation");
        free(out); free(err); out = err = NULL;
        char *canbad[] = { "cancel" };
        ok(RUN(canbad, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "cancel needs a reminder ID"),
           "cli: cancel without an id is rejected");
        free(out); free(err); out = err = NULL;
        char *canbad2[] = { "cancel", "0" };
        ok(RUN(canbad2, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "reminder id must be a positive integer"),
           "cli: cancel rejects id 0");
        free(out); free(err); out = err = NULL;
        char *canbad3[] = { "cancel", "99" };
        ok(RUN(canbad3, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "no reminder #99"),
           "cli: cancel reports an unknown id");
        free(out); free(err); out = err = NULL;
        char *canbad4[] = { "cancel", "1", "extra" };
        ok(RUN(canbad4, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "cancel: unexpected argument: extra"),
           "cli: cancel rejects extra arguments");
        free(out); free(err); out = err = NULL;
        char *canbad5[] = { "cancel", "--nope" };
        ok(RUN(canbad5, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "cancel: unknown option: --nope"),
           "cli: cancel rejects unknown options");
        free(out); free(err); out = err = NULL;

        char *unk[] = { "wat" };
        ok(RUN(unk, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "unknown command: wat") && has(err, "usage:"),
           "cli: unknown command prints usage on stderr");
        free(out); free(err); out = err = NULL;

        char *def[] = { "--json" };
        ok(RUN(def, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "{\"format\":\"kepler-schedule\""),
           "cli: leading --json applies to the default list");
        free(out); free(err); out = err = NULL;

        char *dhelp[] = { "daemon", "--help" };
        ok(RUN(dhelp, 0, rc, out, err) == 0 && rc == 0 &&
           has(out, "usage: kepler daemon"),
           "cli: schedule daemon --help is available");
        free(out); free(err); out = err = NULL;
        char *dhelp2[] = { "--help" };
        ok(run_fn(schedule_daemon_cmd, 1, dhelp2, 0, &out, &err, &rc) == 0 &&
           rc == 0 && has(out, "usage: kepler daemon"),
           "cli: daemon --help is available directly");
        free(out); free(err); out = err = NULL;
    }

    {   // daemon lock and foreground loop
        setenv("KEPLER_SCHEDULE_DIR", daemondir, 1);
        char *lerr = NULL;
        int fd1 = agent_schedule_daemon_lock(&lerr);
        ok(fd1 >= 0 && !lerr, "daemon: first lock acquisition succeeds");
        free(lerr); lerr = NULL;
        int fd2 = agent_schedule_daemon_lock(&lerr);
        ok(fd2 < 0 && lerr && has(lerr, "another kepler schedule daemon"),
           "daemon: second lock reports an already-running daemon");
        free(lerr); lerr = NULL;
        if (fd1 >= 0) close(fd1);
        int fd3 = agent_schedule_daemon_lock(&lerr);
        ok(fd3 >= 0, "daemon: lock can be re-acquired after release");
        if (fd3 >= 0) close(fd3);
        free(lerr); lerr = NULL;

        char *badloop[] = { "--interval", "0s" };
        ok(run_fn(schedule_daemon_cmd, 2, badloop, 0, &out, &err, &rc) == 0 &&
           rc == 1 && has(err, "--interval must be between 1s and 24h"),
           "daemon: rejects a zero interval");
        free(out); free(err); out = err = NULL;

        fd1 = agent_schedule_daemon_lock(&lerr);
        char *locked[] = { "--interval", "1" };
        int r = run_fn(schedule_daemon_cmd, 2, locked, 0, &out, &err, &rc);
        ok(r == 0 && rc == 1 && err &&
           has(err, "another kepler schedule daemon is already running"),
           "daemon: CLI refuses to start while the lock is held");
        free(out); free(err); out = err = NULL;
        if (fd1 >= 0) close(fd1);
        free(lerr); lerr = NULL;

        setenv("KEPLER_SCHEDULE_DIR", daemon2, 1);
        setenv("PATH", db, 1);
        setenv("NOTIFY_LOG", logfile, 1);
        long long realnow = (long long)time(NULL);
        ok(agent_schedule_add("Daemon", "wake up", realnow, 0, realnow, &id, 0,
                              &out, &err) == 0 && id == 1,
           "daemon: schedule an immediate reminder for the child loop");
        free(out); free(err); out = err = NULL;

        char dout[] = "/tmp/ksched-daemon-XXXXXX";
        int dofd = mkstemp(dout);
        ok(dofd >= 0, "daemon: create capture file for child stdout");
        if (dofd >= 0) {
            fflush(stdout);
            fflush(stderr);
            pid_t pid = fork();
            if (pid == 0) {
                dup2(dofd, STDOUT_FILENO);
                dup2(dofd, STDERR_FILENO);
                close(dofd);
                char *args[] = { "--interval", "1", "--json" };
                int crc = schedule_daemon_cmd(3, args, 0);
                _exit(crc);
            }
            close(dofd);
            char hist[PATH_MAX];
            snprintf(hist, sizeof hist, "%s/history.jsonl", daemon2);
            int fired = 0;
            for (int i = 0; i < 500 && pid > 0; i++) {
                char *h = read_file_all(hist, NULL);
                if (h && has(h, "\"title\":\"Daemon\"")) fired = 1;
                free(h);
                if (fired) break;
                sleep_ms(20);
            }
            ok(pid > 0 && fired, "daemon: child loop fires the due reminder");
            int held = 0;
            if (fired) {
                char *derr = NULL;
                held = agent_schedule_daemon_lock(&derr) < 0 && derr &&
                       has(derr, "already running");
                free(derr);
            }
            ok(held, "daemon: running child holds the daemon lock");
            if (pid > 0) {
                kill(pid, SIGTERM);
                int status = 0;
                int waited = 0;
                for (int i = 0; i < 250; i++) {
                    pid_t w = waitpid(pid, &status, WNOHANG);
                    if (w == pid) { waited = 1; break; }
                    sleep_ms(20);
                }
                if (!waited) {
                    kill(pid, SIGKILL);
                    waitpid(pid, &status, 0);
                }
                ok(waited && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                   "daemon: SIGTERM stops the loop with exit code 0");
            }
            char *cout = NULL;
            int cfd = open(dout, O_RDONLY);
            if (cfd >= 0) {
                read_fd_all(cfd, &cout);
                close(cfd);
            }
            ok(cout && has(cout, "\"format\":\"kepler-schedule-daemon\"") &&
               has(cout, "\"event\":\"started\"") && has(cout, "\"interval\":1") &&
               has(cout, "\"format\":\"kepler-schedule-run\"") &&
               has(cout, "\"fired\":1,\"notified\":1"),
               "daemon: JSON startup banner and fired summary reach stdout");
            free(cout);
            unlink(dout);
        }
    }

    {   // daemon systemd sd_notify protocol: READY=1, WATCHDOG=1, STOPPING=1
        const char *old_ns = getenv("NOTIFY_SOCKET");
        char *saved_ns = old_ns ? strdup(old_ns) : NULL;
        const char *old_wd = getenv("WATCHDOG_USEC");
        char *saved_wd = old_wd ? strdup(old_wd) : NULL;
        char sddir[PATH_MAX], spath[128];
        snprintf(sddir, sizeof sddir, "%s/daemonsd", dir);
        snprintf(spath, sizeof spath, "/tmp/ksched-notify-%ld", (long)getpid());
        unlink(spath);
        int sfd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
        struct sockaddr_un sa;
        memset(&sa, 0, sizeof sa);
        sa.sun_family = AF_UNIX;
        snprintf(sa.sun_path, sizeof sa.sun_path, "%s", spath);
        int bound = sfd >= 0 &&
                    bind(sfd, (struct sockaddr *)&sa, sizeof sa) == 0;
        ok(bound, "daemon: bind fake systemd NOTIFY_SOCKET");
        if (bound) {
            chmod(spath, 0600);
            setenv("KEPLER_SCHEDULE_DIR", sddir, 1);
            setenv("NOTIFY_SOCKET", spath, 1);
            setenv("WATCHDOG_USEC", "200000", 1);
            pid_t pid = fork();
            if (pid == 0) {
                int dn = open("/dev/null", O_WRONLY);
                if (dn >= 0) {
                    dup2(dn, STDOUT_FILENO);
                    dup2(dn, STDERR_FILENO);
                    if (dn > STDERR_FILENO) close(dn);
                }
                close(sfd);
                char *args[] = { "--interval", "1", "--json" };
                _exit(schedule_daemon_cmd(3, args, 0));
            }
            int got_ready = 0, got_wd = 0, got_stop = 0;
            char msg[128];
            for (int i = 0; i < 40 && !(got_ready && got_wd); i++) {
                if (recv_notify(sfd, msg, sizeof msg, 150) != 0) continue;
                if (!strcmp(msg, "READY=1")) got_ready = 1;
                else if (!strcmp(msg, "WATCHDOG=1")) got_wd = 1;
            }
            ok(pid > 0 && got_ready,
               "daemon: sends READY=1 to NOTIFY_SOCKET");
            ok(got_wd, "daemon: sends WATCHDOG=1 heartbeats for WATCHDOG_USEC");
            if (pid > 0) kill(pid, SIGTERM);
            for (int i = 0; i < 40 && !got_stop; i++) {
                if (recv_notify(sfd, msg, sizeof msg, 100) != 0) continue;
                if (!strcmp(msg, "STOPPING=1")) got_stop = 1;
            }
            ok(got_stop, "daemon: sends STOPPING=1 to NOTIFY_SOCKET");
            if (pid > 0) {
                int status = 0, waited = 0;
                for (int i = 0; i < 250; i++) {
                    pid_t w = waitpid(pid, &status, WNOHANG);
                    if (w == pid) { waited = 1; break; }
                    sleep_ms(20);
                }
                if (!waited) {
                    kill(pid, SIGKILL);
                    waitpid(pid, &status, 0);
                }
                ok(waited && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                   "daemon: exits cleanly after the systemd stop request");
            }
        }
        if (sfd >= 0) close(sfd);
        unlink(spath);
        if (saved_ns) setenv("NOTIFY_SOCKET", saved_ns, 1);
        else unsetenv("NOTIFY_SOCKET");
        if (saved_wd) setenv("WATCHDOG_USEC", saved_wd, 1);
        else unsetenv("WATCHDOG_USEC");
        free(saved_ns);
        free(saved_wd);
    }

    {   // read-only snapshots and the visual planner HTML dashboard
        char snapdir[PATH_MAX], plandir[PATH_MAX], pqueue[PATH_MAX];
        char htmlpath[PATH_MAX], xdgroot[PATH_MAX], xdgout[PATH_MAX], month[16];
        snprintf(snapdir, sizeof snapdir, "%s/snapshot", dir);
        snprintf(plandir, sizeof plandir, "%s/planner", dir);
        snprintf(pqueue, sizeof pqueue, "%s/planner-queue", dir);
        snprintf(htmlpath, sizeof htmlpath, "%s/out/planner.html", plandir);
        snprintf(xdgroot, sizeof xdgroot, "%s/xdg", dir);
        snprintf(xdgout, sizeof xdgout, "%s/kepler/planner.html", xdgroot);
        setenv("PATH", db, 1);

        // snapshot: fixed-time store with a fired repeating job and an event job
        setenv("KEPLER_SCHEDULE_DIR", snapdir, 1);
        long long sp_id = 0, se_id = 0;
        ok(agent_schedule_add("Повтор", "тело", now + 10, 60, now, &sp_id, 0,
                              &out, &err) == 0 && sp_id == 1,
           "snapshot: add repeating reminder");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_add_event("Событие", "ждём", "proc:nosuchprocxyz",
                                    now, &se_id, 0, &out, &err) == 0 &&
           se_id == 2,
           "snapshot: add event trigger");
        free(out); free(err); out = err = NULL;
        AgentScheduleRunStats st;
        memset(&st, 0, sizeof st);
        ok(agent_schedule_run(now + 20, &st, 0, &out, &err) == 0 &&
           st.fired == 1,
           "snapshot: fire the due repeating reminder");
        free(out); free(err); out = err = NULL;
        AgentScheduleSnapshot snap;
        memset(&snap, 0, sizeof snap);
        ok(agent_schedule_snapshot(now + 30, 100, &snap, &err) == 0 &&
           snap.njobs == 2 && snap.nhistory == 1,
           "snapshot: copies jobs and history from the store");
        free(err); err = NULL;
        if (snap.njobs == 2 && snap.nhistory == 1) {
            int saw_repeat = 0, saw_event = 0;
            for (int i = 0; i < snap.njobs; i++) {
                const AgentScheduleJobInfo *j = &snap.jobs[i];
                if (j->id == 1 && j->title && !strcmp(j->title, "Повтор") &&
                    j->message && !strcmp(j->message, "тело") &&
                    j->every == 60 && j->fired == 1 && j->due > now)
                    saw_repeat = 1;
                if (j->id == 2 && j->title &&
                    !strcmp(j->title, "Событие") &&
                    j->event && !strcmp(j->event, "proc:nosuchprocxyz") &&
                    j->event_sig && *j->event_sig && j->due == 0)
                    saw_event = 1;
            }
            ok(saw_repeat && saw_event,
               "snapshot: preserves repeat/event fields and firing counters");
            const AgentScheduleHistInfo *h = &snap.history[0];
            ok(h->id == 1 && h->title && !strcmp(h->title, "Повтор") &&
               h->message && !strcmp(h->message, "тело") && h->at == now + 20,
               "snapshot: history entry carries title, message and timestamp");
        } else {
            ok(0, "snapshot: preserves repeat/event fields and firing counters");
            ok(0, "snapshot: history entry carries title, message and timestamp");
        }
        agent_schedule_snapshot_free(&snap);
        memset(&snap, 0, sizeof snap);
        ok(agent_schedule_snapshot(0, 0, &snap, &err) != 0 && err &&
           has(err, "invalid current time"),
           "snapshot: rejects a non-positive current time");
        free(err); err = NULL;
        ok(agent_schedule_snapshot(now + 30, 1, &snap, &err) == 0 &&
           snap.nhistory == 1,
           "snapshot: honours the history limit");
        agent_schedule_snapshot_free(&snap);
        memset(&snap, 0, sizeof snap);
        ok(agent_schedule_snapshot(now + 30, 1, NULL, &err) != 0 && err &&
           has(err, "invalid snapshot output"),
           "snapshot: rejects a NULL output");
        free(err); err = NULL;

        // planner: escape markup, include upcoming/event/queue/history panels
        setenv("KEPLER_SCHEDULE_DIR", plandir, 1);
        setenv("KEPLER_QUEUE_DIR", pqueue, 1);
        long long rnow = (long long)time(NULL);
        long long pid1 = 0, pid2 = 0;
        ok(agent_schedule_add("<b>&\"План", "Текст <script>alert(1)</script>",
                              rnow + 3600, 0, rnow, &pid1, 0, &out, &err) == 0,
           "planner: add reminder with HTML-sensitive title/message");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_add_event("Триггер", "наблюдение",
                                    "proc:nosuchprocxyz", rnow, &pid2, 0,
                                    &out, &err) == 0,
           "planner: add event trigger job");
        free(out); free(err); out = err = NULL;
        long long hid = 0;
        ok(agent_schedule_add("История", "сработало", rnow, 0, rnow, &hid,
                              0, &out, &err) == 0,
           "planner: add due reminder for history panel");
        free(out); free(err); out = err = NULL;
        memset(&st, 0, sizeof st);
        ok(agent_schedule_run(rnow, &st, 0, &out, &err) == 0 && st.fired == 1,
           "planner: fire due reminder into history");
        free(out); free(err); out = err = NULL;
        char *qargv[] = { "/bin/echo", "queue <tag> &" };
        long long qid = 0;
        ok(agent_queue_add(qargv, 2, rnow + 600, 2, 30, rnow, &qid, 0, &out,
                           &err) == 0,
           "planner: queue a pending task with HTML-sensitive label");
        free(out); free(err); out = err = NULL;
        time_t due_t = (time_t)(rnow + 3600);
        struct tm dtm;
        if (localtime_r(&due_t, &dtm))
            snprintf(month, sizeof month, "%04d-%02d",
                     dtm.tm_year + 1900, dtm.tm_mon + 1);
        else
            snprintf(month, sizeof month, "2026-12");
        char *pargs[] = { "--month", month, "--out", htmlpath, "--json" };
        ok(run_fn(planner_cmd, 5, pargs, 0, &out, &err, &rc) == 0 && rc == 0 &&
           out && has(out, "\"format\":\"kepler-planner\"") &&
           has(out, "\"month\":\"") && has(out, htmlpath) &&
           err && !*err,
           "planner: CLI writes HTML and reports path/month in JSON");
        free(out); free(err); out = err = NULL;
        char *html = read_file_all(htmlpath, NULL);
        ok(html && has(html, "<!DOCTYPE html>") &&
           has(html, "Планировщик Kepler") &&
           has(html, "&lt;b&gt;&amp;&quot;План") &&
           has(html, "&lt;script&gt;alert(1)&lt;/script&gt;") &&
           !has(html, "<script>alert(1)</script>") &&
           has(html, "queue &lt;tag&gt; &amp;") &&
           has(html, "class=\"chip") &&
           has(html, "href=\"#job-") &&
           has(html, "Триггер") && has(html, "proc:nosuchprocxyz") &&
           has(html, "class=\"status pending\"") &&
           has(html, "История") && has(html, "сработало"),
           "planner: HTML escapes markup and renders calendar, triggers, queue, history");
        free(html);
        char *pstdout[] = { "--out", "-" };
        ok(run_fn(planner_cmd, 2, pstdout, 0, &out, &err, &rc) == 0 &&
           rc == 0 && out && has(out, "<!DOCTYPE html>") &&
           has(out, "Триггер") && err && !*err,
           "planner: --out - prints the HTML document to stdout");
        free(out); free(err); out = err = NULL;
        char *pbadm[] = { "--month", "2026-13" };
        ok(run_fn(planner_cmd, 2, pbadm, 0, &out, &err, &rc) == 0 && rc == 1 &&
           has(err, "--month must be YYYY-MM"),
           "planner: rejects an invalid --month");
        free(out); free(err); out = err = NULL;
        char *pbado[] = { "--out", "-", "--open" };
        ok(run_fn(planner_cmd, 3, pbado, 0, &out, &err, &rc) == 0 && rc == 1 &&
           has(err, "--open needs a file"),
           "planner: rejects --open with stdout output");
        free(out); free(err); out = err = NULL;
        char *pbad[] = { "--nope" };
        ok(run_fn(planner_cmd, 1, pbad, 0, &out, &err, &rc) == 0 && rc == 1 &&
           has(err, "unexpected argument: --nope"),
           "planner: rejects unknown arguments");
        free(out); free(err); out = err = NULL;
        char *phelp[] = { "--help" };
        ok(run_fn(planner_cmd, 1, phelp, 0, &out, &err, &rc) == 0 && rc == 0 &&
           has(out, "usage: kepler planner") && has(out, "--out -") &&
           has(out, "--open") && has(out, "--serve") && has(out, "--port"),
           "planner: help documents options and stdout output");
        free(out); free(err); out = err = NULL;
        char *pbadport[] = { "--serve", "--port", "70000" };
        ok(run_fn(planner_cmd, 3, pbadport, 0, &out, &err, &rc) == 0 && rc == 1 &&
           has(err, "--port must be 0..65535"),
           "planner: rejects an out-of-range --port");
        free(out); free(err); out = err = NULL;
        char *portnoserve[] = { "--port", "9000" };
        ok(run_fn(planner_cmd, 2, portnoserve, 0, &out, &err, &rc) == 0 &&
           rc == 1 && has(err, "--port requires --serve"),
           "planner: --port requires --serve");
        free(out); free(err); out = err = NULL;
        char *serveout[] = { "--serve", "--out", "-" };
        ok(run_fn(planner_cmd, 3, serveout, 0, &out, &err, &rc) == 0 &&
           rc == 1 && has(err, "cannot be combined with --out or --open"),
           "planner: --serve rejects --out");
        free(out); free(err); out = err = NULL;
        char *servemonth[] = { "--serve", "--month", "2026-12" };
        ok(run_fn(planner_cmd, 3, servemonth, 0, &out, &err, &rc) == 0 &&
           rc == 1 && has(err, "cannot be combined with --month"),
           "planner: --serve rejects --month");
        free(out); free(err); out = err = NULL;
        setenv("XDG_DATA_HOME", xdgroot, 1);
        char *pdef[] = { };
        ok(run_fn(planner_cmd, 0, pdef, 0, &out, &err, &rc) == 0 && rc == 0 &&
           out && has(out, "planner: ") && has(out, xdgout),
           "planner: default output path uses XDG_DATA_HOME");
        free(out); free(err); out = err = NULL;
        char *defhtml = read_file_all(xdgout, NULL);
        ok(defhtml && has(defhtml, "<!DOCTYPE html>") &&
           has(defhtml, "Ближайшие напоминания"),
           "planner: default output creates parent directories");
        free(defhtml);

        // interactive planner server: connection handler, CSRF, forms, JSON API
        const char *csrf = "0123456789abcdef0123456789abcdef";
        int hrc = 0;
        char *resp = ps_http("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n",
                             csrf, &hrc);
        ok(resp && hrc == 0 && has(resp, "HTTP/1.1 200 OK") &&
           has(resp, "Content-Security-Policy: default-src 'none'") &&
           has(resp, "Добавить напоминание") &&
           has(resp, "name=\"csrf\" value=\"0123456789abcdef") &&
           has(resp, "name=\"kepler-revision\"") &&
           has(resp, "fetch('/api/revision'") &&
           has(resp, "action=\"/schedule/add?month=") &&
           has(resp, "action=\"/schedule/cancel?month=") &&
           has(resp, "action=\"/queue/cancel?month="),
           "planner serve: GET / renders interactive forms, CSRF and live refresh");
        free(resp);
        resp = ps_http("GET /?month=2026-13 HTTP/1.1\r\nHost: x\r\n\r\n",
                       csrf, &hrc);
        ok(resp && hrc != 0 && has(resp, "HTTP/1.1 400 Bad Request") &&
           has(resp, "Некорректный месяц"),
           "planner serve: rejects an invalid month query");
        free(resp);
        resp = ps_http("GET /api/revision HTTP/1.1\r\nHost: x\r\n\r\n",
                       csrf, &hrc);
        ok(resp && hrc == 0 && has(resp, "HTTP/1.1 200 OK") &&
           has(resp, "application/json") && has(resp, "{\"revision\":\"") &&
           has(resp, "\"}\n"),
           "planner serve: /api/revision returns a state hash");
        free(resp);
        resp = ps_http("GET /nope HTTP/1.1\r\nHost: x\r\n\r\n", csrf, &hrc);
        ok(resp && hrc != 0 && has(resp, "HTTP/1.1 404 Not Found"),
           "planner serve: unknown path returns 404");
        free(resp);
        resp = ps_http("HEAD / HTTP/1.1\r\nHost: x\r\n\r\n", csrf, &hrc);
        ok(resp && hrc != 0 && has(resp, "HTTP/1.1 405 Method Not Allowed"),
           "planner serve: rejects unsupported methods with 405");
        free(resp);
        resp = ps_http("POST /schedule/add HTTP/1.1\r\nHost: x\r\n"
                       "Content-Length: 17\r\n\r\nmode=in&message=x", csrf, &hrc);
        ok(resp && hrc != 0 && has(resp, "HTTP/1.1 403 Forbidden"),
           "planner serve: POST without CSRF token is rejected");
        free(resp);
        resp = ps_http("POST /schedule/add HTTP/1.1\r\nHost: x\r\n"
                       "Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
                       csrf, &hrc);
        ok(resp && hrc != 0 && has(resp, "HTTP/1.1 400 Bad Request"),
           "planner serve: rejects Transfer-Encoding/chunked bodies");
        free(resp);
        resp = ps_http("POST /schedule/add HTTP/1.1\r\nHost: x\r\n"
                       "Content-Length: 70000\r\n\r\n", csrf, &hrc);
        ok(resp && hrc != 0 && has(resp, "HTTP/1.1 413 Payload Too Large"),
           "planner serve: oversized Content-Length returns 413");
        free(resp);

        char body[1024];
        char req[2048];
        snprintf(body, sizeof body,
                 "csrf=%s&mode=in&message=from+web&title=Web+Job&in=1h&every=",
                 csrf);
        snprintf(req, sizeof req,
                 "POST /schedule/add?month=%s HTTP/1.1\r\nHost: x\r\n"
                 "Content-Type: application/x-www-form-urlencoded\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 month, strlen(body), body);
        resp = ps_http(req, csrf, &hrc);
        ok(resp && hrc == 0 && has(resp, "HTTP/1.1 303 See Other") &&
           has(resp, "Location: /?month=") && has(resp, "&notice="),
           "planner serve: POST /schedule/add redirects with a notice");
        free(resp);
        AgentScheduleSnapshot snap2;
        memset(&snap2, 0, sizeof snap2);
        long long wid = 0;
        ok(agent_schedule_snapshot(rnow, 100, &snap2, &err) == 0,
           "planner serve: snapshot after add");
        for (int i = 0; i < snap2.njobs; i++) {
            const AgentScheduleJobInfo *j = &snap2.jobs[i];
            if (j->title && !strcmp(j->title, "Web Job")) wid = j->id;
        }
        agent_schedule_snapshot_free(&snap2);
        memset(&snap2, 0, sizeof snap2);
        free(err); err = NULL;
        ok(wid > 0, "planner serve: form-created reminder is persisted");

        snprintf(body, sizeof body,
                 "csrf=%s&mode=in&message=x&in=notaduration", csrf);
        snprintf(req, sizeof req,
                 "POST /schedule/add?month=%s HTTP/1.1\r\nHost: x\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 month, strlen(body), body);
        resp = ps_http(req, csrf, &hrc);
        ok(resp && hrc == 0 && has(resp, "HTTP/1.1 303 See Other") &&
           has(resp, "level=error"),
           "planner serve: invalid interval redirects with an error notice");
        free(resp);

        snprintf(body, sizeof body, "csrf=%s&id=%lld", csrf, wid);
        snprintf(req, sizeof req,
                 "POST /schedule/cancel?month=%s HTTP/1.1\r\nHost: x\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 month, strlen(body), body);
        resp = ps_http(req, csrf, &hrc);
        ok(resp && hrc == 0 && has(resp, "HTTP/1.1 303 See Other"),
           "planner serve: POST /schedule/cancel redirects");
        free(resp);
        memset(&snap2, 0, sizeof snap2);
        ok(agent_schedule_snapshot(rnow, 100, &snap2, &err) == 0,
           "planner serve: snapshot after cancel");
        int still_wid = 0;
        for (int i = 0; i < snap2.njobs; i++)
            if (snap2.jobs[i].id == wid) still_wid = 1;
        agent_schedule_snapshot_free(&snap2);
        free(err); err = NULL;
        ok(!still_wid, "planner serve: cancelled reminder is removed");

        long long due_id = 0;
        ok(agent_schedule_add("Сейчас", "сработать", rnow, 0, rnow,
                              &due_id, 0, &out, &err) == 0,
           "planner serve: add due reminder for POST /schedule/run");
        free(out); free(err); out = err = NULL;
        snprintf(body, sizeof body, "csrf=%s", csrf);
        snprintf(req, sizeof req,
                 "POST /schedule/run?month=%s HTTP/1.1\r\nHost: x\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 month, strlen(body), body);
        resp = ps_http(req, csrf, &hrc);
        ok(resp && hrc == 0 && has(resp, "HTTP/1.1 303 See Other"),
           "planner serve: POST /schedule/run delivers due reminders");
        free(resp);
        memset(&snap2, 0, sizeof snap2);
        ok(agent_schedule_snapshot(rnow + 1, 100, &snap2, &err) == 0 &&
           snap2.nhistory >= 1,
           "planner serve: fired reminder lands in history");
        agent_schedule_snapshot_free(&snap2);
        free(err); err = NULL;

        snprintf(body, sizeof body, "csrf=%s&id=%lld", csrf, qid);
        snprintf(req, sizeof req,
                 "POST /queue/cancel?month=%s HTTP/1.1\r\nHost: x\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 month, strlen(body), body);
        resp = ps_http(req, csrf, &hrc);
        ok(resp && hrc == 0 && has(resp, "HTTP/1.1 303 See Other"),
           "planner serve: POST /queue/cancel removes a queued task");
        free(resp);
        AgentQueueSnapshot qsnap;
        memset(&qsnap, 0, sizeof qsnap);
        ok(agent_queue_snapshot(rnow, NULL, &qsnap, &err) == 0 &&
           qsnap.ntasks == 0,
           "planner serve: queue is empty after cancel");
        agent_queue_snapshot_free(&qsnap);
        free(err); err = NULL;
        snprintf(body, sizeof body, "csrf=%s", csrf);
        snprintf(req, sizeof req,
                 "POST /queue/clear?month=%s HTTP/1.1\r\nHost: x\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 month, strlen(body), body);
        resp = ps_http(req, csrf, &hrc);
        ok(resp && hrc == 0 && has(resp, "HTTP/1.1 303 See Other"),
           "planner serve: POST /queue/clear succeeds");
        free(resp);

        // planner_serve_run: live loopback server, startup JSON and clean stop
        int pfd[2];
        if (pipe(pfd) == 0) {
            fflush(stdout);
            fflush(stderr);
            pid_t spid = fork();
            if (spid == 0) {
                close(pfd[0]);
                dup2(pfd[1], STDOUT_FILENO);
                close(pfd[1]);
                _exit(planner_serve_run(0, 1));
            }
            close(pfd[1]);
            char jline[256];
            jline[0] = 0;
            ssize_t jn = 0;
            if (spid > 0) {
                struct pollfd pp = { pfd[0], POLLIN, 0 };
                if (poll(&pp, 1, 5000) > 0)
                    jn = read(pfd[0], jline, sizeof jline - 1);
                if (jn > 0) jline[jn] = 0;
            }
            int sport = 0;
            const char *pj = strstr(jline, "\"port\":");
            if (pj) sscanf(pj, "\"port\":%d", &sport);
            ok(spid > 0 &&
               has(jline, "\"format\":\"kepler-planner-serve\"") &&
               has(jline, "\"url\":\"http://127.0.0.1:") && sport > 0,
               "planner serve: planner_serve_run prints startup JSON with port");
            char rbuf[4096];
            size_t rlen = 0;
            int got_ok = 0;
            if (sport > 0) {
                int cs = -1, connected = 0;
                struct sockaddr_in sa;
                memset(&sa, 0, sizeof sa);
                sa.sin_family = AF_INET;
                sa.sin_port = htons((uint16_t)sport);
                sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                for (int i = 0; i < 50 && !connected; i++) {
                    cs = socket(AF_INET, SOCK_STREAM, 0);
                    if (cs < 0) break;
                    if (connect(cs, (struct sockaddr *)&sa, sizeof sa) == 0) {
                        connected = 1;
                        break;
                    }
                    close(cs);
                    cs = -1;
                    sleep_ms(20);
                }
                if (connected) {
                    const char *hreq = "GET /api/revision HTTP/1.0\r\n"
                                       "Host: localhost\r\n\r\n";
                    size_t hlen = strlen(hreq), hoff = 0;
                    while (hoff < hlen) {
                        ssize_t w = write(cs, hreq + hoff, hlen - hoff);
                        if (w <= 0) break;
                        hoff += (size_t)w;
                    }
                    // Headers and body are separate writes; read until the
                    // body arrives, the peer closes or the deadline expires.
                    for (int i = 0; i < 100 && rlen < sizeof(rbuf) - 1; i++) {
                        struct pollfd cp = { cs, POLLIN, 0 };
                        if (poll(&cp, 1, 100) <= 0) continue;
                        ssize_t rn = read(cs, rbuf + rlen,
                                          sizeof(rbuf) - 1 - rlen);
                        if (rn <= 0) break;
                        rlen += (size_t)rn;
                        rbuf[rlen] = 0;
                        if (strstr(rbuf, "\"revision\":")) break;
                    }
                    rbuf[rlen] = 0;
                    got_ok = strstr(rbuf, "HTTP/1.1 200 OK") &&
                             strstr(rbuf, "\"revision\":");
                }
                if (cs >= 0) close(cs);
            }
            ok(got_ok,
               "planner serve: live loopback server answers /api/revision");
            if (spid > 0) kill(spid, SIGTERM);
            int wstatus = 0;
            if (spid > 0) waitpid(spid, &wstatus, 0);
            ok(spid > 0 && WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0,
               "planner serve: SIGTERM stops planner_serve_run cleanly");
            close(pfd[0]);
        } else {
            ok(0, "planner serve: planner_serve_run prints startup JSON with port");
            ok(0, "planner serve: live loopback server answers /api/revision");
            ok(0, "planner serve: SIGTERM stops planner_serve_run cleanly");
        }
    }


    {   // speech hook on fired reminders: statuses, errors, non-fatal delivery
        char spdir[PATH_MAX];
        snprintf(spdir, sizeof spdir, "%s/speak-run1", dir);
        setenv("KEPLER_SCHEDULE_DIR", spdir, 1);
        setenv("PATH", db, 1);
        setenv("NOTIFY_LOG", logfile, 1);
        if (logfile[0]) unlink(logfile);
        unsetenv("KEPLER_SCHEDULE_SPEAK");

        long long said = 0;
        ok(agent_schedule_add("Tea voice", "drink tea", now + 10, 0, now,
                              &said, 0, &out, &err) == 0 && said == 1,
           "speak: schedule reminder for voice hook");
        free(out); free(err); out = err = NULL;

        FakeAnnounce fa;
        memset(&fa, 0, sizeof fa);
        AgentScheduleRunStats st;
        ok(agent_schedule_run_ex(now + 10, &st, 0, fake_announce, &fa,
                                 &out, &err) == 0 && out,
           "speak: run_ex with a successful announce hook");
        ok(st.fired == 1 && st.notified == 1 && st.notify_failed == 0 &&
           st.spoken == 1 && st.speak_failed == 0 &&
           fa.calls == 1 && !strcmp(fa.title, "Tea voice") &&
           !strcmp(fa.message, "drink tea"),
           "speak: hook sees title/message and success is counted");
        ok(has(out, "reminder #1 \"Tea voice\": drink tea (notified; spoken)"),
           "speak: human output marks the spoken reminder");
        free(out); free(err); out = err = NULL;
        char *nlog = read_file_all(logfile, NULL);
        ok(nlog && has(nlog, "Tea voice") && has(nlog, "drink tea"),
           "speak: notify-send still receives the reminder");
        free(nlog);
        ok(agent_schedule_log(0, 0, &out, &err) == 0 && out &&
           has(out, "#1 Tea voice (notified)"),
           "speak: history keeps the delivery record");
        free(out); free(err); out = err = NULL;

        snprintf(spdir, sizeof spdir, "%s/speak-run2", dir);
        setenv("KEPLER_SCHEDULE_DIR", spdir, 1);
        ok(agent_schedule_add("Call", "ring mom", now + 10, 0, now, &said, 0,
                              &out, &err) == 0 && said == 1,
           "speak: schedule reminder with unavailable voice");
        free(out); free(err); out = err = NULL;
        memset(&fa, 0, sizeof fa);
        fa.rc = 1;
        fa.err = "no voice backend";
        ok(agent_schedule_run_ex(now + 10, &st, 0, fake_announce, &fa,
                                 &out, &err) == 0 && out,
           "speak: unavailable voice is non-fatal");
        ok(st.fired == 1 && st.notified == 1 && st.spoken == 0 &&
           st.speak_failed == 1 && fa.calls == 1,
           "speak: unavailable voice increments speak_failed only");
        ok(has(out, "(notified; speak unavailable: no voice backend)"),
           "speak: human output reports the unavailable reason");
        free(out); free(err); out = err = NULL;

        snprintf(spdir, sizeof spdir, "%s/speak-run3", dir);
        setenv("KEPLER_SCHEDULE_DIR", spdir, 1);
        ok(agent_schedule_add("Alarm", "wake up", now + 10, 0, now, &said, 0,
                              &out, &err) == 0 && said == 1,
           "speak: schedule reminder with failing voice");
        free(out); free(err); out = err = NULL;
        memset(&fa, 0, sizeof fa);
        fa.rc = 2;
        fa.err = NULL;
        ok(agent_schedule_run_ex(now + 10, &st, 1, fake_announce, &fa,
                                 &out, &err) == 0 && out,
           "speak: JSON run with a failing announce hook");
        ok(st.fired == 1 && st.notified == 1 && st.spoken == 0 &&
           st.speak_failed == 1 && fa.calls == 1,
           "speak: failed announce counts as speak_failed");
        ok(has(out, "\"fired\":1,\"notified\":1,\"notify_failed\":0,"
                   "\"missed\":0,\"next_due\":0,"
                   "\"spoken\":0,\"speak_failed\":1"),
           "speak: JSON summary includes spoken and speak_failed");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_add("Next", "silent", now + 20, 0, now, &said, 0,
                              &out, &err) == 0 && said == 1,
           "speak: schedule second reminder with successful voice");
        free(out); free(err); out = err = NULL;
        memset(&fa, 0, sizeof fa);
        fa.rc = 0;
        ok(agent_schedule_run_ex(now + 20, &st, 1, fake_announce, &fa,
                                 &out, &err) == 0 && out,
           "speak: JSON run with a successful announce hook");
        ok(has(out, "\"spoken\":1,\"speak_failed\":0"),
           "speak: JSON reports a successful spoken reminder");
        free(out); free(err); out = err = NULL;
        memset(&fa, 0, sizeof fa);
        fa.rc = 2;
        ok(agent_schedule_add("Fail", "no error text", now + 30, 0, now,
                              &said, 0, &out, &err) == 0 && said == 1,
           "speak: schedule reminder for generic announcement failure");
        free(out); free(err); out = err = NULL;
        ok(agent_schedule_run_ex(now + 30, &st, 0, fake_announce, &fa,
                                 &out, &err) == 0 && out &&
           has(out, "(notified; speak failed: announcement failed)"),
           "speak: empty callback error falls back to a generic reason");
        free(out); free(err); out = err = NULL;
    }

    {   // speech module without TTS: graceful errors, cancellation, real path if installed
        char *old_tts = getenv("KEPLER_TTS_ONNX")
                            ? strdup(getenv("KEPLER_TTS_ONNX")) : NULL;
        char *old_out = getenv("AUDIO_OUT_CMD")
                            ? strdup(getenv("AUDIO_OUT_CMD")) : NULL;
        char *old_lang = getenv("KEPLER_LANG")
                             ? strdup(getenv("KEPLER_LANG")) : NULL;
        char *old_gpu = getenv("KEPLER_TTS_GPU")
                             ? strdup(getenv("KEPLER_TTS_GPU")) : NULL;
        setenv("KEPLER_LANG", "ru", 1);
        setenv("KEPLER_TTS_ONNX", "/nonexistent/kepler-no-tts-model.onnx", 1);
        char serr[256] = "";
        ok(schedule_speak_announce("", "", serr, sizeof serr, NULL, NULL) == 2 &&
           has(serr, "empty reminder"),
           "speak-tts: empty reminder is rejected before model lookup");
        ok(schedule_speak_announce("Title", "text", serr, sizeof serr,
                                   cancel_true, NULL) == 3 &&
           has(serr, "stopped"),
           "speak-tts: early cancellation returns stopped");
        serr[0] = 0;
        ok(schedule_speak_announce("Tea", "drink tea", serr, sizeof serr,
                                   NULL, NULL) == 1 &&
           serr[0] != 0,
           "speak-tts: missing TTS model reports unavailable");
        ok(schedule_speak_callback("Tea", "drink tea", serr, sizeof serr,
                                   NULL) == 1,
           "speak-tts: schedule callback maps missing voice to unavailable");

        SchedSpeakQueue *dq = schedule_speak_queue_new(2);
        ok(dq != NULL && schedule_speak_queue_push(dq, "Tea", "drink tea") == 0,
           "speak-tts: background queue accepts a reminder with no model");
        int drained = 0;
        for (int i = 0; i < 200; i++) {
            if (schedule_speak_queue_pending(dq) == 0) { drained = 1; break; }
            sleep_ms(5);
        }
        ok(drained, "speak-tts: background worker drops a failed reminder");
        schedule_speak_queue_free(dq);

        unsetenv("KEPLER_TTS_ONNX");
        const char *dm = tts_default_model();
        // The CPU fallback executes VITS convolutions very slowly; only run
        // the real-speech smoke when a CUDA device can drive the graph.
        if (dm && access(dm, R_OK) == 0 && gpu_device_count() > 0) {
            setenv("KEPLER_TTS_GPU", "1", 1);
            char pcm[PATH_MAX], cmd[PATH_MAX + 64];
            snprintf(pcm, sizeof pcm, "%s/speak.pcm", dir);
            unlink(pcm);
            snprintf(cmd, sizeof cmd, "/bin/cat > '%s'", pcm);
            setenv("AUDIO_OUT_CMD", cmd, 1);
            serr[0] = 0;
            int rc = schedule_speak_announce("Чай", "пора пить чай", serr,
                                             sizeof serr, NULL, NULL);
            ok(rc == 0, "speak-tts: installed model speaks a reminder");
            struct stat pst;
            ok(stat(pcm, &pst) == 0 && pst.st_size > 320,
               "speak-tts: playback backend receives PCM samples");
            setenv("AUDIO_OUT_CMD", "/bin/false", 1);
            serr[0] = 0;
            int arc = schedule_speak_announce("Чай", "пора пить чай", serr,
                                              sizeof serr, NULL, NULL);
            ok(arc == 1 && has(serr, "audio output backend"),
               "speak-tts: missing audio backend reports unavailable");
        } else {
            printf("%-68s SKIP\n", "speak-tts: installed model smoke");
        }
        if (old_gpu) { setenv("KEPLER_TTS_GPU", old_gpu, 1); free(old_gpu); }
        else unsetenv("KEPLER_TTS_GPU");
        if (old_tts) { setenv("KEPLER_TTS_ONNX", old_tts, 1); free(old_tts); }
        else unsetenv("KEPLER_TTS_ONNX");
        if (old_out) { setenv("AUDIO_OUT_CMD", old_out, 1); free(old_out); }
        else unsetenv("AUDIO_OUT_CMD");
        if (old_lang) { setenv("KEPLER_LANG", old_lang, 1); free(old_lang); }
        else unsetenv("KEPLER_LANG");
    }

    {   // background speech queue: ordering, bounded capacity, cancellation
        FakeQueueSpeak fq;
        memset(&fq, 0, sizeof fq);
        pthread_mutex_init(&fq.mu, NULL);
        g_fake_queue_ctx = &fq;
        SchedSpeakQueue *q = schedule_speak_queue_new_ex(4, fake_queue_speak);
        ok(q != NULL, "speak-queue: create with test callback");
        if (q) {
            ok(schedule_speak_queue_push(q, "One", "first") == 0 &&
               schedule_speak_queue_push(q, "Two", "second") == 0 &&
               schedule_speak_queue_push(q, "Three", "third") == 0,
               "speak-queue: push three reminders");
            int done = 0;
            for (int i = 0; i < 400; i++) {
                pthread_mutex_lock(&fq.mu);
                int calls = fq.calls;
                pthread_mutex_unlock(&fq.mu);
                if (calls == 3 && schedule_speak_queue_pending(q) == 0) {
                    done = 1;
                    break;
                }
                sleep_ms(5);
            }
            ok(done && fq.calls == 3 && !strcmp(fq.titles[0], "One") &&
               !strcmp(fq.titles[1], "Two") && !strcmp(fq.titles[2], "Three"),
               "speak-queue: worker plays reminders in FIFO order");
            schedule_speak_queue_free(q);
        }

        FakeQueueSpeak block;
        memset(&block, 0, sizeof block);
        pthread_mutex_init(&block.mu, NULL);
        block.block = 1;
        g_fake_queue_ctx = &block;
        SchedSpeakQueue *bq = schedule_speak_queue_new_ex(1, fake_queue_speak);
        ok(bq != NULL, "speak-queue: create blocking queue");
        if (bq) {
            ok(schedule_speak_queue_push(bq, "Long", "announcement") == 0,
               "speak-queue: first reminder starts immediately");
            int started = 0;
            for (int i = 0; i < 400; i++) {
                pthread_mutex_lock(&block.mu);
                started = block.started;
                pthread_mutex_unlock(&block.mu);
                if (started) break;
                sleep_ms(5);
            }
            ok(started && schedule_speak_queue_pending(bq) == 1,
               "speak-queue: in-flight reminder occupies one slot");
            ok(schedule_speak_queue_push(bq, "Extra", "dropped") == -1,
               "speak-queue: full queue rejects new reminders");
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            schedule_speak_queue_free(bq);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double sec = (double)(t1.tv_sec - t0.tv_sec) +
                         (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;
            ok(block.cancelled && sec < 2.0,
               "speak-queue: free cancels an in-flight announcement promptly");
        }
    }

    {   // CLI --speak / KEPLER_SCHEDULE_SPEAK degrade cleanly without TTS
        char spdir[PATH_MAX];
        char *old_tts = getenv("KEPLER_TTS_ONNX")
                            ? strdup(getenv("KEPLER_TTS_ONNX")) : NULL;
        char *old_env = getenv("KEPLER_SCHEDULE_SPEAK")
                            ? strdup(getenv("KEPLER_SCHEDULE_SPEAK")) : NULL;
        setenv("KEPLER_TTS_ONNX", "/nonexistent/kepler-no-tts-model.onnx", 1);
        unsetenv("KEPLER_SCHEDULE_SPEAK");
        setenv("PATH", db, 1);
        setenv("NOTIFY_LOG", logfile, 1);

        snprintf(spdir, sizeof spdir, "%s/speak-cli1", dir);
        setenv("KEPLER_SCHEDULE_DIR", spdir, 1);
        long long sid = 0;
        long long realnow = (long long)time(NULL);
        ok(agent_schedule_add("Voice", "hello", realnow, 0, realnow, &sid, 0,
                              &out, &err) == 0 && sid == 1,
           "speak-cli: schedule immediate reminder for --speak");
        free(out); free(err); out = err = NULL;
        char *runs[] = { "run", "--speak" };
        ok(RUN(runs, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "reminder #1 \"Voice\": hello (notified; speak unavailable: "),
           "speak-cli: run --speak delivers reminder when voice is unavailable");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_add("Voice2", "hello again", realnow, 0, realnow,
                              &sid, 0, &out, &err) == 0 && sid > 0,
           "speak-cli: schedule reminder for env flag");
        free(out); free(err); out = err = NULL;
        setenv("KEPLER_SCHEDULE_SPEAK", "1", 1);
        char *runj[] = { "run", "--json" };
        ok(RUN(runj, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"fired\":1,\"notified\":1,\"notify_failed\":0,") &&
           has(out, "\"spoken\":0,\"speak_failed\":1"),
           "speak-cli: KEPLER_SCHEDULE_SPEAK=1 enables speech for run --json");
        free(out); free(err); out = err = NULL;

        ok(agent_schedule_add("Voice3", "silent", realnow, 0, realnow, &sid,
                              0, &out, &err) == 0 && sid > 0,
           "speak-cli: schedule reminder with env flag off");
        free(out); free(err); out = err = NULL;
        setenv("KEPLER_SCHEDULE_SPEAK", "0", 1);
        ok(RUN(runj, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"spoken\":0,\"speak_failed\":0") &&
           !has(out, "speak unavailable"),
           "speak-cli: KEPLER_SCHEDULE_SPEAK=0 leaves speech disabled");
        free(out); free(err); out = err = NULL;

        char *badrun[] = { "run", "--speak", "--bogus" };
        ok(RUN(badrun, 0, rc, out, err) == 0 && rc == 1 &&
           has(err, "run: unexpected argument: --bogus"),
           "speak-cli: run rejects unknown arguments next to --speak");
        free(out); free(err); out = err = NULL;

        char *dhelp[] = { "daemon", "--help" };
        ok(RUN(dhelp, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "--speak"),
           "speak-cli: daemon --help documents --speak");
        free(out); free(err); out = err = NULL;

        if (old_tts) { setenv("KEPLER_TTS_ONNX", old_tts, 1); free(old_tts); }
        else unsetenv("KEPLER_TTS_ONNX");
        if (old_env) { setenv("KEPLER_SCHEDULE_SPEAK", old_env, 1);
                       free(old_env); }
        else unsetenv("KEPLER_SCHEDULE_SPEAK");
    }

    {   // daemon --speak: reminder loop stays alive with unavailable TTS
        char *old_tts = getenv("KEPLER_TTS_ONNX")
                            ? strdup(getenv("KEPLER_TTS_ONNX")) : NULL;
        char *old_env = getenv("KEPLER_SCHEDULE_SPEAK")
                            ? strdup(getenv("KEPLER_SCHEDULE_SPEAK")) : NULL;
        setenv("KEPLER_TTS_ONNX", "/nonexistent/kepler-no-tts-model.onnx", 1);
        unsetenv("KEPLER_SCHEDULE_SPEAK");
        char ddir[PATH_MAX];
        snprintf(ddir, sizeof ddir, "%s/speak-daemon", dir);
        setenv("KEPLER_SCHEDULE_DIR", ddir, 1);
        setenv("PATH", db, 1);
        setenv("NOTIFY_LOG", logfile, 1);
        long long dnow = (long long)time(NULL);
        long long did = 0;
        ok(agent_schedule_add("DaemonVoice", "проверка", dnow, 0, dnow, &did,
                              0, &out, &err) == 0 && did == 1,
           "speak-daemon: schedule immediate reminder");
        free(out); free(err); out = err = NULL;
        char dout[64] = "/tmp/ksched-sdaemon-XXXXXX";
        int dofd = mkstemp(dout);
        ok(dofd >= 0, "speak-daemon: create capture file");
        if (dofd >= 0) {
            fflush(stdout);
            fflush(stderr);
            pid_t pid = fork();
            if (pid == 0) {
                dup2(dofd, STDOUT_FILENO);
                dup2(dofd, STDERR_FILENO);
                close(dofd);
                char *args[] = { "--interval", "1", "--speak", "--json" };
                _exit(schedule_daemon_cmd(4, args, 0));
            }
            close(dofd);
            char hist[PATH_MAX];
            snprintf(hist, sizeof hist, "%s/history.jsonl", ddir);
            int fired = 0;
            for (int i = 0; i < 500 && pid > 0; i++) {
                char *h = read_file_all(hist, NULL);
                if (h && has(h, "\"title\":\"DaemonVoice\"")) fired = 1;
                free(h);
                if (fired) break;
                sleep_ms(20);
            }
            ok(pid > 0 && fired, "speak-daemon: loop fires reminder with --speak");
            if (pid > 0) {
                kill(pid, SIGTERM);
                int status = 0, waited = 0;
                for (int i = 0; i < 250; i++) {
                    if (waitpid(pid, &status, WNOHANG) == pid) {
                        waited = 1;
                        break;
                    }
                    sleep_ms(20);
                }
                if (!waited) {
                    kill(pid, SIGKILL);
                    waitpid(pid, &status, 0);
                }
                ok(waited && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                   "speak-daemon: SIGTERM stops a speaking daemon cleanly");
            }
            char *cout = NULL;
            int cfd = open(dout, O_RDONLY);
            if (cfd >= 0) {
                read_fd_all(cfd, &cout);
                close(cfd);
            }
            ok(cout && has(cout, "\"format\":\"kepler-schedule-run\"") &&
               has(cout, "\"fired\":1,\"notified\":1") &&
               has(cout, "\"spoken\":1,\"speak_failed\":0"),
               "speak-daemon: fired summary counts the queued announcement");
            free(cout);
            unlink(dout);
        }
        if (old_tts) { setenv("KEPLER_TTS_ONNX", old_tts, 1); free(old_tts); }
        else unsetenv("KEPLER_TTS_ONNX");
        if (old_env) { setenv("KEPLER_SCHEDULE_SPEAK", old_env, 1);
                       free(old_env); }
        else unsetenv("KEPLER_SCHEDULE_SPEAK");
    }

    if (old_path) { setenv("PATH", old_path, 1); free(old_path); }
    else unsetenv("PATH");
    if (old_dir) { setenv("KEPLER_SCHEDULE_DIR", old_dir, 1); free(old_dir); }
    else unsetenv("KEPLER_SCHEDULE_DIR");
    if (old_home) { setenv("HOME", old_home, 1); free(old_home); }
    else unsetenv("HOME");
    if (old_xdg) { setenv("XDG_DATA_HOME", old_xdg, 1); free(old_xdg); }
    else unsetenv("XDG_DATA_HOME");
    if (old_qdir) { setenv("KEPLER_QUEUE_DIR", old_qdir, 1); free(old_qdir); }
    else unsetenv("KEPLER_QUEUE_DIR");
    unsetenv("NOTIFY_LOG");
    remove_tree(dir);
    printf("\nschedule cli: %s (%d failures)\n",
           fails ? "FAILED" : "all checks passed", fails);
    return fails ? 1 : 0;
}
