// test_queue_cli.c — persistent task queue: store, retries, timeout, recovery, CLI.
#define _POSIX_C_SOURCE 200809L
#include "../tools/queue_cli.h"
#include "../tools/schedule_cli.h"
#include "../src/agent_tools_internal.h"
#include "kl_util.h"
#include "session_log.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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
    char to[] = "/tmp/kqueue-out-XXXXXX";
    char te[] = "/tmp/kqueue-err-XXXXXX";
    char ti[] = "/tmp/kqueue-in-XXXXXX";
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
    return run_fn(queue_cmd, argc, argv, json, out, errout, rc_out);
}

#define RUN(args, json, rc, out, err) \
    run_cmd((int)(sizeof(args) / sizeof((args)[0])), (args), (json), \
            &(out), &(err), &(rc))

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

static int queue_add1(char *const *argv, int argc, long long due,
                      int attempts, long long timeout, long long now,
                      long long *id, int json, char **out, char **err) {
    return agent_queue_add(argv, argc, due, attempts, timeout, now, id, json,
                           out, err);
}

// Replace the first occurrence of `from` with `to` in a NUL-terminated line.
// Both strings must have the same length.
static int replace_same_len(char *s, const char *from, const char *to) {
    if (strlen(from) != strlen(to)) return -1;
    char *p = strstr(s, from);
    if (!p) return -1;
    memcpy(p, to, strlen(to));
    return 0;
}

static int rewrite_lines_by_id(const char *path, long long id,
                               const char *from, const char *to) {
    size_t len = 0;
    char *data = read_file_all(path, &len);
    if (!data) return -1;
    KlBuf out = {0};
    int found = 0;
    size_t pos = 0;
    char needle[64];
    snprintf(needle, sizeof needle, "\"id\":%lld,", id);
    while (pos < len) {
        size_t start = pos;
        while (pos < len && data[pos] != '\n') pos++;
        size_t l = pos - start;
        if (pos < len) pos++;
        char *line = malloc(l + 1);
        if (!line) {
            kl_buf_free(&out);
            free(data);
            return -1;
        }
        memcpy(line, data + start, l);
        line[l] = 0;
        if (strstr(line, needle)) {
            if (replace_same_len(line, from, to) != 0) {
                free(line);
                kl_buf_free(&out);
                free(data);
                return -1;
            }
            found++;
        }
        if (kl_buf_s(&out, line) != 0 || kl_buf_c(&out, '\n') != 0) {
            free(line);
            kl_buf_free(&out);
            free(data);
            return -1;
        }
        free(line);
    }
    free(data);
    int rc = (found == 1 && put_text(path, out.p ? out.p : "") == 0) ? 0 : -1;
    kl_buf_free(&out);
    return rc;
}

int main(void) {
    char tmpl[] = "/tmp/kepler-queue-cli-XXXXXX";
    char *root = mkdtemp(tmpl);
    if (!root) { perror("mkdtemp"); return 1; }
    char coredir[PATH_MAX], rundir[PATH_MAX], retrydir[PATH_MAX];
    char timedir[PATH_MAX], recdir[PATH_MAX], limitdir[PATH_MAX];
    char clidir[PATH_MAX], daemonq[PATH_MAX], daemons[PATH_MAX];
    char daemonq2[PATH_MAX], daemons2[PATH_MAX];
    char daemonq3[PATH_MAX], daemons3[PATH_MAX];
    snprintf(coredir, sizeof coredir, "%s/core/store/q", root);
    snprintf(rundir, sizeof rundir, "%s/run", root);
    snprintf(retrydir, sizeof retrydir, "%s/retry", root);
    snprintf(timedir, sizeof timedir, "%s/time", root);
    snprintf(recdir, sizeof recdir, "%s/recover", root);
    snprintf(limitdir, sizeof limitdir, "%s/limits", root);
    snprintf(clidir, sizeof clidir, "%s/cli", root);
    snprintf(daemonq, sizeof daemonq, "%s/daemon/queue", root);
    snprintf(daemons, sizeof daemons, "%s/daemon/schedule", root);
    snprintf(daemonq2, sizeof daemonq2, "%s/daemon2/queue", root);
    snprintf(daemons2, sizeof daemons2, "%s/daemon2/schedule", root);
    snprintf(daemonq3, sizeof daemonq3, "%s/daemon3/queue", root);
    snprintf(daemons3, sizeof daemons3, "%s/daemon3/schedule", root);
    char *out = NULL, *err = NULL;
    int rc = 0;
    long long id = 0;

    {   // core API: add/list/show/cancel/clear, validation, file modes
        setenv("KEPLER_QUEUE_DIR", coredir, 1);
        long long now = 1800000000LL;
        char *echoargv[] = { "/bin/echo", "hello", "world" };
        ok(queue_add1(echoargv, 3, now + 60, 3, 30, now, &id, 0, &out,
                      &err) == 0 && id == 1 && out &&
           has(out, "queued task #1 for") && has(out, "echo hello world"),
           "core: add returns queued task id and human summary");
        free(out); free(err); out = err = NULL;
        char *truargv[] = { "/bin/true" };
        ok(queue_add1(truargv, 1, now, 2, 10, now, &id, 1, &out, &err) == 0 &&
           id == 2 && out &&
           has(out, "\"format\":\"kepler-queue\",\"version\":1,"
                    "\"action\":\"add\"") &&
           has(out, "\"argv\":[\"/bin/true\"]") &&
           has(out, "\"status\":\"pending\""),
           "core: add JSON output includes task and format");
        free(out); free(err); out = err = NULL;

        char qpath[PATH_MAX];
        snprintf(qpath, sizeof qpath, "%s/queue.jsonl", coredir);
        struct stat st;
        ok(stat(coredir, &st) == 0 && S_ISDIR(st.st_mode) &&
           (st.st_mode & 0777) == 0700 && stat(qpath, &st) == 0 &&
           (st.st_mode & 0777) == 0600,
           "core: queue directory 0700 and store file 0600");
        ok(agent_queue_path(&out, &err) == 0 && out &&
           strstr(out, "/queue.jsonl") && !strchr(out, '\n'),
           "core: path reports queue.jsonl without trailing newline");
        free(out); free(err); out = err = NULL;

        ok(agent_queue_list(0, NULL, now, 0, &out, &err) == 0 && out &&
           has(out, "#2 pending 0/2") && has(out, "#1 pending 0/3") &&
           strstr(out, "#2 pending") < strstr(out, "#1 pending"),
           "core: list orders due-now task before later task");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_list(1, "pending", now, 1, &out, &err) == 0 && out &&
           has(out, "\"format\":\"kepler-queue\",\"version\":1") &&
           has(out, "\"now\":1800000000,\"total\":2,\"tasks\":[") &&
           has(out, "\"id\":2") && !has(out, "\"id\":1"),
           "core: JSON list honors limit and status filter");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(1, 0, &out, &err) == 0 && out &&
           has(out, "task #1 pending") && has(out, "command: /bin/echo hello world") &&
           has(out, "attempts: 0/3") && has(out, "timeout: 30s") &&
           has(out, "output: (empty)"),
           "core: show prints pending task details");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
           has(out, "\"task\":{\"id\":1,\"argv\":[\"/bin/echo\",\"hello\","
                    "\"world\"],\"due\":1800000060") &&
           has(out, "\"timeout\":30,\"status\":\"pending\""),
           "core: JSON show includes full task object");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(99, 0, &out, &err) != 0 && err &&
           has(err, "no queued task #99"),
           "core: show missing task reports error");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_list(0, "bogus", now, 0, &out, &err) != 0 && err &&
           has(err, "unknown task status filter"),
           "core: list rejects invalid status filter");
        free(out); free(err); out = err = NULL;

        // validation failures
        char *empty0[] = { NULL };
        ok(queue_add1(empty0, 0, now, 1, 1, now, &id, 0, &out, &err) != 0 &&
           err && has(err, "1..64 argv entries"),
           "core: add rejects empty argv");
        free(out); free(err); out = err = NULL;
        char *emptyprog[] = { "", "arg" };
        ok(queue_add1(emptyprog, 2, now, 1, 1, now, &id, 0, &out, &err) != 0 &&
           err && has(err, "1..64 argv entries"),
           "core: add rejects empty program name");
        free(out); free(err); out = err = NULL;
        char *ctrl[] = { "/bin/echo", "bad\narg" };
        ok(queue_add1(ctrl, 2, now, 1, 1, now, &id, 0, &out, &err) != 0 &&
           err && has(err, "no control characters"),
           "core: add rejects control characters in argv");
        free(out); free(err); out = err = NULL;
        char *many[AGENT_QUEUE_MAX_ARGS + 2];
        for (int i = 0; i < AGENT_QUEUE_MAX_ARGS + 1; i++) many[i] = "x";
        many[AGENT_QUEUE_MAX_ARGS + 1] = NULL;
        ok(queue_add1(many, AGENT_QUEUE_MAX_ARGS + 1, now, 1, 1, now, &id,
                      0, &out, &err) != 0 && err &&
           has(err, "1..64 argv entries"),
           "core: add rejects too many argv entries");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(truargv, 1, now, 0, 1, now, &id, 0, &out, &err) != 0 &&
           err && has(err, "max attempts must be between 1 and"),
           "core: add rejects zero max attempts");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(truargv, 1, now, AGENT_QUEUE_MAX_ATTEMPTS + 1, 1, now,
                      &id, 0, &out, &err) != 0 && err &&
           has(err, "max attempts must be between 1 and"),
           "core: add rejects too many max attempts");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(truargv, 1, now, 1, 0, now, &id, 0, &out, &err) != 0 &&
           err && has(err, "task timeout must be between"),
           "core: add rejects zero timeout");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(truargv, 1, now, 1, AGENT_QUEUE_MAX_TIMEOUT + 1, now,
                      &id, 0, &out, &err) != 0 && err &&
           has(err, "task timeout must be between"),
           "core: add rejects oversized timeout");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(truargv, 1, 0, 1, 1, now, &id, 0, &out, &err) != 0 &&
           err && has(err, "task time must be a positive"),
           "core: add rejects non-positive due time");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(truargv, 1, now + AGENT_QUEUE_MAX_DUE + 1, 1, 1, now,
                      &id, 0, &out, &err) != 0 && err &&
           has(err, "task time is too far in the future"),
           "core: add rejects due time beyond ten years");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(truargv, 1, now + AGENT_QUEUE_MAX_DUE, 1, 1, now, &id,
                      0, &out, &err) == 0 && id == 3,
           "core: add accepts due time exactly ten years out");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_cancel(3, 0, &out, &err) == 0 && out &&
           has(out, "cancelled task #3"),
           "core: cancel removes a pending task");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_cancel(3, 0, &out, &err) != 0 && err &&
           has(err, "no queued task #3"),
           "core: cancel missing task reports error");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_cancel(0, 0, &out, &err) != 0 && err &&
           has(err, "task id must be a positive integer"),
           "core: cancel rejects zero id");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_cancel(2, 1, &out, &err) == 0 && out &&
           has(out, "\"action\":\"cancel\",\"id\":2,\"command\":\"/bin/true\""),
           "core: JSON cancel reports id and command");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_cancel(1, 0, &out, &err) == 0,
           "core: cancel remaining task");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_list(0, NULL, now, 0, &out, &err) == 0 && out &&
           has(out, "(no queued tasks)"),
           "core: list reports empty queue");
        free(out); free(err); out = err = NULL;
    }

    {   // execution, output tail, status, clear
        setenv("KEPLER_QUEUE_DIR", rundir, 1);
        char okpath[PATH_MAX], failpath[PATH_MAX], tailpath[PATH_MAX];
        char payload[PATH_MAX];
        snprintf(okpath, sizeof okpath, "%s/ok.sh", root);
        snprintf(failpath, sizeof failpath, "%s/fail.sh", root);
        snprintf(tailpath, sizeof tailpath, "%s/tail.sh", root);
        snprintf(payload, sizeof payload, "%s/payload.txt", root);
        ok(make_script(okpath, "#!/bin/sh\n"
                               "printf 'line1\\nline2\\n'\n"
                               "printf 'errline\\n' >&2\n") == 0 &&
           make_script(failpath, "#!/bin/sh\necho oops; exit 7\n") == 0 &&
           make_script(tailpath, "#!/bin/sh\ncat \"$1\"\nprintf TAIL-END\n") == 0,
           "run: create test scripts");
        char *big = malloc(70001);
        if (big) {
            memset(big, 'x', 70000);
            big[70000] = 0;
            put_text(payload, big);
            free(big);
        }
        long long now = 1800000000LL;
        char *okargv[] = { okpath };
        char *failargv[] = { failpath };
        char *tailargv[] = { tailpath, payload };
        ok(queue_add1(okargv, 1, now, 3, 10, now, &id, 0, &out, &err) == 0 &&
           id == 1, "run: add ok task");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(failargv, 1, now, 1, 10, now, &id, 0, &out, &err) == 0 &&
           id == 2, "run: add failing task");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(tailargv, 2, now, 1, 10, now, &id, 0, &out, &err) == 0 &&
           id == 3, "run: add output-tail task");
        free(out); free(err); out = err = NULL;

        AgentQueueRunStats st;
        ok(agent_queue_run(now, 0, 1, &st, &out, &err) == 0 && out &&
           has(out, "\"format\":\"kepler-queue-run\",\"version\":1,"
                    "\"ran\":3,\"succeeded\":2,\"retried\":0,\"failed\":1,"
                    "\"cancelled\":0,\"recovered\":0,\"next_due\":0") &&
           st.ran == 3 && st.succeeded == 2 && st.failed == 1 &&
           st.next_due == 0,
           "run: executes due tasks and reports JSON stats");
        free(out); free(err); out = err = NULL;

        ok(agent_queue_show(1, 0, &out, &err) == 0 && out &&
           has(out, "task #1 done") && has(out, "attempts: 1/3") &&
           has(out, "exit code: 0") && has(out, "line1\nline2\nerrline"),
           "run: captures merged stdout+stderr of successful task");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(2, 0, &out, &err) == 0 && out &&
           has(out, "task #2 failed") && has(out, "exit code: 7") &&
           has(out, "error: exited with status 7") && has(out, "oops"),
           "run: failed task records exit code, error and output");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(2, 1, &out, &err) == 0 && out &&
           has(out, "\"status\":\"failed\"") && has(out, "\"exit_code\":7") &&
           has(out, "\"output\":\"oops\\n\""),
           "run: JSON show round-trips failed task fields");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(3, 0, &out, &err) == 0 && out &&
           has(out, "[...truncated...]\n") && has(out, "TAIL-END\n"),
           "run: oversized output is replaced by a bounded tail");
        if (out) {
            const char *op = strstr(out, "output:\n");
            size_t olen = op ? strlen(op + 8) : 0;
            ok(op && !strncmp(op + 8, "[...truncated...]\n", 18) &&
               olen <= AGENT_QUEUE_MAX_OUTPUT + 2 &&
               !strncmp(op + 8 + olen - 9, "TAIL-END\n", 9),
               "run: tail starts with marker, ends with tail, respects limit");
        } else {
            ok(0, "run: tail output present");
        }
        free(out); free(err); out = err = NULL;
        ok(agent_queue_list(0, "done", now, 0, &out, &err) == 0 && out &&
           has(out, "#1 done") && has(out, "#3 done") && !has(out, "#2"),
           "run: status filter done returns only successful tasks");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_list(0, "failed", now, 0, &out, &err) == 0 && out &&
           has(out, "#2 failed") && has(out, "exit 7") && !has(out, "#1"),
           "run: status filter failed returns failing task");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_clear(1, &out, &err) == 0 && out &&
           has(out, "\"action\":\"clear\",\"removed\":3,\"remaining\":0"),
           "run: clear drops finished tasks with JSON summary");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_clear(0, &out, &err) == 0 && out &&
           has(out, "cleared 0 finished task(s) (0 remaining)"),
           "run: clear on empty queue is a no-op");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_list(0, NULL, now, 0, &out, &err) == 0 && out &&
           has(out, "(no queued tasks)"),
           "run: queue empty after clear");
        free(out); free(err); out = err = NULL;
    }

    {   // retries, exponential backoff, next_due
        setenv("KEPLER_QUEUE_DIR", retrydir, 1);
        char flaky[PATH_MAX], always[PATH_MAX], counter[PATH_MAX];
        snprintf(flaky, sizeof flaky, "%s/flaky.sh", root);
        snprintf(always, sizeof always, "%s/always.sh", root);
        snprintf(counter, sizeof counter, "%s/counter.txt", root);
        unlink(counter);
        ok(make_script(flaky, "#!/bin/sh\n"
                              "n=0\n"
                              "[ -f \"$1\" ] && n=$(cat \"$1\")\n"
                              "n=$((n+1))\n"
                              "echo \"$n\" > \"$1\"\n"
                              "[ \"$n\" -ge 2 ] || { echo \"fail $n\"; exit 5; }\n"
                              "echo \"ok $n\"\n") == 0 &&
           make_script(always, "#!/bin/sh\necho nope\nexit 2\n") == 0,
           "retry: create flaky and always-failing scripts");
        char *flakyargv[] = { flaky, counter };
        char *alwaysargv[] = { always };
        ok(queue_add1(flakyargv, 2, 1000, 3, 10, 900, &id, 0, &out, &err) == 0 &&
           id == 1, "retry: add flaky task");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(alwaysargv, 1, 1000, 2, 2, 900, &id, 0, &out, &err) == 0 &&
           id == 2, "retry: add always-failing task");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(alwaysargv, 1, 2000, 3, 2, 900, &id, 0, &out, &err) == 0 &&
           id == 3, "retry: add backoff-check task");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(alwaysargv, 1, 900, 1, 1, 1000, &id, 0, &out, &err) == 0 &&
           id == 4, "retry: add already-due task");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_cancel(4, 0, &out, &err) == 0,
           "retry: remove helper task");
        free(out); free(err); out = err = NULL;

        AgentQueueRunStats st;
        ok(agent_queue_run(999, 0, 1, &st, &out, &err) == 0 &&
           st.ran == 0 && st.next_due == 1000,
           "retry: future task is not run and next_due reports it");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_run(1000, 0, 0, &st, &out, &err) == 0 && out &&
           st.ran == 2 && st.retried == 2 && st.failed == 0 &&
           st.succeeded == 0 && st.next_due == 1005 &&
           has(out, "task #1 attempt 1/3 failed (exited with status 5); "
                    "retry in 5s:") &&
           has(out, "task #2 attempt 1/2 failed (exited with status 2); "
                    "retry in 5s:"),
           "retry: first failed attempt reschedules with 5s backoff");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
           has(out, "\"attempts\":1,\"max_attempts\":3,\"timeout\":10,"
                    "\"status\":\"pending\"") &&
           has(out, "\"due\":1005") && has(out, "\"error\":\"exited with status 5\""),
           "retry: pending task keeps attempt, error and next due");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_run(1004, 0, 1, &st, &out, &err) == 0 &&
           has(out, "\"ran\":0,\"succeeded\":0,\"retried\":0,\"failed\":0,") &&
           has(out, "\"next_due\":1005") && st.ran == 0,
           "retry: task is not retried before backoff elapses");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_run(1005, 0, 0, &st, &out, &err) == 0 && out &&
           st.ran == 2 && st.succeeded == 1 && st.failed == 1 &&
           st.retried == 0 && st.next_due == 2000 &&
           has(out, "task #1 done (exit 0)") &&
           has(out, "task #2 failed after 2 attempt(s) (exited with status 2)"),
           "retry: second attempt succeeds once and exhausts the other");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(1, 0, &out, &err) == 0 && out &&
           has(out, "task #1 done") && has(out, "attempts: 2/3") &&
           has(out, "output:\nok 2\n"),
           "retry: successful retry stores final output and attempts");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(2, 0, &out, &err) == 0 && out &&
           has(out, "task #2 failed") && has(out, "attempts: 2/2"),
           "retry: exhausted task ends failed at max attempts");
        free(out); free(err); out = err = NULL;
        // Backoff doubles from 5s to 10s after each failure.
        ok(agent_queue_run(2000, 0, 0, &st, &out, &err) == 0 &&
           st.ran == 1 && st.retried == 1 && st.next_due == 2005,
           "retry: first failure of backoff-check task due in 5s");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(3, 1, &out, &err) == 0 && out &&
           has(out, "\"attempts\":1,\"max_attempts\":3") &&
           has(out, "\"due\":2005"),
           "retry: first backoff due time persisted");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_run(2005, 0, 0, &st, &out, &err) == 0 &&
           st.ran == 1 && st.retried == 1 && st.next_due == 2015,
           "retry: second failure backs off exponentially to 10s");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(3, 1, &out, &err) == 0 && out &&
           has(out, "\"attempts\":2,\"max_attempts\":3") &&
           has(out, "\"due\":2015"),
           "retry: second backoff due time persisted");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_run(2015, 0, 0, &st, &out, &err) == 0 &&
           st.ran == 1 && st.failed == 1 && st.next_due == 0 &&
           has(out, "task #3 failed after 3 attempt(s)"),
           "retry: third failure exhausts backoff-check task");
        free(out); free(err); out = err = NULL;
    }

    {   // timeouts, signals, stdin /dev/null, exec failure
        setenv("KEPLER_QUEUE_DIR", timedir, 1);
        char hang[PATH_MAX], killed[PATH_MAX], readin[PATH_MAX];
        snprintf(hang, sizeof hang, "%s/hang.sh", root);
        snprintf(killed, sizeof killed, "%s/killed.sh", root);
        snprintf(readin, sizeof readin, "%s/readin.sh", root);
        ok(make_script(hang, "#!/bin/sh\ntrap '' TERM\nsleep 30\n") == 0 &&
           make_script(killed, "#!/bin/sh\nkill -KILL $$\n") == 0 &&
           make_script(readin, "#!/bin/sh\nif read x; then exit 9; fi\nexit 0\n") == 0,
           "timeout: create hang/kill/stdin scripts");
        long long now = 1800000000LL;
        char *hangargv[] = { hang };
        char *killargv[] = { killed };
        char *readargv[] = { readin };
        char *missingargv[] = { "/nonexistent/kepler-queue-no-such-cmd" };
        ok(queue_add1(hangargv, 1, now, 1, 1, now, &id, 0, &out, &err) == 0 &&
           id == 1, "timeout: add hanging task with 1s timeout");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(killargv, 1, now, 1, 5, now, &id, 0, &out, &err) == 0 &&
           id == 2, "timeout: add self-killing task");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(readargv, 1, now, 1, 2, now, &id, 0, &out, &err) == 0 &&
           id == 3, "timeout: add stdin-reading task");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(missingargv, 1, now, 1, 2, now, &id, 0, &out, &err) == 0 &&
           id == 4, "timeout: add missing-binary task");
        free(out); free(err); out = err = NULL;

        long long t0 = kl_mono_ms();
        AgentQueueRunStats st;
        ok(agent_queue_run(now, 0, 0, &st, &out, &err) == 0 && out &&
           st.ran == 4 && st.failed == 3 && st.succeeded == 1 &&
           kl_mono_ms() - t0 >= 900 && kl_mono_ms() - t0 <= 5000 &&
           has(out, "task #1 failed after 1 attempt(s) (timed out after 1s)") &&
           has(out, "task #2 failed after 1 attempt(s) (killed by signal 9)") &&
           has(out, "task #3 done (exit 0)") &&
           has(out, "task #4 failed after 1 attempt(s) (exec failed:"),
           "timeout: enforces timeout, captures signals/exec-error/EOF");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
           has(out, "\"status\":\"failed\"") &&
           has(out, "\"exit_code\":-9") &&
           has(out, "\"error\":\"timed out after 1s\""),
           "timeout: timed-out task persists negative exit_code");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(2, 0, &out, &err) == 0 && out &&
           has(out, "exit code: -9") && has(out, "error: killed by signal 9"),
           "timeout: signal death displays negative exit code");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(4, 1, &out, &err) == 0 && out &&
           has(out, "\"exit_code\":127") &&
           has(out, "\"error\":\"exec failed: No such file or directory\""),
           "timeout: missing executable stored as exit 127 exec error");
        free(out); free(err); out = err = NULL;
    }

    {   // crash recovery, worker lock, cancellation of running task
        setenv("KEPLER_QUEUE_DIR", recdir, 1);
        long long now = 1800000000LL;
        char *trueargv[] = { "/bin/true" };
        char *falseargv[] = { "/bin/false" };
        ok(queue_add1(trueargv, 1, now + 100, 2, 10, now, &id, 0, &out,
                      &err) == 0 && id == 1, "recover: add recoverable task");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(falseargv, 1, now + 100, 1, 10, now, &id, 0, &out,
                      &err) == 0 && id == 2, "recover: add exhausted task");
        free(out); free(err); out = err = NULL;
        char qpath[PATH_MAX];
        snprintf(qpath, sizeof qpath, "%s/queue.jsonl", recdir);
        ok(rewrite_lines_by_id(qpath, 1, "\"status\":\"pending\"",
                               "\"status\":\"running\"") == 0 &&
           rewrite_lines_by_id(qpath, 1, "\"attempts\":0",
                               "\"attempts\":1") == 0 &&
           rewrite_lines_by_id(qpath, 2, "\"status\":\"pending\"",
                               "\"status\":\"running\"") == 0 &&
           rewrite_lines_by_id(qpath, 2, "\"attempts\":0",
                               "\"attempts\":1") == 0,
           "recover: simulate tasks left running by a crashed worker");

        char *lerr = NULL;
        int lfd = agent_queue_worker_lock(&lerr);
        ok(lfd >= 0 && !lerr, "recover: worker lock acquisition succeeds");
        free(lerr); lerr = NULL;
        int lfd2 = agent_queue_worker_lock(&lerr);
        ok(lfd2 < 0 && lerr && has(lerr, "another kepler queue worker"),
           "recover: second worker lock reports busy");
        free(lerr); lerr = NULL;
        AgentQueueRunStats st;
        ok(agent_queue_run(now, 0, 0, &st, &out, &err) != 0 && err &&
           has(err, "another kepler queue worker is already running"),
           "recover: run refuses while worker lock is held");
        free(out); free(err); out = err = NULL;
        if (lfd >= 0) close(lfd);
        lfd = agent_queue_worker_lock(&lerr);
        ok(lfd >= 0, "recover: worker lock released and reacquired");
        if (lfd >= 0) close(lfd);
        free(lerr); lerr = NULL;

        ok(agent_queue_run(now + 50, 0, 0, &st, &out, &err) == 0 && out &&
           st.recovered == 2 && st.failed == 1 && st.ran == 1 &&
           st.succeeded == 1 && st.next_due == 0 &&
           has(out, "task #1 recovered after an interrupted run (1/2), "
                    "retrying: /bin/true") &&
           has(out, "task #2 recovered as failed after an interrupted run "
                    "(1/1): /bin/false"),
           "recover: stale running task retried, exhausted task failed");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
           has(out, "\"attempts\":2,\"max_attempts\":2") &&
           has(out, "\"status\":\"done\""),
           "recover: recovered task completed on its next attempt");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(2, 1, &out, &err) == 0 && out &&
           has(out, "\"status\":\"failed\"") &&
           has(out, "\"error\":\"interrupted before completion\""),
           "recover: exhausted restored task records interrupted error");
        free(out); free(err); out = err = NULL;

        // Cancelling a task that looks running removes it instead of retrying.
        ok(queue_add1(trueargv, 1, now + 10, 2, 10, now, &id, 0, &out,
                      &err) == 0 && id == 3, "recover: add running cancel task");
        free(out); free(err); out = err = NULL;
        ok(rewrite_lines_by_id(qpath, 3, "\"status\":\"pending\"",
                               "\"status\":\"running\"") == 0 &&
           agent_queue_cancel(3, 0, &out, &err) == 0 && out &&
           has(out, "cancelled task #3"),
           "recover: cancel removes a stale running task");
        free(out); free(err); out = err = NULL;
    }

    {   // corrupt stores, size cap, full queue limit, new id after cancel
        setenv("KEPLER_QUEUE_DIR", limitdir, 1);
        mkdir(limitdir, 0700);
        char qpath[PATH_MAX];
        snprintf(qpath, sizeof qpath, "%s/queue.jsonl", limitdir);
        long long now = 1800000000LL;
        ok(put_text(qpath, "not json\n") == 0 &&
           agent_queue_list(0, NULL, now, 0, &out, &err) != 0 && err &&
           has(err, "queue store is malformed on line 1"),
           "limits: malformed store line is rejected with line number");
        free(out); free(err); out = err = NULL;

        unlink(qpath);
        char *echoargv[] = { "/bin/echo", "hi" };
        ok(queue_add1(echoargv, 2, now, 1, 1, now, &id, 0, &out, &err) == 0 &&
           id == 1, "limits: seed task for duplicate store test");
        free(out); free(err); out = err = NULL;
        size_t slen = 0;
        char *line = read_file_all(qpath, &slen);
        if (line) {
            KlBuf dup = {0};
            kl_buf_s(&dup, line);
            kl_buf_s(&dup, line);
            put_text(qpath, dup.p ? dup.p : "");
            kl_buf_free(&dup);
        }
        free(line);
        ok(agent_queue_list(0, NULL, now, 0, &out, &err) != 0 && err &&
           has(err, "queue store has duplicate task #1"),
           "limits: duplicate task ids are rejected");
        free(out); free(err); out = err = NULL;

        unlink(qpath);
        ok(queue_add1(echoargv, 2, now, 1, 1, now, &id, 0, &out, &err) == 0 &&
           id == 1, "limits: seed task for bad-status test");
        free(out); free(err); out = err = NULL;
        ok(rewrite_lines_by_id(qpath, 1, "\"pending\"", "\"unknown\"") == 0 &&
           agent_queue_list(0, NULL, now, 0, &out, &err) != 0 && err &&
           has(err, "queue store is malformed on line 1"),
           "limits: unknown status is rejected while loading");
        free(out); free(err); out = err = NULL;

        unlink(qpath);
        int big = open(qpath, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        ok(big >= 0 && ftruncate(big, 5 * 1024 * 1024) == 0 &&
           close(big) == 0 &&
           agent_queue_list(0, NULL, now, 0, &out, &err) != 0 && err &&
           has(err, "queue store is too large (limit 4 MiB)"),
           "limits: oversized sparse store is rejected");
        free(out); free(err); out = err = NULL;

        unlink(qpath);
        ok(symlink("/etc/hostname", qpath) == 0 &&
           agent_queue_list(0, NULL, now, 0, &out, &err) != 0 && err &&
           has(err, "queue store is not a regular file"),
           "limits: symlinked store is rejected");
        free(out); free(err); out = err = NULL;
        unlink(qpath);

        char *truargv[] = { "/bin/true" };
        int added = 0;
        for (int i = 1; i <= AGENT_QUEUE_MAX_TASKS; i++) {
            long long nid = 0;
            if (queue_add1(truargv, 1, now, 1, 1, now, &nid, 0, &out,
                           &err) != 0 || nid != i) {
                free(out); free(err); out = err = NULL;
                break;
            }
            free(out); free(err); out = err = NULL;
            added++;
        }
        ok(added == AGENT_QUEUE_MAX_TASKS,
           "limits: fills queue to configured task limit");
        long long nid = 0;
        ok(queue_add1(truargv, 1, now, 1, 1, now, &nid, 0, &out, &err) != 0 &&
           err && has(err, "queue is full (limit 500 tasks)"),
           "limits: add beyond task limit is rejected");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_clear(0, &out, &err) == 0 && out &&
           has(out, "cleared 0 finished task(s) (500 remaining)"),
           "limits: clear keeps pending tasks at the limit");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_cancel(1, 0, &out, &err) == 0,
           "limits: cancel frees one slot");
        free(out); free(err); out = err = NULL;
        ok(queue_add1(truargv, 1, now, 1, 1, now, &nid, 0, &out, &err) == 0 &&
           nid == AGENT_QUEUE_MAX_TASKS + 1,
           "limits: new task gets a fresh monotonic id");
        free(out); free(err); out = err = NULL;
    }

    {   // CLI surface
        setenv("KEPLER_QUEUE_DIR", clidir, 1);
        char argdump[PATH_MAX];
        snprintf(argdump, sizeof argdump, "%s/argdump.sh", root);
        ok(make_script(argdump,
                       "#!/bin/sh\n"
                       "for a in \"$@\"; do printf 'ARG:%s\\n' \"$a\"; done\n") == 0,
           "cli: create argv dump script");

        char *def[] = { "list" };
        ok(RUN(def, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "(no queued tasks)"),
           "cli: list on empty queue prints placeholder");
        free(out); free(err); out = err = NULL;

        char *add1[] = { "add", "--", argdump, "-x", "--flag", "two words" };
        ok(RUN(add1, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "queued task #1 (due now; 3 attempts, 60s timeout):") &&
           has(out, "-x --flag 'two words'"),
           "cli: add queues argv after -- and renders summary");
        free(out); free(err); out = err = NULL;

        char *add2[] = { "add", "--in", "1m", "--attempts", "5",
                         "--timeout", "2m", "--", "/bin/true" };
        ok(RUN(add2, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "queued task #2 for") && has(out, "5 attempts, 120s timeout"),
           "cli: add --in/--attempts/--timeout schedules future task");
        free(out); free(err); out = err = NULL;

        char *show2[] = { "show", "2" };
        ok(RUN(show2, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "task #2 pending") && has(out, "attempts: 0/5") &&
           has(out, "timeout: 120s"),
           "cli: show reports pending future task options");
        free(out); free(err); out = err = NULL;

        char *runj[] = { "run", "--json" };
        ok(RUN(runj, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"format\":\"kepler-queue-run\"") &&
           has(out, "\"ran\":1,\"succeeded\":1,\"retried\":0,\"failed\":0,") &&
           has(out, "\"next_due\":") && !has(out, "\"next_due\":0"),
           "cli: run --json executes due task and leaves future task");
        free(out); free(err); out = err = NULL;

        char *runh[] = { "run" };
        ok(RUN(runh, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "(no tasks due)"),
           "cli: run reports when nothing is due");
        free(out); free(err); out = err = NULL;

        char *show1[] = { "show", "1" };
        ok(RUN(show1, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "task #1 done") && has(out, "ARG:-x\nARG:--flag\n"
                                              "ARG:two words"),
           "cli: show prints captured arguments from executed task");
        free(out); free(err); out = err = NULL;

        char *showj[] = { "show", "1", "--json" };
        ok(RUN(showj, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"format\":\"kepler-queue\",\"version\":1") &&
           has(out, "\"id\":1") && has(out, "\"status\":\"done\"") &&
           has(out, "ARG:--flag"),
           "cli: JSON show includes task status and output");
        free(out); free(err); out = err = NULL;

        char *showbad[] = { "show", "99" };
        ok(RUN(showbad, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "kepler queue: no queued task #99"),
           "cli: show missing task reports prefixed error");
        free(out); free(err); out = err = NULL;

        char *lim[] = { "list", "--limit", "1" };
        ok(RUN(lim, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "(1 of 2 tasks shown; raise limit)"),
           "cli: list --limit truncates and explains total");
        free(out); free(err); out = err = NULL;

        char *ldone[] = { "list", "--status", "done" };
        ok(RUN(ldone, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "#1 done") && !has(out, "#2"),
           "cli: list --status filters finished tasks");
        free(out); free(err); out = err = NULL;

        char *ldef[] = { "--json" };
        ok(RUN(ldef, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "{\"format\":\"kepler-queue\",\"version\":1"),
           "cli: leading --json applies to default list");
        free(out); free(err); out = err = NULL;

        char *pathh[] = { "path" };
        ok(RUN(pathh, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "/queue.jsonl\n"),
           "cli: path prints queue store path");
        free(out); free(err); out = err = NULL;
        char *pathj[] = { "path", "--json" };
        ok(RUN(pathj, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "{\"path\":\"") && has(out, "/queue.jsonl\"}"),
           "cli: path --json prints JSON path");
        free(out); free(err); out = err = NULL;

        // option parsing happens only before the command
        char *raw[] = { "add", argdump, "--json" };
        ok(RUN(raw, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "queued task #3 (due now; 3 attempts, 60s timeout):"),
           "cli: first positional starts command; later options go to it");
        free(out); free(err); out = err = NULL;
        char *run3[] = { "run" };
        ok(RUN(run3, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "task #3 done (exit 0)"),
           "cli: task receives its option-looking argument untouched");
        free(out); free(err); out = err = NULL;
        char *show3[] = { "show", "3" };
        ok(RUN(show3, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "ARG:--json\n"),
           "cli: option-looking argument reaches executed program");
        free(out); free(err); out = err = NULL;

        char *addj[] = { "add", "--json", "--", "/bin/echo", "hi" };
        ok(RUN(addj, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"action\":\"add\",\"task\":{\"id\":4") &&
           has(out, "\"status\":\"pending\""),
           "cli: add --json prints task JSON");
        free(out); free(err); out = err = NULL;

        char *addpast[] = { "add", "--at", "1000000000", "--", "/bin/true" };
        ok(RUN(addpast, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "queued task #5 (due now;"),
           "cli: --at in the past queues due-now task");
        free(out); free(err); out = err = NULL;

        char *canj[] = { "cancel", "5", "--json" };
        ok(RUN(canj, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"action\":\"cancel\",\"id\":5,\"command\":\"/bin/true\""),
           "cli: cancel --json prints JSON summary");
        free(out); free(err); out = err = NULL;

        // CLI error handling
        char *nocmd[] = { "add" };
        ok(RUN(nocmd, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "add needs a COMMAND"),
           "cli: add without command fails");
        free(out); free(err); out = err = NULL;
        char *conflict[] = { "add", "--in", "5", "--at", "100" };
        ok(RUN(conflict, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "use either --in or --at"),
           "cli: add rejects --in together with --at");
        free(out); free(err); out = err = NULL;
        char *badin[] = { "add", "--in", "abc", "--", "/bin/true" };
        ok(RUN(badin, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "invalid --in duration"),
           "cli: add rejects invalid --in duration");
        free(out); free(err); out = err = NULL;
        char *badatt[] = { "add", "--attempts", "0", "--", "/bin/true" };
        ok(RUN(badatt, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "--attempts must be between 1 and 20"),
           "cli: add rejects out-of-range --attempts");
        free(out); free(err); out = err = NULL;
        char *badto[] = { "add", "--timeout", "100000", "--", "/bin/true" };
        ok(RUN(badto, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "--timeout must be between 1s and 86400s"),
           "cli: add rejects out-of-range --timeout");
        free(out); free(err); out = err = NULL;
        char *badopt[] = { "add", "--nope", "--", "/bin/true" };
        ok(RUN(badopt, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "unknown option: --nope"),
           "cli: add rejects unknown option before command");
        free(out); free(err); out = err = NULL;
        char *badlist[] = { "list", "--limit", "0" };
        ok(RUN(badlist, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "limit must be an integer between 1 and 500"),
           "cli: list rejects zero limit");
        free(out); free(err); out = err = NULL;
        char *badstatus[] = { "list", "--status", "wat" };
        ok(RUN(badstatus, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "unknown task status filter"),
           "cli: list rejects unknown status");
        free(out); free(err); out = err = NULL;
        char *badshow[] = { "show" };
        ok(RUN(badshow, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "show needs a task ID"),
           "cli: show without id fails");
        free(out); free(err); out = err = NULL;
        char *badid[] = { "show", "-3" };
        ok(RUN(badid, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "show: unknown option: -3"),
           "cli: negative id is rejected as unknown option");
        free(out); free(err); out = err = NULL;
        char *unk[] = { "wat" };
        ok(RUN(unk, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "unknown command: wat") && has(err, "usage:"),
           "cli: unknown command prints usage on stderr");
        free(out); free(err); out = err = NULL;
        char *hlp[] = { "help" };
        ok(RUN(hlp, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "usage: kepler queue <command>") &&
           has(out, "never through a shell") && has(out, "worker.lock"),
           "cli: help documents usage, argv execution and worker lock");
        free(out); free(err); out = err = NULL;

        char *clrj[] = { "clear", "--json" };
        ok(RUN(clrj, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"action\":\"clear\",\"removed\":2,\"remaining\":2"),
           "cli: clear --json drops finished tasks and keeps pending");
        free(out); free(err); out = err = NULL;
    }

    {   // daemon integration: worker lock + queue run in the daemon loop
        setenv("KEPLER_QUEUE_DIR", daemonq, 1);
        setenv("KEPLER_SCHEDULE_DIR", daemons, 1);
        char dscript[PATH_MAX], dmarker[PATH_MAX];
        snprintf(dscript, sizeof dscript, "%s/daemon-task.sh", root);
        snprintf(dmarker, sizeof dmarker, "%s/daemon-marker", root);
        ok(make_script(dscript, "#!/bin/sh\n"
                                "printf 'task-output\\n'\n"
                                "printf 'ran\\n' > \"$1\"\n") == 0,
           "daemon: create queue task script");
        long long now = (long long)time(NULL);
        char *dargv[] = { dscript, dmarker };
        ok(queue_add1(dargv, 2, now, 2, 5, now, &id, 0, &out, &err) == 0 &&
           id == 1, "daemon: queue immediate task for child loop");
        free(out); free(err); out = err = NULL;

        char dout[] = "/tmp/kqueue-daemon-XXXXXX";
        int dofd = mkstemp(dout);
        ok(dofd >= 0, "daemon: create capture file for child output");
        if (dofd >= 0) {
            fflush(stdout);
            fflush(stderr);
            pid_t pid = fork();
            if (pid == 0) {
                dup2(dofd, STDOUT_FILENO);
                dup2(dofd, STDERR_FILENO);
                close(dofd);
                char *args[] = { "--interval", "1", "--json" };
                _exit(schedule_daemon_cmd(3, args, 0));
            }
            close(dofd);
            int ran = 0;
            for (int i = 0; i < 500 && pid > 0; i++) {
                struct stat st;
                if (stat(dmarker, &st) == 0) { ran = 1; break; }
                sleep_ms(20);
            }
            ok(pid > 0 && ran, "daemon: foreground loop executes queued task");
            int qheld = 0;
            if (ran) {
                char *qerr = NULL;
                int qfd = agent_queue_worker_lock(&qerr);
                qheld = qfd < 0 && qerr &&
                        has(qerr, "another kepler queue worker is already running");
                if (qfd >= 0) close(qfd);
                free(qerr);
            }
            ok(qheld, "daemon: running child holds the queue worker lock");
            int qdone = 0;
            if (ran) {
                for (int i = 0; i < 100; i++) {
                    char *so = NULL, *se = NULL;
                    if (agent_queue_show(1, 1, &so, &se) == 0 && so &&
                        has(so, "\"status\":\"done\"") &&
                        has(so, "task-output"))
                        qdone = 1;
                    free(so); free(se);
                    if (qdone) break;
                    sleep_ms(20);
                }
            }
            ok(qdone, "daemon: executed task persisted done status/output");
            if (pid > 0) {
                kill(pid, SIGTERM);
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
                   "daemon: SIGTERM stops queue-enabled daemon with exit 0");
            }
            char *cout = NULL;
            int cfd = open(dout, O_RDONLY);
            if (cfd >= 0) {
                read_fd_all(cfd, &cout);
                close(cfd);
            }
            ok(cout && has(cout, "\"format\":\"kepler-schedule-daemon\"") &&
               has(cout, "\"event\":\"started\"") &&
               has(cout, "\"format\":\"kepler-queue-run\"") &&
               has(cout, "\"ran\":1,\"succeeded\":1"),
               "daemon: JSON startup banner and queue-run summary reach stdout");
            free(cout);
            unlink(dout);
        }

        char *dhelp[] = { "--help" };
        ok(run_fn(schedule_daemon_cmd, 1, dhelp, 0, &out, &err, &rc) == 0 &&
           rc == 0 && out && has(out, "usage: kepler daemon") &&
           has(out, "queued tasks") && has(out, "queue worker lock") &&
           has(out, "background worker thread"),
           "daemon: --help mentions queued tasks, worker lock and thread");
        free(out); free(err); out = err = NULL;
    }

    {   // daemon: a long queued task does not block reminders or shutdown
        setenv("KEPLER_QUEUE_DIR", daemonq3, 1);
        setenv("KEPLER_SCHEDULE_DIR", daemons3, 1);
        const char *old_path = getenv("PATH");
        char *saved_path = old_path ? strdup(old_path) : NULL;
        char notifybin[PATH_MAX], notifypath[PATH_MAX];
        snprintf(notifybin, sizeof notifybin, "%s/notifybin", root);
        snprintf(notifypath, sizeof notifypath, "%s/notify-send", notifybin);
        mkdir(notifybin, 0700);
        ok(make_script(notifypath, "#!/bin/sh\nexit 0\n") == 0,
           "daemon-long: create fake notify-send");
        setenv("PATH", notifybin, 1);

        char lscript[PATH_MAX], lstarted[PATH_MAX], lfinished[PATH_MAX];
        snprintf(lscript, sizeof lscript, "%s/long-task.sh", root);
        snprintf(lstarted, sizeof lstarted, "%s/long-started", root);
        snprintf(lfinished, sizeof lfinished, "%s/long-finished", root);
        ok(make_script(lscript, "#!/bin/sh\n"
                                "printf 'started\\n' > \"$1\"\n"
                                "/bin/sleep 30\n"
                                "printf 'finished\\n' > \"$2\"\n") == 0,
           "daemon-long: create long-running task script");
        long long now = (long long)time(NULL);
        char *largv[] = { lscript, lstarted, lfinished };
        ok(queue_add1(largv, 3, now, 2, 60, now, &id, 0, &out, &err) == 0 &&
           id == 1, "daemon-long: queue long task");
        free(out); free(err); out = err = NULL;
        long long rid = 0;
        ok(agent_schedule_add("Long task reminder", "ping", now, 0, now,
                              &rid, 0, &out, &err) == 0 && rid == 1,
           "daemon-long: schedule immediate reminder");
        free(out); free(err); out = err = NULL;

        char dout[64] = "/tmp/kqueue-daemon3-XXXXXX";
        int dofd = mkstemp(dout);
        ok(dofd >= 0, "daemon-long: create capture file");
        if (dofd >= 0) {
            fflush(stdout);
            fflush(stderr);
            pid_t pid = fork();
            if (pid == 0) {
                dup2(dofd, STDOUT_FILENO);
                dup2(dofd, STDERR_FILENO);
                close(dofd);
                char *args[] = { "--interval", "1", "--json" };
                _exit(schedule_daemon_cmd(3, args, 0));
            }
            close(dofd);
            int started = 0;
            for (int i = 0; i < 250 && pid > 0; i++) {
                struct stat st;
                if (stat(lstarted, &st) == 0) { started = 1; break; }
                sleep_ms(20);
            }
            ok(pid > 0 && started, "daemon-long: long task starts in worker");
            char hist[PATH_MAX];
            snprintf(hist, sizeof hist, "%s/history.jsonl", daemons3);
            int fired = 0;
            for (int i = 0; i < 400 && pid > 0; i++) {
                char *h = NULL;
                int hfd = open(hist, O_RDONLY);
                if (hfd >= 0) {
                    read_fd_all(hfd, &h);
                    close(hfd);
                }
                if (h && has(h, "Long task reminder")) fired = 1;
                free(h);
                if (fired) break;
                sleep_ms(20);
            }
            struct stat st;
            int still_running = stat(lfinished, &st) != 0 &&
                                stat(lstarted, &st) == 0;
            ok(fired && still_running,
               "daemon-long: reminder fires while long task is running");
            if (pid > 0) {
                kill(pid, SIGTERM);
                int status = 0, waited = 0;
                for (int i = 0; i < 150; i++) {
                    pid_t w = waitpid(pid, &status, WNOHANG);
                    if (w == pid) { waited = 1; break; }
                    sleep_ms(20);
                }
                if (!waited) {
                    kill(pid, SIGKILL);
                    waitpid(pid, &status, 0);
                }
                ok(waited && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                   "daemon-long: SIGTERM interrupts running child promptly");
            }
            int left_pending = 0;
            if (started) {
                for (int i = 0; i < 50; i++) {
                    char *so = NULL, *se = NULL;
                    if (agent_queue_show(1, 1, &so, &se) == 0 && so &&
                        has(so, "\"status\":\"pending\"") &&
                        has(so, "\"attempts\":0") &&
                        has(so, "interrupted before completion"))
                        left_pending = 1;
                    free(so); free(se);
                    if (left_pending) break;
                    sleep_ms(20);
                }
            }
            ok(left_pending,
               "daemon-long: interrupted task stays pending without attempt");
            unlink(dout);
        }
        if (saved_path) { setenv("PATH", saved_path, 1); free(saved_path); }
        else unsetenv("PATH");
    }

    {   // daemon degrades gracefully when another queue worker holds the lock
        setenv("KEPLER_QUEUE_DIR", daemonq2, 1);
        setenv("KEPLER_SCHEDULE_DIR", daemons2, 1);
        char *lerr = NULL;
        int lfd = agent_queue_worker_lock(&lerr);
        ok(lfd >= 0 && !lerr, "daemon-busy: parent acquires queue worker lock");
        free(lerr); lerr = NULL;
        char dout[] = "/tmp/kqueue-daemon2-XXXXXX";
        int dofd = lfd >= 0 ? mkstemp(dout) : -1;
        ok(dofd >= 0, "daemon-busy: create capture file");
        if (dofd >= 0) {
            fflush(stdout);
            fflush(stderr);
            pid_t pid = fork();
            if (pid == 0) {
                dup2(dofd, STDOUT_FILENO);
                dup2(dofd, STDERR_FILENO);
                close(dofd);
                if (lfd >= 0) close(lfd);
                char *args[] = { "--interval", "1", "--json" };
                _exit(schedule_daemon_cmd(3, args, 0));
            }
            close(dofd);
            char *cout = NULL;
            int saw_warn = 0;
            for (int i = 0; i < 100 && pid > 0; i++) {
                sleep_ms(20);
                int cfd = open(dout, O_RDONLY);
                if (cfd >= 0) {
                    free(cout);
                    cout = NULL;
                    read_fd_all(cfd, &cout);
                    close(cfd);
                }
                if (cout && has(cout, "queue disabled: another kepler queue "
                                     "worker is already running") &&
                    has(cout, "\"event\":\"started\"")) {
                    saw_warn = 1;
                    break;
                }
            }
            int alive = 0;
            if (pid > 0) {
                int status = 0;
                alive = waitpid(pid, &status, WNOHANG) == 0;
            }
            ok(saw_warn, "daemon-busy: logs queue-disabled warning with reason");
            ok(alive, "daemon-busy: keeps serving reminders without the queue");
            if (pid > 0) {
                kill(pid, SIGTERM);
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
                   "daemon-busy: SIGTERM still exits cleanly");
            }
            free(cout);
            unlink(dout);
        }
        if (lfd >= 0) close(lfd);
        lfd = agent_queue_worker_lock(&lerr);
        ok(lfd >= 0, "daemon-busy: queue worker lock reacquires after release");
        if (lfd >= 0) close(lfd);
        free(lerr); lerr = NULL;
    }

    {   // agent queue tasks: CLI surface, headless JSON execution, failures
        char agentdir[PATH_MAX], argdump[PATH_MAX], chatbin[PATH_MAX];
        char agentsess[PATH_MAX];
        snprintf(agentdir, sizeof agentdir, "%s/agent-cli", root);
        snprintf(agentsess, sizeof agentsess, "%s/agent-cli-sessions", root);
        setenv("KEPLER_QUEUE_DIR", agentdir, 1);
        setenv("KLLM_CHAT_LOG_DIR", agentsess, 1);
        snprintf(argdump, sizeof argdump, "%s/argdump.txt", root);
        snprintf(chatbin, sizeof chatbin, "%s/fake-chat.sh", root);
        char script[4096];
        snprintf(script, sizeof script,
                 "#!/bin/sh\n"
                 "for a in \"$@\"; do printf 'ARG:%%s\\n' \"$a\"; done > '%s'\n"
                 "printf 'noise\\n' >&2\n"
                 "printf '%%s\\n' '%s'\n",
                 argdump,
                 "{\"type\":\"response\",\"answer\":\"ANSWER\\nline2 \\u042f\","
                 "\"ptok\":3,\"gtok\":2,\"error\":null,\"exit_code\":0}");
        ok(make_script(chatbin, script) == 0,
           "agent: create fake headless chat script");

        char *aadd1[] = { "add", "--agent", "--plan", "-p",
                          "Inspect workspace\nand plan", "--max-steps", "7",
                          "--policy", "read_file * allow", "--policy",
                          "run_command * deny", "--allow-tools", "--auto",
                          "--model", "/tmp/model.gguf", "--ctx", "8192",
                          "-n", "64", "--attempts", "2", "--timeout", "45" };
        ok(RUN(aadd1, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "queued task #1 (due now; 2 attempts, 45s timeout): "
                    "agent[plan] Inspect workspace and plan"),
           "agent cli: add --agent/--plan queues task with summary label");
        free(out); free(err); out = err = NULL;

        char *alist[] = { "list" };
        ok(RUN(alist, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "#1 pending") && has(out, "agent[plan] Inspect workspace"),
           "agent cli: list labels agent task with mode and prompt");
        free(out); free(err); out = err = NULL;

        char *ashowj[] = { "show", "1", "--json" };
        ok(RUN(ashowj, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"kind\":\"agent\",\"prompt\":\"Inspect workspace\\n"
                    "and plan\"") &&
           has(out, "\"mode\":\"plan\",\"max_steps\":7") &&
           has(out, "\"policy\":[\"read_file * allow\",\"run_command * deny\"]") &&
           has(out, "\"allow_tools\":true,\"auto\":true") &&
           has(out, "\"model\":\"/tmp/model.gguf\",\"ctx\":8192,\"npred\":64") &&
           has(out, "\"attempts\":0,\"max_attempts\":2,\"timeout\":45") &&
           !has(out, "\"argv\""),
           "agent cli: JSON show stores agent fields without argv");
        free(out); free(err); out = err = NULL;

        char *ashow[] = { "show", "1" };
        ok(RUN(ashow, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "task #1 pending (agent)") &&
           has(out, "prompt: Inspect workspace\nand plan\n") &&
           has(out, "mode: plan\nmax steps: 7\n") &&
           has(out, "policy: read_file * allow\npolicy: run_command * deny\n") &&
           has(out, "allow tools: yes\nauto: yes\n") &&
           has(out, "model: /tmp/model.gguf\nctx: 8192\nnpred: 64\n") &&
           has(out, "timeout: 45s\n"),
           "agent cli: human show prints agent fields");
        free(out); free(err); out = err = NULL;

        char *acancel[] = { "cancel", "1", "--json" };
        ok(RUN(acancel, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"action\":\"cancel\",\"id\":1,\"command\":"
                    "\"agent[plan] Inspect workspace and plan\""),
           "agent cli: cancel summaries use agent label");
        free(out); free(err); out = err = NULL;

        char *aadd2[] = { "add", "--agent", "--json", "hello", "world" };
        ok(RUN(aadd2, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"id\":1,\"kind\":\"agent\",\"prompt\":\"hello world\"") &&
           has(out, "\"mode\":\"agent\",\"max_steps\":20,\"policy\":[]") &&
           has(out, "\"allow_tools\":false,\"auto\":false") &&
           has(out, "\"attempts\":0,\"max_attempts\":3,\"timeout\":300"),
           "agent cli: positional prompt joins words with default options");
        free(out); free(err); out = err = NULL;

        char *aaddnoprom[] = { "add", "--agent" };
        ok(RUN(aaddnoprom, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "agent task needs a prompt"),
           "agent cli: add --agent without prompt fails");
        free(out); free(err); out = err = NULL;
        char *aaddmix[] = { "add", "-p", "x", "--", "/bin/true" };
        ok(RUN(aaddmix, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "require --agent or --plan"),
           "agent cli: agent options require --agent/--plan");
        free(out); free(err); out = err = NULL;
        char *aaddsteps[] = { "add", "--agent", "--max-steps", "101", "-p",
                              "x" };
        ok(RUN(aaddsteps, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "--max-steps must be between 1 and 100"),
           "agent cli: rejects out-of-range --max-steps");
        free(out); free(err); out = err = NULL;
        char *aaddpol[] = { "add", "--plan", "--policy", "bad", "-p", "x" };
        ok(RUN(aaddpol, 0, rc, out, err) == 0 && rc == 1 && err &&
           has(err, "invalid agent policy rule #1"),
           "agent cli: rejects malformed policy rule");
        free(out); free(err); out = err = NULL;

        // API validation for agent tasks
        {
            AgentQueueAgentSpec spec;
            memset(&spec, 0, sizeof spec);
            long long id = 0, now = 1800000000LL;
            spec.prompt = "";
            ok(agent_queue_add_agent(&spec, now, 1, 5, now, &id, 0, &out,
                                     &err) != 0 &&
               err && has(err, "prompt must be between 1 and"),
               "agent api: rejects empty prompt");
            free(out); free(err); out = err = NULL;
            spec.prompt = "bad\x01prompt";
            ok(agent_queue_add_agent(&spec, now, 1, 5, now, &id, 0, &out,
                                     &err) != 0 &&
               err && has(err, "prompt must be between 1 and"),
               "agent api: rejects control characters in prompt");
            free(out); free(err); out = err = NULL;
            spec.prompt = "ok";
            spec.mode = "chat";
            ok(agent_queue_add_agent(&spec, now, 1, 5, now, &id, 0, &out,
                                     &err) != 0 &&
               err && has(err, "mode must be agent or plan"),
               "agent api: rejects unknown mode");
            free(out); free(err); out = err = NULL;
            spec.mode = NULL;
            spec.max_steps = 101;
            ok(agent_queue_add_agent(&spec, now, 1, 5, now, &id, 0, &out,
                                     &err) != 0 &&
               err && has(err, "max steps must be between"),
               "agent api: rejects out-of-range max_steps");
            free(out); free(err); out = err = NULL;
            spec.max_steps = 0;
            const char *badpol[] = { "read_file * maybe" };
            spec.policy = badpol;
            spec.npolicy = 1;
            ok(agent_queue_add_agent(&spec, now, 1, 5, now, &id, 0, &out,
                                     &err) != 0 &&
               err && has(err, "invalid agent policy rule #1"),
               "agent api: rejects invalid policy effect");
            free(out); free(err); out = err = NULL;
            spec.policy = NULL;
            spec.npolicy = 0;
            spec.model = "bad\nmodel";
            ok(agent_queue_add_agent(&spec, now, 1, 5, now, &id, 0, &out,
                                     &err) != 0 &&
               err && has(err, "model path must be between"),
               "agent api: rejects control characters in model");
            free(out); free(err); out = err = NULL;
        }

        // Execution through fake chat, verifying argv and JSON parsing
        char sendir[PATH_MAX];
        snprintf(sendir, sizeof sendir, "%s/agent-run", root);
        setenv("KEPLER_QUEUE_DIR", sendir, 1);
        setenv("KEPLER_CHAT_BIN", chatbin, 1);
        unlink(argdump);
        char *runadd[] = { "add", "--agent", "--plan", "-p",
                            "Inspect workspace\nand plan", "--max-steps", "7",
                            "--policy", "read_file * allow", "--policy",
                            "run_command * deny", "--allow-tools", "--auto",
                            "--model", "/tmp/model.gguf", "--ctx", "8192",
                            "-n", "64" };
        ok(RUN(runadd, 0, rc, out, err) == 0 && rc == 0,
           "agent run: queue one agent task via CLI");
        free(out); free(err); out = err = NULL;
        char *argfile = read_file_all(argdump, NULL);
        free(argfile);
        AgentQueueRunStats st;
        memset(&st, 0, sizeof st);
        long long now = (long long)time(NULL);
        ok(agent_queue_run(now, 5, 0, &st, &out, &err) == 0 &&
           st.ran == 1 && st.succeeded == 1 && st.failed == 0 &&
           out && has(out, "task #1 done (exit 0): agent[plan] "
                           "Inspect workspace and plan"),
           "agent run: executes due task and reports success");
        free(out); free(err); out = err = NULL;
        char *arunarg = read_file_all(argdump, NULL);
        char argexp[8192];
        snprintf(argexp, sizeof argexp,
                 "ARG:--mode\nARG:plan\nARG:--max-steps\nARG:7\n"
                 "ARG:--policy\nARG:read_file * allow\n"
                 "ARG:--policy\nARG:run_command * deny\n"
                 "ARG:--allow-tools\nARG:--auto\n"
                 "ARG:--model\nARG:/tmp/model.gguf\n"
                 "ARG:--ctx\nARG:8192\nARG:-n\nARG:64\n"
                 "ARG:--session-journal\nARG:%s/task-1.jsonl\n"
                 "ARG:--format\nARG:json\nARG:-p\n"
                 "ARG:Inspect workspace\nand plan\n", agentsess);
        ok(arunarg && has(arunarg, argexp),
           "agent run: passes mode/steps/policy/tools/model/ctx/journal/prompt to chat");
        free(arunarg);
        char *arunshow[] = { "show", "1", "--json" };
        ok(RUN(arunshow, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "\"status\":\"done\"") && has(out, "\"exit_code\":0") &&
           has(out, "\"output\":\"ANSWER\\nline2 Я\"") &&
           has(out, "\"error\":\"\"") &&
           has(out, "\"task_id\":\"task-1\"") &&
           has(out, "\"started\":") && has(out, "\"finished\":") &&
           has(out, "\"summary\":\"ANSWER line2 Я\"") &&
           has(out, "\"spoken_answer\":\"ANSWER line2 Я\"") &&
           has(out, "\"findings\":[]") &&
           has(out, "\"sources\":[]") &&
           has(out, "\"artifacts\":[]") &&
           has(out, "\"open_questions\":[]") &&
           has(out, "\"actions\":[]"),
           "agent run: stores parsed answer and default result envelope");
        free(out); free(err); out = err = NULL;
        char *arunhuman[] = { "show", "1" };
        ok(RUN(arunhuman, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "output:\nANSWER\nline2 Я\n"),
           "agent run: human show displays decoded answer and UTF-8");
        free(out); free(err); out = err = NULL;

        // JSON error object with non-zero exit_code
        char jsonerrbin[PATH_MAX], jerdir[PATH_MAX];
        snprintf(jsonerrbin, sizeof jsonerrbin, "%s/chat-jsonerr.sh", root);
        snprintf(jerdir, sizeof jerdir, "%s/agent-jsonerr", root);
        ok(make_script(jsonerrbin,
                       "#!/bin/sh\nprintf '%s\\n' "
                       "'{\"type\":\"response\",\"answer\":\"partial\","
                       "\"ptok\":1,\"gtok\":1,\"error\":\"boom failure\","
                       "\"exit_code\":1}'\n") == 0,
           "agent fail: create JSON error fake chat");
        setenv("KEPLER_QUEUE_DIR", jerdir, 1);
        setenv("KEPLER_CHAT_BIN", jsonerrbin, 1);
        {
            AgentQueueAgentSpec spec;
            memset(&spec, 0, sizeof spec);
            spec.prompt = "fail please";
            long long id = 0, naw = 1800000000LL;
            ok(agent_queue_add_agent(&spec, naw, 1, 5, naw, &id, 0, &out,
                                     &err) == 0 && id == 1,
               "agent fail: queue JSON error task");
            free(out); free(err); out = err = NULL;
            memset(&st, 0, sizeof st);
            ok(agent_queue_run(naw, 5, 0, &st, &out, &err) == 0 &&
               st.ran == 1 && st.failed == 1 && st.succeeded == 0 &&
               out && has(out, "task #1 failed after 1 attempt(s) "
                               "(boom failure)"),
               "agent fail: JSON error marks task failed");
            free(out); free(err); out = err = NULL;
            ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
               has(out, "\"status\":\"failed\"") &&
               has(out, "\"exit_code\":1") &&
               has(out, "\"error\":\"boom failure\"") &&
               has(out, "\"output\":\"{\\\"type\\\":\\\"response\\\"") &&
               has(out, "partial"),
               "agent fail: stores JSON error, exit code and raw stdout tail");
            free(out); free(err); out = err = NULL;
        }

        // Invalid JSON stdout with exit status 0
        char badjsonbin[PATH_MAX], bjdir[PATH_MAX];
        snprintf(badjsonbin, sizeof badjsonbin, "%s/chat-badjson.sh", root);
        snprintf(bjdir, sizeof bjdir, "%s/agent-badjson", root);
        ok(make_script(badjsonbin,
                       "#!/bin/sh\nprintf '%s\\n' 'not json at all'\n") == 0,
           "agent fail: create invalid JSON fake chat");
        setenv("KEPLER_QUEUE_DIR", bjdir, 1);
        setenv("KEPLER_CHAT_BIN", badjsonbin, 1);
        {
            AgentQueueAgentSpec spec;
            memset(&spec, 0, sizeof spec);
            spec.prompt = "bad json";
            long long id = 0, naw = 1800000000LL;
            ok(agent_queue_add_agent(&spec, naw, 1, 5, naw, &id, 0, &out,
                                     &err) == 0,
               "agent fail: queue invalid JSON task");
            free(out); free(err); out = err = NULL;
            memset(&st, 0, sizeof st);
            ok(agent_queue_run(naw, 5, 0, &st, &out, &err) == 0 &&
               st.failed == 1,
               "agent fail: invalid JSON fails task");
            free(out); free(err); out = err = NULL;
            ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
               has(out, "\"status\":\"failed\"") &&
               has(out, "\"exit_code\":1") &&
               has(out, "\"error\":\"agent returned invalid JSON\"") &&
               has(out, "not json at all"),
               "agent fail: invalid JSON reports error and raw output");
            free(out); free(err); out = err = NULL;
        }

        // JSON exit_code 2 with error null
        char exit2bin[PATH_MAX], e2dir[PATH_MAX];
        snprintf(exit2bin, sizeof exit2bin, "%s/chat-exit2.sh", root);
        snprintf(e2dir, sizeof e2dir, "%s/agent-exit2", root);
        ok(make_script(exit2bin,
                       "#!/bin/sh\nprintf '%s\\n' "
                       "'{\"type\":\"response\",\"answer\":\"x\",\"ptok\":0,"
                       "\"gtok\":0,\"error\":null,\"exit_code\":2}'\n") == 0,
           "agent fail: create JSON exit_code=2 fake chat");
        setenv("KEPLER_QUEUE_DIR", e2dir, 1);
        setenv("KEPLER_CHAT_BIN", exit2bin, 1);
        {
            AgentQueueAgentSpec spec;
            memset(&spec, 0, sizeof spec);
            spec.prompt = "exit two";
            long long id = 0, naw = 1800000000LL;
            ok(agent_queue_add_agent(&spec, naw, 1, 5, naw, &id, 0, &out,
                                     &err) == 0,
               "agent fail: queue exit_code=2 task");
            free(out); free(err); out = err = NULL;
            memset(&st, 0, sizeof st);
            ok(agent_queue_run(naw, 5, 0, &st, &out, &err) == 0 &&
               st.failed == 1,
               "agent fail: JSON exit_code=2 fails task");
            free(out); free(err); out = err = NULL;
            ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
               has(out, "\"status\":\"failed\"") &&
               has(out, "\"exit_code\":2") &&
               has(out, "\"error\":\"exited with status 2\""),
               "agent fail: JSON exit_code becomes task exit code/error");
            free(out); free(err); out = err = NULL;
        }

        // Non-zero child with stderr only
        char stderrbin[PATH_MAX], sedir[PATH_MAX];
        snprintf(stderrbin, sizeof stderrbin, "%s/chat-stderr.sh", root);
        snprintf(sedir, sizeof sedir, "%s/agent-stderr", root);
        ok(make_script(stderrbin,
                       "#!/bin/sh\nprintf 'oops-stderr\\n' >&2\nexit 3\n") == 0,
           "agent fail: create stderr/exit 3 fake chat");
        setenv("KEPLER_QUEUE_DIR", sedir, 1);
        setenv("KEPLER_CHAT_BIN", stderrbin, 1);
        {
            AgentQueueAgentSpec spec;
            memset(&spec, 0, sizeof spec);
            spec.prompt = "crash";
            long long id = 0, naw = 1800000000LL;
            ok(agent_queue_add_agent(&spec, naw, 1, 5, naw, &id, 0, &out,
                                     &err) == 0,
               "agent fail: queue stderr crash task");
            free(out); free(err); out = err = NULL;
            memset(&st, 0, sizeof st);
            ok(agent_queue_run(naw, 5, 0, &st, &out, &err) == 0 &&
               st.failed == 1,
               "agent fail: non-zero child fails task");
            free(out); free(err); out = err = NULL;
            ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
               has(out, "\"status\":\"failed\"") &&
               has(out, "\"exit_code\":3") &&
               has(out, "\"error\":\"exited with status 3\"") &&
               has(out, "oops-stderr"),
               "agent fail: non-zero child reports status and stderr tail");
            free(out); free(err); out = err = NULL;
        }

        // Retry: first attempt fails with JSON error, second succeeds
        char retrybin[PATH_MAX], rtdir[PATH_MAX], counter[PATH_MAX];
        snprintf(retrybin, sizeof retrybin, "%s/chat-retry.sh", root);
        snprintf(rtdir, sizeof rtdir, "%s/agent-retry", root);
        snprintf(counter, sizeof counter, "%s/agent-retry-count", root);
        unlink(counter);
        snprintf(script, sizeof script,
                 "#!/bin/sh\n"
                 "if [ ! -f '%s' ]; then\n"
                 "  touch '%s'\n"
                 "  printf '%%s\\n' '{\"type\":\"response\",\"answer\":\"\","
                 "\"ptok\":0,\"gtok\":0,\"error\":\"first fail\","
                 "\"exit_code\":1}'\n"
                 "  exit 0\n"
                 "fi\n"
                 "printf '%%s\\n' '{\"type\":\"response\","
                 "\"answer\":\"second ok\",\"ptok\":1,\"gtok\":1,"
                 "\"error\":null,\"exit_code\":0}'\n",
                 counter, counter);
        ok(make_script(retrybin, script) == 0,
           "agent retry: create fail-then-succeed fake chat");
        setenv("KEPLER_QUEUE_DIR", rtdir, 1);
        setenv("KEPLER_CHAT_BIN", retrybin, 1);
        {
            AgentQueueAgentSpec spec;
            memset(&spec, 0, sizeof spec);
            spec.prompt = "retry me";
            long long id = 0, naw = 1800000000LL;
            ok(agent_queue_add_agent(&spec, naw, 2, 5, naw, &id, 0, &out,
                                     &err) == 0,
               "agent retry: queue task with two attempts");
            free(out); free(err); out = err = NULL;
            memset(&st, 0, sizeof st);
            ok(agent_queue_run(naw, 5, 0, &st, &out, &err) == 0 &&
               st.ran == 1 && st.retried == 1 && st.failed == 0 &&
               out && has(out, "retry in 5s"),
               "agent retry: failed attempt is rescheduled with backoff");
            free(out); free(err); out = err = NULL;
            ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
               has(out, "\"status\":\"pending\"") &&
               has(out, "\"attempts\":1,\"max_attempts\":2") &&
               has(out, "\"error\":\"first fail\""),
               "agent retry: stores error and keeps task pending");
            free(out); free(err); out = err = NULL;
            memset(&st, 0, sizeof st);
            ok(agent_queue_run(naw + 10, 5, 0, &st, &out, &err) == 0 &&
               st.ran == 1 && st.succeeded == 1,
               "agent retry: second attempt runs after backoff");
            free(out); free(err); out = err = NULL;
            ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
               has(out, "\"status\":\"done\"") &&
               has(out, "\"attempts\":2,\"max_attempts\":2") &&
               has(out, "\"output\":\"second ok\"") &&
               has(out, "\"error\":\"\""),
               "agent retry: success overwrites error with answer");
            free(out); free(err); out = err = NULL;
        }

        // Child session lineage: deterministic child journal, structured
        // result envelope and compact task_result in the parent journal.
        char lqdir[PATH_MAX], lsess[PATH_MAX], lparent[PATH_MAX];
        char lchildbin[PATH_MAX], lchildlog[PATH_MAX], laddres[PATH_MAX];
        snprintf(lqdir, sizeof lqdir, "%s/agent-lineage", root);
        snprintf(lsess, sizeof lsess, "%s/agent-lineage-sessions", root);
        snprintf(lparent, sizeof lparent, "%s/parent.jsonl", lsess);
        snprintf(lchildbin, sizeof lchildbin, "%s/chat-lineage.sh", root);
        snprintf(lchildlog, sizeof lchildlog, "%s/task-1.jsonl", lsess);
        mkdir(lsess, 0700);
        ok(put_text(lparent,
                    "{\"role\":\"user\",\"content\":\"parent question\","
                    "\"ts\":100}\n") == 0,
           "lineage: create parent journal");
        const char *lineage_script =
            "#!/bin/sh\n"
            "j=''\n"
            "want=0\n"
            "for a in \"$@\"; do\n"
            "  if [ \"$want\" = 1 ]; then j=\"$a\"; want=0; continue; fi\n"
            "  if [ \"$a\" = \"--session-journal\" ]; then want=1; fi\n"
            "done\n"
            "[ -n \"$j\" ] || { echo missing-session-journal >&2; exit 7; }\n"
            "mkdir -p \"$(dirname \"$j\")\"\n"
            "printf '{\"role\":\"user\",\"content\":\"child prompt\","
            "\"ts\":1}\\n' >> \"$j\"\n"
            "printf '{\"role\":\"assistant\",\"content\":\"FULL CHILD LOG\","
            "\"ts\":2}\\n' >> \"$j\"\n"
            "printf '{\"type\":\"response\",\"answer\":\"FULL CHILD LOG\","
            "\"summary\":\"task summary\","
            "\"spoken_answer\":\"short spoken\","
            "\"findings\":[\"f1\"],\"sources\":[\"s1\"],"
            "\"artifacts\":[\"/tmp/a\"],\"open_questions\":[\"q1\"],"
            "\"actions\":[{\"name\":\"read_file\","
            "\"summary\":\"read_file(x)\",\"ok\":true,\"at\":123}],"
            "\"ptok\":1,\"gtok\":1,\"error\":null,"
            "\"exit_code\":0}\\n'\n";
        ok(make_script(lchildbin, lineage_script) == 0,
           "lineage: create fake child chat with journal and envelope");
        setenv("KEPLER_QUEUE_DIR", lqdir, 1);
        setenv("KEPLER_CHAT_BIN", lchildbin, 1);
        setenv("KLLM_CHAT_LOG_DIR", lsess, 1);
        char *ladd[] = { "add", "--agent", "--task-id", "research-1",
                         "--parent-session", "parent", "-p", "research task" };
        ok(RUN(ladd, 0, rc, out, err) == 0 && rc == 0 && out &&
           has(out, "queued task #1"),
           "lineage: CLI queues child task with task id and parent session");
        free(out); free(err); out = err = NULL;
        memset(&st, 0, sizeof st);
        ok(agent_queue_run((long long)time(NULL), 5, 0, &st, &out, &err) == 0 &&
           st.ran == 1 && st.succeeded == 1,
           "lineage: child task runs headless with its own journal");
        free(out); free(err); out = err = NULL;
        char lshowneed[PATH_MAX + 64];
        snprintf(lshowneed, sizeof lshowneed,
                 "\"journal\":\"%s/task-1.jsonl\"", lsess);
        ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
           has(out, "\"task_id\":\"research-1\"") &&
           has(out, "\"parent_session\":\"parent\"") &&
           has(out, lshowneed) &&
           has(out, "\"summary\":\"task summary\"") &&
           has(out, "\"spoken_answer\":\"short spoken\"") &&
           has(out, "\"findings\":[\"f1\"]") &&
           has(out, "\"sources\":[\"s1\"]") &&
           has(out, "\"artifacts\":[\"/tmp/a\"]") &&
           has(out, "\"open_questions\":[\"q1\"]") &&
           has(out, "\"actions\":[{\"name\":\"read_file\","
                    "\"summary\":\"read_file(x)\",\"ok\":true,\"at\":123}]") &&
           has(out, "\"started\":") && has(out, "\"finished\":") &&
           !has(out, "\"started\":0,\"finished\":0"),
           "lineage: task stores lineage, timestamps and result envelope");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_show(1, 0, &out, &err) == 0 && out &&
           has(out, "task id: research-1\n") &&
           has(out, "parent session: parent\n") &&
           has(out, "journal: ") &&
           has(out, "summary: task summary\n") &&
           has(out, "spoken answer: short spoken\n") &&
           has(out, "findings: [\"f1\"]\n") &&
           has(out, "sources: [\"s1\"]\n") &&
           has(out, "artifacts: [\"/tmp/a\"]\n") &&
           has(out, "open questions: [\"q1\"]\n") &&
           has(out, "actions: [{\"name\":\"read_file\""),
           "lineage: human show prints task lineage and result envelope");
        free(out); free(err); out = err = NULL;
        char *lchild = read_file_all(lchildlog, NULL);
        ok(lchild && has(lchild, "child prompt") &&
           has(lchild, "FULL CHILD LOG"),
           "lineage: child journal contains full turn");
        free(lchild);
        char *lpar = read_file_all(lparent, NULL);
        ok(lpar && has(lpar, "parent question") &&
           has(lpar, "\"role\":\"task_result\"") &&
           has(lpar, "\"content\":\"{\\\"type\\\":\\\"task_result\\\"") &&
           has(lpar, "research-1") && has(lpar, "child_session") &&
           has(lpar, "short spoken") &&
           has(lpar, "findings") && has(lpar, "actions") &&
           !has(lpar, "FULL CHILD LOG"),
           "lineage: parent journal gets compact task_result, not child log");
        free(lpar);
        (void)laddres;
        {
            AgentQueueAgentSpec badspec;
            memset(&badspec, 0, sizeof badspec);
            badspec.prompt = "x";
            badspec.task_id = "bad id";
            long long bid = 0, bnow = 1800000000LL;
            char *berr = NULL, *bout = NULL;
            ok(agent_queue_add_agent(&badspec, bnow, 1, 5, bnow, &bid, 0,
                                     &bout, &berr) != 0 && berr &&
               has(berr, "task id must be"),
               "lineage: API rejects invalid task id");
            free(bout); free(berr);
            badspec.task_id = NULL;
            badspec.parent_session = "bad\nparent";
            berr = NULL; bout = NULL;
            ok(agent_queue_add_agent(&badspec, bnow, 1, 5, bnow, &bid, 0,
                                     &bout, &berr) != 0 && berr &&
               has(berr, "parent session must be"),
               "lineage: API rejects control characters in parent session");
            free(bout); free(berr);
        }

        // Timeout per attempt
        char sleepbin[PATH_MAX], slpdir[PATH_MAX];
        snprintf(sleepbin, sizeof sleepbin, "%s/chat-sleep.sh", root);
        snprintf(slpdir, sizeof slpdir, "%s/agent-sleep", root);
        ok(make_script(sleepbin, "#!/bin/sh\nsleep 5\n") == 0,
           "agent timeout: create sleeping fake chat");
        setenv("KEPLER_QUEUE_DIR", slpdir, 1);
        setenv("KEPLER_CHAT_BIN", sleepbin, 1);
        {
            AgentQueueAgentSpec spec;
            memset(&spec, 0, sizeof spec);
            spec.prompt = "too slow";
            long long id = 0, naw = 1800000000LL;
            ok(agent_queue_add_agent(&spec, naw, 1, 1, naw, &id, 0, &out,
                                     &err) == 0,
               "agent timeout: queue task with 1s timeout");
            free(out); free(err); out = err = NULL;
            memset(&st, 0, sizeof st);
            ok(agent_queue_run(naw, 5, 0, &st, &out, &err) == 0 &&
               st.failed == 1 && st.ran == 1,
               "agent timeout: slow task fails on timeout");
            free(out); free(err); out = err = NULL;
            ok(agent_queue_show(1, 1, &out, &err) == 0 && out &&
               has(out, "\"status\":\"failed\"") &&
               has(out, "\"error\":\"timed out after 1s\""),
               "agent timeout: error records per-attempt timeout");
            free(out); free(err); out = err = NULL;
        }
        unsetenv("KEPLER_CHAT_BIN");
    }

    {   // read-only snapshot used by the planner
        char snapdir[PATH_MAX];
        snprintf(snapdir, sizeof snapdir, "%s/snapshot", root);
        setenv("KEPLER_QUEUE_DIR", snapdir, 1);
        long long now = 1800000000LL, id1 = 0, id2 = 0, id3 = 0;
        char *a1[] = { "/bin/echo", "one" };
        char *a2[] = { "/bin/true" };
        char *a3[] = { "/bin/false" };
        ok(agent_queue_add(a1, 2, now + 60, 2, 30, now, &id1, 0, &out,
                           &err) == 0,
           "snapshot: add pending task");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_add(a2, 1, now, 1, 10, now, &id2, 0, &out,
                           &err) == 0,
           "snapshot: add task that will succeed");
        free(out); free(err); out = err = NULL;
        ok(agent_queue_add(a3, 1, now, 1, 10, now, &id3, 0, &out,
                           &err) == 0,
           "snapshot: add task that will fail");
        free(out); free(err); out = err = NULL;
        AgentQueueRunStats st;
        memset(&st, 0, sizeof st);
        ok(agent_queue_run(now, 5, 0, &st, &out, &err) == 0 &&
           st.succeeded == 1 && st.failed == 1,
           "snapshot: run the due queue tasks");
        free(out); free(err); out = err = NULL;
        AgentQueueSnapshot snap;
        memset(&snap, 0, sizeof snap);
        ok(agent_queue_snapshot(now + 1, NULL, &snap, &err) == 0 &&
           snap.ntasks == 3,
           "snapshot: includes every task in the queue");
        free(err); err = NULL;
        int saw_pending = 0, saw_done = 0, saw_failed = 0;
        for (int i = 0; i < snap.ntasks; i++) {
            const AgentQueueTaskInfo *t = &snap.tasks[i];
            if (t->id == 1 && t->label &&
                !strcmp(t->label, "/bin/echo one") && t->status &&
                !strcmp(t->status, "pending") && t->due == now + 60 &&
                t->max_attempts == 2 && t->timeout == 30)
                saw_pending = 1;
            if (t->id == 2 && t->status && !strcmp(t->status, "done") &&
                t->exit_code == 0 && t->error && !strcmp(t->error, ""))
                saw_done = 1;
            if (t->id == 3 && t->status && !strcmp(t->status, "failed") &&
                t->exit_code == 1 && t->error && *t->error)
                saw_failed = 1;
        }
        ok(saw_pending && saw_done && saw_failed,
           "snapshot: copies labels, status, counters and errors");
        agent_queue_snapshot_free(&snap);
        memset(&snap, 0, sizeof snap);
        ok(agent_queue_snapshot(now + 1, "failed", &snap, &err) == 0 &&
           snap.ntasks == 1 && snap.tasks[0].id == 3 &&
           snap.tasks[0].status && !strcmp(snap.tasks[0].status, "failed"),
           "snapshot: filters by task status");
        agent_queue_snapshot_free(&snap);
        memset(&snap, 0, sizeof snap);
        ok(agent_queue_snapshot(now + 1, "bogus", &snap, &err) != 0 && err &&
           has(err, "unknown task status filter"),
           "snapshot: rejects an unknown status filter");
        free(err); err = NULL;
        ok(agent_queue_snapshot(0, NULL, &snap, &err) != 0 && err &&
           has(err, "invalid current time"),
           "snapshot: rejects a non-positive current time");
        free(err); err = NULL;
        ok(agent_queue_snapshot(now + 1, NULL, NULL, &err) != 0 && err &&
           has(err, "invalid snapshot output"),
           "snapshot: rejects a NULL output");
        free(err); err = NULL;
    }

    remove_tree(root);
    printf("test_queue_cli: %s\n", fails ? "FAILED" : "all checks passed");
    return fails ? 1 : 0;
}
