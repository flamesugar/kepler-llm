// agent_check.c — read-only inspection commands for the agent.
//
// check_command lets plan mode ask for git status/log/diff and basic
// filesystem facts without gaining a shell. The command line is split into
// argv (quotes supported, shell operators refused), only allowlisted programs
// and git subcommands run, and git flags that write, fetch or launch external
// diff/textconv programs are rejected. The child gets no stdin, git runs with
// GIT_OPTIONAL_LOCKS=0 and no pager, and output and time are capped.
#include "agent_tools_internal.h"
#include "clocksub.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK_MAX_ARGS   64
#define CHECK_MAX_CMD    2048
#define CHECK_MAX_BYTES  (32 * 1024)
#define CHECK_TIMEOUT_MS 20000

static const char *const g_check_programs[] = {
    "git", "ls", "pwd", "stat", "file", "wc", "du", "df", "uname", "id",
    "readlink"
};

static int in_list(const char *s, const char *const *v, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!strcmp(s, v[i])) return 1;
    return 0;
}

static int is_flag(const char *s) {
    return s && s[0] == '-' && s[1] != 0;
}

// Split a command line into argv in place. Quotes group words (backslash
// escapes the next character inside double quotes). Unquoted shell syntax is
// rejected with a clear message because no shell is involved.
static int split_args(char *s, char **argv, int max_args, char **err) {
    int n = 0;
    char *p = s;
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        if (n >= max_args) {
            *err = kl_asprintf("too many arguments (max %d)", max_args);
            return -1;
        }
        char *out = p;
        argv[n++] = out;
        while (*p && !isspace((unsigned char)*p)) {
            if (*p == '\'' || *p == '"') {
                char q = *p++;
                while (*p && *p != q) {
                    if (q == '"' && *p == '\\' && p[1]) p++;
                    *out++ = *p++;
                }
                if (!*p) {
                    *err = strdup("unterminated quote in command");
                    return -1;
                }
                p++;
            } else {
                if (strchr(";|&<>()`$", *p)) {
                    *err = kl_asprintf("shell operator '%c' is not supported: "
                                       "run one program without pipes or redirection",
                                       *p);
                    return -1;
                }
                *out++ = *p++;
            }
        }
        if (*p) p++;
        *out = 0;
    }
    if (n == 0) {
        *err = strdup("empty command");
        return -1;
    }
    argv[n] = NULL;
    return 0;
}

// Flags any git subcommand must never receive: writing outputs, pager
// exec, textconv/ext-diff drivers.
static int git_arg_forbidden(const char *a) {
    if (!strncmp(a, "--output", 8)) return 1;
    if (strstr(a, "open-files-in-pager")) return 1;
    if (a[0] == '-' && a[1] == 'O') return 1;
    if (!strncmp(a, "--filters", 9)) return 1;
    if (strstr(a, "textconv") && strncmp(a, "--no-", 5)) return 1;
    if (strstr(a, "ext-diff") && strncmp(a, "--no-", 5)) return 1;
    return 0;
}

static int branch_list_flag(const char *a) {
    if (!strcmp(a, "-l") || !strcmp(a, "--list")) return 1;
    if (!strncmp(a, "--contains", 10) || !strncmp(a, "--no-contains", 13) ||
        !strncmp(a, "--merged", 8) || !strncmp(a, "--no-merged", 11) ||
        !strncmp(a, "--points-at", 11))
        return 1;
    if (a[0] == '-' && a[1] && a[1] != '-')
        for (const char *p = a + 1; *p; p++)
            if (*p == 'l') return 1;
    return 0;
}

static int branch_flag_allowed(const char *a) {
    static const char *const exact[] = {
        "-a", "--all", "-r", "--remotes", "-v", "--verbose", "--list", "-l",
        "--show-current", "--contains", "--no-contains", "--merged",
        "--no-merged", "--points-at", "--color", "--no-color", "--column",
        "--no-column", "-i", "--ignore-case", "-q", "--quiet", "--no-abbrev",
        "--omit-empty"
    };
    static const char *const pref[] = {
        "--contains=", "--no-contains=", "--merged=", "--no-merged=",
        "--points-at=", "--sort=", "--format=", "--abbrev="
    };
    if (in_list(a, exact, sizeof exact / sizeof exact[0])) return 1;
    for (size_t i = 0; i < sizeof pref / sizeof pref[0]; i++)
        if (!strncmp(a, pref[i], strlen(pref[i]))) return 1;
    if (a[0] == '-' && a[1] && a[1] != '-') {
        for (const char *p = a + 1; *p; p++)
            if (!strchr("arvliq", *p)) return 0;
        return 1;
    }
    return 0;
}

static int check_git_branch(int argc, char **argv, char **err) {
    int list = 0;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (!is_flag(a)) {
            if (!list) {
                *err = strdup("git branch only lists here; use --list for a "
                              "pattern or --contains/--merged");
                return -1;
            }
            continue;
        }
        if (!branch_flag_allowed(a)) {
            *err = kl_asprintf("git branch flag is not allowed in a read-only "
                               "check: %s", a);
            return -1;
        }
        if (branch_list_flag(a)) list = 1;
    }
    return 0;
}

static int tag_flag_allowed(const char *a, int *list) {
    static const char *const exact[] = {
        "-l", "--list", "-n", "--contains", "--no-contains", "--merged",
        "--no-merged", "--points-at", "--color", "--no-color", "--column",
        "--no-column", "-i", "--ignore-case", "--omit-empty", "--no-abbrev"
    };
    static const char *const pref[] = {
        "--contains=", "--no-contains=", "--merged=", "--no-merged=",
        "--points-at=", "--sort=", "--format=", "--abbrev="
    };
    if (!strcmp(a, "-n") || !strncmp(a, "-n", 2)) {
        for (const char *p = a + 2; *p; p++)
            if (!isdigit((unsigned char)*p)) return 0;
        *list = 1;
        return 1;
    }
    if (in_list(a, exact, sizeof exact / sizeof exact[0])) {
        if (!strcmp(a, "-l") || !strcmp(a, "--list") ||
            !strncmp(a, "--contains", 10) || !strncmp(a, "--no-contains", 13) ||
            !strncmp(a, "--merged", 8) || !strncmp(a, "--no-merged", 11) ||
            !strncmp(a, "--points-at", 11))
            *list = 1;
        return 1;
    }
    for (size_t i = 0; i < sizeof pref / sizeof pref[0]; i++)
        if (!strncmp(a, pref[i], strlen(pref[i]))) {
            if (i < 5) *list = 1;
            return 1;
        }
    if (a[0] == '-' && a[1] && a[1] != '-') {
        for (const char *p = a + 1; *p; p++) {
            if (!strchr("li", *p)) return 0;
            if (*p == 'l') *list = 1;
        }
        return 1;
    }
    return 0;
}

static int check_git_tag(int argc, char **argv, char **err) {
    int list = 0;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (!is_flag(a)) {
            if (!list) {
                *err = strdup("git tag only lists here; use --list/-l for a "
                              "pattern");
                return -1;
            }
            continue;
        }
        if (!tag_flag_allowed(a, &list)) {
            *err = kl_asprintf("git tag flag is not allowed in a read-only "
                               "check: %s", a);
            return -1;
        }
    }
    return 0;
}

static int check_git_remote(int argc, char **argv, char **err) {
    if (argc == 2) return 0;
    const char *a = argv[2];
    if (!strcmp(a, "-v") || !strcmp(a, "--verbose")) {
        if (argc == 3) return 0;
    } else if (!strcmp(a, "show") || !strcmp(a, "get-url")) {
        int pos = 0;
        for (int i = 3; i < argc; i++) {
            if (is_flag(argv[i])) {
                if (strcmp(argv[i], "-n") && strcmp(argv[i], "--all") &&
                    strcmp(argv[i], "--push")) {
                    *err = kl_asprintf("git remote flag is not allowed: %s",
                                       argv[i]);
                    return -1;
                }
            } else pos++;
        }
        if (pos >= 1) return 0;
    }
    *err = strdup("git remote allows only -v, show <name> or get-url <name> "
                  "in check_command");
    return -1;
}

static int check_git_stash(int argc, char **argv, char **err) {
    if (argc >= 3 && !strcmp(argv[2], "list")) {
        if (argc == 3) return 0;
    } else if (argc >= 3 && !strcmp(argv[2], "show")) {
        static const char *const ok[] = {
            "-p", "--patch", "--stat", "--numstat", "--name-only",
            "--name-status", "--no-color", "--color"
        };
        for (int i = 3; i < argc; i++) {
            const char *a = argv[i];
            if (!is_flag(a)) continue;
            if (!in_list(a, ok, sizeof ok / sizeof ok[0])) {
                *err = kl_asprintf("git stash show flag is not allowed: %s", a);
                return -1;
            }
        }
        return 0;
    }
    *err = strdup("git stash allows only list or show in check_command");
    return -1;
}

static int check_git_worktree(int argc, char **argv, char **err) {
    static const char *const ok[] = { "-v", "--verbose", "--porcelain", "-z" };
    if (argc >= 3 && !strcmp(argv[2], "list")) {
        for (int i = 3; i < argc; i++)
            if (!in_list(argv[i], ok, sizeof ok / sizeof ok[0])) {
                *err = kl_asprintf("git worktree list flag is not allowed: %s",
                                   argv[i]);
                return -1;
            }
        return 0;
    }
    *err = strdup("git worktree allows only list in check_command");
    return -1;
}

static int check_git_symbolic_ref(int argc, char **argv, char **err) {
    int pos = 0;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-q") || !strcmp(a, "--quiet") || !strcmp(a, "--short"))
            continue;
        if (is_flag(a)) break;
        pos++;
    }
    if (pos == 1 && argc >= 3) return 0;
    *err = strdup("git symbolic-ref reads one ref (flags -q/--quiet/--short "
                  "only)");
    return -1;
}

static int check_git_args(int argc, char **argv, char **err) {
    static const char *const subs[] = {
        "status", "log", "diff", "show", "branch", "tag", "remote",
        "rev-parse", "rev-list", "describe", "blame", "grep", "shortlog",
        "ls-files", "ls-tree", "cat-file", "for-each-ref", "name-rev",
        "merge-base", "diff-tree", "show-ref", "symbolic-ref", "reflog",
        "stash", "worktree"
    };
    if (argc < 2) {
        *err = strdup("git needs a read-only subcommand (status, log, diff, "
                      "show, branch, tag, remote, ...)");
        return -1;
    }
    const char *sub = argv[1];
    if (!in_list(sub, subs, sizeof subs / sizeof subs[0])) {
        *err = kl_asprintf("git subcommand is not allowed in a read-only "
                           "check: %s", sub);
        return -1;
    }
    for (int i = 2; i < argc; i++)
        if (git_arg_forbidden(argv[i])) {
            *err = kl_asprintf("flag is not allowed in a read-only check: %s",
                               argv[i]);
            return -1;
        }
    if (!strcmp(sub, "branch")) return check_git_branch(argc, argv, err);
    if (!strcmp(sub, "tag")) return check_git_tag(argc, argv, err);
    if (!strcmp(sub, "remote")) return check_git_remote(argc, argv, err);
    if (!strcmp(sub, "stash")) return check_git_stash(argc, argv, err);
    if (!strcmp(sub, "worktree")) return check_git_worktree(argc, argv, err);
    if (!strcmp(sub, "symbolic-ref"))
        return check_git_symbolic_ref(argc, argv, err);
    if (!strcmp(sub, "reflog")) {
        if (argc > 2 && !is_flag(argv[2]) && strcmp(argv[2], "show")) {
            *err = strdup("git reflog allows only show in check_command");
            return -1;
        }
    }
    return 0;
}

static int check_simple_args(const char *prog, int argc, char **argv,
                             char **err) {
    if (!strcmp(prog, "file")) {
        for (int i = 1; i < argc; i++)
            if (!strcmp(argv[i], "-C") || !strcmp(argv[i], "--compile")) {
                *err = strdup("file -C/--compile writes a magic file and is "
                              "not allowed");
                return -1;
            }
    }
    return 0;
}

static int out_add(char **buf, size_t *n, size_t *cap, const char *p,
                   size_t k) {
    if (*n + k + 1 > *cap) {
        size_t nc = *cap ? *cap * 2 : 4096;
        while (nc < *n + k + 1) nc *= 2;
        char *nb = realloc(*buf, nc);
        if (!nb) return -1;
        *buf = nb;
        *cap = nc;
    }
    memcpy(*buf + *n, p, k);
    *n += k;
    (*buf)[*n] = 0;
    return 0;
}

int agent_check_command(const char *command, char **out) {
    if (out) *out = NULL;
    if (!command || !out) return -1;
    const char *s = command;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    size_t len = strlen(s);
    while (len && (s[len - 1] == ' ' || s[len - 1] == '\t' ||
                   s[len - 1] == '\r' || s[len - 1] == '\n'))
        len--;
    if (len == 0) {
        *out = strdup("ERROR: check_command needs a non-empty \"command\".");
        return -1;
    }
    if (len > CHECK_MAX_CMD) {
        *out = kl_asprintf("ERROR: command is too long (%zu bytes, max %d).",
                           len, CHECK_MAX_CMD);
        return -1;
    }
    char buf[CHECK_MAX_CMD + 1];
    memcpy(buf, s, len);
    buf[len] = 0;

    char *argv[CHECK_MAX_ARGS + 1];
    char *err = NULL;
    if (split_args(buf, argv, CHECK_MAX_ARGS, &err) != 0) {
        *out = kl_asprintf("ERROR: %s", err ? err : "bad command");
        free(err);
        return -1;
    }
    int argc = 0;
    while (argv[argc]) argc++;
    if (strchr(argv[0], '/')) {
        *out = kl_asprintf("ERROR: check_command takes a program name, not a "
                           "path: %s", argv[0]);
        return -1;
    }
    if (!in_list(argv[0], g_check_programs,
                 sizeof g_check_programs / sizeof g_check_programs[0])) {
        *out = kl_asprintf("ERROR: %s is not allowed in a read-only check. "
                           "Allowed: git (status, log, diff, show, branch, "
                           "tag, remote, rev-parse, ...), ls, pwd, stat, "
                           "file, wc, du, df, uname, id, readlink.", argv[0]);
        return -1;
    }
    int bad = !strcmp(argv[0], "git")
        ? check_git_args(argc, argv, &err)
        : check_simple_args(argv[0], argc, argv, &err);
    if (bad != 0) {
        *out = kl_asprintf("ERROR: %s", err ? err : "command not allowed");
        free(err);
        return -1;
    }

    // log/diff/show get safe diff flags right after the subcommand so repo
    // or user config cannot launch external diff/textconv programs.
    char *exec_argv[CHECK_MAX_ARGS + 5];
    int k = 0;
    exec_argv[k++] = argv[0];
    if (!strcmp(argv[0], "git") &&
        (!strcmp(argv[1], "log") || !strcmp(argv[1], "diff") ||
         !strcmp(argv[1], "show"))) {
        exec_argv[k++] = argv[1];
        exec_argv[k++] = "--no-ext-diff";
        exec_argv[k++] = "--no-textconv";
        for (int i = 2; i < argc; i++) exec_argv[k++] = argv[i];
    } else {
        for (int i = 1; i < argc; i++) exec_argv[k++] = argv[i];
    }
    exec_argv[k] = NULL;

    fflush(NULL);
    int pfd[2];
    if (pipe(pfd) != 0) {
        *out = kl_asprintf("ERROR: pipe: %s", strerror(errno));
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        *out = kl_asprintf("ERROR: fork: %s", strerror(errno));
        return -1;
    }
    if (pid == 0) {
        setpgid(0, 0);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            if (devnull > STDERR_FILENO) close(devnull);
        }
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]);
        if (pfd[1] > STDERR_FILENO) close(pfd[1]);
        setenv("GIT_OPTIONAL_LOCKS", "0", 1);
        setenv("GIT_PAGER", "cat", 1);
        setenv("PAGER", "cat", 1);
        setenv("GIT_TERMINAL_PROMPT", "0", 1);
        unsetenv("GIT_EXTERNAL_DIFF");
        execvp(exec_argv[0], exec_argv);
        dprintf(STDERR_FILENO, "ERROR: cannot run %s: %s\n", exec_argv[0],
                strerror(errno));
        _exit(127);
    }
    setpgid(pid, pid);
    close(pfd[1]);
    fcntl(pfd[0], F_SETFL, O_NONBLOCK);

    char *ob = NULL;
    size_t on = 0, ocap = 0;
    int truncated = 0, oom = 0;
    long long deadline = kllm_mono_ms() + CHECK_TIMEOUT_MS;
    volatile sig_atomic_t *flag = agent_tools_interrupt_flag();
    int status = 0, exited = 0, timed = 0, intr = 0, rfd = pfd[0];
    while (!exited || rfd >= 0) {
        if (!exited && waitpid(pid, &status, WNOHANG) == pid) exited = 1;
        if (flag && *flag) { intr = 1; break; }
        long long left = deadline - kllm_mono_ms();
        if (left <= 0) { timed = 1; break; }
        if (rfd >= 0) {
            struct pollfd pf = { rfd, POLLIN, 0 };
            int pr = poll(&pf, 1, left > 50 ? 50 : (int)left);
            if (pr < 0 && errno != EINTR) break;
            if (pr > 0 && (pf.revents & (POLLIN | POLLHUP | POLLERR))) {
                for (;;) {
                    char tmp[4096];
                    ssize_t r = read(rfd, tmp, sizeof tmp);
                    if (r > 0) {
                        size_t take = (size_t)r;
                        if (on < CHECK_MAX_BYTES) {
                            if (take > CHECK_MAX_BYTES - on)
                                take = CHECK_MAX_BYTES - on;
                            if (out_add(&ob, &on, &ocap, tmp, take) != 0) {
                                oom = 1;
                                break;
                            }
                        }
                        if (take < (size_t)r) truncated = 1;
                        continue;
                    }
                    if (r == 0) { close(rfd); rfd = -1; break; }
                    if (errno == EINTR) continue;
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    close(rfd);
                    rfd = -1;
                    break;
                }
            }
        } else if (!exited) {
            usleep(5 * 1000);
        }
        if (oom) break;
    }
    if (rfd >= 0) {
        for (;;) {
            char tmp[4096];
            ssize_t r = read(rfd, tmp, sizeof tmp);
            if (r > 0) {
                if (on < CHECK_MAX_BYTES) {
                    size_t take = (size_t)r;
                    if (take > CHECK_MAX_BYTES - on)
                        take = CHECK_MAX_BYTES - on;
                    if (out_add(&ob, &on, &ocap, tmp, take) != 0) {
                        oom = 1;
                        break;
                    }
                    if (take < (size_t)r) truncated = 1;
                } else truncated = 1;
                continue;
            }
            if (r < 0 && errno == EINTR) continue;
            break;
        }
        close(rfd);
        rfd = -1;
    }
    if (timed || intr || oom) {
        kill(-pid, SIGKILL);
        waitpid(pid, &status, 0);
        exited = 1;
    } else if (!exited) {
        if (waitpid(pid, &status, 0) == pid) exited = 1;
    }
    if (oom) {
        free(ob);
        *out = strdup("ERROR: out of memory");
        return -1;
    }
    if (!ob) ob = strdup("");
    if (!ob) {
        *out = strdup("ERROR: out of memory");
        return -1;
    }

    const char *trunc = truncated
        ? "\n[truncated: output capped at 32 KiB]\n" : "";
    char tailbuf[64];
    const char *tail = "";
    if (intr) tail = "\n[interrupted: command killed]\n";
    else if (timed) tail = "\n[timeout: command killed]\n";
    else if (WIFSIGNALED(status)) {
        snprintf(tailbuf, sizeof tailbuf, "\n[exit: signal %d]\n",
                 WTERMSIG(status));
        tail = tailbuf;
    } else if (WIFEXITED(status)) {
        snprintf(tailbuf, sizeof tailbuf, "\n[exit: %d]\n",
                 WEXITSTATUS(status));
        tail = tailbuf;
    } else {
        snprintf(tailbuf, sizeof tailbuf, "\n[exit: unknown]\n");
        tail = tailbuf;
    }
    size_t tn = strlen(trunc), tl = strlen(tail);
    char *res = malloc(on + tn + tl + 1);
    if (!res) {
        free(ob);
        *out = strdup("ERROR: out of memory");
        return -1;
    }
    memcpy(res, ob, on);
    memcpy(res + on, trunc, tn);
    memcpy(res + on + tn, tail, tl);
    res[on + tn + tl] = 0;
    free(ob);
    *out = res;
    int ok = exited && !intr && !timed && WIFEXITED(status) &&
             WEXITSTATUS(status) == 0;
    return ok ? 0 : -1;
}
