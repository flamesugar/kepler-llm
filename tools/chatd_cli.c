// chatd_cli.c — `kepler chatd` (start/stop/restart/status/ask/speak/voice)
// and the `kepler ask` alias. Talks newline-delimited JSON to the AF_UNIX
// control socket of `chat --daemon`; start/restart exec the sibling `chat`
// binary either in the foreground or detached with a log next to the socket.
#define _POSIX_C_SOURCE 200809L
#include "chatd_cli.h"
#include "chatd_proto.h"
#include "kepler_internal.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define CHATD_ASK_TIMEOUT_MS 600000

static void chatd_cli_err(const char *prog, int json, const char *fmt, ...) {
    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    if (json) {
        fputs("{\"ok\":false,\"error\":\"", stdout);
        kl_json_fput(stdout, msg);
        fputs("\"}\n", stdout);
        fflush(stdout);
    } else {
        fprintf(stderr, "%s: %s\n", prog, msg);
    }
}

static int chatd_thread_sleep_ms(long ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {}
    return 0;
}

static int chatd_parse_positive_int(const char *s, long *out) {
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v <= 0 || v > INT_MAX) return -1;
    *out = v;
    return 0;
}

static int chatd_call(const char *sock, const char *req, int timeout_ms,
                      char **reply, const char *prog, int json) {
    if (reply) *reply = NULL;
    char err[512] = "";
    if (chatd_client_call(sock, req, timeout_ms, reply, err, sizeof err) != 0) {
        chatd_cli_err(prog, json, "%s", err[0] ? err : "chatd request failed");
        return -1;
    }
    return 0;
}

static int chatd_reply_ok(const char *reply) {
    return chatd_reply_bool(reply, "ok", 0);
}

// Open the lock file and try to take the daemon lock without blocking.
// Returns 1 when the lock is free (or the file could not be checked).
static int chatd_lock_free(const char *sock) {
    char lp[PATH_MAX];
    if (snprintf(lp, sizeof lp, "%s.lock", sock) >= (int)sizeof lp) return 1;
    int fd = open(lp, O_RDWR | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT ? 1 : 1;
    if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
        flock(fd, LOCK_UN);
        close(fd);
        return 1;
    }
    close(fd);
    return errno == EWOULDBLOCK || errno == EAGAIN ? 0 : 1;
}

// Stop the daemon owning `sock` (if any) and wait until its socket and lock
// have been released. 0 = stopped or was not running, -1 = error.
static int chatd_stop_daemon(const char *sock, int *was_running,
                             long long *stopped_pid, char *err, size_t errcap) {
    if (was_running) *was_running = 0;
    if (stopped_pid) *stopped_pid = 0;
    if (err && errcap) err[0] = 0;
    char *ping = chatd_req_simple("ping");
    if (!ping) {
        if (err && errcap) snprintf(err, errcap, "out of memory");
        return -1;
    }
    char *reply = NULL;
    char cerr[512] = "";
    int rc = chatd_client_call(sock, ping, 500, &reply, cerr, sizeof cerr);
    free(ping);
    if (rc != 0) {
        // Not reachable: nothing to stop.
        return 0;
    }
    int ok = chatd_reply_ok(reply);
    long long pid = chatd_reply_ll(reply, "pid", 0);
    free(reply);
    if (!ok || pid <= 1 || pid == (long long)getpid()) {
        if (err && errcap) snprintf(err, errcap, "chatd returned an invalid ping reply");
        return -1;
    }
    if (was_running) *was_running = 1;
    if (stopped_pid) *stopped_pid = pid;
    // Prefer the graceful protocol shutdown; fall back to SIGTERM if an old
    // daemon does not know the op or the socket raced away.
    char *sd = chatd_req_simple("shutdown");
    char *sreply = NULL;
    int graceful = sd && chatd_client_call(sock, sd, 1000, &sreply, NULL, 0) == 0 &&
                   chatd_reply_ok(sreply);
    free(sd);
    free(sreply);
    if (!graceful && kill((pid_t)pid, SIGTERM) != 0 && errno != ESRCH) {
        if (err && errcap)
            snprintf(err, errcap, "cannot signal chatd pid %lld: %s", pid,
                     strerror(errno));
        return -1;
    }
    // The daemon closes its listener early, joins the voice/turn threads,
    // unlinks the socket and only then releases the lock file.
    for (int i = 0; i < 400; i++) {
        struct stat st;
        int sock_gone = stat(sock, &st) != 0 && errno == ENOENT;
        if (sock_gone && chatd_lock_free(sock)) return 0;
        char *req = chatd_req_simple("ping");
        if (!req) {
            chatd_thread_sleep_ms(50);
            continue;
        }
        char *pr = NULL;
        int prc = chatd_client_call(sock, req, 100, &pr, NULL, 0);
        free(req);
        if (pr) free(pr);
        if (prc != 0 && access(sock, F_OK) != 0 && chatd_lock_free(sock))
            return 0;
        chatd_thread_sleep_ms(50);
    }
    if (err && errcap) snprintf(err, errcap, "timed out waiting for chatd to stop");
    return -1;
}

// ---- start / restart ------------------------------------------------------

typedef struct {
    int fg, voice;
    int ctx_set;
    long ctx;
    const char *model, *socket_arg, *journal, *mode, *wake_word;
} ChatdStartOpts;

static void chatd_start_help(FILE *f) {
    fputs("usage: kepler chatd start [options]\n"
          "       kepler chatd restart [options]\n"
          "  --foreground, -f   run in this terminal instead of detaching\n"
          "  --voice            enable hands-free microphone capture\n"
          "  --wake-word WORD   wake word for hands-free capture\n"
          "  --model, -m MODEL  model path or cloud://NAME (default: config)\n"
          "  --ctx N            context window size\n"
          "  --mode MODE        chat | agent | plan\n"
          "  --socket PATH      control socket (default: $KEPLER_CHATD_SOCKET,\n"
          "                     $XDG_RUNTIME_DIR/kepler/chatd.sock)\n"
          "  --journal FILE     persistent JSONL journal (default:\n"
          "                     <session dir>/chatd.jsonl)\n",
          f);
}

static int chatd_parse_start(int argc, char **argv, ChatdStartOpts *o,
                             const char *prog, int json) {
    memset(o, 0, sizeof *o);
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--foreground") || !strcmp(a, "-f")) o->fg = 1;
        else if (!strcmp(a, "--voice")) o->voice = 1;
        else if (!strcmp(a, "--json")) continue;
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            chatd_start_help(stdout);
            return 1;
        } else if (!strcmp(a, "--model") || !strcmp(a, "-m")) {
            if (++i >= argc || !*argv[i]) {
                chatd_cli_err(prog, json, "%s needs a model", a);
                return -1;
            }
            o->model = argv[i];
        } else if (!strcmp(a, "--ctx")) {
            if (++i >= argc || chatd_parse_positive_int(argv[i], &o->ctx) != 0) {
                chatd_cli_err(prog, json, "--ctx needs a positive integer");
                return -1;
            }
            o->ctx_set = 1;
        } else if (!strcmp(a, "--socket")) {
            if (++i >= argc || !*argv[i] || strlen(argv[i]) >= PATH_MAX) {
                chatd_cli_err(prog, json, "--socket needs a path");
                return -1;
            }
            o->socket_arg = argv[i];
        } else if (!strcmp(a, "--journal")) {
            if (++i >= argc || !*argv[i] || strlen(argv[i]) >= PATH_MAX) {
                chatd_cli_err(prog, json, "--journal needs a path");
                return -1;
            }
            o->journal = argv[i];
        } else if (!strcmp(a, "--mode")) {
            if (++i >= argc ||
                (strcmp(argv[i], "chat") && strcmp(argv[i], "agent") &&
                 strcmp(argv[i], "plan"))) {
                chatd_cli_err(prog, json, "--mode must be chat, agent or plan");
                return -1;
            }
            o->mode = argv[i];
        } else if (!strcmp(a, "--wake-word")) {
            if (++i >= argc || !*argv[i] || strlen(argv[i]) >= 128) {
                chatd_cli_err(prog, json, "--wake-word needs a short word");
                return -1;
            }
            o->wake_word = argv[i];
        } else {
            chatd_cli_err(prog, json, "unknown option %s", a);
            return -1;
        }
    }
    return 0;
}

static void chatd_tail_log(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return; }
    long n = ftell(f);
    if (n < 0) n = 0;
    long start = n > 4096 ? n - 4096 : 0;
    if (fseek(f, start, SEEK_SET) != 0) { fclose(f); return; }
    char buf[4097];
    size_t r = fread(buf, 1, 4096, f);
    fclose(f);
    if (!r) return;
    buf[r] = 0;
    fputs("---- chatd log ----\n", stderr);
    fputs(buf, stderr);
    if (buf[r - 1] != '\n') fputc('\n', stderr);
    fputs("-------------------\n", stderr);
}

static int chatd_mkdir_parent(const char *file) {
    char dir[PATH_MAX];
    if (snprintf(dir, sizeof dir, "%s", file ? file : "") >= (int)sizeof dir)
        return -1;
    char *slash = strrchr(dir, '/');
    if (!slash || slash == dir) return 0;
    *slash = 0;
    for (char *p = dir + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(dir, 0700) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int chatd_start_run(KeplerConfig *c, const ChatdStartOpts *o,
                           const char *prog, int json) {
    char sock[PATH_MAX];
    if (chatd_default_socket(o->socket_arg, sock, sizeof sock) != 0) {
        chatd_cli_err(prog, json, "socket path is too long");
        return 1;
    }
    char binpath[PATH_MAX];
    kepler_sibling_bin("chat", binpath, sizeof binpath);

    char *model_resolved = NULL;
    if (o->model && *o->model) {
        if (strstr(o->model, "://")) model_resolved = strdup(o->model);
        else model_resolved = kepler_resolve_model(c, o->model, 0);
        if (!model_resolved) {
            chatd_cli_err(prog, json, "cannot resolve model %s", o->model);
            return 1;
        }
    }

    // Already running: idempotent start.
    {
        char *ping = chatd_req_simple("ping");
        char *reply = NULL;
        char err[256] = "";
        if (ping && chatd_client_call(sock, ping, 500, &reply, err, sizeof err) == 0 &&
            chatd_reply_ok(reply)) {
            long long pid = chatd_reply_ll(reply, "pid", 0);
            if (json) {
                fputs("{\"ok\":true,\"started\":false,\"already_running\":true,\"pid\":", stdout);
                printf("%lld,\"socket\":\"", pid);
                kl_json_fput(stdout, sock);
                fputs("\"}\n", stdout);
            } else {
                printf("chatd already running (pid %lld) on %s\n", pid, sock);
            }
            free(ping);
            free(reply);
            free(model_resolved);
            return 0;
        }
        free(ping);
        free(reply);
    }

    char ctx_buf[32];
    if (o->ctx_set) snprintf(ctx_buf, sizeof ctx_buf, "%ld", o->ctx);

    char *args[32];
    int na = 0;
    args[na++] = binpath;
    args[na++] = "--daemon";
    args[na++] = "--socket";
    args[na++] = sock;
    if (model_resolved) {
        args[na++] = "--model";
        args[na++] = model_resolved;
    }
    if (o->ctx_set) {
        args[na++] = "--ctx";
        args[na++] = ctx_buf;
    }
    if (o->mode) {
        args[na++] = "--mode";
        args[na++] = (char *)o->mode;
    }
    if (o->journal) {
        args[na++] = "--session-journal";
        args[na++] = (char *)o->journal;
    }
    if (o->voice) args[na++] = "--hands-free";
    if (o->wake_word) {
        args[na++] = "--wake-word";
        args[na++] = (char *)o->wake_word;
    }
    args[na] = NULL;

    if (o->fg) {
        execv(binpath, args);
        chatd_cli_err(prog, json, "cannot run %s: %s", binpath, strerror(errno));
        free(model_resolved);
        return 1;
    }

    char log_path[PATH_MAX];
    if (snprintf(log_path, sizeof log_path, "%s.log", sock) >=
        (int)sizeof log_path) {
        chatd_cli_err(prog, json, "socket path is too long for the log file");
        free(model_resolved);
        return 1;
    }
    if (chatd_mkdir_parent(log_path) != 0) {
        chatd_cli_err(prog, json, "cannot create log directory for %s: %s",
                      log_path, strerror(errno));
        free(model_resolved);
        return 1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        chatd_cli_err(prog, json, "fork: %s", strerror(errno));
        free(model_resolved);
        return 1;
    }
    if (pid == 0) {
        setsid();
        int nullfd = open("/dev/null", O_RDONLY);
        if (nullfd >= 0) {
            dup2(nullfd, STDIN_FILENO);
            if (nullfd > 2) close(nullfd);
        }
        int logfd = open(log_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (logfd < 0)
            logfd = open("/dev/null", O_WRONLY | O_CLOEXEC);
        if (logfd >= 0) {
            dup2(logfd, STDOUT_FILENO);
            dup2(logfd, STDERR_FILENO);
            if (logfd > 2) close(logfd);
        }
        execv(binpath, args);
        _exit(127);
    }

    int started = 0, exited = 0, status = 0;
    long long server_pid = 0;
    char *ping = chatd_req_simple("ping");
    for (int i = 0; i < 600; i++) {
        char *reply = NULL;
        char err[256] = "";
        if (ping && chatd_client_call(sock, ping, 200, &reply, err, sizeof err) == 0 &&
            chatd_reply_ok(reply)) {
            server_pid = chatd_reply_ll(reply, "pid", 0);
            started = 1;
            free(reply);
            break;
        }
        free(reply);
        pid_t w = waitpid(pid, &status, WNOHANG);
        if (w == pid) { exited = 1; break; }
        chatd_thread_sleep_ms(100);
    }
    free(ping);
    if (!started) {
        if (!exited) kill(pid, SIGTERM);
        if (!exited) waitpid(pid, &status, 0);
        if (json) {
            chatd_cli_err(prog, 1, "chatd failed to start (log: %s)", log_path);
        } else {
            chatd_cli_err(prog, 0, "chatd failed to start%s (log: %s)",
                          exited ? "" : " (timeout)", log_path);
        }
        chatd_tail_log(log_path);
        free(model_resolved);
        return 1;
    }
    if (json) {
        fputs("{\"ok\":true,\"started\":true,\"pid\":", stdout);
        printf("%lld,\"socket\":\"", server_pid);
        kl_json_fput(stdout, sock);
        fputs("\",\"log\":\"", stdout);
        kl_json_fput(stdout, log_path);
        fputs("\"}\n", stdout);
    } else {
        printf("chatd started  pid=%lld  socket=%s\n", server_pid, sock);
        printf("log: %s\n", log_path);
        printf("stop: kepler chatd stop\n");
    }
    free(model_resolved);
    return 0;
}

static int chatd_start_cmd(KeplerConfig *c, int argc, char **argv,
                           const char *prog, int json) {
    ChatdStartOpts o;
    int pr = chatd_parse_start(argc, argv, &o, prog, json);
    if (pr == 1) return 0;
    if (pr < 0) return 1;
    return chatd_start_run(c, &o, prog, json);
}

static int chatd_restart_cmd(KeplerConfig *c, int argc, char **argv,
                             const char *prog, int json) {
    ChatdStartOpts o;
    int pr = chatd_parse_start(argc, argv, &o, prog, json);
    if (pr == 1) return 0;
    if (pr < 0) return 1;
    char sock[PATH_MAX];
    if (chatd_default_socket(o.socket_arg, sock, sizeof sock) != 0) {
        chatd_cli_err(prog, json, "socket path is too long");
        return 1;
    }
    int was = 0;
    long long pid = 0;
    char err[512] = "";
    if (chatd_stop_daemon(sock, &was, &pid, err, sizeof err) != 0) {
        chatd_cli_err(prog, json, "%s", err[0] ? err : "cannot stop chatd");
        return 1;
    }
    return chatd_start_run(c, &o, prog, json);
}

// ---- status / ping / stop / speak / voice ---------------------------------

static int chatd_status_cmd(int argc, char **argv, int json) {
    const char *sock_arg = NULL;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--socket")) {
            if (++i >= argc) {
                chatd_cli_err("kepler chatd", json, "--socket needs a path");
                return 1;
            }
            sock_arg = argv[i];
        } else if (!strcmp(argv[i], "--json")) {
            json = 1;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            fputs("usage: kepler chatd status [--socket PATH] [--json]\n", stdout);
            return 0;
        } else {
            chatd_cli_err("kepler chatd", json, "unknown option %s", argv[i]);
            return 1;
        }
    }
    char sock[PATH_MAX];
    if (chatd_default_socket(sock_arg, sock, sizeof sock) != 0) {
        chatd_cli_err("kepler chatd", json, "socket path is too long");
        return 1;
    }
    char *req = chatd_req_simple("status");
    if (!req) {
        chatd_cli_err("kepler chatd", json, "out of memory");
        return 1;
    }
    char *reply = NULL;
    if (chatd_call(sock, req, 3000, &reply, "kepler chatd", json) != 0) {
        free(req);
        return 1;
    }
    free(req);
    int ok = chatd_reply_ok(reply);
    if (json) {
        puts(reply);
        free(reply);
        return ok ? 0 : 1;
    }
    if (!ok) {
        char *e = chatd_reply_str(reply, "error");
        chatd_cli_err("kepler chatd", 0, "%s", e ? e : "status failed");
        free(e);
        free(reply);
        return 1;
    }
    long long pid = chatd_reply_ll(reply, "pid", 0);
    long long ctx = chatd_reply_ll(reply, "ctx", 0);
    long long queue = chatd_reply_ll(reply, "queue", 0);
    long long uptime = chatd_reply_ll(reply, "uptime_ms", 0);
    long long requests = chatd_reply_ll(reply, "requests", 0);
    long long turns = chatd_reply_ll(reply, "turns", 0);
    int ready = chatd_reply_bool(reply, "ready", 0);
    int busy = chatd_reply_bool(reply, "busy", 0);
    int voice = chatd_reply_bool(reply, "voice", 0);
    int listening = chatd_reply_bool(reply, "listening", 0);
    int speak_busy = chatd_reply_bool(reply, "speak_busy", 0);
    char *model = chatd_reply_str(reply, "model");
    char *mode = chatd_reply_str(reply, "mode");
    char *journal = chatd_reply_str(reply, "journal");
    char *wake = chatd_reply_str(reply, "wake_word");
    char *last_error = chatd_reply_str(reply, "last_error");

    printf("chatd: pid %lld on %s\n", pid, sock);
    printf("model: %s (ctx %lld)\n", model ? model : "", ctx);
    printf("mode: %s  ready: %s  busy: %s  queue: %lld\n",
           mode ? mode : "", ready ? "yes" : "no", busy ? "yes" : "no", queue);
    printf("journal: %s\n", journal ? journal : "");
    printf("voice: %s  listening: %s  wake_word: \"%s\"\n",
           voice ? "on" : "off", listening ? "yes" : "no", wake ? wake : "");
    printf("speech_busy: %s  uptime_ms: %lld  requests: %lld  turns: %lld\n",
           speak_busy ? "yes" : "no", uptime, requests, turns);
    printf("last_error: %s\n", last_error ? last_error : "");
    free(model);
    free(mode);
    free(journal);
    free(wake);
    free(last_error);
    free(reply);
    return 0;
}

static int chatd_ping_cmd(int argc, char **argv, int json) {
    const char *sock_arg = NULL;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--socket")) {
            if (++i >= argc) {
                chatd_cli_err("kepler chatd", json, "--socket needs a path");
                return 1;
            }
            sock_arg = argv[i];
        } else if (!strcmp(argv[i], "--json")) {
            json = 1;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            fputs("usage: kepler chatd ping [--socket PATH] [--json]\n", stdout);
            return 0;
        } else {
            chatd_cli_err("kepler chatd", json, "unknown option %s", argv[i]);
            return 1;
        }
    }
    char sock[PATH_MAX];
    if (chatd_default_socket(sock_arg, sock, sizeof sock) != 0) {
        chatd_cli_err("kepler chatd", json, "socket path is too long");
        return 1;
    }
    char *req = chatd_req_simple("ping");
    if (!req) {
        chatd_cli_err("kepler chatd", json, "out of memory");
        return 1;
    }
    char *reply = NULL;
    if (chatd_call(sock, req, 1500, &reply, "kepler chatd", json) != 0) {
        free(req);
        return 1;
    }
    free(req);
    int ok = chatd_reply_ok(reply);
    if (json) {
        puts(reply);
    } else if (ok) {
        printf("chatd: pong (pid %lld, protocol %lld)\n",
               chatd_reply_ll(reply, "pid", 0),
               chatd_reply_ll(reply, "version", 0));
    } else {
        char *e = chatd_reply_str(reply, "error");
        chatd_cli_err("kepler chatd", 0, "%s", e ? e : "ping failed");
        free(e);
    }
    free(reply);
    return ok ? 0 : 1;
}

static int chatd_stop_cmd(int argc, char **argv, int json) {
    const char *sock_arg = NULL;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--socket")) {
            if (++i >= argc) {
                chatd_cli_err("kepler chatd", json, "--socket needs a path");
                return 1;
            }
            sock_arg = argv[i];
        } else if (!strcmp(argv[i], "--json")) {
            json = 1;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            fputs("usage: kepler chatd stop [--socket PATH] [--json]\n", stdout);
            return 0;
        } else {
            chatd_cli_err("kepler chatd", json, "unknown option %s", argv[i]);
            return 1;
        }
    }
    char sock[PATH_MAX];
    if (chatd_default_socket(sock_arg, sock, sizeof sock) != 0) {
        chatd_cli_err("kepler chatd", json, "socket path is too long");
        return 1;
    }
    int was = 0;
    long long pid = 0;
    char err[512] = "";
    if (chatd_stop_daemon(sock, &was, &pid, err, sizeof err) != 0) {
        chatd_cli_err("kepler chatd", json, "%s", err[0] ? err : "cannot stop chatd");
        return 1;
    }
    if (json) {
        printf("{\"ok\":true,\"stopped\":%s,\"was_running\":%s,\"running\":false,"
               "\"pid\":%lld,\"socket\":\"",
               was ? "true" : "false", was ? "true" : "false", pid);
        kl_json_fput(stdout, sock);
        fputs("\"}\n", stdout);
    } else if (was) {
        printf("chatd stopped (pid %lld)\n", pid);
    } else {
        printf("chatd: not running (%s)\n", sock);
    }
    return 0;
}

static int chatd_join_text(int argc, char **argv, int start, const char **sock_out,
                           int *json, char **text_out, const char *prog,
                           const char *usage_line) {
    KlBuf b = {0};
    int literal = 0;
    for (int i = start; i < argc; i++) {
        const char *a = argv[i];
        if (!literal && !strcmp(a, "--")) { literal = 1; continue; }
        if (!literal && !strcmp(a, "--socket")) {
            if (++i >= argc) {
                chatd_cli_err(prog, *json, "--socket needs a path");
                kl_buf_free(&b);
                return -1;
            }
            *sock_out = argv[i];
            continue;
        }
        if (!literal && !strcmp(a, "--json")) { *json = 1; continue; }
        if (!literal && (!strcmp(a, "--help") || !strcmp(a, "-h"))) {
            fputs(usage_line, stdout);
            kl_buf_free(&b);
            return 1;
        }
        if (!literal && a[0] == '-') {
            chatd_cli_err(prog, *json, "unknown option %s", a);
            kl_buf_free(&b);
            return -1;
        }
        if (b.n && kl_buf_s(&b, " ")) {
            kl_buf_free(&b);
            return -1;
        }
        if (kl_buf_s(&b, a)) {
            kl_buf_free(&b);
            return -1;
        }
    }
    if (!b.p || !b.n) {
        kl_buf_free(&b);
        return 2;
    }
    *text_out = b.p;
    return 0;
}

static int chatd_speak_cmd(int argc, char **argv, int json) {
    const char *sock_arg = NULL;
    char *text = NULL;
    int rc = chatd_join_text(argc, argv, 0, &sock_arg, &json, &text,
                             "kepler chatd", "usage: kepler chatd speak [--socket PATH] TEXT...\n");
    if (rc == 1) return 0;
    if (rc != 0) {
        if (rc == 2) chatd_cli_err("kepler chatd", json, "speak needs text");
        return 1;
    }
    char sock[PATH_MAX];
    if (chatd_default_socket(sock_arg, sock, sizeof sock) != 0) {
        chatd_cli_err("kepler chatd", json, "socket path is too long");
        free(text);
        return 1;
    }
    char *req = chatd_req_speak(text);
    free(text);
    if (!req) {
        chatd_cli_err("kepler chatd", json, "out of memory");
        return 1;
    }
    char *reply = NULL;
    if (chatd_call(sock, req, 10000, &reply, "kepler chatd", json) != 0) {
        free(req);
        return 1;
    }
    free(req);
    int ok = chatd_reply_ok(reply);
    if (json) puts(reply);
    else if (ok) printf("speaking\n");
    else {
        char *e = chatd_reply_str(reply, "error");
        chatd_cli_err("kepler chatd", 0, "%s", e ? e : "speak failed");
        free(e);
    }
    free(reply);
    return ok ? 0 : 1;
}

static int chatd_voice_cmd(int argc, char **argv, int json) {
    const char *sock_arg = NULL;
    const char *wake_arg = NULL;
    const char *state = NULL;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--socket")) {
            if (++i >= argc) {
                chatd_cli_err("kepler chatd", json, "--socket needs a path");
                return 1;
            }
            sock_arg = argv[i];
        } else if (!strcmp(a, "--wake-word")) {
            if (++i >= argc || !*argv[i]) {
                chatd_cli_err("kepler chatd", json, "--wake-word needs a word");
                return 1;
            }
            wake_arg = argv[i];
        } else if (!strcmp(a, "--json")) {
            json = 1;
        } else if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            fputs("usage: kepler chatd voice on|off [--wake-word WORD] "
                  "[--socket PATH] [--json]\n", stdout);
            return 0;
        } else if (!strcmp(a, "on") || !strcmp(a, "enable") || !strcmp(a, "1") ||
                   !strcmp(a, "true") || !strcmp(a, "off") ||
                   !strcmp(a, "disable") || !strcmp(a, "0") ||
                   !strcmp(a, "false")) {
            if (state) {
                chatd_cli_err("kepler chatd", json, "voice takes one on|off argument");
                return 1;
            }
            state = a;
        } else {
            chatd_cli_err("kepler chatd", json, "unknown voice option %s", a);
            return 1;
        }
    }
    if (!state) {
        chatd_cli_err("kepler chatd", json, "voice needs on or off");
        return 1;
    }
    int enable = !strcmp(state, "on") || !strcmp(state, "enable") ||
                 !strcmp(state, "1") || !strcmp(state, "true");
    char sock[PATH_MAX];
    if (chatd_default_socket(sock_arg, sock, sizeof sock) != 0) {
        chatd_cli_err("kepler chatd", json, "socket path is too long");
        return 1;
    }
    char *req = chatd_req_voice(enable, wake_arg);
    if (!req) {
        chatd_cli_err("kepler chatd", json, "out of memory");
        return 1;
    }
    char *reply = NULL;
    if (chatd_call(sock, req, 10000, &reply, "kepler chatd", json) != 0) {
        free(req);
        return 1;
    }
    free(req);
    int ok = chatd_reply_ok(reply);
    if (json) puts(reply);
    else if (ok) {
        if (enable) {
            char *w = chatd_reply_str(reply, "wake_word");
            if (w && *w) printf("voice on (wake word: %s)\n", w);
            else printf("voice on\n");
            free(w);
        } else {
            printf("voice off\n");
        }
    } else {
        char *e = chatd_reply_str(reply, "error");
        chatd_cli_err("kepler chatd", 0, "%s", e ? e : "voice failed");
        free(e);
    }
    free(reply);
    return ok ? 0 : 1;
}

// ---- ask ------------------------------------------------------------------

static int chatd_ask_run(const char *prog, int argc, char **argv, int json) {
    const char *sock_arg = NULL, *mode = NULL;
    int max_steps = -1, speak = -1;
    long timeout_ms = CHATD_ASK_TIMEOUT_MS;
    KlBuf text = {0};
    int literal = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!literal && !strcmp(a, "--")) { literal = 1; continue; }
        if (!literal && !strcmp(a, "--socket")) {
            if (++i >= argc) {
                chatd_cli_err(prog, json, "--socket needs a path");
                return 1;
            }
            sock_arg = argv[i];
        } else if (!literal && !strcmp(a, "--mode")) {
            if (++i >= argc ||
                (strcmp(argv[i], "chat") && strcmp(argv[i], "agent") &&
                 strcmp(argv[i], "plan"))) {
                chatd_cli_err(prog, json, "--mode must be chat, agent or plan");
                return 1;
            }
            mode = argv[i];
        } else if (!literal && !strcmp(a, "--max-steps")) {
            long v = 0;
            if (++i >= argc || chatd_parse_positive_int(argv[i], &v) != 0 ||
                v > 100000) {
                chatd_cli_err(prog, json, "--max-steps needs a positive integer");
                return 1;
            }
            max_steps = (int)v;
        } else if (!literal && !strcmp(a, "--speak")) {
            speak = 1;
        } else if (!literal && !strcmp(a, "--no-speak")) {
            speak = 0;
        } else if (!literal && !strcmp(a, "--timeout")) {
            long sec = 0;
            if (++i >= argc || chatd_parse_positive_int(argv[i], &sec) != 0) {
                chatd_cli_err(prog, json, "--timeout needs a positive number of seconds");
                return 1;
            }
            timeout_ms = sec > INT_MAX / 1000 ? INT_MAX : sec * 1000;
        } else if (!literal && !strcmp(a, "--json")) {
            json = 1;
        } else if (!literal && (!strcmp(a, "--help") || !strcmp(a, "-h"))) {
            printf("usage: %s [--socket PATH] [--mode chat|agent|plan] "
                   "[--max-steps N] [--speak|--no-speak] [--timeout SEC] "
                   "[--json] TEXT...\n", prog);
            return 0;
        } else if (!literal && a[0] == '-') {
            chatd_cli_err(prog, json, "unknown option %s", a);
            return 1;
        } else {
            if (text.n && kl_buf_s(&text, " ")) {
                kl_buf_free(&text);
                chatd_cli_err(prog, json, "out of memory");
                return 1;
            }
            if (kl_buf_s(&text, a)) {
                kl_buf_free(&text);
                chatd_cli_err(prog, json, "out of memory");
                return 1;
            }
        }
    }
    if (!text.n && !isatty(STDIN_FILENO)) {
        char buf[4096];
        size_t got;
        while ((got = fread(buf, 1, sizeof buf, stdin)) > 0) {
            if (text.n + got > 512 * 1024) {
                kl_buf_free(&text);
                chatd_cli_err(prog, json, "input text is too long");
                return 1;
            }
            if (kl_buf_add(&text, buf, got)) {
                kl_buf_free(&text);
                chatd_cli_err(prog, json, "out of memory");
                return 1;
            }
        }
        while (text.n && (text.p[text.n - 1] == '\n' || text.p[text.n - 1] == '\r'))
            text.p[--text.n] = 0;
    }
    if (!text.n) {
        kl_buf_free(&text);
        chatd_cli_err(prog, json, "ask needs text");
        return 1;
    }
    if (strlen(text.p) > 512 * 1024) {
        kl_buf_free(&text);
        chatd_cli_err(prog, json, "text too long");
        return 1;
    }
    char sock[PATH_MAX];
    if (chatd_default_socket(sock_arg, sock, sizeof sock) != 0) {
        kl_buf_free(&text);
        chatd_cli_err(prog, json, "socket path is too long");
        return 1;
    }
    char *req = chatd_req_ask(text.p, mode, max_steps, speak);
    kl_buf_free(&text);
    if (!req) {
        chatd_cli_err(prog, json, "out of memory");
        return 1;
    }
    char *reply = NULL;
    if (chatd_call(sock, req, (int)timeout_ms, &reply, prog, json) != 0) {
        free(req);
        return 1;
    }
    free(req);
    int ok = chatd_reply_ok(reply);
    if (json) {
        puts(reply);
        free(reply);
        return ok ? 0 : 1;
    }
    if (!ok) {
        char *e = chatd_reply_str(reply, "error");
        chatd_cli_err(prog, 0, "%s", e ? e : "ask failed");
        free(e);
        free(reply);
        return 1;
    }
    char *ans = chatd_reply_str(reply, "answer");
    if (!ans) ans = strdup("");
    if (ans) {
        fputs(ans, stdout);
        size_t n = strlen(ans);
        if (!n || ans[n - 1] != '\n') fputc('\n', stdout);
        free(ans);
    }
    free(reply);
    return 0;
}

int kepler_ask_cmd(KeplerConfig *c, int argc, char **argv, int json) {
    (void)c;
    return chatd_ask_run("kepler ask", argc, argv, json);
}

static void chatd_help(FILE *f) {
    fputs("usage: kepler chatd <command> [options]\n"
          "  start     start the persistent voice-agent service\n"
          "  stop      stop it (SIGTERM, waits for clean socket/lock removal)\n"
          "  restart   stop (if running) and start again\n"
          "  status    show pid/model/mode/journal/queue/voice state\n"
          "  ping      check whether the control socket answers\n"
          "  ask       send one prompt and wait for the answer\n"
          "  speak     queue text for TTS\n"
          "  voice     on|off [--wake-word WORD]\n"
          "\n"
          "Alias: kepler ask ... is the same as kepler chatd ask ...\n"
          "Global --json prints machine-readable responses.\n\n"
          "start/restart options:\n"
          "  --foreground, -f   stay in the terminal\n"
          "  --voice            enable hands-free capture\n"
          "  --wake-word WORD   wake word for hands-free capture\n"
          "  --model, -m MODEL  model path or cloud://NAME\n"
          "  --ctx N            context window\n"
          "  --mode MODE        chat | agent | plan\n"
          "  --socket PATH      control socket path\n"
          "  --journal FILE     persistent JSONL journal\n",
          f);
}

int chatd_cli_cmd(KeplerConfig *c, int argc, char **argv, int json) {
    if (argc <= 0 || !argv[0] || !argv[0][0]) return chatd_status_cmd(0, NULL, json);
    const char *sub = argv[0];
    if (!strcmp(sub, "help") || !strcmp(sub, "--help") || !strcmp(sub, "-h")) {
        chatd_help(stdout);
        return 0;
    }
    if (!strcmp(sub, "start")) return chatd_start_cmd(c, argc - 1, argv + 1, "kepler chatd", json);
    if (!strcmp(sub, "restart")) return chatd_restart_cmd(c, argc - 1, argv + 1, "kepler chatd", json);
    if (!strcmp(sub, "stop")) return chatd_stop_cmd(argc - 1, argv + 1, json);
    if (!strcmp(sub, "status") || !strcmp(sub, "st")) return chatd_status_cmd(argc - 1, argv + 1, json);
    if (!strcmp(sub, "ping")) return chatd_ping_cmd(argc - 1, argv + 1, json);
    if (!strcmp(sub, "ask")) return chatd_ask_run("kepler chatd ask", argc - 1, argv + 1, json);
    if (!strcmp(sub, "speak") || !strcmp(sub, "say")) return chatd_speak_cmd(argc - 1, argv + 1, json);
    if (!strcmp(sub, "voice")) return chatd_voice_cmd(argc - 1, argv + 1, json);
    if (sub[0] == '-') {
        chatd_cli_err("kepler chatd", json, "unknown option %s", sub);
        return 1;
    }
    chatd_cli_err("kepler chatd", json, "unknown command %s", sub);
    return 1;
}
