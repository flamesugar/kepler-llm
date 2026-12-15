// update_check.c — see include/update_check.h.
#define _DEFAULT_SOURCE
#include "update_check.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define FETCH_TIMEOUT_MS  8000
#define INSTALL_TIMEOUT_MS (5 * 60 * 1000)
#define CAPTURE_MAX       (128 * 1024)

static long long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

// ---- versions -------------------------------------------------------------

typedef struct {
    long num[8];
    int nn;
    int pre;
    char pre_s[80];
} SemVer;

static int semver_parse(const char *s, SemVer *v) {
    if (!s) return -1;
    memset(v, 0, sizeof *v);
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    if (*s == 'v' || *s == 'V') s++;
    if (!isdigit((unsigned char)*s)) return -1;
    while (*s) {
        if (v->nn >= 8 || !isdigit((unsigned char)*s)) return -1;
        errno = 0;
        char *end = NULL;
        long n = strtol(s, &end, 10);
        if (errno || !end || end == s) return -1;
        v->num[v->nn++] = n;
        s = end;
        if (*s == '.') { s++; continue; }
        break;
    }
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    if (!*s) return 0;
    if (*s == '+') return 0;                 // build metadata: ignored
    if (*s != '-') return -1;
    s++;
    v->pre = 1;
    size_t i = 0;
    while (*s && i + 1 < sizeof v->pre_s) {
        if (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') break;
        v->pre_s[i++] = (char)tolower((unsigned char)*s++);
    }
    v->pre_s[i] = 0;
    return 0;
}

int update_version_cmp(const char *a, const char *b) {
    SemVer va, vb;
    int oka = semver_parse(a, &va) == 0;
    int okb = semver_parse(b, &vb) == 0;
    if (!oka || !okb) {
        if (!oka && !okb) return 0;
        return oka ? 1 : -1;
    }
    int n = va.nn > vb.nn ? va.nn : vb.nn;
    for (int i = 0; i < n; i++) {
        long x = i < va.nn ? va.num[i] : 0;
        long y = i < vb.nn ? vb.num[i] : 0;
        if (x != y) return x < y ? -1 : 1;
    }
    // A prerelease is older than the same numeric release.
    if (va.pre != vb.pre) return va.pre ? -1 : 1;
    if (va.pre) {
        int c = strcmp(va.pre_s, vb.pre_s);
        if (c) return c < 0 ? -1 : 1;
    }
    return 0;
}

int update_version_normalize(const char *in, char *out, size_t cap) {
    if (!in || !out || cap < 2) return -1;
    while (*in == ' ' || *in == '\t' || *in == '\r' || *in == '\n') in++;
    if (*in == 'v' || *in == 'V') in++;
    size_t n = strlen(in);
    while (n > 0 && (in[n - 1] == ' ' || in[n - 1] == '\t' ||
                     in[n - 1] == '\r' || in[n - 1] == '\n')) n--;
    if (n == 0 || n >= cap) return -1;
    if (!isdigit((unsigned char)in[0])) return -1;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)in[i];
        if (!(isalnum(c) || c == '.' || c == '-' || c == '_' || c == '+'))
            return -1;
    }
    memcpy(out, in, n);
    out[n] = 0;
    char *plus = strchr(out, '+');
    if (plus) *plus = 0;
    char check[80];
    snprintf(check, sizeof check, "%s", out);
    SemVer sv;
    if (semver_parse(check, &sv) != 0) return -1;
    return 0;
}

// ---- child processes ------------------------------------------------------

static void capture_add(char *out, size_t cap, size_t *used,
                         const char *buf, size_t n) {
    if (!out || cap < 2 || *used >= cap - 1) return;
    size_t take = n;
    if (take > cap - 1 - *used) take = cap - 1 - *used;
    memcpy(out + *used, buf, take);
    *used += take;
}

// After the child has exited, whatever it wrote is already in the pipe. Drain
// all of it (not just the first block) without waiting.
static void capture_drain(int fd, char *out, size_t cap, size_t *used) {
    for (;;) {
        struct pollfd p = { fd, POLLIN, 0 };
        int pr = poll(&p, 1, 0);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) break;
        if (!(p.revents & (POLLIN | POLLHUP | POLLERR))) break;
        char buf[4096];
        ssize_t n = read(fd, buf, sizeof buf);
        if (n > 0) { capture_add(out, cap, used, buf, (size_t)n); continue; }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
}

// Run argv with stdout+stderr captured. Returns child exit status (0 ok), or
// 124 on timeout, 127 when the executable was not found, -1 on spawn error.
static int run_capture(char *const argv[], int timeout_ms,
                       char *out, size_t cap, size_t *outn, int *exited_ok) {
    if (out && cap) out[0] = 0;
    if (outn) *outn = 0;
    if (exited_ok) *exited_ok = 0;
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pfd[0]);
        int nullfd = open("/dev/null", O_RDONLY);
        if (nullfd >= 0) { dup2(nullfd, STDIN_FILENO); close(nullfd); }
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[1]);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(pfd[1]);

    size_t used = 0;
    int fd = pfd[0];
    int status = 0, done = 0, timed_out = 0, io_err = 0;
    long long deadline = now_ms() + timeout_ms;
    while (!done) {
        if (!done) {
            pid_t r = waitpid(pid, &status, WNOHANG);
            if (r == pid) done = 1;
            else if (r < 0 && errno != EINTR) { io_err = 1; break; }
        }
        if (!done) {
            long long left = deadline - now_ms();
            if (left <= 0) { timed_out = 1; break; }
            if (fd >= 0) {
                struct pollfd p = { fd, POLLIN, 0 };
                int pr = poll(&p, 1, (int)(left > 100 ? 100 : left));
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    io_err = 1;
                    break;
                }
                if (pr > 0 && (p.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) {
                    char buf[4096];
                    ssize_t n = read(fd, buf, sizeof buf);
                    if (n > 0) {
                        capture_add(out, cap, &used, buf, (size_t)n);
                    } else if (n == 0) {
                        close(fd);
                        fd = -1;
                    } else if (errno != EINTR && errno != EAGAIN &&
                               errno != EWOULDBLOCK) {
                        close(fd);
                        fd = -1;
                    }
                }
            } else {
                struct timespec ts = { 0, 10 * 1000 * 1000 };
                nanosleep(&ts, NULL);
            }
        } else if (fd >= 0) {
            capture_drain(fd, out, cap, &used);
            close(fd);
            fd = -1;
        }
    }
    if (timed_out || io_err) {
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
        if (fd >= 0) close(fd);
        if (out && cap) out[used] = 0;
        if (outn) *outn = used;
        return timed_out ? 124 : -1;
    }
    if (fd >= 0) close(fd);
    if (out && cap) out[used] = 0;
    if (outn) *outn = used;
    if (WIFEXITED(status)) {
        int rc = WEXITSTATUS(status);
        if (exited_ok && rc == 0) *exited_ok = 1;
        return rc;
    }
    return -1;
}

static int fetch_url_raw(const char *url, char *body, size_t cap,
                         char *err, size_t errcap) {
    const char *ver = getenv("KEPLER_VERSION");
    char ua[80];
    snprintf(ua, sizeof ua, "kepler-llm/%s", ver && *ver ? ver : "0");
    char curl_hdr[96];
    snprintf(curl_hdr, sizeof curl_hdr, "User-Agent: %s", ua);

    char *curl_argv[] = {
        "curl", "-fsSL", "--connect-timeout", "3", "--max-time", "6",
        "-A", ua, (char *)url, NULL
    };
    int rc = run_capture(curl_argv, FETCH_TIMEOUT_MS, body, cap, NULL, NULL);
    if (rc != 0) {
        char *wget_argv[] = {
            "wget", "-q", "-T", "5", "-t", "1", "-O", "-",
            "--header", curl_hdr, (char *)url, NULL
        };
        rc = run_capture(wget_argv, FETCH_TIMEOUT_MS, body, cap, NULL, NULL);
    }
    if (rc != 0) {
        if (err && errcap)
            snprintf(err, errcap, "%s",
                     rc == 127 ? "curl/wget not installed"
                               : rc == 124 ? "network timeout" : "network request failed");
        return -1;
    }
    return 0;
}

static int capture_fetch_url(const char *url, char *out, size_t cap,
                             char *err, size_t errcap) {
    char body[CAPTURE_MAX];
    if (fetch_url_raw(url, body, sizeof body, err, errcap) != 0) return -1;
    if (update_check_parse(body, out, cap) != 0) {
        if (err && errcap) snprintf(err, errcap, "cannot parse the latest release");
        return -1;
    }
    return 0;
}

// ---- latest release -------------------------------------------------------

int update_check_parse(const char *body, char *out, size_t cap) {
    if (!body || !out || cap < 2) return -1;
    const char *p = strstr(body, "\"tag_name\"");
    if (p) {
        p = strchr(p + 10, ':');
        if (p) p = strchr(p, '"');
        if (p) {
            p++;
            const char *e = strchr(p, '"');
            if (e) {
                size_t n = (size_t)(e - p);
                char tmp[128];
                if (n >= sizeof tmp) n = sizeof tmp - 1;
                memcpy(tmp, p, n);
                tmp[n] = 0;
                if (update_version_normalize(tmp, out, cap) == 0) return 0;
            }
        }
    }
    const char *tag = "/releases/tag/";
    p = strstr(body, tag);
    if (p) {
        p += strlen(tag);
        size_t n = 0;
        while (p[n] && (isalnum((unsigned char)p[n]) || p[n] == '.' ||
                        p[n] == '-' || p[n] == '_') && n < 127)
            n++;
        char tmp[128];
        memcpy(tmp, p, n);
        tmp[n] = 0;
        if (update_version_normalize(tmp, out, cap) == 0) return 0;
    }
    return -1;
}

int update_check_fetch(char *out, size_t cap, char *err, size_t errcap) {
    const char *url = getenv("KEPLER_UPDATE_URL");
    if (!url || !*url)
        url = "https://github.com/" UPDATE_CHECK_REPO "/releases.atom";
    return capture_fetch_url(url, out, cap, err, errcap);
}

static void *check_worker(void *arg) {
    UpdateCheck *uc = arg;
    char latest[64] = "", err[128] = "";
    if (update_check_fetch(latest, sizeof latest, err, sizeof err) == 0 &&
        update_version_cmp(latest, uc->current) > 0) {
        pthread_mutex_lock(&uc->mtx);
        snprintf(uc->latest, sizeof uc->latest, "%s", latest);
        pthread_mutex_unlock(&uc->mtx);
        if (uc->notify) uc->notify(uc->ctx, latest);
    }
    return NULL;
}

int update_check_start(UpdateCheck *uc, const char *current,
                       UpdateCheckNotify notify, void *ctx) {
    if (!uc) return -1;
    memset(uc, 0, sizeof *uc);
    if (pthread_mutex_init(&uc->mtx, NULL) != 0) return -1;
    uc->inited = 1;
    const char *off = getenv("KLLM_UPDATE_CHECK");
    if (off && (!strcmp(off, "0") || !strcmp(off, "off") ||
                !strcmp(off, "no") || !strcmp(off, "false")))
        return 1;
    snprintf(uc->current, sizeof uc->current, "%s", current ? current : "0");
    uc->notify = notify;
    uc->ctx = ctx;
    if (pthread_create(&uc->thr, NULL, check_worker, uc) != 0) return -1;
    uc->started = 1;
    return 0;
}

void update_check_stop(UpdateCheck *uc) {
    if (!uc || !uc->inited) return;
    if (uc->started) {
        pthread_join(uc->thr, NULL);
        uc->started = 0;
    }
    pthread_mutex_destroy(&uc->mtx);
    uc->inited = 0;
}

int update_check_target(UpdateCheck *uc, char *out, size_t cap) {
    if (!uc || !uc->inited || !out || cap == 0) return 0;
    int found = 0;
    pthread_mutex_lock(&uc->mtx);
    if (uc->latest[0]) {
        snprintf(out, cap, "%s", uc->latest);
        found = 1;
    }
    pthread_mutex_unlock(&uc->mtx);
    return found;
}

// ---- installer ------------------------------------------------------------

static int detect_prefix(char *out, size_t cap) {
    const char *env = getenv("KEPLER_PREFIX");
    if (env && *env) {
        snprintf(out, cap, "%s", env);
        return 0;
    }
    char exe[4096] = "";
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = 0;
        const char *suf = "/lib/kepler-llm/bin/";
        char *p = strstr(exe, suf);
        if (p) {
            *p = 0;
            snprintf(out, cap, "%s", exe[0] ? exe : "/");
            return 0;
        }
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            char *base = strrchr(exe, '/');
            if (base && !strcmp(base + 1, "bin")) {
                *base = 0;
                snprintf(out, cap, "%s", exe[0] ? exe : "/");
                return 0;
            }
        }
    }
    const char *home = getenv("HOME");
    if (!home || !*home) home = ".";
    snprintf(out, cap, "%s/.local", home);
    return 0;
}

static int write_file(const char *path, const char *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int bad = fwrite(data, 1, len, f) != len;
    if (fclose(f)) bad = 1;
    return bad ? -1 : 0;
}

int update_install(const char *version, char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    char norm[64];
    if (update_version_normalize(version, norm, sizeof norm) != 0) {
        if (err && errcap) snprintf(err, errcap, "bad version");
        return -1;
    }
    char tag[72];
    snprintf(tag, sizeof tag, "v%s", norm);

    char prefix[2048];
    detect_prefix(prefix, sizeof prefix);

    char tmp[] = "/tmp/kepler-update-XXXXXX";
    if (!mkdtemp(tmp)) {
        if (err && errcap) snprintf(err, errcap, "cannot create a temporary directory");
        return -1;
    }
    char script[2300];
    snprintf(script, sizeof script, "%s/install.sh", tmp);
    char url[512];
    snprintf(url, sizeof url,
             "https://raw.githubusercontent.com/" UPDATE_CHECK_REPO "/%s/install.sh",
             tag);

    char body[CAPTURE_MAX];
    int rc = fetch_url_raw(url, body, sizeof body, err, errcap);
    if (rc != 0 || write_file(script, body, strlen(body)) != 0) {
        if (rc == 0 && err && errcap)
            snprintf(err, errcap, "cannot write the installer");
        unlink(script);
        rmdir(tmp);
        return -1;
    }

    // Run the release's installer as a child with the release tag and the
    // detected prefix. Output is captured so a failure can be explained.
    int pfd[2];
    if (pipe(pfd) != 0) {
        unlink(script);
        rmdir(tmp);
        if (err && errcap) snprintf(err, errcap, "cannot create a pipe");
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]); close(pfd[1]);
        unlink(script); rmdir(tmp);
        if (err && errcap) snprintf(err, errcap, "cannot start the installer");
        return -1;
    }
    if (pid == 0) {
        close(pfd[0]);
        int nullfd = open("/dev/null", O_RDONLY);
        if (nullfd >= 0) { dup2(nullfd, STDIN_FILENO); close(nullfd); }
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[1]);
        setenv("KEPLER_VERSION", tag, 1);
        setenv("KEPLER_REF", tag, 1);
        setenv("KEPLER_PREBUILT", "1", 1);
        setenv("PREFIX", prefix, 1);
        unsetenv("KEPLER_TARBALL");
        char *argv[] = { "sh", script, NULL };
        execvp(argv[0], argv);
        _exit(127);
    }
    close(pfd[1]);

    char out[CAPTURE_MAX];
    size_t used = 0;
    int status = 0, done = 0, timed_out = 0, io_err = 0;
    int fd = pfd[0];
    long long deadline = now_ms() + INSTALL_TIMEOUT_MS;
    while (!done) {
        if (!done) {
            pid_t r = waitpid(pid, &status, WNOHANG);
            if (r == pid) done = 1;
            else if (r < 0 && errno != EINTR) { io_err = 1; break; }
        }
        if (!done) {
            long long left = deadline - now_ms();
            if (left <= 0) { timed_out = 1; break; }
            struct pollfd p = { fd, POLLIN, 0 };
            int pr = poll(&p, 1, (int)(left > 100 ? 100 : left));
            if (pr < 0) {
                if (errno == EINTR) continue;
                io_err = 1;
                break;
            }
            if (pr > 0 && (p.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) {
                char buf[4096];
                ssize_t n = read(fd, buf, sizeof buf);
                if (n > 0) {
                    capture_add(out, sizeof out, &used, buf, (size_t)n);
                } else if (n == 0) {
                    close(fd);
                    fd = -1;
                } else if (errno != EINTR && errno != EAGAIN &&
                           errno != EWOULDBLOCK) {
                    close(fd);
                    fd = -1;
                }
            }
        } else if (fd >= 0) {
            capture_drain(fd, out, sizeof out, &used);
            close(fd);
            fd = -1;
        }
    }
    if (fd >= 0) close(fd);
    if (timed_out || io_err) {
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
    }
    out[used] = 0;
    int ok = !timed_out && !io_err && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (!ok && err && errcap) {
        char *last = out;
        for (char *p = out; *p; p++)
            if (*p == '\n' && p[1]) last = p + 1;
        size_t l = strlen(last);
        while (l > 0 && (last[l - 1] == '\n' || last[l - 1] == '\r')) last[--l] = 0;
        snprintf(err, errcap, "%s", timed_out ? "installer timed out"
                                              : io_err ? "installer I/O failed"
                                              : l ? last : "installer failed");
    }
    unlink(script);
    rmdir(tmp);
    return ok ? 0 : -1;
}
