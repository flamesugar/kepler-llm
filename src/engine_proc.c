// engine_proc.c — local worker lifecycle on top of engine_client.
#include "engine_proc.h"
#include "engine_rpc.h"

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}

static int ping_once(EngineClient *c, int timeout_ms, char *err, size_t errcap) {
    int fd = engine_client_fd(c);
    if (fd < 0) {
        set_err(err, errcap, "engine_proc: worker connection is closed");
        return -1;
    }
    struct timeval tv = {
        .tv_sec = timeout_ms / 1000,
        .tv_usec = (timeout_ms % 1000) * 1000,
    };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    int rc = engine_client_ping(c, err, errcap);
    struct timeval zero = { 0, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &zero, sizeof zero);
    return rc;
}

EngineProc *engine_proc_spawn(const char *worker_exe, int ready_timeout_ms,
                              char *err, size_t errcap) {
    return engine_proc_spawn_dev(worker_exe, -1, ready_timeout_ms, err, errcap);
}

EngineProc *engine_proc_spawn_dev(const char *worker_exe, int device,
                                  int ready_timeout_ms,
                                  char *err, size_t errcap) {
    return engine_proc_spawn_cfg(worker_exe, device, NULL, NULL,
                                 ready_timeout_ms, err, errcap);
}

EngineProc *engine_proc_spawn_cfg(const char *worker_exe, int device,
                                  const char *devices, const char *split,
                                  int ready_timeout_ms,
                                  char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (!worker_exe || !*worker_exe) {
        set_err(err, errcap, "engine_proc: worker path is empty");
        return NULL;
    }
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) {
        if (err && errcap)
            snprintf(err, errcap, "engine_proc: socketpair: %s", strerror(errno));
        return NULL;
    }
    pid_t pid = fork();
    if (pid < 0) {
        if (err && errcap)
            snprintf(err, errcap, "engine_proc: fork: %s", strerror(errno));
        close(sv[0]);
        close(sv[1]);
        return NULL;
    }
    if (pid == 0) {
        close(sv[0]);
        // The worker serves on fd 3; dup2 makes that independent of whether
        // the socketpair happened to occupy 3 already.
        if (sv[1] != 3) {
            if (dup2(sv[1], 3) < 0) _exit(127);
            close(sv[1]);
        }
        signal(SIGPIPE, SIG_IGN);
        // Placement is owned by the supervisor: never let a stray parent
        // KLLM_DEVICES/KLLM_SPLIT leak into a plain replica, and never let a
        // parent KLLM_DEVICE pin a layer-split group to one card.
        unsetenv("KLLM_DEVICES");
        unsetenv("KLLM_SPLIT");
        if (devices && *devices) {
            unsetenv("KLLM_DEVICE");
            setenv("KLLM_DEVICES", devices, 1);
            if (split && *split) setenv("KLLM_SPLIT", split, 1);
        } else if (device >= 0) {
            char devarg[16];
            snprintf(devarg, sizeof devarg, "%d", device);
            setenv("KLLM_DEVICE", devarg, 1);
        }
        char fdarg[16];
        snprintf(fdarg, sizeof fdarg, "%d", 3);
        char *const argv[] = { (char *)worker_exe, (char *)"--fd", fdarg, NULL };
        execv(worker_exe, argv);
        _exit(127);
    }
    close(sv[1]);
    EngineClient *c = engine_client_new(sv[0]);
    if (!c) {
        close(sv[0]);
        kill(pid, SIGKILL);
        int st = 0;
        waitpid(pid, &st, 0);
        set_err(err, errcap, "engine_proc: out of memory");
        return NULL;
    }
    if (ping_once(c, ready_timeout_ms > 0 ? ready_timeout_ms : 5000,
                  err, errcap)) {
        engine_client_close(c);
        kill(pid, SIGKILL);
        int st = 0;
        waitpid(pid, &st, 0);
        return NULL;
    }
    EngineProc *p = calloc(1, sizeof *p);
    if (!p) {
        engine_client_close(c);
        kill(pid, SIGKILL);
        int st = 0;
        waitpid(pid, &st, 0);
        set_err(err, errcap, "engine_proc: out of memory");
        return NULL;
    }
    p->pid = pid;
    p->client = c;
    return p;
}

int engine_proc_stop(EngineProc *p, int grace_ms) {
    if (!p) return -1;
    if (p->client) {
        engine_client_close(p->client);
        p->client = NULL;
    }
    if (p->pid <= 0) return 0;
    if (grace_ms < 0) grace_ms = 0;
    int waited = 0;
    int st = 0;
    for (;;) {
        pid_t r = waitpid(p->pid, &st, WNOHANG);
        if (r == p->pid) { p->pid = 0; return 0; }
        if (r < 0) {
            p->pid = 0;
            return -1;
        }
        if (waited >= grace_ms) break;
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 10 * 1000 * 1000 };
        nanosleep(&ts, NULL);
        waited += 10;
    }
    kill(p->pid, SIGTERM);
    for (int i = 0; i < 100; i++) {
        pid_t r = waitpid(p->pid, &st, WNOHANG);
        if (r == p->pid) { p->pid = 0; return 0; }
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 10 * 1000 * 1000 };
        nanosleep(&ts, NULL);
    }
    kill(p->pid, SIGKILL);
    if (waitpid(p->pid, &st, 0) == p->pid) { p->pid = 0; return 0; }
    p->pid = 0;
    return -1;
}

void engine_proc_free(EngineProc *p) {
    if (!p) return;
    if (p->client) engine_client_close(p->client);
    free(p);
}
