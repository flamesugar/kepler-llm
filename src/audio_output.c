// audio_output.c — see include/audio_output.h.
//
// Playback follows audio_capture: a child process owns the audio device and
// the engine owns a pipe. That keeps the build free of ALSA/PipeWire headers
// and works on plain ALSA, PulseAudio and PipeWire desktops alike.
#include "audio_output.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

struct AudioOutput {
    pid_t pid;
    int fd;
    int rate;
    int channels;
    long frames;
};

static char g_err[256];

static void set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
}

const char *audio_output_error(void) { return g_err; }

static int have_exe(const char *name) {
    const char *path = getenv("PATH");
    if (!path) return 0;
    char buf[4096];
    const char *p = path;
    while (*p) {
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

// Raw-PCM stdin for every backend, so the engine writes the same bytes
// regardless of the desktop.
static void exec_backend(int rate, int channels) {
    char rs[32], cs[32];
    snprintf(rs, sizeof rs, "%d", rate);
    snprintf(cs, sizeof cs, "%d", channels);
    const char *cmd = getenv("AUDIO_OUT_CMD");
    if (cmd && *cmd) {
        execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }
    if (have_exe("pw-play")) {
        char rr[40], cc[40];
        snprintf(rr, sizeof rr, "--rate=%d", rate);
        snprintf(cc, sizeof cc, "--channels=%d", channels);
        // --raw is not optional: pw-play delegates stdin to libsndfile and
        // refuses a bare PCM pipe with "Format not recognised". Without it
        // the child dies at once and the engine writes into a closed pipe,
        // so the answer is synthesized but never heard.
        execlp("pw-play", "pw-play", "--raw", rr, cc, "--format=s16", "-",
               (char *)NULL);
    }
    if (have_exe("pacat")) {
        char rr[40], cc[40];
        snprintf(rr, sizeof rr, "--rate=%s", rs);
        snprintf(cc, sizeof cc, "--channels=%s", cs);
        execlp("pacat", "pacat", "--format=s16le", rr, cc, "--raw",
               (char *)NULL);
    }
    if (have_exe("aplay")) {
        execlp("aplay", "aplay", "-q", "-t", "raw", "-f", "S16_LE",
               "-r", rs, "-c", cs, (char *)NULL);
    }
    _exit(127);
}

AudioOutput *audio_output_open(int rate, int channels) {
    if (rate <= 0) rate = 16000;
    if (channels <= 0) channels = 1;
    if (channels > 8) {
        set_err("unsupported channel count %d", channels);
        return NULL;
    }
    int fds[2];
    if (pipe(fds)) {
        set_err("pipe: %s", strerror(errno));
        return NULL;
    }
    pid_t pid = fork();
    if (pid < 0) {
        set_err("fork: %s", strerror(errno));
        close(fds[0]);
        close(fds[1]);
        return NULL;
    }
    if (pid == 0) {
        setpgid(0, 0);
        close(fds[1]);
        dup2(fds[0], STDIN_FILENO);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) {
            dup2(dn, STDERR_FILENO);
            close(dn);
        }
        close(fds[0]);
        exec_backend(rate, channels);
        _exit(127);
    }
    setpgid(pid, pid);
    close(fds[0]);
    AudioOutput *out = calloc(1, sizeof *out);
    if (!out) {
        close(fds[1]);
        kill(-pid, SIGKILL);
        waitpid(pid, NULL, 0);
        set_err("out of memory");
        return NULL;
    }
    out->pid = pid;
    out->fd = fds[1];
    out->rate = rate;
    out->channels = channels;
    // A missing backend (or a dead sound server) exits at once. Wait a few
    // milliseconds so open() reports it instead of the first write().
    struct timespec ts = {0, 20 * 1000 * 1000};
    nanosleep(&ts, NULL);
    int st = 0;
    if (waitpid(pid, &st, WNOHANG) == pid) {
        out->pid = 0;
        if (close(out->fd)) { /* nothing to do */ }
        out->fd = -1;
        set_err("no audio output backend (install pipewire-utils, pulseaudio-utils or alsa-utils)");
        free(out);
        return NULL;
    }
    g_err[0] = 0;
    return out;
}

// SIGPIPE must not kill the engine when the backend goes away mid-stream.
// Block it around the write and consume a pending one instead.
static int write_all(AudioOutput *out, const void *buf, size_t n) {
    sigset_t block, old;
    sigemptyset(&block);
    sigaddset(&block, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &block, &old);
    const char *p = buf;
    int rc = 0;
    while (n) {
        ssize_t w = write(out->fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (errno == EPIPE) {
                struct timespec zero = {0, 0};
                while (sigtimedwait(&block, NULL, &zero) < 0 && errno == EINTR)
                    ;
                set_err("audio backend closed the stream");
            } else {
                set_err("audio write: %s", strerror(errno));
            }
            rc = -1;
            break;
        }
        p += w;
        n -= (size_t)w;
    }
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    return rc;
}

int audio_output_write(AudioOutput *out, const short *pcm, int frames) {
    if (!out || out->fd < 0 || !pcm || frames <= 0) return -1;
    size_t bytes = (size_t)frames * (size_t)out->channels * sizeof(short);
    if (write_all(out, pcm, bytes)) return -1;
    out->frames += frames;
    return 0;
}

long audio_output_written(const AudioOutput *out) {
    return out ? out->frames : 0;
}

void audio_output_close(AudioOutput *out) {
    if (!out) return;
    if (out->fd >= 0) {
        close(out->fd);          // EOF lets the backend play its buffer
        out->fd = -1;
    }
    if (out->pid > 0) {
        // Give the backend time to drain; a low-latency stream exits at once,
        // a buffered one may take a moment. Never wait forever.
        int st = 0;
        int reaped = 0;
        for (int i = 0; i < 200; i++) {
            if (waitpid(out->pid, &st, WNOHANG) == out->pid) {
                reaped = 1;
                break;
            }
            struct timespec ts = {0, 10 * 1000 * 1000};
            nanosleep(&ts, NULL);
        }
        if (!reaped) {
            kill(-out->pid, SIGTERM);
            for (int i = 0; i < 20; i++) {
                if (waitpid(out->pid, &st, WNOHANG) == out->pid) {
                    reaped = 1;
                    break;
                }
                struct timespec ts = {0, 5 * 1000 * 1000};
                nanosleep(&ts, NULL);
            }
            if (!reaped) {
                kill(-out->pid, SIGKILL);
                waitpid(out->pid, &st, 0);
            }
        }
    }
    free(out);
}
