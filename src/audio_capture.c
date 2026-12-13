// audio_capture.c — see include/audio_capture.h.
#include "audio_capture.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

struct AudioCapture {
    pid_t pid;
    int fd;
    int rate;
};

static char g_err[256];

static void set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
}

const char *audio_error(void) { return g_err; }

static int have_exe(const char *name) {
    const char *path = getenv("PATH");
    if (!path) return 0;
    char buf[4096];
    const char *p = path;
    while (*p) {
        const char *c = strchr(p, ':');
        size_t n = c ? (size_t)(c - p) : strlen(p);
        if (n + strlen(name) + 2 < sizeof buf) {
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

static pid_t spawn_capture(int rate, int *out_fd) {
    int fds[2];
    if (pipe(fds)) { set_err("pipe: %s", strerror(errno)); return -1; }
    pid_t pid = fork();
    if (pid < 0) { set_err("fork: %s", strerror(errno)); close(fds[0]); close(fds[1]); return -1; }
    if (pid == 0) {
        setpgid(0, 0);
        close(fds[0]);
        dup2(fds[1], STDOUT_FILENO);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) { dup2(dn, STDERR_FILENO); close(dn); }
        close(fds[1]);
        char rbuf[32];
        snprintf(rbuf, sizeof rbuf, "%d", rate);
        if (have_exe("arecord")) {
            execlp("arecord", "arecord", "-q", "-f", "S16_LE", "-r", rbuf,
                   "-c", "1", "-t", "raw", (char *)NULL);
        } else if (have_exe("parec")) {
            execlp("parec", "parec", "--format=s16le", "--rate", rbuf,
                   "--channels", "1", "--raw", (char *)NULL);
        }
        _exit(127);
    }
    setpgid(pid, pid);
    close(fds[1]);
    *out_fd = fds[0];
    return pid;
}

AudioCapture *audio_capture_open(int rate) {
    if (rate <= 0) rate = 16000;
    int fd = -1;
    pid_t pid = spawn_capture(rate, &fd);
    if (pid < 0) return NULL;
    // Wait briefly for the child to fail (missing backend); a live capture
    // keeps producing data.
    AudioCapture *cap = calloc(1, sizeof *cap);
    if (!cap) { close(fd); kill(-pid, SIGKILL); waitpid(pid, NULL, 0); return NULL; }
    cap->pid = pid;
    cap->fd = fd;
    cap->rate = rate;
    return cap;
}

void audio_capture_close(AudioCapture *cap) {
    if (!cap) return;
    if (cap->fd >= 0) close(cap->fd);
    if (cap->pid > 0) {
        kill(-cap->pid, SIGTERM);
        int st;
        if (waitpid(cap->pid, &st, WNOHANG) == 0) {
            usleep(100 * 1000);
            if (waitpid(cap->pid, &st, WNOHANG) == 0) {
                kill(-cap->pid, SIGKILL);
                waitpid(cap->pid, &st, 0);
            }
        }
    }
    free(cap);
}

int audio_capture_read(AudioCapture *cap, short *buf, int frames, int timeout_ms) {
    if (!cap || cap->fd < 0 || frames <= 0) return -1;
    size_t want = (size_t)frames * sizeof(short);
    size_t got = 0;
    while (got < want) {
        struct pollfd pfd = { cap->fd, POLLIN, 0 };
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr == 0) return (int)(got / sizeof(short));
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            return got ? (int)(got / sizeof(short)) : -1;
        }
        ssize_t r = read(cap->fd, (char *)buf + got, want - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return got ? (int)(got / sizeof(short)) : -1;
        got += (size_t)r;
    }
    return (int)(got / sizeof(short));
}

static double block_rms(const short *pcm, int n) {
    if (n <= 0) return 0.0;
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)pcm[i] * pcm[i];
    return sqrt(s / n);
}

void vad_defaults(VadParams *v) {
    v->noise = 40.0;
    v->mult = 3.0;
    v->abs_floor = 180.0;
    v->hang_ms = 700;
    v->min_speech_ms = 150;
}

int vad_block(VadParams *v, const short *buf, int n, double *rms_out) {
    double rms = block_rms(buf, n);
    if (rms_out) *rms_out = rms;
    double thr = v->noise * v->mult;
    if (thr < v->abs_floor) thr = v->abs_floor;
    if (rms < thr) {
        // Quiet block: track the floor slowly so a noisy room raises it.
        v->noise = 0.95 * v->noise + 0.05 * rms;
        return 0;
    }
    return 1;
}

int audio_vad_bounds(const short *pcm, int n, int rate,
                     int min_speech_ms, int *start, int *end) {
    if (!pcm || n <= 0 || rate <= 0) { if (start) *start = 0; if (end) *end = 0; return 0; }
    int frame = rate / 50;             // 20 ms
    if (frame < 1) frame = 1;
    double rms[4096];
    int nf = 0;
    for (int i = 0; i + frame <= n && nf < (int)(sizeof rms / sizeof rms[0]); i += frame)
        rms[nf++] = block_rms(pcm + i, frame);
    if (!nf) return 0;
    // Noise floor: the 10th percentile of frame energies.
    double sorted[4096];
    memcpy(sorted, rms, sizeof(double) * (size_t)nf);
    for (int i = 1; i < nf; i++) {
        double x = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > x) { sorted[j + 1] = sorted[j]; j--; }
        sorted[j + 1] = x;
    }
    double noise = sorted[nf / 10];
    double thr = noise * 3.0;
    if (thr < 180.0) thr = 180.0;
    int first = -1, last = -1;
    for (int i = 0; i < nf; i++)
        if (rms[i] > thr) { if (first < 0) first = i; last = i; }
    if (first < 0) { if (start) *start = 0; if (end) *end = 0; return 0; }
    if (start) *start = first * frame;
    if (end) *end = (last + 1) * frame < n ? (last + 1) * frame : n;
    int min_n = rate * min_speech_ms / 1000;
    return (*end - *start) >= min_n;
}

int audio_record_until_silence(AudioCapture *cap, int rate, int max_ms,
                               int hang_ms, AudioClip *out) {
    if (!cap || !out) return -1;
    out->pcm = NULL;
    out->n = 0;
    out->rate = rate;
    int frame = rate / 50;             // 20 ms
    if (frame < 1) frame = 1;
    int max_frames = max_ms > 0 ? rate * max_ms / 1000 : rate * 30;
    short *buf = malloc(sizeof(short) * (size_t)max_frames);
    if (!buf) { set_err("out of memory"); return -1; }
    VadParams v;
    vad_defaults(&v);
    v.hang_ms = hang_ms > 0 ? hang_ms : v.hang_ms;
    int n = 0, speech = 0, silence_ms = 0, spoke_ms = 0;
    const int quiet_start_ms = 250;
    int quiet_ms = 0;
    while (n < max_frames) {
        int want = frame;
        if (n + want > max_frames) want = max_frames - n;
        int r = audio_capture_read(cap, buf + n, want, 500);
        if (r < 0) { free(buf); set_err("capture read failed"); return -1; }
        if (r == 0) continue;
        double rms = 0.0;
        int is_speech = vad_block(&v, buf + n, r, &rms);
        n += r;
        if (!speech) {
            // Give the floor a short calibration window before arming.
            quiet_ms += r * 1000 / rate;
            if (is_speech && quiet_ms > quiet_start_ms) {
                speech = 1;
                silence_ms = 0;
                spoke_ms = r * 1000 / rate;
            }
        } else {
            if (is_speech) { silence_ms = 0; spoke_ms += r * 1000 / rate; }
            else {
                silence_ms += r * 1000 / rate;
                if (silence_ms >= v.hang_ms) break;
            }
        }
    }
    int start = 0, end = n;
    if (audio_vad_bounds(buf, n, rate, v.min_speech_ms, &start, &end)) {
        // Keep a 100 ms tail so the last syllable is not clipped.
        end += rate / 10;
        if (end > n) end = n;
    } else {
        start = 0; end = 0;
    }
    int m = end - start;
    if (m > 0) {
        out->pcm = malloc(sizeof(short) * (size_t)m);
        if (!out->pcm) { free(buf); set_err("out of memory"); return -1; }
        memcpy(out->pcm, buf + start, sizeof(short) * (size_t)m);
        out->n = m;
    }
    free(buf);
    return 0;
}

void audio_clip_free(AudioClip *c) {
    if (!c) return;
    free(c->pcm);
    c->pcm = NULL;
    c->n = 0;
}

int audio_write_wav(const char *path, const short *pcm, int n, int rate) {
    if (!path || !pcm || n < 0 || rate <= 0) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) { set_err("cannot write %s: %s", path, strerror(errno)); return -1; }
    unsigned data = (unsigned)n * 2u;
    unsigned char h[44];
    unsigned riff = 36u + data, fmt = 16, pcm_tag = 1, ch = 1, bits = 16;
    unsigned rate_u = (unsigned)rate, byte_rate = rate_u * 2u, align = 2;
    memcpy(h + 0, "RIFF", 4);
    memcpy(h + 4, &riff, 4);
    memcpy(h + 8, "WAVEfmt ", 8);
    memcpy(h + 16, &fmt, 4);
    memcpy(h + 20, &pcm_tag, 2);
    memcpy(h + 22, &ch, 2);
    memcpy(h + 24, &rate_u, 4);
    memcpy(h + 28, &byte_rate, 4);
    memcpy(h + 32, &align, 2);
    memcpy(h + 34, &bits, 2);
    memcpy(h + 36, "data", 4);
    memcpy(h + 40, &data, 4);
    int bad = fwrite(h, 1, sizeof h, f) != sizeof h ||
              fwrite(pcm, 2, (size_t)n, f) != (size_t)n;
    if (fclose(f) != 0) bad = 1;
    if (bad) { set_err("write %s failed", path); unlink(path); return -1; }
    return 0;
}
