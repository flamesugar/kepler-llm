// audio_capture.c — see include/audio_capture.h.
#include "audio_capture.h"
#include "kl_util.h"
#include "wav_util.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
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

// pw-record wants a node id, not the PulseAudio @DEFAULT_MONITOR@ alias.
// Ask WirePlumber for the default sink; its monitor is what pw-record
// captures when targeted at that node.
static int resolve_default_sink(char *out, size_t cap) {
    FILE *p = popen("wpctl inspect @DEFAULT_AUDIO_SINK@ 2>/dev/null", "r");
    if (!p) return -1;
    char line[256];
    int ok = -1;
    while (fgets(line, sizeof line, p)) {
        unsigned id;
        if (sscanf(line, "id %u", &id) == 1) {
            snprintf(out, cap, "%u", id);
            ok = 0;
            break;
        }
    }
    pclose(p);
    return ok;
}

static pid_t spawn_capture(int rate, int *out_fd) {
    // Resolve the loopback target before forking: the child must only exec.
    const char *src0 = getenv("KEPLER_AUDIO_SRC");
    int have_arec = have_exe("arecord");
    int have_parec = have_exe("parec");
    int have_pwrec = have_exe("pw-record");
    int want_monitor = src0 && !strcmp(src0, "@DEFAULT_MONITOR@");
    char mon[64] = {0};
    if (want_monitor && !have_parec) {
        if (!have_pwrec || resolve_default_sink(mon, sizeof mon)) {
            set_err("no loopback source: install parec or wpctl, or pass "
                    "KEPLER_AUDIO_SRC=pw:NODE");
            return -1;
        }
    }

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
        // KEPLER_AUDIO_SRC selects another input:
        //   alsa:DEV      -> arecord -D DEV
        //   pw:NODE       -> pw-record --target NODE
        //   @DEFAULT_MONITOR@ -> parec --device=@DEFAULT_MONITOR@ when parec
        //                        exists, else pw-record at the default sink
        //   anything else -> parec --device, pw-record --target, arecord -D
        //                    in that order (Pulse names, then PipeWire nodes).
        // Without a source the historical arecord-first order stays.
        const char *src = src0;
        char dev[512];
        if (src && *src && strncmp(src, "alsa:", 5) && strncmp(src, "pw:", 3))
            snprintf(dev, sizeof dev, "--device=%s", src);
        if (src && !strncmp(src, "alsa:", 5)) {
            if (have_arec)
                execlp("arecord", "arecord", "-q", "-D", src + 5, "-f", "S16_LE",
                       "-r", rbuf, "-c", "1", "-t", "raw", (char *)NULL);
            _exit(127);
        }
        if (src && !strncmp(src, "pw:", 3)) {
            if (have_pwrec)
                execlp("pw-record", "pw-record", "--target", src + 3,
                       "--rate", rbuf, "--channels", "1", "--format", "s16",
                       "--raw", "-", (char *)NULL);
            _exit(127);
        }
        if (want_monitor) {
            if (have_parec)
                execlp("parec", "parec", "--device=@DEFAULT_MONITOR@",
                       "--format=s16le", "--rate", rbuf, "--channels", "1",
                       "--raw", (char *)NULL);
            if (have_pwrec)
                execlp("pw-record", "pw-record", "--target", mon,
                       "--rate", rbuf, "--channels", "1", "--format", "s16",
                       "--raw", "-", (char *)NULL);
            _exit(127);
        }
        if (src && *src) {
            if (have_parec)
                execlp("parec", "parec", dev, "--format=s16le", "--rate", rbuf,
                       "--channels", "1", "--raw", (char *)NULL);
            if (have_pwrec)
                execlp("pw-record", "pw-record", "--target", src,
                       "--rate", rbuf, "--channels", "1", "--format", "s16",
                       "--raw", "-", (char *)NULL);
            if (have_arec)
                execlp("arecord", "arecord", "-q", "-D", src, "-f", "S16_LE",
                       "-r", rbuf, "-c", "1", "-t", "raw", (char *)NULL);
            _exit(127);
        }
        if (have_arec)
            execlp("arecord", "arecord", "-q", "-f", "S16_LE", "-r", rbuf,
                   "-c", "1", "-t", "raw", (char *)NULL);
        if (have_parec)
            execlp("parec", "parec", "--format=s16le", "--rate", rbuf,
                   "--channels", "1", "--raw", (char *)NULL);
        if (have_pwrec)
            execlp("pw-record", "pw-record", "--rate", rbuf, "--channels", "1",
                   "--format", "s16", "--raw", "-", (char *)NULL);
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
    long long deadline = kl_mono_ms() + (timeout_ms > 0 ? timeout_ms : 0);
    while (got < want) {
        long long left = deadline - kl_mono_ms();
        if (timeout_ms > 0 && left <= 0) break;
        if (timeout_ms > 0) {
            if (left > 1000) left = 1000;
        } else {
            left = 0;
        }
        struct pollfd pfd = { cap->fd, POLLIN, 0 };
        int pr = poll(&pfd, 1, (int)left);
        if (pr == 0) break;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pfd.revents & POLLNVAL) return -1;
        // POLLHUP with pending bytes is normal when the backend closes after
        // writing: drain what it left before reporting the end of stream.
        if (!(pfd.revents & (POLLIN | POLLHUP))) {
            if (pfd.revents & POLLERR) return got ? (int)(got / sizeof(short)) : -1;
            continue;
        }
        ssize_t r = read(cap->fd, (char *)buf + got, want - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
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
    if (thr < 100.0) thr = 100.0;
    int first = -1, last = -1;
    for (int i = 0; i < nf; i++)
        if (rms[i] > thr) { if (first < 0) first = i; last = i; }
    if (first < 0) { if (start) *start = 0; if (end) *end = 0; return 0; }
    if (start) *start = first * frame;
    if (end) *end = (last + 1) * frame < n ? (last + 1) * frame : n;
    int min_n = rate * min_speech_ms / 1000;
    return (*end - *start) >= min_n;
}

static int record_capture(AudioCapture *cap, int rate, int max_ms,
                          int hang_ms, AudioClip *out,
                          int (*stop_poll)(void *), void *ctx, int hold,
                          void (*on_pcm)(void *, const short *, int),
                          void *pcm_ctx,
                          AudioBlockProbe probe, void *probe_ctx) {
    if (!cap || !out) return -1;
    out->pcm = NULL;
    out->n = 0;
    out->rate = rate;
    int frame = rate / 50;             // 20 ms
    if (frame < 1) frame = 1;
    int max_frames = max_ms > 0 ? rate * max_ms / 1000 : rate * 30;
    short *buf = malloc(sizeof(short) * (size_t)max_frames);
    short *raw = malloc(sizeof(short) * (size_t)frame);
    if (!buf || !raw) {
        free(buf);
        free(raw);
        set_err("out of memory");
        return -1;
    }
    VadParams v;
    vad_defaults(&v);
    v.hang_ms = hang_ms > 0 ? hang_ms : v.hang_ms;
    // A quiet close microphone can put real speech barely above the room
    // floor. Track the floor, but do not require a 3x jump over it: with the
    // old multiplier a 140 RMS room raised the gate to ~420 and clipped the
    // first half of a normal phrase. A 110 RMS absolute floor still rejects
    // steady hiss and a laptop fan, while a quiet internal mic (around
    // 150-250 RMS for speech) can arm instead of waiting forever.
    v.mult = 1.5;
    v.abs_floor = 110.0;
    int n = 0, speech = 0, silence_ms = 0, spoke_ms = 0;
    const int quiet_start_ms = 250;
    int quiet_ms = 0;
    // Some HDA/PipeWire inputs wake with a saturated decaying DC thump that
    // looks like a full-scale speech burst to an energy VAD (and to streaming
    // ASR). When the first block shows that offset, mute the saturated
    // transition and high-pass the decay instead of feeding the raw offset.
    // The filter keeps real speech that overlaps the tail, while a raised VAD
    // floor until speech confirms prevents the residual ringing from arming.
    const double default_floor = v.abs_floor;
    int warm = 0, warm_ms = 0, warm_init = 0, settle_run = 0, sp_run = 0;
    double hp_b0 = 1, hp_b1 = 0, hp_b2 = 0, hp_a1 = 0, hp_a2 = 0;
    double hp_x1 = 0, hp_x2 = 0, hp_y1 = 0, hp_y2 = 0;
    while (n < max_frames) {
        if (stop_poll && stop_poll(ctx)) break;
        int want = frame;
        if (n + want > max_frames) want = max_frames - n;
        int r = audio_capture_read(cap, raw, want, 500);
        if (r < 0) {
            free(raw);
            free(buf);
            set_err("capture read failed");
            return -1;
        }
        if (r == 0) continue;
        short *dst = buf + n;
        double sum = 0.0, sumsq = 0.0;
        for (int i = 0; i < r; i++) {
            sum += raw[i];
            sumsq += (double)raw[i] * (double)raw[i];
        }
        double mean = sum / r;
        double raw_rms = sqrt(sumsq / r);
        if (!warm && n < rate / 4 && fabs(mean) > 2000.0 &&
            fabs(mean) > 0.5 * raw_rms) {
            warm = 1;
            warm_ms = 0;
            warm_init = 0;
        }
        int exited = 0;
        if (warm) {
            if (!warm_init) {
                warm_init = 1;
                double fc = 400.0;
                if (fc > rate / 4.0) fc = rate / 4.0;
                double w0 = 2.0 * M_PI * fc / rate;
                double alpha = sin(w0) / (2.0 * 0.70710678);
                double cw = cos(w0), a0 = 1.0 + alpha;
                hp_b0 = ((1.0 + cw) / 2.0) / a0;
                hp_b1 = -(1.0 + cw) / a0;
                hp_b2 = ((1.0 + cw) / 2.0) / a0;
                hp_a1 = (-2.0 * cw) / a0;
                hp_a2 = (1.0 - alpha) / a0;
                hp_x1 = hp_x2 = raw[0];
                hp_y1 = hp_y2 = 0.0;
            }
            warm_ms += r * 1000 / rate;
            for (int i = 0; i < r; i++) {
                double x = raw[i];
                double y = hp_b0 * x + hp_b1 * hp_x1 + hp_b2 * hp_x2 -
                           hp_a1 * hp_y1 - hp_a2 * hp_y2;
                hp_x2 = hp_x1;
                hp_x1 = x;
                hp_y2 = hp_y1;
                hp_y1 = y;
                if (warm_ms <= 260) {
                    dst[i] = 0;
                } else {
                    long v = lrint(y);
                    if (v > 32767) v = 32767;
                    else if (v < -32768) v = -32768;
                    dst[i] = (short)v;
                }
            }
            // The DC offset, not the residual high-passed energy, says when
            // the thump is over. Waiting for a quiet raw block failed when a
            // phrase started during the decay: the warm gate stayed up and
            // the whole utterance was ignored.
            if (fabs(mean) <= 150.0)
                settle_run++;
            else
                settle_run = 0;
            if (warm_ms > 260 && settle_run >= 5) {
                warm = 0;
                exited = 1;
                // The decay polluted the floor estimate; start it fresh so
                // the first quiet phrase after warmup is not gated out.
                v.noise = 40.0;
            }
        } else {
            memcpy(dst, raw, sizeof(short) * (size_t)r);
        }
        // Before real speech is confirmed, require a much louder high-passed
        // burst during warmup so the decaying ringing cannot arm the VAD.
        // While the raw input still has a large DC offset (the thump is
        // decaying), demand even more: the collapse of that offset can ring
        // through the high-pass at several hundred RMS for a few blocks.
        if ((warm || exited) && !speech)
            v.abs_floor = fabs(mean) > 300.0 ? 800.0 : 400.0;
        else
            v.abs_floor = default_floor;
        double rms = 0.0;
        int is_speech = vad_block(&v, dst, r, &rms);
        if (on_pcm) on_pcm(pcm_ctx, dst, r);
        n += r;
        if (!speech) {
            // Give the floor a short calibration window before arming, and
            // require about 200 ms of speech. A lone click or a decaying
            // startup ring is shorter and decays instead of accumulating.
            quiet_ms += r * 1000 / rate;
            sp_run = is_speech ? sp_run + 1 : (sp_run > 0 ? sp_run - 1 : 0);
            if (quiet_ms > quiet_start_ms && sp_run >= 10) {
                speech = 1;
                silence_ms = 0;
                spoke_ms = r * 1000 / rate;
            }
        } else if (!hold) {
            if (is_speech) { silence_ms = 0; spoke_ms += r * 1000 / rate; }
            else {
                silence_ms += r * 1000 / rate;
                if (silence_ms >= v.hang_ms) break;
            }
        }
        if (probe &&
            probe(probe_ctx, dst, r, speech,
                  speech && !hold ? silence_ms : 0))
            break;
    }
    free(raw);
    int start = 0, end = n;
    if ((!speech && !hold) ||
        !audio_vad_bounds(buf, n, rate, v.min_speech_ms, &start, &end)) {
        start = 0; end = 0;
    } else {
        // Keep a 100 ms tail so the last syllable is not clipped.
        end += rate / 10;
        if (end > n) end = n;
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

int audio_record_until_silence_ex(AudioCapture *cap, int rate, int max_ms,
                                  int hang_ms, AudioClip *out,
                                  int (*stop_poll)(void *), void *ctx) {
    return record_capture(cap, rate, max_ms, hang_ms, out, stop_poll, ctx, 0,
                          NULL, NULL, NULL, NULL);
}

int audio_record_until_silence_probe(AudioCapture *cap, int rate, int max_ms,
                                     int hang_ms, AudioClip *out,
                                     int (*stop_poll)(void *), void *ctx,
                                     AudioBlockProbe probe, void *probe_ctx) {
    return record_capture(cap, rate, max_ms, hang_ms, out, stop_poll, ctx, 0,
                          NULL, NULL, probe, probe_ctx);
}

int audio_record_push_to_talk(AudioCapture *cap, int rate, int max_ms,
                              AudioClip *out,
                              int (*stop_poll)(void *), void *ctx) {
    return record_capture(cap, rate, max_ms, 0, out, stop_poll, ctx, 1,
                          NULL, NULL, NULL, NULL);
}

int audio_record_push_to_talk_feed(AudioCapture *cap, int rate, int max_ms,
                                   AudioClip *out,
                                   int (*stop_poll)(void *), void *ctx,
                                   void (*on_pcm)(void *, const short *, int),
                                   void *pcm_ctx) {
    return record_capture(cap, rate, max_ms, 0, out, stop_poll, ctx, 1,
                          on_pcm, pcm_ctx, NULL, NULL);
}

int audio_record_until_silence(AudioCapture *cap, int rate, int max_ms,
                               int hang_ms, AudioClip *out) {
    return audio_record_until_silence_ex(cap, rate, max_ms, hang_ms, out,
                                         NULL, NULL);
}

void audio_clip_free(AudioClip *c) {
    if (!c) return;
    free(c->pcm);
    c->pcm = NULL;
    c->n = 0;
}

int audio_read_wav(const char *path, short **pcm, int *n, int *rate,
                   int *channels) {
    if (!path || !pcm || !n || !rate || !channels) return -1;
    *pcm = NULL;
    *n = 0;
    FILE *f = fopen(path, "rb");
    if (!f) { set_err("cannot read %s: %s", path, strerror(errno)); return -1; }
    unsigned char h[12];
    if (fread(h, 1, sizeof h, f) != sizeof h ||
        memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) {
        set_err("%s: not a RIFF/WAVE file", path);
        fclose(f);
        return -1;
    }
    unsigned fmt_tag = 0, ch = 0, rate_u = 0, bits = 0;
    int have_fmt = 0;
    short *samples = NULL;
    unsigned data_bytes = 0;
    int have_data = 0;
    for (;;) {
        unsigned char chdr[8];
        if (fread(chdr, 1, sizeof chdr, f) != sizeof chdr) break;   // no data chunk
        unsigned len = 0;
        memcpy(&len, chdr + 4, 4);
        if (!memcmp(chdr, "fmt ", 4)) {
            if (len < 16) {
                set_err("%s: short fmt chunk", path);
                goto bad;
            }
            unsigned char fb[16];
            if (fread(fb, 1, sizeof fb, f) != sizeof fb) goto bad;
            memcpy(&fmt_tag, fb + 0, 2);
            memcpy(&ch, fb + 2, 2);
            memcpy(&rate_u, fb + 4, 4);
            memcpy(&bits, fb + 14, 2);
            if (len > 16) fseek(f, (long)(len - 16), SEEK_CUR);
            have_fmt = 1;
        } else if (!memcmp(chdr, "data", 4)) {
            data_bytes = len;
            have_data = 1;
            break;
        } else {
            fseek(f, (long)len + (long)(len & 1), SEEK_CUR);
        }
    }
    if (!have_fmt || !have_data) {
        set_err("%s: missing fmt or data chunk", path);
        goto bad;
    }
    if (fmt_tag != 1 && fmt_tag != 0xFFFE) {
        set_err("%s: unsupported WAV format %u (need PCM)", path, fmt_tag);
        goto bad;
    }
    if (bits != 16) {
        set_err("%s: unsupported sample width %u (need 16-bit)", path, bits);
        goto bad;
    }
    if (ch == 0 || ch > 8 || rate_u == 0) {
        set_err("%s: unsupported channels/rate (%u/%u)", path, ch, rate_u);
        goto bad;
    }
    unsigned frames = data_bytes / (2u * ch);
    if (frames > (unsigned)INT_MAX / 2u) {
        set_err("%s: data chunk too large", path);
        goto bad;
    }
    size_t want = (size_t)frames * ch * 2u;
    samples = malloc(want ? want : 2);
    if (!samples) {
        set_err("out of memory");
        goto bad;
    }
    if (fread(samples, 1, want, f) != want) {
        set_err("%s: truncated data chunk", path);
        free(samples);
        samples = NULL;
        goto bad;
    }
    fclose(f);
    *pcm = samples;
    *n = (int)frames;
    *rate = (int)rate_u;
    *channels = (int)ch;
    return 0;
bad:
    free(samples);
    fclose(f);
    return -1;
}

int audio_write_wav(const char *path, const short *pcm, int n, int rate) {
    if (!path || !pcm || n < 0 || rate <= 0) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) { set_err("cannot write %s: %s", path, strerror(errno)); return -1; }
    uint8_t h[44];
    wav_header_pcm16(h, rate, (uint32_t)n * 2u);
    int bad = fwrite(h, 1, sizeof h, f) != sizeof h ||
              fwrite(pcm, 2, (size_t)n, f) != (size_t)n;
    if (fclose(f) != 0) bad = 1;
    if (bad) { set_err("write %s failed", path); unlink(path); return -1; }
    return 0;
}
