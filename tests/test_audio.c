// test_audio — VAD bounds and WAV round-trip without a microphone.
#include "audio_capture.h"
#include "audio_output.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int fails;

static int ptt_stop_after_55_polls(void *ctx) {
    int *n = ctx;
    return ++*n > 55;
}

typedef struct {
    long samples;
    int blocks;
    int peak;
} FeedStats;

static void ptt_feed(void *ctx, const short *pcm, int n) {
    FeedStats *st = ctx;
    st->samples += n;
    st->blocks++;
    for (int i = 0; i < n; i++) {
        int v = pcm[i] < 0 ? -pcm[i] : pcm[i];
        if (v > st->peak) st->peak = v;
    }
}

typedef struct {
    int blocks;
    int speech_blocks;
    int first_speech_block;
    int max_silence_ms;
    int stop_at_ms;
    int triggered;
    int tone_seen;
} ProbeStats;

static int early_probe(void *ctx, const short *pcm, int n, int speech,
                       int silence_ms) {
    ProbeStats *st = ctx;
    st->blocks++;
    for (int i = 0; i < n; i++) {
        int v = pcm[i] < 0 ? -pcm[i] : pcm[i];
        if (v > 5000) { st->tone_seen = 1; break; }
    }
    if (speech) {
        if (!st->speech_blocks) st->first_speech_block = st->blocks;
        st->speech_blocks++;
        if (silence_ms > st->max_silence_ms) st->max_silence_ms = silence_ms;
        if (st->stop_at_ms >= 0 && silence_ms >= st->stop_at_ms) {
            st->triggered = 1;
            return 1;
        }
    }
    return 0;
}

static int write_raw_pcm(const char *path, const short *pcm, int n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t got = fwrite(pcm, sizeof(short), (size_t)n, f);
    if (fclose(f) != 0) return -1;
    return got == (size_t)n ? 0 : -1;
}

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

// A fake capture backend that records its argv and then sleeps until the
// engine closes the pipe. Absolute interpreter/exec paths keep it working
// with a PATH that contains only the fake directory.
static int write_fake(const char *dir, const char *name, const char *args) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f, "#!/bin/sh\nprintf '%%s\\n' \"$@\" > '%s'\nexec /bin/sleep 30\n",
            args);
    if (fclose(f)) return -1;
    return chmod(path, 0755);
}

// Wait for the backend to write its argv, then return the text.
static void wait_args(const char *path, char *buf, size_t cap) {
    buf[0] = 0;
    for (int i = 0; i < 200; i++) {
        FILE *f = fopen(path, "r");
        if (f) {
            size_t n = fread(buf, 1, cap - 1, f);
            buf[n] = 0;
            fclose(f);
            if (n) return;
        }
        usleep(10 * 1000);
    }
}

int main(void) {
    const int rate = 16000;
    // 0.5 s silence, 0.4 s 440 Hz tone, 0.7 s silence.
    int n = rate * 160 / 100;
    short *pcm = calloc((size_t)n, sizeof(short));
    if (!pcm) return 1;
    int tone_start = rate / 2, tone_n = rate * 40 / 100;
    for (int i = 0; i < tone_n; i++)
        pcm[tone_start + i] = (short)(12000.0 * sin(2.0 * M_PI * 440.0 * i / rate));

    int start = 0, end = 0;
    int found = audio_vad_bounds(pcm, n, rate, 150, &start, &end);
    check(found == 1, "vad: finds the tone");
    check(start >= tone_start - rate / 20 && start <= tone_start + rate / 20,
          "vad: start is near the tone");
    check(end >= tone_start + tone_n - rate / 20 &&
          end <= tone_start + tone_n + rate / 20, "vad: end is near the tone");

    short *quiet = calloc((size_t)rate, sizeof(short));
    check(quiet && audio_vad_bounds(quiet, rate, rate, 150, &start, &end) == 0,
          "vad: silence has no speech");
    free(quiet);

    // VAD noise floor adapts to a quiet block and arms on a loud one.
    VadParams v;
    vad_defaults(&v);
    double rms = 0;
    short loud[320];
    for (int i = 0; i < 320; i++) loud[i] = (short)(8000.0 * sin(2.0 * M_PI * 300.0 * i / rate));
    check(vad_block(&v, pcm, 320, &rms) == 0, "vad block: silence is quiet");
    check(vad_block(&v, loud, 320, &rms) == 1, "vad block: tone is speech");

    char path[] = "/tmp/test_audio_XXXXXX.wav";
    int fd = mkstemps(path, 4);
    check(fd >= 0, "wav: temp file");
    if (fd >= 0) close(fd);
    check(audio_write_wav(path, pcm + tone_start, tone_n, rate) == 0, "wav: write");
    FILE *f = fopen(path, "rb");
    check(f != NULL, "wav: reopen");
    if (f) {
        unsigned char h[44];
        check(fread(h, 1, sizeof h, f) == sizeof h, "wav: header");
        check(!memcmp(h, "RIFF", 4) && !memcmp(h + 8, "WAVEfmt ", 8), "wav: magic");
        unsigned rate_u = 0, data = 0;
        memcpy(&rate_u, h + 24, 4);
        memcpy(&data, h + 40, 4);
        check(rate_u == (unsigned)rate, "wav: sample rate");
        check(data == (unsigned)tone_n * 2u, "wav: data length");
        fseek(f, 0, SEEK_END);
        check(ftell(f) == 44 + tone_n * 2, "wav: file length");
        fclose(f);
    }
    // WAV read-back: the same bytes, rate and channel count.
    short *rd = NULL;
    int rn = 0, rr = 0, rc_ch = 0;
    check(audio_read_wav(path, &rd, &rn, &rr, &rc_ch) == 0, "wav: read");
    check(rn == tone_n && rr == rate && rc_ch == 1, "wav: read shape");
    check(rd && !memcmp(rd, pcm + tone_start, (size_t)tone_n * 2),
          "wav: read samples");
    free(rd);

    // Playback backend: AUDIO_OUT_CMD is a child whose stdin is the PCM, so
    // a plain `cat > file` checks the exact bytes the engine would send to
    // pw-play/pacat/aplay without needing a sound device.
    char outpath[] = "/tmp/test_audio_out_XXXXXX";
    int ofd = mkstemp(outpath);
    check(ofd >= 0, "out: temp file");
    if (ofd >= 0) close(ofd);
    char cmd[256];
    snprintf(cmd, sizeof cmd, "cat > %s", outpath);
    setenv("AUDIO_OUT_CMD", cmd, 1);
    AudioOutput *ao = audio_output_open(rate, 1);
    check(ao != NULL, "out: open");
    if (ao) {
        check(audio_output_write(ao, pcm + tone_start, tone_n) == 0,
              "out: write");
        check(audio_output_written(ao) == tone_n, "out: frame count");
        audio_output_close(ao);
        // The backend receives raw S16 PCM (not a WAV container).
        FILE *of = fopen(outpath, "rb");
        check(of != NULL, "out: backend wrote a file");
        if (of) {
            fseek(of, 0, SEEK_END);
            long sz = ftell(of);
            fseek(of, 0, SEEK_SET);
            short *op = malloc((size_t)tone_n * 2);
            size_t got = op ? fread(op, 2, (size_t)tone_n, of) : 0;
            check(sz == (long)tone_n * 2, "out: raw byte count");
            check(op && got == (size_t)tone_n &&
                  !memcmp(op, pcm + tone_start, (size_t)tone_n * 2),
                  "out: exact PCM bytes");
            free(op);
            fclose(of);
        }
    }
    unsetenv("AUDIO_OUT_CMD");
    unlink(outpath);

    // pw-play must be told the pipe is raw PCM. Without --raw it hands stdin
    // to libsndfile, refuses a bare sample stream and exits, so replies are
    // synthesized but never heard. Check the argv the engine passes.
    char pdir[] = "/tmp/test_audio_pw_XXXXXX";
    char *pd = mkdtemp(pdir);
    check(pd != NULL, "play: fake pw-play dir");
    if (pd) {
        char pargs[512];
        snprintf(pargs, sizeof pargs, "%s/pw-play.args", pd);
        check(write_fake(pd, "pw-play", pargs) == 0, "play: fake pw-play");
        char oldpath[4096];
        snprintf(oldpath, sizeof oldpath, "%s",
                 getenv("PATH") ? getenv("PATH") : "");
        setenv("PATH", pd, 1);
        AudioOutput *pw = audio_output_open(rate, 1);
        check(pw != NULL, "play: pw-play backend opens");
        if (pw) {
            check(audio_output_write(pw, pcm + tone_start, tone_n) == 0,
                  "play: pw-play write");
            char got[1024];
            wait_args(pargs, got, sizeof got);
            check(strstr(got, "--raw") != NULL, "play: pw-play gets --raw");
            check(strstr(got, "--rate=16000") != NULL,
                  "play: pw-play gets --rate");
            audio_output_close(pw);
        }
        setenv("PATH", oldpath, 1);
        unlink(pargs);
    }

    unlink(path);
    free(pcm);

    // Capture source selection: KEPLER_AUDIO_SRC is an arecord -D device or
    // a parec --device source; a named source prefers parec when both exist.
    char bindir[] = "/tmp/test_audio_bin_XXXXXX";
    char *bd = mkdtemp(bindir);
    check(bd != NULL, "capture: fake bin dir");
    if (bd) {
        char aargs[512], pargs[512];
        snprintf(aargs, sizeof aargs, "%s/arecord.args", bd);
        snprintf(pargs, sizeof pargs, "%s/parec.args", bd);
        check(write_fake(bd, "arecord", aargs) == 0, "capture: fake arecord");
        char oldpath[4096];
        snprintf(oldpath, sizeof oldpath, "%s", getenv("PATH") ? getenv("PATH") : "");
        setenv("PATH", bd, 1);
        setenv("KEPLER_AUDIO_SRC", "hw:9,9", 1);

        AudioCapture *cap = audio_capture_open(16000);
        check(cap != NULL, "capture: open with a source");
        if (cap) {
            char got[1024];
            wait_args(aargs, got, sizeof got);
            check(strstr(got, "-D\nhw:9,9\n") != NULL,
                  "capture: arecord gets -D DEV");
            audio_capture_close(cap);
        }
        unlink(aargs);

        // With parec present a named source goes there: it understands
        // @DEFAULT_MONITOR@ and other Pulse/PipeWire names.
        check(write_fake(bd, "parec", pargs) == 0, "capture: fake parec");
        cap = audio_capture_open(16000);
        check(cap != NULL, "capture: open with both backends");
        if (cap) {
            char got[1024];
            wait_args(pargs, got, sizeof got);
            check(strstr(got, "--device=hw:9,9") != NULL,
                  "capture: parec gets --device=SRC");
            check(access(aargs, F_OK) != 0, "capture: arecord not used");
            audio_capture_close(cap);
        }
        unlink(pargs);

        // The loopback sentinel goes through parec when it exists.
        setenv("KEPLER_AUDIO_SRC", "@DEFAULT_MONITOR@", 1);
        cap = audio_capture_open(16000);
        check(cap != NULL, "capture: open loopback");
        if (cap) {
            char got[1024];
            wait_args(pargs, got, sizeof got);
            check(strstr(got, "--device=@DEFAULT_MONITOR@") != NULL,
                  "capture: loopback uses the Pulse monitor");
            audio_capture_close(cap);
        }
        unlink(pargs);

        // Explicit prefixes bypass backend detection.
        check(write_fake(bd, "pw-record", pargs) == 0, "capture: fake pw-record");
        setenv("KEPLER_AUDIO_SRC", "pw:52", 1);
        cap = audio_capture_open(16000);
        check(cap != NULL, "capture: open pw: target");
        if (cap) {
            char got[1024];
            wait_args(pargs, got, sizeof got);
            check(strstr(got, "--target\n52\n") != NULL,
                  "capture: pw: passes --target NODE");
            audio_capture_close(cap);
        }
        unlink(pargs);

        setenv("KEPLER_AUDIO_SRC", "alsa:hw:1,0", 1);
        cap = audio_capture_open(16000);
        check(cap != NULL, "capture: open alsa: device");
        if (cap) {
            char got[1024];
            wait_args(aargs, got, sizeof got);
            check(strstr(got, "-D\nhw:1,0\n") != NULL,
                  "capture: alsa: passes -D DEV despite parec");
            audio_capture_close(cap);
        }
        unlink(aargs);

        // No source: the historical arecord-first behaviour is unchanged.
        unsetenv("KEPLER_AUDIO_SRC");
        cap = audio_capture_open(16000);
        check(cap != NULL, "capture: open without a source");
        if (cap) {
            char got[1024];
            wait_args(aargs, got, sizeof got);
            check(strstr(got, "-D") == NULL, "capture: no -D by default");
            audio_capture_close(cap);
        }
        setenv("PATH", oldpath, 1);
        unlink(aargs);
    }

    // Push-to-talk: a silence pause must not end the turn; stop_poll does.
    // The fake backend emits 0.6 s of silence, then a tone: hold mode keeps
    // recording past the silence and trims it from the returned clip.
    char pttdir[] = "/tmp/test_audio_ptt_XXXXXX";
    char *ptd = mkdtemp(pttdir);
    check(ptd != NULL, "ptt: fake bin dir");
    if (ptd) {
        char spath[512];
        snprintf(spath, sizeof spath, "%s/arecord", ptd);
        FILE *sf = fopen(spath, "w");
        check(sf != NULL, "ptt: fake arecord created");
        if (sf) {
            fprintf(sf,
                "#!/usr/bin/python3\n"
                "import math, sys, struct, time\n"
                "rate = 16000\n"
                "def emit(samples):\n"
                "    sys.stdout.buffer.write(struct.pack('%%dh' %% len(samples), *samples))\n"
                "    sys.stdout.buffer.flush()\n"
                "emit([0] * int(rate * 0.6))\n"
                "emit([int(9000 * math.sin(2 * math.pi * 440 * i / rate))\n"
                "      for i in range(int(rate * 1.2))])\n"
                "time.sleep(5)\n");
            fclose(sf);
            chmod(spath, 0755);
        }
        char oldpath2[4096];
        snprintf(oldpath2, sizeof oldpath2, "%s", getenv("PATH") ? getenv("PATH") : "");
        setenv("PATH", ptd, 1);
        unsetenv("KEPLER_AUDIO_SRC");
        AudioCapture *pcap = audio_capture_open(rate);
        check(pcap != NULL, "ptt: capture opens");
        if (pcap) {
            AudioClip clip = {0};
            int polls = 0;
            FeedStats feed = {0};
            int rc = audio_record_push_to_talk_feed(
                pcap, rate, 5000, &clip, ptt_stop_after_55_polls, &polls,
                ptt_feed, &feed);
            check(rc == 0, "ptt: record succeeds");
            check(polls >= 55, "ptt: stop_poll was polled");
            check(feed.blocks >= 50 && feed.samples > 16000,
                  "ptt: live feed received capture blocks");
            check(feed.peak > 5000, "ptt: live feed saw the speech tone");
            check(clip.n > 7000, "ptt: silence pause did not end the turn");
            int peak = 0;
            for (int i = 0; i < clip.n; i++) {
                int v = clip.pcm[i] < 0 ? -clip.pcm[i] : clip.pcm[i];
                if (v > peak) peak = v;
            }
            check(peak > 5000, "ptt: clip contains the speech tone");
            int lead = clip.n < 200 ? clip.n : 200;
            int lead_peak = 0;
            for (int i = 0; i < lead; i++) {
                int v = clip.pcm[i] < 0 ? -clip.pcm[i] : clip.pcm[i];
                if (v > lead_peak) lead_peak = v;
            }
            check(lead_peak > 3000, "ptt: leading silence was trimmed");
            audio_clip_free(&clip);
            audio_capture_close(pcap);
        }
        setenv("PATH", oldpath2, 1);
    }

    // audio_capture_read: the timeout is a total deadline, not per read, and
    // bytes already in the pipe are drained even when the backend closes.
    char pdir2[] = "/tmp/test_audio_poll_XXXXXX";
    char *pd2 = mkdtemp(pdir2);
    check(pd2 != NULL, "poll: fake bin dir");
    if (pd2) {
        char spath[512];
        snprintf(spath, sizeof spath, "%s/arecord", pd2);
        FILE *sf = fopen(spath, "w");
        if (sf) {
            fprintf(sf,
                "#!/usr/bin/python3\n"
                "import struct, sys, time\n"
                "for i in range(10):\n"
                "    sys.stdout.buffer.write(struct.pack('100h', *([1000] * 100)))\n"
                "    sys.stdout.buffer.flush()\n"
                "    time.sleep(0.2)\n");
            fclose(sf);
            chmod(spath, 0755);
            char oldpath3[4096];
            snprintf(oldpath3, sizeof oldpath3, "%s", getenv("PATH") ? getenv("PATH") : "");
            setenv("PATH", pd2, 1);
            unsetenv("KEPLER_AUDIO_SRC");
            AudioCapture *scap = audio_capture_open(rate);
            check(scap != NULL, "poll: streaming capture opens");
            if (scap) {
                short sbuf[400];
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                int sr = audio_capture_read(scap, sbuf, 400, 500);
                clock_gettime(CLOCK_MONOTONIC, &t1);
                double elapsed = (t1.tv_sec - t0.tv_sec) * 1000.0 +
                                 (t1.tv_nsec - t0.tv_nsec) / 1e6;
                check(sr > 0 && sr < 400, "poll: partial chunks are returned");
                check(elapsed >= 350.0 && elapsed < 750.0,
                      "poll: timeout is a single total deadline");
                audio_capture_close(scap);
            }

            // Backend writes its whole chunk and exits before we read.
            if ((sf = fopen(spath, "w")) != NULL) {
                fprintf(sf,
                    "#!/usr/bin/python3\n"
                    "import struct, sys\n"
                    "sys.stdout.buffer.write(struct.pack('200h', *([1000] * 200)))\n"
                    "sys.stdout.buffer.flush()\n");
                fclose(sf);
                chmod(spath, 0755);
                AudioCapture *qcap = audio_capture_open(rate);
                check(qcap != NULL, "poll: closing capture opens");
                if (qcap) {
                    usleep(150 * 1000);   // let the child write and exit
                    short qbuf[200];
                    int qr = audio_capture_read(qcap, qbuf, 200, 500);
                    check(qr == 200, "poll: buffered data survives child exit");
                    audio_capture_close(qcap);
                }
            }
            setenv("PATH", oldpath3, 1);
        }
    }

    // Streaming capture probe: an early endpoint can stop before the energy
    // hang, and the probe receives classified blocks with the speech flag and
    // trailing silence while the clip is trimmed exactly like the old path.
    char prdir[] = "/tmp/test_audio_probe_XXXXXX";
    char *prd = mkdtemp(prdir);
    check(prd != NULL, "probe: fake bin dir");
    if (prd) {
        char abin[512], rawpath[512], acmd[512];
        snprintf(abin, sizeof abin, "%s/arecord", prd);
        snprintf(rawpath, sizeof rawpath, "%s/input.raw", prd);
        int pn = rate * 2;   // 0.3 s silence, 0.5 s tone, 1.2 s silence
        short *ppcm = calloc((size_t)pn, sizeof(short));
        check(ppcm != NULL, "probe: raw buffer");
        if (ppcm) {
            int ps = rate * 3 / 10, plen = rate / 2;
            for (int i = 0; i < plen; i++)
                ppcm[ps + i] = (short)(9000.0 *
                                       sin(2.0 * M_PI * 440.0 * i / rate));
            check(write_raw_pcm(rawpath, ppcm, pn) == 0,
                  "probe: raw PCM written");
            snprintf(acmd, sizeof acmd,
                     "#!/bin/sh\n/bin/cat \"$FAKE_RAW\"\n");
            FILE *af = fopen(abin, "w");
            if (af) {
                fputs(acmd, af);
                fclose(af);
                chmod(abin, 0755);
            }
            char oldp[4096];
            snprintf(oldp, sizeof oldp, "%s",
                     getenv("PATH") ? getenv("PATH") : "");
            setenv("PATH", prd, 1);
            setenv("FAKE_RAW", rawpath, 1);
            unsetenv("KEPLER_AUDIO_SRC");

            // Early endpoint after 160 ms of classified silence.
            AudioCapture *pc = audio_capture_open(rate);
            check(pc != NULL, "probe: capture opens");
            if (pc) {
                ProbeStats early = { .stop_at_ms = 160 };
                AudioClip clip = {0};
                int rc = audio_record_until_silence_probe(
                    pc, rate, 5000, 700, &clip, NULL, NULL,
                    early_probe, &early);
                int peak = 0;
                for (int i = 0; i < clip.n; i++) {
                    int v = clip.pcm[i] < 0 ? -clip.pcm[i] : clip.pcm[i];
                    if (v > peak) peak = v;
                }
                check(rc == 0 && early.triggered,
                      "probe: early endpoint callback stopped capture");
                check(early.tone_seen && early.speech_blocks > 10 &&
                      early.first_speech_block > 10,
                      "probe: callback saw leading silence then speech");
                check(early.blocks >= 40 && early.blocks < 60,
                      "probe: early stop happens long before the 700 ms hang");
                check(early.max_silence_ms >= 160 &&
                      early.max_silence_ms <= 240,
                      "probe: silence_ms reports the pending pause");
                check(clip.n > rate / 2 && clip.n < rate * 7 / 10 &&
                      peak > 5000,
                      "probe: early clip keeps the tone and trims silence");
                int lead = 0;
                while (lead < clip.n && clip.pcm[lead] == 0) lead++;
                check(lead < 10,
                      "probe: leading silence was trimmed from the clip");
                audio_clip_free(&clip);
                audio_capture_close(pc);
            }

            // A probe that never decides falls back to the energy hang.
            pc = audio_capture_open(rate);
            check(pc != NULL, "probe: fallback capture opens");
            if (pc) {
                ProbeStats lazy = { .stop_at_ms = -1 };
                AudioClip clip = {0};
                int rc = audio_record_until_silence_probe(
                    pc, rate, 5000, 700, &clip, NULL, NULL,
                    early_probe, &lazy);
                check(rc == 0 && !lazy.triggered &&
                      lazy.blocks > 70 && lazy.max_silence_ms >= 600,
                      "probe: unresolved probe falls back to hang_ms");
                check(clip.n > rate / 2 && clip.n < rate * 7 / 10,
                      "probe: fallback clip is trimmed the same way");
                audio_clip_free(&clip);
                audio_capture_close(pc);
            }

            // NULL probe matches audio_record_until_silence_ex.
            pc = audio_capture_open(rate);
            if (pc) {
                AudioClip clip = {0};
                int rc = audio_record_until_silence_probe(
                    pc, rate, 5000, 700, &clip, NULL, NULL, NULL, NULL);
                check(rc == 0 && clip.n > rate / 2 && clip.n < rate * 7 / 10,
                      "probe: NULL callback keeps the hang path");
                audio_clip_free(&clip);
                audio_capture_close(pc);
            }

            setenv("PATH", oldp, 1);
            unsetenv("FAKE_RAW");
            free(ppcm);
            unlink(rawpath);
            unlink(abin);
        }
        rmdir(prd);
    }

    // Startup DC thump: an HDA/PipeWire input can wake with a decaying
    // full-scale offset. The capture path must not arm the VAD on that thump
    // and must still keep a real tone that follows the settling window.
    char wdir[] = "/tmp/test_audio_warm_XXXXXX";
    char *wd = mkdtemp(wdir);
    check(wd != NULL, "warmup: fake bin dir");
    if (wd) {
        char abin[512], rawpath[512];
        snprintf(abin, sizeof abin, "%s/arecord", wd);
        snprintf(rawpath, sizeof rawpath, "%s/input.raw", wd);
        FILE *af = fopen(abin, "w");
        if (af) {
            fputs("#!/bin/sh\n/bin/cat \"$FAKE_RAW\"\n", af);
            fclose(af);
            chmod(abin, 0755);
        }
        char oldp[4096];
        snprintf(oldp, sizeof oldp, "%s", getenv("PATH") ? getenv("PATH") : "");
        setenv("PATH", wd, 1);
        setenv("FAKE_RAW", rawpath, 1);
        unsetenv("KEPLER_AUDIO_SRC");

        int tn = rate * 3, settle = rate * 6 / 5;
        short *tpcm = calloc((size_t)tn, sizeof(short));
        check(tpcm != NULL, "warmup: transient buffer");
        if (tpcm) {
            for (int i = 0; i < settle; i++) {
                double v = 25000.0 * exp(-(double)i / (rate * 0.23));
                tpcm[i] = (short)lrint(v);
            }
            check(write_raw_pcm(rawpath, tpcm, tn) == 0,
                  "warmup: transient-only raw written");
            AudioCapture *wc = audio_capture_open(rate);
            check(wc != NULL, "warmup: capture opens for transient");
            if (wc) {
                AudioClip clip = {0};
                int rc = audio_record_until_silence(wc, rate, 2600, 700,
                                                    &clip);
                check(rc == 0 && clip.n == 0,
                      "warmup: DC startup thump is not classified as speech");
                audio_clip_free(&clip);
                audio_capture_close(wc);
            }

            // Transient followed by 0.5 s of 440 Hz tone, then silence.
            int tstart = settle + rate / 5, tlen = rate / 2;
            int total = tstart + tlen + rate;
            short *wpcm = calloc((size_t)total, sizeof(short));
            check(wpcm != NULL, "warmup: speech buffer");
            if (wpcm) {
                for (int i = 0; i < settle; i++)
                    wpcm[i] = (short)lrint(25000.0 *
                                           exp(-(double)i / (rate * 0.23)));
                for (int i = 0; i < tlen; i++)
                    wpcm[tstart + i] = (short)lrint(6000.0 *
                        sin(2.0 * M_PI * 440.0 * i / rate));
                check(write_raw_pcm(rawpath, wpcm, total) == 0,
                      "warmup: transient+tone raw written");
                wc = audio_capture_open(rate);
                check(wc != NULL, "warmup: capture opens for tone");
                if (wc) {
                    AudioClip clip = {0};
                    int rc = audio_record_until_silence(wc, rate, 4000, 700,
                                                        &clip);
                    int peak = 0;
                    for (int i = 0; i < clip.n; i++) {
                        int v = clip.pcm[i] < 0 ? -clip.pcm[i] : clip.pcm[i];
                        if (v > peak) peak = v;
                    }
                    check(rc == 0 && clip.n > rate / 3 &&
                          clip.n < rate * 8 / 10,
                          "warmup: speech after the thump is captured");
                    check(peak > 3000 && peak < 10000,
                          "warmup: clip keeps the tone and drops the DC thump");
                    audio_clip_free(&clip);
                    audio_capture_close(wc);
                }
                free(wpcm);
            }
            free(tpcm);
        }
        setenv("PATH", oldp, 1);
        unsetenv("FAKE_RAW");
        unlink(rawpath);
        unlink(abin);
        rmdir(wd);
    }

    printf("\n%s (%d failures)\n", fails ? "audio: FAILED" : "audio: passed", fails);
    return fails ? 1 : 0;
}
