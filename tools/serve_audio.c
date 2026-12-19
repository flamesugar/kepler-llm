// serve_audio.c — /v1/audio/transcriptions and /v1/audio/speech.
#include "serve_http.h"
#include "serve_internal.h"
#include "asr.h"
#include "slots.h"
#include <limits.h>
#include "tts.h"
#include "speech_text.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// ---- /v1/audio/transcriptions -------------------------------------------

AsrEngine *g_asr;
int g_asr_tried;
static char g_asr_err[512];

static void asr_evicted(void *user, const char *name) {
    (void)name;
    if (g_asr == user) { asr_close(g_asr); g_asr = NULL; g_asr_tried = 0; }
}

AsrEngine *serve_asr(void) {
    if (!g_asr_tried) {
        const char *mp = getenv("KEPLER_ASR_ONNX");
        if (!mp || !*mp) mp = asr_default_model();
        long long need = mp && *mp ? slot_file_mb(mp) : 0;
        char perr[512];
        if (need <= 0 && mp && *mp) need = 1;   // never admit a known path for free
        if (g_pool && slot_pool_make_room(g_pool, need, 0, "llm", perr, sizeof perr)) {
            snprintf(g_asr_err, sizeof g_asr_err, "%s", perr);
            fprintf(stderr, "serve: native ASR unavailable: %s\n", g_asr_err);
            g_asr_tried = 1;
            return NULL;
        }
        g_asr_tried = 1;
        g_asr = asr_open(NULL, NULL, NULL, g_asr_err, sizeof g_asr_err);
        if (!g_asr)
            fprintf(stderr, "serve: native ASR unavailable: %s\n", g_asr_err);
        else {
            if (g_pool && slot_pool_add(g_pool, "asr", g_asr, asr_evicted,
                                        asr_ram_mb(g_asr), asr_vram_mb(g_asr), 0,
                                        perr, sizeof perr))
                fprintf(stderr, "serve: slot pool: asr not counted: %s\n", perr);
            fprintf(stderr, "serve: native ASR ready (own kernels)\n");
        }
    }
    return g_asr;
}

void asr_cost_refresh(void) {
    if (g_pool && g_asr)
        slot_pool_update(g_pool, "asr", asr_ram_mb(g_asr), asr_vram_mb(g_asr));
}

static const char *find_bytes(const char *h, size_t n, const char *needle,
                              size_t m) {
    if (m == 0 || n < m) return NULL;
    for (size_t i = 0; i + m <= n; i++)
        if (!memcmp(h + i, needle, m)) return h + i;
    return NULL;
}

// key="value" or key=value inside one part's headers; the key must start a
// token so "name" does not match inside "filename".
static int part_value(const char *h, size_t hn, const char *key, char *out,
                      size_t cap) {
    size_t kl = strlen(key);
    out[0] = 0;
    for (size_t i = 0; i + kl < hn; i++) {
        if (i && !strchr(" \t;:\r\n", h[i - 1])) continue;
        if (memcmp(h + i, key, kl)) continue;
        size_t j = i + kl;
        if (j >= hn || h[j] != '=') continue;
        j++;
        char q = 0;
        if (j < hn && h[j] == '"') { q = '"'; j++; }
        size_t k = 0;
        while (j < hn && k + 1 < cap) {
            char c = h[j];
            if (q ? c == q : (c == ';' || c == ' ' || c == '\r' || c == '\n'))
                break;
            out[k++] = c;
            j++;
        }
        out[k] = 0;
        return 0;
    }
    return -1;
}

int handle_transcriptions(int fd, const char *head, const char *body,
                                 size_t blen) {
    const char *ct = find_ci(head, "content-type:");
    if (!ct || !find_ci(ct, "multipart/form-data"))
        return reply_error(fd, 400, "Bad Request",
                           "expected multipart/form-data with a file part");
    const char *bp = find_ci(ct, "boundary=");
    if (!bp)
        return reply_error(fd, 400, "Bad Request", "missing multipart boundary");
    bp += 9;
    char boundary[200];
    size_t bn = 0;
    char q = 0;
    if (*bp == '"') { q = '"'; bp++; }
    while (*bp && bn + 1 < sizeof boundary) {
        char c = *bp;
        if (q ? c == q : (c == ';' || c == ' ' || c == '\r' || c == '\n'))
            break;
        boundary[bn++] = c;
        bp++;
    }
    boundary[bn] = 0;
    if (!bn) return reply_error(fd, 400, "Bad Request", "empty multipart boundary");

    char delim[220];
    int dn = snprintf(delim, sizeof delim, "--%s", boundary);
    const char *p = find_bytes(body, blen, delim, (size_t)dn);
    if (!p) return reply_error(fd, 400, "Bad Request", "malformed multipart body");

    char *audio = NULL;
    size_t alen = 0;
    char fmt[32] = "json", lang[32] = "";
    while (p) {
        p += dn;
        if (p + 2 <= body + blen && p[0] == '-' && p[1] == '-') break;  // closing
        if (p + 2 <= body + blen && p[0] == '\r' && p[1] == '\n') p += 2;
        const char *he = find_bytes(p, (size_t)(body + blen - p), "\r\n\r\n", 4);
        if (!he) break;
        size_t hn = (size_t)(he - p);
        const char *data = he + 4;
        const char *nx = find_bytes(data, (size_t)(body + blen - data), delim,
                                    (size_t)dn);
        if (!nx) break;
        size_t dlen = (size_t)(nx - data);
        if (dlen >= 2) dlen -= 2;              // CRLF before the delimiter
        char name[64], fname[256];
        part_value(p, hn, "name", name, sizeof name);
        part_value(p, hn, "filename", fname, sizeof fname);
        if (fname[0] || !strcmp(name, "file")) {
            unsigned char *na = malloc(dlen ? dlen : 1);
            if (!na) { free(audio); return reply_error(fd, 500, "Internal Server Error", "out of memory"); }
            memcpy(na, data, dlen);
            free(audio);
            audio = (char *)na;
            alen = dlen;
        } else if (!strcmp(name, "response_format")) {
            size_t k = dlen < sizeof fmt - 1 ? dlen : sizeof fmt - 1;
            memcpy(fmt, data, k);
            fmt[k] = 0;
        } else if (!strcmp(name, "language")) {
            size_t k = dlen < sizeof lang - 1 ? dlen : sizeof lang - 1;
            memcpy(lang, data, k);
            lang[k] = 0;
        }
        p = nx;
    }
    if (!audio || alen < 44) {
        free(audio);
        return reply_error(fd, 400, "Bad Request", "no WAV file part found");
    }

    const char *rt = getenv("XDG_RUNTIME_DIR");
    char tmpl[PATH_MAX];
    snprintf(tmpl, sizeof tmpl, "%s/kepler-asr-XXXXXX.wav",
             rt && *rt ? rt : "/tmp");
    int tfd = mkstemps(tmpl, 4);
    if (tfd < 0) {
        free(audio);
        return reply_error(fd, 500, "Internal Server Error", "cannot create temp file");
    }
    int bad = 0;
    size_t off = 0;
    while (off < alen) {
        ssize_t w = write(tfd, audio + off, alen - off);
        if (w <= 0) { bad = 1; break; }
        off += (size_t)w;
    }
    close(tfd);
    free(audio);
    if (bad) {
        unlink(tmpl);
        return reply_error(fd, 500, "Internal Server Error", "cannot write temp WAV");
    }

    AsrEngine *a = serve_asr();
    if (!a) {
        unlink(tmpl);
        return reply_error(fd, 503, "Service Unavailable",
                           g_asr_err[0] ? g_asr_err : "native ASR unavailable");
    }
    char err[512] = {0};
    char *text = asr_transcribe_wav(a, tmpl, err, sizeof err);
    asr_cost_refresh();
    unlink(tmpl);
    if (!text)
        return reply_error(fd, 422, "Unprocessable Entity",
                           err[0] ? err : "transcription failed");

    if (!strcmp(fmt, "text")) {
        swrite_s(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\n"
                     "Connection: close\r\n\r\n");
        if (*text) swrite_s(fd, text);
        swrite_s(fd, "\n");
        g_status = 200;
        free(text);
        return 0;
    }
    char *b = NULL;
    size_t n = 0, cap = 0;
    BUF_S(b, n, cap, "{\"text\":\"");
    json_escape_cat(&b, &n, &cap, text);
    if (!strcmp(fmt, "verbose_json")) {
        BUF_S(b, n, cap, "\",\"task\":\"transcribe\",\"language\":\"");
        json_escape_cat(&b, &n, &cap, lang[0] ? lang : "ru");
        BUF_S(b, n, cap, "\"}");
    } else {
        BUF_S(b, n, cap, "\"}");
    }
    BUF_C(b, n, cap, '\n');
    free(text);
    if (!b) return reply_error(fd, 500, "Internal Server Error", "out of memory");
    int rc = http_reply(fd, 200, "OK", b);
    free(b);
    return rc;
}

// ---- /v1/audio/speech -----------------------------------------------------

TtsEngine *g_tts;
int g_tts_tried;
static char g_tts_err[512];

static void tts_evicted(void *user, const char *name) {
    (void)name;
    if (g_tts == user) { tts_close(g_tts); g_tts = NULL; g_tts_tried = 0; }
}

TtsEngine *serve_tts(void) {
    if (!g_tts_tried) {
        const char *mp = getenv("KEPLER_TTS_ONNX");
        if (!mp || !*mp) mp = tts_default_model();
        long long need = mp && *mp ? slot_file_mb(mp) : 0;
        if (need <= 0 && mp && *mp) need = 1;
        char perr[512];
        if (g_pool && slot_pool_make_room(g_pool, need, 0, "llm", perr, sizeof perr)) {
            snprintf(g_tts_err, sizeof g_tts_err, "%s", perr);
            fprintf(stderr, "serve: native TTS unavailable: %s\n", g_tts_err);
            g_tts_tried = 1;
            return NULL;
        }
        g_tts_tried = 1;
        g_tts = tts_open(NULL, NULL, NULL, g_tts_err, sizeof g_tts_err);
        if (!g_tts)
            fprintf(stderr, "serve: native TTS unavailable: %s\n", g_tts_err);
        else {
            if (g_pool && slot_pool_add(g_pool, "tts", g_tts, tts_evicted,
                                        tts_ram_mb(g_tts), tts_vram_mb(g_tts), 0,
                                        perr, sizeof perr))
                fprintf(stderr, "serve: slot pool: tts not counted: %s\n", perr);
            fprintf(stderr, "serve: native TTS ready (own kernels, %d Hz)\n",
                    tts_rate(g_tts));
        }
    }
    return g_tts;
}

static void tts_cost_refresh(void) {
    if (g_pool && g_tts)
        slot_pool_update(g_pool, "tts", tts_ram_mb(g_tts), tts_vram_mb(g_tts));
}

static void put_le16(uint8_t *p, unsigned v) {
    p[0] = (uint8_t)(v & 0xff);
    p[1] = (uint8_t)((v >> 8) & 0xff);
}
static void put_le32(uint8_t *p, unsigned long v) {
    p[0] = (uint8_t)(v & 0xff);
    p[1] = (uint8_t)((v >> 8) & 0xff);
    p[2] = (uint8_t)((v >> 16) & 0xff);
    p[3] = (uint8_t)((v >> 24) & 0xff);
}

// Streamed speech: headers go out first, then each sentence is synthesized
// and written as soon as it is ready. The native TTS decoder itself streams
// in chunks, so the client hears the first part of a long sentence while the
// rest is still on the card. The body has no Content-Length and is closed by
// the connection (same as the other streaming endpoints); a WAV reader still
// wants sizes in the header, so they are the usual "unknown" 0xffffffff,
// which ffmpeg, mpv and browsers accept.
typedef struct {
    int fd;
    int failed;
} SpeechSink;

static int speech_chunk(void *ctx, const float *pcm, size_t n) {
    SpeechSink *s = ctx;
    short buf[4096];
    for (size_t pos = 0; pos < n; ) {
        size_t k = n - pos < sizeof buf / sizeof buf[0]
                   ? n - pos : sizeof buf / sizeof buf[0];
        for (size_t q = 0; q < k; q++) {
            double v = pcm[pos + q];
            if (v > 1) v = 1;
            if (v < -1) v = -1;
            buf[q] = (short)lrint(v * 32767.0);
        }
        if (swrite(s->fd, (const char *)buf, k * sizeof buf[0])) {
            s->failed = 1;
            return 1;
        }
        pos += k;
    }
    return 0;
}

static int speech_stream(int fd, TtsEngine *t, const char *text, int pcm_out) {
    int n = 0;
    char **sent = speech_split(text, &n);
    if (!sent) return reply_error(fd, 500, "Internal Server Error", "out of memory");
    if (!n) {
        speech_free(sent, n);
        return reply_error(fd, 422, "Unprocessable Entity", "nothing to speak");
    }
    // Same rule as chat: the voice clips fragments that are too short.
    speech_merge_short(sent, &n, 16);

    int rate = tts_rate(t);
    char ct[64], head[256];
    if (pcm_out) snprintf(ct, sizeof ct, "audio/pcm; rate=%d", rate);
    else         snprintf(ct, sizeof ct, "audio/wav");
    snprintf(head, sizeof head,
             "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nConnection: close\r\n\r\n", ct);
    int rc = swrite_s(fd, head);
    if (!rc) g_status = 200;
    if (!rc && !pcm_out) {
        uint8_t w[44];
        memset(w, 0, sizeof w);
        memcpy(w, "RIFF", 4);
        put_le32(w + 4, 0xffffffffu);
        memcpy(w + 8, "WAVEfmt ", 8);
        put_le32(w + 16, 16);
        put_le16(w + 20, 1);                    // PCM
        put_le16(w + 22, 1);                    // mono
        put_le32(w + 24, (unsigned long)rate);
        put_le32(w + 28, (unsigned long)rate * 2);
        put_le16(w + 32, 2);
        put_le16(w + 34, 16);
        memcpy(w + 36, "data", 4);
        put_le32(w + 40, 0xffffffffu);
        rc = swrite(fd, (const char *)w, sizeof w);
    }

    for (int i = 0; i < n && !rc; i++) {
        char err[512] = {0};
        SpeechSink sink = { fd, 0 };
        int srr = tts_synthesize_stream(t, sent[i], speech_chunk, &sink,
                                        err, sizeof err);
        if (srr < 0) {
            // The status line is long gone, so the only honest signal left is
            // a truncated body plus a log line; do not glue the next
            // sentence on as if nothing happened.
            fprintf(stderr, "serve: speech failed at '%s': %s\n",
                    sent[i], err[0] ? err : "synthesis failed");
            rc = -1;
            break;
        }
        if (sink.failed) rc = -1;
    }
    speech_free(sent, n);
    return rc;
}

int handle_speech(int fd, const char *body, size_t blen) {
    J obj = { body, body + blen };
    char *text = NULL;
    if (j_get_str(&obj, "input", &text) || !text || !*text) {
        free(text);
        return reply_error(fd, 400, "Bad Request", "missing 'input' text");
    }
    char *fmt = NULL;
    j_get_str(&obj, "response_format", &fmt);
    const char *rf = fmt && *fmt ? fmt : "wav";
    int pcm_out = !strcmp(rf, "pcm");
    if (!pcm_out && strcmp(rf, "wav")) {
        char msg[160];
        snprintf(msg, sizeof msg,
                 "response_format '%s' is not supported; use wav or pcm", rf);
        free(fmt);
        free(text);
        return reply_error(fd, 400, "Bad Request", msg);
    }
    double speed = j_get_num(&obj, "speed", 1.0);
    if (speed != 1.0) {
        free(fmt);
        free(text);
        return reply_error(fd, 400, "Bad Request",
                           "speed is not supported by the native VITS model");
    }
    free(fmt);

    TtsEngine *t = serve_tts();
    if (!t) {
        free(text);
        return reply_error(fd, 503, "Service Unavailable",
                           g_tts_err[0] ? g_tts_err : "native TTS unavailable");
    }
    if (j_get_bool(&obj, "stream", 0)) {
        int rc = speech_stream(fd, t, text, pcm_out);
        tts_cost_refresh();
        free(text);
        return rc;
    }
    float *pcm = NULL;
    size_t n = 0;
    char err[512] = {0};
    int synth_rc = tts_synthesize(t, text, &pcm, &n, err, sizeof err);
    tts_cost_refresh();
    if (synth_rc) {
        free(text);
        return reply_error(fd, 422, "Unprocessable Entity",
                           err[0] ? err : "synthesis failed");
    }
    free(text);
    int rate = tts_rate(t);

    short *s16 = malloc((n ? n : 1) * sizeof *s16);
    if (!s16) { free(pcm); return reply_error(fd, 500, "Internal Server Error", "out of memory"); }
    for (size_t i = 0; i < n; i++) {
        double v = pcm[i];
        if (v > 1) v = 1;
        if (v < -1) v = -1;
        s16[i] = (short)lrint(v * 32767.0);
    }
    free(pcm);
    size_t data = n * sizeof *s16;

    int rc;
    if (pcm_out) {
        char ct[64];
        snprintf(ct, sizeof ct, "audio/pcm; rate=%d", rate);
        rc = http_reply_bytes(fd, 200, "OK", ct, s16, data);
    } else {
        size_t total = 44 + data;
        uint8_t *wav = malloc(total ? total : 1);
        if (!wav) { free(s16); return reply_error(fd, 500, "Internal Server Error", "out of memory"); }
        memcpy(wav, "RIFF", 4);
        put_le32(wav + 4, (unsigned long)(36 + data));
        memcpy(wav + 8, "WAVEfmt ", 8);
        put_le32(wav + 16, 16);
        put_le16(wav + 20, 1);              // PCM
        put_le16(wav + 22, 1);              // mono
        put_le32(wav + 24, (unsigned long)rate);
        put_le32(wav + 28, (unsigned long)rate * 2);
        put_le16(wav + 32, 2);              // block align
        put_le16(wav + 34, 16);             // bits
        memcpy(wav + 36, "data", 4);
        put_le32(wav + 40, (unsigned long)data);
        memcpy(wav + 44, s16, data);
        rc = http_reply_bytes(fd, 200, "OK", "audio/wav", wav, total);
        free(wav);
    }
    free(s16);
    return rc;
}

