// chat_speak.c — spoken replies for the chat frontend.
//
// Markdown is flattened into speakable sentences (code blocks and tables are
// announced, not read), then one background thread turns the sentences into
// speech on the native VITS engine and writes PCM into the audio_output
// child. Synthesis and playback overlap sentence by sentence, and the reply
// path never waits for the voice.
#include "chat_internal.h"
#include "audio_output.h"
#include "gpu.h"
#include "tts.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---- small string buffer ---------------------------------------------------

typedef struct { char *p; size_t n, cap; } Buf;

static int buf_grow(Buf *b, size_t add) {
    if (b->n + add + 1 <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->n + add + 1) cap *= 2;
    char *np = realloc(b->p, cap);
    if (!np) return -1;
    b->p = np;
    b->cap = cap;
    return 0;
}

static int buf_add(Buf *b, const char *s, size_t n) {
    if (buf_grow(b, n)) return -1;
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
    return 0;
}

static int buf_str(Buf *b, const char *s) { return buf_add(b, s, strlen(s)); }

static int buf_ch(Buf *b, char c) { return buf_add(b, &c, 1); }

static int is_alpha(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}

// ---- markdown flattening ---------------------------------------------------

static const char *trim_left(const char *s) {
    while (*s == ' ' || *s == '\t') s++;
    return s;
}

static int blank_line(const char *s) {
    s = trim_left(s);
    return *s == 0 || *s == '\r';
}

static int table_line(const char *s) { return *trim_left(s) == '|'; }

// A rule under the header: |---|:---:|---|
static int table_rule(const char *s) {
    s = trim_left(s);
    if (*s != '|') return 0;
    for (; *s; s++)
        if (*s != '|' && *s != '-' && *s != ':' && *s != ' ' &&
            *s != '\t' && *s != '\r' && *s != '\n')
            return 0;
    return 1;
}

// Drop heading, quote and list markers from the start of a line.
static const char *line_body(const char *s) {
    s = trim_left(s);
    if (*s == '#') {
        while (*s == '#') s++;
        while (*s == ' ') s++;
        return s;
    }
    if (*s == '>') {
        s++;
        while (*s == ' ') s++;
        return s;
    }
    if ((s[0] == '-' || s[0] == '*' || s[0] == '+') && s[1] == ' ')
        return s + 2;
    const char *p = s;
    while (*p >= '0' && *p <= '9') p++;
    if (p > s && *p == '.' && p[1] == ' ') return p + 2;
    return s;
}

// Length of a bare URL at `s`, or 0.
static int url_len(const char *s) {
    if (strncmp(s, "http://", 7) && strncmp(s, "https://", 8)) return 0;
    const char *p = s;
    while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' &&
           *p != ')' && *p != '"' && *p != '\'')
        p++;
    return (int)(p - s);
}

// Length of a filesystem path worth replacing with "файл"/"file".
static int path_len(const char *s) {
    if (!(*s == '/' || (s[0] == '~' && s[1] == '/'))) return 0;
    const char *p = s;
    int slashes = 0;
    while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' &&
           *p != ')' && *p != ',' && *p != ';' && *p != '"') {
        if (*p == '/') slashes++;
        p++;
    }
    return slashes >= 2 && p - s >= 4 ? (int)(p - s) : 0;
}

// Strip inline markup from one line, keeping the words.
static int strip_inline(const char *s, int ru, Buf *o) {
    while (*s) {
        if (s[0] == '!' && s[1] == '[') {
            const char *close = strchr(s + 2, ']');
            const char *paren = close && close[1] == '(' ? strchr(close, ')') : NULL;
            if (close && paren) {
                if (buf_str(o, ru ? " изображение " : " image ")) return -1;
                s = paren + 1;
                continue;
            }
        }
        if (s[0] == '[') {
            const char *close = strchr(s + 1, ']');
            if (close && close[1] == '(') {
                const char *paren = strchr(close + 2, ')');
                if (paren) {
                    if (buf_add(o, s + 1, (size_t)(close - s - 1))) return -1;
                    s = paren + 1;
                    continue;
                }
            }
        }
        int u = url_len(s);
        if (u) {
            if (buf_str(o, ru ? " ссылка " : " link ")) return -1;
            s += u;
            continue;
        }
        int path = path_len(s);
        if (path) {
            if (buf_str(o, ru ? " файл " : " file ")) return -1;
            s += path;
            continue;
        }
        if (s[0] == '<' && (is_alpha((unsigned char)s[1]) || s[1] == '/')) {
            const char *gt = strchr(s, '>');
            if (gt && gt - s <= 64) {
                s = gt + 1;
                continue;
            }
        }
        char c = *s++;
        if (c == '*' || c == '`' || c == '_' || c == '~') continue;
        if (buf_ch(o, c)) return -1;
    }
    return 0;
}

static char **split_lines(const char *md, int *out_n) {
    int n = 0, cap = 0;
    char **v = NULL;
    const char *p = md ? md : "";
    while (*p || p == md) {
        const char *e = strchr(p, '\n');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        if (len && p[len - 1] == '\r') len--;
        char *line = malloc(len + 1);
        if (!line) goto fail;
        memcpy(line, p, len);
        line[len] = 0;
        if (n + 2 > cap) {
            cap = cap ? cap * 2 : 32;
            char **nv = realloc(v, (size_t)cap * sizeof *v);
            if (!nv) { free(line); goto fail; }
            v = nv;
        }
        v[n++] = line;
        if (!e) break;
        p = e + 1;
    }
    if (!v) {
        v = malloc(sizeof *v);
        if (!v) return NULL;
    }
    v[n] = NULL;
    *out_n = n;
    return v;
fail:
    for (int i = 0; i < n; i++) free(v[i]);
    free(v);
    return NULL;
}

static void free_lines(char **v, int n) {
    for (int i = 0; i < n; i++) free(v[i]);
    free(v);
}

// Markdown -> plain speakable text. Never fails for empty input.
char *chat_speak_prepare(const char *md, const char *lang) {
    int ru = lang && !strcmp(lang, "ru");
    int nline = 0;
    char **lines = split_lines(md, &nline);
    if (!lines) return NULL;
    Buf out = {0};
    int in_code = 0;

    for (int i = 0; i < nline; i++) {
        const char *t = trim_left(lines[i]);
        if (!strncmp(t, "```", 3)) {
            if (!in_code && buf_str(&out, ru ? " Пример кода. " : " Code example. "))
                goto oom;
            in_code = !in_code;
            continue;
        }
        if (in_code) continue;
        if (table_line(lines[i])) {
            int j = i;
            while (j < nline && table_line(lines[j])) j++;
            int rows = j - i - 1;              // the header is not read
            if (i + 1 < j && table_rule(lines[i + 1])) rows--;
            if (rows < 0) rows = 0;
            char msg[96];
            if (ru) snprintf(msg, sizeof msg, " Таблица, %d строк. ", rows);
            else snprintf(msg, sizeof msg, " Table, %d rows. ", rows);
            if (buf_str(&out, msg)) goto oom;
            i = j - 1;
            continue;
        }
        if (blank_line(lines[i])) {
            if (out.n && out.p[out.n - 1] != '\n' && buf_ch(&out, '\n')) {
                free(out.p);
                goto oom;
            }
            continue;
        }
        Buf line = {0};
        if (strip_inline(line_body(lines[i]), ru, &line)) {
            free(line.p);
            goto oom;
        }
        while (line.n && (line.p[line.n - 1] == ' ' || line.p[line.n - 1] == '\t'))
            line.n--;
        if (line.p) line.p[line.n] = 0;
        if (line.n) {
            if (out.n && out.p[out.n - 1] != '\n' && buf_ch(&out, ' ')) {
                free(line.p);
                goto oom;
            }
            if (buf_add(&out, line.p, line.n) || buf_ch(&out, '\n')) {
                free(line.p);
                goto oom;
            }
        }
        free(line.p);
    }
    free_lines(lines, nline);
    if (!out.p) {
        out.p = calloc(1, 1);
        if (out.p) return out.p;
        return NULL;
    }
    return out.p;
oom:
    free_lines(lines, nline);
    free(out.p);
    return NULL;
}

// ---- sentence splitting ----------------------------------------------------

typedef struct { char **v; int n, cap; } Sent;

static int sent_push(Sent *s, const char *p, size_t len) {
    while (len && (p[0] == ' ' || p[0] == '\t' || p[0] == '\n' || p[0] == '\r')) {
        p++;
        len--;
    }
    while (len && (p[len - 1] == ' ' || p[len - 1] == '\t' ||
                   p[len - 1] == '\n' || p[len - 1] == '\r'))
        len--;
    int words = 0;
    for (size_t i = 0; i < len; i++)
        if (is_alpha((unsigned char)p[i])) words++;
    if (len < 2 || !words) return 0;      // "---", "1." and the like
    if (s->n + 2 > s->cap) {
        int cap = s->cap ? s->cap * 2 : 16;
        char **nv = realloc(s->v, (size_t)cap * sizeof *nv);
        if (!nv) return -1;
        s->v = nv;
        s->cap = cap;
    }
    char *one = malloc(len + 1);
    if (!one) return -1;
    memcpy(one, p, len);
    one[len] = 0;
    s->v[s->n++] = one;
    return 0;
}

// Lowercase test for the start of the next word: an ASCII letter or a
// Cyrillic one. A lowercase continue means the dot was an abbreviation, not
// the end of a sentence.
static int lower_at(const char *s, size_t len, size_t i) {
    unsigned char c = (unsigned char)s[i];
    if (c >= 'a' && c <= 'z') return 1;
    if (i + 1 >= len) return 0;
    unsigned char d = (unsigned char)s[i + 1];
    if (c == 0xd0) return (d >= 0xb0 && d <= 0xbf) || d == 0x91;  // а-п, ё
    if (c == 0xd1) return (d >= 0x80 && d <= 0x8f) || d == 0x91;  // р-я, ё
    return 0;
}

// Is this byte an opening/trailing quote or bracket that belongs to the
// sentence just ended?
static int closing_char(unsigned char c) {
    return c == '"' || c == '\'' || c == ')' || c == ']' || c == 0xbb /* » */ ||
           c == 0x94 || c == 0x9d;  // UTF-8 tails of “ ”
}

char **chat_speak_sentences(const char *md, const char *lang, int *out_n) {
    if (out_n) *out_n = 0;
    char *clean = chat_speak_prepare(md, lang);
    if (!clean) return NULL;
    Sent s = {0};
    size_t len = strlen(clean), seg = 0, i = 0, soft = 0;
    while (i < len) {
        unsigned char c = (unsigned char)clean[i];
        size_t plen = 1;
        int punct = c == '.' || c == '!' || c == '?' || c == '\n';
        if (c == 0xe2 && i + 2 < len && (unsigned char)clean[i + 1] == 0x80 &&
            (unsigned char)clean[i + 2] == 0xa6) {   // …
            punct = 1;
            plen = 3;
        }
        // A soft break inside a long sentence: the vocoder holds roughly
        // 90 MB of device memory per second of audio, so an utterance must
        // stay near four seconds. Commas and dashes make the cut natural.
        if (c == ',' || c == ';' || c == ':') soft = i + 1;
        if (c == 0xe2 && i + 2 < len && (unsigned char)clean[i + 1] == 0x80 &&
            (unsigned char)clean[i + 2] == 0x94) soft = i + 3;   // —
        if (punct) {
            size_t j = i + plen;
            while (j < len && closing_char((unsigned char)clean[j])) j++;
            size_t k = j;
            while (k < len && (clean[k] == ' ' || clean[k] == '\t')) k++;
            int brk = 1;
            if (c == '.') {
                if (i > 0 && clean[i - 1] >= '0' && clean[i - 1] <= '9' &&
                    k < len && clean[k] >= '0' && clean[k] <= '9')
                    brk = 0;                  // 3.14
                else if (j < len && is_alpha((unsigned char)clean[j]))
                    brk = 0;                  // т.д., e.g.
                else if (k < len && lower_at(clean, len, k))
                    brk = 0;                  // an abbreviation, not an end
            }
            if (brk) {
                if (sent_push(&s, clean + seg, i + plen - seg)) goto oom;
                seg = j;
                i = j;
                continue;
            }
        }
        // About 36 characters (72 bytes, ~3 s of speech) is what a 2 GB card
        // can take next to the desktop and the weights; a word may overshoot
        // the cap by its own length. Prefer the last comma if it is not too
        // far back; otherwise cut at the space.
        if (c == ' ' && i - seg >= 72) {
            size_t cut = (soft > seg + 36 && soft <= i) ? soft : i;
            if (sent_push(&s, clean + seg, cut - seg)) goto oom;
            seg = cut;
            soft = 0;
        }
        // No spaces at all (a long URL): a hard cap keeps the graph small.
        if (i - seg >= 220) {
            if (sent_push(&s, clean + seg, i - seg)) goto oom;
            seg = i;
            soft = 0;
        }
        i += plen;
    }
    if (seg < len && sent_push(&s, clean + seg, len - seg)) goto oom;
    free(clean);
    if (!s.v) {
        s.v = malloc(sizeof *s.v);
        if (!s.v) return NULL;
    }
    s.v[s.n] = NULL;
    if (out_n) *out_n = s.n;
    return s.v;
oom:
    free(clean);
    for (int i2 = 0; i2 < s.n; i2++) free(s.v[i2]);
    free(s.v);
    return NULL;
}

void chat_speak_free(char **v, int n) {
    if (!v) return;
    for (int i = 0; i < n; i++) free(v[i]);
    free(v);
}

static size_t utf8_chars(const char *s) {
    size_t n = 0;
    for (; *s; s++)
        if (((unsigned char)*s & 0xc0) != 0x80) n++;
    return n;
}

// Join neighbours until every chunk is at least `min` characters. The voice
// (utrobinmv ru VITS) needs a few words of context: a lone "Да." comes out
// silent and "Понял." loses its first consonant. onnxruntime fed with the
// same ids behaves the same way, so this is the model, not our executor.
void chat_speak_merge_short(char **v, int *pn, int min) {
    if (!v || !pn || min <= 0) return;
    int n = *pn;
    for (int i = 0; i + 1 < n; ) {
        if (utf8_chars(v[i]) >= (size_t)min) { i++; continue; }
        size_t al = strlen(v[i]), bl = strlen(v[i + 1]);
        char *j = malloc(al + bl + 2);
        if (!j) { i++; continue; }
        memcpy(j, v[i], al);
        j[al] = ' ';
        memcpy(j + al + 1, v[i + 1], bl + 1);
        free(v[i]);
        free(v[i + 1]);
        v[i] = j;
        memmove(&v[i + 1], &v[i + 2], (size_t)(n - i - 1) * sizeof *v);
        n--;
    }
    if (n > 1 && utf8_chars(v[n - 1]) < (size_t)min) {
        size_t al = strlen(v[n - 2]), bl = strlen(v[n - 1]);
        char *j = malloc(al + bl + 2);
        if (j) {
            memcpy(j, v[n - 2], al);
            j[al] = ' ';
            memcpy(j + al + 1, v[n - 1], bl + 1);
            free(v[n - 2]);
            free(v[n - 1]);
            v[n - 2] = j;
            v[n - 1] = NULL;
            n--;
        }
    }
    *pn = n;
}

// ---- background playback ---------------------------------------------------

typedef struct {
    pthread_mutex_t m;
    pthread_cond_t cv;
    char *job;                 // pending utterance (owned)
    char model[512];           // TTS directory for the queued job
    char lang[8];
    int max_chars;
    int stop, quit, busy, thread_started;
    pthread_t thread;
} SpeakState;

static SpeakState g_s = {
    .m = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
};

static int stop_requested(void) {
    pthread_mutex_lock(&g_s.m);
    int v = g_s.stop;
    pthread_mutex_unlock(&g_s.m);
    return v;
}

static double since(const struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(t1.tv_sec - t0->tv_sec) +
           (double)(t1.tv_nsec - t0->tv_nsec) / 1e9;
}

// Open the model lazily and keep it warm between replies.
static TtsEngine *engine_for(TtsEngine **slot, char *cur, size_t cap,
                             const char *model) {
    if (*slot && !strcmp(cur, model)) return *slot;
    if (*slot) tts_close(*slot);
    *slot = NULL;
    cur[0] = 0;
    char err[256] = "";
    TtsEngine *nt = tts_open(model[0] ? model : NULL, NULL, NULL, err, sizeof err);
    if (!nt) {
        fprintf(stderr, "speak: %s\n",
                err[0] ? err : "TTS model not found (speak_model / KEPLER_TTS_ONNX)");
        return NULL;
    }
    snprintf(cur, cap, "%s", model);
    *slot = nt;
    return nt;
}

static int synthesize_and_play(TtsEngine **slot, char *cur, size_t cap,
                               const char *model, const char *lang,
                               const char *text, int max_chars) {
    int n = 0;
    char **sent = chat_speak_sentences(text, lang, &n);
    if (!sent) return -1;
    if (!n) {
        chat_speak_free(sent, n);
        return 0;
    }
    if (max_chars > 0) {
        int total = 0, keep = 0;
        while (keep < n) {
            int l = (int)strlen(sent[keep]);
            if (total + l > max_chars) break;
            total += l;
            keep++;
        }
        if (keep <= 0) keep = 1;
        if (keep < n) {
            fprintf(stderr, "speak: voice limited to %d of %d sentences (speak_max)\n",
                    keep, n);
            for (int i = keep; i < n; i++) free(sent[i]);
            n = keep;
        }
    }

    // The voice needs a few words of context: a lone "Да." is silent and
    // "Понял." loses its first consonant. Feeding the same ids to
    // onnxruntime gives the same result, so this is the model, not the
    // executor; the cure is to never hand it a fragment that short.
    chat_speak_merge_short(sent, &n, 16);

    TtsEngine *tts = engine_for(slot, cur, cap, model);
    if (!tts) {
        chat_speak_free(sent, n);
        return -1;
    }
    int rate = tts_rate(tts);
    // Fail before spending seconds on synthesis: a machine without a player
    // should say so once, not after the first sentence is ready.
    AudioOutput *ao = audio_output_open(rate, 1);
    if (!ao) {
        fprintf(stderr, "speak: %s\n", audio_output_error());
        chat_speak_free(sent, n);
        return -1;
    }
    int rc = 0;
    double first = -1;
    struct timespec t0;
    if (getenv("TTS_TIMING")) clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < n && !stop_requested(); i++) {
        float *pcm = NULL;
        size_t ns = 0;
        char err[256] = "";
        if (tts_synthesize(tts, sent[i], &pcm, &ns, err, sizeof err)) {
            // A failed run can leave the executor half-filled (OOM in the
            // middle of the graph), so drop it instead of reusing it for the
            // next sentence; the next request opens a fresh engine.
            fprintf(stderr, "speak: %s\n", err);
            if (strstr(err, "out of memory"))
                fprintf(stderr, "speak: not enough VRAM for the voice while the model "
                                "is loaded (a remote or CPU model leaves the card free)\n");
            free(pcm);
            tts_close(tts);
            *slot = NULL;
            cur[0] = 0;
            rc = -1;
            break;
        }
        short buf[1600];
        size_t pos = 0;
        while (pos < ns && !stop_requested()) {
            size_t k = ns - pos < sizeof buf / sizeof buf[0]
                       ? ns - pos : sizeof buf / sizeof buf[0];
            for (size_t q = 0; q < k; q++) {
                float v = pcm[pos + q];
                if (v > 1.0f) v = 1.0f;
                if (v < -1.0f) v = -1.0f;
                buf[q] = (short)lrintf(v * 32767.0f);
            }
            if (audio_output_write(ao, buf, (int)k)) {
                fprintf(stderr, "speak: %s\n", audio_output_error());
                rc = -1;
                break;
            }
            pos += k;
            if (first < 0 && getenv("TTS_TIMING")) first = since(&t0);
        }
        free(pcm);
        // A short breath between chunks: the graph cannot synthesize a whole
        // long sentence at once on this card, and without the gap the last
        // word of one chunk and the first of the next run together.
        if (i + 1 < n && !stop_requested()) {
            short silence[1600] = {0};
            int gap = rate / 8;             // 125 ms
            while (gap > 0 && !stop_requested()) {
                int k = gap < (int)(sizeof silence / sizeof silence[0])
                        ? gap : (int)(sizeof silence / sizeof silence[0]);
                silence[0] = 0;
                if (audio_output_write(ao, silence, k)) break;
                gap -= k;
            }
        }
    }
    audio_output_close(ao);
    if (getenv("TTS_TIMING")) {
        fprintf(stderr, "[speak_t] first %.3f s, total %.3f s, %d sentence(s)%s\n",
                first < 0 ? 0.0 : first, since(&t0), n,
                stop_requested() ? ", stopped" : "");
    }
    chat_speak_free(sent, n);
    return rc;
}

static void *speak_worker(void *arg) {
    (void)arg;
    // A worker that shares the process context must bind it to this thread;
    // -1 means the context does not exist yet and the engine may create it.
    gpu_bind_thread();
    TtsEngine *tts = NULL;
    char cur[512] = "";
    for (;;) {
        pthread_mutex_lock(&g_s.m);
        while (!g_s.job && !g_s.quit) pthread_cond_wait(&g_s.cv, &g_s.m);
        if (g_s.quit) {
            pthread_mutex_unlock(&g_s.m);
            break;
        }
        char *text = g_s.job;
        g_s.job = NULL;
        char model[512], lang[8];
        snprintf(model, sizeof model, "%s", g_s.model);
        snprintf(lang, sizeof lang, "%s", g_s.lang);
        int maxc = g_s.max_chars;
        pthread_mutex_unlock(&g_s.m);

        synthesize_and_play(&tts, cur, sizeof cur, model, lang, text, maxc);
        free(text);

        pthread_mutex_lock(&g_s.m);
        g_s.busy = 0;
        pthread_mutex_unlock(&g_s.m);
    }
    if (tts) tts_close(tts);
    return NULL;
}

// Queue `text` for playback. 0 = queued, 1 = busy/empty, -1 = thread error.
int chat_speak_play(const ChatConfig *cfg, const char *text) {
    if (!text || !*text) return 1;
    pthread_mutex_lock(&g_s.m);
    if (g_s.busy || g_s.job) {
        pthread_mutex_unlock(&g_s.m);
        return 1;
    }
    if (!g_s.thread_started) {
        if (pthread_create(&g_s.thread, NULL, speak_worker, NULL)) {
            pthread_mutex_unlock(&g_s.m);
            return -1;
        }
        g_s.thread_started = 1;
    }
    g_s.job = strdup(text);
    if (!g_s.job) {
        pthread_mutex_unlock(&g_s.m);
        return -1;
    }
    snprintf(g_s.model, sizeof g_s.model, "%s", cfg ? cfg->speak_model : "");
    snprintf(g_s.lang, sizeof g_s.lang, "%s", cfg && cfg->lang[0] ? cfg->lang : "en");
    g_s.max_chars = cfg ? cfg->speak_max : 0;
    g_s.stop = 0;
    g_s.busy = 1;
    pthread_cond_signal(&g_s.cv);
    pthread_mutex_unlock(&g_s.m);
    return 0;
}

// Ask the worker to stop. Returns 1 when something was playing or queued.
int chat_speak_stop(void) {
    int was;
    pthread_mutex_lock(&g_s.m);
    was = g_s.busy;
    g_s.stop = 1;
    if (g_s.job) {                 // still queued: cancel it outright
        free(g_s.job);
        g_s.job = NULL;
        g_s.busy = 0;
    }
    pthread_mutex_unlock(&g_s.m);
    return was;
}

// Block until nothing is queued or playing. Used by one-shot mode (-p --speak
// --speak-auto), where main must not exit before the child has played the
// reply; the interactive REPL never waits.
void chat_speak_wait(void) {
    struct timespec ts = { 0, 50 * 1000 * 1000 };
    while (chat_speak_busy()) nanosleep(&ts, NULL);
}

int chat_speak_busy(void) {
    pthread_mutex_lock(&g_s.m);
    int b = g_s.busy;
    pthread_mutex_unlock(&g_s.m);
    return b;
}

void chat_speak_shutdown(void) {
    pthread_mutex_lock(&g_s.m);
    g_s.quit = 1;
    g_s.stop = 1;
    free(g_s.job);
    g_s.job = NULL;
    g_s.busy = 0;
    int started = g_s.thread_started;
    pthread_cond_broadcast(&g_s.cv);
    pthread_mutex_unlock(&g_s.m);
    if (started) pthread_join(g_s.thread, NULL);
    g_s.thread_started = 0;
    g_s.quit = 0;
}
