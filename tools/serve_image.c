// serve_image.c — image/audio content decoding and lazy vision projector
// loading for the HTTP server.
#include "serve_internal.h"
#include "slots.h"
#include "vision.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

VisionEngine *g_vis;
char g_mmproj[PATH_MAX];

// ---- image inputs ----------------------------------------------------------

// Temp files created for this request; unlinked once the reply is written.
static void imgtemps_add(ImgTemps *t, char *p) {
    if (t->n == t->cap) {
        int cap = t->cap ? t->cap * 2 : 4;
        char **v = realloc(t->v, sizeof(char *) * (size_t)cap);
        if (!v) { free(p); return; }
        t->v = v; t->cap = cap;
    }
    t->v[t->n++] = p;
}
void imgtemps_clear(ImgTemps *t) {
    for (int i = 0; i < t->n; i++) { unlink(t->v[i]); free(t->v[i]); }
    free(t->v);
    t->v = NULL; t->n = t->cap = 0;
}

static int b64val(int c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}
static unsigned char *b64_decode(const char *s, size_t len, size_t *out) {
    unsigned char *b = malloc(len / 4 * 3 + 3);
    if (!b) return NULL;
    size_t n = 0;
    int acc = 0, bits = 0;
    for (size_t i = 0; i < len; i++) {
        int c = (unsigned char)s[i];
        if (c == '=') break;
        int v = b64val(c);
        if (v < 0) continue;          // whitespace, newlines
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) { bits -= 8; b[n++] = (unsigned char)(acc >> bits); }
    }
    *out = n;
    return b;
}

// Write image bytes to a temp file. The extension does not matter: stb_image
// sniffs the container. Returns a tracked path, or NULL.
static char *img_write_temp(const unsigned char *data, size_t n, ImgTemps *t) {
    const char *dir = getenv("XDG_RUNTIME_DIR");
    if (!dir || !*dir) dir = "/tmp";
    char path[PATH_MAX];
    snprintf(path, sizeof path, "%s/kepler-api-img-%d-%d.img", dir, (int)getpid(), t->n);
    FILE *f = fopen(path, "wb");
    if (!f) return NULL;
    int bad = fwrite(data, 1, n, f) != n || fclose(f) != 0;
    if (bad) { unlink(path); return NULL; }
    imgtemps_add(t, strdup(path));
    return strdup(path);
}

// data:image/...;base64,XXXX, or a plain / file:// path. http(s) URLs are not
// fetched by the server; a client can download and send base64 instead.
static char *img_from_url(const char *url, ImgTemps *t) {
    if (!url || !*url) return NULL;
    if (!strncmp(url, "data:", 5)) {
        const char *comma = strchr(url, ',');
        if (!comma || !strstr(url, ";base64")) return NULL;
        size_t n = 0;
        unsigned char *b = b64_decode(comma + 1, strlen(comma + 1), &n);
        if (!b || !n) { free(b); return NULL; }
        char *p = img_write_temp(b, n, t);
        free(b);
        return p;
    }
    const char *p = !strncmp(url, "file://", 7) ? url + 7 : url;
    struct stat st;
    if (stat(p, &st) == 0 && S_ISREG(st.st_mode)) return strdup(p);
    return NULL;
}

// input_audio arrives as base64 PCM in a container the client names. Write it
// to a temp WAV (the ASR engine reads a path) and hand back the transcript.
static char *audio_temp(const unsigned char *b, size_t n) {
    const char *rt = getenv("XDG_RUNTIME_DIR");
    char tmpl[PATH_MAX];
    snprintf(tmpl, sizeof tmpl, "%s/kepler-api-audio-XXXXXX.wav",
             rt && *rt ? rt : "/tmp");
    int fd = mkstemps(tmpl, 4);
    if (fd < 0) return NULL;
    size_t off = 0;
    int bad = 0;
    while (off < n) {
        ssize_t w = write(fd, b + off, n - off);
        if (w <= 0) { bad = 1; break; }
        off += (size_t)w;
    }
    if (close(fd)) bad = 1;
    if (bad) { unlink(tmpl); return NULL; }
    return strdup(tmpl);
}

static void audio_part(SB *b, J *el) {
    J a;
    if (j_find_key(el, "input_audio", &a) && j_find_key(el, "audio", &a)) return;
    char *data = NULL, *fmt = NULL;
    j_get_str(&a, "data", &data);
    j_get_str(&a, "format", &fmt);       // advisory: the bytes carry the container
    free(fmt);
    if (!data) return;
    const char *d = data;
    const char *comma = strstr(data, ";base64,");   // tolerate data URLs
    if (comma) d = comma + 8;
    size_t n = 0;
    unsigned char *raw = b64_decode(d, strlen(d), &n);
    free(data);
    if (!raw || !n) {
        free(raw);
        kl_buf_s(b, "[audio: could not decode]");
        return;
    }
    char *path = audio_temp(raw, n);
    free(raw);
    if (!path) { kl_buf_s(b, "[audio: could not store]"); return; }
    AsrEngine *asr = serve_asr();
    char err[256] = {0};
    char *text = asr ? asr_transcribe_wav(asr, path, err, sizeof err) : NULL;
    asr_cost_refresh();
    unlink(path);
    free(path);
    if (text) {
        kl_buf_s(b, text);
        free(text);
    } else {
        fprintf(stderr, "serve: input_audio: %s\n",
                asr ? (err[0] ? err : "transcription failed") : "ASR unavailable");
        kl_buf_s(b, "[audio: transcription unavailable]");
    }
}

// Message content as one string. `content` may be a plain string or an OpenAI
// content array; image parts become RT_IMG markers pointing at temp files
// and input_audio parts are transcribed into text in place.
// Ollama's `images` array (bare base64) is appended the same way. Returns NULL
// for an empty message.
char *msg_content(J *m, ImgTemps *t) {
    SB b = {0};
    J c;
    if (!j_find_key(m, "content", &c)) {
        int pk = j_peek(&c);
        if (pk == '"') {
            char *s = j_str(&c);
            if (s) { kl_buf_s(&b, s); free(s); }
        } else if (pk == '[') {
            J el;
            while (!j_arr_next(&c, &el)) {
                char *type = NULL;
                j_get_str(&el, "type", &type);
                if (!type || !strcmp(type, "text") || !strcmp(type, "input_text")) {
                    char *txt = NULL;
                    j_get_str(&el, "text", &txt);
                    if (txt) { kl_buf_s(&b, txt); free(txt); }
                } else if (!strcmp(type, "input_audio") || !strcmp(type, "audio")) {
                    audio_part(&b, &el);
                } else if (!strcmp(type, "image_url") || !strcmp(type, "input_image") ||
                           !strcmp(type, "image")) {
                    J iu;
                    char *url = NULL;
                    if (!j_find_key(&el, "image_url", &iu)) {
                        if (j_peek(&iu) == '{') j_get_str(&iu, "url", &url);
                        else url = j_str(&iu);
                    }
                    if (!url) j_get_str(&el, "image_url", &url);
                    if (url) {
                        char *path = img_from_url(url, t);
                        if (path) {
                            kl_buf_s(&b, RT_IMG_OPEN);
                            kl_buf_s(&b, path);
                            kl_buf_s(&b, RT_IMG_CLOSE);
                        }
                        free(path);
                        free(url);
                    }
                }
                free(type);
            }
        }
    }
    append_images(m, t, &b);
    return b.p;
}

// Append Ollama-style `images` (bare base64 strings) to a prompt buffer as
// RT_IMG markers, writing each decoded image to a temp file.
void append_images(J *m, ImgTemps *t, SB *b) {
    J imgs;
    if (j_find_key(m, "images", &imgs)) return;
    J el;
    while (!j_arr_next(&imgs, &el)) {
        char *s = j_str(&el);
        if (!s) continue;
        size_t n = 0;
        unsigned char *raw = b64_decode(s, strlen(s), &n);
        if (raw && n) {
            char *path = img_write_temp(raw, n, t);
            if (path) {
                kl_buf_s(b, RT_IMG_OPEN);
                kl_buf_s(b, path);
                kl_buf_s(b, RT_IMG_CLOSE);
                free(path);
            }
        }
        free(raw);
        free(s);
    }
}

// Load the projector on first use and verify it matches the model.
static void vision_evicted(void *user, const char *name) {
    (void)name;
    if (g_vis == user) { vision_free(g_vis); g_vis = NULL; }
}

int serve_vision_ensure(Runtime *rt) {
    if (g_vis) return 0;
    if (!g_mmproj[0]) return -1;
    long long need = slot_file_mb(g_mmproj);
    char perr[256];
    if (g_pool && slot_pool_make_room(g_pool, need, 0, "llm", perr, sizeof perr)) {
        fprintf(stderr, "serve: vision unavailable: %s\n", perr);
        return -1;
    }
    g_vis = vision_load(g_mmproj);
    if (!g_vis) {
        fprintf(stderr, "serve: vision %s: %s\n", g_mmproj, vision_error());
        return -1;
    }
    if (vision_text_dim(g_vis) != rt_n_embd(rt)) {
        fprintf(stderr, "serve: vision output %d != model embedding %d\n",
                vision_text_dim(g_vis), rt_n_embd(rt));
        vision_free(g_vis);
        g_vis = NULL;
        return -1;
    }
    const int g4 = rt_is_gemma4(rt);
    if (g4 != (vision_arch(g_vis) == VISION_ARCH_GEMMA4V)) {
        fprintf(stderr, "serve: vision %s: projector architecture does not match %s\n",
                g_mmproj, g4 ? "Gemma 4 (gemma4v)" : "Qwen3.5-VL (qwen3vl_merger)");
        vision_free(g_vis);
        g_vis = NULL;
        return -1;
    }
    if (g_pool && slot_pool_add(g_pool, "vision", g_vis, vision_evicted,
                                vision_ram_mb(g_vis), 0, 0, perr, sizeof perr))
        fprintf(stderr, "serve: slot pool: vision not counted: %s\n", perr);
    fprintf(stderr, "serve: vision model ready (%s)\n", g_mmproj);
    return 0;
}

