// audio.c — native audio encoder shell: loading, discovery, WAV input and the
// slot registry. The architecture-specific tower lives in audio_gemma4.c.
#include "audio.h"
#include "audio_internal.h"
#include "gguf.h"
#include "qfmt.h"
#include "manifest.h"
#include "model_dir.h"
#include "families.h"
#include "pipelines.h"
#include "clocksub.h"
#include "slots.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char g_err[192];

const char *audio_last_error(void) { return g_err; }

void audio_set_error(const char *what, const char *name) {
    snprintf(g_err, sizeof g_err, "%s%s%s", what, name ? ": " : "",
             name ? name : "");
}

float *audio_load_f32(GgufFile *g, const char *name, size_t want) {
    GgufTensor *t = gguf_find(g, name);
    if (!t) { audio_set_error("missing tensor", name); return NULL; }
    size_t n = 1;
    for (uint32_t i = 0; i < t->nd; i++) n *= (size_t)t->dims[i];
    if (want && n != want) { audio_set_error("tensor size mismatch", name); return NULL; }
    if (t->type != GG_F32) { audio_set_error("tensor is not F32", name); return NULL; }
    float *p = malloc(n * sizeof *p);
    if (!p) { audio_set_error("out of memory", name); return NULL; }
    memcpy(p, gguf_tensor_data(g, t), n * sizeof *p);
    return p;
}

float *audio_load_f32_opt(GgufFile *g, const char *name, size_t want) {
    if (!gguf_find(g, name)) return NULL;
    return audio_load_f32(g, name, want);
}

// Convert an F16/F32 GGUF matrix to row-major F32 [rows][cols]. The GGUF
// tensor has dims [cols, rows] for a linear weight.
float *audio_load_mat(GgufFile *g, const char *name, int rows, int cols) {
    GgufTensor *t = gguf_find(g, name);
    if (!t) { audio_set_error("missing tensor", name); return NULL; }
    size_t n = 1;
    for (uint32_t i = 0; i < t->nd; i++) n *= (size_t)t->dims[i];
    if ((size_t)rows * (size_t)cols != n) {
        audio_set_error("tensor shape mismatch", name);
        return NULL;
    }
    const uint8_t *src = gguf_tensor_data(g, t);
    float *p = malloc(n * sizeof *p);
    if (!p) { audio_set_error("out of memory", name); return NULL; }
    if (t->type == GG_F32) {
        memcpy(p, src, n * sizeof *p);
    } else if (t->type == GG_F16) {
        const uint16_t *h = (const uint16_t *)src;
        for (size_t i = 0; i < n; i++) p[i] = qf_half2float(h[i]);
    } else {
        audio_set_error("unsupported tensor type", name);
        free(p);
        return NULL;
    }
    return p;
}

float *audio_load_mat_opt(GgufFile *g, const char *name, int rows, int cols) {
    if (!gguf_find(g, name)) return NULL;
    return audio_load_mat(g, name, rows, cols);
}

// Resolve a model directory / mmproj file to the actual GGUF path. Mirrors
// vision_mmproj_path: a manifest of another kind is an error, not a guess.
static const char *audio_mmproj_path(const char *path, char *out, size_t cap) {
    char mpath[1024], merr[256];
    const char *mfp = model_manifest_path(path, "KEPLER_AUDIO_MANIFEST",
                                          mpath, sizeof mpath);
    KeplerManifest mf;
    int rc = manifest_load(&mf, mfp, merr, sizeof merr);
    if (rc < 0) { audio_set_error("manifest", merr); return NULL; }
    if (rc > 0) {
        if (!model_is_dir(path)) snprintf(out, cap, "%s", path);
        else model_side_path(path, "mmproj.gguf", out, cap);
        return out;
    }
    if (model_check_manifest(mfp, &mf, "audio", g_err, sizeof g_err) < 0) {
        manifest_free(&mf);
        return NULL;
    }
    const char *name = manifest_get(&mf, "mmproj");
    if (name && *name) model_side_path(path, name, out, cap);
    else if (model_is_dir(path)) model_side_path(path, "mmproj.gguf", out, cap);
    else snprintf(out, cap, "%s", path);
    manifest_free(&mf);
    return out;
}

const char *audio_default_mmproj(void) {
    const KllmPipelineKind *k = kllm_pipeline_find("audio");
    if (!k) return NULL;
    const char *e = getenv(k->env_model);
    if (e && *e) return e;
    static char buf[1024];
    if (kllm_pipeline_find_installed(k, buf, sizeof buf)) return buf;
    return NULL;
}

static int audio_peek(const char *mmproj_path, int *dim, int *arch_out,
                      char *err, size_t errcap) {
    if (dim) *dim = 0;
    if (arch_out) *arch_out = -1;
    char resolved[1024];
    g_err[0] = 0;
    const char *rp = audio_mmproj_path(mmproj_path, resolved, sizeof resolved);
    if (!rp) {
        if (err) snprintf(err, errcap, "%s", g_err[0] ? g_err : "cannot resolve mmproj");
        return -1;
    }
    GgufFile g;
    if (gguf_open(&g, rp)) {
        if (err) snprintf(err, errcap, "cannot open %s: %s", rp, gguf_error(&g));
        return -1;
    }
    const char *arch = gguf_str(&g, "general.architecture");
    if (!arch || strcmp(arch, "clip")) {
        if (err) snprintf(err, errcap, "%s: not a clip mmproj", rp);
        gguf_close(&g);
        return -1;
    }
    const char *pt = gguf_str(&g, "clip.audio.projector_type");
    uint32_t has_audio = 0;
    int has_key = gguf_u32(&g, "clip.has_audio_encoder", &has_audio) == 0;
    if (has_key && !has_audio) {
        if (err) snprintf(err, errcap, "%s: mmproj has no audio encoder", rp);
        gguf_close(&g);
        return -1;
    }
    int aarch = -1;
    if (pt && !strcmp(pt, "gemma4a")) aarch = AUDIO_ARCH_GEMMA4A;
    if (aarch < 0) {
        if (err) snprintf(err, errcap, "%s: unsupported audio projector %s", rp,
                          pt ? pt : "?");
        gguf_close(&g);
        return -1;
    }
    uint32_t proj = 0;
    if (gguf_u32(&g, "clip.audio.projection_dim", &proj) || proj == 0) {
        if (err) snprintf(err, errcap, "%s: missing clip.audio.projection_dim", rp);
        gguf_close(&g);
        return -1;
    }
    gguf_close(&g);
    if (dim) *dim = (int)proj;
    if (arch_out) *arch_out = aarch;
    return 0;
}

int audio_peek_dim(const char *mmproj_path, int *dim, char *err, size_t errcap) {
    return audio_peek(mmproj_path, dim, NULL, err, errcap);
}

int audio_peek_arch(const char *mmproj_path, int *arch, char *err, size_t errcap) {
    return audio_peek(mmproj_path, NULL, arch, err, errcap);
}

static void audio_slot_register(AudioEngine *a, const char *mmproj_path,
                                double t_load0) {
    Slot s;
    memset(&s, 0, sizeof s);
    snprintf(s.modality, sizeof s.modality, "audio");
    snprintf(s.file, sizeof s.file, "%s", mmproj_path);
    snprintf(s.backend, sizeof s.backend, "cpu");
    snprintf(s.caps, sizeof s.caps, "audio,embed");
    s.weights_mb = slot_file_mb(mmproj_path);
    s.ram_mb = s.weights_mb;
    s.load_ms = (long long)(kllm_dt_ms(t_load0) + 0.5);
    a->ram_mb = s.ram_mb;
    char serr[128];
    if (slot_register(&s, serr, sizeof serr) == 0)
        snprintf(a->slot_id, sizeof a->slot_id, "%s", s.id);
}

AudioEngine *audio_load(const char *mmproj_path) {
    double t_load0 = kllm_now_ms();
    char resolved[1024];
    g_err[0] = 0;
    const char *rp = audio_mmproj_path(mmproj_path, resolved, sizeof resolved);
    if (!rp) return NULL;
    mmproj_path = rp;
    GgufFile g;
    if (gguf_open(&g, mmproj_path)) {
        snprintf(g_err, sizeof g_err, "cannot open %s: %s", mmproj_path,
                 gguf_error(&g));
        return NULL;
    }
    AudioEngine *a = calloc(1, sizeof *a);
    if (!a) { gguf_close(&g); audio_set_error("out of memory", NULL); return NULL; }
    const char *arch = gguf_str(&g, "general.architecture");
    if (!arch || strcmp(arch, "clip")) {
        audio_set_error("not a clip mmproj", arch);
        goto fail;
    }
    uint32_t has_audio = 0;
    if (!gguf_u32(&g, "clip.has_audio_encoder", &has_audio) && !has_audio) {
        audio_set_error("mmproj has no audio encoder", NULL);
        goto fail;
    }
    const char *pt = gguf_str(&g, "clip.audio.projector_type");
    if (!pt || strcmp(pt, "gemma4a")) {
        audio_set_error("unsupported audio projector", pt);
        goto fail;
    }
    if (audio_gemma4_load(a, &g)) goto fail;
    gguf_close(&g);
    audio_slot_register(a, mmproj_path, t_load0);
    return a;

fail:
    gguf_close(&g);
    audio_free(a);
    return NULL;
}

void audio_free(AudioEngine *a) {
    if (!a) return;
    slot_unregister(a->slot_id);
    audio_gemma4_free(a);
    free(a);
}

int audio_arch(const AudioEngine *a) { return a ? a->arch : -1; }
int audio_text_dim(const AudioEngine *a) { return a ? a->out_dim : 0; }
int audio_sample_rate(const AudioEngine *a) { return a ? a->sample_rate : 0; }
int audio_mel_bins(const AudioEngine *a) { return a ? a->n_mel : 0; }
long long audio_ram_mb(const AudioEngine *a) { return a ? a->ram_mb : 0; }

int audio_preprocess(const AudioEngine *a, const float *samples, size_t n_samples,
                     AudioMelChunk **chunks, int *n_chunks) {
    if (!a) { audio_set_error("no audio engine", NULL); return -1; }
    if (a->arch == AUDIO_ARCH_GEMMA4A)
        return audio_gemma4_preprocess(a, samples, n_samples, chunks, n_chunks);
    audio_set_error("unsupported audio architecture", NULL);
    return -1;
}

void audio_mel_free(AudioMelChunk *chunks, int n_chunks) {
    if (!chunks) return;
    for (int i = 0; i < n_chunks; i++) free(chunks[i].data);
    free(chunks);
}

int audio_encode_mel(const AudioEngine *a, const AudioMelChunk *chunk,
                     float **out, int *n_tokens) {
    if (!a) { audio_set_error("no audio engine", NULL); return -1; }
    if (a->arch == AUDIO_ARCH_GEMMA4A)
        return audio_gemma4_encode_mel(a, chunk, out, n_tokens);
    audio_set_error("unsupported audio architecture", NULL);
    return -1;
}

int audio_encode(const AudioEngine *a, const float *samples, size_t n_samples,
                 float **out, int *n_tokens) {
    if (out) *out = NULL;
    if (n_tokens) *n_tokens = 0;
    AudioMelChunk *chunks = NULL;
    int n_chunks = 0;
    if (audio_preprocess(a, samples, n_samples, &chunks, &n_chunks)) return -1;
    const int w = audio_text_dim(a);
    float *all = NULL;
    int total = 0, cap = 0;
    for (int i = 0; i < n_chunks; i++) {
        float *row = NULL;
        int n = 0;
        if (audio_encode_mel(a, &chunks[i], &row, &n)) {
            free(all);
            audio_mel_free(chunks, n_chunks);
            return -1;
        }
        if (n > 0 && w > 0) {
            if (total + n > cap) {
                int ncap = cap ? cap * 2 : 64;
                while (ncap < total + n) ncap *= 2;
                float *p = realloc(all, (size_t)ncap * (size_t)w * sizeof *p);
                if (!p) {
                    free(row); free(all);
                    audio_mel_free(chunks, n_chunks);
                    audio_set_error("out of memory", NULL);
                    return -1;
                }
                all = p;
                cap = ncap;
            }
            memcpy(all + (size_t)total * (size_t)w, row,
                   (size_t)n * (size_t)w * sizeof *row);
            total += n;
        }
        free(row);
    }
    audio_mel_free(chunks, n_chunks);
    if (!all) all = malloc(sizeof *all);   // non-NULL freeable result
    if (!all) { audio_set_error("out of memory", NULL); return -1; }
    if (out) *out = all; else free(all);
    if (n_tokens) *n_tokens = total;
    return 0;
}

// ---- WAV ---------------------------------------------------------------------

static uint32_t wav_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int audio_wav_load(const char *path, float **samples, size_t *n_samples,
                   int *sample_rate) {
    if (samples) *samples = NULL;
    if (n_samples) *n_samples = 0;
    if (sample_rate) *sample_rate = 0;
    if (!path) { audio_set_error("no WAV path", NULL); return -1; }
    FILE *f = fopen(path, "rb");
    if (!f) { audio_set_error("cannot open WAV", path); return -1; }
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4)) {
        fclose(f);
        audio_set_error("not a RIFF/WAVE file", path);
        return -1;
    }
    int channels = 0, bits = 0, rate = 0, fmt = 0;
    long data_off = -1;
    uint32_t data_len = 0;
    int have_fmt = 0;
    for (;;) {
        uint8_t ch[8];
        if (fread(ch, 1, 8, f) != 8) break;
        uint32_t sz = wav_u32(ch + 4);
        if (!memcmp(ch, "fmt ", 4)) {
            uint8_t fb[40];
            size_t rd = sz > sizeof fb ? sizeof fb : sz;
            if (fread(fb, 1, rd, f) != rd) break;
            if (rd < 16) break;
            fmt = (int)(fb[0] | (fb[1] << 8));
            channels = (int)(fb[2] | (fb[3] << 8));
            rate = (int)wav_u32(fb + 4);
            bits = (int)(fb[14] | (fb[15] << 8));
            have_fmt = 1;
            if (sz > rd) fseek(f, (long)(sz - rd), SEEK_CUR);
        } else if (!memcmp(ch, "data", 4)) {
            data_off = ftell(f);
            data_len = sz;
            break;
        } else {
            fseek(f, (long)(sz + (sz & 1)), SEEK_CUR);
        }
    }
    if (data_off < 0 || !have_fmt) {
        fclose(f);
        audio_set_error("WAV has no fmt/data chunk", path);
        return -1;
    }
    if (fmt != 1 || bits != 16 || (channels != 1 && channels != 2)) {
        fclose(f);
        char why[128];
        snprintf(why, sizeof why, "need PCM16 mono/stereo (fmt=%d bits=%d ch=%d)",
                 fmt, bits, channels);
        audio_set_error("unsupported WAV format", why);
        return -1;
    }
    if (rate != 16000) {
        fclose(f);
        char why[64];
        snprintf(why, sizeof why, "got %d Hz, need 16000 Hz", rate);
        audio_set_error("unsupported WAV sample rate", why);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    if (data_off > fsz) { fclose(f); audio_set_error("WAV truncated", path); return -1; }
    long avail = fsz - data_off;
    long len = (long)data_len;
    if (len <= 0 || len > avail) len = avail;
    long frames = len / (2 * channels);
    if (frames <= 0) {
        fclose(f);
        audio_set_error("WAV has no samples", path);
        return -1;
    }
    int16_t *raw = malloc((size_t)frames * (size_t)channels * sizeof *raw);
    float *mono = malloc((size_t)frames * sizeof *mono);
    if (!raw || !mono) {
        free(raw); free(mono); fclose(f);
        audio_set_error("out of memory", NULL);
        return -1;
    }
    fseek(f, data_off, SEEK_SET);
    size_t got = fread(raw, sizeof *raw, (size_t)frames * (size_t)channels, f);
    fclose(f);
    frames = (long)(got / (size_t)channels);
    if (frames <= 0) {
        free(raw); free(mono);
        audio_set_error("WAV has no samples", path);
        return -1;
    }
    for (long i = 0; i < frames; i++) {
        double s = 0.0;
        for (int c = 0; c < channels; c++)
            s += (double)raw[(size_t)i * (size_t)channels + (size_t)c];
        mono[i] = (float)(s / (double)channels / 32768.0);
    }
    free(raw);
    if (samples) *samples = mono; else free(mono);
    if (n_samples) *n_samples = (size_t)frames;
    if (sample_rate) *sample_rate = rate;
    return 0;
}
