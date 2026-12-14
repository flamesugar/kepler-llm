// asr.c — native GigaAM-v4 CTC recogniser (see include/asr.h).
//
// Pipeline: WAV (PCM16, any rate/channels) -> 16k mono -> GigaAM 64-mel
// features (20 ms window, 10 ms hop, 320-point spectrum, log mel) -> the ONNX
// graph on src/onnx_exec.c -> greedy CTC decode with the model vocabulary.
// No onnxruntime, no Python in the working path.
#include "asr.h"
#include "manifest.h"
#include "families.h"
#include "onnx.h"
#include "onnx_exec.h"
#include "onnx_gpu.h"
#include "clocksub.h"
#include "slots.h"

#include <glob.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define ASR_RATE    16000
#define ASR_NFFT    320      // 16000/50: GigaAM-v4 window, also FFT length
#define ASR_HOP     160
#define ASR_NBINS   161      // ASR_NFFT/2 + 1
#define ASR_NMEL    64
#define ASR_FLOOR   1e-9f
#define ASR_CEIL    1e9f

struct AsrEngine {
    OnnxModel *model;
    OnnxExec *exec;
    float *mel;              // [ASR_NBINS][ASR_NMEL], k-major
    char **tok;              // vocabulary, index -> UTF-8 string
    int ntok;
    int blank;               // CTC blank index
    double *ct[ASR_NFFT];    // cos/sin twiddles for a 320-point DFT
    double *st[ASR_NFFT];
    char in_feat[64];        // graph edge names (kepler.json or default)
    char in_len[64];
    char out_logits[64];
    char slot_id[SLOT_ID_MAX];
    long long ram_mb;        // weights, as reported to the slot registry
    size_t dev_base;         // ONNX device pool before this engine ran
    long long vram_peak_mb;  // measured high-water for slot accounting
};

// ---- path discovery -------------------------------------------------------

static const char *hf_snapshot(const char *file, char *buf, size_t cap) {
    const char *home = getenv("HOME");
    if (!home) return NULL;
    char pat[512];
    snprintf(pat, sizeof pat,
             "%s/.cache/huggingface/hub/models--istupakov--gigaam-v4-onnx/"
             "snapshots/*/%s", home, file);
    glob_t g;
    const char *found = NULL;
    if (glob(pat, 0, NULL, &g) == 0 && g.gl_pathc > 0) {
        snprintf(buf, cap, "%s", g.gl_pathv[0]);
        found = buf;
    }
    globfree(&g);
    return found;
}

const char *asr_default_model(void) {
    static char buf[512];
    const char *e = getenv("KEPLER_ASR_ONNX");
    if (e && *e) return e;
    return hf_snapshot("v4_ctc.int8.onnx", buf, sizeof buf);
}

const char *asr_default_vocab(void) {
    static char buf[512];
    const char *e = getenv("KEPLER_ASR_VOCAB");
    if (e && *e) return e;
    return hf_snapshot("v4_ctc_e2e_vocab.txt", buf, sizeof buf);
}

const char *asr_default_mel(void) {
    static char buf[512];
    const char *e = getenv("KEPLER_ASR_MEL");
    if (e && *e) return e;
    const char *home = getenv("HOME");
    if (!home) return NULL;
    snprintf(buf, sizeof buf, "%s/.local/share/kepler/asr/gigaam_v4_mel.f32", home);
    return buf;
}

// ---- vocab ----------------------------------------------------------------

static int load_vocab(AsrEngine *a, const char *path, char *err, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, cap, "asr: cannot open vocab %s", path); return -1; }
    char line[512];
    int maxidx = -1;
    // First pass: size the table.
    while (fgets(line, sizeof line, f)) {
        char *sp = strrchr(line, ' ');
        if (!sp) continue;
        int idx = atoi(sp + 1);
        if (idx > maxidx) maxidx = idx;
    }
    if (maxidx < 0) { fclose(f); snprintf(err, cap, "asr: empty vocab"); return -1; }
    a->tok = calloc((size_t)maxidx + 1, sizeof *a->tok);
    if (!a->tok) { fclose(f); snprintf(err, cap, "asr: oom vocab"); return -1; }
    a->ntok = maxidx + 1;
    rewind(f);
    while (fgets(line, sizeof line, f)) {
        size_t n = strlen(line);
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
        char *sp = strrchr(line, ' ');
        if (!sp) continue;
        *sp = 0;
        int idx = atoi(sp + 1);
        if (idx < 0 || idx > maxidx) continue;
        a->tok[idx] = strdup(line);
    }
    fclose(f);
    a->blank = a->ntok - 1;
    for (int i = 0; i < a->ntok; i++)
        if (a->tok[i] && !strcmp(a->tok[i], "<blk>")) a->blank = i;
    return 0;
}

// ---- mel matrix + DFT tables ----------------------------------------------

static int load_mel(AsrEngine *a, const char *path, char *err, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, cap,
                 "asr: cannot open mel matrix %s (run tools/asr_export.py)", path);
        return -1;
    }
    size_t want = (size_t)ASR_NBINS * ASR_NMEL;
    a->mel = malloc(want * sizeof(float));
    if (!a->mel) { fclose(f); snprintf(err, cap, "asr: oom mel"); return -1; }
    if (fread(a->mel, sizeof(float), want, f) != want) {
        fclose(f);
        snprintf(err, cap, "asr: mel matrix %s is truncated", path);
        return -1;
    }
    fclose(f);
    return 0;
}

static int build_dft(AsrEngine *a, char *err, size_t cap) {
    for (int k = 0; k < ASR_NFFT; k++) {
        a->ct[k] = malloc(sizeof(double) * ASR_NFFT);
        a->st[k] = malloc(sizeof(double) * ASR_NFFT);
        if (!a->ct[k] || !a->st[k]) { snprintf(err, cap, "asr: oom dft"); return -1; }
        for (int n = 0; n < ASR_NFFT; n++) {
            double ang = 2.0 * M_PI * ((double)((k * n) % ASR_NFFT)) / ASR_NFFT;
            a->ct[k][n] = cos(ang);
            a->st[k][n] = -sin(ang);
        }
    }
    return 0;
}

// ---- WAV ------------------------------------------------------------------

typedef struct { float *pcm; long n; } Wave;

static void wave_free(Wave *w) { free(w->pcm); w->pcm = NULL; w->n = 0; }

// Unsigned on purpose: a streamed WAV writes 0xffffffff for the RIFF and
// data sizes, and signing that back to -1 made the reader report "audio too
// short" for a perfectly good body.
static uint32_t read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int wave_read(const char *path, Wave *out, char *err, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, cap, "asr: cannot open %s", path); return -1; }
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4)) {
        fclose(f); snprintf(err, cap, "asr: %s is not a RIFF/WAVE file", path); return -1;
    }
    int channels = 1, bits = 16, rate = ASR_RATE, fmt = 1;
    long data_off = -1, data_len = 0;
    for (;;) {
        uint8_t ch[8];
        if (fread(ch, 1, 8, f) != 8) break;
        long sz = (long)read_u32(ch + 4);
        if (!memcmp(ch, "fmt ", 4)) {
            uint8_t fbuf[40];
            long rd = sz > (long)sizeof fbuf ? (long)sizeof fbuf : sz;
            if (fread(fbuf, 1, (size_t)rd, f) != (size_t)rd) break;
            fmt = (int)(fbuf[0] | (fbuf[1] << 8));
            channels = (int)(fbuf[2] | (fbuf[3] << 8));
            rate = (int)read_u32(fbuf + 4);
            bits = (int)(fbuf[14] | (fbuf[15] << 8));
            if (sz > rd) fseek(f, sz - rd, SEEK_CUR);
        } else if (!memcmp(ch, "data", 4)) {
            data_off = ftell(f);
            data_len = sz;
            fseek(f, sz, SEEK_CUR);
        } else {
            fseek(f, sz + (sz & 1), SEEK_CUR);
        }
        if (data_off >= 0 && fmt) { /* keep scanning is unnecessary past data */ }
        if (data_off >= 0) break;
    }
    if (data_off < 0 || bits != 16 || fmt != 1 || channels < 1) {
        fclose(f);
        snprintf(err, cap, "asr: %s must be PCM16 (fmt=1); got fmt=%d bits=%d ch=%d",
                 path, fmt, bits, channels);
        return -1;
    }
    // A streamed WAV carries placeholder sizes (0xffffffff) because the length
    // is unknown when the header goes out; a truncated download looks the
    // same. Trust the bytes that are actually in the file.
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    if (data_len <= 0 || data_off + data_len > fsz)
        data_len = fsz > data_off ? fsz - data_off : 0;
    long frames = data_len / (2 * channels);
    int16_t *raw = malloc((size_t)frames * channels * sizeof(int16_t));
    float *mono = malloc((size_t)frames * sizeof(float));
    if (!raw || !mono) { free(raw); free(mono); fclose(f); snprintf(err, cap, "asr: oom wav"); return -1; }
    fseek(f, data_off, SEEK_SET);
    size_t got = fread(raw, sizeof(int16_t), (size_t)frames * channels, f);
    fclose(f);
    frames = (long)(got / channels);
    for (long i = 0; i < frames; i++) {
        double s = 0;
        for (int c = 0; c < channels; c++) s += raw[i * channels + c];
        mono[i] = (float)(s / channels / 32768.0);
    }
    free(raw);
    // Linear resample to 16 kHz.
    if (rate != ASR_RATE && rate > 0) {
        double ratio = (double)ASR_RATE / rate;
        long nout = (long)(frames * ratio);
        float *res = malloc((size_t)nout * sizeof(float));
        if (!res) { free(mono); snprintf(err, cap, "asr: oom resample"); return -1; }
        for (long i = 0; i < nout; i++) {
            double t = i / ratio;
            long i0 = (long)t;
            double frac = t - i0;
            float a = i0 < frames ? mono[i0] : 0.f;
            float b = i0 + 1 < frames ? mono[i0 + 1] : a;
            res[i] = (float)(a + (b - a) * frac);
        }
        free(mono);
        mono = res;
        frames = nout;
    }
    out->pcm = mono;
    out->n = frames;
    return 0;
}

static int has_value(const OnnxValue *v, int n, const char *name) {
    for (int i = 0; i < n; i++)
        if (v[i].name && !strcmp(v[i].name, name)) return 1;
    return 0;
}

// Derive a sibling path ("<dir>/<file>") from a model path.
static void sibling(const char *model, const char *file, char *out, size_t cap) {
    const char *slash = strrchr(model, '/');
    if (!slash) { snprintf(out, cap, "%s", file); return; }
    size_t d = (size_t)(slash - model) + 1;
    if (d >= cap) d = cap - 1;
    memcpy(out, model, d);
    snprintf(out + d, cap - d, "%s", file);
}

// ---- features -------------------------------------------------------------

// GigaAM-v4 log-mel, returned as [ASR_NMEL][T] (mel-major), malloc'd.
static float *features(const AsrEngine *a, const float *pcm, long n, int *T_out) {
    if (n < ASR_NFFT) { *T_out = 0; return NULL; }
    int T = (int)((n - ASR_NFFT) / ASR_HOP + 1);
    float *feat = malloc((size_t)ASR_NMEL * T * sizeof(float));
    double *win = malloc(sizeof(double) * ASR_NFFT);
    double *xp = malloc(sizeof(double) * ASR_NFFT);
    if (!feat || !win || !xp) { free(feat); free(win); free(xp); return NULL; }
    for (int i = 0; i < ASR_NFFT; i++)
        win[i] = 0.5 - 0.5 * cos(2.0 * M_PI * i / ASR_NFFT);   // periodic Hann
    double power[ASR_NBINS];
    for (int t = 0; t < T; t++) {
        const float *src = pcm + (size_t)t * ASR_HOP;
        for (int i = 0; i < ASR_NFFT; i++) xp[i] = src[i] * win[i];
        // Power spectrum at bins 0..160 (real input).
        for (int k = 0; k < ASR_NBINS; k++) {
            double re = 0, im = 0;
            const double *c = a->ct[k], *s = a->st[k];
            for (int i = 0; i < ASR_NFFT; i++) { re += xp[i] * c[i]; im += xp[i] * s[i]; }
            power[k] = re * re + im * im;
        }
        for (int m = 0; m < ASR_NMEL; m++) {
            double e = 0;
            for (int k = 0; k < ASR_NBINS; k++)
                e += power[k] * (double)a->mel[k * ASR_NMEL + m];
            if (e < ASR_FLOOR) e = ASR_FLOOR;
            if (e > ASR_CEIL) e = ASR_CEIL;
            feat[(size_t)m * T + t] = (float)log(e);
        }
    }
    free(win); free(xp);
    *T_out = T;
    return feat;
}

// ---- engine ---------------------------------------------------------------

AsrEngine *asr_open(const char *model, const char *vocab, const char *mel,
                    char *err, size_t cap) {
    double t_load0 = kllm_now_ms();
    AsrEngine *a = calloc(1, sizeof *a);
    if (!a) { snprintf(err, cap, "asr: oom"); return NULL; }

    char mpath[512];
    const char *m = model ? model : asr_default_model();
    if (!m) { snprintf(err, cap, "asr: no model (set KEPLER_ASR_ONNX)"); goto bad; }
    struct stat st;
    int isdir = stat(m, &st) == 0 && S_ISDIR(st.st_mode);

    // A model directory or the model's directory may carry a flat kepler.json
    // that names the graph file, the graph edges and the side files. Without
    // it the historical GigaAM names apply, so existing installs are untouched.
    KeplerManifest mf;
    memset(&mf, 0, sizeof mf);
    char mferr[256];
    char mpath2[512];
    const char *mfp = getenv("KEPLER_ASR_MANIFEST");
    if (!mfp || !*mfp) {
        if (isdir) snprintf(mpath2, sizeof mpath2, "%s/kepler.json", m);
        else sibling(m, "kepler.json", mpath2, sizeof mpath2);
        mfp = mpath2;
    }
    if (manifest_load(&mf, mfp, mferr, sizeof mferr) < 0) {
        snprintf(err, cap, "%s", mferr);
        goto bad;
    }
    const char *v_ = manifest_get(&mf, "kind");
    if (v_ && *v_ && strcmp(v_, "asr")) {
        snprintf(err, cap, "asr: %s: manifest kind '%s', expected 'asr'", mfp, v_);
        goto bad;
    }
    v_ = manifest_get(&mf, "family");
    if (v_ && *v_ && !kllm_family_find("asr", v_))
        fprintf(stderr, "[asr] unknown family '%s'; tools/model_info --list "
                        "shows the supported ones\n", v_);
    v_ = manifest_get(&mf, "audio_input");
    snprintf(a->in_feat, sizeof a->in_feat, "%s", v_ && *v_ ? v_ : "features");
    v_ = manifest_get(&mf, "length_input");
    snprintf(a->in_len, sizeof a->in_len, "%s", v_ && *v_ ? v_ : "feature_lengths");
    v_ = manifest_get(&mf, "logits_output");
    snprintf(a->out_logits, sizeof a->out_logits, "%s",
             v_ && *v_ ? v_ : "e2e_log_probs");

    if (isdir) {
        v_ = manifest_get(&mf, "graph");
        snprintf(mpath, sizeof mpath, "%s/%s", m,
                 v_ && *v_ ? v_ : "v4_ctc.int8.onnx");
        m = mpath;
    }
    char fpath[512];
    const char *v = vocab ? vocab : NULL;
    if (!v) v = manifest_get(&mf, "vocab");
    if (v && *v && !vocab) {
        if (*v != '/') { sibling(m, v, fpath, sizeof fpath); v = fpath; }
    }
    if (!v || !*v) v = asr_default_vocab();
    char melpath[512];
    const char *melp = mel ? mel : NULL;
    if (!melp) melp = manifest_get(&mf, "mel");
    if (melp && *melp && !mel) {
        if (*melp != '/') { sibling(m, melp, melpath, sizeof melpath); melp = melpath; }
    }
    if (!melp || !*melp) melp = asr_default_mel();
    if (!v) { snprintf(err, cap, "asr: no vocab (set KEPLER_ASR_VOCAB)"); goto bad; }
    if (!melp) { snprintf(err, cap, "asr: no mel matrix (set KEPLER_ASR_MEL)"); goto bad; }
    manifest_free(&mf);

    a->model = onnx_load(m, err, cap);
    if (!a->model) goto bad;
    // A manifest that names an edge the graph does not have must fail here,
    // not later as a confusing "node is missing its input".
    if (!has_value(a->model->inputs, a->model->n_inputs, a->in_feat) ||
        !has_value(a->model->inputs, a->model->n_inputs, a->in_len)) {
        snprintf(err, cap, "asr: graph has no '%s'/'%s' inputs; this model "
                           "needs a kepler.json naming its edges",
                 a->in_feat, a->in_len);
        goto bad;
    }
    if (!has_value(a->model->outputs, a->model->n_outputs, a->out_logits)) {
        snprintf(err, cap, "asr: graph has no '%s' output; this model "
                           "needs a kepler.json naming its edges",
                 a->out_logits);
        goto bad;
    }
    a->exec = ox_create(a->model, err, cap);
    if (!a->exec) goto bad;
    // KEPLER_ASR_GPU=1 offloads the ONNX graph to the card; =0 forces the CPU
    // path; unset leaves the executor default (KEPLER_ONNX_GPU).
    const char *ge = getenv("KEPLER_ASR_GPU");
    if (ge && strcmp(ge, "0") != 0) {
        if (ox_set_gpu(a->exec, 1, err, cap)) goto bad;
        fprintf(stderr, "[asr] gpu backend: %s\n", ox_backend_name(a->exec));
    } else if (ge) {
        ox_set_gpu(a->exec, 0, err, cap);
    }
    ox_track_peak(a->exec, 1);
    a->dev_base = og_dev_bytes();
    if (load_vocab(a, v, err, cap)) goto bad;
    if (load_mel(a, melp, err, cap)) goto bad;
    if (build_dft(a, err, cap)) goto bad;
    {
        Slot s;
        memset(&s, 0, sizeof s);
        snprintf(s.modality, sizeof s.modality, "asr");
        snprintf(s.file, sizeof s.file, "%s", m);
        snprintf(s.backend, sizeof s.backend, "%s",
                 ox_backend_name(a->exec) ? "gpu" : "cpu");
        snprintf(s.caps, sizeof s.caps, "transcribe");
        s.weights_mb = slot_file_mb(m);
        s.ram_mb = s.weights_mb;
        s.load_ms = (long long)(kllm_dt_ms(t_load0) + 0.5);
        a->ram_mb = s.ram_mb;
        char serr[128];
        if (slot_register(&s, serr, sizeof serr) == 0)
            snprintf(a->slot_id, sizeof a->slot_id, "%s", s.id);
    }
    return a;
bad:
    manifest_free(&mf);
    asr_close(a);
    return NULL;
}

void asr_close(AsrEngine *a) {
    if (!a) return;
    slot_unregister(a->slot_id);
    if (a->tok) {
        for (int i = 0; i < a->ntok; i++) free(a->tok[i]);
        free(a->tok);
    }
    for (int k = 0; k < ASR_NFFT; k++) { free(a->ct[k]); free(a->st[k]); }
    free(a->mel);
    ox_free(a->exec);
    onnx_free(a->model);
    free(a);
}

int asr_ready(const AsrEngine *a) {
    return a && a->exec && a->mel && a->tok && a->ntok > 0;
}

long long asr_ram_mb(const AsrEngine *a) { return a ? a->ram_mb : 0; }

long long asr_vram_mb(const AsrEngine *a) {
    if (!a || !a->exec) return 0;
    long long mb = a->vram_peak_mb;
    size_t bytes = ox_dev_bytes(a->exec);
    long long live = (long long)((bytes + ((1ull << 20) - 1)) >> 20);
    return mb > live ? mb : live;
}

// The executor reports live tensors; the backend pool keeps freed blocks for
// reuse, so the honest per-run cost is the allocator high-water above what the
// shared ONNX pool held before this engine opened.
static void asr_note_peak(AsrEngine *a) {
    size_t live = ox_dev_peak(a->exec);
    size_t g = og_dev_peak_bytes();
    size_t used = g > a->dev_base ? g - a->dev_base : 0;
    if (live > used) used = live;
    long long mb = (long long)((used + ((1ull << 20) - 1)) >> 20);
    if (mb > a->vram_peak_mb) a->vram_peak_mb = mb;
}

// ---- CTC decode -----------------------------------------------------------

static char *ctc_decode(const AsrEngine *a, const float *lp, int T, int V) {
    size_t cap = (size_t)T * 8 + 16, n = 0;
    char *s = malloc(cap);
    if (!s) return NULL;
    int prev = -1;
    for (int t = 0; t < T; t++) {
        const float *row = lp + (size_t)t * V;
        int best = 0;
        float bv = row[0];
        for (int k = 1; k < V; k++) if (row[k] > bv) { bv = row[k]; best = k; }
        if (best != prev && best != a->blank) {
            const char *tok = (best >= 0 && best < a->ntok && a->tok[best]) ? a->tok[best] : "";
            if (!strcmp(tok, "\xe2\x96\x81")) tok = " ";   // ▁ -> space
            size_t add = strlen(tok);
            if (n + add + 1 > cap) {
                cap = (cap + add) * 2;
                char *ns = realloc(s, cap);
                if (!ns) { free(s); return NULL; }
                s = ns;
            }
            memcpy(s + n, tok, add);
            n += add;
        }
        prev = best;
    }
    s[n] = 0;
    // Trim leading spaces.
    char *p = s;
    while (*p == ' ') p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
    return s;
}

char *asr_transcribe_wav(AsrEngine *a, const char *wav, char *err, size_t cap) {
    if (!asr_ready(a)) { snprintf(err, cap, "asr: engine not ready"); return NULL; }
    int timing = getenv("ASR_TIMING") != NULL;
    struct timespec t0, t1, t2, t3, t4;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    Wave w = {0};
    if (wave_read(wav, &w, err, cap)) return NULL;
    int T = 0;
    float *feat = features(a, w.pcm, w.n, &T);
    wave_free(&w);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (!feat || T <= 0) { free(feat); snprintf(err, cap, "asr: audio too short"); return NULL; }

    const char *dumpf = getenv("ASR_DUMP_FEAT");
    if (dumpf && *dumpf) {
        char fn[600];
        snprintf(fn, sizeof fn, "%s.f32", dumpf);
        FILE *df = fopen(fn, "wb");
        if (df) {
            fwrite(feat, sizeof(float), (size_t)ASR_NMEL * T, df);
            fclose(df);
            snprintf(fn, sizeof fn, "%s.T", dumpf);
            df = fopen(fn, "w");
            if (df) { fprintf(df, "%d\n", T); fclose(df); }
        }
    }
    int64_t dims_f[3] = { 1, ASR_NMEL, T };
    int64_t dims_l[1] = { 1 };
    int64_t len = T;
    if (ox_set_input(a->exec, a->in_feat, ONNX_FLOAT, dims_f, 3, feat) ||
        ox_set_input(a->exec, a->in_len, ONNX_INT64, dims_l, 1, &len)) {
        free(feat);
        snprintf(err, cap, "asr: cannot bind graph inputs");
        return NULL;
    }
    free(feat);
    clock_gettime(CLOCK_MONOTONIC, &t2);
    ox_reset_peak(a->exec);
    og_dev_peak_reset();
    int runrc = ox_run(a->exec, err, cap);
    asr_note_peak(a);
    if (runrc) return NULL;
    clock_gettime(CLOCK_MONOTONIC, &t3);

    const OtTensor *lp = ox_get(a->exec, a->out_logits);
    if (!lp || lp->dtype != ONNX_FLOAT || lp->ndim != 3) {
        snprintf(err, cap, "asr: no e2e_log_probs output");
        return NULL;
    }
    int Tt = (int)lp->dim[1], V = (int)lp->dim[2];
    char *txt = ctc_decode(a, lp->data, Tt, V);
    if (timing) {
        clock_gettime(CLOCK_MONOTONIC, &t4);
        double sec[4];
        struct timespec *ts[5] = { &t0, &t1, &t2, &t3, &t4 };
        for (int i = 0; i < 4; i++)
            sec[i] = (double)(ts[i + 1]->tv_sec - ts[i]->tv_sec) +
                     (double)(ts[i + 1]->tv_nsec - ts[i]->tv_nsec) / 1e9;
        fprintf(stderr, "[asr_t] read+feat %.3f bind %.3f run %.3f decode %.3f s\n",
                sec[0], sec[1], sec[2], sec[3]);
    }
    return txt;
}
