// asr.c — native GigaAM-v4 CTC recogniser (see include/asr.h).
//
// Pipeline: WAV (PCM16, any rate/channels) -> 16k mono -> GigaAM 64-mel
// features (20 ms window, 10 ms hop, 320-point spectrum, log mel) -> the ONNX
// graph on src/onnx_exec.c -> greedy CTC decode with the model vocabulary.
// No onnxruntime, no Python in the working path.
#include "asr.h"
#include "asr_mel_data.h"
#include "wav_util.h"
#include "manifest.h"
#include "families.h"
#include "model_dir.h"
#include "onnx.h"
#include "onnx_exec.h"
#include "pipeline.h"
#include "pipelines.h"
#include "onnx_gpu.h"
#include "clocksub.h"
#include "slots.h"

#include <glob.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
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
    OnnxPipeline pipe;       // CTC graph, or the RNN-T encoder graph
    OnnxPipeline dec_pipe;   // RNN-T prediction network (CPU only)
    OnnxPipeline joint_pipe; // RNN-T joint network (CPU only)
    AsrMode mode;
    int max_tokens_per_step; // RNN-T: cap on tokens emitted at one frame
    int dec_hidden;          // RNN-T: prediction hidden size (320)
    int enc_hidden;          // RNN-T: encoder hidden size (0 if dynamic)
    float *mel;              // [ASR_NBINS][ASR_NMEL], k-major
    char **tok;              // vocabulary, index -> UTF-8 string
    int ntok;
    int blank;               // CTC/RNN-T blank index
    double *ct[ASR_NFFT];    // cos/sin twiddles for a 320-point DFT
    double *st[ASR_NFFT];
    char in_feat[64];        // graph edge names (kepler.json or default)
    char in_len[64];
    char out_logits[64];     // CTC log-probs, or RNN-T encoder output
    char out_len[64];        // RNN-T encoder output lengths
    char slot_id[SLOT_ID_MAX];
    char vocab_path[512];    // resolved vocabulary, for diagnostics
    char mel_path[512];      // resolved matrix path, or "built-in"
    long long ram_mb;        // weights, as reported to the slot registry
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
    const KllmPipelineKind *k = kllm_pipeline_find("asr");
    const char *e = k ? getenv(k->env_model) : NULL;
    if (e && *e) return e;
    // Prefer an installed directory with kepler.json under
    // ~/.local/share/kepler/asr; fall back to the historical Hugging Face cache.
    char dir[512];
    if (kllm_pipeline_find_installed(k, dir, sizeof dir))
        return snprintf(buf, sizeof buf, "%s", dir) < (int)sizeof buf ? buf : NULL;
    return hf_snapshot(k ? k->default_file : "v4_ctc.int8.onnx",
                       buf, sizeof buf);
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

// RNN-T vocabularies use the sentencepiece marker on ordinary pieces
// ("▁привет"), so fold every occurrence to a space like the Python reference,
// not just a standalone token.
static char *vocab_normalize(const char *line) {
    size_t n = strlen(line);
    char *out = malloc(n + 1);
    if (!out) return NULL;
    size_t j = 0;
    for (size_t i = 0; i < n; ) {
        if ((unsigned char)line[i] == 0xE2 && i + 2 < n &&
            (unsigned char)line[i + 1] == 0x96 &&
            (unsigned char)line[i + 2] == 0x81) {
            out[j++] = ' ';
            i += 3;
        } else {
            out[j++] = line[i++];
        }
    }
    out[j] = 0;
    return out;
}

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
        a->tok[idx] = vocab_normalize(line);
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
                 "asr: cannot open mel matrix %s (run tools/asr_export.py, or "
                 "leave KEPLER_ASR_MEL unset for the built-in matrix)", path);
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

// The GigaAM-v4 64-mel filterbank is embedded (src/asr_mel_data.h), so a
// model directory with only the graph and vocabulary is installable without
// Python or a generated side file. An existing file still wins.
static int load_mel_builtin(AsrEngine *a, char *err, size_t cap) {
    size_t want = (size_t)ASR_NBINS * ASR_NMEL;
    a->mel = calloc(want, sizeof(float));
    if (!a->mel) { snprintf(err, cap, "asr: oom mel"); return -1; }
    size_t idx = 0;
    for (int m = 0; m < ASR_NMEL; m++) {
        int base = k_asr_mel_base[m];
        int cnt = k_asr_mel_count[m];
        for (int j = 0; j < cnt; j++, idx++) {
            if (idx >= sizeof k_asr_mel_bits / sizeof k_asr_mel_bits[0]) {
                snprintf(err, cap, "asr: built-in mel table is truncated");
                return -1;
            }
            uint32_t bits = k_asr_mel_bits[idx];
            float f;
            memcpy(&f, &bits, sizeof f);
            int k = base + j;
            if (k >= 0 && k < ASR_NBINS) a->mel[k * ASR_NMEL + m] = f;
        }
    }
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
        long sz = (long)wav_le32(ch + 4);
        if (!memcmp(ch, "fmt ", 4)) {
            uint8_t fbuf[40];
            long rd = sz > (long)sizeof fbuf ? (long)sizeof fbuf : sz;
            if (fread(fbuf, 1, (size_t)rd, f) != (size_t)rd) break;
            fmt = (int)(fbuf[0] | (fbuf[1] << 8));
            channels = (int)(fbuf[2] | (fbuf[3] << 8));
            rate = (int)wav_le32(fbuf + 4);
            bits = (int)(fbuf[14] | (fbuf[15] << 8));
            if (sz > rd) fseek(f, sz - rd, SEEK_CUR);
        } else if (!memcmp(ch, "data", 4)) {
            data_off = ftell(f);
            data_len = sz;
            fseek(f, sz, SEEK_CUR);
        } else {
            fseek(f, sz + (sz & 1), SEEK_CUR);
        }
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

static const OnnxValue *find_value(const OnnxValue *v, int n, const char *name) {
    for (int i = 0; i < n; i++)
        if (v[i].name && !strcmp(v[i].name, name)) return &v[i];
    return NULL;
}

static int base_has_rnnt(const char *path) {
    const char *b = strrchr(path, '/');
    b = b ? b + 1 : path;
    for (; *b; b++)
        if (!strncasecmp(b, "rnnt", 4)) return 1;
    return 0;
}

static int positive_dim(int64_t d) {
    return d != ONNX_DIM_UNKNOWN && d > 0;
}

static int unify_dim(const char *what, int cur, int64_t dim, int *out,
                     char *err, size_t cap) {
    if (!positive_dim(dim)) return 0;
    if (cur && cur != (int)dim) {
        snprintf(err, cap, "asr: %s dim %lld disagrees with %d",
                 what, (long long)dim, cur);
        return -1;
    }
    *out = (int)dim;
    return 0;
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

static int validate_encoder(AsrEngine *a, char *err, size_t cap) {
    const OnnxModel *m = a->pipe.model;
    const OnnxValue *in_audio = find_value(m->inputs, m->n_inputs, a->in_feat);
    const OnnxValue *in_len = find_value(m->inputs, m->n_inputs, a->in_len);
    // A manifest that names an edge the graph does not have must fail here,
    // not later as a confusing "node is missing its input".
    if (!in_audio || !in_len) {
        snprintf(err, cap, "asr: graph has no '%s'/'%s' inputs; this model "
                           "needs a kepler.json naming its edges",
                 a->in_feat, a->in_len);
        return -1;
    }
    const OnnxValue *out_main = find_value(m->outputs, m->n_outputs, a->out_logits);
    if (!out_main) {
        snprintf(err, cap, "asr: graph has no '%s' output; this model "
                           "needs a kepler.json naming its edges",
                 a->out_logits);
        return -1;
    }
    if (a->mode == ASR_MODE_CTC) return 0;

    if (in_audio->dtype != ONNX_FLOAT || in_len->dtype != ONNX_INT64) {
        snprintf(err, cap, "asr: RNN-T encoder expects f32 '%s' and i64 '%s'",
                 a->in_feat, a->in_len);
        return -1;
    }
    if (in_audio->n_dims == 3 && positive_dim(in_audio->dims[1]) &&
        in_audio->dims[1] != ASR_NMEL) {
        snprintf(err, cap, "asr: RNN-T encoder expects %d mel bins, graph has %lld",
                 ASR_NMEL, (long long)in_audio->dims[1]);
        return -1;
    }
    if (out_main->dtype != ONNX_FLOAT || out_main->n_dims != 3) {
        snprintf(err, cap, "asr: RNN-T encoder output '%s' must be a 3-D f32 "
                           "tensor [batch,hidden,time]", a->out_logits);
        return -1;
    }
    if (out_main->n_dims == 3 && positive_dim(out_main->dims[1]))
        a->enc_hidden = (int)out_main->dims[1];
    const OnnxValue *out_len = find_value(m->outputs, m->n_outputs, a->out_len);
    if (!out_len) {
        snprintf(err, cap, "asr: graph has no '%s' output; this model "
                           "needs a kepler.json naming its edges", a->out_len);
        return -1;
    }
    if (out_len->dtype != ONNX_INT32 && out_len->dtype != ONNX_INT64) {
        snprintf(err, cap, "asr: RNN-T encoder lengths '%s' must be int32/int64",
                 a->out_len);
        return -1;
    }
    return 0;
}

static int validate_decoder(AsrEngine *a, char *err, size_t cap) {
    const OnnxModel *m = a->dec_pipe.model;
    const OnnxValue *ix = find_value(m->inputs, m->n_inputs, "x");
    const OnnxValue *ih = find_value(m->inputs, m->n_inputs, "h.1");
    const OnnxValue *ic = find_value(m->inputs, m->n_inputs, "c.1");
    const OnnxValue *od = find_value(m->outputs, m->n_outputs, "dec");
    const OnnxValue *oh = find_value(m->outputs, m->n_outputs, "h");
    const OnnxValue *oc = find_value(m->outputs, m->n_outputs, "c");
    if (!ix || !ih || !ic) {
        snprintf(err, cap, "asr: RNN-T decoder graph has no 'x'/'h.1'/'c.1' inputs");
        return -1;
    }
    if (!od || !oh || !oc) {
        snprintf(err, cap, "asr: RNN-T decoder graph has no 'dec'/'h'/'c' outputs");
        return -1;
    }
    if (ix->dtype != ONNX_INT64 || ih->dtype != ONNX_FLOAT ||
        ic->dtype != ONNX_FLOAT || od->dtype != ONNX_FLOAT ||
        oh->dtype != ONNX_FLOAT || oc->dtype != ONNX_FLOAT) {
        snprintf(err, cap, "asr: RNN-T decoder has unexpected input/output dtypes");
        return -1;
    }
    if (ix->n_dims != 2 || ih->n_dims != 3 || ic->n_dims != 3 ||
        od->n_dims != 3 || oh->n_dims != 3 || oc->n_dims != 3) {
        snprintf(err, cap, "asr: RNN-T decoder has unexpected tensor ranks");
        return -1;
    }
    int hd = 0;
    if (unify_dim("decoder h.1 hidden", hd, ih->dims[2], &hd, err, cap) ||
        unify_dim("decoder c.1 hidden", hd, ic->dims[2], &hd, err, cap) ||
        unify_dim("decoder dec hidden", hd, od->dims[2], &hd, err, cap) ||
        unify_dim("decoder h hidden", hd, oh->dims[2], &hd, err, cap) ||
        unify_dim("decoder c hidden", hd, oc->dims[2], &hd, err, cap))
        return -1;
    // GigaAM-v4's prediction network uses 320; keep that fallback for graphs
    // exported with every dimension symbolic.
    a->dec_hidden = hd ? hd : 320;
    return 0;
}

static int validate_joint(AsrEngine *a, char *err, size_t cap) {
    const OnnxModel *m = a->joint_pipe.model;
    const OnnxValue *ie = find_value(m->inputs, m->n_inputs, "enc");
    const OnnxValue *id = find_value(m->inputs, m->n_inputs, "dec");
    const OnnxValue *oj = find_value(m->outputs, m->n_outputs, "joint");
    if (!ie || !id) {
        snprintf(err, cap, "asr: RNN-T joint graph has no 'enc'/'dec' inputs");
        return -1;
    }
    if (!oj) {
        snprintf(err, cap, "asr: RNN-T joint graph has no 'joint' output");
        return -1;
    }
    if (ie->dtype != ONNX_FLOAT || id->dtype != ONNX_FLOAT ||
        oj->dtype != ONNX_FLOAT) {
        snprintf(err, cap, "asr: RNN-T joint expects f32 enc/dec and joint");
        return -1;
    }
    if (ie->n_dims != 3 || id->n_dims != 3 || oj->n_dims != 4) {
        snprintf(err, cap, "asr: RNN-T joint has unexpected tensor ranks");
        return -1;
    }
    int eh = a->enc_hidden;
    if (unify_dim("joint enc hidden", eh, ie->dims[1], &eh, err, cap))
        return -1;
    a->enc_hidden = eh;
    int hd = a->dec_hidden;
    if (unify_dim("joint dec hidden", hd, id->dims[1], &hd, err, cap))
        return -1;
    a->dec_hidden = hd;
    if (positive_dim(oj->dims[3])) {
        int V = (int)oj->dims[3];
        if (V > a->ntok) {
            snprintf(err, cap, "asr: RNN-T joint output has %d classes but vocab has %d",
                     V, a->ntok);
            return -1;
        }
        if (a->blank < 0 || a->blank >= V) {
            snprintf(err, cap, "asr: RNN-T blank token %d is outside joint classes %d",
                     a->blank, V);
            return -1;
        }
    }
    return 0;
}

AsrEngine *asr_open(const char *model, const char *vocab, const char *mel,
                    char *err, size_t cap) {
    double t_load0 = kllm_now_ms();
    AsrEngine *a = calloc(1, sizeof *a);
    if (!a) { snprintf(err, cap, "asr: oom"); return NULL; }
    a->max_tokens_per_step = 10;
    a->dec_hidden = 320;

    const char *m = model ? model : asr_default_model();
    if (!m) { snprintf(err, cap, "asr: no model (set KEPLER_ASR_ONNX)"); goto bad; }
    // A model directory or the model's directory may carry a flat kepler.json
    // that names the graph file, the graph edges and the side files. Without
    // it the historical GigaAM names apply, so existing installs are untouched.
    if (pipeline_resolve_kind(&a->pipe, "asr", m, err, cap)) goto bad;
    m = a->pipe.graph;
    const char *md = manifest_get(&a->pipe.mf, "decoder");
    const char *mj = manifest_get(&a->pipe.mf, "joint");
    if ((md && *md) || (mj && *mj) || base_has_rnnt(m))
        a->mode = ASR_MODE_RNNT;
    else
        a->mode = ASR_MODE_CTC;

    const char *v_ = NULL;
    if (a->mode == ASR_MODE_CTC) {
        v_ = manifest_get(&a->pipe.mf, "audio_input");
        snprintf(a->in_feat, sizeof a->in_feat, "%s", v_ && *v_ ? v_ : "features");
        v_ = manifest_get(&a->pipe.mf, "length_input");
        snprintf(a->in_len, sizeof a->in_len, "%s",
                 v_ && *v_ ? v_ : "feature_lengths");
        v_ = manifest_get(&a->pipe.mf, "logits_output");
        snprintf(a->out_logits, sizeof a->out_logits, "%s",
                 v_ && *v_ ? v_ : "e2e_log_probs");
    } else {
        v_ = manifest_get(&a->pipe.mf, "audio_input");
        snprintf(a->in_feat, sizeof a->in_feat, "%s",
                 v_ && *v_ ? v_ : "audio_signal");
        v_ = manifest_get(&a->pipe.mf, "length_input");
        snprintf(a->in_len, sizeof a->in_len, "%s", v_ && *v_ ? v_ : "length");
        v_ = manifest_get(&a->pipe.mf, "encoded_output");
        if (!v_ || !*v_) v_ = manifest_get(&a->pipe.mf, "logits_output");
        snprintf(a->out_logits, sizeof a->out_logits, "%s",
                 v_ && *v_ ? v_ : "encoded");
        v_ = manifest_get(&a->pipe.mf, "lengths_output");
        snprintf(a->out_len, sizeof a->out_len, "%s",
                 v_ && *v_ ? v_ : "encoded_len");
        int mt = manifest_int(&a->pipe.mf, "max_tokens_per_step", 10);
        if (mt < 1) mt = 1;
        if (mt > 1024) mt = 1024;
        a->max_tokens_per_step = mt;

        if (md && *md)
            model_side_path(a->pipe.root, md, a->dec_pipe.graph,
                            sizeof a->dec_pipe.graph);
        else
            model_side_path(a->pipe.root, "v4_rnnt_e2e_decoder.int8.onnx",
                            a->dec_pipe.graph, sizeof a->dec_pipe.graph);
        if (mj && *mj)
            model_side_path(a->pipe.root, mj, a->joint_pipe.graph,
                            sizeof a->joint_pipe.graph);
        else
            model_side_path(a->pipe.root, "v4_rnnt_e2e_joint.int8.onnx",
                            a->joint_pipe.graph, sizeof a->joint_pipe.graph);
        if (!model_exists(a->dec_pipe.graph)) {
            snprintf(err, cap, "asr: no RNN-T decoder graph at %s",
                     a->dec_pipe.graph);
            goto bad;
        }
        if (!model_exists(a->joint_pipe.graph)) {
            snprintf(err, cap, "asr: no RNN-T joint graph at %s",
                     a->joint_pipe.graph);
            goto bad;
        }
    }

    char fpath[512];
    const char *v = vocab ? vocab : NULL;
    if (!v) {
        v = manifest_get(&a->pipe.mf, "vocab");
        if (v && *v) {
            model_side_path(a->pipe.root, v, fpath, sizeof fpath);
            v = fpath;
        }
    }
    if (!v || !*v) {
        const char *ev = getenv("KEPLER_ASR_VOCAB");
        if (ev && *ev) {
            v = ev;
        } else if (a->mode == ASR_MODE_RNNT) {
            char sib[512];
            model_side_path(a->pipe.root, "v4_rnnt_e2e_vocab.txt", sib,
                            sizeof sib);
            if (model_exists(sib)) {
                snprintf(fpath, sizeof fpath, "%s", sib);
                v = fpath;
            } else {
                v = hf_snapshot("v4_rnnt_e2e_vocab.txt", fpath, sizeof fpath);
            }
        } else {
            v = asr_default_vocab();
        }
    }
    char melpath[512];
    const char *melp = mel ? mel : NULL;
    if (!melp) melp = manifest_get(&a->pipe.mf, "mel");
    if (melp && *melp && !mel) {
        model_side_path(a->pipe.root, melp, melpath, sizeof melpath);
        melp = melpath;
    }
    int builtin_mel = 0;
    if (!melp || !*melp) {
        const char *dm = asr_default_mel();
        const char *em = getenv("KEPLER_ASR_MEL");
        if (dm && *dm && !model_exists(dm) && !(em && *em)) {
            builtin_mel = 1;
            melp = NULL;
        } else {
            melp = dm;
        }
    }
    if (!v) { snprintf(err, cap, "asr: no vocab (set KEPLER_ASR_VOCAB)"); goto bad; }
    if (!melp && !builtin_mel) {
        snprintf(err, cap, "asr: no mel matrix (set KEPLER_ASR_MEL)");
        goto bad;
    }
    snprintf(a->vocab_path, sizeof a->vocab_path, "%s", v);
    snprintf(a->mel_path, sizeof a->mel_path, "%s",
             builtin_mel ? "built-in" : melp);

    if (pipeline_open_kind(&a->pipe, "asr", err, cap)) goto bad;
    if (validate_encoder(a, err, cap)) goto bad;
    if (load_vocab(a, v, err, cap)) goto bad;
    if (builtin_mel ? load_mel_builtin(a, err, cap)
                    : load_mel(a, melp, err, cap)) goto bad;
    if (build_dft(a, err, cap)) goto bad;
    if (a->mode == ASR_MODE_RNNT) {
        if (pipeline_open_cpu(&a->dec_pipe, err, cap)) goto bad;
        if (validate_decoder(a, err, cap)) goto bad;
        if (pipeline_open_cpu(&a->joint_pipe, err, cap)) goto bad;
        if (validate_joint(a, err, cap)) goto bad;
    }
    {
        Slot s;
        memset(&s, 0, sizeof s);
        snprintf(s.modality, sizeof s.modality, "asr");
        snprintf(s.file, sizeof s.file, "%s", m);
        snprintf(s.backend, sizeof s.backend, "%s",
                 ox_backend_name(a->pipe.exec) ? "gpu" : "cpu");
        snprintf(s.caps, sizeof s.caps, "transcribe");
        s.weights_mb = slot_file_mb(m);
        if (a->mode == ASR_MODE_RNNT) {
            s.weights_mb += slot_file_mb(a->dec_pipe.graph);
            s.weights_mb += slot_file_mb(a->joint_pipe.graph);
        }
        s.ram_mb = s.weights_mb;
        s.load_ms = (long long)(kllm_dt_ms(t_load0) + 0.5);
        a->ram_mb = s.ram_mb;
        char serr[128];
        if (slot_register(&s, serr, sizeof serr) == 0)
            snprintf(a->slot_id, sizeof a->slot_id, "%s", s.id);
    }
    return a;
bad:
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
    pipeline_close(&a->joint_pipe);
    pipeline_close(&a->dec_pipe);
    pipeline_close(&a->pipe);
    free(a);
}

int asr_ready(const AsrEngine *a) {
    if (!a || !a->pipe.exec || !a->mel || !a->tok || a->ntok <= 0) return 0;
    if (a->mode == ASR_MODE_RNNT &&
        (!a->dec_pipe.exec || !a->joint_pipe.exec)) return 0;
    return 1;
}

AsrMode asr_mode(const AsrEngine *a) {
    return a ? a->mode : ASR_MODE_CTC;
}

const char *asr_mode_name(AsrMode mode) {
    return mode == ASR_MODE_RNNT ? "rnnt" : "ctc";
}

const char *asr_decoder_path(const AsrEngine *a) {
    return a && a->mode == ASR_MODE_RNNT && a->dec_pipe.graph[0]
           ? a->dec_pipe.graph : NULL;
}

const char *asr_joint_path(const AsrEngine *a) {
    return a && a->mode == ASR_MODE_RNNT && a->joint_pipe.graph[0]
           ? a->joint_pipe.graph : NULL;
}

const char *asr_vocab_path(const AsrEngine *a) {
    return a && a->vocab_path[0] ? a->vocab_path : NULL;
}

const char *asr_mel_path(const AsrEngine *a) {
    return a && a->mel_path[0] ? a->mel_path : NULL;
}

long long asr_ram_mb(const AsrEngine *a) { return a ? a->ram_mb : 0; }

long long asr_vram_mb(const AsrEngine *a) {
    if (!a || !a->pipe.exec) return 0;
    long long mb = a->vram_peak_mb;
    size_t bytes = ox_dev_bytes(a->pipe.exec);
    long long live = (long long)((bytes + ((1ull << 20) - 1)) >> 20);
    return mb > live ? mb : live;
}

// The executor reports live tensors; the backend pool keeps freed blocks for
// reuse, so the honest per-run cost is the allocator high-water above what the
// shared ONNX pool held before this engine opened.
static void asr_note_peak(AsrEngine *a) {
    size_t live = ox_dev_peak(a->pipe.exec);
    size_t g = og_dev_peak_bytes();
    size_t used = g > a->pipe.dev_base ? g - a->pipe.dev_base : 0;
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

// ---- RNN-T decode ---------------------------------------------------------

// Greedy transducer decode matching the onnx-asr Python reference: decoder
// state (h,c) and cached decoder output persist across frames; a blank reuses
// the cached decoder output, a non-blank token consumes it and asks the
// decoder for the next token/state, capped at max_tokens_per_step per frame.
static char *rnnt_decode(AsrEngine *a, const float *enc, int H, int Te,
                         int L, char *err, size_t cap, int *ntok_out) {
    if (L > Te) L = Te;
    if (L < 0) L = 0;
    int Hd = a->dec_hidden;
    if (H <= 0 || Hd <= 0 || Te <= 0) {
        snprintf(err, cap, "asr: invalid RNN-T tensor shapes");
        return NULL;
    }
    OnnxExec *dx = a->dec_pipe.exec, *jx = a->joint_pipe.exec;
    float *h = calloc((size_t)Hd, sizeof(float));
    float *c = calloc((size_t)Hd, sizeof(float));
    float *dec_out = malloc((size_t)Hd * sizeof(float));
    float *enc_frame = malloc((size_t)H * sizeof(float));
    size_t scap = 64, sn = 0;
    char *out = malloc(scap);
    if (!h || !c || !dec_out || !enc_frame || !out) {
        snprintf(err, cap, "asr: oom");
        goto fail;
    }
    out[0] = 0;
    int last_token = a->blank;
    int need_dec = 1, t = 0, emitted = 0, ntok = 0;
    while (t < L) {
        if (need_dec) {
            int64_t xval = last_token;
            int64_t xd[2] = { 1, 1 };
            int64_t sd[3] = { 1, 1, Hd };
            if (ox_set_input(dx, "x", ONNX_INT64, xd, 2, &xval) ||
                ox_set_input(dx, "h.1", ONNX_FLOAT, sd, 3, h) ||
                ox_set_input(dx, "c.1", ONNX_FLOAT, sd, 3, c)) {
                snprintf(err, cap, "asr: cannot bind RNN-T decoder inputs");
                goto fail;
            }
            if (ox_run(dx, err, cap)) goto fail;
            const OtTensor *dout = ox_get(dx, "dec");
            const OtTensor *hout = ox_get(dx, "h");
            const OtTensor *cout = ox_get(dx, "c");
            if (!dout || dout->dtype != ONNX_FLOAT || dout->nelem != (size_t)Hd ||
                !hout || hout->dtype != ONNX_FLOAT || hout->nelem != (size_t)Hd ||
                !cout || cout->dtype != ONNX_FLOAT || cout->nelem != (size_t)Hd) {
                snprintf(err, cap, "asr: RNN-T decoder returned unexpected tensors");
                goto fail;
            }
            memcpy(dec_out, dout->data, (size_t)Hd * sizeof(float));
            memcpy(h, hout->data, (size_t)Hd * sizeof(float));
            memcpy(c, cout->data, (size_t)Hd * sizeof(float));
            need_dec = 0;
        }
        // Encoder output is [1,H,T], so one frame is a strided column.
        for (int i = 0; i < H; i++)
            enc_frame[i] = enc[(size_t)i * (size_t)Te + (size_t)t];
        int64_t ed[3] = { 1, H, 1 };
        int64_t dd[3] = { 1, Hd, 1 };
        if (ox_set_input(jx, "enc", ONNX_FLOAT, ed, 3, enc_frame) ||
            ox_set_input(jx, "dec", ONNX_FLOAT, dd, 3, dec_out)) {
            snprintf(err, cap, "asr: cannot bind RNN-T joint inputs");
            goto fail;
        }
        if (ox_run(jx, err, cap)) goto fail;
        const OtTensor *jt = ox_get(jx, "joint");
        if (!jt || jt->dtype != ONNX_FLOAT || jt->ndim != 4) {
            snprintf(err, cap, "asr: no RNN-T joint output");
            goto fail;
        }
        int V = (int)jt->dim[3];
        if (V <= 0 || (size_t)V > jt->nelem) {
            snprintf(err, cap, "asr: RNN-T joint output has invalid shape");
            goto fail;
        }
        if (V > a->ntok) {
            snprintf(err, cap, "asr: RNN-T joint has %d classes, vocab has %d",
                     V, a->ntok);
            goto fail;
        }
        if (a->blank < 0 || a->blank >= V) {
            snprintf(err, cap, "asr: RNN-T blank token %d is outside joint classes %d",
                     a->blank, V);
            goto fail;
        }
        const float *logits = jt->data;
        int best = 0;
        float bv = logits[0];
        for (int k = 1; k < V; k++)
            if (logits[k] > bv) { bv = logits[k]; best = k; }
        if (best != a->blank) {
            const char *tok = (best >= 0 && best < a->ntok && a->tok[best])
                              ? a->tok[best] : "";
            size_t add = strlen(tok);
            if (sn + add + 1 > scap) {
                size_t nc = scap;
                while (nc < sn + add + 1) nc *= 2;
                char *ns = realloc(out, nc);
                if (!ns) { snprintf(err, cap, "asr: oom"); goto fail; }
                out = ns;
                scap = nc;
            }
            memcpy(out + sn, tok, add);
            sn += add;
            out[sn] = 0;
            last_token = best;
            need_dec = 1;
            ntok++;
            emitted++;
            if (emitted >= a->max_tokens_per_step) {
                t++;
                emitted = 0;
            }
        } else {
            t++;
            emitted = 0;
        }
    }
    {
        char *p = out;
        while (*p == ' ') p++;
        if (p != out) memmove(out, p, strlen(p) + 1);
    }
    free(h); free(c); free(dec_out); free(enc_frame);
    if (ntok_out) *ntok_out = ntok;
    return out;
fail:
    free(out); free(h); free(c); free(dec_out); free(enc_frame);
    return NULL;
}

// Run the encoder graph (and for RNN-T the transducer loop) on 16 kHz mono
// float PCM. Shared by the WAV path and the windowed streaming path.
static char *transcribe_pcm(AsrEngine *a, const float *pcm, long n,
                            char *err, size_t cap) {
    if (!asr_ready(a)) { snprintf(err, cap, "asr: engine not ready"); return NULL; }
    int timing = getenv("ASR_TIMING") != NULL;
    struct timespec t0, t1, t2, t3, t4;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int T = 0;
    float *feat = features(a, pcm, n, &T);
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
    if (ox_set_input(a->pipe.exec, a->in_feat, ONNX_FLOAT, dims_f, 3, feat) ||
        ox_set_input(a->pipe.exec, a->in_len, ONNX_INT64, dims_l, 1, &len)) {
        free(feat);
        snprintf(err, cap, "asr: cannot bind graph inputs");
        return NULL;
    }
    free(feat);
    clock_gettime(CLOCK_MONOTONIC, &t2);
    ox_reset_peak(a->pipe.exec);
    og_dev_peak_reset();
    int runrc = ox_run(a->pipe.exec, err, cap);
    asr_note_peak(a);
    if (runrc) return NULL;
    clock_gettime(CLOCK_MONOTONIC, &t3);

    char *txt = NULL;
    int rnnt_ntok = 0, rnnt_te = 0, rnnt_l = 0;
    if (a->mode == ASR_MODE_RNNT) {
        const OtTensor *enc = ox_get(a->pipe.exec, a->out_logits);
        if (!enc || enc->dtype != ONNX_FLOAT || enc->ndim != 3) {
            snprintf(err, cap, "asr: no '%s' encoder output", a->out_logits);
            return NULL;
        }
        const OtTensor *el = ox_get(a->pipe.exec, a->out_len);
        if (!el || (el->dtype != ONNX_INT32 && el->dtype != ONNX_INT64) ||
            el->nelem < 1) {
            snprintf(err, cap, "asr: no '%s' encoder lengths output", a->out_len);
            return NULL;
        }
        int H = (int)enc->dim[1], Te = (int)enc->dim[2];
        if (H <= 0 || Te < 0) {
            snprintf(err, cap, "asr: RNN-T encoder returned shape [%lld,%lld,%lld]",
                     (long long)enc->dim[0], (long long)enc->dim[1],
                     (long long)enc->dim[2]);
            return NULL;
        }
        int64_t Lraw = el->dtype == ONNX_INT32
                       ? (int64_t)*(const int32_t *)el->data
                       : *(const int64_t *)el->data;
        if (Lraw < 0) Lraw = 0;
        if (Lraw > Te) Lraw = Te;
        rnnt_te = Te;
        rnnt_l = (int)Lraw;
        txt = rnnt_decode(a, enc->data, H, Te, rnnt_l, err, cap, &rnnt_ntok);
    } else {
        const OtTensor *lp = ox_get(a->pipe.exec, a->out_logits);
        if (!lp || lp->dtype != ONNX_FLOAT || lp->ndim != 3) {
            snprintf(err, cap, "asr: no e2e_log_probs output");
            return NULL;
        }
        int Tt = (int)lp->dim[1], V = (int)lp->dim[2];
        txt = ctc_decode(a, lp->data, Tt, V);
    }
    if (!txt) return NULL;
    if (timing) {
        clock_gettime(CLOCK_MONOTONIC, &t4);
        double sec[4];
        struct timespec *ts[5] = { &t0, &t1, &t2, &t3, &t4 };
        for (int i = 0; i < 4; i++)
            sec[i] = (double)(ts[i + 1]->tv_sec - ts[i]->tv_sec) +
                     (double)(ts[i + 1]->tv_nsec - ts[i]->tv_nsec) / 1e9;
        fprintf(stderr, "[asr_t] feat %.3f bind %.3f run %.3f decode %.3f s\n",
                sec[0], sec[1], sec[2], sec[3]);
        if (a->mode == ASR_MODE_RNNT)
            fprintf(stderr, "[asr_t] rnnt T=%d Tenc=%d len=%d tokens=%d\n",
                    T, rnnt_te, rnnt_l, rnnt_ntok);
    }
    return txt;
}

char *asr_transcribe_wav(AsrEngine *a, const char *wav, char *err, size_t cap) {
    if (!asr_ready(a)) { snprintf(err, cap, "asr: engine not ready"); return NULL; }
    Wave w = {0};
    if (wave_read(wav, &w, err, cap)) return NULL;
    char *txt = transcribe_pcm(a, w.pcm, w.n, err, cap);
    wave_free(&w);
    return txt;
}

// ---- streaming windows ----------------------------------------------------

// GigaAM-v4 CTC is a full-sequence encoder: its attention sees the whole
// window, so true incremental state would require a new exported graph. The
// streaming dictation path instead slides a fixed audio window, decodes each
// window, and joins the hypotheses on the longest matching run of words. The
// overlap is deliberately larger than the stride so the previous window's
// tail is always inside the next one, and only words before the last complete
// word are committed before the final window: a word cut by the window edge
// is replaced instead of being duplicated.
#define ASR_STREAM_WINDOW_MS  4000
#define ASR_STREAM_FIRST_MS   1500
#define ASR_STREAM_STRIDE_MS  1500
#define ASR_STREAM_MATCH_MAX  12
#define ASR_STREAM_HOLD_WORDS 2

struct AsrStream {
    AsrEngine *a;
    float *pcm;
    long n, cap;
    long next_end;             // sample count that triggers the next window
    char **words;              // committed complete words (owned strings)
    int nwords, wcap;
};

AsrStream *asr_stream_open(AsrEngine *a, char *err, size_t cap) {
    if (!asr_ready(a)) { snprintf(err, cap, "asr: engine not ready"); return NULL; }
    AsrStream *s = calloc(1, sizeof *s);
    if (!s) { snprintf(err, cap, "asr: oom"); return NULL; }
    s->a = a;
    s->next_end = (long)ASR_RATE * ASR_STREAM_FIRST_MS / 1000;
    return s;
}

void asr_stream_close(AsrStream *s) {
    if (!s) return;
    for (int i = 0; i < s->nwords; i++) free(s->words[i]);
    free(s->words);
    free(s->pcm);
    free(s);
}

int asr_stream_push(AsrStream *s, const short *pcm, int n) {
    if (!s || !pcm || n <= 0) return 0;
    if (s->n + n > s->cap) {
        long cap = s->cap ? s->cap : (long)ASR_RATE * 8;
        while (cap < s->n + n) cap *= 2;
        float *np = realloc(s->pcm, sizeof(float) * (size_t)cap);
        if (!np) return -1;
        s->pcm = np;
        s->cap = cap;
    }
    for (int i = 0; i < n; i++) s->pcm[s->n + i] = (float)pcm[i] / 32768.0f;
    s->n += n;
    return 0;
}

int asr_stream_ready(const AsrStream *s, int final) {
    if (!s) return 0;
    if (final) return s->n > 0;
    return s->n >= s->next_end;
}

static int is_punct(char c) {
    return c == '.' || c == ',' || c == '!' || c == '?' || c == ';' ||
           c == ':' || c == '-' || c == '"' || c == '\'' || c == '(' ||
           c == ')' || c == '[' || c == ']'; // ASCII subset
}

// Normalise one word for hypothesis matching: drop edge punctuation and fold
// ASCII/Cyrillic case. Kept bytes still fit in the same length for UTF-8
// Cyrillic (D0 90..AF -> D0 B0..BF, D0 81 -> D1 91).
static char *word_key(const char *w) {
    size_t n = strlen(w);
    while (n && is_punct(w[0])) { w++; n--; }
    while (n && is_punct(w[n - 1])) n--;
    char *k = malloc(n + 1);
    if (!k) return NULL;
    size_t j = 0;
    for (size_t i = 0; i < n; ) {
        unsigned char c = (unsigned char)w[i];
        if (c >= 'A' && c <= 'Z') { k[j++] = (char)(c + 32); i++; }
        else if (c == 0xD0 && i + 1 < n &&
                 (unsigned char)w[i + 1] >= 0x90 && (unsigned char)w[i + 1] <= 0xAF) {
            unsigned char b = (unsigned char)w[i + 1];
            if (b == 0x81) { k[j++] = (char)0xD1; k[j++] = (char)0x91; i += 2; }
            else { k[j++] = (char)0xD0; k[j++] = (char)(b + 0x20); i += 2; }
        } else { k[j++] = (char)c; i++; }
    }
    k[j] = 0;
    return k;
}

static int stream_add_word(AsrStream *s, const char *w, size_t n) {
    if (s->nwords == s->wcap) {
        int cap = s->wcap ? s->wcap * 2 : 32;
        char **nw = realloc(s->words, sizeof(char *) * (size_t)cap);
        if (!nw) return -1;
        s->words = nw;
        s->wcap = cap;
    }
    char *copy = malloc(n + 1);
    if (!copy) return -1;
    memcpy(copy, w, n);
    copy[n] = 0;
    s->words[s->nwords++] = copy;
    return 0;
}

// Split a hypothesis into words, keeping punctuation attached to the word (so
// "Привет, мир!" becomes two words). Returns malloc'd array; caller frees.
static char **split_words(const char *text, int *count) {
    *count = 0;
    char **v = NULL;
    int n = 0, cap = 0;
    const char *p = text;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        const char *q = p;
        while (*q && *q != ' ' && *q != '\t' && *q != '\n' && *q != '\r') q++;
        if (q > p) {
            if (n == cap) {
                int nc = cap ? cap * 2 : 16;
                char **nv = realloc(v, sizeof(char *) * (size_t)nc);
                if (!nv) { for (int i = 0; i < n; i++) free(v[i]); free(v); return NULL; }
                v = nv; cap = nc;
            }
            v[n] = malloc((size_t)(q - p) + 1);
            if (!v[n]) { for (int i = 0; i < n; i++) free(v[i]); free(v); return NULL; }
            memcpy(v[n], p, (size_t)(q - p));
            v[n][q - p] = 0;
            n++;
        }
        p = q;
    }
    *count = n;
    return v;
}

static void free_words(char **v, int n) {
    if (!v) return;
    for (int i = 0; i < n; i++) free(v[i]);
    free(v);
}

// Join committed words and optional pending tail into one malloc'd string.
static char *stream_render(const AsrStream *s, char **tail, int ntail) {
    size_t cap = s->nwords * 16 + ntail * 16 + 16;
    for (int i = 0; i < s->nwords; i++) cap += strlen(s->words[i]);
    for (int i = 0; i < ntail; i++) cap += strlen(tail[i]);
    char *out = malloc(cap + 1);
    if (!out) return NULL;
    size_t n = 0;
    for (int i = 0; i < s->nwords + ntail; i++) {
        const char *w = i < s->nwords ? s->words[i] : tail[i - s->nwords];
        size_t l = strlen(w);
        if (i) out[n++] = ' ';
        memcpy(out + n, w, l);
        n += l;
    }
    out[n] = 0;
    return out;
}

// Decode one window and fold it into the committed transcript. `final` keeps
// the last word; otherwise the last word is shown but held back so the next
// overlapping window can replace it if the window edge cut the word.
char *asr_stream_update(AsrStream *s, int final, char *err, size_t cap) {
    if (!s) { snprintf(err, cap, "asr: no stream"); return NULL; }
    if (s->n <= 0) return strdup("");
    long end = s->n;
    long win = (long)ASR_RATE * ASR_STREAM_WINDOW_MS / 1000;
    long start = end > win ? end - win : 0;
    // The first update may be shorter than a full window; that is expected
    // for the initial partial result. Later updates always use the full tail.
    char *hyp = transcribe_pcm(s->a, s->pcm + start, end - start, err, cap);
    if (!hyp) return NULL;
    int nw = 0;
    char **w = split_words(hyp, &nw);
    free(hyp);
    if (!w) { snprintf(err, cap, "asr: oom"); return NULL; }

    int begin = 0;
    if (s->nwords > 0 && nw > 0) {
        char *ckey[ASR_STREAM_MATCH_MAX];
        int cn = s->nwords < ASR_STREAM_MATCH_MAX ? s->nwords : ASR_STREAM_MATCH_MAX;
        for (int k = 0; k < cn; k++)
            ckey[k] = word_key(s->words[s->nwords - cn + k]);
        int best_k = 0, best_j = -1;
        for (int j = 0; j < nw; j++) {
            int maxk = cn;
            if (nw - j < maxk) maxk = nw - j;
            for (int k = 1; k <= maxk; k++) {
                char *wk = word_key(w[j + k - 1]);
                int eq = wk && ckey[cn - k] && !strcmp(wk, ckey[cn - k]);
                // Compare the whole run, not just its last word.
                if (eq) {
                    for (int q = 1; q < k && eq; q++) {
                        char *wq = word_key(w[j + k - 1 - q]);
                        if (!wq || !ckey[cn - k + q - 1] ||
                            strcmp(wq, ckey[cn - k + q - 1])) eq = 0;
                        free(wq);
                    }
                }
                free(wk);
                if (eq && (k > best_k || (k == best_k && j > best_j))) {
                    best_k = k; best_j = j;
                }
            }
        }
        for (int k = 0; k < cn; k++) free(ckey[k]);
        if (best_k > 0) begin = best_j + best_k;
    }

    int tail_n = nw - begin;
    // Commit all new words except a short tail until the final flush. The tail
    // absorbs a word that the window edge cut or misheard without enough
    // right-hand context; the next overlapping window re-decodes it.
    int commit = final ? tail_n :
        (tail_n > ASR_STREAM_HOLD_WORDS ? tail_n - ASR_STREAM_HOLD_WORDS : 0);
    for (int i = 0; i < commit; i++)
        if (stream_add_word(s, w[begin + i], strlen(w[begin + i]))) {
            free_words(w, nw); snprintf(err, cap, "asr: oom"); return NULL;
        }
    char **tail = w + begin + commit;
    int ntail = tail_n - commit;
    char *out = stream_render(s, tail, ntail);
    free_words(w, nw);
    if (!out) { snprintf(err, cap, "asr: oom"); return NULL; }
    if (!final) {
        // Schedule the next window relative to the audio actually seen, so a
        // slow worker catches up instead of queueing stale windows.
        s->next_end = end + (long)ASR_RATE * ASR_STREAM_STRIDE_MS / 1000;
    }
    return out;
}
