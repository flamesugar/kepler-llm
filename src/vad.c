// vad.c — native GigaAM-v4 VAD (see include/vad.h).
//
// One 10 s window (1000 mel frames, 160,160 samples) advances by 10 s minus
// 160 samples; the graph emits speech logits on a 40 ms (640 sample) grid.
// The probabilities feed the same Silero-style segmenter as the onnx-asr
// reference: hysteresis thresholds, pause-aware splitting at 20 s and 30 ms
// padding on each side.
#include "vad.h"
#include "gigaam_mel.h"
#include "manifest.h"
#include "model_dir.h"
#include "onnx.h"
#include "onnx_exec.h"
#include "onnx_gpu.h"
#include "pipeline.h"
#include "pipelines.h"
#include "slots.h"

#include <glob.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define VAD_RATE          16000
#define VAD_WINDOW_FRAMES 1000
#define VAD_WINDOW_SIZE   ((VAD_WINDOW_FRAMES - 1) * GIGAAM_HOP + GIGAAM_NFFT)
#define VAD_STEP          (VAD_WINDOW_FRAMES * GIGAAM_HOP)   // 160000
#define VAD_FRAME_STEP    640                                 // 40 ms

struct VadEngine {
    OnnxPipeline pipe;
    GigaamMel melbank;
    char in_feat[64];
    char in_len[64];
    char out_logits[64];
    char model_path[PIPELINE_PATH];
    char slot_id[SLOT_ID_MAX];
    long long ram_mb;
    long long load_ms;
};

static const char *hf_snapshot(const char *file, char *buf, size_t cap) {
    const char *home = getenv("HOME");
    if (!home || !*home) return NULL;
    char pat[512];
    if (snprintf(pat, sizeof pat,
                 "%s/.cache/huggingface/hub/models--istupakov--gigaam-vad-onnx/"
                 "snapshots/*/%s", home, file) >= (int)sizeof pat)
        return NULL;
    glob_t g;
    const char *found = NULL;
    if (glob(pat, 0, NULL, &g) == 0 && g.gl_pathc > 0) {
        snprintf(buf, cap, "%s", g.gl_pathv[0]);
        found = buf;
    }
    globfree(&g);
    return found;
}

const char *vad_default_model(void) {
    static char buf[PIPELINE_PATH];
    const KllmPipelineKind *k = kllm_pipeline_find("vad");
    const char *e = k ? getenv(k->env_model) : NULL;
    if (e && *e) return e;
    char dir[PIPELINE_PATH];
    if (kllm_pipeline_find_installed(k, dir, sizeof dir))
        return snprintf(buf, sizeof buf, "%s", dir) < (int)sizeof buf ? buf : NULL;
    return hf_snapshot(k ? k->default_file : "vad.onnx", buf, sizeof buf);
}

static const OnnxValue *find_value(const OnnxValue *v, int n,
                                   const char *name) {
    for (int i = 0; i < n; i++)
        if (v[i].name && !strcmp(v[i].name, name)) return &v[i];
    return NULL;
}

static int validate_vad(VadEngine *v, char *err, size_t cap) {
    const OnnxModel *m = v->pipe.model;
    const OnnxValue *feat = find_value(m->inputs, m->n_inputs, v->in_feat);
    const OnnxValue *len = find_value(m->inputs, m->n_inputs, v->in_len);
    const OnnxValue *out = find_value(m->outputs, m->n_outputs, v->out_logits);
    if (!feat || !len) {
        snprintf(err, cap, "vad: graph has no '%s'/'%s' inputs",
                 v->in_feat, v->in_len);
        return -1;
    }
    if (!out) {
        snprintf(err, cap, "vad: graph has no '%s' output", v->out_logits);
        return -1;
    }
    if (feat->dtype != ONNX_FLOAT || len->dtype != ONNX_INT64) {
        snprintf(err, cap, "vad: expected f32 '%s' and i64 '%s' inputs",
                 v->in_feat, v->in_len);
        return -1;
    }
    if (feat->n_dims == 3 && feat->dims[1] != ONNX_DIM_UNKNOWN &&
        feat->dims[1] > 0 && feat->dims[1] != GIGAAM_NMEL) {
        snprintf(err, cap, "vad: expected %d mel bins, graph has %lld",
                 GIGAAM_NMEL, (long long)feat->dims[1]);
        return -1;
    }
    if (out->dtype != ONNX_FLOAT) {
        snprintf(err, cap, "vad: output '%s' must be float32",
                 v->out_logits);
        return -1;
    }
    return 0;
}

VadEngine *vad_open(const char *model, char *err, size_t cap) {
    double t0 = (double)clock() / CLOCKS_PER_SEC;
    VadEngine *v = calloc(1, sizeof *v);
    if (!v) { snprintf(err, cap, "vad: oom"); return NULL; }
    const char *m = model && *model ? model : vad_default_model();
    if (!m || !*m) {
        snprintf(err, cap, "vad: no model (set KEPLER_VAD_ONNX or run "
                          "kepler voice pull gigaam-vad)");
        goto bad;
    }
    if (pipeline_resolve_kind(&v->pipe, "vad", m, err, cap)) goto bad;
    snprintf(v->model_path, sizeof v->model_path, "%s", v->pipe.graph);

    const char *s = manifest_get(&v->pipe.mf, "audio_input");
    snprintf(v->in_feat, sizeof v->in_feat, "%s",
             s && *s ? s : "features");
    s = manifest_get(&v->pipe.mf, "length_input");
    snprintf(v->in_len, sizeof v->in_len, "%s",
             s && *s ? s : "lengths");
    s = manifest_get(&v->pipe.mf, "logits_output");
    snprintf(v->out_logits, sizeof v->out_logits, "%s",
             s && *s ? s : "logits");
    if (pipeline_open_kind(&v->pipe, "vad", err, cap)) goto bad;
    if (validate_vad(v, err, cap)) goto bad;
    if (gigam_mel_load_builtin(&v->melbank, err, cap)) goto bad;

    {
        Slot sl;
        memset(&sl, 0, sizeof sl);
        snprintf(sl.modality, sizeof sl.modality, "vad");
        snprintf(sl.file, sizeof sl.file, "%s", v->model_path);
        snprintf(sl.backend, sizeof sl.backend, "%s",
                 ox_backend_name(v->pipe.exec) ? "gpu" : "cpu");
        snprintf(sl.caps, sizeof sl.caps, "vad");
        sl.weights_mb = slot_file_mb(v->model_path);
        sl.ram_mb = sl.weights_mb;
        sl.load_ms = (long long)(((double)clock() / CLOCKS_PER_SEC - t0) * 1000.0);
        v->ram_mb = sl.ram_mb;
        v->load_ms = sl.load_ms;
        char serr[128];
        if (slot_register(&sl, serr, sizeof serr) == 0)
            snprintf(v->slot_id, sizeof v->slot_id, "%s", sl.id);
    }
    return v;
bad:
    vad_close(v);
    return NULL;
}

void vad_close(VadEngine *v) {
    if (!v) return;
    slot_unregister(v->slot_id);
    gigam_mel_free(&v->melbank);
    pipeline_close(&v->pipe);
    free(v);
}

int vad_ready(const VadEngine *v) {
    return v && v->pipe.exec && v->melbank.matrix &&
           v->in_feat[0] && v->in_len[0] && v->out_logits[0];
}

const char *vad_model_path(const VadEngine *v) {
    return v && v->model_path[0] ? v->model_path : NULL;
}

void vad_options_default(VadOptions *o) {
    if (!o) return;
    o->threshold = 0.5;
    o->neg_threshold = 0.0;
    o->min_speech_ms = 250;
    o->max_speech_s = 20;
    o->min_silence_ms = 100;
    o->speech_pad_ms = 30;
}

// ---- exact Silero-style segmenter (see onnx_asr/vad.py:_Segmenter) --------

typedef struct {
    double threshold;
    double neg_threshold;
    double pad;
    double min_speech;
    double min_silence;
    double max_speech;
    double min_split_silence;
    int64_t start;           // -1 when None
    int64_t silence_start;   // -1 when None
    int64_t pause_start, pause_end;
    int has_pause;
    int64_t pending_start, pending_end;
    int has_pending;
    int64_t last_end;
    VadSpan *spans;
    int nspans, cap;
    int failed;
} Segmenter;

static int64_t py_floordiv2(int64_t x) {
    return x >= 0 ? x / 2 : -((-x + 1) / 2);
}

static int seg_add(Segmenter *s, int64_t a, int64_t b) {
    if (a < 0) a = 0;
    if (b < a) b = a;
    if (s->nspans == s->cap) {
        int ncap = s->cap ? s->cap * 2 : 8;
        VadSpan *ns = realloc(s->spans, (size_t)ncap * sizeof *ns);
        if (!ns) { s->failed = 1; return -1; }
        s->spans = ns;
        s->cap = ncap;
    }
    if (a > INT32_MAX) a = INT32_MAX;
    if (b > INT32_MAX) b = INT32_MAX;
    s->spans[s->nspans].start = (int)a;
    s->spans[s->nspans].end = (int)b;
    s->nspans++;
    return 0;
}

static void seg_accept(Segmenter *s, int64_t start, int64_t end) {
    double v = (double)start - s->pad;
    int64_t padded_start = (int64_t)fmax((double)s->last_end, v);
    if (s->has_pending) {
        int64_t prev_start = s->pending_start;
        int64_t prev_end = s->pending_end;
        int64_t gap = start - prev_end;
        int64_t gap_half = py_floordiv2(gap);
        double ep = fmin(s->pad, (double)gap_half);
        s->last_end = (int64_t)((double)prev_end + ep);
        seg_add(s, prev_start, s->last_end);
        padded_start = (int64_t)((double)start - ep);
    }
    s->pending_start = padded_start;
    s->pending_end = end;
    s->has_pending = 1;
}

static void seg_drain(Segmenter *s, int64_t sample) {
    if (!s->has_pending) return;
    int64_t start = s->pending_start;
    int64_t end = s->pending_end;
    double padding = s->pad;
    if (s->start != -1 && (double)s->start < (double)end + 2.0 * s->pad) {
        int64_t speech_end = s->silence_start != -1 ? s->silence_start : sample;
        if ((double)speech_end - (double)s->start <= s->min_speech)
            return;
        int64_t half = py_floordiv2(s->start - end);
        padding = fmin(padding, (double)half);
    } else if ((double)sample < (double)end + 2.0 * s->pad) {
        return;
    }
    s->has_pending = 0;
    s->last_end = (int64_t)((double)end + padding);
    seg_add(s, start, s->last_end);
}

static void seg_split(Segmenter *s, double probability, int64_t sample,
                      int64_t step) {
    if (s->start == -1 ||
        (double)(sample - s->start) <= s->max_speech - (double)step)
        return;
    int64_t end, next_start;
    if (!s->has_pause) {
        end = sample;
        next_start = (s->silence_start != -1 ||
                      probability < s->neg_threshold) ? -1 : sample;
    } else {
        end = s->pause_start;
        next_start = s->pause_end;
    }
    s->silence_start = -1;
    seg_accept(s, s->start, end);
    s->start = next_start;
    s->has_pause = 0;
}

static void seg_process(Segmenter *s, double probability, int64_t sample,
                        int64_t step) {
    if (probability >= s->threshold) {
        if (s->silence_start != -1) {
            int64_t duration = sample - s->silence_start;
            if ((double)duration > s->min_split_silence &&
                (!s->has_pause ||
                 (double)duration >
                     (double)(s->pause_end - s->pause_start))) {
                s->pause_start = s->silence_start;
                s->pause_end = sample;
                s->has_pause = 1;
            }
            s->silence_start = -1;
        }
        if (s->start == -1) s->start = sample;
    }
    seg_split(s, probability, sample, step);
    if (s->start != -1 && probability < s->neg_threshold) {
        if (s->silence_start == -1) s->silence_start = sample;
        if ((double)(sample - s->silence_start) >= s->min_silence) {
            if ((double)(s->silence_start - s->start) > s->min_speech)
                seg_accept(s, s->start, s->silence_start);
            s->start = -1;
            s->silence_start = -1;
            s->has_pause = 0;
        }
    }
    seg_drain(s, sample);
}

static void seg_finish(Segmenter *s, int64_t length) {
    if (s->start != -1 &&
        (double)(length - s->start) > s->min_speech)
        seg_accept(s, s->start, length);
    if (s->has_pending) {
        int64_t start = s->pending_start;
        int64_t end = s->pending_end;
        double v = (double)end + s->pad;
        int64_t end2 = (int64_t)fmin((double)length, v);
        seg_add(s, start, end2);
    }
}

static void seg_init(Segmenter *s, const VadOptions *opts) {
    VadOptions def;
    if (!opts) { vad_options_default(&def); opts = &def; }
    memset(s, 0, sizeof *s);
    s->threshold = opts->threshold;
    double neg = opts->neg_threshold;
    if (neg <= 0.0) {
        neg = opts->threshold - 0.15;
        if (neg < 0.01) neg = 0.01;
    }
    s->neg_threshold = neg;
    s->pad = (double)opts->speech_pad_ms * VAD_RATE / 1000.0;
    s->min_speech = (double)opts->min_speech_ms * VAD_RATE / 1000.0;
    s->min_silence = (double)opts->min_silence_ms * VAD_RATE / 1000.0;
    s->max_speech = (double)opts->max_speech_s * VAD_RATE - 2.0 * s->pad;
    s->min_split_silence = 98.0 * VAD_RATE / 1000.0;
    s->start = -1;
    s->silence_start = -1;
}

int vad_segment_probs(const float *probs, int nprobs, int step,
                      int total_samples, const VadOptions *opts,
                      VadSpan **spans, int *nspans, char *err, size_t cap) {
    if (!spans || !nspans) {
        if (err && cap) snprintf(err, cap, "vad: null result pointer");
        return -1;
    }
    *spans = NULL;
    *nspans = 0;
    if (step <= 0 || total_samples < 0 || nprobs < 0) {
        if (err && cap) snprintf(err, cap, "vad: invalid segmenter arguments");
        return -1;
    }
    Segmenter s;
    seg_init(&s, opts);
    for (int i = 0; i < nprobs; i++)
        seg_process(&s, (double)probs[i], (int64_t)i * step, step);
    seg_finish(&s, total_samples);
    if (s.failed) {
        free(s.spans);
        if (err && cap) snprintf(err, cap, "vad: oom");
        return -1;
    }
    *spans = s.spans;
    *nspans = s.nspans;
    return 0;
}

// ---- inference ------------------------------------------------------------

static int probs_push(float **probs, int *n, int *cap, const float *vals,
                      int count) {
    if (count <= 0) return 0;
    if (*n + count > *cap) {
        int ncap = *cap ? *cap : 256;
        while (ncap < *n + count) ncap *= 2;
        float *np = realloc(*probs, (size_t)ncap * sizeof *np);
        if (!np) return -1;
        *probs = np;
        *cap = ncap;
    }
    memcpy(*probs + *n, vals, (size_t)count * sizeof *vals);
    *n += count;
    return 0;
}

static int run_window(VadEngine *v, const float *pcm, int n, int start,
                      float **probs, int *nprobs, int *cap,
                      char *err, size_t cap_err) {
    int remaining = n - start;
    int width = remaining < VAD_WINDOW_SIZE ? remaining : VAD_WINDOW_SIZE;
    int frames = remaining >= GIGAAM_NFFT
                     ? (remaining - GIGAAM_NFFT) / GIGAAM_HOP + 1 : 0;
    if (frames > VAD_WINDOW_FRAMES) frames = VAD_WINDOW_FRAMES;
    int lengths = frames;
    if (lengths <= 0) return 0;

    int T = 0;
    float *feat = gigam_mel_features(&v->melbank, pcm + start, width, &T);
    if (!feat || T < lengths) {
        free(feat);
        snprintf(err, cap_err, "vad: feature extraction failed");
        return -1;
    }
    int64_t fd[3] = { 1, GIGAAM_NMEL, lengths };
    int64_t ld[1] = { 1 };
    int64_t lv = lengths;
    OnnxExec *x = v->pipe.exec;
    int rc = ox_set_input(x, v->in_feat, ONNX_FLOAT, fd, 3, feat);
    if (!rc) rc = ox_set_input(x, v->in_len, ONNX_INT64, ld, 1, &lv);
    if (!rc) rc = ox_run(x, err, cap_err);
    free(feat);
    if (rc) {
        if (!err[0]) snprintf(err, cap_err, "vad: graph run failed");
        return -1;
    }
    const OtTensor *out = ox_get(x, v->out_logits);
    if (!out || out->dtype != ONNX_FLOAT || !out->data || out->nelem == 0) {
        snprintf(err, cap_err, "vad: graph produced no '%s' tensor",
                 v->out_logits);
        return -1;
    }
    int steps = (int)out->nelem;
    int model_valid = (lengths + 3) / 4;
    if (model_valid > steps) model_valid = steps;
    int valid = (remaining + VAD_FRAME_STEP - 1) / VAD_FRAME_STEP;
    if (valid > steps) valid = steps;
    if (valid > model_valid) valid = model_valid;
    if (valid <= 0) return 0;

    const float *logits = out->data;
    float *tmp = malloc((size_t)valid * sizeof *tmp);
    if (!tmp) { snprintf(err, cap_err, "vad: oom"); return -1; }
    for (int i = 0; i < valid; i++) {
        float p = 1.0f / (1.0f + expf(-logits[i]));
        tmp[i] = p;
    }
    int bad = probs_push(probs, nprobs, cap, tmp, valid);
    free(tmp);
    if (bad) { snprintf(err, cap_err, "vad: oom"); return -1; }
    return 0;
}

int vad_detect(VadEngine *v, const float *pcm, int n, const VadOptions *opts,
               VadResult *out, char *err, size_t cap) {
    if (!out) {
        if (err && cap) snprintf(err, cap, "vad: null result");
        return -1;
    }
    memset(out, 0, sizeof *out);
    if (!vad_ready(v)) {
        if (err && cap) snprintf(err, cap, "vad: engine not ready");
        return -1;
    }
    if (n < 0 || (n > 0 && !pcm)) {
        if (err && cap) snprintf(err, cap, "vad: invalid samples");
        return -1;
    }
    if (n == 0) return 0;

    float *probs = NULL;
    int nprobs = 0, pcap = 0;
    int start = 0, last_end = 0;
    while (n - start >= VAD_WINDOW_SIZE) {
        if (run_window(v, pcm, n, start, &probs, &nprobs, &pcap, err, cap)) {
            free(probs);
            return -1;
        }
        last_end = start + VAD_WINDOW_SIZE;
        start += VAD_STEP;
    }
    if (n > last_end) {
        if (run_window(v, pcm, n, start, &probs, &nprobs, &pcap, err, cap)) {
            free(probs);
            return -1;
        }
    }
    if (vad_segment_probs(probs, nprobs, VAD_FRAME_STEP, n, opts,
                          &out->spans, &out->nspans, err, cap)) {
        free(probs);
        return -1;
    }
    out->probs = probs;
    out->nprobs = nprobs;
    return 0;
}

int vad_detect_pcm(VadEngine *v, const short *pcm, int n,
                   const VadOptions *opts, VadResult *out,
                   char *err, size_t cap) {
    if (!out) {
        if (err && cap) snprintf(err, cap, "vad: null result");
        return -1;
    }
    memset(out, 0, sizeof *out);
    if (n < 0 || (n > 0 && !pcm)) {
        if (err && cap) snprintf(err, cap, "vad: invalid samples");
        return -1;
    }
    if (n == 0) return 0;
    float *f = malloc((size_t)n * sizeof *f);
    if (!f) {
        if (err && cap) snprintf(err, cap, "vad: oom");
        return -1;
    }
    for (int i = 0; i < n; i++) f[i] = (float)pcm[i] / 32768.0f;
    int rc = vad_detect(v, f, n, opts, out, err, cap);
    free(f);
    return rc;
}

void vad_result_free(VadResult *r) {
    if (!r) return;
    free(r->spans);
    free(r->probs);
    memset(r, 0, sizeof *r);
}
