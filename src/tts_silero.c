// tts_silero.c — native Silero TTS v5.6 Russian engine.
//
// Four ONNX graphs run on the native CPU executor:
//   dur_predictor: text/speaker/mask/type/focus -> duration logits (exp => frames)
//   pitch_predictor: same inputs -> pitch contour
//   acoustic: sequence/speaker/durations/pitch/type/focus -> 192-bin mel
//   vocoder: mel -> 48 kHz mono waveform (600 samples per mel frame)
// The frontend in tts_silero_text.c supplies symbol ids, phrase types and
// emphasis focus. The adapter keeps one callback at the end because the four
// graphs have no convolutional decoder suffix that can be streamed alone.
#include "tts_silero.h"

#include "model_dir.h"
#include "onnx_exec.h"
#include "slots.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define SILERO_RATE 48000
#define SILERO_SPEAKERS 16
#define SILERO_PATH_MAX PIPELINE_PATH

typedef struct {
    OnnxPipeline pipe;
    char path[SILERO_PATH_MAX];
} SileroGraph;

struct SileroEngine {
    SileroGraph dur, pitch, vocoder;
    OnnxPipeline *acoustic;
    SileroFrontend *fe;
    int speaker;
    long long ram_mb;
    int rate;
    char text_config[SILERO_PATH_MAX];
    char ngram_graph[SILERO_PATH_MAX];
    char ngrams_tsv[SILERO_PATH_MAX];
};

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int want_timing(void) {
    const char *v = getenv("TTS_TIMING");
    return v && *v;
}

static unsigned long long file_bytes(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && st.st_size > 0
               ? (unsigned long long)st.st_size
               : 0;
}

static int open_aux(OnnxPipeline *p, const char *root, const char *name,
                    char *out_path, size_t out_cap, char *err, size_t cap) {
    memset(p, 0, sizeof *p);
    if (!name || !*name) {
        snprintf(err, cap, "tts: silero manifest graph name is empty");
        return -1;
    }
    model_side_path(root, name, out_path, out_cap);
    snprintf(p->root, sizeof p->root, "%s", root);
    snprintf(p->graph, sizeof p->graph, "%s", out_path);
    return pipeline_open_cpu(p, err, cap);
}

static int speaker_from_string(const SileroFrontend *fe, const char *v) {
    if (!v || !*v) return -1;
    char *end = NULL;
    long n = strtol(v, &end, 10);
    if (end && end != v && *end == 0) {
        int count = silero_fe_speaker_count(fe);
        if (count <= 0) count = SILERO_SPEAKERS;
        if (n < 0 || n >= count) return -1;
        return (int)n;
    }
    char lower[64];
    size_t len = strlen(v);
    if (len >= sizeof lower) return -1;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)v[i];
        lower[i] = (char)(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    }
    lower[len] = 0;
    return silero_fe_speaker(fe, lower);
}

SileroEngine *tts_silero_open(OnnxPipeline *base, char *err, size_t cap) {
    if (!base || !base->model || !base->exec) {
        snprintf(err, cap, "tts: silero acoustic graph is not open");
        return NULL;
    }
    SileroEngine *s = calloc(1, sizeof *s);
    if (!s) { snprintf(err, cap, "tts: out of memory"); return NULL; }
    s->speaker = 4;
    s->rate = SILERO_RATE;
    s->acoustic = base;

    const char *v = manifest_get(&base->mf, "text_config");
    model_side_path(base->root, v && *v ? v : "silero_ru.json",
                    s->text_config, sizeof s->text_config);
    v = manifest_get(&base->mf, "ngram_graph");
    model_side_path(base->root, v && *v ? v : "ngram_core.onnx",
                    s->ngram_graph, sizeof s->ngram_graph);
    v = manifest_get(&base->mf, "ngrams");
    model_side_path(base->root, v && *v ? v : "silero_ngrams.tsv",
                    s->ngrams_tsv, sizeof s->ngrams_tsv);

    s->fe = silero_fe_load(s->text_config, s->ngram_graph, s->ngrams_tsv,
                           err, cap);
    if (!s->fe) goto bad;

    v = manifest_get(&base->mf, "dur_graph");
    if (open_aux(&s->dur.pipe, base->root,
                 v && *v ? v : "dur_predictor_v5_6_ru.onnx",
                 s->dur.path, sizeof s->dur.path, err, cap))
        goto bad;
    v = manifest_get(&base->mf, "pitch_graph");
    if (open_aux(&s->pitch.pipe, base->root,
                 v && *v ? v : "pitch_predictor_v5_6_ru.onnx",
                 s->pitch.path, sizeof s->pitch.path, err, cap))
        goto bad;
    v = manifest_get(&base->mf, "vocoder_graph");
    if (open_aux(&s->vocoder.pipe, base->root,
                 v && *v ? v : "vocoder_v5_6_ru.onnx",
                 s->vocoder.path, sizeof s->vocoder.path, err, cap))
        goto bad;

    const char *sp = getenv("KEPLER_TTS_SPEAKER");
    if (!sp || !*sp) sp = manifest_get(&base->mf, "speaker");
    if (!sp || !*sp) sp = "xenia";
    s->speaker = speaker_from_string(s->fe, sp);
    if (s->speaker < 0) {
        snprintf(err, cap, "tts: unknown silero speaker '%s'", sp);
        goto bad;
    }

    unsigned long long bytes = file_bytes(base->graph) +
                               file_bytes(s->dur.path) +
                               file_bytes(s->pitch.path) +
                               file_bytes(s->vocoder.path) +
                               file_bytes(s->ngram_graph) +
                               file_bytes(s->text_config) +
                               file_bytes(s->ngrams_tsv);
    s->ram_mb = (long long)((bytes + ((1ull << 20) - 1)) >> 20);
    if (want_timing())
        fprintf(stderr, "[tts_silero] speaker %d, graphs + frontend loaded, "
                        "%lld MB\n", s->speaker, s->ram_mb);
    return s;
bad:
    tts_silero_close(s);
    return NULL;
}

void tts_silero_close(SileroEngine *s) {
    if (!s) return;
    pipeline_close(&s->dur.pipe);
    pipeline_close(&s->pitch.pipe);
    pipeline_close(&s->vocoder.pipe);
    silero_fe_free(s->fe);
    free(s);
}

int tts_silero_ready(const SileroEngine *s) {
    return s && s->fe && s->dur.pipe.exec && s->pitch.pipe.exec &&
           s->vocoder.pipe.exec && s->rate > 0;
}

int tts_silero_rate(const SileroEngine *s) {
    return s && s->rate > 0 ? s->rate : SILERO_RATE;
}

long long tts_silero_ram_mb(const SileroEngine *s) {
    return s ? s->ram_mb : 0;
}

long long tts_silero_vram_mb(const SileroEngine *s) {
    (void)s;
    return 0;
}

static int bind_predictor(OnnxExec *x, const SileroSeq *seq,
                          const uint8_t *mask, const int64_t *spk,
                          char *err, size_t cap) {
    int64_t d2[2] = { 1, (int64_t)seq->n };
    int64_t d1[1] = { 1 };
    if (ox_set_input(x, "text", ONNX_INT64, d2, 2, seq->ids) ||
        ox_set_input(x, "speaker_ids", ONNX_INT64, d1, 1, spk) ||
        ox_set_input(x, "mask", ONNX_BOOL, d2, 2, mask) ||
        ox_set_input(x, "type_ids", ONNX_INT64, d2, 2, seq->types) ||
        ox_set_input(x, "focus_mask", ONNX_INT64, d2, 2, seq->focus)) {
        snprintf(err, cap, "tts: silero cannot bind predictor inputs");
        return -1;
    }
    return 0;
}

static int run_all(OnnxExec *x, char *err, size_t cap) {
    ox_set_range(x, 0, ox_node_count(x));
    return ox_run(x, err, cap);
}

int tts_silero_synthesize_stream(SileroEngine *s, const char *text,
                                 TtsChunkFn cb, void *ctx,
                                 char *err, size_t cap) {
    if (!tts_silero_ready(s)) {
        snprintf(err, cap, "tts: silero engine is not ready");
        return -1;
    }
    SileroSeq seq;
    if (silero_fe_prepare(s->fe, text, &seq, err, cap)) return -1;
    size_t T = seq.n;
    uint8_t *mask = calloc(T ? T : 1, 1);
    float *gt_durs = malloc((T ? T : 1) * sizeof *gt_durs);
    float *gt_pitch = malloc((T ? T : 1) * sizeof *gt_pitch);
    float *ones = malloc((T ? T : 1) * sizeof *ones);
    int rc = -1;
    if (!mask || !gt_durs || !gt_pitch || !ones) {
        snprintf(err, cap, "tts: out of memory");
        goto done;
    }
    for (size_t i = 0; i < T; i++) ones[i] = 1.0f;
    int64_t spk = s->speaker;
    int64_t d2[2] = { 1, (int64_t)T };
    int64_t d3p[3] = { 1, 1, (int64_t)T };
    int64_t d1[1] = { 1 };

    double t0 = want_timing() ? now_ms() : 0;
    if (bind_predictor(s->dur.pipe.exec, &seq, mask, &spk, err, cap))
        goto done;
    if (run_all(s->dur.pipe.exec, err, cap)) goto done;
    const OtTensor *dur = ox_get(s->dur.pipe.exec, "dur");
    if (!dur || dur->dtype != ONNX_FLOAT || dur->nelem != T) {
        snprintf(err, cap, "tts: silero duration output mismatch");
        goto done;
    }
    const float *durp = dur->data;
    for (size_t i = 0; i < T; i++) gt_durs[i] = expf(durp[i]);
    double t_dur = want_timing() ? now_ms() : 0;

    if (bind_predictor(s->pitch.pipe.exec, &seq, mask, &spk, err, cap))
        goto done;
    if (run_all(s->pitch.pipe.exec, err, cap)) goto done;
    const OtTensor *pitch = ox_get(s->pitch.pipe.exec, "pitch");
    if (!pitch || pitch->dtype != ONNX_FLOAT || pitch->nelem != T) {
        snprintf(err, cap, "tts: silero pitch output mismatch");
        goto done;
    }
    memcpy(gt_pitch, pitch->data, T * sizeof *gt_pitch);
    double t_pitch = want_timing() ? now_ms() : 0;

    OnnxExec *ax = s->acoustic->exec;
    int64_t dm[3] = { 1, 192, 1 };
    if (ox_set_input(ax, "sequence", ONNX_INT64, d2, 2, seq.ids) ||
        ox_set_input(ax, "speaker_ids", ONNX_INT64, d1, 1, &spk) ||
        ox_set_input(ax, "durs_rate", ONNX_FLOAT, d2, 2, ones) ||
        ox_set_input(ax, "gt_durs", ONNX_FLOAT, d2, 2, gt_durs) ||
        ox_set_input(ax, "gt_pitch", ONNX_FLOAT, d3p, 3, gt_pitch) ||
        ox_set_input(ax, "pitch_coefs", ONNX_FLOAT, d2, 2, ones) ||
        ox_set_input(ax, "type_ids", ONNX_INT64, d2, 2, seq.types) ||
        ox_set_input(ax, "focus_mask", ONNX_INT64, d2, 2, seq.focus)) {
        snprintf(err, cap, "tts: silero cannot bind acoustic inputs");
        goto done;
    }
    if (run_all(ax, err, cap)) goto done;
    const OtTensor *mel = ox_get(ax, "mel");
    if (!mel || mel->dtype != ONNX_FLOAT || mel->ndim != 3 ||
        mel->dim[0] != 1 || mel->dim[1] != 192 || mel->dim[2] <= 0 ||
        mel->nelem != (size_t)mel->dim[2] * 192) {
        snprintf(err, cap, "tts: silero acoustic mel output mismatch");
        goto done;
    }
    size_t F = (size_t)mel->dim[2];
    double t_ac = want_timing() ? now_ms() : 0;

    dm[2] = (int64_t)F;
    if (ox_set_input(s->vocoder.pipe.exec, "mel", ONNX_FLOAT, dm, 3,
                     mel->data)) {
        snprintf(err, cap, "tts: silero cannot bind vocoder mel input");
        goto done;
    }
    if (run_all(s->vocoder.pipe.exec, err, cap)) goto done;
    const OtTensor *audio = ox_get(s->vocoder.pipe.exec, "audio");
    if (!audio || audio->dtype != ONNX_FLOAT || !audio->nelem) {
        snprintf(err, cap, "tts: silero vocoder output mismatch");
        goto done;
    }
    if (want_timing()) {
        double t_voc = now_ms();
        fprintf(stderr, "[tts_silero] T=%zu frames=%zu samples=%zu "
                        "dur %.0f ms pitch %.0f ms acoustic %.0f ms "
                        "vocoder %.0f ms\n",
                T, F, audio->nelem, t_dur - t0, t_pitch - t_dur,
                t_ac - t_pitch, t_voc - t_ac);
    }
    if (cb && cb(ctx, audio->data, audio->nelem)) rc = 1;
    else rc = 0;
done:
    free(mask);
    free(gt_durs);
    free(gt_pitch);
    free(ones);
    silero_seq_free(&seq);
    return rc;
}