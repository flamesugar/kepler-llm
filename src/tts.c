// tts.c — native VITS and Silero v5.6 text-to-speech (see include/tts.h).
//
// Text -> model token ids -> the ONNX graph on src/onnx_exec.c -> mono float
// waveform. The first model is MMS-TTS Russian (VITS, 16 kHz, 114 MB). The
// tokenizer is the model's own normaliser: lowercase, keep characters that
// exist in vocab.json, drop everything else, trim spaces, then interleave the
// filler id 0 before and after every character (the graph was exported with
// that quirk and it is what the reference tokenizer does).
#include "tts.h"
#include "tts_internal.h"
#include "tts_silero.h"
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

#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>

#define TTS_RATE_DEFAULT 16000
#define TTS_SPLIT_MAX    16

struct TtsEngine {
    OnnxPipeline pipe;
    SileroEngine *silero;         // non-NULL for the Silero v5.6 graph chain
    TtsVocab vocab;
    int rate;
    int mms;                        // MMS normaliser (see tts_vocab_is_mms)
    int has_sid;                    // graph wants a speaker id
    long sid;                       // speaker id to feed
    char slot_id[SLOT_ID_MAX];
    char in_ids[64];                // graph input names (kepler.json or default)
    char in_mask[64];
    char in_sid[64];
    char out_name[64];              // waveform output name
    long long ram_mb;               // weights, as reported to the slot registry
    // Streaming split: the trailing run of local operators is a convolutional
    // decoder. It is fed from the values on its incoming edges, so the text /
    // flow prefix runs once and the decoder can run on latent chunks. The
    // split comes from the graph shape, not from node names or a backend.
    int split_cut;                  // first node of the suffix, or -1
    char *split_in[TTS_SPLIT_MAX];  // suffix boundary names
    int split_n;
    long long vram_peak_mb;         // measured high-water for slot accounting
};

// ---- path discovery -------------------------------------------------------

// The default voice is Silero v5.6 in tts/silero_v5_6_ru. Older installs in
// tts/ru_vits (utrobinmv's Russian VITS) and tts/mms_rus keep working, and
// any other installed directory with a kepler.json of kind=tts is discovered
// by model_dir.
static const char *discovered_tts_dir(void) {
    static char buf[512];
    static int found;
    if (!found) {
        char dir[512];
        if (kllm_pipeline_find_installed(kllm_pipeline_find("tts"), dir,
                                         sizeof dir)) {
            snprintf(buf, sizeof buf, "%s", dir);
            found = 1;
        }
    }
    return buf[0] ? buf : NULL;
}

static const char *default_path(const char *leaf, char *buf, size_t cap) {
    const char *dir = discovered_tts_dir();
    if (!dir) return NULL;
    snprintf(buf, cap, "%s/%s", dir, leaf);
    return buf;
}

const char *tts_default_model(void) {
    const KllmPipelineKind *k = kllm_pipeline_find("tts");
    const char *e = k ? getenv(k->env_model) : NULL;
    if (e && *e) return e;
    return discovered_tts_dir();
}

const char *tts_default_vocab(void) {
    static char buf[512];
    const char *e = getenv("KEPLER_TTS_VOCAB");
    if (e && *e) return e;
    return default_path("vocab.json", buf, sizeof buf);
}

const char *tts_default_config(void) {
    static char buf[512];
    const char *e = getenv("KEPLER_TTS_CONFIG");
    if (e && *e) return e;
    return default_path("config.json", buf, sizeof buf);
}

// ---- config ---------------------------------------------------------------

static int config_rate(const char *path) {
    size_t sz = 0;
    char err[128];
    char *buf = tts_read_text(path, &sz, err, sizeof err);
    if (!buf) return TTS_RATE_DEFAULT;
    const char *p = strstr(buf, "\"sampling_rate\"");
    int rate = TTS_RATE_DEFAULT;
    if (p) {
        p = strchr(p, ':');
        if (p) {
            long v = strtol(p + 1, NULL, 10);
            if (v >= 8000 && v <= 96000) rate = (int)v;
        }
    }
    free(buf);
    return rate;
}

// ---- model helpers --------------------------------------------------------

static int has_value(const OnnxValue *v, int n, const char *name) {
    for (int i = 0; i < n; i++)
        if (v[i].name && !strcmp(v[i].name, name)) return 1;
    return 0;
}

// ---- streaming split ------------------------------------------------------

// Operators whose output at a time step depends only on a bounded window of
// their inputs. A trailing run of these is a convolutional decoder (HiFi-GAN
// and its variants): it can be run on latent chunks with overlap and produces
// the same waveform as a single full-length run. Anything with a global
// reduction, shape-dependent broadcast or data-dependent indexing stops the
// scan; the split then starts after that node.
static int stream_local_op(const char *op) {
    static const char *const ops[] = {
        "Conv", "ConvTranspose", "LeakyRelu", "Relu", "Add", "Mul", "Div",
        "Sub", "Tanh", "Sigmoid", "Constant", "Squeeze", "Unsqueeze",
        "Identity"
    };
    if (!op) return 0;
    for (size_t i = 0; i < sizeof ops / sizeof ops[0]; i++)
        if (!strcmp(op, ops[i])) return 1;
    return 0;
}

static int tts_find_split(const OnnxModel *m) {
    int cut = m->n_nodes;
    while (cut > 0 && stream_local_op(m->nodes[cut - 1].op_type)) cut--;
    if (cut <= 0 || m->n_nodes - cut < 4) return -1;
    int has_conv = 0;
    for (int i = cut; i < m->n_nodes; i++) {
        const char *op = m->nodes[i].op_type;
        if (op && (!strcmp(op, "Conv") || !strcmp(op, "ConvTranspose"))) {
            has_conv = 1;
            break;
        }
    }
    return has_conv ? cut : -1;
}

static int tts_produced_in_suffix(const OnnxModel *m, int cut, const char *name) {
    for (int i = cut; i < m->n_nodes; i++)
        for (int j = 0; j < m->nodes[i].n_outputs; j++)
            if (m->nodes[i].outputs[j] && !strcmp(m->nodes[i].outputs[j], name))
                return 1;
    return 0;
}

static int tts_collect_split_inputs(TtsEngine *t, int cut) {
    t->split_n = 0;
    for (int i = cut; i < t->pipe.model->n_nodes; i++) {
        const OnnxNode *n = &t->pipe.model->nodes[i];
        for (int j = 0; j < n->n_inputs; j++) {
            const char *in = n->inputs[j];
            if (!in || !*in) continue;
            if (onnx_initializer(t->pipe.model, in)) continue;
            if (tts_produced_in_suffix(t->pipe.model, cut, in)) continue;
            int seen = 0;
            for (int k = 0; k < t->split_n; k++)
                if (!strcmp(t->split_in[k], in)) { seen = 1; break; }
            if (seen) continue;
            if (t->split_n >= TTS_SPLIT_MAX) return -1;
            t->split_in[t->split_n] = strdup(in);
            if (!t->split_in[t->split_n]) return -1;
            t->split_n++;
        }
    }
    return t->split_n > 0 ? 0 : -1;
}

typedef struct {
    char *name;
    int dtype, ndim;
    int64_t dim[8];
    size_t nelem, esz;
    void *data;
} TtsBound;

typedef struct {
    float *pcm;
    size_t n, cap;
    int fail;
} TtsCollect;

static int tts_collect_cb(void *ctx, const float *pcm, size_t n) {
    TtsCollect *c = ctx;
    if (n > c->cap - c->n) {
        size_t cap = c->cap ? c->cap : 4096;
        while (cap < c->n + n) cap *= 2;
        float *p = realloc(c->pcm, cap * sizeof *p);
        if (!p) { c->fail = 1; return -1; }
        c->pcm = p;
        c->cap = cap;
    }
    memcpy(c->pcm + c->n, pcm, n * sizeof *pcm);
    c->n += n;
    return 0;
}

static int tts_env_int(const char *name, int def, int lo, int hi) {
    const char *v = getenv(name);
    if (!v || !*v) return def;
    char *end = NULL;
    long x = strtol(v, &end, 10);
    if (!end || *end || x < lo || x > hi) return def;
    return (int)x;
}

static double tts_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

// ---- engine ---------------------------------------------------------------

TtsEngine *tts_open(const char *model, const char *vocab, const char *config,
                    char *err, size_t cap) {
    double t_load0 = kllm_now_ms();
    TtsEngine *t = calloc(1, sizeof *t);
    if (!t) { snprintf(err, cap, "tts: out of memory"); return NULL; }
    t->rate = TTS_RATE_DEFAULT;

    const char *m = model ? model : tts_default_model();
    if (!m) { snprintf(err, cap, "tts: no model (set KEPLER_TTS_ONNX)"); goto bad; }
    // kepler.json names the graph file and says which pipeline the directory
    // belongs to; the wrapper opens the manifest before touching the graph.
    if (pipeline_resolve_kind(&t->pipe, "tts", m, err, cap)) goto bad;
    m = t->pipe.graph;

    const char *family = manifest_get(&t->pipe.mf, "family");
    if (family && !strcmp(family, "silero")) {
        if (pipeline_open_cpu(&t->pipe, err, cap)) goto bad;
        t->silero = tts_silero_open(&t->pipe, err, cap);
        if (!t->silero) goto bad;
        t->rate = tts_silero_rate(t->silero);
        t->ram_mb = tts_silero_ram_mb(t->silero);
        Slot s;
        memset(&s, 0, sizeof s);
        snprintf(s.modality, sizeof s.modality, "tts");
        snprintf(s.file, sizeof s.file, "%s", m);
        snprintf(s.backend, sizeof s.backend, "cpu");
        snprintf(s.caps, sizeof s.caps, "speech");
        s.weights_mb = t->ram_mb;
        s.ram_mb = t->ram_mb;
        s.load_ms = (long long)(kllm_dt_ms(t_load0) + 0.5);
        char serr[128];
        if (slot_register(&s, serr, sizeof serr) == 0)
            snprintf(t->slot_id, sizeof t->slot_id, "%s", s.id);
        return t;
    }

    char vpath[512], cpath[512];
    const char *v = vocab;
    if (!v) v = getenv("KEPLER_TTS_VOCAB");
    if (!v || !*v) { model_side_path(t->pipe.root, "vocab.json", vpath, sizeof vpath); v = vpath; }
    const char *c = config;
    if (!c) c = getenv("KEPLER_TTS_CONFIG");
    if (!c || !*c) { model_side_path(t->pipe.root, "config.json", cpath, sizeof cpath); c = cpath; }

    if (pipeline_open_kind(&t->pipe, "tts", err, cap)) goto bad;
    if (tts_vocab_load(v, &t->vocab, err, cap)) goto bad;
    t->mms = tts_vocab_is_mms(&t->vocab);
    if (model_exists(c)) t->rate = config_rate(c);

    // kepler.json names the edges of the graph. Historical exports used
    // input_ids/attention_mask/sid, so those remain the defaults; a new
    // checkpoint only needs a manifest when it differs.
    const char *v_ = manifest_get(&t->pipe.mf, "text_input");
    snprintf(t->in_ids, sizeof t->in_ids, "%s", v_ && *v_ ? v_ : "input_ids");
    v_ = manifest_get(&t->pipe.mf, "mask_input");
    snprintf(t->in_mask, sizeof t->in_mask, "%s",
             v_ && *v_ ? v_ : "attention_mask");
    v_ = manifest_get(&t->pipe.mf, "sid_input");
    snprintf(t->in_sid, sizeof t->in_sid, "%s", v_ && *v_ ? v_ : "sid");
    t->rate = manifest_int(&t->pipe.mf, "rate", t->rate);
    v_ = manifest_get(&t->pipe.mf, "text_profile");
    if (v_ && !strcmp(v_, "mms")) t->mms = 1;
    else if (v_ && !strcmp(v_, "grapheme")) t->mms = 0;

    if (!has_value(t->pipe.model->inputs, t->pipe.model->n_inputs, t->in_ids) ||
        !has_value(t->pipe.model->inputs, t->pipe.model->n_inputs, t->in_mask)) {
        snprintf(err, cap, "tts: graph has no '%s'/'%s' inputs; this model "
                           "needs a kepler.json naming its edges",
                 t->in_ids, t->in_mask);
        goto bad;
    }
    // Multi-speaker grapheme exports (utrobinmv ru voices) take a speaker id.
    t->has_sid = has_value(t->pipe.model->inputs, t->pipe.model->n_inputs, t->in_sid);
    t->sid = manifest_int(&t->pipe.mf, "speaker", 0);
    const char *sp = getenv("KEPLER_TTS_SPEAKER");
    if (sp && *sp) t->sid = strtol(sp, NULL, 10);
    // MMS exports call the waveform "waveform", the transformers.js-style
    // grapheme exports call it "output".
    v_ = manifest_get(&t->pipe.mf, "audio_output");
    if (v_ && *v_ && has_value(t->pipe.model->outputs, t->pipe.model->n_outputs, v_))
        snprintf(t->out_name, sizeof t->out_name, "%s", v_);
    else if (has_value(t->pipe.model->outputs, t->pipe.model->n_outputs, "waveform"))
        snprintf(t->out_name, sizeof t->out_name, "waveform");
    else if (has_value(t->pipe.model->outputs, t->pipe.model->n_outputs, "output"))
        snprintf(t->out_name, sizeof t->out_name, "output");
    else {
        snprintf(err, cap, "tts: graph has no waveform output; this model "
                           "needs a kepler.json naming its edges");
        goto bad;
    }
    t->split_cut = tts_find_split(t->pipe.model);
    if (t->split_cut > 0 && tts_collect_split_inputs(t, t->split_cut)) {
        for (int i = 0; i < t->split_n; i++) free(t->split_in[i]);
        t->split_n = 0;
        t->split_cut = -1;
    }
    if (getenv("TTS_TIMING") && t->split_cut > 0)
        fprintf(stderr, "[tts] stream split at node %d/%d, %d boundary value(s)\n",
                t->split_cut, t->pipe.model->n_nodes, t->split_n);
    {
        Slot s;
        memset(&s, 0, sizeof s);
        snprintf(s.modality, sizeof s.modality, "tts");
        snprintf(s.file, sizeof s.file, "%s", m);
        snprintf(s.backend, sizeof s.backend, "%s",
                 ox_backend_name(t->pipe.exec) ? "gpu" : "cpu");
        snprintf(s.caps, sizeof s.caps, "speech");
        s.weights_mb = slot_file_mb(m);
        s.ram_mb = s.weights_mb;
        s.load_ms = (long long)(kllm_dt_ms(t_load0) + 0.5);
        t->ram_mb = s.ram_mb;
        char serr[128];
        if (slot_register(&s, serr, sizeof serr) == 0)
            snprintf(t->slot_id, sizeof t->slot_id, "%s", s.id);
    }
    return t;
bad:
    tts_close(t);
    return NULL;
}

void tts_close(TtsEngine *t) {
    if (!t) return;
    slot_unregister(t->slot_id);
    for (int i = 0; i < t->split_n; i++) free(t->split_in[i]);
    tts_silero_close(t->silero);
    tts_vocab_free(&t->vocab);
    pipeline_close(&t->pipe);
    free(t);
}

int tts_ready(const TtsEngine *t) {
    if (!t) return 0;
    if (t->silero) return tts_silero_ready(t->silero);
    return t->pipe.exec && t->vocab.n > 0;
}

long long tts_ram_mb(const TtsEngine *t) { return t ? t->ram_mb : 0; }

long long tts_vram_mb(const TtsEngine *t) {
    if (!t) return 0;
    if (t->silero) return tts_silero_vram_mb(t->silero);
    if (!t->pipe.exec) return 0;
    long long mb = t->vram_peak_mb;
    size_t bytes = ox_dev_bytes(t->pipe.exec);
    long long live = (long long)((bytes + ((1ull << 20) - 1)) >> 20);
    return mb > live ? mb : live;
}

int tts_rate(const TtsEngine *t) {
    return t && t->rate > 0 ? t->rate : TTS_RATE_DEFAULT;
}

static int tts_run_full(TtsEngine *t, TtsChunkFn cb, void *ctx,
                        int *stopped, char *err, size_t cap) {
    ox_set_range(t->pipe.exec, 0, ox_node_count(t->pipe.exec));
    if (ox_run(t->pipe.exec, err, cap)) return -1;
    const OtTensor *w = ox_get(t->pipe.exec, t->out_name);
    if (!w || w->dtype != ONNX_FLOAT || !w->nelem) {
        snprintf(err, cap, "tts: no waveform output");
        return -1;
    }
    if (cb && cb(ctx, w->data, w->nelem)) *stopped = 1;
    return 0;
}

int tts_synthesize_stream(TtsEngine *t, const char *text,
                          TtsChunkFn cb, void *ctx, char *err, size_t cap) {
    if (!tts_ready(t)) { snprintf(err, cap, "tts: engine is not ready"); return -1; }
    if (t->silero)
        return tts_silero_synthesize_stream(t->silero, text, cb, ctx, err, cap);
    int64_t *ids = NULL, *mask = NULL;
    size_t count = 0;
    TtsBound bd[TTS_SPLIT_MAX];
    memset(bd, 0, sizeof bd);
    int stream_used = 0, stopped = 0, rc = -1;
    int chunks = 0;
    size_t nout = 0;
    double t_bind = 0, t_prefix = 0, t_decode = 0, t_first = -1, t_full = 0;

    if (tts_text_to_ids(&t->vocab, text, t->mms, &ids, &count, err, cap)) return -1;
    // The grapheme ru voice was trained on sentences: below roughly six
    // characters it returns near-silence or clips the onset ("Да." is
    // silent, "Понял." loses its first consonant). The reference runtime
    // behaves the same way, so the caller has to supply context.
    if (!t->mms && count < 12)
        fprintf(stderr, "tts: very short text (%zu tokens): the voice may "
                        "silence or clip it\n", count);
    mask = malloc(count * sizeof *mask);
    if (!mask) {
        free(ids);
        snprintf(err, cap, "tts: out of memory");
        return -1;
    }
    for (size_t i = 0; i < count; i++) mask[i] = 1;

    int64_t dims[2] = { 1, (int64_t)count };
    int64_t sidv[1] = { (int64_t)t->sid };
    int64_t sid_dims[1] = { 1 };
    double t_bind0 = getenv("TTS_TIMING") ? tts_now_ms() : 0;
    if (ox_set_input(t->pipe.exec, t->in_ids, ONNX_INT64, dims, 2, ids) ||
        ox_set_input(t->pipe.exec, t->in_mask, ONNX_INT64, dims, 2, mask) ||
        (t->has_sid &&
         ox_set_input(t->pipe.exec, t->in_sid, ONNX_INT64, sid_dims, 1, sidv))) {
        snprintf(err, cap, "tts: cannot bind graph inputs");
        goto done;
    }
    t_bind = getenv("TTS_TIMING") ? tts_now_ms() - t_bind0 : 0;
    ox_reset_peak(t->pipe.exec);
    og_dev_peak_reset();

    if (t->split_cut <= 0) {
        double tf = getenv("TTS_TIMING") ? tts_now_ms() : 0;
        rc = tts_run_full(t, cb, ctx, &stopped, err, cap);
        if (getenv("TTS_TIMING")) t_full = tts_now_ms() - tf;
        goto done;
    }

    // Pin the boundary values before the prefix run so they survive its
    // liveness sweep. The prefix (text encoder + flow) then runs once.
    for (int i = 0; i < t->split_n; i++)
        if (ox_pin(t->pipe.exec, t->split_in[i])) {
            snprintf(err, cap, "tts: cannot pin streaming boundary");
            goto done;
        }
    stream_used = 1;
    double t0 = getenv("TTS_TIMING") ? tts_now_ms() : 0;
    ox_set_range(t->pipe.exec, 0, t->split_cut);
    if (ox_run(t->pipe.exec, err, cap)) goto done;
    t_prefix = getenv("TTS_TIMING") ? tts_now_ms() - t0 : 0;

    int tv[TTS_SPLIT_MAX], ntv = 0;
    int64_t T = 0;
    for (int i = 0; i < t->split_n; i++) {
        const OtTensor *bt = ox_get(t->pipe.exec, t->split_in[i]);
        if (!bt) {
            snprintf(err, cap, "tts: missing streaming boundary '%s'",
                     t->split_in[i]);
            goto done;
        }
        bd[i].name = t->split_in[i];
        bd[i].dtype = bt->dtype;
        bd[i].ndim = bt->ndim;
        bd[i].nelem = bt->nelem;
        bd[i].esz = onnx_dtype_size(bt->dtype);
        for (int d = 0; d < bt->ndim; d++) bd[i].dim[d] = bt->dim[d];
        bd[i].data = malloc(bt->nelem * bd[i].esz);
        if (!bd[i].data) {
            snprintf(err, cap, "tts: out of memory");
            goto done;
        }
        memcpy(bd[i].data, bt->data, bt->nelem * bd[i].esz);
        if (getenv("TTS_TIMING")) {
            fprintf(stderr, "[tts] boundary %s dtype %s dims", bd[i].name,
                    onnx_dtype_name(bt->dtype));
            for (int d = 0; d < bt->ndim; d++)
                fprintf(stderr, " %lld", (long long)bt->dim[d]);
            fprintf(stderr, "\n");
        }
        if (bt->dtype == ONNX_FLOAT && bt->ndim >= 2 &&
            bt->dim[bt->ndim - 1] > 1) {
            int64_t len = bt->dim[bt->ndim - 1];
            if (T && T != len) {
                snprintf(err, cap, "tts: streaming boundaries disagree on length");
                goto done;
            }
            T = len;
            tv[ntv++] = i;
        }
    }
    if (!ntv) {
        // A graph whose suffix has no time-varying edge is not a decoder we
        // can chunk. Fall back to one full run and stream its result.
        for (int i = 0; i < t->split_n; i++) ox_unbind(t->pipe.exec, t->split_in[i]);
        ox_unpin_all(t->pipe.exec);
        if (ox_set_input(t->pipe.exec, t->in_ids, ONNX_INT64, dims, 2, ids) ||
            ox_set_input(t->pipe.exec, t->in_mask, ONNX_INT64, dims, 2, mask) ||
            (t->has_sid &&
             ox_set_input(t->pipe.exec, t->in_sid, ONNX_INT64, sid_dims, 1, sidv))) {
            snprintf(err, cap, "tts: cannot rebind graph inputs");
            goto done;
        }
        t->split_cut = -1;
        double tf = getenv("TTS_TIMING") ? tts_now_ms() : 0;
        rc = tts_run_full(t, cb, ctx, &stopped, err, cap);
        if (getenv("TTS_TIMING")) t_full = tts_now_ms() - tf;
        goto done;
    }
    if (T <= 0) {
        snprintf(err, cap, "tts: streaming boundary has no time axis");
        goto done;
    }
    // Drop the full-length boundary copies on the device; each chunk is fed
    // from the host copies below.
    for (int i = 0; i < t->split_n; i++) ox_unbind(t->pipe.exec, t->split_in[i]);
    for (int i = 0; i < t->split_n; i++) {
        int is_tv = 0;
        for (int k = 0; k < ntv; k++) if (tv[k] == i) is_tv = 1;
        if (is_tv) continue;
        if (ox_set_input(t->pipe.exec, bd[i].name, bd[i].dtype, bd[i].dim,
                         bd[i].ndim, bd[i].data)) {
            snprintf(err, cap, "tts: cannot bind streaming boundary");
            goto done;
        }
    }

    int chunk = tts_env_int("KEPLER_TTS_CHUNK", 128, 4, 4096);
    int overlap = tts_env_int("KEPLER_TTS_OVERLAP", 16, 4, 1024);
    int first_chunk = tts_env_int("KEPLER_TTS_FIRST_CHUNK", 96, 4, chunk);
    if (overlap > chunk) overlap = chunk;
    if (first_chunk > chunk) first_chunk = chunk;

    ox_set_range(t->pipe.exec, t->split_cut, ox_node_count(t->pipe.exec));
    size_t hop = 0;
    for (int64_t a = 0; a < T; ) {
        int cs = (a == 0 && T > chunk) ? first_chunk : chunk;
        int64_t e = a + cs < T ? a + cs : T;
        int64_t a0 = a > overlap ? a - overlap : 0;
        int64_t e0 = e + overlap < T ? e + overlap : T;
        int64_t len = e0 - a0;
        for (int k = 0; k < ntv; k++) {
            int i = tv[k];
            int64_t lead = bd[i].nelem / T;
            size_t bytes = (size_t)lead * (size_t)len * bd[i].esz;
            char *packed = malloc(bytes ? bytes : 1);
            if (!packed) {
                snprintf(err, cap, "tts: out of memory");
                goto done;
            }
            for (int64_t l = 0; l < lead; l++)
                memcpy(packed + (size_t)l * (size_t)len * bd[i].esz,
                       (char *)bd[i].data +
                           ((size_t)l * (size_t)T + (size_t)a0) * bd[i].esz,
                       (size_t)len * bd[i].esz);
            int64_t zdim[8];
            memcpy(zdim, bd[i].dim, sizeof zdim);
            zdim[bd[i].ndim - 1] = len;
            int setrc = ox_set_input(t->pipe.exec, bd[i].name, bd[i].dtype, zdim,
                                     bd[i].ndim, packed);
            free(packed);
            if (setrc) {
                snprintf(err, cap, "tts: cannot bind chunk boundary");
                goto done;
            }
        }
        double tc = getenv("TTS_TIMING") ? tts_now_ms() : 0;
        if (ox_run(t->pipe.exec, err, cap)) goto done;
        if (getenv("TTS_TIMING")) t_decode += tts_now_ms() - tc;
        chunks++;
        const OtTensor *w = ox_get(t->pipe.exec, t->out_name);
        if (!w || w->dtype != ONNX_FLOAT || !w->nelem) {
            snprintf(err, cap, "tts: no waveform output");
            goto done;
        }
        if (!hop) {
            if ((size_t)len == 0 || w->nelem % (size_t)len) {
                snprintf(err, cap, "tts: decoder output is not a whole hop grid");
                goto done;
            }
            hop = w->nelem / (size_t)len;
        }
        size_t off = (size_t)(a - a0) * hop;
        size_t want = (size_t)(e - a) * hop;
        if (off > w->nelem) off = w->nelem;
        if (want > w->nelem - off) want = w->nelem - off;
        if (want && cb && cb(ctx, (const float *)w->data + off, want)) {
            stopped = 1;
            break;
        }
        nout += want;
        if (t_first < 0 && getenv("TTS_TIMING")) t_first = tts_now_ms() - t0;
        a = e;
    }
    rc = 0;

done:
    for (int i = 0; i < t->split_n; i++) free(bd[i].data);
    if (stream_used) {
        for (int i = 0; i < t->split_n; i++) ox_unbind(t->pipe.exec, t->split_in[i]);
        ox_unbind(t->pipe.exec, t->out_name);
        ox_unpin_all(t->pipe.exec);
        ox_set_range(t->pipe.exec, 0, ox_node_count(t->pipe.exec));
    }
    {
        // The executor reports live tensors; the backend pool keeps freed
        // blocks resident for reuse, so account for the reserved high-water
        // above what the shared ONNX pool held before this engine opened.
        size_t live = ox_dev_peak(t->pipe.exec);
        size_t g = og_dev_peak_bytes();
        size_t used = g > t->pipe.dev_base ? g - t->pipe.dev_base : 0;
        if (live > used) used = live;
        long long mb = (long long)((used + ((1ull << 20) - 1)) >> 20);
        if (mb > t->vram_peak_mb) t->vram_peak_mb = mb;
    }
    if (getenv("TTS_TIMING")) {
        if (stream_used)
            fprintf(stderr, "[tts_t] bind %.3f s, prefix %.3f s, %d chunk(s), "
                            "decode %.3f s, %zu samples, first audio %.3f s, "
                            "vram %lld MB%s\n",
                    t_bind / 1e3, t_prefix / 1e3, chunks, t_decode / 1e3, nout,
                    t_first < 0 ? 0.0 : t_first / 1e3, tts_vram_mb(t),
                    rc < 0 ? ", failed" : stopped ? ", stopped" : "");
        else
            fprintf(stderr, "[tts_t] bind %.3f s, run %.3f s, %zu samples, "
                            "vram %lld MB%s\n",
                    t_bind / 1e3, t_full / 1e3, nout, tts_vram_mb(t),
                    rc < 0 ? ", failed" : stopped ? ", stopped" : "");
    }
    free(ids);
    free(mask);
    return stopped ? 1 : rc;
}

int tts_synthesize(TtsEngine *t, const char *text,
                   float **pcm, size_t *n, char *err, size_t cap) {
    if (!pcm || !n) { snprintf(err, cap, "tts: bad output pointer"); return -1; }
    *pcm = NULL;
    *n = 0;
    TtsCollect c = {0};
    int rc = tts_synthesize_stream(t, text, tts_collect_cb, &c, err, cap);
    if (rc < 0 || c.fail) {
        if (c.fail) snprintf(err, cap, "tts: out of memory");
        free(c.pcm);
        return -1;
    }
    *pcm = c.pcm;
    *n = c.n;
    return 0;
}
