// vision.c — Qwen3.5-VL CLIP vision tower on the CPU.
//
// Reference implementation: llama.cpp tools/mtmd (models/qwen3vl.cpp,
// mtmd-image.cpp). The graph is patch embed -> learned position -> 12 ViT
// blocks (LayerNorm, qkv, 2D vision RoPE, full attention, GELU FFN) ->
// post LayerNorm -> 2x2 spatial merge -> projector (mm.0 GELU mm.2).
// Image decoding and preprocessing live in vision_image.c.
#include "vision.h"
#include "vision_internal.h"
#include "gguf.h"
#include "qfmt.h"
#include "par.h"
#include "backend_ops.h"
#include "gemm_f32.h"
#include "manifest.h"
#include "families.h"
#include "model_dir.h"
#include "pipelines.h"
#include "clocksub.h"
#include "slots.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static char g_err[192];

const char *vision_error(void) { return g_err; }

const char *vision_default_mmproj(void) {
    const KllmPipelineKind *k = kllm_pipeline_find("vision");
    if (!k) return NULL;
    const char *e = getenv(k->env_model);
    if (e && *e) return e;
    // The directory, not the file: its kepler.json names the mmproj, the same
    // way TTS discovery returns a directory and lets the manifest pick the
    // graph.
    static char buf[1024];
    if (kllm_pipeline_find_installed(k, buf, sizeof buf)) return buf;
    return NULL;
}

static void set_err(const char *what, const char *name) {
    snprintf(g_err, sizeof g_err, "%s%s%s", what, name ? ": " : "", name ? name : "");
}

void vision_set_error(const char *what, const char *name) { set_err(what, name); }

float *vision_load_f32(GgufFile *g, const char *name, size_t want) {
    GgufTensor *t = gguf_find(g, name);
    if (!t) { set_err("missing tensor", name); return NULL; }
    size_t n = 1;
    for (uint32_t i = 0; i < t->nd; i++) n *= (size_t)t->dims[i];
    if (want && n != want) { set_err("tensor size mismatch", name); return NULL; }
    if (t->type != GG_F32) { set_err("tensor is not F32", name); return NULL; }
    float *p = malloc(n * sizeof *p);
    if (!p) { set_err("out of memory", name); return NULL; }
    memcpy(p, gguf_tensor_data(g, t), n * sizeof *p);
    return p;
}

// Convert an F16/F32 GGUF matrix to row-major F32 [rows][cols].
float *vision_load_mat(GgufFile *g, const char *name, int rows, int cols) {
    GgufTensor *t = gguf_find(g, name);
    if (!t) { set_err("missing tensor", name); return NULL; }
    size_t n = 1;
    for (uint32_t i = 0; i < t->nd; i++) n *= (size_t)t->dims[i];
    if ((size_t)rows * cols != n) { set_err("tensor shape mismatch", name); return NULL; }
    const uint8_t *src = gguf_tensor_data(g, t);
    float *p = malloc(n * sizeof *p);
    if (!p) { set_err("out of memory", name); return NULL; }
    if (t->type == GG_F32) {
        memcpy(p, src, n * sizeof *p);
    } else if (t->type == GG_F16) {
        const uint16_t *h = (const uint16_t *)src;
        for (size_t i = 0; i < n; i++) p[i] = qf_half2float(h[i]);
    } else {
        set_err("unsupported tensor type", name);
        free(p);
        return NULL;
    }
    return p;
}

void vision_free(VisionEngine *v) {
    if (!v) return;
    slot_unregister(v->slot_id);
    vision_gemma4_free(v);
    free(v->patch_w[0]); free(v->patch_w[1]); free(v->patch_ws); free(v->patch_b);
    free(v->pos); free(v->post_w); free(v->post_b);
    if (v->layers) for (int i = 0; i < v->L; i++) {
        VL *l = &v->layers[i];
        free(l->ln1_w); free(l->ln1_b);
        free(l->qkv_w); free(l->qkv_b);
        free(l->out_w); free(l->out_b);
        free(l->ln2_w); free(l->ln2_b);
        free(l->up_w); free(l->up_b);
        free(l->down_w); free(l->down_b);
    }
    free(v->layers);
    free(v->mm0_w); free(v->mm0_b);
    free(v->mm2_w); free(v->mm2_b);
    free(v);
}

// A directory is a model directory: kepler.json names the mmproj file, and a
// manifest that belongs to another pipeline is an error, not a guess. A plain
// file path still works, but a sibling manifest must agree on the kind.
static const char *vision_mmproj_path(const char *path, char *out, size_t cap) {
    char mpath[1024], merr[256];
    const char *mfp = model_manifest_path(path, "KEPLER_VISION_MANIFEST",
                                          mpath, sizeof mpath);
    KeplerManifest mf;
    int rc = manifest_load(&mf, mfp, merr, sizeof merr);
    if (rc < 0) { set_err("manifest", merr); return NULL; }
    if (rc > 0) {
        if (!model_is_dir(path)) snprintf(out, cap, "%s", path);
        else model_side_path(path, "mmproj.gguf", out, cap);
        return out;
    }

    if (model_check_manifest(mfp, &mf, "vision", g_err, sizeof g_err) < 0) {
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

static int vision_peek(const char *mmproj_path, int *dim, int *arch_out,
                       char *err, size_t errcap) {
    if (dim) *dim = 0;
    if (arch_out) *arch_out = -1;
    char resolved[1024];
    g_err[0] = 0;
    const char *rp = vision_mmproj_path(mmproj_path, resolved, sizeof resolved);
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
    const char *pt = gguf_str(&g, "clip.projector_type");
    if (!pt) pt = gguf_str(&g, "clip.vision.projector_type");
    int varch = -1;
    if (pt && !strcmp(pt, "qwen3vl_merger")) varch = VISION_ARCH_QWEN3VL;
    else if (pt && !strcmp(pt, "gemma4v")) varch = VISION_ARCH_GEMMA4V;
    if (varch < 0) {
        if (err) snprintf(err, errcap, "%s: unsupported projector %s", rp, pt ? pt : "?");
        gguf_close(&g);
        return -1;
    }
    uint32_t proj = 0;
    if (gguf_u32(&g, "clip.vision.projection_dim", &proj) || proj == 0) {
        if (err) snprintf(err, errcap, "%s: missing clip.vision.projection_dim", rp);
        gguf_close(&g);
        return -1;
    }
    gguf_close(&g);
    if (dim) *dim = (int)proj;
    if (arch_out) *arch_out = varch;
    return 0;
}

int vision_peek_dim(const char *mmproj_path, int *dim, char *err, size_t errcap) {
    return vision_peek(mmproj_path, dim, NULL, err, errcap);
}

int vision_peek_arch(const char *mmproj_path, int *arch, char *err, size_t errcap) {
    return vision_peek(mmproj_path, NULL, arch, err, errcap);
}

// The two patch kernels are always used as their sum; folding them once keeps
// the embedding GEMM to a single matrix.
int vision_patch_fuse(VisionEngine *v) {
    size_t n = (size_t)v->C * 3 * v->patch * v->patch;
    float *w = malloc(n * sizeof *w);
    if (!w) { set_err("out of memory", "patch kernel"); return -1; }
    for (size_t i = 0; i < n; i++) w[i] = v->patch_w[0][i] + v->patch_w[1][i];
    v->patch_ws = w;
    return 0;
}

static void vision_slot_register(VisionEngine *v, const char *mmproj_path,
                                 double t_load0) {
    Slot s;
    memset(&s, 0, sizeof s);
    snprintf(s.modality, sizeof s.modality, "vision");
    snprintf(s.file, sizeof s.file, "%s", mmproj_path);
    snprintf(s.backend, sizeof s.backend, "cpu");
    snprintf(s.caps, sizeof s.caps, "image,embed");
    s.weights_mb = slot_file_mb(mmproj_path);
    s.ram_mb = s.weights_mb;
    s.load_ms = (long long)(kllm_dt_ms(t_load0) + 0.5);
    v->ram_mb = s.ram_mb;
    char serr[128];
    if (slot_register(&s, serr, sizeof serr) == 0)
        snprintf(v->slot_id, sizeof v->slot_id, "%s", s.id);
}

VisionEngine *vision_load(const char *mmproj_path) {
    double t_load0 = kllm_now_ms();
    char resolved[1024];
    const char *rp = vision_mmproj_path(mmproj_path, resolved, sizeof resolved);
    if (!rp) return NULL;
    mmproj_path = rp;
    GgufFile g;
    g_err[0] = 0;
    if (gguf_open(&g, mmproj_path)) {
        snprintf(g_err, sizeof g_err, "cannot open %s: %s", mmproj_path,
                 gguf_error(&g));
        return NULL;
    }
    VisionEngine *v = calloc(1, sizeof *v);
    if (!v) { gguf_close(&g); set_err("out of memory", NULL); return NULL; }

    const char *arch = gguf_str(&g, "general.architecture");
    if (!arch || strcmp(arch, "clip")) {
        set_err("not a clip mmproj", arch);
        goto fail;
    }
    const char *proj_type = gguf_str(&g, "clip.projector_type");
    if (!proj_type) proj_type = gguf_str(&g, "clip.vision.projector_type");
    if (proj_type && !strcmp(proj_type, "gemma4v")) {
        if (vision_gemma4_load(v, &g)) goto fail;
        gguf_close(&g);
        vision_slot_register(v, mmproj_path, t_load0);
        return v;
    }
    if (!proj_type || strcmp(proj_type, "qwen3vl_merger")) {
        set_err("unsupported projector", proj_type);
        goto fail;
    }
    v->arch = VISION_ARCH_QWEN3VL;

    uint32_t u;
#define U32(field, key) do { if (gguf_u32(&g, key, &u)) { set_err("missing metadata", key); goto fail; } v->field = (int)u; } while (0)
    U32(C, "clip.vision.embedding_length");
    U32(F, "clip.vision.feed_forward_length");
    U32(L, "clip.vision.block_count");
    U32(H, "clip.vision.attention.head_count");
    U32(patch, "clip.vision.patch_size");
    U32(img_size, "clip.vision.image_size");
    U32(proj, "clip.vision.projection_dim");
    U32(merge, "clip.vision.spatial_merge_size");
#undef U32
    if (gguf_f32(&g, "clip.vision.attention.layer_norm_epsilon", &v->eps))
        v->eps = 1e-6f;
    if (v->C <= 0 || v->F <= 0 || v->L <= 0 || v->H <= 0 || v->patch <= 0 ||
        v->proj <= 0 || v->merge != 2 || v->C % v->H) {
        set_err("bad vision hyperparameters", NULL);
        goto fail;
    }
    v->D = v->C / v->H;

    GgufKV *kv = gguf_kv(&g, "clip.vision.image_mean");
    if (!kv || kv->type != 9 || !kv->arr_f32 || kv->arr_n < 3) { set_err("missing metadata", "image_mean"); goto fail; }
    for (int i = 0; i < 3; i++) v->mean[i] = kv->arr_f32[i];
    kv = gguf_kv(&g, "clip.vision.image_std");
    if (!kv || kv->type != 9 || !kv->arr_f32 || kv->arr_n < 3) { set_err("missing metadata", "image_std"); goto fail; }
    for (int i = 0; i < 3; i++) v->std[i] = kv->arr_f32[i];

    // Defaults: cap a photo at 131072 px (~352x352, 121 merged vision
    // tokens). The ViT attention is quadratic in patches and each image pad
    // costs a full text prefill pass, so 1 MPix was unusable on the 4B partial
    // offload; 256x256 misread small text, while 352x352 read the test images
    // exactly for ~1/2 the latency of 512x512. KEPLER_VISION_MAX_PIXELS
    // raises or lowers it.
    v->min_pixels = 8192;
    v->max_pixels = 131072;
    {
        const char *mp = getenv("KEPLER_VISION_MAX_PIXELS");
        if (mp && *mp) {
            long long px = atoll(mp);
            if (px >= v->min_pixels && px <= 67108864LL)
                v->max_pixels = (int)px;
        }
    }

    GgufTensor *pt = gguf_find(&g, "v.position_embd.weight");
    if (!pt) { set_err("missing tensor", "v.position_embd.weight"); goto fail; }
    v->n_per_side = (int)lround(sqrt((double)pt->dims[1]));
    if ((int64_t)v->n_per_side * v->n_per_side != (int64_t)pt->dims[1] ||
        v->n_per_side * v->patch != v->img_size) {
        set_err("unexpected position embedding grid", NULL);
        goto fail;
    }

    v->patch_w[0] = vision_load_mat(&g, "v.patch_embd.weight",   v->C, 3 * v->patch * v->patch);
    v->patch_w[1] = vision_load_mat(&g, "v.patch_embd.weight.1", v->C, 3 * v->patch * v->patch);
    v->patch_b    = vision_load_f32(&g, "v.patch_embd.bias", v->C);
    v->pos        = vision_load_mat(&g, "v.position_embd.weight", v->n_per_side * v->n_per_side, v->C);
    v->post_w     = vision_load_f32(&g, "v.post_ln.weight", v->C);
    v->post_b     = vision_load_f32(&g, "v.post_ln.bias", v->C);
    if (!v->patch_w[0] || !v->patch_w[1] || !v->patch_b || !v->pos || !v->post_w || !v->post_b)
        goto fail;
    if (vision_patch_fuse(v)) goto fail;

    v->layers = calloc((size_t)v->L, sizeof *v->layers);
    if (!v->layers) { set_err("out of memory", NULL); goto fail; }
    char name[96];
    for (int i = 0; i < v->L; i++) {
        VL *l = &v->layers[i];
#define T(dst, suffix, rows, cols) do { \
        snprintf(name, sizeof name, "v.blk.%d.%s", i, suffix); \
        dst = vision_load_mat(&g, name, rows, cols); if (!dst) goto fail; } while (0)
#define B(dst, suffix, n) do { \
        snprintf(name, sizeof name, "v.blk.%d.%s", i, suffix); \
        dst = vision_load_f32(&g, name, n); if (!dst) goto fail; } while (0)
        B(l->ln1_w, "ln1.weight", v->C);
        B(l->ln1_b, "ln1.bias", v->C);
        T(l->qkv_w, "attn_qkv.weight", 3 * v->C, v->C);
        B(l->qkv_b, "attn_qkv.bias", 3 * v->C);
        T(l->out_w, "attn_out.weight", v->C, v->C);
        B(l->out_b, "attn_out.bias", v->C);
        B(l->ln2_w, "ln2.weight", v->C);
        B(l->ln2_b, "ln2.bias", v->C);
        T(l->up_w, "ffn_up.weight", v->F, v->C);
        B(l->up_b, "ffn_up.bias", v->F);
        T(l->down_w, "ffn_down.weight", v->C, v->F);
        B(l->down_b, "ffn_down.bias", v->C);
#undef T
#undef B
    }

    v->proj_in = 4 * v->C;
    v->mm0_w = vision_load_mat(&g, "mm.0.weight", v->proj_in, v->proj_in);
    v->mm0_b = vision_load_f32(&g, "mm.0.bias", v->proj_in);
    v->mm2_w = vision_load_mat(&g, "mm.2.weight", v->proj, v->proj_in);
    v->mm2_b = vision_load_f32(&g, "mm.2.bias", v->proj);
    if (!v->mm0_w || !v->mm0_b || !v->mm2_w || !v->mm2_b)
        goto fail;

    gguf_close(&g);
    vision_slot_register(v, mmproj_path, t_load0);
    return v;

fail:
    gguf_close(&g);
    vision_free(v);
    return NULL;
}

int vision_arch(const VisionEngine *v) { return v ? v->arch : -1; }
int vision_text_dim(const VisionEngine *v) { return v ? v->proj : 0; }

// Host megabytes the projector keeps resident (weights read from the mmproj).
long long vision_ram_mb(const VisionEngine *v) { return v ? v->ram_mb : 0; }
int vision_image_size(const VisionEngine *v) { return v ? v->img_size : 0; }
int vision_patch_size(const VisionEngine *v) { return v ? v->patch : 0; }
int vision_merge(const VisionEngine *v) { return v ? v->merge : 0; }

// ---------------------------------------------------------------------------
// encoder

// Optional diagnostics: KLLM_VISION_DUMP=<dir> writes selected stage tensors
// as [nd,ne0..ne3] ints followed by f32 data, the same format the mtmd debug
// tooling uses.
static void dump_stage(const char *name, const float *x, int n, int dim) {
    static const char *dir;
    static int checked;
    if (!checked) { dir = getenv("KLLM_VISION_DUMP"); checked = 1; }
    if (!dir || !*dir) return;
    char path[512];
    snprintf(path, sizeof path, "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    int hdr[5] = { 2, dim, n, 1, 1 };
    fwrite(hdr, sizeof hdr, 1, f);
    fwrite(x, sizeof *x, (size_t)n * dim, f);
    fclose(f);
}

typedef struct {
    int n, H, D;
    const float *qkv;
    float *out;
    const BackendOps *ops;
} AttnJob;

typedef struct {
    const BackendOps *ops;
    float *scores;
    int rows, cols, tasks;
} SoftmaxJob;

static void softmax_worker(void *arg, int id) {
    SoftmaxJob *j = arg;
    int r0 = id * j->rows / j->tasks;
    int r1 = (id + 1) * j->rows / j->tasks;
    if (r1 > r0)
        j->ops->softmax_f32(j->scores + (size_t)r0 * j->cols,
                            j->scores + (size_t)r0 * j->cols,
                            r1 - r0, j->cols);
}

// One attention head through the shared f32 GEMMs. Q/K/V are gathered into
// contiguous [n, D] rows once, then query blocks are scored with nt (keys x
// queries -> [qb, n]), softmaxed and multiplied by V with nn. The old scalar
// triple loop took minutes for a 1 MPix photo on four cores; this keeps the
// same math (up to the dot-product accumulation order) and stays within a
// block-sized score buffer instead of allocating qb * n for every query row.
static int attn_head(const AttnJob *a, int h) {
    const int n = a->n, D = a->D, C = a->H * D;
    const int qb = 64;
    const size_t nd = (size_t)n * D;
    float *qh = malloc(nd * sizeof *qh);
    float *kh = malloc(nd * sizeof *kh);
    float *vh = malloc(nd * sizeof *vh);
    float *scores = malloc((size_t)qb * n * sizeof *scores);
    float *out = malloc((size_t)qb * D * sizeof *out);
    if (!qh || !kh || !vh || !scores || !out) {
        free(qh); free(kh); free(vh); free(scores); free(out);
        return -1;
    }
    for (int t = 0; t < n; t++) {
        const float *src = a->qkv + (size_t)t * 3 * C;
        memcpy(qh + (size_t)t * D, src + (size_t)h * D, (size_t)D * sizeof *src);
        memcpy(kh + (size_t)t * D, src + (size_t)C + (size_t)h * D, (size_t)D * sizeof *src);
        memcpy(vh + (size_t)t * D, src + (size_t)2 * C + (size_t)h * D, (size_t)D * sizeof *src);
    }
    const float scale = 1.0f / sqrtf((float)D);
    int rc = 0;
    for (int q0 = 0; q0 < n && !rc; q0 += qb) {
        int qn = n - q0 < qb ? n - q0 : qb;
        // Kh: [n, D], Qblock: [qn, D] -> scores [qn, n] (query row, key col).
        if (a->ops->matmul_nt(kh, n, D, qh + (size_t)q0 * D, qn,
                              scores, NULL))
            rc = -1;
        for (size_t i = 0; i < (size_t)qn * n && !rc; i++)
            scores[i] *= scale;
        if (!rc) {
            // expf over every (head, row, key) dominates large images; split
            // the query block rows across the CPU pool.
            int ntasks = par_threads() * 2;
            if (ntasks > qn) ntasks = qn;
            SoftmaxJob sj = { a->ops, scores, qn, n, ntasks };
            if (ntasks > 1) par_run(ntasks, softmax_worker, &sj);
            else if (a->ops->softmax_f32(scores, scores, qn, n)) rc = -1;
        }
        // P [qn, n] * V [n, D] -> out: blocked so V is read once per tile
        // instead of once per query row.
        if (!rc) gemm_f32_nn_fast(scores, qn, n, vh, D, out);
        for (int r = 0; r < qn && !rc; r++)
            memcpy(a->out + (size_t)(q0 + r) * C + (size_t)h * D,
                   out + (size_t)r * D, (size_t)D * sizeof *out);
    }
    free(qh); free(kh); free(vh); free(scores); free(out);
    return rc;
}

static void apply_vision_rope(float *qkv, int n, int H, int D, const int *rows, const int *cols) {
    // 2D vision RoPE: 32 half-split pairs (i with i+32). Sectors 0-15 use the
    // row position and sectors 16-31 the column position; the frequency ramp
    // restarts at each section (ggml_rope_multi, GGML_ROPE_TYPE_VISION).
    const int C = H * D;
    const int rot = D / 2;
    const int half = rot / 2;
    float freq[64];
    const float theta_scale = powf(10000.0f, -2.0f / (float)rot);
    for (int i = 0; i < rot; i++) freq[i] = powf(theta_scale, (float)(i % half));
    for (int t = 0; t < n; t++) {
        // The same 32 cos/sin pairs apply to every head and to q and k.
        float cbuf[64], sbuf[64];
        for (int i = 0; i < rot; i++) {
            float pos = i < half ? (float)rows[t] : (float)cols[t];
            float angle = pos * freq[i];
            cbuf[i] = cosf(angle);
            sbuf[i] = sinf(angle);
        }
        float *tok = qkv + (size_t)t * 3 * C;
        for (int part = 0; part < 2; part++) {
            float *base = tok + (size_t)part * C;
            for (int h = 0; h < H; h++) {
                float *x = base + (size_t)h * D;
                for (int i = 0; i < rot; i++) {
                    float c = cbuf[i], s = sbuf[i];
                    float x0 = x[i], x1 = x[i + rot];
                    x[i]       = x0 * c - x1 * s;
                    x[i + rot] = x0 * s + x1 * c;
                }
            }
        }
    }
}

// 2x2 merge (tokens are already in block-grouped order) and the two-layer
// projector on the CPU. Shared by the CPU tower and the GPU tower, which
// returns its post-LayerNorm hidden states here: the projector is only ~14
// GFLOP and its 64 MB mm.0 weight cannot sit beside a partial LLM offload.
static int vision_project(const VisionEngine *v, const float *x, int n,
                          float **out, int *n_tokens) {
    const BackendOps *bo = backend_ops_find("cpu");
    if (!bo) { set_err("backend ops unavailable", "cpu"); return -1; }
    const int nt = n / 4, pin = v->proj_in;
    float *merged = malloc((size_t)n * v->C * sizeof *merged);
    float *proj = malloc((size_t)nt * pin * sizeof *proj);
    float *res = malloc((size_t)nt * v->proj * sizeof *res);
    if (!merged || !proj || !res) {
        free(merged); free(proj); free(res);
        set_err("out of memory", NULL);
        return -1;
    }
    memcpy(merged, x, (size_t)n * v->C * sizeof *merged);  // block-grouped already
    bo->matmul_nt(v->mm0_w, pin, pin, merged, nt, proj, v->mm0_b);
    bo->gelu(proj, proj, (size_t)nt * pin);
    bo->matmul_nt(v->mm2_w, v->proj, pin, proj, nt, res, v->mm2_b);
    free(merged); free(proj);
    *out = res;
    if (n_tokens) *n_tokens = nt;
    return 0;
}

int vision_encode(const VisionEngine *v, const float *pix, int tw, int th,
                  float **out, int *n_tokens) {
    if (!v) { set_err("no vision engine", NULL); return -1; }
    if (v->arch == VISION_ARCH_GEMMA4V)
        return vision_gemma4_encode(v, pix, tw, th, out, n_tokens);
    const BackendOps *bo = backend_ops_find("cpu");
    if (!bo) { set_err("backend ops unavailable", "cpu"); return -1; }
    const int C = v->C, F = v->F, H = v->H, D = v->D, P = v->patch;
    const int Wp = tw / P, Hp = th / P;
    if (Wp < 2 || Hp < 2 || (Wp & 1) || (Hp & 1)) {
        set_err("image size must be a multiple of patch_size*merge", NULL);
        return -1;
    }
    const int n = Wp * Hp;
    const size_t plane = (size_t)tw * th;

    float *x   = malloc((size_t)n * C * sizeof *x);
    float *qkv = malloc((size_t)n * 3 * C * sizeof *qkv);
    float *att = malloc((size_t)n * C * sizeof *att);
    float *ff  = malloc((size_t)n * F * sizeof *ff);
    if (!x || !qkv || !att || !ff) {
        free(x); free(qkv); free(att); free(ff);
        set_err("out of memory", NULL);
        return -1;
    }

    // Patch embedding and learned position, in 2x2-block order.
    // The embedding is one GEMM: gather each token's 3*patch*patch pixels into
    // a row and multiply by the fused (summed) patch kernel. The old scalar
    // loop spent most of the encode time here; the GEMM is ~50x faster.
    const int Kp = 3 * P * P;
    float *pat = malloc((size_t)n * Kp * sizeof *pat);
    if (!pat) { free(x); free(qkv); free(att); free(ff); set_err("out of memory", NULL); return -1; }
    int tok = 0;
    for (int ty = 0; ty < Hp / 2; ty++)
        for (int tx = 0; tx < Wp / 2; tx++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    int py = ty * 2 + dy, px = tx * 2 + dx;
                    float *dst = pat + (size_t)tok * Kp;
                    for (int c = 0; c < 3; c++)
                        for (int ky = 0; ky < P; ky++)
                            memcpy(dst + c * P * P + ky * P,
                                   pix + c * plane + (size_t)(py * P + ky) * tw + px * P,
                                   (size_t)P * sizeof *dst);
                    tok++;
                }
    bo->matmul_nt(v->patch_ws, C, Kp, pat, n, x, v->patch_b);
    free(pat);

    // learned absolute position, bilinear resize with align_corners
    tok = 0;
    for (int ty = 0; ty < Hp / 2; ty++) {
        for (int tx = 0; tx < Wp / 2; tx++) {
            for (int dy = 0; dy < 2; dy++) {
                for (int dx = 0; dx < 2; dx++) {
                    int py = ty * 2 + dy, px = tx * 2 + dx;
                    float *dst = x + (size_t)tok * C;
                    const int ns = v->n_per_side;
                    float sy = (Hp > 1) ? (float)py * (ns - 1) / (Hp - 1) : 0.0f;
                    float sx = (Wp > 1) ? (float)px * (ns - 1) / (Wp - 1) : 0.0f;
                    int y0 = (int)floorf(sy), x0 = (int)floorf(sx);
                    int y1 = y0 < ns - 1 ? y0 + 1 : ns - 1;
                    int x1 = x0 < ns - 1 ? x0 + 1 : ns - 1;
                    float fy = sy - (float)y0, fx = sx - (float)x0;
                    if (fy < 0.0f) fy = 0.0f;
                    else if (fy > 1.0f) fy = 1.0f;
                    if (fx < 0.0f) fx = 0.0f;
                    else if (fx > 1.0f) fx = 1.0f;
                    const float *p00 = v->pos + ((size_t)y0 * ns + x0) * C;
                    const float *p01 = v->pos + ((size_t)y0 * ns + x1) * C;
                    const float *p10 = v->pos + ((size_t)y1 * ns + x0) * C;
                    const float *p11 = v->pos + ((size_t)y1 * ns + x1) * C;
                    for (int o = 0; o < C; o++) {
                        float a = p00[o] * (1 - fx) + p01[o] * fx;
                        float b = p10[o] * (1 - fx) + p11[o] * fx;
                        dst[o] += a * (1 - fy) + b * fy;
                    }
                    tok++;
                }
            }
        }
    }

    // Remember each token's row/col for the vision RoPE.
    int *rows = malloc((size_t)n * sizeof *rows);
    int *cols = malloc((size_t)n * sizeof *cols);
    if (!rows || !cols) { free(rows); free(cols); free(x); free(qkv); free(att); free(ff); set_err("out of memory", NULL); return -1; }
    tok = 0;
    for (int ty = 0; ty < Hp / 2; ty++)
        for (int tx = 0; tx < Wp / 2; tx++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    rows[tok] = ty * 2 + dy;
                    cols[tok] = tx * 2 + dx;
                    tok++;
                }
    dump_stage("inp_pos_emb", x, n, C);

    // GPU tower. The CPU keeps the patch embedding and is the reference path;
    // a device failure falls back here without touching x.
    //
    // KEPLER_VISION_GPU=1 forces the card, =0 forces the CPU, and unset lets
    // the encoder choose. Uploading the weights is a fixed cost while the CPU
    // scales with the patch grid, so the two cross over: on the GT 740M 48
    // patch tokens (12 output tokens) are a wash and 96 (24 output) are
    // already ~2x on the card. The threshold is that measured crossing with
    // margin; `make conform-vision` is the check.
    const char *gpu_env = getenv("KEPLER_VISION_GPU");
    int use_gpu = gpu_env ? strcmp(gpu_env, "0") != 0 : n >= 96;
    if (use_gpu) {
        float *gres = NULL;
        int gnt = 0;
        if (vision_encode_gpu(v, x, n, rows, cols, &gres, &gnt) == 0 && gres) {
            free(rows); free(cols);
            free(x); free(qkv); free(att); free(ff);
            int rc = vision_project(v, gres, gnt, out, n_tokens);
            free(gres);
            return rc;
        }
        static int warned;
        if (!warned) {
            warned = 1;
            fprintf(stderr, "[vision] GPU path unavailable; encoding on the CPU\n");
        }
    }

    for (int il = 0; il < v->L; il++) {
        VL *l = &v->layers[il];
        // qkv = W * ln1(x)
        float *h = malloc((size_t)n * C * sizeof *h);
        if (!h) break;
        memcpy(h, x, (size_t)n * C * sizeof *h);
        bo->layernorm_f32(h, h, l->ln1_w, l->ln1_b, n, C, v->eps);
        if (il == 0) dump_stage("ln1-0", h, n, C);
        bo->matmul_nt(l->qkv_w, 3 * C, C, h, n, qkv, l->qkv_b);
        free(h);
        if (il == 0) dump_stage("node_35", qkv, n, 3 * C);
        apply_vision_rope(qkv, n, H, D, rows, cols);
        if (il == 0) {
            float *qq = malloc((size_t)n * C * sizeof *qq);
            if (qq) {
                for (int t = 0; t < n; t++)
                    memcpy(qq + (size_t)t * C, qkv + (size_t)t * 3 * C, (size_t)C * sizeof *qq);
                dump_stage("Qcur_rope-0", qq, n, C);
                free(qq);
            }
        }
        AttnJob aj = { n, H, D, qkv, att, bo };
        int ar = 0;
        for (int h = 0; h < H && !ar; h++) ar = attn_head(&aj, h);
        if (ar) {
            free(rows); free(cols); free(x); free(qkv); free(att); free(ff);
            set_err("out of memory", NULL);
            return -1;
        }
        // attention output projection
        bo->matmul_nt(l->out_w, C, C, att, n, qkv, l->out_b);
        if (il == 0) dump_stage("attn_out-0", qkv, n, C);
        bo->add(x, x, qkv, (size_t)n * C);
        // ln2 + FFN
        float *h2 = malloc((size_t)n * C * sizeof *h2);
        if (!h2) break;
        memcpy(h2, x, (size_t)n * C * sizeof *h2);
        bo->layernorm_f32(h2, h2, l->ln2_w, l->ln2_b, n, C, v->eps);
        bo->matmul_nt(l->up_w, F, C, h2, n, ff, l->up_b);
        free(h2);
        bo->gelu(ff, ff, (size_t)n * F);
        bo->matmul_nt(l->down_w, C, F, ff, n, qkv, l->down_b);
        if (il == 0) dump_stage("ffn_out-0", qkv, n, C);
        bo->add(x, x, qkv, (size_t)n * C);
        if (il == 0 || il == 1 || il == v->L - 1) {
            char nm[32];
            snprintf(nm, sizeof nm, "layer_out-%d", il);
            dump_stage(nm, x, n, C);
        }
    }

    // post layernorm
    bo->layernorm_f32(x, x, v->post_w, v->post_b, n, C, v->eps);

    int rc = vision_project(v, x, n, out, n_tokens);
    free(rows); free(cols); free(x); free(qkv); free(att); free(ff);
    return rc;
}

int vision_encode_file(const VisionEngine *v, const char *path,
                       float **out, int *n_tokens) {
    unsigned char *rgb = NULL;
    int w = 0, h = 0;
    if (vision_image_load(path, &rgb, &w, &h)) return -1;
    float *pix = NULL;
    int tw = 0, th = 0;
    int rc = vision_preprocess(v, rgb, w, h, &pix, &tw, &th);
    free(rgb);
    if (rc) return -1;
    rc = vision_encode(v, pix, tw, th, out, n_tokens);
    free(pix);
    return rc;
}
