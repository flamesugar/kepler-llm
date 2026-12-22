// gpu_model.c — upload weights and scratch buffers for the resident forward.
#include "gpu_model.h"
#include "gpu_ops.h"
#include "kv_fmt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

// Weight upload and state allocation are separate: qw_gpu_new*() returns a
// weights-only handle, qw_gpu_state_new() gives each session its own state.
static int  alloc_state(QwGpuState *s, const QwGpu *w, const QwModel *m, int max_t);
static void free_state(QwGpuState *s);
static void free_weights(QwGpu *g);
static void clear_state(QwGpuState *s);

static int up(GpuTensor *g, const QTensor *t, const char *name) {
    if (gpu_upload(g, t)) {
        fprintf(stderr, "upload %s: %s\n", name, gpu_last_error());
        return -1;
    }
    return 0;
}

static int upf(unsigned long long *dst, const float *src, size_t n, const char *name) {
    if (gpu_ops_alloc(n * 4, dst)) { fprintf(stderr, "alloc %s: %s\n", name, gpu_last_error()); return -1; }
    if (getenv("KLLM_DBG_UP")) fprintf(stderr, "[up] %-12s n=%zu dst=%llx src=%p\n", name, n, *dst, (void*)src);
    if (gpu_mem_h2d(*dst, src, n * 4)) { fprintf(stderr, "h2d %s: %s\n", name, gpu_last_error()); return -1; }
    return 0;
}

// Fused ssm_beta_alpha stores rows as [beta0, alpha0, beta1, alpha1, ...],
// i.e. row 2r is beta and 2r+1 is alpha (CPU forward reads ba[2*hh]=beta).
// The GDN kernel wants two separate contiguous [R][K] matrices, so split the
// interleaved rows here (works for both the quantized v64 layout and the
// f32 fallback built in model.c).
static int upf_ba_split(unsigned long long *da, unsigned long long *db,
                        const QTensor *t, int n_group, const char *name) {
    int VH = t->M / 2, K = t->K;
    if (VH * 2 != t->M || VH <= 0 || K <= 0) return -1;
    int rep = (n_group > 0 && VH % n_group == 0) ? VH / n_group : 1;
    float *alpha = malloc((size_t)VH * K * 4);
    float *beta  = malloc((size_t)VH * K * 4);
    float *row   = malloc((size_t)K * 4);
    if (!alpha || !beta || !row) { free(alpha); free(beta); free(row); return -1; }
    for (int j = 0; j < VH / rep; j++) {
        int base = j * 2 * rep;
        for (int r = 0; r < rep; r++) {
            int v = j * rep + r;
            qf_row_f32(t, base + r, row);
            memcpy(beta + (size_t)v * K, row, (size_t)K * 4);
            qf_row_f32(t, base + rep + r, row);
            memcpy(alpha + (size_t)v * K, row, (size_t)K * 4);
        }
    }
    int rc = upf(da, alpha, (size_t)VH * K, name) ||
             upf(db, beta, (size_t)VH * K, name);
    free(alpha); free(beta); free(row);
    return rc;
}


// The launch config per weight shape is a table (include/launch_plan.h); see
// that file for why it is not measured at load time on this card.
static void install_launch_plan(void) {
    gpu_clear_shapes();
    int n = gpu_apply_launch_plan();
    if (getenv("KLLM_DBG_CFG")) fprintf(stderr, "[cfg] launch plan: %d shape(s)\n", n);
}

QwGpu *qw_gpu_new(QwModel *m, int max_t) { return qw_gpu_new_layers(m, max_t, 0); }

static QwGpu *qw_gpu_new_impl(QwModel *m, int max_t, int il0, int il1,
                              int dev_slot, int has_head, int core_mode,
                              const unsigned char *ffn_gpu, int stream_from);

// ---- exact VRAM accounting ------------------------------------------------
//
// The config planner works from GGUF file bytes, but the GPU does not hold the
// file layout: quantised tensors are repacked (Q6_K expands to one byte per
// weight, Q4_K/Q5_K get a packed scale+min word per block, every row is
// padded to QF_PAD). On a 2 GB card that difference is several whole layers,
// so the split has to be planned from the same numbers gpu_upload() actually
// asks cuMemAlloc for. These two helpers mirror gpu_upload()/qw_gpu_new_layers()
// and must be kept in sync with them.

// Batched prefill runs one attention block per query row, so the score stage
// needs a row per row. Cap the whole scratch at 8 MB and remember how many rows
// fit; longer prompts are decoded in groups of this size.
static int attn_ng(int nhead, int max_t) {
    size_t spb = (size_t)nhead * (size_t)(max_t > 0 ? max_t : 1) * 4;
    int ng = (int)((8u << 20) / (spb ? spb : 1));
    if (ng < 1) ng = 1;
    if (ng > 64) ng = 64;
    return ng;
}

static void gpu_kv_types(const QwHparams *h, int *kk, int *vv) {
    const char *ev;
    int k = (ev = getenv("KLLM_KV_K")) ? atoi(ev) : KV_Q8;
    int v = (ev = getenv("KLLM_KV_V")) ? atoi(ev) : KV_Q8;
    kv_normalize(&k, &v, (size_t)h->head_dim);
    *kk = k; *vv = v;
}

static size_t qt_gpu_bytes(const QTensor *t) {
    if (!t || t->M <= 0 || t->K <= 0) return 0;
    if (t->fmt == QF_F32) return (size_t)t->Mp * t->K * 4;
    size_t nb = (size_t)t->nb;
    size_t sc = (size_t)t->Mp * nb * (t->mn ? 4 : 2);
    size_t qb = (t->fmt == QF_Q4 || t->fmt == QF_Q4K)
              ? (size_t)t->Mp * nb * 16 : (size_t)t->Mp * t->K;
    return sc + qb;
}

// Bytes after KLLM_HEAD_Q4: QF_Q4 has one fp16 scale and 16 packed bytes per 32.
static size_t qt_q4_bytes(const QTensor *t) {
    if (!t || t->M <= 0 || t->K <= 0) return 0;
    size_t Mp = (size_t)((t->M + QF_PAD - 1) / QF_PAD * QF_PAD);
    size_t nb = (size_t)(t->K / 32);
    return Mp * nb * (2 + 16);
}

// Experimental per-tensor byte diet. KLLM_DIET_Q4 is a comma-separated list
// of tensor classes to requantise into Q4_0 on the GPU only (the CPU copy and
// CPU fallback keep their original format): ffn_gate, ffn_up, ffn_down,
// attn_qkv, attn_gate, ssm_out. Used to measure the speed/quality trade-off of
// individual matrices; the default is empty.
static int diet_q4(const char *name) {
    const char *e = getenv("KLLM_DIET_Q4");
    if (!e || !*e) return 0;
    size_t n = strlen(name);
    for (const char *p = e; *p; ) {
        const char *q = strchr(p, ',');
        size_t len = q ? (size_t)(q - p) : strlen(p);
        if (len == n && !strncmp(p, name, n)) return 1;
        if (!q) break;
        p = q + 1;
    }
    return 0;
}

static size_t qt_plan_bytes(const QTensor *t, const char *name) {
    if (t && t->fmt != QF_F32 && diet_q4(name)) return qt_q4_bytes(t);
    return qt_gpu_bytes(t);
}

static int up_maybe_q4(GpuTensor *dst, QTensor *src, const char *name) {
    if (!diet_q4(name) || src->fmt == QF_F32) return up(dst, src, name);
    QTensor q4;
    if (qf_requant_q4(&q4, src)) return 1;
    int rc = up(dst, &q4, name);
    if (!rc) fprintf(stderr, "[diet] %s %s -> Q4_0\n", name, qf_name(src->fmt));
    qf_free(&q4);
    return rc;
}

size_t qw_gpu_layer_ffn_bytes(const QwModel *m, int il, int max_t) {
    if (!m || il < 0 || il >= m->hp.n_layer) return 0;
    const QwLayer *L = &m->layers[il];
    return qt_plan_bytes(&L->w_ffn_gate, "ffn_gate") +
           qt_plan_bytes(&L->w_ffn_up, "ffn_up") +
           qt_plan_bytes(&L->w_ffn_down, "ffn_down");
}

size_t qw_gpu_layer_core_bytes(const QwModel *m, int il, int max_t) {
    return qw_gpu_layer_bytes(m, il, max_t) - qw_gpu_layer_ffn_bytes(m, il, max_t);
}

static size_t stream_up256(size_t v) { return (v + 255u) & ~(size_t)255u; }

size_t qw_gpu_stream_layer_bytes(const QwModel *m, int il) {
    if (!m || il < 0 || il >= m->hp.n_layer) return 0;
    const QwLayer *L = &m->layers[il];
    const QTensor *srcs[QW_STREAM_MAX_ITEMS];
    int nm = 0;
    srcs[nm++] = &L->w_ffn_gate;
    srcs[nm++] = &L->w_ffn_up;
    srcs[nm++] = &L->w_ffn_down;
    if (L->is_recr) {
        srcs[nm++] = &L->wqkv;
        srcs[nm++] = &L->wgate;
        srcs[nm++] = &L->w_ssm_out;
    } else {
        srcs[nm++] = &L->wq;
        srcs[nm++] = &L->wk;
        srcs[nm++] = &L->wv;
        srcs[nm++] = &L->wo;
    }
    // Same alignment and packing order as qw_gpu_stream_pack_layer(): a
    // streamed layer is copied into one contiguous VRAM slot read by kernels.
    size_t off = 0;
    for (int i = 0; i < nm; i++) {
        size_t sb = gpu_tensor_sbytes(srcs[i]);
        size_t qb = gpu_tensor_qbytes(srcs[i]);
        if (!qb) return 0;
        if (sb) {
            off = stream_up256(off);
            off += stream_up256(sb);
        }
        off = stream_up256(off);
        off += qb;
    }
    return off;
}

size_t qw_gpu_layer_bytes(const QwModel *m, int il, int max_t) {
    if (!m || il < 0 || il >= m->hp.n_layer) return 0;
    const QwHparams *h = &m->hp;
    const QwLayer *L = &m->layers[il];
    const int E = h->n_embd;
    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int CD = KD * h->ssm_n_group * 2 + h->ssm_d_inner;
    size_t b = 0;
    b += qw_gpu_layer_ffn_bytes(m, il, max_t);
    b += (size_t)E * 4 * 2;                    // attn_norm + post_norm
    if (L->is_recr) {
        b += qt_plan_bytes(&L->wqkv, "attn_qkv") +
             qt_plan_bytes(&L->wgate, "attn_gate") +
             qt_plan_bytes(&L->w_ssm_out, "ssm_out");
        b += (size_t)VH * KD * KD * 4;         // delta-net state
        b += (size_t)(h->ssm_conv_kernel - 1) * CD * 4;
        b += (size_t)KD * 4;                   // ssm_norm
        b += (size_t)h->ssm_conv_kernel * CD * 4;
        b += (size_t)VH * 4 * 2;               // ssm_dt, ssm_a
        b += (size_t)L->w_ba.M * L->w_ba.K * 4; // alpha + beta, split
    } else {
        b += qt_gpu_bytes(&L->wq) + qt_gpu_bytes(&L->wk) +
             qt_gpu_bytes(&L->wv) + qt_gpu_bytes(&L->wo);
        b += (size_t)h->head_dim * 4 * 2;      // q_norm, k_norm
        int kk, vv; gpu_kv_types(h, &kk, &vv);
        size_t rows = (size_t)max_t * h->n_head_kv;
        size_t kb = rows * kv_row_bytes(kk, (size_t)h->head_dim);
        size_t vb = rows * kv_row_bytes(vv, (size_t)h->head_dim);
        size_t ksb = rows * kv_scale_bytes(kk, (size_t)h->head_dim);
        size_t vsbytes = rows * kv_scale_bytes(vv, (size_t)h->head_dim);
        int nch = (max_t + 127) / 128;
        size_t pbytes = (size_t)nch * h->n_head * h->head_dim * 4;
        size_t mbytes = (size_t)nch * h->n_head * 2 * 4;
        b += kb + vb;
        if (kk) b += ksb + pbytes + mbytes;
        if (vv) b += vsbytes;
    }
    return b;
}

size_t qw_gpu_shared_bytes(const QwModel *m, int max_t) {
    if (!m) return 0;
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;
    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int CD = KD * h->ssm_n_group * 2 + h->ssm_d_inner;
    const int VEC = E > h->ssm_d_inner ? E : h->ssm_d_inner;
    size_t b = 0;
    const char *hq4 = getenv("KLLM_HEAD_Q4");
    // Only the matrix that acts as the LM head is uploaded. For a tied model
    // that is token_embd; for an untied one it is output.weight, and the
    // embedding row still comes from the host, so token_embd is never needed
    // on the GPU.
    if (m->has_output) b += qt_gpu_bytes(&m->output);
    else b += (hq4 && atoi(hq4)) ? qt_q4_bytes(&m->tok_embd)
                                 : qt_gpu_bytes(&m->tok_embd);
    b += (size_t)E * 4;                        // output_norm
    b += (size_t)max_t * h->n_rot * 4;         // rope
    b += 16;                                   // pos + mpos triple
    b += (size_t)attn_ng(h->n_head, max_t) * h->n_head * max_t * 4; // scores
    b += (size_t)(E + E + E + CD + CD + h->ssm_d_inner + VEC + F + F + VH + VH +
                  2 * h->n_head_kv * h->head_dim + h->n_vocab) * 4; // per-token scratch
    b += 8;                                    // argmax pair
    // gpu_alloc_xy(max_k, max_m): largest K and Mlog among resident tensors.
    size_t mk = (size_t)(F > E ? F : E), mm = (size_t)h->n_vocab;
    b += (mk + mm) * 4;
    return b;
}

int qw_gpu_select(const QwGpu *g) {
    if (!g) return -1;
    return gpu_slot_select(g->dev_slot);
}

size_t qw_gpu_stage_shared_bytes(const QwModel *m, int max_t, int has_head) {
    size_t b = qw_gpu_shared_bytes(m, max_t);
    if (!m || has_head) return b;
    const int E = m->hp.n_embd;
    size_t head;
    if (m->has_output) head = qt_gpu_bytes(&m->output);
    else {
        const char *hq4 = getenv("KLLM_HEAD_Q4");
        head = (hq4 && atoi(hq4)) ? qt_q4_bytes(&m->tok_embd)
                                  : qt_gpu_bytes(&m->tok_embd);
    }
    head += (size_t)E * 4;   // output_norm
    return b > head ? b - head : 0;
}

QwGpu *qw_gpu_new_layers(QwModel *m, int max_t, int il0) {
    int n = m ? m->hp.n_layer : 0;
    return qw_gpu_new_impl(m, max_t, il0, n, 0, 1, 0, NULL, n);
}

QwGpu *qw_gpu_new_core(QwModel *m, int max_t, const unsigned char *ffn_gpu) {
    int n = m ? m->hp.n_layer : 0;
    return qw_gpu_new_impl(m, max_t, 0, n, 0, 1, 1, ffn_gpu, n);
}

QwGpu *qw_gpu_new_stream(QwModel *m, int max_t, int resident_layers) {
    if (!m) return NULL;
    if (resident_layers < 0) resident_layers = 0;
    if (resident_layers > m->hp.n_layer) resident_layers = m->hp.n_layer;
    return qw_gpu_new_impl(m, max_t, 0, m->hp.n_layer, 0, 1, 0, NULL,
                           resident_layers);
}

QwGpu *qw_gpu_new_range(QwModel *m, int max_t, int il0, int il1,
                        int dev_slot, int has_head) {
    if (!m) return NULL;
    if (il1 <= 0 || il1 > m->hp.n_layer) il1 = m->hp.n_layer;
    return qw_gpu_new_impl(m, max_t, il0, il1, dev_slot, has_head, 0, NULL, il1);
}

static QwGpu *qw_gpu_new_impl(QwModel *m, int max_t, int il0, int il1,
                              int dev_slot, int has_head, int core_mode,
                              const unsigned char *ffn_gpu, int stream_from) {
    if (dev_slot < 0 || dev_slot >= GPU_MAX_SLOTS) return NULL;
    if (dev_slot == 0) { if (gpu_init()) return NULL; }
    else if (gpu_slot_select(dev_slot)) return NULL;
    if (gpu_slot_select(dev_slot)) return NULL;
    QwGpu *g = calloc(1, sizeof *g);
    if (!g) return NULL;
    // qw_gpu_free() releases the partially uploaded weights on every failure
    // below, so retries of an oversized plan do not leak VRAM.
    const QwHparams *h = &m->hp;
    const int E = h->n_embd;
    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int CD = KD * h->ssm_n_group * 2 + h->ssm_d_inner;
    g->n_layer = h->n_layer;
    if (il0 < 0) il0 = 0;
    if (il0 > h->n_layer) il0 = h->n_layer;
    if (il1 < il0) il1 = il0;
    if (il1 > h->n_layer) il1 = h->n_layer;
    g->il0 = il0;
    g->il1 = il1;
    g->dev_slot = dev_slot;
    g->has_head = has_head ? 1 : 0;
    if (stream_from < il0) stream_from = il0;
    if (stream_from > il1) stream_from = il1;
    g->stream_from = stream_from;
    g->streamed = stream_from < il1;
    // Decide once from the source formats (host tensors are dropped later).
    {
        int cnt = 0, q8 = 0;
        for (int il = il0; il < il1; il++) {
            const QTensor *t = &m->layers[il].w_ffn_gate;
            if (t->M <= 0) continue;
            cnt++;
            if (t->fmt == QF_Q8) q8++;
        }
        g->ffn_batch_ok = !(cnt && q8 * 2 >= cnt);
    }
    g->stream_prefetch_il = -1;
    g->stream_prefetch_slot = -1;
    g->core_mode = core_mode;
    g->ffn_all = 1;
    g->max_t = max_t;
    g->max_m = g->max_k = 0;
    // KV formats come from the config through the environment (0=f16, 1=q8, 2=q4).
    int kk, vv; gpu_kv_types(h, &kk, &vv);
    if (vv == 2)
        fprintf(stderr, "[kv] warning: kv_v=q4_0 is real 4-bit (SNR ~19.7 dB on "
                        "this model's V); quality degrades, especially on small "
                        "models. Use kv_v=q8_0 unless memory forces q4.\n");
    g->kv_ktype = kk; g->kv_vtype = vv;

    if (gpu_ops_init()) { fprintf(stderr, "gpu_ops_init: %s\n", gpu_last_error()); goto fail; }
    if (getenv("KLLM_DBG_MEM")) {
        unsigned long long fr = 0, tot = 0; gpu_mem_info(&fr, &tot);
        fprintf(stderr, "[mem] after ops init: free %llu MB\n", fr >> 20);
    }

    // Opt-in byte diet for the tied LM head. The embedding row itself is read
    // from the host (`qw_embed_row`), so this GPU tensor is only ever streamed
    // as the head: a Q4_0 copy halves its bytes and frees ~143 MB of VRAM at
    // the cost of a small logit error (measured in docs/state.md).
    //
    // An untied model uses output.weight as the head and still reads embedding
    // rows from the host, so its token_embd is never uploaded at all.
    const char *hq4 = getenv("KLLM_HEAD_Q4");
    if (g->has_head && !m->has_output) {
        if (hq4 && atoi(hq4)) {
            QTensor q4;
            if (qf_requant_q4(&q4, &m->tok_embd)) {
                fprintf(stderr, "requant LM head: out of memory\n");
                goto fail;
            }
            int rc = up(&g->tok_embd, &q4, "LM head->Q4");
            qf_free(&q4);
            if (rc) goto fail;
            fprintf(stderr, "[diet] tied LM head requantised %s -> Q4_0\n",
                    qf_name(m->tok_embd.fmt));
        } else if (up(&g->tok_embd, &m->tok_embd, "token_embd")) goto fail;
        if (g->tok_embd.Mlog > g->max_m) g->max_m = g->tok_embd.Mlog;
        if (g->tok_embd.K > g->max_k) g->max_k = g->tok_embd.K;
        if (getenv("KLLM_DBG_MEM")) {
            unsigned long long fr = 0, tot = 0; gpu_mem_info(&fr, &tot);
            fprintf(stderr, "[mem] after tok_embd: free %llu MB\n", fr >> 20);
        }
    }
    if (g->has_head && m->has_output) {
        if (up(&g->out_head, &m->output, "output")) goto fail;
        g->has_output = 1;
        if (g->out_head.Mlog > g->max_m) g->max_m = g->out_head.Mlog;
        if (g->out_head.K > g->max_k) g->max_k = g->out_head.K;
    }
    if (g->has_head &&
        upf(&g->d_output_norm, m->output_norm, E, "output_norm")) goto fail;

    // RoPE cos/sin table, one row per position
    {
        size_t n = (size_t)max_t * h->n_rot;
        float *tab = malloc(n * 4);
        int half = h->n_rot / 2;
        for (int t = 0; t < max_t; t++)
            for (int i = 0; i < half; i++) {
                float th = powf(h->freq_base, -2.0f * i / h->n_rot);
                tab[(size_t)t * h->n_rot + i] = cosf(t * th);
                tab[(size_t)t * h->n_rot + half + i] = sinf(t * th);
            }
        int bad = gpu_ops_alloc(n * 4, &g->d_rope);
        if (!bad) bad = gpu_mem_h2d(g->d_rope, tab, n * 4);
        free(tab);
        if (bad) { fprintf(stderr, "rope table: %s\n", gpu_last_error()); goto fail; }
    }
    for (int il = core_mode ? 0 : il0; il < il1; il++) {
        QwLayer *L = &m->layers[il];
        QwGpuLayer *G = &g->layers[il];
        int streamed = il >= g->stream_from;
        GpuTensor *mats[QW_STREAM_MAX_ITEMS];
        QTensor *srcs[QW_STREAM_MAX_ITEMS];
        const char *names[QW_STREAM_MAX_ITEMS];
        int nm = 0;
        int want_ffn = core_mode ? (ffn_gpu && ffn_gpu[il]) : 1;
        if (want_ffn) {
            mats[nm] = &G->w_ffn_gate; srcs[nm] = &L->w_ffn_gate; names[nm++] = "ffn_gate";
            mats[nm] = &G->w_ffn_up;   srcs[nm] = &L->w_ffn_up;   names[nm++] = "ffn_up";
            mats[nm] = &G->w_ffn_down; srcs[nm] = &L->w_ffn_down; names[nm++] = "ffn_down";
            G->ffn_ready = 1;
        } else {
            g->ffn_all = 0;
        }
        if (upf(&G->d_attn_norm, L->attn_norm, E, "attn_norm") ||
            upf(&G->d_post_norm, L->post_attention_norm, E, "post_norm")) goto fail;

        if (L->is_recr) {
            mats[nm] = &G->wqkv;     srcs[nm] = &L->wqkv;     names[nm++] = "attn_qkv";
            mats[nm] = &G->wgate;    srcs[nm] = &L->wgate;    names[nm++] = "attn_gate";
            mats[nm] = &G->w_ssm_out; srcs[nm] = &L->w_ssm_out; names[nm++] = "ssm_out";
            if (upf(&G->d_ssm_norm, L->ssm_norm, KD, "ssm_norm") ||
                upf(&G->d_conv1d, L->conv1d, (size_t)h->ssm_conv_kernel * CD, "conv1d") ||
                upf(&G->d_dt, L->ssm_dt, VH, "ssm_dt") ||
                upf(&G->d_ssm_a, L->ssm_a, VH, "ssm_a") ||
                upf_ba_split(&G->d_w_alpha, &G->d_w_beta, &L->w_ba,
                             h->ssm_n_group, "w_ba")) goto fail;
        } else {
            // For dense (F32) exports wq.f32_il holds the interleaved GGUF
            // order, which is what the attention kernels expect.
            mats[nm] = &G->wq; srcs[nm] = &L->wq; names[nm++] = "attn_q";
            mats[nm] = &G->wk; srcs[nm] = &L->wk; names[nm++] = "attn_k";
            mats[nm] = &G->wv; srcs[nm] = &L->wv; names[nm++] = "attn_v";
            mats[nm] = &G->wo; srcs[nm] = &L->wo; names[nm++] = "attn_output";
            if (upf(&G->d_q_norm, L->q_norm, h->head_dim, "q_norm") ||
                upf(&G->d_k_norm, L->k_norm, h->head_dim, "k_norm")) goto fail;
        }
        if (streamed) {
            if (qw_gpu_stream_pack_layer(g, il, mats, srcs, names, nm)) goto fail;
            // The shared g_x/g_y scratch buffers must also cover the streamed
            // layer shapes, not just the resident ones.
            for (int i = 0; i < nm; i++) {
                if (mats[i]->Mlog > g->max_m) g->max_m = mats[i]->Mlog;
                if (mats[i]->K > g->max_k) g->max_k = mats[i]->K;
            }
            G->streamed = 1;
        } else {
            for (int i = 0; i < nm; i++) {
                if (up_maybe_q4(mats[i], srcs[i], names[i])) goto fail;
                if (mats[i]->Mlog > g->max_m) g->max_m = mats[i]->Mlog;
                if (mats[i]->K > g->max_k) g->max_k = mats[i]->K;
            }
        }
        G->ready = 1;
    }

    if (g->streamed && qw_gpu_stream_init(g)) goto fail;

    if (gpu_alloc_xy(g->max_k, g->max_m)) {
        fprintf(stderr, "gpu_alloc_xy(%d,%d): %s\n", g->max_k, g->max_m, gpu_last_error());
        goto fail;
    }

    // Per-shape launch configs from include/launch_plan.h. Skipped with
    // KLLM_CFG_SHAPE=off (per-format defaults only).
    g->full_ready = 1;
    {
        const char *off = getenv("KLLM_CFG_SHAPE");
        if (!off || strcmp(off, "off")) install_launch_plan();
    }
    return g;
fail:
    qw_gpu_free(g);
    return NULL;
}

// Called by the runtime after the handle and one state allocation have both
// succeeded. Dropping host weights earlier would leave the model unusable if
// the state probe failed and the runtime fell back to another plan. Resident
// layers need no host copy once uploaded; streamed layers keep theirs because
// that is where the copy engine reads them. Core mode keeps the host copy for
// its CPU FFN. KLLM_KEEP_HOST=1 keeps all copies for A/B tests.
void qw_gpu_release_host(QwModel *m, const QwGpu *g) {
    if (!m || !g || g->core_mode || getenv("KLLM_KEEP_HOST")) return;
    int end = g->streamed && g->stream_from < g->il1 ? g->stream_from : g->il1;
    for (int il = g->il0; il < end && il < m->hp.n_layer; il++)
        qw_layer_drop_host(m, il);
}

// ---- state vs weights -----------------------------------------------------
// The weight tensors and the small fp32 weights are uploaded once and shared
// by every session. KV caches, recurrent state, scores, the position scalar
// and the per-token scratch live in QwGpuState: they are what a second chat
// must not share. alloc_state() mirrors qw_gpu_layer_bytes()/
// qw_gpu_shared_bytes().

// Bytes of one token row in a paged KV pool: f32 rows hold [nkv][hd] floats;
// packed q8 rows hold nkv f32 scales followed by nkv*hd int8, padded to 4.
static size_t paged_kv_row_bytes(const QwHparams *h, int kind) {
    size_t nkv = (size_t)h->n_head_kv, hd = (size_t)h->head_dim;
    if (kind == 0) return nkv * hd * 4;
    size_t raw = nkv * 4 + nkv * hd;
    return (raw + 3) & ~(size_t)3;
}

// Opt-in paged KV state (KLLM_PAGED=1). Phase 1 keeps the paged path to a
// full, resident, single-GPU model with q8/q8 dense-format configuration:
// KLLM_PAGED_F32=1 selects f32 paged rows for testing/validation; any other
// KV format or a split/streamed/partial plan falls back to the dense cache.
static int paged_state_kind(const QwModel *m, const QwGpu *w, int *kind,
                            const char **why) {
    if (why) *why = NULL;
    const char *e = getenv("KLLM_PAGED");
    if (!e || !*e || !atoi(e)) return 0;
    if (!w) {
        if (why) *why = "no weights handle";
        return 0;
    }
    if (w->il0 != 0 || w->il1 != m->hp.n_layer || w->streamed || !w->full_ready) {
        if (why) *why = "requires a full resident single-device model "
                        "(split/partial/streamed plans stay dense)";
        return 0;
    }
    if (w->kv_ktype != KV_Q8 || w->kv_vtype != KV_Q8) {
        if (why) *why = "phase 1 supports q8/q8 KV only (f16/q4/q6 stay dense)";
        return 0;
    }
    if (m->hp.head_dim <= 0 || m->hp.head_dim > 256) {
        if (why) *why = "head_dim must be in 1..256";
        return 0;
    }
    const char *ef = getenv("KLLM_PAGED_F32");
    *kind = (ef && atoi(ef)) ? 0 : 1;
    return 1;
}

static int state_paged_wanted(const QwModel *m, const QwGpu *w, int *kind) {
    const char *why = NULL;
    if (paged_state_kind(m, w, kind, &why)) return 1;
    static int warned;
    if (why && !warned) {
        warned = 1;
        fprintf(stderr, "[paged] KLLM_PAGED ignored: %s\n", why);
    }
    return 0;
}

static void clear_state(QwGpuState *s) {
    for (int il = 0; il < s->n_layer; il++) {
        s->d_conv_state[il] = 0;
        s->gdn_state[il] = NULL;
        s->d_kcache[il] = s->d_vcache[il] = 0;
        s->d_kscale[il] = s->d_vscale[il] = 0;
        s->d_apart[il] = s->d_aml[il] = 0;
        s->kpool[il] = s->vpool[il] = NULL;
        s->kseq[il] = s->vseq[il] = NULL;
        s->d_ktbl[il] = s->d_vtbl[il] = 0;
    }
    s->paged_share = NULL;
    s->paged = 0;
    s->paged_kind = s->paged_bpb = s->paged_max_blocks = 0;
    s->paged_len = 0;
    s->d_scores = s->d_pos = 0;
    s->d_mpos = 0;
    s->d_x = s->d_xn = s->d_attn = 0;
    s->d_qkv_raw = s->d_qkv = s->d_z = s->d_out = 0;
    s->d_k = s->d_v = 0;
    s->d_fg = s->d_fu = s->d_decay = s->d_bt = s->d_logits = 0;
    s->d_arg_val = s->d_arg_idx = 0;
}

// Decode-only split-KV chunk size (keys per CTA). Prefill keeps kv_chunk=128
// so its batch threshold and arithmetic stay untouched; finer decode chunks
// expose more CTA parallelism at moderate context lengths (ctx 512..2048).
static int kv_dchunk_env(void) {
    const char *e = getenv("KLLM_KV_DCHUNK");
    int c = (e && *e) ? atoi(e) : 32;
    if (c < 16) c = 16;
    if (c > 512) c = 512;
    c = (c / 16) * 16;
    return c > 0 ? c : 32;
}

static int alloc_state(QwGpuState *s, const QwGpu *w, const QwModel *m, int max_t) {
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;
    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int CD = KD * h->ssm_n_group * 2 + h->ssm_d_inner;
    const int VEC = E > h->ssm_d_inner ? E : h->ssm_d_inner;
    const size_t sbytes = (size_t)VH * KD * KD * 4;
    const size_t cbytes = (size_t)(h->ssm_conv_kernel - 1) * CD * 4;
    size_t zbytes = sbytes > cbytes ? sbytes : cbytes;
    if (!zbytes) zbytes = 1;
    float *zero = calloc(1, zbytes);
    if (!zero) return 1;

    const int kk = w->kv_ktype, vv = w->kv_vtype;
    const size_t rows = (size_t)max_t * h->n_head_kv;
    const size_t kb = rows * kv_row_bytes(kk, (size_t)h->head_dim);
    const size_t vb = rows * kv_row_bytes(vv, (size_t)h->head_dim);
    const size_t ksb = rows * kv_scale_bytes(kk, (size_t)h->head_dim);
    const size_t vsb = rows * kv_scale_bytes(vv, (size_t)h->head_dim);
    const int nch = s->kv_nchunk > s->kv_ndchunk ? s->kv_nchunk : s->kv_ndchunk;
    const size_t pbytes = (size_t)nch * h->n_head * h->head_dim * 4;
    const size_t mbytes = (size_t)nch * h->n_head * 2 * 4;

    int bad = 0;
    for (int il = 0; il < h->n_layer && il < w->n_layer && !bad; il++) {
        if (!w->layers[il].ready) continue;
        if (m->layers[il].is_recr) {
            bad = gpu_ops_alloc(sbytes, (unsigned long long *)&s->gdn_state[il]);
            if (!bad)
                bad = gpu_mem_h2d((unsigned long long)(uintptr_t)s->gdn_state[il], zero, sbytes);
            if (!bad) {
                bad = gpu_ops_alloc(cbytes, &s->d_conv_state[il]);
                if (!bad) bad = gpu_mem_h2d(s->d_conv_state[il], zero, cbytes);
            }
        } else if (s->paged) {
            const size_t rb = paged_kv_row_bytes(h, s->paged_kind);
            const int bpb = s->paged_bpb, maxb = s->paged_max_blocks;
            if (s->paged_share) {
                s->kpool[il] = s->paged_share->kpool[il];
                s->vpool[il] = s->paged_share->vpool[il];
            } else {
                s->kpool[il] = kv_pool_new_gpu(bpb, maxb, rb);
                s->vpool[il] = kv_pool_new_gpu(bpb, maxb, rb);
            }
            if (!s->kpool[il] || !s->vpool[il]) {
                fprintf(stderr, "paged KV pool: %s\n", gpu_last_error());
                bad = 1;
            }
            if (!bad) {
                s->kseq[il] = kv_seq_new(s->kpool[il]);
                s->vseq[il] = kv_seq_new(s->vpool[il]);
                if (!s->kseq[il] || !s->vseq[il]) {
                    fprintf(stderr, "paged KV sequence allocation failed\n");
                    bad = 1;
                }
            }
            if (!bad &&
                (gpu_ops_alloc((size_t)maxb * 4, &s->d_ktbl[il]) ||
                 gpu_ops_alloc((size_t)maxb * 4, &s->d_vtbl[il]) ||
                 kv_seq_upload_table(s->kseq[il], s->d_ktbl[il], maxb) ||
                 kv_seq_upload_table(s->vseq[il], s->d_vtbl[il], maxb))) {
                fprintf(stderr, "paged KV table: %s\n", gpu_last_error());
                bad = 1;
            }
        } else {
            if (gpu_ops_alloc(kb, &s->d_kcache[il]) ||
                gpu_ops_alloc(vb, &s->d_vcache[il]) ||
                (kk != 0 && gpu_ops_alloc(ksb, &s->d_kscale[il])) ||
                (vv != 0 && gpu_ops_alloc(vsb, &s->d_vscale[il])) ||
                (kk != 0 && gpu_ops_alloc(pbytes, &s->d_apart[il])) ||
                (kk != 0 && gpu_ops_alloc(mbytes, &s->d_aml[il]))) bad = 1;
        }
    }
    free(zero);
    if (bad) { fprintf(stderr, "state alloc: %s\n", gpu_last_error()); return 1; }

    if (gpu_ops_alloc((size_t)s->attn_ng * (size_t)h->n_head * (size_t)max_t * 4,
                      &s->d_scores) ||
        gpu_ops_alloc(4, &s->d_pos) ||
        gpu_ops_alloc(12, &s->d_mpos)) {
        fprintf(stderr, "score/pos scratch: %s\n", gpu_last_error());
        return 1;
    }

    struct { unsigned long long *p; size_t n; const char *name; } bufs[] = {
        { &s->d_x, E, "x" }, { &s->d_xn, E, "xn" }, { &s->d_attn, E, "attn" },
        { &s->d_qkv_raw, CD, "qkv_raw" }, { &s->d_qkv, CD, "qkv" },
        { &s->d_z, h->ssm_d_inner, "z" },
        { &s->d_out, VEC, "out" },
        { &s->d_k, (size_t)h->n_head_kv * h->head_dim, "k" },
        { &s->d_v, (size_t)h->n_head_kv * h->head_dim, "v" },
        { &s->d_fg, F, "fg" }, { &s->d_fu, F, "fu" },
        { &s->d_decay, VH, "decay" }, { &s->d_bt, VH, "bt" },
        { &s->d_logits, (size_t)h->n_vocab, "logits" },
    };
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++)
        if (gpu_ops_alloc(bufs[i].n * 4, bufs[i].p)) {
            fprintf(stderr, "alloc %s: %s\n", bufs[i].name, gpu_last_error());
            return 1;
        }
    if (gpu_ops_alloc(4, &s->d_arg_val) || gpu_ops_alloc(4, &s->d_arg_idx)) {
        fprintf(stderr, "alloc argmax: %s\n", gpu_last_error());
        return 1;
    }
    return 0;
}

static size_t state_range_bytes(const QwModel *m, const QwGpu *w,
                                int il0, int il1, int max_t) {
    if (!m || max_t <= 0) return 0;
    if (il0 < 0) il0 = 0;
    if (il1 > m->hp.n_layer) il1 = m->hp.n_layer;
    if (il1 < il0) il1 = il0;
    const QwHparams *h = &m->hp;
    const int E = h->n_embd;
    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int CD = KD * h->ssm_n_group * 2 + h->ssm_d_inner;
    const int VEC = E > h->ssm_d_inner ? E : h->ssm_d_inner;
    int kk, vv;
    if (w) { kk = w->kv_ktype; vv = w->kv_vtype; }
    else gpu_kv_types(h, &kk, &vv);

    const size_t sbytes = (size_t)VH * KD * KD * 4;
    const size_t cbytes = (size_t)(h->ssm_conv_kernel - 1) * CD * 4;
    const size_t rows = (size_t)max_t * h->n_head_kv;
    const size_t kb = rows * kv_row_bytes(kk, (size_t)h->head_dim);
    const size_t vb = rows * kv_row_bytes(vv, (size_t)h->head_dim);
    const size_t ksb = rows * kv_scale_bytes(kk, (size_t)h->head_dim);
    const size_t vsb = rows * kv_scale_bytes(vv, (size_t)h->head_dim);
    const int kv_chunk = 128;
    const int kv_nchunk = (max_t + kv_chunk - 1) / kv_chunk;
    const int kv_dchunk = kv_dchunk_env();
    const int kv_ndchunk = (max_t + kv_dchunk - 1) / kv_dchunk;
    const int nch = kv_nchunk > kv_ndchunk ? kv_nchunk : kv_ndchunk;
    const size_t pbytes = (size_t)nch * h->n_head * h->head_dim * 4;
    const size_t mbytes = (size_t)nch * h->n_head * 2 * 4;
    int paged_kind = -1;
    if (il0 == 0 && il1 == h->n_layer) {
        if (w) {
            int kind = -1;
            if (paged_state_kind(m, w, &kind, NULL)) paged_kind = kind;
        } else if (kk == KV_Q8 && vv == KV_Q8 &&
                   h->head_dim > 0 && h->head_dim <= 256) {
            const char *e = getenv("KLLM_PAGED");
            if (e && *e && atoi(e)) {
                const char *ef = getenv("KLLM_PAGED_F32");
                paged_kind = (ef && atoi(ef)) ? 0 : 1;
            }
        }
    }
    const int paged_bpb = 64;
    const int paged_blocks = (max_t + paged_bpb - 1) / paged_bpb;
    const size_t paged_row = paged_kind >= 0 ? paged_kv_row_bytes(h, paged_kind) : 0;

    size_t total = 0;
    for (int il = il0; il < il1; il++) {
        if (m->layers[il].is_recr) {
            total += sbytes + cbytes;
        } else if (paged_kind >= 0) {
            // Every sequence allocates ceil(max_t/64) pages up front, so
            // charge whole pages (and their device tables), not just max_t rows.
            total += 2 * (size_t)paged_blocks * paged_bpb * paged_row;
            total += 2 * (size_t)paged_blocks * 4;
        } else {
            total += kb + vb;
            if (kk) total += ksb + pbytes + mbytes;
            if (vv) total += vsb;
        }
    }
    total += (size_t)attn_ng(h->n_head, max_t) * (size_t)h->n_head * (size_t)max_t * 4;
    total += 4 + 12;  // d_pos + d_mpos
    total += (size_t)(E + E + E + CD + CD + h->ssm_d_inner + VEC +
                      h->n_head_kv * h->head_dim + h->n_head_kv * h->head_dim +
                      h->n_ff + h->n_ff + VH + VH + h->n_vocab) * 4;
    total += 4 + 4;  // argmax value/index
    return total;
}

size_t qw_gpu_state_range_bytes(const QwModel *m, int il0, int il1, int max_t) {
    return state_range_bytes(m, NULL, il0, il1, max_t);
}

size_t qw_gpu_state_plan_bytes(const QwModel *m, const QwGpu *w,
                               int il0, int il1, int max_t) {
    return state_range_bytes(m, w, il0, il1, max_t);
}

size_t qw_gpu_state_bytes(const QwModel *m, int max_t) {
    return qw_gpu_state_range_bytes(m, 0, m ? m->hp.n_layer : 0, max_t);
}

static void free_state(QwGpuState *s) {
    for (int il = 0; il < s->n_layer; il++) {
        gpu_ops_free(s->d_kcache[il]); gpu_ops_free(s->d_vcache[il]);
        gpu_ops_free(s->d_kscale[il]); gpu_ops_free(s->d_vscale[il]);
        gpu_ops_free(s->d_apart[il]); gpu_ops_free(s->d_aml[il]);
        kv_seq_free(s->kseq[il]); kv_seq_free(s->vseq[il]);
        if (!s->paged_share) {
            kv_pool_free(s->kpool[il]); kv_pool_free(s->vpool[il]);
        }
        gpu_ops_free(s->d_ktbl[il]); gpu_ops_free(s->d_vtbl[il]);
        gpu_ops_free(s->d_conv_state[il]);
        gpu_ops_state_free(s->gdn_state[il]);
    }
    gpu_ops_free(s->d_scores); gpu_ops_free(s->d_pos); gpu_ops_free(s->d_mpos);
    gpu_ops_free(s->d_k); gpu_ops_free(s->d_v);
    gpu_ops_free(s->d_x); gpu_ops_free(s->d_xn); gpu_ops_free(s->d_attn);
    gpu_ops_free(s->d_qkv_raw); gpu_ops_free(s->d_qkv); gpu_ops_free(s->d_z);
    gpu_ops_free(s->d_out); gpu_ops_free(s->d_fg); gpu_ops_free(s->d_fu);
    gpu_ops_free(s->d_decay); gpu_ops_free(s->d_bt); gpu_ops_free(s->d_logits);
    gpu_ops_free(s->d_arg_val); gpu_ops_free(s->d_arg_idx);
    clear_state(s);
}

static void free_weights(QwGpu *g) {
    gpu_free_tensor(&g->tok_embd);
    if (g->has_output) gpu_free_tensor(&g->out_head);
    for (int il = 0; il < g->n_layer; il++) {
        QwGpuLayer *G = &g->layers[il];
        if (!G->streamed) {
            gpu_free_tensor(&G->wqkv); gpu_free_tensor(&G->wgate); gpu_free_tensor(&G->w_ssm_out);
            gpu_free_tensor(&G->wq); gpu_free_tensor(&G->wk);
            gpu_free_tensor(&G->wv); gpu_free_tensor(&G->wo);
            gpu_free_tensor(&G->w_ffn_gate); gpu_free_tensor(&G->w_ffn_up); gpu_free_tensor(&G->w_ffn_down);
        }
        gpu_ops_free(G->d_attn_norm); gpu_ops_free(G->d_post_norm);
        gpu_ops_free(G->d_ssm_norm); gpu_ops_free(G->d_conv1d);
        gpu_ops_free(G->d_w_alpha); gpu_ops_free(G->d_w_beta);
        gpu_ops_free(G->d_dt); gpu_ops_free(G->d_ssm_a);
        gpu_ops_free(G->d_q_norm); gpu_ops_free(G->d_k_norm);
    }
    gpu_ops_free(g->d_output_norm); gpu_ops_free(g->d_rope);
    g->has_output = 0;
}

int qw_gpu_paged_kind(const QwModel *m, const QwGpu *w, int *kind_out) {
    int kind = -1;
    if (!m || !w || !paged_state_kind(m, w, &kind, NULL)) return 0;
    if (kind_out) *kind_out = kind;
    return 1;
}

QwGpuPagedShare *qw_gpu_paged_share_new(const QwModel *m, const QwGpu *w,
                                        int max_blocks, int *kind_out) {
    if (!m || !w || max_blocks <= 0) return NULL;
    int kind = -1;
    const char *why = NULL;
    if (!paged_state_kind(m, w, &kind, &why)) {
        if (why) fprintf(stderr, "[paged] batch unavailable: %s\n", why);
        return NULL;
    }
    const QwHparams *h = &m->hp;
    const size_t rb = paged_kv_row_bytes(h, kind);
    QwGpuPagedShare *sh = calloc(1, sizeof *sh);
    if (!sh) return NULL;
    sh->n_layer = h->n_layer;
    sh->bpb = 64;
    sh->max_blocks = max_blocks;
    sh->pool_blocks = max_blocks * QW_PAGED_SHARE_SEQS;
    if (sh->pool_blocks < max_blocks) { free(sh); return NULL; }
    sh->kind = kind;
    sh->row_bytes = rb;
    for (int il = 0; il < h->n_layer; il++) {
        if (m->layers[il].is_recr) continue;
        sh->kpool[il] = kv_pool_new_gpu(sh->bpb, sh->pool_blocks, rb);
        sh->vpool[il] = kv_pool_new_gpu(sh->bpb, sh->pool_blocks, rb);
        if (!sh->kpool[il] || !sh->vpool[il]) {
            qw_gpu_paged_share_free(sh);
            return NULL;
        }
    }
    if (kind_out) *kind_out = kind;
    return sh;
}

void qw_gpu_paged_share_free(QwGpuPagedShare *sh) {
    if (!sh) return;
    for (int il = 0; il < sh->n_layer && il < QW_MAX_LAYER; il++) {
        kv_pool_free(sh->kpool[il]);
        kv_pool_free(sh->vpool[il]);
    }
    free(sh);
}

QwGpuState *qw_gpu_state_new_shared(const QwModel *m, const QwGpu *w,
                                    int max_t, QwGpuPagedShare *sh) {
    if (!m || !w || !sh) return NULL;
    if (qw_gpu_select(w)) return NULL;
    QwGpuState *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n_layer = w->n_layer;
    s->dev_slot = w->dev_slot;
    if (max_t <= 0 || max_t > w->max_t) max_t = w->max_t;
    s->max_t = max_t;
    s->kv_chunk = 128;
    s->kv_nchunk = (max_t + s->kv_chunk - 1) / s->kv_chunk;
    s->kv_dchunk = kv_dchunk_env();
    s->kv_ndchunk = (max_t + s->kv_dchunk - 1) / s->kv_dchunk;
    s->attn_ng = attn_ng(m->hp.n_head, max_t);
    s->paged = 1;
    s->paged_kind = sh->kind;
    s->paged_bpb = sh->bpb;
    s->paged_max_blocks = (max_t + s->paged_bpb - 1) / s->paged_bpb;
    if (s->paged_max_blocks > sh->max_blocks || max_t > sh->max_blocks * sh->bpb) {
        free(s);
        return NULL;
    }
    s->paged_share = sh;
    if (alloc_state(s, w, m, max_t)) { s->paged_share = NULL; qw_gpu_state_free(s); return NULL; }
    return s;
}

// Re-upload a sequence's live page ids into its device table row. Needed
// whenever kv_seq grows/truncates/forked outside the fixed phase-1 pool.
void qw_gpu_state_sync_tables(QwGpuState *s) {
    if (!s || !s->paged) return;
    for (int il = 0; il < s->n_layer; il++) {
        if (!s->kseq[il]) continue;
        if (kv_seq_upload_table(s->kseq[il], s->d_ktbl[il], s->paged_max_blocks) ||
            kv_seq_upload_table(s->vseq[il], s->d_vtbl[il], s->paged_max_blocks)) {
            fprintf(stderr, "paged KV table sync failed: %s\n", gpu_last_error());
            return;
        }
    }
}

// Grow/shrink every paged layer's live sequence to `n_tokens`. Full pages
// stay shared across forked sessions; a partial tail is copied on write by
// kv_seq_truncate/kv_seq_reserve. Device tables are re-uploaded only when
// the live page count changes.
int qw_gpu_state_reserve(QwGpuState *s, int n_tokens) {
    if (!s || !s->paged) return 0;
    if (n_tokens < 0 || n_tokens > s->max_t) return -1;
    if (n_tokens == s->paged_len) return 0;
    int any = 0;
    for (int il = 0; il < s->n_layer; il++) {
        if (!s->kseq[il] || !s->vseq[il]) continue;
        if (kv_seq_set_len(s->kseq[il], n_tokens) ||
            kv_seq_set_len(s->vseq[il], n_tokens)) return -1;
        any = 1;
    }
    s->paged_len = n_tokens;
    // Truncation may copy-on-write a shared partial tail even when the block
    // count stays the same, so re-upload whenever the live range changed.
    if (any) qw_gpu_state_sync_tables(s);
    return 0;
}

// Fork `src`'s live sequence (KV pages via refcounted kv_seq_fork plus the
// recurrent GDN/conv state) into `dst`. Both states must borrow the same
// paged-share arenas.
int qw_gpu_state_clone_prefix(QwGpuState *dst, const QwGpuState *src,
                              const QwModel *m) {
    if (!dst || !src || !m || !dst->paged || !src->paged ||
        !dst->paged_share || dst->paged_share != src->paged_share ||
        dst->n_layer != src->n_layer || dst->max_t != src->max_t)
        return -1;
    if (dst->paged_kind != src->paged_kind || dst->paged_bpb != src->paged_bpb)
        return -1;
    const QwHparams *h = &m->hp;
    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int CD = KD * h->ssm_n_group * 2 + h->ssm_d_inner;
    const size_t sbytes = (size_t)VH * KD * KD * 4;
    const size_t cbytes = (size_t)(h->ssm_conv_kernel - 1) * CD * 4;
    for (int il = 0; il < dst->n_layer; il++) {
        if (src->kseq[il] || src->vseq[il]) {
            if (!src->kseq[il] || !src->vseq[il]) return -1;
            KvSeq *ks = kv_seq_fork(src->kseq[il]);
            KvSeq *vs = kv_seq_fork(src->vseq[il]);
            if (!ks || !vs) { kv_seq_free(ks); kv_seq_free(vs); return -1; }
            kv_seq_free(dst->kseq[il]); kv_seq_free(dst->vseq[il]);
            dst->kseq[il] = ks; dst->vseq[il] = vs;
        }
        if (src->gdn_state[il] && dst->gdn_state[il] &&
            gpu_mem_copy((unsigned long long)(uintptr_t)dst->gdn_state[il],
                         (unsigned long long)(uintptr_t)src->gdn_state[il], sbytes))
            return -1;
        if (src->d_conv_state[il] && dst->d_conv_state[il] &&
            gpu_mem_copy(dst->d_conv_state[il], src->d_conv_state[il], cbytes))
            return -1;
    }
    dst->paged_len = src->paged_len;
    qw_gpu_state_sync_tables(dst);
    return 0;
}

QwGpuState *qw_gpu_state_new(const QwModel *m, const QwGpu *w, int max_t) {
    if (!m || !w) return NULL;
    if (qw_gpu_select(w)) return NULL;
    QwGpuState *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n_layer = w->n_layer;
    s->dev_slot = w->dev_slot;
    if (max_t <= 0 || max_t > w->max_t) max_t = w->max_t;
    // The score scratch and split-K plan are sized from the context, not the
    // weights, so a shorter session recomputes them before allocating.
    s->max_t = max_t;
    // 128 keys per split-K block: 4 KB of shared memory, so 8 blocks fit per SM
    // (16 KB limited occupancy to 3 and was 2.3x slower).
    s->kv_chunk = 128;
    s->kv_nchunk = (max_t + s->kv_chunk - 1) / s->kv_chunk;
    s->kv_dchunk = kv_dchunk_env();
    s->kv_ndchunk = (max_t + s->kv_dchunk - 1) / s->kv_dchunk;
    s->attn_ng = attn_ng(m->hp.n_head, max_t);
    if (state_paged_wanted(m, w, &s->paged_kind)) {
        s->paged = 1;
        s->paged_bpb = 64;
        s->paged_max_blocks = (max_t + s->paged_bpb - 1) / s->paged_bpb;
    }
    if (alloc_state(s, w, m, max_t)) { qw_gpu_state_free(s); return NULL; }
    return s;
}

void qw_gpu_state_free(QwGpuState *s) {
    if (!s) return;
    if (gpu_slot_select(s->dev_slot) == 0) {
        gpu_graph_free(&s->graphs);
        free_state(s);
    }
    free(s);
}

// Zero the recurrent state buffers (conv ring + delta-net state) so a new
// sequence starts clean. KV cache needs no clearing: attention reads only
// positions below the current one.
void qw_gpu_state_reset(QwGpuState *s, const QwModel *m) {
    if (!s || !m) return;
    if (gpu_slot_select(s->dev_slot)) return;
    const QwHparams *h = &m->hp;
    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int CD = KD * h->ssm_n_group * 2 + h->ssm_d_inner;
    size_t sbytes = (size_t)VH * KD * KD * 4;
    size_t cbytes = (size_t)(h->ssm_conv_kernel - 1) * CD * 4;
    size_t bytes = sbytes > cbytes ? sbytes : cbytes;
    float *zero = calloc(1, bytes);
    if (!zero) return;
    if (s->paged) qw_gpu_state_reserve(s, 0);
    for (int il = 0; il < h->n_layer && il < s->n_layer; il++) {
        if (!m->layers[il].is_recr) continue;
        if (s->gdn_state[il])
            gpu_mem_h2d((unsigned long long)(uintptr_t)s->gdn_state[il], zero, sbytes);
        if (s->d_conv_state[il])
            gpu_mem_h2d(s->d_conv_state[il], zero, cbytes);
    }
    free(zero);
}

void qw_gpu_free(QwGpu *g) {
    if (!g) return;
    if (qw_gpu_select(g) == 0) qw_gpu_stream_free(g);
    if (qw_gpu_select(g) == 0) free_weights(g);
    free(g);
}

void qw_gemv_gpu(QwGpu *g, GpuTensor *t, const float *x, float *y) {
    if (!t || !t->ready) { fprintf(stderr, "gemv on non-resident tensor\n"); return; }
    gpu_gemv_sync(t, x, y);
}
