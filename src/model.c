// model.c — load a Qwen3.5 GGUF into internal layouts.
#include "model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

static QTensor *need_mat(QwModel *m, const char *name, int *M, int *K) {
    GgufTensor *t = gguf_find(&m->gguf, name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); return NULL; }
    // One slot per model, released before every refill.  Callers either hand
    // its buffers to a destination (need_mat_into, which clears the slot) or
    // must copy the struct before the next call.
    QTensor *tmp = &m->scratch;
    qf_free(tmp);
    int k = (int)t->dims[0];
    int r = t->nd > 1 ? (int)t->dims[1] : 1;
    if (qf_repack(tmp, t->type, gguf_tensor_data(&m->gguf, t), r, k)) return NULL;
    if (M) *M = r;
    if (K) *K = k;
    return tmp;
}

static float *need_f32(QwModel *m, const char *name, size_t n) {
    GgufTensor *t = gguf_find(&m->gguf, name);
    if (!t) { fprintf(stderr, "missing tensor %s\n", name); return NULL; }
    if (t->type != GG_F32) { fprintf(stderr, "%s is not F32 (%u)\n", name, t->type); return NULL; }
    float *p = malloc(n * 4);
    memcpy(p, gguf_tensor_data(&m->gguf, t), n * 4);
    return p;
}

// Move a repacked tensor out of the loader slot into `dst`.  The slot is
// cleared afterwards: its buffers now belong to `dst`, and the next need_mat()
// refill must only release the slot itself.
static int need_mat_into(QwModel *m, const char *name, QTensor *dst, int expM, int expK) {
    int M = 0, K = 0;
    QTensor *t = need_mat(m, name, &M, &K);
    if (!t) return -1;
    if (M != expM || K != expK) {
        fprintf(stderr, "%s: expected [%d,%d], got [%d,%d]\n", name, expK, expM, K, M);
        return -1;
    }
    *dst = *t;
    memset(t, 0, sizeof *t);
    return 0;
}

// Split the fused linear-attention matrix [qkv | z] into two tensors: `lower`
// receives rows [0,a) and `dst` rows [a,b] (either may be NULL), then `src` is
// released.  The quantized layout is kept (dequantizing the gate to F32 made
// the GPU path refuse the tensor, "F32 gpu gemv unsupported") and both halves
// own the exact one-allocation block qf_repack() produces: Mp rows of scales,
// optional Mp rows of negated scales, then Mp rows of quants.
//
// NOTE for the caller: [a,b) must be a *contiguous* row range of the source.
// For blk.N.attn_qkv_gate (2r -> alpha naming per the shared tree) the gate/z
// block always starts at row a, so this is exact.  The attention-layer q+gate
// fusion is interleaved per head and must NOT use this helper (see
// mat_deinterleave_qgate).
__attribute__((noinline)) static void mat_split(QTensor *src, QTensor *lower, QTensor *dst, int a, int b) {
    const int K = src->K, nb = src->nb;
    const size_t scb = (size_t)src->Mp * nb * 2;
    const size_t qb = (size_t)src->Mp * qf_row_bytes(src);
    QTensor half[2] = {{0}, {0}};
    for (int i = 0; i < 2; i++) {
        QTensor *o = &half[i];
        const int r0 = i ? a : 0, rows = i ? b - a : a;
        if (!(i ? dst : lower) || rows <= 0) continue;
        o->fmt = src->fmt; o->K = K; o->nb = nb;
        o->M = rows; o->Mp = (rows + QF_PAD - 1) / QF_PAD * QF_PAD;
        if (src->fmt == QF_F32) {
            o->f32 = calloc((size_t)o->Mp * K, 4);
            o->raw = o->f32;
            if (o->f32) memcpy(o->f32, src->f32 + (size_t)r0 * K, (size_t)rows * K * 4);
            continue;
        }
        const size_t ssz = qf_row_bytes(src), w = (size_t)rows * ssz;
        o->raw = malloc(scb + scb * (src->mn != NULL) + qb);
        if (!o->raw) continue;
        memset(o->raw, 0, scb + scb * (src->mn != NULL) + qb);
        o->sc = (uint16_t *)o->raw;
        o->mn = src->mn ? (uint16_t *)((char *)o->raw + scb) : NULL;
        o->q = (uint8_t *)o->raw + scb + scb * (src->mn != NULL);
        memcpy(o->sc, src->sc + (size_t)r0 * nb, (size_t)rows * nb * 2);
        if (o->mn) memcpy(o->mn, src->mn + (size_t)r0 * nb, (size_t)rows * nb * 2);
        memcpy(o->q, src->q + (size_t)r0 * ssz, w);
        if (src->ksc) {
            const size_t nsb = (size_t)(K / 256);
            const size_t kb = (size_t)o->Mp * nb;
            const size_t kdsz = (size_t)o->Mp * nsb * 4;
            const int has_min = src->kdmf != NULL;
            const size_t ktotal = kb * (has_min ? 2 : 1) + kdsz * (has_min ? 2 : 1);
            void *km = NULL;
            if (posix_memalign(&km, 64, ktotal ? ktotal : 1)) { qf_free(o); continue; }
            memset(km, 0, ktotal ? ktotal : 1);
            o->kraw = km;
            o->ksc  = (int8_t *)km;
            o->km   = has_min ? (int8_t *)km + kb : NULL;
            o->kdf  = (float *)((uint8_t *)km + kb * (has_min ? 2 : 1));
            o->kdmf = has_min ? (float *)((uint8_t *)km + kb * 2 + kdsz) : NULL;
            memcpy(o->ksc, src->ksc + (size_t)r0 * nb, (size_t)rows * nb);
            if (o->km)
                memcpy(o->km, src->km + (size_t)r0 * nb, (size_t)rows * nb);
            memcpy(o->kdf, src->kdf + (size_t)r0 * nsb, (size_t)rows * nsb * 4);
            if (o->kdmf)
                memcpy(o->kdmf, src->kdmf + (size_t)r0 * nsb, (size_t)rows * nsb * 4);
        }
    }
    qf_free(src);
    if (lower) { *lower = half[0]; } else qf_free(&half[0]);
    if (dst)   { *dst = half[1]; }   else qf_free(&half[1]);
}

// Reorder the fused attention q|gate matrix in place.
// Qwen3.5 stores blk.N.attn_q.weight as n_head blocks of [q_h (D) | gate_h (D)],
// i.e. [q_0|g_0|q_1|g_1|...].  The kernels want every q row followed by every
// gate row, so the packed layout becomes [q_0..q_{H-1} | g_0..g_{H-1}].  The
// dense (F32) source keeps an interleaved fp32 copy in f32_il for the GPU.
static void mat_deinterleave_qgate(QTensor *t, int H, int D) {
    int K = t->K, nb = t->nb, nq = H * D;
    size_t rb = qf_row_bytes(t);
    if (t->fmt == QF_F32) {
        // Reorder in place (rows are independent).  The GPU kernel needs the
        // original per-head interleaving, so it keeps a separate copy.
        float *src = t->f32;
        float *row = malloc((size_t)K * 4);
        float *il = calloc((size_t)t->Mp * K, 4);
        if (!row || !il) { free(row); free(il); return; }
        memcpy(il, src, (size_t)t->M * K * 4);
        for (int h = 0; h < H; h++) {
            for (int g = 0; g < 2; g++) {
                int s = 2 * h + g;
                memcpy(row, il + (size_t)s * K, (size_t)K * 4);
                memcpy(src + (size_t)(g * nq + h * D) * K, row, (size_t)K * 4);
            }
        }
        free(row);
        t->f32_il = il;                         // freed by qf_free
        return;
    }
    // One new block for the dense copy: scales, (negated scales), quants.
    size_t scb = (size_t)t->Mp * nb * 2, qb = (size_t)t->Mp * rb;
    uint8_t *blk = calloc(scb * (t->mn ? 2 : 1) + qb, 1);
    if (!blk) return;
    uint16_t *sc = (uint16_t *)blk;
    uint16_t *mn = t->mn ? (uint16_t *)(blk + scb) : NULL;
    uint8_t  *q  = blk + scb * (t->mn ? 2 : 1);
    // Source rows are per-head interleaved: head h owns rows [2h*D, 2h*D+D)
    // (q) and [2h*D+D, 2h*D+2D) (gate).  Destination: q heads first
    // [h*D, h*D+D), then gate heads [nq + h*D, nq + h*D + D).
    for (int h = 0; h < H; h++) {
        for (int g = 0; g < 2; g++) {
            size_t so = (size_t)(2 * h + g) * D, dq = (size_t)(g * nq + h * D);
            memcpy(sc + dq * nb, t->sc + so * nb, (size_t)D * nb * 2);
            if (mn) memcpy(mn + dq * nb, t->mn + so * nb, (size_t)D * nb * 2);
            memcpy(q + dq * rb, t->q + so * rb, (size_t)D * rb);
        }
    }
    // The CPU int8/256 dot keeps its own integer subscale tables, and they are
    // indexed by row just like sc/q. Reorder them with the same per-head
    // permutation, otherwise attn_q would pair row r's quants with another
    // row's subscale after deinterleaving.
    if (t->ksc) {
        const size_t nsb = (size_t)(K / 256);
        const size_t kb = (size_t)t->Mp * nb;
        const size_t kdsz = (size_t)t->Mp * nsb * 4;
        const int has_min = t->kdmf != NULL;
        const size_t ktotal = kb * (has_min ? 2 : 1) + kdsz * (has_min ? 2 : 1);
        void *km = NULL;
        if (posix_memalign(&km, 64, ktotal ? ktotal : 1)) { free(blk); return; }
        memset(km, 0, ktotal ? ktotal : 1);
        int8_t *ksc = (int8_t *)km;
        int8_t *kmn  = has_min ? (int8_t *)km + kb : NULL;
        float  *kdf  = (float *)((uint8_t *)km + kb * (has_min ? 2 : 1));
        float  *kdmf = has_min ? (float *)((uint8_t *)km + kb * 2 + kdsz) : NULL;
        for (int h = 0; h < H; h++) {
            for (int g = 0; g < 2; g++) {
                size_t so = (size_t)(2 * h + g) * D, dq = (size_t)(g * nq + h * D);
                memcpy(ksc + dq * nb, t->ksc + so * nb, (size_t)D * nb);
                if (kmn) memcpy(kmn + dq * nb, t->km + so * nb, (size_t)D * nb);
                memcpy(kdf + dq * nsb, t->kdf + so * nsb, (size_t)D * nsb * 4);
                if (kdmf) memcpy(kdmf + dq * nsb, t->kdmf + so * nsb, (size_t)D * nsb * 4);
            }
        }
        free(t->kraw);
        t->kraw = km; t->ksc = ksc; t->km = kmn; t->kdf = kdf; t->kdmf = kdmf;
    }
    // The GPU attention kernel consumes q|gate interleaved per head, so keep
    // the original packed block as `raw_il` for upload; the CPU keeps the
    // deinterleaved one.
    size_t ilb = scb * (t->mn ? 2 : 1) + qb;
    void *il = malloc(ilb);
    if (il) memcpy(il, t->raw, ilb);
    if (t->raw_il) free(t->raw_il);
    t->raw_il = il;
    uint8_t *old = t->raw;
    t->raw = blk; t->sc = sc; t->mn = mn; t->q = q;
    if (t->scf) { free(t->scf); t->scf = NULL; t->mnf = NULL; }  // stale order
    free(old);
}

static char *tn(const char *fmt, int il, const char *suffix) {
    static char buf[8][160];
    static int slot;
    char *b = buf[slot++ & 7];
    snprintf(b, 160, fmt, il, suffix);
    return b;
}

// Accept both naming schemes used by different converters.
static QTensor *opt_mat(QwModel *m, const char *name, const char *alt, int *M, int *K) {
    QTensor *t = need_mat(m, name, M, K);
    if (!t && alt) t = need_mat(m, alt, M, K);
    return t;
}

static int load_impl(QwModel *m, const char *path) {
    memset(m, 0, sizeof *m);
    if (gguf_open(&m->gguf, path)) {
        fprintf(stderr, "%s: %s\n", path, gguf_error(&m->gguf));
        return -1;
    }

    QwHparams *h = &m->hp;
    const char *a = gguf_str(&m->gguf, "general.architecture");
    if (!a || !*a) {
        // Old exports omitted the key. Do not guess the architecture: a wrong
        // guess produces plausible-looking garbage instead of an error. The
        // opt-in keeps those files loadable for experiments.
        if (!getenv("KLLM_ARCH_ASSUME_QWEN35")) {
            fprintf(stderr, "%s: GGUF has no general.architecture; refusing to "
                            "guess (set KLLM_ARCH_ASSUME_QWEN35=1 to load it as "
                            "qwen35)\n", path);
            return -1;
        }
        a = "qwen35";
    }
    if (strcmp(a, "qwen35")) {
        fprintf(stderr, "%s: architecture '%s' is not supported (this engine runs the "
                        "qwen35 hybrid: attention + gated delta net)\n", path, a);
        return -1;
    }
    char key[160];
#define U32(field, name) do { snprintf(key, sizeof key, "%s." name, a); if (gguf_u32(&m->gguf, key, (uint32_t*)&h->field)) { fprintf(stderr, "no %s\n", key); return -1; } } while (0)
#define F32(field, name) do { snprintf(key, sizeof key, "%s." name, a); if (gguf_f32(&m->gguf, key, &h->field)) { fprintf(stderr, "no %s\n", key); return -1; } } while (0)
    U32(n_embd, "embedding_length");
    U32(n_layer_all, "block_count");
    U32(n_ff, "feed_forward_length");
    U32(n_head, "attention.head_count");
    U32(n_head_kv, "attention.head_count_kv");
    U32(head_dim, "attention.key_length");
    U32(n_rot, "rope.dimension_count");
    F32(freq_base, "rope.freq_base");
    F32(eps, "attention.layer_norm_rms_epsilon");
    U32(ssm_conv_kernel, "ssm.conv_kernel");
    U32(ssm_d_inner, "ssm.inner_size");
    U32(ssm_d_state, "ssm.state_size");
    U32(ssm_dt_rank, "ssm.time_step_rank");
    U32(ssm_n_group, "ssm.group_count");
    U32(full_attn_interval, "full_attention_interval");
#undef U32
#undef F32
    h->output_gate_type = QW_GATE_SIGMOID;
    snprintf(key, sizeof key, "%s.output_gate_type", a);
    {
        const char *gt = gguf_str(&m->gguf, key);
        if (gt && *gt) {
            if (!strcmp(gt, "swish") || !strcmp(gt, "silu"))
                h->output_gate_type = QW_GATE_SWISH;
            else if (strcmp(gt, "sigmoid")) {
                fprintf(stderr, "%s: unsupported %s '%s' (expected sigmoid or swish)\n",
                        path, key, gt);
                return -1;
            }
        }
    }
    {
        uint32_t n = 0;
        snprintf(key, sizeof key, "%s.nextn_predict_layers", a);
        h->n_layer = h->n_layer_all - (gguf_u32(&m->gguf, key, &n) ? 0 : (int)n);
    }
    if (h->n_layer < 1 || h->n_layer > QW_MAX_LAYER) {
        fprintf(stderr, "%s: %d layers is outside 1..%d\n",
                path, h->n_layer, QW_MAX_LAYER);
        return -1;
    }
    {
        // Optional: models may omit context_length. gguf_u32 returns 0 on success.
        uint32_t n = 0;
        snprintf(key, sizeof key, "%s.context_length", a);
        h->ctx_train = gguf_u32(&m->gguf, key, &n) ? 0 : (int)n;
    }
    {
        uint64_t n = 0;
        snprintf(key, sizeof key, "%s.rope.dimension_sections", a);
        uint32_t *arr = gguf_arr_u32(&m->gguf, key, &n);
        if (arr && n == 4) for (int i = 0; i < 4; i++) h->rope_sections[i] = (int)arr[i];
        else { h->rope_sections[0] = h->rope_sections[1] = h->rope_sections[2] = h->n_rot / 2; h->rope_sections[3] = 0; }
        // Qwen3.5's interleaved mrope splits n_rot/2 sectors between t/h/w and
        // keeps no extra sector. Plain text models omit the key and get the
        // uniform default above.
        int sum = h->rope_sections[0] + h->rope_sections[1] + h->rope_sections[2] + h->rope_sections[3];
        h->imrope = sum == h->n_rot / 2 && h->rope_sections[3] == 0 &&
                    !(h->rope_sections[0] == h->rope_sections[1] &&
                      h->rope_sections[1] == h->rope_sections[2]);
    }

    // vocab size from token_embd dim 1
    GgufTensor *te = gguf_find(&m->gguf, "token_embd.weight");
    if (!te) { fprintf(stderr, "no token_embd\n"); return -1; }
    h->n_vocab = (int)te->dims[1];
    if (need_mat_into(m, "token_embd.weight", &m->tok_embd, h->n_vocab, h->n_embd)) return -1;
    if (m->tok_embd.K != h->n_embd) { fprintf(stderr, "tok_embd shape mismatch\n"); return -1; }

    // Untied LM head (Qwen3.8-27B and larger): use it when present.
    if (gguf_find(&m->gguf, "output.weight")) {
        int OM = 0, OK = 0;
        QTensor *ot = need_mat(m, "output.weight", &OM, &OK);
        if (ot && OM == h->n_vocab && OK == h->n_embd) {
            // Take ownership out of need_mat()'s static slot. Without this the
            // next need_mat() call would free the block now owned by m->output
            // (double free, and the head could alias a later layer tensor).
            m->output = *ot;
            memset(ot, 0, sizeof *ot);
            m->has_output = 1;
        } else if (ot) {
            fprintf(stderr, "output.weight: expected [%d,%d], got [%d,%d] — using tied head\n",
                    h->n_embd, h->n_vocab, OK, OM);
        }
    }

    m->output_norm = need_f32(m, "output_norm.weight", h->n_embd);
    if (!m->output_norm) return -1;
    m->gq_wq = calloc((size_t)h->n_layer, sizeof *m->gq_wq);
    if (!m->gq_wq) return -1;

    for (int il = 0; il < h->n_layer; il++) {
        QwLayer *L = &m->layers[il];
        // Attention-layer slots are owned by gq_wq[il] (see include/model.h),
        // so every heap-backed tensor of this layer goes into its own slot and
        // L only keeps an alias: one owner per buffer, no floating copies.
        QTensor *own = calloc(QW_OWN_SLOTS, sizeof(QTensor));
        if (!own) return -1;
        m->gq_wq[il] = own;
#define OW(k) (&own[k])
        const char *name;
        L->is_recr = ((il + 1) % h->full_attn_interval != 0);

        L->attn_norm = need_f32(m, tn("blk.%d.attn_norm.weight%s", il, ""), h->n_embd);
        L->post_attention_norm = need_f32(m, tn("blk.%d.post_attention_norm.weight%s", il, ""), h->n_embd);
        if (!L->attn_norm || !L->post_attention_norm) return -1;

        if (need_mat_into(m, tn("blk.%d.ffn_gate.weight%s", il, ""), OW(QW_OWN_FFN_GATE), h->n_ff, h->n_embd)) return -1;
        if (need_mat_into(m, tn("blk.%d.ffn_up.weight%s", il, ""), OW(QW_OWN_FFN_UP), h->n_ff, h->n_embd)) return -1;
        if (need_mat_into(m, tn("blk.%d.ffn_down.weight%s", il, ""), OW(QW_OWN_FFN_DOWN), h->n_embd, h->n_ff)) return -1;
        L->w_ffn_gate = *OW(QW_OWN_FFN_GATE);
        L->w_ffn_up   = *OW(QW_OWN_FFN_UP);
        L->w_ffn_down = *OW(QW_OWN_FFN_DOWN);

        if (L->is_recr) {
            const int key_dim = h->ssm_d_state * h->ssm_n_group;                  // 2048
            const int value_dim = (h->ssm_d_inner / h->ssm_dt_rank) * h->ssm_dt_rank; // 2048
            const int conv_dim = key_dim * 2 + value_dim;                         // 6144
            if (value_dim != h->ssm_d_inner) { fprintf(stderr, "value_dim mismatch\n"); return -1; }
            // Older qwen35 exports keep qkv and the z-gate separate; the
            // current layout fuses them as [qkv | z] in one tensor.
            name = tn("blk.%d.attn_qkv_gate.weight%s", il, "");  // tn() has a small ring buffer
            if (gguf_find(&m->gguf, name)) {
                QTensor fused = {0};
                if (need_mat_into(m, name, &fused, conv_dim + value_dim, h->n_embd)) return -1;
                // mat_split() releases its source, so split before aliasing.
                mat_split(&fused, OW(QW_OWN_QKV), OW(QW_OWN_GATE), conv_dim, conv_dim + value_dim);
            } else {
                if (need_mat_into(m, tn("blk.%d.attn_qkv.weight%s", il, ""), OW(QW_OWN_QKV), conv_dim, h->n_embd)) return -1;
                if (need_mat_into(m, tn("blk.%d.attn_gate.weight%s", il, ""), OW(QW_OWN_GATE), value_dim, h->n_embd)) return -1;
            }
            L->wqkv  = *OW(QW_OWN_QKV);
            L->wgate = *OW(QW_OWN_GATE);
            L->conv1d = need_f32(m, tn("blk.%d.ssm_conv1d.weight%s", il, ""), (size_t)h->ssm_conv_kernel * conv_dim);
            L->ssm_dt = need_f32(m, tn("blk.%d.ssm_dt.bias%s", il, ""), h->ssm_dt_rank);
            L->ssm_a  = need_f32(m, tn("blk.%d.ssm_a%s", il, ""), h->ssm_dt_rank);
            if (gguf_find(&m->gguf, tn("blk.%d.ssm_beta_alpha.weight%s", il, ""))) {
                // v64: beta and alpha interleaved by head, [b0,a0,b1,a1,...]
                if (need_mat_into(m, tn("blk.%d.ssm_beta_alpha.weight%s", il, ""), OW(QW_OWN_BA), 2 * h->ssm_dt_rank, h->n_embd)) return -1;
            } else {
                // older exports keep two separate [rank, n_embd] matrices; put
                // them in the same interleaved row order the kernels expect
                QTensor wa = {0}, wb = {0};
                if (need_mat_into(m, tn("blk.%d.ssm_beta.weight%s", il, ""), &wb, h->ssm_dt_rank, h->n_embd)) return -1;
                if (need_mat_into(m, tn("blk.%d.ssm_alpha.weight%s", il, ""), &wa, h->ssm_dt_rank, h->n_embd)) return -1;
                int R = h->ssm_dt_rank, K = h->n_embd;
                QTensor *ba = OW(QW_OWN_BA);
                ba->fmt = QF_F32;
                ba->M = 2 * R; ba->K = K; ba->Mp = 2 * R; ba->nb = 1;
                ba->f32 = malloc((size_t)2 * R * K * 4);
                ba->raw = ba->f32;
                for (int r = 0; r < R; r++) {
                    qf_row_f32(&wb, r, ba->f32 + (size_t)(2 * r) * K);
                    qf_row_f32(&wa, r, ba->f32 + (size_t)(2 * r + 1) * K);
                }
                qf_free(&wa); qf_free(&wb);
            }
            L->w_ba = *OW(QW_OWN_BA);
            L->ssm_norm = need_f32(m, tn("blk.%d.ssm_norm.weight%s", il, ""), h->ssm_d_state);
            if (need_mat_into(m, tn("blk.%d.ssm_out.weight%s", il, ""), OW(QW_OWN_SSM_OUT), h->n_embd, value_dim)) return -1;
            L->w_ssm_out = *OW(QW_OWN_SSM_OUT);
            if (!L->conv1d || !L->ssm_dt || !L->ssm_a || !L->ssm_norm) return -1;
            // Transposed copy [k][c] so the CPU conv is contiguous in c and
            // vectorises; the GPU path keeps using the original layout.
            L->conv1d_t = malloc((size_t)h->ssm_conv_kernel * conv_dim * 4);
            if (!L->conv1d_t) return -1;
            for (int c = 0; c < conv_dim; c++)
                for (int k = 0; k < h->ssm_conv_kernel; k++)
                    L->conv1d_t[(size_t)k * conv_dim + c] =
                        L->conv1d[(size_t)c * h->ssm_conv_kernel + k];
        } else {
            int qdim = h->n_head * h->head_dim * 2;   // per head: q (D) | gate (D)
            int kdim = h->n_head_kv * h->head_dim;
            // blk.N.attn_q is [q_0|g_0|q_1|g_1|...]; every q fused: deinterleave
            // into [q_0..q_{H-1}|g_0..g_{H-1}] once at load time, in its slot.
            if (need_mat_into(m, tn("blk.%d.attn_q.weight%s", il, ""), OW(QW_OWN_Q), qdim, h->n_embd)) return -1;
            mat_deinterleave_qgate(OW(QW_OWN_Q), h->n_head, h->head_dim);
            if (need_mat_into(m, tn("blk.%d.attn_k.weight%s", il, ""), OW(QW_OWN_K), kdim, h->n_embd)) return -1;
            if (need_mat_into(m, tn("blk.%d.attn_v.weight%s", il, ""), OW(QW_OWN_V), kdim, h->n_embd)) return -1;
            if (need_mat_into(m, tn("blk.%d.attn_output.weight%s", il, ""), OW(QW_OWN_O), h->n_embd, h->n_head * h->head_dim)) return -1;
            L->wq = *OW(QW_OWN_Q);
            L->wk = *OW(QW_OWN_K);
            L->wv = *OW(QW_OWN_V);
            L->wo = *OW(QW_OWN_O);
            L->q_norm = need_f32(m, tn("blk.%d.attn_q_norm.weight%s", il, ""), h->head_dim);
            L->k_norm = need_f32(m, tn("blk.%d.attn_k_norm.weight%s", il, ""), h->head_dim);
            if (!L->q_norm || !L->k_norm) return -1;
        }
#undef OW
    }
    return 0;
#undef U32
}

// Free only the data behind a QTensor and keep fmt/M/K so callers that ask
// "what is this tensor" (the prefill batch heuristic, the planner) still get a
// truthful answer. Mirrors qf_free(), which lives with the layout code.
static void qf_drop_data(QTensor *t) {
    if (!t) return;
    if (t->raw) free(t->raw);
    if (t->scf) free(t->scf);
    if (t->kraw) free(t->kraw);
    if (t->f32 && t->f32 != t->raw) free(t->f32);
    if (t->f32_il) free(t->f32_il);
    if (t->raw_il) free(t->raw_il);
    t->raw = NULL; t->sc = NULL; t->mn = NULL; t->q = NULL;
    t->scf = NULL; t->mnf = NULL;
    t->ksc = NULL; t->km = NULL; t->kdf = NULL; t->kdmf = NULL; t->kraw = NULL;
    t->f32 = NULL; t->f32_il = NULL; t->raw_il = NULL;
}

// Aliases in QwLayer are struct copies of the owner slots; blank their
// pointers without touching the metadata or freeing anything twice.
static void qf_blank(QTensor *t) {
    t->raw = NULL; t->sc = NULL; t->mn = NULL; t->q = NULL;
    t->scf = NULL; t->mnf = NULL;
    t->ksc = NULL; t->km = NULL; t->kdf = NULL; t->kdmf = NULL; t->kraw = NULL;
    t->f32 = NULL; t->f32_il = NULL; t->raw_il = NULL;
}

void qw_layer_drop_host(QwModel *m, int il) {
    if (!m || il < 0 || il >= m->hp.n_layer) return;
    QTensor *slot = m->gq_wq ? m->gq_wq[il] : NULL;
    if (!slot) return;
    for (int k = 0; k < QW_OWN_SLOTS; k++) qf_drop_data(&slot[k]);
    QwLayer *L = &m->layers[il];
    qf_blank(&L->wq); qf_blank(&L->wk); qf_blank(&L->wv); qf_blank(&L->wo);
    qf_blank(&L->wqkv); qf_blank(&L->wgate); qf_blank(&L->w_ba); qf_blank(&L->w_ssm_out);
    qf_blank(&L->w_ffn_gate); qf_blank(&L->w_ffn_up); qf_blank(&L->w_ffn_down);
}

int qw_load(QwModel *m, const char *path) {
    if (!m || !path) return -1;
    if (load_impl(m, path) == 0) return 0;
    // load_impl() zeroes the model first and fills it incrementally. Release
    // whatever it managed to allocate so a corrupt file cannot leak, and so
    // the scratch slot never outlives a failed load.
    qw_free(m);
    return -1;
}

void qw_free(QwModel *m) {
    // tensors point into the GGUF mapping; free only our copies
    qf_free(&m->scratch);
    qf_free(&m->tok_embd);
    if (m->has_output) qf_free(&m->output);
    free(m->output_norm);
    int nlayer = m->hp.n_layer;
    if (nlayer < 0) nlayer = 0;
    if (nlayer > QW_MAX_LAYER) nlayer = QW_MAX_LAYER;
    for (int il = 0; il < nlayer; il++) {
        QwLayer *L = &m->layers[il];
        free(L->attn_norm); free(L->post_attention_norm);
        if (L->is_recr) {
            free(L->conv1d); free(L->conv1d_t); free(L->ssm_dt); free(L->ssm_a); free(L->ssm_norm);
        } else {
            free(L->q_norm); free(L->k_norm);
        }
        // gq_wq[il] owns every heap-backed tensor of the layer: its own slots
        // release the qf blocks, f32_il copies and the dense w_ba block.
        if (m->gq_wq && m->gq_wq[il]) {
            for (int k = 0; k < QW_OWN_SLOTS; k++) qf_free(&m->gq_wq[il][k]);
            free(m->gq_wq[il]);
            m->gq_wq[il] = NULL;
        }
        memset(L, 0, sizeof *L);
    }
    free(m->gq_wq);
    gguf_close(&m->gguf);
    memset(m, 0, sizeof *m);
}

void qw_embed_row(const QwModel *m, int token, float *out) {
    qf_row_f32(&m->tok_embd, token, out);
}

const QTensor *qw_head_matrix(const QwModel *m) {
    return m->has_output ? &m->output : &m->tok_embd;
}

// ---- diagnostics: dump the final q-projection rows of one layer ----------
// KLLM_DUMP_WQ="<layer>:<path>" writes [q_0..q_{H-1}|gate_0..g_{H-1}] rows
// (after deinterleave) as text, so an external reference (libllama) can be
// compared line by line.  Read-only, no effect unless the env var is set.
void qw_dump_wq_rows(QwModel *m, int il) {
    const char *e = getenv("KLLM_DUMP_WQ");
    if (!e || !m || il < 0 || il >= m->hp.n_layer) return;
    int layer = atoi(e);
    if (layer != il) return;
    const char *colon = strchr(e, ':');
    if (!colon) return;
    QwLayer *L = &m->layers[il];
    if (L->is_recr || !L->wq.fmt) return;
    FILE *f = fopen(colon + 1, "w");
    if (!f) return;
    int H = m->hp.n_head, D = m->hp.head_dim, K = L->wq.K;
    float *row = malloc((size_t)K * 4);
    for (int r = 0; r < 2 * H * D; r++) {
        qf_row_f32(&L->wq, r, row);
        for (int i = 0; i < K; i++) fprintf(f, i ? " %.6f" : "%.6f", row[i]);
        fprintf(f, "\n");
    }
    free(row);
    fclose(f);
}
