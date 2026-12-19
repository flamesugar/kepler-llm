// config_plan.c — GGUF metadata probe and VRAM/context planner.
#include "config.h"
#include "gpu.h"
#include "kv_fmt.h"
#include "kl_util.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void copy_str(char *dst, size_t cap, const char *src) {
    if (!cap) return;
    snprintf(dst, cap, "%s", src ? src : "");
}

// ---------------------------------------------------------------- GGUF probe

typedef struct { FILE *f; long long size, pos; int err; } Rd;

static void rneed(Rd *r, size_t n) {
    if (r->err) return;
    if (r->pos + (long long)n > r->size) { r->err = 1; return; }
    r->pos += (long long)n;
}
static int rread(Rd *r, void *p, size_t n) {
    if (r->err || r->pos + (long long)n > r->size) { r->err = 1; return -1; }
    if (fread(p, 1, n, r->f) != n) { r->err = 1; return -1; }
    r->pos += (long long)n;
    return 0;
}
static void rskip(Rd *r, size_t n) {
    if (r->err) return;
    rneed(r, n);
    if (r->err) return;
    if (fseek(r->f, (long)n, SEEK_CUR)) r->err = 1;
}
static uint32_t ru32(Rd *r) { uint32_t v = 0; rread(r, &v, 4); return v; }
static uint64_t ru64(Rd *r) { uint64_t v = 0; rread(r, &v, 8); return v; }

static int skip_str(Rd *r) { uint64_t n = ru64(r); rskip(r, (size_t)n); return r->err ? -1 : 0; }

// GGUF metadata scalar size (not the tensor-type table below).
static int meta_size(uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}

// GGML tensor type -> (values per block, bytes per block)
static int type_layout(uint32_t t, int *vals, int *bytes) {
    switch (t) {
    case 0:  *vals = 1;   *bytes = 4;   return 0;   // F32
    case 1:  *vals = 1;   *bytes = 2;   return 0;   // F16
    case 2:  *vals = 32;  *bytes = 18;  return 0;   // Q4_0
    case 3:  *vals = 32;  *bytes = 20;  return 0;   // Q4_1
    case 6:  *vals = 32;  *bytes = 22;  return 0;   // Q5_0
    case 7:  *vals = 32;  *bytes = 24;  return 0;   // Q5_1
    case 8:  *vals = 32;  *bytes = 34;  return 0;   // Q8_0
    case 9:  *vals = 32;  *bytes = 36;  return 0;   // Q8_1
    case 10: *vals = 256; *bytes = 84;  return 0;   // Q2_K
    case 11: *vals = 256; *bytes = 110; return 0;   // Q3_K
    case 12: *vals = 256; *bytes = 144; return 0;   // Q4_K
    case 13: *vals = 256; *bytes = 176; return 0;   // Q5_K
    case 14: *vals = 256; *bytes = 210; return 0;   // Q6_K
    case 15: *vals = 256; *bytes = 292; return 0;   // Q8_K
    case 30: *vals = 1;   *bytes = 2;   return 0;   // BF16
    default: return -1;
    }
}

static int tensor_bytes(uint32_t type, const uint64_t *dims, uint32_t nd,
                        unsigned long long *out) {
    int vals = 1, bytes = 4;
    if (type_layout(type, &vals, &bytes)) { *out = 0; return 0; }
    unsigned long long numel = 1;
    for (uint32_t i = 0; i < nd && i < 4; i++) {
        if (dims[i] && numel > ULLONG_MAX / dims[i]) return -1;
        numel *= dims[i];
    }
    if (!vals) { *out = 0; return 0; }
    if (numel > ULLONG_MAX - (unsigned long long)vals + 1) return -1;
    unsigned long long blocks = (numel + (unsigned long long)vals - 1) / (unsigned long long)vals;
    if (blocks > ULLONG_MAX / (unsigned long long)bytes) return -1;
    *out = blocks * (unsigned long long)bytes;
    return 0;
}

typedef struct {
    char arch[64];
    int block_count, n_embd, n_ff, n_head, n_head_kv, head_dim, nextn, interval;
    int conv_kernel, d_inner, d_state, dt_rank, n_group;
    int gemma4, head_dim_swa, shared_kv;
    unsigned char swa[256];
    int n_swa;
    int n_vocab, ctx_train;
    unsigned long long emb_bytes, head_bytes;
} Probe;

static int skip_meta_val(Rd *r, uint32_t type) {
    if (type == 8) { skip_str(r); return r->err ? -1 : 0; }
    if (type == 9) {
        uint32_t et = ru32(r);
        uint64_t n = ru64(r);
        if (r->err) return -1;
        if (et == 8) {
            for (uint64_t i = 0; i < n; i++) if (skip_str(r)) return -1;
            return 0;
        }
        int esz = meta_size(et);
        if (!esz || n > (uint64_t)1 << 40) { r->err = 1; return -1; }
        rskip(r, (size_t)(n * (uint64_t)esz));
        return r->err ? -1 : 0;
    }
    int sz = meta_size(type);
    if (!sz) { r->err = 1; return -1; }
    rskip(r, (size_t)sz);
    return r->err ? -1 : 0;
}

// Read an integer/bool GGUF array; store the first `cap` entries and the max.
static int read_int_array(Rd *r, int *dst, int cap, int *n_out, int *max_out) {
    uint32_t et = ru32(r);
    uint64_t n = ru64(r);
    if (r->err) return -1;
    int esz = meta_size(et);
    if (!esz || et == 6 || et == 12 || et == 8) { r->err = 1; return -1; }
    int maxv = 0, stored = 0;
    for (uint64_t i = 0; i < n && !r->err; i++) {
        uint64_t v = 0;
        if (et == 4) { uint32_t t; if (rread(r, &t, 4)) break; v = t; }
        else if (et == 5) { int32_t t; if (rread(r, &t, 4)) break; v = (uint64_t)(uint32_t)t; }
        else if (et == 10 || et == 11) { if (rread(r, &v, 8)) break; }
        else if (et == 1) { int8_t t; if (rread(r, &t, 1)) break; v = (uint64_t)(int64_t)t; }
        else { unsigned char t; if (rread(r, &t, 1)) break; v = t; }
        int sv = (int)v;
        if (sv > maxv) maxv = sv;
        if (stored < cap) dst[stored++] = sv;
    }
    if (r->err) return -1;
    if (n_out) *n_out = stored;
    if (max_out) *max_out = maxv;
    return 0;
}

static void handle_meta(Probe *p, const char *key, uint32_t type, Rd *r) {
    // Scalar helpers: only the types we actually read.
    #define SCALAR_U(field) do { if (type == 4 || type == 5) field = (int)ru32(r); \
                                 else if (type == 10 || type == 11) field = (int)ru64(r); \
                                 else skip_meta_val(r, type); } while (0)
    const char *dot = strchr(key, '.');
    const char *suf = dot ? dot + 1 : key;
    if (!strcmp(key, "general.architecture")) {
        if (type == 8) {
            uint64_t n = ru64(r);
            if (n >= sizeof p->arch) n = sizeof p->arch - 1;
            rread(r, p->arch, (size_t)n);
            p->arch[n] = 0;
            p->gemma4 = !strcmp(p->arch, "gemma4");
        } else skip_str(r);
        return;
    }
    if (!strcmp(suf, "feed_forward_length")) {
        if (type == 9) {
            int mx = 0;
            if (read_int_array(r, NULL, 0, NULL, &mx) == 0) p->n_ff = mx;
        } else SCALAR_U(p->n_ff);
        return;
    }
    if (!strcmp(key, "gemma4.attention.sliding_window_pattern")) {
        if (type == 9) {
            int tmp[256], n = 0;
            if (read_int_array(r, tmp, 256, &n, NULL) == 0) {
                p->n_swa = n;
                for (int i = 0; i < n; i++) p->swa[i] = tmp[i] ? 1 : 0;
            }
        } else skip_meta_val(r, type);
        return;
    }
    if (!strcmp(suf, "block_count")) { SCALAR_U(p->block_count); return; }
    if (!strcmp(suf, "embedding_length")) { SCALAR_U(p->n_embd); return; }
    if (!strcmp(suf, "attention.head_count")) { SCALAR_U(p->n_head); return; }
    if (!strcmp(suf, "attention.head_count_kv")) { SCALAR_U(p->n_head_kv); return; }
    if (!strcmp(suf, "attention.key_length")) { SCALAR_U(p->head_dim); return; }
    if (!strcmp(suf, "attention.key_length_swa")) { SCALAR_U(p->head_dim_swa); return; }
    if (!strcmp(suf, "attention.shared_kv_layers")) { SCALAR_U(p->shared_kv); return; }
    if (!strcmp(suf, "nextn_predict_layers")) { SCALAR_U(p->nextn); return; }
    if (!strcmp(suf, "context_length")) { SCALAR_U(p->ctx_train); return; }
    if (!strcmp(suf, "full_attention_interval")) { SCALAR_U(p->interval); return; }
    if (!strcmp(suf, "ssm.conv_kernel")) { SCALAR_U(p->conv_kernel); return; }
    if (!strcmp(suf, "ssm.inner_size")) { SCALAR_U(p->d_inner); return; }
    if (!strcmp(suf, "ssm.state_size")) { SCALAR_U(p->d_state); return; }
    if (!strcmp(suf, "ssm.time_step_rank")) { SCALAR_U(p->dt_rank); return; }
    if (!strcmp(suf, "ssm.group_count")) { SCALAR_U(p->n_group); return; }
    #undef SCALAR_U
    // Anything else: skip the value by type.
    skip_meta_val(r, type);
}

static int plan_core(const char *path, const KeplerConfig *c, KcPlan *pl, int probe,
                     unsigned long long free_b, unsigned long long total_b) {
    memset(pl, 0, sizeof *pl);
    copy_str(pl->path, sizeof pl->path, path);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    Rd r = { f, 0, 0, 0 };
    fseek(f, 0, SEEK_END); r.size = ftell(f); fseek(f, 0, SEEK_SET);
    pl->file_bytes = (unsigned long long)r.size;

    char magic[4];
    if (rread(&r, magic, 4) || memcmp(magic, "GGUF", 4)) { fclose(f); return -1; }
    uint32_t ver = ru32(&r);
    (void)ver;
    uint64_t n_tensors = ru64(&r), n_kv = ru64(&r);
    if (r.err || n_tensors > 100000 || n_kv > 100000) { fclose(f); return -1; }

    Probe p; memset(&p, 0, sizeof p);
    unsigned align = 32;
    for (uint64_t i = 0; i < n_kv && !r.err; i++) {
        uint64_t kl = ru64(&r);
        if (r.err || kl >= 256) { r.err = 1; break; }
        char key[256];
        if (rread(&r, key, (size_t)kl)) break;
        key[kl] = 0;
        uint32_t type = ru32(&r);
        if (!strcmp(key, "general.alignment") && (type == 4 || type == 5)) align = ru32(&r);
        else handle_meta(&p, key, type, &r);
    }

    for (uint64_t i = 0; i < n_tensors && !r.err; i++) {
        uint64_t nl = ru64(&r);
        if (r.err || nl >= 128) { r.err = 1; break; }
        char name[128];
        if (rread(&r, name, (size_t)nl)) break;
        name[nl] = 0;
        uint32_t nd = ru32(&r);
        if (nd > 4) { r.err = 1; break; }
        uint64_t dims[4] = {0, 0, 0, 0};
        for (uint32_t d = 0; d < nd; d++) dims[d] = ru64(&r);
        uint32_t type = ru32(&r);
        rskip(&r, 8);                       // data offset, not needed
        unsigned long long nb = 0;
        if (tensor_bytes(type, dims, nd, &nb)) { r.err = 1; break; }
        if (!strcmp(name, "token_embd.weight")) {
            if (nd >= 2) p.n_vocab = (int)dims[1];
            p.emb_bytes = nb;
        } else if (!strcmp(name, "output.weight")) {
            p.head_bytes = nb;
        }
    }
    if (r.err) fprintf(stderr, "[probe] parse error at byte %lld of %lld (kv=%llu tensors=%llu)\n",
                       r.pos, r.size, (unsigned long long)n_kv, (unsigned long long)n_tensors);
    if (align == 0 || (align & (align - 1))) align = 32;
    pl->data_start = ((unsigned long long)r.pos + align - 1) / align * align;
    pl->weight_bytes = pl->file_bytes > pl->data_start ? pl->file_bytes - pl->data_start : 0;
    fclose(f);
    if (!r.err && (p.block_count <= 0 || p.n_embd <= 0))
        fprintf(stderr, "[probe] missing hparams: layers=%d hidden=%d arch=%s\n", p.block_count, p.n_embd, p.arch);
    if (r.err || p.block_count <= 0 || p.n_embd <= 0) return -1;

    int kq = strcmp(c->kv_k, "f16") != 0;
    int vq = strcmp(c->kv_v, "f16") != 0;
    int kv_elem = kq ? 1 : 2;
    if (!vq) kv_elem += 2;
    else kv_elem += 1;

    int n_layer = p.block_count - p.nextn;
    if (n_layer < 1) n_layer = p.block_count;
    int interval = p.interval > 0 ? p.interval : 1;
    int n_full = 0, n_recr = 0;
    for (int il = 0; il < n_layer; il++) {
        if ((il + 1) % interval != 0) n_recr++; else n_full++;
    }
    int head_dim = p.head_dim > 0 ? p.head_dim : (p.n_head > 0 ? p.n_embd / p.n_head : 0);
    int kvh = p.n_head_kv;

    int g4 = p.gemma4;
    int g4_ok = g4 && p.n_swa >= n_layer && n_layer <= (int)sizeof p.swa &&
                p.head_dim_swa > 0 && p.head_dim > 0 &&
                p.shared_kv >= 0 && p.shared_kv < p.block_count;
    if (g4 && g4_ok) {
        n_full = n_recr = 0;
        for (int il = 0; il < n_layer; il++) {
            if (p.swa[il]) n_recr++; else n_full++;
        }
        kvh = p.n_head_kv > 0 ? p.n_head_kv : 1;
    } else if (g4) {
        n_full = n_recr = 0;
        kvh = p.n_head_kv;
    } else {
        kvh = p.n_head_kv;
    }

    pl->n_layer_all = p.block_count;
    pl->n_layer = n_layer;
    pl->n_embd = p.n_embd;
    pl->n_ff = p.n_ff;
    pl->n_vocab = p.n_vocab;
    pl->n_head = p.n_head;
    pl->n_head_kv = kvh;
    pl->head_dim = head_dim;
    pl->n_layer_full = n_full;
    pl->n_layer_recr = n_recr;
    pl->kv_elem = kv_elem;
    snprintf(pl->arch, sizeof pl->arch, "%s", p.arch[0] ? p.arch : "?");
    pl->supported = g4 ? g4_ok : (p.d_state > 0 && p.d_inner > 0 && p.conv_kernel > 0);
    pl->cpu_only = g4;
    pl->emb_bytes = p.emb_bytes;
    pl->head_bytes = p.head_bytes;
    pl->layer_bytes = pl->weight_bytes > p.emb_bytes + p.head_bytes
                    ? pl->weight_bytes - p.emb_bytes - p.head_bytes : 0;

    if (g4 && g4_ok) {
        // Gemma 4 keeps its own K/V for the first layers only (the rest read a
        // shared source), in f32, all of them for the full context.
        unsigned long long per = 0;
        int own = p.block_count - p.shared_kv;
        if (own > n_layer) own = n_layer;
        for (int il = 0; il < own; il++)
            per += 8ULL * (unsigned long long)(p.swa[il] ? p.head_dim_swa : p.head_dim);
        pl->kv_bytes = per * (unsigned long long)c->ctx;
        pl->kv_elem = 4;
        pl->state_bytes = 0;
    } else if (!g4) {
        // K/V may use different formats; sizes and the q6/q4 fallback live in
        // kv_fmt.h so the planner, allocator and snapshots cannot disagree.
        int kk = kv_code(c->kv_k), vv = kv_code(c->kv_v);
        kv_normalize(&kk, &vv, (size_t)head_dim);
        unsigned long long per = (unsigned long long)n_full * kvh * c->ctx;
        pl->kv_bytes = per * (kv_row_bytes(kk, (size_t)head_dim) +
                              kv_row_bytes(vv, (size_t)head_dim));
        pl->kv_bytes += per * (kv_scale_bytes(kk, (size_t)head_dim) +
                               kv_scale_bytes(vv, (size_t)head_dim));
    }
    if (!g4 && p.conv_kernel > 0) {
        unsigned long long conv_dim = (unsigned long long)2 * p.d_state * p.n_group + p.d_inner;
        unsigned long long per = (unsigned long long)p.dt_rank * p.d_state * p.d_state * 4 +
                                 (unsigned long long)(p.conv_kernel - 1) * conv_dim * 4;
        pl->state_bytes = per * (unsigned long long)n_recr;
    }
    pl->compute_bytes = (unsigned long long)p.n_vocab * 4 +            // logits out
                        (unsigned long long)c->ctx * p.n_head * 4 +     // scores
                        (unsigned long long)p.n_embd * 4 * 24 +         // vectors
                        (32ULL << 20);                                  // graph + slack
    // One device snapshot per plan: the caller may have passed its own
    // (kl_device_query), otherwise probe the driver here. The reserve below
    // needs the total, so query before it is computed.
    if (!total_b && probe && !gpu_mem_info(&free_b, &total_b)) {
        /* no device: keep budget/free at 0 and the fixed default reserve */
    }
    if (total_b) {
        pl->budget_bytes = total_b;
        pl->free_bytes = free_b;
        gpu_device_name(pl->gpu_name, sizeof pl->gpu_name);
    }

    // reserve_mb = 0 means auto: keep 5% of the card for the driver, clamped
    // to [64 MB, 512 MB]. A fixed 256 MB is a sixth of a 2 GB Kepler card and
    // costs whole layers there, while it is nothing on a 24 GB card.
    unsigned long long reserve_mb = c->reserve_mb > 0 ? (unsigned long long)c->reserve_mb : 0;
    if (!reserve_mb) {
        unsigned long long total = total_b;
        if (total) {
            reserve_mb = total / 20 >> 20;
            if (reserve_mb < 64) reserve_mb = 64;
            if (reserve_mb > 512) reserve_mb = 512;
        } else {
            reserve_mb = 256;               // no device yet: keep the old default
        }
    }
    pl->reserve_bytes = reserve_mb << 20;

    // Weights that must stay resident on the GPU for the chosen split.
    int gl = c->n_gpu_layers;
    if (gl < 0 || gl > n_layer) gl = n_layer;
    unsigned long long per_layer = n_layer ? pl->layer_bytes / (unsigned long long)n_layer : 0;
    unsigned long long gpu_w = pl->emb_bytes + p.head_bytes + per_layer * (unsigned long long)gl;

    pl->gpu_bytes = gpu_w + pl->kv_bytes + pl->state_bytes + pl->compute_bytes + pl->reserve_bytes;
    pl->ctx_train = p.ctx_train;

    pl->fits = pl->budget_bytes == 0 || pl->gpu_bytes <= pl->budget_bytes;

    // Largest ctx that still fits: kv_bytes and the score row both grow
    // linearly with ctx, so subtract their current contribution to get the
    // fixed part and divide the remaining budget by the per-token slope.
    {
        unsigned long long scores = (unsigned long long)c->ctx * (unsigned long long)p.n_head * 4;
        unsigned long long growth = pl->kv_bytes + scores;
        unsigned long long fixed = pl->gpu_bytes >= growth ? pl->gpu_bytes - growth : 0;
        if (pl->budget_bytes && c->ctx > 0 && growth > 0) {
            // Use currently-free VRAM when known: that is what the allocator
            // actually has, while total includes whatever other apps hold.
            unsigned long long cap = pl->free_bytes ? pl->free_bytes : pl->budget_bytes;
            unsigned long long fit = cap > fixed
                                   ? (cap - fixed) / (growth / (unsigned long long)c->ctx)
                                   : 0;
            if (p.ctx_train > 0 && fit > (unsigned long long)p.ctx_train) fit = p.ctx_train;
            pl->ctx_max_fit = (int)fit;
        } else if (p.ctx_train > 0) {
            pl->ctx_max_fit = p.ctx_train;
        }
    }
    return 0;
}

int kc_plan(const char *path, const KeplerConfig *c, KcPlan *p) {
    return plan_core(path, c, p, 1, 0, 0);
}

// Same, with a device budget already queried by the caller (kl_device_query).
// Lets a process plan several loads against one snapshot of free VRAM instead
// of probing the driver again for every candidate split.
int kc_plan_budget(const char *path, const KeplerConfig *c, KcPlan *p,
                   unsigned long long free_b, unsigned long long total_b) {
    return plan_core(path, c, p, 0, free_b, total_b);
}

// Same numbers without touching the GPU (safe inside a process that will fork
// model servers later, and cheap enough for /api/show).
int kc_plan_meta(const char *path, const KeplerConfig *c, KcPlan *p) {
    return plan_core(path, c, p, 0, 0, 0);
}

// Opt-in auto context: use the largest context that fits the current GPU
// budget after weights, KV, state, scratch and reserve_mb. The planner already
// reserves memory for the driver; the extra 5% margin covers allocation
// fragmentation, so auto mode still leaves tens of MB free on a 2 GB card.
int kc_ctx_auto(const char *path, KeplerConfig *c) {
    if (!path || !c) return -1;
    int probe = c->ctx > 1 ? c->ctx : 8192;
    c->ctx = probe;
    KcPlan pl;
    int rc = kc_plan(path, c, &pl);
    int out = probe;
    if (rc == 0 && pl.cpu_only) {
        if (pl.ctx_train > 0 && out > pl.ctx_train) out = pl.ctx_train;
    } else if (rc == 0 && pl.budget_bytes && pl.ctx_max_fit > 0) {
        out = pl.ctx_max_fit;
        if (out > 512) out -= out / 20;      // 5% safety margin
        if (out < 512) out = 512;
        if (pl.ctx_train > 0 && out > pl.ctx_train) out = pl.ctx_train;
    }
    c->ctx = out;
    return rc;
}

static void fmt_bytes(char *out, size_t cap, unsigned long long b) {
    if (b >= (1ULL << 30)) snprintf(out, cap, "%.1f GB", (double)b / (double)(1ULL << 30));
    else if (b >= (1ULL << 20)) snprintf(out, cap, "%.1f MB", (double)b / (double)(1ULL << 20));
    else snprintf(out, cap, "%llu KB", b / 1024);
}

void kc_plan_print(FILE *f, const KcPlan *p, const KeplerConfig *c) {
    char w[32], kv[32], st[32], cp[32], rv[32], tot[32], bud[32], fr[32];
    fmt_bytes(w, sizeof w, p->weight_bytes);
    fmt_bytes(kv, sizeof kv, p->kv_bytes);
    fmt_bytes(st, sizeof st, p->state_bytes);
    fmt_bytes(cp, sizeof cp, p->compute_bytes);
    fmt_bytes(rv, sizeof rv, p->reserve_bytes);
    fmt_bytes(tot, sizeof tot, p->gpu_bytes);
    fmt_bytes(bud, sizeof bud, p->budget_bytes);
    fmt_bytes(fr, sizeof fr, p->free_bytes);
    fprintf(f, "model:   %s\n", p->path);
    fprintf(f, "arch:    %s%s\n", p->arch, p->supported ? "" : "  (not supported by this engine — expects qwen35 or gemma4)");
    if (!strcmp(p->arch, "gemma4"))
        fprintf(f, "layout:  %d layers (%d full + %d sliding), hidden %d, ffn %d, vocab %d\n",
                p->n_layer, p->n_layer_full, p->n_layer_recr, p->n_embd, p->n_ff, p->n_vocab);
    else
        fprintf(f, "layout:  %d layers (%d attn + %d recurrent), hidden %d, ffn %d, vocab %d\n",
                p->n_layer, p->n_layer_full, p->n_layer_recr, p->n_embd, p->n_ff, p->n_vocab);
    fprintf(f, "weights: %s total (file weights %s, %d layers)\n", w, w, p->n_layer);
    if (p->cpu_only)
        fprintf(f, "ctx:     %d tokens, kv K=f32 V=f32 (%s total), state %s\n", c->ctx, kv, st);
    else
        fprintf(f, "ctx:     %d tokens, kv K=%s V=%s (%s total), state %s\n", c->ctx, c->kv_k, c->kv_v, kv, st);
    if (p->ctx_train > 0)
        fprintf(f, "model:   context_length %d tokens\n", p->ctx_train);
    if (p->ctx_max_fit > 0)
        fprintf(f, "fit:     max ctx on this device ~%d tokens (requested %d: %s)\n",
                p->ctx_max_fit, c->ctx,
                c->ctx <= p->ctx_max_fit ? "ok" : "auto-fits ctx down to stay on GPU");
    else if (c->ctx > 0)
        fprintf(f, "fit:     max ctx unknown (no device budget); requested %d\n", c->ctx);
    fprintf(f, "scratch: %s compute + %s reserve\n", cp, rv);
    fprintf(f, "gpu:     %s needed (%d/%d layers on gpu)\n", tot, c->n_gpu_layers < 0 ? p->n_layer : c->n_gpu_layers, p->n_layer);
    if (p->budget_bytes)
        fprintf(f, "device:  %s total, %s free %s\n", p->gpu_name, bud, fr);
    if (p->cpu_only)
        fprintf(f, "verdict: runs on CPU (architecture has no GPU path yet)\n");
    else if (p->fits) fprintf(f, "verdict: fits in VRAM\n");
    else if (c->n_gpu_layers > 0 && c->n_gpu_layers < p->n_layer)
        fprintf(f, "verdict: does NOT fit fully; %d/%d layers will run on the GPU (partial offload)\n",
                c->n_gpu_layers, p->n_layer);
    else if (c->n_gpu_layers < 0)
        fprintf(f, "verdict: does NOT fit fully; the runtime keeps the largest GPU suffix that fits\n");
    else fprintf(f, "verdict: does NOT fit — use backend=cpu or fewer gpu layers\n");
}
