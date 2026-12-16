// test_gemma4.c — synthetic gemma4 GGUF loader coverage.
//
// Builds a 2-layer text-only Gemma 4 file: layer 0 is sliding-window and owns
// K/V, layer 1 is full-attention and reuses layer 0's cache. Checks the
// architecture split, per-layer FFN widths, PLE tensors and RoPE clamp table,
// then frees the model.
#include "config.h"
#include "gemma4.h"
#include "qfmt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <math.h>

typedef struct { const char *name; int nd; uint64_t dims[2]; uint32_t type; size_t bytes, off; } T;
static int fails;

static void w8(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void w4(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wstr(FILE *f, const char *s) { uint64_t n = strlen(s); w8(f, n); fwrite(s, 1, n, f); }
static void wkv_u32(FILE *f, const char *k, uint32_t v) { wstr(f, k); w4(f, 4); w4(f, v); }
static void wkv_f32(FILE *f, const char *k, float v) { wstr(f, k); w4(f, 6); fwrite(&v, 4, 1, f); }
static void wkv_str(FILE *f, const char *k, const char *v) { wstr(f, k); w4(f, 8); wstr(f, v); }
static void wkv_arr_u32(FILE *f, const char *k, const uint32_t *v, int n) {
    wstr(f, k); w4(f, 9); w4(f, 4); w8(f, (uint64_t)n);
    for (int i = 0; i < n; i++) w4(f, v[i]);
}
static void wkv_arr_bool(FILE *f, const char *k, const uint8_t *v, int n) {
    wstr(f, k); w4(f, 9); w4(f, 7); w8(f, (uint64_t)n);
    for (int i = 0; i < n; i++) fputc(v[i], f);
}
static void wkv_arr_str(FILE *f, const char *k, const char **v, int n) {
    wstr(f, k); w4(f, 9); w4(f, 8); w8(f, (uint64_t)n);
    for (int i = 0; i < n; i++) wstr(f, v[i]);
}

static uint16_t f16(float v) {
    if (v == 1.0f) return 0x3c00;
    if (v == 0.5f) return 0x3800;
    return 0;
}
static void write_q8(FILE *f, int M, int K, float val) {
    uint16_t d = f16(val);
    for (int r = 0; r < M; r++)
        for (int b = 0; b < K / 32; b++) {
            fwrite(&d, 2, 1, f);
            uint8_t q[32]; memset(q, 1, sizeof q);
            fwrite(q, 1, 32, f);
        }
}
static void write_f32(FILE *f, size_t n, float val) {
    for (size_t i = 0; i < n; i++) fwrite(&val, 4, 1, f);
}
static size_t align32(size_t n) { return (n + 31) & ~(size_t)31; }

int main(void) {
    char path[] = "/tmp/kllm_gemma4_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) { perror("mkstemp"); return 1; }
    FILE *f = fdopen(fd, "wb");
    if (!f) { perror("fdopen"); return 1; }

    const int E = 32, V = 32, L = 2, H = 1, KVH = 1, PLE = 16;
    const int HDF = 64, HDS = 32;
    const uint32_t ff[2] = { 32, 64 };
    const uint8_t pat[2] = { 1, 0 };

    char nms[64][64];
    T t[64]; int n = 0;
#define ADD(name_, nd_, d0, d1, type_, M_, K_) do { \
        T *x = &t[n++]; x->name = name_; x->nd = nd_; x->dims[0] = d0; \
        if (nd_ > 1) { x->dims[1] = d1; } x->type = type_; \
        x->bytes = type_ == 8 ? (size_t)(M_) * ((K_) / 32) * 34 : (size_t)(M_) * (K_) * 4; \
    } while (0)
    ADD("token_embd.weight", 2, E, V, 8, V, E);
    ADD("output_norm.weight", 1, E, 0, 0, 1, E);
    ADD("per_layer_token_embd.weight", 2, PLE * L, V, 8, V, PLE * L);
    ADD("per_layer_model_proj.weight", 2, E, PLE * L, 0, 1, E * PLE * L);
    ADD("per_layer_proj_norm.weight", 1, PLE, 0, 0, 1, PLE);
    ADD("rope_freqs.weight", 1, HDF / 2, 0, 0, 1, HDF / 2);
    for (int il = 0; il < L; il++) {
        const int HD = il == 0 ? HDS : HDF;
        int qd = H * HD, kd = KVH * HD;
#define LN(fmt) (snprintf(nms[n], sizeof nms[n], fmt, il), nms[n])
        ADD(LN("blk.%d.attn_q.weight"), 2, E, qd, 8, qd, E);
        if (il == 0) {
            ADD(LN("blk.%d.attn_k.weight"), 2, E, kd, 8, kd, E);
            ADD(LN("blk.%d.attn_v.weight"), 2, E, kd, 8, kd, E);
        }
        ADD(LN("blk.%d.attn_output.weight"), 2, qd, E, 8, E, qd);
        ADD(LN("blk.%d.attn_norm.weight"), 1, E, 0, 0, 1, E);
        ADD(LN("blk.%d.post_attention_norm.weight"), 1, E, 0, 0, 1, E);
        ADD(LN("blk.%d.attn_q_norm.weight"), 1, HD, 0, 0, 1, HD);
        if (il == 0) ADD(LN("blk.%d.attn_k_norm.weight"), 1, HD, 0, 0, 1, HD);
        ADD(LN("blk.%d.ffn_norm.weight"), 1, E, 0, 0, 1, E);
        ADD(LN("blk.%d.post_ffw_norm.weight"), 1, E, 0, 0, 1, E);
        ADD(LN("blk.%d.ffn_gate.weight"), 2, E, (int)ff[il], 8, (int)ff[il], E);
        ADD(LN("blk.%d.ffn_up.weight"), 2, E, (int)ff[il], 8, (int)ff[il], E);
        ADD(LN("blk.%d.ffn_down.weight"), 2, (int)ff[il], E, 8, E, (int)ff[il]);
        ADD(LN("blk.%d.inp_gate.weight"), 2, E, PLE, 0, 1, E * PLE);
        ADD(LN("blk.%d.proj.weight"), 2, PLE, E, 0, 1, PLE * E);
        ADD(LN("blk.%d.post_norm.weight"), 1, E, 0, 0, 1, E);
        ADD(LN("blk.%d.layer_output_scale.weight"), 1, 1, 0, 0, 1, 1);
#undef LN
    }
#undef ADD

    size_t cur = 0;
    for (int i = 0; i < n; i++) { t[i].off = cur; cur = align32(cur + t[i].bytes); }

    const char *toks[32] = { "<pad>", "<eos>", "<bos>", "<unk>" };
    for (int i = 4; i < 32; i++) toks[i] = "x";

    fwrite("GGUF", 1, 4, f);
    w4(f, 3);
    w8(f, (uint64_t)n);
    w8(f, 20);
    wkv_str(f, "general.architecture", "gemma4");
    wkv_u32(f, "gemma4.embedding_length", E);
    wkv_u32(f, "gemma4.block_count", L);
    wkv_u32(f, "gemma4.attention.head_count", H);
    wkv_u32(f, "gemma4.attention.head_count_kv", KVH);
    wkv_u32(f, "gemma4.attention.key_length", HDF);
    wkv_u32(f, "gemma4.attention.key_length_swa", HDS);
    wkv_u32(f, "gemma4.rope.dimension_count", HDF);
    wkv_u32(f, "gemma4.rope.dimension_count_swa", HDS);
    wkv_u32(f, "gemma4.attention.sliding_window", 512);
    wkv_u32(f, "gemma4.embedding_length_per_layer_input", PLE);
    wkv_u32(f, "gemma4.attention.shared_kv_layers", 1);
    wkv_u32(f, "gemma4.context_length", 8192);
    wkv_f32(f, "gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    wkv_f32(f, "gemma4.rope.freq_base", 1000000.0f);
    wkv_f32(f, "gemma4.rope.freq_base_swa", 10000.0f);
    wkv_f32(f, "gemma4.final_logit_softcapping", 30.0f);
    wkv_arr_u32(f, "gemma4.feed_forward_length", ff, 2);
    wkv_arr_bool(f, "gemma4.attention.sliding_window_pattern", pat, 2);
    wkv_arr_str(f, "tokenizer.ggml.tokens", toks, V);

    for (int i = 0; i < n; i++) {
        wstr(f, t[i].name);
        w4(f, (uint32_t)t[i].nd);
        for (int d = 0; d < t[i].nd; d++) w8(f, t[i].dims[d]);
        w4(f, t[i].type);
        w8(f, (uint64_t)t[i].off);
    }
    long hdr = ftell(f);
    int pad = (int)(align32((size_t)hdr) - (size_t)hdr);
    for (int i = 0; i < pad; i++) fputc(0, f);
    long dstart = ftell(f);
    for (int i = 0; i < n; i++) {
        while (ftell(f) < dstart + (long)t[i].off) fputc(0, f);
        if (t[i].type == 8) write_q8(f, (int)t[i].dims[1], (int)t[i].dims[0], 1.0f);
        else if (t[i].type == 0) {
            size_t cnt = t[i].bytes / 4;
            if (strstr(t[i].name, "layer_output_scale")) write_f32(f, cnt, 0.5f);
            else if (strstr(t[i].name, "rope_freqs")) {
                for (size_t k = 0; k < cnt; k++) { float v = k < 2 ? 1.0f : 1e30f; fwrite(&v, 4, 1, f); }
            } else write_f32(f, cnt, 1.0f);
        } else write_f32(f, t[i].bytes / 4, 1.0f);
    }
    fclose(f);

    if (gemma4_is_model(path) != 1) { printf("FAIL is_model\n"); fails++; }

    {
        KeplerConfig c;
        kc_defaults(&c);
        KcPlan pl;
        int pr = kc_plan_meta(path, &c, &pl);
        if (pr) { printf("FAIL planner read\n"); fails++; }
        else {
            #define CK(cond, msg) do { if (!(cond)) { printf("FAIL %s\n", msg); fails++; } else printf("PASS %s\n", msg); } while (0)
            CK(pl.supported && pl.cpu_only && !strcmp(pl.arch, "gemma4"),
               "planner marks gemma4 supported cpu-only");
            CK(pl.n_layer_full == 1 && pl.n_layer_recr == 1,
               "planner splits sliding/full layers");
            CK(pl.kv_bytes == 8ULL * HDS * (unsigned long long)c.ctx,
               "planner KV counts only owned f32 layer");
            CK(pl.n_ff == 64, "planner keeps max per-layer FFN width");
            #undef CK
        }
    }

    Gm4Model m;
    if (gemma4_load(&m, path)) {
        printf("FAIL gemma4_load\n");
        fails++;
        unlink(path);
        return 1;
    }
    Gm4Hparams *hp = &m.hp;
#define CK(cond, msg) do { if (!(cond)) { printf("FAIL %s\n", msg); fails++; } else printf("PASS %s\n", msg); } while (0)
    CK(hp->n_layer == L && hp->n_embd == E && hp->n_vocab == V, "hparams/dims");
    CK(hp->n_kv_from_start == 1 && hp->n_kv_shared == 1, "K/V sharing split");
    CK(m.layers[0].is_swa && m.layers[0].has_kv && m.layers[0].head_dim == HDS, "layer 0 sliding, owns K/V");
    CK(!m.layers[1].is_swa && !m.layers[1].has_kv && m.layers[1].kv_source == 0, "layer 1 full, reads layer 0 K/V");
    CK(m.layers[0].n_ff == 32 && m.layers[1].n_ff == 64, "per-layer FFN widths");
    CK(m.layers[0].wq.M == H * HDS && m.layers[1].wq.M == H * HDF, "q projection shapes");
    CK(m.layers[1].wk.raw == NULL && m.layers[1].wv.raw == NULL, "shared K/V matrices skipped");
    CK(m.layers[0].has_out_scale && m.layers[0].out_scale == 0.5f, "layer output scale");
    CK(m.rope_freqs && m.rope_freqs[0] == 1.0f && m.rope_freqs[2] == 1e30f, "RoPE clamp table");
    CK(m.ple_tok_embd.K == PLE * L && m.ple_tok_embd.M == V, "PLE token table shape");
    CK(m.ple_model_proj.M == PLE * L && m.ple_model_proj.K == E, "PLE projection shape");

    float row[E];
    gemma4_embed_row(&m, 1, row);
    int ok = row[0] > 0.5f && row[E - 1] > 0.5f;
    CK(ok, "token embedding row dequantizes");
    float prow[PLE * L];
    gemma4_ple_row(&m, 1, prow);
    CK(prow[0] > 0.5f && prow[PLE * L - 1] > 0.5f, "PLE token row dequantizes");

    Gm4State *st = gemma4_state_new(&m, 8);
    CK(st != NULL, "CPU state allocates");
    float *lg = malloc((size_t)V * sizeof(float));
    int rc0 = gemma4_forward(&m, st, 1, 0, lg);
    int finite = 1;
    for (int i = 0; i < V; i++)
        if (!isfinite(lg[i]) || fabsf(lg[i]) > 30.0001f) finite = 0;
    CK(rc0 == 0 && finite, "CPU forward produces bounded logits");
    int rc1 = gemma4_forward(&m, st, 2, 1, lg);
    finite = 1;
    for (int i = 0; i < V; i++)
        if (!isfinite(lg[i]) || fabsf(lg[i]) > 30.0001f) finite = 0;
    CK(rc1 == 0 && finite, "CPU forward at position 1 with shared K/V");
    gemma4_state_reset(st);
    CK(gemma4_forward(&m, st, 1, 0, NULL) == 0, "forward without logits");
    CK(gemma4_forward(&m, st, 1, 8, lg) != 0, "position past cache rejected");

    // Supplied raw embeddings (image rows) bypass the sqrt(n_embd) token
    // scaling and take their PLE rows from token 0.
    float emb[E];
    for (int i = 0; i < E; i++) emb[i] = 0.25f + 0.01f * (float)i;
    float *lg2 = malloc((size_t)V * sizeof(float));
    gemma4_state_reset(st);
    finite = 1;
    int rc_e = gemma4_forward_embd(&m, st, emb, 0, lg);
    for (int i = 0; i < V; i++)
        if (!isfinite(lg[i]) || fabsf(lg[i]) > 30.0001f) finite = 0;
    CK(rc_e == 0 && finite, "raw embedding forward produces bounded logits");
    gemma4_state_reset(st);
    CK(gemma4_forward_embd(&m, st, emb, 0, lg2) == 0 &&
       !memcmp(lg, lg2, (size_t)V * sizeof(float)),
       "raw embedding forward is repeatable after reset");
    CK(gemma4_forward_embd(&m, st, NULL, 0, lg) != 0,
       "raw embedding forward rejects NULL");
    CK(gemma4_forward_embd(&m, st, emb, 8, lg) != 0,
       "raw embedding forward rejects position past cache");
    free(lg2);
    free(lg);
    gemma4_state_free(st);
#undef CK

    gemma4_free(&m);
    unlink(path);
    printf(fails ? "test_gemma4: FAIL (%d)\n" : "test_gemma4: ok\n", fails);
    return fails ? 1 : 0;
}
