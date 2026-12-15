// test_untied.c — a minimal synthetic GGUF with a distinct output.weight.
//
// The real 0.8B model is tied, so the loader branch that picks an untied LM
// head (Qwen3.8-27B and larger) had no test. This file writes a 1-layer,
// full-attention qwen35 GGUF to /tmp with token_embd = 1.0 and output = 2.0,
// loads it and checks that:
//   - has_output is set and qw_head_matrix() returns output.weight;
//   - the two matrices are distinct and dequantize to the values written.
//
// Everything is CPU-only and needs no model file. Run: ./tests/test_untied
#include "model.h"
#include "forward.h"
#include "qfmt.h"
#include "gpu.h"
#include "gpu_model.h"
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

static uint16_t f16(float v) {
    // The test only uses 1.0 and 2.0, which are exact in fp16.
    if (v == 1.0f) return 0x3c00;
    if (v == 2.0f) return 0x4000;
    return 0;
}

// Q8_0 row-major [M][K]: per 32 values a fp16 scale and 32 int8 quants.
static void write_q8(FILE *f, const T *t, int M, int K, float val) {
    uint16_t d = f16(val);
    int nb = K / 32;
    for (int r = 0; r < M; r++)
        for (int b = 0; b < nb; b++) {
            fwrite(&d, 2, 1, f);
            uint8_t q[32]; memset(q, 1, sizeof q);   // 1 * scale
            fwrite(q, 1, 32, f);
        }
    (void)t;
}

static void write_f32(FILE *f, size_t n, float val) {
    for (size_t i = 0; i < n; i++) fwrite(&val, 4, 1, f);
}

static size_t align32(size_t n) { return (n + 31) & ~(size_t)31; }

static void check_cpu_attention_gate(QwModel *m) {
    QwHparams *hp = &m->hp;
    const int H = hp->n_head, KVH = hp->n_head_kv, D = hp->head_dim;
    const int n = H * D;
    float *qg = calloc((size_t)2 * n, 4);
    float *gate = calloc((size_t)n, 4);
    float *kk = calloc((size_t)KVH * D, 4), *vv = calloc((size_t)KVH * D, 4);
    for (int i = 0; i < n; i++) {
        qg[i] = 0.05f * (float)((i * 7) % 11 - 5) + 0.01f;
        gate[i] = 0.4f * (float)((i * 5) % 9 - 4);
        qg[n + i] = gate[i];
    }
    for (int i = 0; i < KVH * D; i++) {
        kk[i] = 0.03f * (float)((i * 3) % 7 - 3);
        vv[i] = 1.0f + 0.01f * (float)(i % 13);
    }
    QwState *st = qw_state_new(m, 2);
    float *out_sig = calloc((size_t)n, 4), *out_sw = calloc((size_t)n, 4);
    hp->output_gate_type = QW_GATE_SIGMOID;
    qw_attn_decode(m, st, 0, 0, qg, kk, vv, out_sig);
    hp->output_gate_type = QW_GATE_SWISH;
    qw_attn_decode(m, st, 0, 0, qg, kk, vv, out_sw);
    float maxv = 0;
    for (int i = 0; i < n; i++) if (fabsf(out_sig[i]) > maxv) maxv = fabsf(out_sig[i]);
    int ok = maxv > 1e-4f;
    float maxerr = 0;
    for (int i = 0; i < n; i++) {
        float exp_sw = out_sig[i] * gate[i];
        float err = fabsf(out_sw[i] - exp_sw);
        float rel = err / (1.0f + fabsf(exp_sw));
        if (rel > maxerr) maxerr = rel;
        if (rel > 1e-3f) ok = 0;
    }
    printf("  %s CPU attention gate: sigmoid*n_gate == swish (maxrel=%.2e)\n",
           ok ? "PASS" : "FAIL", maxerr);
    if (!ok) fails++;
    free(qg); free(gate); free(kk); free(vv);
    free(out_sig); free(out_sw);
    qw_state_free(st, m);
}

static void check_model(const char *gate, int expect_gate, int expect_fail) {
    char path[] = "/tmp/kllm_untied_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) { perror("mkstemp"); fails++; return; }
    FILE *f = fdopen(fd, "wb");
    if (!f) { perror("fdopen"); fails++; return; }

    const int E = 32, F = 64, V = 8, HD = 32, NH = 1, NKV = 1;
    const int QD = NH * HD * 2, KD = NKV * HD;

    T t[32]; int n = 0;
#define ADD_T(name_, nd_, d0, d1, type_, M_, K_) do { \
        T *x = &t[n++]; x->name = name_; x->nd = nd_; x->dims[0] = d0; \
        if (nd_ > 1) { x->dims[1] = d1; } x->type = type_; \
        x->bytes = type_ == 8 ? (size_t)(M_) * ((K_) / 32) * 34 : (size_t)(M_) * (K_) * 4; \
    } while (0)
    ADD_T("token_embd.weight",           2, E,  V, 8, V, E);
    ADD_T("output.weight",               2, E,  V, 8, V, E);
    ADD_T("output_norm.weight",          1, E, 0, 0, 1, E);
    ADD_T("blk.0.attn_norm.weight",      1, E, 0, 0, 1, E);
    ADD_T("blk.0.post_attention_norm.weight", 1, E, 0, 0, 1, E);
    ADD_T("blk.0.attn_q.weight",         2, E, QD, 8, QD, E);
    ADD_T("blk.0.attn_k.weight",         2, E, KD, 8, KD, E);
    ADD_T("blk.0.attn_v.weight",         2, E, KD, 8, KD, E);
    ADD_T("blk.0.attn_output.weight",    2, KD, E, 8, E, KD);
    ADD_T("blk.0.attn_q_norm.weight",    1, HD, 0, 0, 1, HD);
    ADD_T("blk.0.attn_k_norm.weight",    1, HD, 0, 0, 1, HD);
    ADD_T("blk.0.ffn_gate.weight",       2, E, F, 8, F, E);
    ADD_T("blk.0.ffn_up.weight",         2, E, F, 8, F, E);
    ADD_T("blk.0.ffn_down.weight",       2, F, E, 8, E, F);
#undef ADD_T

    // Offsets are relative to the 32-byte aligned start of the data section.
    size_t cur = 0;
    for (int i = 0; i < n; i++) { t[i].off = cur; cur = align32(cur + t[i].bytes); }

    // ---- header ----
    fwrite("GGUF", 1, 4, f);
    w4(f, 3);
    w8(f, (uint64_t)n);
    w8(f, gate ? 17 : 16);                       // kv count
    wkv_str(f, "general.architecture", "qwen35");
    wkv_u32(f, "qwen35.embedding_length", E);
    wkv_u32(f, "qwen35.block_count", 1);
    wkv_u32(f, "qwen35.feed_forward_length", F);
    wkv_u32(f, "qwen35.attention.head_count", NH);
    wkv_u32(f, "qwen35.attention.head_count_kv", NKV);
    wkv_u32(f, "qwen35.attention.key_length", HD);
    wkv_u32(f, "qwen35.rope.dimension_count", HD);
    wkv_f32(f, "qwen35.rope.freq_base", 10000.0f);
    wkv_f32(f, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    wkv_u32(f, "qwen35.ssm.conv_kernel", 4);
    wkv_u32(f, "qwen35.ssm.inner_size", E);
    wkv_u32(f, "qwen35.ssm.state_size", 4);
    wkv_u32(f, "qwen35.ssm.time_step_rank", 1);
    wkv_u32(f, "qwen35.ssm.group_count", 1);
    wkv_u32(f, "qwen35.full_attention_interval", 1);   // every layer is attention
    if (gate) wkv_str(f, "qwen35.output_gate_type", gate);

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
        if (!strcmp(t[i].name, "token_embd.weight"))       write_q8(f, &t[i], V, E, 1.0f);
        else if (!strcmp(t[i].name, "output.weight"))      write_q8(f, &t[i], V, E, 2.0f);
        else if (t[i].type == 8)                           write_q8(f, &t[i], (int)t[i].dims[1], (int)t[i].dims[0], 1.0f);
        else                                               write_f32(f, t[i].bytes / 4, 1.0f);
    }
    fclose(f);

    // ---- load and check ----
    QwModel m;
    int lr = qw_load(&m, path);
    if (expect_fail) {
        if (!lr) { printf("  FAIL unknown output_gate_type accepted\n"); fails++; qw_free(&m); }
        else printf("  PASS rejected unknown output_gate_type '%s'\n", gate);
        unlink(path);
        return;
    }
    if (lr) { printf("  FAIL qw_load (gate=%s)\n", gate ? gate : "default"); fails++; unlink(path); return; }
    if (expect_gate >= 0 && m.hp.output_gate_type != expect_gate) {
        printf("  FAIL output_gate_type=%d, expected %d (%s)\n",
               m.hp.output_gate_type, expect_gate, gate ? gate : "default");
        fails++;
    } else {
        printf("  PASS output_gate_type=%d (%s)\n",
               m.hp.output_gate_type, gate ? gate : "default");
    }

    if (!m.has_output) { printf("  FAIL has_output=0 (untied head ignored)\n"); fails++; }
    else printf("  PASS has_output=1\n");

    const QTensor *hm = qw_head_matrix(&m);
    if (hm != &m.output) { printf("  FAIL qw_head_matrix did not pick output.weight\n"); fails++; }
    else printf("  PASS qw_head_matrix -> output.weight\n");

    if (&m.tok_embd == &m.output || m.tok_embd.raw == m.output.raw) {
        printf("  FAIL tok_embd and output alias each other\n"); fails++;
    } else printf("  PASS token_embd and output are distinct\n");

    float a[E], b[E];
    qf_row_f32(&m.tok_embd, 0, a);
    qf_row_f32(&m.output, 0, b);
    int ok = 1;
    for (int i = 0; i < E; i++) {
        if (fabsf(a[i] - 1.0f) > 1e-4f) ok = 0;
        if (fabsf(b[i] - 2.0f) > 1e-4f) ok = 0;
    }
    printf("  %s dequant values (tok=1.0, out=2.0)\n", ok ? "PASS" : "FAIL");
    if (!ok) fails++;

    // The GPU only needs the matrix that acts as the head. For an untied model
    // that is output.weight; token_embd is read row-by-row on the host. Verify
    // the upload path skips it (and budgets for it) instead of burning VRAM.
    if (gpu_init() == 0) {
        QwGpu *g = qw_gpu_new(&m, 64);
        if (!g) {
            printf("  SKIP gpu upload: %s\n", gpu_last_error());
        } else {
            int gok = g->has_output && g->out_head.Mlog > 0 && g->tok_embd.Mlog == 0;
            printf("  %s gpu head=output.weight, token_embd not resident\n",
                   gok ? "PASS" : "FAIL");
            fails += !gok;
            qw_gpu_free(g);
        }
    } else {
        printf("  SKIP gpu upload: no device\n");
    }

    check_cpu_attention_gate(&m);
    qw_free(&m);
    unlink(path);
}

int main(void) {
    check_model(NULL, QW_GATE_SIGMOID, 0);
    check_model("swish", QW_GATE_SWISH, 0);
    check_model("bogus", -1, 1);
    printf("%s\n", fails ? "FAILURES" : "gate + untied head OK");
    return fails ? 1 : 0;
}
