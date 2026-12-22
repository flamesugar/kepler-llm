// test_gpu_paged_forward — paged KV prep kernels and end-to-end GPU forward.
//
// Part 1 checks the paged prep kernels directly against the dense q8 prep
// kernel (packed q8 page rows vs the trusted dense q8 buffers) and against a
// host RMSNorm+RoPE reference for f32 page rows.
// Part 2 loads the live model (argv[1], KLLM_MODEL or the default 0.8B file)
// and compares a dense q8 session with a KLLM_PAGED=1 session over a prompt
// that crosses a page boundary plus 64 greedy decode tokens: identical tokens
// and a recorded logits maxdiff. A paged f32 session is then checked against a
// dense f16 reference model on a shorter continuation. Without a model path or
// KLLM_MODEL only the model-free prep kernel checks run (for make test-fast).
#include "gpu.h"
#include "gpu_ops.h"
#include "gpu_model.h"
#include "kv_pool.h"
#include "kv_fmt.h"
#include "runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static void sync_ok(void) {
    if (gpu_stream_sync()) {
        printf("FAIL gpu_stream_sync: %s\n", gpu_last_error());
        fails++;
    }
}

// ---- synthetic prep kernel checks ---------------------------------------
static float rnd(int i, int seed) {
    return (float)(((i * 37 + seed * 19 + 11) % 101) - 50) * 0.0137f;
}

static float host_rms_norm_rope(float *out, const float *x, const float *w,
                                const float *rope, int pos, int hd, int nrot,
                                float eps) {
    double ss = 0;
    for (int i = 0; i < hd; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / hd) + eps);
    float y[256];
    for (int i = 0; i < hd; i++) y[i] = x[i] * inv * w[i];
    for (int i = 0; i < nrot / 2; i++) {
        float a = y[i], b = y[i + nrot / 2];
        float c = rope[pos * nrot + i];
        float s = rope[pos * nrot + i + nrot / 2];
        out[i] = a * c - b * s;
        out[i + nrot / 2] = a * s + b * c;
    }
    for (int i = nrot; i < hd; i++) out[i] = y[i];
    return inv;
}

static unsigned long long up_dev(const void *src, size_t bytes) {
    unsigned long long d = 0;
    if (gpu_ops_alloc(bytes, &d) || gpu_mem_h2d(d, src, bytes)) {
        printf("FAIL device upload: %s\n", gpu_last_error());
        fails++;
    }
    return d;
}

// Model-free accounting: the plan-aware state size must charge paged rows only
// when the uploaded weights handle actually accepted the paged path. A
// streamed/partial/full-not-ready handle falls back to the dense KV cache.
static int paged_accounting_tests(void) {
    QwModel *m = calloc(1, sizeof *m);
    QwGpu *w = calloc(1, sizeof *w);
    if (!m || !w) { free(m); free(w); return 1; }
    m->hp.n_layer = 2;
    m->hp.n_embd = 32;
    m->hp.n_ff = 64;
    m->hp.n_head = 4;
    m->hp.n_head_kv = 2;
    m->hp.head_dim = 8;
    m->hp.n_vocab = 100;
    w->n_layer = 2;
    w->il0 = 0;
    w->il1 = 2;
    w->full_ready = 1;
    w->kv_ktype = KV_Q8;
    w->kv_vtype = KV_Q8;

    const int ctx = 65;   // crosses a 64-token page boundary on purpose
    unsetenv("KLLM_KV_DCHUNK");   // exercise the default decode chunk (32)
    setenv("KLLM_PAGED", "1", 1);
    unsetenv("KLLM_PAGED_F32");
    size_t paged = qw_gpu_state_plan_bytes(m, w, 0, 2, ctx);
    unsetenv("KLLM_PAGED");
    size_t dense = qw_gpu_state_plan_bytes(m, w, 0, 2, ctx);
    setenv("KLLM_PAGED", "1", 1);
    check(paged != dense, "paged and dense state accounting differ for q8/q8");
    const size_t nkv = (size_t)m->hp.n_head_kv, hd = (size_t)m->hp.head_dim;
    const size_t rows = (size_t)ctx * nkv;
    const size_t row = (nkv * 4 + nkv * hd + 3) & ~(size_t)3;
    // Split-KV decode chunks (default 32) outnumber the 128-token prefill
    // chunks at ctx=65, so the partial/max scratch is sized for 3 chunks.
    const size_t nch = (size_t)((ctx + 31) / 32);
    const size_t dense_layer = rows * hd * 2 + rows * 4 * 2 +
                               nch * (size_t)m->hp.n_head * hd * 4 +
                               nch * (size_t)m->hp.n_head * 2 * 4;
    const size_t paged_layer = 2 * (size_t)((ctx + 63) / 64) * 64 * row +
                               2 * (size_t)((ctx + 63) / 64) * 4;
    check(paged - dense == 2 * (paged_layer - dense_layer),
          "paged state accounting replaces only the dense KV rows");
    check(qw_gpu_state_plan_bytes(m, w, 0, 2, ctx) == paged,
          "full resident q8/q8 handle uses paged accounting");

    w->streamed = 1;
    check(qw_gpu_state_plan_bytes(m, w, 0, 2, ctx) == dense,
          "streamed handle accounting falls back to dense KV");
    w->streamed = 0;
    w->full_ready = 0;
    check(qw_gpu_state_plan_bytes(m, w, 0, 2, ctx) == dense,
          "not-fully-resident handle accounting falls back to dense KV");
    w->full_ready = 1;

    int il0 = w->il0, il1 = w->il1;
    w->il0 = 1;
    w->il1 = 2;
    unsetenv("KLLM_PAGED");
    size_t partial_dense = qw_gpu_state_plan_bytes(m, w, 1, 2, ctx);
    setenv("KLLM_PAGED", "1", 1);
    check(qw_gpu_state_plan_bytes(m, w, 1, 2, ctx) == partial_dense,
          "partial-range handle accounting stays dense");
    w->il0 = il0;
    w->il1 = il1;

    w->kv_ktype = KV_Q6;   // q6 K + q8 V must stay on the dense cache
    unsetenv("KLLM_PAGED");
    size_t q6_dense = qw_gpu_state_plan_bytes(m, w, 0, 2, ctx);
    setenv("KLLM_PAGED", "1", 1);
    check(qw_gpu_state_plan_bytes(m, w, 0, 2, ctx) == q6_dense,
          "q6/q8 handle accounting stays dense despite KLLM_PAGED=1");

    w->kv_ktype = KV_Q8;
    w->kv_vtype = KV_F16;
    unsetenv("KLLM_PAGED");
    size_t f16_dense = qw_gpu_state_plan_bytes(m, w, 0, 2, ctx);
    setenv("KLLM_PAGED", "1", 1);
    check(qw_gpu_state_plan_bytes(m, w, 0, 2, ctx) == f16_dense,
          "q8/f16 handle accounting stays dense despite KLLM_PAGED=1");

    unsetenv("KLLM_PAGED");
    free(m);
    free(w);
    return 0;
}

static int prep_kernel_tests(void) {
    const int H = 4, KVH = 2, HD = 8, NROT = 4, BPB = 4, MAXT = 16;
    const int KVT = KVH * HD;
    const float EPS = 1e-5f;
    const int rowf32 = KVH * HD;
    const int rowq8 = ((KVH * 4 + KVH * HD + 3) / 4) * 4;
    const size_t page_f32 = (size_t)BPB * rowf32 * 4;
    const size_t page_q8 = (size_t)BPB * rowq8;

    float *q0 = calloc((size_t)H * 2 * HD, sizeof(float));
    float *k0 = calloc((size_t)KVT, sizeof(float));
    float *v0 = calloc((size_t)KVT, sizeof(float));
    float *qw = calloc((size_t)HD, sizeof(float));
    float *kw = calloc((size_t)HD, sizeof(float));
    float *rope = calloc((size_t)MAXT * NROT, sizeof(float));
    for (int i = 0; i < H * 2 * HD; i++) q0[i] = rnd(i, 1);
    for (int i = 0; i < KVT; i++) { k0[i] = rnd(i, 3); v0[i] = rnd(i, 5); }
    for (int i = 0; i < HD; i++) { qw[i] = 0.8f + rnd(i, 7) * 0.1f;
                                   kw[i] = 0.9f + rnd(i, 9) * 0.1f; }
    for (int t = 0; t < MAXT; t++)
        for (int i = 0; i < NROT; i++) rope[t * NROT + i] = rnd(t * 13 + i, 11);

    unsigned long long d_q = up_dev(q0, (size_t)H * 2 * HD * 4);
    unsigned long long d_k = up_dev(k0, (size_t)KVT * 4);
    unsigned long long d_v = up_dev(v0, (size_t)KVT * 4);
    unsigned long long d_qw = up_dev(qw, (size_t)HD * 4);
    unsigned long long d_kw = up_dev(kw, (size_t)HD * 4);
    unsigned long long d_rope = up_dev(rope, (size_t)MAXT * NROT * 4);

    const int maxb = (MAXT + BPB - 1) / BPB;
    KvPool *kp = kv_pool_new_gpu(BPB, maxb, (size_t)rowf32 * 4);
    KvPool *vp = kv_pool_new_gpu(BPB, maxb, (size_t)rowf32 * 4);
    KvSeq *ks = kv_seq_new(kp), *vs = kv_seq_new(vp);
    if (!kp || !vp || !ks || !vs ||
        kv_seq_set_len(ks, MAXT) || kv_seq_set_len(vs, MAXT)) {
        printf("FAIL synthetic f32 pools\n");
        fails++;
        return 1;
    }
    unsigned long long dkt = 0, dvt = 0;
    if (gpu_ops_alloc((size_t)maxb * 4, &dkt) ||
        gpu_ops_alloc((size_t)maxb * 4, &dvt) ||
        kv_seq_upload_table(ks, dkt, maxb) ||
        kv_seq_upload_table(vs, dvt, maxb)) {
        printf("FAIL synthetic tables\n");
        fails++;
        return 1;
    }

    // ---- f32 page rows vs host RMSNorm+RoPE reference -------------------
    int pos_list[] = { 0, 3, 4, 15 };
    float *qout = calloc((size_t)H * 2 * HD, sizeof(float));
    float *rowk = calloc((size_t)rowf32, sizeof(float));
    float *rowv = calloc((size_t)rowf32, sizeof(float));
    float *qref = calloc((size_t)H * 2 * HD, sizeof(float));
    float *kref = calloc((size_t)KVT, sizeof(float));
    float maxdiff_q = 0, maxdiff_kv = 0;
    for (size_t pi = 0; pi < sizeof pos_list / sizeof pos_list[0]; pi++) {
        int pos = pos_list[pi];
        unsigned int upos = (unsigned)pos;
        unsigned long long dpos = up_dev(&upos, 4);
        if (gpu_mem_h2d(d_q, q0, (size_t)H * 2 * HD * 4)) fails++;
        if (gpu_ops_attn_prep_paged_f32(d_q, d_k, d_v,
                                        kv_pool_device_base(kp),
                                        kv_pool_device_base(vp),
                                        dkt, dvt, d_qw, d_kw, d_rope, dpos, 0,
                                        0, 0, 0, HD, NROT, H, KVH, BPB,
                                        1, maxb,
                                        page_f32, page_f32, (unsigned long long)rowf32 * 4,
                                        0, 0, 0, EPS)) {
            printf("FAIL f32 paged prep launch: %s\n", gpu_last_error());
            fails++;
        }
        sync_ok();
        gpu_mem_d2h(qout, d_q, (size_t)H * 2 * HD * 4);
        memcpy(qref, q0, (size_t)H * 2 * HD * 4);
        for (int h = 0; h < H; h++)
            host_rms_norm_rope(qref + h * 2 * HD, q0 + h * 2 * HD, qw,
                               rope, pos, HD, NROT, EPS);
        for (int i = 0; i < H * 2 * HD; i++) {
            // gate half must stay untouched
            if ((i % (2 * HD)) >= HD) {
                if (qout[i] != q0[i] && fabsf(qout[i] - q0[i]) > maxdiff_q)
                    maxdiff_q = fabsf(qout[i] - q0[i]);
                continue;
            }
            float d = fabsf(qout[i] - qref[i]);
            if (d > maxdiff_q) maxdiff_q = d;
        }
        for (int kvh = 0; kvh < KVH; kvh++)
            host_rms_norm_rope(kref + kvh * HD, k0 + kvh * HD, kw, rope,
                               pos, HD, NROT, EPS);
        int page = pos / BPB, off = pos % BPB;
        int pid = kv_seq_blocks(ks)[page];
        gpu_mem_d2h(rowk, kv_pool_block_device(kp, pid) +
                    (unsigned long long)off * rowf32 * 4,
                    (size_t)rowf32 * 4);
        pid = kv_seq_blocks(vs)[page];
        gpu_mem_d2h(rowv, kv_pool_block_device(vp, pid) +
                    (unsigned long long)off * rowf32 * 4,
                    (size_t)rowf32 * 4);
        for (int i = 0; i < KVT; i++) {
            float d = fabsf(rowk[i] - kref[i]);
            if (d > maxdiff_kv) maxdiff_kv = d;
            d = fabsf(rowv[i] - v0[i]);
            if (d > maxdiff_kv) maxdiff_kv = d;
        }
        gpu_ops_free(dpos);
    }
    printf("     f32 prep maxdiff q=%.3g kv=%.3g\n", maxdiff_q, maxdiff_kv);
    check(maxdiff_q < 1e-5f && maxdiff_kv < 1e-5f,
          "paged f32 prep matches host RMSNorm+RoPE and page-row layout");

    // ---- packed q8 page rows vs dense q8 prep layout --------------------
    kv_seq_free(ks); kv_seq_free(vs);
    kv_pool_free(kp); kv_pool_free(vp);
    gpu_ops_free(dkt); gpu_ops_free(dvt);
    kp = kv_pool_new_gpu(BPB, maxb, (size_t)rowq8);
    vp = kv_pool_new_gpu(BPB, maxb, (size_t)rowq8);
    ks = kv_seq_new(kp); vs = kv_seq_new(vp);
    if (!kp || !vp || !ks || !vs ||
        kv_seq_set_len(ks, MAXT) || kv_seq_set_len(vs, MAXT) ||
        gpu_ops_alloc((size_t)maxb * 4, &dkt) ||
        gpu_ops_alloc((size_t)maxb * 4, &dvt) ||
        kv_seq_upload_table(ks, dkt, maxb) ||
        kv_seq_upload_table(vs, dvt, maxb)) {
        printf("FAIL synthetic q8 pools\n");
        fails++;
        return 1;
    }
    unsigned long long d_q2 = up_dev(q0, (size_t)H * 2 * HD * 4);
    unsigned long long d_k2 = up_dev(k0, (size_t)KVT * 4);
    unsigned long long d_v2 = up_dev(v0, (size_t)KVT * 4);
    unsigned long long d_kc, d_ks, d_vc, d_vs;
    gpu_ops_alloc((size_t)MAXT * KVT, &d_kc);
    gpu_ops_alloc((size_t)MAXT * KVH * 4, &d_ks);
    gpu_ops_alloc((size_t)MAXT * KVT, &d_vc);
    gpu_ops_alloc((size_t)MAXT * KVH * 4, &d_vs);
    unsigned char *dense_k = calloc((size_t)MAXT * KVT, 1);
    unsigned char *dense_v = calloc((size_t)MAXT * KVT, 1);
    float *dense_ks = calloc((size_t)MAXT * KVH, sizeof(float));
    float *dense_vs = calloc((size_t)MAXT * KVH, sizeof(float));
    unsigned char *pg = calloc((size_t)rowq8, 1);
    float *pq = calloc((size_t)H * 2 * HD, sizeof(float));
    float *dq = calloc((size_t)H * 2 * HD, sizeof(float));

    int q8_bad = 0;
    for (size_t pi = 0; pi < sizeof pos_list / sizeof pos_list[0]; pi++) {
        int pos = pos_list[pi];
        unsigned int upos = (unsigned)pos;
        unsigned long long dpos = up_dev(&upos, 4);
        gpu_mem_h2d(d_q, q0, (size_t)H * 2 * HD * 4);
        gpu_mem_h2d(d_q2, q0, (size_t)H * 2 * HD * 4);
        gpu_mem_h2d(d_k, k0, (size_t)KVT * 4);
        gpu_mem_h2d(d_k2, k0, (size_t)KVT * 4);
        gpu_mem_h2d(d_v, v0, (size_t)KVT * 4);
        gpu_mem_h2d(d_v2, v0, (size_t)KVT * 4);
        if (gpu_ops_attn_prep_paged_q8(d_q, d_k, d_v,
                                       kv_pool_device_base(kp),
                                       kv_pool_device_base(vp),
                                       dkt, dvt, d_qw, d_kw, d_rope, dpos, 0,
                                       0, 0, 0, HD, NROT, H, KVH, BPB,
                                       1, maxb,
                                       page_q8, page_q8, (unsigned long long)rowq8,
                                       0, 0, 0, EPS) ||
            gpu_ops_attn_prep_q8_mrope(d_q2, d_k2, d_v2, d_kc, d_ks, d_vc, d_vs,
                                       d_qw, d_kw, d_rope, dpos, 0, 0, 0, 0,
                                       HD, NROT, H, KVH, KV_Q8, KV_Q8, EPS)) {
            printf("FAIL q8 prep launch: %s\n", gpu_last_error());
            fails++;
            q8_bad = 1;
            gpu_ops_free(dpos);
            break;
        }
        sync_ok();
        gpu_mem_d2h(pq, d_q, (size_t)H * 2 * HD * 4);
        gpu_mem_d2h(dq, d_q2, (size_t)H * 2 * HD * 4);
        for (int i = 0; i < H * 2 * HD; i++) {
            int gate = (i % (2 * HD)) >= HD;
            if (gate) {
                if (fabsf(pq[i] - q0[i]) > 1e-5f) q8_bad = 1;
            } else if (fabsf(pq[i] - dq[i]) > 1e-5f) q8_bad = 1;
        }
        gpu_mem_d2h(dense_k, d_kc, (size_t)MAXT * KVT);
        gpu_mem_d2h(dense_v, d_vc, (size_t)MAXT * KVT);
        gpu_mem_d2h(dense_ks, d_ks, (size_t)MAXT * KVH * 4);
        gpu_mem_d2h(dense_vs, d_vs, (size_t)MAXT * KVH * 4);
        int page = pos / BPB, off = pos % BPB;
        for (int isv = 0; isv < 2; isv++) {
            KvPool *pool = isv ? vp : kp;
            KvSeq *seq = isv ? vs : ks;
            const unsigned char *dval = isv ? dense_v : dense_k;
            const float *dscale = isv ? dense_vs : dense_ks;
            int pid = kv_seq_blocks(seq)[page];
            gpu_mem_d2h(pg, kv_pool_block_device(pool, pid) +
                        (unsigned long long)off * rowq8, (size_t)rowq8);
            for (int kvh = 0; kvh < KVH; kvh++) {
                float sc;
                memcpy(&sc, pg + (size_t)kvh * 4, 4);
                if (memcmp(&sc, &dscale[pos * KVH + kvh], 4) != 0) q8_bad = 1;
                for (int d = 0; d < HD; d++) {
                    signed char a = (signed char)pg[KVH * 4 + kvh * HD + d];
                    signed char b = (signed char)dval[(pos * KVH + kvh) * HD + d];
                    if (a != b) q8_bad = 1;
                }
            }
        }
        gpu_ops_free(dpos);
    }
    check(!q8_bad, "paged q8 prep matches dense q8 prep scales/int8 and Q");

    free(dense_k); free(dense_v); free(dense_ks); free(dense_vs);
    free(pg); free(pq); free(dq);
    free(q0); free(k0); free(v0); free(qw); free(kw); free(rope);
    free(qout); free(rowk); free(rowv); free(qref); free(kref);
    kv_seq_free(ks); kv_seq_free(vs); kv_pool_free(kp); kv_pool_free(vp);
    gpu_ops_free(dkt); gpu_ops_free(dvt);
    gpu_ops_free(d_q); gpu_ops_free(d_k); gpu_ops_free(d_v);
    gpu_ops_free(d_q2); gpu_ops_free(d_k2); gpu_ops_free(d_v2);
    gpu_ops_free(d_qw); gpu_ops_free(d_kw); gpu_ops_free(d_rope);
    gpu_ops_free(d_kc); gpu_ops_free(d_ks); gpu_ops_free(d_vc); gpu_ops_free(d_vs);
    return 0;
}

// ---- live model comparison ----------------------------------------------
static int make_prompt(Runtime *rt, const char *text, int **ids_out, int *n_out) {
    int cap = 1024;
    int *ids = malloc((size_t)cap * sizeof *ids);
    if (!ids) return -1;
    int n = rt_encode(rt, text, ids, cap);
    if (n <= 0) { free(ids); return -1; }
    *ids_out = ids; *n_out = n;
    return 0;
}

// Prefill `text` and run `steps` greedy tokens; logits are returned flattened
// row-major [steps][vocab] for the logits at each step before feeding the
// chosen token, and tokens_out receives the chosen ids.
static int run_session(const char *path, const char *text, int steps,
                       int *tokens_out, float **logits_out, int *vocab_out) {
    RtModel *m = rt_model_load(path, 512);
    if (!m) {
        printf("FAIL load: %s\n", rt_last_error());
        return -1;
    }
    printf("     backend: %s\n", rt_model_gpu_active(m) ? "gpu/hybrid" : "cpu");
    Runtime *rt = rt_session_new_ctx(m, 512);
    if (!rt) { printf("FAIL session: %s\n", rt_last_error()); rt_model_free(m); return -1; }
    int *ids = NULL, n = 0;
    if (make_prompt(rt, text, &ids, &n) || rt_prefill(rt, ids, n)) {
        printf("FAIL prefill (%d ids): %s\n", n, rt_last_error());
        free(ids); rt_session_free(rt); rt_model_free(m);
        return -1;
    }
    free(ids);
    if (n <= 64) {
        printf("FAIL prompt too short for a page-boundary test (%d tokens)\n", n);
        rt_session_free(rt); rt_model_free(m);
        return -1;
    }
    int V = rt_n_vocab(rt);
    float *lg = malloc((size_t)steps * V * 4);
    if (!lg) { rt_session_free(rt); rt_model_free(m); return -1; }
    int rc = 0;
    for (int i = 0; i < steps; i++) {
        const float *l = rt_logits(rt);
        if (!l) { rc = -1; break; }
        memcpy(lg + (size_t)i * V, l, (size_t)V * 4);
        int tok = rt_greedy(rt);
        if (tok < 0) { rc = -1; break; }
        tokens_out[i] = tok;
        if (rt_feed(rt, tok)) { rc = -1; break; }
    }
    rt_session_free(rt);
    rt_model_free(m);
    if (rc) { free(lg); return -1; }
    *logits_out = lg;
    *vocab_out = V;
    return 0;
}

static int live_tests(const char *model) {
    if (access(model, R_OK) != 0) {
        printf("  SKIP live model not found: %s\n", model);
        return 0;
    }
    // A prompt longer than one 64-token page: repeat a short sentence.
    char prompt[4096];
    prompt[0] = 0;
    for (int i = 0; i < 10; i++)
        strncat(prompt, "The quick brown fox jumps over the lazy dog. ",
                sizeof prompt - strlen(prompt) - 1);
    const int steps = 64;

    // Dense q8 session.
    unsetenv("KLLM_PAGED"); unsetenv("KLLM_PAGED_F32");
    unsetenv("KLLM_KV_K"); unsetenv("KLLM_KV_V");
    int *tok_d = calloc((size_t)steps, sizeof(int));
    int *tok_p = calloc((size_t)steps, sizeof(int));
    float *lg_d = NULL, *lg_p = NULL;
    int Vd = 0, Vp = 0;
    int rd = run_session(model, prompt, steps, tok_d, &lg_d, &Vd);
    if (rd) { fails++; free(tok_d); free(tok_p); return -1; }

    // Paged q8 session (same weights/config, paged KV).
    setenv("KLLM_PAGED", "1", 1);
    unsetenv("KLLM_PAGED_F32");
    int rp = run_session(model, prompt, steps, tok_p, &lg_p, &Vp);
    unsetenv("KLLM_PAGED");
    if (rp) { fails++; free(tok_d); free(tok_p); free(lg_d); return -1; }

    check(Vd == Vp, "dense and paged sessions have the same vocabulary");
    int same = 1;
    if (Vd != Vp) same = 0;
    for (int i = 0; i < steps && same; i++)
        if (tok_d[i] != tok_p[i]) same = 0;
    check(same, "dense q8 and paged q8 emit identical greedy tokens over 64 steps");
    double maxdiff = 0;
    if (Vd == Vp) {
        for (size_t i = 0; i < (size_t)steps * (size_t)Vd; i++) {
            double d = fabs((double)lg_d[i] - (double)lg_p[i]);
            if (d > maxdiff) maxdiff = d;
        }
    }
    printf("     dense q8 vs paged q8 logits maxdiff over %d steps = %.4g\n",
           steps, maxdiff);
    check(Vd == Vp && maxdiff < 5e-2,
          "dense q8 and paged q8 logits match within tolerance");
    free(lg_d); free(lg_p); free(tok_d); free(tok_p);

    // Paged f32 vs dense f16 on a shorter run (sequential model loads keep
    // peak VRAM to one model on the 2 GB test card).
    const int fsteps = 16;
    int *tok_f16 = calloc((size_t)fsteps, sizeof(int));
    int *tok_f32 = calloc((size_t)fsteps, sizeof(int));
    float *lg_f16 = NULL, *lg_f32 = NULL;
    int V16 = 0, V32 = 0;
    setenv("KLLM_KV_K", "0", 1); setenv("KLLM_KV_V", "0", 1);
    unsetenv("KLLM_PAGED"); unsetenv("KLLM_PAGED_F32");
    if (run_session(model, prompt, fsteps, tok_f16, &lg_f16, &V16)) {
        unsetenv("KLLM_KV_K"); unsetenv("KLLM_KV_V");
        fails++; free(tok_f16); free(tok_f32);
        return -1;
    }
    unsetenv("KLLM_KV_K"); unsetenv("KLLM_KV_V");
    setenv("KLLM_PAGED", "1", 1); setenv("KLLM_PAGED_F32", "1", 1);
    if (run_session(model, prompt, fsteps, tok_f32, &lg_f32, &V32)) {
        unsetenv("KLLM_PAGED"); unsetenv("KLLM_PAGED_F32");
        fails++; free(tok_f16); free(tok_f32); free(lg_f16);
        return -1;
    }
    unsetenv("KLLM_PAGED"); unsetenv("KLLM_PAGED_F32");
    int same32 = V16 == V32;
    for (int i = 0; i < fsteps && same32; i++)
        if (tok_f16[i] != tok_f32[i]) same32 = 0;
    check(same32, "dense f16 and paged f32 agree on the short greedy run");
    double max32 = 0;
    if (V16 == V32) {
        for (size_t i = 0; i < (size_t)fsteps * (size_t)V16; i++) {
            double d = fabs((double)lg_f16[i] - (double)lg_f32[i]);
            if (d > max32) max32 = d;
        }
    }
    printf("     dense f16 vs paged f32 logits maxdiff over %d steps = %.4g\n",
           fsteps, max32);
    check(V16 == V32 && max32 < 5e-2,
          "dense f16 and paged f32 logits match within tolerance");
    free(lg_f16); free(lg_f32); free(tok_f16); free(tok_f32);
    return 0;
}

int main(int argc, char **argv) {
    paged_accounting_tests();
    if (gpu_init()) { printf("  SKIP (no GPU: %s)\n", gpu_last_error()); return fails ? 1 : 0; }
    if (gpu_ops_init()) { printf("  FAIL gpu_ops_init: %s\n", gpu_last_error()); return 1; }
    prep_kernel_tests();
    const char *model = argc > 1 ? argv[1] : getenv("KLLM_MODEL");
    if (model && *model) live_tests(model);
    printf(fails ? "test_gpu_paged_forward: %d FAILED\n"
                 : "test_gpu_paged_forward: all checks passed\n", fails);
    return fails ? 1 : 0;
}
