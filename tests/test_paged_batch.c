// test_paged_batch — phase-2 paged KV: shared-arena fork/CoW, B>1 paged
// batch decode with multi-logits/argmax and per-sequence recurrent state.
//
// Part 1 (model-free, GPU only): synthetic shared paged states check
// reserve -> clone-prefix -> refcounted full pages / private partial tail ->
// truncate CoW -> page-table sync isolation/release.
// Part 2 (live model): B=3 paged sessions on one shared RtModel/arena are
// stepped together through rt_batch_new/rt_batch_feed (multi-logits + argmax)
// and compared with sequential paged and dense sessions. Then a >64-token
// shared prompt is forked into diverging tails; each fork is compared with a
// fresh full-prompt reference, including after an intermediate fork is freed.
#include "gpu.h"
#include "gpu_ops.h"
#include "gpu_model.h"
#include "gpu_batch.h"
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


static float rnd(int i, int seed) {
    unsigned x = (unsigned)(i * 2654435761u) ^ (unsigned)(seed * 40503u);
    x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
    return ((x & 0xffffu) / 32768.0f) - 1.0f;
}
static void batch_prep_kernel_test(void) {
    const int B = 3, H = 4, KVH = 2, HD = 8, NROT = 4, BPB = 4, MAXT = 16;
    const int KVT = KVH * HD, maxb = 4;
    const float EPS = 1e-5f;
    const int rowq8 = ((KVH * 4 + KVH * HD + 3) / 4) * 4;
    float *q0 = calloc((size_t)B * H * 2 * HD, sizeof(float));
    float *k0 = calloc((size_t)B * KVT, sizeof(float));
    float *v0 = calloc((size_t)B * KVT, sizeof(float));
    float *qw = calloc(HD, sizeof(float));
    float *kw = calloc(HD, sizeof(float));
    float *rope = calloc((size_t)MAXT * NROT, sizeof(float));
    unsigned *pos = calloc(B, sizeof(unsigned));
    for (int i = 0; i < B * H * 2 * HD; i++) q0[i] = rnd(i, 1);
    for (int i = 0; i < B * KVT; i++) { k0[i] = rnd(i, 3); v0[i] = rnd(i, 5); }
    for (int i = 0; i < HD; i++) { qw[i] = 0.8f + rnd(i, 7) * 0.1f; kw[i] = 0.9f + rnd(i, 9) * 0.1f; }
    for (int t = 0; t < MAXT; t++) for (int i = 0; i < NROT; i++) rope[t * NROT + i] = rnd(t * 13 + i, 11);
    pos[0] = 0; pos[1] = 5; pos[2] = 13;
    KvPool *kp = kv_pool_new_gpu(BPB, B * maxb, (size_t)rowq8);
    KvPool *vp = kv_pool_new_gpu(BPB, B * maxb, (size_t)rowq8);
    unsigned *hkt = calloc((size_t)B * maxb, 4), *hvt = calloc((size_t)B * maxb, 4);
    KvSeq *ks[3], *vs[3];
    int ok = kp && vp && hkt && hvt;
    for (int j = 0; j < B && ok; j++) {
        ks[j] = kv_seq_new(kp); vs[j] = kv_seq_new(vp);
        if (!ks[j] || !vs[j]) { ok = 0; break; }
        int need = (int)pos[j] / BPB + 1;
        if (kv_seq_reserve(ks[j], (int)pos[j] + 1) || kv_seq_reserve(vs[j], (int)pos[j] + 1)) { ok = 0; break; }
        for (int i = 0; i < need; i++) { hkt[j * maxb + i] = (unsigned)kv_seq_blocks(ks[j])[i]; hvt[j * maxb + i] = (unsigned)kv_seq_blocks(vs[j])[i]; }
    }
    unsigned long long d_q, d_k, d_v, d_qw, d_kw, d_rope, d_pos, d_kt, d_vt, dzero = 0;
    if (ok) {
        ok = !gpu_ops_alloc((size_t)B * H * 2 * HD * 4, &d_q) &&
             !gpu_ops_alloc((size_t)B * KVT * 4, &d_k) &&
             !gpu_ops_alloc((size_t)B * KVT * 4, &d_v) &&
             !gpu_ops_alloc(HD * 4, &d_qw) && !gpu_ops_alloc(HD * 4, &d_kw) && !gpu_ops_alloc(MAXT * NROT * 4, &d_rope) &&
             !gpu_ops_alloc(B * 4, &d_pos) && !gpu_ops_alloc(B * maxb * 4, &d_kt) && !gpu_ops_alloc(B * maxb * 4, &d_vt) &&
             !gpu_mem_h2d(d_q, q0, (size_t)B * H * 2 * HD * 4) && !gpu_mem_h2d(d_k, k0, (size_t)B * KVT * 4) &&
             !gpu_mem_h2d(d_v, v0, (size_t)B * KVT * 4) && !gpu_mem_h2d(d_qw, qw, HD * 4) && !gpu_mem_h2d(d_kw, kw, HD * 4) &&
             !gpu_mem_h2d(d_rope, rope, MAXT * NROT * 4) && !gpu_mem_h2d(d_pos, pos, B * 4) &&
             !gpu_mem_h2d(d_kt, hkt, B * maxb * 4) && !gpu_mem_h2d(d_vt, hvt, B * maxb * 4);
    }
    int rc = -1;
    if (ok) rc = gpu_ops_attn_prep_paged_q8(d_q, d_k, d_v, kv_pool_device_base(kp), kv_pool_device_base(vp),
                                            d_kt, d_vt, d_qw, d_kw, d_rope, d_pos, dzero, 0, 0, 0,
                                            HD, NROT, H, KVH, BPB, B, maxb,
                                            kv_pool_block_bytes(kp), kv_pool_block_bytes(vp), (unsigned long long)rowq8,
                                            (unsigned long long)H * 2 * HD * 4, (unsigned long long)KVT * 4, (unsigned long long)KVT * 4, EPS);
    int sr = gpu_stream_sync();
    printf("     batch prep rc=%d sync=%d err=%s\n", rc, sr, gpu_last_error());
    check(rc == 0 && sr == 0, "B=3 paged q8 prep launch succeeds");
    for (int j = 0; j < B; j++) { kv_seq_free(ks[j]); kv_seq_free(vs[j]); }
    kv_pool_free(kp); kv_pool_free(vp); free(hkt); free(hvt); free(q0); free(k0); free(v0); free(qw); free(kw); free(rope); free(pos);
}

static void clear_env(void) {
    const char *names[] = {
        "KLLM_PAGED", "KLLM_PAGED_F32", "KLLM_KV_K", "KLLM_KV_V",
        "KLLM_SPEC", "KLLM_STREAM", "KLLM_GPU_LAYERS", "KLLM_DEVICES",
        "KLLM_SPLIT", "KLLM_CPU", "KLLM_NO_STREAM", "KLLM_NOGRAPH",
    };
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        unsetenv(names[i]);
}

// ---- model-free shared-state fork / reserve / CoW -------------------------
static int put_pattern(unsigned long long addr, size_t bytes, unsigned char seed) {
    unsigned char *b = malloc(bytes);
    if (!b) return -1;
    for (size_t i = 0; i < bytes; i++) b[i] = (unsigned char)(seed + i * 7);
    int rc = gpu_mem_h2d(addr, b, bytes);
    free(b);
    return rc;
}

static int get_bytes(unsigned long long addr, unsigned char *dst, size_t bytes) {
    return gpu_mem_d2h(dst, addr, bytes);
}

static void state_fork_tests(void) {
    setenv("KLLM_PAGED", "1", 1);
    unsetenv("KLLM_PAGED_F32");
    QwModel *m = calloc(1, sizeof *m);
    QwGpu *w = calloc(1, sizeof *w);
    if (!m || !w) { free(m); free(w); check(0, "synthetic model alloc"); return; }
    m->hp.n_layer = 2;
    m->hp.n_embd = 64;
    m->hp.n_ff = 128;
    m->hp.n_head = 2;
    m->hp.n_head_kv = 1;
    m->hp.head_dim = 8;
    m->hp.n_vocab = 32;
    m->hp.ssm_d_state = 4;
    m->hp.ssm_dt_rank = 2;
    m->hp.ssm_n_group = 1;
    m->hp.ssm_d_inner = 8;
    m->hp.ssm_conv_kernel = 4;
    m->hp.eps = 1e-5f;
    m->hp.n_rot = 4;
    m->layers[0].is_recr = 1;
    m->layers[1].is_recr = 0;
    w->n_layer = 2;
    w->max_t = 128;
    w->il0 = 0;
    w->il1 = 2;
    w->full_ready = 1;
    w->kv_ktype = KV_Q8;
    w->kv_vtype = KV_Q8;
    w->has_head = 1;
    w->layers[0].ready = 1;
    w->layers[1].ready = 1;

    int kind = -1;
    QwGpuPagedShare *sh = qw_gpu_paged_share_new(m, w, 4, &kind);
    check(sh != NULL && kind == 1, "synthetic paged share created (q8/q8)");
    if (!sh) { free(m); free(w); return; }
    check(sh->pool_blocks == 4 * QW_PAGED_SHARE_SEQS,
          "shared arena reserves capacity for batch/fork sequences");

    QwGpuState *s0 = qw_gpu_state_new_shared(m, w, 128, sh);
    QwGpuState *s1 = qw_gpu_state_new_shared(m, w, 128, sh);
    check(s0 && s1 && s0->paged && s1->paged &&
          s0->kpool[1] == sh->kpool[1] && s1->kpool[1] == sh->kpool[1],
          "two shared paged states borrow the arena pools");
    if (!s0 || !s1) goto done;

    check(qw_gpu_state_reserve(s0, 70) == 0 && s0->paged_len == 70,
          "reserve 70 tokens allocates two pages per KV pool");
    KvSeq *ks0 = s0->kseq[1];
    check(ks0 && kv_seq_n_blocks(ks0) == 2, "sequence has 2 live pages");
    size_t rb = kv_pool_row_bytes(s0->kpool[1]);
    size_t pb = kv_pool_block_bytes(s0->kpool[1]);
    unsigned long long p0 = kv_pool_block_device(s0->kpool[1], kv_seq_blocks(ks0)[0]);
    unsigned long long p1 = kv_pool_block_device(s0->kpool[1], kv_seq_blocks(ks0)[1]);
    if (put_pattern(p0, pb, 0x11) || put_pattern(p1, pb, 0x55)) {
        check(0, "synthetic page upload");
        goto done;
    }

    check(qw_gpu_state_clone_prefix(s1, s0, m) == 0,
          "clone_prefix forks the shared state");
    KvSeq *ks1 = s1->kseq[1];
    check(ks1 && kv_seq_len(ks1) == 70 && kv_seq_n_blocks(ks1) == 2,
          "fork keeps token length and page count");
    const int *b0 = kv_seq_blocks(ks0), *b1 = kv_seq_blocks(ks1);
    check(b0[0] == b1[0] && b0[1] != b1[1],
          "fork shares full pages and copies the partial tail page");
    check(kv_pool_refs(s0->kpool[1], b0[0]) == 2 &&
          kv_pool_refs(s0->kpool[1], b0[1]) == 1 &&
          kv_pool_refs(s0->kpool[1], b1[1]) == 1,
          "page refcounts reflect shared full page and private tails");
    unsigned char *orig = malloc(pb), *tail = malloc(pb);
    if (!orig || !tail) { free(orig); free(tail); check(0, "synthetic buf"); goto done; }
    unsigned long long s1tail = kv_pool_block_device(s1->kpool[1], b1[1]);
    check(get_bytes(p1, orig, pb) == 0 && get_bytes(s1tail, tail, pb) == 0 &&
          memcmp(orig, tail, pb) == 0,
          "cloned partial tail contains the parent tail bytes");
    free(orig); free(tail);

    // Truncate into the shared full page: its tail becomes private (CoW).
    check(qw_gpu_state_reserve(s1, 5) == 0 && s1->paged_len == 5,
          "truncating a shared prefix into a page succeeds");
    ks1 = s1->kseq[1];
    b1 = kv_seq_blocks(ks1);
    check(kv_seq_n_blocks(ks1) == 1 && b1[0] != b0[0] &&
          kv_pool_refs(s0->kpool[1], b0[0]) == 1 &&
          kv_pool_refs(s0->kpool[1], b1[0]) == 1,
          "truncate copy-on-writes the shared partial page");
    unsigned int t0[2] = {0}, t1[2] = {0};
    get_bytes(s0->d_ktbl[1], (unsigned char *)t0, 2 * 4);
    get_bytes(s1->d_ktbl[1], (unsigned char *)t1, 2 * 4);
    check(t0[0] == (unsigned)b0[0] && t1[0] == (unsigned)b1[0],
          "device page tables were re-uploaded after CoW/truncate");
    // Isolate now-private first pages.
    unsigned char marker0 = 0xA1, marker1 = 0xB2;
    unsigned long long q0 = kv_pool_block_device(s0->kpool[1], b0[0]);
    unsigned long long q1 = kv_pool_block_device(s1->kpool[1], b1[0]);
    gpu_mem_h2d(q0, &marker0, 1);
    gpu_mem_h2d(q1, &marker1, 1);
    unsigned char g0 = 0, g1 = 0;
    gpu_mem_d2h(&g0, q0, 1);
    gpu_mem_d2h(&g1, q1, 1);
    check(g0 == marker0 && g1 == marker1 && b0[0] != b1[0],
          "CoW pages are isolated from parent writes");
    (void)rb;

    // Freeing the forked state must not release pages still owned by the parent.
    qw_gpu_state_free(s1);
    s1 = NULL;
    check(kv_pool_refs(s0->kpool[1], b0[0]) == 1 && s0->paged_len == 70,
          "freeing a fork leaves the parent's pages live");
    qw_gpu_state_reserve(s0, 0);
    check(kv_seq_n_blocks(s0->kseq[1]) == 0, "reserve(0) releases the live pages");
done:
    qw_gpu_state_free(s0);
    qw_gpu_state_free(s1);
    qw_gpu_paged_share_free(sh);
    free(m);
    free(w);
    unsetenv("KLLM_PAGED");
}

// ---- live model helpers ---------------------------------------------------
static int encode_ids(Runtime *rt, const char *text, int **out, int *n_out) {
    int cap = 2048;
    int *ids = malloc((size_t)cap * sizeof *ids);
    if (!ids) return -1;
    int n = rt_encode(rt, text, ids, cap);
    if (n <= 0) { free(ids); return -1; }
    *out = ids; *n_out = n;
    return 0;
}

static void make_long_prompt(char *buf, size_t cap, int repeats, const char *tail) {
    buf[0] = 0;
    for (int i = 0; i < repeats; i++)
        strncat(buf, "The quick brown fox jumps over the lazy dog. ",
                cap - strlen(buf) - 1);
    if (tail) strncat(buf, tail, cap - strlen(buf) - 1);
}

static double logits_maxdiff(const float *a, const float *b, int n) {
    double md = 0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > md) md = d;
    }
    return md;
}

static int host_argmax(const float *v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}

// Run `steps` tokens through a sequential session (prefill prompt then feed
// token_ids[step][j] for row j) and return packed logits [steps][B][V].
static float *seq_ref(const char *model, const char *const *prompts,
                      const int *tok, int B, int steps, int V, int *ok) {
    *ok = 0;
    RtModel *m = rt_model_load(model, 256);
    if (!m) { printf("FAIL ref load: %s\n", rt_last_error()); return NULL; }
    Runtime *rt[4];
    for (int j = 0; j < B; j++) rt[j] = NULL;
    int *pids[4] = {0};
    int pn[4] = {0};
    float *out = malloc((size_t)steps * B * V * 4);
    if (!out) { rt_model_free(m); return NULL; }
    for (int j = 0; j < B; j++) {
        rt[j] = rt_session_new_ctx(m, 256);
        if (!rt[j] || encode_ids(rt[j], prompts[j], &pids[j], &pn[j]) ||
            rt_prefill(rt[j], pids[j], pn[j])) {
            printf("FAIL ref prefill row %d: %s\n", j, rt_last_error());
            goto fail;
        }
        free(pids[j]); pids[j] = NULL;
    }
    for (int s = 0; s < steps; s++) {
        for (int j = 0; j < B; j++) {
            int t = tok[s * B + j];
            if (rt_feed(rt[j], t)) {
                printf("FAIL ref feed row %d step %d: %s\n", j, s, rt_last_error());
                goto fail;
            }
            const float *l = rt_logits(rt[j]);
            if (!l) goto fail;
            memcpy(out + ((size_t)s * B + j) * V, l, (size_t)V * 4);
        }
    }
    for (int j = 0; j < B; j++) { free(pids[j]); rt_session_free(rt[j]); }
    rt_model_free(m);
    *ok = 1;
    return out;
fail:
    for (int j = 0; j < B; j++) { free(pids[j]); rt_session_free(rt[j]); }
    free(out);
    rt_model_free(m);
    return NULL;
}

// Part 2a: B=3 sessions on one shared model/arena, batch decode vs sequential
// paged (same env/model) and dense (separate model load).
static void live_batch_tests(const char *model) {
    const int B = 3, steps = 8;
    char p0[4096], p1[512], p2[4096];
    make_long_prompt(p0, sizeof p0, 6, NULL);
    snprintf(p1, sizeof p1, "The capital of France is");
    make_long_prompt(p2, sizeof p2, 5, " Paris is a city.");

    clear_env();
    setenv("KLLM_PAGED", "1", 1);
    RtModel *m = rt_model_load(model, 256);
    if (!m) { check(0, "paged batch model load"); return; }
    Runtime *rt[3] = {0};
    int *ids[3] = {0};
    int nid[3] = {0};
    const char *prompts[3] = {p0, p1, p2};
    int built = 1;
    for (int j = 0; j < B; j++) {
        rt[j] = rt_session_new_ctx(m, 256);
        if (!rt[j] || !rt_paged_active(rt[j]) ||
            encode_ids(rt[j], prompts[j], &ids[j], &nid[j])) { built = 0; break; }
        if (rt_prefill(rt[j], ids[j], nid[j])) { built = 0; break; }
        printf("     row %d prompt=%d pos=%d\n", j, nid[j], rt_pos(rt[j]));
    }
    check(built, "three paged sessions prefill different prompts on one arena");
    if (!built) {
        for (int j = 0; j < B; j++) { free(ids[j]); rt_session_free(rt[j]); }
        rt_model_free(m);
        unsetenv("KLLM_PAGED");
        return;
    }
    int V = rt_n_vocab(rt[0]);
    int *tok = malloc((size_t)steps * B * sizeof *tok);
    float *blog = malloc((size_t)steps * B * V * 4);
    int *barg = malloc((size_t)steps * B * sizeof *barg);
    float *cur = malloc((size_t)B * V * 4);
    RtBatch *batch = rt_batch_new(rt, B);
    check(batch != NULL && rt_batch_size(batch) == B,
          "rt_batch_new builds a batch over shared paged sessions");
    int batch_ok = batch != NULL && tok && blog && barg && cur;
    if (batch_ok) {
        // Batch validation: mismatched context/NULL rows reject; bad feeds
        // leave every row's position untouched.
        Runtime *small = rt_session_new_ctx(m, 128);
        Runtime *badctx[2] = { rt[0], small }, *badnull[2] = { rt[0], NULL };
        check(small && rt_paged_active(small) &&
              rt_batch_new(badctx, 2) == NULL &&
              rt_batch_new(badnull, 2) == NULL &&
              rt_batch_new(rt, GPU_PAGED_BATCH_MAX + 1) == NULL,
              "rt_batch_new rejects mixed contexts/NULL/too many rows");
        rt_session_free(small);
        int p0 = rt_pos(rt[0]), p1 = rt_pos(rt[1]), p2 = rt_pos(rt[2]);
        int badtok[3] = { 0, -1, 0 }, bigtok[3] = { 0, 0, V };
        int rc1 = rt_batch_feed(batch, badtok, 1, cur, barg);
        int rc2 = rt_batch_feed(batch, bigtok, 1, cur, barg);
        int rc3 = rt_batch_feed(batch, tok, 1, NULL, NULL);
        check(rc1 < 0 && rc2 < 0 && rc3 < 0 &&
              rt_pos(rt[0]) == p0 && rt_pos(rt[1]) == p1 &&
              rt_pos(rt[2]) == p2,
              "rt_batch_feed rejects bad tokens/outputs without moving pos");
        for (int s = 0; s < steps; s++) {
            for (int j = 0; j < B; j++)
                tok[s * B + j] = (17 + j * 53 + s * 29) % V;
            if (rt_batch_feed(batch, tok + s * B, 1, cur, barg + s * B)) {
                batch_ok = 0;
                printf("FAIL batch_feed step %d: %s\n", s, rt_last_error());
                break;
            }
            memcpy(blog + (size_t)s * B * V, cur, (size_t)B * V * 4);
        }
        int argmax_ok = 1;
        for (int s = 0; s < steps; s++)
            for (int j = 0; j < B; j++)
                if (barg[s * B + j] !=
                    host_argmax(blog + ((size_t)s * B + j) * V, V))
                    argmax_ok = 0;
        check(batch_ok, "rt_batch_feed steps B=3 paged sessions with logits+argmax");
        check(argmax_ok, "per-row argmax matches host argmax of multi-logits");
    }
    rt_batch_free(batch);

    // Same sessions reset and replayed one token at a time (paged sequential).
    double seq_md = 0;
    int seq_ok = batch_ok;
    if (seq_ok) {
        for (int j = 0; j < B; j++) {
            rt_reset(rt[j]);
            if (rt_prefill(rt[j], ids[j], nid[j])) { seq_ok = 0; break; }
        }
        for (int s = 0; s < steps && seq_ok; s++) {
            for (int j = 0; j < B; j++) {
                if (rt_feed(rt[j], tok[s * B + j])) { seq_ok = 0; break; }
                const float *l = rt_logits(rt[j]);
                if (!l) { seq_ok = 0; break; }
                double d = logits_maxdiff(l, blog + ((size_t)s * B + j) * V, V);
                if (d > seq_md) seq_md = d;
                if (rt_greedy(rt[j]) != barg[s * B + j]) seq_ok = 0;
            }
        }
        printf("     paged batch vs sequential paged logits maxdiff=%.3g\n", seq_md);
        check(seq_ok && seq_md < 2e-2,
              "batch paged rows match sequential paged sessions (logits+argmax)");
    }

    for (int j = 0; j < B; j++) { free(ids[j]); rt_session_free(rt[j]); }
    rt_model_free(m);

    // Dense q8 reference for the same prompts/tokens.
    clear_env();
    int dense_ok = 0;
    float *dlog = seq_ref(model, prompts, tok, B, steps, V, &dense_ok);
    double dense_md = 0;
    if (dense_ok && batch_ok) {
        dense_md = logits_maxdiff(blog, dlog, (size_t)steps * B * V);
        int tok_ok = 1;
        for (int s = 0; s < steps; s++)
            for (int j = 0; j < B; j++)
                if (host_argmax(dlog + ((size_t)s * B + j) * V, V) !=
                    barg[s * B + j])
                    tok_ok = 0;
        printf("     paged batch vs dense q8 logits maxdiff=%.3g\n", dense_md);
        check(tok_ok && dense_md < 5e-2,
              "B=3 paged batch logits/argmax match dense sequential reference");
    } else {
        check(0, "dense sequential reference for batch ran");
    }
    free(dlog); free(blog); free(barg); free(tok); free(cur);
}

// Part 2b: shared prefix >64 tokens forked into diverging tails with CoW,
// compared with fresh full-prompt sessions.
static void live_fork_tests(const char *model) {
    clear_env();
    setenv("KLLM_PAGED", "1", 1);
    RtModel *m = rt_model_load(model, 256);
    if (!m) { check(0, "paged fork model load"); return; }
    Runtime *parent = rt_session_new_ctx(m, 256);
    char prompt[4096];
    make_long_prompt(prompt, sizeof prompt, 10, " The next word is");
    int *ids = NULL, n = 0;
    int ok = parent && rt_paged_active(parent) &&
             !encode_ids(parent, prompt, &ids, &n) &&
             n > 64 && (n % 64) != 0 &&
             !rt_prefill(parent, ids, n);
    check(ok, "shared prefix >64 tokens ends inside a partial page");
    printf("     fork setup: parent=%p paged=%d n=%d err=%s\n",
           (void *)parent, parent ? rt_paged_active(parent) : -1, n,
           rt_last_error());
    if (!ok) {
        free(ids); rt_session_free(parent); rt_model_free(m);
        unsetenv("KLLM_PAGED");
        return;
    }
    int P = rt_pos(parent);
    const int *h0 = rt_hist(parent, NULL);
    int *hcopy = calloc((size_t)P, sizeof *hcopy);
    if (hcopy) memcpy(hcopy, h0, (size_t)P * sizeof *hcopy);
    const float *pl = rt_logits(parent);
    int V = rt_n_vocab(parent);
    float *plog = malloc((size_t)V * 4);
    if (pl && plog) memcpy(plog, pl, (size_t)V * 4);

    Runtime *c1 = rt_session_fork(parent);
    Runtime *c2 = rt_session_fork(parent);
    check(c1 && c2 && rt_paged_active(c1) && rt_paged_active(c2) &&
          rt_pos(c1) == P && rt_pos(c2) == P &&
          rt_n_ctx(c1) == rt_n_ctx(parent),
          "rt_session_fork clones the shared paged prefix and position");
    int hist_ok = c1 && c2;
    int hn = 0;
    const int *h1 = c1 ? rt_hist(c1, &hn) : NULL;
    const int *h2 = c2 ? rt_hist(c2, &hn) : NULL;
    if (hist_ok && (memcmp(h1, h0, (size_t)P * sizeof *h0) ||
                    memcmp(h2, h0, (size_t)P * sizeof *h0)))
        hist_ok = 0;
    const float *l1 = c1 ? rt_logits(c1) : NULL;
    const float *l2 = c2 ? rt_logits(c2) : NULL;
    check(hist_ok && plog && l1 && l2 &&
          logits_maxdiff(l1, plog, V) == 0 &&
          logits_maxdiff(l2, plog, V) == 0,
          "forked sessions start with identical history and logits");

    // Diverging tails: A (parent), B (child1), C (child2, longer).
    int tailA[6], tailB[6], tailC[7];
    for (int i = 0; i < 6; i++) {
        tailA[i] = (101 + i * 41) % V;
        tailB[i] = (211 + i * 67) % V;
    }
    for (int i = 0; i < 7; i++) tailC[i] = (307 + i * 89) % V;
    int feed_ok = c1 && c2;
    for (int i = 0; i < 6 && feed_ok; i++) {
        if (rt_feed(parent, tailA[i]) || rt_feed(c1, tailB[i])) feed_ok = 0;
    }
    for (int i = 0; i < 7 && feed_ok; i++)
        if (rt_feed(c2, tailC[i])) feed_ok = 0;
    check(feed_ok && rt_pos(parent) == P + 6 && rt_pos(c1) == P + 6 &&
          rt_pos(c2) == P + 7,
          "parent and two forks decode diverging tails independently");

    // A fresh session over full prompt+tail is the reference for each branch.
    Runtime *ra = rt_session_new_ctx(m, 256);
    Runtime *rb = rt_session_new_ctx(m, 256);
    Runtime *rc = rt_session_new_ctx(m, 256);
    int ref_ok = ra && rb && rc;
    int *all = malloc((size_t)(n + 8) * sizeof *all);
    if (all) {
        memcpy(all, ids, (size_t)n * sizeof *ids);
        memcpy(all + n, tailA, 6 * sizeof *tailA);
        if (rt_prefill(ra, all, n + 6)) ref_ok = 0;
        memcpy(all + n, tailB, 6 * sizeof *tailB);
        if (rt_prefill(rb, all, n + 6)) ref_ok = 0;
        memcpy(all + n, tailC, 7 * sizeof *tailC);
        if (rt_prefill(rc, all, n + 7)) ref_ok = 0;
    } else ref_ok = 0;
    double dA = -1, dB = -1, dC = -1;
    if (ref_ok) {
        dA = logits_maxdiff(rt_logits(parent), rt_logits(ra), V);
        dB = logits_maxdiff(rt_logits(c1), rt_logits(rb), V);
        dC = logits_maxdiff(rt_logits(c2), rt_logits(rc), V);
    }
    int arg_ok = ref_ok &&
                 host_argmax(rt_logits(parent), V) == host_argmax(rt_logits(ra), V) &&
                 host_argmax(rt_logits(c1), V) == host_argmax(rt_logits(rb), V) &&
                 host_argmax(rt_logits(c2), V) == host_argmax(rt_logits(rc), V);
    printf("     fork vs full-prefix maxdiff A=%.3g B=%.3g C=%.3g\n", dA, dB, dC);
    check(arg_ok && dA < 1e-1 && dB < 1e-1 && dC < 1e-1,
          "forked branches match fresh full-prompt sessions (CoW isolation)");

    // Drop one fork and keep decoding parent + other fork; must stay correct.
    rt_session_free(c1);
    c1 = NULL;
    int contA = 177 % V, contC = 233 % V;
    int cont_ok = !rt_feed(parent, contA) && !rt_feed(c2, contC);
    if (cont_ok && rt_feed(ra, contA)) cont_ok = 0;
    float *c2log = NULL;
    if (cont_ok) {
        c2log = calloc((size_t)V, sizeof *c2log);
        if (!c2log) cont_ok = 0;
        else memcpy(c2log, rt_logits(c2), (size_t)V * 4);
    }
    double dAc = cont_ok ? logits_maxdiff(rt_logits(parent), rt_logits(ra), V) : -1;
    float *refC = NULL;
    if (cont_ok) {
        memcpy(all + n, tailC, 7 * sizeof *tailC); all[n + 7] = contC;
        Runtime *rc2 = rt_session_new_ctx(m, 256);
        refC = calloc((size_t)V, sizeof *refC);
        if (!rc2 || !refC || rt_prefill(rc2, all, n + 8)) cont_ok = 0;
        else memcpy(refC, rt_logits(rc2), (size_t)V * 4);
        rt_session_free(rc2);
    }
    double dCc = cont_ok ? logits_maxdiff(c2log, refC, V) : -1;
    int arg_ok2 = cont_ok &&
                  host_argmax(rt_logits(parent), V) == host_argmax(rt_logits(ra), V) &&
                  host_argmax(c2log, V) == host_argmax(refC, V);
    printf("     after freeing a fork maxdiff parent=%.3g child2=%.3g\n",
           dAc, dCc);
    check(arg_ok2 && dAc < 1e-1 && dCc < 1e-1,
          "freeing a fork leaves shared/CoW pages of live sessions intact");

    free(refC); free(c2log); free(all); free(plog); free(hcopy); free(ids);
    rt_session_free(c1); rt_session_free(c2);
    rt_session_free(parent); rt_session_free(ra); rt_session_free(rb);
    rt_session_free(rc);
    rt_model_free(m);
    unsetenv("KLLM_PAGED");
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : getenv("KLLM_MODEL");
    int have_model = model && *model && access(model, R_OK) == 0;
    if (gpu_init()) {
        printf("test_paged_batch: SKIP (no GPU: %s)\n", gpu_last_error());
        return 0;
    }
    if (gpu_ops_init()) {
        printf("FAIL gpu_ops_init: %s\n", gpu_last_error());
        return 1;
    }
    state_fork_tests();
    batch_prep_kernel_test();
    if (have_model) {
        live_batch_tests(model);
        live_fork_tests(model);
    } else {
        printf("  SKIP live model tests (no model path)\n");
    }
    printf(fails ? "test_paged_batch: %d FAILED\n"
                 : "test_paged_batch: all checks passed\n", fails);
    return fails ? 1 : 0;
}
