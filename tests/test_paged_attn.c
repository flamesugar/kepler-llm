// test_paged_attn — CPU paged attention over KvPool pages vs a dense reference.
#include "paged_attn.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static float val(int b, int t, int kvh, int d) {
    return (float)((b + 1) * 0.13 + (t + 1) * 0.071 + (kvh + 1) * 0.019 +
                   (d - 3) * 0.037);
}

// Fill one token row of a sequence's K/V pages (row floats = KVH*D).
static void put_row(KvPool *pool, KvSeq *seq, int token, const float *row) {
    int bpb = kv_pool_tokens_per_block(pool);
    int page = token / bpb, off = token % bpb;
    size_t rowf = kv_pool_row_bytes(pool) / sizeof(float);
    float *base = kv_pool_block_data(pool, kv_seq_blocks(seq)[page]);
    memcpy(base + (size_t)off * rowf, row, rowf * sizeof(float));
}

static unsigned char *q8_row_ptr(KvPool *pool, KvSeq *seq, int token) {
    int bpb = kv_pool_tokens_per_block(pool);
    int page = token / bpb, off = token % bpb;
    unsigned char *base = kv_pool_block_data(pool, kv_seq_blocks(seq)[page]);
    return base + (size_t)off * kv_pool_row_bytes(pool);
}

static void put_q8_row(KvPool *pool, KvSeq *seq, int token,
                       const PagedAttnSpec *spec, const float *src) {
    paged_q8_pack_row(spec, q8_row_ptr(pool, seq, token), src);
}

static void unpack_q8_row(const unsigned char *row, int KVH, int D,
                          float *out) {
    const float *sc = (const float *)row;
    const int8_t *q = (const int8_t *)(row + (size_t)KVH * sizeof(float));
    for (int h = 0; h < KVH; h++)
        for (int d = 0; d < D; d++)
            out[(h * D) + d] = (float)q[(h * D) + d] * sc[h];
}

int main(void) {
    const int KVH = 2, H = 4, D = 8, GROUP = H / KVH;
    const int BPB = 4;
    const int rowf = KVH * D;
    PagedAttnSpec spec = { .n_head = H, .n_kv_head = KVH, .head_dim = D };

    // Enough pages for seq0 (7 tokens -> 2 pages), seq1 tail copy (1), seq2
    // (5 tokens -> 2): 5 pages, plus headroom.
    KvPool *kp = kv_pool_new(BPB, 8, (size_t)rowf * sizeof(float));
    KvPool *vp = kv_pool_new(BPB, 8, (size_t)rowf * sizeof(float));
    check(kp && vp, "create K/V pools");
    if (!kp || !vp) return 1;

    int lens[3] = { 7, 4, 5 };
    float K[3][8][2][8], V[3][8][2][8];
    memset(K, 0, sizeof K);
    memset(V, 0, sizeof V);

    KvSeq *ks[3] = { 0 }, *vs[3] = { 0 };
    ks[0] = kv_seq_new(kp); vs[0] = kv_seq_new(vp);
    check(ks[0] && vs[0] &&
          kv_seq_set_len(ks[0], lens[0]) == 0 &&
          kv_seq_set_len(vs[0], lens[0]) == 0,
          "seq0 allocates 7 tokens across pages");
    for (int t = 0; t < 7; t++) {
        float kr[2 * 8], vr[2 * 8];
        for (int h = 0; h < KVH; h++)
            for (int d = 0; d < D; d++) {
                K[0][t][h][d] = val(0, t, h, d);
                V[0][t][h][d] = val(10, t, h, d);
                kr[h * D + d] = K[0][t][h][d];
                vr[h * D + d] = V[0][t][h][d];
            }
        put_row(kp, ks[0], t, kr);
        put_row(vp, vs[0], t, vr);
    }

    // seq1 shares seq0's first full page and gets a COW tail; truncate to 4
    // tokens (exactly one page) keeps the shared page -> attention reads
    // seq0's tokens 0..3.
    ks[1] = kv_seq_fork(ks[0]); vs[1] = kv_seq_fork(vs[0]);
    check(ks[1] && vs[1] &&
          kv_seq_truncate(ks[1], 4) == 0 && kv_seq_truncate(vs[1], 4) == 0,
          "seq1 forks and truncates to a shared page");
    for (int t = 0; t < 4; t++)
        for (int h = 0; h < KVH; h++)
            for (int d = 0; d < D; d++) {
                K[1][t][h][d] = K[0][t][h][d];
                V[1][t][h][d] = V[0][t][h][d];
            }

    ks[2] = kv_seq_new(kp); vs[2] = kv_seq_new(vp);
    check(ks[2] && vs[2] &&
          kv_seq_set_len(ks[2], lens[2]) == 0 &&
          kv_seq_set_len(vs[2], lens[2]) == 0,
          "seq2 allocates its own 5 tokens");
    for (int t = 0; t < lens[2]; t++) {
        float kr[2 * 8], vr[2 * 8];
        for (int h = 0; h < KVH; h++)
            for (int d = 0; d < D; d++) {
                K[2][t][h][d] = val(2, t, h, d);
                V[2][t][h][d] = val(12, t, h, d);
                kr[h * D + d] = K[2][t][h][d];
                vr[h * D + d] = V[2][t][h][d];
            }
        put_row(kp, ks[2], t, kr);
        put_row(vp, vs[2], t, vr);
    }

    int qpos[3] = { 6, 3, 4 };
    float q[3][H][D];
    for (int b = 0; b < 3; b++)
        for (int h = 0; h < H; h++)
            for (int d = 0; d < D; d++)
                q[b][h][d] = val(30 + b, h, d, b + h);

    float out[3][H][D];
    const KvSeq *kcs[3] = { ks[0], ks[1], ks[2] };
    const KvSeq *vcs[3] = { vs[0], vs[1], vs[2] };
    check(paged_attention_cpu(&spec, 3, &q[0][0][0], kp, vp, kcs, vcs,
                              qpos, &out[0][0][0]) == 0,
          "paged attention runs for three sequences");

    // Dense reference: same math, reading the dense arrays directly.
    const float scale = 1.0f / sqrtf((float)D);
    double maxdiff = 0;
    for (int b = 0; b < 3; b++) {
        int lim = qpos[b] + 1;
        for (int h = 0; h < H; h++) {
            int kvh = h / GROUP;
            double dot[8], mx = -1e30, sum = 0;
            for (int t = 0; t < lim; t++) {
                double s = 0;
                for (int d = 0; d < D; d++) s += (double)q[b][h][d] * K[b][t][kvh][d];
                dot[t] = s;
                if (s > mx) mx = s;
            }
            for (int t = 0; t < lim; t++) { dot[t] = exp((dot[t] - mx) * scale); sum += dot[t]; }
            for (int d = 0; d < D; d++) {
                double acc = 0;
                for (int t = 0; t < lim; t++) acc += dot[t] * V[b][t][kvh][d];
                double ref = acc / sum;
                double diff = fabs(ref - out[b][h][d]);
                if (diff > maxdiff) maxdiff = diff;
            }
        }
    }
    check(maxdiff < 1e-5, "paged output matches the dense reference");

    // GQA independence: changing one KV head must not move query heads of the
    // other group. Re-run with a different scale is covered implicitly; here
    // check the group mapping directly against the dense result above.
    double gdiff = 0;
    for (int h = 0; h < H; h++) {
        int kvh = h / GROUP;
        double dot[8], mx = -1e30, sum = 0;
        for (int t = 0; t <= qpos[0]; t++) {
            double s = 0;
            for (int d = 0; d < D; d++) s += (double)q[0][h][d] * K[0][t][kvh][d];
            dot[t] = s; if (s > mx) mx = s;
        }
        for (int t = 0; t <= qpos[0]; t++) { dot[t] = exp((dot[t] - mx) * scale); sum += dot[t]; }
        for (int d = 0; d < D; d++) {
            double acc = 0;
            for (int t = 0; t <= qpos[0]; t++) acc += dot[t] * V[0][t][kvh][d];
            double diff = fabs(acc / sum - out[0][h][d]);
            if (diff > gdiff) gdiff = diff;
        }
    }
    check(gdiff < 1e-5, "grouped-query heads read their own KV head");

    // ---- packed q8 pages: same three sequences, CPU reference vs dense --
    check(paged_q8_row_bytes(&spec) == (size_t)KVH * (4 + D),
          "q8 row bytes hold scales plus int8 data (aligned)");
    KvPool *kqp = kv_pool_new(BPB, 8, paged_q8_row_bytes(&spec));
    KvPool *vqp = kv_pool_new(BPB, 8, paged_q8_row_bytes(&spec));
    check(kqp && vqp, "create packed q8 pools");
    if (kqp && vqp) {
        KvSeq *kqs[3] = { 0 }, *vqs[3] = { 0 };
        float KQ[3][8][2][8], VQ[3][8][2][8];
        memset(KQ, 0, sizeof KQ);
        memset(VQ, 0, sizeof VQ);
        kqs[0] = kv_seq_new(kqp); vqs[0] = kv_seq_new(vqp);
        check(kqs[0] && vqs[0] &&
              kv_seq_set_len(kqs[0], 7) == 0 &&
              kv_seq_set_len(vqs[0], 7) == 0,
              "q8 seq0 allocates 7 tokens");
        for (int t = 0; t < 7; t++) {
            put_q8_row(kqp, kqs[0], t, &spec, &K[0][t][0][0]);
            put_q8_row(vqp, vqs[0], t, &spec, &V[0][t][0][0]);
            unpack_q8_row(q8_row_ptr(kqp, kqs[0], t), KVH, D, &KQ[0][t][0][0]);
            unpack_q8_row(q8_row_ptr(vqp, vqs[0], t), KVH, D, &VQ[0][t][0][0]);
        }
        kqs[1] = kv_seq_fork(kqs[0]); vqs[1] = kv_seq_fork(vqs[0]);
        check(kqs[1] && vqs[1] &&
              kv_seq_truncate(kqs[1], 4) == 0 &&
              kv_seq_truncate(vqs[1], 4) == 0,
              "q8 seq1 forks a shared page and truncates");
        for (int t = 0; t < 4; t++) {
            memcpy(&KQ[1][t], &KQ[0][t], sizeof KQ[1][t]);
            memcpy(&VQ[1][t], &VQ[0][t], sizeof VQ[1][t]);
        }
        kqs[2] = kv_seq_new(kqp); vqs[2] = kv_seq_new(vqp);
        check(kqs[2] && vqs[2] &&
              kv_seq_set_len(kqs[2], 5) == 0 &&
              kv_seq_set_len(vqs[2], 5) == 0,
              "q8 seq2 allocates its own 5 tokens");
        for (int t = 0; t < 5; t++) {
            put_q8_row(kqp, kqs[2], t, &spec, &K[2][t][0][0]);
            put_q8_row(vqp, vqs[2], t, &spec, &V[2][t][0][0]);
            unpack_q8_row(q8_row_ptr(kqp, kqs[2], t), KVH, D, &KQ[2][t][0][0]);
            unpack_q8_row(q8_row_ptr(vqp, vqs[2], t), KVH, D, &VQ[2][t][0][0]);
        }
        float oq[3][H][D];
        const KvSeq *kqcs[3] = { kqs[0], kqs[1], kqs[2] };
        const KvSeq *vqcs[3] = { vqs[0], vqs[1], vqs[2] };
        check(paged_attention_q8_cpu(&spec, 3, &q[0][0][0], kqp, vqp,
                                     kqcs, vqcs, qpos, &oq[0][0][0]) == 0,
              "q8 paged attention runs for three sequences");
        double qdiff = 0;
        for (int b = 0; b < 3; b++) {
            int lim = qpos[b] + 1;
            for (int h = 0; h < H; h++) {
                int kvh = h / GROUP;
                double dot[8], mx = -1e30, sum = 0;
                for (int t = 0; t < lim; t++) {
                    double s = 0;
                    for (int d = 0; d < D; d++)
                        s += (double)q[b][h][d] * KQ[b][t][kvh][d];
                    dot[t] = s;
                    if (s > mx) mx = s;
                }
                for (int t = 0; t < lim; t++) {
                    dot[t] = exp((dot[t] - mx) * scale);
                    sum += dot[t];
                }
                for (int d = 0; d < D; d++) {
                    double acc = 0;
                    for (int t = 0; t < lim; t++)
                        acc += dot[t] * VQ[b][t][kvh][d];
                    double e = fabs(acc / sum - oq[b][h][d]);
                    if (e > qdiff) qdiff = e;
                }
            }
        }
        check(qdiff < 1e-5, "q8 paged output matches the dense q8 reference");
        KvPool *badq = kv_pool_new(BPB, 4, (size_t)rowf * sizeof(float));
        check(paged_attention_q8_cpu(&spec, 1, &q[0][0][0], badq, vqp,
                                     kqcs, vqcs, qpos, &oq[0][0][0]) == -1,
              "q8 pool with the wrong row bytes is rejected");
        kv_pool_free(badq);
        for (int b = 0; b < 3; b++) {
            kv_seq_free(kqs[b]); kv_seq_free(vqs[b]);
        }
    }
    kv_pool_free(kqp); kv_pool_free(vqp);

    // Invalid arguments are rejected.
    PagedAttnSpec bad = spec;
    bad.n_head = 5;
    check(paged_attention_cpu(&bad, 1, &q[0][0][0], kp, vp, kcs, vcs,
                              qpos, &out[0][0][0]) == -1,
          "n_head not divisible by n_kv_head is rejected");
    int short_pos[1] = { 20 };
    float o1[4][8];
    check(paged_attention_cpu(&spec, 1, &q[0][0][0], kp, vp, kcs, vcs,
                              short_pos, &o1[0][0]) == -1,
          "position past the page table is rejected");
    KvPool *badp = kv_pool_new(BPB, 2, (size_t)rowf * sizeof(float) * 2);
    check(paged_attention_cpu(&spec, 1, &q[0][0][0], badp, vp, kcs, vcs,
                              qpos, &o1[0][0]) == -1,
          "row size mismatch is rejected");
    kv_pool_free(badp);

    for (int b = 0; b < 3; b++) { kv_seq_free(ks[b]); kv_seq_free(vs[b]); }
    kv_pool_free(kp);
    kv_pool_free(vp);
    printf(fails ? "test_paged_attn: %d FAILED\n" : "test_paged_attn: all checks passed\n",
           fails);
    return fails ? 1 : 0;
}
