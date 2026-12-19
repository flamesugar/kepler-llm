// test_paged_attn_gpu — paged-attention CUDA/PTX kernel vs the CPU reference.
//
// Three sequences with their own page tables (one forked from another and
// truncated into a shared page) run in one launch, GQA heads included. The
// kernel's query buffer carries the [q | gate] pair used by the model; with
// gate=50 sigmoid is 1 and the output must equal paged_attention_cpu(). A
// second launch checks gate_type=1 (swish) against that reference times the
// gate factor.
#include "gpu.h"
#include "gpu_ops.h"
#include "kv_pool.h"
#include "paged_attn.h"

#include <math.h>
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

static void put_row(KvPool *pool, KvSeq *seq, int token, const float *row) {
    int bpb = kv_pool_tokens_per_block(pool);
    int page = token / bpb, off = token % bpb;
    size_t rowf = kv_pool_row_bytes(pool) / sizeof(float);
    float *base = kv_pool_block_data(pool, kv_seq_blocks(seq)[page]);
    memcpy(base + (size_t)off * rowf, row, rowf * sizeof(float));
}

static void put_q8_row(KvPool *pool, KvSeq *seq, int token,
                       const PagedAttnSpec *spec, const float *row) {
    int bpb = kv_pool_tokens_per_block(pool);
    int page = token / bpb, off = token % bpb;
    unsigned char *base = kv_pool_block_data(pool, kv_seq_blocks(seq)[page]);
    paged_q8_pack_row(spec, base + (size_t)off * kv_pool_row_bytes(pool), row);
}

static unsigned long long upload_pages(const KvPool *pool) {
    unsigned long long base = 0;
    int nb = kv_pool_n_blocks(pool);
    size_t pb = kv_pool_block_bytes(pool);
    if (gpu_ops_alloc((size_t)nb * pb, &base)) {
        fprintf(stderr, "alloc pages: %s\n", gpu_last_error());
        exit(1);
    }
    for (int i = 0; i < nb; i++) {
        const void *src = kv_pool_block_data((KvPool *)pool, i);
        // Only live pages hold data; calloc'ed pool memory is zeroed anyway,
        // and kv_pool_block_data rejects free ids, so fetch by offset.
        if (!src) continue;
        gpu_mem_h2d(base + (unsigned long long)i * pb, src, pb);
    }
    return base;
}

static unsigned long long upload_u32(const unsigned *src, size_t n) {
    unsigned long long p = 0;
    if (gpu_ops_alloc(n * 4, &p)) {
        fprintf(stderr, "alloc u32: %s\n", gpu_last_error());
        exit(1);
    }
    gpu_mem_h2d(p, src, n * 4);
    return p;
}

int main(void) {
    if (gpu_init()) { printf("  SKIP (no GPU: %s)\n", gpu_last_error()); return 0; }
    if (gpu_ops_init()) { printf("  FAIL gpu_ops_init\n"); return 1; }

    const int KVH = 2, H = 4, D = 8, GROUP = H / KVH, BPB = 4, B = 3;
    const int rowf = KVH * D;
    const int MAXBL = 4;
    PagedAttnSpec spec = { .n_head = H, .n_kv_head = KVH, .head_dim = D };
    const float scale = 1.0f / sqrtf((float)D);

    KvPool *kp = kv_pool_new(BPB, 8, (size_t)rowf * sizeof(float));
    KvPool *vp = kv_pool_new(BPB, 8, (size_t)rowf * sizeof(float));
    if (!kp || !vp) { printf("FAIL pools\n"); return 1; }

    int lens[3] = { 7, 4, 5 };
    float K[3][8][2][8], V[3][8][2][8];
    memset(K, 0, sizeof K);
    memset(V, 0, sizeof V);
    KvSeq *ks[3] = { 0 }, *vs[3] = { 0 };
    ks[0] = kv_seq_new(kp); vs[0] = kv_seq_new(vp);
    kv_seq_set_len(ks[0], lens[0]);
    kv_seq_set_len(vs[0], lens[0]);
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
    ks[1] = kv_seq_fork(ks[0]); vs[1] = kv_seq_fork(vs[0]);
    kv_seq_truncate(ks[1], 4); kv_seq_truncate(vs[1], 4);
    for (int t = 0; t < 4; t++)
        for (int h = 0; h < KVH; h++)
            for (int d = 0; d < D; d++) {
                K[1][t][h][d] = K[0][t][h][d];
                V[1][t][h][d] = V[0][t][h][d];
            }
    ks[2] = kv_seq_new(kp); vs[2] = kv_seq_new(vp);
    kv_seq_set_len(ks[2], lens[2]);
    kv_seq_set_len(vs[2], lens[2]);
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
    float qcpu[3][4][8], qgpu[3][4][16], gatepos[3][4][16];
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int d = 0; d < D; d++) {
                float qv = val(30 + b, h, d, b + h);
                qcpu[b][h][d] = qv;
                qgpu[b][h][d] = qv;
                qgpu[b][h][D + d] = 50.0f;
                gatepos[b][h][d] = 50.0f;
                gatepos[b][h][D + d] = qv;
            }

    float ref[3][4][8];
    const KvSeq *kcs[3] = { ks[0], ks[1], ks[2] };
    const KvSeq *vcs[3] = { vs[0], vs[1], vs[2] };
    int rc = paged_attention_cpu(&spec, B, &qcpu[0][0][0], kp, vp, kcs, vcs,
                                 qpos, &ref[0][0][0]);
    check(rc == 0, "CPU paged reference runs");

    // Page tables: [B][MAXBL] u32.
    unsigned kt[3 * 4], vt[3 * 4];
    memset(kt, 0, sizeof kt);
    memset(vt, 0, sizeof vt);
    for (int b = 0; b < B; b++) {
        const int *kb = kv_seq_blocks(ks[b]);
        const int *vb = kv_seq_blocks(vs[b]);
        for (int i = 0; i < kv_seq_n_blocks(ks[b]) && i < MAXBL; i++)
            kt[b * MAXBL + i] = (unsigned)kb[i];
        for (int i = 0; i < kv_seq_n_blocks(vs[b]) && i < MAXBL; i++)
            vt[b * MAXBL + i] = (unsigned)vb[i];
    }
    unsigned long long dk = upload_pages(kp), dv = upload_pages(vp);
    unsigned long long dkt = upload_u32(kt, 3 * 4);
    unsigned long long dvt = upload_u32(vt, 3 * 4);
    unsigned long long dq = 0, dqp = 0, dout = 0, dsc = 0, dpos = 0;
    gpu_ops_alloc(sizeof qgpu, &dq);
    gpu_ops_alloc(sizeof gatepos, &dqp);
    gpu_ops_alloc(sizeof qcpu, &dout);
    gpu_ops_alloc((size_t)B * H * 32 * 4, &dsc);
    gpu_ops_alloc(sizeof qpos, &dpos);
    gpu_mem_h2d(dq, qgpu, sizeof qgpu);
    gpu_mem_h2d(dpos, qpos, sizeof qpos);

    size_t page_bytes = kv_pool_block_bytes(kp);
    size_t row_bytes = kv_pool_row_bytes(kp);
    int kr = gpu_ops_attn_paged_f32(dq, dk, dv, dkt, dvt, dout, dsc, dpos,
                                    B, MAXBL, 32, D, KVH, GROUP, H, BPB,
                                    page_bytes, page_bytes, row_bytes,
                                    (unsigned long long)H * D * 4, scale, 0);
    check(kr == 0, "paged attention kernel launches");
    float out[3][4][8];
    gpu_mem_d2h(out, dout, sizeof out);
    double maxdiff = 0;
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int d = 0; d < D; d++) {
                double e = fabs((double)out[b][h][d] - ref[b][h][d]);
                if (e > maxdiff) maxdiff = e;
            }
    printf("     maxdiff = %.3g\n", maxdiff);
    check(maxdiff < 1e-4, "paged kernel matches the CPU reference over 3 sequences");

    // Gate type 1 (swish): out = ref * gate * sigmoid(gate).
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int d = 0; d < D; d++) {
                gatepos[b][h][d] = val(30 + b, h, d, b + h); // query half
                gatepos[b][h][D + d] = 1.25f + 0.1f * h - 0.05f * d; // gate
            }
    gpu_mem_h2d(dqp, gatepos, sizeof gatepos);
    kr = gpu_ops_attn_paged_f32(dqp, dk, dv, dkt, dvt, dout, dsc, dpos,
                                B, MAXBL, 32, D, KVH, GROUP, H, BPB,
                                page_bytes, page_bytes, row_bytes,
                                (unsigned long long)H * D * 4, scale, 1);
    check(kr == 0, "swish-gated launch succeeds");
    float out2[3][4][8];
    gpu_mem_d2h(out2, dout, sizeof out2);
    // Query half is the first half of gatepos; the gate follows it.
    float q2[3][4][8];
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int d = 0; d < D; d++)
                q2[b][h][d] = gatepos[b][h][d];
    float ref2[3][4][8];
    rc = paged_attention_cpu(&spec, B, &q2[0][0][0], kp, vp, kcs, vcs, qpos,
                             &ref2[0][0][0]);
    double maxdiff2 = 0;
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int d = 0; d < D; d++) {
                float g = gatepos[b][h][D + d];
                float act = g / (1.0f + expf(-g));
                double want = (double)ref2[b][h][d] * act;
                double e = fabs((double)out2[b][h][d] - want);
                if (e > maxdiff2) maxdiff2 = e;
            }
    printf("     maxdiff(swish) = %.3g\n", maxdiff2);
    check(rc == 0 && maxdiff2 < 1e-4, "swish gate matches the reference");

    // ---- packed q8 pages: same three sequences against q8 CPU reference --
    KvPool *kqp = kv_pool_new(BPB, 8, paged_q8_row_bytes(&spec));
    KvPool *vqp = kv_pool_new(BPB, 8, paged_q8_row_bytes(&spec));
    check(kqp && vqp, "create packed q8 pools");
    if (kqp && vqp) {
        memset(K[1], 0, sizeof K[1]);
        memset(V[1], 0, sizeof V[1]);
        for (int t = 0; t < 4; t++)
            for (int h = 0; h < KVH; h++)
                for (int d = 0; d < D; d++) {
                    K[1][t][h][d] = K[0][t][h][d];
                    V[1][t][h][d] = V[0][t][h][d];
                }
        KvSeq *kqs[3] = { 0 }, *vqs[3] = { 0 };
        kqs[0] = kv_seq_new(kqp); vqs[0] = kv_seq_new(vqp);
        kv_seq_set_len(kqs[0], lens[0]);
        kv_seq_set_len(vqs[0], lens[0]);
        for (int t = 0; t < lens[0]; t++) {
            put_q8_row(kqp, kqs[0], t, &spec, &K[0][t][0][0]);
            put_q8_row(vqp, vqs[0], t, &spec, &V[0][t][0][0]);
        }
        kqs[1] = kv_seq_fork(kqs[0]); vqs[1] = kv_seq_fork(vqs[0]);
        kv_seq_truncate(kqs[1], 4); kv_seq_truncate(vqs[1], 4);
        kqs[2] = kv_seq_new(kqp); vqs[2] = kv_seq_new(vqp);
        kv_seq_set_len(kqs[2], lens[2]);
        kv_seq_set_len(vqs[2], lens[2]);
        for (int t = 0; t < lens[2]; t++) {
            put_q8_row(kqp, kqs[2], t, &spec, &K[2][t][0][0]);
            put_q8_row(vqp, vqs[2], t, &spec, &V[2][t][0][0]);
        }
        const KvSeq *kqcs[3] = { kqs[0], kqs[1], kqs[2] };
        const KvSeq *vqcs[3] = { vqs[0], vqs[1], vqs[2] };
        float refq[3][4][8], refq2[3][4][8];
        int qrc = paged_attention_q8_cpu(&spec, B, &qcpu[0][0][0], kqp, vqp,
                                         kqcs, vqcs, qpos, &refq[0][0][0]);
        check(qrc == 0, "q8 CPU paged reference runs for three sequences");

        unsigned ktq[3 * 4], vtq[3 * 4];
        memset(ktq, 0, sizeof ktq);
        memset(vtq, 0, sizeof vtq);
        for (int b = 0; b < B; b++) {
            const int *kb = kv_seq_blocks(kqs[b]);
            const int *vb = kv_seq_blocks(vqs[b]);
            for (int i = 0; i < kv_seq_n_blocks(kqs[b]) && i < MAXBL; i++)
                ktq[b * MAXBL + i] = (unsigned)kb[i];
            for (int i = 0; i < kv_seq_n_blocks(vqs[b]) && i < MAXBL; i++)
                vtq[b * MAXBL + i] = (unsigned)vb[i];
        }
        unsigned long long dkq = upload_pages(kqp), dvq = upload_pages(vqp);
        unsigned long long dktq = upload_u32(ktq, 3 * 4);
        unsigned long long dvtq = upload_u32(vtq, 3 * 4);
        size_t qpage_bytes = kv_pool_block_bytes(kqp);
        size_t qrow_bytes = kv_pool_row_bytes(kqp);
        int q8r = gpu_ops_attn_paged_q8(dq, dkq, dvq, dktq, dvtq, dout, dsc,
                                        dpos, B, MAXBL, 32, D, KVH, GROUP, H,
                                        BPB, qpage_bytes, qpage_bytes,
                                        qrow_bytes, (unsigned long long)H * D * 4, scale, 0);
        check(q8r == 0, "q8 paged attention kernel launches");
        float outq[3][4][8];
        gpu_mem_d2h(outq, dout, sizeof outq);
        double qmaxdiff = 0;
        for (int b = 0; b < B; b++)
            for (int h = 0; h < H; h++)
                for (int d = 0; d < D; d++) {
                    double e = fabs((double)outq[b][h][d] -
                                    (double)refq[b][h][d]);
                    if (e > qmaxdiff) qmaxdiff = e;
                }
        printf("     maxdiff(q8) = %.3g\n", qmaxdiff);
        check(qmaxdiff < 1e-4,
              "q8 paged kernel matches the CPU reference over 3 sequences");

        gpu_mem_h2d(dqp, gatepos, sizeof gatepos);
        q8r = gpu_ops_attn_paged_q8(dqp, dkq, dvq, dktq, dvtq, dout, dsc,
                                    dpos, B, MAXBL, 32, D, KVH, GROUP, H, BPB,
                                    qpage_bytes, qpage_bytes, qrow_bytes,
                                    (unsigned long long)H * D * 4, scale, 1);
        check(q8r == 0, "q8 swish-gated launch succeeds");
        float outq2[3][4][8];
        gpu_mem_d2h(outq2, dout, sizeof outq2);
        qrc = paged_attention_q8_cpu(&spec, B, &q2[0][0][0], kqp, vqp,
                                     kqcs, vqcs, qpos, &refq2[0][0][0]);
        double qmaxdiff2 = 0;
        for (int b = 0; b < B; b++)
            for (int h = 0; h < H; h++)
                for (int d = 0; d < D; d++) {
                    float g = gatepos[b][h][D + d];
                    float act = g / (1.0f + expf(-g));
                    double want = (double)refq2[b][h][d] * act;
                    double e = fabs((double)outq2[b][h][d] - want);
                    if (e > qmaxdiff2) qmaxdiff2 = e;
                }
        printf("     maxdiff(q8 swish) = %.3g\n", qmaxdiff2);
        check(qrc == 0 && qmaxdiff2 < 1e-4,
              "q8 swish gate matches the CPU reference");

        int badq = gpu_ops_attn_paged_q8(dq, dkq, dvq, dktq, dvtq, dout, dsc,
                                         dpos, B, MAXBL, 32, 512, KVH, GROUP,
                                         H, BPB, qpage_bytes, qpage_bytes,
                                         qrow_bytes, (unsigned long long)H * D * 4, scale, 0);
        check(badq != 0, "q8 head_dim > 256 is rejected");
        badq = gpu_ops_attn_paged_q8(dq, dkq, dvq, dktq, dvtq, dout, dsc,
                                     dpos, B, MAXBL, 32, D, KVH, GROUP, H,
                                     BPB, qpage_bytes, qpage_bytes,
                                     qrow_bytes - 1,
                                     (unsigned long long)H * D * 4, scale, 0);
        check(badq != 0, "q8 row_stride smaller than a packed row is rejected");

        gpu_ops_free(dkq); gpu_ops_free(dvq);
        gpu_ops_free(dktq); gpu_ops_free(dvtq);
        for (int b = 0; b < B; b++) { kv_seq_free(kqs[b]); kv_seq_free(vqs[b]); }
    }
    kv_pool_free(kqp); kv_pool_free(vqp);

    int bad = gpu_ops_attn_paged_f32(dq, dk, dv, dkt, dvt, dout, dsc, dpos,
                                     B, MAXBL, 32, 512, KVH, GROUP, H, BPB,
                                     page_bytes, page_bytes, row_bytes,
                                    (unsigned long long)H * D * 4, scale, 0);
    check(bad != 0, "head_dim > 256 is rejected");

    gpu_ops_free(dk); gpu_ops_free(dv); gpu_ops_free(dkt); gpu_ops_free(dvt);
    gpu_ops_free(dq); gpu_ops_free(dqp); gpu_ops_free(dout); gpu_ops_free(dsc);
    gpu_ops_free(dpos);
    for (int b = 0; b < B; b++) { kv_seq_free(ks[b]); kv_seq_free(vs[b]); }
    kv_pool_free(kp); kv_pool_free(vp);
    printf(fails ? "test_paged_attn_gpu: %d FAILED\n"
                 : "test_paged_attn_gpu: all checks passed\n", fails);
    return fails ? 1 : 0;
}
