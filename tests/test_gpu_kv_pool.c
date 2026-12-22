// test_gpu_kv_pool — device-backed pages for KvPool and paged attention.
//
// Pages live in one device arena instead of host memory; fork, truncate and
// copy-on-write perform device-to-device copies, and the page tables are
// uploaded straight to GPU rows. The attention runs read K/V from those
// device pages with no per-call page upload and must match the CPU reference
// for both f32 and packed q8 pages.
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

static void fill_block(unsigned char *dst, size_t n, unsigned char seed) {
    for (size_t i = 0; i < n; i++) dst[i] = (unsigned char)(seed + i * 3);
}

static void read_block(KvPool *p, int id, void *dst) {
    gpu_mem_d2h(dst, kv_pool_block_device(p, id), kv_pool_block_bytes(p));
}

static void put_f32_row(KvPool *pool, KvSeq *seq, int token, const float *row) {
    int bpb = kv_pool_tokens_per_block(pool);
    int page = token / bpb, off = token % bpb;
    int id = kv_seq_blocks(seq)[page];
    unsigned long long addr = kv_pool_block_device(pool, id) +
                              (unsigned long long)off * kv_pool_row_bytes(pool);
    gpu_mem_h2d(addr, row, kv_pool_row_bytes(pool));
}

static void put_q8_row(KvPool *pool, KvSeq *seq, int token,
                       const PagedAttnSpec *spec, const float *row) {
    int bpb = kv_pool_tokens_per_block(pool);
    int page = token / bpb, off = token % bpb;
    int id = kv_seq_blocks(seq)[page];
    size_t rb = kv_pool_row_bytes(pool);
    unsigned char *packed = calloc(1, rb);
    if (!packed) return;
    paged_q8_pack_row(spec, packed, row);
    gpu_mem_h2d(kv_pool_block_device(pool, id) + (unsigned long long)off * rb,
                packed, rb);
    free(packed);
}

static void put_cpu_f32_row(KvPool *pool, KvSeq *seq, int token,
                            const float *row) {
    int bpb = kv_pool_tokens_per_block(pool);
    int page = token / bpb, off = token % bpb;
    int id = kv_seq_blocks(seq)[page];
    size_t rf = kv_pool_row_bytes(pool) / sizeof(float);
    float *base = kv_pool_block_data(pool, id);
    memcpy(base + (size_t)off * rf, row, rf * sizeof(float));
}

static void put_cpu_q8_row(KvPool *pool, KvSeq *seq, int token,
                           const PagedAttnSpec *spec, const float *row) {
    int bpb = kv_pool_tokens_per_block(pool);
    int page = token / bpb, off = token % bpb;
    int id = kv_seq_blocks(seq)[page];
    size_t rb = kv_pool_row_bytes(pool);
    unsigned char *base = kv_pool_block_data(pool, id);
    paged_q8_pack_row(spec, base + (size_t)off * rb, row);
}

// Build three logical sequences (len 7; fork truncated to 4; len 5) in a
// pool and return the sequence handles. `mode` selects f32 or packed q8 rows.
static int build_seqs(KvPool *kp, KvPool *vp, int gpu, int q8,
                      const PagedAttnSpec *spec,
                      KvSeq *ks[3], KvSeq *vs[3],
                      float K[3][8][2][8], float V[3][8][2][8]) {
    const int KVH = 2, D = 8, lens[3] = { 7, 4, 5 };
    memset(K, 0, sizeof(float) * 3 * 8 * 2 * 8);
    memset(V, 0, sizeof(float) * 3 * 8 * 2 * 8);
    for (int b = 0; b < 3; b++) { ks[b] = vs[b] = NULL; }

    ks[0] = kv_seq_new(kp); vs[0] = kv_seq_new(vp);
    if (!ks[0] || !vs[0] || kv_seq_set_len(ks[0], lens[0]) ||
        kv_seq_set_len(vs[0], lens[0])) goto fail;
    for (int t = 0; t < lens[0]; t++) {
        float kr[2 * 8], vr[2 * 8];
        for (int h = 0; h < KVH; h++)
            for (int d = 0; d < D; d++) {
                K[0][t][h][d] = val(0, t, h, d);
                V[0][t][h][d] = val(10, t, h, d);
                kr[h * D + d] = K[0][t][h][d];
                vr[h * D + d] = V[0][t][h][d];
            }
        if (q8) {
            if (gpu) { put_q8_row(kp, ks[0], t, spec, kr);
                       put_q8_row(vp, vs[0], t, spec, vr); }
            else { put_cpu_q8_row(kp, ks[0], t, spec, kr);
                   put_cpu_q8_row(vp, vs[0], t, spec, vr); }
        } else if (gpu) { put_f32_row(kp, ks[0], t, kr);
                          put_f32_row(vp, vs[0], t, vr); }
        else { put_cpu_f32_row(kp, ks[0], t, kr);
               put_cpu_f32_row(vp, vs[0], t, vr); }
    }

    ks[1] = kv_seq_fork(ks[0]); vs[1] = kv_seq_fork(vs[0]);
    if (!ks[1] || !vs[1] || kv_seq_truncate(ks[1], 4) ||
        kv_seq_truncate(vs[1], 4)) goto fail;
    for (int t = 0; t < 4; t++)
        for (int h = 0; h < KVH; h++)
            for (int d = 0; d < D; d++) {
                K[1][t][h][d] = K[0][t][h][d];
                V[1][t][h][d] = V[0][t][h][d];
            }

    ks[2] = kv_seq_new(kp); vs[2] = kv_seq_new(vp);
    if (!ks[2] || !vs[2] || kv_seq_set_len(ks[2], lens[2]) ||
        kv_seq_set_len(vs[2], lens[2])) goto fail;
    for (int t = 0; t < lens[2]; t++) {
        float kr[2 * 8], vr[2 * 8];
        for (int h = 0; h < KVH; h++)
            for (int d = 0; d < D; d++) {
                K[2][t][h][d] = val(2, t, h, d);
                V[2][t][h][d] = val(12, t, h, d);
                kr[h * D + d] = K[2][t][h][d];
                vr[h * D + d] = V[2][t][h][d];
            }
        if (q8) {
            if (gpu) { put_q8_row(kp, ks[2], t, spec, kr);
                       put_q8_row(vp, vs[2], t, spec, vr); }
            else { put_cpu_q8_row(kp, ks[2], t, spec, kr);
                   put_cpu_q8_row(vp, vs[2], t, spec, vr); }
        } else if (gpu) { put_f32_row(kp, ks[2], t, kr);
                          put_f32_row(vp, vs[2], t, vr); }
        else { put_cpu_f32_row(kp, ks[2], t, kr);
               put_cpu_f32_row(vp, vs[2], t, vr); }
    }
    return 0;
fail:
    for (int b = 0; b < 3; b++) { kv_seq_free(ks[b]); kv_seq_free(vs[b]); }
    return -1;
}

static void free_seqs(KvSeq *ks[3], KvSeq *vs[3]) {
    for (int b = 0; b < 3; b++) { kv_seq_free(ks[b]); kv_seq_free(vs[b]); }
}

// Build the matching CPU sequences for the reference from already generated
// logical K/V rows (same lengths, fork and truncation as build_seqs).
static int build_cpu_ref(KvPool *kp, KvPool *vp, int q8,
                         const PagedAttnSpec *spec,
                         float K[3][8][2][8], float V[3][8][2][8],
                         KvSeq *ks[3], KvSeq *vs[3]) {
    const int KVH = 2, D = 8;
    const int lens[3] = { 7, 4, 5 };
    for (int b = 0; b < 3; b++) ks[b] = vs[b] = NULL;
    for (int b = 0; b < 3; b++) {
        if (b == 1) {
            ks[b] = kv_seq_fork(ks[0]); vs[b] = kv_seq_fork(vs[0]);
            if (!ks[b] || !vs[b] || kv_seq_truncate(ks[b], lens[1]) ||
                kv_seq_truncate(vs[b], lens[1])) goto fail;
            continue;
        }
        ks[b] = kv_seq_new(kp); vs[b] = kv_seq_new(vp);
        if (!ks[b] || !vs[b] || kv_seq_set_len(ks[b], lens[b]) ||
            kv_seq_set_len(vs[b], lens[b])) goto fail;
        for (int t = 0; t < lens[b]; t++) {
            float kr[2 * 8], vr[2 * 8];
            for (int h = 0; h < KVH; h++)
                for (int d = 0; d < D; d++) {
                    kr[h * D + d] = K[b][t][h][d];
                    vr[h * D + d] = V[b][t][h][d];
                }
            if (q8) {
                put_cpu_q8_row(kp, ks[b], t, spec, kr);
                put_cpu_q8_row(vp, vs[b], t, spec, vr);
            } else {
                put_cpu_f32_row(kp, ks[b], t, kr);
                put_cpu_f32_row(vp, vs[b], t, vr);
            }
        }
    }
    return 0;
fail:
    free_seqs(ks, vs);
    return -1;
}

// Run paged attention against the CPU reference, using `kpg`/`vpg` device
// pools and device page tables for the kernel. Returns max absolute error or
// -1 on setup error.
static double run_attn(KvPool *kpg, KvPool *vpg, int q8, int gate_type) {
    const int KVH = 2, H = 4, D = 8, GROUP = H / KVH, BPB = 4, B = 3;
    const int MAXBL = 4;
    const float scale = 1.0f / sqrtf((float)D);
    PagedAttnSpec spec = { .n_head = H, .n_kv_head = KVH, .head_dim = D };
    KvSeq *ks[3] = { 0 }, *vs[3] = { 0 }, *kcs[3] = { 0 }, *vcs[3] = { 0 };
    float K[3][8][2][8], V[3][8][2][8];
    if (build_seqs(kpg, vpg, 1, q8, &spec, ks, vs, K, V)) return -1;
    int qpos[3] = { 6, 3, 4 };
    size_t rb = kv_pool_row_bytes(kpg);
    KvPool *kpc = kv_pool_new(BPB, 8, rb), *vpc = kv_pool_new(BPB, 8, rb);
    if (!kpc || !vpc ||
        build_cpu_ref(kpc, vpc, q8, &spec, K, V, kcs, vcs)) return -1;

    float qcpu[3][4][8], qgpu[3][4][16];
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++)
            for (int d = 0; d < D; d++) {
                float qv = val(30 + b, h, d, b + h);
                qcpu[b][h][d] = qv;
                qgpu[b][h][d] = qv;
                qgpu[b][h][D + d] = gate_type == 1
                    ? 1.25f + 0.1f * h - 0.05f * d : 50.0f;
            }
    float ref[3][4][8];
    int rc = q8 ? paged_attention_q8_cpu(&spec, B, &qcpu[0][0][0], kpc, vpc,
                                         (const KvSeq *const *)kcs,
                                         (const KvSeq *const *)vcs, qpos,
                                         &ref[0][0][0])
                : paged_attention_cpu(&spec, B, &qcpu[0][0][0], kpc, vpc,
                                      (const KvSeq *const *)kcs,
                                      (const KvSeq *const *)vcs, qpos,
                                      &ref[0][0][0]);

    unsigned long long base_k = kv_pool_device_base(kpg);
    unsigned long long base_v = kv_pool_device_base(vpg);
    unsigned long long dkt = 0, dvt = 0, dq = 0, dout = 0, dsc = 0, dpos = 0;
    int ok = rc == 0 && base_k && base_v &&
             gpu_ops_alloc((size_t)B * MAXBL * 4, &dkt) == 0 &&
             gpu_ops_alloc((size_t)B * MAXBL * 4, &dvt) == 0;
    for (int b = 0; ok && b < B; b++) {
        if (kv_seq_upload_table(ks[b],
                                dkt + (unsigned long long)b * MAXBL * 4, MAXBL) ||
            kv_seq_upload_table(vs[b],
                                dvt + (unsigned long long)b * MAXBL * 4, MAXBL))
            ok = 0;
    }
    if (ok && (gpu_ops_alloc(sizeof qgpu, &dq) ||
               gpu_ops_alloc(sizeof ref, &dout) ||
               gpu_ops_alloc((size_t)B * H * 32 * 4, &dsc) ||
               gpu_ops_alloc(sizeof qpos, &dpos) ||
               gpu_mem_h2d(dq, qgpu, sizeof qgpu) ||
               gpu_mem_h2d(dpos, qpos, sizeof qpos)))
        ok = 0;

    double maxdiff = -1;
    if (ok) {
        int kr = q8 ? gpu_ops_attn_paged_q8(dq, base_k, base_v, dkt, dvt,
                                            dout, dsc, dpos, B, MAXBL, 32, D,
                                            KVH, GROUP, H, BPB,
                                            kv_pool_block_bytes(kpg),
                                            kv_pool_block_bytes(vpg), rb,
                                            (unsigned long long)H * D * 4,
                                            scale, gate_type)
                    : gpu_ops_attn_paged_f32(dq, base_k, base_v, dkt, dvt,
                                             dout, dsc, dpos, B, MAXBL, 32, D,
                                             KVH, GROUP, H, BPB,
                                             kv_pool_block_bytes(kpg),
                                             kv_pool_block_bytes(vpg), rb,
                                             (unsigned long long)H * D * 4,
                                             scale, gate_type);
        float out[3][4][8];
        if (kr == 0 && gpu_mem_d2h(out, dout, sizeof out) == 0) {
            maxdiff = 0;
            for (int b = 0; b < B; b++)
                for (int h = 0; h < H; h++)
                    for (int d = 0; d < D; d++) {
                        double want = ref[b][h][d];
                        if (gate_type == 1) {
                            float g = qgpu[b][h][D + d];
                            want *= (double)g / (1.0 + exp(-(double)g));
                        }
                        double e = fabs((double)out[b][h][d] - want);
                        if (e > maxdiff) maxdiff = e;
                    }
        }
    }
    gpu_ops_free(dkt); gpu_ops_free(dvt); gpu_ops_free(dq);
    gpu_ops_free(dout); gpu_ops_free(dsc); gpu_ops_free(dpos);
    free_seqs(ks, vs);
    free_seqs(kcs, vcs);
    kv_pool_free(kpc); kv_pool_free(vpc);
    return maxdiff;
}

int main(void) {
    if (gpu_init()) { printf("  SKIP (no GPU: %s)\n", gpu_last_error()); return 0; }
    if (gpu_ops_init()) { printf("  FAIL gpu_ops_init\n"); return 1; }

    // ---- allocator semantics over a device arena ------------------------
    check(kv_pool_new_gpu(0, 4, 8) == NULL && kv_pool_new_gpu(4, 0, 8) == NULL &&
          kv_pool_new_gpu(4, 4, 0) == NULL,
          "reject invalid GPU pool geometry");
    KvPool *cpu = kv_pool_new(4, 2, 8);
    check(cpu && !kv_pool_is_gpu(cpu) && kv_pool_device_base(cpu) == 0,
          "CPU pool reports no device arena");
    kv_pool_free(cpu);

    const size_t RB = 8, PB = 4 * RB; // 4 tokens/page, 32-byte page
    KvPool *g = kv_pool_new_gpu(4, 8, RB);
    check(g != NULL && kv_pool_is_gpu(g) && kv_pool_device_base(g) != 0 &&
          kv_pool_free_blocks(g) == 8 && kv_pool_total_bytes(g) == 256,
          "create device-backed pool");
    if (!g) { printf("     gpu error: %s\n", gpu_last_error()); return 1; }

    unsigned char a[PB], b[PB], c[PB], out[PB];
    fill_block(a, PB, 0x11);
    fill_block(b, PB, 0x77);
    fill_block(c, PB, 0x33);

    KvSeq *s0 = kv_seq_new(g);
    check(s0 && kv_seq_set_len(s0, 4) == 0 && kv_seq_n_blocks(s0) == 1 &&
          kv_pool_free_blocks(g) == 7,
          "sequence allocates a full GPU page");
    int p0 = s0 ? kv_seq_blocks(s0)[0] : -1;
    check(p0 >= 0 && kv_pool_device_base(g) != 0 &&
          kv_pool_block_device(g, p0) != 0 && kv_pool_block_data(g, p0) == NULL,
          "GPU page has a device address and no host pointer");
    check(kv_pool_upload_block(g, p0, a) == 0, "upload bytes into GPU page");
    read_block(g, p0, out);
    check(!memcmp(out, a, PB), "uploaded bytes read back from device page");
    check(kv_pool_upload_block(g, 99, a) != 0 &&
          kv_pool_block_device(g, 99) == 0,
          "upload rejects a free/out-of-range page");
    KvSeq *s1 = kv_seq_fork(s0);
    check(s1 && kv_seq_n_blocks(s1) == 1 && kv_seq_blocks(s1)[0] == p0 &&
          kv_pool_refs(g, p0) == 2,
          "fork shares a full GPU page");
    KvSeq *s2 = kv_seq_fork(s0);
    check(s2 && kv_seq_truncate(s2, 3) == 0 && kv_seq_n_blocks(s2) == 1 &&
          kv_pool_refs(g, p0) == 2,
          "truncating a forked GPU page drops its reference");
    int cow = kv_seq_blocks(s2)[0];
    check(cow != p0 && kv_pool_refs(g, cow) == 1,
          "copy-on-write allocates a private GPU page");
    read_block(g, cow, out);
    check(!memcmp(out, a, PB),
          "copy-on-write copied the page device-to-device");
    kv_pool_upload_block(g, p0, b);
    read_block(g, cow, out);
    check(!memcmp(out, a, PB), "private CoW page is isolated from the shared page");
    read_block(g, kv_seq_blocks(s1)[0], out);
    check(!memcmp(out, b, PB), "shared page sees updates from its owner");

    // Partial tail fork: the clone gets a D2D copy of the partial page.
    KvSeq *s3 = kv_seq_new(g), *s4 = NULL;
    check(s3 && kv_seq_set_len(s3, 6) == 0 && kv_seq_n_blocks(s3) == 2,
          "two-page sequence for partial-tail fork");
    int tail = kv_seq_blocks(s3)[1];
    kv_pool_upload_block(g, tail, c);
    s4 = kv_seq_fork(s3);
    check(s4 && kv_seq_blocks(s4)[0] == kv_seq_blocks(s3)[0] &&
          kv_seq_blocks(s4)[1] != tail &&
          kv_pool_refs(g, tail) == 1,
          "fork copies a partial tail page and shares the full page");
    read_block(g, kv_seq_blocks(s4)[1], out);
    check(!memcmp(out, c, PB), "partial-tail copy has the source bytes");
    kv_pool_upload_block(g, tail, a);
    read_block(g, kv_seq_blocks(s4)[1], out);
    check(!memcmp(out, c, PB), "partial-tail copy stays private after parent write");

    // Device page-table upload: only live entries are written.
    unsigned long long dtab = 0, dchk = 0;
    check(gpu_ops_alloc(4 * 4, &dtab) == 0 && gpu_ops_alloc(4 * 4, &dchk) == 0,
          "allocate device page tables");
    unsigned zeros[4] = { 0 }, got[4] = { 0 };
    gpu_mem_h2d(dchk, zeros, sizeof zeros);
    // s3 has two pages; copy its table to offset 0 and inspect.
    unsigned long long dtab2 = dchk;
    check(kv_seq_upload_table(s3, dtab2, 4) == 0,
          "upload a live sequence table row");
    gpu_mem_d2h(got, dtab2, sizeof got);
    check((int)got[0] == kv_seq_blocks(s3)[0] &&
          (int)got[1] == kv_seq_blocks(s3)[1] && got[2] == 0 && got[3] == 0,
          "table row carries the sequence page ids");
    check(kv_seq_upload_table(s3, dtab2, 1) != 0,
          "table upload rejects a row too small for the sequence");
    gpu_mem_h2d(dtab, zeros, sizeof zeros);
    gpu_ops_free(dtab); gpu_ops_free(dchk);

    kv_seq_free(s0); kv_seq_free(s1); kv_seq_free(s2);
    kv_seq_free(s3); kv_seq_free(s4);
    check(kv_pool_free_blocks(g) == 8, "freeing GPU sequences returns every page");
    kv_pool_free(g);

    // ---- paged attention over directly device-resident pages -----------
    const int KVH = 2, H = 4, D = 8, BPB = 4, NB = 8;
    const size_t f32_rb = (size_t)KVH * D * sizeof(float);
    PagedAttnSpec spec = { .n_head = H, .n_kv_head = KVH, .head_dim = D };
    const size_t q8_rb = paged_q8_row_bytes(&spec);

    KvPool *kg = kv_pool_new_gpu(BPB, NB, f32_rb);
    KvPool *vg = kv_pool_new_gpu(BPB, NB, f32_rb);
    check(kg && vg, "create GPU f32 page pools");
    if (kg && vg) {
        double md = run_attn(kg, vg, 0, 0);
        printf("     maxdiff(f32 GPU pages) = %.3g\n", md);
        check(md >= 0 && md < 1e-4,
              "f32 paged attention matches CPU reference directly from GPU pages");
        md = run_attn(kg, vg, 0, 1);
        printf("     maxdiff(f32 GPU pages, swish) = %.3g\n", md);
        check(md >= 0 && md < 1e-4,
              "f32 swish gate matches CPU reference directly from GPU pages");
    }
    kv_pool_free(kg); kv_pool_free(vg);

    KvPool *kqg = kv_pool_new_gpu(BPB, NB, q8_rb);
    KvPool *vqg = kv_pool_new_gpu(BPB, NB, q8_rb);
    check(kqg && vqg, "create GPU q8 page pools");
    if (kqg && vqg) {
        double md = run_attn(kqg, vqg, 1, 0);
        printf("     maxdiff(q8 GPU pages) = %.3g\n", md);
        check(md >= 0 && md < 1e-4,
              "q8 paged attention matches CPU reference directly from GPU pages");
        md = run_attn(kqg, vqg, 1, 1);
        printf("     maxdiff(q8 GPU pages, swish) = %.3g\n", md);
        check(md >= 0 && md < 1e-4,
              "q8 swish gate matches CPU reference directly from GPU pages");
    }
    kv_pool_free(kqg); kv_pool_free(vqg);

    printf(fails ? "test_gpu_kv_pool: %d FAILED\n"
                 : "test_gpu_kv_pool: all checks passed\n", fails);
    return fails ? 1 : 0;
}
