// paged_attn.c — exact CPU paged attention over KvPool page tables.
#include "paged_attn.h"

#include <math.h>
#include <stdlib.h>

static const float *kv_row(const KvPool *pool, const KvSeq *seq, int token,
                           int row_floats) {
    int bpb = kv_pool_tokens_per_block(pool);
    int page = token / bpb, off = token % bpb;
    const int *tbl = kv_seq_blocks(seq);
    const float *base = (const float *)kv_pool_block_data(
        (KvPool *)pool, tbl[page]);
    return base + (size_t)off * (size_t)row_floats;
}

static int valid_pool(const KvPool *p, const PagedAttnSpec *sp) {
    if (!p) return 0;
    return kv_pool_row_bytes(p) ==
           (size_t)sp->n_kv_head * (size_t)sp->head_dim * sizeof(float);
}

int paged_attention_cpu(const PagedAttnSpec *spec, int B,
                        const float *q,
                        const KvPool *kpool, const KvPool *vpool,
                        const KvSeq *const *kseq, const KvSeq *const *vseq,
                        const int *qpos, float *out) {
    if (!spec || !q || !kpool || !vpool || !kseq || !vseq || !qpos || !out)
        return -1;
    if (B <= 0 || spec->n_head <= 0 || spec->n_kv_head <= 0 ||
        spec->head_dim <= 0 || spec->n_head % spec->n_kv_head != 0)
        return -1;
    if (!valid_pool(kpool, spec) || !valid_pool(vpool, spec)) return -1;
    const int H = spec->n_head, KVH = spec->n_kv_head, D = spec->head_dim;
    const int group = H / KVH;
    const int rowf = KVH * D;
    const float scale = 1.0f / sqrtf((float)D);

    int max_len = 0;
    for (int b = 0; b < B; b++) {
        if (!kseq[b] || !vseq[b] || qpos[b] < 0) return -1;
        int lim = qpos[b] + 1;
        int need_pages = (lim + kv_pool_tokens_per_block(kpool) - 1) /
                         kv_pool_tokens_per_block(kpool);
        if (kv_seq_n_blocks(kseq[b]) < need_pages ||
            kv_seq_n_blocks(vseq[b]) < need_pages)
            return -1;
        if (lim > max_len) max_len = lim;
    }
    double *sc = malloc((size_t)max_len * sizeof *sc);
    if (!sc) return -1;

    for (int b = 0; b < B; b++) {
        int lim = qpos[b] + 1;
        for (int h = 0; h < H; h++) {
            const float *qh = q + ((size_t)b * H + h) * D;
            const int kvh = h / group;
            double mx = -INFINITY;
            for (int t = 0; t < lim; t++) {
                const float *kt = kv_row(kpool, kseq[b], t, rowf) + kvh * D;
                double dot = 0;
                for (int d = 0; d < D; d++) dot += (double)qh[d] * kt[d];
                sc[t] = dot;
                if (sc[t] > mx) mx = sc[t];
            }
            double sum = 0;
            for (int t = 0; t < lim; t++) {
                sc[t] = exp((sc[t] - mx) * scale);
                sum += sc[t];
            }
            float *oh = out + ((size_t)b * H + h) * D;
            for (int d = 0; d < D; d++) {
                double acc = 0;
                for (int t = 0; t < lim; t++) {
                    const float *vt = kv_row(vpool, vseq[b], t, rowf) + kvh * D;
                    acc += sc[t] * vt[d];
                }
                oh[d] = (float)(acc / sum);
            }
        }
    }
    free(sc);
    return 0;
}
