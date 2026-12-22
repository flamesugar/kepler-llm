// paged_ops_internal.h — typed launch helpers for the GPU paged KV kernels.
//
// Both the single-token dense decode/prefill path (gpu_attn.c) and the B-row
// paged batch path (gpu_batch.c) build the same paged prep/read arguments and
// dispatch between f32 and packed-q8 kernels. The structs keep that contract
// explicit and the fill/launch helpers avoid duplicating field packing.
#ifndef KLLM_PAGED_OPS_INTERNAL_H
#define KLLM_PAGED_OPS_INTERNAL_H

#include "gpu_ops.h"
#include "gpu_model.h"
#include "kv_pool.h"

#include <math.h>
#include <string.h>

typedef struct {
    int kind;                       // 0 = f32 rows, 1 = packed q8 rows
    unsigned long long q, k, v;
    unsigned long long kblocks, vblocks;
    unsigned long long ktable, vtable;
    unsigned long long qw, kw, rope;
    unsigned long long pos, mpos;
    int s0, s1, s2;
    int hd, nrot, nhead, nkv, bpb;
    int B, max_blocks;
    unsigned long long kpage_stride, vpage_stride, row_stride;
    unsigned long long qstride, kstride, vstride;
    float eps;
} PagedPrepArgs;

typedef struct {
    int kind;                       // 0 = f32 rows, 1 = packed q8 rows
    unsigned long long q;
    unsigned long long kblocks, vblocks;
    unsigned long long ktable, vtable;
    unsigned long long out, scores, qpos;
    int B, max_blocks, max_t;
    int hd, nkv, rep, nhead, bpb;
    unsigned long long kpage_stride, vpage_stride, row_stride, out_stride;
    float scale;
    int gate_type;
} PagedReadArgs;

static inline void paged_prep_fill(PagedPrepArgs *a,
                                   const QwModel *m, const QwGpu *G, int il,
                                   int kind, int B, int max_blocks, int bpb,
                                   const KvPool *kp, const KvPool *vp,
                                   unsigned long long q, unsigned long long k,
                                   unsigned long long v,
                                   unsigned long long ktable,
                                   unsigned long long vtable,
                                   unsigned long long pos,
                                   unsigned long long mpos,
                                   unsigned long long qstride,
                                   unsigned long long kstride,
                                   unsigned long long vstride) {
    const QwHparams *h = &m->hp;
    const QwGpuLayer *GL = &G->layers[il];
    memset(a, 0, sizeof *a);
    a->kind = kind;
    a->q = q;
    a->k = k;
    a->v = v;
    if (kp) {
        a->kblocks = kv_pool_device_base(kp);
        a->kpage_stride = kv_pool_block_bytes(kp);
        a->row_stride = kv_pool_row_bytes(kp);
    }
    if (vp) {
        a->vblocks = kv_pool_device_base(vp);
        a->vpage_stride = kv_pool_block_bytes(vp);
        if (!a->row_stride) a->row_stride = kv_pool_row_bytes(vp);
    }
    a->ktable = ktable;
    a->vtable = vtable;
    a->qw = GL->d_q_norm;
    a->kw = GL->d_k_norm;
    a->rope = G->d_rope;
    a->pos = pos;
    a->mpos = mpos;
    a->s0 = h->rope_sections[0];
    a->s1 = h->rope_sections[1];
    a->s2 = h->rope_sections[2];
    a->hd = h->head_dim;
    a->nrot = h->n_rot;
    a->nhead = h->n_head;
    a->nkv = h->n_head_kv;
    a->bpb = bpb;
    a->B = B;
    a->max_blocks = max_blocks;
    a->qstride = qstride;
    a->kstride = kstride;
    a->vstride = vstride;
    a->eps = h->eps;
}

static inline int paged_prep_launch(const PagedPrepArgs *a) {
    if (a->kind == 0)
        return gpu_ops_attn_prep_paged_f32(
            a->q, a->k, a->v, a->kblocks, a->vblocks, a->ktable, a->vtable,
            a->qw, a->kw, a->rope, a->pos, a->mpos, a->s0, a->s1, a->s2,
            a->hd, a->nrot, a->nhead, a->nkv, a->bpb, a->B, a->max_blocks,
            a->kpage_stride, a->vpage_stride, a->row_stride, a->qstride,
            a->kstride, a->vstride, a->eps);
    return gpu_ops_attn_prep_paged_q8(
        a->q, a->k, a->v, a->kblocks, a->vblocks, a->ktable, a->vtable,
        a->qw, a->kw, a->rope, a->pos, a->mpos, a->s0, a->s1, a->s2,
        a->hd, a->nrot, a->nhead, a->nkv, a->bpb, a->B, a->max_blocks,
        a->kpage_stride, a->vpage_stride, a->row_stride, a->qstride,
        a->kstride, a->vstride, a->eps);
}

static inline void paged_read_fill(PagedReadArgs *a, const QwModel *m,
                                   int kind, const KvPool *kp,
                                   const KvPool *vp, int B, int max_blocks,
                                   int bpb, int max_t,
                                   unsigned long long ktable,
                                   unsigned long long vtable,
                                   unsigned long long q,
                                   unsigned long long out,
                                   unsigned long long scores,
                                   unsigned long long qpos,
                                   unsigned long long out_stride) {
    const QwHparams *h = &m->hp;
    memset(a, 0, sizeof *a);
    a->kind = kind;
    a->q = q;
    if (kp) {
        a->kblocks = kv_pool_device_base(kp);
        a->kpage_stride = kv_pool_block_bytes(kp);
        a->row_stride = kv_pool_row_bytes(kp);
    }
    if (vp) {
        a->vblocks = kv_pool_device_base(vp);
        a->vpage_stride = kv_pool_block_bytes(vp);
        if (!a->row_stride) a->row_stride = kv_pool_row_bytes(vp);
    }
    a->ktable = ktable;
    a->vtable = vtable;
    a->out = out;
    a->scores = scores;
    a->qpos = qpos;
    a->B = B;
    a->max_blocks = max_blocks;
    a->max_t = max_t;
    a->hd = h->head_dim;
    a->nkv = h->n_head_kv;
    a->nhead = h->n_head;
    a->rep = h->n_head / h->n_head_kv;
    a->bpb = bpb;
    a->out_stride = out_stride;
    a->scale = 1.0f / sqrtf((float)h->head_dim);
    a->gate_type = h->output_gate_type;
}

static inline int paged_read_launch(const PagedReadArgs *a) {
    if (a->kind == 0)
        return gpu_ops_attn_paged_f32(
            a->q, a->kblocks, a->vblocks, a->ktable, a->vtable, a->out,
            a->scores, a->qpos, a->B, a->max_blocks, a->max_t, a->hd,
            a->nkv, a->rep, a->nhead, a->bpb, a->kpage_stride,
            a->vpage_stride, a->row_stride, a->out_stride, a->scale,
            a->gate_type);
    return gpu_ops_attn_paged_q8(
        a->q, a->kblocks, a->vblocks, a->ktable, a->vtable, a->out,
        a->scores, a->qpos, a->B, a->max_blocks, a->max_t, a->hd, a->nkv,
        a->rep, a->nhead, a->bpb, a->kpage_stride, a->vpage_stride,
        a->row_stride, a->out_stride, a->scale, a->gate_type);
}

#endif
