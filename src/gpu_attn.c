// gpu_attn.c — the full-attention branch, stage by stage.
//
// Split out of forward_gpu.c so the decode and prefill paths share the same
// prep/decode sequence. The q/k/v projections themselves stay with the caller
// (they are GEMVs, not attention), which also keeps the profile boundaries in
// the same place as before the split.
#include "forward_gpu_internal.h"

// ---- paged KV path (KLLM_PAGED=1, phase 1 full resident models) ----------
// Prep normalises+rotates Q in place and writes K/V straight into the page
// row resolved by the device page table at the current S->d_pos. The read-out
// is the paged attention kernel over those device pages (B = 1 per token).
static void gpu_attn_paged_prep(QwModel *m, QwGpu *G, QwGpuState *S, int il,
                                unsigned long long dq, unsigned long long dk,
                                unsigned long long dv) {
    const QwHparams *h = &m->hp;
    QwGpuLayer *GL = &G->layers[il];
    KvPool *kp = S->kpool[il], *vp = S->vpool[il];
    if (!kp || !vp) return;
    const unsigned long long kb = kv_pool_device_base(kp);
    const unsigned long long vb = kv_pool_device_base(vp);
    const unsigned long long kps = kv_pool_block_bytes(kp);
    const unsigned long long vps = kv_pool_block_bytes(vp);
    const unsigned long long rs = kv_pool_row_bytes(kp);
    if (S->paged_kind == 0) {
        gpu_ops_attn_prep_paged_f32(dq, dk, dv, kb, vb, S->d_ktbl[il],
                                    S->d_vtbl[il], GL->d_q_norm, GL->d_k_norm,
                                    G->d_rope, S->d_pos,
                                    h->imrope ? S->d_mpos : 0,
                                    h->rope_sections[0], h->rope_sections[1],
                                    h->rope_sections[2], h->head_dim, h->n_rot,
                                    h->n_head, h->n_head_kv, S->paged_bpb,
                                    kps, vps, rs, h->eps);
    } else {
        gpu_ops_attn_prep_paged_q8(dq, dk, dv, kb, vb, S->d_ktbl[il],
                                   S->d_vtbl[il], GL->d_q_norm, GL->d_k_norm,
                                   G->d_rope, S->d_pos,
                                   h->imrope ? S->d_mpos : 0,
                                   h->rope_sections[0], h->rope_sections[1],
                                   h->rope_sections[2], h->head_dim, h->n_rot,
                                   h->n_head, h->n_head_kv, S->paged_bpb,
                                   kps, vps, rs, h->eps);
    }
}

static void gpu_attn_paged_read(QwModel *m, QwGpuState *S, int il,
                                unsigned long long dq, unsigned long long dout) {
    const QwHparams *h = &m->hp;
    KvPool *kp = S->kpool[il], *vp = S->vpool[il];
    if (!kp || !vp) return;
    const unsigned long long kb = kv_pool_device_base(kp);
    const unsigned long long vb = kv_pool_device_base(vp);
    const unsigned long long kps = kv_pool_block_bytes(kp);
    const unsigned long long vps = kv_pool_block_bytes(vp);
    const unsigned long long rs = kv_pool_row_bytes(kp);
    const int D = h->head_dim, H = h->n_head, KVH = h->n_head_kv;
    const float scale = 1.0f / sqrtf((float)D);
    if (S->paged_kind == 0) {
        gpu_ops_attn_paged_f32(dq, kb, vb, S->d_ktbl[il], S->d_vtbl[il],
                               dout, S->d_scores, S->d_pos, 1, S->paged_max_blocks,
                               S->max_t, D, KVH, H / KVH, H, S->paged_bpb,
                               kps, vps, rs, scale, h->output_gate_type);
    } else {
        gpu_ops_attn_paged_q8(dq, kb, vb, S->d_ktbl[il], S->d_vtbl[il],
                              dout, S->d_scores, S->d_pos, 1, S->paged_max_blocks,
                              S->max_t, D, KVH, H / KVH, H, S->paged_bpb,
                              kps, vps, rs, scale, h->output_gate_type);
    }
}

// One token: norm+rope+KV append, then the attention read-out into S->d_out.
// KV may be f16 or q8; q8 has a split-kernel variant for long contexts.
void gpu_attn_decode_row(QwModel *m, QwGpu *G, QwGpuState *S, int il) {
    const QwHparams *h = &m->hp;
    const int H = h->n_head, KVH = h->n_head_kv, D = h->head_dim;
    QwGpuLayer *GL = &G->layers[il];
    unsigned long long dqg = S->d_qkv;
    unsigned long long dkk = S->d_k;
    unsigned long long dvv = S->d_v;

    if (S->paged) {
        gpu_attn_paged_prep(m, G, S, il, dqg, dkk, dvv);
        PMARK(P_GGEMV);
        gpu_attn_paged_read(m, S, il, dqg, S->d_out);
        PMARK(P_GOPS);
        return;
    }

    if (G->kv_ktype == 0) {
        gpu_ops_attn_prep_mrope(dqg, dkk, dvv, S->d_kcache[il], S->d_vcache[il],
                                GL->d_q_norm, GL->d_k_norm, G->d_rope,
                                S->d_pos, h->imrope ? S->d_mpos : 0, h->rope_sections[0],
                                h->rope_sections[1], h->rope_sections[2],
                                D, h->n_rot, H, KVH, h->eps);
    } else {
        gpu_ops_attn_prep_q8_mrope(dqg, dkk, dvv, S->d_kcache[il], S->d_kscale[il],
                                   S->d_vcache[il], S->d_vscale[il],
                                   GL->d_q_norm, GL->d_k_norm, G->d_rope,
                                   S->d_pos, h->imrope ? S->d_mpos : 0, h->rope_sections[0],
                                   h->rope_sections[1], h->rope_sections[2],
                                   D, h->n_rot, H, KVH, G->kv_vtype, G->kv_ktype, h->eps);
    }
    PMARK(P_GGEMV);

    const int gt = h->output_gate_type;
    if (G->kv_ktype == 0) {
        gpu_ops_attn_decode(dqg, S->d_kcache[il], S->d_vcache[il], S->d_out,
                            S->d_scores, S->d_pos, D, KVH, H / KVH, H, S->max_t,
                            1.0f / sqrtf((float)D), gt);
    } else if (getenv("KLLM_KV_NOSPLIT")) {
        gpu_ops_attn_decode_q8(dqg, S->d_kcache[il], S->d_kscale[il],
                               S->d_vcache[il], S->d_vscale[il], S->d_out,
                               S->d_scores, S->d_pos, D, KVH, H / KVH, H, S->max_t,
                               G->kv_vtype, G->kv_ktype, 1.0f / sqrtf((float)D), gt);
    } else {
        gpu_ops_attn_decode_split_q8(dqg, S->d_kcache[il], S->d_kscale[il],
                                     S->d_vcache[il], S->d_vscale[il],
                                     S->d_apart[il], S->d_aml[il], S->d_out,
                                     S->d_pos, D, KVH, H / KVH, H, S->max_t,
                                     G->kv_vtype, G->kv_ktype, 1.0f / sqrtf((float)D),
                                     S->kv_dchunk, gt);
    }
    PMARK(P_GOPS);
}

// `nb` rows already projected into BB.q / BB.k / BB.v.
//
// The causal KV append must happen for the whole chunk before any read-out, so
// the loop first writes every row into the cache, then decodes the queries in
// one batched launch per group of `S->attn_ng` rows. Each row scans its own
// causal prefix (pos0 + row), and the score stage of the batched kernel is
// strided by token, which is why the q8 path no longer launches per token.
// The f16 KV path keeps the per-token loop; it is opt-in.
void gpu_attn_prefill_rows(QwModel *m, QwGpu *G, QwGpuState *S, int il, int nb,
                           int pos0, const int *mpos) {
    const QwHparams *h = &m->hp;
    const int H = h->n_head, KVH = h->n_head_kv, D = h->head_dim;
    QwGpuLayer *GL = &G->layers[il];
    const float scale = 1.0f / sqrtf((float)D);
    const int gt = h->output_gate_type;
    static _Thread_local int skipd = -1;
    if (skipd < 0) skipd = getenv("KLLM_SKIP_ATTN_DEC") != NULL;
    // Asynchronous uploads keep reading these host rows until the stream
    // reaches the kernels, so every token gets its own storage instead of a
    // reused loop local.
    int pos_h[nb], mpos_h[nb][3];
    for (int j = 0; j < nb; j++) {
        int p = pos0 + j;
        pos_h[j] = p;
        if (mpos) {
            mpos_h[j][0] = mpos[(size_t)j * 3 + 0];
            mpos_h[j][1] = mpos[(size_t)j * 3 + 1];
            mpos_h[j][2] = mpos[(size_t)j * 3 + 2];
        } else {
            mpos_h[j][0] = mpos_h[j][1] = mpos_h[j][2] = p;
        }
    }
    if (S->paged) {
        for (int j = 0; j < nb; j++) {
            gpu_mem_h2d_async(S->d_pos, &pos_h[j], 4);
            gpu_mem_h2d_async(S->d_mpos, mpos_h[j], 12);
            unsigned long long qj = gpu_bb.q + (size_t)j * gpu_bb.dqq * 4;
            unsigned long long kj = gpu_bb.k + (size_t)j * gpu_bb.dkk * 4;
            unsigned long long vj = gpu_bb.v + (size_t)j * gpu_bb.dvv * 4;
            gpu_attn_paged_prep(m, G, S, il, qj, kj, vj);
            if (!skipd) {
                unsigned long long oj = gpu_bb.out + (size_t)j * gpu_bb.dout * 4;
                gpu_attn_paged_read(m, S, il, qj, oj);
            }
        }
        PMARK(P_GOPS);
        return;
    }
    for (int j = 0; j < nb; j++) {
        gpu_mem_h2d_async(S->d_pos, &pos_h[j], 4);
        gpu_mem_h2d_async(S->d_mpos, mpos_h[j], 12);
        unsigned long long qj = gpu_bb.q + (size_t)j * gpu_bb.dqq * 4;
        unsigned long long kj = gpu_bb.k + (size_t)j * gpu_bb.dkk * 4;
        unsigned long long vj = gpu_bb.v + (size_t)j * gpu_bb.dvv * 4;
        if (G->kv_ktype == 0) {
            gpu_ops_attn_prep_mrope(qj, kj, vj, S->d_kcache[il], S->d_vcache[il],
                                    GL->d_q_norm, GL->d_k_norm, G->d_rope,
                                    S->d_pos, h->imrope ? S->d_mpos : 0, h->rope_sections[0],
                                    h->rope_sections[1], h->rope_sections[2],
                                    D, h->n_rot, H, KVH, h->eps);
        } else {
            gpu_ops_attn_prep_q8_mrope(qj, kj, vj, S->d_kcache[il], S->d_kscale[il],
                                       S->d_vcache[il], S->d_vscale[il],
                                       GL->d_q_norm, GL->d_k_norm, G->d_rope,
                                       S->d_pos, h->imrope ? S->d_mpos : 0, h->rope_sections[0],
                                       h->rope_sections[1], h->rope_sections[2],
                                       D, h->n_rot, H, KVH, G->kv_vtype, G->kv_ktype, h->eps);
        }
    }

    if (skipd) { PMARK(P_GOPS); return; }

    if (G->kv_ktype == 0) {
        for (int j = 0; j < nb; j++) {
            gpu_mem_h2d_async(S->d_pos, &pos_h[j], 4);
            unsigned long long qj = gpu_bb.q + (size_t)j * gpu_bb.dqq * 4;
            unsigned long long oj = gpu_bb.out + (size_t)j * gpu_bb.dout * 4;
            gpu_ops_attn_decode(qj, S->d_kcache[il], S->d_vcache[il], oj,
                                S->d_scores, S->d_pos, D, KVH, H / KVH, H,
                                S->max_t, scale, gt);
        }
    } else if (nb < (S->kv_nchunk < 16 ? S->kv_nchunk : 16)) {
        // A handful of queries: split-K has far more blocks than a batched
        // launch, so keep the per-token split path for those (and single
        // tokens). The cap matters for long contexts: kv_nchunk grows with
        // max_t, and comparing nb against it used to route every ordinary
        // prefill chunk through the per-token split path once the cache was
        // large enough. 16 is the chunk count where the batch wins.
        for (int j = 0; j < nb; j++) {
            gpu_mem_h2d_async(S->d_pos, &pos_h[j], 4);
            unsigned long long qj = gpu_bb.q + (size_t)j * gpu_bb.dqq * 4;
            unsigned long long oj = gpu_bb.out + (size_t)j * gpu_bb.dout * 4;
            gpu_ops_attn_decode_split_q8(qj, S->d_kcache[il], S->d_kscale[il],
                                         S->d_vcache[il], S->d_vscale[il],
                                         S->d_apart[il], S->d_aml[il], oj,
                                         S->d_pos, D, KVH, H / KVH, H, S->max_t,
                                         G->kv_vtype, G->kv_ktype, scale, S->kv_chunk, gt);
        }
    } else if (G->kv_ktype == 1 && G->kv_vtype == 1 &&
               D == 256 && H == 8 && KVH == 2 &&
               getenv("KLLM_ATTN_NOTILE") == NULL) {
        // The tiled read-out has a fixed q8/q8 layout: it stages K/V for both
        // KV heads once per block and lets all eight head warps share it, so
        // the chunk is one launch with grid.y rows. Mixed q6 formats fall
        // through to the strided batched kernel. KLLM_ATTN_NOTILE=1 keeps the
        // strided row kernel for A/B.
        gpu_ops_attn_prefill_tile(gpu_bb.q, S->d_kcache[il], S->d_kscale[il],
                                  S->d_vcache[il], S->d_vscale[il], gpu_bb.out,
                                  pos0, nb,
                                  (unsigned long long)gpu_bb.dqq * 4,
                                  (unsigned long long)gpu_bb.dout * 4, scale, gt);
    } else {
        const int ng = S->attn_ng > 0 ? S->attn_ng : 1;
        const unsigned long long qstride = (unsigned long long)gpu_bb.dqq * 4;
        const unsigned long long ostride = (unsigned long long)gpu_bb.dout * 4;
        const unsigned long long scstride =
            (unsigned long long)H * (unsigned long long)S->max_t * 4;
        for (int j0 = 0; j0 < nb; j0 += ng) {
            int g = nb - j0 < ng ? nb - j0 : ng;
            gpu_ops_attn_decode_q8_b(
                gpu_bb.q + (size_t)j0 * gpu_bb.dqq * 4,
                S->d_kcache[il], S->d_kscale[il],
                S->d_vcache[il], S->d_vscale[il],
                gpu_bb.out + (size_t)j0 * gpu_bb.dout * 4, S->d_scores,
                pos0 + j0, D, KVH, H / KVH, H, S->max_t,
                G->kv_vtype, G->kv_ktype, scale, gt, g, qstride, scstride, ostride);
        }
    }
    PMARK(P_GOPS);
}
