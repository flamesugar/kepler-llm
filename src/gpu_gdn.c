// gpu_gdn.c — the recurrent (GDN / linear-attention) branch.
//
// Decode runs one token; prefill runs the whole chunk in a handful of batched
// launches. Conv and the delta-rule scan walk the tokens in order inside their
// kernels, so the recurrent state stays bit-for-bit sequential either way.
#include "forward_gpu_internal.h"

// One token: conv+silu, alpha/beta prep, q/k L2 norm, the delta-rule scan,
// the gated output norm, and the ssm_out projection into S->d_attn.
void gpu_gdn_decode_row(QwModel *m, QwGpu *G, QwGpuState *S, int il) {
    const QwHparams *h = &m->hp;
    QwGpuLayer *GL = &G->layers[il];
    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int KEYD = KD * h->ssm_n_group;
    const int CD = KD * h->ssm_n_group * 2 + h->ssm_d_inner;

    PMARK(P_GGEMV);
    // conv_silu and gdn_prep are independent: fuse into one launch on decode.
    if (VH <= 16) {
        gpu_ops_conv_prep_dec(S->d_qkv, S->d_qkv_raw, GL->d_conv1d, S->d_conv_state[il], CD,
                              GL->d_w_alpha, GL->d_w_beta, S->d_xn, GL->d_dt,
                              GL->d_ssm_a, S->d_decay, S->d_bt, VH, h->n_embd);
    } else {
        gpu_ops_conv_silu(S->d_qkv, S->d_qkv_raw, GL->d_conv1d, S->d_conv_state[il], CD);
        gpu_ops_gdn_prep(GL->d_w_alpha, GL->d_w_beta, S->d_xn, GL->d_dt,
                         GL->d_ssm_a, S->d_decay, S->d_bt, VH, h->n_embd);
    }
    // q and k are contiguous (k = q + KEYD floats); the kernel offsets each
    // grid.y row by `stride` bytes, so one launch normalises both.
    gpu_ops_l2norm_n(S->d_qkv, KD, h->ssm_n_group, h->eps, 2, (unsigned long long)KEYD * 4);
    PMARK(P_GOPS);
    gpu_ops_gdn_dev(DPTR(S->gdn_state[il]),
                    S->d_qkv, S->d_qkv + (unsigned long long)KEYD * 4,
                    S->d_qkv + (unsigned long long)2 * KEYD * 4,
                    S->d_decay, S->d_bt, KD, VH, h->ssm_n_group, S->d_out);
    gpu_ops_gated_rmsnorm(S->d_out, S->d_z, GL->d_ssm_norm, VH, KD, h->eps);
    gpu_gemv_dev(&GL->w_ssm_out, S->d_out, S->d_attn);
    PMARK(P_GGEMV);
}

// `nb` rows staged in gpu_bb. One launch per op; grid.y carries the token for
// the per-token steps, the scan itself iterates the rows inside the kernel.
// Optional per-op timing (KLLM_GDN_PROF=1); syncs the stream after each stage,
// so it is for one-off profiling, not the normal path.
static double gdn_t[6];
static int gdn_p = -1;
static double gdn_t0;
#define GP(i) do { if (gdn_p) { gpu_stream_sync(); double _t = kllm_now_ms(); \
    gdn_t[i] += _t - gdn_t0; gdn_t0 = _t; } } while (0)

void gpu_gdn_prefill_rows(QwModel *m, QwGpu *G, QwGpuState *S, int il, int nb) {
    const QwHparams *h = &m->hp;
    QwGpuLayer *GL = &G->layers[il];
    const int KD = h->ssm_d_state, VH = h->ssm_dt_rank;
    const int KEYD = KD * h->ssm_n_group;
    const int CD = KEYD * 2 + h->ssm_d_inner;
    BatchBuf *B = &gpu_bb;
    if (gdn_p < 0) gdn_p = getenv("KLLM_GDN_PROF") != NULL;
    if (gdn_p) { gpu_stream_sync(); gdn_t0 = kllm_now_ms(); }

    gpu_ops_conv_silu_n(B->qkv, B->qkv_raw, GL->d_conv1d, S->d_conv_state[il],
                        CD, nb, (unsigned long long)B->dqr * 4,
                        (unsigned long long)B->dq * 4);
    GP(0);
    gpu_ops_gdn_prep_b(GL->d_w_alpha, GL->d_w_beta, B->xn, GL->d_dt,
                       GL->d_ssm_a, B->decay, B->bt, VH, h->n_embd, nb,
                       (unsigned long long)B->dxn * 4,
                       (unsigned long long)B->ddec * 4);
    GP(1);
    gpu_ops_l2norm_n(B->qkv, KD, h->ssm_n_group, h->eps, nb,
                     (unsigned long long)B->dq * 4);
    GP(2);
    gpu_ops_l2norm_n(B->qkv + (unsigned long long)KEYD * 4, KD,
                     h->ssm_n_group, h->eps, nb,
                     (unsigned long long)B->dq * 4);
    GP(3);
    gpu_ops_gdn_dev_n(DPTR(S->gdn_state[il]), B->qkv,
                      B->qkv + (unsigned long long)KEYD * 4,
                      B->qkv + (unsigned long long)2 * KEYD * 4,
                      B->decay, B->bt, KD, VH, h->ssm_n_group, B->out,
                      nb, (unsigned long long)B->dq * 4,
                      (unsigned long long)B->ddec * 4,
                      (unsigned long long)B->dout * 4);
    GP(4);
    gpu_ops_gated_rmsnorm_n(B->out, B->z, GL->d_ssm_norm, VH, KD, h->eps, nb,
                            (unsigned long long)B->dout * 4,
                            (unsigned long long)B->dz * 4);
    GP(5);
    PMARK(P_GOPS);
    gpu_prefill_gemv(&GL->w_ssm_out, B->out, B->attn, nb);
    PMARK(P_GGEMV);
    if (gdn_p && (il == G->il1 - 1 || !m->layers[il + 1].is_recr)) {
        fprintf(stderr, "[gdn] conv=%.1f prep=%.1f l2a=%.1f l2b=%.1f scan=%.1f gated=%.1f\n",
                gdn_t[0], gdn_t[1], gdn_t[2], gdn_t[3], gdn_t[4], gdn_t[5]);
        for (int i = 0; i < 6; i++) gdn_t[i] = 0;
    }
}
