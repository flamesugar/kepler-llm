// forward_gpu.c — public GPU forward entry points.
//
// The graph itself is split by stage: gpu_decode.c (one-token decode),
// gpu_prefill.c (batched prompt prefill), gpu_gdn.c and gpu_attn.c (the two
// per-layer branches shared by both). This file owns the profile counters and
// the small dispatch between the GPU path and the CPU fallback.
#include "forward_gpu_internal.h"

// KLLM_PROF=2: sync after every stage and attribute wall time (disables graphs).
double prof_ms[P_N];
int prof_on;
const char *pname[P_N] = { "attn_add", "ffn_down", "proj_gemv", "gdn_ops", "norm_elt", "head" };
double _pt;

static int run_step(QwModel *m, QwGpu *G, QwGpuState *S, int token, int pos,
                    float *logits, int *tok_out, int with_head) {
    return gpu_run_step_x(m, G, S, token, NULL, pos, logits, tok_out, with_head);
}

void qw_forward_gpu_suffix(QwModel *m, QwGpu *g, QwGpuState *s, const float *x,
                           int pos, float *logits) {
    if (g && s && g->full_ready) gpu_run_step_x(m, g, s, 0, x, pos, logits, NULL, 1);
}

void qw_forward_gpu_suffix_prefill(QwModel *m, QwGpu *g, QwGpuState *s,
                                   const float *x, int pos) {
    if (g && s && g->full_ready) gpu_run_step_x(m, g, s, 0, x, pos, NULL, NULL, 0);
}

int qw_forward_gpu_suffix_greedy(QwModel *m, QwGpu *g, QwGpuState *s,
                                 const float *x, int pos) {
    if (!g || !s || !g->full_ready) return -1;
    int tok = -1;
    gpu_run_step_x(m, g, s, 0, x, pos, NULL, &tok, 1);
    return tok;
}

// Prompt prefill: same step without the LM head (its logits are only needed
// for the last prompt token). Saves the whole n_vocab GEMV per token.
void qw_forward_gpu_prefill(QwModel *m, QwState *st, QwGpu *G, QwGpuState *S,
                            int token, int pos) {
    if (!G || !S || !G->full_ready) {
        static float *tmp; static int cap;
        if (!st) return;
        if (cap < m->hp.n_vocab) { free(tmp); tmp = malloc((size_t)m->hp.n_vocab * 4); cap = m->hp.n_vocab; }
        if (tmp) qw_forward(m, st, token, pos, tmp);
        return;
    }
    run_step(m, G, S, token, pos, NULL, NULL, 0);
}

void qw_forward_gpu(QwModel *m, QwState *st, QwGpu *G, QwGpuState *S,
                    int token, int pos, float *logits) {
    if (!G || !S || !G->full_ready) { if (st) qw_forward(m, st, token, pos, logits); return; }
    run_step(m, G, S, token, pos, logits, NULL, 1);
}

int qw_forward_gpu_greedy(QwModel *m, QwState *st, QwGpu *G, QwGpuState *S,
                          int token, int pos) {
    if (!G || !S || !G->full_ready) {
        if (!st) return -1;
        float *l = malloc((size_t)m->hp.n_vocab * 4);
        qw_forward(m, st, token, pos, l);
        int bi = 0;
        for (int i = 1; i < m->hp.n_vocab; i++) if (l[i] > l[bi]) bi = i;
        free(l);
        return bi;
    }
    int tok = -1;
    run_step(m, G, S, token, pos, NULL, &tok, 1);
    return tok;
}
