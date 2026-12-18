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
    return gpu_run_step_x(m, G, S, token, NULL, pos, NULL, logits, tok_out, with_head);
}

// Supplied embedding row with explicit mrope positions: the vision path's
// way into the GPU text stack. Layers [G->il0, G->il1) run, so this also
// serves a hybrid GPU suffix.
void qw_forward_gpu_embd(QwModel *m, QwGpu *g, QwGpuState *s, const float *embd,
                         int pos, const int mpos[3], float *logits) {
    if (g && s && g->full_ready && qw_gpu_select(g) == 0 && embd)
        gpu_run_step_x(m, g, s, 0, embd, pos, mpos, logits, NULL, 1);
}

void qw_forward_gpu_embd_prefill(QwModel *m, QwGpu *g, QwGpuState *s,
                                 const float *embd, int pos, const int mpos[3]) {
    if (g && s && g->full_ready && qw_gpu_select(g) == 0 && embd)
        gpu_run_step_x(m, g, s, 0, embd, pos, mpos, NULL, NULL, 0);
}

void qw_forward_gpu_suffix(QwModel *m, QwGpu *g, QwGpuState *s, const float *x,
                           int pos, float *logits) {
    if (g && s && g->full_ready && qw_gpu_select(g) == 0)
        gpu_run_step_x(m, g, s, 0, x, pos, NULL, logits, NULL, 1);
}

void qw_forward_gpu_suffix_prefill(QwModel *m, QwGpu *g, QwGpuState *s,
                                   const float *x, int pos) {
    if (g && s && g->full_ready && qw_gpu_select(g) == 0)
        gpu_run_step_x(m, g, s, 0, x, pos, NULL, NULL, NULL, 0);
}

void qw_forward_gpu_suffix_mrope(QwModel *m, QwGpu *g, QwGpuState *s,
                                 const float *x, int pos, const int mpos[3],
                                 float *logits) {
    if (g && s && g->full_ready && qw_gpu_select(g) == 0)
        gpu_run_step_x(m, g, s, 0, x, pos, mpos, logits, NULL, 1);
}

void qw_forward_gpu_suffix_mrope_prefill(QwModel *m, QwGpu *g, QwGpuState *s,
                                         const float *x, int pos,
                                         const int mpos[3]) {
    if (g && s && g->full_ready && qw_gpu_select(g) == 0)
        gpu_run_step_x(m, g, s, 0, x, pos, mpos, NULL, NULL, 0);
}

int qw_forward_gpu_suffix_greedy(QwModel *m, QwGpu *g, QwGpuState *s,
                                 const float *x, int pos) {
    if (!g || !s || !g->full_ready || qw_gpu_select(g)) return -1;
    int tok = -1;
    gpu_run_step_x(m, g, s, 0, x, pos, NULL, NULL, &tok, 1);
    return tok;
}

// Prompt prefill: same step without the LM head (its logits are only needed
// for the last prompt token). Saves the whole n_vocab GEMV per token.
void qw_forward_gpu_prefill(QwModel *m, QwState *st, QwGpu *G, QwGpuState *S,
                            int token, int pos) {
    if (!G || !S || !G->full_ready || qw_gpu_select(G)) {
        static float *tmps[GPU_MAX_SLOTS]; static int caps[GPU_MAX_SLOTS];
        if (!st) return;
        int sl = gpu_slot_current();
        if (sl < 0 || sl >= GPU_MAX_SLOTS) sl = 0;
        if (caps[sl] < m->hp.n_vocab) {
            free(tmps[sl]); tmps[sl] = malloc((size_t)m->hp.n_vocab * 4);
            caps[sl] = tmps[sl] ? m->hp.n_vocab : 0;
        }
        if (tmps[sl]) qw_forward(m, st, token, pos, tmps[sl]);
        return;
    }
    run_step(m, G, S, token, pos, NULL, NULL, 0);
}

void qw_forward_gpu(QwModel *m, QwState *st, QwGpu *G, QwGpuState *S,
                    int token, int pos, float *logits) {
    if (!G || !S || !G->full_ready || qw_gpu_select(G)) {
        if (st) qw_forward(m, st, token, pos, logits);
        return;
    }
    run_step(m, G, S, token, pos, logits, NULL, 1);
}

int qw_forward_gpu_greedy(QwModel *m, QwState *st, QwGpu *G, QwGpuState *S,
                          int token, int pos) {
    if (!G || !S || !G->full_ready || qw_gpu_select(G)) {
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
