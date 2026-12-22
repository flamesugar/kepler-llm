// gpu_decode.c — the one-token decode graph.
//
// Everything runs on the device; the host only ships the embedding and the
// position in and pulls logits (or a single argmax index) out. The launch
// sequence is captured into a CUDA graph once and replayed per token.
#include "forward_gpu_internal.h"

// FFN of one layer on the CPU. Used by the priority loader when the layer's
// attention/GDN fits on the device but its FFN did not. The hidden state is
// already in d_x (attention residual applied); we round-trip E floats, run the
// three host GEMVs and upload the result.
void gpu_ffn_cpu(QwModel *m, QwGpu *G, QwGpuState *S, int il) {
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;
    QwLayer *L = &m->layers[il];
    // Per-slot host scratch: a pipelined stage runs on a worker thread, and
    // ephemeral threads must not own heap allocations that would leak on exit.
    static float *xs[GPU_MAX_SLOTS], *xns[GPU_MAX_SLOTS], *fgs[GPU_MAX_SLOTS];
    static float *fus[GPU_MAX_SLOTS], *ys[GPU_MAX_SLOTS];
    static int capEs[GPU_MAX_SLOTS], capFs[GPU_MAX_SLOTS];
    int sl = gpu_slot_current();
    if (sl < 0 || sl >= GPU_MAX_SLOTS) sl = 0;
    if (capEs[sl] < E) { free(xs[sl]); free(xns[sl]); free(ys[sl]);
                         xs[sl] = malloc((size_t)E * 4);
                         xns[sl] = malloc((size_t)E * 4);
                         ys[sl] = malloc((size_t)E * 4);
                         capEs[sl] = (xs[sl] && xns[sl] && ys[sl]) ? E : 0; }
    if (capFs[sl] < F) { free(fgs[sl]); free(fus[sl]);
                         fgs[sl] = malloc((size_t)F * 4);
                         fus[sl] = malloc((size_t)F * 4);
                         capFs[sl] = (fgs[sl] && fus[sl]) ? F : 0; }
    float *x = xs[sl], *xn = xns[sl], *y = ys[sl], *fg = fgs[sl], *fu = fus[sl];
    if (!x || !xn || !y || !fg || !fu) return;
    gpu_stream_sync();
    if (gpu_mem_d2h(x, S->d_x, (size_t)E * 4)) return;

    double ss = 0;
    for (int i = 0; i < E; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / E) + h->eps);
    for (int i = 0; i < E; i++) xn[i] = x[i] * inv * (L->post_attention_norm ? L->post_attention_norm[i] : 1.0f);

    qf_gemv_cpu(&L->w_ffn_gate, xn, fg);
    qf_gemv_cpu(&L->w_ffn_up, xn, fu);
    for (int i = 0; i < F; i++) fg[i] = (fg[i] / (1.0f + expf(-fg[i]))) * fu[i];
    qf_gemv_cpu(&L->w_ffn_down, fg, y);
    for (int i = 0; i < E; i++) x[i] += y[i];
    gpu_mem_h2d(S->d_x, x, (size_t)E * 4);
}

// Launch one decode step. No host reads, no sync: safe to capture in a graph.
void gpu_emit_token(QwModel *m, QwGpu *G, QwGpuState *S, int with_head) {
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;

    if (prof_on) { gpu_stream_sync(); _pt = kllm_now_ms(); }
    // Each residual add is fused with the following RMS norm (attn -> post_norm
    // inside a layer, FFN -> next layer's attn_norm or final output_norm) when
    // the target norm weight is resident, saving one launch per pair.
    int xn_ready = 0;
    qw_gpu_stream_pass_begin(G);
    for (int il = G->il0; il < G->il1; il++) {
        QwLayer *L = &m->layers[il];
        QwGpuLayer *GL = &G->layers[il];
        qw_gpu_stream_layer_begin(G, il);

        if (!xn_ready)
            gpu_ops_rmsnorm(S->d_x, GL->d_attn_norm, S->d_xn, E, h->eps);

        if (L->is_recr) {
            gpu_gemv_dev(&GL->wqkv, S->d_xn, S->d_qkv_raw);
            gpu_gemv_dev(&GL->wgate, S->d_xn, S->d_z);
            gpu_gdn_decode_row(m, G, S, il);
        } else {
            // [q_0..q_{H-1}|gate_0..gate_{H-1}] out of the deinterleaved wq;
            // the attention kernels form the sigmoid gate themselves.
            gpu_gemv_dev(&GL->wq, S->d_xn, S->d_qkv);
            gpu_gemv_dev(&GL->wk, S->d_xn, S->d_k);
            gpu_gemv_dev(&GL->wv, S->d_xn, S->d_v);
            gpu_attn_decode_row(m, G, S, il);
            gpu_gemv_dev(&GL->wo, S->d_out, S->d_attn);
            PMARK(P_GGEMV);
        }
        if (GL->ffn_ready) {
            gpu_ops_add_rmsnorm(S->d_x, S->d_attn, GL->d_post_norm, S->d_xn, E, h->eps);
        } else {
            gpu_ops_add(S->d_x, S->d_x, S->d_attn, E);
        }
        PMARK(P_ATTN);

        xn_ready = 0;
        if (GL->ffn_ready) {
            gpu_gemv_dev(&GL->w_ffn_gate, S->d_xn, S->d_fg);
            gpu_gemv_dev(&GL->w_ffn_up, S->d_xn, S->d_fu);
            PMARK(P_GGEMV);
            gpu_ops_silu_mul(S->d_fg, S->d_fu, F);
            PMARK(P_GOPS);
            gpu_gemv_dev(&GL->w_ffn_down, S->d_fg, S->d_attn);
            unsigned long long next_norm = 0;
            if (il + 1 < G->il1) {
                if (!G->streamed) next_norm = G->layers[il + 1].d_attn_norm;
            } else if (with_head && G->has_head) {
                next_norm = G->d_output_norm;
            }
            if (next_norm) {
                gpu_ops_add_rmsnorm(S->d_x, S->d_attn, next_norm, S->d_xn, E, h->eps);
                xn_ready = 1;
            } else {
                gpu_ops_add(S->d_x, S->d_x, S->d_attn, E);
            }
        } else {
            gpu_ffn_cpu(m, G, S, il);
        }
        PMARK(P_FFN);
        qw_gpu_stream_layer_end(G, il);
    }

    if (with_head && G->has_head) {
        if (!xn_ready)
            gpu_ops_rmsnorm(S->d_x, G->d_output_norm, S->d_xn, E, h->eps);
        GpuTensor *head = G->has_output ? &G->out_head : &G->tok_embd;
        gpu_gemv_dev(head, S->d_xn, S->d_logits);
        gpu_ops_argmax(S->d_logits, S->d_arg_val, S->d_arg_idx, h->n_vocab);
        PMARK(P_HEAD);
    }
}

// Shared step: run/capture the token graph, then copy out exactly what the
// caller asked for. Greedy decoding transfers 4 bytes instead of n_vocab*4.
int gpu_run_step_x(QwModel *m, QwGpu *G, QwGpuState *S, int token,
                   const float *xsrc, int pos, const int *mpos, float *logits,
                   int *tok_out, int with_head) {
    const QwHparams *h = &m->hp;
    const int E = h->n_embd;
    double _t0 = kllm_now_ms();

    static float *xhs[GPU_MAX_SLOTS];
    static _Thread_local int pos_src;
    static _Thread_local int no_graph = -1;
    int hsl = gpu_slot_current();
    if (hsl < 0 || hsl >= GPU_MAX_SLOTS) hsl = 0;
    if (!xhs[hsl]) xhs[hsl] = malloc((size_t)m->hp.n_embd * 4);
    float *xh = xhs[hsl];
    if (!xh) return -1;
    if (S->paged && qw_gpu_state_reserve(S, pos + 1)) return -1;
    if (no_graph < 0) {
        no_graph = getenv("KLLM_NOGRAPH") != NULL;
        const char *pv = getenv("KLLM_PROF");
        if (pv && atoi(pv) >= 2) { prof_on = 1; no_graph = 1; }
    }
    // A CPU FFN inside the chain does host round-trips, which cannot be
    // captured into a CUDA graph, so that mode always runs eagerly. Streamed
    // layers issue host-side copies and pointer updates per layer, so they
    // are eager too.
    if (!G->ffn_all || G->streamed) no_graph = 1;

    if (xsrc) {
        gpu_mem_h2d_async(S->d_x, xsrc, (size_t)E * 4);
    } else {
        qw_embed_row(m, token, xh);
        gpu_mem_h2d_async(S->d_x, xh, (size_t)E * 4);
    }
    pos_src = pos;
    int mp[3] = { pos, pos, pos };
    if (mpos) { mp[0] = mpos[0]; mp[1] = mpos[1]; mp[2] = mpos[2]; }
    gpu_mem_h2d_async(S->d_pos, &pos_src, 4);
    gpu_mem_h2d_async(S->d_mpos, mp, 12);

    int slot = with_head ? 0 : 1;
    if (S->paged) {
        // Paged KV writes go through per-token page tables and the phase-1
        // path is eager; do not capture it into the dense replay graph.
        gpu_emit_token(m, G, S, with_head);
    } else if (no_graph) {
        gpu_emit_token(m, G, S, with_head);
    } else {
        if (!gpu_graph_active(&S->graphs, slot)) {
            if (gpu_capture_begin(&S->graphs, slot)) {
                // Capture needs its own stream; the per-shape tuner may have
                // made that impossible in this context. Fall back to eager
                // launches (a few % slower) instead of dying.
                static _Thread_local int warned;
                if (!warned) { warned = 1; fprintf(stderr, "graphs unavailable; running eagerly\n"); }
                no_graph = 1;
                gpu_emit_token(m, G, S, with_head);
            } else if ((gpu_emit_token(m, G, S, with_head), 0) || gpu_capture_end(&S->graphs, slot)) {
                // Instantiation can fail when the weights leave only a few MB
                // free (a 21/24-layer split on a 2 GB card is one example).
                // Capture records work without executing it, so the state is
                // unchanged; rerun this step eagerly instead of dying.
                static _Thread_local int warned;
                if (!warned) {
                    warned = 1;
                    fprintf(stderr, "capture: %s; running eagerly\n", gpu_last_error());
                }
                no_graph = 1;
                gpu_emit_token(m, G, S, with_head);
            }
        }
        if (!no_graph && gpu_graph_launch(&S->graphs, slot)) {
            fprintf(stderr, "graph: %s\n", gpu_last_error());
            exit(1);
        }
    }
    if (logits) gpu_mem_d2h_async(logits, S->d_logits, (size_t)h->n_vocab * 4);
    if (tok_out) gpu_mem_d2h_async(tok_out, S->d_arg_idx, 4);
    gpu_stream_sync();

    if (getenv("KLLM_PROF") && !prof_on)
        fprintf(stderr, "[gpu] token %.2f ms\n", kllm_dt_ms(_t0));
    if (prof_on) {
        double tot = 0;
        for (int i = 0; i < P_N; i++) tot += prof_ms[i];
        fprintf(stderr, "[gpu] %.2f ms/token |", kllm_dt_ms(_t0));
        for (int i = 0; i < P_N; i++) {
            fprintf(stderr, " %s=%.2f(%.0f%%)", pname[i], prof_ms[i], 100.0 * prof_ms[i] / tot);
            prof_ms[i] = 0;
        }
        fprintf(stderr, "\n");
    }
    return 0;
}

