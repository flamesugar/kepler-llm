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
void gpu_ffn_cpu(QwModel *m, QwGpu *G, int il) {
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;
    QwLayer *L = &m->layers[il];
    static float *x, *xn, *fg, *fu, *y;
    static int capE, capF;
    if (capE < E) { free(x); free(xn); free(y); x = malloc((size_t)E * 4);
                    xn = malloc((size_t)E * 4); y = malloc((size_t)E * 4);
                    capE = (x && xn && y) ? E : 0; }
    if (capF < F) { free(fg); free(fu); fg = malloc((size_t)F * 4);
                    fu = malloc((size_t)F * 4); capF = (fg && fu) ? F : 0; }
    if (!x || !xn || !y || !fg || !fu) return;
    gpu_stream_sync();
    if (gpu_mem_d2h(x, G->d_x, (size_t)E * 4)) return;

    double ss = 0;
    for (int i = 0; i < E; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / E) + h->eps);
    for (int i = 0; i < E; i++) xn[i] = x[i] * inv * (L->post_attention_norm ? L->post_attention_norm[i] : 1.0f);

    qf_gemv_cpu(&L->w_ffn_gate, xn, fg);
    qf_gemv_cpu(&L->w_ffn_up, xn, fu);
    for (int i = 0; i < F; i++) fg[i] = (fg[i] / (1.0f + expf(-fg[i]))) * fu[i];
    qf_gemv_cpu(&L->w_ffn_down, fg, y);
    for (int i = 0; i < E; i++) x[i] += y[i];
    gpu_mem_h2d(G->d_x, x, (size_t)E * 4);
}

// Launch one decode step. No host reads, no sync: safe to capture in a graph.
void gpu_emit_token(QwModel *m, QwGpu *G, int with_head) {
    const QwHparams *h = &m->hp;
    const int E = h->n_embd, F = h->n_ff;

    if (prof_on) { gpu_stream_sync(); _pt = kllm_now_ms(); }
    for (int il = G->il0; il < G->il1; il++) {
        QwLayer *L = &m->layers[il];
        QwGpuLayer *GL = &G->layers[il];

        gpu_ops_rmsnorm(G->d_x, GL->d_attn_norm, G->d_xn, E, h->eps);

        if (L->is_recr) {
            gpu_gemv_dev(&GL->wqkv, G->d_xn, G->d_qkv_raw);
            gpu_gemv_dev(&GL->wgate, G->d_xn, G->d_z);
            gpu_gdn_decode_row(m, G, il);
        } else {
            // [q_0..q_{H-1}|gate_0..gate_{H-1}] out of the deinterleaved wq;
            // the attention kernels form the sigmoid gate themselves.
            gpu_gemv_dev(&GL->wq, G->d_xn, G->d_qkv);
            gpu_gemv_dev(&GL->wk, G->d_xn, G->d_k);
            gpu_gemv_dev(&GL->wv, G->d_xn, G->d_v);
            gpu_attn_decode_row(m, G, il);
            gpu_gemv_dev(&GL->wo, G->d_out, G->d_attn);
            PMARK(P_GGEMV);
        }
        gpu_ops_add(G->d_x, G->d_x, G->d_attn, E);
        PMARK(P_ATTN);

        gpu_ops_rmsnorm(G->d_x, GL->d_post_norm, G->d_xn, E, h->eps);
        if (GL->ffn_ready) {
            gpu_gemv_dev(&GL->w_ffn_gate, G->d_xn, G->d_fg);
            gpu_gemv_dev(&GL->w_ffn_up, G->d_xn, G->d_fu);
            PMARK(P_GGEMV);
            gpu_ops_silu_mul(G->d_fg, G->d_fu, F);
            PMARK(P_GOPS);
            gpu_gemv_dev(&GL->w_ffn_down, G->d_fg, G->d_attn);
            gpu_ops_add(G->d_x, G->d_x, G->d_attn, E);
        } else {
            gpu_ffn_cpu(m, G, il);
        }
        PMARK(P_FFN);
    }

    if (with_head && G->has_head) {
        gpu_ops_rmsnorm(G->d_x, G->d_output_norm, G->d_xn, E, h->eps);
        GpuTensor *head = G->has_output ? &G->out_head : &G->tok_embd;
        gpu_gemv_dev(head, G->d_xn, G->d_logits);
        gpu_ops_argmax(G->d_logits, G->d_arg_val, G->d_arg_idx, h->n_vocab);
        PMARK(P_HEAD);
    }
}

// Shared step: run/capture the token graph, then copy out exactly what the
// caller asked for. Greedy decoding transfers 4 bytes instead of n_vocab*4.
int gpu_run_step_x(QwModel *m, QwGpu *G, int token, const float *xsrc, int pos,
                   float *x_out, float *logits, int *tok_out, int with_head) {
    if (!G || gpu_select_slot(G->dev_slot)) return -1;
    const QwHparams *h = &m->hp;
    const int E = h->n_embd;
    double _t0 = kllm_now_ms();

    static _Thread_local float *xh;
    static _Thread_local int xh_cap;
    static _Thread_local int pos_src;
    static int no_graph = -1;
    if (xh_cap < E) { free(xh); xh = malloc((size_t)E * 4); xh_cap = xh ? E : 0; }
    if (no_graph < 0) {
        no_graph = getenv("KLLM_NOGRAPH") != NULL;
        const char *pv = getenv("KLLM_PROF");
        if (pv && atoi(pv) >= 2) { prof_on = 1; no_graph = 1; }
    }
    // A CPU FFN inside the chain does host round-trips, which cannot be
    // captured into a CUDA graph, so that mode always runs eagerly.
    if (!G->ffn_all) no_graph = 1;

    if (xsrc) {
        gpu_mem_h2d_async(G->d_x, xsrc, (size_t)E * 4);
    } else {
        qw_embed_row(m, token, xh);
        gpu_mem_h2d_async(G->d_x, xh, (size_t)E * 4);
    }
    pos_src = pos;
    gpu_mem_h2d_async(G->d_pos, &pos_src, 4);

    int slot = with_head ? 0 : 1;
    if (no_graph) {
        gpu_emit_token(m, G, with_head);
    } else {
        if (!gpu_graph_active(&G->graphs, slot)) {
            if (gpu_capture_begin(&G->graphs, slot)) {
                // Capture needs its own stream; the per-shape tuner may have
                // made that impossible in this context. Fall back to eager
                // launches (a few % slower) instead of dying.
                static int warned;
                if (!warned) { warned = 1; fprintf(stderr, "graphs unavailable; running eagerly\n"); }
                no_graph = 1;
                gpu_emit_token(m, G, with_head);
            } else if ((gpu_emit_token(m, G, with_head), 0) || gpu_capture_end(&G->graphs, slot)) {
                // Instantiation can fail when the weights leave only a few MB
                // free (a 21/24-layer split on a 2 GB card is one example).
                // Capture records work without executing it, so the state is
                // unchanged; rerun this step eagerly instead of dying.
                static int warned;
                if (!warned) {
                    warned = 1;
                    fprintf(stderr, "capture: %s; running eagerly\n", gpu_last_error());
                }
                no_graph = 1;
                gpu_emit_token(m, G, with_head);
            }
        }
        if (!no_graph && gpu_graph_launch(&G->graphs, slot)) {
            fprintf(stderr, "graph: %s\n", gpu_last_error());
            exit(1);
        }
    }
    if (x_out)   gpu_mem_d2h_async(x_out, G->d_x, (size_t)E * 4);
    if (logits)  gpu_mem_d2h_async(logits, G->d_logits, (size_t)h->n_vocab * 4);
    if (tok_out) gpu_mem_d2h_async(tok_out, G->d_arg_idx, 4);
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

