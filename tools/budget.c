// budget.c — where the bytes per decode token actually go.
//
// Every quantized matrix is read once per token; the recurrent state and the
// KV cache add traffic that is not in the weight file. This prints the internal
// (post-repack, padded) byte counts, not the GGUF file sizes.
#include "model.h"
#include "gpu_model.h"
#include "gpu.h"
#include "gpu_pool.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t by_fmt[QF_NFMT];

static size_t qt_bytes(const QTensor *t) {
    if (!t || !t->q) return 0;
    size_t n = (size_t)t->Mp * t->nb;
    size_t b = 0;
    switch (t->fmt) {
        case QF_Q4:  b = n * 2 + n * 16; break;
        case QF_Q4K: b = n * 4 + n * 16; break;
        case QF_Q5K: b = n * 4 + (size_t)t->Mp * t->K; break;
        case QF_Q6K: b = n * 2 + (size_t)t->Mp * t->K; break;
        case QF_Q8:  b = n * 2 + (size_t)t->Mp * t->K; break;
        default:     b = (size_t)t->Mp * t->K * 4; break;
    }
    if (t->fmt < QF_NFMT) by_fmt[t->fmt] += b;
    return b;
}
static size_t qt_bytes_unused(const QTensor *t) {
    size_t n = (size_t)t->Mp * t->nb;
    switch (t->fmt) {
        case QF_Q4:  return n * 2 + n * 16;
        case QF_Q4K: return n * 4 + n * 16;
        case QF_Q5K: return n * 4 + (size_t)t->Mp * t->K;
        case QF_Q6K: return n * 2 + (size_t)t->Mp * t->K;
        case QF_Q8:  return n * 2 + (size_t)t->Mp * t->K;
        default:     return (size_t)t->Mp * t->K * 4;
    }
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    QwModel m;
    if (qw_load(&m, path)) return 1;
    const QwHparams *h = &m.hp;
    int ctx_probe = h->ctx_train > 0 ? h->ctx_train : 2048;
    if (ctx_probe > 4096) ctx_probe = 4096;
    if (ctx_probe < 256) ctx_probe = 256;

    size_t emb = qt_bytes(&m.tok_embd);
    size_t head = m.has_output ? qt_bytes(&m.output) : 0;
    size_t attn = 0, ffn = 0, small = 0;

    printf("model: %s\n", path);
    printf("layers %d, hidden %d, ffn %d, vocab %d, head %s\n",
           h->n_layer, h->n_embd, h->n_ff, h->n_vocab, m.has_output ? "untied" : "tied");

    for (int il = 0; il < h->n_layer; il++) {
        QwLayer *L = &m.layers[il];
        ffn += qt_bytes(&L->w_ffn_gate) + qt_bytes(&L->w_ffn_up) + qt_bytes(&L->w_ffn_down);
        if (L->is_recr) {
            attn += qt_bytes(&L->wqkv) + qt_bytes(&L->wgate) + qt_bytes(&L->w_ssm_out);
            small += (size_t)h->n_embd * 2 * 4;                     // attn_norm + post_norm
            small += (size_t)h->ssm_conv_kernel * (2 * h->ssm_d_state * h->ssm_n_group + h->ssm_d_inner) * 4;
            small += (size_t)h->ssm_dt_rank * 2 * 4;                // dt + a
            small += (size_t)h->ssm_d_state * 4;                    // ssm_norm
        } else {
            attn += qt_bytes(&L->wq) + qt_bytes(&L->wk) + qt_bytes(&L->wv) + qt_bytes(&L->wo);
            small += (size_t)h->n_embd * 2 * 4;                     // attn_norm + post_norm
            small += (size_t)h->head_dim * 2 * 4;                   // q_norm + k_norm
        }
    }
    small += (size_t)h->n_embd * 4;                                 // output_norm

    // recurrent state: read + write one per-token slice per head
    size_t gdn_state = 0;
    for (int il = 0; il < h->n_layer; il++)
        if (m.layers[il].is_recr)
            gdn_state += (size_t)h->ssm_dt_rank * h->ssm_d_state * h->ssm_d_state * 4;
    size_t conv_state = 0;
    for (int il = 0; il < h->n_layer; il++)
        if (m.layers[il].is_recr)
            conv_state += (size_t)(h->ssm_conv_kernel - 1) *
                          (2 * h->ssm_d_state * h->ssm_n_group + h->ssm_d_inner) * 4;

    size_t weights = emb + head + attn + ffn + small;
    printf("\nweights read once per token (internal layout, padded rows):\n");
    printf("  token_embd (head when tied) %8.1f MB\n", emb / 1048576.0);
    if (m.has_output) printf("  output.weight               %8.1f MB\n", head / 1048576.0);
    printf("  attention/gdn projections     %8.1f MB\n", attn / 1048576.0);
    printf("  ffn                         %8.1f MB\n", ffn / 1048576.0);
    printf("  norms/small f32             %8.4f MB\n", small / 1048576.0);
    printf("  TOTAL weights               %8.1f MB\n", weights / 1048576.0);

    printf("\nstate touched every token (read+write):\n");
    printf("  GDN state                   %8.1f MB\n", 2.0 * gdn_state / 1048576.0);
    printf("  conv ring                   %8.1f MB\n", 2.0 * conv_state / 1048576.0);

    size_t kv_row = (size_t)h->n_head_kv * h->head_dim * 4;
    int n_attn = 0;
    for (int il = 0; il < h->n_layer; il++) if (!m.layers[il].is_recr) n_attn++;
    printf("  KV cache (per 1k ctx)       %8.1f MB read, %.3f MB write\n",
           2.0 * n_attn * kv_row * 1000 / 1048576.0, (double)n_attn * kv_row / 1048576.0);

    printf("\nweights by internal format:\n");
    for (int f = 0; f < QF_NFMT; f++)
        if (by_fmt[f]) printf("  %-6s %10.1f MB  (%4.1f%%)\n", qf_name((qfmt_t)f),
                              by_fmt[f] / 1048576.0, 100.0 * by_fmt[f] / weights);

    double per_tok = weights + 2.0 * (gdn_state + conv_state);
    printf("\nbudget at context 0: %.1f MB/token\n", per_tok / 1048576.0);
    printf("budget at context 1k: %.1f MB/token\n",
           (per_tok + 2.0 * n_attn * kv_row * 1000) / 1048576.0);

    // ---- pre-flight VRAM budget against the real cards -------------------
    // Same byte model the loader plans an offload split from: shared buffers
    // + every resident layer + one session's KV/recurrent state at a context.
    size_t shared = qw_gpu_shared_bytes(&m, ctx_probe);
    size_t layers = 0, max_layer = 0;
    int max_il = 0;
    for (int il = 0; il < h->n_layer; il++) {
        size_t lb = qw_gpu_layer_bytes(&m, il, ctx_probe);
        layers += lb;
        if (lb > max_layer) { max_layer = lb; max_il = il; }
    }
    printf("\npre-flight VRAM budget (max_t=%d):\n", ctx_probe);
    printf("  shared (embd/head/rope)     %8.1f MB\n", shared / 1048576.0);
    printf("  all %d layers                %8.1f MB (largest layer %d = %.1f MB)\n",
           h->n_layer, layers / 1048576.0, max_il, max_layer / 1048576.0);
    printf("  one session state           %8.1f MB\n",
           qw_gpu_state_bytes(&m, ctx_probe) / 1048576.0);
    size_t base = shared + layers + qw_gpu_state_bytes(&m, ctx_probe);
    for (int i = 1; i <= 3; i++) {
        int ctx = i == 1 ? 1024 : i == 2 ? 4096 : 16384;
        size_t st = qw_gpu_state_bytes(&m, ctx);
        size_t need = shared + layers + st;
        printf("  resident at ctx %5d       %8.1f MB (KV/state %.1f MB)\n",
               ctx, need / 1048576.0, st / 1048576.0);
    }
    GpuPool *pool = gpu_pool_new();
    if (pool && gpu_pool_scan(pool, 512, NULL, 0) >= 0) {
        int nd = gpu_pool_count(pool);
        printf("  devices scanned: %d\n", nd);
        for (int i = 0; i < nd; i++) {
            GpuPoolDevice d;
            if (gpu_pool_device(pool, i, &d)) continue;
            const char *why = "";
            int ok = base <= (size_t)d.usable_mb * 1048576ULL;
            int fits_layers = max_layer <= (size_t)d.usable_mb * 1048576ULL;
            if (!ok)
                why = fits_layers ? "does not fit fully; partial offload possible"
                                  : "does not fit: one layer exceeds budget";
            printf("  gpu%d %-24s total %5lld MB usable %5lld MB free %5lld MB  %s%s\n",
                   d.index, d.name, d.total_mb, d.usable_mb,
                   d.usable_mb - d.used_mb, ok ? "FITS resident" : "NO FIT", why);
        }
    } else {
        printf("  no CUDA devices to budget against (pre-flight skipped)\n");
    }
    gpu_pool_destroy(pool);

    qw_free(&m);
    return 0;
}
