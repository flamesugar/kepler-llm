// forward_gpu_internal.h — shared glue for the GPU forward pass.
//
// The public entry points live in forward_gpu.c; the work is split by stage:
//   gpu_decode.c   one-token decode graph (emit + run/capture)
//   gpu_prefill.c  batched prompt prefill (chunking, scratch buffers)
//   gpu_gdn.c      the recurrent (GDN) branch, single token and batched
//   gpu_attn.c     the full-attention branch, single token and batched
#ifndef KLLM_FORWARD_GPU_INTERNAL_H
#define KLLM_FORWARD_GPU_INTERNAL_H

#include "clocksub.h"
#include "forward.h"
#include "gpu_ops.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DPTR(p) ((unsigned long long)(p))

// KLLM_PROF=2: sync after every stage and attribute wall time (disables graphs).
enum { P_ATTN, P_FFN, P_GGEMV, P_GOPS, P_NORM, P_HEAD, P_N };
extern double prof_ms[P_N];
extern int prof_on;
extern const char *pname[P_N];
extern double _pt;
#define PMARK(c) do { if (prof_on) { gpu_stream_sync(); double _t1 = kllm_now_ms(); \
    prof_ms[c] += _t1 > _pt ? _t1 - _pt : 0; _pt = _t1; } } while (0)

// One-token decode (gpu_decode.c). No host reads, safe to capture in a graph.
int  gpu_run_step_x(QwModel *m, QwGpu *G, QwGpuState *S, int token,
                    const float *xsrc, int pos, const int *mpos,
                    float *logits, int *tok_out, int with_head);
void gpu_emit_token(QwModel *m, QwGpu *G, QwGpuState *S, int with_head);

// Batched prefill scratch (gpu_prefill.c). Stage helpers in gpu_gdn.c and
// gpu_attn.c read it directly; it is zeroed until the first bb_ensure().
typedef struct {
    int cap;
    unsigned long long x, xn, attn, qkv_raw, qkv, z, out, fg, fu, decay, bt, q, k, v;
    size_t dx, dxn, dattn, dqr, dq, dz, dout, dfg, dfu, ddec, dbt, dqq, dkk, dvv;
} BatchBuf;
BatchBuf *gpu_bb_slot(void);
#define gpu_bb (*gpu_bb_slot())

// Recurrent branch (gpu_gdn.c). The projections are launched by the caller;
// these run everything from conv_silu through the ssm_out projection.
void gpu_gdn_decode_row(QwModel *m, QwGpu *G, QwGpuState *S, int il);
void gpu_gdn_prefill_rows(QwModel *m, QwGpu *G, QwGpuState *S, int il, int nb);

// Full-attention branch (gpu_attn.c). The q/k/v projections are launched by the
// caller; these run prep (norm+rope+KV append) and the decode attention.
void gpu_attn_decode_row(QwModel *m, QwGpu *G, QwGpuState *S, int il);
void gpu_attn_prefill_rows(QwModel *m, QwGpu *G, QwGpuState *S, int il, int nb,
                           int pos0, const int *mpos);

// Prefill GEMV dispatch (gpu_prefill.c): a tiled format runs one 64-row block,
// the rest fall back to the shared-memory width.
int  gpu_prefill_gemv(GpuTensor *t, unsigned long long x, unsigned long long y, int nb);
int  gpu_bb_ensure(const QwHparams *h);

// ffn_cpu is only used by the decode graph when a layer's FFN did not fit in
// VRAM; keep it in gpu_decode.c but let the public prefill code share nothing.
void gpu_ffn_cpu(QwModel *m, QwGpu *G, QwGpuState *S, int il);

#endif
