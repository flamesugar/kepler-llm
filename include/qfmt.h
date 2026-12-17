// qfmt.h — universal GGUF quant -> GPU-native repack layer.
#ifndef QFMT_H
#define QFMT_H
#include <stdint.h>
#include <stddef.h>

#define QF_PAD 16

typedef enum { QF_Q4 = 0, QF_Q4K, QF_Q5K, QF_Q6K, QF_Q8, QF_F32, QF_NFMT } qfmt_t;

// ggml type ids we understand
enum {
    GG_F32 = 0, GG_F16 = 1, GG_Q4_0 = 2, GG_Q4_1 = 3, GG_Q8_0 = 8,
    GG_Q4_K = 12, GG_Q5_K = 13, GG_Q6_K = 14, GG_BF16 = 30
};

typedef struct {
    qfmt_t   fmt;
    int      M, K;      // logical rows, cols
    int      Mp;        // rows padded to a multiple of QF_PAD so row guards scale
    int      nb;        // scale entries per row
    // ONE allocation per tensor; see qf_alloc()/qf_free().  `raw` is the
    // malloc base when a tensor is sliced into independent owners.
    void     *raw;
    uint16_t *sc;       // [M*nb] fp16 scales (decoded in-kernel; cvt.f16 is broken on sm_30)
    uint16_t *mn;       // [M*nb] fp16, already negated; or NULL
    uint8_t *q;         // packed quants (NULL for QF_F32 -> use fp32 in sc? no)
    float   *f32;       // [M*K] only for QF_F32
    float   *f32_il;    // optional interleaved copy for the GPU (see mat_deinterleave_qgate)
    void    *raw_il;    // optional interleaved packed block (quantized q|gate, GPU only)
    float   *scf;       // [Mp*nb] fp32 copy of sc for the CPU hot path
    float   *mnf;       // [Mp*nb] fp32 copy of mn (or NULL)
    // CPU-only llama-style integer-scale tables (Q4_K/Q5_K/Q6_K). They keep
    // the source integer subscales and the once-per-256 superblock scales so
    // the CPU dot can accumulate in int32 and apply one float scale per 256
    // instead of one per 32-value block. Never read by the GPU path.
    int8_t  *ksc;       // [Mp*nb] integer subscale per 32 (K-quants) / 16 (Q6_K)
    int8_t  *km;        // [Mp*nb] integer min subscale (Q4_K/Q5_K), else NULL
    float   *kdf;       // [Mp*nsb] superblock d
    float   *kdmf;      // [Mp*nsb] superblock dmin (Q4_K/Q5_K), else NULL
    void    *kraw;      // base of the ksc/km/kdf/kdmf block (single allocation)
} QTensor;

int    qf_ggml_is_matrix_type(int t);
size_t qf_ggml_block_vals(int t);
size_t qf_ggml_block_bytes(int t);
const char *qf_name(qfmt_t f);

// Repack raw ggml row-major data [M][K] into internal layout.
int  qf_repack(QTensor *t, int ggml_type, const uint8_t *src, int M, int K);
// Requantise any internal tensor into QF_Q4 (Q4_0-style, one fp16 scale per 32
// values). Used by the opt-in byte diet for the tied embedding/LM head; it is
// lossy on top of the source format, so callers must check quality.
int  qf_requant_q4(QTensor *dst, const QTensor *src);
void qf_free(QTensor *t);
// Bytes one quantized row occupies in the internal layout (0 for QF_F32).
size_t qf_row_bytes(const QTensor *t);
// Tell qf_repack that [p, p+len) is a read-only file mapping whose pages may
// be dropped once a row band is consumed (see qf_repack).
void qf_mapped_note(const void *p, size_t len);

// CPU helpers (reference / validation)
void qf_row_f32(const QTensor *t, int row, float *out);
void qf_build_scf(const QTensor *t);   // fill scf/mnf (fp32 scale copies)
void qf_gemv_cpu(const QTensor *t, const float *x, float *y);
// Largest B qf_gemv_cpu_b handles in one weight pass. Callers that may hand
// over a larger batch (e.g. prompt chunks) must split it.
#define QF_GEMV_MAXB 8
// Layer-chunk width for CPU prompt prefill. Projections are still split into
// QF_GEMV_MAXB-row groups, so a wider chunk only amortises the attention KV
// reads, the GDN state and the conv history over more tokens.
#define QF_PREFILL_CHUNK 16
// B rows at once: one weight pass for the whole batch (CPU prefill).
void qf_gemv_cpu_b(const QTensor *t, const float *x, int B, float *y);
// Several projections often read the same activation rows (q/k/v, ffn
// gate/up). qf_act_prep quantises those rows once; qf_gemv_cpu_b_pre then
// runs a projection from them. Both return 0 when unsupported, and the caller
// must fall back to qf_gemv_cpu_b. Prep supports up to QF_PREFILL_CHUNK rows
// and pre() splits them into QF_GEMV_MAXB-row groups internally.
// `k8` selects the q8_K (one scale per 256) layout used by Q4_K/Q5_K/Q6_K,
// otherwise the per-32 layout used by Q4_0/Q8_0. The layout must match the
// tensor handed to qf_gemv_cpu_b_pre.
int  qf_act_prep(const float *x, int K, int B, int k8);
int  qf_gemv_cpu_b_pre(const QTensor *t, int B, float *y);
// Exact int16 reference (no int8 activation quantisation); used by tests and
// by KLLM_CPU_ACCURATE=1.
void qf_gemv_cpu_ref(const QTensor *t, const float *x, float *y);
// Worker-thread count for qf_gemv_cpu (<= 1 = disabled). Defaults to the
// online CPU count, capped at 8; KLLM_THREADS overrides.
void qf_set_threads(int n);
int  qf_threads(void);
// 1 when the SSE4.1/SSSE3 dot path is in use, 0 on a CPU (or build) where
// qf_gemv_cpu falls back to scalar code. KLLM_CPU_NO_SIMD=1 forces 0.
int  qf_simd_active(void);
// 1 when the 256-bit AVX2 dot kernel is compiled in and the dispatcher will
// use it on this host. Independent of qf_simd_active: a host without AVX2
// still takes the SSE4.1 path.
int  qf_avx2_active(void);
// 1 when the AVX1 float-pairing GEMV kernel is selected (AVX host without
// AVX2). Reported for diagnostics only.
int  qf_avx1_active(void);

float qf_half2float(uint16_t h);
uint16_t qf_float2half(float f);

#endif
