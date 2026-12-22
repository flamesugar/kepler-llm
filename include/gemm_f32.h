// gemm_f32.h — the shared fp32 matrix multiply.
//
// Two layouts are used by the engine and both live here so that a new
// backend (or a better CPU kernel) has one place to plug into instead of
// editing every pipeline:
//
//   nn: C[m][n] = sum_k A[m][k] * B[k][n]      (ONNX MatMul)
//   nt: C[n][m] = sum_k A[m][k] * B[n][k]      (W [M,K] times x [N,K], as in
//                                               the vision projector; `bias`
//                                               is indexed by m)
//
// Results are deterministic: the summation order over k is fixed, so a
// change of blocking or thread count does not change the bits.
#ifndef KLLM_GEMM_F32_H
#define KLLM_GEMM_F32_H

void gemm_f32_nn(const float *A, int M, int K,
                 const float *B, int N, float *C, const float *bias);

void gemm_f32_nt(const float *A, int M, int K,
                 const float *B, int N, float *C, const float *bias);

// Blocked variant for the vision tower's row-by-row attention P*V product.
// Same layout as gemm_f32_nn (C[m][n] = sum_k A[m][k] * B[k][n]), no bias;
// a 4x16 register tile cuts the repeated B reads by sixteen and uses AVX/
// AVX2 when available. The k order per output cell is still ascending, so the
// result does not depend on the thread count.
void gemm_f32_nn_fast(const float *A, int M, int K,
                      const float *B, int N, float *C);

// Same as gemm_f32_nn_fast, plus a per-column bias added once in the
// epilogue (C[m][n] = sum_k A[m][k]*B[k][n] + bias[n]). The final rounding
// matches a separate MatMul followed by Add(bias).
void gemm_f32_nn_fast_bias(const float *A, int M, int K,
                           const float *B, int N, float *C,
                           const float *bias);

// Double-precision companion used by the Silero vocoder's iSTFT projections.
// Same layout as gemm_f32_nn, no bias; tiled and multithreaded with AVX/AVX2.
void gemm_f64_nn_fast(const double *A, int M, int K,
                      const double *B, int N, double *C);

#endif
