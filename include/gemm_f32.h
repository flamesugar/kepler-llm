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

#endif
