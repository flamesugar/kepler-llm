// backend_ops.h — shared floating-point operations and their backends.
//
// A backend record holds the named f32 primitives used by more than one
// adapter. The generic CPU implementations live in backend_ops.c; the CUDA
// record points at the same CPU fallbacks and adds device launchers from
// onnx_gpu.c, so an adapter chooses a backend once instead of carrying its own
// loops or launching kernels by hand. An unknown backend name is NULL, never a
// silent fallback.
//
// Two host numeric modes are kept on purpose while legacy paths are unified:
// layer_norm_f64 / softmax_f64 accumulate moments in double (the ONNX CPU
// executor), while layer_norm_f32 / softmax_f32 keep single-precision moments
// (the vision CPU reference). The device kernels are the shared ONNX kernels;
// moving an operation onto this table does not change the fast path.
//
// Matrix multiplies keep the two layouts of gemm_f32.c: `nn` is C[m,n] =
// A[m,k] * B[k,n] (ONNX MatMul), `nt` is C[n,m] = A[m,k] * B[n,k] (vision
// projections, bias indexed by m). Host calls are valid for any non-negative
// dimensions and return 0; zero output extents are a no-op. Device calls
// mirror the existing onnx.ptx launchers one-to-one.
#ifndef KLLM_BACKEND_OPS_H
#define KLLM_BACKEND_OPS_H

#include <stddef.h>

typedef struct BackendOps {
    const char *name;       // "cpu" or "cuda"
    int is_device;          // 1 when the record has device launchers

    // Host implementations. All return 0 on success, -1 on bad arguments or
    // allocation failure. Output may alias input where noted.
    int (*layernorm_f64)(float *y, const float *x,
                         const float *g, const float *b,
                         int rows, int cols, double eps,
                         size_t g_n, size_t b_n);
    int (*layernorm_f32)(float *y, const float *x,
                         const float *g, const float *b,
                         int rows, int cols, float eps);
    int (*gelu)(float *y, const float *x, size_t n);
    int (*softmax_f64)(float *y, const float *x,
                       size_t outer, size_t dim, size_t inner, int islog);
    int (*softmax_f32)(float *y, const float *x, int rows, int cols);
    int (*add)(float *y, const float *a, const float *b, size_t n);
    int (*matmul_nn)(const float *a, int m, int k, const float *b, int n,
                     float *c, const float *bias);
    int (*matmul_nt)(const float *a, int m, int k, const float *b, int n,
                     float *c, const float *bias);

    // CUDA device launches (CUdeviceptr as unsigned long long). NULL on a CPU
    // record. Return 0 when the launch succeeded.
    int (*layernorm_dev)(unsigned long long o, unsigned long long a,
                         unsigned long long g, unsigned long long b,
                         int rows, int cols, float eps,
                         int has_gamma, int has_beta);
    int (*softmax_dev)(int log_softmax, unsigned long long o,
                       unsigned long long a, int rows, int cols);
    int (*gelu_dev)(unsigned long long o, unsigned long long a, int n);
    int (*add_dev)(unsigned long long o, unsigned long long a,
                   unsigned long long b, int n);
    // Batched nn MatMul with explicit batch/row strides (og_mm_f32).
    int (*matmul_batched_dev)(unsigned long long o, unsigned long long a,
                              unsigned long long b,
                              int m, int k, int n, int batch,
                              int astride, int bstride, int ostride);
    // Single-batch transposed and plain layouts with explicit row strides.
    int (*matmul_nt_dev)(unsigned long long o, unsigned long long a,
                         unsigned long long b, int m, int k, int n,
                         int astride, int bstride, int ostride);
    int (*matmul_nn_dev)(unsigned long long o, unsigned long long a,
                         unsigned long long b, int m, int k, int n,
                         int astride, int bstride, int ostride);
} BackendOps;

int backend_ops_count(void);
const BackendOps *backend_ops_at(int i);
// Exact match of "cpu"/"cuda"; NULL for an unregistered backend.
const BackendOps *backend_ops_find(const char *name);

#endif
