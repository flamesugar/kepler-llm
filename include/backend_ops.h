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
} BackendOps;

int backend_ops_count(void);
const BackendOps *backend_ops_at(int i);
// Exact match of "cpu"/"cuda"; NULL for an unregistered backend.
const BackendOps *backend_ops_find(const char *name);

#endif
