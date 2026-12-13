// onnx_exec.h — native executor for the ONNX subset the engine needs.
//
// This is the "ours" side of T7.1/T7.3: the graph is parsed by onnx.c, weights
// stay in the model blob (no copy), and every operator is implemented here on
// plain C buffers. onnxruntime is only a numerical reference in tests.
#ifndef KLLM_ONNX_EXEC_H
#define KLLM_ONNX_EXEC_H

#include "onnx.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int dtype;              // ONNX_* element type
    int ndim;
    int64_t dim[8];
    size_t nelem;
    void *data;
    int own;                // 1: free(data) on release
} OtTensor;

typedef struct OnnxExec OnnxExec;

OnnxExec *ox_create(const OnnxModel *m, char *err, size_t errcap);
void ox_free(OnnxExec *x);

// Bind a graph input by name (copies the data).
int ox_set_input(OnnxExec *x, const char *name, int dtype,
                 const int64_t *dims, int ndim, const void *data);

// Run every node in graph order.
int ox_run(OnnxExec *x, char *err, size_t errcap);

// Borrowed result, or NULL.
const OtTensor *ox_get(const OnnxExec *x, const char *name);

// Number of live tensors (initializers + activations).
size_t ox_tensor_count(const OnnxExec *x);

#endif
