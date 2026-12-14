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

typedef struct OtDev OtDev;

typedef struct {
    int dtype;              // ONNX_* element type
    int ndim;
    int64_t dim[8];
    size_t nelem;
    void *data;
    int own;                // 1: free(data) on release
    OtDev *dv;              // device allocation (refcounted), or NULL
    int host_ok;            // data[] holds the current values
    int dev_ok;             // dv->ptr holds the current values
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

// Device bytes this graph currently keeps resident (weights + persistent
// outputs); aliased tensors are counted once. 0 on the CPU path.
size_t ox_dev_bytes(const OnnxExec *x);

// Keep every intermediate alive after its last consumer (per-tensor dumps and
// the comparison tool need it; production inference should not use it).
void ox_set_keep_all(OnnxExec *x, int on);

// Enable the GPU backend (loads kernels/onnx.ptx). Returns 0 on success.
// ox_create honours KEPLER_ONNX_GPU=0/1 on its own; this is the explicit knob.
int ox_set_gpu(OnnxExec *x, int on, char *err, size_t errcap);

// Device name of the backend in use, or NULL for CPU.
const char *ox_backend_name(const OnnxExec *x);

// Copy every device-resident tensor back to the host. The per-tensor
// comparison tool calls this before reading `data`; normal callers only need
// the graph outputs, which ox_run already materialises.
int ox_sync_all(OnnxExec *x, char *err, size_t errcap);

#endif
