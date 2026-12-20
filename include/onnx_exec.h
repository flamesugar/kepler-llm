// onnx_exec.h — native executor for the ONNX subset the engine needs.
//
// The graph is parsed by onnx.c, weights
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
    int own;                // 1: free(data) on release (non-shared buffers)
    int *href;              // refcounted host buffer, or NULL for borrowed data
    OtDev *dv;              // device allocation (refcounted), or NULL
    int host_ok;            // data[] holds the current values
    int dev_ok;             // dv->ptr holds the current values
} OtTensor;

typedef struct OnnxExec OnnxExec;

// An accelerator behind the executor. The CPU path is the fallback and is not
// described here: an accelerator implements only device operators, has_op
// says whether a CPU fallback for an operator is expected or a surprise, and
// run returns >0 when it handled the node, 0 when it declined this shape, and
// <0 on error. Adding a backend means filling this table, not editing the
// dispatcher.
typedef struct OxAccel {
    const char *name;
    // Make the device usable; `dev` receives a human-readable device name.
    int (*init)(char *dev, size_t devcap, char *err, size_t errcap);
    int (*has_op)(const char *op);
    int (*run)(OnnxExec *x, const OnnxNode *n, char *err, size_t errcap);
} OxAccel;

// Find an accelerator by name ("cuda"), or NULL.
const OxAccel *ox_accel_find(const char *name);
// The accelerator in use, or NULL on the CPU path.
const OxAccel *ox_accel_active(const OnnxExec *x);

OnnxExec *ox_create(const OnnxModel *m, char *err, size_t errcap);
// Same, but always on the CPU path: KEPLER_ONNX_GPU is ignored. Small
// per-token graphs (the RNN-T decoder/joint) use this to stay host-resident.
OnnxExec *ox_create_cpu(const OnnxModel *m, char *err, size_t errcap);
void ox_free(OnnxExec *x);

// Bind a graph input by name (copies the data).
int ox_set_input(OnnxExec *x, const char *name, int dtype,
                 const int64_t *dims, int ndim, const void *data);

// Run every node in graph order.
int ox_run(OnnxExec *x, char *err, size_t errcap);

// Run only nodes [first, last) on the following runs (default: whole graph).
// A subgraph boundary is fed with ox_set_input and kept with ox_pin, so a
// graph can be split into stages and executed with bounded memory.
void ox_set_range(OnnxExec *x, int first, int last);
int ox_node_count(const OnnxExec *x);

// Pin a value by name so it survives after its last consumer has run; read it
// with ox_get. Unlike a graph output it may be an internal tensor.
int ox_pin(OnnxExec *x, const char *name);
void ox_unpin_all(OnnxExec *x);

// Drop a bound or pinned value and release its host/device buffers.
int ox_unbind(OnnxExec *x, const char *name);

// Borrowed result, or NULL.
const OtTensor *ox_get(const OnnxExec *x, const char *name);

// Number of live tensors (initializers + activations).
size_t ox_tensor_count(const OnnxExec *x);

// Device bytes this graph currently keeps resident (weights + persistent
// outputs); aliased tensors are counted once. 0 on the CPU path.
size_t ox_dev_bytes(const OnnxExec *x);

// High-water mark of device bytes held by this graph during a run. Enable
// tracking with ox_track_peak, reset before the operation being measured and
// read ox_dev_peak afterwards. Backend-neutral: it reports whatever OtDev
// buffers the active backend allocated, so a future accelerator gets honest
// slot-pool accounting without its own bookkeeping.
void ox_track_peak(OnnxExec *x, int on);
void ox_reset_peak(OnnxExec *x);
size_t ox_dev_peak(const OnnxExec *x);

// Keep every intermediate alive after its last consumer (per-tensor dumps and
// the comparison tool need it; production inference should not use it).
void ox_set_keep_all(OnnxExec *x, int on);

// Select an accelerator by name, or "cpu" to drop back to the host. Returns 0
// on success. ox_create honours KEPLER_ONNX_GPU=0/1 on its own.
int ox_set_accel(OnnxExec *x, const char *name, char *err, size_t errcap);

// Enable/disable the CUDA backend (loads kernels/onnx.ptx). Kept as the
// boolean shorthand for old callers; ox_set_accel is the general form.
int ox_set_gpu(OnnxExec *x, int on, char *err, size_t errcap);

// Pipeline-facing backend choice: the variable named by env_var overrides the
// executor default the same way everywhere (=0 forces the CPU, any other value
// asks for the card, unset leaves whatever ox_create chose). tag names the
// pipeline in the one-line stderr notice. Returns 0 on success.
int ox_select_backend(OnnxExec *x, const char *env_var, const char *tag,
                      char *err, size_t errcap);

// Device name of the backend in use, or NULL for CPU.
const char *ox_backend_name(const OnnxExec *x);

// Number of operator names the executor implements, and the i-th name.
// gpu != 0 reports the device subset. Used by the conformance test so the CPU
// and GPU dispatch tables cannot drift apart unnoticed.
int         ox_op_count(int gpu);
const char *ox_op_name(int gpu, int i);

// Copy every device-resident tensor back to the host. The per-tensor
// comparison tool calls this before reading `data`; normal callers only need
// the graph outputs, which ox_run already materialises.
int ox_sync_all(OnnxExec *x, char *err, size_t errcap);

#endif
