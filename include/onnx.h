// onnx.h — minimal, bounds-checked reader for the ONNX subset kepler needs.
//
// The engine does not link onnxruntime. This module parses a ModelProto far
// enough to inventory the graph (operators, tensors, shapes) and to hand the
// converter raw initializer bytes. Unknown fields are skipped by protobuf
// wire type; malformed input returns NULL with a message, never UB.
#ifndef KLLM_ONNX_H
#define KLLM_ONNX_H

#include <stddef.h>
#include <stdint.h>

#define ONNX_DIM_UNKNOWN (-1)

// TensorProto.DataType (only the ones we understand are named).
enum {
    ONNX_FLOAT = 1,
    ONNX_UINT8 = 2,
    ONNX_INT8 = 3,
    ONNX_UINT16 = 4,
    ONNX_INT16 = 5,
    ONNX_INT32 = 6,
    ONNX_INT64 = 7,
    ONNX_STRING = 8,
    ONNX_BOOL = 9,
    ONNX_FLOAT16 = 10,
    ONNX_DOUBLE = 11,
    ONNX_UINT32 = 12,
    ONNX_UINT64 = 13,
    ONNX_BFLOAT16 = 16,
};

typedef struct {
    char *name;             // tensor / initializer name
    int dtype;              // ONNX_* element type
    int n_dims;
    int64_t *dims;          // n_dims entries; ONNX_DIM_UNKNOWN for symbolic
    const uint8_t *raw;     // points into the model blob; NULL if absent
    size_t raw_bytes;
    float *f32;             // typed payloads, when raw_data is absent
    size_t n_f32;
    int32_t *i32;
    size_t n_i32;
    int64_t *i64;
    size_t n_i64;
} OnnxTensor;

typedef struct {
    char *name;
    int type;               // AttributeProto.AttributeType
    int64_t i;
    double f;
    char *s;
    size_t s_len;
    int64_t *ints;
    size_t n_ints;
    double *floats;
    size_t n_floats;
    OnnxTensor *t;          // type == TENSOR; owned by the node
} OnnxAttr;

typedef struct {
    char *name;
    char *op_type;
    char *domain;
    char **inputs;
    int n_inputs;
    char **outputs;
    int n_outputs;
    OnnxAttr *attrs;
    int n_attrs;
} OnnxNode;

typedef struct {
    char *name;
    int dtype;
    int n_dims;
    int64_t *dims;
} OnnxValue;

typedef struct {
    int64_t ir_version;
    int64_t opset;
    OnnxNode *nodes;
    int n_nodes;
    OnnxTensor *initializers;
    int n_initializers;
    OnnxValue *inputs;
    int n_inputs;
    OnnxValue *outputs;
    int n_outputs;

    uint8_t *blob;          // whole file; raw pointers above point into it
    size_t blob_size;
    int blob_mmapped;       // 1 = blob is an mmap of the file, 0 = owned copy
} OnnxModel;

// Parse `path`. On failure returns NULL and writes a human-readable reason.
OnnxModel *onnx_load(const char *path, char *err, size_t errcap);
void onnx_free(OnnxModel *m);

const char *onnx_dtype_name(int dtype);
size_t onnx_dtype_size(int dtype);

// Find a node attribute by name, or NULL.
const OnnxAttr *onnx_attr(const OnnxNode *n, const char *name);
// Find an initializer by name, or NULL.
const OnnxTensor *onnx_initializer(const OnnxModel *m, const char *name);

#endif
