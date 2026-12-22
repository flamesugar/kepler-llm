// onnx_exec_internal.h — private state and cross-module helpers for
// onnx_exec.c (CPU ops, dispatch, run loop) and onnx_exec_gpu.c (device ops).
#ifndef KLLM_ONNX_EXEC_INTERNAL_H
#define KLLM_ONNX_EXEC_INTERNAL_H

#include "onnx_exec.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

#define OX_MAX_DIM 8


typedef struct Entry {
    char *name;
    OtTensor *t;
    int refs;               // remaining consumers in this run
    int pinned;             // initializer / graph input / requested output
    struct Entry *next;
} Entry;

// Planned consumer count for a value that may not exist yet (a node output).
typedef struct UseCount {
    char *name;
    int n;
    struct UseCount *next;
} UseCount;

struct OnnxExec {
    const OnnxModel *m;
    Entry **buckets;
    size_t nbuckets;
    size_t count;
    int last_node;
    char *last_op;
    const OxAccel *accel;   // NULL: CPU path; else the device backend
    int last_gpu;           // last node ran on the card (profiling aid)
    int keep_all;           // never drop intermediates (profiling / dumps)
    UseCount **ub;          // planned use counts, built at the start of a run
    size_t nub;
    int range_first, range_last;  // subgraph range (default: whole graph)
    char **pins;            // extra values kept after their consumers run
    int n_pins;
    int track_peak;         // update peak_dev after every GPU node
    size_t peak_dev;        // high-water device bytes of this graph
    char accel_name[128];
    int n_fallback;         // nodes the GPU table handed to the CPU path
    int fb_warned;          // the summary was already printed
    char fb_first[48];      // first operator that fell back
    void *mi_cache;         // packed MatMulInteger weights (onnx_exec_cpu.c)
};


struct OtDev {
    unsigned long long ptr;
    int refs;
    size_t bytes;
};


// ---- shared tensor/executor helpers (defined in onnx_exec.c) --------------
int ox_fail(char *err, size_t cap, const char *fmt, ...);

// Flat range [lo, hi) for a worker whose share is one contiguous chunk.
static inline void ox_par_span(size_t n, int nt, int id,
                               size_t *lo, size_t *hi, size_t *chunk) {
    size_t c = (n + (size_t)nt - 1) / (size_t)nt;
    *chunk = c;
    *lo = (size_t)id * c;
    *hi = *lo + c < n ? *lo + c : n;
}
size_t ox_dtype_size(int dtype);
const OnnxAttr *ox_attr_i(const OnnxNode *n, const char *name, int64_t *out);
int64_t ox_i64_at(const OtTensor *t, size_t i);
void ox_i_store(OtTensor *t, size_t i, int64_t v);
void ox_conv_attrs(const OnnxNode *n, int64_t *group, int64_t *stride,
                   int64_t *dil, int64_t *p0, int64_t *p1);
void ox_strides_of(const int64_t *dims, int nd, size_t *st);
int ox_bcast_dims(const OtTensor *a, const OtTensor *b, int64_t *out, int *nd);
int ox_bcast_dims3(const OtTensor *c, int64_t *out, int nd);
void ox_bcast_strides(const OtTensor *t, const int64_t *od, int nd, size_t *st);
int64_t ox_slice_norm(int64_t v, int64_t dim, int64_t step);
int32_t ox_zp_at(const OtTensor *t, size_t i);

Entry *ox_map_find(const OnnxExec *x, const char *name);
int ox_map_put(OnnxExec *x, const char *name, OtTensor *t);
int ox_map_remove(OnnxExec *x, const char *name);
OtTensor *ox_ot_new(int dtype, int ndim, const int64_t *dims);
OtTensor *ox_ot_new_raw(int dtype, int ndim, const int64_t *dims);
OtTensor *ox_ot_alias_view(int dtype, int ndim, const int64_t *dims,
                           const OtTensor *src);
OtTensor *ox_ot_new_dev(int dtype, int ndim, const int64_t *dims);
void ox_ot_release(OtTensor *t);
int ox_ot_host(OnnxExec *x, OtTensor *t);
int ox_ot_dev(OnnxExec *x, OtTensor *t);
void ox_ot_view_dev(OtTensor *o, const OtTensor *a);
OtTensor *ox_ot_from_onnx(const OnnxTensor *t);

// CPU operator kind numbers (dispatch tables and onnx_exec_cpu.c).
enum { EW_ADD, EW_SUB, EW_MUL, EW_DIV, EW_WHERE, EW_EQ, EW_LESS,
       EW_GE, EW_LE, EW_GT, EW_POW };
enum { UN_SQRT, UN_RECIP, UN_SIGMOID, UN_NOT, UN_ISNAN, UN_NOT_F32,
       UN_TANH, UN_EXP, UN_NEG, UN_CEIL, UN_ERF, UN_RELU, UN_LEAKY,
       UN_SOFTPLUS, UN_FLOOR, UN_ABS, UN_SIN, UN_COS, UN_ROUND };
enum { RD_MEAN, RD_SUM, RD_MIN, RD_MAX, RD_L2 };
enum { SM_SOFTMAX, SM_LOGSOFTMAX };

void ox_mi_cache_free(OnnxExec *x);

// ---- CPU operator implementations (defined in onnx_exec_cpu.c) -------------
int ox_exec_elementwise(OnnxExec *x, const OnnxNode *n, int kind, char *err, size_t cap);
int ox_exec_minmax(OnnxExec *x, const OnnxNode *n, int is_max, char *err, size_t cap);
int ox_exec_gemm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_avgpool(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_unary(OnnxExec *x, const OnnxNode *n, int kind, float param, char *err, size_t cap);
int ox_exec_cast(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_shape(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_reshape(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_flatten(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_identity(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_tile(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_transpose(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_transpose_cast(OnnxExec *x, const OnnxNode *tr, const OnnxNode *cast,
                          char *err, size_t cap);
int ox_subdiv_trcast_supported(OnnxExec *x, const OnnxNode *sub,
                               const OnnxNode *div, const OnnxNode *tr,
                               const OnnxNode *cast);
int ox_exec_subdiv_trcast(OnnxExec *x, const OnnxNode *sub,
                          const OnnxNode *div, const OnnxNode *tr,
                          const OnnxNode *cast, char *err, size_t cap);
int ox_transpose_split_supported(const OtTensor *a, const OnnxNode *tr,
                                 const OnnxNode *sp);
int ox_exec_transpose_split(OnnxExec *x, const OnnxNode *tr, const OnnxNode *sp,
                            char *err, size_t cap);
int ox_transpose_cast_supported(const OtTensor *a, const OnnxNode *tr,
                                const OnnxNode *cast);
int ox_scale_transpose_add_supported(OnnxExec *x, const OnnxNode *mul,
                                      const OnnxNode *tr, const OnnxNode *add);
int ox_exec_scale_transpose_add(OnnxExec *x, const OnnxNode *mul,
                                const OnnxNode *tr, const OnnxNode *add,
                                char *err, size_t cap);
int ox_exec_concat(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_squeeze(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_unsqueeze(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_gather(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_slice(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_split(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_pad(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_expand(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_range(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_clip(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_mod(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_reduce(OnnxExec *x, const OnnxNode *n, int kind, char *err, size_t cap);
int ox_exec_softmax(OnnxExec *x, const OnnxNode *n, int kind, char *err, size_t cap);
int ox_exec_matmul(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_istft_prep_supported(OnnxExec *x, const OnnxNode *const *ns);
int ox_exec_istft_prep(OnnxExec *x, const OnnxNode *const *ns,
                       char *err, size_t cap);
int ox_istft_prepdft_supported(OnnxExec *x, const OnnxNode *const *ns);
int ox_exec_istft_prepdft(OnnxExec *x, const OnnxNode *const *ns,
                          char *err, size_t cap);
int ox_istft_dft_supported(OnnxExec *x, const OnnxNode *const *ns);
int ox_exec_istft_dft(OnnxExec *x, const OnnxNode *const *ns,
                      char *err, size_t cap);
int ox_cmplxcat_supported(OnnxExec *x, const OnnxNode *const *ns);
int ox_exec_cmplxcat(OnnxExec *x, const OnnxNode *const *ns,
                     char *err, size_t cap);
int ox_rmsnorm9_supported(OnnxExec *x, const OnnxNode *const *ns);
int ox_exec_rmsnorm9(OnnxExec *x, const OnnxNode *const *ns,
                     char *err, size_t cap);
int ox_gelu5_supported(OnnxExec *x, const OnnxNode *n0, const OnnxNode *n1,
                       const OnnxNode *n2, const OnnxNode *n3,
                       const OnnxNode *n4);
int ox_exec_gelu5(OnnxExec *x, const OnnxNode *n0, const OnnxNode *n2,
                  const OnnxNode *n3, const OnnxNode *n4,
                  char *err, size_t cap);
int ox_matmul_add_supported(OnnxExec *x, const OnnxNode *mm, const OnnxNode *add);
int ox_exec_matmul_fused_add(OnnxExec *x, const OnnxNode *mm, const OnnxNode *add,
                             char *err, size_t cap);
int ox_exec_matmulinteger(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_dynquant(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_dynamic_quantize_lstm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_lstm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_conv(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_constant(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_constant_of_shape(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_layer_norm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_scatter_nd(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_scatter_elements(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_col2im_win_sq_supported(OnnxExec *x, const OnnxNode *ex,
                               const OnnxNode *tr, const OnnxNode *c2);
int ox_exec_col2im_win_sq(OnnxExec *x, const OnnxNode *ex,
                          const OnnxNode *c2, char *err, size_t cap);
int ox_exec_col2im(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_gather_nd(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_gather_elements(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_cumsum(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_nonzero(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_convt(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_random_normal_like(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_exec_logical(OnnxExec *x, const OnnxNode *n, int is_and, char *err, size_t cap);

// ---- device dispatch (defined in onnx_exec_gpu.c) -------------------------
int ox_gp_ew(OnnxExec *x, const OnnxNode *n, int kind, char *err, size_t cap);
int ox_gp_where(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_reduce(OnnxExec *x, const OnnxNode *n, int kind, char *err, size_t cap);
int ox_gp_slice(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_split(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_concat(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_pad(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_unary(OnnxExec *x, const OnnxNode *n, int kind, float alpha,
                char *err, size_t cap);
int ox_gp_cast(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_matmul(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_matmulinteger(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_dynquant(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_transpose(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_gather(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_conv(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_convt(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_layernorm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
int ox_gp_softmax(OnnxExec *x, const OnnxNode *n, int islog,
                  char *err, size_t cap);
int ox_gp_view(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);

#endif
