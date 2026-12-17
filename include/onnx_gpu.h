// onnx_gpu.h — device side of the native ONNX executor.
//
// The executor keeps host tensors as before; when a tensor is produced on the
// card it also carries a device copy. These wrappers launch the ONNX operator
// kernels from kernels/onnx.ptx. All pointers are CUdeviceptr values
// (unsigned long long). Nothing here falls back silently: an unsupported
// combination returns -1 and the executor decides whether to run it on the CPU.
#ifndef KLLM_ONNX_GPU_H
#define KLLM_ONNX_GPU_H

#include <stddef.h>

// Load kernels/onnx.ptx through the driver. 0 on success.
int  og_init(void);
int  og_ready(void);

// Device memory helpers (thin wrappers over gpu.c).
int  og_dev_alloc(size_t bytes, unsigned long long *out);
void og_dev_free(unsigned long long p, size_t bytes);
// Bytes currently held by the device allocator (live + pooled).
size_t og_dev_bytes(void);
// Drop every cached block back to the driver. Pipelines that allocate a large
// one-shot scratch (the vision tower) call this so the cache does not keep the
// memory away from the next stage.
void og_pool_trim(void);
void   og_dev_peak_reset(void);
size_t og_dev_peak_bytes(void);
int  og_upload(unsigned long long dst, const void *src, size_t n);
int  og_download(void *dst, unsigned long long src, size_t n);
int  og_dev_copy(unsigned long long dst, unsigned long long src, size_t n);
void og_sync(void);
int  og_device_name(char *out, int cap);
const char *og_last_error(void);
// Print allocator/transfer counters when OX_GPU_STATS is set.
void og_print_stats(void);
size_t og_up_bytes(void);
size_t og_dn_bytes(void);
long og_up_count(void);

// Operator launches. Return 0 on success.
// Batched form: A is [batch,M,K] with strides in elements, B is either shared
// across batches (bstride == 0) or [batch,K,N]. O is [batch,M,N].
int og_mm_i8(unsigned long long o, unsigned long long a, unsigned long long b,
             unsigned long long bz, int M, int K, int N, int batch,
             int astride, int bstride, int ostride,
             int azp, int bscalar, int per_col, int a_u, int b_u);
// MatMulInteger with zero points applied outside the inner loop. `sa` holds
// sum(a) for every (batch,row), `sb` sum(b) for every column.
// `azp_dev` is a device u8 holding the A zero point when it is only resident
// on the card (DynamicQuantizeLinear output); pass 0 to use the scalar `azp`.
int og_mm_i8_sums(unsigned long long o, unsigned long long a,
                  unsigned long long b, unsigned long long bz,
                  unsigned long long azp_dev,
                  unsigned long long sa, unsigned long long sb,
                  int M, int K, int N, int batch, int astride, int bstride,
                  int ostride, int azp, int bscalar, int per_col, int rows,
                  int cols);
// CUDA events used by the opt-in OX_GPU_TIME node profiler.
int og_ev_create(void **ev);
void og_ev_destroy(void *ev);
int og_ev_record(void *ev);
int og_ev_sync(void *ev);
double og_ev_ms(void *a, void *b);
// Row sums of A[batch,M,K] u8 -> int32[batch*M].
int og_rowsum_u8(unsigned long long o, unsigned long long a,
                 int M, int K, int batch, int astride);
// Column sums of u8 B[batch,K,N] -> int32[batch*N].
int og_colsum_u8(unsigned long long o, unsigned long long b,
                 int K, int N, int batch, int bstride);
// Cache of column sums for constant weight tensors; drop it when a graph is
// released so recyclced device blocks cannot alias a stale entry.
int  og_colsum_get(unsigned long long b, int K, int N, int bstride,
                   unsigned long long *out);
void og_colsum_reset(void);
int og_mm_f32(unsigned long long o, unsigned long long a, unsigned long long b,
              int M, int K, int N, int batch,
              int astride, int bstride, int ostride);
// kind: 0 add, 1 sub, 2 mul, 3 div.
int og_ew(int kind, unsigned long long o, unsigned long long a,
          unsigned long long b, int rows, int cols, int colblocks,
          int ola, int olb, const int *od, const int *astr, const int *bstr,
          int nd);
// kind: 0 sqrt, 1 reciprocal, 2 sigmoid, 3 isnan, 4 tanh, 5 exp,
// 6 neg, 7 ceil, 8 relu, 9 leaky (alpha used).
int og_unary(int kind, unsigned long long o, unsigned long long a, int n,
             float alpha);
// Where(cond, x, y) with numpy broadcasting; cond is one byte per element.
int og_where(unsigned long long o, unsigned long long c, unsigned long long a,
             unsigned long long b, int rows, int cols, int colblocks,
             int oc, int oa, int ob,
             const int *od, const int *cs, const int *as, const int *bs,
             int nd);
// Strided N-D copy/fill: iterate `total` elements over extents ex[6] (leading
// axes padded with 1s), reading src + sum(idx*ss) and writing dst + sum(idx*ds).
// Element size must be 1, 2, 4 or 8 bytes. All-zero ss broadcasts one source
// element, which is how a zero fill is done.
int og_scopy(int esize, unsigned long long dst, unsigned long long src, int total,
             const int *ds, const int *ss, const int *ex);
// Fill `total` elements with zero (scopy from a pinned zero element).
int og_fill(int esize, unsigned long long dst, int total, const int *ds,
            const int *ex);
// Last-axis reduce. kind: 0 mean, 1 sum, 2 min, 3 max.
int og_reduce(int kind, unsigned long long o, unsigned long long a,
              int rows, int cols);
// Reduce over any single axis, layout [outer, red, inner].
int og_reduce_axis(int kind, unsigned long long o, unsigned long long a,
                   int outer, int red, int inner);
// from/to are ONNX_* dtype codes; -1 when the pair is not in the kernel set.
int og_cast(int from, int to, unsigned long long o, unsigned long long a,
            int n);
int og_dynquant(unsigned long long y, unsigned long long scale,
                unsigned long long zp, unsigned long long a, int n);
int og_transpose(unsigned long long o, unsigned long long a, int rows,
                 int cols, int colblocks, int slast, const int *od,
                 const int *sstr, int nd, int elem_size);
int og_conv1d(unsigned long long o, unsigned long long a, unsigned long long w,
              unsigned long long bias, int has_bias, int N, int C, int L,
              int M, int Lout, int K, int Cg, int group, int stride, int dil,
              int pad);
int og_conv_col(unsigned long long col, unsigned long long a, int L, int Lout,
                int K, int C, int stride, int dil, int pad, int l0);
int og_bias_col(unsigned long long o, unsigned long long bias, int Lout,
                int total);
int og_convt1d(unsigned long long o, unsigned long long a,
               unsigned long long w, unsigned long long bias, int has_bias,
               int N, int Cin, int L, int Cg, int mg, int M, int Lout,
               int K, int group, int stride, int dil, int pad);
int og_softmax(int log_softmax, unsigned long long o, unsigned long long a,
               int rows, int cols);
// LayerNormalization over the trailing `cols` elements of each of `rows` rows.
// gamma/beta are applied only when the corresponding flag bit is set.
int og_layernorm(unsigned long long o, unsigned long long a,
                 unsigned long long gamma, unsigned long long beta,
                 int rows, int cols, float eps, int has_gamma, int has_beta);
// out[M,N] = A[M,K] * B[N,K]^T (ONNX MatMul with transB=1). Explicit row
// strides in elements, no batch. Strides must be multiples of four.
int og_mm_f32_nt(unsigned long long o, unsigned long long a,
                 unsigned long long b, int M, int K, int N,
                 int astride, int bstride, int ostride);
// out[M,N] = A[M,K] * B[K,N] with explicit row strides, no batch. Used for
// attention P*V, where the value rows are interleaved in a wider tensor.
int og_mm_f32_nn(unsigned long long o, unsigned long long a,
                 unsigned long long b, int M, int K, int N,
                 int astride, int bstride, int ostride);
// Exact GELU over n elements.
int og_vision_gelu(unsigned long long o, unsigned long long a, int n);
// o[i] = a[i] + bias[i % cols], a [rows, cols] tile held flat.
int og_vision_bias(unsigned long long o, unsigned long long a,
                   unsigned long long bias, int cols, int total);
// Elementwise sum (residual connection).
int og_vision_add(unsigned long long o, unsigned long long a,
                  unsigned long long b, int n);
// qkv bias + 2D vision RoPE in place on [n, 3*H*D]; cs/sn are cos/sin of the
// per-(token, pair) angles, laid out as [token][pair]. `scale` multiplies the
// q part only (1/sqrt(head_dim)) so the attention GEMM needs no extra pass.
int og_vision_qkv_rope(unsigned long long qkv, unsigned long long bias,
                       unsigned long long cs, unsigned long long sn,
                       int H, int D, int total, float scale);
// Gemma 4 vision tower helpers (RMSNorm weighted/weightless, clamp, position
// add, GEGLU, 2D NEOX RoPE, 3x3 average pool, strided softmax). All are
// in-place-safe and return 0 on success, -1 on a launch error.
int og_g4_rmsnorm(unsigned long long o, unsigned long long a,
                  unsigned long long w, int rows, int cols, float eps,
                  int weighted);
int og_g4_clamp(unsigned long long o, unsigned long long a, int n,
                float lo, float hi);
int og_g4_pos_add(unsigned long long x, unsigned long long px,
                  unsigned long long py, int total, int C, int Wp);
int og_g4_geglu(unsigned long long o, unsigned long long gate,
                unsigned long long up, int n);
int og_g4_rope2d(unsigned long long x, unsigned long long cosx,
                 unsigned long long sinx, unsigned long long cosy,
                 unsigned long long siny, int Wp, int H, int D, int total);
int og_g4_pool(unsigned long long o, unsigned long long a, int total, int C,
               int Wp, int out_x, int M, float scale);
int og_g4_softmax(unsigned long long p, int rows, int cols, int stride);
// Gather along one axis; indices are 1-D or scalar, int32 or int64.
int og_gather(unsigned long long o, unsigned long long a,
              unsigned long long idx, int outer, int axis_dim, int inner,
              int K, int total, int esize, int i64);

#endif
