// backend_ops.c — see backend_ops.h.
//
// The CPU implementations below are the reference bodies moved verbatim from
// the callers (ONNX executor and vision tower), including their summation
// order and precision. That is deliberate: wiring an adapter to the shared
// table must not change a single output bit. The sharing is in the names and
// the backend record; numeric cleanup, if ever wanted, is a separate,
// measured change with its own conformance run.
#include "backend_ops.h"

#include "gemm_f32.h"
#include "onnx_gpu.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define BO_SSE2 1
static inline __m128 bo_exp_ps(__m128 x) {
    x = _mm_max_ps(x, _mm_set1_ps(-87.0f));
    const __m128 magic = _mm_set1_ps(12582912.0f);
    __m128 y = _mm_add_ps(_mm_mul_ps(x, _mm_set1_ps(1.44269504088896341f)),
                          magic);
    __m128 nf = _mm_sub_ps(y, magic);
    __m128 r = _mm_sub_ps(x, _mm_mul_ps(nf, _mm_set1_ps(0.693145751953125f)));
    r = _mm_sub_ps(r, _mm_mul_ps(nf, _mm_set1_ps(1.428606765330187e-6f)));
    __m128 poly = _mm_set1_ps(1.3888889e-3f);
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(8.3333338e-3f));
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(4.1666668e-2f));
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(1.6666667e-1f));
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(0.5f));
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(1.0f));
    poly = _mm_add_ps(_mm_mul_ps(poly, r), _mm_set1_ps(1.0f));
    __m128i ni = _mm_cvttps_epi32(nf);
    __m128i bits = _mm_slli_epi32(_mm_add_epi32(ni, _mm_set1_epi32(127)), 23);
    return _mm_mul_ps(poly, _mm_castsi128_ps(bits));
}
#endif

// ---- CPU reference implementations ----------------------------------------

// LayerNormalization as the ONNX CPU executor computes it: double moments,
// optional scale/bias broadcast as scalar or repeated vector.
static int cpu_layernorm_f64(float *y, const float *x,
                             const float *g, const float *b,
                             int rows, int cols, double eps,
                             size_t g_n, size_t b_n) {
    if (!y || !x || rows < 0 || cols <= 0) return -1;
    if (g && g_n == 0) return -1;
    if (b && b_n == 0) return -1;
    const size_t D = (size_t)cols;
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * D;
        float *yr = y + (size_t)r * D;
        double mean = 0;
        for (size_t i = 0; i < D; i++) mean += xr[i];
        mean /= (double)D;
        double var = 0;
        for (size_t i = 0; i < D; i++) {
            double d = xr[i] - mean;
            var += d * d;
        }
        var /= (double)D;
        double inv = 1.0 / sqrt(var + eps);
        for (size_t i = 0; i < D; i++) {
            double v = (xr[i] - mean) * inv;
            if (g) v *= g_n == 1 ? g[0] : g[i % g_n];
            if (b) v += b_n == 1 ? b[0] : b[i % b_n];
            yr[i] = (float)v;
        }
    }
    return 0;
}

// Vision tower LayerNorm: single-precision variance and scale. In-place safe.
static int cpu_layernorm_f32(float *y, const float *x,
                             const float *g, const float *b,
                             int rows, int cols, float eps) {
    if (!y || !x || !g || !b || rows < 0 || cols <= 0) return -1;
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * (size_t)cols;
        float *yr = y + (size_t)r * (size_t)cols;
        double sum = 0.0;
        for (int i = 0; i < cols; i++) sum += xr[i];
        float mean = (float)(sum / cols);
        float var = 0.0f;
        for (int i = 0; i < cols; i++) {
            float d = xr[i] - mean;
            var += d * d;
        }
        var /= (float)cols;
        float scale = 1.0f / sqrtf(var + eps);
        for (int i = 0; i < cols; i++)
            yr[i] = (xr[i] - mean) * scale * g[i] + b[i];
    }
    return 0;
}

// Exact GELU, the definition the vision tower and its GPU kernel share.
static int cpu_gelu(float *y, const float *x, size_t n) {
    if (!y || !x) return -1;
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        y[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    }
    return 0;
}

// ONNX Softmax/LogSoftmax along any single axis: [outer, dim, inner],
// double accumulation, stable max subtraction. In-place safe.
static int cpu_softmax_f64(float *y, const float *x,
                           size_t outer, size_t dim, size_t inner, int islog) {
    if (!y || !x) return -1;
    if (outer == 0 || dim == 0 || inner == 0) return 0;
#ifdef BO_SSE2
    // Fast contiguous-row softmax: the acoustic attention maps are
    // [2*L, L] rows, where scalar libm exp was ~10 ms per graph.
    if (!islog && inner == 1 && dim >= 32) {
        const size_t rows = outer;
        for (size_t r = 0; r < rows; r++) {
            const float *xr = x + r * dim;
            float *yr = y + r * dim;
            float mx = xr[0];
            size_t i = 0;
            __m128 vmx = _mm_set1_ps(-INFINITY);
            for (; i + 4 <= dim; i += 4)
                vmx = _mm_max_ps(vmx, _mm_loadu_ps(xr + i));
            float lanes[4];
            _mm_storeu_ps(lanes, vmx);
            for (int k = 0; k < 4; k++) if (lanes[k] > mx) mx = lanes[k];
            for (; i < dim; i++) if (xr[i] > mx) mx = xr[i];
            __m128 vmxb = _mm_set1_ps(mx);
            __m128 vsum = _mm_setzero_ps();
            i = 0;
            for (; i + 4 <= dim; i += 4) {
                __m128 e = bo_exp_ps(_mm_sub_ps(_mm_loadu_ps(xr + i), vmxb));
                _mm_storeu_ps(yr + i, e);
                vsum = _mm_add_ps(vsum, e);
            }
            _mm_storeu_ps(lanes, vsum);
            double sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
            for (; i < dim; i++) {
                float e = expf(xr[i] - mx);
                yr[i] = e;
                sum += e;
            }
            float inv = sum > 0.0 ? (float)(1.0 / sum) : 0.0f;
            __m128 vinv = _mm_set1_ps(inv);
            i = 0;
            for (; i + 4 <= dim; i += 4)
                _mm_storeu_ps(yr + i,
                              _mm_mul_ps(_mm_loadu_ps(yr + i), vinv));
            for (; i < dim; i++) yr[i] *= inv;
        }
        return 0;
    }
#endif
    float *buf = malloc(dim * sizeof *buf);
    if (!buf) return -1;
    for (size_t r = 0; r < outer; r++) {
        for (size_t j = 0; j < inner; j++) {
            size_t base = r * dim * inner + j;
            float mx = -INFINITY;
            for (size_t i = 0; i < dim; i++) {
                float v = x[base + i * inner];
                if (v > mx) mx = v;
            }
            double sum = 0;
            for (size_t i = 0; i < dim; i++) {
                double e = exp((double)x[base + i * inner] - mx);
                buf[i] = (float)e;
                sum += e;
            }
            for (size_t i = 0; i < dim; i++) {
                if (!islog)
                    y[base + i * inner] = (float)(buf[i] / sum);
                else
                    y[base + i * inner] =
                        (float)((double)x[base + i * inner] - mx - log(sum));
            }
        }
    }
    free(buf);
    return 0;
}

// Vision attention softmax over contiguous rows: float max, expf and sum.
// In-place safe.
static int cpu_softmax_f32(float *y, const float *x, int rows, int cols) {
    if (!y || !x || rows < 0 || cols <= 0) return -1;
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * (size_t)cols;
        float *yr = y + (size_t)r * (size_t)cols;
        float mx = xr[0];
        for (int k = 1; k < cols; k++) if (xr[k] > mx) mx = xr[k];
        float sum = 0.0f;
        for (int k = 0; k < cols; k++) {
            float e = expf(xr[k] - mx);
            yr[k] = e;
            sum += e;
        }
        float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (int k = 0; k < cols; k++) yr[k] *= inv;
    }
    return 0;
}

// Elementwise sum. In-place safe.
static int cpu_add(float *y, const float *a, const float *b, size_t n) {
    if (!y || !a || !b) return -1;
    for (size_t i = 0; i < n; i++) y[i] = a[i] + b[i];
    return 0;
}

// Matrix products delegate to the shared fp32 GEMM, which keeps the original
// summation order of both layouts. A zero M or N is a no-op; K = 0 still
// writes zeroes (and the bias, when present) over the output.
static int cpu_matmul_nn(const float *a, int m, int k, const float *b,
                         int n, float *c, const float *bias) {
    if (!a || !b || !c || m < 0 || k < 0 || n < 0) return -1;
    gemm_f32_nn(a, m, k, b, n, c, bias);
    return 0;
}

static int cpu_matmul_nt(const float *a, int m, int k, const float *b,
                         int n, float *c, const float *bias) {
    if (!a || !b || !c || m < 0 || k < 0 || n < 0) return -1;
    gemm_f32_nt(a, m, k, b, n, c, bias);
    return 0;
}

// ---- Device launchers (onnx_gpu.c kernels) ---------------------------------

static int dev_layernorm(unsigned long long o, unsigned long long a,
                         unsigned long long g, unsigned long long b,
                         int rows, int cols, float eps,
                         int has_gamma, int has_beta) {
    return og_layernorm(o, a, g, b, rows, cols, eps, has_gamma, has_beta);
}

static int dev_softmax(int log_softmax, unsigned long long o,
                       unsigned long long a, int rows, int cols) {
    return og_softmax(log_softmax, o, a, rows, cols);
}

static int dev_gelu(unsigned long long o, unsigned long long a, int n) {
    return og_vision_gelu(o, a, n);
}

static int dev_add(unsigned long long o, unsigned long long a,
                   unsigned long long b, int n) {
    return og_vision_add(o, a, b, n);
}

static int dev_matmul_batched(unsigned long long o, unsigned long long a,
                              unsigned long long b,
                              int m, int k, int n, int batch,
                              int astride, int bstride, int ostride) {
    if (m <= 0 || k <= 0 || n <= 0 || batch <= 0) return -1;
    return og_mm_f32(o, a, b, m, k, n, batch, astride, bstride, ostride);
}

static int dev_matmul_nt(unsigned long long o, unsigned long long a,
                         unsigned long long b, int m, int k, int n,
                         int astride, int bstride, int ostride) {
    if (m <= 0 || k <= 0 || n <= 0) return -1;
    return og_mm_f32_nt(o, a, b, m, k, n, astride, bstride, ostride);
}

static int dev_matmul_nn(unsigned long long o, unsigned long long a,
                         unsigned long long b, int m, int k, int n,
                         int astride, int bstride, int ostride) {
    if (m <= 0 || k <= 0 || n <= 0) return -1;
    return og_mm_f32_nn(o, a, b, m, k, n, astride, bstride, ostride);
}

// ---- Registry --------------------------------------------------------------

static const BackendOps backends[] = {
    {
        .name = "cpu",
        .is_device = 0,
        .layernorm_f64 = cpu_layernorm_f64,
        .layernorm_f32 = cpu_layernorm_f32,
        .gelu = cpu_gelu,
        .softmax_f64 = cpu_softmax_f64,
        .softmax_f32 = cpu_softmax_f32,
        .add = cpu_add,
        .matmul_nn = cpu_matmul_nn,
        .matmul_nt = cpu_matmul_nt,
    },
    {
        .name = "cuda",
        .is_device = 1,
        // Host callers still get the generic implementations; device callers
        // use the launchers below.
        .layernorm_f64 = cpu_layernorm_f64,
        .layernorm_f32 = cpu_layernorm_f32,
        .gelu = cpu_gelu,
        .softmax_f64 = cpu_softmax_f64,
        .softmax_f32 = cpu_softmax_f32,
        .add = cpu_add,
        .matmul_nn = cpu_matmul_nn,
        .matmul_nt = cpu_matmul_nt,
        .layernorm_dev = dev_layernorm,
        .softmax_dev = dev_softmax,
        .gelu_dev = dev_gelu,
        .add_dev = dev_add,
        .matmul_batched_dev = dev_matmul_batched,
        .matmul_nt_dev = dev_matmul_nt,
        .matmul_nn_dev = dev_matmul_nn,
    },
};

int backend_ops_count(void) {
    return (int)(sizeof backends / sizeof backends[0]);
}

const BackendOps *backend_ops_at(int i) {
    if (i < 0 || i >= backend_ops_count()) return NULL;
    return &backends[i];
}

const BackendOps *backend_ops_find(const char *name) {
    if (!name || !*name) return NULL;
    for (int i = 0; i < backend_ops_count(); i++)
        if (!strcmp(backends[i].name, name)) return &backends[i];
    return NULL;
}
