// onnx_exec_cpu.c — CPU math/data-parallel operator implementations and their
// workers (elementwise, unary, cast, reductions, softmax, matmul, quantize,
// conv/convtranspose, layernorm, random). Shape and data-movement ops live in
// onnx_exec_cpu_shape.c; shared helpers in onnx_exec.c; device ops in
// onnx_exec_gpu.c. See onnx_exec.c for the dispatcher and operator tables.
#include "onnx_exec_internal.h"
#include "backend_ops.h"
#include "par.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const float *fp(const OtTensor *t) { return (const float *)t->data; }
static float *fw(OtTensor *t) { return (float *)t->data; }

// Integer pow (ONNX Pow on shape tensors); a negative exponent has no
// meaningful integer result and is left at zero.
static int64_t i_pow(int64_t b, int64_t e) {
    if (e < 0) return 0;
    int64_t r = 1;
    while (e) {
        if (e & 1) r *= b;
        b *= b;
        e >>= 1;
    }
    return r;
}

// ---- parallel helpers for hot elementwise loops ---------------------------
typedef struct {
    int kind;
    const void *a, *b;
    void *o;
    int nd;
    int64_t od[OX_MAX_DIM];
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM];
    size_t rows, cols;
    int is64;
} EwJob;

// Source offsets of the first element of output row `row` (all dims but the
// last). The last dim is walked with its own stride inside the worker.
static void ew_row_offsets(const EwJob *j, size_t row, size_t *ia, size_t *ib) {
    *ia = *ib = 0;
    for (int d = j->nd - 2; d >= 0; d--) {
        size_t idx = row % (size_t)j->od[d];
        row /= (size_t)j->od[d];
        *ia += idx * j->sa[d];
        *ib += idx * j->sb[d];
    }
}

static void ew_arith_worker(void *arg, int id) {
    const EwJob *j = arg;
    size_t ia, ib;
    ew_row_offsets(j, (size_t)id, &ia, &ib);
    size_t la = j->sa[j->nd - 1], lb = j->sb[j->nd - 1];
    size_t base = (size_t)id * j->cols;
    if (j->is64) {
        const int64_t *va = j->a, *vb = j->b;
        int64_t *vo = j->o;
        for (size_t q = 0; q < j->cols; q++, ia += la, ib += lb) {
            int64_t av = va[ia], bv = vb[ib];
            switch (j->kind) {
            case EW_ADD: vo[base + q] = av + bv; break;
            case EW_SUB: vo[base + q] = av - bv; break;
            case EW_MUL: vo[base + q] = av * bv; break;
            case EW_DIV: vo[base + q] = bv ? av / bv : 0; break;
            case EW_POW: vo[base + q] = i_pow(av, bv); break;
            }
        }
    } else {
        const float *va = j->a, *vb = j->b;
        float *vo = j->o;
        for (size_t q = 0; q < j->cols; q++, ia += la, ib += lb) {
            float av = va[ia], bv = vb[ib];
            switch (j->kind) {
            case EW_ADD: vo[base + q] = av + bv; break;
            case EW_SUB: vo[base + q] = av - bv; break;
            case EW_MUL: vo[base + q] = av * bv; break;
            case EW_DIV: vo[base + q] = av / bv; break;
            }
        }
    }
}

static inline float un_apply(int kind, float v, float p) {
    switch (kind) {
    case UN_SQRT: return sqrtf(v);
    case UN_RECIP: return 1.0f / v;
    case UN_SIGMOID: return 1.0f / (1.0f + expf(-v));
    case UN_TANH: return tanhf(v);
    case UN_EXP: return expf(v);
    case UN_NEG: return -v;
    case UN_CEIL: return ceilf(v);
    case UN_FLOOR: return floorf(v);
    case UN_ERF: return erff(v);
    case UN_RELU: return v > 0 ? v : 0;
    case UN_LEAKY: return v > 0 ? v : v * p;
    case UN_SOFTPLUS: return v > 20 ? v : log1pf(expf(v));
    default: return 0;
    }
}

typedef struct {
    int kind;
    const void *a;
    void *o;
    size_t n, chunk;
    float p;               // LeakyRelu slope
} UnJob;

static void un_worker(void *arg, int id) {
    const UnJob *j = arg;
    size_t lo = (size_t)id * j->chunk;
    size_t hi = lo + j->chunk;
    if (hi > j->n) hi = j->n;
    const float *va = j->a;
    float *vo = j->o;
    if (j->kind == UN_ISNAN) {
        for (size_t i = lo; i < hi; i++) ((uint8_t *)j->o)[i] = isnan(va[i]) ? 1 : 0;
        return;
    }
    for (size_t i = lo; i < hi; i++) vo[i] = un_apply(j->kind, va[i], j->p);
}

// ---- cast / dynamic quantize workers --------------------------------------

typedef struct {
    const void *a;
    void *o;
    int from, to;
    size_t n;
} CastJob;

static void cast_worker(void *arg, int id) {
    const CastJob *j = arg;
    size_t lo, hi, chunk;
    ox_par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
    for (size_t i = lo; i < hi; i++) {
        double v;
        switch (j->from) {
        case ONNX_FLOAT: v = ((const float *)j->a)[i]; break;
        case ONNX_INT64: v = (double)((const int64_t *)j->a)[i]; break;
        case ONNX_INT32: v = (double)((const int32_t *)j->a)[i]; break;
        case ONNX_UINT8: v = (double)((const uint8_t *)j->a)[i]; break;
        case ONNX_INT8: v = (double)((const int8_t *)j->a)[i]; break;
        default: v = (double)((const uint8_t *)j->a)[i]; break;
        }
        switch (j->to) {
        case ONNX_FLOAT: ((float *)j->o)[i] = (float)v; break;
        case ONNX_INT64: ((int64_t *)j->o)[i] = (int64_t)v; break;
        case ONNX_INT32: ((int32_t *)j->o)[i] = (int32_t)v; break;
        case ONNX_UINT8: ((uint8_t *)j->o)[i] = (uint8_t)v; break;
        case ONNX_INT8: ((int8_t *)j->o)[i] = (int8_t)v; break;
        case ONNX_BOOL: ((uint8_t *)j->o)[i] = v != 0; break;
        }
    }
}

typedef struct {
    const float *a;
    uint8_t *y;
    size_t n;
    float scale, zp;
    float *mn, *mx;      // per-thread partials for the reduction pass
} DqJob;

static void dq_minmax_worker(void *arg, int id) {
    const DqJob *j = arg;
    size_t lo, hi, chunk;
    ox_par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
    float mn = INFINITY, mx = -INFINITY;
    for (size_t i = lo; i < hi; i++) {
        float v = j->a[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    j->mn[id] = mn;
    j->mx[id] = mx;
}

static void dq_quant_worker(void *arg, int id) {
    const DqJob *j = arg;
    size_t lo, hi, chunk;
    ox_par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
    for (size_t i = lo; i < hi; i++) {
        float q = nearbyintf(j->a[i] / j->scale) + j->zp;
        j->y[i] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
    }
}

// ---- elementwise ----------------------------------------------------------

int ox_exec_elementwise(OnnxExec *x, const OnnxNode *n, int kind,
                            char *err, size_t cap) {
    const OtTensor *a, *b, *c = NULL;
    if (kind == EW_WHERE) {
        c = ox_map_find(x, n->inputs[0])->t;        // condition
        a = ox_map_find(x, n->inputs[1])->t;        // x
        b = ox_map_find(x, n->inputs[2])->t;        // y
    } else {
        a = ox_map_find(x, n->inputs[0])->t;
        b = ox_map_find(x, n->inputs[1])->t;
    }
    int nd;
    int64_t od[OX_MAX_DIM];
    if (ox_bcast_dims(a, b, od, &nd)) return ox_fail(err, cap, "shape mismatch");
    if (c) {
        if (c->ndim > nd) {
            // Condition is rankier: merge it first, then re-merge x and y.
            int nc = c->ndim;
            int64_t oc[OX_MAX_DIM];
            for (int i = 0; i < nc; i++) oc[i] = c->dim[i];
            if (ox_bcast_dims3(a, oc, nc) || ox_bcast_dims3(b, oc, nc))
                return ox_fail(err, cap, "shape mismatch");
            memcpy(od, oc, sizeof(int64_t) * (size_t)nc);
            nd = nc;
        } else if (ox_bcast_dims3(c, od, nd)) {
            return ox_fail(err, cap, "shape mismatch");
        }
    }
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM], sc[OX_MAX_DIM];
    ox_bcast_strides(a, od, nd, sa);
    ox_bcast_strides(b, od, nd, sb);
    if (c) ox_bcast_strides(c, od, nd, sc);

    size_t outn = 1;
    for (int i = 0; i < nd; i++) outn *= (size_t)od[i];

    int cmp = kind == EW_EQ || kind == EW_LESS || kind == EW_GE ||
              kind == EW_LE || kind == EW_GT;
    int out_dtype = cmp ? ONNX_BOOL : a->dtype;
    OtTensor *o = ox_ot_new(out_dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");

    if (kind == EW_WHERE) {
        const uint8_t *cond = c->data;
        size_t es = ox_dtype_size(a->dtype);
        size_t ia = 0, ib = 0, ic = 0;
        int idx[OX_MAX_DIM] = {0};
        for (size_t k = 0; k < outn; k++) {
            const void *src = cond[ic] ? (const char *)a->data + ia * es
                                       : (const char *)b->data + ib * es;
            memcpy((char *)o->data + k * es, src, es);
            for (int d = nd - 1; d >= 0; d--) {
                if (++idx[d] < od[d]) {
                    ia += sa[d]; ib += sb[d]; ic += sc[d];
                    break;
                }
                idx[d] = 0;
                ia -= sa[d] * (od[d] - 1);
                ib -= sb[d] * (od[d] - 1);
                ic -= sc[d] * (od[d] - 1);
            }
        }
    } else if (cmp) {
        uint8_t *vo = o->data;
        size_t ia = 0, ib = 0;
        int idx[OX_MAX_DIM] = {0};
        int ints = a->dtype == ONNX_INT64 || a->dtype == ONNX_INT32 ||
                   a->dtype == ONNX_INT8 || a->dtype == ONNX_UINT8 ||
                   a->dtype == ONNX_BOOL;
        for (size_t k = 0; k < outn; k++) {
            int res;
            if (ints) {
                int64_t x = ox_i64_at(a, ia), y = ox_i64_at(b, ib);
                res = kind == EW_EQ ? x == y : kind == EW_LESS ? x < y :
                      kind == EW_GE ? x >= y : kind == EW_LE ? x <= y : x > y;
            } else {
                double x = fp(a)[ia], y = fp(b)[ib];
                res = kind == EW_EQ ? x == y : kind == EW_LESS ? x < y :
                      kind == EW_GE ? x >= y : kind == EW_LE ? x <= y : x > y;
            }
            vo[k] = (uint8_t)res;
            for (int d = nd - 1; d >= 0; d--) {
                if (++idx[d] < od[d]) { ia += sa[d]; ib += sb[d]; break; }
                idx[d] = 0;
                ia -= sa[d] * (od[d] - 1);
                ib -= sb[d] * (od[d] - 1);
            }
        }
    } else {
        int ints = a->dtype != ONNX_FLOAT && a->dtype != ONNX_DOUBLE;
        int is64 = a->dtype == ONNX_INT64;
        size_t cols = (size_t)od[nd - 1];
        size_t rows = cols ? outn / cols : 0;
        if (rows >= 2 && cols >= 128 && outn >= 65536 && par_threads() > 1) {
            EwJob j = { .kind = kind, .a = a->data, .b = b->data, .o = o->data,
                        .nd = nd, .rows = rows, .cols = cols, .is64 = is64 };
            memcpy(j.od, od, sizeof(int64_t) * (size_t)nd);
            memcpy(j.sa, sa, sizeof(size_t) * (size_t)nd);
            memcpy(j.sb, sb, sizeof(size_t) * (size_t)nd);
            par_run((int)rows, ew_arith_worker, &j);
        } else {
            const float *va = fp(a), *vb = fp(b);
            float *vo = fw(o);
            size_t ia = 0, ib = 0;
            int idx[OX_MAX_DIM] = {0};
            for (size_t k = 0; k < outn; k++) {
                if (ints) {
                    int64_t av = ox_i64_at(a, ia), bv = ox_i64_at(b, ib);
                    int64_t r = 0;
                    switch (kind) {
                    case EW_ADD: r = av + bv; break;
                    case EW_SUB: r = av - bv; break;
                    case EW_MUL: r = av * bv; break;
                    case EW_DIV: r = bv ? av / bv : 0; break;
                    case EW_POW: r = i_pow(av, bv); break;
                    }
                    ox_i_store(o, k, r);
                } else {
                    float av = va[ia], bv = vb[ib];
                    switch (kind) {
                    case EW_ADD: vo[k] = av + bv; break;
                    case EW_SUB: vo[k] = av - bv; break;
                    case EW_MUL: vo[k] = av * bv; break;
                    case EW_DIV: vo[k] = av / bv; break;
                    case EW_POW: vo[k] = powf(av, bv); break;
                    }
                }
                for (int d = nd - 1; d >= 0; d--) {
                    if (++idx[d] < od[d]) { ia += sa[d]; ib += sb[d]; break; }
                    idx[d] = 0;
                    ia -= sa[d] * (od[d] - 1);
                    ib -= sb[d] * (od[d] - 1);
                }
            }
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- unary ----------------------------------------------------------------


int ox_exec_unary(OnnxExec *x, const OnnxNode *n, int kind, float param,
                      char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int dt = kind == UN_NOT || kind == UN_ISNAN ? ONNX_BOOL : a->dtype;
    OtTensor *o = ox_ot_new(dt, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    if (kind == UN_ISNAN) {
        const float *va = fp(a);
        uint8_t *bo = o->data;
        for (size_t i = 0; i < a->nelem; i++) bo[i] = isnan(va[i]) ? 1 : 0;
    } else if (kind != UN_NOT && a->nelem >= 65536 && par_threads() > 1) {
        int nt = par_threads();
        size_t chunk = (a->nelem + (size_t)nt - 1) / (size_t)nt;
        UnJob j = { .kind = kind, .a = a->data, .o = o->data,
                    .n = a->nelem, .chunk = chunk, .p = param };
        par_run(nt, un_worker, &j);
    } else if (kind != UN_NOT) {
        const float *va = fp(a);
        float *vo = fw(o);
        for (size_t i = 0; i < a->nelem; i++) vo[i] = un_apply(kind, va[i], param);
    }
    if (kind == UN_NOT) {
        const uint8_t *b = a->data;
        uint8_t *bo = o->data;
        for (size_t i = 0; i < a->nelem; i++) bo[i] = b[i] ? 0 : 1;
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- cast -----------------------------------------------------------------

int ox_exec_cast(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int64_t to = 0;
    if (!ox_attr_i(n, "to", &to)) return ox_fail(err, cap, "Cast without 'to'");
    OtTensor *o = ox_ot_new((int)to, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "unsupported cast to %s", onnx_dtype_name((int)to));
    if (a->nelem >= 65536 && par_threads() > 1) {
        CastJob j = { a->data, o->data, a->dtype, o->dtype, a->nelem };
        par_run(par_threads(), cast_worker, &j);
    } else {
    for (size_t i = 0; i < a->nelem; i++) {
        double v;
        switch (a->dtype) {
        case ONNX_FLOAT: v = fp(a)[i]; break;
        case ONNX_INT64: v = (double)ox_i64_at(a, i); break;
        case ONNX_INT32: v = (double)((const int32_t *)a->data)[i]; break;
        case ONNX_UINT8: v = (double)((const uint8_t *)a->data)[i]; break;
        case ONNX_INT8: v = (double)((const int8_t *)a->data)[i]; break;
        case ONNX_BOOL: v = (double)((const uint8_t *)a->data)[i]; break;
        default: ox_ot_release(o); return ox_fail(err, cap, "cast from %s", onnx_dtype_name(a->dtype));
        }
        switch (o->dtype) {
        case ONNX_FLOAT: fw(o)[i] = (float)v; break;
        case ONNX_INT64: ((int64_t *)o->data)[i] = (int64_t)v; break;
        case ONNX_INT32: ((int32_t *)o->data)[i] = (int32_t)v; break;
        case ONNX_UINT8: ((uint8_t *)o->data)[i] = (uint8_t)v; break;
        case ONNX_INT8: ((int8_t *)o->data)[i] = (int8_t)v; break;
        case ONNX_BOOL: ((uint8_t *)o->data)[i] = v != 0; break;
        }
    }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- reductions -----------------------------------------------------------

// Mixed-radix odometer over the reduced axes only. Advancing every reduced
// axis at every step skipped combinations when dimensions shared a factor, so
// a default all-axes reduction read only a fraction of the tensor.
static void reduce_next(int *ridx, const int *red, const int64_t *dim, int ndim) {
    for (int i = ndim - 1; i >= 0; i--) {
        if (!red[i]) continue;
        if (++ridx[i] < (int)dim[i]) return;
        ridx[i] = 0;
    }
}

int ox_exec_reduce(OnnxExec *x, const OnnxNode *n, int kind,
                       char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *axes = n->n_inputs > 1 && n->inputs[1][0]
                           ? ox_map_find(x, n->inputs[1])->t : NULL;
    int64_t keepdims = 1;
    ox_attr_i(n, "keepdims", &keepdims);
    int64_t noop = 0;
    ox_attr_i(n, "noop_with_empty_axes", &noop);
    int red[OX_MAX_DIM] = {0};
    // Older opsets carry the axes as an attribute; newer ones as a second
    // input. Ignoring the attribute reduced the whole tensor to a scalar and
    // broke every layer norm in graphs exported with the attribute form.
    int have_axes = 0;
    if (axes && axes->nelem) {
        for (size_t i = 0; i < axes->nelem; i++) {
            int64_t ax = ox_i64_at(axes, i);
            if (ax < 0) ax += a->ndim;
            if (ax < 0 || ax >= a->ndim) return ox_fail(err, cap, "reduce axis out of range");
            red[ax] = 1;
            have_axes = 1;
        }
    } else if (axes || onnx_attr(n, "axes")) {
        const OnnxAttr *aa = onnx_attr(n, "axes");
        for (int i = 0; aa && i < (int)aa->n_ints; i++) {
            int64_t ax = aa->ints[i];
            if (ax < 0) ax += a->ndim;
            if (ax < 0 || ax >= a->ndim) return ox_fail(err, cap, "reduce axis out of range");
            red[ax] = 1;
            have_axes = 1;
        }
    }
    if (!have_axes && !(noop && (axes || onnx_attr(n, "axes"))))
        for (int i = 0; i < a->ndim; i++) red[i] = 1;

    int64_t full[OX_MAX_DIM];
    for (int i = 0; i < a->ndim; i++) full[i] = red[i] ? 1 : a->dim[i];
    OtTensor *tmp = ox_ot_new(a->dtype, a->ndim, full);
    if (!tmp) return ox_fail(err, cap, "out of memory");

    size_t os[OX_MAX_DIM];
    ox_strides_of(a->dim, a->ndim, os);   // index the source, not the reduced view
    size_t outn = 1;
    for (int i = 0; i < a->ndim; i++) outn *= (size_t)full[i];

    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < outn; k++) {
        size_t base = 0;
        size_t cnt = 1;
        for (int i = 0; i < a->ndim; i++) {
            base += (size_t)idx[i] * os[i];
            if (red[i]) cnt *= (size_t)a->dim[i];
        }
        if (kind == RD_MEAN) {
            double acc = 0;
            int ridx[OX_MAX_DIM] = {0};
            for (size_t c = 0; c < cnt; c++) {
                size_t p = base;
                for (int i = 0; i < a->ndim; i++)
                    if (red[i]) p += (size_t)ridx[i] * os[i];
                reduce_next(ridx, red, a->dim, a->ndim);
                acc += fp(a)[p];
            }
            fw(tmp)[k] = (float)(acc / (double)(cnt ? cnt : 1));
        } else if (kind == RD_SUM) {
            if (a->dtype == ONNX_INT64) {
                int64_t acc = 0;
                int ridx[OX_MAX_DIM] = {0};
                for (size_t c = 0; c < cnt; c++) {
                    size_t p = base;
                    for (int i = 0; i < a->ndim; i++)
                        if (red[i]) p += (size_t)ridx[i] * os[i];
                    reduce_next(ridx, red, a->dim, a->ndim);
                    acc += ox_i64_at(a, p);
                }
                ((int64_t *)tmp->data)[k] = acc;
            } else {
                double acc = 0;
                int ridx[OX_MAX_DIM] = {0};
                for (size_t c = 0; c < cnt; c++) {
                    size_t p = base;
                    for (int i = 0; i < a->ndim; i++)
                        if (red[i]) p += (size_t)ridx[i] * os[i];
                    reduce_next(ridx, red, a->dim, a->ndim);
                    acc += fp(a)[p];
                }
                fw(tmp)[k] = (float)acc;
            }
        } else if (kind == RD_L2) {
            double acc = 0;
            int ridx[OX_MAX_DIM] = {0};
            for (size_t c = 0; c < cnt; c++) {
                size_t p = base;
                for (int i = 0; i < a->ndim; i++)
                    if (red[i]) p += (size_t)ridx[i] * os[i];
                reduce_next(ridx, red, a->dim, a->ndim);
                double v = fp(a)[p];
                acc += v * v;
            }
            fw(tmp)[k] = (float)sqrt(acc);
        } else {
            int is_max = kind == RD_MAX;
            int64_t besti = 0;
            double best = is_max ? -INFINITY : INFINITY;
            int ridx[OX_MAX_DIM] = {0};
            for (size_t c = 0; c < cnt; c++) {
                size_t p = base;
                for (int i = 0; i < a->ndim; i++)
                    if (red[i]) p += (size_t)ridx[i] * os[i];
                reduce_next(ridx, red, a->dim, a->ndim);
                double v = a->dtype == ONNX_INT64 ? (double)ox_i64_at(a, p) : (double)fp(a)[p];
                if (is_max ? (v > best) : (v < best)) { best = v; besti = (int64_t)v; }
            }
            if (a->dtype == ONNX_INT64) ((int64_t *)tmp->data)[k] = besti;
            else fw(tmp)[k] = (float)best;
        }
        for (int i = a->ndim - 1; i >= 0; i--) {
            if (++idx[i] < full[i]) break;
            idx[i] = 0;
        }
    }

    OtTensor *o = tmp;
    if (!keepdims) {
        int64_t sq[OX_MAX_DIM];
        int nd = 0;
        for (int i = 0; i < a->ndim; i++) if (!red[i]) sq[nd++] = a->dim[i];
        if (nd != a->ndim) {
            o = ox_ot_new(a->dtype, nd, sq);
            if (!o) { ox_ot_release(tmp); return ox_fail(err, cap, "out of memory"); }
            memcpy(o->data, tmp->data, tmp->nelem * ox_dtype_size(a->dtype));
            ox_ot_release(tmp);
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- softmax --------------------------------------------------------------

int ox_exec_softmax(OnnxExec *x, const OnnxNode *n, int kind,
                        char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int64_t axis = -1;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return ox_fail(err, cap, "softmax axis");
    size_t outer = 1, dim = (size_t)a->dim[axis], inner = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    OtTensor *o = ox_ot_new(a->dtype, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    const BackendOps *bo = backend_ops_find("cpu");
    if (!bo) {
        ox_ot_release(o);
        return ox_fail(err, cap, "backend ops 'cpu' unavailable");
    }
    if (bo->softmax_f64(fw(o), fp(a), outer, dim, inner,
                        kind == SM_LOGSOFTMAX) != 0) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int32_t ox_zp_at(const OtTensor *t, size_t i) {
    if (!t || t->nelem <= i) return 0;
    switch (t->dtype) {
    case ONNX_UINT8: return ((const uint8_t *)t->data)[i];
    case ONNX_INT8:  return ((const int8_t *)t->data)[i];
    case ONNX_INT32: return ((const int32_t *)t->data)[i];
    case ONNX_INT64: return (int32_t)((const int64_t *)t->data)[i];
    case ONNX_FLOAT: return (int32_t)fp(t)[i];
    default: return 0;
    }
}

// ---- matmul ---------------------------------------------------------------

// Broadcast the batch dimensions of two >=2-D operands into `od` and report
// the operand batch ranks.
static int bcast_batch_dims(const OtTensor *a, const OtTensor *b,
                            int *abd, int *bbd, int *bd_out, int64_t *od,
                            int max_bd, char *err, size_t cap, const char *op) {
    int ab = a->ndim - 2, bb = b->ndim - 2;
    int bd = ab > bb ? ab : bb;
    *abd = ab; *bbd = bb; *bd_out = bd;
    if (bd > max_bd) return ox_fail(err, cap, "%s rank too large", op);
    for (int i = 0; i < bd; i++) {
        int ia = ab - bd + i, ib = bb - bd + i;
        int64_t da = ia >= 0 ? a->dim[ia] : 1;
        int64_t db = ib >= 0 ? b->dim[ib] : 1;
        if (da != db && da != 1 && db != 1)
            return ox_fail(err, cap, "%s batch mismatch", op);
        od[i] = da > db ? da : db;
    }
    return 0;
}

// Map one output batch index onto the corresponding operand batch offsets.
static void bcast_batch_offsets(size_t bt, int bd, const int64_t *od,
                                const OtTensor *a, int abd,
                                const OtTensor *b, int bbd,
                                size_t *ai, size_t *bi) {
    *ai = *bi = 0;
    if (!bd) return;
    int idx[OX_MAX_DIM] = {0};
    size_t rem = bt;
    for (int i = bd - 1; i >= 0; i--) {
        idx[i] = (int)(rem % (size_t)od[i]);
        rem /= (size_t)od[i];
    }
    size_t astep = 1, bstep = 1;
    for (int i = abd - 1; i >= 0; i--) {
        if (a->dim[i] != 1) *ai += (size_t)idx[bd - abd + i] * astep;
        astep *= (size_t)a->dim[i];
    }
    for (int i = bbd - 1; i >= 0; i--) {
        if (b->dim[i] != 1) *bi += (size_t)idx[bd - bbd + i] * bstep;
        bstep *= (size_t)b->dim[i];
    }
}

int ox_exec_matmul(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    if (a->ndim < 1 || b->ndim < 1)
        return ox_fail(err, cap, "matmul on a scalar is not defined");
    if (a->dtype != ONNX_FLOAT || b->dtype != ONNX_FLOAT)
        return ox_fail(err, cap, "matmul: only f32 is implemented");
    // ONNX promotes a 1-D A to [1,K] and a 1-D B to [K,1], then removes the
    // added dimension from the result. Keep stack views so the shared GEMM
    // path below handles every rank combination.
    int a1 = a->ndim == 1, b1 = b->ndim == 1;
    OtTensor av = *a, bv = *b;
    const OtTensor *A = a, *B = b;
    if (a1) { av.ndim = 2; av.dim[0] = 1; av.dim[1] = a->dim[0]; A = &av; }
    if (b1) { bv.ndim = 2; bv.dim[0] = b->dim[0]; bv.dim[1] = 1; B = &bv; }
    int64_t M = A->dim[A->ndim - 2], K = A->dim[A->ndim - 1];
    int64_t K2 = B->dim[B->ndim - 2], N = B->dim[B->ndim - 1];
    if (K != K2) return ox_fail(err, cap, "matmul K mismatch %lld vs %lld",
                             (long long)K, (long long)K2);
    // The shared GEMM takes int dimensions; a tensor this large cannot be
    // allocated anyway, so refuse instead of truncating the shape.
    if (M > INT32_MAX || K > INT32_MAX || N > INT32_MAX)
        return ox_fail(err, cap, "matmul shape exceeds int32");

    int abd, bbd, bd;
    int64_t od[OX_MAX_DIM];
    if (bcast_batch_dims(A, B, &abd, &bbd, &bd, od, OX_MAX_DIM, err, cap, "matmul"))
        return -1;
    int nd = bd;
    if (!a1) od[nd++] = M;
    if (!b1) od[nd++] = N;
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");

    size_t batches = 1;
    for (int i = 0; i < bd; i++) batches *= (size_t)od[i];

    for (size_t bt = 0; bt < batches; bt++) {
        size_t ai, bi;
        bcast_batch_offsets(bt, bd, od, A, abd, B, bbd, &ai, &bi);
        const float *Ap = fp(A) + ai * (size_t)M * (size_t)K;
        const float *Bp = fp(B) + bi * (size_t)K * (size_t)N;
        float *Op = fw(o) + bt * (size_t)M * (size_t)N;
        // Shared fp32 GEMM through the CPU backend record: rows are split
        // across the worker pool and the summation order over k per element
        // is fixed, so results stay bit-identical to the old local loop.
        const BackendOps *bo = backend_ops_find("cpu");
        if (!bo) {
            ox_ot_release(o);
            return ox_fail(err, cap, "backend ops 'cpu' unavailable");
        }
        if (bo->matmul_nn(Ap, (int)M, (int)K, Bp, (int)N, Op, NULL)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "matmul: shared GEMM failed");
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

#ifdef __SSE4_1__
#include <smmintrin.h>
#define MI_SIMD 1
#endif

// Row/column blocking for MatMulInteger; see the comment in ox_exec_matmulinteger.
enum { MI_IB = 6, MI_JB = 384 };

static void mi_accum_multi(const int32_t *av, int ib, const void *row, int b_u,
                           int32_t *acc, int64_t stride, int64_t N);

typedef struct {
    int64_t M, K, N, nblk;
    const uint8_t *Abase_u;
    const int8_t *Abase_s;
    const uint8_t *Bbase_u;
    int a_u, b_u, per_col, per_row;
    const OtTensor *azp;
    int32_t azero, bzero;
    const int32_t *bz;
    int32_t *O;
    size_t batches;
    const size_t *aoff, *boff;
    int32_t *acc;   // nthreads * MI_IB * MI_JB
    int32_t *rs;    // nthreads * MI_IB
} MiJob;

// One (batch, row-block) task: computes MI_IB output rows over all columns,
// reading each B row once for the whole block. Integer dot products are exact,
// so the blocked/threaded order matches the scalar result bit for bit.
static void mi_worker(void *arg, int id) {
    const MiJob *j = arg;
    size_t bt = (size_t)id / (size_t)j->nblk;
    int64_t blk = (int64_t)((size_t)id % (size_t)j->nblk);
    int64_t i0 = blk * MI_IB;
    int ib = (int)(j->M - i0 < MI_IB ? j->M - i0 : MI_IB);
    int64_t M = j->M, K = j->K, N = j->N;

    const uint8_t *Au = j->Abase_u + j->aoff[bt] * (size_t)M * (size_t)K;
    const int8_t  *As = j->Abase_s + j->aoff[bt] * (size_t)M * (size_t)K;
    const void *b_raw = j->Bbase_u + j->boff[bt] * (size_t)K * (size_t)N;
    int32_t *O = j->O + bt * (size_t)M * (size_t)N;

    int32_t *acc = j->acc + (size_t)par_tid() * MI_IB * MI_JB;
    int32_t *rs = j->rs + (size_t)par_tid() * MI_IB;

    for (int r = 0; r < ib; r++) {
        int64_t i = i0 + r;
        int32_t azi = j->per_row ? ox_zp_at(j->azp, (size_t)i) : j->azero;
        int32_t sum = 0;
        if (j->a_u) {
            const uint8_t *arow = Au + (size_t)i * K;
            for (int64_t k = 0; k < K; k++) sum += (int32_t)arow[k] - azi;
        } else {
            const int8_t *arow = As + (size_t)i * K;
            for (int64_t k = 0; k < K; k++) sum += (int32_t)arow[k] - azi;
        }
        rs[r] = sum;
    }

    for (int64_t j0 = 0; j0 < N; j0 += MI_JB) {
        int jb = (int)(N - j0 < MI_JB ? N - j0 : MI_JB);
        memset(acc, 0, (size_t)ib * (size_t)jb * sizeof(int32_t));
        int32_t avs[MI_IB];
        for (int64_t k = 0; k < K; k++) {
            const void *brow = (const uint8_t *)b_raw + (size_t)k * (size_t)N + (size_t)j0;
            for (int r = 0; r < ib; r++) {
                int64_t i = i0 + r;
                int32_t azi = j->per_row ? ox_zp_at(j->azp, (size_t)i) : j->azero;
                avs[r] = j->a_u ? (int32_t)((const uint8_t *)Au)[(size_t)i * K + (size_t)k] - azi
                                : (int32_t)((const int8_t *)As)[(size_t)i * K + (size_t)k] - azi;
            }
            mi_accum_multi(avs, ib, brow, j->b_u, acc, jb, jb);
        }
        for (int r = 0; r < ib; r++) {
            int32_t *arow = acc + (size_t)r * (size_t)jb;
            int32_t sum = rs[r];
            if (j->per_col)
                for (int q = 0; q < jb; q++) arow[q] -= j->bz[j0 + q] * sum;
            else if (j->bzero)
                for (int q = 0; q < jb; q++) arow[q] -= j->bzero * sum;
            memcpy(O + (size_t)(i0 + r) * (size_t)N + (size_t)j0,
                   arow, (size_t)jb * sizeof(int32_t));
        }
    }
}

// acc[j] += av * row[j] for a length-N row of int8 or uint8. Split from the
// zero-point handling: the integer dot product is exact, so subtracting the
// zero point once per row (bz[j] * sum_k av) gives the identical result while
// keeping the hot loop a plain vector multiply-add.
// acc[r*stride + j] += av[r] * row[j] for r < ib: one load of the B row feeds
// every activation row in the block.
static void mi_accum_multi(const int32_t *av, int ib, const void *row, int b_u,
                           int32_t *acc, int64_t stride, int64_t N) {
    int64_t j = 0;
#ifdef MI_SIMD
    __m128i va[8];
    int ibv = ib < 8 ? ib : 8;
    for (int r = 0; r < ibv; r++) va[r] = _mm_set1_epi32(av[r]);
    for (; j + 16 <= N; j += 16) {
        __m128i b = _mm_loadu_si128((const __m128i *)((const int8_t *)row + j));
        __m128i b1 = _mm_srli_si128(b, 4);
        __m128i b2 = _mm_srli_si128(b, 8);
        __m128i b3 = _mm_srli_si128(b, 12);
        __m128i x0 = b_u ? _mm_cvtepu8_epi32(b) : _mm_cvtepi8_epi32(b);
        __m128i x1 = b_u ? _mm_cvtepu8_epi32(b1) : _mm_cvtepi8_epi32(b1);
        __m128i x2 = b_u ? _mm_cvtepu8_epi32(b2) : _mm_cvtepi8_epi32(b2);
        __m128i x3 = b_u ? _mm_cvtepu8_epi32(b3) : _mm_cvtepi8_epi32(b3);
        for (int r = 0; r < ibv; r++) {
            __m128i *op = (__m128i *)(acc + (size_t)r * (size_t)stride + j);
            _mm_storeu_si128(op + 0, _mm_add_epi32(_mm_loadu_si128(op + 0), _mm_mullo_epi32(va[r], x0)));
            _mm_storeu_si128(op + 1, _mm_add_epi32(_mm_loadu_si128(op + 1), _mm_mullo_epi32(va[r], x1)));
            _mm_storeu_si128(op + 2, _mm_add_epi32(_mm_loadu_si128(op + 2), _mm_mullo_epi32(va[r], x2)));
            _mm_storeu_si128(op + 3, _mm_add_epi32(_mm_loadu_si128(op + 3), _mm_mullo_epi32(va[r], x3)));
        }
    }
#endif
    if (b_u) {
        const uint8_t *r = row;
        for (; j < N; j++)
            for (int q = 0; q < ib; q++) acc[(size_t)q * (size_t)stride + j] += av[q] * (int32_t)r[j];
    } else {
        const int8_t *r = row;
        for (; j < N; j++)
            for (int q = 0; q < ib; q++) acc[(size_t)q * (size_t)stride + j] += av[q] * (int32_t)r[j];
    }
}

int ox_exec_matmulinteger(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *azp = n->n_inputs > 2 && n->inputs[2][0] ? ox_map_find(x, n->inputs[2])->t : NULL;
    const OtTensor *bzp = n->n_inputs > 3 && n->inputs[3][0] ? ox_map_find(x, n->inputs[3])->t : NULL;
    if (a->ndim < 2 || b->ndim < 2) return ox_fail(err, cap, "MatMulInteger rank < 2");
    int64_t M = a->dim[a->ndim - 2], K = a->dim[a->ndim - 1];
    int64_t K2 = b->dim[b->ndim - 2], N = b->dim[b->ndim - 1];
    if (K != K2) return ox_fail(err, cap, "MatMulInteger K mismatch");
    int abd, bbd, bd;
    int64_t od[OX_MAX_DIM];
    if (bcast_batch_dims(a, b, &abd, &bbd, &bd, od, 4, err, cap, "MatMulInteger"))
        return -1;
    od[bd] = M;
    od[bd + 1] = N;
    OtTensor *o = ox_ot_new(ONNX_INT32, bd + 2, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t batches = 1;
    for (int i = 0; i < bd; i++) batches *= (size_t)od[i];

    if (getenv("OX_MI_DEBUG"))
        fprintf(stderr, "[mi] M=%lld K=%lld N=%lld a_u=%d b_u=%d per_col=%d per_row=%d\n",
                (long long)M, (long long)K, (long long)N,
                a->dtype == ONNX_UINT8, b->dtype == ONNX_UINT8,
                bzp && bzp->nelem > 1, azp && azp->nelem > 1);

    const uint8_t *Abase_u = (const uint8_t *)a->data;
    const int8_t  *Abase_s = (const int8_t *)a->data;
    const uint8_t *Bbase_u = (const uint8_t *)b->data;
    int a_u = a->dtype == ONNX_UINT8, b_u = b->dtype == ONNX_UINT8;

    int32_t bzero = 0, azero = 0;
    int per_col = bzp && bzp->nelem > 1;
    int per_row = azp && azp->nelem > 1;
    if (bzp && bzp->nelem) bzero = ox_zp_at(bzp, 0);
    if (azp && azp->nelem) azero = ox_zp_at(azp, 0);
    // Precompute the per-column zero point once; the old inner loop paid a
    // dtype switch per element. Rows are then processed in blocks of MI_IB and
    // columns in blocks of MI_JB, so each B slice is loaded once and reused by
    // MI_IB activation rows instead of being re-streamed per row. Integer dot
    // products are exact, so the blocked order is bit-identical.
    int64_t nblk = (M + MI_IB - 1) / MI_IB;
    int nthreads = par_threads();
    int32_t *acc = malloc((size_t)nthreads * MI_IB * MI_JB * sizeof(int32_t));
    int32_t *rs = malloc((size_t)nthreads * MI_IB * sizeof(int32_t));
    int32_t *bz = NULL;
    size_t *aoff = malloc(batches * sizeof(size_t));
    size_t *boff = malloc(batches * sizeof(size_t));
    if (per_col) {
        bz = malloc((size_t)N * sizeof(int32_t));
        if (bz) for (int64_t j = 0; j < N; j++) bz[j] = ox_zp_at(bzp, (size_t)j);
    }
    if (!acc || !rs || !aoff || !boff || (per_col && !bz)) {
        free(acc); free(rs); free(aoff); free(boff); free(bz); ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }

    for (size_t bt = 0; bt < batches; bt++)
        bcast_batch_offsets(bt, bd, od, a, abd, b, bbd, &aoff[bt], &boff[bt]);

    MiJob job = {
        .M = M, .K = K, .N = N,
        .Abase_u = Abase_u, .Abase_s = Abase_s, .Bbase_u = Bbase_u,
        .a_u = a_u, .b_u = b_u, .per_col = per_col, .per_row = per_row,
        .azp = azp, .azero = azero, .bzero = bzero, .bz = bz,
        .O = (int32_t *)o->data, .batches = batches, .nblk = nblk,
        .aoff = aoff, .boff = boff, .acc = acc, .rs = rs,
    };
    par_run((int)(batches * (size_t)nblk), mi_worker, &job);

    free(acc); free(rs); free(aoff); free(boff); free(bz);
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- dynamic quantize -----------------------------------------------------

int ox_exec_dynquant(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->dtype != ONNX_FLOAT) return ox_fail(err, cap, "DynamicQuantizeLinear expects f32");
    float mn = INFINITY, mx = -INFINITY;
    int nt = par_threads();
    int par = a->nelem >= 65536 && nt > 1 && nt <= 8;
    float pmn[8], pmx[8];
    if (par) {
        DqJob j = { .a = fp(a), .n = a->nelem, .mn = pmn, .mx = pmx };
        par_run(nt, dq_minmax_worker, &j);
        for (int t = 0; t < nt; t++) {
            if (pmn[t] < mn) mn = pmn[t];
            if (pmx[t] > mx) mx = pmx[t];
        }
    } else {
        for (size_t i = 0; i < a->nelem; i++) {
            float v = fp(a)[i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
    if (mn > 0) mn = 0;
    if (mx < 0) mx = 0;
    float scale = (mx - mn) / 255.0f;
    float zp = nearbyintf(-mn / scale);
    if (zp < 0) zp = 0;
    if (zp > 255) zp = 255;
    if (!(scale > 0)) scale = 1.0f;       // constant input

    OtTensor *oy = ox_ot_new(ONNX_UINT8, a->ndim, a->dim);
    int64_t one[1] = {1};
    OtTensor *os = ox_ot_new(ONNX_FLOAT, 1, one);
    OtTensor *oz = ox_ot_new(ONNX_UINT8, 1, one);
    if (!oy || !os || !oz) {
        ox_ot_release(oy); ox_ot_release(os); ox_ot_release(oz);
        return ox_fail(err, cap, "out of memory");
    }
    uint8_t *y = oy->data;
    if (par) {
        DqJob j = { .a = fp(a), .y = y, .n = a->nelem,
                    .scale = scale, .zp = zp };
        par_run(nt, dq_quant_worker, &j);
    } else {
        for (size_t i = 0; i < a->nelem; i++) {
            float q = nearbyintf(fp(a)[i] / scale) + zp;  // ties to even, like ORT
            y[i] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
        }
    }
    fw(os)[0] = scale;
    ((uint8_t *)oz->data)[0] = (uint8_t)zp;
    if (ox_map_put(x, n->outputs[0], oy) || ox_map_put(x, n->outputs[1], os) ||
        ox_map_put(x, n->outputs[2], oz)) {
        ox_ot_release(oy); ox_ot_release(os); ox_ot_release(oz);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- DynamicQuantizeLSTM --------------------------------------------------
//
// com.microsoft::DynamicQuantizeLSTM with forward direction. The weights are
// transposed relative to the standard LSTM: W is [1,input,4H], R is
// [1,hidden,4H], both quantized per output column (or per tensor), while the
// activations are dynamically quantized to uint8 per GEMM. Matching that
// arithmetic (including the global per-step hidden-state quantization) is what
// keeps the native decoder within rounding distance of onnxruntime.

typedef struct {
    const OtTensor *scale;
    const OtTensor *zp;
    int64_t ndir, ncol;
    int per_channel;
} DqlQParams;

static int dql_qparams(const OtTensor *scale, const OtTensor *zp,
                       int64_t ndir, int64_t ncol, const char *what,
                       DqlQParams *q, char *err, size_t cap) {
    if (!scale || scale->dtype != ONNX_FLOAT)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: %s scale must be float", what);
    if (!zp || (zp->dtype != ONNX_INT8 && zp->dtype != ONNX_UINT8))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: %s zero point must be int8/uint8", what);
    int per = 0;
    if (scale->ndim == 2) {
        if (scale->dim[0] != ndir || scale->dim[1] != ncol)
            return ox_fail(err, cap, "DynamicQuantizeLSTM: %s scale shape mismatch", what);
        per = 1;
    } else if (scale->ndim == 1) {
        if (scale->dim[0] != ndir)
            return ox_fail(err, cap, "DynamicQuantizeLSTM: %s scale shape mismatch", what);
    } else {
        return ox_fail(err, cap, "DynamicQuantizeLSTM: %s scale rank %d unsupported",
                       what, scale->ndim);
    }
    if (zp->ndim != scale->ndim)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: %s zero point shape mismatch", what);
    for (int i = 0; i < scale->ndim; i++)
        if (zp->dim[i] != scale->dim[i])
            return ox_fail(err, cap, "DynamicQuantizeLSTM: %s zero point shape mismatch", what);
    q->scale = scale;
    q->zp = zp;
    q->ndir = ndir;
    q->ncol = ncol;
    q->per_channel = per;
    return 0;
}

static void dql_params_row(const DqlQParams *q, int64_t dir,
                           float *scale, int32_t *zp, int64_t ncol) {
    const float *sc = q->scale->data;
    for (int64_t j = 0; j < ncol; j++) {
        size_t ix = q->per_channel ? (size_t)(dir * q->ncol + j) : (size_t)dir;
        scale[j] = sc[ix];
        zp[j] = ox_zp_at(q->zp, ix);
    }
}

// Dynamically quantize the activation block to uint8 the way ORT does for a
// quantized GEMM: min/max over the whole block, zero included, round-half-even
// zero point and per-element rounding.
static void dql_quant_u8(const float *a, size_t n, uint8_t *q,
                         float *scale_out, int *zp_out) {
    if (n == 0) { *scale_out = 1.0f; *zp_out = 0; return; }
    float mn = INFINITY, mx = -INFINITY;
    for (size_t i = 0; i < n; i++) {
        float v = a[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (mn > 0) mn = 0;
    if (mx < 0) mx = 0;
    float scale = mx == mn ? 1.0f : (mx - mn) / 255.0f;
    float zf = nearbyintf(-mn / scale);
    if (zf < 0) zf = 0;
    if (zf > 255) zf = 255;
    int zp = (int)zf;
    for (size_t i = 0; i < n; i++) {
        float v = nearbyintf(a[i] / scale) + (float)zp;
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        q[i] = (uint8_t)v;
    }
    *scale_out = scale;
    *zp_out = zp;
}

// out[j] (+)= (sum_k (qa[k]-azp)*(w[k,j]-wzp[j])) * ascale * wscale[j].
// The integer accumulation is exact, matching a quantized GEMM kernel.
static void dql_gemm_row(const uint8_t *qrow, int azp, float ascale,
                         const OtTensor *w, int64_t K, int64_t N,
                         const float *wscale, const int32_t *wzp,
                         int32_t *acc, float *out, int add) {
    memset(acc, 0, (size_t)N * sizeof *acc);
    if (w->dtype == ONNX_INT8) {
        const int8_t *wd = w->data;
        for (int64_t k = 0; k < K; k++) {
            int a = (int)qrow[k] - azp;
            if (!a) continue;
            const int8_t *wr = wd + (size_t)k * (size_t)N;
            for (int64_t j = 0; j < N; j++)
                acc[j] += a * ((int32_t)wr[j] - wzp[j]);
        }
    } else {
        const uint8_t *wd = w->data;
        for (int64_t k = 0; k < K; k++) {
            int a = (int)qrow[k] - azp;
            if (!a) continue;
            const uint8_t *wr = wd + (size_t)k * (size_t)N;
            for (int64_t j = 0; j < N; j++)
                acc[j] += a * ((int32_t)wr[j] - wzp[j]);
        }
    }
    for (int64_t j = 0; j < N; j++) {
        float v = (float)acc[j] * (ascale * wscale[j]);
        out[j] = add ? out[j] + v : v;
    }
}

static const OtTensor *dql_input(OnnxExec *x, const OnnxNode *n, int idx) {
    if (idx < 0 || idx >= n->n_inputs || !n->inputs[idx] || !n->inputs[idx][0])
        return NULL;
    Entry *e = ox_map_find(x, n->inputs[idx]);
    return e ? e->t : NULL;
}

static void dql_emit(OnnxExec *x, const OnnxNode *n, int idx, OtTensor **t,
                     int *failed) {
    const char *name = idx < n->n_outputs ? n->outputs[idx] : NULL;
    if (!name || !*name) { ox_ot_release(*t); *t = NULL; return; }
    if (ox_map_put(x, name, *t)) { ox_ot_release(*t); *t = NULL; *failed = 1; return; }
    *t = NULL;
}

int ox_exec_dynamic_quantize_lstm(OnnxExec *x, const OnnxNode *n,
                                  char *err, size_t cap) {
    const OtTensor *X = dql_input(x, n, 0);
    const OtTensor *W = dql_input(x, n, 1);
    const OtTensor *R = dql_input(x, n, 2);
    const OtTensor *B = dql_input(x, n, 3);
    const OtTensor *lens_t = dql_input(x, n, 4);
    const OtTensor *ih_t = dql_input(x, n, 5);
    const OtTensor *ic_t = dql_input(x, n, 6);
    const OtTensor *P = dql_input(x, n, 7);
    const OtTensor *ws_t = dql_input(x, n, 8);
    const OtTensor *wz_t = dql_input(x, n, 9);
    const OtTensor *rs_t = dql_input(x, n, 10);
    const OtTensor *rz_t = dql_input(x, n, 11);

    if (!X || !W || !R || !ws_t || !wz_t || !rs_t || !rz_t)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: missing required input");
    if (X->dtype != ONNX_FLOAT || X->ndim != 3)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: X must be float32 rank 3");
    if (W->ndim != 3 || R->ndim != 3 ||
        (W->dtype != ONNX_INT8 && W->dtype != ONNX_UINT8) ||
        (R->dtype != ONNX_INT8 && R->dtype != ONNX_UINT8))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: W/R must be quantized rank 3");
    const OnnxAttr *dir = onnx_attr(n, "direction");
    if (dir && dir->s && *dir->s && strcmp(dir->s, "forward"))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: direction '%s' unsupported",
                       dir->s);
    int64_t layout = 0;
    ox_attr_i(n, "layout", &layout);
    if (layout != 0)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: layout %lld unsupported",
                       (long long)layout);
    if (P)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: peephole P unsupported");

    int64_t hidden = 0;
    if (!ox_attr_i(n, "hidden_size", &hidden) || hidden <= 0)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: hidden_size missing");
    int64_t input_forget = 0, clip = 0;
    ox_attr_i(n, "input_forget", &input_forget);
    ox_attr_i(n, "clip", &clip);

    int64_t ndir = W->dim[0];
    int64_t N = 4 * hidden;
    if (ndir != 1 || R->dim[0] != 1)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: only forward single-direction is implemented");
    int64_t seq = X->dim[0], batch = X->dim[1], input = X->dim[2];
    if (W->dim[1] != input || W->dim[2] != N ||
        R->dim[1] != hidden || R->dim[2] != N)
        return ox_fail(err, cap, "DynamicQuantizeLSTM: W/R shape does not match X/hidden_size");
    if (B && (B->dtype != ONNX_FLOAT || B->ndim != 2 ||
              B->dim[0] != ndir || B->dim[1] != 2 * N))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: B must be float32 [1,8H]");
    if (ih_t && (ih_t->dtype != ONNX_FLOAT || ih_t->ndim != 3 ||
                 ih_t->dim[0] != ndir || ih_t->dim[1] != batch ||
                 ih_t->dim[2] != hidden))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: initial_h shape mismatch");
    if (ic_t && (ic_t->dtype != ONNX_FLOAT || ic_t->ndim != 3 ||
                 ic_t->dim[0] != ndir || ic_t->dim[1] != batch ||
                 ic_t->dim[2] != hidden))
        return ox_fail(err, cap, "DynamicQuantizeLSTM: initial_c shape mismatch");

    DqlQParams wp, rp;
    if (dql_qparams(ws_t, wz_t, ndir, N, "W", &wp, err, cap) ||
        dql_qparams(rs_t, rz_t, ndir, N, "R", &rp, err, cap))
        return -1;

    int64_t y4[4] = { seq, 1, batch, hidden };
    int64_t y3[3] = { 1, batch, hidden };
    OtTensor *oy = ox_ot_new(ONNX_FLOAT, 4, y4);
    OtTensor *oh = ox_ot_new(ONNX_FLOAT, 3, y3);
    OtTensor *oc = ox_ot_new(ONNX_FLOAT, 3, y3);
    if (!oy || !oh || !oc) {
        ox_ot_release(oy); ox_ot_release(oh); ox_ot_release(oc);
        return ox_fail(err, cap, "out of memory");
    }

    int *lens = NULL, *maxseq = NULL;
    float *h = NULL, *c = NULL, *fh = NULL, *fc = NULL;
    float *bias = NULL, *wscale = NULL, *rscale = NULL, *pre = NULL;
    int32_t *wzp = NULL, *rzp = NULL, *acc = NULL;
    uint8_t *qa = NULL, *qh = NULL;
    int rc = -1;
    int failed_emit = 0;

    if (batch > 0) {
        lens = malloc((size_t)batch * sizeof *lens);
        h = calloc((size_t)batch * (size_t)hidden, sizeof *h);
        c = calloc((size_t)batch * (size_t)hidden, sizeof *c);
        fh = calloc((size_t)batch * (size_t)hidden, sizeof *fh);
        fc = calloc((size_t)batch * (size_t)hidden, sizeof *fc);
        qh = malloc((size_t)batch * (size_t)hidden);
        if (!lens || !h || !c || !fh || !fc || !qh) goto oom;
        if (ih_t) memcpy(h, ih_t->data, (size_t)batch * (size_t)hidden * sizeof(float));
        if (ic_t) memcpy(c, ic_t->data, (size_t)batch * (size_t)hidden * sizeof(float));
        int64_t max_len = 0;
        for (int64_t b = 0; b < batch; b++) {
            int64_t l = seq;
            if (lens_t) {
                if ((lens_t->dtype != ONNX_INT32 && lens_t->dtype != ONNX_INT64) ||
                    lens_t->ndim != 1 || lens_t->dim[0] != batch) {
                    ox_fail(err, cap, "DynamicQuantizeLSTM: sequence_lens shape mismatch");
                    goto done;
                }
                l = ox_i64_at(lens_t, (size_t)b);
            }
            if (l < 0 || l > seq) {
                ox_fail(err, cap, "DynamicQuantizeLSTM: sequence_lens out of range");
                goto done;
            }
            lens[b] = (int)l;
            if (l > max_len) max_len = l;
        }
        if (max_len == 0) { rc = 0; goto done; }
        maxseq = malloc(sizeof *maxseq);
        if (!maxseq) goto oom;
        *maxseq = (int)max_len;

        bias = calloc((size_t)N, sizeof *bias);
        wscale = malloc((size_t)N * sizeof *wscale);
        rscale = malloc((size_t)N * sizeof *rscale);
        wzp = malloc((size_t)N * sizeof *wzp);
        rzp = malloc((size_t)N * sizeof *rzp);
        pre = malloc((size_t)N * sizeof *pre);
        acc = malloc((size_t)N * sizeof *acc);
        size_t total_rows = (size_t)max_len * (size_t)batch;
        qa = malloc(total_rows * (size_t)input);
        if (!bias || !wscale || !rscale || !wzp || !rzp || !pre || !acc || !qa)
            goto oom;
        if (B) {
            const float *bd = B->data;
            for (int64_t j = 0; j < N; j++) bias[j] = bd[j] + bd[N + j];
        }
        dql_params_row(&wp, 0, wscale, wzp, N);
        dql_params_row(&rp, 0, rscale, rzp, N);

        float xscale;
        int xzp;
        dql_quant_u8(X->data, total_rows * (size_t)input, qa, &xscale, &xzp);

        for (int64_t step = 0; step < max_len; step++) {
            float hscale;
            int hzp;
            dql_quant_u8(h, (size_t)batch * (size_t)hidden, qh, &hscale, &hzp);
            for (int64_t b = 0; b < batch; b++) {
                if (step >= lens[b]) {
                    memset(h + (size_t)b * (size_t)hidden, 0,
                           (size_t)hidden * sizeof(float));
                    continue;
                }
                const uint8_t *qxr = qa + ((size_t)step * (size_t)batch + (size_t)b) *
                                          (size_t)input;
                dql_gemm_row(qxr, xzp, xscale, W, input, N, wscale, wzp,
                             acc, pre, 0);
                dql_gemm_row(qh + (size_t)b * (size_t)hidden, hzp, hscale,
                             R, hidden, N, rscale, rzp, acc, pre, 1);
                for (int64_t j = 0; j < N; j++) pre[j] += bias[j];

                float *cprev = c + (size_t)b * (size_t)hidden;
                float *hrow = h + (size_t)b * (size_t)hidden;
                for (int64_t i = 0; i < hidden; i++) {
                    float pi = pre[i], po = pre[hidden + i];
                    float pf = pre[2 * hidden + i], pc = pre[3 * hidden + i];
                    if (clip > 0) {
                        float cl = (float)clip;
                        if (pi < -cl) pi = -cl; else if (pi > cl) pi = cl;
                        if (po < -cl) po = -cl; else if (po > cl) po = cl;
                        if (pf < -cl) pf = -cl; else if (pf > cl) pf = cl;
                        if (pc < -cl) pc = -cl; else if (pc > cl) pc = cl;
                    }
                    float gi = 1.0f / (1.0f + expf(-pi));
                    float go = 1.0f / (1.0f + expf(-po));
                    float gf = input_forget ? (1.0f - gi)
                                            : 1.0f / (1.0f + expf(-pf));
                    float gg = tanhf(pc);
                    float cv = gf * cprev[i] + gi * gg;
                    float hv = go * tanhf(cv);
                    cprev[i] = cv;
                    hrow[i] = hv;
                }
                float *yrow = (float *)oy->data +
                    (((size_t)step * (size_t)batch + (size_t)b) * (size_t)hidden);
                memcpy(yrow, hrow, (size_t)hidden * sizeof(float));
                if (step + 1 == lens[b]) {
                    memcpy(fh + (size_t)b * (size_t)hidden, hrow,
                           (size_t)hidden * sizeof(float));
                    memcpy(fc + (size_t)b * (size_t)hidden, cprev,
                           (size_t)hidden * sizeof(float));
                }
            }
        }
        memcpy(oh->data, fh, (size_t)batch * (size_t)hidden * sizeof(float));
        memcpy(oc->data, fc, (size_t)batch * (size_t)hidden * sizeof(float));
    }
    rc = 0;

done:
    free(lens); free(maxseq); free(h); free(c); free(fh); free(fc);
    free(bias); free(wscale); free(rscale); free(pre);
    free(wzp); free(rzp); free(acc); free(qa); free(qh);
    if (rc != 0) {
        ox_ot_release(oy); ox_ot_release(oh); ox_ot_release(oc);
        return -1;
    }
    dql_emit(x, n, 0, &oy, &failed_emit);
    dql_emit(x, n, 1, &oh, &failed_emit);
    dql_emit(x, n, 2, &oc, &failed_emit);
    if (failed_emit) return ox_fail(err, cap, "out of memory");
    return 0;
oom:
    ox_fail(err, cap, "out of memory");
    goto done;
}

// ---- LSTM (standard ONNX) -------------------------------------------------
//
// Forward, single-direction, layout 0. The streaming GigaAM decoder uses it
// with one input step and explicit initial h/c carried between calls.
int ox_exec_lstm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *X = dql_input(x, n, 0);
    const OtTensor *W = dql_input(x, n, 1);
    const OtTensor *R = dql_input(x, n, 2);
    const OtTensor *B = dql_input(x, n, 3);
    const OtTensor *lens_t = dql_input(x, n, 4);
    const OtTensor *ih_t = dql_input(x, n, 5);
    const OtTensor *ic_t = dql_input(x, n, 6);
    const OtTensor *P = dql_input(x, n, 7);

    if (!X || !W || !R)
        return ox_fail(err, cap, "LSTM: missing required input");
    if (X->dtype != ONNX_FLOAT || X->ndim != 3)
        return ox_fail(err, cap, "LSTM: X must be float32 rank 3");
    if (W->dtype != ONNX_FLOAT || R->dtype != ONNX_FLOAT ||
        W->ndim != 3 || R->ndim != 3)
        return ox_fail(err, cap, "LSTM: W/R must be float32 rank 3");
    const OnnxAttr *dir = onnx_attr(n, "direction");
    if (dir && dir->s && *dir->s && strcmp(dir->s, "forward"))
        return ox_fail(err, cap, "LSTM: direction '%s' unsupported", dir->s);
    if (onnx_attr(n, "activations"))
        return ox_fail(err, cap, "LSTM: custom activations unsupported");
    int64_t layout = 0;
    ox_attr_i(n, "layout", &layout);
    if (layout != 0)
        return ox_fail(err, cap, "LSTM: layout %lld unsupported", (long long)layout);
    if (P)
        return ox_fail(err, cap, "LSTM: peephole P unsupported");
    int64_t hidden = 0;
    if (!ox_attr_i(n, "hidden_size", &hidden) || hidden <= 0)
        return ox_fail(err, cap, "LSTM: hidden_size missing");
    int64_t clip = 0;
    ox_attr_i(n, "clip", &clip);

    int64_t ndir = W->dim[0];
    int64_t N = 4 * hidden;
    if (ndir != 1 || R->dim[0] != 1)
        return ox_fail(err, cap, "LSTM: only forward single-direction is implemented");
    int64_t seq = X->dim[0], batch = X->dim[1], input = X->dim[2];
    if (seq < 0 || batch < 0 || input < 0)
        return ox_fail(err, cap, "LSTM: negative X dimension");
    if (W->dim[1] != N || W->dim[2] != input ||
        R->dim[1] != N || R->dim[2] != hidden)
        return ox_fail(err, cap, "LSTM: W/R shape does not match X/hidden_size");
    if (B && (B->dtype != ONNX_FLOAT || B->ndim != 2 ||
              B->dim[0] != ndir || B->dim[1] != 2 * N))
        return ox_fail(err, cap, "LSTM: B must be float32 [1,8H]");
    if (lens_t && ((lens_t->dtype != ONNX_INT32 && lens_t->dtype != ONNX_INT64) ||
                   lens_t->ndim != 1 || lens_t->dim[0] != batch))
        return ox_fail(err, cap, "LSTM: sequence_lens shape mismatch");
    if (ih_t && (ih_t->dtype != ONNX_FLOAT || ih_t->ndim != 3 ||
                 ih_t->dim[0] != ndir || ih_t->dim[1] != batch ||
                 ih_t->dim[2] != hidden))
        return ox_fail(err, cap, "LSTM: initial_h shape mismatch");
    if (ic_t && (ic_t->dtype != ONNX_FLOAT || ic_t->ndim != 3 ||
                 ic_t->dim[0] != ndir || ic_t->dim[1] != batch ||
                 ic_t->dim[2] != hidden))
        return ox_fail(err, cap, "LSTM: initial_c shape mismatch");

    int64_t yd[4] = { seq, 1, batch, hidden };
    int64_t hd[3] = { 1, batch, hidden };
    OtTensor *oy = ox_ot_new(ONNX_FLOAT, 4, yd);
    OtTensor *oh = ox_ot_new(ONNX_FLOAT, 3, hd);
    OtTensor *oc = ox_ot_new(ONNX_FLOAT, 3, hd);
    if (!oy || !oh || !oc) {
        ox_ot_release(oy); ox_ot_release(oh); ox_ot_release(oc);
        return ox_fail(err, cap, "out of memory");
    }

    float *h = NULL, *c = NULL;
    const float *wd = W->data, *rd = R->data;
    const float *bd = B ? B->data : NULL;
    int rc = -1, failed_emit = 0;
    if (batch > 0 && hidden > 0) {
        h = calloc((size_t)batch * (size_t)hidden, sizeof *h);
        c = calloc((size_t)batch * (size_t)hidden, sizeof *c);
        float *pre = malloc((size_t)N * sizeof *pre);
        if (!h || !c || !pre) { free(pre); ox_fail(err, cap, "out of memory"); goto done; }
        if (ih_t) memcpy(h, ih_t->data, (size_t)batch * (size_t)hidden * sizeof(float));
        if (ic_t) memcpy(c, ic_t->data, (size_t)batch * (size_t)hidden * sizeof(float));
        for (int64_t step = 0; step < seq; step++) {
            for (int64_t b = 0; b < batch; b++) {
                if (lens_t && (int64_t)ox_i64_at(lens_t, (size_t)b) <= step) {
                    memset(h + (size_t)b * (size_t)hidden, 0,
                           (size_t)hidden * sizeof(float));
                    memset(c + (size_t)b * (size_t)hidden, 0,
                           (size_t)hidden * sizeof(float));
                    continue;
                }
                const float *xr = (const float *)X->data +
                    (((size_t)step * (size_t)batch + (size_t)b) * (size_t)input);
                float *hrow = h + (size_t)b * (size_t)hidden;
                float *crow = c + (size_t)b * (size_t)hidden;
                for (int64_t j = 0; j < N; j++) {
                    float acc = bd ? bd[j] + bd[N + j] : 0.0f;
                    const float *wj = wd + (size_t)j * (size_t)input;
                    for (int64_t k = 0; k < input; k++) acc += xr[k] * wj[k];
                    const float *rj = rd + (size_t)j * (size_t)hidden;
                    for (int64_t k = 0; k < hidden; k++) acc += hrow[k] * rj[k];
                    pre[j] = acc;
                }
                for (int64_t i = 0; i < hidden; i++) {
                    float pi = pre[i], po = pre[hidden + i];
                    float pf = pre[2 * hidden + i], pc = pre[3 * hidden + i];
                    if (clip > 0) {
                        float cl = (float)clip;
                        if (pi < -cl) pi = -cl; else if (pi > cl) pi = cl;
                        if (po < -cl) po = -cl; else if (po > cl) po = cl;
                        if (pf < -cl) pf = -cl; else if (pf > cl) pf = cl;
                        if (pc < -cl) pc = -cl; else if (pc > cl) pc = cl;
                    }
                    float gi = 1.0f / (1.0f + expf(-pi));
                    float go = 1.0f / (1.0f + expf(-po));
                    float gf = 1.0f / (1.0f + expf(-pf));
                    float gg = tanhf(pc);
                    float cv = gf * crow[i] + gi * gg;
                    float hv = go * tanhf(cv);
                    crow[i] = cv;
                    hrow[i] = hv;
                }
                float *yrow = (float *)oy->data +
                    (((size_t)step * (size_t)batch + (size_t)b) * (size_t)hidden);
                memcpy(yrow, hrow, (size_t)hidden * sizeof(float));
            }
        }
        memcpy(oh->data, h, (size_t)batch * (size_t)hidden * sizeof(float));
        memcpy(oc->data, c, (size_t)batch * (size_t)hidden * sizeof(float));
        free(pre);
    }
    rc = 0;

done:
    free(h); free(c);
    if (rc != 0) {
        ox_ot_release(oy); ox_ot_release(oh); ox_ot_release(oc);
        return -1;
    }
    dql_emit(x, n, 0, &oy, &failed_emit);
    dql_emit(x, n, 1, &oh, &failed_emit);
    dql_emit(x, n, 2, &oc, &failed_emit);
    if (failed_emit) return ox_fail(err, cap, "out of memory");
    return 0;
}

// ---- conv -----------------------------------------------------------------

// Shared Conv/ConvTranspose 1-D attributes with their ONNX defaults.
void ox_conv_attrs(const OnnxNode *n, int64_t *group, int64_t *stride,
                       int64_t *dil, int64_t *p0, int64_t *p1) {
    *group = 1; *stride = 1; *dil = 1; *p0 = 0; *p1 = 0;
    ox_attr_i(n, "group", group);
    const OnnxAttr *st = onnx_attr(n, "strides");
    if (st && st->n_ints) *stride = st->ints[0];
    const OnnxAttr *dl = onnx_attr(n, "dilations");
    if (dl && dl->n_ints) *dil = dl->ints[0];
    const OnnxAttr *pd = onnx_attr(n, "pads");
    if (pd && pd->n_ints) {
        *p0 = pd->ints[0];
        *p1 = pd->n_ints > 1 ? pd->ints[1] : *p0;
    }
}

int ox_exec_conv(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *w = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *bias = n->n_inputs > 2 && n->inputs[2][0]
                           ? ox_map_find(x, n->inputs[2])->t : NULL;
    if (a->ndim != 3) return ox_fail(err, cap, "conv: only Conv1d (rank 3) is implemented");
    int64_t N = a->dim[0], C = a->dim[1], L = a->dim[2];
    int64_t M = w->dim[0], Cg = w->dim[1], K = w->dim[2];
    int64_t group, stride, dil, p0, p1;
    ox_conv_attrs(n, &group, &stride, &dil, &p0, &p1);
    if (C != Cg * group) return ox_fail(err, cap, "conv: C=%lld != %lld*%lld",
                                     (long long)C, (long long)Cg, (long long)group);
    int64_t Lout = (L + p0 + p1 - dil * (K - 1) - 1) / stride + 1;
    if (Lout <= 0) return ox_fail(err, cap, "conv: empty output");
    int64_t od[3] = { N, M, Lout };
    OtTensor *o = ox_ot_new(ONNX_FLOAT, 3, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    float *O = o->data;
    const float *A = a->data, *W = w->data;
    int64_t mg = M / group;
    for (int64_t nn = 0; nn < N; nn++)
        for (int64_t m = 0; m < M; m++) {
            int64_t g = m / mg;
            const float *Wm = W + (size_t)m * (size_t)Cg * (size_t)K;
            for (int64_t l = 0; l < Lout; l++) {
                float acc = bias ? fp(bias)[m] : 0.0f;
                for (int64_t c = 0; c < Cg; c++) {
                    const float *Ac = A + ((size_t)nn * (size_t)C +
                                           (size_t)(g * Cg + c)) * (size_t)L;
                    const float *Wc = Wm + (size_t)c * (size_t)K;
                    for (int64_t k = 0; k < K; k++) {
                        int64_t pos = l * stride - p0 + k * dil;
                        if (pos >= 0 && pos < L) acc += Ac[pos] * Wc[k];
                    }
                }
                O[((size_t)nn * (size_t)M + (size_t)m) * (size_t)Lout + (size_t)l] = acc;
            }
        }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- convtranspose -------------------------------------------------------

int ox_exec_convt(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *w = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *bias = n->n_inputs > 2 && n->inputs[2][0]
                           ? ox_map_find(x, n->inputs[2])->t : NULL;
    if (a->ndim != 3 || w->ndim != 3)
        return ox_fail(err, cap, "ConvTranspose: only ConvTranspose1d is implemented");
    int64_t N = a->dim[0], Cin = a->dim[1], L = a->dim[2];
    int64_t Cg = w->dim[0], mg = w->dim[1], K = w->dim[2];
    int64_t group, stride, dil, p0, p1, opad = 0;
    ox_conv_attrs(n, &group, &stride, &dil, &p0, &p1);
    const OnnxAttr *op = onnx_attr(n, "output_padding");
    if (op && op->n_ints) opad = op->ints[0];
    if (Cin != Cg * group) return ox_fail(err, cap, "ConvTranspose: C mismatch");
    int64_t M = mg * group;
    int64_t Lout = (L - 1) * stride - p0 - p1 + dil * (K - 1) + opad + 1;
    if (Lout <= 0) return ox_fail(err, cap, "ConvTranspose: empty output");
    int64_t od[3] = { N, M, Lout };
    OtTensor *o = ox_ot_new(ONNX_FLOAT, 3, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    float *O = o->data;
    const float *A = a->data, *W = w->data;
    for (int64_t nn = 0; nn < N; nn++)
        for (int64_t m = 0; m < M; m++)
            for (int64_t l = 0; l < Lout; l++)
                O[((size_t)nn * (size_t)M + (size_t)m) * (size_t)Lout + (size_t)l] =
                    bias ? fp(bias)[m] : 0.0f;
    for (int64_t nn = 0; nn < N; nn++)
        for (int64_t ci = 0; ci < Cin; ci++) {
            int64_t g = ci / Cg;
            const float *Ac = A + ((size_t)nn * (size_t)Cin + (size_t)ci) * (size_t)L;
            for (int64_t l = 0; l < L; l++) {
                float av = Ac[l];
                if (!av) continue;
                for (int64_t co = 0; co < mg; co++) {
                    const float *Wc = W + (((size_t)ci * (size_t)mg + (size_t)co) *
                                           (size_t)K);
                    float *Oc = O + ((size_t)nn * (size_t)M +
                                     (size_t)(g * mg + co)) * (size_t)Lout;
                    for (int64_t k = 0; k < K; k++) {
                        int64_t pos = l * stride - p0 + k * dil;
                        if (pos >= 0 && pos < Lout) Oc[pos] += av * Wc[k];
                    }
                }
            }
        }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- layernorm / random --------------------------------------------------

int ox_exec_layer_norm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *g = n->n_inputs > 1 && n->inputs[1][0]
                        ? ox_map_find(x, n->inputs[1])->t : NULL;
    const OtTensor *b = n->n_inputs > 2 && n->inputs[2][0]
                        ? ox_map_find(x, n->inputs[2])->t : NULL;
    int64_t axis = -1;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return ox_fail(err, cap, "LayerNormalization: bad axis");
    double eps = 1e-5;
    const OnnxAttr *ea = onnx_attr(n, "epsilon");
    if (ea) eps = ea->f;
    size_t outer = 1, D = 1;
    for (int i = 0; i < (int)axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis; i < a->ndim; i++) D *= (size_t)a->dim[i];
    OtTensor *o = ox_ot_new(ONNX_FLOAT, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    const BackendOps *bo = backend_ops_find("cpu");
    if (!bo) {
        ox_ot_release(o);
        return ox_fail(err, cap, "backend ops 'cpu' unavailable");
    }
    if (outer > 0x7fffffff || D > 0x7fffffff ||
        bo->layernorm_f64(fw(o), fp(a), g ? fp(g) : NULL, b ? fp(b) : NULL,
                          (int)outer, (int)D, eps,
                          g ? g->nelem : 0, b ? b->nelem : 0) != 0) {
        ox_ot_release(o);
        return ox_fail(err, cap, "layernorm: invalid shape or out of memory");
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// VITS-style sampling. The graph has no seed attribute, so use a fixed local
// stream: the same text produces the same waveform, which is what a dictation
// voice should do anyway. Box-Muller over a xorshift stream.
int ox_exec_random_normal_like(OnnxExec *x, const OnnxNode *n,
                                   char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->ndim > OX_MAX_DIM) return ox_fail(err, cap, "RandomNormalLike: rank too high");
    OtTensor *o = ox_ot_new(ONNX_FLOAT, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    double mean = 0, scale = 1;
    const OnnxAttr *ma = onnx_attr(n, "mean");
    if (ma) mean = ma->f;
    const OnnxAttr *sa = onnx_attr(n, "scale");
    if (sa) scale = sa->f;
    uint64_t st = 0x9E3779B97F4A7C15ull;
    for (const char *p = n->name ? n->name : ""; *p; p++)
        st = st * 1099511628211ull ^ (unsigned char)*p;
    for (size_t i = 0; i < o->nelem; i += 2) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        double u1 = ((st >> 11) + 1) / 9007199254740992.0;
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        double u2 = ((st >> 11) + 1) / 9007199254740992.0;
        double r = sqrt(-2.0 * log(u1));
        fw(o)[i] = (float)(mean + scale * r * cos(2.0 * M_PI * u2));
        if (i + 1 < o->nelem)
            fw(o)[i + 1] = (float)(mean + scale * r * sin(2.0 * M_PI * u2));
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- logical (CPU) --------------------------------------------------------

int ox_exec_logical(OnnxExec *x, const OnnxNode *n, int is_and,
                        char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    int64_t od[OX_MAX_DIM];
    int nd;
    if (ox_bcast_dims(a, b, od, &nd)) return ox_fail(err, cap, "shape mismatch");
    OtTensor *o = ox_ot_new(ONNX_BOOL, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM];
    ox_bcast_strides(a, od, nd, sa);
    ox_bcast_strides(b, od, nd, sb);
    size_t total = 1;
    for (int i = 0; i < nd; i++) total *= (size_t)od[i];
    size_t ia = 0, ib = 0;
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < total; k++) {
        int av = ((const uint8_t *)a->data)[ia] != 0;
        int bv = ((const uint8_t *)b->data)[ib] != 0;
        ((uint8_t *)o->data)[k] = is_and ? (av && bv) : (av || bv);
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < od[d]) { ia += sa[d]; ib += sb[d]; break; }
            idx[d] = 0;
            ia -= sa[d] * (od[d] - 1);
            ib -= sb[d] * (od[d] - 1);
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "out of memory");
    }
    return 0;
}

