// onnx_exec.c — ONNX-subset executor on plain C buffers (T7.1/T7.3).
//
// Weights are borrowed from the model blob; activations are ours. Every op is
// implemented directly; an unsupported op fails loudly with node name and type
// instead of silently producing wrong numbers. The set is exactly what the
// GigaAM/T-one/Whisper-family audio graphs use, and it grows with tests that
// compare each tensor against onnxruntime (tools/onnx_run).
#include "onnx_exec.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OX_MAX_DIM 8

typedef struct Entry {
    char *name;
    OtTensor *t;
    struct Entry *next;
} Entry;

struct OnnxExec {
    const OnnxModel *m;
    Entry **buckets;
    size_t nbuckets;
    size_t count;
    int last_node;
    char *last_op;
};

// ---- errors ---------------------------------------------------------------

static int fail(char *err, size_t cap, const char *fmt, ...) {
    if (err && cap) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, cap, fmt, ap);
        va_end(ap);
    }
    return -1;
}

// ---- tensor basics --------------------------------------------------------

static size_t dtype_size(int dtype) { return onnx_dtype_size(dtype); }

static OtTensor *ot_new(int dtype, int ndim, const int64_t *dims) {
    if (ndim < 0 || ndim > OX_MAX_DIM) return NULL;
    size_t n = 1;
    for (int i = 0; i < ndim; i++) {
        if (dims[i] < 0) return NULL;
        if ((uint64_t)n > (uint64_t)-1 / (uint64_t)(dims[i] ? dims[i] : 1))
            return NULL;
        n *= (size_t)(dims[i] ? dims[i] : 1);
    }
    size_t es = dtype_size(dtype);
    if (!es) return NULL;
    OtTensor *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->dtype = dtype;
    t->ndim = ndim;
    t->nelem = n;
    for (int i = 0; i < ndim; i++) t->dim[i] = dims[i];
    t->data = calloc(n ? n : 1, es);
    if (!t->data) { free(t); return NULL; }
    t->own = 1;
    return t;
}

static void ot_release(OtTensor *t) {
    if (!t) return;
    if (t->own) free(t->data);
    free(t);
}

static size_t ot_count(const OnnxTensor *t) {
    size_t n = 1;
    for (int i = 0; i < t->n_dims; i++)
        n *= (size_t)(t->dims[i] > 0 ? t->dims[i] : 1);
    return n;
}

// Wrap an initializer without copying. Typed payloads are converted only when
// raw_data is absent; those tiny tensors live in the model blob, so the
// executor copies them into its own buffer.
static OtTensor *ot_from_onnx(const OnnxTensor *t) {
    if (!t) return NULL;
    size_t n = ot_count(t);
    int ndim = t->n_dims;
    int64_t dims[OX_MAX_DIM];
    if (ndim > OX_MAX_DIM) return NULL;
    for (int i = 0; i < ndim; i++) dims[i] = t->dims[i];

    if (t->raw) {
        OtTensor *o = calloc(1, sizeof *o);
        if (!o) return NULL;
        o->dtype = t->dtype;
        o->ndim = ndim;
        o->nelem = n;
        for (int i = 0; i < ndim; i++) o->dim[i] = t->dims[i];
        o->data = (void *)t->raw;         // borrowed from the blob
        o->own = 0;
        return o;
    }
    OtTensor *o = ot_new(t->dtype, ndim, dims);
    if (!o) return NULL;
    if (t->dtype == ONNX_FLOAT && t->f32) {
        size_t k = t->n_f32 < n ? t->n_f32 : n;
        memcpy(o->data, t->f32, k * sizeof(float));
    } else if (t->dtype == ONNX_INT32 && t->i32) {
        size_t k = t->n_i32 < n ? t->n_i32 : n;
        memcpy(o->data, t->i32, k * sizeof(int32_t));
    } else if (t->dtype == ONNX_INT64 && t->i64) {
        size_t k = t->n_i64 < n ? t->n_i64 : n;
        memcpy(o->data, t->i64, k * sizeof(int64_t));
    } else if ((t->dtype == ONNX_UINT8 || t->dtype == ONNX_INT8) && t->i32) {
        size_t k = t->n_i32 < n ? t->n_i32 : n;
        for (size_t i = 0; i < k; i++) {
            if (t->dtype == ONNX_UINT8) ((uint8_t *)o->data)[i] = (uint8_t)t->i32[i];
            else ((int8_t *)o->data)[i] = (int8_t)t->i32[i];
        }
    } else if (t->dtype == ONNX_BOOL && t->i32) {
        size_t k = t->n_i32 < n ? t->n_i32 : n;
        for (size_t i = 0; i < k; i++) ((uint8_t *)o->data)[i] = t->i32[i] != 0;
    } else {
        ot_release(o);
        return NULL;
    }
    return o;
}

// ---- name map -------------------------------------------------------------

static size_t hash_str(const char *s) {
    size_t h = 1469598103934665603ull;
    for (; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ull; }
    return h;
}

static Entry *map_find(const OnnxExec *x, const char *name) {
    if (!x->nbuckets) return NULL;
    size_t b = hash_str(name) % x->nbuckets;
    for (Entry *e = x->buckets[b]; e; e = e->next)
        if (!strcmp(e->name, name)) return e;
    return NULL;
}

static int map_put(OnnxExec *x, const char *name, OtTensor *t) {
    size_t b = hash_str(name) % x->nbuckets;
    Entry *e = calloc(1, sizeof *e);
    if (!e) return -1;
    e->name = strdup(name);
    if (!e->name) { free(e); return -1; }
    e->t = t;
    e->next = x->buckets[b];
    x->buckets[b] = e;
    x->count++;
    return 0;
}

static int map_remove(OnnxExec *x, const char *name) {
    size_t b = hash_str(name) % x->nbuckets;
    Entry **pp = &x->buckets[b];
    for (; *pp; pp = &(*pp)->next) {
        if (!strcmp((*pp)->name, name)) {
            Entry *e = *pp;
            *pp = e->next;
            free(e->name);
            free(e);
            x->count--;
            return 0;
        }
    }
    return -1;
}

// ---- creation / teardown --------------------------------------------------

OnnxExec *ox_create(const OnnxModel *m, char *err, size_t errcap) {
    if (!m) { fail(err, errcap, "no model"); return NULL; }
    OnnxExec *x = calloc(1, sizeof *x);
    if (!x) { fail(err, errcap, "out of memory"); return NULL; }
    x->m = m;
    x->nbuckets = 4096;
    x->buckets = calloc(x->nbuckets, sizeof *x->buckets);
    if (!x->buckets) { free(x); fail(err, errcap, "out of memory"); return NULL; }

    for (int i = 0; i < m->n_initializers; i++) {
        const OnnxTensor *t = &m->initializers[i];
        if (!t->name) continue;
        OtTensor *o = ot_from_onnx(t);
        if (!o) {
            fail(err, errcap, "initializer %s: unsupported dtype %s or shape",
                 t->name, onnx_dtype_name(t->dtype));
            ox_free(x);
            return NULL;
        }
        if (map_put(x, t->name, o)) {
            ot_release(o);
            fail(err, errcap, "out of memory");
            ox_free(x);
            return NULL;
        }
    }
    return x;
}

void ox_free(OnnxExec *x) {
    if (!x) return;
    for (size_t b = 0; b < x->nbuckets; b++) {
        Entry *e = x->buckets[b];
        while (e) {
            Entry *n = e->next;
            ot_release(e->t);
            free(e->name);
            free(e);
            e = n;
        }
    }
    free(x->buckets);
    free(x->last_op);
    free(x);
}

const OtTensor *ox_get(const OnnxExec *x, const char *name) {
    Entry *e = map_find(x, name);
    return e ? e->t : NULL;
}

size_t ox_tensor_count(const OnnxExec *x) { return x ? x->count : 0; }

int ox_set_input(OnnxExec *x, const char *name, int dtype,
                 const int64_t *dims, int ndim, const void *data) {
    OtTensor *t = ot_new(dtype, ndim, dims);
    if (!t) return -1;
    if (data) memcpy(t->data, data, t->nelem * dtype_size(dtype));
    map_remove(x, name);
    if (map_put(x, name, t)) { ot_release(t); return -1; }
    return 0;
}

// ---- small helpers --------------------------------------------------------

static const OnnxAttr *attr_i(const OnnxNode *n, const char *name, int64_t *out) {
    const OnnxAttr *a = onnx_attr(n, name);
    if (a) *out = a->i;
    return a;
}

static int64_t i64_at(const OtTensor *t, size_t i) {
    return ((const int64_t *)t->data)[i];
}

static const float *fp(const OtTensor *t) { return (const float *)t->data; }
static float *fw(OtTensor *t) { return (float *)t->data; }

// Row-major strides for a shape.
static void strides_of(const int64_t *dims, int nd, size_t *st) {
    size_t s = 1;
    for (int i = nd - 1; i >= 0; i--) { st[i] = s; s *= (size_t)dims[i]; }
}

// Broadcast two shapes (numpy rules, right aligned).
static int bcast_dims(const OtTensor *a, const OtTensor *b,
                      int64_t *out, int *nd) {
    int na = a->ndim, nb = b->ndim;
    int n = na > nb ? na : nb;
    if (n > OX_MAX_DIM) return -1;
    for (int i = 0; i < n; i++) {
        int ia = na - n + i, ib = nb - n + i;
        int64_t da = ia >= 0 ? a->dim[ia] : 1;
        int64_t db = ib >= 0 ? b->dim[ib] : 1;
        if (da != db && da != 1 && db != 1) return -1;
        out[i] = da > db ? da : db;
    }
    *nd = n;
    return 0;
}

// Broadcast a third shape into an already merged output shape.
static int bcast_dims3(const OtTensor *c, int64_t *out, int nd) {
    if (c->ndim > nd) {
        // c may be rankier than the pair; rebuild from scratch is caller's job.
        return -1;
    }
    for (int i = 0; i < nd; i++) {
        int ic = c->ndim - nd + i;
        if (ic < 0) continue;
        int64_t dc = c->dim[ic];
        if (dc != out[i] && dc != 1) return -1;
        if (dc > out[i]) out[i] = dc;
    }
    return 0;
}

// Strides for an operand under an output shape; 0 marks broadcast axes.
static void bcast_strides(const OtTensor *t, const int64_t *od, int nd,
                          size_t *st) {
    size_t ts[OX_MAX_DIM];
    strides_of(t->dim, t->ndim, ts);
    for (int i = 0; i < nd; i++) {
        int it = t->ndim - nd + i;
        if (it < 0 || t->dim[it] == 1) st[i] = 0;
        else st[i] = ts[it];
    }
}

// ---- elementwise ----------------------------------------------------------

enum { EW_ADD, EW_SUB, EW_MUL, EW_DIV, EW_WHERE, EW_EQ, EW_LESS };

static int exec_elementwise(OnnxExec *x, const OnnxNode *n, int kind,
                            char *err, size_t cap) {
    const OtTensor *a, *b, *c = NULL;
    if (kind == EW_WHERE) {
        c = map_find(x, n->inputs[0])->t;        // condition
        a = map_find(x, n->inputs[1])->t;        // x
        b = map_find(x, n->inputs[2])->t;        // y
    } else {
        a = map_find(x, n->inputs[0])->t;
        b = map_find(x, n->inputs[1])->t;
    }
    int nd;
    int64_t od[OX_MAX_DIM];
    if (bcast_dims(a, b, od, &nd)) return fail(err, cap, "shape mismatch");
    if (c) {
        if (c->ndim > nd) {
            // Condition is rankier: merge it first, then re-merge x and y.
            int nc = c->ndim;
            int64_t oc[OX_MAX_DIM];
            for (int i = 0; i < nc; i++) oc[i] = c->dim[i];
            if (bcast_dims3(a, oc, nc) || bcast_dims3(b, oc, nc))
                return fail(err, cap, "shape mismatch");
            memcpy(od, oc, sizeof(int64_t) * (size_t)nc);
            nd = nc;
        } else if (bcast_dims3(c, od, nd)) {
            return fail(err, cap, "shape mismatch");
        }
    }
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM], sc[OX_MAX_DIM];
    bcast_strides(a, od, nd, sa);
    bcast_strides(b, od, nd, sb);
    if (c) bcast_strides(c, od, nd, sc);

    size_t outn = 1;
    for (int i = 0; i < nd; i++) outn *= (size_t)od[i];

    int out_dtype = kind == EW_EQ || kind == EW_LESS ? ONNX_BOOL :
                    kind == EW_WHERE ? a->dtype : a->dtype;
    OtTensor *o = ot_new(out_dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");

    if (kind == EW_WHERE) {
        const uint8_t *cond = c->data;
        const float *va = fp(a), *vb = fp(b);
        float *vo = fw(o);
        size_t ia = 0, ib = 0, ic = 0;
        int idx[OX_MAX_DIM] = {0};
        for (size_t k = 0; k < outn; k++) {
            vo[k] = cond[ic] ? va[ia] : vb[ib];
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
    } else if (kind == EW_EQ || kind == EW_LESS) {
        uint8_t *vo = o->data;
        size_t ia = 0, ib = 0;
        int idx[OX_MAX_DIM] = {0};
        for (size_t k = 0; k < outn; k++) {
            int less = kind == EW_LESS;
            int res;
            if (a->dtype == ONNX_INT64 && b->dtype == ONNX_INT64) {
                const int64_t *x = a->data, *y = b->data;
                res = less ? x[ia] < y[ib] : x[ia] == y[ib];
            } else if (a->dtype == ONNX_INT32 && b->dtype == ONNX_INT32) {
                const int32_t *x = a->data, *y = b->data;
                res = less ? x[ia] < y[ib] : x[ia] == y[ib];
            } else if (a->dtype == ONNX_BOOL || b->dtype == ONNX_BOOL) {
                const uint8_t *x = a->data, *y = b->data;
                res = less ? x[ia] < y[ib] : x[ia] == y[ib];
            } else {
                res = less ? fp(a)[ia] < fp(b)[ib] : fp(a)[ia] == fp(b)[ib];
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
        int is64 = a->dtype == ONNX_INT64;
        const float *va = fp(a), *vb = fp(b);
        const int64_t *va64 = a->data, *vb64 = b->data;
        float *vo = fw(o);
        size_t ia = 0, ib = 0;
        int idx[OX_MAX_DIM] = {0};
        for (size_t k = 0; k < outn; k++) {
            if (is64) {
                int64_t av = va64[ia], bv = vb64[ib];
                switch (kind) {
                case EW_ADD: ((int64_t *)o->data)[k] = av + bv; break;
                case EW_SUB: ((int64_t *)o->data)[k] = av - bv; break;
                case EW_MUL: ((int64_t *)o->data)[k] = av * bv; break;
                case EW_DIV: ((int64_t *)o->data)[k] = bv ? av / bv : 0; break;
                }
            } else {
                float av = va[ia], bv = vb[ib];
                switch (kind) {
                case EW_ADD: vo[k] = av + bv; break;
                case EW_SUB: vo[k] = av - bv; break;
                case EW_MUL: vo[k] = av * bv; break;
                case EW_DIV: vo[k] = av / bv; break;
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
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

// ---- unary ----------------------------------------------------------------

enum { UN_SQRT, UN_RECIP, UN_SIGMOID, UN_NOT, UN_ISNAN, UN_NOT_F32 };

static int exec_unary(OnnxExec *x, const OnnxNode *n, int kind,
                      char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    int dt = kind == UN_NOT || kind == UN_ISNAN ? ONNX_BOOL : a->dtype;
    OtTensor *o = ot_new(dt, a->ndim, a->dim);
    if (!o) return fail(err, cap, "out of memory");
    const float *va = fp(a);
    float *vo = fw(o);
    for (size_t i = 0; i < a->nelem; i++) {
        switch (kind) {
        case UN_SQRT: vo[i] = sqrtf(va[i]); break;
        case UN_RECIP: vo[i] = 1.0f / va[i]; break;
        case UN_SIGMOID: vo[i] = 1.0f / (1.0f + expf(-va[i])); break;
        case UN_ISNAN: ((uint8_t *)o->data)[i] = isnan(va[i]) ? 1 : 0; break;
        }
    }
    if (kind == UN_NOT) {
        const uint8_t *b = a->data;
        uint8_t *bo = o->data;
        for (size_t i = 0; i < a->nelem; i++) bo[i] = b[i] ? 0 : 1;
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

// ---- cast -----------------------------------------------------------------

static int exec_cast(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    int64_t to = 0;
    if (!attr_i(n, "to", &to)) return fail(err, cap, "Cast without 'to'");
    OtTensor *o = ot_new((int)to, a->ndim, a->dim);
    if (!o) return fail(err, cap, "unsupported cast to %s", onnx_dtype_name((int)to));
    for (size_t i = 0; i < a->nelem; i++) {
        double v;
        switch (a->dtype) {
        case ONNX_FLOAT: v = fp(a)[i]; break;
        case ONNX_INT64: v = (double)i64_at(a, i); break;
        case ONNX_INT32: v = (double)((const int32_t *)a->data)[i]; break;
        case ONNX_UINT8: v = (double)((const uint8_t *)a->data)[i]; break;
        case ONNX_INT8: v = (double)((const int8_t *)a->data)[i]; break;
        case ONNX_BOOL: v = (double)((const uint8_t *)a->data)[i]; break;
        default: ot_release(o); return fail(err, cap, "cast from %s", onnx_dtype_name(a->dtype));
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
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

// ---- shape-only ops -------------------------------------------------------

static int exec_shape(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    int64_t start = 0, end = a->ndim;
    attr_i(n, "start", &start);
    if (!onnx_attr(n, "end")) end = a->ndim;
    else attr_i(n, "end", &end);
    if (start < 0) start += a->ndim;
    if (end < 0) end += a->ndim;
    if (start < 0) start = 0;
    if (end > a->ndim) end = a->ndim;
    if (end < start) end = start;
    int64_t d[1] = { end - start };
    OtTensor *o = ot_new(ONNX_INT64, 1, d);
    if (!o) return fail(err, cap, "out of memory");
    for (int64_t i = start; i < end; i++)
        ((int64_t *)o->data)[i - start] = a->dim[i];
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_reshape(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *s = map_find(x, n->inputs[1])->t;
    int64_t allowzero64 = 0;
    attr_i(n, "allowzero", &allowzero64);
    int allowzero = (int)allowzero64;
    if (s->nelem > OX_MAX_DIM) return fail(err, cap, "rank too large");
    int64_t d[OX_MAX_DIM];
    size_t known = 1;
    int infer = -1;
    for (size_t i = 0; i < s->nelem; i++) {
        int64_t v = i64_at(s, i);
        if (v == 0 && !allowzero) {
            size_t src = i < (size_t)a->ndim ? i : (size_t)a->ndim - 1;
            v = a->dim[src];
        }
        if (v == -1) { infer = (int)i; v = 1; }
        d[i] = v;
        known *= (size_t)v;
    }
    if (infer >= 0) {
        if (!known) return fail(err, cap, "reshape: divide by zero");
        d[infer] = (int64_t)(a->nelem / known);
    }
    size_t total = 1;
    for (size_t i = 0; i < s->nelem; i++) total *= (size_t)d[i];
    if (total != a->nelem) return fail(err, cap, "reshape %zu -> %zu", a->nelem, total);
    OtTensor *o = ot_new(a->dtype, (int)s->nelem, d);
    if (!o) return fail(err, cap, "out of memory");
    memcpy(o->data, a->data, a->nelem * dtype_size(a->dtype));
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_transpose(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    int nd = a->ndim;
    int perm[OX_MAX_DIM];
    const OnnxAttr *pa = onnx_attr(n, "perm");
    for (int i = 0; i < nd; i++)
        perm[i] = pa && i < (int)pa->n_ints ? (int)pa->ints[i] : nd - 1 - i;
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd; i++) od[i] = a->dim[perm[i]];
    OtTensor *o = ot_new(a->dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");
    size_t as[OX_MAX_DIM], os[OX_MAX_DIM];
    strides_of(a->dim, nd, as);
    strides_of(od, nd, os);
    size_t es = dtype_size(a->dtype);
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < o->nelem; k++) {
        size_t src = 0;
        for (int i = 0; i < nd; i++) src += (size_t)idx[i] * as[perm[i]];
        memcpy((char *)o->data + k * es, (const char *)a->data + src * es, es);
        for (int i = nd - 1; i >= 0; i--) {
            if (++idx[i] < od[i]) break;
            idx[i] = 0;
        }
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_concat(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    int64_t axis = 0;
    if (!attr_i(n, "axis", &axis)) return fail(err, cap, "Concat without axis");
    int nd = map_find(x, n->inputs[0])->t->ndim;
    if (axis < 0) axis += nd;
    int64_t od[OX_MAX_DIM];
    const OtTensor *first = map_find(x, n->inputs[0])->t;
    for (int i = 0; i < nd; i++) od[i] = first->dim[i];
    od[axis] = 0;
    for (int j = 0; j < n->n_inputs; j++)
        od[axis] += map_find(x, n->inputs[j])->t->dim[axis];
    OtTensor *o = ot_new(first->dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");
    size_t es = dtype_size(first->dtype), os[OX_MAX_DIM];
    strides_of(od, nd, os);
    size_t off = 0;
    size_t inner = os[axis], outer = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)od[i];
    size_t orow = (size_t)od[axis] * inner;   // one outer block of the output
    for (int j = 0; j < n->n_inputs; j++) {
        const OtTensor *t = map_find(x, n->inputs[j])->t;
        size_t bs = (size_t)t->dim[axis], chunk = bs * inner;
        for (size_t r = 0; r < outer; r++)
            memcpy((char *)o->data + (r * orow + off) * es,
                   (const char *)t->data + r * chunk * es, chunk * es);
        off += chunk;
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_squeeze(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *axes = n->n_inputs > 1 && n->inputs[1][0]
                           ? map_find(x, n->inputs[1])->t : NULL;
    int keep[OX_MAX_DIM];
    for (int i = 0; i < a->ndim; i++) keep[i] = 1;
    if (axes) {
        for (size_t i = 0; i < axes->nelem; i++) {
            int64_t ax = i64_at(axes, i);
            if (ax < 0) ax += a->ndim;
            keep[ax] = 0;
        }
    } else {
        for (int i = 0; i < a->ndim; i++)
            if (a->dim[i] == 1) keep[i] = 0;
    }
    int64_t od[OX_MAX_DIM];
    int nd = 0;
    for (int i = 0; i < a->ndim; i++) if (keep[i]) od[nd++] = a->dim[i];
    OtTensor *o = ot_new(a->dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");
    memcpy(o->data, a->data, a->nelem * dtype_size(a->dtype));
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_unsqueeze(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *axes = map_find(x, n->inputs[1])->t;
    int nd = a->ndim + (int)axes->nelem;
    if (nd > OX_MAX_DIM) return fail(err, cap, "rank too large");
    int insert[OX_MAX_DIM] = {0};
    for (size_t i = 0; i < axes->nelem; i++) {
        int64_t ax = i64_at(axes, i);
        if (ax < 0) ax += nd;
        if (ax < 0 || ax >= nd) return fail(err, cap, "axis out of range");
        insert[ax] = 1;
    }
    int64_t od[OX_MAX_DIM];
    int j = 0;
    for (int i = 0; i < nd; i++)
        od[i] = insert[i] ? 1 : a->dim[j++];
    OtTensor *o = ot_new(a->dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");
    memcpy(o->data, a->data, a->nelem * dtype_size(a->dtype));
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

// ---- gather / slice / split ----------------------------------------------

static int exec_gather(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *idx = map_find(x, n->inputs[1])->t;
    int64_t axis = 0;
    attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    int64_t od[OX_MAX_DIM];
    int nd = 0;
    for (int i = 0; i < axis; i++) od[nd++] = a->dim[i];
    for (int i = 0; i < idx->ndim; i++) od[nd++] = idx->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) od[nd++] = a->dim[i];
    if (nd > OX_MAX_DIM) return fail(err, cap, "rank too large");
    OtTensor *o = ot_new(a->dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");
    size_t outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    size_t dsize = (size_t)a->dim[axis], es = dtype_size(a->dtype);
    for (size_t i = 0; i < idx->nelem; i++) {
        int64_t k = i64_at(idx, i);
        if (k < 0) k += (int64_t)dsize;
        if (k < 0 || k >= (int64_t)dsize) { ot_release(o); return fail(err, cap, "gather index out of range"); }
        for (size_t r = 0; r < outer; r++)
            memcpy((char *)o->data + (r * idx->nelem + i) * inner * es,
                   (const char *)a->data + (r * dsize + (size_t)k) * inner * es,
                   inner * es);
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

// Normalize a slice index like numpy: clamp to [0, dim].
static int64_t slice_norm(int64_t v, int64_t dim, int64_t step) {
    if (v < 0) v += dim;
    if (step > 0) {
        if (v < 0) v = 0;
        if (v > dim) v = dim;
    } else {
        if (v < 0) v = -1;
        if (v >= dim) v = dim - 1;
    }
    return v;
}

static int exec_slice(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *starts = map_find(x, n->inputs[1])->t;
    const OtTensor *ends = map_find(x, n->inputs[2])->t;
    const OtTensor *axes = n->n_inputs > 3 && n->inputs[3][0]
                           ? map_find(x, n->inputs[3])->t : NULL;
    const OtTensor *st = n->n_inputs > 4 && n->inputs[4][0]
                          ? map_find(x, n->inputs[4])->t : NULL;
    int nd = a->ndim;
    int64_t begin[OX_MAX_DIM] = {0}, stepv[OX_MAX_DIM], count[OX_MAX_DIM];
    for (int i = 0; i < nd; i++) { stepv[i] = 1; count[i] = a->dim[i]; }
    for (size_t i = 0; i < starts->nelem; i++) {
        int64_t ax = axes ? i64_at(axes, i) : (int64_t)i;
        if (ax < 0) ax += nd;
        if (ax < 0 || ax >= nd) return fail(err, cap, "slice axis out of range");
        int64_t step = st ? i64_at(st, i) : 1;
        if (!step) return fail(err, cap, "slice step 0");
        int64_t dim = a->dim[ax];
        int64_t s = slice_norm(i64_at(starts, i), dim, step);
        int64_t e = slice_norm(i64_at(ends, i), dim, step);
        int64_t c;
        if (step > 0) c = e > s ? (e - s + step - 1) / step : 0;
        else c = s > e ? (s - e + (-step) - 1) / (-step) : 0;
        begin[ax] = s; stepv[ax] = step; count[ax] = c;
    }
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd; i++) od[i] = count[i];
    OtTensor *o = ot_new(a->dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");
    size_t as[OX_MAX_DIM], os[OX_MAX_DIM];
    strides_of(a->dim, nd, as);
    strides_of(od, nd, os);
    size_t es = dtype_size(a->dtype);
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < o->nelem; k++) {
        size_t src = 0;
        for (int i = 0; i < nd; i++)
            src += (size_t)(begin[i] + (int64_t)idx[i] * stepv[i]) * as[i];
        memcpy((char *)o->data + k * es, (const char *)a->data + src * es, es);
        for (int i = nd - 1; i >= 0; i--) {
            if (++idx[i] < od[i]) break;
            idx[i] = 0;
        }
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_split(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    int64_t axis = 0;
    attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    const OtTensor *sizes = n->n_inputs > 1 && n->inputs[1][0]
                            ? map_find(x, n->inputs[1])->t : NULL;
    int nout = n->n_outputs;
    int64_t base[OX_MAX_DIM];
    for (int i = 0; i < a->ndim; i++) base[i] = a->dim[i];
    size_t es = dtype_size(a->dtype);
    size_t outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    int64_t off = 0;
    int64_t def = 0;
    if (!sizes) {
        int64_t nout_attr = nout;
        attr_i(n, "num_outputs", &nout_attr);
        if (!(a->dim[axis] % nout_attr)) def = a->dim[axis] / nout_attr;
    }
    for (int j = 0; j < nout; j++) {
        int64_t part = sizes ? i64_at(sizes, j) : def ? def
                        : (j == nout - 1 ? a->dim[axis] - off : 0);
        if (part < 0) part = a->dim[axis] - off;
        int64_t od[OX_MAX_DIM];
        for (int i = 0; i < a->ndim; i++) od[i] = base[i];
        od[axis] = part;
        OtTensor *o = ot_new(a->dtype, a->ndim, od);
        if (!o) return fail(err, cap, "out of memory");
        for (size_t r = 0; r < outer; r++)
            memcpy((char *)o->data + r * (size_t)part * inner * es,
                   (const char *)a->data + (r * (size_t)a->dim[axis] + (size_t)off) * inner * es,
                   (size_t)part * inner * es);
        if (map_put(x, n->outputs[j], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
        off += part;
    }
    return 0;
}

// ---- pad / expand / range / clip / mod -----------------------------------

static int exec_pad(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *pads = map_find(x, n->inputs[1])->t;
    const OtTensor *val = n->n_inputs > 2 && n->inputs[2][0]
                          ? map_find(x, n->inputs[2])->t : NULL;
    const OnnxAttr *mode = onnx_attr(n, "mode");
    if (mode && mode->s && strcmp(mode->s, "constant"))
        return fail(err, cap, "pad mode '%s' not implemented", mode->s);
    int nd = a->ndim;
    if (pads->nelem != (size_t)(2 * nd)) return fail(err, cap, "pad count mismatch");
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd; i++)
        od[i] = a->dim[i] + i64_at(pads, i) + i64_at(pads, nd + i);
    OtTensor *o = ot_new(a->dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");
    size_t es = dtype_size(a->dtype);
    double fill = 0;
    if (val && val->nelem) {
        if (val->dtype == ONNX_FLOAT) fill = fp(val)[0];
        else if (val->dtype == ONNX_INT64) fill = (double)i64_at(val, 0);
        else if (val->dtype == ONNX_INT32) fill = (double)((const int32_t *)val->data)[0];
    }
    for (size_t i = 0; i < o->nelem; i++) {
        if (o->dtype == ONNX_FLOAT) fw(o)[i] = (float)fill;
        else if (o->dtype == ONNX_INT64) ((int64_t *)o->data)[i] = (int64_t)fill;
        else if (o->dtype == ONNX_INT32) ((int32_t *)o->data)[i] = (int32_t)fill;
    }
    size_t as[OX_MAX_DIM], os[OX_MAX_DIM];
    strides_of(a->dim, nd, as);
    strides_of(od, nd, os);
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < o->nelem; k++) {
        int inside = 1;
        size_t src = 0;
        for (int i = 0; i < nd; i++) {
            int64_t p = (int64_t)idx[i] - i64_at(pads, i);
            if (p < 0 || p >= a->dim[i]) { inside = 0; break; }
            src += (size_t)p * as[i];
        }
        if (inside) memcpy((char *)o->data + k * es, (const char *)a->data + src * es, es);
        for (int i = nd - 1; i >= 0; i--) {
            if (++idx[i] < od[i]) break;
            idx[i] = 0;
        }
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_expand(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *shp = map_find(x, n->inputs[1])->t;
    int nd = (int)shp->nelem;
    if (nd > OX_MAX_DIM) return fail(err, cap, "rank too large");
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd; i++) od[i] = i64_at(shp, i);
    int ra = a->ndim;
    for (int i = 0; i < nd; i++) {
        int j = ra - nd + i;
        if (j >= 0 && a->dim[j] != 1 && a->dim[j] != od[i])
            return fail(err, cap, "expand shape mismatch");
    }
    OtTensor *o = ot_new(a->dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");
    size_t sa[OX_MAX_DIM];
    bcast_strides(a, od, nd, sa);
    size_t es = dtype_size(a->dtype);
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < o->nelem; k++) {
        size_t src = 0;
        for (int i = 0; i < nd; i++) src += (size_t)idx[i] * sa[i];
        memcpy((char *)o->data + k * es, (const char *)a->data + src * es, es);
        for (int i = nd - 1; i >= 0; i--) {
            if (++idx[i] < od[i]) break;
            idx[i] = 0;
        }
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_range(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *s = map_find(x, n->inputs[0])->t;
    const OtTensor *l = map_find(x, n->inputs[1])->t;
    const OtTensor *d = map_find(x, n->inputs[2])->t;
    double start, limit, delta;
    if (s->dtype == ONNX_INT64) {
        start = (double)i64_at(s, 0);
        limit = (double)i64_at(l, 0);
        delta = (double)i64_at(d, 0);
    } else {
        start = fp(s)[0]; limit = fp(l)[0]; delta = fp(d)[0];
    }
    if (delta == 0) return fail(err, cap, "range delta 0");
    int64_t count = (int64_t)ceil((limit - start) / delta);
    if (count < 0) count = 0;
    int64_t od[1] = { count };
    OtTensor *o = ot_new(s->dtype, 1, od);
    if (!o) return fail(err, cap, "out of memory");
    for (int64_t i = 0; i < count; i++) {
        if (o->dtype == ONNX_INT64) ((int64_t *)o->data)[i] = (int64_t)(start + (double)i * delta);
        else fw(o)[i] = (float)(start + (double)i * delta);
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_clip(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *lo = n->n_inputs > 1 && n->inputs[1][0] ? map_find(x, n->inputs[1])->t : NULL;
    const OtTensor *hi = n->n_inputs > 2 && n->inputs[2][0] ? map_find(x, n->inputs[2])->t : NULL;
    OtTensor *o = ot_new(a->dtype, a->ndim, a->dim);
    if (!o) return fail(err, cap, "out of memory");
    if (a->dtype == ONNX_INT64) {
        const int64_t *x = a->data;
        int64_t *y = o->data;
        int64_t lov = lo ? i64_at(lo, 0) : INT64_MIN;
        int64_t hiv = hi ? i64_at(hi, 0) : INT64_MAX;
        for (size_t i = 0; i < a->nelem; i++) y[i] = x[i] < lov ? lov : x[i] > hiv ? hiv : x[i];
    } else if (a->dtype == ONNX_INT32) {
        const int32_t *x = a->data;
        int32_t *y = o->data;
        int32_t lov = lo ? ((const int32_t *)lo->data)[0] : INT32_MIN;
        int32_t hiv = hi ? ((const int32_t *)hi->data)[0] : INT32_MAX;
        for (size_t i = 0; i < a->nelem; i++) y[i] = x[i] < lov ? lov : x[i] > hiv ? hiv : x[i];
    } else {
        float lov = lo && lo->nelem ? fp(lo)[0] : -INFINITY;
        float hiv = hi && hi->nelem ? fp(hi)[0] : INFINITY;
        for (size_t i = 0; i < a->nelem; i++) {
            float v = fp(a)[i];
            fw(o)[i] = v < lov ? lov : v > hiv ? hiv : v;
        }
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_mod(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *b = map_find(x, n->inputs[1])->t;
    int64_t fmod = 0;
    attr_i(n, "fmod", &fmod);
    int nd;
    int64_t od[OX_MAX_DIM];
    if (bcast_dims(a, b, od, &nd)) return fail(err, cap, "shape mismatch");
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM];
    bcast_strides(a, od, nd, sa);
    bcast_strides(b, od, nd, sb);
    size_t n_out = 1;
    for (int i = 0; i < nd; i++) n_out *= (size_t)od[i];
    OtTensor *o = ot_new(a->dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");
    size_t ia = 0, ib = 0;
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < n_out; k++) {
        if (a->dtype == ONNX_INT64) {
            int64_t x = i64_at(a, ia), y = i64_at(b, ib);
            int64_t r = fmod ? x % y : ((x % y) + y) % y;
            ((int64_t *)o->data)[k] = r;
        } else {
            float x = fp(a)[ia], y = fp(b)[ib];
            fw(o)[k] = fmod ? fmodf(x, y) : x - y * floorf(x / y);
        }
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < od[d]) { ia += sa[d]; ib += sb[d]; break; }
            idx[d] = 0;
            ia -= sa[d] * (od[d] - 1);
            ib -= sb[d] * (od[d] - 1);
        }
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

// ---- reductions -----------------------------------------------------------

enum { RD_MEAN, RD_SUM, RD_MIN };

static int exec_reduce(OnnxExec *x, const OnnxNode *n, int kind,
                       char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *axes = n->n_inputs > 1 && n->inputs[1][0]
                           ? map_find(x, n->inputs[1])->t : NULL;
    int64_t keepdims = 1;
    attr_i(n, "keepdims", &keepdims);
    int64_t noop = 0;
    attr_i(n, "noop_with_empty_axes", &noop);
    int red[OX_MAX_DIM] = {0};
    if (axes && axes->nelem) {
        for (size_t i = 0; i < axes->nelem; i++) {
            int64_t ax = i64_at(axes, i);
            if (ax < 0) ax += a->ndim;
            if (ax < 0 || ax >= a->ndim) return fail(err, cap, "reduce axis out of range");
            red[ax] = 1;
        }
    } else if (!(noop && !axes)) {
        for (int i = 0; i < a->ndim; i++) red[i] = 1;
    }

    int64_t full[OX_MAX_DIM];
    for (int i = 0; i < a->ndim; i++) full[i] = red[i] ? 1 : a->dim[i];
    OtTensor *tmp = ot_new(a->dtype, a->ndim, full);
    if (!tmp) return fail(err, cap, "out of memory");

    size_t os[OX_MAX_DIM];
    strides_of(a->dim, a->ndim, os);   // index the source, not the reduced view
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
                for (int i = a->ndim - 1; i >= 0; i--) {
                    if (red[i]) p += (size_t)ridx[i] * os[i];
                    if (red[i] && ++ridx[i] >= (int)a->dim[i]) ridx[i] = 0;
                }
                acc += fp(a)[p];
            }
            fw(tmp)[k] = (float)(acc / (double)(cnt ? cnt : 1));
        } else if (kind == RD_SUM) {
            if (a->dtype == ONNX_INT64) {
                int64_t acc = 0;
                int ridx[OX_MAX_DIM] = {0};
                for (size_t c = 0; c < cnt; c++) {
                    size_t p = base;
                    for (int i = a->ndim - 1; i >= 0; i--) {
                        if (red[i]) p += (size_t)ridx[i] * os[i];
                        if (red[i] && ++ridx[i] >= (int)a->dim[i]) ridx[i] = 0;
                    }
                    acc += i64_at(a, p);
                }
                ((int64_t *)tmp->data)[k] = acc;
            } else {
                double acc = 0;
                int ridx[OX_MAX_DIM] = {0};
                for (size_t c = 0; c < cnt; c++) {
                    size_t p = base;
                    for (int i = a->ndim - 1; i >= 0; i--) {
                        if (red[i]) p += (size_t)ridx[i] * os[i];
                        if (red[i] && ++ridx[i] >= (int)a->dim[i]) ridx[i] = 0;
                    }
                    acc += fp(a)[p];
                }
                fw(tmp)[k] = (float)acc;
            }
        } else {
            int64_t besti = 0;
            double best = INFINITY;
            int ridx[OX_MAX_DIM] = {0};
            for (size_t c = 0; c < cnt; c++) {
                size_t p = base;
                for (int i = a->ndim - 1; i >= 0; i--) {
                    if (red[i]) p += (size_t)ridx[i] * os[i];
                    if (red[i] && ++ridx[i] >= (int)a->dim[i]) ridx[i] = 0;
                }
                double v = a->dtype == ONNX_INT64 ? (double)i64_at(a, p) : (double)fp(a)[p];
                if (v < best) { best = v; besti = (int64_t)v; }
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
            o = ot_new(a->dtype, nd, sq);
            if (!o) { ot_release(tmp); return fail(err, cap, "out of memory"); }
            memcpy(o->data, tmp->data, tmp->nelem * dtype_size(a->dtype));
            ot_release(tmp);
        }
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

// ---- softmax --------------------------------------------------------------

enum { SM_SOFTMAX, SM_LOGSOFTMAX };

static int exec_softmax(OnnxExec *x, const OnnxNode *n, int kind,
                        char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    int64_t axis = -1;
    attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return fail(err, cap, "softmax axis");
    size_t outer = 1, dim = (size_t)a->dim[axis], inner = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    OtTensor *o = ot_new(a->dtype, a->ndim, a->dim);
    if (!o) return fail(err, cap, "out of memory");
    float *buf = malloc(dim * sizeof *buf);
    if (!buf) { ot_release(o); return fail(err, cap, "out of memory"); }
    for (size_t r = 0; r < outer; r++) {
        for (size_t j = 0; j < inner; j++) {
            size_t base = r * dim * inner + j;
            float mx = -INFINITY;
            for (size_t i = 0; i < dim; i++) {
                float v = fp(a)[base + i * inner];
                if (v > mx) mx = v;
            }
            double sum = 0;
            for (size_t i = 0; i < dim; i++) {
                double e = exp((double)fp(a)[base + i * inner] - mx);
                buf[i] = (float)e;
                sum += e;
            }
            for (size_t i = 0; i < dim; i++) {
                if (kind == SM_SOFTMAX)
                    fw(o)[base + i * inner] = (float)(buf[i] / sum);
                else
                    fw(o)[base + i * inner] =
                        (float)((double)fp(a)[base + i * inner] - mx - log(sum));
            }
        }
    }
    free(buf);
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int32_t zp_at(const OtTensor *t, size_t i) {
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

// A: [..., M, K], B: [..., K, N]; leading dims broadcast.
static int exec_matmul(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *b = map_find(x, n->inputs[1])->t;
    if (a->ndim < 2 || b->ndim < 2) return fail(err, cap, "matmul rank < 2");
    int64_t M = a->dim[a->ndim - 2], K = a->dim[a->ndim - 1];
    int64_t K2 = b->dim[b->ndim - 2], N = b->dim[b->ndim - 1];
    if (K != K2) return fail(err, cap, "matmul K mismatch %lld vs %lld",
                             (long long)K, (long long)K2);

    int abd = a->ndim - 2, bbd = b->ndim - 2;
    int bd = abd > bbd ? abd : bbd;
    int64_t od[OX_MAX_DIM];
    int nd = bd + 2;
    if (nd > OX_MAX_DIM) return fail(err, cap, "rank too large");
    for (int i = 0; i < bd; i++) {
        int ia = abd - bd + i, ib = bbd - bd + i;
        int64_t da = ia >= 0 ? a->dim[ia] : 1;
        int64_t db = ib >= 0 ? b->dim[ib] : 1;
        if (da != db && da != 1 && db != 1)
            return fail(err, cap, "matmul batch mismatch");
        od[i] = da > db ? da : db;
    }
    od[bd] = M;
    od[bd + 1] = N;
    OtTensor *o = ot_new(a->dtype, nd, od);
    if (!o) return fail(err, cap, "out of memory");

    size_t batches = 1;
    for (int i = 0; i < bd; i++) batches *= (size_t)od[i];
    size_t a_batch = 1, b_batch = 1;
    for (int i = 0; i < abd; i++) a_batch *= (size_t)a->dim[i];
    for (int i = 0; i < bbd; i++) b_batch *= (size_t)b->dim[i];

    for (size_t bt = 0; bt < batches; bt++) {
        // Decompose bt into batch multi-index to map A/B operands.
        size_t ai = 0, bi = 0;
        if (bd) {
            int idx[OX_MAX_DIM] = {0};
            size_t rem = bt;
            for (int i = bd - 1; i >= 0; i--) { idx[i] = (int)(rem % (size_t)od[i]); rem /= (size_t)od[i]; }
            size_t asz[OX_MAX_DIM], bsz[OX_MAX_DIM];
            (void)asz; (void)bsz;
            // Map output batch index onto A batch index (broadcast = 0).
            size_t astep = 1, bstep = 1;
            for (int i = abd - 1; i >= 0; i--) {
                int oi = bd - abd + i;
                if (a->dim[i] != 1) ai += (size_t)idx[oi] * astep;
                astep *= (size_t)a->dim[i];
            }
            for (int i = bbd - 1; i >= 0; i--) {
                int oi = bd - bbd + i;
                if (b->dim[i] != 1) bi += (size_t)idx[oi] * bstep;
                bstep *= (size_t)b->dim[i];
            }
        }
        const float *A = fp(a) + ai * (size_t)M * (size_t)K;
        const float *B = fp(b) + bi * (size_t)K * (size_t)N;
        float *O = fw(o) + bt * (size_t)M * (size_t)N;
        for (int64_t i = 0; i < M; i++) {
            for (int64_t j = 0; j < N; j++) {
                float acc = 0;
                const float *arow = A + (size_t)i * (size_t)K;
                for (int64_t k = 0; k < K; k++) acc += arow[k] * B[(size_t)k * (size_t)N + (size_t)j];
                O[(size_t)i * (size_t)N + (size_t)j] = acc;
            }
        }
    }
    (void)a_batch; (void)b_batch;
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_matmulinteger(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *b = map_find(x, n->inputs[1])->t;
    const OtTensor *azp = n->n_inputs > 2 && n->inputs[2][0] ? map_find(x, n->inputs[2])->t : NULL;
    const OtTensor *bzp = n->n_inputs > 3 && n->inputs[3][0] ? map_find(x, n->inputs[3])->t : NULL;
    if (a->ndim < 2 || b->ndim < 2) return fail(err, cap, "MatMulInteger rank < 2");
    int64_t M = a->dim[a->ndim - 2], K = a->dim[a->ndim - 1];
    int64_t K2 = b->dim[b->ndim - 2], N = b->dim[b->ndim - 1];
    if (K != K2) return fail(err, cap, "MatMulInteger K mismatch");
    int abd = a->ndim - 2, bbd = b->ndim - 2;
    int bd = abd > bbd ? abd : bbd;
    if (bd > 4) return fail(err, cap, "MatMulInteger rank too large");
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < bd; i++) {
        int ia = abd - bd + i, ib = bbd - bd + i;
        int64_t da = ia >= 0 ? a->dim[ia] : 1;
        int64_t db = ib >= 0 ? b->dim[ib] : 1;
        if (da != db && da != 1 && db != 1)
            return fail(err, cap, "MatMulInteger batch mismatch");
        od[i] = da > db ? da : db;
    }
    od[bd] = M;
    od[bd + 1] = N;
    OtTensor *o = ot_new(ONNX_INT32, bd + 2, od);
    if (!o) return fail(err, cap, "out of memory");
    size_t batches = 1;
    for (int i = 0; i < bd; i++) batches *= (size_t)od[i];

    const int8_t *B = b->data;
    int32_t bzero = 0;
    int per_col = bzp && bzp->nelem > 1;
    if (bzp && bzp->nelem) bzero = zp_at(bzp, 0);
    int32_t azero = 0;
    int per_row = azp && azp->nelem > 1;
    if (azp && azp->nelem) azero = zp_at(azp, 0);

    for (size_t bt = 0; bt < batches; bt++) {
        size_t ai = 0, bi = 0;
        if (bd) {
            int idx[OX_MAX_DIM] = {0};
            size_t rem = bt;
            for (int i = bd - 1; i >= 0; i--) { idx[i] = (int)(rem % (size_t)od[i]); rem /= (size_t)od[i]; }
            size_t step = 1;
            for (int i = abd - 1; i >= 0; i--) {
                if (a->dim[i] != 1) ai += (size_t)idx[bd - abd + i] * step;
                step *= (size_t)a->dim[i];
            }
            step = 1;
            for (int i = bbd - 1; i >= 0; i--) {
                if (b->dim[i] != 1) bi += (size_t)idx[bd - bbd + i] * step;
                step *= (size_t)b->dim[i];
            }
        }
        const uint8_t *A8 = (const uint8_t *)a->data + ai * (size_t)M * (size_t)K;
        const int8_t *A8s = (const int8_t *)a->data + ai * (size_t)M * (size_t)K;
        const int8_t *Bb = B + bi * (size_t)K * (size_t)N;
        int32_t *O = (int32_t *)o->data + bt * (size_t)M * (size_t)N;
        for (int64_t i = 0; i < M; i++) {
            if (per_row && azp) azero = zp_at(azp, (size_t)i);
            for (int64_t j = 0; j < N; j++) {
                if (per_col && bzp) bzero = zp_at(bzp, (size_t)j);
                int32_t acc = 0;
                for (int64_t k = 0; k < K; k++) {
                    int32_t av = a->dtype == ONNX_UINT8
                                 ? A8[(size_t)i * (size_t)K + (size_t)k]
                                 : A8s[(size_t)i * (size_t)K + (size_t)k];
                    int32_t bv = b->dtype == ONNX_UINT8
                                 ? ((const uint8_t *)Bb)[(size_t)k * (size_t)N + (size_t)j]
                                 : Bb[(size_t)k * (size_t)N + (size_t)j];
                    acc += (av - azero) * (bv - bzero);
                }
                O[(size_t)i * (size_t)N + (size_t)j] = acc;
            }
        }
    }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

// ---- dynamic quantize -----------------------------------------------------

static int exec_dynquant(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    if (a->dtype != ONNX_FLOAT) return fail(err, cap, "DynamicQuantizeLinear expects f32");
    float mn = INFINITY, mx = -INFINITY;
    for (size_t i = 0; i < a->nelem; i++) {
        float v = fp(a)[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    if (mn > 0) mn = 0;
    if (mx < 0) mx = 0;
    float scale = (mx - mn) / 255.0f;
    float zp = nearbyintf(-mn / scale);
    if (zp < 0) zp = 0;
    if (zp > 255) zp = 255;
    if (!(scale > 0)) scale = 1.0f;       // constant input

    OtTensor *oy = ot_new(ONNX_UINT8, a->ndim, a->dim);
    int64_t one[1] = {1};
    OtTensor *os = ot_new(ONNX_FLOAT, 1, one);
    OtTensor *oz = ot_new(ONNX_UINT8, 1, one);
    if (!oy || !os || !oz) {
        ot_release(oy); ot_release(os); ot_release(oz);
        return fail(err, cap, "out of memory");
    }
    uint8_t *y = oy->data;
    for (size_t i = 0; i < a->nelem; i++) {
        float q = nearbyintf(fp(a)[i] / scale) + zp;  // ties to even, like ORT
        y[i] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
    }
    fw(os)[0] = scale;
    ((uint8_t *)oz->data)[0] = (uint8_t)zp;
    if (map_put(x, n->outputs[0], oy) || map_put(x, n->outputs[1], os) ||
        map_put(x, n->outputs[2], oz)) {
        ot_release(oy); ot_release(os); ot_release(oz);
        return fail(err, cap, "out of memory");
    }
    return 0;
}

// ---- conv -----------------------------------------------------------------

static int exec_conv(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = map_find(x, n->inputs[0])->t;
    const OtTensor *w = map_find(x, n->inputs[1])->t;
    const OtTensor *bias = n->n_inputs > 2 && n->inputs[2][0]
                           ? map_find(x, n->inputs[2])->t : NULL;
    if (a->ndim != 3) return fail(err, cap, "conv: only Conv1d (rank 3) is implemented");
    int64_t N = a->dim[0], C = a->dim[1], L = a->dim[2];
    int64_t M = w->dim[0], Cg = w->dim[1], K = w->dim[2];
    int64_t group = 1, stride = 1, dil = 1, pad = 0;
    attr_i(n, "group", &group);
    const OnnxAttr *st = onnx_attr(n, "strides");
    if (st && st->n_ints) stride = st->ints[0];
    const OnnxAttr *dl = onnx_attr(n, "dilations");
    if (dl && dl->n_ints) dil = dl->ints[0];
    const OnnxAttr *pd = onnx_attr(n, "pads");
    if (pd && pd->n_ints) pad = pd->ints[0];
    if (C != Cg * group) return fail(err, cap, "conv: C=%lld != %lld*%lld",
                                     (long long)C, (long long)Cg, (long long)group);
    int64_t Lout = (L + 2 * pad - dil * (K - 1) - 1) / stride + 1;
    if (Lout <= 0) return fail(err, cap, "conv: empty output");
    int64_t od[3] = { N, M, Lout };
    OtTensor *o = ot_new(ONNX_FLOAT, 3, od);
    if (!o) return fail(err, cap, "out of memory");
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
                        int64_t pos = l * stride - pad + k * dil;
                        if (pos >= 0 && pos < L) acc += Ac[pos] * Wc[k];
                    }
                }
                O[((size_t)nn * (size_t)M + (size_t)m) * (size_t)Lout + (size_t)l] = acc;
            }
        }
    if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
    return 0;
}

// ---- dispatch -------------------------------------------------------------

static int run_node(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const char *op = n->op_type ? n->op_type : "";
    if (!strcmp(op, "Add")) return exec_elementwise(x, n, EW_ADD, err, cap);
    if (!strcmp(op, "Sub")) return exec_elementwise(x, n, EW_SUB, err, cap);
    if (!strcmp(op, "Mul")) return exec_elementwise(x, n, EW_MUL, err, cap);
    if (!strcmp(op, "Div")) return exec_elementwise(x, n, EW_DIV, err, cap);
    if (!strcmp(op, "Where")) return exec_elementwise(x, n, EW_WHERE, err, cap);
    if (!strcmp(op, "Equal")) return exec_elementwise(x, n, EW_EQ, err, cap);
    if (!strcmp(op, "Less")) return exec_elementwise(x, n, EW_LESS, err, cap);
    if (!strcmp(op, "Sqrt")) return exec_unary(x, n, UN_SQRT, err, cap);
    if (!strcmp(op, "Reciprocal")) return exec_unary(x, n, UN_RECIP, err, cap);
    if (!strcmp(op, "Sigmoid")) return exec_unary(x, n, UN_SIGMOID, err, cap);
    if (!strcmp(op, "IsNaN")) return exec_unary(x, n, UN_ISNAN, err, cap);
    if (!strcmp(op, "Not")) return exec_unary(x, n, UN_NOT, err, cap);
    if (!strcmp(op, "And") || !strcmp(op, "Or")) {
        const OtTensor *a = map_find(x, n->inputs[0])->t;
        const OtTensor *b = map_find(x, n->inputs[1])->t;
        int64_t od[OX_MAX_DIM];
        int nd;
        if (bcast_dims(a, b, od, &nd)) return fail(err, cap, "shape mismatch");
        OtTensor *o = ot_new(ONNX_BOOL, nd, od);
        if (!o) return fail(err, cap, "out of memory");
        size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM];
        bcast_strides(a, od, nd, sa);
        bcast_strides(b, od, nd, sb);
        size_t total = 1;
        for (int i = 0; i < nd; i++) total *= (size_t)od[i];
        size_t ia = 0, ib = 0;
        int idx[OX_MAX_DIM] = {0};
        int is_and = !strcmp(op, "And");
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
        if (map_put(x, n->outputs[0], o)) { ot_release(o); return fail(err, cap, "out of memory"); }
        return 0;
    }
    if (!strcmp(op, "Cast")) return exec_cast(x, n, err, cap);
    if (!strcmp(op, "Shape")) return exec_shape(x, n, err, cap);
    if (!strcmp(op, "Reshape")) return exec_reshape(x, n, err, cap);
    if (!strcmp(op, "Transpose")) return exec_transpose(x, n, err, cap);
    if (!strcmp(op, "Concat")) return exec_concat(x, n, err, cap);
    if (!strcmp(op, "Squeeze")) return exec_squeeze(x, n, err, cap);
    if (!strcmp(op, "Unsqueeze")) return exec_unsqueeze(x, n, err, cap);
    if (!strcmp(op, "Gather")) return exec_gather(x, n, err, cap);
    if (!strcmp(op, "Slice")) return exec_slice(x, n, err, cap);
    if (!strcmp(op, "Split")) return exec_split(x, n, err, cap);
    if (!strcmp(op, "Pad")) return exec_pad(x, n, err, cap);
    if (!strcmp(op, "Expand")) return exec_expand(x, n, err, cap);
    if (!strcmp(op, "Range")) return exec_range(x, n, err, cap);
    if (!strcmp(op, "Clip")) return exec_clip(x, n, err, cap);
    if (!strcmp(op, "Mod")) return exec_mod(x, n, err, cap);
    if (!strcmp(op, "ReduceMean")) return exec_reduce(x, n, RD_MEAN, err, cap);
    if (!strcmp(op, "ReduceSum")) return exec_reduce(x, n, RD_SUM, err, cap);
    if (!strcmp(op, "ReduceMin")) return exec_reduce(x, n, RD_MIN, err, cap);
    if (!strcmp(op, "Softmax")) return exec_softmax(x, n, SM_SOFTMAX, err, cap);
    if (!strcmp(op, "LogSoftmax")) return exec_softmax(x, n, SM_LOGSOFTMAX, err, cap);
    if (!strcmp(op, "MatMul")) return exec_matmul(x, n, err, cap);
    if (!strcmp(op, "MatMulInteger")) return exec_matmulinteger(x, n, err, cap);
    if (!strcmp(op, "DynamicQuantizeLinear")) return exec_dynquant(x, n, err, cap);
    if (!strcmp(op, "Conv")) return exec_conv(x, n, err, cap);
    return fail(err, cap, "unsupported operator '%s' (node %s)", op,
                n->name ? n->name : "?");
}

int ox_run(OnnxExec *x, char *err, size_t errcap) {
    for (int i = 0; i < x->m->n_nodes; i++) {
        const OnnxNode *n = &x->m->nodes[i];
        x->last_node = i;
        free(x->last_op);
        x->last_op = n->name ? strdup(n->name) : NULL;
        char msg[256];
        msg[0] = 0;
        if (run_node(x, n, msg, sizeof msg)) {
            return fail(err, errcap, "node %d (%s, %s): %s", i,
                        n->op_type ? n->op_type : "?",
                        n->name ? n->name : "?", msg);
        }
    }
    return 0;
}
