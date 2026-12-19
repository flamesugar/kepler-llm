// onnx_exec_gpu.c — device (CUDA) dispatch for the ONNX executor.
//
// Each function returns 1 when the node ran on the card, 0 when this
// operator/dtype/shape is not offloaded (the caller then runs it on the CPU),
// and -1 on a real error. See onnx_exec.c for the CPU path and dispatcher.
#include "onnx_exec_internal.h"
#include "backend_ops.h"
#include "onnx_gpu.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---- GPU dispatch ---------------------------------------------------------
//
// Returns 1 when the node ran on the card, 0 when this operator/dtype/shape is
// not offloaded (the caller then runs it on the CPU), and -1 on a real error.

static int gp_put(OnnxExec *x, const char *name, OtTensor *o,
                  char *err, size_t cap) {
    if (ox_map_put(x, name, o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

int ox_gp_ew(OnnxExec *x, const OnnxNode *n, int kind,
                 char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    int dbg = getenv("OX_GPU_DEBUG") != NULL;
    if (a->dtype != ONNX_FLOAT || b->dtype != ONNX_FLOAT) {
        if (dbg) fprintf(stderr, "[ox_gp_ew] %s dtype %d/%d\n", n->name, a->dtype, b->dtype);
        return 0;
    }
    int64_t od[OX_MAX_DIM];
    int nd;
    if (ox_bcast_dims(a, b, od, &nd)) {
        if (dbg) fprintf(stderr, "[ox_gp_ew] %s shape mismatch\n", n->name);
        return 0;
    }
    if (nd > 6) {
        if (dbg) fprintf(stderr, "[ox_gp_ew] %s nd=%d\n", n->name, nd);
        return 0;
    }
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM];
    ox_bcast_strides(a, od, nd, sa);
    ox_bcast_strides(b, od, nd, sb);
    int rows = 1, cols = 1, nlead = nd > 0 ? nd - 1 : 0;
    for (int i = 0; i < nlead; i++) rows *= (int)od[i];
    if (nd > 0) cols = (int)od[nd - 1];
    int colblocks = (cols + 255) / 256;
    int pd[6] = {1, 1, 1, 1, 1, 1};
    int as6[6] = {0}, bs6[6] = {0};
    for (int i = 0; i < nlead; i++) {
        int k = 6 - nlead + i;
        pd[k] = (int)od[i];
        as6[k] = (int)sa[i];
        bs6[k] = (int)sb[i];
    }
    int ola = nd > 0 ? (int)sa[nd - 1] : 0;
    int olb = nd > 0 ? (int)sb[nd - 1] : 0;
    if (ox_ot_dev(x, a) || ox_ot_dev(x, b)) {
        if (getenv("OX_GPU_DEBUG"))
            fprintf(stderr, "[ox_gp_ew] %s upload failed a=%zu host=%d dev=%d "
                    "b=%zu host=%d dev=%d live=%zu\n", n->name, a->nelem,
                    a->host_ok, a->dev_ok, b->nelem, b->host_ok, b->dev_ok,
                    og_dev_bytes());
        return ox_fail(err, cap, "gpu: cannot upload inputs");
    }
    OtTensor *o = ox_ot_new_dev(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (og_ew(kind, o->dv->ptr, a->dv->ptr, b->dv->ptr, rows, cols, colblocks,
              ola, olb, pd, as6, bs6, nd)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu ew: %s", og_ready() ? "launch" : "no device");
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_where(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    OtTensor *c = ox_map_find(x, n->inputs[0])->t;
    OtTensor *a = ox_map_find(x, n->inputs[1])->t;
    OtTensor *b = ox_map_find(x, n->inputs[2])->t;
    if (a->dtype != ONNX_FLOAT || b->dtype != ONNX_FLOAT) return 0;
    if (c->dtype != ONNX_BOOL && c->dtype != ONNX_UINT8) return 0;
    int64_t od[OX_MAX_DIM];
    int nd;
    if (ox_bcast_dims(a, b, od, &nd) || ox_bcast_dims3(c, od, nd) || nd > 6) return 0;
    if (nd < 1) return 0;
    size_t sc[OX_MAX_DIM], sa[OX_MAX_DIM], sb[OX_MAX_DIM];
    ox_bcast_strides(c, od, nd, sc);
    ox_bcast_strides(a, od, nd, sa);
    ox_bcast_strides(b, od, nd, sb);
    int rows = 1, cols = (int)od[nd - 1], nlead = nd - 1;
    for (int i = 0; i < nlead; i++) rows *= (int)od[i];
    if (rows <= 0 || cols <= 0) return 0;
    int colblocks = (cols + 255) / 256;
    int pd[6] = {1, 1, 1, 1, 1, 1};
    int cs6[6] = {0}, as6[6] = {0}, bs6[6] = {0};
    for (int i = 0; i < nlead; i++) {
        int k = 6 - nlead + i;
        pd[k] = (int)od[i];
        cs6[k] = (int)sc[i];
        as6[k] = (int)sa[i];
        bs6[k] = (int)sb[i];
    }
    int oc = (int)sc[nd - 1], oa = (int)sa[nd - 1], ob = (int)sb[nd - 1];
    if (ox_ot_dev(x, c) || ox_ot_dev(x, a) || ox_ot_dev(x, b))
        return ox_fail(err, cap, "gpu: cannot upload Where inputs");
    OtTensor *o = ox_ot_new_dev(ONNX_FLOAT, nd, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (og_where(o->dv->ptr, c->dv->ptr, a->dv->ptr, b->dv->ptr, rows, cols,
                 colblocks, oc, oa, ob, pd, cs6, as6, bs6, nd)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu where: launch");
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_reduce(OnnxExec *x, const OnnxNode *n, int kind,
                     char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->dtype != ONNX_FLOAT || a->ndim < 1) return 0;
    const OtTensor *axes = n->n_inputs > 1 && n->inputs[1][0]
                           ? ox_map_find(x, n->inputs[1])->t : NULL;
    int64_t keepdims = 1;
    ox_attr_i(n, "keepdims", &keepdims);
    int axis;
    if (axes && axes->nelem) {
        if (axes->nelem != 1) return 0;
        int64_t ax = ox_i64_at(axes, 0);
        axis = (int)(ax < 0 ? ax + a->ndim : ax);
    } else {
        int64_t noop = 0;
        ox_attr_i(n, "noop_with_empty_axes", &noop);
        if ((noop && !axes) || a->ndim != 1) return 0;
        axis = 0;
    }
    if (getenv("OX_GPU_DEBUG"))
        fprintf(stderr, "[ox_gp_reduce] %s ndim=%d axis=%d axes=%s keepdims=%lld\n",
                n->name, a->ndim, axis,
                axes ? (axes->nelem ? "given" : "empty") : "none",
                (long long)keepdims);
    if (axis < 0 || axis >= a->ndim) return 0;
    // Fold [outer, axis, inner]: an inner extent of one is the common last-axis
    // case and keeps the vectorised reduce_last kernel.
    int outer = 1, red = (int)a->dim[axis], inner = 1;
    for (int i = 0; i < axis; i++) outer *= (int)a->dim[i];
    for (int i = axis + 1; i < a->ndim; i++) inner *= (int)a->dim[i];
    if (outer <= 0 || red <= 0 || inner <= 0) return 0;
    int64_t od[OX_MAX_DIM];
    int nd = keepdims ? a->ndim : a->ndim - 1;
    for (int i = 0, j = 0; i < nd; i++, j++) {
        if (j == axis) { if (keepdims) od[i] = 1; else i--; continue; }
        od[i] = a->dim[j];
    }
    if (ox_ot_dev(x, a)) return ox_fail(err, cap, "gpu: cannot upload reduce input");
    OtTensor *o = ox_ot_new_dev(ONNX_FLOAT, nd, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    int rc = inner == 1 ? og_reduce(kind, o->dv->ptr, a->dv->ptr, outer, red)
                        : og_reduce_axis(kind, o->dv->ptr, a->dv->ptr,
                                         outer, red, inner);
    if (rc) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu reduce: launch");
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

// Launch one strided copy over the extents od[nd]. Strides are in elements.
static int gpu_scopy_launch(unsigned long long dptr, unsigned long long sptr,
                            int esize, size_t total, const int64_t *od, int nd,
                            const size_t *ds, const size_t *ss) {
    if (!total) return 0;
    if (total > 0x7fffffff) return -1;
    int ex[6] = {1, 1, 1, 1, 1, 1}, d6[6] = {0}, s6[6] = {0};
    for (int i = 0; i < nd; i++) {
        int k = 6 - nd + i;
        if (ds[i] > 0x7fffffff || ss[i] > 0x7fffffff) return -1;
        ex[k] = (int)od[i];
        d6[k] = (int)ds[i];
        s6[k] = (int)ss[i];
    }
    return og_scopy(esize, dptr, sptr, (int)total, d6, s6, ex);
}

// Bring a small integer tensor (shape/axes/indices) to the host so the CPU can
// read it; these are metadata, so bouncing them is cheap.
static int need_host(OnnxExec *x, OtTensor *t) {
    return t ? ox_ot_host(x, t) : 0;
}

int ox_gp_slice(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->nelem < 1024) return 0;
    OtTensor *starts = ox_map_find(x, n->inputs[1])->t;
    OtTensor *ends = ox_map_find(x, n->inputs[2])->t;
    OtTensor *axes = n->n_inputs > 3 && n->inputs[3][0]
                     ? ox_map_find(x, n->inputs[3])->t : NULL;
    OtTensor *st = n->n_inputs > 4 && n->inputs[4][0]
                   ? ox_map_find(x, n->inputs[4])->t : NULL;
    if (need_host(x, starts) || need_host(x, ends) || need_host(x, axes) ||
        need_host(x, st)) return 0;
    int nd = a->ndim;
    int64_t begin[OX_MAX_DIM] = {0}, stepv[OX_MAX_DIM], count[OX_MAX_DIM];
    for (int i = 0; i < nd; i++) { stepv[i] = 1; count[i] = a->dim[i]; }
    for (size_t i = 0; i < starts->nelem; i++) {
        int64_t ax = axes ? ox_i64_at(axes, i) : (int64_t)i;
        if (ax < 0) ax += nd;
        if (ax < 0 || ax >= nd) return 0;
        int64_t step = st ? ox_i64_at(st, i) : 1;
        if (step <= 0) return 0;                  // negative steps stay on CPU
        int64_t dim = a->dim[ax];
        int64_t s = ox_slice_norm(ox_i64_at(starts, i), dim, step);
        int64_t e = ox_slice_norm(ox_i64_at(ends, i), dim, step);
        int64_t c = e > s ? (e - s + step - 1) / step : 0;
        begin[ax] = s; stepv[ax] = step; count[ax] = c;
    }
    int64_t od[OX_MAX_DIM] = {0};
    for (int i = 0; i < nd; i++) od[i] = count[i];
    size_t as[OX_MAX_DIM], os[OX_MAX_DIM], ss[OX_MAX_DIM];
    ox_strides_of(a->dim, nd, as);
    ox_strides_of(od, nd, os);
    size_t base = 0;
    for (int i = 0; i < nd; i++) {
        base += (size_t)begin[i] * as[i];
        ss[i] = as[i] * (size_t)stepv[i];
    }
    int es = (int)ox_dtype_size(a->dtype);
    if (ox_ot_dev(x, a)) return ox_fail(err, cap, "gpu: cannot upload slice input");
    OtTensor *o = ox_ot_new_dev(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (gpu_scopy_launch(o->dv->ptr, a->dv->ptr + base * (size_t)es, es,
                         o->nelem, od, nd, os, ss)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu slice: launch");
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_split(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->nelem < 1024) return 0;
    int64_t axis = 0;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    OtTensor *sizes = n->n_inputs > 1 && n->inputs[1][0]
                      ? ox_map_find(x, n->inputs[1])->t : NULL;
    if (need_host(x, sizes)) return 0;
    int nout = n->n_outputs;
    size_t outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    int64_t def = 0;
    if (!sizes) {
        int64_t nout_attr = nout;
        ox_attr_i(n, "num_outputs", &nout_attr);
        if (nout_attr && !(a->dim[axis] % nout_attr))
            def = a->dim[axis] / nout_attr;
    }
    size_t as[OX_MAX_DIM];
    ox_strides_of(a->dim, a->ndim, as);
    int es = (int)ox_dtype_size(a->dtype);
    if (ox_ot_dev(x, a)) return ox_fail(err, cap, "gpu: cannot upload split input");
    int64_t off = 0;
    for (int j = 0; j < nout; j++) {
        int64_t part = sizes ? ox_i64_at(sizes, j) : def ? def
                        : (j == nout - 1 ? a->dim[axis] - off : 0);
        if (part < 0) part = a->dim[axis] - off;
        int64_t od[OX_MAX_DIM];
        for (int i = 0; i < a->ndim; i++) od[i] = a->dim[i];
        od[axis] = part;
        size_t os[OX_MAX_DIM];
        ox_strides_of(od, a->ndim, os);
        OtTensor *o = ox_ot_new_dev(a->dtype, a->ndim, od);
        if (!o) return ox_fail(err, cap, "gpu: out of memory");
        if (gpu_scopy_launch(o->dv->ptr,
                             a->dv->ptr + (size_t)off * inner * (size_t)es, es,
                             o->nelem, od, a->ndim, os, as)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "gpu split: launch");
        }
        if (gp_put(x, n->outputs[j], o, err, cap)) return -1;
        off += part;
    }
    return 1;
}

int ox_gp_concat(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    OtTensor *first = ox_map_find(x, n->inputs[0])->t;
    size_t total = 0;
    for (int j = 0; j < n->n_inputs; j++)
        total += ox_map_find(x, n->inputs[j])->t->nelem;
    if (total < 1024) return 0;
    int64_t axis = 0;
    if (!ox_attr_i(n, "axis", &axis)) return 0;
    int nd = first->ndim;
    if (axis < 0) axis += nd;
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd; i++) od[i] = first->dim[i];
    od[axis] = 0;
    for (int j = 0; j < n->n_inputs; j++)
        od[axis] += ox_map_find(x, n->inputs[j])->t->dim[axis];
    size_t os[OX_MAX_DIM];
    ox_strides_of(od, nd, os);
    int es = (int)ox_dtype_size(first->dtype);
    OtTensor *o = ox_ot_new_dev(first->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    size_t off = 0;
    for (int j = 0; j < n->n_inputs; j++) {
        OtTensor *t = ox_map_find(x, n->inputs[j])->t;
        size_t ts[OX_MAX_DIM];
        ox_strides_of(t->dim, nd, ts);
        if (ox_ot_dev(x, t)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "gpu: cannot upload concat input");
        }
        if (gpu_scopy_launch(o->dv->ptr + off * (size_t)es, t->dv->ptr, es,
                             t->nelem, t->dim, nd, os, ts)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "gpu concat: launch");
        }
        off += (size_t)t->dim[axis] * (nd ? os[axis] : 1);
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_pad(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->nelem < 1024) return 0;
    OtTensor *pads = ox_map_find(x, n->inputs[1])->t;
    OtTensor *val = n->n_inputs > 2 && n->inputs[2][0]
                    ? ox_map_find(x, n->inputs[2])->t : NULL;
    const OnnxAttr *mode = onnx_attr(n, "mode");
    if (mode && mode->s && strcmp(mode->s, "constant")) return 0;
    if (need_host(x, pads) || need_host(x, val)) return 0;
    int nd = a->ndim;
    if (pads->nelem != (size_t)(2 * nd)) return 0;
    // A non-zero constant pad value stays on the CPU for now.
    if (val && val->nelem) return 0;
    for (int i = 0; i < nd; i++)
        if (ox_i64_at(pads, i) < 0 || ox_i64_at(pads, nd + i) < 0) return 0;
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd; i++)
        od[i] = a->dim[i] + ox_i64_at(pads, i) + ox_i64_at(pads, nd + i);
    size_t os[OX_MAX_DIM];
    ox_strides_of(od, nd, os);
    int es = (int)ox_dtype_size(a->dtype);
    if (ox_ot_dev(x, a)) return ox_fail(err, cap, "gpu: cannot upload pad input");
    OtTensor *o = ox_ot_new_dev(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    int ex6[6] = {1, 1, 1, 1, 1, 1}, os6[6] = {0};
    for (int i = 0; i < nd; i++) {
        int k = 6 - nd + i;
        ex6[k] = (int)od[i];
        os6[k] = (int)os[i];
    }
    if (og_fill(es, o->dv->ptr, (int)o->nelem, os6, ex6)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu pad: fill");
    }
    size_t base = 0, as[OX_MAX_DIM];
    ox_strides_of(a->dim, nd, as);
    for (int i = 0; i < nd; i++) base += (size_t)ox_i64_at(pads, i) * os[i];
    if (gpu_scopy_launch(o->dv->ptr + base * (size_t)es, a->dv->ptr, es,
                         a->nelem, a->dim, nd, os, as)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu pad: launch");
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_unary(OnnxExec *x, const OnnxNode *n, int kind, float alpha,
                    char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->dtype != ONNX_FLOAT) return 0;
    if (a->nelem > 0x7fffffff) return 0;
    if (ox_ot_dev(x, a)) return ox_fail(err, cap, "gpu: cannot upload input");
    int dt = kind == 3 ? ONNX_BOOL : ONNX_FLOAT;
    OtTensor *o = ox_ot_new_dev(dt, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (og_unary(kind, o->dv->ptr, a->dv->ptr, (int)a->nelem, alpha)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu unary launch: %s", og_last_error());
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_cast(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int64_t to = 0;
    if (!ox_attr_i(n, "to", &to)) return 0;
    int from = a->dtype, t = (int)to;
    if (from == ONNX_UINT8 && t == ONNX_BOOL) return 0;   // tiny, CPU
    int supported =
        (t == ONNX_FLOAT && (from == ONNX_INT32 || from == ONNX_UINT8 ||
                             from == ONNX_INT8 || from == ONNX_BOOL ||
                             from == ONNX_INT64)) ||
        (from == ONNX_FLOAT && (t == ONNX_INT32 || t == ONNX_UINT8 ||
                                t == ONNX_INT8 || t == ONNX_BOOL ||
                                t == ONNX_INT64)) ||
        (from == ONNX_UINT8 && t == ONNX_INT32) ||
        (from == ONNX_INT32 && (t == ONNX_UINT8 || t == ONNX_BOOL));
    if (!supported) return 0;
    if (a->nelem > 0x7fffffff) return 0;
    if (ox_ot_dev(x, a)) {
        if (getenv("OX_GPU_DEBUG"))
            fprintf(stderr, "[ox_gp_cast] in=%s ndim=%d n=%zu host=%d dev=%d dv=%p ptr=%llx err=%s\n",
                    n->inputs[0], a->ndim, a->nelem, a->host_ok, a->dev_ok,
                    (void*)a->dv, a->dv ? a->dv->ptr : 0ull, og_last_error());
        return ox_fail(err, cap, "gpu: cannot upload input");
    }
    OtTensor *o = ox_ot_new_dev(t, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (og_cast(from, t, o->dv->ptr, a->dv->ptr, (int)a->nelem)) {
        if (getenv("OX_GPU_DEBUG"))
            fprintf(stderr, "[ox_gp_cast] launch in=%s from=%d to=%d n=%zu err=%s\n",
                    n->inputs[0], from, t, a->nelem, og_last_error());
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu cast launch");
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

// Shape of a (batched) MatMul: A is [batch,M,K], B is [K,N] or [batch,K,N].
// Returns 0 when the pair is outside what the device kernel handles.
static int mm_shape(const OtTensor *a, const OtTensor *b,
                    int *batch, int *M, int *K, int *N,
                    int *astr, int *bstr, int *ostr) {
    if (a->ndim < 2 || b->ndim < 2 || b->ndim > a->ndim) return 0;
    if (a->ndim > 4) return 0;
    long long ba = 1;
    for (int i = 0; i < a->ndim - 2; i++) {
        if (a->dim[i] <= 0) return 0;
        ba *= a->dim[i];
        if (ba > 65535) return 0;
    }
    long long mm = a->dim[a->ndim - 2], kk = a->dim[a->ndim - 1];
    long long k2 = b->dim[b->ndim - 2], nn = b->dim[b->ndim - 1];
    // The tiled kernels own four output columns per thread, so a partial
    // trailing group would read and write past the row end. Such shapes are
    // rare attention heads (N = 14) and run on the CPU instead.
    if (kk != k2 || mm <= 0 || nn <= 0 || kk <= 0 || mm > 65535 ||
        (nn & 3)) return 0;
    long long bb = 1;
    for (int i = 0; i < b->ndim - 2; i++) bb *= b->dim[i];
    if (b->ndim > 2 && bb != ba) return 0;
    if (mm * kk > 0x7fffffffLL || mm * nn > 0x7fffffffLL ||
        kk * nn > 0x7fffffffLL) return 0;
    *batch = (int)ba;
    *M = (int)mm; *K = (int)kk; *N = (int)nn;
    *astr = (int)(mm * kk);
    *bstr = b->ndim > 2 ? (int)(kk * nn) : 0;
    *ostr = (int)(mm * nn);
    return 1;
}

int ox_gp_matmul(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const BackendOps *bo = backend_ops_find("cuda");
    if (!bo || !bo->is_device) return 0;
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    if (a->dtype != ONNX_FLOAT || b->dtype != ONNX_FLOAT) return 0;
    int batch, M, K, N, as, bs, os;
    if (!mm_shape(a, b, &batch, &M, &K, &N, &as, &bs, &os)) return 0;
    if (getenv("OX_GPU_DEBUG"))
        fprintf(stderr, "[mmf32] %s M=%d K=%d N=%d b=%d\n", n->name, M, K, N, batch);
    if (ox_ot_dev(x, a) || ox_ot_dev(x, b)) return ox_fail(err, cap, "gpu: cannot upload inputs");
    int nd = a->ndim;
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd - 2; i++) od[i] = a->dim[i];
    od[nd - 2] = M;
    od[nd - 1] = N;
    OtTensor *o = ox_ot_new_dev(ONNX_FLOAT, nd, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (bo->matmul_batched_dev(o->dv->ptr, a->dv->ptr, b->dv->ptr,
                               M, K, N, batch, as, bs, os)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu matmul launch: %s", og_last_error());
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_matmulinteger(OnnxExec *x, const OnnxNode *n,
                            char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    if ((a->dtype != ONNX_UINT8 && a->dtype != ONNX_INT8) ||
        (b->dtype != ONNX_UINT8 && b->dtype != ONNX_INT8)) return 0;
    int batch, M, K, N, as, bs, os;
    if (!mm_shape(a, b, &batch, &M, &K, &N, &as, &bs, &os)) return 0;
    OtTensor *azp = n->n_inputs > 2 && n->inputs[2][0]
                    ? ox_map_find(x, n->inputs[2])->t : NULL;
    OtTensor *bzp = n->n_inputs > 3 && n->inputs[3][0]
                    ? ox_map_find(x, n->inputs[3])->t : NULL;
    if (azp && azp->nelem > 1) return 0;          // per-row A zero point: CPU
    int per_col = bzp && bzp->nelem > 1;
    if (bzp && (size_t)bzp->nelem != (size_t)N && bzp->nelem > 1) return 0;
    if (per_col && bzp->dtype != ONNX_UINT8) return 0;   // kernel reads u8
    int azero = 0, bzero = 0;
    unsigned long long bzdev = 0, azdev = 0;
    int azp_remote = 0;
    if (azp && azp->nelem) {
        // DynamicQuantizeLinear leaves the A zero point on the device only:
        // hand the kernel the pointer instead of downloading one byte, which
        // would drain the whole queued pipeline.
        if (azp->dtype == ONNX_UINT8 && azp->nelem == 1 && azp->dev_ok &&
            !azp->host_ok)
            azp_remote = 1;
        else {
            if (ox_ot_host(x, azp))
                return ox_fail(err, cap, "gpu: cannot read A zero point");
            azero = ox_zp_at(azp, 0);
        }
    }
    if (bzp && bzp->nelem) {
        if (ox_ot_host(x, bzp) || ox_ot_dev(x, bzp)) return ox_fail(err, cap, "gpu: cannot upload B zero points");
        if (per_col) bzdev = bzp->dv->ptr;
        else bzero = ox_zp_at(bzp, 0);
    }
    if (getenv("OX_GPU_DEBUG") && (!a->dev_ok || !b->dev_ok))
        fprintf(stderr, "[gp_mmi] %s upload a=%zu b=%zu (a_dev=%d b_dev=%d)\n",
                n->name, a->nelem, b->nelem, a->dev_ok, b->dev_ok);
    if (ox_ot_dev(x, a) || ox_ot_dev(x, b)) return ox_fail(err, cap, "gpu: cannot upload inputs");
    // u8 x u8 with contiguous rows: hoist the zero-point sums out of the
    // inner loop. Weights are constant, so their column sums are cached.
    int fast = a->dtype == ONNX_UINT8 && b->dtype == ONNX_UINT8 &&
               !(K & 3) && !(as & 3) && !bs;
    if (azp_remote && !fast) {
        // Only the sums kernel reads the zero point from the card; the generic
        // kernels take it as a scalar parameter.
        if (ox_ot_host(x, azp)) return ox_fail(err, cap, "gpu: cannot read A zero point");
        azero = ox_zp_at(azp, 0);
        azp_remote = 0;
    }
    if (azp_remote) azdev = azp->dv->ptr;
    // Narrow outputs leave too few column blocks to fill two SMs, so the
    // tile trades columns for rows there; wide ones prefer four columns per
    // thread because the vector weight loads keep the loop issue-bound free.
    // The four-column tile loads B four bytes at a time, which needs a weight
    // row stride that is a multiple of four, hence the N&3 fallback.
    int sp_cols = (N & 3) ? 2 : 4;
    int sp_rows = sp_cols == 2 ? 8 : 4;
    if (getenv("OX_ROWSPT")) sp_rows = atoi(getenv("OX_ROWSPT"));
    if (getenv("OX_COLSPT")) sp_cols = atoi(getenv("OX_COLSPT"));
    if (sp_cols == 4 && (N & 3)) { sp_cols = 2; sp_rows = 8; }
    unsigned long long sa = 0, sb = 0;
    if (fast) {
        if (og_dev_alloc((size_t)batch * M * 4, &sa) ||
            og_rowsum_u8(sa, a->dv->ptr, M, K, batch, as) ||
            og_colsum_get(b->dv->ptr, K, N, bs, &sb)) {
            if (sa) og_dev_free(sa, (size_t)batch * M * 4);
            sa = sb = 0;
            fast = 0;
        }
    }
    int nd = a->ndim;
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd - 2; i++) od[i] = a->dim[i];
    od[nd - 2] = M;
    od[nd - 1] = N;
    struct timespec t0, t1, t2;
    if (getenv("OX_MMI_TIME")) clock_gettime(CLOCK_MONOTONIC, &t0);
    OtTensor *o = ox_ot_new_dev(ONNX_INT32, nd, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (getenv("OX_MMI_TIME")) clock_gettime(CLOCK_MONOTONIC, &t1);
    if (getenv("OX_GPU_DEBUG"))
        fprintf(stderr, "[mmi2] %s M=%d K=%d N=%d b=%d as=%d bs=%d os=%d "
                "azp=%d bsc=%d per_col=%d\n", n->name, M, K, N, batch, as, bs,
                os, azero, bzero, per_col);
    int rc = fast
        ? og_mm_i8_sums(o->dv->ptr, a->dv->ptr, b->dv->ptr, bzdev, azdev,
                        sa, sb,
                        M, K, N, batch, as, bs, os, azero, bzero, per_col,
                        sp_rows, sp_cols)
        : og_mm_i8(o->dv->ptr, a->dv->ptr, b->dv->ptr, bzdev,
                   M, K, N, batch, as, bs, os, azero, bzero, per_col,
                   a->dtype == ONNX_UINT8, b->dtype == ONNX_UINT8);
    if (fast) og_dev_free(sa, (size_t)batch * M * 4);
    if (rc) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu matmulinteger launch: %s", og_last_error());
    }
    if (getenv("OX_MMI_TIME")) {
        og_sync();
        clock_gettime(CLOCK_MONOTONIC, &t2);
        double d0 = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        double d1 = (t2.tv_sec - t1.tv_sec) + (t2.tv_nsec - t1.tv_nsec) / 1e9;
        fprintf(stderr, "[mmi] %-32s M=%d K=%d N=%d b=%d alloc %.3f launch %.3f ms\n",
                n->name, M, K, N, batch, d0 * 1e3, d1 * 1e3);
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_dynquant(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->dtype != ONNX_FLOAT || a->nelem == 0 || a->nelem > 0x7fffffff)
        return 0;
    if (ox_ot_dev(x, a)) return ox_fail(err, cap, "gpu: cannot upload input");
    OtTensor *oy = ox_ot_new_dev(ONNX_UINT8, a->ndim, a->dim);
    int64_t one[1] = {1};
    OtTensor *os = ox_ot_new_dev(ONNX_FLOAT, 1, one);
    OtTensor *oz = ox_ot_new_dev(ONNX_UINT8, 1, one);
    if (!oy || !os || !oz) {
        ox_ot_release(oy); ox_ot_release(os); ox_ot_release(oz);
        return ox_fail(err, cap, "gpu: out of memory");
    }
    if (og_dynquant(oy->dv->ptr, os->dv->ptr, oz->dv->ptr, a->dv->ptr,
                    (int)a->nelem)) {
        ox_ot_release(oy); ox_ot_release(os); ox_ot_release(oz);
        return ox_fail(err, cap, "gpu dynquant launch: %s", og_last_error());
    }
    if (gp_put(x, n->outputs[0], oy, err, cap) ||
        gp_put(x, n->outputs[1], os, err, cap) ||
        gp_put(x, n->outputs[2], oz, err, cap))
        return -1;
    return 1;
}

int ox_gp_transpose(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int nd = a->ndim;
    size_t es = ox_dtype_size(a->dtype);
    if (nd < 1 || nd > 6 || (es != 1 && es != 2 && es != 4 && es != 8)) return 0;
    int perm[OX_MAX_DIM];
    const OnnxAttr *pa = onnx_attr(n, "perm");
    for (int i = 0; i < nd; i++)
        perm[i] = pa && i < (int)pa->n_ints ? (int)pa->ints[i] : nd - 1 - i;
    int64_t od[OX_MAX_DIM] = {0};
    for (int i = 0; i < nd; i++) od[i] = a->dim[perm[i]];
    size_t as[OX_MAX_DIM];
    ox_strides_of(a->dim, nd, as);
    int nlead = nd - 1;
    int pd[6] = {1, 1, 1, 1, 1, 1}, ss[6] = {0};
    int rows = 1;
    for (int i = 0; i < nlead; i++) {
        int k = 6 - nlead + i;
        pd[k] = (int)od[i];
        ss[k] = (int)as[perm[i]];
        rows *= (int)od[i];
    }
    int cols = (int)od[nd - 1];
    int slast = (int)as[perm[nd - 1]];
    int colblocks = (cols + 255) / 256;
    if (ox_ot_dev(x, a)) return ox_fail(err, cap, "gpu: cannot upload input");
    OtTensor *o = ox_ot_new_dev(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (og_transpose(o->dv->ptr, a->dv->ptr, rows, cols, colblocks, slast,
                     pd, ss, nd, (int)es)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu transpose launch: %s", og_last_error());
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

// Gather along one axis. The index tensor of any rank maps to a contiguous
// (outer, K, inner) block in the output, so one flat kernel covers scalar,
// 1-D and higher-rank indices alike.
int ox_gp_gather(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    if (n->n_inputs < 2 || !n->inputs[1][0]) return 0;
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    OtTensor *ix = ox_map_find(x, n->inputs[1])->t;
    if (a->ndim < 1 || a->ndim > OX_MAX_DIM) return 0;
    if (ix->dtype != ONNX_INT32 && ix->dtype != ONNX_INT64) return 0;
    size_t es = ox_dtype_size(a->dtype);
    if (es != 1 && es != 2 && es != 4 && es != 8) return 0;
    int64_t axis = 0;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return 0;
    int64_t outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= a->dim[i];
    int64_t K = ix->nelem;
    if (K <= 0 || outer <= 0 || inner <= 0) return 0;
    int64_t total = outer * K * inner;
    if (total <= 0 || total > 0x7fffffffLL) return 0;
    // Output shape: data[:axis] + indices.shape + data[axis+1:]. A scalar
    // index removes the axis entirely.
    int64_t od[OX_MAX_DIM] = {0};
    int nd = 0;
    for (int i = 0; i < axis; i++) od[nd++] = a->dim[i];
    for (int i = 0; i < ix->ndim; i++) od[nd++] = ix->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) od[nd++] = a->dim[i];
    if (nd > OX_MAX_DIM) return 0;
    if (ox_ot_dev(x, a) || ox_ot_dev(x, ix))
        return ox_fail(err, cap, "gpu: cannot upload gather inputs");
    OtTensor *o = ox_ot_new_dev(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (og_gather(o->dv->ptr, a->dv->ptr, ix->dv->ptr, (int)outer,
                  (int)a->dim[axis], (int)inner, (int)K, (int)total,
                  (int)es, ix->dtype == ONNX_INT64)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu gather launch");
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_conv(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const BackendOps *bo = backend_ops_find("cuda");
    if (!bo || !bo->is_device) return 0;
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    OtTensor *w = ox_map_find(x, n->inputs[1])->t;
    if (a->dtype != ONNX_FLOAT || w->dtype != ONNX_FLOAT) return 0;
    if (a->ndim != 3 || w->ndim != 3) return 0;
    int64_t N = a->dim[0], C = a->dim[1], L = a->dim[2];
    int64_t M = w->dim[0], Cg = w->dim[1], K = w->dim[2];
    int64_t group = 1, stride = 1, dil = 1, pad = 0;
    ox_attr_i(n, "group", &group);
    const OnnxAttr *st = onnx_attr(n, "strides");
    if (st && st->n_ints) stride = st->ints[0];
    const OnnxAttr *dl = onnx_attr(n, "dilations");
    if (dl && dl->n_ints) dil = dl->ints[0];
    const OnnxAttr *pd = onnx_attr(n, "pads");
    if (pd && pd->n_ints) {
        if (pd->n_ints > 1 && pd->ints[0] != pd->ints[1]) return 0;
        pad = pd->ints[0];
    }
    if (C != Cg * group || group <= 0) return 0;
    int64_t Lout = (L + 2 * pad - dil * (K - 1) - 1) / stride + 1;
    if (Lout <= 0) return 0;
    if (N * M * Lout > 0x3fffffff) return 0;
    OtTensor *bias = n->n_inputs > 2 && n->inputs[2][0]
                     ? ox_map_find(x, n->inputs[2])->t : NULL;
    if (ox_ot_dev(x, a) || ox_ot_dev(x, w)) return ox_fail(err, cap, "gpu: cannot upload conv inputs");
    unsigned long long biasdev = 0;
    if (bias && bias->nelem) {
        if (ox_ot_dev(x, bias)) return ox_fail(err, cap, "gpu: cannot upload bias");
        biasdev = bias->dv->ptr;
    }
    // A plain Conv1d is a matrix product once the input is expanded to
    // [C*K, Lout]: the weight is already [M, C*K], and the tuned f32 GEMM
    // reaches ~50 G MAC/s where the direct kernel is memory-bound at ~7.
    // Depthwise/grouped convs and short outputs keep the direct kernel.
    if (group == 1 && N == 1 && (Lout & 3) == 0 && Cg * K >= 32 && M >= 8 &&
        Cg * K <= 0x7fffffff / 1024) {
        int64_t tile = Lout < 1024 ? Lout : 1024;
        int64_t cd[2] = { Cg * K, tile };
        int64_t td[3] = { 1, M, tile };
        OtTensor *col = ox_ot_new_dev(ONNX_FLOAT, 2, cd);
        OtTensor *tmp = col ? ox_ot_new_dev(ONNX_FLOAT, 3, td) : NULL;
        if (col && tmp) {
            int64_t od2[3] = { 1, M, Lout };
            OtTensor *o = ox_ot_new_dev(ONNX_FLOAT, 3, od2);
            int ok = o != NULL;
            for (int64_t c0 = 0; ok && c0 < Lout; c0 += tile) {
                int64_t tw = Lout - c0 < tile ? Lout - c0 : tile;
                if (og_conv_col(col->dv->ptr, a->dv->ptr, (int)L, (int)tw,
                                (int)K, (int)C, (int)stride, (int)dil,
                                (int)pad, (int)c0) ||
                    bo->matmul_batched_dev(tmp->dv->ptr, w->dv->ptr,
                                           col->dv->ptr,
                                           (int)M, (int)(Cg * K), (int)tw, 1,
                                           (int)(M * Cg * K), 0,
                                           (int)(M * tw))) {
                    ok = 0;
                    break;
                }
                // The GEMM writes dense [M, tw] rows; scatter them into the
                // full [M, Lout] output at this tile's column offset.
                int64_t dims[2] = { M, tw };
                size_t ds[2] = { (size_t)Lout, 1 }, ss[2] = { (size_t)tw, 1 };
                if (gpu_scopy_launch(o->dv->ptr + (unsigned long long)c0 * 4,
                                     tmp->dv->ptr, 4, (size_t)(M * tw), dims,
                                     2, ds, ss)) {
                    ok = 0;
                }
            }
            if (ok && biasdev && o->nelem &&
                og_bias_col(o->dv->ptr, biasdev, (int)Lout,
                            (int)(M * Lout))) {
                ok = 0;
            }
            ox_ot_release(col);
            ox_ot_release(tmp);
            if (ok) return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
            if (o) ox_ot_release(o);
        } else {
            if (col) ox_ot_release(col);
            if (tmp) ox_ot_release(tmp);
        }
    }
    int64_t od[3] = {N, M, Lout};
    OtTensor *o = ox_ot_new_dev(ONNX_FLOAT, 3, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (og_conv1d(o->dv->ptr, a->dv->ptr, w->dv->ptr, biasdev, bias != NULL,
                  (int)N, (int)C, (int)L, (int)M, (int)Lout, (int)K,
                  (int)Cg, (int)group, (int)stride, (int)dil, (int)pad)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu conv launch");
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_convt(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    OtTensor *w = ox_map_find(x, n->inputs[1])->t;
    if (a->dtype != ONNX_FLOAT || w->dtype != ONNX_FLOAT) return 0;
    if (a->ndim != 3 || w->ndim != 3) return 0;
    int64_t N = a->dim[0], Cin = a->dim[1], L = a->dim[2];
    int64_t Cg = w->dim[0], mg = w->dim[1], K = w->dim[2];
    int64_t group = 1, stride = 1, dil = 1, pad = 0, opad = 0;
    ox_attr_i(n, "group", &group);
    const OnnxAttr *st = onnx_attr(n, "strides");
    if (st && st->n_ints) stride = st->ints[0];
    const OnnxAttr *dl = onnx_attr(n, "dilations");
    if (dl && dl->n_ints) dil = dl->ints[0];
    const OnnxAttr *pd = onnx_attr(n, "pads");
    if (pd && pd->n_ints) {
        if (pd->n_ints > 1 && pd->ints[0] != pd->ints[1]) return 0;
        pad = pd->ints[0];
    }
    const OnnxAttr *op = onnx_attr(n, "output_padding");
    if (op && op->n_ints) opad = op->ints[0];
    if (Cin != Cg * group || group <= 0 || stride <= 0 || dil <= 0) return 0;
    int64_t M = mg * group;
    int64_t Lout = (L - 1) * stride - 2 * pad + dil * (K - 1) + opad + 1;
    if (Lout <= 0) return 0;
    if (N * M * Lout > 0x3fffffff) return 0;
    OtTensor *bias = n->n_inputs > 2 && n->inputs[2][0]
                     ? ox_map_find(x, n->inputs[2])->t : NULL;
    if (ox_ot_dev(x, a) || ox_ot_dev(x, w))
        return ox_fail(err, cap, "gpu: cannot upload convtranspose inputs");
    unsigned long long biasdev = 0;
    if (bias && bias->nelem) {
        if (ox_ot_dev(x, bias)) return ox_fail(err, cap, "gpu: cannot upload bias");
        biasdev = bias->dv->ptr;
    }
    int64_t od[3] = {N, M, Lout};
    OtTensor *o = ox_ot_new_dev(ONNX_FLOAT, 3, od);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (og_convt1d(o->dv->ptr, a->dv->ptr, w->dv->ptr, biasdev, biasdev != 0,
                   (int)N, (int)Cin, (int)L, (int)Cg, (int)mg, (int)M,
                   (int)Lout, (int)K, (int)group, (int)stride, (int)dil,
                   (int)pad)) {
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu convtranspose launch: %s", og_last_error());
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

// LayerNormalization over the trailing axis block. The kernel normalises a
// contiguous `cols` run per row and applies gamma/beta elementwise, so only
// the common shapes stay on the card: gamma/beta either absent or one value
// per column. A scalar gamma would need a broadcast form and runs on the CPU.
int ox_gp_layernorm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const BackendOps *bo = backend_ops_find("cuda");
    if (!bo || !bo->is_device) return 0;
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->dtype != ONNX_FLOAT || a->ndim < 1) return 0;
    int64_t axis = -1;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return 0;
    size_t outer = 1, cols = 1;
    for (int i = 0; i < (int)axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis; i < a->ndim; i++) cols *= (size_t)a->dim[i];
    if (!outer || !cols || outer > 0x7fffffff || cols > 0x7fffffff) return 0;
    double eps = 1e-5;
    const OnnxAttr *ea = onnx_attr(n, "epsilon");
    if (ea) eps = ea->f;
    OtTensor *g = n->n_inputs > 1 && n->inputs[1][0]
                  ? ox_map_find(x, n->inputs[1])->t : NULL;
    OtTensor *b = n->n_inputs > 2 && n->inputs[2][0]
                  ? ox_map_find(x, n->inputs[2])->t : NULL;
    if (g && (g->dtype != ONNX_FLOAT || g->nelem != cols)) return 0;
    if (b && (b->dtype != ONNX_FLOAT || b->nelem != cols)) return 0;
    if (ox_ot_dev(x, a)) return ox_fail(err, cap, "gpu: cannot upload input");
    if (g && ox_ot_dev(x, g)) return ox_fail(err, cap, "gpu: cannot upload scale");
    if (b && ox_ot_dev(x, b)) return ox_fail(err, cap, "gpu: cannot upload bias");
    OtTensor *o = ox_ot_new_dev(ONNX_FLOAT, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (bo->layernorm_dev(o->dv->ptr, a->dv->ptr,
                          g ? g->dv->ptr : 0, b ? b->dv->ptr : 0,
                          (int)outer, (int)cols, (float)eps, g != NULL, b != NULL)) {
        if (getenv("OX_GPU_DEBUG"))
            fprintf(stderr, "[ox_gp_layernorm] rows=%zu cols=%zu err=%s\n",
                    outer, cols, og_last_error());
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu layernorm launch: %s", og_last_error());
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

int ox_gp_softmax(OnnxExec *x, const OnnxNode *n, int islog,
                      char *err, size_t cap) {
    const BackendOps *bo = backend_ops_find("cuda");
    if (!bo || !bo->is_device) return 0;
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    if (a->dtype != ONNX_FLOAT || a->ndim < 1) return 0;
    int64_t axis = -1;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    if (axis != a->ndim - 1) return 0;
    int rows = 1;
    for (int i = 0; i < a->ndim - 1; i++) rows *= (int)a->dim[i];
    int cols = (int)a->dim[a->ndim - 1];
    if (rows <= 0 || cols <= 0 || rows > 0x7fffffff) return 0;
    if (ox_ot_dev(x, a)) return ox_fail(err, cap, "gpu: cannot upload input");
    OtTensor *o = ox_ot_new_dev(ONNX_FLOAT, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "gpu: out of memory");
    if (bo->softmax_dev(islog, o->dv->ptr, a->dv->ptr, rows, cols)) {
        if (getenv("OX_GPU_DEBUG"))
            fprintf(stderr, "[ox_gp_softmax] rows=%d cols=%d ndim=%d err=%s\n",
                    rows, cols, a->ndim, og_last_error());
        ox_ot_release(o);
        return ox_fail(err, cap, "gpu softmax launch: %s", og_last_error());
    }
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

// Metadata-only ops keep the device buffer instead of round-tripping it.
int ox_gp_view(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const char *op = n->op_type;
    OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    // A host copy may exist because an earlier CPU-only op had to read this
    // tensor; the device buffer is still current, so keep the chain on the
    // card instead of bouncing the whole tensor through the host again.
    if (!a->dev_ok) return 0;
    int64_t od[OX_MAX_DIM];
    int nd;
    if (!strcmp(op, "Reshape")) {
        OtTensor *s = ox_map_find(x, n->inputs[1])->t;
        if (s->nelem > OX_MAX_DIM) return 0;
        int64_t allowzero64 = 0;
        ox_attr_i(n, "allowzero", &allowzero64);
        size_t known = 1;
        int infer = -1;
        for (size_t i = 0; i < s->nelem; i++) {
            int64_t v = ox_i64_at(s, i);
            if (v == 0 && !allowzero64) {
                size_t src = i < (size_t)a->ndim ? i : (size_t)a->ndim - 1;
                v = a->dim[src];
            }
            if (v == -1) { infer = (int)i; v = 1; }
            od[i] = v;
            known *= (size_t)v;
        }
        if (infer >= 0) {
            if (!known) return 0;
            od[infer] = (int64_t)(a->nelem / known);
        }
        nd = (int)s->nelem;
    } else if (!strcmp(op, "Unsqueeze")) {
        OtTensor *axes = ox_map_find(x, n->inputs[1])->t;
        nd = a->ndim + (int)axes->nelem;
        if (nd > OX_MAX_DIM) return 0;
        int insert[OX_MAX_DIM] = {0};
        for (size_t i = 0; i < axes->nelem; i++) {
            int64_t ax = ox_i64_at(axes, i);
            if (ax < 0) ax += nd;
            if (ax < 0 || ax >= nd) return 0;
            insert[ax] = 1;
        }
        int j = 0;
        for (int i = 0; i < nd; i++) od[i] = insert[i] ? 1 : a->dim[j++];
    } else {
        OtTensor *axes = n->n_inputs > 1 && n->inputs[1][0]
                         ? ox_map_find(x, n->inputs[1])->t : NULL;
        int keep[OX_MAX_DIM];
        for (int i = 0; i < a->ndim; i++) keep[i] = 1;
        if (axes) {
            for (size_t i = 0; i < axes->nelem; i++) {
                int64_t ax = ox_i64_at(axes, i);
                if (ax < 0) ax += a->ndim;
                keep[ax] = 0;
            }
        } else {
            for (int i = 0; i < a->ndim; i++) if (a->dim[i] == 1) keep[i] = 0;
        }
        nd = 0;
        for (int i = 0; i < a->ndim; i++) if (keep[i]) od[nd++] = a->dim[i];
    }
    size_t total = 1;
    for (int i = 0; i < nd; i++) total *= (size_t)od[i];
    if (total != a->nelem) return 0;
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    ox_ot_view_dev(o, a);
    return gp_put(x, n->outputs[0], o, err, cap) ? -1 : 1;
}

