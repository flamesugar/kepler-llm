// test_onnx_exec — native executor on hand-built graphs, no fixtures and no
// onnxruntime. Guards the operator semantics that the real models rely on;
// in particular Concat over a trailing axis must interleave rows, not append.
#include "onnx.h"
#include "onnx_exec.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

typedef struct { uint8_t *p; size_t n, cap; } Buf;

static int grow(Buf *b, size_t add) {
    if (b->n + add <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < b->n + add) cap *= 2;
    uint8_t *np = realloc(b->p, cap);
    if (!np) return -1;
    b->p = np; b->cap = cap;
    return 0;
}
static int put(Buf *b, const void *p, size_t n) {
    if (grow(b, n)) return -1;
    memcpy(b->p + b->n, p, n);
    b->n += n;
    return 0;
}
static int varint(Buf *b, uint64_t v) {
    uint8_t tmp[10]; int n = 0;
    do { tmp[n] = (uint8_t)(v & 0x7f); v >>= 7; if (v) tmp[n] |= 0x80; n++; } while (v);
    return put(b, tmp, (size_t)n);
}
static int tag(Buf *b, uint32_t f, uint32_t w) { return varint(b, ((uint64_t)f << 3) | w); }
static int fld_varint(Buf *b, uint32_t f, uint64_t v) { return tag(b, f, 0) || varint(b, v); }
static int fld_bytes(Buf *b, uint32_t f, const void *p, size_t n) {
    return tag(b, f, 2) || varint(b, n) || put(b, p, n);
}
static int fld_str(Buf *b, uint32_t f, const char *s) { return fld_bytes(b, f, s, strlen(s)); }
static int fld_msg(Buf *b, uint32_t f, const Buf *m) { return fld_bytes(b, f, m->p, m->n); }

// ---- tensor / value_info builders ----------------------------------------

typedef struct { int64_t d[8]; int n; } Shape;

static Buf tensor_proto(const char *name, int elem, const Shape *s,
                        const void *raw, size_t bytes) {
    Buf t = {0}, dims = {0};
    for (int i = 0; i < s->n; i++) varint(&dims, (uint64_t)s->d[i]);
    fld_bytes(&t, 1, dims.p, dims.n);
    fld_varint(&t, 2, (uint64_t)elem);
    fld_str(&t, 8, name);
    fld_bytes(&t, 9, raw, bytes);
    free(dims.p);
    return t;
}

static Buf value_info(const char *name, int elem, const Shape *s) {
    Buf v = {0}, shape = {0}, tt = {0}, tp = {0};
    for (int i = 0; i < s->n; i++) {
        Buf dim = {0};
        fld_varint(&dim, 1, (uint64_t)s->d[i]);
        fld_msg(&shape, 1, &dim);
        free(dim.p);
    }
    fld_varint(&tt, 1, (uint64_t)elem);
    fld_msg(&tt, 2, &shape);
    fld_msg(&tp, 1, &tt);
    fld_str(&v, 1, name);
    fld_msg(&v, 2, &tp);
    free(shape.p); free(tt.p); free(tp.p);
    return v;
}

// A node with one int attribute.
static Buf node_int_attr(const char *op, const char *in0, const char *in1,
                         const char *out, const char *an, int64_t av) {
    Buf n = {0}, attr = {0};
    fld_str(&n, 1, in0);
    if (in1 && *in1) fld_str(&n, 1, in1);
    fld_str(&n, 2, out);
    fld_str(&n, 3, "n");
    fld_str(&n, 4, op);
    if (an) {
        fld_str(&attr, 1, an);
        fld_varint(&attr, 3, (uint64_t)av);
        fld_varint(&attr, 20, 2);          // AttributeType.INT
        fld_msg(&n, 5, &attr);
    }
    free(attr.p);
    return n;
}

// Conv1d fixture node: pads [2,2] and dilations [2].
static Buf node_conv(const char *const *in, int nin, const char *out) {
    Buf n = {0}, a1 = {0}, a2 = {0};
    for (int i = 0; i < nin; i++) fld_str(&n, 1, in[i]);
    fld_str(&n, 2, out);
    fld_str(&n, 3, "n");
    fld_str(&n, 4, "Conv");
    fld_str(&a1, 1, "pads");
    fld_varint(&a1, 8, 2);
    fld_varint(&a1, 8, 2);
    fld_varint(&a1, 20, 7);
    fld_msg(&n, 5, &a1);
    fld_str(&a2, 1, "dilations");
    fld_varint(&a2, 8, 2);
    fld_varint(&a2, 20, 7);
    fld_msg(&n, 5, &a2);
    free(a1.p); free(a2.p);
    return n;
}

// A node with several string inputs and no attributes.
static Buf node_ins(const char *op, const char *const *in, int nin, const char *out) {
    Buf n = {0};
    for (int i = 0; i < nin; i++) fld_str(&n, 1, in[i]);
    fld_str(&n, 2, out);
    fld_str(&n, 3, "n");
    fld_str(&n, 4, op);
    return n;
}

// A node with one ints attribute (axes as in older opsets).
static Buf node_ints_attr(const char *op, const char *in, const char *out,
                          const char *an, const int64_t *vals, int nv) {
    Buf n = {0}, a = {0};
    fld_str(&n, 1, in);
    fld_str(&n, 2, out);
    fld_str(&n, 3, "n");
    fld_str(&n, 4, op);
    fld_str(&a, 1, an);
    for (int i = 0; i < nv; i++) fld_varint(&a, 8, (uint64_t)vals[i]);
    fld_varint(&a, 20, 7);                 // AttributeType.INTS
    fld_msg(&n, 5, &a);
    free(a.p);
    return n;
}

static char *write_tmp(const void *p, size_t n) {
    char *path = strdup("/tmp/kepler-ox-XXXXXX");
    if (!path) return NULL;
    int fd = mkstemp(path);
    if (fd < 0) { free(path); return NULL; }
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, (const uint8_t *)p + off, n - off);
        if (w <= 0) { close(fd); unlink(path); free(path); return NULL; }
        off += (size_t)w;
    }
    close(fd);
    return path;
}

// Graph:  a[1,2,2], b[1,2,2] --Concat(axis=-1)--> c[1,2,4]
//         c --Reshape([2,4])--> r[2,4] --MatMul(w[4,1])--> m[2,1]
// The trailing-axis Concat must interleave per row: c = [[1,2,5,6],[3,4,7,8]].
// ---- MatMulInteger fixture -------------------------------------------------
// uint8 A (scalar zero point) times uint8 B (per-column zero points), with N
// wide enough to exercise both the SIMD body and the scalar tail.
#define MI_M 5
#define MI_K 7
#define MI_N 20
static uint8_t mi_a[MI_M][MI_K], mi_b[MI_K][MI_N], mi_bzp[MI_N], mi_azp = 3;

// Conv1d fixture: [1,2,16] * [3,2,3] with pad 2, dilation 2 -> [1,3,16].
// Lout is a multiple of four, so the GPU im2col+GEMM path is exercised.
static float cv_a[32];
static const float cv_w[18] = { 0.1f, 0.2f, 0.3f, -0.4f, 0.5f, -0.6f,
                                0.7f, -0.8f, 0.9f, 0.15f, -0.25f, 0.35f,
                                -0.45f, 0.55f, -0.65f, 0.75f, -0.85f, 0.95f };
static const float cv_b[3] = { 0.11f, -0.22f, 0.33f };

// ReduceMean with axes as an ATTRIBUTE (the older-opsets form that the
// utrobinmv VITS export uses inside its layer norms) and integer Pow on a
// shape tensor. Reducing every axis by mistake turns rm_out[1,2,1] into a
// scalar, which is how that export first came out silent.
static float rm_a[6] = { 1, 2, 3, 4, 5, 6 };
static int64_t pw_b[2] = { 3, 4 };
static int64_t pw_e[1] = { 2 };

static void mi_fill(void) {
    for (int i = 0; i < MI_M; i++)
        for (int k = 0; k < MI_K; k++) mi_a[i][k] = (uint8_t)((i * 37 + k * 53 + 11) % 256);
    for (int k = 0; k < MI_K; k++)
        for (int j = 0; j < MI_N; j++) mi_b[k][j] = (uint8_t)((k * 29 + j * 47 + 7) % 256);
    for (int j = 0; j < MI_N; j++) mi_bzp[j] = (uint8_t)((j * 13 + 2) % 64);
    for (int i = 0; i < 32; i++) cv_a[i] = (float)((i * 7 + 3) % 19 - 9) / 10.0f;
}

static Buf build_model(void) {
    Shape sa = {{1, 2, 2}, 3}, sw = {{4, 1}, 2};
    Shape sshape = {{2}, 1}, sm = {{2, 1}, 2};
    Shape sa2 = {{MI_M, MI_K}, 2}, sb2 = {{MI_K, MI_N}, 2};
    Shape sbz = {{MI_N}, 1}, saz = {{1}, 1}, smi = {{MI_M, MI_N}, 2};
    Shape se = {{0, 3}, 2}, seo = {{3, 0}, 2}, sc = {{2, 3}, 2};
    Shape saxs = {{1}, 1};
    Shape scum = {{2, 3}, 2};
    Shape scv = {{1, 2, 16}, 3}, swv = {{3, 2, 3}, 3}, sbv = {{3}, 1};
    Shape soutv = {{1, 3, 16}, 3};
    Shape srm = {{1, 2, 3}, 3}, srmo = {{1, 2, 1}, 3};
    Shape spb = {{1}, 1}, spc = {{2}, 1}, spo = {{2}, 1};
    float w[4] = { 1.0f, 10.0f, 100.0f, 1000.0f };
    int64_t shape_r[2] = { 2, 4 };
    int32_t cum_axis = -1;

    Buf shape_t = tensor_proto("shape_r", ONNX_INT64, &sshape, shape_r, sizeof shape_r);
    Buf w_t = tensor_proto("w", ONNX_FLOAT, &sw, w, sizeof w);
    Buf miw_t = tensor_proto("miw", ONNX_UINT8, &sb2, mi_b, sizeof mi_b);
    Buf mibz_t = tensor_proto("mibz", ONNX_UINT8, &sbz, mi_bzp, sizeof mi_bzp);
    Buf miaz_t = tensor_proto("miaz", ONNX_UINT8, &saz, &mi_azp, 1);
    Buf cum_ax_t = tensor_proto("cum_axis", ONNX_INT32, &saxs, &cum_axis, sizeof cum_axis);
    Buf cvw_t = tensor_proto("cvw", ONNX_FLOAT, &swv, cv_w, sizeof cv_w);
    Buf cvb_t = tensor_proto("cvb", ONNX_FLOAT, &sbv, cv_b, sizeof cv_b);
    Buf pwe_t = tensor_proto("pwe", ONNX_INT64, &spb, pw_e, sizeof pw_e);
    Buf in_a = value_info("a", ONNX_FLOAT, &sa);
    Buf in_b = value_info("b", ONNX_FLOAT, &sa);
    Buf in_mia = value_info("mia", ONNX_UINT8, &sa2);
    Buf out_m = value_info("m", ONNX_FLOAT, &sm);
    Buf out_mi = value_info("mi", ONNX_INT32, &smi);
    Buf in_empty = value_info("empty", ONNX_INT64, &se);
    Buf out_empty = value_info("empty_t", ONNX_INT64, &seo);
    Buf in_cum = value_info("cum", ONNX_FLOAT, &sc);
    Buf out_cum = value_info("cum_out", ONNX_FLOAT, &scum);
    Buf in_cv = value_info("cv", ONNX_FLOAT, &scv);
    Buf out_cv = value_info("cvout", ONNX_FLOAT, &soutv);
    Buf in_rm = value_info("rm", ONNX_FLOAT, &srm);
    Buf out_rm = value_info("rmout", ONNX_FLOAT, &srmo);
    Buf in_pb = value_info("pwb", ONNX_INT64, &spc);
    Buf out_pb = value_info("pwout", ONNX_INT64, &spo);

    Buf n_concat = node_int_attr("Concat", "a", "b", "c", "axis", -1);
    Buf n_reshape = node_int_attr("Reshape", "c", "shape_r", "r", NULL, 0);
    Buf n_matmul = node_int_attr("MatMul", "r", "w", "m", NULL, 0);
    const char *mi_ins[4] = { "mia", "miw", "miaz", "mibz" };
    Buf n_mi = node_ins("MatMulInteger", mi_ins, 4, "mi");
    const char *tr_in[1] = { "empty" };
    Buf n_tr = node_ins("Transpose", tr_in, 1, "empty_t");
    const char *cum_in[2] = { "cum", "cum_axis" };
    Buf n_cum = node_ins("CumSum", cum_in, 2, "cum_out");
    const char *cv_in[3] = { "cv", "cvw", "cvb" };
    Buf n_cv = node_conv(cv_in, 3, "cvout");
    const int64_t rm_axes[1] = { -1 };
    Buf n_rm = node_ints_attr("ReduceMean", "rm", "rmout", "axes", rm_axes, 1);
    const char *pb_in[2] = { "pwb", "pwe" };
    Buf n_pb = node_ins("Pow", pb_in, 2, "pwout");

    Buf graph = {0}, model = {0}, opset = {0};
    fld_msg(&graph, 1, &n_concat);
    fld_msg(&graph, 1, &n_reshape);
    fld_msg(&graph, 1, &n_matmul);
    fld_msg(&graph, 1, &n_mi);
    fld_msg(&graph, 1, &n_tr);
    fld_msg(&graph, 1, &n_cum);
    fld_msg(&graph, 1, &n_cv);
    fld_msg(&graph, 1, &n_rm);
    fld_msg(&graph, 1, &n_pb);
    fld_msg(&graph, 5, &shape_t);
    fld_msg(&graph, 5, &w_t);
    fld_msg(&graph, 5, &miw_t);
    fld_msg(&graph, 5, &mibz_t);
    fld_msg(&graph, 5, &miaz_t);
    fld_msg(&graph, 5, &cum_ax_t);
    fld_msg(&graph, 5, &cvw_t);
    fld_msg(&graph, 5, &cvb_t);
    fld_msg(&graph, 5, &pwe_t);
    fld_msg(&graph, 11, &in_a);
    fld_msg(&graph, 11, &in_b);
    fld_msg(&graph, 11, &in_mia);
    fld_msg(&graph, 11, &in_empty);
    fld_msg(&graph, 11, &in_cum);
    fld_msg(&graph, 11, &in_cv);
    fld_msg(&graph, 11, &in_rm);
    fld_msg(&graph, 11, &in_pb);
    fld_msg(&graph, 12, &out_m);
    fld_msg(&graph, 12, &out_mi);
    fld_msg(&graph, 12, &out_empty);
    fld_msg(&graph, 12, &out_cum);
    fld_msg(&graph, 12, &out_cv);
    fld_msg(&graph, 12, &out_rm);
    fld_msg(&graph, 12, &out_pb);

    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 17);
    fld_msg(&model, 8, &opset);

    free(shape_t.p); free(w_t.p); free(in_a.p); free(in_b.p); free(out_m.p);
    free(miw_t.p); free(mibz_t.p); free(miaz_t.p); free(in_mia.p); free(out_mi.p);
    free(cum_ax_t.p); free(in_empty.p); free(out_empty.p); free(in_cum.p); free(out_cum.p);
    free(n_concat.p); free(n_reshape.p); free(n_matmul.p); free(n_mi.p);
    free(cvw_t.p); free(cvb_t.p); free(in_cv.p); free(out_cv.p); free(n_cv.p);
    free(pwe_t.p); free(n_rm.p); free(n_pb.p);
    free(in_rm.p); free(out_rm.p); free(in_pb.p); free(out_pb.p);
    free(n_tr.p); free(n_cum.p);
    free(graph.p); free(opset.p);
    return model;
}

static double close_enough(const float *got, const float *want, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (fabs((double)got[i] - (double)want[i]) > 1e-4) return 0;
    return 1;
}

int main(void) {
    mi_fill();
    Buf m = build_model();
    char *path = write_tmp(m.p, m.n);
    check(path != NULL, "build: temp file");
    if (!path) return 1;

    char err[256];
    OnnxModel *g = onnx_load(path, err, sizeof err);
    check(g != NULL, "parse: model loads");
    if (!g) { unlink(path); free(m.p); free(path); return 1; }

    OnnxExec *x = ox_create(g, err, sizeof err);
    check(x != NULL, "exec: create");
    if (!x) { onnx_free(g); unlink(path); free(m.p); free(path); return 1; }

    int64_t da[3] = { 1, 2, 2 };
    float a[4] = { 1, 2, 3, 4 }, b[4] = { 5, 6, 7, 8 };
    int64_t da2[2] = { MI_M, MI_K };
    check(ox_set_input(x, "a", ONNX_FLOAT, da, 3, a) == 0, "exec: input a");
    check(ox_set_input(x, "b", ONNX_FLOAT, da, 3, b) == 0, "exec: input b");
    check(ox_set_input(x, "mia", ONNX_UINT8, da2, 2, mi_a) == 0, "exec: input mia");
    int64_t de[2] = { 0, 3 };
    check(ox_set_input(x, "empty", ONNX_INT64, de, 2, NULL) == 0, "exec: empty input");
    int64_t dc[2] = { 2, 3 };
    float cum[6] = { 1, 2, 3, 10, 20, 30 };
    check(ox_set_input(x, "cum", ONNX_FLOAT, dc, 2, cum) == 0, "exec: cumsum input");
    int64_t dcv[3] = { 1, 2, 16 };
    check(ox_set_input(x, "cv", ONNX_FLOAT, dcv, 3, cv_a) == 0, "exec: conv input");
    int64_t drm[3] = { 1, 2, 3 };
    check(ox_set_input(x, "rm", ONNX_FLOAT, drm, 3, rm_a) == 0, "exec: reduce input");
    int64_t dpb[1] = { 2 };
    check(ox_set_input(x, "pwb", ONNX_INT64, dpb, 1, pw_b) == 0, "exec: pow input");
    float cv_ref[48];
    for (int m = 0; m < 3; m++)
        for (int l = 0; l < 16; l++) {
            float acc = cv_b[m];
            for (int c = 0; c < 2; c++)
                for (int k = 0; k < 3; k++) {
                    int pos = l - 2 + k * 2;
                    if (pos >= 0 && pos < 16)
                        acc += cv_a[c * 16 + pos] * cv_w[(m * 2 + c) * 3 + k];
                }
            cv_ref[m * 16 + l] = acc;
        }
    // The checks below inspect intermediates, so keep them after their last
    // consumer. A second run without that flag exercises the default release
    // path and proves those values are dropped again.
    ox_set_keep_all(x, 1);
    check(ox_run(x, err, sizeof err) == 0, "exec: run");

    const OtTensor *c = ox_get(x, "c");
    check(c != NULL, "exec: concat present");
    if (c) {
        float want[8] = { 1, 2, 5, 6, 3, 4, 7, 8 };
        check(c->nelem == 8 && c->ndim == 3 && c->dim[2] == 4, "exec: concat shape");
        check(c->nelem == 8 && close_enough(c->data, want, 8),
              "exec: concat axis=-1 interleaves rows");
    }

    const OtTensor *r = ox_get(x, "r");
    check(r && r->ndim == 2 && r->dim[0] == 2 && r->dim[1] == 4, "exec: reshape shape");

    const OtTensor *mm = ox_get(x, "m");
    check(mm != NULL, "exec: matmul present");
    if (mm) {
        float want[2] = { 6521, 8743 };
        check(mm->nelem == 2 && close_enough(mm->data, want, 2), "exec: matmul values");
    }

    ox_set_keep_all(x, 0);
    check(ox_run(x, err, sizeof err) == 0, "exec: rerun releases");
    check(ox_get(x, "c") == NULL && ox_get(x, "r") == NULL,
          "exec: intermediates freed");
    check(ox_get(x, "m") != NULL && ox_get(x, "mi") != NULL,
          "exec: outputs kept");

    // A graph can be cut into stages: run only the prefix, keep an internal
    // edge across the liveness sweep, then read it without running the tail.
    check(ox_node_count(x) == 9, "exec: node count");
    check(ox_pin(x, "r") == 0, "exec: pin internal value");
    ox_set_range(x, 0, 2);
    check(ox_run(x, err, sizeof err) == 0, "exec: range run");
    const OtTensor *pr = ox_get(x, "r");
    check(pr && pr->ndim == 2 && pr->dim[0] == 2 && pr->dim[1] == 4,
          "exec: pinned boundary survives the range");
    check(ox_unbind(x, "r") == 0 && ox_get(x, "r") == NULL,
          "exec: unbind drops a pinned value");
    ox_unpin_all(x);
    ox_set_range(x, 0, ox_node_count(x));
    check(ox_run(x, err, sizeof err) == 0, "exec: full run after a range");
    const OtTensor *fm = ox_get(x, "m");
    if (fm) {
        float want[2] = { 6521, 8743 };
        check(fm->nelem == 2 && close_enough(fm->data, want, 2),
              "exec: full run after a range is unchanged");
    } else {
        check(0, "exec: full run after a range is unchanged");
    }

    const OtTensor *et = ox_get(x, "empty_t");
    check(et && et->nelem == 0 && et->ndim == 2 && et->dim[0] == 3 && et->dim[1] == 0,
          "exec: zero-extent tensor stays empty");

    const OtTensor *co = ox_get(x, "cum_out");
    check(co && co->nelem == 6, "exec: cumsum present");
    if (co) {
        float want[6] = { 1, 3, 6, 10, 30, 60 };
        check(close_enough(co->data, want, 6), "exec: cumsum int32 axis values");
    }

    const OtTensor *cvo = ox_get(x, "cvout");
    check(cvo != NULL, "exec: conv present");
    if (cvo) check(cvo->nelem == 48 && close_enough(cvo->data, cv_ref, 48),
                   "exec: conv values");

    const OtTensor *rmo = ox_get(x, "rmout");
    check(rmo != NULL, "exec: reduce present");
    if (rmo) {
        float want[2] = { 2, 5 };
        check(rmo->ndim == 3 && rmo->dim[0] == 1 && rmo->dim[1] == 2 &&
              rmo->dim[2] == 1, "exec: reducemean keeps the other axes");
        check(rmo->nelem == 2 && close_enough(rmo->data, want, 2),
              "exec: reducemean axes attribute is honoured");
    }

    const OtTensor *pwo = ox_get(x, "pwout");
    check(pwo != NULL && pwo->dtype == ONNX_INT64, "exec: integer pow present");
    if (pwo) {
        const int64_t *got = pwo->data;
        check(pwo->nelem == 2 && got[0] == 9 && got[1] == 16,
              "exec: integer pow values");
    }

    const OtTensor *mi = ox_get(x, "mi");
    check(mi != NULL, "exec: matmulint present");
    if (mi) {
        int32_t want[MI_M][MI_N];
        for (int i = 0; i < MI_M; i++)
            for (int j = 0; j < MI_N; j++) {
                int32_t acc = 0;
                for (int k = 0; k < MI_K; k++)
                    acc += ((int32_t)mi_a[i][k] - mi_azp) *
                           ((int32_t)mi_b[k][j] - (int32_t)mi_bzp[j]);
                want[i][j] = acc;
            }
        int ok = mi->nelem == (size_t)(MI_M * MI_N) && mi->ndim == 2 &&
                 mi->dim[0] == MI_M && mi->dim[1] == MI_N;
        for (size_t q = 0; ok && q < mi->nelem; q++) {
            const int32_t *got = mi->data;
            if (got[q] != want[q / MI_N][q % MI_N]) {
                printf("  mi[%zu] got %d want %d\n", q, got[q],
                       want[q / MI_N][q % MI_N]);
                ok = 0;
            }
        }
        if (!ok && mi->nelem == (size_t)(MI_M * MI_N)) {
            const int32_t *got = mi->data;
            for (int j = 0; j < MI_N; j++)
                printf("  j=%d got=%d want=%d\n", j, got[j], want[0][j]);
        }
        check(ok, "exec: matmulint values with zero points");
    }

    // Same graph on the card when this machine has one; the kernels above are
    // shared with TTS, so a wrong sign in the im2col or the ConvTranspose
    // gather must fail here rather than only in the audio.
    char gerr[256] = "";
    if (ox_set_gpu(x, 1, gerr, sizeof gerr) == 0) {
        check(ox_run(x, err, sizeof err) == 0, "gpu: run");
        const OtTensor *gc = ox_get(x, "cvout");
        check(gc && close_enough(gc->data, cv_ref, 48), "gpu: conv matches cpu");
        char off[256];
        ox_set_gpu(x, 0, off, sizeof off);
    } else {
        printf("skip gpu checks: %s\n", gerr);
    }

    // The accelerator seam: a backend is a descriptor in a table, and an
    // unknown name must fail instead of being treated as "cpu".
    {
        check(ox_accel_find("cuda") != NULL, "accel: cuda is registered");
        check(ox_accel_find("nope") == NULL, "accel: unknown is not registered");
        check(ox_accel_active(x) == NULL, "accel: cpu path has no accelerator");
        char aerr[128] = "";
        check(ox_set_accel(x, "nope", aerr, sizeof aerr) != 0 &&
              strstr(aerr, "unknown"), "accel: unknown name is an error");
        check(ox_accel_active(x) == NULL, "accel: failed switch keeps cpu");
        aerr[0] = 0;
        if (ox_set_accel(x, "cuda", aerr, sizeof aerr) == 0) {
            check(ox_accel_active(x) == ox_accel_find("cuda"),
                  "accel: cuda becomes active");
            check(ox_backend_name(x) != NULL, "accel: backend name is set");
            ox_set_accel(x, "cpu", aerr, sizeof aerr);
            check(ox_accel_active(x) == NULL, "accel: cpu drops the accelerator");
        } else {
            printf("skip accel switch: %s\n", aerr);
        }
    }

    // Operator-table coverage. Both backends used to dispatch with separate
    // if-chains, so the GPU list could silently lag the CPU one; the tables
    // are the contract now and this is the check that keeps them honest.
    {
        int nc = ox_op_count(0), ng = ox_op_count(1);
        check(nc > 30 && ng > 20 && ng <= nc, "ops: plausible cpu/gpu counts");
        int missing = 0, dup = 0;
        for (int i = 0; i < ng; i++) {
            const char *name = ox_op_name(1, i);
            int on_cpu = 0;
            for (int j = 0; j < nc; j++)
                if (!strcmp(name, ox_op_name(0, j))) { on_cpu = 1; break; }
            if (!on_cpu) { printf("  gpu-only operator %s\n", name); missing++; }
            for (int j = 0; j < i; j++)
                if (!strcmp(name, ox_op_name(1, j))) dup++;
        }
        check(!missing, "ops: every gpu operator has a cpu implementation");
        check(!dup, "ops: gpu table has no duplicate names");
        int cdup = 0;
        for (int i = 0; i < nc; i++)
            for (int j = 0; j < i; j++)
                if (!strcmp(ox_op_name(0, i), ox_op_name(0, j))) cdup++;
        check(!cdup, "ops: cpu table has no duplicate names");
        const char *core[] = { "MatMul", "Conv", "ConvTranspose",
                               "LayerNormalization", "Gather", "Softmax",
                               "Constant", "Cast", "Reshape", "Split" };
        for (int i = 0; i < (int)(sizeof core / sizeof core[0]); i++) {
            int on_cpu = 0;
            for (int j = 0; j < nc; j++)
                if (!strcmp(core[i], ox_op_name(0, j))) on_cpu = 1;
            char what[96];
            snprintf(what, sizeof what, "ops: cpu table lists %s", core[i]);
            check(on_cpu, what);
        }
    }
    ox_free(x);

    onnx_free(g);
    unlink(path);
    free(m.p);
    free(path);
    printf(fails ? "test_onnx_exec: %d failure(s)\n" : "test_onnx_exec: all checks passed\n", fails);
    return fails ? 1 : 0;
}
