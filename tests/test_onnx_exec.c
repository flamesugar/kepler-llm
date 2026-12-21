// test_onnx_exec — native executor on hand-built graphs, no fixtures and no
// onnxruntime. Guards the operator semantics that the real models rely on;
// in particular Concat over a trailing axis must interleave rows, not append.
// A second pass runs the same graph on the device and compares every output
// with the CPU values, so a GPU kernel that only looks plausible (or falls
// back for a shape it claims to support) is caught here, not in the audio.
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
static int fld_float(Buf *b, uint32_t f, float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return tag(b, f, 5) || put(b, &u, 4);
}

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

// LayerNormalization with a float epsilon attribute and optional scale/bias.
static Buf node_ln(const char *in, const char *g, const char *b,
                   const char *out, float eps) {
    Buf n = {0}, a = {0};
    fld_str(&n, 1, in);
    if (g) fld_str(&n, 1, g);
    if (b) fld_str(&n, 1, b);
    fld_str(&n, 2, out);
    fld_str(&n, 3, "n");
    fld_str(&n, 4, "LayerNormalization");
    fld_str(&a, 1, "epsilon");
    fld_float(&a, 2, eps);
    fld_varint(&a, 20, 1);                 // AttributeType.FLOAT
    fld_msg(&n, 5, &a);
    free(a.p);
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

// Elementwise / shape-op sweep: every node reads the same [2,3] input, so the
// CPU and device runs can be compared output by output.
static float ew_two[6] = { 2, 2, 2, 2, 2, 2 };
static float ew_tiny[6] = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f };
static uint8_t ew_mask[6] = { 1, 0, 1, 0, 1, 0 };
static int64_t ew_idx[2] = { 1, 0 };
static int64_t ew_start[2] = { 0, 1 };
static int64_t ew_end[2] = { 2, 3 };
static int64_t ew_axes[2] = { 0, 1 };
static int32_t ew_cast_to = ONNX_INT32;
// Erf/LayerNorm fixture: signed erf inputs so the odd-symmetry path is
// visible, and a scale/bias that is neither all ones nor symmetric.
static float erf_in[6] = { -3.0f, -1.0f, -0.5f, 0.5f, 1.0f, 3.0f };
static const float ln_g[3] = { 1.5f, 0.5f, -2.0f };
static const float ln_b[3] = { 0.1f, -0.2f, 0.3f };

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
    Shape sew = {{2, 3}, 2}, sews = {{2, 1}, 2}, sewtr = {{3, 2}, 2};
    Shape sewcat = {{4, 3}, 2}, sewsl = {{2, 2}, 2};
    Shape svec3 = {{3}, 1};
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
    Buf ew2_t = tensor_proto("ew2", ONNX_FLOAT, &sc, ew_two, sizeof ew_two);
    Buf ewt_t = tensor_proto("ewt", ONNX_FLOAT, &sc, ew_tiny, sizeof ew_tiny);
    Buf ewm_t = tensor_proto("ewm", ONNX_BOOL, &sc, ew_mask, sizeof ew_mask);
    Buf ewi_t = tensor_proto("ewi", ONNX_INT64, &spc, ew_idx, sizeof ew_idx);
    Buf ews_t = tensor_proto("ews", ONNX_INT64, &spc, ew_start, sizeof ew_start);
    Buf ewe_t = tensor_proto("ewe", ONNX_INT64, &spc, ew_end, sizeof ew_end);
    Buf ewa_t = tensor_proto("ewa", ONNX_INT64, &spc, ew_axes, sizeof ew_axes);
    Buf ewc_t = tensor_proto("ewc", ONNX_INT32, &spb, &ew_cast_to, sizeof ew_cast_to);
    Buf ln_g_t = tensor_proto("ln_g", ONNX_FLOAT, &svec3, ln_g, sizeof ln_g);
    Buf ln_b_t = tensor_proto("ln_b", ONNX_FLOAT, &svec3, ln_b, sizeof ln_b);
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
    Buf o_add = value_info("e_add", ONNX_FLOAT, &sc);
    Buf o_sub = value_info("e_sub", ONNX_FLOAT, &sc);
    Buf o_mul = value_info("e_mul", ONNX_FLOAT, &sc);
    Buf o_div = value_info("e_div", ONNX_FLOAT, &sc);
    Buf o_neg = value_info("e_neg", ONNX_FLOAT, &sc);
    Buf o_relu = value_info("e_relu", ONNX_FLOAT, &sc);
    Buf o_sig = value_info("e_sig", ONNX_FLOAT, &sc);
    Buf o_tanh = value_info("e_tanh", ONNX_FLOAT, &sc);
    Buf o_sqrt = value_info("e_sqrt", ONNX_FLOAT, &sc);
    Buf o_exp = value_info("e_exp", ONNX_FLOAT, &sc);
    Buf o_soft = value_info("e_soft", ONNX_FLOAT, &sc);
    Buf o_rsum = value_info("e_rsum", ONNX_FLOAT, &sews);
    Buf o_rmax = value_info("e_rmax", ONNX_FLOAT, &sews);
    Buf o_tr = value_info("e_tr", ONNX_FLOAT, &sewtr);
    Buf o_cat = value_info("e_cat", ONNX_FLOAT, &sewcat);
    Buf o_where = value_info("e_where", ONNX_FLOAT, &sc);
    Buf o_cast = value_info("e_cast", ONNX_INT32, &sc);
    Buf o_gath = value_info("e_gath", ONNX_FLOAT, &sc);
    Buf o_slice = value_info("e_slice", ONNX_FLOAT, &sewsl);
    Buf in_erf = value_info("erfin", ONNX_FLOAT, &sc);
    Buf o_erf = value_info("e_erf", ONNX_FLOAT, &sc);
    Buf o_ln = value_info("e_ln", ONNX_FLOAT, &sc);
    (void)sew; (void)ewc_t;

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
    const char *u_neg[1] = { "cum" }, *u_relu[1] = { "cum" };
    const char *u_sig[1] = { "cum" }, *u_tanh[1] = { "cum" };
    const char *u_sqrt[1] = { "cum" };
    const char *b_add[2] = { "cum", "cum" }, *b_sub[2] = { "cum", "ew2" };
    const char *b_mul[2] = { "cum", "ew2" }, *b_div[2] = { "cum", "ew2" };
    const char *b_exp[1] = { "ewt" };
    const char *b_where[3] = { "ewm", "cum", "e_neg" };
    const char *b_gath[2] = { "cum", "ewi" };
    const char *b_slice[4] = { "cum", "ews", "ewe", "ewa" };
    const int64_t ax_last[1] = { -1 }, tr_perm[2] = { 1, 0 };
    Buf n_add = node_ins("Add", b_add, 2, "e_add");
    Buf n_sub = node_ins("Sub", b_sub, 2, "e_sub");
    Buf n_mul = node_ins("Mul", b_mul, 2, "e_mul");
    Buf n_div = node_ins("Div", b_div, 2, "e_div");
    Buf n_neg = node_ins("Neg", u_neg, 1, "e_neg");
    Buf n_relu = node_ins("Relu", u_relu, 1, "e_relu");
    Buf n_sig = node_ins("Sigmoid", u_sig, 1, "e_sig");
    Buf n_tanh = node_ins("Tanh", u_tanh, 1, "e_tanh");
    Buf n_sqrt = node_ins("Sqrt", u_sqrt, 1, "e_sqrt");
    Buf n_exp = node_ins("Exp", b_exp, 1, "e_exp");
    Buf n_soft = node_int_attr("Softmax", "cum", NULL, "e_soft", "axis", -1);
    Buf n_rsum = node_ints_attr("ReduceSum", "cum", "e_rsum", "axes", ax_last, 1);
    Buf n_rmax = node_ints_attr("ReduceMax", "cum", "e_rmax", "axes", ax_last, 1);
    Buf n_tr2 = node_ints_attr("Transpose", "cum", "e_tr", "perm", tr_perm, 2);
    Buf n_cat = node_int_attr("Concat", "cum", "cum", "e_cat", "axis", 0);
    Buf n_where = node_ins("Where", b_where, 3, "e_where");
    Buf n_cast = node_int_attr("Cast", "cum", NULL, "e_cast", "to", ONNX_INT32);
    Buf n_gath = node_ins("Gather", b_gath, 2, "e_gath");
    Buf n_slice = node_ins("Slice", b_slice, 4, "e_slice");
    const char *u_erf[1] = { "erfin" };
    Buf n_erf = node_ins("Erf", u_erf, 1, "e_erf");
    Buf n_ln = node_ln("cum", "ln_g", "ln_b", "e_ln", 1e-5f);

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
    fld_msg(&graph, 1, &n_add);
    fld_msg(&graph, 1, &n_sub);
    fld_msg(&graph, 1, &n_mul);
    fld_msg(&graph, 1, &n_div);
    fld_msg(&graph, 1, &n_neg);
    fld_msg(&graph, 1, &n_relu);
    fld_msg(&graph, 1, &n_sig);
    fld_msg(&graph, 1, &n_tanh);
    fld_msg(&graph, 1, &n_sqrt);
    fld_msg(&graph, 1, &n_exp);
    fld_msg(&graph, 1, &n_soft);
    fld_msg(&graph, 1, &n_rsum);
    fld_msg(&graph, 1, &n_rmax);
    fld_msg(&graph, 1, &n_tr2);
    fld_msg(&graph, 1, &n_cat);
    fld_msg(&graph, 1, &n_where);
    fld_msg(&graph, 1, &n_cast);
    fld_msg(&graph, 1, &n_gath);
    fld_msg(&graph, 1, &n_slice);
    fld_msg(&graph, 1, &n_erf);
    fld_msg(&graph, 1, &n_ln);
    fld_msg(&graph, 5, &shape_t);
    fld_msg(&graph, 5, &w_t);
    fld_msg(&graph, 5, &miw_t);
    fld_msg(&graph, 5, &mibz_t);
    fld_msg(&graph, 5, &miaz_t);
    fld_msg(&graph, 5, &cum_ax_t);
    fld_msg(&graph, 5, &cvw_t);
    fld_msg(&graph, 5, &cvb_t);
    fld_msg(&graph, 5, &pwe_t);
    fld_msg(&graph, 5, &ew2_t);
    fld_msg(&graph, 5, &ewt_t);
    fld_msg(&graph, 5, &ewm_t);
    fld_msg(&graph, 5, &ewi_t);
    fld_msg(&graph, 5, &ews_t);
    fld_msg(&graph, 5, &ewe_t);
    fld_msg(&graph, 5, &ewa_t);
    fld_msg(&graph, 5, &ln_g_t);
    fld_msg(&graph, 5, &ln_b_t);
    fld_msg(&graph, 11, &in_a);
    fld_msg(&graph, 11, &in_b);
    fld_msg(&graph, 11, &in_mia);
    fld_msg(&graph, 11, &in_empty);
    fld_msg(&graph, 11, &in_cum);
    fld_msg(&graph, 11, &in_cv);
    fld_msg(&graph, 11, &in_rm);
    fld_msg(&graph, 11, &in_pb);
    fld_msg(&graph, 11, &in_erf);
    fld_msg(&graph, 12, &out_m);
    fld_msg(&graph, 12, &out_mi);
    fld_msg(&graph, 12, &out_empty);
    fld_msg(&graph, 12, &out_cum);
    fld_msg(&graph, 12, &out_cv);
    fld_msg(&graph, 12, &out_rm);
    fld_msg(&graph, 12, &out_pb);
    fld_msg(&graph, 12, &o_add);
    fld_msg(&graph, 12, &o_sub);
    fld_msg(&graph, 12, &o_mul);
    fld_msg(&graph, 12, &o_div);
    fld_msg(&graph, 12, &o_neg);
    fld_msg(&graph, 12, &o_relu);
    fld_msg(&graph, 12, &o_sig);
    fld_msg(&graph, 12, &o_tanh);
    fld_msg(&graph, 12, &o_sqrt);
    fld_msg(&graph, 12, &o_exp);
    fld_msg(&graph, 12, &o_soft);
    fld_msg(&graph, 12, &o_rsum);
    fld_msg(&graph, 12, &o_rmax);
    fld_msg(&graph, 12, &o_tr);
    fld_msg(&graph, 12, &o_cat);
    fld_msg(&graph, 12, &o_where);
    fld_msg(&graph, 12, &o_cast);
    fld_msg(&graph, 12, &o_gath);
    fld_msg(&graph, 12, &o_slice);
    fld_msg(&graph, 12, &o_erf);
    fld_msg(&graph, 12, &o_ln);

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
    free(ln_g_t.p); free(ln_b_t.p);
    free(in_erf.p); free(o_erf.p); free(o_ln.p);
    free(n_erf.p); free(n_ln.p);
    free(graph.p); free(opset.p);
    return model;
}

// Snapshot of a graph output, used to compare the CPU and device runs node by
// node: a GPU kernel that returns a plausible but wrong shape or a wrong
// element must not slip through because only Conv was checked.
typedef struct { void *p; size_t n; int dt; } Snap;

static Snap snap_out(const OtTensor *t) {
    Snap s = {0};
    if (!t) return s;
    s.dt = t->dtype;
    s.n = t->nelem;
    size_t es = t->dtype == ONNX_FLOAT ? sizeof(float)
               : t->dtype == ONNX_INT32 ? sizeof(int32_t)
               : t->dtype == ONNX_INT64 ? sizeof(int64_t)
               : t->dtype == ONNX_UINT8 || t->dtype == ONNX_BOOL ? 1 : 1;
    s.p = malloc(s.n * es);
    if (s.p) memcpy(s.p, t->data, s.n * es);
    return s;
}

static int snap_eq(const OtTensor *t, const Snap *s, char *what, size_t cap) {
    if (!t || !s->p || t->dtype != s->dt || t->nelem != s->n) {
        snprintf(what, cap, "shape/dtype");
        return 0;
    }
    if (t->dtype == ONNX_FLOAT) {
        const float *a = t->data, *b = s->p;
        for (size_t i = 0; i < s->n; i++)
            if (fabs((double)a[i] - (double)b[i]) > 1e-4) {
                snprintf(what, cap, "elem %zu: %g vs %g", i, a[i], b[i]);
                return 0;
            }
        return 1;
    }
    size_t es = s->dt == ONNX_INT32 ? sizeof(int32_t)
              : s->dt == ONNX_INT64 ? sizeof(int64_t) : 1;
    if (memcmp(t->data, s->p, s->n * es)) {
        snprintf(what, cap, "values");
        return 0;
    }
    return 1;
}

static double close_enough(const float *got, const float *want, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (fabs((double)got[i] - (double)want[i]) > 1e-4) return 0;
    return 1;
}

// ---- operator regressions found by the external ORT suite ----------------
//
// These three semantics were wrong in the first version of the executor:
//   * ReduceMin/Max/Sum/Mean without axes advanced every axis on every step,
//     so a [2,2,2] tensor visited only its two opposite corners;
//   * ScatterND ignored reduction="add" and overwrote duplicate indices;
//   * Conv/ConvTranspose used pads[0] for both ends, losing asymmetric pads.
// They live in their own tiny graph so the big fixture above keeps its exact
// node count and every expected value here can be written down by hand.
static void add_ints_attr(Buf *n, const char *name, const int64_t *vals, int nv) {
    Buf a = {0};
    fld_str(&a, 1, name);
    for (int i = 0; i < nv; i++) fld_varint(&a, 8, (uint64_t)vals[i]);
    fld_varint(&a, 20, 7);
    fld_msg(n, 5, &a);
    free(a.p);
}

static Buf node_scatter_add(const char *data, const char *idx,
                            const char *upd, const char *out) {
    Buf n = {0}, a = {0};
    fld_str(&n, 1, data);
    fld_str(&n, 1, idx);
    fld_str(&n, 1, upd);
    fld_str(&n, 2, out);
    fld_str(&n, 3, "n");
    fld_str(&n, 4, "ScatterND");
    fld_str(&a, 1, "reduction");
    fld_bytes(&a, 4, "add", 3);
    fld_varint(&a, 20, 3);                 // AttributeType.STRING
    fld_msg(&n, 5, &a);
    free(a.p);
    return n;
}

static void check_regressions(void) {
    const int64_t pconv[2] = { 1, 2 };
    const int64_t pct[2] = { 1, 2 }, sct[1] = { 2 }, opct[1] = { 1 };
    Shape sr = {{2, 2, 2}, 3}, ssd = {{3, 2}, 2}, ssdi = {{2, 1}, 2};
    Shape ssdu = {{2, 2}, 2}, sca = {{1, 1, 4}, 3}, sctt = {{1, 1, 5}, 3};
    Shape scw = {{1, 1, 2}, 3}, sctw = {{1, 1, 4}, 3};
    Shape sscalar = {{1, 1, 1, 1}, 4}, scao = {{1, 1, 6}, 3};
    Shape scto = {{1, 1, 10}, 3};

    static const float r_vals[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    static const float sd_data[6] = { 1, 1, 1, 1, 1, 1 };
    static const int64_t sd_idx[2] = { 1, 1 };
    static const float sd_upd[4] = { 1, 2, 3, 4 };
    static const float ca_vals[4] = { 1, 2, 3, 4 };
    static const float cw_vals[2] = { 1, 10 };
    static const float ct_vals[5] = { 1, 2, 3, 4, 5 };
    static const float ctw_vals[4] = { 1, 2, 3, 4 };

    Buf t_sd = tensor_proto("sd", ONNX_FLOAT, &ssd, sd_data, sizeof sd_data);
    Buf t_sdi = tensor_proto("sdi", ONNX_INT64, &ssdi, sd_idx, sizeof sd_idx);
    Buf t_sdu = tensor_proto("sdu", ONNX_FLOAT, &ssdu, sd_upd, sizeof sd_upd);
    Buf t_cw = tensor_proto("cw", ONNX_FLOAT, &scw, cw_vals, sizeof cw_vals);
    Buf t_ctw = tensor_proto("ctw", ONNX_FLOAT, &sctw, ctw_vals, sizeof ctw_vals);

    Buf in_r = value_info("r", ONNX_FLOAT, &sr);
    Buf in_ca = value_info("ca", ONNX_FLOAT, &sca);
    Buf in_ct = value_info("ct", ONNX_FLOAT, &sctt);
    Buf o_rmin = value_info("rmin", ONNX_FLOAT, &sscalar);
    Buf o_rmax = value_info("rmax", ONNX_FLOAT, &sscalar);
    Buf o_rsum = value_info("rsum", ONNX_FLOAT, &sscalar);
    Buf o_rmean = value_info("rmean", ONNX_FLOAT, &sscalar);
    Buf o_sd = value_info("sd_add", ONNX_FLOAT, &ssd);
    Buf o_ca = value_info("ca_out", ONNX_FLOAT, &scao);
    Buf o_ct = value_info("ct_out", ONNX_FLOAT, &scto);

    const char *in_rv[1] = { "r" }, *in_ca2[2] = { "ca", "cw" };
    const char *in_ct2[2] = { "ct", "ctw" };
    Buf n_rmin = node_ins("ReduceMin", in_rv, 1, "rmin");
    Buf n_rmax = node_ins("ReduceMax", in_rv, 1, "rmax");
    Buf n_rsum = node_ins("ReduceSum", in_rv, 1, "rsum");
    Buf n_rmean = node_ins("ReduceMean", in_rv, 1, "rmean");
    Buf n_sd = node_scatter_add("sd", "sdi", "sdu", "sd_add");
    Buf n_ca = node_ins("Conv", in_ca2, 2, "ca_out");
    add_ints_attr(&n_ca, "pads", pconv, 2);
    Buf n_ct = node_ins("ConvTranspose", in_ct2, 2, "ct_out");
    add_ints_attr(&n_ct, "pads", pct, 2);
    add_ints_attr(&n_ct, "strides", sct, 1);
    add_ints_attr(&n_ct, "output_padding", opct, 1);

    Buf graph = {0}, model = {0}, opset = {0};
    Buf nodes[7] = { n_rmin, n_rmax, n_rsum, n_rmean, n_sd, n_ca, n_ct };
    for (int i = 0; i < 7; i++) fld_msg(&graph, 1, &nodes[i]);
    Buf inits[5] = { t_sd, t_sdi, t_sdu, t_cw, t_ctw };
    for (int i = 0; i < 5; i++) fld_msg(&graph, 5, &inits[i]);
    Buf ins[3] = { in_r, in_ca, in_ct };
    for (int i = 0; i < 3; i++) fld_msg(&graph, 11, &ins[i]);
    Buf outs[7] = { o_rmin, o_rmax, o_rsum, o_rmean, o_sd, o_ca, o_ct };
    for (int i = 0; i < 7; i++) fld_msg(&graph, 12, &outs[i]);
    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 17);
    fld_msg(&model, 8, &opset);

    char *path = write_tmp(model.p, model.n);
    check(path != NULL, "regress: temp file");
    if (!path) { free(model.p); free(graph.p); free(opset.p); return; }
    free(n_ca.p); free(n_ct.p); free(n_rmin.p); free(n_rmax.p);
    free(n_rsum.p); free(n_rmean.p); free(n_sd.p);
    free(t_sd.p); free(t_sdi.p); free(t_sdu.p); free(t_cw.p); free(t_ctw.p);
    free(in_r.p); free(in_ca.p); free(in_ct.p);
    free(o_rmin.p); free(o_rmax.p); free(o_rsum.p); free(o_rmean.p);
    free(o_sd.p); free(o_ca.p); free(o_ct.p);
    free(graph.p); free(model.p); free(opset.p);

    char err[256];
    OnnxModel *g = onnx_load(path, err, sizeof err);
    check(g != NULL, "regress: model loads");
    OnnxExec *x = g ? ox_create(g, err, sizeof err) : NULL;
    check(x != NULL, "regress: exec create");
    if (!x) { if (g) onnx_free(g); unlink(path); free(path); return; }

    int64_t dr[3] = { 2, 2, 2 }, dca[3] = { 1, 1, 4 }, dct[3] = { 1, 1, 5 };
    check(ox_set_input(x, "r", ONNX_FLOAT, dr, 3, r_vals) == 0, "regress: input r");
    check(ox_set_input(x, "ca", ONNX_FLOAT, dca, 3, ca_vals) == 0, "regress: input ca");
    check(ox_set_input(x, "ct", ONNX_FLOAT, dct, 3, ct_vals) == 0, "regress: input ct");
    check(ox_run(x, err, sizeof err) == 0, "regress: run");

    const OtTensor *t;
    t = ox_get(x, "rmin");
    check(t && t->nelem == 1 && ((const float *)t->data)[0] == 1.0f,
          "regress: default-axes ReduceMin reads the whole tensor");
    t = ox_get(x, "rmax");
    check(t && t->nelem == 1 && ((const float *)t->data)[0] == 8.0f,
          "regress: default-axes ReduceMax reads the whole tensor");
    t = ox_get(x, "rsum");
    check(t && t->nelem == 1 && close_enough(t->data, (const float[]){ 36 }, 1),
          "regress: default-axes ReduceSum reads the whole tensor");
    t = ox_get(x, "rmean");
    check(t && t->nelem == 1 && close_enough(t->data, (const float[]){ 4.5f }, 1),
          "regress: default-axes ReduceMean reads the whole tensor");

    t = ox_get(x, "sd_add");
    float w_sd[6] = { 1, 1, 5, 7, 1, 1 };
    check(t && t->nelem == 6 && close_enough(t->data, w_sd, 6),
          "regress: ScatterND reduction=add accumulates duplicates");

    t = ox_get(x, "ca_out");
    float w_ca[6] = { 10, 21, 32, 43, 4, 0 };
    check(t && t->nelem == 6 && close_enough(t->data, w_ca, 6),
          "regress: Conv honours asymmetric pads");

    t = ox_get(x, "ct_out");
    float w_ct[10] = { 2, 5, 8, 9, 14, 13, 20, 17, 26, 15 };
    check(t && t->nelem == 10 && close_enough(t->data, w_ct, 10),
          "regress: ConvTranspose honours asymmetric pads and output_padding");

    ox_free(x);
    onnx_free(g);
    unlink(path);
    free(path);
}

// Conv1d with stride=1 and no dilation goes through the padded AVX kernel:
// exercise 8-wide output blocks, the scalar tail, kernel tail, bias and a
// grouped layer in one small graph.
static void check_conv_fast(void) {
    Shape sin = {{1, 2, 11}, 3}, sw = {{4, 1, 5}, 3}, sb = {{4}, 1};
    Shape sout = {{1, 4, 10}, 3};
    float ca[22], cw[20], cb[4] = { 0.5f, -0.25f, 1.0f, -1.0f };
    for (int i = 0; i < 22; i++) ca[i] = (float)((i * 7) % 11 - 5) / 3.0f;
    for (int i = 0; i < 20; i++) cw[i] = (float)((i * 5) % 9 - 4) / 4.0f;
    float want[40];
    for (int m = 0; m < 4; m++) {
        int g = m / 2;
        for (int l = 0; l < 10; l++) {
            float acc = cb[m];
            for (int k = 0; k < 5; k++) {
                int pos = l - 2 + k;
                if (pos >= 0 && pos < 11)
                    acc += ca[g * 11 + pos] * cw[m * 5 + k];
            }
            want[m * 10 + l] = acc;
        }
    }
    Buf t_w = tensor_proto("cw", ONNX_FLOAT, &sw, cw, sizeof cw);
    Buf t_b = tensor_proto("cb", ONNX_FLOAT, &sb, cb, sizeof cb);
    Buf in_a = value_info("ca", ONNX_FLOAT, &sin);
    Buf out = value_info("cf_out", ONNX_FLOAT, &sout);
    Buf n = {0}, ap = {0}, ag = {0};
    fld_str(&n, 1, "ca");
    fld_str(&n, 1, "cw");
    fld_str(&n, 1, "cb");
    fld_str(&n, 2, "cf_out");
    fld_str(&n, 3, "n");
    fld_str(&n, 4, "Conv");
    fld_str(&ap, 1, "pads");
    fld_varint(&ap, 8, 2);
    fld_varint(&ap, 8, 1);
    fld_varint(&ap, 20, 7);
    fld_msg(&n, 5, &ap);
    fld_str(&ag, 1, "group");
    fld_varint(&ag, 3, 2);
    fld_varint(&ag, 20, 2);
    fld_msg(&n, 5, &ag);
    Buf graph = {0}, model = {0}, opset = {0};
    fld_msg(&graph, 1, &n);
    fld_msg(&graph, 5, &t_w);
    fld_msg(&graph, 5, &t_b);
    fld_msg(&graph, 11, &in_a);
    fld_msg(&graph, 12, &out);
    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 17);
    fld_msg(&model, 8, &opset);
    char *path = write_tmp(model.p, model.n);
    check(path != NULL, "conv_fast: temp file");
    free(n.p); free(ap.p); free(ag.p); free(t_w.p); free(t_b.p);
    free(in_a.p); free(out.p); free(graph.p); free(model.p); free(opset.p);
    if (!path) return;
    char err[256];
    OnnxModel *g = onnx_load(path, err, sizeof err);
    OnnxExec *x = g ? ox_create(g, err, sizeof err) : NULL;
    check(g && x, "conv_fast: model loads");
    if (x) {
        int64_t d[3] = { 1, 2, 11 };
        check(ox_set_input(x, "ca", ONNX_FLOAT, d, 3, ca) == 0, "conv_fast: input");
        check(ox_run(x, err, sizeof err) == 0, "conv_fast: run");
        const OtTensor *t = ox_get(x, "cf_out");
        check(t && t->nelem == 40 && close_enough(t->data, want, 40),
              "conv_fast: grouped padded conv matches the reference");
        ox_free(x);
    }
    if (g) onnx_free(g);
    unlink(path);
    free(path);
}

// Arithmetic edge cases found by the broader ORT operator suite: Range must
// use exact int64 math for large starts, Mod handles all integer dtypes with
// signed floor semantics, and MatMul accepts 1-D operands.
static void check_math_regressions(void) {
    Shape s4 = {{4}, 1}, s3 = {{3}, 1}, s2 = {{2}, 1}, s32 = {{3, 2}, 2};
    Shape sc = {{0}, 0};
    static const int32_t ma[4] = { -7, -7, 7, 7 };
    static const int32_t mb[4] = { 3, -3, 3, -3 };
    static const int64_t rs = (int64_t)1 << 60, rl = ((int64_t)1 << 60) + 3;
    static const int64_t rd = 1;
    static const float va[3] = { 1, 2, 3 }, vb[3] = { 0.5f, -1, 2 };
    static const float m32[6] = { 1, 0, 0, 1, 1, 1 };

    Buf t_ma = tensor_proto("ma", ONNX_INT32, &s4, ma, sizeof ma);
    Buf t_mb = tensor_proto("mb", ONNX_INT32, &s4, mb, sizeof mb);
    Buf t_rs = tensor_proto("rs", ONNX_INT64, &sc, &rs, sizeof rs);
    Buf t_rl = tensor_proto("rl", ONNX_INT64, &sc, &rl, sizeof rl);
    Buf t_rd = tensor_proto("rd", ONNX_INT64, &sc, &rd, sizeof rd);
    Buf t_va = tensor_proto("va", ONNX_FLOAT, &s3, va, sizeof va);
    Buf t_vb = tensor_proto("vb", ONNX_FLOAT, &s3, vb, sizeof vb);
    Buf t_m32 = tensor_proto("m32", ONNX_FLOAT, &s32, m32, sizeof m32);

    const char *in_mod[2] = { "ma", "mb" };
    const char *in_rng[3] = { "rs", "rl", "rd" };
    const char *in_mm1[2] = { "va", "vb" };
    const char *in_mm2[2] = { "va", "m32" };
    Buf n_mod = node_ins("Mod", in_mod, 2, "mod_y");
    Buf n_rng = node_ins("Range", in_rng, 3, "range_y");
    Buf n_mm1 = node_ins("MatMul", in_mm1, 2, "mm1_y");
    Buf n_mm2 = node_ins("MatMul", in_mm2, 2, "mm2_y");

    Buf o_mod = value_info("mod_y", ONNX_INT32, &s4);
    Buf o_rng = value_info("range_y", ONNX_INT64, &s3);
    Buf o_mm1 = value_info("mm1_y", ONNX_FLOAT, &sc);
    Buf o_mm2 = value_info("mm2_y", ONNX_FLOAT, &s2);

    Buf graph = {0}, model = {0}, opset = {0};
    Buf nodes[4] = { n_mod, n_rng, n_mm1, n_mm2 };
    for (int i = 0; i < 4; i++) fld_msg(&graph, 1, &nodes[i]);
    Buf inits[8] = { t_ma, t_mb, t_rs, t_rl, t_rd, t_va, t_vb, t_m32 };
    for (int i = 0; i < 8; i++) fld_msg(&graph, 5, &inits[i]);
    Buf outs[4] = { o_mod, o_rng, o_mm1, o_mm2 };
    for (int i = 0; i < 4; i++) fld_msg(&graph, 12, &outs[i]);
    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 17);
    fld_msg(&model, 8, &opset);

    char *path = write_tmp(model.p, model.n);
    check(path != NULL, "math: temp file");
    free(t_ma.p); free(t_mb.p); free(t_rs.p); free(t_rl.p); free(t_rd.p);
    free(t_va.p); free(t_vb.p); free(t_m32.p);
    free(n_mod.p); free(n_rng.p); free(n_mm1.p); free(n_mm2.p);
    free(o_mod.p); free(o_rng.p); free(o_mm1.p); free(o_mm2.p);
    free(graph.p); free(model.p); free(opset.p);
    if (!path) return;

    char err[256];
    OnnxModel *g = onnx_load(path, err, sizeof err);
    check(g != NULL, "math: model loads");
    OnnxExec *x = g ? ox_create(g, err, sizeof err) : NULL;
    check(x != NULL, "math: exec create");
    if (x) {
        check(ox_run(x, err, sizeof err) == 0, "math: run");
        const OtTensor *t = ox_get(x, "mod_y");
        static const int32_t want_mod[4] = { 2, -1, 1, -2 };
        check(t && t->nelem == 4 &&
              !memcmp(t->data, want_mod, sizeof want_mod),
              "math: int32 Mod follows floor-division sign rules");
        t = ox_get(x, "range_y");
        static const int64_t want_rng[3] = { (int64_t)1 << 60,
                                             ((int64_t)1 << 60) + 1,
                                             ((int64_t)1 << 60) + 2 };
        check(t && t->nelem == 3 &&
              !memcmp(t->data, want_rng, sizeof want_rng),
              "math: int64 Range stays exact above 2^53");
        t = ox_get(x, "mm1_y");
        check(t && t->nelem == 1 && ((const float *)t->data)[0] == 4.5f,
              "math: MatMul 1-D x 1-D yields a scalar");
        t = ox_get(x, "mm2_y");
        static const float want_mm2[2] = { 4, 5 };
        check(t && t->nelem == 2 &&
              !memcmp(t->data, want_mm2, sizeof want_mm2),
              "math: MatMul 1-D x 2-D removes the added dimension");
    }
    if (x) ox_free(x);
    if (g) onnx_free(g);
    unlink(path);
    free(path);
    (void)sc;
}


// DynamicQuantizeLSTM (com.microsoft): forward transposed int8 weights with
// per-column scales/zero points, dynamic uint8 activations, partial
// sequence_lens. Expected outputs were produced by onnxruntime for exactly
// these initializers and inputs (conform_ops.py has the randomized case).
static Buf node_dqlstm(const char *const *in, int nin, const char *out0,
                       const char *out1, const char *out2, int hidden) {
    Buf n = {0}, a = {0};
    for (int i = 0; i < nin; i++) fld_str(&n, 1, in[i]);
    fld_str(&n, 2, out0);
    fld_str(&n, 2, out1);
    fld_str(&n, 2, out2);
    fld_str(&n, 3, "n");
    fld_str(&n, 4, "DynamicQuantizeLSTM");
    fld_str(&n, 7, "com.microsoft");
    // direction = "forward"
    fld_str(&a, 1, "direction");
    fld_bytes(&a, 4, "forward", 7);
    fld_varint(&a, 20, 3);                 // AttributeType.STRING
    fld_msg(&n, 5, &a);
    free(a.p); a = (Buf){0};
    // hidden_size = H
    fld_str(&a, 1, "hidden_size");
    fld_varint(&a, 3, (uint64_t)hidden);
    fld_varint(&a, 20, 2);                 // AttributeType.INT
    fld_msg(&n, 5, &a);
    free(a.p); a = (Buf){0};
    // input_forget = 0
    fld_str(&a, 1, "input_forget");
    fld_varint(&a, 3, 0);
    fld_varint(&a, 20, 2);
    fld_msg(&n, 5, &a);
    free(a.p);
    return n;
}

static void check_dqlstm(void) {
    const int H = 2;
    Shape sx = {{2, 2, 3}, 3}, sw = {{1, 3, 4 * 2}, 3};
    Shape sr = {{1, 2, 4 * 2}, 3}, sb = {{1, 8 * 2}, 2};
    Shape sl = {{2}, 1}, shc = {{1, 2, 2}, 3}, ssc = {{1, 8}, 2};
    Shape sy = {{2, 1, 2, 2}, 4}, syh = {{1, 2, 2}, 3};

    static const float xd[12] = {
        0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f,
        0.7f, -0.8f, 0.9f, 1.0f, 0.0f, -1.0f
    };
    static int8_t wq[24], rq[16];
    for (int i = 0; i < 24; i++) wq[i] = (int8_t)(i - 20);
    for (int i = 0; i < 16; i++) rq[i] = (int8_t)(i - 8);
    static const float ws[8] = { 0.02f, 0.03f, 0.04f, 0.05f,
                                 0.06f, 0.07f, 0.08f, 0.09f };
    static const float rs[8] = { 0.01f, 0.015f, 0.02f, 0.025f,
                                 0.03f, 0.035f, 0.04f, 0.045f };
    float bb[16];
    for (int i = 0; i < 16; i++) bb[i] = ((float)i - 7.5f) * 0.02f;
    static const int32_t lens[2] = { 2, 1 };
    static const float h0[4] = { 0.05f, -0.1f, 0.15f, 0.2f };
    static const float c0[4] = { -0.05f, 0.12f, 0.08f, -0.03f };
    static const int8_t z8[8] = { 0 };

    Buf tx = tensor_proto("X", ONNX_FLOAT, &sx, xd, sizeof xd);
    Buf tw = tensor_proto("Wq", ONNX_INT8, &sw, wq, sizeof wq);
    Buf tr = tensor_proto("Rq", ONNX_INT8, &sr, rq, sizeof rq);
    Buf tb = tensor_proto("B", ONNX_FLOAT, &sb, bb, sizeof bb);
    Buf tl = tensor_proto("lens", ONNX_INT32, &sl, lens, sizeof lens);
    Buf th = tensor_proto("h0", ONNX_FLOAT, &shc, h0, sizeof h0);
    Buf tc = tensor_proto("c0", ONNX_FLOAT, &shc, c0, sizeof c0);
    Buf tws = tensor_proto("ws", ONNX_FLOAT, &ssc, ws, sizeof ws);
    Buf twz = tensor_proto("wz", ONNX_INT8, &ssc, z8, sizeof z8);
    Buf trs = tensor_proto("rs", ONNX_FLOAT, &ssc, rs, sizeof rs);
    Buf trz = tensor_proto("rz", ONNX_INT8, &ssc, z8, sizeof z8);

    Buf in_x = value_info("X", ONNX_FLOAT, &sx);
    Buf in_h = value_info("h0", ONNX_FLOAT, &shc);
    Buf in_c = value_info("c0", ONNX_FLOAT, &shc);
    Buf out_y = value_info("Y", ONNX_FLOAT, &sy);
    Buf out_h = value_info("Yh", ONNX_FLOAT, &syh);
    Buf out_c = value_info("Yc", ONNX_FLOAT, &syh);

    const char *ins[12] = { "X", "Wq", "Rq", "B", "lens", "h0", "c0", "",
                            "ws", "wz", "rs", "rz" };
    Buf node = node_dqlstm(ins, 12, "Y", "Yh", "Yc", H);
    Buf graph = {0}, model = {0}, opset = {0}, opset2 = {0};
    fld_msg(&graph, 1, &node);
    Buf inits[11] = { tx, tw, tr, tb, tl, th, tc, tws, twz, trs, trz };
    for (int i = 0; i < 11; i++) fld_msg(&graph, 5, &inits[i]);
    Buf gins[3] = { in_x, in_h, in_c };
    for (int i = 0; i < 3; i++) fld_msg(&graph, 11, &gins[i]);
    Buf gouts[3] = { out_y, out_h, out_c };
    for (int i = 0; i < 3; i++) fld_msg(&graph, 12, &gouts[i]);
    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 17);
    fld_msg(&model, 8, &opset);
    fld_str(&opset2, 1, "com.microsoft");
    fld_varint(&opset2, 2, 1);
    fld_msg(&model, 8, &opset2);

    char *path = write_tmp(model.p, model.n);
    check(path != NULL, "dqlstm: temp file");
    if (!path) return;
    char err[256];
    OnnxModel *g = onnx_load(path, err, sizeof err);
    check(g != NULL, "dqlstm: model loads");
    OnnxExec *ex = g ? ox_create(g, err, sizeof err) : NULL;
    check(ex != NULL, "dqlstm: exec create");
    if (!ex) { if (g) onnx_free(g); unlink(path); free(path); return; }
    int64_t dx[3] = { 2, 2, 3 }, dh[3] = { 1, 2, 2 };
    check(ox_set_input(ex, "X", ONNX_FLOAT, dx, 3, xd) == 0, "dqlstm: input X");
    check(ox_set_input(ex, "h0", ONNX_FLOAT, dh, 3, h0) == 0, "dqlstm: input h0");
    check(ox_set_input(ex, "c0", ONNX_FLOAT, dh, 3, c0) == 0, "dqlstm: input c0");
    check(ox_run(ex, err, sizeof err) == 0, "dqlstm: run");

    static const float want_y[8] = {
        0.0098703578f, 0.064902999f, 0.082312457f, 0.062725887f,
        -0.020949755f, 0.016014863f, 0.0f, 0.0f
    };
    static const float want_h[4] = {
        -0.020949755f, 0.016014863f, 0.082312457f, 0.062725887f
    };
    static const float want_c[4] = {
        -0.049649499f, 0.037538268f, 0.16082284f, 0.11890508f
    };
    const OtTensor *y = ox_get(ex, "Y"), *oh = ox_get(ex, "Yh");
    const OtTensor *oc = ox_get(ex, "Yc");
    check(y && y->ndim == 4 && y->dim[0] == 2 && y->dim[1] == 1 &&
          y->dim[2] == 2 && y->dim[3] == 2 && y->nelem == 8,
          "dqlstm: Y shape");
    check(y && close_enough(y->data, want_y, 8), "dqlstm: Y values");
    check(oh && oh->ndim == 3 && oh->dim[0] == 1 && oh->dim[1] == 2 &&
          oh->dim[2] == 2 && close_enough(oh->data, want_h, 4),
          "dqlstm: Y_h values");
    check(oc && close_enough(oc->data, want_c, 4), "dqlstm: Y_c values");
    ox_free(ex);
    onnx_free(g);
    unlink(path);
    free(path);
}

// Standard ONNX LSTM: forward, gate order i/o/f/c, explicit initial h/c.
// Expected outputs come from onnxruntime for the same initializers/inputs.
static void check_lstm(void) {
    static const float xd[6] = {
        0.00123015337f, 0.298745543f, -0.274137855f,
        -0.89059186f, -0.454670787f, -0.991646528f
    };
    static const float wd[24] = {
        0.0601436011f, 1.34021521f, -0.492206514f,
        -0.620474875f, 0.489842057f, 0.356887013f,
        0.105414249f, -0.930468023f, -0.0292518232f,
        0.695303202f, -1.34421456f, -0.457615763f,
        -1.90122271f, -1.28953779f, -1.84173501f,
        -0.235091135f, -1.26744652f, 0.271264344f,
        0.156751081f, -0.18693094f, -2.51675963f,
        -0.538692892f, -0.0485009439f, 0.113308989f
    };
    static const float rd[16] = {
        -1.53013575f, -0.477753282f, -0.978519082f, -0.808837235f,
        1.06089866f, -0.807534695f, -0.0325217061f, 0.884389877f,
        -0.583600461f, -0.11170195f, 0.110464141f, 0.0637817755f,
        -1.22505581f, 0.0761402324f, 1.35882342f, -1.54714465f
    };
    static const float bd[16] = {
        0.859382689f, 0.119354025f, -0.641470373f, 2.00041652f,
        0.762259722f, -1.19928885f, 0.0745162293f, 0.576689601f,
        -0.188782126f, 0.682910264f, -0.0665173233f, 0.667247534f,
        1.43852258f, -0.675662279f, 0.203138605f, -0.463307589f
    };
    static const float h0[2] = { 0.127268419f, -1.18719459f };
    static const float c0[2] = { -0.579301596f, -0.196195975f };
    Shape sx = {{2, 1, 3}, 3}, sw = {{1, 8, 3}, 3}, sr = {{1, 8, 2}, 3};
    Shape sb = {{1, 16}, 2}, sh = {{1, 1, 2}, 3};
    Shape sy = {{2, 1, 1, 2}, 4};
    Buf tx = tensor_proto("X", ONNX_FLOAT, &sx, xd, sizeof xd);
    Buf tw = tensor_proto("W", ONNX_FLOAT, &sw, wd, sizeof wd);
    Buf tr = tensor_proto("R", ONNX_FLOAT, &sr, rd, sizeof rd);
    Buf tb = tensor_proto("B", ONNX_FLOAT, &sb, bd, sizeof bd);
    Buf in_x = value_info("X", ONNX_FLOAT, &sx);
    Buf in_h = value_info("h0", ONNX_FLOAT, &sh);
    Buf in_c = value_info("c0", ONNX_FLOAT, &sh);
    Buf out_y = value_info("Y", ONNX_FLOAT, &sy);
    Buf out_h = value_info("Yh", ONNX_FLOAT, &sh);
    Buf out_c = value_info("Yc", ONNX_FLOAT, &sh);

    Buf n = {0}, attr = {0};
    static const char *ins[7] = { "X", "W", "R", "B", "", "h0", "c0" };
    for (int i = 0; i < 7; i++) fld_str(&n, 1, ins[i]);
    fld_str(&n, 2, "Y");
    fld_str(&n, 2, "Yh");
    fld_str(&n, 2, "Yc");
    fld_str(&n, 3, "lstm");
    fld_str(&n, 4, "LSTM");
    fld_str(&attr, 1, "hidden_size");
    fld_varint(&attr, 3, 2);
    fld_varint(&attr, 20, 2);
    fld_msg(&n, 5, &attr);
    free(attr.p);

    Buf graph = {0}, model = {0}, opset = {0};
    fld_msg(&graph, 1, &n);
    Buf inits[4] = { tx, tw, tr, tb };
    for (int i = 0; i < 4; i++) fld_msg(&graph, 5, &inits[i]);
    Buf gins[3] = { in_x, in_h, in_c };
    for (int i = 0; i < 3; i++) fld_msg(&graph, 11, &gins[i]);
    Buf gouts[3] = { out_y, out_h, out_c };
    for (int i = 0; i < 3; i++) fld_msg(&graph, 12, &gouts[i]);
    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 17);
    fld_msg(&model, 8, &opset);

    char *path = write_tmp(model.p, model.n);
    check(path != NULL, "lstm: temp file");
    if (!path) return;
    char err[256];
    OnnxModel *g = onnx_load(path, err, sizeof err);
    check(g != NULL, "lstm: model loads");
    OnnxExec *ex = g ? ox_create(g, err, sizeof err) : NULL;
    check(ex != NULL, "lstm: exec create");
    if (!ex) { if (g) onnx_free(g); unlink(path); free(path); return; }
    int64_t dx[3] = { 2, 1, 3 }, dh[3] = { 1, 1, 2 };
    check(ox_set_input(ex, "X", ONNX_FLOAT, dx, 3, xd) == 0, "lstm: input X");
    check(ox_set_input(ex, "h0", ONNX_FLOAT, dh, 3, h0) == 0, "lstm: input h0");
    check(ox_set_input(ex, "c0", ONNX_FLOAT, dh, 3, c0) == 0, "lstm: input c0");
    check(ox_run(ex, err, sizeof err) == 0, "lstm: run");

    static const float want_y[4] = {
        -0.0251134615f, 0.526544213f, 0.147567436f, -0.0286773425f
    };
    static const float want_h[2] = { 0.147567436f, -0.0286773425f };
    static const float want_c[2] = { 0.518481493f, -0.0294853747f };
    const OtTensor *y = ox_get(ex, "Y"), *oh = ox_get(ex, "Yh");
    const OtTensor *oc = ox_get(ex, "Yc");
    check(y && y->ndim == 4 && y->dim[0] == 2 && y->dim[1] == 1 &&
          y->dim[2] == 1 && y->dim[3] == 2 && y->nelem == 4,
          "lstm: Y shape");
    check(y && close_enough(y->data, want_y, 4), "lstm: Y values");
    check(oh && oh->ndim == 3 && oh->nelem == 2 &&
          close_enough(oh->data, want_h, 2), "lstm: Y_h values");
    check(oc && oc->nelem == 2 && close_enough(oc->data, want_c, 2),
          "lstm: Y_c values");
    ox_free(ex);
    onnx_free(g);
    unlink(path);
    free(path);
}

// Flatten, Identity, Floor, Tile and broadcasting Expand in one graph.
static void check_extra_ops(void) {
    static const float xd[24] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
        12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
    };
    static const float fd[4] = { -1.2f, 1.8f, -0.1f, 5.0f };
    static const float td[4] = { 1, 2, 3, 4 };
    static const float ed[2] = { 7, 8 };
    static const int64_t trep[2] = { 2, 1 };
    static const int64_t eshp[4] = { 1, 1, 1, 3 };
    Shape sx = {{2, 3, 4}, 3}, sf = {{4}, 1}, st = {{2, 2}, 2};
    Shape se = {{1, 1, 2, 1}, 4}, sr = {{2}, 1}, ss = {{4}, 1};
    Shape sflat = {{2, 12}, 2}, sid = {{2, 12}, 2}, sfloor = {{4}, 1};
    Shape stile = {{4, 2}, 2}, sexp = {{1, 1, 2, 3}, 4};

    Buf tx = tensor_proto("x", ONNX_FLOAT, &sx, xd, sizeof xd);
    Buf tf = tensor_proto("f", ONNX_FLOAT, &sf, fd, sizeof fd);
    Buf tt = tensor_proto("t", ONNX_FLOAT, &st, td, sizeof td);
    Buf te = tensor_proto("e", ONNX_FLOAT, &se, ed, sizeof ed);
    Buf trep_t = tensor_proto("trep", ONNX_INT64, &sr, trep, sizeof trep);
    Buf eshp_t = tensor_proto("eshp", ONNX_INT64, &ss, eshp, sizeof eshp);
    Buf in_x = value_info("x", ONNX_FLOAT, &sx);
    Buf in_f = value_info("f", ONNX_FLOAT, &sf);
    Buf in_t = value_info("t", ONNX_FLOAT, &st);
    Buf in_e = value_info("e", ONNX_FLOAT, &se);
    Buf o_flat = value_info("flat", ONNX_FLOAT, &sflat);
    Buf o_id = value_info("id", ONNX_FLOAT, &sid);
    Buf o_floor = value_info("floor", ONNX_FLOAT, &sfloor);
    Buf o_tile = value_info("tile", ONNX_FLOAT, &stile);
    Buf o_exp = value_info("exp", ONNX_FLOAT, &sexp);

    Buf flat = node_int_attr("Flatten", "x", NULL, "flat", "axis", 1);
    Buf idn = node_ins("Identity", (const char *[]){ "flat" }, 1, "id");
    Buf flr = node_ins("Floor", (const char *[]){ "f" }, 1, "floor");
    Buf tile = node_ins("Tile", (const char *[]){ "t", "trep" }, 2, "tile");
    Buf exp = node_ins("Expand", (const char *[]){ "e", "eshp" }, 2, "exp");

    Buf graph = {0}, model = {0}, opset = {0};
    Buf nodes[5] = { flat, idn, flr, tile, exp };
    for (int i = 0; i < 5; i++) fld_msg(&graph, 1, &nodes[i]);
    Buf inits[6] = { tx, tf, tt, te, trep_t, eshp_t };
    for (int i = 0; i < 6; i++) fld_msg(&graph, 5, &inits[i]);
    Buf gins[4] = { in_x, in_f, in_t, in_e };
    for (int i = 0; i < 4; i++) fld_msg(&graph, 11, &gins[i]);
    Buf gouts[5] = { o_flat, o_id, o_floor, o_tile, o_exp };
    for (int i = 0; i < 5; i++) fld_msg(&graph, 12, &gouts[i]);
    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 17);
    fld_msg(&model, 8, &opset);

    char *path = write_tmp(model.p, model.n);
    check(path != NULL, "extra ops: temp file");
    if (!path) return;
    char err[256];
    OnnxModel *g = onnx_load(path, err, sizeof err);
    OnnxExec *ex = g ? ox_create(g, err, sizeof err) : NULL;
    check(ex != NULL, "extra ops: model loads");
    if (!ex) { if (g) onnx_free(g); unlink(path); free(path); return; }
    check(ox_run(ex, err, sizeof err) == 0, "extra ops: run");
    const OtTensor *flat_t = ox_get(ex, "flat");
    const OtTensor *id_t = ox_get(ex, "id");
    const OtTensor *flr_t = ox_get(ex, "floor");
    const OtTensor *tile_t = ox_get(ex, "tile");
    const OtTensor *exp_t = ox_get(ex, "exp");
    check(flat_t && flat_t->ndim == 2 && flat_t->dim[0] == 2 &&
          flat_t->dim[1] == 12 && close_enough(flat_t->data, xd, 24),
          "extra ops: Flatten axis=1");
    check(id_t && id_t->ndim == 2 && id_t->dim[0] == 2 && id_t->nelem == 24 &&
          close_enough(id_t->data, xd, 24), "extra ops: Identity");
    static const float want_floor[4] = { -2.0f, 1.0f, -1.0f, 5.0f };
    check(flr_t && flr_t->nelem == 4 &&
          close_enough(flr_t->data, want_floor, 4), "extra ops: Floor");
    static const float want_tile[8] = { 1, 2, 3, 4, 1, 2, 3, 4 };
    check(tile_t && tile_t->ndim == 2 && tile_t->dim[0] == 4 &&
          tile_t->dim[1] == 2 && close_enough(tile_t->data, want_tile, 8),
          "extra ops: Tile");
    static const float want_exp[6] = { 7, 7, 7, 8, 8, 8 };
    check(exp_t && exp_t->ndim == 4 && exp_t->dim[2] == 2 &&
          exp_t->dim[3] == 3 && close_enough(exp_t->data, want_exp, 6),
          "extra ops: Expand broadcast shape=1");
    ox_free(ex);
    onnx_free(g);
    unlink(path);
    free(path);
}


// ---- Silero v5.6 ops: Gemm, Col2Im, AveragePool, ScatterElements, f64 ----

static Buf attr_int(const char *name, int64_t v) {
    Buf a = {0};
    fld_str(&a, 1, name);
    fld_varint(&a, 3, (uint64_t)v);
    fld_varint(&a, 20, 2);                 // AttributeType.INT
    return a;
}
static Buf attr_ints(const char *name, const int64_t *v, int n) {
    Buf a = {0};
    fld_str(&a, 1, name);
    for (int i = 0; i < n; i++) fld_varint(&a, 8, (uint64_t)v[i]);
    fld_varint(&a, 20, 7);                 // AttributeType.INTS
    return a;
}
static Buf attr_str(const char *name, const char *s) {
    Buf a = {0};
    fld_str(&a, 1, name);
    fld_bytes(&a, 4, s, strlen(s));
    fld_varint(&a, 20, 3);                 // AttributeType.STRING
    return a;
}
static Buf node_with_attrs(const char *op, const char *const *in, int nin,
                           const char *out, Buf *attrs, int na) {
    Buf n = {0};
    for (int i = 0; i < nin; i++) fld_str(&n, 1, in[i]);
    fld_str(&n, 2, out);
    fld_str(&n, 3, "n");
    fld_str(&n, 4, op);
    for (int i = 0; i < na; i++) fld_msg(&n, 5, &attrs[i]);
    return n;
}
static Buf model_from(const Buf *nodes, int nn, Buf *inits, int ni,
                      Buf *gins, int ngi, Buf *gouts, int ngo) {
    Buf graph = {0}, model = {0}, opset = {0};
    for (int i = 0; i < nn; i++) fld_msg(&graph, 1, &nodes[i]);
    for (int i = 0; i < ni; i++) fld_msg(&graph, 5, &inits[i]);
    for (int i = 0; i < ngi; i++) fld_msg(&graph, 11, &gins[i]);
    for (int i = 0; i < ngo; i++) fld_msg(&graph, 12, &gouts[i]);
    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 18);
    fld_msg(&model, 8, &opset);
    free(graph.p); free(opset.p);
    return model;
}

static void check_silero_ops(void) {
    // One float graph covering every new operator with hand-computed output.
    static const float xd[6] = { -1.5f, 2.5f, -0.5f, 4.2f, -3.7f, 0.5f };
    static const float md[3] = { 0.0f, 3.0f, -1.0f };
    static const float apd[5] = { 1, 2, 3, 4, 5 };
    static const float sdd[6] = { 1, 2, 3, 4, 5, 6 };
    static const int64_t sid[3] = { 1, 0, 2 };
    static const float sud[3] = { 10, 20, 30 };
    static const float gad[6] = { 1, 2, 3, 4, 5, 6 };
    static const float gbd[6] = { 1, 0, 1, 0, 1, 1 };
    static const float gcd[2] = { 0.5f, -0.5f };
    static const float cid[18] = { 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                   10, 11, 12, 13, 14, 15, 16, 17, 18 };
    static const int64_t imgd[2] = { 4, 3 }, blkd[2] = { 2, 1 };
    Shape sx = {{2, 3}, 2}, sm = {{3}, 1}, sap = {{1, 1, 5}, 3};
    Shape ssi = {{1, 3}, 2}, sg = {{2, 3}, 2}, sgc = {{2}, 1};
    Shape sci = {{1, 2, 9}, 3}, s2 = {{2}, 1}, so23 = {{2, 3}, 2};
    Shape sapo = {{1, 1, 2}, 3}, sgemm = {{2, 2}, 2};
    Shape sc2i = {{1, 1, 4, 3}, 4};

    Buf timg = tensor_proto("img", ONNX_INT64, &s2, imgd, sizeof imgd);
    Buf tblk = tensor_proto("blk", ONNX_INT64, &s2, blkd, sizeof blkd);

    Buf in_x = value_info("x", ONNX_FLOAT, &sx);
    Buf in_m = value_info("m", ONNX_FLOAT, &sm);
    Buf in_ap = value_info("ap", ONNX_FLOAT, &sap);
    Buf in_sd = value_info("sd", ONNX_FLOAT, &so23);
    Buf in_si = value_info("si", ONNX_INT64, &ssi);
    Buf in_su = value_info("su", ONNX_FLOAT, &ssi);
    Buf in_ga = value_info("ga", ONNX_FLOAT, &sg);
    Buf in_gb = value_info("gb", ONNX_FLOAT, &sg);
    Buf in_gc = value_info("gc", ONNX_FLOAT, &sgc);
    Buf in_ci = value_info("ci", ONNX_FLOAT, &sci);
    Buf o_abs = value_info("abs", ONNX_FLOAT, &so23);
    Buf o_rnd = value_info("rnd", ONNX_FLOAT, &so23);
    Buf o_sn = value_info("sn", ONNX_FLOAT, &so23);
    Buf o_cs = value_info("cs", ONNX_FLOAT, &so23);
    Buf o_mn = value_info("mn", ONNX_FLOAT, &so23);
    Buf o_mx = value_info("mx", ONNX_FLOAT, &so23);
    Buf o_ap = value_info("apool", ONNX_FLOAT, &sapo);
    Buf o_sc = value_info("scat", ONNX_FLOAT, &so23);
    Buf o_gm = value_info("gemm", ONNX_FLOAT, &sgemm);
    Buf o_c2 = value_info("c2i", ONNX_FLOAT, &sc2i);

    Buf n_abs = node_ins("Abs", (const char *[]){ "x" }, 1, "abs");
    Buf n_rnd = node_ins("Round", (const char *[]){ "x" }, 1, "rnd");
    Buf n_sin = node_ins("Sin", (const char *[]){ "x" }, 1, "sn");
    Buf n_cos = node_ins("Cos", (const char *[]){ "x" }, 1, "cs");
    Buf n_min = node_ins("Min", (const char *[]){ "x", "m" }, 2, "mn");
    Buf n_max = node_ins("Max", (const char *[]){ "x", "m" }, 2, "mx");
    Buf a_k = attr_ints("kernel_shape", (const int64_t[]){ 3 }, 1);
    Buf a_s = attr_ints("strides", (const int64_t[]){ 2 }, 1);
    Buf a_c = attr_int("count_include_pad", 1);
    Buf ap_attrs[3] = { a_k, a_s, a_c };
    Buf n_ap = node_with_attrs("AveragePool", (const char *[]){ "ap" }, 1,
                               "apool", ap_attrs, 3);
    Buf a_ax = attr_int("axis", 1);
    Buf a_rd = attr_str("reduction", "none");
    Buf sc_attrs[2] = { a_ax, a_rd };
    Buf n_sc = node_with_attrs("ScatterElements",
                               (const char *[]){ "sd", "si", "su" }, 3,
                               "scat", sc_attrs, 2);
    Buf a_tb = attr_int("transB", 1);
    Buf n_gm = node_with_attrs("Gemm",
                               (const char *[]){ "ga", "gb", "gc" }, 3,
                               "gemm", &a_tb, 1);
    Buf a_st = attr_ints("strides", (const int64_t[]){ 1, 1 }, 2);
    Buf a_pd = attr_ints("pads", (const int64_t[]){ 0, 0, 0, 0 }, 4);
    Buf a_dl = attr_ints("dilations", (const int64_t[]){ 1, 1 }, 2);
    Buf c2_attrs[3] = { a_st, a_pd, a_dl };
    Buf n_c2 = node_with_attrs("Col2Im",
                               (const char *[]){ "ci", "img", "blk" }, 3,
                               "c2i", c2_attrs, 3);

    Buf nodes[10] = { n_abs, n_rnd, n_sin, n_cos, n_min, n_max,
                      n_ap, n_sc, n_gm, n_c2 };
    Buf inits[2] = { timg, tblk };
    Buf gins[10] = { in_x, in_m, in_ap, in_sd, in_si, in_su,
                     in_ga, in_gb, in_gc, in_ci };
    Buf gouts[10] = { o_abs, o_rnd, o_sn, o_cs, o_mn, o_mx,
                      o_ap, o_sc, o_gm, o_c2 };
    Buf model = model_from(nodes, 10, inits, 2, gins, 10, gouts, 10);
    char *path = write_tmp(model.p, model.n);
    check(path != NULL, "silero ops: temp file");
    if (!path) return;
    char err[256];
    OnnxModel *g = onnx_load(path, err, sizeof err);
    OnnxExec *ex = g ? ox_create(g, err, sizeof err) : NULL;
    check(ex != NULL, "silero ops: model loads");
    if (!ex) { if (g) onnx_free(g); unlink(path); free(path); return; }
    ox_set_keep_all(ex, 1);
    int64_t dx[2] = { 2, 3 }, dm[1] = { 3 }, dap[3] = { 1, 1, 5 };
    int64_t dsi[2] = { 1, 3 }, dgc[1] = { 2 }, dci[3] = { 1, 2, 9 };
    ox_set_input(ex, "x", ONNX_FLOAT, dx, 2, xd);
    ox_set_input(ex, "m", ONNX_FLOAT, dm, 1, md);
    ox_set_input(ex, "ap", ONNX_FLOAT, dap, 3, apd);
    ox_set_input(ex, "sd", ONNX_FLOAT, dx, 2, sdd);
    ox_set_input(ex, "si", ONNX_INT64, dsi, 2, sid);
    ox_set_input(ex, "su", ONNX_FLOAT, dsi, 2, sud);
    ox_set_input(ex, "ga", ONNX_FLOAT, dx, 2, gad);
    ox_set_input(ex, "gb", ONNX_FLOAT, dx, 2, gbd);
    ox_set_input(ex, "gc", ONNX_FLOAT, dgc, 1, gcd);
    ox_set_input(ex, "ci", ONNX_FLOAT, dci, 3, cid);
    check(ox_run(ex, err, sizeof err) == 0, "silero ops: run");
    float want_sn[6], want_cs[6];
    for (int i = 0; i < 6; i++) { want_sn[i] = sinf(xd[i]); want_cs[i] = cosf(xd[i]); }
    static const float want_abs[6] = { 1.5f, 2.5f, 0.5f, 4.2f, 3.7f, 0.5f };
    static const float want_rnd[6] = { -2, 2, 0, 4, -4, 0 };
    static const float want_mn[6] = { -1.5f, 2.5f, -1.0f, 0.0f, -3.7f, -1.0f };
    static const float want_mx[6] = { 0.0f, 3.0f, -0.5f, 4.2f, 3.0f, 0.5f };
    static const float want_ap[2] = { 2.0f, 4.0f };
    static const float want_sc[6] = { 20, 10, 30, 4, 5, 6 };
    static const float want_gm[4] = { 4.5f, 4.5f, 10.5f, 10.5f };
    static const float want_c2[12] = { 1, 2, 3, 14, 16, 18,
                                       20, 22, 24, 16, 17, 18 };
    const OtTensor *t;
    t = ox_get(ex, "abs");
    check(t && close_enough(t->data, want_abs, 6), "silero ops: Abs");
    t = ox_get(ex, "rnd");
    check(t && close_enough(t->data, want_rnd, 6),
          "silero ops: Round (ties to even)");
    t = ox_get(ex, "sn");
    check(t && close_enough(t->data, want_sn, 6), "silero ops: Sin");
    t = ox_get(ex, "cs");
    check(t && close_enough(t->data, want_cs, 6), "silero ops: Cos");
    t = ox_get(ex, "mn");
    check(t && close_enough(t->data, want_mn, 6),
          "silero ops: Min broadcast");
    t = ox_get(ex, "mx");
    check(t && close_enough(t->data, want_mx, 6),
          "silero ops: Max broadcast");
    t = ox_get(ex, "apool");
    check(t && t->ndim == 3 && t->dim[2] == 2 &&
          close_enough(t->data, want_ap, 2), "silero ops: AveragePool");
    t = ox_get(ex, "scat");
    check(t && close_enough(t->data, want_sc, 6),
          "silero ops: ScatterElements");
    t = ox_get(ex, "gemm");
    check(t && t->ndim == 2 && t->dim[0] == 2 && t->dim[1] == 2 &&
          close_enough(t->data, want_gm, 4), "silero ops: Gemm transB+bias");
    t = ox_get(ex, "c2i");
    check(t && t->ndim == 4 && t->dim[2] == 4 && t->dim[3] == 3 &&
          close_enough(t->data, want_c2, 12), "silero ops: Col2Im");
    ox_free(ex);
    onnx_free(g);
    unlink(path);
    free(path);

    // Double precision: Cast f32<->f64, Sub, Div and MatMul (the vocoder's
    // iSTFT runs its DFT in f64).
    {
        static const float ffd[4] = { 1.5f, -2.25f, 0.5f, 4.0f };
        static const double d1d[4] = { 2, 4, 1, 8 };
        static const double c1d[4] = { 0.5, -0.25, 0.5, 1.0 };
        static const double c2d[4] = { 2, 4, 0.5, 2.0 };
        static const double dwd[4] = { 1, 2, 3, 4 };
        Shape s22 = {{2, 2}, 2};
        Buf tc1 = tensor_proto("c1", ONNX_DOUBLE, &s22, c1d, sizeof c1d);
        Buf tc2 = tensor_proto("c2", ONNX_DOUBLE, &s22, c2d, sizeof c2d);
        Buf tdw = tensor_proto("dw", ONNX_DOUBLE, &s22, dwd, sizeof dwd);
        Buf in_ff = value_info("ff", ONNX_FLOAT, &s22);
        Buf in_d1 = value_info("d1", ONNX_DOUBLE, &s22);
        Buf o_fd = value_info("fd", ONNX_DOUBLE, &s22);
        Buf o_sd = value_info("subd", ONNX_DOUBLE, &s22);
        Buf o_dv = value_info("divd", ONNX_DOUBLE, &s22);
        Buf o_bf = value_info("backf", ONNX_FLOAT, &s22);
        Buf o_mm = value_info("mmd", ONNX_DOUBLE, &s22);
        Buf o_d1f = value_info("d1f", ONNX_FLOAT, &s22);
        Buf a_to_d = attr_int("to", ONNX_DOUBLE);
        Buf a_to_f = attr_int("to", ONNX_FLOAT);
        Buf n_fd = node_with_attrs("Cast", (const char *[]){ "ff" }, 1,
                                   "fd", &a_to_d, 1);
        Buf n_sub = node_ins("Sub", (const char *[]){ "fd", "c1" }, 2, "subd");
        Buf n_div = node_ins("Div", (const char *[]){ "subd", "c2" }, 2, "divd");
        Buf n_bf = node_with_attrs("Cast", (const char *[]){ "divd" }, 1,
                                   "backf", &a_to_f, 1);
        Buf n_mm = node_ins("MatMul", (const char *[]){ "d1", "dw" }, 2, "mmd");
        Buf n_d1f = node_with_attrs("Cast", (const char *[]){ "d1" }, 1,
                                    "d1f", &a_to_f, 1);
        Buf nodes[6] = { n_fd, n_sub, n_div, n_bf, n_mm, n_d1f };
        Buf inits[3] = { tc1, tc2, tdw };
        Buf gins[2] = { in_ff, in_d1 };
        Buf gouts[6] = { o_fd, o_sd, o_dv, o_bf, o_mm, o_d1f };
        Buf model = model_from(nodes, 6, inits, 3, gins, 2, gouts, 6);
        char *path = write_tmp(model.p, model.n);
        check(path != NULL, "silero f64: temp file");
        if (!path) { free(model.p); return; }
        char err[256];
        OnnxModel *g = onnx_load(path, err, sizeof err);
        OnnxExec *ex = g ? ox_create(g, err, sizeof err) : NULL;
        check(ex != NULL, "silero f64: model loads");
        if (ex) {
            ox_set_keep_all(ex, 1);
            int64_t d22[2] = { 2, 2 };
            ox_set_input(ex, "ff", ONNX_FLOAT, d22, 2, ffd);
            ox_set_input(ex, "d1", ONNX_DOUBLE, d22, 2, d1d);
            check(ox_run(ex, err, sizeof err) == 0, "silero f64: run");
            const OtTensor *t;
            t = ox_get(ex, "subd");
            check(t && t->dtype == ONNX_DOUBLE && t->nelem == 4 &&
                  ((const double *)t->data)[0] == 1.0 &&
                  ((const double *)t->data)[1] == -2.0 &&
                  ((const double *)t->data)[2] == 0.0 &&
                  ((const double *)t->data)[3] == 3.0,
                  "silero f64: Cast+Sub");
            t = ox_get(ex, "divd");
            check(t && t->dtype == ONNX_DOUBLE &&
                  ((const double *)t->data)[0] == 0.5 &&
                  ((const double *)t->data)[1] == -0.5 &&
                  ((const double *)t->data)[3] == 1.5,
                  "silero f64: Div");
            t = ox_get(ex, "backf");
            check(t && t->dtype == ONNX_FLOAT &&
                  close_enough(t->data, (const float[]){ 0.5f, -0.5f, 0, 1.5f }, 4),
                  "silero f64: Cast back to f32");
            t = ox_get(ex, "mmd");
            check(t && t->dtype == ONNX_DOUBLE &&
                  ((const double *)t->data)[0] == 14 &&
                  ((const double *)t->data)[1] == 20 &&
                  ((const double *)t->data)[2] == 25 &&
                  ((const double *)t->data)[3] == 34,
                  "silero f64: MatMul");
            t = ox_get(ex, "d1f");
            check(t && close_enough(t->data, (const float[]){ 2, 4, 1, 8 }, 4),
                  "silero f64: Cast f64 to f32");
            ox_free(ex);
        }
        if (g) onnx_free(g);
        unlink(path);
        free(path);
        free(model.p);
    }

    // Large f64 elementwise arrays cross the parallel threshold (>=65536):
    // the f32 SIMD/worker path must never be used for doubles.
    {
        enum { LN = 256 * 256 };
        double *da = malloc(LN * sizeof *da);
        double *db = malloc(LN * sizeof *db);
        double *want_sub = malloc(LN * sizeof *want_sub);
        double *want_div = malloc(LN * sizeof *want_div);
        if (!da || !db || !want_sub || !want_div) {
            check(0, "silero f64 large: alloc");
        } else {
            for (int i = 0; i < LN; i++) {
                da[i] = (double)(i % 97) * 0.125 - 3.0;
                db[i] = (double)(i % 41) * 0.25 + 1.0;
                want_sub[i] = da[i] - db[i];
                want_div[i] = want_sub[i] / db[i];
            }
            Shape sbig = {{256, 256}, 2};
            Buf ta = tensor_proto("a", ONNX_DOUBLE, &sbig, da, LN * sizeof *da);
            Buf tb = tensor_proto("b", ONNX_DOUBLE, &sbig, db, LN * sizeof *db);
            Buf in_a = value_info("a", ONNX_DOUBLE, &sbig);
            Buf in_b = value_info("b", ONNX_DOUBLE, &sbig);
            Buf o_s = value_info("sub", ONNX_DOUBLE, &sbig);
            Buf o_d = value_info("div", ONNX_DOUBLE, &sbig);
            Buf n_sub = node_ins("Sub", (const char *[]){ "a", "b" }, 2, "sub");
            Buf n_div = node_ins("Div", (const char *[]){ "sub", "b" }, 2, "div");
            Buf nodes[2] = { n_sub, n_div };
            Buf inits[2] = { ta, tb };
            Buf gins[2] = { in_a, in_b };
            Buf gouts[2] = { o_s, o_d };
            Buf model = model_from(nodes, 2, inits, 2, gins, 2, gouts, 2);
            char *path = write_tmp(model.p, model.n);
            check(path != NULL, "silero f64 large: temp file");
            if (path) {
                char err[256];
                OnnxModel *g = onnx_load(path, err, sizeof err);
                OnnxExec *ex = g ? ox_create(g, err, sizeof err) : NULL;
                check(ex != NULL, "silero f64 large: model loads");
                if (ex) {
                    check(ox_run(ex, err, sizeof err) == 0,
                          "silero f64 large: run");
                    const OtTensor *ts = ox_get(ex, "sub");
                    const OtTensor *td = ox_get(ex, "div");
                    int ok_s = ts && ts->dtype == ONNX_DOUBLE &&
                               ts->nelem == LN, ok_d = td && td->dtype == ONNX_DOUBLE &&
                               td->nelem == LN;
                    if (ok_s) {
                        const double *p = ts->data;
                        for (int i = 0; i < LN; i++)
                            if (fabs(p[i] - want_sub[i]) > 1e-12) { ok_s = 0; break; }
                    }
                    if (ok_d) {
                        const double *p = td->data;
                        for (int i = 0; i < LN; i++)
                            if (fabs(p[i] - want_div[i]) > 1e-12) { ok_d = 0; break; }
                    }
                    check(ok_s, "silero f64 large: Sub values");
                    check(ok_d, "silero f64 large: Div values");
                    ox_free(ex);
                }
                if (g) onnx_free(g);
                unlink(path);
                free(path);
                free(model.p);
            }
        }
        free(da); free(db); free(want_sub); free(want_div);
    }
}


// ---- CPU fast paths: SIMD elementwise, MI packing, alias views ------------

#define MIF_M 5
#define MIF_K 37
#define MIF_N 140

static uint8_t mif_a[MIF_M][MIF_K];
static int8_t mif_b[MIF_K][MIF_N];

static int mif_check(const OtTensor *t, const uint8_t *a, const int8_t *b) {
    if (!t || t->dtype != ONNX_INT32 || t->ndim != 2 ||
        t->dim[0] != MIF_M || t->dim[1] != MIF_N ||
        t->nelem != (size_t)(MIF_M * MIF_N))
        return 0;
    const int32_t *got = t->data;
    for (int i = 0; i < MIF_M; i++)
        for (int j = 0; j < MIF_N; j++) {
            int32_t want = 0;
            for (int k = 0; k < MIF_K; k++) {
                int32_t av = (int32_t)a[i * MIF_K + k] - (int32_t)137;
                int32_t bv = (int32_t)b[k * MIF_N + j] - (int32_t)-7;
                want += av * bv;
            }
            if (got[i * MIF_N + j] != want) {
                printf("  mi fast [%d,%d] got %d want %d\n",
                       i, j, got[i * MIF_N + j], want);
                return 0;
            }
        }
    return 1;
}

static void check_mi_fast(void) {
    static uint8_t mif_a2[MIF_M][MIF_K];
    static const uint8_t az = 137;
    static const int8_t bz = -7;
    for (int i = 0; i < MIF_M; i++)
        for (int k = 0; k < MIF_K; k++) {
            mif_a[i][k] = (uint8_t)((i * 73 + k * 19 + 250) % 256);
            mif_a2[i][k] = (uint8_t)((i * 29 + k * 41 + 200) % 256);
        }
    mif_a[0][0] = 255;
    mif_a[MIF_M - 1][MIF_K - 1] = 0;
    mif_a2[0][0] = 0;
    mif_a2[MIF_M - 1][MIF_K - 1] = 255;
    for (int k = 0; k < MIF_K; k++)
        for (int j = 0; j < MIF_N; j++)
            mif_b[k][j] = (int8_t)((k * 31 + j * 17 + 5) % 256 - 128);
    mif_b[0][0] = -128;
    mif_b[0][1] = 127;
    mif_b[MIF_K - 1][MIF_N - 1] = -128;
    mif_b[MIF_K - 1][MIF_N - 2] = 127;

    Shape sa = {{MIF_M, MIF_K}, 2}, sb = {{MIF_K, MIF_N}, 2};
    Shape ss = {{1}, 1}, so = {{MIF_M, MIF_N}, 2};
    Buf in_a = value_info("fa", ONNX_UINT8, &sa);
    Buf out_o = value_info("fo", ONNX_INT32, &so);
    Buf w_b = tensor_proto("fb", ONNX_INT8, &sb, mif_b, sizeof mif_b);
    Buf w_az = tensor_proto("faz", ONNX_UINT8, &ss, &az, 1);
    Buf w_bz = tensor_proto("fbz", ONNX_INT8, &ss, &bz, 1);
    const char *ins[4] = { "fa", "fb", "faz", "fbz" };
    Buf node = node_ins("MatMulInteger", ins, 4, "fo");
    Buf graph = {0}, model = {0}, opset = {0};
    fld_msg(&graph, 1, &node);
    fld_msg(&graph, 5, &w_b);
    fld_msg(&graph, 5, &w_az);
    fld_msg(&graph, 5, &w_bz);
    fld_msg(&graph, 11, &in_a);
    fld_msg(&graph, 12, &out_o);
    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 13);
    fld_msg(&model, 8, &opset);

    char *path = write_tmp(model.p, model.n);
    check(path != NULL, "mi fast: temp file");
    if (path) {
        char err[256];
        OnnxModel *g = onnx_load(path, err, sizeof err);
        OnnxExec *ex = g ? ox_create(g, err, sizeof err) : NULL;
        check(ex != NULL, "mi fast: model loads");
        if (ex) {
            int64_t da[2] = { MIF_M, MIF_K };
            check(ox_set_input(ex, "fa", ONNX_UINT8, da, 2, mif_a) == 0,
                  "mi fast: input A");
            check(ox_run(ex, err, sizeof err) == 0, "mi fast: first run");
            check(mif_check(ox_get(ex, "fo"), &mif_a[0][0], &mif_b[0][0]),
                  "mi fast: values K=37 N=140 multi-panel scalar zp");
            check(ox_run(ex, err, sizeof err) == 0, "mi fast: cached rerun");
            check(mif_check(ox_get(ex, "fo"), &mif_a[0][0], &mif_b[0][0]),
                  "mi fast: cached values");
            check(ox_set_input(ex, "fa", ONNX_UINT8, da, 2, mif_a2) == 0,
                  "mi fast: input A2");
            check(ox_run(ex, err, sizeof err) == 0, "mi fast: rerun new A");
            check(mif_check(ox_get(ex, "fo"), &mif_a2[0][0], &mif_b[0][0]),
                  "mi fast: cached weights with new A");
            const char *old = getenv("KEPLER_MI_CACHE");
            char saved[64] = {0};
            int had = old && strlen(old) < sizeof saved;
            if (had) strcpy(saved, old);
            setenv("KEPLER_MI_CACHE", "0", 1);
            check(ox_run(ex, err, sizeof err) == 0, "mi fast: cache off run");
            check(mif_check(ox_get(ex, "fo"), &mif_a2[0][0], &mif_b[0][0]),
                  "mi fast: uncached values");
            if (had) setenv("KEPLER_MI_CACHE", saved, 1);
            else unsetenv("KEPLER_MI_CACHE");
            ox_free(ex);
        }
        if (g) onnx_free(g);
        unlink(path);
        free(path);
    }
    free(in_a.p); free(out_o.p); free(w_b.p); free(w_az.p); free(w_bz.p);
    free(node.p); free(graph.p); free(opset.p); free(model.p);
}

static void check_ew_fast(void) {
    enum { ER = 3, EC = 2, EK = 7, EN = ER * EC * EK };
    static const char *on[13] = {
        "ew1", "ew2", "ew3", "ew4", "ew5", "ew6", "ew7",
        "ew8", "ew9", "ew10", "ew11", "ew12", "ew13"
    };
    static const char *ops[13] = {
        "Sub", "Sub", "Div", "Div", "Sub", "Sub", "Sub",
        "Sub", "Div", "Div", "Mul", "Add", "Sub"
    };
    static const char *lhs[13] = {
        "fa", "frow", "fa", "fs", "fcol", "fa", "fa",
        "fb", "fa", "fb", "fa", "fper", "fper"
    };
    static const char *rhs[13] = {
        "frow", "fa", "fs", "fa", "fa", "fcol", "fb",
        "fa", "fb", "fa", "fper", "fa", "fa"
    };
    float fa[EN], fb[EN], frow[EK], fper[EC][EK], fcol[ER][EC];
    float want[13][EN];
    for (int i = 0; i < EN; i++) {
        fa[i] = (float)((i % 9) - 4.5f) * 0.4f;
        fb[i] = (float)(((i * 5 + 1) % 11) - 5.5f) * 0.3f;
    }
    for (int k = 0; k < EK; k++)
        frow[k] = (float)((k % 5) - 2.3f) * 0.6f;
    for (int c = 0; c < EC; c++)
        for (int k = 0; k < EK; k++)
            fper[c][k] = (float)(((c * 7 + k) % 9) - 4.3f) * 0.5f;
    for (int r = 0; r < ER; r++)
        for (int c = 0; c < EC; c++)
            fcol[r][c] = (float)(((r * 3 + c) % 7) - 2.7f) * 0.7f;
    const float fs[1] = { 1.7f };
    for (int r = 0; r < ER; r++)
        for (int c = 0; c < EC; c++)
            for (int k = 0; k < EK; k++) {
                int i = (r * EC + c) * EK + k;
                float a = fa[i], b = fb[i], row = frow[k];
                float per = fper[c][k], col = fcol[r][c], s = fs[0];
                want[0][i] = a - row;
                want[1][i] = row - a;
                want[2][i] = a / s;
                want[3][i] = s / a;
                want[4][i] = col - a;
                want[5][i] = a - col;
                want[6][i] = a - b;
                want[7][i] = b - a;
                want[8][i] = a / b;
                want[9][i] = b / a;
                want[10][i] = a * per;
                want[11][i] = per + a;
                want[12][i] = per - a;
            }

    Shape sa = {{ER, EC, EK}, 3}, swf = {{1, 1, EK}, 3};
    Shape swp = {{1, EC, EK}, 3}, swc = {{ER, EC, 1}, 3};
    Shape sws = {{1, 1, 1}, 3};
    Buf in_a = value_info("fa", ONNX_FLOAT, &sa);
    Buf w_b = tensor_proto("fb", ONNX_FLOAT, &sa, fb, sizeof fb);
    Buf w_row = tensor_proto("frow", ONNX_FLOAT, &swf, frow, sizeof frow);
    Buf w_per = tensor_proto("fper", ONNX_FLOAT, &swp, fper, sizeof fper);
    Buf w_col = tensor_proto("fcol", ONNX_FLOAT, &swc, fcol, sizeof fcol);
    Buf w_s = tensor_proto("fs", ONNX_FLOAT, &sws, fs, sizeof fs);
    Buf nodes[13], outs[13];
    for (int i = 0; i < 13; i++) {
        const char *ins[2] = { lhs[i], rhs[i] };
        nodes[i] = node_ins(ops[i], ins, 2, on[i]);
        outs[i] = value_info(on[i], ONNX_FLOAT, &sa);
    }
    Buf graph = {0}, model = {0}, opset = {0};
    for (int i = 0; i < 13; i++) fld_msg(&graph, 1, &nodes[i]);
    Buf inits[5] = { w_b, w_row, w_per, w_col, w_s };
    for (int i = 0; i < 5; i++) fld_msg(&graph, 5, &inits[i]);
    fld_msg(&graph, 11, &in_a);
    for (int i = 0; i < 13; i++) fld_msg(&graph, 12, &outs[i]);
    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 13);
    fld_msg(&model, 8, &opset);

    char *path = write_tmp(model.p, model.n);
    check(path != NULL, "ew fast: temp file");
    if (path) {
        char err[256];
        OnnxModel *g = onnx_load(path, err, sizeof err);
        OnnxExec *ex = g ? ox_create(g, err, sizeof err) : NULL;
        check(ex != NULL, "ew fast: model loads");
        if (ex) {
            int64_t da[3] = { ER, EC, EK };
            check(ox_set_input(ex, "fa", ONNX_FLOAT, da, 3, fa) == 0,
                  "ew fast: input");
            check(ox_run(ex, err, sizeof err) == 0, "ew fast: run");
            for (int i = 0; i < 13; i++) {
                const OtTensor *t = ox_get(ex, on[i]);
                char msg[96];
                int ok = t && t->dtype == ONNX_FLOAT && t->ndim == 3 &&
                         t->dim[0] == ER && t->dim[1] == EC &&
                         t->dim[2] == EK && t->nelem == EN &&
                         close_enough(t->data, want[i], EN);
                snprintf(msg, sizeof msg, "ew fast: %s %s", ops[i], on[i]);
                check(ok, msg);
            }
            ox_free(ex);
        }
        if (g) onnx_free(g);
        unlink(path);
        free(path);
    }
    free(in_a.p); free(w_b.p); free(w_row.p); free(w_per.p);
    free(w_col.p); free(w_s.p);
    for (int i = 0; i < 13; i++) {
        free(nodes[i].p); free(outs[i].p);
    }
    free(graph.p); free(opset.p); free(model.p);
}

static void check_shape_fast(void) {
    static const int64_t sl_start[3] = { 1, 0, 0 };
    static const int64_t sl_end[3] = { 3, 2, 2 };
    static const int64_t sl_axes[3] = { 0, 1, 2 };
    static const int64_t r_shape[2] = { 4, 3 };
    Shape ssl = {{4, 3, 2}, 3}, sslo = {{2, 2, 2}, 3};
    Shape six = {{2, 2, 3}, 3}, sifl = {{2, 6}, 2}, sir = {{4, 3}, 2};
    Shape s3 = {{3}, 1}, s2 = {{2}, 1};
    float sl_data[24], ix_data[12], ix2_data[12];
    for (int i = 0; i < 24; i++) sl_data[i] = (float)(i + 1);
    for (int i = 0; i < 12; i++) {
        ix_data[i] = (float)(100 + i);
        ix2_data[i] = (float)(200 - i);
    }
    Buf in_sl = value_info("sl", ONNX_FLOAT, &ssl);
    Buf in_ix = value_info("ix", ONNX_FLOAT, &six);
    Buf out_sl = value_info("slo", ONNX_FLOAT, &sslo);
    Buf out_id = value_info("iid", ONNX_FLOAT, &six);
    Buf out_fl = value_info("ifl", ONNX_FLOAT, &sifl);
    Buf out_rs = value_info("ir", ONNX_FLOAT, &sir);
    Buf w_start = tensor_proto("sstart", ONNX_INT64, &s3, sl_start, sizeof sl_start);
    Buf w_end = tensor_proto("send", ONNX_INT64, &s3, sl_end, sizeof sl_end);
    Buf w_axes = tensor_proto("saxes", ONNX_INT64, &s3, sl_axes, sizeof sl_axes);
    Buf w_rshape = tensor_proto("rshape", ONNX_INT64, &s2, r_shape, sizeof r_shape);
    const char *sl_in[4] = { "sl", "sstart", "send", "saxes" };
    Buf n_sl = node_ins("Slice", sl_in, 4, "slo");
    Buf n_id = node_ins("Identity", (const char *[]){ "ix" }, 1, "iid");
    Buf n_fl = node_int_attr("Flatten", "ix", NULL, "ifl", "axis", 1);
    char *rs_in[2] = { "ix", "rshape" };
    Buf n_rs = node_ins("Reshape", (const char *const *)rs_in, 2, "ir");
    Buf graph = {0}, model = {0}, opset = {0};
    fld_msg(&graph, 1, &n_sl);
    fld_msg(&graph, 1, &n_id);
    fld_msg(&graph, 1, &n_fl);
    fld_msg(&graph, 1, &n_rs);
    fld_msg(&graph, 5, &w_start);
    fld_msg(&graph, 5, &w_end);
    fld_msg(&graph, 5, &w_axes);
    fld_msg(&graph, 5, &w_rshape);
    fld_msg(&graph, 11, &in_sl);
    fld_msg(&graph, 11, &in_ix);
    fld_msg(&graph, 12, &out_sl);
    fld_msg(&graph, 12, &out_id);
    fld_msg(&graph, 12, &out_fl);
    fld_msg(&graph, 12, &out_rs);
    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 13);
    fld_msg(&model, 8, &opset);

    char *path = write_tmp(model.p, model.n);
    check(path != NULL, "shape fast: temp file");
    if (path) {
        char err[256];
        OnnxModel *g = onnx_load(path, err, sizeof err);
        OnnxExec *ex = g ? ox_create(g, err, sizeof err) : NULL;
        check(ex != NULL, "shape fast: model loads");
        if (ex) {
            int64_t dsl[3] = { 4, 3, 2 }, dix[3] = { 2, 2, 3 };
            check(ox_set_input(ex, "sl", ONNX_FLOAT, dsl, 3, sl_data) == 0,
                  "shape fast: slice input");
            check(ox_set_input(ex, "ix", ONNX_FLOAT, dix, 3, ix_data) == 0,
                  "shape fast: identity input");
            check(ox_run(ex, err, sizeof err) == 0, "shape fast: run");

            float want_sl[8];
            for (int r = 1; r < 3; r++)
                for (int c = 0; c < 2; c++)
                    for (int d = 0; d < 2; d++)
                        want_sl[((r - 1) * 2 + c) * 2 + d] =
                            sl_data[(r * 3 + c) * 2 + d];
            const OtTensor *t_sl = ox_get(ex, "slo");
            check(t_sl && t_sl->ndim == 3 && t_sl->dim[0] == 2 &&
                  t_sl->dim[1] == 2 && t_sl->dim[2] == 2 &&
                  close_enough(t_sl->data, want_sl, 8),
                  "shape fast: slice folds full trailing axis");
            const OtTensor *t_id = ox_get(ex, "iid");
            const OtTensor *t_fl = ox_get(ex, "ifl");
            const OtTensor *t_rs = ox_get(ex, "ir");
            const OtTensor *t_ix = ox_get(ex, "ix");
            check(t_id && t_fl && t_rs && t_ix && t_ix->data &&
                  t_id->data == t_ix->data && t_fl->data == t_ix->data &&
                  t_rs->data == t_ix->data &&
                  close_enough(t_id->data, ix_data, 12) &&
                  t_fl->ndim == 2 && t_fl->dim[0] == 2 && t_fl->dim[1] == 6 &&
                  t_rs->ndim == 2 && t_rs->dim[0] == 4 && t_rs->dim[1] == 3 &&
                  close_enough(t_fl->data, ix_data, 12) &&
                  close_enough(t_rs->data, ix_data, 12),
                  "shape fast: identity/flatten/reshape alias input");
            float *old_data = t_id ? (float *)t_id->data : NULL;
            check(ox_set_input(ex, "ix", ONNX_FLOAT, dix, 3, ix2_data) == 0,
                  "shape fast: rebind input");
            t_id = ox_get(ex, "iid");
            check(t_id && t_id->data == old_data &&
                  close_enough(t_id->data, ix_data, 12),
                  "shape fast: alias keeps old input alive across rebind");
            check(ox_run(ex, err, sizeof err) == 0, "shape fast: rerun");
            t_id = ox_get(ex, "iid");
            t_fl = ox_get(ex, "ifl");
            t_rs = ox_get(ex, "ir");
            t_ix = ox_get(ex, "ix");
            check(t_id && t_fl && t_rs && t_ix &&
                  t_id->data == t_ix->data && t_fl->data == t_ix->data &&
                  t_rs->data == t_ix->data &&
                  close_enough(t_id->data, ix2_data, 12) &&
                  close_enough(t_fl->data, ix2_data, 12) &&
                  close_enough(t_rs->data, ix2_data, 12),
                  "shape fast: rerun aliases new input");
            ox_free(ex);
        }
        if (g) onnx_free(g);
        unlink(path);
        free(path);
    }
    free(in_sl.p); free(in_ix.p); free(out_sl.p); free(out_id.p);
    free(out_fl.p); free(out_rs.p);
    free(w_start.p); free(w_end.p); free(w_axes.p); free(w_rshape.p);
    free(n_sl.p); free(n_id.p); free(n_fl.p); free(n_rs.p);
    free(graph.p); free(opset.p); free(model.p);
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
    check(ox_set_input(x, "erfin", ONNX_FLOAT, dc, 2, erf_in) == 0, "exec: erf input");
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
    check(ox_node_count(x) == 30, "exec: node count");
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

    // The elementwise/shape block is not only compared across backends: each
    // result is checked against a value computed here, so an axis mistake that
    // both the CPU and the GPU share still fails.
    {
        static const float cum[6] = { 1, 2, 3, 10, 20, 30 };
        const OtTensor *t;

        t = ox_get(x, "e_add");
        float w_add[6] = { 2, 4, 6, 20, 40, 60 };
        check(t && t->nelem == 6 && close_enough(t->data, w_add, 6),
              "exec: add values");

        t = ox_get(x, "e_sub");
        float w_sub[6] = { -1, 0, 1, 8, 18, 28 };
        check(t && close_enough(t->data, w_sub, 6), "exec: sub values");

        t = ox_get(x, "e_mul");
        check(t && close_enough(t->data, w_add, 6), "exec: mul values");

        t = ox_get(x, "e_div");
        float w_div[6] = { 0.5f, 1, 1.5f, 5, 10, 15 };
        check(t && close_enough(t->data, w_div, 6), "exec: div values");

        t = ox_get(x, "e_neg");
        float w_neg[6];
        for (int i = 0; i < 6; i++) w_neg[i] = -cum[i];
        check(t && close_enough(t->data, w_neg, 6), "exec: neg values");

        t = ox_get(x, "e_relu");
        check(t && close_enough(t->data, cum, 6), "exec: relu values");

        t = ox_get(x, "e_sqrt");
        float w_sqrt[6];
        for (int i = 0; i < 6; i++) w_sqrt[i] = sqrtf(cum[i]);
        check(t && close_enough(t->data, w_sqrt, 6), "exec: sqrt values");

        t = ox_get(x, "e_exp");
        float w_exp[6] = { expf(0.1f), expf(0.2f), expf(0.3f),
                           expf(0.4f), expf(0.5f), expf(0.6f) };
        check(t && close_enough(t->data, w_exp, 6), "exec: exp values");

        t = ox_get(x, "e_sig");
        float w_sig[6], w_tanh[6];
        for (int i = 0; i < 6; i++) {
            w_sig[i] = 1.0f / (1.0f + expf(-cum[i]));
            w_tanh[i] = tanhf(cum[i]);
        }
        check(t && close_enough(t->data, w_sig, 6), "exec: sigmoid values");
        t = ox_get(x, "e_tanh");
        check(t && close_enough(t->data, w_tanh, 6), "exec: tanh values");

        // Softmax over the last axis, one row at a time.
        t = ox_get(x, "e_soft");
        float w_soft[6];
        for (int r = 0; r < 2; r++) {
            double sum = 0;
            for (int c = 0; c < 3; c++) {
                w_soft[r * 3 + c] = expf(cum[r * 3 + c]);
                sum += w_soft[r * 3 + c];
            }
            for (int c = 0; c < 3; c++) w_soft[r * 3 + c] /= (float)sum;
        }
        check(t && close_enough(t->data, w_soft, 6), "exec: softmax values");

        t = ox_get(x, "e_rsum");
        float w_rsum[2] = { 6, 60 };
        check(t && t->nelem == 2 && close_enough(t->data, w_rsum, 2),
              "exec: reduce sum values");
        t = ox_get(x, "e_rmax");
        float w_rmax[2] = { 3, 30 };
        check(t && t->nelem == 2 && close_enough(t->data, w_rmax, 2),
              "exec: reduce max values");

        t = ox_get(x, "e_tr");
        float w_tr[6] = { 1, 10, 2, 20, 3, 30 };
        check(t && close_enough(t->data, w_tr, 6), "exec: transpose values");

        t = ox_get(x, "e_cat");
        check(t && close_enough(t->data, cum, 6) &&
              close_enough((const float *)t->data + 6, cum, 6),
              "exec: concat values");

        t = ox_get(x, "e_where");
        float w_where[6] = { 1, -2, 3, -10, 20, -30 };
        check(t && close_enough(t->data, w_where, 6), "exec: where values");

        t = ox_get(x, "e_cast");
        check(t && t->dtype == ONNX_INT32, "exec: cast dtype");
        if (t) {
            const int32_t *vc = t->data;
            check(t->nelem == 6 && vc[0] == 1 && vc[3] == 10 && vc[5] == 30,
                  "exec: cast values");
        }

        t = ox_get(x, "e_gath");
        float w_gath[6] = { 10, 20, 30, 1, 2, 3 };
        check(t && t->nelem == 6 && close_enough(t->data, w_gath, 6),
              "exec: gather values");

        t = ox_get(x, "e_slice");
        float w_slice[4] = { 2, 3, 20, 30 };
        check(t && t->nelem == 4 && close_enough(t->data, w_slice, 4),
              "exec: slice values");

        // Erf compares the device polynomial (A&S 7.1.26) against libm erff;
        // LayerNorm is computed here from the definition, including the
        // scale/bias that the kernel applies in its third pass.
        t = ox_get(x, "e_erf");
        float w_erf[6];
        for (int i = 0; i < 6; i++) w_erf[i] = erff(erf_in[i]);
        check(t && t->nelem == 6 && close_enough(t->data, w_erf, 6),
              "exec: erf values");

        t = ox_get(x, "e_ln");
        float w_ln[6];
        for (int r = 0; r < 2; r++) {
            const float *row = cum + r * 3;
            double mean = 0;
            for (int c = 0; c < 3; c++) mean += row[c];
            mean /= 3.0;
            double var = 0;
            for (int c = 0; c < 3; c++) {
                double d = row[c] - mean;
                var += d * d;
            }
            var /= 3.0;
            double inv = 1.0 / sqrt(var + 1e-5);
            for (int c = 0; c < 3; c++)
                w_ln[r * 3 + c] = (float)((row[c] - mean) * inv * ln_g[c] + ln_b[c]);
        }
        check(t && t->nelem == 6 && close_enough(t->data, w_ln, 6),
              "exec: layernorm values");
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
    // Keep the host result of every output, then run the same graph on the
    // device and compare them one by one. This is the CPU<->GPU conformance
    // sweep: operators the device declines still have to reproduce the CPU
    // values, and an operator it does run must agree numerically.
    static const char *out_names[] = {
        "m", "mi", "empty_t", "cum_out", "cvout", "rmout", "pwout",
        "e_add", "e_sub", "e_mul", "e_div", "e_neg", "e_relu", "e_sig",
        "e_tanh", "e_sqrt", "e_exp", "e_soft", "e_rsum", "e_rmax", "e_tr",
        "e_cat", "e_where", "e_cast", "e_gath", "e_slice", "e_erf", "e_ln",
    };
    enum { NOUT = (int)(sizeof out_names / sizeof out_names[0]) };
    Snap before[NOUT];
    memset(before, 0, sizeof before);
    for (int i = 0; i < NOUT; i++)
        before[i] = snap_out(ox_get(x, out_names[i]));
    if (ox_set_gpu(x, 1, gerr, sizeof gerr) == 0) {
        check(ox_run(x, err, sizeof err) == 0, "gpu: run");
        const OtTensor *gc = ox_get(x, "cvout");
        check(gc && close_enough(gc->data, cv_ref, 48), "gpu: conv matches cpu");
        for (int i = 0; i < NOUT; i++) {
            char what[128] = "", msg[160];
            int ok = snap_eq(ox_get(x, out_names[i]), &before[i], what, sizeof what);
            snprintf(msg, sizeof msg, "gpu: %s matches cpu%s%s", out_names[i],
                     ok ? "" : " (", ok ? "" : what);
            if (!ok) strncat(msg, ")", sizeof msg - strlen(msg) - 1);
            check(ok, msg);
        }
        char off[256];
        ox_set_gpu(x, 0, off, sizeof off);
    } else {
        printf("skip gpu checks: %s\n", gerr);
    }
    for (int i = 0; i < NOUT; i++) free(before[i].p);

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
    check_regressions();
    check_conv_fast();
    check_math_regressions();
    check_dqlstm();
    check_lstm();
    check_extra_ops();
    check_silero_ops();
    check_mi_fast();
    check_ew_fast();
    check_shape_fast();
    printf(fails ? "test_onnx_exec: %d failure(s)\n" : "test_onnx_exec: all checks passed\n", fails);
    return fails ? 1 : 0;
}
