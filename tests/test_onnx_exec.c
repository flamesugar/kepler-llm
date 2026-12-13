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
static Buf build_model(void) {
    Shape sa = {{1, 2, 2}, 3}, sw = {{4, 1}, 2};
    Shape sshape = {{2}, 1}, sm = {{2, 1}, 2};
    float w[4] = { 1.0f, 10.0f, 100.0f, 1000.0f };
    int64_t shape_r[2] = { 2, 4 };

    Buf shape_t = tensor_proto("shape_r", ONNX_INT64, &sshape, shape_r, sizeof shape_r);
    Buf w_t = tensor_proto("w", ONNX_FLOAT, &sw, w, sizeof w);
    Buf in_a = value_info("a", ONNX_FLOAT, &sa);
    Buf in_b = value_info("b", ONNX_FLOAT, &sa);
    Buf out_m = value_info("m", ONNX_FLOAT, &sm);

    Buf n_concat = node_int_attr("Concat", "a", "b", "c", "axis", -1);
    Buf n_reshape = node_int_attr("Reshape", "c", "shape_r", "r", NULL, 0);
    Buf n_matmul = node_int_attr("MatMul", "r", "w", "m", NULL, 0);

    Buf graph = {0}, model = {0}, opset = {0};
    fld_msg(&graph, 1, &n_concat);
    fld_msg(&graph, 1, &n_reshape);
    fld_msg(&graph, 1, &n_matmul);
    fld_msg(&graph, 5, &shape_t);
    fld_msg(&graph, 5, &w_t);
    fld_msg(&graph, 11, &in_a);
    fld_msg(&graph, 11, &in_b);
    fld_msg(&graph, 12, &out_m);

    fld_varint(&model, 1, 8);
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 17);
    fld_msg(&model, 8, &opset);

    free(shape_t.p); free(w_t.p); free(in_a.p); free(in_b.p); free(out_m.p);
    free(n_concat.p); free(n_reshape.p); free(n_matmul.p);
    free(graph.p); free(opset.p);
    return model;
}

static double close_enough(const float *got, const float *want, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (fabs((double)got[i] - (double)want[i]) > 1e-4) return 0;
    return 1;
}

int main(void) {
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
    check(ox_set_input(x, "a", ONNX_FLOAT, da, 3, a) == 0, "exec: input a");
    check(ox_set_input(x, "b", ONNX_FLOAT, da, 3, b) == 0, "exec: input b");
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

    ox_free(x);
    onnx_free(g);
    unlink(path);
    free(m.p);
    free(path);
    printf(fails ? "test_onnx_exec: %d failure(s)\n" : "test_onnx_exec: all checks passed\n", fails);
    return fails ? 1 : 0;
}
