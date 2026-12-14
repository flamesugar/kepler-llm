// test_onnx — hand-built ModelProto, no fixtures and no onnxruntime.
#include "onnx.h"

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
    b->p = np;
    b->cap = cap;
    return 0;
}

static int put(Buf *b, const void *p, size_t n) {
    if (grow(b, n)) return -1;
    memcpy(b->p + b->n, p, n);
    b->n += n;
    return 0;
}

static int varint(Buf *b, uint64_t v) {
    uint8_t tmp[10];
    int n = 0;
    do {
        tmp[n] = (uint8_t)(v & 0x7f);
        v >>= 7;
        if (v) tmp[n] |= 0x80;
        n++;
    } while (v);
    return put(b, tmp, (size_t)n);
}

static int tag(Buf *b, uint32_t field, uint32_t wire) {
    return varint(b, ((uint64_t)field << 3) | wire);
}

static int fld_varint(Buf *b, uint32_t field, uint64_t v) {
    return tag(b, field, 0) || varint(b, v);
}

static int fld_bytes(Buf *b, uint32_t field, const void *p, size_t n) {
    return tag(b, field, 2) || varint(b, n) || put(b, p, n);
}

static int fld_str(Buf *b, uint32_t field, const char *s) {
    return fld_bytes(b, field, s, strlen(s));
}

static int fld_msg(Buf *b, uint32_t field, const Buf *m) {
    return fld_bytes(b, field, m->p, m->n);
}

static Buf tensor_proto(void) {
    Buf t = {0}, dims = {0}, raw = {0};
    float w[2] = { 1.5f, -2.5f };
    varint(&dims, 2);
    fld_bytes(&t, 1, dims.p, dims.n);       // dims packed
    fld_varint(&t, 2, ONNX_FLOAT);
    fld_str(&t, 8, "w");
    put(&raw, w, sizeof w);
    fld_bytes(&t, 9, raw.p, raw.n);
    free(dims.p);
    free(raw.p);
    return t;
}

static Buf value_info(const char *name) {
    Buf v = {0}, shape = {0}, dim = {0}, tt = {0}, tp = {0};
    fld_varint(&dim, 1, 2);                 // dim_value
    fld_msg(&shape, 1, &dim);               // dim
    fld_varint(&tt, 1, ONNX_FLOAT);         // elem_type
    fld_msg(&tt, 2, &shape);                // shape
    fld_msg(&tp, 1, &tt);                   // tensor_type
    fld_str(&v, 1, name);
    fld_msg(&v, 2, &tp);
    free(dim.p); free(shape.p); free(tt.p); free(tp.p);
    return v;
}

static Buf model_proto(void) {
    Buf model = {0}, graph = {0}, node = {0}, attr = {0}, opset = {0};
    Buf init = tensor_proto();
    Buf in = value_info("x");
    Buf out = value_info("y");

    fld_str(&node, 1, "x");
    fld_str(&node, 2, "y");
    fld_str(&node, 3, "n0");
    fld_str(&node, 4, "Relu");
    fld_str(&attr, 1, "alpha");
    fld_varint(&attr, 3, 3);
    fld_varint(&attr, 20, 2);               // AttributeType.INT
    fld_msg(&node, 5, &attr);

    fld_msg(&graph, 1, &node);
    fld_msg(&graph, 5, &init);
    fld_msg(&graph, 11, &in);
    fld_msg(&graph, 12, &out);

    fld_varint(&model, 1, 8);               // ir_version
    fld_msg(&model, 7, &graph);
    fld_varint(&opset, 2, 17);
    fld_msg(&model, 8, &opset);

    free(node.p); free(attr.p); free(init.p); free(in.p); free(out.p);
    free(graph.p); free(opset.p);
    return model;
}

static char *write_tmp(const void *p, size_t n) {
    char *path = strdup("/tmp/kepler-onnx-XXXXXX");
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

int main(void) {
    Buf m = model_proto();
    check(m.n > 0, "build: model bytes");
    char *path = write_tmp(m.p, m.n);
    check(path != NULL, "build: temp file");

    char err[256];
    OnnxModel *g = onnx_load(path, err, sizeof err);
    check(g != NULL, "parse: valid model");
    if (g) {
        check(g->ir_version == 8, "parse: ir_version");
        check(g->opset == 17, "parse: opset");
        check(g->n_nodes == 1, "parse: node count");
        check(g->n_initializers == 1, "parse: initializer count");
        check(g->n_inputs == 1 && g->n_outputs == 1, "parse: io count");
        if (g->n_nodes == 1) {
            const OnnxNode *n = &g->nodes[0];
            check(n->op_type && !strcmp(n->op_type, "Relu"), "parse: op_type");
            check(n->n_inputs == 1 && !strcmp(n->inputs[0], "x"), "parse: input name");
            check(n->n_outputs == 1 && !strcmp(n->outputs[0], "y"), "parse: output name");
            const OnnxAttr *a = onnx_attr(n, "alpha");
            check(a != NULL, "parse: attribute found");
            check(a && a->type == 2 && a->i == 3, "parse: attribute value");
        }
        const OnnxTensor *t = onnx_initializer(g, "w");
        check(t != NULL, "parse: initializer lookup");
        check(t && t->dtype == ONNX_FLOAT, "parse: initializer dtype");
        check(t && t->n_dims == 1 && t->dims[0] == 2, "parse: initializer dims");
        check(t && t->raw_bytes == sizeof(float) * 2, "parse: initializer bytes");
        check(g->n_inputs == 1 && g->inputs[0].dtype == ONNX_FLOAT &&
              g->inputs[0].n_dims == 1 && g->inputs[0].dims[0] == 2,
              "parse: input shape");
        check(g->blob_mmapped == 1, "parse: weights are mapped, not copied");
        onnx_free(g);
    }

    // Mapping the same file again must work after the first handle is gone
    // (the page cache serves it; no state is left behind).
    OnnxModel *again = onnx_load(path, err, sizeof err);
    check(again != NULL, "parse: second load of the same file");
    if (again) onnx_free(again);

    check(onnx_dtype_size(ONNX_FLOAT) == 4, "dtype: f32 size");
    check(onnx_dtype_size(ONNX_INT8) == 1, "dtype: i8 size");
    check(!strcmp(onnx_dtype_name(ONNX_FLOAT16), "f16"), "dtype: f16 name");

    char *trunc = write_tmp(m.p, m.n / 2);
    OnnxModel *bad = trunc ? onnx_load(trunc, err, sizeof err) : NULL;
    check(trunc && !bad, "parse: truncated model rejected");
    if (bad) onnx_free(bad);
    if (trunc) { unlink(trunc); free(trunc); }

    const char junk[] = "definitely not protobuf";
    char *jp = write_tmp(junk, sizeof junk - 1);
    OnnxModel *jb = jp ? onnx_load(jp, err, sizeof err) : NULL;
    check(jp && !jb, "parse: junk rejected");
    if (jb) onnx_free(jb);
    if (jp) { unlink(jp); free(jp); }

    if (path) { unlink(path); free(path); }
    free(m.p);
    printf(fails ? "test_onnx: %d failure(s)\n" : "test_onnx: all checks passed\n", fails);
    return fails ? 1 : 0;
}
