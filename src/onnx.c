// onnx.c — minimal ONNX ModelProto reader (see include/onnx.h).
//
// We parse protobuf by hand: no libprotobuf, no generated code. Every read is
// checked against the buffer end, and unknown fields are skipped by wire type.
// This is the ingest half of T7.1/T7.2; the converter consumes the structures.
#include "onnx.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// ---- protobuf primitives --------------------------------------------------

typedef struct {
    const uint8_t *p, *end;
} Pb;

typedef struct {
    char *msg;
    size_t cap;
} Err;

static void seterr(Err *e, const char *fmt, ...) {
    if (!e || !e->msg || !e->cap || e->msg[0]) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->msg, e->cap, fmt, ap);
    va_end(ap);
}

static int pb_varint(Pb *b, uint64_t *out) {
    uint64_t v = 0;
    int shift = 0;
    while (b->p < b->end && shift <= 63) {
        uint8_t c = *b->p++;
        v |= (uint64_t)(c & 0x7f) << shift;
        if (!(c & 0x80)) { *out = v; return 0; }
        shift += 7;
    }
    return -1;
}

static int pb_tag(Pb *b, uint32_t *field, uint32_t *wire) {
    uint64_t v;
    if (pb_varint(b, &v)) return -1;
    *field = (uint32_t)(v >> 3);
    *wire = (uint32_t)(v & 7);
    return 0;
}

static int pb_len(Pb *b, const uint8_t **data, size_t *len) {
    uint64_t n;
    if (pb_varint(b, &n)) return -1;
    if (n > (uint64_t)(b->end - b->p)) return -1;
    *data = b->p;
    *len = (size_t)n;
    b->p += n;
    return 0;
}

static int pb_sub(Pb *b, Pb *sub) {
    const uint8_t *p;
    size_t n;
    if (pb_len(b, &p, &n)) return -1;
    sub->p = p;
    sub->end = p + n;
    return 0;
}

static int pb_skip(Pb *b, uint32_t wire) {
    uint64_t v;
    const uint8_t *p;
    size_t n;
    switch (wire) {
    case 0: return pb_varint(b, &v);
    case 1:
        if (b->end - b->p < 8) return -1;
        b->p += 8;
        return 0;
    case 2: return pb_len(b, &p, &n);
    case 5:
        if (b->end - b->p < 4) return -1;
        b->p += 4;
        return 0;
    default: return -1;
    }
}

static char *dup_bytes(const uint8_t *p, size_t n) {
    char *s = malloc(n + 1);
    if (!s) return NULL;
    if (n) memcpy(s, p, n);
    s[n] = 0;
    return s;
}

static int append_i64(int64_t **arr, size_t *n, int64_t v) {
    int64_t *np = realloc(*arr, (*n + 1) * sizeof *np);
    if (!np) return -1;
    *arr = np;
    np[(*n)++] = v;
    return 0;
}

static int append_i64_int(int64_t **arr, int *n, int64_t v) {
    int64_t *np = realloc(*arr, ((size_t)*n + 1) * sizeof *np);
    if (!np) return -1;
    *arr = np;
    np[(*n)++] = v;
    return 0;
}

static int append_f64(double **arr, size_t *n, double v) {
    double *np = realloc(*arr, (*n + 1) * sizeof *np);
    if (!np) return -1;
    *arr = np;
    np[(*n)++] = v;
    return 0;
}

static int parse_packed_varints(Pb *b, int64_t **arr, size_t *n) {
    while (b->p < b->end) {
        uint64_t v;
        if (pb_varint(b, &v)) return -1;
        if (append_i64(arr, n, (int64_t)v)) return -1;
    }
    return 0;
}

static int parse_packed_f32(Pb *b, double **arr, size_t *n) {
    if ((b->end - b->p) % 4) return -1;
    while (b->p < b->end) {
        uint32_t bits = (uint32_t)b->p[0] | (uint32_t)b->p[1] << 8 |
                        (uint32_t)b->p[2] << 16 | (uint32_t)b->p[3] << 24;
        b->p += 4;
        float f;
        memcpy(&f, &bits, sizeof f);
        if (append_f64(arr, n, f)) return -1;
    }
    return 0;
}

// ---- graph pieces ---------------------------------------------------------

static void tensor_free(OnnxTensor *t) {
    if (!t) return;
    free(t->name);
    free(t->dims);
    free(t->f32);
    free(t->i32);
    free(t->i64);
    memset(t, 0, sizeof *t);
}

static int parse_tensor(Pb *b, OnnxTensor *t, Err *e) {
    memset(t, 0, sizeof *t);
    while (b->p < b->end) {
        uint32_t f, w;
        if (pb_tag(b, &f, &w)) { seterr(e, "tensor: bad tag"); return -1; }
        switch (f) {
        case 1: {                         // dims, packed or repeated
            if (w == 0) {
                uint64_t v;
                if (pb_varint(b, &v)) goto bad;
                if (append_i64_int(&t->dims, &t->n_dims, (int64_t)v)) goto oom;
            } else if (w == 2) {
                const uint8_t *p; size_t n;
                if (pb_len(b, &p, &n)) goto bad;
                Pb sub = { p, p + n };
                while (sub.p < sub.end) {
                    uint64_t v;
                    if (pb_varint(&sub, &v)) goto bad;
                    if (append_i64_int(&t->dims, &t->n_dims, (int64_t)v)) goto oom;
                }
            } else goto bad;
            break;
        }
        case 2: {
            uint64_t v;
            if (w != 0 || pb_varint(b, &v)) goto bad;
            t->dtype = (int)v;
            break;
        }
        case 8: {
            const uint8_t *p; size_t n;
            if (w != 2 || pb_len(b, &p, &n)) goto bad;
            free(t->name);
            if (!(t->name = dup_bytes(p, n))) goto oom;
            break;
        }
        case 9: {
            const uint8_t *p; size_t n;
            if (w != 2 || pb_len(b, &p, &n)) goto bad;
            t->raw = p;
            t->raw_bytes = n;
            break;
        }
        case 4: {                         // float_data
            if (w == 5) {
                if (b->end - b->p < 4) goto bad;
                uint32_t bits = (uint32_t)b->p[0] | (uint32_t)b->p[1] << 8 |
                                (uint32_t)b->p[2] << 16 | (uint32_t)b->p[3] << 24;
                b->p += 4;
                float fv;
                memcpy(&fv, &bits, sizeof fv);
                float *nf = realloc(t->f32, (t->n_f32 + 1) * sizeof *nf);
                if (!nf) goto oom;
                t->f32 = nf;
                nf[t->n_f32++] = fv;
            } else if (w == 2) {
                const uint8_t *p; size_t n;
                if (pb_len(b, &p, &n) || n % 4) goto bad;
                for (size_t off = 0; off < n; off += 4) {
                    uint32_t bits = (uint32_t)p[off] | (uint32_t)p[off + 1] << 8 |
                                    (uint32_t)p[off + 2] << 16 | (uint32_t)p[off + 3] << 24;
                    float fv;
                    memcpy(&fv, &bits, sizeof fv);
                    float *nf = realloc(t->f32, (t->n_f32 + 1) * sizeof *nf);
                    if (!nf) goto oom;
                    t->f32 = nf;
                    nf[t->n_f32++] = fv;
                }
            } else goto bad;
            break;
        }
        case 5:                           // int32_data
        case 7: {                         // int64_data
            int64_t **dst = f == 5 ? NULL : &t->i64;
            size_t *dn = f == 5 ? NULL : &t->n_i64;
            if (w == 0 || w == 2) {
                const uint8_t *p = NULL; size_t n = 0;
                if (w == 2 && pb_len(b, &p, &n)) goto bad;
                Pb sub = w == 2 ? (Pb){ p, p + n } : *b;
                while (sub.p < sub.end) {
                    uint64_t v;
                    if (pb_varint(&sub, &v)) goto bad;
                    if (f == 5) {
                        int32_t *ni = realloc(t->i32, (t->n_i32 + 1) * sizeof *ni);
                        if (!ni) goto oom;
                        t->i32 = ni;
                        ni[t->n_i32++] = (int32_t)(int64_t)v;
                    } else {
                        int64_t *nv = realloc(*dst, (*dn + 1) * sizeof *nv);
                        if (!nv) goto oom;
                        *dst = nv;
                        nv[(*dn)++] = (int64_t)v;
                    }
                }
                if (w == 0) b->p = sub.p;
            } else goto bad;
            break;
        }
        default:
            if (pb_skip(b, w)) goto bad;
        }
    }
    return 0;
bad:
    seterr(e, "tensor: truncated or invalid field");
    return -1;
oom:
    seterr(e, "out of memory");
    return -1;
}

static void attr_free(OnnxAttr *a) {
    if (!a) return;
    free(a->name);
    free(a->s);
    free(a->ints);
    free(a->floats);
    if (a->t) { tensor_free(a->t); free(a->t); }
    memset(a, 0, sizeof *a);
}

static int parse_attr(Pb *b, OnnxAttr *a, Err *e) {
    memset(a, 0, sizeof *a);
    while (b->p < b->end) {
        uint32_t f, w;
        if (pb_tag(b, &f, &w)) goto bad;
        switch (f) {
        case 1: {
            const uint8_t *p; size_t n;
            if (w != 2 || pb_len(b, &p, &n)) goto bad;
            free(a->name);
            if (!(a->name = dup_bytes(p, n))) goto oom;
            break;
        }
        case 2: {
            if (w != 5 || b->end - b->p < 4) goto bad;
            uint32_t bits = (uint32_t)b->p[0] | (uint32_t)b->p[1] << 8 |
                            (uint32_t)b->p[2] << 16 | (uint32_t)b->p[3] << 24;
            b->p += 4;
            float fv;
            memcpy(&fv, &bits, sizeof fv);
            a->f = fv;
            break;
        }
        case 3: {
            uint64_t v;
            if (w != 0 || pb_varint(b, &v)) goto bad;
            a->i = (int64_t)v;
            break;
        }
        case 4: {
            const uint8_t *p; size_t n;
            if (w != 2 || pb_len(b, &p, &n)) goto bad;
            free(a->s);
            if (!(a->s = dup_bytes(p, n))) goto oom;
            a->s_len = n;
            break;
        }
        case 5: {
            Pb sub;
            if (w != 2 || pb_sub(b, &sub)) goto bad;
            if (!a->t && !(a->t = calloc(1, sizeof *a->t))) goto oom;
            if (parse_tensor(&sub, a->t, e)) return -1;
            break;
        }
        case 7: {                          // floats: repeated or packed
            if (w == 5) {
                if (b->end - b->p < 4) goto bad;
                uint32_t bits = (uint32_t)b->p[0] | (uint32_t)b->p[1] << 8 |
                                (uint32_t)b->p[2] << 16 | (uint32_t)b->p[3] << 24;
                b->p += 4;
                float fv;
                memcpy(&fv, &bits, sizeof fv);
                if (append_f64(&a->floats, &a->n_floats, fv)) goto oom;
            } else if (w == 2) {
                const uint8_t *p; size_t n;
                if (pb_len(b, &p, &n)) goto bad;
                Pb sub = { p, p + n };
                if (parse_packed_f32(&sub, &a->floats, &a->n_floats)) goto bad;
            } else goto bad;
            break;
        }
        case 8: {                          // ints: repeated or packed
            if (w == 0) {
                uint64_t v;
                if (pb_varint(b, &v)) goto bad;
                if (append_i64(&a->ints, &a->n_ints, (int64_t)v)) goto oom;
            } else if (w == 2) {
                const uint8_t *p; size_t n;
                if (pb_len(b, &p, &n)) goto bad;
                Pb sub = { p, p + n };
                if (parse_packed_varints(&sub, &a->ints, &a->n_ints)) goto bad;
            } else goto bad;
            break;
        }
        case 20: {
            uint64_t v;
            if (w != 0 || pb_varint(b, &v)) goto bad;
            a->type = (int)v;
            break;
        }
        default:
            if (pb_skip(b, w)) goto bad;
        }
    }
    return 0;
bad:
    seterr(e, "attribute: truncated or invalid field");
    return -1;
oom:
    seterr(e, "out of memory");
    return -1;
}

static void node_free(OnnxNode *n) {
    if (!n) return;
    free(n->name);
    free(n->op_type);
    free(n->domain);
    for (int i = 0; i < n->n_inputs; i++) free(n->inputs[i]);
    free(n->inputs);
    for (int i = 0; i < n->n_outputs; i++) free(n->outputs[i]);
    free(n->outputs);
    for (int i = 0; i < n->n_attrs; i++) attr_free(&n->attrs[i]);
    free(n->attrs);
    memset(n, 0, sizeof *n);
}

static int append_name(char ***arr, int *n, const uint8_t *p, size_t len, Err *e) {
    char *s = dup_bytes(p, len);
    if (!s) { seterr(e, "out of memory"); return -1; }
    char **np = realloc(*arr, ((size_t)*n + 1) * sizeof *np);
    if (!np) { free(s); seterr(e, "out of memory"); return -1; }
    *arr = np;
    np[(*n)++] = s;
    return 0;
}

static int parse_node(Pb *b, OnnxNode *n, Err *e) {
    memset(n, 0, sizeof *n);
    while (b->p < b->end) {
        uint32_t f, w;
        if (pb_tag(b, &f, &w)) goto bad;
        switch (f) {
        case 1:
        case 2: {
            const uint8_t *p; size_t len;
            if (w != 2 || pb_len(b, &p, &len)) goto bad;
            if (f == 1) { if (append_name(&n->inputs, &n->n_inputs, p, len, e)) return -1; }
            else        { if (append_name(&n->outputs, &n->n_outputs, p, len, e)) return -1; }
            break;
        }
        case 3:
        case 4:
        case 7: {
            const uint8_t *p; size_t len;
            if (w != 2 || pb_len(b, &p, &len)) goto bad;
            char **dst = f == 3 ? &n->name : f == 4 ? &n->op_type : &n->domain;
            free(*dst);
            if (!(*dst = dup_bytes(p, len))) goto oom;
            break;
        }
        case 5: {
            Pb sub;
            if (w != 2 || pb_sub(b, &sub)) goto bad;
            OnnxAttr *na = realloc(n->attrs, ((size_t)n->n_attrs + 1) * sizeof *na);
            if (!na) goto oom;
            n->attrs = na;
            if (parse_attr(&sub, &na[n->n_attrs], e)) return -1;
            n->n_attrs++;
            break;
        }
        default:
            if (pb_skip(b, w)) goto bad;
        }
    }
    return 0;
bad:
    seterr(e, "node: truncated or invalid field");
    return -1;
oom:
    seterr(e, "out of memory");
    return -1;
}

static void value_free(OnnxValue *v) {
    free(v->name);
    free(v->dims);
    memset(v, 0, sizeof *v);
}

static int parse_dim(Pb *b, int64_t *dim) {
    *dim = ONNX_DIM_UNKNOWN;
    while (b->p < b->end) {
        uint32_t f, w;
        if (pb_tag(b, &f, &w)) return -1;
        if (f == 1 && w == 0) {
            uint64_t v;
            if (pb_varint(b, &v)) return -1;
            *dim = (int64_t)v;
        } else if (f == 2 && w == 2) {
            const uint8_t *p; size_t n;
            if (pb_len(b, &p, &n)) return -1;   // symbolic name: unknown
        } else if (pb_skip(b, w)) return -1;
    }
    return 0;
}

static int parse_shape(Pb *b, OnnxValue *v) {
    while (b->p < b->end) {
        uint32_t f, w;
        if (pb_tag(b, &f, &w)) return -1;
        if (f == 1 && w == 2) {
            Pb sub;
            if (pb_sub(b, &sub)) return -1;
            int64_t *nd = realloc(v->dims, ((size_t)v->n_dims + 1) * sizeof *nd);
            if (!nd) return -1;
            v->dims = nd;
            if (parse_dim(&sub, &nd[v->n_dims])) return -1;
            v->n_dims++;
        } else if (pb_skip(b, w)) return -1;
    }
    return 0;
}

static int parse_tensor_type(Pb *b, OnnxValue *v) {
    while (b->p < b->end) {
        uint32_t f, w;
        if (pb_tag(b, &f, &w)) return -1;
        if (f == 1 && w == 0) {
            uint64_t t;
            if (pb_varint(b, &t)) return -1;
            v->dtype = (int)t;
        } else if (f == 2 && w == 2) {
            Pb sub;
            if (pb_sub(b, &sub) || parse_shape(&sub, v)) return -1;
        } else if (pb_skip(b, w)) return -1;
    }
    return 0;
}

static int parse_value(Pb *b, OnnxValue *v, Err *e) {
    memset(v, 0, sizeof *v);
    v->dtype = 0;
    while (b->p < b->end) {
        uint32_t f, w;
        if (pb_tag(b, &f, &w)) goto bad;
        if (f == 1 && w == 2) {
            const uint8_t *p; size_t n;
            if (pb_len(b, &p, &n)) goto bad;
            free(v->name);
            if (!(v->name = dup_bytes(p, n))) goto oom;
        } else if (f == 2 && w == 2) {       // TypeProto
            Pb tp;
            if (pb_sub(b, &tp)) goto bad;
            while (tp.p < tp.end) {
                uint32_t tf, tw;
                if (pb_tag(&tp, &tf, &tw)) goto bad;
                if (tf == 1 && tw == 2) {    // tensor_type
                    Pb tt;
                    if (pb_sub(&tp, &tt) || parse_tensor_type(&tt, v)) goto bad;
                } else if (pb_skip(&tp, tw)) goto bad;
            }
        } else if (pb_skip(b, w)) goto bad;
    }
    return 0;
bad:
    seterr(e, "value_info: truncated or invalid field");
    return -1;
oom:
    seterr(e, "out of memory");
    return -1;
}

static int append_node(OnnxModel *m, OnnxNode *n) {
    OnnxNode *nn = realloc(m->nodes, ((size_t)m->n_nodes + 1) * sizeof *nn);
    if (!nn) return -1;
    m->nodes = nn;
    nn[m->n_nodes++] = *n;
    memset(n, 0, sizeof *n);
    return 0;
}

static int append_init(OnnxModel *m, OnnxTensor *t) {
    OnnxTensor *nt = realloc(m->initializers,
                             ((size_t)m->n_initializers + 1) * sizeof *nt);
    if (!nt) return -1;
    m->initializers = nt;
    nt[m->n_initializers++] = *t;
    memset(t, 0, sizeof *t);
    return 0;
}

static int append_value(OnnxValue **arr, int *n, OnnxValue *v) {
    OnnxValue *nv = realloc(*arr, ((size_t)*n + 1) * sizeof *nv);
    if (!nv) return -1;
    *arr = nv;
    nv[(*n)++] = *v;
    memset(v, 0, sizeof *v);
    return 0;
}

static int parse_graph(Pb *b, OnnxModel *m, Err *e) {
    while (b->p < b->end) {
        uint32_t f, w;
        if (pb_tag(b, &f, &w)) goto bad;
        if (f == 1 && w == 2) {
            Pb sub;
            if (pb_sub(b, &sub)) goto bad;
            OnnxNode n;
            if (parse_node(&sub, &n, e)) return -1;
            if (append_node(m, &n)) { node_free(&n); goto oom; }
        } else if (f == 5 && w == 2) {
            Pb sub;
            if (pb_sub(b, &sub)) goto bad;
            OnnxTensor t;
            if (parse_tensor(&sub, &t, e)) return -1;
            if (append_init(m, &t)) { tensor_free(&t); goto oom; }
        } else if ((f == 11 || f == 12) && w == 2) {
            Pb sub;
            if (pb_sub(b, &sub)) goto bad;
            OnnxValue v;
            if (parse_value(&sub, &v, e)) return -1;
            int rc = f == 11 ? append_value(&m->inputs, &m->n_inputs, &v)
                             : append_value(&m->outputs, &m->n_outputs, &v);
            if (rc) { value_free(&v); goto oom; }
        } else if (pb_skip(b, w)) goto bad;
    }
    return 0;
bad:
    seterr(e, "graph: truncated or invalid field");
    return -1;
oom:
    seterr(e, "out of memory");
    return -1;
}

static int parse_model(Pb *b, OnnxModel *m, Err *e) {
    while (b->p < b->end) {
        uint32_t f, w;
        if (pb_tag(b, &f, &w)) goto bad;
        if (f == 1 && w == 0) {
            uint64_t v;
            if (pb_varint(b, &v)) goto bad;
            m->ir_version = (int64_t)v;
        } else if (f == 7 && w == 2) {
            Pb sub;
            if (pb_sub(b, &sub) || parse_graph(&sub, m, e)) return -1;
        } else if (f == 8 && w == 2) {     // opset_import
            Pb sub;
            if (pb_sub(b, &sub)) goto bad;
            while (sub.p < sub.end) {
                uint32_t of, ow;
                if (pb_tag(&sub, &of, &ow)) goto bad;
                if (of == 2 && ow == 0) {
                    uint64_t v;
                    if (pb_varint(&sub, &v)) goto bad;
                    if (v > (uint64_t)m->opset) m->opset = (int64_t)v;
                } else if (pb_skip(&sub, ow)) goto bad;
            }
        } else if (pb_skip(b, w)) goto bad;
    }
    return 0;
bad:
    seterr(e, "model: truncated or invalid field");
    return -1;
}

OnnxModel *onnx_load(const char *path, char *err, size_t errcap) {
    Err e = { err, errcap };
    if (err && errcap) err[0] = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { seterr(&e, "open %s: %s", path, strerror(errno)); return NULL; }
    struct stat st;
    if (fstat(fd, &st) || st.st_size <= 0) {
        seterr(&e, "stat %s failed or file is empty", path);
        close(fd);
        return NULL;
    }
    long sz = (long)st.st_size;
    uint8_t *blob = NULL;
    int mmapped = 0;
    // Weights are read-only: map them instead of copying the whole file into
    // anonymous memory. The page cache then serves a reload in any process
    // (and after a close), and clean pages are reclaimable under pressure.
    void *p = mmap(NULL, (size_t)sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p != MAP_FAILED) {
        blob = p;
        mmapped = 1;
    } else {
        // A filesystem without mmap support still gets the old read path.
        blob = malloc((size_t)sz);
        if (!blob) { seterr(&e, "out of memory (%ld bytes)", sz); close(fd); return NULL; }
        long got = 0;
        while (got < sz) {
            ssize_t n = read(fd, blob + got, (size_t)(sz - got));
            if (n <= 0) break;
            got += n;
        }
        if (got != sz) {
            seterr(&e, "short read on %s", path);
            free(blob);
            close(fd);
            return NULL;
        }
    }
    close(fd);

    OnnxModel *m = calloc(1, sizeof *m);
    if (!m) {
        seterr(&e, "out of memory");
        if (mmapped) munmap(blob, (size_t)sz); else free(blob);
        return NULL;
    }
    m->blob = blob;
    m->blob_size = (size_t)sz;
    m->blob_mmapped = mmapped;

    Pb b = { blob, blob + m->blob_size };
    if (parse_model(&b, m, &e)) {
        if (err && errcap && !err[0]) seterr(&e, "invalid ONNX model");
        onnx_free(m);
        return NULL;
    }
    if (m->n_nodes == 0) {
        seterr(&e, "no nodes in graph (not an ONNX model?)");
        onnx_free(m);
        return NULL;
    }
    return m;
}

void onnx_free(OnnxModel *m) {
    if (!m) return;
    for (int i = 0; i < m->n_nodes; i++) node_free(&m->nodes[i]);
    free(m->nodes);
    for (int i = 0; i < m->n_initializers; i++) tensor_free(&m->initializers[i]);
    free(m->initializers);
    for (int i = 0; i < m->n_inputs; i++) value_free(&m->inputs[i]);
    free(m->inputs);
    for (int i = 0; i < m->n_outputs; i++) value_free(&m->outputs[i]);
    free(m->outputs);
    if (m->blob) {
        if (m->blob_mmapped) munmap(m->blob, m->blob_size);
        else free(m->blob);
    }
    free(m);
}

const char *onnx_dtype_name(int dtype) {
    switch (dtype) {
    case ONNX_FLOAT: return "f32";
    case ONNX_UINT8: return "u8";
    case ONNX_INT8: return "i8";
    case ONNX_UINT16: return "u16";
    case ONNX_INT16: return "i16";
    case ONNX_INT32: return "i32";
    case ONNX_INT64: return "i64";
    case ONNX_STRING: return "str";
    case ONNX_BOOL: return "bool";
    case ONNX_FLOAT16: return "f16";
    case ONNX_DOUBLE: return "f64";
    case ONNX_UINT32: return "u32";
    case ONNX_UINT64: return "u64";
    case ONNX_BFLOAT16: return "bf16";
    default: return "?";
    }
}

size_t onnx_dtype_size(int dtype) {
    switch (dtype) {
    case ONNX_UINT8: case ONNX_INT8: case ONNX_BOOL: return 1;
    case ONNX_UINT16: case ONNX_INT16: case ONNX_FLOAT16: case ONNX_BFLOAT16: return 2;
    case ONNX_FLOAT: case ONNX_INT32: case ONNX_UINT32: return 4;
    case ONNX_DOUBLE: case ONNX_INT64: case ONNX_UINT64: return 8;
    default: return 0;
    }
}

const OnnxAttr *onnx_attr(const OnnxNode *n, const char *name) {
    if (!n || !name) return NULL;
    for (int i = 0; i < n->n_attrs; i++)
        if (n->attrs[i].name && !strcmp(n->attrs[i].name, name))
            return &n->attrs[i];
    return NULL;
}

const OnnxTensor *onnx_initializer(const OnnxModel *m, const char *name) {
    if (!m || !name) return NULL;
    for (int i = 0; i < m->n_initializers; i++)
        if (m->initializers[i].name && !strcmp(m->initializers[i].name, name))
            return &m->initializers[i];
    return NULL;
}
