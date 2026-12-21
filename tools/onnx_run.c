// onnx_run — execute a graph on the native interpreter and compare every
// tensor with an onnxruntime dump produced by tools/onnx_dump.py.
//
//   onnx_run MODEL.onnx DUMPDIR        compare node by node
//   onnx_run MODEL.onnx --time         run with zero inputs, print wall time
//
// onnxruntime is only the reference here: this binary links src/onnx*.c and
// never loads it.
#include "onnx.h"
#include "onnx_exec.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int fails, checks;

static void check(int ok, const char *what) {
    checks++;
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else printf("ok   %s\n", what);
}

static int dtype_code(const char *s) {
    if (!strcmp(s, "float32")) return ONNX_FLOAT;
    if (!strcmp(s, "float64")) return ONNX_DOUBLE;
    if (!strcmp(s, "int64")) return ONNX_INT64;
    if (!strcmp(s, "int32")) return ONNX_INT32;
    if (!strcmp(s, "int8")) return ONNX_INT8;
    if (!strcmp(s, "uint8")) return ONNX_UINT8;
    if (!strcmp(s, "bool")) return ONNX_BOOL;
    if (!strcmp(s, "float16")) return ONNX_FLOAT16;
    return 0;
}

// ---- tiny manifest reader -------------------------------------------------

typedef struct {
    char name[256];
    char file[256];
    char dtype[32];
    int64_t dims[8];
    int ndim;
    int unstable;      // depends on Random*; the reference cannot be matched
} Rec;

typedef struct {
    Rec *v;
    int n;
} Recs;

static const char *find_key(const char *obj, const char *key) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(obj, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':') p++;
    return p;
}

static int read_str(const char *obj, const char *key, char *out, size_t cap) {
    const char *p = find_key(obj, key);
    if (!p || *p != '"') return -1;
    p++;
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < cap) {
        if (*p == '\\' && p[1]) p++;
        out[n++] = *p++;
    }
    out[n] = 0;
    return 0;
}

static int read_bool(const char *obj, const char *key) {
    const char *p = find_key(obj, key);
    return p && !strncmp(p, "true", 4);
}

static int read_shape(const char *obj, int64_t *dims, int *nd) {
    const char *p = find_key(obj, "shape");
    if (!p || *p != '[') return -1;
    p++;
    int n = 0;
    while (*p && *p != ']') {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') p++;
        if (*p == ']') break;
        char *end;
        long long v = strtoll(p, &end, 10);
        if (end == p) return -1;
        if (n < 8) dims[n++] = v;
        p = end;
    }
    *nd = n;
    return 0;
}

// Extract every flat object of an array by matching braces; values inside are
// scalars or arrays, so the first '}' closes the record.
static Recs parse_array(const char *json, const char *key) {
    Recs r = {0};
    const char *p = find_key(json, key);
    if (!p || *p != '[') return r;
    // Find the matching ']' of this array; shape arrays inside add nesting.
    int depth = 0;
    const char *end = p;
    for (; *end; end++) {
        if (*end == '[') depth++;
        else if (*end == ']' && --depth == 0) break;
    }
    p++;
    while (p < end) {
        const char *open = memchr(p, '{', (size_t)(end - p));
        if (!open) break;
        const char *close = memchr(open, '}', (size_t)(end - open));
        if (!close) break;
        char *obj = strndup(open, (size_t)(close - open + 1));
        if (!obj) break;
        Rec rec;
        memset(&rec, 0, sizeof rec);
        if (!read_str(obj, "name", rec.name, sizeof rec.name) &&
            !read_str(obj, "file", rec.file, sizeof rec.file) &&
            !read_str(obj, "dtype", rec.dtype, sizeof rec.dtype) &&
            !read_shape(obj, rec.dims, &rec.ndim)) {
            rec.unstable = read_bool(obj, "unstable");
            Rec *nv = realloc(r.v, (size_t)(r.n + 1) * sizeof *nv);
            if (nv) { r.v = nv; r.v[r.n++] = rec; }
        }
        free(obj);
        p = close + 1;
    }
    return r;
}

static void *load_bin(const char *dir, const char *file, size_t expect) {
    char path[512];
    snprintf(path, sizeof path, "%s/%s", dir, file);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return NULL; }
    long sz = ftell(f);
    rewind(f);
    if (sz < 0 || (size_t)sz != expect) { fclose(f); return NULL; }
    void *buf = malloc((size_t)sz ? (size_t)sz : 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    return buf;
}

static size_t rec_bytes(const Rec *r) {
    size_t n = 1;
    for (int i = 0; i < r->ndim; i++) n *= (size_t)(r->dims[i] >= 0 ? r->dims[i] : 1);
    return n * onnx_dtype_size(dtype_code(r->dtype));
}

static double diff_tensor(const OtTensor *t, const Rec *r, const void *ref) {
    int dt = dtype_code(r->dtype);
    if (!t || t->dtype != dt) return INFINITY;
    // Compare flat elements: promoted graph outputs carry the model's declared
    // value_info shape, and for rank-0 values onnxruntime reports [1].
    size_t expect = 1;
    for (int i = 0; i < r->ndim; i++) expect *= (size_t)(r->dims[i] >= 0 ? r->dims[i] : 1);
    if (t->nelem != expect) return INFINITY;
    if (t->ndim != r->ndim) {
        size_t a = t->nelem, b = 1;
        for (int i = 0; i < t->ndim; i++) a *= 0;
        (void)a; (void)b;
    }
    if (dt == ONNX_FLOAT || dt == ONNX_FLOAT16) {
        const float *a = t->data, *b = ref;
        double worst = 0;
        for (size_t i = 0; i < t->nelem; i++) {
            double d = fabs((double)a[i] - (double)b[i]);
            double scale = fabs((double)b[i]);
            if (scale > 1) d /= scale;
            if (d > worst) worst = d;
        }
        return worst;
    }
    if (dt == ONNX_DOUBLE) {
        const double *a = t->data, *b = ref;
        double worst = 0;
        for (size_t i = 0; i < t->nelem; i++) {
            double d = fabs(a[i] - b[i]);
            double scale = fabs(b[i]);
            if (scale > 1) d /= scale;
            if (d > worst) worst = d;
        }
        return worst;
    }
    // Integers and bools must match exactly.
    size_t es = onnx_dtype_size(dt);
    for (size_t i = 0; i < t->nelem; i++)
        if (memcmp((const char *)t->data + i * es, (const char *)ref + i * es, es))
            return 1.0;
    return 0.0;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    const char *model = NULL, *dump = NULL;
    int timing = 0;
    double tol = 1e-4;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--time")) timing = 1;
        else if (!strcmp(argv[i], "--tol") && i + 1 < argc) tol = atof(argv[++i]);
        else if (argv[i][0] == '-') {
            fprintf(stderr, "onnx_run: unknown option %s\n", argv[i]);
            return 2;
        } else if (!model) model = argv[i];
        else dump = argv[i];
    }
    if (!model || (!dump && !timing)) {
        fprintf(stderr, "usage: onnx_run MODEL.onnx DUMPDIR [--tol X] | "
                        "MODEL.onnx --time\n");
        return 2;
    }

    char err[512];
    OnnxModel *m = onnx_load(model, err, sizeof err);
    if (!m) { fprintf(stderr, "onnx_run: %s\n", err); return 1; }

    double t0 = now_s();
    OnnxExec *x = ox_create(m, err, sizeof err);
    if (!x) { fprintf(stderr, "onnx_run: %s\n", err); onnx_free(m); return 1; }
    check(1, "create: initializers bound");

    Recs inputs = {0}, nodes = {0};
    if (dump) {
        char path[512];
        snprintf(path, sizeof path, "%s/manifest.json", dump);
        FILE *f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "onnx_run: cannot open %s\n", path); return 1; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        rewind(f);
        char *json = malloc((size_t)sz + 1);
        if (!json || fread(json, 1, (size_t)sz, f) != (size_t)sz) {
            fprintf(stderr, "onnx_run: short read on %s\n", path);
            return 1;
        }
        fclose(f);
        json[sz] = 0;
        inputs = parse_array(json, "inputs");
        nodes = parse_array(json, "nodes");

        for (int i = 0; i < inputs.n; i++) {
            Rec *r = &inputs.v[i];
            size_t bytes = rec_bytes(r);
            void *buf = load_bin(dump, r->file, bytes);
            if (!buf) {
                printf("FAIL input %s: cannot read %s\n", r->name, r->file);
                fails++;
                continue;
            }
            int dt = dtype_code(r->dtype);
            int rc = ox_set_input(x, r->name, dt, r->dims, r->ndim, buf);
            check(rc == 0, r->name);
            free(buf);
        }
        printf("inputs %d, reference tensors %d\n", inputs.n, nodes.n);
    } else {
        // Zero inputs of the right shape so the graph can run standalone.
        for (int i = 0; i < m->n_inputs; i++) {
            const OnnxValue *v = &m->inputs[i];
            int64_t dims[8];
            int nd = v->n_dims;
            for (int d = 0; d < nd; d++) dims[d] = v->dims[d] < 0 ? 200 : v->dims[d];
            if (nd == 3 && v->dims[2] < 0) dims[2] = 200;
            ox_set_input(x, v->name, v->dtype, dims, nd, NULL);
        }
    }

    ox_set_keep_all(x, 1);   // compare every declared tensor afterwards
    double t1 = now_s();
    int rc = ox_run(x, err, sizeof err);
    if (rc == 0 && (dump || timing))
        rc = ox_sync_all(x, err, sizeof err);
    double t2 = now_s();
    check(rc == 0, "run: every node executed");
    if (rc) {
        printf("FAIL %s\n", err);
        const char *show = getenv("OX_SHOW");
        if (show) {
            char names[1024];
            snprintf(names, sizeof names, "%s", show);
            for (char *nm = strtok(names, ","); nm; nm = strtok(NULL, ",")) {
                const OtTensor *t = ox_get(x, nm);
                if (!t) { printf("show %s: absent\n", nm); continue; }
                printf("show %s: dtype %s nelem %zu dims [", nm,
                       onnx_dtype_name(t->dtype), t->nelem);
                for (int d = 0; d < t->ndim; d++)
                    printf("%s%lld", d ? "," : "", (long long)t->dim[d]);
                printf("]:");
                for (size_t q = 0; q < t->nelem && q < 8; q++) {
                    if (t->dtype == ONNX_INT64)
                        printf(" %lld", (long long)((int64_t *)t->data)[q]);
                    else if (t->dtype == ONNX_FLOAT)
                        printf(" %.6g", ((float *)t->data)[q]);
                    else
                        printf(" %d", ((uint8_t *)t->data)[q]);
                }
                printf("\n");
            }
        }
        printf("onnx_run: FAILED\n");
        return 1;
    }

    if (dump) {
        const char *dumpdir = getenv("OX_DUMP");
        if (dumpdir) {
            for (int i = 0; i < nodes.n; i++) {
                Rec *r = &nodes.v[i];
                const OtTensor *t = ox_get(x, r->name);
                if (!t) continue;
                char path[512];
                snprintf(path, sizeof path, "%s/%s.ours", dumpdir, r->name);
                FILE *of = fopen(path, "wb");
                if (!of) continue;
                size_t es = onnx_dtype_size(t->dtype);
                fwrite(t->data, es, t->nelem, of);
                fclose(of);
            }
        }
        const char *show = getenv("OX_SHOW");
        if (show) {
            for (int i = 0; i < nodes.n; i++) {
                Rec *r = &nodes.v[i];
                if (strcmp(r->name, show)) continue;
                void *ref = load_bin(dump, r->file, rec_bytes(r));
                const OtTensor *t = ox_get(x, r->name);
                printf("show %s: our dtype %s nelem %zu | ref %s\n", show,
                       t ? onnx_dtype_name(t->dtype) : "absent", t ? t->nelem : 0,
                       r->dtype);
                for (int q = 0; q < 12 && q < (int)(t ? t->nelem : 0); q++) {
                    double a = t->dtype == ONNX_INT64 ? (double)((int64_t *)t->data)[q]
                             : t->dtype == ONNX_INT32 ? (double)((int32_t *)t->data)[q]
                             : t->dtype == ONNX_UINT8 ? (double)((uint8_t *)t->data)[q]
                             : t->dtype == ONNX_INT8 ? (double)((int8_t *)t->data)[q]
                             : (double)((float *)t->data)[q];
                    double b = dtype_code(r->dtype) == ONNX_INT64 ? (double)((int64_t *)ref)[q]
                             : dtype_code(r->dtype) == ONNX_INT32 ? (double)((int32_t *)ref)[q]
                             : dtype_code(r->dtype) == ONNX_UINT8 ? (double)((uint8_t *)ref)[q]
                             : dtype_code(r->dtype) == ONNX_INT8 ? (double)((int8_t *)ref)[q]
                             : (double)((float *)ref)[q];
                    printf("  [%d] %.6g vs %.6g\n", q, a, b);
                }
                free(ref);
            }
        }
        int shown = 0, valshown = 0, compared = 0, skipped = 0;
        const char *fl = getenv("OX_FAILS");
        int flimit = fl ? atoi(fl) : 8;
        for (int i = 0; i < nodes.n; i++) {
            Rec *r = &nodes.v[i];
            if (r->unstable) { skipped++; continue; }
            void *ref = load_bin(dump, r->file, rec_bytes(r));
            if (!ref) {
                if (shown++ < flimit) printf("FAIL %s: missing reference\n", r->name);
                fails++;
                continue;
            }
            const OtTensor *t = ox_get(x, r->name);
            double d = diff_tensor(t, r, ref);
            compared++;
            if (!(d < tol) && dtype_code(r->dtype) == ONNX_FLOAT && t &&
                t->ndim == r->ndim) {
                int same = 1;
                for (int q = 0; q < r->ndim; q++) if (t->dim[q] != r->dims[q]) same = 0;
                if (same && valshown++ < 6)
                    printf("VAL %s diff %.3g\n", r->name, d);
            }
            if (!(d < tol)) {
                if (shown++ < flimit) {
                    printf("FAIL %s: diff %.3g (%s vs %s) our=[",
                           r->name, d, t ? onnx_dtype_name(t->dtype) : "absent", r->dtype);
                    if (t) for (int q = 0; q < t->ndim; q++) printf("%s%lld", q ? "," : "", (long long)t->dim[q]);
                    printf("] ref=[");
                    for (int q = 0; q < r->ndim; q++) printf("%s%lld", q ? "," : "", (long long)r->dims[q]);
                    printf("]\n");
                }
                fails++;
            }
            free(ref);
        }
        printf("compared %d tensors (%d random-dependent skipped), %.3f s\n",
               compared, skipped, t2 - t1);
        if (!fails) printf("ok   all tensors match onnxruntime\n");
    } else {
        printf("create %.3f s, run %.3f s, tensors %zu\n", t1 - t0, t2 - t1, ox_tensor_count(x));
    }

    ox_free(x);
    onnx_free(m);
    free(inputs.v);
    free(nodes.v);
    printf("test_onnx_exec: %d checks, %d failure(s)\n", checks, fails);
    return fails ? 1 : 0;
}
