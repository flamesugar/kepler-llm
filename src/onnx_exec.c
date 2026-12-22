// onnx_exec.c — ONNX-subset executor on plain C buffers.
//
// Weights are borrowed from the model blob; activations are ours. Every op is
// implemented directly; an unsupported op fails loudly with node name and type
// instead of silently producing wrong numbers. The set is exactly what the
// GigaAM/T-one/Whisper-family audio graphs use, and it grows with tests that
// compare each tensor against onnxruntime (tools/onnx_run).
#include "onnx_exec.h"
#include "onnx_exec_internal.h"
#include "backend_ops.h"
#include "onnx_gpu.h"
#include "par.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---- errors ---------------------------------------------------------------

int ox_fail(char *err, size_t cap, const char *fmt, ...) {
    if (err && cap) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, cap, fmt, ap);
        va_end(ap);
    }
    return -1;
}

// ---- tensor basics --------------------------------------------------------

size_t ox_dtype_size(int dtype) { return onnx_dtype_size(dtype); }

// Refcounted device allocation. Several tensors may alias one buffer through
// view ops (Reshape/Unsqueeze/Squeeze), which avoids a pointless round trip.

// Small per-thread cache of host activation buffers. Graphs allocate and free
// a multi-megabyte output per node; going through calloc/free each time means
// mmap/munmap plus a page fault on every first write. Reusing an already
// resident block removes that overhead. Fresh blocks are zeroed as before;
// operators are expected to fill their whole output.
#define OTA_POOL_SLOTS 16
#define OTA_POOL_MAX_BYTES ((size_t)16 * 1024 * 1024)
typedef struct {
    void *p;
    size_t cls;
} OtaSlot;
static _Thread_local OtaSlot ota_pool[OTA_POOL_SLOTS];
static _Thread_local int ota_pool_n;

static size_t ota_class(size_t bytes) {
    size_t c = 4096;
    while (c < bytes && c < SIZE_MAX / 2) c <<= 1;
    return c;
}

static void *ota_alloc(size_t bytes, int zero) {
    size_t need = bytes ? bytes : 1;
    size_t cls = ota_class(need);
    for (int i = 0; i < ota_pool_n; i++) {
        if (ota_pool[i].cls != cls) continue;
        void *p = ota_pool[i].p;
        ota_pool[i] = ota_pool[--ota_pool_n];
        if (zero) memset(p, 0, need);
        return p;
    }
    return zero ? calloc(1, cls) : malloc(cls);
}

static void ota_free(void *p, size_t bytes) {
    if (!p) return;
    size_t cls = ota_class(bytes ? bytes : 1);
    if (cls <= OTA_POOL_MAX_BYTES && ota_pool_n < OTA_POOL_SLOTS) {
        ota_pool[ota_pool_n].p = p;
        ota_pool[ota_pool_n].cls = cls;
        ota_pool_n++;
        return;
    }
    free(p);
}

static OtTensor *ot_new_impl(int dtype, int ndim, const int64_t *dims,
                             int zero) {
    if (ndim < 0 || ndim > OX_MAX_DIM) return NULL;
    size_t n = 1;
    for (int i = 0; i < ndim; i++) {
        if (dims[i] < 0) return NULL;
        // A zero extent is a real empty tensor, not a scalar: keep n = 0.
        if (dims[i] == 0) { n = 0; continue; }
        if ((uint64_t)n > (uint64_t)-1 / (uint64_t)dims[i])
            return NULL;
        n *= (size_t)dims[i];
    }
    size_t es = ox_dtype_size(dtype);
    if (!es) return NULL;
    OtTensor *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->dtype = dtype;
    t->ndim = ndim;
    t->nelem = n;
    for (int i = 0; i < ndim; i++) t->dim[i] = dims[i];
    size_t alloc = (n ? n : 1) * es;
    t->data = ota_alloc(alloc, zero);
    if (!t->data) { free(t); return NULL; }
    t->href = malloc(sizeof *t->href);
    if (!t->href) { ota_free(t->data, alloc); free(t); return NULL; }
    *t->href = 1;
    t->own = 1;
    t->host_ok = 1;
    return t;
}

OtTensor *ox_ot_new(int dtype, int ndim, const int64_t *dims) {
    return ot_new_impl(dtype, ndim, dims, 1);
}

// Zero-free allocation for operators that overwrite every output element.
OtTensor *ox_ot_new_raw(int dtype, int ndim, const int64_t *dims) {
    return ot_new_impl(dtype, ndim, dims, 0);
}

// Drop the device copy but keep the host values. Used when every intermediate
// must stay observable (comparison tool): the card cannot hold a whole graph.
static void ot_drop_dev(OtTensor *t) {
    if (!t || !t->dv) return;
    if (--t->dv->refs == 0) {
        og_dev_free(t->dv->ptr, t->dv->bytes);
        free(t->dv);
    }
    t->dv = NULL;
    t->dev_ok = 0;
}

void ox_ot_release(OtTensor *t) {
    if (!t) return;
    size_t bytes = (t->nelem ? t->nelem : 1) * ox_dtype_size(t->dtype);
    if (t->href) {
        if (--*t->href == 0) {
            ota_free(t->data, bytes);
            free(t->href);
        }
    } else if (t->own) {
        ota_free(t->data, bytes);
    }
    if (t->dv && --t->dv->refs == 0) {
        og_dev_free(t->dv->ptr, t->dv->bytes);
        free(t->dv);
    }
    free(t);
}

// New shape handle over an existing host buffer (Reshape/Squeeze/...), with no
// data copy. The shared host refcount keeps the buffer alive until every view
// is released, including across executor runs and graph-input rebinds.
OtTensor *ox_ot_alias_view(int dtype, int ndim, const int64_t *dims,
                           const OtTensor *src) {
    if (!src || !src->host_ok || !src->data) return NULL;
    if (!src->href && src->own) return NULL;
    if (ndim < 0 || ndim > OX_MAX_DIM) return NULL;
    size_t n = 1;
    for (int i = 0; i < ndim; i++) {
        if (dims[i] < 0) return NULL;
        if (dims[i] == 0) { n = 0; continue; }
        if ((uint64_t)n > (uint64_t)-1 / (uint64_t)dims[i]) return NULL;
        n *= (size_t)dims[i];
    }
    if (n != src->nelem) return NULL;
    OtTensor *o = calloc(1, sizeof *o);
    if (!o) return NULL;
    o->dtype = dtype;
    o->ndim = ndim;
    o->nelem = n;
    for (int i = 0; i < ndim; i++) o->dim[i] = dims[i];
    o->data = src->data;
    o->href = src->href;
    if (o->href) (*o->href)++;
    o->own = 0;
    o->host_ok = 1;
    return o;
}

// ---- device residency -----------------------------------------------------
// Coarse accounting of where a GPU node's wall time goes (OX_PROF only).
static double g_t_dev, g_t_new, g_t_host;
static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}
static int prof_on(void) { static int v = -1; if (v < 0) v = getenv("OX_PROF") != NULL; return v; }

static size_t ot_bytes(const OtTensor *t) {
    return t->nelem * ox_dtype_size(t->dtype);
}

// Make sure t->data holds the current values.
int ox_ot_host(OnnxExec *x, OtTensor *t) {
    if (t->host_ok) return 0;
    if (!t->dev_ok || !t->dv) return -1;
    double t0 = prof_on() ? now_s() : 0;
    if (!t->data) {                    // device-only tensor: host copy on demand
        t->data = calloc(t->nelem ? t->nelem : 1, ox_dtype_size(t->dtype));
        if (!t->data) return -1;
        t->own = 1;
    }
    if (og_download(t->data, t->dv->ptr, ot_bytes(t))) return -1;
    if (prof_on()) g_t_host += now_s() - t0;
    if (getenv("OX_XFER"))
        fprintf(stderr, "[xfer] dn %8zu B for %-18s\n", ot_bytes(t),
                x && x->last_op ? x->last_op : "-");
    t->host_ok = 1;
    return 0;
}

// Make sure t->dv->ptr holds the current values.
int ox_ot_dev(OnnxExec *x, OtTensor *t) {
    (void)x;
    if (t->dev_ok) return 0;
    if (!t->host_ok) return -1;
    double t0 = prof_on() ? now_s() : 0;
    if (!t->dv) {
        t->dv = calloc(1, sizeof *t->dv);
        if (!t->dv) return -1;
        t->dv->bytes = ot_bytes(t);
        if (og_dev_alloc(t->dv->bytes, &t->dv->ptr)) {
            if (getenv("OX_GPU_DEBUG"))
                fprintf(stderr, "[ox_ot_dev] alloc %zu failed (live %zu): %s\n",
                        t->dv->bytes, og_dev_bytes(), og_last_error());
            free(t->dv);
            t->dv = NULL;
            return -1;
        }
        t->dv->refs = 1;
    }
    if (getenv("OX_XFER"))
        fprintf(stderr, "[xfer] up %8zu B for %-18s\n", ot_bytes(t),
                x && x->last_op ? x->last_op : "-");
    if (og_upload(t->dv->ptr, t->data, ot_bytes(t))) {
        if (getenv("OX_GPU_DEBUG"))
            fprintf(stderr, "[ox_ot_dev] upload %zu failed: %s\n", ot_bytes(t),
                    og_last_error());
        return -1;
    }
    if (prof_on()) g_t_dev += now_s() - t0;
    t->dev_ok = 1;
    return 0;
}

OtTensor *ox_ot_new_dev(int dtype, int ndim, const int64_t *dims) {
    // Device-resident results start without a host buffer: most of them are
    // consumed on the card and never need one, and zeroing tensors that are
    // about to be overwritten on the device was the largest CPU cost left.
    OtTensor *o = ox_ot_new(dtype, ndim, dims);
    if (!o) return NULL;
    ota_free(o->data, (o->nelem ? o->nelem : 1) * ox_dtype_size(o->dtype));
    o->data = NULL;
    o->own = 0;
    o->dv = calloc(1, sizeof *o->dv);
    if (!o->dv) { ox_ot_release(o); return NULL; }
    o->dv->bytes = ot_bytes(o);
    o->dv->refs = 1;
    double tn = prof_on() ? now_s() : 0;
    if (og_dev_alloc(o->dv->bytes, &o->dv->ptr)) {
        if (getenv("OX_GPU_DEBUG"))
            fprintf(stderr, "[gpu] alloc %zu failed, dev bytes %zu\n",
                    o->dv->bytes, og_dev_bytes());
        ox_ot_release(o);
        return NULL;
    }
    if (prof_on()) g_t_new += now_s() - tn;
    o->dev_ok = 1;
    o->host_ok = 0;
    return o;
}

// Output of a metadata-only op: share the input's device buffer when the
// input lives only on the card, otherwise copy on the host as before.
void ox_ot_view_dev(OtTensor *o, const OtTensor *a) {
    o->dv = a->dv;
    o->dv->refs++;
    o->dev_ok = a->dev_ok;
    o->host_ok = 0;
}

static size_t ot_count(const OnnxTensor *t) {
    size_t n = 1;
    for (int i = 0; i < t->n_dims; i++)
        n *= (size_t)(t->dims[i] >= 0 ? t->dims[i] : 1);
    return n;
}

// Wrap an initializer without copying. Typed payloads are converted only when
// raw_data is absent; those tiny tensors live in the model blob, so the
// executor copies them into its own buffer.
OtTensor *ox_ot_from_onnx(const OnnxTensor *t) {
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
        o->host_ok = 1;
        return o;
    }
    OtTensor *o = ox_ot_new(t->dtype, ndim, dims);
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
        ox_ot_release(o);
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

Entry *ox_map_find(const OnnxExec *x, const char *name) {
    if (!x->nbuckets) return NULL;
    size_t b = hash_str(name) % x->nbuckets;
    for (Entry *e = x->buckets[b]; e; e = e->next)
        if (!strcmp(e->name, name)) return e;
    return NULL;
}

// OX_DUMP=<substring> prints tensors as the graph produces them, which is how
// a wrong dynamic reshape or a bad reduce axis is traced back to the operator
// at fault. Read once: the executor is single-threaded by contract.
static const char *dump_filter(void) {
    static const char *f;
    static int once;
    if (!once) { f = getenv("OX_DUMP"); once = 1; }
    return f;
}

// First 16 values plus float statistics. Device-resident intermediates have
// no host copy, and a debug dump must not force one.
static void map_dump(const char *name, const OtTensor *t) {
    const char *dump = dump_filter();
    if (!dump || !*dump || !t || !strstr(name, dump)) return;
    fprintf(stderr, "[dump] %s dtype=%d dims", name, (int)t->dtype);
    for (int i = 0; i < t->ndim; i++)
        fprintf(stderr, " %lld", (long long)t->dim[i]);
    if (!t->data) { fprintf(stderr, " (device only)\n"); return; }
    fprintf(stderr, " :");
    size_t lim = t->nelem < 16 ? t->nelem : 16;
    for (size_t i = 0; i < lim; i++) {
        if (t->dtype == ONNX_INT64)
            fprintf(stderr, " %lld", (long long)((const int64_t *)t->data)[i]);
        else if (t->dtype == ONNX_INT32)
            fprintf(stderr, " %d", ((const int32_t *)t->data)[i]);
        else fprintf(stderr, " %g", ((const float *)t->data)[i]);
    }
    if (t->dtype == ONNX_FLOAT) {
        const float *f = t->data;
        float lo = f[0], hi = f[0];
        double sum = 0;
        size_t zeros = 0;
        for (size_t i = 0; i < t->nelem; i++) {
            if (f[i] < lo) lo = f[i];
            if (f[i] > hi) hi = f[i];
            if (f[i] == 0.0f) zeros++;
            sum += f[i];
        }
        fprintf(stderr, " | min %g max %g sum %g zeros %zu/%zu",
                lo, hi, sum, zeros, t->nelem);
    }
    fprintf(stderr, "\n");
}

int ox_map_put(OnnxExec *x, const char *name, OtTensor *t) {
    map_dump(name, t);
    size_t b = hash_str(name) % x->nbuckets;
    // A second run regenerates the same names; reuse the entry so the previous
    // tensor is released instead of leaking a shadow copy.
    for (Entry *e = x->buckets[b]; e; e = e->next)
        if (!strcmp(e->name, name)) {
            ox_ot_release(e->t);
            e->t = t;
            e->refs = 0;
            e->pinned = 0;
            if (x->nub) {
                size_t ub = hash_str(name) % x->nub;
                for (UseCount *u = x->ub[ub]; u; u = u->next)
                    if (!strcmp(u->name, name)) {
                        if (u->n < 0) e->pinned = 1;
                        else e->refs = u->n;
                        break;
                    }
            }
            return 0;
        }
    Entry *e = calloc(1, sizeof *e);
    if (!e) return -1;
    e->name = strdup(name);
    if (!e->name) { free(e); return -1; }
    e->t = t;
    if (x->nub) {
        size_t ub = hash_str(name) % x->nub;
        for (UseCount *u = x->ub[ub]; u; u = u->next)
            if (!strcmp(u->name, name)) {
                if (u->n < 0) e->pinned = 1;
                else e->refs = u->n;
                break;
            }
    }
    e->next = x->buckets[b];
    x->buckets[b] = e;
    x->count++;
    return 0;
}

int ox_map_remove(OnnxExec *x, const char *name) {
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

// ---- accelerator table ----------------------------------------------------

static int run_node_gpu(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);
static int gpu_has_op(const char *op);

static int cuda_init(char *dev, size_t devcap, char *err, size_t errcap) {
    if (og_init())
        return ox_fail(err, errcap, "gpu: %s", "cannot load kernels/onnx.ptx");
    if (og_device_name(dev, devcap))
        snprintf(dev, devcap, "CUDA device");
    return 0;
}

static const OxAccel cuda_accel = {
    "cuda", cuda_init, gpu_has_op, run_node_gpu,
};

static const OxAccel *const accels[] = { &cuda_accel };

const OxAccel *ox_accel_find(const char *name) {
    if (!name) return NULL;
    for (size_t i = 0; i < sizeof accels / sizeof accels[0]; i++)
        if (!strcmp(accels[i]->name, name)) return accels[i];
    return NULL;
}

const OxAccel *ox_accel_active(const OnnxExec *x) {
    return x ? x->accel : NULL;
}

int ox_set_accel(OnnxExec *x, const char *name, char *err, size_t errcap) {
    if (!x) return -1;
    if (!name || !*name || !strcmp(name, "cpu")) {
        x->accel = NULL;
        x->accel_name[0] = 0;
        return 0;
    }
    const OxAccel *be = ox_accel_find(name);
    if (!be) return ox_fail(err, errcap, "unknown backend '%s'", name);
    char dev[128] = {0};
    if (be->init(dev, sizeof dev, err, errcap)) return -1;
    snprintf(x->accel_name, sizeof x->accel_name, "%s", dev);
    x->accel = be;
    return 0;
}

// ---- creation / teardown --------------------------------------------------

static OnnxExec *ox_create_impl(const OnnxModel *m, int allow_gpu,
                                char *err, size_t errcap) {
    if (!m) { ox_fail(err, errcap, "no model"); return NULL; }
    OnnxExec *x = calloc(1, sizeof *x);
    if (!x) { ox_fail(err, errcap, "out of memory"); return NULL; }
    x->m = m;
    x->range_last = m->n_nodes;
    x->nbuckets = 4096;
    x->buckets = calloc(x->nbuckets, sizeof *x->buckets);
    if (!x->buckets) { free(x); ox_fail(err, errcap, "out of memory"); return NULL; }

    for (int i = 0; i < m->n_initializers; i++) {
        const OnnxTensor *t = &m->initializers[i];
        if (!t->name) continue;
        OtTensor *o = ox_ot_from_onnx(t);
        if (!o) {
            ox_fail(err, errcap, "initializer %s: unsupported dtype %s or shape",
                 t->name, onnx_dtype_name(t->dtype));
            ox_free(x);
            return NULL;
        }
        if (ox_map_put(x, t->name, o)) {
            ox_ot_release(o);
            ox_fail(err, errcap, "out of memory");
            ox_free(x);
            return NULL;
        }
        ox_map_find(x, t->name)->pinned = 1;
    }
    const char *ge = allow_gpu ? getenv("KEPLER_ONNX_GPU") : NULL;
    if (ge && strcmp(ge, "0") != 0) {
        char gerr[160] = {0};
        if (ox_set_gpu(x, 1, gerr, sizeof gerr)) {
            if (!strcmp(ge, "1")) {
                ox_fail(err, errcap, "%s", gerr);
                ox_free(x);
                return NULL;
            }
            fprintf(stderr, "[onnx] gpu disabled: %s\n", gerr);
        } else {
            fprintf(stderr, "[onnx] gpu backend: %s\n", x->accel_name);
        }
    }
    return x;
}

OnnxExec *ox_create(const OnnxModel *m, char *err, size_t errcap) {
    return ox_create_impl(m, 1, err, errcap);
}

OnnxExec *ox_create_cpu(const OnnxModel *m, char *err, size_t errcap) {
    return ox_create_impl(m, 0, err, errcap);
}

void ox_free(OnnxExec *x) {
    if (!x) return;
    og_colsum_reset();
    og_print_stats();
    if (getenv("OX_PROF"))
        fprintf(stderr, "[ox_prof] device time: upload %.3f s, download %.3f s, "
                "alloc %.3f s\n", g_t_dev, g_t_host, g_t_new);
    for (size_t b = 0; b < x->nbuckets; b++) {
        Entry *e = x->buckets[b];
        while (e) {
            Entry *n = e->next;
            ox_ot_release(e->t);
            free(e->name);
            free(e);
            e = n;
        }
    }
    free(x->buckets);
    free(x->last_op);
    ox_mi_cache_free(x);
    for (int i = 0; i < x->n_pins; i++) free(x->pins[i]);
    free(x->pins);
    free(x);
}

const OtTensor *ox_get(const OnnxExec *x, const char *name) {
    Entry *e = ox_map_find(x, name);
    return e ? e->t : NULL;
}

int ox_set_gpu(OnnxExec *x, int on, char *err, size_t errcap) {
    return ox_set_accel(x, on ? "cuda" : "cpu", err, errcap);
}

int ox_select_backend(OnnxExec *x, const char *env_var, const char *tag,
                      char *err, size_t errcap) {
    const char *ge = env_var ? getenv(env_var) : NULL;
    if (!ge) return 0;
    if (strcmp(ge, "0") != 0) {
        if (ox_set_gpu(x, 1, err, errcap)) return -1;
        fprintf(stderr, "[%s] gpu backend: %s\n", tag, ox_backend_name(x));
    } else {
        if (ox_set_gpu(x, 0, err, errcap)) return -1;
    }
    return 0;
}

const char *ox_backend_name(const OnnxExec *x) {
    return x && x->accel ? x->accel_name : NULL;
}

int ox_sync_all(OnnxExec *x, char *err, size_t errcap) {
    if (!x || !x->accel) return 0;
    for (size_t b = 0; b < x->nbuckets; b++)
        for (Entry *e = x->buckets[b]; e; e = e->next)
            if (e->t->dev_ok && !e->t->host_ok && ox_ot_host(x, e->t))
                return ox_fail(err, errcap, "gpu: cannot read back '%s'", e->name);
    return 0;
}

size_t ox_tensor_count(const OnnxExec *x) { return x ? x->count : 0; }

void ox_track_peak(OnnxExec *x, int on) {
    if (x) x->track_peak = on;
}

void ox_reset_peak(OnnxExec *x) {
    if (!x) return;
    x->peak_dev = x->track_peak ? ox_dev_bytes(x) : 0;
}

size_t ox_dev_peak(const OnnxExec *x) { return x ? x->peak_dev : 0; }

size_t ox_dev_bytes(const OnnxExec *x) {
    if (!x || !x->buckets) return 0;
    // Tensors alias one allocation through view ops, so collect the distinct
    // OtDev pointers first and sum each buffer once.
    size_t n = 0, cap = 64;
    unsigned long long **seen = malloc(cap * sizeof *seen);
    if (!seen) return 0;
    for (size_t b = 0; b < x->nbuckets; b++)
        for (Entry *e = x->buckets[b]; e; e = e->next) {
            if (!e->t || !e->t->dv) continue;
            unsigned long long *p = (unsigned long long *)e->t->dv;
            int dup = 0;
            for (size_t i = 0; i < n; i++)
                if (seen[i] == p) { dup = 1; break; }
            if (dup) continue;
            if (n == cap) {
                size_t cap2 = cap * 2;
                unsigned long long **g = realloc(seen, cap2 * sizeof *g);
                if (!g) break;
                seen = g;
                cap = cap2;
            }
            seen[n++] = p;
        }
    size_t total = 0;
    for (size_t i = 0; i < n; i++) total += ((OtDev *)seen[i])->bytes;
    free(seen);
    return total;
}

int ox_set_input(OnnxExec *x, const char *name, int dtype,
                 const int64_t *dims, int ndim, const void *data) {
    OtTensor *t = ox_ot_new(dtype, ndim, dims);
    if (!t) return -1;
    if (data) memcpy(t->data, data, t->nelem * ox_dtype_size(dtype));
    Entry *old = ox_map_find(x, name);
    if (old) {
        OtTensor *ot = old->t;
        ox_map_remove(x, name);
        ox_ot_release(ot);
    }
    if (ox_map_put(x, name, t)) { ox_ot_release(t); return -1; }
    ox_map_find(x, name)->pinned = 1;
    return 0;
}

void ox_set_range(OnnxExec *x, int first, int last) {
    if (!x) return;
    if (first < 0) first = 0;
    if (last > x->m->n_nodes) last = x->m->n_nodes;
    if (last < first) last = first;
    x->range_first = first;
    x->range_last = last;
}

int ox_node_count(const OnnxExec *x) { return x ? x->m->n_nodes : 0; }

int ox_pin(OnnxExec *x, const char *name) {
    if (!x || !name || !*name) return -1;
    for (int i = 0; i < x->n_pins; i++)
        if (!strcmp(x->pins[i], name)) return 0;
    char **np = realloc(x->pins, (size_t)(x->n_pins + 1) * sizeof *np);
    if (!np) return -1;
    x->pins = np;
    x->pins[x->n_pins] = strdup(name);
    if (!x->pins[x->n_pins]) return -1;
    x->n_pins++;
    return 0;
}

void ox_unpin_all(OnnxExec *x) {
    if (!x) return;
    for (int i = 0; i < x->n_pins; i++) free(x->pins[i]);
    free(x->pins);
    x->pins = NULL;
    x->n_pins = 0;
}

int ox_unbind(OnnxExec *x, const char *name) {
    if (!x || !name) return -1;
    for (int i = 0; i < x->n_pins; i++)
        if (!strcmp(x->pins[i], name)) {
            free(x->pins[i]);
            memmove(&x->pins[i], &x->pins[i + 1],
                    (size_t)(x->n_pins - i - 1) * sizeof *x->pins);
            x->n_pins--;
            break;
        }
    Entry *e = ox_map_find(x, name);
    if (!e) return 0;
    OtTensor *t = e->t;
    ox_map_remove(x, name);
    ox_ot_release(t);
    return 0;
}

void ox_set_keep_all(OnnxExec *x, int on) {
    if (x) x->keep_all = on;
}

// ---- small helpers --------------------------------------------------------

const OnnxAttr *ox_attr_i(const OnnxNode *n, const char *name, int64_t *out) {
    const OnnxAttr *a = onnx_attr(n, name);
    if (a) *out = a->i;
    return a;
}

// Integer scalar from a shape/index tensor. ONNX allows int32 as well as int64
// for axes, indices and CumSum/axis operands, so never assume the element size.
int64_t ox_i64_at(const OtTensor *t, size_t i) {
    switch (t->dtype) {
    case ONNX_INT64: return ((const int64_t *)t->data)[i];
    case ONNX_INT32: return ((const int32_t *)t->data)[i];
    case ONNX_UINT8:
    case ONNX_BOOL:  return ((const uint8_t *)t->data)[i];
    case ONNX_INT8:  return ((const int8_t *)t->data)[i];
    default:         return ((const int64_t *)t->data)[i];
    }
}

// Store an integer result into a tensor of any integer dtype. Elementwise
// arithmetic on shapes (Pow/Add/Sub/Mul on int64 tensors) lands here.
void ox_i_store(OtTensor *t, size_t i, int64_t v) {
    switch (t->dtype) {
    case ONNX_INT64:  ((int64_t *)t->data)[i] = v; break;
    case ONNX_INT32:  ((int32_t *)t->data)[i] = (int32_t)v; break;
    case ONNX_UINT32: ((uint32_t *)t->data)[i] = (uint32_t)v; break;
    case ONNX_UINT64: ((uint64_t *)t->data)[i] = (uint64_t)v; break;
    case ONNX_INT16:  ((int16_t *)t->data)[i] = (int16_t)v; break;
    case ONNX_UINT16: ((uint16_t *)t->data)[i] = (uint16_t)v; break;
    case ONNX_INT8:   ((int8_t *)t->data)[i] = (int8_t)v; break;
    case ONNX_UINT8:
    case ONNX_BOOL:   ((uint8_t *)t->data)[i] = (uint8_t)v; break;
    default: break;
    }
}

// Row-major strides for a shape.
void ox_strides_of(const int64_t *dims, int nd, size_t *st) {
    size_t s = 1;
    for (int i = nd - 1; i >= 0; i--) { st[i] = s; s *= (size_t)dims[i]; }
}

// Broadcast two shapes (numpy rules, right aligned).
int ox_bcast_dims(const OtTensor *a, const OtTensor *b,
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
int ox_bcast_dims3(const OtTensor *c, int64_t *out, int nd) {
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
void ox_bcast_strides(const OtTensor *t, const int64_t *od, int nd,
                          size_t *st) {
    size_t ts[OX_MAX_DIM];
    ox_strides_of(t->dim, t->ndim, ts);
    for (int i = 0; i < nd; i++) {
        int it = t->ndim - nd + i;
        if (it < 0 || t->dim[it] == 1) st[i] = 0;
        else st[i] = ts[it];
    }
}

// ---- operator tables ------------------------------------------------------
//
// Dispatch used to be two long if-chains, one per backend, so adding an
// operator meant editing two places and the two lists could silently drift.
// These tables are now the single list of what each backend implements;
// ox_op_name() exposes them so the test suite can prove they stay in sync.

typedef int (*OxSimpleFn)(OnnxExec *, const OnnxNode *, char *, size_t);

typedef struct {
    const char *name;
    OxSimpleFn fn;
} OxSimpleOp;

// An operator whose implementation is parameterised by a small enum
// (elementwise kind, unary kind, reduction kind, softmax flavour).
typedef struct {
    const char *name;
    int kind;
} OxKindOp;

#define OX_N(t) ((int)(sizeof t / sizeof t[0]))

// GPU kind numbers are the ones the PTX kernels take; they differ from the
// CPU enums (UN_*) on purpose, so keep them spelled out.
static const OxKindOp gpu_ew_ops[] = {
    { "Add", 0 }, { "Sub", 1 }, { "Mul", 2 }, { "Div", 3 },
};
static const OxKindOp gpu_un_ops[] = {
    { "Sqrt", 0 }, { "Reciprocal", 1 }, { "Sigmoid", 2 }, { "IsNaN", 3 },
    { "Tanh", 4 }, { "Exp", 5 }, { "Neg", 6 }, { "Ceil", 7 },
    { "Relu", 8 }, { "LeakyRelu", 9 }, { "Erf", 10 },
};
static const OxKindOp gpu_reduce_ops[] = {
    { "ReduceMean", 0 }, { "ReduceSum", 1 }, { "ReduceMin", 2 },
    { "ReduceMax", 3 },
};
static const OxKindOp gpu_softmax_ops[] = {
    { "Softmax", 0 }, { "LogSoftmax", 1 },
};
static const OxSimpleOp gpu_simple_ops[] = {
    { "Where", ox_gp_where },
    { "Slice", ox_gp_slice }, { "Split", ox_gp_split }, { "Concat", ox_gp_concat },
    { "Pad", ox_gp_pad }, { "Cast", ox_gp_cast },
    { "ConvTranspose", ox_gp_convt }, { "Conv", ox_gp_conv },
    { "LayerNormalization", ox_gp_layernorm },
    { "MatMul", ox_gp_matmul }, { "MatMulInteger", ox_gp_matmulinteger },
    { "DynamicQuantizeLinear", ox_gp_dynquant },
    { "Transpose", ox_gp_transpose }, { "Gather", ox_gp_gather },
    { "Reshape", ox_gp_view }, { "Unsqueeze", ox_gp_view }, { "Squeeze", ox_gp_view },
};

static const OxKindOp *kind_find(const OxKindOp *t, int n, const char *name) {
    for (int i = 0; i < n; i++)
        if (!strcmp(t[i].name, name)) return &t[i];
    return NULL;
}

static const OxSimpleOp *simple_find(const OxSimpleOp *t, int n,
                                     const char *name) {
    for (int i = 0; i < n; i++)
        if (!strcmp(t[i].name, name)) return &t[i];
    return NULL;
}

static int run_node_gpu(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const char *op = n->op_type ? n->op_type : "";
    // A zero-extent input would launch a grid with zero blocks, which CUDA
    // rejects. The CPU path already handles empty tensors, so hand it over.
    for (int i = 0; i < n->n_inputs; i++) {
        if (!n->inputs[i] || !n->inputs[i][0]) continue;
        Entry *e = ox_map_find(x, n->inputs[i]);
        if (e && e->t->nelem == 0) return 0;
    }
    const OxSimpleOp *s = simple_find(gpu_simple_ops, OX_N(gpu_simple_ops), op);
    if (s) return s->fn(x, n, err, cap);
    const OxKindOp *k;
    if ((k = kind_find(gpu_ew_ops, OX_N(gpu_ew_ops), op)))
        return ox_gp_ew(x, n, k->kind, err, cap);
    if ((k = kind_find(gpu_un_ops, OX_N(gpu_un_ops), op))) {
        float alpha = k->kind == 9 ? 0.01f : 0;
        const OnnxAttr *al = onnx_attr(n, "alpha");
        if (al) alpha = (float)al->f;
        return ox_gp_unary(x, n, k->kind, alpha, err, cap);
    }
    if ((k = kind_find(gpu_reduce_ops, OX_N(gpu_reduce_ops), op)))
        return ox_gp_reduce(x, n, k->kind, err, cap);
    if ((k = kind_find(gpu_softmax_ops, OX_N(gpu_softmax_ops), op)))
        return ox_gp_softmax(x, n, k->kind, err, cap);
    return 0;
}

// 1 when this operator has a GPU implementation at all. Used to tell an
// expected CPU-only node (Constant, Shape) from a device path that declined
// the shape and quietly moved megabytes across the bus.
static int gpu_has_op(const char *op) {
    return simple_find(gpu_simple_ops, OX_N(gpu_simple_ops), op) ||
           kind_find(gpu_ew_ops, OX_N(gpu_ew_ops), op) ||
           kind_find(gpu_un_ops, OX_N(gpu_un_ops), op) ||
           kind_find(gpu_reduce_ops, OX_N(gpu_reduce_ops), op) ||
           kind_find(gpu_softmax_ops, OX_N(gpu_softmax_ops), op);
}

static int run_node_cpu(OnnxExec *x, const OnnxNode *n, char *err, size_t cap);

static int run_node(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    for (int i = 0; i < n->n_inputs; i++) {
        if (!n->inputs[i] || !n->inputs[i][0]) continue;
        if (!ox_map_find(x, n->inputs[i]))
            return ox_fail(err, cap, "missing input '%s'", n->inputs[i]);
    }
    x->last_gpu = 0;
    if (x->accel) {
        int known = x->accel->has_op(n->op_type ? n->op_type : "");
        int r = x->accel->run(x, n, err, cap);
        if (r > 0) { x->last_gpu = 1; return 0; }
        if (r < 0) return -1;
        if (known) {
            x->n_fallback++;
            if (!x->fb_first[0])
                snprintf(x->fb_first, sizeof x->fb_first, "%s",
                         n->op_type ? n->op_type : "?");
        }
    }
    if (getenv("OX_FB"))
        fprintf(stderr, "[ox_fb] %s %s\n", n->op_type ? n->op_type : "?",
                n->name ? n->name : "?");
    // CPU fallback: make every input visible on the host. Shape only reads the
    // tensor's dims, so downloading its input would move megabytes for a
    // handful of integers.
    const char *opn = n->op_type ? n->op_type : "";
    int meta_only = !strcmp(opn, "Shape") || !strcmp(opn, "Size");
    for (int i = 0; i < n->n_inputs && !meta_only; i++) {
        if (!n->inputs[i] || !n->inputs[i][0]) continue;
        Entry *e = ox_map_find(x, n->inputs[i]);
        if (e && ox_ot_host(x, e->t))
            return ox_fail(err, cap, "gpu: cannot read input '%s' back", n->inputs[i]);
    }
    return run_node_cpu(x, n, err, cap);
}

static const OxKindOp cpu_ew_ops[] = {
    { "Add", EW_ADD }, { "Sub", EW_SUB }, { "Mul", EW_MUL },
    { "Div", EW_DIV }, { "Where", EW_WHERE }, { "Equal", EW_EQ },
    { "Less", EW_LESS }, { "GreaterOrEqual", EW_GE },
    { "LessOrEqual", EW_LE }, { "Greater", EW_GT }, { "Pow", EW_POW },
};
static const OxKindOp cpu_un_ops[] = {
    { "Sqrt", UN_SQRT }, { "Reciprocal", UN_RECIP },
    { "Sigmoid", UN_SIGMOID }, { "Not", UN_NOT }, { "IsNaN", UN_ISNAN },
    { "Tanh", UN_TANH }, { "Exp", UN_EXP }, { "Neg", UN_NEG },
    { "Ceil", UN_CEIL }, { "Floor", UN_FLOOR }, { "Erf", UN_ERF }, { "Relu", UN_RELU },
    { "LeakyRelu", UN_LEAKY }, { "Softplus", UN_SOFTPLUS },
    { "Abs", UN_ABS }, { "Sin", UN_SIN }, { "Cos", UN_COS },
    { "Round", UN_ROUND },
};
static const OxKindOp cpu_reduce_ops[] = {
    { "ReduceMean", RD_MEAN }, { "ReduceSum", RD_SUM },
    { "ReduceMin", RD_MIN }, { "ReduceMax", RD_MAX }, { "ReduceL2", RD_L2 },
};
static const OxKindOp cpu_softmax_ops[] = {
    { "Softmax", SM_SOFTMAX }, { "LogSoftmax", SM_LOGSOFTMAX },
};
static const OxKindOp cpu_logical_ops[] = {
    { "And", 1 }, { "Or", 0 },
};
static int ox_min_node(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    return ox_exec_minmax(x, n, 0, err, cap);
}
static int ox_max_node(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    return ox_exec_minmax(x, n, 1, err, cap);
}
static const OxSimpleOp cpu_simple_ops[] = {
    { "Min", ox_min_node }, { "Max", ox_max_node },
    { "Gemm", ox_exec_gemm }, { "AveragePool", ox_exec_avgpool },
    { "ScatterElements", ox_exec_scatter_elements },
    { "Col2Im", ox_exec_col2im },
    { "Cast", ox_exec_cast }, { "Shape", ox_exec_shape },
    { "Reshape", ox_exec_reshape }, { "Flatten", ox_exec_flatten },
    { "Identity", ox_exec_identity },
    { "Transpose", ox_exec_transpose },
    { "Concat", ox_exec_concat }, { "Squeeze", ox_exec_squeeze },
    { "Unsqueeze", ox_exec_unsqueeze }, { "Gather", ox_exec_gather },
    { "Slice", ox_exec_slice }, { "Split", ox_exec_split },
    { "Pad", ox_exec_pad }, { "Expand", ox_exec_expand },
    { "Tile", ox_exec_tile },
    { "Range", ox_exec_range }, { "Clip", ox_exec_clip }, { "Mod", ox_exec_mod },
    { "MatMul", ox_exec_matmul }, { "MatMulInteger", ox_exec_matmulinteger },
    { "DynamicQuantizeLinear", ox_exec_dynquant },
    { "DynamicQuantizeLSTM", ox_exec_dynamic_quantize_lstm },
    { "LSTM", ox_exec_lstm },
    { "Conv", ox_exec_conv }, { "ConvTranspose", ox_exec_convt },
    { "Constant", ox_exec_constant },
    { "ConstantOfShape", ox_exec_constant_of_shape },
    { "LayerNormalization", ox_exec_layer_norm },
    { "ScatterND", ox_exec_scatter_nd }, { "GatherND", ox_exec_gather_nd },
    { "GatherElements", ox_exec_gather_elements },
    { "CumSum", ox_exec_cumsum }, { "NonZero", ox_exec_nonzero },
    { "RandomNormalLike", ox_exec_random_normal_like },
};

static int run_node_cpu(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const char *op = n->op_type ? n->op_type : "";
    const OxSimpleOp *s = simple_find(cpu_simple_ops, OX_N(cpu_simple_ops), op);
    if (s) return s->fn(x, n, err, cap);
    const OxKindOp *k;
    if ((k = kind_find(cpu_ew_ops, OX_N(cpu_ew_ops), op)))
        return ox_exec_elementwise(x, n, k->kind, err, cap);
    if ((k = kind_find(cpu_un_ops, OX_N(cpu_un_ops), op))) {
        float param = k->kind == UN_LEAKY ? 0.01f : 0;
        const OnnxAttr *al = onnx_attr(n, "alpha");
        if (al) param = (float)al->f;
        return ox_exec_unary(x, n, k->kind, param, err, cap);
    }
    if ((k = kind_find(cpu_reduce_ops, OX_N(cpu_reduce_ops), op)))
        return ox_exec_reduce(x, n, k->kind, err, cap);
    if ((k = kind_find(cpu_softmax_ops, OX_N(cpu_softmax_ops), op)))
        return ox_exec_softmax(x, n, k->kind, err, cap);
    if ((k = kind_find(cpu_logical_ops, OX_N(cpu_logical_ops), op)))
        return ox_exec_logical(x, n, k->kind, err, cap);
    return ox_fail(err, cap, "unsupported operator '%s' (node %s)", op,
                n->name ? n->name : "?");
}

// Diagnostics: the names the executor implements. gpu != 0 reports the device
// subset. The test suite uses this to prove the two lists do not drift.
int ox_op_count(int gpu) {
    if (gpu)
        return OX_N(gpu_simple_ops) + OX_N(gpu_ew_ops) + OX_N(gpu_un_ops) +
               OX_N(gpu_reduce_ops) + OX_N(gpu_softmax_ops);
    return OX_N(cpu_simple_ops) + OX_N(cpu_ew_ops) + OX_N(cpu_un_ops) +
           OX_N(cpu_reduce_ops) + OX_N(cpu_softmax_ops) +
           OX_N(cpu_logical_ops);
}

const char *ox_op_name(int gpu, int i) {
    if (gpu) {
        if (i < 0) return NULL;
        if (i < OX_N(gpu_simple_ops)) return gpu_simple_ops[i].name;
        i -= OX_N(gpu_simple_ops);
        if (i < OX_N(gpu_ew_ops)) return gpu_ew_ops[i].name;
        i -= OX_N(gpu_ew_ops);
        if (i < OX_N(gpu_un_ops)) return gpu_un_ops[i].name;
        i -= OX_N(gpu_un_ops);
        if (i < OX_N(gpu_reduce_ops)) return gpu_reduce_ops[i].name;
        i -= OX_N(gpu_reduce_ops);
        if (i < OX_N(gpu_softmax_ops)) return gpu_softmax_ops[i].name;
        return NULL;
    }
    if (i < 0) return NULL;
    if (i < OX_N(cpu_simple_ops)) return cpu_simple_ops[i].name;
    i -= OX_N(cpu_simple_ops);
    if (i < OX_N(cpu_ew_ops)) return cpu_ew_ops[i].name;
    i -= OX_N(cpu_ew_ops);
    if (i < OX_N(cpu_un_ops)) return cpu_un_ops[i].name;
    i -= OX_N(cpu_un_ops);
    if (i < OX_N(cpu_reduce_ops)) return cpu_reduce_ops[i].name;
    i -= OX_N(cpu_reduce_ops);
    if (i < OX_N(cpu_softmax_ops)) return cpu_softmax_ops[i].name;
    i -= OX_N(cpu_softmax_ops);
    if (i < OX_N(cpu_logical_ops)) return cpu_logical_ops[i].name;
    return NULL;
}

// Reference counting: an intermediate is released as soon as its last
// consumer has run, which keeps host and device memory bounded and lets the
// device allocator recycle buffers instead of paying cuMemAlloc per node.
static void count_uses(OnnxExec *x) {
    for (int i = 0; i < x->m->n_outputs; i++) {
        Entry *e = ox_map_find(x, x->m->outputs[i].name);
        if (e) e->pinned = 1;
    }
    if (x->keep_all) return;
    // Values are created as the run proceeds, so the consumer counts have to be
    // planned up front by name; ox_map_put attaches them on creation.
    x->nub = 8192;
    x->ub = calloc(x->nub, sizeof *x->ub);
    if (!x->ub) { x->nub = 0; return; }
    for (int i = x->range_first; i < x->range_last; i++) {
        const OnnxNode *n = &x->m->nodes[i];
        for (int j = 0; j < n->n_inputs; j++) {
            if (!n->inputs[j] || !n->inputs[j][0]) continue;
            size_t b = hash_str(n->inputs[j]) % x->nub;
            UseCount *u = x->ub[b];
            while (u && strcmp(u->name, n->inputs[j])) u = u->next;
            if (!u) {
                u = calloc(1, sizeof *u);
                if (!u) continue;
                u->name = strdup(n->inputs[j]);
                u->next = x->ub[b];
                x->ub[b] = u;
            }
            u->n++;
        }
    }
    // Outputs that do not exist yet must stay observable after the last
    // consumer has run; a negative count marks them pinned on creation.
    for (int pass = 0; pass < 2; pass++) {
      int cnt = pass == 0 ? x->m->n_outputs : x->n_pins;
      for (int i = 0; i < cnt; i++) {
        const char *name = pass == 0 ? x->m->outputs[i].name : x->pins[i];
        if (!name || !name[0]) continue;
        size_t b = hash_str(name) % x->nub;
        UseCount *u = x->ub[b];
        while (u && strcmp(u->name, name)) u = u->next;
        if (!u) {
            u = calloc(1, sizeof *u);
            if (!u) continue;
            u->name = strdup(name);
            u->next = x->ub[b];
            x->ub[b] = u;
        }
        u->n = -1;
      }
    }
}

static void free_uses(OnnxExec *x) {
    if (!x->ub) return;
    for (size_t b = 0; b < x->nub; b++) {
        UseCount *u = x->ub[b];
        while (u) { UseCount *nx = u->next; free(u->name); free(u); u = nx; }
    }
    free(x->ub);
    x->ub = NULL;
    x->nub = 0;
}

static void drain_outputs(OnnxExec *x, const OnnxNode *n) {
    if (!x->keep_all) return;
    for (int j = 0; j < n->n_outputs; j++) {
        if (!n->outputs[j] || !n->outputs[j][0]) continue;
        Entry *e = ox_map_find(x, n->outputs[j]);
        if (!e || e->pinned || !e->t->dev_ok) continue;
        if (ox_ot_host(x, e->t)) continue;
        ot_drop_dev(e->t);
    }
}

static int planned_use_count(const OnnxExec *x, const char *name) {
    if (!x->ub || !name) return -1;
    size_t b = hash_str(name) % x->nub;
    const UseCount *u = x->ub[b];
    while (u && strcmp(u->name, name)) u = u->next;
    return u ? u->n : -1;
}

static void release_inputs(OnnxExec *x, const OnnxNode *n) {
    if (x->keep_all) return;
    for (int j = 0; j < n->n_inputs; j++) {
        if (!n->inputs[j] || !n->inputs[j][0]) continue;
        Entry *e = ox_map_find(x, n->inputs[j]);
        if (!e || e->pinned) continue;
        if (getenv("OX_LIVE_DEBUG") && !strcmp(n->inputs[j], "val_2"))
            fprintf(stderr, "[live] node %s uses val_2 -> %d\n", n->name, e->refs - 1);
        if (--e->refs > 0) continue;
        OtTensor *t = e->t;
        ox_map_remove(x, n->inputs[j]);
        ox_ot_release(t);
    }
}

int ox_run(OnnxExec *x, char *err, size_t errcap) {
    int prof = getenv("OX_PROF") != NULL;
    // Opt-in: bracket every GPU node with events and synchronise, so the
    // printed time is what the card spent on that node rather than host
    // submission time. Serialises the pipeline, use it for attribution only.
    int gt = x->accel && getenv("OX_GPU_TIME") != NULL;
    void *gt0 = NULL, *gt1 = NULL;
    if (gt) {
        if (og_ev_create(&gt0) || og_ev_create(&gt1)) gt = 0;
        else fprintf(stderr, "[gt] run\n");
    }
    struct timespec wall0, wall1;
    clock_gettime(CLOCK_MONOTONIC, &wall0);
    // OX_GPU_SPAN: one event pair around the whole node loop. With no per-node
    // sync it measures the card's real critical path, gaps included.
    // OX_GPU_LOG: one event pair per node, no per-node sync. At the end the
    // log is folded into per-kernel times and the idle gap between kernels.
    int glog = x->accel && getenv("OX_GPU_LOG") != NULL;
    int nlog = glog ? x->m->n_nodes : 0;
    void **evs = NULL, **eve = NULL;
    int *gidx = NULL;
    if (glog) {
        evs = calloc((size_t)nlog, sizeof *evs);
        eve = calloc((size_t)nlog, sizeof *eve);
        gidx = calloc((size_t)nlog, sizeof *gidx);
        for (int i = 0; i < nlog; i++)
            if (og_ev_create(&evs[i]) || og_ev_create(&eve[i])) { glog = 0; break; }
    }
    int span = x->accel && getenv("OX_GPU_SPAN") != NULL;
    void *sp0 = NULL, *sp1 = NULL;
    if (span && (og_ev_create(&sp0) || og_ev_create(&sp1))) span = 0;
    if (span) og_ev_record(sp0);
    count_uses(x);
    size_t xup0 = og_up_bytes(), xdn0 = og_dn_bytes();
    struct { char op[24]; double sec; long n; } tab[64];
    int ntab = 0;
    for (int i = x->range_first; i < x->range_last; i++) {
        // Fuse Sub -> Div(scalar) -> Transpose -> Cast(f64->f32) in the
        // iSTFT magnitude tail: compute and transpose in one pass straight
        // to f32 instead of three full multi-megabyte tensor passes.
        if (!x->accel && !getenv("OX_DUMP") && i + 3 < x->range_last) {
            const OnnxNode *s0 = &x->m->nodes[i];
            const OnnxNode *d0 = &x->m->nodes[i + 1];
            const OnnxNode *t0 = &x->m->nodes[i + 2];
            const OnnxNode *c0 = &x->m->nodes[i + 3];
            int ok = s0->n_outputs >= 1 && d0->n_outputs >= 1 &&
                     t0->n_outputs >= 1 && s0->outputs[0] &&
                     d0->outputs[0] && t0->outputs[0] &&
                     !ox_map_find(x, s0->outputs[0]) &&
                     !ox_map_find(x, d0->outputs[0]) &&
                     !ox_map_find(x, t0->outputs[0]) &&
                     planned_use_count(x, s0->outputs[0]) == 1 &&
                     planned_use_count(x, d0->outputs[0]) == 1 &&
                     planned_use_count(x, t0->outputs[0]) == 1;
            if (ok && ox_subdiv_trcast_supported(x, s0, d0, t0, c0)) {
                x->last_node = i;
                free(x->last_op);
                x->last_op = c0->name ? strdup(c0->name) : NULL;
                char msg[256];
                msg[0] = 0;
                struct timespec a, b;
                if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                if (ox_exec_subdiv_trcast(x, s0, d0, t0, c0, msg, sizeof msg))
                    return ox_fail(err, errcap, "node %d (Sub+Div+Transpose+Cast): %s",
                                   i, msg);
                release_inputs(x, s0);
                release_inputs(x, d0);
                release_inputs(x, t0);
                release_inputs(x, c0);
                if (prof) {
                    clock_gettime(CLOCK_MONOTONIC, &b);
                    double dt = (double)(b.tv_sec - a.tv_sec) +
                                (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                    const char *op = "SubDivTrCast";
                    if (getenv("OX_TRACE")) {
                        fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                i, op, c0->name ? c0->name : "?", dt * 1e3);
                    }
                    int k = 0;
                    for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                    if (k == ntab && ntab < 64) {
                        ntab++;
                        snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                        tab[k].sec = 0;
                        tab[k].n = 0;
                    }
                    if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                }
                i += 3;
                continue;
            }
        }
        // Fuse the iSTFT prep chain directly into the DFT tail: compute the
        // real/imaginary prep values into the DFT input buffers, skipping the
        // two [N,F] intermediates and a parallel dispatch.
        if (!x->accel && !getenv("OX_DUMP") && i + 25 < x->range_last) {
            const OnnxNode *pd[26];
            int ok = 1;
            for (int q = 0; q < 26; q++) pd[q] = &x->m->nodes[i + q];
            for (int q = 0; q < 26 && ok; q++) {
                if (pd[q]->n_outputs < 1) { ok = 0; break; }
                for (int o = 0; o < pd[q]->n_outputs; o++) {
                    const char *on = pd[q]->outputs[o];
                    if (!on || ox_map_find(x, on)) { ok = 0; break; }
                    if (q == 25) continue;
                    int internal = 0;
                    for (int aa = 0; aa < 26; aa++)
                        for (int bb = 0; bb < pd[aa]->n_inputs; bb++)
                            if (pd[aa]->inputs[bb] &&
                                !strcmp(pd[aa]->inputs[bb], on))
                                internal++;
                    if (internal < 1 ||
                        internal != planned_use_count(x, on)) {
                        ok = 0;
                        break;
                    }
                }
            }
            if (ok && ox_istft_prepdft_supported(x, pd)) {
                x->last_node = i;
                free(x->last_op);
                x->last_op = pd[25]->name ? strdup(pd[25]->name) : NULL;
                char msg[256];
                msg[0] = 0;
                struct timespec a, b;
                if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                if (ox_exec_istft_prepdft(x, pd, msg, sizeof msg))
                    return ox_fail(err, errcap, "node %d (IstftPrepDft): %s",
                                   i, msg);
                for (int q = 0; q < 26; q++) release_inputs(x, pd[q]);
                if (prof) {
                    clock_gettime(CLOCK_MONOTONIC, &b);
                    double dt = (double)(b.tv_sec - a.tv_sec) +
                                (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                    const char *op = "IstftPrepDft";
                    if (getenv("OX_TRACE")) {
                        fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                i, op, pd[25]->name ? pd[25]->name : "?",
                                dt * 1e3);
                    }
                    int k = 0;
                    for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                    if (k == ntab && ntab < 64) {
                        ntab++;
                        snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                        tab[k].sec = 0;
                        tab[k].n = 0;
                    }
                    if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                }
                i += 25;
                continue;
            }
        }
        // Fuse the iSTFT prep chain: Transpose -> Split -> Exp -> Clip ->
        // Cos/Sin -> complex mirror/concat. Writes the two real/imaginary
        // f32 buffers for IstftDft without intermediates.
        if (!x->accel && !getenv("OX_DUMP") && i + 14 < x->range_last) {
            const OnnxNode *pn[15];
            int ok = 1;
            for (int q = 0; q < 15; q++) pn[q] = &x->m->nodes[i + q];
            for (int q = 0; q < 15 && ok; q++) {
                if (pn[q]->n_outputs < 1) { ok = 0; break; }
                for (int o = 0; o < pn[q]->n_outputs; o++) {
                    const char *on = pn[q]->outputs[o];
                    if (!on || ox_map_find(x, on)) { ok = 0; break; }
                    int internal = 0;
                    for (int aa = 0; aa < 15; aa++)
                        for (int bb = 0; bb < pn[aa]->n_inputs; bb++)
                            if (pn[aa]->inputs[bb] &&
                                !strcmp(pn[aa]->inputs[bb], on))
                                internal++;
                    if (q == 10 || q == 14) {
                        if (internal != 0) ok = 0;
                    } else if (internal < 1 ||
                               internal != planned_use_count(x, on)) {
                        ok = 0;
                    }
                    if (!ok) break;
                }
            }
            if (ok && ox_istft_prep_supported(x, pn)) {
                x->last_node = i;
                free(x->last_op);
                x->last_op = pn[14]->name ? strdup(pn[14]->name) : NULL;
                char msg[256];
                msg[0] = 0;
                struct timespec a, b;
                if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                if (ox_exec_istft_prep(x, pn, msg, sizeof msg))
                    return ox_fail(err, errcap, "node %d (IstftPrep): %s",
                                   i, msg);
                for (int q = 0; q < 15; q++) release_inputs(x, pn[q]);
                if (prof) {
                    clock_gettime(CLOCK_MONOTONIC, &b);
                    double dt = (double)(b.tv_sec - a.tv_sec) +
                                (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                    const char *op = "IstftPrep";
                    if (getenv("OX_TRACE")) {
                        fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                i, op, pn[14]->name ? pn[14]->name : "?",
                                dt * 1e3);
                    }
                    int k = 0;
                    for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                    if (k == ntab && ntab < 64) {
                        ntab++;
                        snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                        tab[k].sec = 0;
                        tab[k].n = 0;
                    }
                    if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                }
                i += 14;
                continue;
            }
        }
        // Fuse the iSTFT DFT tail: Transpose, Cast, Transpose, Cast,
        // MatMul, MatMul, Sub, Div, Transpose, Cast, Mul(window). The two
        // MatMuls are recognised DFT matrices; evaluate them as vectorised
        // FFTs straight from the f32 [1,N,F] inputs and write the final
        // windowed f32 buffer, skipping all f64 intermediates.
        if (!x->accel && !getenv("OX_DUMP") && i + 10 < x->range_last) {
            const OnnxNode *dn[11];
            int ok = 1;
            for (int q = 0; q < 11; q++) dn[q] = &x->m->nodes[i + q];
            for (int q = 0; q < 10 && ok; q++) {
                if (dn[q]->n_outputs < 1 || !dn[q]->outputs[0] ||
                    ox_map_find(x, dn[q]->outputs[0])) {
                    ok = 0;
                    break;
                }
                int internal = 0;
                for (int aa = 0; aa < 11; aa++)
                    for (int bb = 0; bb < dn[aa]->n_inputs; bb++)
                        if (dn[aa]->inputs[bb] &&
                            !strcmp(dn[aa]->inputs[bb], dn[q]->outputs[0]))
                            internal++;
                if (internal != 1 ||
                    planned_use_count(x, dn[q]->outputs[0]) != 1)
                    ok = 0;
            }
            if (ok && !ox_map_find(x, dn[10]->outputs[0]) &&
                ox_istft_dft_supported(x, dn)) {
                x->last_node = i;
                free(x->last_op);
                x->last_op = dn[10]->name ? strdup(dn[10]->name) : NULL;
                char msg[256];
                msg[0] = 0;
                struct timespec a, b;
                if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                if (ox_exec_istft_dft(x, dn, msg, sizeof msg))
                    return ox_fail(err, errcap, "node %d (IstftDft): %s",
                                   i, msg);
                for (int q = 0; q < 11; q++) release_inputs(x, dn[q]);
                if (prof) {
                    clock_gettime(CLOCK_MONOTONIC, &b);
                    double dt = (double)(b.tv_sec - a.tv_sec) +
                                (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                    const char *op = "IstftDft";
                    if (getenv("OX_TRACE")) {
                        fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                i, op, dn[10]->name ? dn[10]->name : "?", dt * 1e3);
                    }
                    int k = 0;
                    for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                    if (k == ntab && ntab < 64) {
                        ntab++;
                        snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                        tab[k].sec = 0;
                        tab[k].n = 0;
                    }
                    if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                }
                i += 10;
                continue;
            }
        }
        // Fuse Expand(window^2) -> Transpose -> Col2Im overlap-add: the
        // expanded tensor is just the 1-D window repeated per frame, so the
        // overlap sum is written straight from it without the 2-D buffer.
        if (!x->accel && !getenv("OX_DUMP") && i + 2 < x->range_last) {
            const OnnxNode *e0 = &x->m->nodes[i];
            const OnnxNode *t0 = &x->m->nodes[i + 1];
            const OnnxNode *c0 = &x->m->nodes[i + 2];
            if (e0->op_type && t0->op_type && c0->op_type &&
                e0->n_outputs >= 1 && e0->outputs[0] &&
                t0->n_inputs >= 1 && t0->inputs[0] &&
                t0->n_outputs >= 1 && t0->outputs[0] &&
                c0->n_inputs >= 1 && c0->inputs[0] &&
                c0->n_outputs >= 1 && c0->outputs[0] &&
                !ox_map_find(x, e0->outputs[0]) &&
                !ox_map_find(x, t0->outputs[0]) &&
                !ox_map_find(x, c0->outputs[0]) &&
                !strcmp(t0->inputs[0], e0->outputs[0]) &&
                !strcmp(c0->inputs[0], t0->outputs[0]) &&
                planned_use_count(x, e0->outputs[0]) == 1 &&
                planned_use_count(x, t0->outputs[0]) == 1 &&
                ox_col2im_win_sq_supported(x, e0, t0, c0)) {
                x->last_node = i;
                free(x->last_op);
                x->last_op = c0->name ? strdup(c0->name) : NULL;
                char msg[256];
                msg[0] = 0;
                struct timespec a, b;
                if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                if (ox_exec_col2im_win_sq(x, e0, c0, msg, sizeof msg))
                    return ox_fail(err, errcap, "node %d (WinSqCol2Im): %s",
                                   i, msg);
                release_inputs(x, e0);
                release_inputs(x, t0);
                release_inputs(x, c0);
                if (prof) {
                    clock_gettime(CLOCK_MONOTONIC, &b);
                    double dt = (double)(b.tv_sec - a.tv_sec) +
                                (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                    const char *op = "WinSqCol2Im";
                    if (getenv("OX_TRACE")) {
                        fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                i, op, c0->name ? c0->name : "?", dt * 1e3);
                    }
                    int k = 0;
                    for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                    if (k == ntab && ntab < 64) {
                        ntab++;
                        snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                        tab[k].sec = 0;
                        tab[k].n = 0;
                    }
                    if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                }
                i += 2;
                continue;
            }
        }
        // Fuse the iSTFT complex-mirror chain: 2 Mul, 4 Slice, Neg and
        // 2 Concat into one pass writing the mirrored real/imag buffers.
        if (!x->accel && !getenv("OX_DUMP") && i + 8 < x->range_last) {
            const OnnxNode *cn[9];
            int ok = 1;
            for (int q = 0; q < 9; q++) cn[q] = &x->m->nodes[i + q];
            for (int q = 0; q < 9 && ok; q++) {
                if (!cn[q]->op_type || cn[q]->n_outputs < 1 ||
                    !cn[q]->outputs[0] ||
                    (q < 8 && ox_map_find(x, cn[q]->outputs[0]))) {
                    ok = 0;
                    break;
                }
                if (q == 4 || q >= 8) continue;
                int internal = 0;
                for (int a = 0; a < 9; a++)
                    for (int b = 0; b < cn[a]->n_inputs; b++)
                        if (cn[a]->inputs[b] &&
                            !strcmp(cn[a]->inputs[b], cn[q]->outputs[0]))
                            internal++;
                if (internal == 0 ||
                    planned_use_count(x, cn[q]->outputs[0]) != internal)
                    ok = 0;
            }
            if (ok && !ox_map_find(x, cn[8]->outputs[0]) &&
                ox_cmplxcat_supported(x, cn)) {
                x->last_node = i;
                free(x->last_op);
                x->last_op = cn[8]->name ? strdup(cn[8]->name) : NULL;
                char msg[256];
                msg[0] = 0;
                struct timespec a, b;
                if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                if (ox_exec_cmplxcat(x, cn, msg, sizeof msg))
                    return ox_fail(err, errcap, "node %d (CmplxCat): %s",
                                   i, msg);
                for (int q = 0; q < 9; q++) release_inputs(x, cn[q]);
                if (prof) {
                    clock_gettime(CLOCK_MONOTONIC, &b);
                    double dt = (double)(b.tv_sec - a.tv_sec) +
                                (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                    const char *op = "CmplxCat";
                    if (getenv("OX_TRACE")) {
                        fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                i, op, cn[8]->name ? cn[8]->name : "?", dt * 1e3);
                    }
                    int k = 0;
                    for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                    if (k == ntab && ntab < 64) {
                        ntab++;
                        snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                        tab[k].sec = 0;
                        tab[k].n = 0;
                    }
                    if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                }
                i += 8;
                continue;
            }
        }
        // Fuse the nine-node RMSNorm chain (ReduceMean, Sub, Pow,
        // ReduceMean, Add, Sqrt, Div, Mul, Add) into one row-wise pass.
        if (!x->accel && !getenv("OX_DUMP") && i + 8 < x->range_last) {
            const OnnxNode *rn[9];
            int ok = 1;
            for (int q = 0; q < 9; q++) rn[q] = &x->m->nodes[i + q];
            for (int q = 0; q < 8 && ok; q++) {
                if (!rn[q]->op_type || rn[q]->n_outputs < 1 ||
                    !rn[q]->outputs[0] ||
                    ox_map_find(x, rn[q]->outputs[0])) {
                    ok = 0;
                    break;
                }
                int internal = 0;
                for (int a = 0; a < 9; a++)
                    for (int b = 0; b < rn[a]->n_inputs; b++)
                        if (rn[a]->inputs[b] &&
                            !strcmp(rn[a]->inputs[b], rn[q]->outputs[0]))
                            internal++;
                if (internal == 0 ||
                    planned_use_count(x, rn[q]->outputs[0]) != internal)
                    ok = 0;
            }
            if (ok && ox_rmsnorm9_supported(x, rn)) {
                x->last_node = i;
                free(x->last_op);
                x->last_op = rn[8]->name ? strdup(rn[8]->name) : NULL;
                char msg[256];
                msg[0] = 0;
                struct timespec a, b;
                if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                if (ox_exec_rmsnorm9(x, rn, msg, sizeof msg))
                    return ox_fail(err, errcap, "node %d (RMSNorm chain): %s",
                                   i, msg);
                for (int q = 0; q < 9; q++) release_inputs(x, rn[q]);
                if (prof) {
                    clock_gettime(CLOCK_MONOTONIC, &b);
                    double dt = (double)(b.tv_sec - a.tv_sec) +
                                (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                    const char *op = "RMSNormChain";
                    if (getenv("OX_TRACE")) {
                        fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                i, op, rn[8]->name ? rn[8]->name : "?", dt * 1e3);
                    }
                    int k = 0;
                    for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                    if (k == ntab && ntab < 64) {
                        ntab++;
                        snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                        tab[k].sec = 0;
                        tab[k].n = 0;
                    }
                    if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                }
                i += 8;
                continue;
            }
        }
        // Fuse Mul(per-channel scale) -> Transpose([0,2,1]) -> Add(residual)
        // in the vocoder residual blocks into one tiled pass.
        if (!x->accel && !getenv("OX_DUMP") && i + 2 < x->range_last) {
            const OnnxNode *m0 = &x->m->nodes[i];
            const OnnxNode *t1 = &x->m->nodes[i + 1];
            const OnnxNode *a2 = &x->m->nodes[i + 2];
            if (m0->op_type && t1->op_type && a2->op_type &&
                !strcmp(m0->op_type, "Mul") &&
                !strcmp(t1->op_type, "Transpose") &&
                !strcmp(a2->op_type, "Add") && m0->n_outputs >= 1 &&
                t1->n_outputs >= 1 && a2->n_outputs >= 1 &&
                m0->outputs[0] && t1->outputs[0] && a2->outputs[0] &&
                !ox_map_find(x, m0->outputs[0]) &&
                !ox_map_find(x, t1->outputs[0]) &&
                !ox_map_find(x, a2->outputs[0]) &&
                planned_use_count(x, m0->outputs[0]) == 1 &&
                planned_use_count(x, t1->outputs[0]) == 1 &&
                ox_scale_transpose_add_supported(x, m0, t1, a2)) {
                x->last_node = i;
                free(x->last_op);
                x->last_op = a2->name ? strdup(a2->name) : NULL;
                char msg[256];
                msg[0] = 0;
                struct timespec ta, tb;
                if (prof) clock_gettime(CLOCK_MONOTONIC, &ta);
                if (ox_exec_scale_transpose_add(x, m0, t1, a2, msg, sizeof msg))
                    return ox_fail(err, errcap, "node %d (ScaleTrAdd): %s",
                                   i, msg);
                release_inputs(x, m0);
                release_inputs(x, t1);
                release_inputs(x, a2);
                if (prof) {
                    clock_gettime(CLOCK_MONOTONIC, &tb);
                    double dt = (double)(tb.tv_sec - ta.tv_sec) +
                                (double)(tb.tv_nsec - ta.tv_nsec) / 1e9;
                    const char *op = "ScaleTrAdd";
                    if (getenv("OX_TRACE")) {
                        fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                i, op, a2->name ? a2->name : "?", dt * 1e3);
                    }
                    int k = 0;
                    for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                    if (k == ntab && ntab < 64) {
                        ntab++;
                        snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                        tab[k].sec = 0;
                        tab[k].n = 0;
                    }
                    if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                }
                i += 2;
                continue;
            }
        }
        // Fuse Transpose -> Split(axis 1, two halves) for the iSTFT
        // tail: write the two split halves straight from the source
        // without materialising the full transposed matrix.
        if (!x->accel && !getenv("OX_DUMP") && i + 1 < x->range_last) {
            const OnnxNode *tr = &x->m->nodes[i];
            const OnnxNode *c = &x->m->nodes[i + 1];
            if (tr->op_type && c->op_type &&
                !strcmp(tr->op_type, "Transpose") &&
                !strcmp(c->op_type, "Split") && tr->n_outputs >= 1 &&
                tr->outputs[0] && c->n_inputs >= 1 && c->inputs[0] &&
                !strcmp(tr->outputs[0], c->inputs[0]) &&
                c->n_outputs == 2 && c->outputs[0] && c->outputs[1] &&
                !ox_map_find(x, tr->outputs[0]) &&
                !ox_map_find(x, c->outputs[0]) &&
                !ox_map_find(x, c->outputs[1]) &&
                planned_use_count(x, tr->outputs[0]) == 1 &&
                tr->n_inputs >= 1 && tr->inputs[0] &&
                ox_map_find(x, tr->inputs[0])) {
                const OtTensor *ta = ox_map_find(x, tr->inputs[0])->t;
                if (ox_transpose_split_supported(ta, tr, c)) {
                    x->last_node = i;
                    free(x->last_op);
                    x->last_op = c->name ? strdup(c->name) : NULL;
                    char msg[256];
                    msg[0] = 0;
                    struct timespec a, b;
                    if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                    if (ox_exec_transpose_split(x, tr, c, msg, sizeof msg))
                        return ox_fail(err, errcap, "node %d (Transpose+Split): %s",
                                       i, msg);
                    release_inputs(x, tr);
                    release_inputs(x, c);
                    if (prof) {
                        clock_gettime(CLOCK_MONOTONIC, &b);
                        double dt = (double)(b.tv_sec - a.tv_sec) +
                                    (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                        const char *op = "TransposeSplit";
                        if (getenv("OX_TRACE")) {
                            fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                    i, op, c->name ? c->name : "?", dt * 1e3);
                        }
                        int k = 0;
                        for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                        if (k == ntab && ntab < 64) {
                            ntab++;
                            snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                            tab[k].sec = 0;
                            tab[k].n = 0;
                        }
                        if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                    }
                    i++;
                    continue;
                }
            }
        }
        // Fuse Transpose -> Cast(f32<->f64) for single-consumer 2-D/3-D
        // transposes: transposing directly into the destination width avoids
        // materialising a multi-megabyte intermediate tensor.
        if (!x->accel && !getenv("OX_DUMP") && i + 1 < x->range_last) {
            const OnnxNode *tr = &x->m->nodes[i];
            const OnnxNode *c = &x->m->nodes[i + 1];
            if (tr->op_type && c->op_type &&
                !strcmp(tr->op_type, "Transpose") &&
                !strcmp(c->op_type, "Cast") && tr->n_outputs >= 1 &&
                tr->outputs[0] && c->n_inputs >= 1 && c->inputs[0] &&
                !strcmp(tr->outputs[0], c->inputs[0]) &&
                !ox_map_find(x, tr->outputs[0]) &&
                planned_use_count(x, tr->outputs[0]) == 1 &&
                tr->n_inputs >= 1 && tr->inputs[0] &&
                ox_map_find(x, tr->inputs[0])) {
                const OtTensor *ta = ox_map_find(x, tr->inputs[0])->t;
                if (ox_transpose_cast_supported(ta, tr, c)) {
                    x->last_node = i;
                    free(x->last_op);
                    x->last_op = c->name ? strdup(c->name) : NULL;
                    char msg[256];
                    msg[0] = 0;
                    struct timespec a, b;
                    if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                    if (ox_exec_transpose_cast(x, tr, c, msg, sizeof msg))
                        return ox_fail(err, errcap, "node %d (Transpose+Cast): %s",
                                       i, msg);
                    release_inputs(x, tr);
                    release_inputs(x, c);
                    if (prof) {
                        clock_gettime(CLOCK_MONOTONIC, &b);
                        double dt = (double)(b.tv_sec - a.tv_sec) +
                                    (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                        const char *op = "TransposeCast";
                        if (getenv("OX_TRACE")) {
                            fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                    i, op, c->name ? c->name : "?", dt * 1e3);
                        }
                        int k = 0;
                        for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                        if (k == ntab && ntab < 64) {
                            ntab++;
                            snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                            tab[k].sec = 0;
                            tab[k].n = 0;
                        }
                        if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                    }
                    i++;
                    continue;
                }
            }
            // Fuse MatMul -> Add(per-column bias): add the bias in the GEMM
            // epilogue instead of a separate full-tensor pass and allocation.
            if (tr->op_type && c->op_type &&
                !strcmp(tr->op_type, "MatMul") &&
                !strcmp(c->op_type, "Add") && tr->n_outputs >= 1 &&
                tr->outputs[0] && c->n_inputs == 2 &&
                !ox_map_find(x, tr->outputs[0]) &&
                planned_use_count(x, tr->outputs[0]) == 1 &&
                ox_matmul_add_supported(x, tr, c)) {
                x->last_node = i;
                free(x->last_op);
                x->last_op = c->name ? strdup(c->name) : NULL;
                char msg[256];
                msg[0] = 0;
                struct timespec a, b;
                if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                if (ox_exec_matmul_fused_add(x, tr, c, msg, sizeof msg))
                    return ox_fail(err, errcap, "node %d (MatMul+Add): %s",
                                   i, msg);
                release_inputs(x, tr);
                release_inputs(x, c);
                if (prof) {
                    clock_gettime(CLOCK_MONOTONIC, &b);
                    double dt = (double)(b.tv_sec - a.tv_sec) +
                                (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                    const char *op = "MatMulAdd";
                    if (getenv("OX_TRACE")) {
                        fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                i, op, c->name ? c->name : "?", dt * 1e3);
                    }
                    int k = 0;
                    for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                    if (k == ntab && ntab < 64) {
                        ntab++;
                        snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                        tab[k].sec = 0;
                        tab[k].n = 0;
                    }
                    if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                }
                i++;
                continue;
            }
            // Fuse the five-element GELU chain (Div -> Erf -> Add -> Mul ->
            // Mul) into one pass when every intermediate is single-use.
            if (i + 4 < x->range_last) {
                const OnnxNode *g0 = &x->m->nodes[i];
                const OnnxNode *g1 = &x->m->nodes[i + 1];
                const OnnxNode *g2 = &x->m->nodes[i + 2];
                const OnnxNode *g3 = &x->m->nodes[i + 3];
                const OnnxNode *g4 = &x->m->nodes[i + 4];
                int fusible = g0->n_outputs >= 1 && g1->n_outputs >= 1 &&
                              g2->n_outputs >= 1 && g3->n_outputs >= 1 &&
                              g0->outputs[0] && g1->outputs[0] &&
                              g2->outputs[0] && g3->outputs[0] &&
                              !ox_map_find(x, g0->outputs[0]) &&
                              !ox_map_find(x, g1->outputs[0]) &&
                              !ox_map_find(x, g2->outputs[0]) &&
                              !ox_map_find(x, g3->outputs[0]) &&
                              planned_use_count(x, g0->outputs[0]) == 1 &&
                              planned_use_count(x, g1->outputs[0]) == 1 &&
                              planned_use_count(x, g2->outputs[0]) == 1 &&
                              planned_use_count(x, g3->outputs[0]) == 1;
                if (fusible &&
                    ox_gelu5_supported(x, g0, g1, g2, g3, g4)) {
                    x->last_node = i;
                    free(x->last_op);
                    x->last_op = g4->name ? strdup(g4->name) : NULL;
                    char msg[256];
                    msg[0] = 0;
                    struct timespec a, b;
                    if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
                    if (ox_exec_gelu5(x, g0, g2, g3, g4, msg, sizeof msg))
                        return ox_fail(err, errcap, "node %d (GELU chain): %s",
                                       i, msg);
                    release_inputs(x, g0);
                    release_inputs(x, g1);
                    release_inputs(x, g2);
                    release_inputs(x, g3);
                    release_inputs(x, g4);
                    if (prof) {
                        clock_gettime(CLOCK_MONOTONIC, &b);
                        double dt = (double)(b.tv_sec - a.tv_sec) +
                                    (double)(b.tv_nsec - a.tv_nsec) / 1e9;
                        const char *op = "GeluChain";
                        if (getenv("OX_TRACE")) {
                            fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up 0 dn 0\n",
                                    i, op, g4->name ? g4->name : "?", dt * 1e3);
                        }
                        int k = 0;
                        for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
                        if (k == ntab && ntab < 64) {
                            ntab++;
                            snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                            tab[k].sec = 0;
                            tab[k].n = 0;
                        }
                        if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
                    }
                    i += 4;
                    continue;
                }
            }
        }
        const OnnxNode *n = &x->m->nodes[i];
        x->last_node = i;
        free(x->last_op);
        x->last_op = n->name ? strdup(n->name) : NULL;
        char msg[256];
        msg[0] = 0;
        struct timespec a, b;
        if (prof) clock_gettime(CLOCK_MONOTONIC, &a);
        size_t up0 = og_up_bytes(), dn0 = og_dn_bytes();
        struct timespec ga, gb;
        int gslot = -1;
        if (glog && evs[i] && eve[i]) { gslot = i; og_ev_record(evs[i]); }
        if (gt) { clock_gettime(CLOCK_MONOTONIC, &ga); og_ev_record(gt0); }
        if (run_node(x, n, msg, sizeof msg)) {
            if (gt) { og_ev_destroy(gt0); og_ev_destroy(gt1); }
            return ox_fail(err, errcap, "node %d (%s, %s): %s", i,
                        n->op_type ? n->op_type : "?",
                        n->name ? n->name : "?", msg);
        }
        if (x->track_peak && x->accel) {
            size_t cur = ox_dev_bytes(x);
            if (cur > x->peak_dev) x->peak_dev = cur;
        }
        if (gslot >= 0) { og_ev_record(eve[gslot]); gidx[gslot] = 1; }
        if (gt) {
            og_ev_record(gt1);
            og_ev_sync(gt1);
            clock_gettime(CLOCK_MONOTONIC, &gb);
            if (x->last_gpu)
                fprintf(stderr, "[gt] %4d %-18s %-36s %8.3f %8.3f\n", i,
                        n->op_type ? n->op_type : "?",
                        n->name ? n->name : "?", og_ev_ms(gt0, gt1),
                        (double)(gb.tv_sec - ga.tv_sec) * 1e3 +
                        (double)(gb.tv_nsec - ga.tv_nsec) / 1e6);
        }
        release_inputs(x, n);
        drain_outputs(x, n);
        if (prof) {
            clock_gettime(CLOCK_MONOTONIC, &b);
            double dt = (double)(b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
            const char *op = n->op_type ? n->op_type : "?";
            if (getenv("OX_TRACE")) {
                const Entry *eo = n->n_outputs ? ox_map_find(x, n->outputs[0]) : NULL;
                const OtTensor *to = eo ? eo->t : NULL;
                fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up %zu dn %zu", i, op,
                        n->name ? n->name : "?", dt * 1e3, og_up_bytes() - up0,
                        og_dn_bytes() - dn0);
                if (getenv("OX_SHAPE") && to) {
                    fprintf(stderr, " dt=%s n=%zu [", onnx_dtype_name(to->dtype), to->nelem);
                    for (int d = 0; d < to->ndim; d++) fprintf(stderr, "%s%lld", d ? "," : "", (long long)to->dim[d]);
                    fprintf(stderr, "]");
                }
                fprintf(stderr, "\n");
            }
            // Fold every node that had to fall back to the CPU into one
            // pseudo-op, otherwise its cost hides inside the node's op type.
            char fbk[24];
            if (x->accel && !x->last_gpu) {
                snprintf(fbk, sizeof fbk, "cpu:%s", op);
                op = fbk;
            }
            int k = 0;
            for (; k < ntab; k++) if (!strcmp(tab[k].op, op)) break;
            if (k == ntab && ntab < 64) {
                ntab++;
                snprintf(tab[k].op, sizeof tab[k].op, "%s", op);
                tab[k].sec = 0;
                tab[k].n = 0;
            }
            if (k < ntab) { tab[k].sec += dt; tab[k].n++; }
        }
    }
    if (prof) {
        // Insertion sort descending by time.
        for (int i = 1; i < ntab; i++) {
            for (int j = i; j > 0 && tab[j].sec > tab[j - 1].sec; j--) {
                typeof(tab[0]) t = tab[j]; tab[j] = tab[j - 1]; tab[j - 1] = t;
            }
        }
        double total = 0;
        for (int k = 0; k < ntab; k++) total += tab[k].sec;
        fprintf(stderr, "[ox_prof] total %.3f s\n", total);
        for (int k = 0; k < ntab; k++)
            fprintf(stderr, "[ox_prof] %-20s %5ld  %8.3f s  %5.1f%%\n",
                    tab[k].op, tab[k].n, tab[k].sec, 100.0 * tab[k].sec / (total > 0 ? total : 1));
    }
    if (gt) { og_ev_destroy(gt0); og_ev_destroy(gt1); }
    if (glog) {
        og_sync();          // events must have completed before they are read
        double busy = 0, gap = 0;
        int nk = 0, prev = -1;
        for (int i = 0; i < nlog; i++) {
            if (!gidx[i]) continue;
            double d = og_ev_ms(evs[i], eve[i]);
            if (d < 0) d = 0;
            busy += d;
            nk++;
            if (prev >= 0) {
                double g = og_ev_ms(eve[prev], evs[i]);
                if (g > 0) { gap += g;
                    if (g > 0.3) fprintf(stderr, "[gap] %5.3f ms before %d %s\n",
                                         g, i, x->m->nodes[i].name ? x->m->nodes[i].name : "?"); }
            }
            prev = i;
        }
        fprintf(stderr, "[glog] %d gpu nodes, busy %.3f s, gap %.3f s\n",
                nk, busy / 1000.0, gap / 1000.0);
        // Same aggregation as OX_PROF, but with card-side kernel times.
        static char ot_op[64][24];
        static double ot_ms[64];
        static long ot_n[64];
        int not_ = 0;
        for (int i = 0; i < 64; i++) { ot_ms[i] = 0; ot_n[i] = 0; ot_op[i][0] = 0; }
        for (int i = 0; i < nlog; i++) {
            if (!gidx[i]) continue;
            double d = og_ev_ms(evs[i], eve[i]);
            if (d < 0) d = 0;
            const char *op = x->m->nodes[i].op_type ? x->m->nodes[i].op_type : "?";
            int k = 0;
            for (; k < not_; k++) if (!strcmp(ot_op[k], op)) break;
            if (k == not_ && not_ < 64) {
                not_++;
                snprintf(ot_op[k], sizeof ot_op[k], "%s", op);
            }
            if (k < not_) { ot_ms[k] += d; ot_n[k]++; }
        }
        for (int i = 1; i < not_; i++)
            for (int j = i; j > 0 && ot_ms[j] > ot_ms[j - 1]; j--) {
                double dm = ot_ms[j]; ot_ms[j] = ot_ms[j - 1]; ot_ms[j - 1] = dm;
                long dn = ot_n[j]; ot_n[j] = ot_n[j - 1]; ot_n[j - 1] = dn;
                char sb[24];
                memcpy(sb, ot_op[j], 24);
                memcpy(ot_op[j], ot_op[j - 1], 24);
                memcpy(ot_op[j - 1], sb, 24);
            }
        for (int k = 0; k < not_ && k < 18; k++)
            fprintf(stderr, "[gops] %-22s %5ld %8.3f s %5.1f%%\n", ot_op[k],
                    ot_n[k], ot_ms[k] / 1000.0, 100.0 * ot_ms[k] / (busy > 0 ? busy : 1));
        for (int i = 0; i < nlog; i++) { og_ev_destroy(evs[i]); og_ev_destroy(eve[i]); }
        free(evs); free(eve); free(gidx);
    }
    if (span) {
        og_ev_record(sp1);
        og_ev_sync(sp1);
        fprintf(stderr, "[span] gpu %.3f s\n", og_ev_ms(sp0, sp1) / 1000.0);
        og_ev_destroy(sp0);
        og_ev_destroy(sp1);
    }
    clock_gettime(CLOCK_MONOTONIC, &wall1);
    if (getenv("OX_XFER"))
        fprintf(stderr, "[xfer] run: up %zu B, dn %zu B, wall %.3f s\n",
                og_up_bytes() - xup0, og_dn_bytes() - xdn0,
                (double)(wall1.tv_sec - wall0.tv_sec) +
                (double)(wall1.tv_nsec - wall0.tv_nsec) / 1e9);
    free_uses(x);
    // Pull the declared graph outputs back to the host so normal callers can
    // read them without knowing about device residency.
    if (x->accel) {
        for (int i = 0; i < x->m->n_outputs; i++) {
            Entry *e = ox_map_find(x, x->m->outputs[i].name);
            if (e && ox_ot_host(x, e->t))
                return ox_fail(err, errcap, "gpu: cannot read output '%s'",
                            x->m->outputs[i].name);
        }
        for (int i = 0; i < x->n_pins; i++) {
            Entry *e = ox_map_find(x, x->pins[i]);
            if (e && ox_ot_host(x, e->t))
                return ox_fail(err, errcap, "gpu: cannot read pinned value '%s'",
                            x->pins[i]);
        }
    }
    if (x->n_fallback && !x->fb_warned) {
        x->fb_warned = 1;
        fprintf(stderr, "onnx: %d node(s) with a GPU kernel fell back to the "
                        "CPU (first: %s); set OX_FB=1 for the full list\n",
                x->n_fallback, x->fb_first);
    }
    return 0;
}
