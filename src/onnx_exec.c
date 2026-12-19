// onnx_exec.c — ONNX-subset executor on plain C buffers (T7.1/T7.3).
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

OtTensor *ox_ot_new(int dtype, int ndim, const int64_t *dims) {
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
    t->data = calloc(n ? n : 1, es);
    if (!t->data) { free(t); return NULL; }
    t->own = 1;
    t->host_ok = 1;
    return t;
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
    if (t->own) free(t->data);
    if (t->dv && --t->dv->refs == 0) {
        og_dev_free(t->dv->ptr, t->dv->bytes);
        free(t->dv);
    }
    free(t);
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
    free(o->data);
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

OnnxExec *ox_create(const OnnxModel *m, char *err, size_t errcap) {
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
        OtTensor *o = ot_from_onnx(t);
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
    const char *ge = getenv("KEPLER_ONNX_GPU");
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

static const float *fp(const OtTensor *t) { return (const float *)t->data; }
static float *fw(OtTensor *t) { return (float *)t->data; }

// Store an integer result into a tensor of any integer dtype. Elementwise
// arithmetic on shapes (Pow/Add/Sub/Mul on int64 tensors) lands here.
static void i_store(OtTensor *t, size_t i, int64_t v) {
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

// ---- parallel helpers for hot elementwise loops ---------------------------

enum { EW_ADD, EW_SUB, EW_MUL, EW_DIV, EW_WHERE, EW_EQ, EW_LESS,
       EW_GE, EW_LE, EW_GT, EW_POW };
enum { UN_SQRT, UN_RECIP, UN_SIGMOID, UN_NOT, UN_ISNAN, UN_NOT_F32,
       UN_TANH, UN_EXP, UN_NEG, UN_CEIL, UN_ERF, UN_RELU, UN_LEAKY,
       UN_SOFTPLUS };

// Flat range [lo, hi) for a worker whose share is one contiguous chunk.
static void par_span(size_t n, int nt, int id, size_t *lo, size_t *hi, size_t *chunk) {
    size_t c = (n + (size_t)nt - 1) / (size_t)nt;
    *chunk = c;
    *lo = (size_t)id * c;
    *hi = *lo + c < n ? *lo + c : n;
}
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
    for (size_t i = lo; i < hi; i++) {
        switch (j->kind) {
        case UN_SQRT: vo[i] = sqrtf(va[i]); break;
        case UN_RECIP: vo[i] = 1.0f / va[i]; break;
        case UN_SIGMOID: vo[i] = 1.0f / (1.0f + expf(-va[i])); break;
        case UN_TANH: vo[i] = tanhf(va[i]); break;
        case UN_EXP: vo[i] = expf(va[i]); break;
        case UN_NEG: vo[i] = -va[i]; break;
        case UN_CEIL: vo[i] = ceilf(va[i]); break;
        case UN_ERF: vo[i] = erff(va[i]); break;
        case UN_RELU: vo[i] = va[i] > 0 ? va[i] : 0; break;
        case UN_LEAKY: vo[i] = va[i] > 0 ? va[i] : va[i] * j->p; break;
        case UN_SOFTPLUS: vo[i] = va[i] > 20 ? va[i] : log1pf(expf(va[i])); break;
        case UN_ISNAN: ((uint8_t *)j->o)[i] = isnan(va[i]) ? 1 : 0; break;
        }
    }
}

// ---- cast / dynamic quantize / transpose workers --------------------------

typedef struct {
    const void *a;
    void *o;
    int from, to;
    size_t n;
} CastJob;

static void cast_worker(void *arg, int id) {
    const CastJob *j = arg;
    size_t lo, hi, chunk;
    par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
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
    par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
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
    par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
    for (size_t i = lo; i < hi; i++) {
        float q = nearbyintf(j->a[i] / j->scale) + j->zp;
        j->y[i] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
    }
}

typedef struct {
    const void *a;
    void *o;
    int nd;
    int64_t od[OX_MAX_DIM];
    size_t as[OX_MAX_DIM];
    int perm[OX_MAX_DIM];
    size_t es, n;
} TrJob;

static void tr_worker(void *arg, int id) {
    const TrJob *j = arg;
    size_t lo, hi, chunk;
    par_span(j->n, par_threads(), id, &lo, &hi, &chunk);
    int idx[OX_MAX_DIM] = {0};
    size_t rem = lo;
    for (int d = j->nd - 1; d >= 0; d--) {
        idx[d] = (int)(rem % (size_t)j->od[d]);
        rem /= (size_t)j->od[d];
    }
    for (size_t k = lo; k < hi; k++) {
        size_t src = 0;
        for (int i = 0; i < j->nd; i++) src += (size_t)idx[i] * j->as[j->perm[i]];
        memcpy((char *)j->o + k * j->es, (const char *)j->a + src * j->es, j->es);
        for (int d = j->nd - 1; d >= 0; d--) {
            if (++idx[d] < j->od[d]) break;
            idx[d] = 0;
        }
    }
}

// ---- elementwise ----------------------------------------------------------

static int exec_elementwise(OnnxExec *x, const OnnxNode *n, int kind,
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
                    i_store(o, k, r);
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


static int exec_unary(OnnxExec *x, const OnnxNode *n, int kind, float param,
                      char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int dt = kind == UN_NOT || kind == UN_ISNAN ? ONNX_BOOL : a->dtype;
    OtTensor *o = ox_ot_new(dt, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    if (kind != UN_NOT && a->nelem >= 65536 && par_threads() > 1) {
        int nt = par_threads();
        size_t chunk = (a->nelem + (size_t)nt - 1) / (size_t)nt;
        UnJob j = { .kind = kind, .a = a->data, .o = o->data,
                    .n = a->nelem, .chunk = chunk, .p = param };
        par_run(nt, un_worker, &j);
    } else {
        const float *va = fp(a);
        float *vo = fw(o);
        for (size_t i = 0; i < a->nelem; i++) {
            switch (kind) {
            case UN_SQRT: vo[i] = sqrtf(va[i]); break;
            case UN_RECIP: vo[i] = 1.0f / va[i]; break;
            case UN_SIGMOID: vo[i] = 1.0f / (1.0f + expf(-va[i])); break;
            case UN_TANH: vo[i] = tanhf(va[i]); break;
            case UN_EXP: vo[i] = expf(va[i]); break;
            case UN_NEG: vo[i] = -va[i]; break;
            case UN_CEIL: vo[i] = ceilf(va[i]); break;
            case UN_ERF: vo[i] = erff(va[i]); break;
            case UN_RELU: vo[i] = va[i] > 0 ? va[i] : 0; break;
            case UN_LEAKY: vo[i] = va[i] > 0 ? va[i] : va[i] * param; break;
            case UN_SOFTPLUS: vo[i] = va[i] > 20 ? va[i] : log1pf(expf(va[i])); break;
            case UN_ISNAN: ((uint8_t *)o->data)[i] = isnan(va[i]) ? 1 : 0; break;
            }
        }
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

static int exec_cast(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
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

// ---- shape-only ops -------------------------------------------------------

static int exec_shape(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int64_t start = 0, end = a->ndim;
    ox_attr_i(n, "start", &start);
    if (!onnx_attr(n, "end")) end = a->ndim;
    else ox_attr_i(n, "end", &end);
    if (start < 0) start += a->ndim;
    if (end < 0) end += a->ndim;
    if (start < 0) start = 0;
    if (end > a->ndim) end = a->ndim;
    if (end < start) end = start;
    int64_t d[1] = { end - start };
    OtTensor *o = ox_ot_new(ONNX_INT64, 1, d);
    if (!o) return ox_fail(err, cap, "out of memory");
    for (int64_t i = start; i < end; i++)
        ((int64_t *)o->data)[i - start] = a->dim[i];
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_reshape(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *s = ox_map_find(x, n->inputs[1])->t;
    int64_t allowzero64 = 0;
    ox_attr_i(n, "allowzero", &allowzero64);
    int allowzero = (int)allowzero64;
    if (s->nelem > OX_MAX_DIM) return ox_fail(err, cap, "rank too large");
    int64_t d[OX_MAX_DIM];
    size_t known = 1;
    int infer = -1;
    for (size_t i = 0; i < s->nelem; i++) {
        int64_t v = ox_i64_at(s, i);
        if (v == 0 && !allowzero) {
            size_t src = i < (size_t)a->ndim ? i : (size_t)a->ndim - 1;
            v = a->dim[src];
        }
        if (v == -1) { infer = (int)i; v = 1; }
        d[i] = v;
        known *= (size_t)v;
    }
    if (infer >= 0) {
        if (!known) return ox_fail(err, cap, "reshape: divide by zero");
        d[infer] = (int64_t)(a->nelem / known);
    }
    size_t total = 1;
    for (size_t i = 0; i < s->nelem; i++) total *= (size_t)d[i];
    if (total != a->nelem) {
        char shape[160];
        size_t o = 0;
        for (size_t i = 0; i < s->nelem && o + 24 < sizeof shape; i++)
            o += (size_t)snprintf(shape + o, sizeof shape - o, "%s%lld",
                                  i ? "," : "", (long long)d[i]);
        return ox_fail(err, cap, "reshape %zu -> %zu [%s] (input ndim %d)",
                    a->nelem, total, shape, a->ndim);
    }
    OtTensor *o = ox_ot_new(a->dtype, (int)s->nelem, d);
    if (!o) return ox_fail(err, cap, "out of memory");
    memcpy(o->data, a->data, a->nelem * ox_dtype_size(a->dtype));
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_transpose(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int nd = a->ndim;
    int perm[OX_MAX_DIM];
    const OnnxAttr *pa = onnx_attr(n, "perm");
    for (int i = 0; i < nd; i++)
        perm[i] = pa && i < (int)pa->n_ints ? (int)pa->ints[i] : nd - 1 - i;
    int64_t od[OX_MAX_DIM] = {0};
    for (int i = 0; i < nd; i++) od[i] = a->dim[perm[i]];
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t as[OX_MAX_DIM], os[OX_MAX_DIM];
    ox_strides_of(a->dim, nd, as);
    ox_strides_of(od, nd, os);
    size_t es = ox_dtype_size(a->dtype);
    if (o->nelem >= 65536 && par_threads() > 1) {
        TrJob j = { .a = a->data, .o = o->data, .nd = nd, .es = es, .n = o->nelem };
        memcpy(j.od, od, sizeof(int64_t) * (size_t)nd);
        memcpy(j.as, as, sizeof(size_t) * (size_t)nd);
        memcpy(j.perm, perm, sizeof(int) * (size_t)nd);
        par_run(par_threads(), tr_worker, &j);
    } else {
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
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_concat(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    int64_t axis = 0;
    if (!ox_attr_i(n, "axis", &axis)) return ox_fail(err, cap, "Concat without axis");
    int nd = ox_map_find(x, n->inputs[0])->t->ndim;
    if (axis < 0) axis += nd;
    int64_t od[OX_MAX_DIM];
    const OtTensor *first = ox_map_find(x, n->inputs[0])->t;
    for (int i = 0; i < nd; i++) od[i] = first->dim[i];
    od[axis] = 0;
    for (int j = 0; j < n->n_inputs; j++)
        od[axis] += ox_map_find(x, n->inputs[j])->t->dim[axis];
    OtTensor *o = ox_ot_new(first->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(first->dtype), os[OX_MAX_DIM];
    ox_strides_of(od, nd, os);
    size_t off = 0;
    size_t inner = os[axis], outer = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)od[i];
    size_t orow = (size_t)od[axis] * inner;   // one outer block of the output
    for (int j = 0; j < n->n_inputs; j++) {
        const OtTensor *t = ox_map_find(x, n->inputs[j])->t;
        size_t bs = (size_t)t->dim[axis], chunk = bs * inner;
        for (size_t r = 0; r < outer; r++)
            memcpy((char *)o->data + (r * orow + off) * es,
                   (const char *)t->data + r * chunk * es, chunk * es);
        off += chunk;
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_squeeze(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *axes = n->n_inputs > 1 && n->inputs[1][0]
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
        for (int i = 0; i < a->ndim; i++)
            if (a->dim[i] == 1) keep[i] = 0;
    }
    int64_t od[OX_MAX_DIM];
    int nd = 0;
    for (int i = 0; i < a->ndim; i++) if (keep[i]) od[nd++] = a->dim[i];
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    memcpy(o->data, a->data, a->nelem * ox_dtype_size(a->dtype));
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_unsqueeze(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *axes = ox_map_find(x, n->inputs[1])->t;
    int nd = a->ndim + (int)axes->nelem;
    if (nd > OX_MAX_DIM) return ox_fail(err, cap, "rank too large");
    int insert[OX_MAX_DIM] = {0};
    for (size_t i = 0; i < axes->nelem; i++) {
        int64_t ax = ox_i64_at(axes, i);
        if (ax < 0) ax += nd;
        if (ax < 0 || ax >= nd) return ox_fail(err, cap, "axis out of range");
        insert[ax] = 1;
    }
    int64_t od[OX_MAX_DIM];
    int j = 0;
    for (int i = 0; i < nd; i++)
        od[i] = insert[i] ? 1 : a->dim[j++];
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    memcpy(o->data, a->data, a->nelem * ox_dtype_size(a->dtype));
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- gather / slice / split ----------------------------------------------

static int exec_gather(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *idx = ox_map_find(x, n->inputs[1])->t;
    int64_t axis = 0;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    int64_t od[OX_MAX_DIM] = {0};
    int nd = 0;
    for (int i = 0; i < axis; i++) od[nd++] = a->dim[i];
    for (int i = 0; i < idx->ndim; i++) od[nd++] = idx->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) od[nd++] = a->dim[i];
    if (nd > OX_MAX_DIM) return ox_fail(err, cap, "rank too large");
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    size_t dsize = (size_t)a->dim[axis], es = ox_dtype_size(a->dtype);
    for (size_t i = 0; i < idx->nelem; i++) {
        int64_t k = ox_i64_at(idx, i);
        if (k < 0) k += (int64_t)dsize;
        if (k < 0 || k >= (int64_t)dsize) { ox_ot_release(o); return ox_fail(err, cap, "gather index out of range"); }
        for (size_t r = 0; r < outer; r++)
            memcpy((char *)o->data + (r * idx->nelem + i) * inner * es,
                   (const char *)a->data + (r * dsize + (size_t)k) * inner * es,
                   inner * es);
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// Normalize a slice index like numpy: clamp to [0, dim].
int64_t ox_slice_norm(int64_t v, int64_t dim, int64_t step) {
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
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *starts = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *ends = ox_map_find(x, n->inputs[2])->t;
    const OtTensor *axes = n->n_inputs > 3 && n->inputs[3][0]
                           ? ox_map_find(x, n->inputs[3])->t : NULL;
    const OtTensor *st = n->n_inputs > 4 && n->inputs[4][0]
                          ? ox_map_find(x, n->inputs[4])->t : NULL;
    int nd = a->ndim;
    int64_t begin[OX_MAX_DIM] = {0}, stepv[OX_MAX_DIM], count[OX_MAX_DIM];
    for (int i = 0; i < nd; i++) { stepv[i] = 1; count[i] = a->dim[i]; }
    for (size_t i = 0; i < starts->nelem; i++) {
        int64_t ax = axes ? ox_i64_at(axes, i) : (int64_t)i;
        if (ax < 0) ax += nd;
        if (ax < 0 || ax >= nd) return ox_fail(err, cap, "slice axis out of range");
        int64_t step = st ? ox_i64_at(st, i) : 1;
        if (!step) return ox_fail(err, cap, "slice step 0");
        int64_t dim = a->dim[ax];
        int64_t s = ox_slice_norm(ox_i64_at(starts, i), dim, step);
        int64_t e = ox_slice_norm(ox_i64_at(ends, i), dim, step);
        int64_t c;
        if (step > 0) c = e > s ? (e - s + step - 1) / step : 0;
        else c = s > e ? (s - e + (-step) - 1) / (-step) : 0;
        begin[ax] = s; stepv[ax] = step; count[ax] = c;
    }
    int64_t od[OX_MAX_DIM] = {0};
    for (int i = 0; i < nd; i++) od[i] = count[i];
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t as[OX_MAX_DIM], os[OX_MAX_DIM];
    ox_strides_of(a->dim, nd, as);
    ox_strides_of(od, nd, os);
    size_t es = ox_dtype_size(a->dtype);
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
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_split(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    int64_t axis = 0;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += a->ndim;
    const OtTensor *sizes = n->n_inputs > 1 && n->inputs[1][0]
                            ? ox_map_find(x, n->inputs[1])->t : NULL;
    int nout = n->n_outputs;
    int64_t base[OX_MAX_DIM];
    for (int i = 0; i < a->ndim; i++) base[i] = a->dim[i];
    size_t es = ox_dtype_size(a->dtype);
    size_t outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    int64_t off = 0;
    int64_t def = 0;
    if (!sizes) {
        int64_t nout_attr = nout;
        ox_attr_i(n, "num_outputs", &nout_attr);
        if (!(a->dim[axis] % nout_attr)) def = a->dim[axis] / nout_attr;
    }
    for (int j = 0; j < nout; j++) {
        int64_t part = sizes ? ox_i64_at(sizes, j) : def ? def
                        : (j == nout - 1 ? a->dim[axis] - off : 0);
        if (part < 0) part = a->dim[axis] - off;
        int64_t od[OX_MAX_DIM];
        for (int i = 0; i < a->ndim; i++) od[i] = base[i];
        od[axis] = part;
        OtTensor *o = ox_ot_new(a->dtype, a->ndim, od);
        if (!o) return ox_fail(err, cap, "out of memory");
        for (size_t r = 0; r < outer; r++)
            memcpy((char *)o->data + r * (size_t)part * inner * es,
                   (const char *)a->data + (r * (size_t)a->dim[axis] + (size_t)off) * inner * es,
                   (size_t)part * inner * es);
        if (ox_map_put(x, n->outputs[j], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
        off += part;
    }
    return 0;
}

// ---- pad / expand / range / clip / mod -----------------------------------

static int exec_pad(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *pads = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *val = n->n_inputs > 2 && n->inputs[2][0]
                          ? ox_map_find(x, n->inputs[2])->t : NULL;
    const OnnxAttr *mode = onnx_attr(n, "mode");
    if (mode && mode->s && strcmp(mode->s, "constant"))
        return ox_fail(err, cap, "pad mode '%s' not implemented", mode->s);
    int nd = a->ndim;
    if (pads->nelem != (size_t)(2 * nd)) return ox_fail(err, cap, "pad count mismatch");
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd; i++)
        od[i] = a->dim[i] + ox_i64_at(pads, i) + ox_i64_at(pads, nd + i);
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(a->dtype);
    double fill = 0;
    if (val && val->nelem) {
        if (val->dtype == ONNX_FLOAT) fill = fp(val)[0];
        else if (val->dtype == ONNX_INT64) fill = (double)ox_i64_at(val, 0);
        else if (val->dtype == ONNX_INT32) fill = (double)((const int32_t *)val->data)[0];
    }
    for (size_t i = 0; i < o->nelem; i++) {
        if (o->dtype == ONNX_FLOAT) fw(o)[i] = (float)fill;
        else if (o->dtype == ONNX_INT64) ((int64_t *)o->data)[i] = (int64_t)fill;
        else if (o->dtype == ONNX_INT32) ((int32_t *)o->data)[i] = (int32_t)fill;
    }
    size_t as[OX_MAX_DIM], os[OX_MAX_DIM];
    ox_strides_of(a->dim, nd, as);
    ox_strides_of(od, nd, os);
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < o->nelem; k++) {
        int inside = 1;
        size_t src = 0;
        for (int i = 0; i < nd; i++) {
            int64_t p = (int64_t)idx[i] - ox_i64_at(pads, i);
            if (p < 0 || p >= a->dim[i]) { inside = 0; break; }
            src += (size_t)p * as[i];
        }
        if (inside) memcpy((char *)o->data + k * es, (const char *)a->data + src * es, es);
        for (int i = nd - 1; i >= 0; i--) {
            if (++idx[i] < od[i]) break;
            idx[i] = 0;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_expand(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *shp = ox_map_find(x, n->inputs[1])->t;
    int nd = (int)shp->nelem;
    if (nd > OX_MAX_DIM) return ox_fail(err, cap, "rank too large");
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < nd; i++) od[i] = ox_i64_at(shp, i);
    int ra = a->ndim;
    for (int i = 0; i < nd; i++) {
        int j = ra - nd + i;
        if (j >= 0 && a->dim[j] != 1 && a->dim[j] != od[i])
            return ox_fail(err, cap, "expand shape mismatch");
    }
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t sa[OX_MAX_DIM];
    ox_bcast_strides(a, od, nd, sa);
    size_t es = ox_dtype_size(a->dtype);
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
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_range(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *s = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *l = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *d = ox_map_find(x, n->inputs[2])->t;
    // Integer ranges use exact arithmetic: a double cannot even represent
    // two adjacent int64 values above 2^53, so the old path produced an empty
    // tensor for start=2^60, limit=start+3, delta=1.
    int is_int = s->dtype != ONNX_FLOAT && s->dtype != ONNX_DOUBLE;
    if (is_int) {
        int64_t start = ox_i64_at(s, 0), limit = ox_i64_at(l, 0);
        int64_t delta = ox_i64_at(d, 0);
        if (delta == 0) return ox_fail(err, cap, "range delta 0");
        __int128 diff = (__int128)limit - (__int128)start;
        __int128 dv = delta;
        __int128 q = diff / dv, r = diff % dv;
        // ceil(diff/dv): add one when the truncated remainder has the same
        // sign as the divisor (so the exact quotient is above q).
        __int128 cnt = q + ((r != 0 && ((diff > 0) == (dv > 0))) ? 1 : 0);
        if (cnt < 0) cnt = 0;
        if (cnt > (__int128)INT64_MAX)
            return ox_fail(err, cap, "range length too large");
        int64_t count = (int64_t)cnt;
        int64_t od[1] = { count };
        OtTensor *o = ox_ot_new(s->dtype, 1, od);
        if (!o) return ox_fail(err, cap, "out of memory");
        for (int64_t i = 0; i < count; i++)
            i_store(o, (size_t)i,
                    (int64_t)((__int128)start + (__int128)i * (__int128)delta));
        if (ox_map_put(x, n->outputs[0], o)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "out of memory");
        }
        return 0;
    }
    double start = fp(s)[0], limit = fp(l)[0], delta = fp(d)[0];
    if (delta == 0) return ox_fail(err, cap, "range delta 0");
    int64_t count = (int64_t)ceil((limit - start) / delta);
    if (count < 0) count = 0;
    int64_t od[1] = { count };
    OtTensor *o = ox_ot_new(s->dtype, 1, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    for (int64_t i = 0; i < count; i++)
        fw(o)[i] = (float)(start + (double)i * delta);
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_clip(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *lo = n->n_inputs > 1 && n->inputs[1][0] ? ox_map_find(x, n->inputs[1])->t : NULL;
    const OtTensor *hi = n->n_inputs > 2 && n->inputs[2][0] ? ox_map_find(x, n->inputs[2])->t : NULL;
    OtTensor *o = ox_ot_new(a->dtype, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    if (a->dtype == ONNX_INT64) {
        const int64_t *x = a->data;
        int64_t *y = o->data;
        int64_t lov = lo ? ox_i64_at(lo, 0) : INT64_MIN;
        int64_t hiv = hi ? ox_i64_at(hi, 0) : INT64_MAX;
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
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_mod(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    int64_t fmod = 0;
    ox_attr_i(n, "fmod", &fmod);
    int nd;
    int64_t od[OX_MAX_DIM];
    if (ox_bcast_dims(a, b, od, &nd)) return ox_fail(err, cap, "shape mismatch");
    size_t sa[OX_MAX_DIM], sb[OX_MAX_DIM];
    ox_bcast_strides(a, od, nd, sa);
    ox_bcast_strides(b, od, nd, sb);
    size_t n_out = 1;
    for (int i = 0; i < nd; i++) n_out *= (size_t)od[i];
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t ia = 0, ib = 0;
    int is_int = a->dtype != ONNX_FLOAT && a->dtype != ONNX_DOUBLE;
    int idx[OX_MAX_DIM] = {0};
    for (size_t k = 0; k < n_out; k++) {
        if (is_int) {
            int64_t x = ox_i64_at(a, ia), y = ox_i64_at(b, ib);
            int64_t r = 0;
            if (y != 0) {
                r = x % y;
                if (!fmod && r != 0 && ((r < 0) != (y < 0))) r += y;
            }
            i_store(o, k, r);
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
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

// ---- reductions -----------------------------------------------------------

enum { RD_MEAN, RD_SUM, RD_MIN, RD_MAX, RD_L2 };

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

static int exec_reduce(OnnxExec *x, const OnnxNode *n, int kind,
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

enum { SM_SOFTMAX, SM_LOGSOFTMAX };

static int exec_softmax(OnnxExec *x, const OnnxNode *n, int kind,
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

static int exec_matmul(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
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

    int abd = A->ndim - 2, bbd = B->ndim - 2;
    int bd = abd > bbd ? abd : bbd;
    int64_t od[OX_MAX_DIM];
    int nd = 0;
    for (int i = 0; i < bd; i++) {
        int ia = abd - bd + i, ib = bbd - bd + i;
        int64_t da = ia >= 0 ? A->dim[ia] : 1;
        int64_t db = ib >= 0 ? B->dim[ib] : 1;
        if (da != db && da != 1 && db != 1)
            return ox_fail(err, cap, "matmul batch mismatch");
        od[nd++] = da > db ? da : db;
    }
    if (nd > OX_MAX_DIM) return ox_fail(err, cap, "rank too large");
    if (!a1) od[nd++] = M;
    if (!b1) od[nd++] = N;
    OtTensor *o = ox_ot_new(a->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");

    size_t batches = 1;
    for (int i = 0; i < bd; i++) batches *= (size_t)od[i];

    for (size_t bt = 0; bt < batches; bt++) {
        // Decompose bt into batch multi-index to map A/B operands.
        size_t ai = 0, bi = 0;
        if (bd) {
            int idx[OX_MAX_DIM] = {0};
            size_t rem = bt;
            for (int i = bd - 1; i >= 0; i--) { idx[i] = (int)(rem % (size_t)od[i]); rem /= (size_t)od[i]; }
            // Map output batch index onto A batch index (broadcast = 0).
            size_t astep = 1, bstep = 1;
            for (int i = abd - 1; i >= 0; i--) {
                int oi = bd - abd + i;
                if (A->dim[i] != 1) ai += (size_t)idx[oi] * astep;
                astep *= (size_t)A->dim[i];
            }
            for (int i = bbd - 1; i >= 0; i--) {
                int oi = bd - bbd + i;
                if (B->dim[i] != 1) bi += (size_t)idx[oi] * bstep;
                bstep *= (size_t)B->dim[i];
            }
        }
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

// Row/column blocking for MatMulInteger; see the comment in exec_matmulinteger.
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

static int exec_matmulinteger(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *b = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *azp = n->n_inputs > 2 && n->inputs[2][0] ? ox_map_find(x, n->inputs[2])->t : NULL;
    const OtTensor *bzp = n->n_inputs > 3 && n->inputs[3][0] ? ox_map_find(x, n->inputs[3])->t : NULL;
    if (a->ndim < 2 || b->ndim < 2) return ox_fail(err, cap, "MatMulInteger rank < 2");
    int64_t M = a->dim[a->ndim - 2], K = a->dim[a->ndim - 1];
    int64_t K2 = b->dim[b->ndim - 2], N = b->dim[b->ndim - 1];
    if (K != K2) return ox_fail(err, cap, "MatMulInteger K mismatch");
    int abd = a->ndim - 2, bbd = b->ndim - 2;
    int bd = abd > bbd ? abd : bbd;
    if (bd > 4) return ox_fail(err, cap, "MatMulInteger rank too large");
    int64_t od[OX_MAX_DIM];
    for (int i = 0; i < bd; i++) {
        int ia = abd - bd + i, ib = bbd - bd + i;
        int64_t da = ia >= 0 ? a->dim[ia] : 1;
        int64_t db = ib >= 0 ? b->dim[ib] : 1;
        if (da != db && da != 1 && db != 1)
            return ox_fail(err, cap, "MatMulInteger batch mismatch");
        od[i] = da > db ? da : db;
    }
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
    enum { MI_IB = 6, MI_JB = 384 };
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
        aoff[bt] = ai;
        boff[bt] = bi;
    }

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

static int exec_dynquant(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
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

// ---- conv -----------------------------------------------------------------

static int exec_conv(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *w = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *bias = n->n_inputs > 2 && n->inputs[2][0]
                           ? ox_map_find(x, n->inputs[2])->t : NULL;
    if (a->ndim != 3) return ox_fail(err, cap, "conv: only Conv1d (rank 3) is implemented");
    int64_t N = a->dim[0], C = a->dim[1], L = a->dim[2];
    int64_t M = w->dim[0], Cg = w->dim[1], K = w->dim[2];
    int64_t group = 1, stride = 1, dil = 1, p0 = 0, p1 = 0;
    ox_attr_i(n, "group", &group);
    const OnnxAttr *st = onnx_attr(n, "strides");
    if (st && st->n_ints) stride = st->ints[0];
    const OnnxAttr *dl = onnx_attr(n, "dilations");
    if (dl && dl->n_ints) dil = dl->ints[0];
    const OnnxAttr *pd = onnx_attr(n, "pads");
    if (pd && pd->n_ints) {
        p0 = pd->ints[0];
        p1 = pd->n_ints > 1 ? pd->ints[1] : p0;
    }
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


// ---- tensor-producing shape ops ------------------------------------------

static int exec_constant(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OnnxAttr *v = onnx_attr(n, "value");
    OtTensor *o = NULL;
    if (v && v->t) {
        o = ot_from_onnx(v->t);
    } else {
        // Scalar forms used by converters for shape arithmetic.
        int64_t id[1] = {1};
        const OnnxAttr *vi = onnx_attr(n, "value_int");
        const OnnxAttr *vf = onnx_attr(n, "value_float");
        const OnnxAttr *vfl = onnx_attr(n, "value_floats");
        const OnnxAttr *vin = onnx_attr(n, "value_ints");
        if (vi) {
            o = ox_ot_new(ONNX_INT64, 0, id);
            if (o) ((int64_t *)o->data)[0] = vi->i;
        } else if (vf) {
            o = ox_ot_new(ONNX_FLOAT, 0, id);
            if (o) fw(o)[0] = (float)vf->f;
        } else if (vfl && vfl->n_floats) {
            id[0] = (int64_t)vfl->n_floats;
            o = ox_ot_new(ONNX_FLOAT, 1, id);
            if (o) for (size_t i = 0; i < vfl->n_floats; i++) fw(o)[i] = (float)vfl->floats[i];
        } else if (vin && vin->n_ints) {
            id[0] = (int64_t)vin->n_ints;
            o = ox_ot_new(ONNX_INT64, 1, id);
            if (o) for (size_t i = 0; i < vin->n_ints; i++) ((int64_t *)o->data)[i] = vin->ints[i];
        }
    }
    if (!o) return ox_fail(err, cap, "Constant without a usable value");
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_constant_of_shape(OnnxExec *x, const OnnxNode *n,
                                  char *err, size_t cap) {
    const OtTensor *sh = ox_map_find(x, n->inputs[0])->t;
    if (sh->dtype != ONNX_INT64)
        return ox_fail(err, cap, "ConstantOfShape: shape must be int64");
    if (sh->nelem > OX_MAX_DIM) return ox_fail(err, cap, "ConstantOfShape: rank too high");
    int64_t dims[OX_MAX_DIM];
    for (size_t i = 0; i < sh->nelem; i++) dims[i] = ox_i64_at(sh, i);

    const OnnxAttr *v = onnx_attr(n, "value");
    const OnnxTensor *vt = v ? v->t : NULL;
    int dt = vt ? vt->dtype : ONNX_FLOAT;
    double fill = 0;
    if (vt) {
        if (vt->dtype == ONNX_FLOAT) {
            if (vt->raw && vt->raw_bytes >= 4) { float f; memcpy(&f, vt->raw, 4); fill = f; }
            else if (vt->f32 && vt->n_f32) fill = vt->f32[0];
        } else if (vt->dtype == ONNX_INT64) {
            if (vt->raw && vt->raw_bytes >= 8) { int64_t v; memcpy(&v, vt->raw, 8); fill = (double)v; }
            else if (vt->i64 && vt->n_i64) fill = (double)vt->i64[0];
        } else if (vt->dtype == ONNX_INT32) {
            if (vt->raw && vt->raw_bytes >= 4) { int32_t v; memcpy(&v, vt->raw, 4); fill = v; }
            else if (vt->i32 && vt->n_i32) fill = vt->i32[0];
        } else if (vt->raw && vt->raw_bytes >= 1) {
            fill = vt->raw[0];
        }
    }
    OtTensor *o = ox_ot_new(dt, (int)sh->nelem, dims);
    if (!o) return ox_fail(err, cap, "ConstantOfShape: out of memory");
    for (size_t i = 0; i < o->nelem; i++) {
        switch (dt) {
        case ONNX_FLOAT: fw(o)[i] = (float)fill; break;
        case ONNX_INT64: ((int64_t *)o->data)[i] = (int64_t)fill; break;
        case ONNX_INT32: ((int32_t *)o->data)[i] = (int32_t)fill; break;
        case ONNX_UINT8: ((uint8_t *)o->data)[i] = (uint8_t)fill; break;
        case ONNX_INT8: ((int8_t *)o->data)[i] = (int8_t)fill; break;
        default: break;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_layer_norm(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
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

// Apply one updates slice to the destination slice. With no reduction the
// update overwrites; add/mul/min/max combine elementwise. Updates are applied
// in order, so duplicate indices accumulate as the operator requires.
static int scatter_apply(void *dst, const void *upd, int dtype, int rkind,
                         size_t n) {
    if (dtype == ONNX_FLOAT) {
        float *d = dst; const float *u = upd;
        for (size_t i = 0; i < n; i++) {
            if (rkind == 1) d[i] += u[i];
            else if (rkind == 2) d[i] *= u[i];
            else if (rkind == 3) { if (u[i] < d[i]) d[i] = u[i]; }
            else if (rkind == 4) { if (u[i] > d[i]) d[i] = u[i]; }
        }
        return 0;
    }
    if (dtype == ONNX_INT32) {
        int32_t *d = dst; const int32_t *u = upd;
        for (size_t i = 0; i < n; i++) {
            if (rkind == 1) d[i] += u[i];
            else if (rkind == 2) d[i] *= u[i];
            else if (rkind == 3) { if (u[i] < d[i]) d[i] = u[i]; }
            else if (rkind == 4) { if (u[i] > d[i]) d[i] = u[i]; }
        }
        return 0;
    }
    if (dtype == ONNX_INT64) {
        int64_t *d = dst; const int64_t *u = upd;
        for (size_t i = 0; i < n; i++) {
            if (rkind == 1) d[i] += u[i];
            else if (rkind == 2) d[i] *= u[i];
            else if (rkind == 3) { if (u[i] < d[i]) d[i] = u[i]; }
            else if (rkind == 4) { if (u[i] > d[i]) d[i] = u[i]; }
        }
        return 0;
    }
    return -1;
}

static int exec_scatter_nd(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *data = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *idx = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *upd = ox_map_find(x, n->inputs[2])->t;
    if (idx->ndim < 1) return ox_fail(err, cap, "ScatterND: empty indices");
    int k = (int)idx->dim[idx->ndim - 1];
    if (k > data->ndim) return ox_fail(err, cap, "ScatterND: index depth too large");
    size_t rows = 1;
    for (int i = 0; i < idx->ndim - 1; i++) rows *= (size_t)idx->dim[i];
    size_t tail = 1;
    for (int i = k; i < data->ndim; i++) tail *= (size_t)data->dim[i];
    if (upd->nelem != rows * tail)
        return ox_fail(err, cap, "ScatterND: updates shape mismatch (idx nd=%d k=%d rows=%zu, data nd=%d tail=%zu, upd nelem=%zu)",
                    idx->ndim, k, rows, data->ndim, tail, upd->nelem);
    int rkind = 0;
    const OnnxAttr *ra = onnx_attr(n, "reduction");
    if (ra && ra->s && ra->s[0]) {
        if (!strcmp(ra->s, "none")) rkind = 0;
        else if (!strcmp(ra->s, "add")) rkind = 1;
        else if (!strcmp(ra->s, "mul")) rkind = 2;
        else if (!strcmp(ra->s, "min")) rkind = 3;
        else if (!strcmp(ra->s, "max")) rkind = 4;
        else return ox_fail(err, cap, "ScatterND: unsupported reduction '%s'", ra->s);
    }
    OtTensor *o = ox_ot_new(data->dtype, data->ndim, data->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(data->dtype);
    memcpy(o->data, data->data, data->nelem * es);
    size_t strides[OX_MAX_DIM];
    ox_strides_of(data->dim, data->ndim, strides);
    for (size_t r = 0; r < rows; r++) {
        size_t off = 0;
        for (int i = 0; i < k; i++) {
            int64_t v = ox_i64_at(idx, r * (size_t)k + (size_t)i);
            if (v < 0) v += data->dim[i];
            if (v < 0 || v >= data->dim[i])
                return ox_fail(err, cap, "ScatterND: index %lld out of range",
                            (long long)v);
            off += (size_t)v * strides[i];
        }
        if (rkind == 0) {
            memcpy((char *)o->data + off * es,
                   (const char *)upd->data + r * tail * es, tail * es);
        } else if (scatter_apply((char *)o->data + off * es,
                                 (const char *)upd->data + r * tail * es,
                                 data->dtype, rkind, tail)) {
            ox_ot_release(o);
            return ox_fail(err, cap, "ScatterND: reduction not supported for this dtype");
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_gather_nd(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *data = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *idx = ox_map_find(x, n->inputs[1])->t;
    int64_t batch = 0;
    ox_attr_i(n, "batch_dims", &batch);
    if (batch != 0) return ox_fail(err, cap, "GatherND: batch_dims != 0 unsupported");
    if (idx->ndim < 1) return ox_fail(err, cap, "GatherND: empty indices");
    int k = (int)idx->dim[idx->ndim - 1];
    if (k > data->ndim) return ox_fail(err, cap, "GatherND: index depth too large");
    size_t rows = 1;
    int64_t od[OX_MAX_DIM];
    int nd = 0;
    for (int i = 0; i < idx->ndim - 1; i++) {
        rows *= (size_t)idx->dim[i];
        od[nd++] = idx->dim[i];
    }
    for (int i = k; i < data->ndim; i++) od[nd++] = data->dim[i];
    size_t tail = 1;
    for (int i = k; i < data->ndim; i++) tail *= (size_t)data->dim[i];
    OtTensor *o = ox_ot_new(data->dtype, nd, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(data->dtype);
    size_t strides[OX_MAX_DIM];
    ox_strides_of(data->dim, data->ndim, strides);
    for (size_t r = 0; r < rows; r++) {
        size_t off = 0;
        for (int i = 0; i < k; i++) {
            int64_t v = ox_i64_at(idx, r * (size_t)k + (size_t)i);
            if (v < 0) v += data->dim[i];
            if (v < 0 || v >= data->dim[i])
                return ox_fail(err, cap, "GatherND: index out of range");
            off += (size_t)v * strides[i];
        }
        memcpy((char *)o->data + r * tail * es,
               (const char *)data->data + off * es, tail * es);
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_gather_elements(OnnxExec *x, const OnnxNode *n,
                                char *err, size_t cap) {
    const OtTensor *data = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *idx = ox_map_find(x, n->inputs[1])->t;
    if (data->ndim != idx->ndim) return ox_fail(err, cap, "GatherElements: rank mismatch");
    int64_t axis = 0;
    ox_attr_i(n, "axis", &axis);
    if (axis < 0) axis += data->ndim;
    if (axis < 0 || axis >= data->ndim) return ox_fail(err, cap, "GatherElements: bad axis");
    OtTensor *o = ox_ot_new(data->dtype, idx->ndim, idx->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t es = ox_dtype_size(data->dtype);
    size_t ds[OX_MAX_DIM];
    ox_strides_of(data->dim, data->ndim, ds);
    int idxc[OX_MAX_DIM] = {0};
    for (size_t i = 0; i < idx->nelem; i++) {
        size_t off = 0;
        for (int d = 0; d < data->ndim; d++)
            off += (size_t)idxc[d] * ds[d];
        int64_t v = ox_i64_at(idx, i);
        if (v < 0) v += data->dim[axis];
        if (v < 0 || v >= data->dim[axis])
            return ox_fail(err, cap, "GatherElements: index out of range");
        off += (size_t)(v - idxc[axis]) * ds[axis];
        memcpy((char *)o->data + i * es, (const char *)data->data + off * es, es);
        for (int d = data->ndim - 1; d >= 0; d--) {
            if (++idxc[d] < (int)idx->dim[d]) break;
            idxc[d] = 0;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_cumsum(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *ax = ox_map_find(x, n->inputs[1])->t;
    int64_t axis = ox_i64_at(ax, 0);
    if (axis < 0) axis += a->ndim;
    if (axis < 0 || axis >= a->ndim) return ox_fail(err, cap, "CumSum: bad axis");
    int64_t ex = 0, rev = 0;
    ox_attr_i(n, "exclusive", &ex);
    ox_attr_i(n, "reverse", &rev);
    OtTensor *o = ox_ot_new(a->dtype, a->ndim, a->dim);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t outer = 1, D = (size_t)a->dim[axis], inner = 1;
    for (int i = 0; i < (int)axis; i++) outer *= (size_t)a->dim[i];
    for (int i = (int)axis + 1; i < a->ndim; i++) inner *= (size_t)a->dim[i];
    for (size_t ou = 0; ou < outer; ou++)
        for (size_t inn = 0; inn < inner; inn++) {
            size_t base = ou * D * inner + inn;
            if (a->dtype == ONNX_INT64 || a->dtype == ONNX_INT32) {
                int64_t acc = 0;
                for (size_t q = 0; q < D; q++) {
                    size_t p = rev ? D - 1 - q : q;
                    size_t at = base + p * inner;
                    int64_t v = ox_i64_at(a, at);
                    int64_t r = ex ? acc : acc + v;
                    if (a->dtype == ONNX_INT64) ((int64_t *)o->data)[at] = r;
                    else ((int32_t *)o->data)[at] = (int32_t)r;
                    acc += v;
                }
            } else {
                double acc = 0;
                for (size_t q = 0; q < D; q++) {
                    size_t p = rev ? D - 1 - q : q;
                    size_t at = base + p * inner;
                    double v = fp(a)[at];
                    fw(o)[at] = (float)(ex ? acc : acc + v);
                    acc += v;
                }
            }
        }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_nonzero(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    size_t count = 0;
    for (size_t i = 0; i < a->nelem; i++) {
        int nz;
        switch (a->dtype) {
        case ONNX_FLOAT: nz = fp(a)[i] != 0; break;
        case ONNX_INT64: nz = ((const int64_t *)a->data)[i] != 0; break;
        case ONNX_INT32: nz = ((const int32_t *)a->data)[i] != 0; break;
        case ONNX_UINT8: nz = ((const uint8_t *)a->data)[i] != 0; break;
        case ONNX_INT8: nz = ((const int8_t *)a->data)[i] != 0; break;
        case ONNX_BOOL: nz = ((const uint8_t *)a->data)[i] != 0; break;
        default: return ox_fail(err, cap, "NonZero: dtype %d", a->dtype);
        }
        count += nz ? 1 : 0;
    }
    int64_t od[2] = { a->ndim, (int64_t)count };
    OtTensor *o = ox_ot_new(ONNX_INT64, 2, od);
    if (!o) return ox_fail(err, cap, "out of memory");
    size_t pos = 0;
    int idx[OX_MAX_DIM] = {0};
    for (size_t i = 0; i < a->nelem; i++) {
        int nz = a->dtype == ONNX_FLOAT ? fp(a)[i] != 0
               : a->dtype == ONNX_INT64 ? ((const int64_t *)a->data)[i] != 0
               : a->dtype == ONNX_INT32 ? ((const int32_t *)a->data)[i] != 0
               : ((const uint8_t *)a->data)[i] != 0;
        if (nz) {
            for (int d = 0; d < a->ndim; d++)
                ((int64_t *)o->data)[(size_t)d * count + pos] = idx[d];
            pos++;
        }
        for (int d = a->ndim - 1; d >= 0; d--) {
            if (++idx[d] < (int)a->dim[d]) break;
            idx[d] = 0;
        }
    }
    if (ox_map_put(x, n->outputs[0], o)) { ox_ot_release(o); return ox_fail(err, cap, "out of memory"); }
    return 0;
}

static int exec_convt(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const OtTensor *a = ox_map_find(x, n->inputs[0])->t;
    const OtTensor *w = ox_map_find(x, n->inputs[1])->t;
    const OtTensor *bias = n->n_inputs > 2 && n->inputs[2][0]
                           ? ox_map_find(x, n->inputs[2])->t : NULL;
    if (a->ndim != 3 || w->ndim != 3)
        return ox_fail(err, cap, "ConvTranspose: only ConvTranspose1d is implemented");
    int64_t N = a->dim[0], Cin = a->dim[1], L = a->dim[2];
    int64_t Cg = w->dim[0], mg = w->dim[1], K = w->dim[2];
    int64_t group = 1, stride = 1, dil = 1, p0 = 0, p1 = 0, opad = 0;
    ox_attr_i(n, "group", &group);
    const OnnxAttr *st = onnx_attr(n, "strides");
    if (st && st->n_ints) stride = st->ints[0];
    const OnnxAttr *dl = onnx_attr(n, "dilations");
    if (dl && dl->n_ints) dil = dl->ints[0];
    const OnnxAttr *pd = onnx_attr(n, "pads");
    if (pd && pd->n_ints) {
        p0 = pd->ints[0];
        p1 = pd->n_ints > 1 ? pd->ints[1] : p0;
    }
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

// VITS-style sampling. The graph has no seed attribute, so use a fixed local
// stream: the same text produces the same waveform, which is what a dictation
// voice should do anyway. Box-Muller over a xorshift stream.
static int exec_random_normal_like(OnnxExec *x, const OnnxNode *n,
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

static int exec_logical(OnnxExec *x, const OnnxNode *n, int is_and,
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
    { "Ceil", UN_CEIL }, { "Erf", UN_ERF }, { "Relu", UN_RELU },
    { "LeakyRelu", UN_LEAKY }, { "Softplus", UN_SOFTPLUS },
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
static const OxSimpleOp cpu_simple_ops[] = {
    { "Cast", exec_cast }, { "Shape", exec_shape },
    { "Reshape", exec_reshape }, { "Transpose", exec_transpose },
    { "Concat", exec_concat }, { "Squeeze", exec_squeeze },
    { "Unsqueeze", exec_unsqueeze }, { "Gather", exec_gather },
    { "Slice", exec_slice }, { "Split", exec_split },
    { "Pad", exec_pad }, { "Expand", exec_expand },
    { "Range", exec_range }, { "Clip", exec_clip }, { "Mod", exec_mod },
    { "MatMul", exec_matmul }, { "MatMulInteger", exec_matmulinteger },
    { "DynamicQuantizeLinear", exec_dynquant },
    { "Conv", exec_conv }, { "ConvTranspose", exec_convt },
    { "Constant", exec_constant },
    { "ConstantOfShape", exec_constant_of_shape },
    { "LayerNormalization", exec_layer_norm },
    { "ScatterND", exec_scatter_nd }, { "GatherND", exec_gather_nd },
    { "GatherElements", exec_gather_elements },
    { "CumSum", exec_cumsum }, { "NonZero", exec_nonzero },
    { "RandomNormalLike", exec_random_normal_like },
};

static int run_node_cpu(OnnxExec *x, const OnnxNode *n, char *err, size_t cap) {
    const char *op = n->op_type ? n->op_type : "";
    const OxSimpleOp *s = simple_find(cpu_simple_ops, OX_N(cpu_simple_ops), op);
    if (s) return s->fn(x, n, err, cap);
    const OxKindOp *k;
    if ((k = kind_find(cpu_ew_ops, OX_N(cpu_ew_ops), op)))
        return exec_elementwise(x, n, k->kind, err, cap);
    if ((k = kind_find(cpu_un_ops, OX_N(cpu_un_ops), op))) {
        float param = k->kind == UN_LEAKY ? 0.01f : 0;
        const OnnxAttr *al = onnx_attr(n, "alpha");
        if (al) param = (float)al->f;
        return exec_unary(x, n, k->kind, param, err, cap);
    }
    if ((k = kind_find(cpu_reduce_ops, OX_N(cpu_reduce_ops), op)))
        return exec_reduce(x, n, k->kind, err, cap);
    if ((k = kind_find(cpu_softmax_ops, OX_N(cpu_softmax_ops), op)))
        return exec_softmax(x, n, k->kind, err, cap);
    if ((k = kind_find(cpu_logical_ops, OX_N(cpu_logical_ops), op)))
        return exec_logical(x, n, k->kind, err, cap);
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
            if (getenv("OX_TRACE"))
                fprintf(stderr, "[ox_trace] %4d %-18s %-36s %8.3f ms up %zu dn %zu\n", i, op,
                        n->name ? n->name : "?", dt * 1e3, og_up_bytes() - up0,
                        og_dn_bytes() - dn0);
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
