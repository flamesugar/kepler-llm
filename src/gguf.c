// gguf.c — minimal GGUF v3 reader.
#include "gguf.h"
#include "qfmt.h"
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

// Everything below reads from an mmap'ed file that may be truncated or
// malicious. `fsz` is the hard end; a single out-of-range read poisons the
// parse (`dbad`) so the rest of gguf_open bails out instead of following a
// wild pointer.
static uint8_t *fb; static size_t fp, fsz;
static void *last_map; static size_t last_map_len;
static int dbad;

static int rd(void *p, size_t n) {
    if (dbad || n > fsz - fp) { dbad = 1; return -1; }
    memcpy(p, fb + fp, n); fp += n;
    return 0;
}
static uint32_t rdu32(void) { uint32_t v = 0; rd(&v, 4); return v; }
static uint64_t rdu64(void) { uint64_t v = 0; rd(&v, 8); return v; }

static char *rdstr(void) {
    uint64_t n = rdu64();
    if (dbad || n > (uint64_t)(fsz - fp)) { dbad = 1; return NULL; }
    char *s = malloc((size_t)n + 1);
    if (!s) { dbad = 1; return NULL; }
    rd(s, (size_t)n); s[n] = 0;
    return s;
}

static void set_err(GgufFile *g, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g->err, sizeof g->err, fmt, ap);
    va_end(ap);
}

static size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static int arr_sane(uint64_t n, size_t elem) {
    if (n > (1u << 24)) return 0;
    if (elem && n > SIZE_MAX / elem) return 0;
    return 1;
}

// Exact byte span of a tensor from its GGML type and shape. Returns -1 for a
// type qfmt does not know (the loader rejects it before reading), or when the
// product overflows. The block table lives in qfmt so the parser and the
// loader cannot drift apart.
static int tensor_bytes(const GgufTensor *t, uint64_t *out) {
    size_t bv = qf_ggml_block_vals((int)t->type);
    size_t bb = qf_ggml_block_bytes((int)t->type);
    if (!bv || !bb) return -1;
    uint64_t elems = 1;
    for (uint32_t d = 0; d < t->nd; d++) {
        if (elems > UINT64_MAX / t->dims[d]) return -1;
        elems *= t->dims[d];
    }
    if (elems % bv) return -1;
    uint64_t blocks = elems / bv;
    if (blocks > UINT64_MAX / bb) return -1;
    *out = blocks * bb;
    return 0;
}

int gguf_open(GgufFile *g, const char *path) {
    memset(g, 0, sizeof *g);
    // Map the file read-only instead of copying it: a 2.2 GB f32 model would
    // otherwise sit in RAM twice (mapped weights + repacked tensors) and the
    // kernel can drop clean pages under pressure. Fall back to read() if mmap
    // is unavailable for this path.
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
            void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p != MAP_FAILED) {
                g->data = p; g->size = (size_t)st.st_size; g->mmapped = 1;
                // Opt-in: the weights are read in long sequential passes, so
                // 2 MB pages could cut TLB misses. Measured neutral on the
                // i3-3217U (0.8B and 4B, decode and prefill unchanged), so
                // this stays off unless KLLM_THP=1 asks for it.
                const char *thp = getenv("KLLM_THP");
                if (thp && (*thp == '1' || *thp == 'y' || *thp == 'Y'))
                    madvise(p, (size_t)st.st_size, MADV_HUGEPAGE);
                qf_mapped_note(p, (size_t)st.st_size);
                last_map = p; last_map_len = (size_t)st.st_size;
            }
        }
        close(fd);
    }
    if (!g->data) {
        FILE *f = fopen(path, "rb");
        if (!f) {
            int e = errno;
            perror(path);
            set_err(g, "cannot open file (%s)", strerror(e));
            return -1;
        }
        fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
        if (sz <= 0) { fclose(f); set_err(g, "file is empty"); return -1; }
        g->size = (size_t)sz;
        g->data = malloc(g->size);
        if (!g->data || fread(g->data, 1, g->size, f) != g->size) {
            fclose(f); set_err(g, "cannot read %ld bytes into memory", sz); return -1;
        }
        fclose(f);
    }
    fb = g->data; fp = 0; fsz = g->size; dbad = 0;
    char magic[4]; rd(magic, 4);
    if (dbad || memcmp(magic, "GGUF", 4)) {
        set_err(g, "not a GGUF file (magic is not \"GGUF\")"); goto fail;
    }
    uint32_t ver = rdu32();
    if (dbad || ver < 2 || ver > 3) {
        set_err(g, "unsupported GGUF version %u (this reader needs v2 or v3)", ver);
        goto fail;
    }
    uint64_t nt = rdu64(), nk = rdu64();
    if (dbad) { set_err(g, "file ends inside the GGUF header"); goto fail; }
    if (nk > (1u << 20) || nt > (1u << 20) || nk > fsz / 8) {
        set_err(g, "implausible header: %llu metadata items, %llu tensors, %zu-byte file",
                (unsigned long long)nk, (unsigned long long)nt, fsz);
        goto fail;
    }
    g->kv = calloc(nk ? (size_t)nk : 1, sizeof(GgufKV));
    if (!g->kv) { set_err(g, "out of memory for %llu metadata items", (unsigned long long)nk); goto fail; }
    g->n_kv = (int)nk;
    g->align = 32;

    for (uint64_t i = 0; i < nk; i++) {
        GgufKV *e = &g->kv[i];
        char *k = rdstr();
        if (!k) { set_err(g, "file ends inside metadata item %llu key", (unsigned long long)i); goto fail; }
        snprintf(e->key, sizeof e->key, "%s", k);
        free(k);
        e->type = rdu32();
        if (dbad) goto fail;
        if (e->type == 8) {
            e->v.s = rdstr();
            if (!e->v.s) goto fail;
        } else if (e->type == 9) {
            e->arr_type = rdu32();
            e->arr_n = rdu64();
            if (dbad) goto fail;
            if (e->arr_type == 8) {
                if (!arr_sane(e->arr_n, sizeof(char *))) goto fail;
                e->arr_str = calloc(e->arr_n ? (size_t)e->arr_n : 1, sizeof(char *));
                if (!e->arr_str) goto fail;
                for (uint64_t j = 0; j < e->arr_n; j++) {
                    e->arr_str[j] = rdstr();
                    if (!e->arr_str[j]) goto fail;
                }
            } else {
                size_t ss = scalar_size(e->arr_type);
                if (!ss || !arr_sane(e->arr_n, ss)) {
                    set_err(g, "metadata '%s': bad array element type %u or count %llu",
                            e->key, e->arr_type, (unsigned long long)e->arr_n);
                    goto fail;
                }
                size_t bytes = ss * (size_t)e->arr_n;
                if (bytes > fsz - fp) {
                    set_err(g, "metadata '%s': array of %zu bytes runs past EOF", e->key, bytes);
                    goto fail;
                }
                uint8_t *raw = fb + fp; fp += bytes;
                if (e->arr_type == 4 || e->arr_type == 5 || e->arr_type == 0 || e->arr_type == 7) {
                    e->arr_u32 = malloc((e->arr_n ? (size_t)e->arr_n : 1) * 4);
                    if (!e->arr_u32) goto fail;
                    for (uint64_t j = 0; j < e->arr_n; j++) {
                        if (e->arr_type == 4) { uint32_t v; memcpy(&v, raw + j*4, 4); e->arr_u32[j] = v; }
                        else if (e->arr_type == 5) { int32_t v; memcpy(&v, raw + j*4, 4); e->arr_u32[j] = (uint32_t)v; }
                        else e->arr_u32[j] = raw[j];
                    }
                } else if (e->arr_type == 6) {
                    e->arr_f32 = malloc((e->arr_n ? (size_t)e->arr_n : 1) * 4);
                    if (!e->arr_f32) goto fail;
                    memcpy(e->arr_f32, raw, bytes);
                }
            }
        } else {
            size_t ss = scalar_size(e->type);
            if (!ss || ss > fsz - fp) {
                set_err(g, "metadata '%s': bad type %u or truncated value", e->key, e->type);
                goto fail;
            }
            uint8_t *raw = fb + fp; fp += ss;
            switch (e->type) {
                case 0: case 7: e->v.u = raw[0]; break;
                case 1: e->v.i = (int8_t)raw[0]; break;
                case 2: e->v.u = *(uint16_t*)raw; break;
                case 3: e->v.i = *(int16_t*)raw; break;
                case 4: e->v.u = *(uint32_t*)raw; break;
                case 5: e->v.i = *(int32_t*)raw; break;
                case 6: { float fv; memcpy(&fv, raw, 4); e->v.f = fv; break; }
                case 10: e->v.u = *(uint64_t*)raw; break;
                case 11: e->v.i = *(int64_t*)raw; break;
                case 12: { double dv; memcpy(&dv, raw, 8); e->v.f = dv; break; }
            }
        }
    }
    if (!strcmp(g->kv[0].key, "") ) { /* noop */ }

    g->n_tensors = (int)nt;
    g->tensors = calloc(nt ? (size_t)nt : 1, sizeof(GgufTensor));
    if (!g->tensors) { set_err(g, "out of memory for %llu tensors", (unsigned long long)nt); goto fail; }
    for (uint64_t i = 0; i < nt; i++) {
        GgufTensor *t = &g->tensors[i];
        char *n = rdstr();
        if (!n) { set_err(g, "file ends inside tensor %llu name", (unsigned long long)i); goto fail; }
        snprintf(t->name, sizeof t->name, "%s", n);
        free(n);
        t->nd = rdu32();
        if (dbad || t->nd > 4) {
            set_err(g, "tensor '%s': bad rank %u", t->name, t->nd); goto fail;
        }
        for (uint32_t d = 0; d < t->nd; d++) {
            t->dims[d] = rdu64();
            if (t->dims[d] == 0 || t->dims[d] > INT_MAX) {
                set_err(g, "tensor '%s': bad dimension %u = %llu", t->name, d,
                        (unsigned long long)t->dims[d]);
                goto fail;
            }
        }
        t->type = rdu32();
        t->off = rdu64();
        if (dbad) { set_err(g, "file ends inside tensor '%s' header", t->name); goto fail; }
    }

    // general.alignment may override the default; it must be a sane power of
    // two, otherwise the round-up below can divide by zero or wrap.
    for (int i = 0; i < g->n_kv; i++) {
        if (!strcmp(g->kv[i].key, "general.alignment") && g->kv[i].type == 4)
            g->align = g->kv[i].v.u;
    }
    if (g->align == 0 || g->align > (1u << 24) || (g->align & (g->align - 1))) {
        set_err(g, "general.alignment %llu is not a small power of two",
                (unsigned long long)g->align);
        goto fail;
    }
    size_t pad = (g->align - fp % g->align) % g->align;
    if (pad > fsz - fp) { set_err(g, "tensor data alignment padding runs past EOF"); goto fail; }
    g->data_start = fp + pad;

    // Every tensor must fit inside the mapped data section. For a known type
    // check the whole span (offset + blocks * block_bytes), not just the
    // start; an unknown type is left to the loader, which rejects it before
    // reading a single byte.
    uint64_t data_size = fsz - g->data_start;
    for (uint64_t i = 0; i < nt; i++) {
        GgufTensor *t = &g->tensors[i];
        if (t->off > data_size) {
            set_err(g, "tensor '%s': offset %llu is past the %llu-byte data section",
                    t->name, (unsigned long long)t->off,
                    (unsigned long long)data_size);
            goto fail;
        }
        uint64_t bytes;
        if (!tensor_bytes(t, &bytes) && bytes > data_size - t->off) {
            set_err(g, "tensor '%s': %llu bytes at offset %llu exceed the %llu-byte data section",
                    t->name, (unsigned long long)bytes,
                    (unsigned long long)t->off, (unsigned long long)data_size);
            goto fail;
        }
    }
    return 0;

fail:
    {
        char msg[sizeof g->err];
        if (g->err[0])
            snprintf(msg, sizeof msg, "%s", g->err);
        else
            snprintf(msg, sizeof msg,
                     "invalid GGUF: truncated or malformed metadata near byte %zu of %zu",
                     fp, fsz);
        gguf_close(g);          // wipes the struct, including err
        snprintf(g->err, sizeof g->err, "%s", msg);
    }
    return -1;
}

const char *gguf_error(const GgufFile *g) { return g ? g->err : ""; }

void gguf_close(GgufFile *g) {
    for (int i = 0; i < g->n_kv; i++) {
        GgufKV *e = &g->kv[i];
        if (e->type == 8) free(e->v.s);
        free(e->arr_u32); free(e->arr_f32);
        if (e->arr_str) { for (uint64_t j = 0; j < e->arr_n; j++) free(e->arr_str[j]); free(e->arr_str); }
    }
    free(g->kv); free(g->tensors);
    if (g->data) {
        if (g->mmapped) munmap(g->data, g->size);
        else free(g->data);
    }
    memset(g, 0, sizeof *g);
}

GgufTensor *gguf_find(GgufFile *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (!strcmp(g->tensors[i].name, name)) return &g->tensors[i];
    return NULL;
}

const void *gguf_last_mapping(size_t *len) { if (len) *len = last_map_len; return last_map; }
uint64_t gguf_data_start(const GgufFile *g) { return g->data_start; }

const uint8_t *gguf_tensor_data(const GgufFile *g, const GgufTensor *t) { return g->data + g->data_start + t->off; }

GgufKV *gguf_kv(GgufFile *g, const char *key) {
    for (int i = 0; i < g->n_kv; i++) if (!strcmp(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}
int gguf_u32(GgufFile *g, const char *key, uint32_t *out) {
    GgufKV *e = gguf_kv(g, key); if (!e || e->type == 8 || e->type == 9) return -1;
    *out = (uint32_t)e->v.u; return 0;
}
int gguf_f32(GgufFile *g, const char *key, float *out) {
    GgufKV *e = gguf_kv(g, key); if (!e || e->type == 8 || e->type == 9) return -1;
    if (e->type == 6 || e->type == 12) { *out = (float)e->v.f; return 0; }
    *out = (float)e->v.u; return 0;
}
const char *gguf_str(GgufFile *g, const char *key) {
    GgufKV *e = gguf_kv(g, key); if (!e || e->type != 8) return NULL; return e->v.s;
}
uint32_t *gguf_arr_u32(GgufFile *g, const char *key, uint64_t *n) {
    GgufKV *e = gguf_kv(g, key); if (!e || e->type != 9 || !e->arr_u32) return NULL;
    if (n) { *n = e->arr_n; }
    return e->arr_u32;
}
