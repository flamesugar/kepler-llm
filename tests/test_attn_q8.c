// test_attn_q8.c — quantized KV cache vs the f16 path.
//
// K is int8 with a per-(token,head) scale or packed q6; V is int8, packed q4
// (+8, two nibbles per byte) or packed q6. q6 stores one scale per 32 values
// (low nibbles + a 2-bit plane, 3*hd/4 bytes per row). K and V formats are
// independent; the mixed cases below cover q6 K with q8 V and vice versa.
// No dp4a on Kepler: bytes are unpacked with shifts/masks.
// Acceptance: cosine similarity of the attention output vs f16 > 0.999; the
// q4/q6 gates also check the kernel against a CPU quantizer so packing bugs
// cannot hide behind the intrinsic quantization error.
#include "gpu.h"
#include "gpu_ops.h"
#include "model.h"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

#define H 8
#define KVH 2
#define HD 256
#define NROT 64
#define EPS 1e-6f
#define BASE 1e7f
#define SMAX 40960

static uint64_t rng_state = 0x123456789abcdefULL;
static float frand(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (float)((int)(rng_state >> 40) % 2000 - 1000) / 400.0f;
}
static float h2f(uint16_t h) {
    int s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) {
        if (!m) return s ? -0.0f : 0.0f;
        float v = (float)m / 1024.0f * powf(2.0f, -14.0f);
        return s ? -v : v;
    }
    if (e == 31) return s ? -INFINITY : INFINITY;
    float v = (1.0f + (float)m / 1024.0f) * powf(2.0f, (float)(e - 15));
    return s ? -v : v;
}
// The card has 2 GB; on failure say how much is still free so a leak is obvious.
static void alloc_note(const char *what) {
    unsigned long long fr = 0, tot = 0;
    gpu_mem_info(&fr, &tot);
    fprintf(stderr, "[attn_q8] %s: %s  (free %llu MB)\n", what, gpu_last_error(), fr >> 20);
}
static unsigned long long allocf(size_t n) {
    unsigned long long p = 0;
    if (gpu_ops_alloc(n * 4, &p)) { alloc_note("allocf"); _exit(1); }
    return p;
}
static void putf(unsigned long long p, const float *s, size_t n) { gpu_mem_h2d(p, s, n * 4); }
static void getf(unsigned long long p, float *d, size_t n) { gpu_mem_d2h(d, p, n * 4); }
static void get16(unsigned long long p, float *d, size_t n) {
    uint16_t *t = malloc(n * 2);
    gpu_mem_d2h(t, p, n * 2);
    for (size_t i = 0; i < n; i++) d[i] = h2f(t[i]);
    free(t);
}
static void rms(const float *x, const float *w, int n, float *o) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + EPS);
    for (int i = 0; i < n; i++) o[i] = x[i] * inv * w[i];
}
static void rope(float *x, int pos) {
    int half = NROT / 2;
    for (int i = 0; i < half; i++) {
        float th = powf(BASE, -2.0f * i / NROT);
        float a = x[i], b = x[i + half], c = cosf(pos * th), s = sinf(pos * th);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}
static double cosine(const float *a, const float *b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; i++) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
    return ab / (sqrt(aa) * sqrt(bb) + 1e-30);
}
// 5-bit per-32 quantizer, simulation only: d = absmax/15, round, clamp +-15.
// There is no q5 kernel yet; this measures whether the format is worth one.
static void q5ref(float *x, size_t n) {
    for (size_t base = 0; base < n; base += 32) {
        float mx = 0;
        for (int i = 0; i < 32; i++) { float a = fabsf(x[base + i]); if (a > mx) mx = a; }
        float d = mx / 15.0f, mul = d > 0 ? 1.0f / d : 0.0f;
        for (int i = 0; i < 32; i++) {
            int q = (int)lrintf(x[base + i] * mul);
            if (q < -15) q = -15;
            if (q > 15) q = 15;
            x[base + i] = q * d;
        }
    }
}
// 6-bit per-32 quantizer matching the PTX: d = absmax/31, round, clamp +-31.
static void q6ref(float *x, size_t n) {
    for (size_t base = 0; base < n; base += 32) {
        float mx = 0;
        for (int i = 0; i < 32; i++) { float a = fabsf(x[base + i]); if (a > mx) mx = a; }
        float d = mx / 31.0f, mul = d > 0 ? 1.0f / d : 0.0f;
        for (int i = 0; i < 32; i++) {
            int q = (int)lrintf(x[base + i] * mul);
            if (q < -31) q = -31;
            if (q > 31) q = 31;
            x[base + i] = q * d;
        }
    }
}

typedef struct {
    unsigned long long d_rope, dq, dk, dv, dqw, dkw, dpos, dsc, dout;
} Bufs;

// kk: 0=f16, 1=q8, 3=q6. vv: 1=q8, 2=q4, 3=q6 (ignored when kk=0).
static void run_pipeline(const Bufs *b, int kk, int vv, int T,
                         const float *kraw, const float *vraw, const float *qlast,
                         float *out, int split, int gate_type, float *out_tile) {
    size_t row = (size_t)SMAX * KVH * HD;
    unsigned long long dkc = 0, dvc = 0, dks = 0, dvs = 0;
    if (kk == 0) {
        if (gpu_ops_alloc(row * 2, &dkc) || gpu_ops_alloc(row * 2, &dvc)) {
            alloc_note("kv alloc"), _exit(1);
        }
    } else {
        size_t vb = vv == 1 ? row : vv == 3 ? row * 3 / 4 : (row + 1) / 2;
        size_t kb = kk == 3 ? row * 3 / 4 : row;
        size_t knb = kk == 3 ? HD / 32 : 1;
        size_t vnb = (vv == 2 || vv == 3) ? HD / 32 : 1;
        if (gpu_ops_alloc(kb, &dkc) || gpu_ops_alloc(vb, &dvc) ||
            gpu_ops_alloc((size_t)SMAX * KVH * 4 * knb, &dks) ||
            gpu_ops_alloc((size_t)SMAX * KVH * 4 * vnb, &dvs)) {
            alloc_note("kv alloc"), _exit(1);
        }
    }
    for (int t = 0; t < T; t++) {
        putf(b->dq, qlast, (size_t)H * HD * 2);
        putf(b->dk, kraw + (size_t)t * KVH * HD, KVH * HD);
        putf(b->dv, vraw + (size_t)t * KVH * HD, KVH * HD);
        putf(b->dpos, (float *)&t, 1);
        int rc;
        if (kk == 0)
            rc = gpu_ops_attn_prep(b->dq, b->dk, b->dv, dkc, dvc, b->dqw, b->dkw,
                                   b->d_rope, b->dpos, HD, NROT, H, KVH, EPS);
        else {
            rc = gpu_ops_attn_prep_q8(b->dq, b->dk, b->dv, dkc, dks, dvc, dvs,
                                      b->dqw, b->dkw, b->d_rope, b->dpos, HD, NROT,
                                      H, KVH, vv, kk, EPS);
        }
        if (rc) { printf("prep: %s\n", gpu_last_error()); _exit(1); }
    }
    int prev = T - 1;
    putf(b->dpos, (float *)&prev, 1);
    int rc;
    if (kk == 0)
        rc = gpu_ops_attn_decode(b->dq, dkc, dvc, b->dout, b->dsc, b->dpos,
                                 HD, KVH, H / KVH, H, SMAX, 1.0f / sqrtf((float)HD),
                                 gate_type);
    else if (split) {
        unsigned long long dpart = 0, dml = 0;
        int ch = 128;
        int smax_arg = getenv("KLLM_TEST_SMAX") ? atoi(getenv("KLLM_TEST_SMAX")) : SMAX;
        int nch_arg = (smax_arg + ch - 1) / ch;
        if (gpu_ops_alloc((size_t)nch_arg * H * HD * 4, &dpart) ||
            gpu_ops_alloc((size_t)nch_arg * H * 2 * 4, &dml)) {
            alloc_note("part alloc"), _exit(1);
        }
        rc = gpu_ops_attn_decode_split_q8(b->dq, dkc, dks, dvc, dvs, dpart, dml, b->dout,
                                          b->dpos, HD, KVH, H / KVH, H, smax_arg, vv, kk,
                                          1.0f / sqrtf((float)HD), ch, gate_type);
        gpu_stream_sync();          // partials are still in flight: free after
        gpu_ops_free(dpart); gpu_ops_free(dml);
    } else
        rc = gpu_ops_attn_decode_q8(b->dq, dkc, dks, dvc, dvs, b->dout, b->dsc,
                                    b->dpos, HD, KVH, H / KVH, H, SMAX, vv, kk,
                                    1.0f / sqrtf((float)HD), gate_type);
    if (rc) { printf("decode rc: %s\n", gpu_last_error()); _exit(1); }
    gpu_stream_sync();
    getf(b->dout, out, (size_t)H * HD);
    if (out_tile) {
        int trc = gpu_ops_attn_prefill_tile(b->dq, dkc, dks, dvc, dvs, b->dout,
                                            T - 1, 1, 0, 0,
                                            1.0f / sqrtf((float)HD), gate_type);
        if (trc) { printf("tile rc: %s\n", gpu_last_error()); _exit(1); }
        gpu_stream_sync();
        getf(b->dout, out_tile, (size_t)H * HD);
    }
    gpu_ops_free(dkc); gpu_ops_free(dvc);
    if (dks) gpu_ops_free(dks);
    if (dvs) gpu_ops_free(dvs);
}

static void imrope_ref(float *x, const int *p3, const int *sec) {
    int half = NROT / 2;
    int sect = sec[0] + sec[1] + sec[2] + sec[3];
    for (int i = 0; i < half; i++) {
        int s = sect > 0 ? i % sect : 0, dim;
        if (s % 3 == 1 && s < 3 * sec[1]) dim = 1;
        else if (s % 3 == 2 && s < 3 * sec[2]) dim = 2;
        else if (s % 3 == 0 && s < 3 * sec[0]) dim = 0;
        else dim = 3;
        float pos = dim < 3 ? (float)p3[dim] : 0.0f;
        float th = powf(BASE, -2.0f * i / NROT);
        float a = x[i], b = x[i + half];
        float c = cosf(pos * th), sn = sinf(pos * th);
        x[i] = a * c - b * sn;
        x[i + half] = a * sn + b * c;
    }
}

// q8 K + q8 V prep with triple positions: the raw q8 kernel carries its own
// rope block, so check it independently of the f16 attn_prep mrope test.
static int run_mrope_q8(const Bufs *b) {
    const int sec[4] = { 11, 11, 10, 0 };
    const int p3[3] = { 5, 7, 13 };
    const int slot = 3;
    unsigned long long dkc = 0, dks = 0, dvc = 0, dvs = 0, dmpos = 0;
    if (gpu_ops_alloc((size_t)4 * KVH * HD, &dkc) ||
        gpu_ops_alloc((size_t)4 * KVH * 4, &dks) ||
        gpu_ops_alloc((size_t)4 * KVH * HD, &dvc) ||
        gpu_ops_alloc((size_t)4 * KVH * 4, &dvs) ||
        gpu_ops_alloc(12, &dmpos)) {
        alloc_note("mrope alloc");
        return 1;
    }
    float *q = malloc((size_t)H * HD * 2 * 4);
    float *k = malloc((size_t)KVH * HD * 4), *v = malloc((size_t)KVH * HD * 4);
    float *qw = malloc(HD * 4), *kw = malloc(HD * 4);
    for (int i = 0; i < HD; i++) { qw[i] = frand() * 0.1f; kw[i] = frand() * 0.1f; }
    for (int i = 0; i < H * HD * 2; i++) q[i] = frand();
    for (int i = 0; i < KVH * HD; i++) { k[i] = frand(); v[i] = frand(); }
    putf(b->dq, q, (size_t)H * HD * 2);
    putf(b->dk, k, KVH * HD); putf(b->dv, v, KVH * HD);
    putf(b->dqw, qw, HD); putf(b->dkw, kw, HD);
    putf(b->dpos, (float *)&slot, 1);
    putf(dmpos, (float *)p3, 3);
    int rc = gpu_ops_attn_prep_q8_mrope(b->dq, b->dk, b->dv, dkc, dks, dvc, dvs,
                                        b->dqw, b->dkw, b->d_rope, b->dpos,
                                        dmpos, sec[0], sec[1], sec[2],
                                        HD, NROT, H, KVH, 1, 1, EPS);
    if (rc) { printf("mrope q8 prep: %s\n", gpu_last_error()); return 1; }
    gpu_stream_sync();
    float *qgot = malloc((size_t)H * HD * 2 * 4);
    getf(b->dq, qgot, (size_t)H * HD * 2);
    signed char *kb = malloc((size_t)KVH * HD);
    float *ks = malloc((size_t)KVH * 4);
    gpu_mem_d2h(kb, dkc + (size_t)slot * KVH * HD, (size_t)KVH * HD);
    gpu_mem_d2h(ks, dks + (size_t)slot * KVH * 4, (size_t)KVH * 4);
    double eq = 0, ek = 0;
    for (int hh = 0; hh < H; hh++) {
        float ref[HD];
        rms(q + (size_t)hh * HD * 2, qw, HD, ref);
        imrope_ref(ref, p3, sec);
        double e = 0;
        for (int i = 0; i < HD; i++) {
            double d = fabs((double)ref[i] - qgot[(size_t)hh * HD * 2 + i]);
            if (d > e) e = d;
        }
        if (e > eq) eq = e;
    }
    for (int hh = 0; hh < KVH; hh++) {
        float ref[HD];
        rms(k + (size_t)hh * HD, kw, HD, ref);
        imrope_ref(ref, p3, sec);
        for (int i = 0; i < HD; i++) {
            float got = (float)kb[hh * HD + i] * ks[hh];
            double d = fabs((double)ref[i] - got);
            if (d > ek) ek = d;
        }
    }
    int ok = eq < 2e-4 && ek < 0.05;
    printf("mrope q8 q=%.2e k=%.2e  %s\n", eq, ek, ok ? "OK" : "FAIL");
    free(q); free(k); free(v); free(qw); free(kw);
    free(qgot); free(kb); free(ks);
    gpu_ops_free(dkc); gpu_ops_free(dks); gpu_ops_free(dvc);
    gpu_ops_free(dvs); gpu_ops_free(dmpos);
    return !ok;
}

// Multi-row tile coverage: odd chunk width, position pair straddling a T=16
// boundary (15,16) and a tail block with only one valid query row.  Compare
// the tiled read-out against the batched q8 row kernel for both output gates.
static int run_tile_rows(const Bufs *b) {
    const int NT = 20, POS0 = 15, NQ = 5, SMAXB = 64;
    const size_t qrow = (size_t)H * HD * 2;
    const size_t outrow = (size_t)H * HD;
    unsigned long long dkc = 0, dks = 0, dvc = 0, dvs = 0;
    unsigned long long dqr = 0, dref = 0, dtil = 0, dsc = 0;
    size_t cv = (size_t)NT * KVH * HD;
    if (gpu_ops_alloc(cv, &dkc) || gpu_ops_alloc(cv, &dvc) ||
        gpu_ops_alloc((size_t)NT * KVH * 4, &dks) ||
        gpu_ops_alloc((size_t)NT * KVH * 4, &dvs) ||
        gpu_ops_alloc((size_t)NQ * qrow * 4, &dqr) ||
        gpu_ops_alloc((size_t)NQ * outrow * 4, &dref) ||
        gpu_ops_alloc((size_t)NQ * outrow * 4, &dtil) ||
        gpu_ops_alloc((size_t)NQ * H * SMAXB * 4, &dsc)) {
        alloc_note("tile-rows alloc");
        return 1;
    }
    float *kraw = malloc(cv * 4), *vraw = malloc(cv * 4);
    float *qraw = malloc((size_t)H * HD * 2 * 4);
    float *qprep = malloc((size_t)NQ * qrow * 4);
    for (size_t i = 0; i < cv; i++) { kraw[i] = frand(); vraw[i] = frand(); }
    for (int t = 0; t < NT; t++) {
        for (size_t i = 0; i < qrow; i++) qraw[i] = frand();
        putf(b->dq, qraw, qrow);
        putf(b->dk, kraw + (size_t)t * KVH * HD, KVH * HD);
        putf(b->dv, vraw + (size_t)t * KVH * HD, KVH * HD);
        int tpos = t;
        putf(b->dpos, (float *)&tpos, 1);
        int rc = gpu_ops_attn_prep_q8(b->dq, b->dk, b->dv, dkc, dks, dvc, dvs,
                                      b->dqw, b->dkw, b->d_rope, b->dpos, HD, NROT,
                                      H, KVH, 1, 1, EPS);
        if (rc) { printf("tile-rows prep: %s\n", gpu_last_error()); return 1; }
        if (t >= POS0) {
            gpu_stream_sync();
            getf(b->dq, qprep + (size_t)(t - POS0) * qrow, qrow);
        }
    }
    putf(dqr, qprep, (size_t)NQ * qrow);
    float *oref = malloc((size_t)NQ * outrow * 4);
    float *otil = malloc((size_t)NQ * outrow * 4);
    int fails = 0;
    for (int gi = 0; gi < 2; gi++) {
        int gate = gi ? QW_GATE_SWISH : QW_GATE_SIGMOID;
        int rc = gpu_ops_attn_decode_q8_b(dqr, dkc, dks, dvc, dvs, dref, dsc,
                                          POS0, HD, KVH, H / KVH, H, SMAXB, 1, 1,
                                          1.0f / sqrtf((float)HD), gate, NQ,
                                          qrow * 4, (unsigned long long)H * SMAXB * 4,
                                          outrow * 4);
        if (rc) { printf("tile-rows decode_b: %s\n", gpu_last_error()); return 1; }
        rc = gpu_ops_attn_prefill_tile(dqr, dkc, dks, dvc, dvs, dtil, POS0, NQ,
                                       qrow * 4, outrow * 4,
                                       1.0f / sqrtf((float)HD), gate);
        if (rc) { printf("tile-rows tile: %s\n", gpu_last_error()); return 1; }
        gpu_stream_sync();
        getf(dref, oref, (size_t)NQ * outrow);
        getf(dtil, otil, (size_t)NQ * outrow);
        double mincos = 1.0, maxabs = 0;
        for (int j = 0; j < NQ; j++) {
            double c = cosine(oref + (size_t)j * outrow, otil + (size_t)j * outrow,
                              (int)outrow);
            if (c < mincos) mincos = c;
            for (size_t i = 0; i < outrow; i++) {
                double d = fabs(oref[(size_t)j * outrow + i] -
                                otil[(size_t)j * outrow + i]);
                if (d > maxabs) maxabs = d;
            }
        }
        int ok = mincos >= 0.99999 && maxabs < 5e-3;
        printf("tile rows gate=%d nt=%d pos0=%d mincos=%.7f maxabs=%.2e  %s\n",
               gate, NQ, POS0, mincos, maxabs, ok ? "OK" : "FAIL");
        if (!ok) fails++;
    }
    free(oref); free(otil); free(kraw); free(vraw); free(qraw); free(qprep);
    gpu_ops_free(dkc); gpu_ops_free(dvc); gpu_ops_free(dks); gpu_ops_free(dvs);
    gpu_ops_free(dqr); gpu_ops_free(dref); gpu_ops_free(dtil); gpu_ops_free(dsc);
    return fails;
}

int main(int argc, char **argv) {
    if (gpu_init() || gpu_ops_init()) { printf("init: %s\n", gpu_last_error()); return 1; }
    Bufs b = {0};
    float *rope_tab = malloc((size_t)SMAX * NROT * 4);
    for (int t = 0; t < SMAX; t++)
        for (int i = 0; i < NROT / 2; i++) {
            float th = powf(BASE, -2.0f * i / NROT);
            rope_tab[(size_t)t * NROT + i] = cosf(t * th);
            rope_tab[(size_t)t * NROT + NROT / 2 + i] = sinf(t * th);
        }
    b.d_rope = allocf((size_t)SMAX * NROT);
    putf(b.d_rope, rope_tab, (size_t)SMAX * NROT);
    b.dq = allocf((size_t)H * HD * 2);
    b.dk = allocf((size_t)KVH * HD);
    b.dv = allocf((size_t)KVH * HD);
    b.dqw = allocf(HD); b.dkw = allocf(HD);
    b.dpos = allocf(1);
    b.dsc = allocf((size_t)8 * SMAX);
    b.dout = allocf((size_t)H * HD);

    float *qw = malloc(HD * 4), *kw = malloc(HD * 4);
    for (int i = 0; i < HD; i++) { qw[i] = frand() * 0.1f; kw[i] = frand() * 0.1f; }
    putf(b.dqw, qw, HD); putf(b.dkw, kw, HD);

    float *qlast = malloc((size_t)H * HD * 2 * 4);
    for (int i = 0; i < H * HD * 2; i++) qlast[i] = frand();

    int fails = 0;
    // Keep the main pipeline's pseudo-random stream unchanged by this check.
    uint64_t rng_save = rng_state;
    fails += run_mrope_q8(&b);
    rng_state = rng_save;
    // run_mrope_q8 reuses the shared projection buffers; restore the weights
    // the T loops' CPU reference was built from.
    putf(b.dqw, qw, HD); putf(b.dkw, kw, HD);
    fails += run_tile_rows(&b);
    // 511/3001: lengths that are not multiples of 4 and end mid-chunk, to prove
    // the unrolled K/V loops fall back cleanly instead of reading past pos.
    int sizes[8] = {511, 1013, 2048};
    int nsizes = 3;
    if (argc > 1) { nsizes = argc - 1; for (int a = 1; a < argc; a++) sizes[a - 1] = atoi(argv[a]); }
    for (int si = 0; si < nsizes; si++) {
        int T = sizes[si];
        float *kraw = malloc((size_t)T * KVH * HD * 4);
        float *vraw = malloc((size_t)T * KVH * HD * 4);
        float *kref = calloc((size_t)T * KVH * HD, 4);
        float *vref = calloc((size_t)T * KVH * HD, 4);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < KVH * HD; i++) {
                kraw[(size_t)t * KVH * HD + i] = frand();
                vraw[(size_t)t * KVH * HD + i] = frand();
            }
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < KVH; hh++) {
                rms(kraw + ((size_t)t * KVH + hh) * HD, kw, HD, kref + ((size_t)t * KVH + hh) * HD);
                rope(kref + ((size_t)t * KVH + hh) * HD, t);
                memcpy(vref + ((size_t)t * KVH + hh) * HD, vraw + ((size_t)t * KVH + hh) * HD, HD * 4);
            }

        float *out_f16 = malloc((size_t)H * HD * 4);
        float *out_q8 = malloc((size_t)H * HD * 4);
        float *out_q4 = malloc((size_t)H * HD * 4);
        float *out_q6 = malloc((size_t)H * HD * 4);
        float *out_k6v8 = malloc((size_t)H * HD * 4);
        float *out_k8v6 = malloc((size_t)H * HD * 4);
        float *out_sw = malloc((size_t)H * HD * 4);
        float *out_sw_ns = malloc((size_t)H * HD * 4);
        float *out_sw_tile = malloc((size_t)H * HD * 4);
        printf("T=%d f16/ref...\n", T); fflush(stdout);
        {
            float *_qg = malloc((size_t)H * HD * 2 * 4), *_ref = calloc((size_t)H * HD, 4);
            printf("T=%d f16...\n", T); fflush(stdout);
            run_pipeline(&b, 0, 0, T, kraw, vraw, qlast, out_f16, 0, QW_GATE_SIGMOID, NULL);
            // dq now holds the query normed+roped at position T-1; read it
            // after the pipeline, never before.
            getf(b.dq, _qg, (size_t)H * HD * 2);
            for (int hh = 0; hh < H; hh++) {
                int kvh = hh / (H / KVH);
                float *qh = _qg + (size_t)hh * HD * 2, sc[SMAX], mx = -INFINITY;
                for (int t = 0; t < T; t++) {
                    double d = 0;
                    for (int i = 0; i < HD; i++) d += (double)qh[i] * kref[((size_t)t * KVH + kvh) * HD + i];
                    sc[t] = (float)d / sqrtf((float)HD);
                    if (sc[t] > mx) mx = sc[t];
                }
                double sum = 0;
                for (int t = 0; t < T; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
                for (int t = 0; t < T; t++) {
                    float p = (float)(sc[t] / sum);
                    for (int i = 0; i < HD; i++) _ref[(size_t)hh * HD + i] += p * vref[((size_t)t * KVH + kvh) * HD + i];
                }
                for (int i = 0; i < HD; i++) _ref[(size_t)hh * HD + i] *= 1.0f / (1.0f + expf(-qh[HD + i]));
            }
            free(_qg);
            double cf = cosine(out_f16, _ref, H * HD);
            printf("T=%-5d cos f16/ref=%.6f%s\n", T, cf, cf < 0.999 ? " FAIL" : "");
            if (cf < 0.999) fails++;
            free(_ref);
        }
        {   // 21.5 MB of fp16 cache for f16 + 10 MB q8 + 5 MB q4; the card has 2 GB
            unsigned long long fr = 0, tot = 0;
            gpu_mem_info(&fr, &tot);
            if (fr < 48ull << 20) { printf("skip T=%d: only %llu MB free\n", T, fr >> 20); continue; }
        }
        printf("T=%d q8...\n", T); fflush(stdout);
        run_pipeline(&b, 1, 1, T, kraw, vraw, qlast, out_q8, getenv("KLLM_NOSPLIT") ? 0 : 1, QW_GATE_SIGMOID, NULL);
        printf("T=%d q4...\n", T); fflush(stdout);
        run_pipeline(&b, 1, 2, T, kraw, vraw, qlast, out_q4, 1, QW_GATE_SIGMOID, NULL);
        printf("T=%d q6...\n", T); fflush(stdout);
        run_pipeline(&b, 3, 3, T, kraw, vraw, qlast, out_q6, getenv("KLLM_NOSPLIT") ? 0 : 1, QW_GATE_SIGMOID, NULL);
        printf("T=%d q6k/q8v...\n", T); fflush(stdout);
        run_pipeline(&b, 3, 1, T, kraw, vraw, qlast, out_k6v8, getenv("KLLM_NOSPLIT") ? 0 : 1, QW_GATE_SIGMOID, NULL);
        printf("T=%d q8k/q6v...\n", T); fflush(stdout);
        run_pipeline(&b, 1, 3, T, kraw, vraw, qlast, out_k8v6, getenv("KLLM_NOSPLIT") ? 0 : 1, QW_GATE_SIGMOID, NULL);
        printf("T=%d q8 swish...\n", T); fflush(stdout);
        run_pipeline(&b, 1, 1, T, kraw, vraw, qlast, out_sw, 1, QW_GATE_SWISH, out_sw_tile);
        run_pipeline(&b, 1, 1, T, kraw, vraw, qlast, out_sw_ns, 0, QW_GATE_SWISH, NULL);

        float *qg = malloc((size_t)H * HD * 2 * 4);
        getf(b.dq, qg, (size_t)H * HD * 2);
        float *ref = calloc((size_t)H * HD, 4);
        for (int hh = 0; hh < H; hh++) {
            int kvh = hh / (H / KVH);
            float *qh = qg + (size_t)hh * HD * 2;
            float sc[SMAX], mx = -INFINITY;
            for (int t = 0; t < T; t++) {
                double d = 0;
                for (int i = 0; i < HD; i++) d += (double)qh[i] * kref[((size_t)t * KVH + kvh) * HD + i];
                sc[t] = (float)d / sqrtf((float)HD);
                if (sc[t] > mx) mx = sc[t];
            }
            double sum = 0;
            for (int t = 0; t < T; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
            for (int t = 0; t < T; t++) {
                float p = (float)(sc[t] / sum);
                for (int i = 0; i < HD; i++) ref[(size_t)hh * HD + i] += p * vref[((size_t)t * KVH + kvh) * HD + i];
            }
            for (int i = 0; i < HD; i++) ref[(size_t)hh * HD + i] *= 1.0f / (1.0f + expf(-qh[HD + i]));
        }
        float *ref_sw = malloc((size_t)H * HD * 4);
        for (int hh = 0; hh < H; hh++) {
            const float *gh = qg + (size_t)hh * HD * 2 + HD;
            for (int i = 0; i < HD; i++)
                ref_sw[(size_t)hh * HD + i] = ref[(size_t)hh * HD + i] * gh[i];
        }
        double csw = cosine(out_sw, ref_sw, H * HD);
        double csw_ns = cosine(out_sw_ns, ref_sw, H * HD);
        double csw_tile = cosine(out_sw_tile, ref_sw, H * HD);
        printf("        swish/ref split=%.6f nosplit=%.6f tile=%.6f\n",
               csw, csw_ns, csw_tile);
        if (csw < 0.999 || csw_ns < 0.999 || csw_tile < 0.999) fails++;
        free(ref_sw);
        // The same 4-bit quantizer applied on the CPU, to separate kernel
        // error from the intrinsic error of a 4-bit V cache.
        float *vq4 = malloc((size_t)T * KVH * HD * 4);
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < KVH; hh++)
                for (int b = 0; b < HD / 32; b++) {
                    float mx = 0;
                    for (int i = 0; i < 32; i++) {
                        float a = fabsf(vref[((size_t)t * KVH + hh) * HD + b * 32 + i]);
                        if (a > mx) mx = a;
                    }
                    float d = mx / 7.0f, mul = d > 0 ? 1.0f / d : 0;
                    for (int i = 0; i < 32; i++) {
                        int q = (int)lrintf(vref[((size_t)t * KVH + hh) * HD + b * 32 + i] * mul);
                        if (q < -7) q = -7;
                        if (q > 7) q = 7;
                        vq4[((size_t)t * KVH + hh) * HD + b * 32 + i] = q * d;
                    }
                }
        float *refq4 = calloc((size_t)H * HD, 4);
        for (int hh = 0; hh < H; hh++) {
            int kvh = hh / (H / KVH);
            float *qh = qg + (size_t)hh * HD * 2;
            float sc[SMAX], mx = -INFINITY;
            for (int t = 0; t < T; t++) {
                double d = 0;
                for (int i = 0; i < HD; i++) d += (double)qh[i] * kref[((size_t)t * KVH + kvh) * HD + i];
                sc[t] = (float)d / sqrtf((float)HD);
                if (sc[t] > mx) mx = sc[t];
            }
            double sum = 0;
            for (int t = 0; t < T; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
            for (int t = 0; t < T; t++) {
                float pp = (float)(sc[t] / sum);
                for (int i = 0; i < HD; i++) refq4[(size_t)hh * HD + i] += pp * vq4[((size_t)t * KVH + kvh) * HD + i];
            }
            for (int i = 0; i < HD; i++) refq4[(size_t)hh * HD + i] *= 1.0f / (1.0f + expf(-qh[HD + i]));
        }
        double cq4lim = cosine(refq4, ref, H * HD);
        double c4kern = cosine(out_q4, refq4, H * HD);
        free(vq4); free(refq4);
        // Same 6-bit per-32 quantizer on the CPU, applied to K and V, so the
        // packing/kernel error is separable from the quantization limit.
        float *kq6 = malloc((size_t)T * KVH * HD * 4);
        float *vq6 = malloc((size_t)T * KVH * HD * 4);
        memcpy(kq6, kref, (size_t)T * KVH * HD * 4);
        memcpy(vq6, vref, (size_t)T * KVH * HD * 4);
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < KVH; hh++) {
                q6ref(kq6 + ((size_t)t * KVH + hh) * HD, HD);
                q6ref(vq6 + ((size_t)t * KVH + hh) * HD, HD);
            }
        float *refq6 = calloc((size_t)H * HD, 4);
        for (int hh = 0; hh < H; hh++) {
            int kvh = hh / (H / KVH);
            float *qh = qg + (size_t)hh * HD * 2;
            float sc[SMAX], mx = -INFINITY;
            for (int t = 0; t < T; t++) {
                double d = 0;
                for (int i = 0; i < HD; i++) d += (double)qh[i] * kq6[((size_t)t * KVH + kvh) * HD + i];
                sc[t] = (float)d / sqrtf((float)HD);
                if (sc[t] > mx) mx = sc[t];
            }
            double sum = 0;
            for (int t = 0; t < T; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
            for (int t = 0; t < T; t++) {
                float pp = (float)(sc[t] / sum);
                for (int i = 0; i < HD; i++) refq6[(size_t)hh * HD + i] += pp * vq6[((size_t)t * KVH + kvh) * HD + i];
            }
            for (int i = 0; i < HD; i++) refq6[(size_t)hh * HD + i] *= 1.0f / (1.0f + expf(-qh[HD + i]));
        }
        double c6lim = cosine(refq6, ref, H * HD);
        double c6kern = cosine(out_q6, refq6, H * HD);
        free(kq6); free(vq6); free(refq6);
        // q5 simulation: same attention reference, but K/V quantised to 5 bits
        // per 32 values. No kernel and no packing error, so this is the best
        // case q5 could reach; used only to decide whether q5 is worth building.
        float *kq5 = malloc((size_t)T * KVH * HD * 4);
        float *vq5 = malloc((size_t)T * KVH * HD * 4);
        memcpy(kq5, kref, (size_t)T * KVH * HD * 4);
        memcpy(vq5, vref, (size_t)T * KVH * HD * 4);
        for (int t = 0; t < T; t++)
            for (int hh = 0; hh < KVH; hh++) {
                q5ref(kq5 + ((size_t)t * KVH + hh) * HD, HD);
                q5ref(vq5 + ((size_t)t * KVH + hh) * HD, HD);
            }
        float *refq5 = calloc((size_t)H * HD, 4);
        for (int hh = 0; hh < H; hh++) {
            int kvh = hh / (H / KVH);
            float *qh = qg + (size_t)hh * HD * 2;
            float sc[SMAX], mx = -INFINITY;
            for (int t = 0; t < T; t++) {
                double d = 0;
                for (int i = 0; i < HD; i++) d += (double)qh[i] * kq5[((size_t)t * KVH + kvh) * HD + i];
                sc[t] = (float)d / sqrtf((float)HD);
                if (sc[t] > mx) mx = sc[t];
            }
            double sum = 0;
            for (int t = 0; t < T; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
            for (int t = 0; t < T; t++) {
                float pp = (float)(sc[t] / sum);
                for (int i = 0; i < HD; i++) refq5[(size_t)hh * HD + i] += pp * vq5[((size_t)t * KVH + kvh) * HD + i];
            }
            for (int i = 0; i < HD; i++) refq5[(size_t)hh * HD + i] *= 1.0f / (1.0f + expf(-qh[HD + i]));
        }
        double c5lim = cosine(refq5, ref, H * HD);
        double c5f16 = cosine(refq5, out_f16, H * HD);
        free(kq5); free(vq5); free(refq5);
        double c8 = cosine(out_q8, out_f16, H * HD);
        double c4 = cosine(out_q4, out_f16, H * HD);
        double c6 = cosine(out_q6, out_f16, H * HD);
        double c6k8 = cosine(out_k6v8, out_f16, H * HD);
        double c8k6 = cosine(out_k8v6, out_f16, H * HD);
        double cf = cosine(out_f16, ref, H * HD);
        double cr8 = cosine(out_q8, ref, H * HD);
        double cr4 = cosine(out_q4, ref, H * HD);
        double cr6 = cosine(out_q6, ref, H * HD);
        double cr6k8 = cosine(out_k6v8, ref, H * HD);
        double cr8k6 = cosine(out_k8v6, ref, H * HD);
        printf("T=%-5d cos f16/ref=%.6f q8/f16=%.6f q4/f16=%.6f q6/f16=%.6f\n",
               T, cf, c8, c4, c6);
        printf("        q6k/q8v=%.6f q8k/q6v=%.6f\n", c6k8, c8k6);
        printf("        q8/ref=%.6f q4/ref=%.6f q6/ref=%.6f q6k8/ref=%.6f q8k6/ref=%.6f\n",
               cr8, cr4, cr6, cr6k8, cr8k6);
        printf("        q4 4-bit limit/ref=%.6f  kernel/q4-limit=%.6f\n", cq4lim, c4kern);
        printf("        q6 6-bit limit/ref=%.6f  kernel/q6-limit=%.6f\n", c6lim, c6kern);
        printf("        q5 5-bit limit/ref=%.6f  q5/f16-out=%.6f (simulation)\n", c5lim, c5f16);
        // split-K exponentiates twice (per chunk, then in the merge). Measured
        // 0.99985-0.99989 from 511 to 40960 keys, so 0.9998 is a tight bar.
        if (cf < 0.999 || c8 < 0.999 || c4kern < 0.9998 || c6kern < 0.9998) fails++;
        free(kraw); free(vraw); free(kref); free(vref);
        free(out_f16); free(out_q8); free(out_q4); free(out_q6);
        free(out_k6v8); free(out_k8v6); free(qg); free(ref);
        free(out_sw); free(out_sw_ns); free(out_sw_tile);
    }
    printf("%s\n", fails ? "q8 attention FAIL" : "q8 attention OK");
    return fails ? 1 : 0;
}
