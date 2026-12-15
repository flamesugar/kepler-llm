// test_attn.c — attn_prep / attn_decode vs a scalar reference, across context
// lengths (1, 64, 512, 2048). Checks KV-cache strides, RoPE pairing, softmax
// stability and the sigmoid-gate order.
#include "gpu.h"
#include "gpu_ops.h"
#include "model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define H    8
#define KVH  2
#define HD   256
#define NROT 64
#define EPS  1e-6f
#define BASE 1e7f

static float frand(void) { return (float)(rand() % 2000 - 1000) / 400.0f; }
static int fails;

static unsigned long long alloc_dev(size_t n, const float *src) {
    unsigned long long p = 0;
    if (gpu_ops_alloc(n * 4, &p)) { fprintf(stderr, "alloc: %s\n", gpu_last_error()); exit(1); }
    if (src) gpu_mem_h2d(p, src, n * 4);
    return p;
}
static void put(unsigned long long p, const float *src, size_t n) { gpu_mem_h2d(p, src, n * 4); }
static void get(unsigned long long p, float *dst, size_t n) { gpu_mem_d2h(dst, p, n * 4); }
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
static unsigned long long alloc_f16(size_t n) {
    unsigned long long p = 0;
    if (gpu_ops_alloc(n * 2, &p)) { fprintf(stderr, "alloc: %s\n", gpu_last_error()); exit(1); }
    return p;
}
static void get_f16(unsigned long long p, float *dst, size_t n) {
    uint16_t *t = malloc(n * 2);
    gpu_mem_d2h(t, p, n * 2);
    for (size_t i = 0; i < n; i++) dst[i] = h2f(t[i]);
    free(t);
}

static void rmsnorm_ref(const float *x, const float *w, int n, float *out) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + EPS);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}
static void rope_ref(float *x, int pos) {
    int half = NROT / 2;
    for (int i = 0; i < half; i++) {
        float th = powf(BASE, -2.0f * i / NROT);
        float a = x[i], b = x[i + half];
        float c = cosf(pos * th), s = sinf(pos * th);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}
static double maxdiff(const float *a, const float *b, int n) {
    double m = 0;
    for (int i = 0; i < n; i++) { double d = fabs((double)a[i] - b[i]); if (d > m) m = d; }
    return m;
}

static void run_len(int T, unsigned long long d_rope, int smax,
                    unsigned long long dq, unsigned long long dk, unsigned long long dv,
                    unsigned long long dkc, unsigned long long dvc,
                    unsigned long long dqw, unsigned long long dkw,
                    unsigned long long d_out, unsigned long long d_sc, unsigned long long d_pos,
                    int gate_type) {
    float *q = malloc((size_t)H * HD * 2 * 4);
    float *k = malloc((size_t)KVH * HD * 4), *v = malloc((size_t)KVH * HD * 4);
    float *qw = malloc(HD * 4), *kw = malloc(HD * 4);
    for (int i = 0; i < HD; i++) { qw[i] = frand() * 0.1f; kw[i] = frand() * 0.1f; }
    put(dqw, qw, HD); put(dkw, kw, HD);

    // build the KV cache by feeding T steps; keep the last q/k/v and a CPU mirror
    float *kc_ref = calloc((size_t)smax * KVH * HD, 4);
    float *vc_ref = calloc((size_t)smax * KVH * HD, 4);
    float *q_last = malloc((size_t)H * HD * 2 * 4);
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < H * HD * 2; i++) q[i] = frand();
        for (int i = 0; i < KVH * HD; i++) { k[i] = frand(); v[i] = frand(); }
        put(dq, q, (size_t)H * HD * 2);
        put(dk, k, (size_t)KVH * HD);
        put(dv, v, (size_t)KVH * HD);
        put(d_pos, (float *)&t, 1);
        if (gpu_ops_attn_prep(dq, dk, dv, dkc, dvc, dqw, dkw, d_rope,
                              d_pos, HD, NROT, H, KVH, EPS)) {
            printf("attn_prep launch: %s\n", gpu_last_error()); fails++; return;
        }
        for (int hh = 0; hh < KVH; hh++) {
            rmsnorm_ref(k + hh * HD, kw, HD, kc_ref + ((size_t)t * KVH + hh) * HD);
            rope_ref(kc_ref + ((size_t)t * KVH + hh) * HD, t);
            memcpy(vc_ref + ((size_t)t * KVH + hh) * HD, v + hh * HD, HD * 4);
        }
        if (t == T - 1) memcpy(q_last, q, (size_t)H * HD * 2 * 4);
    }
    { int last = T - 1; put(d_pos, (float *)&last, 1); }
    if (gpu_ops_attn_decode(dq, dkc, dvc, d_out, d_sc, d_pos, HD, KVH, H / KVH, H, smax,
                            1.0f / sqrtf((float)HD), gate_type)) {
        printf("attn_decode launch: %s\n", gpu_last_error()); fails++; return;
    }

    // ---- q: norm+rope, gate half untouched
    float qgot[H * HD * 2];
    get(dq, qgot, (size_t)H * HD * 2);
    double eq = 0;
    for (int hh = 0; hh < H; hh++) {
        float ref[HD];
        rmsnorm_ref(q_last + (size_t)hh * HD * 2, qw, HD, ref);
        rope_ref(ref, T - 1);
        double e = maxdiff(ref, qgot + (size_t)hh * HD * 2, HD);
        if (e > eq) eq = e;
        double eg = maxdiff(q_last + (size_t)hh * HD * 2 + HD,
                            qgot + (size_t)hh * HD * 2 + HD, HD);
        if (eg > 1e-6) { printf("gate half modified!\n"); fails++; }
    }
    // ---- KV cache
    float *kc_got = malloc((size_t)smax * KVH * HD * 4), *vc_got = malloc((size_t)smax * KVH * HD * 4);
    get_f16(dkc, kc_got, (size_t)smax * KVH * HD);
    get_f16(dvc, vc_got, (size_t)smax * KVH * HD);
    double ek = 0, ev = 0;
    for (int t = 0; t < T; t++) {
        double e = maxdiff(kc_ref + (size_t)t * KVH * HD, kc_got + (size_t)t * KVH * HD, KVH * HD);
        if (e > ek) ek = e;
        e = maxdiff(vc_ref + (size_t)t * KVH * HD, vc_got + (size_t)t * KVH * HD, KVH * HD);
        if (e > ev) ev = e;
    }
    // ---- attention output
    float *ogot = malloc((size_t)H * HD * 4);
    get(d_out, ogot, (size_t)H * HD);
    double eo = 0;
    for (int hh = 0; hh < H; hh++) {
        int kvh = hh / (H / KVH);
        float *qh = qgot + (size_t)hh * HD * 2;    // already normed+roped
        float *sc = malloc((size_t)T * 4);
        float mx = -INFINITY;
        for (int t = 0; t < T; t++) {
            const float *kt = kc_ref + ((size_t)t * KVH + kvh) * HD;
            double d = 0;
            for (int i = 0; i < HD; i++) d += (double)qh[i] * kt[i];
            sc[t] = (float)d / sqrtf((float)HD);
            if (sc[t] > mx) mx = sc[t];
        }
        double sum = 0;
        for (int t = 0; t < T; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
        float ref[HD] = {0};
        for (int t = 0; t < T; t++) {
            float p = (float)(sc[t] / sum);
            const float *vt = vc_ref + ((size_t)t * KVH + kvh) * HD;
            for (int i = 0; i < HD; i++) ref[i] += p * vt[i];
        }
        for (int i = 0; i < HD; i++) {
            float gv = qh[HD + i];
            if (gate_type == QW_GATE_SWISH) ref[i] *= gv / (1.0f + expf(-gv));
            else ref[i] *= 1.0f / (1.0f + expf(-gv));
        }
        double e = maxdiff(ref, ogot + (size_t)hh * HD, HD);
        if (e > eo) eo = e;
        free(sc);
    }
    printf("T=%-5d gate=%-7s q=%.2e kcache=%.2e vcache=%.2e out=%.2e  %s\n", T,
           gate_type == QW_GATE_SWISH ? "swish" : "sigmoid", eq, ek, ev, eo,
           (eq < 2e-4 && ek < 3e-3 && ev < 3e-3 && eo < 3e-3) ? "OK" : "FAIL");
    if (!(eq < 2e-4 && ek < 3e-3 && ev < 3e-3 && eo < 3e-3)) fails++;
    free(q); free(k); free(v); free(qw); free(kw);
    free(kc_ref); free(vc_ref); free(q_last); free(kc_got); free(vc_got); free(ogot);
}

int main(void) {
    if (gpu_init()) { fprintf(stderr, "gpu_init: %s\n", gpu_last_error()); return 1; }
    if (gpu_ops_init()) { fprintf(stderr, "gpu_ops_init: %s\n", gpu_last_error()); return 1; }
    srand(7);
    int smax = 4096;
    float *rope = malloc((size_t)smax * NROT * 4);
    for (int t = 0; t < smax; t++)
        for (int i = 0; i < NROT / 2; i++) {
            float th = powf(BASE, -2.0f * i / NROT);
            rope[(size_t)t * NROT + i] = cosf(t * th);
            rope[(size_t)t * NROT + NROT / 2 + i] = sinf(t * th);
        }
    unsigned long long d_rope = alloc_dev((size_t)smax * NROT, rope);
    free(rope);
    unsigned long long dq = alloc_dev((size_t)H * HD * 2, NULL);
    unsigned long long dk = alloc_dev((size_t)KVH * HD, NULL);
    unsigned long long dv = alloc_dev((size_t)KVH * HD, NULL);
    unsigned long long dkc = alloc_f16((size_t)smax * KVH * HD);
    unsigned long long dvc = alloc_f16((size_t)smax * KVH * HD);
    unsigned long long dqw = alloc_dev(HD, NULL), dkw = alloc_dev(HD, NULL);
    unsigned long long d_out = alloc_dev((size_t)H * HD, NULL);
    unsigned long long d_sc = alloc_dev((size_t)8 * smax, NULL);
    unsigned long long d_pos = alloc_dev(1, NULL);

    int lens[] = { 1, 64, 512, 2048 };
    for (size_t i = 0; i < sizeof lens / sizeof lens[0]; i++) {
        run_len(lens[i], d_rope, smax, dq, dk, dv, dkc, dvc, dqw, dkw, d_out, d_sc, d_pos,
                QW_GATE_SIGMOID);
        run_len(lens[i], d_rope, smax, dq, dk, dv, dkc, dvc, dqw, dkw, d_out, d_sc, d_pos,
                QW_GATE_SWISH);
    }

    printf("%s\n", fails ? "FAILURES" : "attention OK");
    return fails ? 1 : 0;
}
