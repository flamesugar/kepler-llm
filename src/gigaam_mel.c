// gigaam_mel.c — see include/gigaam_mel.h.
#include "gigaam_mel.h"
#include "asr_mel_data.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void gigam_mel_free(GigaamMel *g) {
    if (!g) return;
    free(g->matrix);
    for (int k = 0; k < GIGAAM_NFFT; k++) {
        free(g->ct[k]);
        free(g->st[k]);
    }
    memset(g, 0, sizeof *g);
}

static int build_dft(GigaamMel *g, char *err, size_t cap) {
    for (int k = 0; k < GIGAAM_NFFT; k++) {
        g->ct[k] = malloc(sizeof(double) * GIGAAM_NFFT);
        g->st[k] = malloc(sizeof(double) * GIGAAM_NFFT);
        if (!g->ct[k] || !g->st[k]) {
            snprintf(err, cap, "mel: oom dft");
            return -1;
        }
        for (int n = 0; n < GIGAAM_NFFT; n++) {
            double ang = 2.0 * M_PI *
                         ((double)((k * n) % GIGAAM_NFFT)) / GIGAAM_NFFT;
            g->ct[k][n] = cos(ang);
            g->st[k][n] = -sin(ang);
        }
    }
    return 0;
}

int gigam_mel_load_file(GigaamMel *g, const char *path, char *err,
                        size_t cap) {
    if (!g || !path) {
        snprintf(err, cap, "mel: no matrix path");
        return -1;
    }
    gigam_mel_free(g);
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, cap,
                 "mel: cannot open mel matrix %s (run tools/asr_export.py, or "
                 "leave KEPLER_ASR_MEL unset for the built-in matrix)", path);
        return -1;
    }
    size_t want = (size_t)GIGAAM_NBINS * GIGAAM_NMEL;
    g->matrix = malloc(want * sizeof(float));
    if (!g->matrix) {
        fclose(f);
        snprintf(err, cap, "mel: oom");
        return -1;
    }
    if (fread(g->matrix, sizeof(float), want, f) != want) {
        fclose(f);
        gigam_mel_free(g);
        snprintf(err, cap, "mel: mel matrix %s is truncated", path);
        return -1;
    }
    fclose(f);
    if (build_dft(g, err, cap)) {
        gigam_mel_free(g);
        return -1;
    }
    return 0;
}

int gigam_mel_load_builtin(GigaamMel *g, char *err, size_t cap) {
    if (!g) {
        snprintf(err, cap, "mel: null state");
        return -1;
    }
    gigam_mel_free(g);
    size_t want = (size_t)GIGAAM_NBINS * GIGAAM_NMEL;
    g->matrix = calloc(want, sizeof(float));
    if (!g->matrix) {
        snprintf(err, cap, "mel: oom");
        return -1;
    }
    size_t idx = 0;
    for (int m = 0; m < GIGAAM_NMEL; m++) {
        int base = k_asr_mel_base[m];
        int cnt = k_asr_mel_count[m];
        for (int j = 0; j < cnt; j++, idx++) {
            if (idx >= sizeof k_asr_mel_bits / sizeof k_asr_mel_bits[0]) {
                gigam_mel_free(g);
                snprintf(err, cap, "mel: built-in mel table is truncated");
                return -1;
            }
            uint32_t bits = k_asr_mel_bits[idx];
            float f;
            memcpy(&f, &bits, sizeof f);
            int k = base + j;
            if (k >= 0 && k < GIGAAM_NBINS)
                g->matrix[k * GIGAAM_NMEL + m] = f;
        }
    }
    if (build_dft(g, err, cap)) {
        gigam_mel_free(g);
        return -1;
    }
    return 0;
}

float *gigam_mel_features(const GigaamMel *g, const float *pcm, long n,
                          int *T_out) {
    if (T_out) *T_out = 0;
    if (!g || !g->matrix || !pcm || n < GIGAAM_NFFT) return NULL;
    int T = (int)((n - GIGAAM_NFFT) / GIGAAM_HOP + 1);
    float *feat = malloc((size_t)GIGAAM_NMEL * (size_t)T * sizeof(float));
    double *win = malloc(sizeof(double) * GIGAAM_NFFT);
    double *xp = malloc(sizeof(double) * GIGAAM_NFFT);
    if (!feat || !win || !xp) {
        free(feat);
        free(win);
        free(xp);
        return NULL;
    }
    for (int i = 0; i < GIGAAM_NFFT; i++)
        win[i] = 0.5 - 0.5 * cos(2.0 * M_PI * i / GIGAAM_NFFT);
    double power[GIGAAM_NBINS];
    for (int t = 0; t < T; t++) {
        const float *src = pcm + (size_t)t * GIGAAM_HOP;
        for (int i = 0; i < GIGAAM_NFFT; i++) xp[i] = src[i] * win[i];
        for (int k = 0; k < GIGAAM_NBINS; k++) {
            double re = 0, im = 0;
            const double *c = g->ct[k], *s = g->st[k];
            for (int i = 0; i < GIGAAM_NFFT; i++) {
                re += xp[i] * c[i];
                im += xp[i] * s[i];
            }
            power[k] = re * re + im * im;
        }
        for (int m = 0; m < GIGAAM_NMEL; m++) {
            double e = 0;
            for (int k = 0; k < GIGAAM_NBINS; k++)
                e += power[k] * (double)g->matrix[k * GIGAAM_NMEL + m];
            if (e < GIGAAM_FLOOR) e = GIGAAM_FLOOR;
            if (e > GIGAAM_CEIL) e = GIGAAM_CEIL;
            feat[(size_t)m * (size_t)T + (size_t)t] = (float)log(e);
        }
    }
    free(win);
    free(xp);
    if (T_out) *T_out = T;
    return feat;
}
