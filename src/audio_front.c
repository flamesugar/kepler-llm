// audio_front.c — see include/audio_front.h.
#include "audio_front.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void fbank_defaults(FbankParams *p) {
    p->rate = 16000;
    p->n_mel = 80;
    p->frame_ms = 25;
    p->hop_ms = 10;
    p->fmin = 0;
    p->fmax = 0;
    p->htk = 1;
}

static double hz_to_mel(double f, int htk) {
    if (htk) return 2595.0 * log10(1.0 + f / 700.0);
    // Slaney: linear below 1 kHz, log above.
    const double f_sp = 200.0 / 3.0;
    if (f < 1000.0) return f / f_sp;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = log(6.4) / 27.0;
    return min_log_mel + log(f / min_log_hz) / logstep;
}

static double mel_to_hz(double m, int htk) {
    if (htk) return 700.0 * (pow(10.0, m / 2595.0) - 1.0);
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = log(6.4) / 27.0;
    if (m < min_log_mel) return m * f_sp;
    return min_log_hz * exp(logstep * (m - min_log_mel));
}

// In-place iterative radix-2 FFT. `re`/`im` have n elements, n a power of two.
static void fft(double *re, double *im, int n) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = -2.0 * M_PI / len;
        double wr = cos(ang), wi = sin(ang);
        for (int i = 0; i < n; i += len) {
            double cr = 1.0, ci = 0.0;
            for (int k = 0; k < len / 2; k++) {
                int a = i + k, b = a + len / 2;
                double xr = re[b] * cr - im[b] * ci;
                double xi = re[b] * ci + im[b] * cr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr;        im[a] += xi;
                double nr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = nr;
            }
        }
    }
}

int audio_fbank(const short *pcm, int n, const FbankParams *p,
                float **out, int *frames_out) {
    if (!pcm || n <= 0 || !out || !frames_out) return -1;
    FbankParams d;
    if (!p) { fbank_defaults(&d); p = &d; }
    int rate = p->rate > 0 ? p->rate : 16000;
    int n_mel = p->n_mel > 0 ? p->n_mel : 80;
    int frame = rate * (p->frame_ms > 0 ? p->frame_ms : 25) / 1000;
    int hop = rate * (p->hop_ms > 0 ? p->hop_ms : 10) / 1000;
    if (frame < 2 || hop < 1 || n_mel > 256) return -1;
    if (n < frame) { *out = NULL; *frames_out = 0; return 0; }

    int n_fft = 1;
    while (n_fft < frame) n_fft <<= 1;
    int frames = (n - frame) / hop + 1;
    float *feat = malloc(sizeof(float) * (size_t)frames * (size_t)n_mel);
    double *re = malloc(sizeof(double) * (size_t)n_fft);
    double *im = malloc(sizeof(double) * (size_t)n_fft);
    double *win = malloc(sizeof(double) * (size_t)frame);
    double *freq = malloc(sizeof(double) * (size_t)n_fft);
    double *edge = malloc(sizeof(double) * (size_t)(n_mel + 2));
    int *lo = malloc(sizeof(int) * (size_t)n_mel);
    int *hi = malloc(sizeof(int) * (size_t)n_mel);
    if (!feat || !re || !im || !win || !freq || !edge || !lo || !hi) {
        free(feat); free(re); free(im); free(win); free(freq); free(edge);
        free(lo); free(hi);
        return -1;
    }

    // Periodic Hann window, zero-padded to n_fft.
    for (int i = 0; i < frame; i++)
        win[i] = 0.5 - 0.5 * cos(2.0 * M_PI * i / frame);
    for (int k = 0; k < n_fft; k++)
        freq[k] = (double)k * rate / n_fft;

    int half = n_fft / 2;
    double fmax = p->fmax > 0 ? p->fmax : rate / 2.0;
    double mel_lo = hz_to_mel(p->fmin, p->htk);
    double mel_hi = hz_to_mel(fmax, p->htk);
    for (int m = 0; m < n_mel + 2; m++) {
        double mel = mel_lo + (mel_hi - mel_lo) * m / (n_mel + 1);
        edge[m] = mel_to_hz(mel, p->htk);
    }
    for (int m = 0; m < n_mel; m++) {
        // FFT bins whose center frequency falls between the triangle edges.
        int a = 0, b = 0;
        while (a < half && freq[a] < edge[m]) a++;
        while (b < half && freq[b] < edge[m + 2]) b++;
        lo[m] = a;
        hi[m] = b;
    }

    for (int t = 0; t < frames; t++) {
        const short *src = pcm + (size_t)t * hop;
        for (int k = 0; k < n_fft; k++) {
            double x = k < frame ? src[k] * win[k] : 0.0;
            re[k] = x;
            im[k] = 0.0;
        }
        fft(re, im, n_fft);
        float *row = feat + (size_t)t * n_mel;
        for (int m = 0; m < n_mel; m++) {
            double f0 = edge[m], f1 = edge[m + 1], f2 = edge[m + 2];
            double e = 0.0;
            for (int k = lo[m]; k < hi[m] && k <= half; k++) {
                double f = freq[k];
                double w = 0.0;
                if (f >= f0 && f <= f1 && f1 > f0) w = (f - f0) / (f1 - f0);
                else if (f > f1 && f <= f2 && f2 > f1) w = (f2 - f) / (f2 - f1);
                if (w > 0.0) e += w * (re[k] * re[k] + im[k] * im[k]);
            }
            row[m] = (float)log(e > 1e-10 ? e : 1e-10);
        }
    }

    free(re); free(im); free(win); free(freq); free(edge); free(lo); free(hi);
    *out = feat;
    *frames_out = frames;
    return 0;
}
