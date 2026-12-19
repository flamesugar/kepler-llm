// audio_gemma4_mel.c — Gemma 4 audio log-mel frontend (split from
// audio_gemma4.c): HTK mel filterbank, DFT window matrix, chunked framing
// and log-mel spectrogram computation.
#include "audio_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ---- log-mel preprocessing -----------------------------------------------------

static void fill_sin_cos(int n, float *s, float *c) {
    for (int i = 0; i < n; i++) {
        double theta = (2.0 * M_PI * i) / n;
        s[i] = sinf((float)theta);
        c[i] = cosf((float)theta);
    }
}

static double hz_to_mel_htk(double f) { return 2595.0 * log10(1.0 + f / 700.0); }
static double mel_to_hz_htk(double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); }

static float *build_filterbank(int n_mel, int n_fft, int sample_rate) {
    const int n_bins = n_fft / 2 + 1;
    float *fb = calloc((size_t)n_mel * n_bins, sizeof *fb);
    if (!fb) return NULL;
    const double fmin = 0.0, fmax = sample_rate / 2.0;
    const double m_lo = hz_to_mel_htk(fmin), m_hi = hz_to_mel_htk(fmax);
    double *mpts = malloc((size_t)(n_mel + 2) * sizeof *mpts);
    double *hpts = malloc((size_t)(n_mel + 2) * sizeof *hpts);
    if (!mpts || !hpts) { free(mpts); free(hpts); free(fb); return NULL; }
    for (int i = 0; i < n_mel + 2; i++) {
        mpts[i] = m_lo + (m_hi - m_lo) * ((double)i / (n_mel + 1));
        hpts[i] = mel_to_hz_htk(mpts[i]);
    }
    const double bin_step = (double)sample_rate / (double)n_fft;
    for (int m = 0; m < n_mel; m++) {
        const double fl = hpts[m], fc = hpts[m + 1], fr = hpts[m + 2];
        const double dl = fc - fl > 1e-30 ? fc - fl : 1e-30;
        const double dr = fr - fc > 1e-30 ? fr - fc : 1e-30;
        for (int k = 0; k < n_bins; k++) {
            const double f = k * bin_step;
            double w = 0.0;
            if (f >= fl && f <= fc) w = (f - fl) / dl;
            else if (f > fc && f <= fr) w = (fr - f) / dr;
            fb[(size_t)m * n_bins + k] = (float)w;
        }
    }
    free(mpts); free(hpts);
    return fb;
}

int audio_gemma4_preprocess(const AudioEngine *a, const float *samples,
                            size_t n_samples, AudioMelChunk **chunks,
                            int *n_chunks) {
    if (!a || !samples || n_samples == 0 || !chunks || !n_chunks) {
        audio_set_error("empty or invalid audio", NULL);
        return -1;
    }
    const int n_fft = 512, frame_size = 512, hop = 160, window_len = 320;
    const int pad_left = window_len / 2;
    const int n_mel = a->n_mel;
    const int n_bins = n_fft / 2 + 1;
    const size_t chunk_samples = (size_t)30 * 16000;
    const size_t n_ch = (n_samples + chunk_samples - 1) / chunk_samples;
    if (n_ch > 1000000) { audio_set_error("audio too long", NULL); return -1; }

    float *win = calloc(n_fft, sizeof *win);
    float *sv = malloc(n_fft * sizeof *sv), *cv = malloc(n_fft * sizeof *cv);
    float *fb = build_filterbank(n_mel, n_fft, 16000);
    float *dft = malloc((size_t)2 * n_bins * frame_size * sizeof *dft);
    AudioMelChunk *out = calloc(n_ch, sizeof *out);
    if (!win || !sv || !cv || !fb || !dft || !out) {
        free(win); free(sv); free(cv); free(fb); free(dft); free(out);
        audio_set_error("out of memory", NULL);
        return -1;
    }
    for (int i = 0; i < window_len; i++)
        win[i] = 0.5f - 0.5f * cosf((2.0f * (float)M_PI * i) / (float)window_len);
    fill_sin_cos(n_fft, sv, cv);
    // DFT matrix with the window folded in: [2][n_bins][frame_size]
    for (int k = 0; k < n_bins; k++) {
        for (int j = 0; j < frame_size; j++) {
            int q = (j * k) % frame_size;
            dft[(size_t)k * frame_size + j] = win[j] * cv[q];
            dft[(size_t)(k + n_bins) * frame_size + j] = win[j] * sv[q];
        }
    }

    int rc = -1;
    float *mag = malloc((size_t)n_bins * sizeof *mag);
    if (!mag) { audio_set_error("out of memory", NULL); goto cleanup; }
    for (size_t ci = 0; ci < n_ch; ci++) {
        const size_t off = ci * chunk_samples;
        const size_t clen = n_samples - off < chunk_samples ? n_samples - off : chunk_samples;
        const int ci_len = (int)clen;
        const int n_with_left = ci_len + pad_left;
        int pt_frames = (n_with_left - (window_len + 1)) / hop + 1;
        if (pt_frames < 1) pt_frames = 1;
        const int n_padded_needed = (pt_frames - 1) * hop + n_fft;
        int total_pad = n_padded_needed - ci_len;
        if (total_pad < pad_left) total_pad = pad_left;
        const int total_len = total_pad + ci_len;
        if (total_len < n_padded_needed) {
            audio_set_error("internal mel padding error", NULL);
            free(mag);
            goto cleanup;
        }
        float *padded = calloc((size_t)total_len, sizeof *padded);
        if (!padded) { audio_set_error("out of memory", NULL); free(mag); goto cleanup; }
        memcpy(padded + pad_left, samples + off, clen * sizeof *padded);
        const int n_frames = (total_len - frame_size) / hop + 1;
        if (n_frames < pt_frames) {
            free(padded);
            audio_set_error("internal mel frame count error", NULL);
            free(mag);
            goto cleanup;
        }
        float *mel = malloc((size_t)n_mel * (size_t)pt_frames * sizeof *mel);
        if (!mel) {
            free(padded);
            audio_set_error("out of memory", NULL);
            free(mag);
            goto cleanup;
        }
        for (int f = 0; f < pt_frames; f++) {
            const float *seg = padded + (size_t)f * hop;
            for (int k = 0; k < n_bins; k++) {
                const float *cc = dft + (size_t)k * frame_size;
                const float *ss = dft + (size_t)(k + n_bins) * frame_size;
                float re = 0.0f, im = 0.0f;
                for (int j = 0; j < frame_size; j++) {
                    re += cc[j] * seg[j];
                    im += ss[j] * seg[j];
                }
                mag[k] = sqrtf(re * re + im * im);
            }
            for (int m = 0; m < n_mel; m++) {
                const float *fm = fb + (size_t)m * n_bins;
                float sum = 0.0f;
                for (int k = 0; k < n_bins; k++) sum += mag[k] * fm[k];
                if (sum < 0.001f) sum = 0.001f;
                mel[(size_t)m * pt_frames + f] = logf(sum);
            }
        }
        free(padded);
        out[ci].data = mel;
        out[ci].n_frames = pt_frames;
        out[ci].n_mel = n_mel;
    }
    free(mag);
    *chunks = out;
    *n_chunks = (int)n_ch;
    out = NULL;
    rc = 0;

cleanup:
    if (out) {
        for (size_t i = 0; i < n_ch; i++) free(out[i].data);
        free(out);
    }
    free(win); free(sv); free(cv); free(fb); free(dft);
    return rc;
}
