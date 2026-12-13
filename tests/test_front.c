// test_front — log-mel features without a model or a microphone.
#include "audio_front.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static int argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

static short *tone(int rate, int n, double hz, double amp) {
    short *p = malloc(sizeof(short) * (size_t)n);
    if (!p) return NULL;
    for (int i = 0; i < n; i++)
        p[i] = (short)(amp * sin(2.0 * M_PI * hz * i / rate));
    return p;
}

int main(void) {
    FbankParams p;
    fbank_defaults(&p);
    const int rate = p.rate;
    const int n = rate;                 // one second

    short *a = tone(rate, n, 440.0, 10000.0);
    short *b = tone(rate, n, 3000.0, 10000.0);
    check(a && b, "tone: alloc");

    float *fa = NULL, *fb = NULL;
    int na = 0, nb = 0;
    check(audio_fbank(a, n, &p, &fa, &na) == 0, "fbank: 440 Hz");
    check(b && audio_fbank(b, n, &p, &fb, &nb) == 0, "fbank: 3000 Hz");
    int expect = (n - rate * 25 / 1000) / (rate * 10 / 1000) + 1;
    check(na == expect && nb == expect, "fbank: frame count");
    check(na > 0 && p.n_mel == 80, "fbank: 80 mel bins");

    int finite = 1;
    for (int i = 0; i < na * p.n_mel; i++) if (!isfinite(fa[i])) finite = 0;
    check(finite, "fbank: all finite");

    // Use a middle frame so the window is full of the tone.
    const float *ra = fa + (size_t)(na / 2) * p.n_mel;
    const float *rb = fb + (size_t)(nb / 2) * p.n_mel;
    int pa = argmax(ra, p.n_mel), pb = argmax(rb, p.n_mel);
    check(pb > pa, "fbank: 3 kHz lands in a higher mel bin");
    check(ra[pa] > ra[0], "fbank: tone beats the DC bin");

    short *sil = calloc((size_t)n, sizeof(short));
    float *fs = NULL;
    int ns = 0;
    check(sil && audio_fbank(sil, n, &p, &fs, &ns) == 0, "fbank: silence");
    int low = 1;
    for (int i = 0; i < ns * p.n_mel; i++) if (fs[i] > -5.0f) low = 0;
    check(low, "fbank: silence stays at the log floor");

    // Two runs over the same PCM must be bit-identical.
    float *fa2 = NULL;
    int na2 = 0;
    check(audio_fbank(a, n, &p, &fa2, &na2) == 0 && na2 == na &&
          !memcmp(fa, fa2, sizeof(float) * (size_t)na * p.n_mel),
          "fbank: deterministic");

    free(a); free(b); free(sil);
    free(fa); free(fb); free(fs); free(fa2);
    printf("\n%s (%d failures)\n", fails ? "audio front: FAILED" : "audio front: passed", fails);
    return fails ? 1 : 0;
}
