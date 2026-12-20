// test_vad — native GigaAM VAD contract without loading the 8 MB graph.
//
// The ONNX executor itself is covered by test_onnx_exec; here we pin the
// deterministic half: defaults, argument checks, and the exact hysteresis /
// pause-aware segmenter copied from the onnx-asr reference (thresholds, min
// speech, max speech split, padding and end-of-clip clamping).
#include "vad.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

static void check(int cond, const char *what) {
    printf("%-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static int spans_equal(const VadSpan *s, int n, const int (*want)[2], int wn) {
    if (n != wn) return 0;
    for (int i = 0; i < n; i++)
        if (s[i].start != want[i][0] || s[i].end != want[i][1]) return 0;
    return 1;
}

static int run_seg(const float *probs, int n, int total,
                   const VadOptions *o, const int (*want)[2], int wn) {
    VadSpan *sp = NULL;
    int ns = -1;
    char err[128] = {0};
    if (vad_segment_probs(probs, n, 640, total, o, &sp, &ns,
                          err, sizeof err))
        return 0;
    int ok = spans_equal(sp, ns, want, wn);
    free(sp);
    return ok;
}

int main(void) {
    VadOptions def;
    vad_options_default(&def);
    check(def.threshold == 0.5 && def.neg_threshold == 0.0 &&
          def.min_speech_ms == 250 && def.max_speech_s == 20 &&
          def.min_silence_ms == 100 && def.speech_pad_ms == 30,
          "defaults match the onnx-asr reference");

    // Error paths: bad arguments and a NULL engine.
    float dummy[1] = { 0.0f };
    VadSpan *sp = (VadSpan *)1;
    int ns = 7;
    char err[128] = {0};
    check(vad_segment_probs(dummy, 0, 640, 640, NULL, &sp, &ns, err,
                            sizeof err) == 0 && ns == 0 && sp == NULL,
          "empty probability list yields no spans");
    check(vad_segment_probs(dummy, -1, 640, 640, NULL, &sp, &ns, err,
                            sizeof err) == -1 && sp == NULL && ns == 0,
          "negative frame count is rejected");
    check(vad_segment_probs(dummy, 1, 0, 640, NULL, &sp, &ns, err,
                            sizeof err) == -1,
          "zero step is rejected");
    VadResult r;
    check(vad_detect(NULL, NULL, 0, NULL, &r, err, sizeof err) == -1 &&
          strstr(err, "not ready"), "detect without engine reports not ready");
    check(vad_detect_pcm(NULL, NULL, 0, NULL, &r, err, sizeof err) == 0 &&
          r.spans == NULL && r.nspans == 0,
          "empty clip is a no-op before engine checks");

    // Segmenter fixtures computed from onnx_asr/vad.py:_Segmenter.
    float probs[600];
    // 0.9 for 5 frames (200 ms) < 250 ms min speech: dropped.
    for (int i = 0; i < 5; i++) probs[i] = 0.9f;
    check(run_seg(probs, 5, 5 * 640, NULL, NULL, 0),
          "burst shorter than min speech is dropped");
    // 10 frames (400 ms): accepted and padded? Pad is clamped at clip end.
    for (int i = 0; i < 10; i++) probs[i] = 0.9f;
    { static const int w[][2] = {{0, 6400}};
      check(run_seg(probs, 10, 10 * 640, NULL, w, 1),
            "400 ms burst spans start..end with pad clamped at end"); }
    // 2 quiet frames, 25 speech, 10 quiet: speech starts at 1280, ends at
    // 16640, padded 800..17760.
    memset(probs, 0, sizeof probs);
    for (int i = 2; i < 27; i++) probs[i] = 0.9f;
    { static const int w[][2] = {{800, 17760}};
      check(run_seg(probs, 37, 37 * 640, NULL, w, 1),
            "padded speech span trims leading and trailing silence"); }
    // Hysteresis: 0.3 is below the 0.35 negative threshold, so the pause is
    // long enough to close the first span and start a second one.
    memset(probs, 0, sizeof probs);
    for (int i = 2; i < 27; i++) probs[i] = 0.9f;
    for (int i = 27; i < 37; i++) probs[i] = 0.3f;
    for (int i = 37; i < 62; i++) probs[i] = 0.9f;
    { static const int w[][2] = {{800, 17760}, {23200, 40160}};
      check(run_seg(probs, 82, 82 * 640, NULL, w, 2),
            "hysteresis splits two sentences across a quiet gap"); }
    // Threshold above all probabilities yields no speech.
    for (int i = 0; i < 20; i++) probs[i] = 0.6f;
    { VadOptions o = def; o.threshold = 0.7;
      check(run_seg(probs, 20, 20 * 640, &o, NULL, 0),
            "threshold option suppresses sub-threshold speech"); }
    // No padding keeps the exact unpadded span.
    for (int i = 0; i < 20; i++) probs[i] = 0.9f;
    { VadOptions o = def; o.speech_pad_ms = 0;
      static const int w[][2] = {{0, 12800}};
      check(run_seg(probs, 20, 20 * 640, &o, w, 1),
            "zero padding keeps the raw sample bounds"); }
    // Long continuous speech splits around max_speech_s with pause logic.
    for (int i = 0; i < 510; i++) probs[i] = 0.9f;
    { static const int w[][2] = {{0, 318720}, {318720, 326400}};
      check(run_seg(probs, 510, 510 * 640, NULL, w, 2),
            "20 s continuous speech is split into two spans"); }
    // A 4-frame quiet gap (> 98 ms) is preferred as the split pause.
    memset(probs, 0, sizeof probs);
    for (int i = 0; i < 250; i++) probs[i] = 0.9f;
    for (int i = 250; i < 254; i++) probs[i] = 0.0f;
    for (int i = 254; i < 514; i++) probs[i] = 0.9f;
    { static const int w[][2] = {{0, 160480}, {162080, 328960}};
      check(run_seg(probs, 514, 514 * 640, NULL, w, 2),
            "split prefers the longest internal pause"); }
    // Speech still active at the end is closed at total_samples.
    for (int i = 0; i < 8; i++) probs[i] = 0.9f;
    { static const int w[][2] = {{0, 5120}};
      check(run_seg(probs, 8, 8 * 640, NULL, w, 1),
            "unfinished trailing speech is closed at clip end"); }

    printf(fails ? "test_vad: %d failure(s)\n" : "test_vad: all checks passed\n",
           fails);
    return fails ? 1 : 0;
}
