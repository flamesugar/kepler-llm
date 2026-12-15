// launch_plan.h — which (R,W) each weight shape runs with.
//
// One decode GEMV costs ~ (weight bytes / achievable bandwidth), and the
// achievable bandwidth depends on the shape: a tall matrix (256k-row LM head)
// has more blocks than the 2 SM can use, a short one (512 rows) has too few.
// The built-in table is the map that tools/sweep_model measured on this card
// (sm_30, 2 SM, 2 GB) for the shapes Qwen3.5 GGUF files contain
// (KLLM_SWEEP_ALL=1 prints every timing). Each row names the SM it belongs to;
// runtime applies only rows for the card's SM unless KLLM_LAUNCH_PLAN=on.
// Other architectures start with the per-format defaults and can be tuned on
// the actual card by `tools/sweep_model MODEL --write-cache`, which writes
// ~/.cache/kepler/autotune-<gpu>-<driver>-<sm>.json; gpu_apply_launch_plan()
// loads that cache on top of the built-in rows.
// Most shapes peak at the per-format default 4:4; the rows below are the ones
// that measurably do not. Shapes not listed keep the per-format default.
//
// This is a table and not a load-time search on purpose: trying a candidate
// means loading its PTX module, and on this 2 GB card the modules of the big
// shapes do not fit next to the weights (the 256k-row head's kernel alone is
// ~60 MB of code, and the driver then fails later loads with 700). A load-time
// search is only safe for small shapes, which already pick the default.
#ifndef KLLM_LAUNCH_PLAN_H
#define KLLM_LAUNCH_PLAN_H
#include "qfmt.h"

typedef struct {
    int sm;        // exact compute capability (30 = sm_30); 0 = any card
    qfmt_t fmt;
    int M, K;      // padded rows used by the kernel, K as stored
    int R, W;      // rows per warp, warps per block
} LaunchPlan;

static const LaunchPlan kllm_launch_plan[] = {
    // fmt     M        K      R W   why
    { 30, QF_Q6K, 248320, 1024,  4, 4 },   // 12.96 ms; 4:8 is 13.32, 8:4 is 13.48,
                                       // every other shape is 17.0-26.1 ms
    { 30, QF_Q6K,   1024, 3584,  8, 4 },   // 0.201 ms vs 0.205 for 4:4/4:8
    { 30, QF_Q6K,    512, 1024,  8, 2 },   // 0.034 ms, same as 8:4; NVL kernels
                                       // below 8:2 starve the second SM
};

#define KLLM_LAUNCH_PLAN_N ((int)(sizeof kllm_launch_plan / sizeof kllm_launch_plan[0]))

#endif
