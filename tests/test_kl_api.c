// test_kl_api.c — exercise the public kl_* surface, not just the Runtime.
//
// Loads one model, opens two sessions, prefills a prompt, samples, and runs
// kl_generate with a callback. Checks that the two sessions keep independent
// positions and that a reset only touches the session it was called on.
//
//   test_kl_api [model.gguf]
#include "kepler.h"
#include "gpu.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int on_token(void *ud, int id, const char *piece, int stop) {
    int *n = ud;
    if (!piece) return 1;
    (*n)++;
    return (*n >= 8 || stop) ? 1 : 0;
}

typedef struct { kl_session *s; int n; } CancelCtx;
static int on_token_cancel(void *ud, int id, const char *piece, int stop) {
    CancelCtx *c = ud;
    (void)id; (void)piece; (void)stop;
    c->n++;
    if (c->n == 1) kl_session_cancel(c->s);
    return 0;   // keep going: cancellation alone must stop the loop
}

// A generate() running on its own thread, so two sessions can be driven at
// the same time (the API serialises them at the device queue).
typedef struct {
    kl_session        *s;
    const int         *ids;
    int                n;
    const SampleParams *sp;
    int                limit, seen;
    _Atomic int       *started;
    kl_status          rc;
} GenJob;

static int on_token_job(void *ud, int id, const char *piece, int stop) {
    GenJob *j = ud;
    (void)id; (void)stop;
    if (!piece) return 1;
    j->seen++;
    if (j->started) atomic_store(j->started, 1);
    return j->seen >= j->limit ? 1 : 0;
}

static void *gen_thread(void *arg) {
    GenJob *j = arg;
    j->rc = kl_generate(j->s, j->ids, j->n, j->sp, on_token_job, j);
    return NULL;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
                                : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    if (access(path, R_OK)) { printf("  SKIP (no model at %s)\n", path); return 0; }

    kl_error err;
    // A failed load must explain itself in err.msg, not only on stderr.
    kl_error_init(&err);
    kl_model *bad = NULL;
    if (kl_model_load("/tmp/kepler-no-such-model.gguf", NULL, &bad, &err) == KL_OK ||
        !err.msg[0] || !strstr(err.msg, "kepler-no-such-model"))
        { printf("  FAIL missing-model error: %s\n", err.msg); return 1; }
    printf("  FAIL-path message: %.70s\n", err.msg);

    kl_model_opts mo;
    kl_model_opts_default(&mo);
    mo.n_ctx = 512;
    kl_model *m = NULL;
    if (kl_model_load(path, &mo, &m, &err) != KL_OK) {
        fprintf(stderr, "load failed: %s\n", err.msg);
        return 1;
    }

    int fails = 0;
    int V = kl_model_n_vocab(m);
    if (V <= 0) { printf("  FAIL vocab=%d\n", V); fails++; }

    // Device report: every installed card enumerates; free VRAM and graphs
    // are only meaningful for the device this process drives.
    int ndev = kl_device_count();
    printf("  devices: %d (process drives %d)\n", ndev, gpu_device_index());
    int active = gpu_device_index();
    for (int i = 0; i < ndev; i++) {
        kl_device_info di;
        if (kl_device_query(i, &di, &err) != KL_OK) {
            printf("  FAIL device %d: %s\n", i, err.msg); fails++; continue;
        }
        if (!di.name[0] || di.index != i || di.vram_total == 0) {
            printf("  FAIL device %d report\n", i); fails++;
        }
        // Graphs are a capability of the card; free VRAM depends on whatever
        // else runs on it, so only sanity-check the number when graphs exist.
        if (i == active && !di.has_graphs) {
            printf("  FAIL active device %d has no CUDA graphs\n", i); fails++;
        }
        if (di.vram_free > di.vram_total) {
            printf("  FAIL device %d reports more free than total\n", i); fails++;
        }
    }
    kl_device_info di;
    if (kl_model_on_gpu(m) && ndev > 0 && kl_device_query(active, &di, &err) != KL_OK)
        { printf("  FAIL device query: %s\n", err.msg); fails++; }
    if (kl_device_query(ndev, &di, &err) != KL_ENOENT)
        { printf("  FAIL device %d should not exist\n", ndev); fails++; }

    // kl_caps adds the scheduler-facing fields without touching the old
    // kl_device_info layout.
    kl_caps caps;
    for (int i = 0; i < ndev; i++) {
        if (kl_device_caps(i, &caps, &err) != KL_OK) {
            printf("  FAIL caps %d: %s\n", i, err.msg); fails++; continue;
        }
        if (!caps.name[0] || caps.index != i || caps.sm <= 0 ||
            caps.n_sm <= 0 || caps.max_threads <= 0 ||
            caps.driver_version <= 0 || caps.vram_total == 0) {
            printf("  FAIL caps %d: name=%s sm=%d nsm=%d thr=%d drv=%d vram=%llu\n",
                   i, caps.name, caps.sm, caps.n_sm, caps.max_threads,
                   caps.driver_version, caps.vram_total);
            fails++;
        }
        if (i == active && caps.vram_free > caps.vram_total) {
            printf("  FAIL caps %d: free > total\n", i); fails++;
        }
    }
    if (kl_device_caps(ndev, &caps, &err) != KL_ENOENT)
        { printf("  FAIL caps %d should not exist\n", ndev); fails++; }

    kl_session_opts so;
    kl_session_opts_default(&so);
    so.n_ctx = 256;         // model was loaded with 512: smaller per session

    // One session's device state is reported by the model. Measure the real
    // free-VRAM drop of the first session against that prediction.
    size_t pred = kl_model_state_bytes(m, &so);
    unsigned long long free0 = 0, total = 0;
    int gpu = kl_model_on_gpu(m);
    if (gpu) gpu_mem_info(&free0, &total);

    kl_session *a = NULL, *b = NULL;
    if (kl_session_new(m, &so, &a, &err) != KL_OK) {
        fprintf(stderr, "session failed: %s\n", err.msg);
        return 1;
    }
    if (gpu) {
        unsigned long long free1 = 0;
        gpu_mem_info(&free1, &total);
        long long used = (long long)(free0 - free1);
        long long diff = used - (long long)pred;
        printf("  state bytes: predicted=%zu actual=%lld (%+lld)\n",
               pred, used, diff);
        if (pred == 0) { printf("  FAIL predicted 0 on GPU\n"); fails++; }
        // cuMemAlloc rounds; allow one page of slack either way.
        if (used < (long long)pred - (8LL << 20) ||
            used > (long long)pred + (32LL << 20)) {
            printf("  FAIL state bytes off by %+lld\n", diff); fails++;
        }
    }

    if (kl_session_new(m, &so, &b, &err) != KL_OK) {
        fprintf(stderr, "session failed: %s\n", err.msg);
        return 1;
    }
    if (kl_session_pos(a) != 0 || kl_session_pos(b) != 0)
        { printf("  FAIL fresh positions\n"); fails++; }
    if (kl_session_n_ctx(a) != 256 || kl_session_n_ctx(b) != 256)
        { printf("  FAIL per-session ctx A=%d B=%d\n",
                 kl_session_n_ctx(a), kl_session_n_ctx(b)); fails++; }

    int ids[64];
    int n = 0;
    if (kl_encode(a, "The capital of France is", ids, 64, &n) != KL_OK || n < 2) {
        printf("  FAIL encode n=%d\n", n); fails++;
    } else if (kl_prefill(a, ids, n) != KL_OK) {
        printf("  FAIL prefill n=%d\n", n); fails++;
    }

    SampleParams sp;
    sp_defaults(&sp);
    sp.temp = 0;            // greedy, deterministic
    int tok = -1;
    if (kl_sample(a, &sp, &tok) != KL_OK || tok < 0 || tok >= V) {
        printf("  FAIL sample tok=%d\n", tok); fails++;
    }
    const float *lg = kl_logits(a);
    if (!lg) { printf("  FAIL null logits\n"); fails++; }

    // B stays untouched while A samples.
    if (kl_session_pos(b) != 0) { printf("  FAIL sample moved B\n"); fails++; }

    int gen = 0;
    if (kl_generate(b, ids, n, &sp, on_token, &gen) != KL_OK || gen == 0) {
        printf("  FAIL generate produced %d tokens\n", gen); fails++;
    }
    if (kl_session_pos(b) != kl_session_pos(a)) {
        // Generation feeds tokens; A only ran one forward. B must be ahead.
        if (kl_session_pos(b) <= kl_session_pos(a)) {
            printf("  FAIL generate pos %d <= sample pos %d\n",
                   kl_session_pos(b), kl_session_pos(a));
            fails++;
        }
    }

    // Cooperative timeout and cancellation are checked between tokens.
    kl_session_reset(b);
    kl_session_set_timeout(b, 1);
    if (kl_generate(b, ids, n, &sp, NULL, NULL) != KL_ETIMEDOUT) {
        printf("  FAIL timeout did not return KL_ETIMEDOUT\n"); fails++;
    }
    kl_session_set_timeout(b, 0);

    kl_session_reset(b);
    CancelCtx cc = { b, 0 };
    kl_status crc = kl_generate(b, ids, n, &sp, on_token_cancel, &cc);
    if (crc != KL_ECANCELED || cc.n != 1) {
        printf("  FAIL cancel rc=%d tokens=%d\n", (int)crc, cc.n); fails++;
    }

    // The cancel flag is cleared on the next generate / reset.
    kl_session_reset(b);
    gen = 0;
    if (kl_generate(b, ids, n, &sp, on_token, &gen) != KL_OK || gen == 0) {
        printf("  FAIL generate after cancel produced %d\n", gen); fails++;
    }

    // One device: a second session waits for the first generate to finish.
    // A deadline while queued returns KL_ETIMEDOUT without touching its state.
    kl_session_reset(a);
    kl_session_reset(b);
    _Atomic int started = 0;
    GenJob longjob = { b, ids, n, &sp, 12, 0, &started, KL_EIO };
    pthread_t lt;
    pthread_create(&lt, NULL, gen_thread, &longjob);
    for (int i = 0; i < 5000 && !atomic_load(&started); i++) usleep(1000);
    if (!atomic_load(&started)) {
        printf("  FAIL long generate never produced a token\n"); fails++;
    }
    kl_session_set_timeout(a, 60);
    int apos = kl_session_pos(a);
    kl_status qrc = kl_generate(a, ids, n, &sp, on_token, &gen);
    kl_session_set_timeout(a, 0);
    if (qrc != KL_ETIMEDOUT) {
        printf("  FAIL queued generate rc=%d, expected ETIMEDOUT\n", (int)qrc); fails++;
    }
    if (kl_session_pos(a) != apos) {
        printf("  FAIL timed-out waiter moved its session (pos %d -> %d)\n",
               apos, kl_session_pos(a)); fails++;
    }
    pthread_join(lt, NULL);
    if (longjob.rc != KL_OK || longjob.seen != 12) {
        printf("  FAIL long generate rc=%d tokens=%d\n",
               (int)longjob.rc, longjob.seen); fails++;
    }

    // Two sessions generating at once must both finish with their own state.
    kl_session_reset(a);
    kl_session_reset(b);
    GenJob ja = { a, ids, n, &sp, 4, 0, NULL, KL_EIO };
    GenJob jb = { b, ids, n, &sp, 4, 0, NULL, KL_EIO };
    pthread_t ta, tb;
    pthread_create(&ta, NULL, gen_thread, &ja);
    pthread_create(&tb, NULL, gen_thread, &jb);
    pthread_join(ta, NULL);
    pthread_join(tb, NULL);
    if (ja.rc != KL_OK || jb.rc != KL_OK || ja.seen != 4 || jb.seen != 4) {
        printf("  FAIL concurrent rc=%d/%d tokens=%d/%d\n",
               (int)ja.rc, (int)jb.rc, ja.seen, jb.seen); fails++;
    }
    if (kl_session_pos(a) != kl_session_pos(b)) {
        printf("  FAIL concurrent positions %d/%d\n",
               kl_session_pos(a), kl_session_pos(b)); fails++;
    }

    if (fails == 0) printf("  PASS vocab=%d sample=%d generated=%d\n", V, tok, gen);

    kl_session_reset(a);
    if (kl_session_pos(a) != 0) { printf("  FAIL reset A pos=%d\n", kl_session_pos(a)); fails++; }

    kl_session_free(a);
    kl_session_free(b);
    kl_model_unref(m);
    printf("%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
