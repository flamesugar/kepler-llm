// test_engine_proc — spawn a real worker binary, use it, and stop it.
#include "engine_client.h"
#include "engine_proc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

typedef struct { int n; } Count;

static int count_cb(int tok, void *ud) {
    (void)tok;
    ((Count *)ud)->n++;
    return 0;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : getenv("KLLM_TEST_MODEL");
    const char *worker = argc > 2 ? argv[2] : "tools/engine_worker";
    if (!model || !*model) return 2;

    char err[512];
    err[0] = 0;
    check(engine_proc_spawn("/nonexistent/kllm-worker", 500, err, sizeof err) == NULL &&
          err[0] != 0, "spawn of a missing worker fails with an error");

    EngineProc *p = engine_proc_spawn(worker, 10000, err, sizeof err);
    check(p != NULL && p->client != NULL && p->pid > 0, "spawn a real worker");
    if (!p) { printf("%s\n", err); return 1; }
    EngineClient *c = p->client;

    EcLoaded info;
    check(engine_client_load(c, model, 256, 7, &info, err, sizeof err) == 0,
          "LOAD through the spawned worker");
    int *ids = NULL, nids = 0;
    check(engine_client_encode(c, "2 + 2 =", &ids, &nids, err, sizeof err) == 0 &&
          nids > 0, "ENCODE through the spawned worker");
    check(engine_client_prefill(c, ids, nids, err, sizeof err) == 0,
          "PREFILL through the spawned worker");

    SampleParams sp;
    sp_defaults(&sp);
    sp.temp = 0.0f;
    Count cnt = { 0 };
    int gen = -1, cancelled = -1;
    check(engine_client_generate(c, &sp, 2, 0, count_cb, &cnt,
                                 &gen, &cancelled, err, sizeof err) == 0 &&
          gen == 2 && cnt.n == 2 && cancelled == 0,
          "GENERATE through the spawned worker");
    int pos = -1;
    check(engine_client_pos(c, &pos, NULL, err, sizeof err) == 0 &&
          pos == nids + 2, "session position advanced");

    check(engine_client_free(c, err, sizeof err) == 0, "FREE through the worker");
    check(engine_proc_stop(p, 5000) == 0, "worker exits after the client closes");
    engine_proc_free(p);
    free(ids);

    p = engine_proc_spawn(worker, 10000, err, sizeof err);
    check(p != NULL, "spawn a second worker");
    if (p) {
        check(engine_proc_stop(p, 5000) == 0, "stop an idle worker");
        engine_proc_free(p);
    }

    // A zero park budget turns PARK into a clean, recoverable error.
    setenv("KLLM_SNAP_CACHE_MB", "0", 1);
    p = engine_proc_spawn(worker, 10000, err, sizeof err);
    unsetenv("KLLM_SNAP_CACHE_MB");
    check(p != NULL, "spawn a worker with a zero park budget");
    if (p) {
        EngineClient *c2 = p->client;
        check(engine_client_load(c2, model, 128, 1, &info, err, sizeof err) == 0 &&
              engine_client_encode(c2, "Hello", &ids, &nids, err, sizeof err) == 0 &&
              engine_client_prefill(c2, ids, nids, err, sizeof err) == 0,
              "load and prefill for the park-budget check");
        check(engine_client_park(c2, "x", err, sizeof err) == -1 &&
              strstr(err, "park budget") != NULL,
              "PARK over the budget reports an error");
        int still = -1;
        check(engine_client_pos(c2, &still, NULL, err, sizeof err) == 0 &&
              still == nids, "session stays usable after a refused PARK");
        engine_client_free(c2, err, sizeof err);
        check(engine_proc_stop(p, 5000) == 0, "zero-budget worker stops");
        engine_proc_free(p);
        free(ids);
    }

    printf(fails ? "test_engine_proc: %d FAILED\n"
                 : "test_engine_proc: all checks passed\n", fails);
    return fails ? 1 : 0;
}
