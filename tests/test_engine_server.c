// test_engine_server — concurrent clients through the worker-pool front.
//
// Two clients connect at the same time, each gets its own session, both run
// prefill+generation in parallel across the worker pool and must produce the
// same deterministic token stream. A third client checks that model/session
// commands are refused, that streaming with cancellation works through the
// router, and that the server shuts down cleanly.
#include "engine_client.h"
#include "engine_server.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

typedef struct {
    const char        *path;
    pthread_barrier_t *barrier;
    int                ok;
    int                ntok;
    int                tok[8];
    char               err[256];
} Worker;

static int collect_cb(int tok, void *ud) {
    Worker *w = ud;
    if (w->ntok < (int)(sizeof w->tok / sizeof w->tok[0]))
        w->tok[w->ntok] = tok;
    w->ntok++;
    return 0;
}

static void *client_main(void *arg) {
    Worker *w = arg;
    EngineClient *c = engine_client_connect(w->path, 5000, w->err, sizeof w->err);
    if (!c) return NULL;
    pthread_barrier_wait(w->barrier);

    int *ids = NULL, nids = 0;
    if (engine_client_encode(c, "The capital of France is", &ids, &nids,
                             w->err, sizeof w->err) ||
        engine_client_prefill(c, ids, nids, w->err, sizeof w->err)) {
        free(ids);
        engine_client_close(c);
        return NULL;
    }
    free(ids);
    SampleParams sp;
    sp_defaults(&sp);
    sp.temp = 0.0f;
    int gen = -1, cancelled = -1;
    if (engine_client_generate(c, &sp, 4, 0, collect_cb, w, &gen, &cancelled,
                               w->err, sizeof w->err) == 0 &&
        gen == 4 && cancelled == 0 && w->ntok == 4)
        w->ok = 1;
    engine_client_close(c);
    return NULL;
}

typedef struct { int n, cancel_at; } CancelCtx;

static int cancel_cb(int tok, void *ud) {
    (void)tok;
    CancelCtx *cx = ud;
    cx->n++;
    return cx->n - 1 == cx->cancel_at;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : getenv("KLLM_TEST_MODEL");
    const char *worker = argc > 2 ? argv[2] : "tools/engine_worker";
    if (!model || !*model) return 2;

    char path[256];
    snprintf(path, sizeof path, "/tmp/kllm_server_%ld.sock", (long)getpid());
    int nrep = 2;
    const char *er = getenv("KLLM_TEST_REPLICAS");
    if (er && *er) nrep = atoi(er);

    EngineServerConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.worker_exe = worker;
    cfg.model_path = model;
    cfg.socket_path = path;
    cfg.n_workers = nrep;
    cfg.max_sessions_per_worker = 4;
    cfg.n_ctx = 256;
    cfg.seed = 123;
    cfg.ready_timeout_ms = 20000;
    cfg.spread_devices = 1;

    char err[512];
    err[0] = 0;
    EngineServer *srv = engine_server_start(&cfg, err, sizeof err);
    if (!srv && cfg.n_workers > 1) {
        printf("note: %d workers failed (%s); retrying with 1 worker\n",
               cfg.n_workers, err);
        cfg.n_workers = 1;
        nrep = 1;
        srv = engine_server_start(&cfg, err, sizeof err);
    }
    check(srv != NULL, "start the engine server");
    if (!srv) { printf("start failed: %s\n", err); return 1; }
    printf("     workers: %d, socket %s\n", engine_server_worker_count(srv),
           engine_server_socket_path(srv));

    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, 2);
    Worker ws[2];
    memset(ws, 0, sizeof ws);
    pthread_t th[2];
    int made = 0;
    for (int i = 0; i < 2; i++) {
        ws[i].path = path;
        ws[i].barrier = &bar;
        if (pthread_create(&th[i], NULL, client_main, &ws[i]) == 0) made++;
        else check(0, "start client thread");
    }
    for (int i = 0; i < made; i++) pthread_join(th[i], NULL);
    pthread_barrier_destroy(&bar);

    check(ws[0].ok && ws[1].ok, "two concurrent clients complete on the server");
    check(ws[0].ntok == 4 && ws[1].ntok == 4 &&
          !memcmp(ws[0].tok, ws[1].tok, 4 * sizeof(int)),
          "concurrent sessions produce identical deterministic tokens");
    check(engine_server_peak_sessions(srv) >= 2,
          "server held two active sessions at once");
    if (nrep >= 2) {
        unsigned used = engine_server_workers_used(srv);
        check(used == 3u, "both workers served sessions");
    }
    check(engine_server_requests(srv) >= 6, "requests were routed and counted");

    // Sequential client: ownership commands are refused, normal inference and
    // cancellation work through the router.
    EngineClient *c = engine_client_connect(path, 5000, err, sizeof err);
    check(c != NULL, "third client connects");
    if (c) {
        EcLoaded info;
        char e2[256];
        e2[0] = 0;
        check(engine_client_load(c, model, 64, 1, &info, e2, sizeof e2) == -1 &&
              strstr(e2, "managed by the server") != NULL,
              "LOAD is refused by the server");
        int sid = -1, ctx = -1;
        e2[0] = 0;
        check(engine_client_session_new(c, 0, 1, &sid, &ctx, e2, sizeof e2) == -1 &&
              strstr(e2, "managed by the server") != NULL,
              "SESSION_NEW is refused by the server");
        check(engine_client_ping(c, e2, sizeof e2) == 0, "PING works");

        int *ids = NULL, nids = 0;
        check(engine_client_encode(c, "2 + 2 =", &ids, &nids, e2, sizeof e2) == 0 &&
              nids > 0 && engine_client_prefill(c, ids, nids, e2, sizeof e2) == 0,
              "prefill through the server");
        free(ids);
        int pos = -1;
        check(engine_client_pos(c, &pos, NULL, e2, sizeof e2) == 0 && pos == nids,
              "POS reflects the prefill");
        int tok = -1;
        check(engine_client_greedy(c, &tok, e2, sizeof e2) == 0 && tok >= 0,
              "GREEDY through the server");

        check(engine_client_park(c, "third", e2, sizeof e2) == 0,
              "PARK through the server");
        int back = -1;
        check(engine_client_resume(c, "third", &back, NULL, e2, sizeof e2) == 0 &&
              back == nids, "RESUME through the server");

        SampleParams sp;
        sp_defaults(&sp);
        sp.temp = 0.0f;
        CancelCtx cx = { .n = 0, .cancel_at = 1 };
        int nlong = -1, clong = -1;
        check(engine_client_generate(c, &sp, 64, 0, cancel_cb, &cx,
                                     &nlong, &clong, e2, sizeof e2) == 0 &&
              clong == 1 && nlong >= 2 && nlong < 64,
              "CANCEL stops a long GENERATE through the server");
        engine_client_close(c);
    }

    // Wait for the server to observe the disconnect and free the session.
    int waited = 0;
    while (engine_server_active_sessions(srv) > 0 && waited < 200) {
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 10 * 1000 * 1000 };
        nanosleep(&ts, NULL);
        waited++;
    }
    check(engine_server_active_sessions(srv) == 0,
          "sessions are released when clients disconnect");

    check(engine_server_stop(srv) == 0, "server stops cleanly");
    printf(fails ? "test_engine_server: %d FAILED\n"
                 : "test_engine_server: all checks passed\n", fails);
    return fails ? 1 : 0;
}
