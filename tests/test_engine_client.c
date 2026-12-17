// test_engine_client — synchronous client against a worker over a socketpair.
//
// Covers the request/reply wrapper, server error passthrough, the snapshot
// save/load commands, and that restoring a snapshot reproduces the exact next
// greedy tokens from the prefill point.
#include "engine_client.h"
#include "engine_worker.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

static int fails;

typedef struct {
    int toks[128];
    int n;
    int cancel_at;      // index (0-based) at which the callback asks to cancel, -1 = never
} GenCtx;

static int gen_cb(int tok, void *ud) {
    GenCtx *g = ud;
    if (g->n < (int)(sizeof g->toks / sizeof g->toks[0])) g->toks[g->n] = tok;
    g->n++;
    return g->cancel_at >= 0 && g->n - 1 == g->cancel_at;
}

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : getenv("KLLM_TEST_MODEL");
    if (!model || !*model) return 2;

    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { perror("socketpair"); return 2; }
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return 2; }
    if (pid == 0) {
        close(sv[0]);
        signal(SIGPIPE, SIG_IGN);
        char werr[256];
        int rc = engine_worker_serve(sv[1], werr, sizeof werr);
        if (rc) fprintf(stderr, "worker: %s\n", werr);
        close(sv[1]);
        _exit(rc ? 1 : 0);
    }
    close(sv[1]);
    signal(SIGPIPE, SIG_IGN);
    alarm(300);

    EngineClient *c = engine_client_new(sv[0]);
    check(c != NULL && engine_client_fd(c) == sv[0], "client adopts the stream");
    char err[512];
    err[0] = 0;

    check(engine_client_ping(c, err, sizeof err) == 0, "PING succeeds");

    int tok = -1;
    check(engine_client_greedy(c, &tok, err, sizeof err) == -1 &&
          strstr(err, "no model") != NULL,
          "GREEDY before LOAD reports a server error");

    EcLoaded info;
    const int ctx = 512;
    check(engine_client_load(c, model, ctx, 12345, &info, err, sizeof err) == 0,
          "LOAD succeeds");
    check(info.n_ctx >= ctx && info.n_vocab > 0 && info.backend[0] != 0,
          "LOADED info is populated");
    printf("     client: ctx %d, vocab %d, backend %s\n",
           info.n_ctx, info.n_vocab, info.backend);

    const char *prompt = "The capital of France is";
    int *ids = NULL, nids = 0;
    check(engine_client_encode(c, prompt, &ids, &nids, err, sizeof err) == 0 &&
          nids > 0, "ENCODE returns ids");
    check(engine_client_prefill(c, ids, nids, err, sizeof err) == 0,
          "PREFILL succeeds");

    int pos = -1, nctx = -1;
    check(engine_client_pos(c, &pos, &nctx, err, sizeof err) == 0 &&
          pos == nids && nctx == info.n_ctx, "POS reflects prefill");
    check(engine_client_park(c, "prompt", err, sizeof err) == 0,
          "PARK the rendered prompt prefix");

    int t0 = -1;
    check(engine_client_greedy(c, &t0, err, sizeof err) == 0 && t0 >= 0,
          "GREEDY at the prompt yields a token");

    SampleParams sp;
    sp_defaults(&sp);
    sp.temp = 0.0f;
    int ts = -1;
    check(engine_client_sample(c, &sp, &ts, err, sizeof err) == 0 && ts == t0,
          "SAMPLE with temp=0 matches GREEDY");

    char piece[256];
    int plen = engine_client_piece(c, t0, piece, sizeof piece, err, sizeof err);
    check(plen > 0 && piece[0] != 0, "PIECE returns text for the token");
    printf("     first piece: %s\n", piece);

    int is_eog = -1;
    check(engine_client_is_eog(c, t0, &is_eog, err, sizeof err) == 0 &&
          (is_eog == 0 || is_eog == 1), "IS_EOG returns a boolean");

    // Snapshot the state after the prompt, advance, then restore and check
    // that the same deterministic tokens come out again.
    char snap[256];
    snprintf(snap, sizeof snap, "/tmp/kllm_snap_%ld_XXXXXX", (long)getpid());
    int sfd = mkstemp(snap);
    if (sfd >= 0) { close(sfd); unlink(snap); }
    check(sfd >= 0, "create snapshot path");
    check(engine_client_snapshot_save(c, snap, err, sizeof err) == 0,
          "SNAP_SAVE succeeds");

    check(engine_client_feed(c, t0, err, sizeof err) == 0, "FEED succeeds");
    int t1 = -1;
    check(engine_client_greedy(c, &t1, err, sizeof err) == 0 && t1 >= 0,
          "GREEDY after FEED yields a token");
    check(engine_client_pos(c, &pos, NULL, err, sizeof err) == 0 &&
          pos == nids + 1, "POS advanced after FEED");

    int restored = -1;
    check(engine_client_snapshot_load(c, snap, &restored, err, sizeof err) == 0 &&
          restored == nids, "SNAP_LOAD restores the saved position");
    check(engine_client_pos(c, &pos, NULL, err, sizeof err) == 0 && pos == nids,
          "POS matches snapshot after restore");

    int r0 = -1, r1 = -1;
    check(engine_client_greedy(c, &r0, err, sizeof err) == 0 && r0 == t0,
          "restored state reproduces the first token");
    check(engine_client_feed(c, r0, err, sizeof err) == 0 &&
          engine_client_greedy(c, &r1, err, sizeof err) == 0 && r1 == t1,
          "restored state reproduces the continuation");

    // A failed load leaves the live session untouched.
    check(engine_client_snapshot_load(c, "/nonexistent/kllm-snapshot",
                                      &restored, err, sizeof err) == -1 &&
          err[0] != 0, "SNAP_LOAD of a missing file reports an error");
    check(engine_client_pos(c, &pos, NULL, err, sizeof err) == 0 &&
          pos == nids + 1, "failed SNAP_LOAD leaves the session intact");

    // GENERATE streams tokens and feeds them; the same state restored from a
    // snapshot yields the identical sequence through the manual loop.
    char snap2[256];
    snprintf(snap2, sizeof snap2, "/tmp/kllm_snap2_%ld_XXXXXX", (long)getpid());
    int sfd2 = mkstemp(snap2);
    if (sfd2 >= 0) { close(sfd2); unlink(snap2); }
    check(sfd2 >= 0, "create second snapshot path");
    check(engine_client_snapshot_save(c, snap2, err, sizeof err) == 0,
          "SNAP_SAVE before GENERATE succeeds");
    SampleParams gp;
    sp_defaults(&gp);
    gp.temp = 0.0f;
    GenCtx g;
    memset(&g, 0, sizeof g);
    g.cancel_at = -1;
    int ng = -1, was_cancelled = -1;
    check(engine_client_generate(c, &gp, 4, 0, gen_cb, &g,
                                 &ng, &was_cancelled, err, sizeof err) == 0 &&
          was_cancelled == 0 && ng == 4 && g.n == 4,
          "GENERATE streams the requested tokens");
    check(engine_client_pos(c, &pos, NULL, err, sizeof err) == 0 &&
          pos == nids + 1 + ng, "GENERATE feeds emitted tokens into history");

    check(engine_client_snapshot_load(c, snap2, &restored, err, sizeof err) == 0 &&
          restored == nids + 1, "SNAP_LOAD restores the pre-GENERATE state");
    int manual_ok = 1;
    for (int i = 0; i < g.n; i++) {
        int mt = -1;
        if (engine_client_greedy(c, &mt, err, sizeof err) || mt != g.toks[i]) {
            manual_ok = 0;
            break;
        }
        if (engine_client_feed(c, mt, err, sizeof err)) { manual_ok = 0; break; }
    }
    check(manual_ok, "manual greedy loop matches the GENERATE stream");

    check(engine_client_snapshot_load(c, snap2, &restored, err, sizeof err) == 0,
          "SNAP_LOAD before the cancellation test succeeds");
    GenCtx gc;
    memset(&gc, 0, sizeof gc);
    gc.cancel_at = 1;
    int ncancel = -1, wcancel = -1;
    check(engine_client_generate(c, &gp, 64, 0, gen_cb, &gc,
                                 &ncancel, &wcancel, err, sizeof err) == 0 &&
          wcancel == 1 && ncancel >= 2 && ncancel < 64 && gc.n == ncancel,
          "CANCEL ends a long GENERATE stream early");
    check(engine_client_pos(c, &pos, NULL, err, sizeof err) == 0 &&
          pos == nids + 1 + ncancel,
          "cancelled GENERATE leaves history at the emitted prefix");

    // A second session on the same model starts empty and shares weights.
    int baseline = -1, pos1 = -1;
    check(engine_client_greedy(c, &baseline, err, sizeof err) == 0 &&
          baseline >= 0 && engine_client_pos(c, &pos1, NULL, err, sizeof err) == 0 &&
          pos1 == nids + 1 + ncancel, "baseline next token in the first session");
    int sid2 = -1, ctx2 = -1;
    check(engine_client_session_new(c, 0, 99, &sid2, &ctx2,
                                    err, sizeof err) == 0 &&
          sid2 == 2 && ctx2 == info.n_ctx,
          "SESSION_NEW creates a second session");
    int p2 = -1;
    check(engine_client_session_use(c, sid2, &p2, NULL, err, sizeof err) == 0 &&
          p2 == 0, "new session starts at position 0");
    int *q = NULL, qn = 0;
    check(engine_client_encode(c, "1 + 1 =", &q, &qn, err, sizeof err) == 0 &&
          qn > 0 && engine_client_prefill(c, q, qn, err, sizeof err) == 0,
          "prefill the second session");
    int qtok = -1;
    check(engine_client_greedy(c, &qtok, err, sizeof err) == 0 && qtok >= 0,
          "second session samples independently");
    check(engine_client_session_use(c, 1, &p2, NULL, err, sizeof err) == 0 &&
          p2 == pos1,
          "switching back restores the first session's position");
    int again = -1;
    check(engine_client_greedy(c, &again, err, sizeof err) == 0 && again == baseline,
          "first session state is untouched by the second");
    check(engine_client_session_free(c, sid2, err, sizeof err) == 0 &&
          engine_client_session_use(c, sid2, &p2, NULL, err, sizeof err) == -1,
          "SESSION_FREE drops the second session");

    // PARK keeps a snapshot in RAM. RESUME in the same session rewinds, and a
    // fresh session on the same model continues from the parked prefix.
    int park_ok = -1;
    check(engine_client_resume(c, "missing", &park_ok, NULL, err, sizeof err) == -1 &&
          strstr(err, "no such parked") != NULL, "RESUME of an unknown name fails");
    check(engine_client_park(c, "after-prompt", err, sizeof err) == 0,
          "PARK stores the current state in RAM");
    check(engine_client_feed(c, baseline, err, sizeof err) == 0,
          "advance the first session after parking");
    int resumed = -1;
    check(engine_client_resume(c, "after-prompt", &resumed, NULL,
                               err, sizeof err) == 0 && resumed == pos1,
          "RESUME rewinds to the parked position");
    int again2 = -1;
    check(engine_client_greedy(c, &again2, err, sizeof err) == 0 &&
          again2 == baseline, "RESUME reproduces the next token");
    int sid3 = -1, ctx3 = -1, p3 = -1;
    check(engine_client_session_new(c, 0, 5, &sid3, &ctx3, err, sizeof err) == 0 &&
          engine_client_session_use(c, sid3, &p3, NULL, err, sizeof err) == 0 &&
          p3 == 0, "third session starts empty");
    check(engine_client_resume(c, "after-prompt", &p3, NULL, err, sizeof err) == 0 &&
          p3 == pos1, "another session resumes the parked prefix");
    int again3 = -1;
    check(engine_client_greedy(c, &again3, err, sizeof err) == 0 &&
          again3 == baseline, "resumed session produces the same next token");
    check(engine_client_park(c, "after-prompt", err, sizeof err) == 0,
          "PARK replaces an existing name");

    // PREFILL_AUTO picks the parked prompt prefix and only computes the tail.
    int *ext = malloc((size_t)(nids + 1) * sizeof *ext);
    int cached = -1, paux = -1, auto_ok = 0;
    if (ext) {
        memcpy(ext, ids, (size_t)nids * sizeof *ext);
        ext[nids] = t0;
        auto_ok = engine_client_prefill_auto(c, ext, nids + 1, &cached, &paux,
                                             err, sizeof err) == 0 &&
                  cached == nids && paux == nids + 1;
    }
    check(auto_ok, "PREFILL_AUTO reuses the parked prefix");
    int next_auto = -1;
    check(engine_client_greedy(c, &next_auto, err, sizeof err) == 0 &&
          next_auto == t1, "auto-prefilled tail matches the manual continuation");
    free(ext);

    // With no parked match and no live prefix, PREFILL_AUTO simply prefills.
    int sid4 = -1, ctx4 = -1, p4 = -1, cached4 = -1;
    int *q4 = NULL, qn4 = 0;
    check(engine_client_session_new(c, 0, 11, &sid4, &ctx4, err, sizeof err) == 0 &&
          engine_client_session_use(c, sid4, &p4, NULL, err, sizeof err) == 0 &&
          engine_client_encode(c, "9 - 4 =", &q4, &qn4, err, sizeof err) == 0 &&
          qn4 > 0 && engine_client_prefill_auto(c, q4, qn4, &cached4, &p4,
                                                err, sizeof err) == 0 &&
          cached4 == 0 && p4 == qn4,
          "PREFILL_AUTO without a match prefills from scratch");
    check(engine_client_session_free(c, sid4, err, sizeof err) == 0,
          "free the auto-prefill test session");
    free(q4);
    check(engine_client_session_free(c, sid3, err, sizeof err) == 0,
          "free the prefix-resume session");
    check(engine_client_session_use(c, 1, &p3, NULL, err, sizeof err) == 0 &&
          p3 == pos1, "first session state is intact after the park tests");

    // RESET puts the session back at zero.
    check(engine_client_reset(c, err, sizeof err) == 0 &&
          engine_client_pos(c, &pos, NULL, err, sizeof err) == 0 && pos == 0,
          "RESET clears the session position");

    check(engine_client_free(c, err, sizeof err) == 0, "FREE succeeds");
    check(engine_client_greedy(c, &tok, err, sizeof err) == -1,
          "GREEDY after FREE reports an error");
    check(engine_client_snapshot_save(c, snap, err, sizeof err) == -1,
          "SNAP_SAVE without a model reports an error");

    engine_client_close(c);
    int st = 0;
    waitpid(pid, &st, 0);
    check(WIFEXITED(st) && WEXITSTATUS(st) == 0, "worker exits cleanly");

    unlink(snap);
    unlink(snap2);
    free(ids);
    free(q);
    printf(fails ? "test_engine_client: %d FAILED\n"
                 : "test_engine_client: all checks passed\n", fails);
    return fails ? 1 : 0;
}
