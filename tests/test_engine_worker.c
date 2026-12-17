// test_engine_worker — run a real model through the framed worker protocol.
//
// The worker runs in a forked process (the unit of isolation we are building):
// it loads the model, answers encode/prefill/greedy/feed/piece commands, and
// exits. Only then does the parent load the same model in-process and compare
// the greedy token stream, so both models never compete for the 2 GB card.
#include "engine_rpc.h"
#include "engine_worker.h"
#include "runtime.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static int send_req(int fd, uint16_t type, uint32_t id, const void *p, uint32_t n) {
    char err[256];
    if (erpc_write_frame(fd, type, 0, id, p, n, err, sizeof err)) {
        printf("write %u: %s\n", type, err);
        return -1;
    }
    return 0;
}

static int recv_reply(int fd, uint16_t want, uint32_t id, void **payload,
                      uint32_t *len) {
    ErpcHeader h;
    char err[256];
    int rr = erpc_read_frame(fd, &h, payload, err, sizeof err);
    if (rr != 1) {
        printf("read reply %u: %s\n", want, rr == 0 ? "EOF" : err);
        return -1;
    }
    *len = h.payload_len;
    if (h.request_id != id || h.type != want || !(h.flags & ERPC_F_REPLY)) {
        printf("reply mismatch: got type %u req %u flags %u, wanted %u/%u\n",
               h.type, h.request_id, h.flags, want, id);
        free(*payload);
        *payload = NULL;
        return -1;
    }
    return 0;
}

// Build one frame from a writer; replies are sent through this helper so the
// request bodies stay readable.
static int send_writer(int fd, uint16_t type, uint32_t id, ErpcWriter *w) {
    if (w->err) return -1;
    return send_req(fd, type, id, w->buf, (uint32_t)w->len);
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : getenv("KLLM_TEST_MODEL");
    if (!model || !*model) return 2;
    const int ctx = 512;

    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { perror("socketpair"); return 2; }
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return 2; }
    if (pid == 0) {
        close(sv[0]);
        signal(SIGPIPE, SIG_IGN);
        char err[256];
        int rc = engine_worker_serve(sv[1], err, sizeof err);
        if (rc) fprintf(stderr, "worker: %s\n", err);
        close(sv[1]);
        _exit(rc ? 1 : 0);
    }
    close(sv[1]);
    signal(SIGPIPE, SIG_IGN);
    alarm(300);                         // a stuck worker must not hang make test

    uint32_t req = 1;
    unsigned char buf[4096];
    ErpcWriter w;
    void *payload = NULL;
    uint32_t len = 0;

    // LOAD path, ctx, seed.
    char path[4096];
    if (strlen(model) >= sizeof path) return 2;
    snprintf(path, sizeof path, "%s", model);
    erpc_writer_init(&w, buf, sizeof buf);
    erpc_writer_str(&w, path);
    erpc_writer_u32(&w, (uint32_t)ctx);
    erpc_writer_u64(&w, 12345);
    check(send_writer(sv[0], ERPC_LOAD, req, &w) == 0, "send LOAD");
    int loaded = recv_reply(sv[0], ERPC_LOADED, req++, &payload, &len) == 0;
    check(loaded, "worker loads the model");
    int worker_ctx = 0, worker_vocab = 0;
    if (loaded) {
        ErpcReader r;
        erpc_reader_init(&r, payload, len);
        worker_ctx = (int)erpc_reader_u32(&r);
        worker_vocab = (int)erpc_reader_u32(&r);
        int g4 = (int)erpc_reader_u32(&r);
        char backend[32];
        check(worker_ctx >= ctx && worker_vocab > 0 &&
              erpc_reader_str(&r, backend, sizeof backend) && r.off == r.len,
              "LOADED carries ctx, vocab, gemma4 and backend");
        printf("     worker: ctx %d, vocab %d, gemma4 %d, backend %s\n",
               worker_ctx, worker_vocab, g4, backend);
    }
    free(payload);
    payload = NULL;

    const char *prompt = "The capital of France is";
    int *ids = NULL, nids = 0;
    if (loaded) {
        // ENCODE prompt.
        ErpcWriter ew;
        erpc_writer_init(&ew, buf, sizeof buf);
        erpc_writer_str(&ew, prompt);
        check(send_writer(sv[0], ERPC_ENCODE, req, &ew) == 0, "send ENCODE");
        if (recv_reply(sv[0], ERPC_IDS, req, &payload, &len) == 0) {
            ErpcReader r;
            erpc_reader_init(&r, payload, len);
            int cap = ctx > 0 ? ctx : 1;
            ids = malloc((size_t)cap * sizeof *ids);
            nids = ids ? erpc_reader_tokens(&r, ids, cap) : -1;
            check(nids > 0 && r.off == r.len, "ENCODE returns a token list");
        }
        free(payload);
        payload = NULL;
        req++;
    }

    if (nids > 0) {
        // PREFILL those ids.
        ErpcWriter pw;
        erpc_writer_init(&pw, buf, sizeof buf);
        erpc_writer_tokens(&pw, ids, (uint32_t)nids);
        check(send_writer(sv[0], ERPC_PREFILL, req, &pw) == 0, "send PREFILL");
        check(recv_reply(sv[0], ERPC_OK, req++, &payload, &len) == 0 &&
              len == 0, "PREFILL accepted");
        free(payload);
        payload = NULL;
    }

    enum { GEN = 8 };
    int wtok[GEN], wn = 0;
    for (int i = 0; i < GEN && loaded && nids > 0; i++) {
        // Ask whether the previous token ended the turn; the first iteration
        // has no previous token.
        if (i > 0) {
            ErpcWriter iw;
            erpc_writer_init(&iw, buf, sizeof buf);
            erpc_writer_i32(&iw, (int32_t)wtok[i - 1]);
            if (send_writer(sv[0], ERPC_IS_EOG, req, &iw)) break;
            int eog = 0;
            if (recv_reply(sv[0], ERPC_BOOL, req++, &payload, &len) == 0 && len == 4) {
                ErpcReader r;
                erpc_reader_init(&r, payload, len);
                eog = (int)erpc_reader_u32(&r);
            }
            free(payload);
            payload = NULL;
            if (eog) break;
        }
        check(send_req(sv[0], ERPC_GREEDY, req, NULL, 0) == 0, "send GREEDY");
        int tok = -1;
        if (recv_reply(sv[0], ERPC_TOKEN, req++, &payload, &len) == 0 && len == 4) {
            ErpcReader r;
            erpc_reader_init(&r, payload, len);
            tok = (int)erpc_reader_u32(&r);
        }
        free(payload);
        payload = NULL;
        if (tok < 0) break;
        wtok[wn++] = tok;

        ErpcWriter fw;
        erpc_writer_init(&fw, buf, sizeof buf);
        erpc_writer_i32(&fw, tok);
        if (send_writer(sv[0], ERPC_FEED, req++, &fw)) break;
        if (recv_reply(sv[0], ERPC_OK, req - 1, &payload, &len)) break;
        free(payload);
        payload = NULL;
    }
    check(wn == GEN, "worker generated the requested token count");
    if (wn > 0) {
        // PIECE for the first generated token.
        ErpcWriter pw;
        erpc_writer_init(&pw, buf, sizeof buf);
        erpc_writer_i32(&pw, (int32_t)wtok[0]);
        check(send_writer(sv[0], ERPC_PIECE, req, &pw) == 0, "send PIECE");
        if (recv_reply(sv[0], ERPC_TEXT, req++, &payload, &len) == 0) {
            check(len > 0, "PIECE returns bytes");
            printf("     first piece: %.*s\n", (int)len, (const char *)payload);
        }
        free(payload);
        payload = NULL;
    }

    // POS reflects prompt plus fed tokens.
    check(send_req(sv[0], ERPC_POS, req, NULL, 0) == 0, "send POS");
    if (recv_reply(sv[0], ERPC_STATUS, req++, &payload, &len) == 0 && len == 8) {
        ErpcReader r;
        erpc_reader_init(&r, payload, len);
        int pos = (int)erpc_reader_u32(&r);
        int nctx = (int)erpc_reader_u32(&r);
        check(pos == nids + wn && nctx == worker_ctx, "POS tracks the session");
    }
    free(payload);
    payload = NULL;

    check(send_req(sv[0], ERPC_FREE, req++, NULL, 0) == 0, "send FREE");
    check(recv_reply(sv[0], ERPC_FREED, req - 1, &payload, &len) == 0,
          "worker frees the model");
    free(payload);
    close(sv[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    check(WIFEXITED(st) && WEXITSTATUS(st) == 0, "worker process exits cleanly");

    // Now load the same model in-process and reproduce the token stream. The
    // worker is gone, so this does not double the VRAM requirement.
    if (loaded && nids > 0 && wn == GEN) {
        Runtime *ref = rt_new(model, ctx);
        check(ref != NULL, "reference runtime loads");
        if (ref) {
            rt_seed(ref, 12345);
            int cap = ctx;
            int *rids = malloc((size_t)cap * sizeof *rids);
            int rn = rids ? rt_encode(ref, prompt, rids, cap) : -1;
            check(rn == nids && rt_prefill(ref, rids, rn) == 0,
                  "reference tokenizes and prefills identically");
            int rtok[GEN], rn_gen = 0;
            for (int i = 0; i < GEN; i++) {
                int tok = rt_greedy(ref);
                if (tok < 0) break;
                rtok[rn_gen++] = tok;
                if (rt_feed(ref, tok)) break;
            }
            int same = rn_gen == wn;
            for (int i = 0; same && i < wn; i++) same = rtok[i] == wtok[i];
            check(same, "worker greedy stream matches in-process tokens");
            free(rids);
            rt_free(ref);
        }
    }

    free(ids);
    printf(fails ? "test_engine_worker: %d FAILED\n" : "test_engine_worker: all checks passed\n", fails);
    return fails ? 1 : 0;
}
