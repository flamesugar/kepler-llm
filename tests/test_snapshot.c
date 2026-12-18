// test_snapshot.c — a restored prefix snapshot must be equivalent to having
// prefilled that prefix in this very process.
//
// The snapshot holds the KV rows [0,P), the conv ring and delta-net matrices of
// every recurrent layer, and the token history. Restoring it must produce the
// same next-token distribution as a cold prefill of the same prompt.
//
//   test_snapshot [model.gguf] [H ...]
#include "runtime.h"
#include "chat.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>

static int compare(const float *a, const float *b, int n, double *cos_out) {
    double dot = 0, na = 0, nb = 0;
    int ia = 0, ib = 0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
        if (a[i] > a[ia]) ia = i;
        if (b[i] > b[ib]) ib = i;
    }
    *cos_out = (na > 0 && nb > 0) ? dot / sqrt(na * nb) : 0.0;
    return ia == ib;
}

// 0 = f16, 1 = 8-bit KV, 2 = 4-bit V. A quantised cache is discontinuous:
// a 1e-7 change in the f32 K/V can cross an int8 rounding boundary, so the
// two prefill call layouts (one long call vs two shorter ones) no longer agree
// to the 1e-6 needed by the f16 threshold. The snapshot restore itself (A/B)
// must still be exact for every format.
static int kv_bits(void) {
    const char *k = getenv("KLLM_KV_K"), *v = getenv("KLLM_KV_V");
    int kk = k ? atoi(k) : 1, vv = v ? atoi(v) : 1;  // gpu_model defaults
    if (kk == 0) vv = 0; else if (vv == 0) vv = 1;
    return (kk > 1 || vv > 1) ? 2 : (kk || vv) ? 1 : 0;
}

// rt_restore may be the first GPU call on a serving worker thread after a
// restart; it must bind the device itself instead of relying on a previous
// forward in this thread.
typedef struct { Runtime *rt; const RtSnap *snap; int rc; } FreshRestore;
static void *restore_fresh_thread(void *arg) {
    FreshRestore *a = arg;
    a->rc = rt_restore(a->rt, a->snap);
    return NULL;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    if (access(path, R_OK)) { printf("  SKIP (no model at %s)\n", path); return 0; }

    const char *ce = getenv("KLLM_TEST_CTX");
    int ctx = ce ? atoi(ce) : 1024;
    Runtime *rt = rt_new(path, ctx > 0 ? ctx : 1024);
    if (!rt) { fprintf(stderr, "load failed: %s\n", path); return 1; }

    // The renderer ends the prompt with a generation suffix that the next turn
    // replaces with the reply. rt_stable_prompt_tokens must cut it; if it did
    // not, a snapshot taken there would never match a follow-up request.
    {
        static const ChatMsg msgs[] = {
            { "system", "You are a coding agent." },
            { "user", "Read src/qfmt.c and summarise the repack loop." },
        };
        char text[4096];
        int tl = chat_prompt_mode(msgs, 2, NULL, 0, CHAT_MODE_QWEN, 0, text, sizeof text);
        int cap = rt_n_ctx(rt);
        int *ids = tl > 0 ? malloc(sizeof(int) * (size_t)cap) : NULL;
        int np = ids ? rt_encode(rt, text, ids, cap) : -1;
        if (!ids || np <= 0) {
            free(ids);
            printf("  FAIL stable-prefix tokenize\n"); return 1;
        }
        int st = rt_stable_prompt_tokens(rt, text, ids, np);
        free(ids);

        const char *plain_text = "hello world";
        int *pids = malloc(sizeof(int) * (size_t)cap);
        int pn = pids ? rt_encode(rt, plain_text, pids, cap) : -1;
        int plain = pn > 0 ? rt_stable_prompt_tokens(rt, plain_text, pids, pn) : -1;
        free(pids);
        int ok = st > 0 && st < np && plain == pn;
        printf("  %s stable-prefix tokens=%d/%d no-suffix=%d/%d\n",
               ok ? "PASS" : "FAIL", st, np, plain, pn);
        if (!ok) { rt_free(rt); return 1; }
    }

    const int cpu = !rt_gpu_active(rt);
    int kvb = cpu ? 0 : kv_bits();
    const char *ke = getenv("KLLM_KV_K"), *ve = getenv("KLLM_KV_V");
    int kki = ke ? atoi(ke) : 1, vvi = ve ? atoi(ve) : 1;
    printf("  plan=%s kv=%s\n", cpu ? "cpu" : "gpu",
                       cpu ? "f32" : (kki == 3 && vvi == 3) ? "q6"
                       : kvb == 0 ? "f16" : kvb == 1 ? "q8" : "q4");

    int V = rt_n_vocab(rt);
    float *ref = malloc((size_t)V * 4), *a = malloc((size_t)V * 4);
    float *b = malloc((size_t)V * 4), *d = malloc((size_t)V * 4);
    if (!ref || !a || !b || !d) return 1;

    static const int defH[] = { 24, 80, 200 };
    int H[16], nh = 0;
    for (int i = 2; i < argc && nh < 16; i++) H[nh++] = atoi(argv[i]);
    if (!nh) { for (size_t i = 0; i < sizeof defH / sizeof *defH; i++) H[nh++] = defH[i]; }
    const int T = 17;
    int fails = 0;

    for (int hi = 0; hi < nh; hi++) {
        int h = H[hi];
        static int ids[1024];
        for (int i = 0; i < h + T; i++) ids[i] = 1 + (i * 37) % 500;

        rt_reset(rt);
        if (rt_prefill(rt, ids, h + T)) { fprintf(stderr, "prefill failed\n"); return 1; }
        memcpy(ref, rt_logits(rt), (size_t)V * 4);

        rt_reset(rt);
        if (rt_prefill(rt, ids, h)) { fprintf(stderr, "prefill H failed\n"); return 1; }
        if (rt_lcp(rt, ids, h + T) != h) { printf("  FAIL H=%d lcp\n", h); fails++; }
        RtSnap *snap = rt_snapshot(rt);
        if (!snap) { printf("  FAIL H=%d snapshot\n", h); fails++; continue; }
        if (rt_snapshot_len(snap) != h || rt_snapshot_match(snap, ids, h + T) != h) {
            printf("  FAIL H=%d snapshot metadata\n", h); fails++;
        }
        if (rt_prefill(rt, ids + h, T)) { fprintf(stderr, "prefill T failed\n"); return 1; }
        memcpy(a, rt_logits(rt), (size_t)V * 4);

        rt_reset(rt);
        if (rt_restore(rt, snap) || rt_pos(rt) != h) {
            printf("  FAIL H=%d restore pos=%d\n", h, rt_pos(rt)); fails++;
            rt_snapshot_free(snap); continue;
        }
        if (rt_prefill(rt, ids + h, T)) { fprintf(stderr, "prefill T2 failed\n"); return 1; }
        memcpy(b, rt_logits(rt), (size_t)V * 4);

        double need = (cpu || kvb == 0) ? 0.999999 : 0.9999;

        // Disk round-trip: the file must reproduce the in-memory snapshot.
        char tmp[] = "/tmp/kepler-snap-XXXXXX";
        int tfd = mkstemp(tmp);
        double save_ms = 0, load_ms = 0, disk_cos = 0;
        int disk_ok = 1;
        if (tfd < 0) {
            printf("  SKIP H=%d snapshot temp file\n", h);
            disk_ok = 0;
        } else {
            close(tfd);
            struct timespec s0, s1, s2;
            clock_gettime(CLOCK_MONOTONIC, &s0);
            int sv = rt_snapshot_save(snap, tmp);
            clock_gettime(CLOCK_MONOTONIC, &s1);
            RtSnap *ld = sv == 0 ? rt_snapshot_load(rt, tmp) : NULL;
            clock_gettime(CLOCK_MONOTONIC, &s2);
            save_ms = (s1.tv_sec - s0.tv_sec) * 1e3 + (s1.tv_nsec - s0.tv_nsec) / 1e6;
            load_ms = (s2.tv_sec - s1.tv_sec) * 1e3 + (s2.tv_nsec - s1.tv_nsec) / 1e6;
            disk_ok = sv == 0 && ld && rt_snapshot_len(ld) == h &&
                      rt_snapshot_bytes(ld) == rt_snapshot_bytes(snap);
            if (disk_ok) {
                rt_reset(rt);
                if (rt_restore(rt, ld) || rt_prefill(rt, ids + h, T)) disk_ok = 0;
                else {
                    memcpy(d, rt_logits(rt), (size_t)V * 4);
                    double cd;
                    int td = compare(ref, d, V, &cd);
                    disk_cos = cd;
                    disk_ok = td && cd >= need;
                }
            }
            if (ld) rt_snapshot_free(ld);
            // A flipped payload byte must fail the checksum, not restore.
            if (disk_ok) {
                FILE *cf = fopen(tmp, "r+b");
                if (cf) {
                    if (fseek(cf, -1, SEEK_END) == 0) {
                        int ch = fgetc(cf);
                        if (ch != EOF && fseek(cf, -1, SEEK_END) == 0)
                            fputc(ch ^ 0xff, cf);
                    }
                    fclose(cf);
                }
                RtSnap *bad = rt_snapshot_load(rt, tmp);
                if (bad) { rt_snapshot_free(bad); disk_ok = 0; }
            }
            // A good save must atomically replace the corrupt file and leave
            // no temp behind, so a torn/partial cache can never survive.
            char tpath[sizeof tmp + 32];
            snprintf(tpath, sizeof tpath, "%s.tmp.%ld", tmp, (long)getpid());
            unlink(tmp);   // let rt_snapshot_save create it, not mkstemp
            if (disk_ok && rt_snapshot_save(snap, tmp) != 0) disk_ok = 0;
            struct stat st;
            if (disk_ok && (stat(tmp, &st) != 0 || (st.st_mode & 0777) != 0600))
                disk_ok = 0;
            if (disk_ok) {
                RtSnap *again = rt_snapshot_load(rt, tmp);
                if (!again || rt_snapshot_len(again) != h) disk_ok = 0;
                if (again) rt_snapshot_free(again);
            }
            if (access(tpath, F_OK) == 0) disk_ok = 0;
            unlink(tmp);
            if (!disk_ok) { printf("  FAIL H=%d disk round-trip\n", h); fails++; }
            printf("  disk H=%-4d save=%.1f ms load=%.1f ms (%.2f MB) cos=%.8f\n",
                   h, save_ms, load_ms,
                   (double)rt_snapshot_bytes(snap) / (1024.0 * 1024.0), disk_cos);
        }

        // Restore on a thread that has not issued any forward yet (the
        // server's worker thread after a restart, snapshot loaded from disk).
        if (disk_ok) {
            FreshRestore fa = { rt, snap, -1 };
            pthread_t fth;
            if (pthread_create(&fth, NULL, restore_fresh_thread, &fa) != 0) {
                disk_ok = 0;
            } else {
                pthread_join(fth, NULL);
                if (fa.rc != 0 || rt_pos(rt) != h) disk_ok = 0;
            }
            rt_reset(rt);
            if (disk_ok && (rt_restore(rt, snap) || rt_prefill(rt, ids + h, T)))
                disk_ok = 0;
            if (!disk_ok) { printf("  FAIL H=%d restore on fresh thread\n", h); fails++; }
        }

        double c1, c2, c3;
        int t1 = compare(ref, a, V, &c1);
        int t2 = compare(ref, b, V, &c2);
        int t3 = compare(a, b, V, &c3);
        int ok = t1 && t2 && t3 && c1 >= need && c2 >= need && c3 >= 0.999999;

        // A diverging prompt must not claim the prefix.
        int bad = rt_lcp(rt, ids, h + T);
        if (bad < h) { printf("  FAIL H=%d lcp after restore\n", h); fails++; }
        if (h > 0) {
            int save = ids[h - 1];
            ids[h - 1] = (save + 1) % 500 + 1;
            if (rt_lcp(rt, ids, h + T) != h - 1) { printf("  FAIL H=%d lcp diff\n", h); fails++; }
            ids[h - 1] = save;
        }

        printf("  %s H=%-4d cos ref/A=%.8f ref/B=%.8f A/B=%.8f top=%s\n",
               ok ? "PASS" : "FAIL", h, c1, c2, c3, (t1 && t2 && t3) ? "same" : "differ");
        if (!ok) fails++;
        rt_snapshot_free(snap);
    }

    printf("%d length(s), %d failure(s)\n", nh, fails);
    rt_free(rt);
    return fails ? 1 : 0;
}
