// test_logits.c — run the CPU reference forward on a token sequence produced by
// tools/ref_dump and compare the final logits against libllama.
#include "clocksub.h"
#include "forward.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef struct { int n_tok; int *tok; int n_logits; float *logits; } Ref;

static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec*1000.0 + ts.tv_nsec/1e6; }

static int load_ref(const char *path, Ref *r) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return -1; }
    char line[64];
    memset(r, 0, sizeof *r);
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "TOK", 3)) {
            char *p = line + 3;
            while (*p) {
                while (*p == ' ') p++;
                if (*p < '0' || *p > '9') break;
                r->tok = realloc(r->tok, sizeof(int) * (r->n_tok + 1));
                r->tok[r->n_tok++] = (int)strtol(p, &p, 10);
            }
        } else if (!strncmp(line, "LOGITS", 6)) {
            r->n_logits = atoi(line + 6);
            r->logits = calloc(r->n_logits ? r->n_logits : 1, 4);
            for (int i = 0; i < r->n_logits; i++) {
                int idx; float v;
                if (fscanf(f, "%d %f", &idx, &v) != 2) break;
                r->logits[idx] = v;
            }
            break;
        }
    }
    fclose(f);
    return r->n_tok ? 0 : -1;
}

int main(int argc, char **argv) {
    const char *mpath = argc > 1 ? argv[1] : "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    const char *refp  = argc > 2 ? argv[2] : "/tmp/ref.txt";
    int gen = argc > 3 ? atoi(argv[3]) : 0;
    int use_gpu = argc > 4 && !strcmp(argv[4], "gpu");

    QwModel m;
    double t0 = now_ms();
    if (qw_load(&m, mpath)) return 1;
    fprintf(stderr, "loaded+repacked in %.0f ms  (vocab %d, layers %d)\n", kllm_dt_ms(t0), m.hp.n_vocab, m.hp.n_layer);

    Ref r;
    if (load_ref(refp, &r)) return 1;
    QwState *st = qw_state_new(&m, 1024);
    float *logits = malloc((size_t)m.hp.n_vocab * 4);

    QwGpu *qwg = NULL;
    QwGpuState *qgs = NULL;
    if (use_gpu) {
        if (gpu_init()) { fprintf(stderr, "gpu_init: %s\n", gpu_last_error()); return 1; }
        t0 = now_ms();
        qwg = qw_gpu_new(&m, 1024);
        if (!qwg) { fprintf(stderr, "qw_gpu_new: %s\n", gpu_last_error()); return 1; }
        qgs = qw_gpu_state_new(&m, qwg, 1024);
        if (!qgs) { fprintf(stderr, "qw_gpu_state_new: %s\n", gpu_last_error()); return 1; }
        fprintf(stderr, "weights on GPU in %.0f ms (max M=%d K=%d)\n", kllm_dt_ms(t0), qwg->max_m, qwg->max_k);
    }
#define FWD(tok, pos, out) (use_gpu ? qw_forward_gpu(&m, st, qwg, qgs, tok, pos, out) : qw_forward(&m, st, tok, pos, out))

    t0 = now_ms();
    for (int i = 0; i < r.n_tok; i++) FWD(r.tok[i], i, i == r.n_tok - 1 ? logits : NULL);
    double ms = kllm_dt_ms(t0);
    fprintf(stderr, "%d tokens in %.0f ms (%.0f ms/token)\n", r.n_tok, ms, ms / r.n_tok);

    // compare
    double maxabs = 0; int worst = -1;
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < r.n_logits; i++) {
        double d = fabs((double)logits[i] - r.logits[i]);
        if (d > maxabs) { maxabs = d; worst = i; }
        dot += (double)logits[i] * r.logits[i];
        na += (double)logits[i] * logits[i];
        nb += (double)r.logits[i] * r.logits[i];
    }
    fprintf(stderr, "max |diff| = %.4f at %d (ours %.4f vs ref %.4f)  cosine=%.8f\n",
            maxabs, worst, logits[worst], r.logits[worst], dot / sqrt(na * nb + 1e-30));

    // top-5 on a copy (logits are reused for generation)
    float *tmp = malloc((size_t)m.hp.n_vocab * 4);
    memcpy(tmp, logits, (size_t)m.hp.n_vocab * 4);
    for (int k = 0; k < 5; k++) {
        int bi = -1; float bv = -INFINITY;
        for (int i = 0; i < m.hp.n_vocab; i++) if (tmp[i] > bv) { bv = tmp[i]; bi = i; }
        printf("top%d: %d %.4f\n", k, bi, bv);
        tmp[bi] = -INFINITY;
    }
    free(tmp);

    if (gen > 0) {
        // greedy: first token is the argmax of the prompt's last logits, then
        // feed each sampled token at the next position
        int bi = 0; float bv = -INFINITY;
        for (int i = 0; i < m.hp.n_vocab; i++) if (logits[i] > bv) { bv = logits[i]; bi = i; }
        printf("gen: %d", bi);
        int tok = bi, pos = r.n_tok;
        double tg = now_ms();
        for (int g = 1; g < gen; g++) {
            if (use_gpu) {
                bi = qw_forward_gpu_greedy(&m, st, qwg, qgs, tok, pos++);
            } else {
                FWD(tok, pos++, logits);
                bi = 0; bv = -INFINITY;
                for (int i = 0; i < m.hp.n_vocab; i++) if (logits[i] > bv) { bv = logits[i]; bi = i; }
            }
            printf(" %d", bi);
            tok = bi;
        }
        double tgms = kllm_dt_ms(tg);
        printf("\n");
        fprintf(stderr, "generation: %d tokens in %.0f ms (%.1f ms/token, %.1f tok/s)\n",
                gen - 1, tgms, tgms / (gen - 1), 1000.0 * (gen - 1) / tgms);
    }
    return maxabs < 0.5 ? 0 : 1;
}
