// sweep_model.c — find the best (R,W) launch config for the real tensors of a model.
// Prints GB/s per (format, shape) so we tune for the sizes actually used, not one
// synthetic matrix.
#include "model.h"
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>

static const struct { const char *n; int R, W; } CFG[] = {
    {"1:2",1,2},{"2:2",2,2},{"2:4",2,4},{"4:2",4,2},{"4:4",4,4},
    {"4:8",4,8},{"8:2",8,2},{"8:4",8,4},{"8:8",8,8},{"2:8",2,8},
};
#define NCFG ((int)(sizeof CFG / sizeof CFG[0]))

typedef struct { qfmt_t f; int M, K; } Shape;
typedef struct { qfmt_t f; int M, K, R, W; double ms; } Best;

static int mkdir_p(const char *dir) {
    char tmp[1024];
    if (!dir || !*dir || strlen(dir) >= sizeof tmp) return -1;
    snprintf(tmp, sizeof tmp, "%s", dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0755) && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(tmp, 0755) && errno != EEXIST) return -1;
    return 0;
}

static void json_puts(FILE *f, const char *s) {
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if (*p == '"' || *p == '\\') { fputc('\\', f); fputc(*p, f); }
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\r') fputs("\\r", f);
        else if (*p == '\t') fputs("\\t", f);
        else if (*p < 0x20) fprintf(f, "\\u%04x", *p);
        else fputc(*p, f);
    }
    fputc('"', f);
}

static int write_cache(const Best *best, int nb) {
    char path[1024];
    if (gpu_autotune_path(path, sizeof path)) {
        fprintf(stderr, "cannot resolve autotune cache path\n");
        return -1;
    }
    char dir[1024];
    snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash) {
        *slash = 0;
        if (mkdir_p(dir)) { perror("mkdir autotune dir"); return -1; }
    }
    char tmp[1100];
    snprintf(tmp, sizeof tmp, "%s.tmp.%ld", path, (long)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f) { perror(tmp); return -1; }
    char gpu[128] = "unknown";
    int sm = 0;
    gpu_device_name(gpu, sizeof gpu);
    gpu_device_caps(&sm, NULL);
    int drv = gpu_driver_version();
    fprintf(f, "{\n  \"sm\": %d,\n  \"gpu\": ", sm);
    json_puts(f, gpu);
    fprintf(f, ",\n  \"driver\": %d,\n  \"rules\": [\n", drv);
    for (int i = 0; i < nb; i++) {
        fprintf(f, "    {\"fmt\": \"%s\", \"M\": %d, \"K\": %d, \"R\": %d, \"W\": %d}%s\n",
                qf_name(best[i].f), best[i].M, best[i].K, best[i].R, best[i].W,
                i + 1 < nb ? "," : "");
    }
    fprintf(f, "  ]\n}\n");
    int bad = ferror(f) || fclose(f);
    if (bad || rename(tmp, path)) {
        perror("write autotune cache");
        unlink(tmp);
        return -1;
    }
    printf("autotune cache: %d rule(s) -> %s\n", nb, path);
    return 0;
}

int main(int argc, char **argv) {
    const char *path = NULL;
    int write_cache_flag = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--write-cache") || !strcmp(argv[i], "--autotune"))
            write_cache_flag = 1;
        else if (!path) path = argv[i];
        else { fprintf(stderr, "usage: %s [model.gguf] [--write-cache]\n", argv[0]); return 2; }
    }
    if (!path) path = "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    QwModel m;
    if (qw_load(&m, path)) return 1;
    if (gpu_init()) { fprintf(stderr, "%s\n", gpu_last_error()); return 1; }

    // collect distinct shapes
    Shape sh[512]; int ns = 0;
    QTensor *ts[512];
#define ADD(t) do { QTensor *_t = (t); if (_t && _t->fmt != QF_F32) { \
        int dup = 0; for (int i = 0; i < ns; i++) \
            if (sh[i].f == _t->fmt && sh[i].M == _t->M && sh[i].K == _t->K) { dup = 1; break; } \
        if (!dup) { sh[ns].f = _t->fmt; sh[ns].M = _t->M; sh[ns].K = _t->K; ts[ns] = _t; ns++; } } } while (0)
    ADD(&m.tok_embd);
    for (int il = 0; il < m.hp.n_layer; il++) {
        QwLayer *L = &m.layers[il];
        ADD(&L->w_ffn_gate); ADD(&L->w_ffn_up); ADD(&L->w_ffn_down);
        if (L->is_recr) { ADD(&L->wqkv); ADD(&L->wgate); ADD(&L->w_ssm_out); }
        else { ADD(&L->wq); ADD(&L->wk); ADD(&L->wv); ADD(&L->wo); }
    }
#undef ADD

    int B = getenv("KLLM_B") ? atoi(getenv("KLLM_B")) : 1;
    int kmax = 0, mmax = 0;
    for (int i = 0; i < ns; i++) { if (sh[i].K > kmax) kmax = sh[i].K; if (sh[i].M > mmax) mmax = sh[i].M; }
    if (gpu_alloc_xy(kmax, mmax)) { fprintf(stderr, "alloc: %s\n", gpu_last_error()); return 1; }
    printf("tensor-shape sweep (%d distinct shapes, kmax=%d mmax=%d)\n", ns, kmax, mmax);

    // KLLM_ONLY="Q4_K:3584:1024" times one shape, which makes it practical to
    // A/B a single kernel change without waiting for the whole model sweep.
    const char *only = getenv("KLLM_ONLY");
    char only_n[16]; int only_m = 0, only_k = 0;
    if (only && sscanf(only, "%15[^:]:%d:%d", only_n, &only_m, &only_k) != 3) only = NULL;

    Best bestv[512];
    int nbest = 0;
    for (int i = 0; i < ns; i++) {
        if (only && (strcmp(only_n, qf_name(sh[i].f)) || sh[i].M != only_m || sh[i].K != only_k))
            continue;
        GpuTensor g;
        if (gpu_upload(&g, ts[i])) { fprintf(stderr, "upload: %s\n", gpu_last_error()); return 1; }
        double bytes = (double)sh[i].M * sh[i].K * 4;   // logical f32 bytes read-ish (use internal)
        // internal bytes: scales + quants
        bytes = 0;
        {
            QTensor *t = ts[i];
            bytes = (double)t->Mp * t->nb * 2 * (t->mn ? 2 : 1);
            bytes += (t->fmt == QF_Q4 || t->fmt == QF_Q4K) ? (double)t->Mp * t->nb * 16 : (double)t->Mp * t->K;
        }
        // Launch configs are compiled into the PTX in kernels/, so only the
        // built ones can be measured; print every measured time so the table
        // in include/launch_plan.h can be checked against a shape's map.
        double best = 1e30; int bi = -1, nok = 0, nskip = 0;
        for (int c = 0; c < NCFG; c++) {
            gpu_set_launch_fmt(sh[i].f, CFG[c].R, CFG[c].W);
            double ms = B > 1 ? gpu_bench_b(&g, B, 40) : gpu_bench_async(&g, 20);
            if (ms <= 0) { nskip++; continue; }
            nok++;
            if (ms < best) { best = ms; bi = c; }
            if (B == 1 && getenv("KLLM_SWEEP_ALL"))
                printf("    %-5s M=%-7d K=%-5d  %-4s  %.3f ms  %.1f GB/s\n",
                       qf_name(sh[i].f), sh[i].M, sh[i].K, CFG[c].n, ms, bytes / (ms * 1e6));
        }
        if (bi < 0 || nok < 2) {
            printf("%-5s M=%-7d K=%-5d  SKIP (%d built, %d missing)\n",
                   qf_name(sh[i].f), sh[i].M, sh[i].K, nok, nskip);
            gpu_free_tensor(&g);
            continue;
        }
        gpu_set_launch_fmt(sh[i].f, CFG[bi].R, CFG[bi].W);
        double ms = B > 1 ? gpu_bench_b(&g, B, 60) : gpu_bench_async(&g, 40);
        if (B > 1)
            printf("%-5s M=%-7d K=%-5d  best %-4s  %.3f ms/%dtok  %.1f GB/s  %.1f GB/s/tok\n",
                   qf_name(sh[i].f), sh[i].M, sh[i].K, CFG[bi].n, ms, B,
                   bytes * B / (ms * 1e6), bytes / (ms * 1e6));
        else
            printf("%-5s M=%-7d K=%-5d  best %-4s  %.3f ms  %.1f GB/s\n",
                   qf_name(sh[i].f), sh[i].M, sh[i].K, CFG[bi].n, ms, bytes / (ms * 1e6));
        if (nbest < (int)(sizeof bestv / sizeof bestv[0]))
            bestv[nbest++] = (Best){ sh[i].f, sh[i].M, sh[i].K,
                                     CFG[bi].R, CFG[bi].W, ms };
        gpu_free_tensor(&g);
    }
    if (write_cache_flag) {
        if (B != 1) {
            fprintf(stderr, "autotune cache is for decode (KLLM_B=1), not KLLM_B=%d\n", B);
            return 2;
        }
        if (only) {
            fprintf(stderr, "autotune cache needs a full sweep (KLLM_ONLY is set)\n");
            return 2;
        }
        if (nbest == 0) {
            fprintf(stderr, "autotune cache: no shapes measured\n");
            return 1;
        }
        if (write_cache(bestv, nbest)) return 1;
    }
    return 0;
}
