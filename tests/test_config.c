// test_config.c — parser + planner smoke test (no GPU required).
#include "config.h"
#include "kv_fmt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-52s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

int main(void) {
    KeplerConfig c;
    kc_defaults(&c);
    ok(c.ctx == 8192 && c.top_k == 20, "defaults: ctx/top_k");
    ok(c.backend[0] && !strcmp(c.backend, "auto"), "defaults: backend=auto");
    ok(c.flash == 1 && !strcmp(c.kv_k, "q8_0") && !strcmp(c.kv_v, "q8_0"),
       "defaults: flash on, kv q8_0");

    {
        int k = KV_Q6, v = KV_Q8;
        kv_normalize(&k, &v, 256);
        ok(k == KV_Q6 && v == KV_Q8, "kv: q6 K keeps q8 V");
        k = KV_Q8; v = KV_Q6;
        kv_normalize(&k, &v, 256);
        ok(k == KV_Q8 && v == KV_Q6, "kv: q6 V keeps q8 K");
        k = KV_Q6; v = KV_Q4;
        kv_normalize(&k, &v, 256);
        ok(k == KV_Q6 && v == KV_Q4, "kv: q6 K keeps q4 V");
        k = KV_Q6; v = KV_Q6;
        kv_normalize(&k, &v, 128);
        ok(k == KV_Q8 && v == KV_Q8, "kv: packed formats fall back for hd!=256");
    }

    ok(kc_set(&c, "model.ctx", "auto") == 0 && c.ctx == 0, "set model.ctx=auto");
    ok(kc_set(&c, "model.ctx", "4096") == 0 && c.ctx == 4096, "set model.ctx");
    ok(kc_set(&c, "sampling.temperature", "0.25") == 0 && c.temp > 0.24f, "set sampling.temperature");
    ok(kc_set(&c, "runtime.reserve_mb", "512") == 0 && c.reserve_mb == 512, "set runtime.reserve_mb");
    ok(kc_set(&c, "runtime.place", "voice_cpu") == 0 &&
       !strcmp(c.place, "voice_cpu"), "set runtime.place");
    ok(kc_set(&c, "runtime.place", "bogus") == -1 &&
       !strcmp(c.place, "voice_cpu"), "unknown place rejected");
    ok(kc_set(&c, "model.flash", "off") == 0 && c.flash == 0, "set model.flash=off");
    ok(kc_set(&c, "nonsense.key", "1") == -1, "unknown key rejected");

    const char *tmp = "/tmp/kepler_test.conf";
    ok(kc_save(&c, tmp) == 0, "save config");
    KeplerConfig d;
    kc_defaults(&d);
    ok(kc_load(&d, tmp) == 0, "load config");
    ok(d.ctx == 4096 && d.reserve_mb == 512 && d.flash == 0 &&
       !strcmp(d.place, "voice_cpu"), "round-trip values");
    ok(d.temp > 0.24f && d.temp < 0.26f, "round-trip float");

    FILE *f = fopen(tmp, "w");
    fputs("# comment\n[model]\nctx = 777\nbackend = cpu\n", f);
    fclose(f);
    KeplerConfig e;
    kc_defaults(&e);
    ok(kc_load(&e, tmp) == 0 && e.ctx == 777 && !strcmp(e.backend, "cpu"), "parse section file");
    ok(kc_backend_cpu(&e) != NULL, "cpu backend detected");

    // Placement profiles set the per-modality env knobs unless the user
    // already set them; an invalid profile is an explicit error.
    {
        const char *names[] = { "KEPLER_ASR_GPU", "KEPLER_TTS_GPU",
                                "KEPLER_PLACE", "KLLM_CPU" };
        char *saved[4];
        for (int i = 0; i < 4; i++) {
            const char *v = getenv(names[i]);
            saved[i] = v ? strdup(v) : NULL;
            unsetenv(names[i]);
        }
        char out[16], err[128];
        KeplerConfig p;
        kc_defaults(&p);
        ok(kc_place_apply(&p, "voice_gpu", out, sizeof out,
                          err, sizeof err) == 0 &&
           !strcmp(out, "voice_gpu") && !strcmp(getenv("KEPLER_ASR_GPU"), "0") &&
           !strcmp(getenv("KEPLER_TTS_GPU"), "1") && !getenv("KLLM_CPU"),
           "place: voice_gpu sets ASR cpu, TTS gpu");
        setenv("KEPLER_TTS_GPU", "0", 1);
        ok(kc_place_apply(&p, "voice_gpu", out, sizeof out,
                          err, sizeof err) == 0 &&
           !strcmp(getenv("KEPLER_TTS_GPU"), "0"),
           "place: explicit KEPLER_TTS_GPU override wins");
        unsetenv("KEPLER_TTS_GPU");
        ok(kc_place_apply(&p, "llm_cpu", out, sizeof out,
                          err, sizeof err) == 0 &&
           !strcmp(out, "llm_cpu") && !strcmp(getenv("KLLM_CPU"), "1") &&
           !strcmp(getenv("KEPLER_ASR_GPU"), "0") &&
           !strcmp(getenv("KEPLER_TTS_GPU"), "0"),
           "place: llm_cpu forces CPU for all modalities");
        unsetenv("KEPLER_ASR_GPU");
        unsetenv("KEPLER_TTS_GPU");
        ok(kc_place_apply(&p, "sequential", out, sizeof out,
                          err, sizeof err) == 0 &&
           !strcmp(getenv("KEPLER_ASR_GPU"), "1") &&
           !strcmp(getenv("KEPLER_TTS_GPU"), "1"),
           "place: sequential prefers GPU for ASR and TTS");
        unsetenv("KLLM_CPU");
        ok(kc_place_apply(&p, "bogus", out, sizeof out,
                          err, sizeof err) == -1 && err[0],
           "place: unknown profile is an explicit error");
        for (int i = 0; i < 4; i++) {
            if (saved[i]) { setenv(names[i], saved[i], 1); free(saved[i]); }
            else unsetenv(names[i]);
        }
    }

    const char *model = getenv("KLLM_MODEL");
    if (!model) model = "/home/semen4ik/models/Qwen3.5-0.8B-MTP-Q4_K_M.gguf";
    KcPlan pl;
    if (kc_plan(model, &d, &pl) == 0) {
        printf("\nplan: %d layers (%d attn + %d recr), hidden %d, vocab %d\n",
               pl.n_layer, pl.n_layer_full, pl.n_layer_recr, pl.n_embd, pl.n_vocab);
        printf("      weights %llu MB, kv %llu MB, state %llu MB, scratch %llu MB\n",
               pl.weight_bytes >> 20, pl.kv_bytes >> 20, pl.state_bytes >> 20,
               pl.compute_bytes >> 20);
        ok(pl.n_layer > 0 && pl.n_embd > 0, "plan: hparams");
        ok(pl.weight_bytes > 0 && pl.weight_bytes <= pl.file_bytes, "plan: weights <= file");
        ok(pl.kv_bytes > 0 && pl.n_layer_full > 0, "plan: kv cache for attention layers");
        ok(pl.gpu_bytes > pl.weight_bytes, "plan: total includes kv+scratch");
        KeplerConfig q68 = d, q66 = d;
        snprintf(q68.kv_k, sizeof q68.kv_k, "q6_0");
        snprintf(q68.kv_v, sizeof q68.kv_v, "q8_0");
        snprintf(q66.kv_k, sizeof q66.kv_k, "q6_0");
        snprintf(q66.kv_v, sizeof q66.kv_v, "q6_0");
        KeplerConfig q88 = d;
        KcPlan p68, p66, p88;
        if (kc_plan(model, &q68, &p68) == 0 && kc_plan(model, &q66, &p66) == 0 &&
            kc_plan(model, &q88, &p88) == 0) {
            ok(p68.kv_bytes < p88.kv_bytes && p66.kv_bytes < p68.kv_bytes,
               "plan: q6 K shrinks kv, q6 V shrinks it further");
        } else {
            printf("plan: mixed kv checks skipped\n");
        }
    } else {
        printf("plan: model not readable (%s), skipped\n", model);
    }

    printf("\n%s\n", fails ? "FAILURES" : "all OK");
    return fails ? 1 : 0;
}
