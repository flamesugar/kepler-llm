// config.h — kepler.conf parsing + VRAM planning.
//
// One text file drives the engine, the CLI and the server. CLI flags and
// KLLM_* environment variables still win, so nothing here is mandatory.
#ifndef KEPLER_CONFIG_H
#define KEPLER_CONFIG_H
#include <stdio.h>

typedef struct {
    // [model]
    char model_dir[512];       // where `kepler run` looks for *.gguf
    char model[512];           // default model (absolute path or name in model_dir)
    int  ctx;                  // context size in tokens
    int  n_gpu_layers;         // -1 = all, 0 = CPU only, N = first N layers on GPU
    char backend[16];          // auto | gpu | cpu
    char kv_type[16];          // legacy alias: writes both kv_k and kv_v
    char kv_k[16];             // K cache: f16 | q8_0 (q4_0 is clamped to q8_0)
    char kv_v[16];             // V cache: f16 | q8_0 | q4_0
    int  flash;                // accepted for compatibility; tiled prefill is always on
    int  threads;              // 0 = let the CPU path decide

    // [runtime]
    int  reserve_mb;           // VRAM kept free for the driver / other apps
    unsigned long long seed;
    char place[16];            // auto | voice_gpu | voice_cpu | llm_cpu | sequential

    // [sampling]
    float temp, top_p, min_p, repeat_penalty;
    int   top_k, repeat_last, n_predict;

    // [server]
    char host[64];
    int  port;
} KeplerConfig;

void kc_defaults(KeplerConfig *c);
const char *kc_path(void);                          // resolved path (static)
int  kc_load(KeplerConfig *c, const char *path);    // 0 ok, 1 missing, -1 bad
int  kc_load_default(KeplerConfig *c);              // $KEPLER_CONFIG, ./kepler.conf, ~/.config/kepler/kepler.conf
int  kc_save(const KeplerConfig *c, const char *path);
int  kc_set(KeplerConfig *c, const char *key, const char *val);  // "section.key", 0 ok
int  kc_ctx_auto(const char *path, KeplerConfig *c); // c->ctx <= 0: largest fit, with margin
void kc_print(FILE *f, const KeplerConfig *c);
void kc_export_kv(const KeplerConfig *c);          // KLLM_KV_K/V for the forward path
const char *kc_backend_cpu(const KeplerConfig *c); // non-NULL reason when the CPU path must be forced

int  kc_place_valid(const char *name);
// Placement profile (§8.14.5): which device each modality prefers. `place`
// is the requested profile (CLI > KEPLER_PLACE > config); `out` receives the
// resolved one ("auto" becomes voice_gpu on a CUDA host, else llm_cpu).
// Sets KEPLER_ASR_GPU/KEPLER_TTS_GPU (and KLLM_CPU for llm_cpu) only when the
// user did not already set them, so explicit debug overrides still win.
int  kc_place_apply(KeplerConfig *c, const char *place, char *out, size_t cap,
                    char *err, size_t errcap);
void kc_place_layout(const char *resolved, char *out, size_t cap);

typedef struct {
    char path[512];
    unsigned long long file_bytes, data_start, weight_bytes;
    unsigned long long emb_bytes, head_bytes, layer_bytes;   // head_bytes == 0 when tied
    int n_layer_all, n_layer, n_embd, n_ff, n_vocab;
    int n_head, n_head_kv, head_dim;
    int n_layer_full, n_layer_recr;
    unsigned long long kv_bytes;        // whole cache for ctx
    unsigned long long state_bytes;     // recurrent + conv state
    unsigned long long compute_bytes;   // scratch for one token
    unsigned long long reserve_bytes;
    unsigned long long gpu_bytes;       // weights-on-gpu + kv + state + compute + reserve
    unsigned long long budget_bytes;    // device total (0 = unknown)
    unsigned long long free_bytes;      // device free right now (0 = unknown)
    int  kv_elem;                       // bytes per cache value (4/2/1)
    int  supported;                     // engine knows this architecture
    int  cpu_only;                      // runtime has no GPU path for this arch
    int  fits;
    int  ctx_train;                     // model's context_length (0 = unknown)
    int  ctx_max_fit;                   // largest ctx that fits the device (0 = unknown)
    char arch[64];
    char gpu_name[128];
} KcPlan;

// Read only the GGUF header/tensor table — no weights are loaded.
int  kc_plan(const char *path, const KeplerConfig *c, KcPlan *p);
// Same, but with a device budget already queried by the caller (0, 0
// means no GPU probe). Used by the runtime so one load uses one snapshot of
// free VRAM.
int  kc_plan_budget(const char *path, const KeplerConfig *c, KcPlan *p,
                    unsigned long long free_b, unsigned long long total_b);
// Header-only variant: no CUDA device query (budget/free stay 0).
int  kc_plan_meta(const char *path, const KeplerConfig *c, KcPlan *p);
void kc_plan_print(FILE *f, const KcPlan *p, const KeplerConfig *c);

#endif
