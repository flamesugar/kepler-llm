// kepler.h — public C API of libkepler.
//
// This is the header embedders should include. It gives a small, stable
// surface over the engine: load a model once, open one or more sessions on
// it, feed/prefill tokens, read logits, sample. The lower-level runtime.h is
// also installed for callers that want the tokenizer, snapshots, chat
// templates and embeddings.
//
// A model owns the weights and the tokenizer; every session owns its own KV
// cache, recurrent state and history. A model must outlive its sessions.
#ifndef KEPLER_H
#define KEPLER_H

#include <stddef.h>
#include <stdint.h>

#include "sampler.h"

#ifdef __cplusplus
extern "C" {
#endif

// Encoded as MAJOR*10000 + MINOR*100 + PATCH. Bumped on any ABI change.
// API 2 adds struct_size as the first field of both option structs.
#define KEPLER_API_VERSION 2

const char *kepler_version(void);
int         kepler_api_version(void);

typedef enum {
    KL_OK = 0,
    KL_EINVAL,       // bad argument
    KL_ENOENT,       // model or tokenizer not found / unreadable
    KL_ENOMEM,       // host or device allocation failed
    KL_EGPU,         // GPU init or upload failed
    KL_EIO,          // file/GGUF parse error
    KL_ECTX,         // context length not available
    KL_EUNSUPPORTED, // option not implemented yet
    KL_ECANCELED,    // stopped by kl_session_cancel()
    KL_ETIMEDOUT     // exceeded kl_session_set_timeout()
} kl_status;

typedef struct {
    int  code;          // one of kl_status
    char msg[256];      // human-readable detail, always NUL-terminated
} kl_error;

typedef struct kl_model   kl_model;
typedef struct kl_session kl_session;

typedef struct {
    size_t struct_size; // sizeof(kl_model_opts); 0 also means "this version"
    int use_gpu;        // 1 (default) = try the GPU, 0 = CPU only
    int n_gpu_layers;   // -1 = auto split, 0 = CPU, >0 = keep that many on GPU
    int n_ctx;          // shared max context for the model's sessions; 0 = auto
} kl_model_opts;

// Capability report for one CUDA device. `index` is the driver's device
// index; every installed card can be queried. Free VRAM and graph support
// are reported only for the device this process drives (KLLM_DEVICE, default
// 0); other cards get 0 there.
typedef struct {
    int index;                  // CUDA index the process is using
    int sm;                     // compute capability, e.g. 30, 86; 0 if unknown
    int n_sm;                   // streaming multiprocessors
    int has_graphs;             // stream capture available
    char name[128];
    unsigned long long vram_total;
    unsigned long long vram_free;
} kl_device_info;

kl_status kl_device_query(int index, kl_device_info *out, kl_error *err);
// Number of CUDA devices the driver reports (0 when libcuda is missing).
int       kl_device_count(void);

// Everything a scheduler needs without hard-coding a chip. All fields are
// zero when the driver does not expose them; has_fp16/has_dp4a are inferred
// from the compute capability, bandwidth is an estimate in bytes/second.
typedef struct {
    int index, sm, n_sm;
    int has_graph, has_fp16, has_dp4a, unified_addr;
    int max_threads, shared_mem, driver_version;
    unsigned long long vram_total, vram_free, bandwidth;
    char name[128];
} kl_caps;

kl_status kl_device_caps(int index, kl_caps *out, kl_error *err);

typedef struct {
    size_t struct_size; // sizeof(kl_session_opts); 0 also means "this version"
    int n_ctx;          // 0 = model context; a smaller value gives the session
                        // its own KV/score buffers, larger returns KL_ECTX
    int n_threads;      // reserved
    int kv_k, kv_v;     // reserved: 0 = engine default
} kl_session_opts;

void kl_error_init(kl_error *err);
// Fill an options struct with the defaults (GPU on, auto split, auto ctx).
// kl_*_load also treats a NULL opt as these defaults, but a zero-initialised
// struct explicitly means "CPU only / ctx 0".
void kl_model_opts_default(kl_model_opts *o);
void kl_session_opts_default(kl_session_opts *o);

// ---- model ----------------------------------------------------------------
kl_status kl_model_load(const char *path, const kl_model_opts *opt,
                        kl_model **out, kl_error *err);
// Take an extra reference; kl_model_unref() releases it. Freeing the last
// reference while sessions still exist is an error (the model is kept).
void      kl_model_ref(kl_model *m);
void      kl_model_unref(kl_model *m);

int       kl_model_n_layer(const kl_model *m);
int       kl_model_n_ctx(const kl_model *m);
int       kl_model_n_vocab(const kl_model *m);   // 0 until a session exists
int       kl_model_on_gpu(const kl_model *m);
// Device bytes one more session costs at the given context (0 = model ctx).
// 0 on the CPU path or when the model is not resident.
size_t    kl_model_state_bytes(const kl_model *m, const kl_session_opts *o);

// ---- session --------------------------------------------------------------
kl_status kl_session_new(kl_model *m, const kl_session_opts *opt,
                         kl_session **out, kl_error *err);
void      kl_session_free(kl_session *s);
kl_status kl_session_reset(kl_session *s);

int       kl_session_n_ctx(const kl_session *s);
int       kl_session_pos(const kl_session *s);
// Compute backend driving this session: "cpu", "cuda" or "hybrid".
// Never NULL; "none" for an invalid handle.
const char *kl_session_backend(const kl_session *s);
int       kl_session_eos(const kl_session *s);
int       kl_session_is_eog(const kl_session *s, int id);

kl_status kl_encode(kl_session *s, const char *text, int *ids, int cap, int *n);
kl_status kl_prefill(kl_session *s, const int *ids, int n);
kl_status kl_feed(kl_session *s, int token);
kl_status kl_sample(kl_session *s, const SampleParams *p, int *token);
const float *kl_logits(kl_session *s);

// Stream generated tokens. `fn` gets the token id and its raw byte piece
// (piece is NUL-terminated, may be empty). Returning non-zero from `fn`
// stops generation. The callback must not call back into the session.
typedef int (*kl_token_fn)(void *ud, int id, const char *piece, int stop);
kl_status kl_generate(kl_session *s, const int *prompt, int n,
                      const SampleParams *p, kl_token_fn fn, void *ud);

// Cooperative cancellation and timeout for kl_generate(). They are checked
// between tokens (including right before the first token after prefill), so a
// long prefill is not interrupted mid-forward pass. The cancel flag is safe to
// set from another thread or from the token callback; it is cleared when a new
// kl_generate() starts. A timeout <= 0 disables the deadline.
void kl_session_cancel(kl_session *s);
void kl_session_set_timeout(kl_session *s, int timeout_ms);

#ifdef __cplusplus
}
#endif

#endif // KEPLER_H
