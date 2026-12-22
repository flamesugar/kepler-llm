// runtime.h — model + tokenizer + state in one object; same API on CPU and GPU.
#ifndef KLLM_RUNTIME_H
#define KLLM_RUNTIME_H
#include <stddef.h>
#include <stdint.h>
#include "sampler.h"
#include "vision.h"
#include "audio.h"

typedef struct Runtime Runtime;
typedef struct RtModel RtModel;
typedef struct { const char *role, *content; } ChatMsg;

// Stage 1: a model can be loaded once and shared by several sessions. Each
// session has its own KV cache, recurrent state, history and sampler position;
// the weights, tokenizer and GPU weight tensors are single copies. The model
// must outlive its sessions. rt_new()/rt_free() still do both in one call.
RtModel *rt_model_load(const char *path, int n_ctx);  // n_ctx <= 1 => auto
// Why the last rt_model_load()/session creation failed; "" when none.
const char *rt_last_error(void);
void     rt_model_free(RtModel *m);
Runtime *rt_session_new(RtModel *m);                  // borrows m
// Same, but the session may use a shorter context than the model (n_ctx <= 0
// or > model ctx clamps to the model's). The weights are still shared.
Runtime *rt_session_new_ctx(RtModel *m, int n_ctx);
void     rt_session_free(Runtime *s);

Runtime *rt_new(const char *model_path, int n_ctx);   // model + first session
void     rt_free(Runtime *rt);

int      rt_n_ctx(Runtime *rt);
int      rt_n_vocab(Runtime *rt);
int      rt_n_embd(Runtime *rt);
int      rt_is_gemma4(const Runtime *rt);   // 1 for the Gemma 4 text backbone
int      rt_model_n_layer(RtModel *m);
int      rt_model_n_ctx(RtModel *m);
int      rt_model_n_vocab(RtModel *m);
int      rt_model_gpu_active(RtModel *m);
// Number of leading layers kept resident when the model uses host-RAM
// streaming (KLLM_STREAM or the automatic fallback); -1 otherwise.
int      rt_model_stream_from(const RtModel *m);
// Host and device megabytes the model claims, as reported to the slot
// registry; 0 when the model is not loaded. Used by admission control.
long long rt_model_ram_mb(const RtModel *m);
long long rt_model_vram_mb(const RtModel *m);
// The same costs for the model behind a session.
long long rt_ram_mb(const Runtime *rt);
long long rt_vram_mb(const Runtime *rt);
// Device bytes one more session's state costs at `n_ctx` (<= model ctx, 0 =
// model ctx). 0 on the CPU path.
size_t   rt_model_state_bytes(RtModel *m, int n_ctx);
int      rt_pos(Runtime *rt);
// Borrowed token history (prompt + generated). Returns NULL when empty; `n`
// receives the number of tokens. Valid until the next feed/reset/restore.
const int *rt_hist(const Runtime *rt, int *n);
size_t   rt_kv_bytes_per_token(Runtime *rt);
int      rt_gpu_active(Runtime *rt);
// 1 when this session's full-attention layers use the paged KV cache
// (KLLM_PAGED=1 accepted by the model plan); 0 for the dense path.
int      rt_paged_active(const Runtime *rt);
// Compute backend selected for this session: "cpu", "cuda" or "hybrid".
const char *rt_backend_name(const Runtime *rt);
int      rt_eos(Runtime *rt);
int      rt_is_eog(Runtime *rt, int id);

// A prompt may carry inline images: wrap an image file path as
// RT_IMG_OPEN path RT_IMG_CLOSE and pass the whole prompt to rt_feed_vision.
// Each marker becomes <|vision_start|> + image_pad*N + <|vision_end|>, and the
// pads are fed as CLIP embeddings with per-patch mrope positions (CPU only).
#define RT_IMG_OPEN  "\x01IMG:"
#define RT_IMG_CLOSE "\x01"
// Feed `text` (with optional image markers) at the current position. The last
// token goes through the LM head, so the caller can sample right after. The
// runtime must be on the CPU path and `vis` must match the model embedding
// width. Returns 0 on success, -1 on error (rt_last_error has the reason).
int      rt_feed_vision(Runtime *rt, const VisionEngine *vis, const char *text);

// Inline audio works the same way: wrap a WAV path as RT_AUD_OPEN path
// RT_AUD_CLOSE and pass the prompt to rt_feed_audio. Each marker becomes
// <|audio> + one embedding per encoder token + <audio|> (Gemma 4 audio, CPU
// only; the WAV must be 16 kHz PCM16 mono/stereo). The last token goes through
// the LM head.
#define RT_AUD_OPEN  "\x02AUD:"
#define RT_AUD_CLOSE "\x02"
int      rt_feed_audio(Runtime *rt, const AudioEngine *aud, const char *text);

int      rt_encode(Runtime *rt, const char *text, int *ids, int max_ids);
int      rt_piece(Runtime *rt, int id, char *buf, int cap);

void     rt_reset(Runtime *rt);
void     rt_seed(Runtime *rt, uint64_t seed);
int      rt_feed(Runtime *rt, int token);      // forward + append to history
int      rt_feed_prefill(Runtime *rt, int token);  // same, without the LM head
// Feed a precomputed embedding (vision tokens). `mpos` is the (t, h, w) mrope
// position triple; NULL means (pos, pos, pos). CPU path only.
int      rt_feed_embd(Runtime *rt, int token, const float *embd, const int mpos[3]);
int      rt_feed_prefill_embd(Runtime *rt, int token, const float *embd, const int mpos[3]);
// Prefill n embedding rows with per-token (t,h,w) mrope positions (mpos is
// n*3 ints, or NULL for plain positions) in one batched call.
int      rt_feed_prefill_embd_batch(Runtime *rt, int token, const float *embd,
                                    const int *mpos, int n);
// Feed a prompt chunk; the last token goes through the LM head, the rest use
// the batched prefill path.
int      rt_prefill(Runtime *rt, const int *ids, int n);
// Greedy speculative verification of `k` draft tokens after the current
// history. Feeds the draft through one batched forward, accepts the longest
// leading run that matches the model's own greedy choices and rolls the state
// and history back to exactly after the accepted tokens. Returns the accepted
// count (0..k) and stores the model's next greedy token in *bonus; feeding
// that bonus then continues deterministically from the accepted prefix.
// Works on the batched GPU prefill path and falls back to per-token feeding
// elsewhere. The runtime must have a non-empty history and room for k tokens.
int      rt_verify_draft(Runtime *rt, const int *draft, int k, int *bonus);
// Greedy speculative decoding with n-gram drafts (internal env switch
// KLLM_SPEC=ngram or 1; context KLLM_SPEC_CTX 2..8, default 4; draft length
// KLLM_SPEC_K 1..32, default 8). When active,
// rt_greedy()/rt_feed() transparently batch accepted draft tokens through
// rt_verify_draft(); emitted tokens, positions, history and snapshots are
// identical to the non-speculative run (unconfirmed batches roll back lazily
// when a caller stops early or feeds a different token). rt_spec_active()
// reports whether the session has an index, and rt_spec_stats() returns the
// verification counters: batches verified, draft tokens tried and accepted.
int      rt_spec_active(const Runtime *rt);
void     rt_spec_stats(const Runtime *rt, unsigned long long *steps,
                       unsigned long long *drafted,
                       unsigned long long *accepted);
// Length of `ids` already reflected in the live state, or 0 when the cache
// cannot be reused (diverging or shorter prompt needs a full reset).
int      rt_reusable_prefix(Runtime *rt, const int *ids, int n);
// Longest common prefix of `ids` and the live history (0..min(pos,n)).
int      rt_lcp(Runtime *rt, const int *ids, int n);
// Tokens of the rendered prompt that a follow-up turn keeps: the renderer's
// generation suffix (assistant header + empty thinking block) is dropped, so a
// snapshot taken there still matches the next request. Returns n when the text
// does not end in a known suffix or the cut prefix tokenizes differently.
int      rt_stable_prompt_tokens(Runtime *rt, const char *text, const int *ids, int n);

// Snapshot of everything that makes position `pos` reproducible: KV cache for
// the first `pos` tokens, recurrent (GDN/conv) state, history. Used to keep a
// shared prompt header hot across independent requests.
typedef struct RtSnap RtSnap;
RtSnap  *rt_snapshot(Runtime *rt);           // NULL on OOM/empty history
void     rt_snapshot_free(RtSnap *s);
int      rt_snapshot_len(const RtSnap *s);
size_t   rt_snapshot_bytes(const RtSnap *s);
// len if `ids[0..len)` matches the snapshot, else 0.
int      rt_snapshot_match(const RtSnap *s, const int *ids, int n);
// Fork a paged GPU session at its current prefix: the child borrows the same
// model and shared page arena, shares every full KV page with the parent
// (refcounted), copies the parent's partial tail page and recurrent GDN/conv
// state, and starts with the parent's history/position/logits. Both sessions
// can then append independently; writes to a shared partial page copy-on-write
// so neither corrupts the other. Only for sessions with paged KV active.
Runtime *rt_session_fork(Runtime *src);

// A paged GPU batch over B existing sessions on one shared model/arena. Each
// rt_batch_step feeds one token per session at that session's own position,
// updates each session's history/position and optionally returns row-major
// logits [B][n_vocab] and per-row greedy argmax. All sessions must be paged
// and share the same RtModel plan/context. The batch does not own sessions.
typedef struct RtBatch RtBatch;
RtBatch *rt_batch_new(Runtime *const *rts, int B);
void     rt_batch_free(RtBatch *b);
int      rt_batch_size(const RtBatch *b);
int      rt_batch_feed(RtBatch *b, const int *tokens, int with_head,
                       float *logits, int *argmax);

// Persist a snapshot to a file, or read one back for this runtime. The file
// carries a model/plan fingerprint and a payload checksum, so a snapshot from
// another model, KV format or split is rejected instead of being restored.
int      rt_snapshot_save(const RtSnap *s, const char *path);
RtSnap  *rt_snapshot_load(const Runtime *rt, const char *path);
int      rt_restore(Runtime *rt, const RtSnap *s);   // pos becomes len

// GPU-resident prefix snapshot: same restorable state as RtSnap (GDN/conv
// recurrent state, attention KV prefix, last-token logits, history), stored in
// VRAM and restored via D2D copy instead of PCIe H2D. Single-GPU full-offload
// dense KV only; split, paged, hybrid, or disk persistence use RtSnap.
typedef struct RtGpuSnap RtGpuSnap;
RtGpuSnap *rt_gpu_snap_create(Runtime *rt);       // capture state at current pos
void       rt_gpu_snap_free(RtGpuSnap *s);
int        rt_gpu_snap_restore(Runtime *rt, const RtGpuSnap *s);
int        rt_gpu_snap_len(const RtGpuSnap *s);
size_t     rt_gpu_snap_bytes(const RtGpuSnap *s); // device bytes held
int        rt_gpu_snap_match(const RtGpuSnap *s, const int *ids, int n);
const float *rt_logits(Runtime *rt);

int      rt_sample(Runtime *rt, const SampleParams *p);
// Same, restricted to ids with allow[i] != 0 (JSON grammar).
int      rt_sample_allow(Runtime *rt, const SampleParams *p, const unsigned char *allow);
// Borrow one token's raw bytes (no copy); -1 if out of range.
int      rt_token_bytes(Runtime *rt, int id, const unsigned char **out);
int      rt_greedy(Runtime *rt);
// Mean-pooled, L2-normalised embedding of `ids` (n tokens). Resets the runtime
// state. Writes n_embd floats to `out`; returns the dimension or -1.
int      rt_embed(Runtime *rt, const int *ids, int n, float *out, int cap);

// Build the Qwen3.5 chat prompt. Returns the byte length, or -1 if `cap` is
// think=1 opens a reasoning block; think=0 embeds an empty closed block.
int      rt_chat_prompt(Runtime *rt, const ChatMsg *msgs, int n,
                        char *out, size_t cap, int think);
#endif
