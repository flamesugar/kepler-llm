// engine_rpc.h — framed protocol between the frontend/supervisor and an
// engine worker process.
//
// The transport is a byte stream: a Unix-domain socket on one machine, or TCP
// when the worker lives on another node. Every message is one fixed 24-byte
// little-endian header followed by payload_len bytes. The header is deliberately
// independent of host endianness and struct padding so a Python/Go control
// plane can speak it later without a C ABI.
//
// The framing layer carries no model tensors: the worker owns tokenization,
// KV cache, sampling and snapshots. Payload formats for individual message
// types are built on the helpers here. PIECE/TEXT carries the raw UTF-8 bytes
// of one token piece as the whole payload (the header length delimits it).
#ifndef KEPLER_ENGINE_RPC_H
#define KEPLER_ENGINE_RPC_H

#include <stddef.h>
#include <stdint.h>
#include "sampler.h"

#define ERPC_MAGIC        0x4350524bu   // "KRPC" in little-endian bytes
#define ERPC_VERSION      1u
#define ERPC_HEADER_BYTES 24u
#define ERPC_MAX_PAYLOAD  (64u * 1024u * 1024u)
// LOAD always installs the default session under this id; extra sessions get
// ids 2, 3, ... from the worker.
#define ERPC_DEFAULT_SESSION 1u

// Header flags. The message type itself is caller-defined for now so the
// worker can add commands without changing the frame definition.
enum {
    ERPC_F_REPLY  = 1u << 0,   // response to request_id
    ERPC_F_ERROR  = 1u << 1,   // payload is a UTF-8 error description
    ERPC_F_MORE   = 1u << 2    // more frames follow for this request_id
};

typedef struct {
    uint16_t type;
    uint16_t version;
    uint32_t flags;
    uint32_t request_id;
    uint32_t payload_len;
    uint32_t reserved;          // must be zero; rejected otherwise
} ErpcHeader;

// Command types (request -> expected reply). Payload field layouts are listed
// next to each pair and use the ErpcWriter/ErpcReader helpers below.
//
//   LOAD       path:str, n_ctx:u32, seed:u64       -> LOADED n_ctx:u32 n_vocab:u32
//                                                          gemma4:u32 backend:str
//   FREE       -                                  -> FREED
//   RESET      -                                  -> OK
//   ENCODE     text:str                           -> IDS ids:[u32]
//   PREFILL    ids:[u32]                          -> OK
//   FEED       id:u32                             -> OK
//   SAMPLE     SampleParams fields + bias arrays  -> TOKEN id:u32
//   GREEDY     -                                  -> TOKEN id:u32
//   PIECE      id:u32                             -> TEXT text:bytes
//   POS        -                                  -> STATUS pos:u32 n_ctx:u32
//   IS_EOG     id:u32                             -> BOOL value:u32
//   PING       -                                  -> OK
//   SNAP_SAVE  path:str                           -> OK (snapshot of current state)
//   SNAP_LOAD  path:str                           -> STATUS pos:u32 n_ctx:u32
//   GENERATE   max_new:u32, stop_on_eog:u32, then SAMPLE fields
//              -> zero or more TOKEN frames with ERPC_F_MORE (id:u32 each),
//                 then one terminal OK or CANCELLED reply without ERPC_F_MORE.
//                 Each emitted token is appended to the session history.
//   CANCEL     request_id = id of the active GENERATE; no reply of its own.
//                 The worker polls for it between generated tokens and ends
//                 the stream with a CANCELLED terminal reply.
//   SESSION_NEW n_ctx:u32, seed:u64         -> STATUS sid:u32 n_ctx:u32
//                 A second (third, ...) session on the same loaded model.
//                 Sessions share weights and the tokenizer; each has its own
//                 KV cache, recurrent state, history and sampler position.
//                 LOAD creates the default session, id ERPC_DEFAULT_SESSION.
//   SESSION_USE sid:u32                     -> STATUS pos:u32 n_ctx:u32
//                 Makes `sid` the session every other command operates on.
//   SESSION_FREE sid:u32                    -> OK
//                 Drops one session. The model stays loaded; if the current
//                 session is freed, the lowest remaining id becomes current.
//   PARK       name:str                      -> OK
//                 Keep an in-RAM snapshot of the current session under `name`.
//                 Same-model sessions share the model fingerprint, so any of
//                 them can RESUME it (prefix cache / parked agent primitive).
//                 Re-parking a name replaces it; least-recently-used entries
//                 are evicted to stay within the worker's park byte budget.
//   RESUME     name:str                      -> STATUS pos:u32 n_ctx:u32
//                 Restore a parked snapshot into the current session.
//   PREFILL_AUTO n:u32 ids:i32*n             -> STATUS cached:u32 pos:u32
//                 Feed a prompt choosing the longest reusable prefix among the
//                 current session state and every PARK snapshot. If a parked
//                 snapshot wins, it is restored first; only the remaining
//                 tokens go through prefill. `cached` is the reused length.
//   ERROR      UTF-8 text:bytes (reply flag ERPC_F_ERROR)
//
// SampleParams fields, in order: temp:f32 top_k:i32 top_p:f32 min_p:f32
// repeat_penalty:f32 repeat_last:i32 seed:u64 n_bias:u32 ids:[i32] vals:[f32].
enum {
    ERPC_LOAD = 1, ERPC_LOADED,
    ERPC_FREE, ERPC_FREED,
    ERPC_RESET, ERPC_OK,
    ERPC_ENCODE, ERPC_IDS,
    ERPC_PREFILL,
    ERPC_FEED,
    ERPC_SAMPLE, ERPC_GREEDY, ERPC_TOKEN,
    ERPC_PIECE, ERPC_TEXT,
    ERPC_POS, ERPC_STATUS,
    ERPC_IS_EOG, ERPC_BOOL,
    ERPC_PING,
    ERPC_SNAP_SAVE, ERPC_SNAP_LOAD,
    ERPC_GENERATE, ERPC_CANCELLED,
    ERPC_CANCEL,
    ERPC_SESSION_NEW, ERPC_SESSION_USE, ERPC_SESSION_FREE,
    ERPC_PARK, ERPC_RESUME, ERPC_PREFILL_AUTO,
    ERPC_ERROR
};

// Explicit little-endian scalar helpers (also used for payload fields).
void     erpc_put_u32(unsigned char *p, uint32_t v);
uint32_t erpc_get_u32(const unsigned char *p);

// Encode/decode the fixed header. Decode validates magic, version, reserved
// and the maximum payload length. Returns 0 on success, -1 with err set.
int erpc_encode_header(const ErpcHeader *h, unsigned char out[ERPC_HEADER_BYTES],
                       char *err, size_t errcap);
int erpc_decode_header(const unsigned char in[ERPC_HEADER_BYTES], ErpcHeader *out,
                       char *err, size_t errcap);

// Write one complete frame. Returns 0 on success, -1 with err set.
int erpc_write_frame(int fd, uint16_t type, uint32_t flags, uint32_t request_id,
                     const void *payload, uint32_t payload_len,
                     char *err, size_t errcap);

// Read one frame, blocking until the header is complete. `*payload` is NULL
// for an empty payload; the caller frees it with free(). Returns:
//   1  a frame was read
//   0  clean end of stream before the next header
//  -1  I/O error, truncated frame, or malformed header (err describes it)
int erpc_read_frame(int fd, ErpcHeader *out, void **payload,
                    char *err, size_t errcap);

// Payload builders. Writers never partially apply a value: once `err` is set
// every later call is a no-op, and `w.len` stops changing. Readers set `r.err`
// on truncation or malformed data and clamp `r.off` to the input length.
typedef struct {
    unsigned char *buf;
    size_t cap, len;
    int err;
} ErpcWriter;

typedef struct {
    const unsigned char *buf;
    size_t len, off;
    int err;
} ErpcReader;

void erpc_writer_init(ErpcWriter *w, void *buf, size_t cap);
void erpc_writer_u32(ErpcWriter *w, uint32_t v);
void erpc_writer_i32(ErpcWriter *w, int32_t v);
void erpc_writer_u64(ErpcWriter *w, uint64_t v);
void erpc_writer_f32(ErpcWriter *w, float v);
void erpc_writer_bytes(ErpcWriter *w, const void *p, uint32_t n);
void erpc_writer_str(ErpcWriter *w, const char *s);       // length-prefixed
void erpc_writer_tokens(ErpcWriter *w, const int *ids, uint32_t n);

void erpc_reader_init(ErpcReader *r, const void *buf, size_t len);
uint32_t erpc_reader_u32(ErpcReader *r);
int32_t  erpc_reader_i32(ErpcReader *r);
uint64_t erpc_reader_u64(ErpcReader *r);
float    erpc_reader_f32(ErpcReader *r);
// Borrow a byte range inside the payload (no copy); returns NULL on error.
const unsigned char *erpc_reader_bytes(ErpcReader *r, uint32_t n);
// Copy a length-prefixed string into `out` and NUL-terminate it. Returns 1 on
// success, 0 on truncation or when `out` is too small. Embedded NUL bytes are
// allowed in the wire format but rejected here because callers use C strings.
int erpc_reader_str(ErpcReader *r, char *out, size_t outcap);
// Read a token list into `out` (at most `cap` entries); returns the count or
// -1 when the payload is truncated or larger than `cap`.
int erpc_reader_tokens(ErpcReader *r, int *out, int cap);

// Encode a sample request body from the sampler fields. bias_ids/bias_vals may
// be NULL when n_bias == 0; returns 0 on success.
int erpc_writer_sample(ErpcWriter *w, const SampleParams *p);
// Decode into `p`. When n_bias > 0 the bias arrays are malloc'ed and the
// caller releases them with erpc_sample_free(). Returns 1 on success.
int erpc_reader_sample(ErpcReader *r, SampleParams *p);
void erpc_sample_free(SampleParams *p);

#endif
