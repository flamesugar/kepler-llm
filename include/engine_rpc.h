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
// types are built on the helpers here.
#ifndef KEPLER_ENGINE_RPC_H
#define KEPLER_ENGINE_RPC_H

#include <stddef.h>
#include <stdint.h>

#define ERPC_MAGIC        0x4350524bu   // "KRPC" in little-endian bytes
#define ERPC_VERSION      1u
#define ERPC_HEADER_BYTES 24u
#define ERPC_MAX_PAYLOAD  (64u * 1024u * 1024u)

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

#endif
