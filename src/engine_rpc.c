// engine_rpc.c — length-prefixed, endian-stable worker transport framing.
#include "engine_rpc.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}

void erpc_put_u32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v & 0xffu);
    p[1] = (unsigned char)((v >> 8) & 0xffu);
    p[2] = (unsigned char)((v >> 16) & 0xffu);
    p[3] = (unsigned char)((v >> 24) & 0xffu);
}

uint32_t erpc_get_u32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int erpc_encode_header(const ErpcHeader *h, unsigned char out[ERPC_HEADER_BYTES],
                       char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (!h || !out) {
        set_err(err, errcap, "erpc: header and output are required");
        return -1;
    }
    if (h->payload_len > ERPC_MAX_PAYLOAD) {
        set_err(err, errcap, "erpc: payload exceeds protocol maximum");
        return -1;
    }
    if (h->reserved != 0) {
        set_err(err, errcap, "erpc: reserved header field must be zero");
        return -1;
    }
    erpc_put_u32(out + 0, ERPC_MAGIC);
    out[4] = (unsigned char)(h->version & 0xffu);
    out[5] = (unsigned char)((h->version >> 8) & 0xffu);
    out[6] = (unsigned char)(h->type & 0xffu);
    out[7] = (unsigned char)((h->type >> 8) & 0xffu);
    erpc_put_u32(out + 8, h->flags);
    erpc_put_u32(out + 12, h->request_id);
    erpc_put_u32(out + 16, h->payload_len);
    erpc_put_u32(out + 20, h->reserved);
    return 0;
}

int erpc_decode_header(const unsigned char in[ERPC_HEADER_BYTES], ErpcHeader *out,
                       char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (!in || !out) {
        set_err(err, errcap, "erpc: header input and output are required");
        return -1;
    }
    uint32_t magic = erpc_get_u32(in + 0);
    if (magic != ERPC_MAGIC) {
        set_err(err, errcap, "erpc: bad frame magic");
        return -1;
    }
    ErpcHeader h;
    memset(&h, 0, sizeof h);
    h.version = (uint16_t)((uint16_t)in[4] | ((uint16_t)in[5] << 8));
    h.type = (uint16_t)((uint16_t)in[6] | ((uint16_t)in[7] << 8));
    h.flags = erpc_get_u32(in + 8);
    h.request_id = erpc_get_u32(in + 12);
    h.payload_len = erpc_get_u32(in + 16);
    h.reserved = erpc_get_u32(in + 20);
    if (h.version != ERPC_VERSION) {
        set_err(err, errcap, "erpc: unsupported protocol version");
        return -1;
    }
    if (h.reserved != 0) {
        set_err(err, errcap, "erpc: reserved header field is not zero");
        return -1;
    }
    if (h.payload_len > ERPC_MAX_PAYLOAD) {
        set_err(err, errcap, "erpc: payload exceeds protocol maximum");
        return -1;
    }
    *out = h;
    return 0;
}

// 1 = complete, 0 = EOF, -1 = error. `*got` reports how many bytes arrived
// so callers can tell clean EOF from a truncated header/payload.
static int read_exact(int fd, void *buf, size_t n, size_t *got, char *err,
                      size_t errcap) {
    unsigned char *p = buf;
    size_t have = 0;
    while (have < n) {
        ssize_t r = read(fd, p + have, n - have);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (err && errcap)
                snprintf(err, errcap, "erpc: read failed: %s", strerror(errno));
            *got = have;
            return -1;
        }
        if (r == 0) break;
        have += (size_t)r;
    }
    *got = have;
    return have == n ? 1 : 0;
}

static int write_all(int fd, const unsigned char *p, size_t n, char *err,
                     size_t errcap) {
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = write(fd, p + sent, n - sent);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (err && errcap)
                snprintf(err, errcap, "erpc: write failed: %s", strerror(errno));
            return -1;
        }
        if (w == 0) {
            set_err(err, errcap, "erpc: write returned zero");
            return -1;
        }
        sent += (size_t)w;
    }
    return 0;
}

int erpc_write_frame(int fd, uint16_t type, uint32_t flags, uint32_t request_id,
                     const void *payload, uint32_t payload_len,
                     char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (payload_len > 0 && !payload) {
        set_err(err, errcap, "erpc: payload pointer is missing");
        return -1;
    }
    if (payload_len > ERPC_MAX_PAYLOAD) {
        set_err(err, errcap, "erpc: payload exceeds protocol maximum");
        return -1;
    }
    ErpcHeader h;
    memset(&h, 0, sizeof h);
    h.type = type;
    h.version = ERPC_VERSION;
    h.flags = flags;
    h.request_id = request_id;
    h.payload_len = payload_len;
    unsigned char hdr[ERPC_HEADER_BYTES];
    if (erpc_encode_header(&h, hdr, err, errcap)) return -1;
    if (write_all(fd, hdr, sizeof hdr, err, errcap)) return -1;
    // An empty payload still emits only the header; keeping the payload write
    // separate means the common zero-length control frame never touches it.
    if (payload_len && write_all(fd, payload, payload_len, err, errcap))
        return -1;
    return 0;
}

int erpc_read_frame(int fd, ErpcHeader *out, void **payload,
                    char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (!out || !payload) {
        set_err(err, errcap, "erpc: output pointers are required");
        return -1;
    }
    *payload = NULL;
    unsigned char hdr[ERPC_HEADER_BYTES];
    size_t got = 0;
    int rr = read_exact(fd, hdr, sizeof hdr, &got, err, errcap);
    if (rr < 0) return -1;
    if (got == 0) return 0;                 // clean EOF between frames
    if (rr == 0) {
        set_err(err, errcap, "erpc: truncated frame header");
        return -1;
    }
    ErpcHeader h;
    if (erpc_decode_header(hdr, &h, err, errcap)) return -1;
    void *body = NULL;
    if (h.payload_len > 0) {
        body = malloc(h.payload_len);
        if (!body) {
            set_err(err, errcap, "erpc: out of memory for payload");
            return -1;
        }
        rr = read_exact(fd, body, h.payload_len, &got, err, errcap);
        if (rr <= 0) {
            if (rr == 0)
                set_err(err, errcap, "erpc: truncated frame payload");
            free(body);
            return -1;
        }
    }
    *out = h;
    *payload = body;
    return 1;
}
