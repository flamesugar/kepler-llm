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

// ---- payload builders -----------------------------------------------------

void erpc_writer_init(ErpcWriter *w, void *buf, size_t cap) {
    if (!w) return;
    w->buf = buf;
    w->cap = cap;
    w->len = 0;
    w->err = buf == NULL && cap > 0;
}

static int ew_room(ErpcWriter *w, size_t n) {
    if (!w || w->err) return 0;
    if (n > w->cap - w->len) { w->err = 1; return 0; }
    return 1;
}

void erpc_writer_u32(ErpcWriter *w, uint32_t v) {
    if (!ew_room(w, 4)) return;
    erpc_put_u32(w->buf + w->len, v);
    w->len += 4;
}

void erpc_writer_i32(ErpcWriter *w, int32_t v) {
    erpc_writer_u32(w, (uint32_t)v);
}

void erpc_writer_u64(ErpcWriter *w, uint64_t v) {
    erpc_writer_u32(w, (uint32_t)(v & 0xffffffffu));
    erpc_writer_u32(w, (uint32_t)(v >> 32));
}

void erpc_writer_f32(ErpcWriter *w, float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof bits);
    erpc_writer_u32(w, bits);
}

void erpc_writer_bytes(ErpcWriter *w, const void *p, uint32_t n) {
    if (!ew_room(w, (size_t)n)) return;
    if (n && !p) { w->err = 1; return; }
    if (n) memcpy(w->buf + w->len, p, n);
    w->len += n;
}

void erpc_writer_str(ErpcWriter *w, const char *s) {
    size_t n = s ? strlen(s) : 0;
    if (n > UINT32_MAX) { if (w) w->err = 1; return; }
    erpc_writer_u32(w, (uint32_t)n);
    erpc_writer_bytes(w, s, (uint32_t)n);
}

void erpc_writer_tokens(ErpcWriter *w, const int *ids, uint32_t n) {
    if (n > 0 && !ids) { if (w) w->err = 1; return; }
    erpc_writer_u32(w, n);
    for (uint32_t i = 0; i < n; i++) erpc_writer_u32(w, (uint32_t)ids[i]);
}

void erpc_reader_init(ErpcReader *r, const void *buf, size_t len) {
    if (!r) return;
    r->buf = buf;
    r->len = len;
    r->off = 0;
    r->err = buf == NULL && len > 0;
}

static const unsigned char *er_room(ErpcReader *r, size_t n) {
    if (!r || r->err) return NULL;
    if (n > r->len - r->off) { r->err = 1; return NULL; }
    const unsigned char *p = r->buf + r->off;
    r->off += n;
    return p;
}

uint32_t erpc_reader_u32(ErpcReader *r) {
    const unsigned char *p = er_room(r, 4);
    return p ? erpc_get_u32(p) : 0;
}

int32_t erpc_reader_i32(ErpcReader *r) {
    return (int32_t)erpc_reader_u32(r);
}

uint64_t erpc_reader_u64(ErpcReader *r) {
    uint64_t lo = erpc_reader_u32(r);
    uint64_t hi = erpc_reader_u32(r);
    return lo | (hi << 32);
}

float erpc_reader_f32(ErpcReader *r) {
    uint32_t bits = erpc_reader_u32(r);
    float v = 0;
    memcpy(&v, &bits, sizeof v);
    return v;
}

const unsigned char *erpc_reader_bytes(ErpcReader *r, uint32_t n) {
    return er_room(r, (size_t)n);
}

int erpc_reader_str(ErpcReader *r, char *out, size_t outcap) {
    uint32_t n = erpc_reader_u32(r);
    if (!r || r->err) return 0;
    const unsigned char *p = erpc_reader_bytes(r, n);
    if (!p) return 0;
    if ((size_t)n + 1 > outcap) { r->err = 1; return 0; }
    if (memchr(p, 0, n)) { r->err = 1; return 0; }
    if (out && outcap) {
        memcpy(out, p, n);
        out[n] = 0;
    }
    return 1;
}

int erpc_reader_tokens(ErpcReader *r, int *out, int cap) {
    uint32_t n = erpc_reader_u32(r);
    if (!r || r->err || n > (uint32_t)cap || (n > 0 && !out)) {
        if (r) r->err = 1;
        return -1;
    }
    for (uint32_t i = 0; i < n; i++) out[i] = (int)erpc_reader_i32(r);
    return r->err ? -1 : (int)n;
}

int erpc_writer_sample(ErpcWriter *w, const SampleParams *p) {
    if (!w || !p) return -1;
    if (p->n_bias > 0 && (!p->bias_ids || !p->bias_vals)) return -1;
    erpc_writer_f32(w, p->temp);
    erpc_writer_i32(w, p->top_k);
    erpc_writer_f32(w, p->top_p);
    erpc_writer_f32(w, p->min_p);
    erpc_writer_f32(w, p->repeat_penalty);
    erpc_writer_i32(w, p->repeat_last);
    erpc_writer_u64(w, p->seed);
    erpc_writer_u32(w, (uint32_t)p->n_bias);
    for (int i = 0; i < p->n_bias; i++) erpc_writer_i32(w, p->bias_ids[i]);
    for (int i = 0; i < p->n_bias; i++) erpc_writer_f32(w, p->bias_vals[i]);
    return w->err ? -1 : 0;
}

int erpc_reader_sample(ErpcReader *r, SampleParams *p) {
    if (!r || !p) return 0;
    memset(p, 0, sizeof *p);
    p->temp = erpc_reader_f32(r);
    p->top_k = erpc_reader_i32(r);
    p->top_p = erpc_reader_f32(r);
    p->min_p = erpc_reader_f32(r);
    p->repeat_penalty = erpc_reader_f32(r);
    p->repeat_last = erpc_reader_i32(r);
    p->seed = erpc_reader_u64(r);
    int n = (int)erpc_reader_u32(r);
    if (r->err || n < 0) return 0;
    if (n == 0) return 1;
    // Reject an implausible count before allocating; each entry is two 4-byte
    // fields, so the frame length already bounds it, but this keeps a bad
    // peer from asking for a huge allocation.
    if ((uint32_t)n > (r->len - r->off) / 8) { r->err = 1; return 0; }
    int *ids = malloc((size_t)n * sizeof *ids);
    float *vals = malloc((size_t)n * sizeof *vals);
    if (!ids || !vals) { free(ids); free(vals); r->err = 1; return 0; }
    for (int i = 0; i < n; i++) ids[i] = erpc_reader_i32(r);
    for (int i = 0; i < n; i++) vals[i] = erpc_reader_f32(r);
    if (r->err) { free(ids); free(vals); return 0; }
    p->bias_ids = ids;
    p->bias_vals = vals;
    p->n_bias = n;
    return 1;
}

void erpc_sample_free(SampleParams *p) {
    if (!p) return;
    free((void *)p->bias_ids);
    free((void *)p->bias_vals);
    p->bias_ids = NULL;
    p->bias_vals = NULL;
    p->n_bias = 0;
}
