// test_engine_rpc — framing for the future engine-worker transport.
#include "engine_rpc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

int main(void) {
    char err[256];

    // Fixed little-endian wire layout, independent of host struct padding.
    ErpcHeader h = { .type = 0x1234, .version = ERPC_VERSION, .flags = ERPC_F_REPLY,
                     .request_id = 0xdeadbeefu, .payload_len = 0x01020304u,
                     .reserved = 0 };
    unsigned char wire[ERPC_HEADER_BYTES];
    check(erpc_encode_header(&h, wire, err, sizeof err) == 0 &&
          wire[0] == 'K' && wire[1] == 'R' && wire[2] == 'P' && wire[3] == 'C' &&
          wire[4] == 1 && wire[5] == 0 && wire[6] == 0x34 && wire[7] == 0x12 &&
          wire[8] == 1 && wire[9] == 0 && wire[10] == 0 && wire[11] == 0 &&
          wire[12] == 0xef && wire[13] == 0xbe && wire[14] == 0xad && wire[15] == 0xde &&
          wire[16] == 0x04 && wire[17] == 0x03 && wire[18] == 0x02 && wire[19] == 0x01 &&
          wire[20] == 0 && wire[21] == 0 && wire[22] == 0 && wire[23] == 0,
          "header encodes fixed 24-byte little-endian layout");
    ErpcHeader d;
    memset(&d, 0, sizeof d);
    check(erpc_decode_header(wire, &d, err, sizeof err) == 0 &&
          d.type == h.type && d.version == h.version && d.flags == h.flags &&
          d.request_id == h.request_id && d.payload_len == h.payload_len &&
          d.reserved == 0, "header decodes back identically");
    check(erpc_encode_header(&h, wire, err, sizeof err) == 0 &&
          erpc_get_u32(wire + 12) == 0xdeadbeefu &&
          erpc_get_u32(wire + 16) == 0x01020304u,
          "u32 helpers read the header fields");

    // Validation of malformed headers.
    unsigned char bad[ERPC_HEADER_BYTES];
    erpc_encode_header(&h, bad, err, sizeof err);
    bad[0] = 'X';
    check(erpc_decode_header(bad, &d, err, sizeof err) == -1 &&
          strstr(err, "magic") != NULL, "bad magic is rejected");
    erpc_encode_header(&h, bad, err, sizeof err);
    bad[4] = 2;
    check(erpc_decode_header(bad, &d, err, sizeof err) == -1 &&
          strstr(err, "version") != NULL, "unsupported version is rejected");
    erpc_encode_header(&h, bad, err, sizeof err);
    bad[20] = 1;
    check(erpc_decode_header(bad, &d, err, sizeof err) == -1 &&
          strstr(err, "reserved") != NULL, "nonzero reserved field is rejected");
    ErpcHeader big = h;
    big.payload_len = ERPC_MAX_PAYLOAD + 1;
    check(erpc_encode_header(&big, wire, err, sizeof err) == -1 &&
          strstr(err, "maximum") != NULL, "oversized payload cannot be encoded");
    big.version = ERPC_VERSION;
    // Encode with a valid max-ish header then mutate the length to test decode.
    ErpcHeader okh = h;
    okh.payload_len = 0;
    erpc_encode_header(&okh, bad, err, sizeof err);
    erpc_put_u32(bad + 16, ERPC_MAX_PAYLOAD + 1);
    check(erpc_decode_header(bad, &d, err, sizeof err) == -1 &&
          strstr(err, "maximum") != NULL, "oversized payload is rejected on decode");

    // Socket framing roundtrip, including empty payload and two back-to-back
    // frames in one stream.
    int sv[2];
    int sp = socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    check(sp == 0, "create socketpair");
    if (sp != 0) return 1;
    const char *msg = "hello worker";
    check(erpc_write_frame(sv[0], 10, 0, 7, msg, (uint32_t)strlen(msg), err, sizeof err) == 0,
          "write text frame");
    check(erpc_write_frame(sv[0], 11, ERPC_F_REPLY, 7, NULL, 0, err, sizeof err) == 0,
          "write empty reply frame");
    check(erpc_write_frame(sv[0], 12, ERPC_F_ERROR, 8, "bad\xff", 4, err, sizeof err) == 0,
          "write binary error payload");
    ErpcHeader rh;
    void *rp = NULL;
    check(erpc_read_frame(sv[1], &rh, &rp, err, sizeof err) == 1 &&
          rh.type == 10 && rh.request_id == 7 && rh.payload_len == strlen(msg) &&
          rp && memcmp(rp, msg, strlen(msg)) == 0, "read text frame intact");
    free(rp);
    rp = NULL;
    check(erpc_read_frame(sv[1], &rh, &rp, err, sizeof err) == 1 &&
          rh.type == 11 && (rh.flags & ERPC_F_REPLY) && rh.payload_len == 0 &&
          rp == NULL, "read empty frame without allocating payload");
    check(erpc_read_frame(sv[1], &rh, &rp, err, sizeof err) == 1 &&
          rh.type == 12 && (rh.flags & ERPC_F_ERROR) && rh.payload_len == 4 &&
          rp && memcmp(rp, "bad\xff", 4) == 0, "read binary payload intact");
    free(rp);
    rp = NULL;
    close(sv[0]);
    check(erpc_read_frame(sv[1], &rh, &rp, err, sizeof err) == 0 && rp == NULL,
          "clean EOF between frames returns 0");
    close(sv[1]);

    // Rejections and truncation on the read side.
    sp = socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    check(sp == 0, "second socketpair");
    check(erpc_write_frame(sv[0], 1, 0, 1, msg, ERPC_MAX_PAYLOAD + 1u, err, sizeof err) == -1 &&
          strstr(err, "maximum") != NULL, "writer rejects oversized payload");
    check(erpc_write_frame(sv[0], 1, 0, 1, NULL, 3, err, sizeof err) == -1 &&
          strstr(err, "missing") != NULL, "writer rejects missing payload pointer");

    // A truncated header (5 bytes then EOF) is an error, not a clean EOF.
    check(write(sv[0], "KRPC\x01", 5) == 5, "write partial header");
    close(sv[0]);
    check(erpc_read_frame(sv[1], &rh, &rp, err, sizeof err) == -1 &&
          strstr(err, "truncated frame header") != NULL, "truncated header is reported");
    close(sv[1]);

    sp = socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    check(sp == 0, "third socketpair");
    // Valid header claiming 100 bytes, then only 3 bytes and EOF.
    unsigned char hdr[ERPC_HEADER_BYTES];
    ErpcHeader ph = { .type = 1, .version = ERPC_VERSION, .payload_len = 100 };
    erpc_encode_header(&ph, hdr, err, sizeof err);
    check(write(sv[0], hdr, sizeof hdr) == (ssize_t)sizeof hdr &&
          write(sv[0], "abc", 3) == 3, "write header and partial payload");
    close(sv[0]);
    check(erpc_read_frame(sv[1], &rh, &rp, err, sizeof err) == -1 &&
          strstr(err, "truncated frame payload") != NULL && rp == NULL,
          "truncated payload is reported and freed");
    close(sv[1]);

    printf(fails ? "test_engine_rpc: %d FAILED\n" : "test_engine_rpc: all checks passed\n", fails);
    return fails ? 1 : 0;
}
