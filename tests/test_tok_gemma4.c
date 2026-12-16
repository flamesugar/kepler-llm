// test_tok_gemma4.c — gemma4 (SPM-style) tokenizer coverage.
//
// Builds a tiny gemma4 GGUF vocabulary with the ▁ word marker, three merges,
// newline tokens, <0xXX> byte tokens and a control token, then checks
// encoding, the space escaping, byte fallback, the newline shortcut, BOS
// forcing and detokenization.
#include "tokenizer.h"
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>

static int fails;
#define CK(cond, msg) do { if (!(cond)) { printf("FAIL %s\n", msg); fails++; } else printf("PASS %s\n", msg); } while (0)

static void w8(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void w4(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wstr(FILE *f, const char *s) { uint64_t n = strlen(s); w8(f, n); fwrite(s, 1, n, f); }
static void wkv_str(FILE *f, const char *k, const char *v) { wstr(f, k); w4(f, 8); wstr(f, v); }
static void wkv_u32(FILE *f, const char *k, uint32_t v) { wstr(f, k); w4(f, 4); w4(f, v); }
static void wkv_bool(FILE *f, const char *k, int v) {
    wstr(f, k); w4(f, 7); unsigned char b = (unsigned char)v; fwrite(&b, 1, 1, f);
}
static void wkv_arr_str(FILE *f, const char *k, const char **v, int n) {
    wstr(f, k); w4(f, 9); w4(f, 8); w8(f, (uint64_t)n);
    for (int i = 0; i < n; i++) wstr(f, v[i]);
}
static void wkv_arr_u32(FILE *f, const char *k, const uint32_t *v, int n) {
    wstr(f, k); w4(f, 9); w4(f, 4); w8(f, (uint64_t)n);
    for (int i = 0; i < n; i++) w4(f, v[i]);
}

static char path[] = "/tmp/kllm_tok_gemma4_XXXXXX";

int main(void) {
    enum { NV = 269 };
    const char *toks[NV];
    uint32_t types[NV];
    char byte_buf[256][8];
    for (int b = 0; b < 256; b++) {
        snprintf(byte_buf[b], sizeof byte_buf[b], "<0x%02X>", b);
    }
    toks[0] = "<pad>";   types[0] = 3;
    toks[1] = "<eos>";   types[1] = 3;
    toks[2] = "<bos>";   types[2] = 3;
    toks[3] = "<unk>";   types[3] = 2;
    toks[4] = "\xE2\x96\x81";        types[4] = 1;
    toks[5] = "a";       types[5] = 1;
    toks[6] = "b";       types[6] = 1;
    toks[7] = "\xE2\x96\x81" "a";    types[7] = 1;
    toks[8] = "\xE2\x96\x81" "ab";   types[8] = 1;
    toks[9] = "\n";      types[9] = 1;
    toks[10] = "\n\n";   types[10] = 1;
    toks[11] = "ab";     types[11] = 1;
    for (int b = 0; b < 256; b++) { toks[12 + b] = byte_buf[b]; types[12 + b] = 6; }
    toks[268] = "<|think|>"; types[268] = 3;

    const char *merges[3] = {
        "\xE2\x96\x81 a",
        "\xE2\x96\x81" "a b",
        "a b",
    };

    int fd = mkstemp(path);
    if (fd < 0) { perror("mkstemp"); return 1; }
    FILE *f = fdopen(fd, "wb");
    if (!f) { perror("fdopen"); return 1; }

    fwrite("GGUF", 1, 4, f);
    w4(f, 3);
    w8(f, 0);           // no tensors
    w8(f, 10);          // kv count
    wkv_str(f, "general.architecture", "gemma4");
    wkv_str(f, "tokenizer.ggml.model", "gemma4");
    wkv_arr_str(f, "tokenizer.ggml.tokens", toks, NV);
    wkv_arr_str(f, "tokenizer.ggml.merges", merges, 3);
    wkv_arr_u32(f, "tokenizer.ggml.token_type", types, NV);
    wkv_u32(f, "tokenizer.ggml.eos_token_id", 1);
    wkv_u32(f, "tokenizer.ggml.bos_token_id", 2);
    wkv_u32(f, "tokenizer.ggml.unknown_token_id", 3);
    wkv_u32(f, "tokenizer.ggml.padding_token_id", 0);
    wkv_bool(f, "tokenizer.ggml.add_bos_token", 0);   // must be forced on
    long pos = ftell(f);
    while (pos % 32) { fputc(0, f); pos++; }
    fclose(f);

    GgufFile g;
    if (gguf_open(&g, path)) { printf("FAIL gguf_open: %s\n", gguf_error(&g)); unlink(path); return 1; }
    Tokenizer *t = tok_load(&g);
    if (!t) { printf("FAIL tok_load\n"); gguf_close(&g); unlink(path); return 1; }

    CK(tok_n_vocab(t) == NV, "vocab size");
    CK(tok_add_bos(t) == 1, "BOS forced on for gemma4");
    CK(tok_eos(t) == 1 && tok_bos(t) == 2, "special ids");

    int ids[64];
    int n = tok_encode(t, "ab a\n\n", ids, 64, 1);
    CK(n == 3 && ids[0] == 11 && ids[1] == 7 && ids[2] == 10,
       "escape + merges + newline run token");

    n = tok_encode(t, "a", ids, 64, 1);
    CK(n == 1 && ids[0] == 5, "single codepoint");

    n = tok_encode(t, "<|think|> ab", ids, 64, 1);
    CK(n == 2 && ids[0] == 268 && ids[1] == 8, "special token is not escaped");

    n = tok_encode(t, "<|think|>", ids, 64, 0);
    CK(n > 1 && ids[0] != 268, "parse_special=0 keeps the literal text");

    const char snowman[] = "\xE2\x98\x83";   // ☃, not in the vocab
    n = tok_encode(t, snowman, ids, 64, 1);
    CK(n == 3 && ids[0] == 12 + 0xE2 && ids[1] == 12 + 0x98 && ids[2] == 12 + 0x83,
       "unknown codepoint falls back to <0xXX> bytes");

    n = tok_encode(t, "ab a\n\n\xE2\x98\x83", ids, 64, 1);
    CK(n == 6, "mixed text encodes");
    char out[64];
    int o = 0;
    for (int i = 0; i < n; i++) {
        char piece[16];
        int pl = tok_piece(t, ids[i], piece, sizeof piece);
        if (pl < 0 || o + pl >= (int)sizeof out) { o = -1; break; }
        memcpy(out + o, piece, (size_t)pl);
        o += pl;
    }
    CK(o > 0 && !memcmp(out, "ab a\n\n\xE2\x98\x83", (size_t)o), "detokenizes back to the input");

    const unsigned char *bytes = NULL;
    int bl = tok_token_bytes(t, 7, &bytes);
    CK(bl == 2 && bytes && bytes[0] == ' ' && bytes[1] == 'a', "▁ is shown as a space");

    CK(tok_is_eog(t, 1), "<eos> is an end-of-generation token");
    CK(!tok_is_eog(t, 5), "plain tokens are not EOG");

    tok_free(t);
    gguf_close(&g);
    unlink(path);
    printf(fails ? "test_tok_gemma4: FAIL (%d)\n" : "test_tok_gemma4: ok\n", fails);
    return fails ? 1 : 0;
}
