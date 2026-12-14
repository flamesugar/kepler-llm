// test_tts — the VITS tokenizer contract, no model and no onnxruntime.
//
// The reference normaliser lowercases, drops characters that are not in the
// vocabulary, trims spaces, and puts the filler id 0 before every character.
// "привет" must therefore become 0,22,0,26,0,33,0,41,0,37,0,40 — the exact
// ids the ORT dump used.
#include "tts.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static const char *vocab_json =
    "{\n"
    "  \" \": 1,\n"
    "  \"п\": 22,\n"
    "  \"р\": 26,\n"
    "  \"и\": 33,\n"
    "  \"в\": 41,\n"
    "  \"е\": 37,\n"
    "  \"т\": 40,\n"
    "  \"ж\": 16\n"
    "}\n";

static int same_ids(int64_t *ids, size_t n, const int64_t *want, size_t wn) {
    if (n != wn) return 0;
    for (size_t i = 0; i < n; i++) if (ids[i] != want[i]) return 0;
    return 1;
}

int main(void) {
    char path[] = "/tmp/kepler-tts-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) { printf("FAIL temp vocab\n"); return 1; }
    if (write(fd, vocab_json, strlen(vocab_json)) != (ssize_t)strlen(vocab_json)) {
        close(fd); unlink(path); printf("FAIL temp vocab write\n"); return 1;
    }
    close(fd);

    char err[256] = {0};
    int64_t *ids = NULL;
    size_t n = 0;
    const int64_t want[12] = { 0, 22, 0, 26, 0, 33, 0, 41, 0, 37, 0, 40 };

    int rc = tts_tokenize(path, "привет", &ids, &n, err, sizeof err);
    check(rc == 0 && same_ids(ids, n, want, 12), "tokenize: привет ids");
    free(ids); ids = NULL;

    rc = tts_tokenize(path, "  ПРИВЕТ  ", &ids, &n, err, sizeof err);
    check(rc == 0 && same_ids(ids, n, want, 12), "tokenize: lowercases and trims");
    free(ids); ids = NULL;

    rc = tts_tokenize(path, "п!р", &ids, &n, err, sizeof err);
    {
        const int64_t want2[4] = { 0, 22, 0, 26 };
        check(rc == 0 && same_ids(ids, n, want2, 4), "tokenize: drops unsupported");
    }
    free(ids); ids = NULL;

    rc = tts_tokenize(path, "   ", &ids, &n, err, sizeof err);
    check(rc != 0 && ids == NULL && err[0], "tokenize: empty text is an error");
    ids = NULL;

    rc = tts_tokenize(path, "!!!", &ids, &n, err, sizeof err);
    check(rc != 0 && ids == NULL, "tokenize: no speakable characters is an error");

    unlink(path);
    printf(fails ? "test_tts: %d failure(s)\n" : "test_tts: all checks passed\n", fails);
    return fails ? 1 : 0;
}
