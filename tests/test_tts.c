// test_tts — the VITS tokenizer contract, no model and no onnxruntime.
//
// The reference normaliser lowercases, drops characters that are not in the
// vocabulary, trims spaces, and puts the filler id 0 before every character
// and after the last one (regex (?=.)|(?<!^)$). A trailing space token then
// closes the utterance on a word boundary, so the final vowel is not faded
// out. "привет" must therefore become
// 0,22,0,26,0,33,0,41,0,37,0,40,0,1,0; without the trailing 0 the model
// swallows the final phone, and without the space it swallows a final vowel.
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
    "  \"ж\": 16,\n"
    "  \"а\": 8\n"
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
    const int64_t want[15] = { 0, 22, 0, 26, 0, 33, 0, 41, 0, 37, 0, 40, 0, 1, 0 };

    int rc = tts_tokenize(path, "привет", &ids, &n, err, sizeof err);
    check(rc == 0 && same_ids(ids, n, want, 15), "tokenize: привет ids with the word boundary");
    free(ids); ids = NULL;

    rc = tts_tokenize(path, "  ПРИВЕТ  ", &ids, &n, err, sizeof err);
    check(rc == 0 && same_ids(ids, n, want, 15), "tokenize: lowercases and trims");
    free(ids); ids = NULL;

    rc = tts_tokenize(path, "п!р", &ids, &n, err, sizeof err);
    {
        const int64_t want2[7] = { 0, 22, 0, 26, 0, 1, 0 };
        check(rc == 0 && same_ids(ids, n, want2, 7), "tokenize: drops unsupported");
    }
    free(ids); ids = NULL;

    rc = tts_tokenize(path, "ё", &ids, &n, err, sizeof err);
    {
        // "ё" folds to "е", a vowel: the utterance ends on the space alone.
        const int64_t want3[4] = { 0, 37, 0, 1 };
        check(rc == 0 && same_ids(ids, n, want3, 4), "tokenize: ё folds to е");
    }
    free(ids); ids = NULL;

    rc = tts_tokenize(path, "а", &ids, &n, err, sizeof err);
    {
        // Vowel-final text ends on the space: no filler after it, or the
        // model renders that "ч" and stretches the vowel.
        const int64_t want4[4] = { 0, 8, 0, 1 };
        check(rc == 0 && same_ids(ids, n, want4, 4), "tokenize: vowel-final tail");
    }
    free(ids); ids = NULL;

    rc = tts_tokenize(path, "   ", &ids, &n, err, sizeof err);
    check(rc != 0 && ids == NULL && err[0], "tokenize: empty text is an error");
    ids = NULL;

    rc = tts_tokenize(path, "!!!", &ids, &n, err, sizeof err);
    check(rc != 0 && ids == NULL, "tokenize: no speakable characters is an error");

    // Numbers are spelled out before the normaliser: the graph was trained
    // on Russian words, and the four digit tokens it happens to know are read
    // as noise ("в 2026 году" was unintelligible, the spelled form was not).
    {
        char npath[] = "/tmp/kepler-tts-num-XXXXXX";
        int nfd = mkstemp(npath);
        const char *letters = "абвгдежзийклмнопрстуфхцчшщъыьэюя";
        char json[2048];
        int jn = snprintf(json, sizeof json, "{\n  \" \": 1");
        unsigned id = 2;
        for (const char *c = letters; *c && jn > 0 && (size_t)jn + 32 < sizeof json;
             c += 2)
            jn += snprintf(json + jn, sizeof json - (size_t)jn,
                           ",\n  \"%.2s\": %u", c, id++);
        snprintf(json + jn, sizeof json - (size_t)jn, "\n}\n");
        int wrote = nfd >= 0 &&
                    write(nfd, json, strlen(json)) == (ssize_t)strlen(json);
        if (nfd >= 0) close(nfd);

        struct { const char *digits, *words; } cases[] = {
            { "0", "ноль" },
            { "42", "сорок два" },
            { "1000", "одна тысяча" },
            { "2026", "две тысячи двадцать шесть" },
            { "3 книги", "три книги" },
            { "1234567", "один миллион двести тридцать четыре тысячи "
                         "пятьсот шестьдесят семь" }
        };
        if (wrote) {
            for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
                int64_t *a = NULL, *b = NULL;
                size_t na = 0, nb = 0;
                char e1[128] = "", e2[128] = "";
                int r1 = tts_tokenize(npath, cases[c].digits, &a, &na, e1, sizeof e1);
                int r2 = tts_tokenize(npath, cases[c].words, &b, &nb, e2, sizeof e2);
                check(r1 == 0 && r2 == 0 && same_ids(a, na, b, nb),
                      "tokenize: digits are spelled out");
                free(a);
                free(b);
            }
        } else {
            check(0, "tokenize: digits are spelled out (temp vocab)");
        }
        unlink(npath);
    }

    // Grapheme exports (utrobinmv ru voices) carry "+" before the stressed
    // vowel and a real "ё". The profile is picked from the vocabulary: a "+"
    // means the MMS normaliser must NOT fold ё and must not append a space
    // token, because those graphs are trained on the bare interleaving.
    {
        char gpath[] = "/tmp/kepler-tts-gr-XXXXXX";
        int gfd = mkstemp(gpath);
        const char *gjson = "{\n  \" \": 1,\n  \"п\": 2,\n  \"ё\": 3,\n"
                            "  \"+\": 4,\n  \"с\": 5\n}\n";
        int wrote = gfd >= 0 &&
                    write(gfd, gjson, strlen(gjson)) == (ssize_t)strlen(gjson);
        if (gfd >= 0) close(gfd);
        if (wrote) {
            rc = tts_tokenize(gpath, "пё+с", &ids, &n, err, sizeof err);
            const int64_t wantg[9] = { 0, 2, 0, 3, 0, 4, 0, 5, 0 };
            check(rc == 0 && same_ids(ids, n, wantg, 9),
                  "tokenize: grapheme profile keeps ё and stress, no space tail");
            free(ids); ids = NULL;
        } else {
            check(0, "tokenize: grapheme profile (temp vocab)");
        }
        unlink(gpath);
    }

    unlink(path);
    printf(fails ? "test_tts: %d failure(s)\n" : "test_tts: all checks passed\n", fails);
    return fails ? 1 : 0;
}
