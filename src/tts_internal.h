// tts_internal.h — private text/vocab frontend shared by tts.c and
// tts_text.c. Public TTS API stays in include/tts.h.
#ifndef KEPLER_TTS_INTERNAL_H
#define KEPLER_TTS_INTERNAL_H

#include "tts.h"
#include <stddef.h>
#include <stdint.h>

#define TTS_MAX_CHARS    1024
#define TTS_MAX_VOCAB    4096
#define TTS_KEY_MAX      16

typedef struct {
    char key[TTS_KEY_MAX];
    int id;
} TtsTok;

typedef struct {
    TtsTok *v;
    int n;
} TtsVocab;

// Small file reader shared with config_rate() in tts.c.
char *tts_read_text(const char *path, size_t *size, char *err, size_t cap);

// Vocabulary and normaliser frontend (tts_text.c).
int  tts_vocab_load(const char *path, TtsVocab *v, char *err, size_t cap);
void tts_vocab_free(TtsVocab *v);
int  tts_vocab_is_mms(const TtsVocab *v);
int  tts_text_to_ids(const TtsVocab *v, const char *text, int mms,
                     int64_t **out, size_t *n, char *err, size_t cap);

#endif
