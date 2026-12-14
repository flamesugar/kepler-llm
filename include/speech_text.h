// speech_text.h — markdown flattening and sentence splitting for the voice.
//
// Pure text: no model and no audio. Both the chat frontend and the HTTP
// server use it, so a spoken reply and "/v1/audio/speech" are cut the same
// way: code blocks and tables are announced instead of read, long sentences
// are chunked so the vocoder never gets a minute of text at once.
#ifndef KEPLER_SPEECH_TEXT_H
#define KEPLER_SPEECH_TEXT_H

// Flatten markdown into speakable plain text; returns a malloc'd string.
char *speech_prepare(const char *markdown, const char *lang);

// Split into NULL-terminated sentences (free with speech_free). NULL means
// out of memory; a non-NULL empty vector means "nothing to say".
char **speech_sentences(const char *markdown, const char *lang, int *n);
// The splitter alone, for text that is already plain (the HTTP API): no
// markdown pass, so "**x**" is spoken as written.
char **speech_split(const char *plain, int *n);

void speech_free(char **v, int n);

// Merge chunks shorter than `min` characters into a neighbour, in place.
// The voice model clips or silences very short fragments even when the
// reference runtime is fed the same ids, so short pieces are joined before
// synthesis instead of being padded inside the tokenizer.
void speech_merge_short(char **v, int *n, int min);

#endif
