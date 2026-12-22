// speech_text.h — markdown flattening and sentence splitting for the voice.
//
// Pure text: no model and no audio. Both the chat frontend and the HTTP
// server use it, so a spoken reply and "/v1/audio/speech" are cut the same
// way: code blocks and tables are announced instead of read, long sentences
// are chunked so the vocoder never gets a minute of text at once.
#ifndef KEPLER_SPEECH_TEXT_H
#define KEPLER_SPEECH_TEXT_H

#include <stddef.h>

// Flatten markdown into speakable plain text; returns a malloc'd string.
char *speech_prepare(const char *markdown, const char *lang);

// Split into NULL-terminated sentences (free with speech_free). NULL means
// out of memory; a non-NULL empty vector means "nothing to say".
char **speech_sentences(const char *markdown, const char *lang, int *n);
// The splitter alone, for text that is already plain (the HTTP API): no
// markdown pass, so "**x**" is spoken as written.
char **speech_split(const char *plain, int *n);

void speech_free(char **v, int n);

// Length of the prefix of raw streamed markdown that is ready to speak.
// Returns 0 while the caller should wait for more text; with finish != 0 the
// whole buffer is returned. Cuts at sentence or line boundaries outside
// fenced code blocks and keeps very short fragments together so the voice
// does not silence them. Pure text: no synthesis or playback.
size_t speech_stream_cut(const char *buf, size_t len, int finish);

// ---- hands-free voice ------------------------------------------------------

// Strip a leading wake word from an ASR transcript. `wake` is the configured
// wake word; an empty string accepts any speech and only strips one of the
// built-in forms (кеплер/kepler/джарвис/jarvis). Matching is case-insensitive,
// transliterates Latin ASR output to Cyrillic ("Kepler" == "кеплер"), ignores
// leading punctuation, and requires a word boundary. Returns a
// malloc'd request, or NULL when the text is empty or consists only of a wake
// word (or, for a non-empty `wake`, does not start with it).
char *speech_wake_strip(const char *text, const char *wake);

// True when `text` begins with the configured wake word (same case folding,
// Latin/Cyrillic transliteration, leading punctuation and word-boundary rules
// as speech_wake_strip), even if no request follows the word. An empty/NULL
// `wake` accepts any non-empty speech. Used to gate streaming hands-free
// partials before the full pass.
int speech_wake_match(const char *text, const char *wake);

// True when a wake-gated streaming partial already contains a request that
// looks semantically finished, so the hands-free endpoint may use a shorter
// silence probe instead of the full 4-second pause. Bare wake words,
// one-word fragments and phrases ending in a conjunction/preposition or
// comma return 0.
int speech_request_complete(const char *text, const char *wake);

// Classify an already stripped hands-free transcript: 0 = ordinary request,
// 1 = leave hands-free listening (стоп/stop/...), 2 = leave the session
// (выход/quit/...), 3 = replay the last answer (повтори/repeat/...).
int speech_voice_command(const char *text);

// Classify a spoken tool-approval answer: 1 = yes once, 2 = always for the
// session, 0 = no, -1 = not understood/empty. Case-insensitive (ru/en),
// punctuation-tolerant and deliberately conservative: anything ambiguous
// counts as not understood.
int speech_approval(const char *text);

// ---- spoken scheduler commands --------------------------------------------

typedef enum {
    SPEECH_SCHED_NONE = 0,
    SPEECH_SCHED_ADD,     // reminder: message at due, optional repeat every
    SPEECH_SCHED_LIST,    // list current reminders (and optionally history)
    SPEECH_SCHED_CANCEL   // cancel reminder id
} SpeechScheduleAction;

typedef struct {
    SpeechScheduleAction action;
    char *message;        // ADD: reminder text (malloc'd; may be empty)
    long long due;        // ADD: absolute deadline, Unix seconds
    long long every;      // ADD: repeat interval seconds, 0 = once
    long long id;         // CANCEL: reminder id
    int history;          // LIST: include firing history
} SpeechScheduleCmd;

// Parse a deterministic spoken reminder command (ru/en): add a reminder with
// a relative duration or a local time of day (including repeats), list
// reminders/history, or cancel by number. Returns 1 and fills *out when the
// text is recognised; 0 (with *out zeroed) lets unsupported or ambiguous
// phrasing fall through to the model. Pure text: `now` is the local clock.
int speech_schedule_command(const char *text, long long now,
                            SpeechScheduleCmd *out);
void speech_schedule_free(SpeechScheduleCmd *cmd);

// Merge chunks shorter than `min` characters into a neighbour, in place.
// The voice model clips or silences very short fragments even when the
// reference runtime is fed the same ids, so short pieces are joined before
// synthesis instead of being padded inside the tokenizer.
void speech_merge_short(char **v, int *n, int min);

#endif
