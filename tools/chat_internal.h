// chat_internal.h — declarations shared between the chat frontend modules.
//
// tools/chat.c is split by responsibility (see AGENT.md §3.6 and
// PLAN-DRAFT §9). Everything here is frontend-private: the engine API stays
// in include/kepler.h, never here.
#ifndef KEPLER_CHAT_INTERNAL_H
#define KEPLER_CHAT_INTERNAL_H

#include "chat_config.h"

// Transcript output: plain stdout when piped, the live UI when interactive.
int chat_log(const char *fmt, ...);

// Voice input for --mic. `cfg` supplies asr_model / asr_cmd / asr_auto_pull;
// environment variables override it. Models are managed explicitly with
// chat_voice_asr_list() / chat_voice_asr_pull().
char *chat_voice_record(int max_ms, const ChatConfig *cfg);
char *chat_voice_transcribe(const char *wav, const ChatConfig *cfg);
int chat_voice_asr_list(const ChatConfig *cfg);
int chat_voice_asr_pull(const ChatConfig *cfg, const char *model);

// Spoken replies (tools/chat_speak.c). `chat_speak_prepare` flattens markdown
// into plain text for the voice; `chat_speak_sentences` goes one step further
// and returns NULL-terminated sentence strings (caller frees with
// chat_speak_free). Both take "en"/"ru" for the spoken table/code phrases.
char *chat_speak_prepare(const char *markdown, const char *lang);
char **chat_speak_sentences(const char *markdown, const char *lang, int *n);
void chat_speak_free(char **v, int n);

// Merge chunks shorter than `min` characters into a neighbour, in place.
// The voice model clips or silences very short fragments even when the
// reference runtime is fed the same ids, so the splitter output is joined
// before synthesis rather than made longer by the tokenizer.
void chat_speak_merge_short(char **v, int *n, int min);

// Queue a reply for background synthesis + playback: 0 queued, 1 busy or
// empty, -1 thread failure. Errors inside the worker go to stderr as "speak:".
int chat_speak_play(const ChatConfig *cfg, const char *text);
int chat_speak_stop(void);          // 1 if something was playing or queued
int chat_speak_busy(void);
void chat_speak_wait(void);         // block until idle (one-shot mode)
void chat_speak_shutdown(void);     // stop and join the worker (safe twice)

#endif
