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

#endif
