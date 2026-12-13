// chat_internal.h — declarations shared between the chat frontend modules.
//
// tools/chat.c is split by responsibility (see AGENT.md §3.6 and
// PLAN-DRAFT §9). Everything here is frontend-private: the engine API stays
// in include/kepler.h, never here.
#ifndef KEPLER_CHAT_INTERNAL_H
#define KEPLER_CHAT_INTERNAL_H

// Transcript output: plain stdout when piped, the live UI when interactive.
int chat_log(const char *fmt, ...);

// Voice input for --mic: record one turn, or transcribe a WAV file.
char *chat_voice_record(int max_ms);
char *chat_voice_transcribe(const char *wav);

#endif
