// chat_internal.h — declarations shared between the chat frontend modules.
//
// tools/chat.c is split by responsibility (see AGENT.md §3.6 and
// PLAN-DRAFT §9). Everything here is frontend-private: the engine API stays
// in include/kepler.h, never here.
#ifndef KEPLER_CHAT_INTERNAL_H
#define KEPLER_CHAT_INTERNAL_H

#include "chat_config.h"
#include "lineedit.h"
#include "chat_ui.h"

// Transcript output: plain stdout when piped, the live UI when interactive.
int chat_log(const char *fmt, ...);

// Voice input for --mic. `cfg` supplies asr_model / asr_cmd / asr_auto_pull;
// environment variables override it. Models are managed explicitly with
// chat_voice_asr_list() / chat_voice_asr_pull().
char *chat_voice_record(int max_ms, const ChatConfig *cfg);
// Interactive variant: `stop_poll(ctx)` returning non-zero ends capture
// before the silence timeout (second Ctrl+G in the REPL).
char *chat_voice_record_ex(int max_ms, const ChatConfig *cfg,
                           int (*stop_poll)(void *), void *ctx);
// Push-to-talk with live transcription: while the key is held, windowed
// native ASR calls `on_partial(ctx, text)` on the caller's thread with the
// growing transcript. The returned final transcript still comes from one
// full-clip pass, so it stays exact.
char *chat_voice_record_stream(int max_ms, const ChatConfig *cfg,
                               int (*stop_poll)(void *), void *ctx,
                               void (*on_partial)(void *, const char *),
                               void *pctx);

// Live dictation preview in the input line (tools/chat_voice_preview.c):
// begin snapshots the current line, show() renders base+partial in the UI
// (also usable as the on_partial callback), end() restores the base line
// without drawing so the caller can insert the final transcript in one frame.
void *chat_voice_preview_begin(LineEdit *e, ChatUI *ui);
void  chat_voice_preview_show(void *vp, const char *text);
void  chat_voice_preview_end(void *vp);
char *chat_voice_transcribe(const char *wav, const ChatConfig *cfg);
int chat_voice_asr_list(const ChatConfig *cfg);
int chat_voice_asr_pull(const ChatConfig *cfg, const char *model);

// Spoken replies (tools/chat_speak.c). The text side — markdown flattening
// and sentence splitting — lives in include/speech_text.h so the HTTP server
// cuts sentences the same way.
#include "speech_text.h"

// Queue a reply for background synthesis + playback: 0 queued, 1 busy or
// empty, -1 thread failure. Errors inside the worker go to stderr as "speak:".
int chat_speak_play(const ChatConfig *cfg, const char *text);
int chat_speak_stop(void);          // 1 if something was playing or queued
int chat_speak_busy(void);
void chat_speak_wait(void);         // block until idle (one-shot mode)
void chat_speak_shutdown(void);     // stop and join the worker (safe twice)

#endif
