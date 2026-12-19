// serve_internal.h — shared state between serve.c and its endpoint modules.
#ifndef SERVE_INTERNAL_H
#define SERVE_INTERNAL_H

#include "slot_pool.h"
#include "asr.h"
#include "tts.h"
#include <stddef.h>

// Admission-control pool shared by the LLM, vision, ASR and TTS residents.
extern SlotPool *g_pool;

// Lazily loaded audio residents (owned by serve_audio.c, inspected by prewarm
// and shutdown in serve.c).
extern AsrEngine *g_asr;
extern int g_asr_tried;
extern TtsEngine *g_tts;
extern int g_tts_tried;
AsrEngine *serve_asr(void);
TtsEngine *serve_tts(void);
void asr_cost_refresh(void);

int handle_transcriptions(int fd, const char *head, const char *body,
                          size_t blen);
int handle_speech(int fd, const char *body, size_t blen);

#endif
