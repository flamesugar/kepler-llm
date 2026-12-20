// serve_internal.h — shared state between serve.c and its endpoint modules.
#ifndef SERVE_INTERNAL_H
#define SERVE_INTERNAL_H

#include "slot_pool.h"
#include "asr.h"
#include "tts.h"
#include "runtime.h"
#include "vision.h"
#include "serve_http.h"
#include "kl_util.h"
#include <limits.h>
#include <stddef.h>

// Admission-control pool shared by the LLM, vision, ASR and TTS residents.
extern SlotPool *g_pool;
extern Runtime *g_rt;
extern const char *g_model_name;
extern int g_ctx;
extern volatile int g_done;

typedef KlBuf SB;
typedef struct { char **v; int n, cap; } ImgTemps;

// Vision state owned by serve_image.c, inspected by startup/shutdown/prewarm.
extern VisionEngine *g_vis;
extern char g_mmproj[PATH_MAX];
int serve_vision_ensure(Runtime *rt);

void imgtemps_clear(ImgTemps *t);
char *msg_content(J *m, ImgTemps *t);
void append_images(J *m, ImgTemps *t, SB *b);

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

// Chat/generate/embeddings endpoints and snapshot/prefix cache (serve_chat.c).
void serve_chat_set_mode_arg(const char *arg);
void serve_chat_init(const char *model_file, Runtime *rt);
void serve_chat_shutdown(void);
const char *serve_prefix_dir(void);
int handle_generate(int fd, const char *body, size_t blen);
int handle_chat(int fd, const char *body, size_t blen);
int handle_openai_chat(int fd, const char *body, size_t blen);
int handle_completion(int fd, const char *body, size_t blen);
int handle_tokenize(int fd, const char *body, size_t blen);
int handle_props(int fd);
int handle_snapshot_save(int fd, const char *body, size_t blen);
int handle_snapshot_load(int fd, const char *body, size_t blen);
int handle_embed(int fd, const char *body, size_t blen, int mode);

// Shared server plumbing from serve.c.
uint64_t serve_now_ns(void);
int serve_connection(int c);

// Request queue / idle prewarm (serve_queue.c).
void serve_queue_configure(void);
int  serve_queue_start(void);
int  serve_queue_poll(void);
void serve_queue_accept(int fd);
void serve_queue_stop(void);

#endif
