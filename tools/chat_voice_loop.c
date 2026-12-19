// chat_voice_loop.c — hands-free Jarvis loop for the interactive chat.
//
// Half-duplex on purpose: listen with the existing VAD capture, run one normal
// turn, wait for the background TTS to finish, then listen again. The
// microphone is closed while the answer is generated and spoken, so the model
// never records its own voice. Ctrl+C leaves hands-free listening and returns
// to the ordinary prompt; push-to-talk (Ctrl+G) and Ctrl+T keep working there.
// Spoken controls also include "повтори"/"repeat" to replay the last answer.
#include "chat_internal.h"
#include "speech_text.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

static int hf_ru(const Chat *c) {
    return c && c->cfg.lang[0] && !strcmp(c->cfg.lang, "ru");
}

static int hf_stop(void *ctx) {
    (void)ctx;
    return g_intr != 0;
}

// Wait for queued speech to finish. Ctrl+C stops playback and leaves the
// loop; returning 1 tells the caller to stop listening.
static int hf_wait_speech(void) {
    struct timespec ts = { 0, 50 * 1000 * 1000 };
    while (chat_speak_busy()) {
        if (g_intr) {
            chat_speak_stop();
            return 1;
        }
        nanosleep(&ts, NULL);
    }
    return g_intr ? 1 : 0;
}

// Run the continuous voice loop. Returns 1 when the user asked to leave the
// session by voice, 0 when hands-free was switched off (Ctrl+C or a spoken
// stop). cfg.hands_free is cleared on the way out so the REPL falls back to
// the normal prompt instead of re-entering immediately.
int chat_hands_free_loop(Chat *c) {
    if (!c) return 0;
    const int ru = hf_ru(c);
    // Hands-free only makes sense with spoken replies; keep the user's saved
    // settings untouched and enable both switches for this session.
    c->cfg.speak = 1;
    c->cfg.speak_auto = 1;
    g_intr = 0;
    chat_log(ru ? "[hands-free: слушаю; скажите «стоп» или нажмите Ctrl+C, "
                  "чтобы вернуться к строке ввода]\n"
                : "[hands-free: listening; say \"stop\" or press Ctrl+C to "
                  "return to the prompt]\n");
    if (c->cfg.wake_word[0])
        chat_log(ru ? "[hands-free: wake word «%s»]\n"
                    : "[hands-free: wake word \"%s\"]\n", c->cfg.wake_word);
    else
        chat_log(ru ? "[hands-free: можно говорить без обращения]\n"
                    : "[hands-free: no wake word, any speech is a request]\n");

    while (!g_intr) {
        if (hf_wait_speech()) break;
        int failed = 0;
        char *heard = chat_voice_listen(20000, &c->cfg, hf_stop, NULL, &failed);
        if (g_intr) break;
        if (failed) {
            chat_log(ru ? "[hands-free: микрофон или распознаватель недоступен; "
                          "режим выключен]\n"
                        : "[hands-free: microphone or recogniser unavailable; "
                          "mode off]\n");
            c->cfg.hands_free = 0;
            return 0;
        }
        if (!heard) continue;

        char *request = speech_wake_strip(heard, c->cfg.wake_word);
        free(heard);
        if (!request) {
            if (c->cfg.wake_word[0])
                chat_log(ru ? "[hands-free: не услышал wake word]\n"
                            : "[hands-free: wake word not heard]\n");
            continue;
        }
        int cmd = speech_voice_command(request);
        if (cmd == 1) {
            free(request);
            chat_log(ru ? "[hands-free: выключено]\n"
                        : "[hands-free: off]\n");
            c->cfg.hands_free = 0;
            return 0;
        }
        if (cmd == 2) {
            free(request);
            chat_log(ru ? "[hands-free: до свидания]\n"
                        : "[hands-free: goodbye]\n");
            return 1;
        }
        if (cmd == 3) {
            free(request);
            const char *answer = last_answer(c);
            if (answer && *answer) {
                chat_log(ru ? "[hands-free: повторяю]\n"
                            : "[hands-free: repeating]\n");
                chat_speak_play(&c->cfg, answer);
            } else {
                chat_log(ru ? "[hands-free: нечего повторять]\n"
                            : "[hands-free: nothing to repeat]\n");
            }
            continue;
        }

        chat_log(ru ? "[hands-free: «%s»]\n" : "[hands-free: \"%s\"]\n", request);
        run_turn(c, request);
        free(request);
        if (g_intr) break;
        if (hf_wait_speech()) break;
    }
    if (g_intr) {
        g_intr = 0;
        chat_speak_stop();
        chat_log(ru ? "[hands-free: выключено]\n" : "[hands-free: off]\n");
    }
    c->cfg.hands_free = 0;
    return 0;
}
