// test_voice_loop — hands-free voice loop and silence-terminated listening.
//
// No model, no microphone and no terminal: a fake `arecord` writes a short
// synthetic utterance to the capture pipe, and the external ASR command is a
// script that pops the next transcript from a file. The loop's turn runner is
// stubbed so only listening, wake-word matching, controls and exit semantics
// are exercised.
#define _POSIX_C_SOURCE 200809L
#include "chat_internal.h"
#include "audio_capture.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// chat_speak.c/tests share the no-op logger defined in test_speak.c.
int run_turn_calls;
char run_turn_last[512];
volatile sig_atomic_t g_intr;

void run_turn(Chat *c, const char *line) {
    (void)c;
    run_turn_calls++;
    snprintf(run_turn_last, sizeof run_turn_last, "%s", line ? line : "");
}

// chat_turn.c is not part of the test library; the loop only asks it for the
// last reply when the user says "повтори". NULL exercises "nothing to repeat".
const char *last_answer(const Chat *c) {
    (void)c;
    return NULL;
}

// Include the implementation so this test can call the loop without linking
// the chat frontend (run_turn is stubbed above).
#include "../tools/chat_voice_loop.c"

static int fails;
static void check(int cond, const char *what) {
    printf("%-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static int write_file(const char *path, const void *data, size_t n, int exe) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    if (n && fwrite(data, 1, n, f) != n) { fclose(f); return -1; }
    fclose(f);
    return exe ? chmod(path, 0755) : 0;
}

static void put_text(const char *path, const char *text) {
    if (write_file(path, text, strlen(text), 0) != 0) {
        fprintf(stderr, "cannot write %s\n", path);
        exit(1);
    }
}

int main(void) {
    char dir[] = "/tmp/kepler-voice-XXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    char bin[PATH_MAX], pcm[PATH_MAX], queue[PATH_MAX], asr[PATH_MAX], empty[PATH_MAX];
    snprintf(bin, sizeof bin, "%s/bin", dir);
    snprintf(empty, sizeof empty, "%s/empty", dir);
    mkdir(bin, 0755);
    mkdir(empty, 0755);
    snprintf(pcm, sizeof pcm, "%s/speech.raw", dir);
    snprintf(queue, sizeof queue, "%s/queue.txt", dir);
    snprintf(asr, sizeof asr, "%s/asr.sh", dir);

    // 0.25 s silence, 0.5 s 440 Hz tone, 1.0 s silence at 16 kHz mono S16_LE.
    FILE *pf = fopen(pcm, "wb");
    if (!pf) { perror(pcm); return 1; }
    for (int i = 0; i < 4000; i++) { short z = 0; fwrite(&z, 2, 1, pf); }
    for (int i = 0; i < 8000; i++) {
        short v = (short)(8000 * ((i % 36 < 18) ? 1 : -1));   // square tone
        fwrite(&v, 2, 1, pf);
    }
    for (int i = 0; i < 16000; i++) { short z = 0; fwrite(&z, 2, 1, pf); }
    fclose(pf);

    char script[PATH_MAX + 80];
    snprintf(script, sizeof script,
             "#!/bin/sh\n/bin/cat \"$FAKE_PCM\"\n");
    char arec[PATH_MAX];
    snprintf(arec, sizeof arec, "%s/arecord", bin);
    check(write_file(arec, script, strlen(script), 1) == 0, "fake arecord written");
    const char *asr_script =
        "#!/bin/sh\n"
        "f=\"$FAKE_ASR_QUEUE\"\n"
        "line=$(head -n 1 \"$f\")\n"
        "if [ -n \"$line\" ]; then tail -n +2 \"$f\" > \"$f.next\"; mv \"$f.next\" \"$f\"; fi\n"
        "printf '%s\\n' \"$line\"\n";
    check(write_file(asr, asr_script, strlen(asr_script), 1) == 0, "fake asr written");

    char oldpath[4096];
    snprintf(oldpath, sizeof oldpath, "%s", getenv("PATH") ? getenv("PATH") : "");
    char newpath[PATH_MAX + 4096];
    snprintf(newpath, sizeof newpath, "%s:%s", bin, oldpath);
    setenv("PATH", newpath, 1);
    setenv("FAKE_PCM", pcm, 1);
    setenv("FAKE_ASR_QUEUE", queue, 1);
    setenv("XDG_RUNTIME_DIR", dir, 1);
    unsetenv("KEPLER_AUDIO_SRC");
    unsetenv("KEPLER_ASR_CMD");
    unsetenv("KEPLER_ASR_NATIVE");
    unsetenv("KEPLER_VAD_ONNX");
    unsetenv("KEPLER_VAD_MANIFEST");

    ChatConfig cfg;
    chatc_defaults(&cfg);
    snprintf(cfg.asr_cmd, sizeof cfg.asr_cmd, "%s", asr);

    // Direct listen: one silence-terminated turn reaches ASR and comes back.
    put_text(queue, "Кеплер, открой браузер\n");
    int failed = 0;
    char *heard = chat_voice_listen(5000, &cfg, NULL, NULL, &failed);
    check(failed == 0 && heard && !strcmp(heard, "Кеплер, открой браузер"),
          "listen: silence-terminated capture is transcribed");
    free(heard);

    // Missing microphone: listening reports failure so the loop can stop.
    setenv("PATH", empty, 1);
    failed = 0;
    heard = chat_voice_listen(2000, &cfg, NULL, NULL, &failed);
    check(!heard && failed == 1, "listen: unavailable microphone sets failed");
    free(heard);
    setenv("PATH", newpath, 1);

    // Loop: ignored wake word, accepted request, spoken stop returns to prompt.
    run_turn_calls = 0;
    run_turn_last[0] = 0;
    g_intr = 0;
    put_text(queue,
             "привет без обращения\n"
             "Кеплер, повтори\n"
             "Кеплер, открой браузер\n"
             "Кеплер, стоп\n");
    Chat c;
    memset(&c, 0, sizeof c);
    c.cfg = cfg;
    c.cfg.hands_free = 1;
    snprintf(c.cfg.wake_word, sizeof c.cfg.wake_word, "кеплер");
    int ex = chat_hands_free_loop(&c);
    check(ex == 0 && run_turn_calls == 1 && !strcmp(run_turn_last, "открой браузер"),
          "loop: wake word, repeat control, request and 'stop'");
    check(!c.cfg.hands_free && c.cfg.speak && c.cfg.speak_auto,
          "loop: stop clears hands_free and keeps spoken replies on");

    // No wake word: built-in jarvis is optional, and spoken goodbye exits.
    run_turn_calls = 0;
    run_turn_last[0] = 0;
    g_intr = 0;
    put_text(queue,
             "Джарвис, сделай это\n"
             "выход\n");
    memset(&c, 0, sizeof c);
    c.cfg = cfg;
    c.cfg.hands_free = 1;
    ex = chat_hands_free_loop(&c);
    check(ex == 1 && run_turn_calls == 1 && !strcmp(run_turn_last, "сделай это"),
          "loop: built-in wake word and spoken goodbye exits session");

    // Capture unavailable inside the loop turns hands-free off cleanly.
    run_turn_calls = 0;
    g_intr = 0;
    setenv("PATH", empty, 1);
    memset(&c, 0, sizeof c);
    c.cfg = cfg;
    c.cfg.hands_free = 1;
    ex = chat_hands_free_loop(&c);
    check(ex == 0 && run_turn_calls == 0 && !c.cfg.hands_free,
          "loop: capture failure disables hands-free instead of looping");
    setenv("PATH", newpath, 1);

    // Cleanup.
    char path[PATH_MAX];
    const char *files[] = { pcm, queue, asr, arec };
    for (size_t i = 0; i < sizeof files / sizeof files[0]; i++) {
        snprintf(path, sizeof path, "%s.next", files[i]);
        unlink(path);
        unlink(files[i]);
    }
    rmdir(bin);
    rmdir(empty);
    rmdir(dir);
    setenv("PATH", oldpath, 1);

    printf("test_voice_loop: %s (%d failures)\n", fails ? "FAILED" : "passed", fails);
    return fails ? 1 : 0;
}
