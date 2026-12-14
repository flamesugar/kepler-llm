// test_speak — markdown flattening and sentence splitting for the chat voice.
// Pure text: no model, no audio device, no terminal.
#include "chat_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// chat_speak.c reports playback timing through chat_log(), which lives in
// tools/chat.c. This test links the speech modules only, so the reporter is
// a no-op here.
int chat_log(const char *fmt, ...) { (void)fmt; return 0; }

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static int contains(const char *hay, const char *needle) {
    return hay && strstr(hay, needle) != NULL;
}

static char *prep(const char *md, const char *lang) {
    char *s = speech_prepare(md, lang);
    return s ? s : strdup("");
}

static void test_prepare(void) {
    char *s;

    s = prep("", "en");
    check(!*s, "prepare: empty markdown stays empty");
    free(s);

    s = prep("**bold** and _em_ and `code`", "en");
    check(!strcmp(s, "bold and em and code\n"), "prepare: inline markup removed");
    free(s);

    s = prep("# Title\n- one\n- two\n\nParagraph.", "en");
    check(contains(s, "Title") && contains(s, "one") && contains(s, "two") &&
          !contains(s, "#") && !contains(s, "- "),
          "prepare: heading and list markers removed");
    free(s);

    s = prep("Intro.\n```c\nint x = 1;\n```\nAfter.", "en");
    check(contains(s, "Code example") && !contains(s, "int x") &&
          contains(s, "Intro") && contains(s, "After"),
          "prepare: fenced code announced, not read");
    free(s);

    s = prep("| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n", "en");
    check(!strcmp(s, " Table, 2 rows. "), "prepare: table announced with row count");
    free(s);

    s = prep("| a | b |\n|---|---|\n", "ru");
    check(contains(s, "Таблица, 0 строк"), "prepare: russian table phrase");
    free(s);

    s = prep("See [the docs](https://example.com/x) or https://x.y/z and /home/me/a/b.c",
             "en");
    check(contains(s, "the docs") && contains(s, "link") && contains(s, "file") &&
          !contains(s, "https://") && !contains(s, "/home/me"),
          "prepare: links, bare URLs and paths become words");
    free(s);

    s = prep("![shot](/tmp/a.png) then text", "ru");
    check(contains(s, "изображение") && contains(s, "then text") &&
          !contains(s, "/tmp/a.png"),
          "prepare: image replaced in russian");
    free(s);

    s = prep("Цена 3.14 и <b>жирный</b> текст.", "ru");
    check(contains(s, "3.14") && contains(s, "жирный") && !contains(s, "<b>"),
          "prepare: decimals and html tags");
    free(s);
}

static void test_sentences(void) {
    int n = 0;
    char **v;

    v = speech_sentences("Привет. Как дела? Хорошо!", "ru", &n);
    check(v && n == 3, "split: three russian sentences");
    if (n == 3)
        check(!strcmp(v[0], "Привет.") && !strcmp(v[1], "Как дела?") &&
              !strcmp(v[2], "Хорошо!"), "split: sentence text is intact");
    speech_free(v, n);

    v = speech_sentences("Число 3.14 не делится. Да.", "ru", &n);
    check(v && n == 2, "split: a decimal point is not a sentence end");
    speech_free(v, n);

    v = speech_sentences("Это т.е. пояснение. Дальше.", "ru", &n);
    check(v && n == 2, "split: abbreviation does not split");
    speech_free(v, n);

    v = speech_sentences("Ждём… Потом идём.", "ru", &n);
    check(v && n == 2, "split: ellipsis ends a sentence");
    speech_free(v, n);

    v = speech_sentences("---\n\n!!!\n", "en", &n);
    check(v && n == 0, "split: punctuation-only text has nothing to say");
    speech_free(v, n);

    v = speech_sentences(NULL, "en", &n);
    check(v && n == 0, "split: NULL markdown is empty, not a crash");
    speech_free(v, n);

    // A paragraph without a single full stop must still be chunked so the
    // vocoder never gets a minute-long input.
    char longtext[2048];
    size_t pos = 0;
    for (int i = 0; i < 60 && pos + 12 < sizeof longtext; i++)
        pos += (size_t)snprintf(longtext + pos, sizeof longtext - pos, "word%04d ", i);
    v = speech_sentences(longtext, "en", &n);
    check(v && n >= 2, "split: long text without stops is chunked");
    int bounded = 1;
    for (int i = 0; i < n; i++)
        if (strlen(v[i]) > 240) bounded = 0;
    check(bounded, "split: chunks stay under the hard cap");
    speech_free(v, n);

    // An ordinary multi-clause sentence (~100 characters) stays one utterance;
    // the streaming decoder handles it without the old 36-character cut.
    v = speech_sentences("Друзья, поднимем бокал за этот вечер, за движок, "
                             "который мы собрали, и за голос, что заговорил.", "ru", &n);
    check(v && n == 1, "split: a normal long sentence stays whole");
    speech_free(v, n);

    v = speech_sentences("Друзья, поднимем бокал за этот вечер, за движок, "
                             "который мы собрали, и за голос, что заговорил. "
                             "Друзья, поднимем бокал за этот вечер, за движок, "
                             "который мы собрали, и за голос, что заговорил.", "ru", &n);
    check(v && n >= 2, "split: a run-on sentence is still cut into utterances");
    bounded = 1;
    for (int i = 0; i < n; i++)
        if (strlen(v[i]) > 240) bounded = 0;
    check(bounded, "split: soft breaks stay under the hard cap");
    speech_free(v, n);

    // The voice needs context: short fragments are joined before synthesis.
    v = speech_sentences("Сейчас проверю. Да.", "ru", &n);
    check(v && n == 2, "merge: short reply starts as its own sentence");
    speech_merge_short(v, &n, 16);
    check(n == 1 && !strcmp(v[0], "Сейчас проверю. Да."),
          "merge: a trailing short sentence joins the previous one");
    speech_free(v, n);

    v = speech_sentences("Да. Это займёт пару минут.", "ru", &n);
    speech_merge_short(v, &n, 16);
    check(n == 1 && !strcmp(v[0], "Да. Это займёт пару минут."),
          "merge: a leading short sentence joins the next one");
    speech_free(v, n);

    v = speech_sentences("Хорошо. Понятно. Сделаю это сейчас.", "ru", &n);
    speech_merge_short(v, &n, 20);
    check(n == 1 && !strcmp(v[0], "Хорошо. Понятно. Сделаю это сейчас."),
          "merge: a run of short sentences collapses into one chunk");
    speech_free(v, n);
}

static void test_playback_api(void) {
    check(chat_speak_busy() == 0, "api: worker starts idle");
    check(chat_speak_stop() == 0, "api: stopping an idle voice is a no-op");
    ChatConfig c;
    chatc_defaults(&c);
    check(chat_speak_play(&c, "") == 1, "api: empty text is not queued");
    chat_speak_shutdown();
    chat_speak_shutdown();
    check(chat_speak_busy() == 0, "api: shutdown is idempotent");
}

int main(void) {
    test_prepare();
    test_sentences();
    test_playback_api();
    printf(fails ? "test_speak: %d failure(s)\n" : "test_speak: all checks passed\n",
           fails);
    return fails ? 1 : 0;
}
