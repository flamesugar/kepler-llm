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

    s = prep("20 гр. сахара, 555 р., т.е. 10% и 3 км/ч, т.с. норма.", "ru");
    check(contains(s, "20 граммов") && contains(s, "555 рублей") &&
          contains(s, "то есть") && contains(s, "10 процентов") &&
          contains(s, "3 километров в час") && contains(s, "так сказать") &&
          !contains(s, "гр.") && !contains(s, "р."),
          "prepare: russian units and abbreviations are spoken in full");
    free(s);

    s = prep("2 кг, № 5, 20 ₽, 50% — e.g. ok, etc.", "en");
    check(contains(s, "2 kilograms") && contains(s, "number") &&
          contains(s, "riders") == 0 && contains(s, "20 rubles") &&
          contains(s, "50 percent") && contains(s, "for example") &&
          contains(s, "et cetera"),
          "prepare: english units and abbreviations are spoken in full");
    free(s);

    s = prep("Код 0x1F, версия 1.2.3 и адрес a@b.ru.", "ru");
    check(contains(s, "0x1F") && contains(s, "1.2.3") && contains(s, "@"),
          "prepare: identifiers and versions are not mangled");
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


static void test_hands_free_text(void) {
    char *s;

    // wake_word configured: required prefix (case-insensitive Cyrillic too).
    s = speech_wake_strip("Кеплер, открой браузер", "Кеплер");
    check(s && !strcmp(s, "открой браузер"), "wake: configured Cyrillic prefix is stripped");
    free(s);
    s = speech_wake_strip("КЕПЛЕР: покажи экран", "кеплер");
    check(s && !strcmp(s, "покажи экран"), "wake: uppercase Cyrillic folds");
    free(s);
    s = speech_wake_strip("kepler turn on the lights", "Kepler");
    check(s && !strcmp(s, "turn on the lights"), "wake: ASCII case folds");
    free(s);
    s = speech_wake_strip("«Кеплер», который час", "кеплер");
    check(s && !strcmp(s, "который час"), "wake: leading quote and trailing comma");
    free(s);
    s = speech_wake_strip("Кеплер", "кеплер");
    check(!s, "wake: word alone has no request");
    free(s);
    s = speech_wake_strip("Джарвис, привет", "кеплер");
    check(!s, "wake: other word is rejected when a wake word is set");
    free(s);
    s = speech_wake_strip("кеплеровец тут", "кеплер");
    check(!s, "wake: requires a word boundary");
    free(s);
    // GigaAM sometimes spells the Russian wake word in Latin letters.
    s = speech_wake_strip("Kepler, открой браузер", "кеплер");
    check(s && !strcmp(s, "открой браузер"),
          "wake: Latin ASR output matches a Cyrillic wake word");
    free(s);
    s = speech_wake_strip("Кеплер, open browser", "kepler");
    check(s && !strcmp(s, "open browser"),
          "wake: Cyrillic output matches a Latin configured wake word");
    free(s);
    s = speech_wake_strip("Jarvis, сделай это", "джарвис");
    check(s && !strcmp(s, "сделай это"),
          "wake: Latin jarvis matches Cyrillic джарвис");
    free(s);

    // Fast wake match used by the streaming hands-free gate: the word alone
    // counts, and the same folding/boundary rules apply.
    check(speech_wake_match("Кеплер", "кеплер") == 1 &&
          speech_wake_match("«КЕПЛЕР», открой браузер", "Кеплер") == 1 &&
          speech_wake_match("Кеплер, открой браузер", "кеплер") == 1 &&
          speech_wake_match("Kepler, открой браузер", "кеплер") == 1 &&
          speech_wake_match("Кеплер, open browser", "Kepler") == 1 &&
          speech_wake_match("kepler", "кеплер") == 1,
          "wake match: configured word alone or with a request");
    check(speech_wake_match("Теплер, проверь погоду в Омске", "кеплер") == 1 &&
          speech_wake_match("Кэплер, привет", "кеплер") == 1 &&
          speech_wake_match("Кеплер, привет", "кеплер") == 1 &&
          speech_wake_strip("Теплер, проверь погоду в Омске", "кеплер") &&
          !strcmp(speech_wake_strip("Теплер, проверь погоду в Омске", "кеплер"),
                  "проверь погоду в Омске"),
          "fuzzy wake keeps a one-letter ASR slip");
    check(speech_wake_match("кеплеровец тут", "кеплер") == 0 &&
          speech_wake_match("keplerovets", "кеплер") == 0 &&
          speech_wake_match("Джарвис, привет", "кеплер") == 0 &&
          speech_wake_match("", "кеплер") == 0 &&
          speech_wake_match("   ", "кеплер") == 0 &&
          speech_wake_match(NULL, "кеплер") == 0,
          "wake match: boundaries, wrong words and empty text rejected");
    check(speech_wake_match("любой вопрос", "") == 1 &&
          speech_wake_match("любой вопрос", NULL) == 1 &&
          speech_wake_match("   ", "") == 0,
          "wake match: empty wake accepts any non-empty speech");

    // Empty wake word: any speech is a request; built-in calls are optional.
    s = speech_wake_strip("просто вопрос", "");
    check(s && !strcmp(s, "просто вопрос"), "wake: empty accepts any speech");
    free(s);
    s = speech_wake_strip("Джарвис, сделай это", "");
    check(s && !strcmp(s, "сделай это"), "wake: built-in jarvis is stripped when optional");
    free(s);
    s = speech_wake_strip("Kepler: status", NULL);
    check(s && !strcmp(s, "status"), "wake: built-in kepler is stripped when optional");
    free(s);
    s = speech_wake_strip("кеплер", "");
    check(!s, "wake: built-in call alone is not a request");
    free(s);
    s = speech_wake_strip("   ", "");
    check(!s, "wake: whitespace is empty");
    free(s);
    s = speech_wake_strip(NULL, "x");
    check(!s, "wake: NULL text is empty");
    free(s);

    // Hybrid endpoint: only a request that already looks finished may leave
    // the full 4-second pause; bare wake words, fragments, trailing
    // conjunctions and trailing commas keep waiting.
    check(speech_request_complete("Кеплер, открой браузер", "кеплер") == 1 &&
          speech_request_complete("Кеплер, погода?", "кеплер") == 1 &&
          speech_request_complete("Кеплер, привет.", "кеплер") == 1 &&
          speech_request_complete("Kepler, turn on the lights", "kepler") == 1 &&
          speech_request_complete("Kepler, turn on the lights?", "kepler") == 1 &&
          speech_request_complete("Кеплер, стоп", "кеплер") == 1,
          "endpoint: complete requests are ready for the fast silence probe");
    check(speech_request_complete("Кеплер", "кеплер") == 0 &&
          speech_request_complete("Кеплер, открой", "кеплер") == 0 &&
          speech_request_complete("Kepler, status", "kepler") == 0 &&
          speech_request_complete("Кеплер, открой браузер,", "кеплер") == 0 &&
          speech_request_complete("Кеплер, включи свет в", "кеплер") == 0 &&
          speech_request_complete("Кеплер, если дождь то", "кеплер") == 0 &&
          speech_request_complete("Kepler, turn on the", "kepler") == 0 &&
          speech_request_complete("привет, как дела", "кеплер") == 0 &&
          speech_request_complete("", "кеплер") == 0,
          "endpoint: bare wake, fragments and continuations wait");

    // Spoken controls for the loop.
    check(speech_voice_command("стоп") == 1 &&
          speech_voice_command("Стоп.") == 1 &&
          speech_voice_command("stop listening") == 1,
          "voice command: stop leaves hands-free listening");
    check(speech_voice_command("выход") == 2 &&
          speech_voice_command("Goodbye!") == 2,
          "voice command: goodbye leaves the session");
    check(speech_voice_command("повтори") == 3 &&
          speech_voice_command("Повтори ещё раз!") == 3 &&
          speech_voice_command("Repeat") == 3 &&
          speech_voice_command("say again") == 3,
          "voice command: repeat replays the last answer");
    check(speech_voice_command("включи режим свободные руки") == 4 &&
          speech_voice_command("Включи режим свободные руки!") == 4 &&
          speech_voice_command("включи голосовой режим") == 4 &&
          speech_voice_command("hands free on") == 4,
          "voice command: enable hands-free is handled locally");
    check(speech_voice_command("открой файл") == 0 &&
          speech_voice_command("повтори это") == 0 &&
          speech_voice_command("не стоп") == 0 &&
          speech_voice_command(NULL) == 0,
          "voice command: ordinary requests and NULL are not commands");

    // Spoken tool approval answers.
    check(speech_approval("Да.") == 1 && speech_approval("Yes!") == 1 &&
          speech_approval("разрешаю") == 1 && speech_approval("OK") == 1,
          "approval: yes answers");
    check(speech_approval("Всегда") == 2 &&
          speech_approval("Always allow") == 2 &&
          speech_approval("Разреши всегда, пожалуйста") == 2,
          "approval: always answers");
    check(speech_approval("Нет") == 0 && speech_approval("No") == 0 &&
          speech_approval("Отмена") == 0 && speech_approval("не разрешай") == 0,
          "approval: no answers");
    check(speech_approval("окно") == -1 && speech_approval("дальше") == -1 &&
          speech_approval("") == -1 && speech_approval(NULL) == -1,
          "approval: unknown/ambiguous is not a yes");
}

static void test_schedule_commands(void) {
    setenv("TZ", "UTC", 1);
    tzset();
    const long long now = 1797760800LL;   // 2026-12-20 10:00:00 UTC
    SpeechScheduleCmd c;
    int ok;

    ok = speech_schedule_command("Напомни через 5 минут выпить чай",
                                 now, &c);
    check(ok && c.action == SPEECH_SCHED_ADD && c.due == now + 300 &&
          c.every == 0 && c.message && !strcmp(c.message, "выпить чай"),
          "schedule: russian relative reminder");
    speech_schedule_free(&c);
    check(c.action == SPEECH_SCHED_NONE && c.message == NULL,
          "schedule: free clears the result");

    ok = speech_schedule_command("напомни мне через 1 час 30 минут позвонить маме",
                                 now, &c);
    check(ok && c.action == SPEECH_SCHED_ADD && c.due == now + 5400 &&
          c.message && !strcmp(c.message, "позвонить маме"),
          "schedule: compound russian duration");
    speech_schedule_free(&c);

    ok = speech_schedule_command("напомни через час проверить духовку",
                                 now, &c);
    check(ok && c.due == now + 3600 && c.message &&
          !strcmp(c.message, "проверить духовку"),
          "schedule: bare unit means one hour");
    speech_schedule_free(&c);

    ok = speech_schedule_command("напомни через двадцать пять минут "
                                 "проверить духовку", now, &c);
    check(ok && c.due == now + 1500 && c.message &&
          !strcmp(c.message, "проверить духовку"),
          "schedule: spoken russian number");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Напомни купить хлеб через 10 минут",
                                 now, &c);
    check(ok && c.due == now + 600 && c.message &&
          !strcmp(c.message, "купить хлеб"),
          "schedule: trailing duration leaves the message intact");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Напомни о встрече через 10 минут",
                                 now, &c);
    check(ok && c.due == now + 600 && c.message &&
          !strcmp(c.message, "встрече"),
          "schedule: leading connector is stripped from the message");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Поставь напоминание на 2 часа "
                                 "выключить плиту", now, &c);
    check(ok && c.due == now + 7200 && c.message &&
          !strcmp(c.message, "выключить плиту"),
          "schedule: russian 'на DURATION' relative reminder");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Напомни завтра в 9 утра принять лекарство",
                                 now, &c);
    check(ok && c.action == SPEECH_SCHED_ADD && c.due == 1797843600LL &&
          c.every == 0 && c.message &&
          !strcmp(c.message, "принять лекарство"),
          "schedule: tomorrow morning uses local time");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Напомни в 18:30 позвонить маме", now, &c);
    check(ok && c.due == 1797791400LL && c.message &&
          !strcmp(c.message, "позвонить маме"),
          "schedule: evening clock time today");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Напомни в 9 часов 30 минут полить цветы",
                                 now, &c);
    check(ok && c.due == 1797845400LL && c.message &&
          !strcmp(c.message, "полить цветы"),
          "schedule: clock with hours/minutes rolls to tomorrow");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Напомни через 5 минут", now, &c);
    check(ok && c.action == SPEECH_SCHED_ADD && c.message &&
          !*c.message && c.due == now + 300,
          "schedule: time without a task is recognised as empty");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Напоминай каждый день в 9 утра пить воду",
                                 now, &c);
    check(ok && c.action == SPEECH_SCHED_ADD && c.due == 1797843600LL &&
          c.every == 86400 && c.message && !strcmp(c.message, "пить воду"),
          "schedule: daily reminder at a local time");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Напоминай каждые 5 минут проверять чат",
                                 now, &c);
    check(ok && c.action == SPEECH_SCHED_ADD && c.due == now + 300 &&
          c.every == 300 && c.message &&
          !strcmp(c.message, "проверять чат"),
          "schedule: russian interval repeat");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Remind me in 5 minutes to drink tea",
                                 now, &c);
    check(ok && c.action == SPEECH_SCHED_ADD && c.due == now + 300 &&
          c.every == 0 && c.message && !strcmp(c.message, "drink tea"),
          "schedule: english relative reminder");
    speech_schedule_free(&c);

    ok = speech_schedule_command("remind me to call mom in 10 minutes",
                                 now, &c);
    check(ok && c.due == now + 600 && c.message &&
          !strcmp(c.message, "call mom"),
          "schedule: english trailing duration");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Remind me at 6:30pm to call mom", now, &c);
    check(ok && c.due == 1797791400LL && c.message &&
          !strcmp(c.message, "call mom"),
          "schedule: compact english pm time");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Remind me tomorrow at 9am to take medicine",
                                 now, &c);
    check(ok && c.due == 1797843600LL && c.message &&
          !strcmp(c.message, "take medicine"),
          "schedule: compact english am time");
    speech_schedule_free(&c);

    ok = speech_schedule_command("set a reminder every day at 9 to drink water",
                                 now, &c);
    check(ok && c.due == 1797843600LL && c.every == 86400 && c.message &&
          !strcmp(c.message, "drink water"),
          "schedule: english daily repeat");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Напомни завтра в 9 принять лекарство", now, &c);
    check(ok && c.due == 1797843600LL && c.message &&
          !strcmp(c.message, "принять лекарство"),
          "schedule: explicit tomorrow disambiguates the hour");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Покажи напоминания", now, &c);
    check(ok && c.action == SPEECH_SCHED_LIST && !c.history,
          "schedule: list reminders in russian");
    speech_schedule_free(&c);

    ok = speech_schedule_command("напоминания", now, &c);
    check(ok && c.action == SPEECH_SCHED_LIST && !c.history,
          "schedule: bare reminders word lists the store");
    speech_schedule_free(&c);

    ok = speech_schedule_command("show my reminders, please", now, &c);
    check(ok && c.action == SPEECH_SCHED_LIST && !c.history,
          "schedule: list reminders in english");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Покажи историю напоминаний", now, &c);
    check(ok && c.action == SPEECH_SCHED_LIST && c.history,
          "schedule: list reminder history in russian");
    speech_schedule_free(&c);

    ok = speech_schedule_command("show reminder history", now, &c);
    check(ok && c.action == SPEECH_SCHED_LIST && c.history,
          "schedule: list reminder history in english");
    speech_schedule_free(&c);

    ok = speech_schedule_command("Отмени напоминание 3", now, &c);
    check(ok && c.action == SPEECH_SCHED_CANCEL && c.id == 3,
          "schedule: cancel reminder by id");
    speech_schedule_free(&c);

    ok = speech_schedule_command("удали напоминание номер три", now, &c);
    check(ok && c.action == SPEECH_SCHED_CANCEL && c.id == 3,
          "schedule: cancel with spoken number");
    speech_schedule_free(&c);

    ok = speech_schedule_command("cancel reminder number 12", now, &c);
    check(ok && c.action == SPEECH_SCHED_CANCEL && c.id == 12,
          "schedule: english cancel by number");
    speech_schedule_free(&c);

    check(!speech_schedule_command("напомни мне купить хлеб", now, &c),
          "schedule: reminder without time falls through");
    check(!speech_schedule_command("напоминания о встрече", now, &c),
          "schedule: plural phrase with a subject is not a list command");
    check(!speech_schedule_command("напомни сегодня в 8 утра проверить", now, &c),
          "schedule: explicit past time falls through");
    check(!speech_schedule_command("напомни в 25 часов проверить", now, &c),
          "schedule: invalid clock hour falls through");
    check(!speech_schedule_command("напомни в 5 позвонить", now, &c),
          "schedule: bare ambiguous hour without a day falls through");
    check(!speech_schedule_command("открой браузер", now, &c) &&
          !speech_schedule_command("cancel 3", now, &c) &&
          !speech_schedule_command("отмени заказ 3", now, &c) &&
          !speech_schedule_command(NULL, now, &c),
          "schedule: ordinary requests and ambiguous cancels fall through");
}

static void test_stream_cut(void) {
    // Wait for the dot lookahead, then cut at a full sentence boundary.
    const char *a = "Привет, это тест. Второе предложение.";
    size_t n = strlen(a);
    size_t cut = speech_stream_cut(a, n, 0);
    check(cut > 0 && cut < n && !memcmp(a, "Привет, это тест.", cut) &&
          a[cut] == ' ', "stream cut: complete sentence flushes early");
    check(speech_stream_cut(a + cut, n - cut, 0) == 0,
          "stream cut: trailing incomplete sentence waits");
    check(speech_stream_cut(a + cut, n - cut, 1) == n - cut,
          "stream cut: finish flushes the tail");

    // Short fragments ("Да. Вот ответ.") are kept until enough words accumulate.
    const char *b = "Да. Вот ответ. Продолжаем разговор спокойно. Дальше.";
    cut = speech_stream_cut(b, strlen(b), 0);
    check(cut == (size_t)(strstr(b, "спокойно.") + strlen("спокойно.") - b),
          "stream cut: short sentences are merged before speaking");

    // Dot lookaheads: decimals and abbreviations are not sentence ends.
    const char *c = "Цена 3.14 рубля и ещё много текста. Конец.";
    cut = speech_stream_cut(c, strlen(c), 0);
    check(cut == strlen("Цена 3.14 рубля и ещё много текста."),
          "stream cut: decimals stay inside the sentence");
    const char *d = "т.е. это пример длинного предложения без конца. Далее идёт ещё текст и конец.";
    cut = speech_stream_cut(d, strlen(d), 0);
    check(cut > 0 && cut <= strlen("т.е. это пример длинного предложения без конца.") &&
          cut > 10, "stream cut: abbreviations do not split early");

    // Fenced code is never cut mid-block; it flushes once the fence closes.
    const char *e = "```c\nint x = 1.5;\n```\nПосле кода идёт длинное предложение. Хвост.";
    cut = speech_stream_cut(e, strlen(e), 0);
    const char *fence_end = strstr(e, "```\nПосле");
    check(fence_end && cut == (size_t)(fence_end + 4 - e),
          "stream cut: code block flushes after its closing fence");

    // Run-on text without punctuation is bounded at a space.
    char f[1400];
    size_t fn = 0;
    for (int i = 0; i < 120 && fn + 11 < sizeof f; i++) {
        memcpy(f + fn, "слово ", 11);   // Cyrillic letters are 2 bytes
        fn += 11;
    }
    f[fn] = 0;
    cut = speech_stream_cut(f, fn, 0);
    check(cut > 300 && cut < fn && f[cut - 1] == ' ',
          "stream cut: run-on text is cut at a word boundary");
    check(speech_stream_cut("", 0, 0) == 0 &&
          speech_stream_cut("x", 1, 1) == 1,
          "stream cut: empty input and finish flag");
}

static void test_playback_api(void) {
    check(chat_speak_busy() == 0, "api: worker starts idle");
    check(chat_speak_stop() == 0, "api: stopping an idle voice is a no-op");
    ChatConfig c;
    chatc_defaults(&c);
    check(chat_speak_play(&c, "") == 1, "api: empty text is not queued");
    check(chat_speak_stream_start(&c) == 0, "api: streaming voice starts");
    check(chat_speak_stream_feed("short", 5) == 0 &&
          chat_speak_stream_feed("", 0) == 0,
          "api: incomplete stream text waits without queueing");
    chat_speak_stop();
    check(chat_speak_stream_end() == 0 && chat_speak_busy() == 0,
          "api: stop discards the pending stream tail");
    chat_speak_shutdown();
    chat_speak_shutdown();
    check(chat_speak_busy() == 0, "api: shutdown is idempotent");
}

int main(void) {
    test_prepare();
    test_sentences();
    test_hands_free_text();
    test_schedule_commands();
    test_stream_cut();
    test_playback_api();
    printf(fails ? "test_speak: %d failure(s)\n" : "test_speak: all checks passed\n",
           fails);
    return fails ? 1 : 0;
}
