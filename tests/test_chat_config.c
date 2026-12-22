// test_chat_config — layered chat settings, no model and no terminal needed.
#include "chat_config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int failures = 0;

static void check(int cond, const char *what) {
    printf("%-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) failures++;
}

static void mkparents(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(tmp, 0755);
        *p = '/';
    }
}

static void put(const char *path, const char *text) {
    mkparents(path);
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fputs(text, f);
    fclose(f);
}

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    static char buf[8192];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    buf[n] = 0;
    fclose(f);
    return buf;
}

int main(void) {
    char dir[] = "/tmp/kepler-chatcfg-XXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }

    char cfgdir[512], user[512], sys[512], tmp[560];
    snprintf(cfgdir, sizeof cfgdir, "%s/xdg", dir);
    snprintf(user, sizeof user, "%s/kepler/chat.conf", cfgdir);
    snprintf(sys, sizeof sys, "%s/system.conf", dir);
    setenv("XDG_CONFIG_HOME", cfgdir, 1);
    setenv("KLLM_CHAT_SYS_CONFIG", sys, 1);
    unsetenv("KLLM_CHAT_CONFIG");
    // Keep the default-language checks independent of the developer's locale.
    setenv("LC_ALL", "C", 1);
    unsetenv("LC_MESSAGES");
    setenv("LANG", "C", 1);
    unsetenv("LANGUAGE");

    char path[1024];
    check(chatc_user_path(path, sizeof path) == 0 && !strcmp(path, user),
          "paths: user follows XDG_CONFIG_HOME");
    check(chatc_sys_path(path, sizeof path) == 0 && !strcmp(path, sys),
          "paths: system override env");

    ChatConfig c;
    chatc_defaults(&c);
    check(!strcmp(c.mode, "chat") && c.mouse == 1 && c.stats == 1 && c.max_steps == 0,
          "defaults: chat, mouse on, stats on, no step ceiling");
    check(c.top_k == 40 && c.temp > 0.6f && c.temp < 0.8f, "defaults: sampling");
    check(c.n_predict == 1024, "defaults: max new tokens");
    check(c.compact == 1 && c.compact_pct == 75, "defaults: auto-compact at 75% ctx");
    check(c.mcp == 1, "defaults: MCP master switch on (no servers by default)");
    check(!strcmp(c.lang, "en"), "defaults: interface language");
    check(c.update_check == 1, "defaults: update check on");
    check(c.speak == 0 && c.speak_auto == 0 && c.speak_max == 0,
          "defaults: spoken replies are opt-in");
    check(c.dict_hold == -1,
          "defaults: dictation holds the line in agent/plan (auto)");
    check(c.hands_free == 0 && c.wake_word[0] == 0 && c.barge_in == 0,
          "defaults: hands-free off, any speech accepted, barge-in off");
    check(!strcmp(c.place, "auto"), "defaults: device layout auto");

    // Interface language follows the POSIX locale unless a config/flag wins.
    unsetenv("LC_ALL");
    setenv("LC_MESSAGES", "ru_RU.UTF-8", 1);
    setenv("LANG", "en_US.UTF-8", 1);
    chatc_defaults(&c);
    check(!strcmp(c.lang, "ru"), "locale: LC_MESSAGES=ru wins over LANG=en");
    setenv("LC_ALL", "C", 1);
    chatc_defaults(&c);
    check(!strcmp(c.lang, "en"), "locale: LC_ALL=C wins over LANG/MESSAGES");
    unsetenv("LC_ALL");
    unsetenv("LC_MESSAGES");
    setenv("LANG", "ru_RU.UTF-8", 1);
    chatc_defaults(&c);
    check(!strcmp(c.lang, "ru"), "locale: LANG=ru_RU.UTF-8 selects ru");
    setenv("LANG", "en_US.UTF-8", 1);
    chatc_defaults(&c);
    check(!strcmp(c.lang, "en"), "locale: non-Russian locale falls back to en");
    setenv("LC_ALL", "C", 1);
    setenv("LANG", "C", 1);

    // Missing files are fine.
    check(chatc_load(&c) == 0 && !strcmp(c.mode, "chat"), "load: missing files keep defaults");

    // The caller can pass a base (kepler.conf) below the chat files.
    ChatConfig b, cb;
    chatc_defaults(&b);
    b.temp = 0.42f; b.top_k = 7;
    snprintf(b.place, sizeof b.place, "voice_cpu");
    check(chatc_load_from(&cb, &b) == 0 && cb.temp > 0.41f && cb.temp < 0.43f &&
          cb.top_k == 7 && !strcmp(cb.place, "voice_cpu"),
          "load: base values survive missing files");

    put(sys, "temp 0.30\nmode agent\nmax_steps 3\ncompact off\ncompact_pct 75\n"
             "mcp off\nmouse off\nunknown_key x\n");
    put(user, "temp 0.90\nmode plan\n");
    check(chatc_load(&c) == 0, "load: system + user");
    check(c.temp > 0.89f && c.temp < 0.91f, "load: user overrides system");
    check(!strcmp(c.mode, "plan"), "load: user mode wins");
    check(c.max_steps == 3, "load: system value survives when user omits it");
    check(c.compact == 0 && c.compact_pct == 75, "load: compact settings");
    check(c.mcp == 0, "load: MCP switch from the system file");
    check(c.mouse == 0, "load: booleans from the system file");

    check(chatc_set(&c, "temp", "0.55") == 0 && c.temp > 0.54f && c.temp < 0.56f,
          "set: float");
    check(chatc_set(&c, "mode", "agent") == 0 && !strcmp(c.mode, "agent"), "set: mode");
    check(chatc_set(&c, "mode", "bogus") == 1 && !strcmp(c.mode, "agent"),
          "set: bad mode rejected without changes");
    check(chatc_set(&c, "top_k", "-5") == 1, "set: negative integer rejected");
    check(chatc_set(&c, "seed", "-3") == 1, "set: negative seed rejected");
    check(chatc_set(&c, "seed", "42") == 0 && c.seed == 42 && c.seed_set,
          "set: seed accepted");
    setenv("HOME", dir, 1);
    check(chatc_set(&c, "model", "~/models/m.gguf") == 0,
          "set: model with ~");
    char tilde[1024];
    snprintf(tilde, sizeof tilde, "%s/models/m.gguf", dir);
    check(!strcmp(c.model, tilde), "set: ~ expands to $HOME");
    check(chatc_set(&c, "temp", "abc") == 1, "set: junk float rejected");
    check(chatc_set(&c, "top_p", "1.5") == 1, "set: out-of-range float rejected");
    check(chatc_set(&c, "mouse", "on") == 0 && c.mouse == 1, "set: boolean on");
    check(chatc_set(&c, "compact", "on") == 0 && c.compact == 1, "set: auto-compact on");
    check(chatc_set(&c, "mcp", "on") == 0 && c.mcp == 1, "set: MCP on");
    check(chatc_set(&c, "compact_pct", "95") == 0 && c.compact_pct == 95,
          "set: compact threshold");
    check(chatc_set(&c, "compact_pct", "120") == 0 && c.compact_pct == 99,
          "set: compact threshold capped at 99");
    check(chatc_set(&c, "compact_pct", "10") == 1 && c.compact_pct == 99,
          "set: compact threshold floor");
    check(chatc_set(&c, "lang", "ru") == 0 && !strcmp(c.lang, "ru"), "set: language");
    check(chatc_set(&c, "snap", "off") == 0 && c.snap == 0,
          "set: snapshot off");
    check(chatc_set(&c, "snap_every", "9") == 0 && c.snap_every == 9,
          "set: snapshot interval");
    check(chatc_set(&c, "snap_every", "0") == 1 && c.snap_every == 9,
          "set: zero interval rejected");
    check(chatc_set(&c, "keep_days", "30") == 0 && c.keep_days == 30,
          "set: keep_days");
    check(chatc_set(&c, "keep_mb", "200") == 0 && c.keep_mb == 200,
          "set: keep_mb");
    check(chatc_set(&c, "keep_auto", "on") == 0 && c.keep_auto == 1,
          "set: keep_auto");
    check(chatc_set(&c, "lang", "de") == 1 && !strcmp(c.lang, "ru"),
          "set: unknown language rejected");
    check(chatc_set(&c, "speak", "on") == 0 && c.speak == 1, "set: speak on");
    check(chatc_set(&c, "speak_auto", "on") == 0 && c.speak_auto == 1,
          "set: auto-speak on");
    check(chatc_set(&c, "speak_model", "/tmp/tts") == 0 &&
          !strcmp(c.speak_model, "/tmp/tts"), "set: speak_model path");
    check(chatc_set(&c, "speak_max", "800") == 0 && c.speak_max == 800,
          "set: speak_max");
    check(chatc_set(&c, "speak_max", "abc") == 1 && c.speak_max == 800,
          "set: junk speak_max rejected");
    check(chatc_set(&c, "place", "voice_cpu") == 0 &&
          !strcmp(c.place, "voice_cpu"), "set: device layout");
    check(chatc_set(&c, "place", "bogus") == 1 &&
          !strcmp(c.place, "voice_cpu"),
          "set: unknown device layout rejected without changes");
    check(chatc_set(&c, "place", "sequential") == 0 &&
          !strcmp(c.place, "sequential"), "set: sequential layout");
    check(chatc_set(&c, "dict_hold", "on") == 0 && c.dict_hold == 1,
          "set: dict_hold on");
    check(chatc_set(&c, "dict_hold", "off") == 0 && c.dict_hold == 0,
          "set: dict_hold off");
    check(chatc_set(&c, "dict_hold", "auto") == 0 && c.dict_hold == -1,
          "set: dict_hold auto");
    check(chatc_set(&c, "dict_hold", "maybe") == 1 && c.dict_hold == -1,
          "set: junk dict_hold rejected");
    check(chatc_set(&c, "dict_silence", "1800") == 0 && c.dict_silence == 1800,
          "set: dictation pause length");
    check(chatc_set(&c, "dict_silence", "20000") == 0 && c.dict_silence == 10000,
          "set: dictation pause capped at 10 s");
    check(chatc_set(&c, "dict_silence", "-1") == 1 && c.dict_silence == 10000,
          "set: negative dictation pause rejected");
    check(chatc_set(&c, "dict_silence", "900") == 0 && c.dict_silence == 900,
          "set: dictation pause for the save");
    check(chatc_set(&c, "hands_free", "on") == 0 && c.hands_free == 1,
          "set: hands_free on");
    check(chatc_set(&c, "hands_free", "maybe") == 1 && c.hands_free == 1,
          "set: junk hands_free rejected without changes");
    check(chatc_set(&c, "wake_word", "кеплер") == 0 &&
          !strcmp(c.wake_word, "кеплер"), "set: wake_word");
    check(chatc_set(&c, "wake_word", "off") == 0 && c.wake_word[0] == 0,
          "set: wake_word off means any speech");
    check(chatc_set(&c, "wake_word", "any") == 0 && c.wake_word[0] == 0,
          "set: wake_word any means any speech");
    char longwake[96];
    memset(longwake, 'w', sizeof longwake - 1);
    longwake[sizeof longwake - 1] = 0;
    check(chatc_set(&c, "wake_word", longwake) == 1 && c.wake_word[0] == 0,
          "set: overly long wake_word rejected");
    check(chatc_set(&c, "wake_word", "кеплер") == 0 &&
          !strcmp(c.wake_word, "кеплер"),
          "set: wake_word for the save");
    check(chatc_set(&c, "barge_in", "on") == 0 && c.barge_in == 1,
          "set: barge_in on");
    check(chatc_set(&c, "barge_in", "maybe") == 1 && c.barge_in == 1,
          "set: junk barge_in rejected without changes");
    check(chatc_set(&c, "dict_hold", "on") == 0 && c.dict_hold == 1,
          "set: dict_hold on for the save");
    check(chatc_set(&c, "update_check", "off") == 0 && c.update_check == 0,
          "set: update check off");
    check(chatc_set(&c, "update_check", "on") == 0 && c.update_check == 1,
          "set: update check on");
    check(chatc_set(&c, "nope", "1") == 1, "set: unknown key rejected");

    snprintf(c.model, sizeof c.model, "%s/my model.gguf", dir);
    c.seed = 123456789u;
    c.seed_set = 1;
    check(chatc_save(&c) == 0, "save: writes the user file");
    struct stat st;
    check(stat(user, &st) == 0 && S_ISREG(st.st_mode), "save: file exists");

    ChatConfig d;
    chatc_defaults(&d);
    check(chatc_load(&d) == 0, "reload: after save");
    check(d.temp > 0.54f && d.temp < 0.56f && !strcmp(d.mode, "agent") &&
          d.seed_set && d.seed == 123456789u && !strcmp(d.model, c.model) &&
          !strcmp(d.lang, "ru") && d.compact == 1 && d.compact_pct == 99 &&
          d.mcp == 1 && d.snap == 0 && d.snap_every == 9 &&
          d.keep_days == 30 && d.keep_mb == 200 && d.keep_auto == 1 &&
          d.speak == 1 && d.speak_auto == 1 && d.speak_max == 800 &&
          !strcmp(d.speak_model, "/tmp/tts") && d.dict_hold == 1 &&
          d.dict_silence == 900 && !strcmp(d.place, "sequential") &&
          d.hands_free == 1 && !strcmp(d.wake_word, "кеплер") &&
          d.barge_in == 1 && d.mouse == 1,
          "reload: values round-trip (path with a space, seed, mode, compaction)");
    {
        const char *saved = slurp(user);
        check(strstr(saved, "hands_free on\n") &&
              strstr(saved, "wake_word кеплер\n") &&
              strstr(saved, "barge_in on\n"),
              "save: hands_free, wake_word and barge_in are persisted");
    }
    check(strstr(slurp(user), "settings v2") != NULL,
          "save: file carries the v2 header");

    // An old user config with mouse on keeps its explicit value now that
    // mouse capture is the default again.
    put(user, "# kepler chat settings — written by /settings and /set\n"
              "mode chat\nmouse on\nlang ru\n");
    chatc_load(&d);
    check(d.mouse == 1 && !strcmp(d.lang, "ru"),
          "load: legacy mouse on is kept");
    // A hand-written file without the old header keeps its explicit choice.
    put(user, "mouse on\n");
    chatc_load(&d);
    check(d.mouse == 1, "load: explicit mouse on without legacy header is kept");
    put(user, "# kepler chat settings v2 — written by /settings and /set\n"
              "mouse on\n");
    chatc_load(&d);
    check(d.mouse == 1, "load: v2 file keeps mouse on");

    // Fresh defaults: snapshot on, pruning configured but effectively off.
    ChatConfig f;
    chatc_defaults(&f);
    check(f.snap == 1 && f.snap_every == 4, "defaults: snapshots on");
    check(f.keep_days >= 3650 && f.keep_mb >= 102400 && f.keep_auto == 0,
          "defaults: retention configured, automatic pruning off");

    // The system file must not be touched by a save.
    char syscopy[512];
    snprintf(syscopy, sizeof syscopy, "%s/system.copy", dir);
    put(syscopy, slurp(sys));
    check(!strcmp(slurp(syscopy),
                  "temp 0.30\nmode agent\nmax_steps 3\ncompact off\ncompact_pct 75\n"
                  "mcp off\nmouse off\nunknown_key x\n"),
          "save: system file unchanged");

    // A user file with '=' and comments parses too.
    put(user, "# comment\nmode = plan\n  temp 0.2  \nlang = ru\n");
    chatc_load(&d);
    check(!strcmp(d.mode, "plan") && d.temp > 0.19f && d.temp < 0.21f,
          "load: '=' separator, comments and padding");

    // Print lists every value in key/value form.
    char buf[2048];
    FILE *mf = fmemopen(buf, sizeof buf, "w");
    chatc_print(mf, &d);
    fclose(mf);
    check(strstr(buf, "mode plan") && strstr(buf, "mouse off") &&
          strstr(buf, "temp 0.2") && strstr(buf, "lang ru") &&
          strstr(buf, "compact off") && strstr(buf, "compact_pct 75") &&
          strstr(buf, "mcp off") && strstr(buf, "dict_hold auto") &&
          strstr(buf, "dict_silence 0") && strstr(buf, "hands_free off") &&
          strstr(buf, "wake_word any") && strstr(buf, "barge_in off"),
          "print: key value lines");

    // Two saves in a row leave no temp file behind.
    put(user, "temp 0.4\n");
    chatc_load(&d);
    chatc_save(&d);
    chatc_save(&d);
    snprintf(tmp, sizeof tmp, "%s.tmp", user);
    check(access(tmp, F_OK) != 0, "save: no temporary file left behind");

    unlink(user);
    unlink(sys);
    unlink(syscopy);
    char cook[512];
    snprintf(cook, sizeof cook, "%s/kepler", cfgdir);
    rmdir(cook);
    rmdir(cfgdir);
    rmdir(dir);
    printf("\nchat config: %s (%d failures)\n", failures ? "FAILED" : "all checks passed", failures);
    return failures ? 1 : 0;
}
