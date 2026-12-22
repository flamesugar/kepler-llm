// chat_config.c — layered settings for the terminal chat (frontend code).
#include "chat_config.h"
#include "kl_util.h"
#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CFG_MAX_BYTES (64 * 1024)

int chatc_user_path(char *out, size_t cap) {
    const char *e = getenv("KLLM_CHAT_CONFIG");
    if (e && *e) return snprintf(out, cap, "%s", e) < (int)cap - 1 ? 0 : -1;
    const char *xdg = getenv("XDG_CONFIG_HOME");
    int n;
    if (xdg && *xdg) n = snprintf(out, cap, "%s/kepler/chat.conf", xdg);
    else n = snprintf(out, cap, "%s/.config/kepler/chat.conf", kl_home());
    return n > 0 && (size_t)n < cap - 1 ? 0 : -1;
}

int chatc_sys_path(char *out, size_t cap) {
    const char *e = getenv("KLLM_CHAT_SYS_CONFIG");
    int n = snprintf(out, cap, "%s", e && *e ? e : "/etc/kepler/chat.conf");
    return n > 0 && (size_t)n < cap - 1 ? 0 : -1;
}

// Interface language from the POSIX locale (LC_ALL > LC_MESSAGES > LANG >
// LANGUAGE). Only ru* and C/POSIX are distinguished; anything else stays en.
static const char *locale_lang(void) {
    static const char *vars[] = { "LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE" };
    for (size_t i = 0; i < sizeof vars / sizeof vars[0]; i++) {
        const char *v = getenv(vars[i]);
        if (!v || !*v) continue;
        int ru = (v[0] == 'r' || v[0] == 'R') && (v[1] == 'u' || v[1] == 'U') &&
                 (v[2] == 0 || v[2] == '_' || v[2] == '-' || v[2] == '.' ||
                  v[2] == '@' || v[2] == ':');
        return ru ? "ru" : "en";
    }
    return "en";
}

void chatc_defaults(ChatConfig *c) {
    memset(c, 0, sizeof *c);
    snprintf(c->mode, sizeof c->mode, "chat");
    c->temp = 0.70f;
    c->top_k = 40;
    c->top_p = 0.95f;
    c->min_p = 0.05f;
    c->repeat_penalty = 1.05f;
    c->repeat_last = 64;
    c->n_predict = 1024;
    c->max_steps = 0;
    c->compact = 1;
    c->compact_pct = 75;
    c->mcp = 1;
    c->log = 1;
    c->snap = 1;
    c->snap_every = 4;
    // Large enough that a normal install never prunes; /sessions clean or an
    // explicit keep_days/keep_mb decides what is old.
    c->keep_days = 3650;
    c->keep_mb = 102400;
    c->keep_auto = 0;
    c->stats = 1;
    // Mouse capture is on by default: wheel scrolls the transcript and a
    // click focuses the input. Shift+drag still selects text in most
    // terminals; /set mouse off (or Ctrl+O) disables capture when needed.
    c->mouse = 1;
    c->update_check = 1;
    snprintf(c->lang, sizeof c->lang, "%s", locale_lang());
    snprintf(c->asr_model, sizeof c->asr_model, "gigaam-v4-e2e-ctc");
    c->asr_cmd[0] = 0;
    c->asr_auto_pull = 0;
    // Long dictation is the normal case for agent/plan, where the first half
    // of a phrase would send the model down the wrong path. Auto keeps the
    // old single-phrase behaviour in plain chat and holds the line in agent
    // and plan.
    c->dict_hold = -1;
    c->dict_silence = 0;
    c->hands_free = 0;
    c->wake_word[0] = 0;
    c->barge_in = 0;
    // Speaking costs seconds of CPU/GPU, so it is opt-in: the button works,
    // the automatic mode does not surprise anyone.
    c->speak = 0;
    c->speak_auto = 0;
    c->speak_model[0] = 0;
    c->speak_max = 0;
    snprintf(c->place, sizeof c->place, "auto");
    tool_policy_init(&c->policy);
}

// ---- values ---------------------------------------------------------------

static int parse_bool(const char *v, int *out) {
    if (!strcmp(v, "on") || !strcmp(v, "1") || !strcmp(v, "yes") || !strcmp(v, "true")) { *out = 1; return 0; }
    if (!strcmp(v, "off") || !strcmp(v, "0") || !strcmp(v, "no") || !strcmp(v, "false")) { *out = 0; return 0; }
    return -1;
}

static int parse_int(const char *v, int min, int *out) {
    char buf[64];
    snprintf(buf, sizeof buf, "%s", v);
    char *s = kl_trim(buf);
    if (!*s) return -1;
    char *end = NULL;
    errno = 0;
    long n = strtol(s, &end, 10);
    if (errno || !end || end == s || *end || n < min || n > INT32_MAX) return -1;
    *out = (int)n;
    return 0;
}

static int parse_float(const char *v, float min, float max, float *out) {
    char buf[64];
    snprintf(buf, sizeof buf, "%s", v);
    char *s = kl_trim(buf);
    if (!*s) return -1;
    char *end = NULL;
    errno = 0;
    double d = strtod(s, &end);
    if (errno || !end || end == s || *end || d < min || d > max) return -1;
    *out = (float)d;
    return 0;
}

// Returns 0 when applied, 1 on unknown key or bad value.
static int set_kv(ChatConfig *c, const char *key, const char *val) {
    if (!strcmp(key, "mode")) {
        if (strcmp(val, "chat") && strcmp(val, "agent") && strcmp(val, "plan")) return 1;
        snprintf(c->mode, sizeof c->mode, "%s", val);
    } else if (!strcmp(key, "model")) {
        kl_expand_tilde(val, c->model, sizeof c->model);
    } else if (!strcmp(key, "ctx")) {
        return parse_int(val, 0, &c->ctx);
    } else if (!strcmp(key, "temp")) {
        return parse_float(val, 0.0f, 100.0f, &c->temp);
    } else if (!strcmp(key, "top_k")) {
        return parse_int(val, 0, &c->top_k);
    } else if (!strcmp(key, "top_p")) {
        return parse_float(val, 0.0f, 1.0f, &c->top_p);
    } else if (!strcmp(key, "min_p")) {
        return parse_float(val, 0.0f, 1.0f, &c->min_p);
    } else if (!strcmp(key, "repeat")) {
        return parse_float(val, 0.0f, 100.0f, &c->repeat_penalty);
    } else if (!strcmp(key, "repeat_last")) {
        return parse_int(val, 0, &c->repeat_last);
    } else if (!strcmp(key, "n_predict")) {
        return parse_int(val, 0, &c->n_predict);
    } else if (!strcmp(key, "seed")) {
        char buf[64];
        snprintf(buf, sizeof buf, "%s", val);
        char *s = kl_trim(buf);
        char *end = NULL;
        errno = 0;
        unsigned long long n = strtoull(s, &end, 10);
        if (!*s || *s == '-' || errno || !end || end == s || *end) return 1;
        c->seed = n;
        c->seed_set = 1;
    } else if (!strcmp(key, "think")) {
        return parse_bool(val, &c->think);
    } else if (!strcmp(key, "stats")) {
        return parse_bool(val, &c->stats);
    } else if (!strcmp(key, "greedy")) {
        return parse_bool(val, &c->greedy);
    } else if (!strcmp(key, "allow_tools")) {
        return parse_bool(val, &c->allow_tools);
    } else if (!strcmp(key, "max_steps")) {
        return parse_int(val, 0, &c->max_steps);
    } else if (!strcmp(key, "compact")) {
        return parse_bool(val, &c->compact);
    } else if (!strcmp(key, "compact_pct")) {
        if (parse_int(val, 50, &c->compact_pct)) return 1;
        if (c->compact_pct > 99) c->compact_pct = 99;
    } else if (!strcmp(key, "mcp")) {
        return parse_bool(val, &c->mcp);
    } else if (!strcmp(key, "log")) {
        return parse_bool(val, &c->log);
    } else if (!strcmp(key, "snap")) {
        return parse_bool(val, &c->snap);
    } else if (!strcmp(key, "snap_every")) {
        if (parse_int(val, 1, &c->snap_every)) return 1;
        if (c->snap_every > 50) c->snap_every = 50;
    } else if (!strcmp(key, "keep_days")) {
        if (parse_int(val, 0, &c->keep_days)) return 1;
    } else if (!strcmp(key, "keep_mb")) {
        if (parse_int(val, 0, &c->keep_mb)) return 1;
    } else if (!strcmp(key, "keep_auto")) {
        return parse_bool(val, &c->keep_auto);
    } else if (!strcmp(key, "mouse")) {
        return parse_bool(val, &c->mouse);
    } else if (!strcmp(key, "update_check")) {
        return parse_bool(val, &c->update_check);
    } else if (!strcmp(key, "lang") || !strcmp(key, "language")) {
        if (strcmp(val, "en") && strcmp(val, "ru")) return 1;
        snprintf(c->lang, sizeof c->lang, "%s", val);
    } else if (!strcmp(key, "asr_model")) {
        if (!*val || strlen(val) >= sizeof c->asr_model) return 1;
        snprintf(c->asr_model, sizeof c->asr_model, "%s", val);
    } else if (!strcmp(key, "asr_cmd")) {
        if (strlen(val) >= sizeof c->asr_cmd) return 1;
        snprintf(c->asr_cmd, sizeof c->asr_cmd, "%s", val);
    } else if (!strcmp(key, "asr_auto_pull")) {
        return parse_bool(val, &c->asr_auto_pull);
    } else if (!strcmp(key, "dict_hold")) {
        if (!strcmp(val, "auto")) { c->dict_hold = -1; return 0; }
        return parse_bool(val, &c->dict_hold);
    } else if (!strcmp(key, "dict_silence")) {
        if (parse_int(val, 0, &c->dict_silence)) return 1;
        if (c->dict_silence > 10000) c->dict_silence = 10000;
    } else if (!strcmp(key, "hands_free")) {
        return parse_bool(val, &c->hands_free);
    } else if (!strcmp(key, "wake_word")) {
        if (!strcmp(val, "off") || !strcmp(val, "any") || !strcmp(val, "-")) {
            c->wake_word[0] = 0;
            return 0;
        }
        if (strlen(val) >= sizeof c->wake_word) return 1;
        snprintf(c->wake_word, sizeof c->wake_word, "%s", val);
    } else if (!strcmp(key, "barge_in")) {
        return parse_bool(val, &c->barge_in);
    } else if (!strcmp(key, "speak")) {
        return parse_bool(val, &c->speak);
    } else if (!strcmp(key, "speak_auto")) {
        return parse_bool(val, &c->speak_auto);
    } else if (!strcmp(key, "speak_model")) {
        if (strlen(val) >= sizeof c->speak_model) return 1;
        snprintf(c->speak_model, sizeof c->speak_model, "%s", val);
    } else if (!strcmp(key, "speak_max")) {
        if (parse_int(val, 0, &c->speak_max)) return 1;
    } else if (!strcmp(key, "policy")) {
        return tool_policy_add_spec(&c->policy, val);
    } else if (!strcmp(key, "place") || !strcmp(key, "layout")) {
        if (strcmp(val, "auto") && strcmp(val, "voice_gpu") &&
            strcmp(val, "voice_cpu") && strcmp(val, "llm_cpu") &&
            strcmp(val, "sequential")) return 1;
        snprintf(c->place, sizeof c->place, "%s", val);
    } else {
        return 1;
    }
    return 0;
}

int chatc_set(ChatConfig *c, const char *key, const char *val) {
    if (!c || !key || !val) return 1;
    return set_kv(c, key, val) == 0 ? 0 : 1;
}

// ---- files ----------------------------------------------------------------

static int load_file(ChatConfig *c, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 1;
    char *line = NULL;
    size_t cap = 0;
    ssize_t n;
    long total = 0;
    while ((n = getline(&line, &cap, f)) >= 0) {
        total += n;
        if (total > CFG_MAX_BYTES) break;
        char *s = kl_trim(line);
        if (!*s || *s == '#' || *s == ';') continue;
        char *sep = s;
        while (*sep && *sep != ' ' && *sep != '\t' && *sep != '=') sep++;
        char key[64];
        size_t kl = (size_t)(sep - s);
        if (kl == 0 || kl >= sizeof key) continue;
        memcpy(key, s, kl);
        key[kl] = 0;
        char *val = sep;
        while (*val == ' ' || *val == '\t') val++;
        if (*val == '=') val++;
        val = kl_trim(val);
        set_kv(c, key, val);       // unknown keys are ignored on load
    }
    free(line);
    fclose(f);
    return 0;
}

int chatc_load(ChatConfig *c) {
    return chatc_load_from(c, NULL);
}

int chatc_load_from(ChatConfig *c, const ChatConfig *base) {
    if (!c) return -1;
    if (base) *c = *base;
    else chatc_defaults(c);
    char path[1024];
    if (chatc_sys_path(path, sizeof path) == 0) load_file(c, path);
    if (chatc_user_path(path, sizeof path) == 0) load_file(c, path);
    return 0;
}

static int mkparents(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0755) && errno != EEXIST) return -1;
        *p = '/';
    }
    return 0;
}

int chatc_save(const ChatConfig *c) {
    char path[1024];
    if (!c || chatc_user_path(path, sizeof path)) return -1;
    if (mkparents(path)) return -1;

    char tmp[1100];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int bad = 0;
    bad |= fprintf(f, "# kepler chat settings v2 — written by /settings and /set\n") < 0;
    if (c->model[0]) bad |= fprintf(f, "model %s\n", c->model) < 0;
    bad |= fprintf(f, "mode %s\n", c->mode) < 0;
    bad |= fprintf(f, "ctx %d\n", c->ctx) < 0;
    bad |= fprintf(f, "temp %g\n", c->temp) < 0;
    bad |= fprintf(f, "top_k %d\n", c->top_k) < 0;
    bad |= fprintf(f, "top_p %g\n", c->top_p) < 0;
    bad |= fprintf(f, "min_p %g\n", c->min_p) < 0;
    bad |= fprintf(f, "repeat %g\n", c->repeat_penalty) < 0;
    bad |= fprintf(f, "repeat_last %d\n", c->repeat_last) < 0;
    bad |= fprintf(f, "n_predict %d\n", c->n_predict) < 0;
    if (c->seed_set) bad |= fprintf(f, "seed %llu\n", c->seed) < 0;
    bad |= fprintf(f, "think %s\n", c->think ? "on" : "off") < 0;
    bad |= fprintf(f, "stats %s\n", c->stats ? "on" : "off") < 0;
    bad |= fprintf(f, "greedy %s\n", c->greedy ? "on" : "off") < 0;
    bad |= fprintf(f, "allow_tools %s\n", c->allow_tools ? "on" : "off") < 0;
    bad |= fprintf(f, "max_steps %d\n", c->max_steps) < 0;
    bad |= fprintf(f, "compact %s\n", c->compact ? "on" : "off") < 0;
    bad |= fprintf(f, "compact_pct %d\n", c->compact_pct) < 0;
    bad |= fprintf(f, "mcp %s\n", c->mcp ? "on" : "off") < 0;
    bad |= fprintf(f, "log %s\n", c->log ? "on" : "off") < 0;
    bad |= fprintf(f, "snap %s\n", c->snap ? "on" : "off") < 0;
    bad |= fprintf(f, "snap_every %d\n", c->snap_every) < 0;
    bad |= fprintf(f, "keep_days %d\n", c->keep_days) < 0;
    bad |= fprintf(f, "keep_mb %d\n", c->keep_mb) < 0;
    bad |= fprintf(f, "keep_auto %s\n", c->keep_auto ? "on" : "off") < 0;
    bad |= fprintf(f, "mouse %s\n", c->mouse ? "on" : "off") < 0;
    bad |= fprintf(f, "update_check %s\n", c->update_check ? "on" : "off") < 0;
    bad |= fprintf(f, "lang %s\n", c->lang[0] ? c->lang : "en") < 0;
    if (c->speak_model[0]) bad |= fprintf(f, "speak_model %s\n", c->speak_model) < 0;
    bad |= fprintf(f, "speak %s\n", c->speak ? "on" : "off") < 0;
    bad |= fprintf(f, "speak_auto %s\n", c->speak_auto ? "on" : "off") < 0;
    bad |= fprintf(f, "speak_max %d\n", c->speak_max) < 0;
    bad |= fprintf(f, "asr_model %s\n",
                   c->asr_model[0] ? c->asr_model : "gigaam-v4-e2e-ctc") < 0;
    if (c->asr_cmd[0]) bad |= fprintf(f, "asr_cmd %s\n", c->asr_cmd) < 0;
    bad |= fprintf(f, "asr_auto_pull %s\n", c->asr_auto_pull ? "on" : "off") < 0;
    bad |= fprintf(f, "place %s\n", c->place[0] ? c->place : "auto") < 0;
    bad |= fprintf(f, "dict_hold %s\n",
                   c->dict_hold < 0 ? "auto" : c->dict_hold ? "on" : "off") < 0;
    bad |= fprintf(f, "dict_silence %d\n", c->dict_silence) < 0;
    bad |= fprintf(f, "hands_free %s\n", c->hands_free ? "on" : "off") < 0;
    bad |= fprintf(f, "wake_word %s\n", c->wake_word[0] ? c->wake_word : "off") < 0;
    bad |= fprintf(f, "barge_in %s\n", c->barge_in ? "on" : "off") < 0;
    for (int i = 0; i < c->policy.n; i++) {
        const ToolPolicyRule *r = &c->policy.v[i];
        bad |= fprintf(f, "policy %s %s %s\n", r->tool, r->resource,
                       tool_policy_effect_name((ToolPolicyEffect)r->effect)) < 0;
    }
    if (fflush(f) || ferror(f)) bad = 1;
    if (fclose(f)) bad = 1;
    if (bad) { unlink(tmp); return -1; }
    if (rename(tmp, path)) { unlink(tmp); return -1; }
    return 0;
}

void chatc_print(FILE *f, const ChatConfig *c) {
    if (!f || !c) return;
    if (c->model[0]) fprintf(f, "model %s\n", c->model);
    fprintf(f, "mode %s\nctx %d\ntemp %g\ntop_k %d\ntop_p %g\nmin_p %g\n"
               "repeat %g\nrepeat_last %d\nn_predict %d\n",
            c->mode, c->ctx, c->temp, c->top_k, c->top_p, c->min_p,
            c->repeat_penalty, c->repeat_last, c->n_predict);
    if (c->seed_set) fprintf(f, "seed %llu\n", c->seed);
    fprintf(f, "think %s\nstats %s\ngreedy %s\nallow_tools %s\nmax_steps %d\n"
               "compact %s\ncompact_pct %d\nmcp %s\nlog %s\nsnap %s\n"
               "snap_every %d\nkeep_days %d\nkeep_mb %d\nkeep_auto %s\n"
               "mouse %s\nupdate_check %s\nlang %s\nasr_model %s\nasr_cmd %s\nasr_auto_pull %s\n"
               "speak %s\nspeak_auto %s\nspeak_model %s\nspeak_max %d\n"
               "place %s\ndict_hold %s\ndict_silence %d\n"
               "hands_free %s\nwake_word %s\nbarge_in %s\n",
            c->think ? "on" : "off", c->stats ? "on" : "off",
            c->greedy ? "on" : "off", c->allow_tools ? "on" : "off",
            c->max_steps, c->compact ? "on" : "off", c->compact_pct,
            c->mcp ? "on" : "off", c->log ? "on" : "off",
            c->snap ? "on" : "off", c->snap_every,
            c->keep_days, c->keep_mb, c->keep_auto ? "on" : "off",
            c->mouse ? "on" : "off", c->update_check ? "on" : "off",
            c->lang[0] ? c->lang : "en",
            c->asr_model[0] ? c->asr_model : "gigaam-v4-e2e-ctc",
            c->asr_cmd, c->asr_auto_pull ? "on" : "off",
            c->speak ? "on" : "off", c->speak_auto ? "on" : "off",
            c->speak_model, c->speak_max,
            c->place[0] ? c->place : "auto",
            c->dict_hold < 0 ? "auto" : c->dict_hold ? "on" : "off",
            c->dict_silence,
            c->hands_free ? "on" : "off",
            c->wake_word[0] ? c->wake_word : "any",
            c->barge_in ? "on" : "off");
    for (int i = 0; i < c->policy.n; i++) {
        const ToolPolicyRule *r = &c->policy.v[i];
        fprintf(f, "policy %s %s %s\n", r->tool, r->resource,
                tool_policy_effect_name((ToolPolicyEffect)r->effect));
    }
}
