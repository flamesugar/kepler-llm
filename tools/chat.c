// chat.c — interactive chat (Ollama-style) over the runtime.
//
// No -p and a TTY on stdin => REPL with slash commands. With -p (or piped
// stdin, unless --repl) it runs a single turn and exits.
#include "clocksub.h"
#include "chat.h"
#include "chat_internal.h"
#include "chat_engine.h"
#include "agent_tools.h"
#include "chat_config.h"
#include "chat_ui.h"
#include "oneshot.h"
#include "tool_policy.h"
#include "lineedit.h"
#include "mcp.h"
#include "ngram.h"
#include "remote.h"
#include "runtime.h"
#include "session_log.h"
#include "update_check.h"
#include "think.h"
#include "tool_guard.h"
#include "config.h"
#include "vision.h"
#include "vision_find.h"
#include "audio_capture.h"
#include "asr.h"
#include "tts.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <limits.h>
#include <time.h>
#include <unistd.h>
#include <signal.h>
#include <errno.h>
#include <termios.h>
#include <poll.h>
#include <dirent.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <pthread.h>

static void usage(const char *a0) {
    fprintf(stderr,
        "usage: %s [options]        (no -p on a TTY -> interactive chat)\n"
        "  -m, --model PATH     GGUF file (or set KLLM_MODEL)\n"
        "  -p, --prompt TEXT    one-shot prompt\n"
        "      --sys TEXT       system message\n"
        "      --think          enable thinking prefix\n"
        "      --greedy         greedy decoding with sampling penalties (see --raw-greedy)\n"
        "      --raw-greedy     bare argmax on the logits, no repetition penalty\n"
        "      --show-all       print everything to stdout, thinking included\n"
        "      --temp F         temperature (default 0.7, <=0 => greedy)\n"
        "      --top-k N        default 20\n"
        "      --top-p F        default 0.8\n"
        "      --min-p F        default 0.0\n"
        "      --repeat-penalty F  default 1.05, Qwen generation_config\n"
        "      --repeat-last N  default 64\n"
        "      --seed N\n"
        "  -n, --n-predict N    max new tokens per turn (default 1024; <=0 = until EOS/ctx)\n"
        "      --ctx N          context size (default 8192, `auto` = fit VRAM)\n"
        "      --n-gpu-layers N, -ngl N  last N layers on GPU (0=CPU, default auto)\n"
        "      --raw            no chat template\n"
        "      --mode M         chat | agent | plan (default chat; agent/plan also\n"
        "                       work with -p/piped stdin as a headless tool loop)\n"
        "      --allow-tools    run tools without asking (agent mode; scripts)\n"
        "      --auto           approve policy 'ask' calls unless explicitly denied\n"
        "      --policy SPEC    add a rule for this run: \"tool pattern allow|ask|deny\"\n"
        "      --max-steps N    hard ceiling on tool rounds per turn (default 0 = no ceiling)\n"
        "                       (headless: ask-level calls are denied without a TTY unless\n"
        "                       --allow-tools/--auto or a policy allow rule says otherwise)\n"
        "      --settings       open the settings panel and exit (no model needed)\n"
        "      --place P        device layout: auto (default), voice_gpu, voice_cpu,\n"
        "                       llm_cpu, sequential (same as [runtime] place /\n"
        "                       KEPLER_PLACE)\n"
        "      --lang en|ru     interface language (also stored in chat.conf)\n"
        "      --repl           force the interactive loop even without a TTY\n"
        "      --session-journal FILE  append this headless turn to FILE\n"
        "                       (deterministic journal for a child session/task)\n"
        "      --image FILE     attach an image to the prompt (needs --mmproj,\n"
        "                       KEPLER_VISION_MMPROJ, a mmproj*.gguf next to the\n"
        "                       model or an installed vision model)\n"
        "      --mmproj FILE    vision projector GGUF/directory for --image\n"
        "      --mic            record one voice turn and use it as the prompt\n"
        "                       (asr_cmd or kepler-asr transcribes)\n"
        "      --hands-free     continuous voice loop: listen, answer, speak,\n"
        "                       listen again (Ctrl+C returns to the prompt)\n"
        "      --daemon, --chatd  run the persistent chatd service: one long-\n"
        "                       lived journal + AF_UNIX JSON control socket\n"
        "      --socket PATH    chatd control socket (also KEPLER_CHATD_SOCKET,\n"
        "                       $XDG_RUNTIME_DIR/kepler/chatd.sock)\n"
        "      --wake-word W    require this word at the start of a hands-free\n"
        "                       request (off/any = accept any speech)\n"
        "      --barge-in       hands-free: interrupt spoken replies when the\n"
        "                       wake word is heard during playback (opt-in)\n"
        "      --mic-file FILE  transcribe FILE.wav instead of recording (testing)\n"
        "      --loopback       record system output (speakers) instead of the mic\n"
        "      --audio-src DEV  capture source for --mic: arecord -D or parec --device\n"
        "      --asr-model M    recogniser model (default gigaam-v4-e2e-ctc)\n"
        "      --asr-cmd CMD    command turning a WAV path into a transcript\n"
        "      --asr-list       list voice models and whether they are downloaded\n"
        "      --asr-pull M     download voice model M now, then exit\n"
        "      --asr-auto-pull  allow --mic to download a missing model\n"
        "      --speak          speak replies on demand (Ctrl+T, /speak last)\n"
        "      --speak-auto     speak every reply without asking\n"
        "      --speak-model DIR  TTS model directory (speak_model)\n"
        "      --no-stats       hide the per-turn stats line\n", a0);
}

// ---- first-run voice setup ------------------------------------------------

// A small marker in $XDG_STATE_HOME keeps the optional package offer to the
// first interactive launch; delete it (or run `kepler voice pull ...`) to see
// the offer again.
static int voice_prompt_path(char *out, size_t cap) {
    const char *state = getenv("XDG_STATE_HOME");
    int n;
    if (state && *state) {
        n = snprintf(out, cap, "%s/kepler/voice-prompted", state);
    } else {
        const char *home = getenv("HOME");
        if (!home || !*home) home = ".";
        n = snprintf(out, cap, "%s/.local/state/kepler/voice-prompted", home);
    }
    return n > 0 && (size_t)n < cap ? 0 : -1;
}

static int voice_prompt_seen(void) {
    char path[1024];
    return voice_prompt_path(path, sizeof path) == 0 && access(path, F_OK) == 0;
}

static void voice_prompt_mark(void) {
    char path[1024];
    if (voice_prompt_path(path, sizeof path)) return;
    char dir[1024];
    snprintf(dir, sizeof dir, "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash) *slash = 0;
    for (char *q = dir + 1; *q; q++) {
        if (*q != '/') continue;
        *q = 0;
        mkdir(dir, 0755);
        *q = '/';
    }
    mkdir(dir, 0755);
    FILE *f = fopen(path, "wb");
    if (f) fclose(f);
}

static int yes_answer(const char *s) {
    if (!s) return 0;
    while (*s == ' ' || *s == '\t') s++;
    if (*s == 'y' || *s == 'Y') return 1;
    const unsigned char *u = (const unsigned char *)s;
    // UTF-8 Cyrillic "д"/"Д": both start with D0, followed by B4 or 94.
    return u[0] == 0xD0 && (u[1] == 0xB4 || u[1] == 0x94);
}

static int run_kepler_voice_pull(int need_asr, int need_tts) {
    char exe[PATH_MAX], kpath[PATH_MAX];
    snprintf(exe, sizeof exe, "%s", g_exe ? g_exe : "");
    int sibling = 0;
    char *slash = strrchr(exe, '/');
    if (slash) {
        *slash = 0;
        if (snprintf(kpath, sizeof kpath, "%s/kepler", exe) < (int)sizeof kpath &&
            access(kpath, X_OK) == 0)
            sibling = 1;
    }
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        char *av[8];
        int n = 0;
        av[n++] = (char *)"kepler";
        av[n++] = (char *)"voice";
        av[n++] = (char *)"pull";
        if (need_asr) av[n++] = (char *)"gigaam-v4-ctc";
        if (need_tts) av[n++] = (char *)"silero-v5-6-ru";
        av[n] = NULL;
        if (sibling) execv(kpath, av);
        else execvp("kepler", av);
        _exit(127);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(st) && WEXITSTATUS(st) == 0 ? 0 : -1;
}

int main(int argc, char **argv) {
    static char exe[4096];
    ssize_t el = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (el > 0) { exe[el] = 0; g_exe = exe; } else { g_exe = argv[0]; }
    KeplerConfig kc;
    kc_defaults(&kc);
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--config") && i + 1 < argc) { setenv("KEPLER_CONFIG", argv[++i], 1); }
    kc_load_default(&kc);
    kc_export_kv(&kc);
    if (!getenv("KLLM_CPU") && kc_backend_cpu(&kc)) setenv("KLLM_CPU", "1", 1);
    if (kc.threads > 0 && !getenv("KLLM_THREADS")) {
        char tb[16];
        snprintf(tb, sizeof tb, "%d", kc.threads);
        setenv("KLLM_THREADS", tb, 1);
    }

    ChatConfig base;
    chatc_defaults(&base);
    snprintf(base.model, sizeof base.model, "%s", kc.model);
    snprintf(base.place, sizeof base.place, "%s", kc.place);
    base.ctx = kc.ctx;
    base.temp = kc.temp;
    base.top_k = kc.top_k;
    base.top_p = kc.top_p;
    base.min_p = kc.min_p;
    base.repeat_penalty = kc.repeat_penalty;
    base.repeat_last = kc.repeat_last;
    base.n_predict = kc.n_predict;
    ChatConfig cfg;
    chatc_load_from(&cfg, &base);

    const char *model = getenv("KLLM_MODEL");
    if (!model && cfg.model[0]) model = cfg.model;
    if (!model && kc.model[0]) model = kc.model;
    const char *prompt = NULL, *sys = NULL;
    const char *image_path = NULL, *mmproj_path = NULL, *mic_file = NULL;
    int want_json = 0, want_quiet = 0;
    const char *attach_files[32]; int n_attach = 0;   // --file PATH (repeatable)
    const char *asr_pull = NULL, *place_arg = NULL;
    int repl_forced = 0, ctx = kc.ctx, settings_only = 0, mic_on = 0, asr_list = 0;
    int hands_free_cli = 0, daemon_mode = 0;
    const char *socket_arg = NULL;

    Chat c; memset(&c, 0, sizeof c);
    setvbuf(stdin, NULL, _IONBF, 0);   // exec must not lose buffered input
    snprintf(c.model_dir, sizeof c.model_dir, "%s", kc.model_dir);
    if (mmproj_path) snprintf(c.mmproj_arg, sizeof c.mmproj_arg, "%s", mmproj_path);
    sp_defaults(&c.sp);
    c.mode = MODE_CHAT;
    c.max_steps = 0;
    c.cmode = CHAT_MODE_QWEN;
    c.cfg = cfg;
    c.policy_cli_from = cfg.policy.n;   // --policy adds rules after these
    c.sp.temp = kc.temp;
    c.sp.top_k = kc.top_k;
    c.sp.top_p = kc.top_p;
    c.sp.min_p = kc.min_p;
    c.sp.repeat_penalty = kc.repeat_penalty;
    c.sp.repeat_last = kc.repeat_last;
    c.sp.seed = kc.seed;
    c.npred = kc.n_predict;
    c.stats_on = 1;

    // chat.conf sits between kepler.conf and the command line.
    c.sp.temp = cfg.temp;
    c.sp.top_k = cfg.top_k;
    c.sp.top_p = cfg.top_p;
    c.sp.min_p = cfg.min_p;
    c.sp.repeat_penalty = cfg.repeat_penalty;
    c.sp.repeat_last = cfg.repeat_last;
    if (cfg.seed_set) c.sp.seed = cfg.seed;
    c.npred = cfg.n_predict;
    c.think = cfg.think;
    c.greedy = cfg.greedy;
    if (c.greedy) c.sp.temp = 0.0f;
    c.stats_on = cfg.stats;
    c.allow_tools = cfg.allow_tools;
    c.max_steps = cfg.max_steps;
    if (!strcmp(cfg.mode, "agent")) c.mode = MODE_AGENT;
    else if (!strcmp(cfg.mode, "plan")) c.mode = MODE_PLAN;
    if (cfg.ctx > 0) ctx = cfg.ctx;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(a, "-m") || !strcmp(a, "--model"))          { model = v; i++; }
        else if (!strcmp(a, "-p") || !strcmp(a, "--prompt"))    { prompt = v; i++; }
        else if (!strcmp(a, "--sys"))                           { sys = v; i++; }
        else if (!strcmp(a, "--raw"))                           { c.raw = 1; }
        else if (!strcmp(a, "--format") || !strcmp(a, "-f")) {
            if (!strcmp(v, "json") || !strcmp(v, "ndjson")) want_json = 1;
            else if (!strcmp(v, "default") || !strcmp(v, "text")) want_json = 0;
            else { fprintf(stderr, "chat: --format must be default or json\n"); return 1; }
            i++;
        }
        else if (!strcmp(a, "--json"))                           { want_json = 1; }
        else if (!strcmp(a, "--quiet") || !strcmp(a, "-q"))      { want_quiet = 1; }
        else if (!strcmp(a, "--think"))                         { c.think = 1; }
        else if (!strcmp(a, "--greedy"))                        { c.greedy = 1; c.sp.temp = 0.0f; }
        else if (!strcmp(a, "--raw-greedy"))                    { c.raw_greedy = 1; }
        else if (!strcmp(a, "--show-all"))                      { c.show_all = 1; }
        else if (!strcmp(a, "--temp"))                          { c.sp.temp = (float)atof(v); i++; }
        else if (!strcmp(a, "--top-k"))                         { c.sp.top_k = atoi(v); i++; }
        else if (!strcmp(a, "--top-p"))                         { c.sp.top_p = (float)atof(v); i++; }
        else if (!strcmp(a, "--min-p"))                         { c.sp.min_p = (float)atof(v); i++; }
        else if (!strcmp(a, "--repeat-penalty"))                { c.sp.repeat_penalty = (float)atof(v); i++; }
        else if (!strcmp(a, "--repeat-last"))                   { c.sp.repeat_last = atoi(v); i++; }
        else if (!strcmp(a, "--seed"))                          { c.sp.seed = strtoull(v, NULL, 10); i++; }
        else if (!strcmp(a, "-n") || !strcmp(a, "--n-predict")) { c.npred = atoi(v); i++; }
        else if (!strcmp(a, "--ctx"))                           { ctx = atoi(v); i++; }
        else if (!strcmp(a, "--n-gpu-layers") || !strcmp(a, "-ngl")) { setenv("KLLM_GPU_LAYERS", v, 1); i++; }
        else if (!strcmp(a, "--mode"))                          {
            if (!strcmp(v, "agent")) c.mode = MODE_AGENT;
            else if (!strcmp(v, "plan")) c.mode = MODE_PLAN;
            else if (!strcmp(v, "chat")) c.mode = MODE_CHAT;
            else { fprintf(stderr, "chat: unknown --mode %s (chat|agent|plan)\n", v); return 1; }
            i++;
        }
        else if (!strcmp(a, "--allow-tools"))                   { c.allow_tools = 1; }
        else if (!strcmp(a, "--auto"))                          { c.auto_approve = 1; }
        else if (!strcmp(a, "--policy")) {
            if (!v[0] || tool_policy_add_spec(&c.cfg.policy, v) != 0) {
                fprintf(stderr, "chat: --policy expects "
                        "\"<tool> <pattern> <allow|ask|deny>\"\n");
                return 1;
            }
            i++;
        }
        else if (!strcmp(a, "--max-steps"))                     { c.max_steps = atoi(v); if (c.max_steps < 0) c.max_steps = 0; i++; }
        else if (!strcmp(a, "--repl"))                          { repl_forced = 1; }
        else if (!strcmp(a, "--daemon") || !strcmp(a, "--chatd")) { daemon_mode = 1; }
        else if (!strcmp(a, "--socket")) {
            if (!*v || strlen(v) >= PATH_MAX) {
                fprintf(stderr, "chat: --socket needs a socket path\n");
                return 1;
            }
            socket_arg = v; i++;
        }
        else if (!strcmp(a, "--session-journal")) {
            if (!v[0] || strlen(v) >= sizeof c.session_journal) {
                fprintf(stderr, "chat: --session-journal needs a journal path\n");
                return 1;
            }
            snprintf(c.session_journal, sizeof c.session_journal, "%s", v);
            i++;
        }
        else if (!strcmp(a, "--session-worker")) {
            if (!v[0] || strlen(v) >= sizeof c.session_worker) {
                fprintf(stderr, "chat: --session-worker needs a journal path\n");
                return 1;
            }
            snprintf(c.session_worker, sizeof c.session_worker, "%s", v);
            i++;
        }
        else if (!strcmp(a, "--image"))                         { image_path = v; i++; }
        else if (!strcmp(a, "--file") && n_attach < (int)(sizeof attach_files / sizeof attach_files[0]))
                                                                { attach_files[n_attach++] = v; i++; }
        else if (!strcmp(a, "--mmproj"))                        { mmproj_path = v; i++; }
        else if (!strcmp(a, "--mic"))                           { mic_on = 1; }
        else if (!strcmp(a, "--hands-free"))                    { c.cfg.hands_free = 1; hands_free_cli = 1; }
        else if (!strcmp(a, "--barge-in"))                      { c.cfg.barge_in = 1; }
        else if (!strcmp(a, "--wake-word"))                     {
            if (strlen(v) >= sizeof c.cfg.wake_word) {
                fprintf(stderr, "chat: --wake-word too long\n");
                return 1;
            }
            if (!strcmp(v, "off") || !strcmp(v, "any") || !strcmp(v, "-"))
                c.cfg.wake_word[0] = 0;
            else
                snprintf(c.cfg.wake_word, sizeof c.cfg.wake_word, "%s", v);
            i++;
        }
        else if (!strcmp(a, "--mic-file"))                      { mic_file = v; mic_on = 1; i++; }
        else if (!strcmp(a, "--loopback"))                      { setenv("KEPLER_AUDIO_SRC", "@DEFAULT_MONITOR@", 1); }
        else if (!strcmp(a, "--audio-src"))                     { setenv("KEPLER_AUDIO_SRC", v, 1); i++; }
        else if (!strcmp(a, "--asr-model"))                     {
            if (!*v || strlen(v) >= sizeof c.cfg.asr_model) { fprintf(stderr, "chat: bad --asr-model\n"); return 1; }
            snprintf(c.cfg.asr_model, sizeof c.cfg.asr_model, "%s", v); i++;
        }
        else if (!strcmp(a, "--asr-cmd"))                       {
            if (strlen(v) >= sizeof c.cfg.asr_cmd) { fprintf(stderr, "chat: --asr-cmd too long\n"); return 1; }
            snprintf(c.cfg.asr_cmd, sizeof c.cfg.asr_cmd, "%s", v); i++;
        }
        else if (!strcmp(a, "--asr-list"))                      { asr_list = 1; }
        else if (!strcmp(a, "--asr-pull"))                      { asr_pull = v; i++; }
        else if (!strcmp(a, "--asr-auto-pull"))                 { c.cfg.asr_auto_pull = 1; }
        else if (!strcmp(a, "--speak"))                         { c.cfg.speak = 1; }
        else if (!strcmp(a, "--speak-auto"))                    { c.cfg.speak = 1; c.cfg.speak_auto = 1; }
        else if (!strcmp(a, "--speak-model"))                   {
            if (strlen(v) >= sizeof c.cfg.speak_model) { fprintf(stderr, "chat: --speak-model too long\n"); return 1; }
            snprintf(c.cfg.speak_model, sizeof c.cfg.speak_model, "%s", v); i++;
        }
        else if (!strcmp(a, "--settings"))                      { settings_only = 1; }
        else if (!strcmp(a, "--lang")) {
            if (!strcmp(v, "en") || !strcmp(v, "ru"))
                snprintf(c.cfg.lang, sizeof c.cfg.lang, "%s", v);
            else { fprintf(stderr, "chat: --lang must be en or ru\n"); return 1; }
            i++;
        }
        else if (!strcmp(a, "--no-stats"))                      { c.stats_on = 0; }
        else if (!strcmp(a, "--place"))                         {
            if (!*v) { fprintf(stderr, "chat: --place needs a profile\n"); return 1; }
            place_arg = v; i++;
        }
        else if (!strcmp(a, "--config") && i + 1 < argc)        { i++; }
        else if (!strcmp(a, "-h") || !strcmp(a, "--help"))      { usage(argv[0]); return 0; }
        else { fprintf(stderr, "unknown argument: %s\n", a); usage(argv[0]); return 1; }
    }

    if (socket_arg && !daemon_mode) {
        fprintf(stderr, "chat: --socket requires --daemon\n");
        return 1;
    }
    if (daemon_mode) {
        if (prompt || mic_on || image_path || n_attach > 0 || c.session_worker[0] ||
            settings_only || asr_list || asr_pull || repl_forced ||
            want_json || want_quiet) {
            fprintf(stderr, "chat: --daemon cannot be combined with one-shot, "
                            "REPL, settings, mic, output-format or session-worker "
                            "flags\n");
            return 1;
        }
    }

    // First run (no chat.conf yet): turn on the voice assistant when the
    // recogniser and voice are installed, so `kepler chat` is usable with no
    // flags. If a package is missing, offer to fetch the default ASR/TTS
    // packages once; a saved config always wins, and non-interactive runs
    // stay quiet.
    if (!daemon_mode) {
        char cp[1024] = "";
        int have_cfg = 0;
        if (chatc_user_path(cp, sizeof cp) == 0 && access(cp, F_OK) == 0)
            have_cfg = 1;
        if (!have_cfg && chatc_sys_path(cp, sizeof cp) == 0 && access(cp, F_OK) == 0)
            have_cfg = 1;
        if (!have_cfg && !settings_only && !want_json && !want_quiet &&
            isatty(STDOUT_FILENO)) {
            int have_asr = asr_default_model() != NULL;
            int have_tts = tts_default_model() != NULL;
            int can_offer = isatty(STDIN_FILENO) && !prompt && !mic_on &&
                            !image_path && !n_attach && !asr_list && !asr_pull;
            if (can_offer && (!have_asr || !have_tts) && !voice_prompt_seen()) {
                int ru = !strcmp(c.cfg.lang, "ru");
                const char *missing = !have_asr && !have_tts
                    ? "gigaam-v4-ctc + silero-v5-6-ru"
                    : !have_asr ? "gigaam-v4-ctc" : "silero-v5-6-ru";
                fprintf(stdout, ru
                    ? "Голосовые пакеты не установлены (%s).\nСкачать сейчас? [y/N] "
                    : "Voice packages are not installed (%s).\nDownload now? [y/N] ",
                    missing);
                fflush(stdout);
                char ans[64] = "";
                int yes = fgets(ans, sizeof ans, stdin) && yes_answer(ans);
                if (yes) {
                    int rc = run_kepler_voice_pull(!have_asr, !have_tts);
                    if (rc == 0) {
                        have_asr = have_tts = 1;
                        voice_prompt_mark();
                    } else {
                        fprintf(stderr, ru
                            ? "Не удалось скачать голосовые пакеты; позже: kepler voice pull gigaam-v4-ctc silero-v5-6-ru\n"
                            : "Voice packages were not installed; later: kepler voice pull gigaam-v4-ctc silero-v5-6-ru\n");
                    }
                } else {
                    voice_prompt_mark();
                }
            }
            if (have_asr && !c.cfg.hands_free) {
                c.cfg.hands_free = 1;
                if (!c.cfg.wake_word[0])
                    snprintf(c.cfg.wake_word, sizeof c.cfg.wake_word, "кеплер");
            }
            if (have_tts && !c.cfg.speak) {
                c.cfg.speak = 1;
                c.cfg.speak_auto = 1;
            }
        }
    }

    // Background session worker: continue the journal's model/context from
    // its metadata when present, so a restored tab runs with the settings
    // the conversation was saved with.
    int session_worker = c.session_worker[0] != 0;
    char wmodel[PATH_MAX] = "";
    if (session_worker) {
        SlogMeta wm;
        if (slog_meta_read(c.session_worker, &wm) == 0) {
            if (wm.model[0] && strlen(wm.model) < sizeof wmodel) {
                snprintf(wmodel, sizeof wmodel, "%s", wm.model);
                model = wmodel;
            }
            if (wm.ctx > 1) ctx = wm.ctx;
        }
    }

    // Reflect command-line overrides in the settings struct, so the panel
    // shows what this session actually uses.
    g_lang_ru = !strcmp(c.cfg.lang, "ru");
    cfg_from_chat(&c);

    // Device layout: CLI > KEPLER_PLACE > chat.conf > kepler.conf. Apply before
    // the model or any voice engine opens, because the env knobs are read then.
    const char *want_place = place_arg;
    if (!want_place && !getenv("KEPLER_PLACE") && c.cfg.place[0])
        want_place = c.cfg.place;
    char resolved_place[16] = "", place_err[192] = "";
    if (kc_place_apply(&kc, want_place, resolved_place, sizeof resolved_place,
                       place_err, sizeof place_err)) {
        fprintf(stderr, "chat: %s\n", place_err);
        return 1;
    }

    if (asr_list || asr_pull)
        return asr_list ? chat_voice_asr_list(&c.cfg)
                        : chat_voice_asr_pull(&c.cfg, asr_pull);

    if (settings_only) {
        ChatConfig g;
        chatc_load_from(&g, &base);
        g_lang_ru = !strcmp(g.lang, "ru");
        char path[1024] = "";
        chatc_user_path(path, sizeof path);
        if (!term_raw()) {
            chatc_print(stdout, &g);
            chat_log("[config: %s]\n", path);
            return 0;
        }
        chat_log("%s\n", trc("kepler-llm settings", "настройки kepler-llm"));
        int saved = 0;
        int changed = settings_panel(&g, NULL, &saved);
        mouse_set(0);
        if (changed && !saved) saved = chatc_save(&g) == 0;
        term_restore();
        chat_log("[%s %s%s; %s]\n", trc("settings", "настройки"),
               changed ? trc("updated", "обновлены") : trc("unchanged", "без изменений"),
               saved ? trc(", saved", ", сохранены") : "", path);
        return 0;
    }

    // A saved hands_free setting must not break one-shot/piped/--mic runs:
    // only an interactive TTY enters the voice loop unless --hands-free was
    // given explicitly, in which case incompatible flags stay an error.
    if (!daemon_mode && !hands_free_cli && c.cfg.hands_free) {
        int can_hf = !prompt && !mic_on && !image_path && !n_attach &&
                     !want_json && !want_quiet &&
                     !settings_only && isatty(STDIN_FILENO) &&
                     isatty(STDOUT_FILENO);
        if (!can_hf) c.cfg.hands_free = 0;
    }
    if (c.cfg.hands_free && (mic_on || prompt || image_path || n_attach > 0)) {
        fprintf(stderr, "chat: --hands-free starts the interactive loop; "
                        "do not combine it with --mic, -p, --image or --file\n");
        return 1;
    }

    int interactive = daemon_mode ? 0
                    : (session_worker ? 0
                    : (c.cfg.hands_free ? 1
                    : (mic_on ? 0 : (repl_forced || (!prompt && isatty(fileno(stdin)))))));
    if (c.session_journal[0] && (interactive || session_worker)) {
        fprintf(stderr, "chat: --session-journal works only with a headless prompt\n");
        return 1;
    }
    // The full-screen interactive chat always opens first and lets a worker
    // thread open the model; non-TTY, one-shot and voice paths keep the
    // synchronous startup below. Hands-free uses the async TUI too, so the
    // keyboard and settings stay live while the microphone listens.
    int async_tui = interactive && !session_worker && !mic_on &&
                    !image_path && !want_json && !want_quiet &&
                    isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
    c.kc = kc;
    c.ctx = ctx;
    c.async_tui = async_tui;
    snprintf(c.active_place, sizeof c.active_place, "%s", c.cfg.place);
    c.auto_engine = 0;
    if (!mmproj_path && !c.raw && !image_path) {
        const char *ee = getenv("KLLM_CHAT_ENGINE");
        int off = ee && (*ee == '0' || *ee == 'n' || *ee == 'N' ||
                         !strcmp(ee, "off") || !strcmp(ee, "local"));
        if (!off) c.auto_engine = 1;
    }

    char picked[1024] = "";
    if (!model && daemon_mode) {
        fprintf(stderr, "chat: --daemon needs a model (-m, KLLM_MODEL or config)\n");
        return 1;
    }
    if (!model) {
        if (async_tui) {
            // The TUI opens without a model; its picker can be closed and
            // reopened with /model instead of exiting the process.
        } else if (session_worker) {
            fprintf(stderr, "chat: --session-worker: no model for this session\n");
            return 1;
        } else if (!model_picker_startup(kc.model_dir, NULL, picked, sizeof picked)) {
            fprintf(stderr, "chat: no model selected\n"
                            "      use -m PATH, set KLLM_MODEL, or run `kepler chat <model>`\n");
            return 1;
        } else {
            model = picked;
            snprintf(c.cfg.model, sizeof c.cfg.model, "%s", picked);
            chatc_save(&c.cfg);            // remember the choice for the next start
        }
    }
    // Only a model picker and the settings panel can run before this point;
    // from here on --format json must catch every error (model load, mmproj,
    // context, --mic) inside its document instead of only on stderr.
    oneshot_reset();
    oneshot_set_mode(want_json, want_quiet || want_json);
    if (want_json && mic_on) {
        const char *emsg = "--format json works only with a text prompt (no --mic)";
        fprintf(stderr, "chat: %s\n", emsg);
        oneshot_error_set(emsg);
        return oneshot_emit(1);
    }
    {
        char ferr[600];
        if (n_attach > 0 && oneshot_check_files(attach_files, n_attach, ferr, sizeof ferr)) {
            fprintf(stderr, "chat: %s\n", ferr);
            if (oneshot_json_on()) { oneshot_error_set(ferr); return oneshot_emit(1); }
            return 1;
        }
    }

    c.guard = tool_guard_new();
    install_sigint();          // after driver init, which may reset handlers
    agent_tools_set_interrupt(&g_intr);
    c.sys = sys ? strdup(sys) : NULL;

    int is_engine = 0;
    if (async_tui) {
        // `c.model` holds the requested model until the worker resolves it;
        // empty means no model selected yet (the TUI stays usable).
        c.model = strdup(model ? model : "");
    } else {
        char mtmp[PATH_MAX], lerr[600] = "";
        snprintf(mtmp, sizeof mtmp, "%s", model ? model : "");
        if (chat_open_model(&c, mtmp, ctx, lerr, sizeof lerr) != 0) {
            if (oneshot_json_on()) {
                oneshot_error_set(lerr[0] ? lerr : "failed to load model");
                return oneshot_emit(1);
            }
            fprintf(stderr, "chat: %s\n", lerr[0] ? lerr : "failed to load model");
            return 1;
        }
        ctx = c.ctx;
        is_engine = c.rem != NULL;
    }
    if (image_path) {
        if (is_engine) {
            fprintf(stderr, "chat: --image needs a local model, not a remote engine\n");
            return 1;
        }
        if (!c.mmproj[0]) {
            fprintf(stderr, "chat: --image: no compatible mmproj found\n");
            if (oneshot_json_on()) {
                oneshot_error_set("--image: no compatible mmproj found");
                return oneshot_emit(1);
            }
            return 1;
        }
    }

    int exit_code = 0;
    if (interactive && (want_json || want_quiet)) {
        fprintf(stderr, "chat: --format/--quiet work only with a one-shot prompt (-p or piped stdin)\n");
        return 1;
    }
    if (interactive && !mic_on) oneshot_reset();   // the REPL has its own UI and output

    if (mic_on && image_path) {
        fprintf(stderr, "chat: --mic and --image cannot be combined\n");
        return 1;
    }
    if (image_path) {
        if (interactive) {
            fprintf(stderr, "chat: --image works with one-shot prompts (-p or piped stdin)\n");
            return 1;
        }
        if (vision_init(&c)) {
            if (oneshot_json_on()) {
                oneshot_error_set(c.last_err[0] ? c.last_err : "vision: failed to initialize");
                return oneshot_emit(1);
            }
            return 1;
        }
        c.snap_off = 1;          // image positions are not part of a snapshot
    }

    // Headless agent/plan turns (-p or piped stdin) go through the same tool
    // loop, policy and step budget as the REPL. Without a TTY, ask-level
    // calls are denied unless --allow-tools/--auto or an allow rule approves
    // them; tools were bound by mcp_sync() above.
    mcp_sync(&c);
    if (daemon_mode) {
        exit_code = chat_daemon_run(&c, socket_arg, c.session_journal);
        goto done;
    }
    if (interactive) mcp_offer(&c);

    // One line up front says where each modality will go. A profile is a
    // preference: an explicit KEPLER_*_GPU still wins, and a model that does
    // not fit fails loudly instead of quietly moving to the CPU mid-answer.
    if (interactive) {
        char layout[128];
        kc_place_layout(resolved_place, layout, sizeof layout);
        chat_log("[place: %s (%s)]\n", resolved_place, layout);
    }

    if (session_worker) {
        // Continue the tab's journal: open it, rebuild the live history/KV,
        // then drain the per-session queue until empty, parked or stopped.
        c.repl = 1;
        c.park_on = 1;
        snprintf(c.initial_journal, sizeof c.initial_journal, "%s",
                 c.session_worker);
        history_open(&c);
        if (chat_model_ready(&c)) resume_initial_session(&c);
        session_worker_run(&c);
        history_close(&c);
        exit_code = 0;
        goto done;
    }

    if (!interactive) {
        char *text;
        if (mic_on) {
            text = mic_file ? chat_voice_transcribe(mic_file, &c.cfg)
                            : chat_voice_record(15000, &c.cfg);
            if (!text) return 1;
        } else {
            text = prompt ? strdup(prompt) : read_all_stdin();
            if (!text) return 1;
            // Anything piped on stdin while -p is given is extra context:
            // a file, a diff, a log. Keep the question last.
            if (prompt && !isatty(fileno(stdin))) {
                char *extra = read_all_stdin();
                char *merged = oneshot_prepend(extra, text);
                if (merged) { free(text); text = merged; }
                free(extra);
            }
        }
        if (n_attach > 0) {
            char ferr[600] = "";
            char *merged = oneshot_attach(text, attach_files, n_attach, ferr, sizeof ferr);
            if (!merged) {
                fprintf(stderr, "chat: %s\n", ferr);
                if (oneshot_json_on()) { oneshot_error_set(ferr); exit_code = oneshot_emit(1); }
                free(text);
                return oneshot_json_on() ? exit_code : 1;
            }
            free(text);
            text = merged;
        }
        if (image_path) {
            size_t cap = strlen(RT_IMG_OPEN) + strlen(image_path) +
                         strlen(RT_IMG_CLOSE) + strlen(text) + 2;
            char *marked = malloc(cap);
            if (!marked) { free(text); return 1; }
            snprintf(marked, cap, "%s%s%s\n%s", RT_IMG_OPEN, image_path, RT_IMG_CLOSE, text);
            free(text);
            text = marked;
        }
        if (c.session_journal[0])
            history_open_journal(&c, c.session_journal);
        if (c.mode != MODE_CHAT) {
            HeadlessTurn ht;
            int failed = run_turn_headless(&c, text, &ht);
            free(text);
            if (oneshot_json_on()) {
                oneshot_clear_actions();
                for (int i = 0; i < ht.nactions; i++)
                    oneshot_add_action(ht.actions[i].name, ht.actions[i].summary,
                                       ht.actions[i].ok, ht.actions[i].at);
                oneshot_set_spoken_answer(ht.spoken_answer);
            }
            if (failed) {
                const char *emsg = ht.error && *ht.error ? ht.error
                                                          : "agent turn failed";
                if (oneshot_json_on()) oneshot_error_set(emsg);
                else fprintf(stderr, "chat: %s\n", emsg);
                exit_code = 1;
            } else {
                const char *ans = ht.answer ? ht.answer : "";
                const char *spoken = ht.spoken_answer ? ht.spoken_answer : "";
                if (oneshot_json_on()) {
                    oneshot_answer_set(ans);
                } else {
                    // Tool trace/notes go to stderr during a headless turn;
                    // stdout carries only the final answer.
                    fputs(ans, stdout);
                    if (!*ans || ans[strlen(ans) - 1] != '\n') fputc('\n', stdout);
                    fflush(stdout);
                    if (!oneshot_quiet_on() && c.cfg.speak && c.cfg.speak_auto && *spoken) {
                        chat_speak_play(&c.cfg, spoken);
                        chat_speak_wait();
                    }
                }
            }
            headless_turn_free(&ht);
            if (oneshot_json_on()) exit_code = oneshot_emit(exit_code);
            goto done;
        }
        int journal_chat = c.log != NULL;
        if (journal_chat) hist_push(&c, "user", text);
        char *pre = make_turn_prompt(&c, text, 1);
        if (!pre) {
            if (oneshot_json_on()) { oneshot_error_set("prompt too long"); exit_code = oneshot_emit(1); free(text); goto done; }
            fprintf(stderr, "prompt too long\n"); free(text); return 1;
        }
        int pt = 0, gt = 0; double pms = 0, gms = 0, ttfb = -1;
        char *asst = NULL;
        size_t shown = 0;
        int want_media = oneshot_json_on() || oneshot_quiet_on();
        int grc = c.rem
            ? generate_remote(&c, pre, !want_media, 0, &asst, &shown,
                              &pt, &pms, &gt, &gms, &ttfb)
            : generate(&c, pre, !want_media, !want_media, 0, &asst, &shown,
                       &pt, &pms, &gt, &gms, &ttfb);
        char *spoken = !grc ? chat_spoken_summary(asst ? asst : "") : NULL;
        if (oneshot_json_on() && !grc) {
            oneshot_answer_set(asst ? asst : "");
            oneshot_set_spoken_answer(spoken ? spoken : "");
        }
        if (!grc && journal_chat) hist_push(&c, "assistant", asst ? asst : "");
        if (grc) {
            int used = chat_pos(&c), cap = chat_ctx(&c);
            char emsg[256];
            if (c.last_err[0])
                snprintf(emsg, sizeof emsg, "generation failed: %s", c.last_err);
            else if (cap > 0 && used >= cap * 9 / 10)
                snprintf(emsg, sizeof emsg,
                         "generation failed: context full (%d/%d)", used, cap);
            else
                snprintf(emsg, sizeof emsg, "generation failed");
            if (oneshot_json_on()) oneshot_error_set(emsg);
            else fprintf(stderr, "%s\n", emsg);
            exit_code = 1;
        } else {
            chat_log("\n");
            print_stats(&c, pt, pms, gt, gms, ttfb);
            if (c.cfg.speak && c.cfg.speak_auto &&
                ((spoken && *spoken) || (asst && *asst))) {
                chat_speak_play(&c.cfg, spoken && *spoken ? spoken : asst);
                chat_speak_wait();   // one shot: the audio must outlive main
            }
        }
        if (oneshot_json_on()) exit_code = oneshot_emit(exit_code);
        else if (oneshot_quiet_on()) {
            // --quiet: notes already went to stderr through chat_log(); the
            // streamed answer was captured above, and only the answer is stdout.
            if (!exit_code && asst && *asst) { fputs(asst, stdout); fputc('\n', stdout); }
            fflush(stdout);
        }
        free(spoken); free(asst); free(pre); free(text);
    } else {
        oneshot_reset();          // the REPL has its own UI and never JSON-captures
        repl(&c);
    }

done:
    chat_speak_shutdown();
    ngram_report(&c);
    chat_tabs_free(&c);
    history_close(&c);
    hist_clear(&c);
    free(c.h_role); free(c.h_text);
    free(c.summary);
    free(c.gen_flags);
    free(c.tools_owned);
    mcp_close(c.mcp);
    free(c.sys); free(c.model);
    vision_free(c.vis);
    tool_guard_free(c.guard);
    remote_close(c.rem);
    rt_free(c.rt);
    oneshot_reset();
    return exit_code;
}
