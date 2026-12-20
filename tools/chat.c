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
        "      --image FILE     attach an image to the prompt (needs --mmproj,\n"
        "                       KEPLER_VISION_MMPROJ, a mmproj*.gguf next to the\n"
        "                       model or an installed vision model)\n"
        "      --mmproj FILE    vision projector GGUF/directory for --image\n"
        "      --mic            record one voice turn and use it as the prompt\n"
        "                       (asr_cmd or kepler-asr transcribes)\n"
        "      --hands-free     continuous voice loop: listen, answer, speak,\n"
        "                       listen again (Ctrl+C returns to the prompt)\n"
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
        else if (!strcmp(a, "--image"))                         { image_path = v; i++; }
        else if (!strcmp(a, "--file") && n_attach < (int)(sizeof attach_files / sizeof attach_files[0]))
                                                                { attach_files[n_attach++] = v; i++; }
        else if (!strcmp(a, "--mmproj"))                        { mmproj_path = v; i++; }
        else if (!strcmp(a, "--mic"))                           { mic_on = 1; }
        else if (!strcmp(a, "--hands-free"))                    { c.cfg.hands_free = 1; }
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

    if (c.cfg.hands_free && (mic_on || prompt || image_path || n_attach > 0)) {
        fprintf(stderr, "chat: --hands-free starts the interactive loop; "
                        "do not combine it with --mic, -p, --image or --file\n");
        return 1;
    }

    char picked[1024] = "";
    if (!model) {
        if (!model_picker_startup(kc.model_dir, NULL, picked, sizeof picked)) {
            fprintf(stderr, "chat: no model selected\n"
                            "      use -m PATH, set KLLM_MODEL, or run `kepler chat <model>`\n");
            return 1;
        }
        model = picked;
        snprintf(c.cfg.model, sizeof c.cfg.model, "%s", picked);
        chatc_save(&c.cfg);            // remember the choice for the next start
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
    int is_engine = !strncmp(model, "llama://", 8) ||
                    !strncmp(model, "cloud://", 8) ||
                    !strncmp(model, "http://", 7) ||
                    !strncmp(model, "https://", 8);
    // A running `kepler serve` owns the model and VRAM. For a plain GGUF path
    // inside its model directory, ask it to load the model and talk to it over
    // the llama.cpp-compatible API; KLLM_CHAT_ENGINE=0 keeps the in-process
    // runtime (also used for image/raw runs that need the local model).
    char engine_url[64] = "", engine_model[PATH_MAX] = "";
    if (!is_engine && !image_path && !mmproj_path && !c.raw) {
        const char *ee = getenv("KLLM_CHAT_ENGINE");
        int off = ee && (*ee == '0' || *ee == 'n' || *ee == 'N' ||
                         !strcmp(ee, "off") || !strcmp(ee, "local"));
        if (!off) {
            char mdir[1024];
            int eport = chat_engine_running(mdir, sizeof mdir);
            if (eport > 0 && chat_engine_model_ok(model, mdir)) {
                char eerr[512] = "", eres[PATH_MAX] = "";
                if (chat_engine_load(eport, model, ctx, eres, sizeof eres,
                                     eerr, sizeof eerr) == 0) {
                    snprintf(engine_model, sizeof engine_model, "%s",
                             eres[0] ? eres : model);
                    snprintf(engine_url, sizeof engine_url, "llama://127.0.0.1:%d", eport);
                    c.engine_port = eport;
                    model = engine_url;
                    is_engine = 1;
                } else {
                    char emsg[600];
                    snprintf(emsg, sizeof emsg, "engine load failed: %s", eerr);
                    if (oneshot_json_on()) { oneshot_error_set(emsg); return oneshot_emit(1); }
                    fprintf(stderr, "chat: %s\n", emsg);
                    return 1;
                }
            }
        }
    }
    if (!is_engine && ctx <= 0) {
        const char *gl = getenv("KLLM_GPU_LAYERS");
        if (gl && *gl) kc.n_gpu_layers = atoi(gl);
        kc.ctx = 0;
        kc_ctx_auto(model, &kc);
        ctx = kc.ctx;
    }

    c.guard = tool_guard_new();
    char vision_why[512] = "";
    if (!is_engine) {
        // Resolve a compatible vision projector once: explicit --mmproj or
        // KEPLER_VISION_MMPROJ, else search the model directory, its
        // subdirectories and the installed vision pipeline. Image pads feed
        // per-patch mrope positions straight into the selected backend.
        // KLLM_VISION=0 opts out.
        const char *menv = getenv("KEPLER_VISION_MMPROJ");
        const char *menv2 = mmproj_path ? mmproj_path : (menv && *menv ? menv : NULL);
        int mdim = vision_peek_model_dim(model);
        if (vision_find_for_model(model, mdim, menv2,
                                  c.mmproj, sizeof c.mmproj,
                                  vision_why, sizeof vision_why) != 0)
            c.mmproj[0] = 0;
        const char *vo = getenv("KLLM_VISION");
        int vision_on = !(vo && (*vo == '0' || *vo == 'n' || *vo == 'N'));
        // Gemma 4 image embeddings are still fed by the CPU text path, so
        // only a Gemma 4 projector pins the session to the CPU backend.
        // Qwen3.5-VL runs its mrope image pads on the selected backend.
        if (c.mmproj[0] && vision_on) {
            int va = -1;
            if (vision_peek_arch(c.mmproj, &va, NULL, 0) == 0 &&
                va == VISION_ARCH_GEMMA4V) {
                if (!getenv("KLLM_CPU")) c.cpu_auto_vision = 1;
                setenv("KLLM_CPU", "1", 1);
            }
            // Qwen3.5-VL encodes on the card when VRAM allows; keep enough
            // for the ~40 MB tower buffers instead of filling every MB with
            // LLM layers.
            if (!getenv("KLLM_GPU_RESERVE_MB")) {
                setenv("KLLM_GPU_RESERVE_MB", "96", 1);
                c.gpu_reserve_auto = 1;
            }
        }
    }
    if (image_path) {
        if (is_engine) {
            fprintf(stderr, "chat: --image needs a local model, not a remote engine\n");
            return 1;
        }
        if (!c.mmproj[0]) {
            const char *why = vision_why[0] ? vision_why : "no compatible mmproj found";
            fprintf(stderr, "chat: --image: %s\n", why);
            if (oneshot_json_on()) {
                char buf[600];
                snprintf(buf, sizeof buf, "--image: %s", why);
                oneshot_error_set(buf);
                return oneshot_emit(1);
            }
            return 1;
        }
    }
    if (is_engine) {
        char rerr[256] = "";
        c.rem = remote_open(model, rerr, sizeof rerr);
        if (!c.rem) {
            fprintf(stderr, "chat: cannot use engine %s: %s\n", model,
                    rerr[0] ? rerr : "unreachable");
            return 1;
        }
        remote_set_interrupt(&g_intr);
        c.ctx = remote_ctx(c.rem);       // the server owns the real window
        c.cmode = CHAT_MODE_QWEN;        // remote prompts are ChatML
    } else {
        c.rt = rt_new(model, ctx);
        if (!c.rt) {
            if (oneshot_json_on()) {
                const char *le = rt_last_error();
                oneshot_error_set(le && *le ? le : "failed to load model");
                return oneshot_emit(1);
            }
            fprintf(stderr, "failed to load model\n");
            return 1;
        }
        c.ctx = ctx;
        // Detect the model's own dialect once, exactly like serve does.
        c.cmode = CHAT_MODE_GENERIC;
        ChatMsg probe[1] = { { "user", "hi" } };
        char pb[4096];
        if (rt_chat_prompt(c.rt, probe, 1, pb, sizeof pb, 0) > 0)
            c.cmode = chat_detect_mode(pb);
    }
    install_sigint();          // after driver init, which may reset handlers
    agent_tools_set_interrupt(&g_intr);
    // Keep the GGUF path as the session identity: journals, .meta and
    // model/ctx reloads work the same as with a local model, while requests
    // still go to the engine through c.rem.
    c.model = strdup(engine_model[0] ? engine_model : model);
    c.sys = sys ? strdup(sys) : NULL;
    if (c.rt) rt_seed(c.rt, c.sp.seed);

    if (is_engine && c.raw) {
        fprintf(stderr, "chat: --raw is not available with a remote engine; using ChatML\n");
        c.raw = 0;
    }

    if (c.raw && c.think) {
        fprintf(stderr, "chat: --think is ignored with --raw (no template to open it)\n");
        c.think = 0;
    }
    if (c.raw && c.mode != MODE_CHAT) {
        fprintf(stderr, "chat: --raw ignores the chat template; tools are unavailable in this turn\n");
        c.mode = MODE_CHAT;
    }

    int interactive = c.cfg.hands_free ? 1
                    : (mic_on ? 0 : (repl_forced || (!prompt && isatty(fileno(stdin)))));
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
    if (interactive) mcp_offer(&c);

    // One line up front says where each modality will go. A profile is a
    // preference: an explicit KEPLER_*_GPU still wins, and a model that does
    // not fit fails loudly instead of quietly moving to the CPU mid-answer.
    if (interactive) {
        char layout[128];
        kc_place_layout(resolved_place, layout, sizeof layout);
        chat_log("[place: %s (%s)]\n", resolved_place, layout);
    }
    if (interactive && (c.cfg.speak || c.cfg.speak_auto) && c.rt &&
        rt_gpu_active(c.rt)) {
        const char *tg = getenv("KEPLER_TTS_GPU");
        int tts_gpu = tg && *tg && *tg != '0';
        if (tts_gpu)
            chat_log("[speak: LLM and TTS share the card; if synthesis runs out "
                     "of VRAM, use --place voice_cpu or a remote/CPU model]\n");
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
        if (c.mode != MODE_CHAT) {
            HeadlessTurn ht;
            int failed = run_turn_headless(&c, text, &ht);
            free(text);
            if (failed) {
                const char *emsg = ht.error && *ht.error ? ht.error
                                                          : "agent turn failed";
                if (oneshot_json_on()) oneshot_error_set(emsg);
                else fprintf(stderr, "chat: %s\n", emsg);
                exit_code = 1;
            } else {
                const char *ans = ht.answer ? ht.answer : "";
                if (oneshot_json_on()) {
                    oneshot_answer_set(ans);
                } else {
                    // Tool trace/notes go to stderr during a headless turn;
                    // stdout carries only the final answer.
                    fputs(ans, stdout);
                    if (!*ans || ans[strlen(ans) - 1] != '\n') fputc('\n', stdout);
                    fflush(stdout);
                    if (!oneshot_quiet_on() && c.cfg.speak && c.cfg.speak_auto && *ans) {
                        chat_speak_play(&c.cfg, ans);
                        chat_speak_wait();
                    }
                }
            }
            free(ht.answer); free(ht.error);
            if (oneshot_json_on()) exit_code = oneshot_emit(exit_code);
            goto done;
        }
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
        if (oneshot_json_on() && !grc) oneshot_answer_set(asst ? asst : "");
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
            if (c.cfg.speak && c.cfg.speak_auto && asst && *asst) {
                chat_speak_play(&c.cfg, asst);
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
        free(asst); free(pre); free(text);
    } else {
        oneshot_reset();          // the REPL has its own UI and never JSON-captures
        repl(&c);
    }

done:
    chat_speak_shutdown();
    ngram_report(&c);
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
