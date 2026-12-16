// chat.c — interactive chat (Ollama-style) over the runtime.
//
// No -p and a TTY on stdin => REPL with slash commands. With -p (or piped
// stdin, unless --repl) it runs a single turn and exits.
#include "clocksub.h"
#include "chat.h"
#include "chat_internal.h"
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

#ifndef KEPLER_VERSION
#define KEPLER_VERSION "0.2.0"
#endif

double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// Interface language. Commands and config keys stay in English; only the
// messages the user reads are switched. Kept as a small helper so every call
// site makes the two variants explicit and stays easy to review.
int g_lang_ru;
const char *trc(const char *en, const char *ru) {
    return g_lang_ru ? ru : en;
}

volatile sig_atomic_t g_intr;

static void on_sigint(int s) { (void)s; g_intr = 1; }

// ---- terminal UI -----------------------------------------------------------
// tools/chat keeps all screen state in src/chat_ui.c: the transcript is a list
// of blocks and every redraw paints a whole frame. Nothing prints directly to
// the terminal while the full-screen UI is on, so a finished answer cannot be
// re-printed over the lines that are already visible.
ChatUI *g_cui;
int g_ui_failed;
volatile sig_atomic_t g_winch;

static void on_winch(int s) { (void)s; g_winch = 1; }
void install_sigwinch(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_winch;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGWINCH, &sa, NULL);
}

int ui_on(void) { return !g_ui_failed && g_cui && cui_on(g_cui); }


// Format into the transcript. Without the UI this is plain stdout, so pipes,
// one-shot prompts and --settings keep their old behaviour. Named chat_log()
// instead of redefining standard printf: the macro was easy to miss when
// reading the file and would silently change any future call here.
int chat_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = (oneshot_quiet_on() || oneshot_json_on())
                ? oneshot_vnote(fmt, ap) : vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) return n;
    char stack[1024];
    char *buf = (size_t)n + 1 <= sizeof stack ? stack : malloc((size_t)n + 1);
    if (!buf) return n;
    va_start(ap, fmt);
    vsnprintf(buf, (size_t)n + 1, fmt, ap);
    va_end(ap);
    if (ui_on()) cui_note(g_cui, CUI_NOTE, "%s", buf);
    else if (oneshot_quiet_on() || oneshot_json_on()) oneshot_note(buf, (size_t)n);
    else fputs(buf, stdout);
    if (buf != stack) free(buf);
    return n;
}

// While the model is generating, the terminal stays in raw mode but the line
// editor is not reading. A lone Esc arms the stop, a second Esc within 1.5 s
// sets g_intr (the same path as Ctrl-C); other keys are left for the line
// editor and arrow/mouse sequences are dropped. Defined after read_key.
double g_esc_armed_ms;

int gen_esc_poll(Chat *c);

// Model identity and context size come from either the local runtime or the
// remote engine. Keeping the two behind helpers avoids a second code path for
// every status line and limit check.
int chat_ctx(const Chat *c) {
    return c->rem ? remote_ctx(c->rem) : (c->rt ? rt_n_ctx(c->rt) : 0);
}
int chat_pos(const Chat *c) {
    return c->rem ? remote_pos(c->rem) : (c->rt ? rt_pos(c->rt) : 0);
}
const char *chat_backend(const Chat *c) {
    return c->rem ? "remote" : (c->rt && rt_gpu_active(c->rt) ? "gpu" : "cpu");
}

const char *mode_name(int m) {
    return m == MODE_AGENT ? "agent" : m == MODE_PLAN ? "plan" : "chat";
}

const char *mode_prompt(int m) {
    return m == MODE_AGENT ? "agent> " : m == MODE_PLAN ? "plan> " : "> ";
}

// Bind the tool list to the mode. Call after loading the model and on /mode.
// Chat mode has no tools, so it must not pay for the schemas in every prompt
// (~500 tokens for the local set). Agent mode adds the configured MCP tools;
// plan mode stays on the local read-only subset.
int local_tool(const char *name) {
    AgentToolSet all = agent_tools(0);
    for (int i = 0; i < all.n; i++)
        if (!strcmp(all.v[i].name, name)) return 1;
    return 0;
}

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
        "      --mode M         chat | agent | plan (default chat)\n"
        "      --allow-tools    run tools without asking (agent mode; scripts)\n"
        "      --auto           approve policy 'ask' calls unless explicitly denied\n"
        "      --policy SPEC    add a rule for this run: \"tool pattern allow|ask|deny\"\n"
        "      --max-steps N    hard ceiling on tool rounds per turn (default 0 = no ceiling)\n"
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

void install_sigint(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint; sigemptyset(&sa.sa_mask); sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
}

const char *g_exe;

// Compare two model paths after resolving them, so /model ./x.gguf does not
// reload the same file under a different spelling.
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
                    !strncmp(model, "http://", 7) ||
                    !strncmp(model, "https://", 8);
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
        // subdirectories and the installed vision pipeline. Image pads use
        // per-patch mrope positions, which the GPU rope kernels do not
        // implement yet, so a vision-capable model keeps the session on the
        // CPU path. KLLM_VISION=0 opts out.
        const char *menv = getenv("KEPLER_VISION_MMPROJ");
        const char *menv2 = mmproj_path ? mmproj_path : (menv && *menv ? menv : NULL);
        int mdim = vision_peek_model_dim(model);
        if (vision_find_for_model(model, mdim, menv2,
                                  c.mmproj, sizeof c.mmproj,
                                  vision_why, sizeof vision_why) != 0)
            c.mmproj[0] = 0;
        const char *vo = getenv("KLLM_VISION");
        int vision_on = !(vo && (*vo == '0' || *vo == 'n' || *vo == 'N'));
        if (c.mmproj[0] && vision_on) setenv("KLLM_CPU", "1", 1);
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
    c.model = strdup(model);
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

    int interactive = mic_on ? 0 : (repl_forced || (!prompt && isatty(fileno(stdin))));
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

    if (!interactive && c.mode != MODE_CHAT) {
        fprintf(stderr, "chat: --mode %s needs the interactive REPL; this is one chat turn\n",
                mode_name(c.mode));
        c.mode = MODE_CHAT;
    }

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
