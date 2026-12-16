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

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// Interface language. Commands and config keys stay in English; only the
// messages the user reads are switched. Kept as a small helper so every call
// site makes the two variants explicit and stays easy to review.
static int g_lang_ru;
static const char *trc(const char *en, const char *ru) {
    return g_lang_ru ? ru : en;
}

static volatile sig_atomic_t g_intr;
static int g_raw_on;   // raw terminal mode is on (defined with the editor)

static void on_sigint(int s) { (void)s; g_intr = 1; }

// ---- terminal UI -----------------------------------------------------------
// tools/chat keeps all screen state in src/chat_ui.c: the transcript is a list
// of blocks and every redraw paints a whole frame. Nothing prints directly to
// the terminal while the full-screen UI is on, so a finished answer cannot be
// re-printed over the lines that are already visible.
static ChatUI *g_cui;
static int g_ui_failed;
static volatile sig_atomic_t g_winch;

static void on_winch(int s) { (void)s; g_winch = 1; }
static void install_sigwinch(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_winch;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGWINCH, &sa, NULL);
}

static int ui_on(void) { return !g_ui_failed && g_cui && cui_on(g_cui); }

static void ui_thinking_start(void);
static void ui_thinking_stop(void);
static void ui_footer_update(long gen, double tps);
static void ui_write_out(const char *s, size_t n);
static void ui_stream(CuiStyle st, const char *s, size_t n);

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
static double g_esc_armed_ms;

typedef struct {
    Runtime *rt;
    Remote *rem;                 // non-NULL: tokens come from a llama.cpp server
    SampleParams sp;
    int greedy, raw_greedy, think, raw, stats_on, show_all, npred, ctx;
    char *sys, *model;
    int started;                 // KV already holds the base + at least one turn
    int mode_dirty;              // next turn must announce the new tool set
    int warned_budget;           // small n_predict warning already shown
    char model_dir[512];         // where the model picker looks for *.gguf

    // agent state
    int mode;                    // MODE_CHAT / MODE_AGENT / MODE_PLAN
    ChatMode cmode;              // dialect detected from the model template
    const ChatTool *tools;
    int ntools;
    McpSet *mcp;                 // configured MCP servers (stdio or HTTP)
    ChatTool *tools_owned;       // local + MCP declarations, rebuilt on /mode
    int allow_tools;             // --allow-tools: no approval prompt
    int auto_approve;            // --auto: approve ask-level calls unless denied
    int max_steps;               // hard ceiling on tool rounds; 0 = no ceiling
    ToolGuard *guard;            // repeated-call detector, reset per user turn
    unsigned approved;           // tools the user allowed for this session
    int policy_cli_from;         // first cfg.policy rule added by --policy
    ChatConfig cfg;              // settings file values (system + user)

    // conversation history (for /save)
    char **h_role, **h_text;
    int n_hist, cap_hist;

    // context compaction: summary covers h_*[0, summary_upto)
    char *summary;
    int summary_upto;
    int compactions;
    int force_compact;           // /compact asks for one on the next turn

    // session totals
    long tot_read, tot_gen;
    double tot_ms, tot_dec_ms;
    int turns;

    // full conversation journal and the page of it currently on screen
    SessionLog *log;             // NULL when persistence is off or failed
    int view_end;                // records [view_end - page, view_end) shown
    int page;                    // records per scrollback page
    int paged;                   // view is not the live tail
    int repl;                    // the interactive loop is running

    // snapshot of the KV/recurrent state next to the journal, so a later
    // /resume can skip most of the prefill
    int snap_off;                // disabled by env, reset/compaction or write errors
    int snap_fail;               // consecutive failed saves
    int turn_no, snap_turn;      // completed turns vs. the last saved snapshot
    unsigned char *gen_flags;    // per-position: 1 if the model generated it
    int gen_cap;

    // vision: the backend is chosen per image (CPU for small grids, the card
    // above the crossing; KEPLER_VISION_GPU forces one). `mmproj` is resolved
    // at startup (--mmproj or a mmproj*.gguf next to the model); the engine
    // loads on the first image.
    VisionEngine *vis;
    char mmproj[PATH_MAX];
    char last_err[512];      // actual reason when the last generate failed

    UpdateCheck upd;             // background GitHub release check
} Chat;

enum { MODE_CHAT = 0, MODE_AGENT, MODE_PLAN };

static int gen_esc_poll(Chat *c);

// Model identity and context size come from either the local runtime or the
// remote engine. Keeping the two behind helpers avoids a second code path for
// every status line and limit check.
static int chat_ctx(const Chat *c) {
    return c->rem ? remote_ctx(c->rem) : (c->rt ? rt_n_ctx(c->rt) : 0);
}
static int chat_pos(const Chat *c) {
    return c->rem ? remote_pos(c->rem) : (c->rt ? rt_pos(c->rt) : 0);
}
static const char *chat_backend(const Chat *c) {
    return c->rem ? "remote" : (c->rt && rt_gpu_active(c->rt) ? "gpu" : "cpu");
}

static const char *mode_name(int m) {
    return m == MODE_AGENT ? "agent" : m == MODE_PLAN ? "plan" : "chat";
}

static const char *mode_prompt(int m) {
    return m == MODE_AGENT ? "agent> " : m == MODE_PLAN ? "plan> " : "> ";
}

// Bind the tool list to the mode. Call after loading the model and on /mode.
// Chat mode has no tools, so it must not pay for the schemas in every prompt
// (~500 tokens for the local set). Agent mode adds the configured MCP tools;
// plan mode stays on the local read-only subset.
static int local_tool(const char *name) {
    AgentToolSet all = agent_tools(0);
    for (int i = 0; i < all.n; i++)
        if (!strcmp(all.v[i].name, name)) return 1;
    return 0;
}

static void mode_bind(Chat *c) {
    free(c->tools_owned);
    c->tools_owned = NULL;
    c->tools = NULL;
    c->ntools = 0;
    if (c->mode != MODE_CHAT && !c->raw) {
        AgentToolSet s = agent_tools(c->mode == MODE_PLAN);
        int nm = c->mode == MODE_AGENT && c->mcp && c->cfg.mcp
               ? mcp_tool_count(c->mcp) : 0;
        ChatTool *v = calloc((size_t)(s.n + nm), sizeof *v);
        if (v) {
            int k = 0;
            for (int i = 0; i < s.n; i++) v[k++] = s.v[i];
            for (int i = 0; i < nm; i++) {
                const McpTool *t = mcp_tool_at(c->mcp, i);
                if (!t) continue;
                v[k].name = t->name;
                v[k].description = t->description ? t->description : "";
                v[k].spec = t->schema ? t->schema : "{}";
                k++;
            }
            c->tools_owned = v;
            c->tools = v;
            c->ntools = k;
        }
    }
    if (ui_on()) cui_set_mode(g_cui, mode_name(c->mode));
}

static void hist_clear(Chat *c);
static void sessions_command(Chat *c, const char *arg);
static void sessions_auto_prune(Chat *c);
static int resume_session(Chat *c, char *arg);
static void snapshot_save(Chat *c);
static void snapshot_maybe_save(Chat *c);
static void snapshot_forget(Chat *c);
static void journal_meta_write(Chat *c);
static void model_short_name(const char *path, char *out, size_t cap);
static void mouse_set(int on);

// ---- MCP servers -----------------------------------------------------------

// Mirror the MCP server list into the sidebar. Called whenever the set is
// opened, reloaded or closed.
static void ui_sync_mcp(Chat *c) {
    if (!ui_on()) return;
    CuiMcp arr[CUI_MAX_MCP];
    int n = c->mcp ? mcp_server_count(c->mcp) : 0;
    if (n > CUI_MAX_MCP) n = CUI_MAX_MCP;
    for (int i = 0; i < n; i++) {
        arr[i].name = mcp_server_name(c->mcp, i);
        arr[i].ok = mcp_server_ok(c->mcp, i);
    }
    cui_set_mcp(g_cui, arr, n);
}

// Open the configured servers once, on demand. Nothing starts when the file
// is missing or the feature is off, so a default session pays nothing.
static void mcp_start(Chat *c) {
    if (c->mcp || !c->cfg.mcp) return;
    char path[1024];
    char *err = NULL;
    if (mcp_config_path(path, sizeof path) == 0 && access(path, F_OK) == 0)
        c->mcp = mcp_open(path, &err);
    if (err) { chat_log("[mcp: %s]\n", err); free(err); }
}

static void mcp_sync(Chat *c) {
    if (!c->cfg.mcp) {
        if (c->mcp) { mcp_close(c->mcp); c->mcp = NULL; }
    } else if (!c->mcp && c->mode == MODE_AGENT) {
        mcp_start(c);
    }
    mode_bind(c);
    ui_sync_mcp(c);
}

static void mcp_reload(Chat *c) {
    if (c->mcp) { mcp_close(c->mcp); c->mcp = NULL; }
    if (c->cfg.mcp) mcp_start(c);
    mode_bind(c);
    ui_sync_mcp(c);
}

static void mcp_status(Chat *c) {
    char path[1024];
    int have = mcp_config_path(path, sizeof path) == 0;
    if (have)
        chat_log("[mcp: %s%s]\n", path, access(path, F_OK) == 0 ? "" : " (missing)");
    if (!c->cfg.mcp)
        chat_log("[mcp: %s]\n", trc("disabled", "выключен"));
    if (!c->mcp) {
        if (c->cfg.mcp && have && access(path, F_OK) == 0) {
            /* the file exists but has no usable servers */
            chat_log("[mcp: %s]\n", trc("no servers started", "серверы не запущены"));
        } else if (c->cfg.mcp && mcp_have_program("engram")) {
            chat_log("[mcp: %s]\n",
                     trc("engram is installed but not configured — "
                         "`/mcp add engram` enables it",
                         "engram установлен, но не настроен — "
                         "`/mcp add engram` включит его"));
        } else if (c->cfg.mcp) {
            chat_log("[mcp: %s]\n",
                     trc("no servers configured; see `mcp.conf` next to chat.conf",
                         "серверы не настроены; см. `mcp.conf` рядом с chat.conf"));
        }
        return;
    }
    for (int i = 0; i < mcp_server_count(c->mcp); i++) {
        const char *name = mcp_server_name(c->mcp, i);
        if (mcp_server_ok(c->mcp, i))
            chat_log("[mcp] %s: %s, %d %s\n", name,
                     trc("ok", "ок"), mcp_server_ntools(c->mcp, i),
                     trc("tools", "инструментов"));
        else
            chat_log("[mcp] %s: %s %s\n", name,
                     trc("failed —", "ошибка —"), mcp_server_error(c->mcp, i));
    }
}

static void mcp_list_tools(Chat *c) {
    if (!c->mcp || mcp_tool_count(c->mcp) == 0) {
        chat_log("[mcp: %s]\n", trc("no tools", "инструментов нет"));
        return;
    }
    for (int i = 0; i < mcp_tool_count(c->mcp); i++) {
        const McpTool *t = mcp_tool_at(c->mcp, i);
        if (t) chat_log("  %s\n", t->name);
    }
}

// One short offer, only in the interactive REPL, and only when engram is on
// PATH and no server is configured. Never starts anything by itself.
static void mcp_offer(Chat *c) {
    if (!c->cfg.mcp || c->mcp || !mcp_have_program("engram")) return;
    char path[1024];
    if (mcp_config_path(path, sizeof path) || access(path, F_OK) == 0) return;
    chat_log("[mcp: %s]\n",
             trc("engram is installed; `/mcp add engram` enables its tools "
                 "(off by default)",
                 "engram установлен; `/mcp add engram` включит его инструменты "
                 "(по умолчанию выключено)"));
}

// Mode changes keep the running conversation: the KV cache and the history
// stay as they are, and the next prompt announces the new tool set. Resetting
// here used to make plan/build switching feel like starting over.
static void mode_switch(Chat *c, int m) {
    if (m == c->mode) return;
    c->mode = m;
    c->warned_budget = 0;
    snprintf(c->cfg.mode, sizeof c->cfg.mode, "%s", mode_name(m));
    mcp_sync(c);
    if (c->started && c->n_hist > 0) c->mode_dirty = 1;
    chat_log("[%s=%s; %s]\n",
           trc("mode", "режим"), mode_name(m),
           trc("conversation kept", "контекст сохранён"));
    if (c->raw)
        chat_log("[%s]\n", trc("note: /raw off is required for tool calls",
                             "примечание: для инструментов нужен /raw off"));
}

// A tiny generation budget cuts the JSON/XML tool call in half; the model then
// returns markup that cannot be parsed and looks like an empty answer.
static void warn_budget(Chat *c) {
    if (c->warned_budget || c->mode == MODE_CHAT || c->raw) return;
    if (c->npred > 0 && c->npred < 128) {
        c->warned_budget = 1;
        chat_log("[n_predict=%d %s]\n", c->npred,
               trc("is too small for tool calls; /n 512 recommended",
                   "мало для вызова инструментов; рекомендуем /n 512"));
    }
}

// Mirror the live session into the settings struct, so the panel shows what
// the session actually uses (including command-line overrides).
static void cfg_from_chat(Chat *c) {
    ChatConfig *g = &c->cfg;
    snprintf(g->mode, sizeof g->mode, "%s", mode_name(c->mode));
    if (c->model && *c->model) snprintf(g->model, sizeof g->model, "%s", c->model);
    if (c->ctx > 0) g->ctx = c->ctx;
    if (!c->greedy) g->temp = c->sp.temp;
    g->top_k = c->sp.top_k;
    g->top_p = c->sp.top_p;
    g->min_p = c->sp.min_p;
    g->repeat_penalty = c->sp.repeat_penalty;
    g->repeat_last = c->sp.repeat_last;
    g->n_predict = c->npred;
    g->think = c->think;
    g->stats = c->stats_on;
    g->greedy = c->greedy;
    g->allow_tools = c->allow_tools;
    g->max_steps = c->max_steps;
}

static void history_open(Chat *c);
static void history_close(Chat *c);

// Apply the settings struct to the live session. A mode change resets the
// context, exactly like /mode.
static void chat_apply_cfg(Chat *c) {
    ChatConfig *g = &c->cfg;
    g_lang_ru = !strcmp(g->lang, "ru");
    c->sp.temp = g->greedy ? 0.0f : g->temp;
    c->sp.top_k = g->top_k;
    c->sp.top_p = g->top_p;
    c->sp.min_p = g->min_p;
    c->sp.repeat_penalty = g->repeat_penalty;
    c->sp.repeat_last = g->repeat_last;
    if (g->seed_set) { c->sp.seed = g->seed; if (c->rt) rt_seed(c->rt, g->seed); }
    c->npred = g->n_predict;
    c->think = g->think;
    c->stats_on = g->stats;
    c->greedy = g->greedy;
    c->allow_tools = g->allow_tools;
    c->max_steps = g->max_steps;
    int m = !strcmp(g->mode, "agent") ? MODE_AGENT
          : !strcmp(g->mode, "plan") ? MODE_PLAN : MODE_CHAT;
    mode_switch(c, m);
    mcp_sync(c);                 // /set mcp on|off takes effect at once
    if (g->log) history_open(c); // /set log on|off takes effect at once
    else history_close(c);
    mouse_set(g->mouse);
    if (ui_on()) cui_set_lang(g_cui, g->lang);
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

static char *read_message(Chat *c, const char *prompt, int tty);
static void cfg_from_chat(Chat *c);
static void chat_apply_cfg(Chat *c);
static void mcp_sync(Chat *c);
static int settings_panel(ChatConfig *c, Chat *chat, int *saved);
static int model_picker(Chat *c, char *out, size_t cap);
static int model_picker_startup(const char *dir, const char *current,
                                char *out, size_t cap);

static void help(void) {
    if (g_lang_ru) {
        chat_log(
          "команды (с префиксом /):\n"
          "  /help            эта справка\n"
          "  /exit /quit      выйти\n"
          "  /n <int>         макс. новых токенов (по умолчанию 1024; 0 = до eos/ctx)\n"
          "  /temp <f>        температура (0 = жадная выборка)\n"
          "  /topk <int>      top-k\n"
          "  /topp <f>        top-p\n"
          "  /minp <f>        min-p\n"
          "  /repeat <f>      штраф повторов\n"
          "  /repeat-n <int>  окно штрафа\n"
          "  /seed <int>      зерно генерации\n"
          "  /think on|off    размышления для следующего хода\n"
          "  /greedy on|off   жадная выборка со штрафами\n"
          "  /raw on|off      строка без chat-шаблона\n"
          "  /sys <text>      системный промпт (сбрасывает контекст)\n"
          "  /model [path]    выбрать модель или перезагрузить путь\n"
          "  /ctx <int>       перезапуск с другим размером контекста\n"
          "  /lang en|ru      язык интерфейса\n"
          "  /save [path]     сохранить диалог в JSON\n"
          "  /sessions        список сохранённых сессий\n"
          "  /sessions clean [days]  старые сессии; с yes — удалить\n"
          "  /resume N|PATH   продолжить сессию из журнала\n"
          "  /compact         сжать контекст перед следующим сообщением\n"
          "  /mcp [status|tools|reload|on|off|add engram]  MCP-серверы\n"
          "  /session         суммарная статистика сессии\n"
          "  /settings        панель настроек (s — сохранить)\n"
          "  /set key value   изменить и сохранить настройку\n"
          "  /policy [tool pattern allow|ask|deny | clear]  правила доступа\n"
          "  /update [check]  обновить программу (check — только проверить)\n"
          "  /mode chat|agent|plan  сменить режим (контекст сохраняется)\n"
          "  /reset /clear    очистить диалог (настройки остаются)\n"
          "  /stats on|off    строка статистики\n"
          "  Shift+Tab — режимы; Ctrl+P — палитра команд; Ctrl+B — панель shell.\n"
          "  Мышь: колесо и PgUp/PgDn листают историю; перетаскивание — выделить\n"
          "  и скопировать текст.\n"
          "  Ctrl+G — голосовой ввод: удерживайте и говорите, отпустите — стоп;\n"
          "  текст появляется в строке по ходу речи и уточняется после стопа.\n"
          "  Enter — отправить; Ctrl+J, Shift+Enter или Alt+Enter — перенос строки;\n"
          "  многострочная вставка остаётся одним сообщением. Стрелки — история.\n");
        return;
    }
    chat_log(
      "commands (prefix with /):\n"
      "  /help            this help\n"
      "  /exit /quit      leave\n"
      "  /n <int>         max new tokens (default 1024; 0 = until eos/ctx)\n"
      "  /temp <f>        temperature (0 = greedy)\n"
      "  /topk <int>      top-k\n"
      "  /topp <f>        top-p\n"
      "  /minp <f>        min-p\n"
      "  /repeat <f>      repetition penalty\n"
      "  /repeat-n <int>  penalty window\n"
      "  /seed <int>      RNG seed\n"
      "  /think on|off    thinking prefix for the next turn\n"
      "  /greedy on|off   greedy decoding with sampling penalties\n"
      "  /raw on|off      send the line without the chat template\n"
      "  /sys <text>      set system prompt (resets context)\n"
      "  /model [path]    pick a model, or reload this path\n"
      "  /ctx <int>       reload with a different context size\n"
      "  /lang en|ru      interface language\n"
      "  /save [path]     write the conversation as JSON\n"
      "  /sessions        list saved sessions\n"
      "  /sessions clean [days]  list old sessions; add yes to delete\n"
      "  /resume N|PATH   continue a session from its journal\n"
      "  /compact         compress the context on the next message\n"
      "  /mcp [status|tools|reload|on|off|add engram]  MCP servers\n"
      "  /session         show cumulative session stats\n"
      "  /settings        open the settings panel (s saves)\n"
      "  /set key value   change one setting and save it\n"
      "  /policy [tool pattern allow|ask|deny | clear]  tool permission rules\n"
      "  /update [check]  update to the latest release (check only reports)\n"
      "  /mode chat|agent|plan  switch mode (keeps the conversation)\n"
      "  /reset /clear    drop the conversation (keeps settings)\n"
      "  /stats on|off    toggle the per-turn stats line\n"
      "  Shift+Tab cycles chat/agent/plan; Ctrl+P opens the command palette.\n"
      "  Mouse wheel and PgUp/PgDn scroll the transcript; drag selects and copies text.\n"
      "  Ctrl+G is push-to-talk: hold it while speaking, release to stop; the\n"
      "  transcript appears live in the input line and is refined on release.\n"
      "  Ctrl+T speaks the last answer; /speak [on|off|auto|stop] controls it.\n"
      "  Enter sends; Ctrl+J, Shift+Enter or Alt+Enter add a line break;\n"
      "  a multi-line paste stays one message. Up/Down recall history.\n");
}

static void hist_clear(Chat *c) {
    for (int i = 0; i < c->n_hist; i++) { free(c->h_role[i]); free(c->h_text[i]); }
    c->n_hist = 0;
}

// Add one message to the in-RAM window without touching the journal. /resume
// uses this to rebuild the live history from a file it is already reading.
static void hist_add(Chat *c, const char *role, const char *text) {
    if (c->n_hist == c->cap_hist) {
        int cap = c->cap_hist ? c->cap_hist * 2 : 16;
        char **r = realloc(c->h_role, sizeof(char *) * (size_t)cap);
        char **t = realloc(c->h_text, sizeof(char *) * (size_t)cap);
        if (!r || !t) return;
        c->h_role = r;
        c->h_text = t;
        c->cap_hist = cap;
    }
    c->h_role[c->n_hist] = strdup(role ? role : "");
    c->h_text[c->n_hist] = strdup(text ? text : "");
    if (c->h_role[c->n_hist] && c->h_text[c->n_hist]) c->n_hist++;
}

static void hist_push(Chat *c, const char *role, const char *text) {
    hist_add(c, role, text);
    // The live window follows new messages; a page somebody scrolled back to
    // stays where it is until the next turn calls history_live().
    if (c->log) {
        if (slog_append(c->log, role, text) == 0) {
            if (!c->paged) c->view_end = slog_count(c->log);
        } else {
            slog_close(c->log);
            c->log = NULL;
            c->paged = 0;
        }
    }
}

// Newest real answer: the last assistant turn that is not a tool call. Tool
// markup is invisible on screen, so speaking it would say "<function=...>".
static const char *last_answer(const Chat *c) {
    for (int i = c->n_hist - 1; i >= 0; i--) {
        const char *role = c->h_role[i], *text = c->h_text[i];
        if (!role || !text || strcmp(role, "assistant") || !*text) continue;
        if (strstr(text, "<tool_call>") || strstr(text, "<function=")) continue;
        return text;
    }
    return NULL;
}

// Ctrl+T and /speak: an explicit ask works even when speaking is off, which
// is what a button on a silent setup has to do.
static void speak_last(Chat *c) {
    const char *text = last_answer(c);
    if (!text) { chat_log("[nothing to speak yet]\n"); return; }
    int rc = chat_speak_play(&c->cfg, text);
    if (rc == 1) chat_log("[voice is busy]\n");
    else if (rc) chat_log("[speech is unavailable]\n");
}

// Forget the first `n` turns. Compaction folds them into the digest; keeping
// the strings would make a chat left open for days grow without bound.
static void hist_drop_prefix(Chat *c, int n) {
    if (n <= 0 || n > c->n_hist) return;
    for (int i = 0; i < n; i++) { free(c->h_role[i]); free(c->h_text[i]); }
    int left = c->n_hist - n;
    if (left > 0) {
        memmove(c->h_role, c->h_role + n, sizeof(char *) * (size_t)left);
        memmove(c->h_text, c->h_text + n, sizeof(char *) * (size_t)left);
    }
    c->n_hist = left;
}

// Drop the live context and everything derived from it. Settings and the
// loaded model stay. Used by /reset, /sys and the end of the session.
static void ctx_clear(Chat *c) {
    if (c->rem) remote_reset(c->rem);
    else rt_reset(c->rt);
    c->started = 0;
    c->mode_dirty = 0;
    hist_clear(c);
    free(c->summary);
    c->summary = NULL;
    c->summary_upto = 0;
    c->compactions = 0;
    c->force_compact = 0;
    if (c->gen_flags && c->gen_cap > 0) memset(c->gen_flags, 0, (size_t)c->gen_cap);
    if (ui_on()) cui_set_context_used(g_cui, chat_pos(c));
}

static void print_stats(Chat *c, int ptok, double pms, int gtok, double gms, double ttfb) {
    c->tot_read += ptok;
    c->tot_gen += gtok;
    c->tot_ms += pms + gms;
    c->tot_dec_ms += gms;
    c->turns++;
    if (ui_on()) cui_set_context_used(g_cui, chat_pos(c));
    if (oneshot_json_on()) {
        oneshot_stats(ptok, gtok, pms, gms, ttfb);
        return;                  // the JSON document carries the counters
    }
    if (!c->stats_on) return;

    size_t per = c->rem ? 0 : rt_kv_bytes_per_token(c->rt);
    int pos = chat_pos(c), ctx = chat_ctx(c);
    char msg[1024];
    int n = snprintf(msg, sizeof msg,
        "[stats] \xe2\x86\x91%d tok \xc2\xb7 %.1f t/s \xc2\xb7 "
        "\xe2\x86\x93%d tok \xc2\xb7 %.1f t/s \xc2\xb7 "
        "ctx %d/%d \xc2\xb7 %.1f MB \xc2\xb7 %.2f s",
        ptok, pms > 0 ? 1000.0 * ptok / pms : 0.0,
        gtok, gms > 0 ? 1000.0 * gtok / gms : 0.0,
        pos, ctx, per * (size_t)pos / 1048576.0,
        (pms + gms) / 1000.0);
    if (ttfb >= 0 && n > 0 && (size_t)n < sizeof msg)
        snprintf(msg + n, sizeof msg - (size_t)n,
                 "\nfirst token %.0f ms \xc2\xb7 %s",
                 ttfb, chat_backend(c));
    if (ui_on()) cui_note(g_cui, CUI_STATS, "%s", msg);
    else fprintf(stderr, "%s\n", msg);
}

// ---- cross-session prefix cache -------------------------------------------
//
// The system block (system prompt + tool schemas) is identical for every new
// conversation in the same mode. Its KV state is saved once, content-addressed
// by model, ctx and the exact prefix bytes, so the next process restores it
// instead of re-encoding several hundred tokens. This is the chat counterpart
// of serve's --prefix-cache; unlike the journal snapshot it is shared between
// sessions and is safe to delete at any time.

static char g_pfx_dir[PATH_MAX];
static int g_pfx_ready;

static int pfx_mkdirs(const char *dir) {
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
        *p = '/';
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) return -1;
    return 0;
}

static const char *pfx_dir(void) {
    if (g_pfx_ready) return g_pfx_dir[0] ? g_pfx_dir : NULL;
    g_pfx_ready = 1;
    const char *on = getenv("KLLM_CHAT_PREFIX");
    if (on && (*on == '0' || *on == 'n' || *on == 'N')) return NULL;
    const char *d = getenv("KLLM_CHAT_PREFIX_DIR");
    if (d && *d) {
        snprintf(g_pfx_dir, sizeof g_pfx_dir, "%s", d);
    } else {
        const char *xdg = getenv("XDG_CACHE_HOME");
        const char *home = getenv("HOME");
        if (xdg && *xdg) {
            if (snprintf(g_pfx_dir, sizeof g_pfx_dir, "%s/kepler/prefix", xdg)
                >= (int)sizeof g_pfx_dir) g_pfx_dir[0] = 0;
        } else if (home && *home) {
            if (snprintf(g_pfx_dir, sizeof g_pfx_dir,
                         "%s/.cache/kepler/prefix", home)
                >= (int)sizeof g_pfx_dir) g_pfx_dir[0] = 0;
        }
    }
    if (!g_pfx_dir[0] || pfx_mkdirs(g_pfx_dir) != 0) { g_pfx_dir[0] = 0; return NULL; }
    return g_pfx_dir;
}

// Byte offset where the first user turn starts: everything before it is the
// system block shared by every conversation with these tools.
static int pfx_cut(const char *text) {
    if (!text || !*text) return 0;
    const char *hit = !strncmp(text, "<|im_start|>", 12)
                          ? strstr(text, "<|im_start|>user\n")
                          : strstr(text, "user: ");
    return hit && hit > text ? (int)(hit - text) : 0;
}

// Leading tokens of `ids` that belong to the prefix. Encoding the bytes alone
// can differ from the full render at the seam; the common part is what is
// guaranteed to be identical for the next conversation too.
static int pfx_tokens(Runtime *rt, const char *text, int cut,
                      const int *ids, int n) {
    char *pre = malloc((size_t)cut + 1);
    int *pi = malloc(sizeof(int) * (size_t)n);
    if (!pre || !pi) { free(pre); free(pi); return 0; }
    memcpy(pre, text, (size_t)cut);
    pre[cut] = 0;
    int sn = rt_encode(rt, pre, pi, n);
    free(pre);
    if (sn <= 0) { free(pi); return 0; }
    int l = 0;
    while (l < sn && l < n && pi[l] == ids[l]) l++;
    free(pi);
    return l;
}

static uint64_t pfx_fnv(uint64_t h, const void *p, size_t n) {
    const unsigned char *s = p;
    for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 0x100000001b3ull; }
    return h;
}

static void pfx_path(const Chat *c, const char *text, int cut, char *out, size_t cap) {
    uint64_t h = 0xcbf29ce484222325ull;
    const char *mf = c->model ? c->model : "";
    h = pfx_fnv(h, mf, strlen(mf));
    int ctx = rt_n_ctx(c->rt);
    h = pfx_fnv(h, &ctx, sizeof ctx);
    h = pfx_fnv(h, text, (size_t)cut);
    snprintf(out, cap, "%s/pfx-%016llx.kv", pfx_dir(),
             (unsigned long long)h);
}

// Keep the cache directory bounded: snapshots are tens of megabytes each.
static void pfx_prune(int keep) {
    const char *dir = pfx_dir();
    if (!dir) return;
    DIR *d = opendir(dir);
    if (!d) return;
    struct { char name[NAME_MAX + 1]; time_t mt; } *v = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (strncmp(e->d_name, "pfx-", 4) != 0) continue;
        char p[PATH_MAX];
        snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        struct stat st;
        if (stat(p, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            void *nv = realloc(v, (size_t)nc * sizeof *v);
            if (!nv) break;
            v = nv; cap = nc;
        }
        snprintf(v[n].name, sizeof v[n].name, "%s", e->d_name);
        v[n].mt = st.st_mtime;
        n++;
    }
    closedir(d);
    while (n > keep) {
        int oldest = 0;
        for (int i = 1; i < n; i++) if (v[i].mt < v[oldest].mt) oldest = i;
        char p[PATH_MAX];
        snprintf(p, sizeof p, "%s/%s", dir, v[oldest].name);
        unlink(p);
        v[oldest] = v[--n];
    }
    free(v);
}

// Restore the shared system block, or prefill it once and save it. Returns the
// number of prompt tokens saved by a restore, 0 when the caller must prefill
// normally, or -1 on a hard prefill error.
static int pfx_feed(Chat *c, const char *text, int *ids, int n, int *ptok) {
    Runtime *rt = c->rt;
    const char *dir = pfx_dir();
    if (!dir || c->rem || c->started || rt_pos(rt) != 0) return 0;
    int cut = pfx_cut(text);
    if (cut <= 0) return 0;
    int plen = pfx_tokens(rt, text, cut, ids, n);
    if (plen <= 0) return 0;
    char path[PATH_MAX];
    pfx_path(c, text, cut, path, sizeof path);
    const int dbg = getenv("KLLM_DBG_PREFIX") != NULL;

    int cached = 0;
    struct stat st;
    if (stat(path, &st) == 0 && S_ISREG(st.st_mode)) {
        RtSnap *s = rt_snapshot_load(rt, path);
        if (s) {
            int ml = rt_snapshot_match(s, ids, n);
            if (ml >= plen && rt_restore(rt, s) == 0) cached = ml;
            rt_snapshot_free(s);
        }
        if (!cached) remove(path);   // stale or from another build
    }
    if (cached > 0) {
        if (rt_prefill(rt, ids + cached, n - cached)) return -1;
        if (dbg) chat_log("[prefix: restored %d/%d tokens]\n", cached, n);
        *ptok = n - cached;
        return 1;
    }
    if (plen >= n) {
        if (rt_prefill(rt, ids, n)) return -1;
        *ptok = n;
        return 1;
    }
    if (rt_prefill(rt, ids, plen)) return -1;
    RtSnap *s = rt_snapshot(rt);
    if (s) {
        if (rt_snapshot_save(s, path) == 0) {
            const char *k = getenv("KLLM_CHAT_PREFIX_KEEP");
            pfx_prune(k && *k ? atoi(k) : 16);
            if (dbg) chat_log("[prefix: saved %d tokens]\n", plen);
        }
        rt_snapshot_free(s);
    }
    if (rt_prefill(rt, ids + plen, n - plen)) return -1;
    *ptok = n;
    return 1;
}

static int vision_init(Chat *c);

// A prompt may carry inline image markers (RT_IMG_OPEN path RT_IMG_CLOSE).
// rt_feed_vision replaces each with <|vision_start|> + CLIP embeddings with
// per-patch mrope positions + <|vision_end|>.
static int feed_text_image(Chat *c, const char *text, int *ntok, double *ms) {
    double t0 = now_ms();
    int p0 = rt_pos(c->rt);
    if (rt_feed_vision(c->rt, c->vis, text)) {
        const char *e = rt_last_error();
        snprintf(c->last_err, sizeof c->last_err, "vision: %s",
                 e && *e ? e : "could not process image");
        chat_log("[vision: %s]\n", e && *e ? e : "could not process image");
        return -1;
    }
    *ntok = rt_pos(c->rt) - p0;
    *ms = kllm_dt_ms(t0);
    return 0;
}

static int has_image_marker(const char *t) { return t && strstr(t, RT_IMG_OPEN); }

static int feed_text(Chat *c, const char *text, int *ntok, double *ms) {
    if (has_image_marker(text)) {
        if (!c->vis && vision_init(c)) return -1;
        return feed_text_image(c, text, ntok, ms);
    }
    Runtime *rt = c->rt;
    int nctx = rt_n_ctx(rt);
    int *ids = malloc(sizeof(int) * (size_t)nctx);
    if (!ids) {
        snprintf(c->last_err, sizeof c->last_err, "out of memory");
        return -1;
    }
    int n = rt_encode(rt, text, ids, nctx);
    if (n < 0) {
        free(ids);
        snprintf(c->last_err, sizeof c->last_err, "prompt does not fit in context");
        return -1;
    }
    double t0 = now_ms();
    int used = pfx_feed(c, text, ids, n, ntok);
    if (used < 0) {
        free(ids);
        if (!c->last_err[0])
            snprintf(c->last_err, sizeof c->last_err, "prompt prefill failed");
        return -1;
    }
    if (used == 0) {
        if (rt_prefill(rt, ids, n)) {
            free(ids);
            if (!c->last_err[0])
                snprintf(c->last_err, sizeof c->last_err, "prompt prefill failed");
            return -1;
        }
        *ntok = n;
    }
    *ms = kllm_dt_ms(t0);
    free(ids);
    return 0;
}

// Feed `pre` then decode. close_msg=1 feeds the EOS token afterwards so the
// next turn can continue the same sequence with a fresh user message.
// `asst` returns the generated text (caller frees).
// Tool-call markup must not reach the terminal: hold back a suffix that could
// be the start of a marker until it either completes or turns out to be text.
static const char *const g_markers[] = { "<tool_call>", "<function=" };

static size_t marker_suffix_len(const char *s, size_t n) {
    size_t best = 0;
    for (size_t i = 0; i < sizeof g_markers / sizeof g_markers[0]; i++) {
        const char *m = g_markers[i];
        size_t ml = strlen(m);
        for (size_t k = n < ml - 1 ? n : ml - 1; k > best; k--)
            if (!memcmp(s + n - k, m, k)) { best = k; break; }
    }
    return best;
}

// Earliest complete marker at or after s, or NULL.
static const char *marker_find(const char *s) {
    const char *best = NULL;
    for (size_t i = 0; i < sizeof g_markers / sizeof g_markers[0]; i++) {
        const char *p = strstr(s, g_markers[i]);
        if (p && (!best || p < best)) best = p;
    }
    return best;
}

// Shared token-to-screen state. The local decoder hands over one token at a
// time; the remote engine hands over arbitrary pieces, but the filtering
// (think blocks, held-back tool markup) must be identical so the agent loop
// and transcript behave the same on both engines.
typedef struct {
    Chat *c;
    int stream, hold_markup, stream_done, in_think;
    int first_piece;
    char *as; size_t an, ac;
    size_t out_n;
} Out;

static void out_piece(Out *o, const char *piece, int pn) {
    if (pn <= 0) return;
    Chat *c = o->c;
    if (o->stream && !o->first_piece) {
        o->first_piece = 1;
        ui_thinking_stop();              // prefill is over, tokens start now
    }
    if (think_is_open(piece, pn)) {
        o->in_think = 1;
        return;
    }
    if (think_is_close(piece, pn)) {
        o->in_think = 0;
        return;
    }
    if (o->in_think && !c->show_all) {
        if (c->think) ui_stream(CUI_THINK, piece, (size_t)pn);
        return;
    }
    if (o->an + (size_t)pn + 1 > o->ac) {
        size_t nc = (o->an + (size_t)pn + 1) * 2;
        char *p = realloc(o->as, nc);
        if (!p) return;
        o->as = p;
        o->ac = nc;
    }
    memcpy(o->as + o->an, piece, (size_t)pn);
    o->an += (size_t)pn;
    o->as[o->an] = 0;

    if (o->stream && o->hold_markup) {
        // Stream the text up to a marker; once one appears, keep the rest
        // for the parser so the call renders as a card.
        const char *mk = marker_find(o->as + o->out_n);
        if (mk) {
            if ((size_t)(mk - o->as) > o->out_n) {
                ui_write_out(o->as + o->out_n, (size_t)(mk - o->as) - o->out_n);
                o->out_n = (size_t)(mk - o->as);
            }
            o->hold_markup = 0;
            o->stream_done = 1;
        } else {
            size_t safe = o->an - marker_suffix_len(o->as, o->an);
            if (safe > o->out_n) {
                ui_write_out(o->as + o->out_n, safe - o->out_n);
                o->out_n = safe;
            }
        }
    } else if (o->stream && !o->stream_done) {
        ui_write_out(piece, (size_t)pn);
        o->out_n = o->an;
    }
}

// Finish streaming: release a held-back tail that turned out to be plain text.
static char *out_finish(Out *o, size_t *shown) {
    if (o->stream && o->hold_markup && !o->stream_done &&
        o->as && o->an > o->out_n) {
        ui_write_out(o->as + o->out_n, o->an - o->out_n);
        o->out_n = o->an;
    }
    *shown = o->out_n;
    ui_thinking_stop();
    if (!o->as) {
        o->as = malloc(1);
        if (o->as) o->as[0] = 0;
    }
    return o->as;
}

static int generate(Chat *c, const char *pre, int close_msg, int stream,
                    int hold_markup, char **asst, size_t *shown,
                    int *ptok, double *pms, int *gtok, double *gms, double *ttfb) {
    double t_all = now_ms();             // Enter -> first token, includes prefill
    *shown = 0;
    c->last_err[0] = 0;
    if (feed_text(c, pre, ptok, pms)) { ui_thinking_stop(); return -1; }

    Out o = { c, stream, hold_markup, 0, c->think, 0, NULL, 0, 0, 0 };
    if (!c->gen_flags) {
        c->gen_cap = rt_n_ctx(c->rt);
        if (c->gen_cap > 0) c->gen_flags = calloc((size_t)c->gen_cap, 1);
    }
    int gen = 0;
    double t0 = now_ms(), first = -1, last_foot = 0;
    int tok;
    g_esc_armed_ms = 0;
    while (c->npred <= 0 || gen < c->npred) {   // <=0: until EOS/context
        if (g_intr || gen_esc_poll(c)) break;
        // --greedy only lowers the temperature to 0, so the repetition penalty
        // (the model's 1.05) still applies. A raw argmax on the logits and a
        // --repeat-penalty 1.0 remain available for pure-greedy experiments.
        tok = c->raw_greedy ? rt_greedy(c->rt) : rt_sample(c->rt, &c->sp);
        if (tok < 0) break;
        char piece[512];
        if (rt_is_eog(c->rt, tok)) break;
        int pn = rt_piece(c->rt, tok, piece, (int)sizeof piece);
        if (first < 0) first = kllm_dt_ms(t_all);
        out_piece(&o, piece, pn);
        gen++;
        if (ui_on() && first >= 0) {
            double now = now_ms();
            if (now - last_foot >= 120) {
                cui_set_context_used(g_cui, chat_pos(c));
                ui_footer_update(gen, gen > 0 ? 1000.0 * gen / (now - t0) : 0.0);
                last_foot = now;
            }
        }
        if (rt_feed(c->rt, tok)) break;
        if (c->gen_flags) {
            int at = rt_pos(c->rt) - 1;
            if (at >= 0 && at < c->gen_cap) c->gen_flags[at] = 1;
        }
    }
    *gms = kllm_dt_ms(t0);
    *gtok = gen;
    *ttfb = first;
    g_esc_armed_ms = 0;
    *asst = out_finish(&o, shown);
    if (ui_on()) ui_footer_update(gen, *gms > 0 ? 1000.0 * gen / *gms : 0.0);

    if (close_msg) {
        int e = rt_eos(c->rt);
        if (e >= 0 && rt_pos(c->rt) < rt_n_ctx(c->rt)) rt_feed(c->rt, e);
    }
    return 0;
}

static int remote_sink(void *ud, const char *piece, size_t n) {
    Out *o = ud;
    if (gen_esc_poll(o->c)) return 1;      // stop the stream on double Esc
    out_piece(ud, piece, (int)n);
    return 0;
}

// Same contract as generate(), but the prompt chunk and the reply live in the
// engine's own sequence. remote_generate appends <|im_end|> itself, so the
// close_msg flag is implicit.
static int generate_remote(Chat *c, const char *pre, int stream, int hold_markup,
                           char **asst, size_t *shown,
                           int *ptok, double *pms, int *gtok, double *gms,
                           double *ttfb) {
    double t0 = now_ms();
    size_t out_n = 0;
    *shown = 0;
    Out o = { c, stream, hold_markup, 0, c->think, 0, NULL, 0, 0, 0 };
    char err[256] = "";
    char *raw = NULL;
    int pt = 0, gt = 0;
    double ppm = 0, ggm = 0, tf = -1;
    float temp = (c->greedy || c->raw_greedy) ? 0.0f : c->sp.temp;
    g_esc_armed_ms = 0;
    int rc = remote_generate(c->rem, pre, c->npred, temp, c->sp.top_k,
                             c->sp.top_p, c->sp.min_p, c->sp.repeat_penalty,
                             c->sp.repeat_last, c->sp.seed, remote_sink, &o,
                             &raw, &pt, &gt, &ppm, &ggm, &tf, err, sizeof err);
    g_esc_armed_ms = 0;
    free(raw);
    double wall = kllm_dt_ms(t0);
    if (rc) {
        if (g_intr) {
            // Double Esc stopped the stream: keep the partial answer, like
            // the local path does on Ctrl-C, and let the caller report it.
            if (ppm <= 0) ppm = wall;
            if (ggm <= 0) ggm = wall;
            *ptok = pt; *pms = ppm; *gtok = gt; *gms = ggm; *ttfb = tf;
            *asst = out_finish(&o, shown);
            return 0;
        }
        out_finish(&o, &out_n);           // keep whatever already streamed
        free(o.as);
        ui_thinking_stop();
        if (err[0]) chat_log("[engine: %s]\n", err);
        return -1;
    }
    // The server reports prompt/predicted timings in ms. Fall back to wall
    // time so the stats line stays meaningful with a server that omits them.
    if (ppm <= 0) ppm = wall;
    if (ggm <= 0) ggm = wall;
    *ptok = pt; *pms = ppm; *gtok = gt; *gms = ggm; *ttfb = tf;
    *asst = out_finish(&o, shown);
    if (ui_on()) {
        cui_set_context_used(g_cui, chat_pos(c));
        ui_footer_update(gt, ggm > 0 ? 1000.0 * gt / ggm : 0.0);
    }
    return 0;
}

// Instructions that make a mode readable to a small model. They are also the
// only place where "plan" means "do not write yet": without them a model just
// answers in prose and never reaches for the tools. Agent/plan also get the
// real cwd/home/Desktop paths so the model does not guess ~/Desktop and does
// not try to create a text file with `echo > screenshot.png`.
static char *mode_rules_alloc(const Chat *c) {
    const char *base = NULL;
    if (c->mode == MODE_PLAN)
        base = "You are in plan mode. Use read_file and list_dir to inspect the "
               "workspace, then propose a concrete step-by-step plan. Do not write "
               "files or run commands; ask the user before changing anything.";
    else if (c->mode == MODE_AGENT)
        base = "You are in agent mode. Use read_file and list_dir to understand "
               "the workspace, and write_file or run_command to complete the task. "
               "Check the result, then give a short summary.";
    if (!base) return NULL;
    char cwd[PATH_MAX] = ".", home[PATH_MAX] = "", desk[PATH_MAX] = "";
    if (!getcwd(cwd, sizeof cwd)) snprintf(cwd, sizeof cwd, ".");
    const char *h = getenv("HOME");
    if (h && *h) snprintf(home, sizeof home, "%s", h);
    if (agent_desktop_dir(desk, sizeof desk) != 0) desk[0] = 0;
    const char *extra =
        " Environment: current directory is %s. Home directory is %s. "
        "Desktop directory is %s. Create or edit files with write_file and an "
        "absolute path; do not use run_command with echo/cat redirection for "
        "file creation. For 'desktop' or 'рабочий стол' use the Desktop "
        "directory above. Never overwrite an existing screenshot or image "
        "unless the user explicitly asks. If a tool call is denied by the user "
        "or the permission policy, do not retry it with another spelling or "
        "tool: explain the limitation in your answer.";
    size_t cap = strlen(base) + strlen(extra) + strlen(cwd) + strlen(home) +
                 strlen(desk) + 32;
    char *out = malloc(cap);
    if (!out) return NULL;
    snprintf(out, cap, "%s", base);
    size_t n = strlen(out);
    snprintf(out + n, cap - n, extra, cwd, home, desk);
    return out;
}

// A one-line nudge that keeps an auto-spoken answer listenable. It lives in
// the system prompt, so it never shows up in the history or the journal.
static const char *speak_style(const Chat *c) {
    if (!(c->cfg.speak && c->cfg.speak_auto)) return NULL;
    return "Your answer is read aloud. Use short sentences, put the conclusion "
           "first, and avoid tables, code blocks and long lists unless the "
           "user asks for them.";
}

static char *make_turn_prompt(Chat *c, const char *user, int first) {
    char *rules = mode_rules_alloc(c);
    size_t cap = strlen(user) + (c->sys ? strlen(c->sys) : 0) +
                 (rules ? strlen(rules) : 0) + 32768;
    if (first || c->mode_dirty)
        for (int i = 0; i < c->ntools; i++)
            cap += strlen(c->tools[i].name ? c->tools[i].name : "") +
                   strlen(c->tools[i].description ? c->tools[i].description : "") +
                   strlen(c->tools[i].spec ? c->tools[i].spec : "") + 64;
    char *out = malloc(cap);
    if (!out) { free(rules); return NULL; }
    if (c->raw) {
        snprintf(out, cap, "%s", user);
        c->mode_dirty = 0;
        free(rules);
        return out;
    }
    if (first) {
        ChatMsg msgs[2]; int nm = 0;
        char *sysbuf = NULL;
        const char *style = speak_style(c);
        size_t n = (c->sys ? strlen(c->sys) : 0) +
                   (rules ? strlen(rules) : 0) +
                   (style ? strlen(style) : 0) + 6;
        if (c->sys || rules || style) {
            sysbuf = malloc(n);
            if (sysbuf) {
                size_t k = 0;
                if (c->sys) k += (size_t)snprintf(sysbuf + k, n - k, "%s", c->sys);
                if (rules)
                    k += (size_t)snprintf(sysbuf + k, n - k, "%s%s", k ? "\n\n" : "", rules);
                if (style)
                    k += (size_t)snprintf(sysbuf + k, n - k, "%s%s", k ? "\n\n" : "", style);
            }
        }
        if (sysbuf) msgs[nm++] = (ChatMsg){ "system", sysbuf };
        else if (c->sys) msgs[nm++] = (ChatMsg){ "system", c->sys };
        else if (rules) msgs[nm++] = (ChatMsg){ "system", rules };
        msgs[nm++] = (ChatMsg){ "user", user };
        ChatMode m = c->cmode ? c->cmode : CHAT_MODE_QWEN;
        if (chat_prompt_mode(msgs, nm, c->tools, c->ntools, m, c->think, out, cap) < 0) {
            free(sysbuf); free(out); free(rules); return NULL;
        }
        free(sysbuf);
        c->mode_dirty = 0;
    } else if (c->mode_dirty) {
        // A mode change in the middle of a conversation gets one short
        // system turn. It keeps the history and tells the model which tools
        // are available now; the tool schemas go into the same turn.
        const char *rb = rules ? rules : "You are in chat mode, with no tools.";
        size_t nn = strlen(rb) + 160;
        char *note = malloc(nn);
        if (!note) { free(rules); free(out); return NULL; }
        snprintf(note, nn,
                 "%s The user switched to %s mode. Continue the same conversation.",
                 rb, mode_name(c->mode));
        ChatMsg msgs[2] = {
            { "system", note },
            { "user", user },
        };
        if (chat_prompt_mode(msgs, 2, c->tools, c->ntools,
                             c->cmode ? c->cmode : CHAT_MODE_QWEN,
                             c->think, out, cap) < 0) {
            free(note); free(rules); free(out); return NULL;
        }
        free(note);
        size_t n = strlen(out);
        if (n + 2 > cap) { free(rules); free(out); return NULL; }
        memmove(out + 1, out, n + 1);
        out[0] = '\n';
        c->mode_dirty = 0;
    } else {
        ChatMsg m = { "user", user };
        if (chat_prompt_mode(&m, 1, NULL, 0, c->cmode ? c->cmode : CHAT_MODE_QWEN,
                             c->think, out, cap) < 0) { free(rules); free(out); return NULL; }
        size_t n = strlen(out);
        if (n + 2 > cap) { free(rules); free(out); return NULL; }
        memmove(out + 1, out, n + 1);
        out[0] = '\n';
    }
    free(rules);
    return out;
}

// Tool results are the user turn that follows an assistant call in ChatML.
// Rendering them as one message keeps consecutive results in one envelope.
static char *make_tool_prompt(Chat *c, const ChatMsg *msgs, int n) {
    size_t cap = 4096;
    for (int i = 0; i < n; i++) cap += strlen(msgs[i].content ? msgs[i].content : "");
    char *out = malloc(cap);
    if (!out) return NULL;
    if (chat_prompt_mode(msgs, n, NULL, 0, c->cmode ? c->cmode : CHAT_MODE_QWEN,
                         c->think, out, cap) < 0) { free(out); return NULL; }
    size_t len = strlen(out);
    memmove(out + 1, out, len + 1);
    out[0] = '\n';
    return out;
}

// ---- context compaction ----------------------------------------------------
// Each turn is appended to a live KV state, so the context grows until it is
// full and the next prefill fails. Before that, fold the oldest messages into
// a compact digest, keep the last few turns verbatim and rebuild the state
// once. The digest is extractive: a small checkpoint asked to summarize its
// own history is slow and can invent facts, while truncating is deterministic
// and cheap. Repeated compactions roll the previous digest forward, so the
// beginning of the conversation leaves a trace instead of being forgotten.

#define COMPACT_KEEP_MSGS 8

// Back a byte cut off a UTF-8 continuation byte so a slice never ends inside a
// multi-byte character. The digest and the tool budget both cut by bytes.
static size_t utf8_floor(const char *s, size_t n) {
    while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) n--;
    return n;
}

// Copy up to `budget` bytes of history [from,to) into a digest, extending the
// previous one. Per-message slices are equal so every turn leaves a trace;
// tool output (often a file dump) gets the shortest slice.
static char *compact_digest(Chat *c, int from, int to, size_t budget) {
    size_t old = c->summary ? strlen(c->summary) : 0;
    size_t old_keep = old < budget / 2 ? old : budget / 2;
    size_t msg_budget = budget > old_keep ? budget - old_keep : budget / 2;
    size_t cap = old_keep + msg_budget + 256;
    char *out = malloc(cap);
    if (!out) return NULL;
    size_t n = 0;
    if (old_keep) {
        // The tail of the previous digest is its most recent part. Start on a
        // character boundary: the budget is in bytes, not characters.
        size_t start = old - old_keep;
        while (start < old && ((unsigned char)c->summary[start] & 0xC0) == 0x80)
            start++;
        memcpy(out, c->summary + start, old - start);
        n = old - start;
    }
    int count = to > from ? to - from : 0;
    if (count > 0) {
        size_t per = msg_budget / (size_t)count;
        if (per < 96) per = 96;
        if (per > 600) per = 600;
        for (int i = from; i < to && n + 64 < cap; i++) {
            const char *role = c->h_role[i] && *c->h_role[i] ? c->h_role[i] : "?";
            const char *txt = c->h_text[i] ? c->h_text[i] : "";
            size_t lim = !strcmp(role, "tool") && per > 160 ? 160 : per;
            int k = snprintf(out + n, cap - n, "\n%s: ", role);
            if (k < 0 || (size_t)k >= cap - n) break;
            n += (size_t)k;
            size_t tl = strlen(txt), take = tl < lim ? tl : lim;
            if (take < tl) take = utf8_floor(txt, take);
            if (take > cap - n - 8) take = cap > n + 8 ? cap - n - 8 : 0;
            memcpy(out + n, txt, take);
            n += take;
            if (take < tl && n + 4 < cap) { memcpy(out + n, " ...", 4); n += 4; }
            out[n] = 0;
        }
    }
    out[n] = 0;
    return out;
}

// Render [system + digest] + history[keep_from..] + user. The caller feeds the
// result into a freshly reset runtime.
static char *compact_render(Chat *c, const char *summary, int keep_from,
                            const char *user) {
    char *rules = mode_rules_alloc(c);
    int kept = c->n_hist - keep_from;
    if (kept < 0) kept = 0;
    ChatMsg *msgs = calloc((size_t)kept + 2, sizeof *msgs);
    if (!msgs) { free(rules); return NULL; }
    size_t cap = 65536;
    if (c->sys) cap += strlen(c->sys);
    if (rules) cap += strlen(rules);
    if (summary) cap += strlen(summary);
    if (user) cap += strlen(user);
    for (int i = keep_from; i < c->n_hist; i++)
        cap += strlen(c->h_text[i] ? c->h_text[i] : "") + 32;
    for (int i = 0; i < c->ntools; i++)
        cap += strlen(c->tools[i].name ? c->tools[i].name : "") +
               strlen(c->tools[i].description ? c->tools[i].description : "") +
               strlen(c->tools[i].spec ? c->tools[i].spec : "") + 64;
    char *sysbuf = malloc(cap), *out = malloc(cap);
    if (!sysbuf || !out) { free(sysbuf); free(out); free(msgs); free(rules); return NULL; }

    size_t sn = 0;
    sysbuf[0] = 0;
    if (c->sys && *c->sys) {
        int k = snprintf(sysbuf, cap, "%s", c->sys);
        if (k > 0 && (size_t)k < cap) sn = (size_t)k;
    }
    if (rules) {
        int k = snprintf(sysbuf + sn, cap - sn, "%s%s", sn ? "\n\n" : "", rules);
        if (k > 0 && (size_t)k < cap - sn) sn += (size_t)k;
    }
    if (summary && *summary) {
        int k = snprintf(sysbuf + sn, cap - sn,
                         "%sEarlier conversation (compressed; keep the facts, "
                         "file names and open tasks):%s", sn ? "\n\n" : "", summary);
        if (k > 0 && (size_t)k < cap - sn) sn += (size_t)k;
    }
    int nm = 0;
    if (sn) msgs[nm++] = (ChatMsg){ "system", sysbuf };
    for (int i = keep_from; i < c->n_hist; i++)
        msgs[nm++] = (ChatMsg){ c->h_role[i], c->h_text[i] };
    if (user) msgs[nm++] = (ChatMsg){ "user", user };
    if (chat_prompt_mode(msgs, nm, c->tools, c->ntools,
                         c->cmode ? c->cmode : CHAT_MODE_QWEN,
                         c->think, out, cap) < 0) {
        free(sysbuf); free(out); free(msgs); free(rules); return NULL;
    }
    free(sysbuf);
    free(msgs);
    free(rules);
    return out;
}

// First history entry to keep verbatim: newest first, bounded by bytes and by
// COMPACT_KEEP_MSGS. Never returns below summary_upto (already compressed).
static int compact_keep_from(const Chat *c, size_t budget) {
    int from = c->n_hist;
    size_t bytes = 0;
    for (int kept = 0; from > 0 && kept < COMPACT_KEEP_MSGS; kept++) {
        size_t len = strlen(c->h_text[from - 1] ? c->h_text[from - 1] : "");
        if (bytes + len > budget) break;
        bytes += len;
        from--;
    }
    if (from < c->summary_upto) from = c->summary_upto;
    // A tool result without its call in front is meaningless; let the digest
    // cover it instead of starting the kept window on a dangling response.
    while (from < c->n_hist && c->h_role[from] && !strcmp(c->h_role[from], "tool"))
        from++;
    return from;
}

static int compact_tokens(Chat *c, const char *text) {
    if (c->rem) return remote_token_count(c->rem, text);
    int ctx = rt_n_ctx(c->rt);
    if (ctx <= 0) return -1;
    int *ids = malloc(sizeof(int) * (size_t)ctx);
    if (!ids) return -1;
    int n = rt_encode(c->rt, text, ids, ctx);
    free(ids);
    return n;
}

// Build a compacted prompt for `user`, reset the runtime so generate() will
// prefill it, and commit the new digest. Returns NULL when nothing fits (the
// caller then falls back to the normal prompt). `after` is the new token count.
static char *compact_build(Chat *c, const char *user, int *after) {
    int ctx = chat_ctx(c);
    if (ctx <= 0) return NULL;
    int before = chat_pos(c);
    size_t keep_bytes = (size_t)ctx * 4 * 35 / 100;
    size_t sum_bytes = (size_t)ctx * 4 * 15 / 100;
    if (keep_bytes < 256) keep_bytes = 256;
    if (sum_bytes < 256) sum_bytes = 256;
    int soft = ctx - ctx / 4;    // leave a quarter of the window for the reply
    int hard = ctx * 80 / 100;   // still below the trigger, so no immediate refold
    int drop_all = 0;

    for (int attempt = 0; attempt < 6; attempt++) {
        int target = attempt < 3 ? soft : hard;
        int keep_from = drop_all ? c->n_hist : compact_keep_from(c, keep_bytes);
        char *sum = compact_digest(c, c->summary_upto, keep_from, sum_bytes);
        char *out = sum ? compact_render(c, sum, keep_from, user) : NULL;
        int n = out ? compact_tokens(c, out) : -1;
        // A rebuild that leaves more tokens than the live state is not a
        // compaction; shrink the budgets and fold more instead.
        if (out && n > 0 && n <= target && n < before) {
            free(c->summary);
            c->summary = sum;
            // The digest now covers [0, keep_from): drop those strings so the
            // history is bounded by the verbatim window, not by uptime.
            hist_drop_prefix(c, keep_from);
            c->summary_upto = 0;
            c->compactions++;
            if (c->rem) remote_set_history(c->rem, out);
            else rt_reset(c->rt);
            c->started = 1;
            c->mode_dirty = 0;
            if (after) *after = n;
            return out;
        }
        free(sum);
        free(out);
        if (keep_bytes > 256) keep_bytes = keep_bytes / 2 < 256 ? 256 : keep_bytes / 2;
        else if (sum_bytes > 256) sum_bytes = sum_bytes / 2 < 256 ? 256 : sum_bytes / 2;
        else if (!drop_all) drop_all = 1;
        else break;
    }
    return NULL;
}

// Keep the tool responses fed back to the model inside the remaining window.
// The limit is deliberately pessimistic (3 bytes per token): cutting a result
// a little too eagerly is better than a prefill that does not fit. Turn
// boundaries compact history, but a single large read can still overflow the
// current turn, before the next boundary is reached.
static void trim_tool_results(Chat *c, char **res, int n) {
    if (n <= 0) return;
    int ctx = chat_ctx(c), pos = chat_pos(c);
    if (ctx <= 0) return;
    int reserve = ctx / 10;
    if (reserve < 64) reserve = 64;
    long avail = (long)(ctx - pos - reserve) * 3;
    if (avail < 0) avail = 0;
    size_t total = 0;
    for (int i = 0; i < n; i++) total += strlen(res[i] ? res[i] : "");
    while ((long)total > avail) {
        int big = -1;
        size_t bl = 64;                 // do not bother trimming tiny strings
        for (int i = 0; i < n; i++) {
            size_t l = strlen(res[i] ? res[i] : "");
            if (l > bl) { bl = l; big = i; }
        }
        if (big < 0) break;
        size_t over = (size_t)((long)total - avail);
        size_t want = bl > over + 64 ? bl - over : 64;
        want = utf8_floor(res[big], want);
        if (want >= bl) break;
        static const char note[] = "\n[... tool output truncated to fit the context]";
        char *nw = malloc(want + sizeof note);
        if (!nw) break;
        memcpy(nw, res[big], want);
        memcpy(nw + want, note, sizeof note);
        total = total - bl + strlen(nw);
        free(res[big]);
        res[big] = nw;
    }
    if ((long)total > avail) {
        // Still over (many results, almost no window): hard-cap every one.
        size_t each = avail > 0 ? (size_t)avail / (size_t)n : 0;
        for (int i = 0; i < n; i++) {
            size_t l = strlen(res[i] ? res[i] : "");
            if (l <= each) continue;
            size_t cut = utf8_floor(res[i], each);
            char *nw = malloc(cut + 1);
            if (!nw) continue;
            memcpy(nw, res[i], cut);
            nw[cut] = 0;
            free(res[i]);
            res[i] = nw;
        }
    }
}

static void install_sigint(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint; sigemptyset(&sa.sa_mask); sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
}

static const char *g_exe;

// Compare two model paths after resolving them, so /model ./x.gguf does not
// reload the same file under a different spelling.
static int same_model(const char *a, const char *b) {
    if (!a || !*a || !b || !*b) return 0;
    char ra[4096], rb[4096];
    if (realpath(a, ra) && realpath(b, rb)) return !strcmp(ra, rb);
    return !strcmp(a, b);
}

static void term_restore(void);   // defined with the raw-mode editor below

// Replace the process with a fresh one carrying the current settings. A second
// in-process CUDA init corrupts the GPU path, so /model and /ctx re-exec.
static void reexec_self(Chat *c, const char *model, int ctx) {
    static char nb[16], cb[16], tb[32], kb[16], pb[16], mb[16], rb[16], lb[16], sb[24];
    static char ms[16];
    static char pol[24][TOOL_POLICY_TOOL_MAX + TOOL_POLICY_RES_MAX + 24];
    const char *av[64]; int n = 0;
    av[n++] = g_exe;
    av[n++] = "--model"; av[n++] = model;
    av[n++] = "--ctx"; snprintf(cb, sizeof cb, "%d", ctx); av[n++] = cb;
    av[n++] = "--repl";
    av[n++] = "--mode"; av[n++] = mode_name(c->mode);
    if (c->allow_tools) av[n++] = "--allow-tools";
    if (c->auto_approve) av[n++] = "--auto";
    // Rules from --policy live only in memory; chat.conf rules reload on
    // their own, so carry just the CLI ones across the re-exec.
    for (int i = c->policy_cli_from, k = 0;
         i >= 0 && i < c->cfg.policy.n && k < 24 && n < 58; i++, k++) {
        const ToolPolicyRule *r = &c->cfg.policy.v[i];
        snprintf(pol[k], sizeof pol[k], "%s %s %s", r->tool, r->resource,
                 tool_policy_effect_name((ToolPolicyEffect)r->effect));
        av[n++] = "--policy"; av[n++] = pol[k];
    }
    if (c->max_steps > 0) {
        snprintf(ms, sizeof ms, "%d", c->max_steps);
        av[n++] = "--max-steps"; av[n++] = ms;
    }
    if (c->sys) { av[n++] = "--sys"; av[n++] = c->sys; }
    if (c->think) av[n++] = "--think";
    if (c->greedy) av[n++] = "--greedy";
    if (c->raw) av[n++] = "--raw";
    if (c->show_all) av[n++] = "--show-all";
    if (c->raw_greedy) av[n++] = "--raw-greedy";
    if (!c->stats_on) av[n++] = "--no-stats";
    // A profile from the environment keeps priority across the exec; a value
    // from chat.conf/--place is carried explicitly.
    if (!getenv("KEPLER_PLACE") && c->cfg.place[0]) {
        av[n++] = "--place"; av[n++] = c->cfg.place;
    }
    snprintf(nb, sizeof nb, "%d", c->npred);        av[n++] = "--n-predict"; av[n++] = nb;
    snprintf(tb, sizeof tb, "%.4f", c->sp.temp);    av[n++] = "--temp"; av[n++] = tb;
    snprintf(kb, sizeof kb, "%d", c->sp.top_k);     av[n++] = "--top-k"; av[n++] = kb;
    snprintf(pb, sizeof pb, "%.4f", c->sp.top_p);   av[n++] = "--top-p"; av[n++] = pb;
    snprintf(mb, sizeof mb, "%.4f", c->sp.min_p);   av[n++] = "--min-p"; av[n++] = mb;
    snprintf(rb, sizeof rb, "%.4f", c->sp.repeat_penalty); av[n++] = "--repeat-penalty"; av[n++] = rb;
    snprintf(lb, sizeof lb, "%d", c->sp.repeat_last); av[n++] = "--repeat-last"; av[n++] = lb;
    snprintf(sb, sizeof sb, "%llu", (unsigned long long)c->sp.seed); av[n++] = "--seed"; av[n++] = sb;
    av[n] = NULL;
    // Do not leave MCP children behind across the exec.
    mcp_close(c->mcp);
    c->mcp = NULL;
    term_restore();
    fflush(stdout); fflush(stderr);
    execv(g_exe, (char *const *)av);
    perror(g_exe);
    chat_log("[reload failed]\n");
}

static void jesc(FILE *f, const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
        case '"':  fputs("\\\"", f); break;
        case '\\': fputs("\\\\", f); break;
        case '\n': fputs("\\n", f); break;
        case '\r': fputs("\\r", f); break;
        case '\t': fputs("\\t", f); break;
        default:
            if (*p < 0x20) fprintf(f, "\\u%04x", *p);
            else fputc(*p, f);
        }
    }
}

typedef struct {
    FILE *f;
    int first;
} SaveCtx;

// One journal record as a JSON message. /save walks the whole journal, so a
// compacted or scrolled-away turn is still in the export.
static int save_visit(void *vp, const char *role, const char *text) {
    SaveCtx *s = vp;
    if (!s->first) fputc(',', s->f);
    s->first = 0;
    fputs("{\"role\":\"", s->f);
    jesc(s->f, role ? role : "");
    fputs("\",\"content\":\"", s->f);
    jesc(s->f, text ? text : "");
    fputs("\"}", s->f);
    return 0;
}

static void save_chat(Chat *c, const char *path) {
    char def[64];
    if (!*path) {
        time_t t = time(NULL);
        struct tm *g = localtime(&t);
        strftime(def, sizeof def, "chat-%Y%m%d-%H%M%S.json", g);
        path = def;
    }
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return; }
    fputs("{\"model\":\"", f); jesc(f, c->model ? c->model : ""); fputs("\",\"messages\":[", f);
    int first = 1, count = 0;
    if (c->sys) { fputs("{\"role\":\"system\",\"content\":\"", f); jesc(f, c->sys); fputs("\"}", f); first = 0; count++; }
    if (c->log && slog_count(c->log) > 0) {
        SaveCtx s = { f, first };
        slog_each(c->log, 0, -1, save_visit, &s);
        first = s.first;
        count += slog_count(c->log);
    } else {
        // No journal: at least keep what is still in memory, plus the digest
        // of the turns compaction removed.
        if (c->summary && *c->summary) {
            if (!first) fputc(',', f);
            first = 0;
            fputs("{\"role\":\"system\",\"content\":\"Earlier conversation "
                  "(compressed):\\n", f);
            jesc(f, c->summary);
            fputs("\"}", f);
            count++;
        }
        for (int i = 0; i < c->n_hist; i++) {
            if (!first) fputc(',', f);
            first = 0;
            fputs("{\"role\":\"", f); jesc(f, c->h_role[i]);
            fputs("\",\"content\":\"", f); jesc(f, c->h_text[i]); fputs("\"}", f);
            count++;
        }
    }
    fputs("]}\n", f);
    fclose(f);
    chat_log("[saved %s (%d messages)]\n", path, count);
}

static void session_stats(Chat *c) {
    chat_log("[session] turns=%d read=%ld tok decode=%ld tok wall=%.1f s",
           c->turns, c->tot_read, c->tot_gen, c->tot_ms / 1000.0);
    if (c->tot_dec_ms > 0) chat_log(" avg decode=%.1f tok/s", 1000.0 * c->tot_gen / c->tot_dec_ms);
    if (c->compactions) chat_log(" compactions=%d", c->compactions);
    if (c->log) chat_log(" journal=%s (%d msgs)", slog_path(c->log), slog_count(c->log));
    chat_log("\n");
}

static void open_settings(Chat *c) {
    char path[1024] = "";
    chatc_user_path(path, sizeof path);
    if (!g_raw_on) {
        chatc_print(stdout, &c->cfg);
        chat_log("[config: %s]\n", path);
        return;
    }
    cfg_from_chat(c);
    int old_ctx = c->ctx;
    char old_model[sizeof c->cfg.model];
    char old_place[sizeof c->cfg.place];
    snprintf(old_model, sizeof old_model, "%s", c->model ? c->model : "");
    snprintf(old_place, sizeof old_place, "%s", c->cfg.place);
    int saved = 0;
    int changed = settings_panel(&c->cfg, c, &saved);
    int reload_model = !same_model(c->cfg.model, old_model);
    int reload_ctx = c->cfg.ctx > 0 && c->cfg.ctx != old_ctx;
    int reload_place = strcmp(c->cfg.place, old_place) != 0;
    if (changed && !saved) saved = chatc_save(&c->cfg) == 0;
    mouse_set(c->cfg.mouse);
    if (reload_model || reload_ctx || reload_place) {
        const char *m = reload_model ? c->cfg.model : c->model;
        int nc = reload_ctx ? c->cfg.ctx : c->ctx;
        if (reload_model && reload_ctx)
            chat_log("[%s %s, ctx %d ...]\n", trc("reloading", "перезапуск"), m, nc);
        else if (reload_model)
            chat_log("[%s %s ...]\n", trc("reloading with", "перезапуск с"), m);
        else if (reload_ctx)
            chat_log("[%s ctx %d ...]\n", trc("reloading with", "перезапуск с"), nc);
        else
            chat_log("[%s place %s ...]\n", trc("reloading with", "перезапуск с"),
                     c->cfg.place);
        reexec_self(c, m, nc);
    }
    chat_apply_cfg(c);
    if (ui_on()) cui_redraw(g_cui);
    chat_log("[%s %s%s; %s]\n", trc("settings", "настройки"),
           changed ? trc("updated", "обновлены") : trc("unchanged", "без изменений"),
           saved ? trc(", saved", ", сохранены") : "", path);
}

static int read_key(unsigned char *c);   // defined with the line editor

static void update_found_cb(void *ctx, const char *latest) {
    (void)ctx;
    if (ui_on()) cui_set_update(g_cui, latest);
}

static int update_confirm(const char *tag) {
    char q[160];
    snprintf(q, sizeof q, "%s v%s?  [y/N]",
             trc("update to", "обновить до"), tag);
    if (g_raw_on) {
        if (ui_on()) cui_set_ask(g_cui, q);
        else { chat_log("%s ", q); fflush(stdout); }
        int ok = 0;
        for (;;) {
            unsigned char k = 0;
            int r = read_key(&k);
            if (r <= 0) break;
            if (k == 'y' || k == 'Y') { ok = 1; break; }
            if (k == '\r' || k == '\n' || k == 'n' || k == 'N' || k == 0x1b) break;
        }
        if (ui_on()) cui_set_ask(g_cui, NULL);
        return ok;
    }
    chat_log("%s ", q);
    fflush(stdout);
    char ans[32] = "";
    if (!fgets(ans, sizeof ans, stdin)) return 0;
    return ans[0] == 'y' || ans[0] == 'Y';
}

static int update_apply(Chat *c, const char *tag) {
    update_check_stop(&c->upd);
    if (ui_on()) {
        cui_set_hint(g_cui, trc("updating kepler…", "обновление kepler…"));
        cui_note(g_cui, CUI_NOTE, "[%s v%s ...]\n",
                 trc("updating to", "обновление до"), tag);
    } else {
        chat_log("[%s v%s ...]\n", trc("updating to", "обновление до"), tag);
        fflush(stdout);
    }
    char err[256] = "";
    if (update_install(tag, err, sizeof err) != 0) {
        if (ui_on()) {
            cui_set_hint(g_cui, NULL);
            cui_note(g_cui, CUI_ERROR, "[update failed: %s]\n", err[0] ? err : "error");
        } else {
            chat_log("[update failed: %s]\n", err[0] ? err : "error");
        }
        return -1;
    }
    if (ui_on()) {
        cui_set_update(g_cui, NULL);
        cui_set_hint(g_cui, NULL);
        cui_note(g_cui, CUI_NOTE, "[updated to v%s; restart chat to use it]\n", tag);
    } else {
        chat_log("[updated to v%s; restart chat to use it]\n", tag);
    }
    return 0;
}

// /update [check] and a click on the version badge (confirm=1).
static void update_command(Chat *c, int check_only, int confirm) {
    char latest[64] = "";
    int have = update_check_target(&c->upd, latest, sizeof latest);
    if (!have) {
        update_check_stop(&c->upd);
        char err[128] = "";
        if (update_check_fetch(latest, sizeof latest, err, sizeof err) != 0) {
            chat_log("[update: %s]\n", err[0] ? err : "cannot check for updates");
            return;
        }
    }
    update_check_stop(&c->upd);
    if (update_version_cmp(latest, KEPLER_VERSION) <= 0) {
        if (ui_on()) cui_set_update(g_cui, NULL);
        chat_log("[%s v%s]\n", trc("up to date:", "установлена последняя версия:"),
                 KEPLER_VERSION);
        return;
    }
    if (ui_on()) cui_set_update(g_cui, latest);
    if (check_only) {
        chat_log("[%s v%s (%s v%s)]\n",
                 trc("available:", "доступна версия:"), latest,
                 trc("current", "текущая"), KEPLER_VERSION);
        return;
    }
    if (confirm && !update_confirm(latest)) {
        chat_log("[%s]\n", trc("update cancelled", "обновление отменено"));
        return;
    }
    update_apply(c, latest);
}

static int handle_cmd(Chat *c, char *line) {
    char *cmd = line + 1;
    char *arg = strchr(cmd, ' ');
    if (arg) { *arg++ = 0; while (*arg == ' ') arg++; } else arg = "";
    if (!strcmp(cmd, "exit") || !strcmp(cmd, "quit")) return 1;
    else if (!strcmp(cmd, "help")) help();
    else if (!strcmp(cmd, "reset") || !strcmp(cmd, "clear")) {
        // The KV no longer follows the journal, so a saved snapshot would
        // never match a later /resume of this file.
        snapshot_forget(c);
        c->snap_off = 1;
        ctx_clear(c);
        chat_log("[context reset]\n");
    } else if (!strcmp(cmd, "compact")) {
        if (c->raw) chat_log("[raw mode has no chat context to compact]\n");
        else if (c->n_hist == 0) chat_log("[nothing to compact]\n");
        else {
            c->force_compact = 1;
            chat_log("[the next message will compact the context]\n");
        }
    } else if (!strcmp(cmd, "mcp")) {
        char sub[32] = "", rest[512] = "";
        if (*arg) sscanf(arg, "%31s %511[^\n]", sub, rest);
        if (!*sub || !strcmp(sub, "status") || !strcmp(sub, "list")) {
            mcp_status(c);
        } else if (!strcmp(sub, "tools")) {
            mcp_list_tools(c);
        } else if (!strcmp(sub, "reload")) {
            mcp_reload(c);
            mcp_status(c);
        } else if (!strcmp(sub, "on") || !strcmp(sub, "off")) {
            cfg_from_chat(c);
            c->cfg.mcp = !strcmp(sub, "on");
            chatc_save(&c->cfg);
            mcp_sync(c);
            chat_log("[mcp %s]\n", c->cfg.mcp ? "on" : "off");
        } else if (!strcmp(sub, "add")) {
            if (strcmp(rest, "engram")) {
                chat_log("[usage: /mcp add engram]\n");
            } else {
                char path[1024];
                if (mcp_config_path(path, sizeof path)) {
                    chat_log("[mcp: cannot resolve the config path]\n");
                } else if (mcp_add_engram(path)) {
                    chat_log("[mcp: cannot write %s]\n", path);
                } else {
                    chat_log("[mcp: engram added to %s]\n", path);
                    mcp_reload(c);
                    mcp_status(c);
                }
            }
        } else {
            chat_log("[usage: /mcp [status|tools|reload|on|off|add engram]]\n");
        }
    } else if (!strcmp(cmd, "sys")) {
        free(c->sys); c->sys = *arg ? strdup(arg) : NULL;
        ctx_clear(c);
        chat_log("[system %s; context reset]\n", c->sys ? "set" : "cleared");
    } else if (!strcmp(cmd, "model")) {
        if (!*arg) {
            char chosen[1024];
            if (model_picker(c, chosen, sizeof chosen)) {
                if (same_model(chosen, c->model)) {
                    chat_log("[%s %s]\n", trc("already using", "уже используется"), c->model);
                } else {
                    snprintf(c->cfg.model, sizeof c->cfg.model, "%s", chosen);
                    chatc_save(&c->cfg);
                    chat_log("[%s %s ...]\n", trc("reloading with", "перезапуск с"), chosen);
                    reexec_self(c, chosen, c->ctx);
                }
            }
        } else if (same_model(arg, c->model)) {
            chat_log("[%s %s]\n", trc("already using", "уже используется"), c->model);
        } else {
            chat_log("[%s %s ...]\n", trc("reloading with", "перезапуск с"), arg);
            reexec_self(c, arg, c->ctx);
        }
    } else if (!strcmp(cmd, "ctx")) {
        int v = atoi(arg);
        if (v > 1 && v == c->ctx) {
            chat_log("[ctx %s %d]\n", trc("already", "уже"), c->ctx);
        } else if (v > 1) {
            chat_log("[%s ctx %d ...]\n", trc("reloading with", "перезапуск с"), v);
            reexec_self(c, c->model, v);
        } else {
            chat_log("[usage: /ctx <tokens>]\n");
        }
    } else if (!strcmp(cmd, "lang")) {
        if (!strcmp(arg, "en") || !strcmp(arg, "ru")) {
            snprintf(c->cfg.lang, sizeof c->cfg.lang, "%s", arg);
            g_lang_ru = !strcmp(arg, "ru");
            if (ui_on()) cui_set_lang(g_cui, arg);
            chatc_save(&c->cfg);
            chat_log("[%s=%s]\n", trc("language", "язык"), arg);
        } else {
            chat_log("[usage: /lang en|ru]\n");
        }
    } else if (!strcmp(cmd, "save")) {
        save_chat(c, arg);
    } else if (!strcmp(cmd, "sessions")) {
        sessions_command(c, arg);
    } else if (!strcmp(cmd, "resume")) {
        resume_session(c, arg);
    } else if (!strcmp(cmd, "session")) {
        session_stats(c);
    } else if (!strcmp(cmd, "settings")) {
        open_settings(c);
    } else if (!strcmp(cmd, "set")) {
        char key[64] = "", val[512] = "";
        if (*arg) {
            char *sp = strchr(arg, ' ');
            if (sp) {
                *sp = 0;
                snprintf(key, sizeof key, "%s", arg);
                snprintf(val, sizeof val, "%s", sp + 1);
            } else {
                snprintf(key, sizeof key, "%s", arg);
            }
        }
        char path[1024] = "";
        chatc_user_path(path, sizeof path);
        if (!key[0]) {
            chat_log("[usage: /set key value]  keys: mode temp top_k top_p min_p "
                   "repeat repeat_last n_predict think greedy stats allow_tools "
                   "max_steps policy compact compact_pct mcp log snap snap_every "
                   "keep_days keep_mb keep_auto mouse update_check model ctx seed lang\n");
            return 0;
        }
        // Pull live /temp, /mode, ... values into the struct first, so applying
        // the one key just changed does not revert them.
        cfg_from_chat(c);
        if (chatc_set(&c->cfg, key, val) != 0) {
            chat_log("[unknown key or bad value: %s]\n", key);
        } else {
            if (!strcmp(key, "model") || !strcmp(key, "ctx")) {
                chat_log("[%s=%s; takes effect on the next start]\n", key, val);
            } else {
                chat_apply_cfg(c);
                chat_log("[%s=%s]\n", key, val);
            }
            if (chatc_save(&c->cfg) == 0) chat_log("[saved to %s]\n", path);
            else chat_log("[could not write %s]\n", path);
        }
    } else if (!strcmp(cmd, "policy")) {
        while (*arg == ' ') arg++;
        if (!*arg) {
            if (!c->cfg.policy.n)
                chat_log("[policy: none (read tools allow, write/exec/MCP ask)]\n");
            else
                for (int i = 0; i < c->cfg.policy.n; i++) {
                    const ToolPolicyRule *r = &c->cfg.policy.v[i];
                    chat_log("[%s %s %s]\n",
                             tool_policy_effect_name((ToolPolicyEffect)r->effect),
                             r->tool, r->resource);
                }
        } else if (!strcmp(arg, "clear") || !strcmp(arg, "reset") ||
                   !strcmp(arg, "off")) {
            tool_policy_init(&c->cfg.policy);
            chatc_save(&c->cfg);
            chat_log("[policy cleared (built-in defaults)]\n");
        } else {
            char val[512];
            snprintf(val, sizeof val, "%s", arg);
            char *nl = strpbrk(val, "\r\n");
            if (nl) *nl = 0;
            // `chatc_set` takes the same "tool pattern effect" spec as the
            // chat.conf line; a rejected value leaves the list unchanged.
            if (chatc_set(&c->cfg, "policy", val) != 0) {
                chat_log("[usage: /policy | /policy clear | "
                         "/policy <tool> <pattern> <allow|ask|deny>]\n");
            } else {
                chatc_save(&c->cfg);
                chat_log("[policy added: %s]\n", val);
            }
        }
    } else if (!strcmp(cmd, "update")) {
        int check = !strcmp(arg, "check") || !strcmp(arg, "--check");
        update_command(c, check, !check);
    } else if (!strcmp(cmd, "mode")) {
        int m = !strcmp(arg, "agent") ? MODE_AGENT
              : !strcmp(arg, "plan") ? MODE_PLAN
              : !strcmp(arg, "chat") ? MODE_CHAT : -1;
        if (m < 0) {
            chat_log("[usage: /mode chat|agent|plan]\n");
        } else if (m == c->mode) {
            chat_log("[mode=%s]\n", mode_name(m));
        } else {
            mode_switch(c, m);
        }
    } else if (!strcmp(cmd, "n")) {
        c->npred = atoi(arg); chat_log("[num_predict=%d]\n", c->npred);
    } else if (!strcmp(cmd, "temp")) {
        c->sp.temp = (float)atof(arg); c->greedy = 0;
        chat_log("[temperature=%.2f]\n", c->sp.temp);
    } else if (!strcmp(cmd, "topk")) {
        c->sp.top_k = atoi(arg); chat_log("[top_k=%d]\n", c->sp.top_k);
    } else if (!strcmp(cmd, "topp")) {
        c->sp.top_p = (float)atof(arg); chat_log("[top_p=%.2f]\n", c->sp.top_p);
    } else if (!strcmp(cmd, "minp")) {
        c->sp.min_p = (float)atof(arg); chat_log("[min_p=%.2f]\n", c->sp.min_p);
    } else if (!strcmp(cmd, "repeat")) {
        c->sp.repeat_penalty = (float)atof(arg); chat_log("[repeat_penalty=%.2f]\n", c->sp.repeat_penalty);
    } else if (!strcmp(cmd, "repeat-n")) {
        c->sp.repeat_last = atoi(arg); chat_log("[repeat_last=%d]\n", c->sp.repeat_last);
    } else if (!strcmp(cmd, "seed")) {
        c->sp.seed = strtoull(arg, NULL, 10);
        if (c->rt) rt_seed(c->rt, c->sp.seed);
        chat_log("[seed=%llu]\n", (unsigned long long)c->sp.seed);
    } else if (!strcmp(cmd, "think")) {
        c->think = !strcmp(arg, "on") || !strcmp(arg, "1");
        if (c->think && c->raw) {
            c->think = 0;
            chat_log("[think unavailable in raw mode]\n");
        } else {
            chat_log("[think=%s]\n", c->think ? "on" : "off");
        }
    } else if (!strcmp(cmd, "greedy")) {
        c->greedy = !strcmp(arg, "on") || !strcmp(arg, "1");
        if (c->greedy) c->sp.temp = 0.0f;
        chat_log("[greedy=%s]\n", c->greedy ? "on" : "off");
    } else if (!strcmp(cmd, "raw")) {
        c->raw = !strcmp(arg, "on") || !strcmp(arg, "1");
        if (c->raw && c->think) { c->think = 0; chat_log("[think off: raw mode]\n"); }
        chat_log("[raw=%s]\n", c->raw ? "on" : "off");
    } else if (!strcmp(cmd, "stats")) {
        c->stats_on = !strcmp(arg, "on") || !strcmp(arg, "1");
        chat_log("[stats=%s]\n", c->stats_on ? "on" : "off");
    } else if (!strcmp(cmd, "speak")) {
        if (!*arg || !strcmp(arg, "last")) {
            speak_last(c);
        } else if (!strcmp(arg, "on") || !strcmp(arg, "off")) {
            c->cfg.speak = !strcmp(arg, "on");
            if (!c->cfg.speak) c->cfg.speak_auto = 0;
            cfg_from_chat(c);
            chatc_save(&c->cfg);
            chat_log("[speak=%s%s]\n", c->cfg.speak ? "on" : "off",
                     c->cfg.speak && !c->cfg.speak_auto ? " (Ctrl+T / /speak last)" : "");
        } else if (!strcmp(arg, "auto")) {
            c->cfg.speak_auto = !c->cfg.speak_auto;
            if (c->cfg.speak_auto) c->cfg.speak = 1;
            cfg_from_chat(c);
            chatc_save(&c->cfg);
            chat_log("[speak_auto=%s]\n", c->cfg.speak_auto ? "on" : "off");
        } else if (!strcmp(arg, "stop")) {
            chat_log(chat_speak_stop() ? "[speech stopped]\n" : "[nothing is playing]\n");
        } else {
            chat_log("usage: /speak [last|on|off|auto|stop]\n");
        }
    } else {
        chat_log("unknown command /%s (try /help)\n", cmd);
    }
    return 0;
}

// ---- terminal line editing -------------------------------------------------
// The REPL needs a raw line editor: in canonical mode the kernel echoes arrow
// keys as ESC[.. and turns every newline inside a paste into a submitted line.
// Here we read bytes ourselves, draw the line, and understand arrows, Home/End,
// Delete and bracketed paste. ISIG stays on, so Ctrl-C still interrupts both
// editing and generation through the normal signal handler.

static struct termios g_saved_tio;
static int g_raw_on;

static void mouse_set(int on);   // defined with the key reader below
static void mouse_force_off(void);

static void term_restore(void) {
    if (g_cui && cui_on(g_cui)) cui_stop(g_cui);
    if (!g_raw_on) { mouse_force_off(); return; }
    mouse_force_off();
    static const char off[] = "\x1b[?2004l\x1b[>4m";
    ssize_t w = write(STDOUT_FILENO, off, sizeof off - 1);
    (void)w;
    tcsetattr(STDIN_FILENO, TCSANOW, &g_saved_tio);
    g_raw_on = 0;
}

static int term_raw(void) {
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) return 0;
    if (tcgetattr(STDIN_FILENO, &g_saved_tio) < 0) return 0;
    struct termios t = g_saved_tio;
    t.c_lflag &= ~(ICANON | ECHO | IEXTEN);   // keep ISIG for Ctrl-C
    t.c_iflag &= ~(IXON | ICRNL);             // let CR/LF arrive unchanged
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &t) < 0) return 0;
    // Bracketed paste keeps a pasted article one message; modifyOtherKeys
    // makes Shift/Ctrl+Enter distinguishable from plain Enter on terminals
    // that support it (others simply keep Ctrl+J as the line break).
    static const char on[] = "\x1b[?2004h\x1b[>4;2m";
    ssize_t w = write(STDOUT_FILENO, on, sizeof on - 1);
    (void)w;
    g_raw_on = 1;
    mouse_force_off();          // drop stale capture from an earlier session
    return 1;
}

static int term_width(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) return ws.ws_col;
    const char *c = getenv("COLUMNS");
    int v = c ? atoi(c) : 0;
    return v > 0 ? v : 80;
}

static int term_rows(void) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) return ws.ws_row;
    const char *l = getenv("LINES");
    int v = l ? atoi(l) : 0;
    return v > 0 ? v : 24;
}

static void ui_thinking_start(void) { if (ui_on()) cui_set_busy(g_cui, 1); }
static void ui_thinking_stop(void)  { if (ui_on()) cui_set_busy(g_cui, 0); }
static void ui_footer_update(long gen, double tps) {
    if (ui_on()) cui_set_progress(g_cui, gen, tps);
}

static void ui_write_out(const char *s, size_t n) {
    if (ui_on()) cui_append(g_cui, CUI_ASSIST, s, n);
    else if (oneshot_quiet_on() || oneshot_json_on()) oneshot_answer_add(s, n);
    else { fwrite(s, 1, n, stdout); fflush(stdout); }
}

static void ui_stream(CuiStyle st, const char *s, size_t n) {
    if (ui_on()) {
        cui_append(g_cui, st, s, n);
    } else if (st == CUI_THINK) {
        if (oneshot_quiet_on()) oneshot_note(s, n);
        else { fwrite(s, 1, n, stderr); fflush(stderr); }
    } else if (oneshot_quiet_on() || oneshot_json_on()) {
        oneshot_answer_add(s, n);
    } else {
        fwrite(s, 1, n, stdout);
        fflush(stdout);
    }
}

// One line of a tool card. The UI groups it with the running transcript;
// without a TTY it keeps the old two-space indented output.
static void ui_tool_line(const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    char *buf = n > 0 ? malloc((size_t)n + 1) : NULL;
    if (buf) vsnprintf(buf, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    if (ui_on()) cui_note(g_cui, CUI_TOOL, "%s", buf ? buf : "");
    else { fputs("  ", stdout); fputs(buf ? buf : "", stdout); fputc('\n', stdout); fflush(stdout); }
    free(buf);
}

static void ui_user_message(const char *s) {
    if (ui_on()) cui_note(g_cui, CUI_USER, "%s", s);
}

// ---- session journal and scrollback --------------------------------------

#define HISTORY_PAGE_RECORDS 120
#define HISTORY_TEXT_BYTES   1600

static int history_page_records(const Chat *c) {
    return c->page >= 2 ? c->page : HISTORY_PAGE_RECORDS;
}

// One journal record as a transcript block. Old tool output is shown as its
// beginning: the full text stays in the file and in /save, but a scrollback
// page must stay small enough to render instantly.
static void history_note(const char *role, const char *text) {
    CuiStyle st = CUI_ASSIST;
    const char *label = "";
    const char *body = text ? text : "";
    char *owned = NULL;
    if (!strcmp(role, "assistant")) {
        const char *m = strstr(body, "<tool_call>");
        if (!m) m = strstr(body, "<|tool_call|>");
        if (m) {
            size_t k = (size_t)(m - body);
            owned = malloc(k + 64);
            if (owned) {
                memcpy(owned, body, k);
                snprintf(owned + k, 64, "\n… [%s]", trc("tool call", "вызов инструмента"));
                body = owned;
            }
        }
    }
    size_t cap = !strcmp(role, "tool") ? 600 : HISTORY_TEXT_BYTES;
    if (strlen(body) > cap) {
        size_t k = utf8_floor(body, cap);
        char *t = malloc(k + 8);
        if (t) {
            memcpy(t, body, k);
            memcpy(t + k, " …", 4);
            free(owned);
            owned = t;
            body = t;
        }
    }
    if (!strcmp(role, "user")) { st = CUI_USER; label = "❯ "; }
    else if (!strcmp(role, "tool")) { st = CUI_TOOL; label = "⚙ "; }
    cui_note(g_cui, st, "%s%s", label, body);
    free(owned);
}

// Repaint the transcript from the journal, newest at the bottom. Called with
// the UI idle: keys are only read between turns.
static void history_render(Chat *c) {
    if (!ui_on() || !c->log) return;
    int n = slog_count(c->log);
    int end = c->view_end > n ? n : c->view_end;
    int start = end - history_page_records(c);
    if (start < 0) start = 0;
    cui_batch_begin(g_cui);
    cui_clear(g_cui);
    for (int i = start; i < end; i++) {
        char *role = NULL, *text = NULL;
        if (slog_read(c->log, i, &role, &text) == 0)
            history_note(role ? role : "", text ? text : "");
        free(role);
        free(text);
    }
    cui_batch_end(g_cui);        // renders with scroll at 0: the seam is visible
}

static void history_open(Chat *c) {
    if (!c->repl || c->log || !c->cfg.log) return;
    c->log = slog_open(NULL);
    if (!c->log) return;
    const char *v = getenv("KLLM_CHAT_PAGE");
    int page = v && *v ? atoi(v) : 0;
    if (page >= 2 && page <= 5000) c->page = page;
    c->paged = 0;
    c->view_end = slog_count(c->log);
    journal_meta_write(c);
    if (c->cfg.keep_auto) sessions_auto_prune(c);
}

static void history_close(Chat *c) {
    if (c->log) slog_close(c->log);
    c->log = NULL;
    c->paged = 0;
}

// Load one page older (-1) or newer (+1). Returns 1 when the transcript was
// rebuilt, 0 when there is nothing in that direction.
static int history_page(Chat *c, int dir) {
    if (!c->log || !ui_on()) return 0;
    int n = slog_count(c->log), page = history_page_records(c);
    int end = c->view_end > n ? n : c->view_end;
    if (dir < 0) {
        if (end <= page) return 0;        // [0, end) is already all there is
        end -= page;
    } else {
        if (end >= n) return 0;
        end += page;
        if (end > n) end = n;
    }
    c->view_end = end;
    c->paged = end < n;
    history_render(c);
    return 1;
}

// Back to the live tail: called when a turn starts, so a page somebody left
// on screen never swallows the new prompt.
static void history_live(Chat *c) {
    if (!c->log || !c->paged) return;
    c->paged = 0;
    c->view_end = slog_count(c->log);
    history_render(c);
}

// A scroll reached an edge. Page only in the direction the user asked for:
// a short page can be at both edges at once, and paging back and forth would
// make PgUp/PgDn fight each other.
static void history_after_scroll(Chat *c, int dir) {
    if (!ui_on() || !c->log) return;
    if (dir < 0) {
        if (cui_at_top(g_cui)) history_page(c, -1);
    } else if (c->paged && cui_at_bottom(g_cui)) {
        history_page(c, +1);
    }
}

// ---- journal metadata ------------------------------------------------------

// The model/ctx/version tag beside the journal lives in session_log.c, so the
// CLI can list and export sessions without linking the whole chat.

static void journal_meta_write(Chat *c) {
    if (!c->log) return;
    slog_meta_write(slog_path(c->log), c->model, chat_ctx(c), KEPLER_VERSION);
}

// ---- saved sessions: /sessions and /resume -------------------------------

typedef struct {
    char path[PATH_MAX];
    time_t mtime;
    int msgs;
    long snap_mb;                // 0 when there is no resume snapshot
    char tag[64];                // "Qwen3.5-4B ctx2048" from the .meta file
    char preview[96];
} SessionEntry;

static int session_cmp(const void *a, const void *b) {
    const SessionEntry *x = a, *y = b;
    if (x->mtime != y->mtime) return x->mtime < y->mtime ? 1 : -1;
    return strcmp(y->path, x->path);
}

// One line of the first message, clipped on a UTF-8 boundary. Journal entries
// can hold a whole file dump; the picker needs a label, not a transcript.
static void session_preview(char *dst, size_t cap, const char *src) {
    size_t n = 0, limit = cap > 4 ? cap - 4 : cap;
    int space = 0, clipped = 0;
    const unsigned char *p = (const unsigned char *)(src ? src : "");
    for (; *p; p++) {
        unsigned char c = *p;
        if (n >= limit) { clipped = 1; break; }
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!space) { dst[n++] = ' '; space = 1; }
            continue;
        }
        dst[n++] = (char)c;
        space = 0;
    }
    dst[n] = 0;
    if (clipped) {
        size_t cut = utf8_floor(dst, n);
        memcpy(dst + cut, " …", 4);
    }
}

static int session_list(SessionEntry **out) {
    *out = NULL;
    char dir[PATH_MAX];
    if (slog_default_dir(dir, sizeof dir) != 0) return 0;
    DIR *d = opendir(dir);
    if (!d) return 0;
    SessionEntry *v = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        size_t l = strlen(e->d_name);
        if (l < 7 || strcmp(e->d_name + l - 6, ".jsonl") != 0) continue;
        char path[PATH_MAX];
        if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >= (int)sizeof path)
            continue;
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        int msgs = 0;
        char *first = NULL;
        if (slog_peek(path, &msgs, &first) != 0 || msgs <= 0) { free(first); continue; }
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            SessionEntry *p = realloc(v, sizeof *p * (size_t)nc);
            if (!p) { free(first); break; }
            v = p;
            cap = nc;
        }
        SessionEntry *s = &v[n];
        memset(s, 0, sizeof *s);
        snprintf(s->path, sizeof s->path, "%s", path);
        s->mtime = st.st_mtime;
        s->msgs = msgs;
        char kv[PATH_MAX + 4];
        struct stat ks;
        if (snprintf(kv, sizeof kv, "%s.kv", path) < (int)sizeof kv &&
            stat(kv, &ks) == 0 && S_ISREG(ks.st_mode) && ks.st_size > 0)
            s->snap_mb = (long)((ks.st_size + 1048575) / 1048576);
        SlogMeta jm;
        if (slog_meta_read(path, &jm) == 0) {
            char mn[40] = "";
            if (jm.model[0]) model_short_name(jm.model, mn, sizeof mn);
            if (jm.ctx > 0)
                snprintf(s->tag, sizeof s->tag, "%s ctx%d", mn, jm.ctx);
            else
                snprintf(s->tag, sizeof s->tag, "%s", mn);
        }
        session_preview(s->preview, sizeof s->preview, first);
        free(first);
        n++;
    }
    closedir(d);
    if (n > 1) qsort(v, (size_t)n, sizeof *v, session_cmp);
    *out = v;
    return n;
}

// ---- retention: /sessions clean -------------------------------------------

typedef struct {
    char path[PATH_MAX];
    char name[NAME_MAX + 1];
    time_t mtime;
    long long bytes;
} PruneEntry;

static int prune_cmp(const void *a, const void *b) {
    const PruneEntry *x = a, *y = b;
    if (x->mtime != y->mtime) return x->mtime < y->mtime ? -1 : 1;
    return strcmp(x->path, y->path);
}

// Remove whole sessions (journal + snapshot + meta), oldest first, by age
// and/or by total size. The journal this process has open is never touched.
// `yes` is the confirmation step: without it only the plan is printed.
// `quiet` (automatic mode) skips the preview and prints only a summary when
// something was actually removed.
static void sessions_prune(Chat *c, int days, int mb, int yes, int quiet) {
    char dir[PATH_MAX];
    if (slog_default_dir(dir, sizeof dir) != 0) {
        if (!quiet) chat_log("[sessions: %s]\n",
                             trc("no journal directory",
                                 "каталог журналов не найден"));
        return;
    }
    DIR *d = opendir(dir);
    if (!d) return;
    const char *cur = c->log ? slog_path(c->log) : NULL;
    PruneEntry *v = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        size_t l = strlen(e->d_name);
        if (l < 7 || strcmp(e->d_name + l - 6, ".jsonl") != 0) continue;
        char path[PATH_MAX];
        if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >=
            (int)sizeof path) continue;
        if (cur && !strcmp(path, cur)) continue;
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        long long bytes = st.st_size;
        static const char *const ext[] = { ".kv", ".meta" };
        for (int i = 0; i < 2; i++) {
            char x[PATH_MAX + 8];
            struct stat xs;
            if (snprintf(x, sizeof x, "%s%s", path, ext[i]) < (int)sizeof x &&
                stat(x, &xs) == 0 && S_ISREG(xs.st_mode))
                bytes += xs.st_size;
        }
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            PruneEntry *p = realloc(v, sizeof *p * (size_t)nc);
            if (!p) break;
            v = p;
            cap = nc;
        }
        snprintf(v[n].path, sizeof v[n].path, "%s", path);
        snprintf(v[n].name, sizeof v[n].name, "%s", e->d_name);
        v[n].mtime = st.st_mtime;
        v[n].bytes = bytes;
        n++;
    }
    closedir(d);
    if (n > 0) qsort(v, (size_t)n, sizeof *v, prune_cmp);
    unsigned char *del = n > 0 ? calloc((size_t)n, 1) : NULL;
    if (n > 0 && !del) { free(v); return; }

    time_t now = time(NULL);
    for (int i = 0; i < n; i++)
        if (days > 0 && now - v[i].mtime > (time_t)days * 86400) del[i] = 1;
    long long limit = mb > 0 ? (long long)mb << 20 : 0, remain = 0;
    for (int i = 0; i < n; i++) if (!del[i]) remain += v[i].bytes;
    for (int i = 0; i < n && limit > 0 && remain > limit; i++) {
        if (del[i]) continue;
        del[i] = 1;
        remain -= v[i].bytes;
    }
    int cnt = 0;
    long long freed = 0;
    for (int i = 0; i < n; i++) if (del[i]) { cnt++; freed += v[i].bytes; }
    long long freed_mb = (freed + 1048575) / 1048576;

    if (cnt == 0) {
        if (!quiet)
            chat_log("[sessions: %s]\n",
                     trc("nothing to remove", "нечего удалять"));
    } else if (!yes) {
        chat_log("[sessions: %d %s, %lld MB]\n", cnt,
                 trc("to remove", "к удалению"), freed_mb);
        int shown = 0;
        for (int i = 0; i < n && shown < 10; i++) {
            if (!del[i]) continue;
            struct tm tm;
            localtime_r(&v[i].mtime, &tm);
            chat_log("  %04d-%02d-%02d %02d:%02d  %6lld MB  %s\n",
                     tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                     tm.tm_hour, tm.tm_min,
                     (v[i].bytes + 1048575) / 1048576, v[i].name);
            shown++;
        }
        if (cnt > shown)
            chat_log("  ... %d %s\n", cnt - shown, trc("more", "ещё"));
        if (days > 0 && days != c->cfg.keep_days)
            chat_log("[%s /sessions clean %d yes]\n",
                     trc("delete with", "удалить:"), days);
        else
            chat_log("[%s]\n", trc("run /sessions clean yes to delete",
                                   "удалить: /sessions clean yes"));
    } else {
        int removed = 0;
        for (int i = 0; i < n; i++) {
            if (!del[i]) continue;
            static const char *const ext[] = { "", ".kv", ".meta" };
            for (int k = 0; k < 3; k++) {
                char x[PATH_MAX + 8];
                if (snprintf(x, sizeof x, "%s%s", v[i].path, ext[k]) <
                    (int)sizeof x)
                    remove(x);
            }
            removed++;
        }
        chat_log("[sessions: %s %d, %lld MB]\n",
                 trc("removed", "удалено"), removed, freed_mb);
    }
    free(del);
    free(v);
}

static void sessions_auto_prune(Chat *c) {
    sessions_prune(c, c->cfg.keep_days, c->cfg.keep_mb, 1, 1);
}

static void sessions_command(Chat *c, const char *arg) {
    if (arg && !strncmp(arg, "clean", 5)) {
        const char *p = arg + 5;
        int yes = 0, days = -1;
        while (*p) {
            while (*p == ' ') p++;
            if (!*p) break;
            if (!strncmp(p, "yes", 3) && (p[3] == 0 || p[3] == ' ')) {
                yes = 1;
                p += 3;
            } else if (*p >= '0' && *p <= '9') {
                days = atoi(p);
                while (*p >= '0' && *p <= '9') p++;
            } else {
                break;
            }
        }
        if (days < 0) days = c->cfg.keep_days;
        sessions_prune(c, days, c->cfg.keep_mb, yes, 0);
        return;
    }
    SessionEntry *v = NULL;
    int n = session_list(&v);
    char dir[PATH_MAX];
    if (n <= 0) {
        if (slog_default_dir(dir, sizeof dir) == 0)
            chat_log("[sessions: %s %s]\n",
                     trc("none saved in", "нет сохранённых в"), dir);
        else
            chat_log("[sessions: %s]\n",
                     trc("no journal directory", "каталог журналов не найден"));
        free(v);
        return;
    }
    slog_default_dir(dir, sizeof dir);
    chat_log("[sessions in %s]\n", dir);
    for (int i = 0; i < n && i < 20; i++) {
        struct tm tm;
        localtime_r(&v[i].mtime, &tm);
        char kvm[20] = "";
        if (v[i].snap_mb > 0)
            snprintf(kvm, sizeof kvm, "  kv %ldM", v[i].snap_mb);
        chat_log("  %2d) %04d-%02d-%02d %02d:%02d  %5d %s%s%s%s  %s\n",
                 i + 1, tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                 tm.tm_hour, tm.tm_min, v[i].msgs,
                 trc("msgs", "сообщ."), kvm,
                 v[i].tag[0] ? "  " : "", v[i].tag, v[i].preview);
    }
    if (n > 20) chat_log("  ... %d %s\n", n - 20, trc("more", "ещё"));
    chat_log("[%s]\n", trc("resume with /resume N or /resume PATH",
                           "продолжить: /resume N или /resume PATH"));
    free(v);
}

typedef struct { char *role, *text; } ResumeMsg;

static void resume_free(ResumeMsg *m, int n) {
    for (int i = 0; i < n; i++) { free(m[i].role); free(m[i].text); }
}

// Newest `max` records that fit `budget` bytes, returned in chronological
// order. A lone oversized last message is still kept: dropping it would make
// /resume silently lose the answer the user is looking at.
static int resume_load(SessionLog *l, int n, int max, size_t budget,
                       ResumeMsg *out, int *full) {
    int got = 0;
    size_t bytes = 0;
    if (full) *full = 0;
    for (int i = n - 1; i >= 0 && got < max; i--) {
        char *r = NULL, *t = NULL;
        if (slog_read(l, i, &r, &t) != 0) { free(r); free(t); break; }
        size_t len = strlen(t ? t : "");
        if (got > 0 && bytes + len > budget) { free(r); free(t); break; }
        out[got].role = r;
        out[got].text = t;
        got++;
        bytes += len;
    }
    for (int a = 0, b = got - 1; a < b; a++, b--) {
        ResumeMsg t = out[a]; out[a] = out[b]; out[b] = t;
    }
    // Starting on a tool result without its call confuses the model; fold it
    // into the first kept turn instead.
    int drop = 0;
    while (drop < got - 1 && out[drop].role && !strcmp(out[drop].role, "tool")) drop++;
    if (drop) {
        resume_free(out, drop);
        memmove(out, out + drop, sizeof *out * (size_t)(got - drop));
        got -= drop;
    }
    // "Full" means this is the whole journal, not a tail cut by the message
    // cap, the byte budget or a leading tool result. Only then does the live
    // KV correspond to the journal's first token and a snapshot make sense.
    if (full) *full = !drop && got == n;
    return got;
}

// Render history [m, m+n) with the system prompt and the mode rules, then cut
// the "assistant is next" header chat_prompt_mode() appends. The live KV after
// a normal turn ends at <|im_end|>; the next turn supplies its own leading
// newline, so keeping the header would leave an empty assistant turn.
static char *render_resume(Chat *c, const ResumeMsg *m, int n) {
    char *rules = mode_rules_alloc(c);
    size_t cap = 65536;
    if (c->sys) cap += strlen(c->sys);
    if (rules) cap += strlen(rules);
    for (int i = 0; i < n; i++) cap += strlen(m[i].text ? m[i].text : "") + 32;
    for (int i = 0; i < c->ntools; i++)
        cap += strlen(c->tools[i].name ? c->tools[i].name : "") +
               strlen(c->tools[i].description ? c->tools[i].description : "") +
               strlen(c->tools[i].spec ? c->tools[i].spec : "") + 64;
    char *sysbuf = malloc(cap), *out = malloc(cap);
    ChatMsg *msgs = calloc((size_t)n + 1, sizeof *msgs);
    if (!sysbuf || !out || !msgs) {
        free(sysbuf); free(out); free(msgs); free(rules);
        return NULL;
    }
    size_t sn = 0;
    sysbuf[0] = 0;
    if (c->sys && *c->sys)
        sn += (size_t)snprintf(sysbuf + sn, cap - sn, "%s", c->sys);
    if (rules)
        sn += (size_t)snprintf(sysbuf + sn, cap - sn, "%s%s",
                               sn ? "\n\n" : "", rules);
    int nm = 0;
    if (sn) msgs[nm++] = (ChatMsg){ "system", sysbuf };
    for (int i = 0; i < n; i++) msgs[nm++] = (ChatMsg){ m[i].role, m[i].text };
    int ok = chat_prompt_mode(msgs, nm, c->tools, c->ntools,
                              c->cmode ? c->cmode : CHAT_MODE_QWEN,
                              c->think, out, cap) >= 0;
    free(sysbuf);
    free(msgs);
    free(rules);
    if (!ok) { free(out); return NULL; }
    char *last = NULL;
    for (char *p = out; (p = strstr(p, "<|im_start|>assistant")) != NULL; p++)
        last = p;
    if (last) {
        char *cut = last;
        if (cut > out && cut[-1] == '\n') cut--;
        *cut = 0;
    } else {
        size_t l = strlen(out);
        while (l > 0 && out[l - 1] == '\n') out[--l] = 0;
    }
    return out;
}

// ---- per-session KV snapshot ---------------------------------------------

// The snapshot lives beside the journal: chat-....jsonl -> chat-....jsonl.kv.
// It is a prefix of the token stream, not a copy of the transcript, so it is
// only useful together with that exact journal file.
static char *snap_path_for(const char *journal) {
    if (!journal || !*journal) return NULL;
    size_t n = strlen(journal) + 4;
    char *p = malloc(n);
    if (p) snprintf(p, n, "%s.kv", journal);
    return p;
}

static void snapshot_save(Chat *c) {
    if (c->snap_off || !c->log || c->rem) return;   // remote has no local KV
    const char *e = getenv("KLLM_CHAT_SNAP");
    if (e && (*e == '0' || *e == 'n' || *e == 'N')) { c->snap_off = 1; return; }
    if (!c->cfg.snap) return;
    RtSnap *s = rt_snapshot(c->rt);
    if (!s) return;              // CPU-only or OOM: prefill still works
    char *p = snap_path_for(slog_path(c->log));
    int rc = p ? rt_snapshot_save(s, p) : -1;
    free(p);
    rt_snapshot_free(s);
    if (rc == 0) { c->snap_fail = 0; c->snap_turn = c->turn_no; return; }
    if (++c->snap_fail >= 2) {
        c->snap_off = 1;
        chat_log("[snapshot: %s]\n", trc("disabled after write errors",
                                          "отключён после ошибок записи"));
    }
}

// A snapshot of a long 4B context is tens of megabytes, so rewriting it after
// every turn would dominate a slow disk. Save the first turns (a short session
// is the common way to test /resume), then every few turns; the process also
// saves once on exit. A crash in between only costs a tail prefill, which is
// exactly the no-snapshot path.
static int snap_every_n(const Chat *c) {
    const char *v = getenv("KLLM_CHAT_SNAP_EVERY");
    int n = v && *v ? atoi(v) : c->cfg.snap_every;
    if (n < 1) n = 1;
    if (n > 50) n = 50;
    return n;
}

static void snapshot_maybe_save(Chat *c) {
    if (c->snap_off || !c->log || !c->cfg.snap || c->rem) return;
    int every = snap_every_n(c);
    if (c->turn_no > 2 && c->turn_no - c->snap_turn < every) return;
    snapshot_save(c);
}

static void snapshot_forget(Chat *c) {
    char *p = c->log ? snap_path_for(slog_path(c->log)) : NULL;
    if (p) remove(p);
    free(p);
}

// Rebuild the token ids the live session had after the last kept turn.
//
// The live path never encodes one long transcript: the first turn is encoded
// with the system prompt, every later user/tool turn is encoded as
// "\n" + chat_prompt_mode(...), and the assistant text is fed token by token
// followed by EOS. Encoding the whole rendered prompt in one call tokenizes
// the seams differently (a lone newline after <|im_end|> may merge or not), so
// the KV snapshot would never match a multi-turn journal. Mirror the per-turn
// pieces here; the model sees the same text, in the same chunking.
static int resume_ids_chunked(Chat *c, const ResumeMsg *m, int keep,
                              int *ids, int cap) {
    if (!m || keep <= 0 || !ids || cap <= 0) return -1;
    if (!m[0].role || strcmp(m[0].role, "user")) return -1;  // window seam
    c->mode_dirty = 0;
    int k = 0;
    for (int i = 0; i < keep; ) {
        const char *role = m[i].role ? m[i].role : "user";
        char *piece = NULL;
        if (!strcmp(role, "assistant")) {
            size_t l = strlen(m[i].text ? m[i].text : "");
            piece = malloc(l + 1);
            if (!piece) return -1;
            memcpy(piece, m[i].text ? m[i].text : "", l + 1);
            i++;
        } else if (!strcmp(role, "tool")) {
            // Consecutive results share one envelope, as make_tool_prompt
            // does in the live loop.
            int j = i;
            while (j < keep && m[j].role && !strcmp(m[j].role, "tool")) j++;
            ChatMsg *tm = calloc((size_t)(j - i), sizeof *tm);
            if (!tm) return -1;
            for (int t = i; t < j; t++) {
                tm[t - i].role = "tool";
                tm[t - i].content = m[t].text ? m[t].text : "";
            }
            piece = make_tool_prompt(c, tm, j - i);
            free(tm);
            if (!piece) return -1;
            i = j;
        } else {
            piece = make_turn_prompt(c, m[i].text ? m[i].text : "", i == 0);
            if (!piece) return -1;
            i++;
        }
        int n = rt_encode(c->rt, piece, ids + k, cap - k);
        free(piece);
        if (n < 0) return -1;
        k += n;
        if (!strcmp(role, "assistant")) {
            int e = rt_eos(c->rt);
            if (e < 0 || k >= cap) return -1;
            ids[k++] = e;
        }
    }
    return k;
}

static int resume_session(Chat *c, char *arg) {
    if (c->rem) {
        chat_log("[resume: not available with a remote engine; use /reset]\n");
        return 0;
    }
    if (!*arg) {
        chat_log("[usage: /resume N|PATH   (see /sessions)]\n");
        return 0;
    }
    char path[PATH_MAX] = "";
    SessionEntry *v = NULL;
    int nv = session_list(&v);
    char *end = NULL;
    long idx = strtol(arg, &end, 10);
    if (end && *end == 0 && idx >= 1) {
        if (idx > nv) {
            chat_log("[resume: %s %ld; /sessions %s %d]\n",
                     trc("no session", "нет сессии"), idx,
                     trc("lists", "показывает"), nv);
            free(v);
            return 0;
        }
        snprintf(path, sizeof path, "%s", v[idx - 1].path);
    } else {
        struct stat st;
        if (stat(arg, &st) == 0) {
            snprintf(path, sizeof path, "%s", arg);
        } else {
            char dir[PATH_MAX];
            if (slog_default_dir(dir, sizeof dir) != 0 ||
                snprintf(path, sizeof path, "%s/%s", dir, arg) >= (int)sizeof path) {
                chat_log("[resume: %s]\n", trc("bad path", "неверный путь"));
                free(v);
                return 0;
            }
        }
    }
    free(v);
    if (c->log && !strcmp(slog_path(c->log), path)) {
        chat_log("[resume: %s]\n", trc("this session is already open",
                                       "эта сессия уже открыта"));
        return 0;
    }

    SessionLog *l = slog_open_path(path);
    if (!l) {
        chat_log("[resume: %s %s]\n", trc("cannot open", "не удалось открыть"), path);
        return 0;
    }
    int n = slog_count(l);
    int ctx = rt_n_ctx(c->rt);
    SlogMeta jm;
    int have_meta = slog_meta_read(path, &jm) == 0;
    if (have_meta) {
        if (jm.ctx > 0 && jm.ctx != ctx)
            chat_log("[resume: %s %d, %s %d]\n",
                     trc("saved with ctx", "сохранена с ctx"), jm.ctx,
                     trc("now", "сейчас"), ctx);
        if (jm.model[0] && c->model && strcmp(jm.model, c->model)) {
            char a[48], b[48];
            model_short_name(jm.model, a, sizeof a);
            model_short_name(c->model, b, sizeof b);
            if (strcmp(a, b))
                chat_log("[resume: %s %s, %s %s]\n",
                         trc("saved with", "сохранена с"), a,
                         trc("now", "сейчас"), b);
        }
    }
    if (n <= 0) {
        if (c->log) slog_close(c->log);
        ctx_clear(c);
        c->log = l;
        if (!have_meta) journal_meta_write(c);
        c->view_end = 0;
        c->paged = 0;
        history_render(c);
        chat_log("[resumed %s (0 msgs)]\n", path);
        return 1;
    }

    int maxmsgs = 64;
    size_t budget = ctx > 0 ? (size_t)ctx * 3 * 55 / 100 : 16384;
    ResumeMsg *m = calloc((size_t)maxmsgs, sizeof *m);
    if (!m) { slog_close(l); return 0; }
    int full = 0;
    int got = resume_load(l, n, maxmsgs, budget, m, &full);
    if (got <= 0) {
        free(m);
        slog_close(l);
        chat_log("[resume: %s]\n", trc("cannot read the journal", "не читается журнал"));
        return 0;
    }

    int *ids = ctx > 0 ? malloc(sizeof(int) * (size_t)ctx) : NULL;
    char *prompt = NULL;
    int k = -1, keep = got;
    if (ids) {
        while (keep > 0) {
            free(prompt);
            prompt = render_resume(c, m + (got - keep), keep);
            if (!prompt) { keep--; continue; }
            k = rt_encode(c->rt, prompt, ids, ctx);
            if (k > 0 && k < ctx && (!ctx || k <= ctx * 85 / 100)) break;
            k = -1;
            keep--;
            while (keep > 0 && m[got - keep].role &&
                   !strcmp(m[got - keep].role, "tool")) keep--;
        }
    }
    // Prefer the per-turn chunking of the live session, so a snapshot can
    // match; fall back to the single-render ids when the window starts on
    // an assistant message or the model has no EOS token.
    int kc = k > 0 ? resume_ids_chunked(c, m + (got - keep), keep, ids, ctx) : -1;
    free(prompt);
    if (kc > 0) k = kc;
    if (k <= 0) {
        resume_free(m, got);
        free(m);
        free(ids);
        slog_close(l);
        chat_log("[resume: %s]\n", trc("the saved tail does not fit this context; "
                                      "use /ctx with a larger window",
                                      "хвост сессии не влезает в контекст; "
                                      "увеличьте /ctx"));
        return 0;
    }

    if (c->log) slog_close(c->log);
    ctx_clear(c);
    c->log = l;
    if (!have_meta) journal_meta_write(c);
    for (int i = got - keep; i < got; i++)
        hist_add(c, m[i].role, m[i].text);

    // Restore the KV/recurrent prefix saved by the process that last used
    // this journal. A snapshot may be older than the tail (it is taken after
    // a whole turn), so it only has to be a prefix of the re-encoded prompt.
    // A tail window that is not the whole journal cannot correspond to the
    // journal's first token, so it neither restores nor overwrites a snapshot.
    int full_window = full && keep == got;
    int rc = -1, from_snap = 0;
    char *kp = full_window ? snap_path_for(path) : NULL;
    RtSnap *snap = kp ? rt_snapshot_load(c->rt, kp) : NULL;
    free(kp);
    if (snap) {
        int sl = rt_snapshot_match(snap, ids, k);
        if (sl > 0 && rt_restore(c->rt, snap) == 0) {
            if (sl < k) {
                if (rt_prefill(c->rt, ids + sl, k - sl) == 0) {
                    rc = 0;
                    from_snap = sl;
                } else {
                    rt_reset(c->rt);
                }
            } else {
                rc = 0;
                from_snap = sl;
            }
        }
        // A stale or incompatible file only costs disk; drop it so the next
        // turn writes a clean one.
        if (from_snap == 0) snapshot_forget(c);
        rt_snapshot_free(snap);
    }
    if (rc != 0) rc = rt_prefill(c->rt, ids, k);

    c->started = rc == 0;
    c->mode_dirty = 0;
    // The journal changed, so snapshots are meaningful again even if an
    // earlier /reset or compaction had turned them off in this process. A
    // truncated window keeps them off: the live KV starts mid-journal, and
    // saving it would only clobber the full-journal snapshot on disk.
    c->snap_off = !full_window;
    c->snap_fail = 0;
    c->snap_turn = c->turn_no;
    c->view_end = n;
    c->paged = 0;
    history_render(c);
    resume_free(m, got);
    free(m);
    free(ids);
    if (rc != 0)
        chat_log("[resume: %s]\n", trc("journal loaded, but context prefill failed",
                                       "журнал загружен, но контекст не собран"));
    if (from_snap > 0 && from_snap < k)
        chat_log("[resumed %s: %d msgs, %d kept, %d tokens, snapshot %d + %d]\n",
                 path, n, keep, k, from_snap, k - from_snap);
    else if (from_snap > 0)
        chat_log("[resumed %s: %d msgs, %d kept, %d tokens, snapshot]\n",
                 path, n, keep, k);
    else
        chat_log("[resumed %s: %d msgs, %d kept, %d tokens]\n", path, n, keep, k);
    return 1;
}

static unsigned char g_in[4096];
static size_t g_in_n, g_in_i;

// SGR mouse reporting (ESC[?1000h + 1006h). Enabled only in raw mode and only
// while the config asks for it; a click or wheel event is returned as
// KEY_MOUSE with the button/x/y globals filled in.
#define KEY_MOUSE (-3)
#define KEY_SHIFT_TAB (-4)
#define KEY_CTRL_P (-5)
#define KEY_PGUP (-6)
#define KEY_PGDN (-7)
static int g_mouse_on, g_mouse_b, g_mouse_x, g_mouse_y, g_mouse_release;
static int g_mouse_drag, g_mouse_drag_x, g_mouse_drag_y;
static CuiHit g_mouse_drag_hit;
static int g_mouse_drag_item;

static void mouse_set(int on) {
    if (!g_raw_on || g_mouse_on == on) return;
    // 1000 = press/release/wheel, 1002 = drag motion while a button is held,
    // 1006 = SGR coordinates. Drag events let the UI select and copy text even
    // though terminal-native selection is captured.
    const char *seq = on ? "\x1b[?1000h\x1b[?1002h\x1b[?1006h"
                         : "\x1b[?1000l\x1b[?1002l\x1b[?1006l";
    ssize_t w = write(STDOUT_FILENO, seq, strlen(seq));
    (void)w;
    g_mouse_on = on;
}

// A crashed or killed previous session can leave SGR mouse reporting enabled,
// which blocks native drag-selection in the terminal. Always send the disable
// sequence when entering raw mode and on the way out, even if this process
// believes capture is already off.
static void mouse_force_off(void) {
    if (!isatty(STDOUT_FILENO)) return;
    static const char off[] = "\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1006l\x1b[?1015l";
    ssize_t w = write(STDOUT_FILENO, off, sizeof off - 1);
    (void)w;
    g_mouse_on = 0;
}

// ---- clipboard for mouse selection ---------------------------------------
static int clipboard_cmd(const char *const argv[], const char *text, size_t n) {
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]); close(pfd[1]);
        return -1;
    }
    if (pid == 0) {
        setpgid(0, 0);
        dup2(pfd[0], STDIN_FILENO);
        close(pfd[0]); close(pfd[1]);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) { dup2(dn, STDOUT_FILENO); dup2(dn, STDERR_FILENO); close(dn); }
        execvp(argv[0], (char *const *)argv);
        _exit(127);
    }
    close(pfd[0]);
    // A missing helper (exec fails -> child closes the pipe) must not kill
    // chat with SIGPIPE while we are still writing the selection.
    struct sigaction sa_old, sa_ign;
    memset(&sa_ign, 0, sizeof sa_ign);
    sa_ign.sa_handler = SIG_IGN;
    sigemptyset(&sa_ign.sa_mask);
    sigaction(SIGPIPE, &sa_ign, &sa_old);
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(pfd[1], text + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            break;
        }
        off += (size_t)w;
    }
    sigaction(SIGPIPE, &sa_old, NULL);
    close(pfd[1]);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(st) && WEXITSTATUS(st) == 0 ? 0 : -1;
}

static void osc52_copy(const char *text, size_t n) {
    if (!isatty(STDOUT_FILENO)) return;
    static const char b64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t cap = ((n + 2) / 3) * 4 + 1;
    char *out = malloc(cap);
    if (!out) return;
    size_t j = 0;
    for (size_t i = 0; i < n; i += 3) {
        unsigned v = (unsigned char)text[i] << 16;
        if (i + 1 < n) v |= (unsigned char)text[i + 1] << 8;
        if (i + 2 < n) v |= (unsigned char)text[i + 2];
        out[j++] = b64[(v >> 18) & 63];
        out[j++] = b64[(v >> 12) & 63];
        out[j++] = i + 1 < n ? b64[(v >> 6) & 63] : '=';
        out[j++] = i + 2 < n ? b64[v & 63] : '=';
    }
    out[j] = 0;
    char head[] = "\x1b]52;c;";
    ssize_t w = write(STDOUT_FILENO, head, sizeof head - 1);
    (void)w;
    w = write(STDOUT_FILENO, out, j);
    (void)w;
    char tail = '\a';
    w = write(STDOUT_FILENO, &tail, 1);
    (void)w;
    free(out);
}

static void clipboard_copy(const char *text, size_t n) {
    if (!text || !n) return;
    if (n > 128 * 1024) n = 128 * 1024;
    const char *way = getenv("WAYLAND_DISPLAY");
    const char *x11 = getenv("DISPLAY");
    int copied = 0;
    if (way && *way) {
        static const char *const av[] = { "wl-copy", NULL };
        if (clipboard_cmd(av, text, n) == 0) copied = 1;
    }
    if (!copied && x11 && *x11) {
        static const char *const av1[] = { "xclip", "-selection", "clipboard", NULL };
        static const char *const av2[] = { "xsel", "--clipboard", "--input", NULL };
        if (clipboard_cmd(av1, text, n) != 0)
            clipboard_cmd(av2, text, n);
    }
    // OSC 52 works inside the terminal itself and is harmless alongside the
    // desktop helpers; it is the fallback when neither helper is installed.
    osc52_copy(text, n);
}

// Shared mouse handling for the transcript viewport. Returns 1 when the event
// was consumed (drag update/copy/release), 0 when the caller should handle a
// click through cui_hit().
static int mouse_drag_event(void) {
    int motion = (g_mouse_b & 32) != 0;
    if (g_mouse_drag) {
        if (motion) {
            if (ui_on()) cui_select_update(g_cui, g_mouse_x, g_mouse_y);
            return 1;
        }
        if (g_mouse_release) {
            g_mouse_drag = 0;
            int same = g_mouse_x == g_mouse_drag_x && g_mouse_y == g_mouse_drag_y;
            if (same) {
                if (ui_on()) cui_select_clear(g_cui);
                if (g_mouse_drag_hit == CUI_HIT_CARD && g_mouse_drag_item >= 0 && ui_on())
                    cui_toggle_card(g_cui, g_mouse_drag_item);
            } else if (ui_on()) {
                cui_select_end(g_cui, g_mouse_x, g_mouse_y);
                size_t n = 0;
                char *sel = cui_selection_text(g_cui, &n);
                if (sel && n > 0) clipboard_copy(sel, n);
                free(sel);
            }
            return 1;
        }
        return 1;                       // ignore odd events during a drag
    }
    if (motion || g_mouse_release) return 1;
    return 0;
}

// 1 = data, 0 = EOF, -1 = error, -2 = interrupted by Ctrl-C.
static int refill_keys(void) {
    for (;;) {
        if (g_in_i < g_in_n) return 1;
        ssize_t n = read(STDIN_FILENO, g_in, sizeof g_in);
        if (n > 0) { g_in_i = 0; g_in_n = (size_t)n; return 1; }
        if (n == 0) return 0;
        if (errno == EINTR) {
            if (g_intr) return -2;
            if (g_winch) { g_winch = 0; if (g_cui) cui_resized(g_cui); }
            continue;
        }
        return -1;
    }
}

// Decode the few CSI sequences the UI needs before the line editor sees
// them: Shift+Tab (ESC[Z, or modifyOtherKeys ESC[27;2;9~) and Ctrl+P
// (ESC[27;5;112~ / ESC[112;5u). Everything else stays with LineEdit.
static int csi_key(const unsigned char *p, size_t n, char final) {
    if (final == 'Z' && n == 0) return KEY_SHIFT_TAB;
    int v[3] = { 0, 0, 0 }, vi = 0;
    for (size_t i = 0; i < n; i++) {
        if (p[i] >= '0' && p[i] <= '9') v[vi] = v[vi] * 10 + (p[i] - '0');
        else if (p[i] == ';') { if (++vi > 2) return 0; }
        else return 0;
    }
    if (final == '~' && vi == 0) {
        if (v[0] == 5) return KEY_PGUP;
        if (v[0] == 6) return KEY_PGDN;
    }
    if (final == '~' && vi == 2 && v[0] == 27) {
        if (v[2] == 112 && (v[1] == 5 || v[1] == 6)) return KEY_CTRL_P;
        if (v[2] == 9 && v[1] == 2) return KEY_SHIFT_TAB;
    }
    if (final == 'u') {
        int key = v[0], mod = vi >= 1 ? v[1] : 1;
        if (key == 112 && (mod == 5 || mod == 6)) return KEY_CTRL_P;
        if (key == 9 && mod == 2) return KEY_SHIFT_TAB;
    }
    return 0;
}

// 1 = byte, 0 = EOF, -1 = error, -2 = interrupted by Ctrl-C, KEY_MOUSE,
// KEY_SHIFT_TAB, KEY_CTRL_P.
static int read_key(unsigned char *c) {
    int r = refill_keys();
    if (r <= 0) return r;
    if (g_in[g_in_i] == 0x1b && g_in_i + 1 < g_in_n && g_in[g_in_i + 1] == '[') {
        // A CSI sequence may be split across reads; give it one short grace
        // period, then let LineEdit's own state machine take over.
        for (int attempt = 0; attempt < 2; attempt++) {
            size_t j = g_in_i + 2;
            while (j < g_in_n && (g_in[j] < 0x40 || g_in[j] > 0x7e)) j++;
            if (j < g_in_n) {
                if (g_in[g_in_i + 2] != '<') {
                    int code = csi_key(g_in + g_in_i + 2, j - (g_in_i + 2),
                                       (char)g_in[j]);
                    if (code) { g_in_i = j + 1; return code; }
                }
                break;
            }
            struct pollfd pfd = { STDIN_FILENO, POLLIN, 0 };
            if (poll(&pfd, 1, 10) <= 0) break;
            ssize_t n = read(STDIN_FILENO, g_in + g_in_n, sizeof g_in - g_in_n);
            if (n <= 0) break;
            g_in_n += (size_t)n;
        }
    }
    if (g_in[g_in_i] == 0x1b && g_in_i + 2 < g_in_n &&
        g_in[g_in_i + 1] == '[' && g_in[g_in_i + 2] == '<') {
        size_t j = g_in_i + 3;
        int vals[3] = { 0, 0, 0 }, vi = 0, ok = 1;
        while (j < g_in_n && g_in[j] != 'M' && g_in[j] != 'm') {
            unsigned char ch = g_in[j];
            if (ch == ';') { if (++vi > 2) { ok = 0; break; } }
            else if (ch >= '0' && ch <= '9') vals[vi] = vals[vi] * 10 + (ch - '0');
            else { ok = 0; break; }
            j++;
        }
        if (ok && j < g_in_n) {
            g_mouse_b = vals[0];
            g_mouse_x = vals[1];
            g_mouse_y = vals[2];
            g_mouse_release = g_in[j] == 'm';
            g_in_i = j + 1;
            return KEY_MOUSE;
        }
        if (ok && j >= g_in_n) {
            // A report split across reads: keep the prefix and read the rest.
            size_t have = g_in_n - g_in_i;
            memmove(g_in, g_in + g_in_i, have);
            g_in_i = 0;
            g_in_n = have;
            ssize_t n = read(STDIN_FILENO, g_in + g_in_n, sizeof g_in - g_in_n);
            if (n > 0) { g_in_n += (size_t)n; return read_key(c); }
            if (n < 0 && errno == EINTR && !g_intr) return read_key(c);
        }
    }
    if (g_in[g_in_i] == 0x10) { g_in_i++; return KEY_CTRL_P; }
    *c = g_in[g_in_i++];
    return 1;
}

// Byte offset for a visual column in the line buffer (UTF-8 aware).
static size_t pos_for_visual(const char *buf, size_t len, size_t vc) {
    size_t i = 0, col = 0;
    while (i < len && col < vc) {
        unsigned char b = (unsigned char)buf[i];
        if (b == '\n') { i++; col++; continue; }
        i++;
        while (i < len && ((unsigned char)buf[i] & 0xC0) == 0x80) i++;
        col++;
    }
    return i;
}

// Replace the line contents as if typed; used by palette completion.
static void line_set(LineEdit *e, const char *s) {
    e->len = 0;
    e->pos = 0;
    if (e->cap) e->buf[0] = 0;
    for (const char *p = s; *p; p++) le_feed(e, (unsigned char)*p);
}

static int key_timeout(unsigned char *c, int ms);   // defined with the panel

// ---- command palette ------------------------------------------------------

static const CuiCmd g_cmds[] = {
    { "/help",     "show every command", NULL, "все команды" },
    { "/settings", "open the settings panel", NULL, "панель настроек" },
    { "/mode",     "switch chat / agent / plan", NULL, "режим chat / agent / plan" },
    { "/session",  "session totals", NULL, "итоги сессии" },
    { "/clear",    "drop the conversation", NULL, "очистить диалог" },
    { "/reset",    "drop the conversation and the cache", NULL, "очистить диалог и кэш" },
    { "/save",     "write the conversation as JSON", NULL, "сохранить диалог в JSON" },
    { "/sessions", "list saved sessions", NULL, "список сохранённых сессий" },
    { "/resume",   "continue a saved session", NULL, "продолжить сохранённую сессию" },
    { "/model",    "pick a model or reload a path", NULL, "выбрать модель или путь" },
    { "/ctx",      "reload with a different context size", NULL, "другой размер контекста" },
    { "/set",      "change one setting and save it", NULL, "изменить и сохранить настройку" },
    { "/policy",   "show or add tool permission rules", NULL, "правила доступа к инструментам" },
    { "/lang",     "interface language: en or ru", NULL, "язык интерфейса: en или ru" },
    { "/update",   "check for and install a newer release", NULL, "проверить и установить новую версию" },
    { "/n",        "max new tokens", NULL, "макс. новых токенов" },
    { "/temp",     "temperature", NULL, "температура" },
    { "/topk",     "top-k", NULL, "top-k" },
    { "/topp",     "top-p", NULL, "top-p" },
    { "/minp",     "min-p", NULL, "min-p" },
    { "/repeat",   "repetition penalty", NULL, "штраф повторов" },
    { "/repeat-n", "penalty window", NULL, "окно штрафа" },
    { "/seed",     "random seed", NULL, "зерно генерации" },
    { "/think",    "thinking prefix on / off", NULL, "размышления вкл/выкл" },
    { "/greedy",   "greedy decoding on / off", NULL, "жадная выборка вкл/выкл" },
    { "/raw",      "send the line without the chat template", NULL, "без chat-шаблона" },
    { "/stats",    "stats line on / off", NULL, "строка статистики вкл/выкл" },
    { "/sys",      "system prompt", NULL, "системный промпт" },
    { "/exit",     "leave", NULL, "выйти" },
    { "/quit",     "leave", NULL, "выйти" },
};
#define NCMDS ((int)(sizeof g_cmds / sizeof g_cmds[0]))

static CuiCmd g_pal[NCMDS];
static int g_pal_n;
static int g_pal_open;

static int cmd_needs_arg(const char *name) {
    static const char *const a[] = {
        "/mode", "/ctx", "/set", "/n", "/temp", "/topk", "/topp",
        "/minp", "/repeat", "/repeat-n", "/seed", "/think", "/greedy",
        "/raw", "/stats", "/sys", "/lang", NULL
    };
    for (int i = 0; a[i]; i++) if (!strcmp(a[i], name)) return 1;
    return 0;
}

// Rebuild the filtered list. force=1 is the Ctrl+P palette: it stays open and
// filters whatever is typed. Without force the palette follows the input: it
// opens on a leading "/word" and closes as soon as that word ends.
static void pal_refresh(LineEdit *e, int force, int *psel) {
    const char *b = e->buf ? e->buf : "";
    size_t len = e->len;
    int show = 0;
    const char *pat = b;
    size_t plen = 0;

    if (len > 0 && !memchr(b, '\n', len) && !memchr(b, ' ', len)) {
        if (b[0] == '/') { show = 1; pat = b + 1; plen = len - 1; }
        else if (force) { show = 1; pat = b; plen = len; }
    } else if (len == 0 && force) {
        show = 1;
    }

    if (!show) {
        g_pal_n = 0;
        g_pal_open = 0;
        if (ui_on()) cui_clear_palette(g_cui);
        return;
    }
    int n = 0;
    for (int i = 0; i < NCMDS; i++) {
        const char *name = g_cmds[i].name;
        if (name[0] == '/') name++;
        if (plen && strncmp(name, pat, plen)) continue;
        g_pal[n++] = g_cmds[i];
    }
    g_pal_n = n;
    g_pal_open = 1;
    if (*psel >= n) *psel = n ? n - 1 : 0;
    if (*psel < 0) *psel = 0;
    if (ui_on()) cui_set_palette(g_cui, g_pal, n, *psel);
}

// 1 = returned a command to run, 2 = filled the line and needs an argument.
static int pal_exec(LineEdit *e, int sel, char **cmd) {
    // A fully typed command beats the highlighted prefix match: /sessions
    // must not run /session just because that entry sorts first.
    const char *typed = e->buf ? e->buf : "";
    size_t tl = e->len;
    while (tl > 0 && (typed[tl - 1] == ' ' || typed[tl - 1] == '\t')) tl--;
    if (tl > 0 && typed[0] == '/') {
        for (int i = 0; i < NCMDS; i++) {
            if (strlen(g_cmds[i].name) != tl ||
                strncmp(g_cmds[i].name, typed, tl) != 0) continue;
            if (!cmd_needs_arg(g_cmds[i].name)) {
                *cmd = strdup(g_cmds[i].name);
                return *cmd ? 1 : 0;
            }
            line_set(e, g_cmds[i].name);
            le_feed(e, ' ');
            return 2;
        }
    }
    if (sel < 0 || sel >= g_pal_n) return 0;
    const char *name = g_pal[sel].name;
    if (!cmd_needs_arg(name)) {
        *cmd = strdup(name);
        return 1;
    }
    line_set(e, name);
    le_feed(e, ' ');
    return 2;
}

static void cycle_mode(Chat *c) {
    mode_switch(c, (c->mode + 1) % 3);
}

// A terminal has no key-up event; a held key is reported as auto-repeat bytes.
// Push-to-talk therefore keeps recording while Ctrl+G repeats arrive and ends
// the turn after a quiet gap. Before the first repeat (initial repeat delay),
// or for a quick tap, it stops after VOICE_KEY_INITIAL_MS. Once repeats are
// seen the quiet gap follows the observed repeat cadence.
#define VOICE_KEY_INITIAL_MS  1200.0
#define VOICE_KEY_QUIET_MIN   200.0
static double g_voice_last_key_ms;
static double g_voice_repeat_gap_ms;
static int g_voice_have_repeat;

// Polled by the recorder while the microphone is live. Only Ctrl+G bytes are
// consumed; any other typed-ahead input stays untouched for the line editor.
static int voice_stop_poll(void *ctx) {
    (void)ctx;
    if (!g_raw_on) return 0;
    double now = now_ms();
    for (;;) {
        if (g_in_i >= g_in_n) {
            struct pollfd p = { STDIN_FILENO, POLLIN, 0 };
            int pr = poll(&p, 1, 0);
            if (pr <= 0 || !(p.revents & POLLIN)) break;
            g_in_i = g_in_n = 0;
            ssize_t n = read(STDIN_FILENO, g_in, sizeof g_in);
            if (n <= 0) break;
            g_in_n = (size_t)n;
        }
        if (g_in[g_in_i] != 0x07) break;
        g_in_i++;
        double gap = now - g_voice_last_key_ms;
        if (gap > 1.0) {
            if (!g_voice_have_repeat || gap < g_voice_repeat_gap_ms) {
                g_voice_repeat_gap_ms = gap;
                g_voice_have_repeat = 1;
            }
        }
        g_voice_last_key_ms = now;
    }
    if (g_intr) return 1;
    double quiet = g_voice_have_repeat
        ? g_voice_repeat_gap_ms * 2.5 + 60.0
        : VOICE_KEY_INITIAL_MS;
    if (quiet < VOICE_KEY_QUIET_MIN) quiet = VOICE_KEY_QUIET_MIN;
    if (quiet > 2000.0) quiet = 2000.0;
    now = now_ms();
    return now - g_voice_last_key_ms >= quiet;
}

static char *read_message_tty(Chat *c, const char *prompt) {
    (void)prompt;
    LineEdit e;
    le_init(&e);
    int pal = 0, psel = 0;
    int dict_parts = 0;      // Ctrl+G insertions in the current input line
    double last_ctrl_g = -1e9;
    if (ui_on()) {
        cui_set_input(g_cui, "", 0, 0);
        cui_clear_palette(g_cui);
    }
    for (;;) {
        unsigned char ch;
        int r = read_key(&ch);

        if (r == KEY_MOUSE) {
            if (g_mouse_b & 64) {
                cui_hit(g_cui, g_mouse_x, g_mouse_y, g_mouse_b,
                        g_mouse_release, NULL);
                history_after_scroll(c, (g_mouse_b & 3) == 0 ? -1 : 1);
                continue;
            }
            if (mouse_drag_event()) continue;
            int item = -1;
            CuiHit hit = cui_hit(g_cui, g_mouse_x, g_mouse_y, g_mouse_b,
                                 g_mouse_release, &item);
            if ((g_mouse_b & 3) == 0 && ui_on() &&
                (hit == CUI_HIT_VIEW || hit == CUI_HIT_CARD)) {
                g_mouse_drag = 1;
                g_mouse_drag_x = g_mouse_x;
                g_mouse_drag_y = g_mouse_y;
                g_mouse_drag_hit = hit;
                g_mouse_drag_item = item;
                cui_select_begin(g_cui, g_mouse_x, g_mouse_y);
                continue;
            }
            if (hit == CUI_HIT_SETTINGS) {
                if (ui_on()) cui_select_clear(g_cui);
                open_settings(c);
            } else if (hit == CUI_HIT_UPDATE) {
                update_command(c, 0, 1);
            } else if (hit == CUI_HIT_CARD) {
                if (item >= 0) cui_toggle_card(g_cui, item);
            } else if (hit == CUI_HIT_JUMP) {
                cui_jump_latest(g_cui);
            } else if (hit == CUI_HIT_SHELL) {
                if (ui_on()) cui_select_clear(g_cui);
                cui_panel_toggle(g_cui, -1);
            } else if (hit == CUI_HIT_PANEL_TAB) {
                cui_panel_tab(g_cui, item);
            } else if (hit == CUI_HIT_PANEL_ROW) {
                if (item >= 0) cui_toggle_card(g_cui, item);
                cui_panel_toggle(g_cui, 0);
                cui_jump_latest(g_cui);
            } else if (hit == CUI_HIT_PALETTE) {
                char *cmd = NULL;
                psel = item;
                int a = pal_exec(&e, psel, &cmd);
                if (a == 1) {
                    if (ui_on()) cui_clear_palette(g_cui);
                    le_free(&e);
                    return cmd;
                }
                pal = 0;
                if (ui_on()) cui_clear_palette(g_cui);
            } else if (hit == CUI_HIT_INPUT) {
                size_t vc = item > 0 ? (size_t)item : 0;
                e.pos = pos_for_visual(e.buf ? e.buf : "", e.len, vc);
            }
            if (ui_on()) cui_set_input(g_cui, e.buf ? e.buf : "", e.len, e.pos);
            continue;
        }
        if (r == 1 && ch == 0x02) {          // Ctrl+B: shell/commands panel
            if (ui_on()) cui_panel_toggle(g_cui, -1);
            continue;
        }
        if (ui_on() && cui_panel_on(g_cui) && r == 1) {
            if (ch == '\t') { cui_panel_key(g_cui, CUI_PK_TAB); continue; }
            if (ch == '\r' || ch == '\n') { cui_panel_key(g_cui, CUI_PK_ENTER); continue; }
            if (ch == 0x1b) {
                unsigned char k2 = 0, k3 = 0;
                if (key_timeout(&k2, 25) == 1 && k2 == '[' &&
                    key_timeout(&k3, 25) == 1) {
                    if (k3 == 'A') { cui_panel_key(g_cui, CUI_PK_UP); continue; }
                    if (k3 == 'B') { cui_panel_key(g_cui, CUI_PK_DOWN); continue; }
                    if (k3 == 'C') { cui_panel_key(g_cui, CUI_PK_TAB); continue; }
                    if (k3 == 'D') { cui_panel_key(g_cui, CUI_PK_BACKTAB); continue; }
                }
                cui_panel_key(g_cui, CUI_PK_ESC);
                continue;
            }
        }
        if (ui_on() && cui_panel_on(g_cui) && r == KEY_SHIFT_TAB) {
            cui_panel_key(g_cui, CUI_PK_BACKTAB);
            continue;
        }
        if (r == KEY_SHIFT_TAB) {
            cycle_mode(c);
            pal = 0;
            if (ui_on()) cui_clear_palette(g_cui);
            continue;
        }
        if (r == KEY_CTRL_P) {
            pal = !pal;
            psel = 0;
            if (pal) pal_refresh(&e, 1, &psel);
            else if (ui_on()) cui_clear_palette(g_cui);
            continue;
        }
        if (r == KEY_PGUP || r == KEY_PGDN) {
            int dir = r == KEY_PGUP ? -1 : 1;
            if (ui_on()) {
                cui_page(g_cui, dir);
                history_after_scroll(c, dir);
            }
            continue;
        }
        if (r == -2) {                       // Ctrl-C while editing: drop line
            g_intr = 0;
            le_clear(&e);
            le_reset(&e);
            pal = 0;
            dict_parts = 0;
            if (ui_on()) {
                cui_clear_palette(g_cui);
                cui_set_input(g_cui, "", 0, 0);
            } else {
                fputs("^C\n", stdout);
            }
            continue;
        }
        if (r <= 0) { le_free(&e); return NULL; }

        if (ch == 0x0f) {                    // Ctrl+O: toggle mouse capture silently
            c->cfg.mouse = !c->cfg.mouse;
            mouse_set(c->cfg.mouse);
            continue;
        }

        if (ch == 0x07) {                    // Ctrl+G: hold-to-talk
            double t = now_ms();
            if (t - last_ctrl_g < VOICE_KEY_QUIET_MIN) {
                last_ctrl_g = t;             // bounce after a stop: swallow
                continue;
            }
            last_ctrl_g = t;
            // Hold-to-talk records until the key is released (inferred from
            // the end of terminal auto-repeat), with a generous ceiling.
            int max_ms = 60000;
            if (ui_on())
                cui_set_hint(g_cui, trc("release Ctrl+G to stop",
                                        "отпустите Ctrl+G — стоп"));
            g_voice_last_key_ms = t;
            g_voice_repeat_gap_ms = 0.0;
            g_voice_have_repeat = 0;
            void *vp = chat_voice_preview_begin(&e, ui_on() ? g_cui : NULL);
            char *spoken = chat_voice_record_stream(max_ms, &c->cfg,
                                                    voice_stop_poll, NULL,
                                                    chat_voice_preview_show, vp);
            chat_voice_preview_end(vp);
            last_ctrl_g = now_ms();
            int got_text = spoken != NULL;
            if (spoken) {
                for (const char *p = spoken; *p; p++)
                    le_feed(&e, (unsigned char)(*p == '\n' ? ' ' : *p));
                free(spoken);
                dict_parts++;
            }
            if (ui_on()) {
                cui_set_hint(g_cui, NULL);
                cui_set_input(g_cui, e.buf ? e.buf : "", e.len, e.pos);
            }
            if (got_text) {
                // Holding the line in agent/plan keeps a long request whole:
                // Enter is the only thing that sends it, and the status line
                // says how to add the next phrase.
                int hold = c->cfg.dict_hold;
                if (hold < 0) hold = c->mode != MODE_CHAT;
                if (hold)
                    chat_log(trc("[dictation: part %d, Enter sends, Ctrl+G adds more]\n",
                                 "[диктовка: часть %d, Enter — отправить, "
                                 "Ctrl+G — ещё]\n"), dict_parts);
            }
            continue;
        }

        if (ch == 0x14) {                    // Ctrl+T: speak the last answer
            speak_last(c);
            continue;
        }

        // Arrows move the palette selection; Esc closes it.
        if (pal && ch == 0x1b) {
            unsigned char k2 = 0, k3 = 0;
            if (key_timeout(&k2, 25) == 1 && k2 == '[' && key_timeout(&k3, 25) == 1) {
                if (k3 == 'A' && psel > 0) psel--;
                else if (k3 == 'B' && psel + 1 < g_pal_n) psel++;
                pal_refresh(&e, 1, &psel);
                continue;
            }
            pal = 0;
            if (ui_on()) cui_clear_palette(g_cui);
            continue;
        }

        if (pal) {
            if (ch == '\r' || ch == '\n') {
                char *cmd = NULL;
                int a = pal_exec(&e, psel, &cmd);
                if (a == 1) {
                    if (ui_on()) cui_clear_palette(g_cui);
                    le_free(&e);
                    return cmd;
                }
                pal = 0;
                if (ui_on()) {
                    cui_clear_palette(g_cui);
                    cui_set_input(g_cui, e.buf ? e.buf : "", e.len, e.pos);
                }
                continue;
            }
            if (ch == '\t') {
                if (psel >= 0 && psel < g_pal_n) line_set(&e, g_pal[psel].name);
                pal = 0;
                if (ui_on()) {
                    cui_clear_palette(g_cui);
                    cui_set_input(g_cui, e.buf ? e.buf : "", e.len, e.pos);
                }
                continue;
            }
        }

        if (le_feed(&e, ch)) {
            if (e.submit) {
                char *line = le_take_line(&e);
                if (ui_on()) {
                    cui_clear_palette(g_cui);
                    cui_set_input(g_cui, "", 0, 0);
                } else {
                    fputc('\n', stdout);
                }
                le_free(&e);
                return line;
            }
            if (e.eof) { le_free(&e); return NULL; }
            if (e.cancel) {
                le_clear(&e);
                le_reset(&e);
                pal = 0;
                dict_parts = 0;
                if (ui_on()) {
                    cui_clear_palette(g_cui);
                    cui_set_input(g_cui, "", 0, 0);
                } else {
                    fputs("^C\n", stdout);
                }
                continue;
            }
        }
        if (e.clear) {
            e.clear = 0;
            if (ui_on()) cui_clear(g_cui);
            else fputs("\x1b[2J\x1b[H", stdout);
        }
        if (ui_on()) {
            cui_set_input(g_cui, e.buf ? e.buf : "", e.len, e.pos);
            pal_refresh(&e, pal, &psel);
            pal = g_pal_open;
        }
    }
}

// ---- settings panel --------------------------------------------------------
// A floating list drawn over the bottom rows (the transcript above stays
// visible). Written in the same spirit as the command palette: arrows move,
// Enter toggles, the wheel changes the selected value, clicks select a row.

typedef struct {
    const char *key;
    const char *label;
    const char *label_ru;
    int kind;                    // 0 mode, 1 float, 2 int, 3 bool, 4 model, 5 lang, 6 asr model
    float fmin, fmax, fstep;
    int imin, imax, istep;
} SRow;

// Recognisers offered by the settings panel. All but the last are GigaAM-v4
// exports from onnx-asr; `t-tech/t-one` is a smaller CPU model, Vosk is the
// tiny fallback. `chat --asr-list` shows download state for every name.
static const char *g_asr_models[] = {
    "gigaam-v4-e2e-ctc",
    "gigaam-v4-e2e-rnnt",
    "gigaam-v4-ctc",
    "gigaam-multilingual-ctc",
    "t-tech/t-one",
    "alphacep/vosk-model-small-ru",
};
#define ASR_MODEL_N ((int)(sizeof g_asr_models / sizeof g_asr_models[0]))

static const SRow g_srows[] = {
    { "mode",        "mode",                 "режим",             0, 0, 0, 0, 0, 0, 0 },
    { "model",       "model",                "модель",            4, 0, 0, 0, 0, 0, 0 },
    { "ctx",         "context size",         "размер контекста",  2, 0, 0, 0, 512, 131072, 1024 },
    { "lang",        "language",             "язык",              5, 0, 0, 0, 0, 0, 0 },
    { "asr_model",   "voice model",          "модель распознавания", 6, 0, 0, 0, 0, 0, 0 },
    { "asr_auto_pull", "download voice model on use", "скачивать модель речи", 3, 0, 0, 0, 0, 0, 0 },
    { "speak",       "speak replies",        "озвучка ответов",   3, 0, 0, 0, 0, 0, 0 },
    { "speak_auto",  "auto-speak replies",   "озвучивать автоматически", 3, 0, 0, 0, 0, 0, 0 },
    { "place",       "device layout",        "раскладка",         7, 0, 0, 0, 0, 0, 0 },
    { "temp",        "temperature",          "температура",       1, 0.0f, 2.0f, 0.05f, 0, 0, 0 },
    { "top_k",       "top_k",                "top_k",             2, 0, 0, 0, 0, 1000, 1 },
    { "top_p",       "top_p",                "top_p",             1, 0.0f, 1.0f, 0.05f, 0, 0, 0 },
    { "min_p",       "min_p",                "min_p",             1, 0.0f, 1.0f, 0.01f, 0, 0, 0 },
    { "repeat",      "repeat penalty",       "штраф повторов",    1, 0.0f, 4.0f, 0.01f, 0, 0, 0 },
    { "repeat_last", "repeat last N",        "окно повторов",     2, 0, 0, 0, 0, 4096, 8 },
    { "n_predict",   "max new tokens",       "макс. новых токенов",2, 0, 0, 0, 0, 32768, 16 },
    { "think",       "show thinking",        "показ размышлений", 3, 0, 0, 0, 0, 0, 0 },
    { "greedy",      "greedy sampling",      "жадная выборка",    3, 0, 0, 0, 0, 0, 0 },
    { "stats",       "stats line",           "строка статистики", 3, 0, 0, 0, 0, 0, 0 },
    { "allow_tools", "tools without asking", "инструменты без спроса", 3, 0, 0, 0, 0, 0, 0 },
    { "max_steps",   "tool rounds per turn", "раундов инструментов", 2, 0, 0, 0, 0, 1000000, 1 },
    { "compact",     "auto-compact context", "автосжатие контекста", 3, 0, 0, 0, 0, 0, 0 },
    { "compact_pct", "compact at % of ctx",  "сжатие при % контекста", 2, 0, 0, 0, 50, 99, 5 },
    { "mcp",         "MCP tools (stdio/HTTP)", "MCP-инструменты (stdio/HTTP)", 3, 0, 0, 0, 0, 0, 0 },
    { "log",         "session journal",      "журнал сессии",     3, 0, 0, 0, 0, 0, 0 },
    { "mouse",       "mouse",                "мышь",              3, 0, 0, 0, 0, 0, 0 },
    { "update_check","check for updates",    "проверять обновления", 3, 0, 0, 0, 0, 0, 0 },
};

#define SROW_N ((int)(sizeof g_srows / sizeof g_srows[0]))

static float *sfloat(ChatConfig *c, const char *k) {
    if (!strcmp(k, "temp")) return &c->temp;
    if (!strcmp(k, "top_p")) return &c->top_p;
    if (!strcmp(k, "min_p")) return &c->min_p;
    if (!strcmp(k, "repeat")) return &c->repeat_penalty;
    return NULL;
}

static int *sint(ChatConfig *c, const char *k) {
    if (!strcmp(k, "ctx")) return &c->ctx;
    if (!strcmp(k, "top_k")) return &c->top_k;
    if (!strcmp(k, "repeat_last")) return &c->repeat_last;
    if (!strcmp(k, "n_predict")) return &c->n_predict;
    if (!strcmp(k, "max_steps")) return &c->max_steps;
    if (!strcmp(k, "compact_pct")) return &c->compact_pct;
    return NULL;
}

static int *sbool(ChatConfig *c, const char *k) {
    if (!strcmp(k, "think")) return &c->think;
    if (!strcmp(k, "greedy")) return &c->greedy;
    if (!strcmp(k, "stats")) return &c->stats;
    if (!strcmp(k, "allow_tools")) return &c->allow_tools;
    if (!strcmp(k, "compact")) return &c->compact;
    if (!strcmp(k, "mcp")) return &c->mcp;
    if (!strcmp(k, "log")) return &c->log;
    if (!strcmp(k, "mouse")) return &c->mouse;
    if (!strcmp(k, "update_check")) return &c->update_check;
    if (!strcmp(k, "speak")) return &c->speak;
    if (!strcmp(k, "speak_auto")) return &c->speak_auto;
    return NULL;
}

static void srow_text(const ChatConfig *c, int row, char *out, size_t cap) {
    const SRow *r = &g_srows[row];
    if (r->kind == 0) {
        snprintf(out, cap, "%s", c->mode);
    } else if (r->kind == 4) {
        const char *b = strrchr(c->model, '/');
        snprintf(out, cap, "%s", b ? b + 1 : (c->model[0] ? c->model : "not set"));
    } else if (r->kind == 5) {
        snprintf(out, cap, "%s", c->lang[0] ? c->lang : "en");
    } else if (r->kind == 6) {
        snprintf(out, cap, "%s", c->asr_model[0] ? c->asr_model : "gigaam-v4-e2e-ctc");
    } else if (r->kind == 7) {
        snprintf(out, cap, "%s", c->place[0] ? c->place : "auto");
    } else if (r->kind == 1) {
        float *p = sfloat((ChatConfig *)c, r->key);
        snprintf(out, cap, "%.2f", p ? *p : 0.0f);
    } else if (r->kind == 2) {
        int *p = sint((ChatConfig *)c, r->key);
        if (!strcmp(r->key, "n_predict") && p && *p == 0) snprintf(out, cap, "unlimited");
        else snprintf(out, cap, "%d", p ? *p : 0);
    } else {
        int *p = sbool((ChatConfig *)c, r->key);
        snprintf(out, cap, "%s", p && *p ? "on" : "off");
    }
}

static int cycle_model_path(Chat *chat, const char *cur, int dir,
                            char *out, size_t cap);

static void srow_step(ChatConfig *c, Chat *chat, int row, int dir) {
    const SRow *r = &g_srows[row];
    if (r->kind == 0) {
        const char *order[3] = { "chat", "agent", "plan" };
        int at = 0;
        for (int i = 0; i < 3; i++) if (!strcmp(c->mode, order[i])) at = i;
        at = (at + dir + 3) % 3;
        snprintf(c->mode, sizeof c->mode, "%s", order[at]);
    } else if (r->kind == 4) {
        char next[1024];
        if (cycle_model_path(chat, c->model, dir, next, sizeof next))
            snprintf(c->model, sizeof c->model, "%s", next);
    } else if (r->kind == 5) {
        snprintf(c->lang, sizeof c->lang, "%s",
                 !strcmp(c->lang, "ru") ? "en" : "ru");
        // The panel itself is drawn from stdout and uses g_lang_ru for its
        // labels, so switch that immediately; the chat chrome follows on close.
        g_lang_ru = !strcmp(c->lang, "ru");
    } else if (r->kind == 6) {
        int at = -1;
        for (int i = 0; i < ASR_MODEL_N; i++)
            if (!strcmp(c->asr_model, g_asr_models[i])) at = i;
        at = (at + dir + ASR_MODEL_N) % ASR_MODEL_N;
        snprintf(c->asr_model, sizeof c->asr_model, "%s", g_asr_models[at]);
    } else if (r->kind == 7) {
        static const char *places[] = {
            "auto", "voice_gpu", "voice_cpu", "llm_cpu", "sequential"
        };
        int n = (int)(sizeof places / sizeof places[0]), at = 0;
        for (int i = 0; i < n; i++)
            if (!strcmp(c->place, places[i])) at = i;
        at = (at + dir + n) % n;
        snprintf(c->place, sizeof c->place, "%s", places[at]);
    } else if (r->kind == 1) {
        float *p = sfloat(c, r->key);
        if (!p) return;
        *p += (float)dir * r->fstep;
        if (*p < r->fmin) *p = r->fmin;
        if (*p > r->fmax) *p = r->fmax;
    } else if (r->kind == 2) {
        int *p = sint(c, r->key);
        if (!p) return;
        *p += dir * r->istep;
        if (*p < r->imin) *p = r->imin;
        if (*p > r->imax) *p = r->imax;
    }
}

static void srow_toggle(ChatConfig *c, Chat *chat, int row) {
    const SRow *r = &g_srows[row];
    if (r->kind == 0 || r->kind == 5) srow_step(c, chat, row, 1);
    else if (r->kind == 4) srow_step(c, chat, row, 1);
    else if (r->kind == 6 || r->kind == 7) srow_step(c, chat, row, 1);
    else if (r->kind == 3) {
        int *p = sbool(c, r->key);
        if (p) *p = !*p;
    }
}

static int panel_height(void) { return SROW_N + 5; }

// Labels may be Cyrillic; %-Ns pads by bytes, so pad by display columns first.
static int utf8_cols(const char *s) {
    int n = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        if ((*p & 0xC0) != 0x80) n++;
    return n;
}

static void panel_draw(const ChatConfig *c, int sel, const char *path,
                       const char *status) {
    int rows = term_rows();
    int h = panel_height();
    int top = rows - h + 1;
    if (top < 1) top = 1;
    fprintf(stdout, "\x1b[?25l");
    for (int i = 0; i < h; i++) {
        fprintf(stdout, "\x1b[%d;1H\x1b[K", top + i);
        if (i == 0) {
            fprintf(stdout, " %s  \x1b[2m%s\x1b[0m",
                    trc("Settings", "Настройки"), path);
        } else if (i == 1 || i == 2 + SROW_N) {
            fprintf(stdout, "\x1b[2m");
            for (int k = 0; k < term_width() - 1; k++) putchar('-');
            fprintf(stdout, "\x1b[0m");
        } else if (i >= 2 && i < 2 + SROW_N) {
            int row = i - 2;
            char val[64];
            srow_text(c, row, val, sizeof val);
            const char *label = g_lang_ru && g_srows[row].label_ru
                                ? g_srows[row].label_ru : g_srows[row].label;
            if (row == sel) fprintf(stdout, "\x1b[7m > ");
            else fprintf(stdout, "   ");
            fprintf(stdout, "%-*s %-16s",
                    (int)(strlen(label) + 24 - utf8_cols(label)), label, val);
            if (row == sel) fprintf(stdout, "\x1b[0m");
        } else if (i == 3 + SROW_N) {
            fprintf(stdout, "\x1b[2m %s\x1b[0m",
                    trc("arrows: move/change   enter: toggle   s: save   esc: close (saves)",
                        "стрелки: выбор/изменение   enter: переключить   s: сохранить   "
                        "esc: закрыть (сохраняет)"));
        } else {
            fprintf(stdout, "\x1b[2m %s\x1b[0m", status);
        }
    }
    fflush(stdout);
}

// Short follow-up read for escape sequences; a lone Esc must not block.
static int key_timeout(unsigned char *c, int ms) {
    if (g_in_i < g_in_n) { *c = g_in[g_in_i++]; return 1; }
    struct pollfd p = { STDIN_FILENO, POLLIN, 0 };
    int pr = poll(&p, 1, ms);
    if (pr <= 0) return pr;
    return read_key(c);
}

static int gen_esc_poll(Chat *c) {
    if (!g_raw_on) return 0;
    for (;;) {
        unsigned char ch = 0;
        int r = key_timeout(&ch, 0);
        if (r <= 0) break;
        if (r == KEY_MOUSE || r == KEY_PGUP || r == KEY_PGDN) {
            // Scrolling and drag-copy stay live while tokens stream: wheel,
            // PgUp/PgDn and selection update the viewport without cancelling.
            if (ui_on()) {
                if (r == KEY_PGUP) {
                    cui_page(g_cui, -1);
                    history_after_scroll(c, -1);
                } else if (r == KEY_PGDN) {
                    cui_page(g_cui, +1);
                    history_after_scroll(c, +1);
                } else if (g_mouse_b & 64) {
                    int dir = (g_mouse_b & 3) == 0 ? -1 : 1;
                    cui_scroll(g_cui, dir * 3);
                    history_after_scroll(c, dir);
                } else if (!mouse_drag_event()) {
                    int item = -1;
                    CuiHit hit = cui_hit(g_cui, g_mouse_x, g_mouse_y,
                                         g_mouse_b, g_mouse_release, &item);
                    if ((g_mouse_b & 3) == 0 &&
                        (hit == CUI_HIT_VIEW || hit == CUI_HIT_CARD)) {
                        g_mouse_drag = 1;
                        g_mouse_drag_x = g_mouse_x;
                        g_mouse_drag_y = g_mouse_y;
                        g_mouse_drag_hit = hit;
                        g_mouse_drag_item = item;
                        cui_select_begin(g_cui, g_mouse_x, g_mouse_y);
                    } else if (hit == CUI_HIT_CARD && item >= 0) {
                        cui_toggle_card(g_cui, item);
                    }
                }
            }
            continue;
        }
        if (r != 1) continue;              // decoded arrow key: drop it
        if (ch != 0x1b) {
            // Typed-ahead text belongs to the next prompt; put it back.
            if (g_in_i > 0) g_in_i--;
            break;
        }
        long long now = (long long)now_ms();
        if (g_esc_armed_ms > 0 && now - g_esc_armed_ms <= 1500.0) {
            g_esc_armed_ms = 0;
            g_intr = 1;
            return 1;
        }
        g_esc_armed_ms = now;
        chat_log("[%s]\n", trc("Esc again to stop", "ещё раз Esc — остановить"));
    }
    return 0;
}

// ---- model picker ---------------------------------------------------------
// The chat window has its own model list: `kepler chat` with no model opens
// it before loading anything, and `/model` opens it over the transcript.

#define MAX_PICK_MODELS 128

typedef struct {
    char name[256];
    char path[1024];
    char note[160];
    unsigned long long size;
} PickModel;

static PickModel g_pick[MAX_PICK_MODELS];
static CuiCmd g_pick_cmd[MAX_PICK_MODELS];
static char g_pick_detail[MAX_PICK_MODELS][640];
static int g_pick_n;

static int cmp_pick(const void *a, const void *b) {
    return strcmp(((const PickModel *)a)->name, ((const PickModel *)b)->name);
}

// Fill g_pick from `dir`; keep a current model that lives outside the model
// directory available at the top of the list.
static int pick_scan(const char *dir, const char *current) {
    g_pick_n = 0;
    if (dir && *dir) {
        DIR *d = opendir(dir);
        if (d) {
            struct dirent *e;
            while ((e = readdir(d)) && g_pick_n < MAX_PICK_MODELS) {
                size_t n = strlen(e->d_name);
                if (n < 6 || strcmp(e->d_name + n - 5, ".gguf")) continue;
                PickModel *m = &g_pick[g_pick_n];
                memset(m, 0, sizeof *m);
                snprintf(m->name, sizeof m->name, "%s", e->d_name);
                m->name[n - 5] = 0;
                snprintf(m->path, sizeof m->path, "%s/%s", dir, e->d_name);
                struct stat st;
                m->size = stat(m->path, &st) == 0 ? (unsigned long long)st.st_size : 0;
                g_pick_n++;
            }
            closedir(d);
        }
    }
    qsort(g_pick, (size_t)g_pick_n, sizeof g_pick[0], cmp_pick);
    // Engines on this machine appear next to the local files. They are
    // discovered by probing the usual llama.cpp ports, so a running server is
    // usable without a flag; the list is capped and unreachable ports cost
    // only a failed connect.
    {
        RemoteInfo ri[16];
        int nr = remote_scan(ri, 16);
        for (int i = 0; i < nr && g_pick_n < MAX_PICK_MODELS; i++) {
            PickModel *m = &g_pick[g_pick_n++];
            memset(m, 0, sizeof *m);
            const char *b = strrchr(ri[i].model, '/');
            b = b ? b + 1 : ri[i].model;
            size_t bn = strlen(b);
            if (bn > 5 && !strcmp(b + bn - 5, ".gguf")) bn -= 5;
            if (bn) snprintf(m->name, sizeof m->name, "%.*s", (int)bn, b);
            else snprintf(m->name, sizeof m->name, "llama.cpp engine");
            snprintf(m->path, sizeof m->path, "%s", ri[i].url);
            // Drop the scheme so the note names the endpoint, not the URL form.
            const char *hostport = strstr(ri[i].url, "://");
            hostport = hostport ? hostport + 3 : ri[i].url;
            snprintf(m->note, sizeof m->note, "%s \xc2\xb7 ctx %d",
                     hostport, ri[i].ctx);
        }
    }
    if (current && *current) {
        int found = 0;
        for (int i = 0; i < g_pick_n; i++)
            if (!strcmp(g_pick[i].path, current)) { found = 1; break; }
        if (!found && g_pick_n < MAX_PICK_MODELS) {
            memmove(&g_pick[1], &g_pick[0], sizeof g_pick[0] * (size_t)g_pick_n);
            memset(&g_pick[0], 0, sizeof g_pick[0]);
            snprintf(g_pick[0].path, sizeof g_pick[0].path, "%s", current);
            int cur_engine = !strncmp(current, "llama://", 8) ||
                             !strncmp(current, "http://", 7) ||
                             !strncmp(current, "https://", 8);
            if (cur_engine) {
                snprintf(g_pick[0].name, sizeof g_pick[0].name, "%s", current);
            } else {
                const char *b = strrchr(current, '/');
                snprintf(g_pick[0].name, sizeof g_pick[0].name, "%s", b ? b + 1 : current);
                char *dot = strrchr(g_pick[0].name, '.');
                if (dot && dot != g_pick[0].name) *dot = 0;
            }
            struct stat st;
            g_pick[0].size = stat(current, &st) == 0 ? (unsigned long long)st.st_size : 0;
            g_pick_n++;
        }
    }
    for (int i = 0; i < g_pick_n; i++) {
        const PickModel *m = &g_pick[i];
        g_pick_cmd[i].name = m->name;
        g_pick_cmd[i].desc = NULL;
        if (m->note[0])
            snprintf(g_pick_detail[i], sizeof g_pick_detail[i], "%s \xc2\xb7 %s",
                     m->path, m->note);
        else
            snprintf(g_pick_detail[i], sizeof g_pick_detail[i], "%s \xc2\xb7 %.1f GB",
                     m->path, m->size / 1000000000.0);
        g_pick_cmd[i].detail = g_pick_detail[i];
    }
    return g_pick_n;
}

// 1 = chose a model, 0 = cancelled. Assumes raw mode is on.
static int pick_menu(int allow_mouse, char *out, size_t cap) {
    if (!g_cui || g_pick_n < 1) return 0;
    int sel = 0;
    if (allow_mouse) mouse_set(1);
    cui_set_menu(g_cui, trc("Select model", "Выбор модели"), g_pick_cmd, g_pick_n, sel);
    for (;;) {
        unsigned char k = 0;
        int r = read_key(&k);
        if (r == KEY_MOUSE) {
            if (g_mouse_b & 64) {           // wheel moves the selection
                int d = (g_mouse_b & 3) == 0 ? -1 : 1;
                int ns = sel + d;
                if (ns >= 0 && ns < g_pick_n) sel = ns;
                cui_set_menu(g_cui, trc("Select model", "Выбор модели"), g_pick_cmd, g_pick_n, sel);
            } else if (!g_mouse_release && (g_mouse_b & 3) == 0) {
                int item = -1;
                CuiHit hit = cui_hit(g_cui, g_mouse_x, g_mouse_y, g_mouse_b,
                                     g_mouse_release, &item);
                if (hit == CUI_HIT_PALETTE && item >= 0 && item < g_pick_n) {
                    sel = item;
                    snprintf(out, cap, "%s", g_pick[sel].path);
                    cui_clear_palette(g_cui);
                    if (allow_mouse) mouse_set(0);
                    return 1;
                }
            }
            continue;
        }
        if (r == -2) break;
        if (r <= 0) break;
        if (k == 0x1b) {
            unsigned char k2 = 0, k3 = 0;
            if (key_timeout(&k2, 25) == 1 && k2 == '[' &&
                key_timeout(&k3, 25) == 1) {
                if (k3 == 'A') sel = sel > 0 ? sel - 1 : sel;
                else if (k3 == 'B') sel = sel + 1 < g_pick_n ? sel + 1 : sel;
                else if (k3 == 'H') sel = 0;
                else if (k3 == 'F') sel = g_pick_n - 1;
                cui_set_menu(g_cui, trc("Select model", "Выбор модели"), g_pick_cmd, g_pick_n, sel);
                continue;
            }
            break;                          // lone Esc cancels
        }
        if (k == '\r' || k == '\n' || k == ' ') {
            snprintf(out, cap, "%s", g_pick[sel].path);
            cui_clear_palette(g_cui);
            if (allow_mouse) mouse_set(0);
            return 1;
        }
        if (k == 'q' || k == 'Q' || k == 3) break;
        if (k == 'j') sel = sel + 1 < g_pick_n ? sel + 1 : sel;
        else if (k == 'k') sel = sel > 0 ? sel - 1 : sel;
        else if (k == 'g') sel = 0;
        else if (k == 'G') sel = g_pick_n - 1;
        else continue;
        cui_set_menu(g_cui, trc("Select model", "Выбор модели"), g_pick_cmd, g_pick_n, sel);
    }
    cui_clear_palette(g_cui);
    if (allow_mouse) mouse_set(0);
    return 0;
}

static int model_picker(Chat *c, char *out, size_t cap) {
    int n = pick_scan(c->model_dir, c->model);
    if (n < 1) {
        chat_log("[no *.gguf in %s; use `kepler pull` or /model PATH]\n",
               c->model_dir[0] ? c->model_dir : "~/models");
        return 0;
    }
    if (!ui_on() || !g_raw_on) {
        chat_log("[models in %s]\n", c->model_dir[0] ? c->model_dir : "~/models");
        for (int i = 0; i < n; i++) {
            if (g_pick[i].note[0])
                chat_log("  %2d) %s  (%s)\n", i + 1, g_pick[i].name, g_pick[i].note);
            else
                chat_log("  %2d) %s\n", i + 1, g_pick[i].name);
        }
        chat_log("[use /model PATH to choose one]\n");
        return 0;
    }
    int ok = pick_menu(c->cfg.mouse, out, cap);
    mouse_set(c->cfg.mouse);
    return ok;
}

static int model_picker_startup(const char *dir, const char *current,
                                char *out, size_t cap) {
    int n = pick_scan(dir, current);
    if (n < 1) {
        fprintf(stderr, "chat: no model selected and no *.gguf in %s\n"
                        "      run `kepler pull qwen3.5-0.8b` or pass -m PATH\n",
                dir && *dir ? dir : "~/models");
        return 0;
    }
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) return 0;
    term_raw();
    atexit(term_restore);
    g_cui = cui_new();
    if (!g_cui ||
        !cui_start(g_cui, KEPLER_VERSION, trc("select a model", "выбор модели"), "cpu", "chat", 0)) {
        if (g_cui) { cui_free(g_cui); g_cui = NULL; }
        term_restore();
        return 0;
    }
    cui_set_lang(g_cui, g_lang_ru ? "ru" : "en");
    int ok = pick_menu(0, out, cap);
    term_restore();
    if (g_cui) { cui_free(g_cui); g_cui = NULL; }
    return ok;
}

// Cycle through the same *.gguf list the /model picker uses. The settings
// panel draws with plain stdout, so opening the picker's full-screen UI from
// inside it would fight for the terminal; cycling inline stays predictable.
static int cycle_model_path(Chat *chat, const char *cur, int dir,
                            char *out, size_t cap) {
    if (!chat || !chat->model_dir[0]) return 0;
    int n = pick_scan(chat->model_dir, cur);
    if (n < 1) return 0;
    int at = 0;
    for (int i = 0; i < n; i++)
        if (same_model(g_pick[i].path, cur)) { at = i; break; }
    at = (at + dir + n) % n;
    snprintf(out, cap, "%s", g_pick[at].path);
    return 1;
}

// Returns 1 when a value changed. `saved` tells whether 's' wrote the file.
static int settings_panel(ChatConfig *c, Chat *chat, int *saved) {
    if (!g_raw_on) return 0;
    int rows = term_rows();
    if (rows < panel_height() + 2) {
        fprintf(stdout, "[%s]\n", trc(
               "terminal too small for the settings panel; use /settings in a larger window",
               "терминал слишком мал для панели настроек; откройте /settings в окне побольше"));
        return 0;
    }
    char path[1024] = "";
    chatc_user_path(path, sizeof path);
    int sel = 0, changed = 0;
    int panel_lang = g_lang_ru;
    char status[256];
    snprintf(status, sizeof status, "%s", trc(
             "changes apply on close and are saved (s saves now)",
             "изменения применяются при закрытии и сохраняются (s — сразу)"));
    *saved = 0;
    mouse_set(1);

    for (;;) {
        if (panel_lang != g_lang_ru) {
            panel_lang = g_lang_ru;
            snprintf(status, sizeof status, "%s", trc(
                     "changes apply on close and are saved (s saves now)",
                     "изменения применяются при закрытии и сохраняются (s — сразу)"));
        }
        panel_draw(c, sel, path, status);
        unsigned char k;
        int r = read_key(&k);
        if (r == KEY_MOUSE) {
            int top = term_rows() - panel_height() + 1;
            if (g_mouse_b & 64) {
                srow_step(c, chat, sel, (g_mouse_b & 3) == 0 ? 1 : -1);
                changed = 1;
            } else if (!g_mouse_release && (g_mouse_b & 3) == 0) {
                int idx = g_mouse_y - (top + 2);
                if (idx >= 0 && idx < SROW_N) {
                    if (idx == sel) {
                        srow_toggle(c, chat, idx);
                        changed = 1;
                    }
                    else sel = idx;
                }
            }
            continue;
        }
        if (r <= 0) break;
        if (k == 0x1b) {
            unsigned char k2 = 0, k3 = 0;
            if (key_timeout(&k2, 30) == 1 && k2 == '[' && key_timeout(&k3, 30) == 1) {
                if (k3 == 'A' && sel > 0) sel--;
                else if (k3 == 'B' && sel < SROW_N - 1) sel++;
                else if (k3 == 'C') { srow_step(c, chat, sel, 1); changed = 1; }
                else if (k3 == 'D') { srow_step(c, chat, sel, -1); changed = 1; }
                continue;
            }
            break;                       // lone Esc closes
        }
        if (k == 'q' || k == 'Q') break;
        if (k == 's' || k == 'S') {
            if (chatc_save(c) == 0) {
                *saved = 1;
                snprintf(status, sizeof status, "%s %s", trc("saved to", "сохранено в"), path);
            } else {
                snprintf(status, sizeof status, "%s %s", trc("error: could not write",
                                                             "ошибка записи"), path);
            }
            continue;
        }
        if (k == 'j' && sel < SROW_N - 1) { sel++; continue; }
        if (k == 'k' && sel > 0) { sel--; continue; }
        if (k == 'h') { srow_step(c, chat, sel, -1); changed = 1; continue; }
        if (k == 'l') { srow_step(c, chat, sel, 1); changed = 1; continue; }
        if (k == '\t') { sel = (sel + 1) % SROW_N; continue; }
        if (k == '\r' || k == '\n' || k == ' ') {
            srow_toggle(c, chat, sel); changed = 1;
            continue;
        }
    }

    int top = term_rows() - panel_height() + 1;
    fprintf(stdout, "\x1b[?25h");
    for (int i = 0; i < panel_height(); i++) fprintf(stdout, "\x1b[%d;1H\x1b[K", top + i);
    fprintf(stdout, "\x1b[%d;1H", term_rows());
    fflush(stdout);
    return changed;
}

static char *read_message(Chat *c, const char *prompt, int tty) {
    if (tty) return read_message_tty(c, prompt);
    fputs(prompt, stdout);
    fflush(stdout);
    return chat_read_message(stdin);
}

static int tool_index(Chat *c, const char *name) {
    for (int i = 0; i < c->ntools; i++)
        if (!strcmp(c->tools[i].name, name)) return i;
    return -1;
}

// Permission decision: policy rules (chat.conf `policy tool pattern effect`,
// last match wins) override the built-in default (read-only allow, write/exec
// and every MCP tool ask). deny is final even with --auto/--allow-tools; allow
// skips the prompt; ask prompts unless --auto/--allow-tools/always. Without a
// TTY an unresolved ask is denied.
static int approve_tool(Chat *c, int idx, const char *name, const char *args) {
    int danger = !local_tool(name) || agent_tool_needs_approval(name);
    char *res = agent_tool_resource(name, args);
    ToolPolicyEffect def = danger ? TP_ASK : TP_ALLOW;
    ToolPolicyEffect eff = tool_policy_decide(&c->cfg.policy, name, res, def);
    free(res);
    if (eff == TP_DENY) {
        chat_log("  denied: %s is blocked by permission policy\n", name);
        return 0;
    }
    if (eff == TP_ALLOW) return 1;
    if (c->allow_tools || c->auto_approve) return 1;
    if (idx >= 0 && idx < 32 && (c->approved & (1u << idx))) return 1;
    if (!g_raw_on) {
        chat_log("  denied: %s needs approval and there is no TTY (use --allow-tools)\n", name);
        return 0;
    }

    char q[320];
    if (g_lang_ru)
        snprintf(q, sizeof q,
                 "разрешить %s?  [Enter/н/y] да  [т/n] нет  [ф/a] всегда", name);
    else
        snprintf(q, sizeof q,
                 "allow %s?  [Enter/y] yes  [n] no  [a] always", name);
    if (ui_on()) cui_set_ask(g_cui, q);
    else { chat_log("  %s: ", q); fflush(stdout); }
    int ok = 0, always = 0;
    for (;;) {
        unsigned char k = 0;
        int r = read_key(&k);
        if (r <= 0) break;
        unsigned char k2 = 0;
        if (k == 0xD0 || k == 0xD1) {
            if (read_key(&k2) != 1) k2 = 0;
        }
        int yes = (k == 'y' || k == 'Y' || k == '\r' || k == '\n');
        int no = (k == 'n' || k == 'N' || k == 0x1b);
        int always_k = (k == 'a' || k == 'A');
        // Russian layout: y->н/Н (also д/Д), n->т/Т, a->ф/Ф.
        if (k == 0xD0) {
            if (k2 == 0xBD || k2 == 0x9D || k2 == 0xB4 || k2 == 0x94) yes = 1;
            else if (k2 == 0xA2) no = 1;            // U+0422 Т
            else if (k2 == 0xA4) always_k = 1;      // U+0424 Ф
        } else if (k == 0xD1) {
            if (k2 == 0x82) no = 1;                 // U+0442 т
            else if (k2 == 0x84) always_k = 1;      // U+0444 ф
        }
        if (yes) { ok = 1; break; }
        if (always_k) {
            ok = 1;
            always = 1;
            if (idx >= 0 && idx < 32) c->approved |= 1u << idx;
            break;
        }
        if (no) break;
    }
    if (ui_on()) {
        cui_set_ask(g_cui, NULL);
        if (ok) cui_note(g_cui, CUI_NOTE, "\xe2\x9c\x93 allowed %s%s", name,
                         always ? " (always)" : "");
        else cui_note(g_cui, CUI_NOTE, "\xe2\x9c\x97 denied %s", name);
    } else {
        chat_log("%s\n", ok ? (always ? "always" : "yes") : "no");
    }
    return ok;
}

// Trivial one-shot file creation (`echo hi > note.txt`, `touch x`) should not
// look like a long-running Shell card in the OpenCode-style UI. Such calls
// still go through run_command and approval; only their presentation is plain.
static int trivial_file_cmd(const char *cmd) {
    if (!cmd) return 0;
    while (*cmd == ' ' || *cmd == '\t') cmd++;
    if (strchr(cmd, ';') || strchr(cmd, '|') || strchr(cmd, '\n') ||
        strstr(cmd, "&&"))
        return 0;
    if (!strncmp(cmd, "echo ", 5) || !strncmp(cmd, "printf ", 7))
        return strchr(cmd, '>') != NULL;
    if (!strncmp(cmd, "touch ", 6)) return strchr(cmd, '>') == NULL;
    if (!strncmp(cmd, "mkdir ", 6)) return 1;
    if (!strncmp(cmd, "cat ", 4)) return strchr(cmd, '>') != NULL;
    return 0;
}

// One user turn. In chat mode output streams as before; agent and plan buffer
// the reply so a tool call can be rendered as a card instead of raw markup.
static void run_turn(Chat *c, const char *line) {
    // A new question interrupts the previous answer's voice: the card is
    // needed for generation, and hearing the old reply over the new one is
    // worse than losing its tail.
    chat_speak_stop();
    history_live(c);
    c->turn_no++;
    tool_guard_reset(c->guard);
    warn_budget(c);
    int ctx = chat_ctx(c), pos = chat_pos(c);
    int compact = c->force_compact;
    if (!compact && c->cfg.compact && !c->raw && ctx > 0 && pos > 0 &&
        pos >= ctx * c->cfg.compact_pct / 100)
        compact = 1;
    c->force_compact = 0;
    char *pre = NULL;
    if (compact && !c->raw && c->n_hist > 0) {
        int after = 0;
        pre = compact_build(c, line, &after);
        if (pre) {
            chat_log("[context compacted: %d -> %d tokens, %d messages in summary]\n",
                     pos, after, c->summary_upto);
            // Compaction replaces the journal's originals with a summary in
            // the live KV, so a KV snapshot can no longer be matched against
            // a /resume rebuilt from the journal tail.
            snapshot_forget(c);
            c->snap_off = 1;
        } else
            chat_log("[context compaction did not fit; using the full prompt]\n");
    }
    if (!pre) pre = make_turn_prompt(c, line, !c->started);
    if (!pre) { chat_log("[prompt too long]\n"); return; }
    hist_push(c, "user", line);
    ui_user_message(line);

    int total_pt = 0, total_gt = 0, ttfb = -1, rounds = 0, final_step = 0;
    double total_pms = 0, total_gms = 0;

    for (;;) {
        ui_thinking_start();
        int pt = 0, gt = 0; double pms = 0, gms = 0, tf = -1;
        char *asst = NULL;
        size_t shown = 0;
        // Agent replies stream too, but hold back tool-call markup so a call
        // turns into a card instead of leaking <tool_call> into the terminal.
        int hold_markup = c->mode != MODE_CHAT && !c->raw;
        c->last_err[0] = 0;
        int grc = c->rem
            ? generate_remote(c, pre, 1, hold_markup, &asst, &shown,
                              &pt, &pms, &gt, &gms, &tf)
            : generate(c, pre, !c->raw, 1, hold_markup, &asst, &shown,
                       &pt, &pms, &gt, &gms, &tf);
        if (grc) {
            int used = chat_pos(c), cap = chat_ctx(c);
            if (c->last_err[0])
                chat_log("[error: %s]\n", c->last_err);
            else if (cap > 0 && used >= cap * 9 / 10)
                chat_log("[error: context full (%d/%d); use /reset]\n", used, cap);
            else if (used > 0 && cap > 0)
                chat_log("[error: generation failed (ctx %d/%d)]\n", used, cap);
            else
                chat_log("[error: generation failed]\n");
            free(asst); free(pre);
            if (ui_on()) cui_break(g_cui);
            print_stats(c, total_pt, total_pms, total_gt, total_gms, ttfb);
            return;
        }
        c->started = 1;
        total_pt += pt; total_gt += gt; total_pms += pms; total_gms += gms;
        if (ttfb < 0) ttfb = tf;
        hist_push(c, "assistant", asst ? asst : "");

        ChatToolCalls tc = {0};
        char *clean = NULL;
        int had_marker = asst && (strstr(asst, "<tool_call>") || strstr(asst, "<function="));
        if (c->mode != MODE_CHAT && !c->raw)
            chat_parse_calls_mode(asst ? asst : "", c->cmode, &tc, &clean);
        else
            clean = strdup(asst ? asst : "");
        free(clean);

        if (!tc.n) {
            if (g_intr) chat_log("[%s]\n", trc("interrupted", "прервано"));
            if (had_marker) {
                // The hold-back path hides everything from the first marker on,
                // so an unfinished call would otherwise look like an empty
                // answer. Show what the model actually produced and why.
                const char *raw = asst ? asst : "";
                size_t total = strlen(raw);
                if (shown < total) raw += shown;
                chat_log("[%s]\n", trc("tool call was not complete (increase /n and retry)",
                                     "вызов инструмента оборван (увеличьте /n и повторите)"));
                chat_log("%.800s\n", raw);
            }
            chat_tool_calls_free(&tc);
            free(asst);
            break;
        }
        free(asst);

        if (final_step || g_intr) {
            if (g_intr) chat_log("[interrupted]\n");
            else chat_log("[tool budget exhausted; not running more calls]\n");
            chat_tool_calls_free(&tc);
            break;
        }

        size_t slots = (size_t)tc.n + 1;
        char **results = calloc(slots, sizeof *results);
        ChatMsg *tmsgs = calloc(slots, sizeof *tmsgs);
        int nres = 0;
        if (!results || !tmsgs) {
            free(results); free(tmsgs); chat_tool_calls_free(&tc);
            chat_log("[out of memory]\n");
            break;
        }
        int loop_stop = 0;
        for (int i = 0; i < tc.n; i++) {
            const char *name = tc.v[i].name ? tc.v[i].name : "";
            const char *args = tc.v[i].args ? tc.v[i].args : "";
            int is_cmd = !strcmp(name, "run_command");
            char *cmdarg = is_cmd ? agent_arg_dup(args, "command") : NULL;
            int trivial = is_cmd && trivial_file_cmd(cmdarg);
            int want_card = is_cmd && ui_on() && !trivial;
            char *sum = agent_tool_summary(name, args);
            int ti = tool_index(c, name);
            char *res = NULL;
            int ok = 0, ran = 0;
            const char *cached = NULL;
            int cached_ok = 0;
            char *gnote = NULL;
            ToolGuardAction ga = tool_guard_begin(c->guard, name, args,
                                                  &cached, &cached_ok, &gnote);
            if (ga == TOOL_GUARD_STOP) {
                loop_stop = 1;
                res = gnote ? gnote : strdup("ERROR: repeated tool call");
                gnote = NULL;
                ui_tool_line("\xe2\x9c\x97 %s (repeated call; stopping)", sum ? sum : name);
            } else if (ga == TOOL_GUARD_REUSE) {
                size_t rn = cached ? strlen(cached) : 0;
                size_t nn = gnote ? strlen(gnote) : 0;
                res = malloc(rn + nn + 1);
                if (res) {
                    if (rn) memcpy(res, cached, rn);
                    if (nn) memcpy(res + rn, gnote, nn);
                    res[rn + nn] = 0;
                }
                ok = cached_ok;
                ui_tool_line("\xe2\x86\xbb %s (cached%s)", sum ? sum : name,
                             ok ? "" : ", failed/denied");
            } else if (ti < 0) {
                // A mode that did not offer the tool must not run it.
                size_t need = strlen(name) + 64;
                res = malloc(need);
                if (res)
                    snprintf(res, need, "ERROR: tool \"%s\" is not available in %s mode.",
                             name, mode_name(c->mode));
                tool_guard_block(c->guard, name, args, res);
                ui_tool_line("\xe2\x9c\x97 %s (unavailable)", sum ? sum : name);
            } else if (!approve_tool(c, ti, name, args)) {
                res = strdup("ERROR: the user denied this tool call.");
                tool_guard_block(c->guard, name, args, res);
                ui_tool_line("\xe2\x9c\x97 %s (denied)", sum ? sum : name);
            } else {
                if (!want_card) ui_tool_line("%s", sum ? sum : name);
                int shell_id = 0;
                if (is_cmd && !trivial && ui_on())
                    shell_id = cui_shell_begin(g_cui, cmdarg ? cmdarg : "");
                if (local_tool(name))
                    ok = agent_tool_run(name, args, &res) == 0;
                else
                    ok = mcp_call(c->mcp, name, args, &res) == 0;
                if (shell_id) cui_shell_end(g_cui, shell_id);
                ran = 1;
            }
            if (!res) res = strdup("ERROR: tool returned no result.");
            if (ga == TOOL_GUARD_RUN && ran) {
                if (!ok && res && strstr(res, "ERROR: refusing to overwrite"))
                    tool_guard_block(c->guard, name, args, res);
                else
                    tool_guard_finish(c->guard, name, args, res, ok);
            }
            free(gnote);
            if (want_card && ran) {
                cui_command_card(g_cui, cmdarg ? cmdarg : "", res ? res : "", ok);
            } else if (ga == TOOL_GUARD_RUN && ran && !want_card) {
                if (ok) {
                    ui_tool_line("\xe2\x9c\x93 ok");
                } else {
                    char one[160];
                    size_t n = 0;
                    const char *e = res ? res : "";
                    while (e[n] && n + 1 < sizeof one && e[n] != '\n') { one[n] = e[n]; n++; }
                    one[n] = 0;
                    ui_tool_line("\xe2\x9c\x97 %s", one[0] ? one : "failed");
                }
            }
            free(cmdarg);
            free(sum);
            results[nres++] = res;
        }
        chat_tool_calls_free(&tc);

        if (loop_stop) {
            for (int i = 0; i < nres; i++) free(results[i]);
            free(results); free(tmsgs);
            chat_log("[agent stopped: repeated tool call with no progress]\n");
            break;
        }

        rounds++;
        int stop_after = g_intr || (c->max_steps > 0 && rounds >= c->max_steps);
        if (stop_after) {
            if (g_intr) {
                chat_log("[interrupted]\n");
            } else {
                const char *note =
                    "[tool budget for this turn is exhausted; answer the user now "
                    "without calling more tools.]";
                char *copy = strdup(note);
                if (copy) results[nres++] = copy;
                final_step = 1;
            }
        }

        // Large tool output must not overflow the window before the next
        // turn's compaction can run: shrink the biggest results to what is
        // left after the assistant call, then record the trimmed text.
        trim_tool_results(c, results, nres);
        for (int i = 0; i < nres; i++) {
            hist_push(c, "tool", results[i]);
            tmsgs[i].role = "tool";
            tmsgs[i].content = results[i];
        }

        free(pre);
        pre = make_tool_prompt(c, tmsgs, nres);
        for (int i = 0; i < nres; i++) free(results[i]);
        free(results); free(tmsgs);
        if (!pre) { chat_log("[tool response too long]\n"); break; }
        if (g_intr) break;
    }

    if (ui_on()) cui_break(g_cui);
    print_stats(c, total_pt, total_pms, total_gt, total_gms, ttfb);
    if (c->cfg.speak && c->cfg.speak_auto && !g_intr && !c->raw) {
        const char *answer = last_answer(c);
        if (answer) chat_speak_play(&c->cfg, answer);
    }
    // Let a later /resume restore this exact prefix instead of re-prefilling
    // the whole tail. Failure is not fatal: prefill remains the fallback.
    snapshot_maybe_save(c);
    free(pre);
    mouse_set(c->cfg.mouse);
}

static void model_short_name(const char *path, char *out, size_t cap) {
    // An engine handle has no filename worth showing: keep host:port whole,
    // otherwise the URL's "//" and the port's dots mangle it into "127.0.0".
    if (path && (!strncmp(path, "llama://", 8) || !strncmp(path, "http://", 7) ||
                 !strncmp(path, "https://", 8))) {
        const char *hp = strstr(path, "://");
        snprintf(out, cap, "%s", hp ? hp + 3 : path);
        return;
    }
    const char *b = path ? strrchr(path, '/') : NULL;
    b = b ? b + 1 : (path && *path ? path : "model");
    snprintf(out, cap, "%s", b);
    char *dot = strrchr(out, '.');
    if (dot && dot != out) *dot = 0;
    char *d1 = strchr(out, '-');
    if (d1) {
        char *d2 = strchr(d1 + 1, '-');
        if (d2) *d2 = 0;
    }
}

static void repl(Chat *c) {
    c->repl = 1;
    history_open(c);
    int tty = term_raw();
    atexit(term_restore);
    if (tty) {
        g_cui = cui_new();
        char mname[128];
        model_short_name(c->model, mname, sizeof mname);
        const char *backend = chat_backend(c);
        if (!g_cui || !cui_start(g_cui, KEPLER_VERSION, mname, backend,
                                 mode_name(c->mode), chat_ctx(c))) {
            g_ui_failed = 1;
            term_restore();
            tty = 0;
        } else {
            cui_set_lang(g_cui, c->cfg.lang);
            cui_set_mcp(g_cui, NULL, 0);
            ui_sync_mcp(c);
            cui_set_context_used(g_cui, chat_pos(c));
            install_sigwinch();
            if (c->cfg.update_check)
                update_check_start(&c->upd, KEPLER_VERSION, update_found_cb, c);
        }
    }
    if (tty) mouse_set(c->cfg.mouse);

    if (!tty) {
        chat_log("kepler-llm chat (%s, ctx %d, mode %s). /help for commands, /exit to quit.\n",
               chat_backend(c), chat_ctx(c), mode_name(c->mode));
    }
    for (;;) {
        if (!tty) chat_log("\n");
        char *line = read_message(c, mode_prompt(c->mode), tty);
        if (!line) {
            if (g_intr) { g_intr = 0; continue; }
            break;
        }
        if (!line[0]) { free(line); continue; }
        if (line[0] == '/') { int ex = handle_cmd(c, line); free(line); if (ex) break; continue; }

        g_intr = 0;
        run_turn(c, line);
        g_intr = 0;
        free(line);
    }
    // Throttled saves leave the newest turns unsnapshotted; a clean exit is
    // the best moment to write the final state. A no-op when nothing changed.
    if (c->log && !c->snap_off && c->turn_no != c->snap_turn) snapshot_save(c);
    update_check_stop(&c->upd);
    term_restore();
    if (g_cui) { cui_free(g_cui); g_cui = NULL; }
}

static char *read_all_stdin(void) {
    char *buf = NULL; size_t n = 0, cap = 0;
    char tmp[4096]; size_t r;
    while ((r = fread(tmp, 1, sizeof tmp, stdin)) > 0) {
        if (n + r + 1 > cap) { cap = (n + r + 1) * 2; buf = realloc(buf, cap); }
        if (!buf) return NULL;
        memcpy(buf + n, tmp, r); n += r;
    }
    if (!buf) { buf = malloc(1); n = 0; }
    if (buf) buf[n] = 0;
    return buf;
}

// One context length: build the index causally and score every generated
// position. `scored` is NULL to score every position (remote/unknown).
static void ngram_probe_ctx(const int *ids, int ntok, int n,
                            const unsigned char *scored) {
    NgramIndex *ix = ngram_new(n, (size_t)1 << 15);
    int *draft = malloc(8 * sizeof *draft);
    if (!ix || !draft) { ngram_free(ix); free(draft); return; }
    int steps = 0, hit = 0, max_acc = 0;
    long long acc = 0;
    for (int i = n; i < ntok; i++) {
        int got = ngram_propose(ix, ids + i - n, 8, draft);
        if (!scored || scored[i]) {
            int a = 0;
            while (a < got && i + a < ntok && draft[a] == ids[i + a] &&
                   (!scored || scored[i + a])) a++;
            if (a > 0) hit++;
            if (a > max_acc) max_acc = a;
            acc += a;
            steps++;
        }
        ngram_add(ix, ids + i - n, ids[i]);
    }
    if (steps >= 32)
        chat_log("[ngram] ctx=%d steps=%d hit=%.1f%% accepted=%.2f max=%d\n",
                 n, steps, 100.0 * hit / steps, (double)acc / steps, max_acc);
    ngram_free(ix);
    free(draft);
}

// KLLM_NGRAM_STATS=1 measures how often an n-gram index, built only from
// tokens before the current position, would have proposed the token the
// model actually produced. That is the acceptance ceiling for a future
// speculative path; it costs one hash lookup per token and never changes the
// generated text. Off by default; "all" tries ctx 2, 4, 6 and 8 in one run.
static void ngram_report(Chat *c) {
    const char *on = getenv("KLLM_NGRAM_STATS");
    if (!on || !*on || *on == '0' || !c->rt || c->rem) return;
    int ntok = 0;
    const int *ids = rt_hist(c->rt, &ntok);
    if (!ids || ntok < 64) return;
    if (!strcmp(on, "all")) {
        for (int n = 2; n <= NGRAM_MAX_CTX; n += 2)
            ngram_probe_ctx(ids, ntok, n, c->gen_flags);
        return;
    }
    int n = 4;
    const char *ne = getenv("KLLM_NGRAM_N");
    if (ne && *ne) {
        int v = atoi(ne);
        if (v >= 2 && v <= NGRAM_MAX_CTX) n = v;
    }
    ngram_probe_ctx(ids, ntok, n, c->gen_flags);
}

static int tok_one(Runtime *rt, const char *s) {
    int id = -1;
    return rt_encode(rt, s, &id, 1) == 1 ? id : -1;
}

// Load the CLIP engine once and verify it matches the runtime vocabulary and
// embedding width. The image is encoded later, at feed time, so the same engine
// serves --image, view_image and screenshot.
static int is_engine_path(const char *model) {
    return model && (!strncmp(model, "llama://", 8) ||
                     !strncmp(model, "http://", 7) ||
                     !strncmp(model, "https://", 8));
}

static int vision_init(Chat *c) {
    if (c->vis) return 0;
    if (!c->mmproj[0]) {
        const char *env = getenv("KEPLER_VISION_MMPROJ");
        const char *explicit = env && *env ? env : NULL;
        char why[512] = "";
        int mdim = is_engine_path(c->model) ? -1 : vision_peek_model_dim(c->model);
        if (vision_find_for_model(c->model, mdim, explicit,
                                  c->mmproj, sizeof c->mmproj,
                                  why, sizeof why) != 0) {
            snprintf(c->last_err, sizeof c->last_err, "%s",
                     why[0] ? why : "no compatible vision projector found");
            chat_log("[vision: %s]\n", c->last_err);
            return -1;
        }
    }
    c->vis = vision_load(c->mmproj);
    if (!c->vis) {
        snprintf(c->last_err, sizeof c->last_err, "vision: %s: %s",
                 c->mmproj, vision_error());
        chat_log("[%s]\n", c->last_err);
        return -1;
    }
    int dim = vision_text_dim(c->vis);
    int want = rt_n_embd(c->rt);
    if (dim != want) {
        char msg[512];
        snprintf(msg, sizeof msg,
                 "%s: mmproj output %d != model embedding %d; switch to a "
                 "matching model with /model or pass a matching --mmproj FILE",
                 c->mmproj, dim, want);
        snprintf(c->last_err, sizeof c->last_err, "vision: %s", msg);
        chat_log("[vision: %s]\n", msg);
        vision_free(c->vis); c->vis = NULL;
        return -1;
    }
    if (tok_one(c->rt, "<|image_pad|>") < 0 ||
        tok_one(c->rt, "<|vision_start|>") < 0 ||
        tok_one(c->rt, "<|vision_end|>") < 0) {
        snprintf(c->last_err, sizeof c->last_err,
                 "vision: tokenizer has no vision tokens; not a VL model");
        chat_log("[%s]\n", c->last_err);
        vision_free(c->vis); c->vis = NULL;
        return -1;
    }
    return 0;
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
