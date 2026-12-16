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

// ---- MCP servers -----------------------------------------------------------

// Mirror the MCP server list into the sidebar. Called whenever the set is
// opened, reloaded or closed.
void ui_sync_mcp(Chat *c) {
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
void mode_switch(Chat *c, int m) {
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
void warn_budget(Chat *c) {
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

static void cfg_from_chat(Chat *c);
static void chat_apply_cfg(Chat *c);
static void mcp_sync(Chat *c);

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
void hist_add(Chat *c, const char *role, const char *text) {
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

void hist_push(Chat *c, const char *role, const char *text) {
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
const char *last_answer(const Chat *c) {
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
void speak_last(Chat *c) {
    const char *text = last_answer(c);
    if (!text) { chat_log("[nothing to speak yet]\n"); return; }
    int rc = chat_speak_play(&c->cfg, text);
    if (rc == 1) chat_log("[voice is busy]\n");
    else if (rc) chat_log("[speech is unavailable]\n");
}

// Forget the first `n` turns. Compaction folds them into the digest; keeping
// the strings would make a chat left open for days grow without bound.
void hist_drop_prefix(Chat *c, int n) {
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
void ctx_clear(Chat *c) {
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

void print_stats(Chat *c, int ptok, double pms, int gtok, double gms, double ttfb) {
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

void install_sigint(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint; sigemptyset(&sa.sa_mask); sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
}

static const char *g_exe;

// Compare two model paths after resolving them, so /model ./x.gguf does not
// reload the same file under a different spelling.
int same_model(const char *a, const char *b) {
    if (!a || !*a || !b || !*b) return 0;
    char ra[4096], rb[4096];
    if (realpath(a, ra) && realpath(b, rb)) return !strcmp(ra, rb);
    return !strcmp(a, b);
}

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

void open_settings(Chat *c) {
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

void update_found_cb(void *ctx, const char *latest) {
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
void update_command(Chat *c, int check_only, int confirm) {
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

int handle_cmd(Chat *c, char *line) {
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
