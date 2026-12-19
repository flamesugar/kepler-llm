// chat_cmd.c — slash commands, MCP servers, mode switches and updates.
//
// Split out of tools/chat.c (PLAN-DRAFT §9, phase R7). Frontend-private:
// shared declarations live in chat_internal.h.
#include "chat_internal.h"
#include "agent_tools.h"
#include "clocksub.h"
#include "ngram.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>
#include <signal.h>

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

void mcp_sync(Chat *c) {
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
void mcp_offer(Chat *c) {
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
void cfg_from_chat(Chat *c) {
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


// Apply the settings struct to the live session. A mode change keeps the
// conversation, exactly like /mode.
void chat_apply_cfg(Chat *c) {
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
    int mode_changed = (m != c->mode);
    mode_switch(c, m);
    if (!mode_changed) mcp_sync(c); // mode_switch already syncs on a change
    if (g->log) history_open(c); // /set log on|off takes effect at once
    else history_close(c);
    mouse_set(g->mouse);
    if (ui_on()) cui_set_lang(g_cui, g->lang);
}

void help(void) {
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
          "  /models          список локальных, облачных и сетевых моделей\n"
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
      "  /models          list local, cloud and engine models\n"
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

int same_model(const char *a, const char *b) {
    if (!a || !*a || !b || !*b) return 0;
    char ra[4096], rb[4096];
    if (realpath(a, ra) && realpath(b, rb)) return !strcmp(ra, rb);
    return !strcmp(a, b);
}

// Replace the process with a fresh one carrying the current settings. Model
// and context switches reload the engine in place via chat_engine_reload();
// this remains the fallback for remote engines, device-layout changes and a
// failed in-process reload of the process-wide CUDA state.
void reexec_self(Chat *c, const char *model, int ctx) {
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
    } else if (!strcmp(cmd, "models")) {
        models_command(c);
    } else if (!strcmp(cmd, "model")) {
        if (!*arg) {
            char chosen[1024];
            if (model_picker(c, chosen, sizeof chosen)) {
                if (same_model(chosen, c->model)) {
                    chat_log("[%s %s]\n", trc("already using", "уже используется"), c->model);
                } else {
                    char prev[sizeof c->cfg.model];
                    snprintf(prev, sizeof prev, "%s", c->cfg.model);
                    snprintf(c->cfg.model, sizeof c->cfg.model, "%s", chosen);
                    chatc_save(&c->cfg);
                    chat_log("[%s %s ...]\n", trc("reloading with", "перезапуск с"), chosen);
                    // 0 = engine swapped in place, 1 = needs a fresh process,
                    // -1 = load failed and the old engine was restored.
                    int r = chat_engine_reload(c, chosen, c->ctx);
                    if (r == 1) reexec_self(c, chosen, c->ctx);
                    else if (r < 0) {
                        snprintf(c->cfg.model, sizeof c->cfg.model, "%s", prev);
                        chatc_save(&c->cfg);
                    }
                }
            }
        } else if (same_model(arg, c->model)) {
            chat_log("[%s %s]\n", trc("already using", "уже используется"), c->model);
        } else {
            chat_log("[%s %s ...]\n", trc("reloading with", "перезапуск с"), arg);
            int r = chat_engine_reload(c, arg, c->ctx);
            if (r == 1) reexec_self(c, arg, c->ctx);
        }
    } else if (!strcmp(cmd, "ctx")) {
        int v = atoi(arg);
        if (v > 1 && v == c->ctx) {
            chat_log("[ctx %s %d]\n", trc("already", "уже"), c->ctx);
        } else if (v > 1) {
            chat_log("[%s ctx %d ...]\n", trc("reloading with", "перезапуск с"), v);
            int r = chat_engine_reload(c, c->model, v);
            if (r == 1) reexec_self(c, c->model, v);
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

char *read_all_stdin(void) {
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
void ngram_report(Chat *c) {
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

