// chat_turn.c — one dialog turn, tool approval and the REPL loop.
//
// Frontend-private: shared declarations live in chat_internal.h.
#include "chat_internal.h"
#include "agent_tools.h"
#include "../src/agent_tools_internal.h"
#include "oneshot.h"
#include "session_log.h"
#include "speech_text.h"
#include "think.h"
#include "clocksub.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>
#include <signal.h>
#include <time.h>

#ifndef KEPLER_VERSION
#define KEPLER_VERSION "0.4.1"
#endif

int gen_esc_poll(Chat *c) {
    // With a background worker the main thread owns the keyboard; the worker
    // only observes the interrupt flag set by Esc, Ctrl-C or /stop.
    if (chat_async_in_worker()) return g_intr ? 1 : 0;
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

static int approve_stop(void *ctx) {
    (void)ctx;
    return g_intr != 0;
}

// Turn technical transport errors into a short line a person can act on.
// Falls back to the original text for less common failures.
static void gen_error_friendly(const char *err, char *out, size_t cap, int ru) {
    if (!out || cap == 0) return;
    if (!err || !*err) { out[0] = 0; return; }
    if (strstr(err, "request queue timeout") || strstr(err, "server busy")) {
        snprintf(out, cap, "%s",
                 ru ? "сервер занят: истекло время ожидания запроса"
                    : "server is busy: the request queue timed out");
    } else if (strstr(err, "engine closed the stream")) {
        snprintf(out, cap, "%s",
                 ru ? "сервер закрыл поток ответа"
                    : "the server closed the answer stream");
    } else if (strstr(err, "cannot connect")) {
        snprintf(out, cap, "%s",
                 ru ? "нет связи с движком Kepler"
                    : "cannot reach the Kepler engine");
    } else if (strstr(err, "no response") || strstr(err, "no response headers")) {
        snprintf(out, cap, "%s",
                 ru ? "движок не ответил вовремя"
                    : "the engine did not answer in time");
    } else {
        snprintf(out, cap, "%s", err);
    }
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
    if (c->park_tool[0] && !strcmp(c->park_tool, name)) {
        c->park_tool[0] = 0;      // one-shot approval from /approve
        chat_log("[%s %s]\n", trc("approved once:", "разрешено один раз:"), name);
        return 1;
    }
    const char *jp = c->log ? slog_path(c->log) : NULL;
    if (jp && *jp && session_allow_check(jp, name)) {
        chat_log("[%s %s]\n", trc("approved:", "разрешено:"), name);
        return 1;
    }
    if (idx >= 0 && idx < 32 && (c->approved & (1u << idx))) return 1;
    if (c->park_on) {
        // The background worker never blocks on a keypress: persist the
        // approval request beside the journal, stop the turn and let the
        // user answer with /approve or /deny on attach.
        SessionPark pk;
        memset(&pk, 0, sizeof pk);
        snprintf(pk.tool, sizeof pk.tool, "%s", name ? name : "");
        snprintf(pk.args, sizeof pk.args, "%s", args ? args : "");
        snprintf(pk.message, sizeof pk.message, "%s", c->park_message);
        pk.since = (long long)time(NULL);
        const char *jpg = c->log ? slog_path(c->log) : NULL;
        if (jpg && *jpg && session_park_save(jpg, &pk) != 0)
            chat_log("[park: cannot write the approval request]\n");
        c->parked = 1;
        chat_log("[%s %s — /approve %s /deny]\n",
                 trc("waiting for approval:", "ждёт подтверждения:"), name,
                 trc("or", "или"));
        return -1;
    }
    if (!g_raw_on) {
        chat_log("  denied: %s needs approval and there is no TTY (use --allow-tools)\n", name);
        return 0;
    }

    char q[360];
    int ok = 0, always = 0;
    if (c->cfg.hands_free) {
        // Hands-free approval stays hands-free: listen for one short answer
        // instead of waiting for a keypress. Any preamble speech must finish
        // first or the microphone would record our own voice.
        if (g_lang_ru)
            snprintf(q, sizeof q,
                     "разрешить %s? скажите «да», «нет» или «всегда»", name);
        else
            snprintf(q, sizeof q,
                     "allow %s? say \"yes\", \"no\" or \"always\"", name);
        if (ui_on()) cui_set_ask(g_cui, q);
        else { chat_log("  %s: ", q); fflush(stdout); }
        // Let the previous reply finish, speak the question, and only then
        // listen: otherwise the microphone opens in silence and the user has
        // no idea that a tool needs confirmation.
        chat_speak_wait();
        chat_speak_play(&c->cfg, q);
        chat_speak_wait();
        int failed = 0;
        char *heard = chat_voice_listen(8000, &c->cfg, approve_stop, NULL, &failed);
        int decision = heard ? speech_approval(heard) : -1;
        if (g_intr) decision = -1;
        if (heard && *heard) chat_log("[%s]\n", heard);
        free(heard);
        if (decision == 1 || decision == 2) {
            ok = 1;
            if (decision == 2) {
                always = 1;
                if (idx >= 0 && idx < 32) c->approved |= 1u << idx;
            }
        } else if (failed) {
            chat_log("%s", trc("[voice approval unavailable: microphone or "
                               "recogniser failed; denied]\n",
                               "[голосовое подтверждение недоступно: микрофон или "
                               "распознаватель; отказ]\n"));
            if (!g_intr)
                chat_speak_play(&c->cfg,
                    g_lang_ru ? "Голосовое подтверждение недоступно. Действие отменено."
                              : "Voice approval is unavailable. The action was cancelled.");
        } else {
            chat_log("%s", trc("[not confirmed by voice; denied]\n",
                               "[голосом не подтверждено; отказ]\n"));
            if (!g_intr)
                chat_speak_play(&c->cfg,
                    g_lang_ru ? "Подтверждение не получено. Действие отменено."
                              : "Confirmation was not received. The action was cancelled.");
        }
    } else {
        if (g_lang_ru)
            snprintf(q, sizeof q,
                     "разрешить %s?  [Enter/н/y] да  [т/n] нет  [ф/a] всегда", name);
        else
            snprintf(q, sizeof q,
                     "allow %s?  [Enter/y] yes  [n] no  [a] always", name);
        if (ui_on()) cui_set_ask(g_cui, q);
        else { chat_log("  %s: ", q); fflush(stdout); }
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
// With speak_auto the visible reply streams into TTS sentence by sentence,
// overlapping synthesis/playback with generation; hands-free waits for the
// queue to drain before listening again.
static void headless_fail(HeadlessTurn *out, const char *msg) {
    if (!out || out->failed) return;
    out->failed = 1;
    out->error = strdup(msg ? msg : "agent turn failed");
}

void headless_turn_free(HeadlessTurn *out) {
    if (!out) return;
    free(out->answer);
    free(out->spoken_answer);
    for (int i = 0; i < out->nactions; i++) {
        free(out->actions[i].name);
        free(out->actions[i].summary);
    }
    free(out->actions);
    free(out->error);
    memset(out, 0, sizeof *out);
}

static void headless_add_action(HeadlessTurn *out, const char *name,
                                const char *summary, int ok, long long at) {
    if (!out || out->nactions >= 256) return;
    HeadlessAction *nv = realloc(out->actions,
                                 sizeof *nv * (size_t)(out->nactions + 1));
    if (!nv) return;
    out->actions = nv;
    HeadlessAction *a = &out->actions[out->nactions];
    a->name = strdup(name ? name : "");
    a->summary = strdup(summary ? summary : "");
    if (!a->name || !a->summary) {
        free(a->name);
        free(a->summary);
        return;
    }
    a->ok = ok ? 1 : 0;
    a->at = at;
    out->nactions++;
}

// Flatten markdown into a short spoken summary for TTS: no tool markup, no
// code/table bodies, and short enough for a voice reply. Caller frees.
char *chat_spoken_summary(const char *answer) {
    if (!answer || !*answer) return NULL;
    char *plain = speech_prepare(answer, g_lang_ru ? "ru" : "en");
    if (!plain) return NULL;
    size_t pn = strlen(plain);
    char *clean = malloc(pn + 2);
    if (!clean) { free(plain); return NULL; }
    size_t n = 0, i = 0;
    while (i < pn) {
        unsigned char c = (unsigned char)plain[i++];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (n && clean[n - 1] != ' ') clean[n++] = ' ';
        } else {
            clean[n++] = (char)c;
        }
    }
    while (n && clean[n - 1] == ' ') n--;
    clean[n] = 0;
    free(plain);
    const size_t limit = 480;
    if (n <= limit) return clean;
    size_t cut = utf8_floor(clean, limit);
    size_t sentence = 0;
    for (size_t k = cut; k > 80; k--) {
        char c = clean[k - 1];
        if ((c == '.' || c == '!' || c == '?') &&
            (k == n || clean[k] == ' ' || clean[k] == '\n')) {
            sentence = k;
            break;
        }
    }
    if (sentence >= 80) cut = sentence;
    else {
        while (cut > 80 && clean[cut - 1] != ' ') cut--;
        cut = utf8_floor(clean, cut);
    }
    while (cut && clean[cut - 1] == ' ') cut--;
    if (cut == 0) cut = utf8_floor(clean, limit);
    clean[cut] = 0;
    char *out = malloc(cut + 5);
    if (!out) { free(clean); return NULL; }
    snprintf(out, cut + 5, "%s …", clean);
    free(clean);
    return out;
}

static int turn_impl(Chat *c, const char *line, HeadlessTurn *out) {
    int headless = out != NULL;
    c->parked = 0;
    if (out) memset(out, 0, sizeof *out);
    int old_headless = g_headless;
    if (headless) g_headless = 1;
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
    if (!pre) {
        chat_log("[prompt too long]\n");
        headless_fail(out, "prompt too long");
        g_headless = old_headless;
        return out && out->failed;
    }
    hist_push(c, "user", line);
    ui_user_message(line);

    // Speak sentences while the model is still generating instead of waiting
    // for the whole reply. Each generation round has its own stream so audio
    // finishes before a tool (or its voice approval) runs; tool-call markup
    // is already held back from the visible text.
    int voice_on = !headless && c->cfg.speak && c->cfg.speak_auto &&
                   !c->raw && !g_intr;
    int last_voice_round = 0;

    int total_pt = 0, total_gt = 0, ttfb = -1, rounds = 0, final_step = 0;
    double total_pms = 0, total_gms = 0;

    for (;;) {
        int round_voice = 0;
        if (voice_on && !g_intr && chat_speak_stream_start(&c->cfg) == 0) {
            c->voice_stream = 1;
            round_voice = 1;
        }
        last_voice_round = round_voice;
        ui_thinking_start();
        // The full-screen UI already shows a busy spinner in the footer; in
        // a plain terminal make waiting visible too, before tool calls or a
        // slow prompt leave the screen silent.
        if (!ui_on() && !headless)
            chat_log("[%s]\n", trc("thinking…", "думаю…"));
        int pt = 0, gt = 0; double pms = 0, gms = 0, tf = -1;
        char *asst = NULL;
        size_t shown = 0;
        // Agent replies stream too, but hold back tool-call markup so a call
        // turns into a card instead of leaking <tool_call> into the terminal.
        int hold_markup = c->mode != MODE_CHAT && !c->raw;
        c->last_err[0] = 0;
        int stream = !headless;
        int grc = c->rem
            ? generate_remote(c, pre, stream, hold_markup, &asst, &shown,
                              &pt, &pms, &gt, &gms, &tf)
            : generate(c, pre, !c->raw, stream, hold_markup, &asst, &shown,
                       &pt, &pms, &gt, &gms, &tf);
        if (round_voice) {
            c->voice_stream = 0;
            chat_speak_stream_end();
        }
        if (grc) {
            int used = chat_pos(c), cap = chat_ctx(c);
            char emsg[512], why[400] = "";
            if (c->last_err[0])
                snprintf(emsg, sizeof emsg, "generation failed: %s", c->last_err);
            else if (cap > 0 && used >= cap * 9 / 10)
                snprintf(emsg, sizeof emsg,
                         "generation failed: context full (%d/%d)", used, cap);
            else
                snprintf(emsg, sizeof emsg, "generation failed");
            if (c->last_err[0])
                gen_error_friendly(c->last_err, why, sizeof why, g_lang_ru);
            else if (cap > 0 && used >= cap * 9 / 10)
                snprintf(why, sizeof why, "%s",
                         g_lang_ru ? "заполнен контекст модели (используйте /reset или /compact)"
                                   : "the model context is full (use /reset or /compact)");
            else
                snprintf(why, sizeof why, "%s",
                         g_lang_ru ? "не удалось получить ответ модели"
                                   : "could not get an answer from the model");
            if (headless) {
                headless_fail(out, emsg);
            } else if (g_intr) {
                chat_log("[%s]\n", trc("interrupted", "прервано"));
            } else {
                chat_log("[%s: %s]\n", trc("error", "не получилось"), why);
                chat_log("[%s]\n", trc("The request was cancelled.",
                                        "Запрос отменён."));
                if (c->cfg.speak && !headless) {
                    char say[600];
                    snprintf(say, sizeof say, "%s: %s",
                             g_lang_ru ? "Не получилось" : "Could not complete", why);
                    chat_speak_play(&c->cfg, say);
                }
            }
            free(asst); free(pre);
            if (ui_on()) cui_break(g_cui);
            if (!headless)
                print_stats(c, total_pt, total_pms, total_gt, total_gms, ttfb);
            g_headless = old_headless;
            return headless && out->failed;
        }
        c->started = 1;
        total_pt += pt; total_gt += gt; total_pms += pms; total_gms += gms;
        if (ttfb < 0) ttfb = tf;
        hist_push(c, "assistant", asst ? asst : "");

        ChatToolCalls tc = {0};
        char *clean = NULL;
        int had_marker = asst && (strstr(asst, "<tool_call>") || strstr(asst, "<function=") ||
                                  strstr(asst, "<|tool_call>"));
        if (c->mode != MODE_CHAT && !c->raw)
            chat_parse_calls_mode(asst ? asst : "", c->cmode, &tc, &clean);
        else
            clean = strdup(asst ? asst : "");
        if (!clean) clean = strdup("");

        if (!tc.n) {
            if (g_intr) {
                chat_log("[%s]\n", trc("interrupted", "прервано"));
                headless_fail(out, "interrupted");
            }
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
                headless_fail(out, "tool call was not complete (increase -n and retry)");
            }
            if (headless && !out->failed && !g_intr) {
                out->answer = clean;
                out->spoken_answer = chat_spoken_summary(clean);
                clean = NULL;
            }
            free(clean);
            chat_tool_calls_free(&tc);
            free(asst);
            break;
        }
        free(clean);
        free(asst);

        if (final_step || g_intr) {
            if (g_intr) {
                chat_log("[interrupted]\n");
                headless_fail(out, "interrupted");
            } else {
                chat_log("[tool budget exhausted; not running more calls]\n");
                headless_fail(out, "tool budget exhausted");
            }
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
            headless_fail(out, "out of memory");
            break;
        }
        int loop_stop = 0, parked_abort = 0;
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
            } else {
                int ap = approve_tool(c, ti, name, args);
                if (ap < 0) {
                    free(cmdarg);
                    free(sum);
                    free(gnote);
                    parked_abort = 1;
                    break;
                }
                if (!ap) {
                    res = strdup("ERROR: the user denied this tool call.");
                    tool_guard_block(c->guard, name, args, res);
                    ui_tool_line("\xe2\x9c\x97 %s (denied)", sum ? sum : name);
                } else {
                    if (!want_card) ui_tool_line("%s", sum ? sum : name);
                    char busy[64];
                    snprintf(busy, sizeof busy, "%s: %s",
                             trc("running", "выполняю"), sum ? sum : name);
                    busy[utf8_floor(busy, sizeof busy - 1)] = 0;
                    ui_busy_text(busy);
                    int shell_id = 0;
                    if (is_cmd && !trivial && ui_on())
                        shell_id = cui_shell_begin(g_cui, cmdarg ? cmdarg : "");
                    agent_tools_set_journal(c->log ? slog_path(c->log) : NULL);
                    if (local_tool(name))
                        ok = agent_tool_run(name, args, &res) == 0;
                    else
                        ok = mcp_call(c->mcp, name, args, &res) == 0;
                    if (shell_id) cui_shell_end(g_cui, shell_id);
                    ui_busy_text(NULL);
                    ran = 1;
                }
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
            if (headless)
                headless_add_action(out, name, sum ? sum : name, ok,
                                    (long long)time(NULL));
            free(cmdarg);
            free(sum);
            results[nres++] = res;
        }
        chat_tool_calls_free(&tc);

        if (parked_abort) {
            for (int k = 0; k < nres; k++) free(results[k]);
            free(results); free(tmsgs);
            break;
        }

        if (loop_stop) {
            for (int i = 0; i < nres; i++) free(results[i]);
            free(results); free(tmsgs);
            const char *stopmsg = trc(
                "Could not complete the action: the model kept repeating the same "
                "tool call without progress.",
                "Не получилось выполнить действие: модель повторяет один и тот же "
                "вызов инструмента без результата.");
            chat_log("[%s]\n", stopmsg);
            if (!headless && c->cfg.speak && !g_intr)
                chat_speak_play(&c->cfg, stopmsg);
            headless_fail(out, "agent stopped: repeated tool call with no progress");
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
        if (!pre) {
            chat_log("[tool response too long]\n");
            headless_fail(out, "tool response too long");
            break;
        }
        if (g_intr) {
            headless_fail(out, "interrupted");
            break;
        }
    }

    if (ui_on()) cui_break(g_cui);
    // Deterministic fact suggestions from the user's turn. Nothing is saved:
    // the user sees candidates and confirms before memory_save stores them.
    if (!c->parked && !headless && !c->raw && !g_intr) {
        const char *off = getenv("KEPLER_MEMORY_EXTRACT");
        if (!off || strcmp(off, "0") != 0) {
            AgentMemoryCandidate *mcands = NULL;
            int mn = 0;
            char *merr = NULL;
            if (agent_memory_extract(line, NULL, NULL, &mcands, &mn, &merr) == 0 &&
                mn > 0) {
                for (int i = 0; i < mn; i++)
                    chat_log("[%s: %s (key %s; %s)]\n",
                             trc("memory suggestion", "подсказка памяти"),
                             mcands[i].content, mcands[i].key,
                             trc("confirm to save", "подтвердите, чтобы сохранить"));
            }
            free(merr);
            agent_memory_candidates_free(mcands, mn);
        }
    }
    if (!c->parked && (!headless || (out && !out->failed))) {
        print_stats(c, total_pt, total_pms, total_gt, total_gms, ttfb);
    }
    if (!c->parked && !headless && c->cfg.speak && c->cfg.speak_auto &&
        !g_intr && !c->raw && (!voice_on || !last_voice_round)) {
        const char *answer = last_answer(c);
        if (answer) chat_speak_play(&c->cfg, answer);
    }
    // Let a later /resume restore this exact prefix instead of re-prefilling
    // the whole tail. Failure is not fatal: prefill remains the fallback.
    if (!headless && !c->parked) snapshot_maybe_save(c);
    free(pre);
    if (!headless && !chat_async_in_worker() && !c->parked)
        mouse_set(c->cfg.mouse);
    if (headless) {
        if (out->ptok == 0 && out->gtok == 0) {
            out->ptok = total_pt;
            out->gtok = total_gt;
        }
        out->prefill_ms = total_pms;
        out->decode_ms = total_gms;
        out->ttfb_ms = ttfb;
        if (c->parked) headless_fail(out, "waiting for approval");
        else if (!out->failed && !out->answer)
            headless_fail(out, "agent turn produced no answer");
        g_headless = old_headless;
        return out->failed;
    }
    g_headless = old_headless;
    return 0;
}

// One user turn in the interactive REPL / voice loop. In chat mode output
// streams as before; agent and plan buffer the reply so a tool call can be
// rendered as a card instead of raw markup. With speak_auto the visible reply
// streams into TTS sentence by sentence, overlapping synthesis/playback with
// generation; hands-free waits for the queue to drain before listening again.
void run_turn(Chat *c, const char *line) {
    turn_impl(c, line, NULL);
}

int run_turn_headless(Chat *c, const char *line, HeadlessTurn *out) {
    if (!c || !line || !out) return 1;
    return turn_impl(c, line, out);
}

void model_short_name(const char *path, char *out, size_t cap) {
    // An engine handle has no filename worth showing: keep host:port whole,
    // otherwise the URL's "//" and the port's dots mangle it into "127.0.0".
    if (path && (!strncmp(path, "llama://", 8) || !strncmp(path, "cloud://", 8) ||
                 !strncmp(path, "http://", 7) || !strncmp(path, "https://", 8))) {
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

// The full-screen UI is also active in a hands-free start, but that path
// keeps the synchronous model setup (no worker thread). Tab tracking must
// not depend on the worker: otherwise hands-free sessions showed no tabs at
// all and every run looked like a separate anonymous chat.
static Chat *g_repl_idle_chat;
static void repl_idle_hook(void) {
    if (g_repl_idle_chat) chat_hands_free_sync(g_repl_idle_chat);
}

static int repl_tabs_ui(const Chat *c) {
    if (!c || !c->cfg.log) return 0;
    if (c->async_tui) return 1;
    return c->cfg.hands_free && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
}

void repl(Chat *c) {
    c->repl = 1;
    int tabs_ui = repl_tabs_ui(c);
    if (tabs_ui) chat_tabs_prestart(c);
    history_open(c);
    // A hands-free start already loaded the model, so restore the saved
    // active tab synchronously instead of waiting for a background worker.
    if (tabs_ui && !c->async_tui && c->initial_journal[0] && chat_model_ready(c))
        resume_initial_session(c);
    if (tabs_ui) chat_tabs_sync(c);
    int tty = term_raw();
    atexit(term_restore);
    if (tty) {
        g_cui = cui_new();
        char mname[128];
        if (c->model && *c->model) model_short_name(c->model, mname, sizeof mname);
        else snprintf(mname, sizeof mname, "%s", trc("no model", "нет модели"));
        const char *backend = chat_model_ready(c) ? chat_backend(c) : "\xe2\x80\x94";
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
    if (tabs_ui) chat_tabs_update(c);
    // Synchronous hands-free start already restored the active tab before the
    // UI existed; draw its journal now that the full-screen UI is up.
    if (tty && tabs_ui && !c->async_tui && ui_on()) history_render(c);
    if (c->async_tui) {
        // A restored tab shows its journal while the model opens; the
        // worker rebuilds the live history/KV once the load succeeds.
        if (c->initial_journal[0] && ui_on()) history_render(c);
        chat_async_start(c);
        if (c->model && *c->model) {
            chat_async_request_model(c, c->model,
                                     c->ctx > 0 ? c->ctx : c->cfg.ctx);
        } else {
            // First launch without a model: offer the picker, but closing it
            // keeps the TUI open with a hint instead of exiting.
            char chosen[1024] = "";
            if (ui_on() && model_picker(c, chosen, sizeof chosen) && chosen[0]) {
                snprintf(c->cfg.model, sizeof c->cfg.model, "%s", chosen);
                chatc_save(&c->cfg);
                chat_log("[%s %s ...]\n", trc("loading", "загрузка"), chosen);
                chat_async_request_model(c, chosen,
                                         c->ctx > 0 ? c->ctx : c->cfg.ctx);
            } else {
                if (ui_on())
                    cui_set_hint(g_cui, trc("no model yet: /model or /settings",
                                            "модель не выбрана: /model или /settings"));
                chat_log("[%s]\n", trc("no model loaded yet; choose one with /model or /settings",
                                        "модель ещё не загружена; выберите через /model или /settings"));
            }
        }
    }

    if (!tty) {
        chat_log("kepler-llm chat (%s, ctx %d, mode %s). /help for commands, /exit to quit.\n",
               chat_backend(c), chat_ctx(c), mode_name(c->mode));
    }
    if (c->async && tty && !g_tui_idle) {
        g_repl_idle_chat = c;
        g_tui_idle = repl_idle_hook;
    }
    if (c->async && c->cfg.hands_free) chat_hands_free_sync(c);
    for (;;) {
        if (c->async) chat_hands_free_sync(c);
        if (c->cfg.hands_free && !c->async) {
            int ex = chat_hands_free_loop(c);
            if (ex) break;
            if (!tty) chat_log("\n");
            continue;
        }
        if (!tty) chat_log("\n");
        char *line = read_message(c, mode_prompt(c->mode), tty);
        if (!line) {
            if (g_intr) { g_intr = 0; continue; }
            break;
        }
        if (!line[0]) { free(line); continue; }
        if (line[0] == '/') { int ex = handle_cmd(c, line); free(line); if (ex) break; continue; }

        if (c->async) {
            if (!chat_model_ready(c) && !chat_async_loading(c)) {
                chat_log("[%s]\n", trc("no model loaded yet: /model or /settings",
                                         "модель ещё не загружена: /model или /settings"));
                free(line);
                continue;
            }
            // The main thread never generates: the worker runs one turn at a
            // time and drains queued messages. Typing stays live meanwhile.
            int was = chat_async_busy(c);
            chat_async_submit(c, line);
            if (was)
                chat_log("[%s: %d]\n", trc("queued", "в очереди"),
                         chat_async_queue_len(c));
            free(line);
            continue;
        }
        g_intr = 0;
        run_turn(c, line);
        g_intr = 0;
        free(line);
    }
    chat_hands_free_stop(c);
    if (g_tui_idle == repl_idle_hook) { g_tui_idle = NULL; g_repl_idle_chat = NULL; }
    if (c->async) chat_async_stop(c);
    // Throttled saves leave the newest turns unsnapshotted; a clean exit is
    // the best moment to write the final state. A no-op when nothing changed.
    if (c->log && !c->snap_off && c->turn_no != c->snap_turn) snapshot_save(c);
    if (tabs_ui) chat_tabs_on_exit(c);
    update_check_stop(&c->upd);
    term_restore();
    if (g_cui) { cui_free(g_cui); g_cui = NULL; }
}

// Feed `pre` then decode. close_msg=1 feeds the EOS token afterwards so the
// next turn can continue the same sequence with a fresh user message.
// `asst` returns the generated text (caller frees).
// Tool-call markup must not reach the terminal: hold back a suffix that could
// be the start of a marker until it either completes or turns out to be text.
static const char *const g_markers[] = { "<tool_call>", "<function=", "<|tool_call>" };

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
    int stream, hold_markup, stream_done, in_think, voice;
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
                const char *vis = o->as + o->out_n;
                size_t vn = (size_t)(mk - o->as) - o->out_n;
                ui_write_out(vis, vn);
                if (o->voice) chat_speak_stream_feed(vis, vn);
                o->out_n = (size_t)(mk - o->as);
            }
            o->hold_markup = 0;
            o->stream_done = 1;
        } else {
            size_t safe = o->an - marker_suffix_len(o->as, o->an);
            if (safe > o->out_n) {
                const char *vis = o->as + o->out_n;
                size_t vn = safe - o->out_n;
                ui_write_out(vis, vn);
                if (o->voice) chat_speak_stream_feed(vis, vn);
                o->out_n = safe;
            }
        }
    } else if (o->stream && !o->stream_done) {
        ui_write_out(piece, (size_t)pn);
        if (o->voice) chat_speak_stream_feed(piece, (size_t)pn);
        o->out_n = o->an;
    }
}

// Finish streaming: release a held-back tail that turned out to be plain text.
static char *out_finish(Out *o, size_t *shown) {
    if (o->stream && o->hold_markup && !o->stream_done &&
        o->as && o->an > o->out_n) {
        const char *vis = o->as + o->out_n;
        size_t vn = o->an - o->out_n;
        ui_write_out(vis, vn);
        if (o->voice) chat_speak_stream_feed(vis, vn);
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

int generate(Chat *c, const char *pre, int close_msg, int stream,
                    int hold_markup, char **asst, size_t *shown,
                    int *ptok, double *pms, int *gtok, double *gms, double *ttfb) {
    double t_all = now_ms();             // Enter -> first token, includes prefill
    *shown = 0;
    c->last_err[0] = 0;
    if (feed_text(c, pre, ptok, pms)) { ui_thinking_stop(); return -1; }

    Out o = { c, stream, hold_markup, 0, c->think, c->voice_stream, 0,
              NULL, 0, 0, 0 };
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
    if (g_intr || gen_esc_poll(o->c)) return 1; // Esc//stop sets g_intr
    out_piece(ud, piece, (int)n);
    return 0;
}

// Same contract as generate(), but the prompt chunk and the reply live in the
// engine's own sequence. remote_generate appends <|im_end|> itself, so the
// close_msg flag is implicit.
int generate_remote(Chat *c, const char *pre, int stream, int hold_markup,
                           char **asst, size_t *shown,
                           int *ptok, double *pms, int *gtok, double *gms,
                           double *ttfb) {
    double t0 = now_ms();
    size_t out_n = 0;
    *shown = 0;
    Out o = { c, stream, hold_markup, 0, c->think, c->voice_stream, 0,
              NULL, 0, 0, 0 };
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
        snprintf(c->last_err, sizeof c->last_err, "%s",
                 err[0] ? err : "engine request failed");
        chat_log("[engine: %s]\n", c->last_err);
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
