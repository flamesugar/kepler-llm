// chat_turn.c — one dialog turn, tool approval and the REPL loop.
//
// Split out of tools/chat.c (PLAN-DRAFT §9, phase R5). Frontend-private:
// shared declarations live in chat_internal.h.
#include "chat_internal.h"
#include "agent_tools.h"
#include "oneshot.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>
#include <signal.h>

#ifndef KEPLER_VERSION
#define KEPLER_VERSION "0.2.0"
#endif

int gen_esc_poll(Chat *c) {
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
void run_turn(Chat *c, const char *line) {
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

void model_short_name(const char *path, char *out, size_t cap) {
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

void repl(Chat *c) {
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

