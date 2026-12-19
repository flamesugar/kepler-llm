// chat_update.c — self-update commands and re-exec into a fresh process
// (split from chat_cmd.c). Frontend-private; declarations in chat_internal.h.
#include "chat_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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
            unsigned char k = 0, k2 = 0;
            int r = read_key(&k);
            if (r <= 0) break;
            int yes = (k == 'y' || k == 'Y');
            int no = (k == 'n' || k == 'N' || k == '\r' || k == '\n' ||
                      k == 0x1b);
            // Russian layout: physical y -> н/Н (also d/Д), matching the
            // tool-approval prompt; n -> т/Т.
            if (k == 0xD0 || k == 0xD1) {
                if (read_key(&k2) != 1) break;
                if (k == 0xD0) {
                    if (k2 == 0xBD || k2 == 0x9D ||
                        k2 == 0xB4 || k2 == 0x94) yes = 1;
                    else if (k2 == 0xA2) no = 1;
                } else if (k2 == 0x82) {
                    no = 1;
                }
            }
            if (yes) { ok = 1; break; }
            if (no) break;
        }
        if (ui_on()) cui_set_ask(g_cui, NULL);
        return ok;
    }
    chat_log("%s ", q);
    fflush(stdout);
    char ans[32] = "";
    if (!fgets(ans, sizeof ans, stdin)) return 0;
    const unsigned char *p = (const unsigned char *)ans;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == 'y' || *p == 'Y') return 1;
    if (*p == 0xD0 && (p[1] == 0xBD || p[1] == 0x9D ||
                       p[1] == 0xB4 || p[1] == 0x94)) return 1;
    return 0;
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
