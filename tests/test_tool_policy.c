// test_tool_policy — declarative allow/ask/deny rules for agent tools.
// No model, no terminal: pure rule evaluation and chat.conf roundtrip.
#define _POSIX_C_SOURCE 200809L
#include "tool_policy.h"
#include "agent_tools.h"
#include "chat_config.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int failures;
static void check(int cond, const char *what) {
    printf("%-64s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) failures++;
}

static void add_t(ToolPolicy *p, const char *tool, const char *res, const char *eff) {
    int r = tool_policy_add(p, tool, res, eff);
    if (r != 0) { printf("unexpected tool_policy_add failure: %s %s %s\n", tool, res, eff); failures++; }
}

int main(void) {
    // -- glob basics ---------------------------------------------------------
    check(tool_policy_glob("*", "anything/at/all"), "glob: * matches everything");
    check(tool_policy_glob("*.env", "/home/u/project/.env"), "glob: *.env crosses slashes");
    check(!tool_policy_glob("*.env", "/home/u/project/env.txt"), "glob: *.env rejects env.txt");
    check(tool_policy_glob("git *", "git status --short"), "glob: command prefix");
    check(tool_policy_glob("a?c", "abc") && !tool_policy_glob("a?c", "ac"),
          "glob: ? matches exactly one character");
    check(tool_policy_glob("a*b*c", "aXXbYYc") && !tool_policy_glob("a*b*c", "aXXbYY"),
          "glob: multiple stars anchor the tail");
    check(tool_policy_glob("", "") && !tool_policy_glob("", "x"),
          "glob: empty pattern matches only empty text");

    // -- defaults and last-match-wins ordering -------------------------------
    ToolPolicy pol;
    tool_policy_init(&pol);
    check(tool_policy_decide(&pol, "read_file", "/tmp/a", TP_ALLOW) == TP_ALLOW,
          "empty policy: caller default is returned (allow)");
    check(tool_policy_decide(&pol, "write_file", "/tmp/a", TP_ASK) == TP_ASK,
          "empty policy: caller default is returned (ask)");

    add_t(&pol, "*", "*", "allow");
    add_t(&pol, "read_file", "*.env", "ask");
    add_t(&pol, "read_file", "*.env.example", "allow");
    add_t(&pol, "write_file", "/etc/*", "deny");
    check(tool_policy_decide(&pol, "read_file", "/home/u/.env", TP_ASK) == TP_ASK,
          "rules: read_file *.env asks");
    check(tool_policy_decide(&pol, "read_file", "/home/u/.env.example", TP_ALLOW) == TP_ALLOW,
          "rules: later *.env.example allow overrides the earlier ask");
    check(tool_policy_decide(&pol, "read_file", "/home/u/main.c", TP_ASK) == TP_ALLOW,
          "rules: * * allow covers ordinary reads");
    check(tool_policy_decide(&pol, "write_file", "/etc/passwd", TP_ALLOW) == TP_DENY,
          "rules: write_file /etc/* denies after the catch-all allow");
    check(tool_policy_decide(&pol, "write_file", "/tmp/out.txt", TP_ASK) == TP_ALLOW,
          "rules: write_file outside /etc stays allowed");
    check(tool_policy_decide(&pol, "run_command", "git status", TP_ASK) == TP_ALLOW,
          "rules: tool wildcard matches run_command too");

    // deny can be re-opened by a later, more specific allow (ordered rules).
    add_t(&pol, "write_file", "/etc/kepler/*", "allow");
    check(tool_policy_decide(&pol, "write_file", "/etc/kepler/chat.conf", TP_ASK) == TP_ALLOW,
          "rules: later specific allow re-opens /etc/kepler/*");
    check(tool_policy_decide(&pol, "write_file", "/etc/shadow", TP_ASK) == TP_DENY,
          "rules: the broader /etc/* deny still holds");

    // -- spec parsing --------------------------------------------------------
    ToolPolicy sp;
    tool_policy_init(&sp);
    check(tool_policy_add_spec(&sp, "run_command git commit * allow") == 0 && sp.n == 1 &&
          !strcmp(sp.v[0].tool, "run_command") &&
          !strcmp(sp.v[0].resource, "git commit *") &&
          sp.v[0].effect == TP_ALLOW,
          "spec: middle tokens with spaces stay in the resource");
    check(tool_policy_add_spec(&sp, "write_file") != 0,
          "spec: one token is rejected");
    check(tool_policy_add_spec(&sp, "write_file * maybe") != 0,
          "spec: unknown effect is rejected");
    check(tool_policy_add_spec(&sp, "write_file  *  deny") == 0 && sp.v[1].effect == TP_DENY,
          "spec: repeated whitespace is fine");
    check(sp.n == 2, "spec: failed additions leave the rule count alone");

    ToolPolicy full;
    tool_policy_init(&full);
    for (int i = 0; i < TOOL_POLICY_MAX; i++) add_t(&full, "write_file", "/tmp/*", "deny");
    check(full.n == TOOL_POLICY_MAX, "spec: policy holds TOOL_POLICY_MAX rules");
    check(tool_policy_add(&full, "write_file", "/tmp/*", "allow") != 0,
          "spec: rule beyond the limit is rejected");

    // -- tilde and desktop expansion ----------------------------------------
    char home[] = "/tmp/kllm-policy-home-XXXXXX";
    if (!mkdtemp(home)) { perror("mkdtemp"); return 1; }
    char desk[PATH_MAX], dpath[PATH_MAX];
    snprintf(desk, sizeof desk, "%s/Desktop", home);
    mkdir(desk, 0755);
    setenv("HOME", home, 1);
    unsetenv("XDG_CONFIG_HOME");

    ToolPolicy hp;
    tool_policy_init(&hp);
    add_t(&hp, "read_file", "~/.ssh/*", "deny");
    add_t(&hp, "write_file", "Desktop/secret.txt", "deny");
    snprintf(dpath, sizeof dpath, "%s/.ssh/id_rsa", home);
    check(tool_policy_decide(&hp, "read_file", dpath, TP_ALLOW) == TP_DENY,
          "tilde: ~/.ssh/* matches the expanded HOME path");
    snprintf(dpath, sizeof dpath, "%s/ssh/id_rsa", home);
    check(tool_policy_decide(&hp, "read_file", dpath, TP_ALLOW) == TP_ALLOW,
          "tilde: ~/.ssh/* does not match ~/ssh");

    char *wp = agent_tool_resource("write_file",
        "{\"path\":\"Desktop/secret.txt\",\"content\":\"x\"}");
    char want[PATH_MAX];
    snprintf(want, sizeof want, "%s/Desktop/secret.txt", home);
    check(wp && !strcmp(wp, want), "resource: write_file Desktop/... expands to XDG desktop");
    check(wp && tool_policy_decide(&hp, "write_file", wp, TP_ASK) == TP_DENY,
          "desktop: pattern Desktop/secret.txt matches the expanded resource");
    free(wp);
    wp = agent_tool_resource("read_file", "{\"path\":\"~/notes.txt\"}");
    snprintf(want, sizeof want, "%s/notes.txt", home);
    check(wp && !strcmp(wp, want), "resource: read_file ~/... expands HOME");
    free(wp);

    // -- command resources ---------------------------------------------------
    char *cr = agent_tool_resource("run_command", "{\"command\":\"git push origin\"}");
    check(cr && !strcmp(cr, "git push origin"), "resource: run_command is the command line");
    ToolPolicy cp;
    tool_policy_init(&cp);
    add_t(&cp, "run_command", "git *", "allow");
    add_t(&cp, "run_command", "rm -rf *", "deny");
    check(tool_policy_decide(&cp, "run_command", cr, TP_ASK) == TP_ALLOW,
          "command: git * allows pushes");
    free(cr);
    cr = agent_tool_resource("run_command", "{\"command\":\"rm -rf /tmp/build\"}");
    check(tool_policy_decide(&cp, "run_command", cr, TP_ASK) == TP_DENY,
          "command: rm -rf * is denied");
    free(cr);


    // -- desktop resources ---------------------------------------------------
    char *dr = agent_tool_resource("screenshot", "{\"target\":\"active\"}");
    check(dr && !strcmp(dr, "active"),
          "desktop: screenshot target=active has the active resource");
    free(dr);
    dr = agent_tool_resource("screenshot", "{}");
    check(dr && !strcmp(dr, "desktop"),
          "desktop: default screenshot has the desktop resource");
    free(dr);
    dr = agent_tool_resource("screenshot", "{\"target\":\"active\",\"path\":\"/tmp/s.png\"}");
    check(dr && !strcmp(dr, "/tmp/s.png"),
          "desktop: screenshot path is the policy resource when given");
    free(dr);
    dr = agent_tool_resource("active_window", "{}");
    check(dr && !strcmp(dr, "active_window"),
          "desktop: active_window resource");
    free(dr);
    dr = agent_tool_resource("clipboard_read", "{}");
    check(dr && !strcmp(dr, "clipboard"),
          "desktop: clipboard_read resource");
    free(dr);
    dr = agent_tool_resource("clipboard_write", "{\"text\":\"secret note\"}");
    check(dr && !strcmp(dr, "secret note"),
          "desktop: clipboard_write resource is its text");
    free(dr);
    dr = agent_tool_resource("type_text", "{\"text\":\"hello world\"}");
    check(dr && !strcmp(dr, "hello world"),
          "desktop: type_text resource is its text");
    free(dr);
    dr = agent_tool_resource("press_key", "{\"key\":\"ctrl+c\"}");
    check(dr && !strcmp(dr, "ctrl+c"), "desktop: press_key resource is the combo");
    free(dr);
    dr = agent_tool_resource("mouse", "{\"action\":\"click\",\"x\":12,\"y\":34}");
    check(dr && !strcmp(dr, "click 12,34"), "desktop: mouse click resource");
    free(dr);
    dr = agent_tool_resource("mouse", "{\"action\":\"scroll\",\"amount\":4}");
    check(dr && !strcmp(dr, "scroll 4"), "desktop: mouse scroll resource");
    free(dr);

    ToolPolicy dp;
    tool_policy_init(&dp);
    add_t(&dp, "screenshot", "active", "ask");
    add_t(&dp, "clipboard_write", "*password*", "deny");
    add_t(&dp, "press_key", "alt+F4", "deny");
    add_t(&dp, "mouse", "click *", "allow");
    check(tool_policy_decide(&dp, "screenshot", "active", TP_ALLOW) == TP_ASK,
          "desktop policy: screenshot active asks");
    check(tool_policy_decide(&dp, "screenshot", "desktop", TP_ALLOW) == TP_ALLOW,
          "desktop policy: default screenshot stays allowed");
    check(tool_policy_decide(&dp, "clipboard_read", "clipboard", TP_ASK) == TP_ASK,
          "desktop policy: clipboard_read keeps caller approval default");
    check(tool_policy_decide(&dp, "clipboard_write", "my password is x", TP_ASK) == TP_DENY,
          "desktop policy: clipboard text pattern matches");
    check(tool_policy_decide(&dp, "type_text", "hello", TP_ASK) == TP_ASK,
          "desktop policy: type_text keeps caller approval default");
    check(tool_policy_decide(&dp, "press_key", "alt+F4", TP_ASK) == TP_DENY,
          "desktop policy: key combo can be denied");
    check(tool_policy_decide(&dp, "mouse", "click 12,34", TP_ASK) == TP_ALLOW,
          "desktop policy: mouse click allow rule");
    check(agent_tool_needs_approval("mouse") &&
          agent_tool_needs_approval("press_key") &&
          agent_tool_needs_approval("clipboard_read") &&
          !agent_tool_needs_approval("active_window") &&
          !agent_tool_needs_approval("screenshot"),
          "desktop policy: approval defaults match the desktop tools");

    // -- chat.conf roundtrip -------------------------------------------------
    char cfgdir[PATH_MAX];
    snprintf(cfgdir, sizeof cfgdir, "%s/xdg", home);
    char mk[PATH_MAX];
    snprintf(mk, sizeof mk, "%s/kepler", cfgdir);
    char mk2[PATH_MAX];
    snprintf(mk2, sizeof mk2, "%s", cfgdir);
    mkdir(mk2, 0755);
    mkdir(mk, 0755);
    setenv("XDG_CONFIG_HOME", cfgdir, 1);
    unsetenv("KLLM_CHAT_CONFIG");
    unsetenv("KLLM_CHAT_SYS_CONFIG");

    ChatConfig c;
    chatc_defaults(&c);
    check(c.policy.n == 0, "config: defaults have no policy rules");
    check(chatc_set(&c, "policy", "run_command git * allow") == 0, "config: /set policy accepted");
    check(chatc_set(&c, "policy", "write_file /etc/* deny") == 0, "config: second policy rule accepted");
    check(chatc_set(&c, "policy", "write_file * bogus") != 0, "config: bad policy value rejected");
    check(c.policy.n == 2, "config: rejected value leaves the rule list unchanged");
    check(chatc_save(&c) == 0, "config: save succeeds");

    ChatConfig r;
    chatc_load(&r);
    check(r.policy.n == 2, "config: policy rules reload from chat.conf");
    check(!strcmp(r.policy.v[0].tool, "run_command") &&
          !strcmp(r.policy.v[0].resource, "git *") &&
          r.policy.v[0].effect == TP_ALLOW,
          "config: first rule survives the roundtrip");
    check(!strcmp(r.policy.v[1].tool, "write_file") &&
          !strcmp(r.policy.v[1].resource, "/etc/*") &&
          r.policy.v[1].effect == TP_DENY,
          "config: second rule survives the roundtrip");
    check(tool_policy_decide(&r.policy, "write_file", "/etc/passwd", TP_ASK) == TP_DENY &&
          tool_policy_decide(&r.policy, "run_command", "git status", TP_ASK) == TP_ALLOW,
          "config: reloaded rules evaluate identically");

    FILE *pf = tmpfile();
    if (pf) {
        chatc_print(pf, &r);
        rewind(pf);
        char shown[4096] = "";
        size_t sn = fread(shown, 1, sizeof shown - 1, pf);
        shown[sn] = 0;
        fclose(pf);
        check(strstr(shown, "policy run_command git * allow") &&
              strstr(shown, "policy write_file /etc/* deny"),
              "config: --settings printout shows the policy rules");
    }

    // Clean up the temp tree (only files this test made).
    char path[PATH_MAX];
    snprintf(path, sizeof path, "%s/kepler/chat.conf", cfgdir);
    unlink(path);
    rmdir(mk);
    rmdir(cfgdir);
    rmdir(desk);
    rmdir(home);

    printf("\ntest_tool_policy: passed (%d failures)\n", failures);
    return failures ? 1 : 0;
}
