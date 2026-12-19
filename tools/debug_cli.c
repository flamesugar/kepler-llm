// debug_cli.c — see debug_cli.h.
#define _GNU_SOURCE
#include "debug_cli.h"
#include "kl_util.h"
#include "session_log.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char *home_dir(void) {
    const char *h = getenv("HOME");
    return h && *h ? h : ".";
}

static void json_str(FILE *f, const char *s) {
    fputc('"', f);
    kl_json_fput(f, s);
    fputc('"', f);
}

// <base>/kepler, or an env override. `env_name` is the XDG variable.
static void xdg_kepler(const char *env_name, const char *fallback,
                       char *out, size_t cap) {
    const char *e = getenv(env_name);
    if (e && *e) { snprintf(out, cap, "%s/kepler", e); return; }
    snprintf(out, cap, "%s/%s/kepler", home_dir(), fallback);
}

static void config_file(const char *env_name, const char *name,
                        const char *config_dir, char *out, size_t cap) {
    const char *e = getenv(env_name);
    if (e && *e) { snprintf(out, cap, "%s", e); return; }
    snprintf(out, cap, "%s/%s", config_dir, name);
}

typedef struct {
    const char *key;
    char value[1024];
    int file;          // 1 = a file whose existence matters
} PathRow;

static int cmd_paths(const KeplerConfig *c, int json) {
    char data[1024], cache[1024], config[1024], state[1024];
    xdg_kepler("XDG_DATA_HOME", ".local/share", data, sizeof data);
    xdg_kepler("XDG_CACHE_HOME", ".cache", cache, sizeof cache);
    xdg_kepler("XDG_CONFIG_HOME", ".config", config, sizeof config);
    xdg_kepler("XDG_STATE_HOME", ".local/state", state, sizeof state);
    char tmp[1024], runs[1200], sessions[1200], chatc[1200], mcpc[1200], exe[1200];
    const char *td = getenv("TMPDIR");
    snprintf(tmp, sizeof tmp, "%s", td && *td ? td : "/tmp");
    snprintf(runs, sizeof runs, "%s/runs", data);
    if (slog_default_dir(sessions, sizeof sessions) != 0)
        snprintf(sessions, sizeof sessions, "%s/sessions", data);
    config_file("KLLM_CHAT_CONFIG", "chat.conf", config, chatc, sizeof chatc);
    config_file("KLLM_MCP_CONFIG", "mcp.conf", config, mcpc, sizeof mcpc);
    ssize_t el = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (el > 0) exe[el] = 0; else snprintf(exe, sizeof exe, "kepler");

    PathRow rows[] = {
        { "home",         "",        0 },
        { "data",         "",        0 },
        { "cache",        "",        0 },
        { "config",       "",        0 },
        { "state",        "",        0 },
        { "tmp",          "",        0 },
        { "models",       "",        0 },
        { "runs",         "",        0 },
        { "sessions",     "",        0 },
        { "chat_config",  "",        1 },
        { "mcp_config",   "",        1 },
        { "kepler_config","",        1 },
        { "exe",          "",        0 },
    };
    snprintf(rows[0].value, sizeof rows[0].value, "%s", home_dir());
    snprintf(rows[1].value, sizeof rows[1].value, "%s", data);
    snprintf(rows[2].value, sizeof rows[2].value, "%s", cache);
    snprintf(rows[3].value, sizeof rows[3].value, "%s", config);
    snprintf(rows[4].value, sizeof rows[4].value, "%s", state);
    snprintf(rows[5].value, sizeof rows[5].value, "%s", tmp);
    snprintf(rows[6].value, sizeof rows[6].value, "%s", c->model_dir);
    snprintf(rows[7].value, sizeof rows[7].value, "%s", runs);
    snprintf(rows[8].value, sizeof rows[8].value, "%s", sessions);
    snprintf(rows[9].value, sizeof rows[9].value, "%s", chatc);
    snprintf(rows[10].value, sizeof rows[10].value, "%s", mcpc);
    snprintf(rows[11].value, sizeof rows[11].value, "%s",
             kc_path()[0] ? kc_path() : "~/.config/kepler/kepler.conf");
    snprintf(rows[12].value, sizeof rows[12].value, "%s", exe);

    if (json) {
        fputc('{', stdout);
        for (size_t i = 0; i < sizeof rows / sizeof rows[0]; i++) {
            if (i) fputc(',', stdout);
            json_str(stdout, rows[i].key);
            fputc(':', stdout);
            json_str(stdout, rows[i].value);
        }
        fputs("}\n", stdout);
        return 0;
    }
    for (size_t i = 0; i < sizeof rows / sizeof rows[0]; i++) {
        int missing = rows[i].file && access(rows[i].value, R_OK) != 0;
        printf("%-14s %s%s\n", rows[i].key, rows[i].value,
               missing ? "  (missing)" : "");
    }
    return 0;
}

static int cmd_config(const KeplerConfig *c, int json) {
    const char *path = kc_path()[0] ? kc_path() : "";
    int exists = path[0] && access(path, R_OK) == 0;
    char *text = NULL;
    size_t tn = 0;
    FILE *mem = open_memstream(&text, &tn);
    if (mem) { kc_print(mem, c); fclose(mem); }
    if (json) {
        fputs("{\"path\":", stdout);
        json_str(stdout, path);
        fprintf(stdout, ",\"exists\":%s,\"values\":", exists ? "true" : "false");
        json_str(stdout, text ? text : "");
        fputs("}\n", stdout);
        free(text);
        return 0;
    }
    printf("config %s%s\n", path[0] ? path : "(defaults)",
           path[0] && !exists ? "  (missing)" : "");
    if (text) fputs(text, stdout);
    free(text);
    return 0;
}

// chat.conf paths, mirroring src/chat_config.c without linking the config
// module (which would drag the whole tool layer into the manager CLI).
static void chat_conf_paths(char *sys, size_t scap, char *user, size_t ucap) {
    const char *e = getenv("KLLM_CHAT_SYS_CONFIG");
    snprintf(sys, scap, "%s", e && *e ? e : "/etc/kepler/chat.conf");
    e = getenv("KLLM_CHAT_CONFIG");
    if (e && *e) { snprintf(user, ucap, "%s", e); return; }
    const char *xdg = getenv("XDG_CONFIG_HOME");
    if (xdg && *xdg) snprintf(user, ucap, "%s/kepler/chat.conf", xdg);
    else snprintf(user, ucap, "%s/.config/kepler/chat.conf", home_dir());
}

#define POLICY_MAX_LINES 64
#define POLICY_LINE_MAX  256

typedef struct { char tool[64], pattern[160], effect[16]; } PolicyRow;

// Collect `policy tool pattern effect` lines from one chat.conf. Later files
// are read after earlier ones, matching chatc_load (system, then user).
static int read_policy(const char *path, PolicyRow *rows, int *n, char *files,
                       size_t fcap) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    if (files[0]) { strncat(files, ", ", fcap - strlen(files) - 1); }
    strncat(files, path, fcap - strlen(files) - 1);
    char line[1024];
    int added = 0;
    while (fgets(line, sizeof line, f)) {
        char *s = line;
        while (*s == ' ' || *s == '\t') s++;
        if (strncmp(s, "policy", 6) || (s[6] != ' ' && s[6] != '\t')) continue;
        s += 6;
        while (*s == ' ' || *s == '\t') s++;
        size_t l = strlen(s);
        while (l && (s[l - 1] == '\n' || s[l - 1] == '\r' || s[l - 1] == ' ' ||
                     s[l - 1] == '\t')) s[--l] = 0;
        if (!*s || *n >= POLICY_MAX_LINES) continue;
        PolicyRow *r = &rows[(*n)++];
        snprintf(r->tool, sizeof r->tool, "%s", s);
        char *sp = strchr(r->tool, ' ');
        if (!sp) sp = strchr(r->tool, '\t');
        if (sp) { *sp = 0; snprintf(r->pattern, sizeof r->pattern, "%s", sp + 1); }
        char *eff = strrchr(r->pattern, ' ');
        if (!eff) eff = strrchr(r->pattern, '\t');
        if (eff) { *eff = 0; snprintf(r->effect, sizeof r->effect, "%s", eff + 1); }
        added++;
    }
    fclose(f);
    return added;
}

static int cmd_agents(int json) {
    static const char *const agent_tools[] = {
        "read_file", "list_dir", "view_image", "write_file", "run_command",
        "screenshot", "active_window", "clipboard_read", "clipboard_write",
        "type_text", "press_key", "mouse"
    };
    static const char *const plan_tools[] = {
        "read_file", "list_dir", "view_image", "find_files", "search_text",
        "fetch_url", "web_search", "read_page", "memory_recall",
        "schedule_list", "check_command", "system_info", "list_processes",
        "list_windows", "active_window", "clipboard_read"
    };
    static const char plan_names[] =
        "read_file list_dir view_image find_files search_text fetch_url "
        "web_search read_page memory_recall schedule_list check_command "
        "system_info list_processes list_windows active_window clipboard_read";
    static PolicyRow rows[POLICY_MAX_LINES];
    char sys[1024], user[1024], files[2200] = "";
    chat_conf_paths(sys, sizeof sys, user, sizeof user);
    int nr = 0;
    read_policy(sys, rows, &nr, files, sizeof files);
    read_policy(user, rows, &nr, files, sizeof files);
    if (json) {
        fputs("{\"agents\":[{\"id\":\"chat\",\"read_only\":true,\"tools\":[]},", stdout);
        fputs("{\"id\":\"agent\",\"read_only\":false,\"tools\":[", stdout);
        for (size_t i = 0; i < sizeof agent_tools / sizeof agent_tools[0]; i++) {
            if (i) fputc(',', stdout);
            json_str(stdout, agent_tools[i]);
        }
        fputs("]},{\"id\":\"plan\",\"read_only\":true,\"tools\":[", stdout);
        for (size_t i = 0; i < sizeof plan_tools / sizeof plan_tools[0]; i++) {
            if (i) fputc(',', stdout);
            json_str(stdout, plan_tools[i]);
        }
        fputs("]}],\"policy\":[", stdout);
        for (int i = 0; i < nr; i++) {
            if (i) fputc(',', stdout);
            fputs("{\"tool\":", stdout);
            json_str(stdout, rows[i].tool);
            fputs(",\"pattern\":", stdout);
            json_str(stdout, rows[i].pattern);
            fputs(",\"effect\":", stdout);
            json_str(stdout, rows[i].effect);
            fputc('}', stdout);
        }
        fputs("],\"policy_files\":", stdout);
        json_str(stdout, files);
        fputs("}\n", stdout);
        return 0;
    }
    puts("chat   plain conversation, no tools");
    printf("agent  %s\n", "read_file list_dir view_image write_file run_command "
           "screenshot active_window clipboard_read clipboard_write type_text "
           "press_key mouse");
    printf("plan   %s (read-only)\n", plan_names);
    if (!nr) puts("policy none (read tools allow, write/exec/MCP ask)");
    else {
        printf("policy from %s (later rules win):\n", files);
        for (int i = 0; i < nr; i++)
            printf("  %-5s %-16s %s\n", rows[i].effect, rows[i].tool, rows[i].pattern);
    }
    return 0;
}

int debug_cmd(int argc, char **argv, const KeplerConfig *c, int json) {
    const char *sub = argc > 0 ? argv[0] : "paths";
    if (!strcmp(sub, "paths") || !strcmp(sub, "path")) return cmd_paths(c, json);
    if (!strcmp(sub, "config") || !strcmp(sub, "cfg")) return cmd_config(c, json);
    if (!strcmp(sub, "agents") || !strcmp(sub, "agent")) return cmd_agents(json);
    fprintf(stderr, "usage: kepler debug paths|config|agents [--json]\n");
    return 1;
}
