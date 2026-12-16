// debug_cli.c — see debug_cli.h.
#define _GNU_SOURCE
#include "debug_cli.h"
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
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if (*p == '"' || *p == '\\') { fputc('\\', f); fputc(*p, f); }
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\r') fputs("\\r", f);
        else if (*p == '\t') fputs("\\t", f);
        else if (*p < 0x20) fprintf(f, "\\u%04x", *p);
        else fputc(*p, f);
    }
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

static int cmd_agents(int json) {
    static const char *const agent_tools[] = {
        "read_file", "list_dir", "view_image", "write_file", "run_command", "screenshot"
    };
    static const char *const plan_tools[] = { "read_file", "list_dir", "view_image" };
    if (json) {
        fputs("[{\"id\":\"chat\",\"read_only\":true,\"tools\":[]},", stdout);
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
        fputs("]}]\n", stdout);
        return 0;
    }
    puts("chat   plain conversation, no tools");
    printf("agent  %s\n", "read_file list_dir view_image write_file run_command screenshot");
    printf("plan   %s (read-only)\n", "read_file list_dir view_image");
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
