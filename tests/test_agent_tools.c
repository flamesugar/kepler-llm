// test_agent_tools — argument parsing and the local tools, no model needed.
#include "agent_tools.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int failures = 0;

static void check(int cond, const char *what) {
    printf("%-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) failures++;
}

static int has(const char *s, const char *sub) {
    return s && strstr(s, sub) != NULL;
}

int main(void) {
    char dir[] = "/tmp/kepler-agent-XXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    char file[512], missing[512], bin[512], sub[512];
    snprintf(file, sizeof file, "%s/note.txt", dir);
    snprintf(missing, sizeof missing, "%s/nope.txt", dir);
    snprintf(bin, sizeof bin, "%s/blob.bin", dir);
    snprintf(sub, sizeof sub, "%s/sub", dir);
    mkdir(sub, 0755);

    FILE *f = fopen(file, "wb");
    fputs("alpha\nbeta\ngamma\ndelta\n", f);
    fclose(f);
    f = fopen(bin, "wb");
    fwrite("ab\0cd", 1, 5, f);
    fclose(f);

    char out[128];
    check(agent_arg_str("{\"path\":\"a b\",\"x\":1}", "path", out, sizeof out) == 0 &&
          !strcmp(out, "a b"), "arg: quoted string");
    check(agent_arg_str("{\"content\":\"line1\\nline2\\t\\\\\\\"\"}", "content", out, sizeof out) == 0 &&
          !strcmp(out, "line1\nline2\t\\\""), "arg: escapes decoded");
    check(agent_arg_int("{\"limit\":\"25\"}", "limit", 7) == 25, "arg: quoted integer");
    check(agent_arg_int("{\"limit\":25}", "limit", 7) == 25, "arg: bare integer");
    check(agent_arg_int("{\"other\":1}", "limit", 7) == 7, "arg: missing uses default");
    check(agent_arg_str("{\"other\":\"x\"}", "path", out, sizeof out) == -1, "arg: missing string fails");
    char *dup = agent_arg_dup("{\"path\":\"x/y\"}", "path");
    check(dup && !strcmp(dup, "x/y"), "arg: dup");
    free(dup);

    AgentToolSet all = agent_tools(0), plan = agent_tools(1);
    check(all.n == 6 && plan.n == 3, "tools: agent has 6, plan has 3");
    check(!strcmp(plan.v[0].name, "read_file") && !strcmp(plan.v[1].name, "list_dir") &&
          !strcmp(plan.v[2].name, "view_image"),
          "tools: plan is read-only subset");
    check(agent_tool_needs_approval("write_file") &&
          agent_tool_needs_approval("run_command") &&
          !agent_tool_needs_approval("read_file") &&
          !agent_tool_needs_approval("list_dir"), "tools: approval policy");

    char args[1024];
    snprintf(args, sizeof args, "{\"path\":\"%s\"}", file);
    char *res = NULL;
    check(agent_tool_run("read_file", args, &res) == 0 && has(res, "     1\talpha") &&
          has(res, "     4\tdelta"), "read_file: numbered lines");
    free(res); res = NULL;

    snprintf(args, sizeof args, "{\"path\":\"%s\",\"offset\":\"2\",\"limit\":2}", file);
    check(agent_tool_run("read_file", args, &res) == 0 && has(res, "beta") &&
          has(res, "gamma") && !has(res, "alpha") && has(res, "truncated"),
          "read_file: offset and limit");
    free(res); res = NULL;

    snprintf(args, sizeof args, "{\"path\":\"%s\"}", bin);
    check(agent_tool_run("read_file", args, &res) == -1 && has(res, "binary"),
          "read_file: rejects binary");
    free(res); res = NULL;

    snprintf(args, sizeof args, "{\"path\":\"%s\"}", missing);
    check(agent_tool_run("read_file", args, &res) == -1 && has(res, "cannot open"),
          "read_file: missing file is an error");
    free(res); res = NULL;

    snprintf(args, sizeof args, "{\"path\":\"%s\"}", dir);
    check(agent_tool_run("list_dir", args, &res) == 0 && has(res, "note.txt") &&
          has(res, "sub/") && !has(res, "../"), "list_dir: files and directories");
    free(res); res = NULL;

    char created[512];
    snprintf(created, sizeof created, "%s/created.txt", dir);
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"content\":\"one\\ntwo\\n\"}", created);
    check(agent_tool_run("write_file", args, &res) == 0 && has(res, "wrote 8 bytes"),
          "write_file: writes content");
    free(res); res = NULL;
    f = fopen(created, "rb");
    char got[64] = "";
    if (f) { size_t n = fread(got, 1, sizeof got - 1, f); got[n] = 0; fclose(f); }
    check(!strcmp(got, "one\ntwo\n"), "write_file: bytes round-trip");

    check(agent_tool_run("run_command", "{\"command\":\"printf hi; exit 3\"}", &res) == -1 &&
          has(res, "hi") && has(res, "exit: 3"), "run_command: output and exit code");
    free(res); res = NULL;

    check(agent_tool_run("run_command", "{\"command\":\"printf ok\"}", &res) == 0 &&
          has(res, "ok") && has(res, "exit: 0"), "run_command: success");
    free(res); res = NULL;

    // A model emits `cd /path/with spaces && ...` without quotes; the shell
    // must still enter the directory instead of splitting the path.
    char spaced[512];
    snprintf(spaced, sizeof spaced, "%s/my dir", dir);
    mkdir(spaced, 0755);
    snprintf(args, sizeof args,
             "{\"command\":\"cd %s && pwd\"}", spaced);
    check(agent_tool_run("run_command", args, &res) == 0 &&
          has(res, spaced), "run_command: quotes a cd path with spaces");
    free(res); res = NULL;
    snprintf(args, sizeof args,
             "{\"command\":\"cd \\\"%s\\\" && pwd\"}", spaced);
    check(agent_tool_run("run_command", args, &res) == 0 &&
          has(res, spaced), "run_command: keeps an already quoted cd path");
    free(res); res = NULL;

    volatile sig_atomic_t flag = 1;
    agent_tools_set_interrupt(&flag);
    check(agent_tool_run("run_command", "{\"command\":\"sleep 5\"}", &res) == -1 &&
          has(res, "interrupted"), "run_command: interrupt kills the child");
    agent_tools_set_interrupt(NULL);
    free(res); res = NULL;

    check(agent_tool_run("no_such_tool", "{}", &res) == -1 && has(res, "unknown tool"),
          "dispatch: unknown tool");
    free(res); res = NULL;

    char *sum = agent_tool_summary("read_file", args);
    check(sum != NULL, "summary: allocates");
    free(sum);

    // Desktop alias and ~ expansion follow the configured XDG desktop dir.
    char home[] = "/tmp/kepler-agent-home-XXXXXX";
    if (mkdtemp(home)) {
        char cfgdir[512], desk[512], xdg[512], alias[512], tilde[512];
        snprintf(cfgdir, sizeof cfgdir, "%s/.config", home);
        mkdir(cfgdir, 0755);
        snprintf(cfgdir, sizeof cfgdir, "%s/.config/user-dirs.dirs", home);
        FILE *cf = fopen(cfgdir, "w");
        if (cf) { fputs("XDG_DESKTOP_DIR=\"$HOME/MyDesk\"\n", cf); fclose(cf); }
        snprintf(desk, sizeof desk, "%s/MyDesk", home);
        mkdir(desk, 0755);
        const char *old_home = getenv("HOME");
        char *saved_home = old_home ? strdup(old_home) : NULL;
        setenv("HOME", home, 1);
        char dout[512] = "";
        check(agent_desktop_dir(dout, sizeof dout) == 0 && !strcmp(dout, desk),
              "desktop: reads XDG user-dirs.dirs");
        snprintf(xdg, sizeof xdg, "%s", desk);
        snprintf(alias, sizeof alias, "%s/alias.txt", xdg);
        snprintf(args, sizeof args, "{\"path\":\"Desktop/alias.txt\",\"content\":\"hi\"}");
        check(agent_tool_run("write_file", args, &res) == 0 && has(res, alias),
              "write_file: Desktop alias resolves to XDG desktop");
        free(res); res = NULL;
        char ru_alias[512];
        snprintf(ru_alias, sizeof ru_alias, "%s/ru.txt", xdg);
        snprintf(args, sizeof args, "{\"path\":\"Рабочий стол/ru.txt\",\"content\":\"ok\"}");
        check(agent_tool_run("write_file", args, &res) == 0 && has(res, ru_alias),
              "write_file: Russian desktop alias resolves too");
        free(res); res = NULL;
        snprintf(tilde, sizeof tilde, "%s/tilde.txt", home);
        snprintf(args, sizeof args, "{\"path\":\"~/tilde.txt\",\"content\":\"ok\"}");
        check(agent_tool_run("write_file", args, &res) == 0 && has(res, tilde),
              "write_file: ~/ expands to HOME");
        free(res); res = NULL;
        if (saved_home) { setenv("HOME", saved_home, 1); free(saved_home); }
        else unsetenv("HOME");
        unlink(alias); unlink(ru_alias); unlink(tilde);
        unlink(cfgdir);   // ~/.config/user-dirs.dirs
        rmdir(desk);
        snprintf(cfgdir, sizeof cfgdir, "%s/.config", home);
        rmdir(cfgdir); rmdir(home);
    }

    // Shell redirection must not overwrite an existing screenshot/image.
    char img[512];
    snprintf(img, sizeof img, "%s/shot.png", dir);
    f = fopen(img, "wb");
    if (f) { fputs("PNGDATA", f); fclose(f); }
    snprintf(args, sizeof args, "{\"command\":\"echo hi > %s\"}", img);
    check(agent_tool_run("run_command", args, &res) == -1 &&
          has(res, "refusing to overwrite"), "run_command: refuses image overwrite");
    free(res); res = NULL;
    char imgdata[32] = "";
    f = fopen(img, "rb");
    if (f) { size_t n = fread(imgdata, 1, sizeof imgdata - 1, f); imgdata[n] = 0; fclose(f); }
    check(!strcmp(imgdata, "PNGDATA"), "run_command: image stayed intact");
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"content\":\"OVERWRITE\"}", img);
    check(agent_tool_run("write_file", args, &res) == -1 &&
          has(res, "refusing to overwrite existing image"),
          "write_file: refuses image overwrite");
    free(res); res = NULL;
    imgdata[0] = 0;
    f = fopen(img, "rb");
    if (f) { size_t n = fread(imgdata, 1, sizeof imgdata - 1, f); imgdata[n] = 0; fclose(f); }
    check(!strcmp(imgdata, "PNGDATA"), "write_file: image stayed intact");
    unlink(img);

    unlink(file); unlink(bin); unlink(created); rmdir(sub); rmdir(spaced); rmdir(dir);
    printf("\nagent tools: %s (%d failures)\n", failures ? "FAILED" : "all checks passed", failures);
    return failures ? 1 : 0;
}
