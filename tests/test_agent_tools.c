// test_agent_tools — argument parsing and the local tools, no model needed.
#include "agent_tools.h"
#include <dirent.h>
#include <limits.h>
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

static void remove_tree(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (d) {
            struct dirent *de;
            while ((de = readdir(d))) {
                if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
                    continue;
                char child[PATH_MAX];
                if (snprintf(child, sizeof child, "%s/%s", path, de->d_name) <
                    (int)sizeof child)
                    remove_tree(child);
            }
            closedir(d);
        }
        rmdir(path);
    } else {
        unlink(path);
    }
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
    check(all.n == 26 && plan.n == 3, "tools: agent has 26, plan has 3");
    check(!strcmp(plan.v[0].name, "read_file") && !strcmp(plan.v[1].name, "list_dir") &&
          !strcmp(plan.v[2].name, "view_image"),
          "tools: plan is read-only subset");
    check(agent_tool_needs_approval("write_file") &&
          agent_tool_needs_approval("run_command") &&
          agent_tool_needs_approval("clipboard_read") &&
          agent_tool_needs_approval("clipboard_write") &&
          agent_tool_needs_approval("type_text") &&
          agent_tool_needs_approval("press_key") &&
          agent_tool_needs_approval("mouse") &&
          agent_tool_needs_approval("open") &&
          agent_tool_needs_approval("volume") &&
          agent_tool_needs_approval("player") &&
          agent_tool_needs_approval("brightness") &&
          agent_tool_needs_approval("notify") &&
          agent_tool_needs_approval("window") &&
          agent_tool_needs_approval("kill_process") &&
          !agent_tool_needs_approval("list_windows") &&
          !agent_tool_needs_approval("list_processes") &&
          !agent_tool_needs_approval("system_info") &&
          !agent_tool_needs_approval("read_file") &&
          !agent_tool_needs_approval("list_dir") &&
          !agent_tool_needs_approval("find_files") &&
          !agent_tool_needs_approval("search_text") &&
          !agent_tool_needs_approval("fetch_url") &&
          !agent_tool_needs_approval("web_search") &&
          !agent_tool_needs_approval("active_window") &&
          !agent_tool_needs_approval("screenshot"), "tools: approval policy");

    char args[1024];
    snprintf(args, sizeof args, "{\"path\":\"%s\"}", file);
    char *res = NULL;
    check(agent_tool_run("system_info", "{}", &res) == 0 &&
          has(res, "host: ") && has(res, "os: ") && has(res, "kernel: ") &&
          has(res, "uptime: ") && has(res, "load: ") && has(res, "memory: ") &&
          has(res, "disk ") && has(res, "time: "),
          "tools: system_info reports native host facts");
    free(res); res = NULL;
    check(agent_tool_run("list_processes", "{\"limit\":1}", &res) == 0 &&
          has(res, "processes: ") && has(res, "top 1 by memory") &&
          has(res, "MiB"),
          "tools: list_processes reports top processes natively");
    free(res); res = NULL;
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

    char report[512], cyr[512];
    snprintf(report, sizeof report, "%s/report.txt", sub);
    f = fopen(report, "wb");
    if (f) {
        fputs("first report line\nnothing here\nSecond REPORT line\n", f);
        fclose(f);
    }
    snprintf(cyr, sizeof cyr, "%s/Отчёт.txt", sub);
    f = fopen(cyr, "wb");
    if (f) { fputs("Итоговый Отчёт\n", f); fclose(f); }
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"REPORT\"}", dir);
    check(agent_tool_run("find_files", args, &res) == 0 &&
          has(res, "find: 1 matches for \"REPORT\"") &&
          has(res, "sub/report.txt"),
          "find_files: recursive case-insensitive path match");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"отчёт\"}", dir);
    check(agent_tool_run("find_files", args, &res) == 0 &&
          has(res, "sub/Отчёт.txt"),
          "find_files: Cyrillic case folding");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"txt\",\"limit\":1}", dir);
    check(agent_tool_run("find_files", args, &res) == 0 &&
          has(res, "find: ") && has(res, "[truncated]"),
          "find_files: limit truncates matches");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"zzz\"}", dir);
    check(agent_tool_run("find_files", args, &res) == 0 &&
          has(res, "No paths matching"),
          "find_files: reports no matches");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\"}", dir);
    check(agent_tool_run("find_files", args, &res) == -1 &&
          has(res, "needs a non-empty \"query\""),
          "find_files: requires a query");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"x\"}", missing);
    check(agent_tool_run("find_files", args, &res) == -1 &&
          has(res, "cannot open directory"),
          "find_files: missing directory is an error");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"x\"}", file);
    check(agent_tool_run("find_files", args, &res) == -1 &&
          has(res, "not a directory"),
          "find_files: a file path is not a directory");
    free(res); res = NULL;

    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"report\"}", dir);
    check(agent_tool_run("search_text", args, &res) == 0 &&
          has(res, "search: 2 matches for \"report\"") &&
          has(res, "sub/report.txt:1: first report line") &&
          has(res, "sub/report.txt:3: Second REPORT line"),
          "search_text: recursive case-insensitive line matches");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"отчёт\"}", dir);
    check(agent_tool_run("search_text", args, &res) == 0 &&
          has(res, "sub/Отчёт.txt:1: Итоговый Отчёт"),
          "search_text: Cyrillic case folding in contents");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"report\",\"limit\":1}", dir);
    check(agent_tool_run("search_text", args, &res) == 0 &&
          has(res, "search: 2 matches") && has(res, "[truncated]") &&
          has(res, "first report line") && !has(res, "Second REPORT line"),
          "search_text: limit truncates matches");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"ab\"}", dir);
    check(agent_tool_run("search_text", args, &res) == 0 &&
          has(res, "No text matching") && !has(res, "blob.bin"),
          "search_text: skips binary files");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\"}", dir);
    check(agent_tool_run("search_text", args, &res) == -1 &&
          has(res, "needs a non-empty \"query\""),
          "search_text: requires a query");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"x\"}", missing);
    check(agent_tool_run("search_text", args, &res) == -1 &&
          has(res, "cannot open directory"),
          "search_text: missing directory is an error");
    free(res); res = NULL;
    snprintf(args, sizeof args, "{\"path\":\"%s\",\"query\":\"x\"}", file);
    check(agent_tool_run("search_text", args, &res) == -1 &&
          has(res, "not a directory"),
          "search_text: a file path is not a directory");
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

    // ---- desktop tools with fake PATH backends -----------------------------
    char dtmp[] = "/tmp/kepler-desk-XXXXXX";
    if (mkdtemp(dtmp)) {
        char db[512], logf[512];
        snprintf(db, sizeof db, "%s/bin", dtmp);
        mkdir(db, 0755);
        snprintf(logf, sizeof logf, "%s/log", dtmp);
        const char *old_path = getenv("PATH");
        const char *old_disp = getenv("DISPLAY");
        const char *old_way = getenv("WAYLAND_DISPLAY");

        char pathbuf[768];
        snprintf(pathbuf, sizeof pathbuf, "%s", db);
        setenv("PATH", pathbuf, 1);
        unsetenv("WAYLAND_DISPLAY");
        setenv("DISPLAY", ":99", 1);

        check(agent_tool_run("active_window", "{}", &res) == -1 &&
              has(res, "cannot detect the active window"),
              "desktop: active_window reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("type_text", "{\"text\":\"hi\"}", &res) == -1 &&
              has(res, "no keyboard injection tool"),
              "desktop: type_text reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("clipboard_read", "{}", &res) == -1 &&
              has(res, "no clipboard reader"),
              "desktop: clipboard_read reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("open", "{\"target\":\"https://example.com\"}", &res) == -1 &&
              has(res, "no desktop opener"),
              "desktop: open reports missing opener");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{}", &res) == -1 &&
              has(res, "no volume backend"),
              "desktop: volume reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("player", "{}", &res) == -1 &&
              has(res, "no media player controller"),
              "desktop: player reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{}", &res) == -1 &&
              has(res, "no brightness backend"),
              "desktop: brightness reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("notify", "{\"body\":\"hi\"}", &res) == -1 &&
              has(res, "no notification sender"),
              "desktop: notify reports missing backend");
        free(res); res = NULL;
        check(agent_tool_run("list_windows", "{}", &res) == -1 &&
              has(res, "no window manager backend"),
              "desktop: list_windows reports missing backend");
        free(res); res = NULL;

        const char *xdo =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  getactivewindow) echo 123 ;;\n"
            "  getwindowname) if [ \"$2\" = \"456\" ]; then echo \"Fake Terminal\"; else echo \"Fake Editor\"; fi ;;\n"
            "  getwindowgeometry) printf 'X=10\\nY=20\\nWIDTH=800\\nHEIGHT=600\\n' ;;\n"
            "  search) printf '123\\n456\\n' ;;\n"
            "  windowactivate) exit 0 ;;\n"
            "  windowclose) exit 0 ;;\n"
            "  type) exit 0 ;;\n"
            "  key) exit 0 ;;\n"
            "  mousemove) exit 0 ;;\n"
            "  click) exit 0 ;;\n"
            "esac\n";
        char pth[600];
        snprintf(pth, sizeof pth, "%s/xdotool", db);
        f = fopen(pth, "w");
        if (f) { fputs(xdo, f); fclose(f); chmod(pth, 0755); }

        const char *xcl =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$*\" in\n"
            "  *\"-o\"*) echo \"fake clipboard\" ;;\n"
            "  *\"-in\"*) /bin/cat > \"$KEPLER_DESK_CLIP\" ;;\n"
            "esac\n";
        snprintf(pth, sizeof pth, "%s/xclip", db);
        f = fopen(pth, "w");
        if (f) { fputs(xcl, f); fclose(f); chmod(pth, 0755); }

        const char *imp =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "for a in \"$@\"; do last=\"$a\"; done\n"
            "echo PNGDATA > \"$last\"\n";
        snprintf(pth, sizeof pth, "%s/import", db);
        f = fopen(pth, "w");
        if (f) { fputs(imp, f); fclose(f); chmod(pth, 0755); }

        const char *xopen =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "exit 0\n";
        snprintf(pth, sizeof pth, "%s/xdg-open", db);
        f = fopen(pth, "w");
        if (f) { fputs(xopen, f); fclose(f); chmod(pth, 0755); }
        snprintf(pth, sizeof pth, "%s/import", db);   // keep for later unlink

        const char *wp =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  get-volume) echo \"Volume: 0.35 [MUTED]\" ;;\n"
            "esac\n";
        const char *pl =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  status) echo \"Playing\" ;;\n"
            "  metadata) echo \"Fake Artist - Fake Song\" ;;\n"
            "esac\n";
        const char *br =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  get) echo 120 ;;\n"
            "  max) echo 240 ;;\n"
            "esac\n";
        const char *nt =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "exit 0\n";
        char wpp[600], pap[600], plp[600], brp[600], ntp[600];
        snprintf(wpp, sizeof wpp, "%s/wpctl", db);
        f = fopen(wpp, "w");
        if (f) { fputs(wp, f); fclose(f); chmod(wpp, 0755); }
        snprintf(plp, sizeof plp, "%s/playerctl", db);
        f = fopen(plp, "w");
        if (f) { fputs(pl, f); fclose(f); chmod(plp, 0755); }
        snprintf(brp, sizeof brp, "%s/brightnessctl", db);
        f = fopen(brp, "w");
        if (f) { fputs(br, f); fclose(f); chmod(brp, 0755); }
        snprintf(ntp, sizeof ntp, "%s/notify-send", db);
        f = fopen(ntp, "w");
        if (f) { fputs(nt, f); fclose(f); chmod(ntp, 0755); }

        const char *xp =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "if [ \"$2\" = \"123\" ]; then\n"
            "  echo 'WM_CLASS(STRING) = \"fake-editor\", \"FakeEditor\"'\n"
            "else\n"
            "  echo 'WM_CLASS(STRING) = \"terminal\", \"Terminal\"'\n"
            "fi\n";
        const char *hp =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  clients) echo '[{\"address\": \"0xabc\", \"class\": \"firefox\", "
            "\"title\": \"Docs - Firefox\"},{\"address\": \"0xdef\", "
            "\"class\": \"kitty\", \"title\": \"shell\"}]' ;;\n"
            "  dispatch) exit 0 ;;\n"
            "esac\n";
        char xpp[600], hyp[600];
        snprintf(xpp, sizeof xpp, "%s/xprop", db);
        f = fopen(xpp, "w");
        if (f) { fputs(xp, f); fclose(f); chmod(xpp, 0755); }
        snprintf(hyp, sizeof hyp, "%s/hyprctl", db);
        f = fopen(hyp, "w");
        if (f) { fputs(hp, f); fclose(f); chmod(hyp, 0755); }

        setenv("KEPLER_DESK_LOG", logf, 1);
        char clipf[512];
        snprintf(clipf, sizeof clipf, "%s/clip", dtmp);
        setenv("KEPLER_DESK_CLIP", clipf, 1);

        check(agent_tool_run("active_window", "{}", &res) == 0 &&
              has(res, "Fake Editor") && has(res, "geometry: x=10 y=20 800x600") &&
              has(res, "source: x11"),
              "desktop: active_window parses xdotool output");
        free(res); res = NULL;

        check(agent_tool_run("clipboard_read", "{}", &res) == 0 &&
              has(res, "fake clipboard"), "desktop: clipboard_read via xclip");
        free(res); res = NULL;
        check(agent_tool_run("clipboard_write", "{\"text\":\"hello clip\"}", &res) == 0,
              "desktop: clipboard_write succeeds");
        free(res); res = NULL;
        f = fopen(clipf, "rb");
        char cb[64] = "";
        if (f) { size_t n = fread(cb, 1, sizeof cb - 1, f); cb[n] = 0; fclose(f); }
        check(!strcmp(cb, "hello clip"), "desktop: clipboard_write sends text");

        check(agent_tool_run("type_text", "{\"text\":\"hello world\"}", &res) == 0,
              "desktop: type_text succeeds");
        free(res); res = NULL;
        check(agent_tool_run("press_key", "{\"key\":\"ctrl+l\"}", &res) == 0,
              "desktop: press_key succeeds");
        free(res); res = NULL;
        check(agent_tool_run("mouse", "{\"action\":\"click\",\"x\":15,\"y\":25}", &res) == 0,
              "desktop: mouse click succeeds");
        free(res); res = NULL;
        check(agent_tool_run("mouse", "{\"action\":\"scroll\",\"amount\":-2}", &res) == 0,
              "desktop: mouse scroll succeeds");
        free(res); res = NULL;
        check(agent_tool_run("open", "{\"target\":\"https://example.com/a b\"}", &res) == 0 &&
              has(res, "Opened https://example.com/a b"),
              "desktop: open launches a URL");
        free(res); res = NULL;
        check(agent_tool_run("open", "{\"target\":\"Desktop/note.txt\"}", &res) == 0 &&
              has(res, "Opened ") && has(res, "note.txt"),
              "desktop: open expands Desktop paths");
        free(res); res = NULL;

        check(agent_tool_run("volume", "{}", &res) == 0 &&
              has(res, "Volume: 35% (muted)"),
              "desktop: volume get parses wpctl");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"set\",\"percent\":60}", &res) == 0 &&
              has(res, "Volume: 35% (muted)"),
              "desktop: volume set succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"up\",\"step\":7}", &res) == 0,
              "desktop: volume up succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"down\"}", &res) == 0,
              "desktop: volume down succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"mute\"}", &res) == 0 &&
              has(res, "Volume: 35% (muted)"),
              "desktop: volume mute succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"unmute\"}", &res) == 0 &&
              has(res, "Volume: 35% (muted)"),
              "desktop: volume unmute succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"toggle\"}", &res) == 0 &&
              has(res, "Volume: 35% (muted)"),
              "desktop: volume toggle succeeds");
        free(res); res = NULL;

        check(agent_tool_run("player", "{}", &res) == 0 &&
              has(res, "Media: Playing - Fake Artist - Fake Song"),
              "desktop: player status includes metadata");
        free(res); res = NULL;
        check(agent_tool_run("player", "{\"action\":\"play-pause\"}", &res) == 0 &&
              has(res, "Media: Playing"),
              "desktop: player action reports status");
        free(res); res = NULL;
        check(agent_tool_run("player", "{\"action\":\"next\"}", &res) == 0,
              "desktop: player next succeeds");
        free(res); res = NULL;

        check(agent_tool_run("brightness", "{}", &res) == 0 &&
              has(res, "Brightness: 50%"),
              "desktop: brightness get parses brightnessctl");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"set\",\"percent\":70}", &res) == 0 &&
              has(res, "Brightness: 50%"),
              "desktop: brightness set succeeds");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"up\",\"step\":10}", &res) == 0,
              "desktop: brightness up succeeds");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"down\"}", &res) == 0,
              "desktop: brightness down succeeds");
        free(res); res = NULL;

        check(agent_tool_run("notify", "{\"title\":\"Build\",\"body\":\"finished\"}", &res) == 0 &&
              has(res, "Notification sent."),
              "desktop: notify sends title and body");
        free(res); res = NULL;
        check(agent_tool_run("notify", "{\"body\":\"ping\"}", &res) == 0,
              "desktop: notify uses the default title");
        free(res); res = NULL;

        check(agent_tool_run("list_windows", "{}", &res) == 0 &&
              has(res, "- Fake Editor [FakeEditor] (123)") &&
              has(res, "- Fake Terminal [Terminal] (456)"),
              "desktop: list_windows parses xdotool windows");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"focus\",\"match\":\"terminal\"}", &res) == 0 &&
              has(res, "Focused Fake Terminal."),
              "desktop: window focus matches the app class");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"close\"}", &res) == 0 &&
              has(res, "Closed the active window."),
              "desktop: window close closes the active window");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"close\",\"match\":\"terminal\"}", &res) == 0 &&
              has(res, "Closed Fake Terminal."),
              "desktop: window close matches a title");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"focus\",\"match\":\"missing\"}", &res) == -1 &&
              has(res, "no window matching"),
              "desktop: window reports a missing match");
        free(res); res = NULL;

        // Hyprland backend (JSON clients + dispatch) under a Wayland session.
        setenv("WAYLAND_DISPLAY", "wayland-test", 1);
        check(agent_tool_run("list_windows", "{}", &res) == 0 &&
              has(res, "- Docs - Firefox [firefox] (0xabc)") &&
              has(res, "- shell [kitty] (0xdef)"),
              "desktop: list_windows parses hyprctl clients");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"focus\",\"match\":\"firefox\"}", &res) == 0 &&
              has(res, "Focused Docs - Firefox."),
              "desktop: hyprctl focuswindow by address");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"close\",\"match\":\"kitty\"}", &res) == 0 &&
              has(res, "Closed shell."),
              "desktop: hyprctl closewindow by address");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"next\"}", &res) == 0,
              "desktop: hyprctl cycles to the next window");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"prev\"}", &res) == 0,
              "desktop: hyprctl cycles to the previous window");
        free(res); res = NULL;
        unsetenv("WAYLAND_DISPLAY");

        f = fopen(logf, "rb");
        char lg[4096] = "";
        if (f) { size_t n = fread(lg, 1, sizeof lg - 1, f); lg[n] = 0; fclose(f); }
        check(has(lg, "type --delay 12 -- hello world") &&
              has(lg, "key ctrl+l") &&
              has(lg, "mousemove 15 25") &&
              has(lg, "click --repeat 1 1") &&
              has(lg, "click --repeat 2 5") &&
              has(lg, "https://example.com/a b") &&
              has(lg, "note.txt") &&
              has(lg, "set-volume --limit 1.0 @DEFAULT_AUDIO_SINK@ 60%") &&
              has(lg, "set-volume --limit 1.0 @DEFAULT_AUDIO_SINK@ 7%+") &&
              has(lg, "set-volume --limit 1.0 @DEFAULT_AUDIO_SINK@ 5%-") &&
              has(lg, "set-mute @DEFAULT_AUDIO_SINK@ 1") &&
              has(lg, "set-mute @DEFAULT_AUDIO_SINK@ 0") &&
              has(lg, "set-mute @DEFAULT_AUDIO_SINK@ toggle") &&
              has(lg, "status") &&
              has(lg, "metadata --format {{artist}} - {{title}}") &&
              has(lg, "play-pause") && has(lg, "next") &&
              has(lg, "set 70%") && has(lg, "set 10%+") && has(lg, "set 5%-") &&
              has(lg, "--app-name=Kepler -- Build finished") &&
              has(lg, "--app-name=Kepler -- Kepler ping") &&
              has(lg, "windowactivate 456") &&
              has(lg, "windowclose 123") &&
              has(lg, "windowclose 456") &&
              has(lg, "-id 123 WM_CLASS") &&
              has(lg, "dispatch focuswindow address:0xabc") &&
              has(lg, "dispatch closewindow address:0xdef") &&
              has(lg, "dispatch cyclenext") &&
              has(lg, "dispatch cyclenext prev"),
              "desktop: input, volume, media, browser, notify and window helpers pass arguments");

        check(agent_tool_run("open", "{}", &res) == -1 &&
              has(res, "needs a non-empty"), "desktop: open validates target");
        free(res); res = NULL;
        check(agent_tool_run("open", "{\"target\":\"--bogus\"}", &res) == -1 &&
              has(res, "must not start with"), "desktop: open rejects options");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"set\"}", &res) == -1 &&
              has(res, "percent 0..100"), "desktop: volume validates percent");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"set\",\"percent\":150}", &res) == -1 &&
              has(res, "percent 0..100"), "desktop: volume rejects out of range");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"jump\"}", &res) == -1 &&
              has(res, "unsupported volume action"),
              "desktop: volume validates action");
        free(res); res = NULL;
        check(agent_tool_run("player", "{\"action\":\"jump\"}", &res) == -1 &&
              has(res, "unsupported media action"),
              "desktop: player validates action");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"set\"}", &res) == -1 &&
              has(res, "percent 0..100"), "desktop: brightness validates percent");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"set\",\"percent\":150}", &res) == -1 &&
              has(res, "percent 0..100"), "desktop: brightness rejects out of range");
        free(res); res = NULL;
        check(agent_tool_run("brightness", "{\"action\":\"jump\"}", &res) == -1 &&
              has(res, "unsupported brightness action"),
              "desktop: brightness validates action");
        free(res); res = NULL;
        check(agent_tool_run("notify", "{}", &res) == -1 &&
              has(res, "needs a non-empty"), "desktop: notify validates body");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"focus\"}", &res) == -1 &&
              has(res, "needs a non-empty \"match\""),
              "desktop: window focus requires match");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"jump\"}", &res) == -1 &&
              has(res, "unsupported window action"),
              "desktop: window validates action");
        free(res); res = NULL;
        check(agent_tool_run("window", "{\"action\":\"next\"}", &res) == -1 &&
              has(res, "not supported on X11"),
              "desktop: window next honestly unsupported on X11");
        free(res); res = NULL;
        check(agent_tool_run("kill_process", "{\"pid\":1}", &res) == -1 &&
              has(res, "pid greater than 1"),
              "processes: kill_process refuses PID 1");
        free(res); res = NULL;
        check(agent_tool_run("kill_process", "{}", &res) == -1 &&
              has(res, "pid greater than 1"),
              "processes: kill_process requires a pid");
        free(res); res = NULL;
        check(agent_tool_run("kill_process", "{\"pid\":2147483647,\"signal\":\"bogus\"}", &res) == -1 &&
              has(res, "unsupported signal"),
              "processes: kill_process validates the signal");
        free(res); res = NULL;
        check(agent_tool_run("kill_process", "{\"pid\":2147483647}", &res) == -1 &&
              has(res, "no such process"),
              "processes: kill_process reports a missing pid");
        free(res); res = NULL;
        snprintf(args, sizeof args, "{\"pid\":%d,\"signal\":\"term\"}", (int)getpid());
        check(agent_tool_run("kill_process", args, &res) == -1 &&
              has(res, "refusing to kill"),
              "processes: kill_process refuses the assistant itself");
        free(res); res = NULL;

        // PulseAudio/pactl fallback when wpctl is not installed.
        unlink(wpp);
        const char *pa =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_DESK_LOG\"\n"
            "case \"$1\" in\n"
            "  get-sink-volume) echo \"Volume: front-left: 27525 /  42% / -1.00 dB, "
            "front-right: 27525 /  42% / -1.00 dB\" ;;\n"
            "  get-sink-mute) echo \"Mute: yes\" ;;\n"
            "esac\n";
        snprintf(pap, sizeof pap, "%s/pactl", db);
        f = fopen(pap, "w");
        if (f) { fputs(pa, f); fclose(f); chmod(pap, 0755); }
        check(agent_tool_run("volume", "{}", &res) == 0 &&
              has(res, "Volume: 42% (muted)"),
              "desktop: volume falls back to pactl");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"set\",\"percent\":50}", &res) == 0 &&
              has(res, "Volume: 42% (muted)"),
              "desktop: pactl volume set succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"up\",\"step\":3}", &res) == 0 &&
              has(res, "Volume: 42% (muted)"),
              "desktop: pactl volume up succeeds");
        free(res); res = NULL;
        check(agent_tool_run("volume", "{\"action\":\"mute\"}", &res) == 0,
              "desktop: pactl volume mute succeeds");
        free(res); res = NULL;
        f = fopen(logf, "rb");
        lg[0] = 0;
        if (f) { size_t n = fread(lg, 1, sizeof lg - 1, f); lg[n] = 0; fclose(f); }
        check(has(lg, "set-sink-volume @DEFAULT_SINK@ 50%") &&
              has(lg, "set-sink-volume @DEFAULT_SINK@ +3%") &&
              has(lg, "set-sink-mute @DEFAULT_SINK@ 1"),
              "desktop: pactl helpers pass expected arguments");
        check(agent_tool_run("clipboard_write", "{}", &res) == -1 &&
              has(res, "needs a \"text\""), "desktop: clipboard_write validates text");
        free(res); res = NULL;
        check(agent_tool_run("type_text", "{\"text\":\"\"}", &res) == -1,
              "desktop: type_text rejects empty text");
        free(res); res = NULL;
        check(agent_tool_run("press_key", "{\"key\":\"ctrl+bogus+a\"}", &res) == -1 &&
              has(res, "unsupported modifier"),
              "desktop: press_key validates modifiers");
        free(res); res = NULL;
        check(agent_tool_run("mouse", "{\"action\":\"jump\",\"x\":1,\"y\":2}", &res) == -1 &&
              has(res, "unsupported mouse action"),
              "desktop: mouse validates action");
        free(res); res = NULL;

        char shotpath[512];
        snprintf(shotpath, sizeof shotpath, "%s/active.png", dtmp);
        snprintf(args, sizeof args,
                 "{\"target\":\"active\",\"path\":\"%s\"}", shotpath);
        check(agent_tool_run("screenshot", args, &res) == 0 &&
              has(res, "Screenshot saved") && !has(res, "full desktop"),
              "desktop: screenshot target=active captures focused window");
        free(res); res = NULL;
        struct stat sst;
        check(stat(shotpath, &sst) == 0 && sst.st_size > 0,
              "desktop: active screenshot file exists");
        unlink(shotpath);

        // Without a focused-window backend, target=active falls back to a
        // full-screen capture only and says so.
        unlink(pth);  // import no longer available
        const char *ff =
            "#!/bin/sh\n"
            "for a in \"$@\"; do last=\"$a\"; done\n"
            "echo FALLBACK > \"$last\"\n";
        snprintf(pth, sizeof pth, "%s/ffmpeg", db);
        f = fopen(pth, "w");
        if (f) { fputs(ff, f); fclose(f); chmod(pth, 0755); }
        check(agent_tool_run("screenshot", args, &res) == 0 &&
              has(res, "full desktop") && has(res, "Screenshot saved"),
              "desktop: screenshot active falls back honestly");
        free(res); res = NULL;
        unlink(shotpath);

        check(agent_tool_run("screenshot", "{\"target\":\"weird\"}", &res) == -1 &&
              has(res, "target must be"), "desktop: screenshot validates target");
        free(res); res = NULL;

        if (old_path) setenv("PATH", old_path, 1); else unsetenv("PATH");
        if (old_disp) setenv("DISPLAY", old_disp, 1); else unsetenv("DISPLAY");
        if (old_way) setenv("WAYLAND_DISPLAY", old_way, 1); else unsetenv("WAYLAND_DISPLAY");
        unlink(logf); unlink(clipf);
        snprintf(pth, sizeof pth, "%s/xdotool", db); unlink(pth);
        snprintf(pth, sizeof pth, "%s/xclip", db); unlink(pth);
        snprintf(pth, sizeof pth, "%s/import", db); unlink(pth);
        snprintf(pth, sizeof pth, "%s/ffmpeg", db); unlink(pth);
        snprintf(pth, sizeof pth, "%s/xdg-open", db); unlink(pth);
        unlink(wpp);
        unlink(pap);
        unlink(plp);
        unlink(brp);
        unlink(ntp);
        unlink(xpp);
        unlink(hyp);
        rmdir(db); rmdir(dtmp);
    }

    // ---- web tools with a fake curl helper -------------------------------
    char wtmp[] = "/tmp/kepler-web-test-XXXXXX";
    if (mkdtemp(wtmp)) {
        char wbin[512], wempty[512], wlog[512], wcurl[512], wcachedir[512];
        snprintf(wbin, sizeof wbin, "%s/bin", wtmp);
        snprintf(wempty, sizeof wempty, "%s/empty", wtmp);
        snprintf(wcachedir, sizeof wcachedir, "%s/cache", wtmp);
        mkdir(wbin, 0755);
        mkdir(wempty, 0755);
        snprintf(wlog, sizeof wlog, "%s/log", wtmp);
        snprintf(wcurl, sizeof wcurl, "%s/curl", wbin);
        const char *old_wpath = getenv("PATH");
        char *saved_wpath = old_wpath ? strdup(old_wpath) : NULL;
        const char *old_wlog = getenv("KEPLER_WEB_LOG");
        char *saved_wlog = old_wlog ? strdup(old_wlog) : NULL;
        const char *old_wsearch = getenv("KEPLER_WEB_SEARCH_URL");
        char *saved_wsearch = old_wsearch ? strdup(old_wsearch) : NULL;
        const char *old_wxdg = getenv("XDG_CACHE_HOME");
        char *saved_wxdg = old_wxdg ? strdup(old_wxdg) : NULL;
        const char *old_wdisable = getenv("KEPLER_WEB_CACHE");
        char *saved_wdisable = old_wdisable ? strdup(old_wdisable) : NULL;
        setenv("KEPLER_WEB_LOG", wlog, 1);
        setenv("XDG_CACHE_HOME", wcachedir, 1);
        unsetenv("KEPLER_WEB_CACHE");
        setenv("PATH", wbin, 1);

        setenv("PATH", wempty, 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"nothing\",\"offline\":true}", &res) == 0 &&
              res && !strcmp(res, "search: 0 cached results for \"nothing\""),
              "web: offline search without cache returns zero");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\",\"offline\":true}", &res) == -1 &&
              has(res, "no cached copy"),
              "web: offline fetch without cache reports a miss");
        free(res); res = NULL;
        setenv("PATH", wbin, 1);

        const char *fake_curl =
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$KEPLER_WEB_LOG\"\n"
            "out=\"\"; url=\"\"\n"
            "while [ $# -gt 0 ]; do\n"
            "  case \"$1\" in\n"
            "    --output) out=\"$2\"; shift 2 ;;\n"
            "    --url) url=\"$2\"; shift 2 ;;\n"
            "    *) shift ;;\n"
            "  esac\n"
            "done\n"
            "case \"$url\" in\n"
            "  */none?*)\n"
            "    printf '%s' '<html><body>No results here.</body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html\\t\\n'\n"
            "    ;;\n"
            "  */badjson?*)\n"
            "    printf '%s' '{\"results\": [' > \"$out\"\n"
            "    printf '200\\tapplication/json\\t\\n'\n"
            "    ;;\n"
            "  */json?*)\n"
            "    printf '%s' '{\"results\":[{\"title\":\"Json \\\"Title\\\"\",\"url\":\"https://example.net/doc\",\"content\":\"Line1\\nLine2 & more\"},{\"title\":\"Local\",\"url\":\"http://127.0.0.1/secret\",\"content\":\"bad\"},{\"title\":\"Second\",\"url\":\"https://example.net/two\",\"snippet\":\"S2\"}]}' > \"$out\"\n"
            "    printf '200\\tapplication/json; charset=utf-8\\t\\n'\n"
            "    ;;\n"
            "  */search?*)\n"
            "    printf '%s' '<html><body><table>"
            "<tr><td><a rel=\"nofollow\" href=\"https://example.com/a\" class=\"result-link\"><b>Alpha</b> &amp; Beta</a></td></tr>"
            "<tr><td class=\"result-snippet\">First <em>result</em> here.</td></tr>"
            "<tr><td><a rel=\"nofollow\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fb%3Fx%3D1%26y%3D2&amp;rut=abc\" class=\"result-link\">Second Result</a></td></tr>"
            "<tr><td class=\"result-snippet\">Second snippet.</td></tr>"
            "<tr><td><a rel=\"nofollow\" href=\"https://example.com/third\" class=\"result-link\">Third Result</a></td></tr>"
            "<tr><td class=\"result-snippet\">Third snippet.</td></tr>"
            "</table></body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html; charset=utf-8\\t\\n'\n"
            "    ;;\n"
            "  */cyr)\n"
            "    printf '%s' '<html><head><title>Привет</title></head><body>Мир и тест.</body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html; charset=utf-8\\t\\n'\n"
            "    ;;\n"
            "  */page)\n"
            "    printf '%s' '<!doctype html><html><head><title>Fake &amp; Title</title>"
            "<style>body { color: red; }</style><script>alert(\"x\")</script></head>"
            "<body><h1>Hello &laquo;world&raquo;</h1><p>One&nbsp;two &mdash; three.</p>"
            "<ul><li>first</li><li>second</li></ul></body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html; charset=utf-8\\t\\n'\n"
            "    ;;\n"
            "  */plain)\n"
            "    printf 'plain text line\\nsecond <line> &amp;\\n' > \"$out\"\n"
            "    printf '200\\ttext/plain; charset=utf-8\\t\\n'\n"
            "    ;;\n"
            "  */redir)\n"
            "    printf 'redirect body' > \"$out\"\n"
            "    printf '302\\ttext/html\\thttp://93.184.216.35/final\\n'\n"
            "    ;;\n"
            "  */final)\n"
            "    printf '<html><head><title>Final Page</title></head>"
            "<body>Arrived after redirect.</body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html\\t\\n'\n"
            "    ;;\n"
            "  */local-redir)\n"
            "    printf '302\\ttext/html\\thttp://127.0.0.1/secret\\n'\n"
            "    ;;\n"
            "  */notfound)\n"
            "    printf '<html><title>Nope</title></html>' > \"$out\"\n"
            "    printf '404\\ttext/html\\t\\n'\n"
            "    ;;\n"
            "  */pdf)\n"
            "    printf '%s' '%PDF-1.4 fake' > \"$out\"\n"
            "    printf '200\\tapplication/pdf\\t\\n'\n"
            "    ;;\n"
            "  */binary)\n"
            "    { printf 'abc'; printf '\\0'; printf 'def'; } > \"$out\"\n"
            "    printf '200\\ttext/plain\\t\\n'\n"
            "    ;;\n"
            "  */long)\n"
            "    printf '%s' '<html><head><title>Long</title></head><body>' > \"$out\"\n"
            "    i=0\n"
            "    while [ \"$i\" -lt 80 ]; do\n"
            "      printf '%s' 'abcdefghij' >> \"$out\"\n"
            "      i=$((i+1))\n"
            "    done\n"
            "    printf '%s' '</body></html>' >> \"$out\"\n"
            "    printf '200\\ttext/html\\t\\n'\n"
            "    ;;\n"
            "  */fail)\n"
            "    echo 'curl: (7) Failed to connect' >&2\n"
            "    exit 7\n"
            "    ;;\n"
            "  *)\n"
            "    printf '<html><body>default</body></html>' > \"$out\"\n"
            "    printf '200\\ttext/html\\t\\n'\n"
            "    ;;\n"
            "esac\n";
        f = fopen(wcurl, "w");
        if (f) { fputs(fake_curl, f); fclose(f); chmod(wcurl, 0755); }

        char *sum = agent_tool_summary("fetch_url",
                                       "{\"url\":\"http://93.184.216.34/page\"}");
        check(sum && !strcmp(sum, "fetch_url(http://93.184.216.34/page)"),
              "web: fetch_url summary carries the URL");
        free(sum);
        char *rsc = agent_tool_resource("fetch_url",
                                        "{\"url\":\"http://93.184.216.34/page\"}");
        check(rsc && !strcmp(rsc, "http://93.184.216.34/page"),
              "web: fetch_url policy resource is the URL");
        free(rsc);
        rsc = agent_tool_resource("fetch_url",
                                  "{\"url\":\" HTTP://93.184.216.34:80/page#frag\"}");
        check(rsc && !strcmp(rsc, "http://93.184.216.34/page"),
              "web: fetch_url policy resource is canonicalized");
        free(rsc);

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\"}", &res) == 0 &&
              has(res, "title: Fake & Title") &&
              has(res, "url: http://93.184.216.34/page") &&
              has(res, "content-type: text/html") &&
              has(res, "Hello \xC2\xABworld\xC2\xBB") &&
              has(res, "One two \xE2\x80\x94 three.") &&
              has(res, "first\nsecond") &&
              !has(res, "alert") && !has(res, "color: red"),
              "web: fetch_url extracts readable HTML text");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/plain\"}", &res) == 0 &&
              has(res, "content-type: text/plain") &&
              has(res, "plain text line\nsecond <line> &amp;"),
              "web: fetch_url returns plain text verbatim");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/cyr\"}", &res) == 0 &&
              has(res, "title: Привет") && has(res, "Мир и тест."),
              "web: fetch_url handles and caches Cyrillic HTML");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/long\",\"max_chars\":25}",
                             &res) == 0 && has(res, "[truncated]") &&
              has(res, "title: Long"),
              "web: fetch_url truncates extracted text");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/redir\"}", &res) == 0 &&
              has(res, "title: Final Page") &&
              has(res, "Arrived after redirect.") &&
              has(res, "url: http://93.184.216.35/final"),
              "web: fetch_url follows a validated redirect");
        free(res); res = NULL;
        f = fopen(wlog, "rb");
        char wlg[32768] = "";
        if (f) { size_t n = fread(wlg, 1, sizeof wlg - 1, f); wlg[n] = 0; fclose(f); }
        check(has(wlg, "--url http://93.184.216.35/final") &&
              has(wlg, "--proto =http,https") &&
              has(wlg, "--max-redirs 0"),
              "web: curl gets strict protocol and no-follow arguments");

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/local-redir\"}", &res) == -1 &&
              has(res, "blocked private/local address 127.0.0.1"),
              "web: fetch_url blocks a redirect to a private address");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/notfound\"}", &res) == -1 &&
              has(res, "HTTP 404"), "web: fetch_url reports HTTP errors");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/pdf\"}", &res) == -1 &&
              has(res, "unsupported content type") && has(res, "application/pdf"),
              "web: fetch_url rejects non-text content types");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/binary\"}", &res) == -1 &&
              has(res, "binary"), "web: fetch_url rejects binary bodies");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/fail\"}", &res) == -1 &&
              has(res, "Failed to connect"), "web: fetch_url surfaces curl errors");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url", "{}", &res) == -1 &&
              has(res, "needs a non-empty \"url\""),
              "web: fetch_url requires a URL");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"file:///etc/passwd\"}", &res) == -1 &&
              has(res, "only supports http:// and https://"),
              "web: fetch_url rejects file URLs");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://localhost/\"}", &res) == -1 &&
              has(res, "blocked host") && has(res, "localhost"),
              "web: fetch_url blocks localhost names");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://127.0.0.1/\"}", &res) == -1 &&
              has(res, "blocked private/local address"),
              "web: fetch_url blocks loopback addresses");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://10.0.0.1/\"}", &res) == -1 &&
              has(res, "blocked private/local address"),
              "web: fetch_url blocks private IPv4 ranges");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://192.168.1.1/\"}", &res) == -1 &&
              has(res, "blocked private/local address"),
              "web: fetch_url blocks LAN addresses");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://169.254.169.254/latest\"}", &res) == -1 &&
              has(res, "blocked private/local address"),
              "web: fetch_url blocks link-local metadata addresses");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://[::1]/\"}", &res) == -1 &&
              has(res, "blocked private/local address"),
              "web: fetch_url blocks IPv6 loopback");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://user:pass@93.184.216.34/\"}", &res) == -1 &&
              has(res, "credentials"), "web: fetch_url rejects URL credentials");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34:99999/\"}", &res) == -1 &&
              has(res, "invalid port"), "web: fetch_url validates the port");
        free(res); res = NULL;

        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/search?q={query}", 1);
        char *s_sum = agent_tool_summary("web_search",
                                         "{\"query\":\"  kepler   llm  \"}");
        check(s_sum && !strcmp(s_sum, "web_search(\"kepler llm\")"),
              "web: web_search summary canonicalizes the query");
        free(s_sum);
        char *s_rsc = agent_tool_resource("web_search",
                                          "{\"query\":\"  kepler   llm  \"}");
        check(s_rsc && !strcmp(s_rsc, "kepler llm"),
              "web: web_search policy resource is the query");
        free(s_rsc);

        check(agent_tool_run("web_search",
                             "{\"query\":\"kepler llm\",\"limit\":2}", &res) == 0 &&
              has(res, "search: 2 results for \"kepler llm\"") &&
              has(res, "[1] Alpha & Beta") &&
              has(res, "https://example.com/a") &&
              has(res, "First result here.") &&
              has(res, "[2] Second Result") &&
              has(res, "https://example.org/b?x=1&y=2") &&
              has(res, "Second snippet.") &&
              !has(res, "Third Result"),
              "web: web_search parses DuckDuckGo HTML results");
        free(res); res = NULL;
        f = fopen(wlog, "rb");
        wlg[0] = 0;
        if (f) { size_t n = fread(wlg, 1, sizeof wlg - 1, f); wlg[n] = 0; fclose(f); }
        check(has(wlg, "--url http://93.184.216.34/search?q=kepler%20llm"),
              "web: web_search percent-encodes the query in --url");

        check(agent_tool_run("web_search",
                             "{\"query\":\"  a+b&c=d/привет  \",\"limit\":1}", &res) == 0 &&
              has(res, "search: 1 result for \"a+b&c=d/привет\"") &&
              has(res, "[1] Alpha & Beta") && !has(res, "[2]"),
              "web: web_search canonicalizes and limits results");
        free(res); res = NULL;
        f = fopen(wlog, "rb");
        wlg[0] = 0;
        if (f) { size_t n = fread(wlg, 1, sizeof wlg - 1, f); wlg[n] = 0; fclose(f); }
        check(has(wlg, "search?q=a%2Bb%26c%3Dd%2F%D0%BF%D1%80%D0%B8%D0%B2%D0%B5%D1%82"),
              "web: web_search encodes reserved bytes and UTF-8");

        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/json?q={query}", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"json test\",\"limit\":5}", &res) == 0 &&
              has(res, "search: 2 results for \"json test\"") &&
              has(res, "[1] Json \"Title\"") &&
              has(res, "https://example.net/doc") &&
              has(res, "Line1 Line2 & more") &&
              has(res, "[2] Second") &&
              has(res, "S2") &&
              !has(res, "127.0.0.1") &&
              !has(res, "Local"),
              "web: web_search parses JSON results and filters local URLs");
        free(res); res = NULL;

        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/none?q={query}", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"nothing\",\"limit\":3}", &res) == 0 &&
              res && !strcmp(res, "search: 0 results for \"nothing\""),
              "web: web_search reports zero results");
        free(res); res = NULL;

        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/badjson?q={query}", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"bad\",\"limit\":3}", &res) == -1 &&
              has(res, "malformed JSON"),
              "web: web_search rejects malformed JSON");
        free(res); res = NULL;

        check(agent_tool_run("web_search", "{}", &res) == -1 &&
              has(res, "needs a non-empty \"query\""),
              "web: web_search requires a query");
        free(res); res = NULL;
        char longq[600];
        memset(longq, 'a', sizeof longq - 1);
        longq[sizeof longq - 1] = 0;
        snprintf(args, sizeof args, "{\"query\":\"%s\"}", longq);
        check(agent_tool_run("web_search", args, &res) == -1 &&
              has(res, "longer than 512"),
              "web: web_search rejects overly long queries");
        free(res); res = NULL;

        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/search", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"bare\",\"limit\":1}", &res) == 0 &&
              has(res, "search: 1 result for \"bare\""),
              "web: web_search appends q= when the template lacks {query}");
        free(res); res = NULL;

        setenv("KEPLER_WEB_SEARCH_URL", "http://127.0.0.1/search?q={query}", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"local\",\"limit\":3}", &res) == -1 &&
              has(res, "web_search blocked private/local address 127.0.0.1") &&
              !has(res, "fetch_url"),
              "web: web_search applies SSRF guards and labels errors");
        free(res); res = NULL;

        setenv("PATH", wempty, 1);
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\"}", &res) == -1 &&
              has(res, "requires curl"),
              "web: fetch_url reports a missing curl helper");
        free(res); res = NULL;
        setenv("KEPLER_WEB_SEARCH_URL", "http://93.184.216.34/search?q={query}", 1);
        check(agent_tool_run("web_search",
                             "{\"query\":\"offline\",\"limit\":1}", &res) == -1 &&
              has(res, "web_search requires curl"),
              "web: web_search reports a missing curl helper");
        free(res); res = NULL;

        // PATH is empty (no curl) from here on: every success must come from
        // the local disk cache in $XDG_CACHE_HOME/kepler/web.
        check(agent_tool_run("fetch_url",
                             "{\"url\":\" HTTP://93.184.216.34:80/page#frag\",\"offline\":true}",
                             &res) == 0 &&
              has(res, "cache: hit (fetched ") &&
              has(res, "title: Fake & Title") &&
              has(res, "url: http://93.184.216.34/page") &&
              has(res, "content-type: text/html") &&
              has(res, "Hello \xC2\xABworld\xC2\xBB") &&
              !has(res, "[truncated]"),
              "web: offline fetch_url reads a cached canonical page");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\",\"max_chars\":8,\"offline\":true}",
                             &res) == 0 &&
              has(res, "cache: hit (fetched ") && has(res, "[truncated]") &&
              !has(res, "second"),
              "web: offline fetch_url honors max_chars");
        free(res); res = NULL;

        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/cyr\",\"offline\":true}",
                             &res) == 0 &&
              has(res, "title: Привет") && has(res, "Мир и тест."),
              "web: offline fetch_url returns a cached Cyrillic page");
        free(res); res = NULL;

        check(agent_tool_run("web_search",
                             "{\"query\":\"FAKE hello\",\"offline\":true}", &res) == 0 &&
              has(res, "search: 1 cached result for \"FAKE hello\"") &&
              has(res, "[1] Fake & Title") &&
              has(res, "    http://93.184.216.34/page") &&
              has(res, "Hello"),
              "web: offline web_search matches cached pages case-insensitively");
        free(res); res = NULL;

        check(agent_tool_run("web_search",
                             "{\"query\":\"привет\",\"offline\":true}", &res) == 0 &&
              has(res, "search: 1 cached result") &&
              has(res, "[1] Привет"),
              "web: offline web_search folds Cyrillic case");
        free(res); res = NULL;

        check(agent_tool_run("web_search",
                             "{\"query\":\"93.184.216.34\",\"limit\":2,\"offline\":true}",
                             &res) == 0 &&
              has(res, "search: 2 cached results for \"93.184.216.34\"") &&
              has(res, "[1] ") && has(res, "[2] ") && !has(res, "[3]"),
              "web: offline web_search sorts and limits cached hits");
        free(res); res = NULL;

        check(agent_tool_run("web_search",
                             "{\"query\":\"absentword\",\"offline\":true}", &res) == 0 &&
              res && !strcmp(res, "search: 0 cached results for \"absentword\""),
              "web: offline web_search reports zero cache hits");
        free(res); res = NULL;

        check(agent_tool_run("web_search",
                             "{\"query\":\"a b c d e f g h i j k l m n o p q\",\"offline\":true}",
                             &res) == -1 && has(res, "too many terms"),
              "web: offline web_search caps query terms");
        free(res); res = NULL;

        {
            char cdir[600], junk[640];
            snprintf(cdir, sizeof cdir, "%s/kepler/web", wcachedir);
            snprintf(junk, sizeof junk, "%s/junk.page", cdir);
            f = fopen(junk, "wb");
            if (f) { fputs("not a cache file\n", f); fclose(f); }
            check(agent_tool_run("web_search",
                                 "{\"query\":\"junk\",\"offline\":true}", &res) == 0 &&
                  res && !strcmp(res, "search: 0 cached results for \"junk\""),
                  "web: offline search ignores invalid cache files");
            free(res); res = NULL;
        }

        setenv("KEPLER_WEB_CACHE", "0", 1);
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\",\"offline\":true}",
                             &res) == -1 && has(res, "offline cache is disabled"),
              "web: offline fetch_url reports a disabled cache");
        free(res); res = NULL;
        check(agent_tool_run("web_search",
                             "{\"query\":\"fake\",\"offline\":true}", &res) == -1 &&
              has(res, "offline cache is disabled"),
              "web: offline web_search reports a disabled cache");
        free(res); res = NULL;
        check(agent_tool_run("fetch_url",
                             "{\"url\":\"http://93.184.216.34/page\"}", &res) == -1 &&
              has(res, "requires curl"),
              "web: disabled cache is not used by online fetch");
        free(res); res = NULL;
        unsetenv("KEPLER_WEB_CACHE");

        if (saved_wpath) setenv("PATH", saved_wpath, 1); else unsetenv("PATH");
        if (saved_wlog) setenv("KEPLER_WEB_LOG", saved_wlog, 1);
        else unsetenv("KEPLER_WEB_LOG");
        if (saved_wsearch) setenv("KEPLER_WEB_SEARCH_URL", saved_wsearch, 1);
        else unsetenv("KEPLER_WEB_SEARCH_URL");
        if (saved_wxdg) setenv("XDG_CACHE_HOME", saved_wxdg, 1);
        else unsetenv("XDG_CACHE_HOME");
        if (saved_wdisable) setenv("KEPLER_WEB_CACHE", saved_wdisable, 1);
        else unsetenv("KEPLER_WEB_CACHE");
        free(saved_wpath);
        free(saved_wlog);
        free(saved_wsearch);
        free(saved_wxdg);
        free(saved_wdisable);
        unlink(wlog); unlink(wcurl);
        remove_tree(wcachedir);
        rmdir(wbin); rmdir(wempty); rmdir(wtmp);
    }

    unlink(report); unlink(cyr);
    unlink(file); unlink(bin); unlink(created); rmdir(sub); rmdir(spaced); rmdir(dir);
    printf("\nagent tools: %s (%d failures)\n", failures ? "FAILED" : "all checks passed", failures);
    return failures ? 1 : 0;
}
