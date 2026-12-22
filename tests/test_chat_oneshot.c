// test_chat_oneshot.c — one-shot --format json / --quiet / stdin-as-context
// against the real chat binary: skips model tests if KLLM_TEST_MODEL is unset.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <sys/stat.h>
#include <limits.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

#pragma GCC diagnostic ignored "-Wunused-result"
static char *run_capture(const char *cmd, int *rc, const char *redir) {
    char tmp[] = "/tmp/k1s-XXXXXX";
    int fd = mkstemp(tmp);
    if (fd < 0) return NULL;
    close(fd);
    char full[5000];
    snprintf(full, sizeof full, "%s >%s %s", cmd, tmp, redir);
    int r = system(full);
    *rc = WIFEXITED(r) ? WEXITSTATUS(r) : -1;
    FILE *f = fopen(tmp, "r");
    char *buf = NULL;
    if (f) {
        fseek(f, 0, SEEK_END);
        long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        buf = malloc((size_t)n + 1);
        if (buf && n > 0) fread(buf, 1, (size_t)n, f);
        if (buf) buf[n > 0 ? n : 0] = 0;
        fclose(f);
    }
    unlink(tmp);
    return buf;
}

static char *run(const char *cmd, int *rc) {
    return run_capture(cmd, rc, "2>/dev/null");
}

static char *run_both(const char *cmd, int *rc) {
    return run_capture(cmd, rc, "2>&1");
}

int main(void) {
    // The checks below match English UI strings; keep the child chat in English
    // regardless of the developer's locale (the locale default is tested in
    // test_chat_config).
    setenv("LC_ALL", "C", 1);
    const char *chat = getenv("KLLM_CHAT_BIN");
    if (!chat) chat = "./tools/chat";
    // A few checks run the binary from another directory, so resolve it now.
    static char chat_abs[4096];
    if (realpath(chat, chat_abs)) chat = chat_abs;
    const char *model = getenv("KLLM_TEST_MODEL");

    // Argument validation needs no model at all: these exit before loading.
    int rc = 0;
    char cmd[4096];
    snprintf(cmd, sizeof cmd, "%s -m /nonexistent.gguf -p hi --mic --format json", chat);
    char *out = run(cmd, &rc);
    ok(out && strstr(out, "\"type\":\"response\"") && strstr(out, "\"exit_code\":1") &&
       strstr(out, "\"error\":\"--format json works only") &&
       strstr(out, "\"spoken_answer\":\"\"") && strstr(out, "\"actions\":[]"),
       "bad flags still emit a JSON error with empty result envelope");
    free(out);

    snprintf(cmd, sizeof cmd, "%s -m /nonexistent.gguf -p hi --format bogus", chat);
    out = run(cmd, &rc);
    ok(rc != 0, "unknown --format name is rejected");
    free(out);

    snprintf(cmd, sizeof cmd, "%s -m /nonexistent.gguf -p hi --policy 'write_file /etc/* maybe'",
             chat);
    out = run(cmd, &rc);
    ok(rc != 0, "invalid --policy spec is rejected");
    free(out);

    snprintf(cmd, sizeof cmd, "%s -m /nonexistent.gguf -p hi --format json", chat);
    out = run(cmd, &rc);
    ok(out && strstr(out, "\"type\":\"response\"") && strstr(out, "\"exit_code\":1") &&
       strstr(out, "\"error\":") && strstr(out, "\"spoken_answer\":\"\"") &&
       strstr(out, "\"actions\":[]"),
       "a model-load failure is reported inside the JSON document");
    free(out);

    snprintf(cmd, sizeof cmd,
             "%s -m /nonexistent.gguf -p hi --mode agent --format json", chat);
    out = run(cmd, &rc);
    ok(rc != 0 && out && strstr(out, "\"type\":\"response\"") &&
       strstr(out, "\"exit_code\":1") && strstr(out, "\"error\":"),
       "headless --mode agent still emits a model-load JSON error");
    free(out);

    snprintf(cmd, sizeof cmd, "sh -c '%s --hands-free --mic 2>&1'", chat);
    out = run(cmd, &rc);
    ok(rc != 0 && out && strstr(out, "--hands-free starts the interactive loop"),
       "--hands-free rejects one-shot/mic combinations before model load");
    free(out);
    snprintf(cmd, sizeof cmd, "sh -c '%s --hands-free --wake-word Kepler -p hi 2>&1'", chat);
    out = run(cmd, &rc);
    ok(rc != 0 && out && strstr(out, "--hands-free starts the interactive loop"),
       "--hands-free --wake-word rejects -p before model load");
    free(out);

    // `/models` and the non-TTY `/model` list do not need a real model: a tiny
    // fake gateway supplies /v1/models, and the REPL only prints the list.
    {
        char dir[] = "/tmp/kllm-models-XXXXXX";
        if (mkdtemp(dir)) {
            char script[512], portfile[512], pidfile[512], conf[512], ofmdir[512], pycmd[4096];
            snprintf(script, sizeof script, "%s/gw.py", dir);
            snprintf(portfile, sizeof portfile, "%s/port", dir);
            snprintf(pidfile, sizeof pidfile, "%s/pid", dir);
            snprintf(conf, sizeof conf, "%s/chat.conf", dir);
            snprintf(ofmdir, sizeof ofmdir, "%s/ofm", dir);
            mkdir(ofmdir, 0700);
            FILE *sf = fopen(script, "w");
            if (sf) {
                fputs("import http.server,json,sys\n"
                      "p=sys.argv[1]\n"
                      "class H(http.server.BaseHTTPRequestHandler):\n"
                      " def do_GET(self):\n"
                      "  if self.path.endswith('/models'):\n"
                      "   b=json.dumps({'data':[{'id':'test-a'},{'id':'test-b'},{'id':'combo:test'}]}).encode()\n"
                      "   self.send_response(200);self.send_header('Content-Type','application/json')\n"
                      "   self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)\n"
                      "  else:\n"
                      "   self.send_response(404);self.end_headers()\n"
                      " def log_message(self,*a): pass\n"
                      "s=http.server.HTTPServer(('127.0.0.1',0),H)\n"
                      "open(p,'w').write(str(s.server_address[1]))\n"
                      "s.serve_forever()\n", sf);
                fclose(sf);
                snprintf(pycmd, sizeof pycmd, "python3 %s %s >/dev/null 2>&1 & echo $! > %s",
                         script, portfile, pidfile);
                system(pycmd);
                int port = 0;
                for (int i = 0; i < 100 && !port; i++) {
                    FILE *pf = fopen(portfile, "r");
                    if (pf) {
                        if (fscanf(pf, "%d", &port) != 1) port = 0;
                        fclose(pf);
                    }
                    if (!port) {
                        struct timespec ts = { 0, 50000000L };
                        nanosleep(&ts, NULL);
                    }
                }
                if (port > 0) {
                    snprintf(cmd, sizeof cmd,
                             "printf '/help\\n/models\\n/model\\n/exit\\n' | "
                             "HOME=%s XDG_CONFIG_HOME=%s/cfg XDG_DATA_HOME=%s/data "
                             "OFM_DATA=%s KLLM_CHAT_CONFIG=%s "
                             "KEPLER_CLOUD_URL=http://127.0.0.1:%d/v1 KEPLER_CLOUD_KEY=test "
                             "%s -m cloud://test-a --repl --no-stats 2>/dev/null",
                             dir, dir, dir, ofmdir, conf, port, chat);
                    out = run(cmd, &rc);
                    ok(rc == 0 && out &&
                       strstr(out, "list local, cloud and engine models") &&
                       strstr(out, "[models] current: cloud://test-a") &&
                       strstr(out, "cloud://test-b") &&
                       strstr(out, "OFM") &&
                       !strstr(out, "combo:test"),
                       "/models lists OFM models and hides combo recipes");
                    const char *first = out ? strstr(out, "[models] current: cloud://test-a") : NULL;
                    const char *second = first ? strstr(first + 1, "[models] current: cloud://test-a") : NULL;
                    ok(second != NULL, "/model without a TTY prints the same grouped list");
                    free(out);
                } else {
                    ok(0, "/models fake gateway started");
                }
                FILE *pf = fopen(pidfile, "r");
                int pid = 0;
                if (pf) { if (fscanf(pf, "%d", &pid) != 1) pid = 0; fclose(pf); }
                if (pid > 0) {
                    char kc[64];
                    snprintf(kc, sizeof kc, "kill %d 2>/dev/null", pid);
                    system(kc);
                }
            } else {
                ok(0, "/models fake gateway script written");
            }
            unlink(script); unlink(portfile); unlink(pidfile); unlink(conf);
            char rb[600];
            snprintf(rb, sizeof rb, "rm -rf %s", dir);
            system(rb);
        }
    }

    if (!model || !*model) {
        printf("test_chat_oneshot: no KLLM_TEST_MODEL, skipped model checks (%d failures)\n", fails);
        return fails ? 1 : 0;
    }

    snprintf(cmd, sizeof cmd, "%s -m %s --mode chat -p 'Reply with one word: ok' "
             "-n 4 --format json "
             "2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); "
             "assert d[\"type\"]==\"response\" and d[\"exit_code\"]==0 and d[\"gtok\"]>0 and "
             "isinstance(d[\"answer\"],str); print(\"ok\")'", chat, model);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "ok"), "valid JSON document on stdout");

    snprintf(cmd, sizeof cmd, "printf 'CONTEXT potato\\\\n' | %s -m %s --mode chat "
             "-p 'What word is in the file?' -n 16 --quiet 2>/dev/null", chat, model);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "potato"), "piped stdin is context for -p; -q prints only the answer");
    free(out);

    // --file: missing path fails before generation and inside the JSON document.
    snprintf(cmd, sizeof cmd, "%s -m /nonexistent.gguf -p hi --file /tmp/no-such-kllm-file --format json", chat);
    out = run(cmd, &rc);
    ok(rc != 0 && out && strstr(out, "\"exit_code\":1") && strstr(out, "\"--file: cannot open"),
       "--file error is reported inside the JSON document");
    free(out);

    FILE *tf = fopen("/tmp/kllm-oneshot-context.txt", "w");
    if (tf) { fputs("The secret word is pineapple.\n", tf); fclose(tf); }
    snprintf(cmd, sizeof cmd, "%s -m %s --mode chat -p 'What is the secret word in the file?' "
             "--file /tmp/kllm-oneshot-context.txt -n 16 -q 2>/dev/null", chat, model);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "pineapple"),
       "--file context reaches the model; -q prints only the answer");
    free(out);
    unlink("/tmp/kllm-oneshot-context.txt");

    // Headless agent/plan turns: no REPL, but the same tool loop, policy and
    // JSON document. Greedy decoding keeps the model's tool choice repeatable.
    char hconf[] = "/tmp/kllm-headless-c-XXXXXX";
    int hfd = mkstemp(hconf);
    if (hfd >= 0) close(hfd);
    const char *hsys = "/tmp/kllm-headless-no-sys.conf";
    snprintf(cmd, sizeof cmd,
             "rm -f /tmp/kllm-headless-ok /tmp/kllm-headless-agent.jsonl && "
             "KLLM_CHAT_CONFIG=%s "
             "KLLM_CHAT_SYS_CONFIG=%s %s -m %s --ctx 8192 --mode agent "
             "--allow-tools --greedy --seed 1 -n 128 --no-stats "
             "--session-journal /tmp/kllm-headless-agent.jsonl "
             "-p 'Call the tool run_command with "
             "{\"command\":\"touch /tmp/kllm-headless-ok\"}. Then reply done.' "
             "--format json", hconf, hsys, chat, model);
    out = run(cmd, &rc);
    {
        size_t n = out ? strlen(out) : 0;
        int one = out && out[0] == '{' && strstr(out, "\"type\":\"response\"") &&
                  strstr(out, "\"exit_code\":0") && strstr(out, "\"error\":null") &&
                  strstr(out, "\"spoken_answer\":") &&
                  strstr(out, "\"actions\":[{\"name\":\"run_command\"") &&
                  n > 1 && out[n - 1] == '\n' && strchr(out, '\n') == out + n - 1;
        ok(rc == 0 && one && access("/tmp/kllm-headless-ok", F_OK) == 0,
           "headless agent runs a tool and prints only JSON on stdout");
        char jbuf[16384] = "";
        FILE *jf = fopen("/tmp/kllm-headless-agent.jsonl", "rb");
        size_t jn = jf ? fread(jbuf, 1, sizeof jbuf - 1, jf) : 0;
        if (jf) fclose(jf);
        jbuf[jn] = 0;
        ok(jn > 0 && strstr(jbuf, "\"role\":\"user\"") &&
           strstr(jbuf, "\"role\":\"tool\"") &&
           strstr(jbuf, "\"role\":\"assistant\""),
           "--session-journal records the full headless child turn");
    }
    free(out);
    unlink("/tmp/kllm-headless-ok");
    unlink("/tmp/kllm-headless-agent.jsonl");

    snprintf(cmd, sizeof cmd,
             "rm -f /tmp/kllm-headless-deny && KLLM_CHAT_CONFIG=%s "
             "KLLM_CHAT_SYS_CONFIG=%s %s -m %s --ctx 8192 --mode agent "
             "--greedy --seed 1 -n 128 --no-stats -p 'Call the tool run_command "
             "with {\"command\":\"touch /tmp/kllm-headless-deny\"}. "
             "Then reply done.'", hconf, hsys, chat, model);
    out = run_both(cmd, &rc);
    ok(rc == 0 && out && access("/tmp/kllm-headless-deny", F_OK) != 0 &&
       strstr(out, "needs approval and there is no TTY") &&
       strstr(out, "(denied)") &&
       !strstr(out, "needs the interactive REPL"),
       "headless agent denies ask-level tools without a TTY");
    free(out);
    unlink("/tmp/kllm-headless-deny");

    snprintf(cmd, sizeof cmd,
             "rm -f /tmp/kllm-headless-pol-ok && KLLM_CHAT_CONFIG=%s "
             "KLLM_CHAT_SYS_CONFIG=%s %s -m %s --ctx 8192 --mode agent "
             "--greedy --seed 1 -n 128 --no-stats "
             "--policy 'run_command * allow' -p 'Call the tool run_command with "
             "{\"command\":\"touch /tmp/kllm-headless-pol-ok\"}. "
             "Then reply done.' --format json", hconf, hsys, chat, model);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "\"exit_code\":0") &&
       access("/tmp/kllm-headless-pol-ok", F_OK) == 0,
       "headless --policy allow runs an ask-level tool without --allow-tools");
    free(out);
    unlink("/tmp/kllm-headless-pol-ok");

    snprintf(cmd, sizeof cmd,
             "rm -f /tmp/kllm-headless-pol-no && KLLM_CHAT_CONFIG=%s "
             "KLLM_CHAT_SYS_CONFIG=%s %s -m %s --ctx 8192 --mode agent "
             "--allow-tools --greedy --seed 1 -n 128 --no-stats "
             "--policy 'run_command * deny' -p 'Call the tool run_command with "
             "{\"command\":\"touch /tmp/kllm-headless-pol-no\"}. "
             "Then reply done.'", hconf, hsys, chat, model);
    out = run_both(cmd, &rc);
    ok(rc == 0 && out && access("/tmp/kllm-headless-pol-no", F_OK) != 0 &&
       strstr(out, "blocked by permission policy"),
       "headless policy deny blocks the call even with --allow-tools");
    free(out);
    unlink("/tmp/kllm-headless-pol-no");

    snprintf(cmd, sizeof cmd,
             "rm -f /tmp/kllm-headless-plan && KLLM_CHAT_CONFIG=%s "
             "KLLM_CHAT_SYS_CONFIG=%s %s -m %s --ctx 8192 --mode plan "
             "--greedy --seed 1 -n 128 --no-stats -p 'Call the tool write_file "
             "with {\"path\":\"/tmp/kllm-headless-plan\",\"content\":\"hi\"}. "
             "Then reply done.'", hconf, hsys, chat, model);
    out = run_both(cmd, &rc);
    ok(rc == 0 && out && access("/tmp/kllm-headless-plan", F_OK) != 0,
       "headless plan mode cannot write files");
    free(out);
    unlink("/tmp/kllm-headless-plan");

    snprintf(cmd, sizeof cmd,
             "rm -f /tmp/kllm-headless-pipe && printf 'Call the tool "
             "run_command with {\"command\":\"touch /tmp/kllm-headless-pipe\"}. "
             "Then reply done.' | KLLM_CHAT_CONFIG=%s KLLM_CHAT_SYS_CONFIG=%s "
             "%s -m %s --ctx 8192 --mode agent --allow-tools --greedy "
             "--seed 1 -n 128 --no-stats --quiet", hconf, hsys, chat, model);
    out = run(cmd, &rc);
    ok(rc == 0 && out && access("/tmp/kllm-headless-pipe", F_OK) == 0 &&
       (strstr(out, "done") || strstr(out, "Done")) &&
       !strstr(out, "run_command("),
       "piped stdin runs a headless agent turn; --quiet prints only the answer");
    free(out);
    unlink("/tmp/kllm-headless-pipe");
    if (hfd >= 0) unlink(hconf);

    // Policy reaches the tool loop without touching chat.conf: an allow rule
    // runs the call with no TTY prompt, a deny rule blocks it.
    mkdir("/tmp/kllm-pol-agent", 0755);
    snprintf(cmd, sizeof cmd,
             "cd /tmp/kllm-pol-agent && printf 'Run the shell command echo hi "
             "using run_command, then answer briefly.\\n/exit\\n' | "
             "%s -m %s --ctx 8192 --repl --mode agent -n 200 --no-stats "
             "--policy 'run_command * allow' 2>/dev/null", chat, model);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "run_command") && strstr(out, "\xe2\x9c\x93 ok"),
       "--policy allow runs a tool call with no approval prompt");
    free(out);

    snprintf(cmd, sizeof cmd,
             "cd /tmp/kllm-pol-agent && printf 'Run the shell command echo hi "
             "using run_command, then answer briefly.\\n/exit\\n' | "
             "%s -m %s --ctx 8192 --repl --mode agent --auto -n 200 --no-stats "
             "--policy 'run_command * deny' 2>/dev/null", chat, model);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "blocked by permission policy") &&
       strstr(out, "(denied)"),
       "--policy deny blocks the call even with --auto");
    free(out);
    rmdir("/tmp/kllm-pol-agent");

    // REPL `/policy`: add, list and clear, all persisted into a temp config.
    char pconf[] = "/tmp/kllm-pol-XXXXXX";
    int pfd = mkstemp(pconf);
    if (pfd >= 0) {
        close(pfd);
        unlink(pconf);   // chat creates it with 0600 on save
        snprintf(cmd, sizeof cmd,
                 "printf '/policy write_file /etc/* deny\\n/policy\\n"
                 "/policy bogus x y\\n/policy clear\\n/policy\\n/exit\\n' | "
                 "KLLM_CHAT_CONFIG=%s %s -m %s --ctx 512 --repl -n 2 --no-stats 2>/dev/null",
                 pconf, chat, model);
        out = run(cmd, &rc);
        ok(rc == 0 && out && strstr(out, "policy added: write_file /etc/* deny") &&
           strstr(out, "[deny write_file /etc/*]") &&
           strstr(out, "usage: /policy") &&
           strstr(out, "policy cleared") &&
           strstr(out, "[policy: none"),
           "REPL /policy adds, lists, rejects and clears rules");
        free(out);
        FILE *pf = fopen(pconf, "r");
        int leftover = 0;
        if (pf) {
            char line[512];
            while (fgets(line, sizeof line, pf))
                if (!strncmp(line, "policy ", 7)) leftover = 1;
            fclose(pf);
        }
        ok(!leftover, "/policy clear removes the rules from chat.conf");
        unlink(pconf);
    }

    // In-process engine reload: /ctx reloads the model without re-execing
    // (the startup banner appears once), and a failed /model keeps the old
    // engine alive and answering.
    char rconf[] = "/tmp/kllm-rel-XXXXXX";
    int rfd = mkstemp(rconf);
    if (rfd >= 0) {
        close(rfd);
        unlink(rconf);
        snprintf(cmd, sizeof cmd,
                 "printf 'Reply with one word: alpha\\n/ctx 512\\n"
                 "/model /tmp/kllm-no-such-model.gguf\\n"
                 "Reply with one word: gamma\\n/exit\\n' | "
                 "KLLM_CHAT_CONFIG=%s %s -m %s --ctx 1024 --repl --mode chat "
                 "-n 16 --no-stats 2>/dev/null",
                 rconf, chat, model);
        out = run(cmd, &rc);
        int banners = 0;
        if (out)
            for (const char *p = out; (p = strstr(p, "kepler-llm chat")) != NULL; p++)
                banners++;
        ok(rc == 0 && out && banners == 1 &&
           (strstr(out, "reloaded") || strstr(out, "перезапущено")) &&
           (strstr(out, "kept the previous model") ||
            strstr(out, "оставлена прежняя модель")),
           "/ctx reloads in place; failed /model restores the old engine");
        free(out);
    }

    printf("\ntest_chat_oneshot: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
