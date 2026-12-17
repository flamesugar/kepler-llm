// test_chat_oneshot.c — one-shot --format json / --quiet / stdin-as-context
// against the real chat binary: skips model tests if KLLM_TEST_MODEL is unset.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <limits.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

#pragma GCC diagnostic ignored "-Wunused-result"
static char *run(const char *cmd, int *rc) {
    char tmp[] = "/tmp/k1s-XXXXXX";
    int fd = mkstemp(tmp);
    if (fd < 0) return NULL;
    close(fd);
    char full[1200];
    snprintf(full, sizeof full, "%s >%s 2>/dev/null", cmd, tmp);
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

int main(void) {
    const char *chat = getenv("KLLM_CHAT_BIN");
    if (!chat) chat = "./tools/chat";
    // A few checks run the binary from another directory, so resolve it now.
    static char chat_abs[4096];
    if (realpath(chat, chat_abs)) chat = chat_abs;
    const char *model = getenv("KLLM_TEST_MODEL");

    // Argument validation needs no model at all: these exit before loading.
    int rc = 0;
    char cmd[2048];
    snprintf(cmd, sizeof cmd, "%s -m /nonexistent.gguf -p hi --mic --format json", chat);
    char *out = run(cmd, &rc);
    ok(out && strstr(out, "\"type\":\"response\"") && strstr(out, "\"exit_code\":1") &&
       strstr(out, "\"error\":\"--format json works only"), "bad flags still emit a JSON error");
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
       strstr(out, "\"error\":"), "a model-load failure is reported inside the JSON document");
    free(out);

    if (!model || !*model) {
        printf("test_chat_oneshot: no KLLM_TEST_MODEL, skipped model checks (%d failures)\n", fails);
        return fails ? 1 : 0;
    }

    snprintf(cmd, sizeof cmd, "%s -m %s -p 'Reply with one word: ok' -n 4 --format json "
             "2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); "
             "assert d[\"type\"]==\"response\" and d[\"exit_code\"]==0 and d[\"gtok\"]>0 and "
             "isinstance(d[\"answer\"],str); print(\"ok\")'", chat, model);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "ok"), "valid JSON document on stdout");

    snprintf(cmd, sizeof cmd, "printf 'CONTEXT potato\\\\n' | %s -m %s -p 'What word is in the file?' "
             "-n 16 --quiet 2>/dev/null", chat, model);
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
    snprintf(cmd, sizeof cmd, "%s -m %s -p 'What is the secret word in the file?' "
             "--file /tmp/kllm-oneshot-context.txt -n 16 -q 2>/dev/null", chat, model);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "pineapple"),
       "--file context reaches the model; -q prints only the answer");
    free(out);
    unlink("/tmp/kllm-oneshot-context.txt");

    // Policy reaches the tool loop without touching chat.conf: an allow rule
    // runs the call with no TTY prompt, a deny rule blocks it.
    mkdir("/tmp/kllm-pol-agent", 0755);
    snprintf(cmd, sizeof cmd,
             "cd /tmp/kllm-pol-agent && printf 'Run the shell command echo hi "
             "using run_command, then answer briefly.\\n/exit\\n' | "
             "%s -m %s --ctx 2048 --repl --mode agent -n 200 --no-stats "
             "--policy 'run_command * allow' 2>/dev/null", chat, model);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "run_command") && strstr(out, "\xe2\x9c\x93 ok"),
       "--policy allow runs a tool call with no approval prompt");
    free(out);

    snprintf(cmd, sizeof cmd,
             "cd /tmp/kllm-pol-agent && printf 'Run the shell command echo hi "
             "using run_command, then answer briefly.\\n/exit\\n' | "
             "%s -m %s --ctx 2048 --repl --mode agent --auto -n 200 --no-stats "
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
