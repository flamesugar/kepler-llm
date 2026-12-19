// test_debug_cli — `kepler models` and `kepler debug paths|config|agents`
// against the built manager binary. No model is loaded; only headers are read.
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

#pragma GCC diagnostic ignored "-Wunused-result"
static char *run(const char *cmd, int *rc) {
    char tmp[] = "/tmp/kdbg-XXXXXX";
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
    const char *bin = getenv("KLLM_DEBUG_BIN");
    if (!bin) bin = "./tools/kepler";
    // Isolate the CLI from the developer's ~/models and config: `models`
    // otherwise probes every checkpoint on disk (seconds of I/O) and the
    // test only checks the output shape for an empty model directory.
    char home[] = "/tmp/kdbg-home-XXXXXX";
    if (mkdtemp(home)) {
        setenv("HOME", home, 1);
        unsetenv("XDG_CONFIG_HOME");
        unsetenv("XDG_DATA_HOME");
        unsetenv("XDG_CACHE_HOME");
        unsetenv("XDG_STATE_HOME");
    }
    char cmd[1024];
    int rc = 0;

    snprintf(cmd, sizeof cmd, "%s debug paths --json", bin);
    char *out = run(cmd, &rc);
    ok(rc == 0 && out && out[0] == '{' && strstr(out, "\"sessions\"") &&
       strstr(out, "\"kepler_config\""), "debug paths --json is one JSON object");
    free(out);

    snprintf(cmd, sizeof cmd, "%s debug paths", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "sessions") && !strchr(out, '{'),
       "debug paths prints a plain table without --json");
    free(out);

    snprintf(cmd, sizeof cmd, "%s debug config --json", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "\"values\"") &&
       strstr(out, "[model]") && strstr(out, "\"exists\""),
       "debug config --json carries the effective values");
    free(out);

    snprintf(cmd, sizeof cmd, "%s debug agents --json", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && strstr(out, "\"agent\"") && strstr(out, "\"plan\"") &&
       strstr(out, "\"read_only\":false"), "debug agents --json lists the modes");
    free(out);

    // Policy rules from chat.conf are reported by `debug agents`.
    char conf[] = "/tmp/kdbg-conf-XXXXXX";
    int cfd = mkstemp(conf);
    ok(cfd >= 0, "temp chat.conf created");
    if (cfd >= 0) {
        const char *body = "policy write_file /etc/* deny\n"
                           "policy run_command git * allow\n";
        write(cfd, body, strlen(body));
        close(cfd);
        snprintf(cmd, sizeof cmd,
                 "KLLM_CHAT_CONFIG=%s %s debug agents --json", conf, bin);
        out = run(cmd, &rc);
        ok(rc == 0 && out && strstr(out, "\"policy\":[{") &&
           strstr(out, "\"tool\":\"write_file\"") &&
           strstr(out, "\"effect\":\"deny\""),
           "debug agents --json includes the chat.conf policy rules");
        free(out);
        snprintf(cmd, sizeof cmd, "KLLM_CHAT_CONFIG=%s %s debug agents", conf, bin);
        out = run(cmd, &rc);
        ok(rc == 0 && out && strstr(out, "deny  write_file") &&
           strstr(out, "(later rules win)"),
           "debug agents prints the policy table");
        free(out);
        unlink(conf);
    }

    snprintf(cmd, sizeof cmd, "%s debug nonsense", bin);
    out = run(cmd, &rc);
    ok(rc != 0, "debug rejects an unknown subcommand");
    free(out);

    snprintf(cmd, sizeof cmd, "%s models --json", bin);
    out = run(cmd, &rc);
    // Per-model entries carry "vision"; an empty model dir only has the array.
    ok(rc == 0 && out && strstr(out, "\"models\":[") &&
       (strstr(out, "\"models\":[]") || strstr(out, "\"vision\":")),
       "models --json returns the model array with vision info");
    free(out);

    snprintf(cmd, sizeof cmd, "%s models", bin);
    out = run(cmd, &rc);
    ok(rc == 0 && out && ((strstr(out, "NAME") && strstr(out, "VISION")) ||
                          strstr(out, "no *.gguf")),
       "models prints a table with a VISION column (or an empty-dir note)");
    free(out);

    char rmcmd[256];
    snprintf(rmcmd, sizeof rmcmd, "rm -rf '%s'", home);
    if (system(rmcmd)) { /* best effort */ }
    printf("\ntest_debug_cli: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
