// test_sessions_cli.c — scan/export/delete of saved chat journals.
#include "../tools/sessions_cli.h"
#include "session_log.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static int put(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    size_t n = strlen(text);
    ssize_t w = write(fd, text, n);
    close(fd);
    return w == (ssize_t)n ? 0 : -1;
}

int main(void) {
    char tmpl[] = "/tmp/kepler-sessions-XXXXXX";
    char *dir = mkdtemp(tmpl);
    if (!dir) { perror("mkdtemp"); return 1; }
    setenv("KLLM_CHAT_LOG_DIR", dir, 1);

    char a[1024], b[1024];
    snprintf(a, sizeof a, "%s/chat-20261216-120000-1.jsonl", dir);
    snprintf(b, sizeof b, "%s/chat-20261216-130000-2.jsonl", dir);
    ok(put(a, "{\"role\":\"user\",\"content\":\"hello world\"}\n"
              "{\"role\":\"assistant\",\"content\":\"hi there\"}\n") == 0,
       "write first journal");
    ok(put(b, "{\"role\":\"user\",\"content\":\"second chat\"}\n") == 0,
       "write second journal");

    char side[1100];
    snprintf(side, sizeof side, "%s.meta", a);
    ok(slog_meta_write(a, "/models/a.gguf", 2048, "0.2.0") == 0,
       "write metadata sidecar");
    snprintf(side, sizeof side, "%s.kv", a);
    ok(put(side, "snapshot") == 0, "write snapshot sidecar");

    // Make the second journal strictly newer so the sort is deterministic.
    struct timespec ts[2];
    ts[0].tv_sec = ts[1].tv_sec = time(NULL) + 10;
    ts[0].tv_nsec = ts[1].tv_nsec = 0;
    utimensat(AT_FDCWD, b, ts, 0);

    SessionRow *v = NULL;
    int n = sessions_scan(&v);
    ok(n == 2, "scan finds both journals");
    ok(n == 2 && strstr(v[0].path, "130000-2") != NULL,
       "newest journal comes first");
    int ai = 0;
    for (int i = 0; i < n; i++)
        if (strstr(v[i].path, "120000-1")) ai = i;
    ok(n == 2 && v[ai].msgs == 2, "message count comes from the journal");
    ok(n == 2 && strcmp(v[ai].title, "hello world") == 0,
       "title is the first line of the first message");
    ok(n == 2 && v[ai].ctx == 2048 &&
       strcmp(v[ai].model, "/models/a.gguf") == 0,
       "model and ctx come from the meta sidecar");
    ok(n == 2 && v[ai].snap_mb == 1, "snapshot size is reported in MiB");
    ok(n == 2 && strcmp(v[0].id, "chat-20261216-130000-2") == 0,
       "id is the file name without .jsonl");

    char out[1100];
    snprintf(out, sizeof out, "%s/export.json", dir);
    ok(n == 2 && sessions_export(v[ai].id, out) == 0, "export writes JSON");
    FILE *f = fopen(out, "r");
    char buf[4096];
    size_t got = f ? fread(buf, 1, sizeof buf - 1, f) : 0;
    if (f) fclose(f);
    buf[got] = 0;
    ok(strstr(buf, "\"ctx\":2048") != NULL &&
       strstr(buf, "\"role\":\"assistant\"") != NULL &&
       strstr(buf, "hello world") != NULL,
       "export keeps meta and every message");

    ok(n == 2 && sessions_delete(v[ai].id) == 0, "delete removes the session");
    ok(access(a, F_OK) != 0, "journal file is gone");
    snprintf(side, sizeof side, "%s.meta", a);
    ok(access(side, F_OK) != 0, "meta sidecar is gone");
    snprintf(side, sizeof side, "%s.kv", a);
    ok(access(side, F_OK) != 0, "snapshot sidecar is gone");

    free(v);
    unlink(b);
    snprintf(side, sizeof side, "%s/export.json", dir);
    unlink(side);
    rmdir(dir);

    printf("\nsessions_cli: passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
