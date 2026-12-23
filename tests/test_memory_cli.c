// test_memory_cli.c — `kepler memory` editing/export/import and core limits.
#define _POSIX_C_SOURCE 200809L
#include "../tools/memory_cli.h"
#include "../src/agent_tools_internal.h"
#include "kl_util.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fails;
static void ok(int cond, const char *what) {
    printf("%-66s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) fails++;
}

static int has(const char *s, const char *sub) {
    return s && strstr(s, sub) != NULL;
}

static int read_fd_all(int fd, char **out) {
    *out = NULL;
    if (lseek(fd, 0, SEEK_SET) < 0) return -1;
    KlBuf b = {0};
    char chunk[4096];
    for (;;) {
        ssize_t n = read(fd, chunk, sizeof chunk);
        if (n < 0) {
            if (errno == EINTR) continue;
            kl_buf_free(&b);
            return -1;
        }
        if (n == 0) break;
        if (kl_buf_add(&b, chunk, (size_t)n) != 0) {
            kl_buf_free(&b);
            return -1;
        }
    }
    if (!b.p) {
        b.p = strdup("");
        if (!b.p) return -1;
    }
    *out = b.p;
    return 0;
}

// Run memory_cmd with stdout/stderr/stdin redirected to temp files and capture
// both streams. stdin_content may be NULL (empty stdin).
static int run_cmd(int argc, char **argv, int json, const char *stdin_content,
                   char **out, char **errout, int *rc_out) {
    *out = NULL;
    *errout = NULL;
    *rc_out = 1;
    char to[] = "/tmp/kmem-out-XXXXXX";
    char te[] = "/tmp/kmem-err-XXXXXX";
    char ti[] = "/tmp/kmem-in-XXXXXX";
    int fo = mkstemp(to), fe = mkstemp(te), fi = mkstemp(ti);
    if (fo < 0 || fe < 0 || fi < 0) {
        if (fo >= 0) { close(fo); unlink(to); }
        if (fe >= 0) { close(fe); unlink(te); }
        if (fi >= 0) { close(fi); unlink(ti); }
        return -1;
    }
    if (stdin_content &&
        kl_write_all(fi, stdin_content, strlen(stdin_content)) != 0) {
        close(fo); close(fe); close(fi);
        unlink(to); unlink(te); unlink(ti);
        return -1;
    }
    if (lseek(fi, 0, SEEK_SET) < 0) {
        close(fo); close(fe); close(fi);
        unlink(to); unlink(te); unlink(ti);
        return -1;
    }
    int si = dup(STDIN_FILENO), so = dup(STDOUT_FILENO),
        se = dup(STDERR_FILENO);
    if (si < 0 || so < 0 || se < 0) {
        if (si >= 0) close(si);
        if (so >= 0) close(so);
        if (se >= 0) close(se);
        close(fo); close(fe); close(fi);
        unlink(to); unlink(te); unlink(ti);
        return -1;
    }
    fflush(stdout);
    fflush(stderr);
    int redirected = dup2(fi, STDIN_FILENO) >= 0 &&
                     dup2(fo, STDOUT_FILENO) >= 0 &&
                     dup2(fe, STDERR_FILENO) >= 0;
    int rc = 1;
    if (redirected) {
        clearerr(stdin);
        clearerr(stdout);
        clearerr(stderr);
        rc = memory_cmd(argc, argv, json);
    }
    fflush(stdout);
    fflush(stderr);
    if (dup2(si, STDIN_FILENO) < 0 || dup2(so, STDOUT_FILENO) < 0 ||
        dup2(se, STDERR_FILENO) < 0)
        redirected = 0;
    close(si); close(so); close(se); close(fi);
    int got = read_fd_all(fo, out) == 0 && read_fd_all(fe, errout) == 0;
    close(fo); close(fe);
    unlink(to); unlink(te); unlink(ti);
    if (!redirected || !got) {
        free(*out); free(*errout);
        *out = *errout = NULL;
        return -1;
    }
    *rc_out = rc;
    return 0;
}

static int put_text(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    size_t n = strlen(text);
    int rc = kl_write_all(fd, text, n);
    if (close(fd) != 0) rc = -1;
    return rc;
}

static int put_bytes(const char *path, const void *data, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    int rc = kl_write_all(fd, data, len);
    if (close(fd) != 0) rc = -1;
    return rc;
}

static void remove_tree(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        struct dirent *de;
        while (d && (de = readdir(d))) {
            if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
                continue;
            char child[PATH_MAX];
            if (snprintf(child, sizeof child, "%s/%s", path, de->d_name) <
                (int)sizeof child)
                remove_tree(child);
        }
        if (d) closedir(d);
        rmdir(path);
    } else {
        unlink(path);
    }
}

#define RUN(args, json, in, rc, out, err) \
    run_cmd((int)(sizeof(args) / sizeof((args)[0])), (args), (json), (in), \
            &(out), &(err), &(rc))

int main(void) {
    char tmpl[] = "/tmp/kepler-memory-cli-XXXXXX";
    char *dir = mkdtemp(tmpl);
    if (!dir) { perror("mkdtemp"); return 1; }
    char memdir[PATH_MAX], memfile[PATH_MAX], fpath[PATH_MAX];
    snprintf(memdir, sizeof memdir, "%s/store", dir);
    snprintf(memfile, sizeof memfile, "%s/memory.jsonl", memdir);
    setenv("KEPLER_MEMORY_DIR", memdir, 1);
    setenv("KEPLER_MEMORY_EMBED", "0", 1);

    char *out = NULL, *err = NULL;
    int rc = 1;

    {   // path + empty store + usage errors
        char *a[] = { "path", "--json" };
        ok(RUN(a, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"path\":") && has(out, memdir) &&
           has(out, "memory.jsonl"), "path --json reports the JSONL file");
        free(out); free(err);
        out = err = NULL;

        a[0] = "path";
        ok(RUN(a, 1, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, memdir), "global json flag is honored by path");
        free(out); free(err);
        out = err = NULL;

        char *l1[] = { "list" };
        ok(RUN(l1, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "(memory is empty)\n"),
           "list reports an empty store");
        free(out); free(err);
        out = err = NULL;

        char *l2[] = { "list", "--json" };
        ok(RUN(l2, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "{\"format\":\"kepler-memory\",\"version\":1,"
                        "\"entries\":[]}\n"),
           "list --json prints an empty canonical snapshot");
        free(out); free(err);
        out = err = NULL;

        char *l3[] = { "list", "--scope", "nope" };
        ok(RUN(l3, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "(no matching memories)\n"),
           "filtered list distinguishes no matches from empty store");
        free(out); free(err);
        out = err = NULL;

        char *bad[] = { "search" };
        ok(RUN(bad, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "search needs a non-empty query"),
           "search without a query is rejected");
        free(out); free(err);
        out = err = NULL;

        char *unk[] = { "wat" };
        ok(RUN(unk, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "unknown command: wat") && has(err, "usage:"),
           "unknown command prints usage on stderr");
        free(out); free(err);
        out = err = NULL;

        char *hp[] = { "help" };
        ok(RUN(hp, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "usage: kepler memory"), "help prints usage");
        free(out); free(err);
        out = err = NULL;
    }

    {   // set/edit, search, list, JSON snapshots
        char *s1[] = { "set", "city", "Москва" };
        ok(RUN(s1, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "saved memory \"global/city\" (v1)\n"),
           "set creates a global v1 entry");
        free(out); free(err);
        out = err = NULL;

        char *s2[] = { "set", "city", "Казань", "--tags", "travel, user",
                       "--json" };
        ok(RUN(s2, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"ok\":true") &&
           has(out, "updated memory \\\"global/city\\\" (v2"),
           "set updates scope+key, bumps version and keeps old");
        free(out); free(err);
        out = err = NULL;

        char *s3[] = { "set", "project-city", "Сочи", "--scope", "project/a",
                       "--tags", "travel" };
        ok(RUN(s3, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "project/a/project-city"),
           "set stores an entry in a named scope");
        free(out); free(err);
        out = err = NULL;

        char *s4[] = { "set", "note", "-" };
        const char *note = "line1\nwith \"q\"\nline2\n";
        ok(RUN(s4, 0, note, rc, out, err) == 0 && rc == 0 &&
           has(out, "global/note"),
           "set CONTENT `-` reads content from stdin");
        free(out); free(err);
        out = err = NULL;

        char *lr[] = { "list" };
        ok(RUN(lr, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "[global] city (v2, updated ") &&
           has(out, "; tags: travel, user") && has(out, "Казань") &&
           has(out, "[global] note (v1") &&
           has(out, "line1\nwith \"q\"\nline2") &&
           has(out, "[project/a] project-city (v1"),
           "list prints every entry sorted by scope and key");
        free(out); free(err);
        out = err = NULL;

        char *lh[] = { "list", "--history", "--scope", "global" };
        ok(RUN(lh, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "Казань") && has(out, "old (v1, updated ") &&
           has(out, "Москва") && !has(out, "project-city"),
           "list --history shows the previous value in one scope");
        free(out); free(err);
        out = err = NULL;

        char *sr[] = { "search", "казан", "--history" };
        ok(RUN(sr, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "[global] city") && has(out, "Казань") &&
           has(out, "old (v1, updated ") && has(out, "Москва"),
           "search ranks/matches Cyrillic case-insensitively with history");
        free(out); free(err);
        out = err = NULL;

        char *sj[] = { "search", "казан", "--json" };
        ok(RUN(sj, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"format\":\"kepler-memory\"") &&
           has(out, "\"version\":1") &&
           has(out, "\"key\":\"city\"") && has(out, "{\"key\":\"city\"") &&
           !has(out, "project-city") && has(out, "\"prev\":\"Москва\""),
           "search --json returns a filtered canonical snapshot");
        free(out); free(err);
        out = err = NULL;

        char *sg[] = { "search", "казан", "--tag", "user" };
        ok(RUN(sg, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "[global] city"),
           "search honors --tag filter");
        free(out); free(err);
        out = err = NULL;

        char *st[] = { "search", "шорткат" };
        ok(RUN(st, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "(no matching memories)\n"),
           "unmatched search reports no matching memories");
        free(out); free(err);
        out = err = NULL;

        char *lj[] = { "list", "--limit", "1" };
        ok(RUN(lj, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "[global] city") && !has(out, "[global] note") &&
           !has(out, "project-city") &&
           has(out, "(1 of 3 memories shown; raise limit)"),
           "list --limit truncates output and reports the remainder");
        free(out); free(err);
        out = err = NULL;

        char *ljj[] = { "list", "--limit", "1", "--json" };
        int nkey = 0;
        if (RUN(ljj, 0, NULL, rc, out, err) == 0 && rc == 0 && out)
            for (const char *p = out; (p = strstr(p, "\"key\":")); p++)
                nkey++;
        ok(rc == 0 && nkey == 1, "list --limit --json limits snapshot entries");
        free(out); free(err);
        out = err = NULL;

        char *ltag[] = { "list", "--tag", "travel" };
        ok(RUN(ltag, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "[global] city") && has(out, "[project/a] project-city") &&
           !has(out, "[global] note"), "list --tag filters by exact tag");
        free(out); free(err);
        out = err = NULL;

        char *lbad[] = { "list", "--limit", "0" };
        ok(RUN(lbad, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "limit must be an integer between 1 and 500"),
           "list rejects an invalid limit");
        free(out); free(err);
        out = err = NULL;

        char *sbad[] = { "search", "x", "--limit", "51" };
        ok(RUN(sbad, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "between 1 and 50"),
           "search rejects a limit above the recall cap");
        free(out); free(err);
        out = err = NULL;

        char *setmissing[] = { "set", "onlykey" };
        ok(RUN(setmissing, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "set needs KEY and CONTENT"),
           "set without content is rejected by the CLI");
        free(out); free(err);
        out = err = NULL;

        char *setbadttl[] = { "set", "k", "v", "--ttl", "nope" };
        ok(RUN(setbadttl, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "invalid --ttl"), "set rejects non-numeric ttl");
        free(out); free(err);
        out = err = NULL;

        char *setnegttl[] = { "set", "k", "v", "--ttl", "-5" };
        ok(RUN(setnegttl, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "ttl must be between"), "set passes ttl bounds check");
        free(out); free(err);
        out = err = NULL;

        char *setempty[] = { "set", "k", "" };
        ok(RUN(setempty, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "needs a non-empty \"content\""),
           "set rejects empty content");
        free(out); free(err);
        out = err = NULL;

        char *longin = malloc(4098);
        if (longin) {
            memset(longin, 'a', 4097);
            longin[4097] = 0;
            char *setbig[] = { "set", "big", "-" };
            ok(RUN(setbig, 0, longin, rc, out, err) == 0 && rc == 1 &&
               has(err, "memory content is too long (limit 4096 bytes)"),
               "set rejects stdin content above 4096 bytes");
            free(out); free(err);
            out = err = NULL;
            free(longin);
        } else {
            ok(0, "set rejects stdin content above 4096 bytes");
        }
    }

    {   // export form + atomic file output
        char *ex[] = { "export" };
        char *lj[] = { "list", "--json" };
        char *listj = NULL, *lerr = NULL;
        int lrc = 1;
        int lr1 = RUN(lj, 0, NULL, lrc, listj, lerr);
        free(lerr);
        ok(lr1 == 0 && lrc == 0 &&
           RUN(ex, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           out && listj && !strcmp(out, listj),
           "export stdout matches the canonical list --json snapshot");
        free(listj); free(out); free(err);
        out = err = NULL;

        snprintf(fpath, sizeof fpath, "%s/backup.json", dir);
        char *eo[] = { "export", "--scope", "global", "--tag", "travel",
                       "-o", fpath, "--json" };
        ok(RUN(eo, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"ok\":true") && has(out, fpath),
           "export -o writes the file and reports JSON status");
        struct stat st;
        char *fdata = NULL;
        size_t flen = 0;
        if (stat(fpath, &st) == 0 && S_ISREG(st.st_mode) &&
            (st.st_mode & 0777) == 0600) {
            FILE *f = fopen(fpath, "rb");
            if (f) {
                fseek(f, 0, SEEK_END);
                long n = ftell(f);
                fseek(f, 0, SEEK_SET);
                if (n >= 0) {
                    fdata = malloc((size_t)n + 1);
                    if (fdata) {
                        flen = fread(fdata, 1, (size_t)n, f);
                        fdata[flen] = 0;
                    }
                }
                fclose(f);
            }
        }
        ok(fdata && has(fdata, "\"key\":\"city\"") &&
           !has(fdata, "project-city") && !has(fdata, "global/note"),
           "export -o filters by scope/tag and mode is 0600");
        free(fdata); free(out); free(err);
        out = err = NULL;

        char *eq[] = { "export", "--query", "Казан", "--limit", "5" };
        ok(RUN(eq, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"key\":\"city\"") && !has(out, "project-city"),
           "export supports query and limit filters");
        free(out); free(err);
        out = err = NULL;

        char *ez[] = { "export", "--tag", "missing" };
        ok(RUN(ez, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"entries\":[]"),
           "export with no matches yields an empty snapshot");
        free(out); free(err);
        out = err = NULL;

        char *elimit[] = { "export", "--limit", "501" };
        ok(RUN(elimit, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "between 1 and 500"), "export rejects invalid limit");
        free(out); free(err);
        out = err = NULL;

        char *ebadout[] = { "export", "-o", "/nonexistent-kmem-dir/out.json" };
        ok(RUN(ebadout, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "cannot create temporary file"),
           "export -o reports a concrete write error");
        free(out); free(err);
        out = err = NULL;

        char *extra[] = { "export", "extra" };
        ok(RUN(extra, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "unexpected argument"),
           "export rejects positional arguments");
        free(out); free(err);
        out = err = NULL;
    }

    {   // import validation and error safety
        char *nofile[] = { "import", "/tmp/kmem-does-not-exist-xyz" };
        ok(RUN(nofile, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "cannot open"), "import reports a missing file");
        free(out); free(err);
        out = err = NULL;

        char *nopath[] = { "import" };
        ok(RUN(nopath, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "import needs a FILE"), "import requires a file");
        free(out); free(err);
        out = err = NULL;

        char *badopt[] = { "import", "--nope", "x" };
        ok(RUN(badopt, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "unknown option"), "import rejects unknown options");
        free(out); free(err);
        out = err = NULL;

        struct { const char *name, *data; const char *want; } bads[] = {
            { "empty", "", "memory snapshot is empty" },
            { "badjson", "{bad\n", "not valid JSON" },
            { "trail", "{\"format\":\"kepler-memory\",\"version\":1,"
                       "\"entries\":[]} x\n", "trailing data after JSON" },
            { "fmt", "{\"format\":\"other\",\"version\":1,\"entries\":[]}\n",
              "format must be \"kepler-memory\"" },
            { "verstr", "{\"format\":\"kepler-memory\",\"version\":\"1\","
                        "\"entries\":[]}\n", "\"version\" must be an integer" },
            { "ver2", "{\"format\":\"kepler-memory\",\"version\":2,"
                      "\"entries\":[]}\n", "version 2 is not supported" },
            { "noentries", "{\"format\":\"kepler-memory\",\"version\":1}\n",
              "needs an \"entries\" array" },
            { "objentries", "{\"format\":\"kepler-memory\",\"version\":1,"
                            "\"entries\":{}}\n",
              "\"entries\" must be a JSON array" },
            { "badelem", "{\"format\":\"kepler-memory\",\"version\":1,"
                         "\"entries\":[{\"key\":\"k\"}]}\n",
              "entry 1 is invalid" },
            { "dup", "{\"format\":\"kepler-memory\",\"version\":1,"
                     "\"entries\":[{\"key\":\"k\",\"scope\":\"s\","
                     "\"content\":\"a\"},{\"key\":\"k\",\"scope\":\"s\","
                     "\"content\":\"b\"}]}\n",
              "duplicate entry \"s/k\"" },
            { "badtime", "{\"format\":\"kepler-memory\",\"version\":1,"
                         "\"entries\":[{\"key\":\"k\",\"scope\":\"s\","
                         "\"content\":\"a\",\"created\":\"x\"}]}\n",
              "entry 1 is invalid" },
            { "negtimestamp", "{\"format\":\"kepler-memory\",\"version\":1,"
                              "\"entries\":[{\"key\":\"k\",\"scope\":\"s\","
                              "\"content\":\"a\",\"updated\":-1}]}\n",
              "entry 1 is invalid" },
        };
        for (size_t i = 0; i < sizeof bads / sizeof bads[0]; i++) {
            snprintf(fpath, sizeof fpath, "%s/%s.json", dir, bads[i].name);
            put_text(fpath, bads[i].data);
            char *ia[] = { "import", fpath };
            ok(RUN(ia, 0, NULL, rc, out, err) == 0 && rc == 1 &&
               has(err, bads[i].want), bads[i].name);
            free(out); free(err);
            out = err = NULL;
        }
        {
            char nulfile[PATH_MAX];
            snprintf(nulfile, sizeof nulfile, "%s/nul.json", dir);
            const char nul[] = "{\"format\":\"kepler-memory\",\"version\":1,"
                               "\"entries\":[]}\0";
            put_bytes(nulfile, nul, sizeof nul);
            char *ia[] = { "import", nulfile };
            ok(RUN(ia, 0, NULL, rc, out, err) == 0 && rc == 1 &&
               has(err, "NUL byte"), "NUL byte in snapshot is rejected");
            free(out); free(err);
            out = err = NULL;
        }
        {
            char manyfile[PATH_MAX];
            snprintf(manyfile, sizeof manyfile, "%s/many.json", dir);
            KlBuf mb = {0};
            kl_buf_s(&mb, "{\"format\":\"kepler-memory\",\"version\":1,"
                          "\"entries\":[");
            for (int i = 0; i < 501; i++) {
                if (i) kl_buf_c(&mb, ',');
                kl_buf_addf(&mb, "{\"key\":\"k%d\",\"scope\":\"s\","
                                 "\"content\":\"x\",\"created\":1,"
                                 "\"updated\":1,\"version\":1}", i);
            }
            kl_buf_s(&mb, "]}\n");
            put_text(manyfile, mb.p ? mb.p : "");
            kl_buf_free(&mb);
            char *ia[] = { "import", manyfile };
            ok(RUN(ia, 0, NULL, rc, out, err) == 0 && rc == 1 &&
               has(err, "too many entries (limit 500)"),
               "import rejects a snapshot over the 500-entry limit");
            free(out); free(err);
            out = err = NULL;
        }
        {
            char bigfile[PATH_MAX];
            snprintf(bigfile, sizeof bigfile, "%s/big.json", dir);
            size_t blen = AGENT_MEMORY_IMPORT_MAX + 1;
            char *big = malloc(blen);
            if (big) {
                memset(big, ' ', blen);
                put_bytes(bigfile, big, blen);
                free(big);
                char *ia[] = { "import", bigfile };
                ok(RUN(ia, 0, NULL, rc, out, err) == 0 && rc == 1 &&
                   has(err, "memory snapshot is too large (limit 4 MiB)"),
                   "import rejects a snapshot over 4 MiB");
            } else {
                ok(0, "import rejects a snapshot over 4 MiB");
            }
            free(out); free(err);
            out = err = NULL;
        }
    }

    {   // merge import, stats, history/version handling, stdin
        snprintf(fpath, sizeof fpath, "%s/merge.json", dir);
        const char *snap =
            "{\"format\":\"kepler-memory\",\"version\":1,\"entries\":["
            "{\"key\":\"city\",\"scope\":\"global\",\"content\":\"Тверь\","
            "\"tags\":\"city\",\"created\":1000,\"updated\":1100,"
            "\"version\":4,\"expires\":0,\"prev_updated\":0,\"prev\":\"\"},"
            "{\"key\":\"lang\",\"scope\":\"global\",\"content\":\"ru\","
            "\"tags\":\"pref\",\"created\":1200,\"updated\":1200,"
            "\"version\":1,\"expires\":0,\"prev_updated\":0,\"prev\":\"\"},"
            "{\"key\":\"old\",\"scope\":\"global\",\"content\":\"x\","
            "\"tags\":\"\",\"created\":10,\"updated\":20,\"version\":1,"
            "\"expires\":1,\"prev_updated\":0,\"prev\":\"\"}]}\n";
        put_text(fpath, snap);
        char *im[] = { "import", fpath, "--json" };
        ok(RUN(im, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"ok\":true") && has(out, "\"replace\":false") &&
           has(out, "\"entries\":2,\"added\":1,\"updated\":1,\"unchanged\":0,"
                      "\"expired\":1") &&
           has(out, "imported 2 memories (1 added, 1 updated, 0 unchanged; "
                    "1 expired skipped)"),
           "merge import reports added/updated/unchanged/expired stats");
        free(out); free(err);
        out = err = NULL;

        char *sc[] = { "search", "Тверь", "--json" };
        ok(RUN(sc, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"version\":5") && has(out, "\"content\":\"Тверь\"") &&
           has(out, "\"prev\":\"Казань\"") && has(out, "\"tags\":\"city\""),
           "merge updates an entry, uses max version+1 and keeps old");
        free(out); free(err);
        out = err = NULL;

        char *slang[] = { "search", "lang", "--json" };
        ok(RUN(slang, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"key\":\"lang\"") && has(out, "\"content\":\"ru\""),
           "merge adds a new entry from the snapshot");
        free(out); free(err);
        out = err = NULL;

        char *sold[] = { "search", "old", "--json" };
        ok(RUN(sold, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !has(out, "\"key\":\"old\""),
           "merge skips expired snapshot entries");
        free(out); free(err);
        out = err = NULL;

        ok(RUN(im, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"entries\":2,\"added\":0,\"updated\":0,\"unchanged\":2,"
                      "\"expired\":1"),
           "re-importing the same snapshot is a no-op");
        free(out); free(err);
        out = err = NULL;

        const char *stdin_snap =
            "{\"format\":\"kepler-memory\",\"version\":1,\"entries\":["
            "{\"key\":\"pipe\",\"scope\":\"global\",\"content\":\"from stdin\","
            "\"tags\":\"\",\"created\":5,\"updated\":6,\"version\":1,"
            "\"expires\":0,\"prev_updated\":0,\"prev\":\"\"}]}\n";
        char *ip[] = { "import", "-", "--json" };
        ok(RUN(ip, 0, stdin_snap, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"added\":1,\"updated\":0,\"unchanged\":0") &&
           has(out, "\"message\":\"imported 1 memory"),
           "import FILE `-` reads a snapshot from stdin");
        free(out); free(err);
        out = err = NULL;

        char *sp[] = { "search", "pipe", "--json" };
        ok(RUN(sp, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"content\":\"from stdin\""),
           "stdin import is persisted in the store");
        free(out); free(err);
        out = err = NULL;

        snprintf(fpath, sizeof fpath, "%s/merge.json", dir);
        char *ig[] = { "import", fpath };
        ok(RUN(ig, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "imported 2 memories (0 added, 0 updated, 2 unchanged; "
                        "1 expired skipped)\n"),
           "merge import human output reports the same counters");
        free(out); free(err);
        out = err = NULL;
    }

    {   // replace import requires --yes and writes atomically
        snprintf(fpath, sizeof fpath, "%s/replace.json", dir);
        const char *one =
            "{\"format\":\"kepler-memory\",\"version\":1,\"entries\":["
            "{\"key\":\"only\",\"scope\":\"global\",\"content\":\"one\","
            "\"tags\":\"\",\"created\":1,\"updated\":2,\"version\":1,"
            "\"expires\":0,\"prev_updated\":0,\"prev\":\"\"}]}\n";
        put_text(fpath, one);
        char *ir[] = { "import", fpath, "--replace" };
        ok(RUN(ir, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "refusing to replace the memory store without --yes"),
           "replace import without --yes is refused non-interactively");
        free(out); free(err);
        out = err = NULL;

        char *still[] = { "search", "Тверь" };
        ok(RUN(still, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "Тверь"), "refused replace leaves the store untouched");
        free(out); free(err);
        out = err = NULL;

        char *iry[] = { "import", fpath, "--replace", "--yes", "--json" };
        ok(RUN(iry, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"replace\":true") &&
           has(out, "\"entries\":1,\"added\":1,\"updated\":0,\"unchanged\":0,"
                      "\"expired\":0") &&
           has(out, "replaced memory store with 1 memory"),
           "replace import with --yes reports stats and replacement");
        free(out); free(err);
        out = err = NULL;

        char *lo[] = { "list" };
        ok(RUN(lo, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "[global] only") && has(out, "\none") &&
           !has(out, "Тверь") && !has(out, "from stdin"),
           "replace import drops entries not in the snapshot");
        free(out); free(err);
        out = err = NULL;

        struct stat st;
        ok(stat(memfile, &st) == 0 && S_ISREG(st.st_mode) &&
           (st.st_mode & 0777) == 0600,
           "replaced store remains a 0600 regular file");
        char *badrep[] = { "import", fpath, "--replace", "--yes" };
        put_text(fpath, "{bad\n");
        ok(RUN(badrep, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "not valid JSON"),
           "invalid replace import reports a parse error");
        free(out); free(err);
        out = err = NULL;
        ok(RUN(lo, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "[global] only") && has(out, "\none"),
           "invalid replace import leaves the store untouched");
        free(out); free(err);
        out = err = NULL;
    }

    {   // forget single/scope/all confirmation behavior
        char *fa[] = { "forget", "only", "--json" };
        ok(RUN(fa, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"ok\":true") &&
           has(out, "forgot memory \\\"global/only\\\" (v1)"),
           "forget KEY deletes one entry and reports JSON");
        free(out); free(err);
        out = err = NULL;

        char *fmiss[] = { "forget", "only" };
        ok(RUN(fmiss, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "memory \"global/only\" not found"),
           "forgetting a missing key reports concrete error");
        free(out); free(err);
        out = err = NULL;

        char *fnone[] = { "forget" };
        ok(RUN(fnone, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "forget needs KEY (or --all)"),
           "forget requires KEY or --all");
        free(out); free(err);
        out = err = NULL;

        char *faall[] = { "forget", "--all", "only" };
        ok(RUN(faall, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "--all does not take a KEY"),
           "forget --all and KEY together are rejected");
        free(out); free(err);
        out = err = NULL;

        char *sa[] = { "set", "a", "one" };
        char *sb[] = { "set", "b", "two", "--scope", "sc" };
        char *scc[] = { "set", "c", "three", "--scope", "sc" };
        int seed1 = RUN(sa, 0, NULL, rc, out, err) == 0 && rc == 0;
        free(out); free(err); out = err = NULL;
        int seed2 = RUN(sb, 0, NULL, rc, out, err) == 0 && rc == 0;
        free(out); free(err); out = err = NULL;
        int seed3 = RUN(scc, 0, NULL, rc, out, err) == 0 && rc == 0;
        ok(seed1 && seed2 && seed3, "seed entries for forget tests");
        free(out); free(err);
        out = err = NULL;

        char *fsc0[] = { "forget", "--all", "--scope", "sc", "--json" };
        ok(RUN(fsc0, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "refusing to forget all memories without --yes"),
           "scope-wide forget-all requires --yes");
        free(out); free(err);
        out = err = NULL;

        char *fsc[] = { "forget", "--all", "--scope", "sc", "--yes", "--json" };
        ok(RUN(fsc, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "forgot 2 memories in scope \\\"sc\\\""),
           "forget --all --scope --yes removes that scope");
        free(out); free(err);
        out = err = NULL;

        char *la[] = { "list" };
        ok(RUN(la, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "[global] a") && !has(out, "[sc]"),
           "scope-wide forget leaves other scopes");
        free(out); free(err);
        out = err = NULL;

        char *fall0[] = { "forget", "--all" };
        ok(RUN(fall0, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "refusing to forget all memories without --yes"),
           "forget-all without --yes is refused non-interactively");
        free(out); free(err);
        out = err = NULL;

        char *fall[] = { "forget", "--all", "--yes" };
        ok(RUN(fall, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "forgot 1 memory\n"),
           "forget --all --yes clears the store");
        free(out); free(err);
        out = err = NULL;

        char *le[] = { "list" };
        ok(RUN(le, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "(memory is empty)\n"),
           "store is empty after forget --all");
        free(out); free(err);
        out = err = NULL;
    }

    {   // suggest: extraction only, no writes, JSON/text/stdin
        char *sg0[] = { "suggest" };
        ok(RUN(sg0, 0, NULL, rc, out, err) == 0 && rc == 1 &&
           has(err, "suggest needs TEXT"),
           "suggest requires text or stdin");
        free(out); free(err);
        out = err = NULL;

        char *sg1[] = { "suggest", "Запомни:", "пицца", "с", "ананасами" };
        ok(RUN(sg1, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "- fact-") &&
           has(out, ": пицца с ананасами (scope global; tags auto; source explicit)"),
           "suggest prints explicit memory candidate without saving");
        free(out); free(err);
        out = err = NULL;

        char *sg2[] = { "suggest", "my name is Alice", "--scope", "work",
                        "--tags", "custom", "--json" };
        ok(RUN(sg2, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           has(out, "\"format\":\"kepler-memory-suggest\"") &&
           has(out, "\"key\":\"user-name\"") &&
           has(out, "\"content\":\"my name is Alice\"") &&
           has(out, "\"scope\":\"work\"") && has(out, "\"tags\":\"custom\"") &&
           has(out, "\"source\":\"name\""),
           "suggest --json reports key/content/scope/tags/source");
        free(out); free(err);
        out = err = NULL;

        char *sg3[] = { "suggest", "-" };
        ok(RUN(sg3, 0, "I live in Paris.\n", rc, out, err) == 0 && rc == 0 &&
           has(out, "- user-location: I live in Paris "
                    "(scope global; tags auto,profile; source location)"),
           "suggest TEXT `-` reads dialogue text from stdin");
        free(out); free(err);
        out = err = NULL;

        char *sg4[] = { "suggest", "Просто вопрос?" };
        ok(RUN(sg4, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "no memory candidates\n"),
           "suggest reports no candidates for a question");
        free(out); free(err);
        out = err = NULL;

        char *sg5[] = { "list" };
        ok(RUN(sg5, 0, NULL, rc, out, err) == 0 && rc == 0 &&
           !strcmp(out, "(memory is empty)\n"),
           "suggest does not write to the memory store");
        free(out); free(err);
        out = err = NULL;
    }

    remove_tree(dir);
    printf("\nmemory_cli: %s (%d failures)\n", fails ? "FAILED" : "passed",
           fails);
    return fails ? 1 : 0;
}
