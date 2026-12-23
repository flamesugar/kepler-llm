// memory_cli.c — `kepler memory` list/search/set/forget/export/import/path.
#define _POSIX_C_SOURCE 200809L

#include "memory_cli.h"
#include "../src/agent_tools_internal.h"
#include "../src/kl_json.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void cli_err(const char *fmt, ...) {
    fputs("kepler memory: ", stderr);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

static void api_err(const char *err) {
    const char *s = err ? err : "unknown error";
    if (!strncmp(s, "ERROR: ", 7)) s += 7;
    cli_err("%s", s);
}

static void json_string(FILE *f, const char *s) {
    fputc('"', f);
    kl_json_fput(f, s ? s : "");
    fputc('"', f);
}

static void print_message(const char *msg) {
    fputs(msg ? msg : "", stdout);
    size_t n = msg ? strlen(msg) : 0;
    if (n == 0 || msg[n - 1] != '\n') fputc('\n', stdout);
}

static int parse_ll(const char *s, long long *out) {
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end) return -1;
    *out = v;
    return 0;
}

static int parse_limit(const char *s, int min, int max, int *out,
                       const char *cmd) {
    long long v = 0;
    if (parse_ll(s, &v) != 0 || v < min || v > max) {
        cli_err("%s: limit must be an integer between %d and %d: %s",
                cmd, min, max, s ? s : "");
        return -1;
    }
    *out = (int)v;
    return 0;
}

static void fmt_time(long long t, char *out, size_t cap) {
    time_t tt = (time_t)t;
    struct tm tm;
    if (!gmtime_r(&tt, &tm) || !strftime(out, cap, "%Y-%m-%d %H:%M UTC", &tm))
        snprintf(out, cap, "?");
}

// Read at most max bytes from f; a longer stream is a concrete error.
static int read_limited(FILE *f, size_t max, char **out, size_t *out_len,
                        const char *too_long) {
    *out = NULL;
    *out_len = 0;
    char *buf = malloc(max + 1);
    if (!buf) {
        cli_err("out of memory");
        return -1;
    }
    size_t n = 0;
    for (;;) {
        size_t got = fread(buf + n, 1, max + 1 - n, f);
        n += got;
        if (n > max) {
            cli_err("%s", too_long);
            free(buf);
            return -1;
        }
        if (got == 0) break;
        if (n == max + 1) break;
    }
    if (ferror(f)) {
        int e = errno;
        cli_err("read failed: %s", strerror(e ? e : EIO));
        free(buf);
        return -1;
    }
    buf[n] = 0;
    *out = buf;
    *out_len = n;
    return 0;
}

static int write_atomic(const char *path, const char *data, size_t len) {
    char *tmpl = kl_asprintf("%s.tmp-XXXXXX", path);
    if (!tmpl) {
        cli_err("out of memory");
        return -1;
    }
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        cli_err("cannot create temporary file for %s: %s", path,
                strerror(errno));
        free(tmpl);
        return -1;
    }
    int bad = 0, e = 0;
    if (fchmod(fd, 0600) != 0) {
        bad = 1;
        e = errno;
    }
    if (!bad && len && kl_write_all(fd, data, len) != 0) {
        bad = 1;
        e = errno;
    }
    if (close(fd) != 0 && !bad) {
        bad = 1;
        e = errno;
    }
    if (!bad && rename(tmpl, path) != 0) {
        bad = 1;
        e = errno;
    }
    if (bad) {
        unlink(tmpl);
        cli_err("cannot write %s: %s", path, strerror(e ? e : EIO));
    }
    free(tmpl);
    return bad ? -1 : 0;
}

static int json_int_field(KlJsonCur obj, const char *name, long long def,
                          long long *out) {
    KlJsonCur v;
    if (!kl_json_member(obj, name, &v)) {
        *out = def;
        return 0;
    }
    if ((size_t)(v.e - v.p) >= 40) return -1;
    char b[40];
    size_t n = (size_t)(v.e - v.p);
    memcpy(b, v.p, n);
    b[n] = 0;
    char *end = NULL;
    errno = 0;
    long long x = strtoll(b, &end, 10);
    if (errno == ERANGE || end == b || *end) return -1;
    *out = x;
    return 0;
}

static int json_string_field(KlJsonCur obj, const char *name, int required,
                             char **out) {
    *out = NULL;
    KlJsonCur v;
    if (!kl_json_member(obj, name, &v)) return required ? -1 : 0;
    char *s = kl_json_str(&v);
    if (!s) return -1;
    *out = s;
    return 0;
}

// Print one snapshot entry in the same shape as agent_memory_recall().
static int print_entry(KlJsonCur e, int history, int *first) {
    char *key = NULL, *scope = NULL, *content = NULL, *tags = NULL,
         *prev = NULL;
    long long updated = 0, expires = 0, version = 1, prev_updated = 0;
    int rc = -1;
    if (json_string_field(e, "key", 1, &key) != 0 ||
        json_string_field(e, "scope", 1, &scope) != 0 ||
        json_string_field(e, "content", 1, &content) != 0 ||
        json_string_field(e, "tags", 0, &tags) != 0 ||
        json_string_field(e, "prev", 0, &prev) != 0 ||
        json_int_field(e, "updated", 0, &updated) != 0 ||
        json_int_field(e, "expires", 0, &expires) != 0 ||
        json_int_field(e, "version", 1, &version) != 0 ||
        json_int_field(e, "prev_updated", 0, &prev_updated) != 0)
        goto done;
    char tb[40], eb[40];
    if (!*first) fputc('\n', stdout);
    *first = 0;
    fmt_time(updated, tb, sizeof tb);
    printf("[%s] %s (v%lld, updated %s", scope, key, version, tb);
    if (tags && *tags) printf("; tags: %s", tags);
    if (expires > 0) {
        fmt_time(expires, eb, sizeof eb);
        printf("; expires %s", eb);
    }
    fputs(")\n", stdout);
    fputs(content, stdout);
    size_t cl = strlen(content);
    if (cl == 0 || content[cl - 1] != '\n') fputc('\n', stdout);
    if (history && version > 1 && prev && *prev) {
        fmt_time(prev_updated, tb, sizeof tb);
        printf("old (v%lld, updated %s):\n", version - 1, tb);
        fputs(prev, stdout);
        size_t pl = strlen(prev);
        if (pl == 0 || prev[pl - 1] != '\n') fputc('\n', stdout);
    }
    rc = 0;
done:
    free(key); free(scope); free(content); free(tags); free(prev);
    return rc;
}

// Print the first `max` entries from a canonical memory snapshot JSON.
// max <= 0 prints every entry. Returns 0 or -1 on malformed snapshot.
static int print_snapshot_entries(const char *json, int max, int history,
                                  int had_filter) {
    KlJsonCur root = { json, json + strlen(json) };
    KlJsonCur v, arr;
    if (!kl_json_member(root, "entries", &v)) return -1;
    kl_json_ws(&v);
    if (v.p >= v.e || *v.p != '[') return -1;
    arr = v;
    int total = 0, shown = 0, first = 1;
    for (;;) {
        KlJsonCur elem;
        int r = kl_json_arr_next(&arr, &elem);
        if (r < 0) return -1;
        if (r == 0) break;
        total++;
        if (max <= 0 || shown < max) {
            if (print_entry(elem, history, &first) != 0) return -1;
            shown++;
        }
    }
    kl_json_ws(&arr);
    if (arr.p != arr.e) return -1;
    if (total == 0) {
        fputs(had_filter ? "(no matching memories)\n" : "(memory is empty)\n",
              stdout);
    } else if (max > 0 && total > shown) {
        printf("(%d of %d memories shown; raise limit)\n", shown, total);
    }
    return 0;
}

static int cmd_list(int argc, char **argv, int json) {
    const char *scope = NULL, *tag = NULL;
    int limit = 0, limit_set = 0, history = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--scope") || !strcmp(a, "-s")) {
            if (++i >= argc) { cli_err("list: --scope needs a value"); return 1; }
            scope = argv[i];
        } else if (!strcmp(a, "--tag") || !strcmp(a, "-t")) {
            if (++i >= argc) { cli_err("list: --tag needs a value"); return 1; }
            tag = argv[i];
        } else if (!strcmp(a, "--limit") || !strcmp(a, "-n")) {
            if (++i >= argc) { cli_err("list: --limit needs a value"); return 1; }
            if (parse_limit(argv[i], 1, 500, &limit, "list") != 0) return 1;
            limit_set = 1;
        } else if (!strcmp(a, "--history")) {
            history = 1;
        } else if (a[0] == '-') {
            cli_err("list: unknown option: %s", a);
            return 1;
        } else {
            cli_err("list: unexpected argument: %s", a);
            return 1;
        }
    }
    char *snap = NULL, *err = NULL;
    int erased = (scope && *scope) || (tag && *tag);
    if (agent_memory_export("", scope, tag, json && limit_set ? limit : 0,
                            &snap, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    if (json) {
        fputs(snap, stdout);
    } else if (print_snapshot_entries(snap, limit_set ? limit : 0, history,
                                      erased) != 0) {
        cli_err("internal error: malformed memory snapshot");
    }
    free(snap);
    return 0;
}

static int cmd_search(int argc, char **argv, int json) {
    const char *scope = NULL, *tag = NULL, *qflag = NULL;
    int limit = 10, history = 0;
    KlBuf words = {0};
    int nwords = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--scope") || !strcmp(a, "-s")) {
            if (++i >= argc) { cli_err("search: --scope needs a value"); kl_buf_free(&words); return 1; }
            scope = argv[i];
        } else if (!strcmp(a, "--tag") || !strcmp(a, "-t")) {
            if (++i >= argc) { cli_err("search: --tag needs a value"); kl_buf_free(&words); return 1; }
            tag = argv[i];
        } else if (!strcmp(a, "--query") || !strcmp(a, "-q")) {
            if (++i >= argc) { cli_err("search: --query needs a value"); kl_buf_free(&words); return 1; }
            qflag = argv[i];
        } else if (!strcmp(a, "--limit") || !strcmp(a, "-n")) {
            if (++i >= argc) { cli_err("search: --limit needs a value"); kl_buf_free(&words); return 1; }
            if (parse_limit(argv[i], 1, 50, &limit, "search") != 0) {
                kl_buf_free(&words);
                return 1;
            }
        } else if (!strcmp(a, "--history")) {
            history = 1;
        } else if (a[0] == '-' && a[1]) {
            cli_err("search: unknown option: %s", a);
            kl_buf_free(&words);
            return 1;
        } else {
            if (nwords++ && kl_buf_c(&words, ' ') != 0) {
                cli_err("out of memory");
                kl_buf_free(&words);
                return 1;
            }
            if (kl_buf_s(&words, a) != 0) {
                cli_err("out of memory");
                kl_buf_free(&words);
                return 1;
            }
        }
    }
    if (qflag && nwords > 0) {
        cli_err("search: give the query positionally or with --query, not both");
        kl_buf_free(&words);
        return 1;
    }
    const char *query = qflag ? qflag : (words.p ? words.p : "");
    char *tq = strdup(query);
    if (!tq) {
        cli_err("out of memory");
        kl_buf_free(&words);
        return 1;
    }
    char *trim = kl_trim(tq);
    if (!*trim) {
        cli_err("search needs a non-empty query (use `list` to show all)");
        free(tq);
        kl_buf_free(&words);
        return 1;
    }
    int rc = 0;
    if (json) {
        char *snap = NULL, *err = NULL;
        if (agent_memory_export(trim, scope, tag, limit, &snap, &err) != 0) {
            api_err(err);
            rc = 1;
        } else {
            fputs(snap, stdout);
        }
        free(err);
        free(snap);
    } else {
        char *msg = NULL, *err = NULL;
        if (agent_memory_recall(trim, scope, tag, limit, history, &msg, &err) != 0) {
            api_err(err);
            rc = 1;
        } else {
            print_message(msg);
        }
        free(err);
        free(msg);
    }
    free(tq);
    kl_buf_free(&words);
    return rc;
}

static int cmd_set(int argc, char **argv, int json) {
    const char *scope = NULL, *tags = NULL;
    const char *key = NULL, *content = NULL;
    int key_set = 0, content_set = 0, endopts = 0;
    long long ttl = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!endopts && !strcmp(a, "--")) { endopts = 1; continue; }
        if (!endopts && !strcmp(a, "--json")) json = 1;
        else if (!endopts && (!strcmp(a, "--scope") || !strcmp(a, "-s"))) {
            if (++i >= argc) { cli_err("set: --scope needs a value"); return 1; }
            scope = argv[i];
        } else if (!endopts && (!strcmp(a, "--tags") || !strcmp(a, "--tag") ||
                                !strcmp(a, "-t"))) {
            if (++i >= argc) { cli_err("set: --tags needs a value"); return 1; }
            tags = argv[i];
        } else if (!endopts && !strcmp(a, "--ttl")) {
            if (++i >= argc) { cli_err("set: --ttl needs a value"); return 1; }
            if (parse_ll(argv[i], &ttl) != 0) {
                cli_err("set: invalid --ttl: %s", argv[i]);
                return 1;
            }
        } else if (!endopts && !strcmp(a, "--key")) {
            if (++i >= argc) { cli_err("set: --key needs a value"); return 1; }
            if (key_set) { cli_err("set: KEY given twice"); return 1; }
            key = argv[i];
            key_set = 1;
        } else if (!endopts && (!strcmp(a, "--content") || !strcmp(a, "--text"))) {
            if (++i >= argc) { cli_err("set: --content needs a value"); return 1; }
            if (content_set) { cli_err("set: CONTENT given twice"); return 1; }
            content = argv[i];
            content_set = 1;
        } else if (!endopts && a[0] == '-' && a[1]) {
            cli_err("set: unknown option: %s", a);
            return 1;
        } else {
            if (!key_set) {
                key = a;
                key_set = 1;
            } else if (!content_set) {
                content = a;
                content_set = 1;
            } else {
                cli_err("set: unexpected argument: %s", a);
                return 1;
            }
        }
    }
    if (!key_set || !content_set) {
        cli_err("set needs KEY and CONTENT (CONTENT `-` reads stdin)");
        return 1;
    }
    char *stdin_content = NULL;
    int rc = 0;
    if (!strcmp(content, "-")) {
        size_t len = 0;
        if (read_limited(stdin, 4096, &stdin_content, &len,
                         "memory content is too long (limit 4096 bytes)") != 0)
            return 1;
        if (memchr(stdin_content, 0, len)) {
            cli_err("memory content contains a NUL byte");
            free(stdin_content);
            return 1;
        }
        content = stdin_content;
    }
    char *msg = NULL, *err = NULL;
    if (agent_memory_save(key, content, scope, tags, ttl, &msg, &err) != 0) {
        api_err(err);
        rc = 1;
    } else {
        if (json) {
            fputs("{\"ok\":true,\"message\":", stdout);
            json_string(stdout, msg);
            fputs("}\n", stdout);
        } else {
            print_message(msg);
        }
    }
    free(err);
    free(msg);
    free(stdin_content);
    return rc;
}

static int ask_yes(void) {
    if (!isatty(STDIN_FILENO)) return 0;
    fputs("confirm? [y/N] ", stderr);
    fflush(stderr);
    char line[32];
    if (!fgets(line, sizeof line, stdin)) return 0;
    for (char *p = line; *p; p++) *p = (char)tolower((unsigned char)*p);
    return line[0] == 'y' || !strncmp(line, "\xd0\xb4", 2);
}

static int cmd_forget(int argc, char **argv, int json) {
    const char *scope = NULL, *key = NULL;
    int key_set = 0, all = 0, yes = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--scope") || !strcmp(a, "-s")) {
            if (++i >= argc) { cli_err("forget: --scope needs a value"); return 1; }
            scope = argv[i];
        } else if (!strcmp(a, "--key") || !strcmp(a, "-k")) {
            if (++i >= argc) { cli_err("forget: --key needs a value"); return 1; }
            if (key_set) { cli_err("forget: KEY given twice"); return 1; }
            key = argv[i];
            key_set = 1;
        } else if (!strcmp(a, "--all")) {
            all = 1;
        } else if (!strcmp(a, "--yes") || !strcmp(a, "-y")) {
            yes = 1;
        } else if (a[0] == '-' && a[1]) {
            cli_err("forget: unknown option: %s", a);
            return 1;
        } else if (!key_set) {
            key = a;
            key_set = 1;
        } else {
            cli_err("forget: unexpected argument: %s", a);
            return 1;
        }
    }
    if (all && key_set) {
        cli_err("forget: --all does not take a KEY");
        return 1;
    }
    if (!all && !key_set) {
        cli_err("forget needs KEY (or --all)");
        return 1;
    }
    if (all && !yes) {
        if (!ask_yes()) {
            cli_err("refusing to forget all memories without --yes");
            return 1;
        }
    }
    char *msg = NULL, *err = NULL;
    int rc = 0;
    if (agent_memory_forget(key, scope, all, &msg, &err) != 0) {
        api_err(err);
        rc = 1;
    } else {
        if (json) {
            fputs("{\"ok\":true,\"message\":", stdout);
            json_string(stdout, msg);
            fputs("}\n", stdout);
        } else {
            print_message(msg);
        }
    }
    free(err);
    free(msg);
    return rc;
}

static int cmd_export(int argc, char **argv) {
    const char *query = NULL, *scope = NULL, *tag = NULL, *out = NULL;
    int json = 0, limit = 0, limit_set = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--query") || !strcmp(a, "-q")) {
            if (++i >= argc) { cli_err("export: --query needs a value"); return 1; }
            query = argv[i];
        } else if (!strcmp(a, "--scope") || !strcmp(a, "-s")) {
            if (++i >= argc) { cli_err("export: --scope needs a value"); return 1; }
            scope = argv[i];
        } else if (!strcmp(a, "--tag") || !strcmp(a, "-t")) {
            if (++i >= argc) { cli_err("export: --tag needs a value"); return 1; }
            tag = argv[i];
        } else if (!strcmp(a, "--limit") || !strcmp(a, "-n")) {
            if (++i >= argc) { cli_err("export: --limit needs a value"); return 1; }
            if (parse_limit(argv[i], 1, 500, &limit, "export") != 0) return 1;
            limit_set = 1;
        } else if (!strcmp(a, "--output") || !strcmp(a, "-o")) {
            if (++i >= argc) { cli_err("export: --output needs a value"); return 1; }
            out = argv[i];
        } else if (a[0] == '-') {
            cli_err("export: unknown option: %s", a);
            return 1;
        } else {
            cli_err("export: unexpected argument: %s", a);
            return 1;
        }
    }
    char *snap = NULL, *err = NULL;
    if (agent_memory_export(query, scope, tag, limit_set ? limit : 0,
                            &snap, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    int rc = 0;
    if (!out || !strcmp(out, "-")) {
        fputs(snap, stdout);
    } else {
        size_t len = strlen(snap);
        if (write_atomic(out, snap, len) != 0) {
            rc = 1;
        } else if (json) {
            fputs("{\"ok\":true,\"output\":", stdout);
            json_string(stdout, out);
            printf(",\"bytes\":%zu}\n", len);
        } else {
            printf("exported memory to %s\n", out);
        }
    }
    free(snap);
    return rc;
}

static int cmd_import(int argc, char **argv, int json) {
    const char *path = NULL;
    int replace = 0, yes = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--replace")) replace = 1;
        else if (!strcmp(a, "--yes") || !strcmp(a, "-y")) yes = 1;
        else if (a[0] == '-' && a[1] && strcmp(a, "-")) {
            cli_err("import: unknown option: %s", a);
            return 1;
        } else if (!path) {
            path = a;
        } else {
            cli_err("import: unexpected argument: %s", a);
            return 1;
        }
    }
    if (!path) {
        cli_err("import needs a FILE (`-` reads stdin)");
        return 1;
    }
    FILE *f = stdin;
    if (strcmp(path, "-")) {
        f = fopen(path, "rb");
        if (!f) {
            cli_err("cannot open %s: %s", path, strerror(errno));
            return 1;
        }
    }
    char *data = NULL;
    size_t len = 0;
    int r = read_limited(f, AGENT_MEMORY_IMPORT_MAX, &data, &len,
                         "memory snapshot is too large (limit 4 MiB)");
    if (f != stdin) {
        if (fclose(f) != 0 && r == 0) {
            cli_err("cannot close %s: %s", path, strerror(errno));
            free(data);
            return 1;
        }
    }
    if (r != 0) return 1;
    if (replace && !yes) {
        if (strcmp(path, "-") && isatty(STDIN_FILENO)) {
            fputs("replace the entire memory store? [y/N] ", stderr);
            fflush(stderr);
            char line[32];
            int ok = 0;
            if (fgets(line, sizeof line, stdin)) {
                for (char *p = line; *p; p++)
                    *p = (char)tolower((unsigned char)*p);
                ok = line[0] == 'y' || !strncmp(line, "\xd0\xb4", 2);
            }
            if (!ok) yes = 0;
            else yes = 1;
        }
    }
    if (replace && !yes) {
        cli_err("refusing to replace the memory store without --yes");
        free(data);
        return 1;
    }
    AgentMemoryImportStats stats;
    char *msg = NULL, *err = NULL;
    int rc = 0;
    if (agent_memory_import(data, len, replace, &stats, &msg, &err) != 0) {
        api_err(err);
        rc = 1;
    } else {
        if (json) {
            printf("{\"ok\":true,\"replace\":%s,\"entries\":%d,\"added\":%d,"
                   "\"updated\":%d,\"unchanged\":%d,\"expired\":%d,"
                   "\"message\":",
                   replace ? "true" : "false", stats.entries, stats.added,
                   stats.updated, stats.unchanged, stats.expired);
            json_string(stdout, msg);
            fputs("}\n", stdout);
        } else {
            print_message(msg);
        }
    }
    free(err);
    free(msg);
    free(data);
    return rc;
}

static int cmd_path(int argc, char **argv, int json) {
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else {
            cli_err("path: unexpected argument: %s", argv[i]);
            return 1;
        }
    }
    char *path = NULL, *err = NULL;
    if (agent_memory_path(&path, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    if (json) {
        fputs("{\"path\":", stdout);
        json_string(stdout, path);
        fputs("}\n", stdout);
    } else {
        printf("%s\n", path);
    }
    free(path);
    return 0;
}

static int cmd_suggest(int argc, char **argv, int json) {
    const char *scope = NULL, *tags = NULL;
    KlBuf text = {0};
    int got = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--scope") || !strcmp(a, "-s")) {
            if (++i >= argc) { cli_err("suggest: --scope needs a value"); kl_buf_free(&text); return 1; }
            scope = argv[i];
        } else if (!strcmp(a, "--tags") || !strcmp(a, "--tag") || !strcmp(a, "-t")) {
            if (++i >= argc) { cli_err("suggest: --tags needs a value"); kl_buf_free(&text); return 1; }
            tags = argv[i];
        } else if (!strcmp(a, "--text") || !strcmp(a, "--query") || !strcmp(a, "-q")) {
            if (++i >= argc) { cli_err("suggest: --text needs a value"); kl_buf_free(&text); return 1; }
            if (got++ && kl_buf_c(&text, ' ') != 0) { cli_err("out of memory"); kl_buf_free(&text); return 1; }
            if (kl_buf_s(&text, argv[i]) != 0) { cli_err("out of memory"); kl_buf_free(&text); return 1; }
        } else if (!strcmp(a, "-")) {
            char *data = NULL; size_t len = 0;
            if (got++ && kl_buf_c(&text, ' ') != 0) { cli_err("out of memory"); kl_buf_free(&text); return 1; }
            if (read_limited(stdin, 65536, &data, &len,
                             "suggest: text is too long (limit 65536 bytes)") != 0) {
                kl_buf_free(&text);
                return 1;
            }
            if (memchr(data, 0, len)) {
                cli_err("suggest: text contains a NUL byte");
                free(data); kl_buf_free(&text); return 1;
            }
            if (len && kl_buf_add(&text, data, len) != 0) {
                cli_err("out of memory"); free(data); kl_buf_free(&text); return 1;
            }
            free(data);
        } else if (a[0] == '-' && a[1]) {
            cli_err("suggest: unknown option: %s", a);
            kl_buf_free(&text);
            return 1;
        } else {
            if (got++ && kl_buf_c(&text, ' ') != 0) { cli_err("out of memory"); kl_buf_free(&text); return 1; }
            if (kl_buf_s(&text, a) != 0) { cli_err("out of memory"); kl_buf_free(&text); return 1; }
        }
    }
    if (!got || !text.p || !*text.p) {
        cli_err("suggest needs TEXT (or `-` to read stdin)");
        kl_buf_free(&text);
        return 1;
    }
    AgentMemoryCandidate *cands = NULL;
    int n = 0, rc = 0;
    char *err = NULL;
    if (agent_memory_extract(text.p, scope, tags, &cands, &n, &err) != 0) {
        api_err(err);
        rc = 1;
    } else if (json) {
        fputs("{\"format\":\"kepler-memory-suggest\",\"version\":1,"
              "\"candidates\":[", stdout);
        for (int i = 0; i < n; i++) {
            AgentMemoryCandidate *c = &cands[i];
            if (i) fputc(',', stdout);
            fputs("{\"key\":", stdout); json_string(stdout, c->key);
            fputs(",\"content\":", stdout); json_string(stdout, c->content);
            fputs(",\"scope\":", stdout); json_string(stdout, c->scope);
            fputs(",\"tags\":", stdout); json_string(stdout, c->tags);
            fputs(",\"source\":", stdout); json_string(stdout, c->source);
            fputc('}', stdout);
        }
        fputs("]}\n", stdout);
    } else if (n == 0) {
        puts("no memory candidates");
    } else {
        for (int i = 0; i < n; i++) {
            AgentMemoryCandidate *c = &cands[i];
            printf("- %s: %s (scope %s; tags %s; source %s)\n",
                   c->key, c->content, c->scope, c->tags, c->source);
        }
    }
    free(err);
    agent_memory_candidates_free(cands, n);
    kl_buf_free(&text);
    return rc;
}

static void usage(FILE *f) {
    fputs(
        "usage: kepler memory <command> [options]\n"
        "  list [--scope S] [--tag T] [--limit N] [--history] [--json]\n"
        "  search QUERY [--scope S] [--tag T] [--limit N] [--history] [--json]\n"
        "  suggest TEXT [--scope S] [--tags T] [--json]     TEXT `-` reads stdin\n"
        "  set KEY CONTENT [--scope S] [--tags T] [--ttl N] [--json]\n"
        "  set KEY - [--scope S] [--tags T] [--ttl N]       read CONTENT from stdin\n"
        "  forget KEY [--scope S] [--json]\n"
        "  forget --all [--scope S] --yes [--json]\n"
        "  export [--query Q] [--scope S] [--tag T] [--limit N] [-o FILE] [--json]\n"
        "  import FILE [--replace --yes] [--json]          FILE `-` reads stdin\n"
        "  path [--json]\n"
        "  help\n"
        "\n"
        "The memory store is local JSONL (default ~/.local/share/kepler/memory/,\n"
        "override KEPLER_MEMORY_DIR). `suggest` only proposes candidates from\n"
        "dialogue text and never writes; `export -o` writes atomically; `import`\n"
        "merges unless --replace is given, and --replace/`forget --all` require\n"
        "confirmation or --yes. See docs/kepler-cli.md for the snapshot format.\n",
        f);
}

int memory_cmd(int argc, char **argv, int json) {
    if (argc <= 0) return cmd_list(0, NULL, json);
    if (!strcmp(argv[0], "--json")) return memory_cmd(argc - 1, argv + 1, 1);
    const char *sub = argv[0];
    if (!strcmp(sub, "list") || !strcmp(sub, "ls"))
        return cmd_list(argc - 1, argv + 1, json);
    if (!strcmp(sub, "search") || !strcmp(sub, "recall") ||
        !strcmp(sub, "find"))
        return cmd_search(argc - 1, argv + 1, json);
    if (!strcmp(sub, "suggest") || !strcmp(sub, "extract"))
        return cmd_suggest(argc - 1, argv + 1, json);
    if (!strcmp(sub, "set") || !strcmp(sub, "save") ||
        !strcmp(sub, "edit"))
        return cmd_set(argc - 1, argv + 1, json);
    if (!strcmp(sub, "forget") || !strcmp(sub, "rm") ||
        !strcmp(sub, "delete"))
        return cmd_forget(argc - 1, argv + 1, json);
    if (!strcmp(sub, "export") || !strcmp(sub, "dump"))
        return cmd_export(argc - 1, argv + 1);
    if (!strcmp(sub, "import") || !strcmp(sub, "load"))
        return cmd_import(argc - 1, argv + 1, json);
    if (!strcmp(sub, "path") || !strcmp(sub, "where"))
        return cmd_path(argc - 1, argv + 1, json);
    if (!strcmp(sub, "help") || !strcmp(sub, "-h") || !strcmp(sub, "--help")) {
        usage(stdout);
        return 0;
    }
    cli_err("unknown command: %s", sub);
    usage(stderr);
    return 1;
}
