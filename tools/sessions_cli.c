// sessions_cli.c — list/export/delete saved chat journals from the manager.
#define _POSIX_C_SOURCE 200809L

#include "sessions_cli.h"
#include "session_log.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int journal_dir(char *out, size_t cap) {
    return slog_default_dir(out, cap);
}

// Copy one line into a small label. Never split a UTF-8 sequence: back off to
// the leading byte and mark the cut with "...".
static void make_title(char *dst, size_t cap, const char *src) {
    if (!cap) return;
    if (!src) src = "";
    while (*src == ' ' || *src == '\t' || *src == '\n' || *src == '\r') src++;
    size_t n = 0, limit = cap > 4 ? cap - 4 : cap;
    while (src[n] && src[n] != '\n' && src[n] != '\r' && n < limit) {
        dst[n] = src[n];
        n++;
    }
    if (src[n] && src[n] != '\n' && src[n] != '\r') {
        while (n > 0 && ((unsigned char)src[n] & 0xC0) == 0x80) n--;
        memcpy(dst + n, "...", 3);
        dst[n + 3] = 0;
        return;
    }
    dst[n] = 0;
}

static int row_cmp(const void *a, const void *b) {
    const SessionRow *x = a, *y = b;
    if (x->mtime != y->mtime) return x->mtime < y->mtime ? 1 : -1;
    return strcmp(y->path, x->path);
}

int sessions_scan(SessionRow **out) {
    *out = NULL;
    char dir[PATH_MAX];
    if (journal_dir(dir, sizeof dir) != 0) return 0;
    DIR *d = opendir(dir);
    if (!d) return 0;

    SessionRow *v = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        size_t l = strlen(e->d_name);
        if (l < 7 || strcmp(e->d_name + l - 6, ".jsonl") != 0) continue;
        char path[PATH_MAX];
        if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >=
            (int)sizeof path) continue;
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        int msgs = 0;
        char *first = NULL;
        if (slog_peek(path, &msgs, &first) != 0 || msgs <= 0) {
            free(first);
            continue;
        }
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            SessionRow *p = realloc(v, sizeof *p * (size_t)nc);
            if (!p) { free(first); break; }
            v = p;
            cap = nc;
        }
        SessionRow *r = &v[n];
        memset(r, 0, sizeof *r);
        snprintf(r->path, sizeof r->path, "%s", path);
        snprintf(r->id, sizeof r->id, "%s", e->d_name);
        size_t il = strlen(r->id);
        if (il > 6) r->id[il - 6] = 0;
        r->mtime = st.st_mtime;
        r->msgs = msgs;
        make_title(r->title, sizeof r->title, first);
        free(first);

        char kv[PATH_MAX + 4];
        struct stat ks;
        if (snprintf(kv, sizeof kv, "%s.kv", path) < (int)sizeof kv &&
            stat(kv, &ks) == 0 && S_ISREG(ks.st_mode) && ks.st_size > 0)
            r->snap_mb = (long)((ks.st_size + 1048575) / 1048576);

        SlogMeta m;
        if (slog_meta_read(path, &m) == 0) {
            snprintf(r->model, sizeof r->model, "%s", m.model);
            r->ctx = m.ctx;
        } else {
            r->ctx = -1;
        }
        n++;
    }
    closedir(d);
    if (n > 1) qsort(v, (size_t)n, sizeof *v, row_cmp);
    *out = v;
    return n;
}

// Full path for an ID, a path, or the newest session when `arg` is empty.
static int resolve_session(const char *arg, char *out, size_t cap) {
    if (arg && *arg && access(arg, R_OK) == 0) {
        snprintf(out, cap, "%s", arg);
        return 0;
    }
    char dir[PATH_MAX];
    if (journal_dir(dir, sizeof dir) == 0 && arg && *arg) {
        if (snprintf(out, cap, "%s/%s", dir, arg) < (int)cap &&
            access(out, R_OK) == 0) return 0;
        if (!strstr(arg, ".jsonl") &&
            snprintf(out, cap, "%s/%s.jsonl", dir, arg) < (int)cap &&
            access(out, R_OK) == 0) return 0;
    }
    if (!arg || !*arg) {
        SessionRow *v = NULL;
        int n = sessions_scan(&v);
        if (n > 0) snprintf(out, cap, "%s", v[0].path);
        free(v);
        return n > 0 ? 0 : -1;
    }
    return -1;
}

typedef struct {
    FILE *f;
    int first;
} ExportCtx;

static int export_visit(void *vp, const char *role, const char *text) {
    ExportCtx *e = vp;
    if (!e->first) fputc(',', e->f);
    e->first = 0;
    fputs("{\"role\":\"", e->f);
    slog_json_escape(e->f, role ? role : "");
    fputs("\",\"content\":\"", e->f);
    slog_json_escape(e->f, text ? text : "");
    fputs("\"}", e->f);
    return 0;
}

int sessions_export(const char *arg, const char *out_path) {
    char path[PATH_MAX];
    if (resolve_session(arg, path, sizeof path) != 0) {
        fprintf(stderr, "sessions: no such session: %s\n", arg ? arg : "(latest)");
        return -1;
    }
    SessionLog *l = slog_open_path(path);
    if (!l) {
        fprintf(stderr, "sessions: cannot open %s\n", path);
        return -1;
    }
    FILE *f = stdout;
    if (out_path && *out_path) {
        f = fopen(out_path, "w");
        if (!f) {
            perror(out_path);
            slog_close(l);
            return -1;
        }
    }
    SlogMeta m;
    int have_meta = slog_meta_read(path, &m) == 0 && m.ctx >= 0;
    fputs("{\"version\":\"", f);
    slog_json_escape(f, have_meta ? m.version : "");
    fputs("\",\"model\":\"", f);
    slog_json_escape(f, have_meta ? m.model : "");
    fprintf(f, "\",\"ctx\":%d,\"messages\":[", have_meta ? m.ctx : 0);
    ExportCtx e = { f, 1 };
    slog_each(l, 0, -1, export_visit, &e);
    fputs("]}\n", f);
    if (f != stdout && fclose(f) != 0) perror(out_path);
    slog_close(l);
    return 0;
}

int sessions_delete(const char *arg) {
    char path[PATH_MAX];
    if (resolve_session(arg, path, sizeof path) != 0) {
        fprintf(stderr, "sessions: no such session: %s\n", arg ? arg : "");
        return -1;
    }
    if (unlink(path) != 0) {
        perror(path);
        return -1;
    }
    static const char *const ext[] = { ".kv", ".meta" };
    for (size_t i = 0; i < sizeof ext / sizeof ext[0]; i++) {
        char side[PATH_MAX];
        if (snprintf(side, sizeof side, "%s%s", path, ext[i]) < (int)sizeof side)
            unlink(side);
    }
    return 0;
}

static void print_table(const SessionRow *v, int n) {
    if (n <= 0) {
        printf("no saved sessions\n");
        return;
    }
    printf("%-40s %5s %6s %6s  %-16s  %s\n",
           "SESSION", "MSGS", "CTX", "SNAP", "UPDATED", "TITLE");
    for (int i = 0; i < n; i++) {
        char when[32] = "";
        struct tm tm;
        localtime_r(&v[i].mtime, &tm);
        strftime(when, sizeof when, "%Y-%m-%d %H:%M", &tm);
        char ctx[16] = "-";
        if (v[i].ctx > 0) snprintf(ctx, sizeof ctx, "%d", v[i].ctx);
        char snap[16] = "-";
        if (v[i].snap_mb > 0) snprintf(snap, sizeof snap, "%ldM", v[i].snap_mb);
        printf("%-40s %5d %6s %6s  %-16s  %s\n",
               v[i].id, v[i].msgs, ctx, snap, when, v[i].title);
    }
}

static void print_json(const SessionRow *v, int n) {
    fputc('[', stdout);
    for (int i = 0; i < n; i++) {
        if (i) fputc(',', stdout);
        fputs("{\"id\":\"", stdout);
        slog_json_escape(stdout, v[i].id);
        fputs("\",\"title\":\"", stdout);
        slog_json_escape(stdout, v[i].title);
        fputs("\",\"model\":\"", stdout);
        slog_json_escape(stdout, v[i].model);
        printf("\",\"ctx\":%d,\"messages\":%d,\"snapshot_mb\":%ld,"
               "\"updated\":%ld,\"path\":\"",
               v[i].ctx, v[i].msgs, v[i].snap_mb, (long)v[i].mtime);
        slog_json_escape(stdout, v[i].path);
        fputs("\"}", stdout);
    }
    fputs("]\n", stdout);
}

static int cmd_list(int argc, char **argv, int json) {
    int max = 0;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else if ((!strcmp(argv[i], "-n") || !strcmp(argv[i], "--max-count")) &&
                 i + 1 < argc) max = atoi(argv[++i]);
        else {
            fprintf(stderr, "sessions: unknown list argument: %s\n", argv[i]);
            return 1;
        }
    }
    SessionRow *v = NULL;
    int n = sessions_scan(&v);
    if (max > 0 && n > max) n = max;
    if (json) print_json(v, n);
    else print_table(v, n);
    free(v);
    return 0;
}

static int cmd_export(int argc, char **argv) {
    const char *arg = NULL, *out = NULL;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "-o") || !strcmp(argv[i], "--output")) {
            if (i + 1 < argc) out = argv[++i];
        } else if (!strcmp(argv[i], "--json")) {
            // export is JSON by definition
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "sessions: unknown export argument: %s\n", argv[i]);
            return 1;
        } else {
            arg = argv[i];
        }
    }
    return sessions_export(arg, out) == 0 ? 0 : 1;
}

static int ask_yes(void) {
    if (!isatty(STDIN_FILENO)) return 0;
    fputs("delete this session? [y/N] ", stderr);
    fflush(stderr);
    char line[32];
    if (!fgets(line, sizeof line, stdin)) return 0;
    for (char *p = line; *p; p++) *p = (char)tolower((unsigned char)*p);
    return line[0] == 'y' || line[0] == 'd' || !strcmp(line, "н\n");
}

static int cmd_delete(int argc, char **argv, int json) {
    const char *arg = NULL;
    int yes = 0;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--yes") || !strcmp(argv[i], "-y")) yes = 1;
        else if (!strcmp(argv[i], "--json")) json = 1;
        else if (argv[i][0] == '-') {
            fprintf(stderr, "sessions: unknown delete argument: %s\n", argv[i]);
            return 1;
        } else arg = argv[i];
    }
    if (!arg) {
        fprintf(stderr, "sessions: delete needs a session ID\n");
        return 1;
    }
    char path[PATH_MAX];
    if (resolve_session(arg, path, sizeof path) != 0) {
        fprintf(stderr, "sessions: no such session: %s\n", arg);
        return 1;
    }
    if (!yes && !ask_yes()) {
        fprintf(stderr, "sessions: not deleted (pass --yes)\n");
        return 1;
    }
    if (sessions_delete(path) != 0) return 1;
    if (json) {
        fputs("{\"deleted\":\"", stdout);
        slog_json_escape(stdout, path);
        fputs("\"}\n", stdout);
    } else {
        printf("deleted %s\n", path);
    }
    return 0;
}

static void usage(void) {
    fprintf(stderr,
        "usage: kepler sessions <command> [options]\n"
        "  list [-n N] [--json]      saved sessions, newest first\n"
        "  export [ID|PATH] [-o F]   write a session as JSON\n"
        "  delete ID|PATH [--yes]    remove the journal, snapshot and meta\n");
}

int sessions_cmd(int argc, char **argv, int json) {
    if (argc <= 0) return cmd_list(0, NULL, json);
    const char *sub = argv[0];
    if (!strcmp(sub, "list") || !strcmp(sub, "ls"))
        return cmd_list(argc - 1, argv + 1, json);
    if (!strcmp(sub, "export") || !strcmp(sub, "save"))
        return cmd_export(argc - 1, argv + 1);
    if (!strcmp(sub, "delete") || !strcmp(sub, "rm"))
        return cmd_delete(argc - 1, argv + 1, json);
    if (!strcmp(sub, "help") || !strcmp(sub, "-h") || !strcmp(sub, "--help")) {
        usage();
        return 0;
    }
    fprintf(stderr, "sessions: unknown command: %s\n", sub);
    usage();
    return 1;
}
