// agent_search.c — native recursive path search for the local agent.
//
// Walks the tree with opendir(3)/lstat(2), never following symlinked
// directories, and matches a case-insensitive substring against the path
// relative to the search root (ASCII and Cyrillic are folded). Work is
// bounded so a query from $HOME or / stays fast and deterministic: sorted
// results, depth 16, 50000 visited entries, 2000 recorded matches.
#include "agent_tools_internal.h"
#include "kl_util.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define FIND_MAX_DEPTH    16
#define FIND_MAX_VISITED  50000
#define FIND_MAX_MATCHES  2000
#define FIND_MAX_OUT      (64 * 1024)

typedef struct {
    const char *root;
    char *query_folded;
    char **matches;
    int nmatches, capmatches;
    long visited, skipped;
    int hit_match_cap, hit_visit_cap;
} FindCtx;

// Copy s lowercasing ASCII and Cyrillic (А-Я, Ё and Ѐ-Џ) so queries match
// regardless of case in both languages. Other bytes pass through unchanged.
static char *fold_utf8_dup(const char *s) {
    size_t n = strlen(s);
    char *out = malloc(n + 1);
    if (!out) return NULL;
    const unsigned char *p = (const unsigned char *)s;
    size_t o = 0;
    while (*p) {
        unsigned char c = *p;
        if (c < 0x80) {
            out[o++] = (char)tolower(c);
            p++;
            continue;
        }
        if (c == 0xd0 && p[1] >= 0x80 && p[1] <= 0xbf) {
            unsigned cp = 0x400u + (unsigned)(p[1] - 0x80);
            if (cp == 0x401u) cp = 0x451u;
            else if (cp >= 0x410u && cp <= 0x42fu) cp += 0x20;
            else if (cp >= 0x400u && cp <= 0x40fu) cp += 0x50;
            if (cp >= 0x80u) {
                out[o++] = (char)(0xc0u | (cp >> 6));
                out[o++] = (char)(0x80u | (cp & 0x3fu));
            } else {
                out[o++] = (char)cp;
            }
            p += 2;
            continue;
        }
        out[o++] = (char)c;
        p++;
    }
    out[o] = 0;
    return out;
}

static int find_add(FindCtx *cx, const char *rel, int isdir) {
    if (cx->nmatches >= FIND_MAX_MATCHES) {
        cx->hit_match_cap = 1;
        return 0;
    }
    size_t len = strlen(rel);
    char *s = malloc(len + 2);
    if (!s) return -1;
    memcpy(s, rel, len);
    if (isdir) s[len++] = '/';
    s[len] = 0;
    if (cx->nmatches == cx->capmatches) {
        int nc = cx->capmatches ? cx->capmatches * 2 : 32;
        char **na = realloc(cx->matches, sizeof(char *) * (size_t)nc);
        if (!na) { free(s); return -1; }
        cx->matches = na;
        cx->capmatches = nc;
    }
    cx->matches[cx->nmatches++] = s;
    return 0;
}

static int skip_pseudo_top(const FindCtx *cx, int depth, const char *name) {
    if (depth != 0 || strcmp(cx->root, "/") != 0) return 0;
    return !strcmp(name, "proc") || !strcmp(name, "sys") ||
           !strcmp(name, "dev") || !strcmp(name, "run");
}

static void find_walk(FindCtx *cx, const char *abs, const char *rel, int depth) {
    if (cx->hit_match_cap || cx->hit_visit_cap) return;
    DIR *d = opendir(abs);
    if (!d) {
        cx->skipped++;
        return;
    }
    struct dirent *de;
    while ((de = readdir(d))) {
        if (cx->hit_match_cap || cx->hit_visit_cap) break;
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        if (skip_pseudo_top(cx, depth, de->d_name)) continue;
        if (cx->visited >= FIND_MAX_VISITED) {
            cx->hit_visit_cap = 1;
            break;
        }
        cx->visited++;
        char child_abs[PATH_MAX];
        int alen;
        if (abs[0] == '/' && abs[1] == 0)
            alen = snprintf(child_abs, sizeof child_abs, "/%s", de->d_name);
        else
            alen = snprintf(child_abs, sizeof child_abs, "%s/%s", abs, de->d_name);
        if (alen < 0 || alen >= (int)sizeof child_abs) continue;
        char *child_rel = NULL;
        if (!rel || !*rel) {
            child_rel = strdup(de->d_name);
        } else {
            size_t rl = strlen(rel), nl = strlen(de->d_name);
            child_rel = malloc(rl + 1 + nl + 1);
            if (child_rel) {
                memcpy(child_rel, rel, rl);
                child_rel[rl] = '/';
                memcpy(child_rel + rl + 1, de->d_name, nl + 1);
            }
        }
        if (!child_rel) continue;
        struct stat st;
        if (lstat(child_abs, &st) != 0) { free(child_rel); continue; }
        int isdir = S_ISDIR(st.st_mode);
        char *folded = fold_utf8_dup(child_rel);
        if (folded && strstr(folded, cx->query_folded)) {
            int rc = find_add(cx, child_rel, isdir);
            if (rc != 0) { free(folded); free(child_rel); break; }
            if (cx->hit_match_cap) { free(folded); free(child_rel); break; }
        }
        free(folded);
        if (isdir && depth + 1 < FIND_MAX_DEPTH)
            find_walk(cx, child_abs, child_rel, depth + 1);
        free(child_rel);
    }
    closedir(d);
}

static int out_add(char **buf, size_t *len, size_t *cap, const char *s) {
    size_t n = strlen(s);
    if (*len + n + 1 > *cap) {
        size_t nc = *cap ? *cap : 1024;
        while (nc < *len + n + 1) nc *= 2;
        char *np = realloc(*buf, nc);
        if (!np) return -1;
        *buf = np;
        *cap = nc;
    }
    memcpy(*buf + *len, s, n);
    *len += n;
    (*buf)[*len] = 0;
    return 0;
}

static int cmp_path(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

int agent_find_files(const char *path, const char *query, int limit,
                     char **out) {
    if (out) *out = NULL;
    if (!out) return -1;
    if (!path || !*path) path = ".";
    if (!query || !*query) {
        *out = strdup("ERROR: find_files needs a non-empty \"query\".");
        return -1;
    }
    if (limit <= 0) limit = 20;
    if (limit > 200) limit = 200;
    struct stat st;
    if (stat(path, &st) != 0) {
        *out = kl_asprintf("ERROR: cannot open directory %s: %s", path,
                           strerror(errno));
        return -1;
    }
    if (!S_ISDIR(st.st_mode)) {
        *out = kl_asprintf("ERROR: %s is not a directory", path);
        return -1;
    }
    FindCtx cx;
    memset(&cx, 0, sizeof cx);
    cx.root = path;
    cx.query_folded = fold_utf8_dup(query);
    if (!cx.query_folded) {
        *out = strdup("ERROR: out of memory");
        return -1;
    }
    find_walk(&cx, path, "", 0);
    if (cx.nmatches > 1)
        qsort(cx.matches, (size_t)cx.nmatches, sizeof(char *), cmp_path);

    char *buf = NULL;
    size_t blen = 0, bcap = 0;
    char line[PATH_MAX + 512];
    if (cx.nmatches == 0)
        snprintf(line, sizeof line, "No paths matching \"%s\" under %s.",
                 query, path);
    else
        snprintf(line, sizeof line, "find: %d matches for \"%s\" under %s",
                 cx.nmatches, query, path);
    out_add(&buf, &blen, &bcap, line);
    out_add(&buf, &blen, &bcap, "\n");

    int shown = cx.nmatches < limit ? cx.nmatches : limit;
    int cut = 0;
    for (int i = 0; i < shown; i++) {
        size_t ml = strlen(cx.matches[i]);
        if (blen + ml + 2 > FIND_MAX_OUT) {
            cut = 1;
            break;
        }
        out_add(&buf, &blen, &bcap, cx.matches[i]);
        out_add(&buf, &blen, &bcap, "\n");
    }
    if (cut || shown < cx.nmatches || cx.hit_match_cap)
        out_add(&buf, &blen, &bcap, "[truncated]\n");
    if (cx.hit_visit_cap) {
        snprintf(line, sizeof line, "[search stopped after %ld entries]\n",
                 cx.visited);
        out_add(&buf, &blen, &bcap, line);
    }
    if (cx.skipped > 0) {
        snprintf(line, sizeof line, "[skipped %ld unreadable directories]\n",
                 cx.skipped);
        out_add(&buf, &blen, &bcap, line);
    }
    for (int i = 0; i < cx.nmatches; i++) free(cx.matches[i]);
    free(cx.matches);
    free(cx.query_folded);
    if (!buf) {
        *out = strdup("ERROR: out of memory");
        return -1;
    }
    while (blen && buf[blen - 1] == '\n') buf[--blen] = 0;
    *out = buf;
    return 0;
}
