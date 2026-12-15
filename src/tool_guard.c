// tool_guard.c — see tool_guard.h.
#include "tool_guard.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *sig;        // name + '\x1f' + args
    char *res;        // last result, owned
    int   requests;   // times the model asked for this exact call
    int   runs;       // times it was actually executed
    int   ok;         // last execution succeeded
    int   blocked;    // denied/refused: replay the result without prompting
} Entry;

struct ToolGuard { Entry *v; int n, cap; };

static const char NOTE_REUSE[] =
    "\n[agent guard: this exact call and arguments already ran; the result "
    "above is still current. Do not repeat it. Use that result, take a "
    "different step, or answer the user.]\n";

static const char NOTE_DENIED[] =
    "\n[agent guard: this exact call was denied or refused; do not repeat it. "
    "Ask the user, use another tool, or answer with what you have.]\n";

static const char NOTE_STOP[] =
    "\n[agent guard: the same tool call was repeated with no progress; this "
    "turn is stopped. Do not repeat it; summarize what you have or ask the "
    "user.]\n";

static char *mk_sig(const char *name, const char *args) {
    if (!name) name = "";
    if (!args) args = "";
    size_t n = strlen(name) + strlen(args) + 2;
    char *s = malloc(n);
    if (s) snprintf(s, n, "%s\x1f%s", name, args);
    return s;
}

static int find(const ToolGuard *g, const char *sig) {
    for (int i = 0; i < g->n; i++)
        if (!strcmp(g->v[i].sig, sig)) return i;
    return -1;
}

static int add(ToolGuard *g, const char *sig, const char *res,
               int ok, int requests, int runs) {
    if (g->n == g->cap) {
        int nc = g->cap ? g->cap * 2 : 8;
        Entry *p = realloc(g->v, sizeof *p * (size_t)nc);
        if (!p) return -1;
        g->v = p;
        g->cap = nc;
    }
    Entry *e = &g->v[g->n];
    memset(e, 0, sizeof *e);
    e->sig = strdup(sig ? sig : "");
    e->res = res ? strdup(res) : NULL;
    if (!e->sig || (res && !e->res)) {
        free(e->sig);
        free(e->res);
        return -1;
    }
    e->ok = ok;
    e->requests = requests;
    e->runs = runs;
    g->n++;
    return 0;
}

ToolGuard *tool_guard_new(void) {
    return calloc(1, sizeof(ToolGuard));
}

void tool_guard_reset(ToolGuard *g) {
    if (!g) return;
    for (int i = 0; i < g->n; i++) {
        free(g->v[i].sig);
        free(g->v[i].res);
    }
    g->n = 0;
}

void tool_guard_invalidate(ToolGuard *g) { tool_guard_reset(g); }

void tool_guard_free(ToolGuard *g) {
    if (!g) return;
    tool_guard_reset(g);
    free(g->v);
    free(g);
}

static ToolGuardAction answer(char **note, const char *text, ToolGuardAction a) {
    if (note) *note = strdup(text);
    return a;
}

ToolGuardAction tool_guard_begin(ToolGuard *g, const char *name, const char *args,
                                 const char **cached, int *cached_ok, char **note) {
    if (cached) *cached = NULL;
    if (cached_ok) *cached_ok = 0;
    if (note) *note = NULL;
    if (!g) return TOOL_GUARD_RUN;

    char *sig = mk_sig(name, args);
    if (!sig) return TOOL_GUARD_RUN;
    int i = find(g, sig);
    if (i < 0) {
        if (add(g, sig, NULL, 0, 1, 0) < 0) { free(sig); return TOOL_GUARD_RUN; }
        free(sig);
        return TOOL_GUARD_RUN;
    }
    free(sig);
    Entry *e = &g->v[i];
    e->requests++;

    if (e->blocked) {
        if (cached) *cached = e->res;
        if (cached_ok) *cached_ok = 0;
        if (e->requests >= 3) return answer(note, NOTE_STOP, TOOL_GUARD_STOP);
        return answer(note, NOTE_DENIED, TOOL_GUARD_REUSE);
    }
    if (e->ok) {
        if (cached) *cached = e->res;
        if (cached_ok) *cached_ok = 1;
        if (e->requests >= 3) return answer(note, NOTE_STOP, TOOL_GUARD_STOP);
        return answer(note, NOTE_REUSE, TOOL_GUARD_REUSE);
    }
    // A failure may be retried twice: the workspace or a command's output can
    // change between attempts. After that it is a loop, not progress.
    if (e->requests <= 3) return TOOL_GUARD_RUN;
    if (cached) *cached = e->res;
    return answer(note, NOTE_STOP, TOOL_GUARD_STOP);
}

void tool_guard_finish(ToolGuard *g, const char *name, const char *args,
                       const char *result, int ok) {
    if (!g) return;
    char *sig = mk_sig(name, args);
    if (!sig) return;
    int i = find(g, sig);
    if (i < 0) {
        if (add(g, sig, result, ok, 1, 1) < 0) { free(sig); return; }
        i = find(g, sig);
    }
    if (i >= 0) {
        Entry *e = &g->v[i];
        e->runs++;
        e->ok = ok ? 1 : 0;
        free(e->res);
        e->res = strdup(result ? result : "");
    }

    if (ok && name && !strcmp(name, "write_file")) {
        // Reads and commands from before the write are stale now. Keep only
        // this write in the memo, so an identical second write is still
        // recognised without hiding fresh reads.
        char *keep = strdup(sig);
        tool_guard_invalidate(g);
        if (keep) {
            add(g, keep, result, 1, 1, 1);
            free(keep);
        }
    }
    free(sig);
}

void tool_guard_block(ToolGuard *g, const char *name, const char *args,
                      const char *result) {
    if (!g) return;
    char *sig = mk_sig(name, args);
    if (!sig) return;
    int i = find(g, sig);
    if (i < 0) {
        if (add(g, sig, result, 0, 1, 0) < 0) { free(sig); return; }
        i = find(g, sig);
    }
    if (i >= 0) {
        Entry *e = &g->v[i];
        e->blocked = 1;
        e->ok = 0;
        free(e->res);
        e->res = strdup(result ? result : "");
    }
    free(sig);
}
