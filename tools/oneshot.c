// oneshot.c — --file attachments and the one-shot output document.
//
// chat.c owns generation; this keeps the state for --quiet/--format json and
// the small document emitted at the end. Kept out of chat.c so that file does
// not grow with CLI formatting helpers.
#include "oneshot.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void oneshot_json_escape(FILE *f, const char *s) { kl_json_fput(f, s); }

char *oneshot_prepend(const char *context, const char *question) {
    if (!context || !*context) return strdup(question ? question : "");
    size_t need = strlen(context) + strlen(question ? question : "") + 4;
    char *merged = malloc(need);
    if (!merged) return NULL;
    snprintf(merged, need, "%s\n\n%s", context, question ? question : "");
    return merged;
}

int oneshot_check_files(const char *const *files, int nfiles,
                        char *err, size_t errcap) {
    for (int i = 0; i < nfiles; i++) {
        if (access(files[i], R_OK) != 0) {
            if (err && errcap) snprintf(err, errcap, "--file: cannot open %s: %s",
                                        files[i], strerror(errno));
            return -1;
        }
    }
    return 0;
}

char *oneshot_attach(const char *text, const char *const *files, int nfiles,
                     char *err, size_t errcap) {
    if (!files || nfiles <= 0) return strdup(text ? text : "");
    char *parts[32];
    int np = 0;
    for (int i = 0; i < nfiles && np < 32; i++) {
        if (access(files[i], R_OK) != 0) {
            if (err && errcap) snprintf(err, errcap, "--file: cannot open %s: %s",
                                        files[i], strerror(errno));
            goto fail;
        }
        FILE *ff = fopen(files[i], "rb");
        if (!ff) {
            if (err && errcap) snprintf(err, errcap, "--file: cannot open %s: %s",
                                        files[i], strerror(errno));
            goto fail;
        }
        fseek(ff, 0, SEEK_END);
        long sz = ftell(ff);
        fseek(ff, 0, SEEK_SET);
        if (sz < 0 || sz > 2 * 1024 * 1024) {
            fclose(ff);
            if (err && errcap) snprintf(err, errcap,
                "--file: %s is too large (%ld bytes; limit 2 MiB)", files[i], sz);
            goto fail;
        }
        char *fb = malloc((size_t)sz + 1);
        size_t got = fb ? fread(fb, 1, (size_t)sz, ff) : 0;
        fclose(ff);
        if (!fb) {
            if (err && errcap) snprintf(err, errcap, "--file: out of memory");
            goto fail;
        }
        fb[got] = 0;
        size_t hl = strlen(files[i]) + 40;
        char *part = malloc(hl + got + 2);
        if (!part) {
            free(fb);
            if (err && errcap) snprintf(err, errcap, "--file: out of memory");
            goto fail;
        }
        snprintf(part, hl + got + 2, "<<<FILE %s>>>\n%s\n<<<END FILE>>>\n\n",
                 files[i], fb);
        free(fb);
        parts[np++] = part;
    }
    size_t total = strlen(text ? text : "") + 1;
    for (int i = 0; i < np; i++) total += strlen(parts[i]);
    char *out = malloc(total);
    if (!out) {
        if (err && errcap) snprintf(err, errcap, "--file: out of memory");
        goto fail;
    }
    size_t at = 0;
    for (int i = 0; i < np; i++) {
        size_t l = strlen(parts[i]);
        memcpy(out + at, parts[i], l);
        at += l;
        free(parts[i]);
    }
    snprintf(out + at, total - at, "%s", text ? text : "");
    return out;
fail:
    for (int i = 0; i < np; i++) free(parts[i]);
    return NULL;
}

void oneshot_emit_json(FILE *out, const OneshotResult *r) {
    fputs("{\"type\":\"response\",\"answer\":\"", out);
    oneshot_json_escape(out, r->answer ? r->answer : "");
    fprintf(out, "\",\"ptok\":%d,\"gtok\":%d,\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"ttfb_ms\":",
            r->ptok, r->gtok, r->prefill_ms, r->decode_ms);
    if (r->ttfb_ms >= 0) fprintf(out, "%.1f", r->ttfb_ms);
    else fputs("null", out);
    fprintf(out, ",\"exit_code\":%d,\"error\":", r->exit_code);
    if (r->error && *r->error) {
        fputc('"', out);
        oneshot_json_escape(out, r->error);
        fputc('"', out);
    } else fputs("null", out);
    fputs(",\"spoken_answer\":\"", out);
    oneshot_json_escape(out, r->spoken_answer ? r->spoken_answer : "");
    fputs("\",\"actions\":[", out);
    for (int i = 0; i < r->nactions; i++) {
        const OneshotAction *a = &r->actions[i];
        if (i) fputc(',', out);
        fputs("{\"name\":\"", out);
        oneshot_json_escape(out, a->name ? a->name : "");
        fputs("\",\"summary\":\"", out);
        oneshot_json_escape(out, a->summary ? a->summary : "");
        fprintf(out, "\",\"ok\":%s,\"at\":%lld}",
                a->ok ? "true" : "false", a->at);
    }
    fputs("]}\n", out);
    fflush(out);
}

static int g_json, g_quiet;
static int g_json_failed, g_stream_done;
static char *g_json_answer;
static size_t g_json_answer_len, g_json_answer_cap;
static int g_json_ptok, g_json_gtok;
static double g_json_pms, g_json_gms, g_json_ttfb = -1;
static char *g_json_err;
static char *g_json_spoken;
static OneshotAction *g_json_actions;
static int g_json_nactions, g_json_cap_actions;
static char *g_quiet_buf;
static size_t g_quiet_len, g_quiet_cap;

static void cap_append(char **buf, size_t *len, size_t *cap, const char *s, size_t n) {
    if (n == 0) return;
    if (*len + n + 1 > *cap) {
        size_t nc = *cap ? *cap * 2 : 1024;
        while (nc < *len + n + 1) nc *= 2;
        char *p = realloc(*buf, nc);
        if (!p) return;
        *buf = p;
        *cap = nc;
    }
    memcpy(*buf + *len, s, n);
    *len += n;
    (*buf)[*len] = 0;
}

void oneshot_reset(void) {
    free(g_json_answer); g_json_answer = NULL;
    g_json_answer_len = g_json_answer_cap = 0;
    g_json_ptok = g_json_gtok = 0;
    g_json_pms = g_json_gms = 0; g_json_ttfb = -1;
    free(g_json_err); g_json_err = NULL;
    free(g_json_spoken); g_json_spoken = NULL;
    for (int i = 0; i < g_json_nactions; i++) {
        free((char *)g_json_actions[i].name);
        free((char *)g_json_actions[i].summary);
    }
    free(g_json_actions); g_json_actions = NULL;
    g_json_nactions = g_json_cap_actions = 0;
    free(g_quiet_buf); g_quiet_buf = NULL;
    g_quiet_len = g_quiet_cap = 0;
    g_json_failed = 0;
    g_stream_done = 0;
    g_json = 0;
    g_quiet = 0;
}

void oneshot_set_mode(int json, int quiet) {
    g_json = json;
    g_quiet = quiet;
}

int oneshot_json_on(void) { return g_json; }
int oneshot_quiet_on(void) { return g_quiet; }

void oneshot_answer_add(const char *s, size_t n) {
    if (!g_json || g_json_failed || g_stream_done || !n) return;
    cap_append(&g_json_answer, &g_json_answer_len, &g_json_answer_cap, s, n);
}

void oneshot_answer_set(const char *s) {
    if (!g_json) return;
    g_json_answer_len = 0;
    if (g_json_answer) g_json_answer[0] = 0;
    cap_append(&g_json_answer, &g_json_answer_len, &g_json_answer_cap, s, s ? strlen(s) : 0);
    // The completed answer already reached stdout (or the JSON capture), so
    // stop the streaming capture from appending a second copy.
    g_stream_done = 1;
}

void oneshot_set_spoken_answer(const char *s) {
    if (!g_json) return;
    char *copy = s ? strdup(s) : NULL;
    if (s && !copy) return;
    free(g_json_spoken);
    g_json_spoken = copy;
}

void oneshot_clear_actions(void) {
    for (int i = 0; i < g_json_nactions; i++) {
        free((char *)g_json_actions[i].name);
        free((char *)g_json_actions[i].summary);
    }
    g_json_nactions = 0;
}

void oneshot_add_action(const char *name, const char *summary, int ok,
                        long long at) {
    if (!g_json) return;
    if (g_json_nactions == g_json_cap_actions) {
        int nc = g_json_cap_actions ? g_json_cap_actions * 2 : 8;
        OneshotAction *nv = realloc(g_json_actions,
                                    sizeof *nv * (size_t)nc);
        if (!nv) return;
        g_json_actions = nv;
        g_json_cap_actions = nc;
    }
    char *n = strdup(name ? name : "");
    char *sm = strdup(summary ? summary : "");
    if (!n || !sm) { free(n); free(sm); return; }
    g_json_actions[g_json_nactions++] =
        (OneshotAction){ n, sm, ok ? 1 : 0, at };
}

void oneshot_note(const char *s, size_t n) {
    if (!g_quiet || !n) return;
    cap_append(&g_quiet_buf, &g_quiet_len, &g_quiet_cap, s, n);
    if (g_json) oneshot_error_add(s);
}

int oneshot_vnote(const char *fmt, va_list ap) {
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    char stack[1024];
    char *buf = (n >= 0 && (size_t)n + 1 <= sizeof stack) ? stack : NULL;
    if (!buf && n >= 0) buf = malloc((size_t)n + 1);
    if (buf) {
        vsnprintf(buf, (size_t)n + 1, fmt, ap2);
        oneshot_note(buf, (size_t)n);
        if (buf != stack) free(buf);
    }
    va_end(ap2);
    return n;
}

const char *oneshot_error_line(void) { return g_json ? g_json_err : NULL; }
const char *oneshot_error_text(void) { return g_quiet_buf && g_quiet_len ? g_quiet_buf : NULL; }

void oneshot_error_set(const char *s) {
    if (!g_json || !s || !*s) return;
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) n--;
    if (!n) return;
    char *p = malloc(n + 1);
    if (!p) return;
    memcpy(p, s, n); p[n] = 0;
    free(g_json_err); g_json_err = p;
}

void oneshot_error_add(const char *s) {
    if (!g_json || !s || !*s) return;
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) n--;
    if (!n) return;
    size_t old = g_json_err ? strlen(g_json_err) : 0;
    char *p = malloc(old + (old ? 2 : 0) + n + 1);
    if (!p) return;
    if (old) { memcpy(p, g_json_err, old); p[old] = ' '; }
    memcpy(p + old + (old ? 1 : 0), s, n);
    p[old + (old ? 1 : 0) + n] = 0;
    free(g_json_err); g_json_err = p;
}

void oneshot_stats(int ptok, int gtok, double pms, double gms, double ttfb) {
    if (!g_json) return;
    g_json_ptok += ptok; g_json_gtok += gtok;
    g_json_pms += pms; g_json_gms += gms;
    if (g_json_ttfb < 0 && ttfb >= 0) g_json_ttfb = ttfb;
    g_stream_done = 1;
}

int oneshot_emit(int exit_code) {
    if (g_json_failed) exit_code = 1;
    OneshotResult r;
    memset(&r, 0, sizeof r);
    r.answer = g_json_answer ? g_json_answer : "";
    r.spoken_answer = g_json_spoken;
    r.actions = g_json_actions;
    r.nactions = g_json_nactions;
    r.ptok = g_json_ptok; r.gtok = g_json_gtok;
    r.prefill_ms = g_json_pms; r.decode_ms = g_json_gms;
    r.ttfb_ms = g_json_ttfb;
    r.exit_code = exit_code;
    r.error = g_json_err;
    oneshot_emit_json(stdout, &r);
    return exit_code;
}
