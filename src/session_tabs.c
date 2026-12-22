// session_tabs.c — persisted session tabs, queues, parked approvals and the
// background session runtime launcher. See include/session_tabs.h.
#define _GNU_SOURCE
#include "session_tabs.h"
#include "session_log.h"
#include "kl_util.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

// ---- small helpers ---------------------------------------------------------

static int suffix_path(const char *journal, const char *suffix,
                       char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    out[0] = 0;
    if (!journal || !*journal || !suffix) return -1;
    int n = snprintf(out, cap, "%s%s", journal, suffix);
    return n < 0 || (size_t)n >= cap ? -1 : 0;
}

// Same escaping as the chat worker's queue writer: one escaped line per item.
static void esc_put(FILE *f, const char *s) {
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if (*p == '\\') fputs("\\\\", f);
        else if (*p == '\n') fputs("\\n", f);
        else if (*p == '\r') fputs("\\r", f);
        else fputc(*p, f);
    }
    fputc('\n', f);
}

static char *esc_get(const char *line) {
    size_t n = line ? strlen(line) : 0;
    char *out = malloc(n + 1);
    if (!out) return NULL;
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        if (line[i] == '\\' && i + 1 < n) {
            char e = line[++i];
            if (e == 'n') out[o++] = '\n';
            else if (e == 'r') out[o++] = '\r';
            else out[o++] = e;
        } else out[o++] = line[i];
    }
    out[o] = 0;
    return out;
}

static void strip_eol(char *s) {
    size_t n = s ? strlen(s) : 0;
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = 0;
}

static void lines_free(char **v, int n) {
    if (!v) return;
    for (int i = 0; i < n; i++) free(v[i]);
    free(v);
}

static int lines_write(const char *path, char *const *v, int n) {
    if (!path || !*path) return -1;
    if (n <= 0) {
        if (remove(path) != 0 && errno != ENOENT) return -1;
        return 0;
    }
    char tmp[PATH_MAX + 32];
    if (snprintf(tmp, sizeof tmp, "%s.tmp.%ld", path, (long)getpid()) >=
        (int)sizeof tmp) return -1;
    FILE *f = fopen(tmp, "w");
    if (!f) return -1;
    for (int i = 0; i < n; i++) esc_put(f, v[i]);
    if (fclose(f) != 0) { remove(tmp); return -1; }
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

// ---- tab registry ----------------------------------------------------------

int session_tabs_dir(char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    const char *d = getenv("KEPLER_TABS_DIR");
    if (d && *d) {
        if (snprintf(out, cap, "%s", d) >= (int)cap) return -1;
        return 0;
    }
    return slog_default_dir(out, cap);
}

int session_tabs_file(char *out, size_t cap) {
    char dir[PATH_MAX];
    if (session_tabs_dir(dir, sizeof dir) != 0) return -1;
    if (snprintf(out, cap, "%s/tabs.state", dir) >= (int)cap) return -1;
    return 0;
}

int session_tabs_find(const SessionTabSet *s, const char *path) {
    if (!s || !path || !*path) return -1;
    for (int i = 0; i < s->n; i++)
        if (!strcmp(s->tab[i].path, path)) return i;
    return -1;
}

void session_tabs_set_active(SessionTabSet *s, int idx) {
    if (!s) return;
    if (idx < 0 || idx >= s->n) return;
    s->active = idx;
}

int session_tabs_open(SessionTabSet *s, const char *path) {
    if (!s || !path || !*path) return -1;
    int i = session_tabs_find(s, path);
    if (i >= 0) { s->active = i; return 0; }
    if (s->n >= SESSION_TABS_MAX) return -1;
    if (snprintf(s->tab[s->n].path, sizeof s->tab[s->n].path, "%s", path) >=
        (int)sizeof s->tab[s->n].path) return -1;
    s->active = s->n;
    s->n++;
    return 0;
}

int session_tabs_close(SessionTabSet *s, int idx) {
    if (!s || idx < 0 || idx >= s->n) return -1;
    if (idx + 1 < s->n)
        memmove(&s->tab[idx], &s->tab[idx + 1],
                sizeof s->tab[0] * (size_t)(s->n - idx - 1));
    s->n--;
    if (s->n == 0) s->active = -1;
    else if (s->active == idx) s->active = idx < s->n ? idx : s->n - 1;
    else if (s->active > idx) s->active--;
    return 0;
}

int session_tabs_save(const SessionTabSet *s) {
    if (!s) return -1;
    char file[PATH_MAX], dir[PATH_MAX];
    if (session_tabs_file(file, sizeof file) != 0 ||
        session_tabs_dir(dir, sizeof dir) != 0) return -1;
    if (s->n > 0) kl_mkdir_p(dir);
    int active = s->active;
    if (s->n <= 0) active = -1;
    else if (active < 0 || active >= s->n) active = 0;
    char tmp[PATH_MAX + 32];
    if (snprintf(tmp, sizeof tmp, "%s.tmp.%ld", file, (long)getpid()) >=
        (int)sizeof tmp) return -1;
    FILE *f = fopen(tmp, "w");
    if (!f) return -1;
    fprintf(f, "version=1\nactive=%d\n", active + 1);
    for (int i = 0; i < s->n; i++) {
        fputs("tab=", f);
        esc_put(f, s->tab[i].path);
    }
    if (fclose(f) != 0) { remove(tmp); return -1; }
    if (rename(tmp, file) != 0) { remove(tmp); return -1; }
    return 0;
}

int session_tabs_load(SessionTabSet *s) {
    if (!s) return -1;
    memset(s, 0, sizeof *s);
    s->active = -1;
    char file[PATH_MAX];
    if (session_tabs_file(file, sizeof file) != 0) return -1;
    FILE *f = fopen(file, "r");
    if (!f) return 0;
    char *line = NULL;
    size_t cap = 0;
    ssize_t len;
    int active = 0;
    while ((len = getline(&line, &cap, f)) > 0) {
        strip_eol(line);
        if (!line[0] || line[0] == '#') continue;
        if (!strncmp(line, "active=", 7)) {
            active = atoi(line + 7);
        } else if (!strncmp(line, "tab=", 4)) {
            char *p = esc_get(line + 4);
            if (!p) continue;
            if (s->n < SESSION_TABS_MAX &&
                strlen(p) < sizeof s->tab[0].path)
                snprintf(s->tab[s->n++].path, sizeof s->tab[0].path,
                         "%s", p);
            free(p);
        }
    }
    free(line);
    fclose(f);
    if (s->n > 0)
        s->active = active >= 1 && active <= s->n ? active - 1 : 0;
    else
        s->active = -1;
    return 0;
}

// Fallback label when a journal has no user text yet: a readable timestamp
// for normal chat-YYYYMMDD-HHMMSS-* names, or the old suffix for test/legacy
// filenames.
static void tab_label(const char *path, char *out, size_t cap) {
    const char *b = path ? strrchr(path, '/') : NULL;
    b = b ? b + 1 : (path ? path : "");
    int y = 0, mo = 0, d = 0, h = 0, mi = 0, sc = 0;
    if (sscanf(b, "chat-%4d%2d%2d-%2d%2d%2d-", &y, &mo, &d, &h, &mi, &sc) == 6 &&
        y >= 2000 && mo >= 1 && mo <= 12 && d >= 1 && d <= 31 &&
        h >= 0 && h <= 23 && mi >= 0 && mi <= 59) {
        snprintf(out, cap, "%02d.%02d %02d:%02d", d, mo, h, mi);
        return;
    }
    if (!strncmp(b, "chat-", 5)) b += 5;
    size_t n = strlen(b);
    if (n > 6 && !strcmp(b + n - 6, ".jsonl")) n -= 6;
    if (n > 8) { b += n - 8; n = 8; }
    snprintf(out, cap, "%.*s", (int)n, b);
}

// Read the first record of a journal and turn a user message into a short
// one-line tab label. Only the first line is read, never the whole journal.
static int tab_first_user(const char *path, char *out, size_t cap) {
    if (!path || !*path || cap == 0) return -1;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[4096];
    if (!fgets(line, sizeof line, f)) { fclose(f); return -1; }
    fclose(f);
    if (!strstr(line, "\"role\":\"user\"")) return -1;
    const char *p = strstr(line, "\"content\":\"");
    if (!p) return -1;
    p += strlen("\"content\":\"");
    // Copy up to the closing JSON quote, decoding the common escapes.
    char raw[512];
    size_t rn = 0;
    while (*p && *p != '"' && rn + 1 < sizeof raw) {
        unsigned char c = (unsigned char)*p++;
        if (c != '\\' || !*p) { raw[rn++] = (char)c; continue; }
        char e = *p++;
        if (e == 'n' || e == 'r' || e == 't') raw[rn++] = ' ';
        else if (e == 'u') {
            unsigned cp = 0;
            int k = 0;
            for (; k < 4 && *p; k++) {
                unsigned char d = (unsigned char)*p;
                if (d >= '0' && d <= '9') cp = cp * 16 + (unsigned)(d - '0');
                else if (d >= 'a' && d <= 'f') cp = cp * 16 + (unsigned)(d - 'a' + 10);
                else if (d >= 'A' && d <= 'F') cp = cp * 16 + (unsigned)(d - 'A' + 10);
                else break;
                p++;
            }
            if (k < 4) continue;
            if (cp < 0x80 && rn + 1 < sizeof raw) raw[rn++] = (char)cp;
            else if (cp < 0x800 && rn + 2 < sizeof raw) {
                raw[rn++] = (char)(0xC0 | (cp >> 6));
                raw[rn++] = (char)(0x80 | (cp & 0x3F));
            } else if (rn + 3 < sizeof raw) {
                raw[rn++] = (char)(0xE0 | (cp >> 12));
                raw[rn++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                raw[rn++] = (char)(0x80 | (cp & 0x3F));
            }
        } else {
            raw[rn++] = e;
        }
    }
    raw[rn] = 0;
    // Collapse whitespace and cap at 16 display characters with an ellipsis.
    size_t o = 0;
    int chars = 0, pending_space = 0;
    for (const unsigned char *q = (const unsigned char *)raw; *q; ) {
        unsigned char c = *q;
        if (c <= ' ' || c == 0xC2) {   // ASCII whitespace or NBSP lead byte
            if (c == 0xC2 && q[1] == 0xA0) q++;
            pending_space = o > 0;
            q++;
            continue;
        }
        size_t n = (c & 0x80) == 0 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
        size_t avail = 1;
        while (avail < n && q[avail]) avail++;
        if (chars >= 16) {
            if (o + 3 < cap) { memcpy(out + o, "\xe2\x80\xa6", 3); o += 3; }
            break;
        }
        if (pending_space) {
            if (o + 1 < cap) out[o++] = ' ';
            pending_space = 0;
        }
        if (o + avail >= cap) break;
        memcpy(out + o, q, avail);
        o += avail;
        q += avail;
        chars++;
    }
    while (o > 0 && out[o - 1] == ' ') o--;
    out[o] = 0;
    return o > 0 ? 0 : -1;
}

void session_tabs_refresh_labels(SessionTabSet *s) {
    if (!s) return;
    for (int i = 0; i < s->n; i++) {
        if (s->tab[i].label[0]) continue;
        char label[sizeof s->tab[i].label];
        if (tab_first_user(s->tab[i].path, label, sizeof label) == 0)
            snprintf(s->tab[i].label, sizeof s->tab[i].label, "%s", label);
    }
}

void session_tabs_bar(const SessionTabSet *s, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = 0;
    if (!s || s->n <= 0) return;
    size_t used = 0;
    for (int i = 0; i < s->n && used + 24 < cap; i++) {
        char fallback[24], flags[8] = "";
        tab_label(s->tab[i].path, fallback, sizeof fallback);
        const char *label = s->tab[i].label[0] ? s->tab[i].label : fallback;
        const char *p = s->tab[i].path;
        int f = 0;
        if (i == s->active) flags[f++] = '*';
        if (session_park_pending(p)) flags[f++] = '!';
        else if (session_queue_count(p) > 0) flags[f++] = '+';
        flags[f] = 0;
        used += (size_t)snprintf(out + used, cap - used, "%s%d:%s%s",
                                 i ? " " : "", i + 1, label, flags);
    }
}

// ---- per-session queue -----------------------------------------------------

int session_queue_path(const char *journal, char *out, size_t cap) {
    return suffix_path(journal, ".queue", out, cap);
}

// Load every escaped line of `path`. Missing file is an empty queue.
static int load_vec(const char *path, char ***out, int *count) {
    if (out) *out = NULL;
    if (count) *count = 0;
    FILE *f = path && *path ? fopen(path, "r") : NULL;
    if (!f) return 0;
    char **v = NULL;
    int n = 0, cap = 0;
    char *line = NULL;
    size_t lcap = 0;
    int bad = 0;
    while (getline(&line, &lcap, f) > 0) {
        strip_eol(line);
        if (!line[0]) continue;
        char *s = esc_get(line);
        if (!s) { bad = 1; break; }
        if (n == cap) {
            int nc = cap ? cap * 2 : 8;
            char **nv = realloc(v, sizeof *nv * (size_t)nc);
            if (!nv) { free(s); bad = 1; break; }
            v = nv;
            cap = nc;
        }
        v[n++] = s;
    }
    free(line);
    fclose(f);
    if (bad) {
        for (int i = 0; i < n; i++) free(v[i]);
        free(v);
        return -1;
    }
    if (out) *out = v;
    else lines_free(v, n);
    if (count) *count = n;
    return 0;
}

int session_queue_count(const char *journal) {
    char path[PATH_MAX];
    if (session_queue_path(journal, path, sizeof path) != 0) return -1;
    int n = 0;
    if (load_vec(path, NULL, &n) != 0) return -1;
    return n;
}

int session_queue_peek(const char *journal, char **msg) {
    if (!msg) return -1;
    *msg = NULL;
    char path[PATH_MAX];
    if (session_queue_path(journal, path, sizeof path) != 0) return -1;
    char **v = NULL;
    int n = 0;
    if (load_vec(path, &v, &n) != 0) return -1;
    if (n <= 0) { lines_free(v, n); return 0; }
    *msg = strdup(v[0]);
    lines_free(v, n);
    return *msg ? 1 : -1;
}

int session_queue_pop(const char *journal, char **msg) {
    if (!msg) return -1;
    *msg = NULL;
    char path[PATH_MAX];
    if (session_queue_path(journal, path, sizeof path) != 0) return -1;
    char **v = NULL;
    int n = 0;
    if (load_vec(path, &v, &n) != 0) return -1;
    if (n <= 0) { lines_free(v, n); return 0; }
    *msg = strdup(v[0]);
    if (!*msg) { lines_free(v, n); return -1; }
    if (lines_write(path, v + 1, n - 1) != 0) {
        free(*msg);
        *msg = NULL;
        lines_free(v, n);
        return -1;
    }
    lines_free(v, n);
    return 1;
}

static int queue_push(const char *journal, const char *msg, int front) {
    if (!msg) return -1;
    char path[PATH_MAX];
    if (session_queue_path(journal, path, sizeof path) != 0) return -1;
    char **v = NULL;
    int n = 0;
    if (load_vec(path, &v, &n) != 0) return -1;
    char **nv = malloc(sizeof *nv * (size_t)(n + 1));
    if (!nv) { lines_free(v, n); return -1; }
    char *copy = strdup(msg);
    if (!copy) { free(nv); lines_free(v, n); return -1; }
    if (front) {
        nv[0] = copy;
        for (int i = 0; i < n; i++) nv[i + 1] = v[i];
    } else {
        for (int i = 0; i < n; i++) nv[i] = v[i];
        nv[n] = copy;
    }
    int rc = lines_write(path, nv, n + 1);
    for (int i = 0; i < n + 1; i++) free(nv[i]);
    free(nv);
    free(v);
    return rc;
}

int session_queue_push_front(const char *journal, const char *msg) {
    return queue_push(journal, msg, 1);
}

int session_queue_push_back(const char *journal, const char *msg) {
    return queue_push(journal, msg, 0);
}

int session_queue_drop_front(const char *journal, const char *match) {
    char path[PATH_MAX];
    if (session_queue_path(journal, path, sizeof path) != 0) return 0;
    char **v = NULL;
    int n = 0;
    if (load_vec(path, &v, &n) != 0) return 0;
    if (n <= 0) { lines_free(v, n); return 0; }
    int idx = -1;
    if (!match || !*match) idx = 0;
    else {
        for (int i = 0; i < n; i++)
            if (!strcmp(v[i], match)) { idx = i; break; }
    }
    if (idx < 0) { lines_free(v, n); return 0; }
    free(v[idx]);
    for (int i = idx + 1; i < n; i++) v[i - 1] = v[i];
    int nn = n - 1;
    int rc = lines_write(path, v, nn);
    lines_free(v, nn);
    return rc == 0 ? 1 : 0;
}

// ---- parked approval -------------------------------------------------------

int session_park_path(const char *journal, char *out, size_t cap) {
    return suffix_path(journal, ".park", out, cap);
}

static int allow_path(const char *journal, char *out, size_t cap) {
    return suffix_path(journal, ".allow", out, cap);
}

int session_park_pending(const char *journal) {
    char path[PATH_MAX];
    if (session_park_path(journal, path, sizeof path) != 0) return 0;
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

int session_park_save(const char *journal, const SessionPark *p) {
    if (!p || !p->tool[0]) return -1;
    char path[PATH_MAX];
    if (session_park_path(journal, path, sizeof path) != 0) return -1;
    char tmp[PATH_MAX + 32];
    if (snprintf(tmp, sizeof tmp, "%s.tmp.%ld", path, (long)getpid()) >=
        (int)sizeof tmp) return -1;
    FILE *f = fopen(tmp, "w");
    if (!f) return -1;
    fputs("tool=", f); esc_put(f, p->tool);
    fputs("args=", f); esc_put(f, p->args);
    fputs("message=", f); esc_put(f, p->message);
    fprintf(f, "since=%lld\n", p->since);
    if (fclose(f) != 0) { remove(tmp); return -1; }
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

int session_park_load(const char *journal, SessionPark *p) {
    if (!p) return -1;
    memset(p, 0, sizeof *p);
    char path[PATH_MAX];
    if (session_park_path(journal, path, sizeof path) != 0) return -1;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char *line = NULL;
    size_t cap = 0;
    while (getline(&line, &cap, f) > 0) {
        strip_eol(line);
        const char *v = NULL;
        int field = 0;
        if (!strncmp(line, "tool=", 5)) { v = line + 5; field = 1; }
        else if (!strncmp(line, "args=", 5)) { v = line + 5; field = 2; }
        else if (!strncmp(line, "message=", 8)) { v = line + 8; field = 3; }
        else if (!strncmp(line, "since=", 6)) { p->since = atoll(line + 6); continue; }
        else continue;
        char *s = esc_get(v);
        if (!s) continue;
        if (field == 1) snprintf(p->tool, sizeof p->tool, "%s", s);
        else if (field == 2) snprintf(p->args, sizeof p->args, "%s", s);
        else snprintf(p->message, sizeof p->message, "%s", s);
        free(s);
    }
    free(line);
    fclose(f);
    return p->tool[0] ? 1 : 0;
}

int session_park_clear(const char *journal) {
    char path[PATH_MAX];
    if (session_park_path(journal, path, sizeof path) != 0) return -1;
    if (remove(path) != 0 && errno != ENOENT) return -1;
    return 0;
}

int session_allow_pending(const char *journal) {
    char path[PATH_MAX];
    if (allow_path(journal, path, sizeof path) != 0) return 0;
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

int session_allow_clear(const char *journal) {
    char path[PATH_MAX];
    if (allow_path(journal, path, sizeof path) != 0) return -1;
    if (remove(path) != 0 && errno != ENOENT) return -1;
    return 0;
}

int session_park_approve(const char *journal) {
    SessionPark p;
    if (session_park_load(journal, &p) != 1) return 0;
    char path[PATH_MAX];
    if (allow_path(journal, path, sizeof path) != 0) return -1;
    char tmp[PATH_MAX + 32];
    if (snprintf(tmp, sizeof tmp, "%s.tmp.%ld", path, (long)getpid()) >=
        (int)sizeof tmp) return -1;
    FILE *f = fopen(tmp, "w");
    if (!f) return -1;
    fputs("tool=", f);
    esc_put(f, p.tool);
    if (fclose(f) != 0) { remove(tmp); return -1; }
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    session_park_clear(journal);
    return 1;
}

int session_park_deny(const char *journal) {
    SessionPark p;
    int had = session_park_load(journal, &p) == 1;
    int removed = 0;
    if (had)
        removed = session_queue_drop_front(journal,
                                           p.message[0] ? p.message : NULL);
    session_park_clear(journal);
    session_allow_clear(journal);
    return had || removed;
}

int session_allow_take(const char *journal, char *tool, size_t cap) {
    if (tool && cap) tool[0] = 0;
    char path[PATH_MAX];
    if (allow_path(journal, path, sizeof path) != 0) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char *line = NULL;
    size_t lcap = 0;
    int got = 0;
    while (getline(&line, &lcap, f) > 0) {
        strip_eol(line);
        if (strncmp(line, "tool=", 5)) continue;
        char *s = esc_get(line + 5);
        if (s && *s) {
            if (tool && cap) snprintf(tool, cap, "%s", s);
            got = 1;
        }
        free(s);
        break;
    }
    free(line);
    fclose(f);
    session_allow_clear(journal);
    return got;
}

int session_allow_check(const char *journal, const char *tool) {
    if (!tool) return 0;
    char path[PATH_MAX];
    if (allow_path(journal, path, sizeof path) != 0) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char *line = NULL;
    size_t lcap = 0;
    char have[SESSION_PARK_TOOL] = "";
    while (getline(&line, &lcap, f) > 0) {
        strip_eol(line);
        if (strncmp(line, "tool=", 5)) continue;
        char *s = esc_get(line + 5);
        if (s) snprintf(have, sizeof have, "%s", s);
        free(s);
        break;
    }
    free(line);
    fclose(f);
    if (strcmp(have, tool) != 0) return 0;  // keep an approval for another tool
    session_allow_clear(journal);
    return 1;
}

// ---- per-journal lock ------------------------------------------------------

int session_lock_try(const char *journal) {
    char path[PATH_MAX];
    if (suffix_path(journal, ".run.lock", path, sizeof path) != 0) return -1;
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

void session_lock_release(int fd) {
    if (fd >= 0) close(fd);
}

// ---- background session runtime --------------------------------------------

static char *chat_bin(void) {
    const char *env = getenv("KEPLER_CHAT_BIN");
    if (env && *env) return strdup(env);
    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            char *cand = kl_asprintf("%s/chat", exe);
            if (cand && access(cand, X_OK) == 0) return cand;
            free(cand);
        }
    }
    return strdup("chat");
}

// Spawn the detached worker and hand it `lock_fd` (the per-journal lock the
// caller acquired): the descriptor survives exec, so no window exists where
// another process can steal the tab between the parent releasing it and the
// worker starting. Returns 0 when the intermediate child forked the worker.
static int spawn_detached(const char *journal, int lock_fd) {
    char *bin = chat_bin();
    if (!bin) return -1;
    pid_t pid = fork();
    if (pid < 0) { free(bin); return -1; }
    if (pid == 0) {
        setsid();
        pid_t g = fork();
        if (g != 0) _exit(g < 0 ? 127 : 0);
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            if (devnull > 2) close(devnull);
        }
        if (lock_fd >= 0) {
            fcntl(lock_fd, F_SETFD, 0);   // keep it open across exec
            char fb[16];
            snprintf(fb, sizeof fb, "%d", lock_fd);
            setenv("KEPLER_SESSION_LOCK_FD", fb, 1);
        }
        execl(bin, bin, "--session-worker", journal, (char *)NULL);
        _exit(127);
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    free(bin);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0 ? 0 : -1;
}

int session_runtime_spawn(const char *journal) {
    if (!journal || !*journal) return -1;
    if (session_park_pending(journal) && !session_allow_pending(journal)) return 0;
    if (session_queue_count(journal) <= 0) return 0;
    int lock = session_lock_try(journal);
    if (lock < 0) return 0;      // another worker already owns this tab
    int rc = spawn_detached(journal, lock);
    session_lock_release(lock);
    return rc;
}

int session_runtime_tick(void) {
    SessionTabSet set;
    if (session_tabs_load(&set) != 0 || set.n <= 0) return 0;
    int ran = 0;
    for (int i = 0; i < set.n; i++) {
        const char *p = set.tab[i].path;
        if (session_queue_count(p) <= 0) continue;
        // Waiting for approval: only the .allow file releases the worker.
        if (session_park_pending(p) && !session_allow_pending(p)) continue;
        int lock = session_lock_try(p);
        if (lock < 0) continue;
        int rc = spawn_detached(p, lock);
        session_lock_release(lock);
        if (rc == 0) ran++;
    }
    return ran;
}
