// agent_tools.c — local tools and argument parsing for the interactive chat.
// This is frontend code: it links into tools/chat and its test, not libkepler.
#include "agent_tools.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define READ_MAX_BYTES  (48 * 1024)
#define READ_MAX_LINES  2000
#define LIST_MAX_ENTRIES 300
#define LIST_MAX_BYTES   (16 * 1024)
#define WRITE_MAX_BYTES (1024 * 1024)
#define RUN_MAX_BYTES   (64 * 1024)
#define RUN_TIMEOUT_MS  30000

// Resolve ~/Desktop (the configured XDG desktop, not necessarily ~/Desktop)
// and expose it to the prompt so the model does not invent a path.
int agent_desktop_dir(char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    out[0] = 0;
    const char *home = getenv("HOME");
    if (!home || !*home) return -1;
    char cfg[PATH_MAX];
    if (snprintf(cfg, sizeof cfg, "%s/.config/user-dirs.dirs", home) < (int)sizeof cfg) {
        FILE *f = fopen(cfg, "r");
        if (f) {
            char line[1024];
            while (fgets(line, sizeof line, f)) {
                char *p = line;
                while (*p == ' ' || *p == '\t') p++;
                if (strncmp(p, "XDG_DESKTOP_DIR=", 16) != 0) continue;
                p += 16;
                while (*p == ' ' || *p == '\t') p++;
                size_t n = strlen(p);
                while (n > 0 && (p[n - 1] == '\n' || p[n - 1] == '\r' ||
                                 p[n - 1] == ' ' || p[n - 1] == '\t')) p[--n] = 0;
                if (n >= 2 && p[0] == '"' && p[n - 1] == '"') { p[n - 1] = 0; p++; }
                else if (n >= 2 && p[0] == '\'' && p[n - 1] == '\'') { p[n - 1] = 0; p++; }
                char val[PATH_MAX];
                if (!strncmp(p, "$HOME", 5)) {
                    if (snprintf(val, sizeof val, "%s%s", home, p + 5) >= (int)sizeof val)
                        continue;
                } else if (p[0] == '/') {
                    snprintf(val, sizeof val, "%s", p);
                } else continue;
                if (val[0]) {
                    snprintf(out, cap, "%s", val);
                    fclose(f);
                    return 0;
                }
            }
            fclose(f);
        }
    }
    const char *cands[2];
    char a[PATH_MAX], b[PATH_MAX];
    snprintf(a, sizeof a, "%s/Desktop", home);
    snprintf(b, sizeof b, "%s/Рабочий стол", home);
    cands[0] = a; cands[1] = b;
    for (int i = 0; i < 2; i++) {
        struct stat st;
        if (stat(cands[i], &st) == 0 && S_ISDIR(st.st_mode)) {
            snprintf(out, cap, "%s", cands[i]);
            return 0;
        }
    }
    snprintf(out, cap, "%s/Desktop", home);
    return 0;
}

// Expand tool paths: ~/... and the desktop aliases (Desktop/..., Рабочий
// стол/... and ~/Desktop/...) resolve to real directories.
int agent_tool_expand_path(const char *in, char *out, size_t cap) {
    if (!in) in = "";
    const char *home = getenv("HOME");
    char desk[PATH_MAX];
    int have_desk = agent_desktop_dir(desk, sizeof desk) == 0;
    if (home && home[0] && !strcmp(in, "~")) {
        if (snprintf(out, cap, "%s", home) >= (int)cap) return -1;
        return 0;
    }
    if (home && home[0] && !strncmp(in, "~/", 2)) {
        const char *rest = in + 2;
        if (have_desk && (!strncmp(rest, "Desktop", 7) &&
                          (rest[7] == 0 || rest[7] == '/'))) {
            if (snprintf(out, cap, "%s%s", desk, rest + 7) >= (int)cap) return -1;
            return 0;
        }
        {
            static const char ru_desk[] = "Рабочий стол";
            size_t rl = sizeof ru_desk - 1;
            if (have_desk && !strncmp(rest, ru_desk, rl) &&
                (rest[rl] == 0 || rest[rl] == '/')) {
                if (snprintf(out, cap, "%s%s", desk, rest + rl) >= (int)cap) return -1;
                return 0;
            }
        }
        if (snprintf(out, cap, "%s/%s", home, rest) >= (int)cap) return -1;
        return 0;
    }
    if (have_desk) {
        const char *rest = NULL;
        if (!strncasecmp(in, "Desktop", 7) && (in[7] == 0 || in[7] == '/'))
            rest = in + 7;
        else if (!strncmp(in, "Рабочий стол", strlen("Рабочий стол")) &&
                 (in[strlen("Рабочий стол")] == 0 || in[strlen("Рабочий стол")] == '/'))
            rest = in + strlen("Рабочий стол");
        if (rest) {
            if (snprintf(out, cap, "%s%s", desk, rest) >= (int)cap) return -1;
            return 0;
        }
    }
    if (snprintf(out, cap, "%s", in) >= (int)cap) return -1;
    return 0;
}

static char *fmt_alloc(const char *fmt, ...) {
    va_list ap, aq;
    va_start(ap, fmt);
    va_copy(aq, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) { va_end(aq); return NULL; }
    char *s = malloc((size_t)n + 1);
    if (s) vsnprintf(s, (size_t)n + 1, fmt, aq);
    va_end(aq);
    return s;
}

// ---- tool declarations -----------------------------------------------------

static const ChatTool g_agent[] = {
    { "read_file",
      "Read a UTF-8 text file. Returns numbered lines; large files are truncated. Path may start with ~ or Desktop/.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"File path, relative to the current directory.\"},"
      "\"offset\":{\"type\":\"integer\",\"description\":\"First line to return (1-based).\"},"
      "\"limit\":{\"type\":\"integer\",\"description\":\"Maximum number of lines.\"}},"
      "\"required\":[\"path\"]}" },
    { "list_dir",
      "List a directory. Entries are sorted; a trailing slash marks a subdirectory. Path may start with ~ or Desktop/.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"Directory path (default: current directory).\"}},"
      "\"required\":[]}" },
    { "view_image",
      "Look at an image file (PNG/JPEG/BMP/WebP/GIF) with the vision model. Use it "
      "to inspect a screenshot, a chart or a photo.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"Image file to look at.\"}},"
      "\"required\":[\"path\"]}" },
    { "write_file",
      "Create or replace a UTF-8 file (preferred for file creation). Path may start with ~ or Desktop/; the Desktop directory is the user's configured desktop folder. Refuses to overwrite existing images.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"File path, relative to the current directory.\"},"
      "\"content\":{\"type\":\"string\",\"description\":\"Complete new file contents.\"}},"
      "\"required\":[\"path\",\"content\"]}" },
    { "run_command",
      "Run a shell command with /bin/sh -c and return its output and exit code. Use write_file rather than echo/cat redirection to create files.",
      "{\"type\":\"object\",\"properties\":{"
      "\"command\":{\"type\":\"string\",\"description\":\"Command line to execute.\"}},"
      "\"required\":[\"command\"]}" },
    { "screenshot",
      "Take a screenshot and look at it. With \"url\" it renders that web page in a "
      "headless browser (Playwright); without it, it captures the desktop.",
      "{\"type\":\"object\",\"properties\":{"
      "\"url\":{\"type\":\"string\",\"description\":\"Web page URL to render (http/https). Omit to capture the desktop.\"},"
      "\"path\":{\"type\":\"string\",\"description\":\"Optional output PNG path.\"}},"
      "\"required\":[]}" },
};

AgentToolSet agent_tools(int plan) {
    AgentToolSet s = { g_agent, plan ? 3 : (int)(sizeof g_agent / sizeof g_agent[0]) };
    return s;
}

int agent_tool_needs_approval(const char *name) {
    return name && (!strcmp(name, "write_file") || !strcmp(name, "run_command"));
}

// ---- JSON arguments --------------------------------------------------------

// Return the start of the value for top-level key `key`, or NULL.
static const char *find_key(const char *json, const char *key) {
    if (!json || !key) return NULL;
    size_t kl = strlen(key);
    const char *p = json;
    while ((p = strchr(p, '"')) != NULL) {
        const char *k = ++p;
        // Skip one JSON string.
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; p++; }
        if (!*p) return NULL;
        if ((size_t)(p - k) == kl && !memcmp(k, key, kl)) {
            const char *q = p + 1;
            while (*q == ' ' || *q == '\t' || *q == '\n') q++;
            if (*q != ':') { p++; continue; }
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\n') q++;
            return q;
        }
        p++;
    }
    return NULL;
}

static unsigned hex4(const char *p) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return 0xFFFD;
    }
    return v;
}

static size_t utf8_put(char *out, unsigned cp) {
    if (cp <= 0x7F) { out[0] = (char)cp; return 1; }
    if (cp <= 0x7FF) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xFFFD;
    out[0] = (char)(0xE0 | (cp >> 12));
    out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[2] = (char)(0x80 | (cp & 0x3F));
    return 3;
}

// Decode one JSON string starting at '"'. Appends into a growing buffer.
static char *decode_string(const char *v) {
    if (!v || *v != '"') return NULL;
    v++;
    size_t cap = 64, n = 0;
    char *s = malloc(cap);
    if (!s) return NULL;
    while (*v && *v != '"') {
        unsigned char c = (unsigned char)*v++;
        char tmp[4];
        size_t tn = 1;
        tmp[0] = (char)c;
        if (c == '\\' && *v) {
            char e = *v++;
            switch (e) {
            case 'n': tmp[0] = '\n'; break;
            case 'r': tmp[0] = '\r'; break;
            case 't': tmp[0] = '\t'; break;
            case 'b': tmp[0] = '\b'; break;
            case 'f': tmp[0] = '\f'; break;
            case '\\': tmp[0] = '\\'; break;
            case '"': tmp[0] = '"'; break;
            case '/': tmp[0] = '/'; break;
            case 'u':
                if (isxdigit((unsigned char)v[0]) && isxdigit((unsigned char)v[1]) &&
                    isxdigit((unsigned char)v[2]) && isxdigit((unsigned char)v[3])) {
                    unsigned cp = hex4(v);
                    v += 4;
                    tn = utf8_put(tmp, cp);
                } else {
                    tmp[0] = '?';
                }
                break;
            default: tmp[0] = e; break;
            }
        }
        if (n + tn + 1 > cap) {
            cap = (n + tn + 1) * 2;
            char *p = realloc(s, cap);
            if (!p) { free(s); return NULL; }
            s = p;
        }
        memcpy(s + n, tmp, tn);
        n += tn;
    }
    if (*v != '"') { free(s); return NULL; }
    s[n] = 0;
    return s;
}

char *agent_arg_dup(const char *json, const char *key) {
    const char *v = find_key(json, key);
    if (!v) return NULL;
    if (*v == '"') return decode_string(v);
    // Bare number / literal: copy up to the object separator.
    const char *e = v;
    while (*e && *e != ',' && *e != '}' && *e != '\n' && *e != '\r') e++;
    while (e > v && (e[-1] == ' ' || e[-1] == '\t')) e--;
    return fmt_alloc("%.*s", (int)(e - v), v);
}

int agent_arg_str(const char *json, const char *key, char *out, size_t cap) {
    char *s = agent_arg_dup(json, key);
    if (!s) return -1;
    size_t n = strlen(s);
    if (n + 1 > cap) { free(s); return -1; }
    memcpy(out, s, n + 1);
    free(s);
    return 0;
}

int agent_arg_int(const char *json, const char *key, int def) {
    char *s = agent_arg_dup(json, key);
    if (!s) return def;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    int ok = end && end != s;
    free(s);
    return ok ? (int)v : def;
}

// ---- output helpers --------------------------------------------------------

char *agent_tool_summary(const char *name, const char *args) {
    if (!name) return strdup("(unnamed tool)");
    if (!strcmp(name, "read_file")) {
        char path[512];
        if (agent_arg_str(args, "path", path, sizeof path) == 0)
            return fmt_alloc("read_file(%s)", path);
    } else if (!strcmp(name, "list_dir")) {
        char path[512];
        if (agent_arg_str(args, "path", path, sizeof path) == 0)
            return fmt_alloc("list_dir(%s)", path);
        return strdup("list_dir(.)");
    } else if (!strcmp(name, "write_file")) {
        char path[512];
        char *content = agent_arg_dup(args, "content");
        size_t n = content ? strlen(content) : 0;
        free(content);
        if (agent_arg_str(args, "path", path, sizeof path) == 0)
            return fmt_alloc("write_file(%s, %zu bytes)", path, n);
    } else if (!strcmp(name, "run_command")) {
        char cmd[160];
        if (agent_arg_str(args, "command", cmd, sizeof cmd) == 0) {
            for (char *p = cmd; *p; p++) if (*p == '\n' || *p == '\r') *p = ' ';
            return fmt_alloc("run_command($ %s)", cmd);
        }
    }
    return strdup(name);
}

// Canonical resource string used by the permission policy: the expanded
// path for file tools, the command line for run_command, and the URL/path
// for screenshot. Caller frees.
char *agent_tool_resource(const char *name, const char *args) {
    if (!name) return strdup("");
    char raw[1024];
    if (!strcmp(name, "read_file") || !strcmp(name, "write_file") ||
        !strcmp(name, "view_image")) {
        if (agent_arg_str(args, "path", raw, sizeof raw) == 0 && raw[0]) {
            char path[PATH_MAX];
            if (agent_tool_expand_path(raw, path, sizeof path) == 0)
                return strdup(path);
            return strdup(raw);
        }
        return strdup("");
    }
    if (!strcmp(name, "list_dir")) {
        if (agent_arg_str(args, "path", raw, sizeof raw) == 0 && raw[0]) {
            char path[PATH_MAX];
            if (agent_tool_expand_path(raw, path, sizeof path) == 0)
                return strdup(path);
            return strdup(raw);
        }
        char cwd[PATH_MAX];
        if (getcwd(cwd, sizeof cwd)) return strdup(cwd);
        return strdup(".");
    }
    if (!strcmp(name, "run_command")) {
        char *cmd = agent_arg_dup(args, "command");
        return cmd ? cmd : strdup("");
    }
    if (!strcmp(name, "screenshot")) {
        char *url = agent_arg_dup(args, "url");
        if (url && *url) return url;
        free(url);
        if (agent_arg_str(args, "path", raw, sizeof raw) == 0 && raw[0]) {
            char path[PATH_MAX];
            if (agent_tool_expand_path(raw, path, sizeof path) == 0)
                return strdup(path);
            return strdup(raw);
        }
        return strdup("desktop");
    }
    return strdup(args ? args : "");
}

// ---- read_file / list_dir --------------------------------------------------

typedef struct { char *p; size_t n, cap; } Buf;

static int buf_add(Buf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t c = (b->n + n + 1) * 2;
        char *p = realloc(b->p, c);
        if (!p) return -1;
        b->p = p;
        b->cap = c;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
    return 0;
}

static int buf_s(Buf *b, const char *s) { return buf_add(b, s, strlen(s)); }

static int tool_read_file(const char *args, char **out) {
    char path[PATH_MAX], raw[PATH_MAX];
    if (agent_arg_str(args, "path", raw, sizeof raw) || !raw[0]) {
        *out = strdup("ERROR: read_file needs a non-empty \"path\".");
        return -1;
    }
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = fmt_alloc("ERROR: path too long: %s", raw);
        return -1;
    }
    int off = agent_arg_int(args, "offset", 1);
    int lim = agent_arg_int(args, "limit", 400);
    if (off < 1) off = 1;
    if (lim < 1) lim = 400;
    if (lim > READ_MAX_LINES) lim = READ_MAX_LINES;

    FILE *f = fopen(path, "rb");
    if (!f) {
        *out = fmt_alloc("ERROR: cannot open %s: %s", path, strerror(errno));
        return -1;
    }
    Buf b = {0};
    char *line = NULL;
    size_t lcap = 0;
    ssize_t lr;
    int lineno = 0, kept = 0;
    while ((lr = getline(&line, &lcap, f)) >= 0) {
        lineno++;
        if (memchr(line, 0, (size_t)lr)) {
            free(line); free(b.p); fclose(f);
            *out = fmt_alloc("ERROR: %s looks like a binary file (NUL byte at line %d).", path, lineno);
            return -1;
        }
        if (lineno < off) continue;
        if (kept >= lim || b.n >= READ_MAX_BYTES) break;
        char num[32];
        int nn = snprintf(num, sizeof num, "%6d\t", lineno);
        if (buf_add(&b, num, (size_t)nn)) { free(line); free(b.p); fclose(f); return -1; }
        if (buf_add(&b, line, (size_t)lr)) { free(line); free(b.p); fclose(f); return -1; }
        if (lr == 0 || line[lr - 1] != '\n') {
            if (buf_s(&b, "\n")) { free(line); free(b.p); fclose(f); return -1; }
        }
        kept++;
    }
    int hit_eof = feof(f);
    free(line);
    fclose(f);

    if (kept == 0) {
        if (lineno == 0) {
            *out = fmt_alloc("(%s is empty)", path);
        } else {
            *out = fmt_alloc("(offset %d is past the end of %s, %d lines)", off, path, lineno);
        }
        free(b.p);
        return 0;
    }
    if (!hit_eof) {
        if (buf_s(&b, "\n[truncated: use offset/limit to read further]\n")) {
            free(b.p);
            return -1;
        }
    }
    *out = b.p ? b.p : strdup("(empty)");
    return 0;
}

static int name_cmp(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int tool_list_dir(const char *args, char **out) {
    char raw[PATH_MAX] = ".", path[PATH_MAX];
    agent_arg_str(args, "path", raw, sizeof raw);
    if (!raw[0]) snprintf(raw, sizeof raw, ".");
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = fmt_alloc("ERROR: path too long: %s", raw);
        return -1;
    }

    DIR *d = opendir(path);
    if (!d) {
        *out = fmt_alloc("ERROR: cannot open directory %s: %s", path, strerror(errno));
        return -1;
    }
    char **names = NULL;
    int n = 0, cap = 0, more = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        if (n == cap) {
            int c = cap ? cap * 2 : 32;
            char **p = realloc(names, sizeof(char *) * (size_t)c);
            if (!p) break;
            names = p;
            cap = c;
        }
        if (n >= LIST_MAX_ENTRIES) { more = 1; break; }
        names[n] = strdup(de->d_name);
        if (names[n]) n++;
    }
    closedir(d);
    if (n > 1) qsort(names, (size_t)n, sizeof(char *), name_cmp);

    Buf b = {0};
    for (int i = 0; i < n && b.n < LIST_MAX_BYTES; i++) {
        char full[2048];
        snprintf(full, sizeof full, "%s/%s", path, names[i]);
        struct stat st;
        int isdir = stat(full, &st) == 0 && S_ISDIR(st.st_mode);
        if (buf_s(&b, isdir ? "d " : "f ")) break;
        if (buf_s(&b, names[i])) break;
        if (buf_s(&b, isdir ? "/\n" : "\n")) break;
    }
    for (int i = 0; i < n; i++) free(names[i]);
    free(names);
    if (!b.p) { *out = strdup("ERROR: out of memory"); return -1; }
    if (b.n == 0) {
        free(b.p);
        *out = fmt_alloc("(%s is empty)", path);
        return 0;
    }
    if (more || b.n >= LIST_MAX_BYTES) {
        if (buf_s(&b, "[truncated]\n")) { free(b.p); return -1; }
    }
    *out = b.p;
    return 0;
}

// ---- write_file ------------------------------------------------------------

static int has_image_ext(const char *p);

static int tool_write_file(const char *args, char **out) {
    char raw[PATH_MAX], path[PATH_MAX];
    if (agent_arg_str(args, "path", raw, sizeof raw) || !raw[0]) {
        *out = strdup("ERROR: write_file needs a non-empty \"path\".");
        return -1;
    }
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = fmt_alloc("ERROR: path too long: %s", raw);
        return -1;
    }
    {
        struct stat st;
        if (stat(path, &st) == 0 && S_ISREG(st.st_mode) && has_image_ext(path)) {
            *out = fmt_alloc("ERROR: refusing to overwrite existing image %s; "
                             "choose a new path (for example a .txt file on the "
                             "Desktop) unless the user explicitly asked to edit it.", path);
            return -1;
        }
    }
    char *content = agent_arg_dup(args, "content");
    if (!content) {
        *out = strdup("ERROR: write_file needs \"content\" (may be an empty string).");
        return -1;
    }
    size_t n = strlen(content);
    if (n > WRITE_MAX_BYTES) {
        free(content);
        *out = fmt_alloc("ERROR: refusing to write %zu bytes (limit %d).", n, WRITE_MAX_BYTES);
        return -1;
    }
    FILE *f = fopen(path, "wb");
    if (!f) {
        free(content);
        *out = fmt_alloc("ERROR: cannot write %s: %s", path, strerror(errno));
        return -1;
    }
    size_t wr = fwrite(content, 1, n, f);
    int bad = wr != n || fclose(f) != 0;
    free(content);
    if (bad) {
        *out = fmt_alloc("ERROR: short write to %s", path);
        return -1;
    }
    *out = fmt_alloc("wrote %zu bytes to %s", n, path);
    return 0;
}

// ---- run_command -----------------------------------------------------------

static long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static volatile sig_atomic_t *g_intr_flag;

void agent_tools_set_interrupt(volatile sig_atomic_t *flag) {
    g_intr_flag = flag;
}

// Models frequently write `cd /home/user/My Pictures && ...` without quoting
// the path, and /bin/sh then splits it into separate arguments. Rewrite a
// bare `cd` argument when the whole unquoted path up to the next control
// operator is an existing directory containing whitespace.
static char *quote_cd_paths(const char *cmd) {
    if (!cmd || (!strchr(cmd, ' ') && !strchr(cmd, '\t'))) return NULL;
    size_t len = strlen(cmd), cap = len + 64, n = 0;
    char *out = malloc(cap);
    if (!out) return NULL;
    int changed = 0;
    size_t copied = 0, q = 0;
    while (q < len) {
        int at_start = (q == 0 || cmd[q - 1] == '\n' || cmd[q - 1] == ';' ||
                        cmd[q - 1] == '|' ||
                        (q >= 2 && cmd[q - 1] == '&' && cmd[q - 2] == '&'));
        if (at_start) {
            size_t cd = q;
            while (cd < len && (cmd[cd] == ' ' || cmd[cd] == '\t')) cd++;
            if (cd + 2 <= len && cmd[cd] == 'c' && cmd[cd + 1] == 'd' &&
                (cd + 2 == len || cmd[cd + 2] == ' ' || cmd[cd + 2] == '\t')) {
                size_t arg = cd + 2;
                while (arg < len && (cmd[arg] == ' ' || cmd[arg] == '\t')) arg++;
                if (arg < len && cmd[arg] != '\'' && cmd[arg] != '"' &&
                    cmd[arg] != '-' && cmd[arg] != '\n' && cmd[arg] != ';') {
                    size_t end = arg;
                    while (end < len && cmd[end] != '\n' && cmd[end] != ';' &&
                           cmd[end] != '|' &&
                           !(cmd[end] == '&' && end + 1 < len && cmd[end + 1] == '&'))
                        end++;
                    size_t trim = end;
                    while (trim > arg && (cmd[trim - 1] == ' ' || cmd[trim - 1] == '\t'))
                        trim--;
                    size_t pl = trim - arg;
                    if (pl > 0 && pl < 4096 &&
                        (memchr(cmd + arg, ' ', pl) || memchr(cmd + arg, '\t', pl))) {
                        char path[4096];
                        memcpy(path, cmd + arg, pl);
                        path[pl] = 0;
                        struct stat st;
                        if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
                            while (n + (arg - copied) + pl + 8 >= cap) {
                                cap *= 2;
                                char *np = realloc(out, cap);
                                if (!np) { free(out); return NULL; }
                                out = np;
                            }
                            memcpy(out + n, cmd + copied, arg - copied);
                            n += arg - copied;
                            out[n++] = '\'';
                            memcpy(out + n, cmd + arg, pl);
                            n += pl;
                            out[n++] = '\'';
                            copied = trim;
                            q = trim;
                            changed = 1;
                            continue;
                        }
                    }
                }
            }
        }
        q++;
    }
    if (!changed) { free(out); return NULL; }
    while (n + (len - copied) + 1 >= cap) {
        cap *= 2;
        char *np = realloc(out, cap);
        if (!np) { free(out); return NULL; }
        out = np;
    }
    memcpy(out + n, cmd + copied, len - copied);
    n += len - copied;
    out[n] = 0;
    return out;
}

static int has_image_ext(const char *p) {
    const char *dot = strrchr(p, '.');
    if (!dot) return 0;
    return !strcasecmp(dot, ".png") || !strcasecmp(dot, ".jpg") ||
           !strcasecmp(dot, ".jpeg") || !strcasecmp(dot, ".webp") ||
           !strcasecmp(dot, ".bmp") || !strcasecmp(dot, ".gif");
}

// A common small-model mistake is `echo hi > screenshot.png`, overwriting the
// picture the user just asked about. Refuse a shell redirection onto an
// existing image; write_file to a new path is the intended route.
static int refuse_image_overwrite(const char *cmd, char **out) {
    if (!cmd) return 0;
    for (const char *p = cmd; *p; p++) {
        if (*p != '>') continue;
        if (p > cmd && p[-1] == '>') continue;
        const char *q = p + 1;
        if (*q == '>') q++;
        while (*q == ' ' || *q == '\t') q++;
        if (*q == '&') continue;
        char raw[PATH_MAX];
        size_t n = 0;
        if (*q == '"' || *q == '\'') {
            char quote = *q++;
            while (*q && *q != quote && n + 1 < sizeof raw) raw[n++] = *q++;
        } else {
            while (*q && !strchr(" \t\r\n;|&<>", *q) && n + 1 < sizeof raw)
                raw[n++] = *q++;
        }
        raw[n] = 0;
        if (!raw[0]) continue;
        char path[PATH_MAX];
        if (agent_tool_expand_path(raw, path, sizeof path) != 0) continue;
        struct stat st;
        if (stat(path, &st) == 0 && S_ISREG(st.st_mode) && has_image_ext(path)) {
            *out = fmt_alloc("ERROR: refusing to overwrite existing image %s with "
                             "shell redirection; use write_file with a new path "
                             "(for example a .txt file on the Desktop).", path);
            return -1;
        }
    }
    return 0;
}

static int tool_run_command(const char *args, char **out) {
    char *cmd = agent_arg_dup(args, "command");
    if (!cmd || !cmd[0]) {
        free(cmd);
        *out = strdup("ERROR: run_command needs a non-empty \"command\".");
        return -1;
    }
    if (refuse_image_overwrite(cmd, out)) { free(cmd); return -1; }
    char *fixed = quote_cd_paths(cmd);
    if (fixed) { free(cmd); cmd = fixed; }
    int pfd[2];
    if (pipe(pfd)) {
        free(cmd);
        *out = fmt_alloc("ERROR: pipe: %s", strerror(errno));
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]); close(pfd[1]);
        free(cmd);
        *out = fmt_alloc("ERROR: fork: %s", strerror(errno));
        return -1;
    }
    if (pid == 0) {
        setpgid(0, 0);
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]); close(pfd[1]);
        execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }
    setpgid(pid, pid);
    close(pfd[1]);
    free(cmd);

    Buf b = {0};
    char tmp[4096];
    long deadline = now_ms() + RUN_TIMEOUT_MS;
    int timed_out = 0, interrupted = 0;
    for (;;) {
        if (g_intr_flag && *g_intr_flag) { interrupted = 1; break; }
        long left = deadline - now_ms();
        if (left <= 0) { timed_out = 1; break; }
        struct pollfd p = { pfd[0], POLLIN, 0 };
        int pr = poll(&p, 1, left > 200 ? 200 : (int)left);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        ssize_t r = read(pfd[0], tmp, sizeof tmp);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        if (b.n < RUN_MAX_BYTES) {
            size_t take = (size_t)r;
            if (take > RUN_MAX_BYTES - b.n) take = RUN_MAX_BYTES - b.n;
            if (buf_add(&b, tmp, take)) break;
        }
    }
    close(pfd[0]);

    int status = 0;
    if (timed_out || interrupted) {
        // Kill the whole process group: a shell may have started children.
        kill(-pid, SIGTERM);
        usleep(100 * 1000);
        kill(-pid, SIGKILL);
        waitpid(pid, &status, 0);
    } else {
        // The child may still be alive if reading stopped early; drain it.
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
    }

    if (!b.p) b.p = strdup("");
    if (!b.p) { *out = strdup("ERROR: out of memory"); return -1; }

    Buf r = {0};
    if (interrupted) {
        buf_s(&r, b.p);
        buf_s(&r, "\n[interrupted: command killed]\n");
    } else if (timed_out) {
        buf_s(&r, b.p);
        buf_s(&r, "\n[timeout: command killed]\n");
    } else if (WIFSIGNALED(status)) {
        buf_s(&r, b.p);
        char tail[64];
        snprintf(tail, sizeof tail, "\n[exit: signal %d]\n", WTERMSIG(status));
        buf_s(&r, tail);
    } else {
        buf_s(&r, b.p);
        char tail[64];
        snprintf(tail, sizeof tail, "\n[exit: %d]\n", WEXITSTATUS(status));
        buf_s(&r, tail);
    }
    free(b.p);
    if (!r.p) { *out = strdup("ERROR: out of memory"); return -1; }
    *out = r.p;
    return interrupted || timed_out || WIFSIGNALED(status) || WEXITSTATUS(status) != 0 ? -1 : 0;
}

// ---- view_image / screenshot ----------------------------------------------

// Tools whose result is an image reference. The chat feed path turns the
// RT_IMG marker into CLIP embeddings the model can actually see.
static int tool_view_image(const char *args, char **out) {
    char raw[PATH_MAX], path[PATH_MAX];
    if (agent_arg_str(args, "path", raw, sizeof raw) || !raw[0]) {
        *out = strdup("ERROR: view_image needs a non-empty \"path\".");
        return -1;
    }
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = fmt_alloc("ERROR: path too long: %s", raw);
        return -1;
    }
    struct stat st;
    if (stat(path, &st) || !S_ISREG(st.st_mode)) {
        *out = fmt_alloc("ERROR: cannot read image %s: %s", path, strerror(errno));
        return -1;
    }
    if (st.st_size == 0) {
        *out = fmt_alloc("ERROR: image %s is empty.", path);
        return -1;
    }
    *out = fmt_alloc("Image %s (%lld bytes):\n" RT_IMG_OPEN "%s" RT_IMG_CLOSE,
                     path, (long long)st.st_size, path);
    return 0;
}

// Run argv to completion with a deadline; stdout/stderr are discarded.
static int run_capture(char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        setpgid(0, 0);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) { dup2(dn, STDOUT_FILENO); dup2(dn, STDERR_FILENO); close(dn); }
        execvp(argv[0], argv);
        _exit(127);
    }
    setpgid(pid, pid);
    long deadline = now_ms() + 60000;
    for (;;) {
        int st;
        pid_t r = waitpid(pid, &st, WNOHANG);
        if (r == pid) return (WIFEXITED(st) && WEXITSTATUS(st) == 0) ? 0 : -1;
        if (g_intr_flag && *g_intr_flag) { kill(-pid, SIGKILL); waitpid(pid, &st, 0); return -1; }
        if (now_ms() > deadline) { kill(-pid, SIGKILL); waitpid(pid, &st, 0); return -1; }
        usleep(50 * 1000);
    }
}

static int file_ok(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

// 0 if `py -c "import MODULE"` succeeds.
static int py_has(const char *py, const char *mod) {
    char code[128];
    snprintf(code, sizeof code, "import %s", mod);
    pid_t pid = fork();
    if (pid < 0) return 0;
    if (pid == 0) {
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) { dup2(dn, STDOUT_FILENO); dup2(dn, STDERR_FILENO); close(dn); }
        char *av[] = { (char *)py, "-c", code, NULL };
        execvp(py, av);
        _exit(127);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) != pid) return 0;
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

// Find a Python that can import `mod`: explicit override, active venv, the
// project venv, ~/.venv, any ~/*/.venv, then PATH python3.
static int find_py(const char *mod, char *out, size_t cap) {
    const char *cand[8];
    int n = 0;
    char venv[PATH_MAX], cwd[PATH_MAX], home_venv[PATH_MAX];
    const char *e = getenv("KEPLER_PYTHON");
    if (e && *e) cand[n++] = e;
    const char *v = getenv("VIRTUAL_ENV");
    if (v && *v) { snprintf(venv, sizeof venv, "%s/bin/python", v); cand[n++] = venv; }
    if (getcwd(cwd, sizeof cwd)) {
        static char proj[PATH_MAX];
        snprintf(proj, sizeof proj, "%s/.venv/bin/python", cwd);
        cand[n++] = proj;
    }
    const char *h = getenv("HOME");
    if (h) { snprintf(home_venv, sizeof home_venv, "%s/.venv/bin/python", h); cand[n++] = home_venv; }
    cand[n++] = "python3";
    for (int i = 0; i < n; i++) {
        if (!cand[i]) continue;
        // Bare names ("python3") are looked up in PATH by execvp; only check
        // access() for explicit paths.
        if (strchr(cand[i], '/') && access(cand[i], X_OK) != 0) continue;
        if (py_has(cand[i], mod)) { snprintf(out, cap, "%s", cand[i]); return 0; }
    }
    if (h) {
        char pat[PATH_MAX];
        snprintf(pat, sizeof pat, "%s/*/.venv/bin/python", h);
        glob_t g;
        if (glob(pat, 0, NULL, &g) == 0) {
            for (size_t i = 0; i < g.gl_pathc; i++)
                if (py_has(g.gl_pathv[i], mod)) {
                    snprintf(out, cap, "%s", g.gl_pathv[i]);
                    globfree(&g);
                    return 0;
                }
            globfree(&g);
        }
    }
    return -1;
}

// Write `script` to a temp file, run `py file args...`, remove the script.
static int run_py_script(const char *py, const char *script, const char *const *args) {
    char path[PATH_MAX];
    const char *dir = getenv("XDG_RUNTIME_DIR");
    if (!dir || !*dir) dir = "/tmp";
    snprintf(path, sizeof path, "%s/kepler-cap-%d.py", dir, (int)getpid());
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    int bad = fputs(script, f) < 0 || fclose(f) != 0;
    if (bad) { unlink(path); return -1; }
    char *av[8];
    int n = 0;
    av[n++] = (char *)py;
    av[n++] = path;
    while (args && *args && n < 7) av[n++] = (char *)*args++;
    av[n] = NULL;
    int rc = run_capture(av);
    unlink(path);
    return rc;
}

// GNOME/Wayland: xdg-desktop-portal screenshot, no dialog (interactive=false).
static const char g_portal_py[] =
    "import sys, gi, urllib.parse, shutil\n"
    "gi.require_version('Gio','2.0')\n"
    "from gi.repository import Gio, GLib\n"
    "out = sys.argv[1]\n"
    "bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)\n"
    "loop = GLib.MainLoop(); res = {'done': False, 'uri': None, 'resp': None}\n"
    "def cb(conn, sender, obj, iface, sig, params, *a):\n"
    "    r, u = params.unpack()\n"
    "    res['resp'] = r; res['uri'] = u.get('uri'); res['done'] = True; loop.quit()\n"
    "bus.signal_subscribe('org.freedesktop.portal.Desktop', 'org.freedesktop.portal.Request',\n"
    "                     'Response', None, None, Gio.DBusSignalFlags.NONE, cb)\n"
    "try:\n"
    "    bus.call_sync('org.freedesktop.portal.Desktop', '/org/freedesktop/portal/desktop',\n"
    "                  'org.freedesktop.portal.Screenshot', 'Screenshot',\n"
    "                  GLib.Variant('(sa{sv})', ('', {})), GLib.VariantType('(o)'),\n"
    "                  Gio.DBusCallFlags.NONE, -1, None)\n"
    "except Exception as e:\n"
    "    sys.stderr.write('portal: ' + repr(e) + '\\n')\n"
    "    sys.exit(2)\n"
    "def stop():\n"
    "    if not res['done']: loop.quit()\n"
    "    return False\n"
    "GLib.timeout_add_seconds(30, stop)\n"
    "loop.run()\n"
    "if res['resp'] != 0 or not res['uri']:\n"
    "    sys.exit(3)\n"
    "src = urllib.parse.unquote(urllib.parse.urlparse(res['uri']).path)\n"
    "shutil.copy(src, out)\n";

// Playwright: render a page in headless Chromium and screenshot it.
static const char g_playwright_py[] =
    "import sys\n"
    "from playwright.sync_api import sync_playwright\n"
    "url, out = sys.argv[1], sys.argv[2]\n"
    "with sync_playwright() as p:\n"
    "    b = p.chromium.launch(args=['--no-sandbox'])\n"
    "    pg = b.new_page(viewport={'width': 1280, 'height': 900})\n"
    "    try:\n"
    "        pg.goto(url, wait_until='networkidle', timeout=45000)\n"
    "    except Exception:\n"
    "        pg.goto(url, wait_until='load', timeout=45000)\n"
    "    pg.screenshot(path=out, full_page=True)\n"
    "    b.close()\n";

static int capture_url(const char *url, const char *path) {
    char py[PATH_MAX];
    if (find_py("playwright", py, sizeof py)) return -1;
    const char *args[] = { url, path, NULL };
    return run_py_script(py, g_playwright_py, args);
}

static int capture_desktop(const char *path) {
    const char *way = getenv("WAYLAND_DISPLAY");
    char *p = (char *)path;
#define TRY(...) do { char *av[] = { __VA_ARGS__ }; \
        if (run_capture(av) == 0 && file_ok(path)) return 0; } while (0)
    if (way && *way) TRY("grim", p, NULL);
    TRY("gnome-screenshot", "-f", p, NULL);
    TRY("spectacle", "-b", "-n", "-o", p, NULL);
    TRY("scrot", "-o", p, NULL);
    TRY("maim", p, NULL);
    TRY("import", "-window", "root", p, NULL);
    {
        char py[PATH_MAX];
        if (find_py("gi", py, sizeof py) == 0) {
            const char *args[] = { path, NULL };
            if (run_py_script(py, g_portal_py, args) == 0 && file_ok(path)) return 0;
        }
    }
    {
        const char *d = getenv("DISPLAY");
        if (d && *d)
            TRY("ffmpeg", "-y", "-loglevel", "error", "-f", "x11grab",
                "-i", (char *)d, "-frames:v", "1", p, NULL);
    }
#undef TRY
    return -1;
}

static int tool_screenshot(const char *args, char **out) {
    char url[2048] = "", raw[PATH_MAX] = "", path[PATH_MAX] = "";
    agent_arg_str(args, "url", url, sizeof url);
    if (agent_arg_str(args, "path", raw, sizeof raw)) raw[0] = 0;
    if (raw[0] && agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = fmt_alloc("ERROR: path too long: %s", raw);
        return -1;
    }
    if (!path[0]) {
        const char *dir = getenv("XDG_RUNTIME_DIR");
        if (!dir || !*dir) dir = "/tmp";
        snprintf(path, sizeof path, "%s/kepler-shot-%d-%ld.png", dir, (int)getpid(), now_ms());
    }
    if (url[0] && strncmp(url, "http", 4)) {
        *out = fmt_alloc("ERROR: screenshot url must start with http:// or https://");
        return -1;
    }
    int rc = url[0] ? capture_url(url, path) : capture_desktop(path);
    if (rc || !file_ok(path)) {
        const char *why = url[0] ? "Playwright is not installed or the page failed to load"
                                 : "no screenshot backend worked (install grim/gnome-screenshot, or python3-gi for the GNOME portal)";
        *out = fmt_alloc("ERROR: screenshot failed: %s.", why);
        return -1;
    }
    *out = fmt_alloc("Screenshot saved to %s.\n" RT_IMG_OPEN "%s" RT_IMG_CLOSE, path, path);
    return 0;
}

// ---- dispatch --------------------------------------------------------------

int agent_tool_run(const char *name, const char *args, char **out) {
    if (out) *out = NULL;
    if (!name || !out) return -1;
    if (!strcmp(name, "read_file"))  return tool_read_file(args, out);
    if (!strcmp(name, "list_dir"))   return tool_list_dir(args, out);
    if (!strcmp(name, "view_image")) return tool_view_image(args, out);
    if (!strcmp(name, "write_file")) return tool_write_file(args, out);
    if (!strcmp(name, "run_command")) return tool_run_command(args, out);
    if (!strcmp(name, "screenshot")) return tool_screenshot(args, out);
    *out = fmt_alloc("ERROR: unknown tool \"%s\". Available: read_file, list_dir, view_image, write_file, run_command, screenshot.", name);
    return -1;
}
