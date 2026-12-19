// chat.c — tool-call parsing and dialect helpers for model output
// (prompt rendering lives in chat_render.c).
#include "chat.h"
#include "kl_util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- output buffer ---------------------------------------------------------

typedef KlBuf SB;

// ---- Gemma 4 DSL argument parser ------------------------------------------
// The body of a call/response is `{key:value,...}` with bare keys, <|"|>
// strings and JSON-shaped containers, translated into a JSON object.

typedef struct { const char *p; } G4Cur;
typedef G4Cur G4P;

static void g4_ws(G4Cur *c) {
    while (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r') c->p++;
}

static int g4p_str(SB *b, G4P *p) {
    if (strncmp(p->p, "<|\"|>", 5)) return -1;
    p->p += 5;
    if (kl_buf_c(b, '"')) return -1;
    while (*p->p && strncmp(p->p, "<|\"|>", 5)) {
        unsigned char c = (unsigned char)*p->p++;
        if (c == '"' || c == '\\') {
            if (kl_buf_c(b, '\\') || kl_buf_c(b, (char)c)) return -1;
        } else if (c < 0x20) {
            char e[7];
            snprintf(e, sizeof e, "\\u%04x", c);
            if (kl_buf_s(b, e)) return -1;
        } else if (kl_buf_c(b, (char)c)) {
            return -1;
        }
    }
    if (strncmp(p->p, "<|\"|>", 5)) return -1;
    p->p += 5;
    return kl_buf_c(b, '"');
}

static int g4p_key(SB *b, G4P *p) {
    g4_ws(p);
    const char *ks = p->p;
    while (*p->p && *p->p != ':' && *p->p != ',' && *p->p != '}') p->p++;
    const char *ke = p->p;
    while (ke > ks && (ke[-1] == ' ' || ke[-1] == '\t' || ke[-1] == '\n' || ke[-1] == '\r')) ke--;
    if (ke == ks || *p->p != ':') return -1;
    p->p++;
    if (kl_buf_c(b, '"')) return -1;
    for (const char *q = ks; q < ke; q++) {
        if ((*q == '"' || *q == '\\') && kl_buf_c(b, '\\')) return -1;
        if (kl_buf_c(b, *q)) return -1;
    }
    return kl_buf_s(b, "\":");
}

static int g4p_object(SB *b, G4P *p);

static int g4p_value(SB *b, G4P *p) {
    g4_ws(p);
    if (!strncmp(p->p, "<|\"|>", 5)) return g4p_str(b, p);
    if (*p->p == '{') return g4p_object(b, p);
    if (*p->p == '[') {
        p->p++;
        if (kl_buf_c(b, '[')) return -1;
        g4_ws(p);
        int first = 1;
        while (*p->p && *p->p != ']') {
            if (!first && kl_buf_c(b, ',')) return -1;
            first = 0;
            if (g4p_value(b, p)) return -1;
            g4_ws(p);
            if (*p->p == ',') { p->p++; g4_ws(p); }
            else break;
        }
        if (*p->p != ']') return -1;
        p->p++;
        return kl_buf_c(b, ']');
    }
    const char *s = p->p;
    while (*p->p && *p->p != ',' && *p->p != '}' && *p->p != ']') p->p++;
    const char *e = p->p;
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\n' || e[-1] == '\r')) e--;
    if (e == s) return kl_buf_s(b, "null");
    int numeric = 1;
    for (const char *q = s; q < e; q++) {
        char c = *q;
        if (!((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E')) {
            numeric = 0;
            break;
        }
    }
    if (numeric) return kl_buf_add(b, s, (size_t)(e - s));
    if ((e - s == 4 && !memcmp(s, "true", 4)) || (e - s == 5 && !memcmp(s, "false", 5)) ||
        (e - s == 4 && !memcmp(s, "null", 4)))
        return kl_buf_add(b, s, (size_t)(e - s));
    if (kl_buf_c(b, '"')) return -1;
    for (const char *q = s; q < e; q++) {
        if ((*q == '"' || *q == '\\') && kl_buf_c(b, '\\')) return -1;
        if (kl_buf_c(b, *q)) return -1;
    }
    return kl_buf_c(b, '"');
}

static int g4p_object(SB *b, G4P *p) {
    if (*p->p != '{') return -1;
    p->p++;
    if (kl_buf_c(b, '{')) return -1;
    g4_ws(p);
    int first = 1;
    while (*p->p && *p->p != '}') {
        if (!first && kl_buf_c(b, ',')) return -1;
        first = 0;
        if (g4p_key(b, p)) return -1;
        if (g4p_value(b, p)) return -1;
        g4_ws(p);
        if (*p->p == ',') { p->p++; g4_ws(p); }
        else break;
    }
    if (*p->p != '}') return -1;
    p->p++;
    return kl_buf_c(b, '}');
}

static const char *find_json_call(const char *s, const char **end) {
    for (const char *p = s; *p; p++) {
        if (*p != '{') continue;
        int depth = 0, instr = 0;
        const char *q = p;
        for (; *q; q++) {
            char c = *q;
            if (instr) { if (c == '\\' && q[1]) q++; else if (c == '"') instr = 0; continue; }
            if (c == '"') instr = 1;
            else if (c == '{') depth++;
            else if (c == '}' && --depth == 0) { q++; break; }
        }
        if (depth) return NULL;
        char *obj = kl_strndup(p, (size_t)(q - p));
        if (!obj) return NULL;
        int hit = 0;
        for (const char *nm = obj; (nm = strstr(nm, "\"name\"")) != NULL; nm++) {
            const char *v = nm + 6;
            while (*v == ' ' || *v == '\t' || *v == '\n' || *v == '\r') v++;
            if (*v == ':') { hit = 1; break; }
        }
        free(obj);
        if (hit) { *end = q; return p; }
    }
    return NULL;
}

// Pull "name" and "arguments" out of a {name,arguments} object.
static int call_from_json(const char *obj, size_t len, ChatToolCall *call) {
    char *o = kl_strndup(obj, len);
    if (!o) return -1;
    char *nm = strstr(o, "\"name\"");
    if (!nm) { free(o); return -1; }
    char *c = strchr(nm + 6, ':');
    if (!c) { free(o); return -1; }
    char *v = c + 1;
    while (*v == ' ') v++;
    if (*v != '"') { free(o); return -1; }
    char *e = v + 1;
    while (*e && *e != '"') { if (*e == '\\' && e[1]) e++; e++; }
    if (!*e) { free(o); return -1; }
    call->name = kl_strndup(v + 1, (size_t)(e - v - 1));
    if (!call->name) { free(o); return -1; }
    char *ar = strstr(e, "\"arguments\"");
    if (!ar) { call->args = strdup("{}"); free(o); return call->args ? 0 : -1; }
    char *ac = strchr(ar + 11, ':');
    if (!ac) { call->args = strdup("{}"); free(o); return call->args ? 0 : -1; }
    char *a = ac + 1;
    while (*a == ' ') a++;
    if (*a == '"') {
        // arguments given as a JSON string: keep its bytes as the object text
        char *ae = a + 1;
        SB sb = {0};
        sb.p = malloc(256); if (!sb.p) { free(o); return -1; }
        sb.cap = 256;
        while (*ae && *ae != '"') {
            char ch = *ae++;
            if (ch == '\\' && *ae) {
                char x = *ae++;
                if (x == 'n') ch = '\n'; else if (x == 't') ch = '\t'; else if (x == 'r') ch = '\r'; else ch = x;
            }
            if (kl_buf_c(&sb, ch)) { free(sb.p); free(o); return -1; }
        }
        call->args = sb.p;
        free(o);
        return 0;
    }
    if (*a != '{' && *a != '[') { call->args = strdup("{}"); free(o); return call->args ? 0 : -1; }
    char open = *a, close = (open == '{') ? '}' : ']';
    int depth = 0, instr = 0;
    const char *s0 = a;
    while (*a) {
        char ch = *a++;
        if (instr) { if (ch == '\\' && *a) a++; else if (ch == '"') instr = 0; continue; }
        if (ch == '"') instr = 1;
        else if (ch == open) depth++;
        else if (ch == close && --depth == 0) break;
    }
    if (depth) { free(o); return -1; }
    call->args = kl_strndup(s0, (size_t)(a - s0));
    free(o);
    return call->args ? 0 : -1;
}

const char *chat_mode_name(ChatMode m) {
    switch (m) {
    case CHAT_MODE_QWEN: return "qwen";
    case CHAT_MODE_GENERIC: return "generic";
    case CHAT_MODE_JSON: return "json";
    case CHAT_MODE_GEMMA4: return "gemma4";
    default: return "none";
    }
}

ChatMode chat_mode_parse(const char *s) {
    if (!s) return CHAT_MODE_NONE;
    if (!strcmp(s, "qwen")) return CHAT_MODE_QWEN;
    if (!strcmp(s, "generic")) return CHAT_MODE_GENERIC;
    if (!strcmp(s, "json")) return CHAT_MODE_JSON;
    if (!strcmp(s, "gemma4") || !strcmp(s, "gemma")) return CHAT_MODE_GEMMA4;
    return CHAT_MODE_NONE;
}

// Read one REPL message from `in`. A normal line is one message; a trailing
// backslash continues it. Inside a bracketed-paste block
// (ESC[200~ ... ESC[201~, enabled by the caller) newlines are literal, so a
// pasted article is one message instead of one message per line. The Enter
// after the block submits it.
#define PASTE_BEGIN "\x1b[200~"
#define PASTE_END   "\x1b[201~"

char *chat_read_message(FILE *in) {
    char *line = NULL;
    size_t lcap = 0;
    char *buf = NULL;
    size_t n = 0, cap = 0;
    int in_paste = 0;

#define MSG_ADD(s, m) do { \
        const char *_s = (s); size_t _m = (m); \
        if (n + _m + 1 > cap) { \
            size_t _c = (n + _m + 1) * 2; \
            char *_p = realloc(buf, _c); \
            if (!_p) { free(line); free(buf); return NULL; } \
            buf = _p; cap = _c; \
        } \
        memcpy(buf + n, _s, _m); n += _m; buf[n] = 0; \
    } while (0)

    for (;;) {
        ssize_t r = getline(&line, &lcap, in);
        if (r < 0) break;                     // EOF or EINTR (caller checks)
        while (r > 0 && (line[r - 1] == '\n' || line[r - 1] == '\r')) line[--r] = 0;

        const char *pb = strstr(line, PASTE_BEGIN);
        const char *pe = strstr(line, PASTE_END);
        if (!in_paste && !pb && !pe) {
            int cont = r > 0 && line[r - 1] == '\\';
            if (cont) line[--r] = 0;
            MSG_ADD(line, (size_t)r);
            if (!cont) break;
            MSG_ADD("\n", 1);
            continue;
        }

        const char *p = line;
        for (;;) {
            const char *b = strstr(p, PASTE_BEGIN);
            const char *e = strstr(p, PASTE_END);
            const char *m;
            int begin;
            if (b && (!e || b < e)) { m = b; begin = 1; }
            else if (e)             { m = e; begin = 0; }
            else                    { MSG_ADD(p, strlen(p)); break; }
            MSG_ADD(p, (size_t)(m - p));
            in_paste = begin;
            p = m + 6;
        }
        if (in_paste) MSG_ADD("\n", 1);
        else break;   // the newline that delivered this line was Enter
    }
    free(line);
    if (!buf) { buf = malloc(1); if (buf) buf[0] = 0; }
    if (buf) {
        while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) n--;
        buf[n] = 0;
    }
    return buf;
#undef MSG_ADD
}

const char *chat_tool_call_end(ChatMode m) {
    if (m == CHAT_MODE_QWEN) return "</tool_call>";
    if (m == CHAT_MODE_GEMMA4) return "<tool_call|>";
    return NULL;
}

// <|tool_call>call:name{key:value,...}<tool_call|> -> name + JSON arguments.
static int parse_gemma4_calls(const char *text, ChatToolCalls *out, char **clean) {
    out->v = NULL; out->n = 0;
    SB c = {0};
    c.p = malloc(256);
    if (!c.p) return -1;
    c.cap = 256; c.p[0] = 0;
    *clean = NULL;
    if (!text) { *clean = c.p; return 0; }
    const char *open = "<|tool_call>", *close = "<tool_call|>";
    const char *p = text;
    while (*p) {
        const char *s = strstr(p, open);
        if (!s) break;
        const char *blk = s + strlen(open);
        const char *e = strstr(blk, close);
        if (!e) break;                         // still streaming: keep the tail
        ChatToolCall call = {0};
        const char *q = blk;
        while (*q == ' ' || *q == '\n' || *q == '\t' || *q == '\r') q++;
        int ok = 0;
        if (!strncmp(q, "call:", 5)) {
            q += 5;
            const char *ns = q;
            while (q < e && *q != '{' && *q != ' ' && *q != '\n' && *q != '\t') q++;
            const char *ne = q;
            while (ne > ns && (ne[-1] == ' ' || ne[-1] == '\t')) ne--;
            while (q < e && *q != '{') q++;
            if (ne > ns) {
                call.name = kl_strndup(ns, (size_t)(ne - ns));
                SB ab = {0};
                ab.cap = 64;
                ab.p = malloc(64);
                int parsed = 0;
                if (call.name && ab.p) {
                    G4P gp = { q };
                    ab.p[0] = 0;
                    if (q < e && *q == '{' && g4p_object(&ab, &gp) == 0) {
                        while (gp.p < e && (*gp.p == ' ' || *gp.p == '\n' ||
                                            *gp.p == '\t' || *gp.p == '\r')) gp.p++;
                        parsed = gp.p == e;
                    }
                }
                if (parsed) { call.args = ab.p; ab.p = NULL; ok = 1; }
                free(ab.p);
            }
        }
        if (ok) {
            ChatToolCall *nv = realloc(out->v, sizeof(*nv) * (size_t)(out->n + 1));
            if (!nv) { free(call.name); free(call.args); free(c.p); return -1; }
            out->v = nv;
            out->v[out->n++] = call;
        } else {
            free(call.name);
            free(call.args);
        }
        if (kl_buf_add(&c, p, (size_t)(s - p))) { free(c.p); return -1; }
        p = e + strlen(close);
        if (*p == '\n') p++;
    }
    if (kl_buf_s(&c, p)) { free(c.p); return -1; }
    size_t a = 0, b = c.n;
    while (a < b && (c.p[a] == ' ' || c.p[a] == '\n' || c.p[a] == '\r' || c.p[a] == '\t')) a++;
    while (b > a && (c.p[b - 1] == ' ' || c.p[b - 1] == '\n' ||
                     c.p[b - 1] == '\r' || c.p[b - 1] == '\t')) b--;
    char *r = kl_strndup(c.p + a, b - a);
    free(c.p);
    if (!r) return -1;
    *clean = r;
    return 0;
}

int chat_parse_calls_mode(const char *text, ChatMode m, ChatToolCalls *out, char **clean) {
    if (m == CHAT_MODE_GEMMA4) return parse_gemma4_calls(text, out, clean);
    if (m != CHAT_MODE_JSON) return chat_parse_tool_calls(text, out, clean);
    out->v = NULL; out->n = 0;
    *clean = NULL;
    const char *end = NULL;
    const char *start = text ? find_json_call(text, &end) : NULL;
    if (!start) { *clean = strdup(text ? text : ""); return *clean ? 0 : -1; }
    ChatToolCall call = {0};
    if (call_from_json(start, (size_t)(end - start), &call)) { *clean = strdup(text); return *clean ? 0 : -1; }
    ChatToolCall *nv = malloc(sizeof(*nv));
    if (!nv) { free(call.name); free(call.args); return -1; }
    nv[0] = call;
    out->v = nv; out->n = 1;
    // Everything outside the call object is the leftover text.
    SB c = {0};
    c.p = malloc((size_t)(text == NULL ? 1 : strlen(text)) + 1);
    if (!c.p) return -1;
    size_t pre = (size_t)(text ? start - text : 0);
    memcpy(c.p, text ? text : "", pre); c.n = pre;
    const char *rest = text + (end - text);
    while (pre > 0 && (c.p[pre - 1] == ' ' || c.p[pre - 1] == '\n')) pre--;
    memcpy(c.p + pre, rest, strlen(rest) + 1);
    *clean = c.p;
    return 0;
}

// ---- tool-call parsing -----------------------------------------------------

// Parse "<function=NAME>...params...</function>" between p and end.
static int parse_function(const char *p, const char *end, ChatToolCall *call) {
    const char *fn = "<function=";
    while (p < end && (*p == '\n' || *p == ' ' || *p == '\r' || *p == '\t')) p++;
    if (strncmp(p, fn, strlen(fn))) return -1;
    const char *name0 = p + strlen(fn);
    const char *gt = memchr(name0, '>', (size_t)(end - name0));
    if (!gt) return -1;
    call->name = kl_strndup(name0, (size_t)(gt - name0));
    if (!call->name) return -1;

    SB a = {0};
    a.p = malloc(256); if (!a.p) return -1;
    a.cap = 256; a.p[0] = 0;
    const char *q = gt + 1;
    int first = 1;
    if (kl_buf_c(&a, '{')) { free(a.p); return -1; }
    for (;;) {
        const char *pp = strstr(q, "<parameter=");
        if (!pp || pp >= end) break;
        const char *pn0 = pp + strlen("<parameter=");
        const char *pgt = memchr(pn0, '>', (size_t)(end - pn0));
        if (!pgt) break;
        const char *pex = "</parameter>";
        const char *pe = strstr(pgt + 1, pex);
        if (!pe || pe > end) break;
        char *key = kl_strndup(pn0, (size_t)(pgt - pn0));
        if (!key) { free(a.p); return -1; }
        const char *v0 = pgt + 1;
        while (v0 < pe && (*v0 == '\n' || *v0 == ' ' || *v0 == '\r' || *v0 == '\t')) v0++;
        const char *v1 = pe;
        while (v1 > v0 && (v1[-1] == '\n' || v1[-1] == ' ' || v1[-1] == '\r' || v1[-1] == '\t')) v1--;
        if (!first) { if (kl_buf_c(&a, ',')) { free(key); free(a.p); return -1; } }
        first = 0;
        if (kl_buf_c(&a, '"') || kl_buf_s(&a, key) || kl_buf_s(&a, "\":\"")) { free(key); free(a.p); return -1; }
        for (const char *v = v0; v < v1; v++) {
            char c = *v;
            if (c == '"' || c == '\\') { if (kl_buf_c(&a, '\\')) { free(key); free(a.p); return -1; } }
            if (c == '\n') { if (kl_buf_s(&a, "\\n")) { free(key); free(a.p); return -1; } continue; }
            if (c == '\r') { if (kl_buf_s(&a, "\\r")) { free(key); free(a.p); return -1; } continue; }
            if (c == '\t') { if (kl_buf_s(&a, "\\t")) { free(key); free(a.p); return -1; } continue; }
            if (kl_buf_c(&a, c)) { free(key); free(a.p); return -1; }
        }
        if (kl_buf_c(&a, '"')) { free(key); free(a.p); return -1; }
        free(key);
        q = pe + strlen(pex);
    }
    if (kl_buf_c(&a, '}')) { free(a.p); return -1; }
    call->args = a.p;
    return 0;
}

// Split `text` into blocks at <tool_call>...</tool_call>; also accepts a bare
// <function=...></function> block for checkpoints that drop the outer tag.
int chat_parse_tool_calls(const char *text, ChatToolCalls *out, char **clean) {
    out->v = NULL; out->n = 0;
    SB c = {0};
    c.p = malloc(256); if (!c.p) return -1; c.cap = 256; c.p[0] = 0;
    *clean = NULL;
    if (!text) { *clean = c.p; return 0; }
    const char *open = "<tool_call>", *close = "</tool_call>";
    const char *p = text;
    while (*p) {
        const char *s = strstr(p, open);
        const char *fs = strstr(p, "<function=");
        int bare = 0;
        if (!s || (fs && fs < s)) { s = fs; bare = 1; }
        if (!s) break;
        const char *blk0 = s + (bare ? 0 : strlen(open));
        while (*blk0 == '\n' || *blk0 == ' ' || *blk0 == '\r' || *blk0 == '\t') blk0++;
        const char *e = bare ? strstr(blk0, "</function>") : strstr(blk0, close);
        if (!e) break;
        ChatToolCall call = {0};
        const char *fe = strstr(blk0, "</function>");
        if (fe && parse_function(blk0, fe, &call) == 0) {
            ChatToolCall *nv = realloc(out->v, sizeof(*nv) * (size_t)(out->n + 1));
            if (!nv) { free(call.name); free(call.args); break; }
            out->v = nv;
            out->v[out->n++] = call;
        }
        if (kl_buf_add(&c, p, (size_t)(s - p))) { free(c.p); return -1; }
        e += bare ? strlen("</function>") : strlen(close);
        p = e;
        if (*p == '\n') p++;
    }
    if (kl_buf_s(&c, p)) { free(c.p); return -1; }
    // Collapse whitespace the removal may leave behind at either end.
    size_t a = 0, b = c.n;
    while (a < b && (c.p[a] == ' ' || c.p[a] == '\n' || c.p[a] == '\r' || c.p[a] == '\t')) a++;
    while (b > a && (c.p[b - 1] == ' ' || c.p[b - 1] == '\n' || c.p[b - 1] == '\r' || c.p[b - 1] == '\t')) b--;
    char *r = kl_strndup(c.p + a, b - a);
    free(c.p);
    if (!r) return -1;
    *clean = r;
    return 0;
}

void chat_tool_calls_free(ChatToolCalls *tc) {
    if (!tc) return;
    for (int i = 0; i < tc->n; i++) { free(tc->v[i].name); free(tc->v[i].args); }
    free(tc->v);
    tc->v = NULL; tc->n = 0;
}
