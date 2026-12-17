#include "chat.h"
#include "think.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *dup_range(const char *s, size_t n) {
    char *r = malloc(n + 1);
    if (!r) return NULL;
    memcpy(r, s, n); r[n] = 0;
    return r;
}

// ---- output buffer ---------------------------------------------------------

typedef struct { char *p; size_t n, cap; } SB;

static int sb_add(SB *b, const char *s, size_t m) {
    if (b->n + m + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 256;
        while (b->n + m + 1 > nc) nc *= 2;
        char *np = realloc(b->p, nc);
        if (!np) return -1;
        b->p = np; b->cap = nc;
    }
    memcpy(b->p + b->n, s, m); b->n += m; b->p[b->n] = 0;
    return 0;
}
static int sb_s(SB *b, const char *s) { return sb_add(b, s, strlen(s)); }
static int sb_c(SB *b, char c) { return sb_add(b, &c, 1); }

// ---- rendering -------------------------------------------------------------

static const char *role_name(const char *r) {
    if (!r || !*r) return "user";
    if (!strcmp(r, "system") || !strcmp(r, "user") || !strcmp(r, "assistant")) return r;
    if (!strcmp(r, "tool")) return "user";   // ChatML carries results as user turns
    return "user";
}

// Drop a leading reasoning block from assistant history, mirroring
// think_strip_history(), so tool calls written after </antml:thinking> keep
// their place.
static char *history_content(const char *role, const char *content) {
    if (!content) return strdup("");
    if (strcmp(role, "assistant") != 0) return strdup(content);
    return think_strip_history(content);
}

// "<parameter=name>\nvalue\n</parameter>\n" for every member of the arguments
// object. Values are inserted raw: strings unquoted, objects/arrays as JSON,
// exactly like the model's own template does with `|tojson` for containers.
static int params_from_args(SB *b, const char *args) {
    if (!args || !*args) return 0;
    const char *p = args;
    while (*p && *p != '{') p++;
    if (*p != '{') return 0;
    p++;
    for (;;) {
        while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',') p++;
        if (*p == '}') break;
        if (*p != '"') return 0;
        char *key = NULL; size_t kn = 0, kc = 0;
        p++;
        while (*p && *p != '"') {
            char c = *p++;
            if (c == '\\' && *p) {
                char e = *p++;
                if (e == 'n') c = '\n'; else if (e == 't') c = '\t'; else if (e == 'r') c = '\r';
                else if (e == 'u' && p[0] && p[1] && p[2] && p[3]) {
                    char hb[5]; memcpy(hb, p, 4); hb[4] = 0; p += 4;
                    unsigned cp = (unsigned)strtoul(hb, NULL, 16);
                    char u[4] = {0};
                    int ul = (cp < 0x80) ? 1 : (cp < 0x800 ? 2 : 3);
                    if (ul == 1) u[0] = (char)cp;
                    else if (ul == 2) { u[1] = (char)(0x80 | (cp & 0x3F)); u[0] = (char)(0xC0 | (cp >> 6)); }
                    else { u[2] = (char)(0x80 | (cp & 0x3F)); u[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); u[0] = (char)(0xE0 | (cp >> 12)); }
                    if (sb_add(b, "\\u", 2)) { free(key); return -1; }
                    if (sb_add(b, hb, 4)) { free(key); return -1; }
                    (void)u; (void)ul;
                    continue;
                } else c = e;
            }
            if (kn + 1 >= kc) { kc = kc ? kc * 2 : 32; key = realloc(key, kc); if (!key) return -1; }
            key[kn++] = c;
        }
        if (*p == '"') p++;
        if (kn + 1 >= kc) { key = realloc(key, kc + 1); if (!key) return -1; }
        key[kn] = 0;
        while (*p == ' ' || *p == ':' || *p == '\n' || *p == '\r' || *p == '\t') p++;
        if (sb_s(b, "<parameter=") || sb_s(b, key) || sb_s(b, ">\n")) { free(key); return -1; }
        free(key);
        if (*p == '"') {
            p++;
            while (*p && *p != '"') {
                char c = *p++;
                if (c == '\\' && *p) {
                    // The template prints the parsed string, so JSON escapes
                    // are undone. \uXXXX survives as text: the tokenizer maps
                    // those bytes like any other input.
                    char e = *p++;
                    if (e == 'n') c = '\n'; else if (e == 't') c = '\t'; else if (e == 'r') c = '\r';
                    else if (e == 'u' && p[0] && p[1] && p[2] && p[3]) {
                        if (sb_s(b, "\\u") || sb_add(b, p, 4)) return -1;
                        p += 4; continue;
                    } else c = e;
                }
                if (sb_c(b, c)) return -1;
            }
            if (*p == '"') p++;
        } else {
            // number, true/false/null, object or array: copy the JSON span
            if (*p == '{' || *p == '[') {
                char open = *p, close = (open == '{') ? '}' : ']';
                int depth = 0, instr = 0;
                const char *s0 = p;
                while (*p) {
                    char c = *p++;
                    if (instr) { if (c == '\\' && *p) p++; else if (c == '"') instr = 0; continue; }
                    if (c == '"') instr = 1;
                    else if (c == open) depth++;
                    else if (c == close && --depth == 0) break;
                }
                if (sb_add(b, s0, (size_t)(p - s0))) return -1;
            } else {
                const char *s0 = p;
                while (*p && *p != ',' && *p != '}' && *p != ' ' && *p != '\n') p++;
                if (sb_add(b, s0, (size_t)(p - s0))) return -1;
            }
        }
        if (sb_s(b, "\n</parameter>\n")) return -1;
    }
    return 0;
}

// Render one assistant tool call the way the model's template replays it:
// <tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>
int chat_render_tool_call(char **out, const char *name, const char *args) {
    SB b = {0};
    if (sb_s(&b, "<tool_call>\n<function=") || sb_s(&b, name ? name : "") ||
        sb_s(&b, ">\n") || params_from_args(&b, args) ||
        sb_s(&b, "</function>\n</tool_call>")) { free(b.p); return -1; }
    *out = b.p;
    return 0;
}

static int render_qwen(SB *b, const ChatMsg *msgs, int n, const ChatTool *tools,
                       int ntools, int think) {
    int has_sys = n > 0 && msgs[0].role && !strcmp(msgs[0].role, "system");
    if (ntools > 0) {
        if (sb_s(b, "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>")) return -1;
        for (int i = 0; i < ntools; i++) {
            if (sb_s(b, "\n{\"type\":\"function\",\"function\":{") ||
                sb_s(b, "\"name\":\"") || sb_s(b, tools[i].name ? tools[i].name : "")) return -1;
            if (tools[i].description) {
                if (sb_s(b, "\",\"description\":\"") || sb_s(b, tools[i].description)) return -1;
            }
            if (sb_s(b, "\",\"parameters\":")) return -1;
            if (tools[i].spec) { if (sb_s(b, tools[i].spec)) return -1; }
            else if (sb_s(b, "{\"type\":\"object\",\"properties\":{}}")) return -1;
            if (sb_s(b, "}}")) return -1;
        }
        if (sb_s(b, "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                     "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n"
                     "value_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
                     "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
                     "<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...>"
                     "</function> block must be nested within <tool_call></tool_call> XML tags\n"
                     "- Required parameters MUST be specified\n"
                     "- You may provide optional reasoning for your function call in natural language BEFORE the "
                     "function call, but NOT after\n"
                     "- If there is no function call available, answer the question like normal with your current "
                     "knowledge and do not tell the user about function calls\n</IMPORTANT>")) return -1;
        if (has_sys && msgs[0].content && *msgs[0].content) {
            if (sb_s(b, "\n\n") || sb_s(b, msgs[0].content)) return -1;
        }
        if (sb_s(b, "<|im_end|>\n")) return -1;
        if (has_sys) msgs++, n--;
    } else if (has_sys) {
        if (sb_s(b, "<|im_start|>system\n") || sb_s(b, msgs[0].content ? msgs[0].content : "") ||
            sb_s(b, "<|im_end|>\n")) return -1;
        msgs++, n--;
    }

    // Index of the last non-tool user query: assistant turns after it keep
    // their reasoning block with a real generation prompt.
    int last_query = -1;
    for (int i = n - 1; i >= 0; i--) {
        if (msgs[i].role && !strcmp(msgs[i].role, "user")) { last_query = i; break; }
    }
    for (int i = 0; i < n; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        if (!strcmp(role, "tool")) {
            int prev_tool = i > 0 && msgs[i - 1].role && !strcmp(msgs[i - 1].role, "tool");
            if (!prev_tool && sb_s(b, "<|im_start|>user")) return -1;
            if (sb_s(b, "\n<tool_response>\n") || sb_s(b, msgs[i].content ? msgs[i].content : "") ||
                sb_s(b, "\n</tool_response>")) return -1;
            int next_tool = i + 1 < n && msgs[i + 1].role && !strcmp(msgs[i + 1].role, "tool");
            if (!next_tool && sb_s(b, "<|im_end|>\n")) return -1;
            continue;
        }
        char *content = history_content(role, msgs[i].content);
        if (!content) return -1;
        if (sb_s(b, "<|im_start|>") || sb_s(b, role) || sb_c(b, '\n')) { free(content); return -1; }
        if (!strcmp(role, "assistant")) {
            if (i > last_query)
                if (sb_s(b, THINK_OPEN "\n\n" THINK_CLOSE "\n\n")) { free(content); return -1; }
            if (sb_s(b, content)) { free(content); return -1; }
        } else if (sb_s(b, content)) { free(content); return -1; }
        free(content);
        if (sb_s(b, "<|im_end|>\n")) return -1;
    }
    if (sb_s(b, "<|im_start|>assistant\n")) return -1;
    if (sb_s(b, think ? THINK_OPEN "\n" : THINK_OPEN "\n\n" THINK_CLOSE "\n\n")) return -1;
    return 0;
}

static int render_generic(SB *b, const ChatMsg *msgs, int n, const ChatTool *tools,
                          int ntools, int think) {
    (void)think;
    if (ntools > 0) {
        if (sb_s(b, "Available functions (call with {\"name\":...,\"arguments\":{...}}):\n")) return -1;
        for (int i = 0; i < ntools; i++) {
            if (sb_s(b, "- ") || sb_s(b, tools[i].name ? tools[i].name : "") || sb_s(b, ": ") ||
                sb_s(b, tools[i].description ? tools[i].description : "") || sb_c(b, '\n')) return -1;
        }
        if (sb_s(b, "\n")) return -1;
    }
    for (int i = 0; i < n; i++) {
        const char *role = role_name(msgs[i].role);
        char *content = history_content(role, msgs[i].content);
        if (!content) return -1;
        if (sb_s(b, "<|im_start|>") || sb_s(b, role) || sb_c(b, '\n') || sb_s(b, content) ||
            sb_s(b, "<|im_end|>\n")) { free(content); return -1; }
        free(content);
    }
    if (sb_s(b, "<|im_start|>assistant\n")) return -1;
    return 0;
}

// ---- Gemma 4 DSL -----------------------------------------------------------
// The checkpoint's template writes tools in a small DSL: bare keys, strings
// delimited by <|"|>, declarations inside <|tool>...<tool|>, calls as
// <|tool_call>call:name{...}<tool_call|>, and results as
// <|tool_response>response:name{...}<tool_response|> appended to the same model
// turn. JSON Schema specs arrive as ordinary JSON, so translate them value by
// value; call arguments are translated back into JSON.

typedef struct { const char *p; } G4J;

static void g4j_ws(G4J *j) {
    while (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r') j->p++;
}

static int g4j_key(char *dst, size_t cap, G4J *j) {
    if (*j->p != '"') return -1;
    j->p++;
    size_t n = 0;
    while (*j->p && *j->p != '"') {
        char c = *j->p++;
        if (c == '\\' && *j->p) {
            char e = *j->p++;
            if (e == 'n') c = '\n'; else if (e == 't') c = '\t'; else if (e == 'r') c = '\r';
            else c = e;
        }
        if (n + 1 < cap) dst[n++] = c;
    }
    if (*j->p != '"') return -1;
    j->p++;
    dst[n] = 0;
    return 0;
}

static int g4j_value(SB *b, G4J *j, int upper);
static int g4j_string(SB *b, G4J *j, int upper) {
    if (*j->p != '"') return -1;
    j->p++;
    if (sb_s(b, "<|\"|>")) return -1;
    while (*j->p && *j->p != '"') {
        char c = *j->p++;
        if (c == '\\' && *j->p) {
            char e = *j->p++;
            if (e == 'n') c = '\n'; else if (e == 't') c = '\t'; else if (e == 'r') c = '\r';
            else if (e == 'u' && j->p[0] && j->p[1] && j->p[2] && j->p[3]) {
                char hb[5] = { j->p[0], j->p[1], j->p[2], j->p[3], 0 };
                unsigned cp = (unsigned)strtoul(hb, NULL, 16);
                j->p += 4;
                char u[3];
                int ul;
                if (cp < 0x80) { u[0] = (char)cp; ul = 1; }
                else if (cp < 0x800) { u[0] = (char)(0xC0 | (cp >> 6));
                                       u[1] = (char)(0x80 | (cp & 0x3F)); ul = 2; }
                else { u[0] = (char)(0xE0 | (cp >> 12));
                       u[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
                       u[2] = (char)(0x80 | (cp & 0x3F)); ul = 3; }
                if (sb_add(b, u, (size_t)ul)) return -1;
                continue;
            } else c = e;
        }
        if (upper && c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
        if (sb_c(b, c)) return -1;
    }
    if (*j->p != '"') return -1;
    j->p++;
    return sb_s(b, "<|\"|>");
}

static int g4j_value(SB *b, G4J *j, int upper) {
    g4j_ws(j);
    if (*j->p == '"') return g4j_string(b, j, upper);
    if (*j->p == '{') {
        j->p++;
        if (sb_c(b, '{')) return -1;
        g4j_ws(j);
        int first = 1;
        while (*j->p && *j->p != '}') {
            if (!first && sb_c(b, ',')) return -1;
            first = 0;
            char key[64];
            if (g4j_key(key, sizeof key, j)) return -1;
            g4j_ws(j);
            if (*j->p != ':') return -1;
            j->p++;
            if (sb_s(b, key) || sb_c(b, ':')) return -1;
            if (g4j_value(b, j, !strcmp(key, "type"))) return -1;
            g4j_ws(j);
            if (*j->p == ',') { j->p++; g4j_ws(j); }
            else break;
        }
        if (*j->p != '}') return -1;
        j->p++;
        return sb_c(b, '}');
    }
    if (*j->p == '[') {
        j->p++;
        if (sb_c(b, '[')) return -1;
        g4j_ws(j);
        int first = 1;
        while (*j->p && *j->p != ']') {
            if (!first && sb_c(b, ',')) return -1;
            first = 0;
            if (g4j_value(b, j, 0)) return -1;
            g4j_ws(j);
            if (*j->p == ',') { j->p++; g4j_ws(j); }
            else break;
        }
        if (*j->p != ']') return -1;
        j->p++;
        return sb_c(b, ']');
    }
    const char *s = j->p;
    while (*j->p && *j->p != ',' && *j->p != '}' && *j->p != ']' && *j->p != ' ' &&
           *j->p != '\n' && *j->p != '\t' && *j->p != '\r') j->p++;
    if (j->p == s) return -1;
    return sb_add(b, s, (size_t)(j->p - s));
}

static int g4_declaration(SB *b, const ChatTool *t) {
    if (sb_s(b, "<|tool>declaration:") || sb_s(b, t->name ? t->name : "")) return -1;
    if (sb_c(b, '{')) return -1;
    int comma = 0;
    if (t->description && *t->description) {
        if (sb_s(b, "description:<|\"|>") || sb_s(b, t->description) || sb_s(b, "<|\"|>")) return -1;
        comma = 1;
    }
    if (t->spec && *t->spec) {
        G4J j = { t->spec };
        g4j_ws(&j);
        if (*j.p == '{') {
            SB tmp = {0};
            int ok = g4j_value(&tmp, &j, 0) == 0;
            g4j_ws(&j);
            ok = ok && *j.p == 0;
            if (ok && tmp.n > 2) {
                if (comma && sb_c(b, ',')) { free(tmp.p); return -1; }
                if (sb_s(b, "parameters:") || sb_add(b, tmp.p, tmp.n)) { free(tmp.p); return -1; }
                comma = 1;
            }
            free(tmp.p);
        }
    }
    (void)comma;
    return sb_s(b, "}<tool|>");
}

// The body of a call/response: `{key:value,...}` with bare keys, <|"|> strings
// and JSON-shaped containers, translated into a JSON object.
typedef struct { const char *p; } G4P;

static void g4p_ws(G4P *p) {
    while (*p->p == ' ' || *p->p == '\t' || *p->p == '\n' || *p->p == '\r') p->p++;
}

static int g4p_str(SB *b, G4P *p) {
    if (strncmp(p->p, "<|\"|>", 5)) return -1;
    p->p += 5;
    if (sb_c(b, '"')) return -1;
    while (*p->p && strncmp(p->p, "<|\"|>", 5)) {
        unsigned char c = (unsigned char)*p->p++;
        if (c == '"' || c == '\\') {
            if (sb_c(b, '\\') || sb_c(b, (char)c)) return -1;
        } else if (c < 0x20) {
            char e[7];
            snprintf(e, sizeof e, "\\u%04x", c);
            if (sb_s(b, e)) return -1;
        } else if (sb_c(b, (char)c)) {
            return -1;
        }
    }
    if (strncmp(p->p, "<|\"|>", 5)) return -1;
    p->p += 5;
    return sb_c(b, '"');
}

static int g4p_value(SB *b, G4P *p) {
    g4p_ws(p);
    if (!strncmp(p->p, "<|\"|>", 5)) return g4p_str(b, p);
    if (*p->p == '{' || *p->p == '[') {
        char open = *p->p, close = open == '{' ? '}' : ']';
        p->p++;
        if (sb_c(b, open)) return -1;
        g4p_ws(p);
        int first = 1;
        while (*p->p && *p->p != close) {
            if (!first && sb_c(b, ',')) return -1;
            first = 0;
            if (open == '{') {
                g4p_ws(p);
                const char *ks = p->p;
                while (*p->p && *p->p != ':' && *p->p != ',' && *p->p != '}') p->p++;
                const char *ke = p->p;
                while (ke > ks && (ke[-1] == ' ' || ke[-1] == '\t' || ke[-1] == '\n')) ke--;
                if (ke == ks || *p->p != ':') return -1;
                p->p++;
                if (sb_c(b, '"')) return -1;
                for (const char *q = ks; q < ke; q++) {
                    if ((*q == '"' || *q == '\\') && sb_c(b, '\\')) return -1;
                    if (sb_c(b, *q)) return -1;
                }
                if (sb_s(b, "\":")) return -1;
            }
            if (g4p_value(b, p)) return -1;
            g4p_ws(p);
            if (*p->p == ',') { p->p++; g4p_ws(p); }
            else break;
        }
        if (*p->p != close) return -1;
        p->p++;
        return sb_c(b, close);
    }
    const char *s = p->p;
    while (*p->p && *p->p != ',' && *p->p != '}' && *p->p != ']') p->p++;
    const char *e = p->p;
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\n' || e[-1] == '\r')) e--;
    if (e == s) return sb_s(b, "null");
    int numeric = 1;
    for (const char *q = s; q < e; q++) {
        char c = *q;
        if (!((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E')) {
            numeric = 0;
            break;
        }
    }
    if (numeric) return sb_add(b, s, (size_t)(e - s));
    if ((e - s == 4 && !memcmp(s, "true", 4)) || (e - s == 5 && !memcmp(s, "false", 5)) ||
        (e - s == 4 && !memcmp(s, "null", 4)))
        return sb_add(b, s, (size_t)(e - s));
    if (sb_c(b, '"')) return -1;
    for (const char *q = s; q < e; q++) {
        if ((*q == '"' || *q == '\\') && sb_c(b, '\\')) return -1;
        if (sb_c(b, *q)) return -1;
    }
    return sb_c(b, '"');
}

static int g4p_object(SB *b, G4P *p) {
    if (*p->p != '{') return -1;
    p->p++;
    if (sb_c(b, '{')) return -1;
    g4p_ws(p);
    int first = 1;
    while (*p->p && *p->p != '}') {
        if (!first && sb_c(b, ',')) return -1;
        first = 0;
        g4p_ws(p);
        const char *ks = p->p;
        while (*p->p && *p->p != ':' && *p->p != ',' && *p->p != '}') p->p++;
        const char *ke = p->p;
        while (ke > ks && (ke[-1] == ' ' || ke[-1] == '\t' || ke[-1] == '\n')) ke--;
        if (ke == ks || *p->p != ':') return -1;
        p->p++;
        if (sb_c(b, '"')) return -1;
        for (const char *q = ks; q < ke; q++) {
            if ((*q == '"' || *q == '\\') && sb_c(b, '\\')) return -1;
            if (sb_c(b, *q)) return -1;
        }
        if (sb_s(b, "\":")) return -1;
        if (g4p_value(b, p)) return -1;
        g4p_ws(p);
        if (*p->p == ',') { p->p++; g4p_ws(p); }
        else break;
    }
    if (*p->p != '}') return -1;
    p->p++;
    return sb_c(b, '}');
}

// Split an assistant message into the names of its calls, in order.
char **chat_call_names(const char *text, ChatMode m, int *n) {
    if (n) *n = 0;
    if (!text || m != CHAT_MODE_GEMMA4) return NULL;
    char **v = NULL;
    int cnt = 0;
    const char *p = text;
    while ((p = strstr(p, "<|tool_call>")) != NULL) {
        p += strlen("<|tool_call>");
        while (*p == ' ' || *p == '\n' || *p == '\t') p++;
        if (strncmp(p, "call:", 5)) continue;
        p += 5;
        const char *s = p;
        while (*p && *p != '{' && *p != ' ' && *p != '\n' && *p != '\t') p++;
        if (p == s) continue;
        char *nm = dup_range(s, (size_t)(p - s));
        char **nv = realloc(v, sizeof *nv * (size_t)(cnt + 1));
        if (!nv || !nm) { free(nm); free(nv); break; }
        v = nv;
        v[cnt++] = nm;
    }
    if (n) *n = cnt;
    return v;
}

void chat_call_names_free(char **names, int n) {
    if (!names) return;
    for (int i = 0; i < n; i++) free(names[i]);
    free(names);
}

static int g4_tool_response(SB *b, const char *name, const char *content) {
    if (sb_s(b, "<|tool_response>response:") || sb_s(b, name && *name ? name : "unknown") ||
        sb_s(b, "{value:<|\"|>"))
        return -1;
    if (content) {
        for (const char *p = content; *p; p++)
            if (sb_c(b, *p)) return -1;
    }
    return sb_s(b, "<|\"|>}<tool_response|>");
}

static int g4_has_call(const char *s) {
    return s && strstr(s, "<|tool_call>") != NULL;
}

// Gemma 4 turn template: <bos>, an optional system turn (also carries tool
// declarations and the thinking switch), one <|turn>role\n...<turn|>\n block
// per message, then the model generation prompt. Tool results continue the
// model turn that issued the call, exactly like the checkpoint's template.
static int render_gemma4(SB *b, const ChatMsg *msgs, int n, const ChatTool *tools,
                         int ntools, int think) {
    if (sb_s(b, "<bos>")) return -1;
    int i = 0;
    int has_sys = n > 0 && msgs[0].role &&
                  (!strcmp(msgs[0].role, "system") || !strcmp(msgs[0].role, "developer"));
    if (has_sys || ntools > 0 || think) {
        if (sb_s(b, "<|turn>system\n")) return -1;
        if (think && sb_s(b, "<|think|>\n")) return -1;
        if (has_sys && msgs[0].content && sb_s(b, msgs[0].content)) return -1;
        for (int k = 0; k < ntools; k++)
            if (g4_declaration(b, &tools[k])) return -1;
        if (sb_s(b, "<turn|>\n")) return -1;
        if (has_sys) i = 1;
    }
    char **names = NULL;
    int nn = 0, used = 0;
    int open_turn = 0;      // a model turn is still accepting tool responses
    for (; i < n; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        const char *content = msgs[i].content ? msgs[i].content : "";
        if (!strcmp(role, "tool")) {
            const char *nm = used < nn ? names[used] : "unknown";
            used++;
            if (g4_tool_response(b, nm, content)) goto fail;
            open_turn = 1;
            continue;
        }
        chat_call_names_free(names, nn);
        names = NULL; nn = 0; used = 0;
        int is_model = !strcmp(role, "assistant");
        int calls = is_model && g4_has_call(content);
        if (!open_turn) {
            if (sb_s(b, "<|turn>") || sb_s(b, is_model ? "model" : role) || sb_c(b, '\n')) goto fail;
        }
        if (sb_s(b, content)) goto fail;
        if (calls) {
            names = chat_call_names(content, CHAT_MODE_GEMMA4, &nn);
            open_turn = 1;
        } else {
            if (sb_s(b, "<turn|>\n")) goto fail;
            open_turn = 0;
        }
    }
    chat_call_names_free(names, nn);
    if (!open_turn && sb_s(b, "<|turn>model\n")) return -1;
    return 0;
fail:
    chat_call_names_free(names, nn);
    return -1;
}

int chat_prompt_tool_results(const ChatMsg *msgs, int n, const char *const *names, int nn,
                             ChatMode m, char *out, size_t cap) {
    if (!msgs || n <= 0 || !out || cap == 0) return -1;
    if (m != CHAT_MODE_GEMMA4)
        return chat_prompt_mode(msgs, n, NULL, 0, m, 0, out, cap);
    if (!names || nn < 0) return -1;
    SB b = {0};
    b.p = malloc(256);
    b.cap = b.p ? 256 : 0;
    b.p[0] = 0;
    if (!b.p) return -1;
    int rc = 0;
    for (int i = 0; i < n; i++)
        if (g4_tool_response(&b, i < nn ? names[i] : "unknown",
                             msgs[i].content ? msgs[i].content : "")) { rc = -1; break; }
    if (rc || b.n + 1 > cap) { free(b.p); return -1; }
    memcpy(out, b.p, b.n + 1);
    free(b.p);
    return (int)b.n;
}

// Which dialect a model speaks, from its render of a trivial conversation.
ChatMode chat_detect_mode(const char *rendered) {
    if (!rendered) return CHAT_MODE_GENERIC;
    if (strstr(rendered, "<|turn>") && strstr(rendered, "<turn|>"))
        return CHAT_MODE_GEMMA4;
    if (strstr(rendered, "<|im_start|>") && strstr(rendered, "<|im_end|>"))
        return CHAT_MODE_QWEN;
    return CHAT_MODE_GENERIC;
}

int chat_prompt(const ChatMsg *msgs, int n, const ChatTool *tools, int ntools,
                int dialect_qwen, int think, char *out, size_t cap) {
    return chat_prompt_mode(msgs, n, tools, ntools,
                            dialect_qwen ? CHAT_MODE_QWEN : CHAT_MODE_GENERIC, think, out, cap);
}

static int render_generic_json(SB *b, const ChatMsg *msgs, int n, const ChatTool *tools, int ntools) {
    if (ntools > 0) {
        if (sb_s(b, "You have access to these functions. To call one, reply with ONLY a JSON object "
                    "of the form {\"name\":\"<function>\",\"arguments\":{...}} and nothing else. "
                    "To answer without a function, reply with plain text.\n\nFunctions:\n")) return -1;
        for (int i = 0; i < ntools; i++) {
            if (sb_s(b, "- ") || sb_s(b, tools[i].name ? tools[i].name : "")) return -1;
            if (tools[i].description) { if (sb_s(b, ": ") || sb_s(b, tools[i].description)) return -1; }
            if (tools[i].spec) { if (sb_s(b, "\n  schema: ") || sb_s(b, tools[i].spec)) return -1; }
            if (sb_c(b, '\n')) return -1;
        }
    }
    // Neutral role markers only: no ChatML tokens the checkpoint may not embed.
    for (int i = 0; i < n; i++) {
        const char *role = role_name(msgs[i].role);
        char *content = history_content(role, msgs[i].content);
        if (!content) return -1;
        if (sb_s(b, role) || sb_s(b, ": ") || sb_s(b, content) || sb_s(b, "\n\n")) { free(content); return -1; }
        free(content);
    }
    if (sb_s(b, "assistant: ")) return -1;
    return 0;
}

// Find one JSON object that carries a top-level "name" string. Returns the
// span of the outermost braces around it, or NULL.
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
        char *obj = dup_range(p, (size_t)(q - p));
        if (!obj) return NULL;
        int hit = strstr(obj, "\"name\"\"") != NULL || strstr(obj, "\"name\" ") != NULL;
        free(obj);
        if (hit) { *end = q; return p; }
    }
    return NULL;
}

// Pull "name" and "arguments" out of a {name,arguments} object.
static int call_from_json(const char *obj, size_t len, ChatToolCall *call) {
    char *o = dup_range(obj, len);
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
    call->name = dup_range(v + 1, (size_t)(e - v - 1));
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
            if (sb_c(&sb, ch)) { free(sb.p); free(o); return -1; }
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
    call->args = dup_range(s0, (size_t)(a - s0));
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

int chat_prompt_mode(const ChatMsg *msgs, int n, const ChatTool *tools, int ntools,
                     ChatMode m, int think, char *out, size_t cap) {
    if (m == CHAT_MODE_NONE) m = CHAT_MODE_QWEN;
    SB b = {0};
    b.p = calloc(1, 256);
    b.cap = b.p ? 256 : 0;
    if (!b.p) return -1;
    int rc;
    switch (m) {
    case CHAT_MODE_JSON: rc = render_generic_json(&b, msgs, n, tools, ntools); break;
    case CHAT_MODE_GENERIC: rc = render_generic(&b, msgs, n, tools, ntools, think); break;
    case CHAT_MODE_GEMMA4: rc = render_gemma4(&b, msgs, n, tools, ntools, think); break;
    default: rc = render_qwen(&b, msgs, n, tools, ntools, think); break;
    }
    if (rc || b.n + 1 > cap) { free(b.p); return -1; }
    memcpy(out, b.p, b.n + 1);
    free(b.p);
    return (int)b.n;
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
                call.name = dup_range(ns, (size_t)(ne - ns));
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
        if (sb_add(&c, p, (size_t)(s - p))) { free(c.p); return -1; }
        p = e + strlen(close);
        if (*p == '\n') p++;
    }
    if (sb_s(&c, p)) { free(c.p); return -1; }
    size_t a = 0, b = c.n;
    while (a < b && (c.p[a] == ' ' || c.p[a] == '\n' || c.p[a] == '\r' || c.p[a] == '\t')) a++;
    while (b > a && (c.p[b - 1] == ' ' || c.p[b - 1] == '\n' ||
                     c.p[b - 1] == '\r' || c.p[b - 1] == '\t')) b--;
    char *r = dup_range(c.p + a, b - a);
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
    c.cap = strlen(start) + (size_t)(start - text) + 2;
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
    const char *fn = "<function=", *pfe = "</function>";
    while (p < end && (*p == '\n' || *p == ' ' || *p == '\r' || *p == '\t')) p++;
    if (strncmp(p, fn, strlen(fn))) return -1;
    const char *name0 = p + strlen(fn);
    const char *gt = memchr(name0, '>', (size_t)(end - name0));
    if (!gt) return -1;
    call->name = dup_range(name0, (size_t)(gt - name0));
    if (!call->name) return -1;

    SB a = {0};
    a.p = malloc(256); if (!a.p) return -1;
    a.cap = 256; a.p[0] = 0;
    const char *q = gt + 1;
    int first = 1;
    if (sb_c(&a, '{')) { free(a.p); return -1; }
    for (;;) {
        const char *pp = strstr(q, "<parameter=");
        if (!pp || pp >= end) break;
        const char *pn0 = pp + strlen("<parameter=");
        const char *pgt = memchr(pn0, '>', (size_t)(end - pn0));
        if (!pgt) break;
        const char *pex = "</parameter>";
        const char *pe = strstr(pgt + 1, pex);
        if (!pe || pe > end) break;
        char *key = dup_range(pn0, (size_t)(pgt - pn0));
        if (!key) { free(a.p); return -1; }
        const char *v0 = pgt + 1;
        while (v0 < pe && (*v0 == '\n' || *v0 == ' ' || *v0 == '\r' || *v0 == '\t')) v0++;
        const char *v1 = pe;
        while (v1 > v0 && (v1[-1] == '\n' || v1[-1] == ' ' || v1[-1] == '\r' || v1[-1] == '\t')) v1--;
        if (!first) { if (sb_c(&a, ',')) { free(key); free(a.p); return -1; } }
        first = 0;
        if (sb_c(&a, '"') || sb_s(&a, key) || sb_s(&a, "\":\"")) { free(key); free(a.p); return -1; }
        for (const char *v = v0; v < v1; v++) {
            char c = *v;
            if (c == '"' || c == '\\') { if (sb_c(&a, '\\')) { free(key); free(a.p); return -1; } }
            if (c == '\n') { if (sb_s(&a, "\\n")) { free(key); free(a.p); return -1; } continue; }
            if (c == '\r') { if (sb_s(&a, "\\r")) { free(key); free(a.p); return -1; } continue; }
            if (c == '\t') { if (sb_s(&a, "\\t")) { free(key); free(a.p); return -1; } continue; }
            if (sb_c(&a, c)) { free(key); free(a.p); return -1; }
        }
        if (sb_c(&a, '"')) { free(key); free(a.p); return -1; }
        free(key);
        q = pe + strlen(pex);
    }
    (void)pfe;
    if (sb_c(&a, '}')) { free(a.p); return -1; }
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
        if (sb_add(&c, p, (size_t)(s - p))) { free(c.p); return -1; }
        e += bare ? strlen("</function>") : strlen(close);
        p = e;
        if (*p == '\n') p++;
    }
    if (sb_s(&c, p)) { free(c.p); return -1; }
    // Collapse whitespace the removal may leave behind at either end.
    size_t a = 0, b = c.n;
    while (a < b && (c.p[a] == ' ' || c.p[a] == '\n' || c.p[a] == '\r' || c.p[a] == '\t')) a++;
    while (b > a && (c.p[b - 1] == ' ' || c.p[b - 1] == '\n' || c.p[b - 1] == '\r' || c.p[b - 1] == '\t')) b--;
    char *r = dup_range(c.p + a, b - a);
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
