// chat_render.c — prompt rendering for the model dialects (ChatML, generic,
// JSON and Gemma 4 DSL); tool-call parsing lives in chat.c.
#include "chat.h"
#include "think.h"
#include "kl_util.h"
#include "kl_json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- output buffer ---------------------------------------------------------

typedef KlBuf SB;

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
                    if (kl_buf_add(b, "\\u", 2) || kl_buf_add(b, p, 4)) { free(key); return -1; }
                    p += 4;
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
        if (kl_buf_s(b, "<parameter=") || kl_buf_s(b, key) || kl_buf_s(b, ">\n")) { free(key); return -1; }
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
                        if (kl_buf_s(b, "\\u") || kl_buf_add(b, p, 4)) return -1;
                        p += 4; continue;
                    } else c = e;
                }
                if (kl_buf_c(b, c)) return -1;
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
                if (kl_buf_add(b, s0, (size_t)(p - s0))) return -1;
            } else {
                const char *s0 = p;
                while (*p && *p != ',' && *p != '}' && *p != ' ' && *p != '\n') p++;
                if (kl_buf_add(b, s0, (size_t)(p - s0))) return -1;
            }
        }
        if (kl_buf_s(b, "\n</parameter>\n")) return -1;
    }
    return 0;
}

// Render one assistant tool call the way the model's template replays it:
// <tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>
int chat_render_tool_call(char **out, const char *name, const char *args) {
    SB b = {0};
    if (kl_buf_s(&b, "<tool_call>\n<function=") || kl_buf_s(&b, name ? name : "") ||
        kl_buf_s(&b, ">\n") || params_from_args(&b, args) ||
        kl_buf_s(&b, "</function>\n</tool_call>")) { free(b.p); return -1; }
    *out = b.p;
    return 0;
}

static int json_arr_has(KlJsonCur arr, const char *key) {
    KlJsonCur c = arr;
    kl_json_ws(&c);
    if (c.p >= c.e || *c.p != '[') return 0;
    c.p++;
    for (;;) {
        kl_json_ws(&c);
        if (c.p >= c.e || *c.p == ']') return 0;
        char *s = kl_json_str(&c);
        if (!s) return 0;
        int hit = !strcmp(s, key);
        free(s);
        if (hit) return 1;
        kl_json_ws(&c);
        if (c.p < c.e && *c.p == ',') { c.p++; continue; }
        return 0;
    }
}

// One compact tool line for the Qwen system block:
//   read_file(path,offset?,limit?): Read file lines/PDF.
// The exact JSON schema stays in ChatTool for Gemma and the API; spelling it
// out token-by-token in every chat costs thousands of prompt tokens.
static int qwen_tool_line(SB *b, const ChatTool *t) {
    if (kl_buf_s(b, t->name ? t->name : "") || kl_buf_c(b, '(')) return -1;
    KlJsonCur root = { NULL, NULL }, props = { NULL, NULL }, req = { NULL, NULL };
    int has_props = 0, has_req = 0;
    if (t->spec && *t->spec) {
        root.p = t->spec;
        root.e = t->spec + strlen(t->spec);
        kl_json_ws(&root);
        if (root.p < root.e && *root.p == '{') {
            has_props = kl_json_member(root, "properties", &props) &&
                        props.p < props.e && *props.p == '{';
            has_req = kl_json_member(root, "required", &req);
        }
    }
    if (has_props) {
        KlJsonCur c = props;
        c.p++;   // '{'
        int first = 1;
        for (;;) {
            kl_json_ws(&c);
            if (c.p >= c.e || *c.p == '}') break;
            char *key = kl_json_str(&c);
            if (!key) return -1;
            kl_json_ws(&c);
            if (c.p >= c.e || *c.p != ':') { free(key); return -1; }
            c.p++;
            KlJsonCur val = c;
            const char *end = NULL;
            if (kl_json_skip(val.p, val.e, &end, 0)) { free(key); return -1; }
            val.e = end;
            c.p = end;
            KlJsonCur tv;
            char *ty = NULL;
            if (kl_json_member(val, "type", &tv)) ty = kl_json_str(&tv);
            int optional = !has_req || !json_arr_has(req, key);
            if ((!first && kl_buf_c(b, ',')) || kl_buf_s(b, key) ||
                (optional && kl_buf_c(b, '?'))) { free(key); free(ty); return -1; }
            first = 0;
            if (ty) {
                const char *st = !strcmp(ty, "integer") ? "int" :
                                 !strcmp(ty, "boolean") ? "bool" :
                                 !strcmp(ty, "array") ? "list" : NULL;
                if (st && (kl_buf_c(b, ':') || kl_buf_s(b, st))) { free(key); free(ty); return -1; }
            }
            free(key); free(ty);
            kl_json_ws(&c);
            if (c.p < c.e && *c.p == ',') c.p++;
            else if (c.p < c.e && *c.p == '}') break;
            else return -1;
        }
    }
    if (kl_buf_c(b, ')')) return -1;
    if (t->description && *t->description)
        if (kl_buf_s(b, ": ") || kl_buf_s(b, t->description)) return -1;
    return kl_buf_c(b, '\n');
}

static int render_qwen(SB *b, const ChatMsg *msgs, int n, const ChatTool *tools,
                       int ntools, int think) {
    int has_sys = n > 0 && msgs[0].role && !strcmp(msgs[0].role, "system");
    if (ntools > 0) {
        if (kl_buf_s(b, "<|im_start|>system\n# Tools\n<tools>\n")) return -1;
        for (int i = 0; i < ntools; i++)
            if (qwen_tool_line(b, &tools[i])) return -1;
        if (kl_buf_s(b, "</tools>\nCall tools only in this exact format, with all required "
                        "parameters and nothing after the call:\n"
                        "<tool_call>\n<function=NAME>\n<parameter=KEY>\nvalue\n"
                        "</parameter>\n</function>\n</tool_call>\n"
                        "If no tool is needed, answer normally without mentioning tools.")) return -1;
        if (has_sys && msgs[0].content && *msgs[0].content) {
            if (kl_buf_s(b, "\n\n") || kl_buf_s(b, msgs[0].content)) return -1;
        }
        if (kl_buf_s(b, "<|im_end|>\n")) return -1;
        if (has_sys) msgs++, n--;
    } else if (has_sys) {
        if (kl_buf_s(b, "<|im_start|>system\n") || kl_buf_s(b, msgs[0].content ? msgs[0].content : "") ||
            kl_buf_s(b, "<|im_end|>\n")) return -1;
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
            if (!prev_tool && kl_buf_s(b, "<|im_start|>user")) return -1;
            if (kl_buf_s(b, "\n<tool_response>\n") || kl_buf_s(b, msgs[i].content ? msgs[i].content : "") ||
                kl_buf_s(b, "\n</tool_response>")) return -1;
            int next_tool = i + 1 < n && msgs[i + 1].role && !strcmp(msgs[i + 1].role, "tool");
            if (!next_tool && kl_buf_s(b, "<|im_end|>\n")) return -1;
            continue;
        }
        char *content = history_content(role, msgs[i].content);
        if (!content) return -1;
        if (kl_buf_s(b, "<|im_start|>") || kl_buf_s(b, role) || kl_buf_c(b, '\n')) { free(content); return -1; }
        if (!strcmp(role, "assistant")) {
            if (i > last_query)
                if (kl_buf_s(b, THINK_OPEN "\n\n" THINK_CLOSE "\n\n")) { free(content); return -1; }
            if (kl_buf_s(b, content)) { free(content); return -1; }
        } else if (kl_buf_s(b, content)) { free(content); return -1; }
        free(content);
        if (kl_buf_s(b, "<|im_end|>\n")) return -1;
    }
    if (kl_buf_s(b, "<|im_start|>assistant\n")) return -1;
    if (kl_buf_s(b, think ? THINK_OPEN "\n" : THINK_OPEN "\n\n" THINK_CLOSE "\n\n")) return -1;
    return 0;
}

static int render_generic(SB *b, const ChatMsg *msgs, int n, const ChatTool *tools,
                          int ntools, int think) {
    (void)think;
    if (ntools > 0) {
        if (kl_buf_s(b, "Available functions (call with {\"name\":...,\"arguments\":{...}}):\n")) return -1;
        for (int i = 0; i < ntools; i++) {
            if (kl_buf_s(b, "- ") || kl_buf_s(b, tools[i].name ? tools[i].name : "") || kl_buf_s(b, ": ") ||
                kl_buf_s(b, tools[i].description ? tools[i].description : "") || kl_buf_c(b, '\n')) return -1;
        }
        if (kl_buf_s(b, "\n")) return -1;
    }
    for (int i = 0; i < n; i++) {
        const char *role = role_name(msgs[i].role);
        char *content = history_content(role, msgs[i].content);
        if (!content) return -1;
        if (kl_buf_s(b, "<|im_start|>") || kl_buf_s(b, role) || kl_buf_c(b, '\n') || kl_buf_s(b, content) ||
            kl_buf_s(b, "<|im_end|>\n")) { free(content); return -1; }
        free(content);
    }
    if (kl_buf_s(b, "<|im_start|>assistant\n")) return -1;
    return 0;
}

// ---- Gemma 4 DSL -----------------------------------------------------------
// The checkpoint's template writes tools in a small DSL: bare keys, strings
// delimited by <|"|>, declarations inside <|tool>...<tool|>, calls as
// <|tool_call>call:name{...}<tool_call|>, and results as
// <|tool_response>response:name{...}<tool_response|> appended to the same model
// turn. JSON Schema specs arrive as ordinary JSON, so translate them value by
// value; call arguments are translated back into JSON.

typedef struct { const char *p; } G4Cur;
typedef G4Cur G4J;
typedef G4Cur G4P;

static void g4_ws(G4Cur *c) {
    while (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r') c->p++;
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
    if (kl_buf_s(b, "<|\"|>")) return -1;
    while (*j->p && *j->p != '"') {
        char c = *j->p++;
        if (c == '\\' && *j->p) {
            char e = *j->p++;
            if (e == 'n') c = '\n'; else if (e == 't') c = '\t'; else if (e == 'r') c = '\r';
            else if (e == 'u') {
                unsigned cp;
                if (kl_hex4(j->p, &cp)) { c = e; }
                else {
                    j->p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && j->p[0] == '\\' && j->p[1] == 'u') {
                        unsigned lo;
                        if (kl_hex4(j->p + 2, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            j->p += 6;
                        }
                    }
                    char u[4];
                    size_t ul = kl_utf8_put(u, cp);
                    if (kl_buf_add(b, u, ul)) return -1;
                    continue;
                }
            } else c = e;
        }
        if (upper && c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
        if (kl_buf_c(b, c)) return -1;
    }
    if (*j->p != '"') return -1;
    j->p++;
    return kl_buf_s(b, "<|\"|>");
}

static int g4j_value(SB *b, G4J *j, int upper) {
    g4_ws(j);
    if (*j->p == '"') return g4j_string(b, j, upper);
    if (*j->p == '{') {
        j->p++;
        if (kl_buf_c(b, '{')) return -1;
        g4_ws(j);
        int first = 1;
        while (*j->p && *j->p != '}') {
            if (!first && kl_buf_c(b, ',')) return -1;
            first = 0;
            char key[64];
            if (g4j_key(key, sizeof key, j)) return -1;
            g4_ws(j);
            if (*j->p != ':') return -1;
            j->p++;
            if (kl_buf_s(b, key) || kl_buf_c(b, ':')) return -1;
            if (g4j_value(b, j, !strcmp(key, "type"))) return -1;
            g4_ws(j);
            if (*j->p == ',') { j->p++; g4_ws(j); }
            else break;
        }
        if (*j->p != '}') return -1;
        j->p++;
        return kl_buf_c(b, '}');
    }
    if (*j->p == '[') {
        j->p++;
        if (kl_buf_c(b, '[')) return -1;
        g4_ws(j);
        int first = 1;
        while (*j->p && *j->p != ']') {
            if (!first && kl_buf_c(b, ',')) return -1;
            first = 0;
            if (g4j_value(b, j, 0)) return -1;
            g4_ws(j);
            if (*j->p == ',') { j->p++; g4_ws(j); }
            else break;
        }
        if (*j->p != ']') return -1;
        j->p++;
        return kl_buf_c(b, ']');
    }
    const char *s = j->p;
    while (*j->p && *j->p != ',' && *j->p != '}' && *j->p != ']' && *j->p != ' ' &&
           *j->p != '\n' && *j->p != '\t' && *j->p != '\r') j->p++;
    if (j->p == s) return -1;
    return kl_buf_add(b, s, (size_t)(j->p - s));
}

static int g4_declaration(SB *b, const ChatTool *t) {
    if (kl_buf_s(b, "<|tool>declaration:") || kl_buf_s(b, t->name ? t->name : "")) return -1;
    if (kl_buf_c(b, '{')) return -1;
    int comma = 0;
    if (t->description && *t->description) {
        if (kl_buf_s(b, "description:<|\"|>") || kl_buf_s(b, t->description) || kl_buf_s(b, "<|\"|>")) return -1;
        comma = 1;
    }
    if (t->spec && *t->spec) {
        G4J j = { t->spec };
        g4_ws(&j);
        if (*j.p == '{') {
            SB tmp = {0};
            int ok = g4j_value(&tmp, &j, 0) == 0;
            g4_ws(&j);
            ok = ok && *j.p == 0;
            if (ok && tmp.n > 2) {
                if (comma && kl_buf_c(b, ',')) { free(tmp.p); return -1; }
                if (kl_buf_s(b, "parameters:") || kl_buf_add(b, tmp.p, tmp.n)) { free(tmp.p); return -1; }
                comma = 1;
            }
            free(tmp.p);
        }
    }
    return kl_buf_s(b, "}<tool|>");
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
        char *nm = kl_strndup(s, (size_t)(p - s));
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
    if (kl_buf_s(b, "<|tool_response>response:") || kl_buf_s(b, name && *name ? name : "unknown") ||
        kl_buf_s(b, "{value:<|\"|>"))
        return -1;
    if (content) {
        for (const char *p = content; *p; p++)
            if (kl_buf_c(b, *p)) return -1;
    }
    return kl_buf_s(b, "<|\"|>}<tool_response|>");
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
    if (kl_buf_s(b, "<bos>")) return -1;
    int i = 0;
    int has_sys = n > 0 && msgs[0].role &&
                  (!strcmp(msgs[0].role, "system") || !strcmp(msgs[0].role, "developer"));
    if (has_sys || ntools > 0 || think) {
        if (kl_buf_s(b, "<|turn>system\n")) return -1;
        if (think && kl_buf_s(b, "<|think|>\n")) return -1;
        if (has_sys && msgs[0].content && kl_buf_s(b, msgs[0].content)) return -1;
        for (int k = 0; k < ntools; k++)
            if (g4_declaration(b, &tools[k])) return -1;
        if (kl_buf_s(b, "<turn|>\n")) return -1;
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
            if (kl_buf_s(b, "<|turn>") || kl_buf_s(b, is_model ? "model" : role) || kl_buf_c(b, '\n')) goto fail;
        }
        if (kl_buf_s(b, content)) goto fail;
        if (calls) {
            names = chat_call_names(content, CHAT_MODE_GEMMA4, &nn);
            open_turn = 1;
        } else {
            if (kl_buf_s(b, "<turn|>\n")) goto fail;
            open_turn = 0;
        }
    }
    chat_call_names_free(names, nn);
    if (!open_turn && kl_buf_s(b, "<|turn>model\n")) return -1;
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
        if (kl_buf_s(b, "You have access to these functions. To call one, reply with ONLY a JSON object "
                    "of the form {\"name\":\"<function>\",\"arguments\":{...}} and nothing else. "
                    "To answer without a function, reply with plain text.\n\nFunctions:\n")) return -1;
        for (int i = 0; i < ntools; i++) {
            if (kl_buf_s(b, "- ") || kl_buf_s(b, tools[i].name ? tools[i].name : "")) return -1;
            if (tools[i].description) { if (kl_buf_s(b, ": ") || kl_buf_s(b, tools[i].description)) return -1; }
            if (tools[i].spec) { if (kl_buf_s(b, "\n  schema: ") || kl_buf_s(b, tools[i].spec)) return -1; }
            if (kl_buf_c(b, '\n')) return -1;
        }
    }
    // Neutral role markers only: no ChatML tokens the checkpoint may not embed.
    for (int i = 0; i < n; i++) {
        const char *role = role_name(msgs[i].role);
        char *content = history_content(role, msgs[i].content);
        if (!content) return -1;
        if (kl_buf_s(b, role) || kl_buf_s(b, ": ") || kl_buf_s(b, content) || kl_buf_s(b, "\n\n")) { free(content); return -1; }
        free(content);
    }
    if (kl_buf_s(b, "assistant: ")) return -1;
    return 0;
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
