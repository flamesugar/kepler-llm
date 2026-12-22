// serve_chat.c — generation endpoints for the HTTP server: Ollama
// /api/generate and /api/chat, OpenAI /v1/chat/completions, embeddings,
// inline JSON grammar, tool-call replay and the KV snapshot/prefix cache.
#include "serve_internal.h"
#include "think.h"
#include "jsongram.h"
#include "sampler.h"
#include "chat.h"
#include "vision.h"
#include "config.h"
#include "kl_util.h"
#include "net_util.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/socket.h>
#include <sys/stat.h>

#ifndef KEPLER_VERSION
#define KEPLER_VERSION "0.4.1"
#endif

// Prefix snapshot: the KV and recurrent state after the start of the last
// chat request. A follow-up request (a tool result, a new user turn) starts
// with that prefix, so it is restored instead of recomputed. One slot is
// enough for a live conversation and keeps the host RAM cost low; a request
// that starts elsewhere simply prefills from scratch. A stored prefix is
// never extended, so a later request cannot re-send a stale continuation.
static RtSnap *g_snap;
static int g_snap_junk;              // requests since the snapshot stopped matching
static int g_snap_tried_file;        // KLLM_SNAP_FILE was checked once

static void snap_set(RtSnap *s) {
    if (!s) return;
    rt_snapshot_free(g_snap);
    g_snap = s;
    // Opt-in persistence: restoring a prefix after a restart saves the whole
    // prompt prefill, but writing the file costs 0.1-0.3 s on 4B, so keep it
    // explicit. KLLM_SNAP_FILE alone is read-only (seed an existing cache).
    const char *path = getenv("KLLM_SNAP_FILE");
    const char *on = getenv("KLLM_SNAP_SAVE");
    if (!path || !*path || !on || *on == '0' || *on == 'n' || *on == 'N') return;
    if (rt_snapshot_save(s, path))
        fprintf(stderr, "serve: snapshot save %s failed\n", path);
}

// ---- disk prefix cache -----------------------------------------------------
//
// KLLM_PREFIX_DIR (or --prefix-cache DIR) keeps the KV state at the end of
// the system block: the system message plus the tool schemas. A new
// conversation that starts with the same block restores that state instead
// of re-encoding it, and the file survives a server restart. Names are
// content-addressed by (model, ctx, block text); loading verifies the model
// fingerprint and the exact token history, so a stale or colliding file just
// falls back to a normal prefill.

static const char *g_model_file;     // path from --model, part of the cache key
static char g_pfx_dir[PATH_MAX];     // "" = prefix cache disabled

static uint64_t fnv1a(uint64_t h, const void *p, size_t n) {
    const unsigned char *s = p;
    for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 0x100000001b3ull; }
    return h;
}

// Byte offset where the first user turn starts: everything before it is the
// part shared by every conversation with these system/tools.
static int prefix_cut(const char *text) {
    if (!text || !*text) return 0;
    const char *hit = !strncmp(text, "<|im_start|>", 12)
                          ? strstr(text, "<|im_start|>user\n")
                          : strstr(text, "user: ");
    return hit && hit > text ? (int)(hit - text) : 0;
}

// Leading tokens of `ids` that belong to the prefix. Encoding the bytes alone
// can differ from the full render at the seam; the common part is what is
// guaranteed to be identical for the next conversation too.
static int prefix_tokens(Runtime *rt, const char *text, int cut,
                         const int *ids, int n) {
    char *pre = malloc((size_t)cut + 1);
    int *pi = malloc(sizeof(int) * (size_t)n);
    if (!pre || !pi) { free(pre); free(pi); return 0; }
    memcpy(pre, text, (size_t)cut);
    pre[cut] = 0;
    int sn = rt_encode(rt, pre, pi, n);
    free(pre);
    if (sn <= 0) { free(pi); return 0; }
    int l = 0;
    while (l < sn && l < n && pi[l] == ids[l]) l++;
    free(pi);
    return l;
}

// Default location: $XDG_CACHE_HOME/kepler/prefix (or ~/.cache/...). A value
// of off/0/none disables the cache, anything else overrides the directory.
static void prefix_cache_init(void) {
    const char *e = getenv("KLLM_PREFIX_DIR");
    if (e && (!*e || !strcmp(e, "0") || !strcmp(e, "off") || !strcmp(e, "none")))
        return;
    if (e && *e) {
        snprintf(g_pfx_dir, sizeof g_pfx_dir, "%s", e);
    } else {
        const char *x = getenv("XDG_CACHE_HOME");
        if (x && *x)
            snprintf(g_pfx_dir, sizeof g_pfx_dir, "%s/kepler/prefix", x);
        else {
            const char *h = getenv("HOME");
            snprintf(g_pfx_dir, sizeof g_pfx_dir, "%s/.cache/kepler/prefix",
                     h && *h ? h : ".");
        }
    }
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", g_pfx_dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(tmp, 0700);
        *p = '/';
    }
    mkdir(tmp, 0700);
}

// Keep the directory bounded: one file per distinct system/tool block, oldest
// removed first once there are more than `keep`.
static void prefix_prune(const char *dir, int keep) {
    DIR *d = opendir(dir);
    if (!d) return;
    struct ent { char path[PATH_MAX]; time_t t; };
    struct ent *v = NULL;
    int n = 0, cap = 0;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strncmp(e->d_name, "pfx-", 4) != 0) continue;
        size_t l = strlen(e->d_name);
        if (l < 3 || strcmp(e->d_name + l - 3, ".kv") != 0) continue;
        char p[PATH_MAX];
        struct stat st;
        if (snprintf(p, sizeof p, "%s/%s", dir, e->d_name) >= (int)sizeof p) continue;
        if (stat(p, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            struct ent *np = realloc(v, sizeof *v * (size_t)nc);
            if (!np) break;
            v = np;
            cap = nc;
        }
        snprintf(v[n].path, sizeof v[n].path, "%s", p);
        v[n].t = st.st_mtime;
        n++;
    }
    closedir(d);
    while (n > keep) {
        int o = 0;
        for (int i = 1; i < n; i++) if (v[i].t < v[o].t) o = i;
        remove(v[o].path);
        v[o] = v[--n];
    }
    free(v);
}

static void iso8601(char *buf, size_t cap) {
    time_t t = time(NULL);
    struct tm *g = gmtime(&t);
    strftime(buf, cap, "%Y-%m-%dT%H:%M:%SZ", g);
}

// {"logit_bias":{"1234":5.0,"Paris":-2}} — numeric keys are token ids,
// non-numeric keys are encoded to ids. Bias is applied before top-k, so a
// large positive value can lift an otherwise unlikely token into the window.
#define SP_MAX_BIAS 256
static int j_get_logit_bias(const J *j, int *ids, float *vals, int max) {
    J v;
    int n = 0;
    if (j_find_key(j, "logit_bias", &v)) return 0;
    if (j_next(&v) != '{') return 0;
    while (v.s < v.end) {
        int c = j_peek(&v);
        if (c == '}') { v.s++; break; }
        if (c == ',') { v.s++; continue; }
        char *k = j_str(&v);
        if (!k) break;
        if (j_next(&v) != ':') { free(k); break; }
        int c2 = j_peek(&v);
        if (c2 != '-' && (c2 < '0' || c2 > '9')) { free(k); j_skip(&v); continue; }
        float b = strtof(v.s, NULL);
        j_skip(&v);
        char *ep = NULL;
        long id = strtol(k, &ep, 10);
        if (*k && ep && *ep == 0 && id >= 0) {
            if (n < max) { ids[n] = (int)id; vals[n] = b; n++; }
        } else {
            int tmp[16];
            int nt = rt_encode(g_rt, k, tmp, 16);
            for (int i = 0; i < nt && n < max; i++) { ids[n] = tmp[i]; vals[n] = b; n++; }
        }
        free(k);
    }
    return n;
}

static int http_stream_start(int fd) {
    int rc = swrite_s(fd,
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/x-ndjson\r\n"
        "Connection: close\r\n\r\n");
    if (!rc) g_status = 200;
    return rc;
}

// Think/session splitter: separates reasoning from the final answer, like
// Ollama. Streaming emits thinking chunks first, then content.
typedef struct {
    int state;   // 0 = before think, 1 = in think, 2 = after think
} ThinkSplit;

static void think_reset(ThinkSplit *ts) {
    ts->state = 0;
}

// Feed one generated piece. Calls cb_think / cb_content with the routed bytes.
// Think-tags are consumed and never emitted.
// The tokenizer emits these as single whole tokens, so each piece is classified
// atomically; no cross-piece scanning is needed.
static void think_feed(ThinkSplit *ts, const char *s, int len,
                       void (*cb_think)(void*, const char*, int),
                       void (*cb_content)(void*, const char*, int), void *ctx) {
    if (think_is_open(s, len)) {
        ts->state = 1;
        return;
    }
    if (think_is_close(s, len)) {
        ts->state = 2;
        return;
    }
    if (ts->state == 1) cb_think(ctx, s, len);
    else                cb_content(ctx, s, len);
}


typedef struct {
    int fd, chat, wire_oai;
    int aborted;                 // client closed the socket: stop generating
    const char *model, *created;
    const char *oai_id;
    long oai_ts;
    int calls;                   // reply carries tool calls: keep content out
    int wire_cpl;                // /completion SSE frames
} SinkCtx;

static int oai_chunk(int fd, const char *model, const char *id, long created,
                     const char *piece, int first, const char *finish);
static int ndjson_chunk(int fd, int chat, const char *model, const char *created,
                        const char *content, const char *thinking, int done, const char *reason,
                        int eval_count, uint64_t eval_ns,
                        int prompt_count, uint64_t prompt_ns, int cached);
static int cpl_chunk(int fd, const char *content, int final, int predicted,
                     int evaluated, uint64_t prompt_ns, uint64_t pred_ns);

static void sink_think(void *ctx, const char *s, int len) {
    SinkCtx *c = ctx;
    if (c->wire_oai) return; // OpenAI chat.completions has no thinking field
    char *buf = malloc((size_t)len + 1);
    if (!buf) return;
    memcpy(buf, s, (size_t)len); buf[len] = 0;
    if (ndjson_chunk(c->fd, c->chat, c->model, c->created, NULL, buf, 0, NULL,
                     0, 0, 0, 0, 0))
        c->aborted = 1;
    free(buf);
}

static void sink_content(void *ctx, const char *s, int len) {
    SinkCtx *c = ctx;
    // A tool-call reply sends its arguments as tool_calls deltas; any prose the
    // model wrote before the block would break the OpenAI client's parse of the
    // call arguments, so a call suppresses the content stream.
    if (c->wire_oai && c->calls) return;
    char *buf = malloc((size_t)len + 1);
    if (!buf) return;
    memcpy(buf, s, (size_t)len); buf[len] = 0;
    if (c->wire_cpl) {
        if (cpl_chunk(c->fd, buf, 0, 0, 0, 0, 0)) c->aborted = 1;
    } else if (c->wire_oai) {
        if (oai_chunk(c->fd, c->model, c->oai_id, c->oai_ts, buf, 0, NULL))
            c->aborted = 1;
    } else {
        if (ndjson_chunk(c->fd, c->chat, c->model, c->created, buf, NULL, 0, NULL,
                         0, 0, 0, 0, 0))
            c->aborted = 1;
    }
    free(buf);
}

static int ndjson_chunk(int fd, int chat, const char *model, const char *created,
                        const char *content, const char *thinking, int done, const char *reason,
                        int eval_count, uint64_t eval_ns,
                        int prompt_count, uint64_t prompt_ns, int cached) {
    char *b = NULL; size_t n = 0, cap = 0;
    char tmp[32];
    BUF_S(b, n, cap, "{\"model\":\"");
    json_escape_cat(&b, &n, &cap, model ? model : "");
    BUF_S(b, n, cap, "\",\"created_at\":\"");
    BUF_S(b, n, cap, created);
    if (chat) {
        BUF_S(b, n, cap, "\",\"message\":{\"role\":\"assistant\"");
        if (thinking) {
            BUF_S(b, n, cap, ",\"thinking\":\"");
            json_escape_cat(&b, &n, &cap, thinking);
            BUF_S(b, n, cap, "\"");
        }
        BUF_S(b, n, cap, ",\"content\":\"");
        json_escape_cat(&b, &n, &cap, content ? content : "");
        BUF_S(b, n, cap, "\"}");
    } else {
        BUF_S(b, n, cap, "\",\"response\":\"");
        json_escape_cat(&b, &n, &cap, content ? content : "");
        BUF_S(b, n, cap, "\"");
        if (thinking) {
            BUF_S(b, n, cap, ",\"thinking\":\"");
            json_escape_cat(&b, &n, &cap, thinking);
            BUF_S(b, n, cap, "\"");
        }
    }
    BUF_S(b, n, cap, ",\"done\":");
    BUF_S(b, n, cap, done ? "true" : "false");
    if (done && reason) {
        BUF_S(b, n, cap, ",\"done_reason\":\"");
        BUF_S(b, n, cap, reason);
        BUF_S(b, n, cap, "\"");
    }
    BUF_S(b, n, cap, ",\"eval_count\":");
    snprintf(tmp, sizeof tmp, "%d", eval_count); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"eval_duration\":");
    snprintf(tmp, sizeof tmp, "%llu", (unsigned long long)eval_ns); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"prompt_eval_count\":");
    snprintf(tmp, sizeof tmp, "%d", prompt_count); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"prompt_eval_duration\":");
    snprintf(tmp, sizeof tmp, "%llu", (unsigned long long)prompt_ns); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"cached_tokens\":");
    snprintf(tmp, sizeof tmp, "%d", cached); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, "}\n");
    int w = swrite(fd, b, n);
    free(b);
    return w;
}

static int has_stop(char *resp, size_t len, char **stop, int nstop) {
    for (int i = 0; i < nstop; i++) {
        size_t sl = strlen(stop[i]);
        if (sl && len >= sl && !memcmp(resp + len - sl, stop[i], sl)) return i;
    }
    return -1;
}

// Chat template mode for tool requests. "auto" picks by model name: small
// checkpoints trained without the XML tool format get the JSON fallback,
// everything else the Qwen ChatML dialect it was trained on. A model name can
// be forced with `serve --chat-mode qwen|json|generic`.
static ChatMode g_chat_mode = CHAT_MODE_NONE;
static const char *g_chat_auto = "auto";
static int g_chat_mode_auto = 1;
static ChatMode g_chat_detected = CHAT_MODE_QWEN;   // set at startup from the template

static ChatMode chat_mode_for(const char *model) {
    if (!g_chat_mode_auto) return g_chat_mode;
    (void)model;
    return g_chat_detected;
}

void serve_chat_set_mode_arg(const char *arg) {
    g_chat_auto = arg ? arg : "auto";
}

void serve_chat_init(const char *model_file, Runtime *rt) {
    g_model_file = model_file;
    prefix_cache_init();
    if (strcmp(g_chat_auto, "auto")) {
        g_chat_mode = chat_mode_parse(g_chat_auto);
        g_chat_mode_auto = 0;
    } else {
        // Auto: ask the tokenizer's own template how it renders ChatML.
        ChatMsg one[1] = {{"user", "hi"}};
        char probe[4096];
        g_chat_detected = CHAT_MODE_GENERIC;
        if (rt_chat_prompt(rt, one, 1, probe, sizeof probe, 0) > 0)
            g_chat_detected = chat_detect_mode(probe);
    }
}

void serve_chat_shutdown(void) {
    rt_snapshot_free(g_snap);
    g_snap = NULL;
}

const char *serve_prefix_dir(void) {
    return g_pfx_dir[0] ? g_pfx_dir : NULL;
}

// ---- OpenAI-compatible wire format (/v1/chat/completions) ----
static long unix_now(void) { return (long)time(NULL); }

#include "tools_call.c"


static int oai_tool_chunks(int fd, const char *model, const char *id, long created,
                           const char *call_id_prefix, const ChatToolCalls *tc);

static int oai_sse_start(int fd) {
    int rc = swrite_s(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          "Cache-Control: no-cache\r\nConnection: close\r\n\r\n");
    if (!rc) g_status = 200;
    return rc;
}

static int oai_chunk(int fd, const char *model, const char *id, long created,
                     const char *piece, int first, const char *finish) {
    char *b = NULL; size_t n = 0, cap = 0; char tmp[64];
    BUF_S(b, n, cap, "data: {\"id\":\"chatcmpl-");
    BUF_S(b, n, cap, id);
    BUF_S(b, n, cap, "\",\"object\":\"chat.completion.chunk\",\"created\":");
    snprintf(tmp, sizeof tmp, "%ld", created); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"model\":\"");
    json_escape_cat(&b, &n, &cap, model ? model : "");
    BUF_S(b, n, cap, "\",\"choices\":[{\"index\":0,\"delta\":{");
    int wrote = 0;
    if (first) { BUF_S(b, n, cap, "\"role\":\"assistant\""); wrote = 1; }
    if (piece && *piece) {
        if (wrote) BUF_S(b, n, cap, ",");
        BUF_S(b, n, cap, "\"content\":\"");
        json_escape_cat(&b, &n, &cap, piece);
        BUF_S(b, n, cap, "\"");
    }
    BUF_S(b, n, cap, "},\"finish_reason\":");
    if (finish) { BUF_S(b, n, cap, "\""); BUF_S(b, n, cap, finish); BUF_S(b, n, cap, "\""); }
    else BUF_S(b, n, cap, "null");
    BUF_S(b, n, cap, "}]}\n\n");
    int w = swrite(fd, b, n);
    free(b);
    return w;
}

static int oai_reply(int fd, const char *model, const char *id, long created,
                     const char *resp, const char *finish, int ntok, int gen,
                     const ChatToolCalls *tc) {
    char *b = NULL; size_t n = 0, cap = 0; char tmp[64];
    BUF_S(b, n, cap, "{\"id\":\"chatcmpl-"); BUF_S(b, n, cap, id);
    BUF_S(b, n, cap, "\",\"object\":\"chat.completion\",\"created\":");
    snprintf(tmp, sizeof tmp, "%ld", created); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"model\":\"");
    json_escape_cat(&b, &n, &cap, model ? model : "");
    BUF_S(b, n, cap, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
    json_escape_cat(&b, &n, &cap, resp ? resp : "");
    BUF_S(b, n, cap, "\"");
    if (tc && tc->n > 0) {
        if (oai_tool_calls_json(&b, &n, &cap, tc)) return -1;
    }
    BUF_S(b, n, cap, "},\"finish_reason\":\""); BUF_S(b, n, cap, finish); BUF_S(b, n, cap, "\"}]");
    BUF_S(b, n, cap, ",\"usage\":{\"prompt_tokens\":");
    snprintf(tmp, sizeof tmp, "%d", ntok); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"completion_tokens\":");
    snprintf(tmp, sizeof tmp, "%d", gen); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"total_tokens\":");
    snprintf(tmp, sizeof tmp, "%d", ntok + gen); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, "}}\n");
    char head[256];
    snprintf(head, sizeof head,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", n);
    int w = swrite_s(fd, head) || swrite(fd, b, n);
    free(b);
    return w;
}

// Vocabulary view used by the JSON mask. Scanning all 248k tokens every step is
// too slow, so tokens are bucketed by first byte and, inside strings, a single
// precomputed bit says "contains no quote, backslash or control byte" — such a
// token can never leave the string state, so it is always allowed there.
typedef struct {
    int nv;
    unsigned char *allow, *safe;
    const unsigned char **tb;
    int *tl;
    unsigned *boff;        // 257 counting-sort offsets
    int *ord;              // token ids ordered by first byte
    int eog[16], neog;
    int last_st;           // previous grammar state (string fast path)
} JsonMask;

static void jm_free(JsonMask *m) {
    if (!m) return;
    free(m->allow); free(m->safe); free(m->boff); free(m->ord);
    free(m);
}

static JsonMask *jm_new(Runtime *rt) {
    int nv = rt_n_vocab(rt);
    JsonMask *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->nv = nv;
    m->allow = malloc((size_t)nv);
    m->safe = malloc((size_t)nv);
    m->tb = malloc(sizeof(*m->tb) * (size_t)nv);
    m->tl = malloc(sizeof(*m->tl) * (size_t)nv);
    m->boff = calloc(257, sizeof(*m->boff));
    m->ord = malloc(sizeof(*m->ord) * (size_t)nv);
    if (!m->allow || !m->safe || !m->tb || !m->tl || !m->boff || !m->ord) { jm_free(m); return NULL; }

    for (int i = 0; i < nv; i++) {
        m->tl[i] = rt_token_bytes(rt, i, &m->tb[i]);
        int safe = m->tl[i] > 0;
        for (int k = 0; safe && k < m->tl[i]; k++) {
            unsigned char c = m->tb[i][k];
            if (c < 0x20 || c == '"' || c == '\\') safe = 0;
        }
        m->safe[i] = (unsigned char)safe;
        if (m->tl[i] > 0) m->boff[m->tb[i][0] + 1]++;
    }
    for (int b = 0; b < 256; b++) m->boff[b + 1] += m->boff[b];
    unsigned *cur = malloc(sizeof(*cur) * 256);
    if (!cur) { jm_free(m); return NULL; }
    memcpy(cur, m->boff, sizeof(*cur) * 256);
    for (int i = 0; i < nv; i++)
        if (m->tl[i] > 0) m->ord[cur[m->tb[i][0]]++] = i;
    free(cur);
    for (int i = 0; i < nv && m->neog < 16; i++)
        if (rt_is_eog(rt, i)) m->eog[m->neog++] = i;
    m->last_st = -1;
    return m;
}

static inline int jm_test(const JsonGram *g, const JsonMask *m, int i) {
    JsonGram t = *g;
    return jgram_feed(&t, m->tb[i], m->tl[i]) == 0;
}

// Mask every token that would break the JSON document. EOG is allowed only
// once a complete top-level value exists.
static void jm_apply(const JsonGram *g, Runtime *rt, JsonMask *m) {
    // A complete document ends the turn: the only legal continuation is EOG.
    // This also stops models that would otherwise pad the tail with spaces.
    if (jgram_complete(g)) {
        memset(m->allow, 0, (size_t)m->nv);
        for (int k = 0; k < m->neog; k++) m->allow[m->eog[k]] = 1;
        m->last_st = g->st;
        return;
    }
    // While we stay inside a string the allowed set cannot change: every token
    // without a quote/backslash/control byte is legal and transitions nowhere.
    if (g->st == JG_STR && m->last_st == JG_STR) return;
    m->last_st = g->st;

    memcpy(m->allow, m->safe, (size_t)m->nv);      // fast path for string states
    if (g->st != JG_STR) {
        memset(m->allow, 0, (size_t)m->nv);
        for (int b = 0; b < 256; b++) {
            if (!jgram_can_byte(g, b)) continue;
            for (unsigned k = m->boff[b]; k < m->boff[b + 1]; k++) {
                int i = m->ord[k];
                m->allow[i] = (unsigned char)jm_test(g, m, i);
            }
        }
    } else {
        // Only tokens that can close the string or inject an escape need work.
        for (int i = 0; i < m->nv; i++)
            if (!m->safe[i] && m->tl[i] > 0) m->allow[i] = (unsigned char)jm_test(g, m, i);
    }
    for (int k = 0; k < m->neog; k++) m->allow[m->eog[k]] = 0;   // not complete yet
}

// Encode `text` and bring the KV/state cache up to it, reusing the longest
// prefix that is already there. Returns 0 and fills *ids (caller frees), *n,
// *cached, *prefill_ns; a 1 means the context is too small or the server is
// stopping and the caller should return 0 without writing another reply.
typedef struct {
    int n;          // prompt tokens
    int cached;     // tokens already resident when the call started
    uint64_t prefill_ns;
} GenStart;

// Why a prompt did not fit the context: told apart during encoding. `rt_encode`
// fails both when the text needs more ids than the context and when the id
// buffer is too small, so a probe with a growing buffer reports the real size.
static int encode_inferred(Runtime *rt, const char *text, int **ids_out) {
    size_t cap = 4;
    for (;;) {
        int *v = malloc(sizeof(int) * cap);
        if (!v) return -1;
        int n = rt_encode(rt, text, v, (int)cap);
        if (n >= 0) { *ids_out = v; return n; }
        free(v);
        if (cap > (size_t)1 << 22) return -1;
        cap *= 2;
    }
}

// A client that timed out, pressed Ctrl+C or was closed sends FIN on its
// request socket. While prefill runs no response bytes are written, so without
// an explicit check the worker would keep computing a request nobody waits
// for. The request was already read completely, so readable data or EOF here
// means the client is gone (a pipelined request is not expected on this wire).
static int fd_client_gone(int fd) {
    if (fd < 0) return 0;
    struct pollfd p = { fd, POLLIN, 0 };
    int r = poll(&p, 1, 0);
    if (r <= 0) return 0;
    if (p.revents & (POLLHUP | POLLERR | POLLNVAL)) return 1;
    if (p.revents & POLLIN) {
        char c;
        ssize_t n = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return 1;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
            return 1;
    }
    return 0;
}

// Prefill in bounded chunks so a gone client cancels a long prompt quickly.
// Returns 0 on success, 1 when the client/server aborted, -1 on runtime error.
static int prefill_checked(Runtime *rt, const int *ids, int n, int fd) {
    const int chunk = 64;
    for (int off = 0; off < n; off += chunk) {
        if (g_done || fd_client_gone(fd)) return 1;
        int k = n - off < chunk ? n - off : chunk;
        if (rt_prefill(rt, ids + off, k)) return -1;
    }
    return 0;
}

// An image prompt cannot use the text prefix/snapshot path: the pad positions
// depend on the image. Reset, feed text+images in order, and leave the logits
// on the last token so sampling can start.
static int generation_prepare_vision(Runtime *rt, const char *text, int **ids_out, GenStart *gs) {
    rt_reset(rt);
    uint64_t t0 = serve_now_ns();
    if (rt_feed_vision(rt, g_vis, text)) return -1;
    *ids_out = NULL;
    gs->n = rt_pos(rt);
    gs->cached = 0;
    gs->prefill_ns = serve_now_ns() - t0;
    return 0;
}

static int generation_prepare(int fd, Runtime *rt, const char *text, int **ids_out, GenStart *gs) {
    if (strstr(text, RT_IMG_OPEN)) {
        if (serve_vision_ensure(rt)) {
            http_reply(fd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"this server has no vision model; start it with --mmproj FILE\"}}\n");
            return 1;
        }
        if (generation_prepare_vision(rt, text, ids_out, gs)) {
            http_reply(fd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"image input failed\"}}\n");
            return 1;
        }
        return 0;
    }
    int n_ctx = rt_n_ctx(rt);
    int *ids = malloc(sizeof(int) * (size_t)n_ctx);
    if (!ids) return -1;
    int n = rt_encode(rt, text, ids, n_ctx);
    if (n < 0) {
        // Encoding only fails when the text needs more ids than the buffer:
        // a counter capped at the context tells how far over it goes.
        int *v = NULL;
        int need = encode_inferred(rt, text, &v);
        free(v);
        free(ids);
        char b[256];
        snprintf(b, sizeof b,
                 "{\"error\":\"prompt does not fit the %d-token context (more than %d tokens); "
                 "raise the model ctx or shorten the prompt\"}\n",
                 n_ctx, need > 0 ? need : n_ctx);
        http_reply(fd, 413, "Payload Too Large", b);
        return 1;
    }

    int cached = rt_reusable_prefix(rt, ids, n);
    if (!g_snap && !g_snap_tried_file) {
        g_snap_tried_file = 1;
        const char *path = getenv("KLLM_SNAP_FILE");
        if (path && *path) {
            g_snap = rt_snapshot_load(rt, path);
            if (!g_snap)
                fprintf(stderr, "serve: snapshot %s ignored (missing or incompatible)\n", path);
        }
    }
    if (g_snap) {
        int sl = rt_snapshot_match(g_snap, ids, n);
        if (sl > cached) {
            if (rt_restore(rt, g_snap) == 0) { cached = sl; g_snap_junk = 0; }
            else rt_snapshot_free(g_snap), g_snap = NULL;
        } else if (!sl && cached < n) {
            // The live session diverged from the stored prefix (an agent
            // trimmed its history): drop the snapshot so this request and the
            // next one pay exactly one prefill, not this one plus a restore.
            if (++g_snap_junk >= 2) { rt_snapshot_free(g_snap); g_snap = NULL; g_snap_junk = 0; }
        }
    }
    // Disk prefix cache: only when the live KV does not already cover the
    // system block (first request after a restart, or a fresh conversation).
    const char *pdir = g_pfx_dir[0] ? g_pfx_dir : NULL;
    int pcut = 0, plen = 0;
    char ppath[PATH_MAX];
    ppath[0] = 0;
    if (pdir && *pdir) {
        pcut = prefix_cut(text);
        if (pcut > 0) {
            plen = prefix_tokens(rt, text, pcut, ids, n);
            if (plen > 0) {
                uint64_t h = 0xcbf29ce484222325ull;
                const char *mf = g_model_file ? g_model_file : "";
                h = fnv1a(h, mf, strlen(mf));
                int ctx = rt_n_ctx(rt);
                h = fnv1a(h, &ctx, sizeof ctx);
                h = fnv1a(h, text, (size_t)pcut);
                snprintf(ppath, sizeof ppath, "%s/pfx-%016llx.kv", pdir,
                         (unsigned long long)h);
                if (plen > cached) {
                    struct stat st;
                    if (stat(ppath, &st) == 0 && S_ISREG(st.st_mode)) {
                        RtSnap *ps = rt_snapshot_load(rt, ppath);
                        if (ps) {
                            int ml = rt_snapshot_match(ps, ids, n);
                            if (ml > cached && rt_restore(rt, ps) == 0)
                                cached = ml;
                            rt_snapshot_free(ps);
                        } else {
                            // Torn or from another build: drop it so this
                            // request can rebuild a good one.
                            remove(ppath);
                        }
                    }
                }
            }
        }
    }
    int cached_start = cached;   // tokens already resident when the call began
    if (!cached) rt_reset(rt);
    uint64_t prefill_t0 = serve_now_ns();
    if (g_done) {
        free(ids);
        http_reply(fd, 503, "Service Unavailable", "{\"error\":\"server is stopping\"}\n");
        return 1;
    }
    // Prefill up to the stable prefix, snapshot that state, then prefill the
    // suffix (the last assistant header + empty thinking block). The suffix is
    // part of any continuation of this very prompt, so state that already
    // covers it is not rewound: a rewind would throw away valid KV, and a
    // snapshot taken there would contain the generation suffix that the next
    // turn replaces with the reply. Keep the old snapshot in that case.
    int stable = rt_stable_prompt_tokens(rt, text, ids, n);
    int snap_at = stable, can_snap = 1;
    if (cached > stable) { snap_at = cached; can_snap = 0; }
    // Populate the disk cache while the next prefill passes the system block.
    // Only at exactly that boundary: a longer snapshot would not match another
    // conversation that shares the same system/tools.
    if (plen > cached && plen < snap_at && ppath[0]) {
        struct stat st;
        if (stat(ppath, &st) != 0) {
            int pr = prefill_checked(rt, ids + cached, plen - cached, fd);
            if (pr) { free(ids); return pr > 0 ? 1 : -1; }
            RtSnap *ps = rt_snapshot(rt);
            if (ps) {
                if (rt_snapshot_save(ps, ppath))
                    fprintf(stderr, "serve: prefix cache save %s failed\n", ppath);
                rt_snapshot_free(ps);
                int keep = 32;
                const char *ek = getenv("KLLM_PREFIX_KEEP");
                if (ek && *ek && atoi(ek) > 0) keep = atoi(ek);
                prefix_prune(pdir, keep);
            }
            cached = plen;
        }
    }
    if (snap_at > cached) {
        int pr = prefill_checked(rt, ids + cached, snap_at - cached, fd);
        if (pr) { free(ids); return pr > 0 ? 1 : -1; }
    }
    // Keep the start of this prompt for the next request. Taken only under
    // the default single-worker server (rt_snapshot copies RT state).
    int snap_on = 1;
    { const char *e = getenv("KLLM_SNAP");
      if (e && (*e == '0' || *e == 'n' || *e == 'N')) snap_on = 0; }
    if (can_snap && snap_at > 0 &&
        (!g_snap || rt_snapshot_len(g_snap) != snap_at ||
         rt_snapshot_match(g_snap, ids, n) != snap_at))
        snap_set(snap_on ? rt_snapshot(rt) : NULL);
    if (n > snap_at) {
        int pr = prefill_checked(rt, ids + snap_at, n - snap_at, fd);
        if (pr) { free(ids); return pr > 0 ? 1 : -1; }
    }
    *ids_out = ids;
    gs->n = n;
    gs->cached = cached_start;
    gs->prefill_ns = serve_now_ns() - prefill_t0;
    return 0;
}

// llama.cpp /completion wire format: SSE frames with content and final stop.
static int cpl_stream_start(int fd) {
    int rc = swrite_s(fd,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nConnection: close\r\n\r\n");
    if (!rc) g_status = 200;
    return rc;
}

static int cpl_chunk(int fd, const char *content, int final, int predicted,
                     int evaluated, uint64_t prompt_ns, uint64_t pred_ns) {
    char *b = NULL; size_t n = 0, cap = 0;
    BUF_S(b, n, cap, "data: {\"content\":\"");
    json_escape_cat(&b, &n, &cap, content ? content : "");
    BUF_S(b, n, cap, "\"");
    if (final) {
        char tmp[256];
        snprintf(tmp, sizeof tmp,
                 ",\"tokens_predicted\":%d,\"tokens_evaluated\":%d,"
                 "\"timings\":{\"prompt_ms\":%.3f,\"predicted_ms\":%.3f,"
                 "\"prompt_n\":%d,\"predicted_n\":%d},\"stop\":true",
                 predicted, evaluated, (double)prompt_ns / 1e6,
                 (double)pred_ns / 1e6, evaluated, predicted);
        BUF_S(b, n, cap, tmp);
    } else {
        BUF_S(b, n, cap, ",\"stop\":false");
    }
    BUF_S(b, n, cap, "}\n\n");
    int w = swrite(fd, b, n);
    free(b);
    return w;
}

// common sampling loop; writes chunks to fd when stream != 0
static int run_generation(int fd, int chat, const char *model, Runtime *rt, const char *text,
                          int raw, int stream, int think, int json,
                          SampleParams *sp, int npred, char **stop, int nstop,
                          const ChatToolCalls *tcalls) {
    // chat == 2 means OpenAI /v1/chat/completions wire format;
    // chat == 3 means llama.cpp /completion SSE (raw prompt, no template).
    int wire_oai = chat == 2; if (wire_oai) chat = 1;
    int wire_cpl = chat == 3; if (wire_cpl) chat = 0;
    int *ids = NULL;
    GenStart gs = {0};
    int prep = generation_prepare(fd, rt, text, &ids, &gs);
    if (prep) return prep > 0 ? 0 : -1;
    int n = gs.n, cached = gs.cached;
    uint64_t prefill_t0 = serve_now_ns() - gs.prefill_ns, prefill_t1 = serve_now_ns();
    int have_calls = tcalls && tcalls->n > 0;

    char created[32]; iso8601(created, sizeof created);

    JsonGram gram; JsonMask *jm = NULL;
    if (json) {
        jm = jm_new(rt);
        if (!jm) { free(ids); return -1; }
        jgram_reset_object(&gram);
    }

    char *resp = NULL; size_t rlen = 0, rcap = 0;
    int gen = 0, stop_reason = 0; // 0 limit, 1 eos, 2 stop-str, 3 ctx
    char piece[512];
    int pn = 0;
    int tok = -1;
    char oai_id[48]; long oai_ts = unix_now();
    snprintf(oai_id, sizeof oai_id, "%ld-%d", oai_ts, (int)getpid());
    if (stream && (wire_oai ? oai_sse_start(fd) :
                   wire_cpl ? cpl_stream_start(fd) : http_stream_start(fd))) {
        free(ids); return -1;
    }
    if (stream && wire_oai && oai_chunk(fd, model, oai_id, oai_ts, "", 1, NULL)) {
        free(ids); return -1;
    }
    ThinkSplit ts; think_reset(&ts);
    if (think) ts.state = 1;  // think=true: сгенерированное до  answer — это рассуждение
    SinkCtx sc = {fd, chat, wire_oai, 0, model, created, oai_id, oai_ts,
                  have_calls, wire_cpl};
    while (npred < 0 || gen < npred) {
        if (g_done) { stop_reason = 0; break; }     // server stop = truncated
        if (fd_client_gone(fd)) { stop_reason = 2; break; } // client is gone
        if (json) {
            jm_apply(&gram, rt, jm);
            tok = rt_sample_allow(rt, sp, jm->allow);
            if (tok < 0) { stop_reason = 3; break; }
            if (rt_is_eog(rt, tok)) { stop_reason = 1; break; }
            // Allowed by construction, so this only fires on a tokenizer skew.
            if (jgram_feed(&gram, jm->tb[tok], jm->tl[tok])) { stop_reason = 3; break; }
        } else {
            tok = (sp->temp <= 0.0f && !(sp->n_bias > 0)) ? rt_greedy(rt) : rt_sample(rt, sp);
            if (tok < 0) { stop_reason = 3; break; }
            if (rt_is_eog(rt, tok)) { stop_reason = 1; break; }
        }
        pn = rt_piece(rt, tok, piece, (int)sizeof piece);
        if (pn > 0) {
            BUF_ENSURE(resp, rlen + (size_t)pn, rcap);
            if (!resp) { free(ids); return -1; }
            memcpy(resp + rlen, piece, (size_t)pn);
            rlen += (size_t)pn;
            resp[rlen] = 0;
            int m = has_stop(resp, rlen, stop, nstop);
            if (m >= 0) { stop_reason = 2; rlen -= strlen(stop[m]); resp[rlen] = 0; break; }
        }
        gen++;
        if (npred >= 0 && gen >= npred) { stop_reason = 0; break; }   // limit hit
        if (stream) {
            if (pn > 0) {
                if (wire_cpl) sink_content(&sc, piece, pn);
                else think_feed(&ts, piece, pn, sink_think, sink_content, &sc);
            }
            if (sc.aborted) { stop_reason = 2; break; }   // client is gone
        }
        if (rt_feed(rt, tok)) { stop_reason = 3; break; }
    }
    uint64_t gen_t1 = serve_now_ns();
    uint64_t gen_ns = gen_t1 - prefill_t1;
    // 0 limit, 1 eos, 2 stop string, 3 context/protocol error.
    const char *reason = stop_reason == 1 || stop_reason == 2 ? "stop" : "length";
    if (have_calls) reason = "tool_calls";

    if (!stream && wire_cpl) {
        char *b = NULL; size_t nb = 0, cb = 0;
        char tmp[256];
        BUF_S(b, nb, cb, "{\"content\":\"");
        json_escape_cat(&b, &nb, &cb, resp ? resp : "");
        BUF_S(b, nb, cb, "\"");
        snprintf(tmp, sizeof tmp,
                 ",\"tokens_predicted\":%d,\"tokens_evaluated\":%d,"
                 "\"timings\":{\"prompt_ms\":%.3f,\"predicted_ms\":%.3f,"
                 "\"prompt_n\":%d,\"predicted_n\":%d},\"stop\":true}\n",
                 gen, n, (double)(prefill_t1 - prefill_t0) / 1e6,
                 (double)gen_ns / 1e6, n, gen);
        BUF_S(b, nb, cb, tmp);
        char head[256];
        snprintf(head, sizeof head,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            "Content-Length: %zu\r\nConnection: close\r\n\r\n", nb);
        int w = swrite_s(fd, head) || swrite(fd, b, nb);
        free(b);
        if (w) { free(ids); free(resp); jm_free(jm); return -1; }
    } else if (!stream && wire_oai) {
        char *thinking = NULL, *content = NULL;
        think_split_final_ex(resp ? resp : "", think, &thinking, &content);
        if (oai_reply(fd, model, oai_id, oai_ts, content ? content : "", reason, n, gen, tcalls)) {
            free(ids); free(resp); free(thinking); free(content); jm_free(jm); return -1;
        }
        free(thinking); free(content);
    } else if (!stream) {
        char *thinking = NULL, *content = NULL;
        think_split_final_ex(resp ? resp : "", think, &thinking, &content);
        char *b = NULL; size_t nb = 0, cb = 0;
        char tmp[32];
        BUF_S(b, nb, cb, "{\"model\":\"");
        json_escape_cat(&b, &nb, &cb, model ? model : "");
        BUF_S(b, nb, cb, "\",\"created_at\":\"");
        BUF_S(b, nb, cb, created);
        if (chat) {
            BUF_S(b, nb, cb, "\",\"message\":{\"role\":\"assistant\"");
            if (thinking) {
                BUF_S(b, nb, cb, ",\"thinking\":\"");
                json_escape_cat(&b, &nb, &cb, thinking);
                BUF_S(b, nb, cb, "\"");
            }
            BUF_S(b, nb, cb, ",\"content\":\"");
            json_escape_cat(&b, &nb, &cb, content ? content : "");
            BUF_S(b, nb, cb, "\"");
            if (have_calls) {
                if (oai_tool_calls_json(&b, &nb, &cb, tcalls)) { free(ids); free(resp); free(thinking); free(content); jm_free(jm); return -1; }
            }
            BUF_S(b, nb, cb, "}");
        } else {
            BUF_S(b, nb, cb, "\",\"response\":\"");
            json_escape_cat(&b, &nb, &cb, content ? content : "");
            BUF_S(b, nb, cb, "\"");
            if (thinking) {
                BUF_S(b, nb, cb, ",\"thinking\":\"");
                json_escape_cat(&b, &nb, &cb, thinking);
                BUF_S(b, nb, cb, "\"");
            }
        }
        BUF_S(b, nb, cb, ",\"done\":true,\"done_reason\":\"");
        BUF_S(b, nb, cb, reason);
        BUF_S(b, nb, cb, "\",\"eval_count\":");
        snprintf(tmp, sizeof tmp, "%d", gen); BUF_S(b, nb, cb, tmp);
        BUF_S(b, nb, cb, ",\"eval_duration\":");
        snprintf(tmp, sizeof tmp, "%llu", (unsigned long long)gen_ns); BUF_S(b, nb, cb, tmp);
        BUF_S(b, nb, cb, ",\"prompt_eval_count\":");
        snprintf(tmp, sizeof tmp, "%d", n); BUF_S(b, nb, cb, tmp);
        BUF_S(b, nb, cb, ",\"prompt_eval_duration\":");
        snprintf(tmp, sizeof tmp, "%llu", (unsigned long long)(prefill_t1 - prefill_t0)); BUF_S(b, nb, cb, tmp);
        BUF_S(b, nb, cb, ",\"cached_tokens\":");
        snprintf(tmp, sizeof tmp, "%d", cached); BUF_S(b, nb, cb, tmp);
        BUF_S(b, nb, cb, "}\n");
        char head[256];
        snprintf(head, sizeof head,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", nb);
        int w = swrite_s(fd, head) || swrite(fd, b, nb);
        free(b);
        if (w) { free(ids); free(resp); jm_free(jm); return -1; }
    } else if (!sc.aborted && wire_cpl) {
        if (cpl_chunk(fd, "", 1, gen, n, (uint64_t)(prefill_t1 - prefill_t0), gen_ns)) {
            free(ids); free(resp); jm_free(jm); return -1;
        }
        swrite_s(fd, "data: [DONE]\n\n");
    } else if (!sc.aborted && wire_oai) {
        if (have_calls && oai_tool_chunks(fd, model, oai_id, oai_ts, "call_", tcalls)) {
            free(ids); free(resp); jm_free(jm); return -1;
        }
        if (oai_chunk(fd, model, oai_id, oai_ts, "", 0, reason)) {
            free(ids); free(resp); jm_free(jm); return -1;
        }
        swrite_s(fd, "data: [DONE]\n\n");
    } else if (!sc.aborted) {
        ndjson_chunk(fd, chat, model, created, "", NULL, 1, reason, gen, gen_ns, n, (uint64_t)(prefill_t1 - prefill_t0), cached);
    }

    free(ids);
    free(resp);
    jm_free(jm);
    return 0;
}

// Shared stop-string parser: accepts a bare string or an array of strings.
static char **parse_stop_value(const J *v, int *nout) {
    *nout = 0;
    char **stop = NULL;
    int n = 0;
    J probe = *v;
    if (j_peek(&probe) == '[') {
        J a = probe;
        while (1) {
            char *s2 = j_arr_str_next(&a);
            if (!s2) break;
            char **tmp = realloc(stop, sizeof(char *) * (size_t)(n + 1));
            if (!tmp) { free(s2); break; }
            stop = tmp; stop[n++] = s2;
        }
    } else {
        char *s2 = j_str(&probe);
        if (s2) { stop = malloc(sizeof(char *)); if (stop) stop[n++] = s2; else free(s2); }
    }
    *nout = n;
    return stop;
}

static char **parse_stop(const J *j, const char *key, int *nout) {
    *nout = 0;
    J v;
    if (j_find_key(j, key, &v)) return NULL;
    return parse_stop_value(&v, nout);
}

// Top-level `stop` wins; `options.stop` is the Ollama fallback.
static char **parse_stop_top_opt(const J *j, const J *opt, int *nout) {
    J v;
    if (!j_find_key(j, "stop", &v)) return parse_stop_value(&v, nout);
    if (!j_find_key(opt, "stop", &v)) return parse_stop_value(&v, nout);
    *nout = 0;
    return NULL;
}

static void free_stop(char **stop, int n) {
    for (int i = 0; i < n; i++) free(stop[i]);
    free(stop);
}

// Ollama sampling options (top-level /api/generate and /api/chat).
static void parse_ollama_sampling(const J *j, const J *opt, SampleParams *sp,
                                  int *bias_ids, float *bias_vals, int *npred) {
    sp_defaults(sp);
    sp->temp = (float)j_get_num(opt, "temperature", sp->temp);
    sp->top_k = (int)j_get_num(opt, "top_k", sp->top_k);
    sp->top_p = (float)j_get_num(opt, "top_p", sp->top_p);
    sp->min_p = (float)j_get_num(opt, "min_p", sp->min_p);
    sp->repeat_penalty = (float)j_get_num(opt, "repeat_penalty", sp->repeat_penalty);
    sp->repeat_last = (int)j_get_num(opt, "repeat_last_n", sp->repeat_last);
    sp->seed = (uint64_t)j_get_num(opt, "seed", sp->seed);
    sp->n_bias = j_get_logit_bias(opt, bias_ids, bias_vals, SP_MAX_BIAS);
    if (!sp->n_bias) sp->n_bias = j_get_logit_bias(j, bias_ids, bias_vals, SP_MAX_BIAS);
    if (sp->n_bias) { sp->bias_ids = bias_ids; sp->bias_vals = bias_vals; }
    *npred = (int)j_get_num(opt, "num_predict", -1);
}

static void free_chat_msgs(ChatMsg *msgs, int nm) {
    if (!msgs) return;
    for (int i = 0; i < nm; i++) {
        free((void *)msgs[i].role);
        free((void *)msgs[i].content);
    }
    free(msgs);
}

// An assistant turn that asked for tools keeps them in `tool_calls`, and its
// content is usually null. Put the calls back into the content in the prompt
// template's own form so the next turn continues the exchange.
static void append_tool_replay(J *m, char **contentp) {
    J tcs;
    if (j_find_key(m, "tool_calls", &tcs)) return;
    SB cb = {0};
    J e;
    while (!j_arr_next(&tcs, &e)) {
        J fn;
        if (j_find_key(&e, "function", &fn)) continue;
        char *n = NULL, *a = NULL;
        j_get_str(&fn, "name", &n);
        j_get_str(&fn, "arguments", &a);
        if (!n) { free(a); continue; }
        if (kl_buf_s(&cb, "<tool_call>\n<function=") || kl_buf_s(&cb, n) || kl_buf_s(&cb, ">\n")) { free(n); free(a); break; }
        free(n);
        // `arguments` is a JSON object string: replay its members as the
        // template's <parameter=name>value</parameter> pairs, values as
        // written (numbers, strings, nested objects unchanged).
        J aj; aj.s = a; aj.end = a + strlen(a);
        if (a && j_peek(&aj) == '{') {
            aj.s++;
            for (;;) {
                char *k = j_str(&aj);        // decodes escapes, steps past the key
                if (!k || j_peek(&aj) != ':') { free(k); break; }
                aj.s++;
                const char *val = aj.s;
                size_t vl = (size_t)(aj.end - aj.s);
                // Values go back decoded, the way a model writes them:
                // scalars as text, objects and arrays as JSON text.
                J vs; vs.s = val; vs.end = val + vl;
                char *sv = j_peek(&vs) == '"' ? j_str(&vs) : j_span_dup(val, vl);
                int ok = sv && !kl_buf_s(&cb, "<parameter=") && !kl_buf_s(&cb, k) && !kl_buf_s(&cb, ">\n") &&
                         !kl_buf_s(&cb, sv) && !kl_buf_s(&cb, "\n</parameter>\n");
                free(sv);
                free(k);
                if (!ok) break;
                j_skip(&aj);            // past the value
            }
        }
        free(a);
        if (kl_buf_s(&cb, "</function>\n</tool_call>\n")) break;
    }
    if (!cb.p) return;
    char *content = *contentp;
    size_t ln = content ? strlen(content) : 0, cn = cb.n;
    char *merged = malloc(ln + cn + 2);
    if (merged) {
        if (ln) memcpy(merged, content, ln);
        if (ln && cn) merged[ln++] = '\n';
        memcpy(merged + ln, cb.p, cn);
        merged[ln + cn] = 0;
        free(content);
        *contentp = merged;
    }
    free(cb.p);
}

// Parse `messages` into owned ChatMsg entries. Returns 0 on success, -1 when
// the array is missing and -2 on allocation failure.
static int parse_chat_messages(const J *j, ImgTemps *temps, ChatMsg **out, int *nm_out) {
    J msgarr;
    if (j_find_key(j, "messages", &msgarr)) return -1;
    ChatMsg *msgs = calloc(64, sizeof(ChatMsg));
    if (!msgs) return -2;
    int nm = 0, capm = 64;
    J m;
    while (!j_arr_next(&msgarr, &m)) {
        if (nm == capm) {
            capm *= 2;
            ChatMsg *tmp = realloc(msgs, sizeof(ChatMsg) * (size_t)capm);
            if (!tmp) break;
            msgs = tmp;
        }
        char *role = NULL;
        j_get_str(&m, "role", &role);
        char *content = msg_content(&m, temps);
        append_tool_replay(&m, &content);
        msgs[nm].role = role ? role : strdup("user");
        msgs[nm].content = content ? content : strdup("");
        nm++;
    }
    *out = msgs;
    *nm_out = nm;
    return 0;
}

int handle_generate(int fd, const char *body, size_t blen) {
    ImgTemps temps = {0};
    J j; j.s = body; j.end = body + blen;
    char *prompt = NULL, *system = NULL, *model = NULL;
    j_get_str(&j, "model", &model);
    j_get_str(&j, "prompt", &prompt);
    j_get_str(&j, "system", &system);
    // Ollama /api/generate takes images next to the prompt as bare base64.
    {
        SB b = {0};
        append_images(&j, &temps, &b);
        if (b.p) {
            size_t pl = prompt ? strlen(prompt) : 0;
            char *merged = malloc(b.n + pl + 2);
            if (merged) {
                memcpy(merged, b.p, b.n);
                if (pl) { merged[b.n] = '\n'; memcpy(merged + b.n + 1, prompt, pl); }
                merged[b.n + (pl ? 1 : 0) + pl] = 0;
                free(prompt);
                prompt = merged;
            }
            free(b.p);
        }
    }
    int stream = j_get_bool(&j, "stream", 1);
    int think = j_get_bool(&j, "think", 0);
    int raw = j_get_bool(&j, "raw", 0);
    int badfmt = 0, json_fmt = j_get_json_format(&j, &badfmt);
    if (badfmt) {
        free(model); free(prompt); free(system);
        return http_reply(fd, 400, "Bad Request",
            "{\"error\":\"format must be \\\"json\\\"; JSON schema objects are not supported\"}\n");
    }
    J opt; j_find_key(&j, "options", &opt);
    SampleParams sp; int bias_ids[SP_MAX_BIAS]; float bias_vals[SP_MAX_BIAS]; int npred;
    parse_ollama_sampling(&j, &opt, &sp, bias_ids, bias_vals, &npred);
    int nstop = 0;
    char **stop = parse_stop_top_opt(&j, &opt, &nstop);
    // think can live at top level too
    if (j_get_bool(&j, "think", -1) >= 0) think = j_get_bool(&j, "think", think);

    char *text = NULL;
    if (raw) {
        text = strdup(prompt ? prompt : "");
    } else {
        size_t cap = (prompt ? strlen(prompt) : 0) + (system ? strlen(system) : 0) + 512;
        text = malloc(cap);
        if (text) {
            ChatMsg msgs[2]; int nm = 0;
            if (system) msgs[nm++] = (ChatMsg){ "system", system };
            msgs[nm++] = (ChatMsg){ "user", prompt ? prompt : "" };
            int plen = rt_chat_prompt(g_rt, msgs, nm, text, cap, think);
            if (plen < 0) {
                free(text);
                free_stop(stop, nstop);
                free(prompt); free(system); free(model);
                imgtemps_clear(&temps);
                return http_reply(fd, 413, "Entity Too Large", "{\"error\":\"prompt too long\"}\n");
            }
        }
    }
    if (!text) {
        free_stop(stop, nstop);
        free(prompt); free(system); free(model);
        imgtemps_clear(&temps);
        return http_reply(fd, 500, "Internal Server Error", "{\"error\":\"out of memory\"}\n");
    }

    int rc = run_generation(fd, 0, model ? model : g_model_name, g_rt, text, raw, stream, think,
                            json_fmt, &sp, npred, stop, nstop, NULL);
    free_stop(stop, nstop);
    free(text);
    free(prompt); free(system); free(model);
    imgtemps_clear(&temps);
    return rc;
}


// KLLM_DBG_CHAT=<file>: write the rendered prompt of the last chat request to
// <file>.txt so the exact bytes the model sees can be inspected.
static void dbg_prompt(const char *tag, const char *text) {
    const char *f = getenv("KLLM_DBG_CHAT");
    if (!f || !text) return;
    char path[512];
    snprintf(path, sizeof path, "%s.%s.txt", f, tag);
    FILE *fp = fopen(path, "w");
    if (!fp) return;
    fputs(text, fp);
    fclose(fp);
}
// ---- native tool calling -------------------------------------------------
// Qwen checkpoints answer a tool request with a <tool_call> block in ChatML
// (see include/chat.h). The reply is buffered whole, then sent either as one
// OpenAI body or as SSE frames whose last delta carries the call: a checkpoint
// can open the block in one token and close it much later, or drop it at the
// length limit, so splitting it live cannot be made reliable.
static long g_call_seq = 0;

// One OpenAI stream delta carrying all calls of a reply. The arguments are
// complete, so one delta per call is enough; the client reassembles by index.
static int oai_tool_chunks(int fd, const char *model, const char *id, long created,
                           const char *call_id_prefix, const ChatToolCalls *tc) {
    for (int i = 0; i < tc->n; i++) {
        char *b = NULL; size_t n = 0, cap = 0; char tmp[64];
        BUF_S(b, n, cap, "data: {\"id\":\"chatcmpl-");
        BUF_S(b, n, cap, id);
        BUF_S(b, n, cap, "\",\"object\":\"chat.completion.chunk\",\"created\":");
        snprintf(tmp, sizeof tmp, "%ld", created); BUF_S(b, n, cap, tmp);
        BUF_S(b, n, cap, ",\"model\":\"");
        json_escape_cat(&b, &n, &cap, model ? model : "");
        BUF_S(b, n, cap, "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
        snprintf(tmp, sizeof tmp, "%d", i); BUF_S(b, n, cap, tmp);
        BUF_S(b, n, cap, ",\"id\":\"");
        BUF_S(b, n, cap, call_id_prefix);
        snprintf(tmp, sizeof tmp, "%d", i); BUF_S(b, n, cap, tmp);
        BUF_S(b, n, cap, "\",\"type\":\"function\",\"function\":{\"name\":\"");
        json_escape_cat(&b, &n, &cap, tc->v[i].name ? tc->v[i].name : "");
        BUF_S(b, n, cap, "\",\"arguments\":\"");
        json_escape_cat(&b, &n, &cap, tc->v[i].args ? tc->v[i].args : "{}");
        BUF_S(b, n, cap, "\"}}]},\"finish_reason\":null}]}\n\n");
        int w = swrite(fd, b, n);
        free(b);
        if (w) return -1;
    }
    return 0;
}

// The whole reply in one chat.completion body: content plus any calls.
static int oai_tool_body(int fd, const char *model, const char *id, long created,
                         const char *content, const char *finish,
                         const ChatToolCalls *tc, const char *call_id_prefix,
                         int prompt_tokens, int gen_tokens) {
    char *b = NULL; size_t n = 0, cap = 0; char tmp[64];
    BUF_S(b, n, cap, "{\"id\":\"chatcmpl-"); BUF_S(b, n, cap, id);
    BUF_S(b, n, cap, "\",\"object\":\"chat.completion\",\"created\":");
    snprintf(tmp, sizeof tmp, "%ld", created); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"model\":\"");
    json_escape_cat(&b, &n, &cap, model ? model : "");
    BUF_S(b, n, cap, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
    json_escape_cat(&b, &n, &cap, content ? content : "");
    BUF_S(b, n, cap, "\"");
    if (tc && tc->n > 0) {
        for (int i = 0; i < tc->n; i++) {
            BUF_S(b, n, cap, i ? "," : ",\"tool_calls\":[");
            BUF_S(b, n, cap, "{\"id\":\"");
            BUF_S(b, n, cap, call_id_prefix);
            snprintf(tmp, sizeof tmp, "%d", i); BUF_S(b, n, cap, tmp);
            BUF_S(b, n, cap, "\",\"type\":\"function\",\"function\":{\"name\":\"");
            json_escape_cat(&b, &n, &cap, tc->v[i].name ? tc->v[i].name : "");
            BUF_S(b, n, cap, "\",\"arguments\":\"");
            json_escape_cat(&b, &n, &cap, tc->v[i].args ? tc->v[i].args : "{}");
            BUF_S(b, n, cap, "\"}}");
        }
        BUF_S(b, n, cap, "]");
    }
    BUF_S(b, n, cap, "},\"finish_reason\":\""); BUF_S(b, n, cap, finish);
    BUF_S(b, n, cap, "\"}],\"usage\":{\"prompt_tokens\":");
    snprintf(tmp, sizeof tmp, "%d", prompt_tokens); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"completion_tokens\":");
    snprintf(tmp, sizeof tmp, "%d", gen_tokens); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"total_tokens\":");
    snprintf(tmp, sizeof tmp, "%d", prompt_tokens + gen_tokens); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, "}}\n");
    char head[256];
    snprintf(head, sizeof head,
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
        "Connection: close\r\n\r\n", n);
    int w = swrite_s(fd, head) || swrite(fd, b, n);
    if (!w) g_status = 200;
    free(b);
    return w;
}

static int oai_tool_stream(int fd, const char *model, const char *text, int think,
                           SampleParams *sp, int npred, char **stop, int nstop, ChatMode cmode,
                           int want_stream) {
    int *ids = NULL;
    GenStart gs = {0};
    int prep = generation_prepare(fd, g_rt, text, &ids, &gs);
    if (prep) return prep > 0 ? 0 : -1;
    long ts = unix_now();
    char id[64], cid[64];
    snprintf(id, sizeof id, "%ld-%ld", ts, ++g_call_seq);
    snprintf(cid, sizeof cid, "call_%s_", id);

    char *all = NULL; size_t rn = 0, rc = 0;
    int gen = 0, why = 0;   // why: 1 eos, 2 stop string, 3 length
    while (npred < 0 || gen < npred) {
        if (g_done) { why = 3; break; }
        if (gen + 4 >= rt_n_ctx(g_rt)) { why = 3; break; }
        int tok = (sp->temp <= 0.0f && !(sp->n_bias > 0)) ? rt_greedy(g_rt) : rt_sample(g_rt, sp);
        if (tok < 0) { why = 3; break; }
        if (rt_is_eog(g_rt, tok)) { why = 1; break; }
        char piece[512];
        int pn = rt_piece(g_rt, tok, piece, (int)sizeof piece);
        if (pn > 0) {
            BUF_ENSURE(all, rn + (size_t)pn, rc);
            if (!all) { free(ids); return -1; }
            memcpy(all + rn, piece, (size_t)pn);
            rn += (size_t)pn;
            all[rn] = 0;
            int m = has_stop(all, rn, stop, nstop);
            if (m >= 0) { rn -= strlen(stop[m]); all[rn] = 0; why = 2; break; }
        }
        gen++;
        if (rt_feed(g_rt, tok)) break;
    }

    ChatToolCalls tc;
    char *clean = NULL;
    chat_parse_calls_mode(all ? all : "", cmode, &tc, &clean);
    // A block that was opened but cut off leaves no complete call; sending it
    // as content would hide the truncation, so it becomes a length stop.
    if (!tc.n && all && strstr(all, "<tool_call>") && !strstr(all, "</tool_call>")) why = 3;
    char *thinking = NULL, *content = NULL;
    think_split_final_ex(clean ? clean : "", think, &thinking, &content);
    // `why`: 0 the loop ended at the limit, 1 eos, 2 stop string, 3 context
    // or a truncated tool block. Only eos/stop-string mean the model finished
    // on its own; everything else is a length stop.
    const char *fin = tc.n ? "tool_calls" : (why == 1 || why == 2) ? "stop" : "length";

    int w = 0;
    if (!want_stream) {
        w = oai_tool_body(fd, model, id, ts, content ? content : "", fin, &tc, cid, gs.n, gen);
    } else {
        w = oai_sse_start(fd);
        if (!w && oai_chunk(fd, model, id, ts, "", 1, NULL)) w = 1;
        if (!w && thinking && *thinking) w = oai_chunk(fd, model, id, ts, thinking, 0, NULL);
        if (!w && tc.n && oai_tool_chunks(fd, model, id, ts, cid, &tc)) w = 1;
        if (!w && content && *content && oai_chunk(fd, model, id, ts, content, 0, NULL)) w = 1;
        if (!w) {
            // Usage rides on the last chunk, empty except for the counts.
            char *b = NULL; size_t n = 0, cap = 0; char tmp[64];
            BUF_S(b, n, cap, "data: {\"id\":\"chatcmpl-"); BUF_S(b, n, cap, id);
            BUF_S(b, n, cap, "\",\"object\":\"chat.completion.chunk\",\"created\":");
            snprintf(tmp, sizeof tmp, "%ld", ts); BUF_S(b, n, cap, tmp);
            BUF_S(b, n, cap, ",\"model\":\"");
            json_escape_cat(&b, &n, &cap, model ? model : "");
            BUF_S(b, n, cap, "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
            BUF_S(b, n, cap, fin);
            BUF_S(b, n, cap, "\"}],\"usage\":{\"prompt_tokens\":");
            snprintf(tmp, sizeof tmp, "%d", gs.n); BUF_S(b, n, cap, tmp);
            BUF_S(b, n, cap, ",\"completion_tokens\":");
            snprintf(tmp, sizeof tmp, "%d", gen); BUF_S(b, n, cap, tmp);
            BUF_S(b, n, cap, ",\"total_tokens\":");
            snprintf(tmp, sizeof tmp, "%d", gs.n + gen); BUF_S(b, n, cap, tmp);
            BUF_S(b, n, cap, "}}\n\n");
            w = swrite(fd, b, n);
            free(b);
        }
        if (!w) swrite_s(fd, "data: [DONE]\n\n");
    }
    free(thinking); free(content); free(clean);
    chat_tool_calls_free(&tc);
    free(all);
    free(ids);
    return w ? -1 : 0;
}

int handle_chat(int fd, const char *body, size_t blen) {
    ImgTemps temps = {0};
    J j; j.s = body; j.end = body + blen;
    char *model = NULL; j_get_str(&j, "model", &model);
    int stream = j_get_bool(&j, "stream", 1);
    int think_top = j_get_bool(&j, "think", -1);
    int think = think_top >= 0 ? think_top : 0;
    int badfmt = 0, json_fmt = j_get_json_format(&j, &badfmt);
    if (badfmt) {
        free(model);
        return http_reply(fd, 400, "Bad Request",
            "{\"error\":\"format must be \\\"json\\\"; JSON schema objects are not supported\"}\n");
    }
    J opt; j_find_key(&j, "options", &opt);
    if (think_top < 0) think = j_get_bool(&opt, "think", 0);
    // The model's own template keyword. Templates default to reasoning on;
    // this endpoint has answered with thinking off since it existed, so it
    // only takes the explicit false here.
    J ctk;
    if (!j_find_key(&j, "chat_template_kwargs", &ctk) && j_get_bool(&ctk, "enable_thinking", 1) == 0)
        think = 0;
    SampleParams sp; int bias_ids[SP_MAX_BIAS]; float bias_vals[SP_MAX_BIAS]; int npred;
    parse_ollama_sampling(&j, &opt, &sp, bias_ids, bias_vals, &npred);
    int nstop = 0;
    char **stop = parse_stop_top_opt(&j, &opt, &nstop);

    ChatMsg *msgs = NULL;
    int nm = 0, mrc = parse_chat_messages(&j, &temps, &msgs, &nm);
    if (mrc) {
        free_stop(stop, nstop);
        free(model);
        imgtemps_clear(&temps);
        if (mrc == -1)
            return http_reply(fd, 400, "Bad Request", "{\"error\":\"messages required\"}\n");
        return http_reply(fd, 500, "Internal Server Error", "{\"error\":\"out of memory\"}\n");
    }

    size_t tcap = 4096;
    for (int i = 0; i < nm; i++) { tcap += strlen(msgs[i].role) + strlen(msgs[i].content); }
    char *text = malloc(tcap);
    if (!text) {
        free_chat_msgs(msgs, nm);
        free_stop(stop, nstop);
        free(model);
        imgtemps_clear(&temps);
        return http_reply(fd, 500, "Internal Server Error", "{\"error\":\"out of memory\"}\n");
    }
    int plen = rt_chat_prompt(g_rt, msgs, nm, text, tcap, think);
    if (plen >= 0) dbg_prompt("api", text);
    free_chat_msgs(msgs, nm);
    if (plen < 0) {
        free(text);
        free_stop(stop, nstop);
        free(model);
        imgtemps_clear(&temps);
        return http_reply(fd, 413, "Entity Too Large", "{\"error\":\"prompt too long\"}\n");
    }

    int rc = run_generation(fd, 1, model ? model : g_model_name, g_rt, text, 0, stream, think,
                            json_fmt, &sp, npred, stop, nstop, NULL);
    free_stop(stop, nstop);
    free(text);
    free(model);
    imgtemps_clear(&temps);
    return rc;
}

int handle_openai_chat(int fd, const char *body, size_t blen) {
    ImgTemps temps = {0};
    J j; j.s = body; j.end = body + blen;
    char *model = NULL; j_get_str(&j, "model", &model);
    ChatMode cmode = chat_mode_for(model ? model : g_model_name);
    int stream = j_get_bool(&j, "stream", 0);
    int badfmt = 0, json_fmt = j_get_json_format(&j, &badfmt);
    if (badfmt) {
        free(model);
        return http_reply(fd, 400, "Bad Request",
            "{\"error\":{\"message\":\"only response_format {\\\"type\\\":\\\"json_object\\\"} is supported\"}}\n");
    }
    SampleParams sp; sp_defaults(&sp);
    sp.temp = (float)j_get_num(&j, "temperature", sp.temp);
    sp.top_p = (float)j_get_num(&j, "top_p", sp.top_p);
    sp.seed = (uint64_t)j_get_num(&j, "seed", sp.seed);
    int bias_ids[SP_MAX_BIAS]; float bias_vals[SP_MAX_BIAS];
    sp.n_bias = j_get_logit_bias(&j, bias_ids, bias_vals, SP_MAX_BIAS);
    if (sp.n_bias) { sp.bias_ids = bias_ids; sp.bias_vals = bias_vals; }
    int npred = (int)j_get_num(&j, "max_tokens", -1);
    if (npred < 0) npred = (int)j_get_num(&j, "max_completion_tokens", -1);
    int nstop = 0;
    char **stop = parse_stop(&j, "stop", &nstop);
    ChatTool *tools = NULL;
    int ntools = 0;
    chat_tools_from_json(&j, "tools", &tools, &ntools);
    char *tf = NULL;
    j_get_str(&j, "tool_choice", &tf);
    int tools_off = tf && (!strcmp(tf, "none") || !strcmp(tf, "off"));
    free(tf);

    ChatMsg *msgs = NULL;
    int nm = 0, mrc = parse_chat_messages(&j, &temps, &msgs, &nm);
    if (mrc) {
        free(model);
        chat_tools_free(tools, ntools);
        free_stop(stop, nstop);
        imgtemps_clear(&temps);
        if (mrc == -1)
            return http_reply(fd, 400, "Bad Request", "{\"error\":{\"message\":\"messages required\"}}\n");
        return http_reply(fd, 500, "Internal Server Error", "{\"error\":{\"message\":\"out of memory\"}}\n");
    }
    size_t tcap = 4096;
    for (int i = 0; i < nm; i++) tcap += strlen(msgs[i].role) + strlen(msgs[i].content);
    char *text = malloc(tcap);
    int plen = text ? chat_prompt_mode(msgs, nm, tools, tools_off ? 0 : ntools, cmode, 0,
                                     text, tcap) : -1;
    if (plen >= 0) dbg_prompt("openai", text);
    else fprintf(stderr, "serve: prompt did not fit a %ld-byte buffer\n", (long)tcap);
    if (plen < 0) {
        // The buffer was sized only from the messages: the template, the tool
        // block and the replay text can push the render over it. Grow until it
        // passes so the reply can name the real prompt size (never truncate).
        size_t bcap = tcap * 2;
        for (int try_ = 0; try_ < 8 && plen < 0; try_++, bcap *= 2) {
            char *again = malloc(bcap);
            int r = again ? chat_prompt_mode(msgs, nm, tools, tools_off ? 0 : ntools, cmode, 0,
                                            again, bcap) : -1;
            if (r >= 0) { free(text); text = again; plen = r; }
            else free(again);
        }
    }
    free_chat_msgs(msgs, nm);
    if (plen < 0) {
        // Only out-of-memory gets here: the retry grew the buffer until the
        // render passed, so this is a genuine failure, not a size problem.
        char b[256];
        snprintf(b, sizeof b,
            "{\"error\":{\"message\":\"cannot render a %ld-byte prompt\"}}\n", (long)tcap);
        free(text); free(model);
        chat_tools_free(tools, ntools);
        free_stop(stop, nstop);
        imgtemps_clear(&temps);
        return http_reply(fd, 413, "Payload Too Large", b);
    }
    int rc;
    if (ntools > 0 && !tools_off) {
        // The call is only known once the block closes (or the reply ends), so
        // the answer is buffered and then sent as one body or as SSE frames.
        rc = oai_tool_stream(fd, model ? model : g_model_name, text, 0,
                             &sp, npred, stop, nstop, cmode, stream);
    } else {
        rc = run_generation(fd, 2, model ? model : g_model_name, g_rt, text, 0, stream, 0,
                            json_fmt, &sp, npred, stop, nstop, NULL);
    }
    chat_tools_free(tools, ntools);
    free_stop(stop, nstop);
    free(text);
    free(model);
    imgtemps_clear(&temps);
    return rc;
}

// ---- llama.cpp compatibility endpoints and snapshot API ----------------

int handle_props(int fd) {
    char *b = NULL; size_t n = 0, cap = 0;
    char tmp[64];
    int ctx = rt_n_ctx(g_rt);
    BUF_S(b, n, cap, "{\"n_ctx\":");
    snprintf(tmp, sizeof tmp, "%d", ctx); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"model_path\":\"");
    json_escape_cat(&b, &n, &cap, g_model_file ? g_model_file : "");
    BUF_S(b, n, cap, "\",\"model_alias\":\"");
    json_escape_cat(&b, &n, &cap, g_model_name ? g_model_name : "");
    BUF_S(b, n, cap, "\",\"eos_token_id\":");
    snprintf(tmp, sizeof tmp, "%d", rt_eos(g_rt)); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, ",\"default_generation_settings\":{\"n_ctx\":");
    snprintf(tmp, sizeof tmp, "%d", ctx); BUF_S(b, n, cap, tmp);
    BUF_S(b, n, cap, "},\"total_slots\":1}\n");
    int rc = b ? http_reply(fd, 200, "OK", b) : -1;
    free(b);
    return rc;
}

int handle_tokenize(int fd, const char *body, size_t blen) {
    J j; j.s = body; j.end = body + blen;
    char *content = NULL;
    if (j_get_str(&j, "content", &content) || !content) {
        free(content);
        return http_reply(fd, 400, "Bad Request", "{\"error\":\"content is required\"}\n");
    }
    int *ids = NULL;
    int n = encode_inferred(g_rt, content, &ids);
    free(content);
    if (n < 0) {
        return http_reply(fd, 413, "Payload Too Large", "{\"error\":\"text is too long\"}\n");
    }
    char *b = NULL; size_t bn = 0, cap = 0;
    BUF_S(b, bn, cap, "{\"tokens\":[");
    for (int i = 0; i < n; i++) {
        char t[24];
        snprintf(t, sizeof t, "%s%d", i ? "," : "", ids[i]);
        BUF_S(b, bn, cap, t);
    }
    char tail[64];
    snprintf(tail, sizeof tail, "],\"eos_token_id\":%d}\n", rt_eos(g_rt));
    BUF_S(b, bn, cap, tail);
    free(ids);
    int rc = b ? http_reply(fd, 200, "OK", b) : -1;
    free(b);
    return rc;
}

int handle_completion(int fd, const char *body, size_t blen) {
    J j; j.s = body; j.end = body + blen;
    char *prompt = NULL, *model = NULL;
    j_get_str(&j, "prompt", &prompt);
    j_get_str(&j, "model", &model);
    int stream = j_get_bool(&j, "stream", 0);
    SampleParams sp; sp_defaults(&sp);
    sp.temp = (float)j_get_num(&j, "temperature", sp.temp);
    sp.top_k = (int)j_get_num(&j, "top_k", sp.top_k);
    sp.top_p = (float)j_get_num(&j, "top_p", sp.top_p);
    sp.min_p = (float)j_get_num(&j, "min_p", sp.min_p);
    sp.repeat_penalty = (float)j_get_num(&j, "repeat_penalty", sp.repeat_penalty);
    sp.repeat_last = (int)j_get_num(&j, "repeat_last_n", sp.repeat_last);
    sp.seed = (uint64_t)j_get_num(&j, "seed", sp.seed);
    int npred = (int)j_get_num(&j, "n_predict", -1);
    int nstop = 0;
    char **stop = parse_stop(&j, "stop", &nstop);
    char *text = strdup(prompt ? prompt : "");
    free(prompt);
    if (!text) {
        free_stop(stop, nstop);
        free(model);
        return http_reply(fd, 500, "Internal Server Error", "{\"error\":\"out of memory\"}\n");
    }
    int rc = run_generation(fd, 3, model ? model : (g_model_name ? g_model_name : ""),
                            g_rt, text, 1, stream, 0, 0, &sp, npred,
                            stop, nstop, NULL);
    free_stop(stop, nstop);
    free(text);
    free(model);
    return rc;
}

// Session KV snapshots travel by path, not by value: a real conversation
// snapshot is tens of megabytes and the HTTP body limit is 64 MiB. The path
// is restricted to the kepler sessions directory so the API cannot read or
// overwrite arbitrary files.

int handle_snapshot_save(int fd, const char *body, size_t blen) {
    J j; j.s = body; j.end = body + blen;
    char *path = NULL;
    if (j_get_str(&j, "path", &path) || !path) {
        free(path);
        return reply_error(fd, 400, "Bad Request", "path is required");
    }
    if (!http_snapshot_path_ok(path)) {
        free(path);
        return reply_error(fd, 403, "Forbidden", "snapshot path is outside the sessions directory");
    }
    struct stat st;
    if (lstat(path, &st) == 0 && !S_ISREG(st.st_mode)) {
        free(path);
        return reply_error(fd, 403, "Forbidden", "snapshot path is not a regular file");
    }
    RtSnap *s = rt_snapshot(g_rt);
    if (!s) {
        free(path);
        return reply_error(fd, 409, "Conflict", "no KV state to snapshot");
    }
    int tokens = rt_snapshot_len(s);
    int rc = rt_snapshot_save(s, path);
    rt_snapshot_free(s);
    if (rc) {
        free(path);
        return reply_error(fd, 500, "Internal Server Error", "cannot write snapshot");
    }
    unsigned long long bytes = 0;
    if (stat(path, &st) == 0 && S_ISREG(st.st_mode)) bytes = (unsigned long long)st.st_size;
    free(path);
    char resp[192];
    snprintf(resp, sizeof resp,
             "{\"status\":\"saved\",\"tokens\":%d,\"bytes\":%llu,\"ctx\":%d}\n",
             tokens, bytes, rt_n_ctx(g_rt));
    return http_reply(fd, 200, "OK", resp);
}

int handle_snapshot_load(int fd, const char *body, size_t blen) {
    J j; j.s = body; j.end = body + blen;
    char *path = NULL;
    if (j_get_str(&j, "path", &path) || !path) {
        free(path);
        return reply_error(fd, 400, "Bad Request", "path is required");
    }
    if (!http_snapshot_path_ok(path)) {
        free(path);
        return reply_error(fd, 403, "Forbidden", "snapshot path is outside the sessions directory");
    }
    J arr;
    if (j_find_key(&j, "ids", &arr)) {
        free(path);
        return reply_error(fd, 400, "Bad Request", "ids array is required");
    }
    int cap = 256, nids = 0;
    int *ids = malloc(sizeof(int) * (size_t)cap);
    if (!ids) { free(path); return -1; }
    for (;;) {
        J e;
        if (j_arr_next(&arr, &e)) break;
        char *end = NULL;
        long v = strtol(e.s, &end, 10);
        if (end == e.s || end != e.end || v < INT_MIN || v > INT_MAX) {
            free(ids); free(path);
            return reply_error(fd, 400, "Bad Request", "ids must be integers");
        }
        if (nids == cap) {
            cap *= 2;
            int *ni = realloc(ids, sizeof(int) * (size_t)cap);
            if (!ni) { free(ids); free(path); return -1; }
            ids = ni;
        }
        ids[nids++] = (int)v;
    }
    struct stat st;
    if (lstat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
        free(ids); free(path);
        return reply_error(fd, 404, "Not Found", "snapshot file is missing");
    }
    if (nids <= 0 || nids > rt_n_ctx(g_rt)) {
        free(ids); free(path);
        return reply_error(fd, 409, "Conflict", "resumed token list does not fit the context");
    }
    RtSnap *snap = rt_snapshot_load(g_rt, path);
    free(path);
    if (!snap) {
        free(ids);
        return reply_error(fd, 409, "Conflict",
                           "snapshot is incompatible with the loaded model or context");
    }
    int sl = rt_snapshot_match(snap, ids, nids);
    if (sl <= 0) {
        rt_snapshot_free(snap); free(ids);
        return reply_error(fd, 409, "Conflict", "snapshot does not match the resumed tokens");
    }
    if (rt_restore(g_rt, snap) != 0) {
        rt_snapshot_free(snap); free(ids);
        return reply_error(fd, 500, "Internal Server Error", "snapshot restore failed");
    }
    rt_snapshot_free(snap);
    if (sl < nids && rt_prefill(g_rt, ids + sl, nids - sl) != 0) {
        rt_reset(g_rt);
        free(ids);
        return reply_error(fd, 500, "Internal Server Error", "snapshot tail prefill failed");
    }
    // The live KV now corresponds to the resumed transcript; drop the
    // auto-prefix snapshot so the next request starts from this state.
    rt_snapshot_free(g_snap);
    g_snap = NULL;
    g_snap_junk = 0;
    g_snap_tried_file = 1;
    char resp[224];
    snprintf(resp, sizeof resp,
             "{\"status\":\"restored\",\"tokens\":%d,\"snapshot_tokens\":%d,\"ctx\":%d}\n",
             nids, sl, rt_n_ctx(g_rt));
    free(ids);
    return http_reply(fd, 200, "OK", resp);
}

static void sb_printf(SB *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    (void)kl_buf_vaddf(b, fmt, ap);
    va_end(ap);
}

// /api/embed (mode 0), OpenAI /v1/embeddings (mode 1), legacy /api/embeddings
// (mode 2). The runtime returns mean-pooled, L2-normalised vectors.
int handle_embed(int fd, const char *body, size_t blen, int mode) {
    J j; j.s = body; j.end = body + blen;
    char *model = NULL; j_get_str(&j, "model", &model);
    J in;
    int have = !j_find_key(&j, "input", &in);
    if (!have) have = !j_find_key(&j, "prompt", &in);
    char *inputs[16]; int ni = 0;
    if (have) {
        if (j_peek(&in) == '[') {
            while (ni < 16) { char *s = j_arr_str_next(&in); if (!s) break; inputs[ni++] = s; }
        } else {
            char *s = j_str(&in); if (s) inputs[ni++] = s;
        }
    }
    if (!have || ni == 0) {
        free(model);
        return http_reply(fd, 400, "Bad Request", "{\"error\":\"input required\"}\n");
    }
    if (mode == 2) {                 // legacy endpoint takes one prompt
        for (int i = 1; i < ni; i++) free(inputs[i]);
        ni = 1;
    }

    int ctx = rt_n_ctx(g_rt);
    int *ids = malloc((size_t)ctx * sizeof(int));
    float *v = malloc(8192 * sizeof(float));
    SB b = {0};
    int dim = 0, bad = !ids || !v;
    long total = 0;
    if (!bad) {
        if (mode == 1) sb_printf(&b, "{\"object\":\"list\",\"data\":[");
        else if (mode == 0) {
            sb_printf(&b, "{\"model\":\""); json_escape_cat(&b.p, &b.n, &b.cap, model ? model : g_model_name);
            sb_printf(&b, "\",\"embeddings\":[");
        } else sb_printf(&b, "{\"embedding\":[");
        for (int k = 0; k < ni && !bad; k++) {
            int nt = rt_encode(g_rt, inputs[k], ids, ctx);
            int d = nt > 0 ? rt_embed(g_rt, ids, nt, v, 8192) : -1;
            if (d <= 0) { bad = 1; break; }
            dim = d; total += nt;
            if (mode == 1) sb_printf(&b, "%s{\"object\":\"embedding\",\"index\":%d,\"embedding\":[",
                                     k ? "," : "", k);
            else if (mode == 0) sb_printf(&b, "%s[", k ? "," : "");
            for (int i = 0; i < d; i++) {
                float x = v[i];
                if (!isfinite(x)) x = 0;
                sb_printf(&b, "%s%.7g", i ? "," : "", x);
            }
            if (mode == 1) sb_printf(&b, "]}");
            else if (mode == 0) sb_printf(&b, "]");
        }
        if (!bad) {
            if (mode == 1) {
                sb_printf(&b, "],\"model\":\"");
                json_escape_cat(&b.p, &b.n, &b.cap, model ? model : g_model_name);
                sb_printf(&b, "\",\"usage\":{\"prompt_tokens\":%ld,\"total_tokens\":%ld}}\n", total, total);
            } else if (mode == 0) {
                sb_printf(&b, "],\"prompt_eval_count\":%ld}\n", total);
            } else sb_printf(&b, "]}\n");
        }
    }
    int rc;
    if (bad || dim <= 0) {
        rc = http_reply(fd, 500, "Error", "{\"error\":\"embedding failed\"}\n");
    } else {
        rc = http_reply(fd, 200, "OK", b.p);
    }
    free(b.p);
    free(ids); free(v);
    for (int i = 0; i < ni; i++) free(inputs[i]);
    free(model);
    return rc;
}
