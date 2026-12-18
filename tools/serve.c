// serve.c — Ollama- and OpenAI-compatible HTTP server for kepler-llm.
// Endpoints: /api/version, /api/tags, /api/ps, /api/generate, /api/chat
// (NDJSON streaming), /v1/models, /v1/chat/completions (SSE), /api/embed,
// /api/embeddings, /v1/embeddings, /v1/audio/transcriptions,
// /v1/audio/speech.
// Optional JSON grammar for structured output. Single global runtime driven
// by one worker; connections wait in a bounded FIFO request queue.
#include "runtime.h"
#include "think.h"
#include "jsongram.h"
#include "config.h"
#include "sampler.h"
#include "chat.h"
#include "asr.h"
#include "tts.h"
#include "slot_pool.h"
#include "idle_gate.h"
#include "slots.h"
#include "gpu.h"
#include "vision_find.h"
#include "vision.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <poll.h>
#include <time.h>
#include <stdarg.h>
#include <math.h>
#include <limits.h>
#include <sys/stat.h>
#include <dirent.h>
#include <pthread.h>

#ifndef PORT
#define PORT 11434
#endif

static Runtime *g_rt = NULL;
static const char *g_model_name = "qwen3.5-0.8b";
static int g_ctx = 8192;
static volatile int g_done = 0;
int g_status = 0;             // HTTP status of the last reply, for logs

// Vision (image inputs over the API). The projector path is resolved at
// startup so the session can be kept on the CPU path; the engine itself loads
// on the first image request. Images in a prompt are written to temp files so
// rt_feed_vision decodes them with the same loader as `chat --image`.
static VisionEngine *g_vis;
static char g_mmproj[PATH_MAX];

// In-process admission control for the optional residents (ASR, TTS, vision).
// The LLM is pinned; the others are loaded on first use and may be evicted
// (oldest idle first) when a new one would not fit the host or device budget.
// The server handles one request at a time, so make_room() never evicts an
// engine that is in use.
static SlotPool *g_pool;

static long long mem_available_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long long kb = -1;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "MemAvailable:", 13)) {
            kb = strtoll(line + 13, NULL, 10);
            break;
        }
    }
    fclose(f);
    return kb >= 0 ? kb / 1024 : -1;
}

static long long env_budget_mb(const char *name, long long fallback) {
    const char *v = getenv(name);
    if (v && *v) return strtoll(v, NULL, 10);
    return fallback;
}

static void pool_init(void) {
    long long ram = mem_available_mb();
    if (ram > 512) ram -= 256;          // leave the host a little headroom
    unsigned long long vfree = 0, vtotal = 0;
    long long vram = gpu_mem_info(&vfree, &vtotal) == 0 ? (long long)(vfree >> 20) : 0;
    ram = env_budget_mb("KEPLER_RAM_BUDGET_MB", ram);
    vram = env_budget_mb("KEPLER_VRAM_BUDGET_MB", vram);
    if (ram < 0) ram = -1;
    if (vram < 0) vram = -1;
    g_pool = slot_pool_new(ram, vram);
    if (g_pool)
        fprintf(stderr, "serve: slot budgets RAM %lld MB, VRAM %lld MB\n", ram, vram);
}

static void pool_add_llm(void) {
    if (!g_pool || !g_rt) return;
    char err[256];
    if (slot_pool_add(g_pool, "llm", g_rt, NULL, rt_ram_mb(g_rt),
                      rt_vram_mb(g_rt), 1, err, sizeof err))
        fprintf(stderr, "serve: slot pool: llm not counted: %s\n", err);
}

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

static uint64_t now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void iso8601(char *buf, size_t cap) {
    time_t t = time(NULL);
    struct tm *g = gmtime(&t);
    strftime(buf, cap, "%Y-%m-%dT%H:%M:%SZ", g);
}

static void handle_signal(int s) { (void)s; g_done = 1; }

#include "serve_http.h"
#include "speech_text.h"

#ifndef KEPLER_VERSION
#define KEPLER_VERSION "0.2.0"
#endif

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

// One complete top-level object/array, no trailing garbage. Without this the
// tolerant j_get_* helpers read garbage as empty defaults and answer 200 with
// an empty prompt.
static int json_body_bad(const char *body, size_t len) {
    if (!body || !len || len > (size_t)INT_MAX) return 1;
    JsonGram g;
    jgram_reset_object(&g);
    if (jgram_feed(&g, (const unsigned char *)body, (int)len)) return 1;
    return !jgram_complete(&g);
}

static int http_stream_start(int fd) {
    int rc = swrite_s(fd,
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/x-ndjson\r\n"
        "Connection: close\r\n\r\n");
    if (!rc) g_status = 200;
    return rc;
}

// Think/session splitter: separates reasoning from the final answer, like Ollama.
// answer, like Ollama. Streaming emits thinking chunks first, then content.
typedef struct {
    int state;   // 0 = before think, 1 = in think, 2 = after think
    char buf[128];
    int blen;
} ThinkSplit;

static void think_reset(ThinkSplit *ts) {
    ts->state = 0; ts->blen = 0;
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
} SinkCtx;

static int oai_chunk(int fd, const char *model, const char *id, long created,
                     const char *piece, int first, const char *finish);
static int ndjson_chunk(int fd, int chat, const char *model, const char *created,
                        const char *content, const char *thinking, int done, const char *reason,
                        int eval_count, uint64_t eval_ns,
                        int prompt_count, uint64_t prompt_ns, int cached);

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
    if (c->wire_oai) {
        if (oai_chunk(c->fd, c->model, c->oai_id, c->oai_ts, buf, 0, NULL))
            c->aborted = 1;
    } else {
        if (ndjson_chunk(c->fd, c->chat, c->model, c->created, buf, NULL, 0, NULL,
                         0, 0, 0, 0, 0))
            c->aborted = 1;
    }
    free(buf);
}

// Split a finished generation into thinking + final content. Returns freshly
// allocated strings (caller frees); either may be NULL.
// Открывающий тег  think уже есть в промпте (шаблоне), поэтому в сгенерированном
// тексте ищем закрывающий  answer: всё до него — thinking, после — ответ.
static void split_think(const char *resp, int assume_open,
                        char **thinking_out, char **content_out) {
    think_split_final_ex(resp, assume_open, thinking_out, content_out);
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

// ---- OpenAI-compatible wire format (/v1/chat/completions) ----
static long unix_now(void) { return (long)time(NULL); }

#include "tools_call.c"

typedef struct { char *p; size_t n, cap; } SB;

static int oai_tool_chunks(int fd, const char *model, const char *id, long created,
                           const char *call_id_prefix, const ChatToolCalls *tc);

static int sb_add(SB *b, const char *s, size_t m) {
    BUF_ENSURE(b->p, b->n + m, b->cap);
    if (!b->p) return -1;
    memcpy(b->p + b->n, s, m);
    b->n += m;
    b->p[b->n] = 0;
    return 0;
}
static int sb_s(SB *b, const char *s) { return sb_add(b, s, strlen(s)); }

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

// ---- image inputs ----------------------------------------------------------

// Temp files created for this request; unlinked once the reply is written.
typedef struct { char **v; int n, cap; } ImgTemps;

static void imgtemps_add(ImgTemps *t, char *p) {
    if (t->n == t->cap) {
        int cap = t->cap ? t->cap * 2 : 4;
        char **v = realloc(t->v, sizeof(char *) * (size_t)cap);
        if (!v) { free(p); return; }
        t->v = v; t->cap = cap;
    }
    t->v[t->n++] = p;
}
static void imgtemps_clear(ImgTemps *t) {
    for (int i = 0; i < t->n; i++) { unlink(t->v[i]); free(t->v[i]); }
    free(t->v);
    t->v = NULL; t->n = t->cap = 0;
}

static int b64val(int c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}
static unsigned char *b64_decode(const char *s, size_t len, size_t *out) {
    unsigned char *b = malloc(len / 4 * 3 + 3);
    if (!b) return NULL;
    size_t n = 0;
    int acc = 0, bits = 0;
    for (size_t i = 0; i < len; i++) {
        int c = (unsigned char)s[i];
        if (c == '=') break;
        int v = b64val(c);
        if (v < 0) continue;          // whitespace, newlines
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) { bits -= 8; b[n++] = (unsigned char)(acc >> bits); }
    }
    *out = n;
    return b;
}

// Write image bytes to a temp file. The extension does not matter: stb_image
// sniffs the container. Returns a tracked path, or NULL.
static char *img_write_temp(const unsigned char *data, size_t n, ImgTemps *t) {
    const char *dir = getenv("XDG_RUNTIME_DIR");
    if (!dir || !*dir) dir = "/tmp";
    char path[PATH_MAX];
    snprintf(path, sizeof path, "%s/kepler-api-img-%d-%d.img", dir, (int)getpid(), t->n);
    FILE *f = fopen(path, "wb");
    if (!f) return NULL;
    int bad = fwrite(data, 1, n, f) != n || fclose(f) != 0;
    if (bad) { unlink(path); return NULL; }
    imgtemps_add(t, strdup(path));
    return strdup(path);
}

// data:image/...;base64,XXXX, or a plain / file:// path. http(s) URLs are not
// fetched by the server; a client can download and send base64 instead.
static char *img_from_url(const char *url, ImgTemps *t) {
    if (!url || !*url) return NULL;
    if (!strncmp(url, "data:", 5)) {
        const char *comma = strchr(url, ',');
        if (!comma || !strstr(url, ";base64")) return NULL;
        size_t n = 0;
        unsigned char *b = b64_decode(comma + 1, strlen(comma + 1), &n);
        if (!b || !n) { free(b); return NULL; }
        char *p = img_write_temp(b, n, t);
        free(b);
        return p;
    }
    const char *p = !strncmp(url, "file://", 7) ? url + 7 : url;
    struct stat st;
    if (stat(p, &st) == 0 && S_ISREG(st.st_mode)) return strdup(p);
    return NULL;
}

static AsrEngine *serve_asr(void);   // lazily opened, defined next to main
static void asr_cost_refresh(void);  // updates the slot pool after a run

// input_audio arrives as base64 PCM in a container the client names. Write it
// to a temp WAV (the ASR engine reads a path) and hand back the transcript.
static char *audio_temp(const unsigned char *b, size_t n) {
    const char *rt = getenv("XDG_RUNTIME_DIR");
    char tmpl[PATH_MAX];
    snprintf(tmpl, sizeof tmpl, "%s/kepler-api-audio-XXXXXX.wav",
             rt && *rt ? rt : "/tmp");
    int fd = mkstemps(tmpl, 4);
    if (fd < 0) return NULL;
    size_t off = 0;
    int bad = 0;
    while (off < n) {
        ssize_t w = write(fd, b + off, n - off);
        if (w <= 0) { bad = 1; break; }
        off += (size_t)w;
    }
    if (close(fd)) bad = 1;
    if (bad) { unlink(tmpl); return NULL; }
    return strdup(tmpl);
}

static void audio_part(SB *b, J *el) {
    J a;
    if (j_find_key(el, "input_audio", &a) && j_find_key(el, "audio", &a)) return;
    char *data = NULL, *fmt = NULL;
    j_get_str(&a, "data", &data);
    j_get_str(&a, "format", &fmt);       // advisory: the bytes carry the container
    free(fmt);
    if (!data) return;
    const char *d = data;
    const char *comma = strstr(data, ";base64,");   // tolerate data URLs
    if (comma) d = comma + 8;
    size_t n = 0;
    unsigned char *raw = b64_decode(d, strlen(d), &n);
    free(data);
    if (!raw || !n) {
        free(raw);
        sb_s(b, "[audio: could not decode]");
        return;
    }
    char *path = audio_temp(raw, n);
    free(raw);
    if (!path) { sb_s(b, "[audio: could not store]"); return; }
    AsrEngine *asr = serve_asr();
    char err[256] = {0};
    char *text = asr ? asr_transcribe_wav(asr, path, err, sizeof err) : NULL;
    asr_cost_refresh();
    unlink(path);
    free(path);
    if (text) {
        sb_s(b, text);
        free(text);
    } else {
        fprintf(stderr, "serve: input_audio: %s\n",
                asr ? (err[0] ? err : "transcription failed") : "ASR unavailable");
        sb_s(b, "[audio: transcription unavailable]");
    }
}

// Message content as one string. `content` may be a plain string or an OpenAI
// content array; image parts become RT_IMG markers pointing at temp files
// and input_audio parts are transcribed into text in place.
// Ollama's `images` array (bare base64) is appended the same way. Returns NULL
// for an empty message.
static char *msg_content(J *m, ImgTemps *t) {
    SB b = {0};
    J c;
    if (!j_find_key(m, "content", &c)) {
        int pk = j_peek(&c);
        if (pk == '"') {
            char *s = j_str(&c);
            if (s) { sb_s(&b, s); free(s); }
        } else if (pk == '[') {
            J el;
            while (!j_arr_next(&c, &el)) {
                char *type = NULL;
                j_get_str(&el, "type", &type);
                if (!type || !strcmp(type, "text") || !strcmp(type, "input_text")) {
                    char *txt = NULL;
                    j_get_str(&el, "text", &txt);
                    if (txt) { sb_s(&b, txt); free(txt); }
                } else if (!strcmp(type, "input_audio") || !strcmp(type, "audio")) {
                    audio_part(&b, &el);
                } else if (!strcmp(type, "image_url") || !strcmp(type, "input_image") ||
                           !strcmp(type, "image")) {
                    J iu;
                    char *url = NULL;
                    if (!j_find_key(&el, "image_url", &iu)) {
                        if (j_peek(&iu) == '{') j_get_str(&iu, "url", &url);
                        else url = j_str(&iu);
                    }
                    if (!url) j_get_str(&el, "image_url", &url);
                    if (url) {
                        char *path = img_from_url(url, t);
                        if (path) {
                            sb_s(&b, RT_IMG_OPEN);
                            sb_s(&b, path);
                            sb_s(&b, RT_IMG_CLOSE);
                        }
                        free(path);
                        free(url);
                    }
                }
                free(type);
            }
        }
    }
    J imgs;
    if (!j_find_key(m, "images", &imgs)) {
        J el;
        while (!j_arr_next(&imgs, &el)) {
            char *s = j_str(&el);
            if (!s) continue;
            size_t n = 0;
            unsigned char *raw = b64_decode(s, strlen(s), &n);
            if (raw && n) {
                char *path = img_write_temp(raw, n, t);
                if (path) {
                    sb_s(&b, RT_IMG_OPEN);
                    sb_s(&b, path);
                    sb_s(&b, RT_IMG_CLOSE);
                }
                free(path);
            }
            free(raw);
            free(s);
        }
    }
    return b.p;
}

// Load the projector on first use and verify it matches the model.
static void vision_evicted(void *user, const char *name) {
    (void)name;
    if (g_vis == user) { vision_free(g_vis); g_vis = NULL; }
}

static int vision_ensure(void) {
    if (g_vis) return 0;
    if (!g_mmproj[0]) return -1;
    long long need = slot_file_mb(g_mmproj);
    char perr[256];
    if (g_pool && slot_pool_make_room(g_pool, need, 0, "llm", perr, sizeof perr)) {
        fprintf(stderr, "serve: vision unavailable: %s\n", perr);
        return -1;
    }
    g_vis = vision_load(g_mmproj);
    if (!g_vis) {
        fprintf(stderr, "serve: vision %s: %s\n", g_mmproj, vision_error());
        return -1;
    }
    if (vision_text_dim(g_vis) != rt_n_embd(g_rt)) {
        fprintf(stderr, "serve: vision output %d != model embedding %d\n",
                vision_text_dim(g_vis), rt_n_embd(g_rt));
        vision_free(g_vis);
        g_vis = NULL;
        return -1;
    }
    const int g4 = rt_is_gemma4(g_rt);
    if (g4 != (vision_arch(g_vis) == VISION_ARCH_GEMMA4V)) {
        fprintf(stderr, "serve: vision %s: projector architecture does not match %s\n",
                g_mmproj, g4 ? "Gemma 4 (gemma4v)" : "Qwen3.5-VL (qwen3vl_merger)");
        vision_free(g_vis);
        g_vis = NULL;
        return -1;
    }
    if (g_pool && slot_pool_add(g_pool, "vision", g_vis, vision_evicted,
                                vision_ram_mb(g_vis), 0, 0, perr, sizeof perr))
        fprintf(stderr, "serve: slot pool: vision not counted: %s\n", perr);
    fprintf(stderr, "serve: vision model ready (%s)\n", g_mmproj);
    return 0;
}

// An image prompt cannot use the text prefix/snapshot path: the pad positions
// depend on the image. Reset, feed text+images in order, and leave the logits
// on the last token so sampling can start.
static int generation_prepare_vision(Runtime *rt, const char *text, int **ids_out, GenStart *gs) {
    rt_reset(rt);
    uint64_t t0 = now_ns();
    if (rt_feed_vision(rt, g_vis, text)) return -1;
    *ids_out = NULL;
    gs->n = rt_pos(rt);
    gs->cached = 0;
    gs->prefill_ns = now_ns() - t0;
    return 0;
}

static int generation_prepare(int fd, Runtime *rt, const char *text, int **ids_out, GenStart *gs) {
    if (strstr(text, RT_IMG_OPEN)) {
        if (vision_ensure()) {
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
    uint64_t prefill_t0 = now_ns();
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
            if (rt_prefill(rt, ids + cached, plen - cached)) { free(ids); return -1; }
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
    if (snap_at > cached && rt_prefill(rt, ids + cached, snap_at - cached)) { free(ids); return -1; }
    // Keep the start of this prompt for the next request. Taken only under
    // the default single-worker server (rt_snapshot copies RT state).
    int snap_on = 1;
    { const char *e = getenv("KLLM_SNAP");
      if (e && (*e == '0' || *e == 'n' || *e == 'N')) snap_on = 0; }
    if (can_snap && snap_at > 0 &&
        (!g_snap || rt_snapshot_len(g_snap) != snap_at ||
         rt_snapshot_match(g_snap, ids, n) != snap_at))
        snap_set(snap_on ? rt_snapshot(rt) : NULL);
    if (n > snap_at && rt_prefill(rt, ids + snap_at, n - snap_at)) { free(ids); return -1; }
    *ids_out = ids;
    gs->n = n;
    gs->cached = cached_start;
    gs->prefill_ns = now_ns() - prefill_t0;
    return 0;
}

// common sampling loop; writes chunks to fd when stream != 0
static int run_generation(int fd, int chat, const char *model, Runtime *rt, const char *text,
                          int raw, int stream, int think, int json,
                          SampleParams *sp, int npred, char **stop, int nstop,
                          const ChatToolCalls *tcalls) {
    // chat == 2 means OpenAI /v1/chat/completions wire format.
    int wire_oai = chat == 2; if (wire_oai) chat = 1;
    int *ids = NULL;
    GenStart gs = {0};
    int prep = generation_prepare(fd, rt, text, &ids, &gs);
    if (prep) return prep > 0 ? 0 : -1;
    int n = gs.n, cached = gs.cached;
    uint64_t prefill_t0 = now_ns() - gs.prefill_ns, prefill_t1 = now_ns();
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
    if (stream && (wire_oai ? oai_sse_start(fd) : http_stream_start(fd))) { free(ids); return -1; }
    if (stream && wire_oai && oai_chunk(fd, model, oai_id, oai_ts, "", 1, NULL)) {
        free(ids); return -1;
    }
    ThinkSplit ts; think_reset(&ts);
    if (think) ts.state = 1;  // think=true: сгенерированное до  answer — это рассуждение
    SinkCtx sc = {fd, chat, wire_oai, 0, model, created, oai_id, oai_ts, have_calls};
    while (npred < 0 || gen < npred) {
        if (g_done) { stop_reason = 0; break; }     // server stop = truncated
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
            if (pn > 0)
                think_feed(&ts, piece, pn, sink_think, sink_content, &sc);
            if (sc.aborted) { stop_reason = 2; break; }   // client is gone
        }
        if (rt_feed(rt, tok)) { stop_reason = 3; break; }
    }
    uint64_t gen_t1 = now_ns();
    uint64_t gen_ns = gen_t1 - prefill_t1;
    // 0 limit, 1 eos, 2 stop string, 3 context/protocol error.
    const char *reason = stop_reason == 1 || stop_reason == 2 ? "stop" : "length";
    if (have_calls) reason = "tool_calls";

    if (!stream && wire_oai) {
        char *thinking = NULL, *content = NULL;
        split_think(resp ? resp : "", think, &thinking, &content);
        if (oai_reply(fd, model, oai_id, oai_ts, content ? content : "", reason, n, gen, tcalls)) {
            free(ids); free(resp); free(thinking); free(content); jm_free(jm); return -1;
        }
        free(thinking); free(content);
    } else if (!stream) {
        char *thinking = NULL, *content = NULL;
        split_think(resp ? resp : "", think, &thinking, &content);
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

static int handle_generate(int fd, const char *body, size_t blen) {
    ImgTemps temps = {0};
    J j; j.s = body; j.end = body + blen;
    char *prompt = NULL, *system = NULL, *model = NULL;
    j_get_str(&j, "model", &model);
    j_get_str(&j, "prompt", &prompt);
    j_get_str(&j, "system", &system);
    // Ollama /api/generate takes images next to the prompt as bare base64.
    {
        J imgs;
        if (!j_find_key(&j, "images", &imgs)) {
            SB b = {0};
            J el;
            while (!j_arr_next(&imgs, &el)) {
                char *s = j_str(&el);
                if (!s) continue;
                size_t n = 0;
                unsigned char *raw = b64_decode(s, strlen(s), &n);
                if (raw && n) {
                    char *path = img_write_temp(raw, n, &temps);
                    if (path) {
                        sb_s(&b, RT_IMG_OPEN);
                        sb_s(&b, path);
                        sb_s(&b, RT_IMG_CLOSE);
                        free(path);
                    }
                }
                free(raw);
                free(s);
            }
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
    SampleParams sp; sp_defaults(&sp);
    sp.temp = (float)j_get_num(&opt, "temperature", sp.temp);
    sp.top_k = (int)j_get_num(&opt, "top_k", sp.top_k);
    sp.top_p = (float)j_get_num(&opt, "top_p", sp.top_p);
    sp.min_p = (float)j_get_num(&opt, "min_p", sp.min_p);
    sp.repeat_penalty = (float)j_get_num(&opt, "repeat_penalty", sp.repeat_penalty);
    sp.repeat_last = (int)j_get_num(&opt, "repeat_last_n", sp.repeat_last);
    sp.seed = (uint64_t)j_get_num(&opt, "seed", sp.seed);
    int bias_ids[SP_MAX_BIAS]; float bias_vals[SP_MAX_BIAS];
    sp.n_bias = j_get_logit_bias(&opt, bias_ids, bias_vals, SP_MAX_BIAS);
    if (!sp.n_bias) sp.n_bias = j_get_logit_bias(&j, bias_ids, bias_vals, SP_MAX_BIAS);
    if (sp.n_bias) { sp.bias_ids = bias_ids; sp.bias_vals = bias_vals; }
    int npred = (int)j_get_num(&opt, "num_predict", -1);
    // stop strings
    char **stop = NULL; int nstop = 0;
    J st; if (!j_find_key(&j, "stop", &st) || !j_find_key(&opt, "stop", &st)) {
        if (j_peek(&st) == '[') {
            J a = st;
            while (1) {
                char *s = j_arr_str_next(&a);
                if (!s) break;
                char **tmp = realloc(stop, sizeof(char *) * (size_t)(nstop + 1));
                if (!tmp) { free(s); break; }
                stop = tmp; stop[nstop++] = s;
            }
        }
    }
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
                for (int i = 0; i < nstop; i++) free(stop[i]);
                free(stop); free(prompt); free(system); free(model);
                imgtemps_clear(&temps);
                return http_reply(fd, 413, "Entity Too Large", "{\"error\":\"prompt too long\"}\n");
            }
        }
    }
    if (!text) {
        for (int i = 0; i < nstop; i++) free(stop[i]);
        free(stop); free(prompt); free(system); free(model);
        imgtemps_clear(&temps);
        return http_reply(fd, 500, "Internal Server Error", "{\"error\":\"out of memory\"}\n");
    }

    int rc = run_generation(fd, 0, model ? model : g_model_name, g_rt, text, raw, stream, think,
                            json_fmt, &sp, npred, stop, nstop, NULL);
    for (int i = 0; i < nstop; i++) free(stop[i]);
    free(stop);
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
    int gen = 0, done = 0, why = 0;   // why: 1 eos, 2 stop string, 3 length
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
    (void)done;

    ChatToolCalls tc;
    char *clean = NULL;
    chat_parse_calls_mode(all ? all : "", cmode, &tc, &clean);
    // A block that was opened but cut off leaves no complete call; sending it
    // as content would hide the truncation, so it becomes a length stop.
    if (!tc.n && all && strstr(all, "<tool_call>") && !strstr(all, "</tool_call>")) why = 3;
    char *thinking = NULL, *content = NULL;
    split_think(clean ? clean : "", think, &thinking, &content);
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

static int handle_chat(int fd, const char *body, size_t blen) {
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
    SampleParams sp; sp_defaults(&sp);
    sp.temp = (float)j_get_num(&opt, "temperature", sp.temp);
    sp.top_k = (int)j_get_num(&opt, "top_k", sp.top_k);
    sp.top_p = (float)j_get_num(&opt, "top_p", sp.top_p);
    sp.min_p = (float)j_get_num(&opt, "min_p", sp.min_p);
    sp.repeat_penalty = (float)j_get_num(&opt, "repeat_penalty", sp.repeat_penalty);
    sp.repeat_last = (int)j_get_num(&opt, "repeat_last_n", sp.repeat_last);
    sp.seed = (uint64_t)j_get_num(&opt, "seed", sp.seed);
    int bias_ids[SP_MAX_BIAS]; float bias_vals[SP_MAX_BIAS];
    sp.n_bias = j_get_logit_bias(&opt, bias_ids, bias_vals, SP_MAX_BIAS);
    if (!sp.n_bias) sp.n_bias = j_get_logit_bias(&j, bias_ids, bias_vals, SP_MAX_BIAS);
    if (sp.n_bias) { sp.bias_ids = bias_ids; sp.bias_vals = bias_vals; }
    int npred = (int)j_get_num(&opt, "num_predict", -1);
    char **stop = NULL; int nstop = 0;
    J st; if (!j_find_key(&j, "stop", &st) || !j_find_key(&opt, "stop", &st)) {
        if (j_peek(&st) == '[') {
            J a = st;
            while (1) {
                char *s = j_arr_str_next(&a);
                if (!s) break;
                char **tmp = realloc(stop, sizeof(char *) * (size_t)(nstop + 1));
                if (!tmp) { free(s); break; }
                stop = tmp; stop[nstop++] = s;
            }
        }
    }

    J msgarr;
    if (j_find_key(&j, "messages", &msgarr)) {
        return http_reply(fd, 400, "Bad Request", "{\"error\":\"messages required\"}\n");
    }
    ChatMsg *msgs = calloc(64, sizeof(ChatMsg));
    int nm = 0, capm = 64;
    J m;
    while (!j_arr_next(&msgarr, &m)) {
        if (nm == capm) {
            capm *= 2;
            ChatMsg *tmp = realloc(msgs, sizeof(ChatMsg) * (size_t)capm);
            if (!tmp) break;
            msgs = tmp;
        }
        char *role = NULL, *content = NULL;
        j_get_str(&m, "role", &role);
        content = msg_content(&m, &temps);
        // An assistant turn that asked for tools keeps them in `tool_calls`, and
        // its content is usually null. Put the call back into the content in
        // the checkpoint's own form so the next prompt continues the exchange
        // instead of showing an empty assistant turn.
        J tcs;
        if (!j_find_key(&m, "tool_calls", &tcs)) {
            SB cb = {0};
            J e;
            while (!j_arr_next(&tcs, &e)) {
                J fn;
                if (j_find_key(&e, "function", &fn)) continue;
                char *n = NULL, *a = NULL;
                j_get_str(&fn, "name", &n);
                j_get_str(&fn, "arguments", &a);
                if (!n) { free(a); continue; }
                if (sb_s(&cb, "<tool_call>\n<function=") || sb_s(&cb, n) || sb_s(&cb, ">\n")) { free(n); free(a); break; }
                free(n);
                // arguments is a JSON object string: replay it as the
                // template's <parameter=name>value</parameter> pairs, values
                // as written (numbers, strings, nested objects unchanged).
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
                        int ok = sv && !sb_s(&cb, "<parameter=") && !sb_s(&cb, k) && !sb_s(&cb, ">\n") &&
                                 !sb_s(&cb, sv) && !sb_s(&cb, "\n</parameter>\n");
                        free(sv);
                        free(k);
                        if (!ok) break;
                        j_skip(&aj);            // past the value
                    }
                }
                free(a);
                if (sb_s(&cb, "</function>\n</tool_call>\n")) break;
            }
            if (cb.p) {
                size_t ln = content ? strlen(content) : 0, cn = cb.n;
                char *merged = malloc(ln + cn + 2);
                if (merged) {
                    if (ln) memcpy(merged, content, ln);
                    if (ln && cn) merged[ln++] = '\n';
                    memcpy(merged + ln, cb.p, cn);
                    merged[ln + cn] = 0;
                    free(content);
                    content = merged;
                }
                free(cb.p);
            }
        }
        msgs[nm].role = role ? role : strdup("user");
        msgs[nm].content = content ? content : strdup("");
        nm++;
    }

    size_t tcap = 4096;
    for (int i = 0; i < nm; i++) { tcap += strlen(msgs[i].role) + strlen(msgs[i].content); }
    char *text = malloc(tcap);
    if (!text) {
        for (int i = 0; i < nm; i++) { free((void*)msgs[i].role); free((void*)msgs[i].content); }
        free(msgs);
        for (int i = 0; i < nstop; i++) free(stop[i]);
        free(stop); free(model);
        imgtemps_clear(&temps);
        return http_reply(fd, 500, "Internal Server Error", "{\"error\":\"out of memory\"}\n");
    }
    int plen = rt_chat_prompt(g_rt, msgs, nm, text, tcap, think);
    if (plen >= 0) dbg_prompt("api", text);
    for (int i = 0; i < nm; i++) { free((void*)msgs[i].role); free((void*)msgs[i].content); }
    free(msgs);
    if (plen < 0) { free(text); imgtemps_clear(&temps); return http_reply(fd, 413, "Entity Too Large", "{\"error\":\"prompt too long\"}\n"); }

    int rc = run_generation(fd, 1, model ? model : g_model_name, g_rt, text, 0, stream, think,
                            json_fmt, &sp, npred, stop, nstop, NULL);
    for (int i = 0; i < nstop; i++) free(stop[i]);
    free(stop);
    free(text);
    free(model);
    imgtemps_clear(&temps);
    return rc;
}

// Shared stop-string parser: accepts a bare string or an array of strings.
static char **parse_stop(const J *j, const char *key, int *nout) {
    *nout = 0;
    J v;
    if (j_find_key(j, key, &v)) return NULL;
    char **stop = NULL;
    int n = 0;
    if (j_peek(&v) == '[') {
        J a = v;
        while (1) {
            char *s2 = j_arr_str_next(&a);
            if (!s2) break;
            char **tmp = realloc(stop, sizeof(char *) * (size_t)(n + 1));
            if (!tmp) { free(s2); break; }
            stop = tmp; stop[n++] = s2;
        }
    } else {
        char *s2 = j_str(&v);
        if (s2) { stop = malloc(sizeof(char *)); if (stop) stop[n++] = s2; else free(s2); }
    }
    *nout = n;
    return stop;
}

static int handle_openai_chat(int fd, const char *body, size_t blen) {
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

    J msgarr;
    if (j_find_key(&j, "messages", &msgarr)) {
        free(model);
        chat_tools_free(tools, ntools);
        for (int i = 0; i < nstop; i++) free(stop[i]);
        free(stop);
        return http_reply(fd, 400, "Bad Request", "{\"error\":{\"message\":\"messages required\"}}\n");
    }
    ChatMsg *msgs = calloc(64, sizeof(ChatMsg));
    int nm = 0, capm = 64;
    J m;
    while (!j_arr_next(&msgarr, &m)) {
        if (nm == capm) {
            capm *= 2;
            ChatMsg *tmp = realloc(msgs, sizeof(ChatMsg) * (size_t)capm);
            if (!tmp) break;
            msgs = tmp;
        }
        char *role = NULL, *content = NULL;
        j_get_str(&m, "role", &role);
        content = msg_content(&m, &temps);
        // An assistant turn that asked for tools keeps them in `tool_calls`, and
        // its content is usually null. Put the call back into the content in
        // the checkpoint's own form: the next prompt then continues the
        // exchange instead of showing an empty assistant turn.
        J tcs;
        if (!j_find_key(&m, "tool_calls", &tcs)) {
            SB cb = {0};
            J e;
            while (!j_arr_next(&tcs, &e)) {
                J fn;
                if (j_find_key(&e, "function", &fn)) continue;
                char *n = NULL, *a = NULL;
                j_get_str(&fn, "name", &n);
                j_get_str(&fn, "arguments", &a);
                if (!n) { free(a); continue; }
                if (sb_s(&cb, "<tool_call>\n<function=") || sb_s(&cb, n) || sb_s(&cb, ">\n")) { free(n); free(a); break; }
                free(n);
                // `arguments` is a JSON object string. Replay its members as the
                // template's <parameter=name>value</parameter> pairs, values
                // verbatim so numbers and nested objects stay as they were.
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
                        int ok = sv && !sb_s(&cb, "<parameter=") && !sb_s(&cb, k) && !sb_s(&cb, ">\n") &&
                                 !sb_s(&cb, sv) && !sb_s(&cb, "\n</parameter>\n");
                        free(sv);
                        free(k);
                        if (!ok) break;
                        j_skip(&aj);            // past the value
                    }
                }
                free(a);
                if (sb_s(&cb, "</function>\n</tool_call>\n")) break;
            }
            if (cb.p) {
                size_t ln = content ? strlen(content) : 0, cn = cb.n;
                char *merged = malloc(ln + cn + 2);
                if (merged) {
                    if (ln) memcpy(merged, content, ln);
                    if (ln && cn) merged[ln++] = '\n';
                    memcpy(merged + ln, cb.p, cn);
                    merged[ln + cn] = 0;
                    free(content);
                    content = merged;
                }
                free(cb.p);
            }
        }
        msgs[nm].role = role ? role : strdup("user");
        msgs[nm].content = content ? content : strdup("");
        nm++;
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
    for (int i = 0; i < nm; i++) { free((void*)msgs[i].role); free((void*)msgs[i].content); }
    free(msgs);
    if (plen < 0) {
        // Only out-of-memory gets here: the retry grew the buffer until the
        // render passed, so this is a genuine failure, not a size problem.
        char b[256];
        snprintf(b, sizeof b,
            "{\"error\":{\"message\":\"cannot render a %ld-byte prompt\"}}\n", (long)tcap);
        free(text); free(model);
        chat_tools_free(tools, ntools);
        for (int i = 0; i < nstop; i++) free(stop[i]);
        free(stop);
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
    for (int i = 0; i < nstop; i++) free(stop[i]);
    free(stop);
    free(text);
    free(model);
    imgtemps_clear(&temps);
    return rc;
}

static void sb_printf(SB *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int k = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (k < 0) { va_end(ap2); return; }
    size_t need = b->n + (size_t)k + 1;
    if (need > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 4096;
        while (nc < need) nc *= 2;
        char *np = realloc(b->p, nc);
        if (!np) { va_end(ap2); return; }
        b->p = np; b->cap = nc;
    }
    vsnprintf(b->p + b->n, b->cap - b->n, fmt, ap2);
    va_end(ap2);
    b->n += (size_t)k;
}

// /api/embed (mode 0), OpenAI /v1/embeddings (mode 1), legacy /api/embeddings
// (mode 2). The runtime returns mean-pooled, L2-normalised vectors.
static int handle_embed(int fd, const char *body, size_t blen, int mode) {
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

// A client that opens a connection and dribbles bytes must not pin the single
// accept loop forever. Reads (header + body) time out at 30 s; writes get a
// longer budget so a slow reader can still drain a streamed answer.
static void sock_timeouts(int fd) {
    struct timeval rv = { 30, 0 }, sv = { 60, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rv, sizeof rv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &sv, sizeof sv);
}

static int srv_listen(const char *host, int port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return -1;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    // Same policy as the engine: opt in to the LAN with host = 0.0.0.0,
    // everything else stays on loopback.
    a.sin_addr.s_addr = (host && !strcmp(host, "0.0.0.0"))
                            ? htonl(INADDR_ANY) : htonl(INADDR_LOOPBACK);
    a.sin_port = htons(port);
    if (bind(s, (struct sockaddr*)&a, sizeof a) < 0) { close(s); return -1; }
    if (listen(s, 8) < 0) { close(s); return -1; }
    return s;
}

// Locate a compatible mmproj next to the model when --mmproj was not given.
static int find_mmproj(const char *model, char *out, size_t cap) {
    int dim = vision_peek_model_dim(model);
    return vision_find_for_model(model, dim, NULL, out, cap, NULL, 0);
}


// ---- /v1/audio/transcriptions -------------------------------------------

static AsrEngine *g_asr;
static int g_asr_tried;
static char g_asr_err[512];

static void asr_evicted(void *user, const char *name) {
    (void)name;
    if (g_asr == user) { asr_close(g_asr); g_asr = NULL; g_asr_tried = 0; }
}

static AsrEngine *serve_asr(void) {
    if (!g_asr_tried) {
        const char *mp = getenv("KEPLER_ASR_ONNX");
        if (!mp || !*mp) mp = asr_default_model();
        long long need = mp && *mp ? slot_file_mb(mp) : 0;
        char perr[512];
        if (need <= 0 && mp && *mp) need = 1;   // never admit a known path for free
        if (g_pool && slot_pool_make_room(g_pool, need, 0, "llm", perr, sizeof perr)) {
            snprintf(g_asr_err, sizeof g_asr_err, "%s", perr);
            fprintf(stderr, "serve: native ASR unavailable: %s\n", g_asr_err);
            g_asr_tried = 1;
            return NULL;
        }
        g_asr_tried = 1;
        g_asr = asr_open(NULL, NULL, NULL, g_asr_err, sizeof g_asr_err);
        if (!g_asr)
            fprintf(stderr, "serve: native ASR unavailable: %s\n", g_asr_err);
        else {
            if (g_pool && slot_pool_add(g_pool, "asr", g_asr, asr_evicted,
                                        asr_ram_mb(g_asr), asr_vram_mb(g_asr), 0,
                                        perr, sizeof perr))
                fprintf(stderr, "serve: slot pool: asr not counted: %s\n", perr);
            fprintf(stderr, "serve: native ASR ready (own kernels)\n");
        }
    }
    return g_asr;
}

static void asr_cost_refresh(void) {
    if (g_pool && g_asr)
        slot_pool_update(g_pool, "asr", asr_ram_mb(g_asr), asr_vram_mb(g_asr));
}

// Headers are ASCII and the keys we look for are short; a tiny
// case-insensitive search keeps serve.c free of feature-test macros.
static const char *find_ci(const char *h, const char *needle) {
    if (!h || !needle) return NULL;
    size_t n = strlen(needle);
    for (; *h; h++) {
        size_t i = 0;
        while (i < n && h[i] &&
               (h[i] == needle[i] ||
                (h[i] >= 'A' && h[i] <= 'Z' && h[i] + 32 == needle[i])))
            i++;
        if (i == n) return h;
    }
    return NULL;
}

static const char *find_bytes(const char *h, size_t n, const char *needle,
                              size_t m) {
    if (m == 0 || n < m) return NULL;
    for (size_t i = 0; i + m <= n; i++)
        if (!memcmp(h + i, needle, m)) return h + i;
    return NULL;
}

// key="value" or key=value inside one part's headers; the key must start a
// token so "name" does not match inside "filename".
static int part_value(const char *h, size_t hn, const char *key, char *out,
                      size_t cap) {
    size_t kl = strlen(key);
    out[0] = 0;
    for (size_t i = 0; i + kl < hn; i++) {
        if (i && !strchr(" \t;:\r\n", h[i - 1])) continue;
        if (memcmp(h + i, key, kl)) continue;
        size_t j = i + kl;
        if (j >= hn || h[j] != '=') continue;
        j++;
        char q = 0;
        if (j < hn && h[j] == '"') { q = '"'; j++; }
        size_t k = 0;
        while (j < hn && k + 1 < cap) {
            char c = h[j];
            if (q ? c == q : (c == ';' || c == ' ' || c == '\r' || c == '\n'))
                break;
            out[k++] = c;
            j++;
        }
        out[k] = 0;
        return 0;
    }
    return -1;
}

static int handle_transcriptions(int fd, const char *head, const char *body,
                                 size_t blen) {
    const char *ct = find_ci(head, "content-type:");
    if (!ct || !find_ci(ct, "multipart/form-data"))
        return reply_error(fd, 400, "Bad Request",
                           "expected multipart/form-data with a file part");
    const char *bp = find_ci(ct, "boundary=");
    if (!bp)
        return reply_error(fd, 400, "Bad Request", "missing multipart boundary");
    bp += 9;
    char boundary[200];
    size_t bn = 0;
    char q = 0;
    if (*bp == '"') { q = '"'; bp++; }
    while (*bp && bn + 1 < sizeof boundary) {
        char c = *bp;
        if (q ? c == q : (c == ';' || c == ' ' || c == '\r' || c == '\n'))
            break;
        boundary[bn++] = c;
        bp++;
    }
    boundary[bn] = 0;
    if (!bn) return reply_error(fd, 400, "Bad Request", "empty multipart boundary");

    char delim[220];
    int dn = snprintf(delim, sizeof delim, "--%s", boundary);
    const char *p = find_bytes(body, blen, delim, (size_t)dn);
    if (!p) return reply_error(fd, 400, "Bad Request", "malformed multipart body");

    char *audio = NULL;
    size_t alen = 0;
    char fmt[32] = "json", lang[32] = "";
    while (p) {
        p += dn;
        if (p + 2 <= body + blen && p[0] == '-' && p[1] == '-') break;  // closing
        if (p + 2 <= body + blen && p[0] == '\r' && p[1] == '\n') p += 2;
        const char *he = find_bytes(p, (size_t)(body + blen - p), "\r\n\r\n", 4);
        if (!he) break;
        size_t hn = (size_t)(he - p);
        const char *data = he + 4;
        const char *nx = find_bytes(data, (size_t)(body + blen - data), delim,
                                    (size_t)dn);
        if (!nx) break;
        size_t dlen = (size_t)(nx - data);
        if (dlen >= 2) dlen -= 2;              // CRLF before the delimiter
        char name[64], fname[256];
        part_value(p, hn, "name", name, sizeof name);
        part_value(p, hn, "filename", fname, sizeof fname);
        if (fname[0] || !strcmp(name, "file")) {
            unsigned char *na = malloc(dlen ? dlen : 1);
            if (!na) { free(audio); return reply_error(fd, 500, "Internal Server Error", "out of memory"); }
            memcpy(na, data, dlen);
            free(audio);
            audio = (char *)na;
            alen = dlen;
        } else if (!strcmp(name, "response_format")) {
            size_t k = dlen < sizeof fmt - 1 ? dlen : sizeof fmt - 1;
            memcpy(fmt, data, k);
            fmt[k] = 0;
        } else if (!strcmp(name, "language")) {
            size_t k = dlen < sizeof lang - 1 ? dlen : sizeof lang - 1;
            memcpy(lang, data, k);
            lang[k] = 0;
        }
        p = nx;
    }
    if (!audio || alen < 44) {
        free(audio);
        return reply_error(fd, 400, "Bad Request", "no WAV file part found");
    }

    const char *rt = getenv("XDG_RUNTIME_DIR");
    char tmpl[PATH_MAX];
    snprintf(tmpl, sizeof tmpl, "%s/kepler-asr-XXXXXX.wav",
             rt && *rt ? rt : "/tmp");
    int tfd = mkstemps(tmpl, 4);
    if (tfd < 0) {
        free(audio);
        return reply_error(fd, 500, "Internal Server Error", "cannot create temp file");
    }
    int bad = 0;
    size_t off = 0;
    while (off < alen) {
        ssize_t w = write(tfd, audio + off, alen - off);
        if (w <= 0) { bad = 1; break; }
        off += (size_t)w;
    }
    close(tfd);
    free(audio);
    if (bad) {
        unlink(tmpl);
        return reply_error(fd, 500, "Internal Server Error", "cannot write temp WAV");
    }

    AsrEngine *a = serve_asr();
    if (!a) {
        unlink(tmpl);
        return reply_error(fd, 503, "Service Unavailable",
                           g_asr_err[0] ? g_asr_err : "native ASR unavailable");
    }
    char err[512] = {0};
    char *text = asr_transcribe_wav(a, tmpl, err, sizeof err);
    asr_cost_refresh();
    unlink(tmpl);
    if (!text)
        return reply_error(fd, 422, "Unprocessable Entity",
                           err[0] ? err : "transcription failed");

    if (!strcmp(fmt, "text")) {
        swrite_s(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\n"
                     "Connection: close\r\n\r\n");
        if (*text) swrite_s(fd, text);
        swrite_s(fd, "\n");
        g_status = 200;
        free(text);
        return 0;
    }
    char *b = NULL;
    size_t n = 0, cap = 0;
    BUF_S(b, n, cap, "{\"text\":\"");
    json_escape_cat(&b, &n, &cap, text);
    if (!strcmp(fmt, "verbose_json")) {
        BUF_S(b, n, cap, "\",\"task\":\"transcribe\",\"language\":\"");
        json_escape_cat(&b, &n, &cap, lang[0] ? lang : "ru");
        BUF_S(b, n, cap, "\"}");
    } else {
        BUF_S(b, n, cap, "\"}");
    }
    BUF_C(b, n, cap, '\n');
    free(text);
    if (!b) return reply_error(fd, 500, "Internal Server Error", "out of memory");
    int rc = http_reply(fd, 200, "OK", b);
    free(b);
    return rc;
}

// ---- /v1/audio/speech -----------------------------------------------------

static TtsEngine *g_tts;
static int g_tts_tried;
static char g_tts_err[512];

static void tts_evicted(void *user, const char *name) {
    (void)name;
    if (g_tts == user) { tts_close(g_tts); g_tts = NULL; g_tts_tried = 0; }
}

static TtsEngine *serve_tts(void) {
    if (!g_tts_tried) {
        const char *mp = getenv("KEPLER_TTS_ONNX");
        if (!mp || !*mp) mp = tts_default_model();
        long long need = mp && *mp ? slot_file_mb(mp) : 0;
        if (need <= 0 && mp && *mp) need = 1;
        char perr[512];
        if (g_pool && slot_pool_make_room(g_pool, need, 0, "llm", perr, sizeof perr)) {
            snprintf(g_tts_err, sizeof g_tts_err, "%s", perr);
            fprintf(stderr, "serve: native TTS unavailable: %s\n", g_tts_err);
            g_tts_tried = 1;
            return NULL;
        }
        g_tts_tried = 1;
        g_tts = tts_open(NULL, NULL, NULL, g_tts_err, sizeof g_tts_err);
        if (!g_tts)
            fprintf(stderr, "serve: native TTS unavailable: %s\n", g_tts_err);
        else {
            if (g_pool && slot_pool_add(g_pool, "tts", g_tts, tts_evicted,
                                        tts_ram_mb(g_tts), tts_vram_mb(g_tts), 0,
                                        perr, sizeof perr))
                fprintf(stderr, "serve: slot pool: tts not counted: %s\n", perr);
            fprintf(stderr, "serve: native TTS ready (own kernels, %d Hz)\n",
                    tts_rate(g_tts));
        }
    }
    return g_tts;
}

static void tts_cost_refresh(void) {
    if (g_pool && g_tts)
        slot_pool_update(g_pool, "tts", tts_ram_mb(g_tts), tts_vram_mb(g_tts));
}

static void put_le16(uint8_t *p, unsigned v) {
    p[0] = (uint8_t)(v & 0xff);
    p[1] = (uint8_t)((v >> 8) & 0xff);
}
static void put_le32(uint8_t *p, unsigned long v) {
    p[0] = (uint8_t)(v & 0xff);
    p[1] = (uint8_t)((v >> 8) & 0xff);
    p[2] = (uint8_t)((v >> 16) & 0xff);
    p[3] = (uint8_t)((v >> 24) & 0xff);
}

// Streamed speech: headers go out first, then each sentence is synthesized
// and written as soon as it is ready. The native TTS decoder itself streams
// in chunks, so the client hears the first part of a long sentence while the
// rest is still on the card. The body has no Content-Length and is closed by
// the connection (same as the other streaming endpoints); a WAV reader still
// wants sizes in the header, so they are the usual "unknown" 0xffffffff,
// which ffmpeg, mpv and browsers accept.
typedef struct {
    int fd;
    int failed;
} SpeechSink;

static int speech_chunk(void *ctx, const float *pcm, size_t n) {
    SpeechSink *s = ctx;
    short buf[4096];
    for (size_t pos = 0; pos < n; ) {
        size_t k = n - pos < sizeof buf / sizeof buf[0]
                   ? n - pos : sizeof buf / sizeof buf[0];
        for (size_t q = 0; q < k; q++) {
            double v = pcm[pos + q];
            if (v > 1) v = 1;
            if (v < -1) v = -1;
            buf[q] = (short)lrint(v * 32767.0);
        }
        if (swrite(s->fd, (const char *)buf, k * sizeof buf[0])) {
            s->failed = 1;
            return 1;
        }
        pos += k;
    }
    return 0;
}

static int speech_stream(int fd, TtsEngine *t, const char *text, int pcm_out) {
    int n = 0;
    char **sent = speech_split(text, &n);
    if (!sent) return reply_error(fd, 500, "Internal Server Error", "out of memory");
    if (!n) {
        speech_free(sent, n);
        return reply_error(fd, 422, "Unprocessable Entity", "nothing to speak");
    }
    // Same rule as chat: the voice clips fragments that are too short.
    speech_merge_short(sent, &n, 16);

    int rate = tts_rate(t);
    char ct[64], head[256];
    if (pcm_out) snprintf(ct, sizeof ct, "audio/pcm; rate=%d", rate);
    else         snprintf(ct, sizeof ct, "audio/wav");
    snprintf(head, sizeof head,
             "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nConnection: close\r\n\r\n", ct);
    int rc = swrite_s(fd, head);
    if (!rc) g_status = 200;
    if (!rc && !pcm_out) {
        uint8_t w[44];
        memset(w, 0, sizeof w);
        memcpy(w, "RIFF", 4);
        put_le32(w + 4, 0xffffffffu);
        memcpy(w + 8, "WAVEfmt ", 8);
        put_le32(w + 16, 16);
        put_le16(w + 20, 1);                    // PCM
        put_le16(w + 22, 1);                    // mono
        put_le32(w + 24, (unsigned long)rate);
        put_le32(w + 28, (unsigned long)rate * 2);
        put_le16(w + 32, 2);
        put_le16(w + 34, 16);
        memcpy(w + 36, "data", 4);
        put_le32(w + 40, 0xffffffffu);
        rc = swrite(fd, (const char *)w, sizeof w);
    }

    for (int i = 0; i < n && !rc; i++) {
        char err[512] = {0};
        SpeechSink sink = { fd, 0 };
        int srr = tts_synthesize_stream(t, sent[i], speech_chunk, &sink,
                                        err, sizeof err);
        if (srr < 0) {
            // The status line is long gone, so the only honest signal left is
            // a truncated body plus a log line; do not glue the next
            // sentence on as if nothing happened.
            fprintf(stderr, "serve: speech failed at '%s': %s\n",
                    sent[i], err[0] ? err : "synthesis failed");
            rc = -1;
            break;
        }
        if (sink.failed) rc = -1;
    }
    speech_free(sent, n);
    return rc;
}

static int handle_speech(int fd, const char *body, size_t blen) {
    J obj = { body, body + blen };
    char *text = NULL;
    if (j_get_str(&obj, "input", &text) || !text || !*text) {
        free(text);
        return reply_error(fd, 400, "Bad Request", "missing 'input' text");
    }
    char *fmt = NULL;
    j_get_str(&obj, "response_format", &fmt);
    const char *rf = fmt && *fmt ? fmt : "wav";
    int pcm_out = !strcmp(rf, "pcm");
    if (!pcm_out && strcmp(rf, "wav")) {
        char msg[160];
        snprintf(msg, sizeof msg,
                 "response_format '%s' is not supported; use wav or pcm", rf);
        free(fmt);
        free(text);
        return reply_error(fd, 400, "Bad Request", msg);
    }
    double speed = j_get_num(&obj, "speed", 1.0);
    if (speed != 1.0) {
        free(fmt);
        free(text);
        return reply_error(fd, 400, "Bad Request",
                           "speed is not supported by the native VITS model");
    }
    free(fmt);

    TtsEngine *t = serve_tts();
    if (!t) {
        free(text);
        return reply_error(fd, 503, "Service Unavailable",
                           g_tts_err[0] ? g_tts_err : "native TTS unavailable");
    }
    if (j_get_bool(&obj, "stream", 0)) {
        int rc = speech_stream(fd, t, text, pcm_out);
        tts_cost_refresh();
        free(text);
        return rc;
    }
    float *pcm = NULL;
    size_t n = 0;
    char err[512] = {0};
    int synth_rc = tts_synthesize(t, text, &pcm, &n, err, sizeof err);
    tts_cost_refresh();
    if (synth_rc) {
        free(text);
        return reply_error(fd, 422, "Unprocessable Entity",
                           err[0] ? err : "synthesis failed");
    }
    free(text);
    int rate = tts_rate(t);

    short *s16 = malloc((n ? n : 1) * sizeof *s16);
    if (!s16) { free(pcm); return reply_error(fd, 500, "Internal Server Error", "out of memory"); }
    for (size_t i = 0; i < n; i++) {
        double v = pcm[i];
        if (v > 1) v = 1;
        if (v < -1) v = -1;
        s16[i] = (short)lrint(v * 32767.0);
    }
    free(pcm);
    size_t data = n * sizeof *s16;

    int rc;
    if (pcm_out) {
        char ct[64];
        snprintf(ct, sizeof ct, "audio/pcm; rate=%d", rate);
        rc = http_reply_bytes(fd, 200, "OK", ct, s16, data);
    } else {
        size_t total = 44 + data;
        uint8_t *wav = malloc(total ? total : 1);
        if (!wav) { free(s16); return reply_error(fd, 500, "Internal Server Error", "out of memory"); }
        memcpy(wav, "RIFF", 4);
        put_le32(wav + 4, (unsigned long)(36 + data));
        memcpy(wav + 8, "WAVEfmt ", 8);
        put_le32(wav + 16, 16);
        put_le16(wav + 20, 1);              // PCM
        put_le16(wav + 22, 1);              // mono
        put_le32(wav + 24, (unsigned long)rate);
        put_le32(wav + 28, (unsigned long)rate * 2);
        put_le16(wav + 32, 2);              // block align
        put_le16(wav + 34, 16);             // bits
        memcpy(wav + 36, "data", 4);
        put_le32(wav + 40, (unsigned long)data);
        memcpy(wav + 44, s16, data);
        rc = http_reply_bytes(fd, 200, "OK", "audio/wav", wav, total);
        free(wav);
    }
    free(s16);
    return rc;
}

static int serve_connection(int c) {
    sock_timeouts(c);

    char head[8192];
    int hlen = read_header(c, head, sizeof head);
    if (hlen < 0) { close(c); return 0; }
    int method; char path[256];
    if (parse_req_line(head, &method, path, sizeof path) < 0) { close(c); return 0; }
    int cl = get_content_length(head);
    char *body = NULL; size_t blen = 0;
    if (cl < 0) {
        http_reply(c, 413, "Payload Too Large",
                   "{\"error\":\"bad or too large Content-Length\"}\n");
        close(c);
        return 0;
    }
    if (read_body(c, &body, &blen, (size_t)cl) < 0) {
        free(body);
        http_reply(c, 400, "Bad Request", "{\"error\":\"truncated request body\"}\n");
        close(c);
        return 0;
    }
    if (method == 1 && !find_ci(head, "multipart/form-data") &&
        json_body_bad(body, blen)) {
        free(body);
        reply_error(c, 400, "Bad Request", "request body is not a JSON object");
        close(c);
        return 0;
    }
    uint64_t req_t0 = now_ns();
    g_status = 0;

    int rc = -1;
    if (!strcmp(path, "/api/version") && method == 0) {
        char b[64];
        snprintf(b, sizeof b, "{\"version\":\"%s\"}\n", KEPLER_VERSION);
        rc = http_reply(c, 200, "OK", b);
    } else if (!strcmp(path, "/api/tags") && method == 0) {
        char *b = NULL; size_t n = 0, cap = 0;
        BUF_S(b, n, cap, "{\"models\":[{\"name\":\"");
        json_escape_cat(&b, &n, &cap, g_model_name);
        BUF_S(b, n, cap, "\"}]}\n");
        BUF_C(b, n, cap, 0);
        rc = b ? http_reply(c, 200, "OK", b) : -1;
        free(b);
    } else if (!strcmp(path, "/api/show")) {
        char *b = NULL; size_t n = 0, cap = 0;
        BUF_S(b, n, cap, "{\"model\":\"");
        json_escape_cat(&b, &n, &cap, g_model_name);
        char tail[160];
        snprintf(tail, sizeof tail,
            "\",\"details\":{\"format\":\"gguf\",\"family\":\"qwen35\","
            "\"families\":[\"qwen35\"]},\"model_info\":{\"general.architecture\":\"qwen35\","
            "\"context_length\":%d},\"backend\":\"%s\"}\n",
            g_ctx, rt_gpu_active(g_rt) ? "gpu" : "cpu");
        BUF_S(b, n, cap, tail);
        BUF_C(b, n, cap, 0);
        rc = b ? http_reply(c, 200, "OK", b) : -1;
        free(b);
    } else if (!strcmp(path, "/api/ps") && method == 0) {
        char *b = NULL; size_t n = 0, cap = 0;
        BUF_S(b, n, cap, "{\"models\":[{\"name\":\"");
        json_escape_cat(&b, &n, &cap, g_model_name);
        BUF_S(b, n, cap, "\",\"size\":0}]}\n");
        BUF_C(b, n, cap, 0);
        rc = b ? http_reply(c, 200, "OK", b) : -1;
        free(b);
    } else if (!strcmp(path, "/api/embed") && method == 1)
        rc = handle_embed(c, body, blen, 0);
    else if (!strcmp(path, "/api/embeddings") && method == 1)
        rc = handle_embed(c, body, blen, 2);
    else if (!strcmp(path, "/v1/embeddings") && method == 1)
        rc = handle_embed(c, body, blen, 1);
    else if (!strcmp(path, "/api/generate") && method == 1)
        rc = handle_generate(c, body, blen);
    else if (!strcmp(path, "/api/chat") && method == 1)
        rc = handle_chat(c, body, blen);
    else if (!strcmp(path, "/v1/chat/completions") && method == 1)
        rc = handle_openai_chat(c, body, blen);
    else if (!strcmp(path, "/v1/audio/transcriptions") && method == 1)
        rc = handle_transcriptions(c, head, body, blen);
    else if (!strcmp(path, "/v1/audio/speech") && method == 1)
        rc = handle_speech(c, body, blen);
    else if (!strcmp(path, "/v1/models") && method == 0) {
        char b[512];
        snprintf(b, sizeof b,
            "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
            "\"created\":0,\"owned_by\":\"kepler\"}]}\n", g_model_name);
        rc = http_reply(c, 200, "OK", b);
    }
    else
        rc = http_reply(c, 404, "Not Found", "{\"error\":\"not found\"}\n");

    if (rc && !g_status) {
        const char *why = rt_last_error();
        reply_error(c, 500, "Internal Server Error",
                    why && *why ? why : "generation failed");
    }
    double req_ms = (double)(now_ns() - req_t0) / 1e6;
    fprintf(stderr, "serve: %s %s -> %d%s (%.1f ms)\n",
            method == 0 ? "GET" : method == 1 ? "POST" : "OTHER", path,
            g_status ? g_status : (rc ? 499 : 200),
            rc && !g_status ? " client-gone" : "", req_ms);
    free(body);
    close(c);
    return 0;
}

// ---- request queue ---------------------------------------------------------
// One worker owns the single runtime/device, so requests are serialised, but
// the accept loop does not block behind a long generation or a slow client:
// connections wait in a bounded FIFO. A waiter that exceeds
// KLLM_QUEUE_TIMEOUT gets 503 instead of pinning a socket forever, and a full
// queue fails immediately. KLLM_QUEUE_MAX defaults to 8 (hard max 32).
#define SRV_QMAX 32
typedef struct { int fd; double t_enq; } QueuedReq;
static QueuedReq g_q[SRV_QMAX];
static int g_q_head, g_q_count;
static int g_q_max = 8;
static double g_q_timeout = 60.0;
static int g_q_stop;
static int g_q_started;
static pthread_mutex_t g_q_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_q_cv  = PTHREAD_COND_INITIALIZER;
static pthread_t g_q_thread;

static double now_sec(void) {
    return (double)now_ns() / 1e9;
}

// Raw 503 writer usable from both the accept loop and the worker: it does not
// touch the shared g_status that the request logger uses.
static void queue_busy_reply(int fd, const char *reason) {
    char body[128];
    snprintf(body, sizeof body, "{\"error\":\"server busy: %s\"}\n", reason);
    char head[256];
    int n = snprintf(head, sizeof head,
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
        "Content-Length: %zu\r\nRetry-After: 1\r\nConnection: close\r\n\r\n",
        strlen(body));
    if (n <= 0 || swrite(fd, head, (size_t)n) == 0)
        swrite(fd, body, strlen(body));
    // Drain the unread request before close: closing with bytes still queued
    // makes the kernel send RST, and the client can lose our 503 response.
    shutdown(fd, SHUT_WR);
    char tmp[512];
    while (recv(fd, tmp, sizeof tmp, MSG_DONTWAIT) > 0) {}
}

static int queue_push(int fd) {
    pthread_mutex_lock(&g_q_mtx);
    if (g_q_stop || g_q_count >= g_q_max) {
        pthread_mutex_unlock(&g_q_mtx);
        return -1;
    }
    QueuedReq *q = &g_q[(g_q_head + g_q_count) % SRV_QMAX];
    q->fd = fd;
    q->t_enq = now_sec();
    g_q_count++;
    pthread_cond_signal(&g_q_cv);
    pthread_mutex_unlock(&g_q_mtx);
    return 0;
}

static void queue_expire(void) {
    int expired[SRV_QMAX];
    int nexp = 0;
    double now = now_sec();
    pthread_mutex_lock(&g_q_mtx);
    int keep = 0;
    for (int i = 0; i < g_q_count; i++) {
        QueuedReq *q = &g_q[(g_q_head + i) % SRV_QMAX];
        if (g_q_timeout > 0 && now - q->t_enq >= g_q_timeout)
            expired[nexp++] = q->fd;
        else
            g_q[(g_q_head + keep++) % SRV_QMAX] = *q;
    }
    g_q_count = keep;
    pthread_mutex_unlock(&g_q_mtx);
    for (int i = 0; i < nexp; i++) {
        queue_busy_reply(expired[i], "request queue timeout");
        close(expired[i]);
    }
}

// Connections refused because the queue is full may not have sent their
// request bytes yet; writing 503 and closing immediately would race with the
// client's send and turn the reply into RST. Hold them briefly until their
// request is readable (or 1 s passes), drain it, then answer.
#define SRV_REJMAX 32
typedef struct { int fd; double deadline; const char *reason; } RejectReq;
static RejectReq g_rej[SRV_REJMAX];
static int g_nrej;

static void queue_reject_add(int fd, const char *reason) {
    if (g_nrej < SRV_REJMAX) {
        RejectReq *r = &g_rej[g_nrej++];
        r->fd = fd;
        r->deadline = now_sec() + 1.0;
        r->reason = reason;
    } else {
        queue_busy_reply(fd, reason);
        close(fd);
    }
}

static void queue_reject_poll(void) {
    double now = now_sec();
    int keep = 0;
    for (int i = 0; i < g_nrej; i++) {
        RejectReq *r = &g_rej[i];
        struct pollfd pfd = { r->fd, POLLIN, 0 };
        int ready = poll(&pfd, 1, 0) > 0;
        if (ready) {
            char tmp[1024];
            while (recv(r->fd, tmp, sizeof tmp, MSG_DONTWAIT) > 0) {}
        }
        if (ready || now >= r->deadline) {
            queue_busy_reply(r->fd, r->reason);
            close(r->fd);
        } else {
            g_rej[keep++] = *r;
        }
    }
    g_nrej = keep;
}

static void queue_reject_flush(void) {
    for (int i = 0; i < g_nrej; i++) {
        queue_busy_reply(g_rej[i].fd, g_rej[i].reason);
        close(g_rej[i].fd);
    }
    g_nrej = 0;
}

// ---- idle prewarm ---------------------------------------------------------
// Optional residents (voice engines, vision projector) still load lazily on
// the first request that needs them, but KLLM_PREWARM=asr,tts,vision (or
// `all`) lets the single worker load them after the server has been idle for
// KLLM_PREWARM_IDLE_MS (default 5000 ms). Any queued request wakes the worker
// immediately; the gate closes for the whole request, so prewarm never races
// the foreground path or holds the device while a request is being served.
#define PREWARM_ASR    1u
#define PREWARM_TTS    2u
#define PREWARM_VISION 4u
static unsigned g_prewarm_mask;
static unsigned g_prewarm_tried;
static long long g_prewarm_idle_ms = 5000;
static IdlePrewarmGate *g_prewarm_gate;

static void prewarm_configure(void) {
    const char *v = getenv("KLLM_PREWARM");
    if (v && *v && strcmp(v, "0") && strcasecmp(v, "off") && strcasecmp(v, "none")) {
        if (!strcmp(v, "1") || !strcasecmp(v, "on") || !strcasecmp(v, "all"))
            g_prewarm_mask = PREWARM_ASR | PREWARM_TTS | PREWARM_VISION;
        else {
            char buf[128];
            snprintf(buf, sizeof buf, "%s", v);
            for (char *p = buf; p && *p; ) {
                char *end = strchr(p, ',');
                if (end) *end = 0;
                while (*p == ' ' || *p == '\t') p++;
                char *e = p + strlen(p);
                while (e > p && (e[-1] == ' ' || e[-1] == '\t')) *--e = 0;
                if (!strcasecmp(p, "asr") || !strcasecmp(p, "voice"))
                    g_prewarm_mask |= PREWARM_ASR;
                else if (!strcasecmp(p, "tts") || !strcasecmp(p, "speech"))
                    g_prewarm_mask |= PREWARM_TTS;
                else if (!strcasecmp(p, "vision") || !strcasecmp(p, "vl"))
                    g_prewarm_mask |= PREWARM_VISION;
                else if (*p)
                    fprintf(stderr, "serve: prewarm: unknown engine '%s' "
                                    "(want asr, tts, vision or all)\n", p);
                if (!end) break;
                p = end + 1;
            }
        }
    }
    const char *q = getenv("KLLM_PREWARM_IDLE_MS");
    if (q && *q) {
        char *end = NULL;
        long long ms = strtoll(q, &end, 10);
        if (end != q && ms >= 0) g_prewarm_idle_ms = ms;
        else fprintf(stderr, "serve: prewarm: invalid KLLM_PREWARM_IDLE_MS='%s'\n", q);
    }
    if (!g_prewarm_mask) return;
    g_prewarm_gate = idle_gate_new(g_prewarm_idle_ms);
    if (!g_prewarm_gate) {
        fprintf(stderr, "serve: prewarm disabled: out of memory\n");
        g_prewarm_mask = 0;
        return;
    }
    fprintf(stderr, "serve: prewarm %s%s%s after %lld ms idle\n",
            g_prewarm_mask & PREWARM_ASR ? "asr " : "",
            g_prewarm_mask & PREWARM_TTS ? "tts " : "",
            g_prewarm_mask & PREWARM_VISION ? "vision" : "",
            g_prewarm_idle_ms);
}

static unsigned prewarm_next(void) {
    if (!g_prewarm_gate || !g_prewarm_mask) return 0;
    unsigned todo = g_prewarm_mask & ~g_prewarm_tried;
    if ((todo & PREWARM_ASR) && !g_asr && !g_asr_tried) return PREWARM_ASR;
    if ((todo & PREWARM_TTS) && !g_tts && !g_tts_tried) return PREWARM_TTS;
    if ((todo & PREWARM_VISION) && g_mmproj[0] && !g_vis) return PREWARM_VISION;
    g_prewarm_tried |= todo;      // already resident or not available
    return 0;
}

static void prewarm_run(unsigned bit) {
    g_prewarm_tried |= bit;
    if (bit == PREWARM_ASR) {
        fprintf(stderr, "serve: prewarm asr (idle)\n");
        (void)serve_asr();
    } else if (bit == PREWARM_TTS) {
        fprintf(stderr, "serve: prewarm tts (idle)\n");
        (void)serve_tts();
    } else if (bit == PREWARM_VISION) {
        fprintf(stderr, "serve: prewarm vision (idle)\n");
        (void)vision_ensure();
    }
}

static void queue_wait_ms(long long ms) {
    if (ms < 0) ms = 0;
    if (ms > 3600000) ms = 3600000;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += (time_t)(ms / 1000);
    ts.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    pthread_cond_timedwait(&g_q_cv, &g_q_mtx, &ts);
}

static void *queue_worker(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_q_mtx);
        if (g_q_stop) {
            pthread_mutex_unlock(&g_q_mtx);
            break;                 // main drains queued fds on shutdown
        }
        if (g_q_count == 0) {
            unsigned bit = prewarm_next();
            if (bit) {
                long long rem = idle_gate_remaining_ms(g_prewarm_gate);
                if (rem == 0) {
                    pthread_mutex_unlock(&g_q_mtx);
                    prewarm_run(bit);
                } else if (rem > 0) {
                    queue_wait_ms(rem);
                    pthread_mutex_unlock(&g_q_mtx);
                } else {
                    // Foreground is active on this gate (not expected for the
                    // single worker): park until it ends instead of prewarming.
                    pthread_cond_wait(&g_q_cv, &g_q_mtx);
                    pthread_mutex_unlock(&g_q_mtx);
                }
                continue;
            }
            pthread_cond_wait(&g_q_cv, &g_q_mtx);
            pthread_mutex_unlock(&g_q_mtx);
            continue;
        }
        QueuedReq q = g_q[g_q_head];
        g_q_head = (g_q_head + 1) % SRV_QMAX;
        g_q_count--;
        pthread_mutex_unlock(&g_q_mtx);
        if (g_prewarm_gate) idle_gate_foreground_begin(g_prewarm_gate);
        serve_connection(q.fd);
        if (g_prewarm_gate) idle_gate_foreground_end(g_prewarm_gate);
    }
    return NULL;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            printf("serve - OpenAI/Ollama-compatible HTTP server for kepler-llm\n"
                   "\n"
                   "usage: serve -m MODEL.gguf [options]\n"
                   "\n"
                   "  -m, --model PATH   GGUF file (or KLLM_MODEL)\n"
                   "      --ctx N        context size (default 8192, `auto` = fit VRAM)\n"
                   "      --port N       listen port (default from kepler.conf, else 11435)\n"
                   "      --host H       bind address (default from kepler.conf: 127.0.0.1;\n"
                   "                     use 0.0.0.0 to expose the server on the LAN)\n"
                   "      --config FILE  alternate kepler.conf\n"
                   "      --place P      device layout: auto (default), voice_gpu, voice_cpu,\n"
                   "                     llm_cpu, sequential (same as [runtime] place /\n"
                   "                     KEPLER_PLACE)\n"
                   "      --chat-mode M  tool-call format: auto (default), qwen, json, generic\n"
                   "      --prefix-cache DIR  keep the system+tools KV state across restarts\n"
                   "                     (default $XDG_CACHE_HOME/kepler/prefix, 32 files;\n"
                   "                     KLLM_PREFIX_DIR=off disables it)\n"
                   "      --mmproj FILE  vision projector (mmproj*.gguf); enables image\n"
                   "                     inputs. Auto-detected next to the model if omitted;\n"
                   "                     KLLM_VISION=0 disables it\n"
                   "  -h, --help         this text\n"
                   "\n"
                   "Endpoints: /api/generate /api/chat /api/embed /v1/chat/completions\n"
                   "           /v1/embeddings /v1/audio/transcriptions\n"
                   "           /v1/audio/speech /v1/models\n"
                   "           /api/tags /api/ps /api/version\n");
            return 0;
        }
    }

    KeplerConfig kc;
    kc_defaults(&kc);
    const char *place_arg = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--config") && i + 1 < argc) {
            setenv("KEPLER_CONFIG", argv[++i], 1);
        } else if (!strcmp(argv[i], "--place") && i + 1 < argc) {
            place_arg = argv[++i];
        }
    }
    kc_load_default(&kc);
    kc_export_kv(&kc);
    char place[16] = "", place_err[192] = "";
    if (kc_place_apply(&kc, place_arg, place, sizeof place, place_err, sizeof place_err)) {
        fprintf(stderr, "serve: %s\n", place_err);
        return 1;
    }
    if (!getenv("KLLM_CPU") && kc_backend_cpu(&kc)) setenv("KLLM_CPU", "1", 1);

    const char *model = getenv("KLLM_MODEL");
    if (!model && kc.model[0]) model = kc.model;
    int port = kc.port;
    const char *host = kc.host;
    const char *ep = getenv("KLLM_PORT");
    if (ep) port = atoi(ep);
    const char *eh = getenv("KLLM_HOST");
    if (eh) host = eh;
    int ctx = kc.ctx;
    const char *ec = getenv("KLLM_CTX");
    if (ec) ctx = atoi(ec);
    const char *mmproj = NULL;

    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "-m") || !strcmp(argv[i], "--model")) && i + 1 < argc) { model = argv[++i]; }
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) { port = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) { host = argv[++i]; }
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) { ctx = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--config") && i + 1 < argc) { i++; }
        else if (!strcmp(argv[i], "--place") && i + 1 < argc) { i++; }
        else if (!strcmp(argv[i], "--chat-mode") && i + 1 < argc) { g_chat_auto = argv[++i]; }
        else if (!strcmp(argv[i], "--prefix-cache") && i + 1 < argc) { setenv("KLLM_PREFIX_DIR", argv[++i], 1); }
        else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) { mmproj = argv[++i]; }
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 1; }
    }

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, handle_signal);
    signal(SIGTERM, handle_signal);

    if (kc.threads > 0 && !getenv("KLLM_THREADS")) {
        char tb[16];
        snprintf(tb, sizeof tb, "%d", kc.threads);
        setenv("KLLM_THREADS", tb, 1);
    }
    if (!model) {
        fprintf(stderr, "serve: no model selected\n"
                        "       use --model PATH, set KLLM_MODEL, or `kepler run <model>`\n");
        return 1;
    }
    if (ctx <= 0) {
        const char *gl = getenv("KLLM_GPU_LAYERS");
        if (gl && *gl) kc.n_gpu_layers = atoi(gl);
        kc.ctx = 0;
        kc_ctx_auto(model, &kc);
        ctx = kc.ctx;
    }
    // Vision: resolve the projector before the model loads. Qwen3.5-VL
    // image pads carry per-patch mrope positions on the CPU and GPU text
    // paths, so that server keeps the normal accelerator backend. Gemma 4
    // image embeddings still require the CPU text path. The projector itself
    // is loaded on the first image request.
    if (model) {
        const char *vo = getenv("KLLM_VISION");
        int vision_on = !(vo && (*vo == '0' || *vo == 'n' || *vo == 'N'));
        if (mmproj) snprintf(g_mmproj, sizeof g_mmproj, "%s", mmproj);
        else if (vision_on) find_mmproj(model, g_mmproj, sizeof g_mmproj);
        if (!vision_on) g_mmproj[0] = 0;
        int va = -1;
        if (g_mmproj[0] && vision_peek_arch(g_mmproj, &va, NULL, 0) == 0 &&
            va == VISION_ARCH_GEMMA4V)
            setenv("KLLM_CPU", "1", 1);
    }
    pool_init();
    g_rt = rt_new(model, ctx);
    if (!g_rt) { fprintf(stderr, "serve: failed to load model\n"); return 1; }
    pool_add_llm();
    g_ctx = ctx;
    g_model_file = model;
    prefix_cache_init();
    const char *base = strrchr(model, '/');
    g_model_name = base ? base + 1 : model;
    if (strcmp(g_chat_auto, "auto")) {
        g_chat_mode = chat_mode_parse(g_chat_auto);
        g_chat_mode_auto = 0;
    } else {
        // Auto: ask the tokenizer's own template how it renders ChatML.
        ChatMsg one[1] = {{"user", "hi"}};
        char probe[4096];
        g_chat_detected = CHAT_MODE_GENERIC;
        if (rt_chat_prompt(g_rt, one, 1, probe, sizeof probe, 0) > 0)
            g_chat_detected = chat_detect_mode(probe);
    }

    int srv = srv_listen(host, port);
    if (srv < 0) { fprintf(stderr, "serve: cannot listen on %s:%d\n", host, port); rt_free(g_rt); return 1; }
    char layout[128];
    kc_place_layout(place, layout, sizeof layout);
    fprintf(stderr, "serve: place=%s (%s)\n", place, layout);
    fprintf(stderr, "serve: model=%s host=%s port=%d ctx=%d backend=%s prefix=%s\n",
            g_model_name, host, port, ctx, rt_gpu_active(g_rt) ? "gpu" : "cpu",
            g_pfx_dir[0] ? g_pfx_dir : "off");

    const char *qm = getenv("KLLM_QUEUE_MAX");
    if (qm && *qm) {
        int v = atoi(qm);
        if (v >= 1 && v <= SRV_QMAX) g_q_max = v;
    }
    const char *qt = getenv("KLLM_QUEUE_TIMEOUT");
    if (qt && *qt) {
        g_q_timeout = atof(qt);
        if (g_q_timeout < 0) g_q_timeout = 0;
    }
    prewarm_configure();
    if (pthread_create(&g_q_thread, NULL, queue_worker, NULL)) {
        fprintf(stderr, "serve: cannot start worker: %s\n", strerror(errno));
        close(srv);
        if (g_prewarm_gate) { idle_gate_free(g_prewarm_gate); g_prewarm_gate = NULL; }
        rt_snapshot_free(g_snap);
        if (g_asr) asr_close(g_asr);
        if (g_tts) tts_close(g_tts);
        if (g_vis) vision_free(g_vis);
        rt_free(g_rt);
        slot_pool_destroy(g_pool);
        return 1;
    }
    g_q_started = 1;
    fprintf(stderr, "serve: queue max=%d timeout=%gs\n",
            g_q_max, g_q_timeout);

    while (!g_done) {
        queue_expire();
        queue_reject_poll();
        struct pollfd pfd = { srv, POLLIN, 0 };
        int pr = poll(&pfd, 1, g_nrej ? 50 : 200);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        int c = accept(srv, NULL, NULL);
        if (c < 0) continue;
        if (queue_push(c))
            queue_reject_add(c, "request queue full");
    }
    pthread_mutex_lock(&g_q_mtx);
    g_q_stop = 1;
    pthread_cond_broadcast(&g_q_cv);
    pthread_mutex_unlock(&g_q_mtx);
    if (g_q_started) pthread_join(g_q_thread, NULL);
    if (g_prewarm_gate) {
        idle_gate_stop(g_prewarm_gate);
        idle_gate_free(g_prewarm_gate);
        g_prewarm_gate = NULL;
    }
    int pending[SRV_QMAX], npending = 0;
    pthread_mutex_lock(&g_q_mtx);
    while (g_q_count > 0) {
        pending[npending++] = g_q[g_q_head].fd;
        g_q_head = (g_q_head + 1) % SRV_QMAX;
        g_q_count--;
    }
    pthread_mutex_unlock(&g_q_mtx);
    queue_reject_flush();
    for (int i = 0; i < npending; i++) {
        queue_busy_reply(pending[i], "server is stopping");
        close(pending[i]);
    }

    rt_snapshot_free(g_snap);
    if (g_asr) asr_close(g_asr);
    if (g_tts) tts_close(g_tts);
    if (g_vis) vision_free(g_vis);
    rt_free(g_rt);
    slot_pool_destroy(g_pool);
    return 0;
}
