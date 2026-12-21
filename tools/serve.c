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
#include "slot_pool.h"
#include "idle_gate.h"
#include "slots.h"
#include "gpu.h"
#include "vision_find.h"
#include "vision.h"
#include "kl_util.h"
#include "net_util.h"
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

Runtime *g_rt = NULL;
const char *g_model_name = "qwen3.5-0.8b";
int g_ctx = 8192;
volatile int g_done = 0;
int g_status = 0;             // HTTP status of the last reply, for logs

// Vision state (g_vis, g_mmproj) and image/audio content decoding live in
// serve_image.c; the projector path is resolved at startup and the engine
// loads on the first image request.

// In-process admission control for the optional residents (ASR, TTS, vision).
// The LLM is pinned; the others are loaded on first use and may be evicted
// (oldest idle first) when a new one would not fit the host or device budget.
// The server handles one request at a time, so make_room() never evicts an
// engine that is in use.
SlotPool *g_pool;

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


uint64_t serve_now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}


static void handle_signal(int s) { (void)s; g_done = 1; }

#include "serve_http.h"
#include "serve_internal.h"

#ifndef KEPLER_VERSION
#define KEPLER_VERSION "0.4.0"
#endif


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


int serve_connection(int c) {
    ku_sock_timeouts(c);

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
    uint64_t req_t0 = serve_now_ns();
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
    } else if (!strcmp(path, "/props") && method == 0) {
        rc = handle_props(c);
    } else if (!strcmp(path, "/tokenize") && method == 1) {
        rc = handle_tokenize(c, body, blen);
    } else if (!strcmp(path, "/completion") && method == 1) {
        rc = handle_completion(c, body, blen);
    } else if (!strcmp(path, "/api/kepler/snapshot/save") && method == 1) {
        rc = handle_snapshot_save(c, body, blen);
    } else if (!strcmp(path, "/api/kepler/snapshot/load") && method == 1) {
        rc = handle_snapshot_load(c, body, blen);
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
    double req_ms = (double)(serve_now_ns() - req_t0) / 1e6;
    fprintf(stderr, "serve: %s %s -> %d%s (%.1f ms)\n",
            method == 0 ? "GET" : method == 1 ? "POST" : "OTHER", path,
            g_status ? g_status : (rc ? 499 : 200),
            rc && !g_status ? " client-gone" : "", req_ms);
    free(body);
    close(c);
    return 0;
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
        else if (!strcmp(argv[i], "--chat-mode") && i + 1 < argc) { serve_chat_set_mode_arg(argv[++i]); }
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
        // Keep room for the vision tower buffers beside a partial LLM offload.
        if (g_mmproj[0] && !getenv("KLLM_GPU_RESERVE_MB"))
            setenv("KLLM_GPU_RESERVE_MB", "96", 1);
    }
    pool_init();
    g_rt = rt_new(model, ctx);
    if (!g_rt) { fprintf(stderr, "serve: failed to load model\n"); return 1; }
    pool_add_llm();
    g_ctx = ctx;
    const char *base = strrchr(model, '/');
    g_model_name = base ? base + 1 : model;
    serve_chat_init(model, g_rt);

    int srv = srv_listen(host, port);
    if (srv < 0) { fprintf(stderr, "serve: cannot listen on %s:%d\n", host, port); rt_free(g_rt); return 1; }
    char layout[128];
    kc_place_layout(place, layout, sizeof layout);
    fprintf(stderr, "serve: place=%s (%s)\n", place, layout);
    const char *pdir = serve_prefix_dir();
    fprintf(stderr, "serve: model=%s host=%s port=%d ctx=%d backend=%s prefix=%s\n",
            g_model_name, host, port, ctx, rt_gpu_active(g_rt) ? "gpu" : "cpu",
            pdir ? pdir : "off");

    serve_queue_configure();
    if (serve_queue_start()) {
        fprintf(stderr, "serve: cannot start worker: %s\n", strerror(errno));
        close(srv);
        serve_chat_shutdown();
        if (g_asr) asr_close(g_asr);
        if (g_tts) tts_close(g_tts);
        if (g_vis) vision_free(g_vis);
        rt_free(g_rt);
        slot_pool_destroy(g_pool);
        return 1;
    }

    while (!g_done) {
        struct pollfd pfd = { srv, POLLIN, 0 };
        int pr = poll(&pfd, 1, serve_queue_poll());
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        int c = accept(srv, NULL, NULL);
        if (c < 0) continue;
        serve_queue_accept(c);
    }
    serve_queue_stop();

    serve_chat_shutdown();
    if (g_asr) asr_close(g_asr);
    if (g_tts) tts_close(g_tts);
    if (g_vis) vision_free(g_vis);
    rt_free(g_rt);
    slot_pool_destroy(g_pool);
    return 0;
}
