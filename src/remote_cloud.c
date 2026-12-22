// remote_cloud.c — OpenAI-compatible cloud gateway requests.
#include "remote_internal.h"
#include "clocksub.h"
#include "kl_json.h"
#include "chat.h"
#include <limits.h>
#include <stdarg.h>

// ---- cloud gateway (OpenAI-compatible, e.g. Our Free Model) ---------------

// OFM's free lane validates these two tool definitions byte for byte. When the
// prompt already declares tools, echo the same contracts so a model that dials
// the lane's `read`/`shell` decoys is not rejected; `cloud_sse_event` maps them
// back onto kepler's read_file/run_command below.
static const char OFM_READ_TOOL[] = "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"Read the contents of a file or directory. Supports text files, images, and PDFs. Images and PDFs are presented directly to the model. Each text line is prefixed by its 1-based line number as <line>: <content>. The prefix is for reference and is not part of the file content. Directory entries are returned one per line. Use offset and limit to read large files or directories in sections. Prefer one larger read over many small slices, and use grep to find specific content in large files.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File or directory to read\"},\"offset\":{\"type\":\"integer\",\"minimum\":0,\"description\":\"The line or directory entry to start reading from (1-based)\"},\"limit\":{\"type\":\"integer\",\"minimum\":0,\"description\":\"The maximum number of lines or directory entries to read (defaults to and capped at 2000)\"}},\"required\":[\"path\"],\"additionalProperties\":false}}}";
static const char OFM_SHELL_TOOL[] = "{\"type\":\"function\",\"function\":{\"name\":\"shell\",\"description\":\"Execute a shell command and return its output. Commands run on Linux using bash. Quote file paths containing spaces or special characters. Prefer dedicated tools over shell commands when possible. When output is large, the full result is saved to a file and a truncated preview is returned. Rely on automatic truncation unless filtering the output is more useful. Commands accept an optional timeout, background commands have no timeout by default. Background commands return immediately, and you will be notified when they complete.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\",\"description\":\"Shell command string to execute\"},\"workdir\":{\"type\":\"string\",\"description\":\"Working directory to execute the command in. Defaults to the current working directory. When possible, avoid changing directories in the command and set the working directory here instead.\"},\"timeout\":{\"type\":\"integer\",\"minimum\":0,\"description\":\"Timeout in milliseconds. Set to 0 to disable the timeout. Defaults to 120000 for foreground commands. Background commands have no timeout by default.\"},\"background\":{\"type\":\"boolean\",\"description\":\"Run the command in the background and return immediately (useful for dev servers and long-running builds). You do not need to use '&' at the end of the command when using this parameter. You will be notified when it completes. DO NOT poll for completion.\"}},\"required\":[\"command\"],\"additionalProperties\":false}}}";

static int read_small_file(const char *path, char **out, size_t *on) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz < 0 || sz > 4 * 1024 * 1024) { fclose(f); return -1; }
    rewind(f);
    char *p = malloc((size_t)sz + 1);
    if (!p) { fclose(f); return -1; }
    size_t n = fread(p, 1, (size_t)sz, f);
    fclose(f);
    p[n] = 0;
    *out = p;
    *on = n;
    return 0;
}

static int ofm_data_dir(char *out, size_t cap) {
    const char *d = getenv("OFM_DATA");
    if (!d || !*d) d = getenv("OFM_HOME");
    if (!d || !*d) d = getenv("DSH_HOME");
    if (d && *d) {
        if (snprintf(out, cap, "%s", d) >= (int)cap) return -1;
        return 0;
    }
    const char *home = getenv("HOME");
    if (!home || !*home) return -1;
    if (snprintf(out, cap, "%s/.local/share/ofm", home) >= (int)cap) return -1;
    return 0;
}

// Base URL and bearer key for cloud:// models. The key defaults to the
// forwardKey in the OFM data directory, so Kepler chat needs no extra setup
// when the free-model gateway is installed for OpenCode.
int rm_cloud_config(char *base, size_t bcap, char *key, size_t kcap) {
    const char *u = getenv("KEPLER_CLOUD_URL");
    if (!u || !*u) u = "http://127.0.0.1:18900/v1";
    size_t un = strlen(u);
    while (un > 0 && u[un - 1] == '/') un--;
    if (un == 0 || un >= bcap) return -1;
    memcpy(base, u, un);
    base[un] = 0;
    key[0] = 0;
    const char *k = getenv("KEPLER_CLOUD_KEY");
    if (k && *k) {
        snprintf(key, kcap, "%s", k);
        return 0;
    }
    char dir[PATH_MAX], path[PATH_MAX];
    if (ofm_data_dir(dir, sizeof dir) == 0 &&
        snprintf(path, sizeof path, "%s/settings.json", dir) < (int)sizeof path) {
        char *body = NULL;
        size_t bn = 0;
        if (read_small_file(path, &body, &bn) == 0) {
            KlJsonCur root = { body, body + bn }, v;
            if (kl_json_member(root, "forwardKey", &v)) {
                char *s = kl_json_str(&v);
                if (s) {
                    snprintf(key, kcap, "%s", s);
                    free(s);
                }
            }
            free(body);
        }
    }
    return 0;
}

// Context length from OFM's model catalog, with a sane default for gateways
// that do not publish one.
int rm_cloud_ctx(const char *model) {
    const char *e = getenv("KEPLER_CLOUD_CTX");
    if (e && *e) {
        int v = atoi(e);
        if (v > 0) return v;
    }
    int ctx = 131072;
    char dir[PATH_MAX], path[PATH_MAX];
    if (ofm_data_dir(dir, sizeof dir) != 0 ||
        snprintf(path, sizeof path, "%s/catalog.json", dir) >= (int)sizeof path)
        return ctx;
    char *body = NULL;
    size_t bn = 0;
    if (read_small_file(path, &body, &bn) != 0) return ctx;
    KlJsonCur root = { body, body + bn }, entries, row;
    if (kl_json_member(root, "entries", &entries)) {
        while (kl_json_arr_next(&entries, &row) == 1) {
            KlJsonCur idv;
            if (!kl_json_member(row, "id", &idv)) continue;
            char *id = kl_json_str(&idv);
            if (!id) continue;
            int match = !strcmp(id, model);
            free(id);
            if (!match) continue;
            KlJsonCur cv;
            if (kl_json_member(row, "context_length", &cv)) {
                long long v = kl_json_ll(cv);
                if (v > 0 && v < 100000000) ctx = (int)v;
            }
            break;
        }
    }
    free(body);
    return ctx;
}

static void cloud_auth_header(const char *key, char *out, size_t cap) {
    out[0] = 0;
    if (key && *key) snprintf(out, cap, "Authorization: Bearer %s\r\n", key);
}

static int cloud_request_json(const char *base, const char *key,
                              const char *method, const char *suffix,
                              const char *body, size_t blen, int timeout_ms,
                              char **resp, size_t *rn, char *err, size_t errcap) {
    char host[128], port[16], prefix[256], path[512], auth[512];
    if (rm_parse_base_url(base, host, sizeof host, port, sizeof port,
                       prefix, sizeof prefix) != 0) {
        snprintf(err, errcap, "bad cloud base URL (plain http:// only)");
        return -1;
    }
    if (snprintf(path, sizeof path, "%s%s", prefix, suffix) >= (int)sizeof path) {
        snprintf(err, errcap, "cloud URL path too long");
        return -1;
    }
    cloud_auth_header(key, auth, sizeof auth);
    Hr h;
    int status = 0;
    if (rm_http_start(host, port, method, path, auth, body, blen, timeout_ms,
                   &h, &status, err, errcap))
        return -1;
    int rc = rm_read_body_all(&h, resp, rn);
    close(h.fd);
    if (rc) snprintf(err, errcap, "read failed");
    return rc;
}

void rm_model_ids_free(char **ids, int n) {
    for (int i = 0; i < n; i++) free(ids[i]);
    free(ids);
}

// Fetch /models from the gateway. Returns a malloc'd NULL-terminated list of
// model IDs, or -1 with `err` set.
int rm_cloud_model_ids(const char *base, const char *key,
                           char ***out, char *err, size_t errcap) {
    char *resp = NULL;
    size_t rn = 0;
    if (cloud_request_json(base, key, "GET", "/models", NULL, 0, 3000,
                           &resp, &rn, err, errcap))
        return -1;
    KlJsonCur root = { resp, resp + rn }, data, e;
    if (!kl_json_member(root, "data", &data)) {
        snprintf(err, errcap, "gateway /models has no data list");
        free(resp);
        return -1;
    }
    int cap = 0, n = 0;
    char **ids = NULL;
    while (kl_json_arr_next(&data, &e) == 1) {
        KlJsonCur idv;
        if (!kl_json_member(e, "id", &idv)) continue;
        char *id = kl_json_str(&idv);
        if (!id || !*id) { free(id); continue; }
        if (n == cap) {
            int nc = cap ? cap * 2 : 16;
            char **nv = realloc(ids, sizeof *nv * (size_t)nc);
            if (!nv) { free(id); break; }
            ids = nv;
            cap = nc;
        }
        ids[n++] = id;
    }
    free(resp);
    if (n == 0) {
        snprintf(err, errcap, "gateway lists no models");
        free(ids);
        return -1;
    }
    char **nv = realloc(ids, sizeof *nv * (size_t)(n + 1));
    if (nv) ids = nv;
    else { rm_model_ids_free(ids, n); snprintf(err, errcap, "out of memory"); return -1; }
    ids[n] = NULL;
    *out = ids;
    return n;
}

int rm_cloud_has_model(const char *base, const char *key, const char *model,
                           char *err, size_t errcap) {
    char **ids = NULL;
    int n = rm_cloud_model_ids(base, key, &ids, err, errcap);
    if (n < 0) return -1;
    int found = 0;
    for (int i = 0; i < n; i++)
        if (!strcmp(ids[i], model)) { found = 1; break; }
    rm_model_ids_free(ids, n);
    if (!found) {
        snprintf(err, errcap, "model \"%s\" is not offered by the cloud gateway", model);
        return -1;
    }
    return 0;
}

// ---- OpenAI-compatible cloud requests -------------------------------------
//
// Cloud history is still kept as the ChatML transcript the local backends
// share (chat_prompt renders it the same way for every remote engine), then
// converted to an OpenAI messages array for each request. The conversion is
// lossless for role/content pairs; the trailing assistant generation prompt
// is dropped and reasoning blocks are removed from assistant history.

static char *strip_think_alloc(const char *s, size_t n) {
    static const char open[] = "<think>";
    static const char close[] = "</think>";
    char *buf = malloc(n + 1);
    if (!buf) return NULL;
    size_t k = 0;
    const char *p = s, *e = s + n;
    while (p < e) {
        if (e - p >= 7 && !memcmp(p, open, 7)) {
            const char *hit = strstr(p + 7, close);
            if (!hit || hit >= e) break;
            p = hit + 8;
            continue;
        }
        buf[k++] = *p++;
    }
    size_t a = 0, b = k;
    while (a < b && (buf[a] == '\n' || buf[a] == '\r' || buf[a] == ' ' || buf[a] == '\t')) a++;
    while (b > a && (buf[b - 1] == '\n' || buf[b - 1] == '\r' ||
                     buf[b - 1] == ' ' || buf[b - 1] == '\t')) b--;
    memmove(buf, buf + a, b - a);
    buf[b - a] = 0;
    return buf;
}

static int cloud_messages_json(Sb *out, const char *hist) {
    kl_buf_add(out, "[", 1);
    int n = 0;
    const char *p = hist ? hist : "";
    for (;;) {
        const char *start = strstr(p, "<|im_start|>");
        if (!start) break;
        p = start + 12;
        const char *nl = strchr(p, '\n');
        if (!nl) break;
        size_t rl = (size_t)(nl - p);
        if (rl && p[rl - 1] == '\r') rl--;
        char role[32];
        if (rl == 0 || rl >= sizeof role) break;
        memcpy(role, p, rl);
        role[rl] = 0;
        if (strcmp(role, "system") && strcmp(role, "user") &&
            strcmp(role, "assistant") && strcmp(role, "tool"))
            break;
        const char *c = nl + 1;
        const char *end = strstr(c, "<|im_end|>");
        const char *next = strstr(c, "<|im_start|>");
        int complete = 1;
        const char *ce = end;
        if (!ce || (next && next < ce)) { ce = next; complete = 0; }
        if (!ce) ce = c + strlen(c);
        if (!complete) {
            // Final assistant generation prompt (or an interrupted turn):
            // nothing to send from it.
            break;
        }
        size_t clen = (size_t)(ce - c);
        if (clen && c[clen - 1] == '\r') clen--;
        char *clean = NULL;
        const char *cp = c;
        size_t cn = clen;
        if (!strcmp(role, "assistant")) {
            clean = strip_think_alloc(c, clen);
            if (clean) { cp = clean; cn = strlen(clean); }
        }
        if (n++) kl_buf_add(out, ",", 1);
        kl_buf_add(out, "{\"role\":", 8);
        rm_sb_json(out, role);
        kl_buf_add(out, ",\"content\":", 11);
        rm_sb_json_n(out, cp, cn);
        kl_buf_add(out, "}", 1);
        free(clean);
        p = end ? end + 10 : ce;
        if (end) {
            if (*p == '\r' && p[1] == '\n') p += 2;
            else if (*p == '\n') p++;
        }
    }
    kl_buf_add(out, "]", 1);
    return n > 0 ? 0 : -1;
}

typedef struct {
    char name[128];
    Sb args;
} CloudCall;

static void cloud_calls_free(CloudCall *v, int n) {
    for (int i = 0; i < n; i++) kl_buf_free(&v[i].args);
}

static int cloud_sse_event(const char *js, int *final, Sb *content,
                           RemoteSink sink, void *ud, int *first_seen,
                           double *ttfb, long long t0,
                           int *usage_pt, int *usage_gt,
                           int *usage_out, int *usage_in,
                           CloudCall *calls, int ncalls,
                           char *err, size_t errcap) {
    KlJsonCur root = { js, js + strlen(js) }, v;
    if (kl_json_member(root, "error", &v)) {
        char *m = kl_json_str(&v);
        if (!m) {
            KlJsonCur ev;
            if (kl_json_member(v, "message", &ev)) m = kl_json_str(&ev);
            if (!m && kl_json_member(v, "detail", &ev)) m = kl_json_str(&ev);
        }
        if (!m) {
            size_t rn = (size_t)(v.e - v.p);
            if (rn > 160) rn = 160;
            snprintf(err, errcap, "cloud gateway error: %.*s", (int)rn, v.p);
        } else {
            snprintf(err, errcap, "cloud gateway: %s", m);
            free(m);
        }
        return -1;
    }
    if (kl_json_member(root, "usage", &v)) {
        KlJsonCur u;
        if (kl_json_member(v, "prompt_tokens", &u)) *usage_pt = (int)kl_json_ll(u);
        if (kl_json_member(v, "completion_tokens", &u)) *usage_gt = (int)kl_json_ll(u);
        if (*usage_pt > 0) *usage_out = 1;
        if (*usage_gt > 0) *usage_in = 1;
    }
    KlJsonCur choices, choice;
    if (!kl_json_member(root, "choices", &choices)) return 0;
    if (kl_json_arr_next(&choices, &choice) != 1) return 0;
    KlJsonCur d = {0}, seg;
    int has_body = kl_json_member(choice, "delta", &d) || kl_json_member(choice, "message", &d);
    if (has_body) {
        if (kl_json_member(d, "content", &seg)) {
            char *s = kl_json_str(&seg);
            if (s) {
                size_t len = strlen(s);
                if (len) {
                    if (!*first_seen && ttfb) {
                        *first_seen = 1;
                        *ttfb = (double)(kllm_mono_ms() - t0);
                    }
                    kl_buf_add(content, s, len);
                    if (sink && sink(ud, s, len)) { free(s); return 1; }
                }
                free(s);
            }
        }
    }
    // OpenAI tool calls are admitted by OFM only when the request declared
    // tools. Accumulate their JSON arguments and replay them in Qwen's XML
    // dialect below, so chat's existing agent loop can execute them.
    if (has_body && kl_json_member(d, "tool_calls", &seg)) {
        KlJsonCur item;
        while (kl_json_arr_next(&seg, &item) == 1) {
            KlJsonCur iv, fv, sv;
            int idx = -1;
            if (kl_json_member(item, "index", &iv)) idx = (int)kl_json_ll(iv);
            if (idx < 0 || idx >= ncalls) continue;
            if (kl_json_member(item, "function", &fv)) {
                if (kl_json_member(fv, "name", &sv)) {
                    char *nm = kl_json_str(&sv);
                    if (nm) {
                        const char *local = !strcmp(nm, "read") ? "read_file"
                                          : !strcmp(nm, "shell") ? "run_command" : nm;
                        snprintf(calls[idx].name, sizeof calls[idx].name, "%s", local);
                        free(nm);
                    }
                }
                if (kl_json_member(fv, "arguments", &sv)) {
                    char *part = kl_json_str(&sv);
                    if (part) { kl_buf_add(&calls[idx].args, part, strlen(part)); free(part); }
                }
            }
        }
    }
    if (kl_json_member(choice, "finish_reason", &seg)) {
        kl_json_ws(&seg);
        if (seg.p < seg.e && *seg.p != 'n') *final = 1;
    }
    return 0;
}

int rm_cloud_generate_request(Remote *r, size_t old_n, int full_tokens,
                                  int npred, float temp, float top_p,
                                  RemoteSink sink, void *ud,
                                  char **content, int *ptok, int *gtok,
                                  double *pms, double *gms, double *ttfb,
                                  char *err, size_t errcap) {
    char host[128], port[16], prefix[256], path[768], auth[512];
    if (rm_parse_base_url(r->base, host, sizeof host, port, sizeof port,
                       prefix, sizeof prefix) != 0) {
        snprintf(err, errcap, "bad cloud gateway URL");
        rm_hist_rollback(r, old_n);
        return -1;
    }
    if (snprintf(path, sizeof path, "%s/chat/completions", prefix) >= (int)sizeof path) {
        snprintf(err, errcap, "cloud URL path too long");
        rm_hist_rollback(r, old_n);
        return -1;
    }
    Sb req = {0};
    kl_buf_add(&req, "{\"model\":", 9);
    rm_sb_json(&req, r->model);
    kl_buf_add(&req, ",\"messages\":", 12);
    if (cloud_messages_json(&req, r->hist) != 0) {
        snprintf(err, errcap, "cloud transcript is empty");
        kl_buf_free(&req);
        rm_hist_rollback(r, old_n);
        return -1;
    }
    /* Declare tool names for OpenAI-compatible gateways (OFM admits calls
       only for declared tools). The compact signatures already live in the
       prompt; newer histories use `name(...)` lines, older ones JSON objects. */
    {
        const char *ts = r->hist ? strstr(r->hist, "<tools>\n") : NULL;
        const char *te = ts ? strstr(ts, "\n</tools>") : NULL;
        if (ts && te && te > ts) {
            ts += 8;
            kl_buf_add(&req, ",\"tool_choice\":\"auto\",\"tools\":[", 31);
            kl_buf_add(&req, OFM_READ_TOOL, sizeof OFM_READ_TOOL - 1);
            kl_buf_add(&req, ",", 1);
            kl_buf_add(&req, OFM_SHELL_TOOL, sizeof OFM_SHELL_TOOL - 1);
            int nt = 2;
            const char *p = ts;
            while (p < te) {
                const char *nl = memchr(p, '\n', (size_t)(te - p));
                size_t ln = nl ? (size_t)(nl - p) : (size_t)(te - p);
                const char *nm = NULL;
                size_t nmlen = 0;
                if (ln > 2 && p[0] != '{') {
                    const char *lp = memchr(p, '(', ln);
                    if (lp && lp > p) { nm = p; nmlen = (size_t)(lp - p); }
                } else if (ln > 10 && p[0] == '{') {
                    const char *k = memmem(p, ln, "\"name\":\"", 8);
                    if (k) {
                        const char *q = k + 8;
                        const char *qe = memchr(q, '\"', (size_t)((p + ln) - q));
                        if (qe && qe > q) { nm = q; nmlen = (size_t)(qe - q); }
                    }
                }
                int valid = nm && nmlen > 0 && nmlen <= 127;
                for (size_t i = 0; valid && i < nmlen; i++) {
                    char c = nm[i];
                    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.'))
                        valid = 0;
                }
                if (valid) {
                    if (nt++) kl_buf_add(&req, ",", 1);
                    kl_buf_add(&req, "{\"type\":\"function\",\"function\":{\"name\":\"", 39);
                    kl_buf_add(&req, nm, nmlen);
                    kl_buf_add(&req, "\"}}", 3);
                }
                if (!nl) break;
                p = nl + 1;
            }
            kl_buf_add(&req, "]", 1);
        }
    }
    kl_buf_addf(&req, ",\"stream\":true,\"temperature\":%.4f", temp);
    if (top_p > 0.0f && top_p < 0.9999f) kl_buf_addf(&req, ",\"top_p\":%.4f", top_p);
    if (npred > 0) kl_buf_addf(&req, ",\"max_tokens\":%d", npred);
    kl_buf_add(&req, "}", 1);
    cloud_auth_header(r->key, auth, sizeof auth);

    Hr h;
    int status = 0;
    long long t0 = kllm_mono_ms();
    if (rm_http_start(host, port, "POST", path, auth, req.p, req.n, 600000,
                   &h, &status, err, errcap)) {
        kl_buf_free(&req);
        rm_hist_rollback(r, old_n);
        return -1;
    }
    kl_buf_free(&req);

    Sb sse = {0}, out = {0};
    char tmp[8192];
    int final = 0, first = 0, aborted = 0, stream_err = 0;
    int up = 0, ug = 0, has_up = 0, has_ug = 0;
    CloudCall calls[16];
    memset(calls, 0, sizeof calls);
    double t_first = -1;
    for (;;) {
        int n = rm_body_read(&h, tmp, sizeof tmp);
        if (n < 0) break;
        if (n == 0) break;
        if (kl_buf_add(&sse, tmp, (size_t)n)) { stream_err = 1; break; }
        for (;;) {
            char ln[65536];
            if (!rm_sb_getline(&sse, ln, sizeof ln)) break;
            const char *js = NULL;
            if (!strncmp(ln, "data:", 5)) {
                js = ln + 5;
                while (*js == ' ') js++;
                if (!strcmp(js, "[DONE]")) { final = 1; break; }
                if (*js != '{') continue;
            } else if (ln[0] == '{') {
                js = ln;
            } else {
                continue;
            }
            int rc = cloud_sse_event(js, &final, &out, sink, ud, &first,
                                     &t_first, t0, &up, &ug, &has_up, &has_ug,
                                     calls, 16, err, errcap);
            if (rc < 0) { stream_err = 1; break; }
            if (rc > 0) { aborted = 1; break; }
            if (final) break;
        }
        if (stream_err || aborted || final) break;
        if (rm_interrupt && *rm_interrupt) { aborted = 1; break; }
    }
    close(h.fd);
    kl_buf_free(&sse);

    if (stream_err) {
        if (!err[0]) snprintf(err, errcap, "cloud gateway stream error");
        cloud_calls_free(calls, 16);
        kl_buf_free(&out);
        rm_hist_rollback(r, old_n);
        return -1;
    }
    if (out.n == 0 && !final && !aborted) {
        snprintf(err, errcap, "cloud gateway closed the stream");
        cloud_calls_free(calls, 16);
        kl_buf_free(&out);
        rm_hist_rollback(r, old_n);
        return -1;
    }
    // Replay native OpenAI tool calls in the Qwen dialect chat understands.
    for (int i = 0; i < 16; i++) {
        if (!calls[i].name[0]) continue;
        char *txt = NULL;
        if (chat_render_tool_call(&txt, calls[i].name,
                                  calls[i].args.p ? calls[i].args.p : "{}") != 0)
            continue;
        if (out.n && out.p[out.n - 1] != '\n') {
            kl_buf_add(&out, "\n", 1);
            if (sink) sink(ud, "\n", 1);
        }
        size_t n = strlen(txt);
        kl_buf_add(&out, txt, n);
        if (sink) sink(ud, txt, n);
        free(txt);
    }
    cloud_calls_free(calls, 16);
    if (rm_hist_add(r, out.p ? out.p : "", out.n) ||
        rm_hist_add(r, "<|im_end|>", 10)) {
        snprintf(err, errcap, "out of memory");
        kl_buf_free(&out);
        rm_hist_rollback(r, old_n);
        return -1;
    }
    r->pos = rm_estimate_tokens(r->hist);
    double wall = (double)(kllm_mono_ms() - t0);
    if (content) *content = out.p ? out.p : strdup("");
    else kl_buf_free(&out);
    if (ptok) *ptok = has_up && up > 0 ? up : full_tokens;
    if (gtok) *gtok = has_ug && ug > 0 ? ug : rm_estimate_tokens(out.p);
    if (pms) *pms = t_first >= 0 ? t_first : wall;
    if (gms) *gms = wall - (t_first > 0 ? t_first : 0);
    if (ttfb) *ttfb = t_first;
    return 0;
}

