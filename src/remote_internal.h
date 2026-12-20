// remote_internal.h — private state shared by the local HTTP client and the
// OpenAI-compatible cloud gateway module.
#ifndef KLLM_REMOTE_INTERNAL_H
#define KLLM_REMOTE_INTERNAL_H
#include "remote.h"
#include "kl_util.h"
#include "kl_json.h"
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
#ifndef REMOTE_MAX_BODY
#define REMOTE_MAX_BODY (64u * 1024 * 1024)
#endif

typedef KlBuf Sb;

struct Remote {
    char url[256];       // normalized handle (llama://host:port or cloud://model)
    char host[128];
    char port[16];
    char model[512];
    int  ctx;
    int  pos;            // tokens currently in the remote transcript
    int  eos;            // EOS token id reported by /tokenize, -1 unknown
    char *hist;
    size_t hist_n, hist_cap;
    int  openai;         // 1 = OpenAI-compatible cloud gateway (cloud://MODEL)
    char base[512];      // gateway base URL including path, e.g. .../v1
    char key[256];       // gateway bearer token
};

typedef struct {
    int fd;
    int chunked;
    long long left;        // content-length remaining, -1 = until EOF
    long long chunk_left;
    int done;
    long long deadline;
    long long idle_ms;     // max wait for the next read; reset on data
    long long last_ms;     // when the last block arrived
    char pend[16384];      // bytes read past the current line
    size_t pend_n;
} Hr;

extern volatile sig_atomic_t *rm_interrupt;

static inline void rm_sb_json_n(Sb *b, const char *s, size_t n) {
    (void)kl_json_quote_n(b, s, n);
}

static inline void rm_sb_json(Sb *b, const char *s) {
    rm_sb_json_n(b, s ? s : "", s ? strlen(s) : 0);
}

// Copy one line (without CR/LF) into `out`. The buffer is shifted in place, so
// the caller cannot keep a pointer into it; copying also bounds long lines.
static inline int rm_sb_getline(Sb *b, char *out, size_t cap) {
    char *nl = memchr(b->p, '\n', b->n);
    if (!nl) return 0;
    size_t len = (size_t)(nl - b->p);
    if (len && b->p[len - 1] == '\r') len--;
    if (len + 1 > cap) len = cap - 1;
    if (len) memcpy(out, b->p, len);
    out[len] = 0;
    size_t used = (size_t)(nl - b->p) + 1;
    memmove(b->p, b->p + used, b->n - used + 1);
    b->n -= used;
    return 1;
}

static inline int rm_hist_reserve(Remote *r, size_t add) {
    if (r->hist_n + add + 1 <= r->hist_cap) return 0;
    size_t nc = r->hist_cap ? r->hist_cap : 4096;
    while (nc < r->hist_n + add + 1) nc *= 2;
    char *p = realloc(r->hist, nc);
    if (!p) return -1;
    r->hist = p;
    r->hist_cap = nc;
    return 0;
}

static inline int rm_hist_add(Remote *r, const char *s, size_t n) {
    if (rm_hist_reserve(r, n)) return -1;
    if (n) memcpy(r->hist + r->hist_n, s, n);
    r->hist_n += n;
    r->hist[r->hist_n] = 0;
    return 0;
}

static inline void rm_hist_rollback(Remote *r, size_t old_n) {
    r->hist_n = old_n;
    if (r->hist) r->hist[old_n] = 0;
}

static inline int rm_estimate_tokens(const char *text) {
    size_t n = text ? strlen(text) : 0;
    if (n == 0) return 0;
    return (int)((n + 2) / 3);
}

// Local HTTP transport (src/remote.c), shared with the cloud module.
int  rm_parse_base_url(const char *url, char *host, size_t hcap,
                       char *port, size_t pcap, char *prefix, size_t xcap);
int  rm_http_start(const char *host, const char *port, const char *method,
                   const char *path, const char *headers, const char *body,
                   size_t blen, int timeout_ms, Hr *h, int *status,
                   char *err, size_t errcap);
int  rm_body_read(Hr *h, char *buf, size_t cap);
int  rm_read_body_all(Hr *h, char **out, size_t *on);

// OpenAI-compatible cloud gateway (src/remote_cloud.c).
int  rm_cloud_config(char *base, size_t bcap, char *key, size_t kcap);
int  rm_cloud_ctx(const char *model);
void rm_model_ids_free(char **ids, int n);
int  rm_cloud_model_ids(const char *base, const char *key,
                        char ***out, char *err, size_t errcap);
int  rm_cloud_has_model(const char *base, const char *key, const char *model,
                        char *err, size_t errcap);
int  rm_cloud_generate_request(Remote *r, size_t old_n, int full_tokens,
                               int npred, float temp, float top_p,
                               RemoteSink sink, void *ud,
                               char **content, int *ptok, int *gtok,
                               double *pms, double *gms, double *ttfb,
                               char *err, size_t errcap);

#endif
