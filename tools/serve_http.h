// serve_http.h — transport plumbing shared by the HTTP endpoint code:
// growing buffers, socket writes, HTTP header/body parsing and the minimal
// JSON input parser. Tool-internal; not part of libkepler.
#ifndef SERVE_HTTP_H
#define SERVE_HTTP_H
#include <stddef.h>

// g_status is the HTTP status of the last reply; portable.c logs it.
extern int g_status;

// ---- growing buffer helpers ----
#define BUF_ENSURE(b, n, cap) do { \
    if ((n) >= (cap)) { \
        (cap) = (cap) ? (cap) * 2 : 64; \
        while ((n) >= (cap)) (cap) *= 2; \
        (b) = realloc((b), (cap)); \
        if (!(b)) { /* oom */ } \
    } \
} while (0)
#define BUF_C(b, n, cap, c) do { \
    BUF_ENSURE(b, (n) + 1, cap); \
    if (!(b)) return -1; \
    (b)[(n)++] = (c); \
} while (0)
#define BUF_S(b, n, cap, s) do { \
    const char *_p = (s); size_t _m = strlen(_p); \
    BUF_ENSURE(b, (n) + _m, cap); \
    if (!(b)) return -1; \
    memcpy((b) + (n), _p, _m); (n) += _m; \
} while (0)

// ---- minimal JSON output ----
int json_escape_cat(char **b, size_t *n, size_t *cap, const char *s);

// ---- socket helpers ----
int swrite(int fd, const char *s, size_t n);
int swrite_s(int fd, const char *s);
int http_reply(int fd, int code, const char *status, const char *body);
// Same, with an explicit content type and a binary body of `len` bytes
// (audio/wav, image/png, ...). Content-Length is exact, not strlen.
int http_reply_bytes(int fd, int code, const char *status, const char *ctype,
                     const void *body, size_t len);
int reply_error(int fd, int code, const char *reason, const char *msg);

// ---- minimal JSON input ----
typedef struct { const char *s, *end; } J;
int  j_peek(J *j);
int  j_next(J *j);
void j_skip(J *j);
char *j_str(J *j);
char *j_span_dup(const char *s, size_t n);
int  j_find_key(const J *obj, const char *key, J *val);
int  j_get_str(const J *j, const char *key, char **out);
double j_get_num(const J *j, const char *key, double def);
int  j_get_json_format(const J *j, int *unsupported);
int  j_get_bool(const J *j, const char *key, int def);
int  j_arr_next(J *arr, J *elem);
char *j_arr_str_next(J *arr);

// ---- HTTP ----
// Case-insensitive substring search, used for header names/parameters.
const char *find_ci(const char *h, const char *needle);
int read_header(int fd, char *buf, size_t cap);
int get_content_length(const char *head);
int parse_req_line(const char *head, int *method, char *path, size_t pathsz);
int read_body(int fd, char **buf, size_t *len, size_t cl);
// True when `path` is a snapshot file inside the kepler sessions directory.
int http_snapshot_path_ok(const char *path);

#endif
