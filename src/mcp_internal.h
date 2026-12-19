// mcp_internal.h — private state shared by the stdio and HTTP MCP transports.
#ifndef KLLM_MCP_INTERNAL_H
#define KLLM_MCP_INTERNAL_H
#include "mcp.h"
#include "kl_util.h"
#include "kl_json.h"
#include <sys/types.h>

#define MCP_LINE_MAX     (8u * 1024 * 1024)
#define MCP_HTTP_MAX     (16u * 1024 * 1024)
#define MCP_INIT_MS      15000
#define MCP_LIST_MS      15000
#define MCP_CALL_MS      120000
#define MCP_MAX_SERVERS  16
#define MCP_MAX_TOOLS    256
#define MCP_NAME_MAX     63

typedef struct {
    char *name, *cmd;
    int http;                 // 1: Streamable HTTP, 0: stdio child
    char *host, *port, *path; // parsed from an http:// URL
    char *session;            // Mcp-Session-Id, when the server assigned one
    char *proto;              // negotiated MCP-Protocol-Version
    pid_t pid;
    int in_fd, out_fd;
    long long next_id;
    int ok;
    char *err;
    McpTool *tools;
    int ntools;
    char *rb;                 // read buffer with an unfinished line
    size_t rn, rcap;
} Server;

struct McpSet { Server v[MCP_MAX_SERVERS]; int n; };

// Tests shorten the waits; the defaults are generous because a server may
// start a Python interpreter before answering.
static inline int mcp_env_ms(const char *name, int def) {
    const char *e = getenv(name);
    if (e && *e) {
        int v = atoi(e);
        if (v > 0) return v;
    }
    return def;
}

char *mcp_member_str(KlJsonCur obj, const char *key);
int   mcp_rpc_reply(const char *line, long long id, char **result);
int   mcp_parse_tool_list(Server *s, const char *res, const char *end,
                          char **next_cursor);

// HTTP transport (src/mcp_http.c).
int   mcp_parse_http_url(Server *s, const char *url);
int   mcp_http_rpc(Server *s, const char *method, const char *params,
                   int timeout_ms, int want_reply, char **result);
void  mcp_http_delete(Server *s);
int   mcp_http_start(Server *s);

#endif
