#ifndef KLLM_AGENT_TOOLS_H
#define KLLM_AGENT_TOOLS_H
#include <signal.h>
#include <stddef.h>
#include "chat.h"

// Local tools for the interactive agent. They run in the chat process and
// touch the same filesystem and shell the user does, so the caller decides
// whether a call needs explicit approval (agent_tool_needs_approval).
//
// The chat frontend renders these as ChatTool declarations, asks the model for
// a call, and feeds the result back as a "tool" message. Plan mode offers only
// the read-only subset.
typedef struct {
    const ChatTool *v;
    int n;
} AgentToolSet;

AgentToolSet agent_tools(int plan);          // 1 = read-only subset
int agent_tool_needs_approval(const char *name);

// Resolve the user's desktop directory (XDG user-dirs.dirs, falling back to
// ~/Desktop or ~/Рабочий стол). Returns 0 on success, -1 when HOME is unset.
int agent_desktop_dir(char *out, size_t cap);

// One-line call summary for the transcript, e.g. read_file(src/qfmt.c).
// Caller frees. Never NULL when it matters (falls back to the tool name).
char *agent_tool_summary(const char *name, const char *args);

// Execute one call. `*out` is malloc'd on success and on failure (the error
// text) and must be freed by the caller. Returns 0 on success, -1 on failure.
int agent_tool_run(const char *name, const char *args, char **out);

// Journal context for session_search/session_read: the path of the current
// chat journal (NULL when logging is off). The frontend updates this before
// running a tool turn; session tools then default to that journal, while
// scope=all or an explicit session id/path still works without one.
void agent_tools_set_journal(const char *path);

// Permission-policy resource for a call: expanded path for file tools, the
// command for run_command, URL/path for screenshot. Caller frees.
char *agent_tool_resource(const char *name, const char *args);

// Expand `~/...`, `Desktop/...` and `Рабочий стол/...` to real paths.
int agent_tool_expand_path(const char *in, char *out, size_t cap);

// Let the frontend's Ctrl-C flag abort a running command: when the flag
// becomes non-zero the child process group is killed and the call fails.
// Pass NULL to clear. Not required for the read-only tools.
void agent_tools_set_interrupt(volatile sig_atomic_t *flag);

// Minimal readers for the flat JSON objects chat_parse_tool_calls produces.
// Values may be quoted strings or bare numbers. Return 0 on success, -1 when
// the key is missing or the value does not fit.
int agent_arg_str(const char *json, const char *key, char *out, size_t cap);
int agent_arg_int(const char *json, const char *key, int def);
char *agent_arg_dup(const char *json, const char *key);   // NULL when missing

#endif
