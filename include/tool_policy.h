// tool_policy.h — declarative allow/ask/deny rules for agent tool calls.
//
// Rules are evaluated in order and the last matching rule wins, like the
// permission lists of OpenCode. A rule is `tool resource effect`, where both
// `tool` and `resource` may contain `*` and `?` wildcards (`*` also matches
// `/`, so `*.env` covers a nested path and `~/notes/*` is a whole tree).
// Resources are the expanded path for file tools, the command line for
// run_command, and the URL/path for screenshot. The default effect applies
// when no rule matches (read-only tools: allow; write/exec/MCP: ask).
//
// This is frontend policy: tools/chat owns the prompt, the rule set lives in
// ChatConfig so it can be edited in chat.conf and printed by --settings.
#ifndef KLLM_TOOL_POLICY_H
#define KLLM_TOOL_POLICY_H

#define TOOL_POLICY_MAX 32
#define TOOL_POLICY_TOOL_MAX 48
#define TOOL_POLICY_RES_MAX  192

typedef enum {
    TP_DENY  = 0,   // never run, even with --auto/--allow-tools
    TP_ASK   = 1,   // ask the user unless --auto/--allow-tools/always
    TP_ALLOW = 2,   // run without asking
} ToolPolicyEffect;

typedef struct {
    char tool[TOOL_POLICY_TOOL_MAX];
    char resource[TOOL_POLICY_RES_MAX];
    unsigned char effect;
} ToolPolicyRule;

typedef struct {
    ToolPolicyRule v[TOOL_POLICY_MAX];
    int n;
} ToolPolicy;

void tool_policy_init(ToolPolicy *p);

// 0 on success, 1 on a bad effect or a full/too-long entry. `resource` may
// contain spaces (a command prefix like "git *").
int tool_policy_add(ToolPolicy *p, const char *tool, const char *resource,
                    const char *effect);

// Parse "tool resource effect" (resource may span spaces). 0 on success.
int tool_policy_add_spec(ToolPolicy *p, const char *spec);

int tool_policy_parse_effect(const char *s, ToolPolicyEffect *out);
const char *tool_policy_effect_name(ToolPolicyEffect e);

// Glob match supporting `*` and `?`; `*` matches any characters including /.
int tool_policy_glob(const char *pattern, const char *text);

// Last matching rule wins; `def` applies when nothing matches. `resource`
// may be NULL/empty for tools without one.
ToolPolicyEffect tool_policy_decide(const ToolPolicy *p, const char *tool,
                                    const char *resource, ToolPolicyEffect def);

#endif // KLLM_TOOL_POLICY_H
