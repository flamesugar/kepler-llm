// tool_policy.c — see tool_policy.h.
#include "tool_policy.h"
#include "agent_tools.h"
#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void tool_policy_init(ToolPolicy *p) {
    if (!p) return;
    memset(p, 0, sizeof *p);
}

int tool_policy_parse_effect(const char *s, ToolPolicyEffect *out) {
    if (!s || !out) return 1;
    if (!strcmp(s, "allow")) { *out = TP_ALLOW; return 0; }
    if (!strcmp(s, "ask"))   { *out = TP_ASK;   return 0; }
    if (!strcmp(s, "deny"))  { *out = TP_DENY;  return 0; }
    return 1;
}

const char *tool_policy_effect_name(ToolPolicyEffect e) {
    switch (e) {
    case TP_ALLOW: return "allow";
    case TP_ASK:   return "ask";
    case TP_DENY:  return "deny";
    }
    return "ask";
}

int tool_policy_add(ToolPolicy *p, const char *tool, const char *resource,
                    const char *effect) {
    if (!p || !tool || !*tool || !resource || !*resource) return 1;
    ToolPolicyEffect e;
    if (tool_policy_parse_effect(effect, &e)) return 1;
    if (p->n >= TOOL_POLICY_MAX) return 1;
    if (strlen(tool) >= sizeof p->v[0].tool) return 1;
    if (strlen(resource) >= sizeof p->v[0].resource) return 1;
    ToolPolicyRule *r = &p->v[p->n];
    snprintf(r->tool, sizeof r->tool, "%s", tool);
    snprintf(r->resource, sizeof r->resource, "%s", resource);
    r->effect = (unsigned char)e;
    p->n++;
    return 0;
}

int tool_policy_add_spec(ToolPolicy *p, const char *spec) {
    if (!p || !spec) return 1;
    char buf[512];
    snprintf(buf, sizeof buf, "%s", spec);
    char *s = buf;
    while (*s == ' ' || *s == '\t') s++;
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t' ||
                     s[n - 1] == '\r' || s[n - 1] == '\n')) s[--n] = 0;
    if (!*s) return 1;
    // First token is the tool, last token is the effect, the middle is the
    // resource pattern (which may contain spaces, e.g. `git commit *`).
    char *tool = s;
    char *q = s;
    while (*q && *q != ' ' && *q != '\t') q++;
    if (!*q) return 1;
    *q++ = 0;
    while (*q == ' ' || *q == '\t') q++;
    char *eff = q + strlen(q);
    while (eff > q && eff[-1] != ' ' && eff[-1] != '\t') eff--;
    if (eff == q) return 1;             // no effect token
    char *res_end = eff;
    while (res_end > q && (res_end[-1] == ' ' || res_end[-1] == '\t')) res_end--;
    if (res_end == q) return 1;         // no resource token
    char *effect = eff;
    char *space = effect;
    while (*space && *space != ' ' && *space != '\t') space++;
    *space = 0;
    *res_end = 0;
    return tool_policy_add(p, tool, q, effect);
}

int tool_policy_glob(const char *pattern, const char *text) {
    if (!pattern || !text) return 0;
    const char *pat = pattern, *txt = text;
    const char *star = NULL, *mark = NULL;
    while (*txt) {
        if (*pat == '*') { star = pat++; mark = txt; }
        else if (*pat == '?' || *pat == *txt) { pat++; txt++; }
        else if (star) { pat = star + 1; txt = ++mark; }
        else return 0;
    }
    while (*pat == '*') pat++;
    return *pat == 0;
}

// Expand aliases in a rule pattern so `~/...`, `$HOME/...`, `Desktop/...` and
// `Рабочий стол/...` address the same canonical resource the tools produce.
static void expand_pattern(const char *in, char *out, size_t cap) {
    const char *home = getenv("HOME");
    if (home && !strncmp(in, "$HOME", 5)) {
        snprintf(out, cap, "%s%s", home, in + 5);
        return;
    }
    if (home && !strncmp(in, "~/", 2)) {
        snprintf(out, cap, "%s%s", home, in + 1);
        return;
    }
    char desk[PATH_MAX];
    if (agent_desktop_dir(desk, sizeof desk) == 0) {
        static const char ru[] = "Рабочий стол";
        size_t rl = sizeof ru - 1;
        if (!strncmp(in, "Desktop", 7) && (in[7] == 0 || in[7] == '/')) {
            snprintf(out, cap, "%s%s", desk, in + 7);
            return;
        }
        if (!strncmp(in, ru, rl) && (in[rl] == 0 || in[rl] == '/')) {
            snprintf(out, cap, "%s%s", desk, in + rl);
            return;
        }
    }
    snprintf(out, cap, "%s", in);
}

static int resource_match(const char *pattern, const char *resource) {
    char pat[512];
    expand_pattern(pattern, pat, sizeof pat);
    if (tool_policy_glob(pat, resource)) return 1;
    if (tool_policy_glob(pattern, resource)) return 1;
    // A relative path pattern (src/*) is also matched against the canonical
    // absolute path of the resource.
    if (pattern[0] && pattern[0] != '/' && pattern[0] != '~' &&
        pattern[0] != '$' && pattern[0] != '*') {
        char cwd[PATH_MAX], joined[1024];
        if (getcwd(cwd, sizeof cwd) &&
            snprintf(joined, sizeof joined, "%s/%s", cwd, pattern) < (int)sizeof joined &&
            tool_policy_glob(joined, resource))
            return 1;
    }
    return 0;
}

ToolPolicyEffect tool_policy_decide(const ToolPolicy *p, const char *tool,
                                    const char *resource, ToolPolicyEffect def) {
    ToolPolicyEffect eff = def;
    if (!p || !tool) return eff;
    if (!resource) resource = "";
    for (int i = 0; i < p->n; i++) {
        const ToolPolicyRule *r = &p->v[i];
        int tool_ok = tool_policy_glob(r->tool, tool);
        if (!tool_ok) continue;
        if (!resource_match(r->resource, resource)) continue;
        eff = (ToolPolicyEffect)r->effect;   // later rules override earlier
    }
    return eff;
}
