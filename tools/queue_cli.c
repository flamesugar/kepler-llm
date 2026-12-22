// queue_cli.c — `kepler queue` add/list/show/cancel/clear/run/path.
#define _POSIX_C_SOURCE 200809L

#include "queue_cli.h"
#include "../src/agent_tools_internal.h"
#include "kl_util.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void cli_err(const char *fmt, ...) {
    fputs("kepler queue: ", stderr);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
}

static void api_err(const char *err) {
    const char *s = err ? err : "unknown error";
    if (!strncmp(s, "ERROR: ", 7)) s += 7;
    cli_err("%s", s);
}

static void json_string(FILE *f, const char *s) {
    fputc('"', f);
    kl_json_fput(f, s ? s : "");
    fputc('"', f);
}

static void print_message(const char *msg) {
    fputs(msg ? msg : "", stdout);
    size_t n = msg ? strlen(msg) : 0;
    if (n == 0 || msg[n - 1] != '\n') fputc('\n', stdout);
}

static int parse_ll(const char *s, long long *out) {
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end) return -1;
    *out = v;
    return 0;
}

static char *join_args(int argc, char **argv) {
    size_t total = 1;
    for (int i = 0; i < argc; i++) total += strlen(argv[i]) + 1;
    char *out = malloc(total);
    if (!out) return NULL;
    size_t n = 0;
    for (int i = 0; i < argc; i++) {
        if (i) out[n++] = ' ';
        size_t l = strlen(argv[i]);
        memcpy(out + n, argv[i], l);
        n += l;
    }
    out[n] = 0;
    return out;
}

static void free_strvec(char **v, int n) {
    for (int i = 0; i < n; i++) free(v[i]);
    free(v);
}

static int parse_limit(const char *s, int max, int *out, const char *cmd) {
    long long v = 0;
    if (parse_ll(s, &v) != 0 || v < 1 || v > max) {
        cli_err("%s: limit must be an integer between 1 and %d: %s",
                cmd, max, s ? s : "");
        return -1;
    }
    *out = (int)v;
    return 0;
}

// Parse a duration like 30, 30s, 5m, 2h, 1d or 1w into seconds.
static int parse_duration(const char *s, int allow_zero, long long *out) {
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || v < 0) return -1;
    long long mul = 1;
    if (*end) {
        if (end[1]) return -1;
        switch (tolower((unsigned char)*end)) {
        case 's': mul = 1; break;
        case 'm': mul = 60; break;
        case 'h': mul = 3600; break;
        case 'd': mul = 86400; break;
        case 'w': mul = 604800; break;
        default: return -1;
        }
    }
    if (v > LLONG_MAX / mul) return -1;
    v *= mul;
    if (!allow_zero && v <= 0) return -1;
    *out = v;
    return 0;
}

static int cmd_add(int argc, char **argv, int json) {
    long long in = 0, at = 0, timeout = 0;
    int attempts = 3;
    int have_in = 0, have_at = 0, have_attempts = 0, have_timeout = 0;
    int agent = 0;           // 0 = argv task, 1 = agent task
    int mode_set = 0;        // 0 = default (agent), 1 = explicit --agent/--plan
    int is_plan = 0;
    char *prompt = NULL;
    long long max_steps = 0, ctx = 0, npred = 0;
    int have_steps = 0, have_ctx = 0, have_npred = 0;
    char **policy = NULL;
    int npolicy = 0, allow_tools = 0, auto_approve = 0;
    char *model = NULL;
    char *task_id = NULL, *parent_session = NULL;
    int rc = 1;
    int i = 0;
    for (; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--")) { i++; break; }
        if (!strcmp(a, "--json")) { json = 1; continue; }
        if (!strcmp(a, "--agent") || !strcmp(a, "--plan")) {
            agent = 1;
            mode_set = 1;
            is_plan = !strcmp(a, "--plan");
            continue;
        }
        if (!strcmp(a, "--in")) {
            if (++i >= argc) { cli_err("add: --in needs a value"); goto done; }
            if (have_in) { cli_err("add: --in given twice"); goto done; }
            if (parse_duration(argv[i], 1, &in) != 0) {
                cli_err("add: invalid --in duration: %s "
                        "(use seconds or s/m/h/d/w)", argv[i]);
                goto done;
            }
            have_in = 1;
            continue;
        }
        if (!strcmp(a, "--at")) {
            if (++i >= argc) { cli_err("add: --at needs a value"); goto done; }
            if (have_at) { cli_err("add: --at given twice"); goto done; }
            if (parse_ll(argv[i], &at) != 0 || at <= 0) {
                cli_err("add: --at must be a positive Unix timestamp: %s",
                        argv[i]);
                goto done;
            }
            have_at = 1;
            continue;
        }
        if (!strcmp(a, "--attempts")) {
            if (++i >= argc) {
                cli_err("add: --attempts needs a value");
                goto done;
            }
            long long v = 0;
            if (have_attempts) {
                cli_err("add: --attempts given twice");
                goto done;
            }
            if (parse_ll(argv[i], &v) != 0 || v < 1 ||
                v > AGENT_QUEUE_MAX_ATTEMPTS) {
                cli_err("add: --attempts must be between 1 and %d: %s",
                        AGENT_QUEUE_MAX_ATTEMPTS, argv[i]);
                goto done;
            }
            attempts = (int)v;
            have_attempts = 1;
            continue;
        }
        if (!strcmp(a, "--timeout")) {
            if (++i >= argc) {
                cli_err("add: --timeout needs a value");
                goto done;
            }
            if (have_timeout) {
                cli_err("add: --timeout given twice");
                goto done;
            }
            if (parse_duration(argv[i], 0, &timeout) != 0 || timeout < 1 ||
                timeout > AGENT_QUEUE_MAX_TIMEOUT) {
                cli_err("add: --timeout must be between 1s and %llds: %s",
                        AGENT_QUEUE_MAX_TIMEOUT, argv[i]);
                goto done;
            }
            have_timeout = 1;
            continue;
        }
        if (!strcmp(a, "-p") || !strcmp(a, "--prompt")) {
            if (++i >= argc) {
                cli_err("add: %s needs a value", a);
                goto done;
            }
            if (prompt) {
                cli_err("add: prompt given twice");
                goto done;
            }
            prompt = strdup(argv[i]);
            if (!prompt) {
                cli_err("add: out of memory");
                goto done;
            }
            continue;
        }
        if (!strcmp(a, "--max-steps")) {
            if (++i >= argc) {
                cli_err("add: --max-steps needs a value");
                goto done;
            }
            if (have_steps) {
                cli_err("add: --max-steps given twice");
                goto done;
            }
            if (parse_ll(argv[i], &max_steps) != 0 || max_steps < 1 ||
                max_steps > AGENT_QUEUE_MAX_STEPS) {
                cli_err("add: --max-steps must be between 1 and %d: %s",
                        AGENT_QUEUE_MAX_STEPS, argv[i]);
                goto done;
            }
            have_steps = 1;
            continue;
        }
        if (!strcmp(a, "--policy")) {
            if (++i >= argc) {
                cli_err("add: --policy needs a value");
                goto done;
            }
            if (npolicy >= AGENT_QUEUE_MAX_POLICY) {
                cli_err("add: --policy can be given at most %d times",
                        AGENT_QUEUE_MAX_POLICY);
                goto done;
            }
            if (!*argv[i] ||
                strlen(argv[i]) > AGENT_QUEUE_MAX_POLICY_RULE) {
                cli_err("add: --policy rule must be between 1 and %d bytes",
                        AGENT_QUEUE_MAX_POLICY_RULE);
                goto done;
            }
            char **nv = realloc(policy, sizeof *nv * (size_t)(npolicy + 1));
            if (!nv) {
                cli_err("add: out of memory");
                goto done;
            }
            policy = nv;
            policy[npolicy] = strdup(argv[i]);
            if (!policy[npolicy]) {
                cli_err("add: out of memory");
                goto done;
            }
            npolicy++;
            continue;
        }
        if (!strcmp(a, "--allow-tools")) { allow_tools = 1; continue; }
        if (!strcmp(a, "--auto")) { auto_approve = 1; continue; }
        if (!strcmp(a, "--model")) {
            if (++i >= argc) {
                cli_err("add: --model needs a value");
                goto done;
            }
            if (model) {
                cli_err("add: --model given twice");
                goto done;
            }
            if (!*argv[i] || strlen(argv[i]) > AGENT_QUEUE_MAX_MODEL) {
                cli_err("add: --model must be between 1 and %d bytes",
                        AGENT_QUEUE_MAX_MODEL);
                goto done;
            }
            model = strdup(argv[i]);
            if (!model) {
                cli_err("add: out of memory");
                goto done;
            }
            continue;
        }
        if (!strcmp(a, "--task-id")) {
            if (++i >= argc) {
                cli_err("add: --task-id needs a value");
                goto done;
            }
            if (task_id) {
                cli_err("add: --task-id given twice");
                goto done;
            }
            if (!*argv[i] || strlen(argv[i]) > 64) {
                cli_err("add: --task-id must be between 1 and 64 bytes");
                goto done;
            }
            task_id = strdup(argv[i]);
            if (!task_id) {
                cli_err("add: out of memory");
                goto done;
            }
            continue;
        }
        if (!strcmp(a, "--parent-session")) {
            if (++i >= argc) {
                cli_err("add: --parent-session needs a value");
                goto done;
            }
            if (parent_session) {
                cli_err("add: --parent-session given twice");
                goto done;
            }
            if (!*argv[i] || strlen(argv[i]) > 1024) {
                cli_err("add: --parent-session must be between 1 and 1024 "
                        "bytes");
                goto done;
            }
            parent_session = strdup(argv[i]);
            if (!parent_session) {
                cli_err("add: out of memory");
                goto done;
            }
            continue;
        }
        if (!strcmp(a, "--ctx")) {
            if (++i >= argc) {
                cli_err("add: --ctx needs a value");
                goto done;
            }
            if (have_ctx) {
                cli_err("add: --ctx given twice");
                goto done;
            }
            if (parse_ll(argv[i], &ctx) != 0 || ctx < 1 ||
                ctx > AGENT_QUEUE_MAX_TOKEN_LIMIT) {
                cli_err("add: --ctx must be between 1 and %d: %s",
                        AGENT_QUEUE_MAX_TOKEN_LIMIT, argv[i]);
                goto done;
            }
            have_ctx = 1;
            continue;
        }
        if (!strcmp(a, "-n") || !strcmp(a, "--n-predict")) {
            if (++i >= argc) {
                cli_err("add: %s needs a value", a);
                goto done;
            }
            if (have_npred) {
                cli_err("add: --n-predict given twice");
                goto done;
            }
            if (parse_ll(argv[i], &npred) != 0 || npred < 1 ||
                npred > AGENT_QUEUE_MAX_TOKEN_LIMIT) {
                cli_err("add: --n-predict must be between 1 and %d: %s",
                        AGENT_QUEUE_MAX_TOKEN_LIMIT, argv[i]);
                goto done;
            }
            have_npred = 1;
            continue;
        }
        if (a[0] == '-' && a[1]) {
            cli_err("add: unknown option: %s", a);
            goto done;
        }
        break;
    }
    if (!mode_set && (prompt || have_steps || npolicy || allow_tools ||
                      auto_approve || model || have_ctx || have_npred ||
                      task_id || parent_session)) {
        cli_err("add: --prompt/--max-steps/--policy/--allow-tools/--auto/"
                "--model/--ctx/--n-predict/--task-id/--parent-session "
                "require --agent or --plan");
        goto done;
    }
    if (have_in && have_at) {
        cli_err("add: use either --in or --at, not both");
        goto done;
    }
    int arc = argc - i;
    if (agent) {
        if (prompt && arc > 0) {
            cli_err("add: prompt given both with --prompt and positionally");
            goto done;
        }
        if (!prompt && arc <= 0) {
            cli_err("add: agent task needs a prompt (-p PROMPT or positional)");
            goto done;
        }
        if (!prompt) {
            prompt = join_args(arc, argv + i);
            if (!prompt) {
                cli_err("add: out of memory");
                goto done;
            }
        }
    } else {
        if (arc <= 0) {
            cli_err("add needs a COMMAND (use `--` before options that start "
                    "with `-`)");
            goto done;
        }
    }
    if (!have_timeout) timeout = agent ? 300 : 60;
    long long now = (long long)time(NULL);
    long long due = now;
    if (have_in) {
        if (in > LLONG_MAX - now) {
            cli_err("add: --in is too large");
            goto done;
        }
        due = now + in;
    }
    if (have_at) due = at;
    char *out = NULL, *err = NULL;
    long long id = 0;
    int arc_rc;
    if (agent) {
        AgentQueueAgentSpec spec;
        memset(&spec, 0, sizeof spec);
        spec.prompt = prompt;
        spec.mode = is_plan ? "plan" : "agent";
        spec.max_steps = (int)max_steps;
        spec.policy = (const char *const *)policy;
        spec.npolicy = npolicy;
        spec.allow_tools = allow_tools;
        spec.auto_approve = auto_approve;
        spec.model = model;
        spec.ctx = (int)ctx;
        spec.npred = (int)npred;
        spec.task_id = task_id;
        spec.parent_session = parent_session;
        arc_rc = agent_queue_add_agent(&spec, due, attempts, timeout, now, &id,
                                       json, &out, &err);
    } else {
        arc_rc = agent_queue_add(argv + i, arc, due, attempts, timeout, now,
                                 &id, json, &out, &err);
    }
    if (arc_rc != 0) {
        api_err(err);
        free(err);
        free(out);
        goto done;
    }
    free(err);
    print_message(out);
    free(out);
    rc = 0;
done:
    free(prompt);
    free(model);
    free(task_id);
    free(parent_session);
    free_strvec(policy, npolicy);
    return rc;
}

static int cmd_list(int argc, char **argv, int json) {
    int limit = 0;
    const char *status = NULL;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--limit") || !strcmp(a, "-n")) {
            if (++i >= argc) {
                cli_err("list: --limit needs a value");
                return 1;
            }
            if (parse_limit(argv[i], AGENT_QUEUE_MAX_TASKS, &limit,
                            "list") != 0)
                return 1;
        } else if (!strcmp(a, "--status")) {
            if (++i >= argc) {
                cli_err("list: --status needs a value");
                return 1;
            }
            if (status) {
                cli_err("list: --status given twice");
                return 1;
            }
            status = argv[i];
        } else if (a[0] == '-' && a[1]) {
            cli_err("list: unknown option: %s", a);
            return 1;
        } else {
            cli_err("list: unexpected argument: %s", a);
            return 1;
        }
    }
    char *out = NULL, *err = NULL;
    if (agent_queue_list(limit, status, (long long)time(NULL), json, &out,
                         &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    print_message(out);
    free(out);
    return 0;
}

static int parse_id_arg(int argc, char **argv, int json, const char *cmd,
                        long long *id_out) {
    const char *ids = NULL;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--id") || !strcmp(a, "-i")) {
            if (++i >= argc) { cli_err("%s: --id needs a value", cmd); return -1; }
            if (ids) { cli_err("%s: task id given twice", cmd); return -1; }
            ids = argv[i];
        } else if (a[0] == '-' && a[1]) {
            cli_err("%s: unknown option: %s", cmd, a);
            return -1;
        } else if (!ids) {
            ids = a;
        } else {
            cli_err("%s: unexpected argument: %s", cmd, a);
            return -1;
        }
    }
    if (!ids) {
        cli_err("%s needs a task ID (see `kepler queue list`)", cmd);
        return -1;
    }
    long long id = 0;
    if (parse_ll(ids, &id) != 0 || id <= 0) {
        cli_err("%s: task id must be a positive integer: %s", cmd, ids);
        return -1;
    }
    *id_out = id;
    return json;
}

static int cmd_show(int argc, char **argv, int json) {
    long long id = 0;
    json = parse_id_arg(argc, argv, json, "show", &id);
    if (json < 0) return 1;
    char *out = NULL, *err = NULL;
    if (agent_queue_show(id, json, &out, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    print_message(out);
    free(out);
    return 0;
}

static int cmd_cancel(int argc, char **argv, int json) {
    long long id = 0;
    json = parse_id_arg(argc, argv, json, "cancel", &id);
    if (json < 0) return 1;
    char *out = NULL, *err = NULL;
    if (agent_queue_cancel(id, json, &out, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    print_message(out);
    free(out);
    return 0;
}

static int cmd_clear(int argc, char **argv, int json) {
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else {
            cli_err("clear: unexpected argument: %s", argv[i]);
            return 1;
        }
    }
    char *out = NULL, *err = NULL;
    if (agent_queue_clear(json, &out, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    print_message(out);
    free(out);
    return 0;
}

static int cmd_run(int argc, char **argv, int json) {
    int max_tasks = 0;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--json")) json = 1;
        else if (!strcmp(a, "--max-tasks")) {
            if (++i >= argc) {
                cli_err("run: --max-tasks needs a value");
                return 1;
            }
            if (parse_limit(argv[i], AGENT_QUEUE_MAX_TASKS, &max_tasks,
                            "run") != 0)
                return 1;
        } else {
            cli_err("run: unexpected argument: %s", a);
            return 1;
        }
    }
    char *out = NULL, *err = NULL;
    AgentQueueRunStats st;
    if (agent_queue_run((long long)time(NULL), max_tasks, json, &st, &out,
                        &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    if (!json && st.ran == 0 && st.recovered == 0) {
        fputs("(no tasks due)\n", stdout);
    } else {
        print_message(out);
    }
    free(out);
    return 0;
}

static int cmd_path(int argc, char **argv, int json) {
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else {
            cli_err("path: unexpected argument: %s", argv[i]);
            return 1;
        }
    }
    char *path = NULL, *err = NULL;
    if (agent_queue_path(&path, &err) != 0) {
        api_err(err);
        free(err);
        return 1;
    }
    free(err);
    if (json) {
        fputs("{\"path\":", stdout);
        json_string(stdout, path);
        fputs("}\n", stdout);
    } else {
        printf("%s\n", path);
    }
    free(path);
    return 0;
}

static void usage(FILE *f) {
    fputs(
        "usage: kepler queue <command> [options]\n"
        "  list [--limit N] [--status pending|running|done|failed] [--json]\n"
        "  add [--in DURATION | --at UNIX_TIME] [--attempts N]\n"
        "      [--timeout DURATION] [--json] -- COMMAND [ARG...]\n"
        "  add --agent|--plan -p PROMPT [--max-steps N] [--policy RULE]...\n"
        "      [--allow-tools] [--auto] [--model PATH] [--ctx N]\n"
        "      [-n N] [--task-id ID] [--parent-session SESSION]\n"
        "      [--in DURATION | --at UNIX_TIME] [--attempts N]\n"
        "      [--timeout DURATION] [--json]\n"
        "  show ID [--json]                  task details and output tail\n"
        "  cancel ID [--json]                remove a task from the queue\n"
        "  clear [--json]                    drop finished tasks\n"
        "  run [--max-tasks N] [--json]      run due tasks once\n"
        "  path [--json]\n"
        "  help\n"
        "\n"
        "Tasks run COMMAND directly via execvp (never through a shell), with\n"
        "stdin from /dev/null and stdout+stderr captured to a bounded tail.\n"
        "Agent tasks run the headless `chat` frontend (sibling of kepler,\n"
        "KEPLER_CHAT_BIN or PATH) with --format json to answer PROMPT; the\n"
        "stored output is the final answer and failures carry the JSON error\n"
        "or exit status. Each agent task runs with its own child journal under\n"
        "the sessions directory; --task-id names it (default task-<id>) and\n"
        "--parent-session links a parent journal (path or session id), which\n"
        "receives a compact task_result record with summary, spoken_answer,\n"
        "findings, sources, artifacts, open_questions and actions when the\n"
        "task finishes. Agent tasks default to a 300s timeout and 20 steps;\n"
        "--policy rules are \"tool pattern allow|ask|deny\" (repeatable).\n"
        "Defaults: due now, 3 attempts, 60s timeout per attempt. A failed\n"
        "attempt is retried with exponential backoff (5s, 10s, ... up to 1h)\n"
        "until --attempts is exhausted. Durations accept seconds or s/m/h/d/w\n"
        "suffixes. Tasks live in local JSONL (default\n"
        "~/.local/share/kepler/queue/queue.jsonl, override KEPLER_QUEUE_DIR);\n"
        "only one worker runs at a time (worker.lock), and a task left\n"
        "`running` by a crashed worker is recovered on the next run.\n"
        "Options before `--` belong to `queue add`; everything after is the\n"
        "command (or start the command at the first non-option argument).\n",
        f);
}

int queue_cmd(int argc, char **argv, int json) {
    if (argc <= 0) return cmd_list(0, NULL, json);
    if (!strcmp(argv[0], "--json")) return queue_cmd(argc - 1, argv + 1, 1);
    const char *sub = argv[0];
    if (!strcmp(sub, "list") || !strcmp(sub, "ls"))
        return cmd_list(argc - 1, argv + 1, json);
    if (!strcmp(sub, "add") || !strcmp(sub, "enqueue"))
        return cmd_add(argc - 1, argv + 1, json);
    if (!strcmp(sub, "show") || !strcmp(sub, "inspect"))
        return cmd_show(argc - 1, argv + 1, json);
    if (!strcmp(sub, "cancel") || !strcmp(sub, "rm") ||
        !strcmp(sub, "delete"))
        return cmd_cancel(argc - 1, argv + 1, json);
    if (!strcmp(sub, "clear") || !strcmp(sub, "clean"))
        return cmd_clear(argc - 1, argv + 1, json);
    if (!strcmp(sub, "run") || !strcmp(sub, "tick") ||
        !strcmp(sub, "work"))
        return cmd_run(argc - 1, argv + 1, json);
    if (!strcmp(sub, "path") || !strcmp(sub, "where"))
        return cmd_path(argc - 1, argv + 1, json);
    if (!strcmp(sub, "help") || !strcmp(sub, "-h") || !strcmp(sub, "--help")) {
        usage(stdout);
        return 0;
    }
    cli_err("unknown command: %s", sub);
    usage(stderr);
    return 1;
}
