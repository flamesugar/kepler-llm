// agent_tools.c — local tools and argument parsing for the interactive chat.
// This is frontend code: it links into tools/chat and its test, not libkepler.
#include "agent_tools.h"
#include "agent_tools_internal.h"
#include "calc.h"
#include "clocksub.h"
#include "kl_json.h"
#include "kl_util.h"
#include "session_search.h"
#include <pthread.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define READ_MAX_BYTES  (48 * 1024)
#define READ_MAX_LINES  2000
#define LIST_MAX_ENTRIES 300
#define LIST_MAX_BYTES   (16 * 1024)
#define WRITE_MAX_BYTES (1024 * 1024)
#define RUN_MAX_BYTES   (64 * 1024)
#define RUN_TIMEOUT_MS  30000

static pthread_mutex_t g_journal_mtx = PTHREAD_MUTEX_INITIALIZER;
static char *g_journal_path;

void agent_tools_set_journal(const char *path) {
    char *copy = path && *path ? strdup(path) : NULL;
    if (path && *path && !copy) return;
    pthread_mutex_lock(&g_journal_mtx);
    free(g_journal_path);
    g_journal_path = copy;
    pthread_mutex_unlock(&g_journal_mtx);
}

static char *journal_path_dup(void) {
    pthread_mutex_lock(&g_journal_mtx);
    char *copy = g_journal_path ? strdup(g_journal_path) : NULL;
    pthread_mutex_unlock(&g_journal_mtx);
    return copy;
}

// Expand tool paths: ~/... and the desktop aliases (Desktop/..., Рабочий
// стол/... and ~/Desktop/...) resolve to real directories.
int agent_tool_expand_path(const char *in, char *out, size_t cap) {
    if (!in) in = "";
    const char *home = getenv("HOME");
    char desk[PATH_MAX];
    int have_desk = agent_desktop_dir(desk, sizeof desk) == 0;
    if (home && home[0] && !strcmp(in, "~")) {
        if (snprintf(out, cap, "%s", home) >= (int)cap) return -1;
        return 0;
    }
    if (home && home[0] && !strncmp(in, "~/", 2)) {
        const char *rest = in + 2;
        if (have_desk && (!strncmp(rest, "Desktop", 7) &&
                          (rest[7] == 0 || rest[7] == '/'))) {
            if (snprintf(out, cap, "%s%s", desk, rest + 7) >= (int)cap) return -1;
            return 0;
        }
        {
            static const char ru_desk[] = "Рабочий стол";
            size_t rl = sizeof ru_desk - 1;
            if (have_desk && !strncmp(rest, ru_desk, rl) &&
                (rest[rl] == 0 || rest[rl] == '/')) {
                if (snprintf(out, cap, "%s%s", desk, rest + rl) >= (int)cap) return -1;
                return 0;
            }
        }
        if (snprintf(out, cap, "%s/%s", home, rest) >= (int)cap) return -1;
        return 0;
    }
    if (have_desk) {
        const char *rest = NULL;
        if (!strncasecmp(in, "Desktop", 7) && (in[7] == 0 || in[7] == '/'))
            rest = in + 7;
        else if (!strncmp(in, "Рабочий стол", strlen("Рабочий стол")) &&
                 (in[strlen("Рабочий стол")] == 0 || in[strlen("Рабочий стол")] == '/'))
            rest = in + strlen("Рабочий стол");
        if (rest) {
            if (snprintf(out, cap, "%s%s", desk, rest) >= (int)cap) return -1;
            return 0;
        }
    }
    if (snprintf(out, cap, "%s", in) >= (int)cap) return -1;
    return 0;
}

// ---- tool declarations -----------------------------------------------------

static const ChatTool g_agent[] = {
    { "read_file",
      "Read a UTF-8 text file or extract selectable PDF text. Returns numbered lines; large files are truncated. Path may be ~ or Desktop/.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"File path, relative to current directory.\"},"
      "\"offset\":{\"type\":\"integer\",\"description\":\"First line to return (1-based).\"},"
      "\"limit\":{\"type\":\"integer\",\"description\":\"Max lines.\"}},"
      "\"required\":[\"path\"]}" },
    { "list_dir",
      "List a directory (sorted; trailing slash = subdirectory). Path may be ~ or Desktop/.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"Directory path (default: current directory).\"}},"
      "\"required\":[]}" },
    { "view_image",
      "Look at an image file (PNG/JPEG/BMP/WebP/GIF) with the vision model. Use it "
      "to inspect a screenshot, a chart or a photo.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"Image file to look at.\"}},"
      "\"required\":[\"path\"]}" },
    { "find_files",
      "Find files/dirs under a path whose relative path contains a case-insensitive substring. Skips symlinked dirs and / pseudo filesystems. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"Directory to search (default: current; ~ and Desktop/ allowed).\"},"
      "\"query\":{\"type\":\"string\",\"description\":\"Non-empty substring (case-insensitive, ASCII/Cyrillic).\"},"
      "\"limit\":{\"type\":\"integer\",\"description\":\"Max entries (default 20, max 200).\"}},"
      "\"required\":[\"query\"]}" },
    { "search_text",
      "Search text files under a path for a case-insensitive substring; returns path:line: text. Skips binary files over 1 MiB, .git, symlinked dirs and / pseudo filesystems. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"Directory to search (default: current; ~ and Desktop/ allowed).\"},"
      "\"query\":{\"type\":\"string\",\"description\":\"Non-empty substring (case-insensitive, ASCII/Cyrillic).\"},"
      "\"limit\":{\"type\":\"integer\",\"description\":\"Max matching lines (default 20, max 200).\"}},"
      "\"required\":[\"query\"]}" },
    { "fetch_url",
      "Fetch an http:// or https:// page as readable text (HTML reduced to title and main text). Blocks private/local addresses and non-HTTP schemes. Cached pages can be read with offline=true. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"url\":{\"type\":\"string\",\"description\":\"http:// or https:// URL.\"},"
      "\"max_chars\":{\"type\":\"integer\",\"description\":\"Max extracted characters (default 8000, max 48000).\"},"
      "\"offline\":{\"type\":\"boolean\",\"description\":\"Read only local page cache (default false).\"}},"
      "\"required\":[\"url\"]}" },
    { "web_search",
      "Search the web; returns numbered title, URL and snippet results for citation. Uses DuckDuckGo HTML unless KEPLER_WEB_SEARCH_URL overrides; offline=true searches cached pages. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"query\":{\"type\":\"string\",\"description\":\"Search query.\"},"
      "\"limit\":{\"type\":\"integer\",\"description\":\"Max results (default 5, max 10).\"},"
      "\"offline\":{\"type\":\"boolean\",\"description\":\"Search only local cache (default false).\"}},"
      "\"required\":[\"query\"]}" },
    { "read_page",
      "Read an open Chromium page tab via DevTools (KEPLER_CDP_URL, default http://127.0.0.1:9222). Returns tab list, selected title/URL, readable text and links. Needs approval.",
      "{\"type\":\"object\",\"properties\":{"
      "\"tab\":{\"type\":\"integer\",\"description\":\"1-based page tab (default: first).\"},"
      "\"max_chars\":{\"type\":\"integer\",\"description\":\"Max page characters (default 8000, max 48000).\"},"
      "\"max_links\":{\"type\":\"integer\",\"description\":\"Max links (default 20, max 100; 0 hides links).\"}},"
      "\"required\":[]}" },
    { "memory_save",
      "Save a durable local fact, decision or preference to long-term memory. Same scope+key updates (keeps old value as history); ttl seconds, 0/omitted = never. Stored only here; needs approval.",
      "{\"type\":\"object\",\"properties\":{"
      "\"key\":{\"type\":\"string\",\"description\":\"Short unique key in scope (e.g. city or report-style).\"},"
      "\"content\":{\"type\":\"string\",\"description\":\"Text to remember.\"},"
      "\"scope\":{\"type\":\"string\",\"description\":\"Optional namespace (default global; e.g. a project).\"},"
      "\"tags\":{\"type\":\"string\",\"description\":\"Optional comma-separated tags.\"},"
      "\"ttl\":{\"type\":\"integer\",\"description\":\"Optional TTL seconds (default 0 = never).\"}},"
      "\"required\":[\"key\",\"content\"]}" },
    { "memory_recall",
      "Search durable local memory by case-insensitive terms (ASCII/Cyrillic). Returns scope, key, version, updated time and tags; history=true shows previous value. Omit query to list. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"query\":{\"type\":\"string\",\"description\":\"Terms; all must match key, tags, scope or content. Omit to list.\"},"
      "\"scope\":{\"type\":\"string\",\"description\":\"Only return memories in this scope.\"},"
      "\"tag\":{\"type\":\"string\",\"description\":\"Only return memories with this tag.\"},"
      "\"limit\":{\"type\":\"integer\",\"description\":\"Max entries (default 10, max 50).\"},"
      "\"history\":{\"type\":\"boolean\",\"description\":\"Show previous value for updated memories (default false).\"}},"
      "\"required\":[]}" },
    { "memory_forget",
      "Delete a durable memory by scope+key, or all in a scope with all=true and scope, or all memories with all=true and no scope. Needs approval.",
      "{\"type\":\"object\",\"properties\":{"
      "\"key\":{\"type\":\"string\",\"description\":\"Key to delete (default scope global).\"},"
      "\"scope\":{\"type\":\"string\",\"description\":\"Scope/namespace (default global; with all=true limits to this scope).\"},"
      "\"all\":{\"type\":\"boolean\",\"description\":\"Delete all in scope, or all memories if scope omitted (default false).\"}},"
      "\"required\":[]}" },
    { "session_search",
      "Search past chat session journals (local JSONL, read-only) by words. Matching is case-insensitive for ASCII and Cyrillic and accepts word prefixes; records are ranked across the selected journals with BM25. Returns session id, 0-based record number, role, time, score and a text snippet. Empty query lists newest records; scope=all searches every saved session (default current). Use session_read with session and record for the full text. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"query\":{\"type\":\"string\",\"description\":\"Words to find (up to 16 terms); omit or empty to list newest records.\"},"
      "\"scope\":{\"type\":\"string\",\"description\":\"current (default, this session) or all saved sessions.\"},"
      "\"session\":{\"type\":\"string\",\"description\":\"Optional session id, \\\"current\\\", or .jsonl path; overrides scope.\"},"
      "\"role\":{\"type\":\"string\",\"description\":\"Optional role filter: user, assistant, tool or system.\"},"
      "\"since\":{\"type\":\"integer\",\"description\":\"Optional minimum Unix timestamp, inclusive.\"},"
      "\"until\":{\"type\":\"integer\",\"description\":\"Optional maximum Unix timestamp, inclusive.\"},"
      "\"limit\":{\"type\":\"integer\",\"description\":\"Max records (default 10, max 100).\"},"
      "\"snippet_chars\":{\"type\":\"integer\",\"description\":\"Snippet window in bytes (default 160, 20..500).\"}},"
      "\"required\":[]}" },
    { "session_read",
      "Read full records from a chat session journal (local JSONL, read-only) by session id/path (default current) and record number or offset/limit. Returns 0-based record numbers, role, time and full text. Use the session id and record number from session_search. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"session\":{\"type\":\"string\",\"description\":\"Session id, \\\"current\\\", or .jsonl path (default current).\"},"
      "\"record\":{\"type\":\"integer\",\"description\":\"Exact 0-based record number from session_search; overrides offset/limit.\"},"
      "\"offset\":{\"type\":\"integer\",\"description\":\"0-based first record for a range (default 0).\"},"
      "\"limit\":{\"type\":\"integer\",\"description\":\"Max records in a range (default 20, max 100).\"}},"
      "\"required\":[]}" },
    { "schedule_add",
      "Schedule a local desktop reminder for a future time, file/page change or system event, optionally repeating. Stored locally and delivered via desktop notifications by kepler daemon or kepler schedule run. Give exactly one trigger: in (seconds), at (Unix timestamp), cron (5-field local cron or @hourly/@daily/@weekly/@monthly/@yearly), watch (file/dir path; fires on metadata change), web (http/https URL; fires on readable-text change), or event (proc:NAME, power:ac, net:IFACE; fires on state change). Triggers re-arm after firing; every > 0 repeats at a fixed interval (collapses missed runs; cannot combine with cron/watch/web/event). Needs approval.",
      "{\"type\":\"object\",\"properties\":{"
      "\"message\":{\"type\":\"string\",\"description\":\"Reminder notification text.\"},"
      "\"title\":{\"type\":\"string\",\"description\":\"Optional title (default Reminder).\"},"
      "\"in\":{\"type\":\"integer\",\"description\":\"Delay in seconds (>= 0).\"},"
      "\"at\":{\"type\":\"integer\",\"description\":\"Absolute Unix timestamp.\"},"
      "\"every\":{\"type\":\"integer\",\"description\":\"Repeat interval seconds (0/omitted = one-shot).\"},"
      "\"cron\":{\"type\":\"string\",\"description\":\"5-field local cron or @hourly/@daily/@weekly/@monthly/@yearly; not with in/at/every/watch.\"},"
      "\"watch\":{\"type\":\"string\",\"description\":\"File/dir path (~/home or relative); fires on stat change; not with in/at/every/cron/web.\"},"
      "\"web\":{\"type\":\"string\",\"description\":\"http/https URL to poll for text changes; not with in/at/every/cron/watch/event.\"},"
      "\"event\":{\"type\":\"string\",\"description\":\"proc:NAME, power:ac or net:IFACE; not with in/at/every/cron/watch/web.\"}},"
      "\"required\":[\"message\"]}" },
    { "schedule_list",
      "List scheduled reminders by due time with id, title and repeat; history=true includes fired. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"limit\":{\"type\":\"integer\",\"description\":\"Max reminders (default 20, max 100).\"},"
      "\"history\":{\"type\":\"boolean\",\"description\":\"Include fired reminders (default false).\"}},"
      "\"required\":[]}" },
    { "schedule_cancel",
      "Cancel one scheduled local reminder by its numeric id (see "
      "schedule_list). Needs approval.",
      "{\"type\":\"object\",\"properties\":{"
      "\"id\":{\"type\":\"integer\",\"description\":\"Reminder id to cancel.\"}},"
      "\"required\":[\"id\"]}" },
    { "queue_list",
      "List persistent background tasks (argv commands and headless agents), pending/running first: id, status, attempts, due time, timeout, command/prompt, last exit code/error. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"limit\":{\"type\":\"integer\",\"description\":\"Max tasks (default 20, max 500).\"},"
      "\"status\":{\"type\":\"string\",\"description\":\"Filter: pending, running, done or failed.\"}},"
      "\"required\":[]}" },
    { "queue_add",
      "Queue a background headless agent task (child session) run later by kepler daemon or kepler queue run. Answers prompt in agent or plan mode up to max_steps tool steps; stores answer/error plus a compact result envelope (summary, spoken_answer, findings, sources, artifacts, open_questions, actions) and its own child journal, and appends task_result to parent_session (default current chat journal). in (seconds) or at (Unix timestamp); default due now, 3 attempts, 300s timeout. policy is an array of \"tool pattern allow|ask|deny\" rules; allow_tools allows read-only tools; auto approves tools. Needs approval.",
      "{\"type\":\"object\",\"properties\":{"
      "\"prompt\":{\"type\":\"string\",\"description\":\"Task prompt (1..4096 bytes).\"},"
      "\"mode\":{\"type\":\"string\",\"description\":\"agent (default) or plan (read-only).\"},"
      "\"in\":{\"type\":\"integer\",\"description\":\"Delay in seconds (>= 0).\"},"
      "\"at\":{\"type\":\"integer\",\"description\":\"Absolute Unix timestamp.\"},"
      "\"max_steps\":{\"type\":\"integer\",\"description\":\"Max tool steps (default 20, max 100).\"},"
      "\"attempts\":{\"type\":\"integer\",\"description\":\"Max attempts on failure (default 3, max 20).\"},"
      "\"timeout\":{\"type\":\"integer\",\"description\":\"Seconds per attempt (default 300).\"},"
      "\"policy\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"description\":\"Policy rules: \\\"tool pattern allow|ask|deny\\\".\"},"
      "\"allow_tools\":{\"type\":\"boolean\",\"description\":\"Allow tool use in background agent (default false).\"},"
      "\"auto\":{\"type\":\"boolean\",\"description\":\"Auto-approve tools (default false).\"},"
      "\"model\":{\"type\":\"string\",\"description\":\"Explicit model path.\"},"
      "\"ctx\":{\"type\":\"integer\",\"description\":\"Context size override.\"},"
      "\"npred\":{\"type\":\"integer\",\"description\":\"Max new tokens per reply.\"},"
      "\"task_id\":{\"type\":\"string\",\"description\":\"Stable child task id (default task-<queue id>).\"},"
      "\"parent_session\":{\"type\":\"string\",\"description\":\"Parent journal path or session id (default current chat journal).\"}},"
      "\"required\":[\"prompt\"]}" },
    { "queue_cancel",
      "Cancel (remove) one queued or finished background task by its numeric "
      "id (see queue_list). Needs approval.",
      "{\"type\":\"object\",\"properties\":{"
      "\"id\":{\"type\":\"integer\",\"description\":\"Queue task id to cancel.\"}},"
      "\"required\":[\"id\"]}" },
    { "write_file",
      "Create or replace a UTF-8 file (preferred for file creation). Path may start with ~ or Desktop/; the Desktop directory is the user's configured desktop folder. Refuses to overwrite existing images.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"File path, relative to the current directory.\"},"
      "\"content\":{\"type\":\"string\",\"description\":\"Complete new file contents.\"}},"
      "\"required\":[\"path\",\"content\"]}" },
    { "write_doc",
      "Create a document from Markdown-like text: txt, md, csv, json (validated), html, docx, xlsx (content is CSV), pptx (#/## headings and --- start slides) and pdf (Unicode/Cyrillic font). Format from extension or format. Markdown supports #/##/### headings, paragraphs, bullet/ordered lists and --- rules.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"Output path; extension selects format (~ and Desktop/ allowed).\"},"
      "\"format\":{\"type\":\"string\",\"description\":\"txt, md, csv, json, html, docx, xlsx, pptx or pdf.\"},"
      "\"title\":{\"type\":\"string\",\"description\":\"Optional title (HTML/DOCX/PPTX/PDF title, XLSX sheet name).\"},"
      "\"content\":{\"type\":\"string\",\"description\":\"Body text, or CSV rows for xlsx.\"}},"
      "\"required\":[\"path\",\"content\"]}" },
    { "write_report",
      "Create a structured report with numbered sources. Templates: report (title, metadata, Summary, body, sources), brief (one-page extract), memo (To/From/Date, body), slides (title, Summary, #/## slides, sources). Sources render in order as [1], [2]... Formats: html, docx, pdf, pptx, md, txt via extension or format; use write_doc for xlsx/csv. Needs approval.",
      "{\"type\":\"object\",\"properties\":{"
      "\"path\":{\"type\":\"string\",\"description\":\"Output path; extension selects html, docx, pdf, pptx, md or txt (~ and Desktop/ allowed).\"},"
      "\"format\":{\"type\":\"string\",\"description\":\"html, docx, pdf, pptx, md or txt.\"},"
      "\"template\":{\"type\":\"string\",\"description\":\"report (default), brief, memo or slides.\"},"
      "\"title\":{\"type\":\"string\",\"description\":\"Report title (required).\"},"
      "\"subtitle\":{\"type\":\"string\",\"description\":\"Optional subtitle.\"},"
      "\"summary\":{\"type\":\"string\",\"description\":\"Optional executive summary/lead paragraph.\"},"
      "\"content\":{\"type\":\"string\",\"description\":\"Main body as Markdown-like text; required unless summary given.\"},"
      "\"sources\":{\"type\":\"array\",\"description\":\"Numbered sources: strings or {title,url,note}, up to 100.\"},"
      "\"author\":{\"type\":\"string\",\"description\":\"Optional author (From in memo).\"},"
      "\"date\":{\"type\":\"string\",\"description\":\"Optional date text, e.g. 2026-12-20.\"},"
      "\"to\":{\"type\":\"string\",\"description\":\"Optional recipient for memo.\"},"
      "\"lang\":{\"type\":\"string\",\"description\":\"Template labels: ru (default) or en.\"}},"
      "\"required\":[\"path\",\"title\"]}" },
    { "run_command",
      "Run a shell command with /bin/sh -c and return its output and exit code. Use write_file rather than echo/cat redirection to create files.",
      "{\"type\":\"object\",\"properties\":{"
      "\"command\":{\"type\":\"string\",\"description\":\"Command line to execute.\"}},"
      "\"required\":[\"command\"]}" },
    { "check_command",
      "Run a read-only inspection command without a shell (arguments split on whitespace, quotes group; pipes/redirection refused). Allowed: git status, log, diff, show, branch/tag/remote list forms, rev-parse, rev-list, describe, blame, grep, shortlog, ls-files, ls-tree, cat-file, for-each-ref, name-rev, merge-base, diff-tree, show-ref, symbolic-ref, reflog, stash list/show, worktree list; plus ls, pwd, stat, file, wc, du, df, uname, id, readlink. Flags that write or launch external programs are rejected. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"command\":{\"type\":\"string\",\"description\":\"One inspection command with args, e.g. 'git status --short' or 'git log --oneline -5'.\"}},"
      "\"required\":[\"command\"]}" },
    { "calculate",
      "Evaluate a mathematical expression safely (no variables or code). Supports + - * / ^, parentheses, postfix % (divide by 100), constants pi/tau/e, and functions sqrt, cbrt, abs, round, floor, ceil, trunc, ln, log, log2, log10, exp, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, pow, mod, atan2, hypot, min, max, clamp. Angles are radians. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"expression\":{\"type\":\"string\",\"description\":\"Arithmetic expression, e.g. '(1.2e3 * 15%) / 3 + sqrt(2)'.\"}},"
      "\"required\":[\"expression\"]}" },
    { "screenshot",
      "Take a screenshot and look at it. Use target \"active\" for the focused "
      "window or omit target for the full desktop. With \"url\" it renders that "
      "web page in a headless browser (Playwright).",
      "{\"type\":\"object\",\"properties\":{"
      "\"url\":{\"type\":\"string\",\"description\":\"Web page URL to render (http/https). Omit to capture the desktop.\"},"
      "\"path\":{\"type\":\"string\",\"description\":\"Optional output PNG path.\"},"
      "\"target\":{\"type\":\"string\",\"description\":\"active for the focused window, desktop for the whole screen (default).\"}},"
      "\"required\":[]}" },
    { "open",
      "Open a URL, file or directory in the desktop's default application "
      "(browser, editor, file manager). Paths may start with ~ or Desktop/.",
      "{\"type\":\"object\",\"properties\":{"
      "\"target\":{\"type\":\"string\",\"description\":\"URL or file/directory path to open.\"}},"
      "\"required\":[\"target\"]}" },
    { "volume",
      "Read or change the default audio output volume (wpctl on PipeWire, "
      "pactl on PulseAudio). Actions: get (default), set (percent 0-100), "
      "up, down (optional step, default 5), mute, unmute or toggle.",
      "{\"type\":\"object\",\"properties\":{"
      "\"action\":{\"type\":\"string\",\"description\":\"get, set, up, down, mute, unmute or toggle.\"},"
      "\"percent\":{\"type\":\"integer\",\"description\":\"Target volume 0-100 for action=set.\"},"
      "\"step\":{\"type\":\"integer\",\"description\":\"Percent step for up/down (default 5).\"}},"
      "\"required\":[]}" },
    { "player",
      "Query or control the active media player (MPRIS via playerctl). "
      "Actions: status (default), play, pause, play-pause, next, previous or stop.",
      "{\"type\":\"object\",\"properties\":{"
      "\"action\":{\"type\":\"string\",\"description\":\"status, play, pause, play-pause, next, previous or stop.\"}},"
      "\"required\":[]}" },
    { "brightness",
      "Read or change the screen brightness (brightnessctl). Actions: get "
      "(default), set (percent 0-100), up or down (optional step, default 5).",
      "{\"type\":\"object\",\"properties\":{"
      "\"action\":{\"type\":\"string\",\"description\":\"get, set, up or down.\"},"
      "\"percent\":{\"type\":\"integer\",\"description\":\"Target brightness 0-100 for action=set.\"},"
      "\"step\":{\"type\":\"integer\",\"description\":\"Percent step for up/down (default 5).\"}},"
      "\"required\":[]}" },
    { "notify",
      "Show a desktop notification (notify-send) with an optional title.",
      "{\"type\":\"object\",\"properties\":{"
      "\"title\":{\"type\":\"string\",\"description\":\"Notification title (default Kepler).\"},"
      "\"body\":{\"type\":\"string\",\"description\":\"Notification text.\"}},"
      "\"required\":[\"body\"]}" },
    { "system_info",
      "Read native host facts: hostname, OS/kernel, uptime, load, CPU model, "
      "memory/swap, home disk free space, battery and local time. Read-only.",
      "{\"type\":\"object\",\"properties\":{},\"required\":[]}" },
    { "list_processes",
      "List running processes with the largest resident memory: PID, MiB and "
      "name. Read-only.",
      "{\"type\":\"object\",\"properties\":{"
      "\"limit\":{\"type\":\"integer\",\"description\":\"How many processes to show (default 10, max 100).\"}},"
      "\"required\":[]}" },
    { "kill_process",
      "Send SIGTERM (default) or SIGKILL (signal: \"kill\") to a process by "
      "PID. Refuses PID 1 and the assistant's own process.",
      "{\"type\":\"object\",\"properties\":{"
      "\"pid\":{\"type\":\"integer\",\"description\":\"Process id to signal.\"},"
      "\"signal\":{\"type\":\"string\",\"description\":\"term (default) for SIGTERM or kill for SIGKILL.\"}},"
      "\"required\":[\"pid\"]}" },
    { "list_windows",
      "List open windows with title, application class and window id. Read-only.",
      "{\"type\":\"object\",\"properties\":{},\"required\":[]}" },
    { "window",
      "Focus, cycle or close desktop windows. Actions: list, focus (needs "
      "match: substring of title or app class), next, prev, close (optional "
      "match; empty closes the active window).",
      "{\"type\":\"object\",\"properties\":{"
      "\"action\":{\"type\":\"string\",\"description\":\"list, focus, next, prev or close.\"},"
      "\"match\":{\"type\":\"string\",\"description\":\"Substring of the window title or application class.\"}},"
      "\"required\":[]}" },
    { "active_window",
      "Describe the currently focused window: title, application, id, source and geometry.",
      "{\"type\":\"object\",\"properties\":{},\"required\":[]}" },
    { "clipboard_read",
      "Read text from the system clipboard.",
      "{\"type\":\"object\",\"properties\":{},\"required\":[]}" },
    { "clipboard_write",
      "Replace the system clipboard with text.",
      "{\"type\":\"object\",\"properties\":{"
      "\"text\":{\"type\":\"string\",\"description\":\"Text to copy to the clipboard.\"}},"
      "\"required\":[\"text\"]}" },
    { "type_text",
      "Type text into the focused window using simulated keyboard input.",
      "{\"type\":\"object\",\"properties\":{"
      "\"text\":{\"type\":\"string\",\"description\":\"Text to type.\"}},"
      "\"required\":[\"text\"]}" },
    { "press_key",
      "Press a key or key combination in the focused window, e.g. Return, ctrl+l, alt+Tab, ctrl+shift+t.",
      "{\"type\":\"object\",\"properties\":{"
      "\"key\":{\"type\":\"string\",\"description\":\"Key or combo such as Return, ctrl+l, alt+Tab.\"}},"
      "\"required\":[\"key\"]}" },
    { "mouse",
      "Move or click the mouse pointer, or scroll the wheel (xdotool/ydotool).",
      "{\"type\":\"object\",\"properties\":{"
      "\"action\":{\"type\":\"string\",\"description\":\"click (default), double_click, move or scroll.\"},"
      "\"x\":{\"type\":\"integer\",\"description\":\"Absolute screen x coordinate.\"},"
      "\"y\":{\"type\":\"integer\",\"description\":\"Absolute screen y coordinate.\"},"
      "\"button\":{\"type\":\"string\",\"description\":\"left (default), middle or right.\"},"
      "\"amount\":{\"type\":\"integer\",\"description\":\"Scroll clicks; negative scrolls down.\"}},"
      "\"required\":[]}" },
};

// Tools that only read: local files, the web, memory, reminders, system
// facts and the clipboard. Plan mode exposes exactly these. Anything that
// writes, runs or controls the desktop stays out, including screenshot (it
// saves a PNG) and the mixed read/change tools (volume, player, brightness,
// window).
static int tool_read_only(const char *name) {
    static const char *const names[] = {
        "read_file", "list_dir", "view_image", "find_files", "search_text",
        "fetch_url", "web_search", "read_page", "memory_recall",
        "session_search", "session_read",
        "schedule_list", "queue_list", "check_command", "calculate", "system_info",
        "list_processes", "list_windows", "active_window",
        "clipboard_read",
    };
    if (!name) return 0;
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        if (!strcmp(name, names[i])) return 1;
    return 0;
}

AgentToolSet agent_tools(int plan) {
    static const int total = (int)(sizeof g_agent / sizeof g_agent[0]);
    if (!plan) {
        AgentToolSet s = { g_agent, total };
        return s;
    }
    static ChatTool ro[sizeof g_agent / sizeof g_agent[0]];
    static int nro = -1;
    if (nro < 0) {
        int k = 0;
        for (int i = 0; i < total; i++)
            if (tool_read_only(g_agent[i].name)) ro[k++] = g_agent[i];
        nro = k;
    }
    AgentToolSet s = { ro, nro };
    return s;
}

int agent_tool_needs_approval(const char *name) {
    return name && (!strcmp(name, "write_file") || !strcmp(name, "write_doc") ||
                    !strcmp(name, "write_report") ||
                    !strcmp(name, "run_command") ||
                    !strcmp(name, "clipboard_read") || !strcmp(name, "clipboard_write") ||
                    !strcmp(name, "type_text") || !strcmp(name, "press_key") ||
                    !strcmp(name, "mouse") || !strcmp(name, "open") ||
                    !strcmp(name, "volume") || !strcmp(name, "player") ||
                    !strcmp(name, "brightness") || !strcmp(name, "notify") ||
                    !strcmp(name, "window") || !strcmp(name, "kill_process") ||
                    !strcmp(name, "read_page") ||
                    !strcmp(name, "memory_save") ||
                    !strcmp(name, "memory_forget") ||
                    !strcmp(name, "schedule_add") ||
                    !strcmp(name, "schedule_cancel") ||
                    !strcmp(name, "queue_add") ||
                    !strcmp(name, "queue_cancel"));
}

// ---- JSON arguments --------------------------------------------------------

// Return the start of the value for top-level key `key`, or NULL.
static const char *find_key(const char *json, const char *key) {
    if (!json || !key) return NULL;
    size_t kl = strlen(key);
    const char *p = json;
    while ((p = strchr(p, '"')) != NULL) {
        const char *k = ++p;
        // Skip one JSON string.
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; p++; }
        if (!*p) return NULL;
        if ((size_t)(p - k) == kl && !memcmp(k, key, kl)) {
            const char *q = p + 1;
            while (*q == ' ' || *q == '\t' || *q == '\n') q++;
            if (*q != ':') { p++; continue; }
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\n') q++;
            return q;
        }
        p++;
    }
    return NULL;
}

// Decode one JSON string starting at '"'. Appends into a growing buffer.
static char *decode_string(const char *v) {
    if (!v || *v != '"') return NULL;
    v++;
    size_t cap = 64, n = 0;
    char *s = malloc(cap);
    if (!s) return NULL;
    while (*v && *v != '"') {
        unsigned char c = (unsigned char)*v++;
        char tmp[4];
        size_t tn = 1;
        tmp[0] = (char)c;
        if (c == '\\' && *v) {
            char e = *v++;
            switch (e) {
            case 'n': tmp[0] = '\n'; break;
            case 'r': tmp[0] = '\r'; break;
            case 't': tmp[0] = '\t'; break;
            case 'b': tmp[0] = '\b'; break;
            case 'f': tmp[0] = '\f'; break;
            case '\\': tmp[0] = '\\'; break;
            case '"': tmp[0] = '"'; break;
            case '/': tmp[0] = '/'; break;
            case 'u':
                if (isxdigit((unsigned char)v[0]) && isxdigit((unsigned char)v[1]) &&
                    isxdigit((unsigned char)v[2]) && isxdigit((unsigned char)v[3])) {
                    unsigned cp;
                    if (kl_hex4(v, &cp)) cp = 0xFFFD;
                    v += 4;
                    tn = kl_utf8_put(tmp, cp);
                } else {
                    tmp[0] = '?';
                }
                break;
            default: tmp[0] = e; break;
            }
        }
        if (n + tn + 1 > cap) {
            cap = (n + tn + 1) * 2;
            char *p = realloc(s, cap);
            if (!p) { free(s); return NULL; }
            s = p;
        }
        memcpy(s + n, tmp, tn);
        n += tn;
    }
    if (*v != '"') { free(s); return NULL; }
    s[n] = 0;
    return s;
}

char *agent_arg_dup(const char *json, const char *key) {
    const char *v = find_key(json, key);
    if (!v) return NULL;
    if (*v == '"') return decode_string(v);
    // Bare number / literal: copy up to the object separator.
    const char *e = v;
    while (*e && *e != ',' && *e != '}' && *e != '\n' && *e != '\r') e++;
    while (e > v && (e[-1] == ' ' || e[-1] == '\t')) e--;
    return kl_asprintf("%.*s", (int)(e - v), v);
}

int agent_arg_str(const char *json, const char *key, char *out, size_t cap) {
    char *s = agent_arg_dup(json, key);
    if (!s) return -1;
    size_t n = strlen(s);
    if (n + 1 > cap) { free(s); return -1; }
    memcpy(out, s, n + 1);
    free(s);
    return 0;
}

int agent_arg_int(const char *json, const char *key, int def) {
    char *s = agent_arg_dup(json, key);
    if (!s) return def;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    int ok = end && end != s;
    free(s);
    return ok ? (int)v : def;
}

// ---- output helpers --------------------------------------------------------

static int tool_arg_bool(const char *args, const char *key, int def);

static char *tool_arg_trimmed_dup(const char *args, const char *key) {
    char *s = agent_arg_dup(args, key);
    if (!s) return NULL;
    char *p = s;
    while (*p && isspace((unsigned char)*p)) p++;
    char *e = p + strlen(p);
    while (e > p && isspace((unsigned char)e[-1])) e--;
    *e = 0;
    if (p != s) memmove(s, p, (size_t)(e - p) + 1);
    return s;
}

// Optional integer as long long: 0 parsed, 1 missing, -1 malformed/out of range.
static int tool_arg_ll(const char *args, const char *key, long long *out) {
    char *s = agent_arg_dup(args, key);
    if (!s) return 1;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    int ok = end != s && *end == 0 && errno != ERANGE;
    free(s);
    if (!ok) return -1;
    *out = v;
    return 0;
}

static char *tool_mem_ident(const char *args) {
    char *key = tool_arg_trimmed_dup(args, "key");
    char *scope = tool_arg_trimmed_dup(args, "scope");
    if (!scope || !*scope) {
        free(scope);
        scope = strdup("global");
    }
    char *r;
    if (key && *key)
        r = kl_asprintf("%s/%s", scope ? scope : "global", key);
    else
        r = strdup("*");
    free(key);
    free(scope);
    return r;
}

char *agent_tool_summary(const char *name, const char *args) {
    if (!name) return strdup("(unnamed tool)");
    if (!strcmp(name, "read_file")) {
        char path[512];
        if (agent_arg_str(args, "path", path, sizeof path) == 0)
            return kl_asprintf("read_file(%s)", path);
    } else if (!strcmp(name, "list_dir")) {
        char path[512];
        if (agent_arg_str(args, "path", path, sizeof path) == 0)
            return kl_asprintf("list_dir(%s)", path);
        return strdup("list_dir(.)");
    } else if (!strcmp(name, "find_files") || !strcmp(name, "search_text")) {
        char path[512] = ".", query[256] = "";
        if (agent_arg_str(args, "path", path, sizeof path) != 0 || !path[0])
            snprintf(path, sizeof path, ".");
        agent_arg_str(args, "query", query, sizeof query);
        return kl_asprintf("%s(%s, \"%s\")", name, path, query);
    } else if (!strcmp(name, "fetch_url")) {
        char url[240];
        if (agent_arg_str(args, "url", url, sizeof url) == 0 && url[0])
            return kl_asprintf("fetch_url(%s)", url);
    } else if (!strcmp(name, "web_search")) {
        char *query = agent_arg_dup(args, "query");
        char *canon = NULL;
        if (query && agent_web_canonical_query(query, &canon) == 0 && canon) {
            char *r = kl_asprintf("web_search(\"%s\")", canon);
            free(canon);
            free(query);
            return r;
        }
        char shown[160] = "";
        if (query) {
            size_t n = strlen(query);
            if (n >= sizeof shown) n = sizeof shown - 1;
            for (size_t i = 0; i < n; i++)
                shown[i] = (query[i] == '\n' || query[i] == '\r' ||
                            query[i] == '\t') ? ' ' : query[i];
            shown[n] = 0;
        }
        free(canon);
        free(query);
        return kl_asprintf("web_search(\"%s\")", shown);
    } else if (!strcmp(name, "read_page")) {
        int tab = agent_arg_int(args, "tab", 0);
        if (tab < 1) tab = 1;
        return kl_asprintf("read_page(tab %d)", tab);
    } else if (!strcmp(name, "memory_save")) {
        char *ident = tool_mem_ident(args);
        char *r = kl_asprintf("memory_save(%s)", ident ? ident : "*");
        free(ident);
        return r;
    } else if (!strcmp(name, "memory_recall")) {
        char *query = tool_arg_trimmed_dup(args, "query");
        if (query && *query) {
            for (char *p = query; *p; p++)
                if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
            char *r = kl_asprintf("memory_recall(\"%s\")", query);
            free(query);
            return r;
        }
        free(query);
        char *scope = tool_arg_trimmed_dup(args, "scope");
        char *r;
        if (scope && *scope) r = kl_asprintf("memory_recall(scope %s)", scope);
        else r = strdup("memory_recall(all)");
        free(scope);
        return r;
    } else if (!strcmp(name, "memory_forget")) {
        if (tool_arg_bool(args, "all", 0)) {
            char *scope = tool_arg_trimmed_dup(args, "scope");
            char *r;
            if (scope && *scope)
                r = kl_asprintf("memory_forget(scope %s, all)", scope);
            else
                r = strdup("memory_forget(all)");
            free(scope);
            return r;
        }
        char *ident = tool_mem_ident(args);
        char *r = kl_asprintf("memory_forget(%s)", ident ? ident : "*");
        free(ident);
        return r;
    } else if (!strcmp(name, "session_search")) {
        char *query = tool_arg_trimmed_dup(args, "query");
        char *scope = tool_arg_trimmed_dup(args, "scope");
        char *r;
        if (query && *query) {
            for (char *p = query; *p; p++)
                if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
            char shown[100];
            snprintf(shown, sizeof shown, "%.80s%s", query,
                     strlen(query) > 80 ? "..." : "");
            if (scope && *scope && strcmp(scope, "current"))
                r = kl_asprintf("session_search(\"%s\", %s)", shown, scope);
            else
                r = kl_asprintf("session_search(\"%s\")", shown);
        } else {
            r = strdup("session_search(recent)");
        }
        free(query);
        free(scope);
        return r;
    } else if (!strcmp(name, "session_read")) {
        long long record = -1;
        if (tool_arg_ll(args, "record", &record) == 0 && record >= 0)
            return kl_asprintf("session_read(record %lld)", record);
        return strdup("session_read(range)");
    } else if (!strcmp(name, "schedule_add")) {
        char *title = tool_arg_trimmed_dup(args, "title");
        if (!title || !*title) {
            free(title);
            title = strdup("Reminder");
        }
        if (title)
            for (char *p = title; *p; p++)
                if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
        char *cron = tool_arg_trimmed_dup(args, "cron");
        if (cron && *cron) {
            char *r = kl_asprintf("schedule_add(%s, cron %s)",
                                  title ? title : "", cron);
            free(title);
            free(cron);
            return r;
        }
        free(cron);
        char *watch = tool_arg_trimmed_dup(args, "watch");
        if (watch && *watch) {
            char *r = kl_asprintf("schedule_add(%s, watch %s)",
                                  title ? title : "", watch);
            free(title);
            free(watch);
            return r;
        }
        free(watch);
        char *web = tool_arg_trimmed_dup(args, "web");
        if (web && *web) {
            char *r = kl_asprintf("schedule_add(%s, web %s)",
                                  title ? title : "", web);
            free(title);
            free(web);
            return r;
        }
        free(web);
        char *event = tool_arg_trimmed_dup(args, "event");
        if (event && *event) {
            char *r = kl_asprintf("schedule_add(%s, event %s)",
                                  title ? title : "", event);
            free(title);
            free(event);
            return r;
        }
        free(event);
        long long in = 0, at = 0, every = 0;
        int hin = tool_arg_ll(args, "in", &in);
        int hat = tool_arg_ll(args, "at", &at);
        int hev = tool_arg_ll(args, "every", &every);
        char when[64] = "?";
        if (hin == 0)
            snprintf(when, sizeof when, "in %llds", in);
        else if (hat == 0)
            snprintf(when, sizeof when, "at %lld", at);
        char *r;
        if (hev == 0 && every > 0)
            r = kl_asprintf("schedule_add(%s, %s, every %llds)",
                            title ? title : "", when, every);
        else
            r = kl_asprintf("schedule_add(%s, %s)", title ? title : "", when);
        free(title);
        return r;
    } else if (!strcmp(name, "schedule_list")) {
        long long limit = 0;
        int hl = tool_arg_ll(args, "limit", &limit);
        int hist = tool_arg_bool(args, "history", 0);
        if (hl == 0 && limit > 0 && hist)
            return kl_asprintf("schedule_list(limit %lld, history)", limit);
        if (hl == 0 && limit > 0)
            return kl_asprintf("schedule_list(limit %lld)", limit);
        if (hist) return strdup("schedule_list(history)");
        return strdup("schedule_list()");
    } else if (!strcmp(name, "schedule_cancel")) {
        long long id = 0;
        if (tool_arg_ll(args, "id", &id) == 0)
            return kl_asprintf("schedule_cancel(#%lld)", id);
        return strdup("schedule_cancel(?)");
    } else if (!strcmp(name, "queue_list")) {
        long long limit = 0;
        int hl = tool_arg_ll(args, "limit", &limit);
        char *status = tool_arg_trimmed_dup(args, "status");
        if (status)
            for (char *p = status; *p; p++)
                if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
        if (!status || !*status) {
            free(status);
            status = NULL;
        }
        char *r;
        if (hl == 0 && limit > 0 && status)
            r = kl_asprintf("queue_list(limit %lld, status %s)", limit, status);
        else if (hl == 0 && limit > 0)
            r = kl_asprintf("queue_list(limit %lld)", limit);
        else if (status)
            r = kl_asprintf("queue_list(status %s)", status);
        else
            r = strdup("queue_list()");
        free(status);
        return r;
    } else if (!strcmp(name, "queue_add")) {
        char *mode = tool_arg_trimmed_dup(args, "mode");
        if (!mode || !*mode) {
            free(mode);
            mode = strdup("agent");
        }
        char *prompt = agent_arg_dup(args, "prompt");
        if (!prompt) prompt = strdup("");
        size_t n = prompt ? strlen(prompt) : 0;
        size_t shown = n < 80 ? n : 80;
        char *clean = malloc(shown + 4);
        if (clean && mode) {
            size_t k = 0;
            for (size_t i = 0; i < shown; i++) {
                char c = prompt[i];
                if (c == '\n' || c == '\r' || c == '\t') c = ' ';
                clean[k++] = c;
            }
            if (n > shown) {
                memcpy(clean + k, "...", 3);
                k += 3;
            }
            clean[k] = 0;
            char *r = kl_asprintf("queue_add(%s, \"%s\")",
                                  mode ? mode : "agent", clean);
            free(clean);
            free(mode);
            free(prompt);
            return r;
        }
        free(clean);
        free(mode);
        free(prompt);
        return strdup("queue_add(?)");
    } else if (!strcmp(name, "queue_cancel")) {
        long long id = 0;
        if (tool_arg_ll(args, "id", &id) == 0)
            return kl_asprintf("queue_cancel(#%lld)", id);
        return strdup("queue_cancel(?)");
    } else if (!strcmp(name, "write_file")) {
        char path[512];
        char *content = agent_arg_dup(args, "content");
        size_t n = content ? strlen(content) : 0;
        free(content);
        if (agent_arg_str(args, "path", path, sizeof path) == 0)
            return kl_asprintf("write_file(%s, %zu bytes)", path, n);
    } else if (!strcmp(name, "write_doc")) {
        char path[512], format[32] = "";
        agent_arg_str(args, "format", format, sizeof format);
        if (agent_arg_str(args, "path", path, sizeof path) == 0)
            return format[0] ? kl_asprintf("write_doc(%s, %s)", path, format)
                             : kl_asprintf("write_doc(%s)", path);
    } else if (!strcmp(name, "write_report")) {
        char path[512], tpl[32] = "report";
        if (agent_arg_str(args, "template", tpl, sizeof tpl) != 0 || !tpl[0])
            snprintf(tpl, sizeof tpl, "report");
        if (agent_arg_str(args, "path", path, sizeof path) == 0)
            return kl_asprintf("write_report(%s, %s)", path, tpl);
    } else if (!strcmp(name, "run_command")) {
        char cmd[160];
        if (agent_arg_str(args, "command", cmd, sizeof cmd) == 0) {
            for (char *p = cmd; *p; p++) if (*p == '\n' || *p == '\r') *p = ' ';
            return kl_asprintf("run_command($ %s)", cmd);
        }
    } else if (!strcmp(name, "check_command")) {
        char cmd[160];
        if (agent_arg_str(args, "command", cmd, sizeof cmd) == 0) {
            for (char *p = cmd; *p; p++) if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
            return kl_asprintf("check_command(%s)", cmd);
        }
    } else if (!strcmp(name, "calculate")) {
        char *expr = tool_arg_trimmed_dup(args, "expression");
        if (expr && *expr) {
            for (char *p = expr; *p; p++)
                if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
            char shown[100];
            snprintf(shown, sizeof shown, "%.80s%s", expr, strlen(expr) > 80 ? "..." : "");
            free(expr);
            return kl_asprintf("calculate(%s)", shown);
        }
        free(expr);
    } else if (!strcmp(name, "clipboard_write")) {
        char *text = agent_arg_dup(args, "text");
        size_t n = text ? strlen(text) : 0;
        free(text);
        return kl_asprintf("clipboard_write(%zu bytes)", n);
    } else if (!strcmp(name, "type_text")) {
        char *text = agent_arg_dup(args, "text");
        size_t n = text ? strlen(text) : 0;
        free(text);
        return kl_asprintf("type_text(%zu chars)", n);
    } else if (!strcmp(name, "open")) {
        char target[160];
        if (agent_arg_str(args, "target", target, sizeof target) == 0) {
            for (char *p = target; *p; p++) if (*p == '\n' || *p == '\r') *p = ' ';
            return kl_asprintf("open(%s)", target);
        }
    } else if (!strcmp(name, "volume")) {
        char action[32] = "get";
        if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
            snprintf(action, sizeof action, "get");
        if (!strcmp(action, "set"))
            return kl_asprintf("volume(set %d%%)", agent_arg_int(args, "percent", -1));
        if (!strcmp(action, "up") || !strcmp(action, "down"))
            return kl_asprintf("volume(%s %d%%)", action,
                               agent_arg_int(args, "step", 5));
        return kl_asprintf("volume(%s)", action);
    } else if (!strcmp(name, "player")) {
        char action[32] = "status";
        if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
            snprintf(action, sizeof action, "status");
        return kl_asprintf("player(%s)", action);
    } else if (!strcmp(name, "system_info")) {
        return strdup("system_info()");
    } else if (!strcmp(name, "list_processes")) {
        int limit = agent_arg_int(args, "limit", 10);
        if (limit <= 0) limit = 10;
        if (limit > 100) limit = 100;
        return kl_asprintf("list_processes(%d)", limit);
    } else if (!strcmp(name, "kill_process")) {
        int pid = agent_arg_int(args, "pid", -1);
        char sig[16] = "term";
        if (agent_arg_str(args, "signal", sig, sizeof sig) != 0 || !sig[0])
            snprintf(sig, sizeof sig, "term");
        return kl_asprintf("kill_process(%d, %s)", pid, sig);
    } else if (!strcmp(name, "window")) {
        char action[32] = "list", match[128] = "";
        if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
            snprintf(action, sizeof action, "list");
        agent_arg_str(args, "match", match, sizeof match);
        for (char *p = match; *p; p++) if (*p == '\n' || *p == '\r') *p = ' ';
        if (!strcmp(action, "focus") || !strcmp(action, "close")) {
            if (match[0]) return kl_asprintf("window(%s, %s)", action, match);
        }
        return kl_asprintf("window(%s)", action);
    } else if (!strcmp(name, "brightness")) {
        char action[32] = "get";
        if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
            snprintf(action, sizeof action, "get");
        if (!strcmp(action, "set"))
            return kl_asprintf("brightness(set %d%%)", agent_arg_int(args, "percent", -1));
        if (!strcmp(action, "up") || !strcmp(action, "down"))
            return kl_asprintf("brightness(%s %d%%)", action,
                               agent_arg_int(args, "step", 5));
        return kl_asprintf("brightness(%s)", action);
    } else if (!strcmp(name, "notify")) {
        char title[96] = "Kepler";
        if (agent_arg_str(args, "title", title, sizeof title) != 0 || !title[0])
            snprintf(title, sizeof title, "Kepler");
        char *body = agent_arg_dup(args, "body");
        size_t n = body ? strlen(body) : 0;
        free(body);
        return kl_asprintf("notify(%s, %zu chars)", title, n);
    } else if (!strcmp(name, "press_key")) {
        char key[96];
        if (agent_arg_str(args, "key", key, sizeof key) == 0)
            return kl_asprintf("press_key(%s)", key);
    } else if (!strcmp(name, "mouse")) {
        char action[32] = "click", button[32] = "left";
        agent_arg_str(args, "action", action, sizeof action);
        agent_arg_str(args, "button", button, sizeof button);
        int x = agent_arg_int(args, "x", 0), y = agent_arg_int(args, "y", 0);
        int amount = agent_arg_int(args, "amount", 0);
        if (!strcmp(action, "scroll"))
            return kl_asprintf("mouse(scroll %d)", amount ? amount : -3);
        return kl_asprintf("mouse(%s x=%d y=%d %s)", action, x, y, button);
    }
    return strdup(name);
}

// Canonical resource string used by the permission policy: the expanded
// path for file tools, the command line for run_command, and the URL/path
// for screenshot. Caller frees.
char *agent_tool_resource(const char *name, const char *args) {
    if (!name) return strdup("");
    if (!strcmp(name, "memory_save")) return tool_mem_ident(args);
    if (!strcmp(name, "memory_recall")) {
        char *query = tool_arg_trimmed_dup(args, "query");
        if (query && *query) return query;
        free(query);
        char *scope = tool_arg_trimmed_dup(args, "scope");
        if (scope && *scope) {
            char *r = kl_asprintf("scope:%s", scope);
            free(scope);
            return r;
        }
        free(scope);
        return strdup("*");
    }
    if (!strcmp(name, "memory_forget")) {
        if (tool_arg_bool(args, "all", 0)) {
            char *scope = tool_arg_trimmed_dup(args, "scope");
            if (scope && *scope) {
                char *r = kl_asprintf("scope:%s", scope);
                free(scope);
                return r;
            }
            free(scope);
            return strdup("*");
        }
        return tool_mem_ident(args);
    }
    if (!strcmp(name, "calculate")) {
        char *expr = tool_arg_trimmed_dup(args, "expression");
        return expr ? expr : strdup("");
    }
    if (!strcmp(name, "schedule_add")) {
        char *title = tool_arg_trimmed_dup(args, "title");
        if (!title || !*title) {
            free(title);
            title = strdup("Reminder");
        }
        if (title)
            for (char *p = title; *p; p++)
                if (*p == '\n' || *p == '\r' || *p == '\t') *p = ' ';
        return title ? title : strdup("");
    }
    if (!strcmp(name, "schedule_list")) return strdup("schedule");
    if (!strcmp(name, "schedule_cancel")) {
        long long id = 0;
        if (tool_arg_ll(args, "id", &id) == 0)
            return kl_asprintf("id:%lld", id);
        return strdup("");
    }
    if (!strcmp(name, "queue_list") || !strcmp(name, "queue_add"))
        return strdup("queue");
    if (!strcmp(name, "queue_cancel")) {
        long long id = 0;
        if (tool_arg_ll(args, "id", &id) == 0)
            return kl_asprintf("id:%lld", id);
        return strdup("");
    }
    char raw[1024];
    if (!strcmp(name, "read_file") || !strcmp(name, "write_file") ||
        !strcmp(name, "write_doc") || !strcmp(name, "write_report") ||
        !strcmp(name, "view_image")) {
        if (agent_arg_str(args, "path", raw, sizeof raw) == 0 && raw[0]) {
            char path[PATH_MAX];
            if (agent_tool_expand_path(raw, path, sizeof path) == 0)
                return strdup(path);
            return strdup(raw);
        }
        return strdup("");
    }
    if (!strcmp(name, "list_dir") || !strcmp(name, "find_files") ||
        !strcmp(name, "search_text")) {
        if (agent_arg_str(args, "path", raw, sizeof raw) == 0 && raw[0]) {
            char path[PATH_MAX];
            if (agent_tool_expand_path(raw, path, sizeof path) == 0)
                return strdup(path);
            return strdup(raw);
        }
        char cwd[PATH_MAX];
        if (getcwd(cwd, sizeof cwd)) return strdup(cwd);
        return strdup(".");
    }
    if (!strcmp(name, "fetch_url")) {
        char *url = agent_arg_dup(args, "url");
        if (!url) return strdup("");
        char *norm = NULL;
        if (agent_web_canonical_url(url, &norm) == 0) {
            free(url);
            return norm;
        }
        return url;
    }
    if (!strcmp(name, "web_search")) {
        char *query = agent_arg_dup(args, "query");
        if (!query) return strdup("");
        char *norm = NULL;
        if (agent_web_canonical_query(query, &norm) == 0) {
            free(query);
            return norm;
        }
        return query;
    }
    if (!strcmp(name, "read_page")) {
        int tab = agent_arg_int(args, "tab", 0);
        if (tab < 1) tab = 1;
        return kl_asprintf("tab:%d", tab);
    }
    if (!strcmp(name, "run_command")) {
        char *cmd = agent_arg_dup(args, "command");
        return cmd ? cmd : strdup("");
    }
    if (!strcmp(name, "check_command")) {
        char *cmd = agent_arg_dup(args, "command");
        if (!cmd) return strdup("");
        char *p = cmd;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        size_t n = strlen(p);
        while (n && (p[n - 1] == ' ' || p[n - 1] == '\t' ||
                     p[n - 1] == '\r' || p[n - 1] == '\n'))
            p[--n] = 0;
        for (char *q = p; *q; q++)
            if (*q == '\n' || *q == '\r' || *q == '\t') *q = ' ';
        char *r = strdup(p);
        free(cmd);
        return r ? r : strdup("");
    }
    if (!strcmp(name, "screenshot")) {
        char *url = agent_arg_dup(args, "url");
        if (url && *url) return url;
        free(url);
        char target[32] = "";
        agent_arg_str(args, "target", target, sizeof target);
        int active = !strcmp(target, "active") || !strcmp(target, "window");
        if (agent_arg_str(args, "path", raw, sizeof raw) == 0 && raw[0]) {
            char path[PATH_MAX];
            if (agent_tool_expand_path(raw, path, sizeof path) == 0)
                return strdup(path);
            return strdup(raw);
        }
        return strdup(active ? "active" : "desktop");
    }
    if (!strcmp(name, "open")) {
        char *target = agent_arg_dup(args, "target");
        if (!target || !*target) { free(target); return strdup(""); }
        if (strstr(target, "://") || !strncmp(target, "mailto:", 7)) return target;
        char path[PATH_MAX];
        if (agent_tool_expand_path(target, path, sizeof path) == 0) {
            free(target);
            return strdup(path);
        }
        return target;
    }
    if (!strcmp(name, "volume")) {
        char action[32] = "get";
        if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
            snprintf(action, sizeof action, "get");
        return strdup(action);
    }
    if (!strcmp(name, "player")) {
        char action[32] = "status";
        if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
            snprintf(action, sizeof action, "status");
        return strdup(action);
    }
    if (!strcmp(name, "brightness")) {
        char action[32] = "get";
        if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
            snprintf(action, sizeof action, "get");
        return strdup(action);
    }
    if (!strcmp(name, "notify")) {
        char *body = agent_arg_dup(args, "body");
        return body ? body : strdup("");
    }
    if (!strcmp(name, "window")) {
        char action[32] = "list";
        if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
            snprintf(action, sizeof action, "list");
        if (!strcmp(action, "focus") || !strcmp(action, "close")) {
            char *match = agent_arg_dup(args, "match");
            if (match && *match) {
                char *r = kl_asprintf("%s:%s", action, match);
                free(match);
                return r;
            }
            free(match);
        }
        return strdup(action);
    }
    if (!strcmp(name, "system_info")) return strdup("system_info");
    if (!strcmp(name, "list_processes")) return strdup("processes");
    if (!strcmp(name, "kill_process")) {
        int pid = agent_arg_int(args, "pid", -1);
        return kl_asprintf("%d", pid);
    }
    if (!strcmp(name, "active_window")) return strdup("active_window");
    if (!strcmp(name, "clipboard_read")) return strdup("clipboard");
    if (!strcmp(name, "clipboard_write") || !strcmp(name, "type_text")) {
        char *text = agent_arg_dup(args, "text");
        return text ? text : strdup("");
    }
    if (!strcmp(name, "press_key")) {
        char key[96];
        if (agent_arg_str(args, "key", key, sizeof key) == 0)
            return strdup(key);
        return strdup("");
    }
    if (!strcmp(name, "mouse")) {
        char action[32] = "click";
        agent_arg_str(args, "action", action, sizeof action);
        int x = agent_arg_int(args, "x", 0), y = agent_arg_int(args, "y", 0);
        int amount = agent_arg_int(args, "amount", 0);
        if (!strcmp(action, "scroll"))
            return kl_asprintf("scroll %d", amount ? amount : -3);
        return kl_asprintf("%s %d,%d", action, x, y);
    }
    return strdup(args ? args : "");
}

// ---- read_file / list_dir --------------------------------------------------

typedef KlBuf Buf;

#define READ_PDF_MAX_BYTES (64u * 1024u * 1024u)

static int format_extracted_lines(const char *path, const char *txt, size_t len,
                                  int off, int lim, char **out) {
    KlBuf b = {0};
    size_t pos = 0;
    int lineno = 0, kept = 0, truncated = 0;
    while (pos < len) {
        lineno++;
        size_t start = pos;
        while (pos < len && txt[pos] != '\n') pos++;
        size_t end = pos;
        if (pos < len && txt[pos] == '\n') pos++;
        if (lineno < off) continue;
        if (kept >= lim || b.n >= READ_MAX_BYTES) { truncated = 1; break; }
        char num[32];
        int nn = snprintf(num, sizeof num, "%6d\t", lineno);
        if (kl_buf_add(&b, num, (size_t)nn) ||
            kl_buf_add(&b, txt + start, end - start) || kl_buf_c(&b, '\n')) {
            free(b.p);
            *out = strdup("ERROR: out of memory reading extracted text.");
            return -1;
        }
        kept++;
    }
    if (kept == 0) {
        if (lineno == 0)
            *out = kl_asprintf("(%s is empty)", path);
        else
            *out = kl_asprintf("(offset %d is past the end of %s, %d lines)",
                               off, path, lineno);
        free(b.p);
        return 0;
    }
    if (truncated && kl_buf_s(&b, "\n[truncated: use offset/limit to read further]\n")) {
        free(b.p);
        *out = strdup("ERROR: out of memory reading extracted text.");
        return -1;
    }
    *out = b.p ? b.p : strdup("(empty)");
    return 0;
}

static int tool_read_file(const char *args, char **out) {
    char path[PATH_MAX], raw[PATH_MAX];
    if (agent_arg_str(args, "path", raw, sizeof raw) || !raw[0]) {
        *out = strdup("ERROR: read_file needs a non-empty \"path\".");
        return -1;
    }
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = kl_asprintf("ERROR: path too long: %s", raw);
        return -1;
    }
    int off = agent_arg_int(args, "offset", 1);
    int lim = agent_arg_int(args, "limit", 400);
    if (off < 1) off = 1;
    if (lim < 1) lim = 400;
    if (lim > READ_MAX_LINES) lim = READ_MAX_LINES;

    FILE *f = fopen(path, "rb");
    if (!f) {
        *out = kl_asprintf("ERROR: cannot open %s: %s", path, strerror(errno));
        return -1;
    }
    unsigned char head[1024];
    size_t hlen = fread(head, 1, sizeof head, f);
    int is_pdf = 0;
    for (size_t i = 0; i + 5 <= hlen; i++)
        if (!memcmp(head + i, "%PDF-", 5)) { is_pdf = 1; break; }
    if (is_pdf) {
        rewind(f);
        clearerr(f);
        KlBuf pdfbytes = {0};
        char chunk[65536];
        size_t nr;
        while ((nr = fread(chunk, 1, sizeof chunk, f)) > 0) {
            if (pdfbytes.n + nr > READ_PDF_MAX_BYTES) {
                kl_buf_free(&pdfbytes);
                fclose(f);
                *out = kl_asprintf("ERROR: %s: PDF is too large to read (limit %u MiB).",
                                   path, READ_PDF_MAX_BYTES / (1024u * 1024u));
                return -1;
            }
            if (kl_buf_add(&pdfbytes, chunk, nr)) {
                kl_buf_free(&pdfbytes);
                fclose(f);
                *out = strdup("ERROR: out of memory reading PDF.");
                return -1;
            }
        }
        int rerr = ferror(f);
        fclose(f);
        if (rerr) {
            kl_buf_free(&pdfbytes);
            *out = kl_asprintf("ERROR: cannot read %s: %s", path, strerror(errno));
            return -1;
        }
        char *text = NULL, *perr = NULL;
        int prc = agent_pdf_extract((const unsigned char *)(pdfbytes.p ? pdfbytes.p : ""),
                                    pdfbytes.n, &text, &perr);
        kl_buf_free(&pdfbytes);
        if (prc) {
            free(text);
            *out = perr ? perr : strdup("ERROR: cannot extract text from PDF.");
            return -1;
        }
        int frc = format_extracted_lines(path, text ? text : "", text ? strlen(text) : 0,
                                         off, lim, out);
        free(text);
        return frc;
    }
    rewind(f);
    clearerr(f);
    Buf b = {0};
    char *line = NULL;
    size_t lcap = 0;
    ssize_t lr;
    int lineno = 0, kept = 0;
    while ((lr = getline(&line, &lcap, f)) >= 0) {
        lineno++;
        if (memchr(line, 0, (size_t)lr)) {
            free(line); free(b.p); fclose(f);
            *out = kl_asprintf("ERROR: %s looks like a binary file (NUL byte at line %d).", path, lineno);
            return -1;
        }
        if (lineno < off) continue;
        if (kept >= lim || b.n >= READ_MAX_BYTES) break;
        char num[32];
        int nn = snprintf(num, sizeof num, "%6d\t", lineno);
        if (kl_buf_add(&b, num, (size_t)nn)) { free(line); free(b.p); fclose(f); return -1; }
        if (kl_buf_add(&b, line, (size_t)lr)) { free(line); free(b.p); fclose(f); return -1; }
        if (lr == 0 || line[lr - 1] != '\n') {
            if (kl_buf_s(&b, "\n")) { free(line); free(b.p); fclose(f); return -1; }
        }
        kept++;
    }
    int hit_eof = feof(f);
    free(line);
    fclose(f);

    if (kept == 0) {
        if (lineno == 0) {
            *out = kl_asprintf("(%s is empty)", path);
        } else {
            *out = kl_asprintf("(offset %d is past the end of %s, %d lines)", off, path, lineno);
        }
        free(b.p);
        return 0;
    }
    if (!hit_eof) {
        if (kl_buf_s(&b, "\n[truncated: use offset/limit to read further]\n")) {
            free(b.p);
            return -1;
        }
    }
    *out = b.p ? b.p : strdup("(empty)");
    return 0;
}

static int name_cmp(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static int tool_list_dir(const char *args, char **out) {
    char raw[PATH_MAX] = ".", path[PATH_MAX];
    agent_arg_str(args, "path", raw, sizeof raw);
    if (!raw[0]) snprintf(raw, sizeof raw, ".");
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = kl_asprintf("ERROR: path too long: %s", raw);
        return -1;
    }

    DIR *d = opendir(path);
    if (!d) {
        *out = kl_asprintf("ERROR: cannot open directory %s: %s", path, strerror(errno));
        return -1;
    }
    char **names = NULL;
    int n = 0, cap = 0, more = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        if (n == cap) {
            int c = cap ? cap * 2 : 32;
            char **p = realloc(names, sizeof(char *) * (size_t)c);
            if (!p) break;
            names = p;
            cap = c;
        }
        if (n >= LIST_MAX_ENTRIES) { more = 1; break; }
        names[n] = strdup(de->d_name);
        if (names[n]) n++;
    }
    closedir(d);
    if (n > 1) qsort(names, (size_t)n, sizeof(char *), name_cmp);

    Buf b = {0};
    for (int i = 0; i < n && b.n < LIST_MAX_BYTES; i++) {
        char full[2048];
        snprintf(full, sizeof full, "%s/%s", path, names[i]);
        struct stat st;
        int isdir = stat(full, &st) == 0 && S_ISDIR(st.st_mode);
        if (kl_buf_s(&b, isdir ? "d " : "f ")) break;
        if (kl_buf_s(&b, names[i])) break;
        if (kl_buf_s(&b, isdir ? "/\n" : "\n")) break;
    }
    for (int i = 0; i < n; i++) free(names[i]);
    free(names);
    if (!b.p) { *out = strdup("ERROR: out of memory"); return -1; }
    if (b.n == 0) {
        free(b.p);
        *out = kl_asprintf("(%s is empty)", path);
        return 0;
    }
    if (more || b.n >= LIST_MAX_BYTES) {
        if (kl_buf_s(&b, "[truncated]\n")) { free(b.p); return -1; }
    }
    *out = b.p;
    return 0;
}

// ---- write_file ------------------------------------------------------------

static int has_image_ext(const char *p);

static int tool_find_files(const char *args, char **out) {
    char raw[PATH_MAX] = ".", path[PATH_MAX], query[512];
    if (agent_arg_str(args, "path", raw, sizeof raw) != 0 || !raw[0])
        snprintf(raw, sizeof raw, ".");
    if (agent_arg_str(args, "query", query, sizeof query) != 0 || !query[0]) {
        *out = strdup("ERROR: find_files needs a non-empty \"query\".");
        return -1;
    }
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = kl_asprintf("ERROR: path too long: %s", raw);
        return -1;
    }
    int lim = agent_arg_int(args, "limit", 20);
    if (agent_find_files(path, query, lim, out) != 0) {
        if (!*out) *out = strdup("ERROR: find_files failed.");
        return -1;
    }
    return 0;
}

static int tool_search_text(const char *args, char **out) {
    char raw[PATH_MAX] = ".", path[PATH_MAX], query[512];
    if (agent_arg_str(args, "path", raw, sizeof raw) != 0 || !raw[0])
        snprintf(raw, sizeof raw, ".");
    if (agent_arg_str(args, "query", query, sizeof query) != 0 || !query[0]) {
        *out = strdup("ERROR: search_text needs a non-empty \"query\".");
        return -1;
    }
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = kl_asprintf("ERROR: path too long: %s", raw);
        return -1;
    }
    int lim = agent_arg_int(args, "limit", 20);
    if (agent_search_text(path, query, lim, out) != 0) {
        if (!*out) *out = strdup("ERROR: search_text failed.");
        return -1;
    }
    return 0;
}

// Parse an optional JSON boolean (true/false, 1/0, yes/no, on/off).
static int tool_arg_bool(const char *args, const char *key, int def) {
    char *v = agent_arg_dup(args, key);
    if (!v) return def;
    int r = def;
    if (!strcasecmp(v, "true") || !strcmp(v, "1") ||
        !strcasecmp(v, "yes") || !strcasecmp(v, "on"))
        r = 1;
    else if (!strcasecmp(v, "false") || !strcmp(v, "0") ||
             !strcasecmp(v, "no") || !strcasecmp(v, "off"))
        r = 0;
    free(v);
    return r;
}

static int tool_fetch_url(const char *args, char **out) {
    char *url = agent_arg_dup(args, "url");
    if (!url || !url[0]) {
        free(url);
        *out = strdup("ERROR: fetch_url needs a non-empty \"url\".");
        return -1;
    }
    int max_chars = agent_arg_int(args, "max_chars", 8000);
    int offline = tool_arg_bool(args, "offline", 0);
    int rc = agent_web_fetch(url, max_chars, offline, out);
    free(url);
    if (rc != 0) {
        if (!*out) *out = strdup("ERROR: fetch_url failed.");
        return -1;
    }
    return 0;
}

static int tool_web_search(const char *args, char **out) {
    char *query = agent_arg_dup(args, "query");
    if (!query || !query[0]) {
        free(query);
        *out = strdup("ERROR: web_search needs a non-empty \"query\".");
        return -1;
    }
    int limit = agent_arg_int(args, "limit", 5);
    int offline = tool_arg_bool(args, "offline", 0);
    int rc = agent_web_search(query, limit, offline, out);
    free(query);
    if (rc != 0) {
        if (!*out) *out = strdup("ERROR: web_search failed.");
        return -1;
    }
    return 0;
}

static int tool_read_page(const char *args, char **out) {
    int tab = agent_arg_int(args, "tab", 0);
    int max_chars = agent_arg_int(args, "max_chars", 8000);
    int max_links = agent_arg_int(args, "max_links", 20);
    int rc = agent_browser_read_page(tab, max_chars, max_links, out);
    if (rc != 0) {
        if (!*out) *out = strdup("ERROR: read_page failed.");
        return -1;
    }
    return 0;
}

static int tool_write_file(const char *args, char **out) {
    char raw[PATH_MAX], path[PATH_MAX];
    if (agent_arg_str(args, "path", raw, sizeof raw) || !raw[0]) {
        *out = strdup("ERROR: write_file needs a non-empty \"path\".");
        return -1;
    }
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = kl_asprintf("ERROR: path too long: %s", raw);
        return -1;
    }
    {
        struct stat st;
        if (stat(path, &st) == 0 && S_ISREG(st.st_mode) && has_image_ext(path)) {
            *out = kl_asprintf("ERROR: refusing to overwrite existing image %s; "
                             "choose a new path (for example a .txt file on the "
                             "Desktop) unless the user explicitly asked to edit it.", path);
            return -1;
        }
    }
    char *content = agent_arg_dup(args, "content");
    if (!content) {
        *out = strdup("ERROR: write_file needs \"content\" (may be an empty string).");
        return -1;
    }
    size_t n = strlen(content);
    if (n > WRITE_MAX_BYTES) {
        free(content);
        *out = kl_asprintf("ERROR: refusing to write %zu bytes (limit %d).", n, WRITE_MAX_BYTES);
        return -1;
    }
    FILE *f = fopen(path, "wb");
    if (!f) {
        free(content);
        *out = kl_asprintf("ERROR: cannot write %s: %s", path, strerror(errno));
        return -1;
    }
    size_t wr = fwrite(content, 1, n, f);
    int bad = wr != n || fclose(f) != 0;
    free(content);
    if (bad) {
        *out = kl_asprintf("ERROR: short write to %s", path);
        return -1;
    }
    *out = kl_asprintf("wrote %zu bytes to %s", n, path);
    return 0;
}

static int tool_write_doc(const char *args, char **out) {
    char raw[PATH_MAX], path[PATH_MAX], format[32] = "";
    if (agent_arg_str(args, "path", raw, sizeof raw) || !raw[0]) {
        *out = strdup("ERROR: write_doc needs a non-empty \"path\".");
        return -1;
    }
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = kl_asprintf("ERROR: path too long: %s", raw);
        return -1;
    }
    agent_arg_str(args, "format", format, sizeof format);
    char *title = agent_arg_dup(args, "title");
    char *content = agent_arg_dup(args, "content");
    if (!content) {
        free(title);
        *out = strdup("ERROR: write_doc needs \"content\" (may be an empty string).");
        return -1;
    }
    char *err = NULL;
    int rc = agent_doc_write(path, format[0] ? format : NULL, title, content, out, &err);
    free(title);
    free(content);
    if (rc != 0) {
        *out = err ? err : strdup("ERROR: write_doc failed.");
        return -1;
    }
    free(err);
    return 0;
}

// Return the raw JSON value for `key` (used to pass the `sources` array to
// the report builder). Caller frees; NULL when missing or unparsable.
static char *tool_arg_raw(const char *args, const char *key) {
    const char *v = find_key(args, key);
    if (!v) return NULL;
    const char *end = NULL;
    if (kl_json_skip(v, v + strlen(v), &end, 0) || end <= v) return NULL;
    while (v < end && (*v == ' ' || *v == '\t' || *v == '\n' || *v == '\r')) v++;
    while (end > v && (end[-1] == ' ' || end[-1] == '\t' ||
                       end[-1] == '\n' || end[-1] == '\r')) end--;
    return strndup(v, (size_t)(end - v));
}

static int tool_write_report(const char *args, char **out) {
    char raw[PATH_MAX], path[PATH_MAX], format[32] = "", tpl[32] = "";
    if (agent_arg_str(args, "path", raw, sizeof raw) || !raw[0]) {
        *out = strdup("ERROR: write_report needs a non-empty \"path\".");
        return -1;
    }
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = kl_asprintf("ERROR: path too long: %s", raw);
        return -1;
    }
    agent_arg_str(args, "format", format, sizeof format);
    agent_arg_str(args, "template", tpl, sizeof tpl);
    AgentReportSpec spec = {0};
    const char *sraw = find_key(args, "sources");
    char *sources = sraw ? tool_arg_raw(args, "sources") : NULL;
    if (sraw && !sources) {
        *out = strdup("ERROR: write_report: \"sources\" is not valid JSON.");
        return -1;
    }
    spec.path = path;
    spec.format = format[0] ? format : NULL;
    spec.template_name = tpl[0] ? tpl : NULL;
    char *title = agent_arg_dup(args, "title");
    char *subtitle = agent_arg_dup(args, "subtitle");
    char *summary = agent_arg_dup(args, "summary");
    char *content = agent_arg_dup(args, "content");
    char *author = agent_arg_dup(args, "author");
    char *date = agent_arg_dup(args, "date");
    char *to = agent_arg_dup(args, "to");
    char *lang = agent_arg_dup(args, "lang");
    spec.title = title;
    spec.subtitle = subtitle;
    spec.summary = summary;
    spec.content = content;
    spec.author = author;
    spec.date = date;
    spec.to = to;
    spec.lang = lang;
    spec.sources_json = sources;
    char *err = NULL;
    int rc = agent_report_write(&spec, out, &err);
    free(title);
    free(subtitle);
    free(summary);
    free(content);
    free(author);
    free(date);
    free(to);
    free(lang);
    free(sources);
    if (rc != 0) {
        if (err) *out = err;
        else if (!*out) *out = strdup("ERROR: write_report failed.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_memory_save(const char *args, char **out) {
    char *key = agent_arg_dup(args, "key");
    char *content = agent_arg_dup(args, "content");
    char *scope = agent_arg_dup(args, "scope");
    char *tags = agent_arg_dup(args, "tags");
    int ttl = agent_arg_int(args, "ttl", 0);
    char *err = NULL;
    int rc = agent_memory_save(key, content, scope, tags, ttl, out, &err);
    free(key);
    free(content);
    free(scope);
    free(tags);
    if (rc != 0) {
        if (err) *out = err;
        else if (!*out) *out = strdup("ERROR: memory_save failed.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_memory_recall(const char *args, char **out) {
    char *query = agent_arg_dup(args, "query");
    char *scope = agent_arg_dup(args, "scope");
    char *tag = agent_arg_dup(args, "tag");
    int limit = agent_arg_int(args, "limit", 10);
    int history = tool_arg_bool(args, "history", 0);
    char *err = NULL;
    int rc = agent_memory_recall(query, scope, tag, limit, history, out, &err);
    free(query);
    free(scope);
    free(tag);
    if (rc != 0) {
        if (err) *out = err;
        else if (!*out) *out = strdup("ERROR: memory_recall failed.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_memory_forget(const char *args, char **out) {
    char *key = agent_arg_dup(args, "key");
    char *scope = agent_arg_dup(args, "scope");
    int all = tool_arg_bool(args, "all", 0);
    char *err = NULL;
    int rc = agent_memory_forget(key, scope, all, out, &err);
    free(key);
    free(scope);
    if (rc != 0) {
        if (err) *out = err;
        else if (!*out) *out = strdup("ERROR: memory_forget failed.");
        return -1;
    }
    free(err);
    return 0;
}

static void session_fmt_time(long long ts, char *out, size_t cap) {
    if (ts <= 0) {
        snprintf(out, cap, "unknown");
        return;
    }
    time_t t = (time_t)ts;
    struct tm tm;
    if (!gmtime_r(&t, &tm) ||
        strftime(out, cap, "%Y-%m-%dT%H:%M:%SZ", &tm) == 0)
        snprintf(out, cap, "unknown");
}

static int tool_session_search(const char *args, char **out) {
    char *query = agent_arg_dup(args, "query");
    char *scope = tool_arg_trimmed_dup(args, "scope");
    char *session = tool_arg_trimmed_dup(args, "session");
    char *role = tool_arg_trimmed_dup(args, "role");
    if (scope && !*scope) { free(scope); scope = NULL; }
    if (session && !*session) { free(session); session = NULL; }
    if (role && !*role) { free(role); role = NULL; }

    long long since = 0, until = 0, limit = 10, snippet = 160;
    int hs = tool_arg_ll(args, "since", &since);
    int hu = tool_arg_ll(args, "until", &until);
    int hl = tool_arg_ll(args, "limit", &limit);
    int hsc = tool_arg_ll(args, "snippet_chars", &snippet);
    int rc = -1;
    if (hs == -1 || (hs == 0 && since < 0)) {
        *out = strdup("ERROR: session_search \"since\" must be a non-negative "
                      "integer Unix timestamp.");
        goto done;
    }
    if (hu == -1 || (hu == 0 && until < 0)) {
        *out = strdup("ERROR: session_search \"until\" must be a non-negative "
                      "integer Unix timestamp.");
        goto done;
    }
    if (hl == -1 || (hl == 0 && (limit < 1 || limit > SESSION_SEARCH_MAX_LIMIT))) {
        *out = strdup("ERROR: session_search \"limit\" must be between 1 and "
                      "100.");
        goto done;
    }
    if (hsc == -1 || (hsc == 0 && (snippet < 20 || snippet > 500))) {
        *out = strdup("ERROR: session_search \"snippet_chars\" must be "
                      "between 20 and 500.");
        goto done;
    }

    char *current = journal_path_dup();
    SessionSearchQuery q;
    memset(&q, 0, sizeof q);
    q.query = query ? query : "";
    q.session = session;
    q.role = role;
    q.scope = scope;
    q.current = current;
    q.since = hs == 0 ? since : 0;
    q.until = hu == 0 ? until : 0;
    q.limit = hl == 0 ? (int)limit : SESSION_SEARCH_DEFAULT_LIMIT;
    q.snippet_chars = hsc == 0 ? (int)snippet : 160;

    char *err = NULL;
    SessionSearchHit *hits = NULL;
    int nhits = 0;
    if (session_search_run(&q, &hits, &nhits, &err) != 0) {
        *out = err ? err : strdup("ERROR: session_search failed.");
        free(err);
        free(current);
        goto done;
    }
    free(current);
    if (nhits == 0) {
        *out = strdup("(no matching session records)");
        session_search_hits_free(hits, nhits);
        rc = *out ? 0 : -1;
        goto done;
    }

    KlBuf b = {0};
    int bad = 0;
    for (int i = 0; i < nhits; i++) {
        char tb[40];
        session_fmt_time(hits[i].ts, tb, sizeof tb);
        if (i > 0) bad |= kl_buf_c(&b, '\n');
        bad |= kl_buf_addf(&b,
                           "%d. session=%s record=%d role=%s time=%s ts=%lld "
                           "score=%.3f\n   %s\n",
                           i + 1,
                           hits[i].session_id ? hits[i].session_id : "",
                           hits[i].record,
                           hits[i].role ? hits[i].role : "",
                           tb, hits[i].ts, hits[i].score,
                           hits[i].snippet ? hits[i].snippet : "");
    }
    session_search_hits_free(hits, nhits);
    if (bad) {
        kl_buf_free(&b);
        *out = strdup("ERROR: out of memory.");
        goto done;
    }
    *out = b.p ? b.p : strdup("");
    rc = *out ? 0 : -1;

done:
    free(query);
    free(scope);
    free(session);
    free(role);
    return rc;
}

static int tool_session_read(const char *args, char **out) {
    char *session = tool_arg_trimmed_dup(args, "session");
    if (session && !*session) { free(session); session = NULL; }

    long long record = -1, offset = 0, limit = 20;
    int hr = tool_arg_ll(args, "record", &record);
    int ho = tool_arg_ll(args, "offset", &offset);
    int hl = tool_arg_ll(args, "limit", &limit);
    int rc = -1;
    if (hr == -1 || (hr == 0 && (record < 0 || record > INT_MAX))) {
        *out = strdup("ERROR: session_read \"record\" must be a non-negative "
                      "integer record number.");
        goto done;
    }
    if (ho == -1 || (ho == 0 && (offset < 0 || offset > INT_MAX))) {
        *out = strdup("ERROR: session_read \"offset\" must be a non-negative "
                      "integer.");
        goto done;
    }
    if (hl == -1 || (hl == 0 && (limit < 1 || limit > SESSION_READ_MAX_LIMIT))) {
        *out = strdup("ERROR: session_read \"limit\" must be between 1 and "
                      "100.");
        goto done;
    }

    char *current = journal_path_dup();
    char *err = NULL;
    SessionRecord *recs = NULL;
    int n = 0, total = 0;
    int want_record = hr == 0 ? (int)record : -1;
    int want_offset = ho == 0 ? (int)offset : 0;
    int want_limit = hl == 0 ? (int)limit : SESSION_READ_DEFAULT_LIMIT;
    if (session_read_records(session, current, NULL, want_record,
                             want_offset, want_limit, &recs, &n, &total,
                             &err) != 0) {
        *out = err ? err : strdup("ERROR: session_read failed.");
        free(err);
        free(current);
        goto done;
    }
    free(current);
    if (n == 0) {
        if (want_record >= 0)
            *out = kl_asprintf("No record %d; session has %d records.",
                               want_record, total);
        else
            *out = kl_asprintf("No records in that range; session has %d "
                               "records.", total);
        session_read_records_free(recs, n);
        rc = *out ? 0 : -1;
        goto done;
    }

    KlBuf b = {0};
    int bad = kl_buf_addf(&b, "session=%s records=%d total=%d\n",
                          session ? session : "current", n, total);
    for (int i = 0; i < n && !bad; i++) {
        char tb[40];
        session_fmt_time(recs[i].ts, tb, sizeof tb);
        bad |= kl_buf_addf(&b, "\n--- record=%d role=%s time=%s ts=%lld ---\n"
                               "%s\n",
                           recs[i].record,
                           recs[i].role ? recs[i].role : "",
                           tb, recs[i].ts,
                           recs[i].text ? recs[i].text : "");
    }
    session_read_records_free(recs, n);
    if (bad) {
        kl_buf_free(&b);
        *out = strdup("ERROR: out of memory.");
        goto done;
    }
    *out = b.p ? b.p : strdup("");
    rc = *out ? 0 : -1;

done:
    free(session);
    return rc;
}

static int tool_schedule_add(const char *args, char **out) {
    char *message = agent_arg_dup(args, "message");
    char *title = agent_arg_dup(args, "title");
    char *cron = tool_arg_trimmed_dup(args, "cron");
    char *watch = tool_arg_trimmed_dup(args, "watch");
    char *web = tool_arg_trimmed_dup(args, "web");
    char *event = tool_arg_trimmed_dup(args, "event");
    char *err = NULL;
    int rc = -1;
    if (!message || !*message) {
        *out = strdup("ERROR: schedule_add needs a non-empty \"message\".");
        goto done;
    }
    long long in = 0, at = 0, every = 0;
    int hin = tool_arg_ll(args, "in", &in);
    int hat = tool_arg_ll(args, "at", &at);
    int hev = tool_arg_ll(args, "every", &every);
    if (hin < 0 || hat < 0 || hev < 0) {
        *out = strdup("ERROR: schedule_add \"in\", \"at\" and \"every\" "
                      "must be integers.");
        goto done;
    }
    if (event) {
        if (!*event) {
            *out = strdup("ERROR: schedule_add \"event\" must be a non-empty "
                          "event source.");
            goto done;
        }
        if (watch || web || cron || hin == 0 || hat == 0 || hev == 0) {
            *out = strdup("ERROR: schedule_add \"event\" cannot be combined "
                          "with \"in\", \"at\", \"every\", \"cron\", "
                          "\"watch\" or \"web\".");
            goto done;
        }
        long long now = (long long)time(NULL);
        rc = agent_schedule_add_event(title, message, event, now, NULL, 0,
                                      out, &err);
        goto finish;
    }
    if (watch) {
        if (web) {
            *out = strdup("ERROR: schedule_add \"watch\" cannot be combined "
                          "with \"web\".");
            goto done;
        }
        if (hin == 0 || hat == 0 || hev == 0 || cron) {
            *out = strdup("ERROR: schedule_add \"watch\" cannot be combined "
                          "with \"in\", \"at\", \"every\" or \"cron\".");
            goto done;
        }
        long long now = (long long)time(NULL);
        rc = agent_schedule_add_watch(title, message, watch, now, NULL, 0,
                                      out, &err);
        goto finish;
    }
    if (web) {
        if (hin == 0 || hat == 0 || hev == 0 || cron) {
            *out = strdup("ERROR: schedule_add \"web\" cannot be combined "
                          "with \"in\", \"at\", \"every\" or \"cron\".");
            goto done;
        }
        long long now = (long long)time(NULL);
        rc = agent_schedule_add_web(title, message, web, now, NULL, 0, out,
                                    &err);
        goto finish;
    }
    if (cron && *cron) {
        if (hin == 0 || hat == 0 || hev == 0) {
            *out = strdup("ERROR: schedule_add \"cron\" cannot be combined "
                          "with \"in\", \"at\" or \"every\".");
            goto done;
        }
        long long now = (long long)time(NULL);
        rc = agent_schedule_add_cron(title, message, cron, now, NULL, 0, out,
                                     &err);
        goto finish;
    }
    if (cron) {
        *out = strdup("ERROR: schedule_add \"cron\" must be a non-empty "
                      "cron expression.");
        goto done;
    }
    if (hin == 1 && hat == 1) {
        *out = strdup("ERROR: schedule_add needs \"in\" (seconds from now) "
                      "or \"at\" (Unix timestamp), or \"cron\" (cron "
                      "expression).");
        goto done;
    }
    if (hin == 0 && hat == 0) {
        *out = strdup("ERROR: schedule_add needs either \"in\" or \"at\", "
                      "not both.");
        goto done;
    }
    if (hin == 0 && in < 0) {
        *out = strdup("ERROR: schedule_add \"in\" must be non-negative.");
        goto done;
    }
    if (hat == 0 && at <= 0) {
        *out = strdup("ERROR: schedule_add \"at\" must be a positive Unix "
                      "timestamp.");
        goto done;
    }
    if (hev == 1) every = 0;
    long long now = (long long)time(NULL);
    long long due = at;
    if (hin == 0) {
        if (in > LLONG_MAX - now) {
            *out = strdup("ERROR: schedule_add \"in\" is too large.");
            goto done;
        }
        due = now + in;
    }
    rc = agent_schedule_add(title, message, due, every, now, NULL, 0, out,
                            &err);
finish:
    if (rc != 0) {
        if (err) *out = err;
        else if (!*out) *out = strdup("ERROR: schedule_add failed.");
        rc = -1;
    } else {
        free(err);
        rc = 0;
    }
done:
    free(message);
    free(title);
    free(cron);
    free(watch);
    free(web);
    free(event);
    return rc;
}

static int tool_schedule_list(const char *args, char **out) {
    long long limit = 0;
    int hl = tool_arg_ll(args, "limit", &limit);
    int hist = tool_arg_bool(args, "history", 0);
    if (hl == -1 || (hl == 0 && (limit < 1 || limit > 100))) {
        *out = strdup("ERROR: schedule_list limit must be an integer between "
                      "1 and 100.");
        return -1;
    }
    int n = hl == 1 ? 20 : (int)limit;
    char *err = NULL;
    if (agent_schedule_list((long long)time(NULL), n, hist, 0, out, &err) != 0) {
        if (err) *out = err;
        else if (!*out) *out = strdup("ERROR: schedule_list failed.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_schedule_cancel(const char *args, char **out) {
    long long id = 0;
    int hid = tool_arg_ll(args, "id", &id);
    if (hid != 0) {
        *out = strdup(hid == 1 ? "ERROR: schedule_cancel needs an \"id\"."
                               : "ERROR: schedule_cancel \"id\" must be an "
                                 "integer.");
        return -1;
    }
    char *err = NULL;
    if (agent_schedule_cancel(id, 0, out, &err) != 0) {
        if (err) *out = err;
        else if (!*out) *out = strdup("ERROR: schedule_cancel failed.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_queue_policy(const char *args, char ***out, int *n_out,
                             char **err) {
    *out = NULL;
    *n_out = 0;
    *err = NULL;
    if (!find_key(args, "policy")) return 0;
    char *raw = tool_arg_raw(args, "policy");
    if (!raw) {
        *err = strdup("ERROR: queue_add \"policy\" must be a JSON array of "
                      "strings.");
        return -1;
    }
    const char *p = raw;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != '[') {
        free(raw);
        *err = strdup("ERROR: queue_add \"policy\" must be a JSON array of "
                      "strings.");
        return -1;
    }
    KlJsonCur cur = { raw, raw + strlen(raw) };
    char **v = NULL;
    int n = 0, bad = 0;
    for (;;) {
        KlJsonCur el;
        int r = kl_json_arr_next(&cur, &el);
        if (r == 0) break;
        if (r < 0) { bad = 1; break; }
        kl_json_ws(&el);
        if (el.p >= el.e || *el.p != '"') { bad = 1; break; }
        char *s = kl_json_str(&el);
        if (!s) { bad = 1; break; }
        kl_json_ws(&el);
        if (el.p != el.e || n >= AGENT_QUEUE_MAX_POLICY) {
            free(s);
            bad = 1;
            break;
        }
        char **nv = realloc(v, sizeof *nv * (size_t)(n + 1));
        if (!nv) {
            free(s);
            bad = 1;
            break;
        }
        v = nv;
        v[n++] = s;
    }
    free(raw);
    if (bad) {
        for (int i = 0; i < n; i++) free(v[i]);
        free(v);
        *err = strdup("ERROR: queue_add \"policy\" must be an array of at "
                      "most 32 string rules.");
        return -1;
    }
    *out = v;
    *n_out = n;
    return 0;
}

static int tool_queue_add(const char *args, char **out) {
    char *prompt = agent_arg_dup(args, "prompt");
    if (!prompt || !*prompt) {
        free(prompt);
        *out = strdup("ERROR: queue_add needs a non-empty \"prompt\".");
        return -1;
    }
    char *mode = tool_arg_trimmed_dup(args, "mode");
    if (!mode || !*mode) {
        free(mode);
        mode = strdup("agent");
        if (!mode) {
            free(prompt);
            *out = strdup("ERROR: out of memory.");
            return -1;
        }
    }
    long long max_steps = AGENT_QUEUE_DEFAULT_STEPS, attempts = 3;
    long long timeout = 300, in = 0, at = 0, ctx = 0, npred = 0;
    int hsteps = tool_arg_ll(args, "max_steps", &max_steps);
    int hatt = tool_arg_ll(args, "attempts", &attempts);
    int hto = tool_arg_ll(args, "timeout", &timeout);
    int hin = tool_arg_ll(args, "in", &in);
    int hat = tool_arg_ll(args, "at", &at);
    int hctx = tool_arg_ll(args, "ctx", &ctx);
    int hnp = tool_arg_ll(args, "npred", &npred);
    char *model = agent_arg_dup(args, "model");
    if (model && !*model) {
        free(model);
        model = NULL;
    }
    char *task_id = tool_arg_trimmed_dup(args, "task_id");
    if (task_id && !*task_id) {
        free(task_id);
        task_id = NULL;
    }
    char *parent_session = tool_arg_trimmed_dup(args, "parent_session");
    if (parent_session && !*parent_session) {
        free(parent_session);
        parent_session = NULL;
    }
    if (!parent_session) parent_session = journal_path_dup();
    if (parent_session && !*parent_session) {
        free(parent_session);
        parent_session = NULL;
    }
    int allow_tools = tool_arg_bool(args, "allow_tools", 0);
    int auto_approve = tool_arg_bool(args, "auto", 0);
    char **policy = NULL;
    int npolicy = 0;
    char *err = NULL;
    int rc = -1;
    if (hsteps == -1 || (hsteps == 0 &&
                         (max_steps < 1 ||
                          max_steps > AGENT_QUEUE_MAX_STEPS))) {
        *out = kl_asprintf("ERROR: queue_add \"max_steps\" must be between 1 "
                           "and %d.", AGENT_QUEUE_MAX_STEPS);
        goto done;
    }
    if (hatt == -1 || (hatt == 0 &&
                       (attempts < 1 || attempts > AGENT_QUEUE_MAX_ATTEMPTS))) {
        *out = kl_asprintf("ERROR: queue_add \"attempts\" must be between 1 "
                           "and %d.", AGENT_QUEUE_MAX_ATTEMPTS);
        goto done;
    }
    if (hto == -1 || (hto == 0 &&
                      (timeout < 1 || timeout > AGENT_QUEUE_MAX_TIMEOUT))) {
        *out = kl_asprintf("ERROR: queue_add \"timeout\" must be between 1 "
                           "and %lld seconds.", AGENT_QUEUE_MAX_TIMEOUT);
        goto done;
    }
    if (hin == -1 || (hin == 0 && in < 0)) {
        *out = strdup("ERROR: queue_add \"in\" must be a non-negative "
                      "integer.");
        goto done;
    }
    if (hat == -1 || (hat == 0 && at <= 0)) {
        *out = strdup("ERROR: queue_add \"at\" must be a positive Unix "
                      "timestamp.");
        goto done;
    }
    if (hin == 0 && hat == 0) {
        *out = strdup("ERROR: queue_add needs either \"in\" or \"at\", not "
                      "both.");
        goto done;
    }
    if (hctx == -1 || (hctx == 0 &&
                       (ctx < 0 || ctx > AGENT_QUEUE_MAX_TOKEN_LIMIT))) {
        *out = kl_asprintf("ERROR: queue_add \"ctx\" must be between 0 and "
                           "%d.", AGENT_QUEUE_MAX_TOKEN_LIMIT);
        goto done;
    }
    if (hnp == -1 || (hnp == 0 &&
                      (npred < 0 || npred > AGENT_QUEUE_MAX_TOKEN_LIMIT))) {
        *out = kl_asprintf("ERROR: queue_add \"npred\" must be between 0 and "
                           "%d.", AGENT_QUEUE_MAX_TOKEN_LIMIT);
        goto done;
    }
    if (tool_queue_policy(args, &policy, &npolicy, &err) != 0) {
        *out = err ? err : strdup("ERROR: queue_add \"policy\" is invalid.");
        err = NULL;
        goto done;
    }
    long long now = (long long)time(NULL);
    long long due = now;
    if (hin == 0) {
        if (in > LLONG_MAX - now) {
            *out = strdup("ERROR: queue_add \"in\" is too large.");
            goto done;
        }
        due = now + in;
    }
    if (hat == 0) due = at;
    AgentQueueAgentSpec spec;
    memset(&spec, 0, sizeof spec);
    spec.prompt = prompt;
    spec.mode = mode;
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
    if (agent_queue_add_agent(&spec, due, (int)attempts, timeout, now, NULL,
                              0, out, &err) != 0) {
        if (err) {
            free(*out);
            *out = err;
            err = NULL;
        } else if (!*out) {
            *out = strdup("ERROR: queue_add failed.");
        }
        goto done;
    }
    free(err);
    err = NULL;
    rc = 0;
done:
    free(err);
    free(prompt);
    free(mode);
    free(model);
    free(task_id);
    free(parent_session);
    for (int i = 0; i < npolicy; i++) free(policy[i]);
    free(policy);
    if (rc != 0 && !*out) *out = strdup("ERROR: queue_add failed.");
    return rc;
}

static int tool_queue_list(const char *args, char **out) {
    long long limit = 20;
    int hl = tool_arg_ll(args, "limit", &limit);
    if (hl == -1 || (hl == 0 && (limit < 1 || limit > 500))) {
        *out = strdup("ERROR: queue_list \"limit\" must be an integer between "
                      "1 and 500.");
        return -1;
    }
    if (hl == 1) limit = 20;
    char *status = tool_arg_trimmed_dup(args, "status");
    if (status && !*status) {
        free(status);
        status = NULL;
    }
    char *err = NULL;
    if (agent_queue_list((int)limit, status, (long long)time(NULL), 0, out,
                         &err) != 0) {
        if (err) *out = err;
        else if (!*out) *out = strdup("ERROR: queue_list failed.");
        free(status);
        return -1;
    }
    free(err);
    free(status);
    return 0;
}

static int tool_queue_cancel(const char *args, char **out) {
    long long id = 0;
    int hid = tool_arg_ll(args, "id", &id);
    if (hid != 0) {
        *out = strdup(hid == 1 ? "ERROR: queue_cancel needs an \"id\"."
                               : "ERROR: queue_cancel \"id\" must be an "
                                 "integer.");
        return -1;
    }
    if (id < 1) {
        *out = strdup("ERROR: queue_cancel \"id\" must be a positive "
                      "integer.");
        return -1;
    }
    char *err = NULL;
    if (agent_queue_cancel(id, 0, out, &err) != 0) {
        if (err) *out = err;
        else if (!*out) *out = strdup("ERROR: queue_cancel failed.");
        return -1;
    }
    free(err);
    return 0;
}

// ---- run_command -----------------------------------------------------------

// Models frequently write `cd /home/user/My Pictures && ...` without quoting
// the path, and /bin/sh then splits it into separate arguments. Rewrite a
// bare `cd` argument when the whole unquoted path up to the next control
// operator is an existing directory containing whitespace.
static char *quote_cd_paths(const char *cmd) {
    if (!cmd || (!strchr(cmd, ' ') && !strchr(cmd, '\t'))) return NULL;
    size_t len = strlen(cmd), cap = len + 64, n = 0;
    char *out = malloc(cap);
    if (!out) return NULL;
    int changed = 0;
    size_t copied = 0, q = 0;
    while (q < len) {
        int at_start = (q == 0 || cmd[q - 1] == '\n' || cmd[q - 1] == ';' ||
                        cmd[q - 1] == '|' ||
                        (q >= 2 && cmd[q - 1] == '&' && cmd[q - 2] == '&'));
        if (at_start) {
            size_t cd = q;
            while (cd < len && (cmd[cd] == ' ' || cmd[cd] == '\t')) cd++;
            if (cd + 2 <= len && cmd[cd] == 'c' && cmd[cd + 1] == 'd' &&
                (cd + 2 == len || cmd[cd + 2] == ' ' || cmd[cd + 2] == '\t')) {
                size_t arg = cd + 2;
                while (arg < len && (cmd[arg] == ' ' || cmd[arg] == '\t')) arg++;
                if (arg < len && cmd[arg] != '\'' && cmd[arg] != '"' &&
                    cmd[arg] != '-' && cmd[arg] != '\n' && cmd[arg] != ';') {
                    size_t end = arg;
                    while (end < len && cmd[end] != '\n' && cmd[end] != ';' &&
                           cmd[end] != '|' &&
                           !(cmd[end] == '&' && end + 1 < len && cmd[end + 1] == '&'))
                        end++;
                    size_t trim = end;
                    while (trim > arg && (cmd[trim - 1] == ' ' || cmd[trim - 1] == '\t'))
                        trim--;
                    size_t pl = trim - arg;
                    if (pl > 0 && pl < 4096 &&
                        (memchr(cmd + arg, ' ', pl) || memchr(cmd + arg, '\t', pl))) {
                        char path[4096];
                        memcpy(path, cmd + arg, pl);
                        path[pl] = 0;
                        struct stat st;
                        if (stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
                            while (n + (arg - copied) + pl + 8 >= cap) {
                                cap *= 2;
                                char *np = realloc(out, cap);
                                if (!np) { free(out); return NULL; }
                                out = np;
                            }
                            memcpy(out + n, cmd + copied, arg - copied);
                            n += arg - copied;
                            out[n++] = '\'';
                            memcpy(out + n, cmd + arg, pl);
                            n += pl;
                            out[n++] = '\'';
                            copied = trim;
                            q = trim;
                            changed = 1;
                            continue;
                        }
                    }
                }
            }
        }
        q++;
    }
    if (!changed) { free(out); return NULL; }
    while (n + (len - copied) + 1 >= cap) {
        cap *= 2;
        char *np = realloc(out, cap);
        if (!np) { free(out); return NULL; }
        out = np;
    }
    memcpy(out + n, cmd + copied, len - copied);
    n += len - copied;
    out[n] = 0;
    return out;
}

static int has_image_ext(const char *p) {
    const char *dot = strrchr(p, '.');
    if (!dot) return 0;
    return !strcasecmp(dot, ".png") || !strcasecmp(dot, ".jpg") ||
           !strcasecmp(dot, ".jpeg") || !strcasecmp(dot, ".webp") ||
           !strcasecmp(dot, ".bmp") || !strcasecmp(dot, ".gif");
}

// A common small-model mistake is `echo hi > screenshot.png`, overwriting the
// picture the user just asked about. Refuse a shell redirection onto an
// existing image; write_file to a new path is the intended route.
static int refuse_image_overwrite(const char *cmd, char **out) {
    if (!cmd) return 0;
    for (const char *p = cmd; *p; p++) {
        if (*p != '>') continue;
        if (p > cmd && p[-1] == '>') continue;
        const char *q = p + 1;
        if (*q == '>') q++;
        while (*q == ' ' || *q == '\t') q++;
        if (*q == '&') continue;
        char raw[PATH_MAX];
        size_t n = 0;
        if (*q == '"' || *q == '\'') {
            char quote = *q++;
            while (*q && *q != quote && n + 1 < sizeof raw) raw[n++] = *q++;
        } else {
            while (*q && !strchr(" \t\r\n;|&<>", *q) && n + 1 < sizeof raw)
                raw[n++] = *q++;
        }
        raw[n] = 0;
        if (!raw[0]) continue;
        char path[PATH_MAX];
        if (agent_tool_expand_path(raw, path, sizeof path) != 0) continue;
        struct stat st;
        if (stat(path, &st) == 0 && S_ISREG(st.st_mode) && has_image_ext(path)) {
            *out = kl_asprintf("ERROR: refusing to overwrite existing image %s with "
                             "shell redirection; use write_file with a new path "
                             "(for example a .txt file on the Desktop).", path);
            return -1;
        }
    }
    return 0;
}

static int tool_run_command(const char *args, char **out) {
    char *cmd = agent_arg_dup(args, "command");
    if (!cmd || !cmd[0]) {
        free(cmd);
        *out = strdup("ERROR: run_command needs a non-empty \"command\".");
        return -1;
    }
    if (refuse_image_overwrite(cmd, out)) { free(cmd); return -1; }
    char *fixed = quote_cd_paths(cmd);
    if (fixed) { free(cmd); cmd = fixed; }
    int pfd[2];
    if (pipe(pfd)) {
        free(cmd);
        *out = kl_asprintf("ERROR: pipe: %s", strerror(errno));
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]); close(pfd[1]);
        free(cmd);
        *out = kl_asprintf("ERROR: fork: %s", strerror(errno));
        return -1;
    }
    if (pid == 0) {
        setpgid(0, 0);
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]); close(pfd[1]);
        execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }
    setpgid(pid, pid);
    close(pfd[1]);
    free(cmd);

    Buf b = {0};
    char tmp[4096];
    long deadline = kllm_mono_ms() + RUN_TIMEOUT_MS;
    int timed_out = 0, interrupted = 0;
    for (;;) {
        volatile sig_atomic_t *intr = agent_tools_interrupt_flag();
        if (intr && *intr) { interrupted = 1; break; }
        long left = deadline - kllm_mono_ms();
        if (left <= 0) { timed_out = 1; break; }
        struct pollfd p = { pfd[0], POLLIN, 0 };
        int pr = poll(&p, 1, left > 200 ? 200 : (int)left);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        ssize_t r = read(pfd[0], tmp, sizeof tmp);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        if (b.n < RUN_MAX_BYTES) {
            size_t take = (size_t)r;
            if (take > RUN_MAX_BYTES - b.n) take = RUN_MAX_BYTES - b.n;
            if (kl_buf_add(&b, tmp, take)) break;
        }
    }
    close(pfd[0]);

    int status = 0;
    if (timed_out || interrupted) {
        // Kill the whole process group: a shell may have started children.
        kill(-pid, SIGTERM);
        usleep(100 * 1000);
        kill(-pid, SIGKILL);
        waitpid(pid, &status, 0);
    } else {
        // The child may still be alive if reading stopped early; drain it.
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
    }

    if (!b.p) b.p = strdup("");
    if (!b.p) { *out = strdup("ERROR: out of memory"); return -1; }

    Buf r = {0};
    if (interrupted) {
        kl_buf_s(&r, b.p);
        kl_buf_s(&r, "\n[interrupted: command killed]\n");
    } else if (timed_out) {
        kl_buf_s(&r, b.p);
        kl_buf_s(&r, "\n[timeout: command killed]\n");
    } else if (WIFSIGNALED(status)) {
        kl_buf_s(&r, b.p);
        char tail[64];
        snprintf(tail, sizeof tail, "\n[exit: signal %d]\n", WTERMSIG(status));
        kl_buf_s(&r, tail);
    } else {
        kl_buf_s(&r, b.p);
        char tail[64];
        snprintf(tail, sizeof tail, "\n[exit: %d]\n", WEXITSTATUS(status));
        kl_buf_s(&r, tail);
    }
    free(b.p);
    if (!r.p) { *out = strdup("ERROR: out of memory"); return -1; }
    *out = r.p;
    return interrupted || timed_out || WIFSIGNALED(status) || WEXITSTATUS(status) != 0 ? -1 : 0;
}

static int tool_check_command(const char *args, char **out) {
    char *cmd = agent_arg_dup(args, "command");
    if (!cmd || !cmd[0]) {
        free(cmd);
        *out = strdup("ERROR: check_command needs a non-empty \"command\".");
        return -1;
    }
    int rc = agent_check_command(cmd, out);
    free(cmd);
    return rc;
}

// ---- view_image ------------------------------------------------------------

// Tools whose result is an image reference. The chat feed path turns the
// RT_IMG marker into CLIP embeddings the model can actually see.
static int tool_view_image(const char *args, char **out) {
    char raw[PATH_MAX], path[PATH_MAX];
    if (agent_arg_str(args, "path", raw, sizeof raw) || !raw[0]) {
        *out = strdup("ERROR: view_image needs a non-empty \"path\".");
        return -1;
    }
    if (agent_tool_expand_path(raw, path, sizeof path) != 0) {
        *out = kl_asprintf("ERROR: path too long: %s", raw);
        return -1;
    }
    struct stat st;
    if (stat(path, &st) || !S_ISREG(st.st_mode)) {
        *out = kl_asprintf("ERROR: cannot read image %s: %s", path, strerror(errno));
        return -1;
    }
    if (st.st_size == 0) {
        *out = kl_asprintf("ERROR: image %s is empty.", path);
        return -1;
    }
    *out = kl_asprintf("Image %s (%lld bytes):\n" RT_IMG_OPEN "%s" RT_IMG_CLOSE,
                     path, (long long)st.st_size, path);
    return 0;
}

// ---- desktop tools ---------------------------------------------------------

static int tool_active_window(char **out) {
    return agent_desktop_active_window(out);
}

static int tool_clipboard_read(char **out) {
    return agent_desktop_clipboard_read(out);
}

static int tool_clipboard_write(const char *args, char **out) {
    char *text = agent_arg_dup(args, "text");
    if (!text) {
        *out = strdup("ERROR: clipboard_write needs a \"text\" string.");
        return -1;
    }
    char *err = NULL;
    int rc = agent_desktop_clipboard_write(text, &err);
    size_t n = strlen(text);
    free(text);
    if (rc) {
        *out = err ? err : strdup("ERROR: clipboard write failed.");
        return -1;
    }
    free(err);
    *out = kl_asprintf("Copied %zu bytes to the clipboard.", n);
    return 0;
}

static int tool_type_text(const char *args, char **out) {
    char *text = agent_arg_dup(args, "text");
    if (!text || !*text) {
        free(text);
        *out = strdup("ERROR: type_text needs a non-empty \"text\" string.");
        return -1;
    }
    char *err = NULL;
    int rc = agent_desktop_type_text(text, &err);
    size_t n = strlen(text);
    free(text);
    if (rc) {
        *out = err ? err : strdup("ERROR: typing failed.");
        return -1;
    }
    free(err);
    *out = kl_asprintf("Typed %zu characters.", n);
    return 0;
}

static int tool_press_key(const char *args, char **out) {
    char key[96];
    if (agent_arg_str(args, "key", key, sizeof key) || !key[0]) {
        *out = strdup("ERROR: press_key needs a non-empty \"key\" string.");
        return -1;
    }
    char *err = NULL;
    int rc = agent_desktop_press_key(key, &err);
    if (rc) {
        *out = err ? err : strdup("ERROR: key press failed.");
        return -1;
    }
    free(err);
    *out = kl_asprintf("Pressed %s.", key);
    return 0;
}

static int tool_open(const char *args, char **out) {
    char raw[PATH_MAX], target[PATH_MAX];
    if (agent_arg_str(args, "target", raw, sizeof raw) || !raw[0]) {
        *out = strdup("ERROR: open needs a non-empty \"target\" string.");
        return -1;
    }
    if (strstr(raw, "://") || !strncmp(raw, "mailto:", 7)) {
        if (snprintf(target, sizeof target, "%s", raw) >= (int)sizeof target) {
            *out = strdup("ERROR: open target is too long.");
            return -1;
        }
    } else if (agent_tool_expand_path(raw, target, sizeof target) != 0) {
        *out = kl_asprintf("ERROR: path too long: %s", raw);
        return -1;
    }
    char *err = NULL;
    int rc = agent_desktop_open(target, &err);
    if (rc) {
        *out = err ? err : strdup("ERROR: could not open the target.");
        return -1;
    }
    free(err);
    *out = kl_asprintf("Opened %s.", target);
    return 0;
}

static int tool_volume(const char *args, char **out) {
    char action[32] = "get";
    if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
        snprintf(action, sizeof action, "get");
    int percent = agent_arg_int(args, "percent", -1);
    int step = agent_arg_int(args, "step", 5);
    char *err = NULL;
    if (agent_desktop_volume(action, percent, step, out, &err) != 0) {
        *out = err ? err : strdup("ERROR: volume action failed.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_player(const char *args, char **out) {
    char action[32] = "status";
    if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
        snprintf(action, sizeof action, "status");
    char *err = NULL;
    if (agent_desktop_player(action, out, &err) != 0) {
        *out = err ? err : strdup("ERROR: media player action failed.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_brightness(const char *args, char **out) {
    char action[32] = "get";
    if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
        snprintf(action, sizeof action, "get");
    int percent = agent_arg_int(args, "percent", -1);
    int step = agent_arg_int(args, "step", 5);
    char *err = NULL;
    if (agent_desktop_brightness(action, percent, step, out, &err) != 0) {
        *out = err ? err : strdup("ERROR: brightness action failed.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_notify(const char *args, char **out) {
    char title[256] = "Kepler";
    if (agent_arg_str(args, "title", title, sizeof title) != 0 || !title[0])
        snprintf(title, sizeof title, "Kepler");
    char *body = agent_arg_dup(args, "body");
    if (!body || !*body) {
        free(body);
        *out = strdup("ERROR: notify needs a non-empty \"body\" string.");
        return -1;
    }
    char *err = NULL;
    int rc = agent_desktop_notify(title, body, &err);
    free(body);
    if (rc) {
        *out = err ? err : strdup("ERROR: notification failed.");
        return -1;
    }
    free(err);
    *out = strdup("Notification sent.");
    return 0;
}

static int tool_calculate(const char *args, char **out) {
    char *expr = tool_arg_trimmed_dup(args, "expression");
    if (!expr || !*expr) {
        free(expr);
        *out = strdup("ERROR: calculate needs a non-empty \"expression\".");
        return -1;
    }
    char val[128], err[160];
    int rc = calc_eval(expr, val, sizeof val, err, sizeof err);
    free(expr);
    if (rc != 0) {
        *out = kl_asprintf("ERROR: %s.", err[0] ? err : "invalid expression");
        return -1;
    }
    *out = strdup(val);
    return 0;
}

static int tool_system_info(char **out) {
    if (agent_system_info(out) != 0) {
        if (!*out) *out = strdup("ERROR: cannot read system information.");
        return -1;
    }
    return 0;
}

static int tool_list_processes(const char *args, char **out) {
    int limit = agent_arg_int(args, "limit", 10);
    if (agent_list_processes(limit, out) != 0) {
        if (!*out) *out = strdup("ERROR: cannot list processes.");
        return -1;
    }
    return 0;
}

static int tool_kill_process(const char *args, char **out) {
    int pid = agent_arg_int(args, "pid", -1);
    char sig[16] = "term";
    if (agent_arg_str(args, "signal", sig, sizeof sig) != 0 || !sig[0])
        snprintf(sig, sizeof sig, "term");
    char *err = NULL;
    if (agent_kill_process((long)pid, sig, out, &err) != 0) {
        *out = err ? err : strdup("ERROR: kill_process failed.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_list_windows(char **out) {
    char *err = NULL;
    if (agent_desktop_window("list", "", out, &err) != 0) {
        *out = err ? err : strdup("ERROR: cannot list windows.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_window(const char *args, char **out) {
    char action[32] = "list", match[256] = "";
    if (agent_arg_str(args, "action", action, sizeof action) != 0 || !action[0])
        snprintf(action, sizeof action, "list");
    if (agent_arg_str(args, "match", match, sizeof match) != 0) match[0] = 0;
    char *err = NULL;
    if (agent_desktop_window(action, match, out, &err) != 0) {
        *out = err ? err : strdup("ERROR: window action failed.");
        return -1;
    }
    free(err);
    return 0;
}

static int tool_mouse(const char *args, char **out) {
    char action[32] = "click", button[32] = "left";
    agent_arg_str(args, "action", action, sizeof action);
    agent_arg_str(args, "button", button, sizeof button);
    if (!action[0]) snprintf(action, sizeof action, "click");
    if (!button[0]) snprintf(button, sizeof button, "left");
    int x = agent_arg_int(args, "x", 0), y = agent_arg_int(args, "y", 0);
    int amount = agent_arg_int(args, "amount", 0);
    char *err = NULL;
    int rc = agent_desktop_mouse(action, x, y, button, amount, &err);
    if (rc) {
        *out = err ? err : strdup("ERROR: mouse action failed.");
        return -1;
    }
    free(err);
    if (!strcmp(action, "scroll"))
        *out = kl_asprintf("Scrolled %d.", amount ? amount : -3);
    else
        *out = kl_asprintf("Mouse %s at %d,%d.", action, x, y);
    return 0;
}

// ---- dispatch --------------------------------------------------------------

int agent_tool_run(const char *name, const char *args, char **out) {
    if (out) *out = NULL;
    if (!name || !out) return -1;
    if (!strcmp(name, "read_file"))  return tool_read_file(args, out);
    if (!strcmp(name, "list_dir"))   return tool_list_dir(args, out);
    if (!strcmp(name, "view_image")) return tool_view_image(args, out);
    if (!strcmp(name, "find_files")) return tool_find_files(args, out);
    if (!strcmp(name, "search_text")) return tool_search_text(args, out);
    if (!strcmp(name, "fetch_url")) return tool_fetch_url(args, out);
    if (!strcmp(name, "web_search")) return tool_web_search(args, out);
    if (!strcmp(name, "read_page")) return tool_read_page(args, out);
    if (!strcmp(name, "memory_save")) return tool_memory_save(args, out);
    if (!strcmp(name, "memory_recall")) return tool_memory_recall(args, out);
    if (!strcmp(name, "memory_forget")) return tool_memory_forget(args, out);
    if (!strcmp(name, "session_search")) return tool_session_search(args, out);
    if (!strcmp(name, "session_read")) return tool_session_read(args, out);
    if (!strcmp(name, "schedule_add")) return tool_schedule_add(args, out);
    if (!strcmp(name, "schedule_list")) return tool_schedule_list(args, out);
    if (!strcmp(name, "schedule_cancel")) return tool_schedule_cancel(args, out);
    if (!strcmp(name, "queue_add")) return tool_queue_add(args, out);
    if (!strcmp(name, "queue_list")) return tool_queue_list(args, out);
    if (!strcmp(name, "queue_cancel")) return tool_queue_cancel(args, out);
    if (!strcmp(name, "write_file")) return tool_write_file(args, out);
    if (!strcmp(name, "write_doc")) return tool_write_doc(args, out);
    if (!strcmp(name, "write_report")) return tool_write_report(args, out);
    if (!strcmp(name, "run_command")) return tool_run_command(args, out);
    if (!strcmp(name, "check_command")) return tool_check_command(args, out);
    if (!strcmp(name, "calculate")) return tool_calculate(args, out);
    if (!strcmp(name, "screenshot")) return agent_tool_screenshot(args, out);
    if (!strcmp(name, "open")) return tool_open(args, out);
    if (!strcmp(name, "volume")) return tool_volume(args, out);
    if (!strcmp(name, "player")) return tool_player(args, out);
    if (!strcmp(name, "brightness")) return tool_brightness(args, out);
    if (!strcmp(name, "notify")) return tool_notify(args, out);
    if (!strcmp(name, "system_info")) return tool_system_info(out);
    if (!strcmp(name, "list_processes")) return tool_list_processes(args, out);
    if (!strcmp(name, "kill_process")) return tool_kill_process(args, out);
    if (!strcmp(name, "list_windows")) return tool_list_windows(out);
    if (!strcmp(name, "window")) return tool_window(args, out);
    if (!strcmp(name, "active_window")) return tool_active_window(out);
    if (!strcmp(name, "clipboard_read")) return tool_clipboard_read(out);
    if (!strcmp(name, "clipboard_write")) return tool_clipboard_write(args, out);
    if (!strcmp(name, "type_text")) return tool_type_text(args, out);
    if (!strcmp(name, "press_key")) return tool_press_key(args, out);
    if (!strcmp(name, "mouse")) return tool_mouse(args, out);
    *out = kl_asprintf("ERROR: unknown tool \"%s\". Available: read_file, list_dir, "
                       "view_image, find_files, search_text, fetch_url, web_search, read_page, "
                       "memory_save, memory_recall, memory_forget, "
                       "session_search, session_read, "
                       "schedule_add, schedule_list, schedule_cancel, "
                       "queue_add, queue_list, queue_cancel, "
                       "write_file, write_doc, write_report, run_command, "
                       "check_command, calculate, screenshot, open, "
                       "volume, player, brightness, notify, system_info, "
                       "list_processes, kill_process, list_windows, window, "
                       "active_window, clipboard_read, clipboard_write, "
                       "type_text, press_key, mouse.", name);
    return -1;
}
