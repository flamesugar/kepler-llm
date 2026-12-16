// sessions_cli.h — `kepler sessions` frontend over the chat journal.
//
// The journal format and the .meta sidecar live in session_log.c. This module
// only scans, prints, exports and removes them, so the manager can offer the
// session verbs without linking the whole TUI.
#ifndef KLLM_SESSIONS_CLI_H
#define KLLM_SESSIONS_CLI_H

#include <limits.h>
#include <stddef.h>
#include <time.h>

typedef struct {
    char   path[PATH_MAX];
    char   id[PATH_MAX];
    char   title[120];
    char   model[PATH_MAX];
    int    ctx;              // -1 when the journal has no .meta
    int    msgs;
    long   snap_mb;
    time_t mtime;
} SessionRow;

// Scan the default journal directory, newest first. Returns the number of
// rows and stores a malloc'd array in *out (free it). 0 means no sessions.
int sessions_scan(SessionRow **out);

// `kepler sessions <subcommand> ...`; argv[0] is the subcommand.
// `json` comes from the global --json flag. Returns a process exit code.
int sessions_cmd(int argc, char **argv, int json);

// Lower-level entry points (used by tests).
int sessions_export(const char *arg, const char *out_path);
int sessions_delete(const char *arg);

#endif // KLLM_SESSIONS_CLI_H
