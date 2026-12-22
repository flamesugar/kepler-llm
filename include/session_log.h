// session_log.h — append-only journal of one chat session.
//
// The full-screen chat keeps a bounded transcript in memory, but the
// conversation itself should survive scrolling, compaction and the end of the
// process. Every message is appended to a JSON Lines file as it is produced;
// the UI reads older pages back on demand, /save exports the whole log, and
// /sessions + /resume reopen a file so a later process can continue it.
//
// Frontend-only: linked into tools/chat, not into libkepler.
#ifndef KLLM_SESSION_LOG_H
#define KLLM_SESSION_LOG_H

#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

typedef struct SessionLog SessionLog;

// Metadata written next to a journal as `<journal>.meta`: which model and
// window produced it. Older journals have no such file; ctx is then -1.
typedef struct {
    char model[PATH_MAX];
    int  ctx;
    char version[32];
} SlogMeta;

// Visit callback for slog_each. Return non-zero to stop the walk.
typedef int (*SlogVisit)(void *ctx, const char *role, const char *text);

// Create the journal under `dir` (created if needed), named after the current
// time. Returns NULL when the directory or file cannot be opened; chat then
// keeps working without persistence. Pass NULL for the default location.
SessionLog *slog_open(const char *dir);

// Reopen an existing journal for appending and rebuild its record index.
// Returns NULL when the file cannot be read; /resume then keeps the current
// session instead of half-switching.
SessionLog *slog_open_path(const char *path);
// Same as slog_open_path, but create the journal (0600) when it is missing.
// Used by child sessions/tasks that own a deterministic journal path.
SessionLog *slog_open_path_create(const char *path);
void slog_close(SessionLog *l);

const char *slog_path(const SessionLog *l);
int slog_count(const SessionLog *l);

// Directory used by slog_open(NULL). Returns 0 and fills `out` when the
// location can be resolved; /sessions lists the *.jsonl files there.
int slog_default_dir(char *out, size_t cap);

// Read-only summary for /sessions: number of complete records and a copy of
// the first record's text (malloc'd, may be NULL). Does not modify the file.
int slog_peek(const char *path, int *count, char **first_text);

// Read/write the .meta file beside `journal`. slog_meta_read() zeroes the
// struct and sets ctx = -1 when the file is missing. Both return 0 on success.
int slog_meta_read(const char *journal, SlogMeta *m);
int slog_meta_write(const char *journal, const char *model, int ctx,
                    const char *version);

// Append one message. Returns 0 on success; a failed journal is closed so the
// caller can disable paging instead of retrying forever.
int slog_append(SessionLog *l, const char *role, const char *text);
// Append one record to a journal path from another process (queue tasks write
// compact task_result records into the parent journal). Creates the file and
// parent directories when missing, writes one complete line with O_APPEND and
// does not rebuild an in-memory index. Returns 0 on success.
int slog_append_path(const char *path, const char *role, const char *text);

// Read record `i` (0-based). Both outputs are malloc'd, caller frees. Returns
// 0 on success, -1 when out of range or the line cannot be parsed.
int slog_read(SessionLog *l, int i, char **role, char **text);
// Same as slog_read, also returning the record timestamp (0 for older
// journals written before timestamps were recorded).
int slog_read_ts(SessionLog *l, int i, char **role, char **text, long long *ts);

// Walk records [from, to) in order. `to` may be -1 for "until the end".
int slog_each(SessionLog *l, int from, int to, SlogVisit fn, void *ctx);

// Read-only streaming scan of a journal file, without opening it for append
// or touching a torn tail. `index` counts complete lines from 0, matching the
// SessionLog record numbering; malformed lines are skipped but still consume
// an index. `off` is the byte offset of the record's line. Return non-zero
// from `fn` to stop early. Returns 0 on success, -1 if the file cannot open.
typedef int (*SlogScanVisit)(void *ctx, int index, const char *role,
                             const char *text, long long ts, long long off);
int slog_scan_file(const char *path, SlogScanVisit fn, void *ctx);

// Read one record at a known byte offset (read-only; no truncation).
int slog_read_offset(const char *path, long long off, char **role,
                     char **text, long long *ts);

// Escape a string as JSON (without the surrounding quotes). Used to write the
// journal and to export it as one JSON document.
void slog_json_escape(FILE *f, const char *s);

// True when `name` is a chat journal ("*.jsonl" with a non-empty stem).
static inline int slog_is_journal_name(const char *name) {
    if (!name) return 0;
    size_t l = strlen(name);
    return l >= 7 && strcmp(name + l - 6, ".jsonl") == 0;
}

// Size in MiB of the KV snapshot beside `journal`, 0 when absent.
static inline long slog_snap_mb(const char *journal) {
    char kv[PATH_MAX + 4];
    struct stat st;
    if (snprintf(kv, sizeof kv, "%s.kv", journal) < (int)sizeof kv &&
        stat(kv, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0)
        return (long)((st.st_size + 1048575) / 1048576);
    return 0;
}

#endif
