// session_tabs.h — persisted session tabs, per-session queues, parked tool
// approvals and the background session runtime.
//
// A journal is `<...>.jsonl`; everything a tab needs lives beside it:
//   <journal>.queue     user messages waiting for a turn (escaped lines)
//   <journal>.park      a turn stopped because a tool needs approval
//   <journal>.allow     one-shot approval for the parked tool (park -> allow)
//   <journal>.run.lock  held by the process currently working this journal
// The set of open tabs and the active tab live in tabs.state in the journal
// directory so closing the TUI and reopening it restores the same tabs.
//
// Frontend-only: linked into tools/chat and the CPU test library, not libkepler.
#ifndef KLLM_SESSION_TABS_H
#define KLLM_SESSION_TABS_H

#include <limits.h>
#include <stddef.h>

#define SESSION_TABS_MAX   16
#define SESSION_PARK_TOOL  128
#define SESSION_PARK_ARGS  1024
#define SESSION_PARK_MSG   4096

typedef struct {
    char path[PATH_MAX];         // journal file
    char label[48];              // cached first user message (runtime only)
} SessionTab;

typedef struct {
    SessionTab tab[SESSION_TABS_MAX];
    int n;
    int active;                  // index into tab, -1 when empty
} SessionTabSet;

// Directory/file location (KEPLER_TABS_DIR overrides the journal directory).
int  session_tabs_dir(char *out, size_t cap);
int  session_tabs_file(char *out, size_t cap);

int  session_tabs_load(SessionTabSet *s);          // 0 on success (empty ok)
int  session_tabs_save(const SessionTabSet *s);
int  session_tabs_find(const SessionTabSet *s, const char *path);
int  session_tabs_open(SessionTabSet *s, const char *path);  // add/activate
int  session_tabs_close(SessionTabSet *s, int idx);
void session_tabs_set_active(SessionTabSet *s, int idx);
// Fill empty tab labels from the journal's first user message. Cached in
// memory; cheap enough to call whenever the TUI tab bar is refreshed.
void session_tabs_refresh_labels(SessionTabSet *s);

// Short "1:name* 2:other+" bar for the TUI title row. Caller owns `out`;
// `*` marks the active tab, `!` a parked approval and `+` a queued message.
void session_tabs_bar(const SessionTabSet *s, char *out, size_t cap);

// Per-session queue beside the journal.
int  session_queue_path(const char *journal, char *out, size_t cap);
int  session_queue_count(const char *journal);
int  session_queue_peek(const char *journal, char **msg);  // 1 item, 0 none
int  session_queue_pop(const char *journal, char **msg);
int  session_queue_push_front(const char *journal, const char *msg);
int  session_queue_push_back(const char *journal, const char *msg);
int  session_queue_drop_front(const char *journal, const char *match);

// Parked turn awaiting approval.
typedef struct {
    char tool[SESSION_PARK_TOOL];
    char args[SESSION_PARK_ARGS];
    char message[SESSION_PARK_MSG];
    long long since;
} SessionPark;

int  session_park_path(const char *journal, char *out, size_t cap);
int  session_park_save(const char *journal, const SessionPark *p);
int  session_park_load(const char *journal, SessionPark *p); // 1/0/-1
int  session_park_pending(const char *journal);
int  session_park_approve(const char *journal);   // park -> allow file
int  session_park_deny(const char *journal);      // drop park and queued message
int  session_park_clear(const char *journal);
int  session_allow_pending(const char *journal);
int  session_allow_take(const char *journal, char *tool, size_t cap);
int  session_allow_check(const char *journal, const char *tool);
int  session_allow_clear(const char *journal);

// One worker per journal. The lock is held while a worker runs or owns a tab.
int  session_lock_try(const char *journal);       // fd >= 0 or -1
void session_lock_release(int fd);

// Background runtime: runs queued turns for open tabs through
// `chat --session-worker <journal>` (KEPLER_CHAT_BIN overrides the binary).
int  session_runtime_spawn(const char *journal);
int  session_runtime_tick(void);

#endif
