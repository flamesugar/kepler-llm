// session_search.h — read-only search and paging over chat JSONL journals.
//
// Journals stay append-only JSON Lines files: no database, no index sidecar
// and no writes here. A scan streams complete lines, tokenizes ASCII/Cyrillic
// text case-insensitively and ranks matching records with BM25 over the
// selected journals (or lists the newest records when the query is empty).
//
// Frontend-only: linked alongside session_log into tools/chat and tests.
#ifndef KLLM_SESSION_SEARCH_H
#define KLLM_SESSION_SEARCH_H

#include <stddef.h>

#define SESSION_SEARCH_DEFAULT_LIMIT 10
#define SESSION_SEARCH_MAX_LIMIT 100
#define SESSION_READ_DEFAULT_LIMIT 20
#define SESSION_READ_MAX_LIMIT 100

typedef struct {
    char *session_id;      // journal basename without ".jsonl"
    char *session_path;    // full path as resolved (for reading)
    int record;            // 0-based record index in that journal
    char *role;
    long long ts;          // Unix timestamp, 0 for older journals
    double score;          // BM25 score; 0 for empty-query recent listing
    char *snippet;         // matching text window, never NULL on success
} SessionSearchHit;

typedef struct {
    const char *query;     // terms; empty/NULL lists newest records
    const char *session;   // id, "current", or path to one journal
    const char *role;      // optional role filter (user/assistant/tool/...)
    const char *scope;     // "current" (default) or "all"
    const char *current;   // current journal path for scope=current
    const char *dir;       // session directory override (NULL = default)
    long long since;       // inclusive lower timestamp bound, 0 = none
    long long until;       // inclusive upper timestamp bound, 0 = none
    int limit;             // 0 = default 10, capped at 100
    int snippet_chars;     // 0 = default 160, clamped to 20..500
} SessionSearchQuery;

// Run one read-only search. On success returns 0, fills `*hits` (malloc'd,
// caller frees with session_search_hits_free) and `*nhits`. On failure returns
// -1 and sets `*err` (malloc'd) to an "ERROR: ..." message.
int session_search_run(const SessionSearchQuery *q,
                       SessionSearchHit **hits, int *nhits, char **err);
void session_search_hits_free(SessionSearchHit *hits, int nhits);

typedef struct {
    int record;            // 0-based record index
    char *role;
    char *text;
    long long ts;
} SessionRecord;

// Read records from one journal without modifying it. If `record` >= 0 read
// exactly that record (offset/limit ignored); otherwise read [offset,
// offset + limit). `*total` receives the journal's complete record count.
// Returns 0 on success, -1 with `*err` on failure. A missing requested record
// yields 0 records, not an error, when the journal itself is valid.
int session_read_records(const char *session, const char *current,
                         const char *dir, int record, int offset, int limit,
                         SessionRecord **records, int *nrecords,
                         int *total, char **err);
void session_read_records_free(SessionRecord *records, int nrecords);

#endif
