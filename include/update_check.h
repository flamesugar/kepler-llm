// update_check.h — GitHub release check and self-update for the chat frontend.
//
// The check is deliberately small and dependency-free: curl or wget is run as
// a child with a short timeout, the latest release tag is compared with the
// running version, and the caller is notified from a background thread. If
// neither tool nor the network is available the check simply stays silent.
// The installer delegates to the repository's current install.sh, downloading
// it into a temporary directory and running it with the detected prefix.
#ifndef KLLM_UPDATE_CHECK_H
#define KLLM_UPDATE_CHECK_H

#include <stddef.h>
#include <pthread.h>

#define UPDATE_CHECK_REPO "semenchikpaha/kepler-llm"

// Numeric semantic-version comparison (up to 8 dot-separated components,
// optional leading v/V, optional -prerelease). Returns <0, 0, >0.
int update_version_cmp(const char *a, const char *b);

// Strip a leading v/V and surrounding whitespace; keep the rest if valid.
// Returns 0 on success, -1 when the string is not a usable version/tag.
int update_version_normalize(const char *in, char *out, size_t cap);

// Parse the latest release tag out of a GitHub releases/latest JSON body or
// releases.atom XML. Returns 0 on success.
int update_check_parse(const char *body, char *out, size_t cap);

// Fetch the latest release tag from GitHub (or $KEPLER_UPDATE_URL).
// Returns 0 with a normalized version (no leading v) in out.
int update_check_fetch(char *out, size_t cap, char *err, size_t errcap);

// Background check. The callback runs on the checker thread only when a
// newer release exists, and may safely update the chat UI from there.
typedef void (*UpdateCheckNotify)(void *ctx, const char *latest);
typedef struct {
    pthread_t thr;
    pthread_mutex_t mtx;
    int inited;
    int started;
    char current[64];
    char latest[64];
    UpdateCheckNotify notify;
    void *ctx;
} UpdateCheck;

// Returns 0 when the worker thread started, 1 when checking is disabled
// (KLLM_UPDATE_CHECK=0), -1 on thread creation failure.
int  update_check_start(UpdateCheck *uc, const char *current,
                        UpdateCheckNotify notify, void *ctx);
void update_check_stop(UpdateCheck *uc);
// Copy the latest newer version found by the worker, if any.
int  update_check_target(UpdateCheck *uc, char *out, size_t cap);

// Download and install `version` (normalized, with or without leading v) into
// the detected prefix via the repository's current install.sh. Returns 0 on
// success.
int  update_install(const char *version, char *err, size_t errcap);

#endif
