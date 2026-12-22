// oneshot.h — helpers for `chat --format json`, `--quiet` and `--file`.
//
// tools/chat.c owns generation; this module owns the formatting state around
// it: the --file context blocks, the quiet/json capture buffers and the single
// JSON document emitted at the end. Kept out of chat.c so that file does not
// grow with CLI formatting helpers.
#ifndef KLLM_ONESHOT_H
#define KLLM_ONESHOT_H

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

typedef struct {
    const char *name;
    const char *summary;
    int         ok;
    long long   at;
} OneshotAction;

typedef struct {
    const char *answer;
    const char *spoken_answer;                    // NULL/"" => empty string
    const OneshotAction *actions;                 // NULL when none
    int         nactions;
    int         ptok, gtok;
    double      prefill_ms, decode_ms, ttfb_ms;   // ttfb < 0 => null
    int         exit_code;
    const char *error;                            // NULL/"" => null
} OneshotResult;

// Prefix `text` with `<<<FILE path>>>` blocks for every readable file. On
// failure writes a message to err and returns NULL.
char *oneshot_attach(const char *text, const char *const *files, int nfiles,
                     char *err, size_t errcap);
// Quick existence check so a typo fails before the model loads.
int oneshot_check_files(const char *const *files, int nfiles,
                        char *err, size_t errcap);
// Keep piped stdin as context ahead of a -p question (question stays last).
char *oneshot_prepend(const char *context, const char *question);

// Write the single JSON document consumed by scripts. Ends with a newline.
void oneshot_emit_json(FILE *out, const OneshotResult *r);

// JSON string escaping shared by the document and error fields.
void oneshot_json_escape(FILE *f, const char *s);

// ---- capture state ---------------------------------------------------------

// Clear buffers and leave both modes off.
void oneshot_reset(void);
// Enable capture: json implies quiet (notes go to the error field and the
// document is the only thing on stdout); quiet alone still sends the answer
// to stdout.
void oneshot_set_mode(int json, int quiet);
int  oneshot_json_on(void);
int  oneshot_quiet_on(void);

// Answer/thought streams captured instead of printed.
void oneshot_answer_add(const char *s, size_t n);
// Replace the captured answer with the complete final text and stop further
// streaming capture.
void oneshot_answer_set(const char *s);
// Headless child result metadata folded into the JSON document: a concise
// voice summary and the timestamped tool actions of the turn.
void oneshot_set_spoken_answer(const char *s);
void oneshot_clear_actions(void);
void oneshot_add_action(const char *name, const char *summary, int ok,
                        long long at);
// Notes/thoughts captured in quiet mode: kept for the stderr replay of -q and
// folded into the JSON error field (no formatting helpers in chat.c).
void oneshot_note(const char *s, size_t n);
int  oneshot_vnote(const char *fmt, va_list ap);   // formats and calls note

// Error field: set replaces the whole text, add appends a line separated by a
// space so model/vision failures stay visible next to earlier notes.
void oneshot_error_set(const char *s);
void oneshot_error_add(const char *s);
const char *oneshot_error_line(void);   // NULL unless json mode is on
const char *oneshot_error_text(void);   // quiet notes buffer, or NULL

// Fold per-call stats into the counter set for the JSON document.
void oneshot_stats(int ptok, int gtok, double pms, double gms, double ttfb);
// Emit the JSON document on stdout and return the exit code.
int  oneshot_emit(int exit_code);

#endif // KLLM_ONESHOT_H
