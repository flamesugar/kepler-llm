#ifndef KLLM_LINEEDIT_H
#define KLLM_LINEEDIT_H
#include <stddef.h>

// A small raw-mode line editor for the terminal chat. It is deliberately
// terminal-free: bytes go in through le_feed(), the caller owns the terminal
// (raw mode, cursor drawing). That keeps the editing rules testable without a
// TTY.
//
// A message may contain embedded newlines (a bracketed paste keeps them
// literal). Enter submits; newlines inside a paste do not. History is kept
// here so Up/Down work without help from the caller.
typedef struct LineEdit {
    char  *buf;
    size_t len, cap, pos;

    int    state;            // 0 normal, 1 after ESC, 2 CSI, 3 SS3, 4 paste-ESC
    char   seq[24];
    size_t seqn;
    int    paste;            // inside ESC[200~ ... ESC[201~
    int    last_cr;          // previous pasted byte was CR (CRLF normalization)

    int    submit, eof, cancel, clear;

    char **hist;
    int    nhist, hcap, hidx;
    char  *draft;
} LineEdit;

void le_init(LineEdit *e);
void le_free(LineEdit *e);

// Feed one byte. Returns 1 when submit/eof/cancel was raised.
int  le_feed(LineEdit *e, unsigned char c);

// Return the submitted message (caller owns it) and reset the editor for the
// next one; returns NULL for EOF/cancel. A non-empty submitted line is pushed
// onto the history.
char *le_take_line(LineEdit *e);

void le_clear(LineEdit *e);       // empty the current line, keep history
void le_reset(LineEdit *e);       // empty line + clear submit/eof/cancel
// Replace the current line with `s[0..n)` and put the cursor at `pos`.
// Used to restore a line when a live dictation preview is replaced.
void le_set(LineEdit *e, const char *s, size_t n, size_t pos);
void le_add_history(LineEdit *e, const char *s);

// Render the buffer for display: newlines become U+21B5 (↵), UTF-8 preserved.
char  *le_display(const LineEdit *e);
// Terminal columns occupied by the first n bytes (newline counts 1, UTF-8
// continuation bytes count 0).
size_t le_visual_cols(const char *s, size_t n);

#endif
