// test_lineedit — the raw-mode line editor without a terminal.
#include "lineedit.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static LineEdit e;

static void check(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) failures++;
}

static void reset(void) {
    le_reset(&e);
}

static void type(const char *s) {
    for (; *s; s++) le_feed(&e, (unsigned char)*s);
}

static void keys(const char *s) {
    for (; *s; s++) le_feed(&e, (unsigned char)*s);
}

static int is(const char *want) {
    size_t n = strlen(want);
    if (e.len != n) return 0;
    return n == 0 || !memcmp(e.buf, want, n);
}

int main(void) {
    le_init(&e);

    reset();
    type("abc");
    keys("\x1b[D");                 // Left
    type("X");
    check(is("abXc") && e.pos == 3, "arrow left inserts in the middle");

    reset();
    type("abc");
    keys("\x1b[H");                 // Home
    type("0");
    keys("\x1b[F");                 // End
    type("9");
    check(is("0abc9"), "Home/End move to the ends");

    reset();
    type("abc");
    le_feed(&e, 0x7f);              // Backspace
    check(is("ab"), "backspace deletes before the cursor");

    reset();
    type("abc");
    keys("\x1b[D\x1b[3~");          // Left, Delete
    check(is("ab"), "Delete removes at the cursor");

    reset();
    type("hello world");
    le_feed(&e, 0x17);              // Ctrl-W
    check(is("hello "), "Ctrl-W deletes the last word");

    reset();
    type("discard me");
    le_feed(&e, 0x15);              // Ctrl-U
    check(is(""), "Ctrl-U clears to the start");

    reset();
    keys("\x1b[200~one\r\ntwo\x1b[201~");
    check(!e.submit && is("one\ntwo"), "paste keeps newlines and does not submit");
    le_feed(&e, '\r');
    char *line = le_take_line(&e);
    check(line && !strcmp(line, "one\ntwo"), "Enter submits the whole paste");
    free(line);

    reset();
    le_set(&e, "base", 4, 2);
    check(is("base") && e.pos == 2, "le_set restores a line and cursor");
    type("X");
    check(is("baXse"), "typing continues from the restored cursor");

    reset();
    type("first");
    le_feed(&e, '\r');
    line = le_take_line(&e); free(line);
    type("second");
    le_feed(&e, '\r');
    line = le_take_line(&e); free(line);
    keys("\x1b[A");
    check(is("second"), "history Up shows the last message");
    keys("\x1b[A");
    check(is("first"), "history Up shows the previous message");
    keys("\x1b[B");
    check(is("second"), "history Down returns to the newer message");

    reset();
    type("cut here");
    keys("\x1b[D\x1b[D\x1b[D\x1b[D");   // four lefts: before "here"
    le_feed(&e, 0x0b);                  // Ctrl-K
    check(is("cut "), "Ctrl-K deletes to the end");

    reset();
    type("ab");
    keys("\x1b[D");                 // Left: cursor before 'b'
    le_feed(&e, 0x04);              // Ctrl-D on non-empty = delete at cursor
    check(is("a"), "Ctrl-D deletes at the cursor");
    le_feed(&e, 0x04);              // still one char, nothing to delete
    check(is("a"), "Ctrl-D at end leaves the line alone");
    reset();
    le_feed(&e, 0x04);              // Ctrl-D on empty = EOF
    check(e.eof, "Ctrl-D on an empty line is EOF");

    // History is bounded: a session left open for days must not keep every
    // submitted line forever.
    char linebuf[32];
    for (int i = 0; i < 1100; i++) {
        snprintf(linebuf, sizeof linebuf, "line %d", i);
        le_add_history(&e, linebuf);
    }
    check(e.nhist <= 1000, "history count is bounded");
    check(!strcmp(e.hist[e.nhist - 1], "line 1099"), "newest history entry stays");
    check(strcmp(e.hist[0], "line 0") != 0, "oldest history entry is dropped");

    le_free(&e);
    printf("\nlineedit: %s (%d failures)\n", failures ? "FAILED" : "all checks passed", failures);
    return failures ? 1 : 0;
}
