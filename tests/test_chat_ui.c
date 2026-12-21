// test_chat_ui — the transcript store stays bounded without a terminal.
//
// The full-screen chat keeps every rendered line in memory and re-wraps the
// store on each redraw, so a session left open for days must drop old blocks
// instead of growing forever. This test feeds far more text than the limits
// and checks the counters. No model, no TTY: cui_start is never called, so
// render_locked is a no-op.
#include "chat_ui.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

// Mirror of the caps in src/chat_ui.c. The byte total may exceed the soft cap
// by one block, because an append can grow the current block between trims.
#define MAX_BLOCKS 2000
#define MAX_BYTES  (2u << 20)
#define MAX_SLACK  (MAX_BYTES + (1u << 20))

static void check(int cond, const char *what) {
    printf("%-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) failures++;
}

int main(void) {
    ChatUI *u = cui_new();
    if (!u) { printf("cui_new failed\n"); return 1; }

    // A short line repeated many times: the block count and byte total must
    // both stay under the caps. 20000 * 2 KB is ~40 MB unbounded.
    char chunk[2048];
    memset(chunk, 'x', sizeof chunk - 1);
    chunk[sizeof chunk - 1] = 0;
    for (int i = 0; i < 20000; i++)
        cui_note(u, CUI_NOTE, "%s", chunk);

    int blocks = 0;
    size_t bytes = 0;
    cui_usage(u, &blocks, &bytes);
    check(blocks > 0, "transcript is not empty");
    check(blocks <= MAX_BLOCKS, "many notes keep the block count bounded");
    check(bytes <= MAX_SLACK, "many notes keep the bytes bounded");

    // One streaming answer that never ends is capped per block as well.
    for (int i = 0; i < 4096; i++)
        cui_append(u, CUI_ASSIST, chunk, strlen(chunk));
    int blocks2 = 0;
    size_t bytes2 = 0;
    cui_usage(u, &blocks2, &bytes2);
    check(blocks2 <= MAX_BLOCKS, "a huge streaming block keeps the block count bounded");
    check(bytes2 <= MAX_SLACK, "a huge streaming block keeps the bytes bounded");
    check(bytes2 >= bytes, "streaming did append something");

    // Clearing really releases the blocks.
    cui_clear(u);
    cui_usage(u, &blocks, &bytes);
    check(blocks == 0 && bytes == 0, "cui_clear drops the whole transcript");

    // The update badge setter is safe headless and can be cleared again.
    cui_set_update(u, "0.2.0");
    cui_set_update(u, NULL);
    check(1, "cui_set_update works without a terminal");

    // The async worker drives these from another thread; they must also be
    // safe without a terminal (render is a no-op when !on).
    cui_set_busy_text(u, "loading model…");
    cui_set_busy_text(u, NULL);
    cui_suspend(u, 1);
    cui_suspend(u, 0);
    check(1, "busy text and suspend setters are safe headless");

    // Sidebar/panel setters and the command-card/panel APIs are safe without
    // a terminal; the panel state machine still tracks open/tabs/selection.
    CuiMcp srv[2] = { { "loople-docs", 1 }, { "postgres", 0 } };
    cui_set_title(u, "Test chat");
    cui_set_context_used(u, 1234);
    cui_set_mcp(u, srv, 2);
    cui_set_mcp(u, NULL, 0);
    cui_command_card(u, "ls -la", "a\nb\nc\nd\ne\nf\ng\nh\n", 1);
    cui_command_card(u, "false", "boom\n", 0);
    int cb = 0;
    size_t bb = 0;
    cui_usage(u, &cb, &bb);
    check(cb == 2 && bb > 0, "cui_command_card adds cards to the transcript");

    check(!cui_panel_on(u), "panel starts closed");
    cui_panel_toggle(u, -1);
    check(cui_panel_on(u) && cui_panel_key(u, CUI_PK_TAB) &&
          cui_panel_key(u, CUI_PK_BACKTAB), "panel toggles and switches tabs");
    cui_panel_toggle(u, -1);
    check(!cui_panel_on(u) && !cui_panel_key(u, CUI_PK_ESC),
          "panel closes and ignores keys while closed");

    // Active shell tracking: begin/end changes the count and panel keys stay
    // safe; historical command cards are not counted as active commands.
    check(cui_shell_count(u) == 0, "shell: starts with no active commands");
    int sid = cui_shell_begin(u, "sleep 2");
    check(sid > 0 && cui_shell_count(u) == 1, "shell: begin adds an active command");
    cui_panel_toggle(u, 1);
    check(cui_panel_key(u, CUI_PK_DOWN) && cui_panel_key(u, CUI_PK_ENTER),
          "shell: panel handles an active command");
    cui_shell_end(u, sid);
    check(cui_shell_count(u) == 0, "shell: end removes the active command");
    cui_panel_toggle(u, -1);

    // Selection APIs are safe headless and return no text without a viewport.
    cui_select_begin(u, 5, 3);
    cui_select_update(u, 12, 4);
    cui_select_end(u, 12, 4);
    size_t slen = 99;
    char *stxt = cui_selection_text(u, &slen);
    check(stxt == NULL && slen == 0, "selection: headless has no transcript text");
    free(stxt);
    cui_select_clear(u);

    cui_free(u);
    printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
