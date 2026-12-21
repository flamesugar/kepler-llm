// chat_ui.h — full-screen terminal UI for the chat frontend.
//
// The UI owns the alternate screen and draws one complete frame per redraw:
// a title row, the transcript viewport, the input box and a status bar with
// the settings button. All transcript output goes through this module, so a
// token is rendered from the stored block list instead of being printed once
// and then painted over. That is what keeps long answers from duplicating or
// overwriting earlier lines.
//
// Frontend-only: it is linked into tools/chat and not into libkepler.
#ifndef KLLM_CHAT_UI_H
#define KLLM_CHAT_UI_H

#include <stddef.h>

typedef struct ChatUI ChatUI;

typedef enum {
    CUI_USER = 0,
    CUI_ASSIST,
    CUI_THINK,
    CUI_TOOL,
    CUI_CARD,
    CUI_NOTE,
    CUI_STATS,
    CUI_ERROR
} CuiStyle;

typedef struct {
    const char *name;        // "/mode" or a model name
    const char *desc;        // short row hint, may be NULL
    const char *detail;      // extra text for the selected row, may be NULL
    const char *desc_ru;     // optional Russian row hint
} CuiCmd;

#define CUI_MAX_MCP 16
typedef struct {
    const char *name;
    int ok;
} CuiMcp;

typedef enum {
    CUI_HIT_NONE = 0,
    CUI_HIT_INPUT,
    CUI_HIT_SETTINGS,
    CUI_HIT_PALETTE,
    CUI_HIT_UPDATE,
    CUI_HIT_CARD,
    CUI_HIT_JUMP,
    CUI_HIT_SHELL,
    CUI_HIT_PANEL_TAB,
    CUI_HIT_PANEL_ROW,
    CUI_HIT_VIEW
} CuiHit;

// Shell/commands panel keys for cui_panel_key().
typedef enum {
    CUI_PK_ESC = 0,
    CUI_PK_TAB,
    CUI_PK_BACKTAB,
    CUI_PK_UP,
    CUI_PK_DOWN,
    CUI_PK_ENTER
} CuiPanelKey;

ChatUI *cui_new(void);
void cui_free(ChatUI *u);

// Enter/leave the alternate screen. cui_start returns 0 when stdin/stdout is
// not a TTY (the caller then keeps the plain line-oriented path).
int  cui_start(ChatUI *u, const char *version, const char *model,
               const char *backend, const char *mode, int ctx);
void cui_stop(ChatUI *u);
int  cui_on(const ChatUI *u);

// Header/status metadata.
void cui_set_meta(ChatUI *u, const char *model, const char *backend,
                  const char *mode, int ctx);
void cui_set_mode(ChatUI *u, const char *mode);

// Input line (the caller still owns the LineEdit).
void cui_set_input(ChatUI *u, const char *buf, size_t len, size_t pos);
void cui_set_hint(ChatUI *u, const char *hint);      // NULL restores the default
void cui_set_busy(ChatUI *u, int busy);
// Short label shown next to the spinner while busy and no tokens yet
// (e.g. "loading model…"); NULL restores the default "thinking…".
void cui_set_busy_text(ChatUI *u, const char *text);
// Stop/resume painting without losing state: the settings panel draws with
// plain stdout while the background worker keeps appending to the store.
void cui_suspend(ChatUI *u, int on);
void cui_set_progress(ChatUI *u, long gen, double tps);
void cui_set_ask(ChatUI *u, const char *question);   // NULL clears it
// Newer release shown as a clickable badge next to the version; NULL clears it.
void cui_set_update(ChatUI *u, const char *version);
// Right sidebar (shown on wide terminals): conversation title, context use
// and MCP server statuses. NULL/0 clears or hides the corresponding part.
void cui_set_title(ChatUI *u, const char *title);
void cui_set_context_used(ChatUI *u, int used);
void cui_set_mcp(ChatUI *u, const CuiMcp *servers, int n);
// Session tabs shown in the title row, e.g. "1:abc* 2:def!".
void cui_set_tabs(ChatUI *u, const char *tabs);

// Command palette / picker, shown above the input box. Rows are deliberately
// short; `detail` is rendered under the list for the selected item.
void cui_set_palette(ChatUI *u, const CuiCmd *cmds, int n, int sel);
void cui_set_menu(ChatUI *u, const char *title, const CuiCmd *cmds, int n, int sel);
void cui_clear_palette(ChatUI *u);
void cui_set_lang(ChatUI *u, const char *lang);      // "ru" switches chrome

// Transcript.
void cui_clear(ChatUI *u);
void cui_note(ChatUI *u, CuiStyle st, const char *fmt, ...);
void cui_append(ChatUI *u, CuiStyle st, const char *s, size_t n);
void cui_break(ChatUI *u);                           // next append starts a block
void cui_scroll(ChatUI *u, int lines);
void cui_page(ChatUI *u, int dir);                   // -1 older, +1 newer
void cui_jump_latest(ChatUI *u);                     // scroll to the newest line

// Expandable shell-command card: `$ command` header, output body, status
// footer. Click the card (or activate it from the shell panel) to expand.
void cui_command_card(ChatUI *u, const char *command, const char *output, int ok);
void cui_toggle_card(ChatUI *u, int blk);

// Currently running shell commands. They appear in the bottom bar and in the
// Shell panel only while active; finished commands become transcript cards.
// Returns a non-zero id for cui_shell_end().
int  cui_shell_begin(ChatUI *u, const char *command);
void cui_shell_end(ChatUI *u, int id);
int  cui_shell_count(ChatUI *u);

// Mouse text selection over the transcript viewport. Coordinates are terminal
// cells (1-based, same as SGR mouse reports). Drag updates the selection;
// cui_selection_text returns a malloc'd copy (trimmed per row, newline-joined).
void  cui_select_begin(ChatUI *u, int x, int y);
void  cui_select_update(ChatUI *u, int x, int y);
void  cui_select_end(ChatUI *u, int x, int y);
void  cui_select_clear(ChatUI *u);
char *cui_selection_text(ChatUI *u, size_t *len);

// Bottom shell panel (tabs: Subagents / Shell / Terminals).
int  cui_panel_on(const ChatUI *u);
void cui_panel_toggle(ChatUI *u, int open);          // open < 0 => toggle
void cui_panel_tab(ChatUI *u, int tab);
int  cui_panel_key(ChatUI *u, int key);              // 1 when consumed
int  cui_at_top(ChatUI *u);                          // scrolled to the oldest line
int  cui_at_bottom(ChatUI *u);                       // at the newest line

// Replace the transcript in one frame without painting intermediate states.
// Used when a scrollback page is loaded from the session journal.
void cui_batch_begin(ChatUI *u);
void cui_batch_end(ChatUI *u);

// Stored transcript size. The store is bounded (oldest blocks are dropped),
// so a session left open for days does not grow without limit.
void cui_usage(ChatUI *u, int *blocks, size_t *bytes);

// Rendering and mouse hit-testing. CUI_HIT_PALETTE stores the visible item
// index in *item; CUI_HIT_INPUT stores the visual column of the click.
void cui_redraw(ChatUI *u);
void cui_resized(ChatUI *u);
CuiHit cui_hit(ChatUI *u, int x, int y, int button, int release, int *item);

#endif
