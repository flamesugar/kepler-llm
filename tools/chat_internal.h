// chat_internal.h — declarations shared between the chat frontend modules.
//
// tools/chat.c is split by responsibility into tools/chat_*.c. Everything
// here is frontend-private: the engine API stays in include/kepler.h, never
// here.
#ifndef KEPLER_CHAT_INTERNAL_H
#define KEPLER_CHAT_INTERNAL_H

#include "chat_config.h"
#include "config.h"
#include "lineedit.h"
#include "chat_ui.h"
#include "kepler.h"
#include "chat.h"
#include "session_log.h"
#include "update_check.h"
#include "vision.h"
#include "remote.h"
#include "mcp.h"
#include "tool_guard.h"
#include "session_tabs.h"
#include <limits.h>
#include <signal.h>

enum { MODE_CHAT = 0, MODE_AGENT, MODE_PLAN };
typedef struct {
    Runtime *rt;
    Remote *rem;                 // non-NULL: tokens come from a llama.cpp server
    SampleParams sp;
    int greedy, raw_greedy, think, raw, stats_on, show_all, npred, ctx;
    int engine_port;             // >0: rem is our local `kepler serve` engine
    char *sys, *model;
    int started;                 // KV already holds the base + at least one turn
    int mode_dirty;              // next turn must announce the new tool set
    int warned_budget;           // small n_predict warning already shown
    char model_dir[512];         // where the model picker looks for *.gguf

    // agent state
    int mode;                    // MODE_CHAT / MODE_AGENT / MODE_PLAN
    ChatMode cmode;              // dialect detected from the model template
    const ChatTool *tools;
    int ntools;
    McpSet *mcp;                 // configured MCP servers (stdio or HTTP)
    ChatTool *tools_owned;       // local + MCP declarations, rebuilt on /mode
    int allow_tools;             // --allow-tools: no approval prompt
    int auto_approve;            // --auto: approve ask-level calls unless denied
    int max_steps;               // hard ceiling on tool rounds; 0 = no ceiling
    ToolGuard *guard;            // repeated-call detector, reset per user turn
    unsigned approved;           // tools the user allowed for this session
    int policy_cli_from;         // first cfg.policy rule added by --policy
    ChatConfig cfg;              // settings file values (system + user)

    // conversation history (for /save)
    char **h_role, **h_text;
    int n_hist, cap_hist;

    // context compaction: summary covers h_*[0, summary_upto)
    char *summary;
    int summary_upto;
    int compactions;
    int force_compact;           // /compact asks for one on the next turn

    // session totals
    long tot_read, tot_gen;
    double tot_ms, tot_dec_ms;
    int turns;

    // full conversation journal and the page of it currently on screen
    SessionLog *log;             // NULL when persistence is off or failed
    int view_end;                // records [view_end - page, view_end) shown
    int page;                    // records per scrollback page
    int paged;                   // view is not the live tail
    int repl;                    // the interactive loop is running
    int voice_stream;            // stream answer text into TTS as it arrives

    // snapshot of the KV/recurrent state next to the journal, so a later
    // /resume can skip most of the prefill
    int snap_off;                // disabled by env, reset/compaction or write errors
    int snap_fail;               // consecutive failed saves
    int turn_no, snap_turn;      // completed turns vs. the last saved snapshot
    unsigned char *gen_flags;    // per-position: 1 if the model generated it
    int gen_cap;

    // vision: the backend is chosen per image (CPU for small grids, the card
    // above the crossing; KEPLER_VISION_GPU forces one). `mmproj` is resolved
    // at startup (--mmproj or a mmproj*.gguf next to the model); the engine
    // loads on the first image.
    VisionEngine *vis;
    char mmproj[PATH_MAX];
    char mmproj_arg[PATH_MAX];   // explicit --mmproj path, re-resolved on reload
    int cpu_auto_vision;         // chat set KLLM_CPU=1 for a Gemma 4 mmproj
    int gpu_reserve_auto;        // chat set KLLM_GPU_RESERVE_MB for vision
    char last_err[512];      // actual reason when the last generate failed

    UpdateCheck upd;             // background GitHub release check

    // Deferred interactive startup and the background TUI worker
    // (tools/chat_load.c, tools/chat_async.c). `async` is NULL in the
    // synchronous one-shot and non-TTY paths.
    KeplerConfig kc;             // kepler.conf snapshot for ctx auto-selection
    int auto_engine;             // may hand a local GGUF to a running engine
    int cfg_pending;             // settings saved while busy: apply when free
    char active_place[16];       // last place profile applied in this process
    struct ChatAsync *async;
    int async_tui;               // interactive full-screen UI with worker thread

    // Session tabs, parked tool approvals and the background session worker
    // (tools/chat_tabs.c, src/session_tabs.c).
    SessionTabSet *tabs;         // open tabs restored from tabs.state
    char initial_journal[PATH_MAX]; // journal to open on start (restored tab)
    int park_on;                 // park ask-level calls instead of prompting
    int parked;                  // current turn stopped for tool approval
    char park_tool[SESSION_PARK_TOOL]; // one-shot tool approved by /approve
    char park_message[SESSION_PARK_MSG]; // user message of the parked turn
    char session_worker[PATH_MAX]; // --session-worker JOURNAL: drain queue
    char session_journal[PATH_MAX]; // --session-journal FILE: child/side journal
} Chat;


// Voice input for --mic. `cfg` supplies asr_model / asr_cmd / asr_auto_pull;
// environment variables override it. Models are managed explicitly with
// chat_voice_asr_list() / chat_voice_asr_pull().
char *chat_voice_record(int max_ms, const ChatConfig *cfg);
// Interactive variant: `stop_poll(ctx)` returning non-zero ends capture
// before the silence timeout (second Ctrl+G in the REPL).
char *chat_voice_record_ex(int max_ms, const ChatConfig *cfg,
                           int (*stop_poll)(void *), void *ctx);
// Push-to-talk with live transcription: while the key is held, windowed
// native ASR calls `on_partial(ctx, text)` on the caller's thread with the
// growing transcript. The returned final transcript still comes from one
// full-clip pass, so it stays exact.
char *chat_voice_record_stream(int max_ms, const ChatConfig *cfg,
                               int (*stop_poll)(void *), void *ctx,
                               void (*on_partial)(void *, const char *),
                               void *pctx);
// Hands-free variant: record one silence-terminated turn (no push-to-talk
// timing) and transcribe it. `failed` is set when capture itself is
// unavailable so the caller can stop the listening loop.
char *chat_voice_listen(int max_ms, const ChatConfig *cfg,
                        int (*stop_poll)(void *), void *ctx, int *failed);
// Hands-free loop variant with wake-word gating: when cfg->wake_word is set
// and the stateful streaming ASR package is available, partials gate the turn
// and the final streaming transcript is returned without a second full pass;
// with no wake word heard it returns NULL and sets *wake_missed = 1. Without
// streaming ASR it falls back to chat_voice_listen (full pass, then the loop
// strips/checks the wake word).
char *chat_voice_listen_wake(int max_ms, const ChatConfig *cfg,
                             int (*stop_poll)(void *), void *ctx,
                             int *failed, int *wake_missed);
// Optional callback fired once when the wake word is first recognised in a
// streaming partial (barge-in while a reply is playing). Runs on the capture
// thread and must be quick and thread-safe. `on_partial` (may be NULL) gets
// live transcript updates so hands-free can show what is being heard.
typedef void (*ChatVoiceWakeFn)(void *ctx);
char *chat_voice_listen_wake_ex(int max_ms, const ChatConfig *cfg,
                                int (*stop_poll)(void *), void *ctx,
                                int *failed, int *wake_missed,
                                ChatVoiceWakeFn on_wake, void *wake_ctx,
                                void (*on_partial)(void *, const char *),
                                void *pctx);
// Continuous voice loop (tools/chat_voice_loop.c): listen, run a turn, wait
// for TTS, repeat. Half-duplex by default; with cfg.barge_in and a wake word
// the microphone stays open during playback and the wake word interrupts TTS.
// Returns 1 when the user asked to leave the session by voice, 0 when
// hands-free was switched off.
int chat_hands_free_loop(Chat *c);
// Responsive async-TUI hands-free: the main thread keeps owning the keyboard
// and the chat worker while a background thread listens and queues spoken
// requests. sync starts/stops the thread and dispatches its queue from the
// main thread; stop joins it (for shutdown or leaving voice mode).
void chat_hands_free_sync(Chat *c);
void chat_hands_free_stop(Chat *c);

// Persistent chatd service (tools/chat_daemon.c): AF_UNIX newline-delimited
// JSON control socket over the loaded Chat; turns are serialized through the
// headless agent path and appended to one journal. Returns a process exit code
// after a clean shutdown.
int chat_daemon_run(Chat *c, const char *socket_override, const char *journal);

// Live dictation preview in the input line (tools/chat_voice_preview.c):
// begin snapshots the current line, show() renders base+partial in the UI
// (also usable as the on_partial callback), end() restores the base line
// without drawing so the caller can insert the final transcript in one frame.
void *chat_voice_preview_begin(LineEdit *e, ChatUI *ui);
void  chat_voice_preview_show(void *vp, const char *text);
void  chat_voice_preview_end(void *vp);
char *chat_voice_transcribe(const char *wav, const ChatConfig *cfg);
int chat_voice_asr_list(const ChatConfig *cfg);
int chat_voice_asr_pull(const ChatConfig *cfg, const char *model);

// Spoken replies (tools/chat_speak.c). The text side — markdown flattening
// and sentence splitting — lives in include/speech_text.h so the HTTP server
// cuts sentences the same way.
#include "speech_text.h"

// Queue a reply for background synthesis + playback: 0 queued, 1 busy or
// empty, -1 thread failure. Errors inside the worker go to stderr as "speak:".
int chat_speak_play(const ChatConfig *cfg, const char *text);
// Streaming reply speech: start cancels a previous stop, feed cuts raw model
// text at sentence boundaries and queues pieces while generation continues,
// end flushes the tail and returns how many pieces were queued (0 = silent).
int chat_speak_stream_start(const ChatConfig *cfg);
int chat_speak_stream_feed(const char *text, size_t len);
int chat_speak_stream_end(void);
int chat_speak_stop(void);          // 1 if something was playing or queued
int chat_speak_busy(void);
void chat_speak_wait(void);         // block until idle (one-shot mode)
void chat_speak_shutdown(void);     // stop and join the worker (safe twice)


// ---- shared chat state and helpers ----------------------------------------
// The frontend is split by responsibility (tools/chat_*.c).
// Chat and the helpers shared across modules live here; engine API stays in
// include/kepler.h.

// Interface language: commands and config keys stay in English; only the
// messages the user reads are switched.
const char *trc(const char *en, const char *ru);

// Transcript output and live UI state owned by chat.c.
int chat_log(const char *fmt, ...);
extern ChatUI *g_cui;
extern int g_ui_failed;
extern int g_headless;              // one-shot agent turn: notes/tools to stderr
int ui_on(void);
int chat_ctx(const Chat *c);

size_t utf8_floor(const char *s, size_t n);
void   model_short_name(const char *path, char *out, size_t cap);

// Prompt/window helpers shared with resume.
char *mode_rules_alloc(const Chat *c);
char *make_turn_prompt(Chat *c, const char *user, int first);
// Same, with an explicit timestamp for the time note. Replaying a journal
// passes the record's stored ts so the rebuilt prompt and KV snapshot match.
char *make_turn_prompt_at(Chat *c, const char *user, int first, time_t when);
char *make_tool_prompt(Chat *c, const ChatMsg *msgs, int n);
void  hist_add(Chat *c, const char *role, const char *text);
void  ctx_clear(Chat *c);

// Cross-thread guards for the conversation/journal state. Recursive so a
// locked public entry point can call another; no-ops cost a lock only while
// the TUI worker exists.
void chat_lock(void);
void chat_unlock(void);

// Model/engine opening shared by the synchronous startup and the background
// TUI loader (tools/chat_load.c). `err` receives one line without "chat: ".
int  chat_open_model(Chat *c, const char *model, int ctx,
                     char *err, size_t errcap);
int  chat_model_ready(const Chat *c);
void model_vision_env(Chat *c, const char *model);

// Responsive TUI worker (tools/chat_async.c): background model load, one
// generated turn at a time, queued user messages persisted beside the journal.
void chat_async_start(Chat *c);
void chat_async_stop(Chat *c);
void chat_async_request_model(Chat *c, const char *model, int ctx);
int  chat_async_queue_reload(Chat *c); // /resume switched the journal
void chat_async_submit(Chat *c, const char *line);
void chat_async_cancel(Chat *c);
void chat_async_request_apply(Chat *c);
int  chat_async_busy(const Chat *c);
int  chat_async_loading(const Chat *c);
int  chat_async_turn_busy(const Chat *c);
int  chat_async_in_worker(void);
int  chat_async_queue_len(const Chat *c);
int  chat_async_parked(const Chat *c);
void chat_async_status(Chat *c);
void chat_status_command(Chat *c);
void chat_async_resume(Chat *c);   // approval/deny: wake a parked worker

// Session tabs, /approve, /deny and the background session worker
// (tools/chat_tabs.c).
void chat_tabs_prestart(Chat *c);  // load tabs; restore active journal path
void chat_tabs_sync(Chat *c);      // current journal becomes active tab
void chat_tabs_update(Chat *c);    // refresh the TUI tab bar
void chat_tabs_command(Chat *c, const char *arg);
int  chat_tabs_resume(Chat *c, const char *arg);
int  resume_find_path(const char *arg, char *out, size_t cap);
void chat_approve_command(Chat *c);
void chat_deny_command(Chat *c);
void chat_tabs_on_exit(Chat *c);   // hand queued tabs to the runtime
void chat_tabs_free(Chat *c);
int  session_worker_run(Chat *c);

// Session journal, scrollback, snapshots and /resume (tools/chat_session.c).
void history_open(Chat *c);
// Open/create one explicit journal for a headless child session (no REPL).
void history_open_journal(Chat *c, const char *path);
void history_close(Chat *c);
void history_render(Chat *c);
// Swap the model/runtime underneath a live REPL: the frontend, transcript
// and journal stay, the engine is recreated and the history is re-prefilled.
// Returns 0 on success, 1 when the caller should re-exec (remote/unsupported),
// -1 when loading failed (the old runtime is restored when possible).
int  chat_engine_reload(Chat *c, const char *model, int ctx);
void history_live(Chat *c);
void history_after_scroll(Chat *c, int dir);
void journal_meta_write(Chat *c);
void sessions_command(Chat *c, const char *arg);
void sessions_auto_prune(Chat *c);
int  resume_session(Chat *c, char *arg);
int  resume_session_ex(Chat *c, char *arg, int quiet);
int  resume_initial_session(Chat *c);
int  session_rollback(Chat *c, const char *path, long long size);
long long session_journal_size(Chat *c);
void snapshot_save(Chat *c);
void snapshot_maybe_save(Chat *c);
void snapshot_forget(Chat *c);

// Terminal/TUI helpers (tools/chat_tui.c).
double now_ms(void);
extern volatile sig_atomic_t g_intr, g_winch;
extern int g_raw_on;
extern unsigned char g_in[4096];
extern size_t g_in_n, g_in_i;
extern int g_mouse_b, g_mouse_x, g_mouse_y, g_mouse_release;
extern void (*g_tui_idle)(void);   // periodic hook while waiting for keys
extern int g_mouse_drag, g_mouse_drag_x, g_mouse_drag_y;
extern CuiHit g_mouse_drag_hit;
extern int g_mouse_drag_item;
enum { KEY_MOUSE = -3, KEY_SHIFT_TAB = -4, KEY_CTRL_P = -5,
       KEY_PGUP = -6, KEY_PGDN = -7 };
int  term_raw(void);
void term_restore(void);
int  term_width(void);
int  term_rows(void);
void mouse_set(int on);
void mouse_force_off(void);
int  mouse_drag_event(void);
int  read_key(unsigned char *c);
int  key_timeout(unsigned char *c, int ms);
char *read_message_tty(Chat *c, const char *prompt);
void ui_thinking_start(void);
void ui_thinking_stop(void);
void ui_busy_text(const char *text);
void ui_voice_hint(const char *text);
void ui_footer_update(long gen, double tps);
void ui_write_out(const char *s, size_t n);
void ui_stream(CuiStyle st, const char *s, size_t n);
void ui_tool_line(const char *fmt, ...);
void ui_user_message(const char *s);

// Chat/panel/agent entry points shared with the TUI module.
void mode_switch(Chat *c, int m);
void speak_last(Chat *c);
void open_settings(Chat *c);
void update_command(Chat *c, int check_only, int confirm);

// Settings panel and model picker (tools/chat_panel.c).
extern int g_lang_ru;
int  same_model(const char *a, const char *b);
int  model_picker(Chat *c, char *out, size_t cap);
int  model_picker_startup(const char *dir, const char *current,
                          char *out, size_t cap);
void models_command(Chat *c);
int  settings_panel(ChatConfig *c, Chat *chat, int *saved);

// Dialog turn, generation loop and REPL (tools/chat_turn.c).
int  chat_pos(const Chat *c);
const char *chat_backend(const Chat *c);
const char *mode_name(int m);
const char *mode_prompt(int m);
int  local_tool(const char *name);
void ui_sync_mcp(Chat *c);
void warn_budget(Chat *c);
const char *last_answer(const Chat *c);
void print_stats(Chat *c, int ptok, double pms, int gtok, double gms, double ttfb);
void install_sigint(void);
int  handle_cmd(Chat *c, char *line);
void trim_tool_results(Chat *c, char **res, int n);
char *compact_build(Chat *c, const char *user, int *after);
extern double g_esc_armed_ms;
int  gen_esc_poll(Chat *c);
int  generate(Chat *c, const char *pre, int close_msg, int stream,
              int hold_markup, char **asst, size_t *shown,
              int *ptok, double *pms, int *gtok, double *gms, double *ttfb);
int  generate_remote(Chat *c, const char *pre, int stream, int hold_markup,
                     char **asst, size_t *shown,
                     int *ptok, double *pms, int *gtok, double *gms, double *ttfb);
void run_turn(Chat *c, const char *line);
// One-shot agent/plan turn without the REPL/TUI. Runs the same tool loop
// (policy, --allow-tools/--auto, --max-steps); on success out->answer is the
// final visible reply, on failure out->failed is 1 and out->error says why.
// out->actions records every tool call of the turn (timestamped) and
// out->spoken_answer is a concise flattened summary for TTS. Release all
// fields with headless_turn_free().
typedef struct {
    char *name;
    char *summary;
    int ok;
    long long at;
} HeadlessAction;

typedef struct {
    char *answer;
    char *spoken_answer;
    HeadlessAction *actions;
    int nactions;
    char *error;
    int failed;
    int ptok, gtok;              // token totals across the turn's rounds
    double prefill_ms, decode_ms, ttfb_ms;
} HeadlessTurn;
int  run_turn_headless(Chat *c, const char *line, HeadlessTurn *out);
void headless_turn_free(HeadlessTurn *out);
// Flatten markdown into a short speakable summary for TTS envelopes.
char *chat_spoken_summary(const char *answer);
void repl(Chat *c);

// Prompt/compaction/vision helpers (tools/chat_prompt.c).
int  feed_text(Chat *c, const char *text, int *ntok, double *ms);
int  vision_init(Chat *c);
void hist_drop_prefix(Chat *c, int n);

// Slash commands and mode/config (tools/chat_cmd.c); re-exec and self-update
// live in tools/chat_update.c.
extern const char *g_exe;
void cfg_from_chat(Chat *c);
void chat_apply_cfg(Chat *c);
void help(void);
void reexec_self(Chat *c, const char *model, int ctx);
void session_stats(Chat *c);
void hist_clear(Chat *c);
char *read_all_stdin(void);
void ngram_report(Chat *c);
void mcp_sync(Chat *c);
void mcp_offer(Chat *c);
void save_chat(Chat *c, const char *path);

void install_sigwinch(void);
void hist_push(Chat *c, const char *role, const char *text);
void update_found_cb(void *ctx, const char *latest);


#endif
