#define _GNU_SOURCE
// chat_core.c — shared globals and small helpers for the chat frontend.
//
// Frontend-private: shared declarations live in chat_internal.h.
#include "clocksub.h"
#include "chat.h"
#include "chat_internal.h"
#include "agent_tools.h"
#include "chat_ui.h"
#include "oneshot.h"
#include "remote.h"
#include "runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <time.h>
#include <pthread.h>

#ifndef KEPLER_VERSION
#define KEPLER_VERSION "0.3.0"
#endif

// Recursive: hist_push() locks, then calls hist_add(); ctx_clear() locks and
// calls hist_clear(). Only the TUI worker and the command thread take it.
static pthread_mutex_t g_chat_mtx = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;
void chat_lock(void) { pthread_mutex_lock(&g_chat_mtx); }
void chat_unlock(void) { pthread_mutex_unlock(&g_chat_mtx); }

double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// Interface language. Commands and config keys stay in English; only the
// messages the user reads are switched. Kept as a small helper so every call
// site makes the two variants explicit and stays easy to review.
int g_lang_ru;
const char *trc(const char *en, const char *ru) {
    return g_lang_ru ? ru : en;
}

volatile sig_atomic_t g_intr;

static void on_sigint(int s) { (void)s; g_intr = 1; }

// ---- terminal UI -----------------------------------------------------------
// tools/chat keeps all screen state in src/chat_ui.c: the transcript is a list
// of blocks and every redraw paints a whole frame. Nothing prints directly to
// the terminal while the full-screen UI is on, so a finished answer cannot be
// re-printed over the lines that are already visible.
ChatUI *g_cui;
int g_ui_failed;
int g_headless;
volatile sig_atomic_t g_winch;

static void on_winch(int s) { (void)s; g_winch = 1; }
void install_sigwinch(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_winch;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGWINCH, &sa, NULL);
}

int ui_on(void) { return !g_ui_failed && g_cui && cui_on(g_cui); }


// Format into the transcript. Without the UI this is plain stdout, so pipes,
// one-shot prompts and --settings keep their old behaviour. Named chat_log()
// instead of redefining standard printf: the macro was easy to miss when
// reading the file and would silently change any future call here.
int chat_log(const char *fmt, ...) {
    va_list ap;
    // A headless agent turn keeps stdout for the final answer and sends
    // progress/notes (denied tools, budget warnings) to stderr, including in
    // --quiet / --format json where stdout is machine-readable.
    int capture = !g_headless && (oneshot_quiet_on() || oneshot_json_on());
    va_start(ap, fmt);
    int n = capture ? oneshot_vnote(fmt, ap)
                    : vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) return n;
    char stack[1024];
    char *buf = (size_t)n + 1 <= sizeof stack ? stack : malloc((size_t)n + 1);
    if (!buf) return n;
    va_start(ap, fmt);
    vsnprintf(buf, (size_t)n + 1, fmt, ap);
    va_end(ap);
    if (ui_on()) cui_note(g_cui, CUI_NOTE, "%s", buf);
    else if (g_headless) { fputs(buf, stderr); fflush(stderr); }
    else if (capture) oneshot_note(buf, (size_t)n);
    else fputs(buf, stdout);
    if (buf != stack) free(buf);
    return n;
}

// While the model is generating, the terminal stays in raw mode but the line
// editor is not reading. A lone Esc arms the stop, a second Esc within 1.5 s
// sets g_intr (the same path as Ctrl-C); other keys are left for the line
// editor and arrow/mouse sequences are dropped. Defined after read_key.
double g_esc_armed_ms;

int gen_esc_poll(Chat *c);

// Model identity and context size come from either the local runtime or the
// remote engine. Keeping the two behind helpers avoids a second code path for
// every status line and limit check.
// The worker swaps c->rt/c->rem while the main thread may /status or open
// /settings, so every reader takes the same lock as chat_open_model().
int chat_ctx(const Chat *c) {
    chat_lock();
    int v = c->rem ? remote_ctx(c->rem) : (c->rt ? rt_n_ctx(c->rt) : 0);
    chat_unlock();
    return v;
}
int chat_pos(const Chat *c) {
    chat_lock();
    int v = c->rem ? remote_pos(c->rem) : (c->rt ? rt_pos(c->rt) : 0);
    chat_unlock();
    return v;
}
const char *chat_backend(const Chat *c) {
    chat_lock();
    const char *b = c->rem ? "remote" : (c->rt && rt_gpu_active(c->rt) ? "gpu" : "cpu");
    chat_unlock();
    return b;
}

const char *mode_name(int m) {
    return m == MODE_AGENT ? "agent" : m == MODE_PLAN ? "plan" : "chat";
}

const char *mode_prompt(int m) {
    return m == MODE_AGENT ? "agent> " : m == MODE_PLAN ? "plan> " : "> ";
}

// Bind the tool list to the mode. Call after loading the model and on /mode.
// Chat mode has no tools, so it must not pay for the schemas in every prompt
// (~500 tokens for the local set). Agent mode adds the configured MCP tools;
// plan mode stays on the local read-only subset.
int local_tool(const char *name) {
    AgentToolSet all = agent_tools(0);
    for (int i = 0; i < all.n; i++)
        if (!strcmp(all.v[i].name, name)) return 1;
    return 0;
}

void install_sigint(void) {
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint; sigemptyset(&sa.sa_mask); sa.sa_flags = 0;
    sigaction(SIGINT, &sa, NULL);
}

const char *g_exe;
