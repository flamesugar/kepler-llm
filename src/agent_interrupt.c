// agent_interrupt.c — shared interrupt flag for blocking agent tools.
//
// Tools that spawn child processes poll this flag (set by the chat frontend
// or tests through agent_tools_set_interrupt) so Ctrl+C can stop them.
#include "agent_tools_internal.h"

static volatile sig_atomic_t *g_intr_flag;

volatile sig_atomic_t *agent_tools_interrupt_flag(void) { return g_intr_flag; }

void agent_tools_set_interrupt(volatile sig_atomic_t *flag) {
    g_intr_flag = flag;
}
