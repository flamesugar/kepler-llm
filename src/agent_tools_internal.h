// agent_tools_internal.h — private seam between the local file/shell tools
// (agent_tools.c) and the screenshot capture backend (agent_shot.c).
#ifndef KLLM_AGENT_TOOLS_INTERNAL_H
#define KLLM_AGENT_TOOLS_INTERNAL_H
#include <signal.h>

// Frontend Ctrl-C flag owned by agent_tools.c.
volatile sig_atomic_t *agent_tools_interrupt_flag(void);

// Screenshot tool backend (agent_shot.c); called by agent_tool_run().
int agent_tool_screenshot(const char *args, char **out);

#endif
