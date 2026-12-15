// tool_guard.h — detect repeated tool calls inside one agent turn.
//
// The guard is intentionally per-turn: a call repeated in a later user turn is
// legitimate (the model may have new context). It only remembers exact
// name+arguments pairs and the result of the last successful run.
#ifndef TOOL_GUARD_H
#define TOOL_GUARD_H

typedef struct ToolGuard ToolGuard;

typedef enum {
    TOOL_GUARD_RUN = 0,   // execute the call
    TOOL_GUARD_REUSE,     // return the cached result, do not execute again
    TOOL_GUARD_STOP       // too many identical requests; stop the turn
} ToolGuardAction;

ToolGuard *tool_guard_new(void);
void tool_guard_free(ToolGuard *g);
void tool_guard_reset(ToolGuard *g);

// Called before a tool runs. On REUSE/STOP, `cached` points at the previous
// result (may be NULL) and `note` is a malloc'd message for the model; the
// caller frees `note`. `cached_ok` tells whether that result was a success.
ToolGuardAction tool_guard_begin(ToolGuard *g, const char *name, const char *args,
                                 const char **cached, int *cached_ok, char **note);

// Called after a RUN. A successful write_file invalidates earlier entries,
// because later reads or commands can now return different results.
void tool_guard_finish(ToolGuard *g, const char *name, const char *args,
                       const char *result, int ok);

// Record a call the user denied or that did not execute. Repeating the exact
// call returns the denial again instead of prompting the user over and over.
void tool_guard_block(ToolGuard *g, const char *name, const char *args,
                      const char *result);

// Forget every cached result after the workspace changed.
void tool_guard_invalidate(ToolGuard *g);

#endif
