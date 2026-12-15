// test_tool_guard — policy for repeated tool calls, CPU only.
#include "tool_guard.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void check(int cond, const char *what) {
    printf("%-58s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) failures++;
}

static ToolGuardAction begin(ToolGuard *g, const char *name, const char *args,
                             const char **cached, int *cached_ok, char **note) {
    return tool_guard_begin(g, name, args, cached, cached_ok, note);
}

int main(void) {
    ToolGuard *g = tool_guard_new();
    const char *cached = NULL;
    int cached_ok = 0;
    char *note = NULL;

    check(g != NULL, "guard: allocates");
    check(begin(g, "read_file", "{\"path\":\"a\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_RUN && !cached && !note,
          "guard: first call runs");
    tool_guard_finish(g, "read_file", "{\"path\":\"a\"}", "line 1", 1);

    check(begin(g, "read_file", "{\"path\":\"a\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_REUSE &&
              cached && !strcmp(cached, "line 1") && cached_ok &&
              note && strstr(note, "already ran"),
          "guard: identical success is reused");
    free(note); note = NULL;

    check(begin(g, "read_file", "{\"path\":\"a\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_STOP && note && strstr(note, "stopped"),
          "guard: third request stops the turn");
    free(note); note = NULL;

    // A different argument is a different call.
    check(begin(g, "read_file", "{\"path\":\"b\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_RUN,
          "guard: different arguments run");
    tool_guard_finish(g, "read_file", "{\"path\":\"b\"}", "line 2", 1);

    // Failures may be retried, but not forever.
    tool_guard_reset(g);
    check(begin(g, "run_command", "{\"command\":\"x\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_RUN, "guard: failing call first run");
    tool_guard_finish(g, "run_command", "{\"command\":\"x\"}", "error", 0);
    check(begin(g, "run_command", "{\"command\":\"x\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_RUN, "guard: failure retried once");
    tool_guard_finish(g, "run_command", "{\"command\":\"x\"}", "error", 0);
    check(begin(g, "run_command", "{\"command\":\"x\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_RUN, "guard: failure retried twice");
    tool_guard_finish(g, "run_command", "{\"command\":\"x\"}", "error", 0);
    check(begin(g, "run_command", "{\"command\":\"x\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_STOP,
          "guard: repeated failure stops");

    // A successful write invalidates old observations.
    tool_guard_reset(g);
    begin(g, "read_file", "{\"path\":\"a\"}", &cached, &cached_ok, &note);
    tool_guard_finish(g, "read_file", "{\"path\":\"a\"}", "old", 1);
    check(begin(g, "write_file", "{\"path\":\"a\",\"content\":\"new\"}",
                &cached, &cached_ok, &note) == TOOL_GUARD_RUN,
          "guard: write runs");
    tool_guard_finish(g, "write_file", "{\"path\":\"a\",\"content\":\"new\"}",
                      "wrote 3 bytes", 1);
    check(begin(g, "read_file", "{\"path\":\"a\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_RUN,
          "guard: write invalidates earlier reads");
    check(begin(g, "write_file", "{\"path\":\"a\",\"content\":\"new\"}",
                &cached, &cached_ok, &note) == TOOL_GUARD_REUSE,
          "guard: identical write is reused");

    // A denied call must replay the denial rather than prompt/execute again.
    tool_guard_reset(g);
    check(begin(g, "run_command", "{\"command\":\"rm x\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_RUN, "guard: denied call begins as run");
    tool_guard_block(g, "run_command", "{\"command\":\"rm x\"}",
                     "ERROR: the user denied this tool call.");
    check(begin(g, "run_command", "{\"command\":\"rm x\"}", &cached, &cached_ok, &note)
              == TOOL_GUARD_REUSE && cached && strstr(cached, "denied") &&
              !cached_ok && note && strstr(note, "denied"),
          "guard: denied call is reused without re-running");
    free(note); note = NULL;

    free(note);
    tool_guard_free(g);
    printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "all tool_guard checks passed",
           failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
