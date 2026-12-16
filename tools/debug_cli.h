// debug_cli.h — `kepler debug paths|config|agents` (manager CLI helpers).
//
// Kept out of tools/kepler.c: these commands only report state, do not load a
// model, and are useful in bug reports. Output is either a short table or one
// JSON object with --json, mirroring `opencode debug`.
#ifndef KLLM_DEBUG_CLI_H
#define KLLM_DEBUG_CLI_H

#include "config.h"

// argv points after the subcommand ("paths", "config" or "agents").
// c is the already-loaded kepler.conf; json is the global --json flag.
int debug_cmd(int argc, char **argv, const KeplerConfig *c, int json);

#endif // KLLM_DEBUG_CLI_H
