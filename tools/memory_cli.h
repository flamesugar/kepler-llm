// memory_cli.h — `kepler memory` frontend over the built-in local memory.
//
// The storage format, validation and export/import live in agent_memory.c.
// This module only parses argv, prints human/JSON results and handles
// confirmation for destructive commands, so the manager can edit memory
// without linking the agent tool layer.
#ifndef KLLM_MEMORY_CLI_H
#define KLLM_MEMORY_CLI_H

// `kepler memory <subcommand> ...`; argv[0] is the subcommand.
// `json` comes from the global --json flag. Returns a process exit code.
int memory_cmd(int argc, char **argv, int json);

#endif // KLLM_MEMORY_CLI_H
