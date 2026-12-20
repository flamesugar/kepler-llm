// queue_cli.h — `kepler queue` frontend for the persistent task queue.
//
// The queue store, retry/backoff logic, output capture and worker lock live in
// agent_queue.c. This module parses argv, formats human/JSON output and keeps
// the CLI surface small enough to embed in the daemon loop.
#ifndef KLLM_QUEUE_CLI_H
#define KLLM_QUEUE_CLI_H

// `kepler queue <subcommand> ...`; argv[0] is the subcommand.
// `json` comes from the global --json flag. Returns a process exit code.
int queue_cmd(int argc, char **argv, int json);

#endif // KLLM_QUEUE_CLI_H
