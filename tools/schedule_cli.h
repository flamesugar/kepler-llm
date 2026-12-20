// schedule_cli.h — `kepler schedule` and `kepler daemon` frontends.
//
// The reminder store, repeat/catch-up logic and notification delivery live
// in agent_schedule.c. This module parses argv, formats human/JSON results
// and runs the foreground daemon loop around agent_schedule_run().
#ifndef KLLM_SCHEDULE_CLI_H
#define KLLM_SCHEDULE_CLI_H

// `kepler schedule <subcommand> ...`; argv[0] is the subcommand.
// `json` comes from the global --json flag. Returns a process exit code.
int schedule_cmd(int argc, char **argv, int json);

// `kepler daemon [--interval SEC] [--speak] [--json]`; foreground loop.
int schedule_daemon_cmd(int argc, char **argv, int json);

// `kepler planner [--month YYYY-MM] [--out FILE] [--open] [--json]`;
// self-contained HTML dashboard of reminders, triggers, queue and history.
int planner_cmd(int argc, char **argv, int json);

#endif // KLLM_SCHEDULE_CLI_H
