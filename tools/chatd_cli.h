// chatd_cli.h — `kepler chatd` / `kepler ask` control commands for the
// persistent voice-agent daemon (tools/chat --daemon).
#ifndef KEPLER_CHATD_CLI_H
#define KEPLER_CHATD_CLI_H
#include "config.h"

int chatd_cli_cmd(KeplerConfig *c, int argc, char **argv, int json);
int kepler_ask_cmd(KeplerConfig *c, int argc, char **argv, int json);

#endif
