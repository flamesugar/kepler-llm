// kepler_internal.h — private helpers shared by the kepler CLI frontend
// (kepler.c) and its process/daemon commands (kepler_runs.c).
#ifndef KEPLER_INTERNAL_H
#define KEPLER_INTERNAL_H
#include "config.h"
#include <stddef.h>

extern int g_json;

const char *kepler_home(void);
char *kepler_resolve_model(const KeplerConfig *c, const char *arg, int pick);
void kepler_sibling_bin(const char *name, char *out, size_t cap);

int kepler_cmd_run(KeplerConfig *c, const char *arg, int argc, char **argv, int force_chat);
int kepler_cmd_start(KeplerConfig *c, int argc, char **argv);
int kepler_cmd_ps(void);
int kepler_cmd_stop(const char *name);

#endif
