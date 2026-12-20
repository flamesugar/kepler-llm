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

typedef struct {
    int running, pid, port;
    char state[32];
    char model[300];
    char model_path[1024];
    char default_model[1024];
    char default_name[300];
} EngineInfo;

// Query the resident engine's control API. Returns 1 when the engine process
// is running (fields may stay empty if it did not answer), 0 otherwise.
int kepler_engine_info(EngineInfo *out);
// Ask a running engine to change its default model. 0 = no engine, 1 = ok,
// -1 = the engine rejected the change or did not answer.
int kepler_engine_set_default(const char *path);

int kepler_cmd_run(KeplerConfig *c, const char *arg, int argc, char **argv, int force_chat);
int kepler_cmd_start(KeplerConfig *c, int argc, char **argv);
int kepler_cmd_serve(KeplerConfig *c, int argc, char **argv);
int kepler_cmd_unload(const char *model_arg);
int kepler_cmd_ps(void);
int kepler_cmd_stop(const char *name);

#endif
