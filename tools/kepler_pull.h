// kepler_pull.h — model download command for the kepler CLI.
#ifndef KEPLER_PULL_H
#define KEPLER_PULL_H
#include "config.h"
int kepler_cmd_pull(const KeplerConfig *c, int argc, char **argv,
                    const char *home_dir, int json);
#endif
