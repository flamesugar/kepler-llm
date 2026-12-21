// agent_desktop_dir.c — XDG desktop directory lookup shared by tools and policy.
#include "agent_tools.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

// Resolve ~/Desktop (the configured XDG desktop, not necessarily ~/Desktop)
// and expose it to the prompt so the model does not invent a path.
int agent_desktop_dir(char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    out[0] = 0;
    const char *home = getenv("HOME");
    if (!home || !*home) return -1;
    char cfg[PATH_MAX];
    if (snprintf(cfg, sizeof cfg, "%s/.config/user-dirs.dirs", home) < (int)sizeof cfg) {
        FILE *f = fopen(cfg, "r");
        if (f) {
            char line[1024];
            while (fgets(line, sizeof line, f)) {
                char *p = line;
                while (*p == ' ' || *p == '\t') p++;
                if (strncmp(p, "XDG_DESKTOP_DIR=", 16) != 0) continue;
                p += 16;
                while (*p == ' ' || *p == '\t') p++;
                size_t n = strlen(p);
                while (n > 0 && (p[n - 1] == '\n' || p[n - 1] == '\r' ||
                                 p[n - 1] == ' ' || p[n - 1] == '\t')) p[--n] = 0;
                if (n >= 2 && p[0] == '"' && p[n - 1] == '"') { p[n - 1] = 0; p++; }
                else if (n >= 2 && p[0] == '\'' && p[n - 1] == '\'') { p[n - 1] = 0; p++; }
                char val[PATH_MAX];
                if (!strncmp(p, "$HOME", 5)) {
                    if (snprintf(val, sizeof val, "%s%s", home, p + 5) >= (int)sizeof val)
                        continue;
                } else if (p[0] == '/') {
                    snprintf(val, sizeof val, "%s", p);
                } else continue;
                if (val[0]) {
                    snprintf(out, cap, "%s", val);
                    fclose(f);
                    return 0;
                }
            }
            fclose(f);
        }
    }
    const char *cands[2];
    char a[PATH_MAX], b[PATH_MAX];
    snprintf(a, sizeof a, "%s/Desktop", home);
    snprintf(b, sizeof b, "%s/Рабочий стол", home);
    cands[0] = a; cands[1] = b;
    for (int i = 0; i < 2; i++) {
        struct stat st;
        if (stat(cands[i], &st) == 0 && S_ISDIR(st.st_mode)) {
            snprintf(out, cap, "%s", cands[i]);
            return 0;
        }
    }
    snprintf(out, cap, "%s/Desktop", home);
    return 0;
}

