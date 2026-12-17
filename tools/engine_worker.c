// engine_worker.c (tool) — internal engine worker listening on a Unix socket.
//
// The supervisor/chat spawns this process for model isolation later; it is
// not part of the installed user-facing CLI yet. One connection is served,
// then the process exits.
#include "engine_worker.h"

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

int main(int argc, char **argv) {
    const char *path = NULL;
    int inherited_fd = -1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--listen") && i + 1 < argc) path = argv[++i];
        else if (!strcmp(argv[i], "--fd") && i + 1 < argc) {
            inherited_fd = atoi(argv[++i]);
            if (inherited_fd < 0) {
                fprintf(stderr, "engine_worker: bad --fd\n");
                return 2;
            }
        } else {
            fprintf(stderr, "usage: %s --listen /path/to/socket | --fd N\n",
                    argv[0]);
            return 2;
        }
    }
    signal(SIGPIPE, SIG_IGN);
    if (inherited_fd >= 0) {
        char err[512];
        int rc = engine_worker_serve(inherited_fd, err, sizeof err);
        if (rc) fprintf(stderr, "engine_worker: %s\n", err);
        close(inherited_fd);
        return rc ? 1 : 0;
    }
    if (!path || !*path) {
        fprintf(stderr, "usage: %s --listen /path/to/socket | --fd N\n", argv[0]);
        return 2;
    }
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof sa.sun_path) {
        fprintf(stderr, "engine_worker: socket path too long\n");
        return 2;
    }
    snprintf(sa.sun_path, sizeof sa.sun_path, "%s", path);

    int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (lfd < 0) { perror("engine_worker: socket"); return 1; }
    unlink(path);
    if (bind(lfd, (struct sockaddr *)&sa, sizeof sa) < 0) {
        perror("engine_worker: bind");
        close(lfd);
        return 1;
    }
    if (listen(lfd, 1) < 0) {
        perror("engine_worker: listen");
        close(lfd);
        unlink(path);
        return 1;
    }
    int fd = accept(lfd, NULL, NULL);
    if (fd < 0) {
        perror("engine_worker: accept");
        close(lfd);
        unlink(path);
        return 1;
    }
    char err[512];
    int rc = engine_worker_serve(fd, err, sizeof err);
    if (rc) fprintf(stderr, "engine_worker: %s\n", err);
    close(fd);
    close(lfd);
    unlink(path);
    return rc ? 1 : 0;
}
