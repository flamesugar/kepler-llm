// planner_serve.h — local interactive web UI for `kepler planner --serve`.
// Loopback-only HTTP server plus a testable connection handler.
#ifndef PLANNER_SERVE_H
#define PLANNER_SERVE_H
#include <signal.h>

// Serve the interactive planner on 127.0.0.1:port until SIGINT/SIGTERM.
// Port 0 lets the OS choose a free port; the actual URL is printed.
// Returns 0 on clean shutdown, 1 if the socket cannot be bound.
int planner_serve_run(int port, int json);

// Handle one accepted HTTP connection (test seam). `csrf` is the form token
// accepted by POST actions; `stop` may be NULL or point at a shutdown flag.
int planner_serve_conn(int fd, const char *csrf, const volatile sig_atomic_t *stop);

#endif
