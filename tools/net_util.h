// net_util.h — small loopback socket helpers shared by the local frontends.
#ifndef KEPLER_NET_UTIL_H
#define KEPLER_NET_UTIL_H

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <string.h>

static inline int ku_port_free(int port) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return 0;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((unsigned short)port);
    int ok = bind(s, (struct sockaddr *)&a, sizeof a) == 0;
    close(s);
    return ok;
}

static inline int ku_pick_port(int start) {
    for (int p = start; p < start + 200; p++)
        if (ku_port_free(p)) return p;
    return -1;
}

// A client that opens a connection and dribbles bytes must not pin the
// accept loop forever. Reads (header + body) time out at 30 s; writes get a
// longer budget so a slow reader can still drain a streamed answer.
static inline void ku_sock_timeouts(int fd) {
    struct timeval rv = { 30, 0 }, sv = { 60, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rv, sizeof rv);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &sv, sizeof sv);
}

#endif
