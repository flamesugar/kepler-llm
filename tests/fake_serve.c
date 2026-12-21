// fake_serve — minimal HTTP backend used by test_engine_cli's replica-pool
// case. It mimics the parts of tools/serve the engine supervisor touches:
// --model/--port/--ctx arguments, a listening HTTP port, KLLM_DEVICE in the
// environment and a clean exit on SIGTERM. Every request is answered with a
// small JSON body carrying the worker pid/port/device; a body containing
// "SLOW" delays the reply so least-busy routing across replicas is visible.
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t done;
static void on_signal(int sig) { (void)sig; done = 1; }

static void sleep_ms(long ms) {
    struct timespec ts = { ms / 1000, (ms % 1000) * 1000000L };
    while (nanosleep(&ts, &ts) && errno == EINTR) {}
}

static int write_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0) { if (errno == EINTR) continue; return -1; }
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

int main(int argc, char **argv) {
    int port = 0, ctx = 0;
    const char *model = "?";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
    }
    if (port <= 0) return 2;
    const char *dev = getenv("KLLM_DEVICE");
    if (!dev || !*dev) dev = "-";
    const char *logp = getenv("KEPLER_TEST_FAKE_SERVE_LOG");
    if (logp && *logp) {
        FILE *f = fopen(logp, "a");
        if (f) {
            fprintf(f, "pid=%d port=%d device=%s ctx=%d model=%s\n",
                    (int)getpid(), port, dev, ctx, model);
            fclose(f);
        }
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    int srv = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (srv < 0) return 3;
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = htons((unsigned short)port);
    if (bind(srv, (struct sockaddr *)&a, sizeof a) || listen(srv, 16)) {
        close(srv);
        return 4;
    }
    while (!done) {
        struct pollfd pfd = { srv, POLLIN, 0 };
        int pr = poll(&pfd, 1, 100);
        if (pr <= 0) continue;
        int c = accept(srv, NULL, NULL);
        if (c < 0) continue;
        char req[8192];
        size_t got = 0;
        size_t want = 0;
        int have_head = 0;
        while (got + 1 < sizeof req) {
            ssize_t r = read(c, req + got, sizeof req - 1 - got);
            if (r <= 0) break;
            got += (size_t)r;
            req[got] = 0;
            if (!have_head) {
                char *he = strstr(req, "\r\n\r\n");
                if (he) {
                    have_head = 1;
                    size_t hlen = (size_t)(he - req) + 4;
                    const char *cl = strstr(req, "Content-Length:");
                    if (!cl) cl = strstr(req, "content-length:");
                    size_t bl = cl ? (size_t)strtoul(cl + 15, NULL, 10) : 0;
                    want = hlen + bl;
                }
            }
            if (have_head && got >= want) break;
        }
        int slow = strstr(req, "SLOW") != NULL;
        if (slow) {
            for (int i = 0; i < 35 && !done; i++) sleep_ms(20);
        }
        if (!done) {
            char body[256];
            int bl = snprintf(body, sizeof body,
                              "{\"worker\":%d,\"port\":%d,\"device\":\"%s\",\"slow\":%s}\n",
                              (int)getpid(), port, dev, slow ? "true" : "false");
            char head[256];
            int hl = snprintf(head, sizeof head,
                              "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                              "Content-Length: %d\r\nConnection: close\r\n\r\n", bl);
            write_all(c, head, (size_t)hl);
            write_all(c, body, (size_t)bl);
        }
        close(c);
    }
    close(srv);
    return 0;
}
