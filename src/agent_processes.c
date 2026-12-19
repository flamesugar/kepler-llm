// agent_processes.c — native process listing and signalling for the agent.
//
// The listing reads /proc directly and reports the largest resident sets;
// signals use kill(2) with a positive PID, never a shell. PID 1 and the
// assistant's own process are refused.
#include "agent_tools_internal.h"
#include "kl_util.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

typedef struct {
    long pid;
    unsigned long long rss_kb;
    char comm[96];
} ProcEntry;

typedef struct {
    char *p;
    size_t n, cap;
} PBuf;

static void pb_add(PBuf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 512;
        while (nc < b->n + n + 1) nc *= 2;
        char *np = realloc(b->p, nc);
        if (!np) return;
        b->p = np;
        b->cap = nc;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

static void pb_line(PBuf *b, const char *fmt, ...) {
    va_list ap, cp;
    va_start(ap, fmt);
    va_copy(cp, ap);
    int need = vsnprintf(NULL, 0, fmt, cp);
    va_end(cp);
    if (need > 0) {
        char *tmp = malloc((size_t)need + 1);
        if (tmp) {
            vsnprintf(tmp, (size_t)need + 1, fmt, ap);
            pb_add(b, tmp, (size_t)need);
            free(tmp);
        }
    }
    va_end(ap);
}

static void trim_tail(char *s) {
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' ||
                 s[n - 1] == ' ' || s[n - 1] == '\t'))
        s[--n] = 0;
}

static void clean_comm(const char *in, char *out, size_t cap) {
    size_t n = 0;
    for (const unsigned char *p = (const unsigned char *)in; *p && n + 1 < cap; p++) {
        unsigned char c = *p;
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        else if (c < 0x20 || c == 0x7f) c = '?';
        out[n++] = (char)c;
    }
    out[n] = 0;
    trim_tail(out);
}

static int cmp_proc(const void *a, const void *b) {
    const ProcEntry *x = a, *y = b;
    if (x->rss_kb != y->rss_kb)
        return x->rss_kb < y->rss_kb ? 1 : -1;
    if (x->pid != y->pid) return x->pid < y->pid ? -1 : 1;
    return 0;
}

static int read_proc_entry(const char *dir, ProcEntry *e) {
    char path[PATH_MAX], line[512];
    if (snprintf(path, sizeof path, "/proc/%s/status", dir) >= (int)sizeof path)
        return -1;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char name[96] = "";
    unsigned long long rss = 0;
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "Name:", 5)) {
            char *p = line + 5;
            while (*p == ' ' || *p == '\t') p++;
            trim_tail(p);
            clean_comm(p, name, sizeof name);
        } else if (!strncmp(line, "VmRSS:", 6)) {
            unsigned long long v = 0;
            if (sscanf(line + 6, "%llu", &v) == 1) rss = v;
        }
    }
    fclose(f);
    memset(e, 0, sizeof *e);
    e->pid = strtol(dir, NULL, 10);
    e->rss_kb = rss;
    if (name[0]) snprintf(e->comm, sizeof e->comm, "%s", name);
    else snprintf(e->comm, sizeof e->comm, "[%ld]", e->pid);
    return 0;
}

int agent_list_processes(int limit, char **out) {
    if (out) *out = NULL;
    if (!out) return -1;
    if (limit <= 0) limit = 10;
    if (limit > 100) limit = 100;
    DIR *d = opendir("/proc");
    if (!d) {
        *out = kl_asprintf("ERROR: cannot read /proc: %s", strerror(errno));
        return -1;
    }
    ProcEntry *arr = NULL;
    int n = 0, cap = 0;
    struct dirent *de;
    while ((de = readdir(d))) {
        if (!isdigit((unsigned char)de->d_name[0])) continue;
        int numeric = 1;
        for (const char *p = de->d_name; *p; p++)
            if (!isdigit((unsigned char)*p)) { numeric = 0; break; }
        if (!numeric) continue;
        ProcEntry e;
        if (read_proc_entry(de->d_name, &e) != 0) continue;
        if (n >= cap) {
            int nc = cap ? cap * 2 : 64;
            ProcEntry *na = realloc(arr, (size_t)nc * sizeof *na);
            if (!na) break;
            arr = na;
            cap = nc;
        }
        arr[n++] = e;
    }
    closedir(d);
    if (n > 1) qsort(arr, (size_t)n, sizeof *arr, cmp_proc);
    int shown = n < limit ? n : limit;
    PBuf b = {0};
    pb_line(&b, "processes: %d total, top %d by memory\n", n, shown);
    for (int i = 0; i < shown; i++)
        pb_line(&b, "%7ld  %9.1f MiB  %s\n", arr[i].pid,
                (double)arr[i].rss_kb / 1024.0, arr[i].comm);
    free(arr);
    if (!b.p) {
        *out = strdup("ERROR: out of memory");
        return -1;
    }
    trim_tail(b.p);
    *out = b.p;
    return 0;
}

static int read_comm(long pid, char *out, size_t cap) {
    char path[64], line[256];
    out[0] = 0;
    if (snprintf(path, sizeof path, "/proc/%ld/comm", pid) >= (int)sizeof path)
        return -1;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    if (fgets(line, sizeof line, f)) {
        trim_tail(line);
        clean_comm(line, out, cap);
    }
    fclose(f);
    return out[0] ? 0 : -1;
}

int agent_kill_process(long pid, const char *signal_name, char **out, char **err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (pid <= 1 || pid > INT_MAX) {
        if (err) *err = strdup("kill_process needs a pid greater than 1");
        return -1;
    }
    if (pid == (long)getpid()) {
        if (err) *err = strdup("refusing to kill the assistant process itself");
        return -1;
    }
    int sig = SIGTERM;
    const char *sname = "SIGTERM";
    if (!signal_name || !*signal_name || !strcmp(signal_name, "term") ||
        !strcmp(signal_name, "sigterm")) {
        sig = SIGTERM;
        sname = "SIGTERM";
    } else if (!strcmp(signal_name, "kill") || !strcmp(signal_name, "sigkill")) {
        sig = SIGKILL;
        sname = "SIGKILL";
    } else {
        if (err) *err = kl_asprintf("unsupported signal \"%s\" (use term or kill)",
                                    signal_name);
        return -1;
    }
    char comm[128];
    int have_comm = read_comm(pid, comm, sizeof comm) == 0;
    if (kill((pid_t)pid, sig) != 0) {
        if (err) {
            if (errno == ESRCH)
                *err = kl_asprintf("no such process: PID %ld", pid);
            else if (errno == EPERM)
                *err = kl_asprintf("permission denied to signal PID %ld", pid);
            else
                *err = kl_asprintf("kill(%ld) failed: %s", pid, strerror(errno));
        }
        return -1;
    }
    if (out) {
        if (have_comm) *out = kl_asprintf("Sent %s to PID %ld (%s).", sname, pid, comm);
        else *out = kl_asprintf("Sent %s to PID %ld.", sname, pid);
    }
    return 0;
}
