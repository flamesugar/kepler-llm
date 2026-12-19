// agent_sysinfo.c — read-only native system facts for the local agent.
//
// Everything here comes from uname(2), /proc, statvfs(3) and sysfs; no
// external helpers are involved. Values are best-effort: a section that is
// unavailable on this host is omitted instead of guessed.
#include "agent_tools_internal.h"
#include "kl_util.h"

#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/statvfs.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

typedef struct {
    char *p;
    size_t n, cap;
} SBuf;

static void sb_add(SBuf *b, const char *s, size_t n) {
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

static void sb_line(SBuf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list cp;
    va_copy(cp, ap);
    int need = vsnprintf(NULL, 0, fmt, cp);
    va_end(cp);
    if (need > 0) {
        char *tmp = malloc((size_t)need + 1);
        if (tmp) {
            vsnprintf(tmp, (size_t)need + 1, fmt, ap);
            sb_add(b, tmp, (size_t)need);
            free(tmp);
        }
    }
    va_end(ap);
}

static void trim_tail(char *s) {
    if (!s) return;
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' ||
                 s[n - 1] == ' ' || s[n - 1] == '\t'))
        s[--n] = 0;
}

static void trim_head(char **s) {
    while (**s == ' ' || **s == '\t') (*s)++;
}

static int read_first_line(const char *path, char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    out[0] = 0;
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int ok = fgets(out, (int)cap, f) != NULL;
    fclose(f);
    if (!ok) return -1;
    trim_tail(out);
    return 0;
}

static void fmt_size(unsigned long long bytes, char *out, size_t cap) {
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const double tib = gib * 1024.0;
    if (bytes >= (unsigned long long)(1024.0 * 1024.0 * 1024.0 * 1024.0))
        snprintf(out, cap, "%.1f TiB", (double)bytes / tib);
    else if (bytes >= 1024ULL * 1024 * 1024)
        snprintf(out, cap, "%.1f GiB", (double)bytes / gib);
    else
        snprintf(out, cap, "%.0f MiB", (double)bytes / (1024.0 * 1024.0));
}

static int read_uptime(long *secs) {
    char buf[128];
    if (read_first_line("/proc/uptime", buf, sizeof buf) != 0) return -1;
    char *end = NULL;
    double v = strtod(buf, &end);
    if (end == buf || v < 0) return -1;
    *secs = (long)v;
    return 0;
}

static int read_load(double *a, double *b, double *c) {
    char buf[128];
    if (read_first_line("/proc/loadavg", buf, sizeof buf) != 0) return -1;
    return sscanf(buf, "%lf %lf %lf", a, b, c) == 3 ? 0 : -1;
}

static int read_cpu_model(char *out, size_t cap) {
    out[0] = 0;
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return -1;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        const char *keys[] = { "model name", "Processor", "Hardware" };
        for (size_t i = 0; i < sizeof keys / sizeof keys[0]; i++) {
            size_t kl = strlen(keys[i]);
            if (!strncmp(line, keys[i], kl)) {
                char *colon = strchr(line, ':');
                if (colon) {
                    char *v = colon + 1;
                    trim_head(&v);
                    trim_tail(v);
                    if (*v) {
                        snprintf(out, cap, "%s", v);
                        fclose(f);
                        return 0;
                    }
                }
            }
        }
    }
    fclose(f);
    return -1;
}

static void add_memory(SBuf *b) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return;
    unsigned long long mem_total = 0, mem_avail = 0, mem_free = 0;
    unsigned long long swap_total = 0, swap_free = 0;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        char key[64];
        unsigned long long val = 0;
        char unit[16] = "";
        if (sscanf(line, "%63[^:]: %llu %15s", key, &val, unit) < 2) continue;
        if (!strcmp(key, "MemTotal")) mem_total = val;
        else if (!strcmp(key, "MemAvailable")) mem_avail = val;
        else if (!strcmp(key, "MemFree")) mem_free = val;
        else if (!strcmp(key, "SwapTotal")) swap_total = val;
        else if (!strcmp(key, "SwapFree")) swap_free = val;
    }
    fclose(f);
    if (!mem_total) return;
    if (!mem_avail) mem_avail = mem_free;
    char total[32], used[32], avail[32];
    fmt_size(mem_total * 1024ULL, total, sizeof total);
    fmt_size((mem_total > mem_avail ? mem_total - mem_avail : 0) * 1024ULL,
             used, sizeof used);
    fmt_size(mem_avail * 1024ULL, avail, sizeof avail);
    sb_line(b, "memory: %s total, %s used, %s available\n", total, used, avail);
    if (swap_total) {
        char st[32], su[32];
        fmt_size(swap_total * 1024ULL, st, sizeof st);
        fmt_size((swap_total > swap_free ? swap_total - swap_free : 0) * 1024ULL,
                 su, sizeof su);
        sb_line(b, "swap: %s total, %s used\n", st, su);
    }
}

static void add_disk(SBuf *b) {
    const char *home = getenv("HOME");
    const char *path = (home && *home) ? home : ".";
    struct statvfs vfs;
    if (statvfs(path, &vfs) != 0) return;
    unsigned long long total = (unsigned long long)vfs.f_frsize * vfs.f_blocks;
    unsigned long long freeb = (unsigned long long)vfs.f_frsize * vfs.f_bavail;
    char t[32], f[32];
    fmt_size(total, t, sizeof t);
    fmt_size(freeb, f, sizeof f);
    sb_line(b, "disk %s: %s total, %s free\n", path, t, f);
}

static void add_battery(SBuf *b) {
    DIR *d = opendir("/sys/class/power_supply");
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d))) {
        if (de->d_name[0] == '.') continue;
        char path[PATH_MAX], type[32];
        snprintf(path, sizeof path, "/sys/class/power_supply/%s/type", de->d_name);
        if (read_first_line(path, type, sizeof type) != 0 ||
            strcmp(type, "Battery") != 0)
            continue;
        char capbuf[64], status[64] = "";
        snprintf(path, sizeof path, "/sys/class/power_supply/%s/capacity",
                 de->d_name);
        if (read_first_line(path, capbuf, sizeof capbuf) != 0) continue;
        char *end = NULL;
        long pct = strtol(capbuf, &end, 10);
        if (end == capbuf || pct < 0 || pct > 100) continue;
        snprintf(path, sizeof path, "/sys/class/power_supply/%s/status",
                 de->d_name);
        if (read_first_line(path, status, sizeof status) != 0) status[0] = 0;
        sb_line(b, "battery: %ld%% (%s)\n", pct,
                status[0] ? status : "unknown");
        break;
    }
    closedir(d);
}

int agent_system_info(char **out) {
    if (out) *out = NULL;
    if (!out) return -1;
    struct utsname u;
    if (uname(&u) != 0) {
        *out = kl_asprintf("ERROR: uname failed: %s", strerror(errno));
        return -1;
    }
    SBuf b = {0};
    sb_line(&b, "host: %s\n", u.nodename);
    sb_line(&b, "os: %s %s\n", u.sysname, u.machine);
    sb_line(&b, "kernel: %s\n", u.release);
    long up = 0;
    if (read_uptime(&up) == 0) {
        long days = up / 86400, hours = (up % 86400) / 3600;
        long mins = (up % 3600) / 60, secs = up % 60;
        if (days > 0) sb_line(&b, "uptime: %ldd %ldh %ldm\n", days, hours, mins);
        else if (hours > 0) sb_line(&b, "uptime: %ldh %ldm\n", hours, mins);
        else sb_line(&b, "uptime: %ldm %lds\n", mins, secs);
    }
    double l1 = 0, l2 = 0, l3 = 0;
    if (read_load(&l1, &l2, &l3) == 0)
        sb_line(&b, "load: %.2f %.2f %.2f\n", l1, l2, l3);
    char cpu[256];
    if (read_cpu_model(cpu, sizeof cpu) == 0) sb_line(&b, "cpu: %s\n", cpu);
    add_memory(&b);
    add_disk(&b);
    add_battery(&b);
    time_t now = time(NULL);
    struct tm tmv;
    char when[64] = "";
    if (localtime_r(&now, &tmv) && strftime(when, sizeof when,
                                            "%Y-%m-%d %H:%M:%S %Z", &tmv) > 0)
        sb_line(&b, "time: %s\n", when);
    if (!b.p) {
        *out = strdup("ERROR: out of memory");
        return -1;
    }
    trim_tail(b.p);
    *out = b.p;
    return 0;
}
