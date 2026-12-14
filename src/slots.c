// slots.c — see slots.h. One file per loaded model, no daemon.
//
// The files use the same "key=value" shape as the run registry in
// tools/kepler.c: easy to write without a JSON dependency, still trivially
// readable with grep. Writes go to a .tmp file and are renamed into place, so
// a reader never sees half a descriptor.
#include "slots.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

static long long real_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (long long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void mkdir_p(const char *path) {
    char tmp[SLOT_PATH_MAX];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        mkdir(tmp, 0755);
        *p = '/';
    }
    mkdir(tmp, 0755);
}

int slot_dir(char *out, size_t cap) {
    if (!out || cap == 0) return -1;
    const char *rt = getenv("XDG_RUNTIME_DIR");
    if (rt && *rt) {
        int n = snprintf(out, cap, "%s/kepler/slots", rt);
        return n > 0 && (size_t)n < cap ? 0 : -1;
    }
    const char *cache = getenv("XDG_CACHE_HOME");
    if (cache && *cache) {
        int n = snprintf(out, cap, "%s/kepler/slots", cache);
        return n > 0 && (size_t)n < cap ? 0 : -1;
    }
    const char *home = getenv("HOME");
    if (home && *home) {
        int n = snprintf(out, cap, "%s/.cache/kepler/slots", home);
        return n > 0 && (size_t)n < cap ? 0 : -1;
    }
    int n = snprintf(out, cap, "/tmp/kepler-%ld/slots", (long)getuid());
    return n > 0 && (size_t)n < cap ? 0 : -1;
}

static void clean_tag(const char *in, char *out, size_t cap) {
    size_t j = 0;
    for (const char *p = in; p && *p && j + 1 < cap; p++) {
        unsigned char c = (unsigned char)*p;
        out[j++] = (isalnum(c) || c == '-' || c == '_') ? (char)c : '_';
    }
    out[j] = 0;
    if (!j) snprintf(out, cap, "slot");
}

// Field 22 of /proc/<pid>/stat: the boot-relative start time. Two processes
// that share a pid have different start times, so a recycled pid does not
// keep an old slot alive.
static unsigned long long proc_start_of(int pid) {
    if (pid <= 0) return 0;
    char path[64];
    snprintf(path, sizeof path, "/proc/%d/stat", pid);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    char buf[1024];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[n] = 0;
    char *close_paren = strrchr(buf, ')');
    if (!close_paren) return 0;
    char *p = close_paren + 1;
    // After "comm)" the first token is the state letter; the numeric fields
    // are ppid (4), ... starttime (22), so starttime is the 19th number.
    while (*p == ' ') p++;
    while (*p && *p != ' ') p++;         // skip the state
    unsigned long long v = 0;
    for (int field = 4; field <= 22; field++) {
        while (*p == ' ') p++;
        if (!*p) return 0;
        char *end = NULL;
        v = strtoull(p, &end, 10);
        if (end == p) return 0;
        p = end;
        if (field == 22) return v;
    }
    return 0;
}

static int pid_alive(int pid) {
    if (pid <= 0) return 0;
    if (kill(pid, 0) == 0) return 1;
    return errno == EPERM;
}

static int slot_alive(const Slot *s) {
    if (!pid_alive(s->pid)) return 0;
    if (!s->proc_start) return 1;       // written by an older build
    unsigned long long now = proc_start_of(s->pid);
    return now == 0 || now == s->proc_start;
}

static int slot_path_of(const char *dir, const char *id, char *out, size_t cap) {
    int n = snprintf(out, cap, "%s/%s.slot", dir, id);
    return n > 0 && (size_t)n < cap ? 0 : -1;
}

static int slot_read(const char *path, Slot *s) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    memset(s, 0, sizeof *s);
    char line[2400];
    while (fgets(line, sizeof line, f)) {
        char *nl = strchr(line, '\n');
        if (nl) *nl = 0;
        nl = strchr(line, '\r');
        if (nl) *nl = 0;
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        const char *k = line, *v = eq + 1;
        if (!strcmp(k, "id")) snprintf(s->id, sizeof s->id, "%s", v);
        else if (!strcmp(k, "modality")) snprintf(s->modality, sizeof s->modality, "%s", v);
        else if (!strcmp(k, "file")) snprintf(s->file, sizeof s->file, "%s", v);
        else if (!strcmp(k, "backend")) snprintf(s->backend, sizeof s->backend, "%s", v);
        else if (!strcmp(k, "caps")) snprintf(s->caps, sizeof s->caps, "%s", v);
        else if (!strcmp(k, "pid")) s->pid = atoi(v);
        else if (!strcmp(k, "proc_start")) s->proc_start = strtoull(v, NULL, 10);
        else if (!strcmp(k, "port")) s->port = atoi(v);
        else if (!strcmp(k, "weights_mb")) s->weights_mb = atoll(v);
        else if (!strcmp(k, "ram_mb")) s->ram_mb = atoll(v);
        else if (!strcmp(k, "vram_mb")) s->vram_mb = atoll(v);
        else if (!strcmp(k, "load_ms")) s->load_ms = atoll(v);
        else if (!strcmp(k, "started_ms")) s->started_ms = atoll(v);
    }
    fclose(f);
    return s->id[0] && s->pid > 0 ? 0 : -1;
}

int slot_register(Slot *s, char *err, size_t errcap) {
    static int seq;
    if (!s) return -1;
    if (err && errcap) err[0] = 0;
    char dir[SLOT_PATH_MAX];
    if (slot_dir(dir, sizeof dir)) {
        if (err) snprintf(err, errcap, "slot: no state directory (set XDG_RUNTIME_DIR or HOME)");
        return -1;
    }
    mkdir_p(dir);
    struct stat st;
    if (stat(dir, &st) || !S_ISDIR(st.st_mode)) {
        if (err) snprintf(err, errcap, "slot: cannot create %s", dir);
        return -1;
    }

    char mod[16];
    clean_tag(s->modality[0] ? s->modality : "slot", mod, sizeof mod);
    snprintf(s->modality, sizeof s->modality, "%s", mod);
    s->pid = (int)getpid();
    s->proc_start = proc_start_of(s->pid);
    s->started_ms = real_ms();
    int n = __sync_fetch_and_add(&seq, 1);
    snprintf(s->id, sizeof s->id, "%s-%d-%d", s->modality, s->pid, n);

    char path[SLOT_PATH_MAX + 32], tmp[SLOT_PATH_MAX + 32];
    if (slot_path_of(dir, s->id, path, sizeof path)) {
        if (err) snprintf(err, errcap, "slot: path too long");
        return -1;
    }
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) {
        if (err) snprintf(err, errcap, "slot: %s: %s", tmp, strerror(errno));
        return -1;
    }
    int bad = 0;
    bad |= fprintf(f, "id=%s\n", s->id) < 0;
    bad |= fprintf(f, "modality=%s\n", s->modality) < 0;
    bad |= fprintf(f, "file=%s\n", s->file) < 0;
    bad |= fprintf(f, "backend=%s\n", s->backend) < 0;
    bad |= fprintf(f, "caps=%s\n", s->caps) < 0;
    bad |= fprintf(f, "pid=%d\n", s->pid) < 0;
    bad |= fprintf(f, "proc_start=%llu\n", s->proc_start) < 0;
    bad |= fprintf(f, "port=%d\n", s->port) < 0;
    bad |= fprintf(f, "weights_mb=%lld\n", s->weights_mb) < 0;
    bad |= fprintf(f, "ram_mb=%lld\n", s->ram_mb) < 0;
    bad |= fprintf(f, "vram_mb=%lld\n", s->vram_mb) < 0;
    bad |= fprintf(f, "load_ms=%lld\n", s->load_ms) < 0;
    bad |= fprintf(f, "started_ms=%lld\n", s->started_ms) < 0;
    if (fflush(f) || ferror(f)) bad = 1;
    if (fclose(f)) bad = 1;
    if (bad) {
        unlink(tmp);
        if (err) snprintf(err, errcap, "slot: cannot write %s", tmp);
        return -1;
    }
    if (rename(tmp, path)) {
        unlink(tmp);
        if (err) snprintf(err, errcap, "slot: cannot publish %s: %s", path, strerror(errno));
        return -1;
    }
    return 0;
}

void slot_unregister(const char *id) {
    if (!id || !*id) return;
    char dir[SLOT_PATH_MAX], path[SLOT_PATH_MAX + 32];
    if (slot_dir(dir, sizeof dir) || slot_path_of(dir, id, path, sizeof path)) return;
    unlink(path);
}

int slot_list(Slot *out, int max, int clean, char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (max < 0) max = 0;
    char dir[SLOT_PATH_MAX];
    if (slot_dir(dir, sizeof dir)) {
        if (err) snprintf(err, errcap, "slot: no state directory");
        return -1;
    }
    DIR *d = opendir(dir);
    if (!d) {
        if (errno == ENOENT) return 0;
        if (err) snprintf(err, errcap, "slot: %s: %s", dir, strerror(errno));
        return -1;
    }
    int n = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        size_t l = strlen(e->d_name);
        if (l <= 5 || strcmp(e->d_name + l - 5, ".slot")) continue;
        char path[SLOT_PATH_MAX + 64];
        snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
        Slot s;
        if (slot_read(path, &s)) {
            if (clean) unlink(path);       // unreadable: not a slot we can trust
            continue;
        }
        if (clean && !slot_alive(&s)) {
            unlink(path);
            continue;
        }
        if (out && n < max) out[n] = s;
        n++;
    }
    closedir(d);
    return n > max ? max : n;
}

long long slot_rss_mb(int pid) {
    if (pid <= 0) return 0;
    char path[64];
    snprintf(path, sizeof path, "/proc/%d/statm", pid);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    unsigned long size = 0, resident = 0;
    int got = fscanf(f, "%lu %lu", &size, &resident);
    fclose(f);
    if (got != 2) return 0;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return 0;
    return (long long)((double)resident * page / (1024.0 * 1024.0) + 0.5);
}

long long slot_file_mb(const char *path) {
    if (!path || !*path) return 0;
    struct stat st;
    if (stat(path, &st)) return 0;
    if (S_ISREG(st.st_mode))
        return (long long)((st.st_size + (1 << 20) - 1) >> 20);
    if (!S_ISDIR(st.st_mode)) return 0;
    DIR *d = opendir(path);
    if (!d) return 0;
    unsigned long long bytes = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        char p[SLOT_PATH_MAX];
        if (snprintf(p, sizeof p, "%s/%s", path, e->d_name) >= (int)sizeof p) continue;
        struct stat fs;
        if (!stat(p, &fs) && S_ISREG(fs.st_mode)) bytes += (unsigned long long)fs.st_size;
    }
    closedir(d);
    return (long long)((bytes + (1 << 20) - 1) >> 20);
}
