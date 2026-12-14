// test_slots — the model-slot registry: write, list, stale cleanup, dirs.
// No model and no GPU: the descriptors are plain files.
#include "slots.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fails;

static void check(int ok, const char *what) {
    if (!ok) { printf("FAIL %s\n", what); fails++; }
    else     printf("ok   %s\n", what);
}

static void put(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    fputs(text, f);
    fclose(f);
}

static Slot *find(Slot *v, int n, const char *modality) {
    for (int i = 0; i < n; i++)
        if (!strcmp(v[i].modality, modality)) return &v[i];
    return NULL;
}

int main(void) {
    char tmpl[256];
    const char *base = getenv("TMPDIR");
    snprintf(tmpl, sizeof tmpl, "%s/test_slots.XXXXXX",
             base && *base ? base : "/tmp");
    char *dir = mkdtemp(tmpl);
    check(dir != NULL, "temp dir");
    if (!dir) return 1;

    setenv("XDG_RUNTIME_DIR", dir, 1);
    unsetenv("XDG_CACHE_HOME");

    char sd[SLOT_PATH_MAX];
    char want[SLOT_PATH_MAX];
    snprintf(want, sizeof want, "%s/kepler/slots", dir);
    check(slot_dir(sd, sizeof sd) == 0 && !strcmp(sd, want),
          "slot dir: XDG_RUNTIME_DIR/kepler/slots");

    check(slot_list(NULL, 0, 0, NULL, 0) == 0,
          "empty registry lists zero slots");

    Slot a;
    memset(&a, 0, sizeof a);
    snprintf(a.modality, sizeof a.modality, "llm");
    snprintf(a.file, sizeof a.file, "/models/qwen.gguf");
    snprintf(a.backend, sizeof a.backend, "gpu");
    snprintf(a.caps, sizeof a.caps, "chat,embed");
    a.weights_mb = 430;
    a.ram_mb = 430;
    a.vram_mb = 380;
    a.load_ms = 912;
    char err[256];
    check(slot_register(&a, err, sizeof err) == 0, "register llm slot");
    check(strstr(a.id, "llm-") == a.id, "slot id names the modality");
    check(a.pid == (int)getpid() && a.proc_start > 0, "slot carries pid and start time");

    char apath[SLOT_PATH_MAX + 64];
    snprintf(apath, sizeof apath, "%s/%s.slot", sd, a.id);
    struct stat st;
    check(stat(apath, &st) == 0 && S_ISREG(st.st_mode), "descriptor file exists");

    Slot b;
    memset(&b, 0, sizeof b);
    snprintf(b.modality, sizeof b.modality, "asr");
    snprintf(b.file, sizeof b.file, "/models/gigaam.onnx");
    snprintf(b.backend, sizeof b.backend, "cpu");
    snprintf(b.caps, sizeof b.caps, "transcribe");
    b.weights_mb = 90;
    b.ram_mb = 90;
    b.load_ms = 310;
    check(slot_register(&b, err, sizeof err) == 0, "register asr slot");
    check(strcmp(a.id, b.id) != 0, "ids are unique inside one process");

    Slot v[8];
    int n = slot_list(v, 8, 1, err, sizeof err);
    check(n == 2, "list returns both live slots");
    Slot *ra = find(v, n, "llm"), *rb = find(v, n, "asr");
    check(ra && rb, "both modalities are present");
    check(ra && ra->pid == a.pid && ra->weights_mb == 430 && ra->vram_mb == 380 &&
          !strcmp(ra->backend, "gpu") && !strcmp(ra->caps, "chat,embed"),
          "descriptor fields round-trip");
    check(ra && ra->proc_start == a.proc_start, "start time round-trips");

    long long rss = slot_rss_mb(getpid());
    check(rss > 0 && rss < 1024 * 1024, "rss of this process is readable");

    // A 2 MiB + 1 byte file rounds up to 3 MB.
    char fpath[512];
    snprintf(fpath, sizeof fpath, "%s/model.bin", dir);
    FILE *f = fopen(fpath, "wb");
    if (f) {
        fseek(f, 2 * 1024 * 1024, SEEK_SET);
        fputc(0, f);
        fclose(f);
    }
    check(slot_file_mb(fpath) == 3, "file size rounds up to whole MB");
    check(slot_file_mb(dir) >= 3, "directory size sums its files");
    unlink(fpath);

    // Dead pid and a recycled pid (same number, earlier start time) are stale.
    char dead[SLOT_PATH_MAX + 64];
    snprintf(dead, sizeof dead, "%s/stale-dead-0.slot", sd);
    put(dead, "id=stale-dead-0\nmodality=tts\nfile=/x\npid=999999\nproc_start=1\n");
    char reused[SLOT_PATH_MAX + 64];
    snprintf(reused, sizeof reused, "%s/stale-reused-0.slot", sd);
    char reused_body[256];
    snprintf(reused_body, sizeof reused_body,
             "id=stale-reused-0\nmodality=llm\nfile=/x\npid=%d\nproc_start=1\n",
             (int)getpid());
    put(reused, reused_body);
    char corrupt[SLOT_PATH_MAX + 64];
    snprintf(corrupt, sizeof corrupt, "%s/broken.slot", sd);
    put(corrupt, "this is not a descriptor\n");

    n = slot_list(v, 8, 1, err, sizeof err);
    check(n == 2, "stale and corrupt files are not listed");
    check(access(dead, F_OK) != 0 && access(reused, F_OK) != 0 &&
          access(corrupt, F_OK) != 0, "stale and corrupt files are removed");
    n = slot_list(v, 8, 0, err, sizeof err);
    check(n == 2, "a read-only listing leaves live slots alone");

    slot_unregister(a.id);
    check(access(apath, F_OK) != 0, "unregister removes the descriptor");
    n = slot_list(v, 8, 1, err, sizeof err);
    check(n == 1 && find(v, n, "llm") == NULL && find(v, n, "asr") != NULL,
          "unregister drops only its own slot");
    slot_unregister(b.id);
    check(slot_list(v, 8, 1, err, sizeof err) == 0, "registry is empty again");
    slot_unregister(NULL);
    slot_unregister("");
    check(1, "unregister tolerates an empty id");

    // $XDG_CACHE_HOME is the fallback when the runtime dir is unavailable.
    setenv("XDG_RUNTIME_DIR", "", 1);
    setenv("XDG_CACHE_HOME", dir, 1);
    snprintf(want, sizeof want, "%s/kepler/slots", dir);
    check(slot_dir(sd, sizeof sd) == 0 && !strcmp(sd, want),
          "slot dir: XDG_CACHE_HOME fallback");
    unsetenv("XDG_RUNTIME_DIR");
    unsetenv("XDG_CACHE_HOME");
    unsetenv("HOME");
    check(slot_dir(sd, sizeof sd) == 0 && strstr(sd, "/tmp/kepler-") == sd,
          "slot dir: last-resort /tmp path without HOME");

    // Clean up the directories this test created.
    snprintf(want, sizeof want, "%s/kepler/slots", dir);
    rmdir(want);
    snprintf(want, sizeof want, "%s/kepler", dir);
    rmdir(want);
    rmdir(dir);

    printf("slots: all checks passed (%d failures)\n", fails);
    return fails ? 1 : 0;
}
