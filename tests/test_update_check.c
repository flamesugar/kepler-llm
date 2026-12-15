// test_update_check — version parsing/comparison and release parsing, no network.
#include "update_check.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int failures = 0;

static void check(int cond, const char *what) {
    printf("%-62s %s\n", what, cond ? "OK" : "FAIL");
    if (!cond) failures++;
}

static void put_exe(const char *path, const char *text) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fputs(text, f);
    fclose(f);
    chmod(path, 0755);
}

typedef struct {
    char latest[64];
    int called;
} Cb;

static void on_found(void *ctx, const char *latest) {
    Cb *cb = ctx;
    snprintf(cb->latest, sizeof cb->latest, "%s", latest);
    cb->called++;
}

int main(void) {
    check(update_version_cmp("0.2.0", "0.1.5") > 0, "cmp: 0.2.0 is newer than 0.1.5");
    check(update_version_cmp("v0.1.5", "0.1.5") == 0, "cmp: leading v ignored");
    check(update_version_cmp("0.1.5", "0.1.4.1") > 0, "cmp: four-component version");
    check(update_version_cmp("0.1.5", "0.1.5") == 0, "cmp: equal");
    check(update_version_cmp("0.2.0-rc1", "0.2.0") < 0,
          "cmp: prerelease is older than the release");
    check(update_version_cmp("0.2.0", "0.10.0") < 0, "cmp: numeric not lexical");

    char v[64];
    check(update_version_normalize(" v0.2.0\n", v, sizeof v) == 0 &&
          !strcmp(v, "0.2.0"), "normalize: strips v and whitespace");
    check(update_version_normalize("garbage", v, sizeof v) < 0,
          "normalize: rejects non-versions");
    check(update_version_normalize("0.2.0-rc1", v, sizeof v) == 0 &&
          !strcmp(v, "0.2.0-rc1"), "normalize: keeps prerelease");

    const char *json = "{\"url\":\"x\",\"tag_name\":\"v0.2.0\",\"name\":\"KeplerAI\"}";
    check(update_check_parse(json, v, sizeof v) == 0 && !strcmp(v, "0.2.0"),
          "parse: GitHub API tag_name");
    const char *atom =
        "<?xml version=\"1.0\"?><feed><entry><title>v0.2.0</title>"
        "<link rel=\"alternate\" href=\"https://github.com/x/y/releases/tag/v0.2.0\"/>"
        "</entry><entry><link href=\"https://github.com/x/y/releases/tag/v0.1.5\"/>"
        "</entry></feed>";
    check(update_check_parse(atom, v, sizeof v) == 0 && !strcmp(v, "0.2.0"),
          "parse: releases.atom first tag");
    check(update_check_parse("nothing here", v, sizeof v) < 0,
          "parse: rejects a body with no release");

    // Disabled by env: start succeeds without launching a checker.
    setenv("KLLM_UPDATE_CHECK", "0", 1);
    UpdateCheck uc;
    Cb cb = {0};
    check(update_check_start(&uc, "0.1.5", on_found, &cb) == 1,
          "start: KLLM_UPDATE_CHECK=0 disables the check");
    update_check_stop(&uc);
    check(!cb.called, "start: disabled check never notifies");

    // Async path with a stub curl on PATH; no real network is touched.
    char dir[] = "/tmp/kepler-update-test-XXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    char bin[512], curl[560];
    snprintf(bin, sizeof bin, "%s/bin", dir);
    mkdir(bin, 0755);
    snprintf(curl, sizeof curl, "%s/curl", bin);
    // Write more than one pipe buffer and exit at once: the parent must drain
    // everything after the child is gone, not just the first 4 KB block.
    put_exe(curl,
        "#!/bin/sh\n"
        "head -c 100000 /dev/zero | tr '\\0' ' '\n"
        "printf '%s\\n' '<feed><entry><link href=\"https://github.com/x/y/releases/tag/v0.2.0\"/></entry></feed>'\n");
    char oldpath[2048];
    snprintf(oldpath, sizeof oldpath, "%s", getenv("PATH") ? getenv("PATH") : "");
    char newpath[2600];
    snprintf(newpath, sizeof newpath, "%s:%s", bin, oldpath);
    setenv("PATH", newpath, 1);
    setenv("KEPLER_UPDATE_URL", "https://example.invalid/releases.atom", 1);
    unsetenv("KLLM_UPDATE_CHECK");
    memset(&cb, 0, sizeof cb);
    check(update_check_start(&uc, "0.1.5", on_found, &cb) == 0,
          "start: background check launches");
    char target[64] = "";
    for (int i = 0; i < 100 && !cb.called; i++) usleep(10000);
    int have = update_check_target(&uc, target, sizeof target);
    update_check_stop(&uc);
    check(cb.called == 1 && !strcmp(cb.latest, "0.2.0"),
          "async: notifies with the newer release");
    check(have && !strcmp(target, "0.2.0"),
          "async: target is readable while the checker is running");

    // Same version must not trigger a notification.
    memset(&cb, 0, sizeof cb);
    check(update_check_start(&uc, "0.2.0", on_found, &cb) == 0,
          "start: equal-version check launches");
    update_check_stop(&uc);
    check(!cb.called, "async: equal version stays silent");

    char err[128] = "";
    check(update_install("not a version", err, sizeof err) < 0 && err[0],
          "install: rejects an invalid version before touching the system");

    unlink(curl);
    rmdir(bin);
    rmdir(dir);
    printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
