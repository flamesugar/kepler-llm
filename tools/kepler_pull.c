// kepler_pull.c — `kepler pull`: download GGUF models into the model dir.
#include "config.h"
#include "kepler_pull.h"
#include "kl_util.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
// ------------------------------------------------------------ pull

typedef struct {
    const char *name, *repo, *file, *note;
    unsigned long long bytes;
    // Qwen3.5 models are natively multimodal: the same HF repo ships the
    // matching vision projector as a separate F16 mmproj.
    const char *mmproj_file, *mmproj_name;
    unsigned long long mmproj_bytes;
} PullModel;

static const PullModel g_pull_models[] = {
    {"qwen3.5-0.8b", "unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-Q4_K_M.gguf",
     "fits a 2 GB card; recommended (with vision mmproj)", 532517120ULL,
     "mmproj-F16.gguf", "mmproj-Qwen3.5-0.8B-F16.gguf", 204987232ULL},
    {"qwen3.5-2b", "unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf",
     "fits a 2 GB card with a small context (with vision mmproj)", 1280835840ULL,
     "mmproj-F16.gguf", "mmproj-Qwen3.5-2B-F16.gguf", 668227264ULL},
    {"qwen3.5-4b", "unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf",
     "needs a bigger card or GPU+CPU offload (with vision mmproj)", 2740937888ULL,
     "mmproj-F16.gguf", "mmproj-Qwen3.5-4B-F16.gguf", 672423616ULL},
};
#define N_PULL ((int)(sizeof g_pull_models / sizeof g_pull_models[0]))

static void pull_size(unsigned long long b, char *out, size_t cap) {
    if (b >= 1000000000ULL) snprintf(out, cap, "%.1f GB", (double)b / 1e9);
    else snprintf(out, cap, "%.0f MB", (double)b / 1e6);
}

static void pull_list(void) {
    printf("known GGUF models (Q4_K_M):\n");
    for (int i = 0; i < N_PULL; i++) {
        char sz[32];
        pull_size(g_pull_models[i].bytes, sz, sizeof sz);
        printf("  %-14s %8s  %s\n", g_pull_models[i].name, sz, g_pull_models[i].note);
    }
    printf("\nany other file:\n"
           "  kepler pull hf:owner/repo/file.gguf\n"
           "  kepler pull https://example.com/model.gguf\n"
           "\nfiles go to [model].dir (default ~/models); see --dir, --out, --force.\n");
}

// Last path component of a URL, without query or fragment. 0 on failure.
static int pull_basename(const char *url, char *out, size_t cap) {
    const char *end = url + strlen(url);
    const char *q = strpbrk(url, "?#");
    if (q) end = q;
    const char *base = url;
    for (const char *p = url; p < end; p++)
        if (*p == '/') base = p + 1;
    size_t n = (size_t)(end - base);
    if (n == 0 || n >= cap) return -1;
    memcpy(out, base, n);
    out[n] = 0;
    if (!strcmp(out, ".") || !strcmp(out, "..")) return -1;
    return 0;
}

// Normalize a Hugging Face browser URL to a raw file URL:
//   https://huggingface.co/owner/repo/blob/main/file.gguf
//   https://huggingface.co/owner/repo/resolve/main/file.gguf?download=true
// Other URLs pass through unchanged. Returns 0 when the URL is usable, -1 when
// it points at a model page without a file path (or does not fit).
static int pull_norm_url(const char *in, char *out, size_t cap) {
    static const char *const prefixes[] = {
        "https://huggingface.co/", "http://huggingface.co/",
        "https://www.huggingface.co/", "http://www.huggingface.co/",
    };
    const char *prefix = NULL, *rest = NULL;
    for (size_t i = 0; i < sizeof prefixes / sizeof prefixes[0]; i++) {
        size_t n = strlen(prefixes[i]);
        if (!strncmp(in, prefixes[i], n)) {
            prefix = prefixes[i];
            rest = in + n;
            break;
        }
    }
    if (!rest) {
        int n = snprintf(out, cap, "%s", in);
        return n > 0 && (size_t)n < cap ? 0 : -1;
    }
    const char *s1 = strchr(rest, '/');
    const char *s2 = s1 ? strchr(s1 + 1, '/') : NULL;
    if (!s2 || !s2[1]) return -1;   // owner/repo only: no file to download
    const char *tail = s2 + 1;
    if (!strncmp(tail, "blob/", 5)) {
        int n = snprintf(out, cap, "%s%.*s/resolve/%s",
                         prefix, (int)(s2 - rest), rest, tail + 5);
        return n > 0 && (size_t)n < cap ? 0 : -1;
    }
    if (!strncmp(tail, "raw/", 4)) {
        int n = snprintf(out, cap, "%s%.*s/resolve/%s",
                         prefix, (int)(s2 - rest), rest, tail + 4);
        return n > 0 && (size_t)n < cap ? 0 : -1;
    }
    int n = snprintf(out, cap, "%s", in);
    return n > 0 && (size_t)n < cap ? 0 : -1;
}

// True for "owner/repo/path.gguf" (the hf: shorthand without the prefix).
static int pull_looks_hf_path(const char *s) {
    if (!s || !*s || s[0] == '/' || s[0] == '.' || strchr(s, ':')) return 0;
    const char *s1 = strchr(s, '/');
    const char *s2 = s1 ? strchr(s1 + 1, '/') : NULL;
    return s2 && s2[1] && s2[1] != '/';
}

static int pull_have(const char *cmd) {
    const char *path = getenv("PATH");
    if (!path) return 0;
    while (*path) {
        const char *e = strchr(path, ':');
        size_t n = e ? (size_t)(e - path) : strlen(path);
        char buf[1200];
        if (n == 0) {
            snprintf(buf, sizeof buf, "./%s", cmd);
        } else if (n + strlen(cmd) + 2 < sizeof buf) {
            memcpy(buf, path, n);
            buf[n] = '/';
            snprintf(buf + n + 1, sizeof buf - n - 1, "%s", cmd);
        } else {
            buf[0] = 0;
        }
        if (buf[0] && access(buf, X_OK) == 0) return 1;
        if (!e) break;
        path = e + 1;
    }
    return 0;
}

static int pull_fetch(const char *url, const char *part) {
    int tty = isatty(fileno(stderr));
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        if (pull_have("curl")) {
            char *a[16];
            int n = 0;
            a[n++] = "curl";
            a[n++] = "-fL";
            a[n++] = "--retry"; a[n++] = "3";
            a[n++] = "--connect-timeout"; a[n++] = "30";
            if (!strncmp(url, "http", 4)) { a[n++] = "-C"; a[n++] = "-"; }
            a[n++] = tty ? "--progress-bar" : "-sS";
            a[n++] = "-o"; a[n++] = (char *)part;
            a[n++] = (char *)url;
            a[n] = NULL;
            execvp("curl", a);
        } else if (pull_have("wget")) {
            char *a[10];
            int n = 0;
            a[n++] = "wget";
            a[n++] = "-c";
            if (!tty) a[n++] = "-q";
            a[n++] = "-O"; a[n++] = (char *)part;
            a[n++] = (char *)url;
            a[n] = NULL;
            execvp("wget", a);
        }
        fprintf(stderr, "kepler: curl or wget is required to download\n");
        _exit(127);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) < 0) return -1;
    if (!WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

static int pull_is_gguf(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char magic[4];
    size_t n = fread(magic, 1, 4, f);
    fclose(f);
    return n == 4 && !memcmp(magic, "GGUF", 4);
}

int kepler_cmd_pull(const KeplerConfig *c, int argc, char **argv,
                    const char *home_dir, int json) {
    const char *arg = NULL, *dir = c->model_dir, *out = NULL;
    int force = 0, dry = 0;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--list")) { pull_list(); return 0; }
        if (!strcmp(argv[i], "--force")) { force = 1; continue; }
        if (!strcmp(argv[i], "--dry-run")) { dry = 1; continue; }
        if (!strcmp(argv[i], "--dir") && i + 1 < argc) { dir = argv[++i]; continue; }
        if (!strcmp(argv[i], "--out") && i + 1 < argc) { out = argv[++i]; continue; }
        if (argv[i][0] == '-' && argv[i][1]) {
            fprintf(stderr, "kepler: unknown pull option '%s'\n", argv[i]);
            return 1;
        }
        if (!arg) arg = argv[i];
        else { fprintf(stderr, "kepler: pull takes one model\n"); return 1; }
    }
    if (!arg) { pull_list(); return 0; }

    char url[4096], fname[512];
    unsigned long long expected = 0;
    const PullModel *m = NULL;

    if (!strncmp(arg, "http://", 7) || !strncmp(arg, "https://", 8) ||
        !strncmp(arg, "file://", 7)) {
        if (pull_norm_url(arg, url, sizeof url)) {
            fprintf(stderr, "kepler: that is a Hugging Face model page, not a file link\n"
                    "      open the file you want and copy its link, or use: "
                    "kepler pull hf:owner/repo/file.gguf\n");
            return 1;
        }
        if (pull_basename(url, fname, sizeof fname)) {
            fprintf(stderr, "kepler: cannot get a file name from that URL\n");
            return 1;
        }
    } else if (!strncmp(arg, "hf:", 3) || pull_looks_hf_path(arg)) {
        const char *p = arg + ((arg[0] == 'h' && arg[1] == 'f' && arg[2] == ':') ? 3 : 0);
        const char *s1 = strchr(p, '/');
        const char *s2 = s1 ? strchr(s1 + 1, '/') : NULL;
        if (!s2 || !s2[1]) {
            fprintf(stderr, "kepler: use hf:owner/repo/file.gguf\n");
            return 1;
        }
        snprintf(url, sizeof url,
                 "https://huggingface.co/%.*s/resolve/main/%s?download=true",
                 (int)(s2 - p), p, s2 + 1);
        if (pull_basename(s2 + 1, fname, sizeof fname)) {
            fprintf(stderr, "kepler: bad file name in '%s'\n", arg);
            return 1;
        }
    } else {
        for (int i = 0; i < N_PULL; i++)
            if (!strcasecmp(arg, g_pull_models[i].name)) { m = &g_pull_models[i]; break; }
        if (!m) {
            fprintf(stderr, "kepler: unknown model '%s'\n\n", arg);
            if (strstr(arg, ".gguf"))
                fprintf(stderr, "hint: a bare file name is not enough; use the model alias "
                        "or a Hugging Face link (hf:owner/repo/file.gguf).\n\n");
            pull_list();
            return 1;
        }
        snprintf(url, sizeof url,
                 "https://huggingface.co/%s/resolve/main/%s?download=true",
                 m->repo, m->file);
        snprintf(fname, sizeof fname, "%s", m->file);
        expected = m->bytes;
    }

    char d[2048], dest[2048];
    if (!strncmp(dir, "~/", 2)) snprintf(d, sizeof d, "%s/%s", home_dir, dir + 2);
    else snprintf(d, sizeof d, "%s", dir);
    if (out) {
        if (out[0] == '~' && out[1] == '/')
            snprintf(dest, sizeof dest, "%s/%s", home_dir, out + 2);
        else if (strchr(out, '/'))
            snprintf(dest, sizeof dest, "%s", out);
        else
            snprintf(dest, sizeof dest, "%s/%s", d, out);
    } else {
        snprintf(dest, sizeof dest, "%s/%s", d, fname);
    }

    // Companion vision projector for built-in Qwen3.5 models. It goes next
    // to the model (or next to --out) so auto-discovery finds it.
    char mp_url[4096] = "", mp_dest[2100] = "", mp_dir[2048] = "";
    unsigned long long mp_expected = 0;
    if (m && m->mmproj_file) {
        snprintf(mp_url, sizeof mp_url,
                 "https://huggingface.co/%s/resolve/main/%s?download=true",
                 m->repo, m->mmproj_file);
        if (out) {
            const char *slash = strrchr(dest, '/');
            if (slash) {
                size_t n = (size_t)(slash - dest);
                if (n == 0) n = 1;
                if (n >= sizeof mp_dir) n = sizeof mp_dir - 1;
                memcpy(mp_dir, dest, n);
                mp_dir[n] = 0;
            } else snprintf(mp_dir, sizeof mp_dir, "%s", d);
        } else snprintf(mp_dir, sizeof mp_dir, "%s", d);
        snprintf(mp_dest, sizeof mp_dest, "%s/%s", mp_dir, m->mmproj_name);
        mp_expected = m->mmproj_bytes;
    }

    struct stat st;
    int need_model = 1;
    if (stat(dest, &st) == 0 && S_ISREG(st.st_mode)) {
        if (!force && (!expected || (unsigned long long)st.st_size == expected)) {
            printf("%s already exists (%llu bytes); use --force to download again\n",
                   dest, (unsigned long long)st.st_size);
            need_model = 0;
        } else if (!force) {
            fprintf(stderr, "kepler: %s has %llu bytes, expected %llu; use --force\n",
                    dest, (unsigned long long)st.st_size, expected);
            return 1;
        }
    }

    if (dry) {
        printf("url:  %s\n", url);
        printf("dest: %s\n", dest);
        if (expected) printf("size: %llu bytes\n", expected);
        if (mp_dest[0]) {
            printf("mmproj url:  %s\n", mp_url);
            printf("mmproj dest: %s\n", mp_dest);
            printf("mmproj size: %llu bytes\n", mp_expected);
        }
        return 0;
    }

    if (need_model) {
        kl_mkdir_p(d);
        if (access(d, W_OK) != 0) {
            fprintf(stderr, "kepler: cannot write to %s: %s\n", d, strerror(errno));
            return 1;
        }
        char part[2100];
        snprintf(part, sizeof part, "%s.part", dest);
        if (force) unlink(part);

        if (m) {
            char sz[32];
            pull_size(expected, sz, sizeof sz);
            printf("pulling %s (%s) into %s\n", m->name, sz, d);
        } else {
            printf("pulling %s into %s\n", url, d);
        }

        int rc = pull_fetch(url, part);
        if (rc == 127) {
            fprintf(stderr, "kepler: curl or wget is required to download\n");
            return 1;
        }
        if (rc) {
            int kept = access(part, F_OK) == 0;
            fprintf(stderr, "kepler: download failed (exit %d)%s%.150s\n",
                    rc, kept ? "; part kept for resume: " : "", kept ? part : "");
            if (rc == 22)
                fprintf(stderr, "kepler: the server returned an HTTP error (401/403/404); "
                        "check the link or use hf:owner/repo/file.gguf\n");
            return 1;
        }
        if (!pull_is_gguf(part)) {
            fprintf(stderr, "kepler: downloaded file is not a GGUF model; removed\n");
            unlink(part);
            return 1;
        }
        if (expected && stat(part, &st) == 0 && (unsigned long long)st.st_size != expected) {
            fprintf(stderr, "kepler: warning: got %llu bytes, the manifest lists %llu\n",
                    (unsigned long long)st.st_size, expected);
        }
        if (rename(part, dest) != 0) {
            fprintf(stderr, "kepler: cannot move %s to %s: %s\n", part, dest, strerror(errno));
            return 1;
        }
        unsigned long long got = stat(dest, &st) == 0 ? (unsigned long long)st.st_size : 0;
        if (!json) printf("saved %s (%llu bytes)\n", dest, got);
    }

    if (mp_dest[0]) {
        int need_mp = 1;
        if (stat(mp_dest, &st) == 0 && S_ISREG(st.st_mode)) {
            if (!force && (!mp_expected ||
                           (unsigned long long)st.st_size == mp_expected)) {
                if (!json)
                    printf("%s already exists (%llu bytes); use --force to download again\n",
                           mp_dest, (unsigned long long)st.st_size);
                need_mp = 0;
            } else if (!force) {
                fprintf(stderr, "kepler: %s has %llu bytes, expected %llu; use --force\n",
                        mp_dest, (unsigned long long)st.st_size, mp_expected);
                return 1;
            }
        }
        if (need_mp) {
            kl_mkdir_p(mp_dir);
            if (access(mp_dir, W_OK) != 0) {
                fprintf(stderr, "kepler: cannot write to %s: %s\n",
                        mp_dir, strerror(errno));
                return 1;
            }
            char mpart[2100];
            snprintf(mpart, sizeof mpart, "%s.part", mp_dest);
            if (force) unlink(mpart);
            if (!json) {
                char sz[32];
                pull_size(mp_expected, sz, sizeof sz);
                printf("pulling %s vision projector (%s) into %s\n",
                       m->name, sz, mp_dir);
            }
            int rc = pull_fetch(mp_url, mpart);
            if (rc == 127) {
                fprintf(stderr, "kepler: curl or wget is required to download\n");
                return 1;
            }
            if (rc) {
                int kept = access(mpart, F_OK) == 0;
                fprintf(stderr, "kepler: download failed (exit %d)%s%.150s\n",
                        rc, kept ? "; part kept for resume: " : "", kept ? mpart : "");
                if (rc == 22)
                    fprintf(stderr, "kepler: the server returned an HTTP error "
                            "(401/403/404); check the link\n");
                return 1;
            }
            if (!pull_is_gguf(mpart)) {
                fprintf(stderr, "kepler: downloaded projector is not a GGUF file; removed\n");
                unlink(mpart);
                return 1;
            }
            if (mp_expected && stat(mpart, &st) == 0 &&
                (unsigned long long)st.st_size != mp_expected) {
                fprintf(stderr, "kepler: warning: got %llu bytes, the manifest lists %llu\n",
                        (unsigned long long)st.st_size, mp_expected);
            }
            if (rename(mpart, mp_dest) != 0) {
                fprintf(stderr, "kepler: cannot move %s to %s: %s\n",
                        mpart, mp_dest, strerror(errno));
                return 1;
            }
            if (!json) {
                unsigned long long mg = stat(mp_dest, &st) == 0
                                            ? (unsigned long long)st.st_size : 0;
                printf("saved %s (%llu bytes)\n", mp_dest, mg);
            }
        }
    }

    unsigned long long got = stat(dest, &st) == 0 ? (unsigned long long)st.st_size : 0;
    if (json) {
        if (mp_dest[0]) {
            unsigned long long mg = stat(mp_dest, &st) == 0
                                        ? (unsigned long long)st.st_size : 0;
            printf("{\"path\":\"%s\",\"bytes\":%llu,\"url\":\"%s\","
                   "\"mmproj\":\"%s\",\"mmproj_bytes\":%llu,"
                   "\"mmproj_url\":\"%s\"}\n",
                   dest, got, url, mp_dest, mg, mp_url);
        } else {
            printf("{\"path\":\"%s\",\"bytes\":%llu,\"url\":\"%s\"}\n",
                   dest, got, url);
        }
    } else {
        if (mp_dest[0]) printf("vision: %s\n", mp_dest);
        printf("next: kepler chat %s\n", dest);
    }
    return 0;
}

