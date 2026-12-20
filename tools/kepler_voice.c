// kepler_voice.c — `kepler voice`: status, check and pull for native ASR/TTS.
//
// No model is loaded here: status/check inspect the same discovery paths the
// engines use and the files on disk, so the command is fast, model-independent
// and works on a machine without a GPU. `pull` copies or downloads pinned
// packages (revision-pinned Hugging Face URLs) into ~/.local/share/kepler and
// writes a flat kepler.json next to the graph.
#define _GNU_SOURCE
#include "kepler_voice.h"

#include "asr.h"
#include "kl_util.h"
#include "manifest.h"
#include "model_dir.h"
#include "tts.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

// ---- package catalogue ----------------------------------------------------

typedef struct {
    const char *path;              // path inside the repository
    const char *dest;              // file name in the installed directory
    unsigned long long bytes;      // exact size at the pinned revision
} VoiceFile;

typedef struct {
    const char *name;              // package id (and primary alias)
    const char *kind;              // "asr" or "tts"
    const char *dir;               // directory under ~/.local/share/kepler/<kind>
    const char *repo;              // Hugging Face repository
    const char *rev;               // pinned commit on that repository
    const char *note;
    const char *manifest;          // kepler.json body, or NULL
    int nfiles;
    VoiceFile files[4];
} VoicePackage;

static const char k_asr_manifest[] =
    "{\n"
    "  \"kind\": \"asr\",\n"
    "  \"family\": \"gigaam\",\n"
    "  \"graph\": \"model.onnx\",\n"
    "  \"vocab\": \"v4_ctc_e2e_vocab.txt\",\n"
    "  \"audio_input\": \"features\",\n"
    "  \"length_input\": \"feature_lengths\",\n"
    "  \"logits_output\": \"e2e_log_probs\"\n"
    "}\n";

static const char k_rnnt_manifest[] =
    "{\n"
    "  \"kind\": \"asr\",\n"
    "  \"family\": \"gigaam\",\n"
    "  \"graph\": \"model.onnx\",\n"
    "  \"decoder\": \"v4_rnnt_e2e_decoder.int8.onnx\",\n"
    "  \"joint\": \"v4_rnnt_e2e_joint.int8.onnx\",\n"
    "  \"vocab\": \"v4_rnnt_e2e_vocab.txt\",\n"
    "  \"audio_input\": \"audio_signal\",\n"
    "  \"length_input\": \"length\",\n"
    "  \"encoded_output\": \"encoded\",\n"
    "  \"lengths_output\": \"encoded_len\",\n"
    "  \"max_tokens_per_step\": 10\n"
    "}\n";

static const char k_tts_manifest[] =
    "{\n"
    "  \"kind\": \"tts\",\n"
    "  \"family\": \"vits\",\n"
    "  \"rate\": 16000,\n"
    "  \"text_profile\": \"grapheme\",\n"
    "  \"speaker\": 0\n"
    "}\n";

static const VoicePackage g_packages[] = {
    {
        "gigaam-v4-ctc", "asr", "gigaam-v4-ctc",
        "istupakov/gigaam-v4-onnx",
        "ca06ac6f19de8e321a12e6a7804fc0975a04d293",
        "GigaAM-v4 CTC int8, 64-mel built in, 16 kHz",
        k_asr_manifest, 2,
        {
            { "v4_ctc.int8.onnx", "model.onnx", 250327515ULL },
            { "v4_ctc_e2e_vocab.txt", "v4_ctc_e2e_vocab.txt", 843ULL },
        },
    },
    {
        "gigaam-v4-rnnt", "asr", "gigaam-v4-rnnt",
        "istupakov/gigaam-v4-onnx",
        "ca06ac6f19de8e321a12e6a7804fc0975a04d293",
        "GigaAM-v4 RNN-T int8 (encoder+decoder+joint), 64-mel built in, 16 kHz",
        k_rnnt_manifest, 4,
        {
            { "v4_rnnt_encoder.int8.onnx", "model.onnx", 249687548ULL },
            { "v4_rnnt_e2e_decoder.int8.onnx",
              "v4_rnnt_e2e_decoder.int8.onnx", 2156674ULL },
            { "v4_rnnt_e2e_joint.int8.onnx", "v4_rnnt_e2e_joint.int8.onnx",
              704031ULL },
            { "v4_rnnt_e2e_vocab.txt", "v4_rnnt_e2e_vocab.txt", 9982ULL },
        },
    },
    {
        "ru-vits", "tts", "ru_vits",
        "utrobinmv/tts_ru_free_hf_vits_low_multispeaker",
        "0e9a39581aac24f21487004f7e4f6c4c8c441de2",
        "Russian VITS, two speakers, 16 kHz",
        k_tts_manifest, 3,
        {
            { "model.onnx", "model.onnx", 50849741ULL },
            { "vocab.json", "vocab.json", 507ULL },
            { "config.json", "config.json", 1741ULL },
        },
    },
};
#define N_PACKAGES ((int)(sizeof g_packages / sizeof g_packages[0]))

static int name_eq(const char *a, const char *b) {
    if (!a || !b) return 0;
    for (; *a && *b; a++, b++) {
        int ca = tolower((unsigned char)*a);
        int cb = tolower((unsigned char)*b);
        if ((ca == '-' || ca == '_') && (cb == '-' || cb == '_')) continue;
        if (ca != cb) return 0;
    }
    return !*a && !*b;
}

static const VoicePackage *package_find(const char *arg) {
    if (!arg) return NULL;
    if (name_eq(arg, "asr")) arg = "gigaam-v4-ctc";
    else if (name_eq(arg, "rnnt")) arg = "gigaam-v4-rnnt";
    else if (name_eq(arg, "tts")) arg = "ru-vits";
    for (int i = 0; i < N_PACKAGES; i++)
        if (name_eq(arg, g_packages[i].name) ||
            name_eq(arg, g_packages[i].dir))
            return &g_packages[i];
    return NULL;
}

static unsigned long long package_bytes(const VoicePackage *p) {
    unsigned long long total = 0;
    for (int i = 0; i < p->nfiles; i++) total += p->files[i].bytes;
    return total;
}

// ---- small file / formatting helpers --------------------------------------

static int have_file(const char *path, unsigned long long *size) {
    struct stat st;
    if (!path || !*path || stat(path, &st) != 0 || !S_ISREG(st.st_mode))
        return 0;
    if (size) *size = (unsigned long long)st.st_size;
    return 1;
}

static int file_matches(const char *path, unsigned long long expect) {
    unsigned long long sz = 0;
    if (!have_file(path, &sz)) return 0;
    return expect ? sz == expect : sz > 0;
}

static void fmt_size(unsigned long long b, char *out, size_t cap) {
    if (b >= 1000000000ULL) snprintf(out, cap, "%.1f GB", (double)b / 1e9);
    else if (b >= 1000000ULL) snprintf(out, cap, "%.1f MB", (double)b / 1e6);
    else if (b >= 1000ULL) snprintf(out, cap, "%.1f KB", (double)b / 1e3);
    else snprintf(out, cap, "%llu B", b);
}

static char *read_text(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0 || n > (64L << 20)) { fclose(f); return NULL; }
    rewind(f);
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf); fclose(f); return NULL;
    }
    buf[n] = 0;
    fclose(f);
    if (len_out) *len_out = (size_t)n;
    return buf;
}

// Read an integer after a JSON key from a flat model config (VITS config.json).
static long json_int(const char *text, const char *quoted_key, long def) {
    if (!text || !quoted_key) return def;
    const char *p = strstr(text, quoted_key);
    if (!p) return def;
    p += strlen(quoted_key);
    while (*p && (isspace((unsigned char)*p) || *p == ':')) p++;
    if (!*p) return def;
    char *end = NULL;
    long v = strtol(p, &end, 10);
    return end == p ? def : v;
}

static void voice_home(const char *kind, char *out, size_t cap) {
    const char *h = getenv("HOME");
    if (!h || !*h) h = ".";
    snprintf(out, cap, "%s/.local/share/kepler/%s", h, kind);
}

static void json_print_str(FILE *f, const char *s) {
    fputc('"', f);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            switch (*p) {
            case '"': fputs("\\\"", f); break;
            case '\\': fputs("\\\\", f); break;
            case '\n': fputs("\\n", f); break;
            case '\r': fputs("\\r", f); break;
            case '\t': fputs("\\t", f); break;
            default:
                if (*p < 0x20) fprintf(f, "\\u%04x", (unsigned)*p);
                else fputc(*p, f);
            }
        }
    }
    fputc('"', f);
}

// ---- ASR / TTS discovery (no model load) ----------------------------------

typedef struct {
    int found;                     // a candidate model path exists at all
    int ready;                     // graph(s) + vocab + mel are present
    int rnnt;                      // RNN-T (encoder+decoder+joint) vs CTC
    int mel_builtin;               // the embedded 161x64 matrix will be used
    int mel_file;                  // explicit/default mel file is present
    char model[PATH_MAX];          // what asr_default_model() returned
    char dir[PATH_MAX];            // installed directory when model is a dir
    char graph[PATH_MAX];
    char decoder[PATH_MAX];
    char joint[PATH_MAX];
    char vocab[PATH_MAX];
    char mel[PATH_MAX];
    char problem[512];             // first missing piece when !ready
} AsrStatus;

typedef struct {
    int found;
    int ready;
    int speakers;                  // from config.json, 1 when unknown
    int speaker_default;           // manifest/env speaker
    int rate;
    char model[PATH_MAX];          // directory or graph path
    char dir[PATH_MAX];            // installed directory when model is a dir
    char graph[PATH_MAX];
    char vocab[PATH_MAX];
    char config[PATH_MAX];
    char problem[512];
} TtsStatus;

static void manifest_path_or_empty(const char *model, const char *env_name,
                                   char *out, size_t cap) {
    char mp[PATH_MAX];
    model_manifest_path(model, env_name, mp, sizeof mp);
    snprintf(out, cap, "%s", mp);
}

static int manifest_read_checked(const char *model, const char *env_name,
                                 KeplerManifest *mf, char *problem,
                                 size_t cap) {
    char mp[PATH_MAX];
    manifest_path_or_empty(model, env_name, mp, sizeof mp);
    char err[256];
    mf->key = NULL;
    mf->val = NULL;
    mf->n = mf->cap = 0;
    int rc = manifest_load(mf, mp, err, sizeof err);
    if (rc < 0) {
        snprintf(problem, cap, "bad manifest %s: %s", mp, err);
        return -1;
    }
    return 0;
}

static int asr_rnnt_name(const char *path) {
    const char *b = strrchr(path, '/');
    b = b ? b + 1 : path;
    for (; *b; b++)
        if (!strncasecmp(b, "rnnt", 4)) return 1;
    return 0;
}

static void resolve_asr_at(const char *forced_model, AsrStatus *s) {
    memset(s, 0, sizeof *s);
    const char *m = forced_model && *forced_model ? forced_model
                                                  : asr_default_model();
    if (!m || !*m) {
        snprintf(s->problem, sizeof s->problem,
                 "no model (run: kepler voice pull gigaam-v4-ctc)");
        return;
    }
    s->found = 1;
    snprintf(s->model, sizeof s->model, "%s", m);

    KeplerManifest mf;
    if (manifest_read_checked(m, "KEPLER_ASR_MANIFEST", &mf,
                              s->problem, sizeof s->problem))
        return;

    const char *mg = manifest_get(&mf, "graph");
    if (model_is_dir(m)) {
        snprintf(s->dir, sizeof s->dir, "%s", m);
        if (mg && *mg) {
            model_side_path(m, mg, s->graph, sizeof s->graph);
        } else {
            char cand[PATH_MAX];
            model_side_path(m, "model.onnx", cand, sizeof cand);
            if (have_file(cand, NULL)) snprintf(s->graph, sizeof s->graph, "%s", cand);
            else model_side_path(m, "v4_ctc.int8.onnx", s->graph, sizeof s->graph);
        }
    } else {
        snprintf(s->graph, sizeof s->graph, "%s", m);
    }

    const char *md = manifest_get(&mf, "decoder");
    const char *mj = manifest_get(&mf, "joint");
    s->rnnt = (md && *md) || (mj && *mj) || asr_rnnt_name(s->graph);
    if (s->rnnt) {
        if (md && *md)
            model_side_path(m, md, s->decoder, sizeof s->decoder);
        else
            model_side_path(m, "v4_rnnt_e2e_decoder.int8.onnx",
                            s->decoder, sizeof s->decoder);
        if (mj && *mj)
            model_side_path(m, mj, s->joint, sizeof s->joint);
        else
            model_side_path(m, "v4_rnnt_e2e_joint.int8.onnx",
                            s->joint, sizeof s->joint);
    }

    const char *mv = manifest_get(&mf, "vocab");
    if (mv && *mv) {
        model_side_path(m, mv, s->vocab, sizeof s->vocab);
    } else {
        const char *ev = getenv("KEPLER_ASR_VOCAB");
        if (ev && *ev) {
            snprintf(s->vocab, sizeof s->vocab, "%s", ev);
        } else if (s->rnnt) {
            char sib[PATH_MAX];
            model_side_path(m, "v4_rnnt_e2e_vocab.txt", sib, sizeof sib);
            if (have_file(sib, NULL))
                snprintf(s->vocab, sizeof s->vocab, "%s", sib);
        } else {
            const char *v = asr_default_vocab();
            if (v && *v) snprintf(s->vocab, sizeof s->vocab, "%s", v);
        }
    }

    const char *mm = manifest_get(&mf, "mel");
    const char *em = getenv("KEPLER_ASR_MEL");
    if (mm && *mm) {
        model_side_path(m, mm, s->mel, sizeof s->mel);
        s->mel_file = 1;
    } else if (em && *em) {
        snprintf(s->mel, sizeof s->mel, "%s", em);
        s->mel_file = 1;
    } else {
        const char *dm = asr_default_mel();
        if (dm && *dm && have_file(dm, NULL))
            snprintf(s->mel, sizeof s->mel, "%s", dm);
        else
            s->mel_builtin = 1;
    }
    manifest_free(&mf);

    if (!have_file(s->graph, NULL)) {
        snprintf(s->problem, sizeof s->problem, "graph missing: %s", s->graph);
        return;
    }
    if (s->rnnt && !have_file(s->decoder, NULL)) {
        snprintf(s->problem, sizeof s->problem, "decoder graph missing: %s",
                 s->decoder);
        return;
    }
    if (s->rnnt && !have_file(s->joint, NULL)) {
        snprintf(s->problem, sizeof s->problem, "joint graph missing: %s",
                 s->joint);
        return;
    }
    if (!s->vocab[0] || !have_file(s->vocab, NULL)) {
        snprintf(s->problem, sizeof s->problem, "vocabulary missing: %s",
                 s->vocab[0] ? s->vocab : "(not found)");
        return;
    }
    if (!s->mel_builtin && !have_file(s->mel, NULL)) {
        snprintf(s->problem, sizeof s->problem, "mel matrix missing: %s",
                 s->mel);
        return;
    }
    s->ready = 1;
}

static void resolve_asr(AsrStatus *s) {
    resolve_asr_at(NULL, s);
}

static void resolve_tts(TtsStatus *s) {
    memset(s, 0, sizeof *s);
    s->rate = 16000;
    s->speakers = 1;
    const char *d = tts_default_model();
    if (!d || !*d) {
        snprintf(s->problem, sizeof s->problem,
                 "no model (run: kepler voice pull ru-vits)");
        return;
    }
    s->found = 1;
    snprintf(s->model, sizeof s->model, "%s", d);
    if (model_is_dir(d)) snprintf(s->dir, sizeof s->dir, "%s", d);

    KeplerManifest mf;
    if (manifest_read_checked(d, "KEPLER_TTS_MANIFEST", &mf,
                              s->problem, sizeof s->problem))
        return;

    const char *mg = manifest_get(&mf, "graph");
    if (model_is_dir(d)) {
        if (mg && *mg) {
            model_side_path(d, mg, s->graph, sizeof s->graph);
        } else {
            char cand[PATH_MAX];
            model_side_path(d, "model.onnx", cand, sizeof cand);
            if (have_file(cand, NULL)) {
                snprintf(s->graph, sizeof s->graph, "%s", cand);
            } else {
                model_side_path(d, "model_zero.onnx", s->graph,
                                sizeof s->graph);
            }
        }
    } else {
        snprintf(s->graph, sizeof s->graph, "%s", d);
    }

    const char *v = getenv("KEPLER_TTS_VOCAB");
    if (v && *v) snprintf(s->vocab, sizeof s->vocab, "%s", v);
    else model_side_path(d, "vocab.json", s->vocab, sizeof s->vocab);
    const char *c = getenv("KEPLER_TTS_CONFIG");
    if (c && *c) snprintf(s->config, sizeof s->config, "%s", c);
    else model_side_path(d, "config.json", s->config, sizeof s->config);

    int manifest_rate = manifest_int(&mf, "rate", 0);
    s->speaker_default = manifest_int(&mf, "speaker", 0);
    manifest_free(&mf);
    const char *sp = getenv("KEPLER_TTS_SPEAKER");
    if (sp && *sp) s->speaker_default = (int)strtol(sp, NULL, 10);

    if (have_file(s->config, NULL)) {
        char *text = read_text(s->config, NULL);
        if (text) {
            long r = json_int(text, "\"sampling_rate\"", 0);
            if (r >= 8000 && r <= 96000) s->rate = (int)r;
            long ns = json_int(text, "\"num_speakers\"", 0);
            if (ns > 0 && ns <= 1024) s->speakers = (int)ns;
            free(text);
        }
    }
    if (manifest_rate >= 8000 && manifest_rate <= 96000)
        s->rate = manifest_rate;

    if (!have_file(s->graph, NULL)) {
        snprintf(s->problem, sizeof s->problem, "graph missing: %s", s->graph);
        return;
    }
    if (!s->vocab[0] || !have_file(s->vocab, NULL)) {
        snprintf(s->problem, sizeof s->problem, "vocabulary missing: %s",
                 s->vocab[0] ? s->vocab : "(not found)");
        return;
    }
    s->ready = 1;
}

// ---- status / check / list ------------------------------------------------

static void print_path_line(const char *label, const char *path, int as_dir) {
    unsigned long long sz = 0;
    if (!path || !*path) {
        printf("  %-7s (none)\n", label);
        return;
    }
    if (have_file(path, &sz)) {
        char hs[32];
        fmt_size(sz, hs, sizeof hs);
        printf("  %-7s %s (%s)\n", label, path, hs);
    } else if (as_dir && model_is_dir(path)) {
        printf("  %-7s %s/\n", label, path);
    } else {
        printf("  %-7s %s (missing)\n", label, path);
    }
}

static void print_asr_human(const AsrStatus *a) {
    printf("ASR (native GigaAM %s): %s\n", a->rnnt ? "RNN-T" : "CTC",
           a->ready ? "ready" : (a->found ? "incomplete" : "not installed"));
    if (!a->found) {
        printf("  %s\n", a->problem);
        printf("  hint:   kepler voice pull gigaam-v4-ctc|gigaam-v4-rnnt\n");
        return;
    }
    if (a->dir[0]) printf("  dir:    %s/\n", a->dir);
    printf("  mode:   %s\n", a->rnnt ? "RNN-T (encoder+decoder+joint)" : "CTC");
    print_path_line("graph:", a->graph, 0);
    if (a->rnnt) {
        print_path_line("decoder:", a->decoder, 0);
        print_path_line("joint:", a->joint, 0);
    }
    print_path_line("vocab:", a->vocab, 0);
    if (a->mel_builtin) printf("  mel:    built-in (161x64)\n");
    else print_path_line("mel:", a->mel, 0);
    if (!a->ready) printf("  problem: %s\n", a->problem);
    else printf("  hint:   KEPLER_ASR_GPU=1/0, --mic in kepler chat\n");
}

static void print_tts_human(const TtsStatus *t) {
    printf("TTS (native VITS): %s\n",
           t->ready ? "ready" : (t->found ? "incomplete" : "not installed"));
    if (!t->found) {
        printf("  %s\n", t->problem);
        printf("  hint:   kepler voice pull ru-vits\n");
        return;
    }
    if (t->dir[0]) printf("  dir:    %s/\n", t->dir);
    print_path_line("graph:", t->graph, 0);
    print_path_line("vocab:", t->vocab, 0);
    print_path_line("config:", t->config, 0);
    printf("  rate:   %d Hz\n", t->rate);
    printf("  voices: %d (speaker %d", t->speakers, t->speaker_default);
    if (t->speakers > 1) printf(", KEPLER_TTS_SPEAKER=0..%d", t->speakers - 1);
    printf(")\n");
    if (!t->ready) printf("  problem: %s\n", t->problem);
    else printf("  hint:   KEPLER_TTS_GPU=1/0, speak in kepler chat\n");
}

static void print_json_path(FILE *f, const char *key, const char *path) {
    fprintf(f, "\"%s\":", key);
    if (path && path[0]) json_print_str(f, path);
    else fprintf(f, "null");
}

static int status_cmd(int argc, char **argv, int json) {
    (void)argc; (void)argv;
    AsrStatus a;
    TtsStatus t;
    resolve_asr(&a);
    resolve_tts(&t);
    if (json) {
        FILE *f = stdout;
        fputs("{\"asr\":{\"ready\":", f);
        fprintf(f, "%s", a.ready ? "true" : "false");
        fputs(",\"installed\":", f);
        fprintf(f, "%s", a.found ? "true" : "false");
        fputc(',', f);
        print_json_path(f, "model", a.model);
        fputc(',', f);
        print_json_path(f, "graph", a.graph);
        fputc(',', f);
        fputs("\"mode\":", f);
        json_print_str(f, a.rnnt ? "rnnt" : "ctc");
        fputc(',', f);
        print_json_path(f, "decoder", a.rnnt ? a.decoder : NULL);
        fputc(',', f);
        print_json_path(f, "joint", a.rnnt ? a.joint : NULL);
        fputc(',', f);
        print_json_path(f, "vocab", a.vocab);
        fputs(",\"mel\":", f);
        if (a.mel_builtin) fputs("\"builtin\"", f);
        else {
            if (a.mel[0]) json_print_str(f, a.mel);
            else fputs("null", f);
        }
        fputs(",\"mel_builtin\":", f);
        fprintf(f, "%s", a.mel_builtin ? "true" : "false");
        fputs(",\"problem\":", f);
        if (a.problem[0]) json_print_str(f, a.problem);
        else fputs("null", f);
        fputs("},\"tts\":{\"ready\":", f);
        fprintf(f, "%s", t.ready ? "true" : "false");
        fputs(",\"installed\":", f);
        fprintf(f, "%s", t.found ? "true" : "false");
        fputc(',', f);
        print_json_path(f, "model", t.model);
        fputc(',', f);
        print_json_path(f, "graph", t.graph);
        fputc(',', f);
        print_json_path(f, "vocab", t.vocab);
        fputc(',', f);
        print_json_path(f, "config", t.config);
        fprintf(f, ",\"rate\":%d,\"speakers\":%d,\"speaker\":%d,\"problem\":",
                t.rate, t.speakers, t.speaker_default);
        if (t.problem[0]) json_print_str(f, t.problem);
        else fputs("null", f);
        fputs("}}\n", f);
        return 0;
    }
    print_asr_human(&a);
    print_tts_human(&t);
    return 0;
}

static int status_ready(const AsrStatus *a, const TtsStatus *t,
                        int want_asr, int want_tts) {
    if (want_asr && !a->ready) return 0;
    if (want_tts && !t->ready) return 0;
    return 1;
}

static int check_cmd(int argc, char **argv, int json) {
    int want_asr = 1, want_tts = 1;
    if (argc > 1) {
        if (argc > 2) {
            fprintf(stderr, "usage: kepler voice check [asr|tts]\n");
            return 1;
        }
        if (name_eq(argv[1], "asr")) want_tts = 0;
        else if (name_eq(argv[1], "tts")) want_asr = 0;
        else if (!name_eq(argv[1], "all")) {
            fprintf(stderr, "usage: kepler voice check [asr|tts]\n");
            return 1;
        }
    }
    AsrStatus a;
    TtsStatus t;
    resolve_asr(&a);
    resolve_tts(&t);
    int ok = status_ready(&a, &t, want_asr, want_tts);
    if (json) {
        FILE *f = stdout;
        fputc('{', f);
        if (want_asr) {
            fputs("\"asr\":{\"ready\":", f);
            fprintf(f, "%s,\"mode\":", a.ready ? "true" : "false");
            json_print_str(f, a.rnnt ? "rnnt" : "ctc");
            fputs(",\"problem\":", f);
            if (a.problem[0]) json_print_str(f, a.problem);
            else fputs("null", f);
            fputc('}', f);
            if (want_tts) fputc(',', f);
        }
        if (want_tts) {
            fputs("\"tts\":{\"ready\":", f);
            fprintf(f, "%s,\"problem\":", t.ready ? "true" : "false");
            if (t.problem[0]) json_print_str(f, t.problem);
            else fputs("null", f);
            fputc('}', f);
        }
        fputs("}\n", f);
        return ok ? 0 : 1;
    }
    if (want_asr)
        printf("asr: %s%s%s\n", a.ready ? "ready" : "not ready",
               a.ready ? "" : " - ", a.ready ? "" : a.problem);
    if (want_tts)
        printf("tts: %s%s%s\n", t.ready ? "ready" : "not ready",
               t.ready ? "" : " - ", t.ready ? "" : t.problem);
    return ok ? 0 : 1;
}

static int package_state(const VoicePackage *p, int *present) {
    char base[PATH_MAX], path[PATH_MAX];
    voice_home(p->kind, base, sizeof base);
    int have = 0;
    for (int i = 0; i < p->nfiles; i++) {
        snprintf(path, sizeof path, "%s/%s/%s", base, p->dir,
                 p->files[i].dest);
        if (file_matches(path, p->files[i].bytes)) have++;
    }
    if (present) *present = have;
    return have == p->nfiles;
}

static int str_cmp(const void *a, const void *b) {
    return strcmp((const char *)a, (const char *)b);
}

static int list_subdirs(const char *kind, char out[][256], int max) {
    char base[PATH_MAX];
    voice_home(kind, base, sizeof base);
    DIR *d = opendir(base);
    if (!d) return 0;
    int n = 0;
    struct dirent *e;
    while ((e = readdir(d)) && n < max) {
        if (e->d_name[0] == '.') continue;
        char path[PATH_MAX];
        snprintf(path, sizeof path, "%s/%s", base, e->d_name);
        if (!model_is_dir(path)) continue;
        snprintf(out[n], 256, "%s", e->d_name);
        n++;
    }
    closedir(d);
    if (n > 1) qsort(out, (size_t)n, 256, str_cmp);
    return n;
}

static int list_cmd(int argc, char **argv, int json) {
    (void)argc; (void)argv;
    char asr_dirs[32][256], tts_dirs[32][256];
    int nasr = list_subdirs("asr", asr_dirs, 32);
    int ntts = list_subdirs("tts", tts_dirs, 32);
    if (json) {
        FILE *f = stdout;
        fputs("{\"packages\":[", f);
        for (int i = 0; i < N_PACKAGES; i++) {
            const VoicePackage *p = &g_packages[i];
            int present = 0;
            int all = package_state(p, &present);
            if (i) fputc(',', f);
            fputs("{\"name\":", f);
            json_print_str(f, p->name);
            fputs(",\"kind\":", f);
            json_print_str(f, p->kind);
            fputs(",\"dir\":", f);
            json_print_str(f, p->dir);
            fprintf(f, ",\"bytes\":%llu,\"files\":%d,\"present\":%d,"
                       "\"installed\":%s,\"note\":",
                    package_bytes(p), p->nfiles, present,
                    all ? "true" : "false");
            json_print_str(f, p->note);
            fputc('}', f);
        }
        fputs("],\"installed\":{\"asr\":[", f);
        for (int i = 0; i < nasr; i++) {
            if (i) fputc(',', f);
            json_print_str(f, asr_dirs[i]);
        }
        fputs("],\"tts\":[", f);
        for (int i = 0; i < ntts; i++) {
            if (i) fputc(',', f);
            json_print_str(f, tts_dirs[i]);
        }
        fputs("]}}\n", f);
        return 0;
    }
    printf("voice packages (kepler voice pull NAME):\n");
    for (int i = 0; i < N_PACKAGES; i++) {
        const VoicePackage *p = &g_packages[i];
        int present = 0;
        int all = package_state(p, &present);
        char hs[32], state[64];
        fmt_size(package_bytes(p), hs, sizeof hs);
        if (all) snprintf(state, sizeof state, "installed");
        else if (present) snprintf(state, sizeof state, "partial %d/%d",
                                   present, p->nfiles);
        else snprintf(state, sizeof state, "missing");
        printf("  %-14s %-3s %8s  %-12s %s\n", p->name, p->kind, hs, state,
               p->note);
    }
    char base[PATH_MAX];
    voice_home("asr", base, sizeof base);
    printf("installed under %s:\n", base);
    printf("  asr:");
    for (int i = 0; i < nasr; i++) printf(" %s", asr_dirs[i]);
    if (!nasr) printf(" (none)");
    printf("\n");
    voice_home("tts", base, sizeof base);
    printf("  tts:");
    for (int i = 0; i < ntts; i++) printf(" %s", tts_dirs[i]);
    if (!ntts) printf(" (none)");
    printf("\n");
    return 0;
}

// ---- pull -----------------------------------------------------------------

static int have_cmd(const char *cmd) {
    const char *path = getenv("PATH");
    if (!path || !*path) return 0;
    while (*path) {
        const char *e = strchr(path, ':');
        size_t n = e ? (size_t)(e - path) : strlen(path);
        char buf[PATH_MAX];
        if (n == 0)
            snprintf(buf, sizeof buf, "./%s", cmd);
        else if (n + strlen(cmd) + 2 < sizeof buf) {
            memcpy(buf, path, n);
            buf[n] = '/';
            snprintf(buf + n + 1, sizeof buf - n - 1, "%s", cmd);
        } else
            buf[0] = 0;
        if (buf[0] && access(buf, X_OK) == 0) return 1;
        if (!e) break;
        path = e + 1;
    }
    return 0;
}

static int copy_file(const char *src, const char *dst, char *err, size_t cap) {
    FILE *in = fopen(src, "rb");
    if (!in) {
        snprintf(err, cap, "cannot open local mirror file %s: %s", src,
                 strerror(errno));
        return -1;
    }
    FILE *out = fopen(dst, "wb");
    if (!out) {
        snprintf(err, cap, "cannot create %s: %s", dst, strerror(errno));
        fclose(in);
        return -1;
    }
    char buf[65536];
    size_t n;
    int ok = 1;
    while ((n = fread(buf, 1, sizeof buf, in)) > 0) {
        if (fwrite(buf, 1, n, out) != n) { ok = 0; break; }
    }
    if (ferror(in)) ok = 0;
    if (fclose(out) != 0) ok = 0;
    fclose(in);
    if (!ok) {
        unlink(dst);
        snprintf(err, cap, "copy failed: %s -> %s", src, dst);
        return -1;
    }
    return 0;
}

// Fetch `url` into `dest` (a .part file). file:// mirrors are hardlinked when
// possible (same filesystem) and copied otherwise; HTTP(S) goes through curl
// with resume, or wget.
static int fetch_url(const char *url, const char *dest, char *err, size_t cap) {
    if (!strncmp(url, "file://", 7)) {
        const char *src = url + 7;
        unlink(dest);
        if (link(src, dest) == 0) return 0;
        return copy_file(src, dest, err, cap);
    }
    int use_curl = have_cmd("curl");
    int use_wget = !use_curl && have_cmd("wget");
    if (!use_curl && !use_wget) {
        snprintf(err, cap, "neither curl nor wget found in PATH");
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        snprintf(err, cap, "fork: %s", strerror(errno));
        return -1;
    }
    if (pid == 0) {
        if (use_curl) {
            execlp("curl", "curl", "-fL", "--retry", "3", "--connect-timeout",
                   "30", "-sS", "-C", "-", "-o", dest, url, (char *)NULL);
        } else {
            execlp("wget", "wget", "-q", "-c", "-O", dest, url, (char *)NULL);
        }
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) {
            snprintf(err, cap, "waitpid: %s", strerror(errno));
            return -1;
        }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return 0;
    unlink(dest);
    if (WIFEXITED(status))
        snprintf(err, cap, "download failed (exit %d): %s",
                 WEXITSTATUS(status), url);
    else
        snprintf(err, cap, "download interrupted: %s", url);
    return -1;
}

static int write_atomic(const char *path, const char *data, size_t len,
                        char *err, size_t cap) {
    char part[PATH_MAX];
    snprintf(part, sizeof part, "%s.part", path);
    FILE *f = fopen(part, "wb");
    if (!f) {
        snprintf(err, cap, "cannot write %s: %s", part, strerror(errno));
        return -1;
    }
    int ok = fwrite(data, 1, len, f) == len;
    if (fclose(f) != 0) ok = 0;
    if (!ok) {
        unlink(part);
        snprintf(err, cap, "write failed: %s", part);
        return -1;
    }
    if (rename(part, path) != 0) {
        snprintf(err, cap, "rename %s -> %s: %s", part, path,
                 strerror(errno));
        unlink(part);
        return -1;
    }
    return 0;
}

static int pull_one(const VoicePackage *p, const char *mirror, int dry_run,
                    int force) {
    char base[PATH_MAX], dir[PATH_MAX], path[PATH_MAX], url[4096];
    char err[512];
    voice_home(p->kind, base, sizeof base);
    snprintf(dir, sizeof dir, "%s/%s", base, p->dir);
    printf("%s (%s, %d file%s, %.1f MB):\n", p->name, p->kind, p->nfiles,
           p->nfiles == 1 ? "" : "s", (double)package_bytes(p) / 1e6);
    if (!dry_run) kl_mkdir_p(dir);

    int failed = 0;
    for (int i = 0; i < p->nfiles && !failed; i++) {
        const VoiceFile *vf = &p->files[i];
        snprintf(path, sizeof path, "%s/%s", dir, vf->dest);
        if (!force && file_matches(path, vf->bytes)) {
            printf("  %-28s already installed\n", vf->dest);
            continue;
        }
        snprintf(url, sizeof url, "%s/%s/resolve/%s/%s", mirror, p->repo,
                 p->rev, vf->path);
        if (dry_run) {
            printf("  %-28s would fetch %s\n", vf->dest, url);
            continue;
        }
        char part[PATH_MAX];
        snprintf(part, sizeof part, "%s.part", path);
        if (force) unlink(part);
        if (fetch_url(url, part, err, sizeof err)) {
            fprintf(stderr, "kepler voice pull: %s: %s\n", p->name, err);
            failed = 1;
            break;
        }
        unsigned long long got = 0;
        if (!have_file(part, &got)) {
            fprintf(stderr, "kepler voice pull: %s: %s was not created\n",
                    p->name, part);
            failed = 1;
            break;
        }
        if (vf->bytes && got != vf->bytes) {
            fprintf(stderr, "kepler voice pull: %s: %s: size mismatch "
                            "(got %llu, expected %llu bytes)\n",
                    p->name, vf->dest, got, vf->bytes);
            unlink(part);
            failed = 1;
            break;
        }
        if (rename(part, path) != 0) {
            fprintf(stderr, "kepler voice pull: %s: rename %s: %s\n",
                    p->name, path, strerror(errno));
            unlink(part);
            failed = 1;
            break;
        }
        char hs[32];
        fmt_size(got, hs, sizeof hs);
        printf("  %-28s %s  %s\n", vf->dest, dry_run ? "would be" : "fetched",
               hs);
    }
    if (!failed && p->manifest) {
        char mpath[PATH_MAX];
        snprintf(mpath, sizeof mpath, "%s/kepler.json", dir);
        if (have_file(mpath, NULL) && !force) {
            printf("  %-28s kept existing\n", "kepler.json");
        } else if (dry_run) {
            printf("  %-28s would write manifest\n", "kepler.json");
        } else {
            if (write_atomic(mpath, p->manifest, strlen(p->manifest), err,
                             sizeof err)) {
                fprintf(stderr, "kepler voice pull: %s: %s\n", p->name, err);
                failed = 1;
            } else {
                printf("  %-28s written\n", "kepler.json");
            }
        }
    }
    if (!failed) {
        AsrStatus a;
        TtsStatus t;
        int ready = 0;
        if (!strcmp(p->kind, "asr")) {
            resolve_asr_at(dir, &a);
            ready = a.ready;
        } else {
            resolve_tts(&t);
            ready = t.ready;
        }
        if (!dry_run) printf("  %s: %s\n", p->name, ready ? "ready" : "not ready yet");
    }
    return failed ? 1 : 0;
}

static int pull_cmd(int argc, char **argv, int json) {
    (void)json;
    const char *mirror = NULL;
    int dry_run = 0, force = 0, all = 0, rc = 0;
    const VoicePackage *selected[8];
    int nsel = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dry-run")) { dry_run = 1; continue; }
        if (!strcmp(argv[i], "--force")) { force = 1; continue; }
        if (!strcmp(argv[i], "--mirror") && i + 1 < argc) {
            mirror = argv[++i];
            continue;
        }
        if ((!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h"))) {
            printf("usage: kepler voice pull [--dry-run] [--force] "
                   "[--mirror URL] <package|all>...\n"
                   "packages: gigaam-v4-ctc, gigaam-v4-rnnt (asr), "
                   "ru-vits (tts), all\n"
                   "mirror defaults to $KEPLER_VOICE_MIRROR or "
                   "https://huggingface.co\n");
            return 0;
        }
        if (argv[i][0] == '-') {
            fprintf(stderr, "kepler voice pull: unknown option %s\n", argv[i]);
            return 1;
        }
        if (name_eq(argv[i], "all")) { all = 1; continue; }
        const VoicePackage *p = package_find(argv[i]);
        if (!p) {
            fprintf(stderr, "kepler voice pull: unknown package '%s' "
                            "(try: gigaam-v4-ctc, gigaam-v4-rnnt, ru-vits, all)\n",
                    argv[i]);
            return 1;
        }
        int dup = 0;
        for (int j = 0; j < nsel; j++) if (selected[j] == p) dup = 1;
        if (!dup && nsel < 8) selected[nsel++] = p;
    }
    if (all) {
        for (int i = 0; i < N_PACKAGES && nsel < 8; i++) {
            int dup = 0;
            for (int j = 0; j < nsel; j++)
                if (selected[j] == &g_packages[i]) dup = 1;
            if (!dup) selected[nsel++] = &g_packages[i];
        }
    }
    if (!nsel) {
        fprintf(stderr, "usage: kepler voice pull [--dry-run] [--force] "
                        "[--mirror URL] <package|all>...\n");
        return 1;
    }
    if (!mirror || !*mirror) mirror = getenv("KEPLER_VOICE_MIRROR");
    if (!mirror || !*mirror) mirror = "https://huggingface.co";
    char mbuf[1024];
    snprintf(mbuf, sizeof mbuf, "%s", mirror);
    size_t ml = strlen(mbuf);
    while (ml > 8 && mbuf[ml - 1] == '/') mbuf[--ml] = 0;
    for (int i = 0; i < nsel; i++)
        if (pull_one(selected[i], mbuf, dry_run, force)) rc = 1;
    return rc;
}

static void voice_help(FILE *f) {
    fprintf(f,
"usage: kepler voice [status|list|check|pull]\n"
"\n"
"  status                 discovered ASR/TTS models and readiness (default)\n"
"  list                   installable packages and installed model dirs\n"
"  check [asr|tts]        verify both engines (or one) are ready\n"
"  pull [--dry-run] [--force] [--mirror URL] <pkg|all>...\n"
"                         fetch pinned packages into ~/.local/share/kepler\n"
"                         packages: gigaam-v4-ctc, gigaam-v4-rnnt (asr),\n"
"                                   ru-vits (tts)\n"
"\n"
"Global --json is honoured by status, list and check.\n");
}

int voice_cmd(int argc, char **argv, int json) {
    if (argc > 0 && argv[0] && argv[0][0]) {
        const char *sub = argv[0];
        if (!strcmp(sub, "help") || !strcmp(sub, "--help") ||
            !strcmp(sub, "-h")) {
            voice_help(stdout);
            return 0;
        }
        if (!strcmp(sub, "status") || !strcmp(sub, "st"))
            return status_cmd(argc, argv, json);
        if (!strcmp(sub, "list") || !strcmp(sub, "ls"))
            return list_cmd(argc, argv, json);
        if (!strcmp(sub, "check") || !strcmp(sub, "verify"))
            return check_cmd(argc, argv, json);
        if (!strcmp(sub, "pull") || !strcmp(sub, "install"))
            return pull_cmd(argc, argv, json);
        if (sub[0] == '-') {
            fprintf(stderr, "kepler voice: unknown option '%s'\n\n", sub);
            voice_help(stderr);
            return 1;
        }
        fprintf(stderr, "kepler voice: unknown subcommand '%s'\n\n", sub);
        voice_help(stderr);
        return 1;
    }
    return status_cmd(argc, argv, json);
}
