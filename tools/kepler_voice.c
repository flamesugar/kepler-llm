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
#include "vad.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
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

#define VOICE_MAX_FILES 8

// ---- package catalogue ----------------------------------------------------

typedef struct {
    const char *path;              // path inside the repository / archive
    const char *dest;              // file name in the installed directory
    unsigned long long bytes;      // exact size at the pinned revision
    const char *sha256;            // optional archive-member/local digest
    int local;                     // bundled data/<path> instead of the mirror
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
    VoiceFile files[VOICE_MAX_FILES];
    // Single ustar archive whose members are listed in files[]. When set the
    // archive (not each member) is downloaded, verified by size and SHA-256,
    // then safely extracted into pinned destination names.
    const char *archive;
    unsigned long long archive_bytes;
    const char *archive_sha256;
    int check_sha256;              // verify non-archive file digests on pull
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

static const char k_rnnt_stream_manifest[] =
    "{\n"
    "  \"kind\": \"asr\",\n"
    "  \"family\": \"gigaam\",\n"
    "  \"graph\": \"step.onnx\",\n"
    "  \"frontend\": \"frontend.onnx\",\n"
    "  \"decoder\": \"decoder.onnx\",\n"
    "  \"joint\": \"joint.onnx\",\n"
    "  \"vocab\": \"pieces.txt\",\n"
    "  \"vocab_format\": \"lines\",\n"
    "  \"audio_input\": \"features\",\n"
    "  \"length_input\": \"feature_lengths\",\n"
    "  \"encoded_output\": \"encoded\",\n"
    "  \"lengths_output\": \"encoded_lengths\",\n"
    "  \"future_context_ms\": 640,\n"
    "  \"max_tokens_per_step\": 3\n"
    "}\n";

static const char k_tts_manifest[] =
    "{\n"
    "  \"kind\": \"tts\",\n"
    "  \"family\": \"vits\",\n"
    "  \"rate\": 16000,\n"
    "  \"text_profile\": \"grapheme\",\n"
    "  \"speaker\": 0\n"
    "}\n";

static const char k_silero_manifest[] =
    "{\n"
    "  \"kind\": \"tts\",\n"
    "  \"family\": \"silero\",\n"
    "  \"name\": \"Silero v5.6 Russian\",\n"
    "  \"version\": \"5.6\",\n"
    "  \"graph\": \"acoustic_v5_6_ru.onnx\",\n"
    "  \"dur_graph\": \"dur_predictor_v5_6_ru.onnx\",\n"
    "  \"pitch_graph\": \"pitch_predictor_v5_6_ru.onnx\",\n"
    "  \"vocoder_graph\": \"vocoder_v5_6_ru.onnx\",\n"
    "  \"text_config\": \"silero_ru.json\",\n"
    "  \"ngram_graph\": \"ngram_core.onnx\",\n"
    "  \"ngrams\": \"silero_ngrams.tsv\",\n"
    "  \"rate\": 48000,\n"
    "  \"speaker\": \"xenia\"\n"
    "}\n";

static const char k_vad_manifest[] =
    "{\n"
    "  \"kind\": \"vad\",\n"
    "  \"family\": \"gigaam-vad\",\n"
    "  \"graph\": \"vad.onnx\"\n"
    "}\n";

static const VoicePackage g_packages[] = {
    {
        "gigaam-v4-ctc", "asr", "gigaam-v4-ctc",
        "istupakov/gigaam-v4-onnx",
        "ca06ac6f19de8e321a12e6a7804fc0975a04d293",
        "GigaAM-v4 CTC int8, 64-mel built in, 16 kHz",
        k_asr_manifest, 2,
        {
            { "v4_ctc.int8.onnx", "model.onnx", 250327515ULL, NULL, 0 },
            { "v4_ctc_e2e_vocab.txt", "v4_ctc_e2e_vocab.txt", 843ULL, NULL, 0 },
        },
        NULL, 0, NULL, 0,
    },
    {
        "gigaam-v4-rnnt", "asr", "gigaam-v4-rnnt",
        "istupakov/gigaam-v4-onnx",
        "ca06ac6f19de8e321a12e6a7804fc0975a04d293",
        "GigaAM-v4 RNN-T int8 (encoder+decoder+joint), 64-mel built in, 16 kHz",
        k_rnnt_manifest, 4,
        {
            { "v4_rnnt_encoder.int8.onnx", "model.onnx", 249687548ULL, NULL, 0 },
            { "v4_rnnt_e2e_decoder.int8.onnx",
              "v4_rnnt_e2e_decoder.int8.onnx", 2156674ULL, NULL, 0 },
            { "v4_rnnt_e2e_joint.int8.onnx", "v4_rnnt_e2e_joint.int8.onnx",
              704031ULL, NULL, 0 },
            { "v4_rnnt_e2e_vocab.txt", "v4_rnnt_e2e_vocab.txt", 9982ULL, NULL, 0 },
        },
        NULL, 0, NULL, 0,
    },
    {
        "gigaam-v4-rnnt-stream", "asr", "gigaam-v4-rnnt-stream",
        "Tdhdcd/gigaam-v4-rnnt-stream-int8-onnx",
        "8bfa195d60dac36259ad86d1a5ac0e2d9e1a0bad",
        "GigaAM-v4 streaming RNN-T int8 (stateful frontend+step+decoder+joint), 64-mel built in, 16 kHz",
        k_rnnt_stream_manifest, 5,
        {
            { "frontend.onnx", "frontend.onnx", 3228802ULL,
              "5fd2b06f0a83b1206d88b2a32c5785bcdf261005cc176aa65b74c4d94ca3ac84", 0 },
            { "step.onnx", "step.onnx", 240140760ULL,
              "edbf6dea84cdf5fc769026db8ea2ed9cdb095c30b06d9543576d8e7b28596d30", 0 },
            { "decoder.onnx", "decoder.onnx", 4599970ULL,
              "087ea392f825547ecc707e37f091d31ab211ec3ca2ee23dd86298d07621d4545", 0 },
            { "joint.onnx", "joint.onnx", 2712938ULL,
              "4964b0a350f35c78da1d100705b83fe05dfdf95e8535b970192985385f366ed7", 0 },
            { "pieces.txt", "pieces.txt", 5961ULL,
              "73b3f2e0d0eca5d15cf153d5611108ac8f3552926c2c58df16679ec6829a2c3d", 0 },
        },
        "gigaam-v4-rnnt-stream-int8.tar", 250695680ULL,
        "819f8f3bf414c6316543119b3658c8d30d5eac038205f961d08c19518ade13a5",
        0,
    },
    {
        "gigaam-vad", "vad", "gigaam-vad",
        "istupakov/gigaam-vad-onnx",
        "17f30d12288ec3d3ab8daa698b8d79d6b5eabfbb",
        "GigaAM-v4 VAD, shared 64-mel frontend, 16 kHz",
        k_vad_manifest, 3,
        {
            { "vad.onnx", "vad.onnx", 8052755ULL,
              "d1f2e2626681d7556b4668ef28e8c5b849c845c0be8e792fdf51d2f78d397e0e", 0 },
            { "config.json", "config.json", 35ULL,
              "17f2835760d23bff68edfc014c3053683417f9c98749f8262173a9d019017154", 0 },
            { "vad.yaml", "vad.yaml", 585ULL,
              "f153b09d1dda517b5481eec6236489559941a7ca734673d39c57267e2d43131f", 0 },
        },
        NULL, 0, NULL, 0,
    },
    {
        "silero-v5-6-ru", "tts", "silero_v5_6_ru",
        "aiparkmsg/silero-tts-v5_6_ru",
        "e292af96a257b3015689647dd31f1b80c092c62f",
        "Silero TTS v5.6 Russian, 5 speakers, emphasis, 48 kHz (CC BY-NC-SA 4.0)",
        k_silero_manifest, 7,
        {
            { "onnx/acoustic_v5_6_ru.onnx", "acoustic_v5_6_ru.onnx",
              26440521ULL,
              "da129dfadbd10741d836b9401508a257e24615d9d60af03811549a8f14bf6a57",
              0 },
            { "onnx/dur_predictor_v5_6_ru.onnx",
              "dur_predictor_v5_6_ru.onnx", 2529033ULL,
              "0c2b7aa3ecf4b7288ea158228ada75eb966b8a10b5bf38bb1445498247d95c0c",
              0 },
            { "onnx/pitch_predictor_v5_6_ru.onnx",
              "pitch_predictor_v5_6_ru.onnx", 2528662ULL,
              "b280b2bd65a0f36f750fe9de80a37c605c2af29b97a4d2cd90308c88a920346c",
              0 },
            { "onnx/vocoder_v5_6_ru.onnx", "vocoder_v5_6_ru.onnx",
              150783704ULL,
              "723df4f52b5dacebfc4fb96505be30f625f66a983e2fcc892ebb480bcd3e4d9a",
              0 },
            { "onnx/ngram_core.onnx", "ngram_core.onnx", 8248515ULL,
              "ba02557b9e135b39dc25626c352c36af633fc94f97aba28949b52bf4dcb190d6",
              0 },
            { "silero_ru.json", "silero_ru.json", 2670913ULL,
              "d3a4d41cd6ba2e1babc7d0e1a5511999ba323531b705194bca89b3e44b7e7c31",
              0 },
            { "silero_ngrams.tsv", "silero_ngrams.tsv", 1862053ULL,
              "138806e763967ce61165132356ae7e02773186ce6dfab1bdcd006769e4edbe50",
              1 },
        },
        NULL, 0, NULL, 1,
    },
    {
        "ru-vits", "tts", "ru_vits",
        "utrobinmv/tts_ru_free_hf_vits_low_multispeaker",
        "0e9a39581aac24f21487004f7e4f6c4c8c441de2",
        "Russian VITS, two speakers, 16 kHz",
        k_tts_manifest, 3,
        {
            { "model.onnx", "model.onnx", 50849741ULL, NULL, 0 },
            { "vocab.json", "vocab.json", 507ULL, NULL, 0 },
            { "config.json", "config.json", 1741ULL, NULL, 0 },
        },
        NULL, 0, NULL, 0,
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
    else if (name_eq(arg, "rnnt-stream") || name_eq(arg, "stream"))
        arg = "gigaam-v4-rnnt-stream";
    else if (name_eq(arg, "vad")) arg = "gigaam-vad";
    else if (name_eq(arg, "tts") || name_eq(arg, "silero") ||
             name_eq(arg, "silero-v5") || name_eq(arg, "silero-v5-6") ||
             name_eq(arg, "silero-tts") || name_eq(arg, "v5-6") ||
             name_eq(arg, "v5-6-ru"))
        arg = "silero-v5-6-ru";
    for (int i = 0; i < N_PACKAGES; i++)
        if (name_eq(arg, g_packages[i].name) ||
            name_eq(arg, g_packages[i].dir))
            return &g_packages[i];
    return NULL;
}

static unsigned long long package_bytes(const VoicePackage *p) {
    if (p->archive && p->archive_bytes) return p->archive_bytes;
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

// Locate a support file shipped in the repository/install prefix under data/.
// The executable lives in tools/ (source tree) or lib/kepler-llm/bin/ (make
// install and release archives), so ../data is correct in both layouts.
static int bundled_data_path(const char *name, char *out, size_t cap) {
    const char *dir = getenv("KEPLER_DATA_DIR");
    if (dir && *dir) {
        snprintf(out, cap, "%s/%s", dir, name);
        return have_file(out, NULL) ? 0 : -1;
    }
    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;                 // .../tools or .../lib/kepler-llm/bin
            slash = strrchr(exe, '/');
            if (slash) *slash = 0;      // .../repo or .../lib/kepler-llm
            snprintf(out, cap, "%s/data/%s", exe, name);
            if (have_file(out, NULL)) return 0;
        }
    }
    snprintf(out, cap, "data/%s", name);
    return have_file(out, NULL) ? 0 : -1;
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
    int streaming;                 // stateful streaming RNN-T package
    int context_ms;                // streaming future context (0 otherwise)
    int mel_builtin;               // the embedded 161x64 matrix will be used
    int mel_file;                  // explicit/default mel file is present
    char model[PATH_MAX];          // what asr_default_model() returned
    char dir[PATH_MAX];            // installed directory when model is a dir
    char graph[PATH_MAX];
    char frontend[PATH_MAX];
    char decoder[PATH_MAX];
    char joint[PATH_MAX];
    char vocab[PATH_MAX];
    char mel[PATH_MAX];
    char problem[512];             // first missing piece when !ready
} AsrStatus;

typedef struct {
    int found;
    int ready;
    int silero;                    // Silero v5.6 four-graph chain
    int speakers;                  // from config.json/silero_ru.json, 1 when unknown
    int speaker_default;           // manifest/env speaker
    char speaker_name[64];         // Silero speaker name (or empty for VITS)
    int rate;
    char model[PATH_MAX];          // directory or graph path
    char dir[PATH_MAX];            // installed directory when model is a dir
    char graph[PATH_MAX];
    char vocab[PATH_MAX];
    char config[PATH_MAX];
    char dur_graph[PATH_MAX];
    char pitch_graph[PATH_MAX];
    char vocoder_graph[PATH_MAX];
    char text_config[PATH_MAX];
    char ngram_graph[PATH_MAX];
    char ngrams[PATH_MAX];
    char problem[512];
} TtsStatus;

typedef struct {
    int found;
    int ready;
    char model[PATH_MAX];
    char dir[PATH_MAX];
    char graph[PATH_MAX];
    char problem[512];
} VadStatus;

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

    const char *mfront = manifest_get(&mf, "frontend");
    const char *md = manifest_get(&mf, "decoder");
    const char *mj = manifest_get(&mf, "joint");
    s->rnnt = (mfront && *mfront) || (md && *md) || (mj && *mj) ||
              asr_rnnt_name(s->graph);
    if (mfront && *mfront) {
        s->streaming = 1;
        s->rnnt = 1;
        model_side_path(m, mfront, s->frontend, sizeof s->frontend);
        s->context_ms = manifest_int(&mf, "future_context_ms", 640);
    }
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
    if (s->streaming && !have_file(s->frontend, NULL)) {
        snprintf(s->problem, sizeof s->problem, "frontend graph missing: %s",
                 s->frontend);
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

static void resolve_vad_at(const char *forced_model, VadStatus *s) {
    memset(s, 0, sizeof *s);
    const char *m = forced_model && *forced_model ? forced_model
                                                  : vad_default_model();
    if (!m || !*m) {
        snprintf(s->problem, sizeof s->problem,
                 "no model (run: kepler voice pull gigaam-vad)");
        return;
    }
    s->found = 1;
    snprintf(s->model, sizeof s->model, "%s", m);
    KeplerManifest mf;
    if (manifest_read_checked(m, "KEPLER_VAD_MANIFEST", &mf,
                              s->problem, sizeof s->problem))
        return;
    const char *mg = manifest_get(&mf, "graph");
    if (model_is_dir(m)) {
        snprintf(s->dir, sizeof s->dir, "%s", m);
        if (mg && *mg)
            model_side_path(m, mg, s->graph, sizeof s->graph);
        else
            model_side_path(m, "vad.onnx", s->graph, sizeof s->graph);
    } else {
        snprintf(s->graph, sizeof s->graph, "%s", m);
    }
    manifest_free(&mf);
    if (!have_file(s->graph, NULL)) {
        snprintf(s->problem, sizeof s->problem, "graph missing: %s", s->graph);
        return;
    }
    s->ready = 1;
}

static void resolve_vad(VadStatus *s) {
    resolve_vad_at(NULL, s);
}

// Parse the flat "speakers": {"aidar": 0, ...} object in silero_ru.json.
// Select by name when want is set, otherwise by numeric speaker id.
static int silero_speaker_info(const char *path, int *count, const char *want,
                               int want_id, int *found_id, char *matched,
                               size_t cap) {
    *count = 0;
    if (found_id) *found_id = -1;
    if (matched && cap) matched[0] = 0;
    char *text = read_text(path, NULL);
    if (!text) return -1;
    const char *p = strstr(text, "\"speakers\"");
    if (!p) { free(text); return -1; }
    p = strchr(p, '{');
    if (!p) { free(text); return -1; }
    p++;
    while (*p) {
        while (*p && *p != '"' && *p != '}') p++;
        if (!*p || *p == '}') break;
        p++;
        char name[64];
        size_t nl = 0;
        while (*p && *p != '"' && nl + 1 < sizeof name) name[nl++] = *p++;
        while (*p && *p != '"') p++;
        if (*p != '"') break;
        p++;
        name[nl] = 0;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':')
            p++;
        char *end = NULL;
        long id = strtol(p, &end, 10);
        if (end == p) break;
        p = end;
        (*count)++;
        int hit = (want && *want) ? !strcmp(name, want) : (int)id == want_id;
        if (hit) {
            if (found_id) *found_id = (int)id;
            if (matched && cap) snprintf(matched, cap, "%s", name);
        }
    }
    free(text);
    return *count > 0 ? 0 : -1;
}

static void resolve_tts_at(const char *forced_model, TtsStatus *s) {
    memset(s, 0, sizeof *s);
    s->rate = 16000;
    s->speakers = 1;
    const char *d = forced_model && *forced_model ? forced_model
                                                  : tts_default_model();
    if (!d || !*d) {
        s->silero = 1;
        s->rate = 48000;
        snprintf(s->problem, sizeof s->problem,
                 "no model (run: kepler voice pull silero-v5-6-ru)");
        return;
    }
    s->found = 1;
    snprintf(s->model, sizeof s->model, "%s", d);
    if (model_is_dir(d)) snprintf(s->dir, sizeof s->dir, "%s", d);
    // Keep the header/family honest even when the manifest is missing or
    // malformed: an installed silero_v5_6_ru directory is still Silero.
    s->silero = strstr(d, "silero_v5_6_ru") != NULL;
    if (s->silero) s->rate = 48000;

    KeplerManifest mf;
    if (manifest_read_checked(d, "KEPLER_TTS_MANIFEST", &mf,
                              s->problem, sizeof s->problem))
        return;

    const char *family = manifest_get(&mf, "family");
    s->silero = (family && !strcmp(family, "silero")) ||
                strstr(d, "silero_v5_6_ru") != NULL;
    if (!s->silero) s->rate = 16000;
    if (s->silero) {
        s->rate = 48000;
        const char *mg = manifest_get(&mf, "graph");
        if (model_is_dir(d)) {
            if (mg && *mg)
                model_side_path(d, mg, s->graph, sizeof s->graph);
            else
                model_side_path(d, "acoustic_v5_6_ru.onnx", s->graph,
                                sizeof s->graph);
        } else {
            snprintf(s->graph, sizeof s->graph, "%s", d);
        }
        const char *v = manifest_get(&mf, "dur_graph");
        model_side_path(d, v && *v ? v : "dur_predictor_v5_6_ru.onnx",
                        s->dur_graph, sizeof s->dur_graph);
        v = manifest_get(&mf, "pitch_graph");
        model_side_path(d, v && *v ? v : "pitch_predictor_v5_6_ru.onnx",
                        s->pitch_graph, sizeof s->pitch_graph);
        v = manifest_get(&mf, "vocoder_graph");
        model_side_path(d, v && *v ? v : "vocoder_v5_6_ru.onnx",
                        s->vocoder_graph, sizeof s->vocoder_graph);
        v = manifest_get(&mf, "text_config");
        model_side_path(d, v && *v ? v : "silero_ru.json", s->text_config,
                        sizeof s->text_config);
        v = manifest_get(&mf, "ngram_graph");
        model_side_path(d, v && *v ? v : "ngram_core.onnx", s->ngram_graph,
                        sizeof s->ngram_graph);
        v = manifest_get(&mf, "ngrams");
        model_side_path(d, v && *v ? v : "silero_ngrams.tsv", s->ngrams,
                        sizeof s->ngrams);
        int manifest_rate = manifest_int(&mf, "rate", 48000);
        if (manifest_rate >= 8000 && manifest_rate <= 96000)
            s->rate = manifest_rate;
        char sp[64];
        v = manifest_get(&mf, "speaker");
        snprintf(sp, sizeof sp, "%s", v && *v ? v : "xenia");
        manifest_free(&mf);
        if (!have_file(s->graph, NULL)) {
            snprintf(s->problem, sizeof s->problem, "graph missing: %s",
                     s->graph);
            return;
        }
        if (!have_file(s->dur_graph, NULL)) {
            snprintf(s->problem, sizeof s->problem,
                     "duration graph missing: %s", s->dur_graph);
            return;
        }
        if (!have_file(s->pitch_graph, NULL)) {
            snprintf(s->problem, sizeof s->problem, "pitch graph missing: %s",
                     s->pitch_graph);
            return;
        }
        if (!have_file(s->vocoder_graph, NULL)) {
            snprintf(s->problem, sizeof s->problem, "vocoder graph missing: %s",
                     s->vocoder_graph);
            return;
        }
        if (!have_file(s->text_config, NULL)) {
            snprintf(s->problem, sizeof s->problem, "text config missing: %s",
                     s->text_config);
            return;
        }
        if (!have_file(s->ngram_graph, NULL)) {
            snprintf(s->problem, sizeof s->problem, "ngram graph missing: %s",
                     s->ngram_graph);
            return;
        }
        if (!have_file(s->ngrams, NULL)) {
            snprintf(s->problem, sizeof s->problem,
                     "ngram dictionary missing: %s", s->ngrams);
            return;
        }
        const char *esp = getenv("KEPLER_TTS_SPEAKER");
        if (esp && *esp) snprintf(sp, sizeof sp, "%s", esp);
        char *send = NULL;
        long spnum = strtol(sp, &send, 10);
        int count = 0, id = -1;
        if (send && send != sp && *send == 0) {
            if (spnum < 0 || spnum > 1024) {
                snprintf(s->problem, sizeof s->problem,
                         "unknown silero speaker '%s'", sp);
                return;
            }
            if (silero_speaker_info(s->text_config, &count, NULL, (int)spnum,
                                    &id, s->speaker_name,
                                    sizeof s->speaker_name)) {
                snprintf(s->problem, sizeof s->problem,
                         "silero text config missing speakers: %s",
                         s->text_config);
                return;
            }
            if (id < 0) {
                snprintf(s->problem, sizeof s->problem,
                         "unknown silero speaker '%s'", sp);
                return;
            }
            s->speaker_default = (int)spnum;
        } else {
            if (silero_speaker_info(s->text_config, &count, sp, -1, &id,
                                    s->speaker_name,
                                    sizeof s->speaker_name)) {
                snprintf(s->problem, sizeof s->problem,
                         "silero text config missing speakers: %s",
                         s->text_config);
                return;
            }
            if (id < 0) {
                snprintf(s->problem, sizeof s->problem,
                         "unknown silero speaker '%s'", sp);
                return;
            }
            s->speaker_default = id;
        }
        s->speakers = count > 0 ? count : 1;
        s->ready = 1;
        return;
    }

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

static void resolve_tts(TtsStatus *s) {
    resolve_tts_at(NULL, s);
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
        printf("  hint:   kepler voice pull gigaam-v4-ctc|gigaam-v4-rnnt"
               "|gigaam-v4-rnnt-stream\n");
        return;
    }
    if (a->dir[0]) printf("  dir:    %s/\n", a->dir);
    if (a->streaming)
        printf("  mode:   RNN-T streaming (frontend+step+decoder+joint, %d ms)\n",
               a->context_ms);
    else
        printf("  mode:   %s\n",
               a->rnnt ? "RNN-T (encoder+decoder+joint)" : "CTC");
    print_path_line("graph:", a->graph, 0);
    if (a->streaming) print_path_line("frontend:", a->frontend, 0);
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
    int silero = t->silero || !t->found;
    printf("TTS (native %s): %s\n", silero ? "Silero v5.6" : "VITS",
           t->ready ? "ready" : (t->found ? "incomplete" : "not installed"));
    if (!t->found) {
        printf("  %s\n", t->problem);
        printf("  hint:   kepler voice pull silero-v5-6-ru\n");
        return;
    }
    if (t->dir[0]) printf("  dir:    %s/\n", t->dir);
    print_path_line("graph:", t->graph, 0);
    if (t->silero) {
        print_path_line("dur:", t->dur_graph, 0);
        print_path_line("pitch:", t->pitch_graph, 0);
        print_path_line("vocoder:", t->vocoder_graph, 0);
        print_path_line("text:", t->text_config, 0);
        print_path_line("ngram:", t->ngram_graph, 0);
        print_path_line("dict:", t->ngrams, 0);
    } else {
        print_path_line("vocab:", t->vocab, 0);
        print_path_line("config:", t->config, 0);
    }
    printf("  rate:   %d Hz\n", t->rate);
    printf("  voices: %d (speaker %d", t->speakers, t->speaker_default);
    if (t->silero && t->speaker_name[0])
        printf(" = %s", t->speaker_name);
    if (t->speakers > 1) printf(", KEPLER_TTS_SPEAKER=0..%d", t->speakers - 1);
    printf(")\n");
    if (!t->ready) printf("  problem: %s\n", t->problem);
    else if (t->silero)
        printf("  hint:   KEPLER_TTS_SPEAKER=name|0..%d, speak in kepler chat\n",
               t->speakers > 0 ? t->speakers - 1 : 0);
    else printf("  hint:   KEPLER_TTS_GPU=1/0, speak in kepler chat\n");
}

static void print_vad_human(const VadStatus *v) {
    printf("VAD (native GigaAM): %s\n",
           v->ready ? "ready" : (v->found ? "incomplete" : "not installed"));
    if (!v->found) {
        printf("  %s\n", v->problem);
        printf("  hint:   kepler voice pull gigaam-vad\n");
        return;
    }
    if (v->dir[0]) printf("  dir:    %s/\n", v->dir);
    print_path_line("graph:", v->graph, 0);
    if (!v->ready) printf("  problem: %s\n", v->problem);
    else printf("  hint:   KEPLER_VAD_GPU=1/0, native VAD trims chat --mic\n");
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
    VadStatus v;
    resolve_asr(&a);
    resolve_tts(&t);
    resolve_vad(&v);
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
        print_json_path(f, "frontend", a.streaming ? a.frontend : NULL);
        fputs(",\"streaming\":", f);
        fputs(a.streaming ? "true" : "false", f);
        fprintf(f, ",\"context_ms\":%d,", a.context_ms);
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
        fputs("},\"vad\":{\"ready\":", f);
        fprintf(f, "%s", v.ready ? "true" : "false");
        fputs(",\"installed\":", f);
        fprintf(f, "%s", v.found ? "true" : "false");
        fputc(',', f);
        print_json_path(f, "model", v.model);
        fputc(',', f);
        print_json_path(f, "graph", v.graph);
        fputs(",\"problem\":", f);
        if (v.problem[0]) json_print_str(f, v.problem);
        else fputs("null", f);
        fputs("},\"tts\":{\"ready\":", f);
        fprintf(f, "%s", t.ready ? "true" : "false");
        fputs(",\"installed\":", f);
        fprintf(f, "%s", t.found ? "true" : "false");
        fputc(',', f);
        print_json_path(f, "model", t.model);
        fputc(',', f);
        fputs("\"family\":", f);
        json_print_str(f, t.silero || !t.found ? "silero" : "vits");
        fputc(',', f);
        print_json_path(f, "graph", t.graph);
        fputc(',', f);
        print_json_path(f, "vocab", t.vocab);
        fputc(',', f);
        print_json_path(f, "config", t.config);
        fputc(',', f);
        print_json_path(f, "dur_graph", t.silero ? t.dur_graph : NULL);
        fputc(',', f);
        print_json_path(f, "pitch_graph", t.silero ? t.pitch_graph : NULL);
        fputc(',', f);
        print_json_path(f, "vocoder_graph",
                        t.silero ? t.vocoder_graph : NULL);
        fputc(',', f);
        print_json_path(f, "text_config", t.silero ? t.text_config : NULL);
        fputc(',', f);
        print_json_path(f, "ngram_graph", t.silero ? t.ngram_graph : NULL);
        fputc(',', f);
        print_json_path(f, "ngrams", t.silero ? t.ngrams : NULL);
        fprintf(f, ",\"rate\":%d,\"speakers\":%d,\"speaker\":%d,"
                   "\"speaker_name\":", t.rate, t.speakers,
                t.speaker_default);
        if (t.silero && t.speaker_name[0]) json_print_str(f, t.speaker_name);
        else fputs("null", f);
        fputs(",\"problem\":", f);
        if (t.problem[0]) json_print_str(f, t.problem);
        else fputs("null", f);
        fputs("}}\n", f);
        return 0;
    }
    print_asr_human(&a);
    print_tts_human(&t);
    print_vad_human(&v);
    return 0;
}

static int status_ready(const AsrStatus *a, const TtsStatus *t,
                        int want_asr, int want_tts) {
    if (want_asr && !a->ready) return 0;
    if (want_tts && !t->ready) return 0;
    return 1;
}

static int check_cmd(int argc, char **argv, int json) {
    int want_asr = 1, want_tts = 1, want_vad = 0;
    if (argc > 1) {
        if (argc > 2) {
            fprintf(stderr, "usage: kepler voice check [asr|tts|vad]\n");
            return 1;
        }
        if (name_eq(argv[1], "asr")) want_tts = 0;
        else if (name_eq(argv[1], "tts")) want_asr = 0;
        else if (name_eq(argv[1], "vad")) {
            want_asr = 0;
            want_tts = 0;
            want_vad = 1;
        } else if (!name_eq(argv[1], "all")) {
            fprintf(stderr, "usage: kepler voice check [asr|tts|vad]\n");
            return 1;
        }
    }
    AsrStatus a;
    TtsStatus t;
    VadStatus v;
    resolve_asr(&a);
    resolve_tts(&t);
    resolve_vad(&v);
    int ok = status_ready(&a, &t, want_asr, want_tts) &&
             (!want_vad || v.ready);
    if (json) {
        FILE *f = stdout;
        int first = 1;
        fputc('{', f);
        if (want_asr) {
            fputs("\"asr\":{\"ready\":", f);
            fprintf(f, "%s,\"mode\":", a.ready ? "true" : "false");
            json_print_str(f, a.rnnt ? "rnnt" : "ctc");
            fputs(",\"streaming\":", f);
            fputs(a.streaming ? "true" : "false", f);
            fputs(",\"problem\":", f);
            if (a.problem[0]) json_print_str(f, a.problem);
            else fputs("null", f);
            fputc('}', f);
            first = 0;
        }
        if (want_tts) {
            if (!first) fputc(',', f);
            fputs("\"tts\":{\"ready\":", f);
            fprintf(f, "%s,\"problem\":", t.ready ? "true" : "false");
            if (t.problem[0]) json_print_str(f, t.problem);
            else fputs("null", f);
            fputc('}', f);
            first = 0;
        }
        if (want_vad) {
            if (!first) fputc(',', f);
            fputs("\"vad\":{\"ready\":", f);
            fprintf(f, "%s,\"problem\":", v.ready ? "true" : "false");
            if (v.problem[0]) json_print_str(f, v.problem);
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
    if (want_vad)
        printf("vad: %s%s%s\n", v.ready ? "ready" : "not ready",
               v.ready ? "" : " - ", v.ready ? "" : v.problem);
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
    char asr_dirs[32][256], tts_dirs[32][256], vad_dirs[32][256];
    int nasr = list_subdirs("asr", asr_dirs, 32);
    int ntts = list_subdirs("tts", tts_dirs, 32);
    int nvad = list_subdirs("vad", vad_dirs, 32);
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
        fputs("],\"vad\":[", f);
        for (int i = 0; i < nvad; i++) {
            if (i) fputc(',', f);
            json_print_str(f, vad_dirs[i]);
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
    voice_home("vad", base, sizeof base);
    printf("  vad:");
    for (int i = 0; i < nvad; i++) printf(" %s", vad_dirs[i]);
    if (!nvad) printf(" (none)");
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
        snprintf(err, cap, "cannot open local file %s: %s", src,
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

// ---- SHA-256 + safe ustar extraction --------------------------------------

typedef struct {
    uint32_t s[8];
    uint64_t total;
    unsigned char buf[64];
    size_t n;
} Sha256;

static uint32_t sha_rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

static void sha256_block(Sha256 *c, const unsigned char *p) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
               ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^
                      (w[i - 15] >> 3);
        uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^
                      (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c->s[0], b = c->s[1], cc = c->s[2], d = c->s[3];
    uint32_t e = c->s[4], f = c->s[5], g = c->s[6], h = c->s[7];
    for (int k = 0; k < 64; k++) {
        uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + K[k] + w[k];
        uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->s[0] += a; c->s[1] += b; c->s[2] += cc; c->s[3] += d;
    c->s[4] += e; c->s[5] += f; c->s[6] += g; c->s[7] += h;
}

static void sha256_init(Sha256 *c) {
    c->s[0] = 0x6a09e667u; c->s[1] = 0xbb67ae85u;
    c->s[2] = 0x3c6ef372u; c->s[3] = 0xa54ff53au;
    c->s[4] = 0x510e527fu; c->s[5] = 0x9b05688cu;
    c->s[6] = 0x1f83d9abu; c->s[7] = 0x5be0cd19u;
    c->total = 0;
    c->n = 0;
}

static void sha256_update(Sha256 *c, const void *data, size_t len) {
    const unsigned char *p = data;
    c->total += len;
    while (len) {
        size_t take = 64 - c->n;
        if (take > len) take = len;
        memcpy(c->buf + c->n, p, take);
        c->n += take;
        p += take;
        len -= take;
        if (c->n == 64) { sha256_block(c, c->buf); c->n = 0; }
    }
}

static void sha256_final(Sha256 *c, char hex[65]) {
    uint64_t bits = c->total * 8;
    unsigned char pad = 0x80;
    sha256_update(c, &pad, 1);
    unsigned char zero = 0;
    while (c->n != 56) sha256_update(c, &zero, 1);
    unsigned char len[8];
    for (int i = 0; i < 8; i++)
        len[i] = (unsigned char)(bits >> (56 - i * 8));
    // Append length without recounting it into total (total is no longer used).
    for (int i = 0; i < 8; i++) c->buf[c->n++] = len[i];
    sha256_block(c, c->buf);
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 4; j++) {
            unsigned v = (c->s[i] >> (24 - j * 8)) & 0xff;
            hex[i * 8 + j * 2] = hx[v >> 4];
            hex[i * 8 + j * 2 + 1] = hx[v & 15];
        }
    hex[64] = 0;
}

static int sha256_file_hex(const char *path, char hex[65]) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    Sha256 c;
    sha256_init(&c);
    unsigned char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0)
        sha256_update(&c, buf, n);
    int bad = ferror(f);
    fclose(f);
    if (bad) return -1;
    sha256_final(&c, hex);
    return 0;
}

// A package file is installed when its size matches and, for pinned
// downloads/local support files, so does its SHA-256.
static int voice_file_installed(const char *path, const VoiceFile *vf,
                                int verify_sha) {
    if (!file_matches(path, vf->bytes)) return 0;
    if (!vf->sha256 || !(verify_sha || vf->local)) return 1;
    char hex[65] = {0};
    return sha256_file_hex(path, hex) == 0 &&
           strcasecmp(hex, vf->sha256) == 0;
}

static int tar_octal(const unsigned char *f, size_t n,
                     unsigned long long *out) {
    if (n && (f[0] & 0x80)) {
        // GNU base-256 (only positive values ≤ 63 bits are meaningful here).
        if (f[0] != 0x80) return -1;
        unsigned long long v = 0;
        for (size_t i = 1; i < n; i++) {
            if (v >> 56) return -1;
            v = (v << 8) | f[i];
        }
        *out = v;
        return 0;
    }
    size_t i = 0;
    while (i < n && (f[i] == ' ' || f[i] == '\0')) i++;
    unsigned long long v = 0;
    int any = 0;
    for (; i < n && f[i] >= '0' && f[i] <= '7'; i++) {
        if (v >> 60) return -1;
        v = (v << 3) + (unsigned)(f[i] - '0');
        any = 1;
    }
    while (i < n && (f[i] == ' ' || f[i] == '\0')) i++;
    if (i != n || (!any && i)) {
        // A completely zeroed numeric field is valid and means 0.
        int allzero = 1;
        for (size_t k = 0; k < n; k++)
            if (f[k] != '\0' && f[k] != ' ') allzero = 0;
        if (!allzero) return -1;
    }
    *out = v;
    return 0;
}

static int tar_header_check(const unsigned char *h) {
    if (memcmp(h + 257, "ustar", 5) != 0) return -1;
    unsigned long long want = 0;
    if (tar_octal(h + 148, 8, &want)) return -1;
    unsigned long long sum = 0;
    for (int i = 0; i < 512; i++)
        sum += (i >= 148 && i < 156) ? (unsigned char)' ' : h[i];
    return sum == want ? 0 : -1;
}

static int tar_member_path(const unsigned char *h, char *out, size_t cap) {
    char name[101], prefix[156];
    memcpy(name, h, 100);
    name[100] = 0;
    memcpy(prefix, h + 345, 155);
    prefix[155] = 0;
    if (name[0] == '\0') return -1;
    if (name[0] == '/' || prefix[0] == '/') return -1;
    const char *parts[2] = { prefix, name };
    int first = 1;
    size_t n = 0;
    for (int p = 0; p < 2; p++) {
        if (!parts[p][0]) continue;
        size_t l = strlen(parts[p]);
        if (!first) {
            if (n + 1 >= cap) return -1;
            out[n++] = '/';
        }
        if (n + l >= cap) return -1;
        memcpy(out + n, parts[p], l);
        n += l;
        first = 0;
    }
    out[n] = 0;
    // Reject any .. path component.
    const char *p = out;
    while (*p) {
        const char *q = strchr(p, '/');
        size_t l = q ? (size_t)(q - p) : strlen(p);
        if (l == 2 && p[0] == '.' && p[1] == '.') return -1;
        if (!q) break;
        p = q + 1;
    }
    return 0;
}

// Extract the pinned members needed into `dir` atomically: every member is
// first written to a .part file, its size and SHA-256 (when pinned) checked,
// and only then renamed into place. Unknown members, links and traversal
// paths are rejected; the archive as a whole has already been SHA-verified.
static int tar_extract_members(const char *tar_path, const char *dir,
                               const VoicePackage *p, const int *need,
                               char *err, size_t cap) {
    FILE *in = fopen(tar_path, "rb");
    if (!in) {
        snprintf(err, cap, "cannot open archive %s: %s", tar_path,
                 strerror(errno));
        return -1;
    }
    int n = p->nfiles;
    int seen[VOICE_MAX_FILES] = {0};
    int part[VOICE_MAX_FILES] = {0};
    int rc = -1;
    unsigned char h[512], buf[65536];
    for (;;) {
        size_t hgot = fread(h, 1, sizeof h, in);
        if (hgot == 0) {
            int all = 1;
            for (int i = 0; i < n; i++) if (!seen[i]) all = 0;
            if (all) { rc = 0; break; }
            snprintf(err, cap, "archive ended before all members were seen");
            goto done;
        }
        if (hgot != sizeof h) {
            snprintf(err, cap, "truncated archive header");
            goto done;
        }
        int empty = 1;
        for (int i = 0; i < 512; i++) if (h[i]) { empty = 0; break; }
        if (empty) { rc = 0; break; }
        if (tar_header_check(h)) {
            snprintf(err, cap, "invalid ustar header");
            goto done;
        }
        unsigned char type = h[156];
        if (type != '0' && type != 0) {
            snprintf(err, cap, "archive contains a non-regular member");
            goto done;
        }
        char name[256];
        if (tar_member_path(h, name, sizeof name)) {
            snprintf(err, cap, "archive contains an unsafe member path");
            goto done;
        }
        unsigned long long size = 0;
        if (tar_octal(h + 124, 12, &size)) {
            snprintf(err, cap, "archive member has an invalid size");
            goto done;
        }
        int idx = -1;
        for (int i = 0; i < n; i++)
            if (!strcmp(name, p->files[i].path)) { idx = i; break; }
        if (idx < 0) {
            snprintf(err, cap, "archive contains unexpected member '%s'", name);
            goto done;
        }
        if (seen[idx]) {
            snprintf(err, cap, "archive repeats member '%s'", name);
            goto done;
        }
        if (size != p->files[idx].bytes) {
            snprintf(err, cap, "member %s size mismatch (got %llu, expected "
                               "%llu bytes)", name, size, p->files[idx].bytes);
            goto done;
        }
        seen[idx] = 1;
        unsigned long long pad = (512ULL - (size % 512ULL)) % 512ULL;
        if (!need[idx]) {
            if (fseeko(in, (off_t)(size + pad), SEEK_CUR) != 0) {
                snprintf(err, cap, "cannot skip archive member '%s'", name);
                goto done;
            }
            continue;
        }
        char dest[PATH_MAX], partpath[PATH_MAX];
        snprintf(dest, sizeof dest, "%s/%s", dir, p->files[idx].dest);
        snprintf(partpath, sizeof partpath, "%s.part", dest);
        FILE *out = fopen(partpath, "wb");
        if (!out) {
            snprintf(err, cap, "cannot create %s: %s", partpath,
                     strerror(errno));
            goto done;
        }
        part[idx] = 1;
        Sha256 sha;
        sha256_init(&sha);
        unsigned long long left = size;
        int io_bad = 0;
        while (left) {
            size_t want = left < sizeof buf ? (size_t)left : sizeof buf;
            size_t got = fread(buf, 1, want, in);
            if (got != want) { io_bad = 1; break; }
            if (fwrite(buf, 1, got, out) != got) { io_bad = 1; break; }
            sha256_update(&sha, buf, got);
            left -= got;
        }
        if (fclose(out) != 0) io_bad = 1;
        if (io_bad) {
            snprintf(err, cap, "cannot extract archive member '%s'", name);
            goto done;
        }
        char hex[65];
        sha256_final(&sha, hex);
        if (p->files[idx].sha256 &&
            strcasecmp(hex, p->files[idx].sha256) != 0) {
            snprintf(err, cap, "member %s sha256 mismatch (got %s)", name, hex);
            goto done;
        }
        if (pad && fseeko(in, (off_t)pad, SEEK_CUR) != 0) {
            snprintf(err, cap, "truncated archive member '%s'", name);
            goto done;
        }
    }
    for (int i = 0; i < n; i++) {
        if (!seen[i]) { rc = -1; snprintf(err, cap, "archive is missing member '%s'",
                                         p->files[i].path); goto done; }
    }
    {
        int all_ok = 1;
        for (int i = 0; i < n; i++) {
            if (!part[i]) continue;
            char dest[PATH_MAX], partpath[PATH_MAX];
            snprintf(dest, sizeof dest, "%s/%s", dir, p->files[i].dest);
            snprintf(partpath, sizeof partpath, "%s.part", dest);
            if (rename(partpath, dest) != 0) {
                snprintf(err, cap, "cannot install %s: %s", dest,
                         strerror(errno));
                all_ok = 0;
                break;
            }
            part[i] = 0;
        }
        if (!all_ok) goto done;
    }
    rc = 0;
done:
    for (int i = 0; i < n; i++) {
        if (!part[i]) continue;
        char dest[PATH_MAX], partpath[PATH_MAX];
        snprintf(dest, sizeof dest, "%s/%s", dir, p->files[i].dest);
        snprintf(partpath, sizeof partpath, "%s.part", dest);
        unlink(partpath);
    }
    fclose(in);
    return rc;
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
    if (p->archive) {
        int need[VOICE_MAX_FILES] = {0};
        int any = 0;
        for (int i = 0; i < p->nfiles; i++) {
            const VoiceFile *vf = &p->files[i];
            snprintf(path, sizeof path, "%s/%s", dir, vf->dest);
            if (!force && voice_file_installed(path, vf, p->check_sha256)) {
                printf("  %-28s already installed\n", vf->dest);
            } else {
                need[i] = 1;
                any = 1;
            }
        }
        if (any) {
            snprintf(url, sizeof url, "%s/%s/resolve/%s/%s", mirror, p->repo,
                     p->rev, p->archive);
            if (dry_run) {
                char hs[32];
                fmt_size(p->archive_bytes, hs, sizeof hs);
                printf("  %-28s would fetch %s (%s)\n", p->archive, url, hs);
                for (int i = 0; i < p->nfiles; i++)
                    if (need[i])
                        printf("  %-28s would extract from archive\n",
                               p->files[i].dest);
            } else {
                char tar[PATH_MAX];
                snprintf(tar, sizeof tar, "%s/.%s.part", dir, p->archive);
                unlink(tar);
                if (fetch_url(url, tar, err, sizeof err)) {
                    fprintf(stderr, "kepler voice pull: %s: %s\n", p->name,
                            err);
                    failed = 1;
                } else {
                    unsigned long long got = 0;
                    char hex[65] = {0};
                    if (!have_file(tar, &got)) {
                        fprintf(stderr, "kepler voice pull: %s: %s was not "
                                        "created\n", p->name, tar);
                        failed = 1;
                    } else if (p->archive_bytes && got != p->archive_bytes) {
                        fprintf(stderr, "kepler voice pull: %s: archive size "
                                        "mismatch (got %llu, expected %llu "
                                        "bytes)\n", p->name, got,
                                p->archive_bytes);
                        failed = 1;
                    } else if (p->archive_sha256 &&
                               (sha256_file_hex(tar, hex) ||
                                strcasecmp(hex, p->archive_sha256) != 0)) {
                        fprintf(stderr, "kepler voice pull: %s: archive "
                                        "sha256 mismatch (got %s, expected "
                                        "%s)\n", p->name,
                                hex[0] ? hex : "(unreadable)",
                                p->archive_sha256);
                        failed = 1;
                    } else if (tar_extract_members(tar, dir, p, need, err,
                                                   sizeof err)) {
                        fprintf(stderr, "kepler voice pull: %s: archive: %s\n",
                                p->name, err);
                        failed = 1;
                    } else {
                        for (int i = 0; i < p->nfiles; i++) {
                            if (!need[i]) continue;
                            char hs[32];
                            fmt_size(p->files[i].bytes, hs, sizeof hs);
                            printf("  %-28s extracted  %s\n",
                                   p->files[i].dest, hs);
                        }
                    }
                }
                unlink(tar);
            }
        }
    } else {
        for (int i = 0; i < p->nfiles && !failed; i++) {
            const VoiceFile *vf = &p->files[i];
            snprintf(path, sizeof path, "%s/%s", dir, vf->dest);
            if (!force && voice_file_installed(path, vf, p->check_sha256)) {
                printf("  %-28s already installed\n", vf->dest);
                continue;
            }
            char local[PATH_MAX];
            if (vf->local) {
                if (bundled_data_path(vf->path, local, sizeof local)) {
                    fprintf(stderr, "kepler voice pull: %s: bundled data "
                                    "file not found under %s\n", p->name,
                            local[0] ? local : "data/");
                    failed = 1;
                    break;
                }
            } else {
                snprintf(url, sizeof url, "%s/%s/resolve/%s/%s", mirror,
                         p->repo, p->rev, vf->path);
            }
            if (dry_run) {
                if (vf->local)
                    printf("  %-28s would copy %s\n", vf->dest, local);
                else
                    printf("  %-28s would fetch %s\n", vf->dest, url);
                continue;
            }
            char part[PATH_MAX];
            snprintf(part, sizeof part, "%s.part", path);
            if (force) unlink(part);
            int copied = vf->local ? copy_file(local, part, err, sizeof err)
                                   : fetch_url(url, part, err, sizeof err);
            if (copied) {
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
            if (vf->sha256 && (p->check_sha256 || vf->local)) {
                char hex[65] = {0};
                if (sha256_file_hex(part, hex) ||
                    strcasecmp(hex, vf->sha256) != 0) {
                    fprintf(stderr, "kepler voice pull: %s: %s: sha256 "
                                    "mismatch (got %s, expected %s)\n",
                            p->name, vf->dest,
                            hex[0] ? hex : "(unreadable)", vf->sha256);
                    unlink(part);
                    failed = 1;
                    break;
                }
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
            printf("  %-28s %s  %s\n", vf->dest,
                   vf->local ? "copied" : "fetched", hs);
        }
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
        VadStatus v;
        int ready = 0;
        if (!strcmp(p->kind, "asr")) {
            resolve_asr_at(dir, &a);
            ready = a.ready;
        } else if (!strcmp(p->kind, "vad")) {
            resolve_vad_at(dir, &v);
            ready = v.ready;
        } else {
            resolve_tts_at(dir, &t);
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
                   "packages: gigaam-v4-ctc, gigaam-v4-rnnt, "
                   "gigaam-v4-rnnt-stream (asr), gigaam-vad (vad), "
                   "silero-v5-6-ru, ru-vits (tts), all\n"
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
                            "(try: gigaam-v4-ctc, gigaam-v4-rnnt, "
                            "gigaam-v4-rnnt-stream, gigaam-vad, "
                            "silero-v5-6-ru, ru-vits, all)\n",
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
"  status                 discovered ASR/TTS/VAD models and readiness (default)\n"
"  list                   installable packages and installed model dirs\n"
"  check [asr|tts|vad]    verify ASR and TTS (or one engine) are ready\n"
"  pull [--dry-run] [--force] [--mirror URL] <pkg|all>...\n"
"                         fetch pinned packages into ~/.local/share/kepler\n"
"                         packages: gigaam-v4-ctc, gigaam-v4-rnnt,\n"
"                                   gigaam-v4-rnnt-stream (asr), gigaam-vad\n"
"                                   (vad), silero-v5-6-ru, ru-vits (tts)\n"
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
