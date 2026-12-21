// chat_panel.c — settings panel and model picker.
//
// Frontend-private: shared declarations live in chat_internal.h.
#include "chat_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dirent.h>
#include <limits.h>
#include <sys/stat.h>

// ---- settings panel --------------------------------------------------------
// A floating list drawn over the bottom rows (the transcript above stays
// visible). Written in the same spirit as the command palette: arrows move,
// Enter toggles, the wheel changes the selected value, clicks select a row.

typedef struct {
    const char *key;
    const char *label;
    const char *label_ru;
    int kind;                    // 0 mode, 1 float, 2 int, 3 bool, 4 model, 5 lang, 6 asr model
    float fmin, fmax, fstep;
    int imin, imax, istep;
} SRow;

// Recognisers offered by the settings panel. All but the last are GigaAM-v4
// exports from onnx-asr; `t-tech/t-one` is a smaller CPU model, Vosk is the
// tiny fallback. `chat --asr-list` shows download state for every name.
static const char *g_asr_models[] = {
    "gigaam-v4-e2e-ctc",
    "gigaam-v4-e2e-rnnt",
    "gigaam-v4-ctc",
    "gigaam-multilingual-ctc",
    "t-tech/t-one",
    "alphacep/vosk-model-small-ru",
};
#define ASR_MODEL_N ((int)(sizeof g_asr_models / sizeof g_asr_models[0]))

static const SRow g_srows[] = {
    { "mode",        "mode",                 "режим",             0, 0, 0, 0, 0, 0, 0 },
    { "model",       "model",                "модель",            4, 0, 0, 0, 0, 0, 0 },
    { "ctx",         "context size",         "размер контекста",  2, 0, 0, 0, 512, 131072, 1024 },
    { "lang",        "language",             "язык",              5, 0, 0, 0, 0, 0, 0 },
    { "asr_model",   "voice model",          "модель распознавания", 6, 0, 0, 0, 0, 0, 0 },
    { "asr_auto_pull", "download voice model on use", "скачивать модель речи", 3, 0, 0, 0, 0, 0, 0 },
    { "speak",       "speak replies",        "озвучка ответов",   3, 0, 0, 0, 0, 0, 0 },
    { "speak_auto",  "auto-speak replies",   "озвучивать автоматически", 3, 0, 0, 0, 0, 0, 0 },
    { "hands_free",  "hands-free voice",     "голосовой режим",   3, 0, 0, 0, 0, 0, 0 },
    { "wake_word",   "wake word",            "слово вызова",      8, 0, 0, 0, 0, 0, 0 },
    { "barge_in",    "barge-in by wake word", "перебивать по слову", 3, 0, 0, 0, 0, 0, 0 },
    { "place",       "device layout",        "раскладка",         7, 0, 0, 0, 0, 0, 0 },
    { "temp",        "temperature",          "температура",       1, 0.0f, 2.0f, 0.05f, 0, 0, 0 },
    { "top_k",       "top_k",                "top_k",             2, 0, 0, 0, 0, 1000, 1 },
    { "top_p",       "top_p",                "top_p",             1, 0.0f, 1.0f, 0.05f, 0, 0, 0 },
    { "min_p",       "min_p",                "min_p",             1, 0.0f, 1.0f, 0.01f, 0, 0, 0 },
    { "repeat",      "repeat penalty",       "штраф повторов",    1, 0.0f, 4.0f, 0.01f, 0, 0, 0 },
    { "repeat_last", "repeat last N",        "окно повторов",     2, 0, 0, 0, 0, 4096, 8 },
    { "n_predict",   "max new tokens",       "макс. новых токенов",2, 0, 0, 0, 0, 32768, 16 },
    { "think",       "show thinking",        "показ размышлений", 3, 0, 0, 0, 0, 0, 0 },
    { "greedy",      "greedy sampling",      "жадная выборка",    3, 0, 0, 0, 0, 0, 0 },
    { "stats",       "stats line",           "строка статистики", 3, 0, 0, 0, 0, 0, 0 },
    { "allow_tools", "tools without asking", "инструменты без спроса", 3, 0, 0, 0, 0, 0, 0 },
    { "max_steps",   "tool rounds per turn", "раундов инструментов", 2, 0, 0, 0, 0, 1000000, 1 },
    { "compact",     "auto-compact context", "автосжатие контекста", 3, 0, 0, 0, 0, 0, 0 },
    { "compact_pct", "compact at % of ctx",  "сжатие при % контекста", 2, 0, 0, 0, 50, 99, 5 },
    { "mcp",         "MCP tools (stdio/HTTP)", "MCP-инструменты (stdio/HTTP)", 3, 0, 0, 0, 0, 0, 0 },
    { "log",         "session journal",      "журнал сессии",     3, 0, 0, 0, 0, 0, 0 },
    { "mouse",       "mouse",                "мышь",              3, 0, 0, 0, 0, 0, 0 },
    { "update_check","check for updates",    "проверять обновления", 3, 0, 0, 0, 0, 0, 0 },
};

#define SROW_N ((int)(sizeof g_srows / sizeof g_srows[0]))

static float *sfloat(ChatConfig *c, const char *k) {
    if (!strcmp(k, "temp")) return &c->temp;
    if (!strcmp(k, "top_p")) return &c->top_p;
    if (!strcmp(k, "min_p")) return &c->min_p;
    if (!strcmp(k, "repeat")) return &c->repeat_penalty;
    return NULL;
}

static int *sint(ChatConfig *c, const char *k) {
    if (!strcmp(k, "ctx")) return &c->ctx;
    if (!strcmp(k, "top_k")) return &c->top_k;
    if (!strcmp(k, "repeat_last")) return &c->repeat_last;
    if (!strcmp(k, "n_predict")) return &c->n_predict;
    if (!strcmp(k, "max_steps")) return &c->max_steps;
    if (!strcmp(k, "compact_pct")) return &c->compact_pct;
    return NULL;
}

static int *sbool(ChatConfig *c, const char *k) {
    if (!strcmp(k, "think")) return &c->think;
    if (!strcmp(k, "greedy")) return &c->greedy;
    if (!strcmp(k, "stats")) return &c->stats;
    if (!strcmp(k, "allow_tools")) return &c->allow_tools;
    if (!strcmp(k, "compact")) return &c->compact;
    if (!strcmp(k, "mcp")) return &c->mcp;
    if (!strcmp(k, "log")) return &c->log;
    if (!strcmp(k, "mouse")) return &c->mouse;
    if (!strcmp(k, "update_check")) return &c->update_check;
    if (!strcmp(k, "speak")) return &c->speak;
    if (!strcmp(k, "speak_auto")) return &c->speak_auto;
    if (!strcmp(k, "hands_free")) return &c->hands_free;
    if (!strcmp(k, "barge_in")) return &c->barge_in;
    return NULL;
}

static void srow_text(const ChatConfig *c, int row, char *out, size_t cap) {
    const SRow *r = &g_srows[row];
    if (r->kind == 0) {
        snprintf(out, cap, "%s", c->mode);
    } else if (r->kind == 4) {
        const char *b = strrchr(c->model, '/');
        snprintf(out, cap, "%s", b ? b + 1 : (c->model[0] ? c->model : "not set"));
    } else if (r->kind == 5) {
        snprintf(out, cap, "%s", c->lang[0] ? c->lang : "en");
    } else if (r->kind == 6) {
        snprintf(out, cap, "%s", c->asr_model[0] ? c->asr_model : "gigaam-v4-e2e-ctc");
    } else if (r->kind == 7) {
        snprintf(out, cap, "%s", c->place[0] ? c->place : "auto");
    } else if (r->kind == 8) {
        snprintf(out, cap, "%s", c->wake_word[0] ? c->wake_word : "any");
    } else if (r->kind == 1) {
        float *p = sfloat((ChatConfig *)c, r->key);
        snprintf(out, cap, "%.2f", p ? *p : 0.0f);
    } else if (r->kind == 2) {
        int *p = sint((ChatConfig *)c, r->key);
        if (!strcmp(r->key, "n_predict") && p && *p == 0) snprintf(out, cap, "unlimited");
        else snprintf(out, cap, "%d", p ? *p : 0);
    } else {
        int *p = sbool((ChatConfig *)c, r->key);
        snprintf(out, cap, "%s", p && *p ? "on" : "off");
    }
}

static int cycle_model_path(Chat *chat, const char *cur, int dir,
                            char *out, size_t cap);

static void srow_step(ChatConfig *c, Chat *chat, int row, int dir) {
    const SRow *r = &g_srows[row];
    if (r->kind == 0) {
        const char *order[3] = { "chat", "agent", "plan" };
        int at = 0;
        for (int i = 0; i < 3; i++) if (!strcmp(c->mode, order[i])) at = i;
        at = (at + dir + 3) % 3;
        snprintf(c->mode, sizeof c->mode, "%s", order[at]);
    } else if (r->kind == 4) {
        char next[1024];
        if (cycle_model_path(chat, c->model, dir, next, sizeof next))
            snprintf(c->model, sizeof c->model, "%s", next);
    } else if (r->kind == 5) {
        snprintf(c->lang, sizeof c->lang, "%s",
                 !strcmp(c->lang, "ru") ? "en" : "ru");
        // The panel itself is drawn from stdout and uses g_lang_ru for its
        // labels, so switch that immediately; the chat chrome follows on close.
        g_lang_ru = !strcmp(c->lang, "ru");
    } else if (r->kind == 6) {
        int at = -1;
        for (int i = 0; i < ASR_MODEL_N; i++)
            if (!strcmp(c->asr_model, g_asr_models[i])) at = i;
        at = (at + dir + ASR_MODEL_N) % ASR_MODEL_N;
        snprintf(c->asr_model, sizeof c->asr_model, "%s", g_asr_models[at]);
    } else if (r->kind == 7) {
        static const char *places[] = {
            "auto", "voice_gpu", "voice_cpu", "llm_cpu", "sequential"
        };
        int n = (int)(sizeof places / sizeof places[0]), at = 0;
        for (int i = 0; i < n; i++)
            if (!strcmp(c->place, places[i])) at = i;
        at = (at + dir + n) % n;
        snprintf(c->place, sizeof c->place, "%s", places[at]);
    } else if (r->kind == 8) {
        static const char *wakes[] = {
            "", "кеплер", "kepler", "джарвис", "jarvis"
        };
        int n = (int)(sizeof wakes / sizeof wakes[0]), at = 0;
        for (int i = 0; i < n; i++)
            if (!strcmp(c->wake_word, wakes[i])) at = i;
        at = (at + dir + n) % n;
        snprintf(c->wake_word, sizeof c->wake_word, "%s", wakes[at]);
    } else if (r->kind == 1) {
        float *p = sfloat(c, r->key);
        if (!p) return;
        *p += (float)dir * r->fstep;
        if (*p < r->fmin) *p = r->fmin;
        if (*p > r->fmax) *p = r->fmax;
    } else if (r->kind == 2) {
        int *p = sint(c, r->key);
        if (!p) return;
        *p += dir * r->istep;
        if (*p < r->imin) *p = r->imin;
        if (*p > r->imax) *p = r->imax;
    }
}

static void srow_toggle(ChatConfig *c, Chat *chat, int row) {
    const SRow *r = &g_srows[row];
    if (r->kind == 0 || r->kind == 5) srow_step(c, chat, row, 1);
    else if (r->kind == 4) srow_step(c, chat, row, 1);
    else if (r->kind == 6 || r->kind == 7 || r->kind == 8) srow_step(c, chat, row, 1);
    else if (r->kind == 3) {
        int *p = sbool(c, r->key);
        if (p) *p = !*p;
    }
}

static int panel_height(void) { return SROW_N + 5; }

// Labels may be Cyrillic; %-Ns pads by bytes, so pad by display columns first.
static int utf8_cols(const char *s) {
    int n = 0;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        if ((*p & 0xC0) != 0x80) n++;
    return n;
}

static void panel_draw(const ChatConfig *c, int sel, const char *path,
                       const char *status) {
    int rows = term_rows();
    int h = panel_height();
    int top = rows - h + 1;
    if (top < 1) top = 1;
    fprintf(stdout, "\x1b[?25l");
    for (int i = 0; i < h; i++) {
        fprintf(stdout, "\x1b[%d;1H\x1b[K", top + i);
        if (i == 0) {
            fprintf(stdout, " %s  \x1b[2m%s\x1b[0m",
                    trc("Settings", "Настройки"), path);
        } else if (i == 1 || i == 2 + SROW_N) {
            fprintf(stdout, "\x1b[2m");
            for (int k = 0; k < term_width() - 1; k++) putchar('-');
            fprintf(stdout, "\x1b[0m");
        } else if (i >= 2 && i < 2 + SROW_N) {
            int row = i - 2;
            char val[64];
            srow_text(c, row, val, sizeof val);
            const char *label = g_lang_ru && g_srows[row].label_ru
                                ? g_srows[row].label_ru : g_srows[row].label;
            if (row == sel) fprintf(stdout, "\x1b[7m > ");
            else fprintf(stdout, "   ");
            fprintf(stdout, "%-*s %-16s",
                    (int)(strlen(label) + 24 - utf8_cols(label)), label, val);
            if (row == sel) fprintf(stdout, "\x1b[0m");
        } else if (i == 3 + SROW_N) {
            fprintf(stdout, "\x1b[2m %s\x1b[0m",
                    trc("arrows: move/change   enter: toggle   s: save   esc: close (saves)",
                        "стрелки: выбор/изменение   enter: переключить   s: сохранить   "
                        "esc: закрыть (сохраняет)"));
        } else {
            fprintf(stdout, "\x1b[2m %s\x1b[0m", status);
        }
    }
    fflush(stdout);
}

// ---- model picker ---------------------------------------------------------
// The chat window has its own model list: `kepler chat` with no model opens
// it before loading anything, and `/model` opens it over the transcript.

#define MAX_PICK_MODELS 128

typedef struct {
    char name[256];
    char path[1024];
    char note[160];
    unsigned long long size;
} PickModel;

static PickModel g_pick[MAX_PICK_MODELS];
static CuiCmd g_pick_cmd[MAX_PICK_MODELS];
static char g_pick_desc[MAX_PICK_MODELS][160];
static char g_pick_detail[MAX_PICK_MODELS][640];
static int g_pick_n;

static int cmp_pick(const void *a, const void *b) {
    return strcmp(((const PickModel *)a)->name, ((const PickModel *)b)->name);
}

// Fill g_pick from `dir`; keep a current model that lives outside the model
// directory available at the top of the list.
static int pick_scan(const char *dir, const char *current) {
    g_pick_n = 0;
    if (dir && *dir) {
        DIR *d = opendir(dir);
        if (d) {
            struct dirent *e;
            while ((e = readdir(d)) && g_pick_n < MAX_PICK_MODELS) {
                size_t n = strlen(e->d_name);
                if (n < 6 || strcmp(e->d_name + n - 5, ".gguf")) continue;
                PickModel *m = &g_pick[g_pick_n];
                memset(m, 0, sizeof *m);
                snprintf(m->name, sizeof m->name, "%s", e->d_name);
                m->name[n - 5] = 0;
                snprintf(m->path, sizeof m->path, "%s/%s", dir, e->d_name);
                struct stat st;
                m->size = stat(m->path, &st) == 0 ? (unsigned long long)st.st_size : 0;
                g_pick_n++;
            }
            closedir(d);
        }
    }
    qsort(g_pick, (size_t)g_pick_n, sizeof g_pick[0], cmp_pick);
    // Engines on this machine appear next to the local files. They are
    // discovered by probing the usual llama.cpp ports, so a running server is
    // usable without a flag; the list is capped and unreachable ports cost
    // only a failed connect.
    {
        RemoteInfo ri[64];
        int nr = remote_scan(ri, 64);
        for (int i = 0; i < nr && g_pick_n < MAX_PICK_MODELS; i++) {
            // combo:* is a routing recipe, not a model; keep the list focused
            // on actual handles that can be passed to /model.
            if (!strncmp(ri[i].url, "cloud://", 8) &&
                !strncmp(ri[i].model, "combo:", 6)) continue;
            PickModel *m = &g_pick[g_pick_n++];
            memset(m, 0, sizeof *m);
            const char *b = strrchr(ri[i].model, '/');
            b = b ? b + 1 : ri[i].model;
            size_t bn = strlen(b);
            if (bn > 5 && !strcmp(b + bn - 5, ".gguf")) bn -= 5;
            if (bn) snprintf(m->name, sizeof m->name, "%.*s", (int)bn, b);
            else snprintf(m->name, sizeof m->name, "llama.cpp engine");
            snprintf(m->path, sizeof m->path, "%s", ri[i].url);
            // Drop the scheme so the note names the endpoint, not the URL form.
            const char *hostport = strstr(ri[i].url, "://");
            hostport = hostport ? hostport + 3 : ri[i].url;
            if (!strncmp(ri[i].url, "cloud://", 8))
                snprintf(m->note, sizeof m->note, "OFM \xc2\xb7 ctx %d", ri[i].ctx);
            else
                snprintf(m->note, sizeof m->note, "%s \xc2\xb7 ctx %d",
                         hostport, ri[i].ctx);
        }
    }
    if (current && *current) {
        int found = 0;
        for (int i = 0; i < g_pick_n; i++)
            if (!strcmp(g_pick[i].path, current)) { found = 1; break; }
        if (!found && g_pick_n < MAX_PICK_MODELS) {
            memmove(&g_pick[1], &g_pick[0], sizeof g_pick[0] * (size_t)g_pick_n);
            memset(&g_pick[0], 0, sizeof g_pick[0]);
            snprintf(g_pick[0].path, sizeof g_pick[0].path, "%s", current);
            int cur_engine = !strncmp(current, "llama://", 8) ||
                             !strncmp(current, "cloud://", 8) ||
                             !strncmp(current, "http://", 7) ||
                             !strncmp(current, "https://", 8);
            if (cur_engine) {
                snprintf(g_pick[0].name, sizeof g_pick[0].name, "%s", current);
            } else {
                const char *b = strrchr(current, '/');
                snprintf(g_pick[0].name, sizeof g_pick[0].name, "%s", b ? b + 1 : current);
                char *dot = strrchr(g_pick[0].name, '.');
                if (dot && dot != g_pick[0].name) *dot = 0;
            }
            struct stat st;
            g_pick[0].size = stat(current, &st) == 0 ? (unsigned long long)st.st_size : 0;
            g_pick_n++;
        }
    }
    for (int i = 0; i < g_pick_n; i++) {
        const PickModel *m = &g_pick[i];
        g_pick_cmd[i].name = m->name;
        if (m->note[0]) {
            snprintf(g_pick_desc[i], sizeof g_pick_desc[i], "%s", m->note);
            snprintf(g_pick_detail[i], sizeof g_pick_detail[i], "%s", m->path);
        } else {
            snprintf(g_pick_desc[i], sizeof g_pick_desc[i], "local \xc2\xb7 %.1f GB",
                     m->size / 1000000000.0);
            snprintf(g_pick_detail[i], sizeof g_pick_detail[i], "%s", m->path);
        }
        g_pick_cmd[i].desc = g_pick_desc[i];
        g_pick_cmd[i].detail = g_pick_detail[i];
    }
    return g_pick_n;
}

static int pick_kind(const PickModel *m) {
    if (!strncmp(m->path, "cloud://", 8)) return 1;   // cloud / OFM
    if (strstr(m->path, "://")) return 2;             // llama.cpp engine
    return 0;                                         // local *.gguf
}

// Print the complete model list without opening the full-screen picker.
// Cloud models come from the OFM gateway's /v1/models, local files from
// model_dir, and llama.cpp engines from the usual ports.
void models_command(Chat *c) {
    int n = pick_scan(c ? c->model_dir : NULL, c ? c->model : NULL);
    const char *cur = c && c->model ? c->model : "";
    int count[3] = {0, 0, 0};
    for (int i = 0; i < n; i++) count[pick_kind(&g_pick[i])]++;
    chat_log("[models]");
    if (*cur) chat_log(" current: %s", cur);
    chat_log("\n");
    static const char *const titles[3] = {
        "local", "cloud / OFM", "engines"
    };
    for (int k = 0; k < 3; k++) {
        if (!count[k]) continue;
        chat_log("  %s (%d):\n", titles[k], count[k]);
        for (int i = 0; i < n; i++) {
            const PickModel *m = &g_pick[i];
            if (pick_kind(m) != k) continue;
            int here = *cur && same_model(m->path, cur);
            if (k == 0)
                chat_log("  %c %s  (%s)\n", here ? '*' : ' ', m->name, m->note[0] ? m->note : g_pick_desc[i]);
            else
                chat_log("  %c %s  (%s)\n", here ? '*' : ' ', m->path, m->note[0] ? m->note : g_pick_desc[i]);
        }
    }
    if (!n) chat_log("  (none found)\n");
    chat_log("[use /model to pick, or /model PATH to load]\n");
}

// 1 = chose a model, 0 = cancelled. Assumes raw mode is on.
static int pick_menu(int allow_mouse, char *out, size_t cap) {
    if (!g_cui || g_pick_n < 1) return 0;
    int sel = 0;
    if (allow_mouse) mouse_set(1);
    cui_set_menu(g_cui, trc("Select model", "Выбор модели"), g_pick_cmd, g_pick_n, sel);
    for (;;) {
        unsigned char k = 0;
        int r = read_key(&k);
        if (r == KEY_MOUSE) {
            if (g_mouse_b & 64) {           // wheel moves the selection
                int d = (g_mouse_b & 3) == 0 ? -1 : 1;
                int ns = sel + d;
                if (ns >= 0 && ns < g_pick_n) sel = ns;
                cui_set_menu(g_cui, trc("Select model", "Выбор модели"), g_pick_cmd, g_pick_n, sel);
            } else if (!g_mouse_release && (g_mouse_b & 3) == 0) {
                int item = -1;
                CuiHit hit = cui_hit(g_cui, g_mouse_x, g_mouse_y, g_mouse_b,
                                     g_mouse_release, &item);
                if (hit == CUI_HIT_PALETTE && item >= 0 && item < g_pick_n) {
                    sel = item;
                    snprintf(out, cap, "%s", g_pick[sel].path);
                    cui_clear_palette(g_cui);
                    if (allow_mouse) mouse_set(0);
                    return 1;
                }
            }
            continue;
        }
        if (r == -2) break;
        if (r <= 0) break;
        if (k == 0x1b) {
            unsigned char k2 = 0, k3 = 0;
            if (key_timeout(&k2, 25) == 1 && k2 == '[' &&
                key_timeout(&k3, 25) == 1) {
                if (k3 == 'A') sel = sel > 0 ? sel - 1 : sel;
                else if (k3 == 'B') sel = sel + 1 < g_pick_n ? sel + 1 : sel;
                else if (k3 == 'H') sel = 0;
                else if (k3 == 'F') sel = g_pick_n - 1;
                cui_set_menu(g_cui, trc("Select model", "Выбор модели"), g_pick_cmd, g_pick_n, sel);
                continue;
            }
            break;                          // lone Esc cancels
        }
        if (k == '\r' || k == '\n' || k == ' ') {
            snprintf(out, cap, "%s", g_pick[sel].path);
            cui_clear_palette(g_cui);
            if (allow_mouse) mouse_set(0);
            return 1;
        }
        if (k == 'q' || k == 'Q' || k == 3) break;
        if (k == 'j') sel = sel + 1 < g_pick_n ? sel + 1 : sel;
        else if (k == 'k') sel = sel > 0 ? sel - 1 : sel;
        else if (k == 'g') sel = 0;
        else if (k == 'G') sel = g_pick_n - 1;
        else continue;
        cui_set_menu(g_cui, trc("Select model", "Выбор модели"), g_pick_cmd, g_pick_n, sel);
    }
    cui_clear_palette(g_cui);
    if (allow_mouse) mouse_set(0);
    return 0;
}

int model_picker(Chat *c, char *out, size_t cap) {
    int n = pick_scan(c->model_dir, c->model);
    if (n < 1) {
        chat_log("[no *.gguf in %s; use `kepler pull` or /model PATH]\n",
               c->model_dir[0] ? c->model_dir : "~/models");
        return 0;
    }
    if (!ui_on() || !g_raw_on) {
        models_command(c);
        return 0;
    }
    int ok = pick_menu(c->cfg.mouse, out, cap);
    mouse_set(c->cfg.mouse);
    return ok;
}

int model_picker_startup(const char *dir, const char *current,
                                char *out, size_t cap) {
    int n = pick_scan(dir, current);
    if (n < 1) {
        fprintf(stderr, "chat: no model selected and no *.gguf in %s\n"
                        "      run `kepler pull qwen3.5-0.8b` or pass -m PATH\n",
                dir && *dir ? dir : "~/models");
        return 0;
    }
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) return 0;
    term_raw();
    atexit(term_restore);
    g_cui = cui_new();
    if (!g_cui ||
        !cui_start(g_cui, KEPLER_VERSION, trc("select a model", "выбор модели"), "cpu", "chat", 0)) {
        if (g_cui) { cui_free(g_cui); g_cui = NULL; }
        term_restore();
        return 0;
    }
    cui_set_lang(g_cui, g_lang_ru ? "ru" : "en");
    int ok = pick_menu(0, out, cap);
    term_restore();
    if (g_cui) { cui_free(g_cui); g_cui = NULL; }
    return ok;
}

// Cycle through the same *.gguf list the /model picker uses. The settings
// panel draws with plain stdout, so opening the picker's full-screen UI from
// inside it would fight for the terminal; cycling inline stays predictable.
static int cycle_model_path(Chat *chat, const char *cur, int dir,
                            char *out, size_t cap) {
    if (!chat || !chat->model_dir[0]) return 0;
    int n = pick_scan(chat->model_dir, cur);
    if (n < 1) return 0;
    int at = 0;
    for (int i = 0; i < n; i++)
        if (same_model(g_pick[i].path, cur)) { at = i; break; }
    at = (at + dir + n) % n;
    snprintf(out, cap, "%s", g_pick[at].path);
    return 1;
}

// Returns 1 when a value changed. `saved` tells whether 's' wrote the file.
int settings_panel(ChatConfig *c, Chat *chat, int *saved) {
    if (!g_raw_on) return 0;
    int rows = term_rows();
    if (rows < panel_height() + 2) {
        fprintf(stdout, "[%s]\n", trc(
               "terminal too small for the settings panel; use /settings in a larger window",
               "терминал слишком мал для панели настроек; откройте /settings в окне побольше"));
        return 0;
    }
    char path[1024] = "";
    chatc_user_path(path, sizeof path);
    int sel = 0, changed = 0;
    int panel_lang = g_lang_ru;
    char status[256];
    snprintf(status, sizeof status, "%s", trc(
             "changes apply on close and are saved (s saves now)",
             "изменения применяются при закрытии и сохраняются (s — сразу)"));
    *saved = 0;
    mouse_set(1);

    for (;;) {
        if (panel_lang != g_lang_ru) {
            panel_lang = g_lang_ru;
            snprintf(status, sizeof status, "%s", trc(
                     "changes apply on close and are saved (s saves now)",
                     "изменения применяются при закрытии и сохраняются (s — сразу)"));
        }
        panel_draw(c, sel, path, status);
        unsigned char k;
        int r = read_key(&k);
        if (r == KEY_MOUSE) {
            int top = term_rows() - panel_height() + 1;
            if (g_mouse_b & 64) {
                srow_step(c, chat, sel, (g_mouse_b & 3) == 0 ? 1 : -1);
                changed = 1;
            } else if (!g_mouse_release && (g_mouse_b & 3) == 0) {
                int idx = g_mouse_y - (top + 2);
                if (idx >= 0 && idx < SROW_N) {
                    if (idx == sel) {
                        srow_toggle(c, chat, idx);
                        changed = 1;
                    }
                    else sel = idx;
                }
            }
            continue;
        }
        if (r <= 0) break;
        if (k == 0x1b) {
            unsigned char k2 = 0, k3 = 0;
            if (key_timeout(&k2, 30) == 1 && k2 == '[' && key_timeout(&k3, 30) == 1) {
                if (k3 == 'A' && sel > 0) sel--;
                else if (k3 == 'B' && sel < SROW_N - 1) sel++;
                else if (k3 == 'C') { srow_step(c, chat, sel, 1); changed = 1; }
                else if (k3 == 'D') { srow_step(c, chat, sel, -1); changed = 1; }
                continue;
            }
            break;                       // lone Esc closes
        }
        if (k == 'q' || k == 'Q') break;
        if (k == 's' || k == 'S') {
            if (chatc_save(c) == 0) {
                *saved = 1;
                snprintf(status, sizeof status, "%s %s", trc("saved to", "сохранено в"), path);
            } else {
                snprintf(status, sizeof status, "%s %s", trc("error: could not write",
                                                             "ошибка записи"), path);
            }
            continue;
        }
        if (k == 'j' && sel < SROW_N - 1) { sel++; continue; }
        if (k == 'k' && sel > 0) { sel--; continue; }
        if (k == 'h') { srow_step(c, chat, sel, -1); changed = 1; continue; }
        if (k == 'l') { srow_step(c, chat, sel, 1); changed = 1; continue; }
        if (k == '\t') { sel = (sel + 1) % SROW_N; continue; }
        if (k == '\r' || k == '\n' || k == ' ') {
            srow_toggle(c, chat, sel); changed = 1;
            continue;
        }
    }

    int top = term_rows() - panel_height() + 1;
    fprintf(stdout, "\x1b[?25h");
    for (int i = 0; i < panel_height(); i++) fprintf(stdout, "\x1b[%d;1H\x1b[K", top + i);
    fprintf(stdout, "\x1b[%d;1H", term_rows());
    fflush(stdout);
    return changed;
}

void open_settings(Chat *c) {
    char path[1024] = "";
    chatc_user_path(path, sizeof path);
    if (!g_raw_on) {
        chatc_print(stdout, &c->cfg);
        chat_log("[config: %s]\n", path);
        return;
    }
    if (c->async) {
        // The background worker keeps the model/turn state. Suspend its
        // paints while the plain-stdout panel owns the screen, apply only
        // the safe visual fields now, and let the worker apply the rest
        // (including a model or ctx switch) as soon as it is free.
        int was_loading = chat_async_loading(c);
        char keep_model[sizeof c->cfg.model];
        int keep_ctx = c->cfg.ctx;
        snprintf(keep_model, sizeof keep_model, "%s", c->cfg.model);
        cfg_from_chat(c);
        if (was_loading) {
            // The panel should show the model being loaded, not the old one
            // still attached to c->model until the worker finishes.
            snprintf(c->cfg.model, sizeof c->cfg.model, "%s", keep_model);
            c->cfg.ctx = keep_ctx;
        }
        if (ui_on()) cui_suspend(g_cui, 1);
        int saved = 0;
        int changed = settings_panel(&c->cfg, c, &saved);
        if (ui_on()) cui_suspend(g_cui, 0);
        mouse_set(c->cfg.mouse);
        if (changed && !saved) saved = chatc_save(&c->cfg) == 0;
        g_lang_ru = !strcmp(c->cfg.lang, "ru");
        if (ui_on()) cui_set_lang(g_cui, c->cfg.lang);
        chat_async_request_apply(c);
        if (changed)
            chat_log("[%s...]\n", trc("applying settings", "применяю настройки"));
        chat_log("[%s %s%s; %s]\n", trc("settings", "настройки"),
               changed ? trc("updated", "обновлены") : trc("unchanged", "без изменений"),
               saved ? trc(", saved", ", сохранены") : "", path);
        return;
    }
    cfg_from_chat(c);
    int old_ctx = c->ctx;
    char old_model[sizeof c->cfg.model];
    char old_place[sizeof c->cfg.place];
    snprintf(old_model, sizeof old_model, "%s", c->model ? c->model : "");
    snprintf(old_place, sizeof old_place, "%s", c->cfg.place);
    int saved = 0;
    int changed = settings_panel(&c->cfg, c, &saved);
    int reload_model = !same_model(c->cfg.model, old_model);
    int reload_ctx = c->cfg.ctx > 0 && c->cfg.ctx != old_ctx;
    int reload_place = strcmp(c->cfg.place, old_place) != 0;
    if (changed && !saved) saved = chatc_save(&c->cfg) == 0;
    mouse_set(c->cfg.mouse);
    if (reload_model || reload_ctx || reload_place) {
        const char *m = reload_model ? c->cfg.model : c->model;
        int nc = reload_ctx ? c->cfg.ctx : c->ctx;
        if (reload_model && reload_ctx)
            chat_log("[%s %s, ctx %d ...]\n", trc("reloading", "перезапуск"), m, nc);
        else if (reload_model)
            chat_log("[%s %s ...]\n", trc("reloading with", "перезапуск с"), m);
        else if (reload_ctx)
            chat_log("[%s ctx %d ...]\n", trc("reloading with", "перезапуск с"), nc);
        else
            chat_log("[%s place %s ...]\n", trc("reloading with", "перезапуск с"),
                     c->cfg.place);
        // A device-layout change reshapes the global place profile, so it
        // still needs a fresh process. Model/ctx reload the engine in place
        // and keep the shell, transcript and journal alive.
        if (reload_place) {
            reexec_self(c, m, nc);
        } else {
            int r = chat_engine_reload(c, m, nc);
            if (r == 1) {
                reexec_self(c, m, nc);
            } else if (r < 0 && (reload_model || reload_ctx)) {
                if (reload_model)
                    snprintf(c->cfg.model, sizeof c->cfg.model, "%s", old_model);
                if (reload_ctx) c->cfg.ctx = old_ctx;
                if (changed && saved) chatc_save(&c->cfg);
            }
        }
    }
    chat_apply_cfg(c);
    if (ui_on()) cui_redraw(g_cui);
    chat_log("[%s %s%s; %s]\n", trc("settings", "настройки"),
           changed ? trc("updated", "обновлены") : trc("unchanged", "без изменений"),
           saved ? trc(", saved", ", сохранены") : "", path);
}
