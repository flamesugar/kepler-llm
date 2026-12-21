// chat_config.h — persistent settings for tools/chat.
//
// Layered, read once at startup: built-in defaults, then the system file
// (/etc/kepler/chat.conf or $KLLM_CHAT_SYS_CONFIG), then the user file
// ($XDG_CONFIG_HOME/kepler/chat.conf or ~/.config/kepler/chat.conf, or
// $KLLM_CHAT_CONFIG). Command-line flags still win. Writes go only to the
// user file, atomically, so a system-wide file stays untouched.
#ifndef KLLM_CHAT_CONFIG_H
#define KLLM_CHAT_CONFIG_H
#include <stdio.h>
#include "tool_policy.h"

typedef struct {
    char mode[16];        // chat | agent | plan
    char model[512];      // default model; empty means "not set"
    int  ctx;             // 0 = let the CLI/runtime decide

    float temp, top_p, min_p, repeat_penalty;
    int   top_k, repeat_last, n_predict;
    int   seed_set;       // 1 when seed came from a file
    unsigned long long seed;

    int  think, stats, greedy, allow_tools;
    int  max_steps;
    int  compact;         // auto-compact the context when it nears the limit
    int  compact_pct;     // compact at this percentage of the context
    int  mcp;             // allow configured MCP servers (stdio)
    int  log;             // keep the full session journal on disk
    int  snap;            // save the KV snapshot beside the journal
    int  snap_every;      // turns between snapshots (1..50)
    int  keep_days;       // prune sessions older than this (0 = no age limit)
    int  keep_mb;         // prune when the session dir exceeds this (0 = off)
    int  keep_auto;       // prune at journal open, no preview
    int  mouse;           // click/wheel support at the prompt
    int  update_check;    // check GitHub for a newer release on chat start
    char lang[8];         // en | ru: interface language

    // Voice input (--mic). The recogniser is external for now: kepler-asr
    // (onnx-asr + GigaAM) or any command named by asr_cmd.
    char asr_model[64];   // model name; empty = gigaam-v4-e2e-ctc
    char asr_cmd[1024];   // command receiving the WAV path; empty = kepler-asr
    int  asr_auto_pull;   // download the model on first use instead of asking
    int  dict_hold;       // -1 = auto (on in agent/plan), 0 off, 1 on
    int  dict_silence;    // ms of silence that ends a dictation turn (0 = 1600)
    int  hands_free;      // continuous listen -> answer -> speak loop
    char wake_word[64];   // required leading word; empty = any speech
    int  barge_in;        // hands-free: interrupt TTS on wake word while speaking
    char place[16];       // auto | voice_gpu | voice_cpu | llm_cpu | sequential

    // Spoken replies (native VITS or Silero on the ONNX executor).
    int  speak;           // master switch; off by default
    int  speak_auto;      // speak every reply without asking
    char speak_model[512];// TTS directory; empty = KEPLER_TTS_ONNX / default
    int  speak_max;       // speak at most this many characters (0 = no limit)

    // Declarative tool permissions, one "policy tool pattern effect" line
    // per rule (see tool_policy.h). Empty means the built-in defaults.
    ToolPolicy policy;
} ChatConfig;

void chatc_defaults(ChatConfig *c);

// builtin <- system <- user. Returns 0 always; missing files are not errors.
int chatc_load(ChatConfig *c);

// Same, but `base` supplies values below the files (the CLI fills it from
// kepler.conf, so the engine config stays a fallback rather than being
// shadowed by built-in chat defaults).
int chatc_load_from(ChatConfig *c, const ChatConfig *base);

// Resolved paths. Return 0 when the path fits, -1 when it is too long.
int chatc_user_path(char *out, size_t cap);
int chatc_sys_path(char *out, size_t cap);

// Write the user file (creating directories). -1 on error.
int chatc_save(const ChatConfig *c);

// "key value" in place. Returns 0 when applied, 1 on an unknown key or a
// value that the key does not accept (the struct is left unchanged).
int chatc_set(ChatConfig *c, const char *key, const char *val);

// Print every key and its current value as "key value" lines.
void chatc_print(FILE *f, const ChatConfig *c);

#endif
