// slots.h — registry of loaded models ("slots") in the runtime directory.
//
// Each model an engine loads (the LLM, the recogniser, the voice, the vision
// projector) writes a small descriptor under $XDG_RUNTIME_DIR/kepler/slots.
// Another process can then see what is resident without asking the engine:
// `kepler ps` lists the slots and the memory they claim. A descriptor is
// stale once its pid is gone (or the pid now names another process); readers
// unlink those files themselves, so there is no daemon to keep the directory
// tidy. Registering is best-effort: a missing or read-only directory never
// stops a model from loading.
#ifndef KEPLER_SLOTS_H
#define KEPLER_SLOTS_H

#include <stddef.h>

#define SLOT_ID_MAX    96
#define SLOT_PATH_MAX 1024

typedef struct {
    char id[SLOT_ID_MAX];        // generated: "<modality>-<pid>-<seq>"
    char modality[16];           // llm | asr | tts | vision
    char file[SLOT_PATH_MAX];    // model file or directory
    char backend[16];            // cpu | gpu | hybrid
    char caps[96];               // comma-separated: chat,embed,transcribe,speech
    int  pid;
    unsigned long long proc_start;  // /proc/<pid>/stat starttime (pid reuse guard)
    int  port;                   // HTTP port when the slot is a server
    long long weights_mb;        // model file size
    long long ram_mb;            // host bytes the slot claims
    long long vram_mb;           // device bytes the slot claims
    long long load_ms;           // time from open to ready
    long long started_ms;        // wall clock, unix ms
} Slot;

// Directory holding slot files. $XDG_RUNTIME_DIR/kepler/slots when set, else
// $XDG_CACHE_HOME/kepler/slots, else ~/.cache/kepler/slots. 0 on success.
int slot_dir(char *out, size_t cap);

// Write a descriptor for the calling process. Fills id, pid, proc_start and
// started_ms; the caller sets modality/file/backend/caps and the sizes.
// Returns 0 on success, -1 with a reason in err.
int slot_register(Slot *s, char *err, size_t errcap);
void slot_unregister(const char *id);

// Read live slots. Returns how many were stored (0..max), or -1 on error.
// With clean non-zero, files of dead or reused pids are unlinked on the way.
int slot_list(Slot *out, int max, int clean, char *err, size_t errcap);

// Resident set size of a process in MB, 0 when it cannot be read.
long long slot_rss_mb(int pid);

// Size of a file in MB (round up); for a directory, the sum of its regular
// files. 0 when nothing can be read.
long long slot_file_mb(const char *path);

#endif
