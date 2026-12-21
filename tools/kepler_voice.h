// kepler_voice.h — `kepler voice`: voice-package status, check and download.
//
// The native recogniser (GigaAM-v4 CTC) and the native synthesiser (Silero/VITS) are
// discovered by the same rules as `kepler chat --mic`/speak. This frontend
// reports what was found, verifies the files an engine needs, and fetches the
// pinned model packages into ~/.local/share/kepler/{asr,tts}/.
#ifndef KLLM_KEPLER_VOICE_H
#define KLLM_KEPLER_VOICE_H

// `kepler voice [status|list|check|pull] ...`; argv[0] is the subcommand.
// `json` comes from the global --json flag. Returns a process exit code.
int voice_cmd(int argc, char **argv, int json);

#endif // KLLM_KEPLER_VOICE_H
