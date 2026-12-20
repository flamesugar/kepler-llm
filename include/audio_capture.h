// audio_capture.h — microphone capture, energy VAD and WAV I/O.
//
// The capture backend is a child process (`arecord` or `parec`) speaking raw
// S16_LE mono, so the engine needs no ALSA/PortAudio headers at build time and
// works on both plain ALSA and PipeWire desktops. The VAD is deliberately
// simple and deterministic: it exists to end a voice turn, not to classify
// speech, and it runs before the real ASR frontend (Fbank + encoder).
#ifndef KLLM_AUDIO_CAPTURE_H
#define KLLM_AUDIO_CAPTURE_H

#include <stddef.h>

typedef struct AudioCapture AudioCapture;

// A mono 16-bit PCM clip. `rate` is samples per second.
typedef struct {
    short *pcm;
    int n;
    int rate;
} AudioClip;

// Open the default input device at `rate` Hz, mono 16-bit. Returns NULL and
// sets audio_error() when no backend is available (arecord, parec or
// pw-record). KEPLER_AUDIO_SRC picks another source: `alsa:DEV` (arecord -D),
// `pw:NODE` (pw-record --target), or a Pulse/PipeWire name for parec. The
// special value @DEFAULT_MONITOR@ captures what the speakers play: parec when
// available, otherwise pw-record at the default sink resolved via wpctl.
AudioCapture *audio_capture_open(int rate);
void          audio_capture_close(AudioCapture *cap);
const char   *audio_error(void);

// Read up to `frames` samples into `buf`. Returns the count, 0 on timeout,
// -1 on error. A short read is normal (the backend emits fixed chunk sizes).
int audio_capture_read(AudioCapture *cap, short *buf, int frames, int timeout_ms);

// Energy VAD: initial noise floor and multiplier over it. `hang_ms` is how much
// silence ends a recording. `min_speech_ms` rejects clicks.
typedef struct {
    double noise;        // adaptive floor (RMS of PCM)
    double mult;         // threshold = noise * mult
    double abs_floor;    // never classify below this RMS
    int hang_ms;
    int min_speech_ms;
} VadParams;

void vad_defaults(VadParams *v);

// Classify one block: returns 1 when its RMS is above the threshold, 0 when
// below, and updates the noise floor while the block is quiet.
int vad_block(VadParams *v, const short *buf, int n, double *rms_out);

// Pure offline pass: find the first and last sample above the threshold.
// Returns 1 when a speech run of at least min_speech_ms exists. `start`/`end`
// are sample indices, half-open. Used by tests and to trim a finished clip.
int audio_vad_bounds(const short *pcm, int n, int rate,
                     int min_speech_ms, int *start, int *end);

// Record until `hang_ms` of silence after speech began, or `max_ms` total.
// Returns 0 and fills *out (possibly n == 0 when nothing was said), -1 on
// capture error. Leading and trailing silence is trimmed.
int audio_record_until_silence(AudioCapture *cap, int rate, int max_ms,
                               int hang_ms, AudioClip *out);

// Same, but stops early when `stop_poll` returns non-zero. The callback runs
// between capture blocks (each at most a few hundred milliseconds). `stop_poll`
// may be NULL.
int audio_record_until_silence_ex(AudioCapture *cap, int rate, int max_ms,
                                  int hang_ms, AudioClip *out,
                                  int (*stop_poll)(void *), void *ctx);

// Per-block hook for live capture decisions. Called on the caller's thread
// after each captured block is classified. `speech` becomes 1 once the energy
// VAD armed on speech; `silence_ms` is the current trailing silence while
// speaking (0 before speech and while holding). Returning non-zero ends the
// recording immediately; used for native VAD early endpointing. May be NULL.
typedef int (*AudioBlockProbe)(void *ctx, const short *pcm, int n,
                               int speech, int silence_ms);

// Same as audio_record_until_silence_ex, plus a per-block probe. Returning
// non-zero from `probe` stops capture before `hang_ms` (the caller already
// provides a conservative hang fallback). `probe` may be NULL.
int audio_record_until_silence_probe(AudioCapture *cap, int rate, int max_ms,
                                     int hang_ms, AudioClip *out,
                                     int (*stop_poll)(void *), void *ctx,
                                     AudioBlockProbe probe, void *probe_ctx);

// Hold-to-talk capture: record until `stop_poll` returns non-zero or `max_ms`
// elapses; silence pauses do not end the turn. VAD still trims leading and
// trailing silence when the clip is finished.
int audio_record_push_to_talk(AudioCapture *cap, int rate, int max_ms,
                              AudioClip *out,
                              int (*stop_poll)(void *), void *ctx);

// Same, and call `on_pcm` with every captured block while the recording is
// live. The callback runs on the caller's thread between capture reads and
// must return quickly (queue/copy, no inference); it is used to feed the
// windowed streaming recogniser. `on_pcm` may be NULL.
int audio_record_push_to_talk_feed(AudioCapture *cap, int rate, int max_ms,
                                   AudioClip *out,
                                   int (*stop_poll)(void *), void *ctx,
                                   void (*on_pcm)(void *, const short *, int),
                                   void *pcm_ctx);

void audio_clip_free(AudioClip *c);

// Write 16-bit mono PCM as RIFF/WAVE. Returns 0 on success.
int audio_write_wav(const char *path, const short *pcm, int n, int rate);

// Read a 16-bit PCM RIFF/WAVE file. Fills *pcm (caller frees), *n (samples
// per channel), *rate and *channels. Extra chunks are skipped; 8-bit, float
// and compressed WAVs are rejected. Returns 0 on success.
int audio_read_wav(const char *path, short **pcm, int *n, int *rate,
                   int *channels);

#endif
