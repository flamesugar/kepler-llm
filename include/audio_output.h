// audio_output.h — play 16-bit PCM through a child process.
//
// The mirror image of audio_capture: the engine never links ALSA or
// PipeWire headers, it just writes raw S16 samples to the stdin of
// `pw-play`, `pacat` or `aplay`. AUDIO_OUT_CMD overrides the backend with
// an arbitrary shell command (used by tests and by odd setups).
#ifndef KLLM_AUDIO_OUTPUT_H
#define KLLM_AUDIO_OUTPUT_H

// Open a playback stream at `rate` Hz, `channels` interleaved 16-bit
// channels (1 = mono, 2 = stereo...). Returns NULL and sets
// audio_output_error() when no backend is available.
typedef struct AudioOutput AudioOutput;
AudioOutput *audio_output_open(int rate, int channels);

// Blocking write of `frames` interleaved frames. Returns 0 on success,
// -1 when the backend died or the write failed. A short write is looped.
int audio_output_write(AudioOutput *out, const short *pcm, int frames);

// Close the pipe and wait for the backend to play what is buffered (up to
// two seconds), then terminate it. Safe with NULL. Frees `out`.
void audio_output_close(AudioOutput *out);

// Number of frames accepted so far, or 0 for NULL.
long audio_output_written(const AudioOutput *out);

const char *audio_output_error(void);

#endif
