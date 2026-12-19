// wav_util.h — little-endian fields and the canonical PCM16 WAV header.
//
// WAV readers live in audio.c, audio_capture.c and asr.c with their own error
// policy; the byte layout they share is defined here once, along with the
// 44-byte mono header written by capture and the HTTP speech endpoints.
#ifndef KLLM_WAV_UTIL_H
#define KLLM_WAV_UTIL_H

#include <stdint.h>
#include <string.h>

static inline uint16_t wav_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t wav_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void wav_put_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xff);
    p[1] = (uint8_t)((v >> 8) & 0xff);
}

static inline void wav_put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xff);
    p[1] = (uint8_t)((v >> 8) & 0xff);
    p[2] = (uint8_t)((v >> 16) & 0xff);
    p[3] = (uint8_t)((v >> 24) & 0xff);
}

// Fill the 44-byte header for 16-bit mono PCM. Pass 0xffffffff for data_bytes
// to emit a streaming header with unknown sizes.
static inline void wav_header_pcm16(uint8_t *h, int rate, uint32_t data_bytes) {
    uint32_t r = (uint32_t)(rate > 0 ? rate : 16000);
    memcpy(h + 0, "RIFF", 4);
    wav_put_le32(h + 4, 36u + data_bytes);
    memcpy(h + 8, "WAVEfmt ", 8);
    wav_put_le32(h + 16, 16);          // fmt chunk size
    wav_put_le16(h + 20, 1);           // PCM
    wav_put_le16(h + 22, 1);           // mono
    wav_put_le32(h + 24, r);
    wav_put_le32(h + 28, r * 2u);      // byte rate
    wav_put_le16(h + 32, 2);           // block align
    wav_put_le16(h + 34, 16);          // bits per sample
    memcpy(h + 36, "data", 4);
    wav_put_le32(h + 40, data_bytes);
}

#endif
