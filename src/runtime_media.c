// runtime_media.c — inline image/audio feed: tagged prompt markers,
// projector embedding feed and special-token wrappers.
#include "runtime_internal.h"
#include "vision.h"
#include "audio.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Encode one special token like "<|image_pad|>" by itself.
static int rt_special_id(Runtime *rt, const char *s) {
    int id = -1;
    return tok_encode(rt->mdl->tok, s, &id, 1, 1) == 1 ? id : -1;
}

static int rt_feed_trailer(Runtime *rt, int tok_end, int with_head) {
    if (with_head) return rt_feed(rt, tok_end) ? -1 : 0;
    return rt_feed_prefill(rt, tok_end) ? -1 : 0;
}

// Feed one image file: <|vision_start|>, one embedding per merged patch with
// (t, row, col) mrope positions, then <|vision_end|>. p0 is the position of the
// first pad, matching llama.cpp's mtmd_helper.
static int rt_feed_image(Runtime *rt, const VisionEngine *vis, const char *path,
                         int tok_start, int tok_pad, int tok_end, int with_head) {
    unsigned char *rgb = NULL;
    int w = 0, h = 0;
    if (vision_image_load(path, &rgb, &w, &h)) {
        rt_set_error("cannot read image %s: %s", path, vision_error());
        return -1;
    }
    float *pix = NULL;
    int tw = 0, th = 0;
    if (vision_preprocess(vis, rgb, w, h, &pix, &tw, &th)) {
        free(rgb); rt_set_error("image preprocess failed: %s", vision_error());
        return -1;
    }
    free(rgb);
    float *emb = NULL;
    int nt = 0;
    if (vision_encode(vis, pix, tw, th, &emb, &nt)) {
        free(pix); rt_set_error("image encode failed: %s", vision_error());
        return -1;
    }
    free(pix);
    const int patch = vision_patch_size(vis), merge = vision_merge(vis);
    const int gw = patch > 0 && merge > 0 ? tw / patch / merge : 0;
    const int E = rt_m_embd(rt->mdl);
    if (gw <= 0 || gw > nt || E != vision_text_dim(vis)) {
        free(emb); rt_set_error("image grid or embedding width mismatch");
        return -1;
    }
    int rc = 0;
    if (rt_feed_prefill(rt, tok_start)) rc = -1;
    const int p0 = rt->pos;
    int *mp = malloc((size_t)nt * 3 * sizeof *mp);
    if (!mp) { free(emb); rt_set_error("out of memory"); return -1; }
    for (int j = 0; j < nt; j++) {
        mp[(size_t)j * 3 + 0] = p0;
        mp[(size_t)j * 3 + 1] = p0 + j / gw;
        mp[(size_t)j * 3 + 2] = p0 + j % gw;
    }
    // Gemma 4 has no image-pad token: its image embeddings sit directly
    // between <|image> and <image|>, so record token 0 in the history.
    int hist_tok = rt_is_g4(rt) ? 0 : tok_pad;
    if (!rc && rt_feed_prefill_embd_batch(rt, hist_tok, emb, mp, nt)) rc = -1;
    free(mp);
    free(emb);
    if (!rc) rc = rt_feed_trailer(rt, tok_end, with_head);
    return rc;
}

// Walk `text` splitting on <open>path<close> markers: plain text is encoded
// and prefilled, each marked path is handed to `fn` (with_head set when no
// text follows it). Malformed markers stay as literal text.
typedef int (*RtTaggedFn)(Runtime *rt, const char *path, int with_head, void *ctx);

static int rt_feed_tagged(Runtime *rt, const char *text, const char *open,
                          const char *close, RtTaggedFn fn, void *ctx) {
    char *buf = strdup(text);
    int *ids = malloc(sizeof(int) * (size_t)rt->n_ctx);
    if (!buf || !ids) {
        free(buf); free(ids);
        rt_set_error("out of memory");
        return -1;
    }
    int rc = 0;
    char *p = buf;
    while (rc == 0) {
        char *m = strstr(p, open);
        char *path = NULL;
        if (m) {
            *m = 0;
            path = m + strlen(open);
            char *c = strchr(path, close[0]);
            if (!c) { m = NULL; path = NULL; }   // malformed: keep as text
            else *c = 0;
        }
        if (*p) {
            int n = rt_encode(rt, p, ids, rt->n_ctx);
            if (n <= 0 || rt_prefill(rt, ids, n)) { rc = -1; break; }
        }
        if (!m) break;
        // A media item followed by more text must not end on the LM head yet.
        char *after = path + strlen(path) + 1;
        int last = (*after == 0);
        if (fn(rt, path, last, ctx)) { rc = -1; break; }
        if (last) break;
        p = after;
    }
    free(buf);
    free(ids);
    return rc;
}

typedef struct { const VisionEngine *vis; int vs, vp, ve; } VisionFeed;

static int feed_vision_part(Runtime *rt, const char *path, int with_head, void *ctx) {
    const VisionFeed *vf = ctx;
    return rt_feed_image(rt, vf->vis, path, vf->vs, vf->vp, vf->ve, with_head);
}

int rt_feed_vision(Runtime *rt, const VisionEngine *vis, const char *text) {
    if (!rt || !vis || !text) return -1;
    const int g4 = rt_is_g4(rt);
    if (g4 != (vision_arch(vis) == VISION_ARCH_GEMMA4V)) {
        rt_set_error(g4 ? "Gemma 4 model needs a gemma4v vision projector"
                        : "Qwen3.5-VL model needs a qwen3vl_merger vision projector");
        return -1;
    }
    int vs, vp, ve;
    if (g4) {
        // Gemma 4: <|image> <image embeddings...> <image|>; there is no pad
        // token between the embeddings.
        vs = rt_special_id(rt, "<|image>");
        vp = 0;
        ve = rt_special_id(rt, "<image|>");
        if (vs < 0 || ve < 0) {
            rt_set_error("tokenizer has no <|image>/<image|> tokens; not a Gemma 4 VL vocabulary");
            return -1;
        }
    } else {
        vs = rt_special_id(rt, "<|vision_start|>");
        vp = rt_special_id(rt, "<|image_pad|>");
        ve = rt_special_id(rt, "<|vision_end|>");
        if (vs < 0 || vp < 0 || ve < 0) {
            rt_set_error("tokenizer has no <|vision_*|> tokens; not a VL vocabulary");
            return -1;
        }
    }
    VisionFeed vf = { vis, vs, vp, ve };
    return rt_feed_tagged(rt, text, RT_IMG_OPEN, RT_IMG_CLOSE, feed_vision_part, &vf);
}

// Feed one audio file: <|audio>, one embedding per encoder token in the
// text model's embedding space (sequential positions), then <audio|>.
static int rt_feed_audio_file(Runtime *rt, const AudioEngine *aud, const char *path,
                              int tok_start, int tok_end, int with_head) {
    float *samples = NULL;
    size_t ns = 0;
    int rate = 0;
    if (audio_wav_load(path, &samples, &ns, &rate)) {
        rt_set_error("cannot read audio %s: %s", path, audio_last_error());
        return -1;
    }
    if (rate != audio_sample_rate(aud)) {
        free(samples);
        rt_set_error("audio %s is %d Hz, need %d Hz", path, rate,
                     audio_sample_rate(aud));
        return -1;
    }
    float *emb = NULL;
    int nt = 0;
    if (audio_encode(aud, samples, ns, &emb, &nt)) {
        free(samples);
        rt_set_error("audio encode failed: %s", audio_last_error());
        return -1;
    }
    free(samples);
    const int E = rt_m_embd(rt->mdl);
    if (nt <= 0 || E != audio_text_dim(aud)) {
        free(emb);
        rt_set_error("audio embedding width mismatch (model %d, projector %d)",
                     E, audio_text_dim(aud));
        return -1;
    }
    int rc = 0;
    if (rt_feed_prefill(rt, tok_start)) rc = -1;
    for (int j = 0; j < nt && !rc; j++) {
        // Gemma 4 has no audio-pad token between the embeddings; record 0 in
        // the history and feed each row at its own sequential position.
        if (rt_feed_prefill_embd(rt, 0, emb + (size_t)j * E, NULL)) rc = -1;
    }
    free(emb);
    if (!rc) rc = rt_feed_trailer(rt, tok_end, with_head);
    return rc;
}

typedef struct { const AudioEngine *aud; int as, ae; } AudioFeed;

static int feed_audio_part(Runtime *rt, const char *path, int with_head, void *ctx) {
    const AudioFeed *af = ctx;
    return rt_feed_audio_file(rt, af->aud, path, af->as, af->ae, with_head);
}

int rt_feed_audio(Runtime *rt, const AudioEngine *aud, const char *text) {
    if (!rt || !aud || !text) return -1;
    if (rt->gs) {
        rt_set_error("audio input needs the CPU path (set KLLM_CPU=1)");
        return -1;
    }
    if (!rt_is_g4(rt) || audio_arch(aud) != AUDIO_ARCH_GEMMA4A) {
        rt_set_error("audio input currently supports Gemma 4 with a gemma4a projector");
        return -1;
    }
    const int as = rt_special_id(rt, "<|audio>");
    const int ae = rt_special_id(rt, "<|audio|>");
    if (as < 0 || ae < 0) {
        rt_set_error("tokenizer has no <|audio>/<audio|> tokens; not an audio-capable Gemma 4 vocabulary");
        return -1;
    }
    AudioFeed af = { aud, as, ae };
    return rt_feed_tagged(rt, text, RT_AUD_OPEN, RT_AUD_CLOSE, feed_audio_part, &af);
}
