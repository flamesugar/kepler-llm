// chat_voice_preview.c — live transcript preview in the chat input line.
//
// Kept out of tools/chat.c (R1 modularity rule): the preview owns only a
// snapshot of the LineEdit and the UI pointer, so clearing it restores the
// exact base line/cursor the user had before Ctrl+G.
#include "chat_internal.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    LineEdit *e;
    ChatUI *ui;
    char *base;
    size_t len, pos;
} VoicePreview;

void *chat_voice_preview_begin(LineEdit *e, ChatUI *ui) {
    if (!e) return NULL;
    VoicePreview *vp = calloc(1, sizeof *vp);
    if (!vp) return NULL;
    vp->e = e;
    vp->ui = ui;
    vp->len = e->len;
    vp->pos = e->pos;
    vp->base = malloc(e->len + 1);
    if (!vp->base) { free(vp); return NULL; }
    if (e->len && e->buf) memcpy(vp->base, e->buf, e->len);
    vp->base[e->len] = 0;
    return vp;
}

void chat_voice_preview_show(void *ctx, const char *text) {
    VoicePreview *vp = ctx;
    if (!vp || !vp->ui || !cui_on(vp->ui)) return;
    le_set(vp->e, vp->base, vp->len, vp->pos);
    if (text)
        for (const char *p = text; *p; p++)
            le_feed(vp->e, (unsigned char)(*p == '\n' ? ' ' : *p));
    cui_set_input(vp->ui, vp->e->buf ? vp->e->buf : "", vp->e->len, vp->e->pos);
}

void chat_voice_preview_end(void *ctx) {
    VoicePreview *vp = ctx;
    if (!vp) return;
    le_set(vp->e, vp->base, vp->len, vp->pos);
    free(vp->base);
    free(vp);
}
