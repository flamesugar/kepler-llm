// gpu_stream.c — host-RAM layer streaming into VRAM slots.
//
// Large models do not always fit in VRAM even when every layer fits alone.
// Instead of dropping layers to the CPU, layers [stream_from, n_layer) keep
// their big matrices in the model's existing host weight buffers (plus a
// small packed-scales buffer for (scale,min) formats) and copy them into one
// of two VRAM slots:
//
//   pass_begin       prefetch the first streamed layer into slot 0
//   layer_begin il   compute waits for slot ready; patch the layer's tensor
//                    pointers to the slot; start prefetching il+1 into the
//                    other slot (the copy stream waits until that slot is no
//                    longer used by compute)
//   ...kernels...    the copy of il+1 overlaps the compute of il
//   layer_end il     record the compute-stream event that frees the slot
//
// Norms and other small f32 vectors stay resident. The copy and compute
// streams are ordered only by CUDA events, so the compute stream never waits
// for a copy it does not need yet and the copy never overwrites a slot whose
// kernels are still running.
#include "gpu_model.h"
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t up256(size_t v) { return (v + 255u) & ~(size_t)255u; }

static void stream_layer_clear_items(QwGpu *g, int il) {
    if (!g || il < 0 || il >= QW_MAX_LAYER) return;
    for (int i = 0; i < g->stream_items_n[il]; i++) {
        QwStreamItem *it = &g->stream_items[il][i];
        if (it->owned_s) {
            if (it->s_pinned) gpu_host_free(it->owned_s);
            else free(it->owned_s);
        }
        memset(it, 0, sizeof *it);
    }
    g->stream_items_n[il] = 0;
    g->stream_host_bytes[il] = 0;
}

int qw_gpu_stream_pack_layer(QwGpu *g, int il, GpuTensor **mats,
                             QTensor **srcs, const char **names, int n) {
    if (!g || il < g->il0 || il >= g->il1 || il >= QW_MAX_LAYER || n <= 0 ||
        n > QW_STREAM_MAX_ITEMS)
        return -1;
    if (g->stream_items_n[il]) {   // a layer is packed once
        fprintf(stderr, "stream layer %d packed twice\n", il);
        return -1;
    }
    size_t off = 0;
    for (int i = 0; i < n; i++) {
        if (!mats[i] || !srcs[i]) {
            stream_layer_clear_items(g, il);
            return -1;
        }
        QTensor *t = srcs[i];
        size_t sb = gpu_tensor_sbytes(t);
        size_t qb = gpu_tensor_qbytes(t);
        if (!qb) {
            fprintf(stderr, "stream %s: no packed data\n",
                    names && names[i] ? names[i] : "?");
            stream_layer_clear_items(g, il);
            return -1;
        }
        const void *s_host = NULL, *q_host = NULL;
        int pack_s = 0;
        if (gpu_tensor_host_src(t, &s_host, &q_host, &pack_s)) {
            fprintf(stderr, "stream %s: no host source\n",
                    names && names[i] ? names[i] : "?");
            stream_layer_clear_items(g, il);
            return -1;
        }
        void *owned_s = NULL;
        int pinned = 0;
        if (sb && pack_s) {
            if (gpu_host_alloc(sb, &owned_s)) {
                owned_s = malloc(sb);
                pinned = 0;
                if (!owned_s) {
                    fprintf(stderr, "stream layer %d: %zu bytes scales: %s\n",
                            il, sb, gpu_last_error());
                    stream_layer_clear_items(g, il);
                    return -1;
                }
            } else {
                pinned = 1;
            }
            if (gpu_tensor_pack_scales(t, owned_s)) {
                if (pinned) gpu_host_free(owned_s); else free(owned_s);
                stream_layer_clear_items(g, il);
                return -1;
            }
            s_host = owned_s;
        } else if (sb && !s_host) {
            stream_layer_clear_items(g, il);
            return -1;
        }
        size_t soff = 0, qoff = 0;
        if (sb) {
            off = up256(off);
            soff = off;
            off += up256(sb);
        }
        off = up256(off);
        qoff = off;
        off += qb;

        QwStreamItem *it = &g->stream_items[il][i];
        it->t = mats[i];
        it->s_host = s_host;
        it->q_host = q_host;
        it->owned_s = owned_s;
        it->s_pinned = (unsigned char)pinned;
        it->soff = soff;
        it->qoff = qoff;
        it->sbytes = sb;
        it->qbytes = qb;
        it->has_s = sb != 0;
        g->stream_items_n[il] = i + 1;

        GpuTensor *d = mats[i];
        d->fmt = t->fmt;
        d->M = t->Mp;
        d->Mlog = t->M;
        d->K = t->K;
        d->s = d->mn = d->q = 0;
        d->ready = 0;
    }
    if (off > g->stream_slot_bytes) g->stream_slot_bytes = off;
    g->stream_host_bytes[il] = off;
    g->streamed = 1;
    return 0;
}

int qw_gpu_stream_init(QwGpu *g) {
    if (!g || !g->streamed) return 0;
    if (g->stream_copy) return 0;
    if (gpu_use_stream()) {
        fprintf(stderr, "stream: compute stream: %s\n", gpu_last_error());
        return -1;
    }
    if (gpu_copy_stream_create(&g->stream_copy)) {
        fprintf(stderr, "stream: copy stream: %s\n", gpu_last_error());
        goto fail;
    }
    for (int i = 0; i < QW_STREAM_SLOTS; i++) {
        if (gpu_event_create(&g->stream_ready[i]) ||
            gpu_event_create(&g->stream_used[i])) {
            fprintf(stderr, "stream: events: %s\n", gpu_last_error());
            goto fail;
        }
        if (gpu_mem_alloc(g->stream_slot_bytes, &g->d_stream_slot[i])) {
            fprintf(stderr, "stream: slot %d (%zu MB): %s\n", i,
                    g->stream_slot_bytes >> 20, gpu_last_error());
            goto fail;
        }
    }
    for (int i = 0; i < QW_STREAM_SLOTS; i++) g->stream_used_valid[i] = 0;
    g->stream_prefetch_il = -1;
    g->stream_prefetch_slot = -1;
    g->stream_bytes_moved = 0;
    g->stream_copies = 0;
    return 0;
fail:
    qw_gpu_stream_free(g);
    return -1;
}

void qw_gpu_stream_free(QwGpu *g) {
    if (!g) return;
    for (int i = 0; i < QW_STREAM_SLOTS; i++) {
        if (g->stream_ready[i]) { gpu_event_destroy(g->stream_ready[i]); g->stream_ready[i] = NULL; }
        if (g->stream_used[i]) { gpu_event_destroy(g->stream_used[i]); g->stream_used[i] = NULL; }
        if (g->d_stream_slot[i]) { gpu_mem_free(g->d_stream_slot[i]); g->d_stream_slot[i] = 0; }
        g->stream_used_valid[i] = 0;
    }
    if (g->stream_copy) { gpu_stream_destroy(g->stream_copy); g->stream_copy = NULL; }
    for (int il = g->il0; il < g->il1 && il < QW_MAX_LAYER; il++)
        stream_layer_clear_items(g, il);
    g->stream_prefetch_il = -1;
    g->stream_prefetch_slot = -1;
}

// Copy every matrix of layer `il` into the VRAM slot. `sync` uses blocking
// copies for the fallback path; otherwise the copies run on `stream`.
static int stream_copy_layer(QwGpu *g, int il, int slot, int sync, void *stream) {
    unsigned long long base = g->d_stream_slot[slot];
    int n = g->stream_items_n[il];
    for (int i = 0; i < n; i++) {
        QwStreamItem *it = &g->stream_items[il][i];
        if (it->has_s) {
            int r = sync ? gpu_mem_h2d(base + it->soff, it->s_host, it->sbytes)
                         : gpu_mem_h2d_on(base + it->soff, it->s_host,
                                          it->sbytes, stream);
            if (r) return -1;
        }
        int r = sync ? gpu_mem_h2d(base + it->qoff, it->q_host, it->qbytes)
                     : gpu_mem_h2d_on(base + it->qoff, it->q_host,
                                      it->qbytes, stream);
        if (r) return -1;
    }
    return 0;
}

// Queue the copy of layer `il` into `slot` on the copy stream. The copy waits
// for the compute event that released this slot (if it was used before), and
// a ready event is recorded on the copy stream after the transfer.
static int stream_prefetch(QwGpu *g, int il, int slot) {
    if (il < g->il0 || il >= g->il1) return 0;
    if (slot < 0 || slot >= QW_STREAM_SLOTS) return -1;
    if (!g->stream_copy || !g->stream_ready[slot] || !g->d_stream_slot[slot])
        return -1;
    if (g->stream_used_valid[slot]) {
        if (gpu_stream_wait_event(g->stream_copy, g->stream_used[slot])) {
            fprintf(stderr, "stream wait layer %d: %s\n", il, gpu_last_error());
            return -1;
        }
    }
    if (stream_copy_layer(g, il, slot, 0, g->stream_copy)) {
        fprintf(stderr, "stream copy layer %d: %s\n", il, gpu_last_error());
        return -1;
    }
    if (gpu_event_record_on(g->stream_ready[slot], g->stream_copy)) {
        fprintf(stderr, "stream ready layer %d: %s\n", il, gpu_last_error());
        return -1;
    }
    g->stream_prefetch_il = il;
    g->stream_prefetch_slot = slot;
    g->stream_bytes_moved += g->stream_host_bytes[il];
    g->stream_copies++;
    return 0;
}

void qw_gpu_stream_pass_begin(QwGpu *g) {
    if (!g || !g->streamed) return;
    g->stream_prefetch_il = -1;
    g->stream_prefetch_slot = -1;
    if (g->stream_from < g->il1 && g->stream_items_n[g->stream_from])
        stream_prefetch(g, g->stream_from, 0);
}

// Blocking fallback if the prefetch did not happen (copy stream or events
// unavailable): load the slot on the compute stream in order with its kernels.
static void stream_load_sync(QwGpu *g, int il, int slot) {
    if (g->stream_used_valid[slot] && gpu_compute_stream())
        gpu_stream_wait_event(gpu_compute_stream(), g->stream_used[slot]);
    if (stream_copy_layer(g, il, slot, 1, NULL)) {
        fprintf(stderr, "stream sync copy layer %d: %s\n", il, gpu_last_error());
        return;
    }
    if (gpu_event_record_on(g->stream_ready[slot], gpu_compute_stream()))
        fprintf(stderr, "stream sync ready layer %d: %s\n", il, gpu_last_error());
    g->stream_prefetch_il = il;
    g->stream_prefetch_slot = slot;
    g->stream_bytes_moved += g->stream_host_bytes[il];
    g->stream_copies++;
}

void qw_gpu_stream_layer_begin(QwGpu *g, int il) {
    if (!g || !g->streamed || il < g->stream_from || il >= g->il1) return;
    int slot = (il - g->stream_from) % QW_STREAM_SLOTS;
    int async = (g->stream_prefetch_il == il && g->stream_prefetch_slot == slot);
    if (!async) stream_load_sync(g, il, slot);
    // Compute must not read the slot before the copy that fills it is done.
    if (g->stream_ready[slot] &&
        gpu_stream_wait_event(gpu_compute_stream(), g->stream_ready[slot]))
        fprintf(stderr, "stream wait ready layer %d: %s\n", il, gpu_last_error());

    unsigned long long base = g->d_stream_slot[slot];
    int n = g->stream_items_n[il];
    for (int i = 0; i < n; i++) {
        QwStreamItem *it = &g->stream_items[il][i];
        GpuTensor *t = it->t;
        t->s = it->has_s ? base + it->soff : 0;
        t->mn = t->s;
        t->q = base + it->qoff;
        t->ready = 1;
    }

    // Prefetch the next streamed layer into the other slot; it overlaps this
    // layer's compute because the copy stream only waits for the event that
    // freed that other slot.
    int next = il + 1;
    if (next < g->il1 && g->stream_items_n[next]) {
        int nslot = (next - g->stream_from) % QW_STREAM_SLOTS;
        // On failure layer_begin(next) falls back to stream_load_sync.
        (void)stream_prefetch(g, next, nslot);
    }
}

void qw_gpu_stream_layer_end(QwGpu *g, int il) {
    if (!g || !g->streamed || il < g->stream_from || il >= g->il1) return;
    int slot = (il - g->stream_from) % QW_STREAM_SLOTS;
    if (gpu_event_record_on(g->stream_used[slot], gpu_compute_stream()))
        fprintf(stderr, "stream used layer %d: %s\n", il, gpu_last_error());
    g->stream_used_valid[slot] = 1;
}
