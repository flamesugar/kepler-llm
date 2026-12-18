// gpu_stream.c — host-RAM layer streaming into VRAM slots.
//
// Large models do not always fit in VRAM even when every layer fits alone.
// Instead of dropping layers to the CPU, layers [stream_from, n_layer) keep
// their big matrices in a pinned host slab (in the exact byte layout the
// kernels read) and copy them into one of two VRAM slots:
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

int qw_gpu_stream_pack_layer(QwGpu *g, int il, GpuTensor **mats,
                             QTensor **srcs, const char **names, int n) {
    if (!g || il < 0 || il >= g->n_layer || il >= QW_MAX_LAYER || n <= 0 ||
        n > QW_STREAM_MAX_ITEMS)
        return -1;
    if (g->stream_host[il]) {   // a layer is packed once
        fprintf(stderr, "stream layer %d packed twice\n", il);
        return -1;
    }
    size_t soff[QW_STREAM_MAX_ITEMS] = {0}, qoff[QW_STREAM_MAX_ITEMS] = {0};
    size_t sb[QW_STREAM_MAX_ITEMS] = {0}, qb[QW_STREAM_MAX_ITEMS] = {0};
    size_t off = 0;
    for (int i = 0; i < n; i++) {
        if (!mats[i] || !srcs[i]) return -1;
        sb[i] = gpu_tensor_sbytes(srcs[i]);
        qb[i] = gpu_tensor_qbytes(srcs[i]);
        if (!qb[i]) {
            fprintf(stderr, "stream %s: no packed data\n",
                    names && names[i] ? names[i] : "?");
            return -1;
        }
        if (sb[i]) { off = up256(off); soff[i] = off; off += up256(sb[i]); }
        off = up256(off);
        qoff[i] = off;
        off += qb[i];
    }
    void *slab = NULL;
    int pinned = 1;
    if (gpu_host_alloc(off, &slab)) {
        slab = malloc(off);
        pinned = 0;
        if (!slab) {
            fprintf(stderr, "stream layer %d: %zu bytes: %s\n", il, off, gpu_last_error());
            return -1;
        }
        fprintf(stderr, "stream layer %d: %zu bytes: pinned alloc failed (%s); "
                        "using pageable memory (slower copies)\n",
                il, off, gpu_last_error());
    }
    for (int i = 0; i < n; i++) {
        char *base = (char *)slab;
        if (gpu_tensor_pack_host(srcs[i], sb[i] ? base + soff[i] : NULL,
                                 base + qoff[i])) {
            fprintf(stderr, "stream %s: cannot pack %s\n",
                    names && names[i] ? names[i] : "?", qf_name(srcs[i]->fmt));
            if (pinned) gpu_host_free(slab); else free(slab);
            return -1;
        }
        GpuTensor *d = mats[i];
        QTensor *t = srcs[i];
        d->fmt = t->fmt;
        d->M = t->Mp;
        d->Mlog = t->M;
        d->K = t->K;
        d->s = d->mn = d->q = 0;
        d->ready = 0;
        QwStreamItem *it = &g->stream_items[il][i];
        it->t = d;
        it->soff = soff[i]; it->qoff = qoff[i];
        it->sbytes = sb[i]; it->qbytes = qb[i];
        it->has_s = sb[i] != 0;
    }
    g->stream_host[il] = slab;
    g->stream_host_bytes[il] = off;
    g->stream_host_pinned[il] = (unsigned char)pinned;
    g->stream_items_n[il] = n;
    if (off > g->stream_slot_bytes) g->stream_slot_bytes = off;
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
    for (int il = 0; il < g->n_layer && il < QW_MAX_LAYER; il++) {
        if (g->stream_host[il]) {
            if (g->stream_host_pinned[il]) gpu_host_free(g->stream_host[il]);
            else free(g->stream_host[il]);
            g->stream_host[il] = NULL;
        }
        g->stream_host_bytes[il] = 0;
        g->stream_host_pinned[il] = 0;
        g->stream_items_n[il] = 0;
    }
    g->stream_prefetch_il = -1;
    g->stream_prefetch_slot = -1;
}

// Queue the copy of layer `il` into `slot` on the copy stream. The copy waits
// for the compute event that released this slot (if it was used before), and
// a ready event is recorded on the copy stream after the transfer.
static int stream_prefetch(QwGpu *g, int il, int slot) {
    if (il < 0 || il >= g->n_layer) return 0;
    if (slot < 0 || slot >= QW_STREAM_SLOTS) return -1;
    if (!g->stream_copy || !g->stream_ready[slot] || !g->d_stream_slot[slot])
        return -1;
    if (g->stream_used_valid[slot]) {
        if (gpu_stream_wait_event(g->stream_copy, g->stream_used[slot])) {
            fprintf(stderr, "stream wait layer %d: %s\n", il, gpu_last_error());
            return -1;
        }
    }
    if (gpu_mem_h2d_on(g->d_stream_slot[slot], g->stream_host[il],
                       g->stream_host_bytes[il], g->stream_copy)) {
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
    if (g->stream_from < g->n_layer && g->stream_host[g->stream_from])
        stream_prefetch(g, g->stream_from, 0);
}

// Blocking fallback if the prefetch did not happen (copy stream or events
// unavailable): load the slot on the compute stream in order with its kernels.
static void stream_load_sync(QwGpu *g, int il, int slot) {
    if (g->stream_used_valid[slot] && gpu_compute_stream())
        gpu_stream_wait_event(gpu_compute_stream(), g->stream_used[slot]);
    if (gpu_mem_h2d(g->d_stream_slot[slot], g->stream_host[il],
                    g->stream_host_bytes[il])) {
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
    if (!g || !g->streamed || il < g->stream_from || il >= g->n_layer) return;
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
    if (next < g->n_layer && g->stream_host[next]) {
        int nslot = (next - g->stream_from) % QW_STREAM_SLOTS;
        if (!stream_prefetch(g, next, nslot))
            ;   // on failure layer_begin(next) falls back to stream_load_sync
    }
}

void qw_gpu_stream_layer_end(QwGpu *g, int il) {
    if (!g || !g->streamed || il < g->stream_from || il >= g->n_layer) return;
    int slot = (il - g->stream_from) % QW_STREAM_SLOTS;
    if (gpu_event_record_on(g->stream_used[slot], gpu_compute_stream()))
        fprintf(stderr, "stream used layer %d: %s\n", il, gpu_last_error());
    g->stream_used_valid[slot] = 1;
}
