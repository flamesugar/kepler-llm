// runtime_snap.c — prefix snapshots (in-memory and on-disk) and restore.
#include "runtime_internal.h"
#include "gpu.h"
#include "kv_fmt.h"
#include "qfmt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>

// ---- prefix snapshots (GPU path) -------------------------------------------
// The reconstructible state at position P is: KV rows [0,P) for every full
// attention layer (token-major, so a byte prefix of each buffer), plus the
// conv ring and delta-net matrix of every recurrent layer, plus the history.

// Fingerprint ties a snapshot to one model file and one execution plan. It is
// cheap (stat + a few header fields) and is checked on both save and restore,
// so mixing snapshots between models of the same shape cannot silently corrupt
// the cache.
static uint64_t snap_hash(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

static uint64_t snap_fingerprint(const Runtime *rt) {
    const QwModel *m = &rt->mdl->m;
    const char *path = rt->mdl->path ? rt->mdl->path : "";
    uint64_t h = 0xcbf29ce484222325ull;
    h = snap_hash(h, path, strlen(path));
    struct stat st;
    if (stat(path, &st) == 0) {
        uint64_t meta[2] = { (uint64_t)st.st_size, (uint64_t)st.st_mtime };
        h = snap_hash(h, meta, sizeof meta);
    }
    const QwGpu *w = rt->mdl->g;
    int vals[] = {
        m->hp.n_layer, m->hp.n_embd, m->hp.n_head, m->hp.n_head_kv,
        m->hp.head_dim, m->hp.n_vocab, w ? w->il0 : rt->il0,
        w ? w->kv_ktype : 0, w ? w->kv_vtype : 0,
    };
    h = snap_hash(h, vals, sizeof vals);
    int ns = rt->split ? rt->mdl->n_stages : 0;
    if (ns > 1) {
        int info[1 + 3 * GPU_MAX_SLOTS];
        info[0] = ns;
        for (int i = 0; i < ns; i++) {
            info[1 + 3 * i] = rt->mdl->stage_il0[i];
            info[2 + 3 * i] = rt->mdl->stage_il1[i];
            info[3 + 3 * i] = gpu_slot_device_index(rt->mdl->sg[i]->dev_slot);
        }
        h = snap_hash(h, info, (size_t)(1 + 3 * ns) * sizeof(int));
    }
    return h;
}

static void snap_layer_sizes(const QwModel *m, size_t *sbytes, size_t *cbytes) {
    const QwHparams *h = &m->hp;
    size_t KD = (size_t)h->ssm_d_state, VH = (size_t)h->ssm_dt_rank;
    size_t CD = KD * (size_t)h->ssm_n_group * 2 + (size_t)h->ssm_d_inner;
    *sbytes = VH * KD * KD * 4;
    *cbytes = (size_t)(h->ssm_conv_kernel - 1) * CD * 4;
}

static void snap_kv_parts(const QwModel *m, const QwGpu *g, int n, size_t p[4]) {
    const QwHparams *h = &m->hp;
    size_t rows = (size_t)n * (size_t)h->n_head_kv;
    size_t hd = (size_t)h->head_dim;
    p[0] = rows * kv_row_bytes(g->kv_ktype, hd);
    p[1] = rows * kv_row_bytes(g->kv_vtype, hd);
    p[2] = rows * kv_scale_bytes(g->kv_ktype, hd);
    p[3] = rows * kv_scale_bytes(g->kv_vtype, hd);
}

static size_t snap_kv_layer_bytes(const QwModel *m, const QwGpu *g, int n, size_t p[4]) {
    snap_kv_parts(m, g, n, p);
    return p[0] + p[1] + p[2] + p[3];
}

// Exact host-buffer sizes for a snapshot at position n. Save/load and the
// in-memory snapshot must agree byte for byte; keeping one function avoids
// the cache silently drifting when a layer layout changes.
static void snap_sizes(const Runtime *rt, int n, size_t *rec, size_t *kv,
                       size_t *crec, size_t *ckv) {
    const QwModel *m = &rt->mdl->m;
    const QwGpu *w = rt->mdl->g;
    const QwGpuState *s = rt->gs;
    size_t sb, cb;
    snap_layer_sizes(m, &sb, &cb);
    *rec = *kv = *crec = *ckv = 0;
    if (!s) {
        // Pure CPU: every layer lives in QwState, so all of it is "CPU
        // prefix" state from the snapshot's point of view.
        for (int il = 0; il < m->hp.n_layer; il++) {
            size_t cr, ck;
            *crec += qw_state_layer_bytes(m, il, n, &cr, &ck);
            *ckv += ck;
        }
        return;
    }
    for (int il = w->il0; il < m->hp.n_layer && il < w->n_layer; il++) {
        if (m->layers[il].is_recr) *rec += sb + cb;
        else {
            size_t pp[4];
            *kv += snap_kv_layer_bytes(m, w, n, pp);
        }
    }
    for (int il = 0; il < w->il0 && il < m->hp.n_layer; il++) {
        size_t cr, ck;
        *crec += qw_state_layer_bytes(m, il, n, &cr, &ck);
        *ckv += ck;
    }
}

// Sizes of one layer-split stage's snapshot slice.
static void snap_split_sizes(const Runtime *rt, int n, int stage,
                             size_t *rec, size_t *kv) {
    const QwModel *m = &rt->mdl->m;
    const QwGpu *g = rt->mdl->sg[stage];
    size_t sb, cb, pp[4];
    snap_layer_sizes(m, &sb, &cb);
    *rec = *kv = 0;
    int il0 = rt->mdl->stage_il0[stage];
    int il1 = rt->mdl->stage_il1[stage];
    for (int il = il0; il < il1 && il < m->hp.n_layer; il++) {
        if (m->layers[il].is_recr) *rec += sb + cb;
        else *kv += snap_kv_layer_bytes(m, g, n, pp);
    }
}

void rt_snapshot_free(RtSnap *s) {
    if (!s) return;
    free(s->hist); free(s->rec); free(s->kv);
    free(s->crec); free(s->ckv); free(s->logits);
    for (int i = 0; i < GPU_MAX_SLOTS; i++) {
        free(s->srec[i]); free(s->skv[i]);
    }
    free(s);
}

int rt_snapshot_len(const RtSnap *s) { return s ? s->n : 0; }

size_t rt_snapshot_bytes(const RtSnap *s) {
    if (!s) return 0;
    size_t b = sizeof *s + (size_t)s->n * sizeof(int) + s->rec_bytes + s->kv_bytes +
               s->crec_bytes + s->ckv_bytes + s->logits_bytes;
    for (int i = 0; i < s->n_stages && i < GPU_MAX_SLOTS; i++)
        b += s->srec_bytes[i] + s->skv_bytes[i];
    return b;
}

int rt_snapshot_match(const RtSnap *s, const int *ids, int n) {
    if (!s || !ids || s->n <= 0 || s->n > n) return 0;
    return memcmp(s->hist, ids, (size_t)s->n * sizeof(int)) == 0 ? s->n : 0;
}

// On-disk snapshot: fixed header, then the buffers in a fixed order. The
// payload checksum catches truncation and torn writes; the fingerprint and
// plan fields reject a file from another model, KV format or layer split.
#define SNAP_MAGIC "KLSNAP1\0"
#define SNAP_VERSION 1u

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t hdr_bytes;
    uint64_t fp;
    int32_t  n, il0;
    int32_t  kv_ktype, kv_vtype;
    int32_t  n_vocab, n_embd, n_layer, n_ctx;
    uint64_t hist_bytes, logits_bytes;
    uint64_t rec_bytes, kv_bytes, crec_bytes, ckv_bytes;
    uint64_t payload_sum;
} SnapHdr;

// Version 2: layer-split snapshots (one KV/recurrent slice per stage). Single
// device and CPU snapshots keep writing v1 so existing caches remain readable.
#define SNAP_VERSION2 2u
typedef struct {
    uint64_t rec_bytes, kv_bytes;
    int32_t  il0, il1;
    int32_t  kv_ktype, kv_vtype;
    int32_t  pad[2];
} SnapStageHdr;

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t hdr_bytes;
    uint64_t fp;
    int32_t  n, n_stages;
    int32_t  n_vocab, n_embd, n_layer, n_ctx;
    int32_t  kv_ktype, kv_vtype;
    int32_t  pad[2];
    uint64_t hist_bytes, logits_bytes;
    uint64_t payload_sum;
    SnapStageHdr st[GPU_MAX_SLOTS];
} SnapHdrV2;

static int snap_put(FILE *f, const void *p, size_t n, uint64_t *sum) {
    if (!n) return 0;
    if (fwrite(p, 1, n, f) != n) return -1;
    *sum = snap_hash(*sum, p, n);
    return 0;
}

static int snap_get(FILE *f, void *p, size_t n, uint64_t *sum) {
    if (!n) return 0;
    if (fread(p, 1, n, f) != n) return -1;
    *sum = snap_hash(*sum, p, n);
    return 0;
}

int rt_snapshot_save(const RtSnap *s, const char *path) {
    if (!s || !path || !*path || s->n <= 0) return -1;
    int v2 = s->n_stages >= 2;
    SnapHdr h;
    SnapHdrV2 h2;
    memset(&h, 0, sizeof h);
    memset(&h2, 0, sizeof h2);
    if (!v2) {
        memcpy(h.magic, SNAP_MAGIC, 8);
        h.version = SNAP_VERSION;
        h.hdr_bytes = sizeof h;
        h.fp = s->fp;
        h.n = s->n;
        h.il0 = s->il0;
        h.kv_ktype = s->kv_ktype;
        h.kv_vtype = s->kv_vtype;
        h.n_vocab = s->n_vocab;
        h.n_embd = s->n_embd;
        h.n_layer = s->n_layer;
        h.n_ctx = s->n_ctx;
        h.hist_bytes = (uint64_t)s->n * sizeof(int);
        h.logits_bytes = s->logits_bytes;
        h.rec_bytes = s->rec_bytes;
        h.kv_bytes = s->kv_bytes;
        h.crec_bytes = s->crec_bytes;
        h.ckv_bytes = s->ckv_bytes;
    } else {
        memcpy(h2.magic, SNAP_MAGIC, 8);
        h2.version = SNAP_VERSION2;
        h2.hdr_bytes = sizeof h2;
        h2.fp = s->fp;
        h2.n = s->n;
        h2.n_stages = s->n_stages;
        h2.n_vocab = s->n_vocab;
        h2.n_embd = s->n_embd;
        h2.n_layer = s->n_layer;
        h2.n_ctx = s->n_ctx;
        h2.kv_ktype = s->kv_ktype;
        h2.kv_vtype = s->kv_vtype;
        h2.hist_bytes = (uint64_t)s->n * sizeof(int);
        h2.logits_bytes = s->logits_bytes;
        for (int i = 0; i < s->n_stages && i < GPU_MAX_SLOTS; i++) {
            h2.st[i].rec_bytes = s->srec_bytes[i];
            h2.st[i].kv_bytes = s->skv_bytes[i];
            h2.st[i].il0 = s->stage_il0[i];
            h2.st[i].il1 = s->stage_il1[i];
            h2.st[i].kv_ktype = s->kv_ktype;
            h2.st[i].kv_vtype = s->kv_vtype;
        }
    }
    // Write to a per-process temp file and rename it into place. A crash in the
    // middle of a save then leaves the previous cache intact; only a full,
    // fsynced file ever replaces it. The checksum still guards torn writes on
    // filesystems that do not honour rename+fsync.
    size_t plen = strlen(path);
    char *tmp = malloc(plen + 32);
    if (!tmp) return -1;
    snprintf(tmp, plen + 32, "%s.tmp.%ld", path, (long)getpid());
    // 0600 up front: a snapshot carries the token history of the conversation.
    // mkstemp-style permissions matter here, so do not rely on the umask.
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) { free(tmp); return -1; }
    (void)fchmod(fd, 0600);
    FILE *f = fdopen(fd, "wb");
    if (!f) { close(fd); remove(tmp); free(tmp); return -1; }
    if (!v2) {
        if (fwrite(&h, sizeof h, 1, f) != 1) goto fail;
    } else {
        if (fwrite(&h2, sizeof h2, 1, f) != 1) goto fail;
    }
    uint64_t sum = 0xcbf29ce484222325ull;
    if (!v2) {
        if (snap_put(f, s->hist, (size_t)s->n * sizeof(int), &sum) ||
            snap_put(f, s->logits, s->logits_bytes, &sum) ||
            snap_put(f, s->rec, s->rec_bytes, &sum) ||
            snap_put(f, s->kv, s->kv_bytes, &sum) ||
            snap_put(f, s->crec, s->crec_bytes, &sum) ||
            snap_put(f, s->ckv, s->ckv_bytes, &sum)) goto fail;
        h.payload_sum = sum;
        if (fseek(f, 0, SEEK_SET) != 0 || fwrite(&h, sizeof h, 1, f) != 1) goto fail;
    } else {
        if (snap_put(f, s->hist, (size_t)s->n * sizeof(int), &sum) ||
            snap_put(f, s->logits, s->logits_bytes, &sum)) goto fail;
        for (int i = 0; i < s->n_stages && i < GPU_MAX_SLOTS; i++) {
            if (snap_put(f, s->srec[i], s->srec_bytes[i], &sum) ||
                snap_put(f, s->skv[i], s->skv_bytes[i], &sum)) goto fail;
        }
        h2.payload_sum = sum;
        if (fseek(f, 0, SEEK_SET) != 0 || fwrite(&h2, sizeof h2, 1, f) != 1) goto fail;
    }
    if (fflush(f) != 0 || fsync(fileno(f)) != 0) goto fail;
    if (fclose(f) != 0) { f = NULL; goto fail; }
    f = NULL;
    if (rename(tmp, path) != 0) goto fail;
    free(tmp);
    return 0;
fail:
    if (f) fclose(f);
    remove(tmp);
    free(tmp);
    return -1;
}

RtSnap *rt_snapshot_load(const Runtime *rt, const char *path) {
    if (!rt || !path) return NULL;
    int rt_split = rt->split && rt->mdl->n_stages > 1;
    if (!rt_split && rt->gs && !rt->mdl->g->full_ready) return NULL;
    if (!rt->gs && !rt->st) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char magic[8];
    uint32_t ver = 0, hb = 0;
    if (fread(magic, 1, 8, f) != 8 || fread(&ver, 4, 1, f) != 1 ||
        fread(&hb, 4, 1, f) != 1 || memcmp(magic, SNAP_MAGIC, 8) != 0) {
        fclose(f);
        return NULL;
    }
    const QwModel *m = &rt->mdl->m;

    if (ver == SNAP_VERSION2) {
        SnapHdrV2 h;
        memset(&h, 0, sizeof h);
        memcpy(h.magic, magic, 8);
        h.version = ver;
        h.hdr_bytes = hb;
        if (hb != sizeof h ||
            fread((char *)&h + 16, 1, sizeof h - 16, f) != sizeof h - 16) {
            fclose(f);
            return NULL;
        }
        int ok = rt_split && h.n_stages >= 2 && h.n_stages <= GPU_MAX_SLOTS &&
                 h.n_stages == rt->mdl->n_stages &&
                 h.fp == snap_fingerprint(rt) &&
                 h.kv_ktype == (rt->mdl->sg[0] ? rt->mdl->sg[0]->kv_ktype : 0) &&
                 h.kv_vtype == (rt->mdl->sg[0] ? rt->mdl->sg[0]->kv_vtype : 0) &&
                 h.n > 0 && h.n <= rt->n_ctx &&
                 h.n_vocab == m->hp.n_vocab && h.n_embd == m->hp.n_embd &&
                 h.n_layer == m->hp.n_layer &&
                 h.hist_bytes == (uint64_t)h.n * sizeof(int) &&
                 h.logits_bytes == (uint64_t)m->hp.n_vocab * 4;
        if (ok) {
            for (int i = 0; i < h.n_stages; i++) {
                size_t rec = 0, kv = 0;
                snap_split_sizes(rt, h.n, i, &rec, &kv);
                if (h.st[i].rec_bytes != rec || h.st[i].kv_bytes != kv ||
                    h.st[i].il0 != rt->mdl->stage_il0[i] ||
                    h.st[i].il1 != rt->mdl->stage_il1[i] ||
                    h.st[i].kv_ktype != h.kv_ktype ||
                    h.st[i].kv_vtype != h.kv_vtype) {
                    ok = 0;
                    break;
                }
            }
        }
        if (!ok) {
            if (getenv("KLLM_DBG_SNAP"))
                fprintf(stderr, "[snap] reject v2 n=%d stages=%d/%d fp=%llx/%llx\n",
                        h.n, h.n_stages, rt->mdl->n_stages,
                        (unsigned long long)h.fp,
                        (unsigned long long)snap_fingerprint(rt));
            fclose(f);
            return NULL;
        }
        RtSnap *s = calloc(1, sizeof *s);
        if (!s) { fclose(f); return NULL; }
        s->n = h.n;
        s->n_stages = h.n_stages;
        s->il0 = 0;
        s->fp = h.fp;
        s->kv_ktype = h.kv_ktype;
        s->kv_vtype = h.kv_vtype;
        s->logits_bytes = (size_t)h.logits_bytes;
        s->hist = malloc((size_t)s->n * sizeof(int));
        s->logits = malloc(s->logits_bytes);
        int alloc_ok = s->hist && s->logits;
        for (int i = 0; i < s->n_stages && alloc_ok; i++) {
            s->stage_il0[i] = rt->mdl->stage_il0[i];
            s->stage_il1[i] = rt->mdl->stage_il1[i];
            s->srec_bytes[i] = (size_t)h.st[i].rec_bytes;
            s->skv_bytes[i] = (size_t)h.st[i].kv_bytes;
            s->srec[i] = s->srec_bytes[i] ? malloc(s->srec_bytes[i]) : NULL;
            s->skv[i] = s->skv_bytes[i] ? malloc(s->skv_bytes[i]) : NULL;
            if ((s->srec_bytes[i] && !s->srec[i]) ||
                (s->skv_bytes[i] && !s->skv[i])) alloc_ok = 0;
        }
        if (!alloc_ok) { fclose(f); rt_snapshot_free(s); return NULL; }
        uint64_t sum = 0xcbf29ce484222325ull;
        int bad = snap_get(f, s->hist, (size_t)s->n * sizeof(int), &sum) ||
                  snap_get(f, s->logits, s->logits_bytes, &sum);
        for (int i = 0; i < s->n_stages && !bad; i++) {
            bad = snap_get(f, s->srec[i], s->srec_bytes[i], &sum) ||
                  snap_get(f, s->skv[i], s->skv_bytes[i], &sum);
        }
        fclose(f);
        if (bad || sum != h.payload_sum) {
            rt_snapshot_free(s);
            return NULL;
        }
        return s;
    }

    if (ver != SNAP_VERSION) { fclose(f); return NULL; }
    SnapHdr h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, magic, 8);
    h.version = ver;
    h.hdr_bytes = hb;
    if (hb != sizeof h ||
        fread((char *)&h + 16, 1, sizeof h - 16, f) != sizeof h - 16) {
        fclose(f);
        return NULL;
    }
    const QwGpu *w = rt->mdl->g;
    const int plan_il0 = w ? w->il0 : -1;
    const int plan_k = w ? w->kv_ktype : 0;
    const int plan_v = w ? w->kv_vtype : 0;
    size_t rec = 0, kv = 0, crec = 0, ckv = 0;
    int ok = !rt_split &&
             h.fp == snap_fingerprint(rt) &&
             h.il0 == plan_il0 &&
             h.kv_ktype == plan_k && h.kv_vtype == plan_v &&
             h.n > 0 && h.n <= rt->n_ctx &&
             h.n_vocab == m->hp.n_vocab && h.n_embd == m->hp.n_embd &&
             h.n_layer == m->hp.n_layer &&
             h.hist_bytes == (uint64_t)h.n * sizeof(int) &&
             h.logits_bytes == (uint64_t)m->hp.n_vocab * 4;
    if (ok) {
        snap_sizes(rt, h.n, &rec, &kv, &crec, &ckv);
        ok = h.rec_bytes == rec && h.kv_bytes == kv &&
             h.crec_bytes == crec && h.ckv_bytes == ckv;
    }
    if (!ok) {
        if (getenv("KLLM_DBG_SNAP"))
            fprintf(stderr, "[snap] reject n=%d il0=%d/%d kv=%d/%d fp=%llx/%llx "
                            "sizes %llu/%llu %llu/%llu %llu/%llu %llu/%llu\n",
                    h.n, h.il0, plan_il0, h.kv_ktype, plan_k,
                    (unsigned long long)h.fp, (unsigned long long)snap_fingerprint(rt),
                    (unsigned long long)h.rec_bytes, (unsigned long long)rec,
                    (unsigned long long)h.kv_bytes, (unsigned long long)kv,
                    (unsigned long long)h.crec_bytes, (unsigned long long)crec,
                    (unsigned long long)h.ckv_bytes, (unsigned long long)ckv);
        fclose(f);
        return NULL;
    }

    RtSnap *s = calloc(1, sizeof *s);
    if (!s) { fclose(f); return NULL; }
    s->n = h.n;
    s->il0 = h.il0;
    s->fp = h.fp;
    s->kv_ktype = h.kv_ktype;
    s->kv_vtype = h.kv_vtype;
    s->logits_bytes = (size_t)h.logits_bytes;
    s->rec_bytes = (size_t)h.rec_bytes;
    s->kv_bytes = (size_t)h.kv_bytes;
    s->crec_bytes = (size_t)h.crec_bytes;
    s->ckv_bytes = (size_t)h.ckv_bytes;
    s->hist = malloc((size_t)s->n * sizeof(int));
    s->logits = malloc(s->logits_bytes);
    s->rec = s->rec_bytes ? malloc(s->rec_bytes) : NULL;
    s->kv = s->kv_bytes ? malloc(s->kv_bytes) : NULL;
    s->crec = s->crec_bytes ? malloc(s->crec_bytes) : NULL;
    s->ckv = s->ckv_bytes ? malloc(s->ckv_bytes) : NULL;
    if (!s->hist || !s->logits || (s->rec_bytes && !s->rec) ||
        (s->kv_bytes && !s->kv) || (s->crec_bytes && !s->crec) ||
        (s->ckv_bytes && !s->ckv)) {
        fclose(f);
        rt_snapshot_free(s);
        return NULL;
    }
    uint64_t sum = 0xcbf29ce484222325ull;
    if (snap_get(f, s->hist, (size_t)s->n * sizeof(int), &sum) ||
        snap_get(f, s->logits, s->logits_bytes, &sum) ||
        snap_get(f, s->rec, s->rec_bytes, &sum) ||
        snap_get(f, s->kv, s->kv_bytes, &sum) ||
        snap_get(f, s->crec, s->crec_bytes, &sum) ||
        snap_get(f, s->ckv, s->ckv_bytes, &sum) ||
        sum != h.payload_sum) {
        fclose(f);
        rt_snapshot_free(s);
        return NULL;
    }
    fclose(f);
    return s;
}

RtSnap *rt_snapshot(Runtime *rt) {
    if (!rt || rt->pos <= 0) return NULL;
    if (rt_spec_settle(rt)) return NULL;
    if (rt->pos <= 0) return NULL;
    int is_split = rt->split && rt->mdl->n_stages > 1;
    // Phase 1 paged KV uses fixed page pools without a host-page snapshot
    // format; snapshots/prefix caches simply stay unavailable in this mode.
    if (!is_split && rt->gs && rt->gs->paged) return NULL;
    if (is_split) {
        for (int i = 0; i < rt->mdl->n_stages; i++)
            if (!rt->mdl->sg[i] || !rt->mdl->sg[i]->full_ready) return NULL;
    } else {
        if (rt->gs && !rt->mdl->g->full_ready) return NULL;
        if (!rt->gs && !rt->st) return NULL;
    }
    QwModel *m = &rt->mdl->m;
    QwGpu *w = rt->mdl->g;
    QwGpuState *gs = rt->gs;
    RtSnap *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = rt->pos;
    s->n_stages = is_split ? rt->mdl->n_stages : 0;
    // il0 == -1 marks a pure-CPU snapshot; GPU snapshots always have il0 >= 0,
    // so the two formats can never be restored into the wrong plan.
    s->il0 = is_split ? 0 : (w ? w->il0 : -1);
    s->fp = snap_fingerprint(rt);
    s->kv_ktype = w ? w->kv_ktype : 0;
    s->kv_vtype = w ? w->kv_vtype : 0;
    s->n_vocab = m->hp.n_vocab;
    s->n_embd = m->hp.n_embd;
    s->n_layer = m->hp.n_layer;
    s->n_ctx = rt->n_ctx;
    s->hist = malloc((size_t)s->n * sizeof(int));
    s->logits_bytes = (size_t)m->hp.n_vocab * 4;
    s->logits = malloc(s->logits_bytes);
    if (!s->hist || !s->logits) { rt_snapshot_free(s); return NULL; }
    memcpy(s->hist, rt->hist, (size_t)s->n * sizeof(int));

    if (is_split) {
        size_t sb, cb, pp[4];
        snap_layer_sizes(m, &sb, &cb);
        for (int i = 0; i < s->n_stages; i++) {
            s->stage_il0[i] = rt->mdl->stage_il0[i];
            s->stage_il1[i] = rt->mdl->stage_il1[i];
            snap_split_sizes(rt, s->n, i, &s->srec_bytes[i], &s->skv_bytes[i]);
            s->srec[i] = s->srec_bytes[i] ? malloc(s->srec_bytes[i]) : NULL;
            s->skv[i] = s->skv_bytes[i] ? malloc(s->skv_bytes[i]) : NULL;
            if ((s->srec_bytes[i] && !s->srec[i]) ||
                (s->skv_bytes[i] && !s->skv[i])) {
                rt_snapshot_free(s);
                return NULL;
            }
        }
        int bad = 0;
        for (int i = 0; i < s->n_stages && !bad; i++) {
            const QwGpu *g = rt->mdl->sg[i];
            QwGpuState *sg = rt->sgs[i];
            if (gpu_slot_select(sg->dev_slot)) { bad = 1; break; }
            unsigned char *p = s->srec[i];
            int a = rt->mdl->stage_il0[i], b = rt->mdl->stage_il1[i];
            for (int il = a; il < b && il < m->hp.n_layer && !bad; il++) {
                if (!m->layers[il].is_recr) continue;
                bad |= gpu_mem_d2h(p, (unsigned long long)(uintptr_t)sg->gdn_state[il], sb);
                p += sb;
                bad |= gpu_mem_d2h(p, sg->d_conv_state[il], cb);
                p += cb;
            }
            p = s->skv[i];
            for (int il = a; il < b && il < m->hp.n_layer && !bad; il++) {
                if (m->layers[il].is_recr) continue;
                snap_kv_layer_bytes(m, g, s->n, pp);
                unsigned long long src[4] = { sg->d_kcache[il], sg->d_vcache[il],
                                              sg->d_kscale[il], sg->d_vscale[il] };
                for (int k = 0; k < 4; k++) {
                    if (!pp[k]) continue;
                    bad |= gpu_mem_d2h(p, src[k], pp[k]);
                    p += pp[k];
                }
            }
        }
        QwGpuState *last = rt->sgs[s->n_stages - 1];
        if (!bad && gpu_slot_select(last->dev_slot) == 0)
            bad |= gpu_mem_d2h(s->logits, last->d_logits, s->logits_bytes);
        else
            bad = 1;
        if (bad) { rt_snapshot_free(s); return NULL; }
        return s;
    }

    size_t sb, cb; snap_layer_sizes(m, &sb, &cb);
    snap_sizes(rt, s->n, &s->rec_bytes, &s->kv_bytes, &s->crec_bytes, &s->ckv_bytes);
    size_t pp[4];
    s->rec = s->rec_bytes ? malloc(s->rec_bytes) : NULL;
    s->kv = s->kv_bytes ? malloc(s->kv_bytes) : NULL;
    s->crec = s->crec_bytes ? malloc(s->crec_bytes) : NULL;
    s->ckv = s->ckv_bytes ? malloc(s->ckv_bytes) : NULL;
    if ((s->rec_bytes && !s->rec) || (s->kv_bytes && !s->kv) ||
        (s->crec_bytes && !s->crec) || (s->ckv_bytes && !s->ckv)) {
        rt_snapshot_free(s);
        return NULL;
    }

    if (!gs) {
        memcpy(s->logits, rt->logits, s->logits_bytes);
        unsigned char *p = s->crec, *q = s->ckv;
        for (int il = 0; il < m->hp.n_layer; il++) {
            size_t cr, ck;
            qw_state_layer_bytes(m, il, s->n, &cr, &ck);
            qw_state_copy_out(rt->st, m, il, s->n, cr ? p : NULL, ck ? q : NULL);
            p += cr; q += ck;
        }
        return s;
    }

    if (gpu_slot_select(gs->dev_slot)) { rt_snapshot_free(s); return NULL; }
    int bad = 0;
    bad |= gpu_mem_d2h(s->logits, gs->d_logits, s->logits_bytes);
    unsigned char *p = s->rec;
    for (int il = w->il0; il < gs->n_layer && !bad; il++) {
        if (!m->layers[il].is_recr) continue;
        bad |= gpu_mem_d2h(p, (unsigned long long)(uintptr_t)gs->gdn_state[il], sb);
        p += sb;
        bad |= gpu_mem_d2h(p, gs->d_conv_state[il], cb);
        p += cb;
    }
    p = s->kv;
    for (int il = w->il0; il < gs->n_layer && !bad; il++) {
        if (m->layers[il].is_recr) continue;
        snap_kv_layer_bytes(m, w, s->n, pp);
        unsigned long long dst[4] = { gs->d_kcache[il], gs->d_vcache[il],
                                      gs->d_kscale[il], gs->d_vscale[il] };
        for (int k = 0; k < 4; k++) {
            if (!pp[k]) continue;
            bad |= gpu_mem_d2h(p, dst[k], pp[k]);
            p += pp[k];
        }
    }
    if (w->il0 > 0 && rt->st) {
        p = s->crec;
        unsigned char *q = s->ckv;
        for (int il = 0; il < w->il0 && il < m->hp.n_layer && !bad; il++) {
            size_t cr, ck;
            qw_state_layer_bytes(m, il, s->n, &cr, &ck);
            qw_state_copy_out(rt->st, m, il, s->n, cr ? p : NULL, ck ? q : NULL);
            p += cr; q += ck;
        }
    }
    if (bad) { rt_snapshot_free(s); return NULL; }
    return s;
}

int rt_restore(Runtime *rt, const RtSnap *s) {
    if (!rt || !s || s->n <= 0 || s->n > rt->n_ctx) return -1;
    int rt_split = rt->split && rt->mdl->n_stages > 1;
    int s_split = s->n_stages >= 2;
    if (rt_split != s_split) return -1;
    if (!rt_split && rt->gs && rt->gs->paged) return -1;
    if (!rt_split) {
        if (rt->gs && !rt->mdl->g->full_ready) return -1;
        if (!rt->gs && !rt->st) return -1;
    }
    QwModel *m = &rt->mdl->m;

    if (rt_split) {
        const int ns = rt->mdl->n_stages;
        QwGpu *w = rt->mdl->g;
        if (s->il0 != 0 || s->n_stages != ns) return -1;
        if (s->kv_ktype != (w ? w->kv_ktype : 0) ||
            s->kv_vtype != (w ? w->kv_vtype : 0)) return -1;
        if (s->fp != snap_fingerprint(rt)) return -1;
        if (!s->logits || s->logits_bytes != (size_t)m->hp.n_vocab * 4) return -1;
        size_t sb, cb, pp[4];
        snap_layer_sizes(m, &sb, &cb);
        for (int i = 0; i < ns; i++) {
            size_t rec = 0, kv = 0;
            snap_split_sizes(rt, s->n, i, &rec, &kv);
            if (s->srec_bytes[i] != rec || s->skv_bytes[i] != kv ||
                (rec && !s->srec[i]) || (kv && !s->skv[i])) return -1;
        }
        rt_spec_discard(rt);
        int bad = 0;
        for (int i = 0; i < ns && !bad; i++) {
            const QwGpu *g = rt->mdl->sg[i];
            QwGpuState *sg = rt->sgs[i];
            if (gpu_slot_select(sg->dev_slot)) { bad = 1; break; }
            const unsigned char *p = s->srec[i];
            int a = rt->mdl->stage_il0[i], b = rt->mdl->stage_il1[i];
            for (int il = a; il < b && il < m->hp.n_layer && !bad; il++) {
                if (!m->layers[il].is_recr) continue;
                bad |= gpu_mem_h2d((unsigned long long)(uintptr_t)sg->gdn_state[il], p, sb);
                p += sb;
                bad |= gpu_mem_h2d(sg->d_conv_state[il], p, cb);
                p += cb;
            }
            p = s->skv[i];
            for (int il = a; il < b && il < m->hp.n_layer && !bad; il++) {
                if (m->layers[il].is_recr) continue;
                snap_kv_layer_bytes(m, g, s->n, pp);
                unsigned long long dst[4] = { sg->d_kcache[il], sg->d_vcache[il],
                                              sg->d_kscale[il], sg->d_vscale[il] };
                for (int k = 0; k < 4; k++) {
                    if (!pp[k]) continue;
                    bad |= gpu_mem_h2d(dst[k], p, pp[k]);
                    p += pp[k];
                }
            }
        }
        if (bad) return -1;
        QwGpuState *last = rt->sgs[ns - 1];
        if (gpu_slot_select(last->dev_slot) ||
            gpu_mem_h2d(last->d_logits, s->logits, s->logits_bytes)) return -1;
        memcpy(rt->logits, s->logits, s->logits_bytes);
        if (rt->mdl->sg[0]) gpu_slot_select(rt->mdl->sg[0]->dev_slot);
        rt->pos = rt->n_hist = s->n;
        memcpy(rt->hist, s->hist, (size_t)s->n * sizeof(int));
        if (rt->spec_learned > rt->n_hist) rt->spec_learned = rt->n_hist;
        rt->spec_ready = 1;
        return 0;
    }

    QwGpu *w = rt->mdl->g;
    QwGpuState *gs = rt->gs;
    const int plan_il0 = w ? w->il0 : -1;
    if (s->il0 != plan_il0) return -1;
    if (s->kv_ktype != (w ? w->kv_ktype : 0) ||
        s->kv_vtype != (w ? w->kv_vtype : 0)) return -1;
    if (s->fp != snap_fingerprint(rt)) return -1;
    if (!s->logits || s->logits_bytes != (size_t)m->hp.n_vocab * 4) return -1;
    rt_spec_discard(rt);
    if (!gs) {
        memcpy(rt->logits, s->logits, s->logits_bytes);
        const unsigned char *p = s->crec;
        const unsigned char *q = s->ckv;
        for (int il = 0; il < m->hp.n_layer; il++) {
            size_t cr, ck;
            qw_state_layer_bytes(m, il, s->n, &cr, &ck);
            qw_state_copy_in(rt->st, m, il, s->n, cr ? p : NULL, ck ? q : NULL);
            p += cr; q += ck;
        }
        rt->pos = rt->n_hist = s->n;
        memcpy(rt->hist, s->hist, (size_t)s->n * sizeof(int));
        if (rt->spec_learned > rt->n_hist) rt->spec_learned = rt->n_hist;
        rt->spec_ready = 1;
        return 0;
    }
    // The restore can run before any forward on this thread (first request
    // after a restart, snapshot loaded from disk), so bind the device here.
    if (gpu_slot_select(gs->dev_slot)) return -1;
    size_t sb, cb; snap_layer_sizes(m, &sb, &cb);
    int bad = 0;
    bad |= gpu_mem_h2d(gs->d_logits, s->logits, s->logits_bytes);
    // Sampling reads the host mirror, not the device buffer; restore both or
    // the first token after a snapshot comes from the previous reply.
    memcpy(rt->logits, s->logits, s->logits_bytes);
    const unsigned char *p = s->rec;
    for (int il = w->il0; il < gs->n_layer && !bad; il++) {
        if (!m->layers[il].is_recr) continue;
        bad |= gpu_mem_h2d((unsigned long long)(uintptr_t)gs->gdn_state[il], p, sb);
        p += sb;
        bad |= gpu_mem_h2d(gs->d_conv_state[il], p, cb);
        p += cb;
    }
    p = s->kv;
    size_t pp[4];
    for (int il = w->il0; il < gs->n_layer && !bad; il++) {
        if (m->layers[il].is_recr) continue;
        snap_kv_layer_bytes(m, w, s->n, pp);
        unsigned long long dst[4] = { gs->d_kcache[il], gs->d_vcache[il],
                                      gs->d_kscale[il], gs->d_vscale[il] };
        for (int k = 0; k < 4; k++) {
            if (!pp[k]) continue;
            bad |= gpu_mem_h2d(dst[k], p, pp[k]);
            p += pp[k];
        }
    }
    if (w->il0 > 0 && rt->st) {
        p = s->crec;
        const unsigned char *q = s->ckv;
        for (int il = 0; il < w->il0 && il < m->hp.n_layer && !bad; il++) {
            size_t cr, ck;
            qw_state_layer_bytes(m, il, s->n, &cr, &ck);
            qw_state_copy_in(rt->st, m, il, s->n, cr ? p : NULL, ck ? q : NULL);
            p += cr; q += ck;
        }
    }
    if (bad) return -1;
    rt->pos = rt->n_hist = s->n;
    memcpy(rt->hist, s->hist, (size_t)s->n * sizeof(int));
    if (rt->spec_learned > rt->n_hist) rt->spec_learned = rt->n_hist;
    rt->spec_ready = 1;
    return 0;
}

// ---- GPU-resident prefix snapshots (D2D in VRAM) ---------------------------
// Complementary to RtSnap above: keeps the snapshot buffers in VRAM on the
// session's device slot so repeated-prefix restores pay device memory bandwidth
// (cuMemcpyDtoD) instead of PCIe H2D. Limited to single-GPU full-offload
// (il0 == 0) non-paged sessions; callers fall back to rt_snapshot() elsewhere.
struct RtGpuSnap {
    int n;
    int dev_slot;
    int kv_ktype, kv_vtype;
    uint64_t fp;
    int *hist;
    float *logits;
    size_t logits_bytes;
    unsigned long long d_rec, d_kv, d_logits;
    size_t rec_bytes, kv_bytes;
};

void rt_gpu_snap_free(RtGpuSnap *s) {
    if (!s) return;
    free(s->hist);
    free(s->logits);
    if (gpu_slot_select(s->dev_slot) == 0) {
        if (s->d_rec) gpu_mem_free(s->d_rec);
        if (s->d_kv) gpu_mem_free(s->d_kv);
        if (s->d_logits) gpu_mem_free(s->d_logits);
    }
    free(s);
}

int rt_gpu_snap_len(const RtGpuSnap *s) { return s ? s->n : 0; }

size_t rt_gpu_snap_bytes(const RtGpuSnap *s) {
    if (!s) return 0;
    return s->rec_bytes + s->kv_bytes + s->logits_bytes;
}

int rt_gpu_snap_match(const RtGpuSnap *s, const int *ids, int n) {
    if (!s || !ids || s->n <= 0 || s->n > n) return 0;
    return memcmp(s->hist, ids, (size_t)s->n * sizeof(int)) == 0 ? s->n : 0;
}

RtGpuSnap *rt_gpu_snap_create(Runtime *rt) {
    if (!rt || rt->pos <= 0) return NULL;
    if (rt_spec_settle(rt) || rt->pos <= 0) return NULL;
    if (rt->split && rt->mdl->n_stages > 1) return NULL;
    QwGpu *w = rt->mdl->g;
    QwGpuState *gs = rt->gs;
    if (!w || !gs || !w->full_ready || w->il0 != 0 || gs->paged) return NULL;
    if (gpu_slot_select(gs->dev_slot)) return NULL;

    QwModel *m = &rt->mdl->m;
    const int n = rt->pos;
    const int nl = m->hp.n_layer;
    size_t sb, cb;
    snap_layer_sizes(m, &sb, &cb);
    size_t pp[4], rec_bytes = 0, kv_bytes = 0;
    for (int il = 0; il < nl && il < gs->n_layer; il++) {
        if (m->layers[il].is_recr) rec_bytes += sb + cb;
        else kv_bytes += snap_kv_layer_bytes(m, w, n, pp);
    }

    RtGpuSnap *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = n;
    s->dev_slot = gs->dev_slot;
    s->kv_ktype = w->kv_ktype;
    s->kv_vtype = w->kv_vtype;
    s->fp = snap_fingerprint(rt);
    s->logits_bytes = (size_t)m->hp.n_vocab * 4;
    s->rec_bytes = rec_bytes;
    s->kv_bytes = kv_bytes;
    s->hist = malloc((size_t)n * sizeof(int));
    s->logits = malloc(s->logits_bytes);
    int ok = s->hist && s->logits;
    if (ok && rec_bytes) ok = gpu_mem_alloc(rec_bytes, &s->d_rec) == 0;
    if (ok && kv_bytes) ok = gpu_mem_alloc(kv_bytes, &s->d_kv) == 0;
    if (ok) ok = gpu_mem_alloc(s->logits_bytes, &s->d_logits) == 0;
    if (!ok) { rt_gpu_snap_free(s); return NULL; }

    int bad = 0;
    unsigned long long p = s->d_rec;
    for (int il = 0; il < nl && il < gs->n_layer && !bad; il++) {
        if (!m->layers[il].is_recr) continue;
        bad |= gpu_mem_copy(p, (unsigned long long)(uintptr_t)gs->gdn_state[il], sb);
        p += sb;
        bad |= gpu_mem_copy(p, gs->d_conv_state[il], cb);
        p += cb;
    }
    p = s->d_kv;
    for (int il = 0; il < nl && il < gs->n_layer && !bad; il++) {
        if (m->layers[il].is_recr) continue;
        snap_kv_layer_bytes(m, w, n, pp);
        unsigned long long src[4] = { gs->d_kcache[il], gs->d_vcache[il],
                                      gs->d_kscale[il], gs->d_vscale[il] };
        for (int k = 0; k < 4; k++) {
            if (!pp[k]) continue;
            bad |= gpu_mem_copy(p, src[k], pp[k]);
            p += pp[k];
        }
    }
    if (!bad) bad = gpu_mem_copy(s->d_logits, gs->d_logits, s->logits_bytes);
    if (!bad) {
        memcpy(s->hist, rt->hist, (size_t)n * sizeof(int));
        // One D2H to cache the host logits mirror; restore copies it in RAM.
        bad = gpu_mem_d2h(s->logits, gs->d_logits, s->logits_bytes);
    }
    if (bad) { rt_gpu_snap_free(s); return NULL; }
    return s;
}

int rt_gpu_snap_restore(Runtime *rt, const RtGpuSnap *s) {
    if (!rt || !s || s->n <= 0 || s->n > rt->n_ctx) return -1;
    if (rt->split && rt->mdl->n_stages > 1) return -1;
    QwGpu *w = rt->mdl->g;
    QwGpuState *gs = rt->gs;
    if (!w || !gs || !w->full_ready || w->il0 != 0 || gs->paged) return -1;
    if (s->dev_slot != gs->dev_slot) return -1;
    if (s->kv_ktype != w->kv_ktype || s->kv_vtype != w->kv_vtype) return -1;
    if (!s->hist || !s->logits || !s->d_logits) return -1;
    if (s->rec_bytes && !s->d_rec) return -1;
    if (s->kv_bytes && !s->d_kv) return -1;
    if (s->fp != snap_fingerprint(rt)) return -1;
    QwModel *m = &rt->mdl->m;
    if (s->logits_bytes != (size_t)m->hp.n_vocab * 4) return -1;
    if (gpu_slot_select(gs->dev_slot)) return -1;

    rt_spec_discard(rt);
    size_t sb, cb;
    snap_layer_sizes(m, &sb, &cb);
    const int nl = m->hp.n_layer;
    int bad = 0;
    unsigned long long p = s->d_rec;
    for (int il = 0; il < nl && il < gs->n_layer && !bad; il++) {
        if (!m->layers[il].is_recr) continue;
        bad |= gpu_mem_copy((unsigned long long)(uintptr_t)gs->gdn_state[il], p, sb);
        p += sb;
        bad |= gpu_mem_copy(gs->d_conv_state[il], p, cb);
        p += cb;
    }
    p = s->d_kv;
    size_t pp[4];
    for (int il = 0; il < nl && il < gs->n_layer && !bad; il++) {
        if (m->layers[il].is_recr) continue;
        snap_kv_layer_bytes(m, w, s->n, pp);
        unsigned long long dst[4] = { gs->d_kcache[il], gs->d_vcache[il],
                                      gs->d_kscale[il], gs->d_vscale[il] };
        for (int k = 0; k < 4; k++) {
            if (!pp[k]) continue;
            bad |= gpu_mem_copy(dst[k], p, pp[k]);
            p += pp[k];
        }
    }
    if (!bad) bad = gpu_mem_copy(gs->d_logits, s->d_logits, s->logits_bytes);
    if (bad) return -1;

    memcpy(rt->logits, s->logits, s->logits_bytes);
    rt->pos = rt->n_hist = s->n;
    memcpy(rt->hist, s->hist, (size_t)s->n * sizeof(int));
    if (rt->spec_learned > rt->n_hist) rt->spec_learned = rt->n_hist;
    rt->spec_ready = 1;
    return 0;
}

