// engine_server.c — a session-aware router in front of a pool of engine workers.
#include "engine_server.h"
#include "engine_client.h"
#include "engine_proc.h"
#include "engine_rpc.h"
#include "gpu.h"
#include "gpu_pool.h"

#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

typedef struct {
    pthread_mutex_t mu;      // serializes use of this worker's connection
    EngineProc     *proc;
    int             n_sessions;
    uint32_t        next_wid;  // request id on the worker connection
    // Placement booked in the server's GpuPool (see place_worker).
    int             n_devices;
    int             devices[GPU_MAX_SLOTS];
    long long       device_mb[GPU_MAX_SLOTS];
    int             leased;
    char            owner[64];
} WSlot;

// Parsed layer-split group from EngineServerConfig.group_devices.
typedef struct {
    int n_ranks;
    int rank_dev[GPU_MAX_SLOTS];
} GpuGroup;

typedef struct ClientCtx {
    EngineServer *srv;
    int           fd;
} ClientCtx;

struct EngineServer {
    EngineServerConfig cfg;
    char  *sock_copy;
    WSlot *slots;
    GpuPool *pool;           // per-card lease ledger (NULL on CPU-only hosts)

    pthread_mutex_t mu;      // pool counters, client fd list, stopping
    pthread_cond_t  cv;
    pthread_t       accept_thr;
    int             listen_fd;
    int             stopping;

    int      active_clients;
    int      active_sessions;
    int      peak_sessions;
    unsigned used_mask;
    unsigned long requests;

    int *client_fds;
    int  n_client_fds, cap_client_fds;
};

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}

static int send_error(int fd, uint32_t req, const char *msg) {
    const char *text = msg && *msg ? msg : "engine_server error";
    return erpc_write_frame(fd, ERPC_ERROR, ERPC_F_REPLY | ERPC_F_ERROR, req,
                            text, (uint32_t)strlen(text), NULL, 0);
}

static int denied_type(uint16_t type) {
    switch (type) {
    case ERPC_LOAD: case ERPC_FREE:
    case ERPC_SESSION_NEW: case ERPC_SESSION_USE: case ERPC_SESSION_FREE:
    case ERPC_SNAP_SAVE: case ERPC_SNAP_LOAD:
    case ERPC_CANCEL:
        return 1;
    default:
        return 0;
    }
}

// Reserve a session slot on the least loaded worker. The reservation is
// released by release_slot(); sessions themselves live until the client goes.
static WSlot *acquire_slot(EngineServer *s) {
    pthread_mutex_lock(&s->mu);
    int idx = -1;
    while (!s->stopping) {
        int best = -1;
        for (int i = 0; i < s->cfg.n_workers; i++) {
            if (s->slots[i].n_sessions >= s->cfg.max_sessions_per_worker) continue;
            if (best < 0 || s->slots[i].n_sessions < s->slots[best].n_sessions)
                best = i;
        }
        if (best >= 0) {
            s->slots[best].n_sessions++;
            s->active_sessions++;
            if (s->active_sessions > s->peak_sessions)
                s->peak_sessions = s->active_sessions;
            s->used_mask |= 1u << best;
            idx = best;
            break;
        }
        pthread_cond_wait(&s->cv, &s->mu);
    }
    pthread_mutex_unlock(&s->mu);
    return idx < 0 ? NULL : &s->slots[idx];
}

static void release_slot(EngineServer *s, WSlot *slot) {
    pthread_mutex_lock(&s->mu);
    slot->n_sessions--;
    s->active_sessions--;
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
}

static void register_client(EngineServer *s, int fd) {
    pthread_mutex_lock(&s->mu);
    if (s->n_client_fds == s->cap_client_fds) {
        int ncap = s->cap_client_fds ? s->cap_client_fds * 2 : 8;
        int *nf = realloc(s->client_fds, (size_t)ncap * sizeof *nf);
        if (nf) {
            s->client_fds = nf;
            s->cap_client_fds = ncap;
        }
    }
    if (s->n_client_fds < s->cap_client_fds)
        s->client_fds[s->n_client_fds++] = fd;
    s->active_clients++;
    pthread_mutex_unlock(&s->mu);
}

static void unregister_client(EngineServer *s, int fd) {
    pthread_mutex_lock(&s->mu);
    for (int i = 0; i < s->n_client_fds; i++) {
        if (s->client_fds[i] == fd) {
            s->client_fds[i] = s->client_fds[--s->n_client_fds];
            break;
        }
    }
    s->active_clients--;
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
}

// Relay one worker reply stream to the client. The worker request id is
// `wid`; `client_req` is the id restored on frames sent back to the client.
// While the worker marks the stream with ERPC_F_MORE the client may send
// CANCEL (addressed to client_req); it is forwarded with `wid`. Once the
// terminal frame arrives the function returns.
static int relay_stream(EngineServer *s, WSlot *slot, int cfd,
                        uint32_t client_req, uint32_t wid,
                        char *err, size_t errcap) {
    int wfd = engine_client_fd(slot->proc->client);
    int streaming = 0;
    int client_dead = 0;
    for (;;) {
        struct pollfd pf[2] = {
            { .fd = wfd, .events = POLLIN },
            { .fd = cfd, .events = POLLIN },
        };
        int nfds = client_dead ? 1 : 2;
        int pr = poll(pf, (nfds_t)nfds, -1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            set_err(err, errcap, "engine_server: poll failed");
            return -1;
        }
        if (!client_dead && streaming && (pf[1].revents & POLLIN)) {
            ErpcHeader ch;
            void *cb = NULL;
            int cr = erpc_read_frame(cfd, &ch, &cb, err, errcap);
            if (cr <= 0) {
                // The client vanished mid-stream: stop the worker instead of
                // burning tokens nobody will read, but drain its terminal
                // frame before releasing the worker connection.
                client_dead = 1;
                erpc_write_frame(wfd, ERPC_CANCEL, 0, wid, NULL, 0, NULL, 0);
            } else {
                free(cb);
                if (ch.type == ERPC_CANCEL && ch.request_id == client_req) {
                    if (erpc_write_frame(wfd, ERPC_CANCEL, 0, wid, NULL, 0,
                                         err, errcap))
                        return -1;
                } else {
                    erpc_write_frame(wfd, ERPC_CANCEL, 0, wid, NULL, 0,
                                     NULL, 0);
                    set_err(err, errcap,
                            "engine_server: unexpected frame during a stream");
                    return -1;
                }
            }
        }
        if (!client_dead && streaming && (pf[1].revents & (POLLHUP | POLLERR))) {
            client_dead = 1;
            erpc_write_frame(wfd, ERPC_CANCEL, 0, wid, NULL, 0, NULL, 0);
        }
        if (pf[0].revents & (POLLIN | POLLHUP | POLLERR)) {
            ErpcHeader h;
            void *body = NULL;
            int rr = erpc_read_frame(wfd, &h, &body, err, errcap);
            if (rr <= 0) {
                if (rr == 0)
                    set_err(err, errcap,
                            "engine_server: worker closed the connection");
                return -1;
            }
            if (h.request_id != wid) {
                free(body);
                set_err(err, errcap, "engine_server: worker reply id mismatch");
                return -1;
            }
            streaming = (h.flags & ERPC_F_MORE) != 0;
            if (!client_dead) {
                uint32_t flags = (h.flags & (ERPC_F_REPLY | ERPC_F_MORE |
                                             ERPC_F_ERROR)) | ERPC_F_REPLY;
                if (erpc_write_frame(cfd, h.type, flags, client_req,
                                     body, h.payload_len, err, errcap)) {
                    free(body);
                    client_dead = 1;
                    if (streaming)
                        erpc_write_frame(wfd, ERPC_CANCEL, 0, wid, NULL, 0,
                                         NULL, 0);
                    continue;
                }
            }
            free(body);
            if (!streaming) {
                pthread_mutex_lock(&s->mu);
                s->requests++;
                pthread_mutex_unlock(&s->mu);
                return client_dead ? -1 : 0;
            }
        } else if (pf[0].revents & (POLLHUP | POLLERR)) {
            set_err(err, errcap, "engine_server: worker connection lost");
            return -1;
        }
    }
}

// Forward one client request to the worker that owns `sid` and relay the reply.
static int route_request(EngineServer *s, WSlot *slot, int sid, int cfd,
                         const ErpcHeader *h, const void *body,
                         char *err, size_t errcap) {
    int rc = 0;
    pthread_mutex_lock(&slot->mu);
    int pos = 0, nctx = 0;
    if (engine_client_session_use(slot->proc->client, sid, &pos, &nctx,
                                  err, errcap)) {
        char msg[320];
        snprintf(msg, sizeof msg, "engine_server: session unavailable: %s", err);
        send_error(cfd, h->request_id, msg);
        pthread_mutex_unlock(&slot->mu);
        return 0;
    }
    uint32_t wid = ++slot->next_wid;
    if (wid == 0) wid = ++slot->next_wid;
    int wfd = engine_client_fd(slot->proc->client);
    // The worker echoes the id it was given; the client's id is restored while
    // relaying, so ids never collide across clients sharing a worker.
    if (erpc_write_frame(wfd, h->type, 0, wid, body, h->payload_len,
                         err, errcap)) {
        pthread_mutex_unlock(&slot->mu);
        return -1;
    }
    (void)pos; (void)nctx;
    rc = relay_stream(s, slot, cfd, h->request_id, wid, err, errcap);
    pthread_mutex_unlock(&slot->mu);
    return rc;
}

static void *client_thread(void *arg) {
    ClientCtx *cc = arg;
    EngineServer *s = cc->srv;
    char err[512];
    WSlot *slot = acquire_slot(s);
    int sid = 0;
    int have_sid = 0;
    if (slot) {
        pthread_mutex_lock(&slot->mu);
        int rc = engine_client_session_new(slot->proc->client, 0, s->cfg.seed,
                                           &sid, NULL, err, sizeof err);
        pthread_mutex_unlock(&slot->mu);
        if (rc == 0) {
            have_sid = 1;
        } else {
            send_error(cc->fd, 0, "engine_server: cannot create a session");
            release_slot(s, slot);
            slot = NULL;
        }
    } else {
        send_error(cc->fd, 0, "engine_server: shutting down");
    }

    while (slot) {
        ErpcHeader h;
        void *body = NULL;
        int rr = erpc_read_frame(cc->fd, &h, &body, err, sizeof err);
        if (rr <= 0) break;
        if (h.type == ERPC_PING) {
            free(body);
            erpc_write_frame(cc->fd, ERPC_OK, ERPC_F_REPLY, h.request_id,
                             NULL, 0, NULL, 0);
            continue;
        }
        if (denied_type(h.type)) {
            free(body);
            send_error(cc->fd, h.request_id,
                       "engine_server: command is managed by the server");
            continue;
        }
        int rc = route_request(s, slot, sid, cc->fd, &h, body, err, sizeof err);
        free(body);
        if (rc) break;
    }

    if (slot) {
        if (have_sid) {
            pthread_mutex_lock(&slot->mu);
            engine_client_session_free(slot->proc->client, sid, err, sizeof err);
            pthread_mutex_unlock(&slot->mu);
        }
        release_slot(s, slot);
    }
    unregister_client(s, cc->fd);
    close(cc->fd);
    free(cc);
    return NULL;
}

static void *accept_thread(void *arg) {
    EngineServer *s = arg;
    for (;;) {
        int fd = accept(s->listen_fd, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        ClientCtx *cc = calloc(1, sizeof *cc);
        if (!cc) { close(fd); continue; }
        cc->srv = s;
        cc->fd = fd;
        register_client(s, fd);
        pthread_t th;
        if (pthread_create(&th, NULL, client_thread, cc)) {
            unregister_client(s, fd);
            close(fd);
            free(cc);
            continue;
        }
        pthread_detach(th);
    }
    return NULL;
}

// Parse "0,1,..." into a layer-split group. Repeated indices are allowed
// (virtual slots on one card), matching KLLM_DEVICES; at least two slots are
// required because a split needs two stages.
static int parse_group_devices(const char *text, GpuGroup *g,
                               char *err, size_t cap) {
    memset(g, 0, sizeof *g);
    if (!text || !*text) return 0;
    const char *p = text;
    for (;;) {
        if (*p < '0' || *p > '9') {
            if (err && cap)
                snprintf(err, cap, "group_devices must be a comma-separated list of device indices");
            return -1;
        }
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p || v < 0 || v > 1000) {
            if (err && cap) snprintf(err, cap, "group_devices has an invalid device index");
            return -1;
        }
        if (g->n_ranks >= GPU_MAX_SLOTS) {
            if (err && cap)
                snprintf(err, cap, "group_devices has more than %d ranks", GPU_MAX_SLOTS);
            return -1;
        }
        g->rank_dev[g->n_ranks++] = (int)v;
        if (*end == ',') { p = end + 1; continue; }
        if (*end == 0) break;
        if (err && cap) snprintf(err, cap, "group_devices has an invalid separator");
        return -1;
    }
    if (g->n_ranks < 2) {
        if (err && cap)
            snprintf(err, cap, "group_devices needs at least two device slots");
        return -1;
    }
    return 0;
}

static void format_group_devices(const GpuGroup *g, char *out, size_t cap) {
    size_t off = 0;
    if (cap) out[0] = 0;
    for (int i = 0; i < g->n_ranks && off < cap; i++) {
        int n = snprintf(out + off, cap - off, "%s%d", i ? "," : "", g->rank_dev[i]);
        if (n < 0) break;
        off += (size_t)n;
        if (off >= cap) break;
    }
}

// Reserve placement for worker `i` from the server's pool. A group worker
// leases its whole device list atomically (gang placement): repeated indices
// are virtual slots on one card, so their requirements are booked together
// there. A plain replica leases one device best-fit and may share a card with
// another replica while the per-card budget allows it. With no booking
// requested (worker_vram_mb == 0) plain replicas keep the legacy round-robin
// pinning and are still recorded for diagnostics.
static int place_worker(EngineServer *s, int i, const GpuGroup *grp,
                        char *err, size_t cap) {
    WSlot *slot = &s->slots[i];
    if (!s->pool || gpu_pool_count(s->pool) <= 0) return 0;
    snprintf(slot->owner, sizeof slot->owner, "engine:%ld:w%d", (long)getpid(), i);
    if (grp && grp->n_ranks > 0) {
        int uniq[GPU_MAX_SLOTS], mult[GPU_MAX_SLOTS], nu = 0;
        for (int r = 0; r < grp->n_ranks; r++) {
            int d = grp->rank_dev[r], k = -1;
            for (int j = 0; j < nu; j++)
                if (uniq[j] == d) { k = j; break; }
            if (k < 0) { uniq[nu] = d; mult[nu] = 1; nu++; }
            else mult[k]++;
        }
        long long need[GPU_MAX_SLOTS];
        for (int j = 0; j < nu; j++) need[j] = s->cfg.worker_vram_mb * mult[j];
        if (gpu_pool_lease_on(s->pool, slot->owner, uniq, need, nu, NULL,
                              err, cap))
            return -1;
        slot->leased = 1;
        slot->n_devices = grp->n_ranks;
        for (int r = 0; r < grp->n_ranks; r++) {
            slot->devices[r] = grp->rank_dev[r];
            slot->device_mb[r] = s->cfg.worker_vram_mb;
        }
        return 0;
    }
    if (s->cfg.worker_vram_mb > 0) {
        long long need[1] = { s->cfg.worker_vram_mb };
        GpuPoolRank rank;
        if (gpu_pool_lease(s->pool, slot->owner, need, 1, &rank, err, cap))
            return -1;
        slot->leased = 1;
        slot->n_devices = 1;
        slot->devices[0] = rank.index;
        slot->device_mb[0] = rank.mb;
        return 0;
    }
    slot->n_devices = 1;
    slot->devices[0] = i % gpu_pool_count(s->pool);
    slot->device_mb[0] = 0;
    return 0;
}

static void server_drop_gpu(EngineServer *s) {
    if (s->pool) {
        for (int i = 0; i < s->cfg.n_workers; i++)
            if (s->slots[i].leased)
                gpu_pool_release(s->pool, s->slots[i].owner);
        gpu_pool_destroy(s->pool);
        s->pool = NULL;
    }
}

EngineServer *engine_server_start(const EngineServerConfig *cfg,
                                  char *err, size_t errcap) {
    if (err && errcap) err[0] = 0;
    if (!cfg || !cfg->socket_path || !*cfg->socket_path ||
        !cfg->model_path || !*cfg->model_path ||
        !cfg->worker_exe || !*cfg->worker_exe) {
        set_err(err, errcap, "engine_server: config needs socket, model and worker");
        return NULL;
    }
    if (cfg->worker_vram_mb < 0) {
        set_err(err, errcap, "engine_server: worker_vram_mb must not be negative");
        return NULL;
    }
    GpuGroup grp;
    char gerr[160];
    if (parse_group_devices(cfg->group_devices, &grp, gerr, sizeof gerr)) {
        if (err && errcap) snprintf(err, errcap, "engine_server: %s", gerr);
        return NULL;
    }
    char group_arg[64];
    format_group_devices(&grp, group_arg, sizeof group_arg);
    signal(SIGPIPE, SIG_IGN);

    EngineServer *s = calloc(1, sizeof *s);
    if (!s) { set_err(err, errcap, "engine_server: out of memory"); return NULL; }
    s->cfg = *cfg;
    if (s->cfg.n_workers <= 0) s->cfg.n_workers = 1;
    if (s->cfg.n_workers > 64) s->cfg.n_workers = 64;
    if (s->cfg.max_sessions_per_worker <= 0)
        s->cfg.max_sessions_per_worker = 8;
    if (s->cfg.ready_timeout_ms <= 0) s->cfg.ready_timeout_ms = 20000;
    s->sock_copy = strdup(cfg->socket_path);
    s->listen_fd = -1;
    s->slots = calloc((size_t)s->cfg.n_workers, sizeof *s->slots);
    if (!s->sock_copy || !s->slots) {
        set_err(err, errcap, "engine_server: out of memory");
        goto fail;
    }
    pthread_mutex_init(&s->mu, NULL);
    pthread_cond_init(&s->cv, NULL);
    for (int i = 0; i < s->cfg.n_workers; i++)
        pthread_mutex_init(&s->slots[i].mu, NULL);

    // Bind the socket before the expensive model loads so a startup failure is
    // cheap, and so clients cannot connect before at least one worker is up.
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    if (strlen(cfg->socket_path) >= sizeof sa.sun_path) {
        set_err(err, errcap, "engine_server: socket path too long");
        goto fail;
    }
    snprintf(sa.sun_path, sizeof sa.sun_path, "%s", cfg->socket_path);
    unlink(cfg->socket_path);
    s->listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s->listen_fd < 0 ||
        bind(s->listen_fd, (struct sockaddr *)&sa, sizeof sa) ||
        listen(s->listen_fd, 64)) {
        if (err && errcap)
            snprintf(err, errcap, "engine_server: bind %s: %s",
                     cfg->socket_path, strerror(errno));
        goto fail;
    }
    chmod(cfg->socket_path, 0600);

    // GPU placement goes through the per-card lease ledger. The ledger lives
    // in this supervisor process; each worker still validates real free VRAM
    // on load and fails cleanly if the ledger and the driver disagree.
    if (s->cfg.spread_devices || grp.n_ranks > 0) {
        s->pool = gpu_pool_new();
        if (!s->pool) {
            set_err(err, errcap, "engine_server: out of memory");
            goto fail;
        }
        long long headroom = s->cfg.gpu_headroom_mb > 0
                           ? s->cfg.gpu_headroom_mb : 512;
        char serr[256];
        serr[0] = 0;
        if (gpu_pool_scan(s->pool, headroom, serr, sizeof serr) < 0) {
            if (grp.n_ranks > 0) {
                if (err && errcap)
                    snprintf(err, errcap,
                             "engine_server: group_devices require CUDA devices: %s",
                             serr);
                goto fail;
            }
            // Plain replicas keep the historical CPU fallback when no card is
            // usable (CI runners, CPU-only hosts).
            gpu_pool_destroy(s->pool);
            s->pool = NULL;
        }
    }

    for (int i = 0; i < s->cfg.n_workers; i++) {
        char werr[512];
        werr[0] = 0;
        WSlot *slot = &s->slots[i];
        if (place_worker(s, i, grp.n_ranks > 0 ? &grp : NULL, werr, sizeof werr)) {
            if (err && errcap)
                snprintf(err, errcap, "engine_server: worker %d lease: %s", i, werr);
            goto fail;
        }
        int device = -1;
        const char *devices_arg = NULL, *split_arg = NULL;
        if (grp.n_ranks > 0) {
            devices_arg = group_arg;
            split_arg = cfg->group_split;
        } else if (slot->n_devices > 0) {
            device = slot->devices[0];
        }
        EngineProc *p = engine_proc_spawn_cfg(cfg->worker_exe, device,
                                              devices_arg, split_arg,
                                              s->cfg.ready_timeout_ms,
                                              werr, sizeof werr);
        if (!p) {
            if (err && errcap)
                snprintf(err, errcap, "engine_server: worker %d: %s", i, werr);
            goto fail;
        }
        slot->proc = p;
        EcLoaded info;
        if (engine_client_load(p->client, cfg->model_path, s->cfg.n_ctx,
                               s->cfg.seed, &info, werr, sizeof werr)) {
            if (err && errcap)
                snprintf(err, errcap, "engine_server: worker %d load: %s", i, werr);
            goto fail;
        }
    }

    if (pthread_create(&s->accept_thr, NULL, accept_thread, s)) {
        set_err(err, errcap, "engine_server: cannot start the accept thread");
        goto fail;
    }
    return s;

fail:
    if (s->listen_fd >= 0) close(s->listen_fd);
    unlink(cfg->socket_path);
    for (int i = 0; i < s->cfg.n_workers; i++) {
        if (s->slots[i].proc) {
            engine_proc_stop(s->slots[i].proc, 1000);
            engine_proc_free(s->slots[i].proc);
        }
    }
    server_drop_gpu(s);
    free(s->client_fds);
    free(s->slots);
    free(s->sock_copy);
    free(s);
    return NULL;
}

int engine_server_stop(EngineServer *s) {
    if (!s) return -1;
    pthread_mutex_lock(&s->mu);
    if (!s->stopping) {
        s->stopping = 1;
        if (s->listen_fd >= 0) shutdown(s->listen_fd, SHUT_RDWR);
        for (int i = 0; i < s->n_client_fds; i++)
            shutdown(s->client_fds[i], SHUT_RDWR);
        pthread_cond_broadcast(&s->cv);
    }
    pthread_mutex_unlock(&s->mu);

    pthread_join(s->accept_thr, NULL);

    pthread_mutex_lock(&s->mu);
    while (s->active_clients > 0) pthread_cond_wait(&s->cv, &s->mu);
    pthread_mutex_unlock(&s->mu);

    for (int i = 0; i < s->cfg.n_workers; i++) {
        if (s->slots[i].proc) {
            engine_proc_stop(s->slots[i].proc, 3000);
            engine_proc_free(s->slots[i].proc);
        }
        pthread_mutex_destroy(&s->slots[i].mu);
    }
    server_drop_gpu(s);
    if (s->listen_fd >= 0) close(s->listen_fd);
    unlink(s->sock_copy);
    pthread_cond_destroy(&s->cv);
    pthread_mutex_destroy(&s->mu);
    free(s->client_fds);
    free(s->slots);
    char *path = s->sock_copy;
    free(s);
    (void)path;
    return 0;
}

const char *engine_server_socket_path(const EngineServer *s) {
    return s ? s->sock_copy : NULL;
}

int engine_server_worker_count(const EngineServer *s) {
    return s ? s->cfg.n_workers : 0;
}

int engine_server_peak_sessions(const EngineServer *s) {
    return s ? s->peak_sessions : 0;
}

int engine_server_active_sessions(const EngineServer *s) {
    return s ? s->active_sessions : 0;
}

unsigned engine_server_workers_used(const EngineServer *s) {
    return s ? s->used_mask : 0u;
}

unsigned long engine_server_requests(const EngineServer *s) {
    return s ? s->requests : 0ul;
}

int engine_server_worker_devices(const EngineServer *s, int worker,
                                 int *out_devices, long long *out_mb, int max) {
    if (!s || worker < 0 || worker >= s->cfg.n_workers) return -1;
    if (max < 0) max = 0;
    const WSlot *slot = &s->slots[worker];
    for (int i = 0; i < slot->n_devices && i < max; i++) {
        if (out_devices) out_devices[i] = slot->devices[i];
        if (out_mb) out_mb[i] = slot->device_mb[i];
    }
    return slot->n_devices;
}

int engine_server_gpu_count(const EngineServer *s) {
    return s && s->pool ? gpu_pool_count(s->pool) : 0;
}

long long engine_server_leased_mb(const EngineServer *s) {
    return s && s->pool ? gpu_pool_total_used_mb(s->pool) : 0;
}
