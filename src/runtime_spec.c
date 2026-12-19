// runtime_spec.c — greedy speculative decoding: n-gram drafts, batched
// verification and lazy rollback of unconfirmed tokens.
#include "runtime_internal.h"
#include "gpu.h"
#include "kl_math.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void rt_spec_pending_discard(Runtime *rt) {
    if (!rt) return;
    if (rt->spec_snap) { rt_snapshot_free(rt->spec_snap); rt->spec_snap = NULL; }
    rt->spec_n_pending = rt->spec_confirmed = 0;
}

void rt_spec_discard(Runtime *rt) {
    if (!rt) return;
    rt_spec_pending_discard(rt);
}

void rt_spec_disable(Runtime *rt) {
    if (!rt) return;
    rt_spec_pending_discard(rt);
    if (rt->spec_ix) { ngram_free(rt->spec_ix); rt->spec_ix = NULL; }
    rt->spec_ready = 0;
}

// Add transitions for history tokens not learned yet. The index is only a
// draft heuristic: stale entries affect hit rate, never correctness.
static void spec_learn(Runtime *rt) {
    if (!rt || !rt->spec_ix) return;
    if (rt->spec_learned > rt->n_hist) rt->spec_learned = rt->n_hist;
    if (rt->n_hist <= rt->spec_ctx) return;
    if (rt->spec_learned < rt->spec_ctx) rt->spec_learned = rt->spec_ctx;
    for (int i = rt->spec_learned; i < rt->n_hist; i++)
        ngram_add(rt->spec_ix, rt->hist + i - rt->spec_ctx, rt->hist[i]);
    rt->spec_learned = rt->n_hist;
}

static int rt_verify_draft_snap(Runtime *rt, const int *draft, int k,
                                int *bonus, RtSnap *snap);

// Roll back unconfirmed accepted draft tokens, keeping the ones whose
// rt_feed() was called. No-op when nothing is pending/unconfirmed.
int rt_spec_settle(Runtime *rt) {
    if (!rt || rt->spec_n_pending <= rt->spec_confirmed) {
        if (rt && rt->spec_n_pending) rt_spec_pending_discard(rt);
        return 0;
    }
    int keep = rt->spec_confirmed;
    int keep_tok[64];
    if (keep > 0) memcpy(keep_tok, rt->spec_pending, (size_t)keep * sizeof(int));
    RtSnap *snap = rt->spec_snap;
    rt->spec_snap = NULL;
    rt->spec_n_pending = rt->spec_confirmed = 0;
    if (!snap) {
        rt_set_error("speculative state has no rollback snapshot");
        return -1;
    }
    if (rt_restore(rt, snap)) {
        rt_snapshot_free(snap);
        rt_set_error("cannot roll back unconfirmed draft tokens");
        return -1;
    }
    rt_snapshot_free(snap);
    if (keep > 0 && rt_prefill(rt, keep_tok, keep)) {
        rt_set_error("cannot replay confirmed draft tokens");
        return -1;
    }
    return 0;
}

// Propose an n-gram draft after the current history and verify it in one
// batched forward. On acceptance the state/history are committed past the
// accepted draft prefix, the pre-verification snapshot is kept for a possible
// early stop, and the first draft token is returned (the rest wait in the
// pending queue). Returns -1 when speculation is off, has no proposal, the
// first proposed token is not the model's greedy choice, or verification
// failed (the caller then takes the ordinary argmax path).
int rt_spec_try(Runtime *rt) {
    if (!rt || !rt->spec_ix || !rt->spec_ready) return -1;
    if (rt->pos <= 0 || rt->pos + 1 >= rt->n_ctx ||
        rt->n_hist < rt->spec_ctx) return -1;
    spec_learn(rt);
    int maxk = rt->n_ctx - rt->pos - 1;   // leave room for the bonus token
    int k = rt->spec_k < maxk ? rt->spec_k : maxk;
    if (k > 64) k = 64;
    if (k < 1) return -1;
    int draft[64];
    int got = ngram_propose(rt->spec_ix, rt->hist + rt->n_hist - rt->spec_ctx,
                            k, draft);
    for (int i = 0; i < got; i++) {
        if (rt_is_eog(rt, draft[i])) { got = i; break; }
    }
    if (got <= 0) return -1;
    // Cheap pre-check: if the draft does not even start with the model's
    // current argmax, verification would accept nothing and needs no
    // snapshot or batched forward.
    int first = rt_spec_argmax(rt->logits, rt_m_vocab(rt->mdl));
    if (draft[0] != first) return -1;
    RtSnap *snap = rt_snapshot(rt);
    if (!snap) return -1;
    int bonus = -1;
    int acc = rt_verify_draft_snap(rt, draft, got, &bonus, snap);
    rt->spec_steps++;
    rt->spec_drafted += (unsigned long long)got;
    if (acc < 0) {
        rt_snapshot_free(snap);
        rt->spec_disabled++;
        rt_spec_disable(rt);
        return -1;
    }
    if (acc <= 0) { rt_snapshot_free(snap); return -1; }
    rt->spec_accepted += (unsigned long long)acc;
    rt->spec_snap = snap;
    memcpy(rt->spec_pending, draft, (size_t)acc * sizeof(int));
    rt->spec_n_pending = acc;
    rt->spec_confirmed = 0;
    return rt->spec_pending[0];
}

// ---- speculative draft verification -------------------------------------
int rt_spec_argmax(const float *v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}

// Final norm + LM head for `k` hidden rows. Norms are computed on the host,
// rows go through batched head GEMV in blocks of up to 8 (the largest batch
// the shipped q4k/q5k/q6k SMEM kernels cover) so one weight pass over the
// vocabulary serves a block instead of one row at a time; logits are packed on
// the host as [k][V]. Device rows of the
// head are strided by padded K/M, so each row is placed/copied at its stride.
static int spec_logits_rows(Runtime *rt, const float *hx, int k, float *xn,
                            unsigned long long d_xn, unsigned long long d_lg,
                            float *logits) {
    const QwModel *m = &rt->mdl->m;
    const int E = m->hp.n_embd, V = m->hp.n_vocab;
    for (int r = 0; r < k; r++)
        kl_rmsnorm_row(hx + (size_t)r * E, m->output_norm, E, m->hp.eps,
                     xn + (size_t)r * E);
    QwGpu *G = rt->mdl->g;
    GpuTensor *head = G->has_output ? &G->out_head : &G->tok_embd;
    const int HK = head->K, HM = head->M;
    for (int done = 0; done < k; ) {
        int B = k - done;
        if (B > 8) B = 8;
        for (int b = 0; b < B; b++) {
            unsigned long long sp = d_xn + (unsigned long long)b * HK * 4;
            if (gpu_mem_h2d(sp, xn + (size_t)(done + b) * E, (size_t)E * 4))
                return -1;
            if (HK > E) {   // padded columns of the quantized matrix are zero
                static const float zero[512];
                for (int off = E; off < HK; off += 512) {
                    int n = HK - off < 512 ? HK - off : 512;
                    if (gpu_mem_h2d(sp + (unsigned long long)off * 4, zero,
                                    (size_t)n * 4)) return -1;
                }
            }
        }
        int rc = B == 1 ? gpu_gemv_dev(head, d_xn, d_lg)
                        : gpu_gemv_b_dev(head, d_xn, d_lg, B);
        if (rc) return -1;
        for (int b = 0; b < B; b++) {
            unsigned long long sp = d_lg + (unsigned long long)b * HM * 4;
            if (gpu_mem_d2h(logits + (size_t)(done + b) * V, sp,
                            (size_t)V * 4)) return -1;
        }
        done += B;
    }
    return 0;
}

static int rt_verify_draft_snap(Runtime *rt, const int *draft, int k,
                                int *bonus, RtSnap *snap) {
    if (!rt || !draft || k <= 0 || k > 64 || !bonus) return -1;
    if (rt->gs && rt->gs->paged) {
        rt_set_error("paged KV cache does not support draft verification");
        return -1;
    }
    const int V = rt_m_vocab(rt->mdl);
    for (int i = 0; i < k; i++)
        if (draft[i] < 0 || draft[i] >= V) {
            rt_set_error("draft token out of range");
            return -1;
        }
    if (rt->n_hist <= 0 || rt->pos <= 0 || !rt->logits) {
        rt_set_error("draft verification needs a non-empty history");
        return -1;
    }
    if (rt->pos + k > rt->n_ctx) {
        rt_set_error("draft does not fit in the context window");
        return -1;
    }
    int first = rt_spec_argmax(rt->logits, V);
    if (draft[0] != first) {
        // Nothing was fed; the state is already at the right position.
        *bonus = first;
        return 0;
    }
    int own_snap = 0;
    if (!snap) {
        snap = rt_snapshot(rt);
        if (!snap) {
            rt_set_error("cannot snapshot state for draft verification");
            return -1;
        }
        own_snap = 1;
    }

    int accepted = 1, mismatch = 0, bonus_full = -1, rc = -1;
    int use_batch = !rt_is_g4(rt) && rt->gs && rt->mdl->g && !rt->split &&
                    rt->mdl->g->full_ready && rt->il0 == 0;
    if (use_batch) {
        const QwModel *m = &rt->mdl->m;
        const int E = m->hp.n_embd;
        QwGpu *G = rt->mdl->g;
        GpuTensor *head = G->has_output ? &G->out_head : &G->tok_embd;
        const int blk = k < 8 ? k : 8;
        float *hx = malloc((size_t)k * E * 4);
        float *xn = malloc((size_t)k * E * 4);
        float *lg = malloc((size_t)k * V * 4);
        unsigned long long d_xn = 0, d_lg = 0;
        if (!hx || !xn || !lg ||
            gpu_mem_alloc((size_t)blk * head->K * 4, &d_xn) ||
            gpu_mem_alloc((size_t)blk * head->M * 4, &d_lg)) {
            if (d_xn) gpu_mem_free(d_xn);
            free(hx); free(xn); free(lg);
            rt_set_error("out of memory for draft verification");
            goto done;
        }
        if (qw_forward_gpu_hidden_batch(&rt->mdl->m, rt->mdl->g, rt->gs,
                                        draft, k, rt->pos, hx)) {
            gpu_mem_free(d_xn); gpu_mem_free(d_lg);
            free(hx); free(xn); free(lg);
            rt_set_error("batched draft forward failed");
            rt_restore(rt, snap);
            goto done;
        }
        if (spec_logits_rows(rt, hx, k, xn, d_xn, d_lg, lg)) {
            gpu_mem_free(d_xn); gpu_mem_free(d_lg);
            free(hx); free(xn); free(lg);
            rt_set_error("draft logits failed");
            rt_restore(rt, snap);
            goto done;
        }
        for (int i = 0; i < k; i++) {
            const float *row = lg + (size_t)i * V;
            int pred = rt_spec_argmax(row, V);
            if (i == k - 1) {
                bonus_full = pred;
                if (accepted == k)
                    memcpy(rt->logits, row, (size_t)V * 4);
            } else if (accepted == i + 1 && pred == draft[i + 1]) {
                accepted++;
            } else if (accepted == i + 1) {
                mismatch = 1;
                break;
            }
        }
        gpu_mem_free(d_xn); gpu_mem_free(d_lg);
        free(hx); free(xn); free(lg);
        if (accepted == k) {
            for (int i = 0; i < k; i++) rt->hist[rt->n_hist++] = draft[i];
            rt->pos += k;
            *bonus = bonus_full;
            rc = k;
            goto done;
        }
    } else {
        for (int i = 0; i < k; i++) {
            if (rt_feed(rt, draft[i])) {
                rt_set_error("draft feed failed");
                rt_restore(rt, snap);
                goto done;
            }
            int pred = rt_spec_argmax(rt->logits, V);
            if (i == k - 1) bonus_full = pred;
            else if (pred == draft[i + 1]) accepted++;
            else { mismatch = 1; break; }
        }
        if (accepted == k) {
            *bonus = bonus_full;
            rc = k;
            goto done;
        }
        (void)mismatch;
    }

    // Partial acceptance: roll back the speculative tail and replay only the
    // accepted prefix (batched, head on the last token). This is exact even
    // for hybrid/recurrent state where the KV cache alone is not enough.
    if (rt_restore(rt, snap)) {
        rt_set_error("cannot restore state after draft mismatch");
        goto done;
    }
    if (rt_prefill(rt, draft, accepted)) {
        rt_set_error("cannot replay the accepted draft prefix");
        goto done;
    }
    *bonus = rt_spec_argmax(rt->logits, V);
    rc = accepted;

done:
    if (own_snap) rt_snapshot_free(snap);
    return rc;
}

int rt_verify_draft(Runtime *rt, const int *draft, int k, int *bonus) {
    if (!rt) return -1;
    if (rt_spec_settle(rt)) return -1;
    int rc = rt_verify_draft_snap(rt, draft, k, bonus, NULL);
    if (rc >= 0) rt->spec_ready = 0;  // bonus still has to be emitted and fed
    return rc;
}

void rt_spec_stats(const Runtime *rt, unsigned long long *steps,
                   unsigned long long *drafted,
                   unsigned long long *accepted) {
    if (steps) *steps = rt ? rt->spec_steps : 0;
    if (drafted) *drafted = rt ? rt->spec_drafted : 0;
    if (accepted) *accepted = rt ? rt->spec_accepted : 0;
}

int rt_spec_active(const Runtime *rt) { return rt && rt->spec_ix != NULL; }

