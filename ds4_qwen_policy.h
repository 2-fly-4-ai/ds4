/* Dense Qwen sampled speculation policy. Scheduling never consumes RNG or
 * changes the sampler. Keep this small controller independent of GPU state so
 * recovery from bad probes and transitions can be tested without a model. */
#ifndef DS4_QWEN_POLICY_H
#define DS4_QWEN_POLICY_H

typedef struct {
    double plain_sec, extra_ratio, probability[7], cost_ratio[8];
    unsigned plain_n, observations, measured_mask;
    unsigned full_streak, last_seen[8];
    unsigned depth, skip, backoff, since_plain;
    int next_pos, top_k;
    float temperature, top_p, min_p;
} ds4_qwen_policy;

static unsigned ds4_qwen_policy_depth(const ds4_qwen_policy *p) {
    if (p->plain_n < 2 || p->skip || p->since_plain >= 64) return 0;
    return p->depth ? p->depth : 2;
}

static void ds4_qwen_policy_plain(ds4_qwen_policy *p, double seconds) {
    p->plain_sec = p->plain_n ? .75 * p->plain_sec + .25 * seconds : seconds;
    if (p->plain_n < 2) p->plain_n++;
    if (p->skip) p->skip--;
    p->since_plain = 0;
}

static void ds4_qwen_policy_observe(ds4_qwen_policy *p, unsigned depth,
                                   unsigned drafted, unsigned accepted,
                                   unsigned committed, double seconds,
                                   int boundary) {
    p->since_plain += committed;
    /* Budget/EOS truncation and tool-policy transitions are not failed
     * predictions. They must not teach the controller to abandon a depth. */
    if (!drafted || boundary || drafted != depth) return;
    if (!p->observations)
        for (unsigned i = 0; i < 7; i++) p->probability[i] = .8;
    /* Only the accepted prefix and the first rejected position are observed.
     * Later positions were never sampled and are not negative evidence. */
    for (unsigned i = 0; i < accepted; i++)
        p->probability[i] += .25 * (1.0 - p->probability[i]);
    if (accepted < drafted) p->probability[accepted] *= .75;
    const double ratio = seconds / p->plain_sec;
    const double extra = ratio > 1 ? (ratio - 1) / drafted : .02;
    p->extra_ratio = p->observations ? .75*p->extra_ratio + .25*extra : extra;
    const unsigned bit = 1u << depth;
    p->cost_ratio[depth] = p->measured_mask & bit ?
        .75*p->cost_ratio[depth] + .25*ratio : ratio;
    p->measured_mask |= bit;
    p->observations++;
    p->last_seen[depth] = p->observations;
    p->full_streak = accepted == drafted ? p->full_streak + 1 : 0;

    /* Predict useful prefix length, then compare complete round cost per
     * committed token. Measurements of each depth prevent repeatedly growing
     * back into an expensive depth after a short successful block. */
    double reach = 1, tokens = 1, best = .97;
    unsigned chosen = 0;
    for (unsigned k = 1; k <= 7; k++) {
        reach *= p->probability[k-1];
        tokens += reach;
        if (k != 1 && k != 2 && k != 4 && k != 7) continue;
        double round = p->measured_mask & (1u << k) ? p->cost_ratio[k] :
            1 + p->extra_ratio*k;
        const double score = round / tokens;
        if (score < best) { best = score; chosen = k; }
    }
    if (!chosen && accepted == drafted && seconds/committed < .9*p->plain_sec)
        chosen = depth; /* A good fresh probe can recover from stale acceptance. */
    if (chosen) {
        p->backoff = 0;
        const unsigned longer = depth == 1 ? 2 : depth == 2 ? 4 : 7;
        if (p->full_streak >= 4 && chosen <= depth && longer > depth &&
            (!p->last_seen[longer] || p->observations - p->last_seen[longer] >= 16)) {
            chosen = longer;
            p->full_streak = 0;
        }
        p->depth = chosen;
    } else {
        /* Probe cheaply after the pause so a later code section can recover. */
        p->depth = 1;
        p->backoff = p->backoff ? p->backoff * 2 : 16;
        if (p->backoff > 128) p->backoff = 128;
        p->skip = p->backoff;
    }
}
#endif
