#include <assert.h>
#include <stdio.h>
#include "../ds4_qwen_policy.h"

static void prime(ds4_qwen_policy *p) {
    ds4_qwen_policy_plain(p, .05);
    ds4_qwen_policy_plain(p, .05);
}
int main(void) {
    ds4_qwen_policy p = {0};
    assert(ds4_qwen_policy_depth(&p) == 0);
    prime(&p);
    assert(ds4_qwen_policy_depth(&p) == 2);
    ds4_qwen_policy batched = {.depth = 4};
    prime(&batched);
    assert(ds4_qwen_policy_depth(&batched) == 4);
    ds4_qwen_policy_observe(&batched, 4, 4, 0, 1, .3, 0);
    assert(batched.skip > 0 && batched.depth == 1);
    /* Repeated zero-yield probes have bounded frequency and use depth one. */
    for (int failure = 0; failure < 10; failure++) {
        unsigned k = ds4_qwen_policy_depth(&p);
        assert(k == (failure == 0 ? 2 : 1));
        ds4_qwen_policy_observe(&p, k, k, 0, 1, .11, 0);
        assert(p.skip > 0 && p.skip <= 128);
        while (p.skip) ds4_qwen_policy_plain(&p, .05);
    }
    /* A useful continuation can recover after prose and grow to depth seven. */
    unsigned largest_recovered = 0;
    for (int round = 0; round < 2048; round++) {
        unsigned k = ds4_qwen_policy_depth(&p);
        if (!k) { ds4_qwen_policy_plain(&p, .05); continue; }
        if (k > largest_recovered) largest_recovered = k;
        ds4_qwen_policy_observe(&p, k, k, k, k+1, .03*(k+1), 0);
    }
    assert(largest_recovered == 7 && p.backoff == 0);
    unsigned recovered_depth = p.depth;
    p.since_plain = 64;
    assert(ds4_qwen_policy_depth(&p) == 0);
    ds4_qwen_policy_plain(&p, .04);
    assert(ds4_qwen_policy_depth(&p) == recovered_depth);
    /* A forced tool boundary cannot count as a rejected suffix. */
    unsigned old_rounds = p.observations;
    ds4_qwen_policy_observe(&p, 7, 7, 0, 1, .2, 1);
    assert(p.observations == old_rounds && p.skip == 0);
    ds4_qwen_policy_observe(&p, 7, 2, 0, 1, .2, 0);
    assert(p.observations == old_rounds && p.skip == 0);
    /* An expensive deep verifier must not be reselected after every pair of
     * successful short blocks (the first experimental controller did this). */
    ds4_qwen_policy deep = {0};
    prime(&deep);
    unsigned deep_probes = 0, useful_blocks = 0;
    for (int i = 0; i < 200; i++) {
        unsigned k = ds4_qwen_policy_depth(&deep);
        if (!k) { ds4_qwen_policy_plain(&deep, .05); continue; }
        if (k == 7) deep_probes++;
        if (k == 4) useful_blocks++;
        double cost = k == 7 ? .8 : .035 + .015*k;
        ds4_qwen_policy_observe(&deep, k, k, k, k+1, cost, 0);
    }
    assert(deep_probes > 0 && deep_probes < 15 && useful_blocks > 20);
    puts("Qwen sampled policy: OK");
    return 0;
}
