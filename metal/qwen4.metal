/* Qwen3.8-Flash-Next kernels: hyper-connection mix/combine, gated delta net
 * (conv, scan, gated norm), PLE n-gram gate + dilated conv, softmax top-k
 * router, QSA indexer, gated GQA attention, routed/dense expert matmuls and
 * the MTP input.  Transients are f32; the GDN state is f32 [head][dv][dk]
 * so each simdgroup lane owns a contiguous dk slice.  Math mirrors the
 * qwen4_ref_* scalar reference in ds4.c. */

static inline float qwen4_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

static inline float qwen4_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

static inline float qwen4_silu(float x) {
    return x * qwen4_sigmoid(x);
}

static inline float qwen4_row_dot(device const char *row, device const float *x,
                                  uint weight_type, uint in_dim, ushort tiisg);

/* --- hyper-connections -------------------------------------------------- */

struct ds4_metal_args_qwen4_hc_norm {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_inject;     /* 0 or n_hc: inject rows dotted with this stream's xn */
    float    eps;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

#define QWEN4_HC_CHUNKS 8   /* threadgroups per stream; each recomputes the stream RMS */

/* element readers for the hc mixer weights: f16, f32 and q8_0 rows */
struct qwen4_w_f16 {
    device const half *p;
    qwen4_w_f16(device const char *base) : p((device const half *)base) {}
    float at(uint64_t i) const { return (float)p[i]; }
};
struct qwen4_w_f32 {
    device const float *p;
    qwen4_w_f32(device const char *base) : p((device const float *)base) {}
    float at(uint64_t i) const { return p[i]; }
};
struct qwen4_w_q8 {
    device const char *p;
    qwen4_w_q8(device const char *base) : p(base) {}
    float at(uint64_t i) const {
        device const char *b = p + (i >> 5) * 34;
        return (float)(*(device const half *)b) * (float)b[2 + (i & 31u)];
    }
};

/* Grouped RMSNorm of one (stream chunk, token): xn = R * rsqrt(mean(R^2)
 * + eps) * gamma over the chunk, plus the chunk's partial dot with each
 * inject row (consumers sum the hc*chunks partials and apply
 * 2*sigmoid(./hc)).  The low-rank projection itself is a GEMV on xn. */
template <typename W>
kernel void kernel_qwen4_hc_norm(
        constant ds4_metal_args_qwen4_hc_norm & args,
        device const float *R,          /* [T][hc*E] */
        device const float *gamma,      /* [hc*E] */
        device const char  *w_inject,   /* [n_inject][hc*E] */
        device float       *xn,         /* [T][hc*E] */
        device float       *inj_part,   /* [T][hc*chunks][n_inject] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x / QWEN4_HC_CHUNKS;
    const uint chunk = tgpig.x % QWEN4_HC_CHUNKS;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd, dim = E * args.n_hc;
    const uint nth = ntg.x, nsg = nth / 32;
    threadgroup float red[5][32];
    device const float *r = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *g = gamma + s * E;
    device float *o = xn + ((uint64_t)tok * args.n_hc + s) * E;
    const W w(w_inject);
    float ss = 0.0f;
    /* eight of the thread's elements load before they are summed in order:
     * one per loop trip left each load waiting on the previous add */
    for (uint i0 = tid; i0 < E; i0 += 8u * nth) {
        float v[8];
        for (uint k = 0; k < 8u; k++) v[k] = r[min(i0 + k * nth, E - 1u)];
        for (uint k = 0; k < 8u; k++) if (i0 + k * nth < E) ss += v[k] * v[k];
    }
    ss = simd_sum(ss);
    if (tiisg == 0) red[0][sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[0][q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    const uint per = (E + QWEN4_HC_CHUNKS - 1) / QWEN4_HC_CHUNKS;
    const uint i0 = chunk * per, i1 = min(E, i0 + per);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = i0 + tid; i < i1; i += nth) {
        const float v = r[i] * inv * g[i];
        o[i] = v;
        for (uint j = 0; j < 4; j++) {
            if (j < args.n_inject) acc[j] += w.at((uint64_t)j * dim + s * E + i) * v;
        }
    }
    for (uint j = 0; j < 4; j++) {
        if (j >= args.n_inject) break;
        const float a = simd_sum(acc[j]);
        if (tiisg == 0) red[1 + j][sgitg] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < args.n_inject) {
        float a = 0.0f;
        for (uint q = 0; q < nsg; q++) a += red[1 + tid][q];
        inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
    }
}

#define QWEN4_HC_NORM_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_norm_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_norm<W>(constant ds4_metal_args_qwen4_hc_norm &, device const float *, \
        device const float *, device const char *, device float *, device float *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_NORM_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_NORM_INSTANCE(f32, qwen4_w_f32)
QWEN4_HC_NORM_INSTANCE(q8, qwen4_w_q8)

/* Large batches have enough (token, stream) groups to compute the stream RMS
 * once and reuse it for all eight chunks.  Keep the 128-thread RMS reduction,
 * each chunk's injection reduction, and the partial layout identical to the
 * original kernel: combining the chunk dots would change rounding. */
template <typename W>
kernel void kernel_qwen4_hc_norm_reuse(
        constant ds4_metal_args_qwen4_hc_norm & args,
        device const float *R,
        device const float *gamma,
        device const char  *w_inject,
        device float       *xn,
        device float       *inj_part,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd, dim = E * args.n_hc;
    const uint nth = ntg.x, nsg = nth / 32;
    threadgroup float red[32];
    /* This kernel uses 128 threads. Keep each chunk's four SIMD partials
     * separate so its readers need no barrier before the next chunk writes. */
    threadgroup float inject_red[QWEN4_HC_CHUNKS][4][4];
    device const float *r = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *g = gamma + s * E;
    device float *o = xn + ((uint64_t)tok * args.n_hc + s) * E;
    const W w(w_inject);
    float ss = 0.0f;
    /* eight of the thread's elements load before they are summed in order:
     * one per loop trip left each load waiting on the previous add */
    for (uint i0 = tid; i0 < E; i0 += 8u * nth) {
        float v[8];
        for (uint k = 0; k < 8u; k++) v[k] = r[min(i0 + k * nth, E - 1u)];
        for (uint k = 0; k < 8u; k++) if (i0 + k * nth < E) ss += v[k] * v[k];
    }
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    const uint per = (E + QWEN4_HC_CHUNKS - 1) / QWEN4_HC_CHUNKS;
    for (uint chunk = 0; chunk < QWEN4_HC_CHUNKS; chunk++) {
        const uint i0 = chunk * per, i1 = min(E, i0 + per);
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint i = i0 + tid; i < i1; i += nth) {
            const float v = r[i] * inv * g[i];
            o[i] = v;
            for (uint j = 0; j < 4; j++) {
                if (j < args.n_inject) acc[j] += w.at((uint64_t)j * dim + s * E + i) * v;
            }
        }
        for (uint j = 0; j < 4; j++) {
            if (j >= args.n_inject) break;
            const float a = simd_sum(acc[j]);
            if (tiisg == 0) inject_red[chunk][j][sgitg] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < args.n_inject) {
            float a = 0.0f;
            for (uint q = 0; q < nsg; q++) a += inject_red[chunk][tid][q];
            inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
        }
    }
}

#define QWEN4_HC_NORM_REUSE_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_norm_reuse_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_norm_reuse<W>(constant ds4_metal_args_qwen4_hc_norm &, device const float *, \
        device const float *, device const char *, device float *, device float *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_NORM_REUSE_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_NORM_REUSE_INSTANCE(f32, qwen4_w_f32)
QWEN4_HC_NORM_REUSE_INSTANCE(q8, qwen4_w_q8)

/* 2*sigmoid(inj/hc) with inj[s] = sum of the hc*chunks norm partials for s */
static inline float qwen4_hc_inject_weight(device const float *inj_part, uint hc, uint s) {
    float a = 0.0f;
    /* sixteen partials load before they are added in order: one per loop
     * trip left each load waiting on the previous add */
    const uint n = hc * QWEN4_HC_CHUNKS;
    for (uint src0 = 0; src0 < n; src0 += 16u) {
        float v[16];
        for (uint k = 0; k < 16u; k++) v[k] = inj_part[min(src0 + k, n - 1u) * hc + s];
        for (uint k = 0; k < 16u && src0 + k < n; k++) a += v[k];
    }
    return 2.0f * qwen4_sigmoid(a / (float)hc);
}

struct ds4_metal_args_qwen4_hc_gate_mix {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_rank;
};

/* mixed[d] = mean over streams of sigmoid(w_up[s*E+d] . silu(lo/hc)) *
 * xn[s*E+d], lo being the raw low-rank projection.  One simdgroup per d:
 * the four 8-lane groups stream the four stream rows (contiguous n_rank
 * weights each) and shuffle-reduce, first within the group, then across
 * the streams. */
template <typename W>
kernel void kernel_qwen4_hc_gate_mix(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,       /* [T][hc*E] */
        device const float *lo,       /* [T][n_rank] raw */
        device const char  *w_up,     /* [hc*E][n_rank] */
        device float       *mixed,    /* [T][E] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint hc = args.n_hc;
    const uint E = args.n_embd;
    const uint nsg = ntg.x / 32;
    const uint d = tgpig.x * nsg + sgitg;
    const uint tok = tgpig.y;
    if (d >= E || tok >= args.n_tokens) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const float *l = lo + (uint64_t)tok * args.n_rank;
    const W w(w_up);
    const uint64_t row = (uint64_t)(s * E + d) * args.n_rank;
    float acc = 0.0f;
    for (uint r = lane; r < args.n_rank; r += 8) acc += w.at(row + r) * qwen4_silu(l[r] / (float)hc);
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float g = qwen4_sigmoid(acc) * xn[(uint64_t)tok * E * hc + s * E + d];
    g += simd_shuffle_xor(g, 8);
    g += simd_shuffle_xor(g, 16);
    if (tiisg == 0) mixed[(uint64_t)tok * E + d] = g / (float)hc;
}

#define QWEN4_HC_MIX_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_gate_mix_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_gate_mix<W>(constant ds4_metal_args_qwen4_hc_gate_mix &, device const float *, \
        device const float *, device const char *, device float *, uint3, ushort3, ushort, ushort);
QWEN4_HC_MIX_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_MIX_INSTANCE(f32, qwen4_w_f32)
QWEN4_HC_MIX_INSTANCE(q8, qwen4_w_q8)

/* Single-row F16 gate/mix with 8-ahead prefetch (bit-exact with scalar order). */
kernel void kernel_qwen4_hc_gate_mix_f16_pf(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char  *w_up,
        device float       *mixed,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint hc = args.n_hc;
    const uint E = args.n_embd;
    const uint nsg = ntg.x / 32;
    const uint d = tgpig.x * nsg + sgitg;
    const uint tok = tgpig.y;
    if (d >= E || tok >= args.n_tokens) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const float *l = lo + (uint64_t)tok * args.n_rank;
    device const half *wr = (device const half *)w_up + (uint64_t)(s * E + d) * args.n_rank;
    const float inv_hc = 1.0f / (float)hc;
    float acc = 0.0f;
    uint r = lane;
    for (; r + 56u < args.n_rank; r += 64u) {
        float wv[8], lv[8];
        for (uint i = 0; i < 8; i++) { wv[i] = (float)wr[r + 8u * i]; lv[i] = l[r + 8u * i]; }
        for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            const float x = lv[i] * inv_hc;
            const float sig = qwen4_sigmoid(x);
            const float t = x * wv[i];
            const float u = t * sig;
            acc = acc + u;
        }
    }
    for (; r < args.n_rank; r += 8u) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        const float x = l[r] * inv_hc;
        const float sig = qwen4_sigmoid(x);
        const float t = x * (float)wr[r];
        const float u = t * sig;
        acc = acc + u;
    }
    acc += simd_shuffle_xor(acc, 1);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 4);
    float g = qwen4_sigmoid(acc) * xn[(uint64_t)tok * E * hc + s * E + d];
    g += simd_shuffle_xor(g, 8);
    g += simd_shuffle_xor(g, 16);
    if (tiisg == 0) mixed[(uint64_t)tok * E + d] = g / (float)hc;
}

/* Paired F16 gate/mix with 8-ahead prefetch and shared (x, sigmoid(x)) pairs:
 * bit-exact with kernel_qwen4_hc_gate_mix_f16_pf while eliminating redundant
 * sigmoid evaluations across streams and output rows. */
kernel void kernel_qwen4_hc_gate_mix_pair_f16_pf(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char *w_up,
        device float *mixed,
        threadgroup float4 *act [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint d = tgpig.x * (ntg.x / 32) + sgitg;
    const float inv_hc = 1.0f / (float)hc;
    for (uint r = tid; r < rank; r += ntg.x) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        const float x0 = lo[r] * inv_hc;
        const float x1 = lo[rank + r] * inv_hc;
        act[r] = float4(x0, qwen4_sigmoid(x0), x1, qwen4_sigmoid(x1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const half *wr = (device const half *)w_up + (uint64_t)(s * E + d) * rank;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint r = lane;
    for (; r + 56u < rank; r += 64u) {
        float wv[8];
        float4 av[8];
        for (uint i = 0; i < 8; i++) { wv[i] = (float)wr[r + 8u * i]; av[i] = act[r + 8u * i]; }
        for (uint i = 0; i < 8; i++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            const float t0 = av[i].x * wv[i];
            const float u0 = t0 * av[i].y;
            acc0 = acc0 + u0;
            const float t1 = av[i].z * wv[i];
            const float u1 = t1 * av[i].w;
            acc1 = acc1 + u1;
        }
    }
    for (; r < rank; r += 8u) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        const float w = (float)wr[r];
        const float4 a = act[r];
        const float t0 = a.x * w;
        const float u0 = t0 * a.y;
        acc0 = acc0 + u0;
        const float t1 = a.z * w;
        const float u1 = t1 * a.w;
        acc1 = acc1 + u1;
    }
    acc0 += simd_shuffle_xor(acc0, 1); acc1 += simd_shuffle_xor(acc1, 1);
    acc0 += simd_shuffle_xor(acc0, 2); acc1 += simd_shuffle_xor(acc1, 2);
    acc0 += simd_shuffle_xor(acc0, 4); acc1 += simd_shuffle_xor(acc1, 4);
    float v0 = qwen4_sigmoid(acc0) * xn[s * E + d];
    float v1 = qwen4_sigmoid(acc1) * xn[E * hc + s * E + d];
    v0 += simd_shuffle_xor(v0, 8); v1 += simd_shuffle_xor(v1, 8);
    v0 += simd_shuffle_xor(v0, 16); v1 += simd_shuffle_xor(v1, 16);
    if (tiisg == 0) {
        mixed[d] = v0 / (float)hc;
        mixed[E + d] = v1 / (float)hc;
    }
}

/* Multi-token (T=3,4) F16 gate/mix with 8-ahead prefetch and shared (x, sigmoid(x))
 * staged in threadgroup memory: reads w_up once across all NB tokens while remaining
 * bit-exact with kernel_qwen4_hc_gate_mix_f16_pf. */
template <uint NB>
kernel void kernel_qwen4_hc_gate_mix_multi_f16_pf(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char *w_up,
        device float *mixed,
        threadgroup float2 *act [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint n_tok = args.n_tokens < NB ? args.n_tokens : NB;
    const uint d = tgpig.x * (ntg.x / 32) + sgitg;
    const float inv_hc = 1.0f / (float)hc;
    const uint total = n_tok * rank;
    for (uint idx = tid; idx < total; idx += ntg.x) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        const float x = lo[idx] * inv_hc;
        act[idx] = float2(x, qwen4_sigmoid(x));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    device const half *wr = (device const half *)w_up + (uint64_t)(s * E + d) * rank;
    float acc[NB];
    for (uint b = 0; b < NB; b++) acc[b] = 0.0f;
    uint r = lane;
    for (; r + 56u < rank; r += 64u) {
        float wv[8];
        for (uint i = 0; i < 8; i++) wv[i] = (float)wr[r + 8u * i];
        for (uint i = 0; i < 8; i++) {
            const uint ri = r + 8u * i;
            const float w = wv[i];
            for (uint b = 0; b < NB; b++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
                const uint bb = b < n_tok ? b : (n_tok - 1u);
                const float2 a = act[bb * rank + ri];
                const float t = a.x * w;
                const float u = t * a.y;
                acc[b] = acc[b] + u;
            }
        }
    }
    for (; r < rank; r += 8u) {
        const float w = (float)wr[r];
        for (uint b = 0; b < NB; b++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
            const uint bb = b < n_tok ? b : (n_tok - 1u);
            const float2 a = act[bb * rank + r];
            const float t = a.x * w;
            const float u = t * a.y;
            acc[b] = acc[b] + u;
        }
    }
    for (uint b = 0; b < n_tok; b++) {
        acc[b] += simd_shuffle_xor(acc[b], 1);
        acc[b] += simd_shuffle_xor(acc[b], 2);
        acc[b] += simd_shuffle_xor(acc[b], 4);
        float v = qwen4_sigmoid(acc[b]) * xn[(uint64_t)b * E * hc + s * E + d];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 16);
        if (tiisg == 0) mixed[(uint64_t)b * E + d] = v / (float)hc;
    }
}

template [[host_name("kernel_qwen4_hc_gate_mix_multi3_f16_pf")]]
kernel void kernel_qwen4_hc_gate_mix_multi_f16_pf<3>(
        constant ds4_metal_args_qwen4_hc_gate_mix &, device const float *, device const float *,
        device const char *, device float *, threadgroup float2 *, uint3, ushort, ushort3, ushort, ushort);
template [[host_name("kernel_qwen4_hc_gate_mix_multi4_f16_pf")]]
kernel void kernel_qwen4_hc_gate_mix_multi_f16_pf<4>(
        constant ds4_metal_args_qwen4_hc_gate_mix &, device const float *, device const float *,
        device const char *, device float *, threadgroup float2 *, uint3, ushort, ushort3, ushort, ushort);
template [[host_name("kernel_qwen4_hc_gate_mix_multi8_f16_pf")]]
kernel void kernel_qwen4_hc_gate_mix_multi_f16_pf<8>(
        constant ds4_metal_args_qwen4_hc_gate_mix &, device const float *, device const float *,
        device const char *, device float *, threadgroup float2 *, uint3, ushort, ushort3, ushort, ushort);

/* Two-token verification: reuse each up-projection weight for both rows,
 * retaining the scalar expressions and reductions of the one-row kernel. */
template <typename W>
kernel void kernel_qwen4_hc_gate_mix_pair(
        constant ds4_metal_args_qwen4_hc_gate_mix & args,
        device const float *xn,
        device const float *lo,
        device const char *w_up,
        device float *mixed,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint E = args.n_embd, hc = args.n_hc, rank = args.n_rank;
    const uint d = tgpig.x * (ntg.x / 32) + sgitg;
    if (d >= E) return;
    const uint s = tiisg / 8, lane = tiisg % 8;
    const W w(w_up);
    const uint64_t row = (uint64_t)(s * E + d) * rank;
    // The upstream shared-activation form failed exact M5 comparisons.
    // Keep each row's original scalar expression while sharing weights.
    float a0 = 0.0f, a1 = 0.0f;
    for (uint r = lane; r < rank; r += 8) {
        const float weight = w.at(row + r);
        a0 += weight * qwen4_silu(lo[r] / (float)hc);
        a1 += weight * qwen4_silu(lo[rank + r] / (float)hc);
    }
    a0 += simd_shuffle_xor(a0, 1); a1 += simd_shuffle_xor(a1, 1);
    a0 += simd_shuffle_xor(a0, 2); a1 += simd_shuffle_xor(a1, 2);
    a0 += simd_shuffle_xor(a0, 4); a1 += simd_shuffle_xor(a1, 4);
    float v0 = qwen4_sigmoid(a0) * xn[s * E + d];
    float v1 = qwen4_sigmoid(a1) * xn[E * hc + s * E + d];
    v0 += simd_shuffle_xor(v0, 8); v1 += simd_shuffle_xor(v1, 8);
    v0 += simd_shuffle_xor(v0, 16); v1 += simd_shuffle_xor(v1, 16);
    if (tiisg == 0) {
        mixed[d] = v0 / (float)hc;
        mixed[E + d] = v1 / (float)hc;
    }
}

#define QWEN4_HC_MIX_PAIR_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_gate_mix_pair_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_gate_mix_pair<W>(constant ds4_metal_args_qwen4_hc_gate_mix &, device const float *, \
        device const float *, device const char *, device float *, uint3, ushort3, ushort, ushort);
QWEN4_HC_MIX_PAIR_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_MIX_PAIR_INSTANCE(f32, qwen4_w_f32)
QWEN4_HC_MIX_PAIR_INSTANCE(q8, qwen4_w_q8)

struct ds4_metal_args_qwen4_hc_combine {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t pad0;
};

/* R[s][d] += 2*sigmoid(inj[s]/hc) * out[d]; the inject weights are reduced
 * once per threadgroup. */
kernel void kernel_qwen4_hc_combine(
        constant ds4_metal_args_qwen4_hc_combine & args,
        device float       *R,        /* [T][hc*E] */
        device const float *out,      /* [T][E] */
        device const float *inj,      /* [T][hc*chunks][hc] norm partials */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint d = tgpig.x * ntg.x + tid;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    threadgroup float wgt[8];
    if (tid < args.n_hc) {
        wgt[tid] = qwen4_hc_inject_weight(inj + (uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS * args.n_hc, args.n_hc, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= args.n_embd) return;
    const float o = out[(uint64_t)tok * args.n_embd + d];
    device float *r = R + (uint64_t)tok * args.n_embd * args.n_hc;
    for (uint s = 0; s < args.n_hc; s++) r[s * args.n_embd + d] += wgt[s] * o;
}

/* --- gated delta net ---------------------------------------------------- */

struct ds4_metal_args_qwen4_conv_stream {
    uint32_t n_tokens;
    uint32_t n_channels;
    uint32_t conv_kernel;   /* <= 4 */
    uint32_t apply_silu;
};

/* Depthwise causal conv over the token axis.  x holds the raw inputs for
 * all tokens and is overwritten with the (optionally silu'd) output; state
 * holds the K-1 previous raw inputs oldest first and is advanced past the
 * processed tokens.  One thread per channel, tokens sequential. */
kernel void kernel_qwen4_conv_stream(
        constant ds4_metal_args_qwen4_conv_stream & args,
        device float       *x,        /* [T][C] */
        device float       *state,    /* [K-1][C] */
        device const float *weight,   /* [C][K] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    if (c >= args.n_channels) return;
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;

    float win[3];
    for (uint t = 0; t + 1 < K; t++) win[t] = state[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        const float raw = x[tok * C + c];
        float acc = taps[K - 1] * raw;
        for (uint t = 0; t + 1 < K; t++) acc += taps[t] * win[t];
        for (uint t = 0; t + 2 < K; t++) win[t] = win[t + 1];
        win[K - 2] = raw;
        x[tok * C + c] = args.apply_silu ? qwen4_silu(acc) : acc;
    }
    for (uint t = 0; t + 1 < K; t++) state[t * C + c] = win[t];
}

/* Variant for multi-token speculative verify (DFlash2): snapshots conv window
 * after each token tok < n_tokens - 1 into snap_state[tok][K-1][C]. */
kernel void kernel_qwen4_conv_stream_snap(
        constant ds4_metal_args_qwen4_conv_stream & args,
        device float       *x,          /* [T][C] */
        device float       *state,      /* [K-1][C] */
        device const float *weight,     /* [C][K] */
        device float       *snap_state, /* [T-1][K-1][C] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    if (c >= args.n_channels) return;
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;
    const uint64_t snap_stride = (uint64_t)(K - 1u) * C;

    float win[3];
    for (uint t = 0; t + 1 < K; t++) win[t] = state[t * C + c];
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = weight[c * K + t];

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        const float raw = x[tok * C + c];
        float acc = taps[K - 1] * raw;
        for (uint t = 0; t + 1 < K; t++) acc += taps[t] * win[t];
        for (uint t = 0; t + 2 < K; t++) win[t] = win[t + 1];
        win[K - 2] = raw;
        x[tok * C + c] = args.apply_silu ? qwen4_silu(acc) : acc;
        if (tok + 1u < args.n_tokens) {
            device float *sd = snap_state + (uint64_t)tok * snap_stride;
            for (uint t = 0; t + 1 < K; t++) sd[t * C + c] = win[t];
        }
    }
    for (uint t = 0; t + 1 < K; t++) state[t * C + c] = win[t];
}

struct ds4_metal_args_qwen4_gdn_prep {
    uint32_t n_tokens;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
};

/* After the conv: L2-normalize each q and k head (q also scaled by
 * 1/sqrt(D)), turn the alpha/beta projections into the decay g =
 * exp(ssm_a * softplus(a + dt_bias)) and beta = sigmoid(b).  One simdgroup
 * per (token, k-head); the v-head scalars are handled by the first head. */
kernel void kernel_qwen4_gdn_prep(
        constant ds4_metal_args_qwen4_gdn_prep & args,
        device float       *qkv,      /* [T][2*Hk*D + Hv*D], conv output, q/k normalized in place */
        device float       *a,        /* [T][Hv]: alpha in, g out */
        device float       *b,        /* [T][Hv]: b in, beta out */
        device const float *ssm_a,    /* [Hv] = -exp(A_log) */
        device const float *dt_bias,  /* [Hv] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_k_head || tok >= args.n_tokens) return;
    const uint D = args.head_dim;
    const uint npt = D / 32;
    const uint conv_dim = 2 * args.n_k_head * D + args.n_v_head * D;
    device float *q = qkv + (uint64_t)tok * conv_dim + h * D + tiisg * npt;
    device float *k = q + args.n_k_head * D;

    float sq = 0.0f, sk = 0.0f;
    for (uint i = 0; i < npt; i++) {
        sq += q[i] * q[i];
        sk += k[i] * k[i];
    }
    sq = simd_sum(sq);
    sk = simd_sum(sk);
    const float qs = rsqrt(sq + 1e-6f) * rsqrt((float)D);
    const float ks = rsqrt(sk + 1e-6f);
    for (uint i = 0; i < npt; i++) {
        q[i] *= qs;
        k[i] *= ks;
    }
    if (h == 0) {
        device float *ga = a + (uint64_t)tok * args.n_v_head;
        device float *gb = b + (uint64_t)tok * args.n_v_head;
        for (uint j = tiisg; j < args.n_v_head; j += 32) {
            ga[j] = exp(ssm_a[j] * qwen4_softplus(ga[j] + dt_bias[j]));
            gb[j] = qwen4_sigmoid(gb[j]);
        }
    }
}

struct ds4_metal_args_qwen4_gdn_scan {
    uint32_t n_tokens;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
    uint32_t snap_tok;     /* copy the state after this token into snap_state (UINT32_MAX: never) */
    uint32_t snap2_tok;    /* second snapshot token (depth-3 MTP; UINT32_MAX: never) */
    uint32_t snap3_tok;    /* third snapshot token (depth-4 MTP; UINT32_MAX: never) */
    uint32_t pad2;
};

/* Sequential gated delta scan.  One simdgroup per (v-head, dv) state row;
 * lane j owns S[dk = j*npt .. +npt-1] in registers for the whole token
 * loop.  Value head h reads key head h % Hk (tiled GGUF order).  Per token:
 * S *= g, u = S k, delta = beta (v - u), S += k delta, o = S q. */
kernel void kernel_qwen4_gdn_scan(
        constant ds4_metal_args_qwen4_gdn_scan & args,
        device const float *qkv,      /* [T][2*Hk*D + Hv*D], q/k normalized */
        device const float *ga,       /* [T][Hv] decay g */
        device const float *gb,       /* [T][Hv] beta */
        device float       *state,    /* [Hv][D][D] as [dv][dk] */
        device float       *out,      /* [T][Hv*D] */
        device float       *snap_state,
        device float       *snap2_state,
        device float       *snap3_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dv = tgpig.x;
    const uint h = tgpig.y;
    if (dv >= args.head_dim || h >= args.n_v_head) return;
    const uint D = args.head_dim;
    const uint npt = D / 32;
    const uint dk0 = tiisg * npt;
    const uint kh = h % args.n_k_head;
    const uint conv_dim = 2 * args.n_k_head * D + args.n_v_head * D;

    float s[4];
    device float *srow = state + ((uint64_t)h * D + dv) * D + dk0;
    device float *snaprow = snap_state + ((uint64_t)h * D + dv) * D + dk0;
    device float *snap2row = snap2_state + ((uint64_t)h * D + dv) * D + dk0;
    device float *snap3row = snap3_state + ((uint64_t)h * D + dv) * D + dk0;
    for (uint i = 0; i < npt; i++) s[i] = srow[i];

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        if (args.pad2 == 1u && tok == 2u) {
            for (uint i = 0; i < npt; i++) s[i] = snaprow[i];
        }
        device const float *q = qkv + (uint64_t)tok * conv_dim + kh * D + dk0;
        device const float *k = q + args.n_k_head * D;
        device const float *v = qkv + (uint64_t)tok * conv_dim + 2 * args.n_k_head * D + h * D;
        const float g = ga[(uint64_t)tok * args.n_v_head + h];
        const float beta = gb[(uint64_t)tok * args.n_v_head + h];

        float u = 0.0f;
        for (uint i = 0; i < npt; i++) {
            s[i] *= g;
            u += s[i] * k[i];
        }
        u = simd_sum(u);
        const float delta = (v[dv] - u) * beta;
        float o = 0.0f;
        for (uint i = 0; i < npt; i++) {
            s[i] += k[i] * delta;
            o += s[i] * q[i];
        }
        o = simd_sum(o);
        if (tiisg == 0) out[((uint64_t)tok * args.n_v_head + h) * D + dv] = o;
        if (args.pad2 == 2u) {
            if (tok + 1u < args.n_tokens) {
                const uint64_t state_elems = (uint64_t)args.n_v_head * D * D;
                device float *ms = snaprow + (uint64_t)tok * state_elems;
                for (uint i = 0; i < npt; i++) ms[i] = s[i];
            }
        } else {
            if (tok == args.snap_tok) {
                for (uint i = 0; i < npt; i++) snaprow[i] = s[i];
            }
            if (tok == args.snap2_tok) {
                for (uint i = 0; i < npt; i++) snap2row[i] = s[i];
            }
            if (tok == args.snap3_tok) {
                for (uint i = 0; i < npt; i++) snap3row[i] = s[i];
            }
        }
    }
    for (uint i = 0; i < npt; i++) srow[i] = s[i];
}

/* Prefill scan for head_dim 128: one simdgroup per (v-head, 4 consecutive dv
 * rows), so k/q/g/beta are loaded once per four state rows and the eight
 * reductions per token overlap.  Same math and state layout as above. */
kernel void kernel_qwen4_gdn_scan_r4(
        constant ds4_metal_args_qwen4_gdn_scan & args,
        device const float *qkv,
        device const float *ga,
        device const float *gb,
        device float       *state,
        device float       *out,
        device float       *snap_state,
        device float       *snap2_state,
        device float       *snap3_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dv0 = tgpig.x * 4;
    const uint h = tgpig.y;
    if (dv0 >= args.head_dim || h >= args.n_v_head) return;
    const uint D = 128, dk0 = tiisg * 4;
    const uint kh = h % args.n_k_head;
    const uint conv_dim = 2 * args.n_k_head * D + args.n_v_head * D;

    float4 s[4];
    device float *srow = state + ((uint64_t)h * D + dv0) * D + dk0;
    device float *snaprow = snap_state + ((uint64_t)h * D + dv0) * D + dk0;
    device float *snap2row = snap2_state + ((uint64_t)h * D + dv0) * D + dk0;
    device float *snap3row = snap3_state + ((uint64_t)h * D + dv0) * D + dk0;
    for (uint r = 0; r < 4; r++) s[r] = *(device const float4 *)(srow + r * D);

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        if (args.pad2 == 1u && tok == 2u) {
            for (uint r = 0; r < 4; r++) s[r] = *(device const float4 *)(snaprow + r * D);
        }
        device const float *base = qkv + (uint64_t)tok * conv_dim;
        const float4 q = *(device const float4 *)(base + kh * D + dk0);
        const float4 k = *(device const float4 *)(base + (args.n_k_head + kh) * D + dk0);
        const float4 v = *(device const float4 *)(base + 2 * args.n_k_head * D + h * D + dv0);
        const float g = ga[(uint64_t)tok * args.n_v_head + h];
        const float beta = gb[(uint64_t)tok * args.n_v_head + h];
        float u[4], o[4];
        for (uint r = 0; r < 4; r++) { s[r] *= g; u[r] = dot(s[r], k); }
        for (uint r = 0; r < 4; r++) u[r] = simd_sum(u[r]);
        for (uint r = 0; r < 4; r++) { s[r] += k * ((v[r] - u[r]) * beta); o[r] = dot(s[r], q); }
        for (uint r = 0; r < 4; r++) o[r] = simd_sum(o[r]);
        if (tiisg == 0) {
            *(device float4 *)(out + ((uint64_t)tok * args.n_v_head + h) * D + dv0) = float4(o[0], o[1], o[2], o[3]);
        }
        if (args.pad2 == 2u && tok + 1u < args.n_tokens) {
            const uint64_t state_elems = (uint64_t)args.n_v_head * D * D;
            device float *mrow = snap_state + (uint64_t)tok * state_elems + ((uint64_t)h * D + dv0) * D + dk0;
            for (uint r = 0; r < 4; r++) *(device float4 *)(mrow + r * D) = s[r];
        } else {
            if (tok == args.snap_tok) {
                for (uint r = 0; r < 4; r++) *(device float4 *)(snaprow + r * D) = s[r];
            }
            if (tok == args.snap2_tok) {
                for (uint r = 0; r < 4; r++) *(device float4 *)(snap2row + r * D) = s[r];
            }
            if (tok == args.snap3_tok) {
                for (uint r = 0; r < 4; r++) *(device float4 *)(snap3row + r * D) = s[r];
            }
        }
    }
    for (uint r = 0; r < 4; r++) *(device float4 *)(srow + r * D) = s[r];
}

struct ds4_metal_args_qwen4_gdn_out {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t head_dim;
    float    eps;
};

/* Per-head RMSNorm of the scan output, scaled by ssm_norm and gated by
 * sigmoid(z). */
kernel void kernel_qwen4_gdn_out(
        constant ds4_metal_args_qwen4_gdn_out & args,
        device float       *o,        /* [T][H*D], in place */
        device const float *z,        /* [T][H*D] */
        device const float *weight,   /* [D] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens) return;
    const uint D = args.head_dim;
    const uint npt = D / 32;
    const uint64_t base = ((uint64_t)tok * args.n_head + h) * D + tiisg * npt;
    float ss = 0.0f;
    for (uint i = 0; i < npt; i++) ss += o[base + i] * o[base + i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / (float)D + args.eps);
    for (uint i = 0; i < npt; i++) {
        o[base + i] = o[base + i] * r * weight[tiisg * npt + i] * qwen4_sigmoid(z[base + i]);
    }
}

/* Variant with SiLU(z) gate for Qwen3.5 / Qwen3.8-27B / Darkstar-27B GDN prefill. */
kernel void kernel_qwen4_gdn_out_silu(
        constant ds4_metal_args_qwen4_gdn_out & args,
        device float       *o,        /* [T][H*D], in place */
        device const float *z,        /* [T][H*D] */
        device const float *weight,   /* [D] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens) return;
    const uint D = args.head_dim;
    const uint npt = D / 32;
    const uint64_t base = ((uint64_t)tok * args.n_head + h) * D + tiisg * npt;
    float ss = 0.0f;
    for (uint i = 0; i < npt; i++) ss += o[base + i] * o[base + i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / (float)D + args.eps);
    for (uint i = 0; i < npt; i++) {
        const float zv = z[base + i];
        o[base + i] = o[base + i] * r * weight[tiisg * npt + i] * (zv * qwen4_sigmoid(zv));
    }
}

/* --- PLE ---------------------------------------------------------------- */

struct ds4_metal_args_qwen4_ple_gate {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    float    eps;
};

/* Per token: grouped norms of the projected n-gram key and of the residual,
 * per-stream signed-sqrt sigmoid gate, gated value (kept raw for the
 * residual) and its grouped norm (conv input). */
kernel void kernel_qwen4_ple_gate(
        constant ds4_metal_args_qwen4_ple_gate & args,
        device const float *R,          /* [T][hc*E] */
        device const float *key,        /* [T][hc*E] raw key projection */
        device const float *value,      /* [T][E] */
        device const float *g_key,      /* [hc*E] */
        device const float *g_query,    /* [hc*E] */
        device const float *g_conv,     /* [hc*E] */
        device float       *gated,      /* [T][hc*E] */
        device float       *normed,     /* [T][hc*E] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint E = args.n_embd;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    threadgroup float red[3][32];

    for (uint s = 0; s < args.n_hc; s++) {
        device const float *kr = key + ((uint64_t)tok * args.n_hc + s) * E;
        device const float *rr = R + ((uint64_t)tok * args.n_hc + s) * E;
        device const float *gk = g_key + s * E;
        device const float *gq = g_query + s * E;
        float sk = 0.0f, sr = 0.0f;
        for (uint i = tid; i < E; i += nth) {
            sk += kr[i] * kr[i];
            sr += rr[i] * rr[i];
        }
        sk = simd_sum(sk);
        sr = simd_sum(sr);
        if (tiisg == 0) { red[0][sgitg] = sk; red[1][sgitg] = sr; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tk = 0.0f, tr = 0.0f;
        for (uint g = 0; g < nsg; g++) { tk += red[0][g]; tr += red[1][g]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ik = rsqrt(tk / (float)E + args.eps);
        const float ir = rsqrt(tr / (float)E + args.eps);
        float dot = 0.0f;
        for (uint i = tid; i < E; i += nth) dot += (kr[i] * ik * gk[i]) * (rr[i] * ir * gq[i]);
        dot = simd_sum(dot);
        if (tiisg == 0) red[2][sgitg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float td = 0.0f;
        for (uint g = 0; g < nsg; g++) td += red[2][g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gsc = td * rsqrt((float)E);
        const float mag = sqrt(max(fabs(gsc), 1e-6f));
        gsc = qwen4_sigmoid(gsc > 0.0f ? mag : (gsc < 0.0f ? -mag : 0.0f));

        device float *gd = gated + ((uint64_t)tok * args.n_hc + s) * E;
        device const float *val = value + (uint64_t)tok * E;
        float sg = 0.0f;
        for (uint i = tid; i < E; i += nth) {
            const float v = gsc * val[i];
            gd[i] = v;
            sg += v * v;
        }
        sg = simd_sum(sg);
        if (tiisg == 0) red[0][sgitg] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tg = 0.0f;
        for (uint g = 0; g < nsg; g++) tg += red[0][g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ig = rsqrt(tg / (float)E + args.eps);
        device float *nd = normed + ((uint64_t)tok * args.n_hc + s) * E;
        device const float *gc = g_conv + s * E;
        for (uint i = tid; i < E; i += nth) nd[i] = gd[i] * ig * gc[i];
    }
}

struct ds4_metal_args_qwen4_ple_conv {
    uint32_t n_tokens;
    uint32_t n_channels;
    uint32_t conv_kernel;
    uint32_t dilation;
    uint32_t weight_f16;   /* taps stored as half */
    uint32_t snap_tok;     /* copy the history after this token into snap_history */
    uint32_t snap2_tok;    /* second snapshot token (depth-3 MTP; UINT32_MAX: never) */
    uint32_t snap3_tok;    /* third snapshot token (depth-4 MTP; UINT32_MAX: never) */
};

/* R += gated + silu(dilated depthwise conv of normed).  history holds the
 * (K-1)*dilation previous normed rows oldest first and is advanced.  One
 * thread per channel, tokens sequential. */
kernel void kernel_qwen4_ple_conv(
        constant ds4_metal_args_qwen4_ple_conv & args,
        device float       *R,          /* [T][C] */
        device const float *gated,      /* [T][C] */
        device const float *normed,     /* [T][C] */
        device float       *history,    /* [(K-1)*dil][C] */
        device const char  *weight,     /* [C][K] taps, f32 or f16 */
        device float       *snap_history,
        device float       *snap2_history,
        device float       *snap3_history,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint c = tgpig.x * ntg.x + tid;
    if (c >= args.n_channels) return;
    const uint C = args.n_channels;
    const uint K = args.conv_kernel;
    const uint dil = args.dilation;
    const uint H = (K - 1) * dil;   /* <= 9 */

    float hist[9];
    for (uint t = 0; t < H; t++) hist[t] = history[t * C + c];
    const bool w_f16 = (args.weight_f16 & 1u) != 0u;
    const bool tree_branch = (args.weight_f16 & 2u) != 0u;
    float taps[4];
    for (uint t = 0; t < K; t++) taps[t] = (w_f16 ? (float)((device const half *)weight)[c * K + t] : ((device const float *)weight)[c * K + t]);

    for (uint tok = 0; tok < args.n_tokens; tok++) {
        if (tree_branch && tok == 2u) {
            for (uint t = 0; t < H; t++) hist[t] = snap_history[t * C + c];
        }
        const float cur = normed[tok * C + c];
        float acc = taps[K - 1] * cur;
        for (uint k = 0; k + 1 < K; k++) acc += taps[k] * hist[H - (K - 1 - k) * dil];
        for (uint t = 0; t + 1 < H; t++) hist[t] = hist[t + 1];
        hist[H - 1] = cur;
        R[tok * C + c] += gated[tok * C + c] + qwen4_silu(acc);
        if ((args.weight_f16 & 4u) != 0u) {
            if (tok + 1u < args.n_tokens) {
                device float *ms = snap_history + (uint64_t)tok * (uint64_t)H * C;
                for (uint t = 0; t < H; t++) ms[t * C + c] = hist[t];
            }
        } else {
            if (tok == args.snap_tok) {
                for (uint t = 0; t < H; t++) snap_history[t * C + c] = hist[t];
            }
            if (tok == args.snap2_tok) {
                for (uint t = 0; t < H; t++) snap2_history[t * C + c] = hist[t];
            }
            if (tok == args.snap3_tok) {
                for (uint t = 0; t < H; t++) snap3_history[t * C + c] = hist[t];
            }
        }
    }
    for (uint t = 0; t < H; t++) history[t * C + c] = hist[t];
}

/* --- router ------------------------------------------------------------- */

struct ds4_metal_args_qwen4_router {
    uint32_t n_tokens;
    uint32_t n_expert;
    uint32_t n_used;
    uint32_t gate_type;    /* shared-expert gate row type; in_dim 0 disables */
    uint32_t in_dim;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

#define QWEN4_ROUTER_MAX_EXPERT 512
#define QWEN4_ROUTER_MAX_USED 16
#define QWEN4_ROUTER_LANE_MAX 2      /* experts per lane: 512 / (8 simdgroups * 32) */

/* softmax over the router logits, top-k by probability (lower index wins
 * ties), renormalized weights, plus the shared expert's gate logit (one row
 * dotted with x).  One 256-thread threadgroup per token; every lane keeps
 * its LANE_MAX logits in registers, each simdgroup ranks its own experts by
 * repeated simd argmax and simdgroup 0 merges the candidates. */
kernel void kernel_qwen4_router_topk(
        constant ds4_metal_args_qwen4_router & args,
        device const float *logits,     /* [T][n_expert] */
        device int32_t     *selected,   /* [T][n_used] */
        device float       *weights,    /* [T][n_used] */
        device const float *x,          /* [T][in_dim] */
        device const char  *w_gate,     /* [in_dim] shared gate row */
        device float       *shared_gate,/* [T] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint NE = args.n_expert;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    threadgroup float redf[32];
    threadgroup float redg[32];
    threadgroup float cand_v[8 * QWEN4_ROUTER_MAX_USED];
    threadgroup int cand_i[8 * QWEN4_ROUTER_MAX_USED];
    device const float *lg = logits + (uint64_t)tok * NE;
    /* shared gate logit: f32 rows as float4 over the whole threadgroup, other
     * types through the generic row dot on the last simdgroup */
    float gpart = 0.0f;
    if (args.in_dim && args.gate_type == 0 && (args.in_dim % 4) == 0) {
        device const float4 *w4 = (device const float4 *)w_gate;
        device const float4 *x4 = (device const float4 *)(x + (uint64_t)tok * args.in_dim);
        const uint n4 = args.in_dim / 4;
        float4 acc4 = 0.0f;
        for (uint i = tid; i < n4; i += nth) acc4 += w4[i] * x4[i];
        gpart = acc4.x + acc4.y + acc4.z + acc4.w;
        gpart = simd_sum(gpart);
    } else if (args.in_dim && sgitg == nsg - 1) {
        gpart = qwen4_row_dot(w_gate, x + (uint64_t)tok * args.in_dim, args.gate_type, args.in_dim, tiisg);
    }
    if (args.in_dim && tiisg == 0) redg[sgitg] = gpart;

    /* lane-owned logits: e = sgitg*32 + tiisg + 32*nsg*k */
    float mine[QWEN4_ROUTER_LANE_MAX];
    float mx = -3.0e38f;
    for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
        const uint e = (uint)sgitg * 32 + tiisg + 32 * nsg * k;
        mine[k] = e < NE ? lg[e] : -3.0e38f;
        mx = max(mx, mine[k]);
    }
    mx = simd_max(mx);
    if (tiisg == 0) redf[sgitg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = redf[0];
    for (uint g = 1; g < nsg; g++) mx = max(mx, redf[g]);
    if (args.in_dim && tid == 0) {
        float gl = 0.0f;
        for (uint g = 0; g < nsg; g++) gl += redg[g];
        shared_gate[tok] = gl;
    }
    float sum = 0.0f;
    for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
        const uint e = (uint)sgitg * 32 + tiisg + 32 * nsg * k;
        mine[k] = e < NE ? exp(mine[k] - mx) : -1.0f;
        if (e < NE) sum += mine[k];
    }
    sum = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) redf[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint g = 0; g < nsg; g++) sum += redf[g];
    const float inv = 1.0f / sum;
    for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) if (mine[k] >= 0.0f) mine[k] *= inv;

    /* local ranking per simdgroup */
    for (uint r = 0; r < args.n_used; r++) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
        for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
            if (mine[k] > bv) { bv = mine[k]; bi = (int)((uint)sgitg * 32 + tiisg + 32 * nsg * k); }
        }
        for (uint off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (tiisg == 0) { cand_v[sgitg * args.n_used + r] = bv; cand_i[sgitg * args.n_used + r] = bi; }
        for (uint k = 0; k < QWEN4_ROUTER_LANE_MAX; k++) {
            if ((int)((uint)sgitg * 32 + tiisg + 32 * nsg * k) == bi) mine[k] = -1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        const uint n_cand = nsg * args.n_used;
        float cv[4];
        int ci[4];
        for (uint j = 0; j < 4; j++) {
            const uint c = tiisg + 32 * j;
            cv[j] = c < n_cand ? cand_v[c] : -1.0f;
            ci[j] = c < n_cand ? cand_i[c] : 0x7fffffff;
        }
        float wsum = 0.0f;
        for (uint r = 0; r < args.n_used; r++) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
            for (uint j = 0; j < 4; j++) {
                if (cv[j] > bv || (cv[j] == bv && ci[j] < bi)) { bv = cv[j]; bi = ci[j]; }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            for (uint j = 0; j < 4; j++) if (ci[j] == bi) cv[j] = -1.0f;
            if (tiisg == 0) {
                selected[(uint64_t)tok * args.n_used + r] = bi;
                weights[(uint64_t)tok * args.n_used + r] = bv;
            }
            wsum += bv;
        }
        if (tiisg < args.n_used) weights[(uint64_t)tok * args.n_used + tiisg] /= wsum;
    }
}

/* --- gated GQA attention + QSA indexer ---------------------------------- */

struct ds4_metal_args_qwen4_attn_prep {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_rot;
    uint32_t n_idx_head;
    uint32_t idx_dim;
    uint32_t pos0;
    uint32_t cache_cap;
    float    rope_base;
    float    eps;
    uint32_t pad0;
    float    rope_mscale;      /* YaRN magnitude scale on cos/sin (1 without) */
    float    rope_freq[32];    /* per-pair inverse frequencies (YaRN-adjusted) */
};

/* Interleaved multimodal NeoX rope: pair i takes the (t, h, w) position
 * component i % 3.  Text tokens carry one position in all three lanes. */
static inline void qwen4_rope_neox(thread float *x, uint n_rot, uint4 p3, constant float *freq, float mscale) {
    const uint nh = n_rot / 2;
    for (uint i = 0; i < nh; i++) {
        const uint m = i % 3;
        const uint pos = m == 0 ? p3.x : (m == 1 ? p3.y : p3.z);
        const float theta = (float)pos * freq[i];
        const float c = cos(theta) * mscale, s = sin(theta) * mscale;
        const float x0 = x[i], x1 = x[i + nh];
        x[i] = x0 * c - x1 * s;
        x[i + nh] = x0 * s + x1 * c;
    }
}

/* Per (token, head) simdgroup: RMSNorm + NeoX rope of one query head (from
 * the [q|gate] interleaved projection, gate copied out raw), of one kv head
 * (written to the f16 cache at pos0+tok) or of one indexer query head; the
 * raw indexer key is copied to its cache.  Heads are enumerated
 * q(0..H-1), k(H..H+Hkv-1), iq(H+Hkv..+Hi-1), ik(last). */
kernel void kernel_qwen4_attn_prep(
        constant ds4_metal_args_qwen4_attn_prep & args,
        device const float *qg,        /* [T][H*2*D] */
        device const float *kproj,     /* [T][Hkv*D] */
        device const float *vproj,     /* [T][Hkv*D] */
        device const float *iq,        /* [T][Hi*Di] */
        device const float *ik,        /* [T][Di] */
        device const float *g_q,       /* [D] */
        device const float *g_k,       /* [D] */
        device const float *g_iq,      /* [Di] */
        device float       *q_out,     /* [T][H*D] */
        device float       *gate_out,  /* [T][H*D] */
        device half        *k_cache,   /* [cap][Hkv*D] */
        device half        *v_cache,   /* [cap][Hkv*D] */
        device float       *iq_out,    /* [T][Hi*Di] */
        device float       *ik_cache,  /* [cap][Di] raw */
        device const uint4 *pos3,      /* [cap] rope positions (t, h, w) */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint slot = tgpig.x;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    const uint H = args.n_head, Hkv = args.n_head_kv, D = args.head_dim;
    const uint Hi = args.n_idx_head, Di = args.idx_dim;
    const uint pos = args.pos0 + tok;
    const uint4 p3 = pos3[pos];
    float v[8];   /* D/32 <= 8 */
    threadgroup float row[576];
    float tmp[64];

    if (slot < H) {
        const uint npt = D / 32;
        device const float *src = qg + ((uint64_t)tok * H + slot) * 2 * D;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)D + args.eps);
        for (uint i = 0; i < npt; i++) v[i] = v[i] * r * g_q[tiisg * npt + i];
        /* rope needs the pairs (i, i+n_rot/2): stage through threadgroup memory */
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
            qwen4_rope_neox(tmp, args.n_rot, p3, args.rope_freq, args.rope_mscale);
            for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float *dq = q_out + ((uint64_t)tok * H + slot) * D;
        device float *dg = gate_out + ((uint64_t)tok * H + slot) * D;
        for (uint i = 0; i < npt; i++) {
            dq[tiisg * npt + i] = row[tiisg * npt + i];
            dg[tiisg * npt + i] = src[D + tiisg * npt + i];
        }
        return;
    }
    if (slot < H + Hkv) {
        const uint h = slot - H;
        const uint npt = D / 32;
        device const float *src = kproj + ((uint64_t)tok * Hkv + h) * D;
        device const float *vs = vproj + ((uint64_t)tok * Hkv + h) * D;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)D + args.eps);
        for (uint i = 0; i < npt; i++) v[i] = v[i] * r * g_k[tiisg * npt + i];
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
            qwen4_rope_neox(tmp, args.n_rot, p3, args.rope_freq, args.rope_mscale);
            for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device half *dk = k_cache + ((uint64_t)pos * Hkv + h) * D;
        device half *dv = v_cache + ((uint64_t)pos * Hkv + h) * D;
        for (uint i = 0; i < npt; i++) {
            dk[tiisg * npt + i] = (half)row[tiisg * npt + i];
            dv[tiisg * npt + i] = (half)vs[tiisg * npt + i];
        }
        return;
    }
    if (slot < H + Hkv + Hi) {
        const uint h = slot - H - Hkv;
        const uint npt = Di / 32;
        device const float *src = iq + ((uint64_t)tok * Hi + h) * Di;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)Di + args.eps);
        for (uint i = 0; i < npt; i++) v[i] = v[i] * r * g_iq[tiisg * npt + i];
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
            qwen4_rope_neox(tmp, args.n_rot, p3, args.rope_freq, args.rope_mscale);
            for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float *dq = iq_out + ((uint64_t)tok * Hi + h) * Di;
        for (uint i = 0; i < npt; i++) dq[tiisg * npt + i] = row[tiisg * npt + i];
        return;
    }
    {
        const uint npt = Di / 32;
        device const float *src = ik + (uint64_t)tok * Di;
        device float *dst = ik_cache + (uint64_t)pos * Di;
        for (uint i = 0; i < npt; i++) dst[tiisg * npt + i] = src[tiisg * npt + i];
    }
}

/* Predictor catch-up rows need only K/V and raw indexer K caches. */
kernel void kernel_qwen4_attn_cache_prep(
        constant ds4_metal_args_qwen4_attn_prep & args,
        device const float *kproj,
        device const float *vproj,
        device const float *ik,
        device const float *g_k,
        device half *k_cache,
        device half *v_cache,
        device float *ik_cache,
        device const uint4 *pos3,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint slot = tgpig.x, tok = tgpig.y;
    if (tok >= args.n_tokens || slot > args.n_head_kv) return;
    const uint Hkv = args.n_head_kv, D = args.head_dim, Di = args.idx_dim;
    const uint pos = args.pos0 + tok;
    float v[8];
    threadgroup float row[576];
    float tmp[64];
    if (slot < Hkv) {
        const uint h = slot;
        const uint npt = D / 32;
        const uint4 p3 = pos3[pos];
        device const float *src = kproj + ((uint64_t)tok * Hkv + h) * D;
        device const float *vs = vproj + ((uint64_t)tok * Hkv + h) * D;
        float ss = 0.0f;
        for (uint i = 0; i < npt; i++) { v[i] = src[tiisg * npt + i]; ss += v[i] * v[i]; }
        ss = simd_sum(ss);
        const float r = rsqrt(ss / (float)D + args.eps);
        for (uint i = 0; i < npt; i++) v[i] = v[i] * r * g_k[tiisg * npt + i];
        for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
            qwen4_rope_neox(tmp, args.n_rot, p3, args.rope_freq, args.rope_mscale);
            for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device half *dk = k_cache + ((uint64_t)pos * Hkv + h) * D;
        device half *dv = v_cache + ((uint64_t)pos * Hkv + h) * D;
        for (uint i = 0; i < npt; i++) {
            dk[tiisg * npt + i] = (half)row[tiisg * npt + i];
            dv[tiisg * npt + i] = (half)vs[tiisg * npt + i];
        }
        return;
    }
    const uint npt = Di / 32;
    device const float *src = ik + (uint64_t)tok * Di;
    device float *dst = ik_cache + (uint64_t)pos * Di;
    for (uint i = 0; i < npt; i++) dst[tiisg * npt + i] = src[tiisg * npt + i];
}

struct ds4_metal_args_qwen4_idx_block {
    uint32_t block0;      /* first block to (re)build */
    uint32_t n_blocks;
    uint32_t ratio;
    uint32_t idx_dim;
    uint32_t n_rot;
    float    rope_base;
    float    eps;
    uint32_t pad0;
    float    rope_mscale;
    float    rope_freq[32];
};

/* Block key b: mean of its ratio raw indexer keys, RMSNorm (gamma), NeoX
 * rope at the block's first token position.  One simdgroup per block. */
kernel void kernel_qwen4_idx_block_key(
        constant ds4_metal_args_qwen4_idx_block & args,
        device const float *ik_cache,   /* [cap][Di] */
        device const float *g_ik,       /* [Di] */
        device const uint4 *pos3,       /* [cap] */
        device half        *block_key,  /* [n_blocks_cap][Di] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint b = args.block0 + tgpig.x;
    if (tgpig.x >= args.n_blocks) return;
    const uint Di = args.idx_dim;
    const uint npt = Di / 32;
    float v[4];
    float tmp[64];
    threadgroup float row[128];
    for (uint i = 0; i < npt; i++) {
        float acc = 0.0f;
        for (uint t = 0; t < args.ratio; t++) {
            const uint src_t = (args.pad0 != 0u && t + 1u == args.ratio) ? (t + 1u) : t;
            acc += ik_cache[((uint64_t)b * args.ratio + src_t) * Di + tiisg * npt + i];
        }
        v[i] = acc / (float)args.ratio;
    }
    float ss = 0.0f;
    for (uint i = 0; i < npt; i++) ss += v[i] * v[i];
    ss = simd_sum(ss);
    const float r = rsqrt(ss / (float)Di + args.eps);
    for (uint i = 0; i < npt; i++) row[tiisg * npt + i] = v[i] * r * g_ik[tiisg * npt + i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        for (uint i = 0; i < args.n_rot; i++) tmp[i] = row[i];
        qwen4_rope_neox(tmp, args.n_rot, pos3[b * args.ratio], args.rope_freq, args.rope_mscale);
        for (uint i = 0; i < args.n_rot; i++) row[i] = tmp[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half *dst = block_key + (uint64_t)(b + (args.pad0 != 0u ? 1u : 0u)) * Di;
    for (uint i = 0; i < npt; i++) dst[tiisg * npt + i] = (half)row[tiisg * npt + i];
}

struct ds4_metal_args_qwen4_idx_score {
    uint32_t n_tokens;
    uint32_t n_blocks;    /* scored per token: blocks < n_visible(tok) */
    uint32_t n_idx_head;
    uint32_t idx_dim;
    uint32_t pos0;
    uint32_t ratio;
    uint32_t pad0;
    uint32_t pad1;
};

/* score[tok][b] = sum over indexer heads of relu(q_h . key_b); blocks not
 * yet complete for the token's position score -inf.  One lane per block. */
kernel void kernel_qwen4_idx_score(
        constant ds4_metal_args_qwen4_idx_score & args,
        device const float *iq,          /* [T][Hi*Di] */
        device const half  *block_key,   /* [n_blocks][Di] */
        device float       *score,       /* [T][n_blocks] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint b = tgpig.x * ntg.x + tid;
    const uint tok = tgpig.y;
    if (b >= args.n_blocks || tok >= args.n_tokens) return;
    const uint Di = args.idx_dim;
    const bool is_sib = (args.pad0 != 0xFFFFFFFFu && tok == args.pad0);
    const uint lpos = is_sib ? (args.pos0 + tok - 1u) : (args.pos0 + tok);
    const uint visible = (lpos + 1u) / args.ratio;
    if (b >= visible) {
        score[(uint64_t)tok * args.n_blocks + b] = -3.0e38f;
        return;
    }
    const uint kb = (is_sib && args.pad1 != 0xFFFFFFFFu && b == args.pad1) ? (b + 1u) : b;
    device const half *key = block_key + (uint64_t)kb * Di;
    device const float *q = iq + (uint64_t)tok * args.n_idx_head * Di;
    float sum = 0.0f;
    for (uint h = 0; h < args.n_idx_head; h++) {
        float dot = 0.0f;
        for (uint d = 0; d < Di; d++) dot += q[h * Di + d] * (float)key[d];
        sum += max(dot, 0.0f);
    }
    score[(uint64_t)tok * args.n_blocks + b] = sum;
}

/* Matrix-unit block scorer for 4 heads x 128 dims: a threadgroup scores 16
 * tokens x 64 blocks.  Per K half the 64 keys and the 64 query rows (16
 * tokens x 4 heads, rounded to half, stored transposed) are staged so both
 * operands load straight; each simdgroup accumulates a 32 x 32 quarter of
 * the blocks x rows product, then the relu'd head rows are summed per
 * token.  Same output as kernel_qwen4_idx_score. */
kernel void kernel_qwen4_idx_score_mm(
        constant ds4_metal_args_qwen4_idx_score & args,
        device const float *iq,          /* [T][4*128] */
        device const half  *block_key,   /* [n_blocks][128] */
        device float       *score,       /* [T][n_blocks] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint b0 = tgpig.x * 64, t0 = tgpig.y * 16;
    if (b0 >= args.n_blocks || t0 >= args.n_tokens) return;
    threadgroup uint4 buf[1040];
    threadgroup half *Bk = (threadgroup half *)buf;          /* [block][k half] */
    threadgroup half *Qt = Bk + 64 * 64;                     /* [k half][row], stride 66 */
    threadgroup float *C = (threadgroup float *)buf;         /* [row][block] after the loop */
    const uint sb = (sgitg >> 1) * 32, sr = (sgitg & 1) * 32;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; i++) for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < 128; k0 += 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 64 * 8; i += 128) {
            const uint blk = i >> 3, seg = i & 7, gb = b0 + blk;
            const uint4 v = gb < args.n_blocks ? ((device const uint4 *)(block_key + (uint64_t)gb * 128 + k0))[seg] : uint4(0u);
            ((threadgroup uint4 *)(Bk + blk * 64))[seg] = v;
        }
        for (uint i = tid; i < 64 * 64; i += 128) {
            const uint kx = i >> 6, r = i & 63, tok = t0 + (r >> 2), h = r & 3;
            Qt[kx * 66 + r] = tok < args.n_tokens ? (half)iq[(uint64_t)tok * 512 + h * 128 + k0 + kx] : (half)0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 a[4], b[4];
            for (uint i = 0; i < 4; i++) simdgroup_load(a[i], Bk + (sb + i * 8) * 64 + kk, 64, 0, false);
            for (uint j = 0; j < 4; j++) simdgroup_load(b[j], Qt + kk * 66 + sr + j * 8, 66, 0, false);
            for (uint i = 0; i < 4; i++) {
                for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4; i++) {
        for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], C + (sr + j * 8) * 64 + sb + i * 8, 64, 0, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * 64; i += 128) {
        const uint lt = i >> 6, lb = i & 63, tok = t0 + lt, gb = b0 + lb;
        if (tok >= args.n_tokens || gb >= args.n_blocks) continue;
        const uint visible = (args.pos0 + tok + 1) / args.ratio;
        float sum = -3.0e38f;
        if (gb < visible) {
            sum = 0.0f;
            for (uint h = 0; h < 4; h++) sum += max(C[(lt * 4 + h) * 64 + lb], 0.0f);
        }
        score[(uint64_t)tok * args.n_blocks + gb] = sum;
    }
}

struct ds4_metal_args_qwen4_idx_select {
    uint32_t n_tokens;
    uint32_t n_blocks;    /* row stride of score */
    uint32_t top_k;
    uint32_t pad0;
};

/* Exact top-k per token row without sorting: scores are >= 0 or -inf, so
 * their float bits order them and a 4-pass radix select over 8-bit digits
 * finds the k-th largest key and how many of its equals to take.  The gather
 * then keeps every block above that key and, among equals, the lowest block
 * indices (invisible blocks score -inf and sit above every visible one, so
 * they never win a tie).  One threadgroup per token; blocks above the key
 * come out in ascending block order, the equals after them. */
kernel void kernel_qwen4_idx_select(
        constant ds4_metal_args_qwen4_idx_select & args,
        device const float *score,     /* [T][n_blocks] */
        device int32_t     *sel,       /* [T][top_k] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const uint nth = ntg.x;
    device const float *row = score + (uint64_t)tok * args.n_blocks;
    device int32_t *out = sel + (uint64_t)tok * args.top_k;
    const uint n = args.n_blocks;
    threadgroup atomic_uint hist[256];
    threadgroup uint scan[32];
    threadgroup uint found[2];
    uint prefix = 0, need = args.top_k;
    for (uint pass = 0; pass < 4; pass++) {
        const uint shift = 24 - 8 * pass;
        const uint mask_hi = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (uint i = tid; i < 256; i += nth) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* 16 loads per thread in flight before the counting */
        for (uint b = tid; b < n; b += 16u * nth) {
            float v[16];
            for (uint u = 0; u < 16; u++) { const uint i = b + u * nth; v[u] = i < n ? row[i] : -1.0f; }
            for (uint u = 0; u < 16; u++) {
                if (b + u * nth >= n) break;
                const uint key = as_type<uint>(max(v[u], 0.0f));
                if ((key & mask_hi) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* suffix sums from the top digit down: the first 256 threads hold one
         * digit each, higher threads contribute zeros */
        const uint c = tid < 256 ? atomic_load_explicit(&hist[255 - tid], memory_order_relaxed) : 0u;
        const uint p = simd_prefix_inclusive_sum(c);
        if (tiisg == 31 && sgitg < 8) scan[sgitg] = p;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            uint above = p - c;                     /* elements in digits above this one */
            for (uint g = 0; g < sgitg; g++) above += scan[g];
            if (above < need && above + c >= need) {
                found[0] = prefix | ((255u - tid) << shift);
                found[1] = need - above;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = found[0]; need = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* gather: contiguous chunk per thread, ranks by exclusive scan */
    const uint chunk = (n + nth - 1) / nth;
    const uint b0 = min((uint)tid * chunk, n), b1 = min(b0 + chunk, n);
    uint n_gt = 0, n_eq = 0;
    for (uint b = b0; b < b1; b += 8) {
        float v[8];
        for (uint u = 0; u < 8; u++) v[u] = b + u < b1 ? row[b + u] : -1.0f;
        for (uint u = 0; u < 8 && b + u < b1; u++) {
            const uint key = as_type<uint>(max(v[u], 0.0f));
            n_gt += key > prefix; n_eq += key == prefix;
        }
    }
    uint r_gt, r_eq;
    for (uint which = 0; which < 2; which++) {
        const uint v = which == 0 ? n_gt : n_eq;
        const uint p = simd_prefix_exclusive_sum(v);
        if (tiisg == 31) scan[sgitg] = p + v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint nsg = (nth + 31) / 32;
            const uint sv = tiisg < nsg ? scan[tiisg] : 0u;
            const uint sp = simd_prefix_exclusive_sum(sv);
            if (tiisg < nsg) scan[tiisg] = sp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (which == 0) r_gt = p + scan[sgitg]; else r_eq = p + scan[sgitg];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint eq_base = args.top_k - need;
    for (uint b = b0; b < b1; b += 8) {
        float v[8];
        for (uint u = 0; u < 8; u++) v[u] = b + u < b1 ? row[b + u] : -1.0f;
        for (uint u = 0; u < 8 && b + u < b1; u++) {
            const uint key = as_type<uint>(max(v[u], 0.0f));
            if (key > prefix) out[r_gt++] = (int32_t)(b + u);
            else if (key == prefix) { if (r_eq < need) out[eq_base + r_eq] = (int32_t)(b + u); r_eq++; }
        }
    }
}

struct ds4_metal_args_qwen4_idx_expand {
    uint32_t n_tokens;
    uint32_t n_sel_blocks;   /* k_eff */
    uint32_t ratio;
    uint32_t pos0;
    uint32_t sel_stride;     /* row stride of sel_tokens */
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

/* Selected blocks -> token list (block tokens, then the incomplete tail up
 * to and including the query position); n_sel[tok] gets the count.  The
 * host only routes tokens with more complete blocks than the budget here. */
kernel void kernel_qwen4_idx_expand(
        constant ds4_metal_args_qwen4_idx_expand & args,
        device const int32_t *sel_blocks,   /* [T][n_sel_blocks] */
        device int32_t       *sel_tokens,   /* [T][sel_stride] */
        device uint32_t      *n_sel,        /* [T] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint tok = tgpig.x;
    if (tok >= args.n_tokens) return;
    const bool is_sib = (args.pad0 != 0xFFFFFFFFu && tok == args.pad0);
    const uint pos = is_sib ? (args.pos0 + tok - 1u) : (args.pos0 + tok);
    const uint n_blk = args.n_sel_blocks;
    const uint tail_start = ((pos + 1) / args.ratio) * args.ratio;
    device int32_t *dst = sel_tokens + (uint64_t)tok * args.sel_stride;
    device const int32_t *blk = sel_blocks + (uint64_t)tok * n_blk;
    for (uint i = tid; i < n_blk * args.ratio; i += ntg.x) {
        int32_t tidx = blk[i / args.ratio] * (int32_t)args.ratio + (int32_t)(i % args.ratio);
        if (is_sib && tidx == (int32_t)pos) tidx = (int32_t)(pos + 1u);
        dst[i] = tidx;
    }
    for (uint t = tail_start + tid; t <= pos; t += ntg.x) {
        int32_t tidx = (int32_t)t;
        if (is_sib && tidx == (int32_t)pos) tidx = (int32_t)(pos + 1u);
        dst[n_blk * args.ratio + (t - tail_start)] = tidx;
    }
    if (tid == 0) n_sel[tok] = n_blk * args.ratio + (pos + 1 - tail_start);
}

struct ds4_metal_args_qwen4_attn_decode {
    uint32_t n_tokens;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t pos0;        /* dense mode: token attends positions 0..pos0+tok */
    uint32_t use_sel;     /* 1: read sel_tokens/n_sel */
    uint32_t sel_stride;
    float    scale;
    uint32_t n_splits;    /* key ranges per (token, kv head); > 1 writes partials */
    uint32_t keys_per_split;
    uint32_t exact_rows;  /* use each row's one-token split plan */
    uint32_t pad1;
};

#define QWEN4_ATTN_NSG 6          /* simdgroups per threadgroup, each owning a slice of the q-head group */
#define QWEN4_ATTN_HPS 2          /* q heads per simdgroup: group <= NSG * HPS */
/* Two heads per simdgroup over six simdgroups: with three over four, the
 * decode tile took 1.6x as long on M5 (each head's arithmetic is unchanged;
 * only which simdgroup folds it moves). */

/* Decode attention for one (key split, kv head, token).  The simdgroups of
 * a threadgroup share the K/V rows but own disjoint query heads, so every
 * lane keeps at most HPS heads in registers; lane j owns dims j*NPT..+NPT-1
 * (NPT = D/32 is a template constant so the per-lane arrays stay in
 * registers).  With one split the gated output is written directly;
 * otherwise each head leaves (m, l, acc) partials for the merge kernel. */
template <uint NPT>
kernel void kernel_qwen4_attn_decode(
        constant ds4_metal_args_qwen4_attn_decode & args,
        device const float   *q,          /* [T][H*D] */
        device const float   *gate,       /* [T][H*D] */
        device const half    *k_cache,    /* [cap][Hkv*D] */
        device const half    *v_cache,    /* [cap][Hkv*D] */
        device const int32_t *sel_tokens, /* [T][sel_stride] */
        device const uint32_t *n_sel,     /* [T] */
        device float         *out,        /* [T][H*D] */
        device float         *part,       /* [T][Hkv][n_splits][group][2+D] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint split = tgpig.x;
    const uint kvh = tgpig.y;
    const uint tok = tgpig.z;
    if (split >= args.n_splits || kvh >= args.n_head_kv || tok >= args.n_tokens) return;
    const uint H = args.n_head, Hkv = args.n_head_kv;
    constexpr uint D = NPT * 32;
    const uint group = H / Hkv;
    const uint hps = (group + QWEN4_ATTN_NSG - 1) / QWEN4_ATTN_NSG;
    const uint g0 = (uint)sgitg * hps;
    if (g0 >= group) return;
    const uint ng = min(hps, group - g0);
    const bool sib = (args.pad1 != 0u && tok == 2u && !args.use_sel);
    const uint n = args.use_sel ? n_sel[tok] : (sib ? (args.pos0 + 2u) : (args.pos0 + tok + 1u));
    const uint split_basis = args.use_sel ? args.sel_stride : n;
    const uint row_splits = args.exact_rows
        ? min((split_basis + 31u) / 32u, args.n_splits)
        : args.n_splits;
    if (split >= row_splits) return;
    const uint row_keys_per_split = args.exact_rows
        ? (split_basis + row_splits - 1u) / row_splits
        : args.keys_per_split;
    const uint k0 = split * row_keys_per_split;
    const uint k1 = min(n, k0 + row_keys_per_split);
    device const int32_t *sel = sel_tokens + (uint64_t)tok * args.sel_stride;

    float qv[QWEN4_ATTN_HPS][NPT];
    float m[QWEN4_ATTN_HPS], l[QWEN4_ATTN_HPS], acc[QWEN4_ATTN_HPS][NPT];
#pragma unroll
    for (uint g = 0; g < QWEN4_ATTN_HPS; g++) {
        const uint h = kvh * group + g0 + min(g, ng - 1u);
        device const float *qh = q + ((uint64_t)tok * H + h) * D + tiisg * NPT;
#pragma unroll
        for (uint i = 0; i < NPT; i++) qv[g][i] = qh[i] * args.scale;
        m[g] = -3.0e38f;
        l[g] = 0.0f;
#pragma unroll
        for (uint i = 0; i < NPT; i++) acc[g][i] = 0.0f;
    }
    for (uint idx = k0; idx < k1; idx++) {
        const uint p = args.use_sel ? (uint)sel[idx] : ((sib && idx == args.pos0 + 1u) ? (args.pos0 + 2u) : idx);
        device const half *kr = k_cache + ((uint64_t)p * Hkv + kvh) * D + tiisg * NPT;
        device const half *vr = v_cache + ((uint64_t)p * Hkv + kvh) * D + tiisg * NPT;
        float kv[NPT], vv[NPT];
#pragma unroll
        for (uint i = 0; i < NPT; i++) { kv[i] = (float)kr[i]; vv[i] = (float)vr[i]; }
#pragma unroll
        for (uint g = 0; g < QWEN4_ATTN_HPS; g++) {
            if (g < ng) {
                float s = 0.0f;
#pragma unroll
                for (uint i = 0; i < NPT; i++) s += qv[g][i] * kv[i];
                s = simd_sum(s);
                const float m_new = max(m[g], s);
                const float corr = exp(m[g] - m_new);
                const float w = exp(s - m_new);
                l[g] = l[g] * corr + w;
#pragma unroll
                for (uint i = 0; i < NPT; i++) acc[g][i] = acc[g][i] * corr + w * vv[i];
                m[g] = m_new;
            }
        }
    }
#pragma unroll
    for (uint g = 0; g < QWEN4_ATTN_HPS; g++) {
        if (g >= ng) break;
        const uint h = kvh * group + g0 + g;
        if (row_splits == 1) {
            device float *dst = out + ((uint64_t)tok * H + h) * D + tiisg * NPT;
            device const float *gt = gate + ((uint64_t)tok * H + h) * D + tiisg * NPT;
            const float inv = l[g] > 0.0f ? 1.0f / l[g] : 0.0f;
#pragma unroll
            for (uint i = 0; i < NPT; i++) dst[i] = acc[g][i] * inv * qwen4_sigmoid(gt[i]);
        } else {
            device float *dst = part + ((((uint64_t)tok * Hkv + kvh) * args.n_splits + split) * group + g0 + g) * (2u + D);
            if (tiisg == 0) { dst[0] = m[g]; dst[1] = l[g]; }
#pragma unroll
            for (uint i = 0; i < NPT; i++) dst[2u + tiisg * NPT + i] = acc[g][i];
        }
    }
}

/* Merge the split partials of one (token, head) and apply the gate. */
template <uint NPT>
kernel void kernel_qwen4_attn_merge(
        constant ds4_metal_args_qwen4_attn_decode & args,
        device const float *part,
        device const float *gate,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens) return;
    const uint H = args.n_head, Hkv = args.n_head_kv;
    constexpr uint D = NPT * 32;
    const uint group = H / Hkv;
    const uint kvh = h / group, g = h % group;
    const uint ltok = (args.pad1 != 0u && tok == 2u && !args.use_sel) ? 1u : tok;
    const uint split_basis = args.use_sel ? args.sel_stride : args.pos0 + ltok + 1;
    const uint row_splits = args.exact_rows
        ? min((split_basis + 31u) / 32u, args.n_splits)
        : args.n_splits;
    if (row_splits == 1) return;
    const uint64_t stride = (uint64_t)group * (2u + D);
    device const float *base = part + (((uint64_t)tok * Hkv + kvh) * args.n_splits * group + g) * (2u + D);
    float mm = -3.0e38f;
    /* the maxima load sixteen at a time: one split per loop trip left each
     * load waiting on the previous max */
    for (uint s0 = 0; s0 < row_splits; s0 += 16u) {
        float pm[16];
        const uint n_round = min(16u, row_splits - s0);
        for (uint i = 0; i < 16u; i++) pm[i] = base[(s0 + min(i, n_round - 1u)) * stride];
        for (uint i = 0; i < n_round; i++) mm = max(mm, pm[i]);
    }
    float ll = 0.0f;
    float o[NPT];
#pragma unroll
    for (uint i = 0; i < NPT; i++) o[i] = 0.0f;
    for (uint s = 0; s < row_splits; s++) {
        device const float *p = base + s * stride;
        const float c = p[1] > 0.0f ? exp(p[0] - mm) : 0.0f;
        ll += p[1] * c;
#pragma unroll
        for (uint i = 0; i < NPT; i++) o[i] += p[2u + tiisg * NPT + i] * c;
    }
    const float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
    device float *dst = out + ((uint64_t)tok * H + h) * D + tiisg * NPT;
    device const float *gt = gate + ((uint64_t)tok * H + h) * D + tiisg * NPT;
#pragma unroll
    for (uint i = 0; i < NPT; i++) dst[i] = o[i] * inv * qwen4_sigmoid(gt[i]);
}

#define QWEN4_ATTN_INSTANCE(NPT_) \
template [[host_name("kernel_qwen4_attn_decode_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_decode<NPT_>(constant ds4_metal_args_qwen4_attn_decode &, device const float *, \
        device const float *, device const half *, device const half *, device const int32_t *, device const uint32_t *, \
        device float *, device float *, uint3, ushort, ushort); \
template [[host_name("kernel_qwen4_attn_merge_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_merge<NPT_>(constant ds4_metal_args_qwen4_attn_decode &, device const float *, \
        device const float *, device float *, uint3, ushort);
QWEN4_ATTN_INSTANCE(8)
QWEN4_ATTN_INSTANCE(4)
QWEN4_ATTN_INSTANCE(1)

/* Wide attention merge: 1 thread per head_dim (256/128 threads) + 16-split
 * prefetch. Bit-exact with kernel_qwen4_attn_merge (including exact_rows). */
template <uint NPT>
kernel void kernel_qwen4_attn_merge_wide(
        constant ds4_metal_args_qwen4_attn_decode & args,
        device const float *part,
        device const float *gate,
        device float       *out,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint D = NPT * 32;
    const uint h = tgpig.x;
    const uint tok = tgpig.y;
    if (h >= args.n_head || tok >= args.n_tokens || tid >= D) return;
    const uint H = args.n_head, Hkv = args.n_head_kv;
    const uint group = H / Hkv;
    const uint kvh = h / group, g = h % group;
    const uint ltok = (args.pad1 != 0u && tok == 2u && !args.use_sel) ? 1u : tok;
    const uint split_basis = args.use_sel ? args.sel_stride : args.pos0 + ltok + 1;
    const uint row_splits = args.exact_rows
        ? min((split_basis + 31u) / 32u, args.n_splits)
        : args.n_splits;
    if (row_splits == 1u) return;
    const uint64_t stride = (uint64_t)group * (2u + D);
    device const float *base = part + (((uint64_t)tok * Hkv + kvh) * args.n_splits * group + g) * (2u + D);
    float mm = -3.0e38f;
    for (uint s0 = 0; s0 < row_splits; s0 += 16u) {
        float pm[16];
        const uint n_round = min(16u, row_splits - s0);
        for (uint i = 0; i < 16u; i++) pm[i] = base[(s0 + min(i, n_round - 1u)) * stride];
        for (uint i = 0; i < n_round; i++) mm = max(mm, pm[i]);
    }
    float ll = 0.0f;
    float o = 0.0f;
    for (uint s0 = 0; s0 < row_splits; s0 += 16u) {
        float pm[16], pl[16], po[16];
        const uint n_round = min(16u, row_splits - s0);
        for (uint i = 0; i < 16u; i++) {
            device const float *p = base + (s0 + min(i, n_round - 1u)) * stride;
            pm[i] = p[0];
            pl[i] = p[1];
            po[i] = p[2u + tid];
        }
        for (uint i = 0; i < n_round; i++) {
            const float c = pl[i] > 0.0f ? exp(pm[i] - mm) : 0.0f;
            ll += pl[i] * c;
            o += po[i] * c;
        }
    }
    const float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
    const uint64_t at = ((uint64_t)tok * H + h) * D + tid;
    out[at] = o * inv * qwen4_sigmoid(gate[at]);
}

#define QWEN4_ATTN_MERGE_WIDE_INSTANCE(NPT_) \
template [[host_name("kernel_qwen4_attn_merge_wide_npt" #NPT_)]] \
kernel void kernel_qwen4_attn_merge_wide<NPT_>(constant ds4_metal_args_qwen4_attn_decode &, device const float *, \
        device const float *, device float *, uint3, ushort);
QWEN4_ATTN_MERGE_WIDE_INSTANCE(8)
QWEN4_ATTN_MERGE_WIDE_INSTANCE(4)

#define QWEN4_AMM_KT 16

/* Prefill attention on simdgroup matrices: one (kv head, token) per
 * threadgroup, the query heads of the group as two 8-row tiles, keys in
 * tiles of 16 staged from the selected positions (dense mode: every causal
 * position).  Simdgroup s owns row tile s & 1 and dim half s >> 1 (16
 * accumulators); the two simdgroups of a row tile each score one key half,
 * exchange the scores and run the same online softmax.  Same output as
 * kernel_qwen4_attn_decode without key splits, with the queries rounded to
 * half. */
kernel void kernel_qwen4_attn_mm(
        constant ds4_metal_args_qwen4_attn_decode & args,
        device const float   *q,          /* [T][H*D] */
        device const float   *gate,       /* [T][H*D] */
        device const half    *k_cache,    /* [cap][Hkv*D] */
        device const half    *v_cache,    /* [cap][Hkv*D] */
        device const int32_t *sel_tokens, /* [T][sel_stride] */
        device const uint32_t *n_sel,     /* [T] */
        device float         *out,        /* [T][H*D] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint kvh = tgpig.x, tok = tgpig.y;
    if (kvh >= args.n_head_kv || tok >= args.n_tokens) return;
    constexpr uint D = 256;
    const uint H = args.n_head, Hkv = args.n_head_kv, group = H / Hkv;
    const uint qpos = args.pos0 + tok;
    const uint n = args.use_sel ? n_sel[tok] : qpos + 1;
    device const int32_t *sel = sel_tokens + (uint64_t)tok * args.sel_stride;
    const uint rt = sgitg & 1u, dh = sgitg >> 1;
    const uint lr = tiisg >> 2, lc = (tiisg & 3u) * 4;   /* this lane's row and first of four key columns */

    threadgroup half KV[2 * QWEN4_AMM_KT * D];           /* keys, then values; the epilogue reuses it as floats */
    threadgroup half *Ks = KV, *Vs = KV + QWEN4_AMM_KT * D;
    threadgroup half Qs[16 * D];                          /* scaled queries as half */
    threadgroup float Sx[2][2][64];                       /* [row tile][key half] scores */
    threadgroup half  Ps[4][128];                         /* per simdgroup 8 x 16 probabilities */
    threadgroup float Dg[4][64];                          /* per simdgroup diagonal factors */
    threadgroup float Id[64];
    threadgroup int   kpos[QWEN4_AMM_KT];

    for (uint i = tid; i < 16 * D; i += 128) {
        const uint r = i / D, d = i % D;
        Qs[i] = r < group ? (half)(q[((uint64_t)tok * H + kvh * group + r) * D + d] * args.scale) : (half)0.0h;
    }
    if (tid < 64) Id[tid] = (tid >> 3) == (tid & 7u) ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 I;
    simdgroup_load(I, Id, 8, 0, false);
    simdgroup_float8x8 O[16];
#pragma unroll
    for (uint j = 0; j < 16; j++) O[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_row = -3.0e38f, l_row = 0.0f;

    for (uint t0 = 0; t0 < n; t0 += QWEN4_AMM_KT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < QWEN4_AMM_KT) {
            const uint idx = t0 + tid;
            const int p = idx < n ? (args.use_sel ? sel[idx] : (int)idx) : -1;
            kpos[tid] = p > (int)qpos ? -1 : p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   /* 16 rows of K and V, 64 bytes per thread each */
            const uint key = tid >> 3, seg = tid & 7u;
            const int p = kpos[key];
            const uint64_t row = ((uint64_t)max(p, 0) * Hkv + kvh) * D;
            device const uint4 *kr = (device const uint4 *)(k_cache + row) + seg * 4;
            device const uint4 *vr = (device const uint4 *)(v_cache + row) + seg * 4;
            threadgroup uint4 *kd = (threadgroup uint4 *)(Ks + key * D) + seg * 4;
            threadgroup uint4 *vd = (threadgroup uint4 *)(Vs + key * D) + seg * 4;
#pragma unroll
            for (uint u = 0; u < 4; u++) { kd[u] = p >= 0 ? kr[u] : uint4(0u); vd[u] = p >= 0 ? vr[u] : uint4(0u); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* scores of this row tile against key half dh, four independent chains */
        simdgroup_float8x8 S[4];
#pragma unroll
        for (uint i = 0; i < 4; i++) S[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
        for (uint kk = 0; kk < 8; kk++) {
#pragma unroll
            for (uint i = 0; i < 4; i++) {
                simdgroup_half8x8 Qt, Kt;
                simdgroup_load(Qt, Qs + (rt * 8) * D + (kk * 4 + i) * 8, D, 0, false);
                simdgroup_load(Kt, Ks + (dh * 8) * D + (kk * 4 + i) * 8, D, 0, true);
                simdgroup_multiply_accumulate(S[i], Qt, Kt, S[i]);
            }
        }
#pragma unroll
        for (uint i = 1; i < 4; i++) simdgroup_multiply_accumulate(S[0], I, S[i], S[0]);
        simdgroup_store(S[0], Sx[rt][dh], 8, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sv[4], pv[4];
        bool valid[4];
        float mx = -3.0e38f;
#pragma unroll
        for (uint c = 0; c < 4; c++) {
            const uint key = lc + c;
            valid[c] = kpos[key] >= 0;
            sv[c] = valid[c] ? Sx[rt][key >> 3][lr * 8 + (key & 7u)] : -3.0e38f;
            mx = max(mx, sv[c]);
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        const float m_new = max(m_row, mx);
        const float corr = exp(m_row - m_new);
        float rs = 0.0f;
#pragma unroll
        for (uint c = 0; c < 4; c++) {
            pv[c] = valid[c] ? exp(sv[c] - m_new) : 0.0f;
            rs += pv[c];
            Ps[sgitg][lr * 16 + lc + c] = (half)pv[c];
        }
        rs += simd_shuffle_xor(rs, 1);
        rs += simd_shuffle_xor(rs, 2);
        l_row = l_row * corr + rs;
        m_row = m_new;
        const bool rescale = simd_any(corr != 1.0f);
        if (rescale) {
            for (uint i = tiisg; i < 64; i += 32) Dg[sgitg][i] = (i >> 3) == (i & 7u) ? simd_shuffle(corr, (ushort)((i >> 3) * 4)) : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 Dm;
            simdgroup_load(Dm, Dg[sgitg], 8, 0, false);
#pragma unroll
            for (uint j = 0; j < 16; j++) { simdgroup_float8x8 t; simdgroup_multiply(t, Dm, O[j]); O[j] = t; }
        }
        simdgroup_half8x8 P0, P1;
        simdgroup_load(P0, Ps[sgitg], 16, 0, false);
        simdgroup_load(P1, Ps[sgitg] + 8, 16, 0, false);
#pragma unroll
        for (uint j = 0; j < 16; j++) {
            simdgroup_half8x8 V0, V1;
            simdgroup_load(V0, Vs + dh * 128 + j * 8, D, 0, false);
            simdgroup_load(V1, Vs + 8 * D + dh * 128 + j * 8, D, 0, false);
            simdgroup_multiply_accumulate(O[j], P0, V0, O[j]);
            simdgroup_multiply_accumulate(O[j], P1, V1, O[j]);
        }
    }

    /* normalize, then hand the tile to the epilogue through the K/V area */
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const float inv = l_row > 0.0f ? 1.0f / l_row : 0.0f;
        for (uint i = tiisg; i < 64; i += 32) Dg[sgitg][i] = (i >> 3) == (i & 7u) ? simd_shuffle(inv, (ushort)((i >> 3) * 4)) : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 Dm;
        simdgroup_load(Dm, Dg[sgitg], 8, 0, false);
        threadgroup float *Osc = (threadgroup float *)KV + (rt * 8) * D + dh * 128;
#pragma unroll
        for (uint j = 0; j < 16; j++) {
            simdgroup_float8x8 t;
            simdgroup_multiply(t, Dm, O[j]);
            simdgroup_store(t, Osc + j * 8, D, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * D; i += 128) {
        const uint r = i / D, d = i % D;
        if (r >= group) continue;
        const uint64_t o = ((uint64_t)tok * H + kvh * group + r) * D + d;
        out[o] = ((threadgroup float *)KV)[r * D + d] * qwen4_sigmoid(gate[o]);
    }
}

/* --- routed experts ----------------------------------------------------- */

#define QWEN4_MOE_NSG 4
#define QWEN4_MOE_NR0 2

struct ds4_metal_args_qwen4_moe {
    uint32_t n_tokens;
    uint32_t n_slots;      /* routed slots; slot n_slots is the shared expert when has_shared */
    uint32_t in_dim;       /* row length of the expert matrix */
    uint32_t out_rows;     /* rows per expert */
    uint32_t weight_type;  /* 0 f32, 1 f16, 8 q8_0, 10 q2_K, 12 q4_K, 16 iq2_xxs, 39 mxfp4 */
    uint32_t row_bytes;
    uint64_t expert_bytes;
    uint32_t has_shared;
    uint32_t shared_type;
    uint32_t shared_row_bytes;
    uint32_t address_table;
    uint32_t n_total_expert;
    uint32_t n_hc;         /* kernel_qwen4_moe_down_reduce only; 0 elsewhere */
};

constant uint qwen4_mv_type        [[function_constant(901)]];
constant uint qwen4_mv_shared_type [[function_constant(902)]];
constant uint qwen4_mv_dim         [[function_constant(903)]];
constant uint qwen4_mv_rows        [[function_constant(904)]];

/* Two Q8 projections share only activation loads. Keep each qwen4_row_dot
 * lane's block order, four-term expression and final SIMD reduction. */
static inline float2 qwen4_q8_pair_dot(device const char *gr, device const char *ur,
                                       device const float *x, uint in_dim, ushort tiisg) {
    const short ix = tiisg / 8, it = tiisg % 8;
    const uint nb = in_dim / 32u;
    float sumg = 0.0f, sumu = 0.0f;
    for (uint ib = (uint)ix; ib < nb; ib += 4) {
        device const char *bg = gr + (uint64_t)ib * 34;
        device const char *bu = ur + (uint64_t)ib * 34;
        device const float *y = x + ib * 32 + (uint)it * 2;
        const float dg = (float)(*(device const half *)bg);
        const float du = (float)(*(device const half *)bu);
        device const char *qg = bg + 2 + it * 2;
        device const char *qu = bu + 2 + it * 2;
        const float y0 = y[0], y1 = y[1], y16 = y[16], y17 = y[17];
        sumg += dg * (y0 * (float)qg[0] + y1 * (float)qg[1] +
                      y16 * (float)qg[16] + y17 * (float)qg[17]);
        sumu += du * (y0 * (float)qu[0] + y1 * (float)qu[1] +
                      y16 * (float)qu[16] + y17 * (float)qu[17]);
    }
    return float2(simd_sum(sumg), simd_sum(sumu));
}

/* Share each activation load between gate/up while retaining the scalar
 * per-lane K order and the same SIMD reductions for both results. */
static inline float2 qwen4_q4k_gate_up_dot(device const char *gate,
        device const char *up, device const float *x, uint in_dim, ushort lane) {
    float ga=0.0f, ua=0.0f;
    const uint group=lane/4, l=(lane%4)*8, shift=(group&1u)*4u;
    for (uint ib=0; ib<in_dim/256; ib++) {
        device const uchar *gb=(device const uchar *)(gate+(uint64_t)ib*144);
        device const uchar *ub=(device const uchar *)(up+(uint64_t)ib*144);
        device const uchar *gs=gb+4, *us=ub+4;
        uint gscale,gmin,uscale,umin;
        if(group<4) {
            gscale=gs[group]&63u; gmin=gs[group+4]&63u;
            uscale=us[group]&63u; umin=us[group+4]&63u;
        } else {
            gscale=(gs[group+4]&15u)|((gs[group-4]&192u)>>2);
            gmin=(gs[group+4]>>4)|((gs[group]&192u)>>2);
            uscale=(us[group+4]&15u)|((us[group-4]&192u)>>2);
            umin=(us[group+4]>>4)|((us[group]&192u)>>2);
        }
        const float gd=(float)(*(device const half *)gb)*(float)gscale;
        const float gm=(float)(*(device const half *)(gb+2))*(float)gmin;
        const float ud=(float)(*(device const half *)ub)*(float)uscale;
        const float um=(float)(*(device const half *)(ub+2))*(float)umin;
        device const uchar *gq=gb+16+(group>>1)*32+l;
        device const uchar *uq=ub+16+(group>>1)*32+l;
        device const float *y=x+ib*256+group*32+l;
        for(uint i=0;i<8;i++) {
            const float v=y[i];
            ga+=(gd*(float)((gq[i]>>shift)&15u)-gm)*v;
            ua+=(ud*(float)((uq[i]>>shift)&15u)-um)*v;
        }
    }
    return float2(simd_sum(ga),simd_sum(ua));
}

/* dot of one quantized expert row with x, lanes split as in the K3 kernels:
 * ix = block stride, it = element pair inside the block */
static inline float qwen4_row_dot(device const char *row, device const float *x,
                                  uint weight_type, uint in_dim, ushort tiisg) {
    float acc = 0.0f;
    if (weight_type == 8) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32;
        for (uint ib = (uint)ix; ib < nb; ib += 4) {
            device const char *b = row + (uint64_t)ib * 34;
            device const float *y = x + ib * 32 + (uint)it * 2;
            const float d = (float)(*(device const half *)b);
            device const char *q = b + 2 + it * 2;
            acc += d * (y[0] * (float)q[0] + y[1] * (float)q[1] +
                        y[16] * (float)q[16] + y[17] * (float)q[17]);
        }
    } else if (weight_type == 39) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32;
        for (uint ib = (uint)ix; ib < nb; ib += 4) {
            device const uchar *b = (device const uchar *)(row + (uint64_t)ib * 17);
            device const float *y = x + ib * 32 + (uint)it * 2;
            const float d = ds4_metal_e8m0_to_f32(b[0]);
            const uint q0 = b[1 + it * 2], q1 = b[2 + it * 2];
            acc += d * (y[0] * ds4_metal_mxfp4_values[q0 & 0xfu] +
                        y[1] * ds4_metal_mxfp4_values[q1 & 0xfu] +
                        y[16] * ds4_metal_mxfp4_values[q0 >> 4] +
                        y[17] * ds4_metal_mxfp4_values[q1 >> 4]);
        }
    } else if (weight_type == 2) {
        const short ix = tiisg / 8, it = tiisg % 8;
        const uint nb = in_dim / 32;
        for (uint ib = (uint)ix; ib < nb; ib += 4) {
            device const uchar *b = (device const uchar *)(row + (uint64_t)ib * 18);
            device const float *y = x + ib * 32 + (uint)it * 2;
            const float d = (float)(*(device const half *)b);
            const uint q0 = b[2 + it * 2], q1 = b[3 + it * 2];
            acc += d * (y[0] * ((float)(q0 & 0xfu) - 8.0f) + y[1] * ((float)(q1 & 0xfu) - 8.0f) +
                        y[16] * ((float)(q0 >> 4) - 8.0f) + y[17] * ((float)(q1 >> 4) - 8.0f));
        }
    } else if (weight_type == 12) {
        /* q4_K: 256-element super-blocks (d, dmin, 12 packed 6-bit scale/min pairs, 128 nibble bytes);
         * lane owns 8 consecutive elements of every block: group = lane/4, l = (lane%4)*8 */
        const uint nb = in_dim / 256;
        const uint group = tiisg / 4, l = (tiisg % 4) * 8;
        for (uint ib = 0; ib < nb; ib++) {
            device const uchar *blk = (device const uchar *)(row + (uint64_t)ib * 144);
            const float d = (float)(*(device const half *)blk);
            const float dmin = (float)(*(device const half *)(blk + 2));
            device const uchar *sc = blk + 4;
            uint s, mn;
            if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
            else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
            const float ds = d * (float)s, dm = dmin * (float)mn;
            device const uchar *qs = blk + 16 + (group >> 1) * 32 + l;
            const uint shift = (group & 1u) * 4u;
            device const float *y = x + ib * 256 + group * 32 + l;
            for (uint i = 0; i < 8; i++) acc += (ds * (float)((qs[i] >> shift) & 0xFu) - dm) * y[i];
        }
    } else if (weight_type == 10) {
        /* q2_K: 84-byte super-blocks of 256 (16 scale/min nibble pairs, 64 packed 2-bit bytes, d, dmin);
         * lane owns 8 consecutive elements: group = lane/2 (16 per block), l = (lane%2)*8 */
        const uint nb = in_dim / 256;
        const uint group = tiisg / 2, l = (tiisg % 2) * 8;
        const uint q_base = 32u * (group / 8u) + 16u * (group & 1u), shift = ((group / 2u) & 3u) * 2u;
        for (uint ib = 0; ib < nb; ib++) {
            device const uchar *blk = (device const uchar *)(row + (uint64_t)ib * 84);
            const float d = (float)(*(device const half *)(blk + 80));
            const float dmin = (float)(*(device const half *)(blk + 82));
            const uint sc = blk[group];
            const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
            /* the 8 quant bytes are 4-byte aligned (84-byte blocks) */
            device const uint *qw = (device const uint *)(blk + 16 + q_base + l);
            const uint q0 = qw[0] >> shift, q1 = qw[1] >> shift;
            device const float *y = x + ib * 256 + group * 16 + l;
            for (uint i = 0; i < 4; i++) acc += (ds * (float)((q0 >> (8u * i)) & 3u) - dm) * y[i];
            for (uint i = 0; i < 4; i++) acc += (ds * (float)((q1 >> (8u * i)) & 3u) - dm) * y[4 + i];
        }
    } else if (weight_type == 16) {
        /* iq2_xxs: 66-byte super-blocks of 256 (d, 8 x 4 u16: 4 grid bytes + 28 sign bits + 4-bit
         * scale per 32); lane owns one 8-value grid entry: sub-block = lane/4, entry = lane%4 */
        const uint nb = in_dim / 256;
        const uint ib32 = tiisg / 4, j = tiisg % 4;
        for (uint ib = 0; ib < nb; ib++) {
            device const uchar *blk = (device const uchar *)(row + (uint64_t)ib * 66);
            const float d = (float)(*(device const half *)blk);
            device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
            const uint aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
            const uint aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
            const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
            constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xxs_grid + ((aux_g >> (8 * j)) & 0xFFu));
            const uint signs = ds4_metal_ksigns_iq2xs[(aux_s >> (7 * j)) & 127u];
            device const float *y = x + ib * 256 + ib32 * 32 + j * 8;
            float part = 0.0f;
            for (uint i = 0; i < 8; i++) part += (float)grid[i] * ((signs >> i) & 1u ? -y[i] : y[i]);
            acc += dl * part;
        }
    } else if (weight_type == 30) {
        device const ushort *w = (device const ushort *)row;
        for (uint i = tiisg * 4; i < in_dim; i += 128) {
            acc += as_type<float>((uint)w[i] << 16) * x[i] + as_type<float>((uint)w[i + 1] << 16) * x[i + 1] +
                   as_type<float>((uint)w[i + 2] << 16) * x[i + 2] + as_type<float>((uint)w[i + 3] << 16) * x[i + 3];
        }
    } else if (weight_type == 1) {
        device const half *w = (device const half *)row;
        for (uint i = tiisg * 4; i < in_dim; i += 128) {
            acc += (float)w[i] * x[i] + (float)w[i + 1] * x[i + 1] + (float)w[i + 2] * x[i + 2] + (float)w[i + 3] * x[i + 3];
        }
    } else {
        device const float *w = (device const float *)row;
        /* Unrolled so the loads issue ahead of the in-order accumulation:
         * the decode GDN alpha/beta rows are latency-bound otherwise. */
#pragma unroll 4
        for (uint i = tiisg * 4; i < in_dim; i += 128) {
            acc += w[i] * x[i] + w[i + 1] * x[i + 1] + w[i + 2] * x[i + 2] + w[i + 3] * x[i + 3];
        }
    }
    return simd_sum(acc);
}

/* --- small multi-output GEMV (rows via the generic row dot) ------------- */

struct ds4_metal_args_qwen4_gemv {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t n_out;
    uint32_t pad0;
    uint32_t out_rows[4];
    uint32_t types[4];
    uint32_t row_bytes[4];
};

/* Up to four projections of the same input in one dispatch (e.g. the
 * attention k/v/indexer-q/indexer-k rows); also the fallback for weight types
 * the tuned dense GEMV lacks (bf16).  One simdgroup per two rows. */
kernel void kernel_qwen4_multi_gemv(
        constant ds4_metal_args_qwen4_gemv & args,
        device const float *x,          /* [T][in_dim] */
        device const char  *w0,
        device const char  *w1,
        device const char  *w2,
        device const char  *w3,
        device float       *o0,         /* [T][out_rows[i]] */
        device float       *o1,
        device float       *o2,
        device float       *o3,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    const uint total = args.out_rows[0] + args.out_rows[1] + args.out_rows[2] + args.out_rows[3];
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint r0 = (tgpig.x * 4 + (uint)sgitg) * 2;
    for (uint r = r0; r < r0 + 2 && r < total; r++) {
        uint i = 0, local = r;
        while (i + 1 < args.n_out && local >= args.out_rows[i]) { local -= args.out_rows[i]; i++; }
        device const char *w = i == 0 ? w0 : i == 1 ? w1 : i == 2 ? w2 : w3;
        device float *o = i == 0 ? o0 : i == 1 ? o1 : i == 2 ? o2 : o3;
        const float v = qwen4_row_dot(w + (uint64_t)local * args.row_bytes[i], xt, args.types[i], args.in_dim, tiisg);
        if (tiisg == 0) o[(uint64_t)tok * args.out_rows[i] + local] = v;
    }
}

/* mid[t][s][r] = silu(gate_row . x) * (up_row . x) for the selected expert;
 * slot n_slots (when has_shared) is the shared expert from its own bases. */
kernel void kernel_qwen4_moe_mid(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,   /* [T][n_slots] */
        device const float   *x,          /* [T][in_dim] */
        device float         *mid,        /* [T][n_slots+has_shared][out_rows] */
        device const char    *sh_gate,    /* shared expert gate rows */
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * QWEN4_MOE_NSG + (uint)sgitg) * QWEN4_MOE_NR0;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint type = shared ? args.shared_type : args.weight_type;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    device const char *gb = shared ? sh_gate : gate_base;
    device const char *ub = shared ? sh_up : up_base;
    const uint expert = shared ? 0 : (uint)selected[(uint64_t)tok * args.n_slots + slot];
    /* SSD mode supplies GPU address tables; row arithmetic and shared-expert
     * handling remain identical to resident decode. */
    if (!shared && args.address_table) {
        gb = (device const char *)((device const uint64_t *)gate_base)[expert];
        ub = (device const char *)((device const uint64_t *)up_base)[expert];
    }
    const uint64_t ebase = shared || args.address_table ? 0 : (uint64_t)expert * args.expert_bytes;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    for (uint r = row0; r < row0 + QWEN4_MOE_NR0 && r < args.out_rows; r++) {
        const uint64_t off = ebase + (uint64_t)r * row_bytes;
        const float g = qwen4_row_dot(gb + off, xt, type, args.in_dim, tiisg);
        const float u = qwen4_row_dot(ub + off, xt, type, args.in_dim, tiisg);
        if (tiisg == 0) {
            mid[((uint64_t)tok * n_out + slot) * args.out_rows + r] = qwen4_silu(g) * u;
        }
    }
}

kernel void kernel_qwen4_moe_mid_fused(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,   /* [T][n_slots] */
        device const float   *x,          /* [T][in_dim] */
        device float         *mid,        /* [T][n_slots+has_shared][out_rows] */
        device const char    *sh_gate,    /* shared expert gate rows */
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * QWEN4_MOE_NSG + (uint)sgitg) * QWEN4_MOE_NR0;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint type = shared ? args.shared_type : args.weight_type;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    device const char *gb = shared ? sh_gate : gate_base;
    device const char *ub = shared ? sh_up : up_base;
    const uint expert = shared ? 0 : (uint)selected[(uint64_t)tok * args.n_slots + slot];
    /* SSD mode supplies GPU address tables; row arithmetic and shared-expert
     * handling remain identical to resident decode. */
    if (!shared && args.address_table) {
        gb = (device const char *)((device const uint64_t *)gate_base)[expert];
        ub = (device const char *)((device const uint64_t *)up_base)[expert];
    }
    const uint64_t ebase = shared || args.address_table ? 0 : (uint64_t)expert * args.expert_bytes;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    for (uint r = row0; r < row0 + QWEN4_MOE_NR0 && r < args.out_rows; r++) {
        const uint64_t off = ebase + (uint64_t)r * row_bytes;
        float g, u;
        if (type == 12u && !shared) {
            const float2 gu=qwen4_q4k_gate_up_dot(gb+off,ub+off,xt,args.in_dim,tiisg);
            g=gu.x; u=gu.y;
        } else {
            g=qwen4_row_dot(gb+off,xt,type,args.in_dim,tiisg);
            u=qwen4_row_dot(ub+off,xt,type,args.in_dim,tiisg);
        }
        if (tiisg == 0) {
            mid[((uint64_t)tok * n_out + slot) * args.out_rows + r] = qwen4_silu(g) * u;
        }
    }
}

/* part[t][s][r] = down_row . mid[t][s]; slot n_slots is the shared expert */
kernel void kernel_qwen4_moe_down(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *down_base,
        device const int32_t *selected,   /* [T][n_slots] */
        device const float   *mid,        /* [T][n_slots+has_shared][in_dim] */
        device float         *part,       /* [T][n_slots+has_shared][out_rows] */
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y;
    const uint tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * QWEN4_MOE_NSG + (uint)sgitg) * QWEN4_MOE_NR0;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint type = shared ? args.shared_type : args.weight_type;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    device const char *db = shared ? sh_down : down_base;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    const uint expert = shared ? 0 : (uint)selected[(uint64_t)tok * args.n_slots + slot];
    if (!shared && args.address_table) {
        db = (device const char *)((device const uint64_t *)down_base)[expert];
    }
    const uint64_t ebase = shared || args.address_table ? 0 : (uint64_t)expert * args.expert_bytes;
    device const float *m = mid + pair * args.in_dim;
    for (uint r = row0; r < row0 + QWEN4_MOE_NR0 && r < args.out_rows; r++) {
        const float v = qwen4_row_dot(db + ebase + (uint64_t)r * row_bytes, m, type, args.in_dim, tiisg);
        if (tiisg == 0) part[pair * args.out_rows + r] = v;
    }
}

/* Upstream bit-exact Q4_K gate/up decode (origin/main): shares x loads across
 * gate/up and NR rows; uses qwen4_q8_pair_dot for Q8_0 shared expert. */
template <uint NR>
kernel void kernel_qwen4_moe_mid_q4k(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const char    *sh_gate,
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * NR;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint64_t mid_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (slot == args.n_slots) {
        for (uint r = row0; r < row0 + NR && r < args.out_rows; r++) {
            const uint64_t off = (uint64_t)r * args.shared_row_bytes;
            const float2 gu = args.shared_type == 8u ?
                qwen4_q8_pair_dot(sh_gate + off, sh_up + off, xt, args.in_dim, tiisg) :
                float2(qwen4_row_dot(sh_gate + off, xt, args.shared_type, args.in_dim, tiisg),
                       qwen4_row_dot(sh_up + off, xt, args.shared_type, args.in_dim, tiisg));
            if (tiisg == 0) mid[mid_base + r] = qwen4_silu(gu.x) * gu.y;
        }
        return;
    }
    const uint expert = (uint)selected[(uint64_t)tok * args.n_slots + slot];
    device const char *gb = args.address_table ?
        (device const char *)((device const uint64_t *)gate_base)[expert] :
        gate_base + (uint64_t)expert * args.expert_bytes;
    device const char *ub = args.address_table ?
        (device const char *)((device const uint64_t *)up_base)[expert] :
        up_base + (uint64_t)expert * args.expert_bytes;
    const uint nb = args.in_dim / 256u;
    const uint group = tiisg / 4u, l = (tiisg % 4u) * 8u;
    const uint shift = (group & 1u) * 4u;
    float sumg[NR] = {0.0f}, sumu[NR] = {0.0f};
    for (uint ib = 0; ib < nb; ib++) {
        device const float *yp = xt + ib * 256u + group * 32u + l;
        const packed_float4 y0 = *(device const packed_float4 *)yp;
        const packed_float4 y1 = *(device const packed_float4 *)(yp + 4u);
        const float y[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
        for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
            const uint64_t off = (uint64_t)(row0 + r) * args.row_bytes + (uint64_t)ib * 144u;
            device const uchar *bg = (device const uchar *)(gb + off);
            device const uchar *bu = (device const uchar *)(ub + off);
            const packed_half2 scales_g = *(device const packed_half2 *)bg;
            const packed_half2 scales_u = *(device const packed_half2 *)bu;
            const float dg = (float)scales_g.x, dmg = (float)scales_g.y;
            const float du = (float)scales_u.x, dmu = (float)scales_u.y;
            device const uchar *scg = bg + 4;
            device const uchar *scu = bu + 4;
            uint sg, mg, su, mu;
            if (group < 4u) {
                sg = scg[group] & 63u; mg = scg[group + 4u] & 63u;
                su = scu[group] & 63u; mu = scu[group + 4u] & 63u;
            } else {
                sg = (scg[group + 4u] & 0xFu) | ((scg[group - 4u] & 0xC0u) >> 2);
                mg = (scg[group + 4u] >> 4) | ((scg[group] & 0xC0u) >> 2);
                su = (scu[group + 4u] & 0xFu) | ((scu[group - 4u] & 0xC0u) >> 2);
                mu = (scu[group + 4u] >> 4) | ((scu[group] & 0xC0u) >> 2);
            }
            const float dsg = dg * (float)sg, dmin_g = dmg * (float)mg;
            const float dsu = du * (float)su, dmin_u = dmu * (float)mu;
            device const uchar *qg = bg + 16 + (group >> 1) * 32u + l;
            device const uchar *qu = bu + 16 + (group >> 1) * 32u + l;
            for (uint i = 0; i < 8u; i++) {
                sumg[r] += (dsg * (float)((qg[i] >> shift) & 0xFu) - dmin_g) * y[i];
                sumu[r] += (dsu * (float)((qu[i] >> shift) & 0xFu) - dmin_u) * y[i];
            }
        }
    }
    for (uint r = 0; r < NR && row0 + r < args.out_rows; r++) {
        const float g = simd_sum(sumg[r]);
        const float u = simd_sum(sumu[r]);
        if (tiisg == 0) mid[mid_base + row0 + r] = qwen4_silu(g) * u;
    }
}

#define QWEN4_MOE_MID_Q4K_INSTANCE(NR_, NAME_) \
template [[host_name(NAME_)]] \
kernel void kernel_qwen4_moe_mid_q4k<NR_>(constant ds4_metal_args_qwen4_moe &, \
        device const char *, device const char *, device const int32_t *, device const float *, \
        device float *, device const char *, device const char *, uint3, ushort3, ushort, ushort);
QWEN4_MOE_MID_Q4K_INSTANCE(2, "kernel_qwen4_moe_mid_q4k")
QWEN4_MOE_MID_Q4K_INSTANCE(1, "kernel_qwen4_moe_mid_q4k_nr1")

/* Vectorized Q8_0 MoE gate/up decode: contiguous 8-element lane mapping
 * (ix = tiisg/4, il = tiisg%4, float4 x + packed_char4 q) sharing x loads
 * across gate, up, and 2 output rows (4x activation load reduction). */
kernel void kernel_qwen4_moe_mid_q8(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const char    *sh_gate,
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    const uint expert = shared ? 0u : (uint)selected[(uint64_t)tok * args.n_slots + slot];
    device const char *gb = shared ? sh_gate :
        (args.address_table ? (device const char *)((device const uint64_t *)gate_base)[expert]
                            : gate_base + (uint64_t)expert * args.expert_bytes);
    device const char *ub = shared ? sh_up :
        (args.address_table ? (device const char *)((device const uint64_t *)up_base)[expert]
                            : up_base + (uint64_t)expert * args.expert_bytes);
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint ix = tiisg / 4u, il = tiisg % 4u;
    const uint nb = args.in_dim / 32u;
    const bool two = row0 + 1u < args.out_rows;
    device const char *gr0 = gb + (uint64_t)row0 * row_bytes;
    device const char *ur0 = ub + (uint64_t)row0 * row_bytes;
    device const char *gr1 = two ? gr0 + row_bytes : gr0;
    device const char *ur1 = two ? ur0 + row_bytes : ur0;
    float sg0 = 0.0f, su0 = 0.0f, sg1 = 0.0f, su1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 8u) {
        device const float *yp = xt + ib * 32u + il * 8u;
        const float4 y0 = *(device const float4 *)yp;
        const float4 y1 = *(device const float4 *)(yp + 4u);
        const uint64_t boff = (uint64_t)ib * 34u;
        {
            device const char *bg = gr0 + boff, *bu = ur0 + boff;
            const float dg = (float)(*(device const half *)bg);
            const float du = (float)(*(device const half *)bu);
            const packed_char4 qg0 = *(device const packed_char4 *)(bg + 2u + il * 8u);
            const packed_char4 qg1 = *(device const packed_char4 *)(bg + 6u + il * 8u);
            const packed_char4 qu0 = *(device const packed_char4 *)(bu + 2u + il * 8u);
            const packed_char4 qu1 = *(device const packed_char4 *)(bu + 6u + il * 8u);
            sg0 += dg * (dot(y0, float4((float)qg0.x, (float)qg0.y, (float)qg0.z, (float)qg0.w)) +
                         dot(y1, float4((float)qg1.x, (float)qg1.y, (float)qg1.z, (float)qg1.w)));
            su0 += du * (dot(y0, float4((float)qu0.x, (float)qu0.y, (float)qu0.z, (float)qu0.w)) +
                         dot(y1, float4((float)qu1.x, (float)qu1.y, (float)qu1.z, (float)qu1.w)));
        }
        if (two) {
            device const char *bg = gr1 + boff, *bu = ur1 + boff;
            const float dg = (float)(*(device const half *)bg);
            const float du = (float)(*(device const half *)bu);
            const packed_char4 qg0 = *(device const packed_char4 *)(bg + 2u + il * 8u);
            const packed_char4 qg1 = *(device const packed_char4 *)(bg + 6u + il * 8u);
            const packed_char4 qu0 = *(device const packed_char4 *)(bu + 2u + il * 8u);
            const packed_char4 qu1 = *(device const packed_char4 *)(bu + 6u + il * 8u);
            sg1 += dg * (dot(y0, float4((float)qg0.x, (float)qg0.y, (float)qg0.z, (float)qg0.w)) +
                         dot(y1, float4((float)qg1.x, (float)qg1.y, (float)qg1.z, (float)qg1.w)));
            su1 += du * (dot(y0, float4((float)qu0.x, (float)qu0.y, (float)qu0.z, (float)qu0.w)) +
                         dot(y1, float4((float)qu1.x, (float)qu1.y, (float)qu1.z, (float)qu1.w)));
        }
    }
    const float g0 = simd_sum(sg0), u0 = simd_sum(su0);
    const float g1 = two ? simd_sum(sg1) : 0.0f;
    const float u1 = two ? simd_sum(su1) : 0.0f;
    const uint64_t mid_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (tiisg == 0) {
        mid[mid_base + row0] = qwen4_silu(g0) * u0;
        if (two) mid[mid_base + row0 + 1u] = qwen4_silu(g1) * u1;
    }
}

/* Native planar Q8_ROW (type 102) MoE gate/up decode: contiguous 16-byte-aligned
 * char4 loads + single per-row float scale (5.7% fewer weight bytes than Q8_0),
 * with Q8_0 shared expert slot handled in the same dispatch. */
kernel void kernel_qwen4_moe_mid_q8_row(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *selected,
        device const float   *x,
        device float         *mid,
        device const char    *sh_gate,
        device const char    *sh_up,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    device const float *xt = x + (uint64_t)tok * args.in_dim;
    const uint ix = tiisg / 4u, il = tiisg % 4u;
    const uint nb = args.in_dim / 32u;
    const bool two = row0 + 1u < args.out_rows;
    float sg0 = 0.0f, su0 = 0.0f, sg1 = 0.0f, su1 = 0.0f;
    if (shared) {
        const uint row_bytes = args.shared_row_bytes;
        device const char *gr0 = sh_gate + (uint64_t)row0 * row_bytes;
        device const char *ur0 = sh_up   + (uint64_t)row0 * row_bytes;
        device const char *gr1 = two ? gr0 + row_bytes : gr0;
        device const char *ur1 = two ? ur0 + row_bytes : ur0;
        for (uint ib = ix; ib < nb; ib += 8u) {
            device const float *yp = xt + ib * 32u + il * 8u;
            const float4 y0 = *(device const float4 *)yp;
            const float4 y1 = *(device const float4 *)(yp + 4u);
            const uint64_t boff = (uint64_t)ib * 34u;
            {
                device const char *bg = gr0 + boff, *bu = ur0 + boff;
                const float dg = (float)(*(device const half *)bg);
                const float du = (float)(*(device const half *)bu);
                const packed_char4 qg0 = *(device const packed_char4 *)(bg + 2u + il * 8u);
                const packed_char4 qg1 = *(device const packed_char4 *)(bg + 6u + il * 8u);
                const packed_char4 qu0 = *(device const packed_char4 *)(bu + 2u + il * 8u);
                const packed_char4 qu1 = *(device const packed_char4 *)(bu + 6u + il * 8u);
                sg0 += dg * (dot(y0, float4((float)qg0.x, (float)qg0.y, (float)qg0.z, (float)qg0.w)) +
                             dot(y1, float4((float)qg1.x, (float)qg1.y, (float)qg1.z, (float)qg1.w)));
                su0 += du * (dot(y0, float4((float)qu0.x, (float)qu0.y, (float)qu0.z, (float)qu0.w)) +
                             dot(y1, float4((float)qu1.x, (float)qu1.y, (float)qu1.z, (float)qu1.w)));
            }
            if (two) {
                device const char *bg = gr1 + boff, *bu = ur1 + boff;
                const float dg = (float)(*(device const half *)bg);
                const float du = (float)(*(device const half *)bu);
                const packed_char4 qg0 = *(device const packed_char4 *)(bg + 2u + il * 8u);
                const packed_char4 qg1 = *(device const packed_char4 *)(bg + 6u + il * 8u);
                const packed_char4 qu0 = *(device const packed_char4 *)(bu + 2u + il * 8u);
                const packed_char4 qu1 = *(device const packed_char4 *)(bu + 6u + il * 8u);
                sg1 += dg * (dot(y0, float4((float)qg0.x, (float)qg0.y, (float)qg0.z, (float)qg0.w)) +
                             dot(y1, float4((float)qg1.x, (float)qg1.y, (float)qg1.z, (float)qg1.w)));
                su1 += du * (dot(y0, float4((float)qu0.x, (float)qu0.y, (float)qu0.z, (float)qu0.w)) +
                             dot(y1, float4((float)qu1.x, (float)qu1.y, (float)qu1.z, (float)qu1.w)));
            }
        }
        const float g0 = simd_sum(sg0), u0 = simd_sum(su0);
        const float g1 = two ? simd_sum(sg1) : 0.0f;
        const float u1 = two ? simd_sum(su1) : 0.0f;
        const uint64_t mid_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
        if (tiisg == 0) {
            mid[mid_base + row0] = qwen4_silu(g0) * u0;
            if (two) mid[mid_base + row0 + 1u] = qwen4_silu(g1) * u1;
        }
        return;
    }
    const uint expert = (uint)selected[(uint64_t)tok * args.n_slots + slot];
    const uint64_t r_idx0 = (uint64_t)expert * args.out_rows + row0;
    const uint64_t q_total = (uint64_t)args.n_total_expert * args.out_rows * args.in_dim;
    device const char *gr0 = gate_base + r_idx0 * args.in_dim;
    device const char *ur0 = up_base   + r_idx0 * args.in_dim;
    device const char *gr1 = two ? gr0 + args.in_dim : gr0;
    device const char *ur1 = two ? ur0 + args.in_dim : ur0;
    for (uint ib = ix; ib < nb; ib += 8u) {
        const uint coff = ib * 32u + il * 8u;
        device const float *yp = xt + coff;
        const float4 y0 = *(device const float4 *)yp;
        const float4 y1 = *(device const float4 *)(yp + 4u);
        {
            const char4 qg0 = *(device const char4 *)(gr0 + coff);
            const char4 qg1 = *(device const char4 *)(gr0 + coff + 4u);
            const char4 qu0 = *(device const char4 *)(ur0 + coff);
            const char4 qu1 = *(device const char4 *)(ur0 + coff + 4u);
            sg0 += dot(y0, float4(qg0)) + dot(y1, float4(qg1));
            su0 += dot(y0, float4(qu0)) + dot(y1, float4(qu1));
        }
        if (two) {
            const char4 qg0 = *(device const char4 *)(gr1 + coff);
            const char4 qg1 = *(device const char4 *)(gr1 + coff + 4u);
            const char4 qu0 = *(device const char4 *)(ur1 + coff);
            const char4 qu1 = *(device const char4 *)(ur1 + coff + 4u);
            sg1 += dot(y0, float4(qg0)) + dot(y1, float4(qg1));
            su1 += dot(y0, float4(qu0)) + dot(y1, float4(qu1));
        }
    }
    device const float *g_sc = (device const float *)(gate_base + q_total);
    device const float *u_sc = (device const float *)(up_base   + q_total);
    const float g0 = simd_sum(sg0) * g_sc[r_idx0];
    const float u0 = simd_sum(su0) * u_sc[r_idx0];
    const float g1 = two ? simd_sum(sg1) * g_sc[r_idx0 + 1u] : 0.0f;
    const float u1 = two ? simd_sum(su1) * u_sc[r_idx0 + 1u] : 0.0f;
    const uint64_t mid_base = ((uint64_t)tok * n_out + slot) * args.out_rows;
    if (tiisg == 0) {
        mid[mid_base + row0] = qwen4_silu(g0) * u0;
        if (two) mid[mid_base + row0 + 1u] = qwen4_silu(g1) * u1;
    }
}

/* Native planar Q8_ROW (type 102) MoE down decode fallback (for T > 4 verify). */
kernel void kernel_qwen4_moe_down_q8_row(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * args.in_dim;
    const uint ix = tiisg / 4u, il = tiisg % 4u;
    const uint nb = args.in_dim / 32u;
    const bool two = row0 + 1u < args.out_rows;
    float s0 = 0.0f, s1 = 0.0f;
    if (shared) {
        const uint row_bytes = args.shared_row_bytes;
        device const char *dr0 = sh_down + (uint64_t)row0 * row_bytes;
        device const char *dr1 = two ? dr0 + row_bytes : dr0;
        for (uint ib = ix; ib < nb; ib += 8u) {
            device const float *yp = m + ib * 32u + il * 8u;
            const float4 y0 = *(device const float4 *)yp;
            const float4 y1 = *(device const float4 *)(yp + 4u);
            const uint64_t boff = (uint64_t)ib * 34u;
            {
                device const char *b = dr0 + boff;
                const float d = (float)(*(device const half *)b);
                const packed_char4 q0 = *(device const packed_char4 *)(b + 2u + il * 8u);
                const packed_char4 q1 = *(device const packed_char4 *)(b + 6u + il * 8u);
                s0 += d * (dot(y0, float4((float)q0.x, (float)q0.y, (float)q0.z, (float)q0.w)) +
                           dot(y1, float4((float)q1.x, (float)q1.y, (float)q1.z, (float)q1.w)));
            }
            if (two) {
                device const char *b = dr1 + boff;
                const float d = (float)(*(device const half *)b);
                const packed_char4 q0 = *(device const packed_char4 *)(b + 2u + il * 8u);
                const packed_char4 q1 = *(device const packed_char4 *)(b + 6u + il * 8u);
                s1 += d * (dot(y0, float4((float)q0.x, (float)q0.y, (float)q0.z, (float)q0.w)) +
                           dot(y1, float4((float)q1.x, (float)q1.y, (float)q1.z, (float)q1.w)));
            }
        }
        const float v0 = simd_sum(s0), v1 = two ? simd_sum(s1) : 0.0f;
        if (tiisg == 0) {
            part[pair * args.out_rows + row0] = v0;
            if (two) part[pair * args.out_rows + row0 + 1u] = v1;
        }
        return;
    }
    const uint expert = (uint)selected[(uint64_t)tok * args.n_slots + slot];
    const uint64_t r_idx0 = (uint64_t)expert * args.out_rows + row0;
    const uint64_t q_total = (uint64_t)args.n_total_expert * args.out_rows * args.in_dim;
    device const char *dr0 = down_base + r_idx0 * args.in_dim;
    device const char *dr1 = two ? dr0 + args.in_dim : dr0;
    for (uint ib = ix; ib < nb; ib += 8u) {
        const uint coff = ib * 32u + il * 8u;
        device const float *yp = m + coff;
        const float4 y0 = *(device const float4 *)yp;
        const float4 y1 = *(device const float4 *)(yp + 4u);
        {
            const char4 q0 = *(device const char4 *)(dr0 + coff);
            const char4 q1 = *(device const char4 *)(dr0 + coff + 4u);
            s0 += dot(y0, float4(q0)) + dot(y1, float4(q1));
        }
        if (two) {
            const char4 q0 = *(device const char4 *)(dr1 + coff);
            const char4 q1 = *(device const char4 *)(dr1 + coff + 4u);
            s1 += dot(y0, float4(q0)) + dot(y1, float4(q1));
        }
    }
    device const float *d_sc = (device const float *)(down_base + q_total);
    const float v0 = simd_sum(s0) * d_sc[r_idx0];
    const float v1 = two ? simd_sum(s1) * d_sc[r_idx0 + 1u] : 0.0f;
    if (tiisg == 0) {
        part[pair * args.out_rows + row0] = v0;
        if (two) part[pair * args.out_rows + row0 + 1u] = v1;
    }
}

/* Vectorized Q8_0 MoE down decode for multi-token batches (T >= 2, MTP verify):
 * contiguous 8-element lane mapping sharing mid activations across 2 rows. */
kernel void kernel_qwen4_moe_down_q8(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * 2u;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const bool shared = slot == args.n_slots;
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    const uint expert = shared ? 0u : (uint)selected[(uint64_t)tok * args.n_slots + slot];
    device const char *db = shared ? sh_down :
        (args.address_table ? (device const char *)((device const uint64_t *)down_base)[expert]
                            : down_base + (uint64_t)expert * args.expert_bytes);
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * args.in_dim;
    const uint ix = tiisg / 4u, il = tiisg % 4u;
    const uint nb = args.in_dim / 32u;
    const bool two = row0 + 1u < args.out_rows;
    device const char *dr0 = db + (uint64_t)row0 * row_bytes;
    device const char *dr1 = two ? dr0 + row_bytes : dr0;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 8u) {
        device const float *yp = m + ib * 32u + il * 8u;
        const float4 y0 = *(device const float4 *)yp;
        const float4 y1 = *(device const float4 *)(yp + 4u);
        const uint64_t boff = (uint64_t)ib * 34u;
        {
            device const char *b = dr0 + boff;
            const float d = (float)(*(device const half *)b);
            const packed_char4 q0 = *(device const packed_char4 *)(b + 2u + il * 8u);
            const packed_char4 q1 = *(device const packed_char4 *)(b + 6u + il * 8u);
            s0 += d * (dot(y0, float4((float)q0.x, (float)q0.y, (float)q0.z, (float)q0.w)) +
                       dot(y1, float4((float)q1.x, (float)q1.y, (float)q1.z, (float)q1.w)));
        }
        if (two) {
            device const char *b = dr1 + boff;
            const float d = (float)(*(device const half *)b);
            const packed_char4 q0 = *(device const packed_char4 *)(b + 2u + il * 8u);
            const packed_char4 q1 = *(device const packed_char4 *)(b + 6u + il * 8u);
            s1 += d * (dot(y0, float4((float)q0.x, (float)q0.y, (float)q0.z, (float)q0.w)) +
                       dot(y1, float4((float)q1.x, (float)q1.y, (float)q1.z, (float)q1.w)));
        }
    }
    const float v0 = simd_sum(s0);
    const float v1 = two ? simd_sum(s1) : 0.0f;
    if (tiisg == 0) {
        part[pair * args.out_rows + row0] = v0;
        if (two) part[pair * args.out_rows + row0 + 1u] = v1;
    }
}

/* Upstream bit-exact MXFP4 routed down rows with 4-block prefetch per lane. */
#define QWEN4_MXFP4_PF_ACC(E_, Q0_, Q1_, Y0_, Y1_, Y16_, Y17_) do { \
    const float d_ = ds4_metal_e8m0_to_f32((E_)); \
    const float t0_ = ds4_metal_mxfp4_values[(Q0_) & 0xfu], t1_ = ds4_metal_mxfp4_values[(Q1_) & 0xfu]; \
    const float t2_ = ds4_metal_mxfp4_values[(Q0_) >> 4], t3_ = ds4_metal_mxfp4_values[(Q1_) >> 4]; \
    float s_ = t0_ * (Y0_); \
    s_ = fma(t1_, (Y1_), s_); \
    s_ = fma(t2_, (Y16_), s_); \
    s_ = fma(t3_, (Y17_), s_); \
    acc = acc + s_ * d_; \
} while (0)

kernel void kernel_qwen4_moe_down_mxfp4_pf(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *down_base,
        device const int32_t *selected,
        device const float   *mid,
        device float         *part,
        device const char    *sh_down,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint slot = tgpig.y, tok = tgpig.z;
    const uint n_out = args.n_slots + args.has_shared;
    const uint nr = is_function_constant_defined(qwen4_mv_rows) ? qwen4_mv_rows : 1u;
    const uint dim = is_function_constant_defined(qwen4_mv_dim) ? qwen4_mv_dim : args.in_dim;
    const uint st = is_function_constant_defined(qwen4_mv_shared_type) ? qwen4_mv_shared_type : args.shared_type;
    const uint row0 = (tgpig.x * (ntg.x / 32u) + (uint)sgitg) * nr;
    if (row0 >= args.out_rows || slot >= n_out || tok >= args.n_tokens) return;
    const uint64_t pair = (uint64_t)tok * n_out + slot;
    device const float *m = mid + pair * args.in_dim;
    if (slot == args.n_slots) {
        if (nr == 2u && st == 8u && row0 + 1u < args.out_rows) {
            const uint64_t off = (uint64_t)row0 * args.shared_row_bytes;
            const float2 v = qwen4_q8_pair_dot(sh_down + off,
                sh_down + off + args.shared_row_bytes, m, dim, tiisg);
            if (tiisg == 0) {
                part[pair * args.out_rows + row0] = v.x;
                part[pair * args.out_rows + row0 + 1u] = v.y;
            }
        } else {
            for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
                const float v = qwen4_row_dot(sh_down + (uint64_t)r * args.shared_row_bytes, m, st, dim, tiisg);
                if (tiisg == 0) part[pair * args.out_rows + r] = v;
            }
        }
        return;
    }
    const uint expert = (uint)selected[(uint64_t)tok * args.n_slots + slot];
    device const char *db = args.address_table ?
        (device const char *)((device const uint64_t *)down_base)[expert] :
        down_base + (uint64_t)expert * args.expert_bytes;
    const uint ix = tiisg / 8u, it = tiisg % 8u;
    const uint nb = dim / 32u;
    for (uint r = row0; r < row0 + nr && r < args.out_rows; r++) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
        device const uchar *row = (device const uchar *)(db + (uint64_t)r * args.row_bytes);
        float acc = 0.0f;
        uint ib = ix;
        for (; ib + 12u < nb; ib += 16u) {
            device const uchar *b0 = row + (uint64_t)ib * 17u;
            device const uchar *b1 = b0 + 4u * 17u, *b2 = b0 + 8u * 17u, *b3 = b0 + 12u * 17u;
            device const float *y0 = m + ib * 32u + it * 2u;
            device const float *y1 = y0 + 128u, *y2 = y0 + 256u, *y3 = y0 + 384u;
            const uchar e0 = b0[0], e1 = b1[0], e2 = b2[0], e3 = b3[0];
            const uint p0 = b0[1 + it * 2u], q0 = b0[2 + it * 2u];
            const uint p1 = b1[1 + it * 2u], q1 = b1[2 + it * 2u];
            const uint p2 = b2[1 + it * 2u], q2 = b2[2 + it * 2u];
            const uint p3 = b3[1 + it * 2u], q3 = b3[2 + it * 2u];
            const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
            const float y1a = y1[0], y1b = y1[1], y1c = y1[16], y1d = y1[17];
            const float y2a = y2[0], y2b = y2[1], y2c = y2[16], y2d = y2[17];
            const float y3a = y3[0], y3b = y3[1], y3c = y3[16], y3d = y3[17];
            QWEN4_MXFP4_PF_ACC(e0, p0, q0, y0a, y0b, y0c, y0d);
            QWEN4_MXFP4_PF_ACC(e1, p1, q1, y1a, y1b, y1c, y1d);
            QWEN4_MXFP4_PF_ACC(e2, p2, q2, y2a, y2b, y2c, y2d);
            QWEN4_MXFP4_PF_ACC(e3, p3, q3, y3a, y3b, y3c, y3d);
        }
        for (; ib < nb; ib += 4u) {
            device const uchar *b0 = row + (uint64_t)ib * 17u;
            device const float *y0 = m + ib * 32u + it * 2u;
            const uchar e0 = b0[0];
            const uint p0 = b0[1 + it * 2u], q0 = b0[2 + it * 2u];
            const float y0a = y0[0], y0b = y0[1], y0c = y0[16], y0d = y0[17];
            QWEN4_MXFP4_PF_ACC(e0, p0, q0, y0a, y0b, y0c, y0d);
        }
        const float v = simd_sum(acc);
        if (tiisg == 0) part[pair * args.out_rows + r] = v;
    }
}
#undef QWEN4_MXFP4_PF_ACC

/* Single-token routed down rows with kernel_qwen4_moe_reduce + HC combine
 * folded in.  For Q8_0 (wt == 8 && st == 8), each slot shares its mid
 * activation float4 loads across all QWEN4_DOWN_REDUCE_ROWS=4 rows in a
 * single vectorized pass. */
#define QWEN4_DOWN_REDUCE_ROWS 4
kernel void kernel_qwen4_moe_down_reduce(
        constant ds4_metal_args_qwen4_moe & args,
        device const char    *down_base,
        device const int32_t *selected,     /* [T][n_slots] */
        device const float   *mid,          /* [T][n_slots+1][in_dim] */
        device const char    *sh_down,
        device const float   *weights,      /* [T][n_slots] */
        device const float   *shared_gate,  /* [T] raw logit */
        device float         *out,          /* [T][out_rows] */
        device float         *R,            /* [T][n_hc*out_rows] */
        device const float   *inj,          /* [T][n_hc*chunks][n_hc] norm partials */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    threadgroup float part[17][QWEN4_DOWN_REDUCE_ROWS];
    threadgroup float wgt[8];
    const uint n_hc = args.n_hc, ns = args.n_slots, slot = sgitg;
    if (tid < n_hc) {
        wgt[tid] = qwen4_hc_inject_weight(
            inj + (uint64_t)tok * n_hc * QWEN4_HC_CHUNKS * n_hc, n_hc, tid);
    }
    const uint dim = is_function_constant_defined(qwen4_mv_dim) ? qwen4_mv_dim : args.in_dim;
    const uint wt = is_function_constant_defined(qwen4_mv_type) ? qwen4_mv_type : args.weight_type;
    const uint st = is_function_constant_defined(qwen4_mv_shared_type) ? qwen4_mv_shared_type : args.shared_type;
    const uint d0 = tgpig.x * QWEN4_DOWN_REDUCE_ROWS;
    const bool shared = slot == ns;
    const uint expert = shared ? 0u : (uint)selected[(uint64_t)tok * ns + slot];
    device const char *db = shared ? sh_down :
        (args.address_table ? (device const char *)((device const uint64_t *)down_base)[expert]
                            : down_base + (uint64_t)expert * args.expert_bytes);
    const uint row_bytes = shared ? args.shared_row_bytes : args.row_bytes;
    device const float *m = mid + ((uint64_t)tok * (ns + 1u) + slot) * args.in_dim;
    const uint type = shared ? st : wt;
    if (type == 8u) {
        const uint ix = tiisg / 4u, il = tiisg % 4u;
        const uint nb = dim / 32u;
        float acc[QWEN4_DOWN_REDUCE_ROWS] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint ib = ix; ib < nb; ib += 8u) {
            device const float *yp = m + ib * 32u + il * 8u;
            const float4 y0 = *(device const float4 *)yp;
            const float4 y1 = *(device const float4 *)(yp + 4u);
            const uint64_t boff = (uint64_t)ib * 34u;
            for (uint r = 0; r < QWEN4_DOWN_REDUCE_ROWS; r++) {
                const uint d = d0 + r;
                if (d >= args.out_rows) break;
                device const char *b = db + (uint64_t)d * row_bytes + boff;
                const float sc = (float)(*(device const half *)b);
                const packed_char4 q0 = *(device const packed_char4 *)(b + 2u + il * 8u);
                const packed_char4 q1 = *(device const packed_char4 *)(b + 6u + il * 8u);
                acc[r] += sc * (dot(y0, float4((float)q0.x, (float)q0.y, (float)q0.z, (float)q0.w)) +
                                dot(y1, float4((float)q1.x, (float)q1.y, (float)q1.z, (float)q1.w)));
            }
        }
        for (uint r = 0; r < QWEN4_DOWN_REDUCE_ROWS; r++) {
            const float v = simd_sum(acc[r]);
            if (tiisg == 0) part[slot][r] = v;
        }
    } else if (type == 102u) {
        const uint ix = tiisg / 4u, il = tiisg % 4u;
        const uint nb = dim / 32u;
        const uint64_t r_base = (uint64_t)expert * args.out_rows + d0;
        const uint64_t q_total = (uint64_t)args.n_total_expert * args.out_rows * dim;
        device const char *db_q = down_base + r_base * dim;
        device const float *db_sc = (device const float *)(down_base + q_total) + r_base;
        float acc[QWEN4_DOWN_REDUCE_ROWS] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint ib = ix; ib < nb; ib += 8u) {
            const uint coff = ib * 32u + il * 8u;
            device const float *yp = m + coff;
            const float4 y0 = *(device const float4 *)yp;
            const float4 y1 = *(device const float4 *)(yp + 4u);
            for (uint r = 0; r < QWEN4_DOWN_REDUCE_ROWS; r++) {
                if (d0 + r >= args.out_rows) break;
                device const char *b = db_q + (uint64_t)r * dim + coff;
                const char4 q0 = *(device const char4 *)b;
                const char4 q1 = *(device const char4 *)(b + 4u);
                acc[r] += dot(y0, float4(q0)) + dot(y1, float4(q1));
            }
        }
        for (uint r = 0; r < QWEN4_DOWN_REDUCE_ROWS; r++) {
            const float v = (d0 + r < args.out_rows) ? (simd_sum(acc[r]) * db_sc[r]) : 0.0f;
            if (tiisg == 0) part[slot][r] = v;
        }
    } else {
        for (uint r = 0; r < QWEN4_DOWN_REDUCE_ROWS; r++) {
            const uint d = d0 + r;
            if (d >= args.out_rows) break;
            const float v = qwen4_row_dot(db + (uint64_t)d * row_bytes, m, type, dim, tiisg);
            if (tiisg == 0) part[slot][r] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < QWEN4_DOWN_REDUCE_ROWS && d0 + tid < args.out_rows) {
        const uint d = d0 + tid;
        float o = 0.0f;
        for (uint s = 0; s < ns; s++) o += weights[(uint64_t)tok * ns + s] * part[s][tid];
        o += qwen4_sigmoid(shared_gate[tok]) * part[ns][tid];
        out[(uint64_t)tok * args.out_rows + d] = o;
        if (n_hc) {
            device float *r_out = R + (uint64_t)tok * args.out_rows * n_hc;
            for (uint s = 0; s < n_hc; s++) r_out[s * args.out_rows + d] += wgt[s] * o;
        }
    }
}

struct ds4_metal_args_qwen4_moe_reduce {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t dim;
    uint32_t shared_src;    /* 0 none, 1 part slot n_slots, 2 shared buffer */
    uint32_t n_hc;          /* > 0: also R[s][d] += 2*sigmoid(inj[s]/hc) * out[d] */
    uint32_t part_stride;   /* slots per token in part */
    uint32_t pad1;
    uint32_t pad2;
};

/* out = sum_s weights[s] * part[s] (+ sigmoid(shared_gate) * shared), with
 * the hyper-connection combine folded in when n_hc is set. */
kernel void kernel_qwen4_moe_reduce(
        constant ds4_metal_args_qwen4_moe_reduce & args,
        device const float *part,        /* [T][part_stride][dim] */
        device const float *weights,     /* [T][n_slots] */
        device const float *shared_gate, /* [T] raw logit */
        device float       *out,         /* [T][dim] */
        device float       *R,           /* [T][n_hc*dim] */
        device const float *inj,         /* [T][n_hc*chunks][n_hc] norm partials */
        device const float *shared,      /* [T][dim] when shared_src == 2 */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const uint d = tgpig.x * ntg.x + tid;
    const uint tok = tgpig.y;
    if (tok >= args.n_tokens) return;
    threadgroup float wgt[8];
    if (args.n_hc && tid < args.n_hc) {
        wgt[tid] = qwen4_hc_inject_weight(inj + (uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS * args.n_hc, args.n_hc, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= args.dim) return;
    float acc = 0.0f;
    for (uint s = 0; s < args.n_slots; s++) {
        acc += weights[(uint64_t)tok * args.n_slots + s] *
               part[((uint64_t)tok * args.part_stride + s) * args.dim + d];
    }
    if (args.shared_src == 1) {
        acc += qwen4_sigmoid(shared_gate[tok]) * part[((uint64_t)tok * args.part_stride + args.n_slots) * args.dim + d];
    } else if (args.shared_src == 2) {
        acc += qwen4_sigmoid(shared_gate[tok]) * shared[(uint64_t)tok * args.dim + d];
    }
    out[(uint64_t)tok * args.dim + d] = acc;
    if (args.n_hc) {
        device float *r = R + (uint64_t)tok * args.dim * args.n_hc;
        for (uint s = 0; s < args.n_hc; s++) r[s * args.dim + d] += wgt[s] * acc;
    }
}

/* --- prefill: expert-grouped GEMMs -------------------------------------- */

struct ds4_metal_args_qwen4_moe_mm {
    uint32_t n_tokens;
    uint32_t n_slots;
    uint32_t n_out;        /* slots per token in the mid/part layout */
    uint32_t in_dim;
    uint32_t out_rows;
    uint32_t weight_type;  /* 2 q4_0, 8 q8_0, 10 q2_K, 12 q4_K, 16 iq2_xxs, 39 mxfp4 */
    uint32_t row_bytes;
    uint32_t list_cap;
    uint64_t expert_bytes;
    uint32_t n_expert;
    uint32_t tiles_per_launch;
    uint32_t pad0;
    uint32_t pad1;
};

#define QWEN4_MM_ROWS 32
#define QWEN4_MM_TOKS 8

/* Per-expert (token, slot) lists from the router selection.  One threadgroup
 * per dispatch; counts live in threadgroup memory until the end. */
kernel void kernel_qwen4_moe_build_lists(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const int32_t *selected,   /* [T][n_slots] */
        device int32_t       *lists,      /* [n_expert][list_cap]: t*n_slots + slot */
        device int32_t       *counts,     /* [n_expert] */
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    threadgroup atomic_int cnt[QWEN4_ROUTER_MAX_EXPERT];
    const uint nth = ntg.x;
    for (uint e = tid; e < args.n_expert; e += nth) atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_pairs = args.n_tokens * args.n_slots;
    for (uint p = tid; p < n_pairs; p += nth) {
        const uint e = (uint)selected[p];
        if (e >= args.n_expert) continue;
        const int slot = atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
        if ((uint)slot < args.list_cap) lists[(uint64_t)e * args.list_cap + (uint)slot] = (int32_t)p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < args.n_expert; e += nth) {
        int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
        counts[e] = c < (int)args.list_cap ? c : (int)args.list_cap;
    }
}

/* dequantize 8 consecutive values (quarter q of 32-wide block b of a row) */
template <typename D>
static inline void qwen4_mm_stage8(device const char *row, uint b, uint q, uint type, threadgroup D *dst) {
    if (type == 2) {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 18);
        const float d = (float)(*(device const half *)blk);
        const uint base = (q & 1u) * 8u;
        const bool high = q >= 2u;
        for (uint i = 0; i < 8; i++) {
            const uint byte = blk[2u + base + i];
            const uint code = high ? (byte >> 4u) : (byte & 0xFu);
            dst[i] = (D)(d * ((float)code - 8.0f));
        }
        return;
    }
    if (type == 12) {
        const uint sb = b / 8, group = b % 8, l = q * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 144);
        const float d = (float)(*(device const half *)blk);
        const float dmin = (float)(*(device const half *)(blk + 2));
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
        else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
        const float ds = d * (float)s, dm = dmin * (float)mn;
        device const uchar *qs = blk + 16 + (group >> 1) * 32 + l;
        const uint shift = (group & 1u) * 4u;
        for (uint i = 0; i < 8; i++) dst[i] = (D)(ds * (float)((qs[i] >> shift) & 0xFu) - dm);
        return;
    }
    if (type == 10) {
        const uint sb = b / 8, group = (b % 8) * 2 + q / 2, l = (q % 2) * 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 84);
        const float d = (float)(*(device const half *)(blk + 80));
        const float dmin = (float)(*(device const half *)(blk + 82));
        const uint sc = blk[group];
        const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
        device const uchar *qs = blk + 16 + 32u * (group / 8u) + 16u * (group & 1u) + l;
        const uint shift = ((group / 2u) & 3u) * 2u;
        for (uint i = 0; i < 8; i++) dst[i] = (D)(ds * (float)((qs[i] >> shift) & 3u) - dm);
        return;
    }
    if (type == 16) {
        const uint sb = b / 8, ib32 = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 66);
        const float d = (float)(*(device const half *)blk);
        device const ushort *q2 = (device const ushort *)(blk + 2) + 4 * ib32;
        const uint aux_g = (uint)q2[0] | ((uint)q2[1] << 16);
        const uint aux_s = (uint)q2[2] | ((uint)q2[3] << 16);
        const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
        constant const uchar *grid = (constant const uchar *)(ds4_metal_iq2xxs_grid + ((aux_g >> (8 * q)) & 0xFFu));
        const uint signs = ds4_metal_ksigns_iq2xs[(aux_s >> (7 * q)) & 127u];
        for (uint i = 0; i < 8; i++) dst[i] = (D)(dl * (float)grid[i] * ((signs >> i) & 1u ? -1.0f : 1.0f));
        return;
    }
    if (type == 8) {
        device const char *blk = row + (uint64_t)b * 34;
        const float d = (float)(*(device const half *)blk);
        const packed_char4 q0 = *(device const packed_char4 *)(blk + 2 + q * 8);   /* 2-byte aligned */
        const packed_char4 q1 = *(device const packed_char4 *)(blk + 6 + q * 8);
        dst[0] = (D)(d * (float)q0.x); dst[1] = (D)(d * (float)q0.y); dst[2] = (D)(d * (float)q0.z); dst[3] = (D)(d * (float)q0.w);
        dst[4] = (D)(d * (float)q1.x); dst[5] = (D)(d * (float)q1.y); dst[6] = (D)(d * (float)q1.z); dst[7] = (D)(d * (float)q1.w);
    } else {
        device const uchar *blk = (device const uchar *)(row + (uint64_t)b * 17);
        const float d = ds4_metal_e8m0_to_f32(blk[0]);
        const uint base = (q & 1u) * 8;
        const bool hi = q >= 2;
        for (uint i = 0; i < 8; i++) {
            const uint byte = blk[1 + base + i];
            dst[i] = (D)(d * ds4_metal_mxfp4_values[hi ? (byte >> 4) : (byte & 0xfu)]);
        }
    }
}

/* dequantize 16 consecutive values (quarters q0 and q0 + 1 of block b, q0
 * even): the K-quant scales are unpacked once and the nibbles read as one
 * 16-byte word; other types take two 8-value steps */
template <typename D>
static inline void qwen4_mm_stage16(device const char *row, uint b, uint q0, uint type, threadgroup D *dst) {
    if (type == 12) {
        const uint sb = b / 8, group = b % 8;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 144);
        const float d = (float)(*(device const half *)blk);
        const float dmin = (float)(*(device const half *)(blk + 2));
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (group < 4) { s = sc[group] & 63u; mn = sc[group + 4] & 63u; }
        else { s = (sc[group + 4] & 0xFu) | ((sc[group - 4] & 0xC0u) >> 2); mn = (sc[group + 4] >> 4) | ((sc[group] & 0xC0u) >> 2); }
        const float ds = d * (float)s, dm = dmin * (float)mn;
        const uint4 v = *(device const uint4 *)(blk + 16 + (group >> 1) * 32 + q0 * 8);
        const uint shift = (group & 1u) * 4u;
        for (uint i = 0; i < 16; i++) dst[i] = (D)(ds * (float)((v[i >> 2] >> (8u * (i & 3u) + shift)) & 0xFu) - dm);
        return;
    }
    if (type == 10) {
        const uint sb = b / 8, group = (b % 8) * 2 + q0 / 2;
        device const uchar *blk = (device const uchar *)(row + (uint64_t)sb * 84);
        const float d = (float)(*(device const half *)(blk + 80));
        const float dmin = (float)(*(device const half *)(blk + 82));
        const uint sc = blk[group];
        const float ds = d * (float)(sc & 0xFu), dm = dmin * (float)(sc >> 4);
        device const uint *qs = (device const uint *)(blk + 16 + 32u * (group / 8u) + 16u * (group & 1u));
        const uint shift = ((group / 2u) & 3u) * 2u;
        for (uint i = 0; i < 16; i++) dst[i] = (D)(ds * (float)((qs[i >> 2] >> (8u * (i & 3u) + shift)) & 3u) - dm);
        return;
    }
    qwen4_mm_stage8(row, b, q0, type, dst);
    qwen4_mm_stage8(row, b, q0 + 1, type, dst + 8);
}

#define QWEN4_MM_KS 64   /* K per staging step (two 32-blocks) */
#define QWEN4_MM_NT 4    /* 8-token tiles per staged weight tile */
#define QWEN4_MM_TT (QWEN4_MM_TOKS * QWEN4_MM_NT)

/* mid[t][slot][r] = silu(gate . x) * (up . x) for every (token, slot) routed
 * to expert e, as 32-row x 32-token tiles: A (weights, half) and B
 * (activations, half) are staged in threadgroup memory per 64-wide K step
 * and multiplied with simdgroup matrices into float accumulators, so each
 * expert row is read once per token tile. */
kernel void kernel_qwen4_moe_mm_mid(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *x,          /* [T][in_dim] */
        device float         *mid,        /* [T][n_out][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint rb = tgpig.x, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    threadgroup half Ag[QWEN4_MM_ROWS * QWEN4_MM_KS];
    threadgroup half Au[QWEN4_MM_ROWS * QWEN4_MM_KS];
    threadgroup half Bs[QWEN4_MM_KS * QWEN4_MM_TT];
    threadgroup float Cs[4][2][64];
    device const char *gbase = gate_base + (uint64_t)e * args.expert_bytes;
    device const char *ubase = up_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * QWEN4_MM_ROWS;
    const uint nk = args.in_dim / QWEN4_MM_KS;
    for (uint tile = tgpig.z; tile * QWEN4_MM_TT < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * QWEN4_MM_TT;
        const uint n_tile = min((uint)QWEN4_MM_TT, count - t0);
        simdgroup_float8x8 Cg[QWEN4_MM_NT], Cu[QWEN4_MM_NT];
        for (uint nt = 0; nt < QWEN4_MM_NT; nt++) {
            Cg[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        const uint my_tok = tid % QWEN4_MM_TT;
        const int my_pair = my_tok < n_tile ? list[t0 + my_tok] : -1;
        const uint my_t = my_pair >= 0 ? (uint)my_pair / args.n_slots : 0;
        for (uint kb = 0; kb < nk; kb++) {
            /* A: 32 rows x 64 k; thread = (row, 16-wide slice) */
            {
                const uint r = tid / 4, q = tid % 4;   /* q: 16-value half of one of the two 32-blocks */
                threadgroup half *dg = Ag + r * QWEN4_MM_KS + q * 16;
                threadgroup half *du = Au + r * QWEN4_MM_KS + q * 16;
                if (row0 + r < args.out_rows) {
                    device const char *grow = gbase + (uint64_t)(row0 + r) * args.row_bytes;
                    device const char *urow = ubase + (uint64_t)(row0 + r) * args.row_bytes;
                    const uint b = kb * 2 + (q >> 1), quarter0 = (q & 1) * 2;
                    qwen4_mm_stage16(grow, b, quarter0, args.weight_type, dg);
                    qwen4_mm_stage16(urow, b, quarter0, args.weight_type, du);
                } else {
                    for (uint i = 0; i < 16; i++) { dg[i] = 0.0h; du[i] = 0.0h; }
                }
            }
            /* B: 64 k x 32 tokens; thread = (token, 16 k values) */
            {
                const uint tok = tid % QWEN4_MM_TT, kq = tid / QWEN4_MM_TT;
                device const float *xr = x + (uint64_t)my_t * args.in_dim + kb * QWEN4_MM_KS + kq * 16;
                for (uint j = 0; j < 16; j += 4) {
                    const float4 v = my_pair >= 0 ? *(device const float4 *)(xr + j) : float4(0.0f);
                    Bs[(kq * 16 + j + 0) * QWEN4_MM_TT + tok] = (half)v.x;
                    Bs[(kq * 16 + j + 1) * QWEN4_MM_TT + tok] = (half)v.y;
                    Bs[(kq * 16 + j + 2) * QWEN4_MM_TT + tok] = (half)v.z;
                    Bs[(kq * 16 + j + 3) * QWEN4_MM_TT + tok] = (half)v.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < QWEN4_MM_KS / 8; sub++) {
                simdgroup_half8x8 ag, au, b;
                simdgroup_load(ag, Ag + (sgitg * 8) * QWEN4_MM_KS + sub * 8, QWEN4_MM_KS, 0, false);
                simdgroup_load(au, Au + (sgitg * 8) * QWEN4_MM_KS + sub * 8, QWEN4_MM_KS, 0, false);
                for (uint nt = 0; nt < QWEN4_MM_NT; nt++) {
                    simdgroup_load(b, Bs + sub * 8 * QWEN4_MM_TT + nt * 8, QWEN4_MM_TT, 0, false);
                    simdgroup_multiply_accumulate(Cg[nt], ag, b, Cg[nt]);
                    simdgroup_multiply_accumulate(Cu[nt], au, b, Cu[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint nt = 0; nt < QWEN4_MM_NT; nt++) {
            simdgroup_store(Cg[nt], Cs[sgitg][0], 8, 0, false);
            simdgroup_store(Cu[nt], Cs[sgitg][1], 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4 * 64; idx += 128) {
                const uint sg = idx / 64, el = idx % 64, r = el / 8, tok = nt * 8 + el % 8;
                const uint row = row0 + sg * 8 + r;
                if (tok >= n_tile || row >= args.out_rows) continue;
                const int pair = list[t0 + tok];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                const float g = Cs[sg][0][el], u = Cs[sg][1][el];
                mid[((uint64_t)t * args.n_out + slot) * args.out_rows + row] = qwen4_silu(g) * u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* part[t][slot][r] = down . mid[t][slot], same tiling with mid as B */
kernel void kernel_qwen4_moe_mm_down(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *midv,       /* [T][n_out][in_dim] */
        device float         *part,       /* [T][n_out][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint rb = tgpig.x, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    threadgroup half As[QWEN4_MM_ROWS * QWEN4_MM_KS];
    threadgroup half Bs[QWEN4_MM_KS * QWEN4_MM_TT];
    threadgroup float Cs[4][64];
    device const char *dbase = down_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * QWEN4_MM_ROWS;
    const uint nk = args.in_dim / QWEN4_MM_KS;
    for (uint tile = tgpig.z; tile * QWEN4_MM_TT < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * QWEN4_MM_TT;
        const uint n_tile = min((uint)QWEN4_MM_TT, count - t0);
        simdgroup_float8x8 C[QWEN4_MM_NT];
        for (uint nt = 0; nt < QWEN4_MM_NT; nt++) C[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint my_tok = tid % QWEN4_MM_TT;
        const int my_pair = my_tok < n_tile ? list[t0 + my_tok] : -1;
        const uint64_t my_row = my_pair >= 0 ?
            ((uint64_t)((uint)my_pair / args.n_slots) * args.n_out + (uint)my_pair % args.n_slots) : 0;
        for (uint kb = 0; kb < nk; kb++) {
            {
                const uint r = tid / 4, q = tid % 4;
                threadgroup half *dd = As + r * QWEN4_MM_KS + q * 16;
                if (row0 + r < args.out_rows) {
                    device const char *drow = dbase + (uint64_t)(row0 + r) * args.row_bytes;
                    const uint b = kb * 2 + (q >> 1), quarter0 = (q & 1) * 2;
                    qwen4_mm_stage16(drow, b, quarter0, args.weight_type, dd);
                } else {
                    for (uint i = 0; i < 16; i++) dd[i] = 0.0h;
                }
            }
            {
                const uint tok = tid % QWEN4_MM_TT, kq = tid / QWEN4_MM_TT;
                device const float *mr = midv + my_row * args.in_dim + kb * QWEN4_MM_KS + kq * 16;
                for (uint j = 0; j < 16; j += 4) {
                    const float4 v = my_pair >= 0 ? *(device const float4 *)(mr + j) : float4(0.0f);
                    Bs[(kq * 16 + j + 0) * QWEN4_MM_TT + tok] = (half)v.x;
                    Bs[(kq * 16 + j + 1) * QWEN4_MM_TT + tok] = (half)v.y;
                    Bs[(kq * 16 + j + 2) * QWEN4_MM_TT + tok] = (half)v.z;
                    Bs[(kq * 16 + j + 3) * QWEN4_MM_TT + tok] = (half)v.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < QWEN4_MM_KS / 8; sub++) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, As + (sgitg * 8) * QWEN4_MM_KS + sub * 8, QWEN4_MM_KS, 0, false);
                for (uint nt = 0; nt < QWEN4_MM_NT; nt++) {
                    simdgroup_load(b, Bs + sub * 8 * QWEN4_MM_TT + nt * 8, QWEN4_MM_TT, 0, false);
                    simdgroup_multiply_accumulate(C[nt], a, b, C[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint nt = 0; nt < QWEN4_MM_NT; nt++) {
            simdgroup_store(C[nt], Cs[sgitg], 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4 * 64; idx += 128) {
                const uint sg = idx / 64, el = idx % 64, r = el / 8, tok = nt * 8 + el % 8;
                const uint row = row0 + sg * 8 + r;
                if (tok >= n_tile || row >= args.out_rows) continue;
                const int pair = list[t0 + tok];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                part[((uint64_t)t * args.n_out + slot) * args.out_rows + row] = Cs[sg][el];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* Q4 prefill intermediate: down already rounds to half while
 * staging. Move that conversion to the producer and halve intermediate IO. */
kernel void kernel_qwen4_moe_mm_mid_half(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *x,          /* [T][in_dim] */
        device half          *mid,        /* [T][n_out][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint rb = tgpig.x, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    threadgroup half Ag[QWEN4_MM_ROWS * QWEN4_MM_KS];
    threadgroup half Au[QWEN4_MM_ROWS * QWEN4_MM_KS];
    threadgroup half Bs[QWEN4_MM_KS * QWEN4_MM_TT];
    threadgroup float Cs[4][2][64];
    device const char *gbase = gate_base + (uint64_t)e * args.expert_bytes;
    device const char *ubase = up_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * QWEN4_MM_ROWS;
    const uint nk = args.in_dim / QWEN4_MM_KS;
    for (uint tile = tgpig.z; tile * QWEN4_MM_TT < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * QWEN4_MM_TT;
        const uint n_tile = min((uint)QWEN4_MM_TT, count - t0);
        simdgroup_float8x8 Cg[QWEN4_MM_NT], Cu[QWEN4_MM_NT];
        for (uint nt = 0; nt < QWEN4_MM_NT; nt++) {
            Cg[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        const uint my_tok = tid % QWEN4_MM_TT;
        const int my_pair = my_tok < n_tile ? list[t0 + my_tok] : -1;
        const uint my_t = my_pair >= 0 ? (uint)my_pair / args.n_slots : 0;
        for (uint kb = 0; kb < nk; kb++) {
            /* A: 32 rows x 64 k; thread = (row, 16-wide slice) */
            {
                const uint r = tid / 4, q = tid % 4;   /* q: 16-value half of one of the two 32-blocks */
                threadgroup half *dg = Ag + r * QWEN4_MM_KS + q * 16;
                threadgroup half *du = Au + r * QWEN4_MM_KS + q * 16;
                if (row0 + r < args.out_rows) {
                    device const char *grow = gbase + (uint64_t)(row0 + r) * args.row_bytes;
                    device const char *urow = ubase + (uint64_t)(row0 + r) * args.row_bytes;
                    const uint b = kb * 2 + (q >> 1), quarter0 = (q & 1) * 2;
                    qwen4_mm_stage16(grow, b, quarter0, args.weight_type, dg);
                    qwen4_mm_stage16(urow, b, quarter0, args.weight_type, du);
                } else {
                    for (uint i = 0; i < 16; i++) { dg[i] = 0.0h; du[i] = 0.0h; }
                }
            }
            /* B: 64 k x 32 tokens; thread = (token, 16 k values) */
            {
                const uint tok = tid % QWEN4_MM_TT, kq = tid / QWEN4_MM_TT;
                device const float *xr = x + (uint64_t)my_t * args.in_dim + kb * QWEN4_MM_KS + kq * 16;
                for (uint j = 0; j < 16; j += 4) {
                    const float4 v = my_pair >= 0 ? *(device const float4 *)(xr + j) : float4(0.0f);
                    Bs[(kq * 16 + j + 0) * QWEN4_MM_TT + tok] = (half)v.x;
                    Bs[(kq * 16 + j + 1) * QWEN4_MM_TT + tok] = (half)v.y;
                    Bs[(kq * 16 + j + 2) * QWEN4_MM_TT + tok] = (half)v.z;
                    Bs[(kq * 16 + j + 3) * QWEN4_MM_TT + tok] = (half)v.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < QWEN4_MM_KS / 8; sub++) {
                simdgroup_half8x8 ag, au, b;
                simdgroup_load(ag, Ag + (sgitg * 8) * QWEN4_MM_KS + sub * 8, QWEN4_MM_KS, 0, false);
                simdgroup_load(au, Au + (sgitg * 8) * QWEN4_MM_KS + sub * 8, QWEN4_MM_KS, 0, false);
                for (uint nt = 0; nt < QWEN4_MM_NT; nt++) {
                    simdgroup_load(b, Bs + sub * 8 * QWEN4_MM_TT + nt * 8, QWEN4_MM_TT, 0, false);
                    simdgroup_multiply_accumulate(Cg[nt], ag, b, Cg[nt]);
                    simdgroup_multiply_accumulate(Cu[nt], au, b, Cu[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint nt = 0; nt < QWEN4_MM_NT; nt++) {
            simdgroup_store(Cg[nt], Cs[sgitg][0], 8, 0, false);
            simdgroup_store(Cu[nt], Cs[sgitg][1], 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4 * 64; idx += 128) {
                const uint sg = idx / 64, el = idx % 64, r = el / 8, tok = nt * 8 + el % 8;
                const uint row = row0 + sg * 8 + r;
                if (tok >= n_tile || row >= args.out_rows) continue;
                const int pair = list[t0 + tok];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                const float g = Cs[sg][0][el], u = Cs[sg][1][el];
                mid[((uint64_t)t * args.n_out + slot) * args.out_rows + row] = qwen4_silu(g) * u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* part[t][slot][r] = down . mid[t][slot], same tiling with mid as B */
kernel void kernel_qwen4_moe_mm_down_half(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const half    *midv,       /* [T][n_out][in_dim] */
        device float         *part,       /* [T][n_out][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint rb = tgpig.x, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    threadgroup half As[QWEN4_MM_ROWS * QWEN4_MM_KS];
    threadgroup half Bs[QWEN4_MM_KS * QWEN4_MM_TT];
    threadgroup float Cs[4][64];
    device const char *dbase = down_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * QWEN4_MM_ROWS;
    const uint nk = args.in_dim / QWEN4_MM_KS;
    for (uint tile = tgpig.z; tile * QWEN4_MM_TT < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * QWEN4_MM_TT;
        const uint n_tile = min((uint)QWEN4_MM_TT, count - t0);
        simdgroup_float8x8 C[QWEN4_MM_NT];
        for (uint nt = 0; nt < QWEN4_MM_NT; nt++) C[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint my_tok = tid % QWEN4_MM_TT;
        const int my_pair = my_tok < n_tile ? list[t0 + my_tok] : -1;
        const uint64_t my_row = my_pair >= 0 ?
            ((uint64_t)((uint)my_pair / args.n_slots) * args.n_out + (uint)my_pair % args.n_slots) : 0;
        for (uint kb = 0; kb < nk; kb++) {
            {
                const uint r = tid / 4, q = tid % 4;
                threadgroup half *dd = As + r * QWEN4_MM_KS + q * 16;
                if (row0 + r < args.out_rows) {
                    device const char *drow = dbase + (uint64_t)(row0 + r) * args.row_bytes;
                    const uint b = kb * 2 + (q >> 1), quarter0 = (q & 1) * 2;
                    qwen4_mm_stage16(drow, b, quarter0, args.weight_type, dd);
                } else {
                    for (uint i = 0; i < 16; i++) dd[i] = 0.0h;
                }
            }
            {
                const uint tok = tid % QWEN4_MM_TT, kq = tid / QWEN4_MM_TT;
                device const half *mr = midv + my_row * args.in_dim + kb * QWEN4_MM_KS + kq * 16;
                for (uint j = 0; j < 16; j += 4) {
                    const float4 v = my_pair >= 0 ? float4(*(device const half4 *)(mr + j)) : float4(0.0f);
                    Bs[(kq * 16 + j + 0) * QWEN4_MM_TT + tok] = (half)v.x;
                    Bs[(kq * 16 + j + 1) * QWEN4_MM_TT + tok] = (half)v.y;
                    Bs[(kq * 16 + j + 2) * QWEN4_MM_TT + tok] = (half)v.z;
                    Bs[(kq * 16 + j + 3) * QWEN4_MM_TT + tok] = (half)v.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0; sub < QWEN4_MM_KS / 8; sub++) {
                simdgroup_half8x8 a, b;
                simdgroup_load(a, As + (sgitg * 8) * QWEN4_MM_KS + sub * 8, QWEN4_MM_KS, 0, false);
                for (uint nt = 0; nt < QWEN4_MM_NT; nt++) {
                    simdgroup_load(b, Bs + sub * 8 * QWEN4_MM_TT + nt * 8, QWEN4_MM_TT, 0, false);
                    simdgroup_multiply_accumulate(C[nt], a, b, C[nt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint nt = 0; nt < QWEN4_MM_NT; nt++) {
            simdgroup_store(C[nt], Cs[sgitg], 8, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 4 * 64; idx += 128) {
                const uint sg = idx / 64, el = idx % 64, r = el / 8, tok = nt * 8 + el % 8;
                const uint row = row0 + sg * 8 + r;
                if (tok >= n_tile || row >= args.out_rows) continue;
                const int pair = list[t0 + tok];
                const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
                part[((uint64_t)t * args.n_out + slot) * args.out_rows + row] = Cs[sg][el];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

}

#ifdef DS4_METAL_HAS_TENSOR
/* Q4_K raw-load register reuse for NAX prefill (upstream e73e516e): retains
 * the 16-byte superblock header across eight 32-weight groups and the 16-byte
 * quant word across each low/high-nibble pair, with identical dequantization. */
struct qwen4_q4k_raw16 {
    uint4 h;
    uint4 q;
};

static inline void qwen4_q4k_stage16_cached(thread qwen4_q4k_raw16 &r,
        device const char *row, uint b, uint q0, threadgroup half *dst) {
    const uint group = b % 8;
    device const uchar *blk = (device const uchar *)(row + (uint64_t)(b / 8) * 144);
    if (group == 0) r.h = *(device const uint4 *)blk;
    if ((group & 1u) == 0) r.q = *(device const uint4 *)(blk + 16 + (group >> 1) * 32 + q0 * 8);
    const float d = (float)as_type<half>((ushort)(r.h.x & 0xFFFFu));
    const float dmin = (float)as_type<half>((ushort)(r.h.x >> 16));
    const uint scw[3] = { r.h.y, r.h.z, r.h.w };
#define QWEN4_SCB(i) ((scw[(i) >> 2] >> (8u * ((i) & 3u))) & 0xFFu)
    uint sN, mn;
    if (group < 4) { sN = QWEN4_SCB(group) & 63u; mn = QWEN4_SCB(group + 4) & 63u; }
    else { sN = (QWEN4_SCB(group + 4) & 0xFu) | ((QWEN4_SCB(group - 4) & 0xC0u) >> 2); mn = (QWEN4_SCB(group + 4) >> 4) | ((QWEN4_SCB(group) & 0xC0u) >> 2); }
#undef QWEN4_SCB
    const float ds = d * (float)sN, dm = dmin * (float)mn;
    const uint shift = (group & 1u) * 4u;
    for (uint i = 0; i < 16; i++) dst[i] = (half)(ds * (float)((r.q[i >> 2] >> (8u * (i & 3u) + shift)) & 0xFu) - dm);
}

/* Routed Qwen expert tiles on the Metal 4 tensor API.  Each threadgroup
 * computes 64 expert rows by NR1 routed tokens while reusing every
 * dequantized weight tile.  Operands are rounded to the same half values as
 * the simdgroup implementation; cooperative matmul changes only the floating
 * point accumulation order. */
template <int NR1>
kernel void kernel_qwen4_moe_mm_mid_nax_t(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char    *gate_base,
        device const char    *up_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *x,
        device float         *mid,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NK = 32;
    constexpr int NB = NR1 * 4 / 128;
    const uint rb = tgpig.x, tile0 = tgpig.z, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    threadgroup half *Ag = (threadgroup half *)shmem;
    threadgroup half *Au = (threadgroup half *)(shmem + 4096);
    threadgroup half *Bs = (threadgroup half *)(shmem + 8192);
    threadgroup float *Cs = (threadgroup float *)shmem;
    device const char *gbase = gate_base + (uint64_t)e * args.expert_bytes;
    device const char *ubase = up_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * NR0;
    const uint nk = args.in_dim / NK;
    auto tA_g = tensor(Ag, dextents<int32_t, 2>(NK, NR0));
    auto tA_u = tensor(Au, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor(Bs, dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false,
             matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    const uint ar = tid / 2, aq = tid % 2;
    for (uint tile = tile0; tile * NR1 < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * NR1;
        const uint n_tile = min((uint)NR1, count - t0);
        auto cG = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA_g), float>();
        auto cU = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA_u), float>();
#pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i)
            if (cG.is_valid_element(i)) cG[i] = 0.0f;
#pragma unroll
        for (uint16_t i = 0; i < cU.get_capacity(); ++i)
            if (cU.is_valid_element(i)) cU[i] = 0.0f;
        device const float *xr[NB];
        threadgroup half *bdst[NB];
#pragma unroll
        for (int b = 0; b < NB; b++) {
            const uint item = (uint)tid + (uint)b * 128u;
            const uint tok = item / 4u, kq = item % 4u;
            const int pair = tok < n_tile ? list[t0 + tok] : -1;
            xr[b] = pair >= 0 ? x + (uint64_t)((uint)pair / args.n_slots) * args.in_dim + kq * 8u
                              : (device const float *)0;
            bdst[b] = Bs + tok * NK + kq * 8u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qwen4_q4k_raw16 rg = {0}, ru = {0};
        device const char *grow = gbase + (uint64_t)(row0 + ar) * args.row_bytes;
        device const char *urow = ubase + (uint64_t)(row0 + ar) * args.row_bytes;
        const bool a_row = row0 + ar < args.out_rows;
        for (uint kb = 0; kb < nk; kb++) {
            threadgroup half *dg = Ag + ar * NK + aq * 16;
            threadgroup half *du = Au + ar * NK + aq * 16;
            if (a_row) {
                if (args.weight_type == 12) {
                    qwen4_q4k_stage16_cached(rg, grow, kb, aq * 2, dg);
                    qwen4_q4k_stage16_cached(ru, urow, kb, aq * 2, du);
                } else {
                    qwen4_mm_stage16(grow, kb, aq * 2, args.weight_type, dg);
                    qwen4_mm_stage16(urow, kb, aq * 2, args.weight_type, du);
                }
            } else {
                for (uint i = 0; i < 16; i++) { dg[i] = 0.0h; du[i] = 0.0h; }
            }
#pragma unroll
            for (int b = 0; b < NB; b++) {
                threadgroup half *dst = bdst[b];
                if (xr[b]) {
                    const float4 v0 = *(device const float4 *)(xr[b] + kb * NK);
                    const float4 v1 = *(device const float4 *)(xr[b] + kb * NK + 4);
                    dst[0] = (half)v0.x; dst[1] = (half)v0.y;
                    dst[2] = (half)v0.z; dst[3] = (half)v0.w;
                    dst[4] = (half)v1.x; dst[5] = (half)v1.y;
                    dst[6] = (half)v1.z; dst[7] = (half)v1.w;
                } else {
                    for (uint i = 0; i < 8; i++) dst[i] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mB = tB.slice(0, 0);
            auto mAg = tA_g.slice(0, 0);
            auto mAu = tA_u.slice(0, 0);
            mm.run(mB, mAg, cG);
            mm.run(mB, mAu, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i)
            if (cG.is_valid_element(i)) cG[i] = qwen4_silu(cG[i]) * cU[i];
        auto tC = tensor(Cs, dextents<int32_t, 2>(NR0, NR1));
        cG.store(tC.slice(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += 4) {
            const int pair = list[t0 + j];
            const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
            device float *out = mid + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            for (uint i = tiisg; i < NR0 && row0 + i < args.out_rows; i += 32)
                out[i] = Cs[j * NR0 + i];
        }
    }
}

template <int NR1>
kernel void kernel_qwen4_moe_mm_down_nax_t(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const char    *down_base,
        device const int32_t *lists,
        device const int32_t *counts,
        device const float   *midv,
        device float         *part,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NK = 32;
    constexpr int NB = NR1 * 4 / 128;
    const uint rb = tgpig.x, tile0 = tgpig.z, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    threadgroup half *As = (threadgroup half *)shmem;
    threadgroup half *Bs = (threadgroup half *)(shmem + 4096);
    threadgroup float *Cs = (threadgroup float *)shmem;
    device const char *dbase = down_base + (uint64_t)e * args.expert_bytes;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * NR0;
    const uint nk = args.in_dim / NK;
    auto tA = tensor(As, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor(Bs, dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false,
             matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    const uint ar = tid / 2, aq = tid % 2;
    for (uint tile = tile0; tile * NR1 < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * NR1;
        const uint n_tile = min((uint)NR1, count - t0);
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
#pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        device const float *mr[NB];
        threadgroup half *bdst[NB];
#pragma unroll
        for (int b = 0; b < NB; b++) {
            const uint item = (uint)tid + (uint)b * 128u;
            const uint tok = item / 4u, kq = item % 4u;
            const int pair = tok < n_tile ? list[t0 + tok] : -1;
            mr[b] = pair >= 0
                ? midv + ((uint64_t)((uint)pair / args.n_slots) * args.n_out +
                          (uint)pair % args.n_slots) * args.in_dim + kq * 8u
                : (device const float *)0;
            bdst[b] = Bs + tok * NK + kq * 8u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qwen4_q4k_raw16 rd = {0};
        device const char *drow = dbase + (uint64_t)(row0 + ar) * args.row_bytes;
        const bool a_row = row0 + ar < args.out_rows;
        for (uint kb = 0; kb < nk; kb++) {
            threadgroup half *dd = As + ar * NK + aq * 16;
            if (a_row) {
                if (args.weight_type == 12)
                    qwen4_q4k_stage16_cached(rd, drow, kb, aq * 2, dd);
                else
                    qwen4_mm_stage16(drow, kb, aq * 2, args.weight_type, dd);
            } else {
                for (uint i = 0; i < 16; i++) dd[i] = 0.0h;
            }
#pragma unroll
            for (int b = 0; b < NB; b++) {
                threadgroup half *dst = bdst[b];
                if (mr[b]) {
                    const float4 v0 = *(device const float4 *)(mr[b] + kb * NK);
                    const float4 v1 = *(device const float4 *)(mr[b] + kb * NK + 4);
                    dst[0] = (half)v0.x; dst[1] = (half)v0.y;
                    dst[2] = (half)v0.z; dst[3] = (half)v0.w;
                    dst[4] = (half)v1.x; dst[5] = (half)v1.y;
                    dst[6] = (half)v1.z; dst[7] = (half)v1.w;
                } else {
                    for (uint i = 0; i < 8; i++) dst[i] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mB = tB.slice(0, 0);
            auto mA = tA.slice(0, 0);
            mm.run(mB, mA, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tC = tensor(Cs, dextents<int32_t, 2>(NR0, NR1));
        cT.store(tC.slice(0, 0));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += 4) {
            const int pair = list[t0 + j];
            const uint t = (uint)pair / args.n_slots, slot = (uint)pair % args.n_slots;
            device float *out = part + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            for (uint i = tiisg; i < NR0 && row0 + i < args.out_rows; i += 32)
                out[i] = Cs[j * NR0 + i];
        }
    }
}

#define QWEN4_NAX_MID_SIG constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, threadgroup char *, uint3, ushort, ushort, ushort
#define QWEN4_NAX_DOWN_SIG constant ds4_metal_args_qwen4_moe_mm &, device const char *, device const int32_t *, device const int32_t *, device const float *, device float *, threadgroup char *, uint3, ushort, ushort, ushort
template [[host_name("kernel_qwen4_moe_mm_mid_nax")]] kernel void kernel_qwen4_moe_mm_mid_nax_t<32>(QWEN4_NAX_MID_SIG);
template [[host_name("kernel_qwen4_moe_mm_mid_nax64")]] kernel void kernel_qwen4_moe_mm_mid_nax_t<64>(QWEN4_NAX_MID_SIG);
template [[host_name("kernel_qwen4_moe_mm_down_nax")]] kernel void kernel_qwen4_moe_mm_down_nax_t<32>(QWEN4_NAX_DOWN_SIG);
template [[host_name("kernel_qwen4_moe_mm_down_nax64")]] kernel void kernel_qwen4_moe_mm_down_nax_t<64>(QWEN4_NAX_DOWN_SIG);
#undef QWEN4_NAX_MID_SIG
#undef QWEN4_NAX_DOWN_SIG

// M5 Metal 4 INT8 NAX MoE mid (64x64, NK=64, 16KB shmem): gate+up int8 W x int8 x -> int32 -> SiLU*up -> float mid.
kernel void kernel_qwen4_moe_mm_mid_int8_nax64(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const int8_t  *gate_q,
        device const float   *gate_sc,
        device const int8_t  *up_q,
        device const float   *up_sc,
        device const int32_t *lists,
        device const int32_t *counts,
        device const int8_t  *x_q,
        device const float   *x_sc,
        device float         *mid,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NR1 = 64, NK = 64;
    const uint rb = tgpig.x, tile0 = tgpig.z, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    threadgroup int8_t *Ag = (threadgroup int8_t *)shmem;
    threadgroup int8_t *Au = (threadgroup int8_t *)(shmem + 4096);
    threadgroup int8_t *Bs = (threadgroup int8_t *)(shmem + 8192);
    threadgroup float *gs_s = (threadgroup float *)(shmem + 12288);
    threadgroup float *us_s = (threadgroup float *)(shmem + 12544);
    threadgroup float *xs_s = (threadgroup float *)(shmem + 12800);
    threadgroup float *Cs = (threadgroup float *)shmem;
    const uint64_t exp_elems = (uint64_t)args.out_rows * args.in_dim;
    device const int8_t *gbase = gate_q + (uint64_t)e * exp_elems;
    device const int8_t *ubase = up_q + (uint64_t)e * exp_elems;
    device const float *gsc_base = gate_sc + (uint64_t)e * args.out_rows;
    device const float *usc_base = up_sc + (uint64_t)e * args.out_rows;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * NR0;
    const uint nk = args.in_dim / NK;
    auto tAg = tensor(Ag, dextents<int32_t, 2>(NK, NR0));
    auto tAu = tensor(Au, dextents<int32_t, 2>(NK, NR0));
    auto tB  = tensor(Bs, dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false,
             matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    const uint ar = tid >> 1, aq = tid & 1;
    const bool a_row = row0 + ar < args.out_rows;
    device const int8_t *grow = gbase + (uint64_t)(row0 + ar) * args.in_dim + aq * 32u;
    device const int8_t *urow = ubase + (uint64_t)(row0 + ar) * args.in_dim + aq * 32u;

    for (uint tile = tile0; tile * NR1 < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * NR1;
        const uint n_tile = min((uint)NR1, count - t0);
        auto cG = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tAg), int32_t>();
        auto cU = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tAu), int32_t>();
#pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i)
            if (cG.is_valid_element(i)) { cG[i] = 0; cU[i] = 0; }
        const int pair = ar < n_tile ? list[t0 + ar] : -1;
        const uint tok_id = pair >= 0 ? (uint)pair / args.n_slots : 0u;
        device const int8_t *xrow = pair >= 0 ? x_q + (uint64_t)tok_id * args.in_dim + aq * 32u : (device const int8_t *)0;
        if (aq == 0) {
            gs_s[ar] = a_row ? gsc_base[row0 + ar] : 0.0f;
            us_s[ar] = a_row ? usc_base[row0 + ar] : 0.0f;
            xs_s[ar] = pair >= 0 ? x_sc[tok_id] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb = 0; kb < nk; kb++) {
            const uint off = kb * NK;
            *(threadgroup ulong4 *)(Ag + ar * NK + aq * 32u) = a_row ? *(device const ulong4 *)(grow + off) : ulong4(0);
            *(threadgroup ulong4 *)(Au + ar * NK + aq * 32u) = a_row ? *(device const ulong4 *)(urow + off) : ulong4(0);
            *(threadgroup ulong4 *)(Bs + ar * NK + aq * 32u) = xrow ? *(device const ulong4 *)(xrow + off) : ulong4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mB = tB.slice(0, 0);
            auto mAg = tAg.slice(0, 0);
            auto mAu = tAu.slice(0, 0);
            mm.run(mB, mAg, cG);
            mm.run(mB, mAu, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto cF = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tAg), float>();
#pragma unroll
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                const float xs = xs_s[idx[1]];
                const float g = float(cG[i]) * (gs_s[idx[0]] * xs);
                const float u = float(cU[i]) * (us_s[idx[0]] * xs);
                cF[i] = qwen4_silu(g) * u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tC = tensor(Cs, dextents<int32_t, 2>(NR0, NR1));
        auto mC = tC.slice(0, 0);
        cF.store(mC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += 4) {
            const int p = list[t0 + j];
            const uint t = (uint)p / args.n_slots, slot = (uint)p % args.n_slots;
            device float *out = mid + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            for (uint i = tiisg; i < NR0 && row0 + i < args.out_rows; i += 32)
                out[i] = Cs[j * NR0 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// M5 Metal 4 INT8 NAX MoE down (64x64, NK=64, 16KB shmem): down int8 W x int8 mid -> int32 -> float part.
kernel void kernel_qwen4_moe_mm_down_int8_nax64(
        constant ds4_metal_args_qwen4_moe_mm & args,
        device const int8_t  *down_q,
        device const float   *down_sc,
        device const int32_t *lists,
        device const int32_t *counts,
        device const int8_t  *mid_q,
        device const float   *mid_sc,
        device float         *part,
        threadgroup char     *shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64, NR1 = 64, NK = 64;
    const uint rb = tgpig.x, tile0 = tgpig.z, e = tgpig.y;
    if (e >= args.n_expert) return;
    const uint count = (uint)counts[e];
    threadgroup int8_t *As = (threadgroup int8_t *)shmem;
    threadgroup int8_t *Bs = (threadgroup int8_t *)(shmem + 4096);
    threadgroup float *ds_s = (threadgroup float *)(shmem + 8192);
    threadgroup float *ms_s = (threadgroup float *)(shmem + 8448);
    threadgroup float *Cs = (threadgroup float *)shmem;
    const uint64_t exp_elems = (uint64_t)args.out_rows * args.in_dim;
    device const int8_t *dbase = down_q + (uint64_t)e * exp_elems;
    device const float *dsc_base = down_sc + (uint64_t)e * args.out_rows;
    device const int32_t *list = lists + (uint64_t)e * args.list_cap;
    const uint row0 = rb * NR0;
    const uint nk = args.in_dim / NK;
    auto tA = tensor(As, dextents<int32_t, 2>(NK, NR0));
    auto tB = tensor(Bs, dextents<int32_t, 2>(NK, NR1));
    matmul2d<matmul2d_descriptor(NR1, NR0, NK, false, true, false,
             matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    const uint ar = tid >> 1, aq = tid & 1;
    const bool a_row = row0 + ar < args.out_rows;
    device const int8_t *drow = dbase + (uint64_t)(row0 + ar) * args.in_dim + aq * 32u;

    for (uint tile = tile0; tile * NR1 < count; tile += args.tiles_per_launch) {
        const uint t0 = tile * NR1;
        const uint n_tile = min((uint)NR1, count - t0);
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();
#pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
            if (cT.is_valid_element(i)) cT[i] = 0;
        const int pair = ar < n_tile ? list[t0 + ar] : -1;
        const uint64_t mrow_idx = pair >= 0
            ? (uint64_t)((uint)pair / args.n_slots) * args.n_out + ((uint)pair % args.n_slots)
            : 0u;
        device const int8_t *mrow = pair >= 0 ? mid_q + mrow_idx * args.in_dim + aq * 32u : (device const int8_t *)0;
        if (aq == 0) {
            ds_s[ar] = a_row ? dsc_base[row0 + ar] : 0.0f;
            ms_s[ar] = pair >= 0 ? mid_sc[mrow_idx] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kb = 0; kb < nk; kb++) {
            const uint off = kb * NK;
            *(threadgroup ulong4 *)(As + ar * NK + aq * 32u) = a_row ? *(device const ulong4 *)(drow + off) : ulong4(0);
            *(threadgroup ulong4 *)(Bs + ar * NK + aq * 32u) = mrow ? *(device const ulong4 *)(mrow + off) : ulong4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto mB = tB.slice(0, 0);
            auto mA = tA.slice(0, 0);
            mm.run(mB, mA, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto cF = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
#pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                cF[i] = float(cT[i]) * (ds_s[idx[0]] * ms_s[idx[1]]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tC = tensor(Cs, dextents<int32_t, 2>(NR0, NR1));
        auto mC = tC.slice(0, 0);
        cF.store(mC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = sgitg; j < n_tile; j += 4) {
            const int p = list[t0 + j];
            const uint t = (uint)p / args.n_slots, slot = (uint)p % args.n_slots;
            device float *out = part + ((uint64_t)t * args.n_out + slot) * args.out_rows + row0;
            for (uint i = tiisg; i < NR0 && row0 + i < args.out_rows; i += 32)
                out[i] = Cs[j * NR0 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* --- Chunkwise WY-Representation GDN Prefill on M5 BF16 NAX --------------
 * Ported from TurboNAX (credit: davidtai/turbonax, src/qwen4/gdn_chunk.metal).
 * Replaces sequential per-token GDN scan with BT=64 chunkwise WY transform
 * (DK=128, DV=128) on Metal 4 BF16 NAX with FP32 state accumulation.
 * Grid prep: (n_k_head, n_chunks, 1), TG (256, 1, 1).
 * Grid scan: (n_v_head * 4, 1, 1),    TG (128, 1, 1), DV_SPLIT=4 (DV_ROWS=32). */

struct ds4_metal_args_qwen4_gdn_wy {
    uint32_t n_tokens;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t n_chunks;
    uint32_t conv_dim;
    uint32_t pad0;
};

kernel void kernel_qwen4_gdn_wy_prep(
        constant ds4_metal_args_qwen4_gdn_wy & args [[buffer(0)]],
        device const float  * qkv   [[buffer(1)]],
        device const float  * ga    [[buffer(2)]],
        device const float  * gb    [[buffer(3)]],
        device bfloat       * q_bf  [[buffer(4)]],
        device bfloat       * k_bf  [[buffer(5)]],
        device bfloat       * w_bf  [[buffer(6)]],
        device bfloat       * u_bf  [[buffer(7)]],
        device bfloat       * a_bf  [[buffer(8)]],
        device float        * g_cum [[buffer(9)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    const uint hk = tgpig.x;
    const uint c  = tgpig.y;
    const uint Hk = args.n_k_head;
    const uint Hv = args.n_v_head;
    const uint n_chunks = args.n_chunks;
    if (hk >= Hk || c >= n_chunks) return;
    const uint gqa = Hv / Hk;
    const uint T = args.n_tokens;
    const uint conv_dim = args.conv_dim;
    const uint tok_base = c * 64u;
    const uint64_t qk_base = ((uint64_t)hk * n_chunks + c) * 64u * 128u;

    /* Phase 0: pack Q and K chunk [64, 128] into contiguous BF16 buffers (zero-padded). */
    for (uint idx = tid; idx < 64u * 32u; idx += 256u) {
        const uint r = idx >> 5;
        const uint d4 = (idx & 31u) << 2;
        const uint tok = tok_base + r;
        vec<bfloat, 4> qv = vec<bfloat, 4>(bfloat(0.0f));
        vec<bfloat, 4> kv = vec<bfloat, 4>(bfloat(0.0f));
        if (tok < T) {
            device const float *base_t = qkv + (uint64_t)tok * conv_dim;
            const float4 qf = *(device const float4 *)(base_t + hk * 128u + d4);
            const float4 kf = *(device const float4 *)(base_t + (Hk + hk) * 128u + d4);
            qv = vec<bfloat, 4>(bfloat(qf.x), bfloat(qf.y), bfloat(qf.z), bfloat(qf.w));
            kv = vec<bfloat, 4>(bfloat(kf.x), bfloat(kf.y), bfloat(kf.z), bfloat(kf.w));
        }
        *(device vec<bfloat, 4> *)(q_bf + qk_base + (uint64_t)r * 128u + d4) = qv;
        *(device vec<bfloat, 4> *)(k_bf + qk_base + (uint64_t)r * 128u + d4) = kv;
    }
    threadgroup_barrier(mem_flags::mem_device);

    /* Phase 1: compute K @ K^T and Q @ K^T [64, 64] once per (hk, chunk) on BF16 NAX. */
    constexpr auto qk128_desc = matmul2d_descriptor(
        64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk128_desc, execution_simdgroups<8>> op_qk128;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
        k_bf + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
        q_bf + qk_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
    auto c_kkt = op_qk128.template get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    auto c_qkt = op_qk128.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    op_qk128.run(tK, tK, c_kkt);
    op_qk128.run(tQ, tK, c_qkt);

    union PrepSmem {
        struct {
            bfloat t_bf[64 * 64];   /* 8,192 B */
            bfloat rhs64[64 * 64];  /* 8,192 B */
        } mat;                      /* 16,384 B */
        struct {
            union {
                float  f_blk[2][32 * 32]; /* 8,192 B: diag 32x32 T00, T11 */
                bfloat t_bf[64 * 64];     /* 8,192 B: aliases mat.t_bf */
            } top;
            bfloat scratch32[32 * 32];    /* 2,048 B: L10 */
            bfloat scratch32_b[32 * 32];  /* 2,048 B: T11 @ L10 */
            struct {
                float g_cum_s[64];
                float beta_s[64];
                float exp_pos_s[64];
                float exp_neg_s[64];
                float exp_lb_s[64];
                int   ok_flag;
            } meta;                       /* 1,284 B */
        } wy;                             /* 13,572 B <= 16,384 B */
    };
    threadgroup PrepSmem smem __attribute__((aligned(16)));

    constexpr auto m32_desc = matmul2d_descriptor(
        32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<m32_desc, execution_simdgroups<8>> op_m32;
    constexpr auto tw_desc = matmul2d_descriptor(
        64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<tw_desc, execution_simdgroups<8>> op_tw;
    constexpr auto tu_desc = matmul2d_descriptor(
        64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<tu_desc, execution_simdgroups<8>> op_tu;

    /* Precompute (row, col) coordinates for c_qkt / c_kkt once across all GQA heads. */
    constexpr int QK_CAP = 16;
    ushort qk_row[QK_CAP];
    ushort qk_col[QK_CAP];
    bool qk_all_valid = (int(c_qkt.get_capacity()) == QK_CAP);
    #pragma unroll
    for (int i = 0; i < QK_CAP; ++i) {
        if (i < int(c_qkt.get_capacity()) && c_qkt.is_valid_element(uint16_t(i))) {
            auto idx = c_qkt.get_multidimensional_index(uint16_t(i));
            qk_col[i] = ushort(idx[0]);
            qk_row[i] = ushort(idx[1]);
        } else {
            qk_all_valid = false;
            qk_col[i] = 0;
            qk_row[i] = 0;
        }
    }

    /* Phase 2: per GQA value head hv = hk + gqa_i * Hk (ds4 tiled GGUF head order). */
    for (uint gqa_i = 0u; gqa_i < gqa; ++gqa_i) {
        const uint hv = hk + gqa_i * Hk;
        const uint64_t ch_base = ((uint64_t)hv * n_chunks + c) * 64u * 128u;
        const uint64_t a_base  = ((uint64_t)hv * n_chunks + c) * 64u * 64u;
        const uint64_t gc_base = ((uint64_t)hv * n_chunks + c) * 64u;

        /* 2A: cumulative log-decay + beta tables in SMEM. */
        if (sg == 0u) {
            constexpr float LOG2E = 1.4426950408889634f;
            const uint tok0 = tok_base + lane;
            const uint tok1 = tok_base + 32u + lane;
            const float lg0 = (tok0 < T) ? metal::log(metal::max(ga[(uint64_t)tok0 * Hv + hv], 1e-20f)) : 0.0f;
            const float lg1 = (tok1 < T) ? metal::log(metal::max(ga[(uint64_t)tok1 * Hv + hv], 1e-20f)) : 0.0f;
            const float b0  = (tok0 < T) ? gb[(uint64_t)tok0 * Hv + hv] : 0.0f;
            const float b1  = (tok1 < T) ? gb[(uint64_t)tok1 * Hv + hv] : 0.0f;
            const float p0  = simd_prefix_inclusive_sum(lg0);
            const float tot = simd_broadcast(p0, ushort(31));
            const float p1  = tot + simd_prefix_inclusive_sum(lg1);
            g_cum[gc_base + lane]       = p0;
            g_cum[gc_base + 32u + lane] = p1;
            smem.wy.meta.g_cum_s[lane]       = p0;
            smem.wy.meta.g_cum_s[32u + lane] = p1;
            smem.wy.meta.beta_s[lane]        = b0;
            smem.wy.meta.beta_s[32u + lane]  = b1;
            const float mn = metal::min(simd_min(p0), simd_min(p1));
            const float mx = metal::max(simd_max(p0), simd_max(p1));
            const bool ok = (mn > -75.0f && mx < 75.0f);
            const float p0_l2 = p0 * LOG2E;
            const float p1_l2 = p1 * LOG2E;
            const float ep0 = ok ? metal::fast::exp2(p0_l2) : 1.0f;
            const float ep1 = ok ? metal::fast::exp2(p1_l2) : 1.0f;
            const float en0 = ok ? metal::fast::exp2(-p0_l2) : 1.0f;
            const float en1 = ok ? metal::fast::exp2(-p1_l2) : 1.0f;
            smem.wy.meta.exp_pos_s[lane]       = ep0;
            smem.wy.meta.exp_pos_s[32u + lane] = ep1;
            smem.wy.meta.exp_neg_s[lane]       = en0;
            smem.wy.meta.exp_neg_s[32u + lane] = en1;
            smem.wy.meta.exp_lb_s[lane]        = b0 * (ok ? ep0 : metal::fast::exp2(p0_l2));
            smem.wy.meta.exp_lb_s[32u + lane]  = b1 * (ok ? ep1 : metal::fast::exp2(p1_l2));
            if (lane == 0u) smem.wy.meta.ok_flag = ok ? 1 : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool use_factored = (smem.wy.meta.ok_flag != 0);

        /* 2B: write A = tril((Q @ K^T) * exp(gamma[row] - gamma[col])). */
        {
            auto d_a = op_qk128.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), bfloat>();
            if (qk_all_valid) {
                #pragma unroll
                for (int i = 0; i < QK_CAP; ++i) {
                    const int col = qk_col[i];
                    const int row = qk_row[i];
                    if (row >= col) {
                        const float dec = use_factored
                            ? (smem.wy.meta.exp_pos_s[row] * smem.wy.meta.exp_neg_s[col])
                            : metal::exp(smem.wy.meta.g_cum_s[row] - smem.wy.meta.g_cum_s[col]);
                        d_a[i] = bfloat(c_qkt[i] * dec);
                    } else {
                        d_a[i] = bfloat(0.0f);
                    }
                }
            } else {
                #pragma unroll
                for (uint16_t i = 0; i < c_qkt.get_capacity(); ++i) {
                    if (c_qkt.is_valid_element(i)) {
                        auto idx = c_qkt.get_multidimensional_index(i);
                        const int col = idx[0];
                        const int row = idx[1];
                        if (row >= col) {
                            const float dec = use_factored
                                ? (smem.wy.meta.exp_pos_s[row] * smem.wy.meta.exp_neg_s[col])
                                : metal::exp(smem.wy.meta.g_cum_s[row] - smem.wy.meta.g_cum_s[col]);
                            d_a[i] = bfloat(c_qkt[i] * dec);
                        } else {
                            d_a[i] = bfloat(0.0f);
                        }
                    }
                }
            }
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outA(
                a_bf + a_base, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
            d_a.store(outA);
        }

        /* 2C: populate strictly-lower L00/L11 (FP32) and L10 (BF16). */
        if (qk_all_valid) {
            #pragma unroll
            for (int i = 0; i < QK_CAP; ++i) {
                const int col = qk_col[i];
                const int row = qk_row[i];
                float val = 0.0f;
                if (row > col) {
                    val = c_kkt[i] * (use_factored
                        ? (smem.wy.meta.exp_lb_s[row] * smem.wy.meta.exp_neg_s[col])
                        : (smem.wy.meta.beta_s[row] * metal::exp(smem.wy.meta.g_cum_s[row] - smem.wy.meta.g_cum_s[col])));
                }
                if (row < 32 && col < 32) {
                    smem.wy.top.f_blk[0][row * 32 + col] = val;
                } else if (row >= 32 && col >= 32) {
                    smem.wy.top.f_blk[1][(row - 32) * 32 + (col - 32)] = val;
                } else if (row >= 32 && col < 32) {
                    smem.wy.scratch32[(row - 32) * 32 + col] = bfloat(val);
                }
            }
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < c_kkt.get_capacity(); ++i) {
                if (c_kkt.is_valid_element(i)) {
                    auto idx = c_kkt.get_multidimensional_index(i);
                    const int col = idx[0];
                    const int row = idx[1];
                    float val = 0.0f;
                    if (row > col) {
                        val = c_kkt[i] * (use_factored
                            ? (smem.wy.meta.exp_lb_s[row] * smem.wy.meta.exp_neg_s[col])
                            : (smem.wy.meta.beta_s[row] * metal::exp(smem.wy.meta.g_cum_s[row] - smem.wy.meta.g_cum_s[col])));
                    }
                    if (row < 32 && col < 32) {
                        smem.wy.top.f_blk[0][row * 32 + col] = val;
                    } else if (row >= 32 && col >= 32) {
                        smem.wy.top.f_blk[1][(row - 32) * 32 + (col - 32)] = val;
                    } else if (row >= 32 && col < 32) {
                        smem.wy.scratch32[(row - 32) * 32 + col] = bfloat(val);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2D Step 1A: 4x4 -> 8x8 exact FP32 inversion in simdgroup registers (0 barriers). */
        {
            const int pair = int(sg) / 4;
            const int b8 = (int(sg) % 4) * 8;
            threadgroup float *blk = smem.wy.top.f_blk[pair];
            const bool hi = (lane >= 16u);
            const uint l16 = lane & 15u;
            const int r4 = int(l16 >> 2);
            const int c4 = int(l16 & 3u);
            const int base4 = b8 + (hi ? 4 : 0);
            const float l_diag = (r4 > c4) ? blk[(base4 + r4) * 32 + (base4 + c4)] : 0.0f;
            const float l_off  = (!hi) ? blk[(b8 + 4 + r4) * 32 + (b8 + c4)] : 0.0f;
            const uint hbase = hi ? 16u : 0u;
            const float l10 = simd_shuffle(l_diag, hbase + 4u);
            const float l20 = simd_shuffle(l_diag, hbase + 8u);
            const float l21 = simd_shuffle(l_diag, hbase + 9u);
            const float l30 = simd_shuffle(l_diag, hbase + 12u);
            const float l31 = simd_shuffle(l_diag, hbase + 13u);
            const float l32 = simd_shuffle(l_diag, hbase + 14u);
            const float t10 = -l10;
            const float t21 = -l21;
            const float t32 = -l32;
            const float t20 = metal::fma(l21, l10, -l20);
            const float t31 = metal::fma(l32, l21, -l31);
            const float t30 = metal::fma(-l32, t20, metal::fma(-l31, t10, -l30));
            float t_self = (r4 == c4) ? 1.0f : 0.0f;
            if (r4 == 1 && c4 == 0) t_self = t10;
            else if (r4 == 2 && c4 == 0) t_self = t20;
            else if (r4 == 2 && c4 == 1) t_self = t21;
            else if (r4 == 3 && c4 == 0) t_self = t30;
            else if (r4 == 3 && c4 == 1) t_self = t31;
            else if (r4 == 3 && c4 == 2) t_self = t32;

            float s_val = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float tk = simd_shuffle(t_self, uint(16 + r4 * 4 + kk));
                const float lk = simd_shuffle(l_off, uint(kk * 4 + c4));
                if (kk <= r4) s_val = metal::fma(tk, lk, s_val);
            }
            float t_off = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const float sk = simd_shuffle(s_val, uint(r4 * 4 + kk));
                const float tk = simd_shuffle(t_self, uint(kk * 4 + c4));
                if (kk >= c4) t_off = metal::fma(sk, tk, t_off);
            }
            if (!hi) blk[(b8 + 4 + r4) * 32 + (b8 + c4)] = -t_off;
            if (r4 >= c4) blk[(base4 + r4) * 32 + (base4 + c4)] = t_self;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2D Step 1B: merge 8x8 -> 16x16 in FP32. */
        {
            const int pair = int(tid) / 128;
            const int lid  = int(tid) % 128;
            const int sub  = (lid / 64) * 16;
            const int r    = (lid % 64) / 8;
            const int cc   = lid % 8;
            threadgroup float *blk = smem.wy.top.f_blk[pair];
            float s = 0.0f;
            for (int kk = 0; kk <= r; ++kk) {
                s = metal::fma(blk[(sub + 8 + r) * 32 + (sub + 8 + kk)],
                               blk[(sub + 8 + kk) * 32 + (sub + cc)], s);
            }
            blk[(sub + r) * 32 + (sub + 8 + cc)] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s = 0.0f;
            for (int kk = cc; kk < 8; ++kk) {
                s = metal::fma(blk[(sub + r) * 32 + (sub + 8 + kk)],
                               blk[(sub + kk) * 32 + (sub + cc)], s);
            }
            blk[(sub + 8 + r) * 32 + (sub + cc)] = -s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 2D Step 2: merge 16x16 -> 32x32 in FP32. */
        {
            const int pair = int(tid) / 128;
            const int lid  = int(tid) % 128;
            threadgroup float *blk = smem.wy.top.f_blk[pair];
            for (int e = 0; e < 2; ++e) {
                const int idx = lid + e * 128;
                const int r = idx / 16;
                const int cc = idx % 16;
                float s = 0.0f;
                for (int kk = 0; kk <= r; ++kk) {
                    s = metal::fma(blk[(16 + r) * 32 + (16 + kk)],
                                   blk[(16 + kk) * 32 + cc], s);
                }
                blk[r * 32 + (16 + cc)] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < 2; ++e) {
                const int idx = lid + e * 128;
                const int r = idx / 16;
                const int cc = idx % 16;
                float s = 0.0f;
                for (int kk = cc; kk < 16; ++kk) {
                    s = metal::fma(blk[r * 32 + (16 + kk)],
                                   blk[kk * 32 + cc], s);
                }
                blk[(16 + r) * 32 + cc] = -s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 2E: pack T00 and T11 (lower-triangular) into t_bf [64, 64] (aliases f_blk). */
        {
            bfloat v0[4], v1[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int idx = int(tid) + e * 256;
                const int r = idx >> 5;
                const int cc = idx & 31;
                v0[e] = (r >= cc) ? bfloat(smem.wy.top.f_blk[0][idx]) : bfloat(0.0f);
                v1[e] = (r >= cc) ? bfloat(smem.wy.top.f_blk[1][idx]) : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int idx = int(tid) + e * 256;
                const int r = idx >> 5;
                const int cc = idx & 31;
                smem.wy.top.t_bf[r * 64 + cc]            = v0[e];
                smem.wy.top.t_bf[r * 64 + 32 + cc]       = bfloat(0.0f);
                smem.wy.top.t_bf[(32 + r) * 64 + 32 + cc] = v1[e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 2F Step 3: T10 = -(T11 @ L10) @ T00 on BF16 NAX 32x32x32. */
        {
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT00(
                smem.wy.top.t_bf, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 64}));
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT11(
                smem.wy.top.t_bf + 32 * 64 + 32, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 64}));
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tT10(
                smem.wy.top.t_bf + 32 * 64, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 64}));
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tL10(
                smem.wy.scratch32, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 32}));
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tTmp(
                smem.wy.scratch32_b, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, 32}));

            auto c_tmp = op_m32.template get_destination_cooperative_tensor<decltype(tT11), decltype(tL10), float>();
            op_m32.run(tT11, tL10, c_tmp);
            auto d_tmp = op_m32.template get_destination_cooperative_tensor<decltype(tT11), decltype(tL10), bfloat>();
            #pragma unroll
            for (uint16_t i = 0; i < c_tmp.get_capacity(); ++i) {
                if (c_tmp.is_valid_element(i)) d_tmp[i] = bfloat(c_tmp[i]);
            }
            d_tmp.store(tTmp);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto c_t10 = op_m32.template get_destination_cooperative_tensor<decltype(tTmp), decltype(tT00), float>();
            op_m32.run(tTmp, tT00, c_t10);
            auto d_t10 = op_m32.template get_destination_cooperative_tensor<decltype(tTmp), decltype(tT00), bfloat>();
            #pragma unroll
            for (uint16_t i = 0; i < c_t10.get_capacity(); ++i) {
                if (c_t10.is_valid_element(i)) d_t10[i] = bfloat(-c_t10[i]);
            }
            d_t10.store(tT10);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* 2G: form T_w (in rhs64) and T_u (in t_bf), then W = T_w @ K, U = T_u @ V on BF16 NAX. */
        {
            /* Because 256 % 64 == 0, every element idx = tid + e*256 has the same column col = tid & 63! */
            const uint col = tid & 63u;
            const float exp_lb = smem.wy.meta.exp_lb_s[col];
            const float bt     = smem.wy.meta.beta_s[col];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint e = 0u; e < 16u; ++e) {
                const uint idx = tid + e * 256u;
                const float tv = float(smem.mat.t_bf[idx]);
                smem.mat.rhs64[idx] = bfloat(tv * exp_lb);
                smem.mat.t_bf[idx]  = bfloat(tv * bt);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tTw(
                smem.mat.rhs64, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
            auto c_w = op_tw.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK), float>();
            op_tw.run(tTw, tK, c_w);
            auto d_w = op_tw.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK), bfloat>();
            #pragma unroll
            for (uint16_t i = 0; i < c_w.get_capacity(); ++i) {
                if (c_w.is_valid_element(i)) d_w[i] = bfloat(c_w[i]);
            }
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outW(
                w_bf + ch_base, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
            d_w.store(outW);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            /* U = T_u @ V in two 64x64 halves (V_lo [0..63], V_hi [64..127]). */
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tTu(
                smem.mat.t_bf, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV64(
                smem.mat.rhs64, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
            const uint v_off_head = (2u * Hk + hv) * 128u;
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                const uint d0 = half_i * 64u;
                for (uint idx = tid; idx < 64u * 16u; idx += 256u) {
                    const uint r = idx >> 4;
                    const uint c4 = (idx & 15u) << 2;
                    const uint tok = tok_base + r;
                    vec<bfloat, 4> vv = vec<bfloat, 4>(bfloat(0.0f));
                    if (tok < T) {
                        const float4 vf = *(device const float4 *)(qkv + (uint64_t)tok * conv_dim + v_off_head + d0 + c4);
                        vv = vec<bfloat, 4>(bfloat(vf.x), bfloat(vf.y), bfloat(vf.z), bfloat(vf.w));
                    }
                    *(threadgroup vec<bfloat, 4> *)(smem.mat.rhs64 + r * 64u + c4) = vv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto c_u = op_tu.template get_destination_cooperative_tensor<decltype(tTu), decltype(tV64), float>();
                op_tu.run(tTu, tV64, c_u);
                auto d_u = op_tu.template get_destination_cooperative_tensor<decltype(tTu), decltype(tV64), bfloat>();
                #pragma unroll
                for (uint16_t i = 0; i < c_u.get_capacity(); ++i) {
                    if (c_u.is_valid_element(i)) d_u[i] = bfloat(c_u[i]);
                }
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> outU(
                    u_bf + ch_base + d0, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 128}));
                d_u.store(outU);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void kernel_qwen4_gdn_wy_scan(
        constant ds4_metal_args_qwen4_gdn_wy & args [[buffer(0)]],
        device const bfloat * q_bf  [[buffer(1)]],
        device const bfloat * k_bf  [[buffer(2)]],
        device const bfloat * w_bf  [[buffer(3)]],
        device const bfloat * u_bf  [[buffer(4)]],
        device const bfloat * a_bf  [[buffer(5)]],
        device const float  * g_cum [[buffer(6)]],
        device float        * state [[buffer(7)]],
        device float        * out   [[buffer(8)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int DV_SPLIT = 4;
    constexpr int DV_ROWS  = 32;
    constexpr float LOG2E  = 1.4426950408889634f;
    const uint gx = tgpig.x;
    const uint hv = gx / DV_SPLIT;
    const uint dv_blk = gx % DV_SPLIT;
    const uint Hv = args.n_v_head;
    const uint Hk = args.n_k_head;
    const uint n_chunks = args.n_chunks;
    const uint T = args.n_tokens;
    if (hv >= Hv) return;
    const uint hk  = hv % Hk;
    const uint dv0 = dv_blk * DV_ROWS;

    /* 12,800 B <= 16 KB SMEM (2x occupancy): tg_vn_dec aliases tg_h once W@H and Q@H complete. */
    struct ScanSmem {
        union {
            bfloat tg_h[DV_ROWS * 128];     /* 8,192 B */
            bfloat tg_vn_dec[64 * DV_ROWS]; /* 4,096 B */
        } a;
        bfloat tg_vn[64 * DV_ROWS];         /* 4,096 B */
        float  exp_g[64];                   /*   256 B */
        float  exp_dec[64];                 /*   256 B */
    };
    threadgroup ScanSmem smem __attribute__((aligned(16)));

    constexpr auto upd_desc = matmul2d_descriptor(
        DV_ROWS, 128, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<upd_desc, execution_simdgroups<4>> op_upd;
    constexpr auto wh_desc = matmul2d_descriptor(
        64, DV_ROWS, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<wh_desc, execution_simdgroups<4>> op_wh;
    constexpr auto av_desc = matmul2d_descriptor(
        64, DV_ROWS, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<av_desc, execution_simdgroups<4>> op_av;

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tH_tg(
        smem.a.tg_h, dextents<int32_t, 2>(128, DV_ROWS), array<int32_t, 2>({1, 128}));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVN_tg(
        smem.tg_vn, dextents<int32_t, 2>(DV_ROWS, 64), array<int32_t, 2>({1, DV_ROWS}));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tVNdec_tg(
        smem.a.tg_vn_dec, dextents<int32_t, 2>(DV_ROWS, 64), array<int32_t, 2>({1, DV_ROWS}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK_dummy(
        (device bfloat *)k_bf, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW_dummy(
        (device bfloat *)w_bf, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));

    /* Precompute (row, col) coordinates for c_wh / c_qh once outside the chunk loop. */
    constexpr int WH_CAP = 16;
    ushort wh_row[WH_CAP];
    ushort wh_col[WH_CAP];
    bool wh_all_valid = true;
    {
        auto c_probe = op_wh.template get_destination_cooperative_tensor<decltype(tW_dummy), decltype(tH_tg), float>();
        const int cap = int(c_probe.get_capacity());
        if (cap != WH_CAP) wh_all_valid = false;
        #pragma unroll
        for (int i = 0; i < WH_CAP; ++i) {
            if (i < cap && c_probe.is_valid_element(uint16_t(i))) {
                auto idx = c_probe.get_multidimensional_index(uint16_t(i));
                wh_col[i] = ushort(idx[0]);
                wh_row[i] = ushort(idx[1]);
            } else {
                wh_all_valid = false;
                wh_col[i] = 0;
                wh_row[i] = 0;
            }
        }
    }

    /* Load initial FP32 state [DV_ROWS, 128] into persistent cooperative tensor c_H. */
    const uint64_t st_base = ((uint64_t)hv * 128u + dv0) * 128u;
    auto c_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), float>();
    #pragma unroll
    for (uint16_t i = 0; i < c_H.get_capacity(); ++i) {
        if (c_H.is_valid_element(i)) {
            auto idx = c_H.get_multidimensional_index(i);
            c_H[i] = state[st_base + (uint64_t)idx[1] * 128u + (uint64_t)idx[0]];
        }
    }

    const uint64_t qk_head = (uint64_t)hk * n_chunks * 64u * 128u;
    const uint64_t wu_head = (uint64_t)hv * n_chunks * 64u * 128u;
    const uint64_t a_head  = (uint64_t)hv * n_chunks * 64u * 64u;
    const uint64_t gc_head = (uint64_t)hv * n_chunks * 64u;

    for (uint c = 0u; c < n_chunks; ++c) {
        const uint64_t qk_off = qk_head + (uint64_t)c * 64u * 128u;
        const uint64_t wu_off = wu_head + (uint64_t)c * 64u * 128u;
        const uint64_t a_off  = a_head  + (uint64_t)c * 64u * 64u;
        const uint64_t gc_off = gc_head + (uint64_t)c * 64u;

        /* Stage FP32 state -> BF16 tg_h, compute exp_g/exp_dec. */
        {
            auto d_H = op_upd.template get_destination_cooperative_tensor<decltype(tVNdec_tg), decltype(tK_dummy), bfloat>();
            #pragma unroll
            for (uint16_t i = 0; i < c_H.get_capacity(); ++i) {
                if (c_H.is_valid_element(i)) d_H[i] = bfloat(c_H[i]);
            }
            d_H.store(tH_tg);
        }
        if (tid < 64u) {
            const float gc_l2 = g_cum[gc_off + tid] * LOG2E;
            const float gl_l2 = g_cum[gc_off + 63u] * LOG2E;
            smem.exp_g[tid]   = metal::fast::exp2(gc_l2);
            smem.exp_dec[tid] = metal::fast::exp2(gl_l2 - gc_l2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float decay_last = smem.exp_g[63];

        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW(
            (device bfloat *)w_bf + wu_off, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
            (device bfloat *)q_bf + qk_off, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
            (device bfloat *)k_bf + qk_off, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
            (device bfloat *)a_bf + a_off, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));

        /* Run BOTH W @ H^T and Q @ H^T while tg_h is live, then alias tg_vn_dec over tg_h. */
        auto c_wh = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), float>();
        auto c_qh = op_wh.template get_destination_cooperative_tensor<decltype(tQ), decltype(tH_tg), float>();
        op_wh.run(tW, tH_tg, c_wh);
        op_wh.run(tQ, tH_tg, c_qh);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* V_new = U - W @ H^T, plus decayed V_new_dec into aliased tg_h slot. */
        {
            auto d_vn = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
            auto d_vn_dec = op_wh.template get_destination_cooperative_tensor<decltype(tW), decltype(tH_tg), bfloat>();
            if (wh_all_valid) {
                #pragma unroll
                for (int i = 0; i < WH_CAP; ++i) {
                    const float vn = float(u_bf[wu_off + (uint64_t)wh_row[i] * 128u + dv0 + wh_col[i]]) - c_wh[i];
                    d_vn[i]     = bfloat(vn);
                    d_vn_dec[i] = bfloat(vn * smem.exp_dec[wh_row[i]]);
                }
            } else {
                #pragma unroll
                for (uint16_t i = 0; i < c_wh.get_capacity(); ++i) {
                    if (c_wh.is_valid_element(i)) {
                        auto idx = c_wh.get_multidimensional_index(i);
                        const float vn = float(u_bf[wu_off + (uint64_t)idx[1] * 128u + dv0 + idx[0]]) - c_wh[i];
                        d_vn[i]     = bfloat(vn);
                        d_vn_dec[i] = bfloat(vn * smem.exp_dec[idx[1]]);
                    }
                }
            }
            d_vn.store(tVN_tg);
            d_vn_dec.store(tVNdec_tg);
        }

        auto c_av = op_av.template get_destination_cooperative_tensor<decltype(tA), decltype(tVN_tg), float>();
        if (wh_all_valid) {
            #pragma unroll
            for (int i = 0; i < WH_CAP; ++i) {
                c_av[i] = c_qh[i] * smem.exp_g[wh_row[i]];
            }
        } else {
            #pragma unroll
            for (uint16_t i = 0; i < c_qh.get_capacity(); ++i) {
                if (c_qh.is_valid_element(i)) {
                    auto idx = c_qh.get_multidimensional_index(i);
                    c_av[i] = c_qh[i] * smem.exp_g[idx[1]];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_av.run(tA, tVN_tg, c_av);

        /* Store FP32 output Y[c*64..c*64+63, hv, dv0..dv0+15]. */
        const uint64_t y_base = ((uint64_t)c * 64u * Hv + hv) * 128u + dv0;
        if (c * 64u + 64u <= T) {
            tensor<device float, dextents<int32_t, 2>, tensor_inline> outY(
                out + y_base, dextents<int32_t, 2>(DV_ROWS, 64), array<int32_t, 2>({1, (int32_t)(Hv * 128u)}));
            c_av.store(outY);
        } else {
            const int valid_rows = int(T - c * 64u);
            #pragma unroll
            for (uint16_t i = 0; i < c_av.get_capacity(); ++i) {
                if (c_av.is_valid_element(i)) {
                    auto idx = c_av.get_multidimensional_index(i);
                    if (idx[1] < valid_rows) {
                        out[y_base + (uint64_t)idx[1] * Hv * 128u + (uint64_t)idx[0]] = c_av[i];
                    }
                }
            }
        }

        /* FP32 state update: H = exp(g_last) * H + V_new_dec^T @ K. */
        #pragma unroll
        for (uint16_t i = 0; i < c_H.get_capacity(); ++i) {
            if (c_H.is_valid_element(i)) c_H[i] *= decay_last;
        }
        op_upd.run(tVNdec_tg, tK, c_H);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Write updated FP32 state back to state[hv, dv0..dv0+15, 0..127]. */
    tensor<device float, dextents<int32_t, 2>, tensor_inline> outS(
        state + st_base, dextents<int32_t, 2>(128, DV_ROWS), array<int32_t, 2>({1, 128}));
    c_H.store(outS);
}

/* --- M5 Metal 4 NAX Indexer Block Scorer --------------------------------
 * TurboNAX-inspired (credit: davidtai/turbonax, src/attention/qsa.metal):
 * replaces legacy simdgroup_half8x8 kernel_qwen4_idx_score_mm with direct
 * device-tensor half x half -> float M5 NAX matmul (zero block_key SMEM
 * staging, zero K-loop barriers, 16 KB aliased SMEM, causal tile skip).
 * Grid: ((n_blocks + 63) / 64, (n_tokens + 15) / 16, 1), TG: (128, 1, 1). */
kernel void kernel_qwen4_idx_score_nax(
        constant ds4_metal_args_qwen4_idx_score & args [[buffer(0)]],
        device const float * iq        [[buffer(1)]], /* [T][4*128] */
        device const half  * block_key [[buffer(2)]], /* [n_blocks][128] */
        device float       * score     [[buffer(3)]], /* [T][n_blocks] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint  tid   [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const uint b0 = tgpig.x * 64u;
    const uint t0 = tgpig.y * 16u;
    if (b0 >= args.n_blocks || t0 >= args.n_tokens) return;

    const uint last_tok = min(t0 + 15u, args.n_tokens - 1u);
    const uint visible_max = (args.pos0 + last_tok + 1u) / args.ratio;
    if (b0 >= visible_max) {
        for (uint i = tid; i < 16u * 64u; i += 128u) {
            const uint lt = i >> 6, lb = i & 63u;
            const uint tok = t0 + lt, gb = b0 + lb;
            if (tok < args.n_tokens && gb < args.n_blocks) {
                score[(uint64_t)tok * args.n_blocks + gb] = -3.0e38f;
            }
        }
        return;
    }

    union IdxSmem {
        half  Qs[64 * 128]; /* 16,384 B: 16 tokens x 4 heads x 128 */
        float C[64 * 64];   /* 16,384 B: 64 query rows x 64 blocks */
    };
    threadgroup IdxSmem smem __attribute__((aligned(16)));

    /* Stage Q[t0..t0+15, 0..3, 0..127] float -> half via coalesced float4 loads. */
    for (uint i = tid; i < 64u * 32u; i += 128u) {
        const uint row = i >> 5;
        const uint d4  = (i & 31u) << 2;
        const uint tok = t0 + (row >> 2);
        const uint h   = row & 3u;
        half4 hv = half4(0.0h);
        if (tok < args.n_tokens) {
            const float4 fv = *(device const float4 *)(iq + (uint64_t)tok * 512u + h * 128u + d4);
            hv = half4(half(fv.x), half(fv.y), half(fv.z), half(fv.w));
        }
        *(threadgroup half4 *)(smem.Qs + row * 128u + d4) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int b_cols = int(min(64u, args.n_blocks - b0));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(
        smem.Qs, dextents<int32_t, 2>(128, 64), array<int32_t, 2>({1, 128}));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tK(
        (device half *)block_key + (uint64_t)b0 * 128u,
        dextents<int32_t, 2>(128, b_cols), array<int32_t, 2>({1, 128}));

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    op.run(tQ, tK, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tC(
        smem.C, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 16u * 64u; i += 128u) {
        const uint lt = i >> 6, lb = i & 63u;
        const uint tok = t0 + lt, gb = b0 + lb;
        if (tok >= args.n_tokens || gb >= args.n_blocks) continue;
        const uint visible = (args.pos0 + tok + 1u) / args.ratio;
        float sum = -3.0e38f;
        if (gb < visible) {
            const uint base = (lt * 4u) * 64u + lb;
            sum = max(smem.C[base], 0.0f)
                + max(smem.C[base + 64u], 0.0f)
                + max(smem.C[base + 128u], 0.0f)
                + max(smem.C[base + 192u], 0.0f);
        }
        score[(uint64_t)tok * args.n_blocks + gb] = sum;
    }
}
#endif

/* --- prefill: dense tiled GEMM for f32/f16/q8_0 weights ----------------- */

struct ds4_metal_args_qwen4_dense_mm {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t out_rows;
    uint32_t weight_type;   /* 0 f32, 1 f16, 8 q8_0 */
    uint32_t row_bytes;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

#define QWEN4_DM_TOKS 32
#define QWEN4_DM_K 32

/* 8 consecutive weights of row `row` starting at element k0 (k0 % 8 == 0);
 * f32/f16 rows may end mid-tile (in_dim % 32 != 0), q8_0 rows cannot */
static inline void qwen4_dm_stage8(device const char *row, uint k0, uint k_end, uint type, threadgroup float *dst) {
    if (type == 8) {
        qwen4_mm_stage8<float>(row, k0 / 32, (k0 % 32) / 8, 8u, dst);
    } else if (type == 1) {
        device const half *w = (device const half *)row + k0;
        for (uint i = 0; i < 8; i++) dst[i] = k0 + i < k_end ? (float)w[i] : 0.0f;
    } else {
        device const float *w = (device const float *)row + k0;
        for (uint i = 0; i < 8; i++) dst[i] = k0 + i < k_end ? w[i] : 0.0f;
    }
}

/* out[t][r] = w[r] . x[t] as 32-row x 32-token tiles; weights are read once
 * per 32 tokens.  Grid (rows/32, tokens/32), 128 threads. */
kernel void kernel_qwen4_dense_mm(
        constant ds4_metal_args_qwen4_dense_mm & args,
        device const char  *w,          /* [out_rows] rows */
        device const float *x,          /* [T][in_dim] */
        device float       *out,        /* [T][out_rows] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = tgpig.x * QWEN4_MM_ROWS;
    const uint t0 = tgpig.y * QWEN4_DM_TOKS;
    if (row0 >= args.out_rows || t0 >= args.n_tokens) return;
    threadgroup float As[QWEN4_MM_ROWS * QWEN4_DM_K];
    threadgroup float Bs[QWEN4_DM_K * QWEN4_DM_TOKS];
    threadgroup float Cs[4][4][64];
    simdgroup_float8x8 C[4];
    for (uint j = 0; j < 4; j++) C[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint nk = (args.in_dim + QWEN4_DM_K - 1) / QWEN4_DM_K;
    for (uint kb = 0; kb < nk; kb++) {
        {
            const uint r = tid / 4, q = tid % 4;
            if (row0 + r < args.out_rows) {
                qwen4_dm_stage8(w + (uint64_t)(row0 + r) * args.row_bytes, kb * QWEN4_DM_K + q * 8, args.in_dim,
                                args.weight_type, As + r * QWEN4_DM_K + q * 8);
            } else {
                for (uint i = 0; i < 8; i++) As[r * QWEN4_DM_K + q * 8 + i] = 0.0f;
            }
        }
        {
            /* B: 32 k x 32 tokens, thread = (token, 8 k values) */
            const uint tok = tid % QWEN4_DM_TOKS, kq = tid / QWEN4_DM_TOKS;
            const uint t = t0 + tok;
            for (uint i = 0; i < 8; i++) {
                const uint k = kq * 8 + i;
                Bs[k * QWEN4_DM_TOKS + tok] = t < args.n_tokens && kb * QWEN4_DM_K + k < args.in_dim ?
                                              x[(uint64_t)t * args.in_dim + kb * QWEN4_DM_K + k] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0; sub < QWEN4_DM_K / 8; sub++) {
            simdgroup_float8x8 a;
            simdgroup_load(a, As + (sgitg * 8) * QWEN4_DM_K + sub * 8, QWEN4_DM_K, 0, false);
            for (uint j = 0; j < 4; j++) {
                simdgroup_float8x8 b;
                simdgroup_load(b, Bs + sub * 8 * QWEN4_DM_TOKS + j * 8, QWEN4_DM_TOKS, 0, false);
                simdgroup_multiply_accumulate(C[j], a, b, C[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < 4; j++) simdgroup_store(C[j], Cs[sgitg][j], 8, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 4 * 4 * 64; idx += 128) {
        const uint sg = idx / 256, rem = idx % 256, j = rem / 64, el = rem % 64, r = el / 8, tok = el % 8;
        const uint row = row0 + sg * 8 + r;
        const uint t = t0 + j * 8 + tok;
        if (row < args.out_rows && t < args.n_tokens) out[(uint64_t)t * args.out_rows + row] = Cs[sg][j][el];
    }
}

struct ds4_metal_args_qwen4_hc_mix_rows {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_rank;
};

/* prefill hc: lo_act = silu(lo/hc) (per token, n_rank) */
kernel void kernel_qwen4_hc_lo_act(
        constant ds4_metal_args_qwen4_hc_mix_rows & args,
        device const float *lo,
        device float       *lo_act,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n_tokens * args.n_rank) return;
    lo_act[gid] = qwen4_silu(lo[gid] / (float)args.n_hc);
}

/* prefill hc: mixed[t][d] = mean_s sigmoid(u[t][s*E+d]) * xn[t][s*E+d] */
kernel void kernel_qwen4_hc_mix_rows(
        constant ds4_metal_args_qwen4_hc_mix_rows & args,
        device const float *u,          /* [T][hc*E] */
        device const float *xn,         /* [T][hc*E] */
        device float       *mixed,      /* [T][E] */
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x, t = gid.y;
    if (d >= args.n_embd || t >= args.n_tokens) return;
    const uint64_t base = (uint64_t)t * args.n_embd * args.n_hc;
    float acc = 0.0f;
    for (uint s = 0; s < args.n_hc; s++) acc += qwen4_sigmoid(u[base + s * args.n_embd + d]) * xn[base + s * args.n_embd + d];
    mixed[(uint64_t)t * args.n_embd + d] = acc / (float)args.n_hc;
}

/* --- multi-token prediction input --------------------------------------- */

struct ds4_metal_args_qwen4_mtp_stage {
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t pad0;
    float    eps;
};

/* Rows of the concat input for the fused [W_e | W_h] projection: row 0 is
 * [e/rms(e) * g_e | 0], row 1+s is [0 | R_s/rms(R) * g_h[s]] with one RMS
 * over all hc streams.  One threadgroup per (row, tok). */
kernel void kernel_qwen4_mtp_stage(
        constant ds4_metal_args_qwen4_mtp_stage & args,
        device const float *e,          /* [T][E] next-token embedding */
        device const float *R,          /* [T][hc*E] pre-mixer streams */
        device const float *g_e,        /* [E] */
        device const float *g_h,        /* [hc*E] */
        device float       *cat,        /* [T][1+hc][2E] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint row = tgpig.x;
    const uint tok = tgpig.y;
    if (row > args.n_hc) return;
    const uint E = args.n_embd;
    e += (uint64_t)tok * E;
    R += (uint64_t)tok * args.n_hc * E;
    cat += (uint64_t)tok * (args.n_hc + 1u) * 2u * E;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    threadgroup float red[32];
    const bool emb = row == 0;
    device const float *src = emb ? e : R + (uint64_t)(row - 1u) * E;
    device const float *g = emb ? g_e : g_h + (uint64_t)(row - 1u) * E;
    device const float *rs = emb ? src : R;
    const uint n_red = emb ? E : E * args.n_hc;
    float ss = 0.0f;
    for (uint i = tid; i < n_red; i += nth) ss += rs[i] * rs[i];
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[q];
    const float inv = rsqrt(tot / (float)n_red + args.eps);
    device float *o = cat + (uint64_t)row * 2u * E;
    const uint lo = emb ? 0u : E;
    const uint hi = emb ? E : 0u;
    for (uint i = tid; i < E; i += nth) {
        o[lo + i] = src[i] * inv * g[i];
        o[hi + i] = 0.0f;
    }
}

struct ds4_metal_args_qwen4_mtp_combine {
    uint32_t n_embd;
    uint32_t n_hc;
};

/* R_out[tok][s][d] = proj[tok][0][d] + proj[tok][1+s][d] */
kernel void kernel_qwen4_mtp_combine(
        constant ds4_metal_args_qwen4_mtp_combine & args,
        device const float *proj,       /* [T][1+hc][E] */
        device float       *R_out,      /* [T][hc*E] */
        uint2 gid [[thread_position_in_grid]]) {
    const uint E = args.n_embd;
    const uint idx = gid.x;
    const uint tok = gid.y;
    if (idx >= E * args.n_hc) return;
    proj += (uint64_t)tok * (args.n_hc + 1u) * E;
    R_out += (uint64_t)tok * args.n_hc * E;
    const uint s = idx / E;
    const uint d = idx - s * E;
    R_out[idx] = proj[d] + proj[(uint64_t)(s + 1u) * E + d];
}

/* --- decode-path fusions ------------------------------------------------ */

struct ds4_metal_args_qwen4_gdn_front {
    uint32_t n_tokens;
    uint32_t n_k_head;
    uint32_t n_v_head;
    uint32_t head_dim;
    uint32_t conv_kernel;
    uint32_t weight_type;
    uint32_t in_dim;
    uint32_t row_bytes;
    uint32_t snap_tok;     /* copy the conv history after this token into snap_state */
    uint32_t snap2_tok;    /* second snapshot token (depth-3 MTP; UINT32_MAX: never) */
    uint32_t snap3_tok;    /* third snapshot token (depth-4 MTP; UINT32_MAX: never) */
    uint32_t pad2;
};

/* conv_stream + alpha/beta projections + gdn_prep for a few tokens.  One
 * threadgroup per k-head owns q_h, k_h and the value heads tiled onto it
 * (j % Hk == h): its threads run the conv over those channels, then
 * simdgroups 0/1 normalize q/k and the others take the alpha/beta rows.
 * Tokens are walked in order; the conv history is advanced in place. */
kernel void kernel_qwen4_gdn_front(
        constant ds4_metal_args_qwen4_gdn_front & args,
        device float       *qkv,      /* [T][C] raw in; conv'd, q/k normalized out */
        device float       *state,    /* [K-1][C] */
        device const float *conv_w,   /* [C][K] */
        device const float *mixed,    /* [T][in_dim] */
        device const char  *w_alpha,  /* [Hv] rows */
        device const char  *w_beta,   /* [Hv] rows */
        device const float *ssm_a,    /* [Hv] */
        device const float *dt_bias,  /* [Hv] */
        device float       *ga,       /* [T][Hv] decay out */
        device float       *gb,       /* [T][Hv] beta out */
        device float       *snap_state,
        device float       *snap2_state,
        device float       *snap3_state,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint h = tgpig.x;
    const uint Hk = args.n_k_head, Hv = args.n_v_head, D = args.head_dim, K = args.conv_kernel;
    if (h >= Hk) return;
    const uint C = 2 * Hk * D + Hv * D;
    const uint per_k = Hv / Hk;
    const uint n_ch = (2 + per_k) * D;
    const uint nth = ntg.x;
    const uint nsg = nth / 32;
    const uint npt = D / 32;
    for (uint tok = 0; tok < args.n_tokens; tok++) {
        device float *row = qkv + (uint64_t)tok * C;
        for (uint cl = tid; cl < n_ch; cl += nth) {
            const uint grp = cl / D, i = cl - grp * D;
            const uint c = (grp == 0 ? h * D : grp == 1 ? Hk * D + h * D : 2 * Hk * D + (h + (grp - 2) * Hk) * D) + i;
            const float raw = row[c];
            device const float *st_src = (args.pad2 == 1u && tok == 2u) ? snap_state : state;
            float acc = conv_w[c * K + K - 1] * raw;
            for (uint t = 0; t + 1 < K; t++) acc += conv_w[c * K + t] * st_src[t * C + c];
            for (uint t = 0; t + 2 < K; t++) state[t * C + c] = st_src[(t + 1) * C + c];
            state[(K - 2) * C + c] = raw;
            row[c] = qwen4_silu(acc);
            if (args.pad2 == 2u && tok + 1u < args.n_tokens) {
                const uint64_t hist_elems = (uint64_t)(K - 1u) * C;
                device float *msnap = snap_state + (uint64_t)tok * hist_elems;
                for (uint t = 0; t + 1 < K; t++) msnap[t * C + c] = state[t * C + c];
            } else {
                if (tok == args.snap_tok) {
                    for (uint t = 0; t + 1 < K; t++) snap_state[t * C + c] = state[t * C + c];
                }
                if (tok == args.snap2_tok) {
                    for (uint t = 0; t + 1 < K; t++) snap2_state[t * C + c] = state[t * C + c];
                }
                if (tok == args.snap3_tok) {
                    for (uint t = 0; t + 1 < K; t++) snap3_state[t * C + c] = state[t * C + c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (sgitg < 2) {
            device float *v = row + (sgitg == 0 ? h * D : Hk * D + h * D);
            float ss = 0.0f;
            for (uint r = 0; r < npt; r++) ss += v[tiisg + 32 * r] * v[tiisg + 32 * r];
            ss = simd_sum(ss);
            const float sc = rsqrt(ss + 1e-6f) * (sgitg == 0 ? rsqrt((float)D) : 1.0f);
            for (uint r = 0; r < npt; r++) v[tiisg + 32 * r] *= sc;
        } else {
            device const float *x = mixed + (uint64_t)tok * args.in_dim;
            for (uint rr = (uint)sgitg - 2u; rr < 2 * per_k; rr += nsg - 2u) {
                const uint j = h + (rr / 2) * Hk;
                device const char *wrow = (rr & 1u) ? w_beta : w_alpha;
                const float v = qwen4_row_dot(wrow + (uint64_t)j * args.row_bytes, x, args.weight_type, args.in_dim, tiisg);
                if (tiisg == 0) {
                    if (rr & 1u) gb[(uint64_t)tok * Hv + j] = qwen4_sigmoid(v);
                    else ga[(uint64_t)tok * Hv + j] = exp(ssm_a[j] * qwen4_softplus(v + dt_bias[j]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

/* Disjoint output grids retain the standalone Q8 reduction trees (T == 1). */
kernel void kernel_qwen4_q8_concat(
        constant ds4_metal_args_mul_mv &a, constant ds4_metal_args_mul_mv &b,
        device const char *wa, device const char *wb, device const char *x,
        device char *oa, device char *ob, threadgroup char *shared [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint first = (a.ne01 + 1) / 2;
    if (group.x < first) kernel_mul_mv_q8_0_f32_impl<2, constant ds4_metal_args_mul_mv &>(a, wa, x, oa, shared, group, lane, sg);
    else { group.x -= first; kernel_mul_mv_q8_0_f32_impl<2, constant ds4_metal_args_mul_mv &>(b, wb, x, ob, shared, group, lane, sg); }
}

/* The predictor needs a token ID, not a CPU copy of the entire vocabulary.
 * First reduce independent 4096-value chunks; then merge their winners.
 * The -1e30 initial score and index-zero fallback match sample_argmax. */
struct qwen4_argmax_args { uint n, finish; };
kernel void kernel_qwen4_argmax(
        constant qwen4_argmax_args &args,
        device const float *logits,
        device uint2 *partials,
        device int *out_idx,
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint begin = args.finish ? 0u : group * 4096u;
    const uint end = args.finish ? args.n : min(begin + 4096u, args.n);
    float best = -1.0e30f;
    uint index = 0;
    for (uint i = begin + tid; i < end; i += 256u) {
        const uint2 p = args.finish ? partials[i] : uint2(as_type<uint>(logits[i]), i);
        if ((p.x & 0x7fffffffu) > 0x7f800000u) continue;
        const float v = as_type<float>(p.x);
        if (v > best || (v == best && p.y < index)) { best = v; index = p.y; }
    }
    float top = simd_max(best);
    uint winner = simd_min(best == top ? index : 0xffffffffu);
    threadgroup float scores[8];
    threadgroup uint indices[8];
    if (!lane) { scores[sg] = top; indices[sg] = winner; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        best = lane < 8u ? scores[lane] : -1.0e30f;
        index = lane < 8u ? indices[lane] : 0u;
        top = simd_max(best);
        winner = simd_min(best == top ? index : 0xffffffffu);
        if (!lane) {
            if (args.finish) out_idx[0] = (int)winner;
            else partials[group] = uint2(as_type<uint>(top), winner);
        }
    }
}

/* Fused hc_combine + hc_norm for T >= 1: reads old R and old_inj, writes
 * separate next_R, xn, and inj_part (caller enforces non-aliasing). */
template <typename W>
kernel void kernel_qwen4_hc_combine_norm(
        constant ds4_metal_args_qwen4_hc_norm & args,
        device const float *R,          /* [T][hc*E] */
        device const float *gamma,      /* [hc*E] */
        device const char  *w_inject,   /* [n_inject][hc*E] */
        device float       *xn,         /* [T][hc*E] */
        device float       *inj_part,   /* [T][hc*chunks][n_inject] */
        device float       *next_R,     /* [T][hc*E] */
        device const float *blk,        /* [T][E] */
        device const float *old_inj,    /* [T][hc*chunks][hc] */
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint s = tgpig.x / QWEN4_HC_CHUNKS;
    const uint chunk = tgpig.x % QWEN4_HC_CHUNKS;
    const uint tok = tgpig.y;
    if (s >= args.n_hc || tok >= args.n_tokens) return;
    const uint E = args.n_embd, dim = E * args.n_hc;
    const uint nth = ntg.x, nsg = nth / 32;
    threadgroup float red[5][32];
    device const float *r = R + ((uint64_t)tok * args.n_hc + s) * E;
    device const float *b = blk + (uint64_t)tok * E;
    device const float *g = gamma + s * E;
    device float *o = xn + ((uint64_t)tok * args.n_hc + s) * E;
    device float *nr = next_R + ((uint64_t)tok * args.n_hc + s) * E;
    const W w(w_inject);
    const float weight = qwen4_hc_inject_weight(
        old_inj + (uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS * args.n_hc, args.n_hc, s);
    float ss = 0.0f;
    for (uint i0 = tid; i0 < E; i0 += 8u * nth) {
        float v[8];
        for (uint k = 0; k < 8u; k++) {
            const uint idx = min(i0 + k * nth, E - 1u);
            v[k] = r[idx] + weight * b[idx];
        }
        for (uint k = 0; k < 8u; k++) if (i0 + k * nth < E) ss += v[k] * v[k];
    }
    ss = simd_sum(ss);
    if (tiisg == 0) red[0][sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[0][q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    const uint per = (E + QWEN4_HC_CHUNKS - 1) / QWEN4_HC_CHUNKS;
    const uint i0 = chunk * per, i1 = min(E, i0 + per);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = i0 + tid; i < i1; i += nth) {
        const float combined = r[i] + weight * b[i];
        nr[i] = combined;
        const float v = combined * inv * g[i];
        o[i] = v;
        for (uint j = 0; j < 4; j++) {
            if (j < args.n_inject) acc[j] += w.at((uint64_t)j * dim + s * E + i) * v;
        }
    }
    for (uint j = 0; j < 4; j++) {
        if (j >= args.n_inject) break;
        const float a = simd_sum(acc[j]);
        if (tiisg == 0) red[1 + j][sgitg] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < args.n_inject) {
        float a = 0.0f;
        for (uint q = 0; q < nsg; q++) a += red[1 + tid][q];
        inj_part[((uint64_t)tok * args.n_hc * QWEN4_HC_CHUNKS + s * QWEN4_HC_CHUNKS + chunk) * args.n_inject + tid] = a;
    }
}

#define QWEN4_HC_COMBINE_NORM_INSTANCE(SUFFIX, W) \
template [[host_name("kernel_qwen4_hc_combine_norm_" #SUFFIX)]] \
kernel void kernel_qwen4_hc_combine_norm<W>(constant ds4_metal_args_qwen4_hc_norm &, device const float *, \
        device const float *, device const char *, device float *, device float *, device float *, device const float *, device const float *, uint3, ushort, ushort3, ushort, ushort);
QWEN4_HC_COMBINE_NORM_INSTANCE(f16, qwen4_w_f16)
QWEN4_HC_COMBINE_NORM_INSTANCE(f32, qwen4_w_f32)
QWEN4_HC_COMBINE_NORM_INSTANCE(q8, qwen4_w_q8)

/* MTP Q8_0 eh_proj: mtp_stage emits [e|0] for row 0 and [0|h_s] for rows 1..4,
 * so each half only walks its active E elements (2x less DRAM read, bit-exact). */
template<short r1ptg, bool emb>
kernel void kernel_qwen4_mtp_project_q8(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char *src0,
        device const char *src1,
        device char *dst,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;
    const short chpt = 4, chpb = 8;
    const short nypsg = 32 / nxpsg;
    const short tx = tiisg % nxpsg, ty = tiisg / nxpsg;
    const int i01 = tgpig.x * (nypsg * NSG) + nypsg * sgitg + ty;
    const int E = args.ne00 / 2;
    const int k0 = emb ? 0 : E;
    int out_row[r1ptg];
    device const float4 *y4[r1ptg];
    for (short ir1 = 0; ir1 < r1ptg; ir1++) {
        out_row[ir1] = emb ? ir1 * 5 : (int)tgpig.y * 5 + 1 + ir1;
        y4[ir1] = (device const float4 *)(src1 + (uint64_t)out_row[ir1] * args.nb11 +
                                         (uint64_t)k0 * sizeof(float)) + tx;
    }
    device const block_q8_0 *wrow = i01 < args.ne01 ?
        (device const block_q8_0 *)(src0 + (uint64_t)i01 * args.nb01) :
        (device const block_q8_0 *)src0;
    device const block_q8_0 *xq = wrow + k0 / 32 + tx / chpb;
    float sumf[r1ptg] = { [0 ... r1ptg - 1] = 0.0f };
    short cch = tx % chpb;
    for (int ich = tx; 4 * ich < E; ich += chpt * nxpsg) {
        float4 lx[chpt];
#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ch++) {
            dequantize_q8_0_t4(xq, cch, lx[ch]);
            cch += nxpsg;
            if (cch >= chpb) {
                xq += cch / chpb;
                cch %= chpb;
            }
        }
#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ch++) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ir1++) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch * nxpsg]);
            }
        }
#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ir1++) y4[ir1] += chpt * nxpsg;
    }
    for (short ir1 = 0; ir1 < r1ptg; ir1++) {
        if (nxpsg >= 32) sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        if (nxpsg >= 16) sumf[ir1] += simd_shuffle_down(sumf[ir1], 8);
        if (nxpsg >= 8) sumf[ir1] += simd_shuffle_down(sumf[ir1], 4);
        if (nxpsg >= 4) sumf[ir1] += simd_shuffle_down(sumf[ir1], 2);
        if (nxpsg >= 2) sumf[ir1] += simd_shuffle_down(sumf[ir1], 1);
    }
    uint nonfinite = 0u;
    device const block_q8_0 *zero_half = wrow + (emb ? E / 32 : 0);
    for (int b = tx; b < E / 32; b += nxpsg)
        nonfinite |= (as_type<ushort>(zero_half[b].d) & 0x7c00u) == 0x7c00u;
    if (nxpsg >= 32) nonfinite |= simd_shuffle_down(nonfinite, 16);
    if (nxpsg >= 16) nonfinite |= simd_shuffle_down(nonfinite, 8);
    if (nxpsg >= 8) nonfinite |= simd_shuffle_down(nonfinite, 4);
    if (nxpsg >= 4) nonfinite |= simd_shuffle_down(nonfinite, 2);
    if (nxpsg >= 2) nonfinite |= simd_shuffle_down(nonfinite, 1);
    if (tx == 0 && i01 < args.ne01) {
        for (short ir1 = 0; ir1 < r1ptg; ir1++) {
            device float *out = (device float *)dst + (uint64_t)out_row[ir1] * args.ne0;
            out[i01] = nonfinite ? as_type<float>(0x7fc00000u) : sumf[ir1];
        }
    }
}
template [[host_name("kernel_qwen4_mtp_project_q8_emb_1")]]
kernel void kernel_qwen4_mtp_project_q8<1, true>(constant ds4_metal_args_mul_mv_ext &, device const char *,
    device const char *, device char *, uint3, ushort, ushort);
template [[host_name("kernel_qwen4_mtp_project_q8_emb_2")]]
kernel void kernel_qwen4_mtp_project_q8<2, true>(constant ds4_metal_args_mul_mv_ext &, device const char *,
    device const char *, device char *, uint3, ushort, ushort);
template [[host_name("kernel_qwen4_mtp_project_q8_emb_3")]]
kernel void kernel_qwen4_mtp_project_q8<3, true>(constant ds4_metal_args_mul_mv_ext &, device const char *,
    device const char *, device char *, uint3, ushort, ushort);
template [[host_name("kernel_qwen4_mtp_project_q8_hidden_4")]]
kernel void kernel_qwen4_mtp_project_q8<4, false>(constant ds4_metal_args_mul_mv_ext &, device const char *,
    device const char *, device char *, uint3, ushort, ushort);
