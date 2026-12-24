#include <metal_stdlib>
using namespace metal;

struct ds4_dflash2_conv_args {
    uint32_t n_tok;
    uint32_t hidden;
    uint32_t ksize;
    uint32_t group;
    uint32_t tap;
};
kernel void kernel_dflash2_grouped_conv(
        constant ds4_dflash2_conv_args & args [[buffer(0)]],
        device const float *hidden [[buffer(1)]],
        device const float *dynamic [[buffer(2)]],
        device const float *base [[buffer(3)]],
        device float *out [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    const uint32_t n = args.n_tok * args.hidden;
    if (gid >= n) return;
    const uint32_t t = gid / args.hidden;
    const uint32_t ch = gid % args.hidden;
    const uint32_t groups = args.hidden / args.group;
    const uint32_t g = ch / args.group;
    float acc = 0.0f;
    const uint32_t dyn_tok = args.ksize * groups;
    for (uint32_t off = 0; off < args.ksize; off++) {
        const int src = (int)t - (int)off;
        const float v = src >= 0 ? hidden[(uint32_t)src * args.hidden + ch] : 0.0f;
        const float kb = base[args.hidden * (off + args.ksize * args.tap) + ch];
        const float dyn = dynamic[(ulong)t * 2u * dyn_tok + (ulong)args.tap * dyn_tok +
                                  (ulong)off * groups + g];
        acc += (kb + dyn) * v;
    }
    out[gid] = acc;
}

struct ds4_dflash2_sdpa_args {
    uint32_t n_tok;
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t head_dim;
};

kernel void kernel_dflash2_sdpa(
        constant ds4_dflash2_sdpa_args & args [[buffer(0)]],
        device const float *q [[buffer(1)]],
        device const float *k_ctx [[buffer(2)]],
        device const float *v_ctx [[buffer(3)]],
        device const float *k_prop [[buffer(4)]],
        device const float *v_prop [[buffer(5)]],
        device float *out [[buffer(6)]],
        uint gid [[thread_position_in_grid]]) {
    const uint32_t n = args.n_tok * args.n_head;
    if (gid >= n) return;
    const uint32_t t = gid / args.n_head;
    const uint32_t h = gid % args.n_head;
    const uint32_t heads_per_kv = args.n_head / args.n_kv;
    const uint32_t kv_h = h / heads_per_kv;
    const float scale = 1.0f / sqrt((float)args.head_dim);
    device const float *qh = q + ((ulong)t * args.n_head + h) * args.head_dim;
    device float *oh = out + ((ulong)t * args.n_head + h) * args.head_dim;
    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float acc[128];
    for (uint32_t d = 0; d < args.head_dim && d < 128u; d++) acc[d] = 0.0f;
    const uint32_t n_key = 1u + args.n_tok;
    for (uint32_t s = 0; s < n_key; s++) {
        device const float *kh;
        device const float *vh;
        if (s == 0u) {
            kh = k_ctx + (ulong)kv_h * args.head_dim;
            vh = v_ctx + (ulong)kv_h * args.head_dim;
        } else {
            kh = k_prop + ((ulong)(s - 1u) * args.n_kv + kv_h) * args.head_dim;
            vh = v_prop + ((ulong)(s - 1u) * args.n_kv + kv_h) * args.head_dim;
        }
        float dot = 0.0f;
        for (uint32_t d = 0; d < args.head_dim; d++) dot += qh[d] * kh[d];
        dot *= scale;
        const float m_curr = m_prev > dot ? m_prev : dot;
        const float alpha = exp(m_prev - m_curr);
        const float beta = exp(dot - m_curr);
        l_prev = l_prev * alpha + beta;
        for (uint32_t d = 0; d < args.head_dim && d < 128u; d++) {
            acc[d] = acc[d] * alpha + beta * vh[d];
        }
        m_prev = m_curr;
    }
    const float inv_l = 1.0f / (l_prev > 1e-8f ? l_prev : 1.0f);
    for (uint32_t d = 0; d < args.head_dim && d < 128u; d++) oh[d] = acc[d] * inv_l;
}

struct ds4_dflash2_rope_neox_args {
    uint32_t n_tok;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t pos0;
    float    freq_base;
    uint32_t pad0;
};

kernel void kernel_dflash2_rope_neox(
        constant ds4_dflash2_rope_neox_args & args [[buffer(0)]],
        device float *x [[buffer(1)]],
        uint gid [[thread_position_in_grid]]) {
    const uint32_t half_dim = args.head_dim >> 1;
    const uint32_t total = args.n_tok * args.n_head * half_dim;
    if (gid >= total) return;
    const uint32_t i = gid % half_dim;
    const uint32_t row = gid / half_dim;
    const uint32_t t = row / args.n_head;
    const float pos = (float)(args.pos0 + t);
    const float theta = pos * pow(args.freq_base, -2.0f * (float)i / (float)args.head_dim);
    const float c = cos(theta);
    const float s = sin(theta);
    device float *p = x + (ulong)row * args.head_dim;
    const float x0 = p[i];
    const float x1 = p[i + half_dim];
    p[i]            = x0 * c - x1 * s;
    p[i + half_dim] = x0 * s + x1 * c;
}

/* Sliding-window DFlash2 SDPA: one 32-lane simdgroup per (query_tok, q_head).
 * Attends over n_ctx cached context KV rows + proposal KV rows (causal or bidir). */
struct ds4_dflash2_sdpa_ctx_args {
    uint32_t n_tok;
    uint32_t n_ctx;
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t causal;
};

kernel void kernel_dflash2_sdpa_ctx(
        constant ds4_dflash2_sdpa_ctx_args & args [[buffer(0)]],
        device const float *q      [[buffer(1)]],
        device const float *k_ctx  [[buffer(2)]],
        device const float *v_ctx  [[buffer(3)]],
        device const float *k_prop [[buffer(4)]],
        device const float *v_prop [[buffer(5)]],
        device float       *out    [[buffer(6)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint32_t h = tgpig.x;
    const uint32_t t = tgpig.y;
    if (h >= args.n_head || t >= args.n_tok) return;
    const uint32_t D = args.head_dim;
    const uint32_t npt = D / 32u;
    const uint32_t kv_h = h / (args.n_head / args.n_kv);
    const float scale = rsqrt((float)D);
    device const float *qh = q + ((ulong)t * args.n_head + h) * D + lane * npt;
    device float *oh = out + ((ulong)t * args.n_head + h) * D + lane * npt;
    float qv[4];
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t i = 0; i < npt; i++) qv[i] = qh[i];

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    const uint32_t total_k = args.causal ? (args.n_ctx + t + 1u) : (args.n_ctx + args.n_tok);
    for (uint32_t s = 0; s < total_k; s++) {
        device const float *kh;
        device const float *vh;
        if (s < args.n_ctx) {
            const ulong off = ((ulong)s * args.n_kv + kv_h) * D + lane * npt;
            kh = k_ctx + off;
            vh = v_ctx + off;
        } else {
            const ulong off = ((ulong)(s - args.n_ctx) * args.n_kv + kv_h) * D + lane * npt;
            kh = k_prop + off;
            vh = v_prop + off;
        }
        float dot = 0.0f;
        for (uint32_t i = 0; i < npt; i++) dot += qv[i] * kh[i];
        dot = simd_sum(dot) * scale;
        const float m_curr = max(m_prev, dot);
        const float alpha = exp(m_prev - m_curr);
        const float beta  = exp(dot - m_curr);
        l_prev = l_prev * alpha + beta;
        for (uint32_t i = 0; i < npt; i++) acc[i] = acc[i] * alpha + beta * vh[i];
        m_prev = m_curr;
    }
    const float inv_l = 1.0f / (l_prev > 1e-8f ? l_prev : 1.0f);
    for (uint32_t i = 0; i < npt; i++) oh[i] = acc[i] * inv_l;
}

/* Exact per-row top-K (K <= 16) partial extraction: 128 threadgroups x 256 threads per row.
 * Each thread holds up to 16 elements in registers and extracts exact top-K within its TG. */
struct ds4_dflash2_topk_args {
    uint32_t n_rows;
    uint32_t n_vocab;
    uint32_t top_k;
    uint32_t n_tg;
};

kernel void kernel_dflash2_topk16(
        constant ds4_dflash2_topk_args & args [[buffer(0)]],
        device const float *logits   [[buffer(1)]],
        device float       *out_val  [[buffer(2)]],
        device int32_t     *out_idx  [[buffer(3)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort sg   [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint32_t tg = tgpig.x;
    const uint32_t row = tgpig.y;
    if (tg >= args.n_tg || row >= args.n_rows) return;
    const uint32_t K = args.top_k <= 16u ? args.top_k : 16u;
    const uint32_t chunk = (args.n_vocab + args.n_tg - 1u) / args.n_tg;
    const uint32_t c0 = tg * chunk;
    const uint32_t c1 = min(c0 + chunk, args.n_vocab);
    device const float *src = logits + (ulong)row * args.n_vocab;

    float vals[16];
    int32_t idxs[16];
    uint32_t cnt = 0u;
    for (uint32_t pos = c0 + tid; pos < c1 && cnt < 16u; pos += 256u) {
        vals[cnt] = src[pos];
        idxs[cnt] = (int32_t)pos;
        cnt++;
    }

    threadgroup float   sg_val[8];
    threadgroup int32_t sg_idx[8];
    threadgroup int32_t win_idx;

    const ulong dst_base = ((ulong)row * args.n_tg + tg) * K;
    for (uint32_t k = 0; k < K; k++) {
        float bv = -INFINITY;
        int32_t bi = -1;
        uint32_t bslot = 16u;
        for (uint32_t j = 0; j < cnt; j++) {
            if (vals[j] > bv) {
                bv = vals[j];
                bi = idxs[j];
                bslot = j;
            }
        }
        /* Simdgroup reduction (32 -> 1). */
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(bv, off);
            const int32_t oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sg_val[sg] = bv;
            sg_idx[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float gv = -INFINITY;
            int32_t gi = -1;
            for (uint32_t s = 0; s < 8u; s++) {
                const float sv = sg_val[s];
                const int32_t si = sg_idx[s];
                if (sv > gv || (sv == gv && si >= 0 && (gi < 0 || si < gi))) {
                    gv = sv;
                    gi = si;
                }
            }
            out_val[dst_base + k] = gv;
            out_idx[dst_base + k] = gi;
            win_idx = gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bslot < cnt && idxs[bslot] == win_idx) {
            vals[bslot] = -INFINITY;
        }
    }
}
