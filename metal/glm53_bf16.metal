// BF16 model-weight kernels used by GLM-5.3 Flash.

static inline float glm53_bf16_to_f32(ushort value) {
    return as_type<float>((uint)value << 16);
}

struct glm53_bf16_matmul_args {
    uint in_dim;
    uint out_dim;
    uint n_rows;
};

kernel void kernel_glm53_embedding_bf16(
        constant glm53_bf16_matmul_args &args,
        device const ushort             *weights,
        device const int                *tokens,
        device float                    *out,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint row = gid.y;
    if (d >= args.in_dim || row >= args.n_rows) return;
    const int token = tokens[row];
    out[(ulong)row * args.in_dim + d] =
        token >= 0 && (uint)token < args.out_dim
            ? glm53_bf16_to_f32(weights[(ulong)(uint)token * args.in_dim + d])
            : 0.0f;
}

/* One simdgroup owns one output row. Eight independent loads expose enough
 * memory-level parallelism for decode without changing the reduction tree. */
kernel void kernel_glm53_mul_mv_bf16_f32(
        constant glm53_bf16_matmul_args &args,
        device const ushort             *weights,
        device const float              *x,
        device float                    *out,
        uint2 tgpig [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint out_row = tgpig.x * (uint)nsg + sg;
    const uint token = tgpig.y;
    if (out_row >= args.out_dim || token >= args.n_rows) return;

    device const ushort *w = weights + (ulong)out_row * args.in_dim;
    device const float *xr = x + (ulong)token * args.in_dim;
    float sum = 0.0f;
    uint k = lane;
    for (; k + 224u < args.in_dim; k += 256u) {
        const ushort w0 = w[k];
        const ushort w1 = w[k + 32u];
        const ushort w2 = w[k + 64u];
        const ushort w3 = w[k + 96u];
        const ushort w4 = w[k + 128u];
        const ushort w5 = w[k + 160u];
        const ushort w6 = w[k + 192u];
        const ushort w7 = w[k + 224u];
        const float x0 = xr[k];
        const float x1 = xr[k + 32u];
        const float x2 = xr[k + 64u];
        const float x3 = xr[k + 96u];
        const float x4 = xr[k + 128u];
        const float x5 = xr[k + 160u];
        const float x6 = xr[k + 192u];
        const float x7 = xr[k + 224u];
        sum = fma(glm53_bf16_to_f32(w0), x0, sum);
        sum = fma(glm53_bf16_to_f32(w1), x1, sum);
        sum = fma(glm53_bf16_to_f32(w2), x2, sum);
        sum = fma(glm53_bf16_to_f32(w3), x3, sum);
        sum = fma(glm53_bf16_to_f32(w4), x4, sum);
        sum = fma(glm53_bf16_to_f32(w5), x5, sum);
        sum = fma(glm53_bf16_to_f32(w6), x6, sum);
        sum = fma(glm53_bf16_to_f32(w7), x7, sum);
    }
    for (; k < args.in_dim; k += 32u) {
        sum = fma(glm53_bf16_to_f32(w[k]), xr[k], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) out[(ulong)token * args.out_dim + out_row] = sum;
}

/* Dense Qwen: share a BF16 weight load across four token rows,
 * while retaining the scalar kernel's lane assignment, FMA order and sum.
 * No half activation conversion or matrix-unit reduction is used. */
kernel void kernel_qwen_mul_mv_bf16_f32_rows4(
        constant glm53_bf16_matmul_args &args,
        device const ushort *weights,
        device const float *x,
        device float *out,
        uint2 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint row=tg.x*(uint)nsg+sg, first=tg.y*4u;
    if(row>=args.out_dim)return;
    device const ushort *w=weights+(ulong)row*args.in_dim;
    float sums[4]={0,0,0,0};
    uint k=lane;
    for(;k+224u<args.in_dim;k+=256u) {
        float ws[8];
#pragma clang loop unroll(full)
        for(uint j=0;j<8;j++)ws[j]=glm53_bf16_to_f32(w[k+j*32u]);
#pragma clang loop unroll(full)
        for(uint c=0;c<4;c++)if(first+c<args.n_rows) {
            device const float *xr=x+(ulong)(first+c)*args.in_dim;
#pragma clang loop unroll(full)
            for(uint j=0;j<8;j++)sums[c]=fma(ws[j],xr[k+j*32u],sums[c]);
        }
    }
    for(;k<args.in_dim;k+=32u) {
        float value=glm53_bf16_to_f32(w[k]);
#pragma clang loop unroll(full)
        for(uint c=0;c<4;c++)if(first+c<args.n_rows)
            sums[c]=fma(value,x[(ulong)(first+c)*args.in_dim+k],sums[c]);
    }
#pragma clang loop unroll(full)
    for(uint c=0;c<4;c++) {
        float value=simd_sum(sums[c]);
        if(lane==0&&first+c<args.n_rows)out[(ulong)(first+c)*args.out_dim+row]=value;
    }
}

struct glm53_bf16_block16 {
    ushort v[16];
};

template <typename type4x4>
void glm53_dequantize_bf16(
        device const glm53_bf16_block16 *src,
        short il,
        thread type4x4 &reg) {
    (void)il;
    float4x4 values;
    for (short i = 0; i < 16; i++) {
        values[i / 4][i % 4] = glm53_bf16_to_f32(src->v[i]);
    }
    reg = (type4x4)values;
}

typedef decltype(kernel_mul_mm<
        half, half4x4, simdgroup_half8x8,
        half, half2x4, simdgroup_half8x8,
        glm53_bf16_block16, 1, glm53_dequantize_bf16,
        float, float4x4, float, float2x4>) glm53_mul_mm_bf16_t;

template [[host_name("kernel_glm53_mul_mm_bf16_f32")]]
kernel glm53_mul_mm_bf16_t kernel_mul_mm<
        half, half4x4, simdgroup_half8x8,
        half, half2x4, simdgroup_half8x8,
        glm53_bf16_block16, 1, glm53_dequantize_bf16,
        half, half4x4, float, float2x4>;

#if defined(DS4_METAL_HAS_TENSOR)
template [[host_name("kernel_mul_mm_bf16_f32_nax_direct_rhs")]]
kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32,  half, half4x4, glm53_bf16_block16, 1, glm53_dequantize_bf16, float, float4x4, float>;
template [[host_name("kernel_mul_mm_bf16_f32_nax_direct_rhs_n64")]]
kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64,  half, half4x4, glm53_bf16_block16, 1, glm53_dequantize_bf16, float, float4x4, float>;
template [[host_name("kernel_mul_mm_bf16_f32_nax_direct_rhs_n128")]]
kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, glm53_bf16_block16, 1, glm53_dequantize_bf16, float, float4x4, float>;

// Vectorized f32 -> bfloat conversion for TurboNAX native BF16 NAX GEMM.
kernel void kernel_f32_to_bf16_rows(
        constant glm53_bf16_matmul_args &args [[buffer(0)]],
        device const float              *src  [[buffer(1)]],
        device bfloat                   *dst  [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    const uint64_t total4 = ((uint64_t)args.n_rows * args.in_dim) >> 2;
    if ((uint64_t)gid >= total4) return;
    const float4 v = ((device const float4 *)src)[gid];
    ((device bfloat4 *)dst)[gid] = bfloat4(v);
}

// TurboNAX-inspired (credit: davidtai/turbonax src/kernels/gemm.metal) native
// bfloat x bfloat -> float M5 NAX GEMM: direct device tensors, zero threadgroup
// staging, zero K-loop barriers, 2D L2 tile swizzling (NO_DEAD_TG).
template <int BM, int BN, int NSG, int SWZ>
kernel void kernel_mul_mm_bf16_tnx(
        constant glm53_bf16_matmul_args &args [[buffer(0)]],
        device const bfloat             *W    [[buffer(1)]], /* [out_dim, in_dim] */
        device const bfloat             *X    [[buffer(2)]], /* [n_rows, in_dim] */
        device float                    *dst  [[buffer(3)]], /* [n_rows, out_dim] */
        uint3 tgpig [[threadgroup_position_in_grid]]) {
    const int N_out = int(args.out_dim);
    const int M_tok = int(args.n_rows);
    const int K     = int(args.in_dim);
    const int TM = (M_tok + BM - 1) / BM;
    const int TN = (N_out + BN - 1) / BN;
    const int t  = int(tgpig.x);
    if (t >= TM * TN) return;

    const int GRP = min(1 << SWZ, TM);
    const int full_m_tiles = (TM / GRP) * GRP * TN;
    int tm_base, band_h, t_band;
    if (t < full_m_tiles) {
        const int row_band = t / (GRP * TN);
        tm_base = row_band * GRP;
        band_h  = GRP;
        t_band  = t % (GRP * TN);
    } else {
        tm_base = (TM / GRP) * GRP;
        band_h  = TM - tm_base;
        t_band  = t - full_m_tiles;
    }
    const int GC = min(1 << SWZ, TN);
    const int BC_FULL = TN / GC;
    const int full_n_tiles = band_h * (BC_FULL * GC);
    int tn_base, w_;
    if (t_band < full_n_tiles) {
        const int col_blk = t_band / (band_h * GC);
        tn_base = col_blk * GC;
        w_      = t_band % (band_h * GC);
    } else {
        tn_base = BC_FULL * GC;
        w_      = t_band - full_n_tiles;
    }
    const int tm = tm_base + (w_ % band_h);
    const int tn = tn_base + (w_ / band_h);
    const int m0 = tm * BM;
    const int n0 = tn * BN;
    const int rows = min(BM, M_tok - m0);
    const int cols = min(BN, N_out - n0);

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        (device bfloat *)X + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(K, rows), array<int32_t, 2>({1, K}));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        (device bfloat *)W + size_t(n0) * size_t(K),
        dextents<int32_t, 2>(K, cols), array<int32_t, 2>({1, K}));

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);

    if (rows == BM && cols == BN) {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tD(
            dst + size_t(m0) * size_t(N_out) + size_t(n0),
            dextents<int32_t, 2>(BN, BM), array<int32_t, 2>({1, N_out}));
        cT.store(tD);
    } else {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                const int rr = m0 + idx[1];
                const int cc = n0 + idx[0];
                if (rr < M_tok && cc < N_out) {
                    dst[size_t(rr) * size_t(N_out) + size_t(cc)] = cT[i];
                }
            }
        }
    }
}

template [[host_name("kernel_mul_mm_bf16_tnx_64x128_sg4")]]
kernel void kernel_mul_mm_bf16_tnx<64, 128, 4, 3>(
    constant glm53_bf16_matmul_args &, device const bfloat *,
    device const bfloat *, device float *, uint3);
template [[host_name("kernel_mul_mm_bf16_tnx_64x64_sg4")]]
kernel void kernel_mul_mm_bf16_tnx<64, 64, 4, 3>(
    constant glm53_bf16_matmul_args &, device const bfloat *,
    device const bfloat *, device float *, uint3);
template [[host_name("kernel_mul_mm_bf16_tnx_32x64_sg4")]]
kernel void kernel_mul_mm_bf16_tnx<32, 64, 4, 2>(
    constant glm53_bf16_matmul_args &, device const bfloat *,
    device const bfloat *, device float *, uint3);
#endif

// One-time F32 -> BF16 conversion of a GLM-5.3-Flash layer's router
// projection so the prefill router can run on the tuned BF16 tensor-unit
// matmul.  Round-to-nearest even on the discarded low half; router weights
// are finite.
kernel void kernel_glm53_cvt_f32_bf16(
        device const float  *src,
        device ushort       *dst,
        constant uint       &count,
        uint gid [[thread_position_in_grid]],
        uint tit [[threads_per_grid]]) {
    for (uint i = gid; i < count; i += tit) {
        const uint u = as_type<uint>(src[i]);
        dst[i] = (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
}

struct ds4_metal_args_glm53_mtp_stage {
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_tokens;
    float    eps;
};

/* Batched GLM-5.2/5.3 MTP input staging:
 * cat[tok, 0..E-1]   = rmsnorm(e[tok], g_e)
 * cat[tok, E..2*E-1] = rmsnorm(mean_s(hc[tok, s]), g_h)
 * Grid: (2, n_tokens, 1), threads: (256, 1, 1). */
kernel void kernel_glm53_mtp_stage_batch(
        constant ds4_metal_args_glm53_mtp_stage & args,
        device const float *e,
        device const float *hc,
        device const float *g_e,
        device const float *g_h,
        device float       *cat,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint half_id = tgpig.x;
    const uint tok = tgpig.y;
    if (half_id >= 2u || tok >= args.n_tokens) return;
    const uint E = args.n_embd;
    const uint hc_n = args.n_hc;
    const uint nth = ntg.x;
    const uint nsg = nth / 32u;
    threadgroup float red[32];
    const float inv_hc = 1.0f / (float)hc_n;
    device const float *src_e = e + (uint64_t)tok * E;
    device const float *src_hc = hc + (uint64_t)tok * hc_n * E;
    device float *dst = cat + ((uint64_t)tok * 2u + half_id) * E;
    float ss = 0.0f;
    if (half_id == 0u) {
        for (uint i = tid; i < E; i += nth) {
            const float v = src_e[i];
            ss += v * v;
        }
    } else {
        for (uint i = tid; i < E; i += nth) {
            float m = 0.0f;
            for (uint s = 0; s < hc_n; s++) m += src_hc[(uint64_t)s * E + i];
            m *= inv_hc;
            ss += m * m;
        }
    }
    ss = simd_sum(ss);
    if (tiisg == 0) red[sgitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < nsg; q++) tot += red[q];
    const float inv = rsqrt(tot / (float)E + args.eps);
    device const float *g = (half_id == 0u) ? g_e : g_h;
    if (half_id == 0u) {
        for (uint i = tid; i < E; i += nth) dst[i] = src_e[i] * inv * g[i];
    } else {
        for (uint i = tid; i < E; i += nth) {
            float m = 0.0f;
            for (uint s = 0; s < hc_n; s++) m += src_hc[(uint64_t)s * E + i];
            dst[i] = (m * inv_hc) * inv * g[i];
        }
    }
}

struct ds4_metal_args_glm53_top2 {
    uint32_t n;
    uint32_t finish;
};

struct ds4_glm53_top2_slot {
    float best_v;
    float second_v;
    int32_t best_id;
    int32_t pad;
};

static inline void glm53_top2_merge(
        thread float &b1, thread int32_t &id1, thread float &s1,
        float b2, int32_t id2, float s2) {
    if (id2 < 0) return;
    if (id1 < 0) {
        b1 = b2; id1 = id2; s1 = s2;
        return;
    }
    /* Deterministic ascending-index tie break matching the sequential CPU loop:
     * strictly greater value wins; equal values keep the smaller index and
     * promote the other to second_v. */
    const bool take2 = (id2 < id1) ? !(b1 > b2) : (b2 > b1);
    if (take2) {
        const float cand = (b1 > s2) ? b1 : s2;
        b1 = b2;
        id1 = id2;
        s1 = cand;
    } else {
        if (b2 > s1) s1 = b2;
    }
}

kernel void kernel_glm53_top2(
        constant ds4_metal_args_glm53_top2 & args,
        device const float                 * logits,
        device ds4_glm53_top2_slot         * partials,
        device ds4_glm53_top2_slot         * out_slot,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tid  [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    float best_v = -FLT_MAX;
    float second_v = -FLT_MAX;
    int32_t best_id = -1;

    if (args.finish == 0u) {
        const uint base = tgpig.x * 4096u;
        const uint end = min(base + 4096u, args.n);
        for (uint i = base + tid; i < end; i += 256u) {
            const float v = logits[i];
            if (isnan(v)) continue;
            glm53_top2_merge(best_v, best_id, second_v, v, (int32_t)i, -FLT_MAX);
        }
    } else {
        for (uint i = tid; i < args.n; i += 256u) {
            const ds4_glm53_top2_slot sl = partials[i];
            glm53_top2_merge(best_v, best_id, second_v, sl.best_v, sl.best_id, sl.second_v);
        }
    }

    threadgroup float tg_b[256];
    threadgroup float tg_s[256];
    threadgroup int32_t tg_id[256];
    tg_b[tid] = best_v;
    tg_s[tid] = second_v;
    tg_id[tid] = best_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort step = 128u; step > 0u; step >>= 1u) {
        if (tid < step) {
            float b1 = tg_b[tid];
            float s1 = tg_s[tid];
            int32_t id1 = tg_id[tid];
            glm53_top2_merge(b1, id1, s1, tg_b[tid + step], tg_id[tid + step], tg_s[tid + step]);
            tg_b[tid] = b1;
            tg_s[tid] = s1;
            tg_id[tid] = id1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        ds4_glm53_top2_slot res;
        res.best_v = tg_b[0];
        res.second_v = tg_s[0];
        res.best_id = tg_id[0] < 0 ? 0 : tg_id[0];
        res.pad = 0;
        if (args.finish == 0u) {
            partials[tgpig.x] = res;
        } else {
            out_slot[0] = res;
        }
    }
    (void)sgitg;
    (void)tiisg;
}
