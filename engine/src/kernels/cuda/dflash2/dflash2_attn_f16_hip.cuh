// dflash2: the packed-FP16 v_pk_fma_f16 attention partial for RDNA2/3 without WMMA (#11159)

#pragma once

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_Q4_LITE)
// Packed-FP16 (v_pk_fma_f16) DFlash2 attention for RDNA2/3 without WMMA (#11159):
// Stages Q[32][128] and K/V[32][128] in __half2 (~24 KiB LDS -> 2 CTAs/CU vs 42.6 KiB FP32 -> 1 CTA/CU),
// keeps all 128 threads active on both S = Q * K^T (2x4 tile/thread) and O += P * V (4x8 tile/thread),
// preserves exact FP32 online softmax + cross-tile rescaling, and uses dynamic chunking with attn_merge_kernel<true>.
constexpr int AS2_F16 = 68;   // 64 half2 (128 elems) + 4 half2 pad (272 B, 16-byte aligned)
constexpr int PS_F16  = 36;   // 32 half + 4 half pad (72 B, 8-byte aligned)
__global__ void __launch_bounds__(128, 2) attn_part_f16_kernel(
    const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv,
    float* __restrict__ part, const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
    __shared__ __align__(16) __half2 Qs[32 * AS2_F16];
    __shared__ __align__(16) __half2 Ks[32 * AS2_F16];
    __shared__ __align__(16) __half Ps[32 * PS_F16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int eff_chunk = (nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk;
    const int k_begin = chunk * eff_chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * (HD / 4); i += 128) {
        const int a = i >> 5, d4 = i & 31;
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        const __half2 h0 = __floats2half2_rn(v.x * scale, v.y * scale);
        const __half2 h1 = __floats2half2_rn(v.z * scale, v.w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS2_F16 + d4 * 2]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;

    const int qg_s = tid >> 3, kg_s = tid & 7;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;
    const int k_end = min(k_begin + eff_chunk, nkeys);
    const __half2 zero2 = __float2half2_rn(0.0f);

    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            reg[u] = v;
        }
    };
    auto put_h2 = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            const __half2 h0 = __floats2half2_rn(reg[u].x, reg[u].y);
            const __half2 h1 = __floats2half2_rn(reg[u].z, reg[u].w);
            *reinterpret_cast<uint2*>(&Ks[t * AS2_F16 + d4 * 2]) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
    };

    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_h2(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();

        {
            __half2 acc2[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc2[i][j] = zero2;
#pragma unroll 4
            for (int d2 = 0; d2 < HD / 2; d2 += 4) {
                uint4 qv[2], kv[4];
#pragma unroll
                for (int i = 0; i < 2; ++i) qv[i] = *reinterpret_cast<const uint4*>(&Qs[(qg_s * 2 + i) * AS2_F16 + d2]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const uint4*>(&Ks[(kg_s * 4 + j) * AS2_F16 + d2]);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const __half2 q0 = *reinterpret_cast<const __half2*>(&qv[i].x);
                    const __half2 q1 = *reinterpret_cast<const __half2*>(&qv[i].y);
                    const __half2 q2 = *reinterpret_cast<const __half2*>(&qv[i].z);
                    const __half2 q3 = *reinterpret_cast<const __half2*>(&qv[i].w);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc2[i][j] = __hfma2(q0, *reinterpret_cast<const __half2*>(&kv[j].x), acc2[i][j]);
                        acc2[i][j] = __hfma2(q1, *reinterpret_cast<const __half2*>(&kv[j].y), acc2[i][j]);
                        acc2[i][j] = __hfma2(q2, *reinterpret_cast<const __half2*>(&kv[j].z), acc2[i][j]);
                        acc2[i][j] = __hfma2(q3, *reinterpret_cast<const __half2*>(&kv[j].w), acc2[i][j]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int qi = qg_s * 2 + i, row = qi >> 2;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int t = kg_s * 4 + j, k = k0 + t;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
                    else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                    const float2 f2 = __half22float2(acc2[i][j]);
                    Sc[qi * 33 + t] = ok ? (f2.x + f2.y) : -INFINITY;
                }
            }
        }
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS_F16 + qi] = __float2half(p);
                psum += p;
            }
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        put_h2(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        {
            __half2 ot[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) ot[i][j] = zero2;
#pragma unroll 4
            for (int t = 0; t < 32; ++t) {
                const uint2 p4 = *reinterpret_cast<const uint2*>(&Ps[t * PS_F16 + qg_pv * 4]);
                const __half* ph = reinterpret_cast<const __half*>(&p4);
                const uint4 v4 = *reinterpret_cast<const uint4*>(&Ks[t * AS2_F16 + dg_pv * 4]);
                const __half2 v0 = *reinterpret_cast<const __half2*>(&v4.x);
                const __half2 v1 = *reinterpret_cast<const __half2*>(&v4.y);
                const __half2 v2 = *reinterpret_cast<const __half2*>(&v4.z);
                const __half2 v3 = *reinterpret_cast<const __half2*>(&v4.w);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __half2 pi = __half2half2(ph[i]);
                    ot[i][0] = __hfma2(pi, v0, ot[i][0]);
                    ot[i][1] = __hfma2(pi, v1, ot[i][1]);
                    ot[i][2] = __hfma2(pi, v2, ot[i][2]);
                    ot[i][3] = __hfma2(pi, v3, ot[i][3]);
                }
            }
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __half22float2(ot[i][j]);
                    O[i][2 * j + 0] = fmaf(O[i][2 * j + 0], cr[i], f2.x);
                    O[i][2 * j + 1] = fmaf(O[i][2 * j + 1], cr[i], f2.y);
                }
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o)     = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}
static bool df2_attn_f16_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DF2_ATTN_F16");
        if (v != nullptr && v[0] != '\0') return v[0] != '0';
        return !strata::qwen_defaults_026();
    }();
    return on;
}
#endif

