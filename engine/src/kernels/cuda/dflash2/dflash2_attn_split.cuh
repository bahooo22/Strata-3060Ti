// dflash2: the opt-in STRATA_DF2_ATTN_SPLIT=1 CUDA kernels (own CUDA-only guard) - attn_part_tc_single32_kernel, the 33-chunk split kernel and attn_merge_fast_kernel.

#pragma once

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// Opt-in STRATA_DF2_ATTN_SPLIT=1 kernels (CUDA sm_80+ BF16 KV ring, STACK:0 LOCAL:0 on sm_86 & sm_120):
//   - attn_part_tc_single32_kernel: specialized loop-free 32-key-tile kernel (up to 65 chunks, 4x SM parallelism on q4_lite NKV<=4).
//   - attn_part_tc_split_kernel<32, 32, 64>: 33-chunk split kernel for higher-NKV packs (Flash-Next NKV>4).
//   - attn_merge_fast_kernel: 0-ULP cooperative SMEM merge (eliminates 128x redundant __expf and partial header reads).
template <int C_LE512, int C_LE1024, int C_GT1024>
__device__ __forceinline__ int df2_pick_eff_chunk(int nkeys) {
    return (nkeys <= 512) ? C_LE512 : (nkeys <= 1024) ? C_LE1024 : C_GT1024;
}

template <int C_LE512, int C_LE1024, int C_GT1024>
__global__ void __launch_bounds__(128)
attn_part_tc_split_kernel(const float* q_, const uint16_t* kring_, const uint16_t* vring_,
                          const float* kblk_, const float* vblk_,
                          const int32_t* anchor_pos_, int ring_slots, int window, int kv_heads, int groups_per_kv,
                          float* part_, const int64_t* tag_, const int32_t* epoch_ptr_, bool causal) {
#if STRATA_DF2_TC_SM80
    const float* DF2_PDL_RESTRICT q = q_;
    const uint16_t* DF2_PDL_RESTRICT kring = kring_;
    const uint16_t* DF2_PDL_RESTRICT vring = vring_;
    const float* DF2_PDL_RESTRICT kblk = kblk_;
    const float* DF2_PDL_RESTRICT vblk = vblk_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    float* DF2_PDL_RESTRICT part = part_;
    const int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;

    __shared__ __align__(16) uint16_t Qs[32 * AS16];
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];
        uint16_t VT[HD * VS16];
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1, wk = warp & 1;
    const int g = lane >> 2, tig = lane & 3;

    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int eff_chunk = df2_pick_eff_chunk<C_LE512, C_LE1024, C_GT1024>(nkeys);
    const int k_begin = chunk * eff_chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) { pdl_trigger(); return; }

    auto f2bf16x2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        uint32_t u;
        memcpy(&u, &h, 4);
        return u;
    };

    const float scale = rsqrtf((float) HD);
    float4 qreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, a = i >> 5, d4 = i & 31;
        const int row = a >> 2, gq = a & 3;
        qreg[u] = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + gq) * HD + d4 * 4);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, a = i >> 5, d4 = i & 31;
        const uint32_t p0 = f2bf16x2(qreg[u].x * scale, qreg[u].y * scale);
        const uint32_t p1 = f2bf16x2(qreg[u].z * scale, qreg[u].w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) = make_uint2(p0, p1);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) O[nd][0] = O[nd][1] = O[nd][2] = O[nd][3] = 0.0f;

    const int k_end = min(k_begin + eff_chunk, nkeys);
    auto fetch = [&](int k0, uint2 (&reg)[8], const uint16_t* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
            uint2 v2 = make_uint2(0u, 0u);
            if (k < nctx) {
                const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
                v2 = *reinterpret_cast<const uint2*>(ring + off);
            } else if (k < nkeys) {
                const float4 v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
                v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
            }
            reg[u] = v2;
        }
    };
    auto put_k = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            *reinterpret_cast<uint2*>(&kv_s.K[t * AS16 + d4 * 4]) = reg[u];
        }
    };
    auto put_vt = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31, d0 = d4 * 4;
            kv_s.VT[(d0 + 0) * VS16 + t] = (uint16_t) (reg[u].x & 0xffffu);
            kv_s.VT[(d0 + 1) * VS16 + t] = (uint16_t) (reg[u].x >> 16);
            kv_s.VT[(d0 + 2) * VS16 + t] = (uint16_t) (reg[u].y & 0xffffu);
            kv_s.VT[(d0 + 3) * VS16 + t] = (uint16_t) (reg[u].y >> 16);
        }
    };

    uint2 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_k(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();

        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int q0 = wq * 16, kb0 = wk * 16;
#pragma unroll
        for (int d = 0; d < HD; d += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = qi >> 2;
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
            Sc[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g,     kb0 + 2 * tig,     sc0[0]);
        store_sc(q0 + g,     kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig,     sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig,     sc1[0]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig,     sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f, pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
            pdst[0] = f2bf16x2(pf[0], pf[1]);
            pdst[1] = f2bf16x2(pf[2], pf[3]);
            pdst[2] = f2bf16x2(pf[4], pf[5]);
            pdst[3] = f2bf16x2(pf[6], pf[7]);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        const float cr0 = corr_s[q0 + g], cr1 = corr_s[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0; O[nd][1] *= cr0;
            O[nd][2] *= cr1; O[nd][3] *= cr1;
        }
        const int d_base = wk * 64;
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                const int d_row = d_base + nd * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    __syncthreads();
    pdl_trigger();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
    const int q0 = wq * 16, d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q_; (void) kring_; (void) vring_; (void) kblk_; (void) vblk_; (void) anchor_pos_;
    (void) ring_slots; (void) window; (void) kv_heads; (void) groups_per_kv; (void) part_;
    (void) tag_; (void) epoch_ptr_; (void) causal;
#endif
}

__global__ void __launch_bounds__(128)
attn_part_tc_single32_kernel(const float* q_, const uint16_t* kring_, const uint16_t* vring_,
                             const float* kblk_, const float* vblk_,
                             const int32_t* anchor_pos_, int ring_slots, int window, int kv_heads, int groups_per_kv,
                             float* part_, const int64_t* tag_, const int32_t* epoch_ptr_, bool causal) {
#if STRATA_DF2_TC_SM80
    const float* DF2_PDL_RESTRICT q = q_;
    const uint16_t* DF2_PDL_RESTRICT kring = kring_;
    const uint16_t* DF2_PDL_RESTRICT vring = vring_;
    const float* DF2_PDL_RESTRICT kblk = kblk_;
    const float* DF2_PDL_RESTRICT vblk = vblk_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    float* DF2_PDL_RESTRICT part = part_;
    const int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;

    __shared__ __align__(16) uint16_t Qs[32 * AS16];
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];
        uint16_t VT[HD * VS16];
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1, wk = warp & 1;
    const int g = lane >> 2, tig = lane & 3;

    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k0 = chunk * 32;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k0 >= nkeys) { pdl_trigger(); return; }

    auto f2bf16x2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        uint32_t u;
        memcpy(&u, &h, 4);
        return u;
    };

    const float scale = rsqrtf((float) HD);
    float4 qreg[8];
    uint2 kreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, a = i >> 5, d4 = i & 31;
        const int row = a >> 2, gq = a & 3;
        qreg[u] = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + gq) * HD + d4 * 4);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
        uint2 v2 = make_uint2(0u, 0u);
        if (k < nctx) {
            const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
            v2 = *reinterpret_cast<const uint2*>(kring + off);
        } else if (k < nkeys) {
            const float4 v = *reinterpret_cast<const float4*>(kblk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
        }
        kreg[u] = v2;
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, a = i >> 5, d4 = i & 31;
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) =
            make_uint2(f2bf16x2(qreg[u].x * scale, qreg[u].y * scale), f2bf16x2(qreg[u].z * scale, qreg[u].w * scale));
        *reinterpret_cast<uint2*>(&kv_s.K[a * AS16 + d4 * 4]) = kreg[u];
    }
    if (tid < 32) {
        const int k = k0 + tid;
        kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
    }
    uint2 vreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
        uint2 v2 = make_uint2(0u, 0u);
        if (k < nctx) {
            const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
            v2 = *reinterpret_cast<const uint2*>(vring + off);
        } else if (k < nkeys) {
            const float4 v = *reinterpret_cast<const float4*>(vblk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
        }
        vreg[u] = v2;
    }
    __syncthreads();

    float sc0[4] = {0.f, 0.f, 0.f, 0.f};
    float sc1[4] = {0.f, 0.f, 0.f, 0.f};
    const int q0 = wq * 16, kb0 = wk * 16;
#pragma unroll
    for (int d = 0; d < HD; d += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
        df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
        const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
        const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
        df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
    }
    auto store_sc = [&](int qi, int t, float val) {
        const int k = k0 + t, row = qi >> 2;
        bool ok = k < nkeys;
        if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
        else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
        Sc[qi * 33 + t] = ok ? val : -INFINITY;
    };
    store_sc(q0 + g,     kb0 + 2 * tig,     sc0[0]);
    store_sc(q0 + g,     kb0 + 2 * tig + 1, sc0[1]);
    store_sc(q0 + g + 8, kb0 + 2 * tig,     sc0[2]);
    store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
    store_sc(q0 + g,     kb0 + 8 + 2 * tig,     sc1[0]);
    store_sc(q0 + g,     kb0 + 8 + 2 * tig + 1, sc1[1]);
    store_sc(q0 + g + 8, kb0 + 8 + 2 * tig,     sc1[2]);
    store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
    __syncthreads();

    {
        const int qi = tid >> 2, sub = tid & 3;
        float v[8], tmax = -INFINITY;
#pragma unroll
        for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
        float psum = 0.0f, pf[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - tmax);
            pf[u] = p;
            psum += p;
        }
        uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
        pdst[0] = f2bf16x2(pf[0], pf[1]);
        pdst[1] = f2bf16x2(pf[2], pf[3]);
        pdst[2] = f2bf16x2(pf[4], pf[5]);
        pdst[3] = f2bf16x2(pf[6], pf[7]);
        psum += __shfl_xor_sync(0xffffffffu, psum, 1);
        psum += __shfl_xor_sync(0xffffffffu, psum, 2);
        if (sub == 0) { m_s[qi] = tmax; l_s[qi] = psum; }
    }
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, t = i >> 5, d4 = i & 31, d0 = d4 * 4;
        kv_s.VT[(d0 + 0) * VS16 + t] = (uint16_t) (vreg[u].x & 0xffffu);
        kv_s.VT[(d0 + 1) * VS16 + t] = (uint16_t) (vreg[u].x >> 16);
        kv_s.VT[(d0 + 2) * VS16 + t] = (uint16_t) (vreg[u].y & 0xffffu);
        kv_s.VT[(d0 + 3) * VS16 + t] = (uint16_t) (vreg[u].y >> 16);
    }
    __syncthreads();

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) O[nd][0] = O[nd][1] = O[nd][2] = O[nd][3] = 0.0f;
    const int d_base = wk * 64;
#pragma unroll
    for (int t = 0; t < 32; t += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            const int d_row = d_base + nd * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
        }
    }

    pdl_trigger();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q_; (void) kring_; (void) vring_; (void) kblk_; (void) vblk_; (void) anchor_pos_;
    (void) ring_slots; (void) window; (void) kv_heads; (void) groups_per_kv; (void) part_;
    (void) tag_; (void) epoch_ptr_; (void) causal;
#endif
}

template <int C_LE512, int C_LE1024, int C_GT1024, int MAX_CHUNKS>
__global__ void __launch_bounds__(128)
attn_merge_fast_kernel(const float* part_, const int32_t* anchor_pos_, int window, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT part = part_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    __shared__ float s_mc[MAX_CHUNKS];
    __shared__ float s_lc[MAX_CHUNKS];
    __shared__ float s_w[MAX_CHUNKS];
    __shared__ float s_M;
    __shared__ float s_L;

    const int a = blockIdx.x;
    const int qgroup = a >> 5, qi = a & 31, d = threadIdx.x;
    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + kDf2Rows;
    const int eff_chunk = df2_pick_eff_chunk<C_LE512, C_LE1024, C_GT1024>(nkeys);
    int nchunks = (nkeys + eff_chunk - 1) / eff_chunk;
    if (nchunks > MAX_CHUNKS) nchunks = MAX_CHUNKS;

    if (d < nchunks) {
        const float* p = part + ((size_t) d * gridDim.x + a) * 130;
        s_mc[d] = p[0];
        s_lc[d] = p[1];
    }
    __syncthreads();
    if (d == 0) {
        float M = -INFINITY;
        for (int c = 0; c < nchunks; ++c) M = fmaxf(M, s_mc[c]);
        s_M = M;
    }
    __syncthreads();
    const float M = s_M;
    if (d < nchunks) {
        const float mc = s_mc[d];
        s_w[d] = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
    }
    __syncthreads();
    if (d == 0) {
        float L = 0.0f;
        for (int c = 0; c < nchunks; ++c) L += s_lc[c] * s_w[c];
        s_L = L;
    }
    __syncthreads();

    const float L = s_L;
    float o = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* p = part + ((size_t) c * gridDim.x + a) * 130;
        o = fmaf(p[2 + d], s_w[c], o);
    }
    const int row = qi >> 2, g = qi & 3;
    const int q_heads = gridDim.x / kDf2Rows;
    pdl_trigger();
    quant_block(L > 0.0f ? o / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq_, xd_);
}
#endif
