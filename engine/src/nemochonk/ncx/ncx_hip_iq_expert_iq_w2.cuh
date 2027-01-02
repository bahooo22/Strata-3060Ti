// ncx: ncx_hip_iq_expert_iq_w2.cuh - k_expert_iq_w2_dedup_hip

#pragma once

template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w2_dedup_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const float* __restrict__ hbuf, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096, KT = 1024;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *n_it) return;
    const ExpDesc d = tab[it_exp[it]];
    if (d.base == nullptr) return;
    const int cnt = it_cnt[it];

    alignas(16) __shared__ int8_t s_xq[4][KT];
    __shared__ float s_xsc[4][32];
    __shared__ IqLdsLut<CODE> s_lut;

    const int tid = threadIdx.x;
    s_lut.load(tid);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
    const uint8_t* base = d.base + d.w2off;
    const uint8_t* row0 = base + static_cast<size_t>(r0) * static_cast<size_t>(16 * SBB);
    const uint8_t* row1 = row0 + static_cast<size_t>(16 * SBB);

    // Fast path for cnt == 1 (~60-67% of experts): single-barrier full-4096 LDS load, identical to k_expert_iq_w2_hip!
    if (cnt == 1) {
        const int p0 = it_p[it * 4];
        int8_t* s_xq1 = &s_xq[0][0];
        float* s_xsc1 = &s_xsc[0][0];
        *reinterpret_cast<uint4*>(&s_xq1[tid * 16]) = *reinterpret_cast<const uint4*>(hbuf_aq_cptr(hbuf, p0) + tid * 16);
        if (tid < 128) s_xsc1[tid] = hbuf_as_cptr(hbuf, p0)[tid];
        __syncthreads();
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll 1
        for (int sbi = 0; sbi < 16; ++sbi) {
            const int2 xq = *reinterpret_cast<const int2*>(&s_xq1[sbi * 256 + lane * 8]);
            const float xs = s_xsc1[sbi * 8 + (lane >> 2)];
            int w0, w1;
            float wsc, wmin;
            dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a0 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
            dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a1 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
        }
        const float v0 = wsum32(a0);
        const float v1 = wsum32(a1);
        if (lane == 0) {
            y[static_cast<size_t>(p0) * ROWS + r0 + 0] = v0;
            y[static_cast<size_t>(p0) * ROWS + r0 + 1] = v1;
        }
        return;
    }

    int ps[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) ps[q] = (q < cnt) ? it_p[it * 4 + q] : 0;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (int st4 = 0; st4 < COLS / KT; ++st4) {
        const int k0 = st4 * KT;
        const int sb0 = st4 * 4;
        // 256 threads load cnt * 64 uint4 chunks (<= 256 total -> 1 load/thread!)
        if (tid < cnt * 64) {
            const int q = tid >> 6, c16 = tid & 63;
            *reinterpret_cast<uint4*>(&s_xq[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(hbuf_aq_cptr(hbuf, ps[q]) + k0 + c16 * 16);
        }
        if (tid < cnt * 32) {
            const int q = tid >> 5, s32 = tid & 31;
            s_xsc[q][s32] = hbuf_as_cptr(hbuf, ps[q])[st4 * 32 + s32];
        }
        __syncthreads();

        #pragma unroll 1
        for (int u = 0; u < 4; ++u) {
            const int sbi = sb0 + u;
            int w00, w01, w10, w11;
            float ws0, wm0, ws1, wm1;
            dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w00, w01, ws0, wm0);
            dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w10, w11, ws1, wm1);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q >= cnt) break;
                const int2 xq = *reinterpret_cast<const int2*>(&s_xq[q][u * 256 + lane * 8]);
                const float xs = s_xsc[q][u * 8 + (lane >> 2)];
                a0[q] += dot8_dp4a<CODE>(w00, w01, ws0, wm0, xq, xs);
                a1[q] += dot8_dp4a<CODE>(w10, w11, ws1, wm1, xq, xs);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q >= cnt) break;
        const float v0 = wsum32(a0[q]);
        const float v1 = wsum32(a1[q]);
        if (lane == 0) {
            y[static_cast<size_t>(ps[q]) * ROWS + r0 + 0] = v0;
            y[static_cast<size_t>(ps[q]) * ROWS + r0 + 1] = v1;
        }
    }
}

// ============================================================================
// 5. Grouped Prefill (T >= 32): Wave32 INT8 WMMA (gfx11/gfx12) & sdot4 (gfx103x)
// ============================================================================
template <int CODE>
constexpr bool is_sub16_code() {
    return CODE == DC_IQ1_M || CODE == DC_IQ2_XS || CODE == DC_IQ2_S ||
           CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16;
}

#if defined(NCX_HAVE_WMMA)
template <int CODE>
__device__ __forceinline__ ncx_ifrag load_iq_ifrag(const uint8_t* sb, int sub16, int hh, float& wsc) {
    float wmin = 0.0f;
#if defined(__GFX12__)
    int w0 = 0, w1 = 0;
    dec8_i8<CODE>(sb, sub16 * 2 + hh, w0, w1, wsc, wmin);
    return ncx_i2{w0, w1};
#else
    (void)hh;
    int w0 = 0, w1 = 0, w2 = 0, w3 = 0;
    float wsc2 = 0.0f;
    dec8_i8<CODE>(sb, sub16 * 2 + 0, w0, w1, wsc, wmin);
    dec8_i8<CODE>(sb, sub16 * 2 + 1, w2, w3, wsc2, wmin);
    return ncx_i4{w0, w1, w2, w3};
#endif
}
#endif

template <int CODE, int NT_M>
__global__ void __launch_bounds__(256) k_expert_iq_w1_wmma_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, int K10, float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768, GM = 16 * NT_M;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * COLS];
    __shared__ float xsc[GM * (COLS / 128)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;

    if (warp < COLS / 128) {
        const int col0 = warp * 128 + lane * 4;
        #pragma unroll 1
        for (int q = 0; q < GM; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            float sc = 0.f;
            uint32_t wh = 0u, wl = 0u;
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + col0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                sm86q::quant128<false>(v, sc, wh, wl);
            }
            *reinterpret_cast<uint32_t*>(xs + q * COLS + ncx_swz_u32_off(q, col0)) = wh;
            if (lane == 0) xsc[q * 6 + warp] = sc;
        }
    }
    __syncthreads();

    const int r0 = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int row = r0 + n;
    const uint8_t* rowp = d.base + static_cast<size_t>(row) * static_cast<size_t>(3 * SBB);
    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int sbi = 0; sbi < 3; ++sbi) {
        const uint8_t* sb = rowp + static_cast<size_t>(sbi * SBB);
        if constexpr (is_sub16_code<CODE>()) {
            #pragma unroll 1
            for (int sub16 = 0; sub16 < 16; ++sub16) {
                const int k_off = sbi * 256 + sub16 * 16;
                float wsc = 0.0f;
                const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__GFX12__)
                __builtin_amdgcn_s_setprio(1);
#endif
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                    itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                }
#if defined(__GFX12__)
                __builtin_amdgcn_s_setprio(0);
#endif
                const int ch = k_off >> 7;
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = mi * 16 + ncx_tok(i, hh);
                        facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 6 + ch], facc[mi][i]);
                    }
            }
        } else {
            #pragma unroll 1
            for (int ib = 0; ib < 8; ++ib) {
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                float wsc = 0.0f;
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int sub16 = ib * 2 + t;
                    const int k_off = sbi * 256 + sub16 * 16;
                    const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(1);
#endif
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(0);
#endif
                }
                const int ch = (sbi * 256 + ib * 32) >> 7;
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = mi * 16 + ncx_tok(i, hh);
                        facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 6 + ch], facc[mi][i]);
                    }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) h[static_cast<size_t>(order[s0 + m]) * ROWS + row] = facc[mi][i];
        }
#endif
}

template <int CODE, int NT_M>
__global__ void __launch_bounds__(256) k_expert_iq_w2_wmma_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 16 * NT_M;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * KT];
    __shared__ float xsc[GM * (KT / 128)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int row = r0 + n;
    const uint8_t* rowp = base + static_cast<size_t>(row) * static_cast<size_t>(16 * SBB);

    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        __syncthreads();
        for (int idx = tid; idx < GM * (KT / 16); idx += 256) {
            const int q = idx >> 5, c16 = idx & 31;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (q < cnt) v = *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + kt * KT + c16 * 16);
#if defined(__GFX12__)
            const int c8_0 = c16 * 2, c8_1 = c16 * 2 + 1;
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_0 ^ (q & 15)) << 3)) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_1 ^ (q & 15)) << 3)) = make_uint2(v.z, v.w);
#else
            *reinterpret_cast<uint4*>(xs + q * KT + ((c16 ^ (q & 7)) << 4)) = v;
#endif
        }
        for (int idx = tid; idx < GM * 4; idx += 256) {
            const int q = idx >> 2, c4 = idx & 3;
            xsc[q * 4 + c4] = (q < cnt) ? asc[static_cast<size_t>(order[s0 + q]) * 32 + kt * 4 + c4] : 0.f;
        }
        __syncthreads();

        #pragma unroll 1
        for (int sl = 0; sl < 2; ++sl) {
            const int sbi = kt * 2 + sl;
            const uint8_t* sb = rowp + static_cast<size_t>(sbi * SBB);
            if constexpr (is_sub16_code<CODE>()) {
                #pragma unroll 1
                for (int sub16 = 0; sub16 < 16; ++sub16) {
                    const int lk_off = sl * 256 + sub16 * 16;
                    float wsc = 0.0f;
                    const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
                    ncx_i8 itile[NT_M];
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(1);
#endif
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk_off, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(0);
#endif
                    const int c4 = lk_off >> 7;
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int q = mi * 16 + ncx_tok(i, hh);
                            facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 4 + c4], facc[mi][i]);
                        }
                }
            } else {
                #pragma unroll 1
                for (int ib = 0; ib < 8; ++ib) {
                    ncx_i8 itile[NT_M];
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                    float wsc = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int sub16 = ib * 2 + t;
                        const int lk_off = sl * 256 + sub16 * 16;
                        const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
#if defined(__GFX12__)
                        __builtin_amdgcn_s_setprio(1);
#endif
                        #pragma unroll
                        for (int mi = 0; mi < NT_M; ++mi) {
                            const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk_off, hh);
                            itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                        }
#if defined(__GFX12__)
                        __builtin_amdgcn_s_setprio(0);
#endif
                    }
                    const int c4 = (sl * 256 + ib * 32) >> 7;
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int q = mi * 16 + ncx_tok(i, hh);
                            facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * 4 + c4], facc[mi][i]);
                        }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) y[static_cast<size_t>(order[s0 + m]) * ROWS + row] = facc[mi][i];
        }
#endif
}

// RDNA2 (gfx1030/1031/1032) Zero-Spill Wave32 sdot4 16-Token Fused 128-Row Grouped Prefill for IQ* / R4
template <int CODE>
__global__ void __launch_bounds__(256, 2) k_expert_iq_w1_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ zq, const float* __restrict__ zsc, int K10, float clamp_scale,
    int8_t* __restrict__ aq, float* __restrict__ asc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int COLS = 768, GM = 16, RW = 2;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][COLS];
    __shared__ float xsc[GM][24];
    alignas(16) __shared__ float hs[GM][128];
    __shared__ int s_ord[GM];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (tid < cnt) s_ord[tid] = order[s0 + tid];
    __syncthreads();

    for (int q = warp; q < cnt; q += 8) {
        const int tok = s_ord[q] / K10;
        const int8_t* zp = zq + static_cast<size_t>(tok) * 768u;
        const float* sp = zsc + static_cast<size_t>(tok) * 24u;
        *reinterpret_cast<uint4*>(&xs[q][lane * 16]) = *reinterpret_cast<const uint4*>(zp + lane * 16);
        if (lane < 16) {
            *reinterpret_cast<uint4*>(&xs[q][(32 + lane) * 16]) = *reinterpret_cast<const uint4*>(zp + (32 + lane) * 16);
        }
        if (lane < 24) xsc[q][lane] = sp[lane];
    }
    __syncthreads();

    const int chunk = static_cast<int>(blockIdx.x);
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const int r0 = chunk * 128 + warp * 16 + g * RW;
        float acc[RW][GM];
        #pragma unroll
        for (int j = 0; j < RW; ++j)
            #pragma unroll
            for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

        #pragma unroll 1
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w0[RW], w1[RW];
            float ws[RW], wm[RW];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                const uint8_t* sb = d.base + (static_cast<size_t>(r0 + j) * 3u + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<CODE>(sb, lane, w0[j], w1[j], ws[j], wm[j]);
            }
            const int sc_idx = sbi * 8 + (lane >> 2);
            #pragma unroll
            for (int q = 0; q < GM; ++q) {
                if (q >= cnt) break;
                const int2 xq = *reinterpret_cast<const int2*>(&xs[q][sbi * 256 + lane * 8]);
                const float xl = xsc[q][sc_idx];
                #pragma unroll
                for (int j = 0; j < RW; ++j) acc[j][q] += dot8_dp4a<CODE>(w0[j], w1[j], ws[j], wm[j], xq, xl);
            }
        }

        #pragma unroll
        for (int j = 0; j < RW; ++j) {
            #pragma unroll
            for (int q = 0; q < GM; ++q) {
                if (q >= cnt) break;
                const float v = wsum32(acc[j][q]);
                if (lane == 0) hs[q][warp * 16 + g * RW + j] = v;
            }
        }
    }
    __syncthreads();

    for (int q = warp; q < cnt; q += 8) {
        const int p = s_ord[q];
        const float4 hv = *reinterpret_cast<const float4*>(&hs[q][lane * 4]);
        float v[4] = {
            act_relu2(hv.x, clamp_scale),
            act_relu2(hv.y, clamp_scale),
            act_relu2(hv.z, clamp_scale),
            act_relu2(hv.w, clamp_scale)
        };
        float sc;
        uint32_t wh, wl;
        sm86q::quant128<false>(v, sc, wh, wl);
        *reinterpret_cast<uint32_t*>(aq + static_cast<size_t>(p) * 4096u + static_cast<size_t>(chunk) * 128u + lane * 4) = wh;
        if (lane == 0) asc[static_cast<size_t>(p) * 32u + static_cast<size_t>(chunk)] = sc;
    }
#endif
}

template <int CODE>
__global__ void __launch_bounds__(256, 2) k_expert_iq_w2_r2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768, COLS = 4096, KT = 1024, GM = 16, RW = 2;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][KT];
    __shared__ float xsc[GM][8];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * (8 * RW) + warp * RW;

    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        for (int idx = tid; idx < cnt * 64; idx += 256) {
            const int q = idx >> 6, c16 = idx & 63;
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + kt * KT + c16 * 16);
        }
        if (tid < cnt * 8) {
            const int q = tid >> 3, c8 = tid & 7;
            xsc[q][c8] = asc[static_cast<size_t>(order[s0 + q]) * 32 + kt * 8 + c8];
        }
        __syncthreads();

        #pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
            int w0[RW], w1[RW];
            float ws[RW], wm[RW];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                const uint8_t* sb = base + (static_cast<size_t>(r0 + j) * 16u + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<CODE>(sb, lane, w0[j], w1[j], ws[j], wm[j]);
            }
            const int c8 = sl * 2 + (lane >> 4);
            #pragma unroll
            for (int q = 0; q < GM; ++q) {
                if (q >= cnt) break;
                const int2 xq = *reinterpret_cast<const int2*>(&xs[q][sl * 256 + lane * 8]);
                const float xl = xsc[q][c8];
                #pragma unroll
                for (int j = 0; j < RW; ++j) acc[j][q] += dot8_dp4a<CODE>(w0[j], w1[j], ws[j], wm[j], xq, xl);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll
        for (int q = 0; q < GM; ++q) {
            if (q >= cnt) break;
            const float v = wsum32(acc[j][q]);
            if (lane == 0) y[static_cast<size_t>(order[s0 + q]) * ROWS + r0 + j] = v;
        }
    }
#endif
}

#include "ncx_hip_colw2.cuh"

// ============================================================================
// 6. Host Dispatchers (per-layer compile-time code dispatch -> 0 runtime switch in kernels!)
// ============================================================================
static thread_local int g_iq_layer_c1 = 0;
static thread_local int g_iq_layer_c2 = 0;
static thread_local const uint8_t* const* g_iq_layer_colw2 = nullptr;

inline void set_layer_codes(int c1, int c2, const uint8_t* const* colw2_ptrs = nullptr) {
    g_iq_layer_c1 = c1;
    g_iq_layer_c2 = c2;
    g_iq_layer_colw2 = colw2_ptrs;
}

template <int CODE>
inline void launch_w1_one_preq(const ExpDesc* tab, const int* ids, const int* pl, int np, const int8_t* zq, const float* zsc, int K10, float cs, float* hbuf, cudaStream_t st) {
    k_expert_iq_w1_hip_preq<CODE><<<dim3(4096 / 256, np), 256, 0, st>>>(tab, ids, pl, zq, zsc, K10, cs, hbuf);
}

