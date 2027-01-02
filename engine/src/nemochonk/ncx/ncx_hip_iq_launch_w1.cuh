// ncx: ncx_hip_iq_launch_w1.cuh - launch_w1_one

#pragma once

template <int CODE>
inline void launch_w1_one(const ExpDesc* tab, const int* ids, const int* pl, int np, const __nv_bfloat16* z, int K10, float cs, float* hbuf, cudaStream_t st) {
    k_expert_iq_w1_hip<CODE><<<dim3(4096 / 128, np), 256, 0, st>>>(tab, ids, pl, z, K10, cs, hbuf);
}

template <int CODE>
inline void launch_w2_one(const ExpDesc* tab, const int* ids, const int* pl, int np, const float* hbuf, float* y, cudaStream_t st) {
    k_expert_iq_w2_hip<CODE><<<dim3(768 / 16, np), 256, 0, st>>>(tab, ids, pl, hbuf, y);
}

template <int CODE>
inline void launch_w1_dedup_one(const ExpDesc* tab, int np, const __nv_bfloat16* z, int K10, float cs, float* hbuf, cudaStream_t st) {
    hipdedup::VerifyScratch* vs = hipdedup::current_scratch();
    if (!vs) return;
    k_expert_iq_w1_dedup_hip<CODE><<<dim3(4096 / 128, np), 256, 0, st>>>(
        tab, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it, z, K10, cs, hbuf);
}

template <int CODE>
inline void launch_w2_dedup_one(const ExpDesc* tab, int np, const float* hbuf, float* y, cudaStream_t st) {
    hipdedup::VerifyScratch* vs = hipdedup::current_scratch();
    if (!vs) return;
    k_expert_iq_w2_dedup_hip<CODE><<<dim3(768 / 16, np), 256, 0, st>>>(
        tab, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it, hbuf, y);
}

template <int CODE>
inline void launch_w1_wmma_bkt(const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
                               int stride, const int* ng, int np, const __nv_bfloat16* z, int K10, float* h, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = np / 17 + 1;
    k_expert_iq_w1_wmma_hip<CODE, 1><<<dim3(4096 / 128, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, z, K10, h);
    if (np > 16) k_expert_iq_w1_wmma_hip<CODE, 2><<<dim3(4096 / 128, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, z, K10, h);
}

template <int CODE>
inline void launch_w2_wmma_bkt(const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
                               int stride, const int* ng, int np, const int8_t* aq, const float* as, float* y, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = np / 17 + 1;
    k_expert_iq_w2_wmma_hip<CODE, 1><<<dim3(768 / 128, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, aq, as, y);
    if (np > 16) k_expert_iq_w2_wmma_hip<CODE, 2><<<dim3(768 / 128, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, aq, as, y);
}

// 2-bucket grouper for IQ* WMMA grouped prefill: bucket 0 (1..16 pairs -> NT_M=1), bucket 1 (>16 pairs split into chunks of 32 -> NT_M=2).
__global__ void k_group_pairs_iq_bkt2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np,
    int* __restrict__ order, int* __restrict__ wl_e, int* __restrict__ wl_s, int* __restrict__ wl_c,
    int stride, int* __restrict__ ng2) {
    __shared__ int cnt[512], start[512], fill[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[pl ? pl[i] : i];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, n0 = 0, n1 = 0;
        for (int e = 0; e < 512; ++e) {
            const int c = cnt[e];
            start[e] = s;
            int off = s, rem = c;
            while (rem > 16) {
                const int take = min(32, rem);
                const int idx = stride + n1++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = take;
                off += take; rem -= take;
            }
            if (rem > 0) {
                const int idx = n0++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = rem;
            }
            s += c;
        }
        ng2[0] = n0;
        ng2[1] = n1;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
}

#define NCX_HIPIQ_SWITCH_ALL(CODE_VAR, FN, ...)           \
    switch (CODE_VAR) {                                   \
        case DC_IQ1_S:     FN<DC_IQ1_S>(__VA_ARGS__);     break; \
        case DC_IQ1_M:     FN<DC_IQ1_M>(__VA_ARGS__);     break; \
        case DC_IQ2_XXS:   FN<DC_IQ2_XXS>(__VA_ARGS__);   break; \
        case DC_IQ2_XS:    FN<DC_IQ2_XS>(__VA_ARGS__);    break; \
        case DC_IQ2_S:     FN<DC_IQ2_S>(__VA_ARGS__);     break; \
        case DC_IQ3_XXS:   FN<DC_IQ3_XXS>(__VA_ARGS__);   break; \
        case DC_IQ3_S:     FN<DC_IQ3_S>(__VA_ARGS__);     break; \
        case DC_IQ4_XS:    FN<DC_IQ4_XS>(__VA_ARGS__);    break; \
        case DC_Q4_K:      FN<DC_Q4_K>(__VA_ARGS__);      break; \
        case DC_Q8_0:      FN<DC_Q8_0>(__VA_ARGS__);      break; \
        case DC_R4_IQ3S:   FN<DC_R4_IQ3S>(__VA_ARGS__);   break; \
        case DC_R4_IQ3XXS: FN<DC_R4_IQ3XXS>(__VA_ARGS__); break; \
        case DC_R4_IQ2_32: FN<DC_R4_IQ2_32>(__VA_ARGS__); break; \
        case DC_R4_IQ2_16: FN<DC_R4_IQ2_16>(__VA_ARGS__); break; \
        case DC_R4_IQ1_16: FN<DC_R4_IQ1_16>(__VA_ARGS__); break; \
        case DC_R4_IQ1_32: FN<DC_R4_IQ1_32>(__VA_ARGS__); break; \
        default: return false;                            \
    }

#define NCX_HIPIQ_SWITCH_NOWMMA_Q4K(CODE_VAR, FN, ...)    \
    switch (CODE_VAR) {                                   \
        case DC_IQ1_S:     FN<DC_IQ1_S>(__VA_ARGS__);     break; \
        case DC_IQ1_M:     FN<DC_IQ1_M>(__VA_ARGS__);     break; \
        case DC_IQ2_XXS:   FN<DC_IQ2_XXS>(__VA_ARGS__);   break; \
        case DC_IQ2_XS:    FN<DC_IQ2_XS>(__VA_ARGS__);    break; \
        case DC_IQ2_S:     FN<DC_IQ2_S>(__VA_ARGS__);     break; \
        case DC_IQ3_XXS:   FN<DC_IQ3_XXS>(__VA_ARGS__);   break; \
        case DC_IQ3_S:     FN<DC_IQ3_S>(__VA_ARGS__);     break; \
        case DC_IQ4_XS:    FN<DC_IQ4_XS>(__VA_ARGS__);    break; \
        case DC_Q8_0:      FN<DC_Q8_0>(__VA_ARGS__);      break; \
        case DC_R4_IQ3S:   FN<DC_R4_IQ3S>(__VA_ARGS__);   break; \
        case DC_R4_IQ3XXS: FN<DC_R4_IQ3XXS>(__VA_ARGS__); break; \
        case DC_R4_IQ2_32: FN<DC_R4_IQ2_32>(__VA_ARGS__); break; \
        case DC_R4_IQ2_16: FN<DC_R4_IQ2_16>(__VA_ARGS__); break; \
        case DC_R4_IQ1_16: FN<DC_R4_IQ1_16>(__VA_ARGS__); break; \
        case DC_R4_IQ1_32: FN<DC_R4_IQ1_32>(__VA_ARGS__); break; \
        default: return false;                            \
    }

template <int CODE>
inline void launch_w1_r2_one(const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c,
                             const int* ng, int need2, const int8_t* zq, const float* zsc, int K10, float clamp_scale,
                             int8_t* aq, float* asc, cudaStream_t st) {
    k_expert_iq_w1_r2_hip<CODE><<<dim3(4096 / 128, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, zq, zsc, K10, clamp_scale, aq, asc);
}

template <int CODE>
inline void launch_w2_r2_one(const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c,
                             const int* ng, int need2, const int8_t* aq, const float* as, float* y, cudaStream_t st) {
    k_expert_iq_w2_r2_hip<CODE><<<dim3(768 / 16, need2), 256, 0, st>>>(tab, order, wl_e, wl_s, wl_c, ng, aq, as, y);
}

// #11918: RDNA2 (gfx103x) 2D 64x64 double-buffered sdot4 grouped MoE prefill (rebased onto v0.2.47 fused W1+act+quant128).
template <int CODE>
constexpr bool iq_has_half_scale_32() {
    return CODE == DC_IQ1_M || CODE == DC_IQ2_XS || CODE == DC_IQ2_S || CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16;
}

template <int CODE, bool COMPACT = false>
__global__ void __launch_bounds__(256, 2) k_expert_iq_w1_2d_sdot4_r2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ zq, const float* __restrict__ zsc, int K10, float clamp_scale,
    int8_t* __restrict__ aq, float* __restrict__ asc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int SBB = sb_bytes_const(CODE);
    constexpr bool HALF_SC = iq_has_half_scale_32<CODE>();
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;

    __shared__ int s_ord[64];
    __shared__ int s_tok[64];
    __shared__ int32_t sa[2][8][68];
    __shared__ int32_t sw[2][8][68];
    __shared__ float s_asc[2][64];
    __shared__ float s_wsc[2][HALF_SC ? 2 : 1][64];
    alignas(16) __shared__ float hs[64][128];

    const int tid = threadIdx.x;
    const int tm = tid & 15;   // 4 tokens: tm*4 .. tm*4+3
    const int tn = tid >> 4;   // 4 rows:   tn*4 .. tn*4+3
    const int rm = tid >> 2;   // 0..63
    const int rl = tid & 3;    // 0..3 (8 elements per thread)

    if (tid < cnt) {
        const int p = order[s0 + tid];
        s_ord[tid] = p;
        s_tok[tid] = p / K10;
    }
    __syncthreads();

    const int chunk = static_cast<int>(blockIdx.x);
    const int base_row = chunk * 128;

    #pragma unroll 1
    for (int npass = 0; npass < 2; ++npass) {
        const int r_tile = base_row + npass * 64;
        float acc[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

        auto load_tile = [&](int k32, int2& xq_out, float& asc_out, int& w0_out, int& w1_out, float& ws_out) {
            const int sbi = k32 >> 3;
            const int ib = k32 & 7;
            if (rm < cnt) {
                const int tok = s_tok[rm];
                xq_out = *reinterpret_cast<const int2*>(zq + static_cast<size_t>(tok) * 768u + k32 * 32 + rl * 8);
                if (rl == 0) asc_out = zsc[static_cast<size_t>(tok) * 24u + k32];
            } else {
                xq_out = make_int2(0, 0);
                if (rl == 0) asc_out = 0.0f;
            }
            const uint8_t* sb = d.base + (static_cast<size_t>(r_tile + rm) * 3u + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
            float wm;
            dec8_i8<CODE>(sb, ib * 4 + rl, w0_out, w1_out, ws_out, wm);
        };
        auto store_tile = [&](int buf, const int2& xq_in, float asc_in, int w0_in, int w1_in, float ws_in) {
            sa[buf][rl * 2 + 0][rm] = xq_in.x;
            sa[buf][rl * 2 + 1][rm] = xq_in.y;
            if (rl == 0) s_asc[buf][rm] = asc_in;
            sw[buf][rl * 2 + 0][rm] = w0_in;
            sw[buf][rl * 2 + 1][rm] = w1_in;
            if constexpr (HALF_SC) {
                if (rl == 0) s_wsc[buf][0][rm] = ws_in;
                if (rl == 2) s_wsc[buf][1][rm] = ws_in;
            } else {
                if (rl == 0) s_wsc[buf][0][rm] = ws_in;
            }
        };

        int2 nxq; float nasc = 0.0f, nws = 0.0f; int nw0 = 0, nw1 = 0;
        load_tile(0, nxq, nasc, nw0, nw1, nws);
        store_tile(0, nxq, nasc, nw0, nw1, nws);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int k32 = 0; k32 < 24; ++k32) {
            const int next_buf = buf ^ 1;
            if (k32 + 1 < 24) load_tile(k32 + 1, nxq, nasc, nw0, nw1, nws);

            float asc_r[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) asc_r[i] = s_asc[buf][tm * 4 + i];

            if constexpr (HALF_SC) {
                #pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    int32_t iacc[4][4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) iacc[i][j] = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int kk = hh * 4 + k;
                        int a[4], b[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) a[i] = sa[buf][kk][tm * 4 + i];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) b[j] = sw[buf][kk][tn * 4 + j];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) iacc[i][j] = __dp4a(a[i], b[j], iacc[i][j]);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float ws = s_wsc[buf][hh][tn * 4 + j];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) acc[i][j] = fmaf(asc_r[i] * ws, static_cast<float>(iacc[i][j]), acc[i][j]);
                    }
                }
            } else {
                int32_t iacc[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) iacc[i][j] = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int a[4], b[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = sa[buf][k][tm * 4 + i];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) b[j] = sw[buf][k][tn * 4 + j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) iacc[i][j] = __dp4a(a[i], b[j], iacc[i][j]);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float ws = s_wsc[buf][0][tn * 4 + j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[i][j] = fmaf(asc_r[i] * ws, static_cast<float>(iacc[i][j]), acc[i][j]);
                }
            }
            if (k32 + 1 < 24) {
                store_tile(next_buf, nxq, nasc, nw0, nw1, nws);
                __syncthreads();
                buf = next_buf;
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = tm * 4 + i;
            if (m < cnt) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    hs[m][npass * 64 + tn * 4 + j] = act_relu2(acc[i][j], clamp_scale);
                }
            }
        }
        __syncthreads();
    }

    const int warp = tid >> 5, lane = tid & 31;
    for (int q = warp; q < cnt; q += 8) {
        const int p = COMPACT ? (s0 + q) : s_ord[q];
        const float4 hv = *reinterpret_cast<const float4*>(&hs[q][lane * 4]);
        float v[4] = {hv.x, hv.y, hv.z, hv.w};
        float sc;
        uint32_t wh, wl;
        sm86q::quant128<false>(v, sc, wh, wl);
        *reinterpret_cast<uint32_t*>(aq + static_cast<size_t>(p) * 4096u + static_cast<size_t>(chunk) * 128u + lane * 4) = wh;
        if (lane == 0) asc[static_cast<size_t>(p) * 32u + static_cast<size_t>(chunk)] = sc;
    }
#endif
}

template <int CODE, bool COMPACT = false>
__global__ void __launch_bounds__(256, 2) k_expert_iq_w2_2d_sdot4_r2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768;
    constexpr int SBB = sb_bytes_const(CODE);
    constexpr bool HALF_SC = iq_has_half_scale_32<CODE>();
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;

    __shared__ int s_p[64];
    __shared__ int32_t sa[2][8][68];
    __shared__ int32_t sw[2][8][68];
    __shared__ float s_asc[2][64];
    __shared__ float s_wsc[2][HALF_SC ? 2 : 1][64];

    const int tid = threadIdx.x;
    const int tm = tid & 15;
    const int tn = tid >> 4;
    const int rm = tid >> 2;
    const int rl = tid & 3;
    const int r_tile = static_cast<int>(blockIdx.x) * 64;

    if (tid < cnt) s_p[tid] = COMPACT ? (s0 + tid) : order[s0 + tid];
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    auto load_tile = [&](int k32, int2& xq_out, float& asc_out, int& w0_out, int& w1_out, float& ws_out) {
        const int sbi = k32 >> 3;
        const int ib = k32 & 7;
        if (rm < cnt) {
            const int p_src = s_p[rm];
            xq_out = *reinterpret_cast<const int2*>(aq + static_cast<size_t>(p_src) * 4096u + k32 * 32 + rl * 8);
            if (rl == 0) asc_out = asc[static_cast<size_t>(p_src) * 32u + (k32 >> 2)];
        } else {
            xq_out = make_int2(0, 0);
            if (rl == 0) asc_out = 0.0f;
        }
        const uint8_t* sb = base + (static_cast<size_t>(r_tile + rm) * 16u + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
        float wm;
        dec8_i8<CODE>(sb, ib * 4 + rl, w0_out, w1_out, ws_out, wm);
    };
    auto store_tile = [&](int buf, const int2& xq_in, float asc_in, int w0_in, int w1_in, float ws_in) {
        sa[buf][rl * 2 + 0][rm] = xq_in.x;
        sa[buf][rl * 2 + 1][rm] = xq_in.y;
        if (rl == 0) s_asc[buf][rm] = asc_in;
        sw[buf][rl * 2 + 0][rm] = w0_in;
        sw[buf][rl * 2 + 1][rm] = w1_in;
        if constexpr (HALF_SC) {
            if (rl == 0) s_wsc[buf][0][rm] = ws_in;
            if (rl == 2) s_wsc[buf][1][rm] = ws_in;
        } else {
            if (rl == 0) s_wsc[buf][0][rm] = ws_in;
        }
    };

    int2 nxq; float nasc = 0.0f, nws = 0.0f; int nw0 = 0, nw1 = 0;
    load_tile(0, nxq, nasc, nw0, nw1, nws);
    store_tile(0, nxq, nasc, nw0, nw1, nws);
    __syncthreads();

    int buf = 0;
    #pragma unroll 1
    for (int k32 = 0; k32 < 128; ++k32) {
        const int next_buf = buf ^ 1;
        if (k32 + 1 < 128) load_tile(k32 + 1, nxq, nasc, nw0, nw1, nws);

        float asc_r[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) asc_r[i] = s_asc[buf][tm * 4 + i];

        if constexpr (HALF_SC) {
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                int32_t iacc[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) iacc[i][j] = 0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int kk = hh * 4 + k;
                    int a[4], b[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) a[i] = sa[buf][kk][tm * 4 + i];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) b[j] = sw[buf][kk][tn * 4 + j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) iacc[i][j] = __dp4a(a[i], b[j], iacc[i][j]);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float ws = s_wsc[buf][hh][tn * 4 + j];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[i][j] = fmaf(asc_r[i] * ws, static_cast<float>(iacc[i][j]), acc[i][j]);
                }
            }
        } else {
            int32_t iacc[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) iacc[i][j] = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int a[4], b[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = sa[buf][k][tm * 4 + i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) b[j] = sw[buf][k][tn * 4 + j];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) iacc[i][j] = __dp4a(a[i], b[j], iacc[i][j]);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float ws = s_wsc[buf][0][tn * 4 + j];
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i][j] = fmaf(asc_r[i] * ws, static_cast<float>(iacc[i][j]), acc[i][j]);
            }
        }
        if (k32 + 1 < 128) {
            store_tile(next_buf, nxq, nasc, nw0, nw1, nws);
            __syncthreads();
            buf = next_buf;
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = tm * 4 + i;
        if (m < cnt) {
            const int p_dst = s_p[m];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[static_cast<size_t>(p_dst) * ROWS + r_tile + tn * 4 + j] = acc[i][j];
            }
        }
    }
#endif
}

template <bool COMPACT>
__global__ void k_group_pairs_r2_bkt2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np,
    int* __restrict__ order, int* __restrict__ p2c,
    int* __restrict__ wl_e, int* __restrict__ wl_s, int* __restrict__ wl_c, int stride, int* __restrict__ ng2) {
    __shared__ int cnt[512], start[512], fill[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    if constexpr (COMPACT) {
        for (int i = tid; i < np; i += blockDim.x) p2c[i] = -1;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[pl ? pl[i] : i];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, n0 = 0, n1 = 0;
        for (int e = 0; e < 512; ++e) {
            const int c = cnt[e];
            start[e] = s;
            int off = s, rem = c;
            while (rem > 8) {
                const int take = min(64, rem);
                const int idx = stride + n1++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = take;
                off += take; rem -= take;
            }
            if (rem > 0) {
                const int idx = n0++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = rem;
            }
            s += c;
        }
        ng2[0] = n0;
        ng2[1] = n1;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) {
            const int dst = start[e] + atomicAdd(&fill[e], 1);
            order[dst] = p;
            if constexpr (COMPACT) p2c[p] = dst;
        }
    }
}

template <int CODE>
inline void launch_w1_r2_bkt(const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
                             int stride, const int* ng, int np, const int8_t* zq, const float* zsc, int K10, float clamp_scale,
                             int8_t* aq, float* asc, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = np / 9 + 1;
    k_expert_iq_w1_r2_hip<CODE><<<dim3(4096 / 128, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, zq, zsc, K10, clamp_scale, aq, asc);
    if (np > 8) k_expert_iq_w1_2d_sdot4_r2<CODE, false><<<dim3(4096 / 128, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, zq, zsc, K10, clamp_scale, aq, asc);
}

template <int CODE>
inline void launch_w2_r2_bkt(const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
                             int stride, const int* ng, int np, const int8_t* aq, const float* as, float* y, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = np / 9 + 1;
    k_expert_iq_w2_r2_hip<CODE><<<dim3(768 / 16, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, aq, as, y);
    if (np > 8) k_expert_iq_w2_2d_sdot4_r2<CODE, false><<<dim3(768 / 64, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, aq, as, y);
}

#include "ncx_hip_iq_wmma_gfx12.cuh"

struct IqGrpBuf {
    int* order = nullptr;
    int* wl = nullptr;
    int* ng = nullptr;
    int cap1 = 0;
    int cap2 = 0;
};
static IqGrpBuf g_iq_grps[16];
inline IqGrpBuf& cur_iq_grp() {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    return g_iq_grps[dev & 15];
}

