// gr: Q8_0 sm70 v2 split kernels and the carveout configuration (CUDA only)

#pragma once

#if !defined(__HIPCC__)
static_assert(((D / 32) * Q8B) % 4 == 0 && ((Q8_KC / 32) * Q8B) % 4 == 0 && ((LR / 32) * Q8B) % 4 == 0,
              "q8 row/chunk 4B alignment");

// Coalesced warp-wide load of nblocks (2 or 4) Q8_0 blocks via 32-bit __ldg + __shfl_sync (nblocks*34B).
__device__ __forceinline__ void q8_load4blocks_warp(const uint8_t* base, int lane, int nblocks,
                                                    uint32_t& q_out, float& d_out) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(base);
    const int nwords = (nblocks * Q8B) >> 2;  // nblocks=4 -> 34 words, nblocks=2 -> 17 words
    const uint32_t w_lo = (lane < nwords) ? __ldg(p32 + lane) : 0u;
    const uint32_t w_hi = (lane + 32 < nwords) ? __ldg(p32 + 32 + lane) : 0u;
    const int bl = lane >> 3, sub = lane & 7;
    const int dw_idx = (bl * 17) >> 1;
    const uint32_t dw = __shfl_sync(0xffffffffu, w_lo, dw_idx);
    const int w0_idx = ((bl * 17 + 1) >> 1) + sub;
    const uint32_t a = __shfl_sync(0xffffffffu, w_lo, w0_idx & 31);
    const uint32_t ah = __shfl_sync(0xffffffffu, w_hi, w0_idx & 31);
    const uint32_t b = __shfl_sync(0xffffffffu, w_lo, (w0_idx + 1) & 31);
    if (bl < nblocks) {
        d_out = q8_half((dw >> ((bl & 1) << 4)) & 0xffffu);
        if ((bl & 1) == 0) {
            q_out = __funnelshift_r(a, b, 16);
        } else {
            q_out = (w0_idx < 32) ? a : ah;
        }
    } else {
        d_out = 0.0f;
        q_out = 0u;
    }
}

template <int T, int RPW = Q8_RPW>
__global__ void __launch_bounds__(THREADS, (T <= 4) ? 4 : 3) gr_down_q8_sm70_v2_kernel(GrMulti m, float* __restrict__ part,
                                                                                          float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    static_assert(Q8_KC / 4 <= THREADS, "single-pass staging");
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
#if STRATA_GR_FAST_SSP_LOCKED
            ssp[k] += gr_ssp4_locked(r);
#else
            ssp[k] += gr_ssp4_released(r);
#endif
            *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        uint32_t qs[Q8_SPB];
        float dqs[Q8_SPB];
        if (!inj_bf16) {
            const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                q8_load4blocks_warp(row + (size_t) (4 * s) * Q8B, lane, 4, qs[s], dqs[s]);
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(qs[s], dqs[s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

template <int T, int UCOLS>
__global__ void __launch_bounds__(THREADS, (T <= 4) ? 4 : 3) gr_up_q8_split_v2_kernel(GrMulti m) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW_U = HC * UCOLS / WARPS;
    static_assert((HC * UCOLS) % WARPS == 0 && RPW_U >= 1 && (LR % 4) == 0 && (LR / 4) <= THREADS && (T * UCOLS) <= THREADS,
                  "up_split_v2 geometry");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UCOLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UCOLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        rsS[k][c] = m.a[k].rs[c];
    }
    if (t < LR / 4) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            *reinterpret_cast<float4*>(&lo[k][4 * t]) = *reinterpret_cast<const float4*>(m.a[k].lo + 4 * t);
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int qq = 0; qq < RPW_U; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UCOLS, dd = r - c * UCOLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        uint32_t qs[Q8_UPS];
        float dqs[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int rem = (LR / 32) - 4 * s;
            const int nb = rem >= 4 ? 4 : rem;
            if (nb >= 2 && (nb & 1) == 0) {
                q8_load4blocks_warp(row + (size_t) (4 * s) * Q8B, lane, nb, qs[s], dqs[s]);
            } else {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    dqs[s] = q8_half(q8_ld16(blk));
                    qs[s] = q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16;
                } else {
                    dqs[s] = 0.0f;
                    qs[s] = 0u;
                }
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const float4 w = q8_four(qs[s], dqs[s]);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) g[tk][c][dd] = sigmoidf_(mine);
    }
    __syncthreads();
    if (t < T * UCOLS) {
        const int k = t / UCOLS, col = t - k * UCOLS;
        const FusedGrArgs& a = m.a[k];
        const bool apply = a.apply;
        const float bo = apply ? a.bo_prev[d0 + col] : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int i = c * N + d0 + col;
            float rv = a.R[i];
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;
            }
            const float x = __fmul_rn(__fmul_rn(rv, a.w_norm[i]), rsS[k][c]);
            sum = __fadd_rn(sum, __fmul_rn(x, g[k][c][col]));
        }
        a.mixed[d0 + col] = sum / (float) HC;
    }
    if constexpr (UCOLS == UPM_COLS) {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);
    }
}

template <int T> void configure_q8_sm70_carveout_t() {
    (void) cudaFuncSetAttribute(gr_down_q8_sm70_kernel<T, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_down_q8_sm70_v2_kernel<T, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_v2_kernel<T, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaFuncSetAttribute(gr_up_q8_split_kernel<T, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}
void configure_q8_sm70_carveout() {
    configure_q8_sm70_carveout_t<1>();
    configure_q8_sm70_carveout_t<2>();
    configure_q8_sm70_carveout_t<3>();
    configure_q8_sm70_carveout_t<4>();
    configure_q8_sm70_carveout_t<5>();
    configure_q8_sm70_carveout_t<6>();
    configure_q8_sm70_carveout_t<7>();
    configure_q8_sm70_carveout_t<8>();
    (void) cudaGetLastError();
}
#endif

