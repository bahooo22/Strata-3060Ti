// ncx: ncx_hip_iq_gemv_iq_fast3k.cuh - k_gemv_iq_hip_fast3k

#pragma once

template <int CODE, int MT, int RW, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_fast3k(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq_g, const float* __restrict__ xsc_g,
    int M, int N, int K, OutT* __restrict__ y, int ld_y, int y_off) {
    constexpr int SBB = sb_bytes_const(CODE);
    alignas(16) __shared__ int8_t s_xq[MT][3072];
    __shared__ float s_xsc[MT][96];
    __shared__ IqLdsLut<CODE> s_lut;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_blks = (N + 8 * RW - 1) / (8 * RW);
    const int nsb = K >> 8;
    const int n16 = K >> 4;
    const int nsc = nsb * 8;

    s_lut.load(tid);
    for (int idx = tid; idx < M * n16; idx += 256) {
        const int m = idx / n16;
        const int c16 = idx % n16;
        *reinterpret_cast<uint4*>(&s_xq[m][c16 * 16]) =
            *reinterpret_cast<const uint4*>(xq_g + static_cast<size_t>(m) * K + c16 * 16);
    }
    for (int idx = tid; idx < M * nsc; idx += 256) {
        const int m = idx / nsc;
        const int c = idx % nsc;
        s_xsc[m][c] = xsc_g[static_cast<size_t>(m) * nsc + c];
    }
    __syncthreads();

    const int lane_sub = lane >> 2;
    const int lane_x8 = lane * 8;
    for (int blk = static_cast<int>(blockIdx.x); blk < total_blks; blk += static_cast<int>(gridDim.x)) {
        const int row0 = (blk * 8 + warp) * RW;
        if (row0 >= N) continue;

        float acc[RW][MT];
        #pragma unroll
        for (int r = 0; r < RW; ++r)
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

        #pragma unroll 1
        for (int sbi = 0; sbi < nsb; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW], wmin[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8_lds<CODE>(sb, lane, s_lut, w0[r], w1[r], wsc[r], wmin[r]);
            }
            const int sc_idx = sbi * 8 + lane_sub;
            const int x_off = sbi * 256 + lane_x8;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                    const float xs = s_xsc[m][sc_idx];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row0 + r < N) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const float v = wsum32(acc[r][m]);
                        if (lane == 0) y[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_off + row0 + r] = cvt_out<OutT>(v);
                    }
                }
            }
        }
    }
}

// Tiled pre-quantized GEMV for K > 3072 (4096, 12288): loads 3072-elem tiles from g_act_buf.xq/xsc (2-4 barriers vs 16-48).
template <int CODE, int MT, int RW, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_fast_tiled(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq_g, const float* __restrict__ xsc_g,
    int M, int N, int K, OutT* __restrict__ y, int ld_y, int y_off) {
    constexpr int SBB = sb_bytes_const(CODE);
    constexpr int KT = 3072;
    alignas(16) __shared__ int8_t s_xq[MT][KT];
    __shared__ float s_xsc[MT][96];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * RW;
    const int nsb = K >> 8;
    const int nsc_tot = nsb * 8;
    const int lane_sub = lane >> 2;
    const int lane_x8 = lane * 8;

    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int tk = min(KT, K - k0);
        const int tsb = tk >> 8;
        const int t16 = tk >> 4;
        const int tsc = tsb * 8;
        const int sb0 = k0 >> 8;
        const int sc0 = sb0 * 8;
        for (int idx = tid; idx < M * t16; idx += 256) {
            const int m = idx / t16;
            const int c16 = idx % t16;
            *reinterpret_cast<uint4*>(&s_xq[m][c16 * 16]) =
                *reinterpret_cast<const uint4*>(xq_g + static_cast<size_t>(m) * K + k0 + c16 * 16);
        }
        for (int idx = tid; idx < M * tsc; idx += 256) {
            const int m = idx / tsc;
            const int c = idx % tsc;
            s_xsc[m][c] = xsc_g[static_cast<size_t>(m) * nsc_tot + sc0 + c];
        }
        __syncthreads();

        if (row0 < N) {
            #pragma unroll 1
            for (int sl = 0; sl < tsb; ++sl) {
                const int sbi = sb0 + sl;
                int w0[RW], w1[RW];
                float wsc[RW], wmin[RW];
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int row = min(row0 + r, N - 1);
                    const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                    dec8_i8<CODE>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
                }
                const int sc_idx = sl * 8 + lane_sub;
                const int x_off = sl * 256 + lane_x8;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                        const float xs = s_xsc[m][sc_idx];
                        #pragma unroll
                        for (int r = 0; r < RW; ++r) {
                            acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 >= N) return;
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        if (row0 + r < N) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float v = wsum32(acc[r][m]);
                    if (lane == 0) y[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_off + row0 + r] = cvt_out<OutT>(v);
                }
            }
        }
    }
}

// Multi-part fused fast3k GEMV: merges up to 4 same-codec GDP input projections (each N % (8*RW) == 0) into ONE grid with zero block divergence.
struct GdpIqGroup {
    const uint8_t* raw[4];
    int n[4];
    int y_off[4];
    int count;
    int total_n;
};

template <int CODE, int MT, int RW>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_fast3k_grp(
    GdpIqGroup grp, const int8_t* __restrict__ xq_g, const float* __restrict__ xsc_g,
    int M, int K, __nv_bfloat16* __restrict__ y, int ld_y) {
    constexpr int SBB = sb_bytes_const(CODE);
    alignas(16) __shared__ int8_t s_xq[MT][3072];
    __shared__ float s_xsc[MT][96];
    __shared__ IqLdsLut<CODE> s_lut;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_blks = (grp.total_n + 8 * RW - 1) / (8 * RW);
    const int nsb = K >> 8;
    const int n16 = K >> 4;
    const int nsc = nsb * 8;

    s_lut.load(tid);
    for (int idx = tid; idx < M * n16; idx += 256) {
        const int m = idx / n16;
        const int c16 = idx % n16;
        *reinterpret_cast<uint4*>(&s_xq[m][c16 * 16]) =
            *reinterpret_cast<const uint4*>(xq_g + static_cast<size_t>(m) * K + c16 * 16);
    }
    for (int idx = tid; idx < M * nsc; idx += 256) {
        const int m = idx / nsc;
        const int c = idx % nsc;
        s_xsc[m][c] = xsc_g[static_cast<size_t>(m) * nsc + c];
    }
    __syncthreads();

    const int lane_sub = lane >> 2;
    const int lane_x8 = lane * 8;
    for (int blk = static_cast<int>(blockIdx.x); blk < total_blks; blk += static_cast<int>(gridDim.x)) {
        const int blk_row0 = blk * (8 * RW);
        if (blk_row0 >= grp.total_n) break;

        int part = 0;
        int part_base = 0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p < grp.count && blk_row0 >= part_base + grp.n[p]) {
                part_base += grp.n[p];
                part = p + 1;
            } else {
                break;
            }
        }
        if (part >= grp.count) break;
        const uint8_t* raw = grp.raw[part];
        const int N = grp.n[part];
        const int y_off = grp.y_off[part];
        const int row0 = (blk_row0 - part_base) + warp * RW;
        if (row0 >= N) continue;

        float acc[RW][MT];
        #pragma unroll
        for (int r = 0; r < RW; ++r)
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

        #pragma unroll 1
        for (int sbi = 0; sbi < nsb; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW], wmin[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8_lds<CODE>(sb, lane, s_lut, w0[r], w1[r], wsc[r], wmin[r]);
            }
            const int sc_idx = sbi * 8 + lane_sub;
            const int x_off = sbi * 256 + lane_x8;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                    const float xs = s_xsc[m][sc_idx];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row0 + r < N) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const float v = wsum32(acc[r][m]);
                        if (lane == 0) y[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_off + row0 + r] = __float2bfloat16(v);
                    }
                }
            }
        }
    }
}

template <int CODE, bool ACT, typename OutT>
inline void dispatch_gemv_iq_mt(const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float cs, OutT* y, cudaStream_t st,
                                int ld_y = 0, int y_off = 0, bool x_prequant = false) {
    constexpr int RW = 2;
    const int ldy = ld_y > 0 ? ld_y : N;
    const int total_blks = (N + 8 * RW - 1) / (8 * RW);
    const dim3 grid(static_cast<unsigned>(total_blks));
    static const bool preq_on = !std::getenv("NCX_HIP_PREQ") || std::atoi(std::getenv("NCX_HIP_PREQ")) != 0;
    static const bool persist_on = !std::getenv("NCX_HIP_PERSIST") || std::atoi(std::getenv("NCX_HIP_PERSIST")) != 0;
    static const bool l0_on = !std::getenv("NCX_HIP_L0") || std::atoi(std::getenv("NCX_HIP_L0")) != 0;
    auto& ab = cur_act_buf();
    if (preq_on && K <= 12288 && M <= 8 && ab.xq && ab.xsc) {
        if (!x_prequant) k_quant_x_hip<ACT><<<M * (K >> 8), 32, 0, st>>>(x, M, K, cs, ab.xq, ab.xsc);
        const dim3 pgrid(static_cast<unsigned>((persist_on && total_blks > 320) ? 320 : total_blks));
        if (l0_on && M >= 2 && M <= 4 && (K <= 1536 || CODE == DC_Q8_0)) {
            if (M == 2) k_gemv_iq_hip_l0<CODE, 2, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 3) k_gemv_iq_hip_l0<CODE, 3, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else k_gemv_iq_hip_l0<CODE, 4, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            return;
        }
        if (K <= 3072) {
            if (M == 1) k_gemv_iq_hip_fast3k<CODE, 1, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 2) k_gemv_iq_hip_fast3k<CODE, 2, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 3) k_gemv_iq_hip_fast3k<CODE, 3, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 4) k_gemv_iq_hip_fast3k<CODE, 4, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 5) k_gemv_iq_hip_fast3k<CODE, 5, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else if (M == 6) k_gemv_iq_hip_fast3k<CODE, 6, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            else k_gemv_iq_hip_fast3k<CODE, 8, RW, OutT><<<pgrid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
            return;
        }
        if (M == 1) k_gemv_iq_hip_fast_tiled<CODE, 1, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else if (M == 2) k_gemv_iq_hip_fast_tiled<CODE, 2, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else if (M == 3) k_gemv_iq_hip_fast_tiled<CODE, 3, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else if (M == 4) k_gemv_iq_hip_fast_tiled<CODE, 4, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else if (M == 5) k_gemv_iq_hip_fast_tiled<CODE, 5, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else if (M == 6) k_gemv_iq_hip_fast_tiled<CODE, 6, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        else k_gemv_iq_hip_fast_tiled<CODE, 8, RW, OutT><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, y, ldy, y_off);
        return;
    }
    if (M == 1) k_gemv_iq_hip<CODE, 1, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else if (M == 2) k_gemv_iq_hip<CODE, 2, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else if (M == 3) k_gemv_iq_hip<CODE, 3, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else if (M == 4) k_gemv_iq_hip<CODE, 4, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else if (M == 5) k_gemv_iq_hip<CODE, 5, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else if (M == 6) k_gemv_iq_hip<CODE, 6, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
    else k_gemv_iq_hip<CODE, 8, RW, ACT, OutT><<<grid, 256, 0, st>>>(raw, x, M, N, K, cs, y, ldy, y_off);
}

template <int CODE>
inline void dispatch_gemv_iq_grp(const GdpIqGroup& grp, int M, int K, __nv_bfloat16* y, int ld_y, cudaStream_t st) {
    constexpr int RW = 2;
    auto& ab = cur_act_buf();
    static const bool persist_on = !std::getenv("NCX_HIP_PERSIST") || std::atoi(std::getenv("NCX_HIP_PERSIST")) != 0;
    const int total_blks = (grp.total_n + 8 * RW - 1) / (8 * RW);
    const dim3 grid(static_cast<unsigned>((persist_on && total_blks > 320) ? 320 : total_blks));
    if (M == 1) k_gemv_iq_hip_fast3k_grp<CODE, 1, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else if (M == 2) k_gemv_iq_hip_fast3k_grp<CODE, 2, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else if (M == 3) k_gemv_iq_hip_fast3k_grp<CODE, 3, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else if (M == 4) k_gemv_iq_hip_fast3k_grp<CODE, 4, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else if (M == 5) k_gemv_iq_hip_fast3k_grp<CODE, 5, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else if (M == 6) k_gemv_iq_hip_fast3k_grp<CODE, 6, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
    else k_gemv_iq_hip_fast3k_grp<CODE, 8, RW><<<grid, 256, 0, st>>>(grp, ab.xq, ab.xsc, M, K, y, ld_y);
}

template <int CODE, int MT, int RW>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_fast3k_argmax(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq_g, const float* __restrict__ xsc_g,
    int M, int N, int K, float* __restrict__ blk_val, int32_t* __restrict__ blk_id, int n_blk) {
    constexpr int SBB = sb_bytes_const(CODE);
    alignas(16) __shared__ int8_t s_xq[MT][3072];
    __shared__ float s_xsc[MT][96];
    __shared__ float s_bval[MT][8];
    __shared__ int32_t s_bid[MT][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * RW;
    const int nsb = K >> 8;
    const int n16 = K >> 4;
    const int nsc = nsb * 8;

    for (int idx = tid; idx < M * n16; idx += 256) {
        const int m = idx / n16;
        const int c16 = idx % n16;
        *reinterpret_cast<uint4*>(&s_xq[m][c16 * 16]) =
            *reinterpret_cast<const uint4*>(xq_g + static_cast<size_t>(m) * K + c16 * 16);
    }
    for (int idx = tid; idx < M * nsc; idx += 256) {
        const int m = idx / nsc;
        const int c = idx % nsc;
        s_xsc[m][c] = xsc_g[static_cast<size_t>(m) * nsc + c];
    }
    __syncthreads();

    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

    if (row0 < N) {
        const int lane_sub = lane >> 2;
        const int lane_x8 = lane * 8;
        #pragma unroll 1
        for (int sbi = 0; sbi < nsb; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW], wmin[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<CODE>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
            }
            const int sc_idx = sbi * 8 + lane_sub;
            const int x_off = sbi * 256 + lane_x8;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                    const float xs = s_xsc[m][sc_idx];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            float bv = -3.402823466e+38f;
            int32_t bi = N;
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const float v = wsum32(acc[r][m]);
                if (row0 + r < N && (v > bv || (v == bv && (row0 + r) < bi))) {
                    bv = v;
                    bi = row0 + r;
                }
            }
            if (lane == 0) {
                s_bval[m][warp] = bv;
                s_bid[m][warp] = bi;
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        const int m = tid;
        float bv = s_bval[m][0];
        int32_t bi = s_bid[m][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float v = s_bval[m][w];
            const int32_t id = s_bid[m][w];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        blk_val[static_cast<size_t>(m) * n_blk + blockIdx.x] = bv;
        blk_id[static_cast<size_t>(m) * n_blk + blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(256) k_reduce_blk_argmax(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_id, int n_blk,
    int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* vals = blk_val + static_cast<size_t>(m) * n_blk;
    const int32_t* ids = blk_id + static_cast<size_t>(m) * n_blk;

    float bv = -3.402823466e+38f;
    int32_t bi = 0x7fffffff;
    for (int i = tid; i < n_blk; i += 256) {
        const float v = vals[i];
        const int32_t id = ids[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = s_v[0];
        int32_t fi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) { fv = s_v[w]; fi = s_i[w]; }
        }
        out_id[m] = fi;
        out_val[m] = fv;
    }
}

template <int CODE>
inline void dispatch_gemv_iq_argmax_mt(const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                                       float* scratch_f32, int32_t* out_id, float* out_val, cudaStream_t st) {
    constexpr int RW = 2;
    auto& ab = cur_act_buf();
    const int n_blk = (N + 8 * RW - 1) / (8 * RW);
    k_quant_x_hip<false><<<M * (K >> 8), 32, 0, st>>>(x, M, K, 0.0f, ab.xq, ab.xsc);
    float* blk_val = scratch_f32;
    int32_t* blk_id = reinterpret_cast<int32_t*>(scratch_f32 + static_cast<size_t>(M) * n_blk);
    const dim3 grid(static_cast<unsigned>(n_blk));
    if (M == 1)      k_gemv_iq_hip_fast3k_argmax<CODE, 1, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    else if (M == 2) k_gemv_iq_hip_fast3k_argmax<CODE, 2, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    else if (M <= 4) k_gemv_iq_hip_fast3k_argmax<CODE, 4, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    else if (M == 5) k_gemv_iq_hip_fast3k_argmax<CODE, 5, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    else if (M == 6) k_gemv_iq_hip_fast3k_argmax<CODE, 6, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    else             k_gemv_iq_hip_fast3k_argmax<CODE, 8, RW><<<grid, 256, 0, st>>>(raw, ab.xq, ab.xsc, M, N, K, blk_val, blk_id, n_blk);
    k_reduce_blk_argmax<<<M, 256, 0, st>>>(blk_val, blk_id, n_blk, out_id, out_val);
}

inline bool launch_gemv_iq_argmax_hip(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                                      float* scratch_f32, int32_t* out_id, float* out_val, cudaStream_t st) {
    auto& ab = cur_act_buf();
    if (M < 1 || M > 8 || K > 3072 || (K & 255) != 0 || !scratch_f32 || !ab.xq || !ab.xsc) return false;
    switch (code) {
        case DC_IQ1_S:     dispatch_gemv_iq_argmax_mt<DC_IQ1_S>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);     return true;
        case DC_IQ1_M:     dispatch_gemv_iq_argmax_mt<DC_IQ1_M>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);     return true;
        case DC_IQ2_XXS:   dispatch_gemv_iq_argmax_mt<DC_IQ2_XXS>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);   return true;
        case DC_IQ2_XS:    dispatch_gemv_iq_argmax_mt<DC_IQ2_XS>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);    return true;
        case DC_IQ2_S:     dispatch_gemv_iq_argmax_mt<DC_IQ2_S>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);     return true;
        case DC_IQ3_XXS:   dispatch_gemv_iq_argmax_mt<DC_IQ3_XXS>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);   return true;
        case DC_IQ3_S:     dispatch_gemv_iq_argmax_mt<DC_IQ3_S>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);     return true;
        case DC_IQ4_XS:    dispatch_gemv_iq_argmax_mt<DC_IQ4_XS>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);    return true;
        case DC_Q4_K:      dispatch_gemv_iq_argmax_mt<DC_Q4_K>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);      return true;
        case DC_Q8_0:      dispatch_gemv_iq_argmax_mt<DC_Q8_0>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);      return true;
        case DC_R4_IQ3S:   dispatch_gemv_iq_argmax_mt<DC_R4_IQ3S>(raw, x, M, N, K, scratch_f32, out_id, out_val, st);   return true;
        case DC_R4_IQ3XXS: dispatch_gemv_iq_argmax_mt<DC_R4_IQ3XXS>(raw, x, M, N, K, scratch_f32, out_id, out_val, st); return true;
        case DC_R4_IQ2_32: dispatch_gemv_iq_argmax_mt<DC_R4_IQ2_32>(raw, x, M, N, K, scratch_f32, out_id, out_val, st); return true;
        case DC_R4_IQ2_16: dispatch_gemv_iq_argmax_mt<DC_R4_IQ2_16>(raw, x, M, N, K, scratch_f32, out_id, out_val, st); return true;
        case DC_R4_IQ1_16: dispatch_gemv_iq_argmax_mt<DC_R4_IQ1_16>(raw, x, M, N, K, scratch_f32, out_id, out_val, st); return true;
        case DC_R4_IQ1_32: dispatch_gemv_iq_argmax_mt<DC_R4_IQ1_32>(raw, x, M, N, K, scratch_f32, out_id, out_val, st); return true;
        default: return false;
    }
}

template <bool ACT, typename OutT>
inline bool launch_gemv_iq_hip(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float cs, OutT* y, cudaStream_t st,
                               int ld_y = 0, int y_off = 0, bool x_prequant = false) {
    if (M < 1 || M > 8 || (K & 255) != 0) return false;
    switch (code) {
        case DC_IQ1_S:     dispatch_gemv_iq_mt<DC_IQ1_S,     ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ1_M:     dispatch_gemv_iq_mt<DC_IQ1_M,     ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ2_XXS:   dispatch_gemv_iq_mt<DC_IQ2_XXS,   ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ2_XS:    dispatch_gemv_iq_mt<DC_IQ2_XS,    ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ2_S:     dispatch_gemv_iq_mt<DC_IQ2_S,     ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ3_XXS:   dispatch_gemv_iq_mt<DC_IQ3_XXS,   ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ3_S:     dispatch_gemv_iq_mt<DC_IQ3_S,     ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_IQ4_XS:    dispatch_gemv_iq_mt<DC_IQ4_XS,    ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_Q4_K:      dispatch_gemv_iq_mt<DC_Q4_K,      ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_Q8_0:      dispatch_gemv_iq_mt<DC_Q8_0,      ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ3S:   dispatch_gemv_iq_mt<DC_R4_IQ3S,   ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ3XXS: dispatch_gemv_iq_mt<DC_R4_IQ3XXS, ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ2_32: dispatch_gemv_iq_mt<DC_R4_IQ2_32, ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ2_16: dispatch_gemv_iq_mt<DC_R4_IQ2_16, ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ1_16: dispatch_gemv_iq_mt<DC_R4_IQ1_16, ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        case DC_R4_IQ1_32: dispatch_gemv_iq_mt<DC_R4_IQ1_32, ACT, OutT>(raw, x, M, N, K, cs, y, st, ld_y, y_off, x_prequant); return true;
        default: return false;
    }
}

