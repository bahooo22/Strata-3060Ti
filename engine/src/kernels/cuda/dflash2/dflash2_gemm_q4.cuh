// dflash2: the Q4_0 variant of the same GEMM - gemm4_kernel and gemm4_rows_kernel.

#pragma once

// ---- Q4_0 variant of the same GEMM (opt-in drafter pack, dtype "q4_0"; a weight is 4 bits, the activations stay int8)
//
// Same tiling as the Q8 plane: a group of 8 rows is a unit and a step is 512 values of the reduction axis.  A row's 512 values are 256 bytes in the
// step (2 KB for the group), lane = block * 2 + half takes 8 bytes = 16 values as two words.  Word 0 holds values 0-3 in its four low nibbles and
// 4-7 in its four high nibbles, word 1 holds 8-11 and 12-15, so (w & 0x0F0F0F0F) and ((w >> 4) & 0x0F0F0F0F) are the int8 words dp4a wants, as
// unsigned q = 0..15 (value = (q - 8) * d, ggml Q4_0).  sum((q - 8) x) = sum(q x) - 8 sum(x): the sum of the lane's 16 activations is one more dp4a
// per word and column, shared by the 8 rows.  The fp16 block scales follow the nibble plane (n_out * n_in / 2 bytes) in the Q8 plane's order.
template <int WARPS, int UNR = 2>
__global__ void __launch_bounds__(WARPS * 32) gemm4_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int R = 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1);
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];   // 8 rows x 32 lanes x 8 bytes = 2 KB a step
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu), (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int xsum = STRATA_DP4A(0x01010101, x.x, 0);
            xsum = STRATA_DP4A(0x01010101, x.y, xsum);
            xsum = STRATA_DP4A(0x01010101, x.z, xsum);
            xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0);
}

// The Q4_0 GEMM with R rows a warp (R = 4, 2, 1) instead of 8, as gemm_rows_kernel is to gemm8_kernel: a group of 8 rows is shared by 8 / R warps, each reading only its
// rows' nibbles and scales; every output keeps the arithmetic of gemm4_kernel (same steps in the same order per lane, the same xsum and shuffle tree), so the result is bitwise
// the same.  The activations' per-column sum is recomputed by each of the group's warps (4 dp4a a column and step).
template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm4_rows_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu), (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int xsum = STRATA_DP4A(0x01010101, x.x, 0);
            xsum = STRATA_DP4A(0x01010101, x.y, xsum);
            xsum = STRATA_DP4A(0x01010101, x.z, xsum);
            xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}
#if defined(__HIP_PLATFORM_AMD__)
// Persistent Q4_0 GEMMs for the drafter's large matrices (variants 50 / 51: the gfx1030 / 1031 / 1032 table of
// df2_q4_auto, or STRATA_DF2_GEMM4=50 / 51).  The block copies the activations (8 x n_in codes and their scales) into
// LDS once, and its warps walk row groups.  The nibbles are made signed (q - 8), so no per-column code sum is needed.
// Per lane, the same integer products are summed in the same order as gemm4_rows_kernel, and the halving butterfly adds
// the same partners as its shuffle tree, so the outputs are bitwise those of variant 21.  gemm4_lds_pf_kernel also
// loads the next row group's weights into registers before it computes the current one (S = n_in / 512, compile-time).
__device__ __forceinline__ int df2_s8n(uint32_t q) { return (int) ((q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu)); }
template <int R>
__device__ __forceinline__ void df2_g4x_store(float (&acc)[R * 8], int lane, int ncols, const Df2Seg& sg, int row_base) {
    constexpr int N = R * 8, LOG = N >= 32 ? 5 : N == 16 ? 4 : 3;
    int idx = 0, m = N;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        if (m > 1) {
            const int h = m / 2;
            const bool up = (lane & o) != 0;
#pragma unroll
            for (int i = 0; i < N / 2; ++i) {
                if (i < h) {
                    const float send = up ? acc[i] : acc[i + h];
                    const float keep = up ? acc[i + h] : acc[i];
                    acc[i] = keep + __shfl_xor(send, o);
                }
            }
            if (up) idx += h;
            m = h;
        } else {
            acc[0] += __shfl_xor(acc[0], o);
        }
    }
    if ((lane & ((1 << (5 - LOG)) - 1)) == 0) {
        const int r = idx >> 3, c = idx & 7;
        if (c < ncols) sg.y[(size_t) c * sg.n_out + row_base + r] = acc[0];
    }
}
template <int R>
__device__ __forceinline__ void df2_g4x_step(float (&acc)[R * 8], const uint2 (&raw)[R], const __half (&hd)[R], const int4* xl, const float* dl,
                                             int xstride, int dstride, int st, int lane) {
    int4 w[R];
    float dw[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        w[r] = make_int4(df2_s8n(raw[r].x & 0x0F0F0F0Fu), df2_s8n((raw[r].x >> 4) & 0x0F0F0F0Fu),
                         df2_s8n(raw[r].y & 0x0F0F0F0Fu), df2_s8n((raw[r].y >> 4) & 0x0F0F0F0Fu));
        dw[r] = __half2float(hd[r]);
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int4 x = xl[c * xstride + st * 32 + lane];
        const float xs = dl[c * dstride + st * 16 + (lane >> 1)];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int isum = STRATA_DP4A(w[r].x, x.x, 0);
            isum = STRATA_DP4A(w[r].y, x.y, isum);
            isum = STRATA_DP4A(w[r].z, x.z, isum);
            isum = STRATA_DP4A(w[r].w, x.w, isum);
            acc[r * 8 + c] = fmaf(dw[r] * xs, (float) isum, acc[r * 8 + c]);
        }
    }
}
__device__ __forceinline__ void df2_g4x_fill(int4* xl, float* dl, const int8_t* xq, const float* xd, int n_in, int nthr) {
    for (int i = threadIdx.x; i < 8 * (n_in / 16); i += nthr) xl[i] = reinterpret_cast<const int4*>(xq)[i];
    for (int i = threadIdx.x; i < 8 * (n_in / 32); i += nthr) dl[i] = xd[i];
    __syncthreads();
}
template <int W, int R, int U>
__global__ void __launch_bounds__(W * 32) gemm4_lds_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols, int n_work) {
    extern __shared__ int4 df2_g4x_lds[];
    constexpr int SUBS = 8 / R;
    const int nb = n_in / 32, steps = nb / 16;
    int4* xl = df2_g4x_lds;
    float* dl = reinterpret_cast<float*>(df2_g4x_lds + 8 * (n_in / 16));
    df2_g4x_fill(xl, dl, xq, xd, n_in, W * 32);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int wi = blockIdx.x * W + warp; wi < n_work; wi += gridDim.x * W) {
        const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
        const Df2Seg sg = df2_pick(segs, row_g);
        const int row0 = row_g - sg.row0;
        const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
        const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
        float acc[R * 8];
#pragma unroll
        for (int i = 0; i < R * 8; ++i) acc[i] = 0.0f;
#pragma unroll U
        for (int st = 0; st < steps; ++st) {
            uint2 raw[R];
            __half hd[R];
#pragma unroll
            for (int r = 0; r < R; ++r) { raw[r] = wq[(size_t) st * 256 + r * 32]; hd[r] = wd[(size_t) st * 128 + r * 16]; }
            df2_g4x_step<R>(acc, raw, hd, xl, dl, n_in / 16, nb, st, lane);
        }
        df2_g4x_store<R>(acc, lane, ncols, sg, row0 + sub * R);
    }
}
template <int W, int R, int S>
__global__ void __launch_bounds__(W * 32) gemm4_lds_pf_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int ncols, int n_work) {
    extern __shared__ int4 df2_g4x_lds[];
    constexpr int SUBS = 8 / R, NB = S * 16, NI = S * 512;
    int4* xl = df2_g4x_lds;
    float* dl = reinterpret_cast<float*>(df2_g4x_lds + 8 * (NI / 16));
    df2_g4x_fill(xl, dl, xq, xd, NI, W * 32);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int stride = gridDim.x * W;
    auto fetch = [&](int wi, uint2 (&qw)[S][R], __half (&qd)[S][R]) {
        const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
        const Df2Seg sg = df2_pick(segs, row_g);
        const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) (row_g - sg.row0) * (NI / 2)) + lane + sub * R * 32;
        const __half* __restrict__ wd = sg.d + (size_t) (row_g - sg.row0) * NB + (lane >> 1) + sub * R * 16;
#pragma unroll
        for (int st = 0; st < S; ++st)
#pragma unroll
            for (int r = 0; r < R; ++r) { qw[st][r] = wq[st * 256 + r * 32]; qd[st][r] = wd[st * 128 + r * 16]; }
    };
    uint2 cw[S][R];
    __half cd[S][R];
    int wi = blockIdx.x * W + warp;
    if (wi < n_work) fetch(wi, cw, cd);
    for (; wi < n_work; wi += stride) {
        uint2 nw[S][R];
        __half nd[S][R];
        if (wi + stride < n_work) fetch(wi + stride, nw, nd);
        float acc[R * 8];
#pragma unroll
        for (int i = 0; i < R * 8; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int st = 0; st < S; ++st) df2_g4x_step<R>(acc, cw[st], cd[st], xl, dl, NI / 16, NB, st, lane);
        const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
        const Df2Seg sg = df2_pick(segs, row_g);
        df2_g4x_store<R>(acc, lane, ncols, sg, row_g - sg.row0 + sub * R);
#pragma unroll
        for (int st = 0; st < S; ++st)
#pragma unroll
            for (int r = 0; r < R; ++r) { cw[st][r] = nw[st][r]; cd[st][r] = nd[st][r]; }
    }
}
#define STRATA_DF2_G4X 1
#else
#define STRATA_DF2_G4X 0
#endif


