// vhead: part of the vhead_bitplane monolith: the exact-dot warp helpers, the seed-eval kernel, the stage-2 tile kernel, the token-extract kernel and the anonymous namespace close (monolith lines 796-942)
// vhead_bitplane_eval.cuh - part of the vhead_bitplane monolith: the exact-dot warp helpers, the seed-eval kernel, the stage-2 tile kernel, the token-extract kernel and the anonymous namespace close (monolith lines 796-942)

#pragma once


template <bool IS_Q5K>
__device__ __forceinline__ float exact_dot_q45_k_warp(const uint8_t* __restrict__ raw_w, int row,
                                                      const Q81Block* __restrict__ xt, int n_in, int lane) {
    const int nb32 = n_in >> 5;
    const int nsb = n_in >> 8;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nsb * kBlkBytes;
    float sum = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const int sb = b >> 3;
        const int sub = b & 7;
        const int pair = sub >> 1;
        const int sh = 4 * (sub & 1);
        const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
        const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
        const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
        uint8_t sc_u, mn_u;
        get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
        const float d_sub = d_all * (float) sc_u;
        const float m_sub = m_all * (float) mn_u;
        const float dx = __low2float(xt[b].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
        const uint8_t* qh = blk + 16;
        int dot1 = 0, sumq = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t* qp = qs + j * 4;
            uint32_t ql = (uint32_t) qp[0] | ((uint32_t) qp[1] << 8) | ((uint32_t) qp[2] << 16) | ((uint32_t) qp[3] << 24);
            uint32_t wv = (ql >> sh) & 0x0F0F0F0Fu;
            if constexpr (IS_Q5K) {
                const uint8_t* hp = qh + j * 4;
                uint32_t h4 = (uint32_t) hp[0] | ((uint32_t) hp[1] << 8) | ((uint32_t) hp[2] << 16) | ((uint32_t) hp[3] << 24);
                wv |= ((h4 >> sub) & 0x01010101u) << 4;
            }
            dot1 = STRATA_DP4A((int) wv, x4[j], dot1);
            sumq = STRATA_DP4A(0x01010101, x4[j], sumq);
        }
        sum = fmaf(d_sub * dx, (float) dot1, fmaf(-m_sub * dx, (float) sumq, sum));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    return sum;
}

template <int TYPE>
__device__ __forceinline__ float exact_dot_dispatch(const uint8_t* __restrict__ raw_w, int row,
                                                    const Q81Block* __restrict__ xt, int n_in, int lane) {
    if constexpr (TYPE == kTypeQ6_K) return exact_dot_q6_k_warp(raw_w, row, xt, n_in, lane);
    else if constexpr (TYPE == kTypeQ4_K) return exact_dot_q45_k_warp<false>(raw_w, row, xt, n_in, lane);
    else if constexpr (TYPE == kTypeQ5_K) return exact_dot_q45_k_warp<true>(raw_w, row, xt, n_in, lane);
    else return exact_dot_q8_0_warp(raw_w, row, xt, n_in >> 5, lane);
}

// ---- Exact Seed Evaluation: 1 warp per token tightens d_max_lo[t] by eliminating the winner's -rad penalty! ----
template <int TYPE>
__global__ void __launch_bounds__(32) vhead_eval_seed_kernel(
    const uint8_t* __restrict__ raw_w, const Q81Block* __restrict__ xq, int n_in, int n_out,
    const unsigned long long* __restrict__ d_seed_best,
    int32_t* __restrict__ d_max_lo, unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const unsigned long long seed_pk = d_seed_best[t];
    if (seed_pk == 0ull) return;
    const int row = (int) (0xFFFFFFFFu - (uint32_t) (seed_pk & 0xFFFFFFFFull));
    if (row < 0 || row >= n_out) return;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;
    const float val = exact_dot_dispatch<TYPE>(raw_w, row, xt, n_in, lane);
    if (lane == 0 && isfinite(val)) {
        atomic_max_float(d_max_lo + t, val);
        atomicMax(d_best + t, pack_val_row(val, row));
    }
}

// ---- Stage 2 Multi-CTA Exact Tile Refinement (grid = (32, T), 4 warps/CTA = 128 warps/token) ----
template <int TYPE>
__global__ void __launch_bounds__(128) vhead_stage2_tiles_kernel(
    const uint8_t* __restrict__ raw_w, const Q81Block* __restrict__ xq, int n_in, int n_out, int n_tiles,
    const int32_t* __restrict__ d_max_lo, const float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_best) {
    const int t = (int) blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = (int) blockIdx.x * 4 + warp;
    const int total_warps = (int) gridDim.x * 4;

    const float final_lo = ordered_to_float(d_max_lo[t]);
    const float* th = d_tile_hi + (size_t) t * (size_t) n_tiles;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;

    unsigned long long best = 0ull;

    for (int tile = global_warp; tile < n_tiles; tile += total_warps) {
        if (th[tile] < final_lo) continue;
        const int r0 = tile << 4;
        const int r_end = min(r0 + 16, n_out);
        for (int row = r0; row < r_end; ++row) {
            const float val = exact_dot_dispatch<TYPE>(raw_w, row, xt, n_in, lane);
            if (lane == 0) {
                const unsigned long long cand = pack_val_row(val, row);
                if (cand > best) best = cand;
            }
        }
    }
    if (lane == 0 && best != 0ull) {
        atomicMax(d_best + t, best);
    }
}

__global__ void vhead_extract_tokens_kernel(const unsigned long long* __restrict__ d_best,
                                            const float* __restrict__ d_x_norm, int T,
                                            int32_t* __restrict__ out_tokens,
                                            uint32_t* __restrict__ out_nonfinite, int nf_stride) {
    const int t = (int) threadIdx.x;
    if (t < T) {
        const unsigned long long packed = d_best[t];
        out_tokens[t] = (int32_t) (0xFFFFFFFFu - (uint32_t) (packed & 0xFFFFFFFFull));
        if (out_nonfinite != nullptr && nf_stride > 0) {
            const float best_v = ordered_to_float((int32_t) ((uint32_t) (packed >> 32) ^ 0x80000000u));
            const uint32_t bad = (packed != 0ull && isfinite(d_x_norm[t]) && isfinite(best_v)) ? 0u : 1u;
            uint32_t* dst = out_nonfinite + (size_t) t * (size_t) nf_stride;
            dst[0] = bad;
            for (int b = 1; b < nf_stride; ++b) dst[b] = 0u;
        }
    }
}

int current_cc() {
#if defined(__HIPCC__)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void) cudaGetLastError(); return 0; }
    int mj = 0, mn = 0;
    if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return strata::cc_of(mj, mn);
#endif
}

// The rows one argmax pass takes and the scratch is sized for. HIP: the 64-row pass (kMaxT, the 4-tile stage 1) is the
// STRATA_KQP_R9700 / STRATA_KQP_STRIX switch's; with both off a window above 32 rows is split into 32-row passes over 32-row
// scratch, as in 0.2.33, so the default R9700 head runs the kernels and launch shapes it ran before.
int vhead_rows_cap() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return (strata::core::kqp_r9700_active() || strata::core::kqp_strix_active()) ? BitplaneHeadHandle::kMaxT : 32;
#else
    return BitplaneHeadHandle::kMaxT;
#endif
}

}  // namespace
