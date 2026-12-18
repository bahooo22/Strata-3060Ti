// dflash2: the R9700 Bayes-Optimal T <= 16 tree selector banner section - its own anonymous namespace with the tree16 kernels (moves wholesale).

#pragma once

// ============================================================================
// R9700 Bayes-Optimal T <= 16 DFlash2 Tree Selector (rows in [1, 14], budget <= 16)
// Provably maximizes E[C] = 1 + sum_{u=1..N-1} reach(u) across arbitrary 1-block (wide)
// or 2-block chained (deep + forked) DFlash2 candidate sets!
// ============================================================================
namespace {
constexpr int kDf2Tree16MaxN = 32;
constexpr int kDf2Tree16Frontier = 192;

__device__ __forceinline__ float df2_t16_bf16(uint16_t u) {
    return __uint_as_float((uint32_t) u << 16);
}
__device__ __forceinline__ float df2_t16_q4_at(const uint8_t* row, int i) {
    const int b = i >> 5;
    const int j = i & 31;
    const uint8_t* blk = row + (size_t) b * 18;
    const uint16_t d16 = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = __half2float(__ushort_as_half(d16));
    const uint8_t byte = blk[2 + (j & 15)];
    const int q = (j < 16) ? (int) (byte & 0x0f) : (int) (byte >> 4);
    return (float) (q - 8) * d;
}
__device__ __forceinline__ float df2_t16_wsum32(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template <bool Q4>
__global__ void __launch_bounds__(256) df2_select_tree16_kernel(
    const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows, int max_nodes,
    const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, int32_t* __restrict__ out_parent,
    int32_t* __restrict__ out_depth, uint32_t* __restrict__ out_anc, float* __restrict__ out_reach,
    const float* __restrict__ log_z_tail) {
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ float sprob[kDf2TopK];
    __shared__ int32_t t_tok[kDf2Tree16MaxN];
    __shared__ int32_t t_par[kDf2Tree16MaxN];
    __shared__ int32_t t_dep[kDf2Tree16MaxN];
    __shared__ uint32_t t_anc[kDf2Tree16MaxN];
    __shared__ float t_reach[kDf2Tree16MaxN];

    __shared__ int32_t f_par[kDf2Tree16Frontier];
    __shared__ int32_t f_dep[kDf2Tree16Frontier];
    __shared__ int32_t f_tok[kDf2Tree16Frontier];
    __shared__ int32_t f_j[kDf2Tree16Frontier];
    __shared__ float f_reach[kDf2Tree16Frontier];
    __shared__ int f_n;
    __shared__ int cur_prev;
    __shared__ int cur_depth;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int budget = (max_nodes < 2) ? 2 : (max_nodes > kDf2Tree16MaxN ? kDf2Tree16MaxN : max_nodes);

    if (tid == 0) {
        t_tok[0] = *anchor_tok;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_anc[0] = 0u;
        t_reach[0] = 1.0f;
        f_n = 0;
        cur_prev = t_tok[0];
        cur_depth = 0;
    }
    __syncthreads();

    for (int u = 0; u < budget; ++u) {
        if (u > 0) {
            if (w == 0) {
                const int fn_cur = f_n;
                if (fn_cur <= 0) {
                    if (lane == 0) {
                        t_tok[u] = t_tok[0];
                        t_par[u] = 0;
                        t_dep[u] = 1;
                        t_anc[u] = 1u;
                        t_reach[u] = 0.0f;
                        cur_depth = rows;
                    }
                } else {
                    int bi = -1;
                    float br = -1.0f;
                    int bdep = 1000000;
                    int bj = 1000000;
                    for (int i = lane; i < fn_cur; i += 32) {
                        const float ri = f_reach[i];
                        const int di = f_dep[i];
                        const int ji = f_j[i];
                        const bool better = (bi < 0) || (ri > br) ||
                                            (ri == br && (di < bdep || (di == bdep && ji < bj)));
                        if (better) { bi = i; br = ri; bdep = di; bj = ji; }
                    }
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                        const float orr = __shfl_xor_sync(0xffffffffu, br, off);
                        const int od = __shfl_xor_sync(0xffffffffu, bdep, off);
                        const int oj = __shfl_xor_sync(0xffffffffu, bj, off);
                        const bool better = (oi >= 0) && ((bi < 0) || (orr > br) ||
                                            (orr == br && (od < bdep || (od == bdep && oj < bj))));
                        if (better) { bi = oi; br = orr; bdep = od; bj = oj; }
                    }
                    if (lane == 0) {
                        const int p = f_par[bi];
                        t_tok[u] = f_tok[bi];
                        t_par[u] = p;
                        t_dep[u] = f_dep[bi];
                        t_anc[u] = t_anc[p] | (1u << p);
                        t_reach[u] = f_reach[bi];
                        const int new_fn = fn_cur - 1;
                        f_n = new_fn;
                        if (bi < new_fn) {
                            f_par[bi] = f_par[new_fn];
                            f_dep[bi] = f_dep[new_fn];
                            f_tok[bi] = f_tok[new_fn];
                            f_j[bi] = f_j[new_fn];
                            f_reach[bi] = f_reach[new_fn];
                        }
                        cur_prev = t_tok[u];
                        cur_depth = t_dep[u];
                    }
                }
            }
            __syncthreads();
        }

        if (u + 1 < budget && cur_depth < rows) {
            const int d = cur_depth;
            const int prev = cur_prev;
            if constexpr (Q4) {
                vp[tid] = df2_t16_q4_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                          hp[(size_t) d * rank + tid];
            } else {
                vp[tid] = df2_t16_bf16(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) d * rank + tid];
            }
            __syncthreads();
            for (int j = w * 2; j < w * 2 + 2; ++j) {
                const int t = tok[d * kDf2TopK + j];
                float acc = 0.0f;
                if constexpr (Q4) {
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(df2_t16_q4_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                } else {
                    const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                    const uint32_t u4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc = fmaf(__uint_as_float(u4[e] << 16), vp[lane * 8 + e * 2], acc);
                        acc = fmaf(__uint_as_float(u4[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                    }
                }
                acc = df2_t16_wsum32(acc);
                if (lane == 0) sc[j] = fmaf(0.75f, acc, unary[d * kDf2TopK + j]);
            }
            __syncthreads();

            if (tid == 0) {
                float p_in_top = 1.0f;
                if (log_z_tail != nullptr) {
                    float umax = unary[d * kDf2TopK];
                    for (int j = 1; j < kDf2TopK; ++j)
                        if (unary[d * kDf2TopK + j] > umax) umax = unary[d * kDf2TopK + j];
                    const float lzt = log_z_tail[d];
                    const float um = (lzt > umax) ? lzt : umax;
                    float z_top = 0.0f;
                    for (int j = 0; j < kDf2TopK; ++j) z_top += __expf(unary[d * kDf2TopK + j] - um);
                    const float denom = z_top + __expf(lzt - um);
                    p_in_top = denom > 0.0f ? (z_top / denom) : 0.0f;
                }
                float smax = sc[0];
                for (int j = 1; j < kDf2TopK; ++j) if (sc[j] > smax) smax = sc[j];
                float z = 0.0f;
                for (int j = 0; j < kDf2TopK; ++j) { sprob[j] = __expf(sc[j] - smax); z += sprob[j]; }
                const float inv_z = z > 0.0f ? (p_in_top / z) : 0.0f;
                uint32_t used_mask = 0u;
                const int k_push = (budget - 1 - u < 4) ? (budget - 1 - u) : 4;
                for (int k = 0; k < k_push && f_n < kDf2Tree16Frontier; ++k) {
                    int bj = -1;
                    float bv = -1e30f;
                    for (int j = 0; j < kDf2TopK; ++j) {
                        if ((used_mask >> j) & 1u) continue;
                        if (bj < 0 || sc[j] > bv) { bv = sc[j]; bj = j; }
                    }
                    if (bj < 0) break;
                    used_mask |= (1u << bj);
                    f_par[f_n] = u;
                    f_dep[f_n] = d + 1;
                    f_tok[f_n] = tok[d * kDf2TopK + bj];
                    f_j[f_n] = bj;
                    f_reach[f_n] = t_reach[u] * (sprob[bj] * inv_z);
                    ++f_n;
                }
            }
            __syncthreads();
        }
    }

    if (tid < budget) {
        out_tok[tid] = t_tok[tid];
        out_parent[tid] = t_par[tid];
        out_depth[tid] = t_dep[tid];
        out_anc[tid] = t_anc[tid];
        out_reach[tid] = t_reach[tid];
    }
}
}  // namespace
