// dflash2: tree_verify - the zero-retrain UBTree best-first selector (banner 1): df2_select_tree_kernel (template <bool Q4>).

#pragma once

// ============================================================================
// 1. Zero-Retrain DFlash2 UBTree Best-First Selector (1 block of 256 threads)
// ============================================================================
template <bool Q4>
__global__ void __launch_bounds__(256) df2_select_tree_kernel(
    const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows,
    const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, int32_t* __restrict__ out_parent,
    int32_t* __restrict__ out_depth, uint32_t* __restrict__ out_anc, float* __restrict__ out_reach,
    int32_t* __restrict__ flat_tok, float* __restrict__ flat_prob,
    const float* __restrict__ log_z_tail) {
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ float sprob[kDf2TopK];
    __shared__ int32_t t_tok[kTreeMaxT];
    __shared__ int32_t t_par[kTreeMaxT];
    __shared__ int32_t t_dep[kTreeMaxT];
    __shared__ uint32_t t_anc[kTreeMaxT];
    __shared__ float t_reach[kTreeMaxT];

    __shared__ int32_t f_par[64];
    __shared__ int32_t f_dep[64];
    __shared__ int32_t f_tok[64];
    __shared__ int32_t f_j[64];
    __shared__ float f_reach[64];
    __shared__ int f_n;
    __shared__ int cur_prev;
    __shared__ int cur_depth;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;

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

    for (int u = 0; u <= rows; ++u) {
        if (u > 0) {
            if (tid == 0) {
                int bi = 0;
                for (int i = 1; i < f_n; ++i) {
                    const bool better = (f_reach[i] > f_reach[bi]) ||
                                        (f_reach[i] == f_reach[bi] &&
                                         (f_dep[i] < f_dep[bi] ||
                                          (f_dep[i] == f_dep[bi] && f_j[i] < f_j[bi])));
                    if (better) bi = i;
                }
                const int p = f_par[bi];
                t_tok[u] = f_tok[bi];
                t_par[u] = p;
                t_dep[u] = f_dep[bi];
                t_anc[u] = t_anc[p] | (1u << p);
                t_reach[u] = f_reach[bi];
                --f_n;
                if (bi < f_n) {
                    f_par[bi] = f_par[f_n];
                    f_dep[bi] = f_dep[f_n];
                    f_tok[bi] = f_tok[f_n];
                    f_j[bi] = f_j[f_n];
                    f_reach[bi] = f_reach[f_n];
                }
                cur_prev = t_tok[u];
                cur_depth = t_dep[u];
            }
            __syncthreads();
        }

        if (u < rows && cur_depth < rows) {
            const int d = cur_depth;
            const int prev = cur_prev;
            if constexpr (Q4) {
                vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                          hp[(size_t) d * rank + tid];
            } else {
                vp[tid] = bf16_to_f32(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) d * rank + tid];
            }
            __syncthreads();
            for (int j = w * 2; j < w * 2 + 2; ++j) {
                const int t = tok[d * kDf2TopK + j];
                float acc = 0.0f;
                if constexpr (Q4) {
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                } else {
                    const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                    const uint32_t u4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc = fmaf(__uint_as_float(u4[e] << 16), vp[lane * 8 + e * 2], acc);
                        acc = fmaf(__uint_as_float(u4[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                    }
                }
                acc = warp_sum32(acc);
                if (lane == 0) sc[j] = fmaf(0.75f, acc, unary[d * kDf2TopK + j]);
            }
            __syncthreads();

            if (tid == 0) {
                float p_in_top16 = 1.0f;
                if (log_z_tail != nullptr) {
                    float umax = unary[d * kDf2TopK];
                    for (int j = 1; j < kDf2TopK; ++j)
                        if (unary[d * kDf2TopK + j] > umax) umax = unary[d * kDf2TopK + j];
                    const float lzt = log_z_tail[d];
                    const float um = (lzt > umax) ? lzt : umax;
                    float z_top = 0.0f;
                    for (int j = 0; j < kDf2TopK; ++j) z_top += __expf(unary[d * kDf2TopK + j] - um);
                    const float z_tail = __expf(lzt - um);
                    const float denom = z_top + z_tail;
                    p_in_top16 = denom > 0.0f ? (z_top / denom) : 0.0f;
                }
                float smax = sc[0];
                for (int j = 1; j < kDf2TopK; ++j)
                    if (sc[j] > smax) smax = sc[j];
                float z = 0.0f;
                for (int j = 0; j < kDf2TopK; ++j) {
                    sprob[j] = __expf(sc[j] - smax);
                    z += sprob[j];
                }
                const float inv_z = z > 0.0f ? (p_in_top16 / z) : 0.0f;
                uint32_t used_mask = 0u;
                const int k_push = rows < kDf2TopK ? rows : kDf2TopK;
                for (int k = 0; k < k_push && f_n < 64; ++k) {
                    int bj = -1;
                    float bv = -1e30f;
                    for (int j = 0; j < kDf2TopK; ++j) {
                        if ((used_mask >> j) & 1u) continue;
                        if (bj < 0 || sc[j] > bv) {
                            bj = j;
                            bv = sc[j];
                        }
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

    if (tid <= rows) {
        out_tok[tid] = t_tok[tid];
        out_parent[tid] = t_par[tid];
        out_depth[tid] = t_dep[tid];
        out_anc[tid] = t_anc[tid];
        out_reach[tid] = t_reach[tid];
    }
    if (flat_tok != nullptr && tid < rows) {
        flat_tok[tid] = t_tok[tid + 1];
        if (flat_prob != nullptr) flat_prob[tid] = t_reach[tid + 1];
    }
}

