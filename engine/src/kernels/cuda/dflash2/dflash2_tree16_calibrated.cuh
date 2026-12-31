// dflash2: the calibrated probability-lattice Tree-16 kernels (upstream 03bfd7fa6): the multi-CTA lattice
// builder and the exact best-first selector over it, for the STRATA_Q4_LITE RTX30 path.

#pragma once

namespace {

#if defined(STRATA_Q4_LITE) && defined(STRATA_RTX30_CUDA)
// Multi-CTA calibrated probability lattice builder for Tree-16 selection (rank == 256, rows in [1, 14]).
// Grid: dim3(rows), Block: 512 threads (16 warps).
// Output layout: row 0 -> prob_lattice[0..15]; row r >= 1 -> prob_lattice[(r * 16 + p) * 16 + c].
template <bool Q4>
__device__ __forceinline__ float df2_cal_dot8(const float* vp_reg, const void* succ_row, int lane) {
    float acc = 0.0f;
    if constexpr (Q4) {
        const float* sf = static_cast<const float*>(succ_row) + lane * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc = fmaf(sf[e], vp_reg[e], acc);
    } else {
        const uint16_t* sb = static_cast<const uint16_t*>(succ_row) + lane * 8;
        const uint4 raw = *reinterpret_cast<const uint4*>(sb);
        const uint32_t u4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc = fmaf(__uint_as_float(u4[e] << 16), vp_reg[e * 2], acc);
            acc = fmaf(__uint_as_float(u4[e] & 0xffff0000u), vp_reg[e * 2 + 1], acc);
        }
    }
    return df2_t16_wsum32(acc);
}

template <bool Q4>
__global__ void __launch_bounds__(512, 1) df2_build_prob_lattice_kernel(
    const float* __restrict__ hp,
    const float* __restrict__ unary,
    const int32_t* __restrict__ tok,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    int rank,
    const int32_t* __restrict__ anchor_tok,
    float tau, float beta0, float beta_deep,
    float* __restrict__ prob_lattice,
    const float* __restrict__ log_z_tail) {
    __shared__ float s_hp[256];
    __shared__ float s_vp[256];
    __shared__ float s_unary[16];
    __shared__ int32_t s_tok_cur[16];
    __shared__ int32_t s_tok_prev[16];
    __shared__ uint8_t s_real_cur[16];
    __shared__ uint8_t s_real_prev[16];
    __shared__ float s_sc[16][16];
    __shared__ float s_p_in_top;
    // Storage sized exactly for the specialization: 8 KiB for BF16, 16 KiB for Q4_0.
    __align__(16) __shared__ typename std::conditional<Q4, float, uint16_t>::type s_succ[16][256];

    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_tau = 1.0f / fmaxf(0.1f, fminf(10.0f, tau));
    const float beta = (r == 0) ? beta0 : beta_deep;

    if (tid < rank) s_hp[tid] = hp[(size_t) r * rank + tid];
    if (tid < 16) {
        const int32_t id = tok[(size_t) r * kDf2TopK + tid];
        const float u = unary[(size_t) r * kDf2TopK + tid];
        const bool ok = (id >= 0) && isfinite(u);
        s_tok_cur[tid] = ok ? id : 0;
        s_unary[tid] = ok ? u : -INFINITY;
        s_real_cur[tid] = ok ? 1u : 0u;
    } else if (r >= 1 && tid < 32) {
        const int p = tid - 16;
        const int32_t id = tok[(size_t) (r - 1) * kDf2TopK + p];
        const float u = unary[(size_t) (r - 1) * kDf2TopK + p];
        const bool ok = (id >= 0) && isfinite(u);
        s_tok_prev[p] = ok ? id : 0;
        s_real_prev[p] = ok ? 1u : 0u;
    }
    __syncthreads();

    if (tid == 0) {
        float pit = 1.0f;
        if (log_z_tail != nullptr) {
            bool any_v = false;
            float umax = -INFINITY;
            for (int j = 0; j < 16; ++j) {
                if (s_real_cur[j] != 0u) {
                    if (!any_v || s_unary[j] > umax) umax = s_unary[j];
                    any_v = true;
                }
            }
            if (any_v) {
                const float lzt = log_z_tail[r];
                const float um = (lzt > umax) ? lzt : umax;
                float z_top = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    if (s_real_cur[j] != 0u) z_top += expf(s_unary[j] - um);
                }
                const float denom = z_top + expf(lzt - um);
                pit = (denom > 0.0f) ? (z_top / denom) : 0.0f;
            } else {
                pit = 0.0f;
            }
        }
        s_p_in_top = pit;
    }

    const bool bf16_aligned = !Q4 &&
                              ((reinterpret_cast<uintptr_t>(pred_cb) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(succ_cb) & 15u) == 0u);

    // Cooperatively stage all 16 successor rows into shared memory once per CTA.
    if constexpr (Q4) {
        const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) s_tok_cur[warp] * (rank / 32 * 18);
        if (s_real_cur[warp] != 0u) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_succ[warp][lane * 8 + e] = df2_t16_q4_at(row, lane * 8 + e);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_succ[warp][lane * 8 + e] = 0.0f;
        }
    } else {
        if (s_real_cur[warp] != 0u) {
            const uint16_t* row = succ_cb + (size_t) s_tok_cur[warp] * rank + lane * 8;
            if (bf16_aligned) {
                *reinterpret_cast<uint4*>(&s_succ[warp][lane * 8]) = *reinterpret_cast<const uint4*>(row);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) s_succ[warp][lane * 8 + e] = row[e];
            }
        } else {
            *reinterpret_cast<uint4*>(&s_succ[warp][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    if (r == 0) {
        int32_t anc = *anchor_tok;
        if (anc < 0) anc = 0;
        if (tid < rank) {
            if constexpr (Q4) {
                const uint8_t* prow = reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) anc * (rank / 32 * 18);
                s_vp[tid] = df2_t16_q4_at(prow, tid) * s_hp[tid];
            } else {
                s_vp[tid] = df2_t16_bf16(pred_cb[(size_t) anc * rank + tid]) * s_hp[tid];
            }
        }
        __syncthreads();
        float vp_reg[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) vp_reg[e] = s_vp[lane * 8 + e];
        const float dot = df2_cal_dot8<Q4>(vp_reg, &s_succ[warp][0], lane);
        if (lane == 0) {
            s_sc[0][warp] = (s_real_cur[warp] != 0u) ? fmaf(beta, dot, s_unary[warp]) : -INFINITY;
        }
        __syncthreads();
        if (warp == 0) {
            const bool ok_l = (lane < 16) && (s_real_cur[lane] != 0u);
            const float sc_l = ok_l ? s_sc[0][lane] : -INFINITY;
            int valid = (ok_l && isfinite(sc_l)) ? 1 : 0;
            float mx = valid ? (sc_l * inv_tau) : -INFINITY;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mx, off);
                const int ovalid = __shfl_xor_sync(0xffffffffu, valid, off);
                if (ovalid && (!valid || ov > mx)) { mx = ov; valid = 1; }
            }
            const int any_v = __shfl_sync(0xffffffffu, valid, 0);
            const float rmx = __shfl_sync(0xffffffffu, mx, 0);
            const float e = (any_v && ok_l && isfinite(sc_l)) ? expf(sc_l * inv_tau - rmx) : 0.0f;
            float sum = (lane < 16) ? e : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            const float rsum = __shfl_sync(0xffffffffu, sum, 0);
            if (lane < 16) {
                prob_lattice[lane] = ((rsum > 0.0f) ? (e / rsum) : 0.0f) * s_p_in_top;
            }
        }
    } else {
        __syncthreads();
        const int p = warp;
        const bool ok_p = (s_real_prev[p] != 0u);
        float vp_reg[8];
        if (ok_p) {
            if constexpr (Q4) {
                const uint8_t* prow = reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) s_tok_prev[p] * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) vp_reg[e] = df2_t16_q4_at(prow, lane * 8 + e) * s_hp[lane * 8 + e];
            } else {
                const uint16_t* prow = pred_cb + (size_t) s_tok_prev[p] * rank + lane * 8;
                if (bf16_aligned) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(prow);
                    const uint32_t u4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        vp_reg[e * 2] = __uint_as_float(u4[e] << 16) * s_hp[lane * 8 + e * 2];
                        vp_reg[e * 2 + 1] = __uint_as_float(u4[e] & 0xffff0000u) * s_hp[lane * 8 + e * 2 + 1];
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) vp_reg[e] = df2_t16_bf16(prow[e]) * s_hp[lane * 8 + e];
                }
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) vp_reg[e] = 0.0f;
        }
        for (int c = 0; c < 16; ++c) {
            const float dot = (ok_p && s_real_cur[c] != 0u) ? df2_cal_dot8<Q4>(vp_reg, &s_succ[c][0], lane) : 0.0f;
            if (lane == 0) {
                s_sc[p][c] = (ok_p && s_real_cur[c] != 0u) ? fmaf(beta, dot, s_unary[c]) : -INFINITY;
            }
        }
        __syncwarp();
        const bool ok_l = (lane < 16) && ok_p && (s_real_cur[lane] != 0u);
        const float sc_l = ok_l ? s_sc[p][lane] : -INFINITY;
        int valid = (ok_l && isfinite(sc_l)) ? 1 : 0;
        float mx = valid ? (sc_l * inv_tau) : -INFINITY;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mx, off);
            const int ovalid = __shfl_xor_sync(0xffffffffu, valid, off);
            if (ovalid && (!valid || ov > mx)) { mx = ov; valid = 1; }
        }
        const int any_v = __shfl_sync(0xffffffffu, valid, 0);
        const float rmx = __shfl_sync(0xffffffffu, mx, 0);
        const float e = (any_v && ok_l && isfinite(sc_l)) ? expf(sc_l * inv_tau - rmx) : 0.0f;
        float sum = (lane < 16) ? e : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        const float rsum = __shfl_sync(0xffffffffu, sum, 0);
        if (lane < 16) {
            prob_lattice[(size_t) (r * 16 + p) * 16u + lane] = ((rsum > 0.0f) ? (e / rsum) : 0.0f) * s_p_in_top;
        }
    }
}

// Single-CTA exact best-first Tree-16 selector consuming the precomputed probability lattice.
__global__ void __launch_bounds__(512, 1) df2_select_tree16_from_lattice_kernel(
    const float* __restrict__ unary,
    const int32_t* __restrict__ tok,
    const float* __restrict__ prob_lattice,
    int rows, int max_nodes,
    const int32_t* __restrict__ anchor_tok,
    float gamma,
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ out_parent,
    int32_t* __restrict__ out_depth,
    uint32_t* __restrict__ out_anc,
    float* __restrict__ out_reach) {
    __shared__ int32_t s_tok[14][16];
    __shared__ uint8_t s_real[14][16];
    __shared__ float s_p0[16];
    __shared__ float s_prob[13][16][16];

    __shared__ int32_t t_tok[16];
    __shared__ int32_t t_par[16];
    __shared__ int32_t t_dep[16];
    __shared__ uint32_t t_anc[16];
    __shared__ float t_reach[16];
    __shared__ int8_t t_cidx[16];
    __shared__ uint16_t t_exp[16];

    __shared__ uint8_t s_best_ok[16];
    __shared__ float s_best_sc[16];
    __shared__ int8_t s_best_c[16];
    __shared__ int32_t s_best_id[16];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int budget = (max_nodes < 2) ? 2 : (max_nodes > 16 ? 16 : max_nodes);
    const float g_clamped = fmaxf(0.1f, fminf(1.0f, gamma));

    const int total_cands = rows * 16;
    for (int idx = tid; idx < total_cands; idx += 512) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int32_t id = tok[idx];
        const float u = unary[idx];
        const bool ok = (id >= 0) && isfinite(u);
        s_tok[r][c] = ok ? id : 0;
        s_real[r][c] = ok ? 1u : 0u;
    }
    if (tid < 16) s_p0[tid] = prob_lattice[tid];
    const int pair_elems = (rows > 1) ? ((rows - 1) * 256) : 0;
    for (int idx = tid; idx < pair_elems; idx += 512) {
        const int r = idx >> 8;
        const int rem = idx & 255;
        s_prob[r][rem >> 4][rem & 15] = prob_lattice[256 + idx];
    }
    if (tid == 0) {
        t_tok[0] = *anchor_tok;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_anc[0] = 0u;
        t_reach[0] = 1.0f;
        t_cidx[0] = -1;
        t_exp[0] = 0u;
    }
    if (warp == 0 && lane >= 1 && lane < 16) {
        t_tok[lane] = 0;
        t_par[lane] = 0;
        t_dep[lane] = rows;
        t_anc[lane] = 1u;
        t_reach[lane] = 0.0f;
        t_cidx[lane] = -1;
        t_exp[lane] = 0u;
    }
    __syncthreads();

    for (int step = 1; step < budget; ++step) {
        if (warp < step) {
            const int u = warp;
            const int d = t_dep[u];
            const int pc = (int) t_cidx[u];
            const bool parent_ok = (d < rows) && (d == 0 || (pc >= 0 && s_real[d - 1][pc] != 0u));
            int my_ok = 0;
            float my_sc = -1.0f;
            int my_c = 16;
            int32_t my_id = 0x7fffffff;
            if (parent_ok && lane < 16) {
                const int c = lane;
                if ((((t_exp[u] >> c) & 1u) == 0u) && (s_real[d][c] != 0u)) {
                    const int32_t cid = s_tok[d][c];
                    bool dup = false;
                    for (int v = u + 1; v < step; ++v) {
                        if (t_par[v] == u && t_tok[v] == cid) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        const float tr = ((d == 0) ? s_p0[c] : s_prob[d - 1][pc][c]) * g_clamped;
                        my_ok = 1;
                        my_sc = t_reach[u] * tr;
                        my_c = c;
                        my_id = cid;
                    }
                }
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int o_ok = __shfl_xor_sync(0xffffffffu, my_ok, off);
                const float o_sc = __shfl_xor_sync(0xffffffffu, my_sc, off);
                const int o_c = __shfl_xor_sync(0xffffffffu, my_c, off);
                const int32_t o_id = __shfl_xor_sync(0xffffffffu, my_id, off);
                if (o_ok && (!my_ok || o_sc > my_sc ||
                             (o_sc == my_sc && (o_id < my_id || (o_id == my_id && o_c < my_c))))) {
                    my_ok = 1;
                    my_sc = o_sc;
                    my_c = o_c;
                    my_id = o_id;
                }
            }
            if (lane == 0) {
                s_best_ok[u] = (uint8_t) my_ok;
                s_best_sc[u] = my_sc;
                s_best_c[u] = (int8_t) (my_ok ? my_c : -1);
                s_best_id[u] = my_id;
            }
        }
        __syncthreads();
        if (warp == 0) {
            int u_ok = (lane < step) ? (int) s_best_ok[lane] : 0;
            float u_sc = u_ok ? s_best_sc[lane] : -1.0f;
            int u_idx = lane;
            int32_t u_id = u_ok ? s_best_id[lane] : 0x7fffffff;
            int u_c = u_ok ? (int) s_best_c[lane] : -1;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int o_ok = __shfl_xor_sync(0xffffffffu, u_ok, off);
                const float o_sc = __shfl_xor_sync(0xffffffffu, u_sc, off);
                const int o_idx = __shfl_xor_sync(0xffffffffu, u_idx, off);
                const int32_t o_id = __shfl_xor_sync(0xffffffffu, u_id, off);
                const int o_c = __shfl_xor_sync(0xffffffffu, u_c, off);
                if (o_ok && (!u_ok || o_sc > u_sc ||
                             (o_sc == u_sc && (o_idx < u_idx || (o_idx == u_idx && o_id < u_id))))) {
                    u_ok = 1;
                    u_sc = o_sc;
                    u_idx = o_idx;
                    u_id = o_id;
                    u_c = o_c;
                }
            }
            if (lane == 0) {
                if (!u_ok) {
                    t_tok[step] = t_tok[0];
                    t_par[step] = 0;
                    t_dep[step] = rows;
                    t_anc[step] = 1u;
                    t_reach[step] = 0.0f;
                    t_cidx[step] = -1;
                    t_exp[step] = 0u;
                } else {
                    t_tok[step] = u_id;
                    t_par[step] = u_idx;
                    t_dep[step] = t_dep[u_idx] + 1;
                    t_anc[step] = t_anc[u_idx] | (1u << u_idx);
                    t_reach[step] = u_sc;
                    t_cidx[step] = (int8_t) u_c;
                    t_exp[u_idx] = (uint16_t) (t_exp[u_idx] | (uint16_t(1u) << u_c));
                    t_exp[step] = 0u;
                }
            }
        }
        __syncthreads();
    }

    if (tid < budget) {
        out_tok[tid] = t_tok[tid];
        out_parent[tid] = t_par[tid];
        out_depth[tid] = t_dep[tid];
        out_anc[tid] = t_anc[tid];
        out_reach[tid] = t_reach[tid];
    }
}
#endif  // STRATA_RTX30_CUDA
}  // namespace
