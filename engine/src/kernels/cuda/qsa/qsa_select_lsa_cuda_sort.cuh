// qsa: qsa_select_lsa_cuda_sort.cuh - CUDA bitonic sort helpers and kernel

#pragma once

#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
// K4 (STRATA_QSA_SELECT_H16, sm_80+): 2x-3x less HBM traffic for QSA selection at 524K depth!
//   1. pooled_to_f16_cuda_kernel converts pooled[0..layer_active_max) FP32->FP16 ONCE per QSA layer into tail of sel_scores.
//   2. block_scores_tc_v2_h16_cuda_kernel (256 threads = 2 query halves x 4 heads, TCF_QT=64 -> 4x less pooled DRAM reads
//      than FP32 TCF_QT=32, 0 FP32->FP16 converts inside tile loop, writes uint16_t FP16 scores -> 2x less write BW).
//   3. block_topk_wide_h16_cuda_kernel (4 CTAs/SM, uint4 = 8 FP16 scores/load, 4-way privatized 996-bin hist + zero-skip).
__device__ __forceinline__ void w2_bitonic_sort_u32_cuda(uint32_t* arr, int n_pow2, int t, int nt) {
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n_pow2; i += nt) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a = arr[i], b = arr[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((a > b) == asc) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint16_t score_to_h16_cuda(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 65504.0f) return 0x7bffu;
    return __half_as_ushort(__float2half_rn(s));
}

__global__ void __launch_bounds__(256)
pooled_to_f16_cuda_kernel(const float* __restrict__ src, uint32_t* __restrict__ dst, int64_t n_vec8) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vec8) return;
    const float4 v0 = reinterpret_cast<const float4*>(src)[2 * i + 0];
    const float4 v1 = reinterpret_cast<const float4*>(src)[2 * i + 1];
    const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
    const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
    const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
    const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
    uint4 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&h0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&h1);
    out_v.z = *reinterpret_cast<const uint32_t*>(&h2);
    out_v.w = *reinterpret_cast<const uint32_t*>(&h3);
    reinterpret_cast<uint4*>(dst)[i] = out_v;
}

constexpr int TCF_QT64 = 64;
struct SmemTcV2H16Cuda {
    uint32_t sK[TCF_NB][IDX_DIM / 2];              //  8,192 B (packed f16x2, XOR-swizzled by (r & 7) << 2)
    float red[2][IDX_HEADS][TCF_QT][TCF_NB + 4];   // 36,864 B -> total 44 KiB <= 48 KiB static SMEM (2 CTAs/SM = 88 KiB!)
};

__global__ void __launch_bounds__(256, 1)  // (256, 2) caps 128 regs -> 8 B spills on CUDA 13.1 sm_86/89; this compiles 146 regs spill-free
block_scores_tc_v2_h16_cuda_kernel(const uint32_t* __restrict__ pooled_f16, const float* __restrict__ q_idx,
                                   const int32_t* __restrict__ steps, int64_t nq, int64_t sc_ld, int64_t reach,
                                   uint16_t* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled_f16; (void) q_idx; (void) steps; (void) nq; (void) sc_ld; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2H16Cuda U;
    __shared__ int s_hi_nbid[2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int qh = warp >> 2;          // 0 or 1 (which 32-query half)
    const int h = warp & 3;            // head 0..3
    const int gid = lane >> 2, tig = lane & 3;
    const int64_t q0_blk = (int64_t) blockIdx.x * TCF_QT64;
    const int64_t q0 = q0_blk + (int64_t) qh * TCF_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TCF_ITER * TCF_NB;

    const int64_t qi_l = q0 + lane;
    const bool valid_l = qi_l < nq;
    const int my_nkv = valid_l ? steps[qi_l * kStepCount + kStepNKv] : 0;
    const int my_nbid = valid_l ? steps[qi_l * kStepCount + kStepNBid] : 0;
    const int my_w = valid_l ? steps[qi_l * kStepCount + kStepWidth] : 0;
    const bool sparse_l = valid_l && (my_nkv > my_w);
    const int my_eff_nbid = sparse_l ? my_nbid : 0;

    // blockIdx.y == 0 writes the unfinished tail block sentinel 0x7c00 (+inf FP16) for each sparse query
    if (blockIdx.y == 0 && h == 0 && sparse_l && (my_nkv - my_nbid * R) > 0 && my_nbid < sc_ld) {
        out[qi_l * sc_ld + my_nbid] = 0x7c00u;
    }

    int hi_half = my_eff_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_half = max(hi_half, __shfl_xor_sync(0xffffffffu, hi_half, o));
    if (h == 0 && lane == 0) s_hi_nbid[qh] = hi_half;
    __syncthreads();
    const int hi_nbid = max(s_hi_nbid[0], s_hi_nbid[1]);
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < reach ? (int64_t) hi_nbid : reach;

    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            aq[m][s][0] = pack_f16x2<false>(va0.x, va0.y);
            aq[m][s][1] = pack_f16x2<false>(vb0.x, vb0.y);
            aq[m][s][2] = pack_f16x2<false>(va1.x, va1.y);
            aq[m][s][3] = pack_f16x2<false>(vb1.x, vb1.y);
        }
    }

    for (int it = 0; it < TCF_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TCF_ITER + it) * TCF_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
#pragma unroll 1
        for (int i = t; i < TCF_NB * (IDX_DIM / 4); i += 256) {
            const int r = i >> 5, c = i & 31;
            uint2 v = make_uint2(0u, 0u);
            if (b0 + r < b_lim) v = reinterpret_cast<const uint2*>(pooled_f16 + (b0 + r) * (IDX_DIM / 2))[c];
            const int col_swz = (2 * c) ^ ((r & 7) << 2);
            *reinterpret_cast<uint2*>(&U.sK[r][col_swz]) = v;
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            float acc[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int swz = gid << 2;
                const int c0 = (8 * s + tig) ^ swz;
                const int c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t* kr = &U.sK[n * 8 + gid][0];
                    const uint32_t k0 = kr[c0], k1 = kr[c1];
                    mma_f16_k16<false>(acc[n], aq[m][s][0], aq[m][s][1], aq[m][s][2], aq[m][s][3], k0, k1);
                }
            }
            const int rbase = m * 16;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = n * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&U.red[qh][h][rbase + gid][c]) =
                    make_float2(fmaxf(acc[n][0], 0.0f), fmaxf(acc[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[qh][h][rbase + gid + 8][c]) =
                    make_float2(fmaxf(acc[n][2], 0.0f), fmaxf(acc[n][3], 0.0f));
            }
        }
        __syncthreads();
        const int lt = t & 127;
        for (int e = lt; e < TCF_QT * TCF_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_eff_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= sc_ld) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[qh][h2][r][c];
            out[qi * sc_ld + b] = score_to_h16_cuda(score);
        }
    }
#endif
}

struct alignas(16) H16TopkSmemCuda {
    union {
        int hist[4][996];
        struct {
            uint16_t ckey[2048];
            int32_t  cidx[2048];
            uint32_t win[640];
        } p2;
    } u;
};

__global__ void __launch_bounds__(256, 4)
block_topk_wide_h16_cuda_kernel(const uint16_t* __restrict__ scores, const int32_t* __restrict__ steps,
                                int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ H16TopkSmemCuda S;
    __shared__ int s_h32[32];
    __shared__ int s_wscan[8];
    __shared__ int s_d0, s_above0, s_eq0, s_n_gt, s_n_cand, s_n_eq, s_sub_d, s_sub_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }
    const uint16_t* sc = scores + qi * max_blocks;
    const int w_tail = (int) (n_kv - n_bid * R);
    const int64_t nb_valid = w_tail > 0 ? (n_bid + 1) : n_bid;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : w_tail; };

    const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
    int64_t lead = (int64_t) (((16u - (unsigned) (addr & 15u)) >> 1) & 7u);
    if (lead > nb_valid) lead = nb_valid;
    const int64_t n8 = (nb_valid - lead) >> 3;
    const int64_t tail0 = lead + (n8 << 3);
    const uint4* sc8 = reinterpret_cast<const uint4*>(sc + lead);

#pragma unroll
    for (int i = t; i < 3984; i += 256) (&S.u.hist[0][0])[i] = 0;
    __syncthreads();

    int* const my_h = S.u.hist[warp & 3];
    int zcnt = 0;
    auto add_pair = [&](uint32_t w) {
        if (w == 0u) { zcnt += 2 * R; return; }
        const uint32_t b0 = min((w & 0x7fffu) >> 5, 995u);
        const uint32_t b1 = min(((w >> 16) & 0x7fffu) >> 5, 995u);
        if (b0 == b1) {
            if (b0 == 0u) zcnt += 2 * R; else atomicAdd(&my_h[b0], 2 * R);
        } else {
            if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
            if (b1 == 0u) zcnt += R; else atomicAdd(&my_h[b1], R);
        }
    };
    if (t < lead) {
        const uint32_t b0 = min(((uint32_t) sc[t] & 0x7fffu) >> 5, 995u);
        if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
    }
    for (int64_t i = t; i < n8; i += 256) {
        const uint4 v = sc8[i];
        if ((v.x | v.y | v.z | v.w) == 0u) {
            zcnt += 8 * R;
        } else {
            add_pair(v.x);
            add_pair(v.y);
            add_pair(v.z);
            add_pair(v.w);
        }
    }
    if (tail0 + t < nb_valid) {
        const uint32_t b0 = min(((uint32_t) sc[tail0 + t] & 0x7fffu) >> 5, 995u);
        if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
    }
    if (zcnt > 0) atomicAdd(&my_h[0], zcnt);
    if (t == 0 && w_tail > 0 && w_tail < R) {
        atomicAdd(&S.u.hist[0][min(((uint32_t) sc[n_bid] & 0x7fffu) >> 5, 995u)], w_tail - R);
    }
    __syncthreads();

    int local = 0;
    int bc[4] = {0, 0, 0, 0};
    const int base_desc = 995 - 4 * t;
    if (t < 249) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int bin = base_desc - j;
            bc[j] = (S.u.hist[0][bin] + S.u.hist[1][bin]) + (S.u.hist[2][bin] + S.u.hist[3][bin]);
            local += bc[j];
        }
    }
    int x = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wscan[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) prev += s_wscan[w2];
    const int bef = prev + x - local, aft = prev + x;
    if (bef < width && (aft >= width || t == 255)) {
        int cum = bef, found = base_desc - 3, f_bef = cum, f_cnt = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int bin = base_desc - j;
            const int cnt = bc[j];
            if (cum + cnt >= width) { found = bin; f_bef = cum; f_cnt = cnt; break; }
            cum += cnt;
        }
        s_d0 = found; s_above0 = f_bef; s_eq0 = f_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const uint32_t d0_sh = d0 << 5;
    const uint32_t d0_hi = (d0 + 1u) << 5;
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    uint32_t u_thr = 0u;
    int above_thr = above0;
    bool used_smem_cand = (width <= 2048) && (eq0 <= 2048 * R);
    if (used_smem_cand) {
        if (t == 0) { s_n_gt = 0; s_n_cand = 0; s_n_eq = 0; }
        __syncthreads();
        auto push_u = [&](int64_t b, uint32_t u) {
            if (u >= d0_hi) {
                const int p = atomicAdd(&s_n_gt, 1);
                if (p < 640) S.u.p2.win[p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
            } else {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < 2048) { S.u.p2.ckey[p] = (uint16_t) u; S.u.p2.cidx[p] = (int32_t) b; }
            }
        };
        auto check_pair = [&](int64_t b, uint32_t w) {
            const uint32_t u0 = w & 0xffffu, u1 = w >> 16;
            if (u0 >= d0_sh) push_u(b, u0);
            if (u1 >= d0_sh) push_u(b + 1, u1);
        };
        if (t < lead) { const uint32_t u = sc[t]; if (u >= d0_sh) push_u(t, u); }
        for (int64_t i = t; i < n8; i += 256) {
            const uint4 v = sc8[i];
            const int64_t b = lead + (i << 3);
            check_pair(b + 0, v.x);
            check_pair(b + 2, v.y);
            check_pair(b + 4, v.z);
            check_pair(b + 6, v.w);
        }
        if (tail0 + t < nb_valid) { const uint32_t u = sc[tail0 + t]; if (u >= d0_sh) push_u(tail0 + t, u); }
        __syncthreads();

        const int n_cand = s_n_cand;
        if (n_cand <= 2048 && s_n_gt <= 640) {
            if (t < 32) s_h32[t] = 0;
            __syncthreads();
            for (int i = t; i < n_cand; i += 256) atomicAdd(&s_h32[S.u.p2.ckey[i] & 31u], weight(S.u.p2.cidx[i]));
            __syncthreads();
            if (t == 0) {
                int cum = above0, sd = 0;
                for (int d = 31; d >= 0; --d) {
                    if (cum + s_h32[d] >= width) { sd = d; break; }
                    cum += s_h32[d];
                }
                s_sub_d = sd; s_sub_above = cum;
            }
            __syncthreads();
            u_thr = d0_sh | (uint32_t) s_sub_d;
            above_thr = s_sub_above;
            const int eq_budget = width - above_thr;
            for (int i = t; i < n_cand; i += 256) {
                const uint32_t k = S.u.p2.ckey[i];
                if (k > u_thr) {
                    const int p = atomicAdd(&s_n_gt, 1);
                    if (p < 640) S.u.p2.win[p] = ((uint32_t) S.u.p2.cidx[i] << 3) | (uint32_t) weight(S.u.p2.cidx[i]);
                } else if (k == u_thr) {
                    atomicAdd(&s_n_eq, 1);
                }
            }
            __syncthreads();
            const int n_gt_all = s_n_gt, n_eq_all = s_n_eq;
            if (n_gt_all + n_eq_all <= 640) {
                if (n_eq_all > 0 && eq_budget > 0) {
                    __syncthreads();
                    if (t == 0) s_n_eq = 0;
                    __syncthreads();
                    for (int i = t; i < n_cand; i += 256) {
                        if (S.u.p2.ckey[i] == u_thr) {
                            const int p = atomicAdd(&s_n_eq, 1);
                            S.u.p2.win[n_gt_all + p] = ((uint32_t) S.u.p2.cidx[i] << 3) | (uint32_t) weight(S.u.p2.cidx[i]);
                        }
                    }
                    __syncthreads();
                    int eq_p2 = 1; while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += 256)
                        reinterpret_cast<uint32_t*>(S.u.p2.cidx)[i] = (i < n_eq_all) ? S.u.p2.win[n_gt_all + i] : 0xffffffffu;
                    __syncthreads();
                    w2_bitonic_sort_u32_cuda(reinterpret_cast<uint32_t*>(S.u.p2.cidx), eq_p2, t, 256);
                    if (t == 0) {
                        int rem = eq_budget, added = 0;
                        for (int i = 0; i < n_eq_all && rem > 0; ++i) {
                            const uint32_t ent = reinterpret_cast<uint32_t*>(S.u.p2.cidx)[i];
                            const int w = (int) (ent & 7u), tk = rem < w ? rem : w;
                            S.u.p2.win[n_gt_all + added] = (ent & ~7u) | (uint32_t) tk;
                            rem -= tk; ++added;
                        }
                        s_n_gt = n_gt_all + added;
                    }
                    __syncthreads();
                }
                const int n_win = s_n_gt;
                int wp2 = 1; while (wp2 < n_win) wp2 <<= 1;
                uint32_t* sort_win = reinterpret_cast<uint32_t*>(S.u.p2.cidx);
                for (int i = t; i < wp2; i += 256) sort_win[i] = (i < n_win) ? S.u.p2.win[i] : 0xffffffffu;
                __syncthreads();
                w2_bitonic_sort_u32_cuda(sort_win, wp2, t, 256);
                int base_off = 0;
                for (int blk0 = 0; blk0 < n_win; blk0 += 256) {
                    const int idx = blk0 + t;
                    const int c0 = idx < n_win ? (int) (sort_win[idx] & 7u) : 0;
                    int p0 = c0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(0xffffffffu, p0, o);
                        if (lane >= o) p0 += y;
                    }
                    if (lane == 31) s_wscan[warp] = p0;
                    __syncthreads();
                    int wp = 0;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) wp += s_wscan[w2];
                    const int off = base_off + wp + p0 - c0;
                    if (t == 255) s_sub_above = base_off + wp + p0;
                    __syncthreads();
                    base_off = s_sub_above;
                    if (idx < n_win) {
                        const int32_t b = (int32_t) (sort_win[idx] >> 3);
                        for (int c = 0; c < c0; ++c) out[off + c] = b * R + c;
                    }
                    __syncthreads();
                }
                return;
            }
        }
    }

    if (t < 32) s_h32[t] = 0;
    __syncthreads();
    for (int64_t b = t; b < nb_valid; b += 256) {
        const uint16_t u = sc[b];
        if ((uint32_t) (u >> 5) == d0) atomicAdd(&s_h32[u & 31u], weight(b));
    }
    __syncthreads();
    if (t == 0) {
        int cum = above0, sd = 0;
        for (int d = 31; d >= 0; --d) {
            if (cum + s_h32[d] >= width) { sd = d; break; }
            cum += s_h32[d];
        }
        s_sub_d = sd; s_sub_above = cum;
    }
    __syncthreads();
    u_thr = d0_sh | (uint32_t) s_sub_d;
    int eq_rem = width - s_sub_above;
    int out_pos = 0;
    for (int64_t base = 0; base < nb_valid; base += 256) {
        const int64_t b = base + t;
        const uint16_t u = b < nb_valid ? sc[b] : 0u;
        const bool is_gt = (b < nb_valid) && (u > u_thr);
        const bool is_eq = (b < nb_valid) && (u == u_thr);
        const int w = b < nb_valid ? weight(b) : 0;
        int e_ex = is_eq ? w : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, e_ex, o);
            if (lane >= o) e_ex += y;
        }
        if (lane == 31) s_wscan[warp] = e_ex;
        __syncthreads();
        int e_wp = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) e_wp += s_wscan[w2];
        const int eq_bef = e_wp + e_ex - (is_eq ? w : 0);
        const int eq_tot = e_wp + e_ex;
        if (t == 255) s_n_eq = eq_tot;
        __syncthreads();
        const int take_eq = (is_eq && eq_bef < eq_rem) ? min(w, eq_rem - eq_bef) : 0;
        const int take = is_gt ? w : take_eq;
        int p_ex = take;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, p_ex, o);
            if (lane >= o) p_ex += y;
        }
        if (lane == 31) s_wscan[warp] = p_ex;
        __syncthreads();
        int p_wp = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) p_wp += s_wscan[w2];
        const int my_off = out_pos + p_wp + p_ex - take;
        if (t == 255) s_n_gt = out_pos + p_wp + p_ex;
        __syncthreads();
        for (int c = 0; c < take; ++c) out[my_off + c] = (int32_t) (b * R + c);
        out_pos = s_n_gt;
        eq_rem = max(0, eq_rem - s_n_eq);
        __syncthreads();
    }
}


bool qsa_select_h16_cuda_enabled() {
    auto flag_on = [](const char* k) -> bool {
        const char* v = std::getenv(k);
        return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
    };
    if (flag_on("STRATA_EXACT")) return false;
    const char* v = std::getenv("STRATA_QSA_SELECT_H16");
    return v && v[0] && flag_on("STRATA_QSA_SELECT_H16");
}
#endif


// without full sort (SORT_OUT=false in fast mode; SORT_OUT=true in exact mode sorts only the <=513 winning block IDs).
