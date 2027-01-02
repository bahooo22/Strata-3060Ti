// qsa: qsa_select_lsa_lsa_kernel.cuh - the LSA score kernel

#pragma once

#if defined(__HIPCC__)
// STRATA_R9700_Q4 (gfx1201): Fused FP16 WMMA shortlist scan (0 HBM score matrix writes! 25x less VRAM traffic at 128K!).
// Exact 32,768 B LDS -> 2 CTAs/CU, 8 B-waves x 2 Q-tiles, filters score >= theta[qi] in registers via 16-lane ballot.
__global__ void __launch_bounds__(256, 2)
k_qsa_wmma_shortlist_r9700(const _Float16* __restrict__ pooled_f16, const float* __restrict__ dead,
                           const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                           int64_t nq, int64_t max_blocks, int64_t reach,
                           const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                           int32_t* __restrict__ shortlist_cnt) {
#if STRATA_SEL_GFX12
    __shared__ __align__(16) _Float16 sq[IDX_HEADS][WQT_R97][IDX_DIM];   // exact 32,768 B -> 2 CTAs/CU!
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.x * WQT_R97;

    const int64_t qi_l = q0 + lane;
    int nb_ql = 0, nkv_ql = 0, width_ql = 0;
    float th_ql = FLT_MAX;
    if (qi_l < nq) {
        const int32_t* st = steps + qi_l * kStepCount;
        nkv_ql = st[kStepNKv];
        nb_ql = st[kStepNBid];
        width_ql = st[kStepWidth];
        th_ql = theta[qi_l];
    }
    const bool sparse_l = (qi_l < nq) && (nkv_ql > width_ql);
    int hi_nbid = sparse_l ? nb_ql : 0;
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 1));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 2));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 4));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 8));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 16));
    const int64_t b_first = (int64_t) blockIdx.y * WITER_R97 * 8 * 16;
    if (hi_nbid <= 0 || b_first >= reach || b_first >= hi_nbid) return;

    // blockIdx.y == 0 also scores and appends the unfinished tail block n_bid (+1e9f) for each sparse query in [q0..q0+31]
    if (blockIdx.y == 0) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int r = warp; r < WQT_R97; r += 8) {
            const int64_t qi = q0 + r;
            const int nkv_r = __shfl_sync(0xffffffffu, nkv_ql, r);
            const int wid_r = __shfl_sync(0xffffffffu, width_ql, r);
            const int nbid_r = __shfl_sync(0xffffffffu, nb_ql, r);
            if (qi < nq && nkv_r > wid_r && (nkv_r % R) != 0 && nbid_r < max_blocks) {
                const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
                float score = 0.0f;
#pragma unroll
                for (int ih = 0; ih < IDX_HEADS; ++ih) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qb + ih * IDX_DIM);
                    float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                    if (d > 0.0f) score += d;
                }
                if (lane == 0) {
                    score += 1e9f;
                    const int pos = atomicAdd(&shortlist_cnt[qi], 1);
                    if (pos < kLsaShortlistCap) {
                        shortlist[qi * kLsaShortlistCap + pos] =
                            ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) nbid_r);
                    }
                }
            }
        }
    }

    for (int i = t; i < WQT_R97 * IDX_HEADS * (IDX_DIM / 8); i += 256) {
        const int row = i / (IDX_DIM / 8), c8 = i % (IDX_DIM / 8);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) {
            const float4* qp = reinterpret_cast<const float4*>(q_idx + ((q0 + qr) * IDX_HEADS + h) * IDX_DIM + c8 * 8);
            v0 = qp[0];
            v1 = qp[1];
        }
        sel_h8 hv;
        hv[0] = (_Float16) fminf(fmaxf(v0.x, -65504.f), 65504.f);
        hv[1] = (_Float16) fminf(fmaxf(v0.y, -65504.f), 65504.f);
        hv[2] = (_Float16) fminf(fmaxf(v0.z, -65504.f), 65504.f);
        hv[3] = (_Float16) fminf(fmaxf(v0.w, -65504.f), 65504.f);
        hv[4] = (_Float16) fminf(fmaxf(v1.x, -65504.f), 65504.f);
        hv[5] = (_Float16) fminf(fmaxf(v1.y, -65504.f), 65504.f);
        hv[6] = (_Float16) fminf(fmaxf(v1.z, -65504.f), 65504.f);
        hv[7] = (_Float16) fminf(fmaxf(v1.w, -65504.f), 65504.f);
        *reinterpret_cast<sel_h8*>(&sq[h][qr][(c8 ^ (qr & 7)) * 8]) = hv;
    }
    __syncthreads();

    const int l16_swz = l16 & 7;
    const bool has_q1 = (q0 + 16) < nq;
    const uint32_t l16_mask = (1u << l16) - 1u;
    const int nb_eff_ql = sparse_l ? nb_ql : 0;

    for (int it = 0; it < WITER_R97; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.y * WITER_R97 + it) * 8 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;
        const int64_t row = b0 + l16;
        const bool rv = row < reach && row < hi_nbid && row < max_blocks;
        const _Float16* kp = pooled_f16 + (rv ? row : 0) * IDX_DIM + 8 * g;
        sel_f8 acc0[IDX_HEADS], acc1[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            acc0[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc1[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
#pragma unroll 1
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            sel_h8 Bh_k = sel_h8{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (rv) Bh_k = *reinterpret_cast<const sel_h8*>(kp + kk * 16);
            const int c8 = ((2 * kk + g) ^ l16_swz) * 8;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_h8 Ah0 = *reinterpret_cast<const sel_h8*>(&sq[h][l16][c8]);
                acc0[h] = wmma_f16(Ah0, Bh_k, acc0[h]);
                if (has_q1) {
                    const sel_h8 Ah1 = *reinterpret_cast<const sel_h8*>(&sq[h][16 + l16][c8]);
                    acc1[h] = wmma_f16(Ah1, Bh_k, acc1[h]);
                }
            }
        }
        const int64_t b = b0 + l16;
        const bool b_ok = (b < max_blocks) && (b < hi_nbid);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qr = 8 * g + i;
            const int nb_r = __shfl_sync(0xffffffffu, nb_eff_ql, qr);
            const float th_r = __shfl_sync(0xffffffffu, th_ql, qr);
            const int64_t qi = q0 + qr;
            float score = 0.0f;
            const bool valid = b_ok && (qi < nq) && (b < nb_r);
            if (valid) {
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc0[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
            }
            const bool keep = valid && (score >= th_r);
            const uint32_t m32 = __ballot_sync(0xffffffffu, keep);
            const uint32_t m16 = (g == 0) ? (m32 & 0xffffu) : (m32 >> 16);
            if (m16 != 0u) {
                const int n_surv = __popc(m16);
                const int rank = __popc(m16 & l16_mask);
                int base = 0;
                if (l16 == 0) base = atomicAdd(&shortlist_cnt[qi], n_surv);
                base = __shfl_sync(0xffffffffu, base, g * 16);
                if (keep && base + rank < kLsaShortlistCap) {
                    shortlist[qi * kLsaShortlistCap + base + rank] =
                        ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
                }
            }
        }
        if (has_q1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qr = 16 + 8 * g + i;
                const int nb_r = __shfl_sync(0xffffffffu, nb_eff_ql, qr);
                const float th_r = __shfl_sync(0xffffffffu, th_ql, qr);
                const int64_t qi = q0 + qr;
                float score = 0.0f;
                const bool valid = b_ok && (qi < nq) && (b < nb_r);
                if (valid) {
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc1[h][i];
                        score += d > 0.0f ? d : 0.0f;
                    }
                }
                const bool keep = valid && (score >= th_r);
                const uint32_t m32 = __ballot_sync(0xffffffffu, keep);
                const uint32_t m16 = (g == 0) ? (m32 & 0xffffu) : (m32 >> 16);
                if (m16 != 0u) {
                    const int n_surv = __popc(m16);
                    const int rank = __popc(m16 & l16_mask);
                    int base = 0;
                    if (l16 == 0) base = atomicAdd(&shortlist_cnt[qi], n_surv);
                    base = __shfl_sync(0xffffffffu, base, g * 16);
                    if (keep && base + rank < kLsaShortlistCap) {
                        shortlist[qi * kLsaShortlistCap + base + rank] =
                            ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
                    }
                }
            }
        }
    }
#else
    (void) pooled_f16; (void) dead; (void) q_idx; (void) steps; (void) nq; (void) max_blocks;
    (void) reach; (void) theta; (void) shortlist; (void) shortlist_cnt;
    __trap();
#endif
}
#endif


