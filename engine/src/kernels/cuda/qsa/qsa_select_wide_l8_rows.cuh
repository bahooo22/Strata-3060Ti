// qsa: wide-l8 dot helpers, the wide-l8 block-scores kernel and the slots/rows/smem/slot_groups score kernels

#pragma once

__device__ __forceinline__ float wide_l8_part4(const float4 k4, const float4 q4) {
    return k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
}

__device__ __forceinline__ float wide_l8_dot4_rs(const float4* row_k, const float4 qv[IDX_HEADS][4],
                                                 int k8, bool hi4, bool hi2) {
    const float4 k0 = row_k[k8 + 0], k1 = row_k[k8 + 16];
    const float4 k2 = row_k[k8 + 8], k3 = row_k[k8 + 24];
    float d[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h)
        d[h] = (wide_l8_part4(k0, qv[h][0]) + wide_l8_part4(k1, qv[h][1])) +
               (wide_l8_part4(k2, qv[h][2]) + wide_l8_part4(k3, qv[h][3]));
    float r2[2];
    r2[0] = (hi4 ? d[2] : d[0]) + __shfl_xor_sync(0xffffffffu, hi4 ? d[0] : d[2], 4);
    r2[1] = (hi4 ? d[3] : d[1]) + __shfl_xor_sync(0xffffffffu, hi4 ? d[1] : d[3], 4);
    float r = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    r += __shfl_xor_sync(0xffffffffu, r, 1);
    const float s1 = __shfl_xor_sync(0xffffffffu, r, 2);
    const float s2 = __shfl_xor_sync(0xffffffffu, r, 4);
    const float s3 = __shfl_xor_sync(0xffffffffu, r, 6);
    float score = 0.0f;
    score += r > 0.0f ? r : 0.0f;
    score += s1 > 0.0f ? s1 : 0.0f;
    score += s2 > 0.0f ? s2 : 0.0f;
    score += s3 > 0.0f ? s3 : 0.0f;
    return score;
}

// Wide decode windows (nq = 9..64, no active_blocks): single-pass L=8 lanes/query scorer reading idx_pooled ONCE
// across all nq <= CTA_Q queries (CTA_Q=32/256 thr for nq<=32, CTA_Q=64/512 thr for nq=33..64), with inline tail
// block handling, coalesced output stores, and pure __shfl_xor_sync reduce-scatter (wave32 + wave64 safe).
// Preserves exact 0-ULP bit-for-bit FP32 reduction tree of block_scores_kernel / block_scores_multi_kernel.
template <int CTA_Q, int TS_KB>
__global__ void __launch_bounds__(CTA_Q * 8, 1) block_scores_wide_l8_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int nq_total, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    constexpr int NTHREADS = CTA_Q * 8;
    __shared__ __align__(16) float4 ks[TS_KB][IDX_DIM / 4];
    __shared__ __align__(16) float4 s_dead[IDX_DIM / 4];
    __shared__ float so[CTA_Q][TS_KB + 1];
    __shared__ int64_t s_nbid[CTA_Q], s_nkv[CTA_Q];

    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int ql = t >> 3;        // 0 .. CTA_Q - 1 (4 queries per 32-lane warp)
    const int k8 = lane & 7;      // 0 .. 7 (one eighth of IDX_DIM/4 = 32 float4s)
    const int q0 = (int) blockIdx.y * CTA_Q;
    const int nq_cta = nq_total - q0 < CTA_Q ? (nq_total - q0) : CTA_Q;
    if (nq_cta <= 0) return;

    if (t < nq_cta) {
        s_nkv[t] = steps[(int64_t) (q0 + t) * kStepCount + kStepNKv];
        s_nbid[t] = steps[(int64_t) (q0 + t) * kStepCount + kStepNBid];
    }
    __syncthreads();

    int64_t top = -1;
    int64_t min_nbid = s_nbid[0];
    for (int i = 0; i < nq_cta; ++i) {
        if (s_nbid[i] > top) top = s_nbid[i];
        if (s_nbid[i] < min_nbid) min_nbid = s_nbid[i];
    }
    const int64_t b_start = (int64_t) blockIdx.x * TS_KB;
    if (early_exit && (b_start > top || b_start >= max_blocks)) return;

    // Each lane k8 holds float4 indices {k8, k8+16, k8+8, k8+24}, matching xor-16 then xor-8 levels identically.
    constexpr int QG4[4] = {0, 16, 8, 24};
    float4 qv[IDX_HEADS][4];
    {
        const int64_t qi = (int64_t) q0 + (ql < nq_cta ? ql : 0);
        const float4* src = reinterpret_cast<const float4*>(q_idx + qi * (int64_t) (IDX_HEADS * IDX_DIM));
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
            for (int m = 0; m < 4; ++m)
                qv[h][m] = src[h * (IDX_DIM / 4) + k8 + QG4[m]];
    }
    if (b_start > top || b_start >= max_blocks) return;

    const bool hi4 = (k8 & 4) != 0;
    const bool hi2 = (k8 & 2) != 0;
    const int64_t q_nbid = (ql < nq_cta) ? s_nbid[ql] : -1;
    const int64_t q_nkv = (ql < nq_cta) ? s_nkv[ql] : 0;
    const int64_t b_limit = (top + 1 < max_blocks) ? (top + 1) : max_blocks;
    const int64_t stride = (int64_t) gridDim.x * TS_KB;

    for (int64_t b0 = b_start; b0 < b_limit; b0 += stride) {
        const int64_t rem = b_limit - b0;
        const int cur_nb = rem < TS_KB ? (int) rem : TS_KB;
        const int tot = cur_nb * (IDX_DIM / 4);
        for (int i = t; i < tot; i += NTHREADS) {
            const int jb = i >> 5, c = i & 31;
            ks[jb][c] = reinterpret_cast<const float4*>(pooled + (b0 + jb) * (int64_t) IDX_DIM)[c];
        }
        const bool has_tail = (min_nbid < b0 + cur_nb && top >= b0);
        if (has_tail && t < (IDX_DIM / 4)) {
            s_dead[t] = reinterpret_cast<const float4*>(dead)[t];
        }
        __syncthreads();

#pragma unroll 2
        for (int j = 0; j < cur_nb; ++j) {
            const float score = wide_l8_dot4_rs(ks[j], qv, k8, hi4, hi2);
            if (k8 == 0 && ql < nq_cta) so[ql][j] = score;
        }
        if (has_tail) {
            float dscore = wide_l8_dot4_rs(s_dead, qv, k8, hi4, hi2);
            if (k8 == 0 && ql < nq_cta && q_nbid >= b0 && q_nbid < b0 + cur_nb) {
                if (q_nkv % R != 0) dscore += 1e9f;
                so[ql][(int) (q_nbid - b0)] = dscore;
            }
        }
        __syncthreads();

        if (cur_nb == TS_KB) {
            constexpr int SH = (TS_KB == 16) ? 4 : 5;
            constexpr int MASK = TS_KB - 1;
            for (int i = t; i < nq_cta * TS_KB; i += NTHREADS) {
                const int q = i >> SH, j = i & MASK;
                if (b0 + j <= s_nbid[q]) out[(int64_t) (q0 + q) * max_blocks + b0 + j] = so[q][j];
            }
        } else {
            for (int i = t; i < nq_cta * cur_nb; i += NTHREADS) {
                const int q = i / cur_nb, j = i % cur_nb;
                if (b0 + j <= s_nbid[q]) out[(int64_t) (q0 + q) * max_blocks + b0 + j] = so[q][j];
            }
        }
        if (b0 + stride < b_limit) __syncthreads();
    }
}

static int qsa_wide_sm_count() {
    static std::atomic<int> sm_cache[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 128;
    }
    int sms = sm_cache[dev].load(std::memory_order_acquire);
    if (sms == 0) {
        int val = 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || val <= 0) {
            (void) cudaGetLastError();
            val = 128;
        }
        sm_cache[dev].store(val, std::memory_order_release);
        sms = val;
    }
    return sms;
}

// Queries of different slots, each with its own indexer keys: blockIdx.y is the query, and its CTAs run exactly the
// single-query call of block_scores_multi_kernel (qsa_block_scores_slots).
struct ScoreSlotKeys {
    const float* pooled[MQ];
    const float* dead[MQ];
};
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_slots_kernel(ScoreSlotKeys keys,
                                                                              const float* __restrict__ q_idx,
                                                                              const int32_t* __restrict__ steps,
                                                                              int64_t max_blocks, float* __restrict__ out,
                                                                              bool early_exit) {
    const unsigned z = blockIdx.y;
    // the slot's pointers picked by unrolled selects: indexing the argument array by z would copy it to local memory
    const float* pooled = keys.pooled[0];
    const float* dead = keys.dead[0];
#pragma unroll
    for (unsigned i = 1; i < MQ; ++i)
        if (z == i) { pooled = keys.pooled[i]; dead = keys.dead[i]; }
    block_scores_multi_body(pooled, dead, q_idx + (size_t) z * IDX_HEADS * IDX_DIM,
                            steps + (size_t) z * kStepCount, 1, max_blocks, out + (size_t) z * max_blocks, early_exit,
                            QsaScoreRows{});
}

// QSAROWS (docs/QSAROWS.md, STRATA_QSA_ROWS=1): block_scores_multi_kernel's work for NQ <= 4 queries with less issue
// pressure per (block, query).  nsys of a 131k decode window (RTX 2080 Ti + RTX 3060): the multi kernel costs ~20 us more a
// call for every row of the window on both cards - per (block, query) it reads the four query slices from shared memory
// (4 x LDS.128) and reduces each head's lane products with its own five shuffles (20 a block and query), and those two
// pipes bound it, not the key reads (the keys are read once for all the queries, as there).  Here (1) the lane's slices
// of the NQ queries (4 heads x 4 floats each) live in registers for the whole kernel, (2) the four heads' lane products
// are reduce-scattered with warp_sum's pairing (xor 16, 8, then 4, 2, 1: six shuffles for the four heads) and gathered
// to lane 0 in head order (three more).  Every sum adds the same two operands as block_scores_kernel's warp_sum at the
// same level (float add commutes), the dot expression is the same text in the same file, the relu-and-add runs over the
// heads in the same order: the same score bits.  The tail block and the +1e9 are as in the multi kernel.
template <int NQ>
__device__ __forceinline__ void block_scores_rows_body(const float* __restrict__ pooled,
                                                       const float* __restrict__ dead,
                                                       const float* __restrict__ q_idx,
                                                       const int32_t* __restrict__ steps, int nq,
                                                       int64_t max_blocks, float* __restrict__ out) {
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    if ((int) threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;   // the multi kernel's early exit (CTA-uniform)
    const int lane = threadIdx.x & 31;
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = qi < nq ? *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        const float4 kp = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            // reduce-scatter: after xor 16 the lane keeps heads {0,1} (bit 4 clear) or {2,3}; after xor 8 one head
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + __shfl_xor_sync(0xffffffffu, hi16 ? d[i] : d[i + 2], 16);
            float r = (hi8 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi8 ? r2[0] : r2[1], 8);
            r += __shfl_xor_sync(0xffffffffu, r, 4);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            r += __shfl_xor_sync(0xffffffffu, r, 1);
            // lane 8h holds head h's full sum: gather to lane 0 and add the relus in head order, as the warp kernel
            const float s1 = __shfl_sync(0xffffffffu, r, 8);
            const float s2 = __shfl_sync(0xffffffffu, r, 16);
            const float s3 = __shfl_sync(0xffffffffu, r, 24);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rows_kernel(const float* __restrict__ pooled,
                                                                             const float* __restrict__ dead,
                                                                             const float* __restrict__ q_idx,
                                                                             const int32_t* __restrict__ steps, int nq,
                                                                             int64_t max_blocks, float* __restrict__ out) {
    block_scores_rows_body<NQ>(pooled, dead, q_idx, steps, nq, max_blocks, out);
}

// QSAROWS SMEM extension for NQ = 5..8 (0-ULP bitwise identical to block_scores_rows_body and block_scores_kernel):
// keeps Q in SMEM (NQ * 4 * 32 * 16 B <= 16 KiB, zero register spills) while retaining the 6-shuffle reduce-scatter +
// 3-shuffle gather (9 shuffles vs 20 in block_scores_multi_kernel).
template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rows_smem_kernel(const float* __restrict__ pooled,
                                                                                  const float* __restrict__ dead,
                                                                                  const float* __restrict__ q_idx,
                                                                                  const int32_t* __restrict__ steps, int nq,
                                                                                  int64_t max_blocks, float* __restrict__ out) {
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    __shared__ float4 s_q[NQ][IDX_HEADS][32];
    const int tid = threadIdx.x;
    if (tid < nq) {
        s_nkv[tid] = steps[tid * kStepCount + kStepNKv];
        s_nbid[tid] = steps[tid * kStepCount + kStepNBid];
    }
    const int total_q4 = nq * IDX_HEADS * 32;
    const float4* q4_in = reinterpret_cast<const float4*>(q_idx);
    for (int idx = tid; idx < total_q4; idx += SCORE_WARPS * 32) {
        const int qi = idx >> 7;
        const int rem = idx & 127;
        s_q[qi][rem >> 5][rem & 31] = q4_in[idx];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
    const int lane = tid & 31;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (tid >> 5); b <= top && b < max_blocks; b += wstride) {
        const float4 kp = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = s_q[qi][h][lane];
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            float r2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                r2[i] = (hi16 ? d[i + 2] : d[i]) + __shfl_xor_sync(0xffffffffu, hi16 ? d[i] : d[i + 2], 16);
            float r = (hi8 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi8 ? r2[0] : r2[1], 8);
            r += __shfl_xor_sync(0xffffffffu, r, 4);
            r += __shfl_xor_sync(0xffffffffu, r, 2);
            r += __shfl_xor_sync(0xffffffffu, r, 1);
            const float s1 = __shfl_sync(0xffffffffu, r, 8);
            const float s2 = __shfl_sync(0xffffffffu, r, 16);
            const float s3 = __shfl_sync(0xffffffffu, r, 24);
            if (lane == 0) {
                float score = 0.0f;
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// Slot-grouped block scores: blockIdx.y selects one slot group g, reading that slot's pooled/dead
// keys once across all ntok[g] contiguous draft rows with the exact QSAROWS reduce-scatter arithmetic (bitwise).
template <int MAX_NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_slot_groups_rows_kernel(
    QsaScoreGroups groups, const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    float* __restrict__ out) {
    const unsigned g = blockIdx.y;
    const float* pooled = groups.pooled[g];
    const float* dead = groups.dead[g];
    const int first = groups.first[g];
    const int ntok = groups.ntok[g];
    block_scores_rows_body<MAX_NQ>(pooled, dead, q_idx + (size_t) first * IDX_HEADS * IDX_DIM,
                                   steps + (size_t) first * kStepCount, ntok, max_blocks,
                                   out + (size_t) first * max_blocks);
}

// Slot-grouped fallback for groups with 5..MQ rows or STRATA_QSA_ROWS=0: same bitwise block_scores_multi_body.
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_slot_groups_multi_kernel(
    QsaScoreGroups groups, const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t max_blocks,
    float* __restrict__ out, bool early_exit) {
    const unsigned g = blockIdx.y;
    const float* pooled = groups.pooled[g];
    const float* dead = groups.dead[g];
    const int first = groups.first[g];
    const int ntok = groups.ntok[g];
    block_scores_multi_body(pooled, dead, q_idx + (size_t) first * IDX_HEADS * IDX_DIM,
                            steps + (size_t) first * kStepCount, ntok, max_blocks, out + (size_t) first * max_blocks,
                            early_exit, QsaScoreRows{});
}

