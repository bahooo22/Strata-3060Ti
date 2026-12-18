// qsa: the Ward clustering select (PR 3.3) kernels in their own anonymous namespace

#pragma once

// =================================================================================================
// PR 3.3 (--qsa-lsa / STRATA_QSA_WARD_LSA): Opt-in Semantic Mutual-NN Ward Clustering
// =================================================================================================
namespace {

std::atomic<int> g_ward_lsa_override{-1};   // -1 = env, 0 = off, 1 = on (--qsa-lsa)

__device__ __forceinline__ uint16_t ward_f32_to_bf16(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t) ((bits + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float ward_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t) h) << 16);
}

// Parallel Mutual-Nearest-Neighbor Ward Clustering of one 512-token window (128 4-token blocks -> 64 BF16 centroids,
// max 8 blocks/centroid). Window 0 pins the first 4 sink blocks (0..3) as exact unmerged singletons.
// Grid: (n_windows), Block: 128 threads (1 thread per initial block).
__global__ void __launch_bounds__(128)
k_qsa_ward_cluster_window(const float* __restrict__ ix_pooled, int win0, int n_wins,
                          const int32_t* __restrict__ d_step_opt, QsaWardState st) {
    const int win = win0 + (int) blockIdx.x;
    if (win < 0 || win >= st.max_wins) return;
    if (d_step_opt != nullptr) {
        const int n_bid = d_step_opt[kStepNBid];
        const int want_wins = (n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                  ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                  : 0;
        if (win >= want_wins) return;
    }
    if (win < *st.clustered_wins) return;

    // 32 KiB BF16 keys + 4 KiB members + ~2 KiB metadata = ~38.5 KiB static SMEM (<= 48 KiB on all SMs)
    __shared__ uint16_t s_key[kWardWinBlocks][IDX_DIM];
    __shared__ float s_norm2[kWardWinBlocks];
    __shared__ int32_t s_mem[kWardWinBlocks][kWardMaxMembers];
    __shared__ uint8_t s_cnt[kWardWinBlocks];
    __shared__ uint8_t s_alive[kWardWinBlocks];
    __shared__ uint8_t s_pin[kWardWinBlocks];
    __shared__ int16_t s_nn[kWardWinBlocks];
    __shared__ float s_nn_cost[kWardWinBlocks];
    __shared__ uint8_t s_merge[kWardWinBlocks];
    __shared__ int s_active;

    const int i = threadIdx.x;   // 0..127
    const int b_base = win * kWardWinBlocks;

    // Load 128 block keys into BF16 SMEM and compute L2 norm^2
    const float* src = ix_pooled + (size_t) (b_base + i) * IDX_DIM;
    float n2 = 0.0f;
    for (int d = 0; d < IDX_DIM; ++d) {
        const uint16_t h = ward_f32_to_bf16(src[d]);
        s_key[i][d] = h;
        const float v = ward_bf16_to_f32(h);
        n2 = fmaf(v, v, n2);
    }
    s_norm2[i] = n2;
    s_mem[i][0] = b_base + i;
    for (int m = 1; m < kWardMaxMembers; ++m) s_mem[i][m] = -1;
    s_cnt[i] = 1;
    s_alive[i] = 1;
    s_pin[i] = (win == 0 && i < kWardSinkBlocks) ? 1 : 0;
    if (i == 0) s_active = kWardWinBlocks;
    __syncthreads();

    // Parallel Mutual-NN Ward Clustering rounds until exactly 64 centroids remain
    for (int iter = 0; iter < kWardWinBlocks && s_active > kWardCentroids; ++iter) {
        int best_j = -1;
        float best_cost = FLT_MAX;
        if (s_alive[i] && !s_pin[i] && s_cnt[i] < kWardMaxMembers) {
            const float ni = (float) s_cnt[i];
            const float n2i = s_norm2[i];
            for (int j = 0; j < kWardWinBlocks; ++j) {
                if (j == i || !s_alive[j] || s_pin[j]) continue;
                const int sum_n = (int) s_cnt[i] + (int) s_cnt[j];
                if (sum_n > kWardMaxMembers) continue;
                float dot = 0.0f;
#pragma unroll 4
                for (int d = 0; d < IDX_DIM; ++d) {
                    dot = fmaf(ward_bf16_to_f32(s_key[i][d]), ward_bf16_to_f32(s_key[j][d]), dot);
                }
                const float dist2 = fmaxf(0.0f, n2i + s_norm2[j] - 2.0f * dot);
                const float cost = (ni * (float) s_cnt[j] / (float) sum_n) * dist2;
                if (cost < best_cost || (cost == best_cost && (best_j < 0 || j < best_j))) {
                    best_cost = cost;
                    best_j = j;
                }
            }
        }
        s_nn[i] = (int16_t) best_j;
        s_nn_cost[i] = best_cost;
        s_merge[i] = 0;
        __syncthreads();

        if (i == 0) {
            const int need = s_active - kWardCentroids;
            int cand[kWardWinBlocks];
            int nc = 0;
            for (int a = 0; a < kWardWinBlocks; ++a) {
                const int b = (int) s_nn[a];
                if (b > a && s_alive[a] && s_alive[b] && (int) s_nn[b] == a) {
                    cand[nc++] = a;
                }
            }
            if (nc == 0) {
                // Fallback when no mutual-NN pair remains: pick the single lowest-cost valid pair
                int ga = -1;
                float gc = FLT_MAX;
                for (int a = 0; a < kWardWinBlocks; ++a) {
                    if (s_alive[a] && s_nn[a] >= 0 && s_nn_cost[a] < gc) {
                        gc = s_nn_cost[a];
                        ga = a;
                    }
                }
                if (ga >= 0) {
                    s_merge[ga] = 1;
                    s_active -= 1;
                } else {
                    s_active = kWardCentroids;   // no valid merge left (capacity cap)
                }
            } else if (nc <= need) {
                for (int k = 0; k < nc; ++k) s_merge[cand[k]] = 1;
                s_active -= nc;
            } else {
                // Select the `need` lowest-cost mutual-NN pairs (nc <= 64, simple partial selection)
                for (int k = 0; k < need; ++k) {
                    int bi = k;
                    for (int m = k + 1; m < nc; ++m) {
                        if (s_nn_cost[cand[m]] < s_nn_cost[cand[bi]]) bi = m;
                    }
                    const int tmp = cand[k]; cand[k] = cand[bi]; cand[bi] = tmp;
                    s_merge[cand[k]] = 1;
                }
                s_active -= need;
            }
        }
        __syncthreads();

        // Execute selected mutual-NN merges in parallel (pairs are strictly disjoint!)
        if (s_merge[i]) {
            const int j = (int) s_nn[i];
            const int ni = (int) s_cnt[i];
            const int nj = (int) s_cnt[j];
            const int nt = ni + nj;
            const float wi = (float) ni / (float) nt;
            const float wj = (float) nj / (float) nt;
            float new_n2 = 0.0f;
            for (int d = 0; d < IDX_DIM; ++d) {
                const float v = wi * ward_bf16_to_f32(s_key[i][d]) + wj * ward_bf16_to_f32(s_key[j][d]);
                const uint16_t h = ward_f32_to_bf16(v);
                s_key[i][d] = h;
                const float vh = ward_bf16_to_f32(h);
                new_n2 = fmaf(vh, vh, new_n2);
            }
            s_norm2[i] = new_n2;
            for (int m = 0; m < nj && (ni + m) < kWardMaxMembers; ++m) {
                s_mem[i][ni + m] = s_mem[j][m];
            }
            s_cnt[i] = (uint8_t) nt;
            s_alive[j] = 0;
        }
        __syncthreads();
    }

    // Compact remaining <= 64 alive centroids to global Ward state
    __shared__ int s_out_idx[kWardWinBlocks];
    if (i == 0) {
        int out_c = 0;
        for (int a = 0; a < kWardWinBlocks; ++a) {
            if (s_alive[a] && out_c < kWardCentroids) s_out_idx[a] = out_c++;
            else s_out_idx[a] = -1;
        }
    }
    __syncthreads();

    const int oc = s_out_idx[i];
    if (oc >= 0) {
        const size_t gid = (size_t) win * kWardCentroids + (size_t) oc;
        uint16_t* dst_k = st.centroids + gid * IDX_DIM;
        for (int d = 0; d < IDX_DIM; ++d) dst_k[d] = s_key[i][d];
        int32_t* dst_m = st.members + gid * kWardMaxMembers;
        for (int m = 0; m < kWardMaxMembers; ++m) dst_m[m] = s_mem[i][m];
        st.member_cnt[gid] = s_cnt[i];
    }
    __syncthreads();
    if (i == 0) atomicMax(st.clustered_wins, win + 1);
}

#if !defined(__HIPCC__)
// BF16 Tensor Core scorer for Ward centroids (sm_80+): reads BF16 ward.centroids directly as uint2 (2x smaller loads,
// 2x fewer items = 4x less HBM read traffic than base_tc, 0 key conversion, m16n8k16 BF16 MMA at 2x peak TC throughput!).
__global__ void __launch_bounds__(128, 3)
k_qsa_ward_score_tc(QsaWardState ward, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                    int64_t nq, int64_t item_stride, float* __restrict__ item_scores) {
#if !STRATA_SEL_SM80
    (void) ward; (void) q_idx; (void) steps; (void) nq; (void) item_stride; (void) item_scores;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2F16 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TCF_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TCF_ITER * TCF_NB;

    const int cw_all = *ward.clustered_wins;
    int my_ncent = 0;
    if (q0 + lane < nq) {
        const int32_t* st = steps + (q0 + lane) * kStepCount;
        if (st[kStepNKv] > st[kStepWidth]) {
            const int n_bid = st[kStepNBid];
            const int cw_q = (n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                 ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                 : 0;
            const int cw = cw_all < cw_q ? cw_all : cw_q;
            my_ncent = cw * kWardCentroids;
        }
    }
    int hi_ncent = my_ncent;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_ncent = max(hi_ncent, __shfl_xor_sync(0xffffffffu, hi_ncent, o));
    if (b_first >= hi_ncent || b_first >= item_stride) return;
    const int64_t c_lim = (int64_t) hi_ncent < item_stride ? (int64_t) hi_ncent : item_stride;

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
            aq[m][s][0] = pack_f16x2<true>(va0.x, va0.y);
            aq[m][s][1] = pack_f16x2<true>(vb0.x, vb0.y);
            aq[m][s][2] = pack_f16x2<true>(va1.x, va1.y);
            aq[m][s][3] = pack_f16x2<true>(vb1.x, vb1.y);
        }
    }

    for (int it = 0; it < TCF_ITER; ++it) {
        const int64_t c0 = ((int64_t) blockIdx.y * TCF_ITER + it) * TCF_NB;
        if (c0 >= c_lim) break;
        __syncthreads();
#pragma unroll 1
        for (int i = t; i < TCF_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            uint2 raw = make_uint2(0u, 0u);
            if (c0 + r < c_lim) {
                raw = reinterpret_cast<const uint2*>(ward.centroids + (c0 + r) * IDX_DIM)[c];
            }
            const int col_swz = (2 * c) ^ ((r & 7) << 2);
            *reinterpret_cast<uint2*>(&U.sK[r][col_swz]) = raw;
        }
        __syncthreads();
        float acc0[4][4], acc1[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n][0] = acc0[n][1] = acc0[n][2] = acc0[n][3] = 0.f;
            acc1[n][0] = acc1[n][1] = acc1[n][2] = acc1[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int swz = gid << 2;
            const int k0_i = (8 * s + tig) ^ swz;
            const int k1_i = (8 * s + 4 + tig) ^ swz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = &U.sK[n * 8 + gid][0];
                const uint32_t k0 = kr[k0_i], k1 = kr[k1_i];
                mma_f16_k16<true>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<true>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&U.red[h][gid][c]) =
                make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) =
                make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid][c]) =
                make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid + 8][c]) =
                make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
        }
        __syncthreads();
        for (int e = t; e < TCF_QT * TCF_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nc_r = __shfl_sync(0xffffffffu, my_ncent, r);
            const int64_t qi = q0 + r, cid = c0 + c;
            if (qi >= nq || cid >= nc_r || cid >= item_stride) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            item_scores[qi * item_stride + cid] = score;
        }
    }
#endif
}
#endif

// Score exact recent tail blocks (cw*128 .. n_bid) per query (<= 256 blocks -> <10 us, 1 CTA per query)
__global__ void __launch_bounds__(256)
k_qsa_ward_score_tail(QsaWardState ward, const float* __restrict__ ix_pooled, const float* __restrict__ dead,
                      const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                      int64_t max_blocks, int64_t item_stride, float* __restrict__ item_scores) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width) return;

    const int cw_all = *ward.clustered_wins;
    const int cw_q = (int) ((n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                : 0);
    const int cw = cw_all < cw_q ? cw_all : cw_q;
    const int64_t n_cent = (int64_t) cw * kWardCentroids;
    const int64_t b_exact0 = (int64_t) cw * kWardWinBlocks;
    const int64_t n_exact = (n_bid + 1) - b_exact0;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    for (int64_t j = warp; j < n_exact; j += 8) {
        const int64_t idx = n_cent + j;
        const int64_t b = b_exact0 + j;
        if (idx >= item_stride || b >= max_blocks) break;
        const float* key = (b == n_bid) ? dead : (ix_pooled + b * IDX_DIM);
        const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) score += d;
        }
        if (lane == 0) {
            if (b == n_bid && (n_kv % R) != 0) score += 1e9f;
            item_scores[qi * item_stride + idx] = score;
        }
    }
}

// Generic warp fallback scorer (HIP / pre-sm80 / small nq < 8): scores centroids + exact recent tail
__global__ void __launch_bounds__(256)
k_qsa_ward_score_items(QsaWardState ward, const float* __restrict__ ix_pooled, const float* __restrict__ dead,
                       const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                       int64_t nq, int64_t max_blocks, int64_t item_stride,
                       float* __restrict__ item_scores) {
    const int64_t qi = blockIdx.y;
    if (qi >= nq) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width) return;

    const int cw_all = *ward.clustered_wins;
    const int cw_q = (int) ((n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                : 0);
    const int cw = cw_all < cw_q ? cw_all : cw_q;
    const int64_t n_cent = (int64_t) cw * kWardCentroids;
    const int64_t b_exact0 = (int64_t) cw * kWardWinBlocks;
    const int64_t n_exact = (n_bid + 1) - b_exact0;
    const int64_t n_items = n_cent + n_exact;

    const int64_t idx = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= n_items || idx >= item_stride) return;
    const int lane = threadIdx.x & 31;

    float k4v[4];
    bool is_tail_boost = false;
    if (idx < n_cent) {
        const uint16_t* ck = ward.centroids + idx * IDX_DIM + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) k4v[j] = ward_bf16_to_f32(ck[j]);
    } else {
        const int64_t b = b_exact0 + (idx - n_cent);
        if (b >= max_blocks) return;
        const float* key = (b == n_bid) ? dead : (ix_pooled + b * IDX_DIM);
        const float4 kv = *reinterpret_cast<const float4*>(key + lane * 4);
        k4v[0] = kv.x; k4v[1] = kv.y; k4v[2] = kv.z; k4v[3] = kv.w;
        is_tail_boost = (b == n_bid && (n_kv % R) != 0);
    }

    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);
        float d = k4v[0] * q4.x + k4v[1] * q4.y + k4v[2] * q4.z + k4v[3] * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (d > 0.0f) score += d;
    }
    if (lane == 0) {
        if (is_tail_boost) score += 1e9f;
        item_scores[qi * item_stride + idx] = score;
    }
}

constexpr int kWardTkT = 512;
constexpr int kWardTkWarps = kWardTkT / 32;
constexpr int kWardTkBins = 4096;
constexpr int kWardTkMaxCand = 2048;
constexpr int kWardTkMaxWin = 1024;

union WardTkSmem {
    int hist[kWardTkBins];
    struct {
        uint32_t ckey[kWardTkMaxCand];
        int32_t  cidx[kWardTkMaxCand];
    } c;
};

__device__ __forceinline__ int ward_block_scan_512(int val, int* s_warp) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w = 0; w < kWardTkWarps; ++w) {
        if (w < warp) prev += s_warp[w];
    }
    __syncthreads();
    return prev + x - val;
}

// 2-pass 512-thread 12-bit + SMEM candidate radix select over Ward centroids + exact tail blocks, expanding winners.
// Zero item_weights HBM buffer (reads 1-byte member_cnt directly from L2). Grid: (nq), Block: 512.
__global__ void __launch_bounds__(kWardTkT, 2)
k_qsa_ward_topk_expand(QsaWardState ward, const float* __restrict__ item_scores,
                       const int32_t* __restrict__ steps,
                       int64_t item_stride, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ __align__(16) WardTkSmem U;
    __shared__ int32_t s_win_idx[kWardTkMaxWin];
    __shared__ int32_t s_win_tk[kWardTkMaxWin];
    __shared__ int s_h2[256];
    __shared__ int s_wscan[kWardTkWarps];
    __shared__ int s_d0, s_above0, s_eq0, s_n_win, s_n_cand, s_digit, s_above;

    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int width = (int) st[kStepWidth];
    int32_t* out = ids + qi * cap;

    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += kWardTkT) out[j] = (int32_t) j;
        return;
    }

    const int cw_all = *ward.clustered_wins;
    const int cw_q = (int) ((n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                : 0);
    const int cw = cw_all < cw_q ? cw_all : cw_q;
    const int64_t n_cent = (int64_t) cw * kWardCentroids;
    const int64_t b_exact0 = (int64_t) cw * kWardWinBlocks;
    const int64_t n_items_raw = n_cent + ((n_bid + 1) - b_exact0);
    const int64_t n_items = n_items_raw < item_stride ? n_items_raw : item_stride;
    const int w_tail = (int) (n_kv - n_bid * R);

    auto item_weight = [&](int64_t idx) -> int {
        if (idx < n_cent) return (int) ward.member_cnt[idx] * R;
        const int64_t b = b_exact0 + (idx - n_cent);
        return b < n_bid ? R : w_tail;
    };

    const float* sc = item_scores + qi * item_stride;

    // Pass 0: 12-bit 4096-bin coalesced histogram (1 global read of item_scores)
#pragma unroll
    for (int i = t; i < kWardTkBins; i += kWardTkT) U.hist[i] = 0;
    __syncthreads();
    for (int64_t i = t; i < n_items; i += kWardTkT) {
        const int w = item_weight(i);
        if (w > 0) atomicAdd(&U.hist[order_key(sc[i]) >> 20], w);
    }
    __syncthreads();

    int local = 0;
    const int base_desc = (kWardTkBins - 1) - 8 * t;
#pragma unroll
    for (int j = 0; j < 8; ++j) local += U.hist[base_desc - j];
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
    for (int w2 = 0; w2 < kWardTkWarps; ++w2) {
        if (w2 < warp) prev += s_wscan[w2];
    }
    const int before_t = prev + x - local;
    const int after_t = prev + x;
    if (before_t < width && (after_t >= width || t == kWardTkT - 1)) {
        int cum = before_t, found = base_desc - 7, found_before = cum, found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bin = base_desc - j;
            const int cnt = U.hist[bin];
            if (cum + cnt >= width) {
                found = bin; found_before = cum; found_cnt = cnt; break;
            }
            cum += cnt;
        }
        s_d0 = found; s_above0 = found_before; s_eq0 = found_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    // Pass 1: Compact hi > d0 winners and hi == d0 border candidates into SMEM (2nd and FINAL global read!)
    if (eq0 <= kWardTkMaxCand * R) {
        if (t == 0) { s_n_win = 0; s_n_cand = 0; }
        __syncthreads();
        for (int64_t i = t; i < n_items; i += kWardTkT) {
            const int w = item_weight(i);
            if (w <= 0) continue;
            const uint32_t k = order_key(sc[i]);
            const uint32_t hi = k >> 20;
            if (hi > d0) {
                const int p = atomicAdd(&s_n_win, 1);
                if (p < kWardTkMaxWin) { s_win_idx[p] = (int32_t) i; s_win_tk[p] = w; }
            } else if (hi == d0) {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < kWardTkMaxCand) { U.c.ckey[p] = k; U.c.cidx[p] = (int32_t) i; }
            }
        }
        __syncthreads();
        const int n_cand = s_n_cand;
        if (n_cand <= kWardTkMaxCand && s_n_win <= kWardTkMaxWin) {
            uint32_t prefix = d0 << 20;
            int above = above0;
            const int shifts[3] = {12, 4, 0};
            const uint32_t masks[3] = {0xffu, 0xffu, 0x0fu};
            const uint32_t hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                const int sh = shifts[pass];
                const uint32_t mk = masks[pass];
                const uint32_t hmk = hmasks[pass];
                if (t < 256) s_h2[t] = 0;
                __syncthreads();
                for (int i = t; i < n_cand; i += kWardTkT) {
                    const uint32_t k = U.c.ckey[i];
                    if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], item_weight(U.c.cidx[i]));
                }
                __syncthreads();
                if (t == 0) {
                    int cum = above, d = (int) mk;
                    for (; d > 0; --d) {
                        if (cum + s_h2[d] >= width) break;
                        cum += s_h2[d];
                    }
                    s_digit = d; s_above = cum;
                }
                __syncthreads();
                prefix |= ((uint32_t) s_digit << sh);
                above = s_above;
                __syncthreads();
            }
            const uint32_t thr = prefix;
            int eq_budget = width - above;
            for (int i = t; i < n_cand; i += kWardTkT) {
                if (U.c.ckey[i] > thr) {
                    const int p = atomicAdd(&s_n_win, 1);
                    if (p < kWardTkMaxWin) {
                        s_win_idx[p] = U.c.cidx[i];
                        s_win_tk[p] = item_weight(U.c.cidx[i]);
                    }
                }
            }
            __syncthreads();
            if (t == 0 && eq_budget > 0) {
                for (int i = 0; i < n_cand && eq_budget > 0; ++i) {
                    if (U.c.ckey[i] == thr) {
                        const int32_t idx = U.c.cidx[i];
                        const int w = item_weight(idx);
                        const int tk = eq_budget < w ? eq_budget : w;
                        const int p = s_n_win;
                        if (p < kWardTkMaxWin) { s_win_idx[p] = idx; s_win_tk[p] = tk; s_n_win = p + 1; }
                        eq_budget -= tk;
                    }
                }
            }
            __syncthreads();
            const int n_win = s_n_win < kWardTkMaxWin ? s_n_win : kWardTkMaxWin;
            const int per = (n_win + kWardTkT - 1) / kWardTkT;
            const int i0 = t * per;
            const int i1 = i0 + per < n_win ? i0 + per : n_win;
            int my_sel = 0;
            for (int i = i0; i < i1; ++i) my_sel += s_win_tk[i];
            int wpos = ward_block_scan_512(my_sel, s_wscan);
            for (int i = i0; i < i1; ++i) {
                const int64_t idx = (int64_t) s_win_idx[i];
                const int take = s_win_tk[i];
                if (idx < n_cent) {
                    const int mc = (int) ward.member_cnt[idx];
                    const int32_t* mem = ward.members + idx * kWardMaxMembers;
                    int rem = take;
                    for (int m = 0; m < mc && rem > 0; ++m) {
                        const int64_t b = mem[m];
                        if (b < 0) continue;
                        const int cw_b = (b < n_bid) ? R : w_tail;
                        const int tk = rem < cw_b ? rem : cw_b;
                        for (int c = 0; c < tk && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                        rem -= tk;
                    }
                } else {
                    const int64_t b = b_exact0 + (idx - n_cent);
                    for (int c = 0; c < take && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                }
            }
            return;
        }
    }

    // Exact global fallback for degenerate distributions (many identical scores in d0)
    uint32_t prefix = d0 << 20;
    int above = above0;
    const int f_shifts[3] = {12, 4, 0};
    const uint32_t f_masks[3] = {0xffu, 0xffu, 0x0fu};
    const uint32_t f_hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = f_shifts[pass];
        const uint32_t mk = f_masks[pass];
        const uint32_t hmk = f_hmasks[pass];
        if (t < 256) s_h2[t] = 0;
        __syncthreads();
        for (int64_t i = t; i < n_items; i += kWardTkT) {
            const int w = item_weight(i);
            if (w <= 0) continue;
            const uint32_t k = order_key(sc[i]);
            if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = (int) mk;
            for (; d > 0; --d) {
                if (cum + s_h2[d] >= width) break;
                cum += s_h2[d];
            }
            s_digit = d; s_above = cum;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_digit << sh);
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int64_t per = (n_items + kWardTkT - 1) / kWardTkT;
    const int64_t i0 = (int64_t) t * per;
    const int64_t i1 = (i0 + per < n_items) ? (i0 + per) : n_items;
    int gt = 0, eq = 0;
    for (int64_t i = i0; i < i1; ++i) {
        const int w = item_weight(i);
        if (w <= 0) continue;
        const uint32_t k = order_key(sc[i]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    const int eq_before = ward_block_scan_512(eq, s_wscan);
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int my_sel = gt + my_eq;
    int wpos = ward_block_scan_512(my_sel, s_wscan);
    int eq_left = my_eq;
    for (int64_t i = i0; i < i1; ++i) {
        const int w = item_weight(i);
        if (w <= 0) continue;
        const uint32_t k = order_key(sc[i]);
        int take = 0;
        if (k > thr) take = w;
        else if (k == thr && eq_left > 0) {
            take = eq_left < w ? eq_left : w;
            eq_left -= take;
        }
        if (take <= 0) continue;
        if (i < n_cent) {
            const int mc = (int) ward.member_cnt[i];
            const int32_t* mem = ward.members + i * kWardMaxMembers;
            int rem = take;
            for (int m = 0; m < mc && rem > 0; ++m) {
                const int64_t b = mem[m];
                if (b < 0) continue;
                const int cw_b = (b < n_bid) ? R : w_tail;
                const int tk = rem < cw_b ? rem : cw_b;
                for (int c = 0; c < tk && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                rem -= tk;
            }
        } else {
            const int64_t b = b_exact0 + (i - n_cent);
            for (int c = 0; c < take && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

struct WardScratchDev {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};
WardScratchDev g_ward_sc[64];

void* ward_get_scratch(int dev, uint64_t need) {
    if (dev < 0 || dev >= 64) return nullptr;
    if (g_ward_sc[dev].bytes >= need && g_ward_sc[dev].ptr) return g_ward_sc[dev].ptr;
    if (g_ward_sc[dev].ptr) {
        cudaFree(g_ward_sc[dev].ptr);
        g_ward_sc[dev].ptr = nullptr;
        g_ward_sc[dev].bytes = 0;
    }
    if (cudaMalloc(&g_ward_sc[dev].ptr, (size_t) need) != cudaSuccess) {
        cudaGetLastError();
        g_ward_sc[dev].ptr = nullptr;
        return nullptr;
    }
    g_ward_sc[dev].bytes = need;
    return g_ward_sc[dev].ptr;
}

}  // namespace
