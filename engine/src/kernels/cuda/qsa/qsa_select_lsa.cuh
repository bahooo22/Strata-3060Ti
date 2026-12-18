// qsa: the LSA indexer (PR 3.2) - latent-select scoring kernels in their own anonymous namespace

#pragma once

// =================================================================================================
// PR 3.2 (STRATA_QSA_LSA_SCAN): LSA (arXiv:2610.42147) Zero-Materialization 3-Pass QSA Indexer
// =================================================================================================
namespace {

constexpr int kLsaShortlistCap = 4096;   // 4096 * 8 B = 32 KiB/query shortlist (vs 1.05 MiB/query full score row at 1M!)
constexpr int kLsaSampleCap = 10240;     // 10240 * 4 B = 40 KiB SMEM: EXACT 32-bit order keys (0 quantization widening!)
constexpr int kLsaSampleStride = 23;   // prime stride + stratified jitter prevents periodic aliasing
constexpr float kLsaSafetyDelta = 1e-4f;

inline bool lsa_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

__device__ __forceinline__ float lsa_float_from_order_key(uint32_t ok) {
    const uint32_t bits = (ok & 0x80000000u) ? (ok & 0x7fffffffu) : (~ok);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int lsa_block_scan_256(int val, int* s_warp) {
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < 8 ? s_warp[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += y;
        }
        if (lane < 8) s_warp[lane] = w;
    }
    __syncthreads();
    const int base = warp > 0 ? s_warp[warp - 1] : 0;
    __syncthreads();
    return base + x - val;
}

// Pass 1: Floyd-Rivest stride-24 register/SMEM exact 32-bit histogram -> conservative threshold theta[qi] (0 HBM score writes!)
__global__ void __launch_bounds__(256)
k_qsa_sample_threshold(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                       const int32_t* __restrict__ steps, int64_t max_blocks,
                       int target_cands, float* __restrict__ theta_out,
                       int32_t* __restrict__ cnt_out, int32_t* __restrict__ fail_out) {
    __shared__ uint32_t s_ok[kLsaSampleCap];   // 40,960 B: exact 32-bit order keys (no 16-bit bin bloat!)
    __shared__ uint32_t s_hist[256];           //  1,024 B
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];

    if (t == 0) {
        cnt_out[qi] = 0;
        fail_out[qi] = 0;
    }
    if (n_kv <= width || n_bid <= 512) {
        if (t == 0) theta_out[qi] = -FLT_MAX;
        return;
    }
    const int64_t nb = n_bid < max_blocks ? n_bid : max_blocks;
    int stride = kLsaSampleStride;
    while ((nb + stride - 1) / stride > kLsaSampleCap) stride += 6;
    const int n_samp = (int) ((nb + stride - 1) / stride);

    // Load this query's 4 indexer heads into registers (16 floats/lane)
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;

    // Stratified prime-stride scan computing exact sum_h ReLU(q_h . k_b) in registers using 6-shuffle reduce-scatter
    const int q_jit = (int) ((qi * 7) % stride);
    for (int si = warp; si < n_samp; si += 8) {
        int64_t b = (int64_t) si * stride + ((si * 13 + q_jit) % stride);
        if (b >= nb) b = nb - 1;
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        float d[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            d[h] = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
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
            if (r > 0.0f) score += r;
            if (s1 > 0.0f) score += s1;
            if (s2 > 0.0f) score += s2;
            if (s3 > 0.0f) score += s3;
            s_ok[si] = order_key(score);
        }
    }
    __syncthreads();

    // Floyd-Rivest conservative sample rank admitting ~target_cands (768..1024) blocks
    int need = (target_cands + stride - 1) / stride + 4;
    if (need > n_samp) need = n_samp;
    if (need < 1) need = 1;

    // 4-pass 256-bin exact 32-bit radix select over s_ok[0..n_samp-1] (0 HBM traffic)
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0u;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n_samp; i += 256) {
            const uint32_t k = s_ok[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= need) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    if (t == 0) {
        const float th = lsa_float_from_order_key(prefix);
        theta_out[qi] = th - kLsaSafetyDelta;
    }
}

// Pass 2 (Exact / Pre-sm80 / HIP): Exact FP32 warp dot products filtering score >= theta[qi] in registers
__global__ void __launch_bounds__(256)
k_qsa_fp32_shortlist(const float* __restrict__ pooled, const float* __restrict__ dead,
                     const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                     int64_t nq, int64_t max_blocks, int64_t reach,
                     const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                     int32_t* __restrict__ shortlist_cnt) {
    const int64_t qi = blockIdx.y;
    if (qi >= nq) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width) return;

    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const float th = theta[qi];

    // Load query once per warp
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    // Block 0, warp 0 appends the unfinished tail block n_bid (+1e9f) if present
    if (blockIdx.x == 0 && warp == 0 && (n_kv % R) != 0 && n_bid < max_blocks) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) score += d;
        }
        if (lane == 0) {
            score += 1e9f;
            const int pos = atomicAdd(&shortlist_cnt[qi], 1);
            if (pos < kLsaShortlistCap) {
                shortlist[qi * kLsaShortlistCap + pos] =
                    ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) n_bid);
            }
        }
    }

    // Each CTA scans 256 blocks (8 warps x 32 blocks/warp), compacting survivors in SMEM
    __shared__ uint64_t s_buf[256];
    __shared__ int s_n;
    __shared__ int s_gbase;
    if (t == 0) s_n = 0;
    __syncthreads();

    const int64_t b_base = (int64_t) blockIdx.x * 256;
    const int64_t b_end = n_bid < reach ? n_bid : reach;
    const int64_t b_lim = b_end < max_blocks ? b_end : max_blocks;
    for (int step_b = 0; step_b < 32; ++step_b) {
        const int64_t b = b_base + step_b * 8 + warp;
        if (b >= b_lim) break;
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) score += d;
        }
        if (lane == 0 && score >= th) {
            const int lp = atomicAdd(&s_n, 1);
            if (lp < 256) s_buf[lp] = ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
        }
    }
    __syncthreads();
    const int n_surv = s_n < 256 ? s_n : 256;
    if (n_surv > 0) {
        if (t == 0) s_gbase = atomicAdd(&shortlist_cnt[qi], n_surv);
        __syncthreads();
        const int gb = s_gbase;
        if (t < n_surv && gb + t < kLsaShortlistCap) {
            shortlist[qi * kLsaShortlistCap + gb + t] = s_buf[t];
        }
    }
}

#if !defined(__HIPCC__)
// Pass 2 (sm_80+ Fast): Tiled Ozaki 3xFP16 m16n8k16 Tensor-Core scan (22-bit precision, 2x TC throughput, single K-stage,
// 4 CTAs/SM on sm_120) filtering score >= theta[qi] IN REGISTERS (0 HBM score matrix writes!).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128, 3)
#endif
k_qsa_tc_shortlist(const float* __restrict__ pooled, const float* __restrict__ dead,
                   const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                   int64_t nq, int64_t max_blocks, int64_t reach,
                   const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                   int32_t* __restrict__ shortlist_cnt) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) dead; (void) q_idx; (void) steps; (void) nq; (void) max_blocks;
    (void) reach; (void) theta; (void) shortlist; (void) shortlist_cnt;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2Fp16x3 U;
    __shared__ float s_theta[TC_QT];
    __shared__ int32_t s_nbid[TC_QT];
    __shared__ int32_t s_nkv[TC_QT];
    __shared__ int32_t s_width[TC_QT];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;

    if (t < TC_QT) {
        const int64_t qi = q0 + t;
        if (qi < nq) {
            const int32_t* st = steps + qi * kStepCount;
            s_nkv[t] = st[kStepNKv];
            s_nbid[t] = st[kStepNBid];
            s_width[t] = st[kStepWidth];
            s_theta[t] = theta[qi];
        } else {
            s_nkv[t] = 0;
            s_nbid[t] = 0;
            s_width[t] = 0;
            s_theta[t] = FLT_MAX;
        }
    }
    __syncthreads();

    int hi_nbid = 0;
    bool any_sparse = false;
#pragma unroll
    for (int r = 0; r < TC_QT; ++r) {
        if (s_nkv[r] > s_width[r]) {
            any_sparse = true;
            if (s_nbid[r] > hi_nbid) hi_nbid = s_nbid[r];
        }
    }
    if (!any_sparse || b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    // CTA blockIdx.y == 0 also scores and appends the unfinished tail block n_bid (+1e9f) for each query in [q0..q0+15]
    if (blockIdx.y == 0) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int r = h; r < TC_QT; r += 4) {
            const int64_t qi = q0 + r;
            if (qi < nq && s_nkv[r] > s_width[r] && (s_nkv[r] % R) != 0 && s_nbid[r] < max_blocks) {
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
                            ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) s_nbid[r]);
                    }
                }
            }
        }
    }

    uint32_t aq_hi[8][4], aq_lo[8][4];
    {
        const int64_t row_a = q0 + gid;
        const int64_t row_b = q0 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            pack_ozaki_fp16x2(va0.x, va0.y, aq_hi[s][0], aq_lo[s][0]);
            pack_ozaki_fp16x2(vb0.x, vb0.y, aq_hi[s][1], aq_lo[s][1]);
            pack_ozaki_fp16x2(va1.x, va1.y, aq_hi[s][2], aq_lo[s][2]);
            pack_ozaki_fp16x2(vb1.x, vb1.y, aq_hi[s][3], aq_lo[s][3]);
        }
    }

    const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    for (int it = 0; it < TC2_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TC2_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int i = t; i < TC_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < b_lim) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            uint32_t kh0, kl0, kh1, kl1;
            pack_ozaki_fp16x2(v.x, v.y, kh0, kl0);
            pack_ozaki_fp16x2(v.z, v.w, kh1, kl1);
            const bool is_lo = (c & 2) != 0;
            const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, is_lo ? kh0 : kl0, 2);
            const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, is_lo ? kh1 : kl1, 2);
            const uint4 packed = is_lo ? make_uint4(recv0, kl0, recv1, kl1) : make_uint4(kh0, recv0, kh1, recv1);
            const int col_swz = (2 * c) ^ ((r & 3) << 2);
            *reinterpret_cast<uint4*>(&U.sK[r][col_swz]) = packed;
        }
        __syncthreads();
        float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc_hi[n][0] = acc_hi[n][1] = acc_hi[n][2] = acc_hi[n][3] = 0.f;
            acc_lo[n][0] = acc_lo[n][1] = acc_lo[n][2] = acc_lo[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int c_hi = (8 * s + tig) ^ ((gid & 3) << 2);
            const int c_lo = c_hi ^ 4;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint2* kr = &U.sK[n * 8 + gid][0];
                const uint2 kh = kr[c_hi];
                const uint2 kl = kr[c_lo];
                mma_f16_k16<false>(acc_lo[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kl.x, kl.y);
                mma_f16_k16<false>(acc_hi[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kh.x, kh.y);
                mma_f16_k16<false>(acc_lo[n], aq_lo[s][0], aq_lo[s][1], aq_lo[s][2], aq_lo[s][3], kh.x, kh.y);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const float v0 = fmaf(acc_lo[n][0], kOzakiF16InvScale, acc_hi[n][0]);
            const float v1 = fmaf(acc_lo[n][1], kOzakiF16InvScale, acc_hi[n][1]);
            const float v2 = fmaf(acc_lo[n][2], kOzakiF16InvScale, acc_hi[n][2]);
            const float v3 = fmaf(acc_lo[n][3], kOzakiF16InvScale, acc_hi[n][3]);
            *reinterpret_cast<float2*>(&U.red[h][gid][c])     = make_float2(fmaxf(v0, 0.0f), fmaxf(v1, 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) = make_float2(fmaxf(v2, 0.0f), fmaxf(v3, 0.0f));
        }
        __syncthreads();
        // Register-level threshold filter & warp-ballot shortlist compaction (0 HBM score matrix writes!)
        const int64_t b = b0 + lane;
#pragma unroll
        for (int qs = 0; qs < 4; ++qs) {
            const int r = h * 4 + qs;
            const int64_t qi = q0 + r;
            const bool valid = (qi < nq) && (s_nkv[r] > s_width[r]) && (b < s_nbid[r]) && (b < max_blocks);
            float score = 0.0f;
            if (valid) {
                score = (U.red[0][r][lane] + U.red[1][r][lane]) + (U.red[2][r][lane] + U.red[3][r][lane]);
            }
            const bool keep = valid && (score >= s_theta[r]);
            const uint32_t mask = __ballot_sync(0xffffffffu, keep);
            if (mask != 0u) {
                const int n_surv = __popc(mask);
                const int rank = __popc(mask & lane_mask);
                int base = 0;
                if (lane == 0) base = atomicAdd(&shortlist_cnt[qi], n_surv);
                base = __shfl_sync(0xffffffffu, base, 0);
                if (keep && base + rank < kLsaShortlistCap) {
                    shortlist[qi * kLsaShortlistCap + base + rank] =
                        ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
                }
            }
        }
    }
#endif
}
#endif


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
        const bool rv = row < hi_nbid && row < max_blocks;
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


#if defined(__HIPCC__)
// STRATA_R9700_Q4 (gfx1201): 2x-BW FP16-score QSA selection (HALVES 257.7 GB -> 128.8 GB HBM traffic at 128K!).
// All QSA scores are >= 0.0f, so IEEE-754 non-negative FP16 bits (0x0000..0x7bff) are strictly monotonic unsigned ints!
__device__ __forceinline__ void sel_lds_barrier() {
#if defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void w2_bitonic_sort_u32_lds(uint32_t* arr, int n_pow2, int t, int nt) {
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
            sel_lds_barrier();
        }
    }
}

// Tail block (dead) gets 0x7c00 (+inf FP16) so it always ranks #1, matching +1e9f in FP32.
__global__ void __launch_bounds__(256, 2)
block_scores_wmma_h16_r9700_kernel(const _Float16* __restrict__ pooled_f16, const float* __restrict__ q_idx,
                                   const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                   uint16_t* __restrict__ out) {
#if STRATA_SEL_GFX12
    __shared__ __align__(16) _Float16 sq[IDX_HEADS][WQT_R97][IDX_DIM];   // exact 32,768 B -> 2 CTAs/CU!
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.x * WQT_R97;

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
    sel_lds_barrier();

    const int64_t qi_l = q0 + lane;
    int nb_ql = 0, nkv_ql = 0, wid_ql = 0;
    if (qi_l < nq) {
        const int32_t* st = steps + qi_l * kStepCount;
        nkv_ql = st[kStepNKv];
        nb_ql = st[kStepNBid];
        wid_ql = st[kStepWidth];
    }
    const bool sparse_l = (qi_l < nq) && (nkv_ql > wid_ql);
    const int nb_eff_ql = sparse_l ? nb_ql : 0;
    int hi_nbid = nb_eff_ql;
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 1));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 2));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 4));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 8));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 16));
    if (hi_nbid <= 0) return;

    // blockIdx.y == 0 writes the unfinished tail block sentinel 0x7c00 (+inf FP16) for each sparse query
    if (blockIdx.y == 0 && warp == 0 && sparse_l && (nkv_ql - nb_ql * R) > 0 && nb_ql < max_blocks) {
        out[qi_l * max_blocks + nb_ql] = 0x7c00u;
    }

    int lo_nbid = nb_eff_ql;
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 1));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 2));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 4));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 8));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 16));


    const int l16_swz = l16 & 7;
    const bool has_q1 = (q0 + 16) < nq;
    const bool full_q = (q0 + 32) <= nq && ((max_blocks & 1) == 0);

    for (int it = 0; it < WITER_R97; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.y * WITER_R97 + it) * 8 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;
        const int64_t row = b0 + l16;
        const bool rv = row < hi_nbid && row < max_blocks;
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
        if (full_q && (b0 + 16) <= lo_nbid && (b0 + 16) <= max_blocks) {
            // Fast branchless packed uint32_t stores (2x fewer global_store instructions, 4B aligned!)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d0 = acc0[h][i], d1 = acc1[h][i];
                    s0 += d0 > 0.0f ? d0 : 0.0f;
                    s1 += d1 > 0.0f ? d1 : 0.0f;
                }
                const uint32_t h0 = (uint32_t) __builtin_bit_cast(uint16_t, (_Float16) fminf(s0, 65504.f));
                const uint32_t h1 = (uint32_t) __builtin_bit_cast(uint16_t, (_Float16) fminf(s1, 65504.f));
                const uint32_t h0_hi = __shfl_xor_sync(0xffffffffu, h0, 1);
                const uint32_t h1_hi = __shfl_xor_sync(0xffffffffu, h1, 1);
                if ((l16 & 1) == 0) {
                    const int64_t qi0 = q0 + 8 * g + i;
                    *reinterpret_cast<uint32_t*>(&out[qi0 * max_blocks + b]) = h0 | (h0_hi << 16);
                    *reinterpret_cast<uint32_t*>(&out[(qi0 + 16) * max_blocks + b]) = h1 | (h1_hi << 16);
                }
            }
        } else if (b < max_blocks && b < hi_nbid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t qi0 = q0 + 8 * g + i;
                const int nb0 = __shfl_sync(0xffffffffu, nb_eff_ql, 8 * g + i);
                if (qi0 < nq && b < nb0) {
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc0[h][i];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi0 * max_blocks + b] = __builtin_bit_cast(uint16_t, (_Float16) fminf(score, 65504.f));
                }
            }
            if (has_q1) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t qi1 = q0 + 16 + 8 * g + i;
                    const int nb1 = __shfl_sync(0xffffffffu, nb_eff_ql, 16 + 8 * g + i);
                if (qi1 < nq && b < nb1) {
                        float score = 0.0f;
#pragma unroll
                        for (int h = 0; h < IDX_HEADS; ++h) {
                            const float d = acc1[h][i];
                            score += d > 0.0f ? d : 0.0f;
                        }
                        out[qi1 * max_blocks + b] = __builtin_bit_cast(uint16_t, (_Float16) fminf(score, 65504.f));
                    }
                }
            }
        }
    }
#else
    (void) pooled_f16; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#endif
}

// 4-CTA/CU 256-thread FP16-score top-k: reads uint4 (8 FP16 scores/load, 2x less HBM read than FP32 topk_v2!),
// 1024-bin 10-bit histogram (4 KB LDS, zero-bin register accumulator), 1-pass 32-bin resolve, 100% exact tie-break!
struct alignas(16) H16TopkSmem {
    union {
        int hist[4][996];                    // 15,936 B (0x7c00 >> 5 = 992 < 996; total LDS = 16,128 B <= 16,384 B -> 4 CTAs/CU!)
        struct {
            uint16_t ckey[2048];             //  4,096 B (full 15-bit key)
            int32_t  cidx[2048];             //  8,192 B
            uint32_t win[640];               //  2,560 B
        } p2;
    } u;
};

__global__ void __launch_bounds__(256, 4)
block_topk_wide_h16_r9700_kernel(const uint16_t* __restrict__ scores, const int32_t* __restrict__ steps,
                                 int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ H16TopkSmem S;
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

    // Pass 1: 4-way privatized 996-bin histogram on u >> 5 (0..992) + zero-vector skip + pair-coalesced atomicAdd(2*R)!
#pragma unroll
    for (int i = t; i < 3984; i += 256) (&S.u.hist[0][0])[i] = 0;
    sel_lds_barrier();

    int* const my_h = S.u.hist[warp & 3];
    int zcnt = 0;
    auto add_pair = [&](uint32_t w) {
        if (w == 0u) { zcnt += 2 * R; return; }
        const uint32_t b0 = (w & 0xffffu) >> 5;
        const uint32_t b1 = w >> 21;
        if (b0 == b1) {
            if (b0 == 0u) zcnt += 2 * R; else atomicAdd(&my_h[b0], 2 * R);
        } else {
            if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
            if (b1 == 0u) zcnt += R; else atomicAdd(&my_h[b1], R);
        }
    };
    if (t < lead) {
        const uint32_t b0 = (uint32_t) sc[t] >> 5;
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
        const uint32_t b0 = (uint32_t) sc[tail0 + t] >> 5;
        if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
    }
    if (zcnt > 0) atomicAdd(&my_h[0], zcnt);
    if (t == 0 && w_tail > 0 && w_tail < R) {
        atomicAdd(&S.u.hist[0][sc[n_bid] >> 5], w_tail - R);
    }
    sel_lds_barrier();

    // Prefix scan descending across 996 bins (4 bins/thread for t < 249)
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
    sel_lds_barrier();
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
    sel_lds_barrier();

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
        sel_lds_barrier();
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
        sel_lds_barrier();

        const int n_cand = s_n_cand;
        if (n_cand <= 2048 && s_n_gt <= 640) {
            if (t < 32) s_h32[t] = 0;
            sel_lds_barrier();
            for (int i = t; i < n_cand; i += 256) atomicAdd(&s_h32[S.u.p2.ckey[i] & 31u], weight(S.u.p2.cidx[i]));
            sel_lds_barrier();
            if (t == 0) {
                int cum = above0, sd = 0;
                for (int d = 31; d >= 0; --d) {
                    if (cum + s_h32[d] >= width) { sd = d; break; }
                    cum += s_h32[d];
                }
                s_sub_d = sd; s_sub_above = cum;
            }
            sel_lds_barrier();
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
            sel_lds_barrier();
            const int n_gt_all = s_n_gt, n_eq_all = s_n_eq;
            if (n_gt_all + n_eq_all <= 640) {
                if (n_eq_all > 0 && eq_budget > 0) {
                    if (t == 0) s_n_eq = 0;
                    sel_lds_barrier();
                    for (int i = t; i < n_cand; i += 256) {
                        if (S.u.p2.ckey[i] == u_thr) {
                            const int p = atomicAdd(&s_n_eq, 1);
                            S.u.p2.win[n_gt_all + p] = ((uint32_t) S.u.p2.cidx[i] << 3) | (uint32_t) weight(S.u.p2.cidx[i]);
                        }
                    }
                    sel_lds_barrier();
                    int eq_p2 = 1; while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += 256)
                        reinterpret_cast<uint32_t*>(S.u.p2.cidx)[i] = (i < n_eq_all) ? S.u.p2.win[n_gt_all + i] : 0xffffffffu;
                    sel_lds_barrier();
                    w2_bitonic_sort_u32_lds(reinterpret_cast<uint32_t*>(S.u.p2.cidx), eq_p2, t, 256);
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
                    sel_lds_barrier();
                }
                const int n_win = s_n_gt;
                int wp2 = 1; while (wp2 < n_win) wp2 <<= 1;
                for (int i = n_win + t; i < wp2; i += 256) S.u.p2.win[i] = 0xffffffffu;
                sel_lds_barrier();
                w2_bitonic_sort_u32_lds(S.u.p2.win, wp2, t, 256);
                int base_off = 0;
                for (int blk0 = 0; blk0 < n_win; blk0 += 256) {
                    const int idx = blk0 + t;
                    const int c0 = idx < n_win ? (int) (S.u.p2.win[idx] & 7u) : 0;
                    int p0 = c0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(0xffffffffu, p0, o);
                        if (lane >= o) p0 += y;
                    }
                    if (lane == 31) s_wscan[warp] = p0;
                    sel_lds_barrier();
                    int wp = 0;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) wp += s_wscan[w2];
                    const int off = base_off + wp + p0 - c0;
                    if (t == 255) s_sub_above = base_off + wp + p0;
                    sel_lds_barrier();
                    base_off = s_sub_above;
                    if (idx < n_win) {
                        const int32_t b = (int32_t) (S.u.p2.win[idx] >> 3);
                        for (int c = 0; c < c0; ++c) out[off + c] = b * R + c;
                    }
                    sel_lds_barrier();
                }
                return;
            }
        }
    }

    if (t < 32) s_h32[t] = 0;
    sel_lds_barrier();
    for (int64_t b = t; b < nb_valid; b += 256) {
        const uint16_t u = sc[b];
        if ((uint32_t) (u >> 5) == d0) atomicAdd(&s_h32[u & 31u], weight(b));
    }
    sel_lds_barrier();
    if (t == 0) {
        int cum = above0, sd = 0;
        for (int d = 31; d >= 0; --d) {
            if (cum + s_h32[d] >= width) { sd = d; break; }
            cum += s_h32[d];
        }
        s_sub_d = sd; s_sub_above = cum;
    }
    sel_lds_barrier();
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
        sel_lds_barrier();
        int e_wp = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) e_wp += s_wscan[w2];
        const int eq_bef = e_wp + e_ex - (is_eq ? w : 0);
        const int eq_tot = e_wp + e_ex;
        if (t == 255) s_n_eq = eq_tot;
        sel_lds_barrier();
        const int take_eq = (is_eq && eq_bef < eq_rem) ? min(w, eq_rem - eq_bef) : 0;
        const int take = is_gt ? w : take_eq;
        int p_ex = take;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, p_ex, o);
            if (lane >= o) p_ex += y;
        }
        if (lane == 31) s_wscan[warp] = p_ex;
        sel_lds_barrier();
        int p_wp = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) p_wp += s_wscan[w2];
        const int my_off = out_pos + p_wp + p_ex - take;
        if (t == 255) s_n_gt = out_pos + p_wp + p_ex;
        sel_lds_barrier();
        for (int c = 0; c < take; ++c) out[my_off + c] = (int32_t) (b * R + c);
        out_pos = s_n_gt;
        eq_rem = max(0, eq_rem - s_n_eq);
        sel_lds_barrier();
    }
}
#endif   // __HIPCC__

// without full sort (SORT_OUT=false in fast mode; SORT_OUT=true in exact mode sorts only the <=513 winning block IDs).
template <bool SORT_OUT>
__global__ void __launch_bounds__(256)
k_qsa_radix64_expand(const uint64_t* __restrict__ shortlist, const int32_t* __restrict__ shortlist_cnt,
                     const int32_t* __restrict__ steps, int64_t cap,
                     int32_t* __restrict__ ids, int32_t* __restrict__ fail_out) {
    __shared__ uint64_t s_ent[kLsaShortlistCap];
    __shared__ uint32_t s_hist[256];
    __shared__ int s_warp[8];
    __shared__ int s_digit, s_above, s_eq_tot;
    __shared__ uint32_t s_win_b[1024];
    __shared__ int s_win_cnt;

    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    int32_t* out = ids + qi * cap;

    if (n_kv <= width) {
        if (t == 0) fail_out[qi] = 0;
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }

    const int cnt = shortlist_cnt[qi];
    if (cnt <= 0 || cnt > kLsaShortlistCap) {
        if (t == 0) fail_out[qi] = 1;
        return;
    }

    auto weight = [&](uint32_t b) -> int {
        return (int64_t) b < n_bid ? R : (int) (n_kv - n_bid * R);
    };

    const uint64_t* src = shortlist + qi * kLsaShortlistCap;
    int my_cells = 0;
    for (int i = t; i < cnt; i += 256) {
        const uint64_t e = src[i];
        s_ent[i] = e;
        const uint32_t b = ~(uint32_t) e;
        my_cells += weight(b);
    }
    const int cells_before = lsa_block_scan_256(my_cells, s_warp);
    if (t == 255) s_eq_tot = cells_before + my_cells;
    __syncthreads();
    if (s_eq_tot < (int) width) {
        if (t == 0) fail_out[qi] = 1;
        return;
    }
    if (t == 0) fail_out[qi] = 0;

    // 4-pass 8-bit radix cutoff on upper 32 bits (ordered_fp32 score)
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const uint32_t sk = (uint32_t) (e >> 32);
            if ((sk & hi_mask) == (prefix & hi_mask)) {
                const int w = weight(~(uint32_t) e);
                if (w > 0) atomicAdd(&s_hist[(sk >> shift) & 255u], (uint32_t) w);
            }
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= (int) width) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) width - above;

    // Tie-break on lower 32 bits (~block_id) via 4-pass 8-bit radix cutoff only when eq_cells > eq_budget
    int my_eq = 0;
    for (int i = t; i < cnt; i += 256) {
        const uint64_t e = s_ent[i];
        if ((uint32_t) (e >> 32) == thr) my_eq += weight(~(uint32_t) e);
    }
    const int eq_pre = lsa_block_scan_256(my_eq, s_warp);
    if (t == 255) s_eq_tot = eq_pre + my_eq;
    __syncthreads();

    uint32_t id_thr = 0u;
    int id_eq_rem = eq_budget;
    const bool need_id_tie = (eq_budget > 0 && s_eq_tot > eq_budget);
    if (need_id_tie) {
        uint32_t id_pref = 0;
        int id_above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[t] = 0;
            __syncthreads();
            const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int i = t; i < cnt; i += 256) {
                const uint64_t e = s_ent[i];
                if ((uint32_t) (e >> 32) == thr) {
                    const uint32_t inv_b = (uint32_t) e;
                    if ((inv_b & hi_mask) == (id_pref & hi_mask)) {
                        const int w = weight(~inv_b);
                        if (w > 0) atomicAdd(&s_hist[(inv_b >> shift) & 255u], (uint32_t) w);
                    }
                }
            }
            __syncthreads();
            if (t == 0) {
                int cum = id_above, d = 255;
                for (; d > 0; --d) {
                    if (cum + (int) s_hist[d] >= eq_budget) break;
                    cum += (int) s_hist[d];
                }
                s_digit = d;
                s_above = cum;
            }
            __syncthreads();
            id_pref |= (uint32_t) s_digit << shift;
            id_above = s_above;
            __syncthreads();
        }
        id_thr = id_pref;
        id_eq_rem = eq_budget - id_above;
    }

    auto take_cells = [&](uint64_t e) -> int {
        const uint32_t sk = (uint32_t) (e >> 32);
        const uint32_t inv_b = (uint32_t) e;
        const int w = weight(~inv_b);
        if (w <= 0) return 0;
        if (sk > thr) return w;
        if (sk < thr || eq_budget <= 0) return 0;
        if (!need_id_tie) return w;
        if (inv_b > id_thr) return w;
        if (inv_b == id_thr) return id_eq_rem < w ? id_eq_rem : w;
        return 0;
    };

    if constexpr (!SORT_OUT) {
        // Direct emit without any sort!
        int my_sel = 0;
        for (int i = t; i < cnt; i += 256) my_sel += take_cells(s_ent[i]);
        int wpos = lsa_block_scan_256(my_sel, s_warp);
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const int tk = take_cells(e);
            if (tk > 0) {
                const int64_t b = (int64_t) (~(uint32_t) e);
                for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
            }
        }
    } else {
        // Exact mode: collect <= 513 winning blocks (packed (b << 3) | tk) and sort only the winners
        if (t == 0) s_win_cnt = 0;
        __syncthreads();
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const int tk = take_cells(e);
            if (tk > 0) {
                const uint32_t b = ~(uint32_t) e;
                const int pos = atomicAdd(&s_win_cnt, 1);
                if (pos < 1024) s_win_b[pos] = (b << 3) | (uint32_t) tk;
            }
        }
        __syncthreads();
        const int nw = s_win_cnt < 1024 ? s_win_cnt : 1024;
        int n2 = 1;
        while (n2 < nw) n2 <<= 1;
        for (int i = nw + t; i < n2; i += 256) s_win_b[i] = 0xffffffffu;
        __syncthreads();
        for (int kk = 2; kk <= n2; kk <<= 1) {
            for (int j = kk >> 1; j > 0; j >>= 1) {
                for (int i = t; i < n2; i += 256) {
                    const int p = i ^ j;
                    if (p > i) {
                        const bool up = (i & kk) == 0;
                        const uint32_t a = s_win_b[i], b = s_win_b[p];
                        if ((a > b) == up) { s_win_b[i] = b; s_win_b[p] = a; }
                    }
                }
                __syncthreads();
            }
        }
        // Emit cells in ascending block order
        int my_sel = 0;
        const int per = (nw + 255) / 256;
        const int i0 = t * per;
        const int i1 = i0 + per < nw ? i0 + per : nw;
        for (int i = i0; i < i1; ++i) my_sel += (int) (s_win_b[i] & 7u);
        int wpos = lsa_block_scan_256(my_sel, s_warp);
        for (int i = i0; i < i1; ++i) {
            const uint32_t packed = s_win_b[i];
            const int64_t b = (int64_t) (packed >> 3);
            const int tk = (int) (packed & 7u);
            for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

// On-GPU exact fallback (0 D2H sync, 0 score matrix): only runs for queries where fail[qi] != 0
__global__ void __launch_bounds__(256)
k_qsa_lsa_fallback(const float* __restrict__ pooled, const float* __restrict__ dead,
                   const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                   int64_t max_blocks, int64_t cap, const int32_t* __restrict__ fail_in,
                   int32_t* __restrict__ ids) {
    const int64_t qi = blockIdx.x;
    if (fail_in[qi] == 0) return;
    __shared__ uint32_t s_hist[256];
    __shared__ int s_warp[8];
    __shared__ int s_digit, s_above;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }
    const int64_t nb = (n_bid + 1) < max_blocks ? (n_bid + 1) : max_blocks;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    auto score_block = [&](int64_t b) -> uint32_t {
        const float* key = (b == n_bid) ? dead : (pooled + b * IDX_DIM);
        const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
        float sc = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) sc += d;
        }
        if (b == n_bid && (n_kv % R) != 0) sc += 1e9f;
        return order_key(sc);
    };

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = warp; b < nb; b += 8) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t sk = score_block(b);
            if (lane == 0 && (sk & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[(sk >> shift) & 255u], (uint32_t) w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= (int) width) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) width - above;

    // Partition blocks contiguously across 8 warps so output is ascending
    const int64_t per_w = (nb + 7) / 8;
    const int64_t b0 = (int64_t) warp * per_w;
    const int64_t b1 = (b0 + per_w < nb) ? (b0 + per_w) : nb;
    int w_gt = 0, w_eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t sk = score_block(b);
        if (lane == 0) {
            if (sk > thr) w_gt += w;
            else if (sk == thr) w_eq += w;
        }
    }
    if (lane == 0) s_warp[warp] = w_eq;
    __syncthreads();
    int eq_before = 0;
    for (int w = 0; w < warp; ++w) eq_before += s_warp[w];
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > w_eq) my_eq = w_eq;
    __syncthreads();
    if (lane == 0) s_warp[warp] = w_gt + my_eq;
    __syncthreads();
    int wpos = 0;
    for (int w = 0; w < warp; ++w) wpos += s_warp[w];
    int eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t sk = score_block(b);
        if (lane == 0) {
            if (sk > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
            } else if (sk == thr && eq_left > 0) {
                const int tk = eq_left < w ? eq_left : w;
                for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
                eq_left -= tk;
            }
        }
    }
}

struct LsaDevBuf {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};
LsaDevBuf g_lsa_buf[64];

void* lsa_get_scratch(int dev, uint64_t need) {
    if (dev < 0 || dev >= 64) return nullptr;
    if (g_lsa_buf[dev].bytes >= need && g_lsa_buf[dev].ptr) return g_lsa_buf[dev].ptr;
    if (g_lsa_buf[dev].ptr) {
        cudaFree(g_lsa_buf[dev].ptr);
        g_lsa_buf[dev].ptr = nullptr;
        g_lsa_buf[dev].bytes = 0;
    }
    if (cudaMalloc(&g_lsa_buf[dev].ptr, (size_t) need) != cudaSuccess) {
        cudaGetLastError();
        g_lsa_buf[dev].ptr = nullptr;
        return nullptr;
    }
    g_lsa_buf[dev].bytes = need;
    return g_lsa_buf[dev].ptr;
}

}  // namespace
