// qsa: qsa_select_two_pass_consts.cuh - two-pass constants

#pragma once


constexpr int TP1_ITER = 8;      // 32-block tiles per single-pass CTA (its query fragments are loaded once)
constexpr int TPB_T = 512;       // the band kernel's threads (one query per CTA)
static_assert(TPB_T == IDX_HEADS * IDX_DIM, "the band kernel reads one query element per thread");

__device__ __forceinline__ float tp_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float tp_key_float(uint32_t k) {   // order_key's inverse (keys of non-NaN floats)
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}
__device__ __forceinline__ float f16_rn_dev(float x) {
#if STRATA_SEL_SM80
    float r;
    asm("{\n\t"
        "  .reg .b16 h;\n\t"
        "  cvt.rn.f16.f32 h, %1;\n\t"
        "  cvt.f32.f16 %0, h;\n\t"
        "}"
        : "=f"(r)
        : "f"(x));
    return r;
#else
    return x;
#endif
}

// Round-UP non-negative FP32 norm to BF16 (16 bits): exact upper bound, > max finite BF16 / Inf / NaN -> +inf (0x7f80).
__device__ __forceinline__ uint16_t f32_to_bf16_ru_dev(float x) {
    const uint32_t b = __float_as_uint(x);
    if ((b & 0x7fffffffu) == 0u) return 0u;
    if ((b & 0x80000000u) != 0u || b > 0x7f7f0000u) return 0x7f80u;
    return (uint16_t) ((b + 0x0000ffffu) >> 16);
}
__device__ __forceinline__ float2 unpack_kn_bf16_dev(uint32_t p) {
    return make_float2(__uint_as_float(p << 16), __uint_as_float(p & 0xffff0000u));
}

// The single-pass enclosure of block b's 3xTF32 score from its single-pass score s: [lo, hi], eps rounded up and the
// ends rounded outwards.  False: no bound (a non-finite score, norm or coefficient, or a bound past kMaxEps).
__device__ __forceinline__ bool tp_interval(float s, float2 kn, float P, float Q, float& lo, float& hi, float& e) {
    e = __fmaf_ru(P, kn.y, __fmaf_ru(Q, kn.x, tp::kAbs));
    if (!(e <= tp::kMaxEps) || !(fabsf(s) <= FLT_MAX)) return false;
    lo = __fsub_rd(s, e);
    hi = __fadd_ru(s, e);
    return true;
}

// The key norms (upper bounds): per pooled block |tf32(k)| and |tf32(k - tf32(k))|, the split block_scores_tc_kernel
// makes, in double with every operation rounded up; a non-finite norm becomes +inf (its blocks are never bounded).
__global__ void __launch_bounds__(256) tp_keys_kernel(const float* __restrict__ pooled, int64_t n_blocks,
                                                      float2* __restrict__ kn) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = reinterpret_cast<const float4*>(pooled + b * IDX_DIM)[lane];
    const float x[4] = {v.x, v.y, v.z, v.w};
    double sh = 0.0, sl = 0.0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float h = __uint_as_float(tf32_hi(x[j]));
        const float l = __uint_as_float(tf32_hi(x[j] - h));
        sh = __dadd_ru(sh, __dmul_ru((double) h, (double) h));
        sl = __dadd_ru(sl, __dmul_ru((double) l, (double) l));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sh = __dadd_ru(sh, __shfl_xor_sync(0xffffffffu, sh, o));
        sl = __dadd_ru(sl, __shfl_xor_sync(0xffffffffu, sl, o));
    }
    if (lane == 0) {
        float kh = __double2float_ru(__dsqrt_ru(sh)), kl = __double2float_ru(__dsqrt_ru(sl));
        if (!(kh <= FLT_MAX)) kh = tp_inf();
        if (!(kl <= FLT_MAX)) kl = tp_inf();
        kn[b] = make_float2(kh, kl);
    }
}

// STRATA_SELECT_F16_EXACT=1 Pass 0: per pooled block upper-bound norms (|kf|_2, |r_k|_2) in binary64 rounded up,
// where r_k = max(|(kh - kf) + kl|, |kl|).  Any element failing |x| <= 65504.0f (FP16 overflow, Inf or NaN) forces
// kn[b] = (+inf, +inf) so tp_interval fails closed and triggers an exact 3xTF32 full rescore.
__global__ void __launch_bounds__(256) tp_keys_f16_kernel(const float* __restrict__ pooled, int64_t n_blocks,
                                                          float2* __restrict__ kn) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = reinterpret_cast<const float4*>(pooled + b * IDX_DIM)[lane];
    const float x[4] = {v.x, v.y, v.z, v.w};
    double sf = 0.0, sd = 0.0;
    bool bad = false;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!(fabsf(x[j]) <= tp::kF16MaxFinite)) {
            bad = true;
        } else {
            const float xh = __uint_as_float(tf32_hi(x[j]));
            const float xl = __uint_as_float(tf32_hi(x[j] - xh));
            const float xf = f16_rn_dev(x[j]);
            const double d = fmax(fabs(((double) xh - (double) xf) + (double) xl), fabs((double) xl));
            sf = __dadd_ru(sf, __dmul_ru((double) xf, (double) xf));
            sd = __dadd_ru(sd, __dmul_ru(d, d));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sf = __dadd_ru(sf, __shfl_xor_sync(0xffffffffu, sf, o));
        sd = __dadd_ru(sd, __shfl_xor_sync(0xffffffffu, sd, o));
    }
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) {
        if (bad) {
            kn[b] = make_float2(tp_inf(), tp_inf());
        } else {
            float kf = __double2float_ru(__dsqrt_ru(sf)), kd = __double2float_ru(__dsqrt_ru(sd));
            if (!(kf <= FLT_MAX)) kf = tp_inf();
            if (!(kd <= FLT_MAX)) kd = tp_inf();
            kn[b] = make_float2(kf, kd);
        }
    }
}

// STRATA_SELECT_F16_EXACT=2|3 Pass 0: packed round-UP BF16 norms uint32_t {bf16_ru(kf), bf16_ru(kd)} (4 B/block).
// Fp32Norm=true (STRATA_SELECT_F16_FP32_NORM=1): pure-FP32 directed-rounding reduction (zero FP64 instructions;
// mathematically sound upper bound with identical |x| <= 65504.0f and non-finite -> +inf fail-closed guards).
template <bool Fp32Norm = false>
__global__ void __launch_bounds__(256) tp_keys_f16_v2_kernel(const float* __restrict__ pooled, int64_t n_blocks,
                                                             uint32_t* __restrict__ kn_bf16) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = reinterpret_cast<const float4*>(pooled + b * IDX_DIM)[lane];
    const float x[4] = {v.x, v.y, v.z, v.w};
    bool bad = false;
    if constexpr (Fp32Norm) {
        float sf = 0.0f, sd = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!(fabsf(x[j]) <= tp::kF16MaxFinite)) {
                bad = true;
            } else {
                const float xh = __uint_as_float(tf32_hi(x[j]));
                const float xl = __uint_as_float(tf32_hi(x[j] - xh));
                const float xf = f16_rn_dev(x[j]);
                const float d_lo = __fadd_rd(__fsub_rd(xh, xf), xl);
                const float d_hi = __fadd_ru(__fsub_ru(xh, xf), xl);
                const float d = fmaxf(fmaxf(fabsf(d_lo), fabsf(d_hi)), fabsf(xl));
                sf = __fmaf_ru(xf, xf, sf);
                sd = __fmaf_ru(d, d, sd);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sf = __fadd_ru(sf, __shfl_xor_sync(0xffffffffu, sf, o));
            sd = __fadd_ru(sd, __shfl_xor_sync(0xffffffffu, sd, o));
        }
        bad = __any_sync(0xffffffffu, bad);
        if (lane == 0) {
            if (bad) {
                kn_bf16[b] = 0x7f807f80u;
            } else {
                const float kf = __fsqrt_ru(sf);
                const float kd = __fsqrt_ru(sd);
                const uint16_t hkf = (kf <= FLT_MAX) ? f32_to_bf16_ru_dev(kf) : 0x7f80u;
                const uint16_t hkd = (kd <= FLT_MAX) ? f32_to_bf16_ru_dev(kd) : 0x7f80u;
                kn_bf16[b] = (uint32_t) hkf | ((uint32_t) hkd << 16);
            }
        }
    } else {
        double sf = 0.0, sd = 0.0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!(fabsf(x[j]) <= tp::kF16MaxFinite)) {
                bad = true;
            } else {
                const float xh = __uint_as_float(tf32_hi(x[j]));
                const float xl = __uint_as_float(tf32_hi(x[j] - xh));
                const float xf = f16_rn_dev(x[j]);
                const double d = fmax(fabs(((double) xh - (double) xf) + (double) xl), fabs((double) xl));
                sf = __dadd_ru(sf, __dmul_ru((double) xf, (double) xf));
                sd = __dadd_ru(sd, __dmul_ru(d, d));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sf = __dadd_ru(sf, __shfl_xor_sync(0xffffffffu, sf, o));
            sd = __dadd_ru(sd, __shfl_xor_sync(0xffffffffu, sd, o));
        }
        bad = __any_sync(0xffffffffu, bad);
        if (lane == 0) {
            if (bad) {
                kn_bf16[b] = 0x7f807f80u;
            } else {
                const float kf = __double2float_ru(__dsqrt_ru(sf));
                const float kd = __double2float_ru(__dsqrt_ru(sd));
                const uint16_t hkf = (kf <= FLT_MAX) ? f32_to_bf16_ru_dev(kf) : 0x7f80u;
                const uint16_t hkd = (kd <= FLT_MAX) ? f32_to_bf16_ru_dev(kd) : 0x7f80u;
                kn_bf16[b] = (uint32_t) hkf | ((uint32_t) hkd << 16);
            }
        }
    }
}

// STRATA_SELECT_F16_EXACT=2|3 Pass 1: FP16 m16n8k16 Pass 1 plus zeroing per-16-query-tile flags, union counts, and
// deduplication bitmaps on blockIdx.y == 0 before the early exit.
// Fast=true (STRATA_SELECT_F16_FAST=1): 0-way bank-conflict XOR-swizzled s_f16[8][64] with 1-way STS.64 write
// and 1-way LDS.32 read.
template <bool Fast = false>
__global__ void __launch_bounds__(128) tp_pack_keys(const float2* __restrict__ k, uint2* __restrict__ dst,
                                                    int64_t reach) {
    const int t = threadIdx.x;
    const int64_t row_base = (int64_t) blockIdx.x * 8;
    const int s = t >> 4, lane16 = t & 15, r_out = lane16 >> 1, tig0 = (lane16 & 1) * 2;
    const int64_t tile32 = row_base >> 5, n = (row_base >> 3) & 3;
    const int64_t dst_idx = tile32 * 1024 + (int64_t) s * 128 + n * 32 + r_out * 4 + tig0;
    if constexpr (Fast) {
        __shared__ __align__(16) uint32_t s_f16[8][64];   // 2,048 B: 0-way STS.64 write & 0-way LDS.32 read
#pragma unroll
        for (int i = t; i < 256; i += 128) {
            const int r = i >> 5, c4 = i & 31;
            const int64_t row = row_base + r;
            const float4 v = (row < reach) ? __ldg(reinterpret_cast<const float4*>(k + row * 64) + c4)
                                           : make_float4(0.f, 0.f, 0.f, 0.f);
            const uint32_t p0 = pack_f16x2<false>(v.x, v.y);
            const uint32_t p1 = pack_f16x2<false>(v.z, v.w);
            const int col2 = (2 * c4) ^ ((r & 7) << 2);
            const bool swap_odd = ((c4 >> 2) & 1) != 0;
            *reinterpret_cast<uint2*>(&s_f16[r][col2]) = swap_odd ? make_uint2(p1, p0) : make_uint2(p0, p1);
        }
        __syncthreads();
        auto rd = [&](int col) -> uint32_t {
            return s_f16[r_out][col ^ ((r_out & 7) << 2) ^ ((col >> 3) & 1)];
        };
        *reinterpret_cast<uint4*>(dst + dst_idx) =
            make_uint4(rd(8 * s + tig0), rd(8 * s + 4 + tig0), rd(8 * s + tig0 + 1), rd(8 * s + 4 + tig0 + 1));
    } else {
        __shared__ __align__(16) uint32_t s_f16[8][65];   // 2,080 B
#pragma unroll
        for (int i = t; i < 256; i += 128) {
            const int r = i >> 5, c4 = i & 31;
            const int64_t row = row_base + r;
            const float4 v = (row < reach) ? reinterpret_cast<const float4*>(k + row * 64)[c4]
                                           : make_float4(0.f, 0.f, 0.f, 0.f);
            s_f16[r][2 * c4]     = pack_f16x2<false>(v.x, v.y);
            s_f16[r][2 * c4 + 1] = pack_f16x2<false>(v.z, v.w);
        }
        __syncthreads();
        *reinterpret_cast<uint4*>(dst + dst_idx) =
            make_uint4(s_f16[r_out][8 * s + tig0], s_f16[r_out][8 * s + 4 + tig0],
                       s_f16[r_out][8 * s + tig0 + 1], s_f16[r_out][8 * s + 4 + tig0 + 1]);
    }
}

// Non-overlapping sK (8,192 B) + XOR-swizzled red (16,384 B) = 24,576 B (4 CTAs/SM on sm_120a, 2 barriers/tile vs 4).
struct SmemTcV2F16Fast {
    uint32_t sK[TCF_NB][IDX_DIM / 2];         //  8,192 B
    float red[IDX_HEADS][TCF_QT][TCF_NB];     // 16,384 B (XOR-swizzled by (r & 3) << 3: 1-way STS.64 & LDS.32)
};
static_assert(sizeof(SmemTcV2F16Fast) == 24576, "SmemTcV2F16Fast must stay <= 24 KiB for 4 CTAs/SM on sm_120a");

template<bool Packed, bool Fast = false>
__global__ void __launch_bounds__(128, 3)
tp_score1_f16_v2_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                        const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                        int64_t mask_words, float* __restrict__ out, int* __restrict__ tiles,
                        int* __restrict__ tile_ucnt, uint32_t* __restrict__ tile_mask, const uint2* __restrict__ packed) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach;
    (void) mask_words; (void) out; (void) tiles; (void) tile_ucnt; (void) tile_mask; (void) packed;
    __trap();
#else
    using SmemT = typename std::conditional<Fast, SmemTcV2F16Fast, SmemTcV2F16>::type;
    __shared__ __align__(16) SmemT U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int qtiles16 = (int) ((nq + TC_QT - 1) / TC_QT);
    if (blockIdx.y == 0) {
        if (t < 2) {
            const int t16 = (int) blockIdx.x * 2 + t;
            if (t16 < qtiles16) {
                tiles[t16] = 0;
                tile_ucnt[t16] = 0;
            }
        }
        const int64_t clear_w4 = (reach + 127) / 128;
        const int64_t mw4 = mask_words >> 2;
        const int64_t n_w4 = clear_w4 < mw4 ? clear_w4 : mw4;
        for (int sub = 0; sub < 2; ++sub) {
            const int t16 = (int) blockIdx.x * 2 + sub;
            if (t16 >= qtiles16) break;
            uint4* dst4 = reinterpret_cast<uint4*>(tile_mask + (int64_t) t16 * mask_words);
            for (int64_t i = t; i < n_w4; i += 128) dst4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const int64_t q0 = (int64_t) blockIdx.x * TCF_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TCF_ITER * TCF_NB;
    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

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
        if constexpr (!Fast) __syncthreads();
        if constexpr (Packed) {
            const uint4* pk4 = reinterpret_cast<const uint4*>(packed + b0 * 32);
            uint4* sk4 = reinterpret_cast<uint4*>(&U.sK[0][0]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sk4[t + i * 128] = Fast ? __ldg(pk4 + t + i * 128) : pk4[t + i * 128];
            }
        } else {
            const bool full_tile = (b0 + TCF_NB <= b_lim);
#pragma unroll 1
            for (int i = t; i < TCF_NB * (IDX_DIM / 4); i += 128) {
                const int r = i >> 5, c = i & 31;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (full_tile || b0 + r < b_lim) {
                    const float4* ptr = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM) + c;
                    v = Fast ? __ldg(ptr) : *ptr;
                }
                const uint32_t p0 = pack_f16x2<false>(v.x, v.y);
                const uint32_t p1 = pack_f16x2<false>(v.z, v.w);
                const int col_swz = (2 * c) ^ ((r & 7) << 2);
                *reinterpret_cast<uint2*>(&U.sK[r][col_swz]) = make_uint2(p0, p1);
            }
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
            const int c0 = (8 * s + tig) ^ swz;
            const int c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t k0, k1;
                if constexpr (Packed) {
                    const uint2 pair = reinterpret_cast<const uint2*>(&U.sK[0][0])[(s * 4 + n) * 32 + lane];
                    k0 = pair.x;
                    k1 = pair.y;
                } else {
                    const uint32_t* kr = &U.sK[n * 8 + gid][0];
                    k0 = kr[c0];
                    k1 = kr[c1];
                }
                mma_f16_k16<false>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<false>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
        if constexpr (!Fast) __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const int c_swz = Fast ? (c ^ ((gid & 3) << 3)) : c;
            *reinterpret_cast<float2*>(&U.red[h][gid][c_swz]) =
                make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c_swz]) =
                make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid][c_swz]) =
                make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid + 8][c_swz]) =
                make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
        }
        __syncthreads();
        for (int e = t; e < TCF_QT * TCF_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            const int c_rd = Fast ? (c ^ ((r & 3) << 3)) : c;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c_rd];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

// STRATA_SELECT_F16_SINGLEPASS=1 (Wave 5-5, observable-op parity, sm_80+):
// Single-pass FP16 m16n8k16 block scorer with folded exact FP32 dead-tail scoring on blockIdx.y == 0 (zero extra
// tail-kernel launch, zero norm computation, zero tile_mask zeroing). Uses SmemTcV2F16Fast (24 KiB -> 4 CTAs/SM
// on sm_120a, 2 barriers/tile, STACK:0 LOCAL:0).
template <bool Packed>
__global__ void __launch_bounds__(128, 3)
tp_score1_f16_singlepass_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                                const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int64_t nq,
                                int64_t max_blocks, int64_t reach, float* __restrict__ out,
                                const uint2* __restrict__ packed) {
#if !STRATA_SEL_SM80 || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
    (void) pooled; (void) dead; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach;
    (void) out; (void) packed;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2F16Fast U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TCF_QT;

    // Folded exact block_scores_tail_kernel on blockIdx.y == 0 (before early exit so n_bid == 0 is always scored).
    if (blockIdx.y == 0) {
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(dead) + lane);
        for (int r = h; r < TCF_QT; r += IDX_HEADS) {
            const int64_t qi = q0 + r;
            if (qi >= nq) break;
            const int32_t* st = steps + qi * kStepCount;
            const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
            if (n_bid >= max_blocks) continue;
            const float* q_row = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                const float4 q4 = __ldg(reinterpret_cast<const float4*>(q_row + hh * IDX_DIM));
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (n_kv % R != 0) score += 1e9f;
                out[qi * max_blocks + n_bid] = score;
            }
        }
    }

    const int64_t b_first = (int64_t) blockIdx.y * TCF_ITER * TCF_NB;
    const int my_nbid = (q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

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
            const float2 va0 = ra ? __ldg(qa2 + 8 * s + tig)     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? __ldg(qb2 + 8 * s + tig)     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? __ldg(qa2 + 8 * s + 4 + tig) : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? __ldg(qb2 + 8 * s + 4 + tig) : make_float2(0.f, 0.f);
            aq[m][s][0] = pack_f16x2<false>(va0.x, va0.y);
            aq[m][s][1] = pack_f16x2<false>(vb0.x, vb0.y);
            aq[m][s][2] = pack_f16x2<false>(va1.x, va1.y);
            aq[m][s][3] = pack_f16x2<false>(vb1.x, vb1.y);
        }
    }

    for (int it = 0; it < TCF_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TCF_ITER + it) * TCF_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        if constexpr (Packed) {
            const uint4* pk4 = reinterpret_cast<const uint4*>(packed + b0 * 32);
            uint4* sk4 = reinterpret_cast<uint4*>(&U.sK[0][0]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sk4[t + i * 128] = __ldg(pk4 + t + i * 128);
            }
        } else {
            const bool full_tile = (b0 + TCF_NB <= b_lim);
#pragma unroll 1
            for (int i = t; i < TCF_NB * (IDX_DIM / 4); i += 128) {
                const int r = i >> 5, c = i & 31;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (full_tile || b0 + r < b_lim) {
                    v = __ldg(reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM) + c);
                }
                const uint32_t p0 = pack_f16x2<false>(v.x, v.y);
                const uint32_t p1 = pack_f16x2<false>(v.z, v.w);
                const int col_swz = (2 * c) ^ ((r & 7) << 2);
                *reinterpret_cast<uint2*>(&U.sK[r][col_swz]) = make_uint2(p0, p1);
            }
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
            const int c0 = (8 * s + tig) ^ swz;
            const int c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t k0, k1;
                if constexpr (Packed) {
                    const uint2 pair = reinterpret_cast<const uint2*>(&U.sK[0][0])[(s * 4 + n) * 32 + lane];
                    k0 = pair.x;
                    k1 = pair.y;
                } else {
                    const uint32_t* kr = &U.sK[n * 8 + gid][0];
                    k0 = kr[c0];
                    k1 = kr[c1];
                }
                mma_f16_k16<false>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<false>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
            }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const int c_swz = c ^ ((gid & 3) << 3);
            *reinterpret_cast<float2*>(&U.red[h][gid][c_swz]) =
                make_float2(fmaxf(acc0[n][0], 0.0f), fmaxf(acc0[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c_swz]) =
                make_float2(fmaxf(acc0[n][2], 0.0f), fmaxf(acc0[n][3], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid][c_swz]) =
                make_float2(fmaxf(acc1[n][0], 0.0f), fmaxf(acc1[n][1], 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][16 + gid + 8][c_swz]) =
                make_float2(fmaxf(acc1[n][2], 0.0f), fmaxf(acc1[n][3], 0.0f));
        }
        __syncthreads();
        for (int e = t; e < TCF_QT * TCF_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            const int c_rd = c ^ ((r & 3) << 3);
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c_rd];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

// STRATA_SELECT_F16_SINGLEPASS=1 direct top-K radix selector (sm_80+, 512 threads, 21.5 KiB SMEM, STACK:0 LOCAL:0):
//   - For nb_valid <= 8192 (all contexts up to 32K, covering every sparse chunk with blocks >= 512): loads scores
//     EXACTLY ONCE into register array kreg[16], builds a 4096-bin 12-bit histogram skipping zeros via zcnt, and
//     compacts >d0 winners + ==d0 candidates directly from registers (zero second global read!).
//   - For nb_valid > 8192 (64K-256K+): seamlessly runs 2-pass coalesced float4 12-bit radix.
//   - SMEM 20-bit resolve with TieFast short-circuit, lowest-index tie-break, bitonic sort, vectorized int4 emit,
//     and exact streaming fallback on degenerate distributions (0-ULP bit-exact to block_topk_kernel on its input scores).
