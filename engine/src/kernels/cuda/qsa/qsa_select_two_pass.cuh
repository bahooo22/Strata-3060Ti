// qsa: STRATA_SELECT_TWO_PASS - the prompt path block scores in two precisions (CUDA) with the HIP stubs

#pragma once

// ==== STRATA_SELECT_TWO_PASS (the prompt path's block scores in two precisions; qsa_two_pass.hpp has the bound) ====
// qsa_block_scores_tc computes every block score in 3xTF32.  Here every block is scored once in single-pass TF32
// (S1), a per-block bound eps encloses today's 3xTF32 score S3 in [S1 - eps, S1 + eps], and only the blocks whose
// interval reaches the query's top-k cut-off are scored again, with block_scores_tc_kernel's arithmetic, bit for bit.
// qsa_block_topk then reads a row whose every block lies on the same side of the threshold as in today's row and
// whose blocks at the threshold hold today's exact scores: the same threshold, the same ties, the same cells.  The row
// itself is not today's (kept blocks hold S1), so it is for qsa_block_topk only: nothing else reads m.sel_scores.
#if !defined(__HIPCC__)
__device__ unsigned long long g_tp_stats[two_pass::kStatCount];

namespace {
namespace tp = strata::kernels::two_pass;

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
__global__ void __launch_bounds__(W2_T, 2)
tp_topk_singlepass_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                          int64_t cap, int32_t* __restrict__ ids) {
#if !STRATA_SEL_SM80 || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
    (void) scores; (void) steps; (void) max_blocks; (void) cap; (void) ids;
    __trap();
#else
    __shared__ __align__(16) W2Smem U;
    __shared__ uint32_t s_win[W2_MAX_WIN];   //  4,096 B
    __shared__ int s_h2[256];                //  1,024 B
    __shared__ int s_wscan[W2_WARPS];        //     64 B
    __shared__ int s_d0, s_above0, s_eq0, s_n_gt, s_n_cand, s_n_eq, s_digit, s_above;
    __shared__ uint32_t s_bmin, s_bmax;

    const int qi = (int) blockIdx.x;
    const int32_t* st = steps + (int64_t) qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int width = st[kStepWidth];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        int32_t* out = ids + (int64_t) qi * cap;
        for (int j = t; j < n_kv; j += W2_T) out[j] = j;
        return;
    }
    const float* sc = scores + (int64_t) qi * max_blocks;
    const int w_tail = n_kv - n_bid * R;
    const int nb_valid = w_tail > 0 ? (n_bid + 1) : n_bid;
    auto weight = [&](int b) -> int { return b < n_bid ? R : w_tail; };

    auto write_cells = [&](int32_t* out, int32_t b, int cnt, int off) {
        if (cnt == 4) {
            const int32_t base = b * R;
            int32_t* dst = out + off;
            const uintptr_t p = reinterpret_cast<uintptr_t>(dst);
            if ((p & 15u) == 0u) {
                *reinterpret_cast<int4*>(dst) = make_int4(base, base + 1, base + 2, base + 3);
                return;
            }
            if ((p & 7u) == 0u) {
                reinterpret_cast<int2*>(dst)[0] = make_int2(base, base + 1);
                reinterpret_cast<int2*>(dst)[1] = make_int2(base + 2, base + 3);
                return;
            }
        }
        for (int c = 0; c < cnt; ++c) out[off + c] = b * R + c;
    };

#pragma unroll
    for (int i = t; i < W2_BINS; i += W2_T) U.hist[i] = 0;
    __syncthreads();

    const bool reg_mode = (nb_valid <= W2_T * 16);
    uint32_t kreg[16];

    if (reg_mode) {
        const unsigned al = (unsigned) (reinterpret_cast<uintptr_t>(sc) & 15u);
        int zcnt = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = (j * W2_T + t) * 4;
            if (b + 3 < nb_valid) {
                float4 v;
                if (al == 0u) {
                    v = *reinterpret_cast<const float4*>(sc + b);
                } else if ((al & 7u) == 0u) {
                    const float2 v0 = *reinterpret_cast<const float2*>(sc + b);
                    const float2 v1 = *reinterpret_cast<const float2*>(sc + b + 2);
                    v = make_float4(v0.x, v0.y, v1.x, v1.y);
                } else {
                    v = make_float4(sc[b + 0], sc[b + 1], sc[b + 2], sc[b + 3]);
                }
                const uint32_t k0 = order_key(v.x);
                const uint32_t k1 = order_key(v.y);
                const uint32_t k2 = order_key(v.z);
                const uint32_t k3 = order_key(v.w);
                kreg[j * 4 + 0] = k0;
                kreg[j * 4 + 1] = k1;
                kreg[j * 4 + 2] = k2;
                kreg[j * 4 + 3] = k3;
                if (v.x == 0.0f) zcnt += R; else atomicAdd(&U.hist[k0 >> 20], R);
                if (v.y == 0.0f) zcnt += R; else atomicAdd(&U.hist[k1 >> 20], R);
                if (v.z == 0.0f) zcnt += R; else atomicAdd(&U.hist[k2 >> 20], R);
                if (v.w == 0.0f) zcnt += R; else atomicAdd(&U.hist[k3 >> 20], R);
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t kc = 0u;
                    if (b + c < nb_valid) {
                        const float vc = sc[b + c];
                        kc = order_key(vc);
                        if (vc == 0.0f) zcnt += R;
                        else atomicAdd(&U.hist[kc >> 20], R);
                    }
                    kreg[j * 4 + c] = kc;
                }
            }
        }
        if (zcnt > 0) atomicAdd(&U.hist[order_key(0.0f) >> 20], zcnt);
    } else {
        int lead = (int) (((16u - (unsigned) (reinterpret_cast<uintptr_t>(sc) & 15u)) >> 2) & 3u);
        if (lead > nb_valid) lead = nb_valid;
        const int n4 = (nb_valid - lead) >> 2;
        const int tail0 = lead + (n4 << 2);
        const float4* sc4 = reinterpret_cast<const float4*>(sc + lead);
        int zcnt = 0;
        if (t < lead) {
            const float v = sc[t];
            if (v == 0.0f) zcnt += R;
            else atomicAdd(&U.hist[order_key(v) >> 20], R);
        }
        for (int i = t; i < n4; i += W2_T) {
            const float4 v = sc4[i];
            if (v.x == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.x) >> 20], R);
            if (v.y == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.y) >> 20], R);
            if (v.z == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.z) >> 20], R);
            if (v.w == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.w) >> 20], R);
        }
        if (zcnt > 0) atomicAdd(&U.hist[order_key(0.0f) >> 20], zcnt);
        if (tail0 + t < nb_valid) atomicAdd(&U.hist[order_key(sc[tail0 + t]) >> 20], R);
    }
    if (t == 0 && w_tail > 0 && w_tail < R) {
        atomicAdd(&U.hist[order_key(sc[n_bid]) >> 20], w_tail - R);
    }
    __syncthreads();

    int local = 0;
    const int base_desc = (W2_BINS - 1) - 8 * t;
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
    for (int w2 = 0; w2 < W2_WARPS; ++w2) {
        if (w2 < warp) prev += s_wscan[w2];
    }
    const int before_t = prev + x - local;
    const int after_t = prev + x;
    if (before_t < width && (after_t >= width || t == W2_T - 1)) {
        int cum = before_t;
        int found = base_desc - 7;
        int found_before = cum;
        int found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bin = base_desc - j;
            const int cnt = U.hist[bin];
            if (cum + cnt >= width) {
                found = bin;
                found_before = cum;
                found_cnt = cnt;
                break;
            }
            cum += cnt;
        }
        s_d0 = found;
        s_above0 = found_before;
        s_eq0 = found_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const bool fast_ok = (width <= 2048) && (s_eq0 <= W2_MAX_CAND * R);
    if (fast_ok) {
        if (t == 0) {
            s_n_gt = 0; s_n_cand = 0; s_n_eq = 0;
            s_bmin = 0xffffffffu; s_bmax = 0u;
        }
        __syncthreads();

        uint32_t p1_min = 0xffffffffu, p1_max = 0u;
        bool p1_hit = false;
        auto push_key = [&](int b, uint32_t k) {
            const uint32_t hi = k >> 20;
            if (hi > d0) {
                const int p = atomicAdd(&s_n_gt, 1);
                if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
            } else if (hi == d0) {
                if (k < p1_min) p1_min = k;
                if (k > p1_max) p1_max = k;
                p1_hit = true;
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < W2_MAX_CAND) {
                    U.c.ckey[p] = k;
                    U.c.cidx[p] = (int32_t) b;
                }
            }
        };

        if (reg_mode) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = (j * W2_T + t) * 4;
                if (b < nb_valid) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (b + c < nb_valid) push_key(b + c, kreg[j * 4 + c]);
                    }
                }
            }
        } else {
            int lead = (int) (((16u - (unsigned) (reinterpret_cast<uintptr_t>(sc) & 15u)) >> 2) & 3u);
            if (lead > nb_valid) lead = nb_valid;
            const int n4 = (nb_valid - lead) >> 2;
            const int tail0 = lead + (n4 << 2);
            const float4* sc4 = reinterpret_cast<const float4*>(sc + lead);
            if (t < lead) push_key(t, order_key(sc[t]));
            for (int i = t; i < n4; i += W2_T) {
                const float4 v = sc4[i];
                const int b = lead + (i << 2);
                push_key(b + 0, order_key(v.x));
                push_key(b + 1, order_key(v.y));
                push_key(b + 2, order_key(v.z));
                push_key(b + 3, order_key(v.w));
            }
            if (tail0 + t < nb_valid) push_key(tail0 + t, order_key(sc[tail0 + t]));
        }

        if (__ballot_sync(0xffffffffu, p1_hit) != 0u) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const uint32_t ym = __shfl_xor_sync(0xffffffffu, p1_min, o);
                const uint32_t yx = __shfl_xor_sync(0xffffffffu, p1_max, o);
                if (ym < p1_min) p1_min = ym;
                if (yx > p1_max) p1_max = yx;
            }
            if (lane == 0) {
                atomicMin(&s_bmin, p1_min);
                atomicMax(&s_bmax, p1_max);
            }
        }
        __syncthreads();

        const int above0 = s_above0;
        const int eq0 = s_eq0;
        const int n_cand = s_n_cand;
        if (n_cand <= W2_MAX_CAND && s_n_gt <= W2_MAX_WIN) {
            bool tie_all = false;
            uint32_t thr = 0u;
            int eq_budget = 0;
            if (n_cand > 0 && s_bmin <= s_bmax && s_bmin == s_bmax && above0 + eq0 >= width) {
                tie_all = true;
                thr = s_bmin;
                eq_budget = width - above0;
            }
            if (!tie_all) {
                uint32_t prefix = d0 << 20;
                int above = above0;
                const int shifts[3] = {12, 4, 0};
                const uint32_t masks[3] = {0xffu, 0xffu, 0x0fu};
                const uint32_t hi_masks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
#pragma unroll
                for (int pass = 0; pass < 3; ++pass) {
                    const int sh = shifts[pass];
                    const uint32_t mk = masks[pass];
                    const uint32_t hmk = hi_masks[pass];
                    if (t < 256) s_h2[t] = 0;
                    if (t == 0) { s_bmin = 0xffffffffu; s_bmax = 0u; }
                    __syncthreads();
                    uint32_t lmin = 0xffffffffu, lmax = 0u;
                    bool hit = false;
                    for (int i = t; i < n_cand; i += W2_T) {
                        const uint32_t k = U.c.ckey[i];
                        if ((k & hmk) == prefix) {
                            atomicAdd(&s_h2[(k >> sh) & mk], weight(U.c.cidx[i]));
                            if (k < lmin) lmin = k;
                            if (k > lmax) lmax = k;
                            hit = true;
                        }
                    }
                    if (__ballot_sync(0xffffffffu, hit) != 0u) {
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            lmin = min(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
                            lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
                        }
                        if (lane == 0) {
                            atomicMin(&s_bmin, lmin);
                            atomicMax(&s_bmax, lmax);
                        }
                    }
                    __syncthreads();
                    if (s_bmin <= s_bmax && s_bmin == s_bmax && above + s_h2[(s_bmin >> sh) & mk] >= width) {
                        prefix = s_bmin;
                        __syncthreads();
                        break;
                    }
                    int rbin = 0, v = 0, sx = 0;
                    if (t < 256) {
                        rbin = 255 - t;
                        v = s_h2[rbin];
                        sx = v;
#pragma unroll
                        for (int o = 1; o < 32; o <<= 1) {
                            const int sy = __shfl_up_sync(0xffffffffu, sx, o);
                            if (lane >= o) sx += sy;
                        }
                        if (lane == 31) s_wscan[warp] = sx;
                    }
                    __syncthreads();
                    if (t < 256) {
                        int inc = sx;
#pragma unroll
                        for (int w2 = 0; w2 < 8; ++w2) {
                            if (w2 < warp) inc += s_wscan[w2];
                        }
                        const int bef = above + inc - v;
                        if (bef < width && (above + inc >= width || t == 255)) {
                            s_digit = rbin;
                            s_above = bef;
                        }
                    }
                    __syncthreads();
                    prefix |= ((uint32_t) s_digit << sh);
                    above = s_above;
                }
                thr = prefix;
                eq_budget = width - above;
                for (int i = t; i < n_cand; i += W2_T) {
                    const uint32_t k = U.c.ckey[i];
                    if (k > thr) {
                        const int p = atomicAdd(&s_n_gt, 1);
                        if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) U.c.cidx[i] << 3) | (uint32_t) weight(U.c.cidx[i]);
                    } else if (k == thr) {
                        atomicAdd(&s_n_eq, 1);
                    }
                }
                __syncthreads();
            }

            const int n_gt_all = s_n_gt;
            const int n_eq_all = tie_all ? n_cand : s_n_eq;
            if (n_gt_all + n_eq_all <= W2_MAX_WIN) {
                if (n_eq_all == 1 && eq_budget > 0) {
                    if (tie_all) {
                        if (t == 0) {
                            const int32_t b = U.c.cidx[0];
                            const int w = weight(b);
                            const int tk = eq_budget < w ? eq_budget : w;
                            s_win[n_gt_all] = ((uint32_t) b << 3) | (uint32_t) tk;
                            s_n_gt = n_gt_all + 1;
                        }
                        __syncthreads();
                    } else {
                        for (int i = t; i < n_cand; i += W2_T) {
                            if (U.c.ckey[i] == thr) {
                                const int32_t b = U.c.cidx[i];
                                const int w = weight(b);
                                const int tk = eq_budget < w ? eq_budget : w;
                                s_win[n_gt_all] = ((uint32_t) b << 3) | (uint32_t) tk;
                            }
                        }
                        __syncthreads();
                        if (t == 0) s_n_gt = n_gt_all + 1;
                        __syncthreads();
                    }
                } else if (n_eq_all > 1 && eq_budget > 0) {
                    if (tie_all) {
                        for (int i = t; i < n_eq_all; i += W2_T) {
                            const int32_t b = U.c.cidx[i];
                            s_win[n_gt_all + i] = ((uint32_t) b << 3) | (uint32_t) weight(b);
                        }
                        __syncthreads();
                    } else {
                        __syncthreads();
                        if (t == 0) s_n_eq = 0;
                        __syncthreads();
                        for (int i = t; i < n_cand; i += W2_T) {
                            if (U.c.ckey[i] == thr) {
                                const int p = atomicAdd(&s_n_eq, 1);
                                const int32_t b = U.c.cidx[i];
                                s_win[n_gt_all + p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
                            }
                        }
                        __syncthreads();
                    }
                    int eq_p2 = 1;
                    while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += W2_T) {
                        U.c.ckey[i] = (i < n_eq_all) ? s_win[n_gt_all + i] : 0xffffffffu;
                    }
                    __syncthreads();
                    w2_bitonic_sort_u32(U.c.ckey, eq_p2, t, W2_T);
                    if (t == 0) {
                        int rem = eq_budget;
                        int added = 0;
                        for (int i = 0; i < n_eq_all && rem > 0; ++i) {
                            const uint32_t entry = U.c.ckey[i];
                            const int w = (int) (entry & 7u);
                            const int tk = rem < w ? rem : w;
                            s_win[n_gt_all + added] = (entry & ~7u) | (uint32_t) tk;
                            rem -= tk;
                            ++added;
                        }
                        s_n_gt = n_gt_all + added;
                    }
                    __syncthreads();
                }

                const int n_win = s_n_gt;
                int win_p2 = 1;
                while (win_p2 < n_win) win_p2 <<= 1;
                if (win_p2 < 2) win_p2 = 2;
                for (int i = n_win + t; i < win_p2; i += W2_T) s_win[i] = 0xffffffffu;
                __syncthreads();
                w2_bitonic_sort_u32(s_win, win_p2, t, W2_T);

                int c0 = (t < n_win) ? (int) (s_win[t] & 7u) : 0;
                int c1 = (t + W2_T < n_win) ? (int) (s_win[t + W2_T] & 7u) : 0;
                int p0 = c0;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, p0, o);
                    if (lane >= o) p0 += y;
                }
                if (lane == 31) s_wscan[warp] = p0;
                __syncthreads();
                int wp0 = 0;
#pragma unroll
                for (int w2 = 0; w2 < W2_WARPS; ++w2) {
                    if (w2 < warp) wp0 += s_wscan[w2];
                }
                const int off0 = wp0 + p0 - c0;
                const int tot0 = wp0 + p0;
                if (t == W2_T - 1) s_above = tot0;
                __syncthreads();
                const int base1 = s_above;
                int32_t* out = ids + (int64_t) qi * cap;
                if (t < n_win) {
                    const int32_t b = (int32_t) (s_win[t] >> 3);
                    write_cells(out, b, c0, off0);
                }
                if (n_win > W2_T) {
                    int p1 = c1;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(0xffffffffu, p1, o);
                        if (lane >= o) p1 += y;
                    }
                    if (lane == 31) s_wscan[warp] = p1;
                    __syncthreads();
                    int wp1 = 0;
#pragma unroll
                    for (int w2 = 0; w2 < W2_WARPS; ++w2) {
                        if (w2 < warp) wp1 += s_wscan[w2];
                    }
                    const int off1 = base1 + wp1 + p1 - c1;
                    if (t + W2_T < n_win) {
                        const int32_t b = (int32_t) (s_win[t + W2_T] >> 3);
                        write_cells(out, b, c1, off1);
                    }
                }
                return;
            }
        }
    }

    // Exact streaming fallback for degenerate distributions.
    uint32_t prefix = d0 << 20;
    int above = s_above0;
    const int f_shifts[3] = {12, 4, 0};
    const uint32_t f_masks[3] = {0xffu, 0xffu, 0x0fu};
    const uint32_t f_hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = f_shifts[pass];
        const uint32_t mk = f_masks[pass];
        const uint32_t hmk = f_hmasks[pass];
        if (t < 256) s_h2[t] = 0;
        if (t == 0) { s_bmin = 0xffffffffu; s_bmax = 0u; }
        __syncthreads();
        uint32_t lmin = 0xffffffffu, lmax = 0u;
        bool hit = false;
        for (int b = t; b < nb_valid; b += W2_T) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hmk) == prefix) {
                atomicAdd(&s_h2[(k >> sh) & mk], weight(b));
                if (k < lmin) lmin = k;
                if (k > lmax) lmax = k;
                hit = true;
            }
        }
        if (__ballot_sync(0xffffffffu, hit) != 0u) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const uint32_t ym = __shfl_xor_sync(0xffffffffu, lmin, o);
                const uint32_t yx = __shfl_xor_sync(0xffffffffu, lmax, o);
                if (ym < lmin) lmin = ym;
                if (yx > lmax) lmax = yx;
            }
            if (lane == 0) {
                atomicMin(&s_bmin, lmin);
                atomicMax(&s_bmax, lmax);
            }
        }
        __syncthreads();
        if (s_bmin <= s_bmax && s_bmin == s_bmax && above + s_h2[(s_bmin >> sh) & mk] >= width) {
            prefix = s_bmin;
            __syncthreads();
            break;
        }
        if (t == 0) {
            int cum = above, d = (int) mk;
            for (; d > 0; --d) {
                if (cum + s_h2[d] >= width) break;
                cum += s_h2[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_digit << sh);
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int per = (nb_valid + W2_T - 1) / W2_T;
    const int w0 = warp * 32 * per;
    int gt = 0, eq = 0;
    for (int b = w0 + lane; b < nb_valid && b < w0 + 32 * per; b += 32) {
        const uint32_t k = order_key(sc[b]);
        const int w = weight(b);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_h2[warp] = gt; s_h2[32 + warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < W2_WARPS; ++w2) {
            const int g2 = s_h2[w2], e2 = s_h2[32 + w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_h2[w2] = sb;
            s_h2[32 + w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_h2[warp], run_eq = s_h2[32 + warp];
    int32_t* out = ids + (int64_t) qi * cap;
    for (int r0 = w0; r0 < nb_valid && r0 < w0 + 32 * per; r0 += 32) {
        const int b = r0 + lane;
        const int w = b < nb_valid ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
#endif
}

// STRATA_SELECT_F16_EXACT=1 Pass 1: block_scores_tc_v2_f16_kernel<false> (TCF_QT=32, m16n8k16 FP16, XOR-swizzled sK,
// STS.64 epilogue) plus clearing the 16-query fallback tile flags before the early-exit check.
__global__ void __launch_bounds__(128, 3) tp_score1_f16_kernel(const float* __restrict__ pooled,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps, int64_t nq,
                                                               int64_t max_blocks, int64_t reach,
                                                               float* __restrict__ out, int* __restrict__ tiles) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out; (void) tiles;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2F16 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int qtiles16 = (int) ((nq + TC_QT - 1) / TC_QT);
    if (blockIdx.y == 0 && t < 2) {
        const int t16 = (int) blockIdx.x * 2 + t;
        if (t16 < qtiles16) tiles[t16] = 0;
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
        __syncthreads();
#pragma unroll 1
        for (int i = t; i < TCF_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < b_lim) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            const uint32_t p0 = pack_f16x2<false>(v.x, v.y);
            const uint32_t p1 = pack_f16x2<false>(v.z, v.w);
            const int col_swz = (2 * c) ^ ((r & 7) << 2);
            *reinterpret_cast<uint2*>(&U.sK[r][col_swz]) = make_uint2(p0, p1);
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
                const uint32_t* kr = &U.sK[n * 8 + gid][0];
                const uint32_t k0 = kr[c0], k1 = kr[c1];
                mma_f16_k16<false>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<false>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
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
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

// Pass 1: S1 = sum over the heads of relu(tf32(q) . tf32(k)), one MMA per step (block_scores_tc_kernel makes three).
// Warp h is head h and keeps its 16 steps of A fragments in registers; a CTA is one 16-query tile (blockIdx.x, so the
// CTAs that run together read the same keys) and TP1_ITER tiles of 32 blocks.  Blocks < n_bid only, as today; the
// tail block is block_scores_tail_kernel's.  Also clears the tile flags the band kernel sets.
__global__ void __launch_bounds__(128) tp_score1_kernel(const float* __restrict__ pooled,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int64_t nq,
                                                        int64_t max_blocks, int64_t reach, float* __restrict__ out,
                                                        int* __restrict__ tiles) {
    __shared__ __align__(16) uint32_t sK[TC_NB * TC_KS];
    __shared__ float red[IDX_HEADS][TC_QT][TC_NB + 1];
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    if (blockIdx.y == 0 && t == 0) tiles[blockIdx.x] = 0;
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    uint32_t a[16][4];   // rows gid and gid + 8, k = 8s + tig and 8s + tig + 4 (the m16n8k8 A fragment)
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            a[s][0] = tf32_hi(r0 ? qa[8 * s] : 0.f);
            a[s][1] = tf32_hi(r1 ? qb[8 * s] : 0.f);
            a[s][2] = tf32_hi(r0 ? qa[8 * s + 4] : 0.f);
            a[s][3] = tf32_hi(r1 ? qb[8 * s + 4] : 0.f);
        }
    }
    __syncthreads();
    int hi_nbid = 0;
    for (int i = 0; i < TC_QT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    for (int it = 0; it < TP1_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TP1_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();                              // the previous tile's sK and red reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            *reinterpret_cast<uint4*>(sK + r * TC_KS + c * 4) =
                make_uint4(tf32_hi(v.x), tf32_hi(v.y), tf32_hi(v.z), tf32_hi(v.w));
        }
        __syncthreads();
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint32_t* kr = sK + (n * 8 + gid) * TC_KS + 8 * s + tig;
                const uint32_t b[2] = {kr[0], kr[4]};
                mma_tf32(acc[n], a[s], b);
            }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            red[h][gid][c] = acc[n][0] > 0.0f ? acc[n][0] : 0.0f;
            red[h][gid][c + 1] = acc[n][1] > 0.0f ? acc[n][1] : 0.0f;
            red[h][gid + 8][c] = acc[n][2] > 0.0f ? acc[n][2] : 0.0f;
            red[h][gid + 8][c + 1] = acc[n][3] > 0.0f ? acc[n][3] : 0.0f;
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
            const int r = e / TC_NB, c = e % TC_NB;
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= s_nbid[r] || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
}

// block_topk_kernel's threshold over a list in shared memory: the largest key k such that the weighted entries with
// a key >= k reach `width`, 8 bits a pass with that kernel's digit rule (the largest digit whose cells at or above it
// reach the width, else 0).  unit: every entry weighs 1 (the sample); else a listed block weighs R and the tail block
// n_bid w_tail.  Every thread of the CTA calls it; it ends synchronized.
__device__ uint32_t tp_select(const uint32_t* __restrict__ key, const int32_t* __restrict__ blk, int n, int width,
                              bool unit, int64_t n_bid, int w_tail, int* hist, int* s_misc) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TPB_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i0 = 0; i0 < n; i0 += TPB_T) {       // the same trip count in every thread: whole warps match
            const int i = i0 + t;
            const uint32_t k = i < n ? key[i] : 0u;
            const bool hit = i < n && (k & hi_mask) == (prefix & hi_mask);
            const bool tail = hit && !unit && blk[i] == n_bid;
            const int d = (int) ((k >> shift) & 255u);
            const int g = hit && !tail ? d : 256;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
            // no __match_any_sync on 6.x: one add per thread (integer atomics: the same sums, only more of them)
            if (g < 256) atomicAdd(&hist[d], unit ? 1 : R);
#else
            const unsigned grp = __match_any_sync(0xffffffffu, g);   // one add per digit and warp
            if (g < 256 && lane == __ffs(grp) - 1) atomicAdd(&hist[d], (unit ? 1 : R) * __popc(grp));
#endif
            if (tail) atomicAdd(&hist[d], w_tail);
        }
        __syncthreads();
        if (warp == 0) {                              // the digit: lane l holds digits 8l .. 8l + 7
            int v[8], local = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = hist[lane * 8 + j]; local += v[j]; }
            int suf = local;                          // cells in this lane's digits and every higher one
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += y;
            }
            int cum = above + suf - local, best = -1, best_cum = 0;
#pragma unroll
            for (int j = 7; j >= 0; --j) {
                const int dd = lane * 8 + j;
                if (best < 0 && dd >= 1 && cum + v[j] >= width) { best = dd; best_cum = cum; }
                cum += v[j];
            }
            const unsigned m = __ballot_sync(0xffffffffu, best >= 0);
            const int top = m ? 31 - __clz((int) m) : 0;
            const int dsel = __shfl_sync(0xffffffffu, best, top), csel = __shfl_sync(0xffffffffu, best_cum, top);
            const int all = __shfl_sync(0xffffffffu, suf, 0), h0 = __shfl_sync(0xffffffffu, v[0], 0);
            if (lane == 0) {
                s_misc[0] = m ? dsel : 0;
                s_misc[1] = m ? csel : above + all - h0;   // digit 0: every cell of digits 1..255 is above it
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_misc[0] << shift;
        above = s_misc[1];
        __syncthreads();
    }
    return prefix;
}

// Per query: the blocks to score again.  1. the coefficients P, Q (qsa_two_pass.hpp) from the query's head norms;
// 2. a candidate threshold F from every 32nd block (only when the blocks outnumber the list): the ks-th largest
// sampled S1 - eps; 3. one read of every block: the candidates (S1 + eps >= F), the cells with S1 - eps >= F (at least
// `width` of them, so the threshold T of today's row and the single-pass one T1 are both >= F and every block that
// matters below is a candidate) and E = the largest candidate eps; 4. T1 over the candidates; 5. T lies in
// [max(T1 - E, F), T1 + E]: a candidate whose interval reaches it (and is not the exact tail block) is listed for a
// re-score, by its column residue b % 8.  A query that cannot be settled (no bound for some candidate, a list or a
// residue list full, too few cells above F) is flagged: its 16-query tile is scored again in full.
__global__ void __launch_bounds__(TPB_T) tp_band_kernel(const float* __restrict__ scores,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int64_t max_blocks,
                                                        const float2* __restrict__ kn, float2* __restrict__ qc,
                                                        int* __restrict__ mode, int* __restrict__ cnt,
                                                        int* __restrict__ ids, int* __restrict__ tiles) {
    extern __shared__ __align__(16) uint32_t tp_sm[];
    uint32_t* c_key = tp_sm;                                           // [kCandCap] S1 keys (first: the sample)
    int32_t* c_blk = reinterpret_cast<int32_t*>(tp_sm + tp::kCandCap);  // [kCandCap] their blocks
    __shared__ int hist[256];
    __shared__ int s_misc[2], s_n, s_bad, s_wf[TPB_T / 32], s_cnt[8];
    __shared__ float s_e[TPB_T / 32], s_P, s_Q, s_E;
    __shared__ double s_hn[TPB_T / 32][2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (qi == 0 && t == 0) atomicAdd(&g_tp_stats[tp::kStCalls], 1ull);
    if (n_kv <= width) {                              // every cell is selected: qsa_block_topk reads no score
        if (t == 0) { mode[qi] = 0; atomicAdd(&g_tp_stats[tp::kStIdentity], 1ull); }
        return;
    }
    {   // 1. a = sum_h |tf32(q_h)|, c = sum_h |tf32(q_h - tf32(q_h))|, rounded up; warps 4h .. 4h + 3 hold head h
        const float x = q_idx[qi * IDX_HEADS * IDX_DIM + t];
        const float hx = __uint_as_float(tf32_hi(x));
        const float lx = __uint_as_float(tf32_hi(x - hx));
        double sh = __dmul_ru((double) hx, (double) hx), sl = __dmul_ru((double) lx, (double) lx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sh = __dadd_ru(sh, __shfl_xor_sync(0xffffffffu, sh, o));
            sl = __dadd_ru(sl, __shfl_xor_sync(0xffffffffu, sl, o));
        }
        if (lane == 0) { s_hn[warp][0] = sh; s_hn[warp][1] = sl; }
        if (t == 0) { s_n = 0; s_bad = 0; }
        if (t < 8) s_cnt[t] = 0;
        __syncthreads();
        if (t == 0) {
            double a = 0.0, c = 0.0;
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                double eh = 0.0, el = 0.0;
                for (int w = 0; w < 4; ++w) { eh = __dadd_ru(eh, s_hn[4 * hh + w][0]); el = __dadd_ru(el, s_hn[4 * hh + w][1]); }
                a = __dadd_ru(a, __dsqrt_ru(eh));
                c = __dadd_ru(c, __dsqrt_ru(el));
            }
            double P = 0.0, Q = 0.0;
            tp::coefficients(a, c, P, Q);             // RN in double: far inside kSlack
            s_P = __double2float_ru(P);
            s_Q = __double2float_ru(Q);
        }
        __syncthreads();
    }
    const float P = s_P, Q = s_Q;
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    const float* sc = scores + qi * max_blocks;
    bool full = !(P <= tp::kMaxEps && Q <= tp::kMaxEps);
    float F = -tp_inf();
    if (!full && nb > tp::kCandCap) {                 // 2. the sample
        int64_t stride = tp::kSampleStride;
        while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
        const int ns = (int) ((nb + stride - 1) / stride);
        for (int i = t; i < ns; i += TPB_T) {
            const int64_t b = (int64_t) i * stride;
            uint32_t k = 0u;                          // no bound, or no cells: the lowest key
            if (b < n_bid) {
                float lo, hi, e;
                if (tp_interval(sc[b], kn[b], P, Q, lo, hi, e)) k = order_key(lo);
            } else if (w_tail > 0) {
                k = order_key(sc[b]);
            }
            c_key[i] = k;
        }
        __syncthreads();
        const int ks = (int) (2 * ((width + R * stride - 1) / (R * stride)) + 16);
        const uint32_t fk = tp_select(c_key, c_blk, ns, ks < ns ? ks : ns, true, n_bid, w_tail, hist, s_misc);
        if (fk != 0u) F = tp_key_float(fk);
    }
    int wf = 0;
    float emax = 0.0f;
    bool bad = false;
    if (!full) {                                      // 3. one read of every block
        for (int64_t b = t; b < nb; b += TPB_T) {
            float lo, hi, e = 0.0f, s;
            int w;
            if (b < n_bid) {
                w = R;
                s = sc[b];
                if (!tp_interval(s, kn[b], P, Q, lo, hi, e)) { bad = true; continue; }
            } else {
                w = w_tail;
                if (w == 0) continue;
                s = lo = hi = sc[b];                  // the tail kernel's score: today's
            }
            if (lo >= F) wf += w;
            if (hi >= F) {
                const int pos = atomicAdd(&s_n, 1);
                if (pos < tp::kCandCap) { c_key[pos] = order_key(s); c_blk[pos] = (int32_t) b; }
                emax = fmaxf(emax, e);
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        wf += __shfl_xor_sync(0xffffffffu, wf, o);
        emax = fmaxf(emax, __shfl_xor_sync(0xffffffffu, emax, o));
    }
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) { s_wf[warp] = wf; s_e[warp] = emax; if (bad) s_bad = 1; }
    __syncthreads();
    if (t == 0) {
        int W = 0;
        float E = 0.0f;
        for (int w = 0; w < TPB_T / 32; ++w) { W += s_wf[w]; E = fmaxf(E, s_e[w]); }
        s_misc[0] = W;
        s_E = E;
    }
    __syncthreads();
    const int n = s_n;
    full = full || s_bad != 0 || n > tp::kCandCap || s_misc[0] < width;
    if (!full) {
        // 4. T1, then 5. the window [lo_b, hi_b] that holds today's threshold
        const uint32_t t1k = tp_select(c_key, c_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
        const float T1 = tp_key_float(t1k), E = s_E;
        const float lo_b = fmaxf(__fsub_rd(T1, E), F), hi_b = __fadd_ru(T1, E);
        for (int i = t; i < n; i += TPB_T) {
            const int64_t b = c_blk[i];
            if (b >= n_bid) continue;                 // the tail block holds today's score already
            float lo, hi, e;
            tp_interval(tp_key_float(c_key[i]), kn[b], P, Q, lo, hi, e);   // bounded in 3: the same result
            if (hi >= lo_b && lo <= hi_b) {
                const int r = (int) (b & 7);
                const int p = atomicAdd(&s_cnt[r], 1);
                if (p < tp::kResCap) ids[(qi * 8 + r) * tp::kResCap + p] = (int32_t) b;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        int tot = 0, mx = 0;
        for (int r = 0; r < 8; ++r) { tot += s_cnt[r]; mx = max(mx, s_cnt[r]); }
        if (mx > tp::kResCap) full = true;
        atomicAdd(&g_tp_stats[tp::kStQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kStBlocks], (unsigned long long) n_bid);
        if (full) {
            mode[qi] = 2;
            if (atomicExch(&tiles[qi / TC_QT], 1) == 0) atomicAdd(&g_tp_stats[tp::kStFullTiles], 1ull);
            atomicAdd(&g_tp_stats[tp::kStFull], 1ull);
        } else {
            for (int r = 0; r < 8; ++r) cnt[qi * 8 + r] = s_cnt[r];
            qc[qi] = make_float2(P, Q);
            mode[qi] = 1;
            atomicAdd(&g_tp_stats[tp::kStBand], (unsigned long long) tot);
            atomicMax(&g_tp_stats[tp::kStBandMax], (unsigned long long) tot);
            atomicAdd(&g_tp_stats[tp::kStCand], (unsigned long long) n);
            atomicMax(&g_tp_stats[tp::kStCandMax], (unsigned long long) n);
        }
    }
}

// STRATA_SELECT_F16_EXACT=1 Pass 2: exact order-statistic threshold bracket [tlo_k, thi_k] over candidate intervals
// [lo_b, hi_b] = [S1_f16 - eps_b, S1_f16 + eps_b] with warp-aggregated candidate compaction and fail-closed range
// guards (|q|, |k| > 65504 or non-finite -> full 3xTF32 tile rescore).  Because L(b) <= K3(b) <= U(b) for every
// bounded block and wf >= width cells satisfy L(b) >= Fk, monotonicity of weighted order statistics guarantees
// tlo_k <= T_key <= thi_k without max-eps inflation from high-norm outlier blocks.  Every block whose interval overlaps
// [tlo_k, thi_k] (including every tie at T_key) is listed for bit-exact 3xTF32 rescoring; every other block stays
// strictly on the same side of T_key as its exact 3xTF32 score.
__global__ void __launch_bounds__(TPB_T) tp_band_f16_kernel(const float* __restrict__ scores,
                                                            const float* __restrict__ q_idx,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            const float2* __restrict__ kn, float2* __restrict__ qc,
                                                            int* __restrict__ mode, int* __restrict__ cnt,
                                                            int* __restrict__ ids, int* __restrict__ tiles) {
    extern __shared__ __align__(16) uint32_t tp_sm[];
    uint32_t* c_key = tp_sm;                                           // [kCandCap] order keys (sample -> lo -> hi)
    int32_t* c_blk = reinterpret_cast<int32_t*>(tp_sm + tp::kCandCap); // [kCandCap] candidate block ids
    __shared__ int hist[256];
    __shared__ int s_misc[2], s_n, s_bad, s_wf[TPB_T / 32], s_qbad[TPB_T / 32], s_cnt[8];
    __shared__ float s_P, s_Q;
    __shared__ double s_hn[TPB_T / 32][2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (qi == 0 && t == 0) atomicAdd(&g_tp_stats[tp::kStCalls], 1ull);
    if (n_kv <= width) {
        if (t == 0) { mode[qi] = 0; atomicAdd(&g_tp_stats[tp::kStIdentity], 1ull); }
        return;
    }
    {   // 1. a = sum_h |qf_h|, c = sum_h |r_{q,h}| rounded up in binary64, plus |q| <= 65504.0f finite guard
        const float x = q_idx[qi * IDX_HEADS * IDX_DIM + t];
        bool qbad = !(fabsf(x) <= tp::kF16MaxFinite);
        double sf = 0.0, sd = 0.0;
        if (!qbad) {
            const float xh = __uint_as_float(tf32_hi(x));
            const float xl = __uint_as_float(tf32_hi(x - xh));
            const float xf = f16_rn_dev(x);
            const double dq = fmax(fabs(((double) xh - (double) xf) + (double) xl), fabs((double) xl));
            sf = __dmul_ru((double) xf, (double) xf);
            sd = __dmul_ru(dq, dq);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sf = __dadd_ru(sf, __shfl_xor_sync(0xffffffffu, sf, o));
            sd = __dadd_ru(sd, __shfl_xor_sync(0xffffffffu, sd, o));
        }
        qbad = __any_sync(0xffffffffu, qbad);
        if (lane == 0) { s_hn[warp][0] = sf; s_hn[warp][1] = sd; s_qbad[warp] = qbad ? 1 : 0; }
        if (t == 0) { s_n = 0; s_bad = 0; }
        if (t < 8) s_cnt[t] = 0;
        __syncthreads();
        if (t == 0) {
            int qb = 0;
            for (int w = 0; w < TPB_T / 32; ++w) qb |= s_qbad[w];
            if (qb != 0) {
                s_P = tp_inf();
                s_Q = tp_inf();
            } else {
                double a = 0.0, c = 0.0;
                for (int hh = 0; hh < IDX_HEADS; ++hh) {
                    double ef = 0.0, ed = 0.0;
                    for (int w = 0; w < 4; ++w) {
                        ef = __dadd_ru(ef, s_hn[4 * hh + w][0]);
                        ed = __dadd_ru(ed, s_hn[4 * hh + w][1]);
                    }
                    a = __dadd_ru(a, __dsqrt_ru(ef));
                    c = __dadd_ru(c, __dsqrt_ru(ed));
                }
                double P = 0.0, Q = 0.0;
                tp::coefficients_f16(a, c, P, Q);
                s_P = __double2float_ru(P);
                s_Q = __double2float_ru(Q);
            }
        }
        __syncthreads();
    }
    const float P = s_P, Q = s_Q;
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    const float* sc = scores + qi * max_blocks;
    bool full = !(P <= tp::kMaxEps && Q <= tp::kMaxEps);
    uint32_t Fk = 0u;
    if (!full && nb > tp::kCandCap) {                 // 2. strided sample lower-bound floor Fk
        int64_t stride = tp::kSampleStride;
        while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
        const int ns = (int) ((nb + stride - 1) / stride);
        for (int i = t; i < ns; i += TPB_T) {
            const int64_t b = (int64_t) i * stride;
            uint32_t k = 0u;
            if (b < n_bid) {
                float lo, hi, e;
                if (tp_interval(sc[b], kn[b], P, Q, lo, hi, e)) k = order_key(lo);
            } else if (w_tail > 0) {
                const float s = sc[b];
                if (fabsf(s) <= FLT_MAX) k = order_key(s);
            }
            c_key[i] = k;
        }
        __syncthreads();
        const int ks = (int) (2 * ((width + R * stride - 1) / (R * stride)) + 16);
        Fk = tp_select(c_key, c_blk, ns, ks < ns ? ks : ns, true, n_bid, w_tail, hist, s_misc);
    }
    int wf = 0;
    bool bad = false;
    if (!full) {                                      // 3. warp-aggregated scan: store order_key(lo) + block id
        for (int64_t b0 = 0; b0 < nb; b0 += TPB_T) {
            const int64_t b = b0 + t;
            bool keep = false;
            uint32_t lk = 0u;
            if (b < nb) {
                if (b < n_bid) {
                    float lo, hi, e;
                    if (!tp_interval(sc[b], kn[b], P, Q, lo, hi, e)) {
                        bad = true;
                    } else {
                        lk = order_key(lo);
                        const uint32_t uk = order_key(hi);
                        if (lk >= Fk) wf += R;
                        keep = (uk >= Fk);
                    }
                } else if (w_tail > 0) {
                    const float s = sc[b];
                    if (!(fabsf(s) <= FLT_MAX)) {
                        bad = true;
                    } else {
                        lk = order_key(s);
                        if (lk >= Fk) wf += w_tail;
                        keep = (lk >= Fk);
                    }
                }
            }
            const unsigned kmask = __ballot_sync(0xffffffffu, keep);
            if (kmask != 0u) {
                int wbase = 0;
                if (lane == 0) wbase = atomicAdd(&s_n, __popc(kmask));
                wbase = __shfl_sync(0xffffffffu, wbase, 0);
                if (keep) {
                    const int pos = wbase + __popc(kmask & ((1u << lane) - 1u));
                    if (pos < tp::kCandCap) {
                        c_key[pos] = lk;
                        c_blk[pos] = (int32_t) b;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wf += __shfl_xor_sync(0xffffffffu, wf, o);
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) { s_wf[warp] = wf; if (bad) s_bad = 1; }
    __syncthreads();
    if (t == 0) {
        int W = 0;
        for (int w = 0; w < TPB_T / 32; ++w) W += s_wf[w];
        s_misc[0] = W;
    }
    __syncthreads();
    const int n = s_n;
    full = full || s_bad != 0 || n > tp::kCandCap || s_misc[0] < width;
    if (!full) {
        // 4. Exact order-statistic threshold bracket [tlo_k, thi_k]: c_key already holds order_key(lo).
        const uint32_t tlo_k = tp_select(c_key, c_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
        for (int i = t; i < n; i += TPB_T) {
            const int64_t b = c_blk[i];
            if (b < n_bid) {
                float lo, hi, e;
                tp_interval(sc[b], kn[b], P, Q, lo, hi, e);
                c_key[i] = order_key(hi);
            } else {
                c_key[i] = order_key(sc[b]);
            }
        }
        __syncthreads();
        const uint32_t thi_k = tp_select(c_key, c_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
        // 5. List ambiguous blocks with U(b) >= tlo_k && L(b) <= thi_k (c_key already holds U(b)).
        for (int i = t; i < n; i += TPB_T) {
            const uint32_t uk = c_key[i];
            if (uk < tlo_k) continue;
            const int64_t b = c_blk[i];
            if (b >= n_bid) continue;
            float lo, hi, e;
            tp_interval(sc[b], kn[b], P, Q, lo, hi, e);
            if (order_key(lo) <= thi_k) {
                const int r = (int) (b & 7);
                const int p = atomicAdd(&s_cnt[r], 1);
                if (p < tp::kResCap) ids[(qi * 8 + r) * tp::kResCap + p] = (int32_t) b;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        int tot = 0, mx = 0;
        for (int r = 0; r < 8; ++r) { tot += s_cnt[r]; mx = max(mx, s_cnt[r]); }
        if (mx > tp::kResCap) full = true;
        atomicAdd(&g_tp_stats[tp::kStQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kStBlocks], (unsigned long long) n_bid);
        if (full) {
            mode[qi] = 2;
            if (atomicExch(&tiles[qi / TC_QT], 1) == 0) atomicAdd(&g_tp_stats[tp::kStFullTiles], 1ull);
            atomicAdd(&g_tp_stats[tp::kStFull], 1ull);
        } else {
            for (int r = 0; r < 8; ++r) cnt[qi * 8 + r] = s_cnt[r];
            qc[qi] = make_float2(P, Q);
            mode[qi] = 1;
            atomicAdd(&g_tp_stats[tp::kStBand], (unsigned long long) tot);
            atomicMax(&g_tp_stats[tp::kStBandMax], (unsigned long long) tot);
            atomicAdd(&g_tp_stats[tp::kStCand], (unsigned long long) n);
            atomicMax(&g_tp_stats[tp::kStCandMax], (unsigned long long) n);
        }
    }
}

// The listed blocks scored again exactly as block_scores_tc_kernel scores them: the query in its row of the m16
// tile (qi % 16), each block in its column of the n8 tile (b % 8), the same TF32 splits, the same three MMAs per step
// in the same order into the same accumulator, the same relu sum.  The other rows and columns hold zeros where
// today's kernel holds other queries and blocks; an MMA output element depends only on its own row of A, column of B
// and accumulator, so the element is today's bit for bit (qsa_two_pass_parity and STRATA_SELECT_TWO_PASS_CHECK
// compare every one with today's kernel).  Warp w takes tiles w, w + 4, ...: tile j holds the j-th listed block of
// every residue.
__global__ void __launch_bounds__(128) tp_rescore_kernel(const float* __restrict__ pooled,
                                                         const float* __restrict__ q_idx, int64_t max_blocks,
                                                         const int* __restrict__ mode, const int* __restrict__ cnt,
                                                         const int* __restrict__ ids, const int* __restrict__ tiles,
                                                         float* __restrict__ out) {
    __shared__ __align__(16) float sq[IDX_HEADS * IDX_DIM];
    __shared__ int s_cnt[8];
    const int64_t qi = blockIdx.x;
    if (mode[qi] != 1 || tiles[qi / TC_QT] != 0) return;   // nothing listed, or the full kernel takes the tile
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += 128) sq[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    if (t < 8) s_cnt[t] = cnt[qi * 8 + t];
    __syncthreads();
    int ntile = 0;
    for (int r = 0; r < 8; ++r) ntile = max(ntile, s_cnt[r]);
    const int row = (int) (qi % TC_QT);
    const bool mine0 = gid == (row & 7) && row < 8, mine1 = gid == (row & 7) && row >= 8;
    const int* lst = ids + qi * 8 * tp::kResCap;
    for (int j = warp; j < ntile; j += 4) {
        const int bcol = j < s_cnt[gid] ? lst[gid * tp::kResCap + j] : -1;   // this lane's column: gid
        const float* kr = pooled + (int64_t) (bcol >= 0 ? bcol : 0) * IDX_DIM;
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = bcol >= 0 ? kr[k0 + tig] : 0.f, kx1 = bcol >= 0 ? kr[k0 + tig + 4] : 0.f;
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sq + h * IDX_DIM + k0 + tig;
                const float x0 = mine0 ? qa[0] : 0.f, x1 = mine1 ? qa[0] : 0.f;
                const float x2 = mine0 ? qa[4] : 0.f, x3 = mine1 ? qa[4] : 0.f;
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        if (gid == (row & 7)) {                       // row `row`, columns 2 tig and 2 tig + 1
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int c = 2 * tig + jj;
                if (j >= s_cnt[c]) continue;
                const int64_t b = lst[c * tp::kResCap + j];
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = row >= 8 ? (jj ? acc[h][3] : acc[h][2]) : (jj ? acc[h][1] : acc[h][0]);
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// A flagged 16-query tile scored again in full: block_scores_tc_kernel's body as it is above, the CTA taking the tile
// (blockIdx.y) only when the band kernel flagged it and striding over its 128-block ranges.  Each 32-block tile is
// computed exactly as today's kernel computes it (the same shared-memory tiles, warps, MMAs and sums), so every
// score of the tile is today's.
__global__ void __launch_bounds__(128) tp_full_kernel(const float* __restrict__ pooled,
                                                      const float* __restrict__ q_idx,
                                                      const int32_t* __restrict__ steps, int64_t nq,
                                                      int64_t max_blocks, int64_t reach,
                                                      const int* __restrict__ tiles, float* __restrict__ out) {
    if (tiles[blockIdx.y] == 0) return;
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    (void) lo_nbid;
    for (int64_t x = blockIdx.x; x * TC_NB * TC_ITER < reach; x += gridDim.x) {
        for (int it = 0; it < TC_ITER; ++it) {
            const int64_t b0 = (x * TC_ITER + it) * TC_NB;
            if (b0 >= reach || b0 >= hi_nbid) break;
            __syncthreads();
            for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
                const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + r < hi_nbid) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
                *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
            }
            __syncthreads();
            float acc[IDX_HEADS][4];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
            const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
            for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
                const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
                uint32_t bh[2], bl[2];
                bh[0] = tf32_hi(kx0);
                bh[1] = tf32_hi(kx1);
                bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
                bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float* qa = sQ + h * IDX_DIM + k0 + tig;
                    const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                    const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                    uint32_t ah[4], al[4];
                    ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                    al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                    al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                    al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                    al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                    mma_tf32(acc[h], al, bh);
                    mma_tf32(acc[h], ah, bl);
                    mma_tf32(acc[h], ah, bh);
                }
            }
            const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int qr = gid + half * 8;
                const int64_t qi = q0 + qr;
                if (qi >= nq) continue;
                const int nbq = s_nbid[qr];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int64_t b = bc + j;
                    if (b >= nbq || b >= max_blocks) continue;
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc[h][half * 2 + j];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi * max_blocks + b] = score;
                }
            }
        }
    }
}

// STRATA_SELECT_TWO_PASS_CHECK: one query against today's row and ids.  Ids: every entry qsa_block_topk wrote.  Scored-
// again blocks (listed, the tail, or every block of a full query): bitwise today's score.  Kept blocks: |S1 - S3| <= eps.
__global__ void __launch_bounds__(256) tp_check_kernel(const float* __restrict__ scores, const int32_t* __restrict__ ids,
                                                       const float* __restrict__ ref, const int32_t* __restrict__ ref_ids,
                                                       const int32_t* __restrict__ steps, int64_t max_blocks,
                                                       int64_t cap, const float2* __restrict__ kn,
                                                       const float2* __restrict__ qc, const int* __restrict__ mode,
                                                       const int* __restrict__ cnt, const int* __restrict__ lists,
                                                       const int* __restrict__ tiles) {
    extern __shared__ uint32_t tp_mark[];
    __shared__ unsigned long long s_acc[6];
    __shared__ unsigned int s_ratio;
    const int t = threadIdx.x;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (t < 6) s_acc[t] = 0ull;
    if (t == 0) s_ratio = 0u;
    const int64_t m = n_kv < width ? n_kv : width;
    unsigned long long dif = 0;
    for (int64_t j = t; j < m; j += 256) dif += ids[qi * cap + j] != ref_ids[qi * cap + j];
    const bool sparse = n_kv > width;
    const int md = !sparse ? 0 : tiles[qi / TC_QT] != 0 ? 2 : mode[qi];   // a flagged tile: every block scored again
    const int64_t nb = n_bid + 1, words = (nb + 31) / 32;
    if (sparse) for (int64_t i = t; i < words; i += 256) tp_mark[i] = 0u;
    __syncthreads();
    atomicAdd(&s_acc[0], dif);
    if (sparse && md == 1) {
        for (int r = 0; r < 8; ++r) {
            const int c = cnt[qi * 8 + r];
            for (int j = t; j < c; j += 256) {
                const int b = lists[(qi * 8 + r) * tp::kResCap + j];
                atomicOr(&tp_mark[b >> 5], 1u << (b & 31));
            }
        }
    }
    __syncthreads();
    if (sparse) {
        const float* s1 = scores + qi * max_blocks;
        const float* s3 = ref + qi * max_blocks;
        const float2 pq = md == 1 ? qc[qi] : make_float2(0.f, 0.f);
        unsigned long long again = 0, again_dif = 0, kept = 0, kept_out = 0;
        float ratio = 0.0f;
        for (int64_t b = t; b < nb; b += 256) {
            const bool exact = md == 2 || b == n_bid || ((tp_mark[b >> 5] >> (b & 31)) & 1u);
            if (exact) {
                ++again;
                again_dif += __float_as_uint(s1[b]) != __float_as_uint(s3[b]);
            } else {
                ++kept;
                const float e = __fmaf_ru(pq.x, kn[b].y, __fmaf_ru(pq.y, kn[b].x, tp::kAbs));
                const double d = fabs((double) s1[b] - (double) s3[b]);
                kept_out += !(d <= (double) e);
                const float r = (float) (d / (double) e);
                ratio = fmaxf(ratio, r == r ? r : tp_inf());
            }
        }
        atomicAdd(&s_acc[1], again);
        atomicAdd(&s_acc[2], again_dif);
        atomicAdd(&s_acc[3], kept);
        atomicAdd(&s_acc[4], kept_out);
        atomicMax(&s_ratio, __float_as_uint(ratio));
    }
    __syncthreads();
    if (t == 0) {
        atomicAdd(&g_tp_stats[tp::kChkQueries], 1ull);
        if (s_acc[0]) atomicAdd(&g_tp_stats[tp::kChkIdQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kChkIdEntries], s_acc[0]);
        atomicAdd(&g_tp_stats[tp::kChkRescored], s_acc[1]);
        atomicAdd(&g_tp_stats[tp::kChkRescoredDiff], s_acc[2]);
        atomicAdd(&g_tp_stats[tp::kChkKept], s_acc[3]);
        atomicAdd(&g_tp_stats[tp::kChkKeptOut], s_acc[4]);
        atomicMax(&g_tp_stats[tp::kChkRatioMax], (unsigned long long) s_ratio);
    }
}

constexpr int TPB_BAND = 256;

template <bool SmallBlk>
struct TpBandBlk;
template <>
struct TpBandBlk<true> {
    using type = uint16_t;
};
template <>
struct TpBandBlk<false> {
    using type = int32_t;
};

// 8-bit (256-bin) parallel radix select over `n` items in SMEM or L2 with TPB_BAND = 256 threads (1 bin/thread).
// Returns the exact top (8 * NPASS) bits of the weighted order-statistic threshold (24 bits for NPASS=3, full
// 32 bits for NPASS=4), keeping histogram SMEM at 1,024 B so tp_band_f16_v2_kernel stays <= 32 KiB (3+ CTAs/SM).
// AllowTieFast: when tie_fast is true (STRATA_SELECT_TIE_FAST=1), short-circuits remaining passes whenever all
// matching keys in the active prefix agree on the top 8*NPASS bits and their weight satisfies above + cnt >= width.
template <int NPASS, typename BlkT, bool AllowTieFast = false>
__device__ uint32_t tp_select_8bit(const uint32_t* __restrict__ keys, const BlkT* __restrict__ blk, int n,
                                   int width, bool unit, int64_t n_bid, int w_tail, int* hist, int* s_wscan,
                                   int& s_digit, int& s_above, uint32_t& s_bmin, uint32_t& s_bmax, bool tie_fast) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0u;
    int above = 0;
    constexpr uint32_t keep_mask = (NPASS == 4) ? 0xffffffffu : (0xffffffffu << (32 - NPASS * 8));
#pragma unroll
    for (int pass = 0; pass < NPASS; ++pass) {
        const int shift = 24 - pass * 8;   // 24, 16, 8, 0
        const uint32_t hi_mask = (pass == 0) ? 0u : (0xffffffffu << (shift + 8));
        hist[t] = 0;
        if constexpr (AllowTieFast) {
            if (tie_fast && t == 0) { s_bmin = 0xffffffffu; s_bmax = 0u; }
        }
        __syncthreads();
        uint32_t lmin = 0xffffffffu, lmax = 0u;
        bool hit = false;
        for (int i = t; i < n; i += TPB_BAND) {
            const uint32_t k = keys[i];
            if ((k & hi_mask) == prefix) {
                const int w = unit ? 1 : ((int64_t) blk[i] == n_bid ? w_tail : R);
                atomicAdd(&hist[(k >> shift) & 255u], w);
                if constexpr (AllowTieFast) {
                    if (tie_fast) {
                        if (k < lmin) lmin = k;
                        if (k > lmax) lmax = k;
                        hit = true;
                    }
                }
            }
        }
        if constexpr (AllowTieFast) {
            if (tie_fast && __ballot_sync(0xffffffffu, hit) != 0u) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const uint32_t ym = __shfl_xor_sync(0xffffffffu, lmin, o);
                    const uint32_t yx = __shfl_xor_sync(0xffffffffu, lmax, o);
                    if (ym < lmin) lmin = ym;
                    if (yx > lmax) lmax = yx;
                }
                if (lane == 0) {
                    atomicMin(&s_bmin, lmin);
                    atomicMax(&s_bmax, lmax);
                }
            }
        }
        __syncthreads();
        if constexpr (AllowTieFast) {
            if (tie_fast && s_bmin <= s_bmax && ((s_bmin & keep_mask) == (s_bmax & keep_mask)) &&
                above + hist[(s_bmin >> shift) & 255u] >= width) {
                prefix = s_bmin & keep_mask;
                __syncthreads();
                break;
            }
        }
        const int rbin = 255 - t;
        const int v = hist[rbin];
        int sx = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int sy = __shfl_up_sync(0xffffffffu, sx, o);
            if (lane >= o) sx += sy;
        }
        if (lane == 31) s_wscan[warp] = sx;
        __syncthreads();
        int inc = sx;
#pragma unroll
        for (int w2 = 0; w2 < TPB_BAND / 32; ++w2) {
            if (w2 < warp) inc += s_wscan[w2];
        }
        const int bef = above + inc - v;
        const int aft = above + inc;
        if (bef < width && (aft >= width || t == 255)) {
            s_digit = rbin;
            s_above = bef;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_digit << shift);
        above = s_above;
        __syncthreads();
    }
    return prefix;
}

// STRATA_SELECT_F16_EXACT=2|3 Pass 2:
//   - Folds exact block_scores_tail_kernel into warp 0 (bit-identical score written to scores[qi, n_bid], -1 launch);
//   - 24-bit (3-pass 8-bit) strided sample lower bound Fk;
//   - Vectorized float4 (scores) + uint4 (packed BF16 kn, 8 B/block total) Step 3 scan with 4-block warp compaction,
//     writing c_lo (20 KiB) + uint16_t c_blk (10 KiB for reach <= 65536) to SMEM and c_hi to L2 cand_hi;
//   - Exact 32-bit (4-pass 8-bit) bracket [tlo_k, thi_k], zero random gathers and 1,024 B histogram SMEM;
//   - Single coalesced partition into definite winners W (L > thi_k -> win_blk), ambiguous band B (U >= tlo_k &&
//     L <= thi_k -> band_blk + atomic tile_mask dedup into 16-query tile_ublk), and discarded losers (U < tlo_k).
// Opt-in 0-ULP flags:
//   - Fp32Norm (STRATA_SELECT_F16_FP32_NORM=1): pure-FP32 directed-rounding Step 1 norm & coefficient upper bounds.
//   - tie_fast (STRATA_SELECT_TIE_FAST=1): s_bmin == s_bmax short-circuit in tp_select_8bit.
//   - f16_fast (STRATA_SELECT_F16_FAST=1): __ldcs streaming score loads + 2x uint2 __ldg for odd-row lead==2 kn_bf16.
// Total SMEM (SmallBlk=true) = 30,720 B dynamic + 1,116 B static = 31,836 B (31.1 KiB <= 32 KiB) -> 3 CTAs/SM sm_120.
template <bool SmallBlk, bool Fp32Norm = false, bool AnyOpt = false>
__global__ void __launch_bounds__(TPB_BAND, 3)
tp_band_f16_v2_kernel(float* __restrict__ scores, const float* __restrict__ dead, const float* __restrict__ q_idx,
                      const int32_t* __restrict__ steps, int64_t max_blocks, int64_t mask_words,
                      const uint32_t* __restrict__ kn_bf16, float2* __restrict__ qc, int* __restrict__ mode,
                      int* __restrict__ tiles, int* __restrict__ tile_ucnt, uint32_t* __restrict__ tile_mask,
                      int32_t* __restrict__ tile_ublk, int* __restrict__ win_cnt, int* __restrict__ win_cells,
                      int* __restrict__ band_cnt, int32_t* __restrict__ win_blk, int32_t* __restrict__ band_blk,
                      uint32_t* __restrict__ cand_hi, bool tie_fast = false, bool f16_fast = false) {
    using BlkT = typename TpBandBlk<SmallBlk>::type;
    extern __shared__ __align__(16) uint32_t tp_sm[];
    uint32_t* c_lo = tp_sm;                                         // [kCandCap] sample -> lower keys (20,480 B)
    BlkT* c_blk = reinterpret_cast<BlkT*>(tp_sm + tp::kCandCap);    // [kCandCap] candidate block ids (10,240 B / 20,480 B)
    __shared__ union {
        int hist[256];                                              // 1,024 B (Steps 2 & 4)
        struct { double hn[TPB_BAND / 32][2]; int qbad[TPB_BAND / 32]; } s1;  // 160 B (Step 1 FP64)
        struct { float hn[TPB_BAND / 32][2]; int qbad[TPB_BAND / 32]; } s1f;  //  96 B (Step 1 FP32)
        int wf[TPB_BAND / 32];                                      // 32 B (Step 3)
    } u;
    __shared__ int s_wscan[TPB_BAND / 32];                          // 32 B
    __shared__ int s_digit, s_above, s_wsum, s_n, s_bad, s_wcnt, s_wcells, s_bcnt, s_res_cnt, s_tover;
    __shared__ uint32_t s_bmin, s_bmax;
    __shared__ float s_P, s_Q, s_tail_score;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t qi = blockIdx.x;
    const int t16 = (int) (qi >> 4);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    float* sc = scores + qi * max_blocks;

    // 0. Folded exact block_scores_tail_kernel on warp 0 (identical lane layout, FMA, shfl_xor, +1e9f).
    if (warp == 0 && n_bid < max_blocks) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
        float score = 0.0f;
#endif
