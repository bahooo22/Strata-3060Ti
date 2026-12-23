// qsa: tensor-core block scores GEMM (perf-review, after D-1) - TC constants, the STRATA_SEL_SM80 gate, tf32 mma helpers and the CUDA tc score kernels

#pragma once

// ---- QSA select on tensor cores (perf-review, after D-1): the block scores of many queries are one GEMM,
// rows (query, indexer head) x columns (blocks), K = 128, with relu per head summed. 3xTF32 (each operand split
// into a TF32 hi and lo part, hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy; the summation order differs from
// the warp kernel, so a score can move in its last bits and a near-tie can select differently (not bitwise).
// Blocks < n_bid only; the tail block n_bid (the `dead` key, +1e9) is scored by the warp kernel's own code.
constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;   // query row stride in floats
constexpr int TC_KS = IDX_DIM + 4;               // key row stride

// TF32 conversion and MMA need sm_80: below it they compile to a trap and qsa_block_scores_tc refuses the device
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the warp kernel (below)
#define STRATA_SEL_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_SEL_SM80 1
#else
#define STRATA_SEL_SM80 0
#endif
__device__ __forceinline__ uint32_t tf32_hi(float x) {
#if STRATA_SEL_SM80
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_SEL_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

#if !defined(__HIPCC__)
template <bool USE_BF16>
__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
#if !STRATA_SEL_SM80
    (void) a; (void) b;
    return 0u;
#else
    uint32_t r;
    if constexpr (USE_BF16) {
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    } else {
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    }
    return r;
#endif
}
// Exact 22-bit Ozaki FP16 pair split: x ~= hi + lo / 2048.0f, with |hi| <= 65504 and |x - hi| < 16 -> |(x - hi) * 2048| < 32768.
// Finite guard avoids inf - inf -> NaN if |x| >= 65520 or x is non-finite.
constexpr float kOzakiF16Scale = 2048.0f;
constexpr float kOzakiF16InvScale = 1.0f / 2048.0f;
__device__ __forceinline__ void pack_ozaki_fp16x2(float a, float b, uint32_t& hi, uint32_t& lo) {
#if !STRATA_SEL_SM80
    (void) a; (void) b;
    hi = 0u; lo = 0u;
#else
    uint32_t h;
    float ha, hb;
    asm("{\n\t"
        "  .reg .b16 h0, h1;\n\t"
        "  cvt.rn.f16x2.f32 %0, %4, %3;\n\t"
        "  mov.b32 {h0, h1}, %0;\n\t"
        "  cvt.f32.f16 %1, h0;\n\t"
        "  cvt.f32.f16 %2, h1;\n\t"
        "}"
        : "=r"(h), "=f"(ha), "=f"(hb)
        : "f"(a), "f"(b));
    const float ra = (fabsf(ha) <= 65504.0f) ? (a - ha) * kOzakiF16Scale : 0.0f;
    const float rb = (fabsf(hb) <= 65504.0f) ? (b - hb) * kOzakiF16Scale : 0.0f;
    uint32_t l;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(l) : "f"(ra), "f"(rb));
    hi = h;
    lo = l;
#endif
}
template <bool USE_BF16>
__device__ __forceinline__ void mma_f16_k16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
#if !STRATA_SEL_SM80
    (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    __trap();
#else
    if constexpr (USE_BF16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
#endif
}

constexpr int TC2_ITER = 8;               // 32-block tiles per CTA for v2 (256 blocks per CTA; q_idx loaded once)

constexpr int TC2_BK = IDX_DIM / 2;       // 64 dims per SMEM half-stage -> 16,384 B <= 32 KiB carveout!
union SmemTcV2 {
    uint2 sK[TC_NB][TC2_BK];                   // 16,384 B (3xTF32 half-K): {bh, bl} XOR-swizzled by (row & 3) << 2
    float red[IDX_HEADS][TC_QT][TC_NB + 1];    //  8,448 B (epilogue): per-head ReLU partial scores
};

// Opt-in STRATA_TILECERT_QSA=1 (+0 B SMEM union, 0-ULP):
//   - TC-1: STS.128-preserving quarter-warp rotated uint4 writes into sK[32][64] (2-way -> 1-way);
//   - TC-2: red[4][16][40] (TC_NB + 8 = 40; 10,240 B <= 16,384 B sK union) + float2 STS.64 (4-way -> 1-way).
union SmemTcV2Clean {
    uint2 sK[TC_NB][TC2_BK];                   // 16,384 B (identical XOR-swizzled layout)
    float red[IDX_HEADS][TC_QT][TC_NB + 8];    // 10,240 B <= 16,384 B (+0 B SMEM, 1-way STS.64)
};
static_assert(sizeof(SmemTcV2Clean) == sizeof(SmemTcV2), "SmemTcV2Clean must add 0 B SMEM");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 3)
#else
__global__ void __launch_bounds__(128, 2)
#endif
block_scores_tc_v2_tc_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                             const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                             float* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2Clean U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;
    const int my_nbid = (lane < TC_QT && q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    hi_nbid = __shfl_sync(0xffffffffu, hi_nbid, 0);
    if (b_first >= reach || b_first >= hi_nbid) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float qv[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            qv[s][0] = r0 ? qa[8 * s] : 0.f;
            qv[s][1] = r1 ? qb[8 * s] : 0.f;
            qv[s][2] = r0 ? qa[8 * s + 4] : 0.f;
            qv[s][3] = r1 ? qb[8 * s + 4] : 0.f;
        }
    }
#else
    uint32_t qh[16][4], ql[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const float f0 = r0 ? qa[8 * s] : 0.f;
            const float f1 = r1 ? qb[8 * s] : 0.f;
            const float f2 = r0 ? qa[8 * s + 4] : 0.f;
            const float f3 = r1 ? qb[8 * s + 4] : 0.f;
            qh[s][0] = tf32_hi(f0); ql[s][0] = tf32_hi(f0 - __uint_as_float(qh[s][0]));
            qh[s][1] = tf32_hi(f1); ql[s][1] = tf32_hi(f1 - __uint_as_float(qh[s][1]));
            qh[s][2] = tf32_hi(f2); ql[s][2] = tf32_hi(f2 - __uint_as_float(qh[s][2]));
            qh[s][3] = tf32_hi(f3); ql[s][3] = tf32_hi(f3 - __uint_as_float(qh[s][3]));
        }
    }
#endif
    for (int it = 0; it < TC2_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TC2_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int i = t; i < TC_NB * (TC2_BK / 4); i += 128) {
                const int r = i >> 4, c = i & 15;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + r < hi_nbid && b0 + r < max_blocks)
                    v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM + kh * TC2_BK)[c];
                const int c_swz = strata::kernels::tilecert_qsa::sk_c_swz(r, c);
                const uint32_t h0 = tf32_hi(v.x), h1 = tf32_hi(v.y), h2 = tf32_hi(v.z), h3 = tf32_hi(v.w);
                const uint32_t l0 = tf32_hi(v.x - __uint_as_float(h0)), l1 = tf32_hi(v.y - __uint_as_float(h1));
                const uint32_t l2 = tf32_hi(v.z - __uint_as_float(h2)), l3 = tf32_hi(v.w - __uint_as_float(h3));
                // TC-1: provably 16B-aligned branchless STS.128 rotated uint4 half stores (2-way -> 1-way).
                const uint4 v_lo = make_uint4(h0, l0, h1, l1);
                const uint4 v_hi = make_uint4(h2, l2, h3, l3);
                const bool flip = strata::kernels::tilecert_qsa::sk_u4_flip_first(c);
                const int idx0 = flip ? 1 : 0;
                uint4* dst4 = reinterpret_cast<uint4*>(&U.sK[r][0]) + (c_swz >> 1);
                dst4[idx0] = flip ? v_hi : v_lo;
                dst4[idx0 ^ 1] = flip ? v_lo : v_hi;
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int sg = kh * 8 + s;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                uint32_t ah_s[4], al_s[4];
                ah_s[0] = tf32_hi(qv[sg][0]); ah_s[1] = tf32_hi(qv[sg][1]);
                ah_s[2] = tf32_hi(qv[sg][2]); ah_s[3] = tf32_hi(qv[sg][3]);
                al_s[0] = tf32_hi(qv[sg][0] - __uint_as_float(ah_s[0]));
                al_s[1] = tf32_hi(qv[sg][1] - __uint_as_float(ah_s[1]));
                al_s[2] = tf32_hi(qv[sg][2] - __uint_as_float(ah_s[2]));
                al_s[3] = tf32_hi(qv[sg][3] - __uint_as_float(ah_s[3]));
#endif
                const int swz = (gid & 3) << 2;
                const int c0 = (8 * s + tig) ^ swz, c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint2* kr = &U.sK[n * 8 + gid][0];
                    const uint2 k0 = kr[c0], k1 = kr[c1];
                    const uint32_t bh[2] = {k0.x, k1.x};
                    const uint32_t bl[2] = {k0.y, k1.y};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    mma_tf32(acc[n], al_s, bh);
                    mma_tf32(acc[n], ah_s, bl);
                    mma_tf32(acc[n], ah_s, bh);
#else
                    mma_tf32(acc[n], ql[sg], bh);
                    mma_tf32(acc[n], qh[sg], bl);
                    mma_tf32(acc[n], qh[sg], bh);
#endif
                }
            }
        }
        __syncthreads();
        // TC-2: provably 8B-aligned 1-way float2 STS.64 epilogue stores into red[4][16][40] (NaN/-0 0-ULP).
        float2* r0 = reinterpret_cast<float2*>(&U.red[h][gid][0]);
        float2* r1 = reinterpret_cast<float2*>(&U.red[h][gid + 8][0]);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c2 = n * 4 + tig;
            r0[c2] = make_float2(acc[n][0] > 0.0f ? acc[n][0] : 0.0f, acc[n][1] > 0.0f ? acc[n][1] : 0.0f);
            r1[c2] = make_float2(acc[n][2] > 0.0f ? acc[n][2] : 0.0f, acc[n][3] > 0.0f ? acc[n][3] : 0.0f);
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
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

// V2 exact 3xTF32 tensor-core block scorer (sm_80+, default ON, opt-out STRATA_SELECT_TC_V2=0):
// Bit-for-bit identical scores to block_scores_tc_kernel:
//   (1) early CTA exit before loading q_idx when b_first >= hi_nbid;
//   (2) 1 warp = 1 indexer head holding its 16-query slice in registers (0 sQ SMEM, 0 spills, 4x fewer Q cvt.rna.tf32);
//   (3) half-K pre-split uint2 sK[32][64] = {bh, bl} XOR-swizzled (16.4 KB SMEM <= 32 KiB carveout -> 3+ CTAs/SM);
//   (4) grid (qtiles, btiles) with TC2_ITER=8 for L2 key sharing + 100% coalesced 128-B output stores.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 3)
#else
__global__ void __launch_bounds__(128, 2)
#endif
block_scores_tc_v2_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                          const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                          float* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;
    const int my_nbid = (lane < TC_QT && q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    hi_nbid = __shfl_sync(0xffffffffu, hi_nbid, 0);
    if (b_first >= reach || b_first >= hi_nbid) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float qv[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            qv[s][0] = r0 ? qa[8 * s] : 0.f;
            qv[s][1] = r1 ? qb[8 * s] : 0.f;
            qv[s][2] = r0 ? qa[8 * s + 4] : 0.f;
            qv[s][3] = r1 ? qb[8 * s + 4] : 0.f;
        }
    }
#else
    uint32_t qh[16][4], ql[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const float f0 = r0 ? qa[8 * s] : 0.f;
            const float f1 = r1 ? qb[8 * s] : 0.f;
            const float f2 = r0 ? qa[8 * s + 4] : 0.f;
            const float f3 = r1 ? qb[8 * s + 4] : 0.f;
            qh[s][0] = tf32_hi(f0); ql[s][0] = tf32_hi(f0 - __uint_as_float(qh[s][0]));
            qh[s][1] = tf32_hi(f1); ql[s][1] = tf32_hi(f1 - __uint_as_float(qh[s][1]));
            qh[s][2] = tf32_hi(f2); ql[s][2] = tf32_hi(f2 - __uint_as_float(qh[s][2]));
            qh[s][3] = tf32_hi(f3); ql[s][3] = tf32_hi(f3 - __uint_as_float(qh[s][3]));
        }
    }
#endif
    for (int it = 0; it < TC2_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TC2_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int i = t; i < TC_NB * (TC2_BK / 4); i += 128) {
                const int r = i >> 4, c = i & 15;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + r < hi_nbid && b0 + r < max_blocks)
                    v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM + kh * TC2_BK)[c];
                const int c_swz = (c ^ (r & 3)) * 4;
                const uint32_t h0 = tf32_hi(v.x), h1 = tf32_hi(v.y), h2 = tf32_hi(v.z), h3 = tf32_hi(v.w);
                const uint32_t l0 = tf32_hi(v.x - __uint_as_float(h0)), l1 = tf32_hi(v.y - __uint_as_float(h1));
                const uint32_t l2 = tf32_hi(v.z - __uint_as_float(h2)), l3 = tf32_hi(v.w - __uint_as_float(h3));
                uint2* dst = &U.sK[r][c_swz];
                dst[0] = make_uint2(h0, l0);
                dst[1] = make_uint2(h1, l1);
                dst[2] = make_uint2(h2, l2);
                dst[3] = make_uint2(h3, l3);
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int sg = kh * 8 + s;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                uint32_t ah_s[4], al_s[4];
                ah_s[0] = tf32_hi(qv[sg][0]); ah_s[1] = tf32_hi(qv[sg][1]);
                ah_s[2] = tf32_hi(qv[sg][2]); ah_s[3] = tf32_hi(qv[sg][3]);
                al_s[0] = tf32_hi(qv[sg][0] - __uint_as_float(ah_s[0]));
                al_s[1] = tf32_hi(qv[sg][1] - __uint_as_float(ah_s[1]));
                al_s[2] = tf32_hi(qv[sg][2] - __uint_as_float(ah_s[2]));
                al_s[3] = tf32_hi(qv[sg][3] - __uint_as_float(ah_s[3]));
#endif
                const int swz = (gid & 3) << 2;
                const int c0 = (8 * s + tig) ^ swz, c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint2* kr = &U.sK[n * 8 + gid][0];
                    const uint2 k0 = kr[c0], k1 = kr[c1];
                    const uint32_t bh[2] = {k0.x, k1.x};
                    const uint32_t bl[2] = {k0.y, k1.y};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    mma_tf32(acc[n], al_s, bh);
                    mma_tf32(acc[n], ah_s, bl);
                    mma_tf32(acc[n], ah_s, bh);
#else
                    mma_tf32(acc[n], ql[sg], bh);
                    mma_tf32(acc[n], qh[sg], bl);
                    mma_tf32(acc[n], qh[sg], bh);
#endif
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            U.red[h][gid][c] = acc[n][0] > 0.0f ? acc[n][0] : 0.0f;
            U.red[h][gid][c + 1] = acc[n][1] > 0.0f ? acc[n][1] : 0.0f;
            U.red[h][gid + 8][c] = acc[n][2] > 0.0f ? acc[n][2] : 0.0f;
            U.red[h][gid + 8][c + 1] = acc[n][3] > 0.0f ? acc[n][3] : 0.0f;
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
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

constexpr int TCF_QT = 32;                // 2 m16 tiles per warp -> halves pooled global memory bandwidth
constexpr int TCF_NB = 32;                // 4 n8 tiles per warp
constexpr int TCF_ITER = 8;               // 256 blocks per CTA
union SmemTcV2F16 {
    uint32_t sK[TCF_NB][IDX_DIM / 2];          //  8,192 B (packed f16x2/bf16x2, XOR-swizzled by (r & 7) << 2)
    float red[IDX_HEADS][TCF_QT][TCF_NB + 8];  // 20,480 B (epilogue: stride 40, 0-way STS.64)
};

// Opt-in FP16/BF16 Tensor Core block scorer (STRATA_SELECT_F16=1 FP16 / =2 BF16, sm_80+):
// 2x TC throughput (m16n8k16 vs m16n8k8 TF32) + 2x larger query tile (TCF_QT=32 -> 2x fewer pooled loads),
// 20.5 KB SMEM -> 4 blocks/SM, STACK:0.
template <bool USE_BF16>
__global__ void __launch_bounds__(128, 3)
block_scores_tc_v2_f16_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                              const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                              float* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2F16 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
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
            aq[m][s][0] = pack_f16x2<USE_BF16>(va0.x, va0.y);
            aq[m][s][1] = pack_f16x2<USE_BF16>(vb0.x, vb0.y);
            aq[m][s][2] = pack_f16x2<USE_BF16>(va1.x, va1.y);
            aq[m][s][3] = pack_f16x2<USE_BF16>(vb1.x, vb1.y);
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
            const uint32_t p0 = pack_f16x2<USE_BF16>(v.x, v.y);
            const uint32_t p1 = pack_f16x2<USE_BF16>(v.z, v.w);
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
                mma_f16_k16<USE_BF16>(acc0[n], aq[0][s][0], aq[0][s][1], aq[0][s][2], aq[0][s][3], k0, k1);
                mma_f16_k16<USE_BF16>(acc1[n], aq[1][s][0], aq[1][s][1], aq[1][s][2], aq[1][s][3], k0, k1);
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

union SmemTcV2Fp16x3 {
    uint2 sK[TC_NB][IDX_DIM / 2];              // 16,384 B (full K=128 {kh, kl} f16x2, XOR-swizzled by (r & 3) << 2)
    float red[IDX_HEADS][TC_QT][TC_NB + 8];    // 10,240 B (epilogue: stride 40 -> 0-way STS.64 & LDS)
};

// Ozaki 3xFP16 Tensor Core block scorer (STRATA_SELECT_F16=3, default on desktop sm_120, sm_80+ capable):
// Same 22-bit mantissa precision as 3xTF32 (q*k ~= qh*kh + (qh*kl + ql*kh)/2048 with separate acc_lo -> zero swamping),
// at 2x peak TC throughput (m16n8k16 vs m16n8k8), single K-stage (all K=128 fits in 16 KiB SMEM -> half the barriers),
// zero Q reconversion inside the tile loop, and 0-spill <=128-reg footprint (4 CTAs/SM on sm_120).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128, 3)
#endif
block_scores_tc_v2_fp16x3_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                 const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                 float* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2Fp16x3 U;
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;
    const int my_nbid = (lane < TC_QT && q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    hi_nbid = __shfl_sync(0xffffffffu, hi_nbid, 0);
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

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
            // Pair {8*s+tig, 8*s+4+tig} across lane^2 so LDS.64 feeds HMMA directly with 0 MOVs:
            // sK[r][8*s + 0..3] holds kh pairs, sK[r][8*s + 4..7] holds kl pairs (0-way STS.128 & LDS.64).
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
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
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
#endif   // !__HIPCC__
