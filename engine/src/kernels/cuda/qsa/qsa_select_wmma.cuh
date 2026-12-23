// qsa: HIP WMMA scorers - gfx12 RDNA4 and R9700 (gfx1201) FP16 block scores with the device gates

#pragma once

#if defined(__HIPCC__)
// ---- gfx12 (RDNA4: gfx1200 / gfx1201) scorer on v_wmma_f32_16x16x16_bf16 (wave32).  Same GEMM as above: for a tile of 16
// queries, every block's score is sum over the 4 indexer heads of relu(q_h . k), K = 128.  FP32-level accuracy from a
// three-way bf16 split of both operands (x = hi + mid + lo EXACTLY - the top 8, next 8 and last 8 bits of the fp32
// mantissa, so bf16's fp32-sized exponent range needs no scaling) and the six products of order <= 2, smallest first;
// like the TF32 kernel it sums in another order than the warp kernel (not bitwise).  The tail block n_bid is the warp
// kernel's arithmetic (block_scores_tail_kernel).
//   D = A x B with A = 16 key blocks (row l%16 of a lane, k = 8*(l/16)+i), B = 16 queries (column l%16, same k):
//   a lane ends up with 8 consecutive blocks of ONE query, written as one run.  No LDS for keys: a lane reads its
//   32-byte slice of the key row from global (the 16 query tiles of a launch re-read them from L2); the queries are
//   split once per CTA into LDS.
// gfx11 (RDNA3 / RDNA3.5) has the same instruction with another fragment layout: a lane holds all 16 k of its row
// (A) or column (B) - lanes 16..31 repeat lanes 0..15 - and D[2i + l/16][l%16]; SEL_KL is the k per lane, SEL_KOFF(g)
// the first, SEL_ROW(i, g) the D row of element i.  Same products, same order per element as on gfx12.
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_SEL_GFX12 1
#define STRATA_SEL_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__) || defined(__gfx1152__)
#define STRATA_SEL_GFX12 0
#define STRATA_SEL_GFX11 1
#else
#define STRATA_SEL_GFX12 0
#define STRATA_SEL_GFX11 0
#endif
#if STRATA_SEL_GFX11
constexpr int SEL_KL = 16;
#define SEL_KOFF(g) 0
#define SEL_ROW(i, g) (2 * (i) + (g))
#else
constexpr int SEL_KL = 8;
#define SEL_KOFF(g) ((g) * 8)
#define SEL_ROW(i, g) ((g) * 8 + (i))
#endif
typedef short sel_s8 __attribute__((ext_vector_type(SEL_KL)));
typedef float sel_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t sel_u4 __attribute__((ext_vector_type(SEL_KL / 2)));
constexpr int WQT = 16;                    // queries per CTA (the N of one WMMA)
constexpr int WITER = 4;                   // key tiles per warp (the CTA covers 4 warps * WITER * 16 blocks)
constexpr int WQS = IDX_DIM + 8;           // bf16 elements per LDS row: 272 bytes, conflict-free 16-byte reads

__device__ __forceinline__ sel_f8 wmma_bf16(const sel_s8& a, const sel_s8& b, const sel_f8& c) {
#if STRATA_SEL_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#elif STRATA_SEL_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    __trap();
    return c;
#endif
}
// the bf16 pieces of x as fp32 bit patterns whose upper 16 bits are the bf16 (lower 16 are zero)
__device__ __forceinline__ void split3(float x, uint32_t& hi, uint32_t& mid, uint32_t& lo) {
    hi = __float_as_uint(x) & 0xffff0000u;
    const float r1 = x - __uint_as_float(hi);                   // exact
    mid = __float_as_uint(r1) & 0xffff0000u;
    lo = __float_as_uint(r1 - __uint_as_float(mid)) & 0xffff0000u;   // exact: at most 8 significant bits left
}
__device__ __forceinline__ uint32_t pack_bf16x2(uint32_t a, uint32_t b) {   // low half = a's bf16, high half = b's
#if STRATA_SEL_GFX12 || STRATA_SEL_GFX11
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
#else
    return (a >> 16) | (b & 0xffff0000u);
#endif
}

__global__ void __launch_bounds__(128) block_scores_wmma_kernel(const float* __restrict__ pooled,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    __shared__ __align__(16) uint16_t sq[3][IDX_HEADS][WQT][WQS];   // hi / mid / lo, [head][query][dim]
    __shared__ int s_nbid[WQT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.y * WQT;
    for (int i = t; i < WQT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int row = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + qr) * IDX_HEADS * IDX_DIM)[h * (IDX_DIM / 4) + c];
        const float x[4] = {v.x, v.y, v.z, v.w};
        uint32_t hb[4], mb[4], lb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) split3(x[j], hb[j], mb[j], lb[j]);
        *reinterpret_cast<uint2*>(&sq[0][h][qr][c * 4]) = make_uint2(pack_bf16x2(hb[0], hb[1]), pack_bf16x2(hb[2], hb[3]));
        *reinterpret_cast<uint2*>(&sq[1][h][qr][c * 4]) = make_uint2(pack_bf16x2(mb[0], mb[1]), pack_bf16x2(mb[2], mb[3]));
        *reinterpret_cast<uint2*>(&sq[2][h][qr][c * 4]) = make_uint2(pack_bf16x2(lb[0], lb[1]), pack_bf16x2(lb[2], lb[3]));
    }
    if (t < WQT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    __syncthreads();
    int hi_nbid = 0;
#pragma unroll
    for (int i = 0; i < WQT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    const int64_t qi = q0 + l16;
    const int nb_q = s_nbid[l16];
    for (int it = 0; it < WITER; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.x * WITER + it) * 4 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;          // warp-uniform; later tiles start higher
        const int64_t row = b0 + l16;
        const bool rv = row < reach && row < hi_nbid && row < max_blocks;
        const float* kp = pooled + (rv ? row : 0) * IDX_DIM + SEL_KOFF(g);
        // acc: the hi*hi products; cor: the five smaller ones (<= 2^-8 of it). Kept apart and added once at the end: a
        // correction summed into the big accumulator is rounded to ITS ulp at every one of the 48 steps (measured: 8e-7
        // of the score scale; apart, near the warp kernel's)
        sel_f8 acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h] = cor[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            float x[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL / 4; ++j) {
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (rv) kv = *reinterpret_cast<const float4*>(kp + kk * 16 + 4 * j);
                x[4 * j] = kv.x; x[4 * j + 1] = kv.y; x[4 * j + 2] = kv.z; x[4 * j + 3] = kv.w;
            }
            uint32_t hb[SEL_KL], mb[SEL_KL], lb[SEL_KL];
#pragma unroll
            for (int j = 0; j < SEL_KL; ++j) split3(x[j], hb[j], mb[j], lb[j]);
            sel_u4 ah, am, al;
#pragma unroll
            for (int j = 0; j < SEL_KL / 2; ++j) {
                ah[j] = pack_bf16x2(hb[2 * j], hb[2 * j + 1]);
                am[j] = pack_bf16x2(mb[2 * j], mb[2 * j + 1]);
                al[j] = pack_bf16x2(lb[2 * j], lb[2 * j + 1]);
            }
            const sel_s8 Ah = __builtin_bit_cast(sel_s8, ah), Am = __builtin_bit_cast(sel_s8, am),
                         Al = __builtin_bit_cast(sel_s8, al);
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_s8 Bh = *reinterpret_cast<const sel_s8*>(&sq[0][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bm = *reinterpret_cast<const sel_s8*>(&sq[1][h][l16][kk * 16 + SEL_KOFF(g)]);
                const sel_s8 Bl = *reinterpret_cast<const sel_s8*>(&sq[2][h][l16][kk * 16 + SEL_KOFF(g)]);
                cor[h] = wmma_bf16(Al, Bh, cor[h]);
                cor[h] = wmma_bf16(Ah, Bl, cor[h]);
                cor[h] = wmma_bf16(Am, Bm, cor[h]);
                cor[h] = wmma_bf16(Ah, Bm, cor[h]);
                cor[h] = wmma_bf16(Am, Bh, cor[h]);
                acc[h] = wmma_bf16(Ah, Bh, acc[h]);
            }
        }
        // relu per head, heads added in order (as the warp kernel); this lane: query qi, blocks b0 + SEL_ROW(i, g)
        if (qi < nq) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t b = b0 + SEL_ROW(i, g);
                if (b >= nb_q || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][i] + cor[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}


// ---- R9700 (gfx1201, STRATA_R9700_Q4=1): FP16 WMMA block scorers (32,768 B LDS -> 2 CTAs/CU!) ----
// 1-slice FP16 WMMA: WQT=32 (8 waves = 2 Q-tiles x 4 B-tiles), 1 WMMA vs 6 BF16 WMMAs (6x less compute!),
// 0-bank-conflict XOR-swizzled sq[4][32][128] (exact 32,768 B, register-only nb_q/hi_nbid via warp shuffle!).
// 2-slice FP16 WMMA (exact mode / fallback): WQT=16 (4 waves), hi+lo FP16 (21-bit FP32-exact), 3 WMMAs, exact 32,768 B LDS.
typedef _Float16 sel_h8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ sel_f8 wmma_f16(const sel_h8& a, const sel_h8& b, const sel_f8& c) {
#if STRATA_SEL_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __trap();
    return c;
#endif
}

constexpr int WQT_R97 = 32;
constexpr int WITER_R97 = 8;

__global__ void __launch_bounds__(256) pooled_to_f16_r9700_kernel(
    const float* __restrict__ pooled, _Float16* __restrict__ dst, int64_t n_vec8) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vec8) return;
    const float4* sp = reinterpret_cast<const float4*>(pooled) + 2 * i;
    const float4 v0 = sp[0], v1 = sp[1];
    sel_h8 hv;
    hv[0] = (_Float16) fminf(fmaxf(v0.x, -65504.f), 65504.f);
    hv[1] = (_Float16) fminf(fmaxf(v0.y, -65504.f), 65504.f);
    hv[2] = (_Float16) fminf(fmaxf(v0.z, -65504.f), 65504.f);
    hv[3] = (_Float16) fminf(fmaxf(v0.w, -65504.f), 65504.f);
    hv[4] = (_Float16) fminf(fmaxf(v1.x, -65504.f), 65504.f);
    hv[5] = (_Float16) fminf(fmaxf(v1.y, -65504.f), 65504.f);
    hv[6] = (_Float16) fminf(fmaxf(v1.z, -65504.f), 65504.f);
    hv[7] = (_Float16) fminf(fmaxf(v1.w, -65504.f), 65504.f);
    reinterpret_cast<sel_h8*>(dst)[i] = hv;
}

__global__ void __launch_bounds__(256, 2) block_scores_wmma_f16_r9700_kernel(
    const _Float16* __restrict__ pooled_f16, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
    float* __restrict__ out) {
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
    __syncthreads();

    // Every warp covers ALL 32 queries (2 Q-tiles) against its own 16-block tile -> 2x reuse of every Bh_k global load!
    const int64_t qi_l = q0 + lane;
    const int nb_ql = qi_l < nq ? steps[qi_l * kStepCount + kStepNBid] : 0;
    int hi_nbid = nb_ql;
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 1));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 2));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 4));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 8));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 16));
    if (hi_nbid <= 0) return;

    const int l16_swz = l16 & 7;
    const bool has_q1 = (q0 + 16) < nq;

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
        const sel_h8 Bh_zero = sel_h8{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
        sel_h8 Bh_cur = rv ? *reinterpret_cast<const sel_h8*>(kp) : Bh_zero;
#pragma unroll 1
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            const sel_h8 Bh_k = Bh_cur;
            if (kk + 1 < IDX_DIM / 16) Bh_cur = rv ? *reinterpret_cast<const sel_h8*>(kp + (kk + 1) * 16) : Bh_zero;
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
        if (b < max_blocks && b < hi_nbid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int nb0 = __shfl_sync(0xffffffffu, nb_ql, 8 * g + i);
                const int64_t qi0 = q0 + 8 * g + i;
                if (qi0 < nq && b < nb0) {
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc0[h][i];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi0 * max_blocks + b] = score;
                }
            }
            if (has_q1) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int nb1 = __shfl_sync(0xffffffffu, nb_ql, 16 + 8 * g + i);
                    const int64_t qi1 = q0 + 16 + 8 * g + i;
                    if (qi1 < nq && b < nb1) {
                        float score = 0.0f;
#pragma unroll
                        for (int h = 0; h < IDX_HEADS; ++h) {
                            const float d = acc1[h][i];
                            score += d > 0.0f ? d : 0.0f;
                        }
                        out[qi1 * max_blocks + b] = score;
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

__global__ void __launch_bounds__(128, 2) block_scores_wmma_f16_2s_r9700_kernel(
    const float* __restrict__ pooled, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
    float* __restrict__ out) {
#if STRATA_SEL_GFX12
    __shared__ __align__(16) _Float16 sq[2][IDX_HEADS][WQT][IDX_DIM];   // exact 32,768 B -> 2 CTAs/CU!
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.x * WQT;

    for (int i = t; i < WQT * IDX_HEADS * (IDX_DIM / 8); i += 128) {
        const int row = i / (IDX_DIM / 8), c8 = i % (IDX_DIM / 8);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) {
            const float4* qp = reinterpret_cast<const float4*>(q_idx + ((q0 + qr) * IDX_HEADS + h) * IDX_DIM + c8 * 8);
            v0 = qp[0];
            v1 = qp[1];
        }
        const float xf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        sel_h8 hi_v, lo_v;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xc = fminf(fmaxf(xf[j], -65504.f), 65504.f);
            const _Float16 h0 = (_Float16) xc;
            hi_v[j] = h0;
            lo_v[j] = (_Float16) (xc - (float) h0);
        }
        const int off = (c8 ^ (qr & 7)) * 8;
        *reinterpret_cast<sel_h8*>(&sq[0][h][qr][off]) = hi_v;
        *reinterpret_cast<sel_h8*>(&sq[1][h][qr][off]) = lo_v;
    }
    __syncthreads();

    const int64_t qi_l = q0 + l16;
    const int nb_ql = qi_l < nq ? steps[qi_l * kStepCount + kStepNBid] : 0;
    int hi_nbid = nb_ql;
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 1));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 2));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 4));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 8));
    if (hi_nbid <= 0) return;

    int nb_m[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) nb_m[i] = __shfl_sync(0xffffffffu, nb_ql, 8 * g + i);

    const int l16_swz = l16 & 7;
    for (int it = 0; it < WITER_R97; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.y * WITER_R97 + it) * 4 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;
        const int64_t row = b0 + l16;
        const bool rv = row < reach && row < hi_nbid && row < max_blocks;
        const float* kp = pooled + (rv ? row : 0) * IDX_DIM + 8 * g;
        sel_f8 acc[IDX_HEADS], cor[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            acc[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            cor[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
#pragma unroll 1
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            float4 k0 = make_float4(0.f, 0.f, 0.f, 0.f), k1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (rv) {
                const float4* kp4 = reinterpret_cast<const float4*>(kp + kk * 16);
                k0 = kp4[0];
                k1 = kp4[1];
            }
            const float kf[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
            sel_h8 Bh_k, Bl_k;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float kc = fminf(fmaxf(kf[j], -65504.f), 65504.f);
                const _Float16 h0 = (_Float16) kc;
                Bh_k[j] = h0;
                Bl_k[j] = (_Float16) (kc - (float) h0);
            }
            const int c8 = ((2 * kk + g) ^ l16_swz) * 8;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_h8 Ah_q = *reinterpret_cast<const sel_h8*>(&sq[0][h][l16][c8]);
                const sel_h8 Al_q = *reinterpret_cast<const sel_h8*>(&sq[1][h][l16][c8]);
                cor[h] = wmma_f16(Al_q, Bh_k, cor[h]);
                cor[h] = wmma_f16(Ah_q, Bl_k, cor[h]);
                acc[h] = wmma_f16(Ah_q, Bh_k, acc[h]);
            }
        }
        const int64_t b = b0 + l16;
        if (b < max_blocks && b < hi_nbid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t qi = q0 + 8 * g + i;
                if (qi >= nq || b >= nb_m[i]) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][i] + cor[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
#else
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#endif
}

// the WMMA kernel needs gfx12 (gfx1200/gfx1201) or gfx11 (gfx110x/gfx115x: the other fragment layout) code objects
bool sel_gfx12_device() {
    static int ok[64] = {};   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        cudaDeviceProp prop;
        ok[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                   (std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0 ||
                    strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)))
                      ? 1 : 2;
        cudaGetLastError();
    }
    return ok[dev] == 1;
}

// RDNA2 (gfx1030-gfx1036): the FP32 tiled scorer's tiling measured there
bool sel_gfx103_device() {
    static int ok[64] = {};   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        cudaDeviceProp prop;
        ok[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) ? 1 : 2;
        cudaGetLastError();
    }
    return ok[dev] == 1;
}
#endif  // __HIPCC__
