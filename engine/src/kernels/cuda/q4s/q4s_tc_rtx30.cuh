// q4s: part of the Q4S expert monolith: the STRATA_RTX30 CUDA sm_80+ INT8 TC prefill kernels (monolith lines 1137-1422)
// q4s_tc_rtx30.cuh - part of the Q4S expert monolith: the STRATA_RTX30 CUDA sm_80+ INT8 TC prefill kernels (monolith lines 1137-1422)

#pragma once

#ifdef STRATA_RTX30_CUDA
// -----------------------------------------------------------------------------
// CUDA sm_80+ Ampere INT8 Tensor-Core Prefill Kernels (STRATA_RTX30_Q4=1 fast)
// Runs mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (284 TOPS on RTX 3090 vs
// 35.5 TFLOPS for 2xFP16 hi+lo!), halving SMEM footprint and boosting occupancy.
// -----------------------------------------------------------------------------
constexpr int kTcI8Ld = 80;  // 64 int8 values + 16B bank-conflict padding (16B aligned)

__device__ __forceinline__ void mma16832_s8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d0; (void) d1; (void) d2; (void) d3; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// 8 weights (w0, w1) -> 8 exact signed int8 integers in uint2 (for unsigned codes C=3..6, maps q -> 2*q - (2^C - 1)).
template <int C>
__device__ __forceinline__ uint2 decode8_int_s8(uint32_t w0, uint32_t w1) {
    if constexpr (code_signed(C)) {
        return make_uint2(w0, w1);
    } else {
        constexpr uint32_t kC = ((1u << C) - 1u) * 0x01010101u;
        return make_uint2(swar_sub4(w0 << 1, kC), swar_sub4(w1 << 1, kC));
    }
}

template <int C>
constexpr size_t tc_i8_smem_bytes() {
    const size_t main_b = 2 * static_cast<size_t>(TcStage<C>::kBytes) +
                          static_cast<size_t>(kTcM) * kTcI8Ld +
                          static_cast<size_t>(kTcN) * kTcI8Ld +
                          ((C == 1 || C == 7) ? 2048 : 0) +
                          static_cast<size_t>(kTcN) * 4;
    const size_t ep_b = static_cast<size_t>(kTcN) * kTcCl * sizeof(float);
    return main_b > ep_b ? main_b : ep_b;
}

// Quantize float activations per 64-element group -> symmetric int8 + per-group float scale.
__global__ void __launch_bounds__(256)
k_q4s_quant_act_i8(const float* __restrict__ x, size_t n_groups,
                   int8_t* __restrict__ xq, float* __restrict__ sc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5) +
                      static_cast<size_t>(threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
    const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    const uint16_t pk = static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                        (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
    *reinterpret_cast<uint16_t*>(xq + gi * 64 + lane * 2) = pk;
    if (lane == 0) sc_out[gi] = sc;
}

template <int C, bool DN>
__global__ void __launch_bounds__(128)
k_q4s_tc_i8(const unsigned long long* __restrict__ grp_ptr,
            const int32_t* __restrict__ grp_start,
            const int32_t* __restrict__ tile_g,
            const int32_t* __restrict__ tile_j,
            const int32_t* __restrict__ ntiles,
            const int32_t* __restrict__ ent_dst,
            const int32_t* __restrict__ ent_tok,
            const int8_t* __restrict__ xq,
            const float* __restrict__ xs,
            float* __restrict__ out,
            int rows, int K,
            const uint32_t* __restrict__ e8p,
            const uint32_t* __restrict__ trit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles;
    (void) ent_dst; (void) ent_tok; (void) xq; (void) xs; (void) out; (void) rows; (void) K;
    (void) e8p; (void) trit;
    __trap();
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int ti = static_cast<int>(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int gidx = tile_g[ti];
    const int jt = tile_j[ti];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[gidx]));
    if (!blob) return;
    const int g0 = grp_start[gidx];
    const int g1 = grp_start[gidx + 1];
    const int first = g0 + jt * kTcN;
    const int nt = min(kTcN, g1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);

    constexpr int SB = TcStage<C>::kBytes;
    uint8_t* stg0 = smem;
    uint8_t* stg1 = smem + SB;
    int8_t* Ws = reinterpret_cast<int8_t*>(smem + 2 * SB);
    int8_t* Xs = Ws + kTcM * kTcI8Ld;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xs + kTcN * kTcI8Ld);
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kTcM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int wr = tid >> 1;
    const int half_col = (tid & 1) * 32;
    const int grow = (row0 + wr < rows) ? (row0 + wr) : row0;
    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int rA = warp * 16 + gq;
    const int rB = rA + 8;
    const bool okA = (row0 + rA < rows);
    const bool okB = (row0 + rB < rows);

    // 128 threads load 32 tokens x 64 bytes = 2048 bytes -> 1 uint4 (16B) per thread!
    const int xc16 = (tid & 3) * 16;
    const int xr = tid >> 2;  // 0..31
    const int xrow = (xr < nt) ? (DN ? (first + xr) : ent_tok[first + xr]) : -1;
    const int sxrow = (tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
    float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
    float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f;
    float t30 = 0.0f, t31 = 0.0f, t32 = 0.0f, t33 = 0.0f;

    uint4 rx = make_uint4(0, 0, 0, 0);
    float rs = 0.0f;

    auto fetch_x = [&](int gi) {
        if (xrow >= 0) {
            const size_t o = static_cast<size_t>(xrow) * static_cast<size_t>(K) + static_cast<size_t>(gi) * 64 + xc16;
            rx = *reinterpret_cast<const uint4*>(xq + o);
        }
        if (tid < kTcN) {
            rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * static_cast<size_t>(ngr) + gi] : 0.0f;
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(Xs + xr * kTcI8Ld + xc16) = rx;
        if (tid < kTcN) Sx[tid] = rs;
    };

    tc_stage_issue<C>(stg0, wbase, row0, rows, nsb, 0, tid);
    cp_async_commit();
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb + 1 < nsb) {
            uint8_t* nxt = ((sb & 1) == 0) ? stg1 : stg0;
            tc_stage_issue<C>(nxt, wbase, row0, rows, nsb, sb + 1, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint8_t* cur = ((sb & 1) == 0) ? stg0 : stg1;
        const uint8_t* blk = tc_stage_row<C>(cur, wbase, grow, wr, nsb, sb);
        const uint8_t* blkA = tc_stage_row<C>(cur, wbase, okA ? (row0 + rA) : row0, rA, nsb, sb);
        const uint8_t* blkB = tc_stage_row<C>(cur, wbase, okB ? (row0 + rB) : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blkA))));
        const float DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blkB))));

#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);

            uint2* wd = reinterpret_cast<uint2*>(Ws + wr * kTcI8Ld + half_col);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = decode8_int_s8<C>(w0, w1);
            }
            __syncthreads();

            int32_t d00 = 0, d01 = 0, d02 = 0, d03 = 0;
            int32_t d10 = 0, d11 = 0, d12 = 0, d13 = 0;
            int32_t d20 = 0, d21 = 0, d22 = 0, d23 = 0;
            int32_t d30 = 0, d31 = 0, d32 = 0, d33 = 0;

#pragma unroll
            for (int k32 = 0; k32 < 2; ++k32) {
                uint32_t a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3,
                        Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kTcI8Ld + k32 * 32 + (lane >> 4) * 16);
                {
                    uint32_t b0, b1, b2, b3;
                    const int off0 = (((lane >> 4) & 1) * 8 + (lane & 7)) * kTcI8Ld + k32 * 32 + ((lane >> 3) & 1) * 16;
                    ldsm_x4(b0, b1, b2, b3, Xs + off0);
                    mma16832_s8(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1);
                    mma16832_s8(d10, d11, d12, d13, a0, a1, a2, a3, b2, b3);
                }
                if (16 < nt) {
                    uint32_t b0, b1, b2, b3;
                    const int off1 = (16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kTcI8Ld + k32 * 32 + ((lane >> 3) & 1) * 16;
                    ldsm_x4(b0, b1, b2, b3, Xs + off1);
                    mma16832_s8(d20, d21, d22, d23, a0, a1, a2, a3, b0, b1);
                    mma16832_s8(d30, d31, d32, d33, a0, a1, a2, a3, b2, b3);
                }
            }

            const float effA = okA ? (DhA * div255(blkA[2 + g]) * kHalfScale) : 0.0f;
            const float effB = okB ? (DhB * div255(blkB[2 + g]) * kHalfScale) : 0.0f;
            {
                const float s0 = Sx[0 + 2 * tq], s1 = Sx[0 + 2 * tq + 1];
                t00 = fmaf(effA * s0, static_cast<float>(d00), t00);
                t01 = fmaf(effA * s1, static_cast<float>(d01), t01);
                t02 = fmaf(effB * s0, static_cast<float>(d02), t02);
                t03 = fmaf(effB * s1, static_cast<float>(d03), t03);
            }
            {
                const float s0 = Sx[8 + 2 * tq], s1 = Sx[8 + 2 * tq + 1];
                t10 = fmaf(effA * s0, static_cast<float>(d10), t10);
                t11 = fmaf(effA * s1, static_cast<float>(d11), t11);
                t12 = fmaf(effB * s0, static_cast<float>(d12), t12);
                t13 = fmaf(effB * s1, static_cast<float>(d13), t13);
            }
            if (16 < nt) {
                const float s0 = Sx[16 + 2 * tq], s1 = Sx[16 + 2 * tq + 1];
                t20 = fmaf(effA * s0, static_cast<float>(d20), t20);
                t21 = fmaf(effA * s1, static_cast<float>(d21), t21);
                t22 = fmaf(effB * s0, static_cast<float>(d22), t22);
                t23 = fmaf(effB * s1, static_cast<float>(d23), t23);
                const float s2 = Sx[24 + 2 * tq], s3 = Sx[24 + 2 * tq + 1];
                t30 = fmaf(effA * s2, static_cast<float>(d30), t30);
                t31 = fmaf(effA * s3, static_cast<float>(d31), t31);
                t32 = fmaf(effB * s2, static_cast<float>(d32), t32);
                t33 = fmaf(effB * s3, static_cast<float>(d33), t33);
            }
            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

    Cb[(0 + 2 * tq) * kTcCl + rA] = t00;
    Cb[(0 + 2 * tq + 1) * kTcCl + rA] = t01;
    Cb[(0 + 2 * tq) * kTcCl + rB] = t02;
    Cb[(0 + 2 * tq + 1) * kTcCl + rB] = t03;
    Cb[(8 + 2 * tq) * kTcCl + rA] = t10;
    Cb[(8 + 2 * tq + 1) * kTcCl + rA] = t11;
    Cb[(8 + 2 * tq) * kTcCl + rB] = t12;
    Cb[(8 + 2 * tq + 1) * kTcCl + rB] = t13;
    Cb[(16 + 2 * tq) * kTcCl + rA] = t20;
    Cb[(16 + 2 * tq + 1) * kTcCl + rA] = t21;
    Cb[(16 + 2 * tq) * kTcCl + rB] = t22;
    Cb[(16 + 2 * tq + 1) * kTcCl + rB] = t23;
    Cb[(24 + 2 * tq) * kTcCl + rA] = t30;
    Cb[(24 + 2 * tq + 1) * kTcCl + rA] = t31;
    Cb[(24 + 2 * tq) * kTcCl + rB] = t32;
    Cb[(24 + 2 * tq + 1) * kTcCl + rB] = t33;
    __syncthreads();

    for (int i = tid; i < kTcN * kTcM; i += 128) {
        const int c = i / kTcM;
        const int r = i - c * kTcM;
        if (c < nt && row0 + r < rows) {
            const int e = first + c;
            const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
            out[dst_row * static_cast<size_t>(rows) + row0 + r] = Cb[c * kTcCl + r];
        }
    }
#endif
}

#endif  // STRATA_RTX30_CUDA
