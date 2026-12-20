// q4s: part of the Q4S expert monolith: the sm_70+ exact-integer FP16 TC prefill kernels (monolith lines 818-1136)
// q4s_tc_kernels.cuh - part of the Q4S expert monolith: the sm_70+ exact-integer FP16 TC prefill kernels (monolith lines 818-1136)

#pragma once

// Pre-split float activations into per-64 power-of-two scaled (xh, xl) FP16 pairs + inverse scale xs.
__global__ void __launch_bounds__(256)
k_q4s_split_act(const float* __restrict__ x, size_t n_groups,
                __half* __restrict__ xh, __half* __restrict__ xl, float* __restrict__ isc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5) +
                      static_cast<size_t>(threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
    }
    int e = static_cast<int>((__float_as_uint(am) >> 23) & 255u) - 127;
    e = min(max(e, -100), 100);
    const float sc = __uint_as_float(static_cast<unsigned>(127 + 10 - e) << 23);
    const float isc = __uint_as_float(static_cast<unsigned>(127 + e - 10) << 23);

    const float vx = v.x * sc;
    const float vy = v.y * sc;
    const __half h0 = __float2half_rn(vx);
    const __half h1 = __float2half_rn(vy);
    const __half l0 = __float2half_rn(vx - __half2float(h0));
    const __half l1 = __float2half_rn(vy - __half2float(h1));
    const __half2 hh = __halves2half2(h0, h1);
    const __half2 ll = __halves2half2(l0, l1);
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&hh);
    *reinterpret_cast<uint32_t*>(xl + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&ll);
    if (lane == 0) isc_out[gi] = isc;
}

// Per-code Tensor-Core grouped kernel (kTcM = 64 rows x kTcN = 32 entries per CTA).
// ZERO local C arrays (all scalars) -> guaranteed STACK == 0 and LOCAL == 0 on all sm_70..sm_121.
template <int C, bool DN>
__global__ void __launch_bounds__(128)
k_q4s_tc(const unsigned long long* __restrict__ grp_ptr,
         const int32_t* __restrict__ grp_start,
         const int32_t* __restrict__ tile_g,
         const int32_t* __restrict__ tile_j,
         const int32_t* __restrict__ ntiles_ptr,
         const int32_t* __restrict__ ent_dst,
         const int32_t* __restrict__ ent_tok,
         const __half* __restrict__ xh,
         const __half* __restrict__ xl,
         const float* __restrict__ xs,
         float* __restrict__ out,
         int rows,
         int K,
         const uint32_t* __restrict__ e8p,
         const uint32_t* __restrict__ trit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;

    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * kTcN;
    const int nt = min(kTcN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);

    constexpr int SB = TcStage<C>::kBytes;
    uint8_t* stg0 = smem;
    uint8_t* stg1 = smem + SB;
    __half* Ws = reinterpret_cast<__half*>(smem + 2 * SB);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + kTcN * kTcLd;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xl + kTcN * kTcLd);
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

    const int xc8 = (tid & 7) * 8;
    const int xr0 = tid >> 3;  // 0..15
    const int xrow0 = (xr0 < nt) ? (DN ? (first + xr0) : ent_tok[first + xr0]) : -1;
    const int xrow1 = (xr0 + 16 < nt) ? (DN ? (first + xr0 + 16) : ent_tok[first + xr0 + 16]) : -1;
    const int sxrow = (tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    // 4 x 4 = 16 scalar float accumulators (no local C array)
    float t00 = 0.0f, t01 = 0.0f, t02 = 0.0f, t03 = 0.0f;
    float t10 = 0.0f, t11 = 0.0f, t12 = 0.0f, t13 = 0.0f;
    float t20 = 0.0f, t21 = 0.0f, t22 = 0.0f, t23 = 0.0f;
    float t30 = 0.0f, t31 = 0.0f, t32 = 0.0f, t33 = 0.0f;

    uint4 rh0 = make_uint4(0, 0, 0, 0), rh1 = make_uint4(0, 0, 0, 0);
    uint4 rl0 = make_uint4(0, 0, 0, 0), rl1 = make_uint4(0, 0, 0, 0);
    float rs = 1.0f;

    auto fetch_x = [&](int gi) {
        if (xrow0 >= 0) {
            const size_t o = static_cast<size_t>(xrow0) * static_cast<size_t>(K) + static_cast<size_t>(gi) * 64 + xc8;
            rh0 = *reinterpret_cast<const uint4*>(xh + o);
            rl0 = *reinterpret_cast<const uint4*>(xl + o);
        }
        if (xrow1 >= 0) {
            const size_t o = static_cast<size_t>(xrow1) * static_cast<size_t>(K) + static_cast<size_t>(gi) * 64 + xc8;
            rh1 = *reinterpret_cast<const uint4*>(xh + o);
            rl1 = *reinterpret_cast<const uint4*>(xl + o);
        }
        if (tid < kTcN) {
            rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * static_cast<size_t>(ngr) + gi] : 1.0f;
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(Xh + xr0 * kTcLd + xc8) = rh0;
        *reinterpret_cast<uint4*>(Xl + xr0 * kTcLd + xc8) = rl0;
        *reinterpret_cast<uint4*>(Xh + (xr0 + 16) * kTcLd + xc8) = rh1;
        *reinterpret_cast<uint4*>(Xl + (xr0 + 16) * kTcLd + xc8) = rl1;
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

            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + half_col);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = decode8_int_h<C>(w0, w1);
            }
            __syncthreads();

            float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
            float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
            float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
            float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
            // Volta (sm_70): WMMA 16x16x16 fp16 -> fp32 with two scalar fragments
            using namespace nvcuda;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
            wmma::fill_fragment(acc0, 0.0f);
            wmma::fill_fragment(acc1, 0.0f);
            const __half* Wrow0 = Ws + warp * 16 * kTcLd;
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, Wrow0 + k16 * 16, kTcLd);
                {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, Xh + k16 * 16, kTcLd);
                    wmma::mma_sync(acc0, fa, fb, acc0);
                    wmma::load_matrix_sync(fb, Xl + k16 * 16, kTcLd);
                    wmma::mma_sync(acc0, fa, fb, acc0);
                }
                if (16 < nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, Xh + 16 * kTcLd + k16 * 16, kTcLd);
                    wmma::mma_sync(acc1, fa, fb, acc1);
                    wmma::load_matrix_sync(fb, Xl + 16 * kTcLd + k16 * 16, kTcLd);
                    wmma::mma_sync(acc1, fa, fb, acc1);
                }
            }
            float* Cw = Sx + kTcN + warp * 16 * kVoltaCwLd;
            __syncwarp();
            wmma::store_matrix_sync(Cw, acc0, kVoltaCwLd, wmma::mem_row_major);
            __syncwarp();
            c00 = Cw[gq * kVoltaCwLd + 2 * tq];
            c01 = Cw[gq * kVoltaCwLd + 2 * tq + 1];
            c02 = Cw[(gq + 8) * kVoltaCwLd + 2 * tq];
            c03 = Cw[(gq + 8) * kVoltaCwLd + 2 * tq + 1];
            c10 = Cw[gq * kVoltaCwLd + 8 + 2 * tq];
            c11 = Cw[gq * kVoltaCwLd + 8 + 2 * tq + 1];
            c12 = Cw[(gq + 8) * kVoltaCwLd + 8 + 2 * tq];
            c13 = Cw[(gq + 8) * kVoltaCwLd + 8 + 2 * tq + 1];
            if (16 < nt) {
                __syncwarp();
                wmma::store_matrix_sync(Cw, acc1, kVoltaCwLd, wmma::mem_row_major);
                __syncwarp();
                c20 = Cw[gq * kVoltaCwLd + 2 * tq];
                c21 = Cw[gq * kVoltaCwLd + 2 * tq + 1];
                c22 = Cw[(gq + 8) * kVoltaCwLd + 2 * tq];
                c23 = Cw[(gq + 8) * kVoltaCwLd + 2 * tq + 1];
                c30 = Cw[gq * kVoltaCwLd + 8 + 2 * tq];
                c31 = Cw[gq * kVoltaCwLd + 8 + 2 * tq + 1];
                c32 = Cw[(gq + 8) * kVoltaCwLd + 8 + 2 * tq];
                c33 = Cw[(gq + 8) * kVoltaCwLd + 8 + 2 * tq + 1];
            }
            __syncwarp();
#else
            // sm_75 (m16n8k8 x 2) and sm_80+ (m16n8k16)
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3,
                        Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + (lane >> 4) * 8);
                {
                    uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
                    const int off0 = (((lane >> 4) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                    ldsm_x4(bh0, bh1, bh2, bh3, Xh + off0);
                    ldsm_x4(bl0, bl1, bl2, bl3, Xl + off0);
                    mma16816(c00, c01, c02, c03, a0, a1, a2, a3, bh0, bh1);
                    mma16816(c10, c11, c12, c13, a0, a1, a2, a3, bh2, bh3);
                    mma16816(c00, c01, c02, c03, a0, a1, a2, a3, bl0, bl1);
                    mma16816(c10, c11, c12, c13, a0, a1, a2, a3, bl2, bl3);
                }
                if (16 < nt) {
                    uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
                    const int off1 = (16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                    ldsm_x4(bh0, bh1, bh2, bh3, Xh + off1);
                    ldsm_x4(bl0, bl1, bl2, bl3, Xl + off1);
                    mma16816(c20, c21, c22, c23, a0, a1, a2, a3, bh0, bh1);
                    mma16816(c30, c31, c32, c33, a0, a1, a2, a3, bh2, bh3);
                    mma16816(c20, c21, c22, c23, a0, a1, a2, a3, bl0, bl1);
                    mma16816(c30, c31, c32, c33, a0, a1, a2, a3, bl2, bl3);
                }
            }
#endif
            const float effA = okA ? (DhA * div255(blkA[2 + g]) * kHalfScale) : 0.0f;
            const float effB = okB ? (DhB * div255(blkB[2 + g]) * kHalfScale) : 0.0f;
            {
                const float s0 = Sx[0 + 2 * tq], s1 = Sx[0 + 2 * tq + 1];
                t00 += (effA * s0) * c00; t01 += (effA * s1) * c01;
                t02 += (effB * s0) * c02; t03 += (effB * s1) * c03;
            }
            {
                const float s0 = Sx[8 + 2 * tq], s1 = Sx[8 + 2 * tq + 1];
                t10 += (effA * s0) * c10; t11 += (effA * s1) * c11;
                t12 += (effB * s0) * c12; t13 += (effB * s1) * c13;
            }
            if (16 < nt) {
                const float s0 = Sx[16 + 2 * tq], s1 = Sx[16 + 2 * tq + 1];
                t20 += (effA * s0) * c20; t21 += (effA * s1) * c21;
                t22 += (effB * s0) * c22; t23 += (effB * s1) * c23;
                const float s2 = Sx[24 + 2 * tq], s3 = Sx[24 + 2 * tq + 1];
                t30 += (effA * s2) * c30; t31 += (effA * s3) * c31;
                t32 += (effB * s2) * c32; t33 += (effB * s3) * c33;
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

