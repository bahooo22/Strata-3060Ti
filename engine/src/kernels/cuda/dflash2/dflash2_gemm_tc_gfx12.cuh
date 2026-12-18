// dflash2: the native RDNA4 gfx1201 Wave32 INT8 WMMA GEMM - gemm_tc_gfx12_kernel (inner STRATA_DF2_WMMA_GFX12 guard).

#pragma once

// Native RDNA4 gfx1201 Wave32 INT8 WMMA DFlash2 GEMM (STRATA_R9700_Q4=1):
// 128-thread CTA (4 waves) owns 16 output rows x ncols <= MAXC columns, splits 16 K-blocks of 32 across 4 waves,
// unpacks Q4_0 weights directly to signed int8 (q - 8) via df2_u4x4_to_s8x4 (zero xsum overhead, 0 spills).
template <bool Q4, int MAXC>
__global__ void __launch_bounds__(128) gemm_tc_gfx12_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                            const float* __restrict__ xd, int n_in, int ncols) {
#if STRATA_DF2_WMMA_GFX12
    constexpr int kNTiles = (MAXC + 15) / 16;
    // Pad LDS strides to eliminate 16-way bank conflicts on RDNA4:
    // 520 B = 130 banks (2 mod 32) -> 16 lanes x ds_read_b64 hit all 32 banks conflict-free (16x faster);
    // 17 floats (gcd(17,32)=1) and MAXC+1 floats eliminate s_xd/s_out bank conflicts.
    __shared__ __align__(8) int8_t s_xq[MAXC][520];
    __shared__ float s_xd[MAXC][17];
    __shared__ float s_out[4][16][MAXC + 1];

    const int c0 = (int) blockIdx.y * MAXC;
    if (c0 >= ncols) return;
    const int nc = (ncols - c0 < MAXC) ? (ncols - c0) : MAXC;

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int row_g = (int) blockIdx.x * 16;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0  = row_g - sg.row0;
    const int nb    = n_in >> 5;
    const int steps = nb >> 4;

    const uint8_t* base_q0 = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half*  base_d0 = sg.d + (size_t) row0 * nb;
    const __half*  base_d1 = base_d0 + (size_t) 8 * nb;

    const uint8_t* my_q = (l16 < 8) ? base_q0 : base_q1;
    const __half*  my_d = (l16 < 8) ? base_d0 : base_d1;
    const int row_in_8  = l16 & 7;

    float acc[kNTiles][8];
#pragma unroll
    for (int ct = 0; ct < kNTiles; ++ct) {
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[ct][k] = 0.f;
    }
    const int n_in_i4 = n_in >> 4;
    const int4* __restrict__ xq4 = reinterpret_cast<const int4*>(xq + (size_t) c0 * (size_t) n_in);
    const float* __restrict__ xd_c = xd + (size_t) c0 * (size_t) nb;

    for (int st = 0; st < steps; ++st) {
        const int tot_i4 = nc * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c  = i >> 5;
            const int k4 = i & 31;
            const int4 v = xq4[(size_t) c * n_in_i4 + st * 32 + k4];
            *reinterpret_cast<int2*>(&s_xq[c][k4 * 16])     = make_int2(v.x, v.y);
            *reinterpret_cast<int2*>(&s_xq[c][k4 * 16 + 8]) = make_int2(v.z, v.w);
        }
        const int tot_d = nc * 16;
        for (int i = tid; i < tot_d; i += 128) {
            const int c  = i >> 4;
            const int bi = i & 15;
            s_xd[c][bi] = xd_c[(size_t) c * nb + st * 16 + bi];
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            uint32_t a00, a01, a10, a11;
            if constexpr (Q4) {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
                    my_q + (size_t) st * 2048 + (size_t) row_in_8 * 256 + (size_t) bi * 16);
                const uint32_t r0 = w32[hi];
                const uint32_t r1 = w32[2 + hi];
                a00 = df2_u4x4_to_s8x4(r0 & 0x0F0F0F0Fu);
                a01 = df2_u4x4_to_s8x4((r0 >> 4) & 0x0F0F0F0Fu);
                a10 = df2_u4x4_to_s8x4(r1 & 0x0F0F0F0Fu);
                a11 = df2_u4x4_to_s8x4((r1 >> 4) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p = my_q + (size_t) st * 4096 + (size_t) row_in_8 * 512 + (size_t) bi * 32;
                const uint2 v0 = *reinterpret_cast<const uint2*>(p + hi * 8);
                const uint2 v1 = *reinterpret_cast<const uint2*>(p + 16 + hi * 8);
                a00 = v0.x; a01 = v0.y; a10 = v1.x; a11 = v1.y;
            }
            const float dw_my = __half2float(my_d[(size_t) st * 128 + (size_t) row_in_8 * 16 + bi]);
            float dw[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dw[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
            }
#pragma unroll
            for (int ct = 0; ct < kNTiles; ++ct) {
                const int col = ct * 16 + l16;
                const int2 bv0 = (col < nc) ? *reinterpret_cast<const int2*>(&s_xq[col][bi * 32 + hi * 8]) : make_int2(0, 0);
                const int2 bv1 = (col < nc) ? *reinterpret_cast<const int2*>(&s_xq[col][bi * 32 + 16 + hi * 8]) : make_int2(0, 0);
                df2_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = df2_wmma_s8_g12(df2_i8x8_t{(int) a00, (int) a01}, df2_i8x8_t{bv0.x, bv0.y}, dot);
                dot = df2_wmma_s8_g12(df2_i8x8_t{(int) a10, (int) a11}, df2_i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = (col < nc) ? s_xd[col][bi] : 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc[ct][k] = fmaf(dw[k] * dx, (float) dot[k], acc[ct][k]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ct = 0; ct < kNTiles; ++ct) {
        const int col = ct * 16 + l16;
        if (col < nc) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_out[warp][hi * 8 + k][col] = acc[ct][k];
            }
        }
    }
    __syncthreads();

    constexpr int kColShift = (MAXC == 8) ? 3 : ((MAXC == 16) ? 4 : 5);
    constexpr int kColMask  = MAXC - 1;
    for (int i = tid; i < 16 * MAXC; i += 128) {
        const int r = i >> kColShift;
        const int c = i & kColMask;
        if (c < nc) {
            sg.y[(size_t) (c0 + c) * sg.n_out + row0 + r] =
                (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        }
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

