// dense_tc: prefill kernels - sm80 block-32 Q8_0 x Q8_1 and prompt prefill

#pragma once

#ifdef STRATA_RTX30_CUDA
// ---- Fast Ampere+ (sm_80+) Block-32 Q8_0 x Q8_1 Prefill Kernel: BM=128, BN=64, BK=64 ----
// Coalesced 8-thread-per-row Q8_0 & Q8_1 SMEM staging + ldmatrix.m8n8.x4 + MAGIC-biased mma.m16n8k32
// (0-ULP bit-exact I2F) + 100% coalesced 2-pass SMEM epilogue. Keeps exact block-32 Q8_0 x Q8_1 math!
// mma.m16n8k32 needs sm_80: the sm_70 / sm_75 code of the release arch lists holds a trap in its place (the launcher below only runs on sm_80+).
#if STRATA_DENSE_I8_SM80
__device__ __forceinline__ void ldsm4_q8pf(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}

__device__ __forceinline__ void mma_s8_m16n8k32_magic(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                      uint32_t a3, uint32_t b0, uint32_t b1) {
    constexpr int32_t kMagic = 0x4B400000;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kMagic));
}

__device__ __forceinline__ float magic_dotf(int32_t d) { return __int_as_float(d) - 12582912.0f; }
#endif  // STRATA_DENSE_I8_SM80: the kernel itself is always defined (the launcher names it on every arch), a trap where it cannot run
#if !defined(__HIPCC__)   // no HIP twin: the launcher below is CUDA-only

__global__ void __launch_bounds__(256) dense_q8_0_tc_prefill_sm80_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if !STRATA_DENSE_I8_SM80 || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
    __trap();   // mma.m16n8k32 needs sm_80 (never launched below it)
#else
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int LD_Q = 80;     // 64 int8 + 16B bank-conflict padding (16B aligned)
    constexpr int LD_EP = 132;   // 128 floats + 4 floats padding (bank-conflict-free)

    __shared__ union {
        struct {
            alignas(16) int8_t wq[BM][LD_Q];    // 10,240 B
            alignas(16) int8_t xq[BN][LD_Q];    //  5,120 B
            float dw[BM][2];                    //  1,024 B
            float dx[BN][2];                    //    512 B
        } st;
        float ep[32][LD_EP];                    // 16,896 B (exact union match!)
    } smem;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;   // 0..3 -> 32 rows/warp
    const int wn = warp & 1;    // 0..1 -> 32 tokens/warp
    const int g = lane >> 2;    // 0..7
    const int tig = lane & 3;   // 0..3

    const int n0 = (int) blockIdx.x * BN;
    if (n0 >= T) return;

    const int nb32 = (int) (K >> 5);
    const size_t rbytes = (size_t) nb32 * 34u;
    const int sub = tid & 7;      // 0..7 -> 8 threads per row (2 blocks x 4 chunks of 8B)
    const int rstep = tid >> 3;   // 0..31
    const int sb_idx = sub >> 2;  // 0 or 1
    const int c8 = (sub & 3) * 8;

    // Precompute ldmatrix per-lane shared offsets for this warp (constant across K loop!)
    const int a_row_off = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int a_col_off = (lane >> 4) * 16;
    const int b_row_off = ((lane >> 4) & 1) * 8 + (lane & 7);
    const int b_col_off = ((lane >> 3) & 1) * 16;

    for (int m0 = (int) blockIdx.y * BM; m0 < N; m0 += (int) gridDim.y * BM) {
        float acc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mi][nt][0] = 0.0f; acc[mi][nt][1] = 0.0f;
                acc[mi][nt][2] = 0.0f; acc[mi][nt][3] = 0.0f;
            }

        for (int kb = 0; kb < nb32; kb += 2) {
            // 1. Coalesced load of 128 rows x 2 Q8_0 blocks (68 contiguous bytes/row!)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = i * 32 + rstep;
                const int gr = m0 + r;
                if (gr < N) {
                    const uint8_t* blk = weights + (size_t) gr * rbytes + (size_t) (kb + sb_idx) * 34u;
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk + 2 + c8);
                    const uint32_t u0 = (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
                    const uint32_t u1 = (uint32_t) __ldg(p16 + 2) | ((uint32_t) __ldg(p16 + 3) << 16);
                    *reinterpret_cast<uint2*>(&smem.st.wq[r][sb_idx * 32 + c8]) = make_uint2(u0, u1);
                    if ((sub & 3) == 0) {
                        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
                        smem.st.dw[r][sb_idx] = __half2float(__ushort_as_half(dh));
                    }
                } else {
                    *reinterpret_cast<uint2*>(&smem.st.wq[r][sb_idx * 32 + c8]) = make_uint2(0u, 0u);
                    if ((sub & 3) == 0) smem.st.dw[r][sb_idx] = 0.0f;
                }
            }
            // 2. Coalesced load of 64 tokens x 2 Q8_1 blocks (72 contiguous bytes/token!)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int tl = i * 32 + rstep;
                const int gt = n0 + tl;
                if (gt < T) {
                    const Q81Block& xb = xq[(size_t) gt * (size_t) nb32 + (size_t) (kb + sb_idx)];
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(xb.qs + c8);
                    *reinterpret_cast<uint2*>(&smem.st.xq[tl][sb_idx * 32 + c8]) = make_uint2(__ldg(q32), __ldg(q32 + 1));
                    if ((sub & 3) == 0) smem.st.dx[tl][sb_idx] = __low2float(xb.ds);
                } else {
                    *reinterpret_cast<uint2*>(&smem.st.xq[tl][sb_idx * 32 + c8]) = make_uint2(0u, 0u);
                    if ((sub & 3) == 0) smem.st.dx[tl][sb_idx] = 0.0f;
                }
            }
            __syncthreads();

            // 3. Tensor Core compute for both 32-element blocks b = 0, 1
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                uint32_t a0[4], a1[4], b0[4], b1[4];
                const int col_b = b * 32;
                ldsm4_q8pf(a0[0], a0[1], a0[2], a0[3], &smem.st.wq[wm * 32 + a_row_off][col_b + a_col_off]);
                ldsm4_q8pf(a1[0], a1[1], a1[2], a1[3], &smem.st.wq[wm * 32 + 16 + a_row_off][col_b + a_col_off]);
                ldsm4_q8pf(b0[0], b0[1], b0[2], b0[3], &smem.st.xq[wn * 32 + b_row_off][col_b + b_col_off]);
                ldsm4_q8pf(b1[0], b1[1], b1[2], b1[3], &smem.st.xq[wn * 32 + 16 + b_row_off][col_b + b_col_off]);

                const float dw0a = smem.st.dw[wm * 32 + g][b];
                const float dw0b = smem.st.dw[wm * 32 + g + 8][b];
                const float dw1a = smem.st.dw[wm * 32 + 16 + g][b];
                const float dw1b = smem.st.dw[wm * 32 + 24 + g][b];

                const uint32_t bv[4][2] = {{b0[0], b0[1]}, {b0[2], b0[3]}, {b1[0], b1[1]}, {b1[2], b1[3]}};
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int ta = wn * 32 + nt * 8 + 2 * tig;
                    const float dxa = smem.st.dx[ta][b];
                    const float dxb = smem.st.dx[ta + 1][b];
                    int32_t d[4];
                    mma_s8_m16n8k32_magic(d, a0[0], a0[1], a0[2], a0[3], bv[nt][0], bv[nt][1]);
                    acc[0][nt][0] = fmaf(dw0a * dxa, magic_dotf(d[0]), acc[0][nt][0]);
                    acc[0][nt][1] = fmaf(dw0a * dxb, magic_dotf(d[1]), acc[0][nt][1]);
                    acc[0][nt][2] = fmaf(dw0b * dxa, magic_dotf(d[2]), acc[0][nt][2]);
                    acc[0][nt][3] = fmaf(dw0b * dxb, magic_dotf(d[3]), acc[0][nt][3]);

                    mma_s8_m16n8k32_magic(d, a1[0], a1[1], a1[2], a1[3], bv[nt][0], bv[nt][1]);
                    acc[1][nt][0] = fmaf(dw1a * dxa, magic_dotf(d[0]), acc[1][nt][0]);
                    acc[1][nt][1] = fmaf(dw1a * dxb, magic_dotf(d[1]), acc[1][nt][1]);
                    acc[1][nt][2] = fmaf(dw1b * dxa, magic_dotf(d[2]), acc[1][nt][2]);
                    acc[1][nt][3] = fmaf(dw1b * dxb, magic_dotf(d[3]), acc[1][nt][3]);
                }
            }
            __syncthreads();
        }

        // 4. 100% Coalesced 2-pass SMEM epilogue (32 tokens x 128 rows per pass -> float4 stores along row axis!)
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            if (wn == pass) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int r_a = wm * 32 + mi * 16 + g;
                    const int r_b = r_a + 8;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int t_a = nt * 8 + 2 * tig;
                        smem.ep[t_a][r_a]     = acc[mi][nt][0];
                        smem.ep[t_a + 1][r_a] = acc[mi][nt][1];
                        smem.ep[t_a][r_b]     = acc[mi][nt][2];
                        smem.ep[t_a + 1][r_b] = acc[mi][nt][3];
                    }
                }
            }
            __syncthreads();
            const int t_base = n0 + pass * 32;
            const bool aligned4 = (((m0 & 3) == 0) && ((ldy & 3) == 0));
            for (int idx = tid; idx < 32 * 32; idx += 256) {
                const int tl = idx >> 5;       // 0..31
                const int r4 = (idx & 31) * 4; // 0, 4, ..., 124
                const int gt = t_base + tl;
                const int gr = m0 + r4;
                if (gt < T && gr < N) {
                    if (aligned4 && gr + 3 < N) {
                        float4 v = *reinterpret_cast<const float4*>(&smem.ep[tl][r4]);
                        float* dp = y + (size_t) gt * (size_t) ldy + (size_t) gr;
                        if (beta != 0.0f) {
                            const float4 prev = *reinterpret_cast<const float4*>(dp);
                            v.x = fmaf(beta, prev.x, v.x);
                            v.y = fmaf(beta, prev.y, v.y);
                            v.z = fmaf(beta, prev.z, v.z);
                            v.w = fmaf(beta, prev.w, v.w);
                        }
                        *reinterpret_cast<float4*>(dp) = v;
                    } else {
                        for (int j = 0; j < 4 && gr + j < N; ++j) {
                            const float v = smem.ep[tl][r4 + j];
                            float* dp = y + (size_t) gt * (size_t) ldy + (size_t) (gr + j);
                            *dp = (beta == 0.0f) ? v : fmaf(beta, *dp, v);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
#endif  // __CUDA_ARCH__ < 800
}
#endif  // !__HIPCC__

#endif  // STRATA_RTX30_CUDA
// ---- Prompt Prefill Kernel: 8 warps (256 threads) = 64 output rows x BN tokens per CTA ----
// Grid: (ceil(T / BN), min(65535, ceil(N / 64))). Token axis T sits on gridDim.x (2^31 - 1 limit).
template <int GTYPE, int BNW = 64>
__global__ void __launch_bounds__(256) dense_i8_tc_prefill_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if STRATA_DENSE_I8_SM80
    constexpr int BM = 64;
    constexpr int BN = BNW;
    constexpr int NTILES_W = BN / 16;  // BN/2 tokens per warp -> (BN/2)/8 m-n tiles
    constexpr int kXsMul = (GTYPE == kTypeQ2_K) ? 2 : 1;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3
    const int wn = warp & 1;     // 0..1
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n0 = (int) blockIdx.x * BN;
    if (n0 >= T) return;

    const int nb32 = (int) (K >> 5);
    const size_t rbytes = row_bytes_of(GTYPE, (int) K);

    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ float s_dx[BN * 8];
    __shared__ float s_xs[BN * 8 * kXsMul];
    __shared__ alignas(16) uint32_t s_grid[grid_u32_of<GTYPE>()];
    stage_type_grid<GTYPE>(s_grid, tid, 256);

    const int tok_base = wn * (BN / 2);
    const int8_t* my_xq = s_xq + tok_base * 256;
    const float* my_dx = s_dx + tok_base * 8;
    const float* my_xs = s_xs + tok_base * 8 * kXsMul;

    for (int m0 = (int) blockIdx.y * BM; m0 < N; m0 += (int) gridDim.y * BM) {
        const int r0 = m0 + wm * 16 + g;
        const int r1 = r0 + 8;
        const bool v0 = r0 < N;
        const bool v1 = r1 < N;

        const uint8_t* w0 = weights + (size_t) (v0 ? r0 : 0) * rbytes;
        const uint8_t* w1 = weights + (size_t) (v1 ? r1 : 0) * rbytes;

        float acc[NTILES_W][4];
#pragma unroll
        for (int nt = 0; nt < NTILES_W; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
            const int nb_here = min(8, nb32 - k_blk0);
            // 256 threads load 64*8 = 512 Q81Blocks (2 blocks per thread) cooperatively.
            for (int idx = tid; idx < BN * 8; idx += 256) {
                const int t_loc = idx >> 3;
                const int b = idx & 7;
                const int t_glob = n0 + t_loc;
                if (t_glob < T && b < nb_here) {
                    const Q81Block& blk = xq[(size_t) t_glob * nb32 + k_blk0 + b];
                    const float dx = __low2float(blk.ds);
                    s_dx[idx] = dx;
                    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    const uint32_t w0u = src32[0], w1u = src32[1], w2u = src32[2], w3u = src32[3];
                    const uint32_t w4u = src32[4], w5u = src32[5], w6u = src32[6], w7u = src32[7];
                    if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeQ2_K) {
                        int qsum0 = __dp4a(0x01010101, (int) w0u, 0);
                        qsum0 = __dp4a(0x01010101, (int) w1u, qsum0);
                        qsum0 = __dp4a(0x01010101, (int) w2u, qsum0);
                        qsum0 = __dp4a(0x01010101, (int) w3u, qsum0);
                        int qsum1 = __dp4a(0x01010101, (int) w4u, 0);
                        qsum1 = __dp4a(0x01010101, (int) w5u, qsum1);
                        qsum1 = __dp4a(0x01010101, (int) w6u, qsum1);
                        qsum1 = __dp4a(0x01010101, (int) w7u, qsum1);
                        if constexpr (GTYPE == kTypeQ2_K) {
                            s_xs[idx * 2 + 0] = dx * (float) qsum0;
                            s_xs[idx * 2 + 1] = dx * (float) qsum1;
                        } else {
                            s_xs[idx] = dx * (float) (qsum0 + qsum1);
                        }
                    }
                    uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                    dst4[0] = make_uint4(w0u, w1u, w2u, w3u);
                    dst4[1] = make_uint4(w4u, w5u, w6u, w7u);
                } else {
                    s_dx[idx] = 0.0f;
                    if constexpr (GTYPE == kTypeQ2_K) {
                        s_xs[idx * 2 + 0] = 0.0f;
                        s_xs[idx * 2 + 1] = 0.0f;
                    } else if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                        s_xs[idx] = 0.0f;
                    }
                    uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                    dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                    dst4[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if ((m0 + wm * 16 < N) && (n0 + tok_base < T)) {
                eval_kchunk_tc<GTYPE, NTILES_W>(w0, w1, v0, v1, nb_here, k_blk0, my_xq, my_dx, my_xs, g, tig, acc, s_grid);
            }
            __syncthreads();
        }

        auto store = [&](int row, int tok, float val) {
            if (tok < T) {
                float* dst = y + (size_t) tok * (size_t) ldy + (size_t) row;
                *dst = (beta == 0.0f) ? val : fmaf(beta, *dst, val);
            }
        };
        if (v0) {
#pragma unroll
            for (int nt = 0; nt < NTILES_W; ++nt) {
                const int t0 = n0 + tok_base + nt * 8 + 2 * tig;
                store(r0, t0, acc[nt][0]);
                store(r0, t0 + 1, acc[nt][1]);
            }
        }
        if (v1) {
#pragma unroll
            for (int nt = 0; nt < NTILES_W; ++nt) {
                const int t0 = n0 + tok_base + nt * 8 + 2 * tig;
                store(r1, t0, acc[nt][2]);
                store(r1, t0 + 1, acc[nt][3]);
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}


