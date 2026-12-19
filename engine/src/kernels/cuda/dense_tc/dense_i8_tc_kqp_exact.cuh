// dense_tc: CUDA sm_80+ KQP-exact single-weight-pass Q6_K/Q8_0 LM-head kernels

#pragma once

#if !defined(__HIPCC__)
// ---- CUDA sm_80+ 0.000000-ULP Exact Single-Weight-Pass Q6_K LM Head Kernel (K=2048, T=1..128) ----
// Exact bit-for-bit match to native_q6_k_mmvq (Q6KTraits):
//   - i2f_small (full-rate FMA pipe) + sub32_bytes (2 ops vs 8) eliminates quarter-rate I2F stalls.
//   - T<=16: stages all 16 rows x 1,680 B via 128-bit cp.async.cg.
//   - T=17..128: streams 2 superblocks (w, w+4) per step in sw[ROWS][2][224] + 0-bank-conflict permuted
//     s_xq[BN][2][64] + s_dx[BN][2][8] (41 KiB static SMEM @ BM=16 BN=64, 1 HBM weight read for T<=64!).
__device__ __forceinline__ float q6k_i2f_small(int p) {
    return __int_as_float(p + 0x4B400000) - 12582912.0f;
}
__device__ __forceinline__ int q6k_sub32_bytes(int x) {
    return (x + 0x60606060) ^ 0x80808080;
}

template <int RW, int TW, int RPW, int NT>
__global__ void __launch_bounds__(RW * TW * 32, (RW * TW <= 8 && RPW * NT <= 16) ? 3 : (RW * TW <= 8 ? 2 : 1)) dense_i8_tc_q6k_exact_k2048_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = RW * TW * 32;
    constexpr int ROWS = RW * RPW;
    constexpr size_t kRowBytes = 8u * 210u;   // 1,680 B
    constexpr int kSlabBytes = 1696;          // 106 x 16 B covers any 2-byte aligned 1,680 B row

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int iqs = tid & 31;
    const int rw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);
    const int tok_base = (int) blockIdx.y * (TW * NT) + tw * NT;

    const int m0 = (int) blockIdx.x * ROWS;

    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * kRowBytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[ROWS][kSlabBytes];

    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + ROWS >= n_out);
    for (int idx = tid; idx < ROWS * 106; idx += kThreads) {
        const int sr = idx / 106;
        const int seg = idx - sr * 106;
        const int gr = m0 + sr;
        const bool ok = gr < n_out;
        const uintptr_t raw = w_lo + (size_t) (ok ? gr : 0) * kRowBytes;
        const uintptr_t base16 = raw & ~uintptr_t(15);
        const uintptr_t addr = base16 + (size_t) seg * 16u;
        const bool full16 = ok && (addr >= w_lo) && (addr + 16u <= w_hi);
        const uintptr_t src = full16 ? addr : safe16;
        const int z = full16 ? 16 : 0;
        const unsigned sm = (unsigned) __cvta_generic_to_shared(&sw[sr][seg * 16]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    if (__builtin_expect(tile_has_edge, 0)) {
        for (int idx = tid; idx < ROWS * 106; idx += kThreads) {
            const int sr = idx / 106;
            const int seg = idx - sr * 106;
            const int gr = m0 + sr;
            if (gr < n_out) {
                const uintptr_t raw = w_lo + (size_t) gr * kRowBytes;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) seg * 16u;
                if ((addr < w_lo) || (addr + 16u > w_hi)) {
                    const uintptr_t lo = addr > raw ? addr : raw;
                    const uintptr_t hi = (addr + 16u) < (raw + kRowBytes) ? (addr + 16u) : (raw + kRowBytes);
                    for (uintptr_t p = lo; p < hi; ++p) {
                        sw[sr][(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tok_base >= T) return;

    const int wr_base = rw * RPW;
    const uint8_t* row_p[RPW];
    bool row_ok[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int sr = wr_base + r;
        const int gr = m0 + sr;
        row_ok[r] = gr < n_out;
        const int off = (int) ((w_lo + (size_t) (row_ok[r] ? gr : 0) * kRowBytes) & 15u);
        row_p[r] = &sw[sr][off];
    }

    const int n = iqs >> 4;
    const int rem = iqs & 15;
    const int qhalf = rem >> 3;
    const int w8 = iqs & 7;
    const int b0 = 4 * n + qhalf;
    const int b1 = b0 + 2;
    const int scale_off = 8 * n + (rem >> 2);
    const int vh_shift = 2 * qhalf;
    const int qh_word = 8 * n + w8;

    float acc[RPW][NT];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) acc[r][lt] = 0.0f;
    }

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const int kb0 = w;
        const int kb1 = w + 4;
        int w0a[RPW], w1a[RPW], w0b[RPW], w1b[RPW];
        float d0[RPW], d1[RPW];
        int sc0a[RPW], sc1a[RPW], sc0b[RPW], sc1b[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (row_ok[r]) {
                const uint8_t* blk0 = row_p[r] + kb0 * 210;
                const uint8_t* blk1 = row_p[r] + kb1 * 210;
                d0[r] = smem_ld_fp16_b2(blk0 + 208);
                d1[r] = smem_ld_fp16_b2(blk1 + 208);
                const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192 + scale_off);
                const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192 + scale_off);
                sc0a[r] = (int) sc0_p[0];
                sc1a[r] = (int) sc0_p[4];
                sc0b[r] = (int) sc1_p[0];
                sc1b[r] = (int) sc1_p[4];
                const uint32_t vl0 = smem_ld32_b2(blk0 + 4 * iqs);
                const uint32_t vh0 = smem_ld32_b2(blk0 + 128 + 4 * qh_word) >> vh_shift;
                w0a[r] = q6k_sub32_bytes((int) ((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)));
                w1a[r] = q6k_sub32_bytes((int) (((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)));
                const uint32_t vl1 = smem_ld32_b2(blk1 + 4 * iqs);
                const uint32_t vh1 = smem_ld32_b2(blk1 + 128 + 4 * qh_word) >> vh_shift;
                w0b[r] = q6k_sub32_bytes((int) ((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)));
                w1b[r] = q6k_sub32_bytes((int) (((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)));
            } else {
                d0[r] = 0.0f; d1[r] = 0.0f;
                sc0a[r] = 0; sc1a[r] = 0; sc0b[r] = 0; sc1b[r] = 0;
                w0a[r] = 0; w1a[r] = 0; w0b[r] = 0; w1b[r] = 0;
            }
        }

        const int xa0 = kb0 * 8 + b0;
        const int xa1 = kb0 * 8 + b1;
        const int xb0 = kb1 * 8 + b0;
        const int xb1 = kb1 * 8 + b1;
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) {
            const int t = tok_base + lt;
            if (t < T) {
                const Q81Block* xt = xq + (size_t) t * 64u;
                const int x0a = __ldg(reinterpret_cast<const int*>(xt[xa0].qs) + w8);
                const int x1a = __ldg(reinterpret_cast<const int*>(xt[xa1].qs) + w8);
                const float dx0a = __low2float(__ldg(&xt[xa0].ds));
                const float dx1a = __low2float(__ldg(&xt[xa1].ds));
                const int x0b = __ldg(reinterpret_cast<const int*>(xt[xb0].qs) + w8);
                const int x1b = __ldg(reinterpret_cast<const int*>(xt[xb1].qs) + w8);
                const float dx0b = __low2float(__ldg(&xt[xb0].ds));
                const float dx1b = __low2float(__ldg(&xt[xb1].ds));
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    float s0 = 0.0f;
                    s0 += dx0a * q6k_i2f_small(__dp4a(w0a[r], x0a, 0) * sc0a[r]);
                    s0 += dx1a * q6k_i2f_small(__dp4a(w1a[r], x1a, 0) * sc1a[r]);
                    float s1 = 0.0f;
                    s1 += dx0b * q6k_i2f_small(__dp4a(w0b[r], x0b, 0) * sc0b[r]);
                    s1 += dx1b * q6k_i2f_small(__dp4a(w1b[r], x1b, 0) * sc1b[r]);
                    float sw_v = 0.0f;
                    sw_v += d0[r] * s0;
                    sw_v += d1[r] * s1;
                    acc[r][lt] = (w == 0) ? sw_v : __fadd_rn(acc[r][lt], sw_v);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (row_ok[r]) {
            const int gr = m0 + wr_base + r;
#pragma unroll
            for (int lt = 0; lt < NT; ++lt) {
                const int t = tok_base + lt;
                if (t < T) {
                    float v = acc[r][lt];
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (iqs == 0) y[(size_t) t * (size_t) n_out + (size_t) gr] = v;
                }
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_out; (void) T;
#endif
}

// High-throughput 0.000000-ULP exact Q6_K K=2048 kernel for T=33..128 (e.g. LM head 248,320 x 2,048):
//   - 512 threads = 16 warps (RW=4 row-pairs x TW=4 token-quarters of 16 tokens) -> 8 rows/CTA, BN=64 in 1 weight pass!
//   - acc[2][16] = 32 floats with compile-time #pragma unroll NT=16 -> 0 bytes local stack spill!
//   - Stages 2 super-blocks (kb0=w, kb1=w+4) of 8 rows (3.5 KiB) via cp.async.cg overlapped with 64-tok xq staging
//     into 0-bank-conflict SMEM sx_q[64][16][8] + sx_d[64][16] (34.8 KiB -> 38.4 KiB total < 48 KiB static SMEM).
//   - Exact same per-lane s0/s1/sw_v/__fadd_rn/xor-reduction arithmetic as native_q6_k_mmvq (0.000000 ULP!).
__global__ void __launch_bounds__(512, 1) dense_i8_tc_q6k_exact_k2048_wide_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = 512;
    constexpr int ROWS = 8;
    constexpr int RPW = 2;
    constexpr int NT = 16;
    constexpr int BN = 64;
    constexpr size_t kRowBytes = 8u * 210u;

    const int blk_t0 = (int) blockIdx.y * BN;
    if (blk_t0 >= T) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..15
    const int iqs = tid & 31;    // 0..31
    const int rw = warp >> 2;    // 0..3 (each handles 2 rows -> 8 rows/CTA)
    const int tw = warp & 3;     // 0..3 (each handles 16 tokens -> 64 tokens/CTA)
    const int m0 = (int) blockIdx.x * ROWS;
    const int tok_base = blk_t0 + tw * NT;

    // Static SMEM = 3,584 + 32,768 + 2,048 = 38,400 B (37.5 KiB < 48 KiB).
    __shared__ alignas(16) uint8_t sw[ROWS][2][224];
    __shared__ alignas(16) int sx_q[BN][16][8];
    __shared__ alignas(16) __half sx_d[BN][16];

    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * kRowBytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    const int wr_base = rw * RPW;
    bool row_ok[RPW];
    int row_gr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        row_gr[r] = m0 + wr_base + r;
        row_ok[r] = row_gr[r] < n_out;
    }

    const int n = iqs >> 4;
    const int rem = iqs & 15;
    const int qhalf = rem >> 3;
    const int w8 = iqs & 7;
    // Swizzled slot = (b & 1) | (((b >> 2) & 1) << 1) | (((b >> 1) & 1) << 2) | (b & 8):
    // maps b0={0,1,4,5} -> slots {0,1,2,3} and b1={2,3,6,7} -> slots {4,5,6,7} -> 0-way SMEM bank conflicts!
    const int s0a = 2 * n + qhalf;       // 0..3 (for kb0 b0)
    const int s1a = s0a + 4;             // 4..7 (for kb0 b1)
    const int s0b = s0a + 8;             // 8..11 (for kb1 b0)
    const int s1b = s1a + 8;             // 12..15 (for kb1 b1)
    const int scale_off = 8 * n + (rem >> 2);
    const int vh_shift = 2 * qhalf;
    const int qh_word = 8 * n + w8;

    float acc[RPW][NT];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) acc[r][lt] = 0.0f;
    }

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const int kb0 = w;
        const int kb1 = w + 4;

        // 1. Async-stage kb0 and kb1 for all 8 rows (8 * 2 * 14 = 224 16B segments < 512 threads -> 1 seg/thread!).
        if (tid < ROWS * 2 * 14) {
            const int sr = tid / 28;
            const int rem28 = tid - sr * 28;
            const int which = rem28 / 14;
            const int seg = rem28 - which * 14;
            const int gr = m0 + sr;
            const bool ok = gr < n_out;
            const int kb = which == 0 ? kb0 : kb1;
            const uintptr_t raw = w_lo + (size_t) (ok ? gr : 0) * kRowBytes + (size_t) kb * 210u;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) seg * 16u;
            const bool full16 = ok && (addr >= w_lo) && (addr + 16u <= w_hi);
            const uintptr_t src = full16 ? addr : safe16;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&sw[sr][which][seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(full16 ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        // 2. Stage 64 tokens x 16 Q8_1 blocks (1,024 blocks = 2 blocks/thread) overlapped with sw cp.async.cg!
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * kThreads + tid;
            const int lt = idx >> 4;     // 0..63
            const int b = idx & 15;      // 0..15 (0..7 -> kb0, 8..15 -> kb1)
            const int slot = (b & 1) | (((b >> 2) & 1) << 1) | (((b >> 1) & 1) << 2) | (b & 8);
            const int t_glob = blk_t0 + lt;
            if (t_glob < T) {
                const int xb = ((b < 8) ? (kb0 * 8 + b) : (kb1 * 8 + (b - 8)));
                const Q81Block& blk = xq[(size_t) t_glob * 64u + (size_t) xb];
                sx_d[lt][slot] = __low2half(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][0]) = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][4]) = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[lt][slot] = __ushort_as_half(0u);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        asm volatile("cp.async.wait_group 0;" ::: "memory");
        // Rare unaligned head/tail edge repair (first or last row of tensor only).
        if (__builtin_expect((m0 == 0 && (w_lo & 15u) != 0u) || (m0 + ROWS >= n_out && (w_hi & 15u) != 0u), 0)) {
            if (tid < ROWS * 2 * 14) {
                const int sr = tid / 28;
                const int rem28 = tid - sr * 28;
                const int which = rem28 / 14;
                const int seg = rem28 - which * 14;
                const int gr = m0 + sr;
                if (gr < n_out) {
                    const int kb = which == 0 ? kb0 : kb1;
                    const uintptr_t raw = w_lo + (size_t) gr * kRowBytes + (size_t) kb * 210u;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + (size_t) seg * 16u;
                    if ((addr < w_lo) || (addr + 16u > w_hi)) {
                        const uintptr_t lo = addr > raw ? addr : raw;
                        const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                        for (uintptr_t p = lo; p < hi; ++p) {
                            sw[sr][which][(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (tok_base < T) {
            int w0a[RPW], w1a[RPW], w0b[RPW], w1b[RPW];
            float d0[RPW], d1[RPW];
            int sc0a[RPW], sc1a[RPW], sc0b[RPW], sc1b[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (row_ok[r]) {
                    const int sr = wr_base + r;
                    const int off0 = (int) ((w_lo + (size_t) row_gr[r] * kRowBytes + (size_t) kb0 * 210u) & 15u);
                    const int off1 = (int) ((w_lo + (size_t) row_gr[r] * kRowBytes + (size_t) kb1 * 210u) & 15u);
                    const uint8_t* blk0 = &sw[sr][0][off0];
                    const uint8_t* blk1 = &sw[sr][1][off1];
                    d0[r] = smem_ld_fp16_b2(blk0 + 208);
                    d1[r] = smem_ld_fp16_b2(blk1 + 208);
                    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192 + scale_off);
                    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192 + scale_off);
                    sc0a[r] = (int) sc0_p[0];
                    sc1a[r] = (int) sc0_p[4];
                    sc0b[r] = (int) sc1_p[0];
                    sc1b[r] = (int) sc1_p[4];
                    const uint32_t vl0 = smem_ld32_b2(blk0 + 4 * iqs);
                    const uint32_t vh0 = smem_ld32_b2(blk0 + 128 + 4 * qh_word) >> vh_shift;
                    w0a[r] = q6k_sub32_bytes((int) ((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)));
                    w1a[r] = q6k_sub32_bytes((int) (((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)));
                    const uint32_t vl1 = smem_ld32_b2(blk1 + 4 * iqs);
                    const uint32_t vh1 = smem_ld32_b2(blk1 + 128 + 4 * qh_word) >> vh_shift;
                    w0b[r] = q6k_sub32_bytes((int) ((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)));
                    w1b[r] = q6k_sub32_bytes((int) (((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)));
                } else {
                    d0[r] = 0.0f; d1[r] = 0.0f;
                    sc0a[r] = 0; sc1a[r] = 0; sc0b[r] = 0; sc1b[r] = 0;
                    w0a[r] = 0; w1a[r] = 0; w0b[r] = 0; w1b[r] = 0;
                }
            }

            const int lt_off = tw * NT;
#pragma unroll
            for (int lt = 0; lt < NT; ++lt) {
                const int s_lt = lt_off + lt;
                const int x0a = sx_q[s_lt][s0a][w8];
                const int x1a = sx_q[s_lt][s1a][w8];
                const float dx0a = __half2float(sx_d[s_lt][s0a]);
                const float dx1a = __half2float(sx_d[s_lt][s1a]);
                const int x0b = sx_q[s_lt][s0b][w8];
                const int x1b = sx_q[s_lt][s1b][w8];
                const float dx0b = __half2float(sx_d[s_lt][s0b]);
                const float dx1b = __half2float(sx_d[s_lt][s1b]);
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    float s0 = 0.0f;
                    s0 += dx0a * q6k_i2f_small(__dp4a(w0a[r], x0a, 0) * sc0a[r]);
                    s0 += dx1a * q6k_i2f_small(__dp4a(w1a[r], x1a, 0) * sc1a[r]);
                    float s1 = 0.0f;
                    s1 += dx0b * q6k_i2f_small(__dp4a(w0b[r], x0b, 0) * sc0b[r]);
                    s1 += dx1b * q6k_i2f_small(__dp4a(w1b[r], x1b, 0) * sc1b[r]);
                    float sw_v = 0.0f;
                    sw_v += d0[r] * s0;
                    sw_v += d1[r] * s1;
                    acc[r][lt] = (w == 0) ? sw_v : __fadd_rn(acc[r][lt], sw_v);
                }
            }
        }
        __syncthreads();
    }

    if (tok_base < T) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (row_ok[r]) {
                const int gr = row_gr[r];
#pragma unroll
                for (int lt = 0; lt < NT; ++lt) {
                    const int t = tok_base + lt;
                    if (t < T) {
                        float v = acc[r][lt];
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                        if (iqs == 0) y[(size_t) t * (size_t) n_out + (size_t) gr] = v;
                    }
                }
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_out; (void) T;
#endif
}

// ---- CUDA sm_80+ 0.000000-ULP High-Bandwidth Swizzled INT8 TC Q8_0 Dense Kernel (n_in % 256 == 0, T=1..128) ----
// Matches SmallTraits<Q80Block, 8> (native_q8_0_mmvq) bit-for-bit at full HBM bandwidth:
//   - TW token warp groups x 8 b8 warps (256t for TW=1 BN<=32, 512t for TW=2 BN=64 -> 1 weight pass @ T=64!).
//   - 128-bit cp.async.cg weights + 0-bank-conflict XOR-swizzled xq4 + transposed half2 dx[b8][t0].
//   - Aligned 32-bit SMEM weight loads (direct LDS.32 for odd b8, __funnelshift_r for even b8: zero smem_ld32_b2!).
//   - KMODE=1 (chunks<=4, K=512): zero sw_w overhead.
//   - KMODE=2 (chunks==8, K=2048): stages both (w, w+4) chunks at once and loops q4 outside it=0..1 so
//     sw_w is only [NTILES][4] (16 floats -> 80 floats total -> zero register spills even at 512t BN=64!).
//   - KMODE=0 (general chunks>4, e.g. K=4096): double-buffered sw[2] + xq4[1], BN<=32 (256t).
template <int TW, int NTILES, int KMODE>
__global__ void __launch_bounds__(TW * 256, (TW == 1 && NTILES <= 2) ? 2 : 1) dense_i8_tc_q8_exact_swiz_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = TW * 256;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int XBUFS = (KMODE == 2) ? 2 : 1;

    const int blk_t0 = (int) blockIdx.y * BN;
    if (blk_t0 >= T) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int b8 = warp & 7;      // 0..7
    const int tw = warp >> 3;     // 0..TW-1
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int lt_base = tw * BN_W;
    const int tok_base = blk_t0 + lt_base;

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 272u;
    const int nw_act = (chunks < 4) ? chunks : 4;

    constexpr int kRedChunk = (BN_W < 16) ? BN_W : 16;
    __shared__ union {
        struct {
            alignas(16) uint8_t sw[2][16][272];
            alignas(16) uint4 xq4[XBUFS][BN * 16];
            alignas(16) __half dx[XBUFS][8][BN];
        } k;
        struct {
            float red[8][kRedChunk][16];
            float sq4[4][kRedChunk][16];
        } r;
    } u;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 272u;
        if (tid < 256) {
            const int w_row = tid >> 4;
            const int w_seg = tid & 15;
            const bool ok = (m0 + w_row) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + w_row) : 0) * rbytes + coff + (size_t) w_seg * 16u;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][w_row][w_seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(ok ? 16 : 0) : "memory");
        } else if (tid < 272) {
            const int lr = tid - 256;
            const bool ok = (m0 + lr) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + lr) : 0) * rbytes + coff + 256u;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][lr][256]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
        if constexpr (kThreads == 256) {
            if (tid < 16) {
                const bool ok = (m0 + tid) < n_out;
                const uint8_t* src = weights + (size_t) (ok ? (m0 + tid) : 0) * rbytes + coff + 256u;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][tid][256]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(ok ? 16 : 0) : "memory");
            }
        }
    };

    auto stage_x = [&](int chunk, int xslot) {
        const int kb0 = chunk << 3;
        for (int idx = tid; idx < BN * 8; idx += kThreads) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            const int bs = b ^ (tk & 7);
            const int t_glob = blk_t0 + tk;
            if (t_glob < T) {
                const Q81Block& blk = xq[(size_t) t_glob * (size_t) nb32 + (size_t) (kb0 + b)];
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                u.k.dx[xslot][b][tk] = __low2half(blk.ds);
                u.k.xq4[xslot][tk * 16 + bs] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                u.k.xq4[xslot][tk * 16 + 8 + bs] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.k.dx[xslot][b][tk] = __ushort_as_half(0u);
                u.k.xq4[xslot][tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                u.k.xq4[xslot][tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto load_a_q4 = [&](const uint8_t* blk0, const uint8_t* blk1, int q4, uint32_t& a0, uint32_t& a1) {
        a0 = 0u;
        a1 = 0u;
        if (tig < 2) {
            const int widx = q4 * 2 + tig;
            if (b8 & 1) {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 + 2);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 + 2);
                a0 = v0 ? p0[widx] : 0u;
                a1 = v1 ? p1[widx] : 0u;
            } else {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                a0 = v0 ? __funnelshift_r(p0[widx], p0[widx + 1], 16) : 0u;
                a1 = v1 ? __funnelshift_r(p1[widx], p1[widx + 1], 16) : 0u;
            }
        }
    };

    float acc[4][NTILES][4];
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[q4][nt][0] = 0.f; acc[q4][nt][1] = 0.f; acc[q4][nt][2] = 0.f; acc[q4][nt][3] = 0.f;
        }

    const int bs = b8 ^ g;

    if constexpr (KMODE == 1) {
        // chunks <= 4 (e.g. K=512): each w has 1 chunk -> zero sw_w array!
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        for (int w = 0; w < nw_act; ++w) {
            const int cur = w & 1;
            stage_x(w, 0);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (w + 1 < nw_act) {
                stage_w(w + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            if (tok_base < T) {
                const uint8_t* blk0 = u.k.sw[cur][g] + b8 * 34;
                const uint8_t* blk1 = u.k.sw[cur][g + 8] + b8 * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    uint32_t a0, a1;
                    load_a_q4(blk0, blk1, q4, a0, a1);
                    const int q4_hi = (q4 >> 1) * 8;
                    const int q4_lo = (q4 & 1) * 2 + tig;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = lt_base + nt * 8 + g;
                        const uint32_t bv = (tig < 2) ? s_xq32[(tg * 16 + q4_hi + bs) * 4 + q4_lo] : 0u;
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, bv);
                        const int t0 = lt_base + nt * 8 + 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                        const float v00 = (dw0 * dx01.x) * (float) d[0];
                        const float v01 = (dw0 * dx01.y) * (float) d[1];
                        const float v10 = (dw1 * dx01.x) * (float) d[2];
                        const float v11 = (dw1 * dx01.y) * (float) d[3];
                        acc[q4][nt][0] = (w == 0) ? v00 : __fadd_rn(acc[q4][nt][0], v00);
                        acc[q4][nt][1] = (w == 0) ? v01 : __fadd_rn(acc[q4][nt][1], v01);
                        acc[q4][nt][2] = (w == 0) ? v10 : __fadd_rn(acc[q4][nt][2], v10);
                        acc[q4][nt][3] = (w == 0) ? v11 : __fadd_rn(acc[q4][nt][3], v11);
                    }
                }
            }
            __syncthreads();
        }
    } else if constexpr (KMODE == 2) {
        // chunks == 8 (K=2048): stage both (w, w+4) at once, loop q4 outside it=0..1 -> sw_w is scalar!
#pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            stage_w(w, 0);
            stage_w(w + 4, 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            stage_x(w, 0);
            stage_x(w + 4, 1);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            if (tok_base < T) {
                const uint8_t* blk0_a = u.k.sw[0][g] + b8 * 34;
                const uint8_t* blk1_a = u.k.sw[0][g + 8] + b8 * 34;
                const uint8_t* blk0_b = u.k.sw[1][g] + b8 * 34;
                const uint8_t* blk1_b = u.k.sw[1][g + 8] + b8 * 34;
                const float dw0_a = v0 ? smem_ld_fp16_b2(blk0_a) : 0.0f;
                const float dw1_a = v1 ? smem_ld_fp16_b2(blk1_a) : 0.0f;
                const float dw0_b = v0 ? smem_ld_fp16_b2(blk0_b) : 0.0f;
                const float dw1_b = v1 ? smem_ld_fp16_b2(blk1_b) : 0.0f;
                const uint32_t* const s_xq32_a = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
                const uint32_t* const s_xq32_b = reinterpret_cast<const uint32_t*>(u.k.xq4[1]);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const int q4_hi = (q4 >> 1) * 8;
                    const int q4_lo = (q4 & 1) * 2 + tig;
                    uint32_t a0_a, a1_a, a0_b, a1_b;
                    load_a_q4(blk0_a, blk1_a, q4, a0_a, a1_a);
                    load_a_q4(blk0_b, blk1_b, q4, a0_b, a1_b);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = lt_base + nt * 8 + g;
                        const int xoff = (tg * 16 + q4_hi + bs) * 4 + q4_lo;
                        const int t0 = lt_base + nt * 8 + 2 * tig;
                        const uint32_t bv_a = (tig < 2) ? s_xq32_a[xoff] : 0u;
                        const uint32_t bv_b = (tig < 2) ? s_xq32_b[xoff] : 0u;
                        int32_t da[4] = {0, 0, 0, 0};
                        int32_t db[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(da, a0_a, a1_a, bv_a);
                        mma_s8_m16n8k16(db, a0_b, a1_b, bv_b);
                        const float2 dxa = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                        const float2 dxb = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[1][b8][t0]));
                        float sw0 = 0.0f, sw1 = 0.0f, sw2 = 0.0f, sw3 = 0.0f;
                        sw0 += (dw0_a * dxa.x) * (float) da[0];
                        sw1 += (dw0_a * dxa.y) * (float) da[1];
                        sw2 += (dw1_a * dxa.x) * (float) da[2];
                        sw3 += (dw1_a * dxa.y) * (float) da[3];
                        sw0 += (dw0_b * dxb.x) * (float) db[0];
                        sw1 += (dw0_b * dxb.y) * (float) db[1];
                        sw2 += (dw1_b * dxb.x) * (float) db[2];
                        sw3 += (dw1_b * dxb.y) * (float) db[3];
                        acc[q4][nt][0] = (w == 0) ? sw0 : __fadd_rn(acc[q4][nt][0], sw0);
                        acc[q4][nt][1] = (w == 0) ? sw1 : __fadd_rn(acc[q4][nt][1], sw1);
                        acc[q4][nt][2] = (w == 0) ? sw2 : __fadd_rn(acc[q4][nt][2], sw2);
                        acc[q4][nt][3] = (w == 0) ? sw3 : __fadd_rn(acc[q4][nt][3], sw3);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        // General chunks > 4 (e.g. K=4096): double-buffered sw[2] + xq4[1], TW=1 (256t).
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        int slot = 0;
        for (int w = 0; w < nw_act; ++w) {
            float sw_w[4][NTILES][4];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    sw_w[q4][nt][0] = 0.f; sw_w[q4][nt][1] = 0.f; sw_w[q4][nt][2] = 0.f; sw_w[q4][nt][3] = 0.f;
                }
            for (int chunk = w; chunk < chunks; chunk += 4) {
                const int cur = slot;
                stage_x(chunk, 0);
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                const int next_chunk = (chunk + 4 < chunks) ? (chunk + 4) : ((w + 1 < nw_act) ? (w + 1) : -1);
                if (next_chunk >= 0) {
                    stage_w(next_chunk, cur ^ 1);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
                if (tok_base < T) {
                    const uint8_t* blk0 = u.k.sw[cur][g] + b8 * 34;
                    const uint8_t* blk1 = u.k.sw[cur][g + 8] + b8 * 34;
                    const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                    const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        uint32_t a0, a1;
                        load_a_q4(blk0, blk1, q4, a0, a1);
                        const int q4_hi = (q4 >> 1) * 8;
                        const int q4_lo = (q4 & 1) * 2 + tig;
#pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt) {
                            const int tg = lt_base + nt * 8 + g;
                            const uint32_t bv = (tig < 2) ? s_xq32[(tg * 16 + q4_hi + bs) * 4 + q4_lo] : 0u;
                            int32_t d[4] = {0, 0, 0, 0};
                            mma_s8_m16n8k16(d, a0, a1, bv);
                            const int t0 = lt_base + nt * 8 + 2 * tig;
                            const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                            sw_w[q4][nt][0] += (dw0 * dx01.x) * (float) d[0];
                            sw_w[q4][nt][1] += (dw0 * dx01.y) * (float) d[1];
                            sw_w[q4][nt][2] += (dw1 * dx01.x) * (float) d[2];
                            sw_w[q4][nt][3] += (dw1 * dx01.y) * (float) d[3];
                        }
                    }
                }
                slot ^= 1;
                __syncthreads();
            }
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        acc[q4][nt][k] = (w == 0) ? sw_w[q4][nt][k] : __fadd_rn(acc[q4][nt][k], sw_w[q4][nt][k]);
        }
    }

    // Exact xor-16,8,4 (over b8=0..7) then xor-2,1 (over q4=0..3) reduction in compact 16-tok chunks (12 KiB union!).
    constexpr int kRedTiles = kRedChunk >> 3;
#pragma unroll
    for (int tw_i = 0; tw_i < TW; ++tw_i) {
#pragma unroll
        for (int nt_base = 0; nt_base < NTILES; nt_base += kRedTiles) {
            const int g_t0 = blk_t0 + tw_i * BN_W + nt_base * 8;
            const int g_tcnt = (g_t0 < T) ? ((T - g_t0 < kRedChunk) ? (T - g_t0) : kRedChunk) : 0;
            if (g_tcnt > 0) {
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    if (tw == tw_i) {
#pragma unroll
                        for (int nti = 0; nti < kRedTiles; ++nti) {
                            const int nt = nt_base + nti;
                            const int lt0 = nti * 8 + 2 * tig;
                            const int lt1 = lt0 + 1;
                            u.r.red[b8][lt0][g] = acc[q4][nt][0];
                            u.r.red[b8][lt1][g] = acc[q4][nt][1];
                            u.r.red[b8][lt0][8 + g] = acc[q4][nt][2];
                            u.r.red[b8][lt1][8 + g] = acc[q4][nt][3];
                        }
                    }
                    __syncthreads();
                    for (int idx = tid; idx < g_tcnt * 16; idx += kThreads) {
                        const int lt = idx >> 4;
                        const int lr = idx & 15;
                        const float p0 = __fadd_rn(u.r.red[0][lt][lr], u.r.red[4][lt][lr]);
                        const float p1 = __fadd_rn(u.r.red[1][lt][lr], u.r.red[5][lt][lr]);
                        const float p2 = __fadd_rn(u.r.red[2][lt][lr], u.r.red[6][lt][lr]);
                        const float p3 = __fadd_rn(u.r.red[3][lt][lr], u.r.red[7][lt][lr]);
                        u.r.sq4[q4][lt][lr] = __fadd_rn(__fadd_rn(p0, p2), __fadd_rn(p1, p3));
                    }
                    __syncthreads();
                }
                for (int idx = tid; idx < g_tcnt * 16; idx += kThreads) {
                    const int lt = idx >> 4;
                    const int lr = idx & 15;
                    const int row = m0 + lr;
                    if (row < n_out) {
                        const float s0 = __fadd_rn(u.r.sq4[0][lt][lr], u.r.sq4[2][lt][lr]);
                        const float s1 = __fadd_rn(u.r.sq4[1][lt][lr], u.r.sq4[3][lt][lr]);
                        y[(size_t) (g_t0 + lt) * (size_t) n_out + (size_t) row] = __fadd_rn(s0, s1);
                    }
                }
                if (nt_base + kRedTiles < NTILES || tw_i + 1 < TW) __syncthreads();
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

static bool dense_i8_tc_exact_cuda_hw_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        cudaFuncAttributes fa0{}, fa1{}, fa2{}, fa3{};
        const bool ok = cudaFuncGetAttributes(&fa0, dense_i8_tc_q6k_exact_k2048_wide_kernel) == cudaSuccess &&
                        fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
                        cudaFuncGetAttributes(&fa1, dense_i8_tc_q8_exact_swiz_kernel<2, 4, 2>) == cudaSuccess &&
                        fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80 &&
                        cudaFuncGetAttributes(&fa2, dense_i8_tc_q8_exact_swiz_kernel<2, 4, 1>) == cudaSuccess &&
                        fa2.binaryVersion >= 80 && fa2.ptxVersion >= 80 &&
                        cudaFuncGetAttributes(&fa3, dense_i8_tc_q8_exact_swiz_kernel<1, 4, 0>) == cudaSuccess &&
                        fa3.binaryVersion >= 80 && fa3.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}
#endif

bool dense_i8_tc_mmvq_exact_cuda(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                 int n_in, int n_out, int T, void* stream) {
#if !defined(__HIPCC__)
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || T < 1 || T > 128 || n_out <= 0 || n_in <= 0)
        return false;
    if ((n_in % 256) != 0 || !dense_i8_tc_exact_cuda_hw_ok()) return false;
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    if (ggml_type == kTypeQ6_K && n_in == 2048) {
        if (T <= 8) {
            dense_i8_tc_q6k_exact_k2048_kernel<8, 1, 2, 8><<<dim3((unsigned) ((n_out + 15) / 16), 1u), 256, 0, s>>>(w, xq, y, n_out, T);
        } else if (T <= 16) {
            dense_i8_tc_q6k_exact_k2048_kernel<4, 2, 4, 8><<<dim3((unsigned) ((n_out + 15) / 16), 1u), 256, 0, s>>>(w, xq, y, n_out, T);
        } else if (T <= 32) {
            dense_i8_tc_q6k_exact_k2048_kernel<2, 4, 4, 8><<<dim3((unsigned) ((n_out + 7) / 8), 1u), 256, 0, s>>>(w, xq, y, n_out, T);
        } else {
            const unsigned grid_m = (unsigned) ((n_out + 7) / 8);
            const unsigned grid_t = (unsigned) ((T + 63) / 64);
            dense_i8_tc_q6k_exact_k2048_wide_kernel<<<dim3(grid_m, grid_t), 512, 0, s>>>(w, xq, y, n_out, T);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type == kTypeQ8_0 && (((uintptr_t) w & 15u) == 0)) {
        const unsigned grid_m = (unsigned) ((n_out + 15) / 16);
        const int chunks = n_in >> 8;
        if (chunks <= 4) {
            if (T <= 8)       dense_i8_tc_q8_exact_swiz_kernel<1, 1, 1><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 16) dense_i8_tc_q8_exact_swiz_kernel<1, 2, 1><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 32) dense_i8_tc_q8_exact_swiz_kernel<1, 4, 1><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (n_out >= 2048) dense_i8_tc_q8_exact_swiz_kernel<2, 4, 1><<<dim3(grid_m, (unsigned) ((T + 63) / 64)), 512, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_exact_swiz_kernel<1, 4, 1><<<dim3(grid_m, (unsigned) ((T + 31) / 32)), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (chunks == 8) {
            if (T <= 8)       dense_i8_tc_q8_exact_swiz_kernel<1, 1, 2><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 16) dense_i8_tc_q8_exact_swiz_kernel<1, 2, 2><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 32) dense_i8_tc_q8_exact_swiz_kernel<1, 4, 2><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (n_out >= 2048) dense_i8_tc_q8_exact_swiz_kernel<2, 4, 2><<<dim3(grid_m, (unsigned) ((T + 63) / 64)), 512, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_exact_swiz_kernel<1, 4, 2><<<dim3(grid_m, (unsigned) ((T + 31) / 32)), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else {
            if (T <= 8)       dense_i8_tc_q8_exact_swiz_kernel<1, 1, 0><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 16) dense_i8_tc_q8_exact_swiz_kernel<1, 2, 0><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_exact_swiz_kernel<1, 4, 0><<<dim3(grid_m, (unsigned) ((T + 31) / 32)), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
#else
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
#endif
}
