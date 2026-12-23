// dense_tc: dense_i8_tc_k256_cpasync.cuh - coalesced cp.async SMEM-staged K-256 INT8 TC kernel (Q4_K / Q5_K / IQ4_XS, BM=16, T<=16) + the W8A8 verify path of dense_i8_tc_mmvq

#pragma once

// ---- Coalesced cp.async SMEM-staged K-256 (Q4_K / Q5_K / IQ4_XS) INT8 TC Kernel (BM=16, KW=8, TW=1, T<=16) ----
// Fixes the 75% GDDR6 cache-line waste of strided ld32_b2 reads on Q4_K (144B = 9x16B), Q5_K (176B = 11x16B), and
// IQ4_XS (136B = 17x8B) — 88% of dense weights in Qwen4 GSQ-RCO-IQ3_XXS. All 8 warps stage 16 rows x 1 superblock
// via coalesced cp.async into double-buffered SMEM, then warp b (0..7) executes mma.m16n8k32 on sub-block b over
// all T <= 16 tokens in one pass (computing exact dx * sum(qs) in registers via __dp4a + warp shuffle for Q4_K/Q5_K parity).
template <int GTYPE, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_k256_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K || GTYPE == kTypeIQ4_XS, "k256 cp.async types");
    constexpr int KW = 8;
    constexpr int BN = NTILES * 8;
    constexpr int XSEG = 18;   // 288 / 16 = 18 uint4 segments per 8-block Q8_1 activation row
    constexpr int BLK_BYTES = (GTYPE == kTypeQ4_K) ? 144 : (GTYPE == kTypeQ5_K) ? 176 : 136;
    constexpr int BLK_PAD = (BLK_BYTES + 15) & ~15;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> sub-block b = warp
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;   // n_in / 256 >= 1
    const size_t rbytes = (size_t) chunks * (size_t) BLK_BYTES;

    __shared__ alignas(16) uint8_t sw[2][16][BLK_PAD];
    __shared__ union {
        alignas(16) uint8_t sx[2][BN][288];
        float red[KW * BN * 16];
    } u;

    // Precompute coalesced weight staging indices once outside the K loop (zero division per chunk).
    constexpr int WSEG = (GTYPE == kTypeIQ4_XS) ? 17 : (BLK_BYTES / 16);
    constexpr int WTOT = 16 * WSEG;
    const int w_row0 = (tid < WTOT) ? (tid / WSEG) : 0;
    const int w_seg0 = (tid < WTOT) ? (tid - w_row0 * WSEG) : 0;
    const bool w_ok0 = (tid < WTOT) && ((m0 + w_row0) < n_out);
    const uint8_t* const w_base0 = weights + (size_t) (w_ok0 ? (m0 + w_row0) : 0) * rbytes +
                                   (size_t) w_seg0 * (GTYPE == kTypeIQ4_XS ? 8u : 16u);
    const int w_z0 = w_ok0 ? (GTYPE == kTypeIQ4_XS ? 8 : 16) : 0;

    // IQ4_XS has 16 * 17 = 272 8-byte segments (> 256): threads 0..15 handle the final 16 segments.
    const int idx1 = tid + 256;
    const int w_row1 = (GTYPE == kTypeIQ4_XS && idx1 < WTOT) ? (idx1 / WSEG) : 0;
    const int w_seg1 = (GTYPE == kTypeIQ4_XS && idx1 < WTOT) ? (idx1 - w_row1 * WSEG) : 0;
    const bool w_ok1 = (GTYPE == kTypeIQ4_XS) && (idx1 < WTOT) && ((m0 + w_row1) < n_out);
    const uint8_t* const w_base1 = weights + (size_t) (w_ok1 ? (m0 + w_row1) : 0) * rbytes + (size_t) w_seg1 * 8u;
    const int w_z1 = w_ok1 ? 8 : 0;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * (size_t) BLK_BYTES;
        if constexpr (GTYPE == kTypeIQ4_XS) {
            const unsigned smem0 = (unsigned) __cvta_generic_to_shared(&sw[slot][w_row0][w_seg0 * 8]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(smem0), "l"(w_base0 + coff), "r"(w_z0) : "memory");
            if (tid < 16) {
                const unsigned smem1 = (unsigned) __cvta_generic_to_shared(&sw[slot][w_row1][w_seg1 * 8]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(smem1), "l"(w_base1 + coff), "r"(w_z1) : "memory");
            }
        } else {
            if (tid < WTOT) {
                const unsigned smem0 = (unsigned) __cvta_generic_to_shared(&sw[slot][w_row0][w_seg0 * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem0), "l"(w_base0 + coff), "r"(w_z0) : "memory");
            }
        }
    };

    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);
    const size_t x_rbytes = (size_t) chunks * 288u;
    auto stage_x = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 288u;
        for (int i = tid; i < BN * XSEG; i += 256) {
            const int tk = i / XSEG;
            const int seg = i - tk * XSEG;
            const bool ok = tk < T;
            const uint8_t* src = x_bytes + (size_t) (ok ? tk : 0) * x_rbytes + coff + (size_t) seg * 16u;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&u.sx[slot][tk][seg * 16]);
            const int z = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(z) : "memory");
        }
    };

    stage_w(0, 0);
    stage_x(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    const int b = warp;   // 0..7
    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        if (chunk + 1 < chunks) {
            stage_w(chunk + 1, cur ^ 1);
            stage_x(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        const uint8_t* blk0 = sw[cur][g];
        const uint8_t* blk1 = sw[cur][g + 8];

        if constexpr (GTYPE == kTypeQ4_K) {
            const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
            const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
            const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
            const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
            if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
            const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
            const float ds1 = d1_all * s1, ms1 = m1_all * mn1;
            const int j = b >> 1;
            const int hi = b & 1;
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4);
            const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
            const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
            const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
            const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint8_t* xb = u.sx[cur][tg] + b * 36 + 4;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                int qsum_g = __dp4a(0x01010101, (int) b1, __dp4a(0x01010101, (int) b0, 0));
                qsum_g += __shfl_xor_sync(0xffffffffu, qsum_g, 1);
                qsum_g += __shfl_xor_sync(0xffffffffu, qsum_g, 2);
                const int qsum0 = __shfl_sync(0xffffffffu, qsum_g, (2 * tig) << 2);
                const int qsum1 = __shfl_sync(0xffffffffu, qsum_g, ((2 * tig) + 1) << 2);
                const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                const float xs0 = dx0 * (float) qsum0;
                const float xs1 = dx1 * (float) qsum1;
                acc[nt][0] = fmaf(ds0 * dx0, (float) d[0], fmaf(-ms0, xs0, acc[nt][0]));
                acc[nt][1] = fmaf(ds0 * dx1, (float) d[1], fmaf(-ms0, xs1, acc[nt][1]));
                acc[nt][2] = fmaf(ds1 * dx0, (float) d[2], fmaf(-ms1, xs0, acc[nt][2]));
                acc[nt][3] = fmaf(ds1 * dx1, (float) d[3], fmaf(-ms1, xs1, acc[nt][3]));
            }
        } else if constexpr (GTYPE == kTypeQ5_K) {
            const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
            const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
            const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
            const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
            if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
            const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
            const float ds1 = d1_all * s1, ms1 = m1_all * mn1;
            const int j = b >> 1;
            const int hi = b & 1;
            const uint32_t qh0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4);
            const uint32_t qh0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4);
            const uint32_t qh1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4);
            const uint32_t qh1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4);
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + 16 + tig * 4);
            const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
            const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
            const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
            const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);
            const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
            const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
            const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
            const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint8_t* xb = u.sx[cur][tg] + b * 36 + 4;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                int qsum_g = __dp4a(0x01010101, (int) b1, __dp4a(0x01010101, (int) b0, 0));
                qsum_g += __shfl_xor_sync(0xffffffffu, qsum_g, 1);
                qsum_g += __shfl_xor_sync(0xffffffffu, qsum_g, 2);
                const int qsum0 = __shfl_sync(0xffffffffu, qsum_g, (2 * tig) << 2);
                const int qsum1 = __shfl_sync(0xffffffffu, qsum_g, ((2 * tig) + 1) << 2);
                const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                const float xs0 = dx0 * (float) qsum0;
                const float xs1 = dx1 * (float) qsum1;
                acc[nt][0] = fmaf(ds0 * dx0, (float) d[0], fmaf(-ms0, xs0, acc[nt][0]));
                acc[nt][1] = fmaf(ds0 * dx1, (float) d[1], fmaf(-ms0, xs1, acc[nt][1]));
                acc[nt][2] = fmaf(ds1 * dx0, (float) d[2], fmaf(-ms1, xs0, acc[nt][2]));
                acc[nt][3] = fmaf(ds1 * dx1, (float) d[3], fmaf(-ms1, xs1, acc[nt][3]));
            }
        } else {
            // kTypeIQ4_XS
            const float d0_all = v0 ? __half2float(*reinterpret_cast<const __half*>(blk0)) : 0.0f;
            const float d1_all = v1 ? __half2float(*reinterpret_cast<const __half*>(blk1)) : 0.0f;
            const uint16_t sh0 = *reinterpret_cast<const uint16_t*>(blk0 + 2);
            const uint16_t sh1 = *reinterpret_cast<const uint16_t*>(blk1 + 2);
            const uint32_t sl0 = *reinterpret_cast<const uint32_t*>(blk0 + 4);
            const uint32_t sl1 = *reinterpret_cast<const uint32_t*>(blk1 + 4);
            const int ls0 = (int) (((sl0 >> (4 * b)) & 0x0Fu) | (((sh0 >> (2 * b)) & 3u) << 4)) - 32;
            const int ls1 = (int) (((sl1 >> (4 * b)) & 0x0Fu) | (((sh1 >> (2 * b)) & 3u) << 4)) - 32;
            const float dw0 = d0_all * (float) ls0;
            const float dw1 = d1_all * (float) ls1;
            const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk0 + 8 + b * 16 + tig * 4);
            const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk1 + 8 + b * 16 + tig * 4);
            const uint2 w0_lh = iq4nl_lut8(raw0);
            const uint2 w1_lh = iq4nl_lut8(raw1);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint8_t* xb = u.sx[cur][tg] + b * 36 + 4;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, w0_lh.x, w1_lh.x, w0_lh.y, w1_lh.y, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(b * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(b * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(b * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(b * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * n_out + row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

