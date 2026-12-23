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

#if !defined(__HIPCC__)
namespace {
// ---- Row-Scaled W8A8 Dense Trunk Verify (mma.sync.m16n8k32, zero inner-loop scale multiplies, cp.async.cg + PDL) ----
__device__ __forceinline__ void w8a8_cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}
__device__ __forceinline__ void w8a8_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N_WAIT>
__device__ __forceinline__ void w8a8_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N_WAIT) : "memory");
#endif
}

__global__ void repack_q8_0_to_row_w8a8_kernel(const uint8_t* __restrict__ w_q8, int8_t* __restrict__ w_i8,
                                               float* __restrict__ w_sc, int n_in, int n_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * 8 + warp;
    if (row >= n_out) return;
    const int nb = n_in >> 5;
    const uint8_t* rptr = w_q8 + (size_t) row * (size_t) nb * 34u;
    float amax = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 34u;
        const float d = fabsf(ld_fp16_b2(blk));
        const float v = d * fabsf((float) reinterpret_cast<const int8_t*>(blk + 2)[lane]);
        amax = fmaxf(amax, v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0) w_sc[row] = sc;
    int8_t* dst = w_i8 + (size_t) row * (size_t) n_in;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 34u;
        const float d = ld_fp16_b2(blk);
        const float v = d * (float) reinterpret_cast<const int8_t*>(blk + 2)[lane];
        const int q = (inv > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv))) : 0;
        dst[b * 32 + lane] = (int8_t) q;
    }
}

__global__ void repack_q6_k_to_row_w8a8_kernel(const uint8_t* __restrict__ w_q6k, int8_t* __restrict__ w_i8,
                                               float* __restrict__ w_sc, int n_in, int n_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * 8 + warp;
    if (row >= n_out) return;
    const int nsb = n_in >> 8;
    const uint8_t* rptr = w_q6k + (size_t) row * (size_t) nsb * 210u;
    float amax = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rptr + (size_t) sb * 210u;
        const float d = ld_fp16_b2(blk + 208);
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const uint8_t* ql_p = blk;
        const uint8_t* qh_p = blk + 128;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = ql_p + n * 64;
            const uint8_t* qh = qh_p + n * 32;
            const int8_t* sc = sc_p + n * 8;
            const int is = lane >> 4;
            const int q1 = (int) ((ql[lane] & 0xFu) | (((qh[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int) ((ql[lane + 32] & 0xFu) | (((qh[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int) ((ql[lane] >> 4) | (((qh[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int) ((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3u) << 4)) - 32;
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 0] * (float) q1));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 2] * (float) q2));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 4] * (float) q3));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 6] * (float) q4));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc_out = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0) w_sc[row] = sc_out;
    int8_t* dst = w_i8 + (size_t) row * (size_t) n_in;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rptr + (size_t) sb * 210u;
        const float d = ld_fp16_b2(blk + 208);
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const uint8_t* ql_p = blk;
        const uint8_t* qh_p = blk + 128;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = ql_p + n * 64;
            const uint8_t* qh = qh_p + n * 32;
            const int8_t* sc = sc_p + n * 8;
            const int is = lane >> 4;
            const int q1 = (int) ((ql[lane] & 0xFu) | (((qh[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int) ((ql[lane + 32] & 0xFu) | (((qh[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int) ((ql[lane] >> 4) | (((qh[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int) ((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3u) << 4)) - 32;
            int8_t* o = dst + sb * 256 + n * 128;
            o[lane + 0]  = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 0] * (float) q1 * inv))) : 0);
            o[lane + 32] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 2] * (float) q2 * inv))) : 0);
            o[lane + 64] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 4] * (float) q3 * inv))) : 0);
            o[lane + 96] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 6] * (float) q4 * inv))) : 0);
        }
    }
}

template <int NTILES>
__global__ void __launch_bounds__(128) dense_w8a8_row_tc_kernel(
    const int8_t* __restrict__ w_i8, const float* __restrict__ w_sc,
    const Q81Block* xq_, float* y_, int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64;
    constexpr int BN = NTILES * 8;
    constexpr int BK = 64;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r_base = (int) blockIdx.x * BM;

    __shared__ alignas(16) int8_t s_w[2][BM][BK];
    __shared__ alignas(16) int8_t s_x[BN][BK];
    __shared__ float s_wsc[BM];
    __shared__ float s_xsc[BN];
    __shared__ float s_xinv[BN];

    if (tid < BM) {
        const int r = r_base + tid;
        s_wsc[tid] = (r < n_out) ? __ldg(w_sc + r) : 0.0f;
    }
    auto stage_w = [&](int st, int k0) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int r_loc = idx >> 2;
            const int c16 = (idx & 3) << 4;
            const int r_glb = r_base + r_loc;
            if (r_glb < n_out) {
                w8a8_cp_async16(&s_w[st][r_loc][c16], w_i8 + (size_t) r_glb * (size_t) n_in + k0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&s_w[st][r_loc][c16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        w8a8_cp_async_commit();
    };
    stage_w(0, 0);

    pdl_wait();
    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;

    const int nb = n_in >> 5;
    for (int t = warp; t < BN; t += 4) {
        float dmax = 0.0f;
        if (t < T) {
            const Q81Block* xb = xq + (size_t) t * (size_t) nb;
            for (int b = lane; b < nb; b += 32) {
                const float d = fabsf(__low2float(__ldg(&xb[b].ds)));
                dmax = fmaxf(dmax, isfinite(d) ? d : 0.0f);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffu, dmax, o));
        }
        if (lane == 0) {
            s_xsc[t] = dmax;
            s_xinv[t] = (dmax > 0.0f) ? (1.0f / dmax) : 0.0f;
        }
    }
    __syncthreads();

    int32_t acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0;
    }

    const int wr0 = warp * 16 + g;
    const int wr1 = wr0 + 8;
    int cur = 0;
    for (int k0 = 0; k0 < n_in; k0 += BK) {
        const int nxt = cur ^ 1;
        const bool has_next = (k0 + BK < n_in);
        if (has_next) stage_w(nxt, k0 + BK);

        const int kb0 = k0 >> 5;
        for (int idx = tid; idx < BN * 16; idx += 128) {
            const int t = idx >> 4;
            const int c4 = (idx & 15) << 2;
            if (t < T) {
                const int b = kb0 + (c4 >> 5);
                const int off = c4 & 31;
                const Q81Block& blk = xq[(size_t) t * (size_t) nb + b];
                const float ratio = __low2float(__ldg(&blk.ds)) * s_xinv[t];
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(blk.qs + off));
                char4 c;
                c.x = (signed char) max(-127, min(127, __float2int_rn((float) (int8_t) (raw & 0xFFu) * ratio)));
                c.y = (signed char) max(-127, min(127, __float2int_rn((float) (int8_t) ((raw >> 8) & 0xFFu) * ratio)));
                c.z = (signed char) max(-127, min(127, __float2int_rn((float) (int8_t) ((raw >> 16) & 0xFFu) * ratio)));
                c.w = (signed char) max(-127, min(127, __float2int_rn((float) (int8_t) (raw >> 24) * ratio)));
                *reinterpret_cast<char4*>(&s_x[t][c4]) = c;
            } else {
                *reinterpret_cast<uint32_t*>(&s_x[t][c4]) = 0u;
            }
        }
        if (has_next) w8a8_cp_async_wait<1>();
        else w8a8_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr0][koff + tig * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr0][koff + 16 + tig * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr1][koff + tig * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr1][koff + 16 + tig * 4]);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[tg][koff + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[tg][koff + 16 + tig * 4]);
                mma_s8_m16n8k32(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
        cur = nxt;
    }

    pdl_trigger();
    const int row0 = r_base + wr0;
    const int row1 = r_base + wr1;
    const float sc0 = s_wsc[wr0];
    const float sc1 = s_wsc[wr1];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        if (row0 < n_out) {
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + row0] = (float) acc[nt][0] * (sc0 * s_xsc[t0]);
            if (t1 < T) y[(size_t) t1 * (size_t) n_out + row0] = (float) acc[nt][1] * (sc0 * s_xsc[t1]);
        }
        if (row1 < n_out) {
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + row1] = (float) acc[nt][2] * (sc1 * s_xsc[t0]);
            if (t1 < T) y[(size_t) t1 * (size_t) n_out + row1] = (float) acc[nt][3] * (sc1 * s_xsc[t1]);
        }
    }
#else
    (void) w_i8; (void) w_sc; (void) xq_; (void) y_; (void) n_in; (void) n_out; (void) T;
#endif
}

struct VerifyW8A8Entry {
    int8_t* wi8 = nullptr;
    float* wsc = nullptr;
    int n_in = 0;
    int n_out = 0;
    int dev = -1;
};

struct VerifyW8A8Cache {
    std::mutex mu;
    std::unordered_map<const void*, VerifyW8A8Entry> map;
    size_t used_bytes = 0;
    ~VerifyW8A8Cache() {
        for (auto& kv : map) {
            if (kv.second.wi8) {
                (void) cudaSetDevice(kv.second.dev);
                (void) cudaFree(kv.second.wi8);
            }
        }
    }
};

VerifyW8A8Cache& verify_w8a8_cache() {
    static VerifyW8A8Cache c;
    return c;
}

bool verify_w8a8_enabled() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_VERIFY_W8A8");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
        return 0;   // Enabled explicitly via STRATA_VERIFY_W8A8=1 (after Golden-36 KLD verification <= 0.0035)
    }();
    return mode > 0;
}
}  // namespace
#endif

bool dense_i8_tc_w8a8_prepare(int ggml_type, const void* weights, int n_in, int n_out, void* stream) {
#if !defined(__HIPCC__)
    if (!verify_w8a8_enabled() || weights == nullptr || n_in < 512 || n_out < 512 || (n_in % 256) != 0) return false;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ6_K) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj < 8) {
        (void) cudaGetLastError();
        return false;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;

    auto& cache = verify_w8a8_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.map.find(weights);
        if (it != cache.map.end()) return it->second.wi8 != nullptr && it->second.n_in == n_in && it->second.n_out == n_out && it->second.dev == dev;
    }
    const size_t wi8_bytes = (((size_t) n_out * (size_t) n_in) + 255u) & ~size_t(255u);
    const size_t wsc_bytes = (((size_t) n_out * sizeof(float)) + 255u) & ~size_t(255u);
    const size_t total = wi8_bytes + wsc_bytes;
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < total + (3ull << 30)) {
        (void) cudaGetLastError();
        return false;
    }
    int8_t* buf = nullptr;
    if (cudaMalloc((void**) &buf, total) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    float* sc = reinterpret_cast<float*>(buf + wi8_bytes);
    const unsigned grid = (unsigned) ((n_out + 7) / 8);
    if (ggml_type == kTypeQ8_0) {
        repack_q8_0_to_row_w8a8_kernel<<<grid, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(weights), buf, sc, n_in, n_out);
    } else {
        repack_q6_k_to_row_w8a8_kernel<<<grid, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(weights), buf, sc, n_in, n_out);
    }
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaFree(buf);
        return false;
    }
    std::lock_guard<std::mutex> lk(cache.mu);
    cache.map[weights] = {buf, sc, n_in, n_out, dev};
    cache.used_bytes += total;
    return true;
#else
    (void) ggml_type; (void) weights; (void) n_in; (void) n_out; (void) stream;
    return false;
#endif
}

